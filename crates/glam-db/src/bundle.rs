//! `glam-bundle-v1` streaming, crypto-agile, BLAKE3-checksummed interchange format.
//!
//! Layout:
//! - Magic: `b"GLAMBND1"` (8 bytes)
//! - Version: `u16 LE = 1`
//! - Flags: `u16 LE` (bit 0 = includes witnesses)
//! - Record count: `u32 LE`
//! - Records (topological leaf-first order for envelopes):
//!   - `0x01`: `CasEnvelope` wire bytes (hash-verified on import!)
//!   - `0x02`: Ref hint (`project`, `ref_name`, `commit_hash`)
//! - Trailing 32-byte BLAKE3-256 digest over all preceding bytes!
//!
//! **Verify proofs by default on import**:
//! - `ProofImportMode::VerifyEager` (default): runs `verify_witness_locally` on every
//!   `NodeKind::Witness` envelope (offline zero-solver LRAT checking for `lrat-v1:` proofs,
//!   falling back to `BuiltInSymbolicSolver` for Tier-1 witnesses), checks
//!   `vc.goal_hash() == claimed_goal`, and promotes valid certificates into `cache.sqlite`
//!   as `VerificationStatus::VerifiedLocally`. Forged or invalid proofs are rejected immediately!
//! - `ProofImportMode::Lazy`: records witnesses explicitly as `UnverifiedCandidate`
//!   (never treated as proven until checked on demand).
//! - `ProofImportMode::TrustExternal`: opt-in `--trust-proofs` (`TrustedExternally`).

use glam_hash::blake3;
use glam_hash::{CasEnvelope, ContentHash, Digest, NodeKind, WireReader, WireWriter};
use glam_verify::{VerifyOutcome, verify_witness_locally};

use crate::backend::StorageBackend;
use crate::codec::unpack_witness_envelope;
use crate::error::DbError;
use crate::types::{StoredProofCert, VerificationStatus};

pub const BUNDLE_MAGIC: &[u8; 8] = b"GLAMBND1";
pub const BUNDLE_VERSION: u16 = 1;
pub const CHECKER_VERSION: &str = "glam-sym-bv64-v1";

/// Controls how imported `WitnessNode` proofs are validated into `cache.sqlite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofImportMode {
    /// Default: re-verify every imported witness locally before marking `VerifiedLocally`.
    VerifyEager,
    /// Record imported witnesses explicitly as `UnverifiedCandidate` for deferred verification.
    Lazy,
    /// Opt-in `--trust-proofs` (records as `TrustedExternally` with provenance tag).
    TrustExternal(String),
}

/// Summary of exporting a `glam-bundle-v1` archive.
#[derive(Clone, Debug)]
pub struct ExportSummary {
    pub envelopes: usize,
    pub witnesses: usize,
    pub bytes: usize,
    pub root_hash: ContentHash,
}

/// Summary of importing a `glam-bundle-v1` archive.
#[derive(Clone, Debug)]
pub struct ImportSummary {
    pub envelopes_imported: usize,
    pub proofs_verified_locally: usize,
    pub proofs_marked_unverified: usize,
    pub proofs_trusted_externally: usize,
    pub ref_hints: Vec<(String, String, ContentHash)>,
}

/// Encode a topological list of `CasEnvelope`s + optional ref hints into `glam-bundle-v1` bytes.
pub fn encode_bundle(
    envelopes: &[CasEnvelope],
    ref_hints: &[(String, String, ContentHash)],
) -> Vec<u8> {
    let has_witness = envelopes.iter().any(|e| e.kind == NodeKind::Witness);
    let flags: u16 = u16::from(has_witness);
    let total_records = envelopes.len() + ref_hints.len();

    let mut w = WireWriter::with_capacity(64 + envelopes.len() * 128);
    w.write_raw(BUNDLE_MAGIC);
    w.write_u16(BUNDLE_VERSION);
    w.write_u16(flags);
    w.write_u32(total_records as u32);

    for env in envelopes {
        w.write_u8(0x01);
        let wire = env.encode_wire();
        w.write_bytes(&wire);
    }
    for (proj, ref_name, commit_hash) in ref_hints {
        w.write_u8(0x02);
        w.write_str(proj);
        w.write_str(ref_name);
        commit_hash.encode_wire(&mut w);
    }

    let payload_digest = blake3::hash(w.as_slice());
    w.write_raw(&payload_digest);
    w.into_bytes()
}

/// Decode, checksum-verify, and import a `glam-bundle-v1` byte stream into `backend`.
pub fn decode_and_import_bundle<B: StorageBackend>(
    backend: &B,
    bytes: &[u8],
    project_hint: &str,
    mode: &ProofImportMode,
) -> Result<ImportSummary, DbError> {
    if bytes.len() < 8 + 2 + 2 + 4 + 32 {
        return Err(DbError::InvalidBundle("bundle truncated".into()));
    }
    let split = bytes.len() - 32;
    let (body, trailing_hash) = bytes.split_at(split);
    let computed = blake3::hash(body);
    if computed.as_slice() != trailing_hash {
        return Err(DbError::InvalidBundle(format!(
            "bundle checksum mismatch: expected {}, got {}",
            Digest::from_bytes(computed),
            hex_slice(trailing_hash)
        )));
    }

    let mut r = WireReader::new(body);
    let magic = r.read_exact(8)?;
    if magic != BUNDLE_MAGIC {
        return Err(DbError::InvalidBundle("bad bundle magic header".into()));
    }
    let ver = r.read_u16()?;
    if ver != BUNDLE_VERSION {
        return Err(DbError::InvalidBundle(format!(
            "unsupported bundle version {ver}"
        )));
    }
    let _flags = r.read_u16()?;
    let record_count = r.read_u32()? as usize;

    let mut envelopes_imported = 0usize;
    let mut proofs_verified_locally = 0usize;
    let mut proofs_marked_unverified = 0usize;
    let mut proofs_trusted_externally = 0usize;
    let mut ref_hints = Vec::new();

    for _ in 0..record_count {
        match r.read_u8()? {
            0x01 => {
                let wire = r.read_bytes()?;
                let env = CasEnvelope::decode_wire(wire)?;
                let hash = backend.put_envelope(&env)?;
                envelopes_imported += 1;

                if env.kind == NodeKind::Spec {
                    // Maintain `spec_map` cleanly by unpacking via already-imported children
                    // (bundle is leaf-first topological!).
                    if let Ok(spec) = crate::codec::unpack_spec_envelope(&env, |cas_h| {
                        backend
                            .get_spec_for_cas(cas_h)?
                            .ok_or_else(|| DbError::UnknownCasNode(cas_h.clone()))
                    }) {
                        backend.put_spec_mapping(spec.spec_hash(), &hash)?;
                    }
                } else if env.kind == NodeKind::Witness {
                    let wit = unpack_witness_envelope(&env)?;
                    let actual_goal = wit.vc.goal_hash();
                    if actual_goal != wit.claimed_goal {
                        return Err(DbError::ProofVerificationFailed {
                            goal: wit.vc.name,
                            reason: format!(
                                "claimed goal {} != actual VC goal {}",
                                wit.claimed_goal, actual_goal
                            ),
                        });
                    }
                    match mode {
                        ProofImportMode::VerifyEager => {
                            match verify_witness_locally(&wit.vc, &wit.witness_trace) {
                                VerifyOutcome::Valid(cert) => {
                                    backend.put_proof_cert(&StoredProofCert {
                                        goal_hash: cert.goal_hash,
                                        checker_ver: CHECKER_VERSION.into(),
                                        status: VerificationStatus::VerifiedLocally,
                                        trust_source: None,
                                        backend: cert.backend,
                                        witness_trace: cert.witness_trace,
                                        project: project_hint.to_string(),
                                    })?;
                                    proofs_verified_locally += 1;
                                }
                                VerifyOutcome::Refuted { vc_name, reason } => {
                                    return Err(DbError::ProofVerificationFailed {
                                        goal: vc_name,
                                        reason,
                                    });
                                }
                            }
                        }
                        ProofImportMode::Lazy => {
                            backend.put_proof_cert(&StoredProofCert {
                                goal_hash: actual_goal,
                                checker_ver: CHECKER_VERSION.into(),
                                status: VerificationStatus::UnverifiedCandidate,
                                trust_source: None,
                                backend: wit.backend,
                                witness_trace: wit.witness_trace,
                                project: project_hint.to_string(),
                            })?;
                            proofs_marked_unverified += 1;
                        }
                        ProofImportMode::TrustExternal(source) => {
                            backend.put_proof_cert(&StoredProofCert {
                                goal_hash: actual_goal,
                                checker_ver: CHECKER_VERSION.into(),
                                status: VerificationStatus::TrustedExternally,
                                trust_source: Some(source.clone()),
                                backend: wit.backend,
                                witness_trace: wit.witness_trace,
                                project: project_hint.to_string(),
                            })?;
                            proofs_trusted_externally += 1;
                        }
                    }
                }
            }
            0x02 => {
                let proj = r.read_str()?;
                let ref_name = r.read_str()?;
                let commit_hash = ContentHash::decode_wire(&mut r)?;
                ref_hints.push((proj, ref_name, commit_hash));
            }
            other => {
                return Err(DbError::InvalidBundle(format!(
                    "unknown bundle record tag 0x{other:02x}"
                )));
            }
        }
    }

    if !r.is_eof() {
        return Err(DbError::InvalidBundle(format!(
            "trailing {} bytes in bundle",
            r.remaining()
        )));
    }

    Ok(ImportSummary {
        envelopes_imported,
        proofs_verified_locally,
        proofs_marked_unverified,
        proofs_trusted_externally,
        ref_hints,
    })
}

fn hex_slice(b: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &byte in b {
        s.push(HEX[(byte >> 4) as usize] as char);
        s.push(HEX[(byte & 0x0f) as usize] as char);
    }
    s
}
