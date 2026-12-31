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

use std::collections::{HashMap, HashSet};

use glam_hash::blake3;
use glam_hash::{CasEnvelope, ContentHash, Digest, NodeKind, WireReader, WireWriter};
use glam_verify::{VerifyOutcome, verify_witness_locally};

use crate::backend::StorageBackend;
use crate::codec::{unpack_commit_envelope, unpack_witness_envelope};
use crate::error::DbError;
use crate::types::{CommitNode, RefEntry, RefKind, StoredProofCert, VerificationStatus};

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

/// Validate a project/ref target name from untrusted bundles or CLI inputs.
pub fn validate_ref_target(project: &str, ref_name: &str) -> Result<(), DbError> {
    let bad_part = |s: &str, allow_slash: bool| -> bool {
        if s.is_empty() || s.len() > 128 {
            return true;
        }
        if s.starts_with('/')
            || s.ends_with('/')
            || s.starts_with('@')
            || s.starts_with('<')
            || s == "."
            || s == ".."
            || s.contains("..")
            || s.contains("//")
            || s.contains('\\')
        {
            return true;
        }
        s.chars()
            .any(|c| c.is_control() || c.is_whitespace() || (!allow_slash && c == '/'))
    };
    if bad_part(project, false) {
        return Err(DbError::InvalidBundle(format!(
            "invalid project name '{project}'"
        )));
    }
    if bad_part(ref_name, true) {
        return Err(DbError::InvalidBundle(format!(
            "invalid ref name '{ref_name}'"
        )));
    }
    Ok(())
}

/// Summary of importing a `glam-bundle-v1` archive.
#[derive(Clone, Debug)]
pub struct ImportSummary {
    pub envelopes_imported: usize,
    pub proofs_verified_locally: usize,
    pub proofs_marked_unverified: usize,
    pub proofs_trusted_externally: usize,
    pub ref_hints: Vec<(String, String, ContentHash)>,
    /// Last `NodeKind::Commit` envelope present in the bundle (topological root).
    pub last_commit: Option<ContentHash>,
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
    decode_and_import_bundle_full(backend, bytes, project_hint, None, &["user"], mode)
}

/// Decode, checksum-verify, and import a `glam-bundle-v1` byte stream into `backend`,
/// optionally allowing `0x02` ref hints targeting the protected `user` profile.
pub fn decode_and_import_bundle_with_policy<B: StorageBackend>(
    backend: &B,
    bytes: &[u8],
    project_hint: &str,
    mode: &ProofImportMode,
    allow_user_ref_hints: bool,
) -> Result<ImportSummary, DbError> {
    let protected: &[&str] = if allow_user_ref_hints { &[] } else { &["user"] };
    decode_and_import_bundle_full(backend, bytes, project_hint, None, protected, mode)
}

/// Full atomic Phase-1/Phase-2 `glam-bundle-v1` decoder & importer (`R2-S5-06`):
/// validates checksum, all envelope wire encodings, `unpack_commit_envelope` on all `Commit`
/// envelopes, all proofs, `--as` target existence/commit-kind, and protected user profile names
/// in Phase 1 BEFORE writing a single byte to SQLite in Phase 2!
pub fn decode_and_import_bundle_full<B: StorageBackend>(
    backend: &B,
    bytes: &[u8],
    project_hint: &str,
    project_override: Option<(&str, &str)>,
    protected_users: &[&str],
    mode: &ProofImportMode,
) -> Result<ImportSummary, DbError> {
    decode_and_import_bundle_with_refs(
        backend,
        bytes,
        project_hint,
        project_override,
        protected_users,
        mode,
        false,
        0,
    )
}

/// Full atomic Phase-1/Phase-2 `glam-bundle-v1` decoder & importer (`R2-S5-06`, `R5-S5-04`, `R5-S5-L5`):
/// validates checksum, all envelope wire encodings, `Commit` bodies AND their transitive
/// `NodeKind::Spec` closures, all proofs, `--as` target existence/commit-kind, and protected
/// user profile names in Phase 1 BEFORE committing envelopes (and optionally refs) atomically
/// in one durable SQLite `BEGIN IMMEDIATE ... COMMIT` transaction!
#[allow(clippy::too_many_arguments)]
pub fn decode_and_import_bundle_with_refs<B: StorageBackend>(
    backend: &B,
    bytes: &[u8],
    project_hint: &str,
    project_override: Option<(&str, &str)>,
    protected_users: &[&str],
    mode: &ProofImportMode,
    bind_refs: bool,
    ref_timestamp_s: u64,
) -> Result<ImportSummary, DbError> {
    if let Some((proj, ref_name)) = project_override {
        validate_ref_target(proj, ref_name)?;
    }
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

    let mut staged_envelopes: Vec<CasEnvelope> = Vec::new();
    let mut staged_by_hash: HashMap<ContentHash, usize> = HashMap::new();
    let mut staged_commits: HashMap<ContentHash, CommitNode> = HashMap::new();
    let mut staged_certs = Vec::new();
    let mut proofs_verified_locally = 0usize;
    let mut proofs_marked_unverified = 0usize;
    let mut proofs_trusted_externally = 0usize;
    let mut ref_hints = Vec::new();
    let mut last_commit: Option<ContentHash> = None;

    // Phase 1: Decode and verify every envelope, commit body, proof, & target ref BEFORE persisting!
    for _ in 0..record_count {
        match r.read_u8()? {
            0x01 => {
                let wire = r.read_bytes()?;
                let env = CasEnvelope::decode_wire(wire)?;
                let env_hash = env.content_hash();
                if env.kind == NodeKind::Commit {
                    // Reject corrupt Commit bodies in Phase 1 before writing anything (`R2-S5-06`).
                    let commit_node = unpack_commit_envelope(&env)?;
                    staged_commits.insert(env_hash.clone(), commit_node);
                    last_commit = Some(env_hash.clone());
                }

                // `NodeKind::Spec` nodes are imported 100% zero-parse (`SpecHash == CasEnvelope::content_hash()`).
                if env.kind == NodeKind::Witness {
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
                                    staged_certs.push(StoredProofCert {
                                        goal_hash: cert.goal_hash,
                                        checker_ver: CHECKER_VERSION.into(),
                                        status: VerificationStatus::VerifiedLocally,
                                        trust_source: None,
                                        backend: cert.backend,
                                        witness_trace: cert.witness_trace,
                                        project: project_hint.to_string(),
                                    });
                                    proofs_verified_locally += 1;
                                }
                                VerifyOutcome::Refuted { vc_name, reason }
                                | VerifyOutcome::Inconclusive {
                                    vc_name, reason, ..
                                } => {
                                    return Err(DbError::ProofVerificationFailed {
                                        goal: vc_name,
                                        reason,
                                    });
                                }
                            }
                        }
                        ProofImportMode::Lazy => {
                            staged_certs.push(StoredProofCert {
                                goal_hash: actual_goal,
                                checker_ver: CHECKER_VERSION.into(),
                                status: VerificationStatus::UnverifiedCandidate,
                                trust_source: None,
                                backend: wit.backend,
                                witness_trace: wit.witness_trace,
                                project: project_hint.to_string(),
                            });
                            proofs_marked_unverified += 1;
                        }
                        ProofImportMode::TrustExternal(source) => {
                            staged_certs.push(StoredProofCert {
                                goal_hash: actual_goal,
                                checker_ver: CHECKER_VERSION.into(),
                                status: VerificationStatus::TrustedExternally,
                                trust_source: Some(source.clone()),
                                backend: wit.backend,
                                witness_trace: wit.witness_trace,
                                project: project_hint.to_string(),
                            });
                            proofs_trusted_externally += 1;
                        }
                    }
                }
                let idx = staged_envelopes.len();
                staged_by_hash.insert(env_hash, idx);
                staged_envelopes.push(env);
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

    // Zero-parse transitive `NodeKind::Spec` closure verification (`R5-S5-04`).
    let check_spec_closure = |root_spec: &ContentHash, label: &str| -> Result<(), DbError> {
        let mut visited: HashSet<ContentHash> = HashSet::new();
        let mut work: Vec<ContentHash> = vec![root_spec.clone()];
        while let Some(sh) = work.pop() {
            if !visited.insert(sh.clone()) {
                continue;
            }
            if let Some(&idx) = staged_by_hash.get(&sh) {
                let env = &staged_envelopes[idx];
                if env.kind != NodeKind::Spec {
                    return Err(DbError::InvalidBundle(format!(
                        "commit for '{label}' references {} envelope {sh} where Spec was required",
                        env.kind.name()
                    )));
                }
                for parent in &env.refs {
                    work.push(parent.clone());
                }
            } else if let Some(existing) = backend.get_envelope(&sh)? {
                if existing.kind != NodeKind::Spec {
                    return Err(DbError::InvalidBundle(format!(
                        "commit for '{label}' references {} envelope {sh} where Spec was required",
                        existing.kind.name()
                    )));
                }
                for parent in existing.refs {
                    work.push(parent);
                }
            } else {
                return Err(DbError::InvalidBundle(format!(
                    "commit for '{label}' references missing Spec envelope {sh}"
                )));
            }
        }
        Ok(())
    };

    // Validate every staged `Commit`'s `root_spec` closure in Phase 1 (`R5-S5-04`).
    for (ch, commit_node) in &staged_commits {
        check_spec_closure(&commit_node.root_spec, &ch.to_string())?;
    }

    let check_commit_hash = |commit_hash: &ContentHash, label: &str| -> Result<(), DbError> {
        if let Some(&idx) = staged_by_hash.get(commit_hash) {
            let k = staged_envelopes[idx].kind;
            if k != NodeKind::Commit {
                return Err(DbError::InvalidBundle(format!(
                    "target hash {commit_hash} for '{label}' is {}, expected commit",
                    k.name()
                )));
            }
            if let Some(c) = staged_commits.get(commit_hash) {
                check_spec_closure(&c.root_spec, label)?;
            }
            return Ok(());
        }
        let Some(existing) = backend.get_envelope(commit_hash)? else {
            return Err(DbError::InvalidBundle(format!(
                "ref target '{label}' references missing commit hash {commit_hash}"
            )));
        };
        if existing.kind != NodeKind::Commit {
            return Err(DbError::InvalidBundle(format!(
                "target hash {commit_hash} for '{label}' is {}, expected commit",
                existing.kind.name()
            )));
        }
        let c = unpack_commit_envelope(&existing)?;
        check_spec_closure(&c.root_spec, label)?;
        Ok(())
    };

    // Validate `--as` target OR every `0x02` ref hint in Phase 1 BEFORE persisting anything!
    let mut staged_ref_entries: Vec<RefEntry> = Vec::new();
    if let Some((proj, ref_name)) = project_override {
        let commit_h = ref_hints
            .first()
            .map(|(_, _, h)| h.clone())
            .or_else(|| last_commit.clone())
            .ok_or_else(|| {
                DbError::InvalidBundle(format!(
                    "bundle contains no commit envelope to bind to '{proj}/{ref_name}'"
                ))
            })?;
        check_commit_hash(&commit_h, &format!("{proj}/{ref_name}"))?;
        if bind_refs {
            staged_ref_entries.push(RefEntry {
                project: proj.to_string(),
                ref_name: ref_name.to_string(),
                kind: RefKind::Head,
                commit_hash: commit_h,
                base_commit: None,
                change_id: None,
                updated_at: ref_timestamp_s,
            });
        }
    } else {
        for (proj, ref_name, commit_hash) in &ref_hints {
            validate_ref_target(proj, ref_name)?;
            if protected_users.iter().any(|&u| u == proj) {
                return Err(DbError::InvalidBundle(format!(
                    "refusing to apply untrusted bundle ref hint targeting protected '{proj}/{ref_name}' (pass --as explicitly to override)"
                )));
            }
            check_commit_hash(commit_hash, &format!("{proj}/{ref_name}"))?;
            if bind_refs {
                staged_ref_entries.push(RefEntry {
                    project: proj.clone(),
                    ref_name: ref_name.clone(),
                    kind: RefKind::Head,
                    commit_hash: commit_hash.clone(),
                    base_commit: None,
                    change_id: None,
                    updated_at: ref_timestamp_s,
                });
            }
        }
    }

    // Phase 2: All records, commits, Spec closures, proofs, and ref targets validated — persist atomically!
    let envelopes_imported = staged_envelopes.len();
    backend.put_envelopes_and_refs_atomic(&staged_envelopes, &staged_ref_entries)?;
    for cert in &staged_certs {
        backend.put_proof_cert(cert)?;
    }

    Ok(ImportSummary {
        envelopes_imported,
        proofs_verified_locally,
        proofs_marked_unverified,
        proofs_trusted_externally,
        ref_hints,
        last_commit,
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
