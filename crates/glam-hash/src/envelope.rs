//! Crypto-agile `HashAlg`, `ContentHash`, `RefIdx`, and `CasEnvelope`.
//!
//! Every immutable CAS node separates its outbound dependency list (`refs`) from its
//! canonical payload (`body`), referencing children solely by `RefIdx(u32)` into `refs`.
//! This enables:
//! - Zero-parse hash-algorithm migration (`CasEnvelope::rehash`),
//! - Zero-parse GC reachability and topological bundle export,
//! - Zero-parse BFS wavefront network syncing.

use core::fmt;

use crate::blake3::Blake3Hasher;
use crate::wire::{WireReader, WireWriter};
use crate::{Digest, HashError};

macro_rules! define_u8_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $($variant:ident = $id:literal => $str_name:literal),+ $(,)?
        }
        err_id($id_var:ident) => $err_id:expr;
        err_name($name_var:ident) => $err_name:expr;
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name {
            $($variant = $id),+
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub const fn id(self) -> u8 {
                self as u8
            }

            pub const fn from_id_opt(id: u8) -> Option<Self> {
                match id {
                    $($id => Some(Self::$variant),)+
                    _ => None,
                }
            }

            pub const fn from_id($id_var: u8) -> Result<Self, HashError> {
                match Self::from_id_opt($id_var) {
                    Some(v) => Ok(v),
                    None => Err($err_id),
                }
            }

            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $str_name),+
                }
            }

            pub fn from_name($name_var: &str) -> Result<Self, HashError> {
                match $name_var {
                    $($str_name => Ok(Self::$variant),)+
                    _ => Err($err_name),
                }
            }
        }

        const _: () = {
            let all = $name::ALL;
            let mut i = 0;
            while i < all.len() {
                let v = all[i];
                let Some(round) = $name::from_id_opt(v.id()) else {
                    panic!("from_id_opt roundtrip failed");
                };
                assert!(round as u8 == v as u8);
                let mut j = i + 1;
                while j < all.len() {
                    assert!(all[i].id() != all[j].id());
                    j += 1;
                }
                i += 1;
            }
        };
    };
}

define_u8_enum! {
    /// Registered content-hash algorithms (explicitly encoded on the wire and in bundles).
    pub enum HashAlg {
        Blake3_256 = 0x01 => "blake3-256",
    }
    err_id(other) => HashError::UnknownHashAlg(other);
    err_name(name) => HashError::UnknownHashAlgName(name.to_string());
}

impl HashAlg {
    pub const fn digest_len(self) -> usize {
        match self {
            Self::Blake3_256 => 32,
        }
    }

    /// Hash `data` under this algorithm.
    pub fn hash_bytes(self, data: &[u8]) -> ContentHash {
        match self {
            Self::Blake3_256 => ContentHash {
                alg: self,
                bytes: crate::blake3::hash(data).to_vec(),
            },
        }
    }
}

impl fmt::Display for HashAlg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Algorithm-tagged immutable content hash (`alg_id || len || digest_bytes`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentHash {
    pub alg: HashAlg,
    pub bytes: Vec<u8>,
}

impl ContentHash {
    pub fn blake3(digest: Digest) -> Self {
        Self {
            alg: HashAlg::Blake3_256,
            bytes: digest.as_bytes().to_vec(),
        }
    }

    pub fn new(alg: HashAlg, bytes: Vec<u8>) -> Result<Self, HashError> {
        if bytes.len() != alg.digest_len() {
            return Err(HashError::InvalidDigestLength {
                expected: alg.digest_len(),
                found: bytes.len(),
            });
        }
        Ok(Self { alg, bytes })
    }

    pub fn as_digest(&self) -> Option<Digest> {
        if self.alg == HashAlg::Blake3_256 && self.bytes.len() == 32 {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&self.bytes);
            Some(Digest::from_bytes(arr))
        } else {
            None
        }
    }

    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(self.bytes.len() * 2);
        for &b in &self.bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    pub fn short_hex(&self) -> String {
        let hex = self.to_hex();
        hex[..hex.len().min(12)].to_string()
    }

    /// Canonical URI-safe representation: `<alg>:<hex>` (e.g., `blake3-256:af13...`).
    pub fn to_uri_string(&self) -> String {
        format!("{}:{}", self.alg.name(), self.to_hex())
    }

    /// Parse canonical `<alg>:<hex>` (algorithm tag is strictly required, e.g. `blake3-256:<64-hex>`).
    pub fn parse(s: &str) -> Result<Self, HashError> {
        let trimmed = s.trim();
        let (alg_str, hex_str) = trimmed.split_once(':').ok_or(HashError::MissingHashAlg)?;
        let alg = HashAlg::from_name(alg_str)?;
        let bytes = decode_hex_bytes(hex_str)?;
        Self::new(alg, bytes)
    }

    pub fn encode_wire(&self, w: &mut WireWriter) {
        assert_eq!(
            self.bytes.len(),
            self.alg.digest_len(),
            "ContentHash byte length mismatch for {:?}",
            self.alg
        );
        w.write_u8(self.alg.id());
        w.write_u8(self.bytes.len() as u8);
        w.write_raw(&self.bytes);
    }

    pub fn decode_wire(r: &mut WireReader<'_>) -> Result<Self, HashError> {
        let alg = HashAlg::from_id(r.read_u8()?)?;
        let len = r.read_u8()? as usize;
        if len != alg.digest_len() {
            return Err(HashError::InvalidDigestLength {
                expected: alg.digest_len(),
                found: len,
            });
        }
        let bytes = r.read_exact(len)?.to_vec();
        Ok(Self { alg, bytes })
    }

    /// Canonical storage key bytes (`alg_id || digest_bytes`).
    pub fn to_storage_key(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + self.bytes.len());
        out.push(self.alg.id());
        out.extend_from_slice(&self.bytes);
        out
    }

    pub fn from_storage_key(key: &[u8]) -> Result<Self, HashError> {
        if key.is_empty() {
            return Err(HashError::UnexpectedEof);
        }
        let alg = HashAlg::from_id(key[0])?;
        Self::new(alg, key[1..].to_vec())
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.alg.name(), self.short_hex())
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.alg.name(), self.to_hex())
    }
}

/// Decode even-length ASCII hex string into bytes.
pub fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, HashError> {
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(HashError::InvalidHex);
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, HashError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(HashError::InvalidHex),
    }
}

define_u8_enum! {
    /// Top-level immutable CAS node kind inside a `CasEnvelope`.
    pub enum NodeKind {
        Spec = 0x01 => "spec",
        Term = 0x02 => "term",
        Witness = 0x03 => "witness",
        Artifact = 0x04 => "artifact",
        Commit = 0x05 => "commit",
    }
    err_id(other) => HashError::InvalidWireTag("NodeKind", other);
    err_name(_name) => HashError::InvalidWireTag("NodeKind", 0);
}

/// Compact index into `CasEnvelope::refs` used inside canonical envelope bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RefIdx(pub u32);

/// Uniform crypto-agile CAS envelope separating outbound dependency hashes (`refs`)
/// from the canonical node payload (`body`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CasEnvelope {
    pub kind: NodeKind,
    pub hash_alg: HashAlg,
    pub refs: Vec<ContentHash>,
    pub body: Vec<u8>,
}

impl CasEnvelope {
    pub const DOMAIN_TAG: &'static [u8] = b"glam:cas:v1";

    pub fn new(kind: NodeKind, hash_alg: HashAlg, refs: Vec<ContentHash>, body: Vec<u8>) -> Self {
        Self {
            kind,
            hash_alg,
            refs,
            body,
        }
    }

    /// Compute the deterministic `ContentHash` of this envelope under `self.hash_alg`.
    pub fn content_hash(&self) -> ContentHash {
        match self.hash_alg {
            HashAlg::Blake3_256 => {
                let mut h = Blake3Hasher::new();
                h.update(&(Self::DOMAIN_TAG.len() as u64).to_le_bytes());
                h.update(Self::DOMAIN_TAG);
                h.update(&[self.kind.id(), self.hash_alg.id()]);
                let ref_len =
                    u32::try_from(self.refs.len()).expect("CasEnvelope refs length exceeds u32");
                h.update(&ref_len.to_le_bytes());
                for r in &self.refs {
                    assert_eq!(
                        r.bytes.len(),
                        r.alg.digest_len(),
                        "ContentHash ref byte length mismatch for {:?}",
                        r.alg
                    );
                    h.update(&[r.alg.id(), r.bytes.len() as u8]);
                    h.update(&r.bytes);
                }
                h.update(&(self.body.len() as u64).to_le_bytes());
                h.update(&self.body);
                ContentHash {
                    alg: HashAlg::Blake3_256,
                    bytes: h.finalize().to_vec(),
                }
            }
        }
    }

    /// Encode this envelope into canonical wire bytes (suitable for HTTP `/v1/cas` and bundles).
    pub fn encode_wire(&self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(16 + self.refs.len() * 34 + self.body.len());
        w.write_u8(1); // wire format version 1
        w.write_u8(self.kind.id());
        w.write_u8(self.hash_alg.id());
        let ref_len = u32::try_from(self.refs.len()).expect("CasEnvelope refs length exceeds u32");
        w.write_u32(ref_len);
        for r in &self.refs {
            r.encode_wire(&mut w);
        }
        w.write_bytes(&self.body);
        w.into_bytes()
    }

    /// Decode a `CasEnvelope` from canonical wire bytes.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self, HashError> {
        let mut r = WireReader::new(bytes);
        let ver = r.read_u8()?;
        if ver != 1 {
            return Err(HashError::InvalidWireTag("CasEnvelopeVersion", ver));
        }
        let kind = NodeKind::from_id(r.read_u8()?)?;
        let hash_alg = HashAlg::from_id(r.read_u8()?)?;
        let ref_count = r.read_u32()? as usize;
        let mut refs = Vec::with_capacity(ref_count.min(1024));
        for _ in 0..ref_count {
            refs.push(ContentHash::decode_wire(&mut r)?);
        }
        let body = r.read_bytes()?.to_vec();
        if !r.is_eof() {
            return Err(HashError::TrailingBytes(r.remaining()));
        }
        Ok(Self {
            kind,
            hash_alg,
            refs,
            body,
        })
    }

    /// Zero-parse hash-algorithm migration: rewrites `refs` via `remap` and updates `hash_alg`
    /// without inspecting or deserializing `self.body` (which only holds `RefIdx` indices!).
    pub fn rehash<F>(&self, new_alg: HashAlg, mut remap: F) -> Result<Self, HashError>
    where
        F: FnMut(&ContentHash) -> Option<ContentHash>,
    {
        let mut new_refs = Vec::with_capacity(self.refs.len());
        for old_ref in &self.refs {
            let mapped = remap(old_ref).ok_or(HashError::MissingMigrationRef)?;
            new_refs.push(mapped);
        }
        Ok(Self {
            kind: self.kind,
            hash_alg: new_alg,
            refs: new_refs,
            body: self.body.clone(),
        })
    }
}
