//! Domain-separated canonical binary encoding, crypto-agile `CasEnvelope`s,
//! and typed content hashes for `glam`.
//!
//! All hashes are explicitly algorithm-tagged (`HashAlg::Blake3_256 = 0x01`)
//! over length-prefixed, domain-tagged canonical byte streams so distinct node
//! kinds can never collide, serialization is 100% platform-independent, and
//! hash-algorithm migration requires zero AST parsing.

pub mod blake3;
pub mod envelope;
pub mod wire;

use core::fmt;

pub use envelope::{CasEnvelope, ContentHash, HashAlg, NodeKind, RefIdx, decode_hex_bytes};
pub use wire::{WireReader, WireWriter};

/// Errors decoding hashes, hex strings, or canonical wire envelopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HashError {
    InvalidHex,
    InvalidDigestLength { expected: usize, found: usize },
    MissingHashAlg,
    UnknownHashAlg(u8),
    UnknownHashAlgName(String),
    UnexpectedEof,
    InvalidUtf8,
    InvalidWireTag(&'static str, u8),
    MaxDepthExceeded(usize),
    TrailingBytes(usize),
    MissingMigrationRef,
}

impl fmt::Display for HashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for HashError {}

/// Raw 32-byte BLAKE3-256 digest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest([u8; 32]);

impl Digest {
    pub const ZERO: Self = Self([0u8; 32]);

    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Parse a 64-char hexadecimal string into a 32-byte digest.
    pub fn from_hex(hex: &str) -> Result<Self, HashError> {
        let bytes = decode_hex_bytes(hex)?;
        if bytes.len() != 32 {
            return Err(HashError::InvalidDigestLength {
                expected: 32,
                found: bytes.len(),
            });
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&bytes);
        Ok(Self(arr))
    }

    /// Lowercase hexadecimal representation (64 ASCII chars).
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Short 12-hex-char prefix for concise diagnostics.
    pub fn short_hex(&self) -> String {
        self.to_hex()[..12].to_string()
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.short_hex())
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

macro_rules! define_hash_type {
    ($(#[$meta:meta])* $name:ident, $tag:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(Digest);

        impl $name {
            pub const DOMAIN_TAG: &'static [u8] = $tag;

            pub const fn from_digest(d: Digest) -> Self {
                Self(d)
            }

            pub const fn digest(&self) -> Digest {
                self.0
            }

            pub const fn as_bytes(&self) -> &[u8; 32] {
                self.0.as_bytes()
            }

            pub fn short_hex(&self) -> String {
                self.0.short_hex()
            }

            /// Canonical algorithm-tagged URI string (`blake3-256:<64-hex>`).
            pub fn to_uri_string(&self) -> String {
                format!("{}:{}", HashAlg::Blake3_256.name(), self.0.to_hex())
            }

            pub fn hasher() -> CanonicalHasher {
                CanonicalHasher::new(Self::DOMAIN_TAG)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0.short_hex())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

/// Crypto-agile content hash of an immutable open object `SpecNode`.
///
/// Unified directly with `CasEnvelope` (`NodeKind::Spec`)'s `ContentHash` so every
/// `SpecHash` carries its own `HashAlg` tag and digest with zero hard-coded algorithm
/// assumptions and zero `spec_map` translation layer.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpecHash(ContentHash);

impl SpecHash {
    pub fn from_content_hash(hash: ContentHash) -> Self {
        Self(hash)
    }

    pub fn into_content_hash(self) -> ContentHash {
        self.0
    }

    pub fn as_content_hash(&self) -> &ContentHash {
        &self.0
    }

    pub fn alg(&self) -> HashAlg {
        self.0.alg
    }

    /// Parse canonical `<alg>:<hex>` (e.g. `blake3-256:<64-hex>`).
    pub fn parse(s: &str) -> Result<Self, HashError> {
        Ok(Self(ContentHash::parse(s)?))
    }

    /// Canonical algorithm-tagged URI string (`<alg>:<hex>`).
    pub fn to_uri_string(&self) -> String {
        self.0.to_uri_string()
    }

    pub fn short_hex(&self) -> String {
        self.0.short_hex()
    }
}

impl fmt::Debug for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpecHash({}:{})", self.0.alg.name(), self.0.short_hex())
    }
}

impl fmt::Display for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

define_hash_type!(
    /// Content hash of an alpha-normalized core QTT `TermNode`.
    TermHash,
    b"glam:term:v1"
);
define_hash_type!(
    /// Hash of a slot's public contract (type, Hoare/projection spec, termination measure).
    InterfaceHash,
    b"glam:iface:v1"
);
define_hash_type!(
    /// Hash of a slot's concrete body / evaluated implementation.
    ImplHash,
    b"glam:impl:v1"
);
define_hash_type!(
    /// Content hash of a lazy Merkle `ArtifactNode` (`BlobRope` or `Dir`).
    ArtifactHash,
    b"glam:artifact:v1"
);
define_hash_type!(
    /// Content hash of a semantic proof goal / verification condition.
    GoalHash,
    b"glam:goal:v1"
);
define_hash_type!(
    /// Content hash of a derived memo-table cache key (`FactNode`).
    FactHash,
    b"glam:fact:v1"
);
define_hash_type!(
    /// Content hash of an immutable VCS `CommitNode`.
    CommitHash,
    b"glam:commit:v1"
);
define_hash_type!(
    /// Content hash of an immutable `WitnessNode` (proof term or trace).
    WitnessHash,
    b"glam:witness:v1"
);

/// Domain-separated, length-prefixed streaming canonical encoder feeding BLAKE3-256.
pub struct CanonicalHasher {
    inner: blake3::Blake3Hasher,
}

impl CanonicalHasher {
    pub fn new(domain_tag: &[u8]) -> Self {
        let mut h = Self {
            inner: blake3::Blake3Hasher::new(),
        };
        h.write_bytes(domain_tag);
        h
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) -> &mut Self {
        self.inner.update(&[v]);
        self
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) -> &mut Self {
        self.write_u8(u8::from(v))
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) -> &mut Self {
        self.inner.update(&v.to_le_bytes());
        self
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) -> &mut Self {
        self.inner.update(&v.to_le_bytes());
        self
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) -> &mut Self {
        self.inner.update(&v.to_le_bytes());
        self
    }

    #[inline]
    pub fn write_usize(&mut self, v: usize) -> &mut Self {
        self.write_u64(v as u64)
    }

    /// Writes a length-prefixed byte slice (`u64 LE len || bytes`).
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.write_u64(bytes.len() as u64);
        self.inner.update(bytes);
        self
    }

    /// Writes a length-prefixed UTF-8 string.
    #[inline]
    pub fn write_str(&mut self, s: &str) -> &mut Self {
        self.write_bytes(s.as_bytes())
    }

    /// Writes a raw 32-byte digest directly (fixed length).
    #[inline]
    pub fn write_digest(&mut self, d: Digest) -> &mut Self {
        self.inner.update(d.as_bytes());
        self
    }

    /// Writes an algorithm-tagged `ContentHash` (`alg_id || len-prefixed digest bytes`).
    #[inline]
    pub fn write_content_hash(&mut self, h: &ContentHash) -> &mut Self {
        self.write_u8(h.alg.id()).write_bytes(&h.bytes)
    }

    /// Writes a crypto-agile `SpecHash`.
    #[inline]
    pub fn write_spec_hash(&mut self, h: &SpecHash) -> &mut Self {
        self.write_content_hash(h.as_content_hash())
    }

    /// Writes a length-prefixed slice of path segments.
    pub fn write_path(&mut self, segments: &[String]) -> &mut Self {
        self.write_usize(segments.len());
        for seg in segments {
            self.write_str(seg);
        }
        self
    }

    pub fn finish(&self) -> Digest {
        Digest::from_bytes(self.inner.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_official_test_vectors() {
        assert_eq!(
            Digest::from_bytes(blake3::hash(b"")).to_hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            Digest::from_bytes(blake3::hash(b"abc")).to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        assert_eq!(
            Digest::from_bytes(blake3::hash(&pattern_bytes(1))).to_hex(),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        assert_eq!(
            Digest::from_bytes(blake3::hash(&pattern_bytes(1024))).to_hex(),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        assert_eq!(
            Digest::from_bytes(blake3::hash(&pattern_bytes(1025))).to_hex(),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
    }

    #[test]
    fn streaming_matches_oneshot_across_chunk_boundaries() {
        let data = pattern_bytes(5000);
        let oneshot = blake3::hash(&data);
        let mut h = blake3::Blake3Hasher::new();
        for chunk in data.chunks(37) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), oneshot);
    }

    #[test]
    fn domain_separation_prevents_cross_kind_collisions() {
        let mut h1 = InterfaceHash::hasher();
        h1.write_str("payload");
        let iface = InterfaceHash::from_digest(h1.finish());

        let mut h2 = ImplHash::hasher();
        h2.write_str("payload");
        let imp = ImplHash::from_digest(h2.finish());

        assert_ne!(iface.digest(), imp.digest());
    }

    #[test]
    fn length_prefixing_prevents_concatenation_ambiguity() {
        let mut h1 = TermHash::hasher();
        h1.write_str("ab").write_str("c");

        let mut h2 = TermHash::hasher();
        h2.write_str("a").write_str("bc");

        assert_ne!(h1.finish(), h2.finish());
    }

    #[test]
    fn cas_envelope_wire_roundtrip_and_zero_parse_rehash() {
        let leaf = CasEnvelope::new(
            NodeKind::Term,
            HashAlg::Blake3_256,
            vec![],
            b"opaque-leaf-body".to_vec(),
        );
        let leaf_h = leaf.content_hash();

        let parent = CasEnvelope::new(
            NodeKind::Spec,
            HashAlg::Blake3_256,
            vec![leaf_h.clone()],
            vec![0, 0, 0, 0, 42], // references RefIdx(0) inside opaque body
        );
        let wire = parent.encode_wire();
        let decoded = CasEnvelope::decode_wire(&wire).expect("wire decode");
        assert_eq!(decoded, parent);
        assert_eq!(decoded.content_hash(), parent.content_hash());

        // Canonical `<alg>:<hex>` parsing succeeds; bare hex and shorthand aliases are rejected.
        let uri = leaf_h.to_uri_string();
        assert_eq!(ContentHash::parse(&uri).expect("parse uri"), leaf_h);
        assert_eq!(
            ContentHash::parse(&leaf_h.to_hex()),
            Err(HashError::MissingHashAlg)
        );
        assert!(ContentHash::parse(&format!("b3:{}", leaf_h.to_hex())).is_err());
        assert!(ContentHash::parse(&format!("blake3:{}", leaf_h.to_hex())).is_err());

        // Zero-parse rehash preserves opaque body verbatim while updating refs.
        let synthetic_new_leaf = HashAlg::Blake3_256.hash_bytes(b"migrated-leaf");
        let migrated = parent
            .rehash(HashAlg::Blake3_256, |old| {
                (old == &leaf_h).then(|| synthetic_new_leaf.clone())
            })
            .expect("zero-parse rehash");
        assert_eq!(migrated.body, parent.body);
        assert_eq!(migrated.refs, vec![synthetic_new_leaf]);
        assert_ne!(migrated.content_hash(), parent.content_hash());
    }

    #[test]
    fn track5_blake3_chunk_boundaries_match_b3sum_oracle() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let Ok(probe) = Command::new("b3sum").arg("--version").output() else {
            return;
        };
        assert!(probe.status.success(), "b3sum binary failed --version");

        // Test all BLAKE3 block (64B), chunk (1024B), parent-merge (2048B), and 64 KiB boundaries.
        let lengths = [
            0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 65536, 65537,
        ];
        for len in lengths {
            let mut data = vec![0u8; len];
            let mut x = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            for b in &mut data {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x & 0xff) as u8;
            }
            let ours = Digest::from_bytes(blake3::hash(&data)).to_hex();

            let mut child = Command::new("b3sum")
                .arg("--no-names")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn b3sum");
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&data)
                .expect("write stdin to b3sum");
            let out = child.wait_with_output().expect("wait b3sum");
            assert!(out.status.success(), "b3sum failed on len={len}");
            let ref_hex = String::from_utf8(out.stdout).unwrap().trim().to_string();
            assert_eq!(
                ours, ref_hex,
                "Track 5 BLAKE3 mismatch vs b3sum at len={len}"
            );
        }
    }

    #[test]
    fn track6_cas_envelope_wire_fuzzer_zero_panics_or_hangs() {
        use std::time::Instant;

        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 1,500 adversarial mutated/random byte streams into CasEnvelope::decode_wire.
        for i in 0..1500usize {
            let len = (next_u64() as usize) % 256;
            let mut bytes = vec![0u8; len];
            for b in &mut bytes {
                *b = (next_u64() & 0xff) as u8;
            }
            // Bias 1/3 of inputs with valid wire envelope header (version=1, NodeKind, HashAlg, ref_count).
            if i % 3 == 0 && bytes.len() >= 8 {
                bytes[0] = 1;
                bytes[1] = 1 + (i % NodeKind::ALL.len()) as u8;
                bytes[2] = HashAlg::Blake3_256.id();
                bytes[3..7].copy_from_slice(&((i % 4) as u32).to_le_bytes());
            }
            let t0 = Instant::now();
            if let Ok(env) = CasEnvelope::decode_wire(&bytes) {
                // Any successfully decoded envelope must roundtrip deterministically.
                let reencoded = env.encode_wire();
                let decoded2 = CasEnvelope::decode_wire(&reencoded).expect("redecode");
                assert_eq!(env, decoded2);
                assert_eq!(env.content_hash(), decoded2.content_hash());
            }
            assert!(
                t0.elapsed().as_millis() < 50,
                "CasEnvelope::decode_wire exceeded 50ms budget on fuzz case {i}"
            );
        }
    }
}
