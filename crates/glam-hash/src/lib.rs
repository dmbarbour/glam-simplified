//! Domain-separated canonical binary encoding and typed content hashes for `glam`.
//!
//! All hashes are BLAKE3-256 digests over explicitly length-prefixed,
//! domain-tagged canonical byte streams so two distinct node kinds can never
//! collide and serialization is 100% platform-independent.

pub mod blake3;

use core::fmt;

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

define_hash_type!(
    /// Content hash of an immutable open object `SpecNode`.
    SpecHash,
    b"glam:spec:v1"
);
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
        // Empty string
        assert_eq!(
            Digest::from_bytes(blake3::hash(b"")).to_hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // "abc"
        assert_eq!(
            Digest::from_bytes(blake3::hash(b"abc")).to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        // Official BLAKE3 spec pattern (i % 251)
        assert_eq!(
            Digest::from_bytes(blake3::hash(&pattern_bytes(1))).to_hex(),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        // Single full chunk (1024 bytes)
        assert_eq!(
            Digest::from_bytes(blake3::hash(&pattern_bytes(1024))).to_hex(),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        // Two chunks (1025 bytes) -> exercises parent Merkle node merge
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
        let mut h1 = SpecHash::hasher();
        h1.write_str("ab").write_str("c");

        let mut h2 = SpecHash::hasher();
        h2.write_str("a").write_str("bc");

        assert_ne!(h1.finish(), h2.finish());
    }
}
