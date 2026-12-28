//! Primitive output artifact trees: lazy Merkle `BlobRope` and lazy `Dir` maps.
//!
//! Preserves zero abstraction floor (any leaf is raw bit-exact bytes) while enabling
//! `O(log N)` FUSE-style random-access slicing and lazy single-file extraction from
//! whole-system expressions without evaluating untouched siblings.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

use glam_hash::ArtifactHash;

use crate::algebra::Monoid;

type LazyChunkFn = Arc<dyn Fn() -> Arc<[u8]> + Send + Sync>;

/// Lazy persistent Merkle rope of raw bytes (`O(log N)` slicing, zero-copy concat).
#[derive(Clone)]
pub enum BlobRope {
    Empty,
    Leaf {
        bytes: Arc<[u8]>,
        hash: ArtifactHash,
    },
    /// Deferred leaf whose generator only runs when a read overlaps this slice.
    LazyLeaf {
        len: usize,
        cache: Arc<OnceLock<(Arc<[u8]>, ArtifactHash)>>,
        thunk: LazyChunkFn,
    },
    Concat {
        left: Arc<BlobRope>,
        right: Arc<BlobRope>,
        len: usize,
    },
}

impl BlobRope {
    pub fn empty() -> Self {
        BlobRope::Empty
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        if bytes.is_empty() {
            return BlobRope::Empty;
        }
        let hash = hash_leaf(&bytes);
        BlobRope::Leaf {
            bytes: Arc::from(bytes),
            hash,
        }
    }

    /// Construct a lazy leaf with known byte length `len` whose generator is only
    /// invoked if bytes inside this leaf are demanded.
    pub fn lazy<F>(len: usize, generator: F) -> Self
    where
        F: Fn() -> Vec<u8> + Send + Sync + 'static,
    {
        if len == 0 {
            return BlobRope::Empty;
        }
        BlobRope::LazyLeaf {
            len,
            cache: Arc::new(OnceLock::new()),
            thunk: Arc::new(move || Arc::from(generator())),
        }
    }

    pub fn concat(left: BlobRope, right: BlobRope) -> Self {
        match (&left, &right) {
            (BlobRope::Empty, _) => right,
            (_, BlobRope::Empty) => left,
            _ => {
                let len = left.len() + right.len();
                BlobRope::Concat {
                    left: Arc::new(left),
                    right: Arc::new(right),
                    len,
                }
            }
        }
    }

    /// Build a balanced binary Merkle rope from a sequence of chunks (`O(log N)` height!).
    pub fn from_chunks(chunks: Vec<BlobRope>) -> Self {
        if chunks.is_empty() {
            return BlobRope::Empty;
        }
        let mut level = chunks;
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut it = level.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    next.push(BlobRope::concat(a, b));
                } else {
                    next.push(a);
                }
            }
            level = next;
        }
        level.pop().unwrap_or(BlobRope::Empty)
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            BlobRope::Empty => 0,
            BlobRope::Leaf { bytes, .. } => bytes.len(),
            BlobRope::LazyLeaf { len, .. } => *len,
            BlobRope::Concat { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read `[offset .. offset + count]` in `O(height + count)` time, forcing ONLY
    /// lazy leaves that actually intersect the requested byte range!
    pub fn read_slice(&self, offset: usize, count: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(count.min(self.len().saturating_sub(offset)));
        self.read_into(offset, count, &mut out);
        out
    }

    fn read_into(&self, offset: usize, count: usize, out: &mut Vec<u8>) {
        if count == 0 || offset >= self.len() {
            return;
        }
        match self {
            BlobRope::Empty => {}
            BlobRope::Leaf { bytes, .. } => {
                let end = (offset + count).min(bytes.len());
                out.extend_from_slice(&bytes[offset..end]);
            }
            BlobRope::LazyLeaf { cache, thunk, .. } => {
                let (bytes, _) = cache.get_or_init(|| {
                    let b = thunk();
                    let h = hash_leaf(&b);
                    (b, h)
                });
                let end = (offset + count).min(bytes.len());
                out.extend_from_slice(&bytes[offset..end]);
            }
            BlobRope::Concat { left, right, .. } => {
                let l_len = left.len();
                if offset < l_len {
                    let take_left = count.min(l_len - offset);
                    left.read_into(offset, take_left, out);
                    let remaining = count - take_left;
                    if remaining > 0 {
                        right.read_into(0, remaining, out);
                    }
                } else {
                    right.read_into(offset - l_len, count, out);
                }
            }
        }
    }

    /// Materialize the full byte sequence.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.read_slice(0, self.len())
    }

    /// Exact representation-independent BLAKE3-256 `ArtifactHash` over the flattened bytes.
    ///
    /// Identical regardless of rope chunking or parallel tree shape (`1-core == N-core`).
    pub fn content_hash(&self) -> ArtifactHash {
        let mut hasher = glam_hash::blake3::Blake3Hasher::new();
        hasher.update(ArtifactHash::DOMAIN_TAG);
        hasher.update(&[0u8]); // Blob discriminator
        self.stream_raw(&mut hasher);
        ArtifactHash::from_digest(glam_hash::Digest::from_bytes(hasher.finalize()))
    }

    fn stream_raw(&self, hasher: &mut glam_hash::blake3::Blake3Hasher) {
        match self {
            BlobRope::Empty => {}
            BlobRope::Leaf { bytes, .. } => hasher.update(bytes),
            BlobRope::LazyLeaf { cache, thunk, .. } => {
                let (bytes, _) = cache.get_or_init(|| {
                    let b = thunk();
                    let lh = hash_leaf(&b);
                    (b, lh)
                });
                hasher.update(bytes);
            }
            BlobRope::Concat { left, right, .. } => {
                left.stream_raw(hasher);
                right.stream_raw(hasher);
            }
        }
    }
}

impl Monoid for BlobRope {
    fn empty() -> Self {
        BlobRope::Empty
    }

    fn combine(self, other: Self) -> Self {
        BlobRope::concat(self, other)
    }
}

fn hash_leaf(bytes: &[u8]) -> ArtifactHash {
    ArtifactHash::from_digest(glam_hash::Digest::from_bytes(glam_hash::blake3::hash(
        bytes,
    )))
}

/// Primitive output artifact node: either a lazy `BlobRope` or a lazy `Dir`.
#[derive(Clone)]
pub enum Artifact {
    Blob(BlobRope),
    Dir(Dir),
}

type LazyArtifactFn = Arc<dyn Fn() -> Artifact + Send + Sync>;

/// Deferred entry inside a `Dir`—only evaluated when that path is opened/extracted!
#[derive(Clone)]
pub struct LazyArtifact {
    cache: Arc<OnceLock<Artifact>>,
    thunk: LazyArtifactFn,
}

impl LazyArtifact {
    pub fn eager(art: Artifact) -> Self {
        let cache = Arc::new(OnceLock::new());
        let _ = cache.set(art);
        Self {
            cache,
            thunk: Arc::new(|| Artifact::Blob(BlobRope::Empty)),
        }
    }

    pub fn lazy<F>(generator: F) -> Self
    where
        F: Fn() -> Artifact + Send + Sync + 'static,
    {
        Self {
            cache: Arc::new(OnceLock::new()),
            thunk: Arc::new(generator),
        }
    }

    pub fn get(&self) -> &Artifact {
        self.cache.get_or_init(|| (self.thunk)())
    }
}

/// Lazy persistent directory tree (`Name -> LazyArtifact`) suitable for FUSE/LSP/IDE slicing.
#[derive(Clone, Default)]
pub struct Dir {
    entries: BTreeMap<String, LazyArtifact>,
}

impl Dir {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, entry: LazyArtifact) {
        self.entries.insert(name.into(), entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// List entry names without forcing any entry's thunk!
    pub fn list_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Lazily resolve a path like `&["bin", "fn_0042"]`, evaluating ONLY entries along that path.
    pub fn open_path(&self, path: &[&str]) -> Option<Artifact> {
        let (&first, rest) = path.split_first()?;
        let entry = self.entries.get(first)?.get();
        if rest.is_empty() {
            return Some(entry.clone());
        }
        match entry {
            Artifact::Dir(sub) => sub.open_path(rest),
            Artifact::Blob(_) => None,
        }
    }

    /// Deterministic BLAKE3-256 `ArtifactHash` of this directory tree.
    pub fn content_hash(&self) -> ArtifactHash {
        let mut hasher = glam_hash::blake3::Blake3Hasher::new();
        hasher.update(ArtifactHash::DOMAIN_TAG);
        hasher.update(&[1u8]); // Dir discriminator
        hasher.update(&(self.entries.len() as u64).to_le_bytes());
        for (name, entry) in &self.entries {
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(entry.get().content_hash().digest().as_bytes());
        }
        ArtifactHash::from_digest(glam_hash::Digest::from_bytes(hasher.finalize()))
    }

    /// Recursively collect all `(path_segments, BlobRope)` leaves in sorted order.
    pub fn collect_blobs(&self) -> Vec<(Vec<String>, BlobRope)> {
        let mut out = Vec::new();
        self.collect_blobs_rec(&mut Vec::new(), &mut out);
        out
    }

    fn collect_blobs_rec(&self, prefix: &mut Vec<String>, out: &mut Vec<(Vec<String>, BlobRope)>) {
        for (name, entry) in &self.entries {
            prefix.push(name.clone());
            match entry.get() {
                Artifact::Blob(b) => out.push((prefix.clone(), b.clone())),
                Artifact::Dir(sub) => sub.collect_blobs_rec(prefix, out),
            }
            prefix.pop();
        }
    }
}

impl Artifact {
    pub fn content_hash(&self) -> ArtifactHash {
        match self {
            Artifact::Blob(b) => b.content_hash(),
            Artifact::Dir(d) => d.content_hash(),
        }
    }
}

impl fmt::Debug for BlobRope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlobRope::Empty => write!(f, "BlobRope::Empty"),
            BlobRope::Leaf { bytes, .. } => write!(f, "BlobRope::Leaf({} B)", bytes.len()),
            BlobRope::LazyLeaf { len, .. } => write!(f, "BlobRope::LazyLeaf({len} B)"),
            BlobRope::Concat { len, .. } => write!(f, "BlobRope::Concat({len} B)"),
        }
    }
}

impl fmt::Debug for Artifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Artifact::Blob(b) => f.debug_tuple("Artifact::Blob").field(b).finish(),
            Artifact::Dir(d) => f.debug_tuple("Artifact::Dir").field(d).finish(),
        }
    }
}

impl fmt::Debug for LazyArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(val) = self.cache.get() {
            f.debug_tuple("LazyArtifact::Forced").field(val).finish()
        } else {
            write!(f, "LazyArtifact::Pending")
        }
    }
}

impl fmt::Debug for Dir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        f.debug_struct("Dir").field("entries", &names).finish()
    }
}
