//! Primitive output artifact trees: lazy Merkle `BlobRope` and lazy `Dir` maps.
//!
//! Preserves zero abstraction floor (any leaf is raw bit-exact bytes) while enabling
//! `O(log N)` FUSE-style random-access slicing and lazy single-file extraction from
//! whole-system expressions without evaluating untouched siblings.

use std::collections::BTreeMap;
use std::fmt;

use glam_hash::ArtifactHash;

use crate::algebra::Monoid;
use crate::eval::ObjectEvaluator;
use crate::sync::{Arc, Mutex, OnceLock};
use crate::value::{ArrayBuf, Value};

/// Maximum number of blob entries materialized by `Dir::try_collect_blobs` to defeat
/// exponential DAG zip-bombs (`2^40`-path DAG directories, `R4-S3-06`).
pub const MAX_COLLECT_BLOBS: usize = 100_000;
/// Maximum byte length of a single `Dir` entry name (`R5-S3-04`, `R5-S3-06`).
pub const MAX_DIR_ENTRY_NAME_BYTES: usize = 4096;
/// Maximum cumulative materialized path string bytes in `Dir::try_collect_blobs_bounded` (`R5-S3-06`).
pub const MAX_COLLECT_PATH_BYTES: usize = 32 * 1024 * 1024;

type LazyChunkFn = Arc<dyn Fn() -> Arc<[u8]> + Send + Sync>;

/// Validate a single `Dir` entry name against path traversal, empty names,
/// separators, control characters, and excessive length (`AUD-056`, `R5-S3-04`).
pub fn validate_dir_entry_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name == "." || name == ".." {
        return Err(format!("invalid Dir entry name '{name}'"));
    }
    if name.len() > MAX_DIR_ENTRY_NAME_BYTES {
        return Err(format!(
            "Dir entry name exceeds {MAX_DIR_ENTRY_NAME_BYTES} byte limit (len={})",
            name.len()
        ));
    }
    if name.contains('/') || name.contains('\\') || name.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!(
            "Dir entry name '{name}' contains forbidden separator or control character"
        ));
    }
    Ok(())
}

/// Lazy persistent Merkle rope of raw bytes (`O(log N)` slicing, zero-copy concat).
#[derive(Clone)]
pub enum BlobRope {
    Empty,
    Leaf {
        bytes: Arc<[u8]>,
    },
    /// Zero-copy shared leaf backed directly by a `Value::Bytes(Arc<Vec<u8>>)` (`R4-S3-01`).
    SharedLeaf {
        bytes: Arc<Vec<u8>>,
    },
    /// Deferred leaf whose generator only runs when a read overlaps this slice.
    LazyLeaf {
        len: usize,
        cache: Arc<OnceLock<Arc<[u8]>>>,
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
        BlobRope::Leaf {
            bytes: Arc::from(bytes),
        }
    }

    /// Zero-copy `O(1)` leaf sharing an existing `Arc<Vec<u8>>` without cloning (`R4-S3-01`).
    pub fn from_arc_bytes(bytes: Arc<Vec<u8>>) -> Self {
        if bytes.is_empty() {
            return BlobRope::Empty;
        }
        BlobRope::SharedLeaf { bytes }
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
                let len = left
                    .len()
                    .checked_add(right.len())
                    .expect("BlobRope byte length overflow");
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
            BlobRope::SharedLeaf { bytes } => bytes.len(),
            BlobRope::LazyLeaf { len, .. } => *len,
            BlobRope::Concat { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Stable address identity key when this `BlobRope` is a single `Arc`-backed leaf
    /// (`Leaf` or `SharedLeaf`), allowing extractors to deduplicate hashing and cache writes
    /// across DAG-shared directory entries (`R16-HC-06`, `R17-S3-L3`).
    #[inline]
    pub fn shared_leaf_key(&self) -> Option<(u8, usize, usize)> {
        match self {
            BlobRope::Leaf { bytes } => {
                Some((0u8, Arc::as_ptr(bytes) as *const u8 as usize, bytes.len()))
            }
            BlobRope::SharedLeaf { bytes } => Some((1u8, Arc::as_ptr(bytes) as usize, bytes.len())),
            _ => None,
        }
    }

    /// Borrow contiguous bytes directly without cloning when this `BlobRope` is `Empty`, `Leaf`,
    /// or `SharedLeaf` (`R16-HC-06`).
    #[inline]
    pub fn as_contiguous_slice(&self) -> Option<&[u8]> {
        match self {
            BlobRope::Empty => Some(&[]),
            BlobRope::Leaf { bytes } => Some(bytes.as_ref()),
            BlobRope::SharedLeaf { bytes } => Some(bytes.as_slice()),
            _ => None,
        }
    }

    /// Read `[offset .. offset + count]` in `O(height + count)` time, forcing ONLY
    /// lazy leaves that actually intersect the requested byte range!
    pub fn read_slice(&self, offset: usize, count: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(count.min(self.len().saturating_sub(offset)));
        self.read_into(offset, count, &mut out);
        out
    }

    fn force_lazy_leaf<'a>(
        len: usize,
        cache: &'a OnceLock<Arc<[u8]>>,
        thunk: &LazyChunkFn,
    ) -> &'a Arc<[u8]> {
        cache.get_or_init(|| {
            let raw = thunk();
            if raw.len() == len {
                raw
            } else {
                // Guarantee `len() == to_bytes().len() == stream_raw()` length (AUD-060).
                let mut fixed = raw.to_vec();
                fixed.resize(len, 0);
                Arc::from(fixed)
            }
        })
    }

    fn read_into(&self, offset: usize, count: usize, out: &mut Vec<u8>) {
        // Explicit stack prevents stack overflow on deeply skewed `BlobRope::Concat` trees (`R2-S3-10`).
        let mut stack = vec![(self, offset, count)];
        while let Some((node, off, cnt)) = stack.pop() {
            if cnt == 0 || off >= node.len() {
                continue;
            }
            match node {
                BlobRope::Empty => {}
                BlobRope::Leaf { bytes } => {
                    let end = off.saturating_add(cnt).min(bytes.len());
                    out.extend_from_slice(&bytes[off..end]);
                }
                BlobRope::SharedLeaf { bytes } => {
                    let end = off.saturating_add(cnt).min(bytes.len());
                    out.extend_from_slice(&bytes[off..end]);
                }
                BlobRope::LazyLeaf { len, cache, thunk } => {
                    let bytes = Self::force_lazy_leaf(*len, cache, thunk);
                    let end = off.saturating_add(cnt).min(bytes.len());
                    out.extend_from_slice(&bytes[off..end]);
                }
                BlobRope::Concat { left, right, .. } => {
                    let l_len = left.len();
                    if off < l_len {
                        let take_left = cnt.min(l_len - off);
                        let remaining = cnt - take_left;
                        if remaining > 0 {
                            stack.push((right.as_ref(), 0, remaining));
                        }
                        stack.push((left.as_ref(), off, take_left));
                    } else {
                        stack.push((right.as_ref(), off - l_len, cnt));
                    }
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
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                BlobRope::Empty => {}
                BlobRope::Leaf { bytes } => hasher.update(bytes),
                BlobRope::SharedLeaf { bytes } => hasher.update(bytes),
                BlobRope::LazyLeaf { len, cache, thunk } => {
                    let bytes = Self::force_lazy_leaf(*len, cache, thunk);
                    hasher.update(bytes);
                }
                BlobRope::Concat { left, right, .. } => {
                    stack.push(right.as_ref());
                    stack.push(left.as_ref());
                }
            }
        }
    }
}

impl Drop for BlobRope {
    fn drop(&mut self) {
        // Iterative drop prevents stack overflow on deeply skewed `Concat` chains (`R2-S3-10`).
        if !matches!(self, BlobRope::Concat { .. }) {
            return;
        }
        let empty = Arc::new(BlobRope::Empty);
        let mut stack = Vec::new();
        if let BlobRope::Concat { left, right, .. } = self {
            stack.push(std::mem::replace(left, Arc::clone(&empty)));
            stack.push(std::mem::replace(right, Arc::clone(&empty)));
        }
        while let Some(mut arc) = stack.pop() {
            if let Some(inner) = Arc::get_mut(&mut arc)
                && let BlobRope::Concat { left, right, .. } = inner
            {
                stack.push(std::mem::replace(left, Arc::clone(&empty)));
                stack.push(std::mem::replace(right, Arc::clone(&empty)));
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

/// Primitive output artifact node: either a lazy `BlobRope` or an `Arc`-shared lazy `Dir` (`R5-S3-04`).
#[derive(Clone)]
pub enum Artifact {
    Blob(BlobRope),
    Dir(Arc<Dir>),
}

impl Artifact {
    pub fn dir(d: Dir) -> Self {
        Artifact::Dir(Arc::new(d))
    }
}

type LazyArtifactFn = Box<dyn FnOnce() -> Result<Artifact, String> + Send + Sync>;

pub(crate) enum LazyThunk {
    Generic(LazyArtifactFn),
    /// Drainable evaluator lazy-blob payload so `Value::drop` and `Dir::drop` tear down
    /// arbitrary-depth `Dir -> LazyArtifact -> LazyHandle -> Dir` chains in `O(1)` stack (`R4-S3-02`)!
    EvalLazyBlob {
        ev: Arc<ObjectEvaluator>,
        /// Always a `Value::Lazy(Arc<LazyHandle>)`.
        handle: Value,
    },
    /// Sentinel left behind if the thunk panicked during initialization (`R1H-HB-10`).
    Panicked,
}

struct LazyArtifactInner {
    cache: OnceLock<Result<Artifact, String>>,
    thunk: Mutex<Option<LazyThunk>>,
}

/// Deferred entry inside a `Dir`—only evaluated when that path is opened/extracted!
///
/// Propagates evaluation errors explicitly (never caching silent 0-byte blobs on failure, AUD-057)
/// and drops its closure/handle iteratively upon forcing to release captured state without recursion.
#[derive(Clone)]
pub struct LazyArtifact {
    inner: Arc<LazyArtifactInner>,
}

impl LazyArtifact {
    pub fn eager(art: Artifact) -> Self {
        let cache = OnceLock::new();
        let _ = cache.set(Ok(art));
        Self {
            inner: Arc::new(LazyArtifactInner {
                cache,
                thunk: Mutex::new(None),
            }),
        }
    }

    pub fn lazy<F>(generator: F) -> Self
    where
        F: FnOnce() -> Artifact + Send + Sync + 'static,
    {
        Self::lazy_fallible(move || Ok(generator()))
    }

    pub fn lazy_fallible<F>(generator: F) -> Self
    where
        F: FnOnce() -> Result<Artifact, String> + Send + Sync + 'static,
    {
        Self {
            inner: Arc::new(LazyArtifactInner {
                cache: OnceLock::new(),
                thunk: Mutex::new(Some(LazyThunk::Generic(Box::new(generator)))),
            }),
        }
    }

    /// Construct a lazy `Bytes` entry evaluated via `ObjectEvaluator` with a drainable
    /// `Value::Lazy` handle so deep unforced `Dir` chains never overflow the Rust call stack (`R4-S3-02`).
    pub(crate) fn lazy_eval_blob(ev: Arc<ObjectEvaluator>, handle: Value) -> Self {
        Self {
            inner: Arc::new(LazyArtifactInner {
                cache: OnceLock::new(),
                thunk: Mutex::new(Some(LazyThunk::EvalLazyBlob { ev, handle })),
            }),
        }
    }

    /// Force this entry, propagating any evaluation error rather than fabricating empty bytes (AUD-057).
    pub fn try_get(&self) -> Result<&Artifact, String> {
        let res = self.inner.cache.get_or_init(|| {
            // `R1H-HB-10`: replace with `Panicked` before executing so if the thunk unwinds,
            // subsequent callers see a truthful `"lazy artifact thunk panicked"` error!
            let thunk = self
                .inner
                .thunk
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replace(LazyThunk::Panicked);
            let out = match thunk {
                Some(LazyThunk::Generic(f)) => f(),
                Some(LazyThunk::EvalLazyBlob { ev, handle }) => {
                    let res = match &handle {
                        Value::Lazy(lh) => match ev.force_lazy_handle(lh) {
                            Ok(v) if matches!(v, Value::Bytes(_)) => Ok(Artifact::Blob(
                                BlobRope::from_arc_bytes(v.into_bytes_arc().unwrap()),
                            )),
                            Ok(other) => Err(format!(
                                "lazy Dir entry expected Bytes, evaluated to {other}"
                            )),
                            Err(e) => Err(e.to_string()),
                        },
                        other => Err(format!(
                            "lazy Dir entry expected Lazy handle, found {other}"
                        )),
                    };
                    // `handle` drops via `Value::drop` -> unified iterative queue (`O(1)` stack)!
                    drop(handle);
                    res
                }
                Some(LazyThunk::Panicked) => Err("lazy artifact thunk panicked".into()),
                None => Err("lazy artifact thunk missing".into()),
            };
            *self.inner.thunk.lock().unwrap_or_else(|e| e.into_inner()) = None;
            out
        });
        match res {
            Ok(a) => Ok(a),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn get(&self) -> &Artifact {
        self.try_get()
            .expect("LazyArtifact evaluation failed (use try_get for fallible lazy thunks)")
    }
}

/// Lazy persistent directory tree (`Name -> LazyArtifact`) suitable for FUSE/LSP/IDE slicing.
#[derive(Clone, Default)]
pub struct Dir {
    entries: BTreeMap<String, LazyArtifact>,
    key_bytes: usize,
}

impl Dir {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert an entry after validating `name` against path traversal and control chars (AUD-056).
    pub fn try_insert(
        &mut self,
        name: impl Into<String>,
        entry: LazyArtifact,
    ) -> Result<(), String> {
        let name = name.into();
        validate_dir_entry_name(&name)?;
        let add_len = name.len();
        if self.entries.insert(name, entry).is_none() {
            self.key_bytes = self.key_bytes.saturating_add(add_len);
        }
        Ok(())
    }

    pub fn insert(&mut self, name: impl Into<String>, entry: LazyArtifact) {
        self.try_insert(name, entry)
            .expect("Dir::insert called with invalid entry name");
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Cumulative UTF-8 byte length of all direct entry names in this `Dir` (`R5-S3-04`).
    pub fn key_bytes(&self) -> usize {
        self.key_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// List entry names without forcing any entry's thunk!
    pub fn list_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Lazily resolve `path` iteratively (`O(1)` Rust stack, `R4-S3-06`), propagating any
    /// lazy-thunk evaluation error explicitly (AUD-057).
    pub fn try_open_path(&self, path: &[&str]) -> Result<Option<Artifact>, String> {
        if path.is_empty() {
            return Ok(None);
        }
        let mut cur_dir: &Dir = self;
        for (i, &seg) in path.iter().enumerate() {
            let Some(lazy_entry) = cur_dir.entries.get(seg) else {
                return Ok(None);
            };
            let entry = lazy_entry.try_get()?;
            if i + 1 == path.len() {
                return Ok(Some(entry.clone()));
            }
            match entry {
                Artifact::Dir(sub) => cur_dir = sub,
                Artifact::Blob(_) => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Lazily resolve a path like `&["bin", "fn_0042"]`, evaluating ONLY entries along that path.
    pub fn open_path(&self, path: &[&str]) -> Option<Artifact> {
        self.try_open_path(path).ok().flatten()
    }

    /// Deterministic BLAKE3-256 `ArtifactHash` of this directory tree (propagating thunk errors).
    /// Fully iterative with `Arc` DAG memoization so deep/shared `Dir` DAGs hash in `O(unique nodes)`
    /// and `O(1)` Rust stack (`R3-S3-04`).
    pub fn try_content_hash(&self) -> Result<ArtifactHash, String> {
        use std::collections::HashMap;
        struct Frame<'a> {
            entry_key: Option<(u8, usize)>,
            dir_key: Option<(u8, usize)>,
            hasher: glam_hash::blake3::Blake3Hasher,
            entries: Vec<(&'a str, &'a LazyArtifact)>,
            next_idx: usize,
        }
        fn new_frame<'a>(
            entry_key: Option<(u8, usize)>,
            dir_key: Option<(u8, usize)>,
            dir: &'a Dir,
        ) -> Frame<'a> {
            let mut hasher = glam_hash::blake3::Blake3Hasher::new();
            hasher.update(ArtifactHash::DOMAIN_TAG);
            hasher.update(&[1u8]); // Dir discriminator
            hasher.update(&(dir.entries.len() as u64).to_le_bytes());
            let entries: Vec<(&'a str, &'a LazyArtifact)> =
                dir.entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Frame {
                entry_key,
                dir_key,
                hasher,
                entries,
                next_idx: 0,
            }
        }
        // Memoize by `(kind, ptr)` across LazyArtifact (0), Arc<Dir> (1), and BlobRope::SharedLeaf (2) (`R6-S3-05`)!
        let mut memo: HashMap<(u8, usize), ArtifactHash> = HashMap::new();
        let mut stack: Vec<Frame<'_>> = vec![new_frame(None, None, self)];
        loop {
            let next_action = {
                let top = stack.last_mut().unwrap();
                if top.next_idx < top.entries.len() {
                    let (name, entry) = top.entries[top.next_idx];
                    top.next_idx += 1;
                    top.hasher.update(&(name.len() as u64).to_le_bytes());
                    top.hasher.update(name.as_bytes());
                    let entry_key = (0u8, Arc::as_ptr(&entry.inner) as usize);
                    if let Some(&cached) = memo.get(&entry_key) {
                        top.hasher.update(cached.digest().as_bytes());
                        None
                    } else {
                        Some((entry_key, entry))
                    }
                } else {
                    let finished = stack.pop().unwrap();
                    let h = ArtifactHash::from_digest(glam_hash::Digest::from_bytes(
                        finished.hasher.finalize(),
                    ));
                    if let Some(k) = finished.entry_key {
                        memo.insert(k, h);
                    }
                    if let Some(dk) = finished.dir_key {
                        memo.insert(dk, h);
                    }
                    if let Some(parent) = stack.last_mut() {
                        parent.hasher.update(h.digest().as_bytes());
                        None
                    } else {
                        return Ok(h);
                    }
                }
            };
            if let Some((entry_key, entry)) = next_action {
                match entry.try_get()? {
                    Artifact::Blob(b) => {
                        let h = match b {
                            BlobRope::SharedLeaf { bytes } => {
                                let blob_key = (2u8, Arc::as_ptr(bytes) as usize);
                                if let Some(&cached) = memo.get(&blob_key) {
                                    cached
                                } else {
                                    let computed = b.content_hash();
                                    memo.insert(blob_key, computed);
                                    computed
                                }
                            }
                            BlobRope::Leaf { bytes } => {
                                let blob_key = (3u8, Arc::as_ptr(bytes) as *const u8 as usize);
                                if let Some(&cached) = memo.get(&blob_key) {
                                    cached
                                } else {
                                    let computed = b.content_hash();
                                    memo.insert(blob_key, computed);
                                    computed
                                }
                            }
                            _ => b.content_hash(),
                        };
                        memo.insert(entry_key, h);
                        stack
                            .last_mut()
                            .unwrap()
                            .hasher
                            .update(h.digest().as_bytes());
                    }
                    Artifact::Dir(sub) => {
                        let dir_key = (1u8, Arc::as_ptr(sub) as usize);
                        if let Some(&cached) = memo.get(&dir_key) {
                            memo.insert(entry_key, cached);
                            stack
                                .last_mut()
                                .unwrap()
                                .hasher
                                .update(cached.digest().as_bytes());
                        } else {
                            stack.push(new_frame(Some(entry_key), Some(dir_key), sub));
                        }
                    }
                }
            }
        }
    }

    /// Deterministic BLAKE3-256 `ArtifactHash` of this directory tree.
    pub fn content_hash(&self) -> ArtifactHash {
        match self.try_content_hash() {
            Ok(h) => h,
            Err(err) => {
                // Distinguish failed dirs deterministically by structure + error message (`R2-S3-Low4`).
                let mut hasher = glam_hash::blake3::Blake3Hasher::new();
                hasher.update(ArtifactHash::DOMAIN_TAG);
                hasher.update(&[0xFFu8]);
                hasher.update(&(self.entries.len() as u64).to_le_bytes());
                for name in self.entries.keys() {
                    hasher.update(&(name.len() as u64).to_le_bytes());
                    hasher.update(name.as_bytes());
                }
                hasher.update(err.as_bytes());
                ArtifactHash::from_digest(glam_hash::Digest::from_bytes(hasher.finalize()))
            }
        }
    }

    /// Iteratively collect all `(path_segments, BlobRope)` leaves in sorted order up to
    /// `max_entries`, bounding depth and cumulative path bytes to defeat DAG path bombs (`R3-S3-04`, `R4-S3-06`, `R5-S3-06`).
    pub fn try_collect_blobs_bounded(
        &self,
        max_entries: usize,
    ) -> Result<Vec<(Vec<String>, BlobRope)>, String> {
        struct CollectFrame<'a> {
            entries: Vec<(&'a str, &'a LazyArtifact)>,
            next_idx: usize,
            pushed_name: bool,
        }
        let mut out = Vec::new();
        let mut visited_dirs: usize = 1;
        let max_dirs = max_entries.saturating_mul(2).max(256);
        let mut prefix: Vec<String> = Vec::new();
        let mut prefix_bytes: usize = 0;
        let mut total_path_bytes: usize = 0;
        let mut stack = vec![CollectFrame {
            entries: self.entries.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            next_idx: 0,
            pushed_name: false,
        }];
        while let Some(top) = stack.last_mut() {
            if top.next_idx < top.entries.len() {
                let (name, entry) = top.entries[top.next_idx];
                top.next_idx += 1;
                validate_dir_entry_name(name)?;
                match entry.try_get()? {
                    Artifact::Blob(b) => {
                        if out.len() >= max_entries {
                            return Err(format!(
                                "Dir exceeds maximum collectable blob entry limit ({max_entries})"
                            ));
                        }
                        let leaf_path_bytes = prefix_bytes
                            .saturating_add(name.len())
                            .saturating_add(prefix.len().saturating_add(1).saturating_mul(24));
                        total_path_bytes = total_path_bytes.saturating_add(leaf_path_bytes);
                        if total_path_bytes > MAX_COLLECT_PATH_BYTES {
                            return Err(format!(
                                "Dir exceeds maximum collectable path byte limit ({MAX_COLLECT_PATH_BYTES})"
                            ));
                        }
                        let mut full = prefix.clone();
                        full.push(name.to_string());
                        out.push((full, b.clone()));
                    }
                    Artifact::Dir(sub) => {
                        visited_dirs = visited_dirs.saturating_add(1);
                        if visited_dirs > max_dirs {
                            return Err(format!(
                                "Dir exceeds maximum collectable directory traversal limit ({max_dirs})"
                            ));
                        }
                        // Enforce `MAX_COLLECT_PATH_BYTES` during `Dir` descent as well so
                        // empty-Dir trees with huge names cannot OOM `prefix` (`R7-S3-L2`).
                        let next_prefix_bytes = prefix_bytes.saturating_add(name.len());
                        total_path_bytes = total_path_bytes
                            .saturating_add(name.len())
                            .saturating_add(24);
                        if next_prefix_bytes > MAX_COLLECT_PATH_BYTES
                            || total_path_bytes > MAX_COLLECT_PATH_BYTES
                        {
                            return Err(format!(
                                "Dir exceeds maximum collectable path byte limit ({MAX_COLLECT_PATH_BYTES})"
                            ));
                        }
                        prefix_bytes = next_prefix_bytes;
                        prefix.push(name.to_string());
                        stack.push(CollectFrame {
                            entries: sub.entries.iter().map(|(k, v)| (k.as_str(), v)).collect(),
                            next_idx: 0,
                            pushed_name: true,
                        });
                    }
                }
            } else {
                let done = stack.pop().unwrap();
                if done.pushed_name
                    && let Some(popped) = prefix.pop()
                {
                    prefix_bytes = prefix_bytes.saturating_sub(popped.len());
                }
            }
        }
        Ok(out)
    }

    /// Iteratively collect all `(path_segments, BlobRope)` leaves in sorted order (capped at
    /// `MAX_COLLECT_BLOBS`), propagating errors in `O(1)` Rust stack (`R3-S3-04`, `R4-S3-06`).
    pub fn try_collect_blobs(&self) -> Result<Vec<(Vec<String>, BlobRope)>, String> {
        self.try_collect_blobs_bounded(MAX_COLLECT_BLOBS)
    }

    /// Recursively collect all `(path_segments, BlobRope)` leaves in sorted order.
    pub fn collect_blobs(&self) -> Vec<(Vec<String>, BlobRope)> {
        self.try_collect_blobs()
            .expect("Dir::collect_blobs failed (use try_collect_blobs for fallible lazy thunks)")
    }

    pub(crate) fn take_entries(&mut self) -> BTreeMap<String, LazyArtifact> {
        std::mem::take(&mut self.entries)
    }
}

/// Unified iterative destructor tearing down arbitrarily nested `Value` / `Dir` / `LazyArtifact`
/// / `LazyHandle` graphs in `O(1)` Rust call stack (zero mutual recursion, `R4-S3-02`)!
pub(crate) fn drop_values_and_dirs(
    mut vals: Vec<Value>,
    mut dir_maps: Vec<BTreeMap<String, LazyArtifact>>,
) {
    loop {
        if let Some(mut v) = vals.pop() {
            match &mut v {
                Value::Pair(arc) => {
                    if let Some((a, b)) = Arc::get_mut(arc) {
                        vals.push(std::mem::replace(a, Value::Erased));
                        vals.push(std::mem::replace(b, Value::Erased));
                    }
                }
                Value::Data { fields, .. } => {
                    if let Some(fs) = Arc::get_mut(fields) {
                        for child in fs.drain(..) {
                            vals.push(child);
                        }
                    }
                }
                Value::Lazy(arc) => {
                    if let Some(lh) = Arc::get_mut(arc) {
                        for child in lh.env_data.drain(..) {
                            vals.push(child);
                        }
                    }
                }
                Value::Array(arc_buf) => {
                    if let Some(ArrayBuf::Generic { items, .. }) = Arc::get_mut(arc_buf) {
                        for child in items.drain(..) {
                            vals.push(child);
                        }
                    }
                }
                Value::Dir(arc_dir) => {
                    if let Some(d) = Arc::get_mut(arc_dir)
                        && !d.entries.is_empty()
                    {
                        dir_maps.push(std::mem::take(&mut d.entries));
                    }
                }
                _ => {}
            }
            // `v`'s owned children have been drained, so dropping `v` here does zero recursion.
        } else if let Some(map) = dir_maps.pop() {
            for (_, mut lazy) in map {
                if let Some(inner) = Arc::get_mut(&mut lazy.inner) {
                    if let Some(Ok(Artifact::Dir(sub_arc))) = inner.cache.get_mut()
                        && let Some(sub) = Arc::get_mut(sub_arc)
                        && !sub.entries.is_empty()
                    {
                        dir_maps.push(std::mem::take(&mut sub.entries));
                    }
                    let mut guard = inner.thunk.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(LazyThunk::EvalLazyBlob { handle, .. }) = guard.take() {
                        vals.push(handle);
                    }
                }
            }
        } else {
            break;
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        drop_values_and_dirs(Vec::new(), vec![std::mem::take(&mut self.entries)]);
    }
}

impl Artifact {
    pub fn try_content_hash(&self) -> Result<ArtifactHash, String> {
        match self {
            Artifact::Blob(b) => Ok(b.content_hash()),
            Artifact::Dir(d) => d.try_content_hash(),
        }
    }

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
            BlobRope::SharedLeaf { bytes } => write!(f, "BlobRope::SharedLeaf({} B)", bytes.len()),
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
        if let Some(val) = self.inner.cache.get() {
            f.debug_tuple("LazyArtifact::Forced").field(val).finish()
        } else {
            write!(f, "LazyArtifact::Pending")
        }
    }
}

impl fmt::Debug for Dir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MAX_SHOWN: usize = 32;
        const MAX_NAME_BYTES: usize = 64;
        let total = self.entries.len();
        let mut names: Vec<String> = self
            .entries
            .keys()
            .take(MAX_SHOWN)
            .map(|k| {
                if k.len() > MAX_NAME_BYTES {
                    let mut end = MAX_NAME_BYTES;
                    while !k.is_char_boundary(end) {
                        end -= 1;
                    }
                    format!("{}...", &k[..end])
                } else {
                    k.clone()
                }
            })
            .collect();
        if total > MAX_SHOWN {
            names.push(format!("... (+{} more)", total - MAX_SHOWN));
        }
        f.debug_struct("Dir")
            .field("len", &total)
            .field("entries", &names)
            .finish()
    }
}
