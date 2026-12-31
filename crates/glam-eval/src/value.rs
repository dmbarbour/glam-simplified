//! Pure first-order runtime values for the erased `glam-eval` staged evaluator.
//!
//! By construction (`DataAndAcceleration.md`), `Value` contains **zero escaping runtime
//! closures**: every runtime value is hashable, serializable, inspectable first-order data
//! (unboxed flat scalars/arrays, inductive `data`, records, `Bytes`/`Str`, lazy CAS handles,
//! or Merkle `Dir`/`BlobRope` artifacts).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use glam_hash::{CanonicalHasher, Digest, SpecHash};
use glam_kernel::{IntKind, Term};
use glam_obj::SlotPath;

use crate::arena::{symbolic_count_bounded_shared, symbolic_count_if_no_generic_array_bounded};
use crate::artifact::{BlobRope, Dir, drop_values_and_dirs};

/// Compact unboxed-fast-path array backing buffer (representation-independent `PartialEq`/`content_hash`, AUD-067).
#[derive(Clone, Debug)]
pub enum ArrayBuf {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    Generic {
        items: Vec<Value>,
        /// Cached exact symbolic node count across `items` when `!has_nested_array` (`R2-S3-11`).
        sym_nodes: usize,
        /// `true` iff any element transitively contains an `ArrayBuf::Generic` (fall back to DAG walk).
        has_nested_array: bool,
    },
}

impl PartialEq for ArrayBuf {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ArrayBuf::U8(a), ArrayBuf::U8(b)) => a == b,
            (ArrayBuf::U32(a), ArrayBuf::U32(b)) => a == b,
            (ArrayBuf::I32(a), ArrayBuf::I32(b)) => a == b,
            (ArrayBuf::U64(a), ArrayBuf::U64(b)) => a == b,
            (ArrayBuf::Generic { items: a, .. }, ArrayBuf::Generic { items: b, .. }) => a == b,
            _ => self.len() == other.len() && (0..self.len()).all(|i| self.get(i) == other.get(i)),
        }
    }
}

impl Eq for ArrayBuf {}

impl ArrayBuf {
    /// Construct a `Generic` backing buffer with bounded DAG-memoized symbolic-node metadata
    /// (`R2-S3-11`, `R4-S3-03`) sharing one `visited` set across all items so `O(M*K)` DAG
    /// amplification never occurs.
    pub fn generic(items: Vec<Value>) -> Self {
        let mut sym_nodes = 0usize;
        let mut has_nested_array = false;
        let mut visited = HashSet::new();
        let mut budget = items.len().saturating_mul(2).max(256);
        for item in &items {
            match symbolic_count_bounded_shared(item, &mut visited, &mut budget) {
                Some(n) => sym_nodes = sym_nodes.saturating_add(n),
                None => {
                    has_nested_array = true;
                    break;
                }
            }
        }
        ArrayBuf::Generic {
            items,
            sym_nodes,
            has_nested_array,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ArrayBuf::U8(v) => v.len(),
            ArrayBuf::U32(v) => v.len(),
            ArrayBuf::I32(v) => v.len(),
            ArrayBuf::U64(v) => v.len(),
            ArrayBuf::Generic { items, .. } => items.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimated step cost for copy-on-write cloning (`Arc::make_mut` when `strong_count > 1`, `R3-S3-05`).
    pub fn cow_clone_step_cost(&self) -> usize {
        match self {
            ArrayBuf::U8(v) => v.len() / 64,
            ArrayBuf::U32(v) => v.len().saturating_mul(4) / 64,
            ArrayBuf::I32(v) => v.len().saturating_mul(4) / 64,
            ArrayBuf::U64(v) => v.len().saturating_mul(8) / 64,
            ArrayBuf::Generic { items, .. } => {
                items.len().saturating_mul(std::mem::size_of::<Value>()) / 64
            }
        }
    }

    pub fn get(&self, idx: usize) -> Option<Value> {
        match self {
            ArrayBuf::U8(v) => v.get(idx).map(|&x| Value::Int(IntKind::U8, x as u64)),
            ArrayBuf::U32(v) => v.get(idx).map(|&x| Value::Int(IntKind::U32, x as u64)),
            ArrayBuf::I32(v) => v
                .get(idx)
                .map(|&x| Value::Int(IntKind::I32, IntKind::I32.normalize(x as i64 as u64))),
            ArrayBuf::U64(v) => v.get(idx).map(|&x| Value::Int(IntKind::U64, x)),
            ArrayBuf::Generic { items, .. } => items.get(idx).cloned(),
        }
    }

    /// `O(1)` in-place mutation consuming linear (`1`) ownership of the buffer.
    pub fn set_in_place(&mut self, idx: usize, val: Value) -> Result<(), String> {
        if idx >= self.len() {
            return Err(format!(
                "array index {idx} out of bounds (len={})",
                self.len()
            ));
        }
        match (self, val) {
            (ArrayBuf::U8(v), Value::Int(IntKind::U8, x)) => {
                v[idx] = x as u8;
                Ok(())
            }
            (ArrayBuf::U32(v), Value::Int(IntKind::U32, x)) => {
                v[idx] = x as u32;
                Ok(())
            }
            (ArrayBuf::I32(v), Value::Int(IntKind::I32, x)) => {
                v[idx] = IntKind::I32.as_i64(x) as i32;
                Ok(())
            }
            (ArrayBuf::U64(v), Value::Int(IntKind::U64, x)) => {
                v[idx] = x;
                Ok(())
            }
            (
                ArrayBuf::Generic {
                    items,
                    sym_nodes,
                    has_nested_array,
                },
                val,
            ) => {
                if !*has_nested_array {
                    // Bound per-write symbolic count walk to 64 nodes so storing a huge DAG flips
                    // cleanly to amortized fallback in O(1) (`R4-S3-03`)!
                    match (
                        symbolic_count_if_no_generic_array_bounded(&items[idx], 64),
                        symbolic_count_if_no_generic_array_bounded(&val, 64),
                    ) {
                        (Some(old_cnt), Some(new_cnt)) => {
                            *sym_nodes = sym_nodes.saturating_sub(old_cnt).saturating_add(new_cnt);
                        }
                        _ => *has_nested_array = true,
                    }
                }
                items[idx] = val;
                Ok(())
            }
            (buf, val) => {
                // Fallback: promote specialized buffer to generic if element tag differs.
                let mut items: Vec<Value> = (0..buf.len()).map(|i| buf.get(i).unwrap()).collect();
                items[idx] = val;
                *buf = ArrayBuf::generic(items);
                Ok(())
            }
        }
    }

    /// Build the tightest unboxed backing buffer from a slice of homogeneous `Value`s.
    pub fn from_values(vals: Vec<Value>) -> Self {
        match vals.first() {
            Some(Value::Int(IntKind::U8, _))
                if vals.iter().all(|v| matches!(v, Value::Int(IntKind::U8, _))) =>
            {
                ArrayBuf::U8(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x as u8,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::U32, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::U32, _))) =>
            {
                ArrayBuf::U32(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x as u32,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::I32, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::I32, _))) =>
            {
                ArrayBuf::I32(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(IntKind::I32, x) => IntKind::I32.as_i64(x) as i32,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::U64, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::U64, _))) =>
            {
                ArrayBuf::U64(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            _ => ArrayBuf::generic(vals),
        }
    }
}

/// Per-slot bitflags preserved inside `LazyHandle::env_type_flags` (`R11-S3-03`, `R11-S3-05`).
pub const ENV_FLAG_PROP_FAMILY: u8 = 1;
pub const ENV_FLAG_ERASED_TYPE_VAL: u8 = 2;

/// First-order latent data demand handle (`Lazy A` — NEVER represents a function closure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyHandle {
    pub root_spec: Option<SpecHash>,
    pub slot: Option<SlotPath>,
    pub expr: Term,
    /// First-order captured data values only (guaranteed closure-free!).
    pub env_data: Vec<Value>,
    /// Optional per-slot type flags aligned with `env_data` (bit 0 = `prop_family`,
    /// bit 1 = `erased_type_val`; empty when all captured slots are zero).
    pub env_type_flags: Vec<u8>,
    /// Optional per-slot small closed type hints aligned with `env_data`
    /// (empty when all captured slots are `None`, `R12-S3-04`).
    pub env_ty_hints: Vec<Option<Arc<Term>>>,
}

/// Pure first-order runtime value produced by `glam-eval`.
///
/// All composite and variable-size heap payloads (`Str`, `Bytes`, `Record`, `Pair`,
/// `Data.fields`, `Array`, `Lazy`) are `Arc`-shared so `Value::clone()` is strictly `O(1)`
/// (preventing deep-clone OOM and stack overflow while preserving `O(log N)` persistent trees,
/// `R3-S3-03`, `R3-S3-05`).
#[derive(Clone)]
pub enum Value {
    /// Erased (`0`-multiplicity) proof or type witness — zero runtime computation!
    Erased,
    Unit,
    Bool(bool),
    Int(IntKind, u64),
    Str(Arc<String>),
    Bytes(Arc<Vec<u8>>),
    Record(Arc<Vec<(String, Value)>>),
    Pair(Arc<(Value, Value)>),
    Data {
        data_name: String,
        ctor_idx: usize,
        fields: Arc<Vec<Value>>,
    },
    Array(Arc<ArrayBuf>),
    Lazy(Arc<LazyHandle>),
    Blob(BlobRope),
    Dir(Arc<Dir>),
}

impl PartialEq for Value {
    /// Iterative structural equality with `(tag, ptr_a, ptr_b)` `Arc` DAG memoization so
    /// disjoint-`Arc` DAGs compare in `O(unique nodes)` and `O(1)` Rust stack (`R3-S3-04`).
    fn eq(&self, other: &Self) -> bool {
        let mut stack: Vec<(&Value, &Value)> = vec![(self, other)];
        let mut seen: HashSet<(u8, usize, usize)> = HashSet::new();
        while let Some((lhs, rhs)) = stack.pop() {
            match (lhs, rhs) {
                (Value::Erased, Value::Erased) | (Value::Unit, Value::Unit) => {}
                (Value::Bool(a), Value::Bool(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (Value::Int(ka, a), Value::Int(kb, b)) => {
                    if ka != kb || ka.normalize(*a) != kb.normalize(*b) {
                        return false;
                    }
                }
                (Value::Str(a), Value::Str(b)) => {
                    if !Arc::ptr_eq(a, b) && a != b {
                        return false;
                    }
                }
                (Value::Bytes(a), Value::Bytes(b)) => {
                    if !Arc::ptr_eq(a, b) && a != b {
                        return false;
                    }
                }
                (Value::Record(a), Value::Record(b)) => {
                    if Arc::ptr_eq(a, b) {
                        continue;
                    }
                    if !seen.insert((6, Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize)) {
                        continue;
                    }
                    if a.len() != b.len() {
                        return false;
                    }
                    for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()).rev() {
                        if ka != kb {
                            return false;
                        }
                        stack.push((va, vb));
                    }
                }
                (Value::Pair(a), Value::Pair(b)) => {
                    if Arc::ptr_eq(a, b) {
                        continue;
                    }
                    if !seen.insert((7, Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize)) {
                        continue;
                    }
                    stack.push((&a.1, &b.1));
                    stack.push((&a.0, &b.0));
                }
                (
                    Value::Data {
                        data_name: na,
                        ctor_idx: ca,
                        fields: fa,
                    },
                    Value::Data {
                        data_name: nb,
                        ctor_idx: cb,
                        fields: fb,
                    },
                ) => {
                    if na != nb || ca != cb || fa.len() != fb.len() {
                        return false;
                    }
                    if Arc::ptr_eq(fa, fb) {
                        continue;
                    }
                    if !seen.insert((8, Arc::as_ptr(fa) as usize, Arc::as_ptr(fb) as usize)) {
                        continue;
                    }
                    for (va, vb) in fa.iter().zip(fb.iter()).rev() {
                        stack.push((va, vb));
                    }
                }
                (Value::Array(a), Value::Array(b)) => {
                    if Arc::ptr_eq(a, b) {
                        continue;
                    }
                    if !seen.insert((9, Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize)) {
                        continue;
                    }
                    match (a.as_ref(), b.as_ref()) {
                        (ArrayBuf::U8(va), ArrayBuf::U8(vb)) => {
                            if va != vb {
                                return false;
                            }
                        }
                        (ArrayBuf::U32(va), ArrayBuf::U32(vb)) => {
                            if va != vb {
                                return false;
                            }
                        }
                        (ArrayBuf::I32(va), ArrayBuf::I32(vb)) => {
                            if va != vb {
                                return false;
                            }
                        }
                        (ArrayBuf::U64(va), ArrayBuf::U64(vb)) => {
                            if va != vb {
                                return false;
                            }
                        }
                        (
                            ArrayBuf::Generic { items: va, .. },
                            ArrayBuf::Generic { items: vb, .. },
                        ) => {
                            if va.len() != vb.len() {
                                return false;
                            }
                            for (xa, xb) in va.iter().zip(vb.iter()).rev() {
                                stack.push((xa, xb));
                            }
                        }
                        _ => {
                            if a.len() != b.len() || !(0..a.len()).all(|i| a.get(i) == b.get(i)) {
                                return false;
                            }
                        }
                    }
                }
                (Value::Lazy(a), Value::Lazy(b)) => {
                    if Arc::ptr_eq(a, b) {
                        continue;
                    }
                    if !seen.insert((10, Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize)) {
                        continue;
                    }
                    if a.root_spec != b.root_spec
                        || a.slot != b.slot
                        || a.expr != b.expr
                        || a.env_data.len() != b.env_data.len()
                        || a.env_type_flags != b.env_type_flags
                        || a.env_ty_hints != b.env_ty_hints
                    {
                        return false;
                    }
                    for (va, vb) in a.env_data.iter().zip(b.env_data.iter()).rev() {
                        stack.push((va, vb));
                    }
                }
                (Value::Blob(a), Value::Blob(b)) => {
                    if a.content_hash() != b.content_hash() {
                        return false;
                    }
                }
                (Value::Dir(a), Value::Dir(b)) => {
                    if !Arc::ptr_eq(a, b) && a.content_hash() != b.content_hash() {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl Eq for Value {}

impl Drop for Value {
    /// Unified iterative drop preventing stack overflow and exponential traversal across
    /// `Data`/`Pair`/`Record`/`Lazy`/`Array(Generic)`/`Dir`/`LazyArtifact` graphs (`R3-S3-03`, `R4-S3-02`).
    fn drop(&mut self) {
        let mut vals: Vec<Value> = Vec::new();
        let mut dir_maps = Vec::new();
        match self {
            Value::Record(arc) => {
                if let Some(fs) = Arc::get_mut(arc) {
                    for (_, v) in fs.drain(..) {
                        vals.push(v);
                    }
                }
            }
            Value::Pair(arc) => {
                if let Some((a, b)) = Arc::get_mut(arc) {
                    vals.push(std::mem::replace(a, Value::Erased));
                    vals.push(std::mem::replace(b, Value::Erased));
                }
            }
            Value::Data { fields, .. } => {
                if let Some(fs) = Arc::get_mut(fields) {
                    for v in fs.drain(..) {
                        vals.push(v);
                    }
                }
            }
            Value::Lazy(arc) => {
                if let Some(lh) = Arc::get_mut(arc) {
                    for v in lh.env_data.drain(..) {
                        vals.push(v);
                    }
                }
            }
            Value::Array(arc_buf) => {
                if let Some(ArrayBuf::Generic { items, .. }) = Arc::get_mut(arc_buf) {
                    for v in items.drain(..) {
                        vals.push(v);
                    }
                }
            }
            Value::Dir(arc_dir) => {
                if let Some(d) = Arc::get_mut(arc_dir)
                    && !d.is_empty()
                {
                    dir_maps.push(d.take_entries());
                }
            }
            _ => return,
        }
        if !vals.is_empty() || !dir_maps.is_empty() {
            drop_values_and_dirs(vals, dir_maps);
        }
    }
}

impl Drop for LazyHandle {
    fn drop(&mut self) {
        if !self.env_data.is_empty() {
            let drained = std::mem::take(&mut self.env_data);
            drop_values_and_dirs(drained, Vec::new());
        }
    }
}

impl Value {
    pub fn str(s: impl Into<String>) -> Self {
        Value::Str(Arc::new(s.into()))
    }

    pub fn bytes(b: impl Into<Vec<u8>>) -> Self {
        Value::Bytes(Arc::new(b.into()))
    }

    pub fn dir(d: Dir) -> Self {
        Value::Dir(Arc::new(d))
    }

    pub fn pair(a: Value, b: Value) -> Self {
        Value::Pair(Arc::new((a, b)))
    }

    pub fn record(fields: Vec<(String, Value)>) -> Self {
        Value::Record(Arc::new(fields))
    }

    pub fn data(data_name: impl Into<String>, ctor_idx: usize, fields: Vec<Value>) -> Self {
        Value::Data {
            data_name: data_name.into(),
            ctor_idx,
            fields: Arc::new(fields),
        }
    }

    pub fn lazy(handle: LazyHandle) -> Self {
        Value::Lazy(Arc::new(handle))
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(IntKind::U64, n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn into_str_arc(self) -> Option<Arc<String>> {
        let arc = match &self {
            Value::Str(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(arc)
    }

    pub fn into_bytes_arc(self) -> Option<Arc<Vec<u8>>> {
        let arc = match &self {
            Value::Bytes(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(arc)
    }

    pub fn into_str(self) -> Option<String> {
        let arc = self.into_str_arc()?;
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    pub fn into_bytes(self) -> Option<Vec<u8>> {
        let arc = self.into_bytes_arc()?;
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    pub fn into_pair(self) -> Option<(Value, Value)> {
        let arc = match &self {
            Value::Pair(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    pub fn into_record(self) -> Option<Vec<(String, Value)>> {
        let arc = match &self {
            Value::Record(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    pub fn into_data(mut self) -> Option<(String, usize, Vec<Value>)> {
        let (data_name, ctor_idx, arc) = match &mut self {
            Value::Data {
                data_name,
                ctor_idx,
                fields,
            } => (std::mem::take(data_name), *ctor_idx, Arc::clone(fields)),
            _ => return None,
        };
        drop(self);
        Some((
            data_name,
            ctor_idx,
            Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
        ))
    }

    pub fn into_array(self) -> Option<Arc<ArrayBuf>> {
        let arc = match &self {
            Value::Array(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(arc)
    }

    pub fn into_lazy(self) -> Option<LazyHandle> {
        let arc = match &self {
            Value::Lazy(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    pub fn into_dir_arc(self) -> Option<Arc<Dir>> {
        let arc = match &self {
            Value::Dir(a) => Arc::clone(a),
            _ => return None,
        };
        drop(self);
        Some(arc)
    }

    pub fn into_dir(self) -> Option<Dir> {
        let arc = self.into_dir_arc()?;
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    /// Canonical BLAKE3-256 Merkle content hash of any pure first-order runtime `Value`.
    /// Fully iterative with per-`Arc` sub-digest memoization across `Str`, `Bytes`, `Record`,
    /// `Pair`, `Data.fields`, `Array`, and `Lazy`, so deep or shared DAGs hash in
    /// `O(unique nodes)` and `O(1)` Rust stack (`R2-S3-07`, `R3-S3-03`, `R3-S3-05`).
    pub fn content_hash(&self) -> Digest {
        enum Frame<'a> {
            Val(&'a Value),
            Str(&'a str),
            FinishSub((u8, usize)),
        }
        let mut memo: HashMap<(u8, usize), Digest> = HashMap::new();
        let mut hashers: Vec<CanonicalHasher> = vec![CanonicalHasher::new(b"glam:value:v1")];
        let mut stack = vec![Frame::Val(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Str(s) => {
                    hashers.last_mut().unwrap().write_str(s);
                }
                Frame::FinishSub(key) => {
                    let sh = hashers.pop().unwrap();
                    let d = sh.finish();
                    memo.insert(key, d);
                    hashers.last_mut().unwrap().write_digest(d);
                }
                Frame::Val(cur) => {
                    let h = hashers.last_mut().unwrap();
                    match cur {
                        Value::Erased => {
                            h.write_u8(0);
                        }
                        Value::Unit => {
                            h.write_u8(1);
                        }
                        Value::Bool(b) => {
                            h.write_u8(2).write_bool(*b);
                        }
                        Value::Int(k, v) => {
                            h.write_u8(3).write_u8(k.tag()).write_u64(k.normalize(*v));
                        }
                        Value::Str(s) => {
                            h.write_u8(4);
                            let key = (4u8, Arc::as_ptr(s) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut sh = CanonicalHasher::new(b"glam:str:v1");
                                sh.write_str(s);
                                let d = sh.finish();
                                memo.insert(key, d);
                                h.write_digest(d);
                            }
                        }
                        Value::Bytes(b) => {
                            h.write_u8(5);
                            let key = (5u8, Arc::as_ptr(b) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut sh = CanonicalHasher::new(b"glam:bytes:v1");
                                sh.write_bytes(b);
                                let d = sh.finish();
                                memo.insert(key, d);
                                h.write_digest(d);
                            }
                        }
                        Value::Record(fields) => {
                            h.write_u8(6);
                            let key = (6u8, Arc::as_ptr(fields) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut sh = CanonicalHasher::new(b"glam:record:v1");
                                sh.write_usize(fields.len());
                                hashers.push(sh);
                                stack.push(Frame::FinishSub(key));
                                for (k, v) in fields.iter().rev() {
                                    stack.push(Frame::Val(v));
                                    stack.push(Frame::Str(k));
                                }
                            }
                        }
                        Value::Pair(ab) => {
                            h.write_u8(7);
                            let key = (7u8, Arc::as_ptr(ab) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                hashers.push(CanonicalHasher::new(b"glam:pair:v1"));
                                stack.push(Frame::FinishSub(key));
                                stack.push(Frame::Val(&ab.1));
                                stack.push(Frame::Val(&ab.0));
                            }
                        }
                        Value::Data {
                            data_name,
                            ctor_idx,
                            fields,
                        } => {
                            h.write_u8(8).write_str(data_name).write_usize(*ctor_idx);
                            let key = (8u8, Arc::as_ptr(fields) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut sh = CanonicalHasher::new(b"glam:data_fields:v1");
                                sh.write_usize(fields.len());
                                hashers.push(sh);
                                stack.push(Frame::FinishSub(key));
                                for f in fields.iter().rev() {
                                    stack.push(Frame::Val(f));
                                }
                            }
                        }
                        Value::Array(buf) => {
                            h.write_u8(9);
                            let key = (9u8, Arc::as_ptr(buf) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut ah = CanonicalHasher::new(b"glam:array:v1");
                                ah.write_usize(buf.len());
                                match buf.as_ref() {
                                    ArrayBuf::U8(v) => {
                                        for &x in v {
                                            ah.write_u8(3)
                                                .write_u8(IntKind::U8.tag())
                                                .write_u64(x as u64);
                                        }
                                        let d = ah.finish();
                                        memo.insert(key, d);
                                        h.write_digest(d);
                                    }
                                    ArrayBuf::U32(v) => {
                                        for &x in v {
                                            ah.write_u8(3)
                                                .write_u8(IntKind::U32.tag())
                                                .write_u64(x as u64);
                                        }
                                        let d = ah.finish();
                                        memo.insert(key, d);
                                        h.write_digest(d);
                                    }
                                    ArrayBuf::I32(v) => {
                                        for &x in v {
                                            ah.write_u8(3)
                                                .write_u8(IntKind::I32.tag())
                                                .write_u64(IntKind::I32.normalize(x as i64 as u64));
                                        }
                                        let d = ah.finish();
                                        memo.insert(key, d);
                                        h.write_digest(d);
                                    }
                                    ArrayBuf::U64(v) => {
                                        for &x in v {
                                            ah.write_u8(3)
                                                .write_u8(IntKind::U64.tag())
                                                .write_u64(x);
                                        }
                                        let d = ah.finish();
                                        memo.insert(key, d);
                                        h.write_digest(d);
                                    }
                                    ArrayBuf::Generic { items: v, .. } => {
                                        hashers.push(ah);
                                        stack.push(Frame::FinishSub(key));
                                        for x in v.iter().rev() {
                                            stack.push(Frame::Val(x));
                                        }
                                    }
                                }
                            }
                        }
                        Value::Lazy(lh) => {
                            h.write_u8(10);
                            let key = (10u8, Arc::as_ptr(lh) as usize);
                            if let Some(&d) = memo.get(&key) {
                                h.write_digest(d);
                            } else {
                                let mut sh = CanonicalHasher::new(b"glam:lazy:v1");
                                if let Some(sp) = &lh.root_spec {
                                    sh.write_u8(1).write_spec_hash(sp);
                                } else {
                                    sh.write_u8(0);
                                }
                                if let Some(sp) = &lh.slot {
                                    sh.write_u8(1);
                                    sp.encode(&mut sh);
                                } else {
                                    sh.write_u8(0);
                                }
                                lh.expr.encode(&mut sh);
                                sh.write_usize(lh.env_data.len());
                                sh.write_usize(lh.env_type_flags.len());
                                for &f in &lh.env_type_flags {
                                    sh.write_u8(f);
                                }
                                sh.write_usize(lh.env_ty_hints.len());
                                for hopt in &lh.env_ty_hints {
                                    if let Some(t) = hopt {
                                        sh.write_u8(1);
                                        t.encode(&mut sh);
                                    } else {
                                        sh.write_u8(0);
                                    }
                                }
                                hashers.push(sh);
                                stack.push(Frame::FinishSub(key));
                                for v in lh.env_data.iter().rev() {
                                    stack.push(Frame::Val(v));
                                }
                            }
                        }
                        Value::Blob(b) => {
                            h.write_u8(11).write_digest(b.content_hash().digest());
                        }
                        Value::Dir(d) => {
                            h.write_u8(12);
                            let key = (12u8, Arc::as_ptr(d) as usize);
                            if let Some(&dig) = memo.get(&key) {
                                h.write_digest(dig);
                            } else {
                                let dig = d.content_hash().digest();
                                memo.insert(key, dig);
                                h.write_digest(dig);
                            }
                        }
                    }
                }
            }
        }
        hashers.pop().unwrap().finish()
    }
}

/// Hard cumulative byte limit for `Value::Display` and `Value::Debug` to prevent
/// exponential string amplification OOMs on shared `Pair`/`Record`/`Data` DAGs (`R6-S3-06`).
const MAX_VALUE_FMT_BYTES: usize = 16_384;

struct BoundedFmt<'a, 'b> {
    f: &'a mut fmt::Formatter<'b>,
    rem_bytes: usize,
    truncated: bool,
}

impl<'a, 'b> BoundedFmt<'a, 'b> {
    fn new(f: &'a mut fmt::Formatter<'b>, limit: usize) -> Self {
        Self {
            f,
            rem_bytes: limit,
            truncated: false,
        }
    }
}

impl fmt::Write for BoundedFmt<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.truncated {
            return Ok(());
        }
        if s.len() <= self.rem_bytes {
            self.rem_bytes -= s.len();
            self.f.write_str(s)
        } else {
            let mut end = self.rem_bytes;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            if end > 0 {
                self.f.write_str(&s[..end])?;
            }
            self.rem_bytes = 0;
            self.truncated = true;
            self.f.write_str("...")
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use fmt::Write;
        fn fmt_bounded(
            v: &Value,
            w: &mut BoundedFmt<'_, '_>,
            depth: usize,
            rem: &mut usize,
        ) -> fmt::Result {
            if w.truncated {
                return Ok(());
            }
            if depth >= 16 || *rem == 0 {
                return w.write_str("...");
            }
            *rem -= 1;
            match v {
                Value::Erased => w.write_str("<erased>"),
                Value::Unit => w.write_str("()"),
                Value::Bool(b) => write!(w, "{b}"),
                Value::Int(k, v) => {
                    if k.is_signed() {
                        write!(w, "{}", k.as_i64(*v))
                    } else {
                        write!(w, "{}", k.normalize(*v))
                    }
                }
                Value::Str(s) => w.write_str(s),
                Value::Bytes(b) => write!(w, "Bytes({} B)", b.len()),
                Value::Record(fields) => {
                    w.write_str("{ ")?;
                    for (i, (k, v)) in fields.iter().enumerate() {
                        if w.truncated {
                            break;
                        }
                        if i > 0 {
                            w.write_str(", ")?;
                        }
                        if *rem == 0 {
                            w.write_str("...")?;
                            break;
                        }
                        write!(w, "{k}: ")?;
                        fmt_bounded(v, w, depth + 1, rem)?;
                    }
                    w.write_str(" }")
                }
                Value::Pair(ab) => {
                    w.write_str("(")?;
                    fmt_bounded(&ab.0, w, depth + 1, rem)?;
                    w.write_str(", ")?;
                    fmt_bounded(&ab.1, w, depth + 1, rem)?;
                    w.write_str(")")
                }
                Value::Data {
                    data_name,
                    ctor_idx,
                    fields,
                } => write!(w, "{data_name}#{ctor_idx}({} fields)", fields.len()),
                Value::Array(buf) => write!(w, "Array[{}]", buf.len()),
                Value::Lazy(_) => w.write_str("<lazy>"),
                Value::Blob(b) => write!(w, "Blob({} B)", b.len()),
                Value::Dir(d) => write!(w, "Dir({} entries)", d.len()),
            }
        }
        let mut w = BoundedFmt::new(f, MAX_VALUE_FMT_BYTES);
        let mut rem = 1024usize;
        fmt_bounded(self, &mut w, 0, &mut rem)
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use fmt::Write;
        fn dbg_bounded(
            v: &Value,
            w: &mut BoundedFmt<'_, '_>,
            depth: usize,
            rem: &mut usize,
        ) -> fmt::Result {
            if w.truncated {
                return Ok(());
            }
            if depth >= 16 || *rem == 0 {
                return w.write_str("...");
            }
            *rem -= 1;
            match v {
                Value::Erased => w.write_str("Erased"),
                Value::Unit => w.write_str("Unit"),
                Value::Bool(b) => write!(w, "Bool({b})"),
                Value::Int(k, n) => write!(w, "Int({k:?}, {n})"),
                Value::Str(s) => {
                    if s.len() > w.rem_bytes.saturating_add(64) {
                        let mut end = w.rem_bytes.min(s.len());
                        while end > 0 && !s.is_char_boundary(end) {
                            end -= 1;
                        }
                        write!(w, "Str({:?}...)", &s[..end])
                    } else {
                        write!(w, "Str({s:?})")
                    }
                }
                Value::Bytes(b) => write!(w, "Bytes({} B)", b.len()),
                Value::Record(fields) => {
                    w.write_str("Record([")?;
                    for (i, (k, val)) in fields.iter().enumerate() {
                        if w.truncated {
                            break;
                        }
                        if i > 0 {
                            w.write_str(", ")?;
                        }
                        if *rem == 0 {
                            w.write_str("...")?;
                            break;
                        }
                        write!(w, "({k:?}, ")?;
                        dbg_bounded(val, w, depth + 1, rem)?;
                        w.write_str(")")?;
                    }
                    w.write_str("])")
                }
                Value::Pair(ab) => {
                    w.write_str("Pair(")?;
                    dbg_bounded(&ab.0, w, depth + 1, rem)?;
                    w.write_str(", ")?;
                    dbg_bounded(&ab.1, w, depth + 1, rem)?;
                    w.write_str(")")
                }
                Value::Data {
                    data_name,
                    ctor_idx,
                    fields,
                } => {
                    write!(w, "Data({data_name}#{ctor_idx}, [")?;
                    for (i, fld) in fields.iter().enumerate() {
                        if w.truncated {
                            break;
                        }
                        if i > 0 {
                            w.write_str(", ")?;
                        }
                        if *rem == 0 {
                            w.write_str("...")?;
                            break;
                        }
                        dbg_bounded(fld, w, depth + 1, rem)?;
                    }
                    w.write_str("])")
                }
                Value::Array(buf) => write!(w, "Array(len={})", buf.len()),
                Value::Lazy(_) => w.write_str("Lazy(<thunk>)"),
                Value::Blob(b) => write!(w, "Blob({b:?})"),
                Value::Dir(d) => write!(w, "Dir({d:?})"),
            }
        }
        let mut w = BoundedFmt::new(f, MAX_VALUE_FMT_BYTES);
        let mut rem = 1024usize;
        dbg_bounded(self, &mut w, 0, &mut rem)
    }
}
