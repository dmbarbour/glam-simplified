//! Pure first-order runtime values for the erased `glam-eval` staged evaluator.
//!
//! By construction (`DataAndAcceleration.md`), `Value` contains **zero escaping runtime
//! closures**: every runtime value is hashable, serializable, inspectable first-order data
//! (unboxed flat scalars/arrays via safe packed `FlatSlab`/`BytesCodec`, inductive `data`,
//! `Bytes`/`Str`, lazy CAS handles, or Merkle `Dir`/`BlobRope` artifacts).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use glam_hash::{CanonicalHasher, Digest, SpecHash};
use glam_kernel::{IntKind, Term};
use glam_obj::SlotPath;

use crate::arena::{symbolic_count_bounded_shared, symbolic_count_if_no_generic_array_bounded};
use crate::artifact::{BlobRope, Dir, drop_values_and_dirs};

const MAX_FLAT_LAYOUT_DEPTH: usize = 8;
const MAX_FLAT_LOGICAL_NODES: usize = 64;
const MAX_FLAT_LAYOUT_AST_NODES: usize = 256;
const MAX_FLAT_DATA_VARIANTS: usize = 64;
const MAX_FLAT_STRIDE: usize = 65_536;
const MAX_FLAT_SLAB_BYTES: usize = 256 * 1024 * 1024;
const VAL_TAG_INT: u8 = 3;

/// Safe (`#![forbid(unsafe_code)]`) byte-level element codec for contiguous `FlatSlab` arrays.
///
/// The default data codec is [`FlatLayout`] (canonical packed little-endian matching
/// `glam-kernel`'s `:IsFlat` tier), while custom codecs (aligned `std430`, big-endian,
/// bit-packed, or future `glam`-verified codecs) plug into [`FlatCodec::Custom`].
pub trait BytesCodec: fmt::Debug + Send + Sync {
    /// Fixed byte stride per element (`0` for `Unit`/`Erased`).
    fn stride(&self) -> usize;
    /// Encode `val` into `dst` (`dst.len() == self.stride()`); returns `false` on shape/type mismatch.
    fn encode_into(&self, val: &Value, dst: &mut [u8]) -> bool;
    /// Decode one logical `Value` from `src` (`src.len() == self.stride()`).
    fn decode_from(&self, src: &[u8]) -> Value;
    /// Stream exact `AUD-067` canonical `Value` hash directly from `src`.
    fn encode_hash_item(&self, src: &[u8], h: &mut CanonicalHasher) {
        let v = self.decode_from(src);
        encode_value_into_hasher(&v, h);
    }
}

/// Canonical packed little-endian layout for flat first-order runtime values (post-record-desugaring).
///
/// Covers `Erased` (`Fin`/`Range` proof halves), `Unit`, `Bool`, all 8 `IntKind`s, `Pair`,
/// single- and multi-constructor flat `Data` (including all canonical desugared `:Record`/`:struct`s
/// with `tag_bytes = 0`), and nested fixed-length flat arrays.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FlatLayout {
    Erased,
    Unit,
    Bool,
    Int(IntKind),
    Pair {
        stride: usize,
        fst: Box<FlatLayout>,
        snd: Box<FlatLayout>,
    },
    Data {
        data_name: String,
        stride: usize,
        tag_bytes: usize,
        /// Sorted `(ctor_idx, field_layouts)` entries for observed constructors.
        variants: Vec<(usize, Vec<FlatLayout>)>,
    },
    FixedArray {
        elem: Arc<FlatLayout>,
        len: usize,
        stride: usize,
    },
}

impl FlatLayout {
    #[inline]
    pub fn stride(&self) -> usize {
        match self {
            FlatLayout::Erased | FlatLayout::Unit => 0,
            FlatLayout::Bool => 1,
            FlatLayout::Int(k) => k.byte_len(),
            FlatLayout::Pair { stride, .. }
            | FlatLayout::Data { stride, .. }
            | FlatLayout::FixedArray { stride, .. } => *stride,
        }
    }

    /// Maximum tree depth of this layout (`1` for leaf scalars). Bounded by `MAX_FLAT_LAYOUT_DEPTH`
    /// so recursive encode/decode/hash/drop stay strictly `O(1)` stack depth.
    pub fn depth(&self) -> usize {
        match self {
            FlatLayout::Erased | FlatLayout::Unit | FlatLayout::Bool | FlatLayout::Int(_) => 1,
            FlatLayout::Pair { fst, snd, .. } => 1 + fst.depth().max(snd.depth()),
            FlatLayout::Data { variants, .. } => {
                1 + variants
                    .iter()
                    .flat_map(|(_, fs)| fs.iter())
                    .map(Self::depth)
                    .max()
                    .unwrap_or(0)
            }
            FlatLayout::FixedArray { elem, .. } => 1 + elem.depth(),
        }
    }

    /// Upper bound on logical value nodes decoded/hashed per flattened element. Bounded by
    /// `MAX_FLAT_LOGICAL_NODES` so flattening never erases `Arc` DAG sharing or builds
    /// zero-stride compression bombs (e.g. `Array N (Array M Unit)` or `dag40`).
    pub fn logical_nodes(&self) -> Option<usize> {
        match self {
            FlatLayout::Erased | FlatLayout::Unit | FlatLayout::Bool | FlatLayout::Int(_) => {
                Some(1)
            }
            FlatLayout::Pair { fst, snd, .. } => 1usize
                .checked_add(fst.logical_nodes()?)?
                .checked_add(snd.logical_nodes()?),
            FlatLayout::Data { variants, .. } => {
                let mut max_v = 0usize;
                for (_, fs) in variants {
                    let mut sum = 0usize;
                    for f in fs {
                        sum = sum.checked_add(f.logical_nodes()?)?;
                    }
                    max_v = max_v.max(sum);
                }
                1usize.checked_add(max_v)
            }
            FlatLayout::FixedArray { elem, len, .. } => {
                1usize.checked_add(elem.logical_nodes()?.checked_mul(*len)?)
            }
        }
    }

    /// Total AST nodes across all variants of this `FlatLayout` (`R1V-S3-03`).
    pub fn ast_nodes(&self) -> usize {
        match self {
            FlatLayout::Erased | FlatLayout::Unit | FlatLayout::Bool | FlatLayout::Int(_) => 1,
            FlatLayout::Pair { fst, snd, .. } => 1usize
                .saturating_add(fst.ast_nodes())
                .saturating_add(snd.ast_nodes()),
            FlatLayout::Data { variants, .. } => {
                let mut total = 1usize;
                for (_, fs) in variants {
                    for f in fs {
                        total = total.saturating_add(f.ast_nodes());
                    }
                }
                total
            }
            FlatLayout::FixedArray { elem, .. } => 1usize.saturating_add(elem.ast_nodes()),
        }
    }

    #[inline]
    fn within_bounds(&self, outer_depth: usize) -> bool {
        outer_depth.saturating_add(self.depth()) <= MAX_FLAT_LAYOUT_DEPTH
            && self
                .logical_nodes()
                .is_some_and(|n| n <= MAX_FLAT_LOGICAL_NODES)
            && self.ast_nodes() <= MAX_FLAT_LAYOUT_AST_NODES
    }

    #[inline]
    fn charge_ast(rem_ast: &mut usize, cost: usize) -> bool {
        if let Some(next) = rem_ast.checked_sub(cost) {
            *rem_ast = next;
            true
        } else {
            false
        }
    }

    fn infer_single(
        val: &Value,
        depth: usize,
        rem_ast: &mut usize,
        rem_work: &mut usize,
    ) -> Option<Self> {
        if depth >= MAX_FLAT_LAYOUT_DEPTH
            || !Self::charge_ast(rem_ast, 1)
            || !Self::charge_ast(rem_work, 1)
        {
            return None;
        }
        let layout = match val {
            Value::Erased => FlatLayout::Erased,
            Value::Unit => FlatLayout::Unit,
            Value::Bool(_) => FlatLayout::Bool,
            Value::Int(k, _) => FlatLayout::Int(*k),
            Value::Pair(ab) => {
                let fst = Self::infer_single(&ab.0, depth + 1, rem_ast, rem_work)?;
                let snd = Self::infer_single(&ab.1, depth + 1, rem_ast, rem_work)?;
                let stride = fst.stride().checked_add(snd.stride())?;
                if stride > MAX_FLAT_STRIDE {
                    return None;
                }
                FlatLayout::Pair {
                    stride,
                    fst: Box::new(fst),
                    snd: Box::new(snd),
                }
            }
            Value::Data {
                data_name,
                ctor_idx,
                fields,
            } => {
                if fields.len() >= MAX_FLAT_LOGICAL_NODES {
                    return None;
                }
                let mut flayouts = Vec::with_capacity(fields.len());
                let mut payload = 0usize;
                for f in fields.iter() {
                    let fl = Self::infer_single(f, depth + 1, rem_ast, rem_work)?;
                    payload = payload.checked_add(fl.stride())?;
                    if payload > MAX_FLAT_STRIDE {
                        return None;
                    }
                    flayouts.push(fl);
                }
                FlatLayout::Data {
                    data_name: data_name.clone(),
                    stride: payload,
                    tag_bytes: 0,
                    variants: vec![(*ctor_idx, flayouts)],
                }
            }
            Value::Array(buf) => {
                let len = buf.len();
                if len == 0 || len >= MAX_FLAT_LOGICAL_NODES {
                    return None;
                }
                let elem: Arc<FlatLayout> = match buf.as_ref() {
                    ArrayBuf::Flat(slab) => {
                        let FlatCodec::Canonical(ref arc_l) = slab.codec else {
                            return None;
                        };
                        if !Self::charge_ast(rem_ast, arc_l.ast_nodes()) {
                            return None;
                        }
                        Arc::clone(arc_l)
                    }
                    ArrayBuf::Generic { items, .. } => Arc::new(Self::infer_slice_nested(
                        items,
                        depth + 1,
                        rem_ast,
                        rem_work,
                    )?),
                };
                let stride = elem.stride().checked_mul(len)?;
                if stride > MAX_FLAT_STRIDE {
                    return None;
                }
                FlatLayout::FixedArray { elem, len, stride }
            }
            Value::Str(_) | Value::Bytes(_) | Value::Lazy(_) | Value::Blob(_) | Value::Dir(_) => {
                return None;
            }
        };
        layout.within_bounds(depth).then_some(layout)
    }

    fn unify_with(
        &mut self,
        val: &Value,
        depth: usize,
        rem_ast: &mut usize,
        rem_work: &mut usize,
    ) -> bool {
        if depth >= MAX_FLAT_LAYOUT_DEPTH || !Self::charge_ast(rem_work, 1) {
            return false;
        }
        match (&mut *self, val) {
            (FlatLayout::Erased, Value::Erased)
            | (FlatLayout::Unit, Value::Unit)
            | (FlatLayout::Bool, Value::Bool(_)) => true,
            (FlatLayout::Int(k1), Value::Int(k2, _)) => k1 == k2,
            (FlatLayout::Pair { stride, fst, snd }, Value::Pair(ab)) => {
                if !fst.unify_with(&ab.0, depth + 1, rem_ast, rem_work)
                    || !snd.unify_with(&ab.1, depth + 1, rem_ast, rem_work)
                {
                    return false;
                }
                let Some(ns) = fst.stride().checked_add(snd.stride()) else {
                    return false;
                };
                if ns > MAX_FLAT_STRIDE {
                    return false;
                }
                *stride = ns;
                true
            }
            (
                FlatLayout::Data {
                    data_name,
                    stride,
                    tag_bytes,
                    variants,
                },
                Value::Data {
                    data_name: dn,
                    ctor_idx,
                    fields,
                },
            ) => {
                if dn != data_name {
                    return false;
                }
                match variants.binary_search_by_key(ctor_idx, |(c, _)| *c) {
                    Ok(pos) => {
                        let fls = &mut variants[pos].1;
                        if fls.len() != fields.len() {
                            return false;
                        }
                        let mut payload = 0usize;
                        for (fl, fv) in fls.iter_mut().zip(fields.iter()) {
                            if !fl.unify_with(fv, depth + 1, rem_ast, rem_work) {
                                return false;
                            }
                            let Some(next) = payload.checked_add(fl.stride()) else {
                                return false;
                            };
                            payload = next;
                        }
                        let Some(cand) = tag_bytes.checked_add(payload) else {
                            return false;
                        };
                        if cand > MAX_FLAT_STRIDE {
                            return false;
                        }
                        if cand > *stride {
                            *stride = cand;
                        }
                        true
                    }
                    Err(ins) => {
                        if variants.len() >= MAX_FLAT_DATA_VARIANTS
                            || fields.len() >= MAX_FLAT_LOGICAL_NODES
                        {
                            return false;
                        }
                        let mut fls = Vec::with_capacity(fields.len());
                        for f in fields.iter() {
                            let Some(fl) = Self::infer_single(f, depth + 1, rem_ast, rem_work)
                            else {
                                return false;
                            };
                            fls.push(fl);
                        }
                        variants.insert(ins, (*ctor_idx, fls));
                        let max_ctor = variants.last().map_or(0, |(c, _)| *c);
                        let new_tag: usize = if variants.len() <= 1 {
                            0
                        } else if max_ctor <= u8::MAX as usize {
                            1
                        } else if max_ctor <= u16::MAX as usize {
                            2
                        } else {
                            return false;
                        };
                        let mut max_payload = 0usize;
                        for (_, vfls) in variants.iter() {
                            let mut p = 0usize;
                            for fl in vfls {
                                let Some(next) = p.checked_add(fl.stride()) else {
                                    return false;
                                };
                                p = next;
                            }
                            max_payload = max_payload.max(p);
                        }
                        let Some(ns) = new_tag.checked_add(max_payload) else {
                            return false;
                        };
                        if ns > MAX_FLAT_STRIDE {
                            return false;
                        }
                        *tag_bytes = new_tag;
                        *stride = ns;
                        true
                    }
                }
            }
            (FlatLayout::FixedArray { elem, len, stride }, Value::Array(buf)) => {
                if buf.len() != *len {
                    return false;
                }
                match buf.as_ref() {
                    ArrayBuf::Flat(slab) => {
                        if let Some(sl) = slab.codec.canonical_layout()
                            && sl == elem.as_ref()
                        {
                            return true;
                        }
                        let elem_mut = Arc::make_mut(elem);
                        for i in 0..*len {
                            let item = slab.get(i).unwrap();
                            if !elem_mut.unify_with(&item, depth + 1, rem_ast, rem_work) {
                                return false;
                            }
                        }
                    }
                    ArrayBuf::Generic { items, .. } => {
                        let elem_mut = Arc::make_mut(elem);
                        for item in items {
                            if !elem_mut.unify_with(item, depth + 1, rem_ast, rem_work) {
                                return false;
                            }
                        }
                    }
                }
                let Some(ns) = elem.stride().checked_mul(*len) else {
                    return false;
                };
                if ns > MAX_FLAT_STRIDE {
                    return false;
                }
                *stride = ns;
                true
            }
            _ => false,
        }
    }

    /// Infer a nested `FixedArray` element layout sharing the enclosing element's `rem_work`
    /// budget (`R3V-S3-01`: prevents combinatorial traversal amplification inside `unify_with`).
    fn infer_slice_nested(
        vals: &[Value],
        depth: usize,
        rem_ast: &mut usize,
        rem_work: &mut usize,
    ) -> Option<Self> {
        let first = vals.first()?;
        let mut layout = Self::infer_single(first, depth, rem_ast, rem_work)?;
        for v in &vals[1..] {
            let ast_before = *rem_ast;
            if !layout.unify_with(v, depth, rem_ast, rem_work) {
                return None;
            }
            if *rem_ast != ast_before && !layout.within_bounds(depth) {
                return None;
            }
        }
        layout.within_bounds(depth).then_some(layout)
    }

    /// Infer the tightest canonical `FlatLayout` covering all elements of a non-empty slice.
    pub fn infer_slice(vals: &[Value]) -> Option<Self> {
        let first = vals.first()?;
        let mut rem_ast = MAX_FLAT_LAYOUT_AST_NODES;
        let mut first_work = MAX_FLAT_LOGICAL_NODES;
        let mut layout = Self::infer_single(first, 0, &mut rem_ast, &mut first_work)?;
        for v in &vals[1..] {
            let ast_before = rem_ast;
            let mut elem_work = MAX_FLAT_LOGICAL_NODES;
            if !layout.unify_with(v, 0, &mut rem_ast, &mut elem_work) {
                return None;
            }
            if rem_ast != ast_before && !layout.within_bounds(0) {
                return None;
            }
        }
        layout.within_bounds(0).then_some(layout)
    }
}

impl BytesCodec for FlatLayout {
    #[inline]
    fn stride(&self) -> usize {
        FlatLayout::stride(self)
    }

    fn encode_into(&self, val: &Value, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.stride());
        match (self, val) {
            (FlatLayout::Erased, Value::Erased) | (FlatLayout::Unit, Value::Unit) => true,
            (FlatLayout::Bool, Value::Bool(b)) => {
                dst[0] = u8::from(*b);
                true
            }
            (FlatLayout::Int(k), Value::Int(k2, v)) if k == k2 => {
                let le = k.normalize(*v).to_le_bytes();
                dst.copy_from_slice(&le[..k.byte_len()]);
                true
            }
            (FlatLayout::Pair { fst, snd, .. }, Value::Pair(ab)) => {
                let fs = fst.stride();
                fst.encode_into(&ab.0, &mut dst[..fs]) && snd.encode_into(&ab.1, &mut dst[fs..])
            }
            (
                FlatLayout::Data {
                    data_name,
                    tag_bytes,
                    variants,
                    ..
                },
                Value::Data {
                    data_name: dn,
                    ctor_idx,
                    fields,
                },
            ) => {
                if dn != data_name {
                    return false;
                }
                let Ok(pos) = variants.binary_search_by_key(ctor_idx, |(c, _)| *c) else {
                    return false;
                };
                let fls = &variants[pos].1;
                if fls.len() != fields.len() {
                    return false;
                }
                if *tag_bytes > 0 {
                    dst.fill(0);
                    if *tag_bytes == 1 {
                        dst[0] = *ctor_idx as u8;
                    } else {
                        dst[..2].copy_from_slice(&(*ctor_idx as u16).to_le_bytes());
                    }
                }
                let mut off = *tag_bytes;
                for (fl, fv) in fls.iter().zip(fields.iter()) {
                    let s = fl.stride();
                    if !fl.encode_into(fv, &mut dst[off..off + s]) {
                        return false;
                    }
                    off += s;
                }
                true
            }
            (FlatLayout::FixedArray { elem, len, .. }, Value::Array(buf)) => {
                if buf.len() != *len {
                    return false;
                }
                if let ArrayBuf::Flat(slab) = buf.as_ref()
                    && slab.codec.canonical_layout() == Some(elem.as_ref())
                {
                    dst.copy_from_slice(&slab.data);
                    return true;
                }
                let es = elem.stride();
                for i in 0..*len {
                    let item = buf.get(i).unwrap();
                    if !elem.encode_into(&item, &mut dst[i * es..(i + 1) * es]) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn decode_from(&self, src: &[u8]) -> Value {
        debug_assert_eq!(src.len(), self.stride());
        match self {
            FlatLayout::Erased => Value::Erased,
            FlatLayout::Unit => Value::Unit,
            FlatLayout::Bool => Value::Bool(src[0] != 0),
            FlatLayout::Int(k) => {
                let mut buf = [0u8; 8];
                buf[..k.byte_len()].copy_from_slice(src);
                Value::Int(*k, k.normalize(u64::from_le_bytes(buf)))
            }
            FlatLayout::Pair { fst, snd, .. } => {
                let fs = fst.stride();
                Value::pair(fst.decode_from(&src[..fs]), snd.decode_from(&src[fs..]))
            }
            FlatLayout::Data {
                data_name,
                tag_bytes,
                variants,
                ..
            } => {
                let ctor_idx = match *tag_bytes {
                    0 => variants[0].0,
                    1 => src[0] as usize,
                    _ => u16::from_le_bytes([src[0], src[1]]) as usize,
                };
                let pos = variants
                    .binary_search_by_key(&ctor_idx, |(c, _)| *c)
                    .expect("valid FlatLayout::Data ctor tag");
                let fls = &variants[pos].1;
                let mut off = *tag_bytes;
                let mut fields = Vec::with_capacity(fls.len());
                for fl in fls {
                    let s = fl.stride();
                    fields.push(fl.decode_from(&src[off..off + s]));
                    off += s;
                }
                Value::data(data_name.clone(), ctor_idx, fields)
            }
            FlatLayout::FixedArray { elem, len, .. } => {
                Value::Array(Arc::new(ArrayBuf::Flat(FlatSlab {
                    codec: FlatCodec::Canonical(Arc::clone(elem)),
                    len: *len,
                    data: src.to_vec(),
                })))
            }
        }
    }

    fn encode_hash_item(&self, src: &[u8], h: &mut CanonicalHasher) {
        debug_assert_eq!(src.len(), self.stride());
        match self {
            FlatLayout::Erased => {
                h.write_u8(0);
            }
            FlatLayout::Unit => {
                h.write_u8(1);
            }
            FlatLayout::Bool => {
                h.write_u8(2).write_bool(src[0] != 0);
            }
            FlatLayout::Int(k) => {
                let mut buf = [0u8; 8];
                buf[..k.byte_len()].copy_from_slice(src);
                h.write_u8(VAL_TAG_INT)
                    .write_u8(k.tag())
                    .write_u64(k.normalize(u64::from_le_bytes(buf)));
            }
            FlatLayout::Pair { fst, snd, .. } => {
                let fs = fst.stride();
                let mut sh = CanonicalHasher::new(b"glam:pair:v1");
                fst.encode_hash_item(&src[..fs], &mut sh);
                snd.encode_hash_item(&src[fs..], &mut sh);
                h.write_u8(7).write_digest(sh.finish());
            }
            FlatLayout::Data {
                data_name,
                tag_bytes,
                variants,
                ..
            } => {
                let ctor_idx = match *tag_bytes {
                    0 => variants[0].0,
                    1 => src[0] as usize,
                    _ => u16::from_le_bytes([src[0], src[1]]) as usize,
                };
                let pos = variants
                    .binary_search_by_key(&ctor_idx, |(c, _)| *c)
                    .expect("valid FlatLayout::Data ctor tag");
                let fls = &variants[pos].1;
                let mut sh = CanonicalHasher::new(b"glam:data_fields:v1");
                sh.write_usize(fls.len());
                let mut off = *tag_bytes;
                for fl in fls {
                    let s = fl.stride();
                    fl.encode_hash_item(&src[off..off + s], &mut sh);
                    off += s;
                }
                h.write_u8(8)
                    .write_str(data_name)
                    .write_usize(ctor_idx)
                    .write_digest(sh.finish());
            }
            FlatLayout::FixedArray { elem, len, .. } => {
                let es = elem.stride();
                let mut ah = CanonicalHasher::new(b"glam:array:v1");
                ah.write_usize(*len);
                for i in 0..*len {
                    elem.encode_hash_item(&src[i * es..(i + 1) * es], &mut ah);
                }
                h.write_u8(9).write_digest(ah.finish());
            }
        }
    }
}

/// Active codec carried by a [`FlatSlab`]: fast non-virtual canonical default or custom [`BytesCodec`].
#[derive(Clone, Debug)]
pub enum FlatCodec {
    Canonical(Arc<FlatLayout>),
    Custom(Arc<dyn BytesCodec>),
}

impl FlatCodec {
    #[inline]
    pub fn stride(&self) -> usize {
        match self {
            FlatCodec::Canonical(l) => l.stride(),
            FlatCodec::Custom(c) => c.stride(),
        }
    }

    #[inline]
    pub fn canonical_layout(&self) -> Option<&FlatLayout> {
        match self {
            FlatCodec::Canonical(l) => Some(l.as_ref()),
            FlatCodec::Custom(_) => None,
        }
    }

    #[inline]
    pub fn encode_into(&self, val: &Value, dst: &mut [u8]) -> bool {
        match self {
            FlatCodec::Canonical(l) => l.encode_into(val, dst),
            FlatCodec::Custom(c) => c.encode_into(val, dst),
        }
    }

    #[inline]
    pub fn decode_from(&self, src: &[u8]) -> Value {
        match self {
            FlatCodec::Canonical(l) => l.decode_from(src),
            FlatCodec::Custom(c) => c.decode_from(src),
        }
    }

    #[inline]
    pub fn encode_hash_item(&self, src: &[u8], h: &mut CanonicalHasher) {
        match self {
            FlatCodec::Canonical(l) => l.encode_hash_item(src, h),
            FlatCodec::Custom(c) => c.encode_hash_item(src, h),
        }
    }
}

/// Contiguous safe byte-packed slab backing any flat array (zero symbolic heap nodes).
#[derive(Clone, Debug)]
pub struct FlatSlab {
    pub codec: FlatCodec,
    pub len: usize,
    /// Packed canonical bytes (`data.len() == len * codec.stride()`).
    pub data: Vec<u8>,
}

impl FlatSlab {
    pub fn from_codec_values(codec: FlatCodec, vals: &[Value]) -> Option<Self> {
        let stride = codec.stride();
        let total_bytes = vals.len().checked_mul(stride)?;
        if total_bytes > MAX_FLAT_SLAB_BYTES {
            return None;
        }
        let mut data = vec![0u8; total_bytes];
        for (i, v) in vals.iter().enumerate() {
            let off = i * stride;
            if !codec.encode_into(v, &mut data[off..off + stride]) {
                return None;
            }
        }
        Some(Self {
            codec,
            len: vals.len(),
            data,
        })
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<Value> {
        if idx >= self.len {
            return None;
        }
        let stride = self.codec.stride();
        let off = idx * stride;
        Some(self.codec.decode_from(&self.data[off..off + stride]))
    }

    #[inline]
    pub fn set_in_place(&mut self, idx: usize, val: &Value) -> bool {
        if idx >= self.len {
            return false;
        }
        let stride = self.codec.stride();
        let off = idx * stride;
        if stride <= 64 {
            let mut tmp = [0u8; 64];
            if self.codec.encode_into(val, &mut tmp[..stride]) {
                self.data[off..off + stride].copy_from_slice(&tmp[..stride]);
                true
            } else {
                false
            }
        } else {
            let mut tmp = vec![0u8; stride];
            if self.codec.encode_into(val, &mut tmp) {
                self.data[off..off + stride].copy_from_slice(&tmp);
                true
            } else {
                false
            }
        }
    }

    #[inline]
    pub fn as_canonical_bytes(&self, expected: &FlatLayout) -> Option<&[u8]> {
        (self.codec.canonical_layout() == Some(expected)).then_some(self.data.as_slice())
    }
}

/// Compact unboxed-fast-path array backing buffer (representation-independent `PartialEq`/`content_hash`, AUD-067).
#[derive(Clone, Debug)]
pub enum ArrayBuf {
    Flat(FlatSlab),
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
            (ArrayBuf::Flat(a), ArrayBuf::Flat(b)) => {
                if a.len != b.len {
                    return false;
                }
                if let (Some(la), Some(lb)) =
                    (a.codec.canonical_layout(), b.codec.canonical_layout())
                    && la == lb
                {
                    return a.data == b.data;
                }
                (0..a.len).all(|i| a.get(i) == b.get(i))
            }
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

    pub fn from_u8(v: Vec<u8>) -> Self {
        let len = v.len();
        ArrayBuf::Flat(FlatSlab {
            codec: FlatCodec::Canonical(Arc::new(FlatLayout::Int(IntKind::U8))),
            len,
            data: v,
        })
    }

    pub fn from_u32(v: Vec<u32>) -> Self {
        let mut data = Vec::with_capacity(v.len().saturating_mul(4));
        for x in &v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        ArrayBuf::Flat(FlatSlab {
            codec: FlatCodec::Canonical(Arc::new(FlatLayout::Int(IntKind::U32))),
            len: v.len(),
            data,
        })
    }

    pub fn from_i32(v: Vec<i32>) -> Self {
        let mut data = Vec::with_capacity(v.len().saturating_mul(4));
        for x in &v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        ArrayBuf::Flat(FlatSlab {
            codec: FlatCodec::Canonical(Arc::new(FlatLayout::Int(IntKind::I32))),
            len: v.len(),
            data,
        })
    }

    pub fn from_u64(v: Vec<u64>) -> Self {
        let mut data = Vec::with_capacity(v.len().saturating_mul(8));
        for x in &v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        ArrayBuf::Flat(FlatSlab {
            codec: FlatCodec::Canonical(Arc::new(FlatLayout::Int(IntKind::U64))),
            len: v.len(),
            data,
        })
    }

    pub fn from_custom_codec(codec: Arc<dyn BytesCodec>, vals: &[Value]) -> Option<Self> {
        FlatSlab::from_codec_values(FlatCodec::Custom(codec), vals).map(ArrayBuf::Flat)
    }

    #[inline]
    pub fn as_flat_bytes(&self, expected: &FlatLayout) -> Option<&[u8]> {
        match self {
            ArrayBuf::Flat(slab) => slab.as_canonical_bytes(expected),
            ArrayBuf::Generic { .. } => None,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ArrayBuf::Flat(slab) => slab.len,
            ArrayBuf::Generic { items, .. } => items.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimated step cost for copy-on-write cloning (`Arc::make_mut` when `strong_count > 1`, `R3-S3-05`, `R1V-S3-05`).
    pub fn cow_clone_step_cost(&self) -> usize {
        match self {
            ArrayBuf::Flat(slab) => (slab.data.len() / 64).max(slab.len / 64),
            ArrayBuf::Generic { items, .. } => {
                items.len().saturating_mul(std::mem::size_of::<Value>()) / 64
            }
        }
    }

    /// Try `O(1)` in-place mutation WITHOUT promoting `Flat -> Generic` (`R1V-S3-05`).
    /// Returns `Ok(true)` if updated in place, `Ok(false)` if `Flat` needs metered promotion first.
    pub fn try_set_in_place_no_promote(
        &mut self,
        idx: usize,
        val: Value,
    ) -> Result<Result<(), Value>, String> {
        if idx >= self.len() {
            return Err(format!(
                "array index {idx} out of bounds (len={})",
                self.len()
            ));
        }
        match self {
            ArrayBuf::Flat(slab) => {
                if slab.set_in_place(idx, &val) {
                    Ok(Ok(()))
                } else {
                    Ok(Err(val))
                }
            }
            ArrayBuf::Generic { .. } => {
                self.set_in_place(idx, val)?;
                Ok(Ok(()))
            }
        }
    }

    pub fn get(&self, idx: usize) -> Option<Value> {
        match self {
            ArrayBuf::Flat(slab) => slab.get(idx),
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
        match self {
            ArrayBuf::Flat(slab) => {
                if slab.set_in_place(idx, &val) {
                    return Ok(());
                }
                // Fallback: promote to Generic if `val` has an incompatible layout/variant.
                let mut items = Vec::with_capacity(slab.len);
                let mut replacement = Some(val);
                for i in 0..slab.len {
                    if i == idx {
                        items.push(replacement.take().unwrap());
                    } else {
                        items.push(slab.get(i).unwrap());
                    }
                }
                *self = ArrayBuf::generic(items);
                Ok(())
            }
            ArrayBuf::Generic {
                items,
                sym_nodes,
                has_nested_array,
            } => {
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
        }
    }

    /// Logical `Value` node count produced per element if promoted from `Flat` to `Generic`
    /// (`R2V-S3-06`: prevents ~31x under-metering on zero-stride multi-node `FlatLayout`s).
    pub fn flat_logical_nodes(&self) -> usize {
        match self {
            ArrayBuf::Flat(slab) => slab
                .codec
                .canonical_layout()
                .and_then(|l| l.logical_nodes())
                .unwrap_or(1)
                .max(1),
            ArrayBuf::Generic { .. } => 1,
        }
    }

    /// Build the tightest unboxed backing buffer from a `Vec<Value>` using canonical [`FlatLayout`].
    pub fn from_values(vals: Vec<Value>) -> Self {
        if vals.is_empty() {
            return ArrayBuf::generic(vals);
        }
        if let Some(layout) = FlatLayout::infer_slice(&vals)
            && let Some(slab) =
                FlatSlab::from_codec_values(FlatCodec::Canonical(Arc::new(layout)), &vals)
        {
            return ArrayBuf::Flat(slab);
        }
        ArrayBuf::generic(vals)
    }
}

/// Compiled flat `IrArena` payload captured by an `IrNode::Lazy` thunk (`O(1)` clone & force).
#[derive(Clone, Debug)]
pub struct LazyIrPayload {
    pub unit: Arc<crate::eval::CompiledIr>,
    pub root: glam_obj::IrId,
    /// Canonical structural hash of the reachable `ErasedIr` subgraph (for `PartialEq`/`content_hash`).
    pub body_hash: Digest,
}

impl PartialEq for LazyIrPayload {
    fn eq(&self, other: &Self) -> bool {
        self.body_hash == other.body_hash
    }
}

impl Eq for LazyIrPayload {}

/// First-order latent data demand handle (`Lazy A` — NEVER represents a function closure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyHandle {
    pub root_spec: Option<SpecHash>,
    pub slot: Option<SlotPath>,
    /// Legacy raw `Term` body (used only when `ir` is `None`, e.g. manually constructed handles).
    pub expr: Term,
    /// Compiled `ErasedIr` payload populated by the `ErasedIr` evaluator (`O(1)` clone & force).
    pub ir: Option<LazyIrPayload>,
    /// First-order captured data values only (guaranteed closure-free!).
    pub env_data: Vec<Value>,
}

/// Pure first-order runtime value produced by `glam-eval`.
///
/// All composite and variable-size heap payloads (`Str`, `Bytes`, `Pair`,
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
                        (ArrayBuf::Flat(sa), ArrayBuf::Flat(sb)) => {
                            if sa.len != sb.len {
                                return false;
                            }
                            if let (Some(la), Some(lb)) =
                                (sa.codec.canonical_layout(), sb.codec.canonical_layout())
                                && la == lb
                            {
                                if sa.data != sb.data {
                                    return false;
                                }
                            } else if !(0..sa.len).all(|i| sa.get(i) == sb.get(i)) {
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
                        || a.ir != b.ir
                        || (a.ir.is_none() && a.expr != b.expr)
                        || a.env_data.len() != b.env_data.len()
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
    /// `Data`/`Pair`/`Lazy`/`Array(Generic)`/`Dir`/`LazyArtifact` graphs (`R3-S3-03`, `R4-S3-02`).
    fn drop(&mut self) {
        let mut vals: Vec<Value> = Vec::new();
        let mut dir_maps = Vec::new();
        match self {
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

    #[inline]
    pub(crate) fn is_erased(&self) -> bool {
        matches!(self, Value::Erased)
    }

    pub fn into_dir(self) -> Option<Dir> {
        let arc = self.into_dir_arc()?;
        Some(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    /// Canonical BLAKE3-256 Merkle content hash of any pure first-order runtime `Value`.
    /// Fully iterative with per-`Arc` sub-digest memoization across `Str`, `Bytes`,
    /// `Pair`, `Data.fields`, `Array`, and `Lazy`, so deep or shared DAGs hash in
    /// `O(unique nodes)` and `O(1)` Rust stack (`R2-S3-07`, `R3-S3-03`, `R3-S3-05`).
    pub fn content_hash(&self) -> Digest {
        let mut h = CanonicalHasher::new(b"glam:value:v1");
        encode_value_into_hasher(self, &mut h);
        h.finish()
    }
}

/// Stream a `Value`'s canonical Merkle representation directly into `dst_hasher`.
fn encode_value_into_hasher(root: &Value, dst_hasher: &mut CanonicalHasher) {
    enum Frame<'a> {
        Val(&'a Value),
        FinishSub((u8, usize)),
    }
    let mut memo: HashMap<(u8, usize), Digest> = HashMap::new();
    let mut hashers: Vec<CanonicalHasher> = Vec::new();
    let mut stack = vec![Frame::Val(root)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::FinishSub(key) => {
                let sh = hashers.pop().unwrap();
                let d = sh.finish();
                memo.insert(key, d);
                let target = hashers.last_mut().unwrap_or(dst_hasher);
                target.write_digest(d);
            }
            Frame::Val(cur) => {
                let h = hashers.last_mut().unwrap_or(dst_hasher);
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
                        h.write_u8(VAL_TAG_INT)
                            .write_u8(k.tag())
                            .write_u64(k.normalize(*v));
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
                                ArrayBuf::Flat(slab) => {
                                    let stride = slab.codec.stride();
                                    for i in 0..slab.len {
                                        let off = i * stride;
                                        slab.codec.encode_hash_item(
                                            &slab.data[off..off + stride],
                                            &mut ah,
                                        );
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
                            if let Some(ir) = &lh.ir {
                                sh.write_u8(1).write_digest(ir.body_hash);
                            } else {
                                sh.write_u8(0);
                                lh.expr.encode(&mut sh);
                            }
                            sh.write_usize(lh.env_data.len());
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
}

/// Hard cumulative byte limit for `Value::Display` and `Value::Debug` to prevent
/// exponential string amplification OOMs on shared `Pair`/`Data` DAGs (`R6-S3-06`).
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
