//! Canonical crypto-agile `CasEnvelope` codec for `SpecNode`, `SpecDelta`, and `Term`.
//!
//! Unifies `SpecHash` directly with `CasEnvelope` (`NodeKind::Spec`)'s `ContentHash`:
//! every static `SpecHash` reference inside `SpecNode` / `SpecDelta` is interned into
//! `envelope.refs` and encoded solely by `RefIdx(u32)` inside `envelope.body`.
//! This guarantees:
//! - One canonical hash (`SpecHash == CasEnvelope::content_hash()`), zero `spec_map` tables,
//! - True zero-parse `CasEnvelope::rehash` hash-algorithm migration across object DAGs,
//! - Zero-parse GC, topological bundle export, and BFS network wavefronts.

use std::collections::{BTreeMap, HashMap};

use glam_hash::{
    CasEnvelope, ContentHash, HashAlg, HashError, NodeKind, RefIdx, SpecHash, WireReader,
    WireWriter,
};
use glam_kernel::{
    ArithOp, BuiltinId, GlobalKey, IntKind, MatchArm, PrimOp, ResourceMode, Term, Usage,
};

use crate::ObjError;
use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode};

/// Hard recursion cap on untrusted wire AST decoding to prevent stack-overflow DoS (AUD-037).
pub const MAX_WIRE_DEPTH: usize = 256;
/// Hard cap on flat `Term::Let` continuation spines (supporting large `:let*` / `:seq` blocks, `R4-S2-10`).
pub const MAX_LET_CHAIN: usize = 8192;
/// Hard nesting cap on recursive `ClauseKind::Extend(SpecDelta)` decoding.
pub const MAX_DELTA_DEPTH: usize = 32;

#[inline]
fn encode_ctor_idx(idx: usize) -> u32 {
    if idx == usize::MAX {
        u32::MAX
    } else {
        idx.min((u32::MAX - 1) as usize) as u32
    }
}

#[inline]
fn decode_ctor_idx(raw: u32) -> usize {
    if raw == u32::MAX {
        usize::MAX
    } else {
        raw as usize
    }
}

/// Deduplicating table mapping outbound `ContentHash` dependencies to compact `RefIdx(u32)`.
#[derive(Default)]
pub struct RefTable {
    refs: Vec<ContentHash>,
    index: HashMap<ContentHash, RefIdx>,
}

impl RefTable {
    pub fn intern(&mut self, hash: ContentHash) -> RefIdx {
        if let Some(&idx) = self.index.get(&hash) {
            return idx;
        }
        let idx = RefIdx(self.refs.len() as u32);
        self.refs.push(hash.clone());
        self.index.insert(hash, idx);
        idx
    }

    pub fn into_refs(self) -> Vec<ContentHash> {
        self.refs
    }
}

pub fn read_ref_idx(r: &mut WireReader<'_>, refs: &[ContentHash]) -> Result<ContentHash, ObjError> {
    let idx = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    refs.get(idx).cloned().ok_or_else(|| {
        ObjError::EnvelopeDecode(format!("RefIdx({idx}) out of bounds (len={})", refs.len()))
    })
}

pub fn write_slot_path(w: &mut WireWriter, p: &SlotPath) {
    w.write_u32(p.0.len() as u32);
    for seg in &p.0 {
        w.write_str(seg);
    }
}

fn reject_root_sentinel(s: &str) -> Result<(), ObjError> {
    if s == "@root"
        || s.starts_with("@root.")
        || s.starts_with("@root::")
        || s.contains(":@root.")
        || s.contains("|@root.")
        || s.contains(":@root::")
        || s.contains("|@root::")
        || s.contains(":@root|")
        || s.ends_with(":@root")
        || s.ends_with("|@root")
    {
        return Err(ObjError::EnvelopeDecode(format!(
            "reserved @root sentinel forbidden in wire envelope: '{s}'"
        )));
    }
    Ok(())
}

fn builtin_from_wire_tag(tag: u32) -> Result<BuiltinId, ObjError> {
    let b = match tag {
        0 => BuiltinId::Dir,
        1 => BuiltinId::Blob,
        2 => BuiltinId::Cursor,
        3 => BuiltinId::Obligation,
        4 => BuiltinId::DirEmpty,
        5 => BuiltinId::DirInsertBlob,
        6 => BuiltinId::DirInsertDir,
        7 => BuiltinId::DirInsertLazyBlob,
        8 => BuiltinId::DirTabulateLazy,
        9 => BuiltinId::ArrayTabulate,
        10 => BuiltinId::ArrayMap,
        11 => BuiltinId::ArrayGet,
        12 => BuiltinId::ArraySet,
        13 => BuiltinId::ArrayReduce,
        14 => BuiltinId::ArrayScan,
        15 => BuiltinId::ArrayU32ToBytesLe,
        16 => BuiltinId::ForRange,
        17 => BuiltinId::ForRangeLin,
        18 => BuiltinId::IterateUntil,
        19 => BuiltinId::ParPair,
        _ => {
            return Err(ObjError::EnvelopeDecode(format!(
                "unknown BuiltinId wire tag {tag}"
            )));
        }
    };
    Ok(b)
}

fn validate_wire_global(s: &str) -> Result<(), ObjError> {
    reject_root_sentinel(s)?;
    if s.is_empty() {
        return Err(ObjError::EnvelopeDecode(
            "empty Global symbol forbidden in wire envelope".into(),
        ));
    }
    for pfx in ["@using:", "@bundle-var:", "@match:", "@new:", "@with:"] {
        if let Some(rest) = s.strip_prefix(pfx) {
            if !matches!(
                crate::path::parse_slot_symbol(rest),
                Some(crate::path::GlobalSlotRef::Final { .. })
            ) {
                return Err(ObjError::EnvelopeDecode(format!(
                    "malformed or empty sentinel target in wire envelope: '{s}'"
                )));
            }
            return Ok(());
        }
    }
    if let Some(rest) = s.strip_prefix("@bundle:") {
        let Some((t_sym, i_sym)) = rest.split_once('|') else {
            return Err(ObjError::EnvelopeDecode(format!(
                "malformed @bundle sentinel in wire envelope: '{s}'"
            )));
        };
        if i_sym.contains('#')
            || !matches!(
                crate::path::parse_slot_symbol(t_sym),
                Some(crate::path::GlobalSlotRef::Final { .. })
            )
            || !matches!(
                crate::path::parse_slot_symbol(i_sym),
                Some(crate::path::GlobalSlotRef::Final { .. })
            )
        {
            return Err(ObjError::EnvelopeDecode(format!(
                "malformed or empty @bundle target in wire envelope: '{s}'"
            )));
        }
        return Ok(());
    }
    if s == "@infer" || s == "@auto" {
        return Ok(());
    }
    if crate::path::parse_slot_symbol(s).is_none() {
        return Err(ObjError::EnvelopeDecode(format!(
            "invalid or malformed Global symbol in wire envelope: '{s}'"
        )));
    }
    Ok(())
}

fn validate_wire_data_name(s: &str) -> Result<(), ObjError> {
    reject_root_sentinel(s)?;
    if !matches!(
        crate::path::parse_slot_symbol(s),
        Some(crate::path::GlobalSlotRef::Final { .. })
    ) {
        return Err(ObjError::EnvelopeDecode(format!(
            "invalid or empty DataTy name in wire envelope: '{s}'"
        )));
    }
    Ok(())
}

fn validate_wire_ctor_name(s: &str) -> Result<(), ObjError> {
    reject_root_sentinel(s)?;
    if let Some((dpart, cname)) = s.split_once("::") {
        if !matches!(
            crate::path::parse_slot_symbol(dpart),
            Some(crate::path::GlobalSlotRef::Final { .. })
        ) || !crate::path::is_valid_slot_segment(cname)
        {
            return Err(ObjError::EnvelopeDecode(format!(
                "invalid or empty Ctor data_name in wire envelope: '{s}'"
            )));
        }
        Ok(())
    } else {
        validate_wire_data_name(s)
    }
}

pub fn read_slot_path(r: &mut WireReader<'_>) -> Result<SlotPath, ObjError> {
    let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    if len > crate::path::MAX_PATH_SEGMENTS {
        return Err(ObjError::EnvelopeDecode(format!(
            "wire SlotPath length {len} exceeds maximum ({})",
            crate::path::MAX_PATH_SEGMENTS
        )));
    }
    let mut segs = Vec::with_capacity(len.min(128));
    for _ in 0..len {
        let seg = r.read_str().map_err(ObjError::WireDecode)?;
        if !crate::path::is_valid_slot_segment(&seg) {
            return Err(ObjError::EnvelopeDecode(format!(
                "invalid or reserved segment in wire SlotPath: '{seg}'"
            )));
        }
        segs.push(seg);
    }
    Ok(SlotPath(segs))
}

fn write_str_vec(w: &mut WireWriter, segs: &[String]) {
    w.write_u32(segs.len() as u32);
    for seg in segs {
        w.write_str(seg);
    }
}

fn read_str_vec(r: &mut WireReader<'_>) -> Result<Vec<String>, ObjError> {
    let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut out = Vec::with_capacity(len.min(128));
    for _ in 0..len {
        out.push(r.read_str().map_err(ObjError::WireDecode)?);
    }
    Ok(out)
}

fn write_path_map(w: &mut WireWriter, pm: &PathMap) {
    w.write_u32(pm.rules.len() as u32);
    for (lhs, rhs) in &pm.rules {
        write_str_vec(w, lhs);
        match rhs {
            None => {
                w.write_u8(0);
            }
            Some(target) => {
                w.write_u8(1);
                write_str_vec(w, target);
            }
        }
    }
}

fn read_path_map(r: &mut WireReader<'_>) -> Result<PathMap, ObjError> {
    let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut rules = BTreeMap::new();
    let mut prev_lhs: Option<Vec<String>> = None;
    for _ in 0..len {
        let lhs = read_str_vec(r)?;
        if let Some(prev) = &prev_lhs
            && lhs <= *prev
        {
            return Err(ObjError::EnvelopeDecode(
                "non-canonical PathMap: rules must be strictly sorted with unique keys".into(),
            ));
        }
        prev_lhs = Some(lhs.clone());
        let rhs = match r.read_u8().map_err(ObjError::WireDecode)? {
            0 => None,
            1 => Some(read_str_vec(r)?),
            b => {
                return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                    "PathMapRhs",
                    b,
                )));
            }
        };
        rules.insert(lhs, rhs);
    }
    let raw_rules = rules.clone();
    let pm = PathMap::from_rules(rules).map_err(|s| ObjError::EnvelopeDecode(s.to_string()))?;
    if pm.rules != raw_rules {
        return Err(ObjError::EnvelopeDecode(
            "non-canonical PathMap: contains redundant/unpruned rules".into(),
        ));
    }
    Ok(pm)
}

fn write_edge_map(w: &mut WireWriter, em: &EdgeMap) {
    match em {
        EdgeMap::Unified(pm) => {
            w.write_u8(0);
            write_path_map(w, pm);
        }
        EdgeMap::Split { defs, refs } => {
            w.write_u8(1);
            write_path_map(w, defs);
            write_path_map(w, refs);
        }
    }
}

fn read_edge_map(r: &mut WireReader<'_>) -> Result<EdgeMap, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => Ok(EdgeMap::unified(read_path_map(r)?)),
        1 => {
            let defs = read_path_map(r)?;
            let refs = read_path_map(r)?;
            if defs == refs {
                return Err(ObjError::EnvelopeDecode(
                    "non-canonical EdgeMap: Split with defs == refs must encode as Unified".into(),
                ));
            }
            Ok(EdgeMap::split(defs, refs))
        }
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "EdgeMap", b,
        ))),
    }
}

fn write_usage(w: &mut WireWriter, u: Usage) {
    w.write_u8(u.tag());
}

fn read_usage(r: &mut WireReader<'_>) -> Result<Usage, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => Ok(Usage::Zero),
        1 => Ok(Usage::One),
        2 => Ok(Usage::Many),
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag("Usage", b))),
    }
}

fn write_int_kind(w: &mut WireWriter, k: IntKind) {
    w.write_u8(k.tag());
}

fn read_int_kind(r: &mut WireReader<'_>) -> Result<IntKind, ObjError> {
    let b = r.read_u8().map_err(ObjError::WireDecode)?;
    IntKind::from_tag(b).ok_or(ObjError::WireDecode(HashError::InvalidWireTag(
        "IntKind", b,
    )))
}

fn read_arith_op(r: &mut WireReader<'_>) -> Result<ArithOp, ObjError> {
    let b = r.read_u8().map_err(ObjError::WireDecode)?;
    ArithOp::from_tag(b).ok_or(ObjError::WireDecode(HashError::InvalidWireTag(
        "ArithOp", b,
    )))
}

fn write_prim_op(w: &mut WireWriter, op: PrimOp) {
    match op {
        PrimOp::IntAddWrap(k) => {
            w.write_u8(0);
            write_int_kind(w, k);
        }
        PrimOp::IntSubWrap(k) => {
            w.write_u8(1);
            write_int_kind(w, k);
        }
        PrimOp::IntMulWrap(k) => {
            w.write_u8(2);
            write_int_kind(w, k);
        }
        PrimOp::IntArithOk(k, aop) => {
            w.write_u8(3);
            write_int_kind(w, k);
            w.write_u8(aop.tag());
        }
        PrimOp::IntExact(k, aop) => {
            w.write_u8(4);
            write_int_kind(w, k);
            w.write_u8(aop.tag());
        }
        PrimOp::IntAnd(k) => {
            w.write_u8(5);
            write_int_kind(w, k);
        }
        PrimOp::IntOr(k) => {
            w.write_u8(6);
            write_int_kind(w, k);
        }
        PrimOp::IntXor(k) => {
            w.write_u8(7);
            write_int_kind(w, k);
        }
        PrimOp::IntShl(k) => {
            w.write_u8(8);
            write_int_kind(w, k);
        }
        PrimOp::IntShr(k) => {
            w.write_u8(9);
            write_int_kind(w, k);
        }
        PrimOp::IntEq(k) => {
            w.write_u8(10);
            write_int_kind(w, k);
        }
        PrimOp::IntNe(k) => {
            w.write_u8(11);
            write_int_kind(w, k);
        }
        PrimOp::IntLt(k) => {
            w.write_u8(12);
            write_int_kind(w, k);
        }
        PrimOp::IntLe(k) => {
            w.write_u8(13);
            write_int_kind(w, k);
        }
        PrimOp::IntCast { from, to } => {
            w.write_u8(14);
            write_int_kind(w, from);
            write_int_kind(w, to);
        }
        PrimOp::BoolNot => {
            w.write_u8(15);
        }
        PrimOp::BoolAnd => {
            w.write_u8(16);
        }
        PrimOp::BoolOr => {
            w.write_u8(17);
        }
        PrimOp::StrConcat => {
            w.write_u8(18);
        }
        PrimOp::StrFromU64 => {
            w.write_u8(19);
        }
        PrimOp::BytesLen => {
            w.write_u8(20);
        }
        PrimOp::BytesConcat => {
            w.write_u8(21);
        }
        PrimOp::BytesPushLe(k) => {
            w.write_u8(22);
            write_int_kind(w, k);
        }
        PrimOp::IntOpt(k, aop) => {
            w.write_u8(23);
            write_int_kind(w, k);
            w.write_u8(aop.tag());
        }
        PrimOp::IntAddCarry(k) => {
            w.write_u8(24);
            write_int_kind(w, k);
        }
        PrimOp::IntSubBorrow(k) => {
            w.write_u8(25);
            write_int_kind(w, k);
        }
        PrimOp::IntMulWide(k) => {
            w.write_u8(26);
            write_int_kind(w, k);
        }
        PrimOp::BytesSlice => {
            w.write_u8(27);
        }
        PrimOp::BytesGet => {
            w.write_u8(28);
        }
        PrimOp::BytesEq => {
            w.write_u8(29);
        }
    }
}

fn read_prim_op(r: &mut WireReader<'_>) -> Result<PrimOp, ObjError> {
    Ok(match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => PrimOp::IntAddWrap(read_int_kind(r)?),
        1 => PrimOp::IntSubWrap(read_int_kind(r)?),
        2 => PrimOp::IntMulWrap(read_int_kind(r)?),
        3 => PrimOp::IntArithOk(read_int_kind(r)?, read_arith_op(r)?),
        4 => PrimOp::IntExact(read_int_kind(r)?, read_arith_op(r)?),
        5 => PrimOp::IntAnd(read_int_kind(r)?),
        6 => PrimOp::IntOr(read_int_kind(r)?),
        7 => PrimOp::IntXor(read_int_kind(r)?),
        8 => PrimOp::IntShl(read_int_kind(r)?),
        9 => PrimOp::IntShr(read_int_kind(r)?),
        10 => PrimOp::IntEq(read_int_kind(r)?),
        11 => PrimOp::IntNe(read_int_kind(r)?),
        12 => PrimOp::IntLt(read_int_kind(r)?),
        13 => PrimOp::IntLe(read_int_kind(r)?),
        14 => PrimOp::IntCast {
            from: read_int_kind(r)?,
            to: read_int_kind(r)?,
        },
        15 => PrimOp::BoolNot,
        16 => PrimOp::BoolAnd,
        17 => PrimOp::BoolOr,
        18 => PrimOp::StrConcat,
        19 => PrimOp::StrFromU64,
        20 => PrimOp::BytesLen,
        21 => PrimOp::BytesConcat,
        22 => PrimOp::BytesPushLe(read_int_kind(r)?),
        23 => PrimOp::IntOpt(read_int_kind(r)?, read_arith_op(r)?),
        24 => PrimOp::IntAddCarry(read_int_kind(r)?),
        25 => PrimOp::IntSubBorrow(read_int_kind(r)?),
        26 => PrimOp::IntMulWide(read_int_kind(r)?),
        27 => PrimOp::BytesSlice,
        28 => PrimOp::BytesGet,
        29 => PrimOp::BytesEq,
        b => return Err(ObjError::WireDecode(HashError::InvalidWireTag("PrimOp", b))),
    })
}

/// Iteratively encode a `Term` into `WireWriter` (`O(1)` Rust call stack for arbitrarily
/// deep `:let*` / `:seq` spines, `R4-S2-10`).
pub fn write_term(w: &mut WireWriter, root: &Term) {
    enum WriteItem<'a> {
        Term(&'a Term),
        Str(&'a str),
        U32(u32),
        MatchArm(&'a MatchArm),
    }

    let mut stack = vec![WriteItem::Term(root)];
    while let Some(item) = stack.pop() {
        match item {
            WriteItem::Str(s) => {
                w.write_str(s);
            }
            WriteItem::U32(n) => {
                w.write_u32(n);
            }
            WriteItem::MatchArm(arm) => {
                w.write_u32(encode_ctor_idx(arm.ctor_idx))
                    .write_u32(arm.field_count as u32);
                stack.push(WriteItem::Term(&arm.body));
            }
            WriteItem::Term(t) => match t {
                Term::Type(u) => {
                    w.write_u8(0).write_u32(*u);
                }
                Term::Prop => {
                    w.write_u8(1);
                }
                Term::Var(i) => {
                    w.write_u8(2).write_u32(*i as u32);
                }
                Term::Global(key) => match key {
                    GlobalKey::Slot(s) => {
                        w.write_u8(3).write_str(s);
                    }
                    GlobalKey::Builtin(b) => {
                        w.write_u8(41).write_u32(b.tag() as u32);
                    }
                    GlobalKey::Layer { .. } => {
                        // Layer refs are internal to `glam-eval` and always rejected on decode.
                        w.write_u8(42);
                    }
                },
                Term::Pi {
                    mult,
                    param_ty,
                    body_ty,
                } => {
                    w.write_u8(4);
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body_ty));
                    stack.push(WriteItem::Term(param_ty));
                }
                Term::Lam {
                    mult,
                    param_ty,
                    body,
                } => {
                    w.write_u8(5);
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(param_ty));
                }
                Term::App { fun, arg } => {
                    w.write_u8(6);
                    stack.push(WriteItem::Term(arg));
                    stack.push(WriteItem::Term(fun));
                }
                Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } => {
                    w.write_u8(7);
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(val));
                    stack.push(WriteItem::Term(ty));
                }
                Term::Sigma {
                    fst_mult,
                    fst_ty,
                    snd_ty,
                } => {
                    w.write_u8(8);
                    write_usage(w, *fst_mult);
                    stack.push(WriteItem::Term(snd_ty));
                    stack.push(WriteItem::Term(fst_ty));
                }
                Term::Pair {
                    fst_mult,
                    fst,
                    snd,
                    sigma_ty,
                } => {
                    w.write_u8(9);
                    write_usage(w, *fst_mult);
                    stack.push(WriteItem::Term(sigma_ty));
                    stack.push(WriteItem::Term(snd));
                    stack.push(WriteItem::Term(fst));
                }
                Term::LetPair { pair, body } => {
                    w.write_u8(10);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(pair));
                }
                Term::UnitTy => {
                    w.write_u8(11);
                }
                Term::UnitVal => {
                    w.write_u8(12);
                }
                Term::BoolTy => {
                    w.write_u8(13);
                }
                Term::BoolVal(b) => {
                    w.write_u8(14).write_bool(*b);
                }
                Term::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    w.write_u8(15);
                    stack.push(WriteItem::Term(else_br));
                    stack.push(WriteItem::Term(then_br));
                    stack.push(WriteItem::Term(cond));
                }
                Term::IntTy(k) => {
                    w.write_u8(16);
                    write_int_kind(w, *k);
                }
                Term::IntVal(k, n) => {
                    w.write_u8(17);
                    write_int_kind(w, *k);
                    w.write_u64(k.normalize(*n));
                }
                Term::Eq { ty, lhs, rhs } => {
                    w.write_u8(18);
                    stack.push(WriteItem::Term(rhs));
                    stack.push(WriteItem::Term(lhs));
                    stack.push(WriteItem::Term(ty));
                }
                Term::Refl { ty, val } => {
                    w.write_u8(19);
                    stack.push(WriteItem::Term(val));
                    stack.push(WriteItem::Term(ty));
                }
                Term::StrTy => {
                    w.write_u8(20);
                }
                Term::StrVal(s) => {
                    w.write_u8(21).write_str(s);
                }
                Term::BytesTy => {
                    w.write_u8(22);
                }
                Term::BytesVal(b) => {
                    w.write_u8(23).write_u32(b.len() as u32);
                    w.write_raw(b);
                }
                Term::PrimOp { op, args } => {
                    w.write_u8(24);
                    write_prim_op(w, *op);
                    w.write_u32(args.len() as u32);
                    for a in args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                Term::RecordTy(fields) => {
                    w.write_u8(25).write_u32(fields.len() as u32);
                    for (k, v) in fields.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                }
                Term::RecordVal(fields) => {
                    w.write_u8(26).write_u32(fields.len() as u32);
                    for (k, v) in fields.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                }
                Term::Proj { expr, field } => {
                    w.write_u8(27);
                    stack.push(WriteItem::Str(field));
                    stack.push(WriteItem::Term(expr));
                }
                Term::ArrayTy { len, elem_ty } => {
                    w.write_u8(28);
                    stack.push(WriteItem::Term(elem_ty));
                    stack.push(WriteItem::Term(len));
                }
                Term::LazyTy(inner) => {
                    w.write_u8(29);
                    stack.push(WriteItem::Term(inner));
                }
                Term::LazyVal(inner) => {
                    w.write_u8(30);
                    stack.push(WriteItem::Term(inner));
                }
                Term::Force(expr) => {
                    w.write_u8(31);
                    stack.push(WriteItem::Term(expr));
                }
                Term::IsFlat(ty) => {
                    w.write_u8(32);
                    stack.push(WriteItem::Term(ty));
                }
                Term::FlatProof(ty) => {
                    w.write_u8(33);
                    stack.push(WriteItem::Term(ty));
                }
                Term::DataTy { name, args } => {
                    w.write_u8(34).write_str(name).write_u32(args.len() as u32);
                    for a in args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                Term::Ctor {
                    data_name,
                    ctor_idx,
                    type_args,
                    fields,
                } => {
                    w.write_u8(35)
                        .write_str(data_name)
                        .write_u32(encode_ctor_idx(*ctor_idx))
                        .write_u32(type_args.len() as u32);
                    for f in fields.iter().rev() {
                        stack.push(WriteItem::Term(f));
                    }
                    stack.push(WriteItem::U32(fields.len() as u32));
                    for a in type_args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                Term::Match {
                    scrutinee,
                    ret_ty,
                    arms,
                } => {
                    w.write_u8(36);
                    for arm in arms.iter().rev() {
                        stack.push(WriteItem::MatchArm(arm));
                    }
                    stack.push(WriteItem::U32(arms.len() as u32));
                    stack.push(WriteItem::Term(ret_ty));
                    stack.push(WriteItem::Term(scrutinee));
                }
                Term::Rec {
                    mult,
                    arg_ty,
                    ret_ty,
                    body,
                } => {
                    w.write_u8(37);
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(ret_ty));
                    stack.push(WriteItem::Term(arg_ty));
                }
                Term::BorrowTy(inner) => {
                    w.write_u8(38);
                    stack.push(WriteItem::Term(inner));
                }
                Term::Borrow { target, obs, cont } => {
                    w.write_u8(39);
                    stack.push(WriteItem::Term(cont));
                    stack.push(WriteItem::Term(obs));
                    stack.push(WriteItem::Term(target));
                }
                Term::TryAlt { primary, fallback } => {
                    w.write_u8(40);
                    stack.push(WriteItem::Term(fallback));
                    stack.push(WriteItem::Term(primary));
                }
            },
        }
    }
}

enum TermFrame {
    Unary(u8),
    Proj,
    Binary {
        tag: u8,
        usage: Usage,
        first: Option<Term>,
    },
    Ternary {
        tag: u8,
        usage: Usage,
        args: Vec<Term>,
    },
    PrimOp {
        op: PrimOp,
        total: usize,
        args: Vec<Term>,
    },
    DataTy {
        name: String,
        total: usize,
        args: Vec<Term>,
    },
    Record {
        is_val: bool,
        total: usize,
        cur_name: String,
        fields: Vec<(String, Term)>,
    },
    Ctor {
        data_name: String,
        ctor_idx: usize,
        tlen: usize,
        flen: usize,
        type_args: Vec<Term>,
        fields: Vec<Term>,
    },
    Match {
        scrutinee: Option<Term>,
        ret_ty: Option<Term>,
        total_arms: usize,
        cur_arm: Option<(usize, usize)>,
        arms: Vec<MatchArm>,
    },
}

/// Maximum constructor fields allowed per wire `MatchArm` (`R7-S2-05`).
const MAX_MATCH_ARM_FIELDS: usize = 256;

fn validate_wire_field_name(field: &str, allow_match_arm_sentinel: bool) -> Result<(), ObjError> {
    let ok = crate::path::is_valid_slot_segment(field)
        || (allow_match_arm_sentinel
            && (field == "__scrut__"
                || field == "__motive__"
                || field
                    .strip_prefix("arm:")
                    .is_some_and(crate::path::is_valid_slot_segment)));
    if !ok {
        return Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "RecordField",
            field.as_bytes().first().copied().unwrap_or(0),
        )));
    }
    Ok(())
}

/// Iteratively decode a `Term` from `WireReader` using an explicit heap frame stack
/// (`O(1)` call stack regardless of nesting, hard depth cap `MAX_WIRE_DEPTH` for
/// non-tail nesting and `MAX_LET_CHAIN` for flat `Term::Let` continuation spines).
pub fn read_term(r: &mut WireReader<'_>) -> Result<Term, ObjError> {
    let mut frames: Vec<TermFrame> = Vec::new();
    let mut let_tail_depth: usize = 0;
    'decode: loop {
        let non_let_depth = frames.len() - let_tail_depth;
        if non_let_depth >= MAX_WIRE_DEPTH {
            return Err(ObjError::WireDecode(HashError::MaxDepthExceeded(
                MAX_WIRE_DEPTH,
            )));
        }
        if let_tail_depth >= MAX_LET_CHAIN {
            return Err(ObjError::WireDecode(HashError::MaxDepthExceeded(
                MAX_LET_CHAIN,
            )));
        }
        let tag = r.read_u8().map_err(ObjError::WireDecode)?;
        let mut completed: Term = match tag {
            0 => Term::Type(r.read_u32().map_err(ObjError::WireDecode)?),
            1 => Term::Prop,
            2 => Term::Var(r.read_u32().map_err(ObjError::WireDecode)? as usize),
            3 => {
                let g = r.read_str().map_err(ObjError::WireDecode)?;
                validate_wire_global(&g)?;
                Term::slot(g)
            }
            41 => {
                let tag_id = r.read_u32().map_err(ObjError::WireDecode)?;
                Term::builtin(builtin_from_wire_tag(tag_id)?)
            }
            42 => {
                return Err(ObjError::EnvelopeDecode(
                    "GlobalKey::Layer is forbidden in wire envelopes".into(),
                ));
            }
            4 | 5 | 8 => {
                let usage = read_usage(r)?;
                frames.push(TermFrame::Binary {
                    tag,
                    usage,
                    first: None,
                });
                continue 'decode;
            }
            6 | 10 | 19 | 28 | 40 => {
                frames.push(TermFrame::Binary {
                    tag,
                    usage: Usage::Many,
                    first: None,
                });
                continue 'decode;
            }
            7 | 9 | 37 => {
                let usage = read_usage(r)?;
                frames.push(TermFrame::Ternary {
                    tag,
                    usage,
                    args: Vec::with_capacity(3),
                });
                continue 'decode;
            }
            11 => Term::UnitTy,
            12 => Term::UnitVal,
            13 => Term::BoolTy,
            14 => Term::BoolVal(r.read_bool().map_err(ObjError::WireDecode)?),
            15 | 18 | 39 => {
                frames.push(TermFrame::Ternary {
                    tag,
                    usage: Usage::Many,
                    args: Vec::with_capacity(3),
                });
                continue 'decode;
            }
            16 => Term::IntTy(read_int_kind(r)?),
            17 => {
                let k = read_int_kind(r)?;
                let raw = r.read_u64().map_err(ObjError::WireDecode)?;
                if raw != k.normalize(raw) {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical IntVal({k}, {raw:#x}): high bits outside width must be zero"
                    )));
                }
                Term::IntVal(k, raw)
            }
            20 => Term::StrTy,
            21 => Term::StrVal(r.read_str().map_err(ObjError::WireDecode)?),
            22 => Term::BytesTy,
            23 => {
                let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                Term::BytesVal(r.read_exact(len).map_err(ObjError::WireDecode)?.to_vec())
            }
            24 => {
                let op = read_prim_op(r)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    Term::PrimOp {
                        op,
                        args: Vec::new(),
                    }
                } else {
                    frames.push(TermFrame::PrimOp {
                        op,
                        total,
                        args: Vec::with_capacity(total.min(16)),
                    });
                    continue 'decode;
                }
            }
            25 | 26 => {
                let is_val = tag == 26;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    if is_val {
                        Term::RecordVal(Vec::new())
                    } else {
                        Term::RecordTy(Vec::new())
                    }
                } else {
                    let cur_name = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&cur_name, is_val)?;
                    frames.push(TermFrame::Record {
                        is_val,
                        total,
                        cur_name,
                        fields: Vec::with_capacity(total.min(64)),
                    });
                    continue 'decode;
                }
            }
            27 => {
                frames.push(TermFrame::Proj);
                continue 'decode;
            }
            29 | 30 | 31 | 32 | 33 | 38 => {
                frames.push(TermFrame::Unary(tag));
                continue 'decode;
            }
            34 => {
                let name = r.read_str().map_err(ObjError::WireDecode)?;
                validate_wire_data_name(&name)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    Term::DataTy {
                        name,
                        args: Vec::new(),
                    }
                } else {
                    frames.push(TermFrame::DataTy {
                        name,
                        total,
                        args: Vec::with_capacity(total.min(16)),
                    });
                    continue 'decode;
                }
            }
            35 => {
                let data_name = r.read_str().map_err(ObjError::WireDecode)?;
                validate_wire_ctor_name(&data_name)?;
                let ctor_idx = decode_ctor_idx(r.read_u32().map_err(ObjError::WireDecode)?);
                let tlen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if tlen > 0 {
                    frames.push(TermFrame::Ctor {
                        data_name,
                        ctor_idx,
                        tlen,
                        flen: usize::MAX, // read after type_args finish
                        type_args: Vec::with_capacity(tlen.min(16)),
                        fields: Vec::new(),
                    });
                    continue 'decode;
                }
                let flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if flen == 0 {
                    Term::Ctor {
                        data_name,
                        ctor_idx,
                        type_args: Vec::new(),
                        fields: Vec::new(),
                    }
                } else {
                    frames.push(TermFrame::Ctor {
                        data_name,
                        ctor_idx,
                        tlen: 0,
                        flen,
                        type_args: Vec::new(),
                        fields: Vec::with_capacity(flen.min(64)),
                    });
                    continue 'decode;
                }
            }
            36 => {
                frames.push(TermFrame::Match {
                    scrutinee: None,
                    ret_ty: None,
                    total_arms: 0,
                    cur_arm: None,
                    arms: Vec::new(),
                });
                continue 'decode;
            }
            other => {
                return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                    "Term", other,
                )));
            }
        };

        // Deliver `completed` upward through finished parent frames.
        while let Some(frame) = frames.pop() {
            completed = match frame {
                TermFrame::Unary(29) => Term::LazyTy(Box::new(completed)),
                TermFrame::Unary(30) => Term::LazyVal(Box::new(completed)),
                TermFrame::Unary(31) => Term::Force(Box::new(completed)),
                TermFrame::Unary(32) => Term::IsFlat(Box::new(completed)),
                TermFrame::Unary(33) => Term::FlatProof(Box::new(completed)),
                TermFrame::Unary(38) => Term::BorrowTy(Box::new(completed)),
                TermFrame::Unary(_) => unreachable!(),
                TermFrame::Proj => {
                    let field = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&field, false)?;
                    Term::Proj {
                        expr: Box::new(completed),
                        field,
                    }
                }
                TermFrame::Binary {
                    tag,
                    usage,
                    first: None,
                } => {
                    frames.push(TermFrame::Binary {
                        tag,
                        usage,
                        first: Some(completed),
                    });
                    continue 'decode;
                }
                TermFrame::Binary {
                    tag,
                    usage,
                    first: Some(a),
                } => match tag {
                    4 => Term::Pi {
                        mult: usage,
                        param_ty: Box::new(a),
                        body_ty: Box::new(completed),
                    },
                    5 => Term::Lam {
                        mult: usage,
                        param_ty: Box::new(a),
                        body: Box::new(completed),
                    },
                    6 => Term::App {
                        fun: Box::new(a),
                        arg: Box::new(completed),
                    },
                    8 => Term::Sigma {
                        fst_mult: usage,
                        fst_ty: Box::new(a),
                        snd_ty: Box::new(completed),
                    },
                    10 => Term::LetPair {
                        pair: Box::new(a),
                        body: Box::new(completed),
                    },
                    19 => Term::Refl {
                        ty: Box::new(a),
                        val: Box::new(completed),
                    },
                    28 => Term::ArrayTy {
                        len: Box::new(a),
                        elem_ty: Box::new(completed),
                    },
                    40 => Term::TryAlt {
                        primary: Box::new(a),
                        fallback: Box::new(completed),
                    },
                    _ => unreachable!(),
                },
                TermFrame::Ternary {
                    tag,
                    usage,
                    mut args,
                } => {
                    if tag == 7 && args.len() == 2 {
                        let_tail_depth -= 1;
                    }
                    args.push(completed);
                    if args.len() < 3 {
                        if tag == 7 && args.len() == 2 {
                            let_tail_depth += 1;
                        }
                        frames.push(TermFrame::Ternary { tag, usage, args });
                        continue 'decode;
                    }
                    let mut it = args.into_iter();
                    let a = it.next().unwrap();
                    let b = it.next().unwrap();
                    let c = it.next().unwrap();
                    match tag {
                        7 => Term::Let {
                            mult: usage,
                            ty: Box::new(a),
                            val: Box::new(b),
                            body: Box::new(c),
                        },
                        9 => Term::Pair {
                            fst_mult: usage,
                            fst: Box::new(a),
                            snd: Box::new(b),
                            sigma_ty: Box::new(c),
                        },
                        15 => Term::If {
                            cond: Box::new(a),
                            then_br: Box::new(b),
                            else_br: Box::new(c),
                        },
                        18 => Term::Eq {
                            ty: Box::new(a),
                            lhs: Box::new(b),
                            rhs: Box::new(c),
                        },
                        37 => Term::Rec {
                            mult: usage,
                            arg_ty: Box::new(a),
                            ret_ty: Box::new(b),
                            body: Box::new(c),
                        },
                        39 => Term::Borrow {
                            target: Box::new(a),
                            obs: Box::new(b),
                            cont: Box::new(c),
                        },
                        _ => unreachable!(),
                    }
                }
                TermFrame::PrimOp {
                    op,
                    total,
                    mut args,
                } => {
                    args.push(completed);
                    if args.len() < total {
                        frames.push(TermFrame::PrimOp { op, total, args });
                        continue 'decode;
                    }
                    Term::PrimOp { op, args }
                }
                TermFrame::DataTy {
                    name,
                    total,
                    mut args,
                } => {
                    args.push(completed);
                    if args.len() < total {
                        frames.push(TermFrame::DataTy { name, total, args });
                        continue 'decode;
                    }
                    Term::DataTy { name, args }
                }
                TermFrame::Record {
                    is_val,
                    total,
                    cur_name,
                    mut fields,
                } => {
                    fields.push((cur_name, completed));
                    if fields.len() < total {
                        let next_name = r.read_str().map_err(ObjError::WireDecode)?;
                        validate_wire_field_name(&next_name, is_val)?;
                        frames.push(TermFrame::Record {
                            is_val,
                            total,
                            cur_name: next_name,
                            fields,
                        });
                        continue 'decode;
                    }
                    if is_val {
                        Term::RecordVal(fields)
                    } else {
                        Term::RecordTy(fields)
                    }
                }
                TermFrame::Ctor {
                    data_name,
                    ctor_idx,
                    tlen,
                    mut flen,
                    mut type_args,
                    mut fields,
                } => {
                    if type_args.len() < tlen {
                        type_args.push(completed);
                        if type_args.len() < tlen {
                            frames.push(TermFrame::Ctor {
                                data_name,
                                ctor_idx,
                                tlen,
                                flen,
                                type_args,
                                fields,
                            });
                            continue 'decode;
                        }
                        // Just finished reading `type_args`; now read `flen`.
                        flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                        if flen == 0 {
                            Term::Ctor {
                                data_name,
                                ctor_idx,
                                type_args,
                                fields,
                            }
                        } else {
                            fields.reserve(flen.min(64));
                            frames.push(TermFrame::Ctor {
                                data_name,
                                ctor_idx,
                                tlen,
                                flen,
                                type_args,
                                fields,
                            });
                            continue 'decode;
                        }
                    } else {
                        fields.push(completed);
                        if fields.len() < flen {
                            frames.push(TermFrame::Ctor {
                                data_name,
                                ctor_idx,
                                tlen,
                                flen,
                                type_args,
                                fields,
                            });
                            continue 'decode;
                        }
                        Term::Ctor {
                            data_name,
                            ctor_idx,
                            type_args,
                            fields,
                        }
                    }
                }
                TermFrame::Match {
                    scrutinee,
                    ret_ty,
                    total_arms,
                    cur_arm,
                    mut arms,
                } => match (scrutinee, ret_ty) {
                    (None, _) => {
                        frames.push(TermFrame::Match {
                            scrutinee: Some(completed),
                            ret_ty: None,
                            total_arms,
                            cur_arm,
                            arms,
                        });
                        continue 'decode;
                    }
                    (Some(scrut), None) => {
                        let total_arms = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                        if total_arms == 0 {
                            Term::Match {
                                scrutinee: Box::new(scrut),
                                ret_ty: Box::new(completed),
                                arms,
                            }
                        } else {
                            arms.reserve(total_arms.min(64));
                            let ctor_idx =
                                decode_ctor_idx(r.read_u32().map_err(ObjError::WireDecode)?);
                            let field_count = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            if field_count > MAX_MATCH_ARM_FIELDS {
                                return Err(ObjError::ResourceLimitExceeded(format!(
                                    "MatchArm.field_count {field_count} exceeds {MAX_MATCH_ARM_FIELDS}"
                                )));
                            }
                            frames.push(TermFrame::Match {
                                scrutinee: Some(scrut),
                                ret_ty: Some(completed),
                                total_arms,
                                cur_arm: Some((ctor_idx, field_count)),
                                arms,
                            });
                            continue 'decode;
                        }
                    }
                    (Some(scrut), Some(rty)) => {
                        let (ctor_idx, field_count) = cur_arm.unwrap();
                        arms.push(MatchArm {
                            ctor_idx,
                            field_count,
                            body: completed,
                        });
                        if arms.len() < total_arms {
                            let next_ctor =
                                decode_ctor_idx(r.read_u32().map_err(ObjError::WireDecode)?);
                            let next_fc = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            if next_fc > MAX_MATCH_ARM_FIELDS {
                                return Err(ObjError::ResourceLimitExceeded(format!(
                                    "MatchArm.field_count {next_fc} exceeds {MAX_MATCH_ARM_FIELDS}"
                                )));
                            }
                            frames.push(TermFrame::Match {
                                scrutinee: Some(scrut),
                                ret_ty: Some(rty),
                                total_arms,
                                cur_arm: Some((next_ctor, next_fc)),
                                arms,
                            });
                            continue 'decode;
                        }
                        Term::Match {
                            scrutinee: Box::new(scrut),
                            ret_ty: Box::new(rty),
                            arms,
                        }
                    }
                },
            };
        }
        return Ok(completed);
    }
}

fn write_opt_term(w: &mut WireWriter, t: Option<&Term>) {
    match t {
        None => {
            w.write_u8(0);
        }
        Some(term) => {
            w.write_u8(1);
            write_term(w, term);
        }
    }
}

fn read_opt_term(r: &mut WireReader<'_>) -> Result<Option<Term>, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => Ok(None),
        1 => Ok(Some(read_term(r)?)),
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "Option<Term>",
            b,
        ))),
    }
}

fn write_read_dep(w: &mut WireWriter, dep: &ReadDep) {
    match dep {
        ReadDep::Interface { depth, path } => {
            w.write_u8(0).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        ReadDep::Impl { depth, path } => {
            w.write_u8(1).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        ReadDep::PriorInterface { depth, path } => {
            w.write_u8(2).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        ReadDep::PriorImpl { depth, path } => {
            w.write_u8(3).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
    }
}

fn read_read_dep(r: &mut WireReader<'_>) -> Result<ReadDep, ObjError> {
    let tag = r.read_u8().map_err(ObjError::WireDecode)?;
    let depth = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let path = read_slot_path(r)?;
    match tag {
        0 => Ok(ReadDep::Interface { depth, path }),
        1 => Ok(ReadDep::Impl { depth, path }),
        2 => Ok(ReadDep::PriorInterface { depth, path }),
        3 => Ok(ReadDep::PriorImpl { depth, path }),
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "ReadDep", b,
        ))),
    }
}

fn write_read_deps(w: &mut WireWriter, deps: &[ReadDep]) {
    w.write_u32(deps.len() as u32);
    for d in deps {
        write_read_dep(w, d);
    }
}

fn read_read_deps(r: &mut WireReader<'_>) -> Result<Vec<ReadDep>, ObjError> {
    let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut deps = Vec::with_capacity(len.min(256));
    for _ in 0..len {
        deps.push(read_read_dep(r)?);
    }
    Ok(deps)
}

fn write_spec_ref(w: &mut WireWriter, refs: &mut RefTable, spec: &SpecHash) {
    let idx = refs.intern(spec.as_content_hash().clone());
    w.write_u32(idx.0);
}

fn read_spec_ref(r: &mut WireReader<'_>, refs: &[ContentHash]) -> Result<SpecHash, ObjError> {
    Ok(SpecHash::from_content_hash(read_ref_idx(r, refs)?))
}

fn write_parent_edge(w: &mut WireWriter, refs: &mut RefTable, edge: &ParentEdge) {
    match edge {
        ParentEdge::Static { spec, edge_map } => {
            w.write_u8(0);
            write_spec_ref(w, refs, spec);
            write_edge_map(w, edge_map);
        }
        ParentEdge::LateBound {
            depth,
            target_slot,
            edge_map,
        } => {
            w.write_u8(1).write_u32(*depth as u32);
            write_slot_path(w, target_slot);
            write_edge_map(w, edge_map);
        }
    }
}

fn read_parent_edge(r: &mut WireReader<'_>, refs: &[ContentHash]) -> Result<ParentEdge, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => {
            let spec = read_spec_ref(r, refs)?;
            let edge_map = read_edge_map(r)?;
            Ok(ParentEdge::Static { spec, edge_map })
        }
        1 => {
            let depth = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let target_slot = read_slot_path(r)?;
            let edge_map = read_edge_map(r)?;
            Ok(ParentEdge::LateBound {
                depth,
                target_slot,
                edge_map,
            })
        }
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "ParentEdge",
            b,
        ))),
    }
}

fn read_schema_flags(r: &mut WireReader<'_>) -> Result<(bool, ResourceMode), ObjError> {
    let flags = r.read_u8().map_err(ObjError::WireDecode)?;
    let is_opaque = (flags & 1) != 0;
    let mode = ResourceMode::from_tag(flags >> 1).ok_or(ObjError::WireDecode(
        HashError::InvalidWireTag("ResourceMode", flags >> 1),
    ))?;
    Ok((is_opaque, mode))
}

fn write_slot_body(w: &mut WireWriter, body: &SlotBody) {
    match body {
        SlotBody::Term { term, deps } => {
            w.write_u8(0);
            write_term(w, term);
            write_read_deps(w, deps);
        }
        SlotBody::DataSchema {
            params,
            is_opaque,
            mode,
            deps,
        } => {
            w.write_u8(1)
                .write_u8((*is_opaque as u8) | (mode.tag() << 1))
                .write_u32(params.len() as u32);
            for (u, ty) in params {
                write_usage(w, *u);
                write_term(w, ty);
            }
            write_read_deps(w, deps);
        }
        SlotBody::CtorField { fields, deps } => {
            w.write_u8(2).write_u32(fields.len() as u32);
            for (u, ty) in fields {
                write_usage(w, *u);
                write_term(w, ty);
            }
            write_read_deps(w, deps);
        }
        SlotBody::StructSchema { is_opaque, mode } => {
            w.write_u8(3)
                .write_u8((*is_opaque as u8) | (mode.tag() << 1));
        }
        SlotBody::StructField { field_ty, deps } => {
            w.write_u8(4);
            write_term(w, field_ty);
            write_read_deps(w, deps);
        }
    }
}

fn read_slot_body(r: &mut WireReader<'_>) -> Result<SlotBody, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => {
            let term = read_term(r)?;
            let deps = read_read_deps(r)?;
            Ok(SlotBody::Term { term, deps })
        }
        1 => {
            let (is_opaque, mode) = read_schema_flags(r)?;
            let plen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut params = Vec::with_capacity(plen.min(32));
            for _ in 0..plen {
                params.push((read_usage(r)?, read_term(r)?));
            }
            let deps = read_read_deps(r)?;
            Ok(SlotBody::DataSchema {
                params,
                is_opaque,
                mode,
                deps,
            })
        }
        2 => {
            let flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut fields = Vec::with_capacity(flen.min(64));
            for _ in 0..flen {
                fields.push((read_usage(r)?, read_term(r)?));
            }
            let deps = read_read_deps(r)?;
            Ok(SlotBody::CtorField { fields, deps })
        }
        3 => {
            let (is_opaque, mode) = read_schema_flags(r)?;
            Ok(SlotBody::StructSchema { is_opaque, mode })
        }
        4 => {
            let field_ty = read_term(r)?;
            let deps = read_read_deps(r)?;
            Ok(SlotBody::StructField { field_ty, deps })
        }
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "SlotBody", b,
        ))),
    }
}

pub fn write_spec_delta(w: &mut WireWriter, refs: &mut RefTable, delta: &SpecDelta) {
    w.write_u32(delta.add_parents.len() as u32);
    for p in &delta.add_parents {
        write_parent_edge(w, refs, p);
    }
    w.write_u32(delta.remove_parents.len() as u32);
    for rp in &delta.remove_parents {
        write_spec_ref(w, refs, rp);
    }
    match &delta.replace_parents {
        None => {
            w.write_u8(0);
        }
        Some(ps) => {
            w.write_u8(1).write_u32(ps.len() as u32);
            for p in ps {
                write_parent_edge(w, refs, p);
            }
        }
    }
    w.write_u32(delta.clauses.len() as u32);
    for c in &delta.clauses {
        write_slot_clause(w, refs, c);
    }
}

pub fn read_spec_delta(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
) -> Result<SpecDelta, ObjError> {
    read_spec_delta_depth(r, refs, 0)
}

fn read_spec_delta_depth(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    depth: usize,
) -> Result<SpecDelta, ObjError> {
    if depth >= MAX_DELTA_DEPTH {
        return Err(ObjError::WireDecode(HashError::MaxDepthExceeded(
            MAX_DELTA_DEPTH,
        )));
    }
    let add_len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut add_parents = Vec::with_capacity(add_len.min(64));
    for _ in 0..add_len {
        add_parents.push(read_parent_edge(r, refs)?);
    }
    let rem_len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut remove_parents = Vec::with_capacity(rem_len.min(64));
    for _ in 0..rem_len {
        remove_parents.push(read_spec_ref(r, refs)?);
    }
    let replace_parents = match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => None,
        1 => {
            let n = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut ps = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                ps.push(read_parent_edge(r, refs)?);
            }
            Some(ps)
        }
        b => {
            return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                "Option<Parents>",
                b,
            )));
        }
    };
    let cl_len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut clauses = Vec::with_capacity(cl_len.min(256));
    for _ in 0..cl_len {
        clauses.push(read_slot_clause_depth(r, refs, depth)?);
    }
    Ok(SpecDelta {
        add_parents,
        remove_parents,
        replace_parents,
        clauses,
    })
}

fn write_slot_clause(w: &mut WireWriter, refs: &mut RefTable, clause: &SlotClause) {
    write_slot_path(w, &clause.path);
    match &clause.kind {
        ClauseKind::Abstract { contract, deps } => {
            w.write_u8(0);
            write_term(w, contract);
            write_read_deps(w, deps);
        }
        ClauseKind::Default { contract, body } => {
            w.write_u8(1);
            write_opt_term(w, contract.as_ref());
            write_slot_body(w, body);
        }
        ClauseKind::Introduce { contract, body } => {
            w.write_u8(2);
            write_term(w, contract);
            write_slot_body(w, body);
        }
        ClauseKind::Override {
            contract,
            body,
            uses_prior,
        } => {
            w.write_u8(3).write_bool(*uses_prior);
            write_opt_term(w, contract.as_ref());
            write_slot_body(w, body);
        }
        ClauseKind::Extend(delta) => {
            w.write_u8(4);
            write_spec_delta(w, refs, delta);
        }
        ClauseKind::Replace { contract, body } => {
            w.write_u8(5);
            write_term(w, contract);
            write_slot_body(w, body);
        }
        ClauseKind::Remove => {
            w.write_u8(6);
        }
        ClauseKind::RemoveTree => {
            w.write_u8(7);
        }
    }
}

fn read_slot_clause_depth(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    depth: usize,
) -> Result<SlotClause, ObjError> {
    if depth >= MAX_DELTA_DEPTH {
        return Err(ObjError::WireDecode(HashError::MaxDepthExceeded(
            MAX_DELTA_DEPTH,
        )));
    }
    let path = read_slot_path(r)?;
    let kind = match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => ClauseKind::Abstract {
            contract: read_term(r)?,
            deps: read_read_deps(r)?,
        },
        1 => ClauseKind::Default {
            contract: read_opt_term(r)?,
            body: read_slot_body(r)?,
        },
        2 => ClauseKind::Introduce {
            contract: read_term(r)?,
            body: read_slot_body(r)?,
        },
        3 => {
            let uses_prior = r.read_bool().map_err(ObjError::WireDecode)?;
            let contract = read_opt_term(r)?;
            let body = read_slot_body(r)?;
            ClauseKind::Override {
                contract,
                body,
                uses_prior,
            }
        }
        4 => ClauseKind::Extend(read_spec_delta_depth(r, refs, depth + 1)?),
        5 => ClauseKind::Replace {
            contract: read_term(r)?,
            body: read_slot_body(r)?,
        },
        6 => ClauseKind::Remove,
        7 => ClauseKind::RemoveTree,
        b => {
            return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                "ClauseKind",
                b,
            )));
        }
    };
    Ok(SlotClause { path, kind })
}

/// Pack a `SpecNode` into its canonical crypto-agile `CasEnvelope` (`NodeKind::Spec`).
pub fn pack_spec_envelope(spec: &SpecNode, alg: HashAlg) -> CasEnvelope {
    let mut w = WireWriter::new();
    let mut refs = RefTable::default();
    w.write_u32(spec.parents.len() as u32);
    for p in &spec.parents {
        write_parent_edge(&mut w, &mut refs, p);
    }
    w.write_u32(spec.clauses.len() as u32);
    for c in &spec.clauses {
        write_slot_clause(&mut w, &mut refs, c);
    }
    CasEnvelope::new(NodeKind::Spec, alg, refs.into_refs(), w.into_bytes())
}

/// Unpack a `SpecNode` from a `NodeKind::Spec` `CasEnvelope`.
pub fn unpack_spec_envelope(env: &CasEnvelope) -> Result<SpecNode, ObjError> {
    if env.kind != NodeKind::Spec {
        return Err(ObjError::EnvelopeDecode(format!(
            "expected spec envelope, found {}",
            env.kind.name()
        )));
    }
    let mut r = WireReader::new(&env.body);
    let plen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut parents = Vec::with_capacity(plen.min(64));
    for _ in 0..plen {
        parents.push(read_parent_edge(&mut r, &env.refs)?);
    }
    let clen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut clauses = Vec::with_capacity(clen.min(512));
    for _ in 0..clen {
        clauses.push(read_slot_clause_depth(&mut r, &env.refs, 0)?);
    }
    if !r.is_eof() {
        return Err(ObjError::WireDecode(HashError::TrailingBytes(
            r.remaining(),
        )));
    }
    let spec = SpecNode { parents, clauses };
    // Reject non-canonical envelopes with unused or duplicate `env.refs` entries (AUD-055a).
    let mut expected_refs = RefTable::default();
    collect_spec_refs_in_order(&spec, &mut expected_refs);
    if expected_refs.into_refs() != env.refs {
        return Err(ObjError::EnvelopeDecode(
            "non-canonical Spec envelope: refs table does not match referenced SpecHashes".into(),
        ));
    }
    Ok(spec)
}

fn collect_delta_refs_in_order(delta: &SpecDelta, refs: &mut RefTable) {
    for p in &delta.add_parents {
        if let ParentEdge::Static { spec, .. } = p {
            refs.intern(spec.as_content_hash().clone());
        }
    }
    for rp in &delta.remove_parents {
        refs.intern(rp.as_content_hash().clone());
    }
    if let Some(ps) = &delta.replace_parents {
        for p in ps {
            if let ParentEdge::Static { spec, .. } = p {
                refs.intern(spec.as_content_hash().clone());
            }
        }
    }
    for c in &delta.clauses {
        if let ClauseKind::Extend(sub) = &c.kind {
            collect_delta_refs_in_order(sub, refs);
        }
    }
}

fn collect_spec_refs_in_order(spec: &SpecNode, refs: &mut RefTable) {
    for p in &spec.parents {
        if let ParentEdge::Static { spec, .. } = p {
            refs.intern(spec.as_content_hash().clone());
        }
    }
    for c in &spec.clauses {
        if let ClauseKind::Extend(sub) = &c.kind {
            collect_delta_refs_in_order(sub, refs);
        }
    }
}
