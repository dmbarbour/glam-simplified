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
use glam_kernel::{ArithOp, BuiltinId, IntKind, PrimOp, ResourceMode, Sort, Usage};

use crate::ObjError;
use crate::ast::{ObjCtorRef, ObjMatchArm, ObjNamedMatchArm, ObjTerm, SchemaRef, SlotRef};
use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode};

/// Hard recursion cap on untrusted wire AST decoding to prevent stack-overflow DoS (AUD-037).
pub const MAX_WIRE_DEPTH: usize = 256;
/// Hard cap on flat `ObjTerm::Let` continuation spines (supporting large `:let*` / `:seq` blocks, `R4-S2-10`).
pub const MAX_LET_CHAIN: usize = 8192;
/// Hard nesting cap on recursive `ClauseKind::Extend(SpecDelta)` decoding.
pub const MAX_DELTA_DEPTH: usize = 32;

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

fn write_slot_ref(w: &mut WireWriter, r: &SlotRef) {
    match r {
        SlotRef::Final { depth, path } => {
            w.write_u8(0).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        SlotRef::Prior { depth, path } => {
            w.write_u8(1).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        SlotRef::RootAnchored { is_prior, path } => {
            // Internal-only Phase 2 reference; tag 2 is always rejected on wire decode.
            w.write_u8(2).write_u8(u8::from(*is_prior));
            write_slot_path(w, path);
        }
    }
}

fn read_slot_ref(r: &mut WireReader<'_>) -> Result<SlotRef, ObjError> {
    let kind = r.read_u8().map_err(ObjError::WireDecode)?;
    match kind {
        0 | 1 => {
            let depth = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            if depth > crate::path::MAX_PATH_SEGMENTS {
                return Err(ObjError::EnvelopeDecode(format!(
                    "wire SlotRef depth {depth} exceeds maximum ({})",
                    crate::path::MAX_PATH_SEGMENTS
                )));
            }
            let path = read_slot_path(r)?;
            if kind == 0 {
                Ok(SlotRef::Final { depth, path })
            } else {
                Ok(SlotRef::Prior { depth, path })
            }
        }
        2 => Err(ObjError::EnvelopeDecode(
            "RootAnchored SlotRef is forbidden in wire envelopes".into(),
        )),
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "SlotRef", b,
        ))),
    }
}

fn write_schema_ref(w: &mut WireWriter, r: &SchemaRef) {
    match r {
        SchemaRef::Final { depth, path } => {
            w.write_u8(0).write_u32(*depth as u32);
            write_slot_path(w, path);
        }
        SchemaRef::RootAnchored(path) => {
            // Internal-only Phase 2 reference; tag 1 is always rejected on wire decode.
            w.write_u8(1);
            write_slot_path(w, path);
        }
    }
}

fn read_schema_ref(r: &mut WireReader<'_>) -> Result<SchemaRef, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => {
            let depth = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            if depth > crate::path::MAX_PATH_SEGMENTS {
                return Err(ObjError::EnvelopeDecode(format!(
                    "wire SchemaRef depth {depth} exceeds maximum ({})",
                    crate::path::MAX_PATH_SEGMENTS
                )));
            }
            let path = read_slot_path(r)?;
            Ok(SchemaRef::Final { depth, path })
        }
        1 => Err(ObjError::EnvelopeDecode(
            "RootAnchored SchemaRef is forbidden in wire envelopes".into(),
        )),
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "SchemaRef",
            b,
        ))),
    }
}

fn write_ctor_ref(w: &mut WireWriter, c: &ObjCtorRef) {
    match c {
        ObjCtorRef::ByIdx(idx) => {
            w.write_u8(0).write_u32(*idx as u32);
        }
        ObjCtorRef::ByName(name) => {
            w.write_u8(1).write_str(name);
        }
    }
}

fn read_ctor_ref(r: &mut WireReader<'_>) -> Result<ObjCtorRef, ObjError> {
    match r.read_u8().map_err(ObjError::WireDecode)? {
        0 => Ok(ObjCtorRef::ByIdx(
            r.read_u32().map_err(ObjError::WireDecode)? as usize,
        )),
        1 => {
            let name = r.read_str().map_err(ObjError::WireDecode)?;
            if !crate::path::is_valid_slot_segment(&name) {
                return Err(ObjError::EnvelopeDecode(format!(
                    "invalid Ctor name in wire envelope: '{name}'"
                )));
            }
            Ok(ObjCtorRef::ByName(name))
        }
        b => Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "ObjCtorRef",
            b,
        ))),
    }
}

fn builtin_from_wire_tag(tag: u32) -> Result<BuiltinId, ObjError> {
    u16::try_from(tag)
        .ok()
        .and_then(BuiltinId::from_tag)
        .ok_or_else(|| ObjError::EnvelopeDecode(format!("unknown BuiltinId wire tag {tag}")))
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
    let b = r.read_u8().map_err(ObjError::WireDecode)?;
    Usage::from_tag(b).ok_or(ObjError::WireDecode(HashError::InvalidWireTag("Usage", b)))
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
    w.write_u8(op.tag() as u8);
    match op {
        PrimOp::IntAddWrap(k)
        | PrimOp::IntSubWrap(k)
        | PrimOp::IntMulWrap(k)
        | PrimOp::IntAnd(k)
        | PrimOp::IntOr(k)
        | PrimOp::IntXor(k)
        | PrimOp::IntShl(k)
        | PrimOp::IntShr(k)
        | PrimOp::IntEq(k)
        | PrimOp::IntNe(k)
        | PrimOp::IntLt(k)
        | PrimOp::IntLe(k)
        | PrimOp::BytesPushLe(k)
        | PrimOp::IntAddCarry(k)
        | PrimOp::IntSubBorrow(k)
        | PrimOp::IntMulWide(k) => write_int_kind(w, k),
        PrimOp::IntArithOk(k, aop) | PrimOp::IntExact(k, aop) | PrimOp::IntOpt(k, aop) => {
            write_int_kind(w, k);
            w.write_u8(aop.tag());
        }
        PrimOp::IntCast { from, to } => {
            write_int_kind(w, from);
            write_int_kind(w, to);
        }
        PrimOp::BoolNot
        | PrimOp::BoolAnd
        | PrimOp::BoolOr
        | PrimOp::StrConcat
        | PrimOp::StrFromU64
        | PrimOp::BytesLen
        | PrimOp::BytesConcat
        | PrimOp::BytesSlice
        | PrimOp::BytesGet
        | PrimOp::BytesEq => {}
    }
}

fn read_prim_op(r: &mut WireReader<'_>) -> Result<PrimOp, ObjError> {
    use glam_kernel::PrimOpTag as T;
    let b = r.read_u8().map_err(ObjError::WireDecode)?;
    let tag = T::from_u8(b).ok_or(ObjError::WireDecode(HashError::InvalidWireTag("PrimOp", b)))?;
    Ok(match tag {
        T::IntAddWrap => PrimOp::IntAddWrap(read_int_kind(r)?),
        T::IntSubWrap => PrimOp::IntSubWrap(read_int_kind(r)?),
        T::IntMulWrap => PrimOp::IntMulWrap(read_int_kind(r)?),
        T::IntArithOk => PrimOp::IntArithOk(read_int_kind(r)?, read_arith_op(r)?),
        T::IntExact => PrimOp::IntExact(read_int_kind(r)?, read_arith_op(r)?),
        T::IntAnd => PrimOp::IntAnd(read_int_kind(r)?),
        T::IntOr => PrimOp::IntOr(read_int_kind(r)?),
        T::IntXor => PrimOp::IntXor(read_int_kind(r)?),
        T::IntShl => PrimOp::IntShl(read_int_kind(r)?),
        T::IntShr => PrimOp::IntShr(read_int_kind(r)?),
        T::IntEq => PrimOp::IntEq(read_int_kind(r)?),
        T::IntNe => PrimOp::IntNe(read_int_kind(r)?),
        T::IntLt => PrimOp::IntLt(read_int_kind(r)?),
        T::IntLe => PrimOp::IntLe(read_int_kind(r)?),
        T::IntCast => PrimOp::IntCast {
            from: read_int_kind(r)?,
            to: read_int_kind(r)?,
        },
        T::BoolNot => PrimOp::BoolNot,
        T::BoolAnd => PrimOp::BoolAnd,
        T::BoolOr => PrimOp::BoolOr,
        T::StrConcat => PrimOp::StrConcat,
        T::StrFromU64 => PrimOp::StrFromU64,
        T::BytesLen => PrimOp::BytesLen,
        T::BytesConcat => PrimOp::BytesConcat,
        T::BytesPushLe => PrimOp::BytesPushLe(read_int_kind(r)?),
        T::IntOpt => PrimOp::IntOpt(read_int_kind(r)?, read_arith_op(r)?),
        T::IntAddCarry => PrimOp::IntAddCarry(read_int_kind(r)?),
        T::IntSubBorrow => PrimOp::IntSubBorrow(read_int_kind(r)?),
        T::IntMulWide => PrimOp::IntMulWide(read_int_kind(r)?),
        T::BytesSlice => PrimOp::BytesSlice,
        T::BytesGet => PrimOp::BytesGet,
        T::BytesEq => PrimOp::BytesEq,
    })
}

/// Iteratively encode an `ObjTerm` into `WireWriter` (`O(1)` Rust call stack for arbitrarily
/// deep `:let*` / `:seq` spines, `R4-S2-10`).
pub fn write_term(w: &mut WireWriter, root: &ObjTerm) {
    enum WriteItem<'a> {
        Term(&'a ObjTerm),
        Str(&'a str),
        U32(u32),
        MatchArm(&'a ObjMatchArm),
        NamedArm(&'a ObjNamedMatchArm),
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
                w.write_u32(arm.ctor_idx as u32)
                    .write_u32(arm.field_count as u32);
                stack.push(WriteItem::Term(&arm.body));
            }
            WriteItem::NamedArm(arm) => {
                w.write_str(&arm.ctor_name)
                    .write_u32(arm.binders.len() as u32);
                for u in &arm.binders {
                    write_usage(w, *u);
                }
                stack.push(WriteItem::Term(&arm.body));
            }
            WriteItem::Term(t) => match t {
                ObjTerm::Sort(s) => match s {
                    Sort::Val(u, m) if !m.is_substructural() => {
                        w.write_u8(0).write_u32(*u);
                    }
                    Sort::Prop => {
                        w.write_u8(1);
                    }
                    Sort::Val(u, m) => {
                        w.write_u8(51).write_u32(*u).write_u8(m.tag());
                    }
                    Sort::Comp(u, m) if !m.is_substructural() => {
                        w.write_u8(52).write_u32(*u);
                    }
                    Sort::Comp(u, m) => {
                        w.write_u8(54).write_u32(*u).write_u8(m.tag());
                    }
                    Sort::Borrow(u) => {
                        w.write_u8(53).write_u32(*u);
                    }
                },
                ObjTerm::Var(i) => {
                    w.write_u8(2).write_u32(*i as u32);
                }
                ObjTerm::Slot(sr) => {
                    w.write_u8(3);
                    write_slot_ref(w, sr);
                }
                ObjTerm::Builtin(b) => {
                    w.write_u8(41).write_u32(b.tag() as u32);
                }
                ObjTerm::Pi {
                    mult,
                    fn_mode,
                    param_ty,
                    body_ty,
                } => {
                    if fn_mode.is_substructural() {
                        w.write_u8(55).write_u8(fn_mode.tag());
                    } else {
                        w.write_u8(4);
                    }
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body_ty));
                    stack.push(WriteItem::Term(param_ty));
                }
                ObjTerm::Lam {
                    mult,
                    param_ty,
                    body,
                } => {
                    w.write_u8(5);
                    write_usage(w, *mult);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(param_ty));
                }
                ObjTerm::App { fun, arg } => {
                    w.write_u8(6);
                    stack.push(WriteItem::Term(arg));
                    stack.push(WriteItem::Term(fun));
                }
                ObjTerm::Let {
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
                ObjTerm::Sigma {
                    fst_mult,
                    fst_ty,
                    snd_ty,
                } => {
                    w.write_u8(8);
                    write_usage(w, *fst_mult);
                    stack.push(WriteItem::Term(snd_ty));
                    stack.push(WriteItem::Term(fst_ty));
                }
                ObjTerm::Pair {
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
                ObjTerm::LetPair { pair, body } => {
                    w.write_u8(10);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(pair));
                }
                ObjTerm::UnitTy => {
                    w.write_u8(11);
                }
                ObjTerm::UnitVal => {
                    w.write_u8(12);
                }
                ObjTerm::BoolTy => {
                    w.write_u8(13);
                }
                ObjTerm::BoolVal(b) => {
                    w.write_u8(14).write_bool(*b);
                }
                ObjTerm::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    w.write_u8(15);
                    stack.push(WriteItem::Term(else_br));
                    stack.push(WriteItem::Term(then_br));
                    stack.push(WriteItem::Term(cond));
                }
                ObjTerm::IntTy(k) => {
                    w.write_u8(16);
                    write_int_kind(w, *k);
                }
                ObjTerm::IntVal(k, n) => {
                    w.write_u8(17);
                    write_int_kind(w, *k);
                    w.write_u64(k.normalize(*n));
                }
                ObjTerm::Eq { ty, lhs, rhs } => {
                    w.write_u8(18);
                    stack.push(WriteItem::Term(rhs));
                    stack.push(WriteItem::Term(lhs));
                    stack.push(WriteItem::Term(ty));
                }
                ObjTerm::Refl { ty, val } => {
                    w.write_u8(19);
                    stack.push(WriteItem::Term(val));
                    stack.push(WriteItem::Term(ty));
                }
                ObjTerm::StrTy => {
                    w.write_u8(20);
                }
                ObjTerm::StrVal(s) => {
                    w.write_u8(21).write_str(s);
                }
                ObjTerm::BytesTy => {
                    w.write_u8(22);
                }
                ObjTerm::BytesVal(b) => {
                    w.write_u8(23).write_u32(b.len() as u32);
                    w.write_raw(b);
                }
                ObjTerm::PrimOp { op, args } => {
                    w.write_u8(24);
                    write_prim_op(w, *op);
                    w.write_u32(args.len() as u32);
                    for a in args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                ObjTerm::RecordTy(fields) => {
                    w.write_u8(25).write_u32(fields.len() as u32);
                    for (k, v) in fields.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                }
                ObjTerm::RecordVal(fields) => {
                    w.write_u8(26).write_u32(fields.len() as u32);
                    for (k, v) in fields.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                }
                ObjTerm::Proj { expr, field } => {
                    w.write_u8(27);
                    stack.push(WriteItem::Str(field));
                    stack.push(WriteItem::Term(expr));
                }
                ObjTerm::ArrayTy { len, elem_ty } => {
                    w.write_u8(28);
                    stack.push(WriteItem::Term(elem_ty));
                    stack.push(WriteItem::Term(len));
                }
                ObjTerm::LazyTy(inner) => {
                    w.write_u8(29);
                    stack.push(WriteItem::Term(inner));
                }
                ObjTerm::LazyVal(inner) => {
                    w.write_u8(30);
                    stack.push(WriteItem::Term(inner));
                }
                ObjTerm::Force(expr) => {
                    w.write_u8(31);
                    stack.push(WriteItem::Term(expr));
                }
                ObjTerm::IsFlat(ty) => {
                    w.write_u8(32);
                    stack.push(WriteItem::Term(ty));
                }
                ObjTerm::FlatProof(ty) => {
                    w.write_u8(33);
                    stack.push(WriteItem::Term(ty));
                }
                ObjTerm::DataTy { data, args } => {
                    w.write_u8(34);
                    write_schema_ref(w, data);
                    w.write_u32(args.len() as u32);
                    for a in args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                ObjTerm::Ctor {
                    data,
                    ctor,
                    type_args,
                    fields,
                } => {
                    w.write_u8(35);
                    write_schema_ref(w, data);
                    write_ctor_ref(w, ctor);
                    w.write_u32(type_args.len() as u32);
                    for f in fields.iter().rev() {
                        stack.push(WriteItem::Term(f));
                    }
                    stack.push(WriteItem::U32(fields.len() as u32));
                    for a in type_args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                }
                ObjTerm::Match {
                    scrutinee,
                    motive_arity,
                    ret_ty,
                    arms,
                } => {
                    if *motive_arity == 0 {
                        w.write_u8(36);
                    } else {
                        w.write_u8(57).write_u32(*motive_arity as u32);
                    }
                    for arm in arms.iter().rev() {
                        stack.push(WriteItem::MatchArm(arm));
                    }
                    stack.push(WriteItem::U32(arms.len() as u32));
                    stack.push(WriteItem::Term(ret_ty));
                    stack.push(WriteItem::Term(scrutinee));
                }
                ObjTerm::Rec {
                    mult,
                    index_params,
                    arg_ty,
                    ret_ty,
                    body,
                } => {
                    if index_params.is_empty() {
                        w.write_u8(37);
                        write_usage(w, *mult);
                        stack.push(WriteItem::Term(body));
                        stack.push(WriteItem::Term(ret_ty));
                        stack.push(WriteItem::Term(arg_ty));
                    } else {
                        w.write_u8(59);
                        write_usage(w, *mult);
                        w.write_u32(index_params.len() as u32);
                        for (im, _) in index_params {
                            write_usage(w, *im);
                        }
                        stack.push(WriteItem::Term(body));
                        stack.push(WriteItem::Term(ret_ty));
                        stack.push(WriteItem::Term(arg_ty));
                        for (_, ity) in index_params.iter().rev() {
                            stack.push(WriteItem::Term(ity));
                        }
                    }
                }
                ObjTerm::BorrowTy(inner) => {
                    w.write_u8(38);
                    stack.push(WriteItem::Term(inner));
                }
                ObjTerm::Borrow { target, obs, cont } => {
                    w.write_u8(39);
                    stack.push(WriteItem::Term(cont));
                    stack.push(WriteItem::Term(obs));
                    stack.push(WriteItem::Term(target));
                }
                ObjTerm::TryAlt { primary, fallback } => {
                    w.write_u8(40);
                    stack.push(WriteItem::Term(fallback));
                    stack.push(WriteItem::Term(primary));
                }
                ObjTerm::Infer => {
                    w.write_u8(42);
                }
                ObjTerm::Auto { callee, args } => {
                    w.write_u8(43).write_u32(args.len() as u32);
                    for a in args.iter().rev() {
                        stack.push(WriteItem::Term(a));
                    }
                    stack.push(WriteItem::Term(callee));
                }
                ObjTerm::NewStruct { schema, fields } => {
                    w.write_u8(44);
                    write_schema_ref(w, schema);
                    w.write_u32(fields.len() as u32);
                    for (k, v) in fields.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                }
                ObjTerm::WithStruct {
                    schema,
                    base,
                    updates,
                } => {
                    w.write_u8(45);
                    write_schema_ref(w, schema);
                    w.write_u32(updates.len() as u32);
                    for (k, v) in updates.iter().rev() {
                        stack.push(WriteItem::Term(v));
                        stack.push(WriteItem::Str(k));
                    }
                    stack.push(WriteItem::Term(base));
                }
                ObjTerm::FocusField {
                    schema,
                    base,
                    field,
                    body,
                } => {
                    w.write_u8(60);
                    write_schema_ref(w, schema);
                    w.write_str(field);
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(base));
                }
                ObjTerm::ZoomStruct {
                    outer,
                    sub,
                    base,
                    body,
                    result_ty,
                } => {
                    w.write_u8(if result_ty.is_some() { 62 } else { 61 });
                    write_schema_ref(w, outer);
                    write_schema_ref(w, sub);
                    if let Some(r) = result_ty {
                        stack.push(WriteItem::Term(r));
                    }
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(base));
                }
                ObjTerm::SplitState {
                    outer,
                    left,
                    right,
                    base,
                    borrow_field,
                    body,
                } => {
                    if let Some(bf) = borrow_field {
                        w.write_u8(64);
                        write_schema_ref(w, outer);
                        write_schema_ref(w, left);
                        write_schema_ref(w, right);
                        w.write_str(bf);
                    } else {
                        w.write_u8(63);
                        write_schema_ref(w, outer);
                        write_schema_ref(w, left);
                        write_schema_ref(w, right);
                    }
                    stack.push(WriteItem::Term(body));
                    stack.push(WriteItem::Term(base));
                }
                ObjTerm::MatchData {
                    data,
                    scrutinee,
                    motive_arity,
                    ret_ty,
                    arms,
                } => {
                    if *motive_arity == 0 {
                        w.write_u8(46);
                    } else {
                        w.write_u8(58).write_u32(*motive_arity as u32);
                    }
                    write_schema_ref(w, data);
                    for arm in arms.iter().rev() {
                        stack.push(WriteItem::NamedArm(arm));
                    }
                    stack.push(WriteItem::U32(arms.len() as u32));
                    stack.push(WriteItem::Term(ret_ty));
                    stack.push(WriteItem::Term(scrutinee));
                }
                ObjTerm::UsingPi {
                    trait_ref,
                    fn_mode,
                    body_ty,
                    guard_id: _,
                } => {
                    if fn_mode.is_substructural() {
                        w.write_u8(56).write_u8(fn_mode.tag());
                    } else {
                        w.write_u8(47);
                    }
                    write_schema_ref(w, trait_ref);
                    stack.push(WriteItem::Term(body_ty));
                }
                ObjTerm::UsingLam {
                    trait_ref,
                    body,
                    guard_id: _,
                } => {
                    w.write_u8(48);
                    write_schema_ref(w, trait_ref);
                    stack.push(WriteItem::Term(body));
                }
                ObjTerm::Bundle {
                    trait_ref,
                    inst_ref,
                    guard_id: _,
                    trait_guard_id: _,
                } => {
                    // `guard_id` / `trait_guard_id` are internal to Phase 1/2 and are never wire-encoded.
                    w.write_u8(49);
                    write_schema_ref(w, trait_ref);
                    write_schema_ref(w, inst_ref);
                }
                ObjTerm::BundleVar {
                    trait_ref,
                    var_idx,
                    guard_id: _,
                } => {
                    w.write_u8(50);
                    write_schema_ref(w, trait_ref);
                    w.write_u32(*var_idx as u32);
                }
            },
        }
    }
}

#[derive(Clone, Copy)]
enum UnaryOp {
    LazyTy,
    LazyVal,
    Force,
    IsFlat,
    FlatProof,
    BorrowTy,
}

#[derive(Clone, Copy)]
enum BinaryOp {
    Pi(ResourceMode),
    Lam,
    App,
    Sigma,
    LetPair,
    Refl,
    ArrayTy,
    TryAlt,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TernaryOp {
    Let,
    Pair,
    If,
    Eq,
    Rec,
    Borrow,
}

enum TermFrame {
    Unary(UnaryOp),
    UsingBinder {
        is_lam: bool,
        fn_mode: ResourceMode,
        trait_ref: SchemaRef,
    },
    Proj,
    Binary {
        op: BinaryOp,
        usage: Usage,
        first: Option<ObjTerm>,
    },
    Ternary {
        op: TernaryOp,
        usage: Usage,
        args: Vec<ObjTerm>,
    },
    PrimOp {
        op: PrimOp,
        total: usize,
        args: Vec<ObjTerm>,
    },
    DataTy {
        data: SchemaRef,
        total: usize,
        args: Vec<ObjTerm>,
    },
    Record {
        is_val: bool,
        total: usize,
        cur_name: String,
        fields: Vec<(String, ObjTerm)>,
    },
    NewStruct {
        schema: SchemaRef,
        total: usize,
        cur_name: String,
        fields: Vec<(String, ObjTerm)>,
    },
    WithStruct {
        schema: SchemaRef,
        base: Option<ObjTerm>,
        total: usize,
        cur_name: Option<String>,
        updates: Vec<(String, ObjTerm)>,
    },
    FocusField {
        schema: SchemaRef,
        field: String,
        base: Option<ObjTerm>,
    },
    ZoomStruct {
        outer: SchemaRef,
        sub: SchemaRef,
        has_result_ty: bool,
        base: Option<ObjTerm>,
        body: Option<ObjTerm>,
    },
    SplitState {
        outer: SchemaRef,
        left: SchemaRef,
        right: SchemaRef,
        borrow_field: Option<String>,
        base: Option<ObjTerm>,
    },
    Auto {
        callee: Option<ObjTerm>,
        total_args: usize,
        args: Vec<ObjTerm>,
    },
    Ctor {
        data: SchemaRef,
        ctor: ObjCtorRef,
        tlen: usize,
        flen: usize,
        type_args: Vec<ObjTerm>,
        fields: Vec<ObjTerm>,
    },
    Match {
        motive_arity: usize,
        scrutinee: Option<ObjTerm>,
        ret_ty: Option<ObjTerm>,
        total_arms: usize,
        cur_arm: Option<(usize, usize)>,
        arms: Vec<ObjMatchArm>,
    },
    MatchData {
        data: SchemaRef,
        motive_arity: usize,
        scrutinee: Option<ObjTerm>,
        ret_ty: Option<ObjTerm>,
        total_arms: usize,
        cur_arm: Option<(String, Vec<Usage>)>,
        arms: Vec<ObjNamedMatchArm>,
    },
    RecIndexed {
        mult: Usage,
        usages: Vec<Usage>,
        terms: Vec<ObjTerm>,
    },
}

/// Maximum constructor fields allowed per wire `MatchArm` / `ObjNamedMatchArm` (`R7-S2-05`).
const MAX_MATCH_ARM_FIELDS: usize = 256;

fn validate_wire_field_name(field: &str) -> Result<(), ObjError> {
    if !crate::path::is_valid_slot_segment(field) {
        return Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "RecordField",
            field.as_bytes().first().copied().unwrap_or(0),
        )));
    }
    Ok(())
}

fn read_named_arm_header(r: &mut WireReader<'_>) -> Result<(String, Vec<Usage>), ObjError> {
    let ctor_name = r.read_str().map_err(ObjError::WireDecode)?;
    if !crate::path::is_valid_slot_segment(&ctor_name) {
        return Err(ObjError::EnvelopeDecode(format!(
            "invalid MatchData arm ctor name: '{ctor_name}'"
        )));
    }
    let blen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    if blen > MAX_MATCH_ARM_FIELDS {
        return Err(ObjError::ResourceLimitExceeded(format!(
            "MatchData arm binder count {blen} exceeds {MAX_MATCH_ARM_FIELDS}"
        )));
    }
    let mut binders = Vec::with_capacity(blen);
    for _ in 0..blen {
        binders.push(read_usage(r)?);
    }
    Ok((ctor_name, binders))
}

/// Iteratively decode an `ObjTerm` from `WireReader` using an explicit heap frame stack
/// (`O(1)` call stack regardless of nesting, hard depth cap `MAX_WIRE_DEPTH` for
/// non-tail nesting and `MAX_LET_CHAIN` for flat `ObjTerm::Let` continuation spines).
pub fn read_term(r: &mut WireReader<'_>) -> Result<ObjTerm, ObjError> {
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
        let mut completed: ObjTerm = match tag {
            0 => ObjTerm::type_u(r.read_u32().map_err(ObjError::WireDecode)?),
            1 => ObjTerm::prop(),
            51 => {
                let u = r.read_u32().map_err(ObjError::WireDecode)?;
                let mtag = r.read_u8().map_err(ObjError::WireDecode)?;
                let mode = ResourceMode::from_tag(mtag).ok_or_else(|| {
                    ObjError::EnvelopeDecode(format!("invalid Sort::Val ResourceMode tag {mtag}"))
                })?;
                if !mode.is_substructural() {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical Sort::Val(UNRESTRICTED) tag {mtag}"
                    )));
                }
                ObjTerm::val_sort(u, mode)
            }
            52 => ObjTerm::comp_sort(r.read_u32().map_err(ObjError::WireDecode)?),
            54 => {
                let u = r.read_u32().map_err(ObjError::WireDecode)?;
                let mtag = r.read_u8().map_err(ObjError::WireDecode)?;
                let mode = ResourceMode::from_tag(mtag).ok_or_else(|| {
                    ObjError::EnvelopeDecode(format!("invalid Sort::Comp ResourceMode tag {mtag}"))
                })?;
                if !mode.is_substructural() {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical Sort::Comp(UNRESTRICTED) tag {mtag}"
                    )));
                }
                ObjTerm::comp_sort_mode(u, mode)
            }
            55 => {
                let mtag = r.read_u8().map_err(ObjError::WireDecode)?;
                let fn_mode = ResourceMode::from_tag(mtag).ok_or_else(|| {
                    ObjError::EnvelopeDecode(format!("invalid Pi fn_mode tag {mtag}"))
                })?;
                if !fn_mode.is_substructural() {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical Pi(UNRESTRICTED) tag {mtag}"
                    )));
                }
                let usage = read_usage(r)?;
                frames.push(TermFrame::Binary {
                    op: BinaryOp::Pi(fn_mode),
                    usage,
                    first: None,
                });
                continue 'decode;
            }
            53 => ObjTerm::borrow_sort(r.read_u32().map_err(ObjError::WireDecode)?),
            2 => ObjTerm::Var(r.read_u32().map_err(ObjError::WireDecode)? as usize),
            3 => ObjTerm::Slot(read_slot_ref(r)?),
            41 => {
                let tag_id = r.read_u32().map_err(ObjError::WireDecode)?;
                ObjTerm::Builtin(builtin_from_wire_tag(tag_id)?)
            }
            42 => ObjTerm::Infer,
            43 => {
                let total_args = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                frames.push(TermFrame::Auto {
                    callee: None,
                    total_args,
                    args: Vec::with_capacity(total_args.min(16)),
                });
                continue 'decode;
            }
            44 => {
                let schema = read_schema_ref(r)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    ObjTerm::NewStruct {
                        schema,
                        fields: Vec::new(),
                    }
                } else {
                    let cur_name = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&cur_name)?;
                    frames.push(TermFrame::NewStruct {
                        schema,
                        total,
                        cur_name,
                        fields: Vec::with_capacity(total.min(64)),
                    });
                    continue 'decode;
                }
            }
            45 => {
                let schema = read_schema_ref(r)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                frames.push(TermFrame::WithStruct {
                    schema,
                    base: None,
                    total,
                    cur_name: None,
                    updates: Vec::with_capacity(total.min(64)),
                });
                continue 'decode;
            }
            60 => {
                let schema = read_schema_ref(r)?;
                let field = r.read_str().map_err(ObjError::WireDecode)?;
                validate_wire_field_name(&field)?;
                frames.push(TermFrame::FocusField {
                    schema,
                    field,
                    base: None,
                });
                continue 'decode;
            }
            61 | 62 => {
                let outer = read_schema_ref(r)?;
                let sub = read_schema_ref(r)?;
                frames.push(TermFrame::ZoomStruct {
                    outer,
                    sub,
                    has_result_ty: tag == 62,
                    base: None,
                    body: None,
                });
                continue 'decode;
            }
            63 | 64 => {
                let outer = read_schema_ref(r)?;
                let left = read_schema_ref(r)?;
                let right = read_schema_ref(r)?;
                let borrow_field = if tag == 64 {
                    let bf = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&bf)?;
                    Some(bf)
                } else {
                    None
                };
                frames.push(TermFrame::SplitState {
                    outer,
                    left,
                    right,
                    borrow_field,
                    base: None,
                });
                continue 'decode;
            }
            46 | 58 => {
                let motive_arity = if tag == 58 {
                    let m = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                    if m == 0 || m > MAX_MATCH_ARM_FIELDS + 1 {
                        return Err(ObjError::EnvelopeDecode(format!(
                            "invalid MatchData motive_arity {m}"
                        )));
                    }
                    m
                } else {
                    0
                };
                let data = read_schema_ref(r)?;
                frames.push(TermFrame::MatchData {
                    data,
                    motive_arity,
                    scrutinee: None,
                    ret_ty: None,
                    total_arms: 0,
                    cur_arm: None,
                    arms: Vec::new(),
                });
                continue 'decode;
            }
            59 => {
                let mult = read_usage(r)?;
                let q = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if q == 0 || q > MAX_MATCH_ARM_FIELDS {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "invalid indexed Rec index_params len {q}"
                    )));
                }
                let mut usages = Vec::with_capacity(q);
                for _ in 0..q {
                    usages.push(read_usage(r)?);
                }
                frames.push(TermFrame::RecIndexed {
                    mult,
                    usages,
                    terms: Vec::with_capacity(q + 3),
                });
                continue 'decode;
            }
            47 => {
                let trait_ref = read_schema_ref(r)?;
                frames.push(TermFrame::UsingBinder {
                    is_lam: false,
                    fn_mode: ResourceMode::UNRESTRICTED,
                    trait_ref,
                });
                continue 'decode;
            }
            56 => {
                let mtag = r.read_u8().map_err(ObjError::WireDecode)?;
                let fn_mode = ResourceMode::from_tag(mtag).ok_or_else(|| {
                    ObjError::EnvelopeDecode(format!("invalid UsingPi fn_mode tag {mtag}"))
                })?;
                if !fn_mode.is_substructural() {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical UsingPi(UNRESTRICTED) tag {mtag}"
                    )));
                }
                let trait_ref = read_schema_ref(r)?;
                frames.push(TermFrame::UsingBinder {
                    is_lam: false,
                    fn_mode,
                    trait_ref,
                });
                continue 'decode;
            }
            48 => {
                let trait_ref = read_schema_ref(r)?;
                frames.push(TermFrame::UsingBinder {
                    is_lam: true,
                    fn_mode: ResourceMode::UNRESTRICTED,
                    trait_ref,
                });
                continue 'decode;
            }
            49 => {
                let trait_ref = read_schema_ref(r)?;
                let inst_ref = read_schema_ref(r)?;
                ObjTerm::Bundle {
                    trait_ref,
                    inst_ref,
                    guard_id: None,
                    trait_guard_id: None,
                }
            }
            50 => {
                let trait_ref = read_schema_ref(r)?;
                let var_idx = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                ObjTerm::BundleVar {
                    trait_ref,
                    var_idx,
                    guard_id: None,
                }
            }
            4 | 5 | 8 => {
                let usage = read_usage(r)?;
                let op = match tag {
                    4 => BinaryOp::Pi(ResourceMode::UNRESTRICTED),
                    5 => BinaryOp::Lam,
                    _ => BinaryOp::Sigma,
                };
                frames.push(TermFrame::Binary {
                    op,
                    usage,
                    first: None,
                });
                continue 'decode;
            }
            6 | 10 | 19 | 28 | 40 => {
                let op = match tag {
                    6 => BinaryOp::App,
                    10 => BinaryOp::LetPair,
                    19 => BinaryOp::Refl,
                    28 => BinaryOp::ArrayTy,
                    _ => BinaryOp::TryAlt,
                };
                frames.push(TermFrame::Binary {
                    op,
                    usage: Usage::Many,
                    first: None,
                });
                continue 'decode;
            }
            7 | 9 | 37 => {
                let usage = read_usage(r)?;
                let op = match tag {
                    7 => TernaryOp::Let,
                    9 => TernaryOp::Pair,
                    _ => TernaryOp::Rec,
                };
                frames.push(TermFrame::Ternary {
                    op,
                    usage,
                    args: Vec::with_capacity(3),
                });
                continue 'decode;
            }
            11 => ObjTerm::UnitTy,
            12 => ObjTerm::UnitVal,
            13 => ObjTerm::BoolTy,
            14 => ObjTerm::BoolVal(r.read_bool().map_err(ObjError::WireDecode)?),
            15 | 18 | 39 => {
                let op = match tag {
                    15 => TernaryOp::If,
                    18 => TernaryOp::Eq,
                    _ => TernaryOp::Borrow,
                };
                frames.push(TermFrame::Ternary {
                    op,
                    usage: Usage::Many,
                    args: Vec::with_capacity(3),
                });
                continue 'decode;
            }
            16 => ObjTerm::IntTy(read_int_kind(r)?),
            17 => {
                let k = read_int_kind(r)?;
                let raw = r.read_u64().map_err(ObjError::WireDecode)?;
                if raw != k.normalize(raw) {
                    return Err(ObjError::EnvelopeDecode(format!(
                        "non-canonical IntVal({k}, {raw:#x}): high bits outside width must be zero"
                    )));
                }
                ObjTerm::IntVal(k, raw)
            }
            20 => ObjTerm::StrTy,
            21 => ObjTerm::StrVal(r.read_str().map_err(ObjError::WireDecode)?),
            22 => ObjTerm::BytesTy,
            23 => {
                let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                ObjTerm::BytesVal(r.read_exact(len).map_err(ObjError::WireDecode)?.to_vec())
            }
            24 => {
                let op = read_prim_op(r)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    ObjTerm::PrimOp {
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
                        ObjTerm::RecordVal(Vec::new())
                    } else {
                        ObjTerm::RecordTy(Vec::new())
                    }
                } else {
                    let cur_name = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&cur_name)?;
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
                let op = match tag {
                    29 => UnaryOp::LazyTy,
                    30 => UnaryOp::LazyVal,
                    31 => UnaryOp::Force,
                    32 => UnaryOp::IsFlat,
                    33 => UnaryOp::FlatProof,
                    _ => UnaryOp::BorrowTy,
                };
                frames.push(TermFrame::Unary(op));
                continue 'decode;
            }
            34 => {
                let data = read_schema_ref(r)?;
                let total = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if total == 0 {
                    ObjTerm::DataTy {
                        data,
                        args: Vec::new(),
                    }
                } else {
                    frames.push(TermFrame::DataTy {
                        data,
                        total,
                        args: Vec::with_capacity(total.min(16)),
                    });
                    continue 'decode;
                }
            }
            35 => {
                let data = read_schema_ref(r)?;
                let ctor = read_ctor_ref(r)?;
                let tlen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if tlen > 0 {
                    frames.push(TermFrame::Ctor {
                        data,
                        ctor,
                        tlen,
                        flen: usize::MAX,
                        type_args: Vec::with_capacity(tlen.min(16)),
                        fields: Vec::new(),
                    });
                    continue 'decode;
                }
                let flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if flen == 0 {
                    ObjTerm::Ctor {
                        data,
                        ctor,
                        type_args: Vec::new(),
                        fields: Vec::new(),
                    }
                } else {
                    frames.push(TermFrame::Ctor {
                        data,
                        ctor,
                        tlen: 0,
                        flen,
                        type_args: Vec::new(),
                        fields: Vec::with_capacity(flen.min(64)),
                    });
                    continue 'decode;
                }
            }
            36 | 57 => {
                let motive_arity = if tag == 57 {
                    let m = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                    if m == 0 || m > MAX_MATCH_ARM_FIELDS + 1 {
                        return Err(ObjError::EnvelopeDecode(format!(
                            "invalid Match motive_arity {m}"
                        )));
                    }
                    m
                } else {
                    0
                };
                frames.push(TermFrame::Match {
                    motive_arity,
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
                    "ObjTerm", other,
                )));
            }
        };

        // Deliver `completed` upward through finished parent frames.
        while let Some(frame) = frames.pop() {
            completed = match frame {
                TermFrame::Unary(UnaryOp::LazyTy) => ObjTerm::LazyTy(Box::new(completed)),
                TermFrame::Unary(UnaryOp::LazyVal) => ObjTerm::LazyVal(Box::new(completed)),
                TermFrame::Unary(UnaryOp::Force) => ObjTerm::Force(Box::new(completed)),
                TermFrame::Unary(UnaryOp::IsFlat) => ObjTerm::IsFlat(Box::new(completed)),
                TermFrame::Unary(UnaryOp::FlatProof) => ObjTerm::FlatProof(Box::new(completed)),
                TermFrame::Unary(UnaryOp::BorrowTy) => ObjTerm::BorrowTy(Box::new(completed)),
                TermFrame::UsingBinder {
                    is_lam,
                    fn_mode,
                    trait_ref,
                } => {
                    if is_lam {
                        ObjTerm::UsingLam {
                            trait_ref,
                            body: Box::new(completed),
                            guard_id: None,
                        }
                    } else {
                        ObjTerm::UsingPi {
                            trait_ref,
                            fn_mode,
                            body_ty: Box::new(completed),
                            guard_id: None,
                        }
                    }
                }
                TermFrame::Proj => {
                    let field = r.read_str().map_err(ObjError::WireDecode)?;
                    validate_wire_field_name(&field)?;
                    ObjTerm::Proj {
                        expr: Box::new(completed),
                        field,
                    }
                }
                TermFrame::Binary {
                    op,
                    usage,
                    first: None,
                } => {
                    frames.push(TermFrame::Binary {
                        op,
                        usage,
                        first: Some(completed),
                    });
                    continue 'decode;
                }
                TermFrame::Binary {
                    op,
                    usage,
                    first: Some(a),
                } => match op {
                    BinaryOp::Pi(fn_mode) => ObjTerm::Pi {
                        mult: usage,
                        fn_mode,
                        param_ty: Box::new(a),
                        body_ty: Box::new(completed),
                    },
                    BinaryOp::Lam => ObjTerm::Lam {
                        mult: usage,
                        param_ty: Box::new(a),
                        body: Box::new(completed),
                    },
                    BinaryOp::App => ObjTerm::App {
                        fun: Box::new(a),
                        arg: Box::new(completed),
                    },
                    BinaryOp::Sigma => ObjTerm::Sigma {
                        fst_mult: usage,
                        fst_ty: Box::new(a),
                        snd_ty: Box::new(completed),
                    },
                    BinaryOp::LetPair => ObjTerm::LetPair {
                        pair: Box::new(a),
                        body: Box::new(completed),
                    },
                    BinaryOp::Refl => ObjTerm::Refl {
                        ty: Box::new(a),
                        val: Box::new(completed),
                    },
                    BinaryOp::ArrayTy => ObjTerm::ArrayTy {
                        len: Box::new(a),
                        elem_ty: Box::new(completed),
                    },
                    BinaryOp::TryAlt => ObjTerm::TryAlt {
                        primary: Box::new(a),
                        fallback: Box::new(completed),
                    },
                },
                TermFrame::Ternary {
                    op,
                    usage,
                    mut args,
                } => {
                    if op == TernaryOp::Let && args.len() == 2 {
                        let_tail_depth -= 1;
                    }
                    args.push(completed);
                    if args.len() < 3 {
                        if op == TernaryOp::Let && args.len() == 2 {
                            let_tail_depth += 1;
                        }
                        frames.push(TermFrame::Ternary { op, usage, args });
                        continue 'decode;
                    }
                    let mut it = args.into_iter();
                    let a = it.next().unwrap();
                    let b = it.next().unwrap();
                    let c = it.next().unwrap();
                    match op {
                        TernaryOp::Let => ObjTerm::Let {
                            mult: usage,
                            ty: Box::new(a),
                            val: Box::new(b),
                            body: Box::new(c),
                        },
                        TernaryOp::Pair => ObjTerm::Pair {
                            fst_mult: usage,
                            fst: Box::new(a),
                            snd: Box::new(b),
                            sigma_ty: Box::new(c),
                        },
                        TernaryOp::If => ObjTerm::If {
                            cond: Box::new(a),
                            then_br: Box::new(b),
                            else_br: Box::new(c),
                        },
                        TernaryOp::Eq => ObjTerm::Eq {
                            ty: Box::new(a),
                            lhs: Box::new(b),
                            rhs: Box::new(c),
                        },
                        TernaryOp::Rec => ObjTerm::Rec {
                            mult: usage,
                            index_params: Vec::new(),
                            arg_ty: Box::new(a),
                            ret_ty: Box::new(b),
                            body: Box::new(c),
                        },
                        TernaryOp::Borrow => ObjTerm::Borrow {
                            target: Box::new(a),
                            obs: Box::new(b),
                            cont: Box::new(c),
                        },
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
                    ObjTerm::PrimOp { op, args }
                }
                TermFrame::DataTy {
                    data,
                    total,
                    mut args,
                } => {
                    args.push(completed);
                    if args.len() < total {
                        frames.push(TermFrame::DataTy { data, total, args });
                        continue 'decode;
                    }
                    ObjTerm::DataTy { data, args }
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
                        validate_wire_field_name(&next_name)?;
                        frames.push(TermFrame::Record {
                            is_val,
                            total,
                            cur_name: next_name,
                            fields,
                        });
                        continue 'decode;
                    }
                    if is_val {
                        ObjTerm::RecordVal(fields)
                    } else {
                        ObjTerm::RecordTy(fields)
                    }
                }
                TermFrame::NewStruct {
                    schema,
                    total,
                    cur_name,
                    mut fields,
                } => {
                    fields.push((cur_name, completed));
                    if fields.len() < total {
                        let next_name = r.read_str().map_err(ObjError::WireDecode)?;
                        validate_wire_field_name(&next_name)?;
                        frames.push(TermFrame::NewStruct {
                            schema,
                            total,
                            cur_name: next_name,
                            fields,
                        });
                        continue 'decode;
                    }
                    ObjTerm::NewStruct { schema, fields }
                }
                TermFrame::WithStruct {
                    schema,
                    base,
                    total,
                    cur_name,
                    mut updates,
                } => match base {
                    None => {
                        if total == 0 {
                            ObjTerm::WithStruct {
                                schema,
                                base: Box::new(completed),
                                updates,
                            }
                        } else {
                            let next_name = r.read_str().map_err(ObjError::WireDecode)?;
                            validate_wire_field_name(&next_name)?;
                            frames.push(TermFrame::WithStruct {
                                schema,
                                base: Some(completed),
                                total,
                                cur_name: Some(next_name),
                                updates,
                            });
                            continue 'decode;
                        }
                    }
                    Some(b) => {
                        updates.push((cur_name.unwrap(), completed));
                        if updates.len() < total {
                            let next_name = r.read_str().map_err(ObjError::WireDecode)?;
                            validate_wire_field_name(&next_name)?;
                            frames.push(TermFrame::WithStruct {
                                schema,
                                base: Some(b),
                                total,
                                cur_name: Some(next_name),
                                updates,
                            });
                            continue 'decode;
                        }
                        ObjTerm::WithStruct {
                            schema,
                            base: Box::new(b),
                            updates,
                        }
                    }
                },
                TermFrame::FocusField {
                    schema,
                    field,
                    base,
                } => match base {
                    None => {
                        frames.push(TermFrame::FocusField {
                            schema,
                            field,
                            base: Some(completed),
                        });
                        continue 'decode;
                    }
                    Some(b) => ObjTerm::FocusField {
                        schema,
                        base: Box::new(b),
                        field,
                        body: Box::new(completed),
                    },
                },
                TermFrame::ZoomStruct {
                    outer,
                    sub,
                    has_result_ty,
                    base,
                    body,
                } => match (base, body) {
                    (None, _) => {
                        frames.push(TermFrame::ZoomStruct {
                            outer,
                            sub,
                            has_result_ty,
                            base: Some(completed),
                            body: None,
                        });
                        continue 'decode;
                    }
                    (Some(b), None) => {
                        if has_result_ty {
                            frames.push(TermFrame::ZoomStruct {
                                outer,
                                sub,
                                has_result_ty,
                                base: Some(b),
                                body: Some(completed),
                            });
                            continue 'decode;
                        }
                        ObjTerm::ZoomStruct {
                            outer,
                            sub,
                            base: Box::new(b),
                            body: Box::new(completed),
                            result_ty: None,
                        }
                    }
                    (Some(b), Some(bd)) => ObjTerm::ZoomStruct {
                        outer,
                        sub,
                        base: Box::new(b),
                        body: Box::new(bd),
                        result_ty: Some(Box::new(completed)),
                    },
                },
                TermFrame::SplitState {
                    outer,
                    left,
                    right,
                    borrow_field,
                    base,
                } => match base {
                    None => {
                        frames.push(TermFrame::SplitState {
                            outer,
                            left,
                            right,
                            borrow_field,
                            base: Some(completed),
                        });
                        continue 'decode;
                    }
                    Some(b) => ObjTerm::SplitState {
                        outer,
                        left,
                        right,
                        base: Box::new(b),
                        borrow_field,
                        body: Box::new(completed),
                    },
                },
                TermFrame::Auto {
                    callee,
                    total_args,
                    mut args,
                } => match callee {
                    None => {
                        if total_args == 0 {
                            ObjTerm::Auto {
                                callee: Box::new(completed),
                                args,
                            }
                        } else {
                            frames.push(TermFrame::Auto {
                                callee: Some(completed),
                                total_args,
                                args,
                            });
                            continue 'decode;
                        }
                    }
                    Some(c) => {
                        args.push(completed);
                        if args.len() < total_args {
                            frames.push(TermFrame::Auto {
                                callee: Some(c),
                                total_args,
                                args,
                            });
                            continue 'decode;
                        }
                        ObjTerm::Auto {
                            callee: Box::new(c),
                            args,
                        }
                    }
                },
                TermFrame::Ctor {
                    data,
                    ctor,
                    tlen,
                    mut flen,
                    mut type_args,
                    mut fields,
                } => {
                    if type_args.len() < tlen {
                        type_args.push(completed);
                        if type_args.len() < tlen {
                            frames.push(TermFrame::Ctor {
                                data,
                                ctor,
                                tlen,
                                flen,
                                type_args,
                                fields,
                            });
                            continue 'decode;
                        }
                        flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                        if flen == 0 {
                            ObjTerm::Ctor {
                                data,
                                ctor,
                                type_args,
                                fields,
                            }
                        } else {
                            fields.reserve(flen.min(64));
                            frames.push(TermFrame::Ctor {
                                data,
                                ctor,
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
                                data,
                                ctor,
                                tlen,
                                flen,
                                type_args,
                                fields,
                            });
                            continue 'decode;
                        }
                        ObjTerm::Ctor {
                            data,
                            ctor,
                            type_args,
                            fields,
                        }
                    }
                }
                TermFrame::Match {
                    motive_arity,
                    scrutinee,
                    ret_ty,
                    total_arms,
                    cur_arm,
                    mut arms,
                } => match (scrutinee, ret_ty) {
                    (None, _) => {
                        frames.push(TermFrame::Match {
                            motive_arity,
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
                            ObjTerm::Match {
                                scrutinee: Box::new(scrut),
                                motive_arity,
                                ret_ty: Box::new(completed),
                                arms,
                            }
                        } else {
                            arms.reserve(total_arms.min(64));
                            let ctor_idx = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            let field_count = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            if field_count > MAX_MATCH_ARM_FIELDS {
                                return Err(ObjError::ResourceLimitExceeded(format!(
                                    "MatchArm.field_count {field_count} exceeds {MAX_MATCH_ARM_FIELDS}"
                                )));
                            }
                            frames.push(TermFrame::Match {
                                motive_arity,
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
                        arms.push(ObjMatchArm {
                            ctor_idx,
                            field_count,
                            body: completed,
                        });
                        if arms.len() < total_arms {
                            let next_ctor = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            let next_fc = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                            if next_fc > MAX_MATCH_ARM_FIELDS {
                                return Err(ObjError::ResourceLimitExceeded(format!(
                                    "MatchArm.field_count {next_fc} exceeds {MAX_MATCH_ARM_FIELDS}"
                                )));
                            }
                            frames.push(TermFrame::Match {
                                motive_arity,
                                scrutinee: Some(scrut),
                                ret_ty: Some(rty),
                                total_arms,
                                cur_arm: Some((next_ctor, next_fc)),
                                arms,
                            });
                            continue 'decode;
                        }
                        ObjTerm::Match {
                            scrutinee: Box::new(scrut),
                            motive_arity,
                            ret_ty: Box::new(rty),
                            arms,
                        }
                    }
                },
                TermFrame::MatchData {
                    data,
                    motive_arity,
                    scrutinee,
                    ret_ty,
                    total_arms,
                    cur_arm,
                    mut arms,
                } => match (scrutinee, ret_ty) {
                    (None, _) => {
                        frames.push(TermFrame::MatchData {
                            data,
                            motive_arity,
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
                            ObjTerm::MatchData {
                                data,
                                scrutinee: Box::new(scrut),
                                motive_arity,
                                ret_ty: Box::new(completed),
                                arms,
                            }
                        } else {
                            arms.reserve(total_arms.min(64));
                            let hdr = read_named_arm_header(r)?;
                            frames.push(TermFrame::MatchData {
                                data,
                                motive_arity,
                                scrutinee: Some(scrut),
                                ret_ty: Some(completed),
                                total_arms,
                                cur_arm: Some(hdr),
                                arms,
                            });
                            continue 'decode;
                        }
                    }
                    (Some(scrut), Some(rty)) => {
                        let (ctor_name, binders) = cur_arm.unwrap();
                        arms.push(ObjNamedMatchArm {
                            ctor_name,
                            binders,
                            body: completed,
                        });
                        if arms.len() < total_arms {
                            let hdr = read_named_arm_header(r)?;
                            frames.push(TermFrame::MatchData {
                                data,
                                motive_arity,
                                scrutinee: Some(scrut),
                                ret_ty: Some(rty),
                                total_arms,
                                cur_arm: Some(hdr),
                                arms,
                            });
                            continue 'decode;
                        }
                        ObjTerm::MatchData {
                            data,
                            scrutinee: Box::new(scrut),
                            motive_arity,
                            ret_ty: Box::new(rty),
                            arms,
                        }
                    }
                },
                TermFrame::RecIndexed {
                    mult,
                    usages,
                    mut terms,
                } => {
                    terms.push(completed);
                    let total = usages.len() + 3;
                    if terms.len() < total {
                        frames.push(TermFrame::RecIndexed {
                            mult,
                            usages,
                            terms,
                        });
                        continue 'decode;
                    }
                    let mut it = terms.into_iter();
                    let index_params = usages
                        .into_iter()
                        .map(|u| (u, it.next().unwrap()))
                        .collect();
                    ObjTerm::Rec {
                        mult,
                        index_params,
                        arg_ty: Box::new(it.next().unwrap()),
                        ret_ty: Box::new(it.next().unwrap()),
                        body: Box::new(it.next().unwrap()),
                    }
                }
            };
        }
        return Ok(completed);
    }
}

fn write_opt_term(w: &mut WireWriter, t: Option<&ObjTerm>) {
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

fn read_opt_term(r: &mut WireReader<'_>) -> Result<Option<ObjTerm>, ObjError> {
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
        ReadDep::RootAnchored {
            is_prior,
            is_impl,
            path,
        } => {
            w.write_u8(4)
                .write_u8(u8::from(*is_prior))
                .write_u8(u8::from(*is_impl));
            write_slot_path(w, path);
        }
    }
}

fn read_read_dep(r: &mut WireReader<'_>) -> Result<ReadDep, ObjError> {
    let tag = r.read_u8().map_err(ObjError::WireDecode)?;
    if tag > 3 {
        return Err(ObjError::WireDecode(HashError::InvalidWireTag(
            "ReadDep", tag,
        )));
    }
    let depth = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    if depth > crate::path::MAX_PATH_SEGMENTS {
        return Err(ObjError::EnvelopeDecode(format!(
            "wire ReadDep depth {depth} exceeds maximum ({})",
            crate::path::MAX_PATH_SEGMENTS
        )));
    }
    let path = read_slot_path(r)?;
    match tag {
        0 => Ok(ReadDep::Interface { depth, path }),
        1 => Ok(ReadDep::Impl { depth, path }),
        2 => Ok(ReadDep::PriorInterface { depth, path }),
        3 => Ok(ReadDep::PriorImpl { depth, path }),
        _ => unreachable!(),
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
            if depth > crate::path::MAX_PATH_SEGMENTS {
                return Err(ObjError::EnvelopeDecode(format!(
                    "wire LateBound ParentEdge depth {depth} exceeds maximum ({})",
                    crate::path::MAX_PATH_SEGMENTS
                )));
            }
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
            indices,
            is_prop,
            is_opaque,
            mode,
            deps,
        } => {
            if indices.is_empty() && !*is_prop {
                w.write_u8(1)
                    .write_u8((*is_opaque as u8) | (mode.tag() << 1))
                    .write_u32(params.len() as u32);
                for (u, ty) in params {
                    write_usage(w, *u);
                    write_term(w, ty);
                }
            } else {
                w.write_u8(5)
                    .write_u8((*is_opaque as u8) | (mode.tag() << 1))
                    .write_u8(u8::from(*is_prop))
                    .write_u32(params.len() as u32);
                for (u, ty) in params {
                    write_usage(w, *u);
                    write_term(w, ty);
                }
                w.write_u32(indices.len() as u32);
                for (u, ty) in indices {
                    write_usage(w, *u);
                    write_term(w, ty);
                }
            }
            write_read_deps(w, deps);
        }
        SlotBody::CtorField {
            fields,
            ret_indices,
            deps,
        } => {
            if ret_indices.is_empty() {
                w.write_u8(2).write_u32(fields.len() as u32);
                for (u, ty) in fields {
                    write_usage(w, *u);
                    write_term(w, ty);
                }
            } else {
                w.write_u8(6).write_u32(fields.len() as u32);
                for (u, ty) in fields {
                    write_usage(w, *u);
                    write_term(w, ty);
                }
                w.write_u32(ret_indices.len() as u32);
                for r in ret_indices {
                    write_term(w, r);
                }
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
    let tag = r.read_u8().map_err(ObjError::WireDecode)?;
    match tag {
        0 => {
            let term = read_term(r)?;
            let deps = read_read_deps(r)?;
            Ok(SlotBody::Term { term, deps })
        }
        1 | 5 => {
            let (is_opaque, mode) = read_schema_flags(r)?;
            let is_prop = if tag == 5 {
                match r.read_u8().map_err(ObjError::WireDecode)? {
                    0 => false,
                    1 => true,
                    b => {
                        return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                            "DataSchema.is_prop",
                            b,
                        )));
                    }
                }
            } else {
                false
            };
            let plen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut params = Vec::with_capacity(plen.min(32));
            for _ in 0..plen {
                params.push((read_usage(r)?, read_term(r)?));
            }
            let indices = if tag == 5 {
                let ilen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                let mut idxs = Vec::with_capacity(ilen.min(32));
                for _ in 0..ilen {
                    idxs.push((read_usage(r)?, read_term(r)?));
                }
                if !is_prop && idxs.is_empty() {
                    return Err(ObjError::EnvelopeDecode(
                        "non-canonical DataSchema tag 5 with empty indices and !is_prop".into(),
                    ));
                }
                idxs
            } else {
                Vec::new()
            };
            let deps = read_read_deps(r)?;
            Ok(SlotBody::DataSchema {
                params,
                indices,
                is_prop,
                is_opaque,
                mode,
                deps,
            })
        }
        2 | 6 => {
            let flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut fields = Vec::with_capacity(flen.min(64));
            for _ in 0..flen {
                fields.push((read_usage(r)?, read_term(r)?));
            }
            let ret_indices = if tag == 6 {
                let rlen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                if rlen == 0 {
                    return Err(ObjError::EnvelopeDecode(
                        "non-canonical CtorField tag 6 with empty ret_indices".into(),
                    ));
                }
                let mut ridxs = Vec::with_capacity(rlen.min(32));
                for _ in 0..rlen {
                    ridxs.push(read_term(r)?);
                }
                ridxs
            } else {
                Vec::new()
            };
            let deps = read_read_deps(r)?;
            Ok(SlotBody::CtorField {
                fields,
                ret_indices,
                deps,
            })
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

fn collect_parent_edge_refs(p: &ParentEdge, refs: &mut RefTable) {
    match p {
        ParentEdge::Static { spec, .. } => {
            refs.intern(spec.as_content_hash().clone());
        }
        ParentEdge::LateBound { .. } => {}
    }
}

fn collect_clause_refs(c: &SlotClause, refs: &mut RefTable) {
    match &c.kind {
        ClauseKind::Extend(sub) => collect_delta_refs_in_order(sub, refs),
        ClauseKind::Abstract { .. }
        | ClauseKind::Introduce { .. }
        | ClauseKind::Override { .. }
        | ClauseKind::Replace { .. }
        | ClauseKind::Default { .. }
        | ClauseKind::Remove
        | ClauseKind::RemoveTree => {}
    }
}

fn collect_delta_refs_in_order(delta: &SpecDelta, refs: &mut RefTable) {
    for p in &delta.add_parents {
        collect_parent_edge_refs(p, refs);
    }
    for rp in &delta.remove_parents {
        refs.intern(rp.as_content_hash().clone());
    }
    if let Some(ps) = &delta.replace_parents {
        for p in ps {
            collect_parent_edge_refs(p, refs);
        }
    }
    for c in &delta.clauses {
        collect_clause_refs(c, refs);
    }
}

fn collect_spec_refs_in_order(spec: &SpecNode, refs: &mut RefTable) {
    for p in &spec.parents {
        collect_parent_edge_refs(p, refs);
    }
    for c in &spec.clauses {
        collect_clause_refs(c, refs);
    }
}

/// Authoritative single-source collector of every `SpecHash` referenced by a `SpecNode`
/// (static parents + nested `Extend` `add_parents`/`remove_parents`/`replace_parents`),
/// guaranteed identical to `pack_spec_envelope`'s canonical `CasEnvelope.refs` (`R18-HB-04`).
pub fn collect_spec_refs(spec: &SpecNode) -> Vec<SpecHash> {
    let mut refs = RefTable::default();
    collect_spec_refs_in_order(spec, &mut refs);
    refs.into_refs()
        .into_iter()
        .map(SpecHash::from_content_hash)
        .collect()
}

/// Authoritative single-source collector of every `SpecHash` referenced by a `SpecDelta`
/// (`add_parents`, `remove_parents`, `replace_parents`, and nested `Extend` clauses),
/// guaranteed identical to `write_spec_delta`'s canonical `CasEnvelope.refs` (`R18-HB-04`).
pub fn collect_delta_refs(delta: &SpecDelta) -> Vec<SpecHash> {
    let mut refs = RefTable::default();
    collect_delta_refs_in_order(delta, &mut refs);
    refs.into_refs()
        .into_iter()
        .map(SpecHash::from_content_hash)
        .collect()
}
