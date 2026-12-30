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
use glam_kernel::{ArithOp, IntKind, MatchArm, PrimOp, ResourceMode, Term, Usage};

use crate::ObjError;
use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode};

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

pub fn read_slot_path(r: &mut WireReader<'_>) -> Result<SlotPath, ObjError> {
    let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
    let mut segs = Vec::with_capacity(len.min(128));
    for _ in 0..len {
        segs.push(r.read_str().map_err(ObjError::WireDecode)?);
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
    for _ in 0..len {
        let lhs = read_str_vec(r)?;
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
    PathMap::from_rules(rules).map_err(|s| ObjError::EnvelopeDecode(s.to_string()))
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

pub fn write_term(w: &mut WireWriter, t: &Term) {
    match t {
        Term::Type(u) => {
            w.write_u8(0).write_u32(*u);
        }
        Term::Prop => {
            w.write_u8(1);
        }
        Term::Var(i) => {
            w.write_u8(2).write_u32(*i as u32);
        }
        Term::Global(s) => {
            w.write_u8(3).write_str(s);
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            w.write_u8(4);
            write_usage(w, *mult);
            write_term(w, param_ty);
            write_term(w, body_ty);
        }
        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            w.write_u8(5);
            write_usage(w, *mult);
            write_term(w, param_ty);
            write_term(w, body);
        }
        Term::App { fun, arg } => {
            w.write_u8(6);
            write_term(w, fun);
            write_term(w, arg);
        }
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => {
            w.write_u8(7);
            write_usage(w, *mult);
            write_term(w, ty);
            write_term(w, val);
            write_term(w, body);
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            w.write_u8(8);
            write_usage(w, *fst_mult);
            write_term(w, fst_ty);
            write_term(w, snd_ty);
        }
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => {
            w.write_u8(9);
            write_usage(w, *fst_mult);
            write_term(w, fst);
            write_term(w, snd);
            write_term(w, sigma_ty);
        }
        Term::LetPair { pair, body } => {
            w.write_u8(10);
            write_term(w, pair);
            write_term(w, body);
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
            write_term(w, cond);
            write_term(w, then_br);
            write_term(w, else_br);
        }
        Term::IntTy(k) => {
            w.write_u8(16);
            write_int_kind(w, *k);
        }
        Term::IntVal(k, n) => {
            w.write_u8(17);
            write_int_kind(w, *k);
            w.write_u64(*n);
        }
        Term::Eq { ty, lhs, rhs } => {
            w.write_u8(18);
            write_term(w, ty);
            write_term(w, lhs);
            write_term(w, rhs);
        }
        Term::Refl { ty, val } => {
            w.write_u8(19);
            write_term(w, ty);
            write_term(w, val);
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
            for a in args {
                write_term(w, a);
            }
        }
        Term::RecordTy(fields) => {
            w.write_u8(25).write_u32(fields.len() as u32);
            for (k, v) in fields {
                w.write_str(k);
                write_term(w, v);
            }
        }
        Term::RecordVal(fields) => {
            w.write_u8(26).write_u32(fields.len() as u32);
            for (k, v) in fields {
                w.write_str(k);
                write_term(w, v);
            }
        }
        Term::Proj { expr, field } => {
            w.write_u8(27);
            write_term(w, expr);
            w.write_str(field);
        }
        Term::ArrayTy { len, elem_ty } => {
            w.write_u8(28);
            write_term(w, len);
            write_term(w, elem_ty);
        }
        Term::LazyTy(inner) => {
            w.write_u8(29);
            write_term(w, inner);
        }
        Term::LazyVal(inner) => {
            w.write_u8(30);
            write_term(w, inner);
        }
        Term::Force(expr) => {
            w.write_u8(31);
            write_term(w, expr);
        }
        Term::IsFlat(ty) => {
            w.write_u8(32);
            write_term(w, ty);
        }
        Term::FlatProof(ty) => {
            w.write_u8(33);
            write_term(w, ty);
        }
        Term::DataTy { name, args } => {
            w.write_u8(34).write_str(name).write_u32(args.len() as u32);
            for a in args {
                write_term(w, a);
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
                .write_u32(*ctor_idx as u32)
                .write_u32(type_args.len() as u32);
            for a in type_args {
                write_term(w, a);
            }
            w.write_u32(fields.len() as u32);
            for f in fields {
                write_term(w, f);
            }
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            w.write_u8(36);
            write_term(w, scrutinee);
            write_term(w, ret_ty);
            w.write_u32(arms.len() as u32);
            for arm in arms {
                w.write_u32(arm.ctor_idx as u32)
                    .write_u32(arm.field_count as u32);
                write_term(w, &arm.body);
            }
        }
        Term::Rec {
            mult,
            arg_ty,
            ret_ty,
            body,
        } => {
            w.write_u8(37);
            write_usage(w, *mult);
            write_term(w, arg_ty);
            write_term(w, ret_ty);
            write_term(w, body);
        }
        Term::BorrowTy(inner) => {
            w.write_u8(38);
            write_term(w, inner);
        }
        Term::Borrow { target, obs, cont } => {
            w.write_u8(39);
            write_term(w, target);
            write_term(w, obs);
            write_term(w, cont);
        }
        Term::TryAlt { primary, fallback } => {
            w.write_u8(40);
            write_term(w, primary);
            write_term(w, fallback);
        }
    }
}

pub fn read_term(r: &mut WireReader<'_>) -> Result<Term, ObjError> {
    let tag = r.read_u8().map_err(ObjError::WireDecode)?;
    Ok(match tag {
        0 => Term::Type(r.read_u32().map_err(ObjError::WireDecode)?),
        1 => Term::Prop,
        2 => Term::Var(r.read_u32().map_err(ObjError::WireDecode)? as usize),
        3 => Term::Global(r.read_str().map_err(ObjError::WireDecode)?),
        4 => Term::Pi {
            mult: read_usage(r)?,
            param_ty: Box::new(read_term(r)?),
            body_ty: Box::new(read_term(r)?),
        },
        5 => Term::Lam {
            mult: read_usage(r)?,
            param_ty: Box::new(read_term(r)?),
            body: Box::new(read_term(r)?),
        },
        6 => Term::App {
            fun: Box::new(read_term(r)?),
            arg: Box::new(read_term(r)?),
        },
        7 => Term::Let {
            mult: read_usage(r)?,
            ty: Box::new(read_term(r)?),
            val: Box::new(read_term(r)?),
            body: Box::new(read_term(r)?),
        },
        8 => Term::Sigma {
            fst_mult: read_usage(r)?,
            fst_ty: Box::new(read_term(r)?),
            snd_ty: Box::new(read_term(r)?),
        },
        9 => Term::Pair {
            fst_mult: read_usage(r)?,
            fst: Box::new(read_term(r)?),
            snd: Box::new(read_term(r)?),
            sigma_ty: Box::new(read_term(r)?),
        },
        10 => Term::LetPair {
            pair: Box::new(read_term(r)?),
            body: Box::new(read_term(r)?),
        },
        11 => Term::UnitTy,
        12 => Term::UnitVal,
        13 => Term::BoolTy,
        14 => Term::BoolVal(r.read_bool().map_err(ObjError::WireDecode)?),
        15 => Term::If {
            cond: Box::new(read_term(r)?),
            then_br: Box::new(read_term(r)?),
            else_br: Box::new(read_term(r)?),
        },
        16 => Term::IntTy(read_int_kind(r)?),
        17 => Term::IntVal(
            read_int_kind(r)?,
            r.read_u64().map_err(ObjError::WireDecode)?,
        ),
        18 => Term::Eq {
            ty: Box::new(read_term(r)?),
            lhs: Box::new(read_term(r)?),
            rhs: Box::new(read_term(r)?),
        },
        19 => Term::Refl {
            ty: Box::new(read_term(r)?),
            val: Box::new(read_term(r)?),
        },
        20 => Term::StrTy,
        21 => Term::StrVal(r.read_str().map_err(ObjError::WireDecode)?),
        22 => Term::BytesTy,
        23 => {
            let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            Term::BytesVal(r.read_exact(len).map_err(ObjError::WireDecode)?.to_vec())
        }
        24 => {
            let op = read_prim_op(r)?;
            let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut args = Vec::with_capacity(len.min(16));
            for _ in 0..len {
                args.push(read_term(r)?);
            }
            Term::PrimOp { op, args }
        }
        25 => {
            let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut fields = Vec::with_capacity(len.min(64));
            for _ in 0..len {
                fields.push((r.read_str().map_err(ObjError::WireDecode)?, read_term(r)?));
            }
            Term::RecordTy(fields)
        }
        26 => {
            let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut fields = Vec::with_capacity(len.min(64));
            for _ in 0..len {
                fields.push((r.read_str().map_err(ObjError::WireDecode)?, read_term(r)?));
            }
            Term::RecordVal(fields)
        }
        27 => Term::Proj {
            expr: Box::new(read_term(r)?),
            field: r.read_str().map_err(ObjError::WireDecode)?,
        },
        28 => Term::ArrayTy {
            len: Box::new(read_term(r)?),
            elem_ty: Box::new(read_term(r)?),
        },
        29 => Term::LazyTy(Box::new(read_term(r)?)),
        30 => Term::LazyVal(Box::new(read_term(r)?)),
        31 => Term::Force(Box::new(read_term(r)?)),
        32 => Term::IsFlat(Box::new(read_term(r)?)),
        33 => Term::FlatProof(Box::new(read_term(r)?)),
        34 => {
            let name = r.read_str().map_err(ObjError::WireDecode)?;
            let len = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut args = Vec::with_capacity(len.min(16));
            for _ in 0..len {
                args.push(read_term(r)?);
            }
            Term::DataTy { name, args }
        }
        35 => {
            let data_name = r.read_str().map_err(ObjError::WireDecode)?;
            let ctor_idx = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let tlen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut type_args = Vec::with_capacity(tlen.min(16));
            for _ in 0..tlen {
                type_args.push(read_term(r)?);
            }
            let flen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut fields = Vec::with_capacity(flen.min(64));
            for _ in 0..flen {
                fields.push(read_term(r)?);
            }
            Term::Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            }
        }
        36 => {
            let scrutinee = Box::new(read_term(r)?);
            let ret_ty = Box::new(read_term(r)?);
            let alen = r.read_u32().map_err(ObjError::WireDecode)? as usize;
            let mut arms = Vec::with_capacity(alen.min(64));
            for _ in 0..alen {
                let ctor_idx = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                let field_count = r.read_u32().map_err(ObjError::WireDecode)? as usize;
                let body = read_term(r)?;
                arms.push(MatchArm {
                    ctor_idx,
                    field_count,
                    body,
                });
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            }
        }
        37 => Term::Rec {
            mult: read_usage(r)?,
            arg_ty: Box::new(read_term(r)?),
            ret_ty: Box::new(read_term(r)?),
            body: Box::new(read_term(r)?),
        },
        38 => Term::BorrowTy(Box::new(read_term(r)?)),
        39 => Term::Borrow {
            target: Box::new(read_term(r)?),
            obs: Box::new(read_term(r)?),
            cont: Box::new(read_term(r)?),
        },
        40 => Term::TryAlt {
            primary: Box::new(read_term(r)?),
            fallback: Box::new(read_term(r)?),
        },
        other => {
            return Err(ObjError::WireDecode(HashError::InvalidWireTag(
                "Term", other,
            )));
        }
    })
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
        clauses.push(read_slot_clause(r, refs)?);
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

fn read_slot_clause(r: &mut WireReader<'_>, refs: &[ContentHash]) -> Result<SlotClause, ObjError> {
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
        4 => ClauseKind::Extend(read_spec_delta(r, refs)?),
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
        clauses.push(read_slot_clause(&mut r, &env.refs)?);
    }
    if !r.is_eof() {
        return Err(ObjError::WireDecode(HashError::TrailingBytes(
            r.remaining(),
        )));
    }
    Ok(SpecNode { parents, clauses })
}
