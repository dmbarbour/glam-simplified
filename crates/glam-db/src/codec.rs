//! Canonical binary codec packing `SpecNode`, `Term`, `SpecDelta`, `CommitNode`,
//! and `VerificationCondition` into crypto-agile `CasEnvelope`s with `RefIdx(u32)`
//! indirection into `envelope.refs`.

use std::collections::{BTreeMap, HashMap};

use glam_hash::{
    ArtifactHash, CasEnvelope, ContentHash, Digest, GoalHash, HashAlg, ImplHash, InterfaceHash,
    NodeKind, RefIdx, SpecHash, WireReader, WireWriter,
};
use glam_kernel::{IntKind, MatchArm, PrimOp, Term, Usage};
use glam_obj::{
    ClauseKind, EdgeMap, ParentEdge, PathMap, ReadDep, SlotBody, SlotClause, SlotPath, SpecDelta,
    SpecNode,
};
use glam_verify::{Pred, SymExpr, SymMem, VerificationCondition};

use crate::error::DbError;
use crate::types::{CommitNode, FootprintSummary};

/// Table collecting deduplicated outbound `ContentHash` references as `RefIdx(u32)`.
#[derive(Default)]
struct RefTable {
    refs: Vec<ContentHash>,
    index: HashMap<ContentHash, RefIdx>,
}

impl RefTable {
    fn intern(&mut self, hash: ContentHash) -> RefIdx {
        if let Some(&idx) = self.index.get(&hash) {
            return idx;
        }
        let idx = RefIdx(self.refs.len() as u32);
        self.refs.push(hash.clone());
        self.index.insert(hash, idx);
        idx
    }
}

fn read_ref_idx(r: &mut WireReader<'_>, refs: &[ContentHash]) -> Result<ContentHash, DbError> {
    let idx = r.read_u32()? as usize;
    refs.get(idx).cloned().ok_or_else(|| {
        DbError::InvalidInput(format!("RefIdx({idx}) out of bounds (len={})", refs.len()))
    })
}

fn write_digest(w: &mut WireWriter, d: Digest) {
    w.write_raw(d.as_bytes());
}

fn read_digest(r: &mut WireReader<'_>) -> Result<Digest, DbError> {
    let slice = r.read_exact(32)?;
    let mut arr = [0u8; 32];
    arr.copy_from_slice(slice);
    Ok(Digest::from_bytes(arr))
}

fn write_slot_path(w: &mut WireWriter, p: &SlotPath) {
    w.write_u32(p.0.len() as u32);
    for seg in &p.0 {
        w.write_str(seg);
    }
}

fn read_slot_path(r: &mut WireReader<'_>) -> Result<SlotPath, DbError> {
    let len = r.read_u32()? as usize;
    let mut segs = Vec::with_capacity(len.min(128));
    for _ in 0..len {
        segs.push(r.read_str()?);
    }
    Ok(SlotPath(segs))
}

fn write_str_vec(w: &mut WireWriter, segs: &[String]) {
    w.write_u32(segs.len() as u32);
    for seg in segs {
        w.write_str(seg);
    }
}

fn read_str_vec(r: &mut WireReader<'_>) -> Result<Vec<String>, DbError> {
    let len = r.read_u32()? as usize;
    let mut out = Vec::with_capacity(len.min(128));
    for _ in 0..len {
        out.push(r.read_str()?);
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

fn read_path_map(r: &mut WireReader<'_>) -> Result<PathMap, DbError> {
    let len = r.read_u32()? as usize;
    let mut rules = BTreeMap::new();
    for _ in 0..len {
        let lhs = read_str_vec(r)?;
        let rhs = match r.read_u8()? {
            0 => None,
            1 => Some(read_str_vec(r)?),
            b => return Err(glam_hash::HashError::InvalidWireTag("PathMapRhs", b).into()),
        };
        rules.insert(lhs, rhs);
    }
    PathMap::from_rules(rules).map_err(|msg| DbError::InvalidInput(msg.to_string()))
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

fn read_edge_map(r: &mut WireReader<'_>) -> Result<EdgeMap, DbError> {
    match r.read_u8()? {
        0 => Ok(EdgeMap::unified(read_path_map(r)?)),
        1 => {
            let defs = read_path_map(r)?;
            let refs = read_path_map(r)?;
            Ok(EdgeMap::split(defs, refs))
        }
        b => Err(glam_hash::HashError::InvalidWireTag("EdgeMap", b).into()),
    }
}

fn write_usage(w: &mut WireWriter, u: Usage) {
    w.write_u8(u.tag());
}

fn read_usage(r: &mut WireReader<'_>) -> Result<Usage, DbError> {
    match r.read_u8()? {
        0 => Ok(Usage::Zero),
        1 => Ok(Usage::One),
        2 => Ok(Usage::Many),
        b => Err(glam_hash::HashError::InvalidWireTag("Usage", b).into()),
    }
}

fn write_int_kind(w: &mut WireWriter, k: IntKind) {
    w.write_u8(k.tag());
}

fn read_int_kind(r: &mut WireReader<'_>) -> Result<IntKind, DbError> {
    let b = r.read_u8()?;
    IntKind::from_tag(b).ok_or_else(|| glam_hash::HashError::InvalidWireTag("IntKind", b).into())
}

fn write_prim_op(w: &mut WireWriter, op: PrimOp) {
    match op {
        PrimOp::IntAdd(k) => {
            w.write_u8(0);
            write_int_kind(w, k);
        }
        PrimOp::IntSub(k) => {
            w.write_u8(1);
            write_int_kind(w, k);
        }
        PrimOp::IntMul(k) => {
            w.write_u8(2);
            write_int_kind(w, k);
        }
        PrimOp::IntDiv(k) => {
            w.write_u8(3);
            write_int_kind(w, k);
        }
        PrimOp::IntRem(k) => {
            w.write_u8(4);
            write_int_kind(w, k);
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
    }
}

fn read_prim_op(r: &mut WireReader<'_>) -> Result<PrimOp, DbError> {
    Ok(match r.read_u8()? {
        0 => PrimOp::IntAdd(read_int_kind(r)?),
        1 => PrimOp::IntSub(read_int_kind(r)?),
        2 => PrimOp::IntMul(read_int_kind(r)?),
        3 => PrimOp::IntDiv(read_int_kind(r)?),
        4 => PrimOp::IntRem(read_int_kind(r)?),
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
        b => return Err(glam_hash::HashError::InvalidWireTag("PrimOp", b).into()),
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
    }
}

pub fn read_term(r: &mut WireReader<'_>) -> Result<Term, DbError> {
    let tag = r.read_u8()?;
    Ok(match tag {
        0 => Term::Type(r.read_u32()?),
        1 => Term::Prop,
        2 => Term::Var(r.read_u32()? as usize),
        3 => Term::Global(r.read_str()?),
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
        14 => Term::BoolVal(r.read_bool()?),
        15 => Term::If {
            cond: Box::new(read_term(r)?),
            then_br: Box::new(read_term(r)?),
            else_br: Box::new(read_term(r)?),
        },
        16 => Term::IntTy(read_int_kind(r)?),
        17 => Term::IntVal(read_int_kind(r)?, r.read_u64()?),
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
        21 => Term::StrVal(r.read_str()?),
        22 => Term::BytesTy,
        23 => {
            let len = r.read_u32()? as usize;
            Term::BytesVal(r.read_exact(len)?.to_vec())
        }
        24 => {
            let op = read_prim_op(r)?;
            let len = r.read_u32()? as usize;
            let mut args = Vec::with_capacity(len.min(16));
            for _ in 0..len {
                args.push(read_term(r)?);
            }
            Term::PrimOp { op, args }
        }
        25 => {
            let len = r.read_u32()? as usize;
            let mut fields = Vec::with_capacity(len.min(64));
            for _ in 0..len {
                fields.push((r.read_str()?, read_term(r)?));
            }
            Term::RecordTy(fields)
        }
        26 => {
            let len = r.read_u32()? as usize;
            let mut fields = Vec::with_capacity(len.min(64));
            for _ in 0..len {
                fields.push((r.read_str()?, read_term(r)?));
            }
            Term::RecordVal(fields)
        }
        27 => Term::Proj {
            expr: Box::new(read_term(r)?),
            field: r.read_str()?,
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
            let name = r.read_str()?;
            let len = r.read_u32()? as usize;
            let mut args = Vec::with_capacity(len.min(16));
            for _ in 0..len {
                args.push(read_term(r)?);
            }
            Term::DataTy { name, args }
        }
        35 => {
            let data_name = r.read_str()?;
            let ctor_idx = r.read_u32()? as usize;
            let tlen = r.read_u32()? as usize;
            let mut type_args = Vec::with_capacity(tlen.min(16));
            for _ in 0..tlen {
                type_args.push(read_term(r)?);
            }
            let flen = r.read_u32()? as usize;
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
            let alen = r.read_u32()? as usize;
            let mut arms = Vec::with_capacity(alen.min(64));
            for _ in 0..alen {
                let ctor_idx = r.read_u32()? as usize;
                let field_count = r.read_u32()? as usize;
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
        other => return Err(glam_hash::HashError::InvalidWireTag("Term", other).into()),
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

fn read_opt_term(r: &mut WireReader<'_>) -> Result<Option<Term>, DbError> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_term(r)?)),
        b => Err(glam_hash::HashError::InvalidWireTag("Option<Term>", b).into()),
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

fn read_read_dep(r: &mut WireReader<'_>) -> Result<ReadDep, DbError> {
    let tag = r.read_u8()?;
    let depth = r.read_u32()? as usize;
    let path = read_slot_path(r)?;
    match tag {
        0 => Ok(ReadDep::Interface { depth, path }),
        1 => Ok(ReadDep::Impl { depth, path }),
        2 => Ok(ReadDep::PriorInterface { depth, path }),
        3 => Ok(ReadDep::PriorImpl { depth, path }),
        b => Err(glam_hash::HashError::InvalidWireTag("ReadDep", b).into()),
    }
}

fn write_read_deps(w: &mut WireWriter, deps: &[ReadDep]) {
    w.write_u32(deps.len() as u32);
    for d in deps {
        write_read_dep(w, d);
    }
}

fn read_read_deps(r: &mut WireReader<'_>) -> Result<Vec<ReadDep>, DbError> {
    let len = r.read_u32()? as usize;
    let mut deps = Vec::with_capacity(len.min(256));
    for _ in 0..len {
        deps.push(read_read_dep(r)?);
    }
    Ok(deps)
}

fn write_spec_ref<F>(w: &mut WireWriter, refs: &mut RefTable, spec: SpecHash, lookup: &mut F)
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    if let Some(cas_h) = lookup(spec) {
        let idx = refs.intern(cas_h);
        w.write_u8(1).write_u32(idx.0);
    } else {
        w.write_u8(0);
        write_digest(w, spec.digest());
    }
}

fn read_spec_ref<F>(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    lookup: &mut F,
) -> Result<SpecHash, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    match r.read_u8()? {
        0 => Ok(SpecHash::from_digest(read_digest(r)?)),
        1 => {
            let cas_h = read_ref_idx(r, refs)?;
            lookup(&cas_h)
        }
        b => Err(glam_hash::HashError::InvalidWireTag("SpecRef", b).into()),
    }
}

fn write_parent_edge<F>(w: &mut WireWriter, refs: &mut RefTable, edge: &ParentEdge, lookup: &mut F)
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    match edge {
        ParentEdge::Static { spec, edge_map } => {
            w.write_u8(0);
            write_spec_ref(w, refs, *spec, lookup);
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

fn read_parent_edge<F>(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    lookup: &mut F,
) -> Result<ParentEdge, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    match r.read_u8()? {
        0 => {
            let spec = read_spec_ref(r, refs, lookup)?;
            let edge_map = read_edge_map(r)?;
            Ok(ParentEdge::Static { spec, edge_map })
        }
        1 => {
            let depth = r.read_u32()? as usize;
            let target_slot = read_slot_path(r)?;
            let edge_map = read_edge_map(r)?;
            Ok(ParentEdge::LateBound {
                depth,
                target_slot,
                edge_map,
            })
        }
        b => Err(glam_hash::HashError::InvalidWireTag("ParentEdge", b).into()),
    }
}

fn write_slot_body(w: &mut WireWriter, body: &SlotBody) {
    match body {
        SlotBody::Term { term, deps } => {
            w.write_u8(0);
            write_term(w, term);
            write_read_deps(w, deps);
        }
        SlotBody::DataSchema { params, deps } => {
            w.write_u8(1).write_u32(params.len() as u32);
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
        SlotBody::StructSchema => {
            w.write_u8(3);
        }
        SlotBody::StructField { field_ty, deps } => {
            w.write_u8(4);
            write_term(w, field_ty);
            write_read_deps(w, deps);
        }
    }
}

fn read_slot_body(r: &mut WireReader<'_>) -> Result<SlotBody, DbError> {
    match r.read_u8()? {
        0 => {
            let term = read_term(r)?;
            let deps = read_read_deps(r)?;
            Ok(SlotBody::Term { term, deps })
        }
        1 => {
            let plen = r.read_u32()? as usize;
            let mut params = Vec::with_capacity(plen.min(32));
            for _ in 0..plen {
                params.push((read_usage(r)?, read_term(r)?));
            }
            let deps = read_read_deps(r)?;
            Ok(SlotBody::DataSchema { params, deps })
        }
        2 => {
            let flen = r.read_u32()? as usize;
            let mut fields = Vec::with_capacity(flen.min(64));
            for _ in 0..flen {
                fields.push((read_usage(r)?, read_term(r)?));
            }
            let deps = read_read_deps(r)?;
            Ok(SlotBody::CtorField { fields, deps })
        }
        3 => Ok(SlotBody::StructSchema),
        4 => {
            let field_ty = read_term(r)?;
            let deps = read_read_deps(r)?;
            Ok(SlotBody::StructField { field_ty, deps })
        }
        b => Err(glam_hash::HashError::InvalidWireTag("SlotBody", b).into()),
    }
}

fn write_spec_delta<F>(w: &mut WireWriter, refs: &mut RefTable, delta: &SpecDelta, lookup: &mut F)
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    w.write_u32(delta.add_parents.len() as u32);
    for p in &delta.add_parents {
        write_parent_edge(w, refs, p, lookup);
    }
    w.write_u32(delta.remove_parents.len() as u32);
    for rp in &delta.remove_parents {
        write_spec_ref(w, refs, *rp, lookup);
    }
    match &delta.replace_parents {
        None => {
            w.write_u8(0);
        }
        Some(ps) => {
            w.write_u8(1).write_u32(ps.len() as u32);
            for p in ps {
                write_parent_edge(w, refs, p, lookup);
            }
        }
    }
    w.write_u32(delta.clauses.len() as u32);
    for c in &delta.clauses {
        write_slot_clause(w, refs, c, lookup);
    }
}

fn read_spec_delta<F>(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    lookup: &mut F,
) -> Result<SpecDelta, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    let add_len = r.read_u32()? as usize;
    let mut add_parents = Vec::with_capacity(add_len.min(64));
    for _ in 0..add_len {
        add_parents.push(read_parent_edge(r, refs, lookup)?);
    }
    let rem_len = r.read_u32()? as usize;
    let mut remove_parents = Vec::with_capacity(rem_len.min(64));
    for _ in 0..rem_len {
        remove_parents.push(read_spec_ref(r, refs, lookup)?);
    }
    let replace_parents = match r.read_u8()? {
        0 => None,
        1 => {
            let n = r.read_u32()? as usize;
            let mut ps = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                ps.push(read_parent_edge(r, refs, lookup)?);
            }
            Some(ps)
        }
        b => return Err(glam_hash::HashError::InvalidWireTag("Option<Parents>", b).into()),
    };
    let cl_len = r.read_u32()? as usize;
    let mut clauses = Vec::with_capacity(cl_len.min(256));
    for _ in 0..cl_len {
        clauses.push(read_slot_clause(r, refs, lookup)?);
    }
    Ok(SpecDelta {
        add_parents,
        remove_parents,
        replace_parents,
        clauses,
    })
}

fn write_slot_clause<F>(
    w: &mut WireWriter,
    refs: &mut RefTable,
    clause: &SlotClause,
    lookup: &mut F,
) where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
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
            write_spec_delta(w, refs, delta, lookup);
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

fn read_slot_clause<F>(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    lookup: &mut F,
) -> Result<SlotClause, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    let path = read_slot_path(r)?;
    let kind = match r.read_u8()? {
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
            let uses_prior = r.read_bool()?;
            let contract = read_opt_term(r)?;
            let body = read_slot_body(r)?;
            ClauseKind::Override {
                contract,
                body,
                uses_prior,
            }
        }
        4 => ClauseKind::Extend(read_spec_delta(r, refs, lookup)?),
        5 => ClauseKind::Replace {
            contract: read_term(r)?,
            body: read_slot_body(r)?,
        },
        6 => ClauseKind::Remove,
        7 => ClauseKind::RemoveTree,
        b => return Err(glam_hash::HashError::InvalidWireTag("ClauseKind", b).into()),
    };
    Ok(SlotClause { path, kind })
}

fn write_spec_node_body<F>(w: &mut WireWriter, refs: &mut RefTable, spec: &SpecNode, lookup: &mut F)
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    w.write_u32(spec.parents.len() as u32);
    for p in &spec.parents {
        write_parent_edge(w, refs, p, lookup);
    }
    w.write_u32(spec.clauses.len() as u32);
    for c in &spec.clauses {
        write_slot_clause(w, refs, c, lookup);
    }
}

fn read_spec_node_body<F>(
    r: &mut WireReader<'_>,
    refs: &[ContentHash],
    lookup: &mut F,
) -> Result<SpecNode, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    let plen = r.read_u32()? as usize;
    let mut parents = Vec::with_capacity(plen.min(64));
    for _ in 0..plen {
        parents.push(read_parent_edge(r, refs, lookup)?);
    }
    let clen = r.read_u32()? as usize;
    let mut clauses = Vec::with_capacity(clen.min(512));
    for _ in 0..clen {
        clauses.push(read_slot_clause(r, refs, lookup)?);
    }
    Ok(SpecNode { parents, clauses })
}

/// Pack a `SpecNode` into a crypto-agile `CasEnvelope` (`NodeKind::Spec`) with `RefIdx` refs.
pub fn pack_spec_envelope<F>(spec: &SpecNode, alg: HashAlg, mut spec_to_cas: F) -> CasEnvelope
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    let mut w = WireWriter::new();
    let mut refs = RefTable::default();
    write_spec_node_body(&mut w, &mut refs, spec, &mut spec_to_cas);
    CasEnvelope::new(NodeKind::Spec, alg, refs.refs, w.into_bytes())
}

/// Unpack a `SpecNode` from a `NodeKind::Spec` `CasEnvelope`.
pub fn unpack_spec_envelope<F>(env: &CasEnvelope, mut cas_to_spec: F) -> Result<SpecNode, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    if env.kind != NodeKind::Spec {
        return Err(DbError::UnexpectedNodeKind {
            expected: "spec",
            found: env.kind.name(),
        });
    }
    let mut r = WireReader::new(&env.body);
    let spec = read_spec_node_body(&mut r, &env.refs, &mut cas_to_spec)?;
    if !r.is_eof() {
        return Err(glam_hash::HashError::TrailingBytes(r.remaining()).into());
    }
    Ok(spec)
}

fn write_footprint(w: &mut WireWriter, fp: &FootprintSummary) {
    w.write_u32(fp.interfaces.len() as u32);
    for (p, h) in &fp.interfaces {
        write_slot_path(w, p);
        write_digest(w, h.digest());
    }
    w.write_u32(fp.impls.len() as u32);
    for (p, h) in &fp.impls {
        write_slot_path(w, p);
        write_digest(w, h.digest());
    }
    match fp.artifact_guard {
        None => {
            w.write_u8(0);
        }
        Some(ah) => {
            w.write_u8(1);
            write_digest(w, ah.digest());
        }
    }
}

fn read_footprint(r: &mut WireReader<'_>) -> Result<FootprintSummary, DbError> {
    let ilen = r.read_u32()? as usize;
    let mut interfaces = BTreeMap::new();
    for _ in 0..ilen {
        let p = read_slot_path(r)?;
        let d = InterfaceHash::from_digest(read_digest(r)?);
        interfaces.insert(p, d);
    }
    let mlen = r.read_u32()? as usize;
    let mut impls = BTreeMap::new();
    for _ in 0..mlen {
        let p = read_slot_path(r)?;
        let d = ImplHash::from_digest(read_digest(r)?);
        impls.insert(p, d);
    }
    let artifact_guard = match r.read_u8()? {
        0 => None,
        1 => Some(ArtifactHash::from_digest(read_digest(r)?)),
        b => return Err(glam_hash::HashError::InvalidWireTag("ArtifactGuard", b).into()),
    };
    Ok(FootprintSummary {
        interfaces,
        impls,
        artifact_guard,
    })
}

/// Pack a `CommitNode` into a `NodeKind::Commit` `CasEnvelope` (all parents, `root_spec`,
/// witnesses, and delta parent refs placed in `envelope.refs` via `RefIdx`).
pub fn pack_commit_envelope<F>(commit: &CommitNode, alg: HashAlg, mut spec_to_cas: F) -> CasEnvelope
where
    F: FnMut(SpecHash) -> Option<ContentHash>,
{
    let mut w = WireWriter::new();
    let mut refs = RefTable::default();

    w.write_u32(commit.parents.len() as u32);
    for p in &commit.parents {
        let idx = refs.intern(p.clone());
        w.write_u32(idx.0);
    }
    let root_idx = refs.intern(commit.root_spec.clone());
    w.write_u32(root_idx.0);

    match &commit.delta {
        None => {
            w.write_u8(0);
        }
        Some(delta) => {
            w.write_u8(1);
            write_spec_delta(&mut w, &mut refs, delta, &mut spec_to_cas);
        }
    }

    write_footprint(&mut w, &commit.read_set);
    w.write_u32(commit.write_set.len() as u32);
    for wp in &commit.write_set {
        write_slot_path(&mut w, wp);
    }
    w.write_u32(commit.witnesses.len() as u32);
    for wh in &commit.witnesses {
        let idx = refs.intern(wh.clone());
        w.write_u32(idx.0);
    }
    match &commit.change_id {
        None => {
            w.write_u8(0);
        }
        Some(cid) => {
            w.write_u8(1).write_str(cid);
        }
    }
    w.write_str(&commit.author);
    w.write_str(&commit.message);
    w.write_u64(commit.timestamp_s);

    CasEnvelope::new(NodeKind::Commit, alg, refs.refs, w.into_bytes())
}

/// Unpack a `CommitNode` from a `NodeKind::Commit` `CasEnvelope`.
pub fn unpack_commit_envelope<F>(
    env: &CasEnvelope,
    mut cas_to_spec: F,
) -> Result<CommitNode, DbError>
where
    F: FnMut(&ContentHash) -> Result<SpecHash, DbError>,
{
    if env.kind != NodeKind::Commit {
        return Err(DbError::UnexpectedNodeKind {
            expected: "commit",
            found: env.kind.name(),
        });
    }
    let mut r = WireReader::new(&env.body);
    let plen = r.read_u32()? as usize;
    let mut parents = Vec::with_capacity(plen.min(16));
    for _ in 0..plen {
        parents.push(read_ref_idx(&mut r, &env.refs)?);
    }
    let root_spec = read_ref_idx(&mut r, &env.refs)?;
    let delta = match r.read_u8()? {
        0 => None,
        1 => Some(read_spec_delta(&mut r, &env.refs, &mut cas_to_spec)?),
        b => return Err(glam_hash::HashError::InvalidWireTag("Option<SpecDelta>", b).into()),
    };
    let read_set = read_footprint(&mut r)?;
    let wlen = r.read_u32()? as usize;
    let mut write_set = Vec::with_capacity(wlen.min(256));
    for _ in 0..wlen {
        write_set.push(read_slot_path(&mut r)?);
    }
    let wit_len = r.read_u32()? as usize;
    let mut witnesses = Vec::with_capacity(wit_len.min(256));
    for _ in 0..wit_len {
        witnesses.push(read_ref_idx(&mut r, &env.refs)?);
    }
    let change_id = match r.read_u8()? {
        0 => None,
        1 => Some(r.read_str()?),
        b => return Err(glam_hash::HashError::InvalidWireTag("Option<ChangeId>", b).into()),
    };
    let author = r.read_str()?;
    let message = r.read_str()?;
    let timestamp_s = r.read_u64()?;
    if !r.is_eof() {
        return Err(glam_hash::HashError::TrailingBytes(r.remaining()).into());
    }
    Ok(CommitNode {
        parents,
        root_spec,
        delta,
        read_set,
        write_set,
        witnesses,
        change_id,
        author,
        message,
        timestamp_s,
    })
}

fn write_sym_mem(w: &mut WireWriter, m: &SymMem) {
    match m {
        SymMem::Init(s) => {
            w.write_u8(0).write_str(s);
        }
        SymMem::Store(inner, a, v) => {
            w.write_u8(1);
            write_sym_mem(w, inner);
            write_sym_expr(w, a);
            write_sym_expr(w, v);
        }
    }
}

fn read_sym_mem(r: &mut WireReader<'_>) -> Result<SymMem, DbError> {
    Ok(match r.read_u8()? {
        0 => SymMem::Init(r.read_str()?),
        1 => SymMem::Store(
            Box::new(read_sym_mem(r)?),
            Box::new(read_sym_expr(r)?),
            Box::new(read_sym_expr(r)?),
        ),
        b => return Err(glam_hash::HashError::InvalidWireTag("SymMem", b).into()),
    })
}

/// Encode a `SymExpr` canonically for bundle proof re-verification.
fn write_sym_expr(w: &mut WireWriter, e: &SymExpr) {
    match e {
        SymExpr::Const(v) => {
            w.write_u8(0).write_u64(*v);
        }
        SymExpr::InitReg(r) => {
            w.write_u8(1).write_u8(*r);
        }
        SymExpr::Param(s) => {
            w.write_u8(2).write_str(s);
        }
        SymExpr::PoolAddr(k) => {
            w.write_u8(3).write_u64(*k);
        }
        SymExpr::Add(a, b) => {
            w.write_u8(4);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Sub(a, b) => {
            w.write_u8(5);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Sym(s) => {
            w.write_u8(6).write_str(s);
        }
        SymExpr::And(a, b) => {
            w.write_u8(7);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Or(a, b) => {
            w.write_u8(8);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Xor(a, b) => {
            w.write_u8(9);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Shl(a, b) => {
            w.write_u8(10);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::LShr(a, b) => {
            w.write_u8(11);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::AShr(a, b) => {
            w.write_u8(12);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Mul(a, b) => {
            w.write_u8(13);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        SymExpr::Select(m, a) => {
            w.write_u8(14);
            write_sym_mem(w, m);
            write_sym_expr(w, a);
        }
    }
}

fn read_sym_expr(r: &mut WireReader<'_>) -> Result<SymExpr, DbError> {
    Ok(match r.read_u8()? {
        0 => SymExpr::Const(r.read_u64()?),
        1 => SymExpr::InitReg(r.read_u8()?),
        2 => SymExpr::Param(r.read_str()?),
        3 => SymExpr::PoolAddr(r.read_u64()?),
        4 => SymExpr::Add(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        5 => SymExpr::Sub(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        6 => SymExpr::Sym(r.read_str()?),
        7 => SymExpr::And(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        8 => SymExpr::Or(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        9 => SymExpr::Xor(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        10 => SymExpr::Shl(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        11 => SymExpr::LShr(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        12 => SymExpr::AShr(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        13 => SymExpr::Mul(Box::new(read_sym_expr(r)?), Box::new(read_sym_expr(r)?)),
        14 => SymExpr::Select(Box::new(read_sym_mem(r)?), Box::new(read_sym_expr(r)?)),
        b => return Err(glam_hash::HashError::InvalidWireTag("SymExpr", b).into()),
    })
}

fn write_pred(w: &mut WireWriter, p: &Pred) {
    match p {
        Pred::True => {
            w.write_u8(0);
        }
        Pred::False => {
            w.write_u8(1);
        }
        Pred::Eq(a, b) => {
            w.write_u8(2);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::Ne(a, b) => {
            w.write_u8(3);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::Aligned(e, a) => {
            w.write_u8(4).write_u64(*a);
            write_sym_expr(w, e);
        }
        Pred::And(ps) => {
            w.write_u8(5).write_u32(ps.len() as u32);
            for sub in ps {
                write_pred(w, sub);
            }
        }
        Pred::ULt(a, b) => {
            w.write_u8(6);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::ULe(a, b) => {
            w.write_u8(7);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::SLt(a, b) => {
            w.write_u8(8);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::SLe(a, b) => {
            w.write_u8(9);
            write_sym_expr(w, a);
            write_sym_expr(w, b);
        }
        Pred::Not(sub) => {
            w.write_u8(10);
            write_pred(w, sub);
        }
        Pred::Or(ps) => {
            w.write_u8(11).write_u32(ps.len() as u32);
            for sub in ps {
                write_pred(w, sub);
            }
        }
        Pred::Implies(a, b) => {
            w.write_u8(12);
            write_pred(w, a);
            write_pred(w, b);
        }
    }
}

fn read_pred(r: &mut WireReader<'_>) -> Result<Pred, DbError> {
    Ok(match r.read_u8()? {
        0 => Pred::True,
        1 => Pred::False,
        2 => Pred::Eq(read_sym_expr(r)?, read_sym_expr(r)?),
        3 => Pred::Ne(read_sym_expr(r)?, read_sym_expr(r)?),
        4 => {
            let align = r.read_u64()?;
            Pred::Aligned(read_sym_expr(r)?, align)
        }
        5 => {
            let len = r.read_u32()? as usize;
            let mut ps = Vec::with_capacity(len.min(128));
            for _ in 0..len {
                ps.push(read_pred(r)?);
            }
            Pred::And(ps)
        }
        6 => Pred::ULt(read_sym_expr(r)?, read_sym_expr(r)?),
        7 => Pred::ULe(read_sym_expr(r)?, read_sym_expr(r)?),
        8 => Pred::SLt(read_sym_expr(r)?, read_sym_expr(r)?),
        9 => Pred::SLe(read_sym_expr(r)?, read_sym_expr(r)?),
        10 => Pred::Not(Box::new(read_pred(r)?)),
        11 => {
            let len = r.read_u32()? as usize;
            let mut ps = Vec::with_capacity(len.min(128));
            for _ in 0..len {
                ps.push(read_pred(r)?);
            }
            Pred::Or(ps)
        }
        12 => Pred::Implies(Box::new(read_pred(r)?), Box::new(read_pred(r)?)),
        b => return Err(glam_hash::HashError::InvalidWireTag("Pred", b).into()),
    })
}

/// Self-contained witness payload carried in `NodeKind::Witness` envelopes and `glam-bundle-v1`
/// so importers can re-verify every certificate independently without trusting the exporter!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessPayload {
    pub vc: VerificationCondition,
    pub claimed_goal: GoalHash,
    pub backend: String,
    pub witness_trace: String,
}

pub fn pack_witness_envelope(payload: &WitnessPayload, alg: HashAlg) -> CasEnvelope {
    let mut w = WireWriter::new();
    w.write_str(&payload.vc.name);
    w.write_u32(payload.vc.assumptions.len() as u32);
    for a in &payload.vc.assumptions {
        write_pred(&mut w, a);
    }
    write_pred(&mut w, &payload.vc.goal);
    write_digest(&mut w, payload.claimed_goal.digest());
    w.write_str(&payload.backend);
    w.write_str(&payload.witness_trace);
    CasEnvelope::new(NodeKind::Witness, alg, Vec::new(), w.into_bytes())
}

pub fn unpack_witness_envelope(env: &CasEnvelope) -> Result<WitnessPayload, DbError> {
    if env.kind != NodeKind::Witness {
        return Err(DbError::UnexpectedNodeKind {
            expected: "witness",
            found: env.kind.name(),
        });
    }
    let mut r = WireReader::new(&env.body);
    let name = r.read_str()?;
    let alen = r.read_u32()? as usize;
    let mut assumptions = Vec::with_capacity(alen.min(128));
    for _ in 0..alen {
        assumptions.push(read_pred(&mut r)?);
    }
    let goal = read_pred(&mut r)?;
    let claimed_goal = GoalHash::from_digest(read_digest(&mut r)?);
    let backend = r.read_str()?;
    let witness_trace = r.read_str()?;
    if !r.is_eof() {
        return Err(glam_hash::HashError::TrailingBytes(r.remaining()).into());
    }
    Ok(WitnessPayload {
        vc: VerificationCondition::new(name, assumptions, goal),
        claimed_goal,
        backend,
        witness_trace,
    })
}

/// Format a `Term` concisely for human/AI queries, diffs, and the discovery index.
pub fn format_term_brief(t: &Term) -> String {
    match t {
        Term::Type(u) => format!("Type {u}"),
        Term::Prop => "Prop".into(),
        Term::Var(i) => format!("#{i}"),
        Term::Global(s) => s.clone(),
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => format!(
            "({mult} _) : {} -> {}",
            format_term_brief(param_ty),
            format_term_brief(body_ty)
        ),
        Term::Lam {
            mult,
            param_ty,
            body,
        } => format!(
            "\\({mult} _ : {}) -> {}",
            format_term_brief(param_ty),
            format_term_brief(body)
        ),
        Term::App { fun, arg } => {
            format!("({} {})", format_term_brief(fun), format_term_brief(arg))
        }
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => format!(
            "let ({mult} _ : {}) = {} in {}",
            format_term_brief(ty),
            format_term_brief(val),
            format_term_brief(body)
        ),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => format!(
            "({fst_mult} _ : {}) * {}",
            format_term_brief(fst_ty),
            format_term_brief(snd_ty)
        ),
        Term::Pair { fst, snd, .. } => {
            format!("({}, {})", format_term_brief(fst), format_term_brief(snd))
        }
        Term::LetPair { pair, body } => {
            format!(
                "let (_, _) = {} in {}",
                format_term_brief(pair),
                format_term_brief(body)
            )
        }
        Term::UnitTy => "Unit".into(),
        Term::UnitVal => "()".into(),
        Term::BoolTy => "Bool".into(),
        Term::BoolVal(b) => b.to_string(),
        Term::If {
            cond,
            then_br,
            else_br,
        } => format!(
            "if {} then {} else {}",
            format_term_brief(cond),
            format_term_brief(then_br),
            format_term_brief(else_br)
        ),
        Term::IntTy(k) => k.name().into(),
        Term::IntVal(k, n) => {
            if *k == IntKind::U64 {
                n.to_string()
            } else if k.is_signed() {
                format!("{}:{}", k.as_i64(*n), k.name())
            } else {
                format!("{}:{}", k.normalize(*n), k.name())
            }
        }
        Term::StrTy => "Str".into(),
        Term::StrVal(s) => {
            if s.len() > 64 {
                format!("{:?}...", &s[..64])
            } else {
                format!("{s:?}")
            }
        }
        Term::BytesTy => "Bytes".into(),
        Term::BytesVal(b) => format!("Bytes({} B)", b.len()),
        Term::PrimOp { op, args } => {
            let parts: Vec<String> = args.iter().map(format_term_brief).collect();
            format!("({op:?} {})", parts.join(" "))
        }
        Term::RecordTy(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k}: {}", format_term_brief(v)))
                .collect();
            format!("{{ {} }}", parts.join(", "))
        }
        Term::RecordVal(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k} = {}", format_term_brief(v)))
                .collect();
            format!("{{ {} }}", parts.join(", "))
        }
        Term::Proj { expr, field } => format!("{}.{field}", format_term_brief(expr)),
        Term::ArrayTy { len, elem_ty } => {
            format!(
                "Array {} {}",
                format_term_brief(len),
                format_term_brief(elem_ty)
            )
        }
        Term::LazyTy(inner) => format!("Lazy {}", format_term_brief(inner)),
        Term::LazyVal(inner) => format!("lazy({})", format_term_brief(inner)),
        Term::Force(expr) => format!("force({})", format_term_brief(expr)),
        Term::IsFlat(ty) => format!("IsFlat {}", format_term_brief(ty)),
        Term::FlatProof(ty) => format!("flat({})", format_term_brief(ty)),
        Term::DataTy { name, args } => {
            if args.is_empty() {
                name.clone()
            } else {
                let parts: Vec<String> = args.iter().map(format_term_brief).collect();
                format!("({name} {})", parts.join(" "))
            }
        }
        Term::Ctor {
            data_name,
            ctor_idx,
            fields,
            ..
        } => {
            let parts: Vec<String> = fields.iter().map(format_term_brief).collect();
            format!("{data_name}#{ctor_idx}({})", parts.join(", "))
        }
        Term::Match {
            scrutinee, arms, ..
        } => format!(
            "match {} ({} arms)",
            format_term_brief(scrutinee),
            arms.len()
        ),
        Term::Rec { arg_ty, ret_ty, .. } => format!(
            "rec({} -> {})",
            format_term_brief(arg_ty),
            format_term_brief(ret_ty)
        ),
        Term::Eq { lhs, rhs, .. } => {
            format!("{} == {}", format_term_brief(lhs), format_term_brief(rhs))
        }
        Term::Refl { val, .. } => format!("refl({})", format_term_brief(val)),
    }
}
