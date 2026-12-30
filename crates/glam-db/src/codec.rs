//! Canonical binary codec packing `CommitNode` and `VerificationCondition` into
//! crypto-agile `CasEnvelope`s with `RefIdx(u32)` indirection into `envelope.refs`.
//!
//! `SpecNode`, `SpecDelta`, and `Term` envelope encoding lives canonically in
//! `glam_obj::envelope` so `SpecHash == CasEnvelope::content_hash()` with zero
//! lookup tables or double hashing.

use std::collections::BTreeMap;

use glam_hash::{
    ArtifactHash, CasEnvelope, Digest, GoalHash, HashAlg, ImplHash, InterfaceHash, NodeKind,
    WireReader, WireWriter,
};
use glam_kernel::{IntKind, Term};
use glam_obj::envelope::{
    RefTable, read_ref_idx, read_slot_path, read_spec_delta, write_slot_path, write_spec_delta,
};
use glam_verify::{Pred, SymExpr, SymMem, VerificationCondition};

pub use glam_obj::envelope::{pack_spec_envelope, read_term, unpack_spec_envelope, write_term};

use crate::error::DbError;
use crate::types::{CommitNode, FootprintSummary};

fn write_digest(w: &mut WireWriter, d: Digest) {
    w.write_raw(d.as_bytes());
}

fn read_digest(r: &mut WireReader<'_>) -> Result<Digest, DbError> {
    let slice = r.read_exact(32)?;
    let mut arr = [0u8; 32];
    arr.copy_from_slice(slice);
    Ok(Digest::from_bytes(arr))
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
pub fn pack_commit_envelope(commit: &CommitNode, alg: HashAlg) -> CasEnvelope {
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
            write_spec_delta(&mut w, &mut refs, delta);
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

    CasEnvelope::new(NodeKind::Commit, alg, refs.into_refs(), w.into_bytes())
}

/// Unpack a `CommitNode` from a `NodeKind::Commit` `CasEnvelope`.
pub fn unpack_commit_envelope(env: &CasEnvelope) -> Result<CommitNode, DbError> {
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
        1 => Some(read_spec_delta(&mut r, &env.refs)?),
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

fn read_sym_mem_depth(r: &mut WireReader<'_>, depth: usize) -> Result<SymMem, DbError> {
    const MAX_SYM_DEPTH: usize = 128;
    if depth >= MAX_SYM_DEPTH {
        return Err(glam_hash::HashError::MaxDepthExceeded(MAX_SYM_DEPTH).into());
    }
    let next = depth + 1;
    Ok(match r.read_u8()? {
        0 => SymMem::Init(r.read_str()?),
        1 => SymMem::Store(
            Box::new(read_sym_mem_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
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

fn read_sym_expr_depth(r: &mut WireReader<'_>, depth: usize) -> Result<SymExpr, DbError> {
    const MAX_SYM_DEPTH: usize = 128;
    if depth >= MAX_SYM_DEPTH {
        return Err(glam_hash::HashError::MaxDepthExceeded(MAX_SYM_DEPTH).into());
    }
    let next = depth + 1;
    Ok(match r.read_u8()? {
        0 => SymExpr::Const(r.read_u64()?),
        1 => SymExpr::InitReg(r.read_u8()?),
        2 => SymExpr::Param(r.read_str()?),
        3 => SymExpr::PoolAddr(r.read_u64()?),
        4 => SymExpr::Add(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        5 => SymExpr::Sub(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        6 => SymExpr::Sym(r.read_str()?),
        7 => SymExpr::And(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        8 => SymExpr::Or(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        9 => SymExpr::Xor(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        10 => SymExpr::Shl(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        11 => SymExpr::LShr(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        12 => SymExpr::AShr(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        13 => SymExpr::Mul(
            Box::new(read_sym_expr_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
        14 => SymExpr::Select(
            Box::new(read_sym_mem_depth(r, next)?),
            Box::new(read_sym_expr_depth(r, next)?),
        ),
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
    read_pred_depth(r, 0)
}

fn read_pred_depth(r: &mut WireReader<'_>, depth: usize) -> Result<Pred, DbError> {
    const MAX_PRED_DEPTH: usize = 128;
    if depth >= MAX_PRED_DEPTH {
        return Err(glam_hash::HashError::MaxDepthExceeded(MAX_PRED_DEPTH).into());
    }
    let next = depth + 1;
    Ok(match r.read_u8()? {
        0 => Pred::True,
        1 => Pred::False,
        2 => Pred::Eq(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        3 => Pred::Ne(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        4 => {
            let align = r.read_u64()?;
            Pred::Aligned(read_sym_expr_depth(r, next)?, align)
        }
        5 => {
            let len = r.read_u32()? as usize;
            let mut ps = Vec::with_capacity(len.min(128));
            for _ in 0..len {
                ps.push(read_pred_depth(r, next)?);
            }
            Pred::And(ps)
        }
        6 => Pred::ULt(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        7 => Pred::ULe(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        8 => Pred::SLt(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        9 => Pred::SLe(read_sym_expr_depth(r, next)?, read_sym_expr_depth(r, next)?),
        10 => Pred::Not(Box::new(read_pred_depth(r, next)?)),
        11 => {
            let len = r.read_u32()? as usize;
            let mut ps = Vec::with_capacity(len.min(128));
            for _ in 0..len {
                ps.push(read_pred_depth(r, next)?);
            }
            Pred::Or(ps)
        }
        12 => Pred::Implies(
            Box::new(read_pred_depth(r, next)?),
            Box::new(read_pred_depth(r, next)?),
        ),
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
            if s.chars().count() > 64 {
                let prefix: String = s.chars().take(64).collect();
                format!("{prefix:?}...")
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
        Term::BorrowTy(inner) => format!("&{}", format_term_brief(inner)),
        Term::Borrow { target, obs, cont } => format!(
            "borrow {} as & in {} ; {}",
            format_term_brief(target),
            format_term_brief(obs),
            format_term_brief(cont)
        ),
        Term::TryAlt { primary, fallback } => format!(
            "try-alt({}, {})",
            format_term_brief(primary),
            format_term_brief(fallback)
        ),
    }
}
