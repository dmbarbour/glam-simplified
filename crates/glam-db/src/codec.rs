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
use glam_kernel::{GlobalKey, IntKind, Term};
use glam_obj::envelope::{
    RefTable, read_ref_idx, read_slot_path, read_spec_delta, write_slot_path, write_spec_delta,
};
use glam_verify::{Pred, VerificationCondition};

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
    let mut prev_iface: Option<glam_obj::SlotPath> = None;
    for _ in 0..ilen {
        let p = read_slot_path(r)?;
        if let Some(ref prev) = prev_iface
            && &p <= prev
        {
            return Err(DbError::InvalidBundle(
                "non-canonical footprint: interface keys must be strictly increasing".into(),
            ));
        }
        prev_iface = Some(p.clone());
        let d = InterfaceHash::from_digest(read_digest(r)?);
        interfaces.insert(p, d);
    }
    let mlen = r.read_u32()? as usize;
    let mut impls = BTreeMap::new();
    let mut prev_impl: Option<glam_obj::SlotPath> = None;
    for _ in 0..mlen {
        let p = read_slot_path(r)?;
        if let Some(ref prev) = prev_impl
            && &p <= prev
        {
            return Err(DbError::InvalidBundle(
                "non-canonical footprint: impl keys must be strictly increasing".into(),
            ));
        }
        prev_impl = Some(p.clone());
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
    // `R16-HA-05`: enforce canonical `env.refs` (exact interning order, zero unused/duplicate refs).
    let mut expected_refs = RefTable::default();
    for p in &parents {
        let _ = expected_refs.intern(p.clone());
    }
    let _ = expected_refs.intern(root_spec.clone());
    if let Some(d) = &delta {
        let mut scratch = WireWriter::new();
        write_spec_delta(&mut scratch, &mut expected_refs, d);
    }
    for wh in &witnesses {
        let _ = expected_refs.intern(wh.clone());
    }
    if expected_refs.into_refs() != env.refs {
        return Err(DbError::InvalidBundle(
            "non-canonical commit envelope refs table (unused, duplicate, or out-of-order refs)"
                .into(),
        ));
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
        a.encode_wire(&mut w);
    }
    payload.vc.goal.encode_wire(&mut w);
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
    // `R16-HA-05`: canonical witness envelopes carry no `refs`.
    if !env.refs.is_empty() {
        return Err(DbError::InvalidBundle(format!(
            "non-canonical witness envelope carries {} unexpected refs",
            env.refs.len()
        )));
    }
    let mut r = WireReader::new(&env.body);
    let name = r.read_str()?;
    let alen = r.read_u32()? as usize;
    let mut assumptions = Vec::with_capacity(alen.min(128));
    for _ in 0..alen {
        assumptions.push(Pred::decode_wire(&mut r)?);
    }
    let goal = Pred::decode_wire(&mut r)?;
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
/// Concise human/AI-readable rendering of a `Term` for discovery & HTTP views.
///
/// Enforces strict recursion depth and output-byte limits and iteratively collapses
/// `Term::Let` spines so deep `:let*` chains (`MAX_LET_CHAIN = 8192`) can never overflow
/// worker thread stacks or bloat HTML/discovery rows (`R5-S5-L1`).
pub fn format_term_brief(t: &Term) -> String {
    const MAX_DEPTH: usize = 24;
    const MAX_LEN: usize = 512;
    let mut out = String::new();
    let mut truncated = false;
    fmt_term_brief_inner(t, 0, MAX_DEPTH, MAX_LEN, &mut out, &mut truncated);
    if truncated {
        out.push_str("...");
    }
    out
}

fn push_capped(out: &mut String, s: &str, max_len: usize, truncated: &mut bool) -> bool {
    if *truncated {
        return false;
    }
    if out.len() + s.len() <= max_len {
        out.push_str(s);
        true
    } else {
        let rem = max_len.saturating_sub(out.len());
        if rem > 0 {
            let mut end = rem;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            out.push_str(&s[..end]);
        }
        *truncated = true;
        false
    }
}

fn fmt_term_brief_inner(
    t: &Term,
    depth: usize,
    max_depth: usize,
    max_len: usize,
    out: &mut String,
    truncated: &mut bool,
) {
    if *truncated {
        return;
    }
    if depth >= max_depth {
        push_capped(out, "...", max_len, truncated);
        return;
    }
    let next = depth + 1;
    match t {
        Term::Sort(s) => {
            let label = match s {
                glam_kernel::Sort::Prop => "Prop".to_string(),
                glam_kernel::Sort::Val(u, m) if !m.is_substructural() => format!("Type {u}"),
                glam_kernel::Sort::Val(u, m) => format!("Type {u} {m:?}"),
                glam_kernel::Sort::Comp(u, m) if !m.is_substructural() => format!("Comp {u}"),
                glam_kernel::Sort::Comp(u, m) => format!("Comp {u} {m:?}"),
                glam_kernel::Sort::Borrow(u) => format!("Borrow {u}"),
            };
            let _ = push_capped(out, &label, max_len, truncated);
        }
        Term::Var(i) => {
            let _ = push_capped(out, &format!("#{i}"), max_len, truncated);
        }
        Term::Global(key) => match key {
            GlobalKey::Slot(s) => {
                let _ = push_capped(out, s, max_len, truncated);
            }
            GlobalKey::Prior(s) => {
                let _ = push_capped(out, &format!("_{s}"), max_len, truncated);
            }
            GlobalKey::Builtin(b) => {
                let _ = push_capped(out, &format!(":{b:?}"), max_len, truncated);
            }
            GlobalKey::Layer { idx, slot } => {
                let _ = push_capped(out, &format!("<layer#{idx}:{slot}>"), max_len, truncated);
            }
            GlobalKey::Meta(m) => {
                let _ = push_capped(out, &format!("?{m}"), max_len, truncated);
            }
        },
        Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } => {
            if push_capped(out, &format!("({mult} _) : "), max_len, truncated) {
                fmt_term_brief_inner(param_ty, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " -> ", max_len, truncated) {
                fmt_term_brief_inner(body_ty, next, max_depth, max_len, out, truncated);
            }
        }
        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            if push_capped(out, &format!("\\({mult} _ : "), max_len, truncated) {
                fmt_term_brief_inner(param_ty, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, ") -> ", max_len, truncated) {
                fmt_term_brief_inner(body, next, max_depth, max_len, out, truncated);
            }
        }
        Term::App { fun, arg } => {
            if push_capped(out, "(", max_len, truncated) {
                fmt_term_brief_inner(fun, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " ", max_len, truncated) {
                fmt_term_brief_inner(arg, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::Let { .. } => {
            // Iteratively traverse flat `Term::Let` spines in O(1) stack (`R5-S5-L1`).
            let mut cur = t;
            let mut steps = 0usize;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                if *truncated || steps >= max_depth {
                    let _ = push_capped(out, "...", max_len, truncated);
                    return;
                }
                if push_capped(out, &format!("let ({mult} _ : "), max_len, truncated) {
                    fmt_term_brief_inner(ty, next, max_depth, max_len, out, truncated);
                }
                if push_capped(out, ") = ", max_len, truncated) {
                    fmt_term_brief_inner(val, next, max_depth, max_len, out, truncated);
                }
                if !push_capped(out, " in ", max_len, truncated) {
                    return;
                }
                cur = body;
                steps += 1;
            }
            fmt_term_brief_inner(cur, next, max_depth, max_len, out, truncated);
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            if push_capped(out, &format!("({fst_mult} _ : "), max_len, truncated) {
                fmt_term_brief_inner(fst_ty, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, ") * ", max_len, truncated) {
                fmt_term_brief_inner(snd_ty, next, max_depth, max_len, out, truncated);
            }
        }
        Term::Pair { fst, snd, .. } => {
            if push_capped(out, "(", max_len, truncated) {
                fmt_term_brief_inner(fst, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, ", ", max_len, truncated) {
                fmt_term_brief_inner(snd, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::LetPair { pair, body } => {
            if push_capped(out, "let (_, _) = ", max_len, truncated) {
                fmt_term_brief_inner(pair, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " in ", max_len, truncated) {
                fmt_term_brief_inner(body, next, max_depth, max_len, out, truncated);
            }
        }
        Term::UnitTy => {
            let _ = push_capped(out, "Unit", max_len, truncated);
        }
        Term::UnitVal => {
            let _ = push_capped(out, "()", max_len, truncated);
        }
        Term::BoolTy => {
            let _ = push_capped(out, "Bool", max_len, truncated);
        }
        Term::BoolVal(b) => {
            let _ = push_capped(out, &b.to_string(), max_len, truncated);
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            if push_capped(out, "if ", max_len, truncated) {
                fmt_term_brief_inner(cond, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " then ", max_len, truncated) {
                fmt_term_brief_inner(then_br, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " else ", max_len, truncated) {
                fmt_term_brief_inner(else_br, next, max_depth, max_len, out, truncated);
            }
        }
        Term::IntTy(k) => {
            let _ = push_capped(out, k.name(), max_len, truncated);
        }
        Term::IntVal(k, n) => {
            let s = if *k == IntKind::U64 {
                n.to_string()
            } else if k.is_signed() {
                format!("{}:{}", k.as_i64(*n), k.name())
            } else {
                format!("{}:{}", k.normalize(*n), k.name())
            };
            let _ = push_capped(out, &s, max_len, truncated);
        }
        Term::StrTy => {
            let _ = push_capped(out, "Str", max_len, truncated);
        }
        Term::StrVal(s) => {
            let rendered = if s.chars().nth(64).is_some() {
                let prefix: String = s.chars().take(64).collect();
                format!("{prefix:?}...")
            } else {
                format!("{s:?}")
            };
            let _ = push_capped(out, &rendered, max_len, truncated);
        }
        Term::BytesTy => {
            let _ = push_capped(out, "Bytes", max_len, truncated);
        }
        Term::BytesVal(b) => {
            let _ = push_capped(out, &format!("Bytes({} B)", b.len()), max_len, truncated);
        }
        Term::PrimOp { op, args } => {
            if push_capped(out, &format!("({op:?}"), max_len, truncated) {
                for a in args {
                    if !push_capped(out, " ", max_len, truncated) {
                        return;
                    }
                    fmt_term_brief_inner(a, next, max_depth, max_len, out, truncated);
                }
                let _ = push_capped(out, ")", max_len, truncated);
            }
        }
        Term::ArrayTy { len, elem_ty } => {
            if push_capped(out, "Array ", max_len, truncated) {
                fmt_term_brief_inner(len, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " ", max_len, truncated) {
                fmt_term_brief_inner(elem_ty, next, max_depth, max_len, out, truncated);
            }
        }
        Term::LazyTy(inner) => {
            if push_capped(out, "Lazy ", max_len, truncated) {
                fmt_term_brief_inner(inner, next, max_depth, max_len, out, truncated);
            }
        }
        Term::LazyVal(inner) => {
            if push_capped(out, "lazy(", max_len, truncated) {
                fmt_term_brief_inner(inner, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::Force(expr) => {
            if push_capped(out, "force(", max_len, truncated) {
                fmt_term_brief_inner(expr, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::IsFlat(ty) => {
            if push_capped(out, "IsFlat ", max_len, truncated) {
                fmt_term_brief_inner(ty, next, max_depth, max_len, out, truncated);
            }
        }
        Term::FlatProof(ty) => {
            if push_capped(out, "flat(", max_len, truncated) {
                fmt_term_brief_inner(ty, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::DataTy { name, args } => {
            if args.is_empty() {
                let _ = push_capped(out, name, max_len, truncated);
            } else if push_capped(out, &format!("({name}"), max_len, truncated) {
                for a in args {
                    if !push_capped(out, " ", max_len, truncated) {
                        return;
                    }
                    fmt_term_brief_inner(a, next, max_depth, max_len, out, truncated);
                }
                let _ = push_capped(out, ")", max_len, truncated);
            }
        }
        Term::Ctor {
            data_name,
            ctor_idx,
            fields,
            ..
        } => {
            if push_capped(out, &format!("{data_name}#{ctor_idx}("), max_len, truncated) {
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 && !push_capped(out, ", ", max_len, truncated) {
                        return;
                    }
                    fmt_term_brief_inner(f, next, max_depth, max_len, out, truncated);
                }
                let _ = push_capped(out, ")", max_len, truncated);
            }
        }
        Term::Match {
            scrutinee, arms, ..
        } => {
            if push_capped(out, "match ", max_len, truncated) {
                fmt_term_brief_inner(scrutinee, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, &format!(" ({} arms)", arms.len()), max_len, truncated);
        }
        Term::Rec { arg_ty, ret_ty, .. } => {
            if push_capped(out, "rec(", max_len, truncated) {
                fmt_term_brief_inner(arg_ty, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " -> ", max_len, truncated) {
                fmt_term_brief_inner(ret_ty, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::Eq { lhs, rhs, .. } => {
            fmt_term_brief_inner(lhs, next, max_depth, max_len, out, truncated);
            if push_capped(out, " == ", max_len, truncated) {
                fmt_term_brief_inner(rhs, next, max_depth, max_len, out, truncated);
            }
        }
        Term::Refl { val, .. } => {
            if push_capped(out, "refl(", max_len, truncated) {
                fmt_term_brief_inner(val, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
        Term::BorrowTy(inner) => {
            if push_capped(out, "&", max_len, truncated) {
                fmt_term_brief_inner(inner, next, max_depth, max_len, out, truncated);
            }
        }
        Term::Borrow { target, obs, cont } => {
            if push_capped(out, "borrow ", max_len, truncated) {
                fmt_term_brief_inner(target, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " as & in ", max_len, truncated) {
                fmt_term_brief_inner(obs, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, " ; ", max_len, truncated) {
                fmt_term_brief_inner(cont, next, max_depth, max_len, out, truncated);
            }
        }
        Term::TryAlt { primary, fallback } => {
            if push_capped(out, "try-alt(", max_len, truncated) {
                fmt_term_brief_inner(primary, next, max_depth, max_len, out, truncated);
            }
            if push_capped(out, ", ", max_len, truncated) {
                fmt_term_brief_inner(fallback, next, max_depth, max_len, out, truncated);
            }
            let _ = push_capped(out, ")", max_len, truncated);
        }
    }
}
