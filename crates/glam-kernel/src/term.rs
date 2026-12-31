//! Core QTT term AST (de Bruijn indexed, alpha-invariant by construction).

use glam_hash::{CanonicalHasher, TermHash};

use crate::prim::{IntKind, PrimOp};
use crate::usage::Usage;

/// Pattern-match arm for inductive `data` elimination (`Match`).
///
/// Binds `field_count` de Bruijn variables in `body` (`Var(0)` = last field,
/// `Var(field_count - 1)` = first field).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchArm {
    pub ctor_idx: usize,
    pub field_count: usize,
    pub body: Term,
}

/// Core QTT term in de Bruijn representation.
///
/// Local variable names are absent from the kernel AST so alpha-equivalent
/// terms hash identically.
#[derive(Debug, PartialEq, Eq)]
pub enum Term {
    Type(u32),
    Prop,
    Var(usize),
    Global(String),
    Pi {
        mult: Usage,
        param_ty: Box<Term>,
        body_ty: Box<Term>,
    },
    Lam {
        mult: Usage,
        param_ty: Box<Term>,
        body: Box<Term>,
    },
    App {
        fun: Box<Term>,
        arg: Box<Term>,
    },
    Let {
        mult: Usage,
        ty: Box<Term>,
        val: Box<Term>,
        body: Box<Term>,
    },
    Sigma {
        fst_mult: Usage,
        fst_ty: Box<Term>,
        snd_ty: Box<Term>,
    },
    Pair {
        fst_mult: Usage,
        fst: Box<Term>,
        snd: Box<Term>,
        sigma_ty: Box<Term>,
    },
    LetPair {
        pair: Box<Term>,
        body: Box<Term>,
    },
    UnitTy,
    UnitVal,
    BoolTy,
    BoolVal(bool),
    If {
        cond: Box<Term>,
        then_br: Box<Term>,
        else_br: Box<Term>,
    },
    IntTy(IntKind),
    IntVal(IntKind, u64),
    StrTy,
    StrVal(String),
    BytesTy,
    BytesVal(Vec<u8>),
    PrimOp {
        op: PrimOp,
        args: Vec<Term>,
    },
    RecordTy(Vec<(String, Term)>),
    RecordVal(Vec<(String, Term)>),
    Proj {
        expr: Box<Term>,
        field: String,
    },
    ArrayTy {
        len: Box<Term>,
        elem_ty: Box<Term>,
    },
    LazyTy(Box<Term>),
    LazyVal(Box<Term>),
    Force(Box<Term>),
    IsFlat(Box<Term>),
    FlatProof(Box<Term>),
    DataTy {
        name: String,
        args: Vec<Term>,
    },
    Ctor {
        data_name: String,
        ctor_idx: usize,
        type_args: Vec<Term>,
        fields: Vec<Term>,
    },
    Match {
        scrutinee: Box<Term>,
        ret_ty: Box<Term>,
        arms: Vec<MatchArm>,
    },
    Rec {
        mult: Usage,
        arg_ty: Box<Term>,
        ret_ty: Box<Term>,
        body: Box<Term>,
    },
    Eq {
        ty: Box<Term>,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    Refl {
        ty: Box<Term>,
        val: Box<Term>,
    },
    BorrowTy(Box<Term>),
    Borrow {
        target: Box<Term>,
        obs: Box<Term>,
        cont: Box<Term>,
    },
    TryAlt {
        primary: Box<Term>,
        fallback: Box<Term>,
    },
}

impl Clone for Term {
    fn clone(&self) -> Self {
        match self {
            Term::Type(u) => Term::Type(*u),
            Term::Prop => Term::Prop,
            Term::Var(i) => Term::Var(*i),
            Term::Global(s) => Term::Global(s.clone()),
            Term::UnitTy => Term::UnitTy,
            Term::UnitVal => Term::UnitVal,
            Term::BoolTy => Term::BoolTy,
            Term::BoolVal(b) => Term::BoolVal(*b),
            Term::IntTy(k) => Term::IntTy(*k),
            Term::IntVal(k, n) => Term::IntVal(*k, *n),
            Term::StrTy => Term::StrTy,
            Term::StrVal(s) => Term::StrVal(s.clone()),
            Term::BytesTy => Term::BytesTy,
            Term::BytesVal(b) => Term::BytesVal(b.clone()),
            Term::Let { .. } => {
                let mut frames: Vec<(Usage, Term, Term)> = Vec::new();
                let mut cur = self;
                while let Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } = cur
                {
                    frames.push((*mult, (**ty).clone(), (**val).clone()));
                    cur = body;
                }
                let mut acc = cur.clone();
                while let Some((mult, ty, val)) = frames.pop() {
                    acc = Term::let_in(mult, ty, val, acc);
                }
                acc
            }
            _ => self.map_children(&mut |_, c| c.clone()),
        }
    }
}

impl Term {
    pub const fn u64_ty() -> Term {
        Term::IntTy(IntKind::U64)
    }
    pub const fn u64_val(n: u64) -> Term {
        Term::IntVal(IntKind::U64, n)
    }
    pub const fn u32_ty() -> Term {
        Term::IntTy(IntKind::U32)
    }
    pub const fn u32_val(n: u32) -> Term {
        Term::IntVal(IntKind::U32, n as u64)
    }
    pub const fn u8_ty() -> Term {
        Term::IntTy(IntKind::U8)
    }
    pub const fn u8_val(n: u8) -> Term {
        Term::IntVal(IntKind::U8, n as u64)
    }
    pub fn pi(mult: Usage, p: Term, b: Term) -> Term {
        Term::Pi {
            mult,
            param_ty: p.into(),
            body_ty: b.into(),
        }
    }
    pub fn arrow(mult: Usage, p: Term, r: Term) -> Term {
        Term::pi(mult, p, r.shift(1, 0))
    }
    pub fn lam(mult: Usage, p: Term, b: Term) -> Term {
        Term::Lam {
            mult,
            param_ty: p.into(),
            body: b.into(),
        }
    }
    pub fn app(f: Term, a: Term) -> Term {
        Term::App {
            fun: f.into(),
            arg: a.into(),
        }
    }
    pub fn let_in(mult: Usage, ty: Term, val: Term, body: Term) -> Term {
        Term::Let {
            mult,
            ty: ty.into(),
            val: val.into(),
            body: body.into(),
        }
    }
    pub fn sigma(fst_mult: Usage, f: Term, s: Term) -> Term {
        Term::Sigma {
            fst_mult,
            fst_ty: f.into(),
            snd_ty: s.into(),
        }
    }
    pub fn pair(fst_mult: Usage, f: Term, s: Term, t: Term) -> Term {
        Term::Pair {
            fst_mult,
            fst: f.into(),
            snd: s.into(),
            sigma_ty: t.into(),
        }
    }
    pub fn let_pair(p: Term, b: Term) -> Term {
        Term::LetPair {
            pair: p.into(),
            body: b.into(),
        }
    }
    pub fn prim(op: PrimOp, args: Vec<Term>) -> Term {
        Term::PrimOp { op, args }
    }
    pub fn proj(e: Term, f: impl Into<String>) -> Term {
        Term::Proj {
            expr: e.into(),
            field: f.into(),
        }
    }
    pub fn array_ty(l: Term, e: Term) -> Term {
        Term::ArrayTy {
            len: l.into(),
            elem_ty: e.into(),
        }
    }
    pub fn lazy_ty(t: Term) -> Term {
        Term::LazyTy(t.into())
    }
    pub fn lazy_val(t: Term) -> Term {
        Term::LazyVal(t.into())
    }
    pub fn force(t: Term) -> Term {
        Term::Force(t.into())
    }
    pub fn is_flat(t: Term) -> Term {
        Term::IsFlat(t.into())
    }
    pub fn flat_proof(t: Term) -> Term {
        Term::FlatProof(t.into())
    }
    pub fn eq(t: Term, l: Term, r: Term) -> Term {
        Term::Eq {
            ty: t.into(),
            lhs: l.into(),
            rhs: r.into(),
        }
    }
    pub fn refl(t: Term, v: Term) -> Term {
        Term::Refl {
            ty: t.into(),
            val: v.into(),
        }
    }
    pub fn borrow_ty(t: Term) -> Term {
        Term::BorrowTy(t.into())
    }
    pub fn borrow(t: Term, o: Term, c: Term) -> Term {
        Term::Borrow {
            target: t.into(),
            obs: o.into(),
            cont: c.into(),
        }
    }
    pub fn try_alt(p: Term, f: Term) -> Term {
        Term::TryAlt {
            primary: p.into(),
            fallback: f.into(),
        }
    }

    /// Single authoritative binder-aware recursive transform over immediate children.
    ///
    /// Calls `f(binder_delta, child)` on every immediate subterm, guaranteeing exact
    /// de Bruijn depth tracking across all AST variants in one place.
    pub fn map_children<'a>(&'a self, f: &mut impl FnMut(usize, &'a Term) -> Term) -> Term {
        fn mv<'a>(f: &mut impl FnMut(usize, &'a Term) -> Term, ts: &'a [Term]) -> Vec<Term> {
            ts.iter().map(|a| f(0, a)).collect()
        }
        fn mf<'a>(
            f: &mut impl FnMut(usize, &'a Term) -> Term,
            fs: &'a [(String, Term)],
        ) -> Vec<(String, Term)> {
            fs.iter().map(|(k, v)| (k.clone(), f(0, v))).collect()
        }
        match self {
            Term::Pi {
                mult,
                param_ty: p,
                body_ty: b,
            } => Term::pi(*mult, f(0, p), f(1, b)),
            Term::Lam {
                mult,
                param_ty: p,
                body: b,
            } => Term::lam(*mult, f(0, p), f(1, b)),
            Term::App { fun, arg } => Term::app(f(0, fun), f(0, arg)),
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => Term::let_in(*mult, f(0, ty), f(0, val), f(1, body)),
            Term::Sigma {
                fst_mult: m,
                fst_ty: a,
                snd_ty: b,
            } => Term::sigma(*m, f(0, a), f(1, b)),
            Term::Pair {
                fst_mult: m,
                fst,
                snd,
                sigma_ty: t,
            } => Term::pair(*m, f(0, fst), f(0, snd), f(0, t)),
            Term::LetPair { pair, body } => Term::let_pair(f(0, pair), f(2, body)),
            Term::If {
                cond,
                then_br,
                else_br,
            } => Term::If {
                cond: f(0, cond).into(),
                then_br: f(0, then_br).into(),
                else_br: f(0, else_br).into(),
            },
            Term::PrimOp { op, args } => Term::prim(*op, mv(f, args)),
            Term::RecordTy(fs) => Term::RecordTy(mf(f, fs)),
            Term::RecordVal(fs) => Term::RecordVal(mf(f, fs)),
            Term::Proj { expr, field } => Term::proj(f(0, expr), field.clone()),
            Term::ArrayTy { len, elem_ty } => Term::array_ty(f(0, len), f(0, elem_ty)),
            Term::LazyTy(t) => Term::lazy_ty(f(0, t)),
            Term::LazyVal(t) => Term::lazy_val(f(0, t)),
            Term::Force(t) => Term::force(f(0, t)),
            Term::IsFlat(t) => Term::is_flat(f(0, t)),
            Term::FlatProof(t) => Term::flat_proof(f(0, t)),
            Term::DataTy { name, args } => Term::DataTy {
                name: name.clone(),
                args: mv(f, args),
            },
            Term::Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => Term::Ctor {
                data_name: data_name.clone(),
                ctor_idx: *ctor_idx,
                type_args: mv(f, type_args),
                fields: mv(f, fields),
            },
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => Term::Match {
                scrutinee: f(0, scrutinee).into(),
                ret_ty: f(0, ret_ty).into(),
                arms: arms
                    .iter()
                    .map(|a| MatchArm {
                        ctor_idx: a.ctor_idx,
                        field_count: a.field_count,
                        body: f(a.field_count, &a.body),
                    })
                    .collect(),
            },
            Term::Rec {
                mult,
                arg_ty,
                ret_ty,
                body,
            } => Term::Rec {
                mult: *mult,
                arg_ty: f(0, arg_ty).into(),
                ret_ty: f(1, ret_ty).into(),
                body: f(2, body).into(),
            },
            Term::Eq { ty, lhs, rhs } => Term::eq(f(0, ty), f(0, lhs), f(0, rhs)),
            Term::Refl { ty, val } => Term::refl(f(0, ty), f(0, val)),
            Term::BorrowTy(t) => Term::borrow_ty(f(0, t)),
            Term::Borrow { target, obs, cont } => Term::borrow(f(0, target), f(1, obs), f(2, cont)),
            Term::TryAlt { primary, fallback } => Term::try_alt(f(0, primary), f(0, fallback)),
            leaf => leaf.clone(),
        }
    }

    pub fn try_visit_children<'a, E>(
        &'a self,
        f: &mut impl FnMut(usize, &'a Term) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Term::Pi {
                param_ty: a,
                body_ty: b,
                ..
            }
            | Term::Lam {
                param_ty: a,
                body: b,
                ..
            }
            | Term::Sigma {
                fst_ty: a,
                snd_ty: b,
                ..
            } => {
                f(0, a)?;
                f(1, b)
            }
            Term::App { fun: a, arg: b }
            | Term::ArrayTy { len: a, elem_ty: b }
            | Term::Refl { ty: a, val: b }
            | Term::TryAlt {
                primary: a,
                fallback: b,
            } => {
                f(0, a)?;
                f(0, b)
            }
            Term::Let {
                ty: a,
                val: b,
                body: c,
                ..
            } => {
                f(0, a)?;
                f(0, b)?;
                f(1, c)
            }
            Term::Pair {
                fst: a,
                snd: b,
                sigma_ty: c,
                ..
            }
            | Term::If {
                cond: a,
                then_br: b,
                else_br: c,
            }
            | Term::Eq {
                ty: a,
                lhs: b,
                rhs: c,
            } => {
                f(0, a)?;
                f(0, b)?;
                f(0, c)
            }
            Term::LetPair { pair: a, body: b } => {
                f(0, a)?;
                f(2, b)
            }
            Term::Proj { expr: a, .. }
            | Term::LazyTy(a)
            | Term::LazyVal(a)
            | Term::Force(a)
            | Term::IsFlat(a)
            | Term::FlatProof(a)
            | Term::BorrowTy(a) => f(0, a),
            Term::PrimOp { args, .. } | Term::DataTy { args, .. } => {
                args.iter().try_for_each(|a| f(0, a))
            }
            Term::RecordTy(fs) | Term::RecordVal(fs) => fs.iter().try_for_each(|(_, v)| f(0, v)),
            Term::Ctor {
                type_args, fields, ..
            } => type_args.iter().chain(fields).try_for_each(|a| f(0, a)),
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                f(0, scrutinee)?;
                f(0, ret_ty)?;
                arms.iter().try_for_each(|a| f(a.field_count, &a.body))
            }
            Term::Rec {
                arg_ty,
                ret_ty,
                body,
                ..
            } => {
                f(0, arg_ty)?;
                f(1, ret_ty)?;
                f(2, body)
            }
            Term::Borrow { target, obs, cont } => {
                f(0, target)?;
                f(1, obs)?;
                f(2, cont)
            }
            _ => Ok(()),
        }
    }

    /// Shift free de Bruijn indices `>= cutoff` by `delta`.
    /// Iteratively handles flat `Term::Let` spines in O(1) stack (`R6-S1-05`).
    pub fn shift(&self, delta: isize, cutoff: usize) -> Term {
        if let Term::Let { .. } = self {
            let mut frames: Vec<(Usage, Term, Term)> = Vec::new();
            let mut cur = self;
            let mut cut = cutoff;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                frames.push((*mult, ty.shift(delta, cut), val.shift(delta, cut)));
                cut = cut.saturating_add(1);
                cur = body;
            }
            let mut acc = cur.shift(delta, cut);
            while let Some((mult, ty, val)) = frames.pop() {
                acc = Term::let_in(mult, ty, val, acc);
            }
            return acc;
        }
        if let Term::Var(i) = self {
            return Term::Var(if *i >= cutoff {
                if delta >= 0 {
                    i.saturating_add(delta as usize)
                } else {
                    i.saturating_sub(delta.unsigned_abs())
                }
            } else {
                *i
            });
        }
        self.map_children(&mut |d, c| c.shift(delta, cutoff.saturating_add(d)))
    }

    /// Capture-avoiding substitution of `replacement` for de Bruijn index `target`.
    /// Tracks binder depth as an integer so `replacement` is shifted only at actual hits
    /// (`O(|self| + hits * |replacement|)` instead of `O(binders * |replacement|)`), and
    /// iterates flat `Term::Let` spines in O(1) stack (`R6-S1-05`).
    pub fn subst(&self, target: usize, replacement: &Term) -> Term {
        fn go(term: &Term, target: usize, depth: usize, replacement: &Term) -> Term {
            if let Term::Let { .. } = term {
                let mut frames: Vec<(Usage, Term, Term)> = Vec::new();
                let mut cur = term;
                let mut d = depth;
                while let Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } = cur
                {
                    frames.push((
                        *mult,
                        go(ty, target, d, replacement),
                        go(val, target, d, replacement),
                    ));
                    d = d.saturating_add(1);
                    cur = body;
                }
                let mut acc = go(cur, target, d, replacement);
                while let Some((mult, ty, val)) = frames.pop() {
                    acc = Term::let_in(mult, ty, val, acc);
                }
                return acc;
            }
            if let Term::Var(i) = term {
                return if *i == target.saturating_add(depth) {
                    if depth == 0 {
                        replacement.clone()
                    } else {
                        replacement.shift(isize::try_from(depth).unwrap_or(isize::MAX), 0)
                    }
                } else {
                    Term::Var(*i)
                };
            }
            term.map_children(&mut |d, c| go(c, target, depth.saturating_add(d), replacement))
        }
        go(self, target, 0, replacement)
    }

    /// Standard beta-substitution: replace `Var(0)` with `arg` and shift free vars down by 1.
    pub fn subst_top(&self, arg: &Term) -> Term {
        self.subst(0, &arg.shift(1, 0)).shift(-1, 0)
    }

    /// Encode canonically into `CanonicalHasher` (alpha-invariant).
    pub fn encode(&self, h: &mut CanonicalHasher) {
        fn enc(h: &mut CanonicalHasher, tag: u8, ts: &[&Term]) {
            h.write_u8(tag);
            for t in ts {
                t.encode(h);
            }
        }
        fn enc_u(h: &mut CanonicalHasher, tag: u8, m: Usage, ts: &[&Term]) {
            h.write_u8(tag).write_u8(m.tag());
            for t in ts {
                t.encode(h);
            }
        }
        fn enc_slice(h: &mut CanonicalHasher, ts: &[Term]) {
            h.write_usize(ts.len());
            for t in ts {
                t.encode(h);
            }
        }
        fn enc_fields(h: &mut CanonicalHasher, tag: u8, fs: &[(String, Term)]) {
            h.write_u8(tag).write_usize(fs.len());
            for (k, v) in fs {
                h.write_str(k);
                v.encode(h);
            }
        }
        let mut cur = self;
        while let Term::Let {
            mult: m,
            ty,
            val: v,
            body: b,
        } = cur
        {
            h.write_u8(7).write_u8(m.tag());
            ty.encode(h);
            v.encode(h);
            cur = b;
        }
        match cur {
            Term::Type(u) => _ = h.write_u8(0).write_u32(*u),
            Term::Prop => _ = h.write_u8(1),
            Term::Var(i) => _ = h.write_u8(2).write_usize(*i),
            Term::Global(s) => _ = h.write_u8(3).write_str(s),
            Term::Pi {
                mult: m,
                param_ty: p,
                body_ty: b,
            } => enc_u(h, 4, *m, &[p, b]),
            Term::Lam {
                mult: m,
                param_ty: p,
                body: b,
            } => enc_u(h, 5, *m, &[p, b]),
            Term::App { fun: f, arg: a } => enc(h, 6, &[f, a]),
            Term::Let { .. } => unreachable!("handled iteratively above"),
            Term::Sigma {
                fst_mult: m,
                fst_ty: a,
                snd_ty: b,
            } => enc_u(h, 8, *m, &[a, b]),
            Term::Pair {
                fst_mult: m,
                fst: a,
                snd: b,
                sigma_ty: t,
            } => enc_u(h, 9, *m, &[a, b, t]),
            Term::LetPair { pair: p, body: b } => enc(h, 10, &[p, b]),
            Term::UnitTy => _ = h.write_u8(11),
            Term::UnitVal => _ = h.write_u8(12),
            Term::BoolTy => _ = h.write_u8(13),
            Term::BoolVal(b) => _ = h.write_u8(14).write_bool(*b),
            Term::If {
                cond: c,
                then_br: t,
                else_br: e,
            } => enc(h, 15, &[c, t, e]),
            Term::IntTy(k) => _ = h.write_u8(16).write_u8(k.tag()),
            Term::IntVal(k, n) => _ = h.write_u8(17).write_u8(k.tag()).write_u64(k.normalize(*n)),
            Term::Eq { ty, lhs: l, rhs: r } => enc(h, 18, &[ty, l, r]),
            Term::Refl { ty, val: v } => enc(h, 19, &[ty, v]),
            Term::StrTy => _ = h.write_u8(20),
            Term::StrVal(s) => _ = h.write_u8(21).write_str(s),
            Term::BytesTy => _ = h.write_u8(22),
            Term::BytesVal(b) => _ = h.write_u8(23).write_bytes(b),
            Term::PrimOp { op, args } => {
                h.write_u8(24);
                op.encode(h);
                enc_slice(h, args);
            }
            Term::RecordTy(fs) => enc_fields(h, 25, fs),
            Term::RecordVal(fs) => enc_fields(h, 26, fs),
            Term::Proj { expr: e, field: f } => {
                enc(h, 27, &[e]);
                h.write_str(f);
            }
            Term::ArrayTy { len: l, elem_ty: e } => enc(h, 28, &[l, e]),
            Term::LazyTy(t) => enc(h, 29, &[t]),
            Term::LazyVal(t) => enc(h, 30, &[t]),
            Term::Force(t) => enc(h, 31, &[t]),
            Term::IsFlat(t) => enc(h, 32, &[t]),
            Term::FlatProof(t) => enc(h, 33, &[t]),
            Term::DataTy { name, args } => {
                h.write_u8(34).write_str(name);
                enc_slice(h, args);
            }
            Term::Ctor {
                data_name: n,
                ctor_idx: c,
                type_args: ta,
                fields: fs,
            } => {
                h.write_u8(35).write_str(n).write_usize(*c);
                enc_slice(h, ta);
                enc_slice(h, fs);
            }
            Term::Match {
                scrutinee: s,
                ret_ty: r,
                arms,
            } => {
                enc(h, 36, &[s, r]);
                h.write_usize(arms.len());
                for arm in arms {
                    h.write_usize(arm.ctor_idx).write_usize(arm.field_count);
                    arm.body.encode(h);
                }
            }
            Term::Rec {
                mult: m,
                arg_ty: a,
                ret_ty: r,
                body: b,
            } => enc_u(h, 37, *m, &[a, r, b]),
            Term::BorrowTy(t) => enc(h, 38, &[t]),
            Term::Borrow {
                target: t,
                obs: o,
                cont: c,
            } => enc(h, 39, &[t, o, c]),
            Term::TryAlt {
                primary: p,
                fallback: f,
            } => enc(h, 40, &[p, f]),
        }
    }

    pub fn term_hash(&self) -> TermHash {
        let mut h = TermHash::hasher();
        self.encode(&mut h);
        TermHash::from_digest(h.finish())
    }
}
