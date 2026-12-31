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
#[derive(Debug, Eq)]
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

fn map_let_spine<'a>(
    term: &'a Term,
    init: usize,
    mut f: impl FnMut(usize, &'a Term) -> Term,
) -> Term {
    let mut frames = Vec::new();
    let mut cur = term;
    let mut d = init;
    while let Term::Let {
        mult,
        ty,
        val,
        body,
    } = cur
    {
        frames.push((*mult, f(d, ty), f(d, val)));
        d = d.saturating_add(1);
        cur = body;
    }
    let mut acc = f(d, cur);
    while let Some((mult, ty, val)) = frames.pop() {
        acc = Term::let_in(mult, ty, val, acc);
    }
    acc
}

impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        while let Some((a, b)) = stack.pop() {
            if core::ptr::eq(a, b) {
                continue;
            }
            if !a.same_shallow(b) {
                return false;
            }
            if a.is_leaf() {
                continue;
            }
            ca.clear();
            cb.clear();
            let _ = a.try_visit_children(&mut |_, c| {
                ca.push(c);
                Ok::<(), ()>(())
            });
            let _ = b.try_visit_children(&mut |_, c| {
                cb.push(c);
                Ok::<(), ()>(())
            });
            for (x, y) in ca.iter().zip(&cb) {
                stack.push((*x, *y));
            }
        }
        true
    }
}

impl Drop for Term {
    fn drop(&mut self) {
        if self.is_leaf() {
            return;
        }
        let mut stack = Vec::new();
        self.drain_children(&mut stack);
        while let Some(mut t) = stack.pop() {
            if !t.is_leaf() {
                t.drain_children(&mut stack);
            }
        }
    }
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
            Term::Let { .. } => map_let_spine(self, 0, |_, c| c.clone()),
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
        use Term::*;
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
            Pi {
                mult: m,
                param_ty: p,
                body_ty: b,
            } => Self::pi(*m, f(0, p), f(1, b)),
            Lam {
                mult: m,
                param_ty: p,
                body: b,
            } => Self::lam(*m, f(0, p), f(1, b)),
            App { fun, arg } => Self::app(f(0, fun), f(0, arg)),
            Let {
                mult: m,
                ty,
                val,
                body,
            } => Self::let_in(*m, f(0, ty), f(0, val), f(1, body)),
            Sigma {
                fst_mult: m,
                fst_ty: a,
                snd_ty: b,
            } => Self::sigma(*m, f(0, a), f(1, b)),
            Pair {
                fst_mult: m,
                fst,
                snd,
                sigma_ty: t,
            } => Self::pair(*m, f(0, fst), f(0, snd), f(0, t)),
            LetPair { pair, body } => Self::let_pair(f(0, pair), f(2, body)),
            If {
                cond: c,
                then_br: t,
                else_br: e,
            } => If {
                cond: f(0, c).into(),
                then_br: f(0, t).into(),
                else_br: f(0, e).into(),
            },
            PrimOp { op, args } => Self::prim(*op, mv(f, args)),
            RecordTy(fs) => RecordTy(mf(f, fs)),
            RecordVal(fs) => RecordVal(mf(f, fs)),
            Proj { expr, field } => Self::proj(f(0, expr), field.clone()),
            ArrayTy { len, elem_ty } => Self::array_ty(f(0, len), f(0, elem_ty)),
            LazyTy(t) => Self::lazy_ty(f(0, t)),
            LazyVal(t) => Self::lazy_val(f(0, t)),
            Force(t) => Self::force(f(0, t)),
            IsFlat(t) => Self::is_flat(f(0, t)),
            FlatProof(t) => Self::flat_proof(f(0, t)),
            DataTy { name, args } => DataTy {
                name: name.clone(),
                args: mv(f, args),
            },
            Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => Ctor {
                data_name: data_name.clone(),
                ctor_idx: *ctor_idx,
                type_args: mv(f, type_args),
                fields: mv(f, fields),
            },
            Match {
                scrutinee,
                ret_ty,
                arms,
            } => Match {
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
            Rec {
                mult,
                arg_ty,
                ret_ty,
                body,
            } => Rec {
                mult: *mult,
                arg_ty: f(0, arg_ty).into(),
                ret_ty: f(1, ret_ty).into(),
                body: f(2, body).into(),
            },
            Eq { ty, lhs, rhs } => Self::eq(f(0, ty), f(0, lhs), f(0, rhs)),
            Refl { ty, val } => Self::refl(f(0, ty), f(0, val)),
            BorrowTy(t) => Self::borrow_ty(f(0, t)),
            Borrow { target, obs, cont } => Self::borrow(f(0, target), f(1, obs), f(2, cont)),
            TryAlt { primary, fallback } => Self::try_alt(f(0, primary), f(0, fallback)),
            leaf => leaf.clone(),
        }
    }

    pub fn try_visit_children<'a, E>(
        &'a self,
        f: &mut impl FnMut(usize, &'a Term) -> Result<(), E>,
    ) -> Result<(), E> {
        use Term::*;
        match self {
            Pi {
                param_ty: a,
                body_ty: b,
                ..
            }
            | Lam {
                param_ty: a,
                body: b,
                ..
            }
            | Sigma {
                fst_ty: a,
                snd_ty: b,
                ..
            } => {
                f(0, a)?;
                f(1, b)
            }
            App { fun: a, arg: b }
            | ArrayTy { len: a, elem_ty: b }
            | Refl { ty: a, val: b }
            | TryAlt {
                primary: a,
                fallback: b,
            } => {
                f(0, a)?;
                f(0, b)
            }
            Let {
                ty: a,
                val: b,
                body: c,
                ..
            } => {
                f(0, a)?;
                f(0, b)?;
                f(1, c)
            }
            Pair {
                fst: a,
                snd: b,
                sigma_ty: c,
                ..
            }
            | If {
                cond: a,
                then_br: b,
                else_br: c,
            }
            | Eq {
                ty: a,
                lhs: b,
                rhs: c,
            } => {
                f(0, a)?;
                f(0, b)?;
                f(0, c)
            }
            LetPair { pair: a, body: b } => {
                f(0, a)?;
                f(2, b)
            }
            Proj { expr: a, .. }
            | LazyTy(a)
            | LazyVal(a)
            | Force(a)
            | IsFlat(a)
            | FlatProof(a)
            | BorrowTy(a) => f(0, a),
            PrimOp { args, .. } | DataTy { args, .. } => args.iter().try_for_each(|a| f(0, a)),
            RecordTy(fs) | RecordVal(fs) => fs.iter().try_for_each(|(_, v)| f(0, v)),
            Ctor {
                type_args, fields, ..
            } => type_args.iter().chain(fields).try_for_each(|a| f(0, a)),
            Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                f(0, scrutinee)?;
                f(0, ret_ty)?;
                arms.iter().try_for_each(|a| f(a.field_count, &a.body))
            }
            Rec {
                arg_ty: a,
                ret_ty: b,
                body: c,
                ..
            }
            | Borrow {
                target: a,
                obs: b,
                cont: c,
            } => {
                f(0, a)?;
                f(1, b)?;
                f(2, c)
            }
            _ => Ok(()),
        }
    }

    /// Returns `true` iff `self` and `other` have identical head variant, scalars, and child arities.
    fn same_shallow(&self, other: &Self) -> bool {
        use Term::*;
        if core::mem::discriminant(self) != core::mem::discriminant(other) {
            return false;
        }
        match (self, other) {
            (Type(a), Type(b)) => a == b,
            (Var(a), Var(b)) => a == b,
            (Global(a), Global(b)) | (StrVal(a), StrVal(b)) => a == b,
            (Pi { mult: a, .. }, Pi { mult: b, .. })
            | (Lam { mult: a, .. }, Lam { mult: b, .. })
            | (Let { mult: a, .. }, Let { mult: b, .. })
            | (Sigma { fst_mult: a, .. }, Sigma { fst_mult: b, .. })
            | (Pair { fst_mult: a, .. }, Pair { fst_mult: b, .. })
            | (Rec { mult: a, .. }, Rec { mult: b, .. }) => a == b,
            (BoolVal(a), BoolVal(b)) => a == b,
            (IntTy(a), IntTy(b)) => a == b,
            (IntVal(k1, v1), IntVal(k2, v2)) => k1 == k2 && v1 == v2,
            (BytesVal(a), BytesVal(b)) => a == b,
            (PrimOp { op: o1, args: a1 }, PrimOp { op: o2, args: a2 }) => {
                o1 == o2 && a1.len() == a2.len()
            }
            (RecordTy(a), RecordTy(b)) | (RecordVal(a), RecordVal(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|((k1, _), (k2, _))| k1 == k2)
            }
            (Proj { field: a, .. }, Proj { field: b, .. }) => a == b,
            (DataTy { name: n1, args: a1 }, DataTy { name: n2, args: a2 }) => {
                n1 == n2 && a1.len() == a2.len()
            }
            (
                Ctor {
                    data_name: n1,
                    ctor_idx: c1,
                    type_args: t1,
                    fields: f1,
                },
                Ctor {
                    data_name: n2,
                    ctor_idx: c2,
                    type_args: t2,
                    fields: f2,
                },
            ) => n1 == n2 && c1 == c2 && t1.len() == t2.len() && f1.len() == f2.len(),
            (Match { arms: a, .. }, Match { arms: b, .. }) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.ctor_idx == y.ctor_idx && x.field_count == y.field_count)
            }
            _ => true,
        }
    }

    fn drain_children(&mut self, out: &mut Vec<Term>) {
        use Term::*;
        let mut take = |b: &mut Box<Term>| out.push(core::mem::replace(&mut **b, UnitVal));
        match self {
            Pi {
                param_ty: a,
                body_ty: b,
                ..
            }
            | Lam {
                param_ty: a,
                body: b,
                ..
            }
            | Sigma {
                fst_ty: a,
                snd_ty: b,
                ..
            }
            | App { fun: a, arg: b }
            | ArrayTy { len: a, elem_ty: b }
            | Refl { ty: a, val: b }
            | TryAlt {
                primary: a,
                fallback: b,
            }
            | LetPair { pair: a, body: b } => {
                take(a);
                take(b);
            }
            Let {
                ty: a,
                val: b,
                body: c,
                ..
            }
            | Pair {
                fst: a,
                snd: b,
                sigma_ty: c,
                ..
            }
            | If {
                cond: a,
                then_br: b,
                else_br: c,
            }
            | Eq {
                ty: a,
                lhs: b,
                rhs: c,
            }
            | Rec {
                arg_ty: a,
                ret_ty: b,
                body: c,
                ..
            }
            | Borrow {
                target: a,
                obs: b,
                cont: c,
            } => {
                take(a);
                take(b);
                take(c);
            }
            Proj { expr: a, .. }
            | LazyTy(a)
            | LazyVal(a)
            | Force(a)
            | IsFlat(a)
            | FlatProof(a)
            | BorrowTy(a) => take(a),
            PrimOp { args, .. } | DataTy { args, .. } => out.append(args),
            RecordTy(fs) | RecordVal(fs) => out.extend(fs.drain(..).map(|(_, v)| v)),
            Ctor {
                type_args, fields, ..
            } => {
                out.append(type_args);
                out.append(fields);
            }
            Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                take(scrutinee);
                take(ret_ty);
                out.extend(arms.drain(..).map(|a| a.body));
            }
            _ => {}
        }
    }

    /// Returns `true` iff `self` is an atomic leaf term with zero child `Term`s.
    pub fn is_leaf(&self) -> bool {
        matches!(
            self,
            Term::Type(_)
                | Term::Prop
                | Term::Var(_)
                | Term::Global(_)
                | Term::UnitTy
                | Term::UnitVal
                | Term::BoolTy
                | Term::BoolVal(_)
                | Term::IntTy(_)
                | Term::IntVal(_, _)
                | Term::StrTy
                | Term::StrVal(_)
                | Term::BytesTy
                | Term::BytesVal(_)
        )
    }

    /// Shift free de Bruijn indices `>= cutoff` by `delta`.
    /// Iteratively handles flat `Term::Let` spines in O(1) stack (`R6-S1-05`).
    pub fn shift(&self, delta: isize, cutoff: usize) -> Term {
        if matches!(self, Term::Let { .. }) {
            return map_let_spine(self, cutoff, |cut, c| c.shift(delta, cut));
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
            if matches!(term, Term::Let { .. }) {
                return map_let_spine(term, depth, |d, c| go(c, target, d, replacement));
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
        use Term::*;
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
        while let Let {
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
            Type(u) => _ = h.write_u8(0).write_u32(*u),
            Prop => _ = h.write_u8(1),
            Var(i) => _ = h.write_u8(2).write_usize(*i),
            Global(s) => _ = h.write_u8(3).write_str(s),
            Pi {
                mult: m,
                param_ty: p,
                body_ty: b,
            } => enc_u(h, 4, *m, &[p, b]),
            Lam {
                mult: m,
                param_ty: p,
                body: b,
            } => enc_u(h, 5, *m, &[p, b]),
            App { fun: f, arg: a } => enc(h, 6, &[f, a]),
            Let { .. } => unreachable!(),
            Sigma {
                fst_mult: m,
                fst_ty: a,
                snd_ty: b,
            } => enc_u(h, 8, *m, &[a, b]),
            Pair {
                fst_mult: m,
                fst: a,
                snd: b,
                sigma_ty: t,
            } => enc_u(h, 9, *m, &[a, b, t]),
            LetPair { pair: p, body: b } => enc(h, 10, &[p, b]),
            UnitTy => _ = h.write_u8(11),
            UnitVal => _ = h.write_u8(12),
            BoolTy => _ = h.write_u8(13),
            BoolVal(b) => _ = h.write_u8(14).write_bool(*b),
            If {
                cond: c,
                then_br: t,
                else_br: e,
            } => enc(h, 15, &[c, t, e]),
            IntTy(k) => _ = h.write_u8(16).write_u8(k.tag()),
            IntVal(k, n) => _ = h.write_u8(17).write_u8(k.tag()).write_u64(k.normalize(*n)),
            Eq { ty, lhs: l, rhs: r } => enc(h, 18, &[ty, l, r]),
            Refl { ty, val: v } => enc(h, 19, &[ty, v]),
            StrTy => _ = h.write_u8(20),
            StrVal(s) => _ = h.write_u8(21).write_str(s),
            BytesTy => _ = h.write_u8(22),
            BytesVal(b) => _ = h.write_u8(23).write_bytes(b),
            PrimOp { op, args } => {
                h.write_u8(24);
                op.encode(h);
                enc_slice(h, args);
            }
            RecordTy(fs) => enc_fields(h, 25, fs),
            RecordVal(fs) => enc_fields(h, 26, fs),
            Proj { expr: e, field: f } => {
                enc(h, 27, &[e]);
                h.write_str(f);
            }
            ArrayTy { len: l, elem_ty: e } => enc(h, 28, &[l, e]),
            LazyTy(t) => enc(h, 29, &[t]),
            LazyVal(t) => enc(h, 30, &[t]),
            Force(t) => enc(h, 31, &[t]),
            IsFlat(t) => enc(h, 32, &[t]),
            FlatProof(t) => enc(h, 33, &[t]),
            DataTy { name, args } => {
                h.write_u8(34).write_str(name);
                enc_slice(h, args);
            }
            Ctor {
                data_name: n,
                ctor_idx: c,
                type_args: ta,
                fields: fs,
            } => {
                h.write_u8(35).write_str(n).write_usize(*c);
                enc_slice(h, ta);
                enc_slice(h, fs);
            }
            Match {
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
            Rec {
                mult: m,
                arg_ty: a,
                ret_ty: r,
                body: b,
            } => enc_u(h, 37, *m, &[a, r, b]),
            BorrowTy(t) => enc(h, 38, &[t]),
            Borrow {
                target: t,
                obs: o,
                cont: c,
            } => enc(h, 39, &[t, o, c]),
            TryAlt {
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
