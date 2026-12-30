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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub const fn i32_ty() -> Term {
        Term::IntTy(IntKind::I32)
    }
    pub const fn i32_val(n: i32) -> Term {
        Term::IntVal(IntKind::I32, (n as u32) as u64)
    }

    pub fn pi(mult: Usage, param_ty: Term, body_ty: Term) -> Term {
        Term::Pi {
            mult,
            param_ty: Box::new(param_ty),
            body_ty: Box::new(body_ty),
        }
    }
    pub fn arrow(mult: Usage, param_ty: Term, ret_ty: Term) -> Term {
        Term::pi(mult, param_ty, ret_ty.shift(1, 0))
    }
    pub fn lam(mult: Usage, param_ty: Term, body: Term) -> Term {
        Term::Lam {
            mult,
            param_ty: Box::new(param_ty),
            body: Box::new(body),
        }
    }
    pub fn app(fun: Term, arg: Term) -> Term {
        Term::App {
            fun: Box::new(fun),
            arg: Box::new(arg),
        }
    }
    pub fn let_in(mult: Usage, ty: Term, val: Term, body: Term) -> Term {
        Term::Let {
            mult,
            ty: Box::new(ty),
            val: Box::new(val),
            body: Box::new(body),
        }
    }
    pub fn sigma(fst_mult: Usage, fst_ty: Term, snd_ty: Term) -> Term {
        Term::Sigma {
            fst_mult,
            fst_ty: Box::new(fst_ty),
            snd_ty: Box::new(snd_ty),
        }
    }
    pub fn pair(fst_mult: Usage, fst: Term, snd: Term, sigma_ty: Term) -> Term {
        Term::Pair {
            fst_mult,
            fst: Box::new(fst),
            snd: Box::new(snd),
            sigma_ty: Box::new(sigma_ty),
        }
    }
    pub fn let_pair(pair: Term, body: Term) -> Term {
        Term::LetPair {
            pair: Box::new(pair),
            body: Box::new(body),
        }
    }
    pub fn prim(op: PrimOp, args: Vec<Term>) -> Term {
        Term::PrimOp { op, args }
    }
    pub fn proj(expr: Term, field: impl Into<String>) -> Term {
        Term::Proj {
            expr: Box::new(expr),
            field: field.into(),
        }
    }
    pub fn array_ty(len: Term, elem_ty: Term) -> Term {
        Term::ArrayTy {
            len: Box::new(len),
            elem_ty: Box::new(elem_ty),
        }
    }
    pub fn lazy_ty(inner: Term) -> Term {
        Term::LazyTy(Box::new(inner))
    }
    pub fn lazy_val(expr: Term) -> Term {
        Term::LazyVal(Box::new(expr))
    }
    pub fn force(expr: Term) -> Term {
        Term::Force(Box::new(expr))
    }
    pub fn is_flat(ty: Term) -> Term {
        Term::IsFlat(Box::new(ty))
    }
    pub fn flat_proof(ty: Term) -> Term {
        Term::FlatProof(Box::new(ty))
    }
    pub fn eq(ty: Term, lhs: Term, rhs: Term) -> Term {
        Term::Eq {
            ty: Box::new(ty),
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }
    pub fn refl(ty: Term, val: Term) -> Term {
        Term::Refl {
            ty: Box::new(ty),
            val: Box::new(val),
        }
    }

    /// Zero-cost `0`-erased ranged integer type: `(x : k) ⊗ (0 _ : Eq Bool (lo <= x && x <= hi) true)`.
    pub fn range_ty(kind: IntKind, lo: u64, hi: u64) -> Term {
        let in_lo = Term::prim(
            PrimOp::IntLe(kind),
            vec![Term::IntVal(kind, lo), Term::Var(0)],
        );
        let in_hi = Term::prim(
            PrimOp::IntLe(kind),
            vec![Term::Var(0), Term::IntVal(kind, hi)],
        );
        let cond = Term::prim(PrimOp::BoolAnd, vec![in_lo, in_hi]);
        Term::sigma(
            Usage::Many,
            Term::IntTy(kind),
            Term::eq(Term::BoolTy, cond, Term::BoolVal(true)),
        )
    }

    /// Single authoritative binder-aware recursive transform over immediate children.
    ///
    /// Calls `f(binder_delta, child)` on every immediate subterm, guaranteeing exact
    /// de Bruijn depth tracking across all AST variants in one place.
    pub fn map_children(&self, f: &mut impl FnMut(usize, &Term) -> Term) -> Term {
        fn bx(f: &mut impl FnMut(usize, &Term) -> Term, d: usize, t: &Term) -> Box<Term> {
            Box::new(f(d, t))
        }
        fn mv(f: &mut impl FnMut(usize, &Term) -> Term, ts: &[Term]) -> Vec<Term> {
            ts.iter().map(|a| f(0, a)).collect()
        }
        fn mf(
            f: &mut impl FnMut(usize, &Term) -> Term,
            fs: &[(String, Term)],
        ) -> Vec<(String, Term)> {
            fs.iter().map(|(k, v)| (k.clone(), f(0, v))).collect()
        }
        match self {
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => Term::Pi {
                mult: *mult,
                param_ty: bx(f, 0, param_ty),
                body_ty: bx(f, 1, body_ty),
            },
            Term::Lam {
                mult,
                param_ty,
                body,
            } => Term::Lam {
                mult: *mult,
                param_ty: bx(f, 0, param_ty),
                body: bx(f, 1, body),
            },
            Term::App { fun, arg } => Term::App {
                fun: bx(f, 0, fun),
                arg: bx(f, 0, arg),
            },
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => Term::Let {
                mult: *mult,
                ty: bx(f, 0, ty),
                val: bx(f, 0, val),
                body: bx(f, 1, body),
            },
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => Term::Sigma {
                fst_mult: *fst_mult,
                fst_ty: bx(f, 0, fst_ty),
                snd_ty: bx(f, 1, snd_ty),
            },
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => Term::Pair {
                fst_mult: *fst_mult,
                fst: bx(f, 0, fst),
                snd: bx(f, 0, snd),
                sigma_ty: bx(f, 0, sigma_ty),
            },
            Term::LetPair { pair, body } => Term::LetPair {
                pair: bx(f, 0, pair),
                body: bx(f, 2, body),
            },
            Term::If {
                cond,
                then_br,
                else_br,
            } => Term::If {
                cond: bx(f, 0, cond),
                then_br: bx(f, 0, then_br),
                else_br: bx(f, 0, else_br),
            },
            Term::PrimOp { op, args } => Term::PrimOp {
                op: *op,
                args: mv(f, args),
            },
            Term::RecordTy(fields) => Term::RecordTy(mf(f, fields)),
            Term::RecordVal(fields) => Term::RecordVal(mf(f, fields)),
            Term::Proj { expr, field } => Term::Proj {
                expr: bx(f, 0, expr),
                field: field.clone(),
            },
            Term::ArrayTy { len, elem_ty } => Term::ArrayTy {
                len: bx(f, 0, len),
                elem_ty: bx(f, 0, elem_ty),
            },
            Term::LazyTy(t) => Term::LazyTy(bx(f, 0, t)),
            Term::LazyVal(t) => Term::LazyVal(bx(f, 0, t)),
            Term::Force(t) => Term::Force(bx(f, 0, t)),
            Term::IsFlat(t) => Term::IsFlat(bx(f, 0, t)),
            Term::FlatProof(t) => Term::FlatProof(bx(f, 0, t)),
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
                scrutinee: bx(f, 0, scrutinee),
                ret_ty: bx(f, 0, ret_ty),
                arms: arms
                    .iter()
                    .map(|arm| MatchArm {
                        ctor_idx: arm.ctor_idx,
                        field_count: arm.field_count,
                        body: f(arm.field_count, &arm.body),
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
                arg_ty: bx(f, 0, arg_ty),
                ret_ty: bx(f, 1, ret_ty),
                body: bx(f, 2, body),
            },
            Term::Eq { ty, lhs, rhs } => Term::Eq {
                ty: bx(f, 0, ty),
                lhs: bx(f, 0, lhs),
                rhs: bx(f, 0, rhs),
            },
            Term::Refl { ty, val } => Term::Refl {
                ty: bx(f, 0, ty),
                val: bx(f, 0, val),
            },
            leaf => leaf.clone(),
        }
    }

    pub fn try_visit_children<E>(
        &self,
        f: &mut impl FnMut(usize, &Term) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut err: Option<E> = None;
        let _ = self.map_children(&mut |d, c| {
            if err.is_none()
                && let Err(e) = f(d, c)
            {
                err = Some(e);
            }
            Term::UnitVal
        });
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Shift free de Bruijn indices `>= cutoff` by `delta`.
    pub fn shift(&self, delta: isize, cutoff: usize) -> Term {
        if let Term::Var(i) = self {
            return if *i >= cutoff {
                Term::Var((*i as isize + delta) as usize)
            } else {
                Term::Var(*i)
            };
        }
        self.map_children(&mut |binders, child| child.shift(delta, cutoff + binders))
    }

    /// Capture-avoiding substitution of `replacement` for de Bruijn index `target`.
    pub fn subst(&self, target: usize, replacement: &Term) -> Term {
        if let Term::Var(i) = self {
            return if *i == target {
                replacement.clone()
            } else {
                Term::Var(*i)
            };
        }
        self.map_children(&mut |binders, child| {
            if binders == 0 {
                child.subst(target, replacement)
            } else {
                child.subst(target + binders, &replacement.shift(binders as isize, 0))
            }
        })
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
        match self {
            Term::Type(u) => _ = h.write_u8(0).write_u32(*u),
            Term::Prop => _ = h.write_u8(1),
            Term::Var(i) => _ = h.write_u8(2).write_usize(*i),
            Term::Global(s) => _ = h.write_u8(3).write_str(s),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => enc_u(h, 4, *mult, &[param_ty, body_ty]),
            Term::Lam {
                mult,
                param_ty,
                body,
            } => enc_u(h, 5, *mult, &[param_ty, body]),
            Term::App { fun, arg } => enc(h, 6, &[fun, arg]),
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => enc_u(h, 7, *mult, &[ty, val, body]),
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => enc_u(h, 8, *fst_mult, &[fst_ty, snd_ty]),
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => enc_u(h, 9, *fst_mult, &[fst, snd, sigma_ty]),
            Term::LetPair { pair, body } => enc(h, 10, &[pair, body]),
            Term::UnitTy => _ = h.write_u8(11),
            Term::UnitVal => _ = h.write_u8(12),
            Term::BoolTy => _ = h.write_u8(13),
            Term::BoolVal(b) => _ = h.write_u8(14).write_bool(*b),
            Term::If {
                cond,
                then_br,
                else_br,
            } => enc(h, 15, &[cond, then_br, else_br]),
            Term::IntTy(k) => _ = h.write_u8(16).write_u8(k.tag()),
            Term::IntVal(k, n) => _ = h.write_u8(17).write_u8(k.tag()).write_u64(k.normalize(*n)),
            Term::Eq { ty, lhs, rhs } => enc(h, 18, &[ty, lhs, rhs]),
            Term::Refl { ty, val } => enc(h, 19, &[ty, val]),
            Term::StrTy => _ = h.write_u8(20),
            Term::StrVal(s) => _ = h.write_u8(21).write_str(s),
            Term::BytesTy => _ = h.write_u8(22),
            Term::BytesVal(b) => _ = h.write_u8(23).write_bytes(b),
            Term::PrimOp { op, args } => {
                h.write_u8(24);
                op.encode(h);
                enc_slice(h, args);
            }
            Term::RecordTy(fields) => enc_fields(h, 25, fields),
            Term::RecordVal(fields) => enc_fields(h, 26, fields),
            Term::Proj { expr, field } => {
                enc(h, 27, &[expr]);
                h.write_str(field);
            }
            Term::ArrayTy { len, elem_ty } => enc(h, 28, &[len, elem_ty]),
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
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => {
                h.write_u8(35).write_str(data_name).write_usize(*ctor_idx);
                enc_slice(h, type_args);
                enc_slice(h, fields);
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                enc(h, 36, &[scrutinee, ret_ty]);
                h.write_usize(arms.len());
                for arm in arms {
                    h.write_usize(arm.ctor_idx).write_usize(arm.field_count);
                    arm.body.encode(h);
                }
            }
            Term::Rec {
                mult,
                arg_ty,
                ret_ty,
                body,
            } => enc_u(h, 37, *mult, &[arg_ty, ret_ty, body]),
        }
    }

    pub fn term_hash(&self) -> TermHash {
        let mut h = TermHash::hasher();
        self.encode(&mut h);
        TermHash::from_digest(h.finish())
    }
}
