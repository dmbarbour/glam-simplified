//! Core QTT term AST (de Bruijn indexed, alpha-invariant by construction).

use glam_hash::{CanonicalHasher, TermHash};

use crate::usage::Usage;

/// Core QTT term in de Bruijn representation.
///
/// Local variable names are absent from the kernel AST so alpha-equivalent
/// terms hash identically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    /// Stratified type universe `Type(level)` (`Type 0 : Type 1 : ...`).
    Type(u32),
    /// Proof-irrelevant proposition universe (`Prop : Type 0`).
    Prop,
    /// De Bruijn variable index (`0` = innermost binder).
    Var(usize),
    /// Reference to a named/elaborated environment symbol.
    Global(String),
    /// Dependent function type `(mult _ : param_ty) -> body_ty`.
    Pi {
        mult: Usage,
        param_ty: Box<Term>,
        body_ty: Box<Term>,
    },
    /// Dependent lambda `\(mult _ : param_ty) -> body`.
    Lam {
        mult: Usage,
        param_ty: Box<Term>,
        body: Box<Term>,
    },
    /// Function application `fun arg`.
    App {
        fun: Box<Term>,
        arg: Box<Term>,
    },
    /// Local binding `let (mult _ : ty) = val in body`.
    Let {
        mult: Usage,
        ty: Box<Term>,
        val: Box<Term>,
        body: Box<Term>,
    },
    /// Dependent tensor/pair type `(fst_mult _ : fst_ty) ⊗ snd_ty`.
    Sigma {
        fst_mult: Usage,
        fst_ty: Box<Term>,
        snd_ty: Box<Term>,
    },
    /// Dependent pair introduction `(fst, snd) : Sigma { fst_mult, fst_ty, snd_ty }`.
    Pair {
        fst_mult: Usage,
        fst: Box<Term>,
        snd: Box<Term>,
        sigma_ty: Box<Term>,
    },
    /// Linear-safe pair elimination `let (x, y) = pair in body` (binds `y` at 0, `x` at 1).
    LetPair {
        pair: Box<Term>,
        body: Box<Term>,
    },
    /// Primitive unit type and value.
    UnitTy,
    UnitVal,
    /// Primitive boolean type, literal, and conditional.
    BoolTy,
    BoolVal(bool),
    If {
        cond: Box<Term>,
        then_br: Box<Term>,
        else_br: Box<Term>,
    },
    /// Primitive 64-bit unsigned integer type and literal.
    U64Ty,
    U64Val(u64),
    /// Primitive UTF-8 string type and literal (used for typed in-object `doc.*` / `view.*` slots).
    StrTy,
    StrVal(String),
    /// Propositional equality `lhs =_{ty} rhs : Prop`.
    Eq {
        ty: Box<Term>,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    /// Reflexivity proof `refl : Eq { ty, val, val }`.
    Refl {
        ty: Box<Term>,
        val: Box<Term>,
    },
}

impl Term {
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

    /// Shift free de Bruijn indices `>= cutoff` by `delta`.
    pub fn shift(&self, delta: isize, cutoff: usize) -> Term {
        match self {
            Term::Type(u) => Term::Type(*u),
            Term::Prop => Term::Prop,
            Term::Var(i) => {
                if *i >= cutoff {
                    Term::Var((*i as isize + delta) as usize)
                } else {
                    Term::Var(*i)
                }
            }
            Term::Global(s) => Term::Global(s.clone()),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => Term::Pi {
                mult: *mult,
                param_ty: Box::new(param_ty.shift(delta, cutoff)),
                body_ty: Box::new(body_ty.shift(delta, cutoff + 1)),
            },
            Term::Lam {
                mult,
                param_ty,
                body,
            } => Term::Lam {
                mult: *mult,
                param_ty: Box::new(param_ty.shift(delta, cutoff)),
                body: Box::new(body.shift(delta, cutoff + 1)),
            },
            Term::App { fun, arg } => Term::App {
                fun: Box::new(fun.shift(delta, cutoff)),
                arg: Box::new(arg.shift(delta, cutoff)),
            },
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => Term::Let {
                mult: *mult,
                ty: Box::new(ty.shift(delta, cutoff)),
                val: Box::new(val.shift(delta, cutoff)),
                body: Box::new(body.shift(delta, cutoff + 1)),
            },
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => Term::Sigma {
                fst_mult: *fst_mult,
                fst_ty: Box::new(fst_ty.shift(delta, cutoff)),
                snd_ty: Box::new(snd_ty.shift(delta, cutoff + 1)),
            },
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => Term::Pair {
                fst_mult: *fst_mult,
                fst: Box::new(fst.shift(delta, cutoff)),
                snd: Box::new(snd.shift(delta, cutoff)),
                sigma_ty: Box::new(sigma_ty.shift(delta, cutoff)),
            },
            Term::LetPair { pair, body } => Term::LetPair {
                pair: Box::new(pair.shift(delta, cutoff)),
                body: Box::new(body.shift(delta, cutoff + 2)),
            },
            Term::UnitTy => Term::UnitTy,
            Term::UnitVal => Term::UnitVal,
            Term::BoolTy => Term::BoolTy,
            Term::BoolVal(b) => Term::BoolVal(*b),
            Term::If {
                cond,
                then_br,
                else_br,
            } => Term::If {
                cond: Box::new(cond.shift(delta, cutoff)),
                then_br: Box::new(then_br.shift(delta, cutoff)),
                else_br: Box::new(else_br.shift(delta, cutoff)),
            },
            Term::U64Ty => Term::U64Ty,
            Term::U64Val(n) => Term::U64Val(*n),
            Term::StrTy => Term::StrTy,
            Term::StrVal(s) => Term::StrVal(s.clone()),
            Term::Eq { ty, lhs, rhs } => Term::Eq {
                ty: Box::new(ty.shift(delta, cutoff)),
                lhs: Box::new(lhs.shift(delta, cutoff)),
                rhs: Box::new(rhs.shift(delta, cutoff)),
            },
            Term::Refl { ty, val } => Term::Refl {
                ty: Box::new(ty.shift(delta, cutoff)),
                val: Box::new(val.shift(delta, cutoff)),
            },
        }
    }

    /// Capture-avoiding substitution of `replacement` for de Bruijn index `target`.
    pub fn subst(&self, target: usize, replacement: &Term) -> Term {
        match self {
            Term::Type(u) => Term::Type(*u),
            Term::Prop => Term::Prop,
            Term::Var(i) => {
                if *i == target {
                    replacement.clone()
                } else {
                    Term::Var(*i)
                }
            }
            Term::Global(s) => Term::Global(s.clone()),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => Term::Pi {
                mult: *mult,
                param_ty: Box::new(param_ty.subst(target, replacement)),
                body_ty: Box::new(body_ty.subst(target + 1, &replacement.shift(1, 0))),
            },
            Term::Lam {
                mult,
                param_ty,
                body,
            } => Term::Lam {
                mult: *mult,
                param_ty: Box::new(param_ty.subst(target, replacement)),
                body: Box::new(body.subst(target + 1, &replacement.shift(1, 0))),
            },
            Term::App { fun, arg } => Term::App {
                fun: Box::new(fun.subst(target, replacement)),
                arg: Box::new(arg.subst(target, replacement)),
            },
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => Term::Let {
                mult: *mult,
                ty: Box::new(ty.subst(target, replacement)),
                val: Box::new(val.subst(target, replacement)),
                body: Box::new(body.subst(target + 1, &replacement.shift(1, 0))),
            },
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => Term::Sigma {
                fst_mult: *fst_mult,
                fst_ty: Box::new(fst_ty.subst(target, replacement)),
                snd_ty: Box::new(snd_ty.subst(target + 1, &replacement.shift(1, 0))),
            },
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => Term::Pair {
                fst_mult: *fst_mult,
                fst: Box::new(fst.subst(target, replacement)),
                snd: Box::new(snd.subst(target, replacement)),
                sigma_ty: Box::new(sigma_ty.subst(target, replacement)),
            },
            Term::LetPair { pair, body } => Term::LetPair {
                pair: Box::new(pair.subst(target, replacement)),
                body: Box::new(body.subst(target + 2, &replacement.shift(2, 0))),
            },
            Term::UnitTy => Term::UnitTy,
            Term::UnitVal => Term::UnitVal,
            Term::BoolTy => Term::BoolTy,
            Term::BoolVal(b) => Term::BoolVal(*b),
            Term::If {
                cond,
                then_br,
                else_br,
            } => Term::If {
                cond: Box::new(cond.subst(target, replacement)),
                then_br: Box::new(then_br.subst(target, replacement)),
                else_br: Box::new(else_br.subst(target, replacement)),
            },
            Term::U64Ty => Term::U64Ty,
            Term::U64Val(n) => Term::U64Val(*n),
            Term::StrTy => Term::StrTy,
            Term::StrVal(s) => Term::StrVal(s.clone()),
            Term::Eq { ty, lhs, rhs } => Term::Eq {
                ty: Box::new(ty.subst(target, replacement)),
                lhs: Box::new(lhs.subst(target, replacement)),
                rhs: Box::new(rhs.subst(target, replacement)),
            },
            Term::Refl { ty, val } => Term::Refl {
                ty: Box::new(ty.subst(target, replacement)),
                val: Box::new(val.subst(target, replacement)),
            },
        }
    }

    /// Standard beta-substitution: replace `Var(0)` with `arg` and shift free vars down by 1.
    pub fn subst_top(&self, arg: &Term) -> Term {
        self.subst(0, &arg.shift(1, 0)).shift(-1, 0)
    }

    /// Encode canonically into `CanonicalHasher` (alpha-invariant).
    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Term::Type(u) => {
                h.write_u8(0).write_u32(*u);
            }
            Term::Prop => {
                h.write_u8(1);
            }
            Term::Var(i) => {
                h.write_u8(2).write_usize(*i);
            }
            Term::Global(s) => {
                h.write_u8(3).write_str(s);
            }
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => {
                h.write_u8(4).write_u8(mult.tag());
                param_ty.encode(h);
                body_ty.encode(h);
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                h.write_u8(5).write_u8(mult.tag());
                param_ty.encode(h);
                body.encode(h);
            }
            Term::App { fun, arg } => {
                h.write_u8(6);
                fun.encode(h);
                arg.encode(h);
            }
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => {
                h.write_u8(7).write_u8(mult.tag());
                ty.encode(h);
                val.encode(h);
                body.encode(h);
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                h.write_u8(8).write_u8(fst_mult.tag());
                fst_ty.encode(h);
                snd_ty.encode(h);
            }
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => {
                h.write_u8(9).write_u8(fst_mult.tag());
                fst.encode(h);
                snd.encode(h);
                sigma_ty.encode(h);
            }
            Term::LetPair { pair, body } => {
                h.write_u8(10);
                pair.encode(h);
                body.encode(h);
            }
            Term::UnitTy => {
                h.write_u8(11);
            }
            Term::UnitVal => {
                h.write_u8(12);
            }
            Term::BoolTy => {
                h.write_u8(13);
            }
            Term::BoolVal(b) => {
                h.write_u8(14).write_bool(*b);
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                h.write_u8(15);
                cond.encode(h);
                then_br.encode(h);
                else_br.encode(h);
            }
            Term::U64Ty => {
                h.write_u8(16);
            }
            Term::U64Val(n) => {
                h.write_u8(17).write_u64(*n);
            }
            Term::Eq { ty, lhs, rhs } => {
                h.write_u8(18);
                ty.encode(h);
                lhs.encode(h);
                rhs.encode(h);
            }
            Term::Refl { ty, val } => {
                h.write_u8(19);
                ty.encode(h);
                val.encode(h);
            }
            Term::StrTy => {
                h.write_u8(20);
            }
            Term::StrVal(s) => {
                h.write_u8(21).write_str(s);
            }
        }
    }

    pub fn term_hash(&self) -> TermHash {
        let mut h = TermHash::hasher();
        self.encode(&mut h);
        TermHash::from_digest(h.finish())
    }
}
