//! Tiny QTT dependent type and multiplicity checker (`glam-kernel` TCB).
//!
//! Enforces:
//! - Stratified universes (`Type u : Type (u + 1)`) and strict proof-irrelevant `Prop`.
//! - QTT multiplicities (`0` erased, `1` linear, `ω` unrestricted), including
//!   exact branch agreement for linear bindings and `0`-scaled type/proof contexts.
//! - Opaque-by-default global definitions (`Decl.body = None`) so sibling proofs
//!   never depend on concrete implementations unless explicitly transparent.

use std::collections::BTreeMap;
use std::fmt;

use crate::term::Term;
use crate::usage::{Usage, UsageVec};

/// Reduction fuel cap to guarantee decidable, bounded kernel checking.
const DEFAULT_FUEL: usize = 4096;

/// Global declaration visible to the kernel.
#[derive(Clone, Debug)]
pub struct Decl {
    pub ty: Term,
    /// `None` for axioms and opaque (`InterfaceHash`-only) definitions;
    /// `Some(body)` for transparent definitions that may unfold during conversion.
    pub body: Option<Term>,
}

/// Global typing environment.
#[derive(Clone, Debug, Default)]
pub struct Env {
    decls: BTreeMap<String, Decl>,
}

impl Env {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_opaque(&mut self, name: impl Into<String>, ty: Term) {
        self.decls.insert(name.into(), Decl { ty, body: None });
    }

    pub fn insert_transparent(&mut self, name: impl Into<String>, ty: Term, body: Term) {
        self.decls.insert(
            name.into(),
            Decl {
                ty,
                body: Some(body),
            },
        );
    }

    pub fn get(&self, name: &str) -> Option<&Decl> {
        self.decls.get(name)
    }
}

/// Local context entry (type + declared multiplicity).
#[derive(Clone, Debug)]
struct LocalEntry {
    mult: Usage,
    ty: Term,
}

/// Kernel typechecking and linearity errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    UnboundVar(usize),
    UnknownGlobal(String),
    ExpectedType {
        got: Term,
    },
    ExpectedPi {
        got: Term,
    },
    ExpectedSigma {
        got: Term,
    },
    TypeMismatch {
        expected: Term,
        found: Term,
    },
    /// A binding's declared multiplicity was violated (e.g., runtime use of `0`,
    /// or dropping/duplicating a `1` linear resource).
    MultiplicityViolation {
        binder_depth: usize,
        declared: Usage,
        consumed: Usage,
    },
    /// Conditional branches consumed linear resources differently.
    BranchMultiplicityMismatch {
        then_usage: Vec<Usage>,
        else_usage: Vec<Usage>,
    },
    PairMultiplicityMismatch {
        expected: Usage,
        found: Usage,
    },
    ReductionFuelExhausted,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

/// Check that `term` has type `expected_ty` in `env` at top-level runtime usage `Usage::One`.
pub fn check(env: &Env, term: &Term, expected_ty: &Term) -> Result<(), KernelError> {
    let mut ctx = Vec::new();
    let _sort = ensure_sort(env, &mut ctx, expected_ty)?;
    let (inferred, _usages) = infer(env, &mut ctx, term, Usage::One)?;
    if !def_eq(env, &mut ctx, &inferred, expected_ty, DEFAULT_FUEL)? {
        return Err(KernelError::TypeMismatch {
            expected: expected_ty.clone(),
            found: inferred,
        });
    }
    Ok(())
}

/// Infer the type of a closed `term` in `env` at usage `Usage::One`.
pub fn infer_closed(env: &Env, term: &Term) -> Result<Term, KernelError> {
    let mut ctx = Vec::new();
    let (ty, _usages) = infer(env, &mut ctx, term, Usage::One)?;
    Ok(ty)
}

/// Check whether a term's type is `Prop` (for strict proof irrelevance).
fn is_prop_type(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<bool, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let sort_whnf = whnf(env, &sort, DEFAULT_FUEL)?;
    Ok(matches!(sort_whnf, Term::Prop))
}

/// Ensure `ty` is a valid sort (`Type u` or `Prop`), returning its sort.
fn ensure_sort(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<Term, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let sort_whnf = whnf(env, &sort, DEFAULT_FUEL)?;
    match sort_whnf {
        Term::Type(u) => Ok(Term::Type(u)),
        Term::Prop => Ok(Term::Prop),
        other => Err(KernelError::ExpectedType { got: other }),
    }
}

fn pi_sort(param_sort: &Term, body_sort: &Term) -> Term {
    match (param_sort, body_sort) {
        // Impredicative Prop: (x : A) -> P is in Prop whenever P : Prop.
        (_, Term::Prop) => Term::Prop,
        (Term::Prop, Term::Type(v)) => Term::Type(*v),
        (Term::Type(u), Term::Type(v)) => Term::Type((*u).max(*v)),
        _ => Term::Type(0),
    }
}

fn sigma_sort(fst_sort: &Term, snd_sort: &Term) -> Term {
    match (fst_sort, snd_sort) {
        (Term::Prop, Term::Prop) => Term::Prop,
        (Term::Prop, Term::Type(v)) => Term::Type(*v),
        (Term::Type(u), Term::Prop) => Term::Type(*u),
        (Term::Type(u), Term::Type(v)) => Term::Type((*u).max(*v)),
        _ => Term::Type(0),
    }
}

/// Core bidirectional/synthesis QTT judgment:
/// `Γ ⊢ term : ty` consuming `UsageVec` when evaluated at ambient usage `mode`.
fn infer(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let n = ctx.len();
    match term {
        Term::Type(u) => Ok((Term::Type(u + 1), UsageVec::zeros(n))),
        Term::Prop => Ok((Term::Type(0), UsageVec::zeros(n))),
        Term::UnitTy | Term::BoolTy | Term::U64Ty | Term::StrTy => {
            Ok((Term::Type(0), UsageVec::zeros(n)))
        }
        Term::UnitVal => Ok((Term::UnitTy, UsageVec::zeros(n))),
        Term::BoolVal(_) => Ok((Term::BoolTy, UsageVec::zeros(n))),
        Term::U64Val(_) => Ok((Term::U64Ty, UsageVec::zeros(n))),
        Term::StrVal(_) => Ok((Term::StrTy, UsageVec::zeros(n))),

        Term::Var(idx) => {
            if *idx >= n {
                return Err(KernelError::UnboundVar(*idx));
            }
            let pos = n - 1 - *idx;
            let entry = &ctx[pos];
            // Shift stored type to the current context depth.
            let ty = entry.ty.shift((*idx + 1) as isize, 0);
            let mut usages = UsageVec::zeros(n);
            usages.0[pos] = mode;
            Ok((ty, usages))
        }

        Term::Global(name) => {
            let decl = env
                .get(name)
                .ok_or_else(|| KernelError::UnknownGlobal(name.clone()))?;
            // Global types are closed; no shift needed.
            Ok((decl.ty.clone(), UsageVec::zeros(n)))
        }

        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ctx.push(LocalEntry {
                mult: *mult,
                ty: (**param_ty).clone(),
            });
            let s2 = ensure_sort(env, ctx, body_ty);
            ctx.pop();
            Ok((pi_sort(&s1, &s2?), UsageVec::zeros(n)))
        }

        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            let _ = ensure_sort(env, ctx, param_ty)?;
            let expected_param_use = mode * *mult;
            ctx.push(LocalEntry {
                mult: expected_param_use,
                ty: (**param_ty).clone(),
            });
            let res = infer(env, ctx, body, mode);
            ctx.pop();
            let (body_ty, mut body_usages) = res?;
            let consumed = body_usages.pop_last();
            if !expected_param_use.allows_consumption(consumed) {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n,
                    declared: expected_param_use,
                    consumed,
                });
            }
            Ok((Term::pi(*mult, (**param_ty).clone(), body_ty), body_usages))
        }

        Term::App { fun, arg } => {
            let (fun_ty, fun_u) = infer(env, ctx, fun, mode)?;
            let fun_ty_whnf = whnf(env, &fun_ty, DEFAULT_FUEL)?;
            let Term::Pi {
                mult,
                param_ty,
                body_ty,
            } = fun_ty_whnf
            else {
                return Err(KernelError::ExpectedPi { got: fun_ty_whnf });
            };
            // Key QTT rule: argument is evaluated at `mode * mult`.
            // When `mult == Usage::Zero`, argument is erased and consumes ZERO linear resources!
            let arg_mode = mode * mult;
            let (arg_ty, arg_u) = infer(env, ctx, arg, arg_mode)?;
            if !def_eq(env, ctx, &arg_ty, &param_ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: *param_ty,
                    found: arg_ty,
                });
            }
            let result_ty = body_ty.subst_top(arg);
            Ok((result_ty, fun_u.add(&arg_u)))
        }

        Term::Let {
            mult,
            ty,
            val,
            body,
        } => {
            let _ = ensure_sort(env, ctx, ty)?;
            let val_mode = mode * *mult;
            let (val_ty, val_u) = infer(env, ctx, val, val_mode)?;
            if !def_eq(env, ctx, &val_ty, ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: (**ty).clone(),
                    found: val_ty,
                });
            }
            ctx.push(LocalEntry {
                mult: val_mode,
                ty: (**ty).clone(),
            });
            let res = infer(env, ctx, body, mode);
            ctx.pop();
            let (body_ty, mut body_u) = res?;
            let consumed = body_u.pop_last();
            if !val_mode.allows_consumption(consumed) {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n,
                    declared: val_mode,
                    consumed,
                });
            }
            Ok((body_ty.subst_top(val), val_u.add(&body_u)))
        }

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            ctx.push(LocalEntry {
                mult: *fst_mult,
                ty: (**fst_ty).clone(),
            });
            let s2 = ensure_sort(env, ctx, snd_ty);
            ctx.pop();
            Ok((sigma_sort(&s1, &s2?), UsageVec::zeros(n)))
        }

        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => {
            let _ = ensure_sort(env, ctx, sigma_ty)?;
            let sig_whnf = whnf(env, sigma_ty, DEFAULT_FUEL)?;
            let Term::Sigma {
                fst_mult: sig_mult,
                fst_ty,
                snd_ty,
            } = sig_whnf
            else {
                return Err(KernelError::ExpectedSigma { got: sig_whnf });
            };
            if *fst_mult != sig_mult {
                return Err(KernelError::PairMultiplicityMismatch {
                    expected: sig_mult,
                    found: *fst_mult,
                });
            }
            let (t1, u1) = infer(env, ctx, fst, mode * *fst_mult)?;
            if !def_eq(env, ctx, &t1, &fst_ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: *fst_ty,
                    found: t1,
                });
            }
            let expected_snd_ty = snd_ty.subst_top(fst);
            let (t2, u2) = infer(env, ctx, snd, mode)?;
            if !def_eq(env, ctx, &t2, &expected_snd_ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: expected_snd_ty,
                    found: t2,
                });
            }
            Ok(((**sigma_ty).clone(), u1.add(&u2)))
        }

        Term::LetPair { pair, body } => {
            let (pair_ty, pair_u) = infer(env, ctx, pair, mode)?;
            let pair_ty_whnf = whnf(env, &pair_ty, DEFAULT_FUEL)?;
            let Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } = pair_ty_whnf
            else {
                return Err(KernelError::ExpectedSigma { got: pair_ty_whnf });
            };
            let fst_use = mode * fst_mult;
            let snd_use = mode;
            ctx.push(LocalEntry {
                mult: fst_use,
                ty: *fst_ty,
            });
            ctx.push(LocalEntry {
                mult: snd_use,
                ty: *snd_ty,
            });
            let res = infer(env, ctx, body, mode);
            ctx.pop();
            ctx.pop();
            let (body_ty, mut body_u) = res?;
            let snd_consumed = body_u.pop_last();
            let fst_consumed = body_u.pop_last();
            if !snd_use.allows_consumption(snd_consumed) {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n + 1,
                    declared: snd_use,
                    consumed: snd_consumed,
                });
            }
            if !fst_use.allows_consumption(fst_consumed) {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n,
                    declared: fst_use,
                    consumed: fst_consumed,
                });
            }
            // Non-dependent elimination result shifted back to outer context.
            let out_ty = body_ty.shift(-2, 0);
            Ok((out_ty, pair_u.add(&body_u)))
        }

        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let (cond_ty, cond_u) = infer(env, ctx, cond, mode)?;
            if !def_eq(env, ctx, &cond_ty, &Term::BoolTy, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: Term::BoolTy,
                    found: cond_ty,
                });
            }
            let (then_ty, then_u) = infer(env, ctx, then_br, mode)?;
            let (else_ty, else_u) = infer(env, ctx, else_br, mode)?;
            if !def_eq(env, ctx, &then_ty, &else_ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: then_ty,
                    found: else_ty,
                });
            }
            // Linear bindings (`Usage::One`) must be consumed identically across both branches.
            let mut joined = Vec::with_capacity(n);
            for (i, entry) in ctx.iter().enumerate() {
                let ut = then_u.0[i];
                let ue = else_u.0[i];
                if entry.mult == Usage::One && ut != ue {
                    return Err(KernelError::BranchMultiplicityMismatch {
                        then_usage: then_u.0,
                        else_usage: else_u.0,
                    });
                }
                joined.push(ut.max(ue));
            }
            Ok((then_ty, cond_u.add(&UsageVec(joined))))
        }

        Term::Eq { ty, lhs, rhs } => {
            let _ = ensure_sort(env, ctx, ty)?;
            let (t_l, _) = infer(env, ctx, lhs, Usage::Zero)?;
            if !def_eq(env, ctx, &t_l, ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: (**ty).clone(),
                    found: t_l,
                });
            }
            let (t_r, _) = infer(env, ctx, rhs, Usage::Zero)?;
            if !def_eq(env, ctx, &t_r, ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: (**ty).clone(),
                    found: t_r,
                });
            }
            Ok((Term::Prop, UsageVec::zeros(n)))
        }

        Term::Refl { ty, val } => {
            let _ = ensure_sort(env, ctx, ty)?;
            let (t_v, _) = infer(env, ctx, val, Usage::Zero)?;
            if !def_eq(env, ctx, &t_v, ty, DEFAULT_FUEL)? {
                return Err(KernelError::TypeMismatch {
                    expected: (**ty).clone(),
                    found: t_v,
                });
            }
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                UsageVec::zeros(n),
            ))
        }
    }
}

/// Fuel-bounded weak head normal form reduction (never unfolds opaque globals).
pub fn whnf(env: &Env, term: &Term, fuel: usize) -> Result<Term, KernelError> {
    if fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    match term {
        Term::Global(name) => {
            if let Some(decl) = env.get(name)
                && let Some(body) = &decl.body
            {
                return whnf(env, body, fuel - 1);
            }
            Ok(term.clone())
        }
        Term::App { fun, arg } => {
            let f = whnf(env, fun, fuel - 1)?;
            if let Term::Lam { body, .. } = f {
                whnf(env, &body.subst_top(arg), fuel - 1)
            } else {
                Ok(Term::app(f, (**arg).clone()))
            }
        }
        Term::Let { val, body, .. } => whnf(env, &body.subst_top(val), fuel - 1),
        Term::LetPair { pair, body } => {
            let p = whnf(env, pair, fuel - 1)?;
            if let Term::Pair { fst, snd, .. } = p {
                // `snd` is Var(0), `fst` is Var(1).
                let b1 = body.subst_top(&snd);
                let b2 = b1.subst_top(&fst);
                whnf(env, &b2, fuel - 1)
            } else {
                Ok(Term::let_pair(p, (**body).clone()))
            }
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let c = whnf(env, cond, fuel - 1)?;
            match c {
                Term::BoolVal(true) => whnf(env, then_br, fuel - 1),
                Term::BoolVal(false) => whnf(env, else_br, fuel - 1),
                other => Ok(Term::If {
                    cond: Box::new(other),
                    then_br: then_br.clone(),
                    else_br: else_br.clone(),
                }),
            }
        }
        _ => Ok(term.clone()),
    }
}

/// Definitional equality with WHNF reduction, lambda-eta, and strict `Prop` irrelevance.
fn def_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: usize,
) -> Result<bool, KernelError> {
    if a == b {
        return Ok(true);
    }
    if fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    // Strict proof irrelevance (SProp): any two proofs of the same proposition are equal.
    if let Ok((ta, _)) = infer(env, ctx, a, Usage::Zero)
        && is_prop_type(env, ctx, &ta).unwrap_or(false)
        && let Ok((tb, _)) = infer(env, ctx, b, Usage::Zero)
        && def_eq(env, ctx, &ta, &tb, fuel - 1)?
    {
        return Ok(true);
    }

    let wa = whnf(env, a, fuel - 1)?;
    let wb = whnf(env, b, fuel - 1)?;
    if wa == wb {
        return Ok(true);
    }
    match (&wa, &wb) {
        (
            Term::Pi {
                mult: m1,
                param_ty: p1,
                body_ty: b1,
            },
            Term::Pi {
                mult: m2,
                param_ty: p2,
                body_ty: b2,
            },
        ) => {
            if m1 != m2 || !def_eq(env, ctx, p1, p2, fuel - 1)? {
                return Ok(false);
            }
            ctx.push(LocalEntry {
                mult: *m1,
                ty: (**p1).clone(),
            });
            let eq = def_eq(env, ctx, b1, b2, fuel - 1);
            ctx.pop();
            eq
        }
        (
            Term::Lam {
                mult: m1,
                param_ty: p1,
                body: b1,
            },
            Term::Lam {
                mult: m2,
                param_ty: p2,
                body: b2,
            },
        ) => {
            if m1 != m2 || !def_eq(env, ctx, p1, p2, fuel - 1)? {
                return Ok(false);
            }
            ctx.push(LocalEntry {
                mult: *m1,
                ty: (**p1).clone(),
            });
            let eq = def_eq(env, ctx, b1, b2, fuel - 1);
            ctx.pop();
            eq
        }
        // Eta expansion for functions
        (
            Term::Lam {
                mult,
                param_ty,
                body,
            },
            other,
        )
        | (
            other,
            Term::Lam {
                mult,
                param_ty,
                body,
            },
        ) => {
            ctx.push(LocalEntry {
                mult: *mult,
                ty: (**param_ty).clone(),
            });
            let applied = Term::app(other.shift(1, 0), Term::Var(0));
            let eq = def_eq(env, ctx, body, &applied, fuel - 1);
            ctx.pop();
            eq
        }
        (Term::App { fun: f1, arg: a1 }, Term::App { fun: f2, arg: a2 }) => {
            Ok(def_eq(env, ctx, f1, f2, fuel - 1)? && def_eq(env, ctx, a1, a2, fuel - 1)?)
        }
        (
            Term::Sigma {
                fst_mult: m1,
                fst_ty: f1,
                snd_ty: s1,
            },
            Term::Sigma {
                fst_mult: m2,
                fst_ty: f2,
                snd_ty: s2,
            },
        ) => {
            if m1 != m2 || !def_eq(env, ctx, f1, f2, fuel - 1)? {
                return Ok(false);
            }
            ctx.push(LocalEntry {
                mult: *m1,
                ty: (**f1).clone(),
            });
            let eq = def_eq(env, ctx, s1, s2, fuel - 1);
            ctx.pop();
            eq
        }
        (
            Term::Pair {
                fst_mult: m1,
                fst: f1,
                snd: s1,
                sigma_ty: t1,
            },
            Term::Pair {
                fst_mult: m2,
                fst: f2,
                snd: s2,
                sigma_ty: t2,
            },
        ) => Ok(m1 == m2
            && def_eq(env, ctx, t1, t2, fuel - 1)?
            && def_eq(env, ctx, f1, f2, fuel - 1)?
            && def_eq(env, ctx, s1, s2, fuel - 1)?),
        (
            Term::Eq {
                ty: t1,
                lhs: l1,
                rhs: r1,
            },
            Term::Eq {
                ty: t2,
                lhs: l2,
                rhs: r2,
            },
        ) => Ok(def_eq(env, ctx, t1, t2, fuel - 1)?
            && def_eq(env, ctx, l1, l2, fuel - 1)?
            && def_eq(env, ctx, r1, r2, fuel - 1)?),
        _ => Ok(false),
    }
}
