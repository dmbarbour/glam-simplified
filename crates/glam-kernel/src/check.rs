//! Tiny QTT dependent type, linearity, layout (`IsFlat`), second-class function,
//! and structural-recursion checker (`glam-kernel` TCB, `<= 2,500` LOC).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::prim::{ArithOp, IntKind, PrimOp};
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

/// One constructor of a user-defined inductive `data` type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorDecl {
    pub name: String,
    /// `(multiplicity, field_type)` where `field_type` may reference type params as
    /// de Bruijn `Var(params.len() - 1 - i)` (outermost = param 0).
    pub fields: Vec<(Usage, Term)>,
}

/// User-defined inductive datatype registered in `Env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveDecl {
    pub name: String,
    /// Type parameters `(mult, param_ty)` (e.g., `[(Zero, Type(0))]` for `List A`).
    pub params: Vec<(Usage, Term)>,
    pub ctors: Vec<CtorDecl>,
    /// `true` iff any constructor field recursively references `self.name`.
    pub is_recursive: bool,
}

/// Global typing environment (declarations + registered inductive datatypes).
#[derive(Clone, Debug, Default)]
pub struct Env {
    decls: BTreeMap<String, Decl>,
    inductives: BTreeMap<String, InductiveDecl>,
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

    pub fn get_inductive(&self, name: &str) -> Option<&InductiveDecl> {
        self.inductives.get(name)
    }

    /// Register an inductive datatype after enforcing:
    /// 1. Second-class runtime functions (no runtime `Pi` inside `1`/`ω` constructor fields),
    /// 2. Strict positivity (no negative recursive occurrences of `name`).
    pub fn register_inductive(
        &mut self,
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
    ) -> Result<(), KernelError> {
        let name = name.into();
        let mut is_recursive = false;
        for ctor in &ctors {
            for (mult, fty) in &ctor.fields {
                if *mult != Usage::Zero && contains_runtime_pi(self, fty) {
                    return Err(KernelError::FirstClassFunctionForbidden {
                        context: format!("inductive {}::{}", name, ctor.name),
                        ty: Box::new(fty.clone()),
                    });
                }
                if !check_strictly_positive(&name, fty, true) {
                    return Err(KernelError::NonPositiveInductive {
                        data_name: name.clone(),
                        ctor_name: ctor.name.clone(),
                    });
                }
                if mentions_data(&name, fty) {
                    is_recursive = true;
                }
            }
        }
        self.inductives.insert(
            name.clone(),
            InductiveDecl {
                name,
                params,
                ctors,
                is_recursive,
            },
        );
        Ok(())
    }
}

/// Local context entry (type + declared multiplicity).
#[derive(Clone, Debug)]
struct LocalEntry {
    mult: Usage,
    ty: Term,
}

/// Kernel typechecking, linearity, layout, second-class, and totality errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    UnboundVar(usize),
    UnknownGlobal(String),
    UnknownInductive(String),
    UnknownCtor {
        data_name: String,
        ctor_idx: usize,
    },
    UnknownField {
        field: String,
    },
    ExpectedType {
        got: Box<Term>,
    },
    ExpectedPi {
        got: Box<Term>,
    },
    ExpectedSigma {
        got: Box<Term>,
    },
    ExpectedRecord {
        got: Box<Term>,
    },
    ExpectedLazy {
        got: Box<Term>,
    },
    ExpectedInductive {
        got: Box<Term>,
    },
    ArityMismatch {
        context: String,
        expected: usize,
        found: usize,
    },
    TypeMismatch {
        expected: Box<Term>,
        found: Box<Term>,
    },
    MultiplicityViolation {
        binder_depth: usize,
        declared: Usage,
        consumed: Usage,
    },
    BranchMultiplicityMismatch {
        then_usage: Vec<Usage>,
        else_usage: Vec<Usage>,
    },
    PairMultiplicityMismatch {
        expected: Usage,
        found: Usage,
    },
    FirstClassFunctionForbidden {
        context: String,
        ty: Box<Term>,
    },
    NonPositiveInductive {
        data_name: String,
        ctor_name: String,
    },
    NonExhaustiveMatch {
        data_name: String,
        missing_ctor: usize,
    },
    NotFlatType {
        ty: Box<Term>,
    },
    NonStructuralRecursion,
    ReductionFuelExhausted,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

fn expect_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    found: &Term,
    expected: &Term,
) -> Result<(), KernelError> {
    if !def_eq(env, ctx, found, expected, DEFAULT_FUEL)? {
        return Err(KernelError::TypeMismatch {
            expected: Box::new(expected.clone()),
            found: Box::new(found.clone()),
        });
    }
    Ok(())
}

fn check_mult(binder_depth: usize, declared: Usage, consumed: Usage) -> Result<(), KernelError> {
    if !declared.allows_consumption(consumed) {
        return Err(KernelError::MultiplicityViolation {
            binder_depth,
            declared,
            consumed,
        });
    }
    Ok(())
}

/// Check that `term` has type `expected_ty` in `env` at top-level runtime usage `Usage::One`.
pub fn check(env: &Env, term: &Term, expected_ty: &Term) -> Result<(), KernelError> {
    let mut ctx = Vec::new();
    let _sort = ensure_sort(env, &mut ctx, expected_ty)?;
    let (inferred, _usages) = infer(env, &mut ctx, term, Usage::One)?;
    expect_eq(env, &mut ctx, &inferred, expected_ty)
}

/// Infer the type of a closed `term` in `env` at usage `Usage::One`.
pub fn infer_closed(env: &Env, term: &Term) -> Result<Term, KernelError> {
    let mut ctx = Vec::new();
    let (ty, _usages) = infer(env, &mut ctx, term, Usage::One)?;
    Ok(ty)
}

fn locals_to_ctx(locals: &[(Usage, Term)]) -> Vec<LocalEntry> {
    locals
        .iter()
        .map(|(m, t)| LocalEntry {
            mult: *m,
            ty: t.clone(),
        })
        .collect()
}

/// Infer the type of `term` under explicit local binder types (`locals[0]` = outermost).
pub fn infer_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
) -> Result<Term, KernelError> {
    Ok(infer(env, &mut locals_to_ctx(locals), term, Usage::Zero)?.0)
}

/// Check definitional equality of `a` and `b` under explicit local binder types.
pub fn def_eq_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    a: &Term,
    b: &Term,
) -> Result<bool, KernelError> {
    def_eq(env, &mut locals_to_ctx(locals), a, b, DEFAULT_FUEL)
}

/// Check whether `ty` is guaranteed fixed-stride unboxed (`IsFlat`) for JIT/GPGPU kernels.
pub fn is_flat_type(env: &Env, ty: &Term) -> bool {
    let mut ctx = Vec::new();
    is_flat_in_ctx(env, &mut ctx, ty, 32)
}

fn is_flat_in_ctx(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let w = whnf(env, ty, DEFAULT_FUEL).unwrap_or_else(|_| ty.clone());
    match &w {
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) => true,
        Term::RecordTy(fields) => fields.iter().all(|(_, fty)| {
            is_prop_type(env, ctx, fty).unwrap_or(false) || is_flat_in_ctx(env, ctx, fty, depth - 1)
        }),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let fst_ok = *fst_mult == Usage::Zero
                || is_prop_type(env, ctx, fst_ty).unwrap_or(false)
                || is_flat_in_ctx(env, ctx, fst_ty, depth - 1);
            ctx.push(LocalEntry {
                mult: *fst_mult,
                ty: (**fst_ty).clone(),
            });
            let snd_ok = is_prop_type(env, ctx, snd_ty).unwrap_or(false)
                || is_flat_in_ctx(env, ctx, snd_ty, depth - 1);
            ctx.pop();
            fst_ok && snd_ok
        }
        Term::ArrayTy { elem_ty, .. } => is_flat_in_ctx(env, ctx, elem_ty, depth - 1),
        Term::DataTy { name, args } => {
            let Some(decl) = env.get_inductive(name) else {
                return false;
            };
            if decl.is_recursive {
                return false;
            }
            decl.ctors.iter().all(|ctor| {
                ctor.fields.iter().all(|(m, fty)| {
                    if *m == Usage::Zero {
                        return true;
                    }
                    let inst = subst_params(fty, args);
                    is_prop_type(env, ctx, &inst).unwrap_or(false)
                        || is_flat_in_ctx(env, ctx, &inst, depth - 1)
                })
            })
        }
        _ => false,
    }
}

/// Check whether `ty` contains any escaping runtime (`1`/`ω`) function arrow `Pi`.
fn contains_runtime_pi(env: &Env, ty: &Term) -> bool {
    let w = whnf(env, ty, DEFAULT_FUEL).unwrap_or_else(|_| ty.clone());
    match &w {
        Term::Pi { body_ty, .. } => {
            // `Prop`-valued universal propositions (`∀ x, P x`) are erased (`0`) and allowed.
            !matches!(
                whnf(env, body_ty, DEFAULT_FUEL).unwrap_or_else(|_| (**body_ty).clone()),
                Term::Prop | Term::Eq { .. } | Term::IsFlat(_)
            )
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            (*fst_mult != Usage::Zero && contains_runtime_pi(env, fst_ty))
                || contains_runtime_pi(env, snd_ty)
        }
        Term::RecordTy(fields) => fields.iter().any(|(_, t)| contains_runtime_pi(env, t)),
        Term::ArrayTy { elem_ty, .. } => contains_runtime_pi(env, elem_ty),
        Term::LazyTy(inner) => contains_runtime_pi(env, inner),
        _ => false,
    }
}

fn ensure_first_order(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    context: &str,
) -> Result<(), KernelError> {
    if is_prop_type(env, ctx, ty).unwrap_or(false) {
        return Ok(());
    }
    if contains_runtime_pi(env, ty) {
        return Err(KernelError::FirstClassFunctionForbidden {
            context: context.to_string(),
            ty: Box::new(ty.clone()),
        });
    }
    Ok(())
}

fn mentions_data(target: &str, term: &Term) -> bool {
    if let Term::DataTy { name, .. } = term
        && name == target
    {
        return true;
    }
    term.try_visit_children(&mut |_, c| {
        if mentions_data(target, c) {
            Err(())
        } else {
            Ok(())
        }
    })
    .is_err()
}

fn check_strictly_positive(target: &str, term: &Term, positive: bool) -> bool {
    match term {
        Term::DataTy { name, args } => {
            (positive || name != target)
                && args
                    .iter()
                    .all(|a| check_strictly_positive(target, a, positive))
        }
        Term::Pi {
            param_ty, body_ty, ..
        } => !mentions_data(target, param_ty) && check_strictly_positive(target, body_ty, positive),
        _ => term
            .try_visit_children(&mut |_, c| {
                if check_strictly_positive(target, c, positive) {
                    Ok(())
                } else {
                    Err(())
                }
            })
            .is_ok(),
    }
}

/// Substitute inductive type parameters (`params[0]` = outermost binder, `params[k-1]` = `Var(0)`).
fn subst_params(ty: &Term, args: &[Term]) -> Term {
    let mut cur = ty.clone();
    for arg in args.iter().rev() {
        cur = cur.subst_top(arg);
    }
    cur
}

fn is_prop_type(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<bool, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let sort_whnf = whnf(env, &sort, DEFAULT_FUEL)?;
    Ok(matches!(sort_whnf, Term::Prop))
}

fn ensure_sort(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<Term, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let sort_whnf = whnf(env, &sort, DEFAULT_FUEL)?;
    match sort_whnf {
        Term::Type(u) => Ok(Term::Type(u)),
        Term::Prop => Ok(Term::Prop),
        other => Err(KernelError::ExpectedType {
            got: Box::new(other),
        }),
    }
}

fn pi_sort(param_sort: &Term, body_sort: &Term) -> Term {
    match (param_sort, body_sort) {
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

/// Verify structural termination of `Rec`: every occurrence of `rec_var` in `body`
/// must be applied directly to a variable in `subterms` (bound by `Match` on `arg_var`
/// or transitively on a subterm of `arg_var`).
fn check_structural_rec(
    term: &Term,
    rec_var: usize,
    arg_var: usize,
    subterms: &BTreeSet<usize>,
) -> Result<(), KernelError> {
    match term {
        Term::Var(i) if *i == rec_var => Err(KernelError::NonStructuralRecursion),
        Term::App { fun, arg } => {
            if let Term::Var(f) = &**fun
                && *f == rec_var
            {
                if let Term::Var(a) = &**arg
                    && subterms.contains(a)
                {
                    return Ok(());
                }
                return Err(KernelError::NonStructuralRecursion);
            }
            check_structural_rec(fun, rec_var, arg_var, subterms)?;
            check_structural_rec(arg, rec_var, arg_var, subterms)
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            check_structural_rec(scrutinee, rec_var, arg_var, subterms)?;
            check_structural_rec(ret_ty, rec_var, arg_var, subterms)?;
            let is_decreasing_scrut = matches!(
                &**scrutinee,
                Term::Var(v) if *v == arg_var || subterms.contains(v)
            );
            for arm in arms {
                let k = arm.field_count;
                let mut arm_subs: BTreeSet<usize> = subterms.iter().map(|s| s + k).collect();
                if is_decreasing_scrut {
                    for f in 0..k {
                        arm_subs.insert(f);
                    }
                }
                check_structural_rec(&arm.body, rec_var + k, arg_var + k, &arm_subs)?;
            }
            Ok(())
        }
        _ => term.try_visit_children(&mut |binders, child| {
            if binders == 0 {
                check_structural_rec(child, rec_var, arg_var, subterms)
            } else {
                let shifted: BTreeSet<usize> = subterms.iter().map(|s| s + binders).collect();
                check_structural_rec(child, rec_var + binders, arg_var + binders, &shifted)
            }
        }),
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
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy => {
            Ok((Term::Type(0), UsageVec::zeros(n)))
        }
        Term::UnitVal => Ok((Term::UnitTy, UsageVec::zeros(n))),
        Term::BoolVal(_) => Ok((Term::BoolTy, UsageVec::zeros(n))),
        Term::IntVal(k, _) => Ok((Term::IntTy(*k), UsageVec::zeros(n))),
        Term::StrVal(_) => Ok((Term::StrTy, UsageVec::zeros(n))),
        Term::BytesVal(_) => Ok((Term::BytesTy, UsageVec::zeros(n))),

        Term::Var(idx) => {
            if *idx >= n {
                return Err(KernelError::UnboundVar(*idx));
            }
            let pos = n - 1 - *idx;
            let entry = &ctx[pos];
            let ty = entry.ty.shift((*idx + 1) as isize, 0);
            let mut usages = UsageVec::zeros(n);
            usages.0[pos] = mode;
            Ok((ty, usages))
        }

        Term::Global(name) => {
            let decl = env
                .get(name)
                .ok_or_else(|| KernelError::UnknownGlobal(name.clone()))?;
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
            check_mult(n, expected_param_use, body_usages.pop_last())?;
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
                return Err(KernelError::ExpectedPi {
                    got: Box::new(fun_ty_whnf),
                });
            };
            let (arg_ty, arg_u) = infer(env, ctx, arg, mode * mult)?;
            expect_eq(env, ctx, &arg_ty, &param_ty)?;
            Ok((body_ty.subst_top(arg), fun_u.add(&arg_u)))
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
            expect_eq(env, ctx, &val_ty, ty)?;
            ctx.push(LocalEntry {
                mult: val_mode,
                ty: (**ty).clone(),
            });
            let res = infer(env, ctx, body, mode);
            ctx.pop();
            let (body_ty, mut body_u) = res?;
            check_mult(n, val_mode, body_u.pop_last())?;
            Ok((body_ty.subst_top(val), val_u.add(&body_u)))
        }

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            if *fst_mult != Usage::Zero {
                ensure_first_order(env, ctx, fst_ty, "Sigma.fst")?;
            }
            ctx.push(LocalEntry {
                mult: *fst_mult,
                ty: (**fst_ty).clone(),
            });
            let s2 = ensure_sort(env, ctx, snd_ty);
            let fo_ok = ensure_first_order(env, ctx, snd_ty, "Sigma.snd");
            ctx.pop();
            fo_ok?;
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
                return Err(KernelError::ExpectedSigma {
                    got: Box::new(sig_whnf),
                });
            };
            if *fst_mult != sig_mult {
                return Err(KernelError::PairMultiplicityMismatch {
                    expected: sig_mult,
                    found: *fst_mult,
                });
            }
            let (t1, u1) = infer(env, ctx, fst, mode * *fst_mult)?;
            expect_eq(env, ctx, &t1, &fst_ty)?;
            let expected_snd_ty = snd_ty.subst_top(fst);
            let snd_mode = sigma_snd_usage(env, ctx, mode, *fst_mult, &expected_snd_ty);
            let (t2, u2) = infer(env, ctx, snd, snd_mode)?;
            expect_eq(env, ctx, &t2, &expected_snd_ty)?;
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
                return Err(KernelError::ExpectedSigma {
                    got: Box::new(pair_ty_whnf),
                });
            };
            let fst_use = mode * fst_mult;
            ctx.push(LocalEntry {
                mult: fst_use,
                ty: *fst_ty,
            });
            let snd_use = sigma_snd_usage(env, ctx, mode, fst_mult, &snd_ty);
            ctx.push(LocalEntry {
                mult: snd_use,
                ty: *snd_ty,
            });
            let res = infer(env, ctx, body, mode);
            ctx.pop();
            ctx.pop();
            let (body_ty, mut body_u) = res?;
            check_mult(n + 1, snd_use, body_u.pop_last())?;
            check_mult(n, fst_use, body_u.pop_last())?;
            Ok((body_ty.shift(-2, 0), pair_u.add(&body_u)))
        }

        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let (cond_ty, cond_u) = infer(env, ctx, cond, mode)?;
            expect_eq(env, ctx, &cond_ty, &Term::BoolTy)?;
            let (then_ty, then_u) = infer(env, ctx, then_br, mode)?;
            let (else_ty, else_u) = infer(env, ctx, else_br, mode)?;
            expect_eq(env, ctx, &else_ty, &then_ty)?;
            let joined = join_branch_usages(ctx, &then_u, &else_u)?;
            Ok((then_ty, cond_u.add(&joined)))
        }

        Term::PrimOp {
            op: PrimOp::IntExact(k, aop),
            args,
        } => {
            if args.len() != 3 {
                return Err(KernelError::ArityMismatch {
                    context: format!("PrimOp::IntExact({k}, {aop:?})"),
                    expected: 3,
                    found: args.len(),
                });
            }
            let (t0, u0) = infer(env, ctx, &args[0], mode)?;
            expect_eq(env, ctx, &t0, &Term::IntTy(*k))?;
            let (t1, u1) = infer(env, ctx, &args[1], mode)?;
            expect_eq(env, ctx, &t1, &Term::IntTy(*k))?;
            let (t2, _) = infer(env, ctx, &args[2], Usage::Zero)?;
            let ok = Term::prim(
                PrimOp::IntArithOk(*k, *aop),
                vec![args[0].clone(), args[1].clone()],
            );
            expect_eq(
                env,
                ctx,
                &t2,
                &Term::eq(Term::BoolTy, ok, Term::BoolVal(true)),
            )?;
            Ok((Term::IntTy(*k), u0.add(&u1)))
        }

        Term::PrimOp { op, args } => {
            let (arg_tys, ret_ty) = op.signature();
            if args.len() != arg_tys.len() {
                return Err(KernelError::ArityMismatch {
                    context: format!("PrimOp::{op:?}"),
                    expected: arg_tys.len(),
                    found: args.len(),
                });
            }
            let mut total_u = UsageVec::zeros(n);
            for (arg, exp_ty) in args.iter().zip(arg_tys.iter()) {
                let (got_ty, u) = infer(env, ctx, arg, mode)?;
                expect_eq(env, ctx, &got_ty, exp_ty)?;
                total_u = total_u.add(&u);
            }
            Ok((ret_ty, total_u))
        }

        Term::RecordTy(fields) => {
            let mut max_u = 0u32;
            for (fname, fty) in fields {
                let s = ensure_sort(env, ctx, fty)?;
                ensure_first_order(env, ctx, fty, &format!("RecordTy.{fname}"))?;
                if let Term::Type(u) = s {
                    max_u = max_u.max(u);
                }
            }
            Ok((Term::Type(max_u), UsageVec::zeros(n)))
        }

        Term::RecordVal(fields) => {
            let mut total_u = UsageVec::zeros(n);
            let mut field_tys = Vec::with_capacity(fields.len());
            for (fname, fval) in fields {
                let (fty, u) = infer(env, ctx, fval, mode)?;
                ensure_first_order(env, ctx, &fty, &format!("RecordVal.{fname}"))?;
                total_u = total_u.add(&u);
                field_tys.push((fname.clone(), fty));
            }
            Ok((Term::RecordTy(field_tys), total_u))
        }

        Term::Proj { expr, field } => {
            let (rec_ty, u) = infer(env, ctx, expr, mode)?;
            let w = whnf(env, &rec_ty, DEFAULT_FUEL)?;
            let Term::RecordTy(fields) = w else {
                return Err(KernelError::ExpectedRecord { got: Box::new(w) });
            };
            let (_, fty) = fields
                .into_iter()
                .find(|(k, _)| k == field)
                .ok_or_else(|| KernelError::UnknownField {
                    field: field.clone(),
                })?;
            Ok((fty, u))
        }

        Term::ArrayTy { len, elem_ty } => {
            let (len_ty, _) = infer(env, ctx, len, Usage::Zero)?;
            expect_eq(env, ctx, &len_ty, &Term::IntTy(IntKind::U64))?;
            let s = ensure_sort(env, ctx, elem_ty)?;
            ensure_first_order(env, ctx, elem_ty, "ArrayTy.elem")?;
            Ok((s, UsageVec::zeros(n)))
        }

        Term::LazyTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            ensure_first_order(env, ctx, inner, "LazyTy")?;
            Ok((s, UsageVec::zeros(n)))
        }

        Term::LazyVal(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            ensure_first_order(env, ctx, &ty, "LazyVal")?;
            Ok((Term::lazy_ty(ty), u))
        }

        Term::Force(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            let w = whnf(env, &ty, DEFAULT_FUEL)?;
            let Term::LazyTy(inner) = w else {
                return Err(KernelError::ExpectedLazy { got: Box::new(w) });
            };
            Ok((*inner, u))
        }

        Term::IsFlat(ty) => {
            let _ = ensure_sort(env, ctx, ty)?;
            Ok((Term::Prop, UsageVec::zeros(n)))
        }

        Term::FlatProof(ty) => {
            let _ = ensure_sort(env, ctx, ty)?;
            if !is_flat_in_ctx(env, ctx, ty, 32) {
                return Err(KernelError::NotFlatType { ty: ty.clone() });
            }
            Ok((Term::is_flat((**ty).clone()), UsageVec::zeros(n)))
        }

        Term::DataTy { name, args } => {
            let decl = env
                .get_inductive(name)
                .ok_or_else(|| KernelError::UnknownInductive(name.clone()))?
                .clone();
            if args.len() != decl.params.len() {
                return Err(KernelError::ArityMismatch {
                    context: format!("DataTy::{name}"),
                    expected: decl.params.len(),
                    found: args.len(),
                });
            }
            for (arg, (_, pty)) in args.iter().zip(decl.params.iter()) {
                let (got, _) = infer(env, ctx, arg, Usage::Zero)?;
                expect_eq(env, ctx, &got, pty)?;
            }
            Ok((Term::Type(0), UsageVec::zeros(n)))
        }

        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            let decl = env
                .get_inductive(data_name)
                .ok_or_else(|| KernelError::UnknownInductive(data_name.clone()))?
                .clone();
            let ctor = decl
                .ctors
                .get(*ctor_idx)
                .ok_or_else(|| KernelError::UnknownCtor {
                    data_name: data_name.clone(),
                    ctor_idx: *ctor_idx,
                })?;
            if type_args.len() != decl.params.len() {
                return Err(KernelError::ArityMismatch {
                    context: format!("Ctor::{data_name}::{}", ctor.name),
                    expected: decl.params.len(),
                    found: type_args.len(),
                });
            }
            if fields.len() != ctor.fields.len() {
                return Err(KernelError::ArityMismatch {
                    context: format!("Ctor::{data_name}::{}", ctor.name),
                    expected: ctor.fields.len(),
                    found: fields.len(),
                });
            }
            let mut total_u = UsageVec::zeros(n);
            for (fval, (fmult, fty)) in fields.iter().zip(ctor.fields.iter()) {
                let exp_fty = subst_params(fty, type_args);
                let (got_ty, u) = infer(env, ctx, fval, mode * *fmult)?;
                expect_eq(env, ctx, &got_ty, &exp_fty)?;
                total_u = total_u.add(&u);
            }
            Ok((
                Term::DataTy {
                    name: data_name.clone(),
                    args: type_args.clone(),
                },
                total_u,
            ))
        }

        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            let _ = ensure_sort(env, ctx, ret_ty)?;
            let (scrut_ty, scrut_u) = infer(env, ctx, scrutinee, mode)?;
            let w = whnf(env, &scrut_ty, DEFAULT_FUEL)?;
            let Term::DataTy {
                name: data_name,
                args: type_args,
            } = w
            else {
                return Err(KernelError::ExpectedInductive { got: Box::new(w) });
            };
            let decl = env
                .get_inductive(&data_name)
                .ok_or_else(|| KernelError::UnknownInductive(data_name.clone()))?
                .clone();

            let mut covered = vec![false; decl.ctors.len()];
            let mut joined_arms: Option<UsageVec> = None;

            for arm in arms {
                let ctor =
                    decl.ctors
                        .get(arm.ctor_idx)
                        .ok_or_else(|| KernelError::UnknownCtor {
                            data_name: data_name.clone(),
                            ctor_idx: arm.ctor_idx,
                        })?;
                if arm.field_count != ctor.fields.len() {
                    return Err(KernelError::ArityMismatch {
                        context: format!("Match::{data_name}::{}", ctor.name),
                        expected: ctor.fields.len(),
                        found: arm.field_count,
                    });
                }
                covered[arm.ctor_idx] = true;

                let mut field_uses = Vec::with_capacity(ctor.fields.len());
                for (fmult, fty) in &ctor.fields {
                    let inst_ty = subst_params(fty, &type_args);
                    let fuse = mode * *fmult;
                    field_uses.push(fuse);
                    ctx.push(LocalEntry {
                        mult: fuse,
                        ty: inst_ty,
                    });
                }
                let res = infer(env, ctx, &arm.body, mode);
                for _ in 0..ctor.fields.len() {
                    ctx.pop();
                }
                let (arm_ty, mut arm_u) = res?;
                for &expected_use in field_uses.iter().rev() {
                    check_mult(n, expected_use, arm_u.pop_last())?;
                }
                let arm_ret_outer = arm_ty.shift(-(arm.field_count as isize), 0);
                expect_eq(env, ctx, &arm_ret_outer, ret_ty)?;

                joined_arms = Some(match joined_arms {
                    None => arm_u,
                    Some(prev) => join_branch_usages(ctx, &prev, &arm_u)?,
                });
            }

            if let Some(missing) = covered.iter().position(|c| !*c) {
                return Err(KernelError::NonExhaustiveMatch {
                    data_name,
                    missing_ctor: missing,
                });
            }
            let arms_u = joined_arms.unwrap_or_else(|| UsageVec::zeros(n));
            Ok(((**ret_ty).clone(), scrut_u.add(&arms_u)))
        }

        Term::Rec {
            mult,
            arg_ty,
            ret_ty,
            body,
        } => {
            let _ = ensure_sort(env, ctx, arg_ty)?;
            let arg_whnf = whnf(env, arg_ty, DEFAULT_FUEL)?;
            if !matches!(arg_whnf, Term::DataTy { .. }) {
                return Err(KernelError::ExpectedInductive {
                    got: Box::new(arg_whnf),
                });
            }
            let fn_ty = Term::pi(*mult, (**arg_ty).clone(), (**ret_ty).clone());
            let _ = ensure_sort(env, ctx, &fn_ty)?;

            // Enforce structural termination before typing body:
            // inside `body`, `Var(0)` = arg `x`, `Var(1)` = recursive `self_rec`.
            check_structural_rec(body, 1, 0, &BTreeSet::new())?;

            // Push `self_rec : fn_ty` (unrestricted `Many` to allow multiple recursive subterm calls)
            // then `x : arg_ty` at `mode * mult`.
            ctx.push(LocalEntry {
                mult: Usage::Many,
                ty: fn_ty.clone(),
            });
            let arg_use = mode * *mult;
            ctx.push(LocalEntry {
                mult: arg_use,
                ty: arg_ty.shift(1, 0),
            });
            let res = infer(env, ctx, body, mode).and_then(|(body_ty, mut body_u)| {
                check_mult(n + 1, arg_use, body_u.pop_last())?;
                let _rec_consumed = body_u.pop_last();
                expect_eq(env, ctx, &body_ty, &ret_ty.shift(1, 1))?;
                Ok(body_u)
            });
            ctx.pop();
            ctx.pop();
            Ok((fn_ty, res?))
        }

        Term::Eq { ty, lhs, rhs } => {
            let _ = ensure_sort(env, ctx, ty)?;
            let (t_l, _) = infer(env, ctx, lhs, Usage::Zero)?;
            expect_eq(env, ctx, &t_l, ty)?;
            let (t_r, _) = infer(env, ctx, rhs, Usage::Zero)?;
            expect_eq(env, ctx, &t_r, ty)?;
            Ok((Term::Prop, UsageVec::zeros(n)))
        }

        Term::Refl { ty, val } => {
            let _ = ensure_sort(env, ctx, ty)?;
            let (t_v, _) = infer(env, ctx, val, Usage::Zero)?;
            expect_eq(env, ctx, &t_v, ty)?;
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                UsageVec::zeros(n),
            ))
        }
    }
}

fn sigma_snd_usage(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    fst_mult: Usage,
    snd_ty: &Term,
) -> Usage {
    if is_prop_type(env, ctx, snd_ty).unwrap_or(false) {
        Usage::Zero
    } else if fst_mult == Usage::Many {
        mode * Usage::Many
    } else {
        mode
    }
}

fn join_branch_usages(
    ctx: &[LocalEntry],
    u1: &UsageVec,
    u2: &UsageVec,
) -> Result<UsageVec, KernelError> {
    let mut joined = Vec::with_capacity(ctx.len());
    for (i, entry) in ctx.iter().enumerate() {
        let a = u1.0[i];
        let b = u2.0[i];
        if entry.mult == Usage::One && a != b {
            return Err(KernelError::BranchMultiplicityMismatch {
                then_usage: u1.0.clone(),
                else_usage: u2.0.clone(),
            });
        }
        joined.push(a.max(b));
    }
    Ok(UsageVec(joined))
}

/// Fuel-bounded weak head normal form reduction (never unfolds opaque globals;
/// constant-folds `PrimOp` in `O(1)` and reduces `Match`/`Proj`/`Force`/`Rec` on constructors).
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
            match f {
                Term::Lam { body, .. } => whnf(env, &body.subst_top(arg), fuel - 1),
                Term::Rec {
                    mult,
                    arg_ty,
                    ret_ty,
                    body,
                } => {
                    let a = whnf(env, arg, fuel - 1)?;
                    if matches!(a, Term::Ctor { .. }) {
                        let rec_self = Term::Rec {
                            mult,
                            arg_ty,
                            ret_ty,
                            body: body.clone(),
                        };
                        // `Var(0)` = arg `a`, `Var(1)` = `rec_self`.
                        let b1 = body.subst_top(&a);
                        let b2 = b1.subst_top(&rec_self);
                        whnf(env, &b2, fuel - 1)
                    } else {
                        Ok(Term::app(
                            Term::Rec {
                                mult,
                                arg_ty,
                                ret_ty,
                                body,
                            },
                            a,
                        ))
                    }
                }
                other => Ok(Term::app(other, (**arg).clone())),
            }
        }
        Term::Let { val, body, .. } => whnf(env, &body.subst_top(val), fuel - 1),
        Term::LetPair { pair, body } => {
            let p = whnf(env, pair, fuel - 1)?;
            if let Term::Pair { fst, snd, .. } = p {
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
        Term::PrimOp { op, args } => {
            let mut red_args = Vec::with_capacity(args.len());
            for (i, a) in args.iter().enumerate() {
                if matches!(op, PrimOp::IntExact(_, _)) && i == 2 {
                    red_args.push(a.clone());
                } else {
                    red_args.push(whnf(env, a, fuel - 1)?);
                }
            }
            if let Some(folded) = op.eval_const(&red_args) {
                Ok(folded)
            } else {
                Ok(Term::PrimOp {
                    op: *op,
                    args: red_args,
                })
            }
        }
        Term::Proj { expr, field } => {
            let r = whnf(env, expr, fuel - 1)?;
            if let Term::RecordVal(fields) = &r
                && let Some((_, v)) = fields.iter().find(|(k, _)| k == field)
            {
                return whnf(env, v, fuel - 1);
            }
            Ok(Term::Proj {
                expr: Box::new(r),
                field: field.clone(),
            })
        }
        Term::Force(expr) => {
            let v = whnf(env, expr, fuel - 1)?;
            if let Term::LazyVal(inner) = v {
                whnf(env, &inner, fuel - 1)
            } else {
                Ok(Term::Force(Box::new(v)))
            }
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            let s = whnf(env, scrutinee, fuel - 1)?;
            if let Term::Ctor {
                ctor_idx, fields, ..
            } = &s
                && let Some(arm) = arms.iter().find(|a| a.ctor_idx == *ctor_idx)
            {
                // `Var(0)` = last field, `Var(k-1)` = first field -> substitute in reverse order.
                let mut cur = arm.body.clone();
                for f in fields.iter().rev() {
                    cur = cur.subst_top(f);
                }
                return whnf(env, &cur, fuel - 1);
            }
            Ok(Term::Match {
                scrutinee: Box::new(s),
                ret_ty: ret_ty.clone(),
                arms: arms.clone(),
            })
        }
        _ => Ok(term.clone()),
    }
}

fn def_eq_binder(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: (Usage, &Term, &Term),
    b: (Usage, &Term, &Term),
    fuel: usize,
) -> Result<bool, KernelError> {
    if a.0 != b.0 || !def_eq(env, ctx, a.1, b.1, fuel)? {
        return Ok(false);
    }
    ctx.push(LocalEntry {
        mult: a.0,
        ty: a.1.clone(),
    });
    let eq = def_eq(env, ctx, a.2, b.2, fuel);
    ctx.pop();
    eq
}

fn def_eq_slice(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &[Term],
    b: &[Term],
    fuel: usize,
) -> Result<bool, KernelError> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !def_eq(env, ctx, x, y, fuel)? {
            return Ok(false);
        }
    }
    Ok(true)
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
    if let Some(k) = abelian_kind(&wa).or_else(|| abelian_kind(&wb)) {
        return abelian_eq(env, ctx, k, &wa, &wb, fuel - 1);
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
        )
        | (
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
        )
        | (
            Term::Sigma {
                fst_mult: m1,
                fst_ty: p1,
                snd_ty: b1,
            },
            Term::Sigma {
                fst_mult: m2,
                fst_ty: p2,
                snd_ty: b2,
            },
        ) => def_eq_binder(env, ctx, (*m1, p1, b1), (*m2, p2, b2), fuel - 1),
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
        (Term::RecordTy(f1), Term::RecordTy(f2)) | (Term::RecordVal(f1), Term::RecordVal(f2)) => {
            if f1.len() != f2.len() {
                return Ok(false);
            }
            for ((k1, v1), (k2, v2)) in f1.iter().zip(f2.iter()) {
                if k1 != k2 || !def_eq(env, ctx, v1, v2, fuel - 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (
            Term::ArrayTy {
                len: l1,
                elem_ty: e1,
            },
            Term::ArrayTy {
                len: l2,
                elem_ty: e2,
            },
        ) => Ok(def_eq(env, ctx, l1, l2, fuel - 1)? && def_eq(env, ctx, e1, e2, fuel - 1)?),
        (Term::LazyTy(t1), Term::LazyTy(t2))
        | (Term::LazyVal(t1), Term::LazyVal(t2))
        | (Term::Force(t1), Term::Force(t2))
        | (Term::IsFlat(t1), Term::IsFlat(t2)) => def_eq(env, ctx, t1, t2, fuel - 1),
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 }) => {
            Ok(n1 == n2 && def_eq_slice(env, ctx, a1, a2, fuel - 1)?)
        }
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 }) => {
            Ok(o1 == o2 && def_eq_slice(env, ctx, a1, a2, fuel - 1)?)
        }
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

fn abelian_kind(t: &Term) -> Option<IntKind> {
    match t {
        Term::PrimOp {
            op: PrimOp::IntAddWrap(k) | PrimOp::IntSubWrap(k),
            args,
        } if args.len() == 2 => Some(*k),
        Term::PrimOp {
            op: PrimOp::IntExact(k, ArithOp::Add | ArithOp::Sub),
            args,
        } if args.len() == 3 => Some(*k),
        _ => None,
    }
}

fn flatten_abelian(
    env: &Env,
    k: IntKind,
    term: &Term,
    sign: u64,
    const_acc: &mut u64,
    atoms: &mut Vec<(Term, u64)>,
    fuel: usize,
) -> Result<(), KernelError> {
    if fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    match whnf(env, term, fuel)? {
        Term::IntVal(k2, v) if k2 == k => {
            *const_acc = k.normalize(const_acc.wrapping_add(sign.wrapping_mul(k.normalize(v))));
        }
        Term::PrimOp { op, args }
            if (op == PrimOp::IntAddWrap(k) && args.len() == 2)
                || (op == PrimOp::IntExact(k, ArithOp::Add) && args.len() == 3) =>
        {
            flatten_abelian(env, k, &args[0], sign, const_acc, atoms, fuel - 1)?;
            flatten_abelian(env, k, &args[1], sign, const_acc, atoms, fuel - 1)?;
        }
        Term::PrimOp { op, args }
            if (op == PrimOp::IntSubWrap(k) && args.len() == 2)
                || (op == PrimOp::IntExact(k, ArithOp::Sub) && args.len() == 3) =>
        {
            let neg = k.normalize(0u64.wrapping_sub(sign));
            flatten_abelian(env, k, &args[0], sign, const_acc, atoms, fuel - 1)?;
            flatten_abelian(env, k, &args[1], neg, const_acc, atoms, fuel - 1)?;
        }
        other => atoms.push((other, sign)),
    }
    Ok(())
}

/// Exact Abelian-group equivalence in `(ℤ / 2^w ℤ, +, -, 0)` for fixed-width `IntAdd`/`IntSub`.
fn abelian_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    k: IntKind,
    a: &Term,
    b: &Term,
    fuel: usize,
) -> Result<bool, KernelError> {
    if fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let (mut const_diff, mut atoms) = (0u64, Vec::new());
    flatten_abelian(env, k, a, 1, &mut const_diff, &mut atoms, fuel)?;
    flatten_abelian(
        env,
        k,
        b,
        k.normalize(u64::MAX),
        &mut const_diff,
        &mut atoms,
        fuel,
    )?;
    if const_diff != 0 {
        return Ok(false);
    }
    let mut merged: Vec<(Term, u64)> = Vec::new();
    for (atom, coeff) in atoms {
        if let Some((_, tot)) = merged
            .iter_mut()
            .find(|(rep, _)| def_eq(env, ctx, rep, &atom, fuel - 1).unwrap_or(false))
        {
            *tot = k.normalize(tot.wrapping_add(coeff));
        } else {
            merged.push((atom, k.normalize(coeff)));
        }
    }
    Ok(merged.iter().all(|(_, c)| *c == 0))
}
