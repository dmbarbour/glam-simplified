//! Tiny QTT dependent type, linearity, layout (`IsFlat`), second-class function,
//! and structural-recursion checker (`glam-kernel` TCB, `<= 2,500` LOC).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::prim::{ArithOp, IntKind, PrimOp};
use crate::term::Term;
use crate::usage::{ResourceMode, Usage, UsageVec};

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
    /// Substructural resource discipline (`UNRESTRICTED`, `LINEAR`, `UNIQUE`, or both).
    pub mode: ResourceMode,
    /// Universe level `u` such that `DataTy(name, args) : Type(u)`.
    pub level: u32,
    /// For each parameter `i`, `true` iff every constructor uses param `i` strictly positively.
    pub param_strictly_positive: Vec<bool>,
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
    pub fn register_inductive(
        &mut self,
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
    ) -> Result<(), KernelError> {
        self.register_inductive_with_mode(name, params, ctors, ResourceMode::UNRESTRICTED)
    }

    pub fn copy_inductives_from(&mut self, other: &Env) {
        self.inductives = other.inductives.clone();
    }

    /// Register an inductive datatype with explicit `ResourceMode` (`UNRESTRICTED`/`LINEAR`/`UNIQUE`),
    /// enforcing second-class function/borrow prohibition, strict positivity, and substructural rules.
    pub fn register_inductive_with_mode(
        &mut self,
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
        mode: ResourceMode,
    ) -> Result<(), KernelError> {
        self.register_inductive_group(vec![(name.into(), params, ctors, mode)])
            .map_err(|(_, e)| e)
    }

    /// Atomically register a group of (possibly mutually recursive) inductive datatypes,
    /// computing exact universe levels, `ResourceMode` propagation, parameter strict positivity,
    /// and checking strict positivity across every mutual-recursion SCC.
    pub fn register_inductive_group(
        &mut self,
        group: Vec<(String, Vec<(Usage, Term)>, Vec<CtorDecl>, ResourceMode)>,
    ) -> Result<(), (String, KernelError)> {
        if group.is_empty() {
            return Ok(());
        }
        let mut prevs: Vec<(String, Option<InductiveDecl>)> = Vec::with_capacity(group.len());
        for (name, params, _, mode) in &group {
            let old = self.inductives.insert(
                name.clone(),
                InductiveDecl {
                    name: name.clone(),
                    params: params.clone(),
                    ctors: Vec::new(),
                    is_recursive: false,
                    mode: *mode,
                    level: 0,
                    param_strictly_positive: vec![true; params.len()],
                },
            );
            prevs.push((name.clone(), old));
        }
        let res = (|| -> Result<Vec<InductiveDecl>, (String, KernelError)> {
            let mut ctxs: Vec<Vec<LocalEntry>> = Vec::with_capacity(group.len());
            for (name, params, _, _) in &group {
                let mut ctx = Vec::with_capacity(params.len());
                for (pmult, pty) in params {
                    ensure_sort(self, &mut ctx, pty).map_err(|e| (name.clone(), e))?;
                    ctx.push(LocalEntry {
                        mult: *pmult,
                        ty: pty.clone(),
                    });
                }
                ctxs.push(ctx);
            }
            // Validate all constructor field types & first-order rules.
            for ((name, _, ctors, _), ctx) in group.iter().zip(ctxs.iter_mut()) {
                for ctor in ctors {
                    for (mult, fty) in &ctor.fields {
                        ensure_sort(self, ctx, fty).map_err(|e| (name.clone(), e))?;
                        if *mult != Usage::Zero {
                            check_first_order_raw(
                                self,
                                fty,
                                &format!("inductive {}::{}", name, ctor.name),
                            )
                            .map_err(|e| (name.clone(), e))?;
                        }
                    }
                }
            }
            // Monotone fixpoint over mode, level, and param_strictly_positive.
            let mut modes: Vec<ResourceMode> = group.iter().map(|g| g.3).collect();
            let mut levels: Vec<u32> = vec![0; group.len()];
            let mut psp: Vec<Vec<bool>> = group.iter().map(|g| vec![true; g.1.len()]).collect();
            for _ in 0..=group.len() + 1 {
                let mut changed = false;
                for (idx, (name, params, ctors, decl_mode)) in group.iter().enumerate() {
                    let mut eff_mode = modes[idx];
                    let mut lvl = levels[idx];
                    for ctor in ctors {
                        for (mult, fty) in &ctor.fields {
                            if let Term::Type(u) = ensure_sort(self, &mut ctxs[idx], fty)
                                .map_err(|e| (name.clone(), e))?
                            {
                                lvl = lvl.max(u);
                            }
                            if *mult != Usage::Zero {
                                ensure_binding_mult(self, *mult, fty)
                                    .map_err(|e| (name.clone(), e))?;
                                let fm = type_resource_mode(self, fty);
                                if !decl_mode.is_substructural() && fm.is_substructural() {
                                    return Err((
                                        name.clone(),
                                        KernelError::SubstructuralRequiresLinearUsage(
                                            fty.clone().into(),
                                        ),
                                    ));
                                }
                                eff_mode = eff_mode.join(fm);
                            }
                        }
                    }
                    let new_psp: Vec<bool> = (0..params.len())
                        .map(|i| {
                            let t = PosTarget::Param(params.len() - 1 - i);
                            ctors.iter().flat_map(|c| &c.fields).all(|(_, fty)| {
                                strictly_positive(self, name, params.len(), &t, fty, true, 32)
                            })
                        })
                        .collect();
                    if eff_mode != modes[idx] || lvl != levels[idx] || new_psp != psp[idx] {
                        modes[idx] = eff_mode;
                        levels[idx] = lvl;
                        psp[idx] = new_psp;
                        changed = true;
                    }
                    if let Some(d) = self.inductives.get_mut(name) {
                        d.mode = modes[idx];
                        d.level = levels[idx];
                        d.param_strictly_positive = psp[idx].clone();
                        d.ctors = ctors.clone();
                    }
                }
                if !changed {
                    break;
                }
            }
            // Compute mutual reachability matrix among group members.
            let g_len = group.len();
            let mut reach = vec![vec![false; g_len]; g_len];
            for (i, (_, _, ctors, _)) in group.iter().enumerate() {
                for (j, (other_name, _, _, _)) in group.iter().enumerate() {
                    let target = PosTarget::Data(other_name);
                    if ctors
                        .iter()
                        .flat_map(|c| &c.fields)
                        .any(|(_, fty)| mentions_target(self, &target, fty, 32))
                    {
                        reach[i][j] = true;
                    }
                }
            }
            for k in 0..g_len {
                for i in 0..g_len {
                    if reach[i][k] {
                        for j in 0..g_len {
                            if reach[k][j] {
                                reach[i][j] = true;
                            }
                        }
                    }
                }
            }
            // Enforce strict positivity for every target in the same SCC (including self).
            for (i, (name, params, ctors, _)) in group.iter().enumerate() {
                for (j, (tname, _, _, _)) in group.iter().enumerate() {
                    if i == j || (reach[i][j] && reach[j][i]) {
                        let target = PosTarget::Data(tname);
                        for ctor in ctors {
                            for (_, fty) in &ctor.fields {
                                if !strictly_positive(
                                    self,
                                    name,
                                    params.len(),
                                    &target,
                                    fty,
                                    true,
                                    32,
                                ) {
                                    return Err((
                                        name.clone(),
                                        KernelError::NonPositiveInductive(
                                            name.clone(),
                                            ctor.name.clone(),
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            Ok(group
                .into_iter()
                .enumerate()
                .map(|(i, (name, params, ctors, _))| InductiveDecl {
                    name,
                    params,
                    ctors,
                    is_recursive: reach[i][i],
                    mode: modes[i],
                    level: levels[i],
                    param_strictly_positive: psp[i].clone(),
                })
                .collect())
        })();
        match res {
            Ok(decls) => {
                for d in decls {
                    self.inductives.insert(d.name.clone(), d);
                }
                Ok(())
            }
            Err(e) => {
                for (name, old) in prevs.into_iter().rev() {
                    match old {
                        Some(d) => {
                            self.inductives.insert(name, d);
                        }
                        None => {
                            self.inductives.remove(&name);
                        }
                    }
                }
                Err(e)
            }
        }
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
    UnknownCtor(String, usize),
    UnknownField(String),
    ExpectedType(Box<Term>),
    ExpectedPi(Box<Term>),
    ExpectedSigma(Box<Term>),
    ExpectedRecord(Box<Term>),
    ExpectedLazy(Box<Term>),
    ExpectedInductive(Box<Term>),
    ArityMismatch(String, usize, usize),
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
    PairMultiplicityMismatch(Usage, Usage),
    FirstClassFunctionForbidden(String, Box<Term>),
    SecondClassBorrowEscaped(String, Box<Term>),
    SubstructuralRequiresLinearUsage(Box<Term>),
    UniqueCapturedInSpeculation(usize),
    NonPositiveInductive(String, String),
    NonExhaustiveMatch(String, usize),
    NotFlatType(Box<Term>),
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

fn expect_sigma(env: &Env, ty: &Term) -> Result<(Usage, Box<Term>, Box<Term>), KernelError> {
    match whnf(env, ty, DEFAULT_FUEL)? {
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Ok((fst_mult, fst_ty, snd_ty)),
        w => Err(KernelError::ExpectedSigma(Box::new(w))),
    }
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

pub fn check(env: &Env, term: &Term, expected_ty: &Term) -> Result<(), KernelError> {
    let mut ctx = Vec::new();
    let mode = if matches!(ensure_sort(env, &mut ctx, expected_ty)?, Term::Prop) {
        Usage::Zero
    } else {
        Usage::One
    };
    let (inferred, _) = infer(env, &mut ctx, term, mode)?;
    expect_eq(env, &mut ctx, &inferred, expected_ty)
}

pub fn infer_closed(env: &Env, term: &Term) -> Result<Term, KernelError> {
    Ok(infer(env, &mut Vec::new(), term, Usage::One)?.0)
}

pub fn infer_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
) -> Result<Term, KernelError> {
    let mut ctx = locals
        .iter()
        .map(|(m, t)| LocalEntry {
            mult: *m,
            ty: t.clone(),
        })
        .collect();
    Ok(infer(env, &mut ctx, term, Usage::Zero)?.0)
}

pub fn def_eq_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    a: &Term,
    b: &Term,
) -> Result<bool, KernelError> {
    let mut ctx = locals
        .iter()
        .map(|(m, t)| LocalEntry {
            mult: *m,
            ty: t.clone(),
        })
        .collect();
    def_eq(env, &mut ctx, a, b, DEFAULT_FUEL)
}

pub fn is_flat_type(env: &Env, ty: &Term) -> bool {
    is_flat_in_ctx(env, &mut Vec::new(), ty, 32)
}

fn whnf_or(env: &Env, ty: &Term) -> Term {
    whnf(env, ty, DEFAULT_FUEL).unwrap_or_else(|_| ty.clone())
}

fn is_flat_in_ctx(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let ok = |ctx: &mut Vec<LocalEntry>, t: &Term| {
        is_prop(env, ctx, t) || is_flat_in_ctx(env, ctx, t, depth - 1)
    };
    match whnf_or(env, ty) {
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) => true,
        Term::RecordTy(fields) => fields.iter().all(|(_, fty)| ok(ctx, fty)),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            (fst_mult == Usage::Zero || ok(ctx, &fst_ty))
                && with_local(ctx, fst_mult, *fst_ty, |ctx| ok(ctx, &snd_ty))
        }
        Term::ArrayTy { elem_ty, .. } => is_flat_in_ctx(env, ctx, &elem_ty, depth - 1),
        Term::DataTy { name, args } => env.get_inductive(&name).is_some_and(|decl| {
            !decl.is_recursive
                && decl
                    .ctors
                    .iter()
                    .flat_map(|c| &c.fields)
                    .all(|(m, fty)| *m == Usage::Zero || ok(ctx, &subst_params(fty, &args)))
        }),
        _ => false,
    }
}

fn is_prop_pi_body(env: &Env, ty: &Term) -> bool {
    match whnf_or(env, ty) {
        Term::Eq { .. } | Term::IsFlat(_) => true,
        Term::Pi { body_ty, .. } => is_prop_pi_body(env, &body_ty),
        _ => false,
    }
}

fn check_unique_fields(fields: &[(String, Term)]) -> Result<(), KernelError> {
    let mut seen = BTreeSet::new();
    for (k, _) in fields {
        if !seen.insert(k.as_str()) {
            return Err(KernelError::UnknownField(format!("duplicate field {k}")));
        }
    }
    Ok(())
}

fn type_has(env: &Env, ty: &Term, pi: bool, bor: bool) -> bool {
    match whnf_or(env, ty) {
        Term::BorrowTy(_) => bor,
        Term::Pi {
            param_ty, body_ty, ..
        } => {
            (pi && !is_prop_pi_body(env, &body_ty))
                || (bor
                    && (type_has(env, &param_ty, false, true)
                        || type_has(env, &body_ty, false, true)))
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            ((bor || fst_mult != Usage::Zero) && type_has(env, &fst_ty, pi, bor))
                || type_has(env, &snd_ty, pi, bor)
        }
        Term::RecordTy(fs) => fs.iter().any(|(_, t)| type_has(env, t, pi, bor)),
        Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => type_has(env, &elem_ty, pi, bor),
        Term::DataTy { args, .. } if bor => args.iter().any(|a| type_has(env, a, false, true)),
        _ => false,
    }
}

fn contains_borrow_ty(env: &Env, ty: &Term) -> bool {
    type_has(env, ty, false, true)
}

fn borrow_field_ty(env: &Env, is_borrowed: bool, ty: Term) -> Term {
    if is_borrowed && !type_props(env, &ty, 16).1 {
        Term::borrow_ty(ty)
    } else {
        ty
    }
}

fn with_local<R>(
    ctx: &mut Vec<LocalEntry>,
    mult: Usage,
    ty: Term,
    f: impl FnOnce(&mut Vec<LocalEntry>) -> R,
) -> R {
    ctx.push(LocalEntry { mult, ty });
    let r = f(ctx);
    ctx.pop();
    r
}

fn check_expr(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    expected: &Term,
    mode: Usage,
) -> Result<UsageVec, KernelError> {
    let (ty, u) = infer(env, ctx, term, mode)?;
    expect_eq(env, ctx, &ty, expected)?;
    Ok(u)
}

fn type_props(env: &Env, ty: &Term, depth: usize) -> (ResourceMode, bool, bool) {
    type_props_rec(env, ty, depth, &mut Vec::new())
}

/// Unified `(ResourceMode, is_concrete_copyable, maybe_unique)` structural analysis of `ty`.
/// Fails closed at `depth == 0` (`LINEAR | UNIQUE`, non-copyable, `maybe_unique = true`),
/// breaks exact cycles `(name, args)` for mutual inductives (e.g. `Expr <-> Mem`), and
/// marks unknown `Var` / opaque `Global` / `Pi` non-copyable & `maybe_unique = true`.
fn type_props_rec(
    env: &Env,
    ty: &Term,
    depth: usize,
    visiting: &mut Vec<(String, Vec<Term>)>,
) -> (ResourceMode, bool, bool) {
    let fail_closed = (ResourceMode::LINEAR.join(ResourceMode::UNIQUE), false, true);
    if depth == 0 {
        return fail_closed;
    }
    match whnf_or(env, ty) {
        Term::UnitTy
        | Term::BoolTy
        | Term::IntTy(_)
        | Term::StrTy
        | Term::BytesTy
        | Term::BorrowTy(_)
        | Term::Prop
        | Term::Eq { .. }
        | Term::IsFlat(_) => (ResourceMode::UNRESTRICTED, true, false),
        Term::RecordTy(fs) => fs.iter().fold(
            (ResourceMode::UNRESTRICTED, true, false),
            |(m, c, u), (_, f)| {
                let (fm, fc, fu) = type_props_rec(env, f, depth - 1, visiting);
                (m.join(fm), c && fc, u || fu)
            },
        ),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            if fst_mult == Usage::Zero
                && matches!(whnf_or(env, &fst_ty), Term::Type(_))
                && mentions_var(0, &snd_ty)
            {
                return fail_closed;
            }
            let (fm, fc, fu) = if fst_mult == Usage::Zero {
                (ResourceMode::UNRESTRICTED, true, false)
            } else {
                type_props_rec(env, &fst_ty, depth - 1, visiting)
            };
            let (sm, sc, su) = type_props_rec(env, &snd_ty, depth - 1, visiting);
            (fm.join(sm), fc && sc, fu || su)
        }
        Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
            type_props_rec(env, &elem_ty, depth - 1, visiting)
        }
        Term::DataTy { name, args } => {
            if visiting.iter().any(|(n, a)| n == &name && a == &args) {
                return (ResourceMode::UNRESTRICTED, true, false);
            }
            let Some(d) = env.get_inductive(&name) else {
                return fail_closed;
            };
            visiting.push((name.clone(), args.clone()));
            let (mut eff_m, mut copyable, mut maybe_u) =
                (d.mode, !d.mode.is_substructural(), d.mode.is_unique());
            for (m, f) in d.ctors.iter().flat_map(|c| &c.fields) {
                if *m == Usage::Zero {
                    continue;
                }
                let inst = subst_params(f, &args);
                let (fm, fc, fu) = type_props_rec(env, &inst, depth - 1, visiting);
                eff_m = eff_m.join(fm);
                copyable = copyable && fc;
                maybe_u = maybe_u || fu;
            }
            visiting.pop();
            (
                eff_m,
                !eff_m.is_substructural() && copyable,
                eff_m.is_unique() || maybe_u,
            )
        }
        _ => (ResourceMode::UNRESTRICTED, false, true),
    }
}

pub fn type_resource_mode(env: &Env, ty: &Term) -> ResourceMode {
    type_props(env, ty, 16).0
}

fn ind<'a>(env: &'a Env, n: &str) -> Result<&'a InductiveDecl, KernelError> {
    env.get_inductive(n)
        .ok_or_else(|| KernelError::UnknownInductive(n.into()))
}

fn ctor(d: &InductiveDecl, i: usize) -> Result<&CtorDecl, KernelError> {
    d.ctors
        .get(i)
        .ok_or_else(|| KernelError::UnknownCtor(d.name.clone(), i))
}

fn check_arity(ctx: impl Into<String>, exp: usize, found: usize) -> Result<(), KernelError> {
    (found == exp)
        .then_some(())
        .ok_or_else(|| KernelError::ArityMismatch(ctx.into(), exp, found))
}

fn unwrap_borrow(env: &Env, ty: &Term) -> Result<(bool, Term), KernelError> {
    match whnf(env, ty, DEFAULT_FUEL)? {
        Term::BorrowTy(b) => Ok((true, whnf(env, &b, DEFAULT_FUEL)?)),
        other => Ok((false, other)),
    }
}

fn cbv_mode(env: &Env, mode: Usage, mult: Usage, ty: &Term) -> Usage {
    if mult == Usage::Zero {
        Usage::Zero
    } else if mult == Usage::Many && type_props(env, ty, 16).1 {
        mode
    } else {
        mode * mult
    }
}

fn ensure_binding_mult(env: &Env, mult: Usage, ty: &Term) -> Result<(), KernelError> {
    if mult == Usage::Many && type_resource_mode(env, ty).is_substructural() {
        return Err(KernelError::SubstructuralRequiresLinearUsage(
            ty.clone().into(),
        ));
    }
    Ok(())
}

fn has_escaping_borrow_return(env: &Env, ty: &Term) -> bool {
    match whnf_or(env, ty) {
        Term::Pi { body_ty, .. } => has_escaping_borrow_return(env, &body_ty),
        w => contains_borrow_ty(env, &w),
    }
}

fn term_any(term: &Term, depth: usize, pred: &mut impl FnMut(usize, &Term) -> bool) -> bool {
    pred(depth, term)
        || term
            .try_visit_children(&mut |d, c| (!term_any(c, depth + d, pred)).then_some(()).ok_or(()))
            .is_err()
}

fn mentions_var(target: usize, term: &Term) -> bool {
    term_any(
        term,
        0,
        &mut |d, t| matches!(t, Term::Var(i) if *i == target + d),
    )
}

fn check_borrow_escape(cond: bool, ctx: &str, ty: &Term) -> Result<(), KernelError> {
    (!cond)
        .then_some(())
        .ok_or_else(|| KernelError::SecondClassBorrowEscaped(ctx.into(), ty.clone().into()))
}

fn check_first_order_raw(env: &Env, ty: &Term, ctx: &str) -> Result<(), KernelError> {
    check_borrow_escape(contains_borrow_ty(env, ty), ctx, ty)?;
    (!type_has(env, ty, true, false))
        .then_some(())
        .ok_or_else(|| KernelError::FirstClassFunctionForbidden(ctx.into(), ty.clone().into()))
}

fn ensure_first_order(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    label: &str,
) -> Result<(), KernelError> {
    if is_prop(env, ctx, ty) {
        Ok(())
    } else {
        check_first_order_raw(env, ty, label)
    }
}

fn pop_type(ty: &Term, k: usize) -> Result<Term, KernelError> {
    if k == 0 {
        return Ok(ty.clone());
    }
    if term_any(
        ty,
        0,
        &mut |d, t| matches!(t, Term::Var(i) if i.checked_sub(d).is_some_and(|r| r < k)),
    ) {
        return Err(KernelError::UnboundVar(0));
    }
    let dk = isize::try_from(k).map_err(|_| KernelError::UnboundVar(0))?;
    Ok(ty.shift(-dk, 0))
}

#[derive(Clone, Copy)]
enum PosTarget<'a> {
    Data(&'a str),
    Param(usize),
}

impl<'a> PosTarget<'a> {
    fn shift(self, d: usize) -> Self {
        match self {
            PosTarget::Data(n) => PosTarget::Data(n),
            PosTarget::Param(p) => PosTarget::Param(p.saturating_add(d)),
        }
    }
}

fn mentions_target(env: &Env, target: &PosTarget<'_>, term: &Term, depth: usize) -> bool {
    if depth == 0 {
        return true;
    }
    let w = whnf_or(env, term);
    match (&w, target) {
        (Term::DataTy { name, .. }, PosTarget::Data(t)) if name == t => true,
        (Term::Var(i), PosTarget::Param(p)) if i == p => true,
        _ => w
            .try_visit_children(&mut |d, c| {
                (!mentions_target(env, &target.shift(d), c, depth - 1))
                    .then_some(())
                    .ok_or(())
            })
            .is_err(),
    }
}

fn strictly_positive(
    env: &Env,
    self_name: &str,
    self_params: usize,
    target: &PosTarget<'_>,
    term: &Term,
    pos: bool,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    let w = whnf_or(env, term);
    match w {
        Term::Var(i) => !matches!(target, PosTarget::Param(p) if *p == i) || pos,
        Term::DataTy { name, args } if name == self_name => match target {
            PosTarget::Data(_) => {
                pos && args
                    .iter()
                    .all(|a| !mentions_target(env, target, a, depth - 1))
            }
            PosTarget::Param(_) => {
                let uniform = args.len() == self_params
                    && args
                        .iter()
                        .enumerate()
                        .all(|(i, a)| matches!(a, Term::Var(v) if *v == self_params - 1 - i));
                if uniform {
                    pos
                } else {
                    args.iter()
                        .all(|a| !mentions_target(env, target, a, depth - 1))
                }
            }
        },
        Term::DataTy { name, args } => env.get_inductive(&name).is_some_and(|decl| {
            args.len() == decl.param_strictly_positive.len()
                && args
                    .iter()
                    .zip(&decl.param_strictly_positive)
                    .all(|(a, &sp)| {
                        if sp {
                            strictly_positive(
                                env,
                                self_name,
                                self_params,
                                target,
                                a,
                                pos,
                                depth - 1,
                            )
                        } else {
                            !mentions_target(env, target, a, depth - 1)
                        }
                    })
        }),
        Term::Pi {
            param_ty, body_ty, ..
        } => {
            !mentions_target(env, target, &param_ty, depth - 1)
                && strictly_positive(
                    env,
                    self_name,
                    self_params,
                    &target.shift(1),
                    &body_ty,
                    pos,
                    depth - 1,
                )
        }
        Term::App { fun, arg } => {
            !mentions_target(env, target, &arg, depth - 1)
                && strictly_positive(env, self_name, self_params, target, &fun, pos, depth - 1)
        }
        _ => w
            .try_visit_children(&mut |d, c| {
                strictly_positive(
                    env,
                    self_name,
                    self_params,
                    &target.shift(d),
                    c,
                    pos,
                    depth - 1,
                )
                .then_some(())
                .ok_or(())
            })
            .is_ok(),
    }
}

fn subst_params(ty: &Term, args: &[Term]) -> Term {
    let k = args.len();
    args.iter()
        .rev()
        .enumerate()
        .fold(ty.clone(), |cur, (i, arg)| {
            cur.subst_top(&arg.shift((k - 1 - i) as isize, 0))
        })
}

fn is_prop(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> bool {
    matches!(ensure_sort(env, ctx, ty), Ok(Term::Prop))
}

fn ensure_sort(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<Term, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    match whnf(env, &sort, DEFAULT_FUEL)? {
        s @ (Term::Type(_) | Term::Prop) => Ok(s),
        other => Err(KernelError::ExpectedType(Box::new(other))),
    }
}

fn dep_sort(s1: &Term, s2: &Term, impredicative_right: bool) -> Term {
    match (s1, s2) {
        (_, Term::Prop) if impredicative_right => Term::Prop,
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
        Term::App { fun, arg } if matches!(&**fun, Term::Var(f) if *f == rec_var) => {
            if matches!(&**arg, Term::Var(a) if subterms.contains(a)) {
                Ok(())
            } else {
                Err(KernelError::NonStructuralRecursion)
            }
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            check_structural_rec(scrutinee, rec_var, arg_var, subterms)?;
            check_structural_rec(ret_ty, rec_var, arg_var, subterms)?;
            let dec = matches!(&**scrutinee, Term::Var(v) if *v == arg_var || subterms.contains(v));
            for arm in arms {
                let k = arm.field_count;
                let nr = rec_var
                    .checked_add(k)
                    .ok_or(KernelError::NonStructuralRecursion)?;
                let na = arg_var
                    .checked_add(k)
                    .ok_or(KernelError::NonStructuralRecursion)?;
                let mut subs = BTreeSet::new();
                for &s in subterms {
                    subs.insert(
                        s.checked_add(k)
                            .ok_or(KernelError::NonStructuralRecursion)?,
                    );
                }
                if dec {
                    subs.extend(0..k);
                }
                check_structural_rec(&arm.body, nr, na, &subs)?;
            }
            Ok(())
        }
        _ => term.try_visit_children(&mut |d, c| {
            let nr = rec_var
                .checked_add(d)
                .ok_or(KernelError::NonStructuralRecursion)?;
            let na = arg_var
                .checked_add(d)
                .ok_or(KernelError::NonStructuralRecursion)?;
            let shifted: BTreeSet<usize> = if d == 0 {
                BTreeSet::new()
            } else {
                subterms
                    .iter()
                    .map(|&s| s.checked_add(d).ok_or(KernelError::NonStructuralRecursion))
                    .collect::<Result<_, _>>()?
            };
            check_structural_rec(c, nr, na, if d == 0 { subterms } else { &shifted })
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
    let z = || UsageVec::zeros(n);
    match term {
        Term::Type(u) => Ok((
            Term::Type(
                u.checked_add(1)
                    .ok_or(KernelError::ReductionFuelExhausted)?,
            ),
            z(),
        )),
        Term::Prop | Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy => {
            Ok((Term::Type(0), z()))
        }
        Term::UnitVal => Ok((Term::UnitTy, z())),
        Term::BoolVal(_) => Ok((Term::BoolTy, z())),
        Term::IntVal(k, _) => Ok((Term::IntTy(*k), z())),
        Term::StrVal(_) => Ok((Term::StrTy, z())),
        Term::BytesVal(_) => Ok((Term::BytesTy, z())),

        Term::Var(idx) => {
            let shift = idx.checked_add(1).ok_or(KernelError::UnboundVar(*idx))?;
            let pos = n.checked_sub(shift).ok_or(KernelError::UnboundVar(*idx))?;
            let sd = isize::try_from(shift).map_err(|_| KernelError::UnboundVar(*idx))?;
            let mut u = z();
            u.0[pos] = mode;
            Ok((ctx[pos].ty.shift(sd, 0), u))
        }

        Term::Global(name) => {
            let d = env
                .get(name)
                .ok_or_else(|| KernelError::UnknownGlobal(name.clone()))?;
            Ok((d.ty.clone(), z()))
        }

        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(env, *mult, param_ty)?;
            let s2 = with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                ensure_sort(env, ctx, body_ty)
            })?;
            check_borrow_escape(
                has_escaping_borrow_return(env, body_ty),
                "Pi.return",
                body_ty,
            )?;
            Ok((dep_sort(&s1, &s2, true), z()))
        }

        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            let _ = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(env, *mult, param_ty)?;
            let exp = mode * *mult;
            let (body_ty, mut body_u) = with_local(ctx, exp, (**param_ty).clone(), |ctx| {
                infer(env, ctx, body, mode)
            })?;
            check_mult(n, exp, body_u.pop_last())?;
            check_borrow_escape(
                has_escaping_borrow_return(env, &body_ty),
                "Lam.return",
                &body_ty,
            )?;
            Ok((Term::pi(*mult, (**param_ty).clone(), body_ty), body_u))
        }

        Term::App { fun, arg } => {
            let (fun_ty, fun_u) = infer(env, ctx, fun, mode)?;
            let w = whnf(env, &fun_ty, DEFAULT_FUEL)?;
            let Term::Pi {
                mult,
                param_ty,
                body_ty,
            } = w
            else {
                return Err(KernelError::ExpectedPi(Box::new(w)));
            };
            ensure_binding_mult(env, mult, &param_ty)?;
            if matches!(whnf_or(env, &param_ty), Term::Type(_)) && !is_prop(env, ctx, arg) {
                check_first_order_raw(env, arg, "TypeArg")?;
            }
            let arg_u = check_expr(
                env,
                ctx,
                arg,
                &param_ty,
                cbv_mode(env, mode, mult, &param_ty),
            )?;
            Ok((body_ty.subst_top(arg), fun_u.add(&arg_u)))
        }

        Term::Let {
            mult,
            ty,
            val,
            body,
        } => {
            let _ = ensure_sort(env, ctx, ty)?;
            ensure_binding_mult(env, *mult, ty)?;
            let bind_mode = mode * *mult;
            let val_u = check_expr(env, ctx, val, ty, cbv_mode(env, mode, *mult, ty))?;
            let (body_ty, mut body_u) = with_local(ctx, bind_mode, (**ty).clone(), |ctx| {
                infer(env, ctx, body, mode)
            })?;
            check_mult(n, bind_mode, body_u.pop_last())?;
            Ok((body_ty.subst_top(val), val_u.add(&body_u)))
        }

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            ensure_binding_mult(env, *fst_mult, fst_ty)?;
            if *fst_mult != Usage::Zero && s1 != Term::Prop {
                check_first_order_raw(env, fst_ty, "Sigma.fst")?;
            }
            let s2 = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                if s2 != Term::Prop {
                    check_first_order_raw(env, snd_ty, "Sigma.snd")?;
                }
                Ok(s2)
            })?;
            Ok((dep_sort(&s1, &s2, false), z()))
        }

        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => {
            let _ = ensure_sort(env, ctx, sigma_ty)?;
            let (sig_mult, fst_ty, snd_ty) = expect_sigma(env, sigma_ty)?;
            if *fst_mult != sig_mult {
                return Err(KernelError::PairMultiplicityMismatch(sig_mult, *fst_mult));
            }
            if *fst_mult == Usage::Zero
                && matches!(whnf_or(env, &fst_ty), Term::Type(_))
                && !is_prop(env, ctx, fst)
            {
                check_first_order_raw(env, fst, "Sigma.TypeArg")?;
            }
            let u1 = check_expr(
                env,
                ctx,
                fst,
                &fst_ty,
                cbv_mode(env, mode, *fst_mult, &fst_ty),
            )?;
            let exp_snd = snd_ty.subst_top(fst);
            let sm = sigma_snd_usage(env, ctx, Usage::One, *fst_mult, &exp_snd, true);
            let u2 = check_expr(env, ctx, snd, &exp_snd, cbv_mode(env, mode, sm, &exp_snd))?;
            Ok(((**sigma_ty).clone(), u1.add(&u2)))
        }

        Term::LetPair { pair, body } => {
            let (pair_ty, pair_u) = infer(env, ctx, pair, mode)?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &pair_ty)?;
            let fst_use = mode * fst_mult;
            let pair_uses_lin = ctx
                .iter()
                .enumerate()
                .any(|(i, e)| e.mult == Usage::One && pair_u.0[i] != Usage::Zero);
            let (body_ty, mut body_u, snd_use) = with_local(ctx, fst_use, *fst_ty, |ctx| {
                let su = sigma_snd_usage(env, ctx, mode, fst_mult, &snd_ty, pair_uses_lin);
                with_local(ctx, su, *snd_ty, |ctx| infer(env, ctx, body, mode))
                    .map(|(bt, bu)| (bt, bu, su))
            })?;
            check_mult(n + 1, snd_use, body_u.pop_last())?;
            check_mult(n, fst_use, body_u.pop_last())?;
            Ok((pop_type(&body_ty, 2)?, pair_u.add(&body_u)))
        }

        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let cond_u = check_expr(env, ctx, cond, &Term::BoolTy, mode)?;
            let (then_ty, then_u) = infer(env, ctx, then_br, mode)?;
            let else_u = check_expr(env, ctx, else_br, &then_ty, mode)?;
            let joined = join_branch_usages(ctx, &then_u, &else_u)?;
            Ok((then_ty, cond_u.add(&joined)))
        }

        Term::PrimOp {
            op: PrimOp::IntExact(k, aop),
            args,
        } => {
            check_arity(format!("PrimOp::IntExact({k}, {aop:?})"), 3, args.len())?;
            let u0 = check_expr(env, ctx, &args[0], &Term::IntTy(*k), mode)?;
            let u1 = check_expr(env, ctx, &args[1], &Term::IntTy(*k), mode)?;
            let ok = Term::prim(
                PrimOp::IntArithOk(*k, *aop),
                vec![args[0].clone(), args[1].clone()],
            );
            let _ = check_expr(
                env,
                ctx,
                &args[2],
                &Term::eq(Term::BoolTy, ok, Term::BoolVal(true)),
                Usage::Zero,
            )?;
            Ok((Term::IntTy(*k), u0.add(&u1)))
        }

        Term::PrimOp { op, args } => {
            let (arg_tys, ret_ty) = op.signature();
            check_arity(format!("PrimOp::{op:?}"), arg_tys.len(), args.len())?;
            let total_u = args.iter().zip(&arg_tys).try_fold(z(), |acc, (a, ty)| {
                Ok(acc.add(&check_expr(env, ctx, a, ty, mode)?))
            })?;
            Ok((ret_ty, total_u))
        }

        Term::RecordTy(fields) => {
            check_unique_fields(fields)?;
            let mut max_u = 0u32;
            for (fname, fty) in fields {
                let s = ensure_sort(env, ctx, fty)?;
                if s != Term::Prop {
                    check_first_order_raw(env, fty, &format!("RecordTy.{fname}"))?;
                }
                if let Term::Type(u) = s {
                    max_u = max_u.max(u);
                }
            }
            Ok((Term::Type(max_u), z()))
        }

        Term::RecordVal(fields) => {
            check_unique_fields(fields)?;
            let (mut total_u, mut field_tys) = (z(), Vec::with_capacity(fields.len()));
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
            let (is_borrowed, inner) = unwrap_borrow(env, &rec_ty)?;
            let Term::RecordTy(fields) = inner else {
                return Err(KernelError::ExpectedRecord(Box::new(inner)));
            };
            let mut found = None;
            let uses_lin = ctx
                .iter()
                .enumerate()
                .any(|(i, e)| e.mult == Usage::One && u.0[i] != Usage::Zero);
            for (k, fty) in fields {
                if k == *field && found.is_none() {
                    found = Some(fty);
                } else if !is_borrowed
                    && mode != Usage::Zero
                    && !is_prop(env, ctx, &fty)
                    && (type_resource_mode(env, &fty).is_substructural()
                        || (uses_lin && !type_props(env, &fty, 16).1))
                {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(fty.into()));
                }
            }
            let fty = found.ok_or_else(|| KernelError::UnknownField(field.clone()))?;
            Ok((borrow_field_ty(env, is_borrowed, fty), u))
        }

        Term::ArrayTy { len, elem_ty } => {
            let _ = check_expr(env, ctx, len, &Term::u64_ty(), Usage::Zero)?;
            let s = ensure_sort(env, ctx, elem_ty)?;
            if s != Term::Prop {
                check_first_order_raw(env, elem_ty, "ArrayTy.elem")?;
            }
            Ok((s, z()))
        }
        Term::LazyTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            if s != Term::Prop {
                check_first_order_raw(env, inner, "LazyTy")?;
            }
            Ok((s, z()))
        }
        Term::LazyVal(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            ensure_first_order(env, ctx, &ty, "LazyVal")?;
            for (i, e) in ctx.iter().enumerate() {
                if u.0[i] != Usage::Zero {
                    check_borrow_escape(contains_borrow_ty(env, &e.ty), "LazyVal", &e.ty)?;
                    check_first_order_raw(env, &e.ty, "LazyVal.capture")?;
                    check_mult(i, e.mult, Usage::Many)?;
                }
            }
            Ok((Term::lazy_ty(ty), u))
        }
        Term::Force(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            match whnf(env, &ty, DEFAULT_FUEL)? {
                Term::LazyTy(inner) => Ok((*inner, u)),
                w => Err(KernelError::ExpectedLazy(Box::new(w))),
            }
        }
        Term::IsFlat(ty) => {
            let _ = ensure_sort(env, ctx, ty)?;
            Ok((Term::Prop, z()))
        }
        Term::FlatProof(ty) => {
            let _ = ensure_sort(env, ctx, ty)?;
            if !is_flat_in_ctx(env, ctx, ty, 32) {
                return Err(KernelError::NotFlatType(ty.clone()));
            }
            Ok((Term::is_flat((**ty).clone()), z()))
        }

        Term::DataTy { name, args } => {
            let decl = ind(env, name)?.clone();
            check_arity(format!("DataTy::{name}"), decl.params.len(), args.len())?;
            for (i, (arg, (_, pty))) in args.iter().zip(decl.params.iter()).enumerate() {
                check_borrow_escape(
                    contains_borrow_ty(env, arg),
                    &format!("DataTy::{name}"),
                    arg,
                )?;
                let exp_pty = subst_params(pty, &args[..i]);
                let _ = check_expr(env, ctx, arg, &exp_pty, Usage::Zero)?;
            }
            for (fmult, fty) in decl
                .ctors
                .iter()
                .flat_map(|c| &c.fields)
                .filter(|(m, _)| *m != Usage::Zero)
            {
                let inst = subst_params(fty, args);
                check_first_order_raw(env, &inst, &format!("DataTy::{name}"))?;
                ensure_binding_mult(env, *fmult, &inst)?;
                if !decl.mode.is_substructural()
                    && type_resource_mode(env, &inst).is_substructural()
                {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(Box::new(
                        inst,
                    )));
                }
            }
            Ok((Term::Type(decl.level), z()))
        }

        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            let decl = ind(env, data_name)?.clone();
            let ctor = ctor(&decl, *ctor_idx)?;
            let lbl = format!("Ctor::{data_name}::{}", ctor.name);
            check_arity(&lbl, decl.params.len(), type_args.len())?;
            check_arity(&lbl, ctor.fields.len(), fields.len())?;
            let res_ty = Term::DataTy {
                name: data_name.clone(),
                args: type_args.clone(),
            };
            let _ = ensure_sort(env, ctx, &res_ty)?;
            let total_u =
                fields
                    .iter()
                    .zip(&ctor.fields)
                    .try_fold(z(), |acc, (fv, (fm, ft))| {
                        let exp = subst_params(ft, type_args);
                        Ok(acc.add(&check_expr(
                            env,
                            ctx,
                            fv,
                            &exp,
                            cbv_mode(env, mode, *fm, &exp),
                        )?))
                    })?;
            Ok((res_ty, total_u))
        }

        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            let _ = ensure_sort(env, ctx, ret_ty)?;
            check_borrow_escape(contains_borrow_ty(env, ret_ty), "Match.return", ret_ty)?;
            let (scrut_ty, scrut_u) = infer(env, ctx, scrutinee, mode)?;
            let (is_borrowed, inner) = unwrap_borrow(env, &scrut_ty)?;
            let Term::DataTy {
                name: data_name,
                args: type_args,
            } = inner
            else {
                return Err(KernelError::ExpectedInductive(Box::new(inner)));
            };
            let decl = ind(env, &data_name)?.clone();
            let mut covered = vec![false; decl.ctors.len()];
            let mut joined_arms: Option<UsageVec> = None;

            for arm in arms {
                let ctor = ctor(&decl, arm.ctor_idx)?;
                check_arity(
                    format!("Match::{data_name}::{}", ctor.name),
                    ctor.fields.len(),
                    arm.field_count,
                )?;
                covered[arm.ctor_idx] = true;
                let mut field_uses = Vec::with_capacity(ctor.fields.len());
                for (fi, (fmult, fty)) in ctor.fields.iter().enumerate() {
                    let inst = subst_params(fty, &type_args).shift(fi as isize, 0);
                    let (fuse, bind_ty) = if is_borrowed && *fmult != Usage::Zero {
                        (mode * Usage::Many, borrow_field_ty(env, true, inst))
                    } else {
                        (mode * *fmult, inst)
                    };
                    field_uses.push(fuse);
                    ctx.push(LocalEntry {
                        mult: fuse,
                        ty: bind_ty,
                    });
                }
                let res = infer(env, ctx, &arm.body, mode).and_then(|(arm_ty, arm_u)| {
                    let fk =
                        isize::try_from(arm.field_count).map_err(|_| KernelError::UnboundVar(0))?;
                    expect_eq(env, ctx, &arm_ty, &ret_ty.shift(fk, 0))?;
                    Ok(arm_u)
                });
                ctx.truncate(n);
                let mut arm_u = res?;
                for &exp in field_uses.iter().rev() {
                    check_mult(n, exp, arm_u.pop_last())?;
                }
                joined_arms = Some(match joined_arms {
                    None => arm_u,
                    Some(prev) => join_branch_usages(ctx, &prev, &arm_u)?,
                });
            }
            if let Some(missing_ctor) = covered.iter().position(|c| !*c) {
                return Err(KernelError::NonExhaustiveMatch(data_name, missing_ctor));
            }
            Ok((
                (**ret_ty).clone(),
                scrut_u.add(&joined_arms.unwrap_or_else(z)),
            ))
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
                return Err(KernelError::ExpectedInductive(Box::new(arg_whnf)));
            }
            let fn_ty = Term::pi(*mult, (**arg_ty).clone(), (**ret_ty).clone());
            let _ = ensure_sort(env, ctx, &fn_ty)?;
            check_structural_rec(body, 1, 0, &BTreeSet::new())?;
            let arg_use = mode * *mult;
            let body_u = with_local(ctx, Usage::Many, fn_ty.clone(), |ctx| {
                with_local(ctx, arg_use, arg_ty.shift(1, 0), |ctx| {
                    let (body_ty, mut body_u) = infer(env, ctx, body, mode)?;
                    check_mult(n + 1, arg_use, body_u.pop_last())?;
                    let _ = body_u.pop_last();
                    expect_eq(env, ctx, &body_ty, &ret_ty.shift(1, 1))?;
                    Ok(body_u)
                })
            })?;
            for (i, e) in ctx.iter().enumerate() {
                if body_u.0[i] != Usage::Zero {
                    check_mult(i, e.mult, Usage::Many)?;
                }
            }
            Ok((fn_ty, body_u))
        }

        Term::Eq { ty, lhs, rhs } => {
            ensure_sort(env, ctx, ty)?;
            check_expr(env, ctx, lhs, ty, Usage::Zero)?;
            check_expr(env, ctx, rhs, ty, Usage::Zero)?;
            Ok((Term::Prop, z()))
        }

        Term::Refl { ty, val } => {
            ensure_sort(env, ctx, ty)?;
            check_expr(env, ctx, val, ty, Usage::Zero)?;
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                z(),
            ))
        }

        Term::BorrowTy(inner) => Ok((ensure_sort(env, ctx, inner)?, z())),

        Term::Borrow { target, obs, cont } => {
            let (target_ty, target_u) = infer(env, ctx, target, mode)?;
            let borrow_ty = match whnf(env, &target_ty, DEFAULT_FUEL)? {
                b @ Term::BorrowTy(_) => b,
                other => Term::borrow_ty(other),
            };
            let (obs_ty, mut obs_u) = with_local(ctx, mode * Usage::Many, borrow_ty, |ctx| {
                infer(env, ctx, obs, mode)
            })?;
            let _ = obs_u.pop_last();
            check_borrow_escape(
                mentions_var(0, &obs_ty) || contains_borrow_ty(env, &obs_ty),
                "Borrow.obs",
                &obs_ty,
            )?;
            let obs_ty_outer = obs_ty.shift(-1, 0);
            ensure_first_order(env, ctx, &obs_ty_outer, "Borrow.obs")?;
            let use_of = |t: &Term| {
                if type_props(env, t, 16).1 {
                    mode * Usage::Many
                } else {
                    mode
                }
            };
            let target_use = use_of(&target_ty);
            let res_use = if is_prop(env, ctx, &obs_ty_outer) {
                Usage::Zero
            } else {
                use_of(&obs_ty_outer)
            };
            let (cont_ty, mut cont_u) = with_local(ctx, target_use, target_ty, |ctx| {
                with_local(ctx, res_use, obs_ty_outer.shift(1, 0), |ctx| {
                    infer(env, ctx, cont, mode)
                })
            })?;
            check_mult(n + 1, res_use, cont_u.pop_last())?;
            check_mult(n, target_use, cont_u.pop_last())?;
            Ok((pop_type(&cont_ty, 2)?, target_u.add(&obs_u).add(&cont_u)))
        }

        Term::TryAlt { primary, fallback } => {
            let (t1, u1) = infer(env, ctx, primary, mode)?;
            let (fst_mult, fst_ty, _) = expect_sigma(env, &t1)?;
            if fst_mult != Usage::Many {
                return Err(KernelError::ExpectedSigma(Box::new(t1)));
            }
            expect_eq(env, ctx, &fst_ty, &Term::BoolTy)?;
            let u2 = check_expr(env, ctx, fallback, &t1, mode)?;
            for (i, entry) in ctx.iter().enumerate() {
                if u1.0[i] != Usage::Zero || u2.0[i] != Usage::Zero {
                    let (rm, _, maybe_u) = type_props(env, &entry.ty, 16);
                    if rm.is_unique() || (entry.mult == Usage::One && maybe_u) {
                        return Err(KernelError::UniqueCapturedInSpeculation(i));
                    }
                }
            }
            Ok((t1, join_branch_usages(ctx, &u1, &u2)?))
        }
    }
}

fn sigma_snd_usage(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    fst_mult: Usage,
    snd_ty: &Term,
    uses_linear_source: bool,
) -> Usage {
    if is_prop(env, ctx, snd_ty) {
        Usage::Zero
    } else if fst_mult == Usage::Many
        && (type_props(env, snd_ty, 16).1
            || (!uses_linear_source && !type_resource_mode(env, snd_ty).is_substructural()))
    {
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
    let joined = ctx
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let (a, b) = (u1.0[i], u2.0[i]);
            if e.mult == Usage::One && a != b {
                Err(KernelError::BranchMultiplicityMismatch {
                    then_usage: u1.0.clone(),
                    else_usage: u2.0.clone(),
                })
            } else {
                Ok(a.max(b))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(UsageVec(joined))
}

/// Fuel-bounded weak head normal form reduction (never unfolds opaque globals;
/// constant-folds `PrimOp` in `O(1)` and reduces `Match`/`Proj`/`Force`/`Rec` on constructors).
pub fn whnf(env: &Env, term: &Term, fuel: usize) -> Result<Term, KernelError> {
    if fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    match term {
        Term::Global(name) => match env.get(name).and_then(|d| d.body.as_ref()) {
            Some(body) => whnf(env, body, fuel - 1),
            None => Ok(term.clone()),
        },
        Term::App { fun, arg } => match whnf(env, fun, fuel - 1)? {
            Term::Lam { body, .. } => whnf(env, &body.subst_top(arg), fuel - 1),
            f @ Term::Rec { .. } => {
                let a = whnf(env, arg, fuel - 1)?;
                if let (true, Term::Rec { body, .. }) = (matches!(a, Term::Ctor { .. }), &f) {
                    whnf(env, &subst_params(body, &[f.clone(), a]), fuel - 1)
                } else {
                    Ok(Term::app(f, a))
                }
            }
            other => Ok(Term::app(other, (**arg).clone())),
        },
        Term::Let { val, body, .. } => whnf(env, &body.subst_top(val), fuel - 1),
        Term::LetPair { pair, body } => match whnf(env, pair, fuel - 1)? {
            Term::Pair { fst, snd, .. } => whnf(env, &subst_params(body, &[*fst, *snd]), fuel - 1),
            p => Ok(Term::let_pair(p, (**body).clone())),
        },
        Term::If {
            cond,
            then_br,
            else_br,
        } => match whnf(env, cond, fuel - 1)? {
            Term::BoolVal(true) => whnf(env, then_br, fuel - 1),
            Term::BoolVal(false) => whnf(env, else_br, fuel - 1),
            c => Ok(Term::If {
                cond: c.into(),
                then_br: then_br.clone(),
                else_br: else_br.clone(),
            }),
        },
        Term::PrimOp { op, args } => {
            let red: Vec<Term> = args
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    if matches!(op, PrimOp::IntExact(_, _)) && i == 2 {
                        Ok(a.clone())
                    } else {
                        whnf(env, a, fuel - 1)
                    }
                })
                .collect::<Result<_, _>>()?;
            Ok(op.eval_const(&red).unwrap_or_else(|| Term::prim(*op, red)))
        }
        Term::Proj { expr, field } => {
            let r = whnf(env, expr, fuel - 1)?;
            if let Term::RecordVal(fs) = &r
                && let Some((_, v)) = fs.iter().find(|(k, _)| k == field)
            {
                return whnf(env, v, fuel - 1);
            }
            Ok(Term::proj(r, field.clone()))
        }
        Term::Force(expr) => match whnf(env, expr, fuel - 1)? {
            Term::LazyVal(inner) => whnf(env, &inner, fuel - 1),
            v => Ok(Term::force(v)),
        },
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
                return whnf(env, &subst_params(&arm.body, fields), fuel - 1);
            }
            Ok(Term::Match {
                scrutinee: s.into(),
                ret_ty: ret_ty.clone(),
                arms: arms.clone(),
            })
        }
        Term::Borrow { target, obs, cont } => {
            let r = obs.subst_top(target);
            whnf(env, &subst_params(cont, &[(**target).clone(), r]), fuel - 1)
        }
        Term::TryAlt { primary, fallback } => {
            let p = whnf(env, primary, fuel - 1)?;
            if let Term::Pair { fst, .. } = &p {
                match whnf(env, fst, fuel - 1)? {
                    Term::BoolVal(true) => return Ok(p),
                    Term::BoolVal(false) => return whnf(env, fallback, fuel - 1),
                    _ => {}
                }
            }
            Ok(Term::try_alt(p, (**fallback).clone()))
        }
        _ => Ok(term.clone()),
    }
}

fn eq_refs(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &[&Term],
    b: &[&Term],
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

fn as_binder(t: &Term) -> Option<(u8, Usage, &Term, &Term)> {
    match t {
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => Some((0, *mult, param_ty, body_ty)),
        Term::Lam {
            mult,
            param_ty,
            body,
        } => Some((1, *mult, param_ty, body)),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Some((2, *fst_mult, fst_ty, snd_ty)),
        _ => None,
    }
}

fn as_subterms(t: &Term) -> Option<(u8, Vec<&Term>)> {
    match t {
        Term::LazyTy(x) => Some((0, vec![x])),
        Term::LazyVal(x) => Some((1, vec![x])),
        Term::Force(x) => Some((2, vec![x])),
        Term::IsFlat(x) => Some((3, vec![x])),
        Term::BorrowTy(x) => Some((4, vec![x])),
        Term::App { fun: a, arg: b } => Some((5, vec![a, b])),
        Term::ArrayTy { len: a, elem_ty: b } => Some((6, vec![a, b])),
        Term::TryAlt {
            primary: a,
            fallback: b,
        } => Some((7, vec![a, b])),
        Term::Eq {
            ty: a,
            lhs: b,
            rhs: c,
        } => Some((8, vec![a, b, c])),
        Term::If {
            cond: a,
            then_br: b,
            else_br: c,
        } => Some((9, vec![a, b, c])),
        Term::Pair {
            fst_mult: m,
            fst: a,
            snd: b,
            sigma_ty: t,
        } => Some((10 + m.tag(), vec![t, a, b])),
        _ => None,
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
    if let Ok((ta, _)) = infer(env, ctx, a, Usage::Zero)
        && is_prop(env, ctx, &ta)
        && let Ok((tb, _)) = infer(env, ctx, b, Usage::Zero)
        && def_eq(env, ctx, &ta, &tb, fuel - 1)?
    {
        return Ok(true);
    }
    let (wa, wb) = (whnf(env, a, fuel - 1)?, whnf(env, b, fuel - 1)?);
    if wa == wb {
        return Ok(true);
    }
    if let Some((k, ..)) = abelian_op(&wa).or_else(|| abelian_op(&wb)) {
        return abelian_eq(env, ctx, k, &wa, &wb, fuel - 1);
    }
    if let (Some((k1, m1, p1, b1)), Some((k2, m2, p2, b2))) = (as_binder(&wa), as_binder(&wb)) {
        return Ok(k1 == k2
            && m1 == m2
            && def_eq(env, ctx, p1, p2, fuel - 1)?
            && with_local(ctx, m1, p1.clone(), |ctx| {
                def_eq(env, ctx, b1, b2, fuel - 1)
            })?);
    }
    if let (Some((k1, x1)), Some((k2, x2))) = (as_subterms(&wa), as_subterms(&wb)) {
        return Ok(k1 == k2 && eq_refs(env, ctx, &x1, &x2, fuel - 1)?);
    }
    let slice_eq = |ctx: &mut Vec<LocalEntry>, xs: &[Term], ys: &[Term]| {
        eq_refs(
            env,
            ctx,
            &xs.iter().collect::<Vec<_>>(),
            &ys.iter().collect::<Vec<_>>(),
            fuel - 1,
        )
    };
    match (&wa, &wb) {
        (Term::IntVal(k1, v1), Term::IntVal(k2, v2)) => {
            Ok(k1 == k2 && k1.normalize(*v1) == k2.normalize(*v2))
        }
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
            if let Ok((oty, _)) = infer(env, ctx, other, Usage::Zero)
                && let Term::Pi {
                    mult: om,
                    param_ty: op,
                    ..
                } = whnf_or(env, &oty)
                && om == *mult
                && def_eq(env, ctx, param_ty, &op, fuel - 1)?
            {
                with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                    def_eq(
                        env,
                        ctx,
                        body,
                        &Term::app(other.shift(1, 0), Term::Var(0)),
                        fuel - 1,
                    )
                })
            } else {
                Ok(false)
            }
        }
        (Term::LetPair { pair: p1, body: b1 }, Term::LetPair { pair: p2, body: b2 }) => {
            if !def_eq(env, ctx, p1, p2, fuel - 1)? {
                return Ok(false);
            }
            let (fm, ft, st) = if let Ok((pt, _)) = infer(env, ctx, p1, Usage::Zero)
                && let Ok(sig) = expect_sigma(env, &pt)
            {
                sig
            } else {
                (Usage::Many, Term::UnitTy.into(), Term::UnitTy.into())
            };
            with_local(ctx, fm, *ft, |ctx| {
                with_local(ctx, Usage::Many, *st, |ctx| {
                    def_eq(env, ctx, b1, b2, fuel - 1)
                })
            })
        }
        (
            Term::Match {
                scrutinee: s1,
                ret_ty: r1,
                arms: a1,
            },
            Term::Match {
                scrutinee: s2,
                ret_ty: r2,
                arms: a2,
            },
        ) => {
            if a1.len() != a2.len()
                || !def_eq(env, ctx, s1, s2, fuel - 1)?
                || !def_eq(env, ctx, r1, r2, fuel - 1)?
            {
                return Ok(false);
            }
            for (x, y) in a1.iter().zip(a2) {
                if x.ctor_idx != y.ctor_idx || x.field_count != y.field_count {
                    return Ok(false);
                }
                let n0 = ctx.len();
                for _ in 0..x.field_count {
                    ctx.push(LocalEntry {
                        mult: Usage::Many,
                        ty: Term::UnitTy,
                    });
                }
                let eq = def_eq(env, ctx, &x.body, &y.body, fuel - 1);
                ctx.truncate(n0);
                if !eq? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (
            Term::Rec {
                mult: m1,
                arg_ty: a1,
                ret_ty: r1,
                body: b1,
            },
            Term::Rec {
                mult: m2,
                arg_ty: a2,
                ret_ty: r2,
                body: b2,
            },
        ) => Ok(m1 == m2
            && def_eq(env, ctx, a1, a2, fuel - 1)?
            && with_local(ctx, *m1, (**a1).clone(), |ctx| {
                def_eq(env, ctx, r1, r2, fuel - 1)
            })?
            && with_local(
                ctx,
                Usage::Many,
                Term::pi(*m1, (**a1).clone(), (**r1).clone()),
                |ctx| {
                    with_local(ctx, *m1, a1.shift(1, 0), |ctx| {
                        def_eq(env, ctx, b1, b2, fuel - 1)
                    })
                },
            )?),
        (Term::RecordTy(f1), Term::RecordTy(f2)) | (Term::RecordVal(f1), Term::RecordVal(f2)) => {
            Ok(f1.len() == f2.len()
                && f1.iter().zip(f2).all(|((k1, _), (k2, _))| k1 == k2)
                && eq_refs(
                    env,
                    ctx,
                    &f1.iter().map(|(_, v)| v).collect::<Vec<_>>(),
                    &f2.iter().map(|(_, v)| v).collect::<Vec<_>>(),
                    fuel - 1,
                )?)
        }
        (Term::RecordVal(fs), other) | (other, Term::RecordVal(fs)) => {
            if let Ok((oty, _)) = infer(env, ctx, other, Usage::Zero)
                && let Term::RecordTy(otys) = whnf_or(env, &oty)
                && otys.len() == fs.len()
                && otys.iter().zip(fs).all(|((a, _), (b, _))| a == b)
            {
                fs.iter().try_fold(true, |acc, (k, v)| {
                    Ok(acc && def_eq(env, ctx, v, &Term::proj(other.clone(), k), fuel - 1)?)
                })
            } else {
                Ok(false)
            }
        }
        (
            Term::Proj {
                expr: e1,
                field: f1,
            },
            Term::Proj {
                expr: e2,
                field: f2,
            },
        ) => Ok(f1 == f2 && def_eq(env, ctx, e1, e2, fuel - 1)?),
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 }) => {
            Ok(n1 == n2 && slice_eq(ctx, a1, a2)?)
        }
        (
            Term::Ctor {
                data_name: n1,
                ctor_idx: c1,
                type_args: t1,
                fields: f1,
            },
            Term::Ctor {
                data_name: n2,
                ctor_idx: c2,
                type_args: t2,
                fields: f2,
            },
        ) => Ok(n1 == n2 && c1 == c2 && slice_eq(ctx, t1, t2)? && slice_eq(ctx, f1, f2)?),
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 }) => {
            Ok(o1 == o2 && slice_eq(ctx, a1, a2)?)
        }
        _ => Ok(false),
    }
}

fn abelian_op(t: &Term) -> Option<(IntKind, bool, &Term, &Term)> {
    let Term::PrimOp { op, args } = t else {
        return None;
    };
    match (op, args.as_slice()) {
        (PrimOp::IntAddWrap(k), [a, b]) | (PrimOp::IntExact(k, ArithOp::Add), [a, b, _]) => {
            Some((*k, false, a, b))
        }
        (PrimOp::IntSubWrap(k), [a, b]) | (PrimOp::IntExact(k, ArithOp::Sub), [a, b, _]) => {
            Some((*k, true, a, b))
        }
        _ => None,
    }
}

fn abelian_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    k: IntKind,
    a: &Term,
    b: &Term,
    fuel: usize,
) -> Result<bool, KernelError> {
    let (mut diff, mut atoms) = (0u64, Vec::new());
    let mut work = vec![(a.clone(), 1u64), (b.clone(), k.normalize(u64::MAX))];
    let mut rem = fuel;
    while let Some((t, sign)) = work.pop() {
        rem = rem
            .checked_sub(1)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        let w = whnf(env, &t, rem)?;
        if let Term::IntVal(k2, v) = w
            && k2 == k
        {
            diff = k.normalize(diff.wrapping_add(sign.wrapping_mul(k.normalize(v))));
        } else if let Some((k2, is_sub, lhs, rhs)) = abelian_op(&w)
            && k2 == k
        {
            let rs = if is_sub {
                k.normalize(0u64.wrapping_sub(sign))
            } else {
                sign
            };
            work.push((rhs.clone(), rs));
            work.push((lhs.clone(), sign));
        } else {
            atoms.push((w, sign));
        }
    }
    if diff != 0 {
        return Ok(false);
    }
    let mut merged: Vec<(Term, u64)> = Vec::new();
    for (atom, coeff) in atoms {
        let mut found = false;
        for (r, tot) in &mut merged {
            if def_eq(env, ctx, r, &atom, rem)? {
                *tot = k.normalize(tot.wrapping_add(coeff));
                found = true;
                break;
            }
        }
        if !found {
            merged.push((atom, k.normalize(coeff)));
        }
    }
    Ok(merged.iter().all(|(_, c)| *c == 0))
}
