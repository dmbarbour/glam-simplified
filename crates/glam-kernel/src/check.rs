//! Tiny QTT dependent type, stratified-sort, linearity, layout (`IsFlat`),
//! second-class function/borrow, and structural-recursion checker (`glam-kernel` TCB).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::prim::{IntKind, PrimOp};
use crate::term::{GlobalKey, Term, push_children};
use crate::usage::{ResourceMode, Sort, Usage, UsageVec};

/// Reduction fuel cap to guarantee decidable, bounded kernel checking.
pub const DEFAULT_WHNF_FUEL: usize = 4096;
const DEFAULT_FUEL: usize = DEFAULT_WHNF_FUEL;
pub const MAX_SUBST_NODES: usize = 65_536;
const MAX_SUBST_DEPTH: usize = 128;
const MAX_WHNF_DEPTH: usize = 96;
pub const MAX_WHNF_CONCAT_BYTES: usize = 1_048_576;
const MAX_INFER_DEPTH: usize = 64;
const MAX_INFER_STEPS: usize = 250_000;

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

/// Specification tuple for registering one inductive datatype inside a mutual group.
pub type InductiveSpec = (String, Vec<(Usage, Term)>, Vec<CtorDecl>, ResourceMode);

/// User-defined inductive datatype registered in `Env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveDecl {
    pub name: String,
    /// Type parameters `(mult, param_ty)` (e.g., `[(Zero, Val(0, UNRESTRICTED))]` for `List A`).
    pub params: Vec<(Usage, Term)>,
    pub ctors: Vec<CtorDecl>,
    /// `true` iff any constructor field recursively references `self.name`.
    pub is_recursive: bool,
    /// Substructural resource discipline (`UNRESTRICTED`, `LINEAR`, `UNIQUE`, or both).
    pub mode: ResourceMode,
    /// Universe level `u` such that `DataTy(name, args) : Val(u, mode)`.
    pub level: u32,
    /// For each parameter `i`, `true` iff every constructor uses param `i` strictly positively.
    pub param_strictly_positive: Vec<bool>,
}

/// Global typing environment (declarations + registered inductive datatypes).
#[derive(Clone, Debug, Default)]
pub struct Env {
    decls: BTreeMap<GlobalKey, Decl>,
    inductives: BTreeMap<String, InductiveDecl>,
}

impl Env {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert_opaque(&mut self, key: impl Into<GlobalKey>, ty: Term) {
        self.decls.insert(key.into(), Decl { ty, body: None });
    }
    pub fn insert_transparent(&mut self, key: impl Into<GlobalKey>, ty: Term, body: Term) {
        self.decls.insert(
            key.into(),
            Decl {
                ty,
                body: Some(body),
            },
        );
    }
    pub fn get(&self, key: &GlobalKey) -> Option<&Decl> {
        self.decls.get(key)
    }
    pub fn get_inductive(&self, name: &str) -> Option<&InductiveDecl> {
        self.inductives.get(name)
    }
    pub fn iter_decls(&self) -> impl Iterator<Item = (&GlobalKey, &Decl)> {
        self.decls.iter()
    }
    pub fn iter_inductives(&self) -> impl Iterator<Item = (&str, &InductiveDecl)> {
        self.inductives.iter().map(|(k, v)| (k.as_str(), v))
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

    /// Atomically replace an already-registered inductive SCC (`R16-HC-05`); rejects if any
    /// outside inductive references a member of `group` (`R17-S1-01`) and rolls back on error.
    pub fn replace_inductive_group(
        &mut self,
        group: Vec<InductiveSpec>,
    ) -> Result<(), (String, KernelError)> {
        let gnames: BTreeSet<&str> = group.iter().map(|(n, _, _, _)| n.as_str()).collect();
        for (other, d) in &self.inductives {
            if gnames.contains(other.as_str()) {
                continue;
            }
            let terms = d
                .params
                .iter()
                .map(|(_, p)| p)
                .chain(d.ctors.iter().flat_map(|c| c.fields.iter().map(|(_, f)| f)));
            for t in terms {
                let hit = term_any(
                    t,
                    0,
                    &mut |_, x| matches!(x, Term::DataTy { name, .. } | Term::Ctor { data_name: name, .. } if gnames.contains(name.as_str())),
                ) || (term_any(
                    t,
                    0,
                    &mut |_, x| matches!(x, Term::Global(g) if self.decls.get(g).is_some_and(|dl| dl.body.is_some())),
                ) && gnames
                    .iter()
                    .any(|gn| mentions_target(self, PosTarget::Data(gn), t, 32).unwrap_or(true)));
                if hit {
                    return Err((
                        other.clone(),
                        KernelError::NonPositiveInductive(
                            other.clone(),
                            "inductive has existing dependents".into(),
                        ),
                    ));
                }
            }
        }
        let saved: Vec<(String, InductiveDecl)> = group
            .iter()
            .filter_map(|(n, _, _, _)| self.inductives.remove(n).map(|d| (n.clone(), d)))
            .collect();
        if let Err(e) = self.register_inductive_group(group) {
            for (n, d) in saved {
                self.inductives.insert(n, d);
            }
            return Err(e);
        }
        Ok(())
    }

    /// Register an inductive datatype with explicit `ResourceMode` (`UNRESTRICTED`/`LINEAR`/`UNIQUE`),
    /// enforcing stratified-sort first-order/borrow rules, strict positivity, and substructurality.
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
        group: Vec<InductiveSpec>,
    ) -> Result<(), (String, KernelError)> {
        if group.is_empty() {
            return Ok(());
        }
        let mut seen = BTreeSet::new();
        for (name, _, _, _) in &group {
            if !seen.insert(name.as_str()) || self.inductives.contains_key(name) {
                return Err((
                    name.clone(),
                    KernelError::NonPositiveInductive(
                        name.clone(),
                        "duplicate inductive name".into(),
                    ),
                ));
            }
        }
        for (n, ps, _, m) in &group {
            self.inductives.insert(
                n.clone(),
                InductiveDecl {
                    name: n.clone(),
                    params: ps.clone(),
                    ctors: Vec::new(),
                    is_recursive: false,
                    mode: *m,
                    level: 0,
                    param_strictly_positive: vec![true; ps.len()],
                },
            );
        }
        let res = (|| -> Result<(), (String, KernelError)> {
            let _guard = DepthGuard::enter().map_err(|e| (group[0].0.clone(), e))?;
            let check_params = |env: &Env,
                                name: &str,
                                params: &[(Usage, Term)]|
             -> Result<Vec<LocalEntry>, (String, KernelError)> {
                let mut ctx = Vec::with_capacity(params.len());
                for (pmult, pty) in params {
                    charge_infer_steps((ctx.len() / 16).max(1))
                        .map_err(|e| (name.to_string(), e))?;
                    let ps = ensure_sort(env, &mut ctx, pty).map_err(|e| (name.to_string(), e))?;
                    ensure_no_borrow(ps, name, pty).map_err(|e| (name.to_string(), e))?;
                    ensure_binding_mult(*pmult, pty, ps).map_err(|e| (name.to_string(), e))?;
                    ctx.push(LocalEntry {
                        mult: *pmult,
                        ty: pty.clone(),
                    });
                }
                Ok(ctx)
            };
            let mut ctxs: Vec<_> = group
                .iter()
                .map(|(name, params, _, _)| check_params(self, name, params))
                .collect::<Result<_, _>>()?;
            let g_len = group.len();
            let total_params: usize = group.iter().map(|g| g.1.len()).sum();
            let max_iters = 4 + 3 * g_len + total_params;
            let mut converged = false;
            for iter in 0..max_iters {
                let mut changed = false;
                for (idx, (name, params, ctors, decl_mode)) in group.iter().enumerate() {
                    let (eff_mode, lvl) = (|| -> Result<(ResourceMode, u32), KernelError> {
                        let d = &self.inductives[name];
                        let (mut eff_mode, mut lvl) = (d.mode, d.level);
                        for ctor in ctors {
                            let lbl = format!("inductive {}::{}", name, ctor.name);
                            for (mult, fty) in &ctor.fields {
                                charge_infer_steps((ctxs[idx].len() / 16).max(1))?;
                                let fs = ensure_sort(self, &mut ctxs[idx], fty)?;
                                if !fs.is_prop() {
                                    lvl = lvl.max(fs.level());
                                }
                                if *mult == Usage::Zero {
                                    ensure_no_borrow(fs, &lbl, fty)?;
                                } else {
                                    ensure_first_order(fs, &lbl, fty)?;
                                    let fm = fs.mode();
                                    if fm.is_substructural()
                                        && (*mult == Usage::Many || !decl_mode.is_substructural())
                                    {
                                        return Err(KernelError::SubstructuralRequiresLinearUsage(
                                            fty.clone().into(),
                                        ));
                                    }
                                    eff_mode = eff_mode.join(fm);
                                }
                            }
                        }
                        Ok((eff_mode, lvl))
                    })()
                    .map_err(|e| (name.clone(), e))?;
                    let pc = PosCheck::new(self, name, params.len());
                    let mut new_psp = Vec::with_capacity(params.len());
                    for i in 0..params.len() {
                        let t = PosTarget::Param(params.len() - 1 - i);
                        let mut ok = true;
                        for (_, fty) in ctors.iter().flat_map(|c| &c.fields) {
                            if !pc
                                .strictly_pos(t, fty, 0, 32)
                                .map_err(|e| (name.clone(), e))?
                            {
                                ok = false;
                                break;
                            }
                        }
                        new_psp.push(ok);
                    }
                    let d = self.inductives.get_mut(name).unwrap();
                    if eff_mode != d.mode || lvl != d.level || new_psp != d.param_strictly_positive
                    {
                        (d.mode, d.level, d.param_strictly_positive, changed) =
                            (eff_mode, lvl, new_psp, true);
                    }
                    if iter == 0 {
                        d.ctors = ctors.clone();
                    }
                }
                if iter > 0 && !changed {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err((group[0].0.clone(), KernelError::ReductionFuelExhausted));
            }
            // Re-validate every inductive's `params` telescope against converged levels/modes (`R3-S1-06`).
            for (name, params, _, _) in &group {
                let _ = check_params(self, name, params)?;
            }
            let mut reach = vec![vec![false; g_len]; g_len];
            for (i, (name, _, ctors, _)) in group.iter().enumerate() {
                for (j, (other, _, _, _)) in group.iter().enumerate() {
                    let mut found = false;
                    for (_, f) in ctors.iter().flat_map(|c| &c.fields) {
                        if mentions_target(self, PosTarget::Data(other), f, 32)
                            .map_err(|e| (name.clone(), e))?
                        {
                            found = true;
                            break;
                        }
                    }
                    reach[i][j] = found;
                    charge_infer_step().map_err(|e| (name.clone(), e))?;
                }
            }
            for k in 0..g_len {
                for i in 0..g_len {
                    charge_infer_steps((g_len / 64).max(1)).map_err(|e| (group[i].0.clone(), e))?;
                    if reach[i][k] {
                        for j in 0..g_len {
                            reach[i][j] |= reach[k][j];
                        }
                    }
                }
            }
            for (i, (name, params, ctors, _)) in group.iter().enumerate() {
                let pc = PosCheck::new(self, name, params.len());
                for (j, (tname, _, _, _)) in group.iter().enumerate() {
                    if i == j || (reach[i][j] && reach[j][i]) {
                        for ctor in ctors {
                            for (_, f) in &ctor.fields {
                                if !pc
                                    .strictly_pos(PosTarget::Data(tname), f, 0, 32)
                                    .map_err(|e| (name.clone(), e))?
                                {
                                    return Err((
                                        name.clone(),
                                        KernelError::NonPositiveInductive(
                                            name.clone(),
                                            ctor.name.clone(),
                                        ),
                                    ));
                                }
                            }
                            charge_infer_step().map_err(|e| (name.clone(), e))?;
                        }
                    }
                }
                if let Some(d) = self.inductives.get_mut(name) {
                    d.is_recursive = reach[i][i];
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            for (name, _, _, _) in &group {
                self.inductives.remove(name);
            }
            return Err(e);
        }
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
    UnknownGlobal(GlobalKey),
    UnknownInductive(String),
    UnknownCtor(String, usize),
    ExpectedType(Box<Term>),
    ExpectedPi(Box<Term>),
    ExpectedSigma(Box<Term>),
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

fn expect_sub(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    found: &Term,
    expected: &Term,
) -> Result<(), KernelError> {
    let mut fuel = DEFAULT_FUEL;
    if !sub_ty_inner(env, ctx, found, expected, &mut fuel, MAX_WHNF_DEPTH)? {
        return Err(KernelError::TypeMismatch {
            expected: Box::new(expected.clone()),
            found: Box::new(found.clone()),
        });
    }
    Ok(())
}

fn expect_sigma(env: &Env, ty: &Term) -> Result<(Usage, Box<Term>, Box<Term>), KernelError> {
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Ok((*fst_mult, fst_ty.clone(), snd_ty.clone())),
        _ => Err(KernelError::ExpectedSigma(Box::new(w))),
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
    let _guard = DepthGuard::enter()?;
    let mut ctx = Vec::new();
    let mode = if ensure_sort(env, &mut ctx, expected_ty)?.is_prop() {
        Usage::Zero
    } else {
        Usage::One
    };
    let (inferred, _) = infer(env, &mut ctx, term, mode)?;
    expect_sub(env, &mut ctx, &inferred, expected_ty)
}

pub fn infer_closed(env: &Env, term: &Term) -> Result<Term, KernelError> {
    Ok(infer(env, &mut Vec::new(), term, Usage::One)?.0)
}

fn locals_ctx(locals: &[(Usage, Term)]) -> Vec<LocalEntry> {
    locals
        .iter()
        .map(|(m, t)| LocalEntry {
            mult: *m,
            ty: t.clone(),
        })
        .collect()
}

pub fn infer_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
) -> Result<Term, KernelError> {
    Ok(infer(env, &mut locals_ctx(locals), term, Usage::Zero)?.0)
}

pub fn def_eq_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    a: &Term,
    b: &Term,
) -> Result<bool, KernelError> {
    def_eq(env, &mut locals_ctx(locals), a, b, DEFAULT_FUEL)
}

pub fn type_resource_mode(env: &Env, ty: &Term) -> ResourceMode {
    let mut ctx = Vec::new();
    ensure_sort(env, &mut ctx, ty).map_or(ResourceMode::LINEAR_UNIQUE, Sort::mode)
}

/// Returns `true` iff `ty` is concretely copyable under `locals` (matches `Borrow`/`Match`).
pub fn is_copyable_type_with_locals(env: &Env, locals: &[(Usage, Term)], ty: &Term) -> bool {
    let mut ctx = locals_ctx(locals);
    ensure_sort(env, &mut ctx, ty)
        .and_then(|s| copy_status(env, &mut ctx, ty, s))
        .is_ok_and(CopyStatus::is_copyable)
}

pub fn is_copyable_type(env: &Env, ty: &Term) -> bool {
    is_copyable_type_with_locals(env, &[], ty)
}

pub fn is_flat_type(env: &Env, ty: &Term) -> bool {
    let Ok(_guard) = DepthGuard::enter() else {
        return false;
    };
    let mut budget = DEFAULT_FUEL;
    let mut seen = BTreeMap::new();
    is_flat_in_ctx(env, ty, 32, &mut budget, &mut seen)
}

fn is_whnf_redex(t: &Term) -> bool {
    use Term::*;
    matches!(
        t,
        Global(_)
            | App { .. }
            | Let { .. }
            | LetPair { .. }
            | If { .. }
            | PrimOp { .. }
            | Force(_)
            | Match { .. }
            | TryAlt { .. }
    )
}

fn whnf_if_redex<'a>(env: &'a Env, t: &'a Term) -> Result<Cow<'a, Term>, KernelError> {
    if is_whnf_redex(t) {
        whnf(env, t, DEFAULT_FUEL).map(Cow::Owned)
    } else {
        Ok(Cow::Borrowed(t))
    }
}

fn is_flat_in_ctx(
    env: &Env,
    ty: &Term,
    depth: usize,
    budget: &mut usize,
    seen: &mut BTreeMap<String, bool>,
) -> bool {
    if depth == 0 || *budget == 0 || charge_infer_step().is_err() {
        return false;
    }
    *budget -= 1;
    let Ok(w) = whnf_if_redex(env, ty) else {
        return false;
    };
    match &*w {
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::Eq { .. } | Term::IsFlat(_) => true,
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            (*fst_mult == Usage::Zero || is_flat_in_ctx(env, fst_ty, depth - 1, budget, seen))
                && is_flat_in_ctx(env, snd_ty, depth - 1, budget, seen)
        }
        Term::ArrayTy { elem_ty, .. } => is_flat_in_ctx(env, elem_ty, depth - 1, budget, seen),
        Term::DataTy { name, args } => {
            if args.is_empty()
                && let Some(&cached) = seen.get(name)
            {
                return cached;
            }
            let res = env.get_inductive(name).is_some_and(|decl| {
                let mut f = DEFAULT_FUEL;
                !decl.is_recursive
                    && decl.ctors.iter().flat_map(|c| &c.fields).all(|(m, fty)| {
                        *m == Usage::Zero
                            || subst_params_bounded(fty, args, &mut f).is_ok_and(|inst| {
                                is_flat_in_ctx(env, &inst, depth - 1, budget, seen)
                            })
                    })
            });
            if args.is_empty() {
                seen.insert(name.clone(), res);
            }
            res
        }
        _ => false,
    }
}

fn is_base_closed(t: &Term) -> bool {
    matches!(
        t,
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy | Term::Sort(_)
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyStatus {
    Copyable,
    NonCopyable,
    Unknown,
}

impl CopyStatus {
    const fn is_copyable(self) -> bool {
        matches!(self, Self::Copyable)
    }
}

/// Subject-reduction-preserving copyability classification derived directly from stratified `Sort`:
/// - `Prop`, `Borrow(_)`, and level-0 unrestricted `Val(0, UNRESTRICTED)` are ALWAYS `Copyable`
///   (they sit at the bottom of the `Val(0, _)` lattice, so no substitution/reduction can ever
///   make them non-copyable).
/// - `Comp(_)` and universe-bearing `Val(u >= 1, UNRESTRICTED)` are `NonCopyable`.
/// - Substructural `Val(_, m)` is `NonCopyable` iff `ty` has a rigid substructural head
///   (preventing neutral type variables `A : Val(0, LINEAR)` from flipping under substitution
///   in `borrow_field_ty`, preserving Subject Reduction `R12-S1-01`).
fn copy_status(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    s: Sort,
) -> Result<CopyStatus, KernelError> {
    match s {
        Sort::Prop | Sort::Borrow(_) => Ok(CopyStatus::Copyable),
        Sort::Comp(_, _) => Ok(CopyStatus::NonCopyable),
        Sort::Val(0, m) if !m.is_substructural() => Ok(CopyStatus::Copyable),
        Sort::Val(_, m) if !m.is_substructural() => Ok(CopyStatus::NonCopyable),
        Sort::Val(_, _) => rigid_substructural_status(env, ctx, ty, 32),
    }
}

fn rigid_substructural_status(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    depth: usize,
) -> Result<CopyStatus, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Ok(CopyStatus::Unknown);
    }
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::DataTy { name, .. } => Ok(
            if env
                .get_inductive(name)
                .is_some_and(|d| d.mode.is_substructural() || d.level >= 1)
            {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            },
        ),
        Term::Global(g) => Ok(
            if let Some(d) = env.get(g)
                && d.body.is_none()
                && let Ok(Term::Sort(s)) = whnf(env, &d.ty, DEFAULT_FUEL)
                && (s.is_comp() || matches!(s, Sort::Val(u, m) if u >= 1 || m.is_substructural()))
            {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            },
        ),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            if *fst_mult != Usage::Zero {
                let s1 = ensure_sort(env, ctx, fst_ty)?;
                if copy_status(env, ctx, fst_ty, s1)? == CopyStatus::NonCopyable {
                    return Ok(CopyStatus::NonCopyable);
                }
            }
            let snd_non_copy = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                Ok(copy_status(env, ctx, snd_ty, s2)? == CopyStatus::NonCopyable)
            })?;
            Ok(if snd_non_copy {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            })
        }
        Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
            rigid_substructural_status(env, ctx, elem_ty, depth - 1)
        }
        Term::If {
            then_br, else_br, ..
        } => {
            let c1 = rigid_substructural_status(env, ctx, then_br, depth - 1)?;
            let c2 = rigid_substructural_status(env, ctx, else_br, depth - 1)?;
            Ok(
                if c1 == CopyStatus::NonCopyable && c2 == CopyStatus::NonCopyable {
                    CopyStatus::NonCopyable
                } else {
                    CopyStatus::Unknown
                },
            )
        }
        _ => Ok(CopyStatus::Unknown),
    }
}

fn borrow_field_ty(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    is_borrowed: bool,
    ty: Term,
) -> Result<Term, KernelError> {
    if !is_borrowed {
        return Ok(ty);
    }
    let s = ensure_sort(env, ctx, &ty)?;
    match copy_status(env, ctx, &ty, s)? {
        CopyStatus::Copyable => Ok(ty),
        CopyStatus::NonCopyable => Ok(Term::borrow_ty(ty)),
        CopyStatus::Unknown => Err(KernelError::SecondClassBorrowEscaped(
            "borrowed field has polymorphic/unknown copyability".into(),
            ty.into(),
        )),
    }
}

fn with_ctx_rollback<R>(ctx: &mut Vec<LocalEntry>, f: impl FnOnce(&mut Vec<LocalEntry>) -> R) -> R {
    let n0 = ctx.len();
    let r = f(ctx);
    ctx.truncate(n0);
    r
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

fn with_two_locals<R>(
    ctx: &mut Vec<LocalEntry>,
    a: (Usage, Term),
    b: (Usage, Term),
    f: impl FnOnce(&mut Vec<LocalEntry>) -> R,
) -> R {
    with_ctx_rollback(ctx, |ctx| {
        ctx.push(LocalEntry { mult: a.0, ty: a.1 });
        ctx.push(LocalEntry { mult: b.0, ty: b.1 });
        f(ctx)
    })
}

fn with_rec_locals<R>(
    ctx: &mut Vec<LocalEntry>,
    mult: Usage,
    arg_mult: Usage,
    arg_ty: &Term,
    ret_ty: &Term,
    f: impl FnOnce(&mut Vec<LocalEntry>) -> Result<R, KernelError>,
) -> Result<R, KernelError> {
    let fn_ty = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
    let shifted_arg = shift_bounded(arg_ty, 1, 0)?;
    with_two_locals(ctx, (Usage::Many, fn_ty), (arg_mult, shifted_arg), f)
}

fn check_expr(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    expected: &Term,
    mode: Usage,
) -> Result<UsageVec, KernelError> {
    let (ty, u) = infer(env, ctx, term, mode)?;
    if let Err(err) = expect_sub(env, ctx, &ty, expected) {
        if matches!(err, KernelError::TypeMismatch { .. })
            && is_whnf_redex(term)
            && let Term::Sort(s_exp) = &*whnf_if_redex(env, expected)?
            && ensure_sort(env, ctx, term)?.is_subsort_of(*s_exp)
        {
            return Ok(u);
        }
        return Err(err);
    }
    Ok(u)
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

fn borrow_wrap(wt: Term) -> Term {
    if matches!(wt, Term::BorrowTy(_)) {
        wt
    } else {
        Term::borrow_ty(wt)
    }
}

fn unwrap_borrow(env: &Env, ty: &Term) -> Result<(bool, Term), KernelError> {
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::BorrowTy(b) => Ok((true, whnf(env, b, DEFAULT_FUEL)?)),
        _ => Ok((false, w)),
    }
}

fn ensure_first_order(s: Sort, label: &str, ty: &Term) -> Result<(), KernelError> {
    match s {
        Sort::Prop | Sort::Val(_, _) => Ok(()),
        Sort::Comp(_, _) => Err(KernelError::FirstClassFunctionForbidden(
            label.into(),
            ty.clone().into(),
        )),
        Sort::Borrow(_) => Err(KernelError::SecondClassBorrowEscaped(
            label.into(),
            ty.clone().into(),
        )),
    }
}

fn ensure_no_borrow(s: Sort, label: &str, ty: &Term) -> Result<(), KernelError> {
    if s.is_borrow() {
        Err(KernelError::SecondClassBorrowEscaped(
            label.into(),
            ty.clone().into(),
        ))
    } else {
        Ok(())
    }
}

fn ensure_binding_mult(mult: Usage, ty: &Term, s: Sort) -> Result<(), KernelError> {
    if mult == Usage::Many && s.mode().is_substructural() {
        return Err(KernelError::SubstructuralRequiresLinearUsage(
            ty.clone().into(),
        ));
    }
    Ok(())
}

/// Check `term : expected` at CBV binder multiplicity `mult` under ambient `mode ∈ {Zero, One}`,
/// keeping internal `infer` strictly in `{Zero, One}` and scaling outer captures (`R7-S1-01`).
fn check_expr_cbv(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    expected: &Term,
    mode: Usage,
    mult: Usage,
    prop_lbl: &str,
) -> Result<UsageVec, KernelError> {
    if mode == Usage::Zero || mult == Usage::Zero {
        let _ = check_expr(env, ctx, term, expected, Usage::Zero)?;
        return Ok(UsageVec::zeros(ctx.len()));
    }
    let exp_s = ensure_sort(env, ctx, expected)?;
    let sc = if mult == Usage::Many && !copy_status(env, ctx, expected, exp_s)?.is_copyable() {
        Usage::Many
    } else {
        Usage::One
    };
    let u = check_expr(env, ctx, term, expected, Usage::One)?;
    forbid_prop_runtime_capture(env, ctx, Usage::One, exp_s, &u, prop_lbl)?;
    Ok(u.scale(sc))
}

fn try_infer_zero(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
) -> Result<Option<Term>, KernelError> {
    with_ctx_rollback(ctx, |ctx| match infer(env, ctx, term, Usage::Zero) {
        Ok((ty, _)) => Ok(Some(ty)),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        Err(_) => Ok(None),
    })
}

fn ok_or_fuel<T>(r: Result<T, KernelError>) -> Result<Option<T>, KernelError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        Err(_) => Ok(None),
    }
}

fn push_match_arm_fields(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ctor: &CtorDecl,
    type_args: &[Term],
    is_borrowed: bool,
    mode: Usage,
) -> Result<Vec<Usage>, KernelError> {
    // Stage entries first so any error leaves `ctx` completely untouched (`R3-S1-01`).
    let mut uses = Vec::with_capacity(ctor.fields.len());
    let mut entries = Vec::with_capacity(ctor.fields.len());
    let mut fuel = DEFAULT_FUEL;
    for (fi, (fm, ft)) in ctor.fields.iter().enumerate() {
        let fi_s = isize::try_from(fi).map_err(|_| KernelError::UnboundVar(0))?;
        let inst_raw = subst_params_bounded(ft, type_args, &mut fuel)?;
        let (u, bt) = if is_borrowed && *fm != Usage::Zero {
            let b_raw = borrow_field_ty(env, ctx, true, inst_raw)?;
            (mode * Usage::Many, shift_bounded(&b_raw, fi_s, 0)?)
        } else {
            (mode * *fm, shift_bounded(&inst_raw, fi_s, 0)?)
        };
        uses.push(u);
        entries.push(LocalEntry { mult: u, ty: bt });
    }
    ctx.extend(entries);
    Ok(uses)
}

fn term_any(term: &Term, depth: usize, pred: &mut impl FnMut(usize, &Term) -> bool) -> bool {
    let mut stack = vec![(term, depth)];
    while let Some((cur, d)) = stack.pop() {
        if pred(d, cur) {
            return true;
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta)));
            Ok::<(), ()>(())
        });
    }
    false
}

fn mentions_var(target: usize, term: &Term) -> bool {
    term_any(
        term,
        0,
        &mut |d, t| matches!(t, Term::Var(i) if *i == target.saturating_add(d)),
    )
}

fn check_captured_ctx_entries(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    u: &UsageVec,
    forbid_sub: bool,
    label: &str,
) -> Result<(), KernelError> {
    for (i, &ui) in u.0.iter().enumerate().take(ctx.len()) {
        if ui != Usage::Zero {
            let tail = ctx.split_off(i);
            let res = (|| {
                let e = &tail[0];
                let es = ensure_sort(env, ctx, &e.ty)?;
                ensure_first_order(es, label, &e.ty)?;
                if forbid_sub {
                    if !es.is_prop() && (e.mult == Usage::One || es.mode().is_substructural()) {
                        return check_mult(i, Usage::One, Usage::Zero);
                    }
                } else {
                    check_mult(i, e.mult, Usage::Many)?;
                }
                Ok(())
            })();
            ctx.extend(tail);
            res?;
        }
    }
    Ok(())
}

fn forbid_prop_runtime_capture(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    sort: Sort,
    u: &UsageVec,
    label: &str,
) -> Result<(), KernelError> {
    if mode == Usage::Zero || !sort.is_prop() {
        return Ok(());
    }
    check_captured_ctx_entries(env, ctx, u, true, label)
}

fn shift_bounded(term: &Term, delta: isize, cutoff: usize) -> Result<Term, KernelError> {
    if is_base_closed(term) {
        return Ok(term.clone());
    }
    let (tn, _, _, _) = term_nodes_and_var(term, None, MAX_SUBST_NODES)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    charge_infer_steps((tn / 8).max(1))?;
    Ok(term.shift(delta, cutoff))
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
    shift_bounded(ty, -dk, 0)
}

#[derive(Clone, Copy)]
enum PosTarget<'a> {
    Data(&'a str),
    Param(usize),
}

impl<'a> PosTarget<'a> {
    fn shift(self, d: usize) -> Option<Self> {
        match self {
            PosTarget::Data(n) => Some(PosTarget::Data(n)),
            PosTarget::Param(p) => p.checked_add(d).map(PosTarget::Param),
        }
    }
}

fn mentions_target(
    env: &Env,
    target: PosTarget<'_>,
    term: &Term,
    depth: usize,
) -> Result<bool, KernelError> {
    charge_infer_step()?;
    if depth == 0 {
        return Ok(true);
    }
    let w = match whnf_if_redex(env, term) {
        Ok(w) => w,
        Err(e @ KernelError::ReductionFuelExhausted) => return Err(e),
        Err(_) => return Ok(true),
    };
    match (&*w, target) {
        (Term::DataTy { name, .. }, PosTarget::Data(t)) if name == t => Ok(true),
        (Term::Var(i), PosTarget::Param(p)) if *i == p => Ok(true),
        _ => {
            enum Hit {
                Found,
                Err(KernelError),
            }
            match w.try_visit_children(&mut |d, c| {
                let Some(st) = target.shift(d) else {
                    return Err(Hit::Found);
                };
                if mentions_target(env, st, c, depth - 1).map_err(Hit::Err)? {
                    Err(Hit::Found)
                } else {
                    Ok(())
                }
            }) {
                Ok(()) => Ok(false),
                Err(Hit::Found) => Ok(true),
                Err(Hit::Err(e)) => Err(e),
            }
        }
    }
}

struct PosCheck<'a> {
    env: &'a Env,
    self_name: &'a str,
    self_params: usize,
}

impl<'a> PosCheck<'a> {
    fn new(env: &'a Env, self_name: &'a str, self_params: usize) -> Self {
        Self {
            env,
            self_name,
            self_params,
        }
    }

    fn under_binder(
        &self,
        target: PosTarget<'_>,
        bdepth: usize,
        body: &Term,
        depth: usize,
    ) -> Result<bool, KernelError> {
        let Some((st, nb)) = target.shift(1).zip(bdepth.checked_add(1)) else {
            return Ok(false);
        };
        self.strictly_pos(st, body, nb, depth)
    }

    fn strictly_pos(
        &self,
        target: PosTarget<'_>,
        term: &Term,
        bdepth: usize,
        depth: usize,
    ) -> Result<bool, KernelError> {
        charge_infer_step()?;
        if depth == 0 {
            return Ok(false);
        }
        let w = match whnf_if_redex(self.env, term) {
            Ok(w) => w,
            Err(e @ KernelError::ReductionFuelExhausted) => return Err(e),
            Err(_) => return Ok(false),
        };
        match &*w {
            Term::DataTy { name, args } if name == self.self_name => {
                let uniform = matches!(target, PosTarget::Param(_))
                    && args.len() == self.self_params
                    && args.iter().enumerate().all(|(i, a)| {
                        self.self_params
                            .checked_sub(1 + i)
                            .and_then(|base| base.checked_add(bdepth))
                            .is_some_and(|exp| matches!(a, Term::Var(v) if *v == exp))
                    });
                if uniform {
                    return Ok(true);
                }
                for a in args {
                    if mentions_target(self.env, target, a, depth - 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Term::DataTy { name, args } => {
                let Some(decl) = self.env.get_inductive(name) else {
                    return Ok(false);
                };
                if args.len() != decl.param_strictly_positive.len() {
                    return Ok(false);
                }
                for (a, &sp) in args.iter().zip(&decl.param_strictly_positive) {
                    let ok = if sp {
                        self.strictly_pos(target, a, bdepth, depth - 1)?
                    } else {
                        !mentions_target(self.env, target, a, depth - 1)?
                    };
                    if !ok {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Term::Pi {
                param_ty, body_ty, ..
            } => Ok(!mentions_target(self.env, target, param_ty, depth - 1)?
                && self.under_binder(target, bdepth, body_ty, depth - 1)?),
            Term::App { fun, arg } => Ok(!mentions_target(self.env, target, arg, depth - 1)?
                && self.strictly_pos(target, fun, bdepth, depth - 1)?),
            // Explicit whitelist of strictly-positive type formers (`R3-S1-02`).
            w if w.is_leaf() => Ok(true),
            Term::Sigma { fst_ty, snd_ty, .. } => {
                Ok(self.strictly_pos(target, fst_ty, bdepth, depth - 1)?
                    && self.under_binder(target, bdepth, snd_ty, depth - 1)?)
            }
            Term::ArrayTy { len, elem_ty } => {
                Ok(!mentions_target(self.env, target, len, depth - 1)?
                    && self.strictly_pos(target, elem_ty, bdepth, depth - 1)?)
            }
            Term::LazyTy(inner) | Term::BorrowTy(inner) | Term::IsFlat(inner) => {
                self.strictly_pos(target, inner, bdepth, depth - 1)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => Ok(!mentions_target(self.env, target, cond, depth - 1)?
                && self.strictly_pos(target, then_br, bdepth, depth - 1)?
                && self.strictly_pos(target, else_br, bdepth, depth - 1)?),
            other => Ok(!mentions_target(self.env, target, other, depth - 1)?),
        }
    }
}

fn term_nodes_and_var(
    term: &Term,
    target: Option<usize>,
    limit: usize,
) -> Option<(usize, usize, usize, bool)> {
    let mut stack = vec![(term, 0usize, 0usize)];
    let (mut nodes, mut hits, mut max_hit_or_ast_d, mut has_free) = (0usize, 0usize, 0usize, false);
    while let Some((cur, d, ast_d)) = stack.pop() {
        let weight = match cur {
            Term::StrVal(s) => 1 + s.len() / 64,
            Term::BytesVal(b) => 1 + b.len() / 64,
            _ => 1,
        };
        nodes = nodes.saturating_add(weight);
        if nodes > limit || ast_d > MAX_SUBST_DEPTH {
            return None;
        }
        if target.is_none() {
            max_hit_or_ast_d = max_hit_or_ast_d.max(ast_d);
        } else if let (Some(t), Term::Var(v)) = (target, cur) {
            if *v >= d {
                has_free = true;
            }
            if *v == t.saturating_add(d) {
                hits += 1;
                max_hit_or_ast_d = max_hit_or_ast_d.max(ast_d);
            }
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta), ast_d + 1));
            Ok::<(), ()>(())
        });
    }
    Some((nodes, hits, max_hit_or_ast_d, has_free))
}

fn subst_top_bounded_with_fuel(
    body: &Term,
    val: &Term,
    val_shift: isize,
    fuel: Option<&mut usize>,
) -> Result<(Term, bool), KernelError> {
    let (bn, hits, max_hit_d, has_free) = term_nodes_and_var(body, Some(0), MAX_SUBST_NODES)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    let out_nodes = if hits > 0 {
        let (vn, _, val_d, _) = term_nodes_and_var(val, None, MAX_SUBST_NODES)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        if max_hit_d.saturating_add(val_d) > MAX_SUBST_DEPTH {
            return Err(KernelError::ReductionFuelExhausted);
        }
        bn.saturating_add(hits.saturating_mul(vn))
    } else {
        bn
    };
    if out_nodes > MAX_SUBST_NODES {
        return Err(KernelError::ReductionFuelExhausted);
    }
    if let Some(f) = fuel {
        *f = f
            .checked_sub(out_nodes / 64)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        charge_infer_steps((out_nodes / 64).max(1))?;
    } else {
        charge_infer_steps((out_nodes / 16).max(1))?;
    }
    if hits == 0 {
        return Ok(if has_free {
            (body.shift(-1, 0), false)
        } else {
            (body.clone(), true)
        });
    }
    let res = if val_shift == 0 {
        body.subst_top(val)
    } else {
        body.subst_top(&val.shift(val_shift, 0))
    };
    Ok((res, false))
}

fn subst_top_bounded(body: &Term, val: &Term) -> Result<Term, KernelError> {
    Ok(subst_top_bounded_with_fuel(body, val, 0, None)?.0)
}

fn subst_params_bounded(ty: &Term, args: &[Term], fuel: &mut usize) -> Result<Term, KernelError> {
    if args.is_empty() || is_base_closed(ty) || matches!(ty, Term::Global(_)) {
        charge_term_work(ty, fuel)?;
        return Ok(ty.clone());
    }
    let k = args.len();
    *fuel = fuel
        .checked_sub(k / 8)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    args.iter()
        .rev()
        .enumerate()
        .try_fold(ty.clone(), |cur, (i, arg)| {
            Ok(subst_top_bounded_with_fuel(&cur, arg, (k - 1 - i) as isize, Some(fuel))?.0)
        })
}

fn is_prop(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<bool, KernelError> {
    with_ctx_rollback(ctx, |ctx| match ensure_sort(env, ctx, ty) {
        Ok(Sort::Prop) => Ok(true),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        _ => Ok(false),
    })
}

fn ensure_sort(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<Sort, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let s = match whnf(env, &sort, DEFAULT_FUEL)? {
        Term::Sort(s) => s,
        other => return Err(KernelError::ExpectedType(Box::new(other))),
    };
    // If `ty` is a WHNF redex whose syntactic sort is not already bottom (`Prop` / `Val(0, UNR)`),
    // refine its sort via `whnf(ty)` so `ensure_sort` is invariant under WHNF reduction (e.g.
    // dependent `If false UniqBuf UnitTy ~> UnitTy`, transparent aliases, `R7-S1-03b`).
    if is_whnf_redex(ty) && !matches!(s, Sort::Prop | Sort::Val(0, ResourceMode::UNRESTRICTED)) {
        let mut fuel = DEFAULT_FUEL;
        let w = whnf(env, ty, DEFAULT_FUEL)?;
        if !term_eq_metered(&w, ty, &mut fuel)? {
            let (ws, _) = infer(env, ctx, &w, Usage::Zero)?;
            if let Term::Sort(s2) = whnf(env, &ws, DEFAULT_FUEL)? {
                return Ok(s2);
            }
        }
    }
    Ok(s)
}

fn pi_sort(fn_mode: ResourceMode, s1: Sort, s2: Sort) -> Sort {
    if s2.is_prop() && !s1.is_borrow() && !fn_mode.is_substructural() {
        Sort::Prop
    } else {
        Sort::Comp(s1.level().max(s2.level()), fn_mode)
    }
}

fn sigma_sort(fst_mult: Usage, s1: Sort, s2: Sort) -> Sort {
    if s1.is_prop() && s2.is_prop() {
        Sort::Prop
    } else {
        let m1 = if fst_mult == Usage::Zero {
            ResourceMode::UNRESTRICTED
        } else {
            s1.mode()
        };
        Sort::Val(s1.level().max(s2.level()), m1.join(s2.mode()))
    }
}

fn shift_rec_state(
    rec_var: usize,
    arg_var: usize,
    subterms: &BTreeSet<usize>,
    k: usize,
) -> Result<(usize, usize, BTreeSet<usize>), KernelError> {
    let nr = rec_var
        .checked_add(k)
        .ok_or(KernelError::NonStructuralRecursion)?;
    let na = arg_var
        .checked_add(k)
        .ok_or(KernelError::NonStructuralRecursion)?;
    let subs = subterms
        .iter()
        .map(|&s| s.checked_add(k).ok_or(KernelError::NonStructuralRecursion))
        .collect::<Result<BTreeSet<_>, _>>()?;
    Ok((nr, na, subs))
}

/// Verify structural termination of `Rec`: every occurrence of `rec_var` in `body`
/// must be applied directly to a variable in `subterms` (bound by `Match` on `arg_var`
/// or transitively on a subterm of `arg_var`).
fn check_structural_rec(
    term: &Term,
    rec_var: usize,
    arg_var: usize,
    subterms: &BTreeSet<usize>,
    depth: usize,
) -> Result<(), KernelError> {
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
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
            check_structural_rec(scrutinee, rec_var, arg_var, subterms, depth - 1)?;
            check_structural_rec(ret_ty, rec_var, arg_var, subterms, depth - 1)?;
            let dec = matches!(&**scrutinee, Term::Var(v) if *v == arg_var || subterms.contains(v));
            for arm in arms {
                if arm.field_count > MAX_SUBST_NODES {
                    return Err(KernelError::ReductionFuelExhausted);
                }
                let (nr, na, mut subs) =
                    shift_rec_state(rec_var, arg_var, subterms, arm.field_count)?;
                if dec {
                    subs.extend(0..arm.field_count);
                }
                check_structural_rec(&arm.body, nr, na, &subs, depth - 1)?;
            }
            Ok(())
        }
        _ => term.try_visit_children(&mut |d, c| {
            if d == 0 {
                check_structural_rec(c, rec_var, arg_var, subterms, depth - 1)
            } else {
                let (nr, na, subs) = shift_rec_state(rec_var, arg_var, subterms, d)?;
                check_structural_rec(c, nr, na, &subs, depth - 1)
            }
        }),
    }
}

thread_local! {
    static INFER_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INFER_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn charge_infer_steps(delta: usize) -> Result<(), KernelError> {
    INFER_STEPS.with(|s| {
        let next = s.get().saturating_add(delta);
        if next > MAX_INFER_STEPS {
            return Err(KernelError::ReductionFuelExhausted);
        }
        s.set(next);
        Ok(())
    })
}

fn charge_infer_step() -> Result<(), KernelError> {
    charge_infer_steps(1)
}

struct DepthGuard;
impl DepthGuard {
    fn enter() -> Result<Self, KernelError> {
        let depth = INFER_DEPTH.with(|d| {
            let next = d.get() + 1;
            d.set(next);
            if next == 1 {
                INFER_STEPS.with(|s| s.set(0));
            }
            next
        });
        if depth > MAX_INFER_DEPTH {
            INFER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            return Err(KernelError::ReductionFuelExhausted);
        }
        Ok(DepthGuard)
    }
}
impl Drop for DepthGuard {
    fn drop(&mut self) {
        INFER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Core bidirectional/synthesis QTT judgment with stratified sorts:
/// `Γ ⊢ term : ty` consuming `UsageVec` when evaluated at ambient usage `mode`.
fn infer(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    debug_assert!(mode != Usage::Many);
    let _guard = DepthGuard::enter()?;
    charge_infer_step()?;

    // Iterate nested `Term::Let` chains on the heap so long `:seq` blocks never blow the Rust stack.
    if matches!(term, Term::Let { .. }) {
        return infer_let_chain(env, ctx, term, mode);
    }

    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
        Term::Sort(s) => Ok((
            Term::Sort(
                s.sort_of_sort()
                    .ok_or(KernelError::ReductionFuelExhausted)?,
            ),
            z(),
        )),
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy => {
            Ok((Term::Sort(Sort::TYPE0), z()))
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
            Ok((shift_bounded(&ctx[pos].ty, sd, 0)?, u))
        }

        Term::Global(name) => {
            let d = env
                .get(name)
                .ok_or_else(|| KernelError::UnknownGlobal(name.clone()))?;
            let mut fuel = DEFAULT_FUEL;
            Ok((clone_metered(&d.ty, &mut fuel)?, z()))
        }

        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s1)?;
            let s2 = with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, body_ty)?;
                ensure_no_borrow(s2, "Pi.return", body_ty)?;
                Ok(s2)
            })?;
            // `R17-S1-03`: forbid uninhabitable substructural `fn_mode` on `Prop`-codomain `Pi`
            // (makes `pi_sort` strictly sort-preserving under `SubTy`).
            if s2.is_prop() && fn_mode.is_substructural() {
                return Err(KernelError::SubstructuralRequiresLinearUsage(
                    body_ty.clone(),
                ));
            }
            let ps = pi_sort(*fn_mode, s1, s2);
            // `R17-S1-02`: `Prop`-sorted functions are erased and cannot declare `Usage::One` non-Prop params.
            if ps.is_prop() && *mult == Usage::One && !s1.is_prop() {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n,
                    declared: Usage::One,
                    consumed: Usage::Zero,
                });
            }
            Ok((Term::Sort(ps), z()))
        }

        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s1)?;
            let exp = mode * *mult;
            let (body_ty, mut body_u) = with_local(ctx, exp, (**param_ty).clone(), |ctx| {
                let (bt, bu) = infer(env, ctx, body, mode)?;
                let s2 = ensure_sort(env, ctx, &bt)?;
                ensure_no_borrow(s2, "Lam.return", &bt)?;
                // `BUG-K1`: forbid runtime capture of non-Prop linear/unique vars (both outer vars
                // under `Borrow -> Prop` `Comp(0)` lambdas and the param itself) inside a `Prop` body.
                forbid_prop_runtime_capture(env, ctx, mode, s2, &bu, "Prop.Lam")?;
                Ok((bt, bu))
            })?;
            let param_used = body_u.pop_last();
            if !(s1.is_prop() && exp == Usage::One) {
                check_mult(n, exp, param_used)?;
            }
            // `R15-S1-02`: encode one-shot/unique closure capture discipline in `Pi.fn_mode`.
            let mut cap_mode = ResourceMode::UNRESTRICTED;
            if mode != Usage::Zero {
                for (i, &used) in body_u.0.iter().enumerate().take(ctx.len()) {
                    if used != Usage::Zero {
                        let tail = ctx.split_off(i);
                        let m = (|| -> Result<ResourceMode, KernelError> {
                            let es = ensure_sort(env, ctx, &tail[0].ty)?;
                            if !es.is_prop()
                                && (tail[0].mult == Usage::One || es.mode().is_substructural())
                            {
                                Ok(ResourceMode::LINEAR.join(es.mode()))
                            } else {
                                Ok(ResourceMode::UNRESTRICTED)
                            }
                        })();
                        ctx.extend(tail);
                        cap_mode = cap_mode.join(m?);
                    }
                }
            }
            let fn_ty = Term::pi_mode(*mult, cap_mode, (**param_ty).clone(), body_ty);
            Ok((fn_ty, body_u))
        }

        Term::App { fun, arg } => {
            let (fun_ty, fun_u) = infer(env, ctx, fun, mode)?;
            let w = whnf(env, &fun_ty, DEFAULT_FUEL)?;
            let Term::Pi {
                mult,
                fn_mode,
                param_ty,
                body_ty,
            } = &w
            else {
                return Err(KernelError::ExpectedPi(Box::new(w)));
            };
            let s_param = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s_param)?;
            // `R17-S1-02`: defense-in-depth against unchecked `Prop`-sorted `Pi(One, non-Prop, Prop)` globals.
            if *mult == Usage::One
                && !s_param.is_prop()
                && pi_sort(
                    *fn_mode,
                    s_param,
                    with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                        ensure_sort(env, ctx, body_ty)
                    })?,
                )
                .is_prop()
            {
                return Err(KernelError::MultiplicityViolation {
                    binder_depth: n,
                    declared: Usage::One,
                    consumed: Usage::Zero,
                });
            }
            let arg_u = check_expr_cbv(env, ctx, arg, param_ty, mode, *mult, "App.Prop")?;
            Ok((subst_top_bounded(body_ty, arg)?, fun_u.add(&arg_u)))
        }

        Term::Let { .. } => unreachable!("handled iteratively above"),

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            ensure_binding_mult(*fst_mult, fst_ty, s1)?;
            if *fst_mult != Usage::Zero {
                ensure_first_order(s1, "Sigma.fst", fst_ty)?;
            } else {
                ensure_no_borrow(s1, "Sigma.fst", fst_ty)?;
            }
            let s2 = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                ensure_first_order(s2, "Sigma.snd", snd_ty)?;
                Ok(s2)
            })?;
            Ok((Term::Sort(sigma_sort(*fst_mult, s1, s2)), z()))
        }

        Term::Eq { ty, lhs, rhs } => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "Eq.ty", ty)?;
            check_expr(env, ctx, lhs, ty, Usage::Zero)?;
            check_expr(env, ctx, rhs, ty, Usage::Zero)?;
            Ok((Term::Sort(Sort::Prop), z()))
        }

        Term::Refl { ty, val } => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "Refl.ty", ty)?;
            check_expr(env, ctx, val, ty, Usage::Zero)?;
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                z(),
            ))
        }

        Term::BorrowTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            Ok((Term::Sort(Sort::Borrow(s.level())), z()))
        }

        Term::ArrayTy { len, elem_ty } => {
            let _ = check_expr(env, ctx, len, &Term::u64_ty(), Usage::Zero)?;
            let s = ensure_sort(env, ctx, elem_ty)?;
            ensure_first_order(s, "ArrayTy.elem", elem_ty)?;
            Ok((Term::Sort(s), z()))
        }
        Term::LazyTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            ensure_first_order(s, "LazyTy", inner)?;
            Ok((Term::Sort(s), z()))
        }
        Term::Force(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            let w = whnf(env, &ty, DEFAULT_FUEL)?;
            match &w {
                Term::LazyTy(inner) => Ok(((**inner).clone(), u)),
                _ => Err(KernelError::ExpectedLazy(Box::new(w))),
            }
        }
        Term::IsFlat(ty) => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "IsFlat", ty)?;
            Ok((Term::Sort(Sort::Prop), z()))
        }
        Term::FlatProof(ty) => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "FlatProof", ty)?;
            let mut flat_fuel = DEFAULT_FUEL;
            if !is_flat_in_ctx(env, ty, 32, &mut flat_fuel, &mut BTreeMap::new()) {
                return Err(KernelError::NotFlatType(ty.clone()));
            }
            Ok((Term::is_flat((**ty).clone()), z()))
        }

        Term::DataTy { .. }
        | Term::Ctor { .. }
        | Term::Match { .. }
        | Term::Rec { .. }
        | Term::Borrow { .. }
        | Term::TryAlt { .. } => infer_data_and_effects(env, ctx, term, mode),

        Term::Pair { .. }
        | Term::LetPair { .. }
        | Term::If { .. }
        | Term::PrimOp { .. }
        | Term::LazyVal(_) => infer_complex(env, ctx, term, mode),
    }
}

#[inline(never)]
fn infer_let_chain(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let base_n = ctx.len();
    let mut frames: Vec<(usize, Usage, &Term)> = Vec::new();
    let mut acc_u = UsageVec::zeros(base_n);
    let mut cur = term;
    let res = (|| -> Result<(Term, UsageVec), KernelError> {
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            charge_infer_steps((ctx.len() / 128).max(1))?;
            let s = ensure_sort(env, ctx, ty)?;
            ensure_binding_mult(*mult, ty, s)?;
            let bind_mode = mode * *mult;
            let val_u = check_expr_cbv(env, ctx, val, ty, mode, *mult, "Let.Prop")?;
            for (a, v) in acc_u.0.iter_mut().zip(val_u.0.iter()) {
                *a = *a + *v;
            }
            frames.push((ctx.len(), bind_mode, val));
            acc_u.0.push(Usage::Zero);
            ctx.push(LocalEntry {
                mult: bind_mode,
                ty: (**ty).clone(),
            });
            cur = body;
        }
        let (mut body_ty, body_u) = infer(env, ctx, cur, mode)?;
        for (a, b) in acc_u.0.iter_mut().zip(body_u.0.iter()) {
            *a = *a + *b;
        }
        let mut body_ty_closed = is_base_closed(&body_ty);
        while let Some((n_idx, bind_mode, val)) = frames.pop() {
            ctx.pop();
            check_mult(n_idx, bind_mode, acc_u.pop_last())?;
            if !body_ty_closed {
                let (next_ty, closed) = subst_top_bounded_with_fuel(&body_ty, val, 0, None)?;
                body_ty = next_ty;
                body_ty_closed = closed || is_base_closed(&body_ty);
            }
        }
        Ok((body_ty, acc_u))
    })();
    ctx.truncate(base_n);
    res
}

#[inline(never)]
fn infer_complex(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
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
            let s1 = ensure_sort(env, ctx, &fst_ty)?;
            ensure_binding_mult(sig_mult, &fst_ty, s1)?;
            if sig_mult != Usage::Zero {
                ensure_first_order(s1, "Pair.fst", &fst_ty)?;
            } else {
                ensure_no_borrow(s1, "Pair.fst", &fst_ty)?;
            }
            let u1 = check_expr_cbv(env, ctx, fst, &fst_ty, mode, *fst_mult, "Pair.fst")?;
            let exp_snd = subst_top_bounded(&snd_ty, fst)?;
            let s2 = ensure_sort(env, ctx, &exp_snd)?;
            ensure_first_order(s2, "Pair.snd", &exp_snd)?;
            let sm = sigma_snd_usage(env, ctx, Usage::One, *fst_mult, &exp_snd, s2)?;
            let u2 = check_expr_cbv(env, ctx, snd, &exp_snd, mode, sm, "Pair.snd")?;
            Ok(((**sigma_ty).clone(), u1.add(&u2)))
        }

        Term::LetPair { pair, body } => {
            let (pair_ty, pair_u) = infer(env, ctx, pair, mode)?;
            let pair_s = ensure_sort(env, ctx, &pair_ty)?;
            forbid_prop_runtime_capture(env, ctx, mode, pair_s, &pair_u, "LetPair.pair")?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &pair_ty)?;
            let s1 = ensure_sort(env, ctx, &fst_ty)?;
            ensure_binding_mult(fst_mult, &fst_ty, s1)?;
            let fst_use = mode * fst_mult;
            let (body_ty, mut body_u, snd_use) = with_local(ctx, fst_use, *fst_ty, |ctx| {
                let s2 = ensure_sort(env, ctx, &snd_ty)?;
                let su = sigma_snd_usage(env, ctx, mode, fst_mult, &snd_ty, s2)?;
                with_local(ctx, su, *snd_ty, |ctx| infer(env, ctx, body, mode))
                    .map(|(bt, bu)| (bt, bu, su))
            })?;
            check_mult(n + 1, snd_use, body_u.pop_last())?;
            check_mult(n, fst_use, body_u.pop_last())?;
            let res_ty = pop_type(&body_ty, 2)?;
            // Forbid eliminating a `Prop`-sorted `Sigma` into non-`Prop` (`R14-S1-02`).
            if pair_s.is_prop() && !ensure_sort(env, ctx, &res_ty)?.is_prop() {
                return Err(KernelError::TypeMismatch {
                    expected: Box::new(Term::prop()),
                    found: Box::new(res_ty),
                });
            }
            Ok((res_ty, pair_u.add(&body_u)))
        }

        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let cond_u = check_expr(env, ctx, cond, &Term::BoolTy, mode)?;
            let (then_ty, then_u) = infer(env, ctx, then_br, mode)?;
            let (else_ty, else_u) = infer(env, ctx, else_br, mode)?;
            let mut fuel = DEFAULT_FUEL;
            let res_ty = join_types(env, ctx, &then_ty, &else_ty, &mut fuel, MAX_WHNF_DEPTH)?;
            let joined = join_branch_usages(ctx, &then_u, &else_u)?;
            Ok((res_ty, cond_u.add(&joined)))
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

        Term::LazyVal(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            let s = ensure_sort(env, ctx, &ty)?;
            ensure_first_order(s, "LazyVal", &ty)?;
            forbid_prop_runtime_capture(env, ctx, mode, s, &u, "LazyVal.Prop")?;
            check_captured_ctx_entries(env, ctx, &u, false, "LazyVal.capture")?;
            Ok((Term::lazy_ty(ty), u))
        }

        _ => unreachable!(),
    }
}

#[inline(never)]
fn infer_data_and_effects(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
        Term::DataTy { name, args } => {
            let decl = ind(env, name)?;
            check_arity(format!("DataTy::{name}"), decl.params.len(), args.len())?;
            let mut fuel = DEFAULT_FUEL;
            for (i, (arg, (_, pty))) in args.iter().zip(decl.params.iter()).enumerate() {
                let exp_pty = subst_params_bounded(pty, &args[..i], &mut fuel)?;
                let _ = check_expr(env, ctx, arg, &exp_pty, Usage::Zero)?;
            }
            Ok((Term::Sort(Sort::Val(decl.level, decl.mode)), z()))
        }

        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            let decl = ind(env, data_name)?;
            let ctor = ctor(decl, *ctor_idx)?;
            let lbl = format!("Ctor::{data_name}::{}", ctor.name);
            check_arity(&lbl, decl.params.len(), type_args.len())?;
            check_arity(&lbl, ctor.fields.len(), fields.len())?;
            let res_ty = Term::DataTy {
                name: data_name.clone(),
                args: type_args.clone(),
            };
            let _ = ensure_sort(env, ctx, &res_ty)?;
            let mut fuel = DEFAULT_FUEL;
            let mut total_u = z();
            for (fv, (fm, ft)) in fields.iter().zip(&ctor.fields) {
                let exp = subst_params_bounded(ft, type_args, &mut fuel)?;
                let fu = check_expr_cbv(env, ctx, fv, &exp, mode, *fm, "Ctor.Prop")?;
                total_u = total_u.add(&fu);
            }
            Ok((res_ty, total_u))
        }

        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            let _ = ensure_sort(env, ctx, ret_ty)?;
            let (scrut_ty, scrut_u) = infer(env, ctx, scrutinee, mode)?;
            let (is_borrowed, inner) = unwrap_borrow(env, &scrut_ty)?;
            let Term::DataTy {
                name: data_name,
                args: type_args,
            } = &inner
            else {
                return Err(KernelError::ExpectedInductive(Box::new(inner)));
            };
            let decl = ind(env, data_name)?;
            let mut covered = vec![false; decl.ctors.len()];
            let mut joined_arms: Option<UsageVec> = None;

            for arm in arms {
                let ctor = ctor(decl, arm.ctor_idx)?;
                if covered[arm.ctor_idx] {
                    return Err(KernelError::UnknownCtor(data_name.clone(), arm.ctor_idx));
                }
                check_arity(
                    format!("Match::{data_name}::{}", ctor.name),
                    ctor.fields.len(),
                    arm.field_count,
                )?;
                covered[arm.ctor_idx] = true;
                let (field_uses, mut arm_u) = with_ctx_rollback(ctx, |ctx| {
                    let field_uses =
                        push_match_arm_fields(env, ctx, ctor, type_args, is_borrowed, mode)?;
                    let (arm_ty, arm_u) = infer(env, ctx, &arm.body, mode)?;
                    let fk =
                        isize::try_from(arm.field_count).map_err(|_| KernelError::UnboundVar(0))?;
                    expect_sub(env, ctx, &arm_ty, &shift_bounded(ret_ty, fk, 0)?)?;
                    Ok((field_uses, arm_u))
                })?;
                for &exp in field_uses.iter().rev() {
                    check_mult(n, exp, arm_u.pop_last())?;
                }
                joined_arms = Some(match joined_arms {
                    None => arm_u,
                    Some(prev) => join_branch_usages(ctx, &prev, &arm_u)?,
                });
            }
            if let Some(missing_ctor) = covered.iter().position(|c| !*c) {
                return Err(KernelError::NonExhaustiveMatch(
                    data_name.clone(),
                    missing_ctor,
                ));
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
            let fn_s = ensure_sort(env, ctx, &fn_ty)?;
            let arg_use = mode * *mult;
            let body_u = with_rec_locals(ctx, *mult, arg_use, arg_ty, ret_ty, |ctx| {
                let (body_ty, mut body_u) = infer(env, ctx, body, mode)?;
                let body_s = ensure_sort(env, ctx, &body_ty)?;
                forbid_prop_runtime_capture(env, ctx, mode, body_s, &body_u, "Prop.Rec")?;
                check_mult(n + 1, arg_use, body_u.pop_last())?;
                let _ = body_u.pop_last();
                expect_sub(env, ctx, &body_ty, &shift_bounded(ret_ty, 1, 1)?)?;
                Ok(body_u)
            })?;
            check_structural_rec(body, 1, 0, &BTreeSet::new(), MAX_WHNF_DEPTH)?;
            for (i, e) in ctx.iter().enumerate() {
                if body_u.0[i] != Usage::Zero {
                    check_mult(i, e.mult, Usage::Many)?;
                }
            }
            forbid_prop_runtime_capture(env, ctx, mode, fn_s, &body_u, "Prop.Rec")?;
            Ok((fn_ty, body_u))
        }

        Term::Borrow { target, obs, cont } => {
            let (target_ty, target_u) = infer(env, ctx, target, mode)?;
            let target_s = ensure_sort(env, ctx, &target_ty)?;
            forbid_prop_runtime_capture(env, ctx, mode, target_s, &target_u, "Borrow.target")?;
            let borrow_ty = borrow_wrap(whnf(env, &target_ty, DEFAULT_FUEL)?);
            let (obs_ty, mut obs_u) = with_local(ctx, mode * Usage::Many, borrow_ty, |ctx| {
                infer(env, ctx, obs, mode)
            })?;
            let _ = obs_u.pop_last();
            if mentions_var(0, &obs_ty) {
                return Err(KernelError::SecondClassBorrowEscaped(
                    "Borrow.obs".into(),
                    obs_ty.into(),
                ));
            }
            let obs_ty_outer = shift_bounded(&obs_ty, -1, 0)?;
            let obs_s = ensure_sort(env, ctx, &obs_ty_outer)?;
            ensure_first_order(obs_s, "Borrow.obs", &obs_ty_outer)?;
            forbid_prop_runtime_capture(env, ctx, mode, obs_s, &obs_u, "Borrow.obs")?;
            let target_use = if copy_status(env, ctx, &target_ty, target_s)?.is_copyable() {
                mode * Usage::Many
            } else {
                mode
            };
            let res_use = if obs_s.is_prop() {
                Usage::Zero
            } else if copy_status(env, ctx, &obs_ty_outer, obs_s)?.is_copyable() {
                mode * Usage::Many
            } else {
                mode
            };
            let (cont_ty, mut cont_u) = with_two_locals(
                ctx,
                (target_use, target_ty),
                (res_use, shift_bounded(&obs_ty_outer, 1, 0)?),
                |ctx| infer(env, ctx, cont, mode),
            )?;
            check_mult(n + 1, res_use, cont_u.pop_last())?;
            check_mult(n, target_use, cont_u.pop_last())?;
            Ok((pop_type(&cont_ty, 2)?, target_u.add(&obs_u).add(&cont_u)))
        }

        Term::TryAlt { primary, fallback } => {
            let (t1, u1) = infer(env, ctx, primary, mode)?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &t1)?;
            if fst_mult != Usage::Many {
                return Err(KernelError::ExpectedSigma(Box::new(t1)));
            }
            expect_eq(env, ctx, &fst_ty, &Term::BoolTy)?;
            if mode != Usage::Zero {
                let fail_snd = subst_top_bounded(&snd_ty, &Term::BoolVal(false))?;
                let fail_s = ensure_sort(env, ctx, &fail_snd)?;
                if !fail_s.is_prop() && !copy_status(env, ctx, &fail_snd, fail_s)?.is_copyable() {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(
                        fail_snd.into(),
                    ));
                }
            }
            let u2 = check_expr(env, ctx, fallback, &t1, mode)?;
            for i in 0..ctx.len() {
                if u1.0[i] != Usage::Zero || u2.0[i] != Usage::Zero {
                    let tail = ctx.split_off(i);
                    let bad = (|| -> Result<bool, KernelError> {
                        let es = ensure_sort(env, ctx, &tail[0].ty)?;
                        Ok(es.mode().is_unique() || (tail[0].mult == Usage::One && es.is_comp()))
                    })();
                    ctx.extend(tail);
                    if bad? {
                        return Err(KernelError::UniqueCapturedInSpeculation(i));
                    }
                }
            }
            Ok((t1, join_branch_usages(ctx, &u1, &u2)?))
        }

        _ => unreachable!(),
    }
}

fn sigma_snd_usage(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    fst_mult: Usage,
    snd_ty: &Term,
    s2: Sort,
) -> Result<Usage, KernelError> {
    if s2.is_prop() {
        Ok(Usage::Zero)
    } else if fst_mult == Usage::Many && copy_status(env, ctx, snd_ty, s2)?.is_copyable() {
        Ok(mode * Usage::Many)
    } else {
        Ok(mode)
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

fn charge_fuel_and_step(fuel: &mut usize, cost: usize) -> Result<(), KernelError> {
    if cost > 0 {
        *fuel = fuel
            .checked_sub(cost)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        charge_infer_steps(cost)?;
    }
    Ok(())
}

fn charge_term_work(t: &Term, fuel: &mut usize) -> Result<(), KernelError> {
    let mut stack = vec![t];
    let (mut nodes, mut bytes) = (0usize, 0usize);
    while let Some(cur) = stack.pop() {
        nodes += 1;
        match cur {
            Term::StrVal(s) => bytes = bytes.saturating_add(s.len()),
            Term::BytesVal(b) => bytes = bytes.saturating_add(b.len()),
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
        if nodes >= 16 || bytes >= 64 {
            let cost = nodes / 16 + bytes / 64;
            nodes %= 16;
            bytes %= 64;
            charge_fuel_and_step(fuel, cost)?;
        }
    }
    Ok(())
}

fn term_eq_metered(a: &Term, b: &Term, fuel: &mut usize) -> Result<bool, KernelError> {
    if core::ptr::eq(a, b) {
        return Ok(true);
    }
    let mut stack = vec![(a, b)];
    let (mut nodes, mut ca, mut cb) = (0usize, Vec::new(), Vec::new());
    while let Some((x, y)) = stack.pop() {
        if core::ptr::eq(x, y) {
            continue;
        }
        nodes += 1;
        if nodes.is_multiple_of(16) {
            charge_fuel_and_step(fuel, 1)?;
        }
        match (x, y) {
            (Term::StrVal(s1), Term::StrVal(s2)) => {
                if s1.len() == s2.len() {
                    charge_fuel_and_step(fuel, s1.len() / 64)?;
                }
                if s1 != s2 {
                    return Ok(false);
                }
            }
            (Term::BytesVal(b1), Term::BytesVal(b2)) => {
                if b1.len() == b2.len() {
                    charge_fuel_and_step(fuel, b1.len() / 64)?;
                }
                if b1 != b2 {
                    return Ok(false);
                }
            }
            _ => {
                if !x.same_shallow(y) {
                    return Ok(false);
                }
                if !x.is_leaf() {
                    push_children(x, &mut ca);
                    push_children(y, &mut cb);
                    while let (Some(c1), Some(c2)) = (ca.pop(), cb.pop()) {
                        stack.push((c1, c2));
                    }
                }
            }
        }
    }
    Ok(true)
}

fn cow_into_owned_metered(c: Cow<'_, Term>, fuel: &mut usize) -> Result<Term, KernelError> {
    match c {
        Cow::Owned(t) => Ok(t),
        Cow::Borrowed(t) => {
            charge_term_work(t, fuel)?;
            Ok(t.clone())
        }
    }
}

fn clone_metered(t: &Term, fuel: &mut usize) -> Result<Term, KernelError> {
    charge_term_work(t, fuel)?;
    Ok(t.clone())
}

/// Fuel-bounded weak head normal form reduction (never unfolds opaque globals;
/// shares a single mutable fuel budget across all sub-branches, `R3-S1-05`, and
/// charges `INFER_STEPS` so repeated `whnf` calls cannot churn memory, `R7-S1-08`, `R9-S1-04`).
pub fn whnf(env: &Env, term: &Term, mut fuel: usize) -> Result<Term, KernelError> {
    let _guard = DepthGuard::enter()?;
    let res = whnf_cow(env, term, &mut fuel, MAX_WHNF_DEPTH)?;
    cow_into_owned_metered(res, &mut fuel)
}

#[inline(never)]
fn whnf_primop(
    env: &Env,
    op: PrimOp,
    args: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<Term, KernelError> {
    let mut red = Vec::with_capacity(args.len());
    for (i, a) in args.iter().enumerate() {
        if matches!(op, PrimOp::IntExact(_, _)) && i == 2 {
            red.push(clone_metered(a, fuel)?);
        } else {
            let wa = whnf_cow(env, a, fuel, depth - 1)?;
            red.push(cow_into_owned_metered(wa, fuel)?);
        }
    }
    let out_b = if op.is_fixed_work() {
        0
    } else {
        match (op, red.as_slice()) {
            (PrimOp::StrConcat, [Term::StrVal(x), Term::StrVal(y)]) => {
                x.len().saturating_add(y.len())
            }
            (PrimOp::BytesConcat, [Term::BytesVal(x), Term::BytesVal(y)]) => {
                x.len().saturating_add(y.len())
            }
            (PrimOp::BytesPushLe(k), [Term::BytesVal(b), _]) => {
                b.len().saturating_add(k.byte_len())
            }
            (
                PrimOp::BytesSlice,
                [
                    Term::BytesVal(b),
                    Term::IntVal(IntKind::U64, s),
                    Term::IntVal(IntKind::U64, l),
                ],
            ) => {
                let st = usize::try_from(*s).unwrap_or(b.len()).min(b.len());
                usize::try_from(*l)
                    .unwrap_or(b.len())
                    .min(b.len().saturating_sub(st))
            }
            (PrimOp::BytesEq, [Term::BytesVal(x), Term::BytesVal(y)]) if x.len() == y.len() => {
                x.len()
            }
            _ => 0,
        }
    };
    if out_b > MAX_WHNF_CONCAT_BYTES {
        return Err(KernelError::ReductionFuelExhausted);
    }
    charge_fuel_and_step(fuel, out_b / 64)?;
    Ok(op.eval_const(&red).unwrap_or_else(|| Term::prim(op, red)))
}

enum WhnfStep {
    Continue(Term),
    Done(Term),
}

#[inline(never)]
fn whnf_app(
    env: &Env,
    fun: &Term,
    arg: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    let wf = whnf_cow(env, fun, fuel, depth - 1)?;
    match &*wf {
        Term::Lam { body, .. } => Ok(WhnfStep::Continue(
            subst_top_bounded_with_fuel(body, arg, 0, Some(fuel))?.0,
        )),
        Term::Rec { body, .. } => {
            let wa = whnf_cow(env, arg, fuel, depth - 1)?;
            if matches!(&*wa, Term::Ctor { .. }) {
                let r_clone = clone_metered(&wf, fuel)?;
                let a_own = cow_into_owned_metered(wa, fuel)?;
                Ok(WhnfStep::Continue(subst_params_bounded(
                    body,
                    &[r_clone, a_own],
                    fuel,
                )?))
            } else {
                Ok(WhnfStep::Done(Term::app(
                    cow_into_owned_metered(wf, fuel)?,
                    cow_into_owned_metered(wa, fuel)?,
                )))
            }
        }
        _ => Ok(WhnfStep::Done(Term::app(
            cow_into_owned_metered(wf, fuel)?,
            clone_metered(arg, fuel)?,
        ))),
    }
}

#[inline(never)]
fn whnf_if_letpair(
    env: &Env,
    cur: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    match cur {
        Term::LetPair { pair, body } => {
            let wp = whnf_cow(env, pair, fuel, depth - 1)?;
            if let Term::Pair { fst, snd, .. } = &*wp {
                let f = clone_metered(fst, fuel)?;
                let s = clone_metered(snd, fuel)?;
                Ok(WhnfStep::Continue(subst_params_bounded(
                    body,
                    &[f, s],
                    fuel,
                )?))
            } else {
                Ok(WhnfStep::Done(Term::let_pair(
                    cow_into_owned_metered(wp, fuel)?,
                    clone_metered(body, fuel)?,
                )))
            }
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let wc = whnf_cow(env, cond, fuel, depth - 1)?;
            match &*wc {
                Term::BoolVal(true) => Ok(WhnfStep::Continue(clone_metered(then_br, fuel)?)),
                Term::BoolVal(false) => Ok(WhnfStep::Continue(clone_metered(else_br, fuel)?)),
                _ => Ok(WhnfStep::Done(Term::If {
                    cond: cow_into_owned_metered(wc, fuel)?.into(),
                    then_br: clone_metered(then_br, fuel)?.into(),
                    else_br: clone_metered(else_br, fuel)?.into(),
                })),
            }
        }
        _ => unreachable!(),
    }
}

#[inline(never)]
fn whnf_match_try(
    env: &Env,
    cur: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    match cur {
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            let ws = whnf_cow(env, scrutinee, fuel, depth - 1)?;
            if let Term::Ctor {
                ctor_idx, fields, ..
            } = &*ws
                && let Some(arm) = arms.iter().find(|a| a.ctor_idx == *ctor_idx)
            {
                Ok(WhnfStep::Continue(subst_params_bounded(
                    &arm.body, fields, fuel,
                )?))
            } else {
                let s_own = cow_into_owned_metered(ws, fuel)?;
                let r_own = clone_metered(ret_ty, fuel)?;
                for arm in arms {
                    charge_term_work(&arm.body, fuel)?;
                }
                Ok(WhnfStep::Done(Term::Match {
                    scrutinee: s_own.into(),
                    ret_ty: r_own.into(),
                    arms: arms.clone(),
                }))
            }
        }
        Term::TryAlt { primary, fallback } => {
            let wp = whnf_cow(env, primary, fuel, depth - 1)?;
            if let Term::Pair { fst, .. } = &*wp {
                match &*whnf_cow(env, fst, fuel, depth - 1)? {
                    Term::BoolVal(true) => {
                        return Ok(WhnfStep::Done(cow_into_owned_metered(wp, fuel)?));
                    }
                    Term::BoolVal(false) => {
                        return Ok(WhnfStep::Continue(clone_metered(fallback, fuel)?));
                    }
                    _ => {}
                }
            }
            Ok(WhnfStep::Done(Term::try_alt(
                cow_into_owned_metered(wp, fuel)?,
                clone_metered(fallback, fuel)?,
            )))
        }
        _ => unreachable!(),
    }
}

fn whnf_cow<'a>(
    env: &'a Env,
    term: &'a Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<Cow<'a, Term>, KernelError> {
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let mut cur = Cow::Borrowed(term);
    loop {
        if *fuel == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        *fuel -= 1;
        charge_infer_step()?;
        let step = match &*cur {
            Term::Global(name) => match env.get(name).and_then(|d| d.body.as_ref()) {
                Some(body) => {
                    cur = Cow::Borrowed(body);
                    continue;
                }
                None => return Ok(cur),
            },
            Term::Let { val, body, .. } => {
                WhnfStep::Continue(subst_top_bounded_with_fuel(body, val, 0, Some(fuel))?.0)
            }
            Term::App { fun, arg } => whnf_app(env, fun, arg, fuel, depth)?,
            Term::LetPair { .. } | Term::If { .. } => whnf_if_letpair(env, &cur, fuel, depth)?,
            Term::PrimOp { op, args } => {
                return Ok(Cow::Owned(whnf_primop(env, *op, args, fuel, depth)?));
            }
            Term::Force(expr) => {
                let wf = whnf_cow(env, expr, fuel, depth - 1)?;
                if let Term::LazyVal(inner) = &*wf {
                    WhnfStep::Continue(clone_metered(inner, fuel)?)
                } else {
                    return Ok(Cow::Owned(Term::force(cow_into_owned_metered(wf, fuel)?)));
                }
            }
            Term::Match { .. } | Term::TryAlt { .. } => whnf_match_try(env, &cur, fuel, depth)?,
            _ => return Ok(cur),
        };
        match step {
            WhnfStep::Continue(next) => cur = Cow::Owned(next),
            WhnfStep::Done(done) => return Ok(Cow::Owned(done)),
        }
    }
}

fn eq_slice(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &[Term],
    b: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !def_eq_inner(env, ctx, x, y, fuel, depth)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn as_binder(t: &Term) -> Option<(u8, Usage, &Term, &Term)> {
    match t {
        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => Some((10 + fn_mode.tag(), *mult, param_ty, body_ty)),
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

fn as_subterms(t: &Term) -> Option<(u8, usize, [&Term; 3])> {
    const D: &Term = &Term::UnitTy;
    match t {
        Term::LazyTy(x) => Some((0, 1, [x, D, D])),
        Term::LazyVal(x) => Some((1, 1, [x, D, D])),
        Term::Force(x) => Some((2, 1, [x, D, D])),
        Term::IsFlat(x) => Some((3, 1, [x, D, D])),
        Term::BorrowTy(x) => Some((4, 1, [x, D, D])),
        Term::ArrayTy { len: a, elem_ty: b } => Some((6, 2, [a, b, D])),
        Term::TryAlt {
            primary: a,
            fallback: b,
        } => Some((7, 2, [a, b, D])),
        Term::If {
            cond: a,
            then_br: b,
            else_br: c,
        } => Some((9, 3, [a, b, c])),
        _ => None,
    }
}

/// Stratified subtyping preorder `a <: b` extending `def_eq` with sort subsorting
/// (`Val(u, m1) <: Val(u, m2)`, `Val(u, m1) <: Comp(u, m2)`, `Comp(u, m1) <: Comp(u, m2)` for `m1 ⊆ m2`)
/// and contravariant/covariant `Pi`.
fn sub_ty_inner(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    if term_eq_metered(&wa, &wb, fuel)? {
        return Ok(true);
    }
    match (&*wa, &*wb) {
        (Term::Sort(s1), Term::Sort(s2)) => Ok(s1.is_subsort_of(*s2)),
        (
            Term::Pi {
                mult: m1,
                fn_mode: fm1,
                param_ty: p1,
                body_ty: b1,
            },
            Term::Pi {
                mult: m2,
                fn_mode: fm2,
                param_ty: p2,
                body_ty: b2,
            },
        ) => Ok(fm1.is_subset_of(*fm2)
            && m1 == m2
            && (fm1.is_substructural()
                || !fm2.is_substructural()
                || matches!(try_infer_zero(env, ctx, &wa)?, Some(Term::Sort(s)) if !s.is_prop()))
            && sub_ty_inner(env, ctx, p2, p1, fuel, depth - 1)?
            && with_local(ctx, *m2, clone_metered(p2, fuel)?, |ctx| {
                sub_ty_inner(env, ctx, b1, b2, fuel, depth - 1)
            })?),
        _ => def_eq_after_whnf(env, ctx, &wa, &wb, fuel, depth - 1),
    }
}

/// Least upper bound of two branch types in `Term::If` under stratified subsorting.
fn join_types(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<Term, KernelError> {
    if sub_ty_inner(env, ctx, b, a, fuel, depth)? {
        return Ok(a.clone());
    }
    if sub_ty_inner(env, ctx, a, b, fuel, depth)? {
        return Ok(b.clone());
    }
    let _guard = DepthGuard::enter()?;
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    match (&*wa, &*wb) {
        (Term::Sort(s1), Term::Sort(s2)) if s1.join(*s2).is_some() => {
            Ok(Term::Sort(s1.join(*s2).unwrap()))
        }
        (
            Term::Pi {
                mult: m1,
                fn_mode: fm1,
                param_ty: p1,
                body_ty: b1,
            },
            Term::Pi {
                mult: m2,
                fn_mode: fm2,
                param_ty: p2,
                body_ty: b2,
            },
        ) if m1 == m2
            && (fm1.is_substructural() == fm2.is_substructural()
                || matches!(
                    try_infer_zero(env, ctx, if fm1.is_substructural() { &wb } else { &wa })?,
                    Some(Term::Sort(s)) if !s.is_prop()
                ))
            && def_eq_inner(env, ctx, p1, p2, fuel, depth - 1)? =>
        {
            let p1_c = clone_metered(p1, fuel)?;
            let jb = with_local(ctx, *m1, p1_c.clone(), |ctx| {
                join_types(env, ctx, b1, b2, fuel, depth - 1)
            })?;
            Ok(Term::pi_mode(*m1, fm1.join(*fm2), p1_c, jb))
        }
        _ => Err(KernelError::TypeMismatch {
            expected: Box::new(a.clone()),
            found: Box::new(b.clone()),
        }),
    }
}

/// Definitional equality with shared mutable fuel budget, WHNF reduction, lambda-eta, and `Prop` irrelevance.
fn def_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    mut fuel: usize,
) -> Result<bool, KernelError> {
    def_eq_inner(env, ctx, a, b, &mut fuel, MAX_WHNF_DEPTH)
}

fn def_eq_inner(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    if term_eq_metered(&wa, &wb, fuel)? {
        return Ok(true);
    }
    def_eq_after_whnf(env, ctx, &wa, &wb, fuel, depth - 1)
}

/// Type-directed definitional equality `a ≡ b : ty` (`R15-S1-03`, `R15-S1-04`),
/// invariant under stratified `Pi` subtyping (`Prop` irrelevance, `Pi` eta, subsingleton & struct eta).
fn def_eq_at(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let wt = whnf_cow(env, ty, fuel, MAX_WHNF_DEPTH)?;
    if is_prop(env, ctx, &wt)? {
        return Ok(true);
    }
    match &*wt {
        Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } => {
            let (wa, wb) = (
                whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
                whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
            );
            if term_eq_metered(&wa, &wb, fuel)? {
                return Ok(true);
            }
            def_eq_pi_eta(
                env,
                ctx,
                *mult,
                param_ty,
                body_ty,
                &wa,
                &wb,
                fuel,
                depth - 1,
            )
        }
        Term::DataTy { name, args } => {
            if is_def_subsingleton(env, ctx, &wt, fuel, depth - 1)? {
                return Ok(true);
            }
            let (wa, wb) = (
                whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
                whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
            );
            if term_eq_metered(&wa, &wb, fuel)?
                || def_eq_structural(env, ctx, &wa, &wb, fuel, depth - 1)?
            {
                return Ok(true);
            }
            def_eq_struct_eta(env, ctx, &wa, &wb, name, args, fuel, depth - 1)
        }
        _ => def_eq_inner(env, ctx, a, b, fuel, depth - 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn def_eq_pi_eta(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mult: Usage,
    param_ty: &Term,
    body_ty: &Term,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let p_owned = clone_metered(param_ty, fuel)?;
    with_local(ctx, mult, p_owned, |ctx| {
        let apply_v0 = |t: &Term, fuel: &mut usize| -> Result<Term, KernelError> {
            match t {
                Term::Lam { body, .. } => clone_metered(body, fuel),
                other => Ok(Term::app(shift_bounded(other, 1, 0)?, Term::Var(0))),
            }
        };
        let fa = apply_v0(wa, fuel)?;
        let fb = apply_v0(wb, fuel)?;
        def_eq_at(env, ctx, body_ty, &fa, &fb, fuel, depth)
    })
}

fn def_eq_after_whnf(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if def_eq_structural(env, ctx, wa, wb, fuel, depth)? {
        return Ok(true);
    }
    // Fall back to type-directed `Prop` irrelevance, `Pi` eta, or Lean-style structure eta
    // whenever `wa` and `wb` share a common supertype via `join_types` (`R15-S1-03`, `R15-S1-04`).
    if let Some(ta) = try_infer_zero(env, ctx, wa)?
        && let Some(tb) = try_infer_zero(env, ctx, wb)?
    {
        let ty_lub = if def_eq_inner(env, ctx, &ta, &tb, fuel, depth)? {
            Some(ta)
        } else {
            match join_types(env, ctx, &ta, &tb, fuel, depth) {
                Ok(t) => Some(t),
                Err(KernelError::ReductionFuelExhausted) => {
                    return Err(KernelError::ReductionFuelExhausted);
                }
                Err(_) => None,
            }
        };
        if let Some(ty) = ty_lub {
            let wt = whnf_cow(env, &ty, fuel, MAX_WHNF_DEPTH)?;
            if is_prop(env, ctx, &wt)? {
                return Ok(true);
            }
            match &*wt {
                Term::DataTy { name, args } => {
                    if is_def_subsingleton(env, ctx, &wt, fuel, depth)? {
                        return Ok(true);
                    }
                    return def_eq_struct_eta(env, ctx, wa, wb, name, args, fuel, depth);
                }
                Term::Pi {
                    mult,
                    param_ty,
                    body_ty,
                    ..
                } => {
                    return def_eq_pi_eta(env, ctx, *mult, param_ty, body_ty, wa, wb, fuel, depth);
                }
                _ => {}
            }
        }
    }
    Ok(false)
}

/// Returns `true` iff every two well-typed inhabitants of `ty` are definitionally equal
/// (`Prop`, non-recursive 1-ctor inductive whose fields are all definitional subsingletons,
/// or `Pi` into a definitional subsingleton; closes `R15-S1-03` transitivity).
fn is_def_subsingleton(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 || *fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let wt = whnf_cow(env, ty, fuel, MAX_WHNF_DEPTH)?;
    if is_prop(env, ctx, &wt)? {
        return Ok(true);
    }
    match &*wt {
        Term::DataTy { name, args } => {
            let Some(decl) = env.get_inductive(name) else {
                return Ok(false);
            };
            if decl.is_recursive || decl.ctors.len() != 1 {
                return Ok(false);
            }
            for (_, fty) in &decl.ctors[0].fields {
                let inst = subst_params_bounded(fty, args, fuel)?;
                if !is_def_subsingleton(env, ctx, &inst, fuel, depth - 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } => with_local(ctx, *mult, clone_metered(param_ty, fuel)?, |ctx| {
            is_def_subsingleton(env, ctx, body_ty, fuel, depth - 1)
        }),
        _ => Ok(false),
    }
}

/// Lean 4-style eta-equality for non-recursive single-constructor inductives (`!is_recursive && ctors.len() == 1`),
/// covering definitional subsingletons, `Ctor(f_0, ..., f_{k-1}) ≡ x`, and `Pi` into structures.
#[allow(clippy::too_many_arguments)]
fn def_eq_struct_eta(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    name: &str,
    args: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let Some(decl) = env.get_inductive(name) else {
        return Ok(false);
    };
    if decl.is_recursive || decl.ctors.len() != 1 {
        return Ok(false);
    }
    let ctor = &decl.ctors[0];
    let k = ctor.fields.len();
    let (fields, other) = match (wa, wb) {
        (
            Term::Ctor {
                data_name,
                ctor_idx: 0,
                fields,
                ..
            },
            other,
        )
        | (
            other,
            Term::Ctor {
                data_name,
                ctor_idx: 0,
                fields,
                ..
            },
        ) if data_name == name && fields.len() == k => (fields, other),
        _ => return Ok(false),
    };
    for (i, (fval, (_, fty))) in fields.iter().zip(&ctor.fields).enumerate() {
        let ret_ty = subst_params_bounded(fty, args, fuel)?;
        let proj = Term::Match {
            scrutinee: clone_metered(other, fuel)?.into(),
            ret_ty: ret_ty.clone().into(),
            arms: vec![crate::term::MatchArm {
                ctor_idx: 0,
                field_count: k,
                body: Term::Var(k - 1 - i),
            }],
        };
        if !def_eq_at(env, ctx, &ret_ty, fval, &proj, fuel, depth - 1)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn eq_slice_typed(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    params: &[(Usage, Term)],
    a: &[Term],
    b: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if a.len() != b.len() {
        return Ok(false);
    }
    if a.len() != params.len() {
        return eq_slice(env, ctx, a, b, fuel, depth);
    }
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let pty = subst_params_bounded(&params[i].1, &a[..i], fuel)?;
        if !def_eq_at(env, ctx, &pty, x, y, fuel, depth)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn def_eq_structural(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if let (Some((k1, m1, p1, b1)), Some((k2, m2, p2, b2))) = (as_binder(wa), as_binder(wb)) {
        return Ok(k1 == k2
            && m1 == m2
            && def_eq_inner(env, ctx, p1, p2, fuel, depth)?
            && with_local(ctx, m1, p1.clone(), |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })?);
    }
    if let (Some((k1, n1, x1)), Some((k2, n2, x2))) = (as_subterms(wa), as_subterms(wb)) {
        if k1 != k2 || n1 != n2 {
            return Ok(false);
        }
        for (a, b) in x1[..n1].iter().zip(&x2[..n2]) {
            if !def_eq_inner(env, ctx, a, b, fuel, depth)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    match (wa, wb) {
        (Term::IntVal(k1, v1), Term::IntVal(k2, v2)) => {
            Ok(k1 == k2 && k1.normalize(*v1) == k2.normalize(*v2))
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
        ) => Ok(def_eq_inner(env, ctx, t1, t2, fuel, depth)?
            && def_eq_at(env, ctx, t1, l1, l2, fuel, depth)?
            && def_eq_at(env, ctx, t1, r1, r2, fuel, depth)?),
        (Term::App { fun: f1, arg: a1 }, Term::App { fun: f2, arg: a2 }) => {
            if !def_eq_inner(env, ctx, f1, f2, fuel, depth)? {
                return Ok(false);
            }
            if let Some(fty) = try_infer_zero(env, ctx, f1)?
                && let Term::Pi { param_ty, .. } = &*whnf_cow(env, &fty, fuel, MAX_WHNF_DEPTH)?
            {
                return def_eq_at(env, ctx, param_ty, a1, a2, fuel, depth);
            }
            def_eq_inner(env, ctx, a1, a2, fuel, depth)
        }
        (
            Term::Pair {
                fst_mult: m1,
                fst: a1,
                snd: b1,
                sigma_ty: t1,
            },
            Term::Pair {
                fst_mult: m2,
                fst: a2,
                snd: b2,
                sigma_ty: t2,
            },
        ) => {
            if m1 != m2 || !def_eq_inner(env, ctx, t1, t2, fuel, depth)? {
                return Ok(false);
            }
            if let Some((_, ft, st)) = ok_or_fuel(expect_sigma(env, t1))? {
                if !def_eq_at(env, ctx, &ft, a1, a2, fuel, depth)? {
                    return Ok(false);
                }
                let st_inst = subst_top_bounded(&st, a1)?;
                return def_eq_at(env, ctx, &st_inst, b1, b2, fuel, depth);
            }
            Ok(def_eq_inner(env, ctx, a1, a2, fuel, depth)?
                && def_eq_inner(env, ctx, b1, b2, fuel, depth)?)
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
            if let Some(oty) = try_infer_zero(env, ctx, other)?
                && let Term::Pi {
                    mult: om,
                    param_ty: op,
                    ..
                } = &*whnf_cow(env, &oty, fuel, MAX_WHNF_DEPTH)?
                && om == mult
                && def_eq_inner(env, ctx, param_ty, op, fuel, depth)?
            {
                with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                    def_eq_inner(
                        env,
                        ctx,
                        body,
                        &Term::app(shift_bounded(other, 1, 0)?, Term::Var(0)),
                        fuel,
                        depth,
                    )
                })
            } else {
                Ok(false)
            }
        }
        (Term::LetPair { pair: p1, body: b1 }, Term::LetPair { pair: p2, body: b2 }) => {
            if !def_eq_inner(env, ctx, p1, p2, fuel, depth)? {
                return Ok(false);
            }
            let (fm, ft, st) = if let Some(pt) = try_infer_zero(env, ctx, p1)?
                && let Some(sig) = ok_or_fuel(expect_sigma(env, &pt))?
            {
                sig
            } else {
                (Usage::Many, Term::UnitTy.into(), Term::UnitTy.into())
            };
            with_two_locals(ctx, (fm, *ft), (Usage::Many, *st), |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })
        }
        (
            Term::Borrow {
                target: t1,
                obs: o1,
                cont: c1,
            },
            Term::Borrow {
                target: t2,
                obs: o2,
                cont: c2,
            },
        ) => {
            if !def_eq_inner(env, ctx, t1, t2, fuel, depth)? {
                return Ok(false);
            }
            let Some(tty) = try_infer_zero(env, ctx, t1)? else {
                return Ok(false);
            };
            let bty = borrow_wrap(cow_into_owned_metered(
                whnf_cow(env, &tty, fuel, MAX_WHNF_DEPTH)?,
                fuel,
            )?);
            let (ok, oty) = with_local(ctx, Usage::Many, bty, |ctx| {
                let eq = def_eq_inner(env, ctx, o1, o2, fuel, depth)?;
                Ok((
                    eq,
                    if eq {
                        try_infer_zero(env, ctx, o1)?
                    } else {
                        None
                    },
                ))
            })?;
            if !ok {
                return Ok(false);
            }
            let Some(oty_raw) = oty else {
                return Ok(false);
            };
            let Some(oty) = ok_or_fuel(pop_type(&oty_raw, 1))? else {
                return Ok(false);
            };
            with_two_locals(
                ctx,
                (Usage::Many, tty),
                (Usage::Many, shift_bounded(&oty, 1, 0)?),
                |ctx| def_eq_inner(env, ctx, c1, c2, fuel, depth),
            )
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
                || !def_eq_inner(env, ctx, s1, s2, fuel, depth)?
                || !def_eq_inner(env, ctx, r1, r2, fuel, depth)?
            {
                return Ok(false);
            }
            let Some(s_ty) = try_infer_zero(env, ctx, s1)? else {
                return Ok(false);
            };
            let Some((is_b, inner)) = ok_or_fuel(unwrap_borrow(env, &s_ty))? else {
                return Ok(false);
            };
            let Term::DataTy { name, args } = &inner else {
                return Ok(false);
            };
            let Some(decl) = env.get_inductive(name) else {
                return Ok(false);
            };
            for (x, y) in a1.iter().zip(a2) {
                let Some(c) = decl.ctors.get(x.ctor_idx) else {
                    return Ok(false);
                };
                if x.ctor_idx != y.ctor_idx
                    || x.field_count != y.field_count
                    || x.field_count != c.fields.len()
                {
                    return Ok(false);
                }
                let eq = with_ctx_rollback(ctx, |ctx| {
                    let _ = push_match_arm_fields(env, ctx, c, args, is_b, Usage::One)?;
                    def_eq_inner(env, ctx, &x.body, &y.body, fuel, depth)
                })?;
                if !eq {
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
            && def_eq_inner(env, ctx, a1, a2, fuel, depth)?
            && with_local(ctx, *m1, (**a1).clone(), |ctx| {
                def_eq_inner(env, ctx, r1, r2, fuel, depth)
            })?
            && with_rec_locals(ctx, *m1, *m1, a1, r1, |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })?),
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 }) => {
            if n1 != n2 {
                return Ok(false);
            }
            if let Some(decl) = env.get_inductive(n1) {
                eq_slice_typed(env, ctx, &decl.params, a1, a2, fuel, depth)
            } else {
                eq_slice(env, ctx, a1, a2, fuel, depth)
            }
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
        ) => {
            if n1 != n2 || c1 != c2 {
                return Ok(false);
            }
            if let Some(decl) = env.get_inductive(n1) {
                if !eq_slice_typed(env, ctx, &decl.params, t1, t2, fuel, depth)? {
                    return Ok(false);
                }
                if let Some(ctor) = decl.ctors.get(*c1)
                    && f1.len() == f2.len()
                    && f1.len() == ctor.fields.len()
                {
                    for ((x, y), (_, fty)) in f1.iter().zip(f2).zip(&ctor.fields) {
                        let inst = subst_params_bounded(fty, t1, fuel)?;
                        if !def_eq_at(env, ctx, &inst, x, y, fuel, depth)? {
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
            }
            Ok(
                eq_slice(env, ctx, t1, t2, fuel, depth)?
                    && eq_slice(env, ctx, f1, f2, fuel, depth)?,
            )
        }
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 }) => {
            Ok(o1 == o2 && eq_slice(env, ctx, a1, a2, fuel, depth)?)
        }
        _ => Ok(false),
    }
}
