//! Tiny QTT dependent type, linearity, layout (`IsFlat`), second-class function,
//! and structural-recursion checker (`glam-kernel` TCB, bounded by `guardrails.toml`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::prim::{ArithOp, IntKind, PrimOp};
use crate::term::{GlobalKey, Term, push_children};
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
    /// Bitmask of `0`-multiplicity type parameter positions on an opaque combinator
    /// explicitly guaranteed by the host to handle substructural (`:linear`/`:unique`) types.
    pub linear_type_params_mask: u32,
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
    decls: BTreeMap<GlobalKey, Decl>,
    inductives: BTreeMap<String, InductiveDecl>,
}

impl Env {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert_opaque(&mut self, key: impl Into<GlobalKey>, ty: Term) {
        self.insert_opaque_linear_poly(key, ty, 0);
    }
    pub fn insert_opaque_linear_poly(
        &mut self,
        key: impl Into<GlobalKey>,
        ty: Term,
        linear_type_params_mask: u32,
    ) {
        self.decls.insert(
            key.into(),
            Decl {
                ty,
                body: None,
                linear_type_params_mask,
            },
        );
    }
    pub fn insert_transparent(&mut self, key: impl Into<GlobalKey>, ty: Term, body: Term) {
        self.decls.insert(
            key.into(),
            Decl {
                ty,
                body: Some(body),
                linear_type_params_mask: 0,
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
                    ensure_sort(env, &mut ctx, pty).map_err(|e| (name.to_string(), e))?;
                    check_borrow_escape(
                        contains_borrow_ty(env, &mut ctx, pty)
                            .map_err(|e| (name.to_string(), e))?,
                        name,
                        pty,
                    )
                    .map_err(|e| (name.to_string(), e))?;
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
                                if let Term::Type(u) = ensure_sort(self, &mut ctxs[idx], fty)? {
                                    lvl = lvl.max(u);
                                }
                                if *mult == Usage::Zero {
                                    check_borrow_escape(
                                        contains_borrow_ty(self, &mut ctxs[idx], fty)?,
                                        &lbl,
                                        fty,
                                    )?;
                                } else {
                                    let fm = check_inductive_field(
                                        self,
                                        &mut ctxs[idx],
                                        *decl_mode,
                                        *mult,
                                        fty,
                                        &lbl,
                                    )?;
                                    eff_mode = eff_mode.join(fm);
                                }
                                if iter > 0 {
                                    TypeWalk::with_ctx(self, &mut ctxs[idx])
                                        .validate_nested_data_tys(fty, 32)?;
                                }
                            }
                        }
                        Ok((eff_mode, lvl))
                    })()
                    .map_err(|e| (name.clone(), e))?;
                    let pc = PosCheck::new(self, name, params.len());
                    let new_psp: Vec<bool> = (0..params.len())
                        .map(|i| {
                            let t = PosTarget::Param(params.len() - 1 - i);
                            ctors
                                .iter()
                                .flat_map(|c| &c.fields)
                                .all(|(_, fty)| pc.strictly_pos(t, fty, 0, 32))
                        })
                        .collect();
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
            // Re-validate every inductive's `params` telescope against converged levels/modes/ctors (`R3-S1-06`).
            for (name, params, _, _) in &group {
                let _ = check_params(self, name, params)?;
            }
            let mut reach = vec![vec![false; g_len]; g_len];
            for (i, (name, _, ctors, _)) in group.iter().enumerate() {
                for (j, (other, _, _, _)) in group.iter().enumerate() {
                    reach[i][j] = ctors
                        .iter()
                        .flat_map(|c| &c.fields)
                        .any(|(_, f)| mentions_target(self, PosTarget::Data(other), f, 32));
                    charge_infer_step().map_err(|e| (name.clone(), e))?;
                }
            }
            for k in 0..g_len {
                for i in 0..g_len {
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
                            if ctor
                                .fields
                                .iter()
                                .any(|(_, f)| !pc.strictly_pos(PosTarget::Data(tname), f, 0, 32))
                            {
                                charge_infer_step().map_err(|e| (name.clone(), e))?;
                                return Err((
                                    name.clone(),
                                    KernelError::NonPositiveInductive(
                                        name.clone(),
                                        ctor.name.clone(),
                                    ),
                                ));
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
            | Proj { .. }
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
        Term::RecordTy(fields) => fields
            .iter()
            .all(|(_, fty)| is_flat_in_ctx(env, fty, depth - 1, budget, seen)),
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

fn check_unique_fields(fields: &[(String, Term)]) -> Result<(), KernelError> {
    let mut seen = BTreeSet::new();
    for (k, _) in fields {
        if !seen.insert(k.as_str()) {
            return Err(KernelError::UnknownField(format!("duplicate field {k}")));
        }
    }
    Ok(())
}

fn is_base_closed(t: &Term) -> bool {
    matches!(
        t,
        Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::Prop
            | Term::Type(_)
    )
}

fn is_ground_value_ty(t: &Term) -> bool {
    matches!(
        t,
        Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::Prop
            | Term::Eq { .. }
            | Term::IsFlat(_)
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
    const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::NonCopyable, _) | (_, Self::NonCopyable) => Self::NonCopyable,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Copyable, Self::Copyable) => Self::Copyable,
        }
    }
    const fn branch(self, other: Self) -> Self {
        match (self, other) {
            (Self::Copyable, Self::Copyable) => Self::Copyable,
            (Self::NonCopyable, Self::NonCopyable) => Self::NonCopyable,
            _ => Self::Unknown,
        }
    }
}

type MatchScrutInfo<'a> = (&'a InductiveDecl, Vec<Term>, bool);

/// Shared fuel-bounded, cycle-breaking structural type walker used for first-order/borrow
/// checks, substructural `ResourceMode`/copyability analysis, and inductive `DataTy` validation.
struct TypeWalk<'a, 'c> {
    env: &'a Env,
    ctx: &'c mut Vec<LocalEntry>,
    visited: Vec<(String, Vec<Term>)>,
    props_memo: BTreeMap<(String, usize), (ResourceMode, CopyStatus, bool)>,
    may_contain_memo: BTreeMap<(String, usize), bool>,
    fuel: usize,
}

impl<'a, 'c> TypeWalk<'a, 'c> {
    fn with_ctx(env: &'a Env, ctx: &'c mut Vec<LocalEntry>) -> Self {
        Self {
            env,
            ctx,
            visited: Vec::new(),
            props_memo: BTreeMap::new(),
            may_contain_memo: BTreeMap::new(),
            fuel: DEFAULT_FUEL,
        }
    }

    fn with_ctx_push<R>(
        &mut self,
        entries: impl IntoIterator<Item = (Usage, Term)>,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        let saved = self.ctx.len();
        for (mult, ty) in entries {
            self.ctx.push(LocalEntry { mult, ty });
        }
        let res = f(self);
        self.ctx.truncate(saved);
        res
    }

    fn whnf_cow<'b>(&mut self, t: &'b Term) -> Result<Cow<'b, Term>, KernelError>
    where
        'a: 'b,
    {
        if !is_whnf_redex(t) {
            return Ok(Cow::Borrowed(t));
        }
        whnf_cow(self.env, t, &mut self.fuel, MAX_WHNF_DEPTH)
    }

    fn subst_params(&mut self, ty: &Term, args: &[Term]) -> Result<Term, KernelError> {
        subst_params_bounded(ty, args, &mut self.fuel)
    }

    fn with_visit<R>(
        &mut self,
        name: &str,
        args: &[Term],
        on_cycle: R,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        charge_infer_step()?;
        for (n, a) in &self.visited {
            if n == name
                && a.len() == args.len()
                && a.iter().zip(args).try_fold(true, |acc, (x, y)| {
                    Ok(acc && term_eq_metered(x, y, &mut self.fuel)?)
                })?
            {
                return Ok(on_cycle);
            }
        }
        self.fuel = self
            .fuel
            .checked_sub(1)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        let cloned = args
            .iter()
            .map(|a| clone_metered(a, &mut self.fuel))
            .collect::<Result<Vec<_>, _>>()?;
        self.visited.push((name.to_string(), cloned));
        let res = f(self);
        self.visited.pop();
        res
    }

    fn match_scrut_info(
        &mut self,
        scrutinee: &Term,
    ) -> Result<Option<MatchScrutInfo<'a>>, KernelError> {
        if let Some(st) = try_infer_zero(self.env, self.ctx, scrutinee)?
            && let Some((is_b, inner)) = ok_or_fuel(unwrap_borrow(self.env, &st))?
            && let Term::DataTy { name, args } = &inner
            && let Some(decl) = self.env.get_inductive(name)
        {
            let args_c = args
                .iter()
                .map(|a| clone_metered(a, &mut self.fuel))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(Some((decl, args_c, is_b)));
        }
        Ok(None)
    }

    fn with_match_arm<R>(
        &mut self,
        info: &MatchScrutInfo<'a>,
        arm: &crate::MatchArm,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<Option<R>, KernelError> {
        let Some(cdecl) = info.0.ctors.get(arm.ctor_idx) else {
            return Ok(None);
        };
        if cdecl.fields.len() != arm.field_count {
            return Ok(None);
        }
        let saved = self.ctx.len();
        let res = (|| {
            let _ = push_match_arm_fields(self.env, self.ctx, cdecl, &info.1, info.2, Usage::One)?;
            f(self)
        })();
        self.ctx.truncate(saved);
        res.map(Some)
    }

    fn with_cloned_local<R>(
        &mut self,
        mult: Usage,
        ty: &Term,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        let tc = clone_metered(ty, &mut self.fuel)?;
        self.with_ctx_push([(mult, tc)], f)
    }

    fn with_let_pair<R>(
        &mut self,
        pair: &Term,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<Option<R>, KernelError> {
        if let Some(pt) = try_infer_zero(self.env, self.ctx, pair)?
            && let Some((fm, ft, st)) = ok_or_fuel(expect_sigma(self.env, &pt))?
        {
            return self
                .with_ctx_push([(fm, *ft), (Usage::Many, *st)], f)
                .map(Some);
        }
        Ok(None)
    }

    fn infer_zero(&mut self, t: &Term) -> Result<Term, KernelError> {
        Ok(with_ctx_rollback(self.ctx, |c| infer(self.env, c, t, Usage::Zero))?.0)
    }

    fn with_rec_ctx<R>(
        &mut self,
        mult: Usage,
        arg_ty: &Term,
        ret_ty: &Term,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        let at = clone_metered(arg_ty, &mut self.fuel)?;
        let rt = clone_metered(ret_ty, &mut self.fuel)?;
        let sa = shift_bounded(arg_ty, 1, 0)?;
        self.with_ctx_push([(Usage::Many, Term::pi(mult, at, rt)), (mult, sa)], f)
    }

    fn with_borrow_cont<R>(
        &mut self,
        target: &Term,
        obs: &Term,
        bor_depth: Option<usize>,
        f: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<Result<Option<R>, ()>, KernelError> {
        if let Some(tty) = try_infer_zero(self.env, self.ctx, target)? {
            if let Some(d) = bor_depth
                && self.may_contain_type_or_prop(&tty, 32)?
                && self.type_has(target, false, true, d)?
            {
                return Ok(Err(()));
            }
            let wt_cow = self.whnf_cow(&tty)?;
            let wt = cow_into_owned_metered(wt_cow, &mut self.fuel)?;
            let oty = self.with_ctx_push([(Usage::Many, borrow_wrap(wt))], |w| {
                let o = try_infer_zero(w.env, w.ctx, obs)?;
                if let Some(d) = bor_depth
                    && let Some(ref ot) = o
                    && w.may_contain_type_or_prop(ot, 32)?
                    && w.type_has(obs, false, true, d)?
                {
                    return Ok(Err(()));
                }
                Ok(Ok(o))
            })?;
            let Ok(oty_opt) = oty else {
                return Ok(Err(()));
            };
            if let Some(t) = oty_opt
                && let Some(ot) = ok_or_fuel(pop_type(&t, 1))?
            {
                let oty_s = shift_bounded(&ot, 1, 0)?;
                return self
                    .with_ctx_push([(Usage::Many, tty), (Usage::Many, oty_s)], f)
                    .map(|r| Ok(Some(r)));
            }
        }
        Ok(Ok(None))
    }

    fn may_contain_type_or_prop(&mut self, ty: &Term, depth: usize) -> Result<bool, KernelError> {
        let _guard = DepthGuard::enter()?;
        if depth == 0 {
            return Ok(true);
        }
        let w = self.whnf_cow(ty)?;
        match &*w {
            Term::Type(_) | Term::Prop => Ok(true),
            t if is_ground_value_ty(t) => Ok(false),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => self.with_cloned_local(*mult, param_ty, |w| {
                w.may_contain_type_or_prop(body_ty, depth - 1)
            }),
            Term::BorrowTy(i) | Term::ArrayTy { elem_ty: i, .. } | Term::LazyTy(i) => {
                self.may_contain_type_or_prop(i, depth - 1)
            }
            Term::RecordTy(fs) => {
                for (_, f) in fs {
                    if self.may_contain_type_or_prop(f, depth - 1)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => Ok(self.may_contain_type_or_prop(fst_ty, depth - 1)?
                || self.with_cloned_local(*fst_mult, fst_ty, |w| {
                    w.may_contain_type_or_prop(snd_ty, depth - 1)
                })?),
            Term::DataTy { name, args } => {
                let Some(d) = self.env.get_inductive(name) else {
                    return Ok(true);
                };
                if d.level >= 1 {
                    return Ok(true);
                }
                let can_memo = !d.is_recursive && args.is_empty();
                if can_memo && let Some(&cached) = self.may_contain_memo.get(&(name.clone(), depth))
                {
                    return Ok(cached);
                }
                let res = self.with_visit(name, args, false, |w| {
                    for (_, fty) in d.ctors.iter().flat_map(|c| &c.fields) {
                        let inst = w.subst_params(fty, args)?;
                        if w.may_contain_type_or_prop(&inst, depth - 1)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                })?;
                if can_memo {
                    self.may_contain_memo.insert((name.clone(), depth), res);
                }
                Ok(res)
            }
            _ => Ok(true),
        }
    }

    fn type_has_sub(
        &mut self,
        t: &Term,
        pi: bool,
        bor: bool,
        depth: usize,
    ) -> Result<bool, KernelError> {
        if let Some(ty) = try_infer_zero(self.env, self.ctx, t)?
            && !self.may_contain_type_or_prop(&ty, 32)?
        {
            return Ok(false);
        }
        self.type_has(t, pi, bor, depth)
    }

    fn type_has(
        &mut self,
        ty: &Term,
        pi: bool,
        bor: bool,
        depth: usize,
    ) -> Result<bool, KernelError> {
        let _guard = DepthGuard::enter()?;
        if depth == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        if is_base_closed(ty) {
            return Ok(false);
        }
        let w = self.whnf_cow(ty)?;
        match &*w {
            Term::BorrowTy(_) => Ok(bor),
            t if is_base_closed(t) || matches!(t, Term::Var(_) | Term::Global(_)) => Ok(false),
            Term::Eq { ty, lhs, rhs } => Ok(bor
                && (self.type_has(ty, false, true, depth - 1)?
                    || (self.may_contain_type_or_prop(ty, 32)?
                        && (self.type_has(lhs, false, true, depth - 1)?
                            || self.type_has(rhs, false, true, depth - 1)?)))),
            Term::Refl { ty, val } => Ok(bor
                && (self.type_has(ty, false, true, depth - 1)?
                    || (self.may_contain_type_or_prop(ty, 32)?
                        && self.type_has(val, false, true, depth - 1)?))),
            Term::IsFlat(inner) | Term::FlatProof(inner) => {
                Ok(bor && self.type_has(inner, false, true, depth - 1)?)
            }
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            } => {
                if pi && !is_prop(self.env, self.ctx, &w)? {
                    return Ok(true);
                }
                if !bor {
                    return Ok(false);
                }
                Ok(self.type_has(param_ty, false, true, depth - 1)?
                    || self.with_cloned_local(*mult, param_ty, |w| {
                        w.type_has(body_ty, false, true, depth - 1)
                    })?)
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => Ok(((bor || *fst_mult != Usage::Zero)
                && self.type_has(fst_ty, pi && *fst_mult != Usage::Zero, bor, depth - 1)?)
                || self.with_cloned_local(*fst_mult, fst_ty, |w| {
                    w.type_has(snd_ty, pi, bor, depth - 1)
                })?),
            Term::RecordTy(fs) => {
                for (_, t) in fs {
                    if self.type_has(t, pi, bor, depth - 1)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                self.type_has(elem_ty, pi, bor, depth - 1)
            }
            Term::DataTy { name, args } => {
                if args.is_empty() {
                    return Ok(false);
                }
                let Some(decl) = self.env.get_inductive(name) else {
                    return Ok(false);
                };
                if bor {
                    for (i, (a, (_, pty))) in args.iter().zip(&decl.params).enumerate() {
                        let exp_pty = self.subst_params(pty, &args[..i])?;
                        if self.may_contain_type_or_prop(&exp_pty, 32)?
                            && self.type_has(a, false, true, depth - 1)?
                        {
                            return Ok(true);
                        }
                    }
                }
                self.with_visit(name, args, false, |w| {
                    for (fm, ft) in decl.ctors.iter().flat_map(|c| &c.fields) {
                        let c_pi = pi && *fm != Usage::Zero;
                        if (!c_pi && !bor) || is_base_closed(ft) {
                            continue;
                        }
                        let inst = w.subst_params(ft, args)?;
                        if w.type_has(&inst, c_pi, bor, depth - 1)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                })
            }
            Term::If {
                then_br, else_br, ..
            } => Ok(self.type_has(then_br, pi, bor, depth - 1)?
                || self.type_has(else_br, pi, bor, depth - 1)?),
            Term::Match {
                scrutinee, arms, ..
            } => {
                let scrut_info = self.match_scrut_info(scrutinee)?;
                for a in arms {
                    let hit = if a.field_count == 0 {
                        Some(self.type_has(&a.body, pi, bor, depth - 1)?)
                    } else if let Some(info) = &scrut_info {
                        self.with_match_arm(info, a, |w| w.type_has(&a.body, pi, bor, depth - 1))?
                    } else {
                        None
                    };
                    if hit.unwrap_or(pi || bor) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => Ok((bor
                && self.may_contain_type_or_prop(ty, 32)?
                && self.type_has(val, false, true, depth - 1)?)
                || self.with_cloned_local(*mult, ty, |w| w.type_has(body, pi, bor, depth - 1))?),
            Term::LetPair { pair, body } => Ok(self
                .with_let_pair(pair, |w| w.type_has(body, pi, bor, depth - 1))?
                .unwrap_or(pi || bor)),
            Term::Borrow { target, obs, cont } => {
                match self.with_borrow_cont(target, obs, bor.then_some(depth - 1), |w| {
                    w.type_has(cont, pi, bor, depth - 1)
                })? {
                    Err(()) => Ok(true),
                    Ok(Some(hit)) => Ok(hit),
                    Ok(None) if !mentions_var(0, cont) && !mentions_var(1, cont) => {
                        let cont_outer = shift_bounded(cont, -2, 0)?;
                        self.type_has(&cont_outer, pi, bor, depth - 1)
                    }
                    Ok(None) => Ok(pi || bor),
                }
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => Ok((bor && self.type_has(param_ty, false, true, depth - 1)?)
                || self.with_cloned_local(*mult, param_ty, |w| {
                    w.type_has(body, pi, bor, depth - 1)
                })?),
            Term::Rec {
                mult,
                arg_ty,
                ret_ty,
                body,
            } => {
                if bor
                    && (self.type_has(arg_ty, false, true, depth - 1)?
                        || self.with_cloned_local(*mult, arg_ty, |w| {
                            w.type_has(ret_ty, false, true, depth - 1)
                        })?)
                {
                    return Ok(true);
                }
                self.with_rec_ctx(*mult, arg_ty, ret_ty, |w| {
                    w.type_has(body, pi, bor, depth - 1)
                })
            }
            Term::PrimOp { .. } => Ok(false),
            other => {
                if let Some(ty) = try_infer_zero(self.env, self.ctx, other)?
                    && !self.may_contain_type_or_prop(&ty, 32)?
                {
                    return Ok(false);
                }
                let mut found = false;
                other.try_visit_children(&mut |d, c| {
                    if !found {
                        found = if d > 0 {
                            pi || bor
                        } else {
                            self.type_has_sub(c, pi, bor, depth - 1)?
                        };
                    }
                    Ok(())
                })?;
                Ok(found)
            }
        }
    }

    /// Unified `(ResourceMode, CopyStatus, maybe_unique)` structural analysis of `ty`.
    /// Fails closed (`CopyStatus::Unknown`) at `depth == 0`, on `whnf` fuel exhaustion, or on
    /// polymorphic/stuck types, and tracks bound universe-bearing `Sigma` variables via bitmasks
    /// (avoiding raw syntactic `mentions_var` checks) so `type_props` is invariant under `def_eq`
    /// and substitution (`R12-S1-01`, `R13-S1-01`).
    fn type_props(
        &mut self,
        ty: &Term,
        depth: usize,
    ) -> Result<(ResourceMode, CopyStatus, bool), KernelError> {
        self.type_props_scoped(ty, depth, 0, 0)
    }

    fn type_props_scoped(
        &mut self,
        ty: &Term,
        depth: usize,
        sigma_univ_vars: u64,
        sigma_ty_vars: u64,
    ) -> Result<(ResourceMode, CopyStatus, bool), KernelError> {
        let _guard = DepthGuard::enter()?;
        let fail_closed = (ResourceMode::LINEAR_UNIQUE, CopyStatus::Unknown, true);
        if depth == 0 {
            return Ok(fail_closed);
        }
        let w = self.whnf_cow(ty)?;
        match &*w {
            t if is_ground_value_ty(t) || matches!(t, Term::BorrowTy(_)) => {
                Ok((ResourceMode::UNRESTRICTED, CopyStatus::Copyable, false))
            }
            Term::Type(_) | Term::Pi { .. } => {
                Ok((ResourceMode::UNRESTRICTED, CopyStatus::NonCopyable, true))
            }
            Term::Global(g) => Ok((
                ResourceMode::UNRESTRICTED,
                if self.env.get(g).is_some_and(|d| d.body.is_none()) {
                    CopyStatus::NonCopyable
                } else {
                    CopyStatus::Unknown
                },
                true,
            )),
            Term::Var(idx) => {
                if *idx < 64 && ((sigma_univ_vars >> *idx) & 1) != 0 {
                    let cs = if ((sigma_ty_vars >> *idx) & 1) != 0 {
                        CopyStatus::NonCopyable
                    } else {
                        CopyStatus::Unknown
                    };
                    Ok((ResourceMode::LINEAR_UNIQUE, cs, true))
                } else {
                    Ok((ResourceMode::UNRESTRICTED, CopyStatus::Unknown, true))
                }
            }
            Term::RecordTy(fs) => fs.iter().try_fold(
                (ResourceMode::UNRESTRICTED, CopyStatus::Copyable, false),
                |(m, c, u), (_, f)| {
                    let (fm, fc, fu) =
                        self.type_props_scoped(f, depth - 1, sigma_univ_vars, sigma_ty_vars)?;
                    Ok((m.join(fm), c.join(fc), u || fu))
                },
            ),
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                let is_direct_type = matches!(&*self.whnf_cow(fst_ty)?, Term::Type(_));
                let has_univ =
                    is_direct_type || term_mentions_universe(self.env, fst_ty, depth - 1)?;
                let (fm, fc, fu) = if *fst_mult == Usage::Zero {
                    (ResourceMode::UNRESTRICTED, CopyStatus::Copyable, false)
                } else {
                    self.type_props_scoped(fst_ty, depth - 1, sigma_univ_vars, sigma_ty_vars)?
                };
                let (sm, sc, su) = self.type_props_scoped(
                    snd_ty,
                    depth - 1,
                    (sigma_univ_vars << 1) | u64::from(has_univ),
                    (sigma_ty_vars << 1) | u64::from(is_direct_type),
                )?;
                Ok((fm.join(sm), fc.join(sc), fu || su))
            }
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                self.type_props_scoped(elem_ty, depth - 1, sigma_univ_vars, sigma_ty_vars)
            }
            Term::DataTy { name, args } => {
                let Some(d) = self.env.get_inductive(name) else {
                    return Ok(fail_closed);
                };
                let can_memo = !d.is_recursive && args.is_empty();
                if can_memo && let Some(&cached) = self.props_memo.get(&(name.clone(), depth)) {
                    return Ok(cached);
                }
                let res = self.with_visit(
                    name,
                    args,
                    (ResourceMode::UNRESTRICTED, CopyStatus::Copyable, false),
                    |w| {
                        let (mut eff_m, mut cs, mut maybe_u) = (
                            d.mode,
                            if d.mode.is_substructural() {
                                CopyStatus::NonCopyable
                            } else {
                                CopyStatus::Copyable
                            },
                            d.mode.is_unique(),
                        );
                        for (m, f) in d.ctors.iter().flat_map(|c| &c.fields) {
                            if *m == Usage::Zero {
                                continue;
                            }
                            let inst = w.subst_params(f, args)?;
                            let (fm, fc, fu) = w.type_props_scoped(
                                &inst,
                                depth - 1,
                                sigma_univ_vars,
                                sigma_ty_vars,
                            )?;
                            eff_m = eff_m.join(fm);
                            cs = cs.join(fc);
                            maybe_u = maybe_u || fu;
                        }
                        Ok((eff_m, cs, eff_m.is_unique() || maybe_u))
                    },
                )?;
                if can_memo {
                    self.props_memo.insert((name.clone(), depth), res);
                }
                Ok(res)
            }
            Term::If {
                then_br, else_br, ..
            } => {
                let (m1, c1, u1) =
                    self.type_props_scoped(then_br, depth - 1, sigma_univ_vars, sigma_ty_vars)?;
                let (m2, c2, u2) =
                    self.type_props_scoped(else_br, depth - 1, sigma_univ_vars, sigma_ty_vars)?;
                Ok((m1.join(m2), c1.branch(c2), u1 || u2))
            }
            Term::Borrow { target, obs, cont } => {
                let target_s1 = shift_bounded(target, 1, 0)?;
                let obs_c = clone_metered(obs, &mut self.fuel)?;
                let cont_s1 = shift_bounded(cont, 1, 2)?;
                let inst = self.subst_params(&cont_s1, &[target_s1, obs_c])?;
                self.type_props_scoped(&inst, depth - 1, sigma_univ_vars << 1, sigma_ty_vars << 1)
            }
            _ => Ok(fail_closed),
        }
    }

    fn validate_data_ty(
        &mut self,
        name: &str,
        args: &[Term],
        depth: usize,
    ) -> Result<(), KernelError> {
        let _guard = DepthGuard::enter()?;
        if args.is_empty() {
            return Ok(());
        }
        if depth == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        let decl = ind(self.env, name)?;
        self.with_visit(name, args, (), |w| {
            let lbl = format!("DataTy::{name}");
            for (fmult, fty) in decl.ctors.iter().flat_map(|c| &c.fields) {
                let inst = w.subst_params(fty, args)?;
                if *fmult == Usage::Zero {
                    check_borrow_escape(contains_borrow_ty(w.env, w.ctx, &inst)?, &lbl, &inst)?;
                } else {
                    let _ = check_inductive_field(w.env, w.ctx, decl.mode, *fmult, &inst, &lbl)?;
                }
                w.validate_nested_data_tys(&inst, depth - 1)?;
            }
            Ok(())
        })
    }

    fn validate_data_ty_head(
        &mut self,
        name: &str,
        args: &[Term],
        depth: usize,
    ) -> Result<(), KernelError> {
        let decl = ind(self.env, name)?;
        let lbl = format!("DataTy::{name}");
        check_arity(&lbl, decl.params.len(), args.len())?;
        for (i, (arg, (_, pty))) in args.iter().zip(decl.params.iter()).enumerate() {
            let exp_pty = self.subst_params(pty, &args[..i])?;
            check_data_ty_arg(
                self.env,
                self.ctx,
                &exp_pty,
                arg,
                decl.mode.is_substructural(),
                &lbl,
                depth - 1,
            )?;
            self.validate_nested_data_tys(arg, depth - 1)?;
        }
        self.validate_data_ty(name, args, depth - 1)
    }

    fn validate_nested_data_tys(&mut self, ty: &Term, depth: usize) -> Result<(), KernelError> {
        let _guard = DepthGuard::enter()?;
        if depth == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        if is_base_closed(ty) {
            return Ok(());
        }
        let w = self.whnf_cow(ty)?;
        match &*w {
            Term::DataTy { name, args } => self.validate_data_ty_head(name, args, depth),
            Term::Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => {
                self.validate_data_ty_head(data_name, type_args, depth)?;
                let cdecl = ctor(ind(self.env, data_name)?, *ctor_idx)?;
                for (fv, (_, ft)) in fields.iter().zip(&cdecl.fields) {
                    let exp = self.subst_params(ft, type_args)?;
                    check_val_ty(self.env, self.ctx, &exp, fv, "Ctor.TypeVal")?;
                    self.validate_nested_data_tys(fv, depth - 1)?;
                }
                Ok(())
            }
            Term::App { fun, arg } => {
                let fty = self.infer_zero(fun)?;
                let pty_opt = match &*self.whnf_cow(&fty)? {
                    Term::Pi { param_ty, .. } => Some(clone_metered(param_ty, &mut self.fuel)?),
                    _ => None,
                };
                if let Some(pty) = pty_opt {
                    check_val_type_level(
                        self.env,
                        self.ctx,
                        &pty,
                        arg,
                        || app_allows_substructural_arg(self.env, fun),
                        "TypeArg",
                    )?;
                }
                self.validate_nested_data_tys(fun, depth - 1)?;
                self.validate_nested_data_tys(arg, depth - 1)
            }
            Term::Pair {
                fst, snd, sigma_ty, ..
            } => {
                self.validate_nested_data_tys(sigma_ty, depth - 1)?;
                let (_, ft, st) = expect_sigma(self.env, sigma_ty)?;
                check_val_ty(self.env, self.ctx, &ft, fst, "Sigma.TypeArg")?;
                let exp_snd = subst_top_bounded(&st, fst)?;
                check_val_ty(self.env, self.ctx, &exp_snd, snd, "Pair.TypeVal")?;
                self.validate_nested_data_tys(fst, depth - 1)?;
                self.validate_nested_data_tys(snd, depth - 1)
            }
            Term::RecordVal(fs) => {
                for (_, fv) in fs {
                    let fty = self.infer_zero(fv)?;
                    check_val_ty(self.env, self.ctx, &fty, fv, "RecordVal.TypeVal")?;
                    self.validate_nested_data_tys(fv, depth - 1)?;
                }
                Ok(())
            }
            Term::LazyVal(expr) => {
                let ety = self.infer_zero(expr)?;
                check_val_ty(self.env, self.ctx, &ety, expr, "LazyVal.TypeVal")?;
                self.validate_nested_data_tys(expr, depth - 1)
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                ensure_binding_mult(self.env, *fst_mult, fst_ty)?;
                self.validate_nested_data_tys(fst_ty, depth - 1)?;
                self.with_cloned_local(*fst_mult, fst_ty, |w| {
                    w.validate_nested_data_tys(snd_ty, depth - 1)
                })
            }
            Term::Pi {
                mult,
                param_ty,
                body_ty,
            }
            | Term::Lam {
                mult,
                param_ty,
                body: body_ty,
            } => {
                ensure_binding_mult(self.env, *mult, param_ty)?;
                self.validate_nested_data_tys(param_ty, depth - 1)?;
                self.with_cloned_local(*mult, param_ty, |w| {
                    w.validate_nested_data_tys(body_ty, depth - 1)
                })
            }
            Term::Rec {
                mult,
                arg_ty,
                ret_ty,
                body,
            } => {
                ensure_binding_mult(self.env, *mult, arg_ty)?;
                self.validate_nested_data_tys(arg_ty, depth - 1)?;
                self.with_cloned_local(*mult, arg_ty, |w| {
                    w.validate_nested_data_tys(ret_ty, depth - 1)
                })?;
                self.with_rec_ctx(*mult, arg_ty, ret_ty, |w| {
                    w.validate_nested_data_tys(body, depth - 1)
                })
            }
            Term::Let {
                mult,
                ty,
                val,
                body,
            } => {
                ensure_binding_mult(self.env, *mult, ty)?;
                self.validate_nested_data_tys(ty, depth - 1)?;
                self.validate_nested_data_tys(val, depth - 1)?;
                self.with_cloned_local(*mult, ty, |w| w.validate_nested_data_tys(body, depth - 1))
            }
            Term::LetPair { pair, body } => {
                self.validate_nested_data_tys(pair, depth - 1)?;
                let pt = self.infer_zero(pair)?;
                let (fm, ft, st) = expect_sigma(self.env, &pt)?;
                self.with_ctx_push([(fm, *ft), (Usage::Many, *st)], |w| {
                    w.validate_nested_data_tys(body, depth - 1)
                })
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                self.validate_nested_data_tys(scrutinee, depth - 1)?;
                self.validate_nested_data_tys(ret_ty, depth - 1)?;
                let scrut_info = if arms.iter().any(|a| a.field_count > 0) {
                    let st = self.infer_zero(scrutinee)?;
                    let (is_b, inner) = unwrap_borrow(self.env, &st)?;
                    let Term::DataTy { name, args } = &inner else {
                        return Err(KernelError::ExpectedInductive(Box::new(inner)));
                    };
                    let args_c = args
                        .iter()
                        .map(|a| clone_metered(a, &mut self.fuel))
                        .collect::<Result<Vec<_>, _>>()?;
                    Some((ind(self.env, name)?, args_c, is_b))
                } else {
                    None
                };
                for a in arms {
                    if a.field_count == 0 {
                        self.validate_nested_data_tys(&a.body, depth - 1)?;
                    } else if let Some(info) = &scrut_info {
                        let cdecl = ctor(info.0, a.ctor_idx)?;
                        check_arity(
                            format!("Match::{}::{}", info.0.name, cdecl.name),
                            cdecl.fields.len(),
                            a.field_count,
                        )?;
                        let _ = self.with_match_arm(info, a, |w| {
                            w.validate_nested_data_tys(&a.body, depth - 1)
                        })?;
                    }
                }
                Ok(())
            }
            Term::Borrow { target, obs, cont } => {
                self.validate_nested_data_tys(target, depth - 1)?;
                let tty = self.infer_zero(target)?;
                check_val_ty(self.env, self.ctx, &tty, target, "Borrow.target")?;
                let wt = cow_into_owned_metered(self.whnf_cow(&tty)?, &mut self.fuel)?;
                let oty = self.with_ctx_push([(Usage::Many, borrow_wrap(wt))], |w| {
                    w.validate_nested_data_tys(obs, depth - 1)?;
                    let ty = w.infer_zero(obs)?;
                    check_val_ty(w.env, w.ctx, &ty, obs, "Borrow.obs")?;
                    Ok(ty)
                })?;
                let ot = pop_type(&oty, 1)?;
                let os = shift_bounded(&ot, 1, 0)?;
                self.with_ctx_push([(Usage::Many, tty), (Usage::Many, os)], |w| {
                    w.validate_nested_data_tys(cont, depth - 1)
                })
            }
            other => other.try_visit_children(&mut |d, c| {
                if d > 0 {
                    Err(KernelError::ReductionFuelExhausted)
                } else {
                    self.validate_nested_data_tys(c, depth - 1)
                }
            }),
        }
    }
}

fn contains_borrow_ty(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
) -> Result<bool, KernelError> {
    TypeWalk::with_ctx(env, ctx).type_has(ty, false, true, 32)
}

fn borrow_field_ty(env: &Env, is_borrowed: bool, ty: Term) -> Result<Term, KernelError> {
    if !is_borrowed {
        return Ok(ty);
    }
    match type_props(env, &ty, 16)?.1 {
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
    expect_eq(env, ctx, &ty, expected)?;
    Ok(u)
}

fn type_props(
    env: &Env,
    ty: &Term,
    depth: usize,
) -> Result<(ResourceMode, CopyStatus, bool), KernelError> {
    let mut empty = Vec::new();
    TypeWalk::with_ctx(env, &mut empty).type_props(ty, depth)
}

fn term_mentions_universe(env: &Env, ty: &Term, depth: usize) -> Result<bool, KernelError> {
    if depth == 0 {
        return Ok(true);
    }
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::Type(_) => Ok(true),
        Term::DataTy { name, .. } => Ok(env.get_inductive(name).is_none_or(|d| d.level >= 1)),
        t if is_ground_value_ty(t) || matches!(t, Term::BorrowTy(_)) => Ok(false),
        Term::Pi { body_ty, .. } => term_mentions_universe(env, body_ty, depth - 1),
        Term::Sigma { .. } | Term::RecordTy(_) | Term::ArrayTy { .. } | Term::LazyTy(_) => {
            let mut found = false;
            w.try_visit_children(&mut |_, c| {
                if !found && term_mentions_universe(env, c, depth - 1)? {
                    found = true;
                }
                Ok(())
            })?;
            Ok(found)
        }
        _ => Ok(true),
    }
}

fn type_resource_mode_res(env: &Env, ty: &Term) -> Result<ResourceMode, KernelError> {
    Ok(type_props(env, ty, 16)?.0)
}

pub fn type_resource_mode(env: &Env, ty: &Term) -> ResourceMode {
    type_resource_mode_res(env, ty).unwrap_or(ResourceMode::LINEAR_UNIQUE)
}

/// Returns `true` iff `ty` is concretely copyable in `glam-kernel` (matches `Borrow`/`Match`/`Proj`).
pub fn is_copyable_type(env: &Env, ty: &Term) -> bool {
    type_props(env, ty, 16).is_ok_and(|(_, cs, _)| cs.is_copyable())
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
    let (cm, sc) = if mode == Usage::Zero || mult == Usage::Zero {
        (Usage::Zero, Usage::Zero)
    } else if mult == Usage::Many && !type_props(env, expected, 16)?.1.is_copyable() {
        (Usage::One, Usage::Many)
    } else {
        (Usage::One, Usage::One)
    };
    let u = check_expr(env, ctx, term, expected, cm)?;
    forbid_prop_runtime_capture(env, ctx, cm, expected, &u, prop_lbl)?;
    Ok(u.scale(sc))
}

fn ensure_binding_mult(env: &Env, mult: Usage, ty: &Term) -> Result<(), KernelError> {
    if mult == Usage::Many && type_resource_mode_res(env, ty)?.is_substructural() {
        return Err(KernelError::SubstructuralRequiresLinearUsage(
            ty.clone().into(),
        ));
    }
    Ok(())
}

fn check_inductive_field(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    decl_mode: ResourceMode,
    mult: Usage,
    fty: &Term,
    lbl: &str,
) -> Result<ResourceMode, KernelError> {
    check_first_order_raw(env, ctx, fty, lbl)?;
    let fm = type_resource_mode_res(env, fty)?;
    if fm.is_substructural() && (mult == Usage::Many || !decl_mode.is_substructural()) {
        return Err(KernelError::SubstructuralRequiresLinearUsage(
            fty.clone().into(),
        ));
    }
    Ok(fm)
}

fn has_escaping_borrow_return(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            let mut fuel = DEFAULT_FUEL;
            let pt = clone_metered(param_ty, &mut fuel)?;
            with_local(ctx, *mult, pt, |ctx| {
                has_escaping_borrow_return(env, ctx, body_ty, depth - 1)
            })
        }
        _ => contains_borrow_ty(env, ctx, &w),
    }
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

fn is_type_level(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<bool, KernelError> {
    is_type_level_rec(env, ctx, ty, 32)
}

fn is_type_level_rec(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::Type(_) | Term::Prop => Ok(true),
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            let mut fuel = DEFAULT_FUEL;
            let pt = clone_metered(param_ty, &mut fuel)?;
            with_local(ctx, *mult, pt, |ctx| {
                is_type_level_rec(env, ctx, body_ty, depth - 1)
            })
        }
        t if is_ground_value_ty(t) => Ok(false),
        Term::BorrowTy(inner) => is_type_level_rec(env, ctx, inner, depth - 1),
        Term::DataTy { name, .. } => Ok(env.get_inductive(name).is_none_or(|d| d.level >= 1)),
        _ => Ok(matches!(ensure_sort(env, ctx, &w)?, Term::Type(u) if u >= 1)),
    }
}

fn app_allows_substructural_arg(env: &Env, fun: &Term) -> Result<bool, KernelError> {
    let mut cur = whnf(env, fun, DEFAULT_FUEL)?;
    let mut idx = 0u32;
    while let Term::App { fun: f, .. } = &cur {
        idx = idx.saturating_add(1);
        cur = whnf(env, f, DEFAULT_FUEL)?;
    }
    Ok(
        matches!(&cur, Term::Global(g) if idx < 32 && env.get(g).is_some_and(|d| d.body.is_none() && (d.linear_type_params_mask & (1u32 << idx)) != 0)),
    )
}

fn check_val_ty(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    val: &Term,
    lbl: &str,
) -> Result<(), KernelError> {
    check_val_type_level(env, ctx, ty, val, || Ok(false), lbl)
}

fn ok_or_fuel<T>(r: Result<T, KernelError>) -> Result<Option<T>, KernelError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        Err(_) => Ok(None),
    }
}

fn check_data_ty_arg(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    exp_pty: &Term,
    arg: &Term,
    allow_sub: bool,
    lbl: &str,
    depth: usize,
) -> Result<(), KernelError> {
    if is_type_level(env, ctx, exp_pty)? {
        check_type_level_term(env, ctx, arg, allow_sub, lbl, depth)
    } else {
        check_prop_borrow(env, ctx, exp_pty, arg, lbl)
    }
}

fn check_prop_borrow(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    val: &Term,
    lbl: &str,
) -> Result<(), KernelError> {
    if TypeWalk::with_ctx(env, ctx).may_contain_type_or_prop(ty, 32)? {
        check_borrow_escape(contains_borrow_ty(env, ctx, val)?, lbl, val)?;
    }
    Ok(())
}

fn check_val_type_level(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    val: &Term,
    allow_sub: impl FnOnce() -> Result<bool, KernelError>,
    label: &str,
) -> Result<(), KernelError> {
    if is_type_level(env, ctx, ty)? {
        check_type_level_term(env, ctx, val, allow_sub()?, label, 32)
    } else {
        check_prop_borrow(env, ctx, ty, val, label)
    }
}

fn check_type_level_sub(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    sub: &Term,
    allow_sub: bool,
    label: &str,
    depth: usize,
) -> Result<(), KernelError> {
    let (sty, _) = with_ctx_rollback(ctx, |ctx| infer(env, ctx, sub, Usage::Zero))?;
    if is_type_level(env, ctx, &sty)? {
        check_type_level_term(env, ctx, sub, allow_sub, label, depth)?;
    }
    Ok(())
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
        let inst = shift_bounded(&subst_params_bounded(ft, type_args, &mut fuel)?, fi_s, 0)?;
        let (u, bt) = if is_borrowed && *fm != Usage::Zero {
            (mode * Usage::Many, borrow_field_ty(env, true, inst)?)
        } else {
            (mode * *fm, inst)
        };
        uses.push(u);
        entries.push(LocalEntry { mult: u, ty: bt });
    }
    ctx.extend(entries);
    Ok(uses)
}

fn check_type_level_term(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    allow_sub: bool,
    label: &str,
    depth: usize,
) -> Result<(), KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let w = whnf(env, term, DEFAULT_FUEL)?;
    match &w {
        Term::BorrowTy(_) => Err(KernelError::SecondClassBorrowEscaped(
            label.into(),
            w.into(),
        )),
        Term::Pi { .. } => {
            check_borrow_escape(contains_borrow_ty(env, ctx, &w)?, label, &w)?;
            if !is_prop(env, ctx, &w)? {
                return Err(KernelError::FirstClassFunctionForbidden(
                    label.into(),
                    w.into(),
                ));
            }
            Ok(())
        }
        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            check_borrow_escape(contains_borrow_ty(env, ctx, param_ty)?, label, param_ty)?;
            with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                check_type_level_term(env, ctx, body, allow_sub, label, depth - 1)
            })
        }
        Term::Rec {
            mult,
            arg_ty,
            ret_ty,
            body,
        } => {
            check_borrow_escape(contains_borrow_ty(env, ctx, arg_ty)?, label, arg_ty)?;
            with_rec_locals(ctx, *mult, *mult, arg_ty, ret_ty, |ctx| {
                check_type_level_term(env, ctx, body, allow_sub, label, depth - 1)
            })
        }
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => {
            if is_type_level(env, ctx, ty)? {
                check_type_level_term(env, ctx, val, allow_sub, label, depth - 1)?;
            }
            with_local(ctx, *mult, (**ty).clone(), |ctx| {
                check_type_level_term(env, ctx, body, allow_sub, label, depth - 1)
            })
        }
        Term::LetPair { pair, body } => {
            check_type_level_sub(env, ctx, pair, allow_sub, label, depth - 1)?;
            let (pt, _) = infer(env, ctx, pair, Usage::Zero)?;
            let (fm, ft, st) = expect_sigma(env, &pt)?;
            with_two_locals(ctx, (fm, *ft), (Usage::Many, *st), |ctx| {
                check_type_level_term(env, ctx, body, allow_sub, label, depth - 1)
            })
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            check_borrow_escape(contains_borrow_ty(env, ctx, ret_ty)?, label, ret_ty)?;
            check_type_level_sub(env, ctx, scrutinee, allow_sub, label, depth - 1)?;
            let (st, _) = infer(env, ctx, scrutinee, Usage::Zero)?;
            let (is_b, inner) = unwrap_borrow(env, &st)?;
            let Term::DataTy { name, args } = &inner else {
                return Err(KernelError::ExpectedInductive(inner.into()));
            };
            let decl = ind(env, name)?;
            for arm in arms {
                with_ctx_rollback(ctx, |ctx| {
                    let _ = push_match_arm_fields(
                        env,
                        ctx,
                        ctor(decl, arm.ctor_idx)?,
                        args,
                        is_b,
                        Usage::One,
                    )?;
                    check_type_level_term(env, ctx, &arm.body, allow_sub, label, depth - 1)
                })?;
            }
            Ok(())
        }
        Term::DataTy { .. }
        | Term::RecordTy(_)
        | Term::Sigma { .. }
        | Term::ArrayTy { .. }
        | Term::LazyTy(_) => {
            if !is_prop(env, ctx, &w)? {
                check_first_order_raw(env, ctx, &w, label)?;
            } else {
                check_borrow_escape(contains_borrow_ty(env, ctx, &w)?, label, &w)?;
            }
            if !allow_sub && type_resource_mode_res(env, &w)?.is_substructural() {
                return Err(KernelError::SubstructuralRequiresLinearUsage(w.into()));
            }
            if let Term::DataTy { name, args } = &w {
                for a in args {
                    check_type_level_sub(env, ctx, a, allow_sub, label, depth - 1)?;
                }
                if !args.is_empty() {
                    TypeWalk::with_ctx(env, ctx).validate_data_ty(name, args, depth - 1)?;
                }
            }
            Ok(())
        }
        Term::Borrow { target, obs, cont } => {
            check_type_level_sub(env, ctx, target, allow_sub, label, depth - 1)?;
            let (tty, _) = infer(env, ctx, target, Usage::Zero)?;
            let bty = borrow_wrap(whnf(env, &tty, DEFAULT_FUEL)?);
            let oty = with_local(ctx, Usage::Many, bty, |ctx| {
                check_type_level_sub(env, ctx, obs, allow_sub, label, depth - 1)?;
                Ok(infer(env, ctx, obs, Usage::Zero)?.0)
            })?;
            let oty_outer = pop_type(&oty, 1)?;
            with_two_locals(
                ctx,
                (Usage::Many, tty),
                (Usage::Many, shift_bounded(&oty_outer, 1, 0)?),
                |ctx| check_type_level_term(env, ctx, cont, allow_sub, label, depth - 1),
            )?;
            if !allow_sub && type_resource_mode_res(env, &w)?.is_substructural() {
                return Err(KernelError::SubstructuralRequiresLinearUsage(w.into()));
            }
            Ok(())
        }
        Term::Eq { .. } | Term::IsFlat(_) => {
            check_borrow_escape(contains_borrow_ty(env, ctx, &w)?, label, &w)
        }
        other => {
            check_borrow_escape(contains_borrow_ty(env, ctx, other)?, label, other)?;
            other.try_visit_children(&mut |d, c| {
                if d == 0 {
                    check_type_level_sub(env, ctx, c, allow_sub, label, depth - 1)
                } else {
                    Ok(())
                }
            })
        }
    }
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

fn check_borrow_escape(cond: bool, ctx: &str, ty: &Term) -> Result<(), KernelError> {
    (!cond)
        .then_some(())
        .ok_or_else(|| KernelError::SecondClassBorrowEscaped(ctx.into(), ty.clone().into()))
}

fn check_first_order_raw(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    label: &str,
) -> Result<(), KernelError> {
    if is_base_closed(ty) || !TypeWalk::with_ctx(env, ctx).type_has(ty, true, true, 32)? {
        return Ok(());
    }
    check_borrow_escape(contains_borrow_ty(env, ctx, ty)?, label, ty)?;
    Err(KernelError::FirstClassFunctionForbidden(
        label.into(),
        ty.clone().into(),
    ))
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
                check_first_order_raw(env, ctx, &e.ty, label)?;
                if forbid_sub {
                    if e.mult == Usage::One
                        || type_resource_mode_res(env, &e.ty)?.is_substructural()
                    {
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
    ty: &Term,
    u: &UsageVec,
    label: &str,
) -> Result<(), KernelError> {
    if mode == Usage::Zero || !is_prop(env, ctx, ty)? {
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

fn mentions_target(env: &Env, target: PosTarget<'_>, term: &Term, depth: usize) -> bool {
    if depth == 0 {
        return true;
    }
    let Ok(w) = whnf_if_redex(env, term) else {
        return true;
    };
    match (&*w, target) {
        (Term::DataTy { name, .. }, PosTarget::Data(t)) if name == t => true,
        (Term::Var(i), PosTarget::Param(p)) if *i == p => true,
        _ => w
            .try_visit_children(&mut |d, c| {
                let Some(st) = target.shift(d) else {
                    return Err(());
                };
                (!mentions_target(env, st, c, depth - 1))
                    .then_some(())
                    .ok_or(())
            })
            .is_err(),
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
    ) -> bool {
        target
            .shift(1)
            .zip(bdepth.checked_add(1))
            .is_some_and(|(st, nb)| self.strictly_pos(st, body, nb, depth))
    }

    fn strictly_pos(
        &self,
        target: PosTarget<'_>,
        term: &Term,
        bdepth: usize,
        depth: usize,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        let Ok(w) = whnf_if_redex(self.env, term) else {
            return false;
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
                uniform
                    || args
                        .iter()
                        .all(|a| !mentions_target(self.env, target, a, depth - 1))
            }
            Term::DataTy { name, args } => self.env.get_inductive(name).is_some_and(|decl| {
                args.len() == decl.param_strictly_positive.len()
                    && args
                        .iter()
                        .zip(&decl.param_strictly_positive)
                        .all(|(a, &sp)| {
                            if sp {
                                self.strictly_pos(target, a, bdepth, depth - 1)
                            } else {
                                !mentions_target(self.env, target, a, depth - 1)
                            }
                        })
            }),
            Term::Pi {
                param_ty, body_ty, ..
            } => {
                !mentions_target(self.env, target, param_ty, depth - 1)
                    && self.under_binder(target, bdepth, body_ty, depth - 1)
            }
            Term::App { fun, arg } => {
                !mentions_target(self.env, target, arg, depth - 1)
                    && self.strictly_pos(target, fun, bdepth, depth - 1)
            }
            // Explicit whitelist of strictly-positive type formers (`R3-S1-02`): stuck
            // binder-introducing eliminators (`LetPair`/`Match`/`Rec`/`Lam`/etc.) must not mention `target`!
            w if w.is_leaf() => true,
            Term::Sigma { fst_ty, snd_ty, .. } => {
                self.strictly_pos(target, fst_ty, bdepth, depth - 1)
                    && self.under_binder(target, bdepth, snd_ty, depth - 1)
            }
            Term::RecordTy(fs) => fs
                .iter()
                .all(|(_, f)| self.strictly_pos(target, f, bdepth, depth - 1)),
            Term::ArrayTy { len, elem_ty } => {
                !mentions_target(self.env, target, len, depth - 1)
                    && self.strictly_pos(target, elem_ty, bdepth, depth - 1)
            }
            Term::LazyTy(inner) | Term::BorrowTy(inner) | Term::IsFlat(inner) => {
                self.strictly_pos(target, inner, bdepth, depth - 1)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                !mentions_target(self.env, target, cond, depth - 1)
                    && self.strictly_pos(target, then_br, bdepth, depth - 1)
                    && self.strictly_pos(target, else_br, bdepth, depth - 1)
            }
            other => !mentions_target(self.env, target, other, depth - 1),
        }
    }
}

const MAX_SUBST_NODES: usize = 65_536;
const MAX_SUBST_DEPTH: usize = 128;
const MAX_WHNF_DEPTH: usize = 96;
const MAX_WHNF_CONCAT_BYTES: usize = 1_048_576;

fn term_nodes_and_var(
    term: &Term,
    target: Option<usize>,
    limit: usize,
) -> Option<(usize, usize, usize, bool)> {
    let mut stack = vec![(term, 0usize, 0usize)];
    let mut nodes = 0usize;
    let mut hits = 0usize;
    let mut max_hit_or_ast_d = 0usize;
    let mut has_free = false;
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
        Ok(Term::Prop) => Ok(true),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        _ => Ok(false),
    })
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
const MAX_INFER_DEPTH: usize = 96;
const MAX_INFER_STEPS: usize = 250_000;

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

/// Core bidirectional/synthesis QTT judgment:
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
            param_ty,
            body_ty,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(env, *mult, param_ty)?;
            let s2 = with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, body_ty)?;
                check_borrow_escape(
                    has_escaping_borrow_return(env, ctx, body_ty, 32)?,
                    "Pi.return",
                    body_ty,
                )?;
                Ok(s2)
            })?;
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
                let (bt, bu) = infer(env, ctx, body, mode)?;
                check_borrow_escape(
                    has_escaping_borrow_return(env, ctx, &bt, 32)?,
                    "Lam.return",
                    &bt,
                )?;
                check_prop_borrow(env, ctx, &bt, body, "Lam.Prop")?;
                Ok((bt, bu))
            })?;
            check_mult(n, exp, body_u.pop_last())?;
            let fn_ty = Term::pi(*mult, (**param_ty).clone(), body_ty);
            forbid_prop_runtime_capture(env, ctx, mode, &fn_ty, &body_u, "Prop.Lam")?;
            Ok((fn_ty, body_u))
        }

        Term::App { fun, arg } => {
            let (fun_ty, fun_u) = infer(env, ctx, fun, mode)?;
            let w = whnf(env, &fun_ty, DEFAULT_FUEL)?;
            let Term::Pi {
                mult,
                param_ty,
                body_ty,
            } = &w
            else {
                return Err(KernelError::ExpectedPi(Box::new(w)));
            };
            ensure_binding_mult(env, *mult, param_ty)?;
            let arg_u = check_expr_cbv(env, ctx, arg, param_ty, mode, *mult, "App.Prop")?;
            check_val_type_level(
                env,
                ctx,
                param_ty,
                arg,
                || app_allows_substructural_arg(env, fun),
                "TypeArg",
            )?;
            Ok((subst_top_bounded(body_ty, arg)?, fun_u.add(&arg_u)))
        }

        Term::Let { .. } => unreachable!("handled iteratively above"),

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            ensure_binding_mult(env, *fst_mult, fst_ty)?;
            if *fst_mult != Usage::Zero {
                check_first_order_raw(env, ctx, fst_ty, "Sigma.fst")?;
            } else {
                check_borrow_escape(contains_borrow_ty(env, ctx, fst_ty)?, "Sigma.fst", fst_ty)?;
            }
            let s2 = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                check_first_order_raw(env, ctx, snd_ty, "Sigma.snd")?;
                Ok(s2)
            })?;
            Ok((dep_sort(&s1, &s2, false), z()))
        }

        Term::Eq { ty, lhs, rhs } => {
            ensure_sort(env, ctx, ty)?;
            check_borrow_escape(contains_borrow_ty(env, ctx, ty)?, "Eq.ty", ty)?;
            check_expr(env, ctx, lhs, ty, Usage::Zero)?;
            check_expr(env, ctx, rhs, ty, Usage::Zero)?;
            check_prop_borrow(env, ctx, ty, lhs, "Eq.lhs")?;
            check_prop_borrow(env, ctx, ty, rhs, "Eq.rhs")?;
            Ok((Term::Prop, z()))
        }

        Term::Refl { ty, val } => {
            ensure_sort(env, ctx, ty)?;
            check_borrow_escape(contains_borrow_ty(env, ctx, ty)?, "Refl.ty", ty)?;
            check_expr(env, ctx, val, ty, Usage::Zero)?;
            check_prop_borrow(env, ctx, ty, val, "Refl.val")?;
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                z(),
            ))
        }

        Term::BorrowTy(inner) => Ok((ensure_sort(env, ctx, inner)?, z())),

        _ => infer_complex(env, ctx, term, mode),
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
            let _ = ensure_sort(env, ctx, ty)?;
            ensure_binding_mult(env, *mult, ty)?;
            let bind_mode = mode * *mult;
            let val_u = check_expr_cbv(env, ctx, val, ty, mode, *mult, "Let.Prop")?;
            check_val_ty(env, ctx, ty, val, "Let.TypeVal")?;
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
            ensure_binding_mult(env, sig_mult, &fst_ty)?;
            if sig_mult != Usage::Zero {
                check_first_order_raw(env, ctx, &fst_ty, "Pair.fst")?;
            } else {
                check_borrow_escape(contains_borrow_ty(env, ctx, &fst_ty)?, "Pair.fst", &fst_ty)?;
            }
            let u1 = check_expr_cbv(env, ctx, fst, &fst_ty, mode, *fst_mult, "Pair.fst")?;
            check_val_ty(env, ctx, &fst_ty, fst, "Sigma.TypeArg")?;
            let exp_snd = subst_top_bounded(&snd_ty, fst)?;
            check_first_order_raw(env, ctx, &exp_snd, "Pair.snd")?;
            let sm = sigma_snd_usage(env, ctx, Usage::One, *fst_mult, &exp_snd)?;
            let u2 = check_expr_cbv(env, ctx, snd, &exp_snd, mode, sm, "Pair.snd")?;
            check_val_ty(env, ctx, &exp_snd, snd, "Pair.TypeVal")?;
            Ok(((**sigma_ty).clone(), u1.add(&u2)))
        }

        Term::LetPair { pair, body } => {
            let (pair_ty, pair_u) = infer(env, ctx, pair, mode)?;
            forbid_prop_runtime_capture(env, ctx, mode, &pair_ty, &pair_u, "LetPair.pair")?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &pair_ty)?;
            ensure_binding_mult(env, fst_mult, &fst_ty)?;
            let fst_use = mode * fst_mult;
            let (body_ty, mut body_u, snd_use) = with_local(ctx, fst_use, *fst_ty, |ctx| {
                let su = sigma_snd_usage(env, ctx, mode, fst_mult, &snd_ty)?;
                with_local(ctx, su, *snd_ty, |ctx| infer(env, ctx, body, mode))
                    .map(|(bt, bu)| (bt, bu, su))
            })?;
            check_mult(n + 1, snd_use, body_u.pop_last())?;
            check_mult(n, fst_use, body_u.pop_last())?;
            let res_ty = pop_type(&body_ty, 2)?;
            // Forbid eliminating a `Prop`-sorted `Sigma` into non-`Prop` (standard CIC `Prop`
            // subsingleton restriction preserving `def_eq` congruence & Subject Reduction, `R14-S1-02`).
            if is_prop(env, ctx, &pair_ty)? && !is_prop(env, ctx, &res_ty)? {
                return Err(KernelError::TypeMismatch {
                    expected: Box::new(Term::Prop),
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
                check_first_order_raw(env, ctx, fty, &format!("RecordTy.{fname}"))?;
                if let Term::Type(u) = s {
                    max_u = max_u.max(u);
                }
            }
            Ok((Term::Type(max_u), z()))
        }

        Term::RecordVal(fields) => {
            check_unique_fields(fields)?;
            let (mut total_u, mut field_tys) = (z(), Vec::with_capacity(fields.len()));
            let mut rec_nodes = 1usize;
            for (fname, fval) in fields {
                let (fty, u) = infer(env, ctx, fval, mode)?;
                check_first_order_raw(env, ctx, &fty, &format!("RecordVal.{fname}"))?;
                forbid_prop_runtime_capture(env, ctx, mode, &fty, &u, "RecordVal.Prop")?;
                let (fnodes, _, _, _) =
                    term_nodes_and_var(&fty, None, MAX_SUBST_NODES.saturating_sub(rec_nodes))
                        .ok_or(KernelError::ReductionFuelExhausted)?;
                rec_nodes = rec_nodes.saturating_add(fnodes);
                check_val_ty(env, ctx, &fty, fval, "RecordVal.TypeVal")?;
                total_u = total_u.add(&u);
                field_tys.push((fname.clone(), fty));
            }
            Ok((Term::RecordTy(field_tys), total_u))
        }

        Term::Proj { expr, field } => {
            let (rec_ty, u) = infer(env, ctx, expr, mode)?;
            let (is_borrowed, inner) = unwrap_borrow(env, &rec_ty)?;
            let Term::RecordTy(fields) = &inner else {
                return Err(KernelError::ExpectedRecord(Box::new(inner)));
            };
            let mut found = None;
            for (k, fty) in fields {
                if k == field && found.is_none() {
                    found = Some(fty.clone());
                } else if !is_borrowed
                    && mode != Usage::Zero
                    && !is_prop(env, ctx, fty)?
                    && !type_props(env, fty, 16)?.1.is_copyable()
                {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(
                        fty.clone().into(),
                    ));
                }
            }
            let fty = found.ok_or_else(|| KernelError::UnknownField(field.clone()))?;
            Ok((borrow_field_ty(env, is_borrowed, fty)?, u))
        }

        Term::ArrayTy { len, elem_ty } => {
            let _ = check_expr(env, ctx, len, &Term::u64_ty(), Usage::Zero)?;
            let s = ensure_sort(env, ctx, elem_ty)?;
            check_first_order_raw(env, ctx, elem_ty, "ArrayTy.elem")?;
            Ok((s, z()))
        }
        Term::LazyTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            check_first_order_raw(env, ctx, inner, "LazyTy")?;
            Ok((s, z()))
        }
        Term::LazyVal(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            check_first_order_raw(env, ctx, &ty, "LazyVal")?;
            forbid_prop_runtime_capture(env, ctx, mode, &ty, &u, "LazyVal.Prop")?;
            check_val_ty(env, ctx, &ty, expr, "LazyVal.TypeVal")?;
            check_captured_ctx_entries(env, ctx, &u, false, "LazyVal.capture")?;
            Ok((Term::lazy_ty(ty), u))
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
            let _ = ensure_sort(env, ctx, ty)?;
            Ok((Term::Prop, z()))
        }
        Term::FlatProof(ty) => {
            let _ = ensure_sort(env, ctx, ty)?;
            if !is_flat_in_ctx(env, ty, 32, &mut DEFAULT_FUEL.clone(), &mut BTreeMap::new()) {
                return Err(KernelError::NotFlatType(ty.clone()));
            }
            Ok((Term::is_flat((**ty).clone()), z()))
        }

        Term::DataTy { name, args } => {
            let decl = ind(env, name)?;
            check_arity(format!("DataTy::{name}"), decl.params.len(), args.len())?;
            let mut fuel = DEFAULT_FUEL;
            let lbl = format!("DataTy::{name}");
            for (i, (arg, (_, pty))) in args.iter().zip(decl.params.iter()).enumerate() {
                let exp_pty = subst_params_bounded(pty, &args[..i], &mut fuel)?;
                let _ = check_expr(env, ctx, arg, &exp_pty, Usage::Zero)?;
                check_data_ty_arg(
                    env,
                    ctx,
                    &exp_pty,
                    arg,
                    decl.mode.is_substructural(),
                    &lbl,
                    32,
                )?;
            }
            if !args.is_empty() {
                TypeWalk::with_ctx(env, ctx).validate_data_ty(name, args, 32)?;
            }
            Ok((Term::Type(decl.level), z()))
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
                check_val_ty(env, ctx, &exp, fv, "Ctor.TypeVal")?;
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
            check_borrow_escape(
                contains_borrow_ty(env, ctx, ret_ty)?,
                "Match.return",
                ret_ty,
            )?;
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
                    check_prop_borrow(env, ctx, &arm_ty, &arm.body, "Match.Prop")?;
                    let fk =
                        isize::try_from(arm.field_count).map_err(|_| KernelError::UnboundVar(0))?;
                    expect_eq(env, ctx, &arm_ty, &shift_bounded(ret_ty, fk, 0)?)?;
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
            let _ = ensure_sort(env, ctx, &fn_ty)?;
            let arg_use = mode * *mult;
            let body_u = with_rec_locals(ctx, *mult, arg_use, arg_ty, ret_ty, |ctx| {
                let (body_ty, mut body_u) = infer(env, ctx, body, mode)?;
                check_mult(n + 1, arg_use, body_u.pop_last())?;
                let _ = body_u.pop_last();
                expect_eq(env, ctx, &body_ty, &shift_bounded(ret_ty, 1, 1)?)?;
                check_prop_borrow(env, ctx, &body_ty, body, "Rec.Prop")?;
                Ok(body_u)
            })?;
            check_structural_rec(body, 1, 0, &BTreeSet::new(), MAX_WHNF_DEPTH)?;
            for (i, e) in ctx.iter().enumerate() {
                if body_u.0[i] != Usage::Zero {
                    check_mult(i, e.mult, Usage::Many)?;
                }
            }
            forbid_prop_runtime_capture(env, ctx, mode, &fn_ty, &body_u, "Prop.Rec")?;
            Ok((fn_ty, body_u))
        }

        Term::Borrow { target, obs, cont } => {
            let (target_ty, target_u) = infer(env, ctx, target, mode)?;
            forbid_prop_runtime_capture(env, ctx, mode, &target_ty, &target_u, "Borrow.target")?;
            check_val_ty(env, ctx, &target_ty, target, "Borrow.target")?;
            let borrow_ty = borrow_wrap(whnf(env, &target_ty, DEFAULT_FUEL)?);
            let (obs_ty, mut obs_u) = with_local(ctx, mode * Usage::Many, borrow_ty, |ctx| {
                let (ty, u) = infer(env, ctx, obs, mode)?;
                check_val_ty(env, ctx, &ty, obs, "Borrow.obs")?;
                Ok((ty, u))
            })?;
            let _ = obs_u.pop_last();
            check_borrow_escape(mentions_var(0, &obs_ty), "Borrow.obs", &obs_ty)?;
            let obs_ty_outer = shift_bounded(&obs_ty, -1, 0)?;
            check_first_order_raw(env, ctx, &obs_ty_outer, "Borrow.obs")?;
            forbid_prop_runtime_capture(env, ctx, mode, &obs_ty_outer, &obs_u, "Borrow.obs")?;
            let target_use = if type_props(env, &target_ty, 16)?.1.is_copyable() {
                mode * Usage::Many
            } else {
                mode
            };
            let res_use = if is_prop(env, ctx, &obs_ty_outer)? {
                Usage::Zero
            } else if type_props(env, &obs_ty_outer, 16)?.1.is_copyable() {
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
                if !is_prop(env, ctx, &fail_snd)?
                    && !type_props(env, &fail_snd, 16)?.1.is_copyable()
                {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(
                        fail_snd.into(),
                    ));
                }
            }
            let u2 = check_expr(env, ctx, fallback, &t1, mode)?;
            for (i, entry) in ctx.iter().enumerate() {
                if u1.0[i] != Usage::Zero || u2.0[i] != Usage::Zero {
                    let (rm, _, maybe_u) = type_props(env, &entry.ty, 16)?;
                    if rm.is_unique() || (entry.mult == Usage::One && maybe_u) {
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
) -> Result<Usage, KernelError> {
    if is_prop(env, ctx, snd_ty)? {
        Ok(Usage::Zero)
    } else if fst_mult == Usage::Many && type_props(env, snd_ty, 16)?.1.is_copyable() {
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
    let out_b = match (op, red.as_slice()) {
        (PrimOp::StrConcat, [Term::StrVal(x), Term::StrVal(y)]) => x.len().saturating_add(y.len()),
        (PrimOp::BytesConcat, [Term::BytesVal(x), Term::BytesVal(y)]) => {
            x.len().saturating_add(y.len())
        }
        (PrimOp::BytesPushLe(k), [Term::BytesVal(b), _]) => b.len().saturating_add(k.byte_len()),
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
        (PrimOp::BytesEq, [Term::BytesVal(x), Term::BytesVal(y)]) if x.len() == y.len() => x.len(),
        _ => 0,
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
            Term::Proj { expr, field } => {
                let wr = whnf_cow(env, expr, fuel, depth - 1)?;
                if let Term::RecordVal(fs) = &*wr
                    && let Some((_, v)) = fs.iter().find(|(k, _)| k == field)
                {
                    WhnfStep::Continue(clone_metered(v, fuel)?)
                } else {
                    return Ok(Cow::Owned(Term::proj(
                        cow_into_owned_metered(wr, fuel)?,
                        field.clone(),
                    )));
                }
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

fn as_subterms(t: &Term) -> Option<(u8, usize, [&Term; 3])> {
    const D: &Term = &Term::UnitTy;
    match t {
        Term::LazyTy(x) => Some((0, 1, [x, D, D])),
        Term::LazyVal(x) => Some((1, 1, [x, D, D])),
        Term::Force(x) => Some((2, 1, [x, D, D])),
        Term::IsFlat(x) => Some((3, 1, [x, D, D])),
        Term::BorrowTy(x) => Some((4, 1, [x, D, D])),
        Term::App { fun: a, arg: b } => Some((5, 2, [a, b, D])),
        Term::ArrayTy { len: a, elem_ty: b } => Some((6, 2, [a, b, D])),
        Term::TryAlt {
            primary: a,
            fallback: b,
        } => Some((7, 2, [a, b, D])),
        Term::Eq {
            ty: a,
            lhs: b,
            rhs: c,
        } => Some((8, 3, [a, b, c])),
        Term::If {
            cond: a,
            then_br: b,
            else_br: c,
        } => Some((9, 3, [a, b, c])),
        Term::Pair {
            fst_mult: m,
            fst: a,
            snd: b,
            sigma_ty: t,
        } => Some((10 + m.tag(), 3, [t, a, b])),
        _ => None,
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
    if let Some(fa) = try_fold_abelian_const(env, ctx, &wa, fuel, depth - 1)? {
        return def_eq_inner(env, ctx, &fa, &wb, fuel, depth - 1);
    }
    if let Some(fb) = try_fold_abelian_const(env, ctx, &wb, fuel, depth - 1)? {
        return def_eq_inner(env, ctx, &wa, &fb, fuel, depth - 1);
    }
    let eq_res = def_eq_structural(env, ctx, &wa, &wb, fuel, depth - 1)?;
    if eq_res {
        return Ok(true);
    }
    // Fall back to `Prop` proof-irrelevance OR type-directed Record/`Pi`-into-Record eta
    // ONLY when WHNF + structural comparison disagrees (`R4-S1-03`, `R14-S1-03`).
    if let Some(ta) = try_infer_zero(env, ctx, &wa)? {
        let a_prop = is_prop(env, ctx, &ta)?;
        let a_eta = !a_prop
            && matches!(
                &*whnf_cow(env, &ta, fuel, MAX_WHNF_DEPTH)?,
                Term::RecordTy(_) | Term::Pi { .. }
            );
        if (a_prop || a_eta)
            && let Some(tb) = try_infer_zero(env, ctx, &wb)?
            && def_eq_inner(env, ctx, &ta, &tb, fuel, depth - 1)?
            && (a_prop || def_eq_by_type_eta(env, ctx, &wa, &wb, &ta, fuel, depth - 1)?)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn def_eq_by_type_eta(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    ty: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let wt = whnf_cow(env, ty, fuel, MAX_WHNF_DEPTH)?;
    match &*wt {
        Term::RecordTy(fs) => {
            for (k, _) in fs {
                if !def_eq_inner(
                    env,
                    ctx,
                    &Term::proj(clone_metered(a, fuel)?, k),
                    &Term::proj(clone_metered(b, fuel)?, k),
                    fuel,
                    depth - 1,
                )? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => with_local(ctx, *mult, clone_metered(param_ty, fuel)?, |ctx| {
            let fa = Term::app(shift_bounded(a, 1, 0)?, Term::Var(0));
            let fb = Term::app(shift_bounded(b, 1, 0)?, Term::Var(0));
            def_eq_by_type_eta(env, ctx, &fa, &fb, body_ty, fuel, depth - 1)
        }),
        _ => Ok(false),
    }
}

fn def_eq_structural(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if let Some((k, ..)) = abelian_op(wa).or_else(|| abelian_op(wb)) {
        return abelian_eq(env, ctx, k, wa, wb, fuel, depth);
    }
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
        (Term::RecordTy(f1), Term::RecordTy(f2)) | (Term::RecordVal(f1), Term::RecordVal(f2)) => {
            if f1.len() != f2.len() {
                return Ok(false);
            }
            for ((k1, v1), (k2, v2)) in f1.iter().zip(f2) {
                if k1 != k2 || !def_eq_inner(env, ctx, v1, v2, fuel, depth)? {
                    return Ok(false);
                }
            }
            Ok(true)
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
        ) => Ok(f1 == f2 && def_eq_inner(env, ctx, e1, e2, fuel, depth)?),
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 }) => {
            Ok(n1 == n2 && eq_slice(env, ctx, a1, a2, fuel, depth)?)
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
        ) => Ok(n1 == n2
            && c1 == c2
            && eq_slice(env, ctx, t1, t2, fuel, depth)?
            && eq_slice(env, ctx, f1, f2, fuel, depth)?),
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 }) => {
            Ok(o1 == o2 && eq_slice(env, ctx, a1, a2, fuel, depth)?)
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

/// Collect a linear combination of `IntKind` `k` terms; returns `Some(c)` iff all non-constant
/// atoms cancel to `0` modulo `2^w`, unifying `abelian_eq` and `try_fold_abelian_const` (`R14-S1-01`).
fn abelian_collect(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    k: IntKind,
    mut work: Vec<(Term, u64)>,
    fuel: &mut usize,
    depth: usize,
) -> Result<Option<u64>, KernelError> {
    let (mut diff, mut atoms) = (0u64, Vec::new());
    while let Some((t, sign)) = work.pop() {
        *fuel = fuel
            .checked_sub(1)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        charge_infer_step()?;
        let w = whnf_cow(env, &t, fuel, MAX_WHNF_DEPTH)?;
        if let Term::IntVal(k2, v) = *w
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
            work.push((clone_metered(rhs, fuel)?, rs));
            work.push((clone_metered(lhs, fuel)?, sign));
        } else {
            atoms.push((cow_into_owned_metered(w, fuel)?, sign));
        }
    }
    let mut merged: Vec<(Term, u64)> = Vec::new();
    for (atom, coeff) in atoms {
        let mut found = false;
        for (r, tot) in &mut merged {
            if def_eq_inner(env, ctx, r, &atom, fuel, depth)? {
                *tot = k.normalize(tot.wrapping_add(coeff));
                found = true;
                break;
            }
        }
        if !found {
            merged.push((atom, k.normalize(coeff)));
        }
    }
    Ok(merged
        .iter()
        .all(|(_, c)| *c == 0)
        .then_some(k.normalize(diff)))
}

fn abelian_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    k: IntKind,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let work = vec![
        (clone_metered(a, fuel)?, 1u64),
        (clone_metered(b, fuel)?, k.normalize(u64::MAX)),
    ];
    Ok(abelian_collect(env, ctx, k, work, fuel, depth)? == Some(0))
}

/// Fold stuck `PrimOp`/`If`/elimination redexes whose abelian subexpressions cancel to a constant
/// (e.g., `IntEq(x - x, 0) ~> true`) so `def_eq` stays strictly congruent with `abelian_eq` (`R14-S1-01`).
fn try_fold_abelian_const(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    t: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<Option<Term>, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Ok(None);
    }
    if let Some((k, ..)) = abelian_op(t) {
        let work = vec![(clone_metered(t, fuel)?, 1u64)];
        return Ok(abelian_collect(env, ctx, k, work, fuel, depth - 1)?.map(|c| Term::IntVal(k, c)));
    }
    match t {
        Term::PrimOp { op, args } => {
            let mut folded: Option<Vec<Term>> = None;
            for (i, a) in args.iter().enumerate() {
                if matches!(op, PrimOp::IntExact(_, _)) && i == 2 {
                    if let Some(f) = &mut folded {
                        f.push(clone_metered(a, fuel)?);
                    }
                    continue;
                }
                if let Some(fa) = try_fold_abelian_const(env, ctx, a, fuel, depth - 1)? {
                    let f = match &mut folded {
                        Some(v) => v,
                        None => {
                            let mut v = Vec::with_capacity(args.len());
                            for prev in &args[..i] {
                                v.push(clone_metered(prev, fuel)?);
                            }
                            folded = Some(v);
                            folded.as_mut().unwrap()
                        }
                    };
                    f.push(fa);
                } else if let Some(f) = &mut folded {
                    f.push(clone_metered(a, fuel)?);
                }
            }
            if let Some(f) = folded {
                return Ok(Some(whnf_primop(env, *op, &f, fuel, MAX_WHNF_DEPTH)?));
            }
            Ok(None)
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            if let Some(Term::BoolVal(b)) = try_fold_abelian_const(env, ctx, cond, fuel, depth - 1)?
            {
                return Ok(Some(clone_metered(
                    if b { then_br } else { else_br },
                    fuel,
                )?));
            }
            Ok(None)
        }
        Term::App { fun, arg } => Ok(try_fold_abelian_const(env, ctx, fun, fuel, depth - 1)?
            .map(|f| -> Result<Term, KernelError> { Ok(Term::app(f, clone_metered(arg, fuel)?)) })
            .transpose()?),
        Term::Proj { expr, field } => {
            Ok(try_fold_abelian_const(env, ctx, expr, fuel, depth - 1)?
                .map(|e| Term::proj(e, field)))
        }
        Term::Force(expr) => {
            Ok(try_fold_abelian_const(env, ctx, expr, fuel, depth - 1)?.map(Term::force))
        }
        Term::LetPair { pair, body } => {
            Ok(try_fold_abelian_const(env, ctx, pair, fuel, depth - 1)?
                .map(|p| -> Result<Term, KernelError> {
                    Ok(Term::let_pair(p, clone_metered(body, fuel)?))
                })
                .transpose()?)
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            if let Some(s) = try_fold_abelian_const(env, ctx, scrutinee, fuel, depth - 1)? {
                let mut cloned_arms = Vec::with_capacity(arms.len());
                for a in arms {
                    cloned_arms.push(crate::MatchArm {
                        ctor_idx: a.ctor_idx,
                        field_count: a.field_count,
                        body: clone_metered(&a.body, fuel)?,
                    });
                }
                return Ok(Some(Term::Match {
                    scrutinee: Box::new(s),
                    ret_ty: Box::new(clone_metered(ret_ty, fuel)?),
                    arms: cloned_arms,
                }));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}
