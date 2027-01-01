//! Erased staged evaluator for QTT-checked `glam` terms and `ResolvedObject`s.
//!
//! Enforces and exploits the invariants from `docs/DataAndAcceleration.md`:
//! - **Zero-cost `0`-erasure**: `Usage::Zero` `Let` bindings, `Lam` arguments, and `Prop`
//!   witnesses are skipped completely at runtime (`Value::Erased`).
//! - **Second-class functions**: non-escaping lambdas/methods specialize directly inside
//!   bulk parallel combinators (`array_tabulate`, `array_map`, `array_reduce`, `array_scan`,
//!   `for_range`, `iterate_until`) without allocating heap closures.
//! - **Multicore deterministic parallelism**: `array_tabulate`, `array_map`, `array_reduce`,
//!   `array_scan` (Blelloch parallel prefix sum), and `par_pair` run via `std::thread::scope`
//!   with bit-identical results across 1..N threads.
//! - **Linear `1` in-place array updates**: `array_set` mutates unboxed `ArrayBuf` in `O(1)`.
//! - **Lazy memoized object slots & first-order `Lazy A` handles** powering lazy Merkle `Dir`s.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

/// Hard call-depth ceiling preventing uncatchable Rust stack overflow on cyclic slots or deep Rec
/// even on default 2 MiB debug test stacks (`R2-S3-10`, matches `MAX_ELAB_DEPTH`/`MAX_CHECK_DEPTH`).
const MAX_EVAL_DEPTH: usize = 128;

#[inline]
fn is_closed_simple_ty(t: &Term) -> bool {
    match t {
        Term::UnitTy
        | Term::BoolTy
        | Term::IntTy(_)
        | Term::StrTy
        | Term::BytesTy
        | Term::Sort(_) => true,
        Term::LazyTy(inner) | Term::BorrowTy(inner) => is_closed_simple_ty(inner),
        _ => false,
    }
}

#[inline]
fn is_dynamic_type_term(t: &Term) -> bool {
    matches!(
        t,
        Term::If { .. }
            | Term::Match { .. }
            | Term::App { .. }
            | Term::Force(_)
            | Term::Let { .. }
            | Term::LetPair { .. }
            | Term::Borrow { .. }
            | Term::Global(GlobalKey::Slot(_) | GlobalKey::Layer { .. })
    )
}

#[inline]
fn term_node_weight(cur: &Term) -> usize {
    match cur {
        Term::StrVal(s) => 1usize.saturating_add(s.len() / 64),
        Term::BytesVal(b) => 1usize.saturating_add(b.len() / 64),
        Term::Ctor {
            data_name,
            fields,
            type_args,
            ..
        } => 1usize
            .saturating_add(data_name.len() / 64)
            .saturating_add(fields.len())
            .saturating_add(type_args.len()),
        Term::Match { arms, .. } => 1usize.saturating_add(arms.len()),
        Term::DataTy { name, args } => 1usize
            .saturating_add(name.len() / 64)
            .saturating_add(args.len()),
        Term::PrimOp { args, .. } => 1usize.saturating_add(args.len()),
        Term::Global(key) => match key {
            GlobalKey::Slot(name)
            | GlobalKey::Prior(name)
            | GlobalKey::Layer { slot: name, .. } => 1usize.saturating_add(name.len() / 64),
            GlobalKey::Builtin(_) | GlobalKey::Meta(_) => 1,
        },
        _ => 1,
    }
}

#[inline]
fn is_unfold_redex(t: &Term) -> bool {
    matches!(
        t,
        Term::Global(_)
            | Term::App { .. }
            | Term::Let { .. }
            | Term::If { .. }
            | Term::PrimOp { .. }
            | Term::Force(_)
            | Term::LetPair { .. }
            | Term::Match { .. }
            | Term::Borrow { .. }
            | Term::TryAlt { .. }
    )
}

#[inline]
fn is_ground_non_dep_ty(t: &Term) -> bool {
    matches!(
        t,
        Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _))
    )
}

/// Bounded `O(1)`-capped AST size (and optional closedness under `binder_depth`) check
/// (<= `max_nodes` AST nodes) returning `Some(node_count)` when valid (`R11-S3-03`, `R16-HB-02`, `R16-HC-04`).
fn count_term_nodes_under(
    term: &Term,
    max_nodes: usize,
    closed_only: bool,
    binder_depth: usize,
) -> Option<usize> {
    let mut stack: Vec<(&Term, usize)> = vec![(term, binder_depth)];
    let mut nodes = 0usize;
    while let Some((cur, depth)) = stack.pop() {
        nodes += 1;
        if nodes > max_nodes {
            return None;
        }
        if let Term::Var(i) = cur {
            if closed_only && *i >= depth {
                return None;
            }
            continue;
        }
        let _ = cur.try_visit_children(&mut |b, child| {
            stack.push((child, depth + b));
            Ok::<(), ()>(())
        });
    }
    Some(nodes)
}

fn term_within_nodes(term: &Term, max_nodes: usize, closed_only: bool) -> bool {
    count_term_nodes_under(term, max_nodes, closed_only, 0).is_some()
}

fn is_small_closed_term(term: &Term) -> bool {
    term_within_nodes(term, 64, true)
}

fn is_small_term(term: &Term) -> bool {
    term_within_nodes(term, 64, false)
}

/// Strictly budgeted (`<= 64` total nodes) recursive dependent-type hint projector preserving
/// bound variables under `binder_depth`, `Term::Pi` returning `Prop`, `Sigma`, `DataTy`, `ArrayTy`,
/// `BorrowTy`, and `LazyTy` (`R15-S3-04`, `R16-HB-02`, `R16-HC-04`).
fn project_closed_ty_inner(
    ty: &Term,
    depth: usize,
    binder_depth: usize,
    budget: &mut usize,
    interesting: &mut bool,
) -> Option<Term> {
    if depth == 0 || *budget == 0 {
        return None;
    }
    if let Some(n) = count_term_nodes_under(ty, (*budget).min(64), true, binder_depth) {
        *budget = budget.saturating_sub(n);
        if !matches!(
            ty,
            Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _))
        ) {
            *interesting = true;
        }
        return Some(ty.clone());
    }
    *budget -= 1;
    match ty {
        Term::Var(i) if *i < binder_depth => {
            *interesting = true;
            Some(Term::Var(*i))
        }
        Term::Eq { .. } | Term::IsFlat(_) => {
            *interesting = true;
            Some(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal))
        }
        Term::DataTy { name, args } if args.len() <= 64 && args.len() <= *budget => {
            let mut projected = Vec::with_capacity(args.len());
            for a in args {
                if *budget == 0 {
                    return None;
                }
                let pa = project_closed_ty_inner(a, depth - 1, binder_depth, budget, interesting)
                    .unwrap_or(Term::UnitTy);
                projected.push(pa);
            }
            Some(Term::DataTy {
                name: name.clone(),
                args: projected,
            })
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let pf = project_closed_ty_inner(fst_ty, depth - 1, binder_depth, budget, interesting)
                .unwrap_or(Term::UnitTy);
            if *budget == 0 {
                return None;
            }
            let ps =
                project_closed_ty_inner(snd_ty, depth - 1, binder_depth + 1, budget, interesting)
                    .unwrap_or(Term::UnitTy);
            Some(Term::sigma(*fst_mult, pf, ps))
        }
        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => {
            // NEVER replace an unprojectable `param_ty` (e.g. an open `Borrow`-sorted var) with
            // `UnitTy`, which would falsely classify a `Comp 0` `Pi` as `Prop` (`R17-S3-01`)!
            let pp =
                project_closed_ty_inner(param_ty, depth - 1, binder_depth, budget, interesting)?;
            if *budget == 0 {
                return None;
            }
            let pb =
                project_closed_ty_inner(body_ty, depth - 1, binder_depth + 1, budget, interesting)?;
            Some(Term::pi_mode(*mult, *fn_mode, pp, pb))
        }
        Term::ArrayTy { len, elem_ty } => {
            let pe =
                project_closed_ty_inner(elem_ty, depth - 1, binder_depth, budget, interesting)?;
            let pl = if let Some(n) =
                count_term_nodes_under(len, (*budget).min(64), true, binder_depth)
            {
                *budget = budget.saturating_sub(n);
                (**len).clone()
            } else {
                Term::u64_val(0)
            };
            Some(Term::array_ty(pl, pe))
        }
        Term::BorrowTy(inner) => {
            // Always preserve `Term::BorrowTy` wrapper even when `inner` is open (`R17-S3-01`)!
            let pi = project_closed_ty_inner(inner, depth - 1, binder_depth, budget, interesting)
                .unwrap_or(Term::UnitTy);
            *interesting = true;
            Some(Term::borrow_ty(pi))
        }
        Term::LazyTy(inner) => {
            let pi = project_closed_ty_inner(inner, depth - 1, binder_depth, budget, interesting)?;
            Some(Term::lazy_ty(pi))
        }
        _ => None,
    }
}

fn project_small_closed_ty_hint(ty: &Term) -> Option<Arc<Term>> {
    if is_ground_non_dep_ty(ty) {
        return None;
    }
    if is_small_closed_term(ty) {
        return Some(Arc::new(ty.clone()));
    }
    let mut interesting = false;
    let mut budget = 64usize;
    let res = project_closed_ty_inner(ty, 8, 0, &mut budget, &mut interesting)?;
    (interesting && is_small_closed_term(&res)).then(|| Arc::new(res))
}

use glam_kernel::{
    BuiltinId, Env, GlobalKey, IntKind, PrimOp, Sort, Term, Usage, eval_add_carry,
    eval_arith_checked, eval_mul_wide, eval_sub_borrow,
};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::arena::{ArenaStats, ArenaTracker, symbolic_node_count_with_work};
use crate::artifact::{Artifact, BlobRope, Dir, LazyArtifact};
use crate::value::{
    ArrayBuf, ENV_FLAG_BORROW_TYPE_VAL, ENV_FLAG_ERASED_TYPE_VAL, ENV_FLAG_NON_PROP_SORT,
    ENV_FLAG_PROP_FAMILY, LazyHandle, Value,
};

/// Execution limits & concurrency settings (keeps untrusted `META.view.*` evaluation safe).
#[derive(Clone, Copy, Debug)]
pub struct EvalConfig {
    /// Hard evaluation step budget (prevents runaway resource use in `glam serve`).
    pub max_steps: usize,
    /// Number of worker threads for data-parallel array combinators (`1` = single-threaded).
    pub threads: usize,
    /// Minimum array length before spawning parallel worker chunks.
    pub par_threshold: usize,
}

impl Default for EvalConfig {
    fn default() -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1);
        Self {
            max_steps: 5_000_000,
            threads,
            par_threshold: 2048,
        }
    }
}

/// Errors produced during staged evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalError {
    StepBudgetExhausted(usize),
    UnboundVar(usize),
    UnknownSlot(String),
    AbstractSlot(String),
    FirstClassFunctionEscaped,
    TypeError(String),
    PrimOpError(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EvalError {}

/// Standard QTT kernel environment declaring the Phase 1 erased runtime primitives
/// (arrays, bulk parallel combinators, bounded loops, bytes, and lazy Merkle `Dir`s).
/// Delegates to `glam_obj::builtin_runtime_env()` as the single source of truth (`H2 #2.1`).
pub fn std_eval_env() -> Env {
    glam_obj::builtin_runtime_env()
}

/// Builtin runtime arity and `Usage::Zero` erased-parameter bitmask (`bit i == 1` => arg `i` is erased).
fn builtin_spec(b: BuiltinId) -> Option<(usize, u32)> {
    match b {
        BuiltinId::ArrayTabulate => Some((3, 0b0001)),
        BuiltinId::ArrayMap => Some((5, 0b00111)),
        BuiltinId::ArrayGet => Some((4, 0b0011)),
        BuiltinId::ArraySet => Some((5, 0b0011)),
        BuiltinId::ArrayReduce => Some((5, 0b0011)),
        BuiltinId::ArrayScan => Some((5, 0b0011)),
        BuiltinId::ArrayU32ToBytesLe => Some((2, 0b0001)),
        BuiltinId::ForRange | BuiltinId::ForRangeLin => Some((4, 0b0001)),
        BuiltinId::IterateUntil => Some((4, 0b0001)),
        BuiltinId::ParPair => Some((4, 0b0011)),
        BuiltinId::DirInsertBlob | BuiltinId::DirInsertDir | BuiltinId::DirInsertLazyBlob => {
            Some((3, 0))
        }
        BuiltinId::DirTabulateLazy => Some((2, 0)),
        BuiltinId::EqSubst => Some((6, 0b01_1111)),
        BuiltinId::EqSubstProp => Some((6, 0b11_1111)),
        BuiltinId::Quot => Some((2, 0b11)),
        BuiltinId::QuotMk => Some((3, 0b011)),
        BuiltinId::QuotLift => Some((6, 0b01_0111)),
        BuiltinId::QuotInd | BuiltinId::QuotSound | BuiltinId::FunExt | BuiltinId::FunExtZero => {
            Some((5, 0b1_1111))
        }
        BuiltinId::IntAddComm(_) | BuiltinId::IntSubEqAddNeg(_) => Some((2, 0b11)),
        BuiltinId::IntAddAssoc(_) | BuiltinId::IntExactEqWrap(_, _) => Some((3, 0b111)),
        BuiltinId::IntAddZero(_) | BuiltinId::IntAddNegCancel(_) => Some((1, 0b1)),
        BuiltinId::Dir
        | BuiltinId::Blob
        | BuiltinId::Cursor
        | BuiltinId::Obligation
        | BuiltinId::DirEmpty => None,
    }
}

/// Proof-producing builtins (`Prop`-sorted outputs, excluding `EqSubst`/`Quot`/`QuotMk`/`QuotLift`).
#[inline]
fn is_erased_proof_builtin(b: BuiltinId) -> bool {
    b.is_proof_builtin()
        && !matches!(
            b,
            BuiltinId::EqSubst | BuiltinId::Quot | BuiltinId::QuotMk | BuiltinId::QuotLift
        )
}

/// Safe de Bruijn index resolution (`idx.checked_add(1)` prevents `usize::MAX` overflow, `R2-S3-Low1`).
#[inline]
fn db_pos(env_len: usize, idx: usize) -> Result<usize, EvalError> {
    idx.checked_add(1)
        .and_then(|s| env_len.checked_sub(s))
        .ok_or(EvalError::UnboundVar(idx))
}

/// Internal evaluator stack slot: first-order `Value` (carrying `linear` ownership tag for
/// `O(1)` in-place `array_set` move), non-escaping second-class callable, or partially applied
/// builtin (`R2-S3-05`). NEVER stored in `Value`.
#[derive(Clone, Debug)]
enum EnvSlot {
    Val {
        val: Value,
        linear: bool,
        prop_family: bool,
        erased_type_val: bool,
        borrow_type_val: bool,
        non_prop_sort_val: bool,
        ty_hint: Option<Arc<Term>>,
    },
    SecondClass {
        term: Arc<Term>,
        env: Arc<[EnvSlot]>,
        ty_hint: Option<Arc<Term>>,
    },
    PartialBuiltin {
        builtin: BuiltinId,
        args: Vec<PendingArg>,
    },
    PartialRec {
        term: Arc<Term>,
        env: Arc<[EnvSlot]>,
        applied: Vec<PendingArg>,
    },
}

/// Queued argument for unified second-class callable dispatch (`R2-S3-04` lazy `0`-erasure).
#[derive(Clone, Debug)]
enum PendingArg {
    Uneval {
        term: Arc<Term>,
        env: Arc<[EnvSlot]>,
    },
    Slot(EnvSlot),
}

/// Zero-clone root handle for `apply_callable_to_slot` (`R7-S3-01`).
enum CallableRoot<'a> {
    Borrowed(&'a Term),
    Shared(Arc<Term>),
}

/// Zero-clone head handle for `unfold_type_head` (`R7-S3-01`).
enum UnfoldTerm<'a> {
    Borrowed(&'a Term),
    Shared(Arc<Term>),
    Owned(Term),
}

/// Lightweight local binder type hint for `is_erased_proof_term_in_scope` (`R8-S3-02`).
#[derive(Clone)]
enum LocalTy<'a> {
    None,
    Borrowed(&'a Term),
    Shared(Arc<Term>),
}

/// Lockstep local erasure/type-hint, `Prop`-family, erased/borrow/non-Prop-sort type-value,
/// and optional known-value binder scope (`R10-S3-03`, `R10-S3-04`, `R14-S3-04`, `R17-S3-02`,
/// `R17-S3-03`, `R20-HA-04`).
struct ErasureScope<'a> {
    locals: Vec<(bool, LocalTy<'a>)>,
    prop_vars: Vec<bool>,
    erased_type_vals: Vec<bool>,
    borrow_type_vals: Vec<bool>,
    non_prop_sort_vals: Vec<bool>,
    vals: Vec<Option<Value>>,
}

type ScopeTail<'a> = (
    Vec<(bool, LocalTy<'a>)>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<Option<Value>>,
);

impl<'a> ErasureScope<'a> {
    fn new() -> Self {
        Self {
            locals: Vec::new(),
            prop_vars: Vec::new(),
            erased_type_vals: Vec::new(),
            borrow_type_vals: Vec::new(),
            non_prop_sort_vals: Vec::new(),
            vals: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.locals.len()
    }

    #[inline]
    fn push(&mut self, erased: bool, ty: LocalTy<'a>, is_prop_family: bool) {
        self.push_full(
            erased,
            ty,
            is_prop_family,
            is_prop_family,
            false,
            false,
            None,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_full(
        &mut self,
        erased: bool,
        ty: LocalTy<'a>,
        is_prop_family: bool,
        is_erased_type_val: bool,
        is_borrow_type_val: bool,
        is_non_prop_sort_val: bool,
        val: Option<Value>,
    ) {
        let (v_pf, v_etv, v_btv, v_nps) = val
            .as_ref()
            .map(Value::erased_flags)
            .unwrap_or((false, false, false, false));
        let pf = is_prop_family || v_pf;
        let nps = is_non_prop_sort_val || v_nps;
        self.locals.push((erased, ty));
        self.prop_vars.push(pf);
        self.erased_type_vals
            .push(is_erased_type_val || v_etv || pf || nps);
        self.borrow_type_vals.push(is_borrow_type_val || v_btv);
        self.non_prop_sort_vals.push(nps);
        self.vals.push(val);
    }

    #[inline]
    fn push_with_val(
        &mut self,
        erased: bool,
        ty: LocalTy<'a>,
        is_prop_family: bool,
        val: Option<Value>,
    ) {
        self.push_full(
            erased,
            ty,
            is_prop_family,
            is_prop_family,
            false,
            false,
            val,
        );
    }

    #[inline]
    fn pop(&mut self) {
        self.locals.pop();
        self.prop_vars.pop();
        self.erased_type_vals.pop();
        self.borrow_type_vals.pop();
        self.non_prop_sort_vals.pop();
        self.vals.pop();
    }

    #[inline]
    fn truncate(&mut self, n: usize) {
        self.locals.truncate(n);
        self.prop_vars.truncate(n);
        self.erased_type_vals.truncate(n);
        self.borrow_type_vals.truncate(n);
        self.non_prop_sort_vals.truncate(n);
        self.vals.truncate(n);
    }

    #[inline]
    fn push_falses(&mut self, k: usize) {
        self.locals
            .resize(self.locals.len() + k, (false, LocalTy::None));
        self.prop_vars.resize(self.prop_vars.len() + k, false);
        self.erased_type_vals
            .resize(self.erased_type_vals.len() + k, false);
        self.borrow_type_vals
            .resize(self.borrow_type_vals.len() + k, false);
        self.non_prop_sort_vals
            .resize(self.non_prop_sort_vals.len() + k, false);
        self.vals.resize(self.vals.len() + k, None);
    }

    #[inline]
    fn split_off(&mut self, at: usize) -> ScopeTail<'a> {
        (
            self.locals.split_off(at),
            self.prop_vars.split_off(at),
            self.erased_type_vals.split_off(at),
            self.borrow_type_vals.split_off(at),
            self.non_prop_sort_vals.split_off(at),
            self.vals.split_off(at),
        )
    }

    #[inline]
    fn extend_tail(&mut self, tail: ScopeTail<'a>) {
        self.locals.extend(tail.0);
        self.prop_vars.extend(tail.1);
        self.erased_type_vals.extend(tail.2);
        self.borrow_type_vals.extend(tail.3);
        self.non_prop_sort_vals.extend(tail.4);
        self.vals.extend(tail.5);
    }
}

#[inline]
fn is_prop_var_in_scope(idx: usize, prop_vars: &[bool], env: &[EnvSlot]) -> bool {
    if idx < prop_vars.len() {
        prop_vars[prop_vars.len() - 1 - idx]
    } else {
        db_pos(env.len(), idx - prop_vars.len()).is_ok_and(|pos| {
            matches!(
                env[pos],
                EnvSlot::Val {
                    prop_family: true,
                    ..
                }
            )
        })
    }
}

#[inline]
fn is_erased_var_in_scope(idx: usize, scope: &ErasureScope<'_>, env: &[EnvSlot]) -> bool {
    if idx < scope.prop_vars.len() {
        let pos = scope.prop_vars.len() - 1 - idx;
        scope.prop_vars[pos] || scope.erased_type_vals[pos]
    } else {
        db_pos(env.len(), idx - scope.prop_vars.len()).is_ok_and(|pos| {
            matches!(
                env[pos],
                EnvSlot::Val {
                    prop_family: true,
                    ..
                } | EnvSlot::Val {
                    erased_type_val: true,
                    ..
                }
            )
        })
    }
}

impl std::ops::Deref for UnfoldTerm<'_> {
    type Target = Term;
    #[inline]
    fn deref(&self) -> &Term {
        match self {
            UnfoldTerm::Borrowed(t) => t,
            UnfoldTerm::Shared(a) => a.as_ref(),
            UnfoldTerm::Owned(t) => t,
        }
    }
}

impl UnfoldTerm<'_> {
    #[inline]
    fn as_ref(&self) -> &Term {
        self
    }

    fn into_owned(self) -> Term {
        match self {
            UnfoldTerm::Borrowed(t) => t.clone(),
            UnfoldTerm::Shared(a) => (*a).clone(),
            UnfoldTerm::Owned(t) => t,
        }
    }
}

impl EnvSlot {
    #[inline]
    fn val(v: Value) -> Self {
        Self::val_full(v, false, false, false, false, false, None)
    }

    #[inline]
    fn with_mult(mult: Usage, v: Value) -> Self {
        Self::val_full(v, mult == Usage::One, false, false, false, false, None)
    }

    /// Canonical normalizing constructor (`R17-S3-04`, `R20-HA-04`): NEVER stores
    /// `Value::ErasedMeta(_)` inside `EnvSlot::Val.val`, folding its 4-bit metadata flags directly
    /// into the slot fields!
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn val_full(
        v: Value,
        linear: bool,
        prop_family: bool,
        erased_type_val: bool,
        borrow_type_val: bool,
        non_prop_sort_val: bool,
        ty_hint: Option<Arc<Term>>,
    ) -> Self {
        if v.is_erased() {
            let (v_pf, v_etv, v_btv, v_nps) = v.erased_flags();
            let pf = prop_family || v_pf;
            let nps = non_prop_sort_val || v_nps;
            EnvSlot::Val {
                val: Value::Erased,
                linear,
                prop_family: pf,
                erased_type_val: erased_type_val || v_etv || pf || nps,
                borrow_type_val: borrow_type_val || v_btv,
                non_prop_sort_val: nps,
                ty_hint,
            }
        } else {
            EnvSlot::Val {
                val: v,
                linear,
                prop_family,
                erased_type_val,
                borrow_type_val,
                non_prop_sort_val,
                ty_hint,
            }
        }
    }

    #[inline]
    fn erased_full(
        prop_family: bool,
        erased_type_val: bool,
        borrow_type_val: bool,
        non_prop_sort_val: bool,
    ) -> Self {
        EnvSlot::Val {
            val: Value::Erased,
            linear: false,
            prop_family,
            erased_type_val: erased_type_val || prop_family || non_prop_sort_val,
            borrow_type_val,
            non_prop_sort_val,
            ty_hint: None,
        }
    }

    #[inline]
    fn into_value(self) -> Result<Value, EvalError> {
        match self {
            EnvSlot::Val {
                val,
                prop_family,
                erased_type_val,
                borrow_type_val,
                non_prop_sort_val,
                ..
            } => {
                if val.is_erased() {
                    Ok(Value::erased_with_flags(
                        prop_family,
                        erased_type_val,
                        borrow_type_val,
                        non_prop_sort_val,
                    ))
                } else {
                    Ok(val)
                }
            }
            EnvSlot::SecondClass { .. }
            | EnvSlot::PartialBuiltin { .. }
            | EnvSlot::PartialRec { .. } => Err(EvalError::FirstClassFunctionEscaped),
        }
    }

    #[inline]
    fn with_ty_hint(mut self, hint: Option<Arc<Term>>) -> Self {
        match &mut self {
            EnvSlot::Val { ty_hint, .. } | EnvSlot::SecondClass { ty_hint, .. }
                if ty_hint.is_none() =>
            {
                *ty_hint = hint;
            }
            _ => {}
        }
        self
    }

    #[inline]
    fn ty_hint(&self) -> Option<&Arc<Term>> {
        match self {
            EnvSlot::Val { ty_hint, .. } | EnvSlot::SecondClass { ty_hint, .. } => ty_hint.as_ref(),
            _ => None,
        }
    }

    #[inline]
    fn type_flags(&self) -> u8 {
        match self {
            EnvSlot::Val {
                prop_family,
                erased_type_val,
                borrow_type_val,
                non_prop_sort_val,
                ..
            } => {
                (if *prop_family {
                    ENV_FLAG_PROP_FAMILY
                } else {
                    0
                }) | (if *erased_type_val {
                    ENV_FLAG_ERASED_TYPE_VAL
                } else {
                    0
                }) | (if *borrow_type_val {
                    ENV_FLAG_BORROW_TYPE_VAL
                } else {
                    0
                }) | (if *non_prop_sort_val {
                    ENV_FLAG_NON_PROP_SORT
                } else {
                    0
                })
            }
            _ => 0,
        }
    }
}

/// Non-escaping second-class callable passed transiently into higher-order builtins (`map`, `scan`, etc.).
#[derive(Clone, Debug)]
struct SecondClassFn {
    slot: EnvSlot,
}

/// RAII decrement guard bounding total concurrent parallel worker threads across nested combinators (`R2-S3-10`).
struct MultiThreadSlotGuard<'a> {
    counter: &'a AtomicUsize,
    reserved: usize,
}

impl Drop for MultiThreadSlotGuard<'_> {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.counter.fetch_sub(self.reserved, Ordering::Relaxed);
        }
    }
}

/// Memoized, thread-safe staged evaluator over a resolved open object (`ResolvedObject`).
pub struct ObjectEvaluator {
    object: Arc<ResolvedObject>,
    config: EvalConfig,
    memo: RwLock<HashMap<SlotPath, Value>>,
    layer_memo: RwLock<HashMap<(u32, String), Value>>,
    resolved_terms: RwLock<HashMap<GlobalKey, Arc<Term>>>,
    steps: AtomicUsize,
    active_par_threads: AtomicUsize,
    arena: ArenaTracker,
}

impl ObjectEvaluator {
    pub fn new(object: ResolvedObject, config: EvalConfig) -> Arc<Self> {
        Arc::new(Self {
            object: Arc::new(object),
            config,
            memo: RwLock::new(HashMap::new()),
            layer_memo: RwLock::new(HashMap::new()),
            resolved_terms: RwLock::new(HashMap::new()),
            steps: AtomicUsize::new(0),
            active_par_threads: AtomicUsize::new(0),
            arena: ArenaTracker::new(),
        })
    }

    pub fn from_arc(object: Arc<ResolvedObject>, config: EvalConfig) -> Arc<Self> {
        Arc::new(Self {
            object,
            config,
            memo: RwLock::new(HashMap::new()),
            layer_memo: RwLock::new(HashMap::new()),
            resolved_terms: RwLock::new(HashMap::new()),
            steps: AtomicUsize::new(0),
            active_par_threads: AtomicUsize::new(0),
            arena: ArenaTracker::new(),
        })
    }

    pub fn steps_executed(&self) -> usize {
        self.steps.load(Ordering::Relaxed)
    }

    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.snapshot()
    }

    /// Resolve a typed `GlobalKey` (`Slot` or `Layer { idx, slot }`)
    /// into its memoized executable `Arc<Term>` without re-cloning per call (`R7-S3-01`).
    fn resolve_global_eval_term(&self, key: &GlobalKey) -> Result<Arc<Term>, EvalError> {
        if let Some(cached) = self
            .resolved_terms
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
        {
            return Ok(Arc::clone(cached));
        }
        let (sp, explicit_layer) = match key {
            GlobalKey::Slot(name) => (SlotPath::from_dotted(name), None),
            GlobalKey::Layer { idx, slot } => (SlotPath::from_dotted(slot), Some(*idx as usize)),
            GlobalKey::Builtin(b) => return Err(EvalError::UnknownSlot(format!("{b:?}"))),
            GlobalKey::Prior(s) => return Err(EvalError::UnknownSlot(format!("prior:{s}"))),
            GlobalKey::Meta(m) => return Err(EvalError::UnknownSlot(format!("meta:{m}"))),
        };
        let Some(slot) = self.object.slots.get(&sp) else {
            return Err(EvalError::UnknownSlot(format!("{key:?}")));
        };
        let ResolvedSlot::Term { layers, .. } = slot else {
            return Err(EvalError::AbstractSlot(format!("{key:?}")));
        };
        if layers.is_empty() {
            return Err(EvalError::AbstractSlot(format!("{key:?}")));
        }
        let layer_idx = match explicit_layer {
            Some(i) if i < layers.len() => i,
            Some(_) => return Err(EvalError::UnknownSlot(format!("{key:?}"))),
            None => layers.len() - 1,
        };
        let raw = &layers[layer_idx].term;
        self.charge_term_weight_div(raw, 16)?;
        let resolved = if layer_idx == 0 {
            Arc::new(raw.clone())
        } else {
            let prior_key = GlobalKey::Prior(sp.env_symbol());
            let prev_layer_key = GlobalKey::Layer {
                idx: (layer_idx - 1) as u32,
                slot: sp.to_dotted(),
            };
            Arc::new(rewrite_global_key(raw, &prior_key, &prev_layer_key))
        };
        self.resolved_terms
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.clone(), Arc::clone(&resolved));
        Ok(resolved)
    }

    /// Look up the contract `Term` for a typed `GlobalKey` (`Slot` or `Layer`, `R7-S3-05`).
    fn lookup_slot_contract(&self, key: &GlobalKey) -> Option<&Term> {
        match key {
            GlobalKey::Layer { idx, slot } => {
                let sp = SlotPath::from_dotted(slot);
                if let Some(ResolvedSlot::Term { layers, .. }) = self.object.slots.get(&sp) {
                    return layers.get(*idx as usize).map(|l| &l.contract);
                }
                None
            }
            GlobalKey::Slot(name) => {
                let sp = SlotPath::from_dotted(name);
                match self.object.slots.get(&sp) {
                    Some(
                        ResolvedSlot::Term { contract, .. }
                        | ResolvedSlot::Abstract { contract, .. },
                    ) => Some(contract),
                    _ => None,
                }
            }
            GlobalKey::Builtin(_) | GlobalKey::Prior(_) | GlobalKey::Meta(_) => None,
        }
    }

    /// Fail immediately if a prior helper (such as `unfold_type_head` or `is_erased_type`)
    /// exhausted the step budget (`R7-S3-02`).
    #[inline]
    fn check_step_budget(&self) -> Result<(), EvalError> {
        if self.steps.load(Ordering::Relaxed) > self.config.max_steps {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        Ok(())
    }

    /// Charge `weight / divisor` steps incrementally for an AST traversal/clone without
    /// heap allocation on leaf terms (`R7-S3-01`, `R7-S3-02`).
    fn charge_term_weight_div(&self, term: &Term, divisor: usize) -> Result<usize, EvalError> {
        self.charge_term_weight_and_has_free(term, divisor, 0)
            .map(|(w, _)| w)
    }

    /// Charge `weight / divisor` steps AND collect every syntactic free `Term::Var(i)` pointing
    /// into an outer environment of length `env_len` (`R8-S3-01`, `R13-S3-05`).
    fn charge_term_weight_and_free_vars(
        &self,
        term: &Term,
        divisor: usize,
        env_len: usize,
    ) -> Result<(usize, HashSet<usize>), EvalError> {
        let div = divisor.max(1);
        let mut free_vars = HashSet::new();
        match term {
            Term::Var(i) => {
                if *i < env_len {
                    free_vars.insert(*i);
                }
                return Ok((1, free_vars));
            }
            Term::Global(_)
            | Term::UnitVal
            | Term::BoolVal(_)
            | Term::IntVal(_, _)
            | Term::Sort(_)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy => return Ok((1, free_vars)),
            Term::StrVal(s) => {
                let w = 1usize.saturating_add(s.len() / 64);
                if w >= div {
                    self.charge_steps(w / div)?;
                }
                return Ok((w, free_vars));
            }
            Term::BytesVal(b) => {
                let w = 1usize.saturating_add(b.len() / 64);
                if w >= div {
                    self.charge_steps(w / div)?;
                }
                return Ok((w, free_vars));
            }
            _ => {}
        }
        let mut stack = vec![(term, 0usize)];
        let mut weight = 0usize;
        let mut carry = 0usize;
        while let Some((cur, d)) = stack.pop() {
            if env_len > 0
                && let Term::Var(i) = cur
                && let Some(free_idx) = i.checked_sub(d)
                && free_idx < env_len
            {
                free_vars.insert(free_idx);
            }
            let w = term_node_weight(cur);
            weight = weight.saturating_add(w);
            carry = carry.saturating_add(w);
            if carry >= div {
                self.charge_steps(carry / div)?;
                carry %= div;
            }
            let _ = cur.try_visit_children(&mut |delta, c| {
                stack.push((c, d.saturating_add(delta)));
                Ok::<(), ()>(())
            });
        }
        Ok((weight, free_vars))
    }

    fn charge_term_weight_and_has_free(
        &self,
        term: &Term,
        divisor: usize,
        env_len: usize,
    ) -> Result<(usize, bool), EvalError> {
        let (w, fv) = self.charge_term_weight_and_free_vars(term, divisor, env_len)?;
        Ok((w, !fv.is_empty()))
    }

    #[inline]
    fn clone_term_metered_arc(&self, term: &Term) -> Result<Arc<Term>, EvalError> {
        self.charge_term_weight_div(term, 16)?;
        Ok(Arc::new(term.clone()))
    }

    /// Bounded, metered single-use check guarding destructive `Usage::One` linear moves (`R7-S3-03`).
    #[inline]
    fn check_linear_single_use(
        &self,
        ty: &Term,
        body: &Term,
        target: usize,
        sat_lams: usize,
    ) -> Result<bool, EvalError> {
        if matches!(
            ty,
            Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy
        ) {
            return Ok(false);
        }
        const MAX_SCAN_NODES: usize = 512;
        let (ok, scanned) =
            runtime_var_uses_at_most_one_bounded(body, target, sat_lams, MAX_SCAN_NODES);
        if scanned >= 16 {
            self.charge_steps(scanned / 16)?;
        }
        Ok(ok)
    }

    /// Reserve up to `want` additional OS worker threads under `self.config.threads` (`R2-S3-10`).
    fn acquire_worker_slots(&self, want: usize) -> MultiThreadSlotGuard<'_> {
        let cap = self.config.threads.saturating_sub(1);
        if want == 0 || cap == 0 {
            return MultiThreadSlotGuard {
                counter: &self.active_par_threads,
                reserved: 0,
            };
        }
        let mut reserved = 0usize;
        let _ = self
            .active_par_threads
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                let avail = cap.saturating_sub(cur);
                let take = avail.min(want);
                reserved = take;
                (take > 0).then_some(cur + take)
            });
        MultiThreadSlotGuard {
            counter: &self.active_par_threads,
            reserved,
        }
    }

    /// Charge `n` steps against `max_steps` (used both per evaluation step and for bulk byte allocations).
    #[inline]
    fn charge_steps(&self, n: usize) -> Result<(), EvalError> {
        let s = self.steps.fetch_add(n, Ordering::Relaxed).saturating_add(n);
        if s > self.config.max_steps {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        Ok(())
    }

    /// Evaluate a concrete slot by `SlotPath`, memoizing its first-order `Value`.
    ///
    /// Skips memoizing values that contain a `Dir` (whose lazy thunks capture `Arc<Self>`)
    /// to prevent strong reference cycles leaking `ObjectEvaluator` (AUD-058).
    pub fn eval_slot(self: &Arc<Self>, path: &SlotPath) -> Result<Value, EvalError> {
        let mut task_live = 0usize;
        self.eval_slot_depth(path, 0, &mut task_live)
    }

    fn eval_slot_depth(
        self: &Arc<Self>,
        path: &SlotPath,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if let Some(cached) = self
            .memo
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(path)
        {
            return Ok(cached.clone());
        }
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        // Erase type schemas (`DataDecl`/`StructDecl`), `0`-erased `Abstract` slots, and non-Sort
        // erased `Term` slots (including dynamic `dyn_ty` contracts evaluated at runtime,
        // `R3-S3-06`, `R18-HA-06`, `R20-HB-03`).
        let mut is_sort_slot = false;
        if let Some(slot) = self.object.slots.get(path) {
            match slot {
                ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {
                    return Ok(Value::Erased);
                }
                ResolvedSlot::Abstract { contract, .. } => {
                    let (erased, _) =
                        self.type_erased_and_sort_runtime(contract, &[], depth + 1, task_live)?;
                    if erased {
                        self.check_step_budget()?;
                        return Ok(Value::Erased);
                    }
                }
                ResolvedSlot::Term { contract, .. } => {
                    let (erased, is_dyn_sort) =
                        self.type_erased_and_sort_runtime(contract, &[], depth + 1, task_live)?;
                    if erased {
                        self.check_step_budget()?;
                        if self.is_non_prop_sort_ty(contract) || is_dyn_sort {
                            is_sort_slot = true;
                        } else {
                            return Ok(Value::Erased);
                        }
                    }
                }
            }
            self.check_step_budget()?;
        }
        let elab = self.resolve_global_eval_term(&GlobalKey::Slot(path.to_dotted()))?;
        let val = match self.eval_inner(&elab, &mut [], depth + 1, task_live) {
            Ok(v) => v,
            Err(EvalError::AbstractSlot(_)) if is_sort_slot => {
                self.eval_sort_slot_fallback(path)?
            }
            Err(e) => return Err(e),
        };
        let (has_dir, scanned) = value_contains_dir_with_work(&val);
        if scanned >= 16 {
            self.charge_steps(scanned / 16)?;
        }
        if !has_dir {
            self.memo
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(path.clone(), val.clone());
        }
        Ok(val)
    }

    /// Metered bounded substitution for `unfold_type_head` (`R5-S3-01`, `R5-S3-03`, `R8-S3-03`):
    /// caps AST nodes (65,536), depth (128), weights record/string/bytes payloads, and charges
    /// evaluator steps incrementally so even bailing-out scans cannot amplify CPU unmetered.
    fn subst_top_bounded_eval(&self, body: &Term, val: &Term, val_shift: isize) -> Option<Term> {
        const MAX_NODES: usize = 65_536;
        const MAX_DEPTH: usize = 128;
        let count = |term: &Term, target: Option<usize>| -> Option<(usize, usize, usize)> {
            let mut stack = vec![(term, 0usize, 0usize)];
            let mut nodes = 0usize;
            let mut carry = 0usize;
            let mut hits = 0usize;
            let mut max_d = 0usize;
            while let Some((cur, d, ast_d)) = stack.pop() {
                let w = term_node_weight(cur);
                nodes = nodes.saturating_add(w);
                carry = carry.saturating_add(w);
                if carry >= 64 {
                    self.charge_steps(carry / 64).ok()?;
                    carry %= 64;
                }
                if nodes > MAX_NODES || ast_d > MAX_DEPTH {
                    return None;
                }
                if target.is_none() {
                    max_d = max_d.max(ast_d);
                } else if let (Some(t), Term::Var(v)) = (target, cur)
                    && *v == t.saturating_add(d)
                {
                    hits += 1;
                    max_d = max_d.max(ast_d);
                }
                let _ = cur.try_visit_children(&mut |delta, c| {
                    stack.push((c, d.saturating_add(delta), ast_d + 1));
                    Ok::<(), ()>(())
                });
            }
            Some((nodes, hits, max_d))
        };
        let (bn, hits, max_hit_d) = count(body, Some(0))?;
        let out_nodes = if hits > 0 {
            let (vn, _, val_d) = count(val, None)?;
            if max_hit_d.saturating_add(val_d) > MAX_DEPTH {
                return None;
            }
            bn.saturating_add(hits.saturating_mul(vn))
        } else {
            bn
        };
        if out_nodes > MAX_NODES {
            return None;
        }
        if self.charge_steps((out_nodes / 128).max(1)).is_err() {
            return None;
        }
        if hits == 0 {
            return Some(body.shift(-1, 0));
        }
        if val_shift == 0 {
            Some(body.subst_top(val))
        } else {
            Some(body.subst_top(&val.shift(val_shift, 0)))
        }
    }

    /// Capture-avoiding simultaneous substitution of `args` (outermost-first) into `body`
    /// without unmetered upfront `body.clone()` (`R5-S3-01`, `R8-S3-03`).
    fn subst_params_bounded_eval(&self, body: &Term, args: &[Term]) -> Option<Term> {
        let k = args.len();
        if k == 0 {
            self.charge_term_weight_div(body, 16).ok()?;
            return Some(body.clone());
        }
        let mut iter = args.iter().rev().enumerate();
        let (i0, arg0) = iter.next()?;
        let mut cur = self.subst_top_bounded_eval(body, arg0, (k - 1 - i0) as isize)?;
        for (i, arg) in iter {
            cur = self.subst_top_bounded_eval(&cur, arg, (k - 1 - i) as isize)?;
        }
        Some(cur)
    }

    /// Metered, depth/node-bounded De Bruijn shift; when `delta < 0`, returns `None` if `term`
    /// references any free variable `< (-delta)` (matching kernel `pop_type`, `R10-S3-04`).
    fn shift_bounded_eval(&self, term: &Term, delta: isize) -> Option<Term> {
        const MAX_NODES: usize = 65_536;
        const MAX_DEPTH: usize = 128;
        let pop_count = if delta < 0 {
            usize::try_from(-delta).ok()?
        } else {
            0
        };
        let mut stack = vec![(term, 0usize, 0usize)];
        let mut nodes = 0usize;
        let mut carry = 0usize;
        let mut has_free = false;
        while let Some((cur, d, ast_d)) = stack.pop() {
            let w = term_node_weight(cur);
            nodes = nodes.saturating_add(w);
            carry = carry.saturating_add(w);
            if carry >= 64 {
                self.charge_steps(carry / 64).ok()?;
                carry %= 64;
            }
            if nodes > MAX_NODES || ast_d > MAX_DEPTH {
                return None;
            }
            if let Term::Var(v) = cur
                && *v >= d
            {
                let rel = *v - d;
                if rel < pop_count {
                    return None;
                }
                has_free = true;
            }
            let _ = cur.try_visit_children(&mut |dd, c| {
                stack.push((c, d.saturating_add(dd), ast_d + 1));
                Ok::<(), ()>(())
            });
        }
        if carry > 0 {
            self.charge_steps(1).ok()?;
        }
        if !has_free || delta == 0 {
            Some(term.clone())
        } else {
            Some(term.shift(delta, 0))
        }
    }

    /// Snapshot `env` into an `O(1)`-clonable `Arc<[EnvSlot]>` with metered step charge (`R5-S3-02`).
    fn snapshot_env(&self, env: &[EnvSlot]) -> Result<Arc<[EnvSlot]>, EvalError> {
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        Ok(Arc::from(env))
    }

    /// Materialize a mutable `Vec<EnvSlot>` copy with metered step charge (`R6-S3-01`).
    #[inline]
    fn clone_env_metered(&self, env: &[EnvSlot]) -> Result<Vec<EnvSlot>, EvalError> {
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        Ok(env.to_vec())
    }

    /// Materialize a mutable `Vec<EnvSlot>` copy with `extra` spare capacity and metered step charge (`R6-S3-01`).
    #[inline]
    fn extend_env_metered(&self, env: &[EnvSlot], extra: usize) -> Result<Vec<EnvSlot>, EvalError> {
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        let mut out = Vec::with_capacity(env.len() + extra);
        out.extend_from_slice(env);
        Ok(out)
    }

    /// Unfold type-alias globals (including `@prior` override layers via `resolve_global_eval_term`)
    /// and bounded β-reductions without unfolding opaque `Prop` terms or overflowing AST/step budgets
    /// (`R3-S3-06`, `R5-S3-01`, `R5-S3-03`, `R5-S3-07`, `R7-S3-01`, `R7-S3-02`, `R7-S3-05`).
    fn unfold_type_head<'a>(&'a self, ty: &'a Term, mut depth: usize) -> UnfoldTerm<'a> {
        const MAX_FOLD_BYTES: usize = 1_048_576;
        let mut cur: UnfoldTerm<'a> = UnfoldTerm::Borrowed(ty);
        while depth > 0 {
            depth -= 1;
            if self.charge_steps(1).is_err() {
                break;
            }
            match cur.as_ref() {
                Term::Global(name) => {
                    if let Some(contract) = self.lookup_slot_contract(name) {
                        // Never unfold `Prop`-contracted slots (opaque in `glam-obj` and already erased, `R5-S3-03`)!
                        if matches!(
                            contract,
                            Term::Sort(Sort::Prop) | Term::Eq { .. } | Term::IsFlat(_)
                        ) {
                            break;
                        }
                        if let Ok(resolved) = self.resolve_global_eval_term(name) {
                            cur = UnfoldTerm::Shared(resolved);
                            continue;
                        }
                    }
                    break;
                }
                Term::App { fun, arg } => {
                    let head = self.unfold_type_head(fun, depth);
                    match head.as_ref() {
                        Term::Lam { body, .. } => {
                            if let Some(next) = self.subst_top_bounded_eval(body, arg, 0) {
                                cur = UnfoldTerm::Owned(next);
                                continue;
                            }
                        }
                        Term::Rec {
                            index_params, body, ..
                        } if index_params.is_empty() => {
                            let wa = self.unfold_type_head(arg, depth);
                            if matches!(wa.as_ref(), Term::Ctor { .. })
                                && self.charge_term_weight_div(head.as_ref(), 16).is_ok()
                                && self.charge_term_weight_div(wa.as_ref(), 16).is_ok()
                                && let Some(next) = self.subst_params_bounded_eval(
                                    body,
                                    &[head.as_ref().clone(), wa.into_owned()],
                                )
                            {
                                cur = UnfoldTerm::Owned(next);
                                continue;
                            }
                        }
                        _ => {
                            let mut rev_prev = Vec::new();
                            let mut h = head.as_ref();
                            while let Term::App { fun: f, arg: a } = h {
                                rev_prev.push(a.as_ref());
                                h = f.as_ref();
                            }
                            if let Term::Rec {
                                index_params, body, ..
                            } = h
                                && !index_params.is_empty()
                                && rev_prev.len() == index_params.len()
                            {
                                rev_prev.reverse();
                                let wa = self.unfold_type_head(arg, depth);
                                if matches!(wa.as_ref(), Term::Ctor { .. })
                                    && self.charge_term_weight_div(h, 16).is_ok()
                                    && self.charge_term_weight_div(wa.as_ref(), 16).is_ok()
                                {
                                    let mut vals = Vec::with_capacity(index_params.len() + 2);
                                    vals.push(h.clone());
                                    let mut ok = true;
                                    for a in rev_prev {
                                        if self.charge_term_weight_div(a, 16).is_err() {
                                            ok = false;
                                            break;
                                        }
                                        vals.push(a.clone());
                                    }
                                    vals.push(wa.into_owned());
                                    if ok
                                        && let Some(next) =
                                            self.subst_params_bounded_eval(body, &vals)
                                    {
                                        cur = UnfoldTerm::Owned(next);
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                Term::Let { val, body, .. } => {
                    if let Some(next) = self.subst_top_bounded_eval(body, val, 0) {
                        cur = UnfoldTerm::Owned(next);
                        continue;
                    }
                    break;
                }
                Term::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    let c = self.unfold_type_head(cond, depth);
                    match c.as_ref() {
                        Term::BoolVal(true) => {
                            if self.charge_term_weight_div(then_br, 16).is_err() {
                                break;
                            }
                            cur = UnfoldTerm::Owned((**then_br).clone());
                            continue;
                        }
                        Term::BoolVal(false) => {
                            if self.charge_term_weight_div(else_br, 16).is_err() {
                                break;
                            }
                            cur = UnfoldTerm::Owned((**else_br).clone());
                            continue;
                        }
                        _ => break,
                    }
                }
                Term::PrimOp { op, args } => {
                    let mut unfolded_args = Vec::with_capacity(args.len());
                    let mut budget_ok = true;
                    for a in args {
                        let u = self.unfold_type_head(a, depth);
                        if self.charge_term_weight_div(&u, 16).is_err() {
                            budget_ok = false;
                            break;
                        }
                        unfolded_args.push(u.into_owned());
                    }
                    if !budget_ok {
                        break;
                    }
                    let arg_bytes: usize = unfolded_args
                        .iter()
                        .map(|a| match a {
                            Term::StrVal(s) => s.len(),
                            Term::BytesVal(b) => b.len(),
                            _ => 0,
                        })
                        .sum();
                    if arg_bytes > MAX_FOLD_BYTES || self.charge_steps(arg_bytes / 64).is_err() {
                        break;
                    }
                    if let Some(folded) = op.eval_const(&unfolded_args) {
                        cur = UnfoldTerm::Owned(folded);
                        continue;
                    }
                    break;
                }
                Term::Force(expr) => {
                    let e = self.unfold_type_head(expr, depth);
                    if let Term::LazyVal(inner) = e.as_ref() {
                        if self.charge_term_weight_div(inner, 16).is_err() {
                            break;
                        }
                        cur = UnfoldTerm::Owned((**inner).clone());
                        continue;
                    }
                    break;
                }
                Term::LetPair { pair, body } => {
                    let p = self.unfold_type_head(pair, depth);
                    if let Term::Pair { fst, snd, .. } = p.as_ref()
                        && self.charge_term_weight_div(fst, 16).is_ok()
                        && self.charge_term_weight_div(snd, 16).is_ok()
                        && let Some(next) = self
                            .subst_params_bounded_eval(body, &[(**fst).clone(), (**snd).clone()])
                    {
                        cur = UnfoldTerm::Owned(next);
                        continue;
                    }
                    break;
                }
                Term::Match {
                    scrutinee, arms, ..
                } => {
                    let s = self.unfold_type_head(scrutinee, depth);
                    if let Term::Ctor {
                        ctor_idx, fields, ..
                    } = s.as_ref()
                        && let Some(arm) = arms.iter().find(|a| a.ctor_idx == *ctor_idx)
                        && let Some(next) = self.subst_params_bounded_eval(&arm.body, fields)
                    {
                        cur = UnfoldTerm::Owned(next);
                        continue;
                    }
                    break;
                }
                Term::Borrow { target, obs, cont } => {
                    if let Some(obs_val) = self.subst_top_bounded_eval(obs, target, 0)
                        && self.charge_term_weight_div(target, 16).is_ok()
                        && let Some(next) =
                            self.subst_params_bounded_eval(cont, &[(**target).clone(), obs_val])
                    {
                        cur = UnfoldTerm::Owned(next);
                        continue;
                    }
                    break;
                }
                Term::TryAlt { primary, fallback } => {
                    let wp = self.unfold_type_head(primary, depth);
                    if let Term::Pair { fst, .. } = wp.as_ref() {
                        let wf = self.unfold_type_head(fst, depth);
                        match wf.as_ref() {
                            Term::BoolVal(true) => {
                                if self.charge_term_weight_div(wp.as_ref(), 16).is_ok() {
                                    cur = UnfoldTerm::Owned(wp.into_owned());
                                }
                                break;
                            }
                            Term::BoolVal(false)
                                if self.charge_term_weight_div(fallback, 16).is_ok() =>
                            {
                                cur = UnfoldTerm::Owned((**fallback).clone());
                                continue;
                            }
                            _ => {}
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        cur
    }

    /// True iff `ty` is `Prop` or a `Pi` family returning `Prop` (for binding polymorphic `P : Prop`
    /// or `P : A -> Prop` type variables in `is_erased_type_in_scope`, `R8-S3-02`, `R20-HA-04`).
    fn is_prop_family_binder(&self, ty: &Term, depth: usize) -> bool {
        let scope = ErasureScope::new();
        self.is_prop_family_binder_in_scope(ty, &scope, &[], depth)
    }

    fn is_prop_family_binder_in_scope(
        &self,
        ty: &Term,
        scope: &ErasureScope<'_>,
        env: &[EnvSlot],
        depth: usize,
    ) -> bool {
        let mut cur_root = UnfoldTerm::Borrowed(ty);
        let mut pushed = 0usize;
        let mut rem = depth;
        while rem > 0 {
            rem -= 1;
            match cur_root.as_ref() {
                Term::Sort(Sort::Prop) => return true,
                Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::DataTy { .. }
                | Term::Sort(_) => return false,
                Term::Pi { body_ty, .. } => {
                    pushed += 1;
                    cur_root = match cur_root {
                        UnfoldTerm::Borrowed(Term::Pi { body_ty, .. }) => {
                            UnfoldTerm::Borrowed(body_ty.as_ref())
                        }
                        _ => UnfoldTerm::Owned((**body_ty).clone()),
                    };
                    continue;
                }
                Term::Var(idx) if *idx >= pushed => {
                    let v = *idx - pushed;
                    return if v < scope.len() {
                        let pos = scope.len() - 1 - v;
                        scope.erased_type_vals[pos]
                            && !scope.prop_vars[pos]
                            && !scope.borrow_type_vals[pos]
                            && !scope.non_prop_sort_vals[pos]
                    } else {
                        db_pos(env.len(), v - scope.len()).ok().is_some_and(|pos| {
                            matches!(
                                &env[pos],
                                EnvSlot::Val {
                                    prop_family: false,
                                    erased_type_val: true,
                                    borrow_type_val: false,
                                    non_prop_sort_val: false,
                                    ..
                                }
                            )
                        })
                    };
                }
                _ => {}
            }
            let u = self.unfold_type_head(cur_root.as_ref(), 8);
            match u.as_ref() {
                Term::Sort(Sort::Prop) => return true,
                Term::Pi { body_ty, .. } => {
                    pushed += 1;
                    cur_root = UnfoldTerm::Owned((**body_ty).clone());
                }
                Term::Var(idx) if *idx >= pushed => {
                    let v = *idx - pushed;
                    return if v < scope.len() {
                        let pos = scope.len() - 1 - v;
                        scope.erased_type_vals[pos]
                            && !scope.prop_vars[pos]
                            && !scope.borrow_type_vals[pos]
                            && !scope.non_prop_sort_vals[pos]
                    } else {
                        db_pos(env.len(), v - scope.len()).ok().is_some_and(|pos| {
                            matches!(
                                &env[pos],
                                EnvSlot::Val {
                                    prop_family: false,
                                    erased_type_val: true,
                                    borrow_type_val: false,
                                    non_prop_sort_val: false,
                                    ..
                                }
                            )
                        })
                    };
                }
                _ => return false,
            }
        }
        false
    }

    #[inline]
    fn local_ty_shared<'a>(&self, ty: &Term) -> LocalTy<'a> {
        if self.charge_term_weight_div(ty, 16).is_ok() {
            LocalTy::Shared(Arc::new(ty.clone()))
        } else {
            LocalTy::None
        }
    }

    /// True iff `ty` strictly has sort `Prop` (`ty : Prop`, NEVER `Prop : Type 0` or `Type u : Type (u+1)`).
    /// Used when deciding whether wrapper types (`ArrayTy`, `LazyTy`, `BorrowTy`, `Sigma`) themselves
    /// have sort `Prop` and are therefore 0-erased (`R9-S3-01`, `R10-S3-03`, `R10-S3-06`, `R13-S3-01`, `R13-S3-06`).
    fn is_prop_type_in_scope<'a>(
        &'a self,
        ty: &Term,
        depth: usize,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> bool {
        self.is_erased_or_prop_type_in_scope(ty, depth, scope, env, true)
    }

    fn is_erased_or_prop_type_in_scope<'a>(
        &'a self,
        ty: &Term,
        depth: usize,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        strict_prop: bool,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        match ty {
            Term::Eq { .. } | Term::IsFlat(_) => return true,
            Term::Sort(_) => return !strict_prop,
            Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy => {
                return false;
            }
            Term::DataTy { name, .. } => return self.is_prop_data_name(name),
            Term::Sigma { fst_ty, .. }
                if matches!(
                    fst_ty.as_ref(),
                    Term::UnitTy
                        | Term::BoolTy
                        | Term::IntTy(_)
                        | Term::StrTy
                        | Term::BytesTy
                        | Term::Sort(_)
                        | Term::BorrowTy(_)
                ) =>
            {
                return false;
            }
            // Wrapper types (`Array`, `Lazy`) inherit `elem_ty`'s sort (`Prop` iff `elem_ty : Prop`,
            // `R9-S3-01`); `BorrowTy` ALWAYS has sort `Sort::Borrow(_)` in `glam-kernel`, NEVER
            // `Sort::Prop`, so `strict_prop == true` MUST return `false` (`R17-S3-02` B1)!
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                return self.is_erased_or_prop_type_in_scope(elem_ty, depth - 1, scope, env, true);
            }
            Term::BorrowTy(elem_ty) => {
                return !strict_prop
                    && self.is_erased_or_prop_type_in_scope(elem_ty, depth - 1, scope, env, true);
            }
            Term::Var(idx) => {
                return if strict_prop {
                    is_prop_var_in_scope(*idx, &scope.prop_vars, env)
                } else {
                    is_erased_var_in_scope(*idx, scope, env)
                };
            }
            Term::Global(name) => {
                let Some(contract) = self.lookup_slot_contract(name) else {
                    return false;
                };
                match self.unfold_type_head(contract, 8).as_ref() {
                    Term::Sort(Sort::Prop) => return true,
                    Term::Sort(_) if strict_prop => return false,
                    Term::UnitTy
                    | Term::BoolTy
                    | Term::IntTy(_)
                    | Term::StrTy
                    | Term::BytesTy
                    | Term::DataTy { .. }
                    | Term::ArrayTy { .. }
                    | Term::LazyTy(_)
                    | Term::BorrowTy(_)
                    | Term::Sigma { .. }
                    | Term::Pi { .. }
                    | Term::Eq { .. }
                    | Term::IsFlat(_) => return false,
                    _ => {}
                }
            }
            _ => {}
        }
        if self.charge_steps(1).is_err() {
            return false;
        }
        let unfolded = self.unfold_type_head(ty, 16);
        match unfolded.as_ref() {
            Term::Eq { .. } | Term::IsFlat(_) => true,
            Term::Sort(_) => !strict_prop,
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                self.is_erased_or_prop_type_in_scope(elem_ty, depth - 1, scope, env, true)
            }
            Term::BorrowTy(elem_ty) => {
                !strict_prop
                    && self.is_erased_or_prop_type_in_scope(elem_ty, depth - 1, scope, env, true)
            }
            Term::Var(idx) => {
                if strict_prop {
                    is_prop_var_in_scope(*idx, &scope.prop_vars, env)
                } else {
                    is_erased_var_in_scope(*idx, scope, env)
                }
            }
            Term::Pi {
                fn_mode,
                param_ty,
                body_ty,
                ..
            } => {
                // Runnable type-level function types (`A -> ... -> Type u / Comp u / Borrow u`)
                // are NOT erased runtime types (`R18-HA-02`, `R20-HA-05`)!
                if !strict_prop
                    && self.is_runnable_type_fn_ty_in_scope(unfolded.as_ref(), scope, env)
                {
                    return false;
                }
                // In `glam-kernel::pi_sort`, a `Pi` has sort `Prop` iff `s2.is_prop() &&
                // !s1.is_borrow() && !fn_mode.is_substructural()` (`R16-HA-02`, `R17-S3-02`).
                if strict_prop
                    && (fn_mode.is_substructural()
                        || self.is_borrow_sort_type(param_ty, scope, env, 8))
                {
                    return false;
                }
                let is_pf = self.is_prop_family_binder_in_scope(param_ty, scope, env, 8);
                let is_btv = matches!(
                    self.unfold_type_head(param_ty, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                );
                let hint = self.local_ty_shared(param_ty);
                scope.push_full(false, hint, is_pf, is_pf, is_btv, false, None);
                let res = self.is_erased_or_prop_type_in_scope(
                    body_ty,
                    depth - 1,
                    scope,
                    env,
                    strict_prop,
                );
                scope.pop();
                res
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                // `dep_sort(s1, s2, false) == Prop` iff BOTH `fst_ty : Prop` and `snd_ty : Prop` (`R9-S3-01`).
                if !self.is_erased_or_prop_type_in_scope(fst_ty, depth - 1, scope, env, true) {
                    return false;
                }
                let is_pf = self.is_prop_family_binder(fst_ty, 8);
                let hint = self.local_ty_shared(fst_ty);
                scope.push(false, hint, is_pf);
                let res = self.is_erased_or_prop_type_in_scope(snd_ty, depth - 1, scope, env, true);
                scope.pop();
                res
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => match self.eval_env_val(cond, env, scope, 6) {
                Some(Value::Bool(true)) => self.is_erased_or_prop_type_in_scope(
                    then_br,
                    depth - 1,
                    scope,
                    env,
                    strict_prop,
                ),
                Some(Value::Bool(false)) => self.is_erased_or_prop_type_in_scope(
                    else_br,
                    depth - 1,
                    scope,
                    env,
                    strict_prop,
                ),
                _ => {
                    self.is_erased_or_prop_type_in_scope(
                        then_br,
                        depth - 1,
                        scope,
                        env,
                        strict_prop,
                    ) && self.is_erased_or_prop_type_in_scope(
                        else_br,
                        depth - 1,
                        scope,
                        env,
                        strict_prop,
                    )
                }
            },
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                if *motive_arity == 0
                    && matches!(
                        self.unfold_type_head(ret_ty, 8).as_ref(),
                        Term::Sort(Sort::Prop)
                    )
                {
                    return true;
                }
                if arms.is_empty() {
                    return false;
                }
                let check_arm = |a: &glam_kernel::MatchArm,
                                 known_fields: Option<&[Value]>,
                                 scope: &mut ErasureScope<'a>|
                 -> bool {
                    if a.field_count > 1024
                        || self.charge_steps((a.field_count / 16).max(1)).is_err()
                    {
                        return false;
                    }
                    let saved = scope.len();
                    if let Some(fs) = known_fields
                        && fs.len() == a.field_count
                    {
                        for fv in fs {
                            scope.push_with_val(false, LocalTy::None, false, Some(fv.clone()));
                        }
                    } else {
                        scope.push_falses(a.field_count);
                    }
                    let ok = self.is_erased_or_prop_type_in_scope(
                        &a.body,
                        depth - 1,
                        scope,
                        env,
                        strict_prop,
                    );
                    scope.truncate(saved);
                    ok
                };
                if let Some(Value::Data {
                    ctor_idx,
                    ref fields,
                    ..
                }) = self.eval_env_val(scrutinee, env, scope, 6)
                    && let Some(arm) = arms.iter().find(|a| a.ctor_idx == ctor_idx)
                {
                    return check_arm(arm, Some(fields), scope);
                }
                arms.iter().all(|a| check_arm(a, None, scope))
            }
            Term::Let { ty, val, body, .. } => {
                let is_pf = self.is_prop_family_binder_in_scope(ty, scope, env, 8)
                    || self.is_prop_family_term_in_scope(val, env, scope, 4);
                let is_nps = self.is_non_prop_sort_val_type(val, scope, env, 6);
                let is_etv = is_pf
                    || is_nps
                    || self.is_erased_or_prop_type_in_scope(val, depth - 1, scope, env, false);
                let is_btv = matches!(
                    self.unfold_type_head(ty, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                ) || self.is_borrow_sort_type(val, scope, env, 6);
                let known_v = self.eval_env_val(val, env, scope, 6);
                let hint = self.local_ty_shared(ty);
                scope.push_full(false, hint, is_pf, is_etv, is_btv, is_nps, known_v);
                let ok =
                    self.is_erased_or_prop_type_in_scope(body, depth - 1, scope, env, strict_prop);
                scope.pop();
                ok
            }
            Term::LetPair { pair, body } => {
                let ((ft, fpf), (st, spf)) = self.let_pair_binder_hints(pair, scope, env);
                let (fv, sv) = match self.eval_env_val(pair, env, scope, 6) {
                    Some(Value::Pair(ref ab)) => (Some(ab.0.clone()), Some(ab.1.clone())),
                    _ => (None, None),
                };
                let saved = scope.len();
                scope.push_with_val(false, ft, fpf, fv);
                scope.push_with_val(false, st, spf, sv);
                let ok =
                    self.is_erased_or_prop_type_in_scope(body, depth - 1, scope, env, strict_prop);
                scope.truncate(saved);
                ok
            }
            Term::Borrow { cont, .. } => {
                let saved = scope.len();
                scope.push_falses(2);
                let ok =
                    self.is_erased_or_prop_type_in_scope(cont, depth - 1, scope, env, strict_prop);
                scope.truncate(saved);
                ok
            }
            Term::Force(inner) => {
                // Inspect runtime `Value::Lazy` handle stored in `env`/`scope` so `Lazy (Type 0)`
                // values distinguish `:Prop` vs `:U64` (`R17-S3-05`)!
                if let Some(Value::Lazy(ref lh)) = self.eval_env_val(inner, env, scope, 6) {
                    if lh.env_data.len() >= 16 && self.charge_steps(lh.env_data.len() / 16).is_err()
                    {
                        return false;
                    }
                    let lh_slots = self.reconstruct_lazy_slots(
                        &lh.env_data,
                        &lh.env_type_flags,
                        &lh.env_ty_hints,
                    );
                    let mut lh_scope = ErasureScope::new();
                    return self.is_erased_or_prop_type_in_scope(
                        &lh.expr,
                        depth - 1,
                        &mut lh_scope,
                        &lh_slots,
                        strict_prop,
                    );
                }
                self.stuck_elim_is_prop(unfolded.as_ref(), env, scope, depth - 1)
            }
            Term::Global(name) => self.lookup_slot_contract(name).is_some_and(|c| {
                matches!(self.unfold_type_head(c, 8).as_ref(), Term::Sort(Sort::Prop))
            }),
            Term::App { .. } => self.app_head_returns_prop(unfolded.as_ref(), scope, env),
            _ => false,
        }
    }

    /// True iff a stuck `Proj`/`Force` has sort `Term::Prop` (so its inhabitants are erased).
    /// NEVER returns `true` for `Term::Type(_)` (`R12-S3-01`) and preserves outer local `LocalTy`s (`R13-S3-01`)!
    fn stuck_elim_is_prop<'a>(
        &'a self,
        term: &Term,
        env: &[EnvSlot],
        scope: &mut ErasureScope<'a>,
        depth: usize,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        let Some(ty) = self.infer_erasure_type_hint(term, env, scope, 6) else {
            return false;
        };
        matches!(
            self.unfold_type_head(ty.as_ref(), 8).as_ref(),
            Term::Sort(Sort::Prop)
        )
    }

    fn let_pair_binder_hints<'a>(
        &'a self,
        pair: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> ((LocalTy<'a>, bool), (LocalTy<'a>, bool)) {
        let Some(pty) = self.infer_erasure_type_hint(pair, env, scope, 6) else {
            return ((LocalTy::None, false), (LocalTy::None, false));
        };
        let u = self.unfold_type_head(pty.as_ref(), 8);
        if let Term::Sigma { fst_ty, snd_ty, .. } = u.as_ref() {
            (
                (
                    self.local_ty_shared(fst_ty),
                    self.is_prop_family_binder(fst_ty, 8),
                ),
                (
                    self.local_ty_shared(snd_ty),
                    self.is_prop_family_binder(snd_ty, 8),
                ),
            )
        } else {
            ((LocalTy::None, false), (LocalTy::None, false))
        }
    }

    fn is_prop_sort_result(&self, ty: &Term, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        let u = self.unfold_type_head(ty, 8);
        match u.as_ref() {
            Term::Sort(Sort::Prop) => true,
            Term::If {
                then_br, else_br, ..
            } => {
                self.is_prop_sort_result(then_br, depth - 1)
                    && self.is_prop_sort_result(else_br, depth - 1)
            }
            Term::Match { ret_ty, arms, .. } => {
                matches!(
                    self.unfold_type_head(ret_ty, 8).as_ref(),
                    Term::Sort(Sort::Prop)
                ) || (!arms.is_empty()
                    && arms
                        .iter()
                        .all(|a| self.is_prop_sort_result(&a.body, depth - 1)))
            }
            _ => false,
        }
    }

    fn app_head_returns_prop<'a>(
        &'a self,
        app_term: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> bool {
        let mut args: Vec<&Term> = Vec::new();
        let mut h = app_term;
        let mut hops = 0usize;
        while let Term::App { fun: f, arg } = h {
            hops += 1;
            if hops.is_multiple_of(16) && self.charge_steps(1).is_err() {
                return false;
            }
            args.push(arg);
            h = f;
        }
        args.reverse();
        if let Term::Var(idx) = h {
            return is_prop_var_in_scope(*idx, &scope.prop_vars, env);
        }
        if let Term::Global(GlobalKey::Builtin(b)) = h {
            return builtin_spec(*b).is_some()
                && self
                    .infer_erasure_type_hint(app_term, env, scope, 6)
                    .is_some_and(|ty| self.is_prop_sort_result(ty.as_ref(), 8));
        }
        let head_ty: UnfoldTerm<'_> = if let Term::Global(name) = h
            && let Some(contract) = self.lookup_slot_contract(name)
        {
            UnfoldTerm::Borrowed(contract)
        } else {
            let Some(ty) = self.infer_erasure_type_hint(h, env, scope, 6) else {
                return false;
            };
            ty
        };
        let mut cur_root: UnfoldTerm<'_> = head_ty;
        let mut arg_idx = 0usize;
        let mut pending_start = 0usize;
        let mut steps = 0usize;
        loop {
            let mut cur_ref: &Term = cur_root.as_ref();
            let next_root: Option<UnfoldTerm<'_>> = loop {
                if arg_idx == args.len() {
                    if pending_start < arg_idx {
                        let mut owned = Vec::with_capacity(arg_idx - pending_start);
                        for a in &args[pending_start..arg_idx] {
                            if self.charge_term_weight_div(a, 16).is_err() {
                                return false;
                            }
                            owned.push((*a).clone());
                        }
                        let Some(inst) = self.subst_params_bounded_eval(cur_ref, &owned) else {
                            return false;
                        };
                        return self.is_prop_sort_result(&inst, 8);
                    }
                    return self.is_prop_sort_result(cur_ref, 8);
                }
                match cur_ref {
                    Term::Pi { body_ty, .. } => {
                        steps += 1;
                        if steps > 64 || self.charge_steps(1).is_err() {
                            return false;
                        }
                        arg_idx += 1;
                        cur_ref = body_ty;
                    }
                    other => {
                        steps += 1;
                        if steps > 64 || self.charge_steps(1).is_err() {
                            return false;
                        }
                        if pending_start < arg_idx {
                            let mut owned = Vec::with_capacity(arg_idx - pending_start);
                            for a in &args[pending_start..arg_idx] {
                                if self.charge_term_weight_div(a, 16).is_err() {
                                    return false;
                                }
                                owned.push((*a).clone());
                            }
                            let Some(inst) = self.subst_params_bounded_eval(other, &owned) else {
                                return false;
                            };
                            pending_start = arg_idx;
                            let u = self.unfold_type_head(&inst, 16);
                            break Some(UnfoldTerm::Owned(u.into_owned()));
                        }
                        if !is_unfold_redex(other) {
                            return false;
                        }
                        let u = self.unfold_type_head(other, 16);
                        match u {
                            UnfoldTerm::Shared(a) => break Some(UnfoldTerm::Shared(a)),
                            UnfoldTerm::Owned(t) => break Some(UnfoldTerm::Owned(t)),
                            UnfoldTerm::Borrowed(_) => return false,
                        }
                    }
                }
            };
            match next_root {
                Some(nr) => cur_root = nr,
                None => return false,
            }
        }
    }

    /// True iff `ty` is a `0`-erased proposition or type sort (unfolding parameterized type aliases,
    /// `Prop`-sorted `ArrayTy`/`LazyTy`/`BorrowTy`/`Sigma`, polymorphic `Prop` binders, and checking
    /// `Prop`-valued abstract/term contracts BEFORE unfolding opaque `Prop` bodies,
    /// `R2-S3-09`, `R3-S3-06`, `R5-S3-03`, `R7-S3-02`, `R7-S3-05`, `R8-S3-02`, `R9-S3-01`).
    fn is_erased_type(&self, ty: &Term, depth: usize) -> bool {
        self.is_erased_type_in_env(ty, depth, &[])
    }

    fn is_erased_type_in_env(&self, ty: &Term, depth: usize, env: &[EnvSlot]) -> bool {
        let mut scope = ErasureScope::new();
        self.is_erased_type_in_scope(ty, depth, &mut scope, env)
    }

    fn is_erased_type_in_scope<'a>(
        &'a self,
        ty: &Term,
        depth: usize,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> bool {
        self.is_erased_or_prop_type_in_scope(ty, depth, scope, env, false)
    }

    fn is_prop_data_name(&self, name: &str) -> bool {
        matches!(
            self.object.slots.get(&SlotPath::from_dotted(name)),
            Some(ResolvedSlot::DataDecl { is_prop: true, .. })
        )
    }

    fn subst_params_under_binders_eval(
        &self,
        ty: &Term,
        type_args: &[Term],
        extra_binders: usize,
    ) -> Option<Term> {
        if type_args.is_empty() {
            self.charge_term_weight_div(ty, 16).ok()?;
            return Some(ty.clone());
        }
        if extra_binders == 0 {
            return self.subst_params_bounded_eval(ty, type_args);
        }
        let k_s = isize::try_from(extra_binders).ok()?;
        let mut vals = Vec::with_capacity(type_args.len() + extra_binders);
        for a in type_args {
            vals.push(self.shift_bounded_eval(a, k_s)?);
        }
        for j in (0..extra_binders).rev() {
            vals.push(Term::Var(j));
        }
        self.subst_params_bounded_eval(ty, &vals)
    }

    fn build_rec_pi(
        index_params: &[(Usage, Term)],
        mult: Usage,
        arg_ty: &Term,
        ret_ty: &Term,
    ) -> Term {
        let mut acc = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
        for (im, ity) in index_params.iter().rev() {
            acc = Term::pi(*im, ity.clone(), acc);
        }
        acc
    }

    /// Check whether `Term::Rec { index_params, arg_ty, ret_ty, .. }` returns an erased type,
    /// pushing the required De Bruijn binder slots for `index_params` + `arg : arg_ty` (`R11-S3-01`, `R13-S3-01`)!
    fn is_rec_ret_erased<'a>(
        &'a self,
        index_params: &[(Usage, Term)],
        arg_ty: &Term,
        ret_ty: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        depth: usize,
    ) -> bool {
        let saved = scope.len();
        for (_, ity) in index_params {
            let pf = self.is_prop_family_binder(ity, 8);
            let hint = self.local_ty_shared(ity);
            scope.push(false, hint, pf);
        }
        let arg_pf = self.is_prop_family_binder(arg_ty, 8);
        let hint = self.local_ty_shared(arg_ty);
        scope.push(false, hint, arg_pf);
        let res = self.is_erased_type_in_scope(ret_ty, depth, scope, env);
        scope.truncate(saved);
        res
    }

    /// True iff `term` evaluates to a `Prop` or `A -> ... -> Prop` family (`R11-S3-03`).
    fn is_prop_family_term_in_scope<'a>(
        &'a self,
        term: &Term,
        env: &[EnvSlot],
        scope: &mut ErasureScope<'a>,
        depth: usize,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        if self.is_prop_type_in_scope(term, 8, scope, env) {
            return true;
        }
        match term {
            Term::Lam { param_ty, body, .. } => {
                let is_pf = self.is_prop_family_binder(param_ty, 8);
                let hint = self.local_ty_shared(param_ty);
                scope.push(true, hint, is_pf);
                let res = self.is_prop_family_term_in_scope(body, env, scope, depth - 1);
                scope.pop();
                res
            }
            Term::Global(name) => self
                .lookup_slot_contract(name)
                .is_some_and(|c| self.is_prop_family_binder(c, 8)),
            _ => self
                .infer_erasure_type_hint(term, env, scope, 4)
                .is_some_and(|ty| self.is_prop_family_binder_in_scope(ty.as_ref(), scope, env, 8)),
        }
    }

    fn is_prop_family_term(&self, term: &Term, env: &[EnvSlot]) -> bool {
        let mut scope = ErasureScope::new();
        self.is_prop_family_term_in_scope(term, env, &mut scope, 6)
    }

    /// Construct an erased `EnvSlot` preserving `prop_family`, `erased_type_val`,
    /// `borrow_type_val`, and `non_prop_sort_val` flags (`R13-S3-04`, `R17-S3-02`, `R20-HA-04`).
    fn erased_slot_for_term(&self, term: &Term, env: &[EnvSlot]) -> EnvSlot {
        let mut scope = ErasureScope::new();
        let is_pf = self.is_prop_family_term(term, env);
        let is_nps = self.is_non_prop_sort_val_type(term, &mut scope, env, 8);
        let is_etv = is_pf || is_nps || self.is_erased_type_in_env(term, 8, env);
        let is_btv = self.is_borrow_sort_type(term, &mut scope, env, 8);
        EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps)
    }

    /// True iff `ty` has a `Sort::Borrow(_)` sort in `glam-kernel` (`R16-HA-02`, `R17-S3-02`).
    fn is_borrow_sort_type<'a>(
        &'a self,
        ty: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        depth: usize,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        // Zero-cost fast path avoiding `unfold_type_head` step charges on ground non-borrow types.
        match ty {
            Term::BorrowTy(_) | Term::Sort(Sort::Borrow(_)) => return true,
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::UnitVal
            | Term::BoolVal(_)
            | Term::IntVal(_, _)
            | Term::StrVal(_)
            | Term::BytesVal(_)
            | Term::DataTy { .. }
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::Pi { .. }
            | Term::Sigma { .. }
            | Term::Eq { .. }
            | Term::IsFlat(_)
            | Term::Refl { .. }
            | Term::FlatProof(_)
            | Term::Ctor { .. }
            | Term::Pair { .. }
            | Term::Lam { .. }
            | Term::Rec { .. }
            | Term::PrimOp { .. }
            | Term::Sort(Sort::Prop | Sort::Val(_, _) | Sort::Comp(_, _)) => return false,
            _ => {}
        }
        let u = self.unfold_type_head(ty, 8);
        match u.as_ref() {
            Term::BorrowTy(_) | Term::Sort(Sort::Borrow(_)) => true,
            Term::Global(name) => self.lookup_slot_contract(name).is_some_and(|ct| {
                matches!(
                    self.unfold_type_head(ct, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                )
            }),
            Term::Var(idx) => {
                if *idx < scope.locals.len() {
                    let pos = scope.locals.len() - 1 - *idx;
                    if scope.borrow_type_vals[pos] {
                        return true;
                    }
                    match &scope.locals[pos].1 {
                        LocalTy::Borrowed(t) => matches!(
                            self.unfold_type_head(t, 8).as_ref(),
                            Term::Sort(Sort::Borrow(_))
                        ),
                        LocalTy::Shared(t) => matches!(
                            self.unfold_type_head(t.as_ref(), 8).as_ref(),
                            Term::Sort(Sort::Borrow(_))
                        ),
                        LocalTy::None => false,
                    }
                } else {
                    let eidx = *idx - scope.locals.len();
                    db_pos(env.len(), eidx).ok().is_some_and(|pos| {
                        matches!(
                            &env[pos],
                            EnvSlot::Val {
                                borrow_type_val: true,
                                ..
                            }
                        ) || matches!(
                            &env[pos],
                            EnvSlot::Val {
                                ty_hint: Some(th),
                                ..
                            } if matches!(
                                self.unfold_type_head(th.as_ref(), 8).as_ref(),
                                Term::Sort(Sort::Borrow(_))
                            )
                        )
                    })
                }
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => match self.eval_env_val(cond, env, scope, 6) {
                Some(Value::Bool(true)) => self.is_borrow_sort_type(then_br, scope, env, depth - 1),
                Some(Value::Bool(false)) => {
                    self.is_borrow_sort_type(else_br, scope, env, depth - 1)
                }
                _ => {
                    self.is_borrow_sort_type(then_br, scope, env, depth - 1)
                        || self.is_borrow_sort_type(else_br, scope, env, depth - 1)
                }
            },
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                if *motive_arity == 0
                    && matches!(
                        self.unfold_type_head(ret_ty, 8).as_ref(),
                        Term::Sort(Sort::Borrow(_))
                    )
                {
                    return true;
                }
                if let Some(Value::Data {
                    ctor_idx,
                    ref fields,
                    ..
                }) = self.eval_env_val(scrutinee, env, scope, 6)
                    && let Some(arm) = arms.iter().find(|a| a.ctor_idx == ctor_idx)
                {
                    if arm.field_count > 1024 {
                        return false;
                    }
                    let saved = scope.len();
                    if fields.len() == arm.field_count {
                        for fv in fields.iter() {
                            scope.push_with_val(false, LocalTy::None, false, Some(fv.clone()));
                        }
                    } else {
                        scope.push_falses(arm.field_count);
                    }
                    let ok = self.is_borrow_sort_type(&arm.body, scope, env, depth - 1);
                    scope.truncate(saved);
                    return ok;
                }
                arms.iter().any(|a| {
                    if a.field_count > 1024 {
                        return false;
                    }
                    let saved = scope.len();
                    scope.push_falses(a.field_count);
                    let ok = self.is_borrow_sort_type(&a.body, scope, env, depth - 1);
                    scope.truncate(saved);
                    ok
                })
            }
            Term::Let { ty, val, body, .. } => {
                let is_pf = self.is_prop_family_binder(ty, 8);
                let is_btv = matches!(
                    self.unfold_type_head(ty, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                ) || self.is_borrow_sort_type(val, scope, env, depth - 1);
                let known_v = self.eval_env_val(val, env, scope, 6);
                let hint = self.local_ty_shared(ty);
                scope.push_full(false, hint, is_pf, is_pf, is_btv, false, known_v);
                let ok = self.is_borrow_sort_type(body, scope, env, depth - 1);
                scope.pop();
                ok
            }
            Term::LetPair { pair, body } => {
                let ((ft, fpf), (st, spf)) = self.let_pair_binder_hints(pair, scope, env);
                let (fv, sv) = match self.eval_env_val(pair, env, scope, 6) {
                    Some(Value::Pair(ref ab)) => (Some(ab.0.clone()), Some(ab.1.clone())),
                    _ => (None, None),
                };
                let saved = scope.len();
                scope.push_with_val(false, ft, fpf, fv);
                scope.push_with_val(false, st, spf, sv);
                let ok = self.is_borrow_sort_type(body, scope, env, depth - 1);
                scope.truncate(saved);
                ok
            }
            Term::Borrow { cont, .. } => {
                let saved = scope.len();
                scope.push_falses(2);
                let ok = self.is_borrow_sort_type(cont, scope, env, depth - 1);
                scope.truncate(saved);
                ok
            }
            Term::Force(inner) => {
                if let Some(Value::Lazy(ref lh)) = self.eval_env_val(inner, env, scope, 6) {
                    if lh.env_data.len() >= 16 && self.charge_steps(lh.env_data.len() / 16).is_err()
                    {
                        return false;
                    }
                    let lh_slots = self.reconstruct_lazy_slots(
                        &lh.env_data,
                        &lh.env_type_flags,
                        &lh.env_ty_hints,
                    );
                    let mut lh_scope = ErasureScope::new();
                    return self.is_borrow_sort_type(&lh.expr, &mut lh_scope, &lh_slots, depth - 1);
                }
                self.infer_erasure_type_hint(u.as_ref(), env, scope, 4)
                    .is_some_and(|t| {
                        matches!(
                            self.unfold_type_head(t.as_ref(), 8).as_ref(),
                            Term::Sort(Sort::Borrow(_))
                        )
                    })
            }
            Term::App { .. } => self
                .infer_erasure_type_hint(u.as_ref(), env, scope, 4)
                .is_some_and(|t| {
                    matches!(
                        self.unfold_type_head(t.as_ref(), 8).as_ref(),
                        Term::Sort(Sort::Borrow(_))
                    )
                }),
            _ => false,
        }
    }

    fn is_borrow_sort_type_in_env(&self, ty: &Term, env: &[EnvSlot]) -> bool {
        let mut scope = ErasureScope::new();
        self.is_borrow_sort_type(ty, &mut scope, env, 8)
    }

    /// True iff `ty` evaluates to a non-`Prop` `Sort` value (`Sort::Val` / `Sort::Comp` /
    /// `Sort::Borrow`, NEVER `Sort::Prop` and NEVER `BorrowTy`, `R20-HA-04`).
    fn is_non_prop_sort_val_type<'a>(
        &'a self,
        ty: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        depth: usize,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        match ty {
            Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => return true,
            Term::Sort(Sort::Prop)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::UnitVal
            | Term::BoolVal(_)
            | Term::IntVal(_, _)
            | Term::StrVal(_)
            | Term::BytesVal(_)
            | Term::DataTy { .. }
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::Pi { .. }
            | Term::Sigma { .. }
            | Term::Eq { .. }
            | Term::IsFlat(_)
            | Term::Refl { .. }
            | Term::FlatProof(_)
            | Term::Ctor { .. }
            | Term::Pair { .. }
            | Term::Lam { .. }
            | Term::Rec { .. }
            | Term::PrimOp { .. } => return false,
            _ => {}
        }
        let u = self.unfold_type_head(ty, 8);
        match u.as_ref() {
            Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => true,
            Term::Var(idx) => self.is_non_prop_sort_var(*idx, scope, env),
            Term::If {
                cond,
                then_br,
                else_br,
            } => match self.eval_env_val(cond, env, scope, 6) {
                Some(Value::Bool(true)) => {
                    self.is_non_prop_sort_val_type(then_br, scope, env, depth - 1)
                }
                Some(Value::Bool(false)) => {
                    self.is_non_prop_sort_val_type(else_br, scope, env, depth - 1)
                }
                _ => {
                    self.is_non_prop_sort_val_type(then_br, scope, env, depth - 1)
                        && self.is_non_prop_sort_val_type(else_br, scope, env, depth - 1)
                }
            },
            Term::Let { ty, val, body, .. } => {
                let is_pf = self.is_prop_family_binder_in_scope(ty, scope, env, 8);
                let is_nps = self.is_non_prop_sort_val_type(val, scope, env, depth - 1);
                let known_v = self.eval_env_val(val, env, scope, 6);
                let hint = self.local_ty_shared(ty);
                scope.push_full(false, hint, is_pf, is_pf || is_nps, false, is_nps, known_v);
                let ok = self.is_non_prop_sort_val_type(body, scope, env, depth - 1);
                scope.pop();
                ok
            }
            Term::Force(inner) => {
                if let Some(Value::Lazy(ref lh)) = self.eval_env_val(inner, env, scope, 6) {
                    if lh.env_data.len() >= 16 && self.charge_steps(lh.env_data.len() / 16).is_err()
                    {
                        return false;
                    }
                    let lh_slots = self.reconstruct_lazy_slots(
                        &lh.env_data,
                        &lh.env_type_flags,
                        &lh.env_ty_hints,
                    );
                    let mut lh_scope = ErasureScope::new();
                    return self.is_non_prop_sort_val_type(
                        &lh.expr,
                        &mut lh_scope,
                        &lh_slots,
                        depth - 1,
                    );
                }
                false
            }
            _ => false,
        }
    }

    fn is_non_prop_sort_val_in_env(&self, ty: &Term, env: &[EnvSlot]) -> bool {
        let mut scope = ErasureScope::new();
        self.is_non_prop_sort_val_type(ty, &mut scope, env, 8)
    }

    /// True iff `Var(idx)` in `(scope, env)` is bound to a non-`Prop` `Sort` type value
    /// (`non_prop_sort_val == true`, NEVER `Sort::Prop` and NEVER `BorrowTy`, `R19-S3-02`, `R20-HA-04`).
    fn is_non_prop_sort_var(&self, idx: usize, scope: &ErasureScope<'_>, env: &[EnvSlot]) -> bool {
        if idx < scope.len() {
            let pos = scope.len() - 1 - idx;
            scope.non_prop_sort_vals[pos]
        } else {
            db_pos(env.len(), idx - scope.len())
                .ok()
                .is_some_and(|pos| {
                    matches!(
                        &env[pos],
                        EnvSlot::Val {
                            non_prop_sort_val: true,
                            ..
                        }
                    )
                })
        }
    }

    /// True iff `ty` unfolds to a `Pi` returning a `Sort::Val`/`Sort::Comp`/`Sort::Borrow`
    /// type constructor (or a polymorphic non-`Prop` `Sort` variable in `(scope, env)`,
    /// NOT `Sort::Prop` / `Eq` / `IsFlat`, `R18-HA-02`, `R18-HB-03`, `R19-S3-02`).
    #[inline(never)]
    fn is_runnable_type_fn_ty_in_scope(
        &self,
        ty: &Term,
        scope: &ErasureScope<'_>,
        env: &[EnvSlot],
    ) -> bool {
        // Zero-cost fast path avoiding `unfold_type_head` step charges on ground non-`Pi` types.
        match ty {
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::DataTy { .. }
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::Sigma { .. }
            | Term::Eq { .. }
            | Term::IsFlat(_)
            | Term::Sort(_) => return false,
            _ => {}
        }
        let mut root = if matches!(ty, Term::Pi { .. }) {
            UnfoldTerm::Borrowed(ty)
        } else {
            let u = self.unfold_type_head(ty, 8);
            if !matches!(u.as_ref(), Term::Pi { .. }) {
                return false;
            }
            u
        };
        let mut pushed = 0usize;
        for _ in 0..32 {
            let mut cur: &Term = root.as_ref();
            while let Term::Pi { body_ty, .. } = cur {
                pushed += 1;
                cur = body_ty.as_ref();
            }
            match cur {
                Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => return true,
                Term::Sort(Sort::Prop)
                | Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::DataTy { .. }
                | Term::ArrayTy { .. }
                | Term::LazyTy(_)
                | Term::BorrowTy(_)
                | Term::Sigma { .. }
                | Term::Eq { .. }
                | Term::IsFlat(_) => return false,
                Term::Var(idx) if *idx >= pushed => {
                    return self.is_non_prop_sort_var(*idx - pushed, scope, env);
                }
                _ => {}
            }
            let next = self.unfold_type_head(cur, 8);
            if matches!(next.as_ref(), Term::Pi { .. }) {
                root = UnfoldTerm::Owned(next.into_owned());
                continue;
            }
            return match next.as_ref() {
                Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => true,
                Term::Var(idx) if *idx >= pushed => {
                    self.is_non_prop_sort_var(*idx - pushed, scope, env)
                }
                _ => false,
            };
        }
        false
    }

    #[inline(never)]
    fn is_runnable_type_fn_ty_in_env(&self, ty: &Term, env: &[EnvSlot]) -> bool {
        let scope = ErasureScope::new();
        self.is_runnable_type_fn_ty_in_scope(ty, &scope, env)
    }

    fn is_runnable_type_fn_ty(&self, ty: &Term) -> bool {
        let scope = ErasureScope::new();
        self.is_runnable_type_fn_ty_in_scope(ty, &scope, &[])
    }

    /// Runtime-aware erasure predicate for binding/return type annotations (`Let`, `Lam`, `Pair`,
    /// `Ctor`, `Match`, `Borrow`, `eval_slot_depth`, `R19-S3-07`, `R20-HB-03`): checks static
    /// `is_erased_type_in_env` first (`O(1)` for ground/non-dynamic types), and only when `ty`
    /// stays stuck on a dynamic type term evaluates `eval_dynamic_type_flags` (hitting `self.memo`
    /// in `O(1)` for concrete `Sort` globals).
    #[inline(never)]
    fn type_is_erased_runtime(
        self: &Arc<Self>,
        ty: &Term,
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<bool, EvalError> {
        Ok(self
            .type_erased_and_sort_runtime(ty, env, depth, task_live)?
            .0)
    }

    #[inline(never)]
    fn type_erased_and_sort_runtime(
        self: &Arc<Self>,
        ty: &Term,
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(bool, bool), EvalError> {
        if self.is_erased_type_in_env(ty, 16, env) {
            self.check_step_budget()?;
            let nps = self.is_non_prop_sort_val_in_env(ty, env);
            return Ok((true, nps));
        }
        self.check_step_budget()?;
        if !is_dynamic_type_term(ty) {
            return Ok((false, false));
        }
        let u = self.unfold_type_head(ty, 8);
        self.check_step_budget()?;
        if !is_dynamic_type_term(u.as_ref()) {
            return Ok((false, false));
        }
        if matches!(u.as_ref(), Term::Global(k) if !self.is_concrete_sort_global(k)) {
            return Ok((false, false));
        }
        let (_pf, etv, _btv, nps) =
            self.eval_dynamic_type_flags(None, ty, env, depth, task_live)?;
        Ok((etv, nps))
    }

    /// True iff `term` is a runnable dynamic type-level function (`A -> ... -> Type u / Comp u / Borrow u`,
    /// NOT a `Prop`-proof or `Prop`-family, `R18-HA-02`, `R18-HB-03`, `R19-S3-02`, `R19-S3-03`).
    #[inline(never)]
    fn is_runnable_type_fn_term(&self, term: &Term, env: &[EnvSlot]) -> bool {
        self.is_runnable_type_fn_term_depth(term, env, 16)
    }

    #[inline(never)]
    fn is_runnable_type_fn_term_depth(&self, term: &Term, env: &[EnvSlot], depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        let mut scope = ErasureScope::new();
        if let Some(ty) = self.infer_erasure_type_hint(term, env, &mut scope, 6)
            && self.is_runnable_type_fn_ty_in_scope(ty.as_ref(), &scope, env)
        {
            return true;
        }
        match term {
            Term::Global(key) => self
                .lookup_slot_contract(key)
                .is_some_and(|c| self.is_runnable_type_fn_ty(c)),
            Term::Lam { .. } => {
                let mut cur = term;
                let mut lam_scope = ErasureScope::new();
                let mut lam_depth = 0usize;
                while let Term::Lam {
                    mult,
                    param_ty,
                    body,
                } = cur
                {
                    lam_depth += 1;
                    if lam_depth > 32 {
                        return false;
                    }
                    let is_e = *mult == Usage::Zero
                        || self.is_erased_type_in_scope(param_ty, 8, &mut lam_scope, env);
                    let is_pf = self.is_prop_family_binder(param_ty, 8);
                    lam_scope.push(is_e, LocalTy::Borrowed(param_ty), is_pf);
                    cur = body.as_ref();
                }
                if self.is_prop_family_term_in_scope(cur, env, &mut lam_scope, 6) {
                    return false;
                }
                match cur {
                    Term::Sort(_) => true,
                    Term::Var(_) => self
                        .infer_erasure_type_hint(cur, env, &mut lam_scope, 4)
                        .is_some_and(|t| {
                            let u = self.unfold_type_head(t.as_ref(), 8);
                            match u.as_ref() {
                                Term::Sort(
                                    Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_),
                                ) => true,
                                Term::Var(idx) => self.is_non_prop_sort_var(*idx, &lam_scope, env),
                                _ => self.is_runnable_type_fn_ty_in_scope(
                                    u.as_ref(),
                                    &lam_scope,
                                    env,
                                ),
                            }
                        }),
                    // Positive check ONLY (`R19-S3-03`): never default `None` to `true` (which
                    // misclassified pure `Prop`-sorted proof lambdas as runnable `SecondClass`)!
                    other if is_dynamic_type_term(other) => self
                        .infer_erasure_type_hint(other, env, &mut lam_scope, 4)
                        .is_some_and(|t| {
                            let u = self.unfold_type_head(t.as_ref(), 8);
                            match u.as_ref() {
                                Term::Sort(
                                    Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_),
                                ) => true,
                                Term::Var(idx) => self.is_non_prop_sort_var(*idx, &lam_scope, env),
                                _ => self.is_runnable_type_fn_ty_in_scope(
                                    u.as_ref(),
                                    &lam_scope,
                                    env,
                                ),
                            }
                        }),
                    _ => false,
                }
            }
            Term::Rec {
                index_params,
                ret_ty,
                ..
            } => {
                let u = self.unfold_type_head(ret_ty, 8);
                match u.as_ref() {
                    Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => true,
                    Term::Var(idx) if index_params.is_empty() => {
                        self.is_non_prop_sort_var(*idx, &scope, env)
                    }
                    _ if index_params.is_empty() => self.is_runnable_type_fn_ty_in_env(ret_ty, env),
                    _ => false,
                }
            }
            Term::If {
                then_br, else_br, ..
            } => {
                self.is_runnable_type_fn_term_depth(then_br, env, depth - 1)
                    || self.is_runnable_type_fn_term_depth(else_br, env, depth - 1)
            }
            Term::Match {
                motive_arity,
                ret_ty,
                ..
            } => *motive_arity == 0 && self.is_runnable_type_fn_ty_in_env(ret_ty, env),
            _ => false,
        }
    }

    #[inline(never)]
    fn eval_global_layer(
        self: &Arc<Self>,
        term: &Term,
        key: &GlobalKey,
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let GlobalKey::Layer { idx, slot } = key else {
            return Err(EvalError::UnknownSlot(format!("{key:?}")));
        };
        let mut is_sort_global = self.is_concrete_sort_global(key);
        if !is_sort_global {
            let erased = self.is_erased_proof_term(term, env, 8);
            self.check_step_budget()?;
            if erased {
                let s = self.erased_slot_for_term(term, env);
                self.check_step_budget()?;
                return s.into_value();
            }
            if let Some(c) = self.lookup_slot_contract(key)
                && is_dynamic_type_term(c)
            {
                let (c_etv, c_nps) =
                    self.type_erased_and_sort_runtime(c, &[], depth + 1, task_live)?;
                if c_etv {
                    if c_nps {
                        is_sort_global = true;
                    } else {
                        return Ok(Value::Erased);
                    }
                }
            }
        }
        let lk = (*idx, slot.clone());
        if let Some(cached) = self
            .layer_memo
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&lk)
        {
            return Ok(cached.clone());
        }
        let resolved = self.resolve_global_eval_term(key)?;
        let val = match self.eval_inner(&resolved, &mut [], depth + 1, task_live) {
            Ok(v) => v,
            Err(EvalError::AbstractSlot(_)) if is_sort_global => {
                let s = self.erased_slot_for_term(term, env);
                self.check_step_budget()?;
                s.into_value()?
            }
            Err(e) => return Err(e),
        };
        let (has_dir, scanned) = value_contains_dir_with_work(&val);
        if scanned >= 16 {
            self.charge_steps(scanned / 16)?;
        }
        if !has_dir {
            self.layer_memo
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(lk, val.clone());
        }
        Ok(val)
    }

    #[inline(never)]
    fn eval_global_slot_inner(
        self: &Arc<Self>,
        term: &Term,
        key: &GlobalKey,
        name: &str,
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if !self.is_concrete_sort_global(key) {
            let erased = self.is_erased_proof_term(term, env, 8);
            self.check_step_budget()?;
            if erased {
                let s = self.erased_slot_for_term(term, env);
                self.check_step_budget()?;
                return s.into_value();
            }
        }
        let sp = SlotPath::from_dotted(name);
        self.eval_slot_depth(&sp, depth + 1, task_live)
    }

    /// Out-of-line helper so `eval_inner` keeps a small debug stack frame (`R18-HA-06`).
    #[inline(never)]
    fn pair_snd_erased_by_v1(
        &self,
        fst_ty: &Term,
        snd_ty: &Term,
        v1: &Value,
        env: &[EnvSlot],
    ) -> bool {
        let (v1_pf, v1_etv, v1_btv, v1_nps) = v1.erased_flags();
        let mut sig_scope = ErasureScope::new();
        let hint = self.local_ty_shared(fst_ty);
        sig_scope.push_full(
            v1.is_erased(),
            hint,
            v1_pf,
            v1_etv,
            v1_btv,
            v1_nps,
            Some(v1.clone()),
        );
        self.is_erased_type_in_scope(snd_ty, 16, &mut sig_scope, env)
    }

    /// Out-of-line helper for `eval_inner(Term::Match)` short-circuiting so `eval_inner` keeps a
    /// small debug stack frame (`R18-HA-01`, `R18-HB-02`, `R18-HC-05`, `R19-S3-06`, `R19-S3-07`).
    #[inline(never)]
    fn match_erased_short_circuit(
        self: &Arc<Self>,
        motive_arity: usize,
        ret_ty: &Term,
        arms: &[glam_kernel::MatchArm],
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Option<Value>, EvalError> {
        let mut ret_scope = ErasureScope::new();
        if motive_arity > 0 {
            ret_scope.push_falses(motive_arity);
        }
        let ret_is_prop = self.is_prop_type_in_scope(ret_ty, 16, &mut ret_scope, env);
        self.check_step_budget()?;
        if ret_is_prop {
            return Ok(Some(Value::Erased));
        }
        if motive_arity > 0 {
            return Ok(None);
        }
        let ret_erased = self.type_is_erased_runtime(ret_ty, env, depth, task_live)?;
        self.check_step_budget()?;
        if ret_erased && !arms.is_empty() {
            let mut first_flags: Option<(bool, bool, bool, bool)> = None;
            let mut all_same = true;
            for (i, arm) in arms.iter().enumerate() {
                if i > 0 && i.is_multiple_of(16) {
                    self.charge_steps(1)?;
                }
                if arm.field_count != 0 || is_dynamic_type_term(&arm.body) {
                    all_same = false;
                    break;
                }
                let pf = self.is_prop_family_term(&arm.body, env);
                let nps = self.is_non_prop_sort_val_in_env(&arm.body, env);
                let etv = pf || nps || self.is_erased_type_in_env(&arm.body, 8, env);
                let btv = self.is_borrow_sort_type_in_env(&arm.body, env);
                if let Some(f0) = first_flags {
                    if (pf, etv, btv, nps) != f0 {
                        all_same = false;
                        break;
                    }
                } else {
                    first_flags = Some((pf, etv, btv, nps));
                }
            }
            self.check_step_budget()?;
            if all_same && let Some((pf, etv, btv, nps)) = first_flags {
                return Ok(Some(Value::erased_with_flags(pf, etv, btv, nps)));
            }
        }
        Ok(None)
    }

    /// True iff `ty` unfolds to a non-`Prop` `Sort` (`Val`/`Comp`/`Borrow`, `R18-HA-06`).
    #[inline(never)]
    fn is_non_prop_sort_ty(&self, ty: &Term) -> bool {
        matches!(
            self.unfold_type_head(ty, 8).as_ref(),
            Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_))
        )
    }

    #[inline(never)]
    fn eval_sort_slot_fallback(&self, path: &SlotPath) -> Result<Value, EvalError> {
        let s = self.erased_slot_for_term(&Term::Global(GlobalKey::Slot(path.to_dotted())), &[]);
        self.check_step_budget()?;
        s.into_value()
    }

    /// True iff `key` refers to a concrete (non-abstract/non-schema) `Sort`-typed global slot/layer
    /// whose body may compute dynamic `Value::ErasedMeta` flags at runtime (`R18-HA-06`).
    #[inline(never)]
    fn is_concrete_sort_global(&self, key: &GlobalKey) -> bool {
        let is_concrete = match key {
            GlobalKey::Slot(name) => matches!(
                self.object.slots.get(&SlotPath::from_dotted(name)),
                Some(ResolvedSlot::Term { .. })
            ),
            GlobalKey::Layer { .. } => self.resolve_global_eval_term(key).is_ok(),
            _ => false,
        };
        is_concrete
            && self
                .lookup_slot_contract(key)
                .is_some_and(|c| self.is_non_prop_sort_ty(c))
    }

    /// Evaluate a dynamic (`If`/`Match`/`App`/`Force`/`Let`/`LetPair`/`Borrow`/`Global`) `Sort`-typed
    /// expression at runtime (`mult != Usage::Zero`) on a cloned `env` to recover exact
    /// `(prop_family, erased_type_val, borrow_type_val, non_prop_sort_val)` flags when static
    /// analysis cannot fold the branch (`R17-S3-05`, `R17-S3-06`, `R18-HA-06`, `R20-HA-04`).
    fn eval_dynamic_type_flags(
        self: &Arc<Self>,
        ty_opt: Option<&Term>,
        val: &Term,
        env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(bool, bool, bool, bool), EvalError> {
        let empty = ErasureScope::new();
        let mut pf = ty_opt
            .is_some_and(|ty| self.is_prop_family_binder_in_scope(ty, &empty, env, 8))
            || self.is_prop_family_term(val, env);
        let mut nps = self.is_non_prop_sort_val_in_env(val, env);
        let mut etv = pf || nps || self.is_erased_type_in_env(val, 8, env);
        let mut btv = ty_opt.is_some_and(|ty| {
            matches!(
                self.unfold_type_head(ty, 8).as_ref(),
                Term::Sort(Sort::Borrow(_))
            )
        }) || self.is_borrow_sort_type_in_env(val, env);
        self.check_step_budget()?;
        let is_sort_ty = ty_opt.is_none_or(|ty| match self.unfold_type_head(ty, 8).as_ref() {
            Term::Sort(Sort::Val(_, _) | Sort::Comp(_, _) | Sort::Borrow(_)) => true,
            Term::Var(idx) => self.is_non_prop_sort_var(*idx, &empty, env),
            _ => false,
        });
        let is_dynamic_val = is_dynamic_type_term(val);
        if is_sort_ty && is_dynamic_val && depth + 1 < MAX_EVAL_DEPTH {
            let mut tmp_env = self.clone_env_metered(env)?;
            match self.eval_inner(val, &mut tmp_env, depth + 1, task_live) {
                Ok(v) if v.is_erased() => {
                    let (v_pf, v_etv, v_btv, v_nps) = v.erased_flags();
                    pf |= v_pf;
                    nps |= v_nps;
                    etv |= v_etv || pf || nps;
                    btv |= v_btv;
                }
                Err(e @ EvalError::StepBudgetExhausted(_)) => return Err(e),
                _ => {}
            }
        }
        Ok((pf, etv || pf || nps, btv, nps))
    }

    /// Project a caller argument into a closed term suitable for substituting into a callee's
    /// dependent `param_ty` without cross-scope De Bruijn capture (`R11-S3-05`, `R16-HB-03`, `R17-S3-02`).
    fn project_arg_for_param_ty(&self, arg: &Term, env: &[EnvSlot]) -> Option<Term> {
        if let Term::Var(idx) = arg
            && let Ok(pos) = db_pos(env.len(), *idx)
            && let EnvSlot::Val {
                val,
                prop_family,
                erased_type_val,
                borrow_type_val,
                ty_hint,
                ..
            } = &env[pos]
        {
            // Never collapse `Sort::Borrow(_)` type variables (`~B : Borrow 0` or `(:& Eq)`)
            // into `Term::prop()` (`R17-S3-02` B2)!
            if *borrow_type_val
                || ty_hint.as_ref().is_some_and(|th| {
                    matches!(
                        self.unfold_type_head(th.as_ref(), 8).as_ref(),
                        Term::Sort(Sort::Borrow(_))
                    )
                })
            {
                return Some(Term::borrow_ty(Term::UnitTy));
            }
            // Do NOT collapse multi-arg `prop_family` vars (`~Q : U64 -> Prop`) OR non-`Prop`
            // `Sort` vars (`~S : Type 1` instantiated to `Type 0`/`Comp 0`) to `Term::prop()`:
            // returning `None` lets `eval_app_spine_to_slot` preserve exact `lam_scope` flags
            // (`R16-HB-03`, `R19-S3-02`)!
            if *prop_family || *erased_type_val {
                return None;
            }
            match val {
                Value::Bool(b) => return Some(Term::BoolVal(*b)),
                Value::Int(k, v) => return Some(Term::IntVal(*k, *v)),
                Value::Unit => return Some(Term::UnitVal),
                _ => {}
            }
        }
        let mut scope = ErasureScope::new();
        if self.is_borrow_sort_type(arg, &mut scope, env, 8) {
            return Some(Term::borrow_ty(Term::UnitTy));
        }
        if self.is_prop_type_in_scope(arg, 8, &mut scope, env) {
            return Some(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal));
        }
        if is_small_closed_term(arg) {
            return Some(arg.clone());
        }
        None
    }

    /// Compute `(slot1, slot2)` for `Term::LetPair { pair, .. }` preserving `prop_family`,
    /// `erased_type_val`, `borrow_type_val`, and closed `ty_hint` metadata across all 3 eval paths
    /// (`R11-S3-03`, `R16-HB-04`, `R17-S3-02`).
    fn let_pair_slots(
        &self,
        pair: &Term,
        v1: Value,
        v2: Value,
        env: &[EnvSlot],
    ) -> (EnvSlot, EnvSlot) {
        let mut scope = ErasureScope::new();
        let (v1_pf, v1_etv, v1_btv, v1_nps) = v1.erased_flags();
        let (v2_pf, v2_etv, v2_btv, v2_nps) = v2.erased_flags();
        let (mut pf1, mut etv1, mut btv1, mut nps1, mut th1) =
            (v1_pf, v1_etv, v1_btv, v1_nps, None);
        let (mut pf2, mut etv2, mut btv2, mut nps2, mut th2) =
            (v2_pf, v2_etv, v2_btv, v2_nps, None);
        if let Some(pty) = self.infer_erasure_type_hint(pair, env, &mut scope, 6) {
            let u = self.unfold_type_head(pty.as_ref(), 8);
            if let Term::Sigma { fst_ty, snd_ty, .. } = u.as_ref() {
                pf1 |= self.is_prop_family_binder_in_scope(fst_ty, &scope, env, 8);
                etv1 |= pf1;
                btv1 |= matches!(
                    self.unfold_type_head(fst_ty, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                );
                th1 = project_small_closed_ty_hint(fst_ty);
                let snd_inst = if let Term::Pair { fst, .. } = pair {
                    self.subst_top_bounded_eval(snd_ty, fst, 0)
                } else {
                    None
                };
                let snd_ref = snd_inst.as_ref().unwrap_or(snd_ty);
                pf2 |= self.is_prop_family_binder_in_scope(snd_ref, &scope, env, 8);
                etv2 |= pf2;
                btv2 |= matches!(
                    self.unfold_type_head(snd_ref, 8).as_ref(),
                    Term::Sort(Sort::Borrow(_))
                );
                th2 = project_small_closed_ty_hint(snd_ref);
            }
        }
        if let Term::Pair { fst, snd, .. } = pair {
            if v1.is_erased() {
                pf1 |= self.is_prop_family_term(fst, env);
                nps1 |= self.is_non_prop_sort_val_in_env(fst, env);
                etv1 |= pf1 || nps1 || self.is_erased_type_in_env(fst, 8, env);
                btv1 |= self.is_borrow_sort_type_in_env(fst, env);
            }
            if v2.is_erased() {
                pf2 |= self.is_prop_family_term(snd, env);
                nps2 |= self.is_non_prop_sort_val_in_env(snd, env);
                etv2 |= pf2 || nps2 || self.is_erased_type_in_env(snd, 8, env);
                btv2 |= self.is_borrow_sort_type_in_env(snd, env);
            }
        }
        let s1 = if v1.is_erased() {
            EnvSlot::val_full(
                Value::Erased,
                false,
                pf1,
                etv1 || pf1 || nps1,
                btv1,
                nps1,
                th1,
            )
        } else {
            EnvSlot::val_full(v1, false, false, false, false, false, th1)
        };
        let s2 = if v2.is_erased() {
            EnvSlot::val_full(
                Value::Erased,
                false,
                pf2,
                etv2 || pf2 || nps2,
                btv2,
                nps2,
                th2,
            )
        } else {
            EnvSlot::val_full(v2, false, false, false, false, false, th2)
        };
        (s1, s2)
    }

    /// Build `EnvSlot`s for `Term::Match` constructor fields preserving `prop_family`,
    /// `erased_type_val`, and closed `ty_hint` metadata across all 3 eval paths (`R11-S3-03`).
    fn match_field_slots(
        &self,
        scrutinee: &Term,
        data_name: &str,
        ctor_idx: usize,
        fields: Vec<Value>,
        env: &[EnvSlot],
    ) -> Vec<EnvSlot> {
        let mut scope = ErasureScope::new();
        let targs: Vec<Term> = self
            .infer_erasure_type_hint(scrutinee, env, &mut scope, 6)
            .and_then(|sty| {
                let u = self.unfold_type_head(sty.as_ref(), 8);
                let u2;
                let inner = if let Term::BorrowTy(b) = u.as_ref() {
                    u2 = self.unfold_type_head(b, 8);
                    u2.as_ref()
                } else {
                    u.as_ref()
                };
                if let Term::DataTy { args, .. } = inner {
                    for a in args {
                        self.charge_term_weight_div(a, 16).ok()?;
                    }
                    Some(args.clone())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let slot_opt = self.object.slots.get(&SlotPath::from_dotted(data_name));
        fields
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let fty_opt: Option<Term> = match slot_opt {
                    Some(ResolvedSlot::DataDecl { params, ctors, .. }) => ctors
                        .get(ctor_idx)
                        .and_then(|c| c.fields.get(i))
                        .and_then(|(_, fty)| {
                            let p = params.len().min(targs.len());
                            self.subst_params_under_binders_eval(fty, &targs[..p], i)
                        }),
                    Some(ResolvedSlot::StructDecl { fields: sfs, .. }) => {
                        sfs.get(i).and_then(|(_, fty)| {
                            self.charge_term_weight_div(fty, 16)
                                .ok()
                                .map(|_| fty.clone())
                        })
                    }
                    None if data_name.starts_with('{') => targs.get(i).and_then(|fty| {
                        self.charge_term_weight_div(fty, 16)
                            .ok()
                            .map(|_| fty.clone())
                    }),
                    _ => None,
                };
                let (v_pf, v_etv, v_btv, v_nps) = v.erased_flags();
                if let Some(ref fty) = fty_opt {
                    let th = project_small_closed_ty_hint(fty);
                    if v.is_erased() {
                        let pf = v_pf || self.is_prop_family_binder_in_scope(fty, &scope, env, 8);
                        let btv = v_btv
                            || matches!(
                                self.unfold_type_head(fty, 8).as_ref(),
                                Term::Sort(Sort::Borrow(_))
                            );
                        EnvSlot::val_full(
                            Value::Erased,
                            false,
                            pf,
                            v_etv || pf || v_nps,
                            btv,
                            v_nps,
                            th,
                        )
                    } else {
                        EnvSlot::val_full(v, false, false, false, false, false, th)
                    }
                } else if v.is_erased() {
                    EnvSlot::val_full(
                        Value::Erased,
                        false,
                        v_pf,
                        v_etv || v_pf || v_nps,
                        v_btv,
                        v_nps,
                        None,
                    )
                } else {
                    EnvSlot::val(v)
                }
            })
            .collect()
    }

    /// Bounded, step-metered evaluator for known `env`/`scope` values, ground literals, `If`,
    /// multi-arm `Match`, and `PrimOp` conditions inside dependent types (`R14-S3-04`, `R14-S3-05`, `R15-S3-05`).
    fn eval_env_val(
        &self,
        term: &Term,
        env: &[EnvSlot],
        scope: &ErasureScope<'_>,
        depth: usize,
    ) -> Option<Value> {
        let mut extra = Vec::new();
        self.eval_env_val_inner(term, env, scope, &mut extra, depth)
    }

    fn eval_env_val_inner(
        &self,
        term: &Term,
        env: &[EnvSlot],
        scope: &ErasureScope<'_>,
        extra: &mut Vec<Value>,
        depth: usize,
    ) -> Option<Value> {
        const MAX_FOLD_BYTES: usize = 1_048_576;
        if depth == 0 || self.charge_steps(1).is_err() {
            return None;
        }
        match term {
            Term::Var(idx) => {
                if *idx < extra.len() {
                    Some(extra[extra.len() - 1 - *idx].clone())
                } else {
                    let idx2 = *idx - extra.len();
                    if idx2 < scope.len() {
                        scope.vals[scope.len() - 1 - idx2].clone()
                    } else {
                        let pos = db_pos(env.len(), idx2 - scope.len()).ok()?;
                        match &env[pos] {
                            EnvSlot::Val { val, linear, .. } => {
                                if *linear && matches!(val, Value::Erased) {
                                    None
                                } else {
                                    Some(val.clone())
                                }
                            }
                            _ => None,
                        }
                    }
                }
            }
            Term::UnitVal => Some(Value::Unit),
            Term::BoolVal(b) => Some(Value::Bool(*b)),
            Term::IntVal(k, v) => Some(Value::Int(*k, k.normalize(*v))),
            Term::StrVal(s) => {
                if s.len() > MAX_FOLD_BYTES || self.charge_steps(s.len() / 64).is_err() {
                    return None;
                }
                Some(Value::Str(Arc::new(s.clone())))
            }
            Term::BytesVal(b) => {
                if b.len() > MAX_FOLD_BYTES || self.charge_steps(b.len() / 64).is_err() {
                    return None;
                }
                Some(Value::Bytes(Arc::new(b.clone())))
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let cv = self.eval_env_val_inner(cond, env, scope, extra, depth - 1)?;
                match cv {
                    Value::Bool(true) => {
                        self.eval_env_val_inner(then_br, env, scope, extra, depth - 1)
                    }
                    Value::Bool(false) => {
                        self.eval_env_val_inner(else_br, env, scope, extra, depth - 1)
                    }
                    _ => None,
                }
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                let inner = self.eval_env_val_inner(scrutinee, env, scope, extra, depth - 1)?;
                if inner.is_erased() {
                    return Some(inner);
                }
                let Value::Data {
                    ctor_idx,
                    ref fields,
                    ..
                } = inner
                else {
                    return None;
                };
                let arm = arms
                    .iter()
                    .find(|a| a.ctor_idx == ctor_idx && a.field_count == fields.len())?;
                if let Term::Var(v) = arm.body
                    && v < arm.field_count
                {
                    return fields.get(arm.field_count - 1 - v).cloned();
                }
                if fields.len() > 64 {
                    return None;
                }
                let saved = extra.len();
                extra.extend(fields.iter().cloned());
                let res = self.eval_env_val_inner(&arm.body, env, scope, extra, depth - 1);
                extra.truncate(saved);
                res
            }
            Term::PrimOp { op, args } => {
                // Skip erased proof arg[2] on `IntExact` (`H3/BUG-E3`).
                let eval_len = if matches!(op, PrimOp::IntExact(_, _)) && args.len() == 3 {
                    2
                } else {
                    args.len()
                };
                let mut vals = Vec::with_capacity(eval_len);
                let mut arg_bytes = 0usize;
                for a in &args[..eval_len] {
                    let v = self.eval_env_val_inner(a, env, scope, extra, depth - 1)?;
                    match &v {
                        Value::Str(s) => arg_bytes = arg_bytes.saturating_add(s.len()),
                        Value::Bytes(b) => arg_bytes = arg_bytes.saturating_add(b.len()),
                        _ => {}
                    }
                    if arg_bytes > MAX_FOLD_BYTES {
                        return None;
                    }
                    vals.push(v);
                }
                if arg_bytes >= 64 && self.charge_steps(arg_bytes / 64).is_err() {
                    return None;
                }
                eval_prim_value(*op, &vals).ok()
            }
            _ => None,
        }
    }

    /// Bounded iterative closedness check charging 1 step per 16 nodes (`R14-S3-01`).
    fn term_is_closed_metered(&self, term: &Term) -> bool {
        let mut stack: Vec<(&Term, usize)> = vec![(term, 0)];
        let mut nodes = 0usize;
        while let Some((cur, depth)) = stack.pop() {
            nodes += 1;
            if nodes > 4096 || (nodes.is_multiple_of(16) && self.charge_steps(1).is_err()) {
                return false;
            }
            if let Term::Var(i) = cur {
                if *i >= depth {
                    return false;
                }
                continue;
            }
            let _ = cur.try_visit_children(&mut |b, child| {
                stack.push((child, depth + b));
                Ok::<(), ()>(())
            });
        }
        true
    }

    /// Inspect an outer runtime `env` value along a `Var` / `Proj` chain without allocating (`R9-S3-03`, `R10-S3-01`).
    fn lookup_env_val<'e>(
        &self,
        term: &Term,
        env: &'e [EnvSlot],
        local_scope_len: usize,
        depth: usize,
    ) -> Option<&'e Value> {
        if depth == 0 {
            return None;
        }
        match term {
            Term::Var(idx) if *idx >= local_scope_len => {
                let pos = db_pos(env.len(), *idx - local_scope_len).ok()?;
                match &env[pos] {
                    EnvSlot::Val { val, linear, .. } => {
                        if *linear && matches!(val, Value::Erased) {
                            None
                        } else {
                            Some(val)
                        }
                    }
                    _ => None,
                }
            }
            Term::Match {
                scrutinee, arms, ..
            } if arms.len() == 1
                && let Term::Var(v) = arms[0].body
                && v < arms[0].field_count =>
            {
                let inner = self.lookup_env_val(scrutinee, env, local_scope_len, depth - 1)?;
                if inner.is_erased() {
                    return Some(inner);
                }
                let Value::Data {
                    ctor_idx, fields, ..
                } = inner
                else {
                    return None;
                };
                if *ctor_idx != arms[0].ctor_idx || fields.len() != arms[0].field_count {
                    return None;
                }
                fields.get(arms[0].field_count - 1 - v)
            }
            _ => None,
        }
    }

    /// Peel `args.len()` `Pi` binders from `head_ty` by reference (`O(args.len())`, ZERO cloning of
    /// large non-erased return types like `R8-S3-03c`!), substituting intermediate dependent args
    /// whenever unfolding multi-stage `Pi` spines (`R10-S3-03`, `R11-S3-04`, `R14-S3-02`).
    fn app_ret_type_is_erased<'a>(
        &'a self,
        cur_root: UnfoldTerm<'_>,
        args: &[&Term],
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> bool {
        self.app_ret_type_is_erased_ex(cur_root, args, scope, env, false)
    }

    fn app_ret_type_is_erased_ex<'a>(
        &'a self,
        mut cur_root: UnfoldTerm<'_>,
        args: &[&Term],
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        force_prop_only: bool,
    ) -> bool {
        let mut arg_idx = 0usize;
        let mut pending_start = 0usize;
        let mut unfold_steps = 0usize;
        loop {
            let mut cur_ref: &Term = cur_root.as_ref();
            let next_root: Option<UnfoldTerm<'_>> = loop {
                if arg_idx == args.len() {
                    let mut check_prop_only = force_prop_only;
                    let mut target = cur_ref;
                    let mut peel = 0usize;
                    while peel < 64 {
                        match target {
                            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                                check_prop_only = true;
                                target = elem_ty.as_ref();
                                peel += 1;
                            }
                            Term::BorrowTy(elem_ty) => {
                                // `BorrowTy` always has sort `Sort::Borrow(_)`, never `Sort::Prop`.
                                if check_prop_only {
                                    return false;
                                }
                                check_prop_only = true;
                                target = elem_ty.as_ref();
                                peel += 1;
                            }
                            _ => break,
                        }
                    }
                    return match target {
                        Term::Eq { .. } | Term::IsFlat(_) => true,
                        Term::Sort(_) => !check_prop_only,
                        Term::UnitTy
                        | Term::BoolTy
                        | Term::IntTy(_)
                        | Term::StrTy
                        | Term::BytesTy
                        | Term::DataTy { .. } => false,
                        other => {
                            if pending_start == arg_idx {
                                if check_prop_only {
                                    self.is_prop_type_in_scope(other, 8, scope, env)
                                } else {
                                    self.is_erased_type_in_scope(other, 8, scope, env)
                                }
                            } else {
                                let mut owned_args = Vec::with_capacity(arg_idx - pending_start);
                                for a in &args[pending_start..arg_idx] {
                                    if self.charge_term_weight_div(a, 16).is_err() {
                                        return false;
                                    }
                                    owned_args.push((*a).clone());
                                }
                                self.subst_params_bounded_eval(other, &owned_args)
                                    .is_some_and(|inst| {
                                        if check_prop_only {
                                            self.is_prop_type_in_scope(&inst, 8, scope, env)
                                        } else {
                                            self.is_erased_type_in_scope(&inst, 8, scope, env)
                                        }
                                    })
                            }
                        }
                    };
                }
                match cur_ref {
                    Term::Pi { body_ty, .. } => {
                        arg_idx += 1;
                        cur_ref = body_ty;
                    }
                    other => {
                        unfold_steps += 1;
                        if unfold_steps > 32 || self.charge_steps(1).is_err() {
                            return false;
                        }
                        if pending_start < arg_idx {
                            let mut owned_args = Vec::with_capacity(arg_idx - pending_start);
                            for a in &args[pending_start..arg_idx] {
                                if self.charge_term_weight_div(a, 16).is_err() {
                                    return false;
                                }
                                owned_args.push((*a).clone());
                            }
                            let Some(inst) = self.subst_params_bounded_eval(other, &owned_args)
                            else {
                                return false;
                            };
                            pending_start = arg_idx;
                            let u = self.unfold_type_head(&inst, 16);
                            break Some(UnfoldTerm::Owned(u.into_owned()));
                        }
                        if !is_unfold_redex(other) {
                            return false;
                        }
                        let u = self.unfold_type_head(other, 16);
                        match u {
                            UnfoldTerm::Shared(a) => break Some(UnfoldTerm::Shared(a)),
                            UnfoldTerm::Owned(t) => break Some(UnfoldTerm::Owned(t)),
                            UnfoldTerm::Borrowed(_) => return false,
                        }
                    }
                }
            };
            match next_root {
                Some(nr) => cur_root = nr,
                None => return false,
            }
        }
    }

    /// Peel `args.len()` `Pi` binders from `head_ty` by reference and substitute `args` across
    /// multi-stage dependent `Pi` spines (`R8-S3-03`, `R10-S3-02`, `R10-S3-04`, `R11-S3-04`).
    fn instantiate_pi_spine_type(
        &self,
        mut cur_root: UnfoldTerm<'_>,
        args: &[&Term],
        small_only: bool,
    ) -> Option<Term> {
        let mut arg_idx = 0usize;
        let mut pending_start = 0usize;
        let mut unfold_steps = 0usize;
        loop {
            let mut cur_ref: &Term = cur_root.as_ref();
            let next_root: Option<UnfoldTerm<'_>> = loop {
                if arg_idx == args.len() {
                    if small_only && !is_small_term(cur_ref) {
                        return None;
                    }
                    if pending_start == arg_idx {
                        self.charge_term_weight_div(cur_ref, 16).ok()?;
                        return Some(cur_ref.clone());
                    }
                    let mut owned_args = Vec::with_capacity(arg_idx - pending_start);
                    for a in &args[pending_start..arg_idx] {
                        self.charge_term_weight_div(a, 16).ok()?;
                        owned_args.push((*a).clone());
                    }
                    return self.subst_params_bounded_eval(cur_ref, &owned_args);
                }
                match cur_ref {
                    Term::Pi { body_ty, .. } => {
                        arg_idx += 1;
                        cur_ref = body_ty;
                    }
                    other => {
                        unfold_steps += 1;
                        if unfold_steps > 32 {
                            return None;
                        }
                        self.charge_steps(1).ok()?;
                        if pending_start < arg_idx {
                            let mut owned_args = Vec::with_capacity(arg_idx - pending_start);
                            for a in &args[pending_start..arg_idx] {
                                self.charge_term_weight_div(a, 16).ok()?;
                                owned_args.push((*a).clone());
                            }
                            let inst = self.subst_params_bounded_eval(other, &owned_args)?;
                            pending_start = arg_idx;
                            let u = self.unfold_type_head(&inst, 16);
                            break Some(UnfoldTerm::Owned(u.into_owned()));
                        }
                        if !is_unfold_redex(other) {
                            return None;
                        }
                        let u = self.unfold_type_head(other, 16);
                        match u {
                            UnfoldTerm::Shared(a) => break Some(UnfoldTerm::Shared(a)),
                            UnfoldTerm::Owned(t) => break Some(UnfoldTerm::Owned(t)),
                            UnfoldTerm::Borrowed(_) => return None,
                        }
                    }
                }
            };
            cur_root = next_root?;
        }
    }

    /// Lightweight best-effort type hint for a subterm inside `is_erased_proof_term_in_scope`
    /// and `collect_runtime_free_vars` (`R8-S3-02`, `R9-S3-03`, `R9-S3-05`, `R10-S3-02`, `R10-S3-04`, `R13-S3-01`, `R13-S3-03`).
    fn infer_erasure_type_hint<'a>(
        &'a self,
        term: &Term,
        env: &[EnvSlot],
        scope: &mut ErasureScope<'a>,
        depth: usize,
    ) -> Option<UnfoldTerm<'a>> {
        self.infer_erasure_type_hint_ref(term, env, scope, depth, false)
    }

    fn infer_erasure_type_hint_ref<'a>(
        &'a self,
        term: &Term,
        env: &[EnvSlot],
        scope: &mut ErasureScope<'a>,
        depth: usize,
        small_only: bool,
    ) -> Option<UnfoldTerm<'a>> {
        if depth == 0 {
            return None;
        }
        match term {
            Term::Var(idx) => {
                if *idx < scope.len() {
                    let shift = isize::try_from(*idx + 1).ok()?;
                    let raw = match &scope.locals[scope.len() - 1 - *idx].1 {
                        LocalTy::None => return None,
                        LocalTy::Borrowed(t) => UnfoldTerm::Borrowed(t),
                        LocalTy::Shared(a) => UnfoldTerm::Shared(Arc::clone(a)),
                    };
                    self.shift_bounded_eval(raw.as_ref(), shift)
                        .map(UnfoldTerm::Owned)
                } else {
                    let pos = db_pos(env.len(), *idx - scope.len()).ok()?;
                    if let Some(th) = env[pos].ty_hint() {
                        Some(UnfoldTerm::Shared(Arc::clone(th)))
                    } else if let EnvSlot::SecondClass {
                        term: sc_t,
                        env: sc_e,
                        ..
                    } = &env[pos]
                    {
                        let mut sc_scope = ErasureScope::new();
                        let inferred = self.infer_erasure_type_hint_ref(
                            sc_t,
                            sc_e,
                            &mut sc_scope,
                            depth - 1,
                            small_only,
                        )?;
                        // Never leak an open `sc_e`-frame term into caller `(scope, env)` (`R14-S3-01`)!
                        if self.term_is_closed_metered(inferred.as_ref()) {
                            Some(inferred)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            }
            Term::Global(GlobalKey::Builtin(b)) if is_erased_proof_builtin(*b) => Some(
                UnfoldTerm::Owned(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal)),
            ),
            Term::Global(name) => self.lookup_slot_contract(name).map(UnfoldTerm::Borrowed),
            Term::UnitVal => Some(UnfoldTerm::Owned(Term::UnitTy)),
            Term::BoolVal(_) => Some(UnfoldTerm::Owned(Term::BoolTy)),
            Term::IntVal(k, _) => Some(UnfoldTerm::Owned(Term::IntTy(*k))),
            Term::StrVal(_) => Some(UnfoldTerm::Owned(Term::StrTy)),
            Term::BytesVal(_) => Some(UnfoldTerm::Owned(Term::BytesTy)),
            Term::Eq { .. } | Term::IsFlat(_) => Some(UnfoldTerm::Owned(Term::prop())),
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::DataTy { .. } => Some(UnfoldTerm::Owned(Term::type_u(0))),
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
                if self.is_prop_type_in_scope(elem_ty, 8, scope, env) {
                    Some(UnfoldTerm::Owned(Term::prop()))
                } else {
                    Some(UnfoldTerm::Owned(Term::type_u(0)))
                }
            }
            Term::Pi { fn_mode, .. } => {
                if self.is_prop_type_in_scope(term, 8, scope, env) {
                    Some(UnfoldTerm::Owned(Term::prop()))
                } else {
                    Some(UnfoldTerm::Owned(Term::Sort(Sort::Comp(0, *fn_mode))))
                }
            }
            Term::Sigma { .. } => {
                if self.is_prop_type_in_scope(term, 8, scope, env) {
                    Some(UnfoldTerm::Owned(Term::prop()))
                } else {
                    Some(UnfoldTerm::Owned(Term::type_u(0)))
                }
            }
            Term::BorrowTy(_) => Some(UnfoldTerm::Owned(Term::Sort(Sort::Borrow(0)))),
            Term::Sort(Sort::Prop) => Some(UnfoldTerm::Owned(Term::type_u(0))),
            Term::Sort(s) => Some(UnfoldTerm::Owned(Term::type_u(s.level().saturating_add(1)))),
            Term::Refl { ty, val } => {
                if (small_only && (!is_small_term(ty) || !is_small_term(val)))
                    || self.charge_term_weight_div(ty, 16).is_err()
                    || self.charge_term_weight_div(val, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Term::eq(
                    (**ty).clone(),
                    (**val).clone(),
                    (**val).clone(),
                )))
            }
            Term::FlatProof(ty) => {
                if (small_only && !is_small_term(ty))
                    || self.charge_term_weight_div(ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Term::is_flat((**ty).clone())))
            }
            Term::LazyVal(inner) => {
                let ity =
                    self.infer_erasure_type_hint_ref(inner, env, scope, depth - 1, small_only)?;
                if (small_only && !is_small_term(&ity))
                    || self.charge_term_weight_div(&ity, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Term::lazy_ty(ity.into_owned())))
            }
            Term::Pair { sigma_ty, .. } => {
                if (small_only && !is_small_term(sigma_ty))
                    || self.charge_term_weight_div(sigma_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned((**sigma_ty).clone()))
            }
            Term::Match {
                motive_arity,
                ret_ty,
                ..
            } => {
                if *motive_arity > 0
                    || (small_only && !is_small_term(ret_ty))
                    || self.charge_term_weight_div(ret_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned((**ret_ty).clone()))
            }
            Term::Rec {
                mult,
                index_params,
                arg_ty,
                ret_ty,
                ..
            } => {
                if (small_only
                    && (index_params.iter().any(|(_, t)| !is_small_term(t))
                        || !is_small_term(arg_ty)
                        || !is_small_term(ret_ty)))
                    || index_params
                        .iter()
                        .any(|(_, t)| self.charge_term_weight_div(t, 16).is_err())
                    || self.charge_term_weight_div(arg_ty, 16).is_err()
                    || self.charge_term_weight_div(ret_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Self::build_rec_pi(
                    index_params,
                    *mult,
                    arg_ty,
                    ret_ty,
                )))
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                if small_only && !is_small_term(param_ty) {
                    return None;
                }
                let is_e =
                    *mult == Usage::Zero || self.is_erased_type_in_scope(param_ty, 8, scope, env);
                let is_pf = self.is_prop_family_binder(param_ty, 8);
                let hint = self.local_ty_shared(param_ty);
                scope.push(is_e, hint, is_pf);
                let bty = self.infer_erasure_type_hint_ref(body, env, scope, depth - 1, small_only);
                scope.pop();
                let bty = bty?;
                if (small_only && !is_small_term(&bty))
                    || self.charge_term_weight_div(param_ty, 16).is_err()
                    || self.charge_term_weight_div(&bty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Term::pi(
                    *mult,
                    (**param_ty).clone(),
                    bty.into_owned(),
                )))
            }
            Term::If {
                then_br, else_br, ..
            } => self
                .infer_erasure_type_hint_ref(then_br, env, scope, depth - 1, small_only)
                .or_else(|| {
                    self.infer_erasure_type_hint_ref(else_br, env, scope, depth - 1, small_only)
                }),
            Term::Let { .. } => {
                let saved = scope.len();
                let mut vals: Vec<&Term> = Vec::new();
                let mut cur = term;
                while let Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } = cur
                {
                    if vals.len().is_multiple_of(16) && self.charge_steps(1).is_err() {
                        scope.truncate(saved);
                        return None;
                    }
                    let is_e =
                        *mult == Usage::Zero || self.is_erased_type_in_scope(ty, 8, scope, env);
                    let is_pf = self.is_prop_family_binder(ty, 8);
                    let hint = self.local_ty_shared(ty);
                    scope.push(is_e, hint, is_pf);
                    vals.push(val);
                    cur = body;
                }
                let res = self.infer_erasure_type_hint_ref(cur, env, scope, depth - 1, small_only);
                scope.truncate(saved);
                let mut acc = res?;
                for val in vals.into_iter().rev() {
                    let next = self.subst_top_bounded_eval(acc.as_ref(), val, 0)?;
                    acc = UnfoldTerm::Owned(next);
                }
                Some(acc)
            }
            Term::LetPair { pair, body } => {
                let saved = scope.len();
                let (e0, e1) = if let Some(pty) =
                    self.infer_erasure_type_hint_ref(pair, env, scope, depth - 1, small_only)
                {
                    let u = self.unfold_type_head(pty.as_ref(), 8);
                    if let Term::Sigma {
                        fst_mult,
                        fst_ty,
                        snd_ty,
                    } = u.as_ref()
                    {
                        let fe = *fst_mult == Usage::Zero
                            || self.is_erased_type_in_scope(fst_ty, 8, scope, env);
                        let fpf = self.is_prop_family_binder(fst_ty, 8);
                        let ft_h = self.local_ty_shared(fst_ty);
                        scope.push(fe, ft_h.clone(), fpf);
                        let se = self.is_erased_type_in_scope(snd_ty, 8, scope, env);
                        scope.pop();
                        let spf = self.is_prop_family_binder(snd_ty, 8);
                        let st_h = self.local_ty_shared(snd_ty);
                        ((fe, ft_h, fpf), (se, st_h, spf))
                    } else {
                        ((false, LocalTy::None, false), (false, LocalTy::None, false))
                    }
                } else {
                    ((false, LocalTy::None, false), (false, LocalTy::None, false))
                };
                scope.push(e0.0, e0.1, e0.2);
                scope.push(e1.0, e1.1, e1.2);
                let bty = self.infer_erasure_type_hint_ref(body, env, scope, depth - 1, small_only);
                scope.truncate(saved);
                let bty = bty?;
                self.shift_bounded_eval(bty.as_ref(), -2)
                    .map(UnfoldTerm::Owned)
            }
            Term::Borrow { target, obs, cont } => {
                let saved = scope.len();
                let target_pf = self.is_prop_family_term_in_scope(target, env, scope, 4);
                let tty = self
                    .infer_erasure_type_hint_ref(target, env, scope, depth - 1, small_only)
                    .map(|u| match u {
                        UnfoldTerm::Borrowed(t) => LocalTy::Borrowed(t),
                        UnfoldTerm::Shared(a) => LocalTy::Shared(a),
                        UnfoldTerm::Owned(t) => LocalTy::Shared(Arc::new(t)),
                    })
                    .unwrap_or(LocalTy::None);
                scope.push(false, tty, target_pf);
                let obs_pf = self.is_prop_family_term_in_scope(obs, env, scope, 4);
                let oty = self
                    .infer_erasure_type_hint_ref(obs, env, scope, depth - 1, small_only)
                    .and_then(|u| self.shift_bounded_eval(u.as_ref(), -1))
                    .and_then(|t| self.shift_bounded_eval(&t, 1))
                    .map(|t| LocalTy::Shared(Arc::new(t)))
                    .unwrap_or(LocalTy::None);
                scope.push(false, oty, obs_pf);
                let cty = self.infer_erasure_type_hint_ref(cont, env, scope, depth - 1, small_only);
                scope.truncate(saved);
                let cty = cty?;
                self.shift_bounded_eval(cty.as_ref(), -2)
                    .map(UnfoldTerm::Owned)
            }
            Term::Ctor {
                data_name,
                type_args,
                ..
            } => {
                for ta in type_args {
                    if self.charge_term_weight_div(ta, 16).is_err() {
                        return None;
                    }
                }
                Some(UnfoldTerm::Owned(Term::DataTy {
                    name: data_name.clone(),
                    args: type_args.clone(),
                }))
            }
            Term::App { .. } => {
                let mut spine: Vec<&Term> = Vec::new();
                let mut head = term;
                let mut hops = 0usize;
                while let Term::App { fun, arg } = head {
                    hops += 1;
                    if hops.is_multiple_of(16) && self.charge_steps(1).is_err() {
                        return None;
                    }
                    spine.push(arg);
                    head = fun;
                }
                spine.reverse();
                if let Term::Global(GlobalKey::Builtin(b)) = head {
                    match (*b, spine.as_slice()) {
                        (
                            BuiltinId::ArrayGet
                            | BuiltinId::ForRange
                            | BuiltinId::ForRangeLin
                            | BuiltinId::IterateUntil,
                            [elem_ty, _, _, _],
                        )
                        | (BuiltinId::ArrayReduce, [elem_ty, _, _, _, _]) => {
                            self.charge_term_weight_div(elem_ty, 16).ok()?;
                            return Some(UnfoldTerm::Owned((*elem_ty).clone()));
                        }
                        (BuiltinId::ArrayTabulate, [elem_ty, len, _])
                        | (BuiltinId::ArraySet, [elem_ty, len, _, _, _]) => {
                            self.charge_term_weight_div(elem_ty, 16).ok()?;
                            self.charge_term_weight_div(len, 16).ok()?;
                            return Some(UnfoldTerm::Owned(Term::array_ty(
                                (*len).clone(),
                                (*elem_ty).clone(),
                            )));
                        }
                        (BuiltinId::ArrayMap, [_, elem_b, len, _, _]) => {
                            self.charge_term_weight_div(elem_b, 16).ok()?;
                            self.charge_term_weight_div(len, 16).ok()?;
                            return Some(UnfoldTerm::Owned(Term::array_ty(
                                (*len).clone(),
                                (*elem_b).clone(),
                            )));
                        }
                        (BuiltinId::ArrayScan, [elem_ty, len, _, _, _]) => {
                            self.charge_term_weight_div(elem_ty, 16).ok()?;
                            self.charge_term_weight_div(len, 16).ok()?;
                            let se = self.shift_bounded_eval(elem_ty, 1)?;
                            return Some(UnfoldTerm::Owned(Term::sigma(
                                Usage::Many,
                                Term::array_ty((*len).clone(), (*elem_ty).clone()),
                                se,
                            )));
                        }
                        (BuiltinId::ParPair, [ty_a, ty_b, _, _]) => {
                            self.charge_term_weight_div(ty_a, 16).ok()?;
                            self.charge_term_weight_div(ty_b, 16).ok()?;
                            let sb = self.shift_bounded_eval(ty_b, 1)?;
                            return Some(UnfoldTerm::Owned(Term::sigma(
                                Usage::Many,
                                (*ty_a).clone(),
                                sb,
                            )));
                        }
                        (BuiltinId::ArrayU32ToBytesLe, [_, _]) => {
                            return Some(UnfoldTerm::Owned(Term::BytesTy));
                        }
                        (BuiltinId::EqSubst, [_, motive, _, y, _, v]) => {
                            let wm = self.unfold_type_head(motive, 8);
                            if let Term::Lam { body, .. } = wm.as_ref()
                                && let Some(inst) = self.subst_top_bounded_eval(body, y, 0)
                                && (!small_only || is_small_term(&inst))
                            {
                                return Some(UnfoldTerm::Owned(inst));
                            }
                            return self.infer_erasure_type_hint_ref(
                                v,
                                env,
                                scope,
                                depth - 1,
                                small_only,
                            );
                        }
                        (BuiltinId::Quot, [_, _]) => {
                            return Some(UnfoldTerm::Owned(Term::type_u(0)));
                        }
                        (BuiltinId::QuotMk, [a, r, _]) => {
                            return Some(UnfoldTerm::Owned(Term::app(
                                Term::app(Term::builtin(BuiltinId::Quot), (*a).clone()),
                                (*r).clone(),
                            )));
                        }
                        (BuiltinId::QuotLift, [_, _, b_ty, _, _, _]) => {
                            if !small_only || is_small_term(b_ty) {
                                self.charge_term_weight_div(b_ty, 16).ok()?;
                                return Some(UnfoldTerm::Owned((*b_ty).clone()));
                            }
                            return None;
                        }
                        (b, _) if is_erased_proof_builtin(b) => {
                            return Some(UnfoldTerm::Owned(Term::eq(
                                Term::UnitTy,
                                Term::UnitVal,
                                Term::UnitVal,
                            )));
                        }
                        _ => {}
                    }
                }
                let head_ty =
                    self.infer_erasure_type_hint_ref(head, env, scope, depth - 1, small_only)?;
                self.instantiate_pi_spine_type(head_ty, &spine, small_only)
                    .map(UnfoldTerm::Owned)
            }
            Term::Force(expr) => {
                let lz_ty =
                    self.infer_erasure_type_hint_ref(expr, env, scope, depth - 1, small_only)?;
                let u = self.unfold_type_head(lz_ty.as_ref(), 8);
                if let Term::LazyTy(inner) = u.as_ref() {
                    if (small_only && !is_small_term(inner))
                        || self.charge_term_weight_div(inner, 16).is_err()
                    {
                        return None;
                    }
                    return Some(UnfoldTerm::Owned((**inner).clone()));
                }
                None
            }
            Term::TryAlt { primary, fallback } => self
                .infer_erasure_type_hint_ref(primary, env, scope, depth - 1, small_only)
                .or_else(|| {
                    self.infer_erasure_type_hint_ref(fallback, env, scope, depth - 1, small_only)
                }),
            _ => None,
        }
    }

    fn infer_small_closed_ty(&self, term: &Term, env: &[EnvSlot]) -> Option<Arc<Term>> {
        let mut scope = ErasureScope::new();
        let ty = self.infer_erasure_type_hint_ref(term, env, &mut scope, 6, true)?;
        project_small_closed_ty_hint(ty.as_ref())
    }

    fn attach_binding_ty_hint(
        &self,
        slot: EnvSlot,
        binder_ty: Option<&Term>,
        val_term: &Term,
        env: &[EnvSlot],
    ) -> Result<EnvSlot, EvalError> {
        if let Some(ty) = binder_ty {
            if let Some(th) = project_small_closed_ty_hint(ty) {
                return Ok(slot.with_ty_hint(Some(th)));
            }
            if is_ground_non_dep_ty(ty) || !is_small_term(ty) {
                return Ok(slot);
            }
        }
        if matches!(slot, EnvSlot::Val { ty_hint: None, .. }) {
            let th = self.infer_small_closed_ty(val_term, env);
            self.check_step_budget()?;
            Ok(slot.with_ty_hint(th))
        } else {
            Ok(slot)
        }
    }

    fn reconstruct_lazy_slots(
        &self,
        env_data: &[Value],
        env_type_flags: &[u8],
        env_ty_hints: &[Option<Arc<Term>>],
    ) -> Vec<EnvSlot> {
        env_data
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let flags = env_type_flags.get(i).copied().unwrap_or(0);
                let pf = (flags & ENV_FLAG_PROP_FAMILY) != 0;
                let etv = (flags & ENV_FLAG_ERASED_TYPE_VAL) != 0;
                let btv = (flags & ENV_FLAG_BORROW_TYPE_VAL) != 0;
                let nps = (flags & ENV_FLAG_NON_PROP_SORT) != 0;
                let hint = env_ty_hints.get(i).and_then(|h| h.as_ref().map(Arc::clone));
                EnvSlot::val_full(v.clone(), false, pf, etv || pf || nps, btv, nps, hint)
            })
            .collect()
    }

    /// True iff `term` is a purely erased proof/type term (including `Prop`-returning proof lambdas,
    /// proof-identity lambdas, `Term::Rec`/`Term::Match` returning `Prop`, `Proj`/`Force`/`LetPair`/
    /// `Borrow`/`Pair` producing `Prop`, and proof-producing branches legally stored in `RecordVal`,
    /// `R3-S3-06`, `R5-S3-07`, `R6-S3-07`, `R7-S3-04`, `R8-S3-02`, `R9-S3-03`, `R10-S3-01..06`) —
    /// never returns `true` for runtime closures!
    fn is_erased_proof_term(&self, term: &Term, env: &[EnvSlot], depth: usize) -> bool {
        let mut scope = ErasureScope::new();
        self.is_erased_proof_term_in_scope(term, env, depth, &mut scope)
    }

    fn is_erased_proof_term_in_scope<'a>(
        &'a self,
        term: &'a Term,
        env: &[EnvSlot],
        depth: usize,
        scope: &mut ErasureScope<'a>,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        // Peel flat `Term::Let` spines iteratively so 8,192-step `:let*` chains never overflow (`R6-S3-02`, `R7-S3-04`).
        if matches!(term, Term::Let { .. }) {
            let saved_len = scope.len();
            let mut cur = term;
            let mut count = 0usize;
            while let Term::Let { mult, ty, body, .. } = cur {
                count += 1;
                if count.is_multiple_of(16) && self.charge_steps(1).is_err() {
                    scope.truncate(saved_len);
                    return false;
                }
                let is_e = *mult == Usage::Zero || self.is_erased_type_in_scope(ty, 8, scope, env);
                let is_pf = self.is_prop_family_binder(ty, 8);
                scope.push(is_e, LocalTy::Borrowed(ty), is_pf);
                cur = body;
            }
            let res = self.is_erased_proof_term_in_scope(cur, env, depth - 1, scope);
            scope.truncate(saved_len);
            return res;
        }
        match term {
            Term::Sort(_)
            | Term::Eq { .. }
            | Term::Refl { .. }
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::DataTy { .. }
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::Pi { .. }
            | Term::Sigma { .. } => true,
            Term::Var(idx) => {
                if *idx < scope.len() {
                    scope.locals[scope.len() - 1 - *idx].0
                } else {
                    let env_idx = *idx - scope.len();
                    db_pos(env.len(), env_idx).is_ok_and(|pos| {
                        // Only `linear: false` `Value::Erased` denotes a 0-erased proof slot (never a moved linear slot!).
                        matches!(
                            env[pos],
                            EnvSlot::Val {
                                val: Value::Erased,
                                linear: false,
                                ..
                            }
                        )
                    })
                }
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                let is_e =
                    *mult == Usage::Zero || self.is_erased_type_in_scope(param_ty, 8, scope, env);
                let is_pf = self.is_prop_family_binder(param_ty, 8);
                scope.push(is_e, LocalTy::Borrowed(param_ty), is_pf);
                let res = self.is_erased_proof_term_in_scope(body, env, depth - 1, scope);
                scope.pop();
                res
            }
            Term::Rec {
                index_params,
                arg_ty,
                ret_ty,
                ..
            } => self.is_rec_ret_erased(index_params, arg_ty, ret_ty, scope, env, 8),
            Term::Pair { sigma_ty, .. } => self.is_erased_type_in_scope(sigma_ty, 8, scope, env),
            // `LazyTy(T)` has sort `ensure_sort(T)` in `glam-kernel` (`Lazy Prop : Type 0` is NOT
            // erased, while `Lazy (Eq ...) : Prop` IS erased, `R13-S3-02`, `R14-S3-02`)!
            // Avoid cloning huge `App` return types by peeling `Pi` by reference (`R8-S3-03c`)!
            Term::LazyVal(inner) => match inner.as_ref() {
                Term::Refl { .. } | Term::FlatProof(_) => true,
                Term::Eq { .. }
                | Term::IsFlat(_)
                | Term::Sort(_)
                | Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::Pi { .. }
                | Term::Sigma { .. }
                | Term::ArrayTy { .. }
                | Term::LazyTy(_)
                | Term::BorrowTy(_)
                | Term::DataTy { .. }
                | Term::UnitVal
                | Term::BoolVal(_)
                | Term::IntVal(_, _)
                | Term::StrVal(_)
                | Term::BytesVal(_)
                | Term::PrimOp { .. }
                | Term::Ctor { .. } => false,
                Term::App { .. } => {
                    let mut args = Vec::new();
                    let mut head = inner.as_ref();
                    while let Term::App { fun, arg } = head {
                        if args.len().is_multiple_of(16) && self.charge_steps(1).is_err() {
                            return false;
                        }
                        args.push(arg.as_ref());
                        head = fun.as_ref();
                    }
                    args.reverse();
                    if let Term::Global(GlobalKey::Builtin(b)) = head {
                        if is_erased_proof_builtin(*b) {
                            true
                        } else if builtin_spec(*b).is_some() {
                            self.infer_erasure_type_hint(inner, env, scope, 6)
                                .is_some_and(|ty| {
                                    self.is_prop_type_in_scope(ty.as_ref(), 8, scope, env)
                                })
                        } else {
                            false
                        }
                    } else if let Term::Global(name) = head
                        && let Some(c) = self.lookup_slot_contract(name)
                    {
                        self.app_ret_type_is_erased_ex(
                            UnfoldTerm::Borrowed(c),
                            &args,
                            scope,
                            env,
                            true,
                        )
                    } else if let Some(ht) = self.infer_erasure_type_hint(head, env, scope, 4) {
                        self.app_ret_type_is_erased_ex(ht, &args, scope, env, true)
                    } else {
                        false
                    }
                }
                other => self
                    .infer_erasure_type_hint(other, env, scope, 6)
                    .is_some_and(|ty| self.is_prop_type_in_scope(ty.as_ref(), 8, scope, env)),
            },
            Term::Force(expr) => {
                if let Term::LazyVal(body) = expr.as_ref() {
                    return self.is_erased_proof_term_in_scope(body, env, depth - 1, scope);
                }
                if let Some(Value::Lazy(lh)) = self.lookup_env_val(expr, env, scope.len(), 6) {
                    if lh.env_data.len() >= 16 && self.charge_steps(lh.env_data.len() / 16).is_err()
                    {
                        return false;
                    }
                    let lh_slots = self.reconstruct_lazy_slots(
                        &lh.env_data,
                        &lh.env_type_flags,
                        &lh.env_ty_hints,
                    );
                    let mut lh_scope = ErasureScope::new();
                    return self.is_erased_proof_term_in_scope(
                        &lh.expr,
                        &lh_slots,
                        depth - 1,
                        &mut lh_scope,
                    );
                }
                if let Some(inner_ty) = self.infer_erasure_type_hint(term, env, scope, 6)
                    && self.is_erased_type_in_scope(inner_ty.as_ref(), 8, scope, env)
                {
                    return true;
                }
                self.is_erased_proof_term_in_scope(expr, env, depth - 1, scope)
            }
            Term::LetPair { pair, body } => {
                let pair_e = self.is_erased_proof_term_in_scope(pair, env, depth - 1, scope);
                let (fst_entry, snd_entry) = if pair_e {
                    ((true, LocalTy::None, false), (true, LocalTy::None, false))
                } else if let Some(pty) = self.infer_erasure_type_hint(pair, env, scope, 6) {
                    let u = self.unfold_type_head(pty.as_ref(), 8);
                    if let Term::Sigma {
                        fst_mult,
                        fst_ty,
                        snd_ty,
                    } = u.as_ref()
                    {
                        let fe = *fst_mult == Usage::Zero
                            || self.is_erased_type_in_scope(fst_ty, 8, scope, env);
                        let fpf = self.is_prop_family_binder(fst_ty, 8);
                        let ft_hint = self.local_ty_shared(fst_ty);
                        scope.push(fe, ft_hint.clone(), fpf);
                        let se = self.is_erased_type_in_scope(snd_ty, 8, scope, env);
                        scope.pop();
                        let spf = self.is_prop_family_binder(snd_ty, 8);
                        let st_hint = self.local_ty_shared(snd_ty);
                        ((fe, ft_hint, fpf), (se, st_hint, spf))
                    } else {
                        ((false, LocalTy::None, false), (false, LocalTy::None, false))
                    }
                } else if let Some(Value::Pair(p)) = self.lookup_env_val(pair, env, scope.len(), 6)
                {
                    let (pf0, etv0, btv0, nps0) = p.0.erased_flags();
                    let (pf1, etv1, btv1, nps1) = p.1.erased_flags();
                    let saved_len = scope.len();
                    scope.push_full(
                        p.0.is_erased(),
                        LocalTy::None,
                        pf0,
                        etv0,
                        btv0,
                        nps0,
                        Some(p.0.clone()),
                    );
                    scope.push_full(
                        p.1.is_erased(),
                        LocalTy::None,
                        pf1,
                        etv1,
                        btv1,
                        nps1,
                        Some(p.1.clone()),
                    );
                    let res = self.is_erased_proof_term_in_scope(body, env, depth - 1, scope);
                    scope.truncate(saved_len);
                    return res;
                } else {
                    ((false, LocalTy::None, false), (false, LocalTy::None, false))
                };
                let saved_len = scope.len();
                scope.push(fst_entry.0, fst_entry.1, fst_entry.2);
                scope.push(snd_entry.0, snd_entry.1, snd_entry.2);
                let res = self.is_erased_proof_term_in_scope(body, env, depth - 1, scope);
                scope.truncate(saved_len);
                res
            }
            Term::Borrow { target, obs, cont } => {
                let target_e = self.is_erased_proof_term_in_scope(target, env, depth - 1, scope);
                let target_pf = self.is_prop_family_term_in_scope(target, env, scope, 4);
                let target_ty = self
                    .infer_erasure_type_hint(target, env, scope, 6)
                    .map(|u| match u {
                        UnfoldTerm::Borrowed(t) => LocalTy::Borrowed(t),
                        UnfoldTerm::Shared(a) => LocalTy::Shared(a),
                        UnfoldTerm::Owned(t) => LocalTy::Shared(Arc::new(t)),
                    })
                    .unwrap_or(LocalTy::None);
                let saved_len = scope.len();
                scope.push(target_e, target_ty, target_pf);
                let obs_e = self.is_erased_proof_term_in_scope(obs, env, depth - 1, scope);
                let obs_pf = self.is_prop_family_term_in_scope(obs, env, scope, 4);
                let obs_ty = self
                    .infer_erasure_type_hint(obs, env, scope, 6)
                    .and_then(|u| self.shift_bounded_eval(u.as_ref(), -1))
                    .and_then(|t| self.shift_bounded_eval(&t, 1))
                    .map(|t| LocalTy::Shared(Arc::new(t)))
                    .unwrap_or(LocalTy::None);
                scope.push(obs_e, obs_ty, obs_pf);
                let res = self.is_erased_proof_term_in_scope(cont, env, depth - 1, scope);
                scope.truncate(saved_len);
                res
            }
            Term::If {
                then_br, else_br, ..
            } => {
                if self.charge_steps(1).is_err() {
                    return false;
                }
                self.is_erased_proof_term_in_scope(then_br, env, depth - 1, scope)
                    && self.is_erased_proof_term_in_scope(else_br, env, depth - 1, scope)
            }
            Term::Match {
                motive_arity,
                ret_ty,
                arms,
                ..
            } => {
                let ret_e = if *motive_arity == 0 {
                    self.is_erased_type_in_scope(ret_ty, 8, scope, env)
                } else {
                    let saved = scope.len();
                    scope.push_falses(*motive_arity);
                    let r = self.is_prop_type_in_scope(ret_ty, 8, scope, env);
                    scope.truncate(saved);
                    r
                };
                if ret_e
                    || self
                        .lookup_env_val(term, env, scope.len(), 6)
                        .is_some_and(Value::is_erased)
                {
                    return true;
                }
                !arms.is_empty()
                    && arms.iter().all(|a| {
                        if a.field_count > 1024
                            || self.charge_steps((a.field_count / 16).max(1)).is_err()
                        {
                            return false;
                        }
                        let saved_len = scope.len();
                        scope.push_falses(a.field_count);
                        let res =
                            self.is_erased_proof_term_in_scope(&a.body, env, depth - 1, scope);
                        scope.truncate(saved_len);
                        res
                    })
            }
            Term::Global(GlobalKey::Builtin(b)) if is_erased_proof_builtin(*b) => true,
            Term::Global(key) => {
                if let Some(contract) = self.lookup_slot_contract(key) {
                    self.is_erased_type_in_scope(contract, 8, scope, env)
                } else if let GlobalKey::Slot(name) = key {
                    matches!(
                        self.object.slots.get(&SlotPath::from_dotted(name)),
                        Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. })
                    )
                } else {
                    false
                }
            }
            Term::App { .. } => {
                let mut spine: Vec<&Term> = Vec::new();
                let mut h = term;
                let mut hops = 0usize;
                while let Term::App { fun: f, arg } = h {
                    hops += 1;
                    if hops.is_multiple_of(16) && self.charge_steps(1).is_err() {
                        return false;
                    }
                    spine.push(arg);
                    h = f;
                }
                if self.is_erased_proof_term_in_scope(h, env, depth - 1, scope) {
                    return true;
                }
                if let Term::Global(GlobalKey::Builtin(b)) = h
                    && builtin_spec(*b).is_some()
                {
                    return self
                        .infer_erasure_type_hint(term, env, scope, 6)
                        .is_some_and(|ret_ty| {
                            self.is_erased_type_in_scope(ret_ty.as_ref(), 16, scope, env)
                        });
                }
                spine.reverse();
                let Some(head_ty) = self.infer_erasure_type_hint(h, env, scope, 6) else {
                    return false;
                };
                self.app_ret_type_is_erased(head_ty, &spine, scope, env)
            }
            Term::Ctor { data_name, .. } => self.is_prop_data_name(data_name),
            _ => false,
        }
    }

    /// True iff `key` refers to a builtin function or resolved term slot whose contract unfolds to
    /// `Term::Pi` (or whose target layer body transitively resolves to `Lam`/`Rec`,
    /// `R2-S3-05`, `R2-S3-08`, `R3-S3-06`).
    fn is_function_global(&self, key: &GlobalKey) -> bool {
        let mut cur_key = key.clone();
        for _ in 0..16 {
            let (sp, explicit_layer) = match &cur_key {
                GlobalKey::Builtin(b) => {
                    return builtin_spec(*b).is_some() && !is_erased_proof_builtin(*b);
                }
                GlobalKey::Layer { idx, slot } => {
                    (SlotPath::from_dotted(slot), Some(*idx as usize))
                }
                GlobalKey::Slot(name) => (SlotPath::from_dotted(name), None),
                GlobalKey::Prior(_) | GlobalKey::Meta(_) => return false,
            };
            let Some(ResolvedSlot::Term {
                contract, layers, ..
            }) = self.object.slots.get(&sp)
            else {
                return false;
            };
            // `Prop`-returning proof functions are erased proofs, NOT runtime closures (`R4-S3-04`),
            // while `Sort`-returning type functions (`A -> Type u`) stay runnable (`R18-HA-02`, `R18-HB-03`).
            if self.is_erased_type(contract, 16) && !self.is_runnable_type_fn_ty(contract) {
                return false;
            }
            if matches!(
                self.unfold_type_head(contract, 16).as_ref(),
                Term::Pi { .. }
            ) {
                return true;
            }
            let target_layer = match explicit_layer {
                Some(i) => layers.get(i),
                None => layers.last(),
            };
            let Some(l) = target_layer else {
                return false;
            };
            if self.is_erased_type(&l.contract, 16) && !self.is_runnable_type_fn_ty(&l.contract) {
                return false;
            }
            if matches!(
                self.unfold_type_head(&l.contract, 16).as_ref(),
                Term::Pi { .. }
            ) {
                return true;
            }
            match &l.term {
                Term::Lam { .. } | Term::Rec { .. } => return true,
                Term::Global(next) if next != &cur_key => {
                    cur_key = next.clone();
                }
                _ => return false,
            }
        }
        false
    }

    /// Evaluate any closed or locally-scoped `Term` against this object's slots.
    pub fn eval_term(self: &Arc<Self>, term: &Term, env: &[Value]) -> Result<Value, EvalError> {
        self.eval_term_with_flags(term, env, &[], &[])
    }

    pub(crate) fn eval_term_with_flags(
        self: &Arc<Self>,
        term: &Term,
        env: &[Value],
        env_type_flags: &[u8],
        env_ty_hints: &[Option<Arc<Term>>],
    ) -> Result<Value, EvalError> {
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        let mut slots = self.reconstruct_lazy_slots(env, env_type_flags, env_ty_hints);
        let mut task_live = 0usize;
        self.eval_inner(term, &mut slots, 0, &mut task_live)
    }

    fn eval_inner(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        self.charge_steps(1)?;

        match term {
            Term::Sort(Sort::Prop) => Ok(Value::erased_with_flags(false, true, false, false)),
            Term::Sort(Sort::Borrow(_)) => Ok(Value::erased_with_flags(false, true, true, true)),
            Term::Sort(_) => Ok(Value::erased_with_flags(false, true, false, true)),
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::FlatProof(_)
            | Term::DataTy { .. }
            | Term::Refl { .. } => Ok(Value::Erased),
            Term::Eq { .. } | Term::IsFlat(_) => {
                Ok(Value::erased_with_flags(true, true, false, false))
            }
            Term::BorrowTy(elem_ty) => {
                let mut scope = ErasureScope::new();
                let etv = self.is_erased_or_prop_type_in_scope(elem_ty, 8, &mut scope, env, true);
                self.check_step_budget()?;
                Ok(Value::erased_with_flags(false, etv, true, false))
            }
            Term::Pi { .. } => {
                let mut scope = ErasureScope::new();
                let pf = self.is_prop_type_in_scope(term, 8, &mut scope, env);
                let etv = pf
                    || (self.is_erased_type_in_env(term, 8, env)
                        && !self.is_runnable_type_fn_ty_in_env(term, env));
                self.check_step_budget()?;
                Ok(Value::erased_with_flags(pf, etv, false, false))
            }
            Term::ArrayTy { .. } | Term::LazyTy(_) | Term::Sigma { .. } => {
                let mut scope = ErasureScope::new();
                let pf = self.is_prop_type_in_scope(term, 8, &mut scope, env);
                let etv = pf || self.is_erased_type_in_env(term, 8, env);
                self.check_step_budget()?;
                Ok(Value::erased_with_flags(pf, etv, false, false))
            }
            Term::UnitVal => Ok(Value::Unit),
            Term::BoolVal(b) => Ok(Value::Bool(*b)),
            Term::IntVal(k, v) => Ok(Value::Int(*k, k.normalize(*v))),
            Term::StrVal(s) => {
                if s.len() >= 64 {
                    self.charge_steps(s.len() / 64)?;
                }
                Ok(Value::str(s.clone()))
            }
            Term::BytesVal(b) => {
                if b.len() >= 64 {
                    self.charge_steps(b.len() / 64)?;
                }
                Ok(Value::bytes(b.clone()))
            }
            Term::Var(idx) => {
                let pos = db_pos(env.len(), *idx)?;
                match &env[pos] {
                    EnvSlot::Val {
                        val,
                        prop_family,
                        erased_type_val,
                        borrow_type_val,
                        non_prop_sort_val,
                        ..
                    } => {
                        if val.is_erased() {
                            Ok(Value::erased_with_flags(
                                *prop_family,
                                *erased_type_val,
                                *borrow_type_val,
                                *non_prop_sort_val,
                            ))
                        } else {
                            Ok(val.clone())
                        }
                    }
                    EnvSlot::SecondClass { .. }
                    | EnvSlot::PartialBuiltin { .. }
                    | EnvSlot::PartialRec { .. } => Err(EvalError::FirstClassFunctionEscaped),
                }
            }
            Term::Global(key) => match key {
                GlobalKey::Builtin(BuiltinId::DirEmpty) => Ok(Value::dir(Dir::new())),
                GlobalKey::Builtin(b) if is_erased_proof_builtin(*b) => Ok(Value::Erased),
                GlobalKey::Builtin(b) if builtin_spec(*b).is_some() => {
                    Err(EvalError::FirstClassFunctionEscaped)
                }
                GlobalKey::Builtin(_) => Ok(Value::Erased),
                GlobalKey::Layer { .. } => self.eval_global_layer(term, key, env, depth, task_live),
                GlobalKey::Prior(s) => Err(EvalError::UnknownSlot(format!("prior:{s}"))),
                GlobalKey::Meta(m) => Err(EvalError::UnknownSlot(format!("meta:{m}"))),
                GlobalKey::Slot(name) => {
                    self.eval_global_slot_inner(term, key, name, env, depth, task_live)
                }
            },
            Term::Lam { .. } => {
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    Ok(Value::Erased)
                } else {
                    Err(EvalError::FirstClassFunctionEscaped)
                }
            }
            Term::Rec {
                index_params,
                arg_ty,
                ret_ty,
                ..
            } => {
                let mut scope = ErasureScope::new();
                let erased =
                    self.is_rec_ret_erased(index_params, arg_ty, ret_ty, &mut scope, env, 16);
                self.check_step_budget()?;
                if erased {
                    Ok(Value::Erased)
                } else {
                    Err(EvalError::FirstClassFunctionEscaped)
                }
            }
            Term::Let { .. } => self.eval_let_chain(term, env, depth, task_live),
            Term::Pair {
                fst_mult,
                fst,
                snd,
                sigma_ty,
            } => {
                // Unfold parameterized type aliases & erase `Prop`-sorted Sigmas to `Value::Erased`
                // (`H3/BUG-E2`, `R12-S3-L2`, `R2-S3-09`, `R4-S3-04`, `R10-S3-03`)!
                let unfolded_sig = self.unfold_type_head(sigma_ty, 16);
                self.check_step_budget()?;
                if self.is_erased_type_in_env(unfolded_sig.as_ref(), 16, env) {
                    self.check_step_budget()?;
                    return Ok(Value::Erased);
                }
                self.check_step_budget()?;
                let fst_erased = *fst_mult == Usage::Zero
                    || match unfolded_sig.as_ref() {
                        Term::Sigma { fst_ty, .. } => {
                            self.type_is_erased_runtime(fst_ty, env, depth, task_live)?
                        }
                        _ => false,
                    }
                    || self.is_erased_proof_term(fst, env, 8);
                self.check_step_budget()?;
                let v1 = if fst_erased {
                    let (pf, etv, btv, nps) = if *fst_mult != Usage::Zero {
                        let fst_ty_opt = match unfolded_sig.as_ref() {
                            Term::Sigma { fst_ty, .. } => Some(fst_ty.as_ref()),
                            _ => None,
                        };
                        self.eval_dynamic_type_flags(fst_ty_opt, fst, env, depth, task_live)?
                    } else {
                        let pf = self.is_prop_family_term(fst, env);
                        let nps = self.is_non_prop_sort_val_in_env(fst, env);
                        let etv = pf || nps || self.is_erased_type_in_env(fst, 8, env);
                        let btv = self.is_borrow_sort_type_in_env(fst, env);
                        self.check_step_budget()?;
                        (pf, etv, btv, nps)
                    };
                    Value::erased_with_flags(pf, etv, btv, nps)
                } else {
                    self.eval_inner(fst, env, depth + 1, task_live)?
                };
                let snd_ty_inst: Option<Cow<'_, Term>> = match unfolded_sig.as_ref() {
                    Term::Sigma { snd_ty, .. } if is_closed_simple_ty(snd_ty) => {
                        Some(Cow::Borrowed(snd_ty.as_ref()))
                    }
                    Term::Sigma { snd_ty, .. } => {
                        self.subst_top_bounded_eval(snd_ty, fst, 0).map(Cow::Owned)
                    }
                    _ => None,
                };
                // Also evaluate dependent `snd_ty` against `v1`'s runtime `ErasedMeta` flags
                // (`R18-HA-06`) so `Sigma ($T : Type 0) $T` with dynamic `fst` erases `snd` accurately.
                let snd_erased_by_v1 = match unfolded_sig.as_ref() {
                    Term::Sigma { fst_ty, snd_ty, .. } if !is_closed_simple_ty(snd_ty) => {
                        self.pair_snd_erased_by_v1(fst_ty, snd_ty, &v1, env)
                    }
                    _ => false,
                };
                let snd_erased = snd_erased_by_v1
                    || match snd_ty_inst.as_deref() {
                        Some(st) => self.type_is_erased_runtime(st, env, depth, task_live)?,
                        None => false,
                    }
                    || self.is_erased_proof_term(snd, env, 8);
                self.check_step_budget()?;
                let v2 = if snd_erased {
                    let dyn_ty = if snd_erased_by_v1 {
                        None
                    } else {
                        snd_ty_inst.as_deref()
                    };
                    let (pf, etv, btv, nps) =
                        self.eval_dynamic_type_flags(dyn_ty, snd, env, depth, task_live)?;
                    Value::erased_with_flags(pf, etv, btv, nps)
                } else {
                    self.eval_inner(snd, env, depth + 1, task_live)?
                };
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::pair(v1, v2))
            }
            Term::LetPair { pair, body } => {
                let pv = self.eval_inner(pair, env, depth + 1, task_live)?;
                let (v1, v2) = if pv.is_erased() {
                    (Value::Erased, Value::Erased)
                } else if let Some(p) = pv.into_pair() {
                    p
                } else {
                    return Err(EvalError::TypeError("LetPair expected Pair".into()));
                };
                let (s1, s2) = self.let_pair_slots(pair, v1, v2, env);
                self.check_step_budget()?;
                let mut next_env = self.extend_env_metered(env, 2)?;
                next_env.push(s1);
                next_env.push(s2);
                self.eval_inner(body, &mut next_env, depth + 1, task_live)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    let mut scope = ErasureScope::new();
                    let is_prop_proof = self
                        .infer_erasure_type_hint(term, env, &mut scope, 4)
                        .is_some_and(|t| {
                            self.is_prop_type_in_scope(t.as_ref(), 8, &mut scope, env)
                        });
                    self.check_step_budget()?;
                    if is_prop_proof {
                        return Ok(Value::Erased);
                    }
                    let t_pf = self.is_prop_family_term(then_br, env);
                    let t_nps = self.is_non_prop_sort_val_in_env(then_br, env);
                    let t_etv = t_pf || t_nps || self.is_erased_type_in_env(then_br, 8, env);
                    let t_btv = self.is_borrow_sort_type_in_env(then_br, env);
                    let e_pf = self.is_prop_family_term(else_br, env);
                    let e_nps = self.is_non_prop_sort_val_in_env(else_br, env);
                    let e_etv = e_pf || e_nps || self.is_erased_type_in_env(else_br, 8, env);
                    let e_btv = self.is_borrow_sort_type_in_env(else_br, env);
                    self.check_step_budget()?;
                    if (t_pf, t_etv, t_btv, t_nps) == (e_pf, e_etv, e_btv, e_nps)
                        && !is_dynamic_type_term(then_br)
                        && !is_dynamic_type_term(else_br)
                    {
                        return Ok(Value::erased_with_flags(t_pf, t_etv, t_btv, t_nps));
                    }
                }
                let Value::Bool(b) = self.eval_inner(cond, env, depth + 1, task_live)? else {
                    return Err(EvalError::TypeError("If expected Bool".into()));
                };
                if b {
                    self.eval_inner(then_br, env, depth + 1, task_live)
                } else {
                    self.eval_inner(else_br, env, depth + 1, task_live)
                }
            }
            Term::PrimOp {
                op: PrimOp::IntExact(k, aop),
                args,
            } => {
                if args.len() != 3 {
                    return Err(EvalError::TypeError("IntExact expected 3 args".into()));
                }
                let v0 = self.eval_inner(&args[0], env, depth + 1, task_live)?;
                let v1 = self.eval_inner(&args[1], env, depth + 1, task_live)?;
                eval_prim_value(PrimOp::IntExact(*k, *aop), &[v0, v1])
            }
            Term::PrimOp { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_inner(a, env, depth + 1, task_live)?);
                }
                // Charge byte/string allocation growth BEFORE allocating to prevent OOM (`R2-S3-10`, `R3-S3-05`)!
                match (op, vals.as_slice()) {
                    (PrimOp::BytesConcat, [Value::Bytes(a), Value::Bytes(b)]) => {
                        let new_len = a.len().saturating_add(b.len());
                        self.charge_steps(new_len / 64)?;
                    }
                    (PrimOp::StrConcat, [Value::Str(a), Value::Str(b)]) => {
                        let new_len = a.len().saturating_add(b.len());
                        self.charge_steps(new_len / 64)?;
                    }
                    (PrimOp::BytesPushLe(k), [Value::Bytes(b), _]) => {
                        let new_len = b.len().saturating_add(k.byte_len());
                        self.charge_steps(new_len / 64)?;
                    }
                    (
                        PrimOp::BytesSlice,
                        [
                            Value::Bytes(b),
                            Value::Int(IntKind::U64, s),
                            Value::Int(IntKind::U64, len),
                        ],
                    ) => {
                        let start = usize::try_from(*s).unwrap_or(b.len()).min(b.len());
                        let take = usize::try_from(*len)
                            .unwrap_or(b.len())
                            .min(b.len().saturating_sub(start));
                        self.charge_steps(take / 64)?;
                    }
                    (PrimOp::BytesEq, [Value::Bytes(a), Value::Bytes(b)]) => {
                        // Charge O(N) byte scan when distinct equal-length Arcs are compared (`R4-S3-05`).
                        if a.len() == b.len() && !Arc::ptr_eq(a, b) {
                            self.charge_steps(a.len() / 64)?;
                        }
                    }
                    _ => {}
                }
                let out = eval_prim_value(*op, &vals)?;
                if matches!(out, Value::Pair(..)) {
                    self.arena.alloc_symbolic(task_live, 1);
                }
                Ok(out)
            }
            Term::LazyVal(inner) => {
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    return Ok(Value::Erased);
                }
                self.eval_lazy_val(inner, env, task_live)
            }
            Term::Force(expr) => {
                // Only short-circuit `Force` without inspecting the `LazyHandle` when `expr`
                // itself is erased (i.e. `Lazy P` for `P : Prop`), NOT for `Lazy (Type 0)`
                // where forcing recovers `:Prop` vs `:U64` flags (`R17-S3-05`)!
                let expr_erased = self.is_erased_proof_term(expr, env, 8);
                self.check_step_budget()?;
                if expr_erased {
                    return Ok(Value::Erased);
                }
                let lv = self.eval_inner(expr, env, depth + 1, task_live)?;
                if lv.is_erased() {
                    return Ok(lv);
                }
                let Value::Lazy(ref handle) = lv else {
                    return Err(EvalError::TypeError("Force expected Lazy".into()));
                };
                if handle.env_data.len() >= 16 {
                    self.charge_steps(handle.env_data.len() / 16)?;
                }
                let mut slots = self.reconstruct_lazy_slots(
                    &handle.env_data,
                    &handle.env_type_flags,
                    &handle.env_ty_hints,
                );
                self.eval_inner(&handle.expr, &mut slots, depth + 1, task_live)
            }
            Term::Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => {
                if fields.len() >= 8 {
                    self.charge_steps(fields.len() / 8)?;
                }
                let slot_opt = self.object.slots.get(&SlotPath::from_dotted(data_name));
                if matches!(slot_opt, Some(ResolvedSlot::DataDecl { is_prop: true, .. })) {
                    return Ok(Value::Erased);
                }
                let mut vals = Vec::with_capacity(fields.len());
                for (i, f) in fields.iter().enumerate() {
                    let (field_is_zero, field_ty_opt): (bool, Option<Cow<'_, Term>>) =
                        match slot_opt {
                            Some(ResolvedSlot::DataDecl { ctors, .. }) => ctors
                                .get(*ctor_idx)
                                .and_then(|c| c.fields.get(i))
                                .map(|(u, fty)| {
                                    let inst = if *u == Usage::Zero {
                                        None
                                    } else if type_args.is_empty() && i == 0 {
                                        Some(Cow::Borrowed(fty))
                                    } else {
                                        let mut env_vals = Vec::with_capacity(type_args.len() + i);
                                        env_vals.extend_from_slice(type_args);
                                        env_vals.extend_from_slice(&fields[..i]);
                                        self.subst_params_bounded_eval(fty, &env_vals)
                                            .map(Cow::Owned)
                                    };
                                    (*u == Usage::Zero, inst)
                                })
                                .unwrap_or((false, None)),
                            Some(ResolvedSlot::StructDecl { fields: sfs, .. }) => {
                                (false, sfs.get(i).map(|(_, fty)| Cow::Borrowed(fty)))
                            }
                            None if data_name.starts_with('{') => {
                                (false, type_args.get(i).map(Cow::Borrowed))
                            }
                            _ => (false, None),
                        };
                    let erased_field = field_is_zero
                        || match field_ty_opt.as_deref() {
                            Some(fty) => self.type_is_erased_runtime(fty, env, depth, task_live)?,
                            None => false,
                        };
                    self.check_step_budget()?;
                    let erased_val = erased_field || self.is_erased_proof_term(f, env, 8);
                    self.check_step_budget()?;
                    if erased_val {
                        let (pf, etv, btv, nps) = if !field_is_zero {
                            self.eval_dynamic_type_flags(
                                field_ty_opt.as_deref(),
                                f,
                                env,
                                depth,
                                task_live,
                            )?
                        } else {
                            let pf = self.is_prop_family_term(f, env);
                            let nps = self.is_non_prop_sort_val_in_env(f, env);
                            let etv = pf || nps || self.is_erased_type_in_env(f, 8, env);
                            let btv = self.is_borrow_sort_type_in_env(f, env);
                            self.check_step_budget()?;
                            (pf, etv, btv, nps)
                        };
                        vals.push(Value::erased_with_flags(pf, etv, btv, nps));
                    } else {
                        vals.push(self.eval_inner(f, env, depth + 1, task_live)?);
                    }
                }
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::data(data_name.clone(), *ctor_idx, vals))
            }
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                if let Some(short) = self.match_erased_short_circuit(
                    *motive_arity,
                    ret_ty,
                    arms,
                    env,
                    depth,
                    task_live,
                )? {
                    return Ok(short);
                }
                let scrut_val = self.eval_inner(scrutinee, env, depth + 1, task_live)?;
                if scrut_val.is_erased() && arms.len() == 1 {
                    let arm = &arms[0];
                    let mut next_env = self.extend_env_metered(env, arm.field_count)?;
                    for _ in 0..arm.field_count {
                        next_env.push(EnvSlot::val(Value::Erased));
                    }
                    return self.eval_inner(&arm.body, &mut next_env, depth + 1, task_live);
                }
                let Some((data_name, ctor_idx, fields)) = scrut_val.into_data() else {
                    return Err(EvalError::TypeError("Match expected inductive Data".into()));
                };
                let match_overhead = (arms.len() / 16).saturating_add(fields.len() / 16);
                if match_overhead > 0 {
                    self.charge_steps(match_overhead)?;
                }
                let arm = arms
                    .iter()
                    .find(|a| a.ctor_idx == ctor_idx)
                    .ok_or_else(|| {
                        EvalError::TypeError(format!("missing arm for ctor {ctor_idx}"))
                    })?;
                let field_slots =
                    self.match_field_slots(scrutinee, &data_name, ctor_idx, fields, env);
                self.check_step_budget()?;
                let mut next_env = self.extend_env_metered(env, field_slots.len())?;
                next_env.extend(field_slots);
                self.eval_inner(&arm.body, &mut next_env, depth + 1, task_live)
            }
            Term::Borrow { target, obs, cont } => {
                let (target_slot, obs_slot) =
                    self.eval_borrow_slots(target, obs, env, depth, task_live)?;
                // Push restored `target_slot` as non-linear (`linear: false`) so copyable borrowed
                // Arrays legally reused multiple times in `cont` are never wiped (`R2-S3-02`, `R10-S3-05`)!
                let mut cont_env = self.extend_env_metered(env, 2)?;
                cont_env.push(target_slot);
                cont_env.push(obs_slot);
                self.eval_inner(cont, &mut cont_env, depth + 1, task_live)
            }
            Term::TryAlt { primary, fallback } => {
                let mark = *task_live;
                // Clone `env` for `primary` so linear `take_array_arg` moves NEVER wipe caller `env`
                // before `fallback` runs and `Arc::make_mut` stays copy-on-write (`R2-S3-01`)!
                let mut primary_env = self.clone_env_metered(env)?;
                let p = self.eval_inner(primary, &mut primary_env, depth + 1, task_live)?;
                if let Value::Pair(ref ab) = p
                    && matches!(ab.0, Value::Bool(true))
                {
                    return Ok(p);
                }
                self.arena.rewind(task_live, mark);
                self.eval_inner(fallback, env, depth + 1, task_live)
            }
            Term::App { .. } => self.eval_app_spine(term, env, depth, task_live),
        }
    }

    /// Shared out-of-line helper for all 3 `Term::Borrow` evaluators (`eval_inner`, `eval_to_slot`,
    /// `apply_callable_to_slot`) keeping stack frames small and using runtime-aware
    /// `type_is_erased_runtime` for both `target` and `obs` (`R20-HB-03`).
    #[inline(never)]
    fn eval_borrow_slots(
        self: &Arc<Self>,
        target: &Term,
        obs: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(EnvSlot, EnvSlot), EvalError> {
        let target_slot = match self.eval_to_slot(target, env, Usage::Many, depth + 1, task_live) {
            Ok(s) => s,
            Err(EvalError::AbstractSlot(slot_name)) => {
                let mut scope = ErasureScope::new();
                let tgt_erased = self
                    .infer_erasure_type_hint(target, env, &mut scope, 6)
                    .is_some_and(|ty| {
                        self.type_is_erased_runtime(ty.as_ref(), env, depth, task_live)
                            .unwrap_or(false)
                    });
                if tgt_erased {
                    let (pf, etv, btv, nps) =
                        self.eval_dynamic_type_flags(None, target, env, depth, task_live)?;
                    EnvSlot::erased_full(pf, etv, btv, nps)
                } else {
                    return Err(EvalError::AbstractSlot(slot_name));
                }
            }
            Err(e) => return Err(e),
        };
        let target_slot = self.attach_binding_ty_hint(target_slot, None, target, env)?;
        let mut obs_env = self.extend_env_metered(env, 1)?;
        obs_env.push(target_slot.clone());
        let mut obs_erased = self.is_erased_proof_term(obs, &obs_env, 8);
        self.check_step_budget()?;
        if !obs_erased {
            let mut scope = ErasureScope::new();
            if let Some(obs_ty) = self.infer_erasure_type_hint(obs, &obs_env, &mut scope, 6)
                && is_dynamic_type_term(obs_ty.as_ref())
                && self.type_is_erased_runtime(obs_ty.as_ref(), &obs_env, depth, task_live)?
            {
                obs_erased = true;
            }
        }
        let obs_slot = if obs_erased {
            let (obs_pf, obs_etv, obs_btv, obs_nps) =
                self.eval_dynamic_type_flags(None, obs, &obs_env, depth, task_live)?;
            EnvSlot::erased_full(obs_pf, obs_etv, obs_btv, obs_nps)
        } else {
            let obs_val = self.eval_inner(obs, &mut obs_env, depth + 1, task_live)?;
            if obs_val.is_erased() {
                let (ov_pf, ov_etv, ov_btv, ov_nps) = obs_val.erased_flags();
                let obs_pf = ov_pf || self.is_prop_family_term(obs, &obs_env);
                let obs_nps = ov_nps || self.is_non_prop_sort_val_in_env(obs, &obs_env);
                let obs_etv =
                    ov_etv || obs_pf || obs_nps || self.is_erased_type_in_env(obs, 8, &obs_env);
                let obs_btv = ov_btv || self.is_borrow_sort_type_in_env(obs, &obs_env);
                self.check_step_budget()?;
                EnvSlot::erased_full(obs_pf, obs_etv, obs_btv, obs_nps)
            } else {
                let th = self.infer_small_closed_ty(obs, &obs_env);
                self.check_step_budget()?;
                EnvSlot::val(obs_val).with_ty_hint(th)
            }
        };
        Ok((target_slot, obs_slot))
    }

    #[inline(never)]
    fn eval_let_chain(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        // Iterate flat `Term::Let` spines in `O(1)` stack and `O(1)` amortized env push
        // (fixes stack overflow & `O(N^2)` env copying on `MAX_LET_CHAIN`, `R6-S3-01/02/L3`)!
        let mut next_env = self.extend_env_metered(env, 8)?;
        let mut cur = term;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            self.charge_steps(1)?;
            let erased = *mult == Usage::Zero
                || (self.type_is_erased_runtime(ty, &next_env, depth, task_live)?
                    && !self.is_runnable_type_fn_ty_in_env(ty, &next_env));
            self.check_step_budget()?;
            let slot = if erased {
                let (is_pf, is_etv, is_btv, is_nps) = if *mult != Usage::Zero {
                    self.eval_dynamic_type_flags(Some(ty), val, &next_env, depth, task_live)?
                } else {
                    let empty = ErasureScope::new();
                    let is_pf = self.is_prop_family_binder_in_scope(ty, &empty, &next_env, 8)
                        || self.is_prop_family_term(val, &next_env);
                    let is_nps = self.is_non_prop_sort_val_in_env(val, &next_env);
                    let is_etv = is_pf || is_nps || self.is_erased_type_in_env(val, 8, &next_env);
                    let is_btv = matches!(
                        self.unfold_type_head(ty, 8).as_ref(),
                        Term::Sort(Sort::Borrow(_))
                    ) || self.is_borrow_sort_type_in_env(val, &next_env);
                    self.check_step_budget()?;
                    (is_pf, is_etv, is_btv, is_nps)
                };
                EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps)
                    .with_ty_hint(project_small_closed_ty_hint(ty))
            } else {
                let eff_mult =
                    if *mult == Usage::One && self.check_linear_single_use(ty, body, 0, 0)? {
                        Usage::One
                    } else {
                        Usage::Many
                    };
                let raw = self.eval_to_slot(val, &mut next_env, eff_mult, depth + 1, task_live)?;
                self.attach_binding_ty_hint(raw, Some(ty), val, &next_env)?
            };
            next_env.push(slot);
            cur = body;
        }
        self.eval_inner(cur, &mut next_env, depth + 1, task_live)
    }

    #[inline(never)]
    fn eval_lazy_val(
        self: &Arc<Self>,
        inner: &Term,
        env: &[EnvSlot],
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        // Meter `inner` AST weight (1 step per 16 weighted nodes) AND collect syntactic free
        // variables referencing `env` so dependent type annotations retain tag/record/data values
        // across `LazyVal`/`Force` without spurious `FirstClassFunctionEscaped` (`R7-S3-01`, `R8-S3-01`, `R13-S3-05`).
        let (_, syntactic_free_vars) =
            self.charge_term_weight_and_free_vars(inner, 16, env.len())?;
        let has_any_free_var = !syntactic_free_vars.is_empty();
        // Canonicalize wholly-erased `LazyVal` bodies WITHOUT collapsing non-erased `Type 0`
        // values (like `:U64` or `(id_ty :U64)`) to `Term::prop()` AND without cloning large
        // non-erased `App` return types (`R8-S3-01`, `R8-S3-03c`, `R17-S3-05`)!
        let wholly_erased = self.is_erased_proof_term(inner, env, 8);
        self.check_step_budget()?;
        if wholly_erased {
            let mut lazy_scope = ErasureScope::new();
            let is_prop_proof = matches!(inner, Term::Refl { .. } | Term::FlatProof(_))
                || self
                    .infer_erasure_type_hint(inner, env, &mut lazy_scope, 6)
                    .is_some_and(|t| {
                        self.is_prop_type_in_scope(t.as_ref(), 8, &mut lazy_scope, env)
                    });
            self.check_step_budget()?;
            if is_prop_proof {
                self.arena.alloc_symbolic(task_live, 1);
                return Ok(Value::lazy(LazyHandle {
                    root_spec: Some(self.object.root_spec.clone()),
                    slot: None,
                    expr: Term::refl(Term::UnitTy, Term::UnitVal),
                    env_data: Vec::new(),
                    env_type_flags: Vec::new(),
                    env_ty_hints: Vec::new(),
                }));
            }
            let is_dynamic_type_expr = is_dynamic_type_term(inner);
            if !is_dynamic_type_expr {
                let pf = self.is_prop_family_term(inner, env);
                let nps = self.is_non_prop_sort_val_in_env(inner, env);
                let etv = pf || nps || self.is_erased_type_in_env(inner, 8, env);
                let btv = self.is_borrow_sort_type_in_env(inner, env);
                self.check_step_budget()?;
                let canon_expr = if btv && nps {
                    Term::Sort(Sort::Borrow(0))
                } else if nps {
                    Term::type_u(0)
                } else if btv && etv {
                    Term::borrow_ty(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal))
                } else if btv {
                    Term::borrow_ty(Term::UnitTy)
                } else if pf {
                    Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal)
                } else if etv {
                    Term::prop()
                } else {
                    Term::UnitTy
                };
                self.arena.alloc_symbolic(task_live, 1);
                return Ok(Value::lazy(LazyHandle {
                    root_spec: Some(self.object.root_spec.clone()),
                    slot: None,
                    expr: canon_expr,
                    env_data: Vec::new(),
                    env_type_flags: Vec::new(),
                    env_ty_hints: Vec::new(),
                }));
            }
        }
        let used_vars = self.collect_runtime_free_vars(inner, env)?;
        let mut any_used = false;
        for (pos, s) in env.iter().enumerate() {
            let db_idx = env.len() - 1 - pos;
            if used_vars.contains(&db_idx) {
                if matches!(
                    s,
                    EnvSlot::SecondClass { .. }
                        | EnvSlot::PartialBuiltin { .. }
                        | EnvSlot::PartialRec { .. }
                ) {
                    return Err(EvalError::FirstClassFunctionEscaped);
                }
                any_used = true;
            }
        }
        // Retain an `env.len()`-sized frame (with `Value::Erased` placeholders for non-runtime vars,
        // while keeping `Bool`/`Data`/`Record`/`Pair`/`Lazy` slots syntactically referenced in
        // dependent type annotations) AND per-slot `env_type_flags`/`env_ty_hints` (`R8-S3-01`, `R12-S3-04`, `R13-S3-05`)!
        let (env_data, env_type_flags, env_ty_hints) = if any_used || has_any_free_var {
            self.charge_steps((env.len() / 4).max(1))?;
            let mut out = Vec::with_capacity(env.len());
            let mut flags = Vec::with_capacity(env.len());
            let mut hints = Vec::with_capacity(env.len());
            let mut any_flag = false;
            let mut any_hint = false;
            for (pos, s) in env.iter().enumerate() {
                let db_idx = env.len() - 1 - pos;
                match s {
                    EnvSlot::Val { val, .. }
                        if used_vars.contains(&db_idx)
                            || (syntactic_free_vars.contains(&db_idx)
                                && matches!(
                                    val,
                                    Value::Bool(_)
                                        | Value::Int(_, _)
                                        | Value::Unit
                                        | Value::Str(_)
                                        | Value::Bytes(_)
                                        | Value::Data { .. }
                                        | Value::Pair(_)
                                        | Value::Lazy(_)
                                        | Value::Array(_)
                                        | Value::Blob(_)
                                        | Value::Dir(_)
                                )) =>
                    {
                        out.push(val.clone())
                    }
                    _ => out.push(Value::Erased),
                }
                let f = s.type_flags();
                if f != 0 {
                    any_flag = true;
                }
                flags.push(f);
                let h = s.ty_hint().map(Arc::clone);
                if h.is_some() {
                    any_hint = true;
                }
                hints.push(h);
            }
            if !any_flag {
                flags.clear();
            }
            if !any_hint {
                hints.clear();
            }
            (out, flags, hints)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        self.arena.alloc_symbolic(task_live, 1);
        Ok(Value::lazy(LazyHandle {
            root_spec: Some(self.object.root_spec.clone()),
            slot: None,
            expr: inner.clone(),
            env_data,
            env_type_flags,
            env_ty_hints,
        }))
    }

    #[inline(never)]
    fn eval_to_slot_let_chain(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        let erased = self.is_erased_proof_term(term, env, 8);
        self.check_step_budget()?;
        if erased {
            let mut scope = ErasureScope::new();
            let is_prop_proof = self
                .infer_erasure_type_hint(term, env, &mut scope, 4)
                .is_some_and(|t| self.is_prop_type_in_scope(t.as_ref(), 8, &mut scope, env));
            self.check_step_budget()?;
            if is_prop_proof {
                let slot = self.erased_slot_for_term(term, env);
                self.check_step_budget()?;
                return Ok(slot);
            }
        }
        let mut next_env = self.extend_env_metered(env, 8)?;
        let mut cur = term;
        while let Term::Let {
            mult: lm,
            ty,
            val,
            body,
        } = cur
        {
            self.charge_steps(1)?;
            let erased = *lm == Usage::Zero
                || (self.type_is_erased_runtime(ty, &next_env, depth, task_live)?
                    && !self.is_runnable_type_fn_ty_in_env(ty, &next_env));
            self.check_step_budget()?;
            let slot = if erased {
                let (is_pf, is_etv, is_btv, is_nps) = if *lm != Usage::Zero {
                    self.eval_dynamic_type_flags(Some(ty), val, &next_env, depth, task_live)?
                } else {
                    let empty = ErasureScope::new();
                    let is_pf = self.is_prop_family_binder_in_scope(ty, &empty, &next_env, 8)
                        || self.is_prop_family_term(val, &next_env);
                    let is_nps = self.is_non_prop_sort_val_in_env(val, &next_env);
                    let is_etv = is_pf || is_nps || self.is_erased_type_in_env(val, 8, &next_env);
                    let is_btv = matches!(
                        self.unfold_type_head(ty, 8).as_ref(),
                        Term::Sort(Sort::Borrow(_))
                    ) || self.is_borrow_sort_type_in_env(val, &next_env);
                    self.check_step_budget()?;
                    (is_pf, is_etv, is_btv, is_nps)
                };
                EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps)
                    .with_ty_hint(project_small_closed_ty_hint(ty))
            } else {
                let eff_lm = if *lm == Usage::One && self.check_linear_single_use(ty, body, 0, 0)? {
                    Usage::One
                } else {
                    Usage::Many
                };
                let raw = self.eval_to_slot(val, &mut next_env, eff_lm, depth + 1, task_live)?;
                self.attach_binding_ty_hint(raw, Some(ty), val, &next_env)?
            };
            next_env.push(slot);
            cur = body;
        }
        self.eval_to_slot(cur, &mut next_env, mult, depth + 1, task_live)
    }

    /// Non-speculative reducer turning any `Term` into an `EnvSlot` (`Val`, `SecondClass`, or
    /// `PartialBuiltin`) WITHOUT speculative `eval_inner` mutation or double-evaluation (`R2-S3-03`)!
    fn eval_to_slot(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        match term {
            Term::Lam { .. } => {
                let erased = self.is_erased_proof_term(term, env, 8)
                    && !self.is_runnable_type_fn_term(term, env);
                self.check_step_budget()?;
                if erased {
                    let slot = self.erased_slot_for_term(term, env);
                    self.check_step_budget()?;
                    return Ok(slot);
                }
                Ok(EnvSlot::SecondClass {
                    term: self.clone_term_metered_arc(term)?,
                    env: self.snapshot_env(env)?,
                    ty_hint: None,
                })
            }
            Term::Rec {
                index_params,
                arg_ty,
                ret_ty,
                ..
            } => {
                let mut scope = ErasureScope::new();
                let erased =
                    self.is_rec_ret_erased(index_params, arg_ty, ret_ty, &mut scope, env, 16)
                        && !self.is_runnable_type_fn_term(term, env);
                self.check_step_budget()?;
                if erased {
                    let slot = self.erased_slot_for_term(term, env);
                    self.check_step_budget()?;
                    return Ok(slot);
                }
                Ok(EnvSlot::SecondClass {
                    term: self.clone_term_metered_arc(term)?,
                    env: self.snapshot_env(env)?,
                    ty_hint: None,
                })
            }
            Term::Var(idx) => {
                let pos = db_pos(env.len(), *idx)?;
                match &mut env[pos] {
                    EnvSlot::Val {
                        val,
                        linear,
                        prop_family,
                        erased_type_val,
                        borrow_type_val,
                        non_prop_sort_val,
                        ty_hint,
                    } => {
                        let pf = *prop_family;
                        let etv = *erased_type_val;
                        let btv = *borrow_type_val;
                        let nps = *non_prop_sort_val;
                        let th = ty_hint.clone();
                        // Move linear `Usage::One` CoW buffers (`Array`/`Dir`) in `O(1)` ONLY when
                        // the binding site verified single runtime use (`linear == true`, `R2-S3-11`,
                        // `R3-S3-01`, `R16-HB-01`); keep `Data`/`Pair` intact so `Usage::Zero`
                        // dependent type annotations can still inspect them via `eval_env_val`!
                        if mult == Usage::One
                            && *linear
                            && matches!(val, Value::Array(_) | Value::Dir(_))
                        {
                            let moved = std::mem::replace(val, Value::Erased);
                            Ok(EnvSlot::val_full(moved, true, pf, etv, btv, nps, th))
                        } else {
                            Ok(EnvSlot::val_full(
                                val.clone(),
                                mult == Usage::One,
                                pf,
                                etv,
                                btv,
                                nps,
                                th,
                            ))
                        }
                    }
                    sc => Ok(sc.clone()),
                }
            }
            Term::Global(key) => {
                if let GlobalKey::Builtin(b) = key {
                    if *b == BuiltinId::DirEmpty {
                        return Ok(EnvSlot::with_mult(mult, Value::dir(Dir::new())));
                    }
                    if is_erased_proof_builtin(*b) {
                        return Ok(EnvSlot::val(Value::Erased));
                    }
                    if builtin_spec(*b).is_some() {
                        return Ok(EnvSlot::PartialBuiltin {
                            builtin: *b,
                            args: Vec::new(),
                        });
                    }
                    // Remaining builtins (`Dir`, `Blob`, `Cursor`, `Obligation`) are runtime type
                    // constructors (NOT erased `Prop`/type-of-erased-values, `R15-S3-01`)!
                    return Ok(EnvSlot::erased_full(false, false, false, false));
                }
                if self.is_function_global(key)
                    && self
                        .lookup_slot_contract(key)
                        .is_some_and(|c| self.is_runnable_type_fn_ty(c))
                {
                    return Ok(EnvSlot::SecondClass {
                        term: Arc::new(term.clone()),
                        env: Arc::from([]),
                        ty_hint: self
                            .lookup_slot_contract(key)
                            .and_then(project_small_closed_ty_hint),
                    });
                }
                let is_sort_global = self.is_concrete_sort_global(key);
                if !is_sort_global {
                    let erased = self.is_erased_proof_term(term, env, 8);
                    self.check_step_budget()?;
                    if erased {
                        let s = self.erased_slot_for_term(term, env);
                        self.check_step_budget()?;
                        return Ok(s);
                    }
                    if let Some(c) = self.lookup_slot_contract(key)
                        && is_dynamic_type_term(c)
                        && !self.is_runnable_type_fn_ty(c)
                    {
                        let (c_etv, c_nps) =
                            self.type_erased_and_sort_runtime(c, &[], depth + 1, task_live)?;
                        if c_etv && !c_nps {
                            let s = self.erased_slot_for_term(term, env);
                            self.check_step_budget()?;
                            return Ok(s);
                        }
                    }
                }
                let is_fn = self.is_function_global(key);
                self.check_step_budget()?;
                if is_fn {
                    return Ok(EnvSlot::SecondClass {
                        term: Arc::new(term.clone()),
                        env: Arc::from([]),
                        ty_hint: self
                            .lookup_slot_contract(key)
                            .and_then(project_small_closed_ty_hint),
                    });
                }
                let th = self
                    .lookup_slot_contract(key)
                    .and_then(project_small_closed_ty_hint);
                let val = self.eval_inner(term, env, depth + 1, task_live)?;
                if val.is_erased() {
                    let (v_pf, v_etv, v_btv, v_nps) = val.erased_flags();
                    Ok(EnvSlot::erased_full(v_pf, v_etv, v_btv, v_nps).with_ty_hint(th))
                } else {
                    Ok(EnvSlot::with_mult(mult, val).with_ty_hint(th))
                }
            }
            Term::Let { .. } => self.eval_to_slot_let_chain(term, env, mult, depth, task_live),
            Term::LetPair { pair, body } => {
                self.charge_steps(1)?;
                let pv = self.eval_inner(pair, env, depth + 1, task_live)?;
                let (v1, v2) = if pv.is_erased() {
                    (Value::Erased, Value::Erased)
                } else if let Some(p) = pv.into_pair() {
                    p
                } else {
                    return Err(EvalError::TypeError("LetPair expected Pair".into()));
                };
                let (s1, s2) = self.let_pair_slots(pair, v1, v2, env);
                self.check_step_budget()?;
                let mut next_env = self.extend_env_metered(env, 2)?;
                next_env.push(s1);
                next_env.push(s2);
                self.eval_to_slot(body, &mut next_env, mult, depth + 1, task_live)
            }
            Term::Borrow { target, obs, cont } => {
                self.charge_steps(1)?;
                let (target_slot, obs_slot) =
                    self.eval_borrow_slots(target, obs, env, depth, task_live)?;
                let mut cont_env = self.extend_env_metered(env, 2)?;
                cont_env.push(target_slot);
                cont_env.push(obs_slot);
                self.eval_to_slot(cont, &mut cont_env, mult, depth + 1, task_live)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                self.charge_steps(1)?;
                let erased = self.is_erased_proof_term(term, env, 8)
                    && !self.is_runnable_type_fn_term(term, env);
                self.check_step_budget()?;
                if erased {
                    let (pf, etv, btv, nps) =
                        self.eval_dynamic_type_flags(None, term, env, depth, task_live)?;
                    return Ok(EnvSlot::erased_full(pf, etv, btv, nps));
                }
                let Value::Bool(b) = self.eval_inner(cond, env, depth + 1, task_live)? else {
                    return Err(EvalError::TypeError("If expected Bool".into()));
                };
                if b {
                    self.eval_to_slot(then_br, env, mult, depth + 1, task_live)
                } else {
                    self.eval_to_slot(else_br, env, mult, depth + 1, task_live)
                }
            }
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                self.charge_steps(1)?;
                let ret_erased = if *motive_arity == 0 {
                    self.type_is_erased_runtime(ret_ty, env, depth, task_live)?
                        && !self.is_runnable_type_fn_ty_in_env(ret_ty, env)
                } else {
                    let mut mscope = ErasureScope::new();
                    mscope.push_falses(*motive_arity);
                    self.is_prop_type_in_scope(ret_ty, 16, &mut mscope, env)
                };
                self.check_step_budget()?;
                if ret_erased {
                    let (pf, etv, btv, nps) = if *motive_arity == 0 {
                        self.eval_dynamic_type_flags(Some(ret_ty), term, env, depth, task_live)?
                    } else {
                        (false, true, false, false)
                    };
                    return Ok(EnvSlot::erased_full(pf, etv, btv, nps));
                }
                let scrut_val = self.eval_inner(scrutinee, env, depth + 1, task_live)?;
                if scrut_val.is_erased() && arms.len() == 1 {
                    let arm = &arms[0];
                    let mut next_env = self.extend_env_metered(env, arm.field_count)?;
                    for _ in 0..arm.field_count {
                        next_env.push(EnvSlot::val(Value::Erased));
                    }
                    return self.eval_to_slot(&arm.body, &mut next_env, mult, depth + 1, task_live);
                }
                let Some((data_name, ctor_idx, fields)) = scrut_val.into_data() else {
                    return Err(EvalError::TypeError("Match expected inductive Data".into()));
                };
                let match_overhead = (arms.len() / 16).saturating_add(fields.len() / 16);
                if match_overhead > 0 {
                    self.charge_steps(match_overhead)?;
                }
                let arm = arms
                    .iter()
                    .find(|a| a.ctor_idx == ctor_idx)
                    .ok_or_else(|| {
                        EvalError::TypeError(format!("missing arm for ctor {ctor_idx}"))
                    })?;
                let field_slots =
                    self.match_field_slots(scrutinee, &data_name, ctor_idx, fields, env);
                self.check_step_budget()?;
                let mut next_env = self.extend_env_metered(env, field_slots.len())?;
                next_env.extend(field_slots);
                self.eval_to_slot(&arm.body, &mut next_env, mult, depth + 1, task_live)
            }
            Term::App { .. } => self.eval_app_spine_to_slot(term, env, mult, depth, task_live),
            _ => {
                let val = self.eval_inner(term, env, depth + 1, task_live)?;
                if val.is_erased() {
                    let (v_pf, v_etv, v_btv, v_nps) = val.erased_flags();
                    let pf = v_pf || self.is_prop_family_term(term, env);
                    let nps = v_nps || self.is_non_prop_sort_val_in_env(term, env);
                    let etv = v_etv || pf || nps || self.is_erased_type_in_env(term, 8, env);
                    let btv = v_btv || self.is_borrow_sort_type_in_env(term, env);
                    self.check_step_budget()?;
                    Ok(EnvSlot::erased_full(pf, etv, btv, nps))
                } else {
                    Ok(EnvSlot::with_mult(mult, val))
                }
            }
        }
    }

    /// Resolve one `PendingArg` into an `EnvSlot` at parameter multiplicity `mult` (skipping `Usage::Zero`!).
    fn force_pending_arg(
        self: &Arc<Self>,
        arg: PendingArg,
        mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        if mult == Usage::Zero {
            return Ok(EnvSlot::val(Value::Erased));
        }
        match arg {
            PendingArg::Uneval { term, env } => {
                let mut owned = self.clone_env_metered(&env)?;
                self.eval_to_slot(&term, &mut owned, mult, depth + 1, task_live)
            }
            PendingArg::Slot(slot) => Ok(match slot {
                EnvSlot::Val {
                    val,
                    prop_family,
                    erased_type_val,
                    borrow_type_val,
                    non_prop_sort_val,
                    ty_hint,
                    ..
                } => EnvSlot::val_full(
                    val,
                    mult == Usage::One,
                    prop_family,
                    erased_type_val,
                    borrow_type_val,
                    non_prop_sort_val,
                    ty_hint,
                ),
                sc => sc,
            }),
        }
    }

    fn force_pending_val(
        self: &Arc<Self>,
        arg: PendingArg,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.force_pending_arg(arg, Usage::Many, depth, task_live)?
            .into_value()
    }

    /// Collect a curried application spine `head arg_0 arg_1 ... arg_k` and dispatch
    /// directly to second-class builtins, lambdas, structural `Rec`, local second-class params,
    /// conditional/alias heads, or object methods with ZERO escaping heap closures!
    fn eval_app_spine(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.eval_app_spine_to_slot(term, env, Usage::Many, depth, task_live)?
            .into_value()
    }

    /// Unified application spine dispatcher shared by `eval_app_spine` and `eval_to_slot`
    /// so `for_range_lin` / `let` helper chains preserve `O(1)` in-place linear moves (`R2-S3-11`, `R3-S3-Low1`).
    fn eval_app_spine_to_slot(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        res_mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        // Erase applied `Prop` proofs immediately before resolving abstract heads (`R4-S3-04`, `R13-S3-04`),
        // while allowing concrete `Sort`-returning type functions (like `choose_ty ($f ())`) to
        // execute and produce exact runtime `ErasedMeta` flags (`R17-S3-05`, `R17-S3-06`)!
        let mut erased = self.is_erased_proof_term(term, env, 8);
        self.check_step_budget()?;
        let mut h_check = term;
        while let Term::App { fun, .. } = h_check {
            h_check = fun;
        }
        let head_unrunnable = match h_check {
            Term::Global(GlobalKey::Builtin(b)) => {
                is_erased_proof_builtin(*b) || builtin_spec(*b).is_none()
            }
            Term::Global(k) => self.resolve_global_eval_term(k).is_err(),
            Term::Var(idx) => db_pos(env.len(), *idx).is_ok_and(|pos| match &env[pos] {
                EnvSlot::Val {
                    val: Value::Erased, ..
                } => true,
                EnvSlot::SecondClass { term: sc_t, .. } => matches!(
                    sc_t.as_ref(),
                    Term::Global(k) if self.resolve_global_eval_term(k).is_err()
                ),
                _ => false,
            }),
            _ => false,
        };
        if !erased && head_unrunnable {
            let mut scope = ErasureScope::new();
            if let Some(rty) = self.infer_erasure_type_hint(term, env, &mut scope, 6)
                && is_dynamic_type_term(rty.as_ref())
                && self.type_is_erased_runtime(rty.as_ref(), env, depth, task_live)?
            {
                erased = true;
            }
        }
        if erased {
            let mut scope = ErasureScope::new();
            let is_prop_val = self
                .infer_erasure_type_hint(term, env, &mut scope, 4)
                .is_some_and(|t| self.is_prop_type_in_scope(t.as_ref(), 8, &mut scope, env));
            self.check_step_budget()?;
            if is_prop_val || head_unrunnable {
                let slot = self.erased_slot_for_term(term, env);
                self.check_step_budget()?;
                return Ok(slot);
            }
        }
        let mut spine: Vec<&Term> = Vec::new();
        let mut head = term;
        while let Term::App { fun, arg } = head {
            spine.push(arg);
            head = fun;
        }
        spine.reverse();

        if let Term::Global(GlobalKey::Builtin(b)) = head
            && let Some((arity, erased_mask)) = builtin_spec(*b)
        {
            if *b == BuiltinId::EqSubst && spine.len() == arity {
                // Route saturated `EqSubst` through `eval_to_slot` so transported second-class
                // callables, linear values, and type hints stay intact (`H3/BUG-E4`).
                return self.eval_to_slot(spine[5], env, res_mult, depth + 1, task_live);
            }
            if *b == BuiltinId::QuotMk && spine.len() == arity {
                // Zero-cost identity erasure for `Quot.mk A r a -> a`.
                return self.eval_to_slot(spine[2], env, res_mult, depth + 1, task_live);
            }
            if spine.len() == arity
                && let Some(res) = self.try_eval_builtin(*b, &spine, env, depth, task_live)?
            {
                return Ok(EnvSlot::with_mult(res_mult, res));
            }
            if spine.len() < arity {
                let mut saved = Vec::with_capacity(spine.len());
                let env_snap = if *b == BuiltinId::ParPair {
                    Some(self.snapshot_env(env)?)
                } else {
                    None
                };
                for (i, a) in spine.iter().enumerate() {
                    if i < 32 && (erased_mask & (1u32 << i)) != 0 {
                        saved.push(PendingArg::Slot(EnvSlot::val(Value::Erased)));
                    } else if let Some(ref snap) = env_snap {
                        saved.push(PendingArg::Uneval {
                            term: self.clone_term_metered_arc(a)?,
                            env: Arc::clone(snap),
                        });
                    } else {
                        saved.push(PendingArg::Slot(self.eval_to_slot(
                            a,
                            env,
                            Usage::Many,
                            depth + 1,
                            task_live,
                        )?));
                    }
                }
                return Ok(EnvSlot::PartialBuiltin {
                    builtin: *b,
                    args: saved,
                });
            }
            // Over-applied builtin: dispatch via `eval_builtin_pending_to_slot`.
            let snap = self.snapshot_env(env)?;
            let mut pargs: VecDeque<PendingArg> = VecDeque::with_capacity(spine.len());
            for a in spine {
                pargs.push_back(PendingArg::Uneval {
                    term: self.clone_term_metered_arc(a)?,
                    env: Arc::clone(&snap),
                });
            }
            return self.eval_builtin_pending_to_slot(*b, pargs, res_mult, depth + 1, task_live);
        }

        // Fast linear-move path for direct closed `Global` / `Lam` / `Rec` calls so `env` is not
        // cloned before moving a `Usage::One` argument (`R2-S3-11`, `R3-S3-Low1`, `R7-S3-01`)!
        let mut root_opt: Option<Arc<Term>> = None;
        let mut start_env: Vec<EnvSlot> = Vec::new();
        match head {
            Term::Global(key) => match self.resolve_global_eval_term(key) {
                Ok(arc) => {
                    root_opt = Some(arc);
                }
                Err(e @ EvalError::StepBudgetExhausted(_)) => return Err(e),
                Err(_) => {}
            },
            Term::Var(idx) => {
                let pos = db_pos(env.len(), *idx)?;
                match env[pos].clone() {
                    EnvSlot::SecondClass {
                        term: sc_t,
                        env: sc_e,
                        ..
                    } => {
                        start_env = self.clone_env_metered(&sc_e)?;
                        root_opt = Some(sc_t);
                    }
                    EnvSlot::PartialBuiltin { builtin, mut args } => {
                        let snap = self.snapshot_env(env)?;
                        for a in spine {
                            args.push(PendingArg::Uneval {
                                term: self.clone_term_metered_arc(a)?,
                                env: Arc::clone(&snap),
                            });
                        }
                        return self.eval_builtin_pending_to_slot(
                            builtin,
                            args.into(),
                            res_mult,
                            depth + 1,
                            task_live,
                        );
                    }
                    EnvSlot::PartialRec {
                        term: rec_t,
                        env: rec_e,
                        mut applied,
                    } => {
                        let snap = self.snapshot_env(env)?;
                        for a in spine {
                            applied.push(PendingArg::Uneval {
                                term: self.clone_term_metered_arc(a)?,
                                env: Arc::clone(&snap),
                            });
                        }
                        return self.apply_callable_to_slot(
                            CallableRoot::Shared(rec_t),
                            self.clone_env_metered(&rec_e)?,
                            applied.into(),
                            res_mult,
                            depth + 1,
                            task_live,
                        );
                    }
                    EnvSlot::Val {
                        val: Value::Erased,
                        prop_family,
                        borrow_type_val,
                        ..
                    } => {
                        // Applying an erased `Prop`/proof function preserves `prop_family` (`R5-S3-07`, `R13-S3-04`)!
                        return Ok(EnvSlot::erased_full(
                            prop_family,
                            prop_family,
                            borrow_type_val,
                            false,
                        ));
                    }
                    EnvSlot::Val { .. } => {
                        return Err(EvalError::TypeError(
                            "cannot apply non-callable local value".into(),
                        ));
                    }
                }
            }
            _ => {
                start_env = self.clone_env_metered(env)?;
            }
        }

        let start_ref: &Term = root_opt.as_deref().unwrap_or(head);
        let mut args: VecDeque<PendingArg> = VecDeque::with_capacity(spine.len());
        if matches!(start_ref, Term::Lam { .. }) {
            let mut cur = start_ref;
            let total_args = spine.len();
            let mut mults = Vec::with_capacity(total_args);
            let mut lam_scope = ErasureScope::new();
            let mut projected_args: Vec<Option<Option<Term>>> = vec![None; total_args];
            for (i, a) in spine.iter().enumerate() {
                if let Term::Lam {
                    mult,
                    param_ty,
                    body,
                } = cur
                {
                    let rem_lams = total_args - 1 - i;
                    let may_be_dep = i > 0
                        && !is_ground_non_dep_ty(param_ty)
                        && !matches!(param_ty.as_ref(), Term::DataTy { args, .. } if args.is_empty());
                    let inst_param_ty = if may_be_dep {
                        let mut owned = Vec::with_capacity(i);
                        let mut all_some = true;
                        for (j, slot_proj) in projected_args.iter_mut().take(i).enumerate() {
                            let proj = slot_proj.get_or_insert_with(|| {
                                self.project_arg_for_param_ty(spine[j], env)
                            });
                            if let Some(t) = proj {
                                owned.push(t.clone());
                            } else {
                                all_some = false;
                                break;
                            }
                        }
                        if all_some {
                            self.subst_params_bounded_eval(param_ty, &owned)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let eff_param_ty = inst_param_ty.as_ref().unwrap_or(param_ty);
                    let (raw_param_erased, is_runnable_fn) = if let Some(ref inst) = inst_param_ty {
                        let empty_scope = ErasureScope::new();
                        let erased =
                            self.type_is_erased_runtime(inst, &start_env, depth, task_live)?;
                        let runnable =
                            self.is_runnable_type_fn_ty_in_scope(inst, &empty_scope, &start_env);
                        (erased, runnable)
                    } else if i == 0 {
                        let empty_scope = ErasureScope::new();
                        let erased =
                            self.type_is_erased_runtime(param_ty, &start_env, depth, task_live)?;
                        let runnable = self.is_runnable_type_fn_ty_in_scope(
                            param_ty,
                            &empty_scope,
                            &start_env,
                        );
                        (erased, runnable)
                    } else {
                        let erased =
                            self.is_erased_type_in_scope(param_ty, 16, &mut lam_scope, &start_env);
                        let runnable =
                            self.is_runnable_type_fn_ty_in_scope(param_ty, &lam_scope, &start_env);
                        (erased, runnable)
                    };
                    let param_erased =
                        *mult == Usage::Zero || (raw_param_erased && !is_runnable_fn);
                    self.check_step_budget()?;
                    let (is_pf, is_etv, is_btv, is_nps) = if param_erased && *mult != Usage::Zero {
                        self.eval_dynamic_type_flags(Some(eff_param_ty), a, env, depth, task_live)?
                    } else if param_erased {
                        let pf = self.is_prop_family_binder_in_scope(
                            eff_param_ty,
                            &lam_scope,
                            &start_env,
                            8,
                        ) || self.is_prop_family_term(a, env);
                        let nps = self.is_non_prop_sort_val_in_env(a, env);
                        let etv = pf || nps || self.is_erased_type_in_env(a, 8, env);
                        let btv = matches!(eff_param_ty, Term::Sort(Sort::Borrow(_)))
                            || (!is_ground_non_dep_ty(eff_param_ty)
                                && matches!(
                                    self.unfold_type_head(eff_param_ty, 8).as_ref(),
                                    Term::Sort(Sort::Borrow(_))
                                ))
                            || self.is_borrow_sort_type_in_env(a, env);
                        self.check_step_budget()?;
                        (pf, etv, btv, nps)
                    } else {
                        let pf = self.is_prop_family_binder_in_scope(
                            eff_param_ty,
                            &lam_scope,
                            &start_env,
                            8,
                        );
                        self.check_step_budget()?;
                        (pf, pf, false, false)
                    };
                    let p_hint = self.local_ty_shared(param_ty);
                    let th_opt = if param_erased {
                        project_small_closed_ty_hint(eff_param_ty)
                    } else {
                        None
                    };
                    lam_scope.push_full(param_erased, p_hint, is_pf, is_etv, is_btv, is_nps, None);
                    let unresolved_dyn_param =
                        i > 0 && inst_param_ty.is_none() && is_dynamic_type_term(param_ty);
                    let eff = if param_erased {
                        Usage::Zero
                    } else if *mult == Usage::One
                        && (!may_be_dep || inst_param_ty.is_some())
                        && !unresolved_dyn_param
                        && self.check_linear_single_use(param_ty, body, 0, rem_lams)?
                    {
                        Usage::One
                    } else {
                        Usage::Many
                    };
                    mults.push(Some((eff, is_pf, is_etv, is_btv, is_nps, th_opt)));
                    cur = body;
                } else {
                    mults.push(None);
                }
            }
            // Evaluate `Usage::One` arguments FIRST so linear values are moved out of `env`
            // BEFORE any `PendingArg::Uneval` clones `env` (`Arc::strong_count` stays 1)!
            let mut slots_out: Vec<Option<PendingArg>> = vec![None; total_args];
            for (i, (a, m_opt)) in spine.iter().zip(mults.iter()).enumerate() {
                if matches!(m_opt, Some((Usage::One, _, _, _, _, _))) {
                    let s = self.eval_to_slot(a, env, Usage::One, depth + 1, task_live)?;
                    let s = self.attach_binding_ty_hint(s, None, a, env)?;
                    slots_out[i] = Some(PendingArg::Slot(s));
                }
            }
            let mut env_snap: Option<Arc<[EnvSlot]>> = None;
            for (i, (a, m_opt)) in spine.into_iter().zip(mults).enumerate() {
                if let Some(pa) = slots_out[i].take() {
                    args.push_back(pa);
                } else if let Some((Usage::Zero, is_pf, is_etv, is_btv, is_nps, th_opt)) = m_opt {
                    args.push_back(PendingArg::Slot(
                        EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps).with_ty_hint(th_opt),
                    ));
                } else {
                    let snap = match env_snap {
                        Some(ref s) => Arc::clone(s),
                        None => {
                            let s = self.snapshot_env(env)?;
                            env_snap = Some(Arc::clone(&s));
                            s
                        }
                    };
                    args.push_back(PendingArg::Uneval {
                        term: self.clone_term_metered_arc(a)?,
                        env: snap,
                    });
                }
            }
        } else {
            let snap = self.snapshot_env(env)?;
            for a in spine {
                args.push_back(PendingArg::Uneval {
                    term: self.clone_term_metered_arc(a)?,
                    env: Arc::clone(&snap),
                });
            }
        }

        let root = match root_opt {
            Some(arc) => CallableRoot::Shared(arc),
            None => CallableRoot::Borrowed(head),
        };
        match self.apply_callable_to_slot(root, start_env, args, res_mult, depth + 1, task_live) {
            Ok(s) => Ok(s),
            Err(EvalError::AbstractSlot(slot_name)) => {
                let mut ret_erased = erased;
                if !ret_erased {
                    let mut scope = ErasureScope::new();
                    if let Some(rty) = self.infer_erasure_type_hint(term, env, &mut scope, 6)
                        && is_dynamic_type_term(rty.as_ref())
                        && self.type_is_erased_runtime(rty.as_ref(), env, depth, task_live)?
                    {
                        ret_erased = true;
                    }
                }
                if ret_erased {
                    let slot = self.erased_slot_for_term(term, env);
                    self.check_step_budget()?;
                    Ok(slot)
                } else {
                    Err(EvalError::AbstractSlot(slot_name))
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Unified second-class callable dispatch over `VecDeque<PendingArg>` supporting lazy `0`-erasure,
    /// partial applications, aliased/higher-order builtins, and linear moves (`R2-S3-03`, `04`, `05`, `08`, `R7-S3-01`).
    fn apply_callable_to_slot(
        self: &Arc<Self>,
        mut root: CallableRoot<'_>,
        mut cur_env: Vec<EnvSlot>,
        mut args: VecDeque<PendingArg>,
        res_mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }

        loop {
            let next_root: Arc<Term> = {
                let mut cur_ref: &Term = match &root {
                    CallableRoot::Borrowed(t) => t,
                    CallableRoot::Shared(a) => a.as_ref(),
                };
                loop {
                    if args.is_empty() {
                        return self.eval_to_slot(
                            cur_ref,
                            &mut cur_env,
                            res_mult,
                            depth + 1,
                            task_live,
                        );
                    }
                    self.charge_steps(1)?;
                    match cur_ref {
                        Term::Lam {
                            mult,
                            param_ty,
                            body,
                        } => {
                            let arg = args.pop_front().unwrap();
                            let rem_lams = args.len();
                            let param_erased = *mult == Usage::Zero
                                || (self.type_is_erased_runtime(
                                    param_ty, &cur_env, depth, task_live,
                                )? && !self.is_runnable_type_fn_ty_in_env(param_ty, &cur_env));
                            self.check_step_budget()?;
                            let slot = if param_erased {
                                let arg_ty_hint = match &arg {
                                    PendingArg::Slot(s) => s.ty_hint().cloned(),
                                    _ => None,
                                };
                                let (arg_pf, arg_etv, arg_btv, arg_nps) = match &arg {
                                    PendingArg::Uneval { term, env } => {
                                        if *mult != Usage::Zero {
                                            self.eval_dynamic_type_flags(
                                                Some(param_ty),
                                                term,
                                                env,
                                                depth,
                                                task_live,
                                            )?
                                        } else {
                                            let pf = self.is_prop_family_term(term, env);
                                            let nps = self.is_non_prop_sort_val_in_env(term, env);
                                            let etv = pf
                                                || nps
                                                || self.is_erased_type_in_env(term, 8, env);
                                            let btv = self.is_borrow_sort_type_in_env(term, env);
                                            (pf, etv, btv, nps)
                                        }
                                    }
                                    PendingArg::Slot(EnvSlot::Val {
                                        prop_family,
                                        erased_type_val,
                                        borrow_type_val,
                                        non_prop_sort_val,
                                        ..
                                    }) => (
                                        *prop_family,
                                        *erased_type_val,
                                        *borrow_type_val,
                                        *non_prop_sort_val,
                                    ),
                                    PendingArg::Slot(_) => (false, false, false, false),
                                };
                                let empty = ErasureScope::new();
                                let is_pf = self
                                    .is_prop_family_binder_in_scope(param_ty, &empty, &cur_env, 8)
                                    || arg_pf;
                                let is_nps = arg_nps;
                                let is_etv = is_pf || is_nps || arg_etv;
                                let is_btv = matches!(
                                    self.unfold_type_head(param_ty, 8).as_ref(),
                                    Term::Sort(Sort::Borrow(_))
                                ) || arg_btv;
                                self.check_step_budget()?;
                                EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps).with_ty_hint(
                                    project_small_closed_ty_hint(param_ty).or(arg_ty_hint),
                                )
                            } else {
                                let eff_mult = if *mult == Usage::One
                                    && self.check_linear_single_use(param_ty, body, 0, rem_lams)?
                                {
                                    Usage::One
                                } else {
                                    Usage::Many
                                };
                                let param_hint = project_small_closed_ty_hint(param_ty);
                                let need_arg_hint = param_hint.is_none()
                                    && !is_ground_non_dep_ty(param_ty)
                                    && is_small_term(param_ty);
                                let uneval_hint = if need_arg_hint
                                    && let PendingArg::Uneval { ref term, ref env } = arg
                                {
                                    Some((Arc::clone(term), Arc::clone(env)))
                                } else {
                                    None
                                };
                                let s = self
                                    .force_pending_arg(arg, eff_mult, depth + 1, task_live)?
                                    .with_ty_hint(param_hint);
                                if let Some((ut, ue)) = uneval_hint
                                    && matches!(s, EnvSlot::Val { ty_hint: None, .. })
                                {
                                    let th = self.infer_small_closed_ty(&ut, &ue);
                                    self.check_step_budget()?;
                                    s.with_ty_hint(th)
                                } else {
                                    s
                                }
                            };
                            cur_env.push(slot);
                            cur_ref = body;
                        }
                        Term::Rec {
                            mult,
                            index_params,
                            arg_ty,
                            body,
                            ..
                        } => {
                            let q = index_params.len();
                            let rec_arc = match &root {
                                CallableRoot::Shared(a) if std::ptr::eq(cur_ref, a.as_ref()) => {
                                    Arc::clone(a)
                                }
                                _ => self.clone_term_metered_arc(cur_ref)?,
                            };
                            if args.len() < q + 1 {
                                return Ok(EnvSlot::PartialRec {
                                    term: rec_arc,
                                    env: self.snapshot_env(&cur_env)?,
                                    applied: args.into_iter().collect(),
                                });
                            }
                            let rec_snap = self.snapshot_env(&cur_env)?;
                            let mut idx_slots = Vec::with_capacity(q);
                            let base_len = cur_env.len();
                            for (im, ity) in index_params {
                                let iarg = args.pop_front().unwrap();
                                let ierased = *im == Usage::Zero
                                    || self.is_erased_type_in_env(ity, 16, &cur_env);
                                self.check_step_budget()?;
                                let ieff = if ierased { Usage::Zero } else { *im };
                                let ihint = project_small_closed_ty_hint(ity);
                                let islot = self
                                    .force_pending_arg(iarg, ieff, depth + 1, task_live)?
                                    .with_ty_hint(ihint);
                                cur_env.push(islot.clone());
                                idx_slots.push(islot);
                            }
                            let arg = args.pop_front().unwrap();
                            let rem_lams = args.len();
                            let arg_erased = *mult == Usage::Zero
                                || self.is_erased_type_in_env(arg_ty, 16, &cur_env);
                            self.check_step_budget()?;
                            let eff_mult = if arg_erased {
                                Usage::Zero
                            } else if *mult == Usage::One
                                && self.check_linear_single_use(arg_ty, body, 0, rem_lams)?
                            {
                                Usage::One
                            } else {
                                Usage::Many
                            };
                            let arg_hint = project_small_closed_ty_hint(arg_ty);
                            let need_arg_hint = arg_hint.is_none()
                                && !is_ground_non_dep_ty(arg_ty)
                                && is_small_term(arg_ty);
                            let uneval_hint = if need_arg_hint
                                && let PendingArg::Uneval { ref term, ref env } = arg
                            {
                                Some((Arc::clone(term), Arc::clone(env)))
                            } else {
                                None
                            };
                            let slot = self
                                .force_pending_arg(arg, eff_mult, depth + 1, task_live)?
                                .with_ty_hint(arg_hint);
                            let slot = if let Some((ut, ue)) = uneval_hint
                                && matches!(slot, EnvSlot::Val { ty_hint: None, .. })
                            {
                                let th = self.infer_small_closed_ty(&ut, &ue);
                                self.check_step_budget()?;
                                slot.with_ty_hint(th)
                            } else {
                                slot
                            };
                            cur_env.truncate(base_len);
                            let rec_self = EnvSlot::SecondClass {
                                term: rec_arc,
                                env: rec_snap,
                                ty_hint: None,
                            };
                            cur_env.push(rec_self);
                            cur_env.extend(idx_slots);
                            cur_env.push(slot);
                            cur_ref = body;
                        }
                        Term::Let {
                            mult,
                            ty,
                            val,
                            body,
                        } => {
                            let erased = *mult == Usage::Zero
                                || (self.type_is_erased_runtime(ty, &cur_env, depth, task_live)?
                                    && !self.is_runnable_type_fn_ty_in_env(ty, &cur_env));
                            self.check_step_budget()?;
                            let slot = if erased {
                                let (is_pf, is_etv, is_btv, is_nps) = if *mult != Usage::Zero {
                                    self.eval_dynamic_type_flags(
                                        Some(ty),
                                        val,
                                        &cur_env,
                                        depth,
                                        task_live,
                                    )?
                                } else {
                                    let empty = ErasureScope::new();
                                    let is_pf = self
                                        .is_prop_family_binder_in_scope(ty, &empty, &cur_env, 8)
                                        || self.is_prop_family_term(val, &cur_env);
                                    let is_nps = self.is_non_prop_sort_val_in_env(val, &cur_env);
                                    let is_etv = is_pf
                                        || is_nps
                                        || self.is_erased_type_in_env(val, 8, &cur_env);
                                    let is_btv = matches!(
                                        self.unfold_type_head(ty, 8).as_ref(),
                                        Term::Sort(Sort::Borrow(_))
                                    ) || self
                                        .is_borrow_sort_type_in_env(val, &cur_env);
                                    self.check_step_budget()?;
                                    (is_pf, is_etv, is_btv, is_nps)
                                };
                                EnvSlot::erased_full(is_pf, is_etv, is_btv, is_nps)
                                    .with_ty_hint(project_small_closed_ty_hint(ty))
                            } else {
                                let eff_mult = if *mult == Usage::One
                                    && self.check_linear_single_use(ty, body, 0, args.len())?
                                {
                                    Usage::One
                                } else {
                                    Usage::Many
                                };
                                let raw = self.eval_to_slot(
                                    val,
                                    &mut cur_env,
                                    eff_mult,
                                    depth + 1,
                                    task_live,
                                )?;
                                self.attach_binding_ty_hint(raw, Some(ty), val, &cur_env)?
                            };
                            cur_env.push(slot);
                            cur_ref = body;
                        }
                        Term::LetPair { pair, body } => {
                            let pv = self.eval_inner(pair, &mut cur_env, depth + 1, task_live)?;
                            let (v1, v2) = if pv.is_erased() {
                                (Value::Erased, Value::Erased)
                            } else if let Some(p) = pv.into_pair() {
                                p
                            } else {
                                return Err(EvalError::TypeError("LetPair expected Pair".into()));
                            };
                            let (s1, s2) = self.let_pair_slots(pair, v1, v2, &cur_env);
                            self.check_step_budget()?;
                            cur_env.push(s1);
                            cur_env.push(s2);
                            cur_ref = body;
                        }
                        Term::Borrow { target, obs, cont } => {
                            let (target_slot, obs_slot) = self.eval_borrow_slots(
                                target,
                                obs,
                                &mut cur_env,
                                depth,
                                task_live,
                            )?;
                            cur_env.push(target_slot);
                            cur_env.push(obs_slot);
                            cur_ref = cont;
                        }
                        Term::If {
                            cond,
                            then_br,
                            else_br,
                        } => {
                            let erased = self.is_erased_proof_term(cur_ref, &cur_env, 8)
                                && !self.is_runnable_type_fn_term(cur_ref, &cur_env);
                            self.check_step_budget()?;
                            if erased {
                                let (pf, etv, btv, nps) = self.eval_dynamic_type_flags(
                                    None, cur_ref, &cur_env, depth, task_live,
                                )?;
                                return Ok(EnvSlot::erased_full(pf, etv, btv, nps));
                            }
                            let Value::Bool(b) =
                                self.eval_inner(cond, &mut cur_env, depth + 1, task_live)?
                            else {
                                return Err(EvalError::TypeError("If expected Bool".into()));
                            };
                            cur_ref = if b { then_br } else { else_br };
                        }
                        Term::Match {
                            scrutinee,
                            motive_arity,
                            ret_ty,
                            arms,
                        } => {
                            let ret_erased = if *motive_arity == 0 {
                                self.type_is_erased_runtime(ret_ty, &cur_env, depth, task_live)?
                                    && !self.is_runnable_type_fn_ty_in_env(ret_ty, &cur_env)
                            } else {
                                let mut mscope = ErasureScope::new();
                                mscope.push_falses(*motive_arity);
                                self.is_prop_type_in_scope(ret_ty, 16, &mut mscope, &cur_env)
                            };
                            self.check_step_budget()?;
                            if ret_erased {
                                let (pf, etv, btv, nps) = if *motive_arity == 0 {
                                    self.eval_dynamic_type_flags(
                                        Some(ret_ty),
                                        cur_ref,
                                        &cur_env,
                                        depth,
                                        task_live,
                                    )?
                                } else {
                                    (false, true, false, false)
                                };
                                return Ok(EnvSlot::erased_full(pf, etv, btv, nps));
                            }
                            let scrut_val =
                                self.eval_inner(scrutinee, &mut cur_env, depth + 1, task_live)?;
                            if scrut_val.is_erased() && arms.len() == 1 {
                                for _ in 0..arms[0].field_count {
                                    cur_env.push(EnvSlot::val(Value::Erased));
                                }
                                cur_ref = &arms[0].body;
                                continue;
                            }
                            let Some((data_name, ctor_idx, fields)) = scrut_val.into_data() else {
                                return Err(EvalError::TypeError(
                                    "Match expected inductive Data".into(),
                                ));
                            };
                            let match_overhead =
                                (arms.len() / 16).saturating_add(fields.len() / 16);
                            if match_overhead > 0 {
                                self.charge_steps(match_overhead)?;
                            }
                            let arm_idx = arms
                                .iter()
                                .position(|a| a.ctor_idx == ctor_idx)
                                .ok_or_else(|| {
                                    EvalError::TypeError(format!("missing arm for ctor {ctor_idx}"))
                                })?;
                            let field_slots = self.match_field_slots(
                                scrutinee, &data_name, ctor_idx, fields, &cur_env,
                            );
                            self.check_step_budget()?;
                            cur_env.extend(field_slots);
                            cur_ref = &arms[arm_idx].body;
                        }
                        Term::Var(vidx) => {
                            let pos = db_pos(cur_env.len(), *vidx)?;
                            match cur_env[pos].clone() {
                                EnvSlot::SecondClass { term, env, .. } => {
                                    cur_env = self.clone_env_metered(&env)?;
                                    break term;
                                }
                                EnvSlot::PartialBuiltin {
                                    builtin,
                                    args: prev,
                                } => {
                                    let mut combined: VecDeque<PendingArg> = prev.into();
                                    combined.extend(args);
                                    return self.eval_builtin_pending_to_slot(
                                        builtin,
                                        combined,
                                        res_mult,
                                        depth + 1,
                                        task_live,
                                    );
                                }
                                EnvSlot::PartialRec {
                                    term,
                                    env,
                                    applied: prev,
                                } => {
                                    let mut combined: VecDeque<PendingArg> = prev.into();
                                    combined.extend(args);
                                    return self.apply_callable_to_slot(
                                        CallableRoot::Shared(term),
                                        self.clone_env_metered(&env)?,
                                        combined,
                                        res_mult,
                                        depth + 1,
                                        task_live,
                                    );
                                }
                                EnvSlot::Val {
                                    val: Value::Erased,
                                    prop_family,
                                    borrow_type_val,
                                    ..
                                } => {
                                    return Ok(EnvSlot::erased_full(
                                        prop_family,
                                        prop_family,
                                        borrow_type_val,
                                        false,
                                    ));
                                }
                                EnvSlot::Val { .. } => {
                                    return Err(EvalError::TypeError(
                                        "cannot apply non-callable local value".into(),
                                    ));
                                }
                            }
                        }
                        Term::Global(key) => {
                            if let GlobalKey::Builtin(b) = key {
                                if is_erased_proof_builtin(*b) {
                                    return Ok(EnvSlot::val(Value::Erased));
                                }
                                if builtin_spec(*b).is_some() {
                                    return self.eval_builtin_pending_to_slot(
                                        *b,
                                        args,
                                        res_mult,
                                        depth + 1,
                                        task_live,
                                    );
                                }
                            }
                            let erased = self.is_erased_proof_term(cur_ref, &cur_env, 8)
                                && !self
                                    .lookup_slot_contract(key)
                                    .is_some_and(|c| self.is_runnable_type_fn_ty(c));
                            self.check_step_budget()?;
                            if erased {
                                let slot = self.erased_slot_for_term(cur_ref, &cur_env);
                                self.check_step_budget()?;
                                return Ok(slot);
                            }
                            let resolved = self.resolve_global_eval_term(key)?;
                            cur_env.clear();
                            break resolved;
                        }
                        Term::App { .. } => {
                            // Prepend inner args unevaluated onto the front of `args` — ZERO eager eval
                            // of `0`-erased arguments (`R2-S3-04`, `R7-S3-01`)!
                            let mut inner_args: Vec<&Term> = Vec::new();
                            let mut inner_head: &Term = cur_ref;
                            while let Term::App { fun, arg } = inner_head {
                                inner_args.push(arg);
                                inner_head = fun;
                            }
                            let snap = self.snapshot_env(&cur_env)?;
                            for ia in inner_args {
                                args.push_front(PendingArg::Uneval {
                                    term: self.clone_term_metered_arc(ia)?,
                                    env: Arc::clone(&snap),
                                });
                            }
                            cur_ref = inner_head;
                        }
                        Term::Force(_) => {
                            // Applied erased proof-function stored in a LazyVal (`R6-S3-07`, `R13-S3-04`)!
                            let head_val =
                                self.eval_inner(cur_ref, &mut cur_env, depth + 1, task_live)?;
                            if head_val.is_erased() {
                                let (h_pf, h_etv, h_btv, h_nps) = head_val.erased_flags();
                                let slot = self.erased_slot_for_term(cur_ref, &cur_env);
                                self.check_step_budget()?;
                                let EnvSlot::Val {
                                    prop_family,
                                    erased_type_val,
                                    borrow_type_val,
                                    non_prop_sort_val,
                                    ..
                                } = slot
                                else {
                                    return Ok(slot);
                                };
                                return Ok(EnvSlot::erased_full(
                                    h_pf || prop_family,
                                    h_etv || erased_type_val,
                                    h_btv || borrow_type_val,
                                    h_nps || non_prop_sort_val,
                                ));
                            }
                            return Err(EvalError::TypeError(format!(
                                "cannot apply non-callable value from {cur_ref:?}"
                            )));
                        }
                        other => {
                            return Err(EvalError::TypeError(format!(
                                "cannot apply non-callable term {:?}",
                                other
                            )));
                        }
                    }
                }
            };
            root = CallableRoot::Shared(next_root);
        }
    }

    fn eval_builtin_pending_to_val(
        self: &Arc<Self>,
        builtin: BuiltinId,
        args: VecDeque<PendingArg>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.eval_builtin_pending_to_slot(builtin, args, Usage::Many, depth, task_live)?
            .into_value()
    }

    /// Dispatch a builtin invoked via partial application, alias, or higher-order combinator (`R2-S3-05`).
    fn eval_builtin_pending_to_slot(
        self: &Arc<Self>,
        builtin: BuiltinId,
        mut args: VecDeque<PendingArg>,
        res_mult: Usage,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        // Charge every builtin dispatch (even saturated `PartialBuiltin` calls, `R3-S3-02`).
        self.charge_steps(1)?;
        let Some((arity, erased_mask)) = builtin_spec(builtin) else {
            return Err(EvalError::UnknownSlot(format!("{builtin:?}")));
        };
        if args.len() < arity {
            let mut saved = Vec::with_capacity(args.len());
            for (i, a) in args.into_iter().enumerate() {
                if i < 32 && (erased_mask & (1u32 << i)) != 0 {
                    saved.push(PendingArg::Slot(EnvSlot::val(Value::Erased)));
                } else if builtin == BuiltinId::ParPair {
                    saved.push(a);
                } else {
                    saved.push(PendingArg::Slot(self.force_pending_arg(
                        a,
                        Usage::Many,
                        depth + 1,
                        task_live,
                    )?));
                }
            }
            return Ok(EnvSlot::PartialBuiltin {
                builtin,
                args: saved,
            });
        }
        let mut batch: Vec<PendingArg> = Vec::with_capacity(arity);
        for _ in 0..arity {
            batch.push(args.pop_front().unwrap());
        }
        let mut it = batch.into_iter();
        let val = match builtin {
            BuiltinId::ArrayTabulate => {
                let _t = it.next().unwrap();
                let n_u64 = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_tabulate n must be U64".into()))?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let vals = self.parallel_tabulate(n, &sc, depth + 1, task_live)?;
                Value::Array(Arc::new(ArrayBuf::from_values(vals)))
            }
            BuiltinId::ArrayMap => {
                let (_a, _b, _n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let Some(buf) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_map expected Array".into()));
                };
                let vals = self.parallel_map(&buf, &sc, depth + 1, task_live)?;
                Value::Array(Arc::new(ArrayBuf::from_values(vals)))
            }
            BuiltinId::ArrayGet => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let Some(buf) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_get expected Array".into()));
                };
                let idx = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_get idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                buf.get(idx)
                    .ok_or_else(|| EvalError::PrimOpError(format!("index {idx} out of bounds")))?
            }
            BuiltinId::ArraySet => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let EnvSlot::Val { val: arr_v, .. } =
                    self.force_pending_arg(it.next().unwrap(), Usage::One, depth, task_live)?
                else {
                    return Err(EvalError::TypeError("array_set expected Array".into()));
                };
                let Some(mut arc_buf) = arr_v.into_array() else {
                    return Err(EvalError::TypeError("array_set expected Array".into()));
                };
                let idx = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_set idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                let val = self.force_pending_val(it.next().unwrap(), depth, task_live)?;
                if Arc::strong_count(&arc_buf) > 1 {
                    let cow_cost = arc_buf.cow_clone_step_cost();
                    if cow_cost > 0 {
                        self.charge_steps(cow_cost)?;
                    }
                }
                Arc::make_mut(&mut arc_buf)
                    .set_in_place(idx, val)
                    .map_err(EvalError::PrimOpError)?;
                Value::Array(arc_buf)
            }
            BuiltinId::ArrayReduce => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let empty = self.force_pending_val(it.next().unwrap(), depth, task_live)?;
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let Some(buf) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_reduce expected Array".into()));
                };
                self.parallel_reduce(&buf, empty, &sc, depth + 1, task_live)?
            }
            BuiltinId::ArrayScan => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let empty = self.force_pending_val(it.next().unwrap(), depth, task_live)?;
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let Some(buf) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_scan expected Array".into()));
                };
                let (prefixes, total) =
                    self.parallel_scan(&buf, empty, &sc, depth + 1, task_live)?;
                self.arena.alloc_symbolic(task_live, 1);
                Value::pair(
                    Value::Array(Arc::new(ArrayBuf::from_values(prefixes))),
                    total,
                )
            }
            BuiltinId::ArrayU32ToBytesLe => {
                let _n = it.next().unwrap();
                let Some(buf) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError(
                        "array_u32_to_bytes_le expected Array".into(),
                    ));
                };
                let byte_len = buf.len().saturating_mul(4);
                self.charge_steps(byte_len / 64)?;
                let mut bytes = Vec::with_capacity(byte_len);
                match buf.as_ref() {
                    ArrayBuf::U32(v) => {
                        for &x in v {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    other => {
                        for i in 0..other.len() {
                            let Value::Int(IntKind::U32, x) = other.get(i).unwrap() else {
                                return Err(EvalError::TypeError("expected U32 element".into()));
                            };
                            bytes.extend_from_slice(&(x as u32).to_le_bytes());
                        }
                    }
                }
                Value::bytes(bytes)
            }
            BuiltinId::ForRange | BuiltinId::ForRangeLin => {
                let is_lin = builtin == BuiltinId::ForRangeLin;
                let _s = it.next().unwrap();
                let n = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("for_range n must be U64".into()))?;
                let base_mark = *task_live;
                let init_mult = if is_lin { Usage::One } else { Usage::Many };
                let mut state = match self.force_pending_arg(
                    it.next().unwrap(),
                    init_mult,
                    depth,
                    task_live,
                )? {
                    EnvSlot::Val { val, .. } => val,
                    EnvSlot::SecondClass { .. }
                    | EnvSlot::PartialBuiltin { .. }
                    | EnvSlot::PartialRec { .. } => {
                        return Err(EvalError::FirstClassFunctionEscaped);
                    }
                };
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let st_mult = if is_lin { Usage::One } else { Usage::Many };
                let mut last_live_nodes = 0usize;
                let mut allocs_since_swap = 0usize;
                for i in 0..n {
                    self.charge_steps(1)?;
                    let live_before = *task_live;
                    state = self.invoke_sc_slots(
                        &sc,
                        vec![
                            EnvSlot::val(Value::Int(IntKind::U64, i)),
                            EnvSlot::with_mult(st_mult, state),
                        ],
                        depth + 1,
                        task_live,
                    )?;
                    let delta = task_live.saturating_sub(live_before);
                    allocs_since_swap = allocs_since_swap.saturating_add(delta.max(1));
                    // Cheney 2-space amortized ping-pong swap: O(1) amortized even on growing lists (`R4-S3-03`)!
                    if last_live_nodes <= 32 || allocs_since_swap >= last_live_nodes {
                        let (live_now, scanned) = symbolic_node_count_with_work(&state);
                        self.charge_steps((scanned / 16).max(1))?;
                        self.arena.ping_pong_swap(task_live, base_mark, live_now);
                        last_live_nodes = scanned.max(live_now);
                        allocs_since_swap = 0;
                    }
                }
                state
            }
            BuiltinId::IterateUntil => {
                let _s = it.next().unwrap();
                let max_iters = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("iterate_until max must be U64".into()))?;
                let base_mark = *task_live;
                let mut state = self.force_pending_val(it.next().unwrap(), depth, task_live)?;
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let mut last_live_nodes = 0usize;
                let mut allocs_since_swap = 0usize;
                for _ in 0..max_iters {
                    self.charge_steps(1)?;
                    let live_before = *task_live;
                    let Some((done, next)) = self
                        .invoke_sc(&sc, vec![state], depth + 1, task_live)?
                        .into_pair()
                    else {
                        return Err(EvalError::TypeError(
                            "iterate_until step must return (Bool, S)".into(),
                        ));
                    };
                    state = next;
                    let delta = task_live.saturating_sub(live_before);
                    allocs_since_swap = allocs_since_swap.saturating_add(delta.max(1));
                    if last_live_nodes <= 32 || allocs_since_swap >= last_live_nodes {
                        let (live_now, scanned) = symbolic_node_count_with_work(&state);
                        self.charge_steps((scanned / 16).max(1))?;
                        self.arena.ping_pong_swap(task_live, base_mark, live_now);
                        last_live_nodes = scanned.max(live_now);
                        allocs_since_swap = 0;
                    }
                    if matches!(done, Value::Bool(true)) {
                        break;
                    }
                }
                state
            }
            BuiltinId::ParPair => {
                let (_a, _b) = (it.next().unwrap(), it.next().unwrap());
                let pa = it.next().unwrap();
                let pb = it.next().unwrap();
                let guard = self.acquire_worker_slots(1);
                let (va, vb) = if guard.reserved > 0 {
                    let me_a = Arc::clone(self);
                    let me_b = Arc::clone(self);
                    let (ra, w_live, rb) = thread::scope(|s| {
                        let ha = s.spawn(move || {
                            let mut wl = 0usize;
                            let r = me_a.force_pending_val(pa, depth + 1, &mut wl);
                            (r, wl)
                        });
                        let rb = me_b.force_pending_val(pb, depth + 1, task_live);
                        let (ra, wl) = ha.join().map_err(|_| {
                            EvalError::PrimOpError("par_pair worker panicked".into())
                        })?;
                        Ok::<_, EvalError>((ra, wl, rb))
                    })?;
                    *task_live = task_live.saturating_add(w_live);
                    (ra?, rb?)
                } else {
                    (
                        self.force_pending_val(pa, depth + 1, task_live)?,
                        self.force_pending_val(pb, depth + 1, task_live)?,
                    )
                };
                self.arena.alloc_symbolic(task_live, 1);
                Value::pair(va, vb)
            }
            BuiltinId::DirInsertBlob => {
                let Some(mut dir_arc) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_blob expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.force_pending_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_blob expected Str",
                )?;
                let Some(bytes_arc) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_bytes_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_blob expected Bytes".into(),
                    ));
                };
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(
                        entry_name,
                        LazyArtifact::eager(Artifact::Blob(BlobRope::from_arc_bytes(bytes_arc))),
                    )
                    .map_err(EvalError::PrimOpError)?;
                Value::Dir(dir_arc)
            }
            BuiltinId::DirInsertDir => {
                let Some(mut dir_arc) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_dir expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.force_pending_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_dir expected Str",
                )?;
                let Some(sub_arc) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_dir expected sub Dir".into(),
                    ));
                };
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(entry_name, LazyArtifact::eager(Artifact::Dir(sub_arc)))
                    .map_err(EvalError::PrimOpError)?;
                Value::Dir(dir_arc)
            }
            BuiltinId::DirInsertLazyBlob => {
                let Some(mut dir_arc) = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Dir".into(),
                    ));
                };
                let entry_name = self.take_str_metered(
                    self.force_pending_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_lazy_blob expected Str",
                )?;
                let lazy_v = self.force_pending_val(it.next().unwrap(), depth, task_live)?;
                if !matches!(lazy_v, Value::Lazy(_)) {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Lazy Bytes".into(),
                    ));
                }
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(
                        entry_name,
                        LazyArtifact::lazy_eval_blob(Arc::clone(self), lazy_v),
                    )
                    .map_err(EvalError::PrimOpError)?;
                Value::Dir(dir_arc)
            }
            BuiltinId::DirTabulateLazy => {
                let n_u64 = self
                    .force_pending_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| {
                        EvalError::TypeError("dir_tabulate_lazy n must be U64".into())
                    })?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = SecondClassFn {
                    slot: self.force_pending_arg(
                        it.next().unwrap(),
                        Usage::Many,
                        depth,
                        task_live,
                    )?,
                };
                let pairs = self.parallel_tabulate(n, &sc, depth + 1, task_live)?;
                let mut dir = Dir::new();
                for p in pairs {
                    let Some((name_v, lazy_v)) = p.into_pair() else {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy f must return (Str, Lazy Bytes)".into(),
                        ));
                    };
                    let entry_name =
                        self.take_str_metered(name_v, "dir_tabulate_lazy entry name must be Str")?;
                    if !matches!(lazy_v, Value::Lazy(_)) {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy entry value must be Lazy Bytes".into(),
                        ));
                    }
                    dir.try_insert(
                        entry_name,
                        LazyArtifact::lazy_eval_blob(Arc::clone(self), lazy_v),
                    )
                    .map_err(EvalError::PrimOpError)?;
                }
                Value::dir(dir)
            }
            BuiltinId::EqSubst => {
                for _ in 0..5 {
                    let _ = it.next().unwrap();
                }
                let slot =
                    self.force_pending_arg(it.next().unwrap(), res_mult, depth, task_live)?;
                if args.is_empty() {
                    return Ok(slot);
                }
                return self
                    .apply_slot_to_pending_args(slot, args, res_mult, depth, task_live, "EqSubst");
            }
            BuiltinId::Quot => return Ok(EnvSlot::val(Value::Erased)),
            BuiltinId::QuotMk => {
                let _ = it.next().unwrap();
                let _ = it.next().unwrap();
                let slot =
                    self.force_pending_arg(it.next().unwrap(), res_mult, depth, task_live)?;
                if args.is_empty() {
                    return Ok(slot);
                }
                return Err(EvalError::TypeError(
                    "builtin `QuotMk` returned non-callable value with extra args".into(),
                ));
            }
            BuiltinId::QuotLift => {
                for _ in 0..3 {
                    let _ = it.next().unwrap();
                }
                let f_arg = it.next().unwrap();
                let _ = it.next().unwrap(); // erased respect proof `h`
                let q_arg = it.next().unwrap();
                let f_slot = self.force_pending_arg(f_arg, Usage::Many, depth, task_live)?;
                let mut call_args = VecDeque::with_capacity(1 + args.len());
                call_args.push_back(q_arg);
                call_args.extend(args);
                return self.apply_slot_to_pending_args(
                    f_slot, call_args, res_mult, depth, task_live, "QuotLift",
                );
            }
            b if is_erased_proof_builtin(b) => return Ok(EnvSlot::val(Value::Erased)),
            _ => return Err(EvalError::UnknownSlot(format!("{builtin:?}"))),
        };
        if !args.is_empty() {
            return Err(EvalError::TypeError(format!(
                "builtin `{builtin:?}` returned non-callable value with extra args"
            )));
        }
        Ok(EnvSlot::with_mult(res_mult, val))
    }

    fn apply_slot_to_pending_args(
        self: &Arc<Self>,
        slot: EnvSlot,
        args: VecDeque<PendingArg>,
        res_mult: Usage,
        depth: usize,
        task_live: &mut usize,
        label: &str,
    ) -> Result<EnvSlot, EvalError> {
        match slot {
            EnvSlot::SecondClass {
                term: sc_t,
                env: sc_e,
                ..
            } => self.apply_callable_to_slot(
                CallableRoot::Shared(sc_t),
                self.clone_env_metered(&sc_e)?,
                args,
                res_mult,
                depth + 1,
                task_live,
            ),
            EnvSlot::PartialBuiltin {
                builtin: inner_b,
                args: mut prev,
            } => {
                prev.extend(args);
                self.eval_builtin_pending_to_slot(
                    inner_b,
                    prev.into(),
                    res_mult,
                    depth + 1,
                    task_live,
                )
            }
            EnvSlot::PartialRec {
                term: rec_t,
                env: rec_e,
                mut applied,
            } => {
                applied.extend(args);
                self.apply_callable_to_slot(
                    CallableRoot::Shared(rec_t),
                    self.clone_env_metered(&rec_e)?,
                    applied.into(),
                    res_mult,
                    depth + 1,
                    task_live,
                )
            }
            EnvSlot::Val {
                val: Value::Erased,
                prop_family,
                borrow_type_val,
                ..
            } => Ok(EnvSlot::erased_full(
                prop_family,
                prop_family,
                borrow_type_val,
                false,
            )),
            EnvSlot::Val { .. } => Err(EvalError::TypeError(format!(
                "builtin `{label}` returned non-callable value with extra args"
            ))),
        }
    }

    fn invoke_sc(
        self: &Arc<Self>,
        sc: &SecondClassFn,
        args: Vec<Value>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let slots: Vec<EnvSlot> = args.into_iter().map(EnvSlot::val).collect();
        self.invoke_sc_slots(sc, slots, depth, task_live)
    }

    fn invoke_sc_slots(
        self: &Arc<Self>,
        sc: &SecondClassFn,
        args: Vec<EnvSlot>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let pending: VecDeque<PendingArg> = args.into_iter().map(PendingArg::Slot).collect();
        match &sc.slot {
            EnvSlot::SecondClass { term, env, .. } => self
                .apply_callable_to_slot(
                    CallableRoot::Shared(Arc::clone(term)),
                    self.clone_env_metered(env)?,
                    pending,
                    Usage::Many,
                    depth,
                    task_live,
                )?
                .into_value(),
            EnvSlot::PartialBuiltin {
                builtin,
                args: prev,
            } => {
                let mut combined: VecDeque<PendingArg> = prev.iter().cloned().collect();
                combined.extend(pending);
                self.eval_builtin_pending_to_val(*builtin, combined, depth, task_live)
            }
            EnvSlot::PartialRec {
                term,
                env,
                applied: prev,
            } => {
                let mut combined: VecDeque<PendingArg> = prev.iter().cloned().collect();
                combined.extend(pending);
                self.apply_callable_to_slot(
                    CallableRoot::Shared(Arc::clone(term)),
                    self.clone_env_metered(env)?,
                    combined,
                    Usage::Many,
                    depth,
                    task_live,
                )?
                .into_value()
            }
            EnvSlot::Val {
                val: Value::Erased,
                linear: false,
                prop_family,
                borrow_type_val,
                ..
            } => {
                self.charge_steps(1)?;
                Ok(Value::erased_with_flags(
                    *prop_family,
                    *prop_family,
                    *borrow_type_val,
                    false,
                ))
            }
            EnvSlot::Val { .. } => Err(EvalError::TypeError(
                "cannot invoke non-callable second-class value".into(),
            )),
        }
    }

    /// Take an `Array` argument in `O(1)` when backed by a linear (`Usage::One`) local variable,
    /// allowing `Arc::make_mut` to mutate in-place without cloning `O(N)` buffers (AUD-069)!
    fn take_array_arg(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Arc<ArrayBuf>, EvalError> {
        if let Term::Var(idx) = term {
            let pos = db_pos(env.len(), *idx)?;
            if let EnvSlot::Val {
                val, linear: true, ..
            } = &mut env[pos]
                && matches!(val, Value::Array(_))
                && let Some(arc_buf) = std::mem::replace(val, Value::Erased).into_array()
            {
                return Ok(arc_buf);
            }
        }
        let Some(buf) = self
            .eval_inner(term, env, depth + 1, task_live)?
            .into_array()
        else {
            return Err(EvalError::TypeError("array_set expected Array".into()));
        };
        Ok(buf)
    }

    /// Move out of a linear (`Usage::One`) CoW buffer (`Array`/`Dir`) in `O(1)` when available
    /// (`R2-S3-11`, `R16-HB-01`); keep `Data`/`Pair` intact for `Usage::Zero` dependent types.
    fn take_linear_val(
        self: &Arc<Self>,
        term: &Term,
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if let Term::Var(idx) = term {
            let pos = db_pos(env.len(), *idx)?;
            if let EnvSlot::Val {
                val, linear: true, ..
            } = &mut env[pos]
                && matches!(val, Value::Array(_) | Value::Dir(_))
            {
                return Ok(std::mem::replace(val, Value::Erased));
            }
        }
        self.eval_inner(term, env, depth + 1, task_live)
    }

    fn try_eval_builtin(
        self: &Arc<Self>,
        builtin: BuiltinId,
        spine: &[&Term],
        env: &mut [EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Option<Value>, EvalError> {
        match builtin {
            BuiltinId::ArrayTabulate if spine.len() == 3 => {
                let n_u64 = self
                    .eval_inner(spine[1], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_tabulate n must be U64".into()))?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[2], env, Usage::Many, depth + 1, task_live)?,
                };
                let vals = self.parallel_tabulate(n, &sc, depth + 1, task_live)?;
                Ok(Some(Value::Array(Arc::new(ArrayBuf::from_values(vals)))))
            }
            BuiltinId::ArrayMap if spine.len() == 5 => {
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[3], env, Usage::Many, depth + 1, task_live)?,
                };
                let Some(buf) = self
                    .eval_inner(spine[4], env, depth + 1, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_map expected Array".into()));
                };
                let vals = self.parallel_map(&buf, &sc, depth + 1, task_live)?;
                Ok(Some(Value::Array(Arc::new(ArrayBuf::from_values(vals)))))
            }
            BuiltinId::ArrayGet if spine.len() == 4 => {
                let Some(buf) = self
                    .eval_inner(spine[2], env, depth + 1, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_get expected Array".into()));
                };
                let idx = self
                    .eval_inner(spine[3], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_get idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                let v = buf
                    .get(idx)
                    .ok_or_else(|| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                Ok(Some(v))
            }
            BuiltinId::ArraySet if spine.len() == 5 => {
                let mut arc_buf = self.take_array_arg(spine[2], env, depth, task_live)?;
                let idx = self
                    .eval_inner(spine[3], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_set idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                let val = self.eval_inner(spine[4], env, depth + 1, task_live)?;
                if Arc::strong_count(&arc_buf) > 1 {
                    let cow_cost = arc_buf.cow_clone_step_cost();
                    if cow_cost > 0 {
                        self.charge_steps(cow_cost)?;
                    }
                }
                Arc::make_mut(&mut arc_buf)
                    .set_in_place(idx, val)
                    .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Array(arc_buf)))
            }
            BuiltinId::ArrayReduce if spine.len() == 5 => {
                let empty = self.eval_inner(spine[2], env, depth + 1, task_live)?;
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[3], env, Usage::Many, depth + 1, task_live)?,
                };
                let Some(buf) = self
                    .eval_inner(spine[4], env, depth + 1, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_reduce expected Array".into()));
                };
                let out = self.parallel_reduce(&buf, empty, &sc, depth + 1, task_live)?;
                Ok(Some(out))
            }
            BuiltinId::ArrayScan if spine.len() == 5 => {
                let empty = self.eval_inner(spine[2], env, depth + 1, task_live)?;
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[3], env, Usage::Many, depth + 1, task_live)?,
                };
                let Some(buf) = self
                    .eval_inner(spine[4], env, depth + 1, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_scan expected Array".into()));
                };
                let (prefixes, total) =
                    self.parallel_scan(&buf, empty, &sc, depth + 1, task_live)?;
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Some(Value::pair(
                    Value::Array(Arc::new(ArrayBuf::from_values(prefixes))),
                    total,
                )))
            }
            BuiltinId::ArrayU32ToBytesLe if spine.len() == 2 => {
                let Some(buf) = self
                    .eval_inner(spine[1], env, depth + 1, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError(
                        "array_u32_to_bytes_le expected Array".into(),
                    ));
                };
                let byte_len = buf.len().saturating_mul(4);
                self.charge_steps(byte_len / 64)?;
                let mut bytes = Vec::with_capacity(byte_len);
                match buf.as_ref() {
                    ArrayBuf::U32(v) => {
                        for &x in v {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    other => {
                        for i in 0..other.len() {
                            let Value::Int(IntKind::U32, x) = other.get(i).unwrap() else {
                                return Err(EvalError::TypeError("expected U32 element".into()));
                            };
                            bytes.extend_from_slice(&(x as u32).to_le_bytes());
                        }
                    }
                }
                Ok(Some(Value::bytes(bytes)))
            }
            BuiltinId::ForRange | BuiltinId::ForRangeLin if spine.len() == 4 => {
                let is_lin = builtin == BuiltinId::ForRangeLin;
                let n = self
                    .eval_inner(spine[1], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("for_range n must be U64".into()))?;
                let base_mark = *task_live;
                // Move linear `init` BEFORE capturing `sc` so `sc`'s env does NOT hold an extra
                // clone of `init`'s `Arc<ArrayBuf>` (`R2-S3-11` O(1) in-place on iter 0 & nested loops)!
                let mut state = if is_lin {
                    self.take_linear_val(spine[2], env, depth, task_live)?
                } else {
                    self.eval_inner(spine[2], env, depth + 1, task_live)?
                };
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[3], env, Usage::Many, depth + 1, task_live)?,
                };
                let st_mult = if is_lin { Usage::One } else { Usage::Many };
                let mut last_live_nodes = 0usize;
                let mut allocs_since_swap = 0usize;
                for i in 0..n {
                    self.charge_steps(1)?;
                    let live_before = *task_live;
                    state = self.invoke_sc_slots(
                        &sc,
                        vec![
                            EnvSlot::val(Value::Int(IntKind::U64, i)),
                            EnvSlot::with_mult(st_mult, state),
                        ],
                        depth + 1,
                        task_live,
                    )?;
                    let delta = task_live.saturating_sub(live_before);
                    allocs_since_swap = allocs_since_swap.saturating_add(delta.max(1));
                    if last_live_nodes <= 32 || allocs_since_swap >= last_live_nodes {
                        let (live_now, scanned) = symbolic_node_count_with_work(&state);
                        self.charge_steps((scanned / 16).max(1))?;
                        self.arena.ping_pong_swap(task_live, base_mark, live_now);
                        last_live_nodes = scanned.max(live_now);
                        allocs_since_swap = 0;
                    }
                }
                Ok(Some(state))
            }
            BuiltinId::IterateUntil if spine.len() == 4 => {
                let max_iters = self
                    .eval_inner(spine[1], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("iterate_until max must be U64".into()))?;
                let base_mark = *task_live;
                let mut state = self.eval_inner(spine[2], env, depth + 1, task_live)?;
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[3], env, Usage::Many, depth + 1, task_live)?,
                };
                let mut last_live_nodes = 0usize;
                let mut allocs_since_swap = 0usize;
                for _ in 0..max_iters {
                    self.charge_steps(1)?;
                    let live_before = *task_live;
                    let Some((done, next)) = self
                        .invoke_sc(&sc, vec![state], depth + 1, task_live)?
                        .into_pair()
                    else {
                        return Err(EvalError::TypeError(
                            "iterate_until step must return (Bool, S)".into(),
                        ));
                    };
                    state = next;
                    let delta = task_live.saturating_sub(live_before);
                    allocs_since_swap = allocs_since_swap.saturating_add(delta.max(1));
                    if last_live_nodes <= 32 || allocs_since_swap >= last_live_nodes {
                        let (live_now, scanned) = symbolic_node_count_with_work(&state);
                        self.charge_steps((scanned / 16).max(1))?;
                        self.arena.ping_pong_swap(task_live, base_mark, live_now);
                        last_live_nodes = scanned.max(live_now);
                        allocs_since_swap = 0;
                    }
                    if matches!(done, Value::Bool(true)) {
                        break;
                    }
                }
                Ok(Some(state))
            }
            BuiltinId::ParPair if spine.len() == 4 => {
                let guard = self.acquire_worker_slots(1);
                let (va, vb) = if guard.reserved > 0 {
                    let me_a = Arc::clone(self);
                    let me_b = Arc::clone(self);
                    let ta = spine[2];
                    let tb = spine[3];
                    let mut env_a = self.clone_env_metered(env)?;
                    let mut env_b = self.clone_env_metered(env)?;
                    let (ra, w_live, rb) = thread::scope(|s| {
                        let ha = s.spawn(move || {
                            let mut wl = 0usize;
                            let r = me_a.eval_inner(ta, &mut env_a, depth + 1, &mut wl);
                            (r, wl)
                        });
                        let rb = me_b.eval_inner(tb, &mut env_b, depth + 1, task_live);
                        let (ra, wl) = ha.join().map_err(|_| {
                            EvalError::PrimOpError("par_pair worker panicked".into())
                        })?;
                        Ok::<_, EvalError>((ra, wl, rb))
                    })?;
                    *task_live = task_live.saturating_add(w_live);
                    (ra?, rb?)
                } else {
                    (
                        self.eval_inner(spine[2], env, depth + 1, task_live)?,
                        self.eval_inner(spine[3], env, depth + 1, task_live)?,
                    )
                };
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Some(Value::pair(va, vb)))
            }
            BuiltinId::DirInsertBlob if spine.len() == 3 => {
                let Some(mut dir_arc) = self
                    .eval_inner(spine[0], env, depth + 1, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_blob expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.eval_inner(spine[1], env, depth + 1, task_live)?,
                    "dir_insert_blob expected Str",
                )?;
                let Some(bytes_arc) = self
                    .eval_inner(spine[2], env, depth + 1, task_live)?
                    .into_bytes_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_blob expected Bytes".into(),
                    ));
                };
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(
                        entry_name,
                        LazyArtifact::eager(Artifact::Blob(BlobRope::from_arc_bytes(bytes_arc))),
                    )
                    .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir_arc)))
            }
            BuiltinId::DirInsertDir if spine.len() == 3 => {
                let Some(mut dir_arc) = self
                    .eval_inner(spine[0], env, depth + 1, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_dir expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.eval_inner(spine[1], env, depth + 1, task_live)?,
                    "dir_insert_dir expected Str",
                )?;
                let Some(sub_arc) = self
                    .eval_inner(spine[2], env, depth + 1, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_dir expected sub Dir".into(),
                    ));
                };
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(entry_name, LazyArtifact::eager(Artifact::Dir(sub_arc)))
                    .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir_arc)))
            }
            BuiltinId::DirInsertLazyBlob if spine.len() == 3 => {
                let Some(mut dir_arc) = self
                    .eval_inner(spine[0], env, depth + 1, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Dir".into(),
                    ));
                };
                let entry_name = self.take_str_metered(
                    self.eval_inner(spine[1], env, depth + 1, task_live)?,
                    "dir_insert_lazy_blob expected Str",
                )?;
                let lazy_v = self.eval_inner(spine[2], env, depth + 1, task_live)?;
                if !matches!(lazy_v, Value::Lazy(_)) {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Lazy Bytes".into(),
                    ));
                }
                self.charge_dir_cow(&dir_arc)?;
                Arc::make_mut(&mut dir_arc)
                    .try_insert(
                        entry_name,
                        LazyArtifact::lazy_eval_blob(Arc::clone(self), lazy_v),
                    )
                    .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir_arc)))
            }
            BuiltinId::DirTabulateLazy if spine.len() == 2 => {
                let n_u64 = self
                    .eval_inner(spine[0], env, depth + 1, task_live)?
                    .as_u64()
                    .ok_or_else(|| {
                        EvalError::TypeError("dir_tabulate_lazy n must be U64".into())
                    })?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = SecondClassFn {
                    slot: self.eval_to_slot(spine[1], env, Usage::Many, depth + 1, task_live)?,
                };
                let pairs = self.parallel_tabulate(n, &sc, depth + 1, task_live)?;
                let mut dir = Dir::new();
                for p in pairs {
                    let Some((name_v, lazy_v)) = p.into_pair() else {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy f must return (Str, Lazy Bytes)".into(),
                        ));
                    };
                    let entry_name =
                        self.take_str_metered(name_v, "dir_tabulate_lazy entry name must be Str")?;
                    if !matches!(lazy_v, Value::Lazy(_)) {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy entry value must be Lazy Bytes".into(),
                        ));
                    }
                    dir.try_insert(
                        entry_name,
                        LazyArtifact::lazy_eval_blob(Arc::clone(self), lazy_v),
                    )
                    .map_err(EvalError::PrimOpError)?;
                }
                Ok(Some(Value::dir(dir)))
            }
            BuiltinId::EqSubst if spine.len() == 6 => Ok(Some(self.eval_inner(
                spine[5],
                env,
                depth + 1,
                task_live,
            )?)),
            BuiltinId::Quot if spine.len() == 2 => Ok(Some(Value::Erased)),
            BuiltinId::QuotMk if spine.len() == 3 => Ok(Some(self.eval_inner(
                spine[2],
                env,
                depth + 1,
                task_live,
            )?)),
            b if is_erased_proof_builtin(b) => Ok(Some(Value::Erased)),
            _ => Ok(None),
        }
    }

    fn charge_dir_cow(&self, dir_arc: &Arc<Dir>) -> Result<(), EvalError> {
        if Arc::strong_count(dir_arc) > 1 {
            let cost = (dir_arc.len() / 8).saturating_add(dir_arc.key_bytes() / 64);
            self.charge_steps(cost.max(1))?;
        }
        Ok(())
    }

    fn take_str_metered(&self, v: Value, err_msg: &str) -> Result<String, EvalError> {
        let Some(arc) = v.into_str_arc() else {
            return Err(EvalError::TypeError(err_msg.into()));
        };
        if Arc::strong_count(&arc) > 1 {
            self.charge_steps(arc.len() / 64)?;
        }
        Ok(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()))
    }

    /// Peel `Pi` parameter multiplicities from `root_ty` into `erased_args`, substituting
    /// intermediate dependent `args` across multi-stage `Pi` spines and non-ground `param_ty`s
    /// without cloning large non-dependent return-type suffixes (`R8-S3-03`, `R9-S3-04`, `R10-S3-03`, `R11-S3-04`).
    fn peel_pi_erased_args<'a>(
        &'a self,
        mut cur_root: UnfoldTerm<'_>,
        args: &[&Term],
        erased_args: &mut [bool],
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
    ) -> Result<(), EvalError> {
        let saved = scope.len();
        let mut arg_idx = 0usize;
        let mut pending_start = 0usize;
        let mut unfold_steps = 0usize;
        while arg_idx < erased_args.len() {
            let mut cur_ref: &Term = cur_root.as_ref();
            let next_root: Option<UnfoldTerm<'_>> = loop {
                if arg_idx >= erased_args.len() {
                    break None;
                }
                match cur_ref {
                    Term::Pi {
                        mult,
                        param_ty,
                        body_ty,
                        ..
                    } => {
                        let inst_param = if pending_start < arg_idx
                            && !is_ground_non_dep_ty(param_ty)
                            && arg_idx <= args.len()
                        {
                            let mut owned = Vec::with_capacity(arg_idx - pending_start);
                            let mut ok = true;
                            for a in &args[pending_start..arg_idx] {
                                if self.charge_term_weight_div(a, 16).is_err() {
                                    ok = false;
                                    break;
                                }
                                owned.push((*a).clone());
                            }
                            if ok {
                                self.subst_params_bounded_eval(param_ty, &owned)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let eff_param = inst_param.as_ref().unwrap_or(param_ty);
                        erased_args[arg_idx] = *mult == Usage::Zero
                            || if let Some(ref inst) = inst_param {
                                let tail = scope.split_off(saved);
                                let res = self.is_erased_type_in_scope(inst, 16, scope, env);
                                scope.extend_tail(tail);
                                res
                            } else {
                                self.is_erased_type_in_scope(param_ty, 16, scope, env)
                            };
                        if self.check_step_budget().is_err() {
                            scope.truncate(saved);
                            return self.check_step_budget();
                        }
                        let is_pf = self.is_prop_family_binder(eff_param, 8);
                        let p_hint = self.local_ty_shared(param_ty);
                        scope.push(erased_args[arg_idx], p_hint, is_pf);
                        arg_idx += 1;
                        cur_ref = body_ty;
                    }
                    other => {
                        unfold_steps += 1;
                        if unfold_steps > 32 {
                            break None;
                        }
                        if pending_start < arg_idx && arg_idx <= args.len() {
                            let mut owned = Vec::with_capacity(arg_idx - pending_start);
                            let mut ok = true;
                            for a in &args[pending_start..arg_idx] {
                                if self.charge_term_weight_div(a, 16).is_err() {
                                    ok = false;
                                    break;
                                }
                                owned.push((*a).clone());
                            }
                            if !ok {
                                scope.truncate(saved);
                                return self.check_step_budget();
                            }
                            let Some(inst) = self.subst_params_bounded_eval(other, &owned) else {
                                break None;
                            };
                            pending_start = arg_idx;
                            scope.truncate(saved);
                            let u = self.unfold_type_head(&inst, 16);
                            if self.check_step_budget().is_err() {
                                return self.check_step_budget();
                            }
                            break Some(UnfoldTerm::Owned(u.into_owned()));
                        }
                        if !is_unfold_redex(other) {
                            break None;
                        }
                        let u = self.unfold_type_head(other, 16);
                        if self.check_step_budget().is_err() {
                            scope.truncate(saved);
                            return self.check_step_budget();
                        }
                        match u {
                            UnfoldTerm::Shared(a) => break Some(UnfoldTerm::Shared(a)),
                            UnfoldTerm::Owned(t) => break Some(UnfoldTerm::Owned(t)),
                            UnfoldTerm::Borrowed(_) => break None,
                        }
                    }
                }
            };
            match next_root {
                Some(nr) => cur_root = nr,
                None => break,
            }
        }
        scope.truncate(saved);
        Ok(())
    }

    /// Collect all free de Bruijn indices into `env` mentioned in a **runtime-evaluated**
    /// (non-`0`-erased) position in `root` in a single **iterative**, metered pass (`AUD-063`,
    /// `R2-S3-09`, `R4-S3-04`, `R7-S3-02`, `R7-S3-04`, `R7-S3-05`, `R8-S3-02`, `R8-S3-03`,
    /// `R9-S3-04`, `R10-S3-02..04`) — O(1) Rust stack!
    #[inline(never)]
    fn collect_runtime_free_vars(
        &self,
        root: &Term,
        env: &[EnvSlot],
    ) -> Result<HashSet<usize>, EvalError> {
        enum FreeVarAction<'a> {
            Visit(&'a Term),
            PopTo(usize),
            PushEntry(bool, LocalTy<'a>, bool),
            PushEntries(Vec<(bool, LocalTy<'a>, bool)>),
            PushFalses(usize),
            BorrowObs(&'a Term, &'a Term),
        }

        let mut out = HashSet::new();
        let mut scope = ErasureScope::new();
        if self.is_erased_proof_term_in_scope(root, env, 8, &mut scope) {
            self.check_step_budget()?;
            return Ok(out);
        }
        self.check_step_budget()?;

        let mut stack: Vec<FreeVarAction<'_>> = vec![FreeVarAction::Visit(root)];
        let mut visited = 0usize;

        while let Some(action) = stack.pop() {
            match action {
                FreeVarAction::PopTo(n) => {
                    scope.truncate(n);
                    continue;
                }
                FreeVarAction::PushEntry(b, ty, pf) => {
                    scope.push(b, ty, pf);
                    continue;
                }
                FreeVarAction::PushEntries(entries) => {
                    for (b, ty, pf) in entries {
                        scope.push(b, ty, pf);
                    }
                    continue;
                }
                FreeVarAction::PushFalses(k) => {
                    scope.push_falses(k);
                    continue;
                }
                FreeVarAction::BorrowObs(target, obs) => {
                    let target_e = self.is_erased_proof_term_in_scope(target, env, 8, &mut scope);
                    self.check_step_budget()?;
                    let target_pf = self.is_prop_family_term_in_scope(target, env, &mut scope, 4);
                    let target_ty = self
                        .infer_erasure_type_hint(target, env, &mut scope, 6)
                        .map(|u| match u {
                            UnfoldTerm::Borrowed(t) => LocalTy::Borrowed(t),
                            UnfoldTerm::Shared(a) => LocalTy::Shared(a),
                            UnfoldTerm::Owned(t) => LocalTy::Shared(Arc::new(t)),
                        })
                        .unwrap_or(LocalTy::None);
                    scope.push(target_e, target_ty, target_pf);
                    let obs_erased = self.is_erased_proof_term_in_scope(obs, env, 8, &mut scope);
                    self.check_step_budget()?;
                    let obs_pf = self.is_prop_family_term_in_scope(obs, env, &mut scope, 4);
                    let obs_ty = self
                        .infer_erasure_type_hint(obs, env, &mut scope, 6)
                        .and_then(|u| self.shift_bounded_eval(u.as_ref(), -1))
                        .and_then(|t| self.shift_bounded_eval(&t, 1))
                        .map(|t| LocalTy::Shared(Arc::new(t)))
                        .unwrap_or(LocalTy::None);
                    self.check_step_budget()?;
                    stack.push(FreeVarAction::PushEntry(obs_erased, obs_ty, obs_pf));
                    if !obs_erased {
                        stack.push(FreeVarAction::Visit(obs));
                    }
                    continue;
                }
                FreeVarAction::Visit(term) => {
                    visited = visited.saturating_add(1);
                    if visited.is_multiple_of(16) {
                        self.charge_steps(1)?;
                    }
                    match term {
                        Term::Sort(_)
                        | Term::UnitTy
                        | Term::BoolTy
                        | Term::IntTy(_)
                        | Term::StrTy
                        | Term::BytesTy
                        | Term::ArrayTy { .. }
                        | Term::LazyTy(_)
                        | Term::BorrowTy(_)
                        | Term::IsFlat(_)
                        | Term::FlatProof(_)
                        | Term::DataTy { .. }
                        | Term::Pi { .. }
                        | Term::Sigma { .. }
                        | Term::Eq { .. }
                        | Term::Refl { .. }
                        | Term::UnitVal
                        | Term::BoolVal(_)
                        | Term::IntVal(_, _)
                        | Term::StrVal(_)
                        | Term::BytesVal(_)
                        | Term::Global(_) => {}
                        Term::Var(i) => {
                            let cutoff = scope.len();
                            if let Some(free_idx) = i.checked_sub(cutoff)
                                && free_idx < env.len()
                            {
                                out.insert(free_idx);
                            }
                        }
                        Term::Lam {
                            mult,
                            param_ty,
                            body,
                        } => {
                            let erased =
                                self.is_erased_proof_term_in_scope(term, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if !erased {
                                let is_e = *mult == Usage::Zero
                                    || self.is_erased_type_in_scope(param_ty, 16, &mut scope, env);
                                self.check_step_budget()?;
                                let is_pf = self.is_prop_family_binder(param_ty, 8);
                                self.check_step_budget()?;
                                stack.push(FreeVarAction::PopTo(scope.len()));
                                scope.push(is_e, LocalTy::Borrowed(param_ty), is_pf);
                                stack.push(FreeVarAction::Visit(body));
                            }
                        }
                        Term::Rec {
                            mult,
                            index_params,
                            arg_ty,
                            ret_ty,
                            body,
                        } => {
                            let erased = self.is_rec_ret_erased(
                                index_params,
                                arg_ty,
                                ret_ty,
                                &mut scope,
                                env,
                                16,
                            );
                            self.check_step_budget()?;
                            if !erased {
                                for (_, ity) in index_params {
                                    self.charge_term_weight_div(ity, 16)?;
                                }
                                self.charge_term_weight_div(arg_ty, 16)?;
                                self.charge_term_weight_div(ret_ty, 16)?;
                                let rec_ty = LocalTy::Shared(Arc::new(Self::build_rec_pi(
                                    index_params,
                                    *mult,
                                    arg_ty,
                                    ret_ty,
                                )));
                                stack.push(FreeVarAction::PopTo(scope.len()));
                                scope.push(false, rec_ty, false);
                                for (im, ity) in index_params {
                                    let ie = *im == Usage::Zero
                                        || self.is_erased_type_in_scope(ity, 16, &mut scope, env);
                                    self.check_step_budget()?;
                                    let ipf = self.is_prop_family_binder(ity, 8);
                                    self.check_step_budget()?;
                                    let shifted_ity = self
                                        .shift_bounded_eval(ity, 1)
                                        .map(|t| LocalTy::Shared(Arc::new(t)))
                                        .unwrap_or(LocalTy::None);
                                    scope.push(ie, shifted_ity, ipf);
                                }
                                let arg_e = *mult == Usage::Zero
                                    || self.is_erased_type_in_scope(arg_ty, 16, &mut scope, env);
                                self.check_step_budget()?;
                                let arg_pf = self.is_prop_family_binder(arg_ty, 8);
                                self.check_step_budget()?;
                                let shifted_arg_ty = self
                                    .shift_bounded_eval(arg_ty, 1)
                                    .map(|t| LocalTy::Shared(Arc::new(t)))
                                    .unwrap_or(LocalTy::None);
                                scope.push(arg_e, shifted_arg_ty, arg_pf);
                                stack.push(FreeVarAction::Visit(body));
                            }
                        }
                        Term::App { .. } => {
                            let erased =
                                self.is_erased_proof_term_in_scope(term, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if erased {
                                continue;
                            }
                            let mut spine: Vec<&Term> = Vec::new();
                            let mut head = term;
                            while let Term::App { fun, arg } = head {
                                spine.push(arg);
                                head = fun;
                            }
                            spine.reverse();
                            let mut erased_args: Vec<bool> = vec![false; spine.len()];
                            match head {
                                Term::Global(key) => {
                                    if let GlobalKey::Builtin(b) = key
                                        && is_erased_proof_builtin(*b)
                                    {
                                        erased_args.fill(true);
                                    } else if let GlobalKey::Builtin(b) = key
                                        && let Some((_, mask)) = builtin_spec(*b)
                                    {
                                        for (i, slot) in erased_args.iter_mut().enumerate() {
                                            if i < 32 && (mask & (1u32 << i)) != 0 {
                                                *slot = true;
                                            }
                                        }
                                    } else if let Some(contract) = self.lookup_slot_contract(key) {
                                        self.peel_pi_erased_args(
                                            UnfoldTerm::Borrowed(contract),
                                            &spine,
                                            &mut erased_args,
                                            &mut scope,
                                            env,
                                        )?;
                                    }
                                }
                                Term::Lam { .. } => {
                                    let saved = scope.len();
                                    let mut cur = head;
                                    let mut idx = 0usize;
                                    while idx < erased_args.len() {
                                        if let Term::Lam {
                                            mult,
                                            param_ty,
                                            body,
                                        } = cur
                                        {
                                            let inst_param = if idx > 0
                                                && !is_ground_non_dep_ty(param_ty)
                                            {
                                                let mut owned = Vec::with_capacity(idx);
                                                let mut ok = true;
                                                for a in &spine[..idx] {
                                                    if self.charge_term_weight_div(a, 16).is_err() {
                                                        ok = false;
                                                        break;
                                                    }
                                                    owned.push((*a).clone());
                                                }
                                                if ok {
                                                    self.subst_params_bounded_eval(param_ty, &owned)
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            };
                                            let eff_param = inst_param.as_ref().unwrap_or(param_ty);
                                            let is_e = *mult == Usage::Zero
                                                || if let Some(ref inst) = inst_param {
                                                    let tail = scope.split_off(saved);
                                                    let res = self.is_erased_type_in_scope(
                                                        inst, 16, &mut scope, env,
                                                    );
                                                    scope.extend_tail(tail);
                                                    res
                                                } else {
                                                    self.is_erased_type_in_scope(
                                                        param_ty, 16, &mut scope, env,
                                                    )
                                                };
                                            self.check_step_budget()?;
                                            let is_pf = self.is_prop_family_binder(eff_param, 8);
                                            self.check_step_budget()?;
                                            erased_args[idx] = is_e;
                                            scope.push(is_e, LocalTy::Borrowed(param_ty), is_pf);
                                            idx += 1;
                                            cur = body;
                                        } else {
                                            if let Some(rem_ty) = self
                                                .infer_erasure_type_hint(cur, env, &mut scope, 6)
                                            {
                                                if idx == 0 {
                                                    self.peel_pi_erased_args(
                                                        rem_ty,
                                                        &spine[idx..],
                                                        &mut erased_args[idx..],
                                                        &mut scope,
                                                        env,
                                                    )?;
                                                } else {
                                                    let mut owned = Vec::with_capacity(idx);
                                                    let mut ok = true;
                                                    for a in &spine[..idx] {
                                                        if self
                                                            .charge_term_weight_div(a, 16)
                                                            .is_err()
                                                        {
                                                            ok = false;
                                                            break;
                                                        }
                                                        owned.push((*a).clone());
                                                    }
                                                    if ok
                                                        && let Some(inst_rem) = self
                                                            .subst_params_bounded_eval(
                                                                rem_ty.as_ref(),
                                                                &owned,
                                                            )
                                                    {
                                                        scope.truncate(saved);
                                                        self.peel_pi_erased_args(
                                                            UnfoldTerm::Owned(inst_rem),
                                                            &spine[idx..],
                                                            &mut erased_args[idx..],
                                                            &mut scope,
                                                            env,
                                                        )?;
                                                    }
                                                }
                                            }
                                            break;
                                        }
                                    }
                                    scope.truncate(saved);
                                }
                                Term::Rec {
                                    mult,
                                    index_params,
                                    arg_ty,
                                    ret_ty,
                                    body,
                                } => {
                                    let saved = scope.len();
                                    let q = index_params.len();
                                    for (j, (im, ity)) in index_params.iter().enumerate() {
                                        if let Some(slot) = erased_args.get_mut(j) {
                                            *slot = *im == Usage::Zero
                                                || self.is_erased_type_in_scope(
                                                    ity, 16, &mut scope, env,
                                                );
                                            self.check_step_budget()?;
                                        }
                                    }
                                    if let Some(arg_slot) = erased_args.get_mut(q) {
                                        *arg_slot = *mult == Usage::Zero
                                            || self.is_erased_type_in_scope(
                                                arg_ty, 16, &mut scope, env,
                                            );
                                        self.check_step_budget()?;
                                    }
                                    if erased_args.len() > q + 1 {
                                        let arg_pf = self.is_prop_family_binder(arg_ty, 8);
                                        self.check_step_budget()?;
                                        for (_, ity) in index_params {
                                            self.charge_term_weight_div(ity, 16)?;
                                        }
                                        self.charge_term_weight_div(arg_ty, 16)?;
                                        self.charge_term_weight_div(ret_ty, 16)?;
                                        let rec_ty = LocalTy::Shared(Arc::new(Self::build_rec_pi(
                                            index_params,
                                            *mult,
                                            arg_ty,
                                            ret_ty,
                                        )));
                                        let shifted_arg_ty = self
                                            .shift_bounded_eval(arg_ty, 1)
                                            .map(|t| LocalTy::Shared(Arc::new(t)))
                                            .unwrap_or(LocalTy::None);
                                        scope.push(false, rec_ty, false);
                                        for (j, (_, ity)) in index_params.iter().enumerate() {
                                            let ipf = self.is_prop_family_binder(ity, 8);
                                            let s_ity = self
                                                .shift_bounded_eval(ity, 1)
                                                .map(|t| LocalTy::Shared(Arc::new(t)))
                                                .unwrap_or(LocalTy::None);
                                            scope.push(erased_args[j], s_ity, ipf);
                                        }
                                        scope.push(erased_args[q], shifted_arg_ty, arg_pf);
                                        let mut cur = body.as_ref();
                                        let mut idx = q + 1;
                                        while idx < erased_args.len() {
                                            if let Term::Lam {
                                                mult,
                                                param_ty,
                                                body,
                                            } = cur
                                            {
                                                let is_e = *mult == Usage::Zero
                                                    || self.is_erased_type_in_scope(
                                                        param_ty, 16, &mut scope, env,
                                                    );
                                                self.check_step_budget()?;
                                                let is_pf = self.is_prop_family_binder(param_ty, 8);
                                                self.check_step_budget()?;
                                                erased_args[idx] = is_e;
                                                scope.push(
                                                    is_e,
                                                    LocalTy::Borrowed(param_ty),
                                                    is_pf,
                                                );
                                                idx += 1;
                                                cur = body;
                                            } else {
                                                if let Some(rem_ty) = self.infer_erasure_type_hint(
                                                    cur, env, &mut scope, 6,
                                                ) && let Ok(delta) = isize::try_from(idx + 1)
                                                {
                                                    let mut shifted =
                                                        Vec::with_capacity(spine.len() - idx);
                                                    let mut ok = true;
                                                    for a in &spine[idx..] {
                                                        if let Some(sa) =
                                                            self.shift_bounded_eval(a, delta)
                                                        {
                                                            shifted.push(sa);
                                                        } else {
                                                            ok = false;
                                                            break;
                                                        }
                                                    }
                                                    if ok {
                                                        let shifted_refs: Vec<&Term> =
                                                            shifted.iter().collect();
                                                        self.peel_pi_erased_args(
                                                            rem_ty,
                                                            &shifted_refs,
                                                            &mut erased_args[idx..],
                                                            &mut scope,
                                                            env,
                                                        )?;
                                                    }
                                                }
                                                break;
                                            }
                                        }
                                        scope.truncate(saved);
                                    }
                                }
                                other => {
                                    if let Some(head_ty) =
                                        self.infer_erasure_type_hint(other, env, &mut scope, 6)
                                    {
                                        self.peel_pi_erased_args(
                                            head_ty,
                                            &spine,
                                            &mut erased_args,
                                            &mut scope,
                                            env,
                                        )?;
                                    }
                                }
                            }
                            for (a, is_erased) in spine.into_iter().zip(erased_args).rev() {
                                if !is_erased {
                                    stack.push(FreeVarAction::Visit(a));
                                }
                            }
                            stack.push(FreeVarAction::Visit(head));
                        }
                        Term::Let { .. } => {
                            let saved = scope.len();
                            let mut lets: Vec<(bool, &Term, &Term, bool)> = Vec::new();
                            let mut cur = term;
                            while let Term::Let {
                                mult,
                                ty,
                                val,
                                body,
                            } = cur
                            {
                                visited = visited.saturating_add(1);
                                if visited.is_multiple_of(16) {
                                    self.charge_steps(1)?;
                                }
                                let val_erased = *mult == Usage::Zero
                                    || self.is_erased_type_in_scope(ty, 16, &mut scope, env);
                                self.check_step_budget()?;
                                let is_pf = self.is_prop_family_binder(ty, 8);
                                self.check_step_budget()?;
                                scope.push(val_erased, LocalTy::Borrowed(ty), is_pf);
                                lets.push((val_erased, ty, val, is_pf));
                                cur = body;
                            }
                            scope.truncate(saved);
                            stack.push(FreeVarAction::PopTo(saved));
                            stack.push(FreeVarAction::Visit(cur));
                            for (val_erased, ty, val, is_pf) in lets.into_iter().rev() {
                                stack.push(FreeVarAction::PushEntry(
                                    val_erased,
                                    LocalTy::Borrowed(ty),
                                    is_pf,
                                ));
                                if !val_erased {
                                    stack.push(FreeVarAction::Visit(val));
                                }
                            }
                        }
                        Term::Pair {
                            fst_mult,
                            fst,
                            snd,
                            sigma_ty,
                        } => {
                            let u = self.unfold_type_head(sigma_ty, 16);
                            self.check_step_budget()?;
                            let fst_erased = *fst_mult == Usage::Zero
                                || matches!(u.as_ref(), Term::Sigma { fst_ty, .. } if self.is_erased_type_in_scope(fst_ty, 16, &mut scope, env))
                                || self.is_erased_proof_term_in_scope(fst, env, 8, &mut scope);
                            self.check_step_budget()?;
                            let snd_erased = matches!(u.as_ref(), Term::Sigma { snd_ty, .. }
                                if self.subst_top_bounded_eval(snd_ty, fst, 0).is_some_and(|st| self.is_erased_type_in_scope(&st, 16, &mut scope, env)))
                                || self.is_erased_proof_term_in_scope(snd, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if !snd_erased {
                                stack.push(FreeVarAction::Visit(snd));
                            }
                            if !fst_erased {
                                stack.push(FreeVarAction::Visit(fst));
                            }
                        }
                        Term::LetPair { pair, body } => {
                            let pair_e =
                                self.is_erased_proof_term_in_scope(pair, env, 8, &mut scope);
                            self.check_step_budget()?;
                            let entries = if pair_e {
                                vec![(true, LocalTy::None, false), (true, LocalTy::None, false)]
                            } else if let Some(pty) =
                                self.infer_erasure_type_hint(pair, env, &mut scope, 6)
                            {
                                let u = self.unfold_type_head(pty.as_ref(), 8);
                                self.check_step_budget()?;
                                if let Term::Sigma {
                                    fst_mult,
                                    fst_ty,
                                    snd_ty,
                                } = u.as_ref()
                                {
                                    let fe = *fst_mult == Usage::Zero
                                        || self
                                            .is_erased_type_in_scope(fst_ty, 16, &mut scope, env);
                                    let fpf = self.is_prop_family_binder(fst_ty, 8);
                                    let ft_hint = self.local_ty_shared(fst_ty);
                                    scope.push(fe, ft_hint.clone(), fpf);
                                    let se =
                                        self.is_erased_type_in_scope(snd_ty, 16, &mut scope, env);
                                    scope.pop();
                                    let spf = self.is_prop_family_binder(snd_ty, 8);
                                    self.check_step_budget()?;
                                    let st_hint = self.local_ty_shared(snd_ty);
                                    vec![(fe, ft_hint, fpf), (se, st_hint, spf)]
                                } else {
                                    vec![
                                        (false, LocalTy::None, false),
                                        (false, LocalTy::None, false),
                                    ]
                                }
                            } else if let Some(Value::Pair(p)) =
                                self.lookup_env_val(pair, env, scope.len(), 6)
                            {
                                vec![
                                    (p.0.is_erased(), LocalTy::None, p.0.erased_flags().0),
                                    (p.1.is_erased(), LocalTy::None, p.1.erased_flags().0),
                                ]
                            } else {
                                vec![(false, LocalTy::None, false), (false, LocalTy::None, false)]
                            };
                            stack.push(FreeVarAction::PopTo(scope.len()));
                            stack.push(FreeVarAction::Visit(body));
                            stack.push(FreeVarAction::PushEntries(entries));
                            if !pair_e {
                                stack.push(FreeVarAction::Visit(pair));
                            }
                        }
                        Term::If {
                            cond,
                            then_br,
                            else_br,
                        } => {
                            let erased =
                                self.is_erased_proof_term_in_scope(term, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if !erased {
                                stack.push(FreeVarAction::Visit(else_br));
                                stack.push(FreeVarAction::Visit(then_br));
                                stack.push(FreeVarAction::Visit(cond));
                            }
                        }
                        Term::PrimOp {
                            op: PrimOp::IntExact(_, _),
                            args,
                        } => {
                            for a in args.iter().take(2).rev() {
                                stack.push(FreeVarAction::Visit(a));
                            }
                        }
                        Term::PrimOp { args, .. } => {
                            for a in args.iter().rev() {
                                stack.push(FreeVarAction::Visit(a));
                            }
                        }
                        Term::LazyVal(expr) => {
                            let erased =
                                self.is_erased_proof_term_in_scope(term, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if !erased {
                                stack.push(FreeVarAction::Visit(expr));
                            }
                        }
                        Term::Force(expr) => {
                            let erased =
                                self.is_erased_proof_term_in_scope(term, env, 8, &mut scope);
                            self.check_step_budget()?;
                            if !erased {
                                stack.push(FreeVarAction::Visit(expr));
                            }
                        }
                        Term::Ctor {
                            data_name,
                            ctor_idx,
                            type_args,
                            fields,
                        } => {
                            let slot_opt = self.object.slots.get(&SlotPath::from_dotted(data_name));
                            for (i, f) in fields.iter().enumerate().rev() {
                                let erased_field = match slot_opt {
                                    Some(ResolvedSlot::DataDecl { ctors, .. }) => ctors
                                        .get(*ctor_idx)
                                        .and_then(|c| c.fields.get(i))
                                        .is_some_and(|(u, fty)| {
                                            if *u == Usage::Zero {
                                                return true;
                                            }
                                            if type_args.is_empty() {
                                                self.is_erased_type_in_scope(
                                                    fty, 16, &mut scope, env,
                                                )
                                            } else {
                                                self.subst_params_bounded_eval(fty, type_args)
                                                    .is_some_and(|inst| {
                                                        self.is_erased_type_in_scope(
                                                            &inst, 16, &mut scope, env,
                                                        )
                                                    })
                                            }
                                        }),
                                    Some(ResolvedSlot::StructDecl { fields: sfs, .. }) => {
                                        sfs.get(i).is_some_and(|(_, fty)| {
                                            self.is_erased_type_in_scope(fty, 16, &mut scope, env)
                                        })
                                    }
                                    None if data_name.starts_with('{') => {
                                        type_args.get(i).is_some_and(|fty| {
                                            self.is_erased_type_in_scope(fty, 16, &mut scope, env)
                                        })
                                    }
                                    _ => false,
                                };
                                self.check_step_budget()?;
                                let erased_val = erased_field
                                    || self.is_erased_proof_term_in_scope(f, env, 8, &mut scope);
                                self.check_step_budget()?;
                                if !erased_val {
                                    stack.push(FreeVarAction::Visit(f));
                                }
                            }
                        }
                        Term::Match {
                            scrutinee,
                            motive_arity,
                            ret_ty,
                            arms,
                        } => {
                            let ret_erased = if *motive_arity == 0 {
                                self.is_erased_type_in_scope(ret_ty, 16, &mut scope, env)
                            } else {
                                let saved_m = scope.len();
                                scope.push_falses(*motive_arity);
                                let r = self.is_prop_type_in_scope(ret_ty, 16, &mut scope, env);
                                scope.truncate(saved_m);
                                r
                            };
                            self.check_step_budget()?;
                            if ret_erased {
                                continue;
                            }
                            let scrut_data: Option<(String, Vec<Term>)> = self
                                .infer_erasure_type_hint(scrutinee, env, &mut scope, 6)
                                .and_then(|sty| {
                                    let u = self.unfold_type_head(sty.as_ref(), 8);
                                    let u2;
                                    let inner = if let Term::BorrowTy(b) = u.as_ref() {
                                        u2 = self.unfold_type_head(b, 8);
                                        u2.as_ref()
                                    } else {
                                        u.as_ref()
                                    };
                                    if let Term::DataTy { name, args } = inner {
                                        for a in args {
                                            self.charge_term_weight_div(a, 16).ok()?;
                                        }
                                        Some((name.clone(), args.clone()))
                                    } else {
                                        None
                                    }
                                });
                            self.check_step_budget()?;
                            let saved = scope.len();
                            for a in arms.iter().rev() {
                                if a.field_count > 1024 {
                                    return Err(EvalError::StepBudgetExhausted(
                                        self.config.max_steps,
                                    ));
                                }
                                stack.push(FreeVarAction::PopTo(saved));
                                stack.push(FreeVarAction::Visit(&a.body));
                                let arm_entries: Option<Vec<(bool, LocalTy<'_>, bool)>> =
                                    scrut_data.as_ref().and_then(|(dname, targs)| {
                                        if dname.starts_with('{') && targs.len() == a.field_count {
                                            let mut es = Vec::with_capacity(a.field_count);
                                            for (fi, fty) in targs.iter().enumerate() {
                                                let is_e = self.is_erased_type_in_scope(
                                                    fty, 16, &mut scope, env,
                                                );
                                                let is_pf = self.is_prop_family_binder(fty, 8);
                                                let hint = if fi == 0 {
                                                    LocalTy::Shared(Arc::new(fty.clone()))
                                                } else {
                                                    isize::try_from(fi)
                                                        .ok()
                                                        .and_then(|fi_s| {
                                                            self.shift_bounded_eval(fty, fi_s)
                                                        })
                                                        .map(|it| LocalTy::Shared(Arc::new(it)))
                                                        .unwrap_or(LocalTy::None)
                                                };
                                                es.push((is_e, hint, is_pf));
                                            }
                                            return Some(es);
                                        }
                                        match self
                                            .object
                                            .slots
                                            .get(&SlotPath::from_dotted(dname))?
                                        {
                                            ResolvedSlot::DataDecl { params, ctors, .. } => {
                                                let ctor = ctors.get(a.ctor_idx)?;
                                                if ctor.fields.len() != a.field_count {
                                                    return None;
                                                }
                                                let p = params.len().min(targs.len());
                                                let p_args = &targs[..p];
                                                let mut es = Vec::with_capacity(a.field_count);
                                                for (fi, (u, fty)) in ctor.fields.iter().enumerate()
                                                {
                                                    let inst_opt = self
                                                        .subst_params_under_binders_eval(
                                                            fty, p_args, fi,
                                                        );
                                                    let is_e = *u == Usage::Zero
                                                        || inst_opt.as_ref().is_some_and(|it| {
                                                            self.is_erased_type_in_scope(
                                                                it, 16, &mut scope, env,
                                                            )
                                                        });
                                                    let is_pf =
                                                        inst_opt.as_ref().is_some_and(|it| {
                                                            self.is_prop_family_binder(it, 8)
                                                        });
                                                    let hint = inst_opt
                                                        .map(|it| LocalTy::Shared(Arc::new(it)))
                                                        .unwrap_or(LocalTy::None);
                                                    es.push((is_e, hint, is_pf));
                                                }
                                                Some(es)
                                            }
                                            ResolvedSlot::StructDecl { fields: sfs, .. }
                                                if sfs.len() == a.field_count =>
                                            {
                                                let mut es = Vec::with_capacity(a.field_count);
                                                for (_, fty) in sfs {
                                                    let is_e = self.is_erased_type_in_scope(
                                                        fty, 16, &mut scope, env,
                                                    );
                                                    let is_pf = self.is_prop_family_binder(fty, 8);
                                                    es.push((is_e, LocalTy::Borrowed(fty), is_pf));
                                                }
                                                Some(es)
                                            }
                                            _ => None,
                                        }
                                    });
                                self.check_step_budget()?;
                                if let Some(es) = arm_entries {
                                    stack.push(FreeVarAction::PushEntries(es));
                                } else {
                                    stack.push(FreeVarAction::PushFalses(a.field_count));
                                }
                            }
                            stack.push(FreeVarAction::Visit(scrutinee));
                        }
                        Term::Borrow { target, obs, cont } => {
                            stack.push(FreeVarAction::PopTo(scope.len()));
                            stack.push(FreeVarAction::Visit(cont));
                            stack.push(FreeVarAction::BorrowObs(target, obs));
                            stack.push(FreeVarAction::Visit(target));
                        }
                        Term::TryAlt { primary, fallback } => {
                            stack.push(FreeVarAction::Visit(fallback));
                            stack.push(FreeVarAction::Visit(primary));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn parallel_tabulate(
        self: &Arc<Self>,
        n: usize,
        sc: &SecondClassFn,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Vec<Value>, EvalError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let remaining_steps = self
            .config
            .max_steps
            .saturating_sub(self.steps.load(Ordering::Relaxed));
        if n > remaining_steps {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let guard = if n >= self.config.par_threshold {
            self.acquire_worker_slots(
                n.saturating_sub(1)
                    .min(self.config.threads.saturating_sub(1)),
            )
        } else {
            self.acquire_worker_slots(0)
        };
        let workers = guard.reserved + 1;
        if workers <= 1 {
            let mut out = Vec::with_capacity(n.min(4096));
            for i in 0..n {
                out.push(self.invoke_sc(
                    sc,
                    vec![Value::Int(IntKind::U64, i as u64)],
                    depth,
                    task_live,
                )?);
            }
            return Ok(out);
        }
        let chunk_sz = n.div_ceil(workers);
        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < n {
                let end = start.saturating_add(chunk_sz).min(n);
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut wl = 0usize;
                    let mut local = Vec::with_capacity((end - start).min(4096));
                    for i in start..end {
                        match me.invoke_sc(
                            sc,
                            vec![Value::Int(IntKind::U64, i as u64)],
                            depth,
                            &mut wl,
                        ) {
                            Ok(v) => local.push(v),
                            Err(e) => return (Err(e), wl),
                        }
                    }
                    (Ok(local), wl)
                }));
                start = end;
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (
                            Err(EvalError::PrimOpError("tabulate worker panicked".into())),
                            0,
                        )
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(n.min(4096));
        let mut first_err = None;
        for (res, wl) in parts {
            *task_live = task_live.saturating_add(wl);
            match res {
                Ok(v) if first_err.is_none() => out.extend(v),
                Ok(_) => {}
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(out)
    }

    fn parallel_map(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        sc: &SecondClassFn,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Vec<Value>, EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let guard = if n >= self.config.par_threshold {
            self.acquire_worker_slots(
                n.saturating_sub(1)
                    .min(self.config.threads.saturating_sub(1)),
            )
        } else {
            self.acquire_worker_slots(0)
        };
        let workers = guard.reserved + 1;
        if workers <= 1 {
            let mut out = Vec::with_capacity(n.min(4096));
            for i in 0..n {
                out.push(self.invoke_sc(sc, vec![buf.get(i).unwrap()], depth, task_live)?);
            }
            return Ok(out);
        }
        let chunk_sz = n.div_ceil(workers);
        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < n {
                let end = start.saturating_add(chunk_sz).min(n);
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut wl = 0usize;
                    let mut local = Vec::with_capacity((end - start).min(4096));
                    for i in start..end {
                        match me.invoke_sc(sc, vec![buf.get(i).unwrap()], depth, &mut wl) {
                            Ok(v) => local.push(v),
                            Err(e) => return (Err(e), wl),
                        }
                    }
                    (Ok(local), wl)
                }));
                start = end;
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (Err(EvalError::PrimOpError("map worker panicked".into())), 0)
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(n.min(4096));
        let mut first_err = None;
        for (res, wl) in parts {
            *task_live = task_live.saturating_add(wl);
            match res {
                Ok(v) if first_err.is_none() => out.extend(v),
                Ok(_) => {}
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(out)
    }

    fn parallel_reduce(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        empty: Value,
        sc: &SecondClassFn,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok(empty);
        }
        let guard = if n >= self.config.par_threshold {
            self.acquire_worker_slots(
                n.saturating_sub(1)
                    .min(self.config.threads.saturating_sub(1)),
            )
        } else {
            self.acquire_worker_slots(0)
        };
        let workers = guard.reserved + 1;
        if workers <= 1 {
            let mut acc = buf.get(0).unwrap();
            for i in 1..n {
                acc = self.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, task_live)?;
            }
            return Ok(acc);
        }
        let chunk_sz = n.div_ceil(workers);
        let partials: Vec<(Result<Value, EvalError>, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < n {
                let end = start.saturating_add(chunk_sz).min(n);
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut wl = 0usize;
                    let mut acc = buf.get(start).unwrap();
                    for i in (start + 1)..end {
                        match me.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, &mut wl) {
                            Ok(v) => acc = v,
                            Err(e) => return (Err(e), wl),
                        }
                    }
                    (Ok(acc), wl)
                }));
                start = end;
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (
                            Err(EvalError::PrimOpError("reduce worker panicked".into())),
                            0,
                        )
                    })
                })
                .collect()
        });
        let mut vals = Vec::with_capacity(partials.len());
        let mut first_err = None;
        for (res, wl) in partials {
            *task_live = task_live.saturating_add(wl);
            match res {
                Ok(v) if first_err.is_none() => vals.push(v),
                Ok(_) => {}
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        let mut it = vals.into_iter();
        let mut total = it.next().unwrap();
        for p in it {
            total = self.invoke_sc(sc, vec![total, p], depth, task_live)?;
        }
        Ok(total)
    }

    /// Two-pass Blelloch-style parallel exclusive prefix sum (`scan`) over any `Monoid`.
    fn parallel_scan(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        empty: Value,
        sc: &SecondClassFn,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(Vec<Value>, Value), EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok((Vec::new(), empty));
        }
        let guard = if n >= self.config.par_threshold {
            self.acquire_worker_slots(
                n.saturating_sub(1)
                    .min(self.config.threads.saturating_sub(1)),
            )
        } else {
            self.acquire_worker_slots(0)
        };
        let workers = guard.reserved + 1;
        if workers <= 1 {
            let mut prefixes = Vec::with_capacity(n.min(4096));
            let mut acc = empty;
            for i in 0..n {
                prefixes.push(acc.clone());
                acc = self.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, task_live)?;
            }
            return Ok((prefixes, acc));
        }

        let chunk_sz = n.div_ceil(workers);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < n {
            let end = start.saturating_add(chunk_sz).min(n);
            ranges.push((start, end));
            start = end;
        }

        let chunk_sums: Vec<(Result<Value, EvalError>, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            for &(start, end) in &ranges {
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut wl = 0usize;
                    let mut acc = buf.get(start).unwrap();
                    for i in (start + 1)..end {
                        match me.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, &mut wl) {
                            Ok(v) => acc = v,
                            Err(e) => return (Err(e), wl),
                        }
                    }
                    (Ok(acc), wl)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (Err(EvalError::PrimOpError("scan pass1 panicked".into())), 0)
                    })
                })
                .collect()
        });

        let mut chunk_offsets = Vec::with_capacity(ranges.len());
        let mut running = empty;
        let mut first_err = None;
        for (res, wl) in chunk_sums {
            *task_live = task_live.saturating_add(wl);
            match res {
                Ok(v) if first_err.is_none() => {
                    chunk_offsets.push(running.clone());
                    match self.invoke_sc(sc, vec![running, v], depth, task_live) {
                        Ok(next) => running = next,
                        Err(e) => {
                            running = Value::Erased;
                            first_err = Some(e);
                        }
                    }
                }
                Ok(_) => {}
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        let total = running;

        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            for (&(start, end), offset) in ranges.iter().zip(chunk_offsets) {
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut wl = 0usize;
                    let mut local = Vec::with_capacity((end - start).min(4096));
                    let mut acc = offset;
                    for i in start..end {
                        local.push(acc.clone());
                        match me.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, &mut wl) {
                            Ok(v) => acc = v,
                            Err(e) => return (Err(e), wl),
                        }
                    }
                    (Ok(local), wl)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (Err(EvalError::PrimOpError("scan pass2 panicked".into())), 0)
                    })
                })
                .collect()
        });

        let mut out = Vec::with_capacity(n.min(4096));
        let mut first_err2 = None;
        for (res, wl) in parts {
            *task_live = task_live.saturating_add(wl);
            match res {
                Ok(v) if first_err2.is_none() => out.extend(v),
                Ok(_) => {}
                Err(e) if first_err2.is_none() => first_err2 = Some(e),
                Err(_) => {}
            }
        }
        if let Some(e) = first_err2 {
            return Err(e);
        }
        Ok((out, total))
    }
}

/// Conservatively count runtime occurrences of de Bruijn variable `target` in `term`
/// (capped at 2: `0`, `1`, or `>= 2`), bounded by `max_nodes` visited AST nodes and `depth <= 128`
/// (`R3-S3-01`, `R7-S3-03`). Returns `(uses <= 1, visited_nodes)`; conservatively returns
/// `(false, visited)` on budget exhaustion so linear moves fall back cleanly to metered CoW.
fn runtime_var_uses_at_most_one_bounded(
    term: &Term,
    target: usize,
    saturated_lams: usize,
    max_nodes: usize,
) -> (bool, usize) {
    fn count_uses(
        term: &Term,
        target: usize,
        sat_lams: usize,
        visited: &mut usize,
        max_nodes: usize,
        depth: usize,
    ) -> usize {
        *visited = visited.saturating_add(1);
        if *visited > max_nodes || depth == 0 {
            return 2;
        }
        match term {
            Term::Sort(_)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::DataTy { .. }
            | Term::Pi { .. }
            | Term::Sigma { .. }
            | Term::Eq { .. }
            | Term::Refl { .. }
            | Term::UnitVal
            | Term::BoolVal(_)
            | Term::IntVal(_, _)
            | Term::StrVal(_)
            | Term::BytesVal(_)
            | Term::Global(_) => 0,
            Term::Var(i) => usize::from(*i == target),
            Term::Lam { body, .. } => {
                if sat_lams > 0 {
                    // Curried parameter immediately saturated in this same call: invoked once!
                    target.checked_add(1).map_or(2, |t| {
                        count_uses(body, t, sat_lams - 1, visited, max_nodes, depth - 1)
                    })
                } else if target
                    .checked_add(1)
                    .is_none_or(|t| count_uses(body, t, 0, visited, max_nodes, depth - 1) > 0)
                {
                    2
                } else {
                    0
                }
            }
            Term::Rec {
                index_params, body, ..
            } => {
                if target
                    .checked_add(index_params.len().saturating_add(2))
                    .is_none_or(|t| count_uses(body, t, 0, visited, max_nodes, depth - 1) > 0)
                {
                    2
                } else {
                    0
                }
            }
            Term::LazyVal(inner) => {
                if count_uses(inner, target, 0, visited, max_nodes, depth - 1) > 0 {
                    2
                } else {
                    0
                }
            }
            Term::App { .. } => {
                let mut spine = Vec::new();
                let mut head = term;
                while let Term::App { fun, arg } = head {
                    spine.push(arg.as_ref());
                    head = fun;
                    if spine.len() > max_nodes {
                        return 2;
                    }
                }
                spine.reverse();
                let erased_mask = if let Term::Global(GlobalKey::Builtin(b)) = head {
                    builtin_spec(*b).map(|(_, m)| m).unwrap_or(0)
                } else {
                    0
                };
                let mut total =
                    count_uses(head, target, spine.len(), visited, max_nodes, depth - 1);
                for (i, a) in spine.into_iter().enumerate() {
                    if total >= 2 {
                        return 2;
                    }
                    if i < 32 && (erased_mask & (1u32 << i)) != 0 {
                        continue;
                    }
                    total = total
                        .saturating_add(count_uses(a, target, 0, visited, max_nodes, depth - 1))
                        .min(2);
                }
                total
            }
            Term::Let { .. } => {
                // Iterate flat `Term::Let` spines without consuming Rust stack (`R6-S3-02`, `R7-S3-03`)!
                let mut cur = term;
                let mut cur_target = target;
                let mut total = 0usize;
                while let Term::Let {
                    mult, val, body, ..
                } = cur
                {
                    *visited = visited.saturating_add(1);
                    if *visited > max_nodes {
                        return 2;
                    }
                    if *mult != Usage::Zero {
                        total = total
                            .saturating_add(count_uses(
                                val,
                                cur_target,
                                0,
                                visited,
                                max_nodes,
                                depth - 1,
                            ))
                            .min(2);
                        if total >= 2 {
                            return 2;
                        }
                    }
                    let Some(next_t) = cur_target.checked_add(1) else {
                        return 2;
                    };
                    cur_target = next_t;
                    cur = body;
                }
                total
                    .saturating_add(count_uses(
                        cur,
                        cur_target,
                        sat_lams,
                        visited,
                        max_nodes,
                        depth - 1,
                    ))
                    .min(2)
            }
            Term::Pair {
                fst_mult, fst, snd, ..
            } => {
                let a = if *fst_mult == Usage::Zero {
                    0
                } else {
                    count_uses(fst, target, 0, visited, max_nodes, depth - 1)
                };
                if a >= 2 {
                    return 2;
                }
                a.saturating_add(count_uses(snd, target, 0, visited, max_nodes, depth - 1))
                    .min(2)
            }
            Term::LetPair { pair, body } => {
                let p = count_uses(pair, target, 0, visited, max_nodes, depth - 1);
                if p >= 2 {
                    return 2;
                }
                let b = target.checked_add(2).map_or(2, |t| {
                    count_uses(body, t, sat_lams, visited, max_nodes, depth - 1)
                });
                p.saturating_add(b).min(2)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = count_uses(cond, target, 0, visited, max_nodes, depth - 1);
                if c >= 2 {
                    return 2;
                }
                let br = count_uses(then_br, target, sat_lams, visited, max_nodes, depth - 1).max(
                    count_uses(else_br, target, sat_lams, visited, max_nodes, depth - 1),
                );
                c.saturating_add(br).min(2)
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                let s = count_uses(scrutinee, target, 0, visited, max_nodes, depth - 1);
                if s >= 2 {
                    return 2;
                }
                let mut max_arm = 0usize;
                for arm in arms {
                    let a = target.checked_add(arm.field_count).map_or(2, |t| {
                        count_uses(&arm.body, t, sat_lams, visited, max_nodes, depth - 1)
                    });
                    max_arm = max_arm.max(a);
                    if max_arm >= 2 {
                        break;
                    }
                }
                s.saturating_add(max_arm).min(2)
            }
            Term::Borrow {
                target: bt,
                obs,
                cont,
            } => {
                let a = count_uses(bt, target, 0, visited, max_nodes, depth - 1);
                if a >= 2 {
                    return 2;
                }
                let b = target
                    .checked_add(1)
                    .map_or(2, |t| count_uses(obs, t, 0, visited, max_nodes, depth - 1));
                if a.saturating_add(b) >= 2 {
                    return 2;
                }
                let c = target.checked_add(2).map_or(2, |t| {
                    count_uses(cont, t, sat_lams, visited, max_nodes, depth - 1)
                });
                a.saturating_add(b).saturating_add(c).min(2)
            }
            Term::TryAlt { primary, fallback } => {
                count_uses(primary, target, sat_lams, visited, max_nodes, depth - 1).max(
                    count_uses(fallback, target, sat_lams, visited, max_nodes, depth - 1),
                )
            }
            Term::PrimOp {
                op: PrimOp::IntExact(_, _),
                args,
            } => {
                let mut total = 0usize;
                for a in args.iter().take(2) {
                    total = total
                        .saturating_add(count_uses(a, target, 0, visited, max_nodes, depth - 1))
                        .min(2);
                }
                total
            }
            Term::PrimOp { args, .. } => {
                let mut total = 0usize;
                for a in args {
                    total = total
                        .saturating_add(count_uses(a, target, 0, visited, max_nodes, depth - 1))
                        .min(2);
                    if total >= 2 {
                        return 2;
                    }
                }
                total
            }
            Term::Force(expr) => count_uses(expr, target, 0, visited, max_nodes, depth - 1),
            Term::Ctor { fields, .. } => {
                let mut total = 0usize;
                for f in fields {
                    total = total
                        .saturating_add(count_uses(f, target, 0, visited, max_nodes, depth - 1))
                        .min(2);
                    if total >= 2 {
                        return 2;
                    }
                }
                total
            }
        }
    }
    let mut visited = 0usize;
    let uses = count_uses(term, target, saturated_lams, &mut visited, max_nodes, 128);
    (uses <= 1, visited)
}

/// Iteratively check if `val` transitively holds a `Value::Dir`, memoizing all `Arc`-shared
/// DAG nodes and returning `(has_dir, scanned_nodes)` for step metering (`R2-S3-07`, `R3-S3-05`, `R6-S3-04`).
fn value_contains_dir_with_work(val: &Value) -> (bool, usize) {
    let mut visited: HashSet<(u8, usize)> = HashSet::new();
    let mut stack: Vec<&Value> = vec![val];
    let mut scanned = 0usize;
    while let Some(cur) = stack.pop() {
        scanned = scanned.saturating_add(1);
        match cur {
            Value::Dir(_) => return (true, scanned),
            Value::Pair(ab) => {
                if visited.insert((7, Arc::as_ptr(ab) as usize)) {
                    stack.push(&ab.0);
                    stack.push(&ab.1);
                }
            }
            Value::Data { fields, .. } => {
                if visited.insert((8, Arc::as_ptr(fields) as usize)) {
                    for f in fields.iter() {
                        stack.push(f);
                    }
                }
            }
            Value::Array(buf) => {
                if let ArrayBuf::Generic { items: xs, .. } = buf.as_ref()
                    && visited.insert((9, Arc::as_ptr(buf) as usize))
                {
                    for x in xs {
                        stack.push(x);
                    }
                }
            }
            Value::Lazy(lh) => {
                if visited.insert((10, Arc::as_ptr(lh) as usize)) {
                    for v in &lh.env_data {
                        stack.push(v);
                    }
                }
            }
            _ => {}
        }
    }
    (false, scanned)
}

/// Evaluate a pure `PrimOp` directly on runtime `Value`s (fast path matching `PrimOp::eval_const`).
/// Exhaustive on `PrimOp` (`H1`) so adding a new primitive fails to compile until implemented here.
pub fn eval_prim_value(op: PrimOp, args: &[Value]) -> Result<Value, EvalError> {
    let bad_args = || EvalError::TypeError(format!("PrimOp {op:?} unexpected args"));
    match op {
        PrimOp::IntExact(ok, aop) => {
            let (a, b) = match args {
                [Value::Int(k1, a), Value::Int(k2, b)]
                | [Value::Int(k1, a), Value::Int(k2, b), _]
                    if *k1 == ok && *k2 == ok =>
                {
                    (*a, *b)
                }
                _ => return Err(bad_args()),
            };
            let (na, nb) = (ok.normalize(a), ok.normalize(b));
            match eval_arith_checked(ok, aop, na, nb) {
                Some(r) => Ok(Value::Int(ok, r)),
                None => Err(EvalError::PrimOpError(format!(
                    "exact arithmetic precondition violated for {ok}.{}",
                    aop.name()
                ))),
            }
        }
        PrimOp::IntAddWrap(ok)
        | PrimOp::IntSubWrap(ok)
        | PrimOp::IntMulWrap(ok)
        | PrimOp::IntArithOk(ok, _)
        | PrimOp::IntOpt(ok, _)
        | PrimOp::IntAddCarry(ok)
        | PrimOp::IntSubBorrow(ok)
        | PrimOp::IntMulWide(ok)
        | PrimOp::IntAnd(ok)
        | PrimOp::IntOr(ok)
        | PrimOp::IntXor(ok)
        | PrimOp::IntShl(ok)
        | PrimOp::IntShr(ok)
        | PrimOp::IntEq(ok)
        | PrimOp::IntNe(ok)
        | PrimOp::IntLt(ok)
        | PrimOp::IntLe(ok) => {
            let [Value::Int(k1, a), Value::Int(k2, b)] = args else {
                return Err(bad_args());
            };
            if *k1 != ok || *k2 != ok {
                return Err(EvalError::TypeError(format!(
                    "PrimOp {op:?} int kind mismatch"
                )));
            }
            let (na, nb) = (ok.normalize(*a), ok.normalize(*b));
            let sh = (*b as u32) & (ok.bits() - 1);
            match op {
                PrimOp::IntAddWrap(_) => Ok(Value::Int(ok, ok.normalize(na.wrapping_add(nb)))),
                PrimOp::IntSubWrap(_) => Ok(Value::Int(ok, ok.normalize(na.wrapping_sub(nb)))),
                PrimOp::IntMulWrap(_) => Ok(Value::Int(ok, ok.normalize(na.wrapping_mul(nb)))),
                PrimOp::IntArithOk(_, aop) => {
                    Ok(Value::Bool(eval_arith_checked(ok, aop, na, nb).is_some()))
                }
                PrimOp::IntOpt(_, aop) => {
                    let (flag, val) = match eval_arith_checked(ok, aop, na, nb) {
                        Some(r) => (true, r),
                        None => (false, 0),
                    };
                    Ok(Value::pair(Value::Bool(flag), Value::Int(ok, val)))
                }
                PrimOp::IntAddCarry(_) => {
                    let (c, r) = eval_add_carry(ok, na, nb);
                    Ok(Value::pair(Value::Bool(c), Value::Int(ok, r)))
                }
                PrimOp::IntSubBorrow(_) => {
                    let (b_flag, r) = eval_sub_borrow(ok, na, nb);
                    Ok(Value::pair(Value::Bool(b_flag), Value::Int(ok, r)))
                }
                PrimOp::IntMulWide(_) => {
                    let (hi, lo) = eval_mul_wide(ok, na, nb);
                    Ok(Value::pair(
                        Value::Int(ok, hi),
                        Value::Int(ok.unsigned_kind(), lo),
                    ))
                }
                PrimOp::IntAnd(_) => Ok(Value::Int(ok, na & nb)),
                PrimOp::IntOr(_) => Ok(Value::Int(ok, na | nb)),
                PrimOp::IntXor(_) => Ok(Value::Int(ok, na ^ nb)),
                PrimOp::IntShl(_) => Ok(Value::Int(ok, ok.normalize(na.wrapping_shl(sh)))),
                PrimOp::IntShr(_) => {
                    let r = if ok.is_signed() {
                        (ok.as_i64(na) >> sh) as u64
                    } else {
                        na >> sh
                    };
                    Ok(Value::Int(ok, ok.normalize(r)))
                }
                PrimOp::IntEq(_) => Ok(Value::Bool(na == nb)),
                PrimOp::IntNe(_) => Ok(Value::Bool(na != nb)),
                PrimOp::IntLt(_) => Ok(Value::Bool(if ok.is_signed() {
                    ok.as_i64(na) < ok.as_i64(nb)
                } else {
                    na < nb
                })),
                PrimOp::IntLe(_) => Ok(Value::Bool(if ok.is_signed() {
                    ok.as_i64(na) <= ok.as_i64(nb)
                } else {
                    na <= nb
                })),
                _ => unreachable!(),
            }
        }
        PrimOp::IntCast { from, to } => match args {
            [Value::Int(k1, a)] if *k1 == from => {
                let v = if from.is_signed() {
                    from.as_i64(*a) as u64
                } else {
                    from.normalize(*a)
                };
                Ok(Value::Int(to, to.normalize(v)))
            }
            _ => Err(bad_args()),
        },
        PrimOp::BoolNot => match args {
            [Value::Bool(b)] => Ok(Value::Bool(!b)),
            _ => Err(bad_args()),
        },
        PrimOp::BoolAnd => match args {
            [Value::Bool(a), Value::Bool(b)] => Ok(Value::Bool(*a && *b)),
            _ => Err(bad_args()),
        },
        PrimOp::BoolOr => match args {
            [Value::Bool(a), Value::Bool(b)] => Ok(Value::Bool(*a || *b)),
            _ => Err(bad_args()),
        },
        PrimOp::StrConcat => match args {
            [Value::Str(a), Value::Str(b)] => Ok(Value::str(format!("{a}{b}"))),
            _ => Err(bad_args()),
        },
        PrimOp::StrFromU64 => match args {
            [Value::Int(IntKind::U64, n)] => Ok(Value::str(n.to_string())),
            _ => Err(bad_args()),
        },
        PrimOp::BytesLen => match args {
            [Value::Bytes(b)] => Ok(Value::Int(IntKind::U64, b.len() as u64)),
            _ => Err(bad_args()),
        },
        PrimOp::BytesConcat => match args {
            [Value::Bytes(a), Value::Bytes(b)] => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Ok(Value::bytes(out))
            }
            _ => Err(bad_args()),
        },
        PrimOp::BytesPushLe(k) => match args {
            [Value::Bytes(b), Value::Int(k1, v)] if *k1 == k => {
                let mut out = Vec::with_capacity(b.len() + k.byte_len());
                out.extend_from_slice(b);
                out.extend_from_slice(&k.normalize(*v).to_le_bytes()[..k.byte_len()]);
                Ok(Value::bytes(out))
            }
            _ => Err(bad_args()),
        },
        PrimOp::BytesSlice => match args {
            [
                Value::Bytes(b),
                Value::Int(IntKind::U64, off),
                Value::Int(IntKind::U64, len),
            ] => {
                let s = usize::try_from(*off).unwrap_or(usize::MAX).min(b.len());
                let l = usize::try_from(*len).unwrap_or(usize::MAX);
                let e = s.saturating_add(l).min(b.len());
                Ok(Value::bytes(b[s..e].to_vec()))
            }
            _ => Err(bad_args()),
        },
        PrimOp::BytesGet => match args {
            [Value::Bytes(b), Value::Int(IntKind::U64, i)] => {
                let (ok, val) = usize::try_from(*i)
                    .ok()
                    .and_then(|idx| b.get(idx))
                    .map_or((false, 0), |&v| (true, v as u64));
                Ok(Value::pair(Value::Bool(ok), Value::Int(IntKind::U8, val)))
            }
            _ => Err(bad_args()),
        },
        PrimOp::BytesEq => match args {
            [Value::Bytes(a), Value::Bytes(b)] => Ok(Value::Bool(Arc::ptr_eq(a, b) || a == b)),
            _ => Err(bad_args()),
        },
    }
}

fn rewrite_global_key(term: &Term, old: &GlobalKey, new: &GlobalKey) -> Term {
    if matches!(term, Term::Let { .. }) {
        let mut frames = Vec::new();
        let mut cur = term;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            frames.push((
                *mult,
                rewrite_global_key(ty, old, new),
                rewrite_global_key(val, old, new),
            ));
            cur = body;
        }
        let mut acc = rewrite_global_key(cur, old, new);
        for (mult, ty, val) in frames.into_iter().rev() {
            acc = Term::let_in(mult, ty, val, acc);
        }
        return acc;
    }
    match term {
        Term::Global(key) if key == old => Term::Global(new.clone()),
        _ => term.map_children(&mut |_, child| rewrite_global_key(child, old, new)),
    }
}
