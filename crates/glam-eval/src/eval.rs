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

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

/// Hard call-depth ceiling preventing uncatchable Rust stack overflow on cyclic slots or deep Rec
/// even on default 2 MiB debug test stacks (`R2-S3-10`, matches `MAX_ELAB_DEPTH`/`MAX_CHECK_DEPTH`).
const MAX_EVAL_DEPTH: usize = 128;

#[inline]
fn term_node_weight(cur: &Term) -> usize {
    match cur {
        Term::StrVal(s) => 1usize.saturating_add(s.len() / 64),
        Term::BytesVal(b) => 1usize.saturating_add(b.len() / 64),
        Term::RecordVal(fs) | Term::RecordTy(fs) => 1usize
            .saturating_add(fs.len())
            .saturating_add(fs.iter().map(|(k, _)| k.len() / 64).sum::<usize>()),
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
        Term::Proj { field, .. } => 1usize.saturating_add(field.len() / 64),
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
            | Term::Proj { .. }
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
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy | Term::Sort(_)
    )
}

/// Bounded `O(1)`-capped AST size (and optional closedness) check (<= `max_nodes` AST nodes)
/// (`R11-S3-03`, `R11-S3-05`, `R11-S3-07`, `R13-S3-03`).
fn term_within_nodes(term: &Term, max_nodes: usize, closed_only: bool) -> bool {
    let mut stack: Vec<(&Term, usize)> = vec![(term, 0)];
    let mut nodes = 0usize;
    while let Some((cur, depth)) = stack.pop() {
        nodes += 1;
        if nodes > max_nodes {
            return false;
        }
        match cur {
            Term::Var(i) => {
                if closed_only && *i >= depth {
                    return false;
                }
            }
            Term::Lam { param_ty, body, .. } => {
                stack.push((param_ty, depth));
                stack.push((body, depth + 1));
            }
            Term::Pi {
                param_ty, body_ty, ..
            } => {
                stack.push((param_ty, depth));
                stack.push((body_ty, depth + 1));
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push((fst_ty, depth));
                stack.push((snd_ty, depth + 1));
            }
            Term::Let { ty, val, body, .. } => {
                stack.push((ty, depth));
                stack.push((val, depth));
                stack.push((body, depth + 1));
            }
            Term::Rec {
                arg_ty,
                ret_ty,
                body,
                ..
            } => {
                stack.push((arg_ty, depth));
                stack.push((ret_ty, depth + 1));
                stack.push((body, depth + 2));
            }
            Term::App { fun, arg } => {
                stack.push((fun, depth));
                stack.push((arg, depth));
            }
            Term::Pair {
                fst, snd, sigma_ty, ..
            } => {
                stack.push((fst, depth));
                stack.push((snd, depth));
                stack.push((sigma_ty, depth));
            }
            Term::LetPair { pair, body } => {
                stack.push((pair, depth));
                stack.push((body, depth + 2));
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                stack.push((cond, depth));
                stack.push((then_br, depth));
                stack.push((else_br, depth));
            }
            Term::PrimOp { args, .. } => {
                for a in args {
                    stack.push((a, depth));
                }
            }
            Term::RecordVal(fs) | Term::RecordTy(fs) => {
                for (_, t) in fs {
                    stack.push((t, depth));
                }
            }
            Term::Proj { expr, .. }
            | Term::LazyTy(expr)
            | Term::LazyVal(expr)
            | Term::Force(expr)
            | Term::BorrowTy(expr)
            | Term::IsFlat(expr)
            | Term::FlatProof(expr) => stack.push((expr, depth)),
            Term::ArrayTy { elem_ty, len } => {
                stack.push((elem_ty, depth));
                stack.push((len, depth));
            }
            Term::Eq { ty, lhs, rhs } => {
                stack.push((ty, depth));
                stack.push((lhs, depth));
                stack.push((rhs, depth));
            }
            Term::Refl { ty, val } => {
                stack.push((ty, depth));
                stack.push((val, depth));
            }
            Term::DataTy { args, .. } => {
                for a in args {
                    stack.push((a, depth));
                }
            }
            Term::Ctor {
                type_args, fields, ..
            } => {
                for a in type_args {
                    stack.push((a, depth));
                }
                for f in fields {
                    stack.push((f, depth));
                }
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                stack.push((scrutinee, depth));
                stack.push((ret_ty, depth));
                for a in arms {
                    stack.push((&a.body, depth + a.field_count));
                }
            }
            Term::Borrow { target, obs, cont } => {
                stack.push((target, depth));
                stack.push((obs, depth + 1));
                stack.push((cont, depth + 2));
            }
            Term::TryAlt { primary, fallback } => {
                stack.push((primary, depth));
                stack.push((fallback, depth));
            }
            Term::Sort(_)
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
            | Term::Global(_) => {}
        }
    }
    true
}

fn is_small_closed_term(term: &Term) -> bool {
    term_within_nodes(term, 64, true)
}

fn is_small_term(term: &Term) -> bool {
    term_within_nodes(term, 64, false)
}

fn project_small_closed_ty_hint(ty: &Term) -> Option<Arc<Term>> {
    if is_ground_non_dep_ty(ty) {
        return None;
    }
    if is_small_closed_term(ty) {
        return Some(Arc::new(ty.clone()));
    }
    // For dependent `RecordTy`s (or `BorrowTy`/`LazyTy` wrapping one) that mix closed
    // `Prop`/proof fields with open sibling fields (e.g. `{ P : Prop, pf : Eq U64 ~n ~n }`),
    // project a strictly closed hint retaining closed fields & `Prop` fields (`R14-S3-03`).
    match ty {
        Term::RecordTy(fs) if fs.len() <= 64 => {
            let mut projected = Vec::with_capacity(fs.len());
            let mut has_interesting = false;
            for (k, fty) in fs {
                let pty = if is_small_closed_term(fty) {
                    if !matches!(
                        fty,
                        Term::UnitTy
                            | Term::BoolTy
                            | Term::IntTy(_)
                            | Term::StrTy
                            | Term::BytesTy
                            | Term::Sort(Sort::Val(_, _) | Sort::Comp(_) | Sort::Borrow(_))
                    ) {
                        has_interesting = true;
                    }
                    fty.clone()
                } else if matches!(fty, Term::Eq { .. } | Term::IsFlat(_)) {
                    has_interesting = true;
                    Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal)
                } else {
                    Term::UnitTy
                };
                projected.push((k.clone(), pty));
            }
            if !has_interesting {
                return None;
            }
            let rec = Term::RecordTy(projected);
            is_small_closed_term(&rec).then(|| Arc::new(rec))
        }
        Term::BorrowTy(inner) => {
            let p = project_small_closed_ty_hint(inner)?;
            Some(Arc::new(Term::borrow_ty((*p).clone())))
        }
        Term::LazyTy(inner) => {
            let p = project_small_closed_ty_hint(inner)?;
            Some(Arc::new(Term::lazy_ty((*p).clone())))
        }
        _ => None,
    }
}

fn clone_small_closed_ty(ty: &Term) -> Option<Arc<Term>> {
    project_small_closed_ty_hint(ty)
}

use glam_kernel::{
    BuiltinId, Env, GlobalKey, IntKind, PrimOp, ResourceMode, Sort, Term, Usage, eval_add_carry,
    eval_arith_checked, eval_mul_wide, eval_sub_borrow,
};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::arena::{ArenaStats, ArenaTracker, symbolic_node_count_with_work};
use crate::artifact::{Artifact, BlobRope, Dir, LazyArtifact};
use crate::value::{ArrayBuf, ENV_FLAG_ERASED_TYPE_VAL, ENV_FLAG_PROP_FAMILY, LazyHandle, Value};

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
pub fn std_eval_env() -> Env {
    let mut env = Env::new();
    let u64_ty = Term::u64_ty();
    let u32_ty = Term::u32_ty();
    let bool_ty = Term::BoolTy;
    let bytes_ty = Term::BytesTy;
    let str_ty = Term::StrTy;

    let ty0 = Term::type_u(0);
    let any_val0 = Term::val_sort(0, ResourceMode::LINEAR_UNIQUE);
    // Opaque Merkle artifact & assembly types (`GlobalKey::Builtin`, disjoint from user slots).
    env.insert_opaque(BuiltinId::Dir, ty0.clone());
    env.insert_opaque(BuiltinId::Blob, ty0.clone());
    env.insert_opaque(BuiltinId::Cursor, Term::val_sort(0, ResourceMode::LINEAR));
    env.insert_opaque(
        BuiltinId::Obligation,
        Term::arrow(
            Usage::Zero,
            Term::prop(),
            Term::val_sort(0, ResourceMode::LINEAR),
        ),
    );

    // `:array_tabulate : (0 T : Type 0) -> (n : U64) -> (f : U64 -> T) -> Array n T`
    // De Bruijn under `T` (2), `n` (1), `f` (0): `Array (Var 1) (Var 2)`
    env.insert_opaque(
        BuiltinId::ArrayTabulate,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Many,
                u64_ty.clone(),
                Term::pi(
                    Usage::Many,
                    Term::arrow(Usage::Many, u64_ty.clone(), Term::Var(1)),
                    Term::array_ty(Term::Var(1), Term::Var(2)),
                ),
            ),
        ),
    );

    // `:array_map : (0 A : Type 0) -> (0 B : Type 0) -> (0 n : U64) -> (A -> B) -> Array n A -> Array n B`
    env.insert_opaque(
        BuiltinId::ArrayMap,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                ty0.clone(),
                Term::pi(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::pi(
                        Usage::Many,
                        Term::arrow(Usage::Many, Term::Var(2), Term::Var(1)),
                        Term::pi(
                            Usage::Many,
                            Term::array_ty(Term::Var(1), Term::Var(3)),
                            Term::array_ty(Term::Var(2), Term::Var(3)),
                        ),
                    ),
                ),
            ),
        ),
    );

    // `:array_get : (0 T : Type 0) -> (0 n : U64) -> Array n T -> U64 -> T`
    env.insert_opaque(
        BuiltinId::ArrayGet,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::array_ty(Term::Var(0), Term::Var(1)),
                    Term::arrow(Usage::Many, u64_ty.clone(), Term::Var(1)),
                ),
            ),
        ),
    );

    // `:array_set : (0 T : Type 0) -> (0 n : U64) -> (1 arr : Array n T) -> U64 -> T -> Array n T`
    env.insert_opaque(
        BuiltinId::ArraySet,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::One,
                    Term::array_ty(Term::Var(0), Term::Var(1)),
                    Term::arrow(
                        Usage::Many,
                        u64_ty.clone(),
                        Term::arrow(
                            Usage::Many,
                            Term::Var(1),
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                        ),
                    ),
                ),
            ),
        ),
    );

    // `:array_reduce : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> T`
    env.insert_opaque(
        BuiltinId::ArrayReduce,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(1),
                            Term::arrow(Usage::Many, Term::Var(1), Term::Var(1)),
                        ),
                        Term::arrow(
                            Usage::One,
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                            Term::Var(1),
                        ),
                    ),
                ),
            ),
        ),
    );

    // `:array_scan : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> (Array n T ⊗ T)`
    env.insert_opaque(
        BuiltinId::ArrayScan,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(1),
                            Term::arrow(Usage::Many, Term::Var(1), Term::Var(1)),
                        ),
                        Term::arrow(
                            Usage::One,
                            Term::array_ty(Term::Var(0), Term::Var(1)),
                            Term::sigma(
                                Usage::Many,
                                Term::array_ty(Term::Var(0), Term::Var(1)),
                                Term::Var(2),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    );

    // `:array_u32_to_bytes_le : (0 n : U64) -> Array n U32 -> Bytes`
    env.insert_opaque(
        BuiltinId::ArrayU32ToBytesLe,
        Term::pi(
            Usage::Zero,
            u64_ty.clone(),
            Term::arrow(
                Usage::One,
                Term::array_ty(Term::Var(0), u32_ty),
                bytes_ty.clone(),
            ),
        ),
    );

    // `:for_range : (0 S : Type 0) -> U64 -> S -> (U64 -> S -> S) -> S`
    env.insert_opaque(
        BuiltinId::ForRange,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::arrow(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(0),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            u64_ty.clone(),
                            Term::arrow(Usage::Many, Term::Var(0), Term::Var(0)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );

    // `:for_range_lin : (0 S : Val(0, LIN_UNIQ)) -> U64 -> (1 init : S) -> (U64 -> (1 s : S) -> S) -> S`
    env.insert_opaque(
        BuiltinId::ForRangeLin,
        Term::pi(
            Usage::Zero,
            any_val0,
            Term::arrow(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::One,
                    Term::Var(0),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            u64_ty.clone(),
                            Term::arrow(Usage::One, Term::Var(0), Term::Var(0)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );

    // `:iterate_until : (0 S : Type 0) -> U64 -> S -> (S -> (Bool ⊗ S)) -> S`
    env.insert_opaque(
        BuiltinId::IterateUntil,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::arrow(
                Usage::Many,
                u64_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Var(0),
                    Term::arrow(
                        Usage::Many,
                        Term::arrow(
                            Usage::Many,
                            Term::Var(0),
                            Term::sigma(Usage::Many, bool_ty, Term::Var(1)),
                        ),
                        Term::Var(0),
                    ),
                ),
            ),
        ),
    );

    // `:par_pair : (0 A : Type 0) -> (0 B : Type 0) -> A -> B -> (A ⊗ B)`
    env.insert_opaque(
        BuiltinId::ParPair,
        Term::pi(
            Usage::Zero,
            ty0.clone(),
            Term::pi(
                Usage::Zero,
                ty0,
                Term::arrow(
                    Usage::Many,
                    Term::Var(1),
                    Term::arrow(
                        Usage::Many,
                        Term::Var(0),
                        Term::sigma(Usage::Many, Term::Var(1), Term::Var(1)),
                    ),
                ),
            ),
        ),
    );

    // Lazy Merkle `Dir` constructors callable directly from `glam` terms!
    let dir_ty = Term::builtin(BuiltinId::Dir);
    env.insert_opaque(BuiltinId::DirEmpty, dir_ty.clone());
    env.insert_opaque(
        BuiltinId::DirInsertBlob,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(Usage::Many, bytes_ty.clone(), dir_ty.clone()),
            ),
        ),
    );
    env.insert_opaque(
        BuiltinId::DirInsertDir,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(Usage::Many, dir_ty.clone(), dir_ty.clone()),
            ),
        ),
    );
    env.insert_opaque(
        BuiltinId::DirInsertLazyBlob,
        Term::arrow(
            Usage::Many,
            dir_ty.clone(),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(Usage::Many, Term::lazy_ty(bytes_ty.clone()), dir_ty.clone()),
            ),
        ),
    );
    // `:dir_tabulate_lazy : U64 -> (U64 -> (Str ⊗ Lazy Bytes)) -> :Dir`
    env.insert_opaque(
        BuiltinId::DirTabulateLazy,
        Term::arrow(
            Usage::Many,
            u64_ty,
            Term::arrow(
                Usage::Many,
                Term::arrow(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::sigma(Usage::Many, str_ty, Term::lazy_ty(bytes_ty)),
                ),
                dir_ty,
            ),
        ),
    );

    env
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

/// Lockstep local erasure/type-hint + `Prop`-family + optional known-value binder scope
/// (`R10-S3-03`, `R10-S3-04`, `R14-S3-04`).
struct ErasureScope<'a> {
    locals: Vec<(bool, LocalTy<'a>)>,
    prop_vars: Vec<bool>,
    vals: Vec<Option<Value>>,
}

type ScopeTail<'a> = (Vec<(bool, LocalTy<'a>)>, Vec<bool>, Vec<Option<Value>>);

impl<'a> ErasureScope<'a> {
    fn new() -> Self {
        Self {
            locals: Vec::new(),
            prop_vars: Vec::new(),
            vals: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.locals.len()
    }

    #[inline]
    fn push(&mut self, erased: bool, ty: LocalTy<'a>, is_prop_family: bool) {
        self.locals.push((erased, ty));
        self.prop_vars.push(is_prop_family);
        self.vals.push(None);
    }

    #[inline]
    fn push_with_val(
        &mut self,
        erased: bool,
        ty: LocalTy<'a>,
        is_prop_family: bool,
        val: Option<Value>,
    ) {
        self.locals.push((erased, ty));
        self.prop_vars.push(is_prop_family);
        self.vals.push(val);
    }

    #[inline]
    fn pop(&mut self) {
        self.locals.pop();
        self.prop_vars.pop();
        self.vals.pop();
    }

    #[inline]
    fn truncate(&mut self, n: usize) {
        self.locals.truncate(n);
        self.prop_vars.truncate(n);
        self.vals.truncate(n);
    }

    #[inline]
    fn push_falses(&mut self, k: usize) {
        self.locals
            .resize(self.locals.len() + k, (false, LocalTy::None));
        self.prop_vars.resize(self.prop_vars.len() + k, false);
        self.vals.resize(self.vals.len() + k, None);
    }

    #[inline]
    fn split_off(&mut self, at: usize) -> ScopeTail<'a> {
        (
            self.locals.split_off(at),
            self.prop_vars.split_off(at),
            self.vals.split_off(at),
        )
    }

    #[inline]
    fn extend_tail(&mut self, tail: ScopeTail<'a>) {
        self.locals.extend(tail.0);
        self.prop_vars.extend(tail.1);
        self.vals.extend(tail.2);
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
fn is_erased_var_in_scope(idx: usize, prop_vars: &[bool], env: &[EnvSlot]) -> bool {
    if idx < prop_vars.len() {
        prop_vars[prop_vars.len() - 1 - idx]
    } else {
        db_pos(env.len(), idx - prop_vars.len()).is_ok_and(|pos| {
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
        EnvSlot::Val {
            val: v,
            linear: false,
            prop_family: false,
            erased_type_val: false,
            ty_hint: None,
        }
    }

    #[inline]
    fn with_mult(mult: Usage, v: Value) -> Self {
        EnvSlot::Val {
            val: v,
            linear: mult == Usage::One,
            prop_family: false,
            erased_type_val: false,
            ty_hint: None,
        }
    }

    #[inline]
    fn val_full(
        v: Value,
        linear: bool,
        prop_family: bool,
        erased_type_val: bool,
        ty_hint: Option<Arc<Term>>,
    ) -> Self {
        EnvSlot::Val {
            val: v,
            linear,
            prop_family,
            erased_type_val,
            ty_hint,
        }
    }

    #[inline]
    fn erased_full(prop_family: bool, erased_type_val: bool) -> Self {
        EnvSlot::Val {
            val: Value::Erased,
            linear: false,
            prop_family,
            erased_type_val: erased_type_val || prop_family,
            ty_hint: None,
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
        // Erase type schemas (`DataDecl`/`StructDecl`) and `0`-erased `Abstract` slots (`R3-S3-06`).
        if let Some(slot) = self.object.slots.get(path) {
            match slot {
                ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {
                    return Ok(Value::Erased);
                }
                ResolvedSlot::Abstract { contract, .. } if self.is_erased_type(contract, 16) => {
                    self.check_step_budget()?;
                    return Ok(Value::Erased);
                }
                ResolvedSlot::Term { contract, .. } if self.is_erased_type(contract, 16) => {
                    self.check_step_budget()?;
                    return Ok(Value::Erased);
                }
                _ => {}
            }
            self.check_step_budget()?;
        }
        let elab = self.resolve_global_eval_term(&GlobalKey::Slot(path.to_dotted()))?;
        let val = self.eval_inner(&elab, &mut [], depth + 1, task_live)?;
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
                        Term::Rec { body, .. } => {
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
                        _ => {}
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
                Term::Proj { expr, field } => {
                    let e = self.unfold_type_head(expr, depth);
                    if let Term::RecordVal(fs) = e.as_ref() {
                        if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                            break;
                        }
                        if let Some((_, v)) = fs.iter().find(|(k, _)| k == field) {
                            if self.charge_term_weight_div(v, 16).is_err() {
                                break;
                            }
                            cur = UnfoldTerm::Owned(v.clone());
                            continue;
                        }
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
    /// or `P : A -> Prop` type variables in `is_erased_type_in_scope`, `R8-S3-02`).
    fn is_prop_family_binder(&self, ty: &Term, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        match ty {
            Term::Sort(Sort::Prop) => return true,
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::RecordTy(_)
            | Term::DataTy { .. }
            | Term::Sort(_) => return false,
            _ => {}
        }
        let u = self.unfold_type_head(ty, 8);
        match u.as_ref() {
            Term::Sort(Sort::Prop) => true,
            Term::Pi { body_ty, .. } => self.is_prop_family_binder(body_ty, depth - 1),
            _ => false,
        }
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
        if depth == 0 {
            return false;
        }
        match ty {
            Term::Eq { .. } | Term::IsFlat(_) => return true,
            Term::Sort(_)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::RecordTy(_)
            | Term::DataTy { .. } => return false,
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) | Term::BorrowTy(elem_ty) => {
                return self.is_prop_type_in_scope(elem_ty, depth - 1, scope, env);
            }
            Term::Var(idx) => {
                return is_prop_var_in_scope(*idx, &scope.prop_vars, env);
            }
            Term::Global(name) => {
                let Some(contract) = self.lookup_slot_contract(name) else {
                    return false;
                };
                match self.unfold_type_head(contract, 8).as_ref() {
                    Term::Sort(Sort::Prop) => return true,
                    Term::UnitTy
                    | Term::BoolTy
                    | Term::IntTy(_)
                    | Term::StrTy
                    | Term::BytesTy
                    | Term::RecordTy(_)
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
            Term::Sort(_) => false,
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) | Term::BorrowTy(elem_ty) => {
                self.is_prop_type_in_scope(elem_ty, depth - 1, scope, env)
            }
            Term::Var(idx) => is_prop_var_in_scope(*idx, &scope.prop_vars, env),
            Term::Pi {
                param_ty, body_ty, ..
            } => {
                let is_pf = self.is_prop_family_binder(param_ty, 8);
                let hint = self.local_ty_shared(param_ty);
                scope.push(false, hint, is_pf);
                let res = self.is_prop_type_in_scope(body_ty, depth - 1, scope, env);
                scope.pop();
                res
            }
            Term::Sigma { fst_ty, snd_ty, .. } => {
                // `dep_sort(s1, s2, false) == Prop` iff BOTH `fst_ty : Prop` and `snd_ty : Prop` (`R9-S3-01`).
                if !self.is_prop_type_in_scope(fst_ty, depth - 1, scope, env) {
                    return false;
                }
                let is_pf = self.is_prop_family_binder(fst_ty, 8);
                let hint = self.local_ty_shared(fst_ty);
                scope.push(false, hint, is_pf);
                let res = self.is_prop_type_in_scope(snd_ty, depth - 1, scope, env);
                scope.pop();
                res
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => match self.eval_env_val(cond, env, scope, 6) {
                Some(Value::Bool(true)) => {
                    self.is_prop_type_in_scope(then_br, depth - 1, scope, env)
                }
                Some(Value::Bool(false)) => {
                    self.is_prop_type_in_scope(else_br, depth - 1, scope, env)
                }
                _ => {
                    self.is_prop_type_in_scope(then_br, depth - 1, scope, env)
                        && self.is_prop_type_in_scope(else_br, depth - 1, scope, env)
                }
            },
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                if matches!(
                    self.unfold_type_head(ret_ty, 8).as_ref(),
                    Term::Sort(Sort::Prop)
                ) {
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
                    let ok = self.is_prop_type_in_scope(&a.body, depth - 1, scope, env);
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
            Term::Let { ty, body, .. } => {
                let is_pf = self.is_prop_family_binder(ty, 8);
                let hint = self.local_ty_shared(ty);
                scope.push(false, hint, is_pf);
                let ok = self.is_prop_type_in_scope(body, depth - 1, scope, env);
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
                let ok = self.is_prop_type_in_scope(body, depth - 1, scope, env);
                scope.truncate(saved);
                ok
            }
            Term::Borrow { cont, .. } => {
                let saved = scope.len();
                scope.push_falses(2);
                let ok = self.is_prop_type_in_scope(cont, depth - 1, scope, env);
                scope.truncate(saved);
                ok
            }
            Term::Proj { .. } | Term::Force(_) => {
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
        if depth == 0 {
            return false;
        }
        // Zero-cost O(1) fast paths for ground types and opaque/ambient globals (no unfolding needed).
        match ty {
            Term::Sort(_) | Term::Eq { .. } | Term::IsFlat(_) => return true,
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::RecordTy(_)
            | Term::DataTy { .. } => return false,
            // Wrapper types (`Array`, `Lazy`, `&T`) are erased ONLY when their inner type has sort `Prop`
            // (never for `Type 0`-sorted `Array n Prop` or `Array n (Sigma 0 U64 Eq)`, `R9-S3-01`).
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) | Term::BorrowTy(elem_ty) => {
                return self.is_prop_type_in_scope(elem_ty, depth - 1, scope, env);
            }
            Term::Var(idx) => {
                return is_erased_var_in_scope(*idx, &scope.prop_vars, env);
            }
            Term::Global(name) => {
                let Some(contract) = self.lookup_slot_contract(name) else {
                    return false;
                };
                match self.unfold_type_head(contract, 8).as_ref() {
                    Term::Sort(Sort::Prop) => return true,
                    Term::UnitTy
                    | Term::BoolTy
                    | Term::IntTy(_)
                    | Term::StrTy
                    | Term::BytesTy
                    | Term::RecordTy(_)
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
            Term::Sort(_) | Term::Eq { .. } | Term::IsFlat(_) => true,
            Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) | Term::BorrowTy(elem_ty) => {
                self.is_prop_type_in_scope(elem_ty, depth - 1, scope, env)
            }
            Term::Var(idx) => is_erased_var_in_scope(*idx, &scope.prop_vars, env),
            Term::Pi {
                param_ty, body_ty, ..
            } => {
                let is_pf = self.is_prop_family_binder(param_ty, 8);
                let hint = self.local_ty_shared(param_ty);
                scope.push(false, hint, is_pf);
                let res = self.is_erased_type_in_scope(body_ty, depth - 1, scope, env);
                scope.pop();
                res
            }
            Term::Sigma { .. } => {
                self.is_prop_type_in_scope(unfolded.as_ref(), depth - 1, scope, env)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => match self.eval_env_val(cond, env, scope, 6) {
                Some(Value::Bool(true)) => {
                    self.is_erased_type_in_scope(then_br, depth - 1, scope, env)
                }
                Some(Value::Bool(false)) => {
                    self.is_erased_type_in_scope(else_br, depth - 1, scope, env)
                }
                _ => {
                    self.is_erased_type_in_scope(then_br, depth - 1, scope, env)
                        && self.is_erased_type_in_scope(else_br, depth - 1, scope, env)
                }
            },
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                if matches!(
                    self.unfold_type_head(ret_ty, 8).as_ref(),
                    Term::Sort(Sort::Prop)
                ) {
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
                    let ok = self.is_erased_type_in_scope(&a.body, depth - 1, scope, env);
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
            Term::Let { ty, body, .. } => {
                let is_pf = self.is_prop_family_binder(ty, 8);
                let hint = self.local_ty_shared(ty);
                scope.push(false, hint, is_pf);
                let ok = self.is_erased_type_in_scope(body, depth - 1, scope, env);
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
                let ok = self.is_erased_type_in_scope(body, depth - 1, scope, env);
                scope.truncate(saved);
                ok
            }
            Term::Borrow { cont, .. } => {
                let saved = scope.len();
                scope.push_falses(2);
                let ok = self.is_erased_type_in_scope(cont, depth - 1, scope, env);
                scope.truncate(saved);
                ok
            }
            Term::Proj { .. } | Term::Force(_) => {
                self.stuck_elim_is_prop(unfolded.as_ref(), env, scope, depth - 1)
            }
            Term::Global(name) => self.lookup_slot_contract(name).is_some_and(|c| {
                matches!(self.unfold_type_head(c, 8).as_ref(), Term::Sort(Sort::Prop))
            }),
            Term::App { .. } => self.app_head_returns_prop(unfolded.as_ref(), scope, env),
            _ => false,
        }
    }

    /// Check whether `Term::Rec { arg_ty, ret_ty, .. }` returns an erased type, pushing the
    /// required extra De Bruijn binder slot for `arg : arg_ty` (`R11-S3-01`, `R13-S3-01`)!
    fn is_rec_ret_erased<'a>(
        &'a self,
        arg_ty: &Term,
        ret_ty: &Term,
        scope: &mut ErasureScope<'a>,
        env: &[EnvSlot],
        depth: usize,
    ) -> bool {
        let arg_pf = self.is_prop_family_binder(arg_ty, 8);
        let hint = self.local_ty_shared(arg_ty);
        scope.push(false, hint, arg_pf);
        let res = self.is_erased_type_in_scope(ret_ty, depth, scope, env);
        scope.pop();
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
                .is_some_and(|ty| self.is_prop_family_binder(ty.as_ref(), 8)),
        }
    }

    fn is_prop_family_term(&self, term: &Term, env: &[EnvSlot]) -> bool {
        let mut scope = ErasureScope::new();
        self.is_prop_family_term_in_scope(term, env, &mut scope, 6)
    }

    /// Construct an erased `EnvSlot` preserving `prop_family` and `erased_type_val` flags (`R13-S3-04`).
    fn erased_slot_for_term(&self, term: &Term, env: &[EnvSlot]) -> EnvSlot {
        let is_pf = self.is_prop_family_term(term, env);
        let is_etv = is_pf || self.is_erased_type_in_env(term, 8, env);
        EnvSlot::erased_full(is_pf, is_etv)
    }

    /// Project a caller argument into a closed term suitable for substituting into a callee's
    /// dependent `param_ty` without cross-scope De Bruijn capture (`R11-S3-05`).
    fn project_arg_for_param_ty(&self, arg: &Term, env: &[EnvSlot]) -> Option<Term> {
        let mut scope = ErasureScope::new();
        if self.is_prop_type_in_scope(arg, 8, &mut scope, env) {
            return Some(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal));
        }
        if let Term::Var(idx) = arg
            && let Ok(pos) = db_pos(env.len(), *idx)
            && let EnvSlot::Val {
                val,
                prop_family,
                erased_type_val,
                ..
            } = &env[pos]
        {
            if *prop_family {
                return Some(Term::eq(Term::UnitTy, Term::UnitVal, Term::UnitVal));
            }
            if *erased_type_val {
                return Some(Term::prop());
            }
            match val {
                Value::Bool(b) => return Some(Term::BoolVal(*b)),
                Value::Int(k, v) => return Some(Term::IntVal(*k, *v)),
                Value::Unit => return Some(Term::UnitVal),
                _ => {}
            }
        }
        if is_small_closed_term(arg) {
            return Some(arg.clone());
        }
        None
    }

    /// Compute `(slot1, slot2)` for `Term::LetPair { pair, .. }` preserving `prop_family`,
    /// `erased_type_val`, and closed `ty_hint` metadata across all 3 eval paths (`R11-S3-03`).
    fn let_pair_slots(
        &self,
        pair: &Term,
        v1: Value,
        v2: Value,
        env: &[EnvSlot],
    ) -> (EnvSlot, EnvSlot) {
        let mut scope = ErasureScope::new();
        let (mut pf1, mut etv1, mut th1) = (false, false, None);
        let (mut pf2, mut etv2, mut th2) = (false, false, None);
        if let Some(pty) = self.infer_erasure_type_hint(pair, env, &mut scope, 6) {
            let u = self.unfold_type_head(pty.as_ref(), 8);
            if let Term::Sigma { fst_ty, snd_ty, .. } = u.as_ref() {
                pf1 = self.is_prop_family_binder(fst_ty, 8);
                etv1 = pf1;
                th1 = clone_small_closed_ty(fst_ty);
                let snd_inst = if let Term::Pair { fst, .. } = pair {
                    self.subst_top_bounded_eval(snd_ty, fst, 0)
                } else {
                    None
                };
                let snd_ref = snd_inst.as_ref().unwrap_or(snd_ty);
                pf2 = self.is_prop_family_binder(snd_ref, 8);
                etv2 = pf2;
                th2 = clone_small_closed_ty(snd_ref);
            }
        }
        if let Term::Pair { fst, snd, .. } = pair {
            if matches!(v1, Value::Erased) {
                pf1 |= self.is_prop_family_term(fst, env);
                etv1 |= pf1 || self.is_erased_type_in_env(fst, 8, env);
            }
            if matches!(v2, Value::Erased) {
                pf2 |= self.is_prop_family_term(snd, env);
                etv2 |= pf2 || self.is_erased_type_in_env(snd, 8, env);
            }
        }
        let s1 = if matches!(v1, Value::Erased) {
            EnvSlot::val_full(v1, false, pf1, etv1 || pf1, th1)
        } else {
            EnvSlot::val_full(v1, false, false, false, th1)
        };
        let s2 = if matches!(v2, Value::Erased) {
            EnvSlot::val_full(v2, false, pf2, etv2 || pf2, th2)
        } else {
            EnvSlot::val_full(v2, false, false, false, th2)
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
                    Some(ResolvedSlot::DataDecl { ctors, .. }) => ctors
                        .get(ctor_idx)
                        .and_then(|c| c.fields.get(i))
                        .and_then(|(_, fty)| {
                            if targs.is_empty() {
                                self.charge_term_weight_div(fty, 16)
                                    .ok()
                                    .map(|_| fty.clone())
                            } else {
                                self.subst_params_bounded_eval(fty, &targs)
                            }
                        }),
                    Some(ResolvedSlot::StructDecl { fields: sfs, .. }) => {
                        sfs.get(i).and_then(|(_, fty)| {
                            self.charge_term_weight_div(fty, 16)
                                .ok()
                                .map(|_| fty.clone())
                        })
                    }
                    _ => None,
                };
                if let Some(ref fty) = fty_opt {
                    let th = clone_small_closed_ty(fty);
                    if matches!(v, Value::Erased) {
                        let pf = self.is_prop_family_binder(fty, 8);
                        EnvSlot::val_full(v, false, pf, pf, th)
                    } else {
                        EnvSlot::val_full(v, false, false, false, th)
                    }
                } else {
                    EnvSlot::val(v)
                }
            })
            .collect()
    }

    /// Bounded, step-metered evaluator for known `env`/`scope` values, ground literals, `Proj`,
    /// and `PrimOp` conditions inside dependent type `If`/`Match`/`LetPair` (`R14-S3-04`, `R14-S3-05`).
    fn eval_env_val(
        &self,
        term: &Term,
        env: &[EnvSlot],
        scope: &ErasureScope<'_>,
        depth: usize,
    ) -> Option<Value> {
        const MAX_FOLD_BYTES: usize = 1_048_576;
        if depth == 0 || self.charge_steps(1).is_err() {
            return None;
        }
        match term {
            Term::Var(idx) => {
                if *idx < scope.len() {
                    scope.vals[scope.len() - 1 - *idx].clone()
                } else {
                    let pos = db_pos(env.len(), *idx - scope.len()).ok()?;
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
            Term::UnitVal => Some(Value::Unit),
            Term::BoolVal(b) => Some(Value::Bool(*b)),
            Term::IntVal(k, v) => Some(Value::Int(*k, *v)),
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
            Term::Proj { expr, field } => {
                let inner = self.eval_env_val(expr, env, scope, depth - 1)?;
                if matches!(inner, Value::Erased) {
                    return Some(inner);
                }
                let Value::Record(ref fs) = inner else {
                    return None;
                };
                if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                    return None;
                }
                fs.iter().find(|(k, _)| k == field).map(|(_, v)| v.clone())
            }
            Term::PrimOp { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                let mut arg_bytes = 0usize;
                for a in args {
                    let v = self.eval_env_val(a, env, scope, depth - 1)?;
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
            match cur {
                Term::Var(i) => {
                    if *i >= depth {
                        return false;
                    }
                }
                Term::Lam { param_ty, body, .. } => {
                    stack.push((param_ty, depth));
                    stack.push((body, depth + 1));
                }
                Term::Pi {
                    param_ty, body_ty, ..
                } => {
                    stack.push((param_ty, depth));
                    stack.push((body_ty, depth + 1));
                }
                Term::Sigma { fst_ty, snd_ty, .. } => {
                    stack.push((fst_ty, depth));
                    stack.push((snd_ty, depth + 1));
                }
                Term::Let { ty, val, body, .. } => {
                    stack.push((ty, depth));
                    stack.push((val, depth));
                    stack.push((body, depth + 1));
                }
                Term::Rec {
                    arg_ty,
                    ret_ty,
                    body,
                    ..
                } => {
                    stack.push((arg_ty, depth));
                    stack.push((ret_ty, depth + 1));
                    stack.push((body, depth + 2));
                }
                Term::App { fun, arg } => {
                    stack.push((fun, depth));
                    stack.push((arg, depth));
                }
                Term::Pair {
                    fst, snd, sigma_ty, ..
                } => {
                    stack.push((fst, depth));
                    stack.push((snd, depth));
                    stack.push((sigma_ty, depth));
                }
                Term::LetPair { pair, body } => {
                    stack.push((pair, depth));
                    stack.push((body, depth + 2));
                }
                Term::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    stack.push((cond, depth));
                    stack.push((then_br, depth));
                    stack.push((else_br, depth));
                }
                Term::PrimOp { args, .. } => {
                    for a in args {
                        stack.push((a, depth));
                    }
                }
                Term::RecordVal(fs) | Term::RecordTy(fs) => {
                    for (_, t) in fs {
                        stack.push((t, depth));
                    }
                }
                Term::Proj { expr, .. }
                | Term::LazyTy(expr)
                | Term::LazyVal(expr)
                | Term::Force(expr)
                | Term::BorrowTy(expr)
                | Term::IsFlat(expr)
                | Term::FlatProof(expr) => stack.push((expr, depth)),
                Term::ArrayTy { elem_ty, len } => {
                    stack.push((elem_ty, depth));
                    stack.push((len, depth));
                }
                Term::Eq { ty, lhs, rhs } => {
                    stack.push((ty, depth));
                    stack.push((lhs, depth));
                    stack.push((rhs, depth));
                }
                Term::Refl { ty, val } => {
                    stack.push((ty, depth));
                    stack.push((val, depth));
                }
                Term::DataTy { args, .. } => {
                    for a in args {
                        stack.push((a, depth));
                    }
                }
                Term::Ctor {
                    type_args, fields, ..
                } => {
                    for a in type_args {
                        stack.push((a, depth));
                    }
                    for f in fields {
                        stack.push((f, depth));
                    }
                }
                Term::Match {
                    scrutinee,
                    ret_ty,
                    arms,
                } => {
                    stack.push((scrutinee, depth));
                    stack.push((ret_ty, depth));
                    for a in arms {
                        stack.push((&a.body, depth + a.field_count));
                    }
                }
                Term::Borrow { target, obs, cont } => {
                    stack.push((target, depth));
                    stack.push((obs, depth + 1));
                    stack.push((cont, depth + 2));
                }
                Term::TryAlt { primary, fallback } => {
                    stack.push((primary, depth));
                    stack.push((fallback, depth));
                }
                Term::Sort(_)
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
                | Term::Global(_) => {}
            }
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
            Term::Proj { expr, field } => {
                let inner = self.lookup_env_val(expr, env, local_scope_len, depth - 1)?;
                if matches!(inner, Value::Erased) {
                    return Some(inner);
                }
                let Value::Record(fs) = inner else {
                    return None;
                };
                if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                    return None;
                }
                fs.iter().find(|(k, _)| k == field).map(|(_, v)| v)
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
                            Term::ArrayTy { elem_ty, .. }
                            | Term::LazyTy(elem_ty)
                            | Term::BorrowTy(elem_ty) => {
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
                        | Term::RecordTy(_)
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
            Term::Global(name) => self.lookup_slot_contract(name).map(UnfoldTerm::Borrowed),
            Term::UnitVal => Some(UnfoldTerm::Owned(Term::UnitTy)),
            Term::BoolVal(_) => Some(UnfoldTerm::Owned(Term::BoolTy)),
            Term::IntVal(k, _) => Some(UnfoldTerm::Owned(Term::IntTy(*k))),
            Term::StrVal(_) => Some(UnfoldTerm::Owned(Term::StrTy)),
            Term::BytesVal(_) => Some(UnfoldTerm::Owned(Term::BytesTy)),
            Term::Eq { .. } | Term::IsFlat(_) => Some(UnfoldTerm::Owned(Term::prop())),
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
            Term::RecordVal(fs) => {
                if (small_only && fs.len() > 64)
                    || (fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err())
                {
                    return None;
                }
                let mut f_tys = Vec::with_capacity(fs.len());
                for (k, v) in fs {
                    let fty = self
                        .infer_erasure_type_hint_ref(v, env, scope, depth - 1, small_only)
                        .and_then(|u| {
                            if small_only && !is_small_term(&u) {
                                return None;
                            }
                            self.charge_term_weight_div(&u, 16).ok()?;
                            Some(u.into_owned())
                        })
                        .unwrap_or(Term::UnitTy);
                    f_tys.push((k.clone(), fty));
                }
                Some(UnfoldTerm::Owned(Term::RecordTy(f_tys)))
            }
            Term::Pair { sigma_ty, .. } => {
                if (small_only && !is_small_term(sigma_ty))
                    || self.charge_term_weight_div(sigma_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned((**sigma_ty).clone()))
            }
            Term::Match { ret_ty, .. } => {
                if (small_only && !is_small_term(ret_ty))
                    || self.charge_term_weight_div(ret_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned((**ret_ty).clone()))
            }
            Term::Rec {
                mult,
                arg_ty,
                ret_ty,
                ..
            } => {
                if (small_only && (!is_small_term(arg_ty) || !is_small_term(ret_ty)))
                    || self.charge_term_weight_div(arg_ty, 16).is_err()
                    || self.charge_term_weight_div(ret_ty, 16).is_err()
                {
                    return None;
                }
                Some(UnfoldTerm::Owned(Term::pi(
                    *mult,
                    (**arg_ty).clone(),
                    (**ret_ty).clone(),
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
                        (BuiltinId::EqSubst, [_, _, _, _, _, v]) => {
                            return self.infer_erasure_type_hint_ref(
                                v,
                                env,
                                scope,
                                depth - 1,
                                small_only,
                            );
                        }
                        _ => {}
                    }
                }
                let head_ty =
                    self.infer_erasure_type_hint_ref(head, env, scope, depth - 1, small_only)?;
                self.instantiate_pi_spine_type(head_ty, &spine, small_only)
                    .map(UnfoldTerm::Owned)
            }
            Term::Proj { expr, field } => {
                let rec_ty =
                    self.infer_erasure_type_hint_ref(expr, env, scope, depth - 1, small_only)?;
                let u = self.unfold_type_head(rec_ty.as_ref(), 8);
                let u2;
                let rec_ref = if let Term::BorrowTy(inner) = u.as_ref() {
                    u2 = self.unfold_type_head(inner, 8);
                    u2.as_ref()
                } else {
                    u.as_ref()
                };
                if let Term::RecordTy(fs) = rec_ref {
                    if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                        return None;
                    }
                    if let Some((_, fty)) = fs.iter().find(|(k, _)| k == field) {
                        if (small_only && !is_small_term(fty))
                            || self.charge_term_weight_div(fty, 16).is_err()
                        {
                            return None;
                        }
                        return Some(UnfoldTerm::Owned(fty.clone()));
                    }
                }
                None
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
        clone_small_closed_ty(ty.as_ref())
    }

    fn attach_binding_ty_hint(
        &self,
        slot: EnvSlot,
        binder_ty: Option<&Term>,
        val_term: &Term,
        env: &[EnvSlot],
    ) -> Result<EnvSlot, EvalError> {
        if let Some(ty) = binder_ty {
            if let Some(th) = clone_small_closed_ty(ty) {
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

    /// Check whether projecting `field` out of `expr` is a `0`-erased proof/type term across
    /// `RecordVal`, `If`, `Force` (incl. outer-`env` `Value::Lazy`), `Let`, `LetPair`, `Borrow`,
    /// `Match`, builtin return types (e.g. `array_get`), and outer-`env` `Value::Record`
    /// without deep-cloning `lh.expr` (`R11-S3-07`, `R12-S3-06`).
    fn proj_is_erased_in_scope<'a>(
        &'a self,
        expr: &'a Term,
        field: &str,
        env: &[EnvSlot],
        depth: usize,
        scope: &mut ErasureScope<'a>,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        if self.charge_steps(1).is_err() {
            return false;
        }
        match expr {
            Term::RecordVal(fs) => {
                if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                    return false;
                }
                if let Some((_, v)) = fs.iter().find(|(k, _)| k == field) {
                    return self.is_erased_proof_term_in_scope(v, env, depth - 1, scope);
                }
            }
            Term::If {
                then_br, else_br, ..
            } => {
                return self.proj_is_erased_in_scope(then_br, field, env, depth - 1, scope)
                    && self.proj_is_erased_in_scope(else_br, field, env, depth - 1, scope);
            }
            Term::Let { .. } => {
                let saved = scope.len();
                let mut cur = expr;
                let mut count = 0usize;
                while let Term::Let { mult, ty, body, .. } = cur {
                    count += 1;
                    if count.is_multiple_of(16) && self.charge_steps(1).is_err() {
                        scope.truncate(saved);
                        return false;
                    }
                    let is_e =
                        *mult == Usage::Zero || self.is_erased_type_in_scope(ty, 8, scope, env);
                    let is_pf = self.is_prop_family_binder(ty, 8);
                    scope.push(is_e, LocalTy::Borrowed(ty), is_pf);
                    cur = body;
                }
                let ok = self.proj_is_erased_in_scope(cur, field, env, depth - 1, scope);
                scope.truncate(saved);
                return ok;
            }
            Term::Force(inner) => {
                if let Term::LazyVal(body) = inner.as_ref() {
                    return self.proj_is_erased_in_scope(body, field, env, depth - 1, scope);
                }
                if let Some(Value::Lazy(lh)) = self.lookup_env_val(inner, env, scope.len(), 6) {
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
                    return self.proj_is_erased_in_scope(
                        &lh.expr,
                        field,
                        &lh_slots,
                        depth - 1,
                        &mut lh_scope,
                    );
                }
            }
            _ => {}
        }
        if self.is_erased_proof_term_in_scope(expr, env, depth - 1, scope) {
            return true;
        }
        if let Some(rec_ty) = self.infer_erasure_type_hint(expr, env, scope, 6) {
            let u = self.unfold_type_head(rec_ty.as_ref(), 8);
            let u2;
            let rec_ref = if let Term::BorrowTy(inner) = u.as_ref() {
                u2 = self.unfold_type_head(inner, 8);
                u2.as_ref()
            } else {
                u.as_ref()
            };
            if let Term::RecordTy(fs) = rec_ref {
                if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                    return false;
                }
                if let Some((_, fty)) = fs.iter().find(|(k, _)| k == field)
                    && self.is_erased_type_in_scope(fty, 8, scope, env)
                {
                    return true;
                }
            }
        }
        match self.lookup_env_val(expr, env, scope.len(), 6) {
            Some(Value::Erased) => true,
            Some(Value::Record(fs)) => {
                if fs.len() >= 16 && self.charge_steps(fs.len() / 16).is_err() {
                    return false;
                }
                fs.iter()
                    .find(|(k, _)| k == field)
                    .is_some_and(|(_, v)| matches!(v, Value::Erased))
            }
            _ => false,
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
                let hint = env_ty_hints.get(i).and_then(|h| h.as_ref().map(Arc::clone));
                EnvSlot::val_full(v.clone(), false, pf, etv || pf, hint)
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
            | Term::FlatProof(_) => true,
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
            Term::Rec { arg_ty, ret_ty, .. } => {
                self.is_rec_ret_erased(arg_ty, ret_ty, scope, env, 8)
            }
            Term::Pair { sigma_ty, .. } => self.is_erased_type_in_scope(sigma_ty, 8, scope, env),
            Term::Proj { expr, field } => {
                self.proj_is_erased_in_scope(expr, field, env, depth, scope)
            }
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
                | Term::RecordTy(_)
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
                | Term::Ctor { .. }
                | Term::RecordVal(_) => false,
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
                    if let Term::Global(name) = head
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
                    (
                        (matches!(p.0, Value::Erased), LocalTy::None, false),
                        (matches!(p.1, Value::Erased), LocalTy::None, false),
                    )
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
            Term::Match { ret_ty, arms, .. } => {
                if self.is_erased_type_in_scope(ret_ty, 8, scope, env) {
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
                GlobalKey::Builtin(b) => return builtin_spec(*b).is_some(),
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
            // `Prop`-returning proof functions are erased proofs, NOT runtime closures (`R4-S3-04`).
            if self.is_erased_type(contract, 16) {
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
            if self.is_erased_type(&l.contract, 16) {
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
            Term::Sort(_)
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::RecordTy(_)
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::DataTy { .. }
            | Term::Pi { .. }
            | Term::Sigma { .. }
            | Term::Eq { .. }
            | Term::Refl { .. } => Ok(Value::Erased),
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
                    EnvSlot::Val { val, .. } => Ok(val.clone()),
                    EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. } => {
                        Err(EvalError::FirstClassFunctionEscaped)
                    }
                }
            }
            Term::Global(key) => match key {
                GlobalKey::Builtin(BuiltinId::DirEmpty) => Ok(Value::dir(Dir::new())),
                GlobalKey::Builtin(b) if builtin_spec(*b).is_some() => {
                    Err(EvalError::FirstClassFunctionEscaped)
                }
                GlobalKey::Builtin(_) => Ok(Value::Erased),
                GlobalKey::Layer { idx, slot } => {
                    let erased = self.is_erased_proof_term(term, env, 8);
                    self.check_step_budget()?;
                    if erased {
                        return Ok(Value::Erased);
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
                    let val = self.eval_inner(&resolved, &mut [], depth + 1, task_live)?;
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
                GlobalKey::Prior(s) => Err(EvalError::UnknownSlot(format!("prior:{s}"))),
                GlobalKey::Meta(m) => Err(EvalError::UnknownSlot(format!("meta:{m}"))),
                GlobalKey::Slot(name) => {
                    let erased = self.is_erased_proof_term(term, env, 8);
                    self.check_step_budget()?;
                    if erased {
                        return Ok(Value::Erased);
                    }
                    let sp = SlotPath::from_dotted(name);
                    self.eval_slot_depth(&sp, depth + 1, task_live)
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
            Term::Rec { arg_ty, ret_ty, .. } => {
                let mut scope = ErasureScope::new();
                let erased = self.is_rec_ret_erased(arg_ty, ret_ty, &mut scope, env, 16);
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
                // Unfold parameterized type aliases & check BOTH `fst_ty` and dependent `snd_ty` (`R2-S3-09`, `R4-S3-04`, `R10-S3-03`)!
                let unfolded_sig = self.unfold_type_head(sigma_ty, 16);
                self.check_step_budget()?;
                let fst_erased = *fst_mult == Usage::Zero
                    || matches!(unfolded_sig.as_ref(), Term::Sigma { fst_ty, .. } if self.is_erased_type_in_env(fst_ty, 16, env))
                    || self.is_erased_proof_term(fst, env, 8);
                self.check_step_budget()?;
                let v1 = if fst_erased {
                    Value::Erased
                } else {
                    self.eval_inner(fst, env, depth + 1, task_live)?
                };
                let snd_erased = matches!(unfolded_sig.as_ref(), Term::Sigma { snd_ty, .. }
                    if self.subst_top_bounded_eval(snd_ty, fst, 0).is_some_and(|st| self.is_erased_type_in_env(&st, 16, env)))
                    || self.is_erased_proof_term(snd, env, 8);
                self.check_step_budget()?;
                let v2 = if snd_erased {
                    Value::Erased
                } else {
                    self.eval_inner(snd, env, depth + 1, task_live)?
                };
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::pair(v1, v2))
            }
            Term::LetPair { pair, body } => {
                let pv = self.eval_inner(pair, env, depth + 1, task_live)?;
                let (v1, v2) = if matches!(pv, Value::Erased) {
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
                    return Ok(Value::Erased);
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
            Term::RecordVal(fields) => {
                let key_bytes: usize = fields.iter().map(|(k, _)| k.len()).sum();
                let overhead = (fields.len() / 8).saturating_add(key_bytes / 64);
                if overhead > 0 {
                    self.charge_steps(overhead)?;
                }
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let erased = self.is_erased_proof_term(v, env, 8);
                    self.check_step_budget()?;
                    let fv = if erased {
                        Value::Erased
                    } else {
                        self.eval_inner(v, env, depth + 1, task_live)?
                    };
                    out.push((k.clone(), fv));
                }
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::record(out))
            }
            Term::Proj { expr, field } => {
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    return Ok(Value::Erased);
                }
                let rec = self.eval_inner(expr, env, depth + 1, task_live)?;
                let Value::Record(fields) = &rec else {
                    return Err(EvalError::TypeError("Proj expected Record".into()));
                };
                if fields.len() >= 16 {
                    self.charge_steps(fields.len() / 16)?;
                }
                fields
                    .iter()
                    .find(|(k, _)| k == field)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| EvalError::TypeError(format!("unknown record field '{field}'")))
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
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    return Ok(Value::Erased);
                }
                let lv = self.eval_inner(expr, env, depth + 1, task_live)?;
                if matches!(lv, Value::Erased) {
                    return Ok(Value::Erased);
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
                let erased = self.is_erased_proof_term(&handle.expr, &slots, 8);
                self.check_step_budget()?;
                if erased {
                    return Ok(Value::Erased);
                }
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
                let mut vals = Vec::with_capacity(fields.len());
                for (i, f) in fields.iter().enumerate() {
                    let erased_field = match slot_opt {
                        Some(ResolvedSlot::DataDecl { ctors, .. }) => ctors
                            .get(*ctor_idx)
                            .and_then(|c| c.fields.get(i))
                            .is_some_and(|(u, fty)| {
                                if *u == Usage::Zero {
                                    return true;
                                }
                                if type_args.is_empty() {
                                    self.is_erased_type_in_env(fty, 16, env)
                                } else {
                                    self.subst_params_bounded_eval(fty, type_args).is_some_and(
                                        |inst| self.is_erased_type_in_env(&inst, 16, env),
                                    )
                                }
                            }),
                        Some(ResolvedSlot::StructDecl { fields: sfs, .. }) => sfs
                            .get(i)
                            .is_some_and(|(_, fty)| self.is_erased_type_in_env(fty, 16, env)),
                        _ => false,
                    };
                    self.check_step_budget()?;
                    let erased_val = erased_field || self.is_erased_proof_term(f, env, 8);
                    self.check_step_budget()?;
                    if erased_val {
                        vals.push(Value::Erased);
                    } else {
                        vals.push(self.eval_inner(f, env, depth + 1, task_live)?);
                    }
                }
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::data(data_name.clone(), *ctor_idx, vals))
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                let ret_erased = self.is_erased_type_in_env(ret_ty, 16, env);
                self.check_step_budget()?;
                if ret_erased {
                    return Ok(Value::Erased);
                }
                let Some((data_name, ctor_idx, fields)) = self
                    .eval_inner(scrutinee, env, depth + 1, task_live)?
                    .into_data()
                else {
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
                let target_slot =
                    self.eval_to_slot(target, env, Usage::Many, depth + 1, task_live)?;
                let target_slot = self.attach_binding_ty_hint(target_slot, None, target, env)?;
                let mut obs_env = self.extend_env_metered(env, 1)?;
                obs_env.push(target_slot.clone());
                let obs_erased = self.is_erased_proof_term(obs, &obs_env, 8);
                self.check_step_budget()?;
                let obs_slot = if obs_erased {
                    let obs_pf = self.is_prop_family_term(obs, &obs_env);
                    let obs_etv = obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                    self.check_step_budget()?;
                    EnvSlot::erased_full(obs_pf, obs_etv)
                } else {
                    let obs_val = self.eval_inner(obs, &mut obs_env, depth + 1, task_live)?;
                    if matches!(obs_val, Value::Erased) {
                        let obs_pf = self.is_prop_family_term(obs, &obs_env);
                        let obs_etv = obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                        self.check_step_budget()?;
                        EnvSlot::erased_full(obs_pf, obs_etv)
                    } else {
                        let th = self.infer_small_closed_ty(obs, &obs_env);
                        self.check_step_budget()?;
                        EnvSlot::val(obs_val).with_ty_hint(th)
                    }
                };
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
            let erased = *mult == Usage::Zero || self.is_erased_type_in_env(ty, 16, &next_env);
            self.check_step_budget()?;
            let slot = if erased {
                let is_pf =
                    self.is_prop_family_binder(ty, 8) || self.is_prop_family_term(val, &next_env);
                let is_etv = is_pf || self.is_erased_type_in_env(val, 8, &next_env);
                self.check_step_budget()?;
                EnvSlot::erased_full(is_pf, is_etv)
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
        // If `inner` is wholly an erased proof/type term, represent it as canonical `Term::Prop`
        // with empty `env_data` so `Force` yields `Value::Erased` without dangling vars (`R8-S3-01`).
        let wholly_erased = self.is_erased_proof_term(inner, env, 8);
        self.check_step_budget()?;
        if wholly_erased {
            self.arena.alloc_symbolic(task_live, 1);
            return Ok(Value::lazy(LazyHandle {
                root_spec: Some(self.object.root_spec.clone()),
                slot: None,
                expr: Term::prop(),
                env_data: Vec::new(),
                env_type_flags: Vec::new(),
                env_ty_hints: Vec::new(),
            }));
        }
        let used_vars = self.collect_runtime_free_vars(inner, env)?;
        let mut any_used = false;
        for (pos, s) in env.iter().enumerate() {
            let db_idx = env.len() - 1 - pos;
            if used_vars.contains(&db_idx) {
                if matches!(
                    s,
                    EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. }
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
                                        | Value::Record(_)
                                        | Value::Pair(_)
                                        | Value::Lazy(_)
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
            let erased = *lm == Usage::Zero || self.is_erased_type_in_env(ty, 16, &next_env);
            self.check_step_budget()?;
            let slot = if erased {
                let is_pf =
                    self.is_prop_family_binder(ty, 8) || self.is_prop_family_term(val, &next_env);
                let is_etv = is_pf || self.is_erased_type_in_env(val, 8, &next_env);
                self.check_step_budget()?;
                EnvSlot::erased_full(is_pf, is_etv)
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
                let erased = self.is_erased_proof_term(term, env, 8);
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
            Term::Rec { arg_ty, ret_ty, .. } => {
                let mut scope = ErasureScope::new();
                let erased = self.is_rec_ret_erased(arg_ty, ret_ty, &mut scope, env, 16);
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
                        ty_hint,
                    } => {
                        let pf = *prop_family;
                        let etv = *erased_type_val;
                        let th = ty_hint.clone();
                        // Move linear `Usage::One` values in `O(1)` ONLY when the binding site
                        // verified single runtime use (`linear == true`, `R2-S3-11`, `R3-S3-01`)!
                        if mult == Usage::One && *linear {
                            let moved = std::mem::replace(val, Value::Erased);
                            Ok(EnvSlot::val_full(moved, true, pf, etv, th))
                        } else {
                            Ok(EnvSlot::val_full(
                                val.clone(),
                                mult == Usage::One,
                                pf,
                                etv,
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
                    if builtin_spec(*b).is_some() {
                        return Ok(EnvSlot::PartialBuiltin {
                            builtin: *b,
                            args: Vec::new(),
                        });
                    }
                    return Ok(EnvSlot::erased_full(false, true));
                }
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    let pf = self.is_prop_family_term(term, env);
                    let etv = pf || self.is_erased_type_in_env(term, 8, env);
                    self.check_step_budget()?;
                    return Ok(EnvSlot::erased_full(pf, etv));
                }
                let is_fn = self.is_function_global(key);
                self.check_step_budget()?;
                if is_fn {
                    return Ok(EnvSlot::SecondClass {
                        term: Arc::new(term.clone()),
                        env: Arc::from([]),
                        ty_hint: self
                            .lookup_slot_contract(key)
                            .and_then(clone_small_closed_ty),
                    });
                }
                let th = self
                    .lookup_slot_contract(key)
                    .and_then(clone_small_closed_ty);
                Ok(
                    EnvSlot::with_mult(mult, self.eval_inner(term, env, depth + 1, task_live)?)
                        .with_ty_hint(th),
                )
            }
            Term::Let { .. } => self.eval_to_slot_let_chain(term, env, mult, depth, task_live),
            Term::LetPair { pair, body } => {
                self.charge_steps(1)?;
                let pv = self.eval_inner(pair, env, depth + 1, task_live)?;
                let (v1, v2) = if matches!(pv, Value::Erased) {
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
                let target_slot =
                    self.eval_to_slot(target, env, Usage::Many, depth + 1, task_live)?;
                let target_slot = self.attach_binding_ty_hint(target_slot, None, target, env)?;
                let mut obs_env = self.extend_env_metered(env, 1)?;
                obs_env.push(target_slot.clone());
                let obs_erased = self.is_erased_proof_term(obs, &obs_env, 8);
                self.check_step_budget()?;
                let obs_slot = if obs_erased {
                    let obs_pf = self.is_prop_family_term(obs, &obs_env);
                    let obs_etv = obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                    self.check_step_budget()?;
                    EnvSlot::erased_full(obs_pf, obs_etv)
                } else {
                    let obs_val = self.eval_inner(obs, &mut obs_env, depth + 1, task_live)?;
                    if matches!(obs_val, Value::Erased) {
                        let obs_pf = self.is_prop_family_term(obs, &obs_env);
                        let obs_etv = obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                        self.check_step_budget()?;
                        EnvSlot::erased_full(obs_pf, obs_etv)
                    } else {
                        let th = self.infer_small_closed_ty(obs, &obs_env);
                        self.check_step_budget()?;
                        EnvSlot::val(obs_val).with_ty_hint(th)
                    }
                };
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
                let erased = self.is_erased_proof_term(term, env, 8);
                self.check_step_budget()?;
                if erased {
                    let pf = self.is_prop_family_term(term, env);
                    let etv = pf || self.is_erased_type_in_env(term, 8, env);
                    self.check_step_budget()?;
                    return Ok(EnvSlot::erased_full(pf, etv));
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
                ret_ty,
                arms,
            } => {
                self.charge_steps(1)?;
                let ret_erased = self.is_erased_type_in_env(ret_ty, 16, env);
                self.check_step_budget()?;
                if ret_erased {
                    let pf = self.is_prop_family_binder(ret_ty, 8)
                        || self.is_prop_family_term(term, env);
                    let etv = pf || self.is_erased_type_in_env(term, 8, env);
                    self.check_step_budget()?;
                    return Ok(EnvSlot::erased_full(pf, etv));
                }
                let Some((data_name, ctor_idx, fields)) = self
                    .eval_inner(scrutinee, env, depth + 1, task_live)?
                    .into_data()
                else {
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
                if matches!(val, Value::Erased) {
                    let pf = self.is_prop_family_term(term, env);
                    let etv = pf || self.is_erased_type_in_env(term, 8, env);
                    self.check_step_budget()?;
                    Ok(EnvSlot::erased_full(pf, etv))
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
                    ty_hint,
                    ..
                } => EnvSlot::val_full(
                    val,
                    mult == Usage::One,
                    prop_family,
                    erased_type_val,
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
        match self.force_pending_arg(arg, Usage::Many, depth, task_live)? {
            EnvSlot::Val { val, .. } => Ok(val),
            EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. } => {
                Err(EvalError::FirstClassFunctionEscaped)
            }
        }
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
        match self.eval_app_spine_to_slot(term, env, Usage::Many, depth, task_live)? {
            EnvSlot::Val { val, .. } => Ok(val),
            EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. } => {
                Err(EvalError::FirstClassFunctionEscaped)
            }
        }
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
        // Erase applied `Prop`/type families immediately before resolving abstract heads (`R4-S3-04`, `R13-S3-04`).
        let erased = self.is_erased_proof_term(term, env, 8);
        self.check_step_budget()?;
        if erased {
            let slot = self.erased_slot_for_term(term, env);
            self.check_step_budget()?;
            return Ok(slot);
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
                    EnvSlot::Val {
                        val: Value::Erased,
                        prop_family,
                        ..
                    } => {
                        // Applying an erased `Prop`/proof function preserves `prop_family` (`R5-S3-07`, `R13-S3-04`)!
                        return Ok(EnvSlot::erased_full(prop_family, prop_family));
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
                    let param_erased = *mult == Usage::Zero
                        || if let Some(ref inst) = inst_param_ty {
                            let mut empty_scope = ErasureScope::new();
                            self.is_erased_type_in_scope(inst, 16, &mut empty_scope, &start_env)
                        } else {
                            self.is_erased_type_in_scope(param_ty, 16, &mut lam_scope, &start_env)
                        };
                    self.check_step_budget()?;
                    let is_pf = self.is_prop_family_binder(eff_param_ty, 8)
                        || (param_erased && self.is_prop_family_term(a, env));
                    let is_etv = is_pf || (param_erased && self.is_erased_type_in_env(a, 8, env));
                    self.check_step_budget()?;
                    let p_hint = self.local_ty_shared(param_ty);
                    lam_scope.push(param_erased, p_hint, is_pf);
                    let eff = if param_erased {
                        Usage::Zero
                    } else if *mult == Usage::One
                        && self.check_linear_single_use(param_ty, body, 0, rem_lams)?
                    {
                        Usage::One
                    } else {
                        Usage::Many
                    };
                    mults.push(Some((eff, is_pf, is_etv)));
                    cur = body;
                } else {
                    mults.push(None);
                }
            }
            // Evaluate `Usage::One` arguments FIRST so linear values are moved out of `env`
            // BEFORE any `PendingArg::Uneval` clones `env` (`Arc::strong_count` stays 1)!
            let mut slots_out: Vec<Option<PendingArg>> = vec![None; total_args];
            for (i, (a, m_opt)) in spine.iter().zip(mults.iter()).enumerate() {
                if matches!(m_opt, Some((Usage::One, _, _))) {
                    let s = self.eval_to_slot(a, env, Usage::One, depth + 1, task_live)?;
                    let s = self.attach_binding_ty_hint(s, None, a, env)?;
                    slots_out[i] = Some(PendingArg::Slot(s));
                }
            }
            let mut env_snap: Option<Arc<[EnvSlot]>> = None;
            for (i, (a, m_opt)) in spine.into_iter().zip(mults).enumerate() {
                if let Some(pa) = slots_out[i].take() {
                    args.push_back(pa);
                } else if let Some((Usage::Zero, is_pf, is_etv)) = m_opt {
                    args.push_back(PendingArg::Slot(EnvSlot::erased_full(is_pf, is_etv)));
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
        self.apply_callable_to_slot(root, start_env, args, res_mult, depth + 1, task_live)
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
                                || self.is_erased_type_in_env(param_ty, 16, &cur_env);
                            self.check_step_budget()?;
                            let slot = if param_erased {
                                let (arg_pf, arg_etv) = match &arg {
                                    PendingArg::Uneval { term, env } => {
                                        let pf = self.is_prop_family_term(term, env);
                                        let etv = pf || self.is_erased_type_in_env(term, 8, env);
                                        (pf, etv)
                                    }
                                    PendingArg::Slot(EnvSlot::Val {
                                        prop_family,
                                        erased_type_val,
                                        ..
                                    }) => (*prop_family, *erased_type_val),
                                    PendingArg::Slot(_) => (false, false),
                                };
                                let is_pf = self.is_prop_family_binder(param_ty, 8) || arg_pf;
                                let is_etv = is_pf || arg_etv;
                                self.check_step_budget()?;
                                EnvSlot::erased_full(is_pf, is_etv)
                            } else {
                                let eff_mult = if *mult == Usage::One
                                    && self.check_linear_single_use(param_ty, body, 0, rem_lams)?
                                {
                                    Usage::One
                                } else {
                                    Usage::Many
                                };
                                let need_arg_hint = clone_small_closed_ty(param_ty).is_none()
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
                                    .with_ty_hint(clone_small_closed_ty(param_ty));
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
                            mult, arg_ty, body, ..
                        } => {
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
                            let need_arg_hint = clone_small_closed_ty(arg_ty).is_none()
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
                                .with_ty_hint(clone_small_closed_ty(arg_ty));
                            let slot = if let Some((ut, ue)) = uneval_hint
                                && matches!(slot, EnvSlot::Val { ty_hint: None, .. })
                            {
                                let th = self.infer_small_closed_ty(&ut, &ue);
                                self.check_step_budget()?;
                                slot.with_ty_hint(th)
                            } else {
                                slot
                            };
                            let rec_arc = match &root {
                                CallableRoot::Shared(a) if std::ptr::eq(cur_ref, a.as_ref()) => {
                                    Arc::clone(a)
                                }
                                _ => self.clone_term_metered_arc(cur_ref)?,
                            };
                            let rec_self = EnvSlot::SecondClass {
                                term: rec_arc,
                                env: self.snapshot_env(&cur_env)?,
                                ty_hint: None,
                            };
                            cur_env.push(rec_self);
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
                                || self.is_erased_type_in_env(ty, 16, &cur_env);
                            self.check_step_budget()?;
                            let slot = if erased {
                                let is_pf = self.is_prop_family_binder(ty, 8)
                                    || self.is_prop_family_term(val, &cur_env);
                                let is_etv = is_pf || self.is_erased_type_in_env(val, 8, &cur_env);
                                self.check_step_budget()?;
                                EnvSlot::erased_full(is_pf, is_etv)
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
                            let (v1, v2) = if matches!(pv, Value::Erased) {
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
                            let target_slot = self.eval_to_slot(
                                target,
                                &mut cur_env,
                                Usage::Many,
                                depth + 1,
                                task_live,
                            )?;
                            let target_slot =
                                self.attach_binding_ty_hint(target_slot, None, target, &cur_env)?;
                            let mut obs_env = self.extend_env_metered(&cur_env, 1)?;
                            obs_env.push(target_slot.clone());
                            let obs_erased = self.is_erased_proof_term(obs, &obs_env, 8);
                            self.check_step_budget()?;
                            let obs_slot = if obs_erased {
                                let obs_pf = self.is_prop_family_term(obs, &obs_env);
                                let obs_etv =
                                    obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                                self.check_step_budget()?;
                                EnvSlot::erased_full(obs_pf, obs_etv)
                            } else {
                                let obs_val =
                                    self.eval_inner(obs, &mut obs_env, depth + 1, task_live)?;
                                if matches!(obs_val, Value::Erased) {
                                    let obs_pf = self.is_prop_family_term(obs, &obs_env);
                                    let obs_etv =
                                        obs_pf || self.is_erased_type_in_env(obs, 8, &obs_env);
                                    self.check_step_budget()?;
                                    EnvSlot::erased_full(obs_pf, obs_etv)
                                } else {
                                    let th = self.infer_small_closed_ty(obs, &obs_env);
                                    self.check_step_budget()?;
                                    EnvSlot::val(obs_val).with_ty_hint(th)
                                }
                            };
                            cur_env.push(target_slot);
                            cur_env.push(obs_slot);
                            cur_ref = cont;
                        }
                        Term::If {
                            cond,
                            then_br,
                            else_br,
                        } => {
                            let erased = self.is_erased_proof_term(cur_ref, &cur_env, 8);
                            self.check_step_budget()?;
                            if erased {
                                let slot = self.erased_slot_for_term(cur_ref, &cur_env);
                                self.check_step_budget()?;
                                return Ok(slot);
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
                            ret_ty,
                            arms,
                        } => {
                            let ret_erased = self.is_erased_type_in_env(ret_ty, 16, &cur_env);
                            self.check_step_budget()?;
                            if ret_erased {
                                let pf = self.is_prop_family_binder(ret_ty, 8);
                                let etv = pf || self.is_erased_type_in_env(cur_ref, 8, &cur_env);
                                self.check_step_budget()?;
                                return Ok(EnvSlot::erased_full(pf, etv));
                            }
                            let Some((data_name, ctor_idx, fields)) = self
                                .eval_inner(scrutinee, &mut cur_env, depth + 1, task_live)?
                                .into_data()
                            else {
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
                                EnvSlot::Val {
                                    val: Value::Erased,
                                    prop_family,
                                    ..
                                } => {
                                    return Ok(EnvSlot::erased_full(prop_family, prop_family));
                                }
                                EnvSlot::Val { .. } => {
                                    return Err(EvalError::TypeError(
                                        "cannot apply non-callable local value".into(),
                                    ));
                                }
                            }
                        }
                        Term::Global(key) => {
                            if let GlobalKey::Builtin(b) = key
                                && builtin_spec(*b).is_some()
                            {
                                return self.eval_builtin_pending_to_slot(
                                    *b,
                                    args,
                                    res_mult,
                                    depth + 1,
                                    task_live,
                                );
                            }
                            let erased = self.is_erased_proof_term(cur_ref, &cur_env, 8);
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
                        Term::Proj { .. } | Term::Force(_) => {
                            // Applied erased proof-function stored in a Record or LazyVal (`R6-S3-07`, `R13-S3-04`)!
                            let head_val =
                                self.eval_inner(cur_ref, &mut cur_env, depth + 1, task_live)?;
                            if matches!(head_val, Value::Erased) {
                                let slot = self.erased_slot_for_term(cur_ref, &cur_env);
                                self.check_step_budget()?;
                                return Ok(slot);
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
        match self.eval_builtin_pending_to_slot(builtin, args, Usage::Many, depth, task_live)? {
            EnvSlot::Val { val, .. } => Ok(val),
            EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. } => {
                Err(EvalError::FirstClassFunctionEscaped)
            }
        }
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
                    EnvSlot::SecondClass { .. } | EnvSlot::PartialBuiltin { .. } => {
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
                if !args.is_empty() {
                    return Err(EvalError::TypeError(
                        "builtin `EqSubst` returned non-callable value with extra args".into(),
                    ));
                }
                return Ok(slot);
            }
            b if b.is_proof_builtin() => Value::Unit,
            _ => return Err(EvalError::UnknownSlot(format!("{builtin:?}"))),
        };
        if !args.is_empty() {
            return Err(EvalError::TypeError(format!(
                "builtin `{builtin:?}` returned non-callable value with extra args"
            )));
        }
        Ok(EnvSlot::with_mult(res_mult, val))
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
            EnvSlot::SecondClass { term, env, .. } => match self.apply_callable_to_slot(
                CallableRoot::Shared(Arc::clone(term)),
                self.clone_env_metered(env)?,
                pending,
                Usage::Many,
                depth,
                task_live,
            )? {
                EnvSlot::Val { val, .. } => Ok(val),
                _ => Err(EvalError::FirstClassFunctionEscaped),
            },
            EnvSlot::PartialBuiltin {
                builtin,
                args: prev,
            } => {
                let mut combined: VecDeque<PendingArg> = prev.iter().cloned().collect();
                combined.extend(pending);
                self.eval_builtin_pending_to_val(*builtin, combined, depth, task_live)
            }
            EnvSlot::Val {
                val: Value::Erased,
                linear: false,
                ..
            } => {
                self.charge_steps(1)?;
                Ok(Value::Erased)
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

    /// Move out of a linear (`Usage::One`) variable in `O(1)` when available (`R2-S3-11`).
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
            b if b.is_proof_builtin()
                && builtin_spec(b).is_some_and(|(arity, _)| spine.len() == arity) =>
            {
                Ok(Some(Value::Unit))
            }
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
                        | Term::RecordTy(_)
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
                            arg_ty,
                            ret_ty,
                            body,
                            ..
                        } => {
                            let erased =
                                self.is_rec_ret_erased(arg_ty, ret_ty, &mut scope, env, 16);
                            self.check_step_budget()?;
                            if !erased {
                                let arg_e = *mult == Usage::Zero
                                    || self.is_erased_type_in_scope(arg_ty, 16, &mut scope, env);
                                self.check_step_budget()?;
                                let arg_pf = self.is_prop_family_binder(arg_ty, 8);
                                self.check_step_budget()?;
                                self.charge_term_weight_div(arg_ty, 16)?;
                                self.charge_term_weight_div(ret_ty, 16)?;
                                let rec_ty = LocalTy::Shared(Arc::new(Term::pi(
                                    *mult,
                                    (**arg_ty).clone(),
                                    (**ret_ty).clone(),
                                )));
                                // Shift `arg_ty` by `+1` for `rec_self` matching kernel `with_rec_locals` (`R11-S3-02`)!
                                let shifted_arg_ty = self
                                    .shift_bounded_eval(arg_ty, 1)
                                    .map(|t| LocalTy::Shared(Arc::new(t)))
                                    .unwrap_or(LocalTy::None);
                                stack.push(FreeVarAction::PopTo(scope.len()));
                                scope.push(false, rec_ty, false);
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
                                    arg_ty,
                                    ret_ty,
                                    body,
                                    ..
                                } => {
                                    let saved = scope.len();
                                    if let Some(first) = erased_args.first_mut() {
                                        *first = *mult == Usage::Zero
                                            || self.is_erased_type_in_scope(
                                                arg_ty, 16, &mut scope, env,
                                            );
                                        self.check_step_budget()?;
                                    }
                                    if erased_args.len() > 1 {
                                        let arg_pf = self.is_prop_family_binder(arg_ty, 8);
                                        self.check_step_budget()?;
                                        self.charge_term_weight_div(arg_ty, 16)?;
                                        self.charge_term_weight_div(ret_ty, 16)?;
                                        let rec_ty = LocalTy::Shared(Arc::new(Term::pi(
                                            *mult,
                                            (**arg_ty).clone(),
                                            (**ret_ty).clone(),
                                        )));
                                        let shifted_arg_ty = self
                                            .shift_bounded_eval(arg_ty, 1)
                                            .map(|t| LocalTy::Shared(Arc::new(t)))
                                            .unwrap_or(LocalTy::None);
                                        scope.push(false, rec_ty, false);
                                        scope.push(erased_args[0], shifted_arg_ty, arg_pf);
                                        let mut cur = body.as_ref();
                                        let mut idx = 1usize;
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
                                    (matches!(p.0, Value::Erased), LocalTy::None, false),
                                    (matches!(p.1, Value::Erased), LocalTy::None, false),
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
                        Term::RecordVal(fs) => {
                            for (_, v) in fs.iter().rev() {
                                let erased =
                                    self.is_erased_proof_term_in_scope(v, env, 8, &mut scope);
                                self.check_step_budget()?;
                                if !erased {
                                    stack.push(FreeVarAction::Visit(v));
                                }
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
                        Term::Proj { expr, .. } | Term::Force(expr) => {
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
                            ret_ty,
                            arms,
                        } => {
                            let ret_erased =
                                self.is_erased_type_in_scope(ret_ty, 16, &mut scope, env);
                            self.check_step_budget()?;
                            if ret_erased {
                                continue;
                            }
                            let scrut_data: Option<(SlotPath, Vec<Term>)> = self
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
                                        Some((SlotPath::from_dotted(name), args.clone()))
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
                                    scrut_data.as_ref().and_then(|(sp, targs)| {
                                        match self.object.slots.get(sp)? {
                                            ResolvedSlot::DataDecl { ctors, .. } => {
                                                let ctor = ctors.get(a.ctor_idx)?;
                                                if ctor.fields.len() != a.field_count {
                                                    return None;
                                                }
                                                let mut es = Vec::with_capacity(a.field_count);
                                                for (fi, (u, fty)) in ctor.fields.iter().enumerate()
                                                {
                                                    let inst_opt = if targs.is_empty() {
                                                        self.charge_term_weight_div(fty, 16)
                                                            .ok()
                                                            .map(|_| fty.clone())
                                                    } else {
                                                        self.subst_params_bounded_eval(fty, targs)
                                                    };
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
                                                    // Shift instantiated field type by `+fi` matching kernel `push_match_arm_fields` (`R11-S3-02`)!
                                                    let hint = inst_opt
                                                        .and_then(|it| {
                                                            if fi == 0 {
                                                                Some(it)
                                                            } else {
                                                                let fi_s =
                                                                    isize::try_from(fi).ok()?;
                                                                self.shift_bounded_eval(&it, fi_s)
                                                            }
                                                        })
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
                    let mut local = Vec::with_capacity(end - start);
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

        let mut out = Vec::with_capacity(n);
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
            | Term::RecordTy(_)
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
            Term::Rec { body, .. } => {
                if target
                    .checked_add(2)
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
            Term::RecordVal(fs) => {
                let mut total = 0usize;
                for (_, v) in fs {
                    total = total
                        .saturating_add(count_uses(v, target, 0, visited, max_nodes, depth - 1))
                        .min(2);
                    if total >= 2 {
                        return 2;
                    }
                }
                total
            }
            Term::Proj { expr, .. } | Term::Force(expr) => {
                count_uses(expr, target, 0, visited, max_nodes, depth - 1)
            }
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
            Value::Record(fs) => {
                if visited.insert((6, Arc::as_ptr(fs) as usize)) {
                    for (_, v) in fs.iter() {
                        stack.push(v);
                    }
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
pub fn eval_prim_value(op: PrimOp, args: &[Value]) -> Result<Value, EvalError> {
    // Support both 2-arg erased calls and 3-arg full-arity kernel calls for `IntExact` (AUD-070).
    if let PrimOp::IntExact(ok, aop) = op
        && let [Value::Int(k1, a), Value::Int(k2, b), _] = args
        && *k1 == ok
        && *k2 == ok
    {
        let (na, nb) = (ok.normalize(*a), ok.normalize(*b));
        return match eval_arith_checked(ok, aop, na, nb) {
            Some(r) => Ok(Value::Int(ok, r)),
            None => Err(EvalError::PrimOpError(format!(
                "exact arithmetic precondition violated for {ok}.{}",
                aop.name()
            ))),
        };
    }
    if let [Value::Int(k1, a), Value::Int(k2, b)] = args
        && k1 == k2
    {
        let k = *k1;
        let (na, nb) = (k.normalize(*a), k.normalize(*b));
        let sh = (*b as u32) & (k.bits() - 1);
        return match op {
            PrimOp::IntAddWrap(ok) if ok == k => {
                Ok(Value::Int(k, k.normalize(na.wrapping_add(nb))))
            }
            PrimOp::IntSubWrap(ok) if ok == k => {
                Ok(Value::Int(k, k.normalize(na.wrapping_sub(nb))))
            }
            PrimOp::IntMulWrap(ok) if ok == k => {
                Ok(Value::Int(k, k.normalize(na.wrapping_mul(nb))))
            }
            PrimOp::IntArithOk(ok, aop) if ok == k => {
                Ok(Value::Bool(eval_arith_checked(k, aop, na, nb).is_some()))
            }
            PrimOp::IntExact(ok, aop) if ok == k => match eval_arith_checked(k, aop, na, nb) {
                Some(r) => Ok(Value::Int(k, r)),
                None => Err(EvalError::PrimOpError(format!(
                    "exact arithmetic precondition violated for {k}.{}",
                    aop.name()
                ))),
            },
            PrimOp::IntOpt(ok, aop) if ok == k => {
                let (flag, val) = match eval_arith_checked(k, aop, na, nb) {
                    Some(r) => (true, r),
                    None => (false, 0),
                };
                Ok(Value::pair(Value::Bool(flag), Value::Int(k, val)))
            }
            PrimOp::IntAddCarry(ok) if ok == k => {
                let (c, r) = eval_add_carry(k, na, nb);
                Ok(Value::pair(Value::Bool(c), Value::Int(k, r)))
            }
            PrimOp::IntSubBorrow(ok) if ok == k => {
                let (b_flag, r) = eval_sub_borrow(k, na, nb);
                Ok(Value::pair(Value::Bool(b_flag), Value::Int(k, r)))
            }
            PrimOp::IntMulWide(ok) if ok == k => {
                let (hi, lo) = eval_mul_wide(k, na, nb);
                Ok(Value::pair(
                    Value::Int(k, hi),
                    Value::Int(k.unsigned_kind(), lo),
                ))
            }
            PrimOp::IntAnd(ok) if ok == k => Ok(Value::Int(k, na & nb)),
            PrimOp::IntOr(ok) if ok == k => Ok(Value::Int(k, na | nb)),
            PrimOp::IntXor(ok) if ok == k => Ok(Value::Int(k, na ^ nb)),
            PrimOp::IntShl(ok) if ok == k => Ok(Value::Int(k, k.normalize(na.wrapping_shl(sh)))),
            PrimOp::IntShr(ok) if ok == k => {
                let r = if k.is_signed() {
                    (k.as_i64(na) >> sh) as u64
                } else {
                    na >> sh
                };
                Ok(Value::Int(k, k.normalize(r)))
            }
            PrimOp::IntEq(ok) if ok == k => Ok(Value::Bool(na == nb)),
            PrimOp::IntNe(ok) if ok == k => Ok(Value::Bool(na != nb)),
            PrimOp::IntLt(ok) if ok == k => Ok(Value::Bool(if k.is_signed() {
                k.as_i64(na) < k.as_i64(nb)
            } else {
                na < nb
            })),
            PrimOp::IntLe(ok) if ok == k => Ok(Value::Bool(if k.is_signed() {
                k.as_i64(na) <= k.as_i64(nb)
            } else {
                na <= nb
            })),
            _ => Err(EvalError::TypeError(format!(
                "PrimOp {op:?} int kind mismatch"
            ))),
        };
    }
    match (op, args) {
        (PrimOp::IntCast { from, to }, [Value::Int(k1, a)]) if *k1 == from => {
            let v = if from.is_signed() {
                from.as_i64(*a) as u64
            } else {
                from.normalize(*a)
            };
            Ok(Value::Int(to, to.normalize(v)))
        }
        (PrimOp::BoolNot, [Value::Bool(b)]) => Ok(Value::Bool(!b)),
        (PrimOp::BoolAnd, [Value::Bool(a), Value::Bool(b)]) => Ok(Value::Bool(*a && *b)),
        (PrimOp::BoolOr, [Value::Bool(a), Value::Bool(b)]) => Ok(Value::Bool(*a || *b)),
        (PrimOp::StrConcat, [Value::Str(a), Value::Str(b)]) => Ok(Value::str(format!("{a}{b}"))),
        (PrimOp::StrFromU64, [Value::Int(IntKind::U64, n)]) => Ok(Value::str(n.to_string())),
        (PrimOp::BytesLen, [Value::Bytes(b)]) => Ok(Value::Int(IntKind::U64, b.len() as u64)),
        (PrimOp::BytesConcat, [Value::Bytes(a), Value::Bytes(b)]) => {
            let mut out = Vec::with_capacity(a.len() + b.len());
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            Ok(Value::bytes(out))
        }
        (PrimOp::BytesPushLe(k), [Value::Bytes(b), Value::Int(k1, v)]) if *k1 == k => {
            let mut out = Vec::with_capacity(b.len() + k.byte_len());
            out.extend_from_slice(b);
            out.extend_from_slice(&k.normalize(*v).to_le_bytes()[..k.byte_len()]);
            Ok(Value::bytes(out))
        }
        (
            PrimOp::BytesSlice,
            [
                Value::Bytes(b),
                Value::Int(IntKind::U64, off),
                Value::Int(IntKind::U64, len),
            ],
        ) => {
            let s = usize::try_from(*off).unwrap_or(usize::MAX).min(b.len());
            let l = usize::try_from(*len).unwrap_or(usize::MAX);
            let e = s.saturating_add(l).min(b.len());
            Ok(Value::bytes(b[s..e].to_vec()))
        }
        (PrimOp::BytesGet, [Value::Bytes(b), Value::Int(IntKind::U64, i)]) => {
            let (ok, val) = usize::try_from(*i)
                .ok()
                .and_then(|idx| b.get(idx))
                .map_or((false, 0), |&v| (true, v as u64));
            Ok(Value::pair(Value::Bool(ok), Value::Int(IntKind::U8, val)))
        }
        (PrimOp::BytesEq, [Value::Bytes(a), Value::Bytes(b)]) => {
            Ok(Value::Bool(Arc::ptr_eq(a, b) || a == b))
        }
        _ => Err(EvalError::TypeError(format!(
            "PrimOp {op:?} unexpected args"
        ))),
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
