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

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

use glam_kernel::{
    Env, IntKind, PrimOp, Term, Usage, eval_add_carry, eval_arith_checked, eval_mul_wide,
    eval_sub_borrow,
};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::arena::{ArenaStats, ArenaTracker, symbolic_node_count};
use crate::artifact::{Artifact, BlobRope, Dir, LazyArtifact};
use crate::value::{ArrayBuf, LazyHandle, Value};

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

    // Opaque Merkle artifact & assembly types (first-order data).
    env.insert_opaque("Dir", Term::Type(0));
    env.insert_opaque("Blob", Term::Type(0));
    env.insert_opaque("Cursor", Term::Type(0));
    env.insert_opaque(
        "Obligation",
        Term::arrow(Usage::Zero, Term::Prop, Term::Type(0)),
    );
    let u64_fn = Term::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone());
    env.insert_opaque("wrap_cycles", u64_fn.clone());
    env.insert_opaque("wrap_taint", u64_fn);

    // `array_tabulate : (0 T : Type 0) -> (n : U64) -> (f : U64 -> T) -> Array n T`
    // De Bruijn under `T` (2), `n` (1), `f` (0): `Array (Var 1) (Var 2)`
    env.insert_opaque(
        "array_tabulate",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `array_map : (0 A : Type 0) -> (0 B : Type 0) -> (0 n : U64) -> (A -> B) -> Array n A -> Array n B`
    env.insert_opaque(
        "array_map",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
            Term::pi(
                Usage::Zero,
                Term::Type(0),
                Term::pi(
                    Usage::Zero,
                    u64_ty.clone(),
                    Term::pi(
                        Usage::Many,
                        Term::arrow(Usage::Many, Term::Var(2), Term::Var(1)),
                        Term::pi(
                            Usage::One,
                            Term::array_ty(Term::Var(1), Term::Var(3)),
                            Term::array_ty(Term::Var(2), Term::Var(3)),
                        ),
                    ),
                ),
            ),
        ),
    );

    // `array_get : (0 T : Type 0) -> (0 n : U64) -> Array n T -> U64 -> T`
    env.insert_opaque(
        "array_get",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `array_set : (0 T : Type 0) -> (0 n : U64) -> (1 arr : Array n T) -> U64 -> T -> Array n T`
    env.insert_opaque(
        "array_set",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `array_reduce : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> T`
    env.insert_opaque(
        "array_reduce",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `array_scan : (0 T : Type 0) -> (0 n : U64) -> T -> (T -> T -> T) -> Array n T -> (Array n T ⊗ T)`
    env.insert_opaque(
        "array_scan",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `array_u32_to_bytes_le : (0 n : U64) -> Array n U32 -> Bytes`
    env.insert_opaque(
        "array_u32_to_bytes_le",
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

    // `for_range : (0 S : Type 0) -> U64 -> S -> (U64 -> S -> S) -> S`
    env.insert_opaque(
        "for_range",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `for_range_lin : (0 S : Type 0) -> U64 -> (1 init : S) -> (U64 -> (1 s : S) -> S) -> S`
    env.insert_opaque(
        "for_range_lin",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `iterate_until : (0 S : Type 0) -> U64 -> S -> (S -> (Bool ⊗ S)) -> S`
    env.insert_opaque(
        "iterate_until",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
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

    // `par_pair : (0 A : Type 0) -> (0 B : Type 0) -> A -> B -> (A ⊗ B)`
    env.insert_opaque(
        "par_pair",
        Term::pi(
            Usage::Zero,
            Term::Type(0),
            Term::pi(
                Usage::Zero,
                Term::Type(0),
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
    env.insert_opaque("dir_empty", Term::Global("Dir".into()));
    env.insert_opaque(
        "dir_insert_blob",
        Term::arrow(
            Usage::Many,
            Term::Global("Dir".into()),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(Usage::Many, bytes_ty.clone(), Term::Global("Dir".into())),
            ),
        ),
    );
    env.insert_opaque(
        "dir_insert_dir",
        Term::arrow(
            Usage::Many,
            Term::Global("Dir".into()),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::Global("Dir".into()),
                    Term::Global("Dir".into()),
                ),
            ),
        ),
    );
    env.insert_opaque(
        "dir_insert_lazy_blob",
        Term::arrow(
            Usage::Many,
            Term::Global("Dir".into()),
            Term::arrow(
                Usage::Many,
                str_ty.clone(),
                Term::arrow(
                    Usage::Many,
                    Term::lazy_ty(bytes_ty.clone()),
                    Term::Global("Dir".into()),
                ),
            ),
        ),
    );
    // `dir_tabulate_lazy : U64 -> (U64 -> (Str ⊗ Lazy Bytes)) -> Dir`
    env.insert_opaque(
        "dir_tabulate_lazy",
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
                Term::Global("Dir".into()),
            ),
        ),
    );

    env
}

/// Internal evaluator stack slot: first-order `Value` OR non-escaping second-class callable
/// (trait methods, callbacks passed to second-class functions). NEVER stored in `Value`.
#[derive(Clone, Debug)]
enum EnvSlot {
    Val(Value),
    SecondClass { term: Term, env: Vec<EnvSlot> },
}

/// Active structural recursion frame (`Rec` self-reference stays second-class, never escapes!).
#[derive(Clone, Copy)]
struct RecCtx<'a> {
    rec_slot: usize,
    rec_term: &'a Term,
    rec_body: &'a Term,
    rec_outer_env: &'a [EnvSlot],
}

/// Non-escaping second-class callable passed transiently into higher-order builtins (`map`, `scan`, etc.).
#[derive(Clone, Debug)]
struct SecondClassFn<'a> {
    term: &'a Term,
    env: Vec<EnvSlot>,
}

/// Memoized, thread-safe staged evaluator over a resolved open object (`ResolvedObject`).
pub struct ObjectEvaluator {
    object: Arc<ResolvedObject>,
    config: EvalConfig,
    memo: RwLock<HashMap<SlotPath, Value>>,
    steps: AtomicUsize,
    arena: ArenaTracker,
}

impl ObjectEvaluator {
    pub fn new(object: ResolvedObject, config: EvalConfig) -> Arc<Self> {
        Arc::new(Self {
            object: Arc::new(object),
            config,
            memo: RwLock::new(HashMap::new()),
            steps: AtomicUsize::new(0),
            arena: ArenaTracker::new(),
        })
    }

    pub fn from_arc(object: Arc<ResolvedObject>, config: EvalConfig) -> Arc<Self> {
        Arc::new(Self {
            object,
            config,
            memo: RwLock::new(HashMap::new()),
            steps: AtomicUsize::new(0),
            arena: ArenaTracker::new(),
        })
    }

    pub fn steps_executed(&self) -> usize {
        self.steps.load(Ordering::Relaxed)
    }

    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.snapshot()
    }

    /// Resolve a global slot name (or synthetic `@layer.<k>.<slot>` prior layer ref)
    /// into its executable `Term` without wrapping cooperative `prior` function layers
    /// in first-class `Let`-bound lambdas.
    fn resolve_global_eval_term(&self, name: &str) -> Result<Term, EvalError> {
        let (sp, explicit_layer) = if let Some(rest) = name.strip_prefix("@layer.") {
            let Some((idx_s, dotted)) = rest.split_once('.') else {
                return Err(EvalError::UnknownSlot(name.to_string()));
            };
            let idx = idx_s
                .parse::<usize>()
                .map_err(|_| EvalError::UnknownSlot(name.to_string()))?;
            (SlotPath::from_dotted(dotted), Some(idx))
        } else {
            (SlotPath::from_dotted(name), None)
        };
        let Some(slot) = self.object.slots.get(&sp) else {
            return Err(EvalError::UnknownSlot(name.to_string()));
        };
        let ResolvedSlot::Term { layers, .. } = slot else {
            return Err(EvalError::AbstractSlot(name.to_string()));
        };
        if layers.is_empty() {
            return Err(EvalError::AbstractSlot(name.to_string()));
        }
        let layer_idx = match explicit_layer {
            Some(i) if i < layers.len() => i,
            Some(_) => return Err(EvalError::UnknownSlot(name.to_string())),
            None => layers.len() - 1,
        };
        let raw = &layers[layer_idx].term;
        if layer_idx == 0 {
            Ok(raw.clone())
        } else {
            let prior_sym = sp.prior_symbol(0);
            let prev_layer_sym = format!("@layer.{}.{}", layer_idx - 1, sp.to_dotted());
            Ok(rewrite_global_name(raw, &prior_sym, &prev_layer_sym))
        }
    }

    /// Evaluate a concrete slot by `SlotPath`, memoizing its first-order `Value`.
    ///
    /// Skips memoizing values that contain a `Dir` (whose lazy thunks capture `Arc<Self>`)
    /// to prevent strong reference cycles leaking `ObjectEvaluator` (AUD-058).
    pub fn eval_slot(self: &Arc<Self>, path: &SlotPath) -> Result<Value, EvalError> {
        if let Some(cached) = self.memo.read().unwrap().get(path) {
            return Ok(cached.clone());
        }
        let elab = self.resolve_global_eval_term(&path.to_dotted())?;
        let val = self.eval_term(&elab, &[])?;
        if !value_contains_dir(&val) {
            self.memo.write().unwrap().insert(path.clone(), val.clone());
        }
        Ok(val)
    }

    /// Evaluate any closed or locally-scoped `Term` against this object's slots.
    pub fn eval_term(self: &Arc<Self>, term: &Term, env: &[Value]) -> Result<Value, EvalError> {
        let slots: Vec<EnvSlot> = env.iter().cloned().map(EnvSlot::Val).collect();
        self.eval_inner(term, &slots, None)
    }

    fn eval_inner(
        self: &Arc<Self>,
        term: &Term,
        env: &[EnvSlot],
        rec: Option<RecCtx<'_>>,
    ) -> Result<Value, EvalError> {
        let s = self.steps.fetch_add(1, Ordering::Relaxed) + 1;
        if s > self.config.max_steps {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }

        match term {
            Term::Type(_)
            | Term::Prop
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
            | Term::Refl { .. } => {
                // Types and proofs are strictly `0`-erased at runtime!
                Ok(Value::Erased)
            }
            Term::UnitVal => Ok(Value::Unit),
            Term::BoolVal(b) => Ok(Value::Bool(*b)),
            Term::IntVal(k, v) => Ok(Value::Int(*k, k.normalize(*v))),
            Term::StrVal(s) => Ok(Value::Str(s.clone())),
            Term::BytesVal(b) => Ok(Value::Bytes(b.clone())),
            Term::Var(idx) => {
                let pos = env
                    .len()
                    .checked_sub(1 + *idx)
                    .ok_or(EvalError::UnboundVar(*idx))?;
                if let Some(r) = rec
                    && pos == r.rec_slot
                {
                    return Err(EvalError::FirstClassFunctionEscaped);
                }
                match &env[pos] {
                    EnvSlot::Val(v) => Ok(v.clone()),
                    EnvSlot::SecondClass { .. } => Err(EvalError::FirstClassFunctionEscaped),
                }
            }
            Term::Global(name) => {
                if name == "dir_empty" {
                    return Ok(Value::Dir(Dir::new()));
                }
                if name.starts_with("@layer.") {
                    let term = self.resolve_global_eval_term(name)?;
                    return self.eval_term(&term, &[]);
                }
                let sp = SlotPath::from_dotted(name);
                self.eval_slot(&sp)
            }
            Term::Lam { .. } | Term::Rec { .. } => Err(EvalError::FirstClassFunctionEscaped),
            Term::Let {
                mult, val, body, ..
            } => {
                // `0`-erased bindings are NEVER evaluated!
                let slot = if *mult == Usage::Zero {
                    EnvSlot::Val(Value::Erased)
                } else {
                    EnvSlot::Val(self.eval_inner(val, env, rec)?)
                };
                let mut next_env = Vec::with_capacity(env.len() + 1);
                next_env.extend_from_slice(env);
                next_env.push(slot);
                self.eval_inner(body, &next_env, rec)
            }
            Term::Pair {
                fst_mult, fst, snd, ..
            } => {
                let v1 = if *fst_mult == Usage::Zero {
                    Value::Erased
                } else {
                    self.eval_inner(fst, env, rec)?
                };
                let v2 = self.eval_inner(snd, env, rec)?;
                self.arena.alloc_symbolic(1);
                Ok(Value::Pair(Box::new(v1), Box::new(v2)))
            }
            Term::LetPair { pair, body } => {
                let Value::Pair(v1, v2) = self.eval_inner(pair, env, rec)? else {
                    return Err(EvalError::TypeError("LetPair expected Pair".into()));
                };
                let mut next_env = Vec::with_capacity(env.len() + 2);
                next_env.extend_from_slice(env);
                next_env.push(EnvSlot::Val(*v1));
                next_env.push(EnvSlot::Val(*v2));
                self.eval_inner(body, &next_env, rec)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let Value::Bool(b) = self.eval_inner(cond, env, rec)? else {
                    return Err(EvalError::TypeError("If expected Bool".into()));
                };
                if b {
                    self.eval_inner(then_br, env, rec)
                } else {
                    self.eval_inner(else_br, env, rec)
                }
            }
            Term::PrimOp {
                op: PrimOp::IntExact(k, aop),
                args,
            } => {
                if args.len() != 3 {
                    return Err(EvalError::TypeError("IntExact expected 3 args".into()));
                }
                // True runtime `0`-erasure: NEVER evaluate `args[2]` (`~pf` witness)!
                let v0 = self.eval_inner(&args[0], env, rec)?;
                let v1 = self.eval_inner(&args[1], env, rec)?;
                eval_prim_value(PrimOp::IntExact(*k, *aop), &[v0, v1])
            }
            Term::PrimOp { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_inner(a, env, rec)?);
                }
                eval_prim_value(*op, &vals)
            }
            Term::RecordVal(fields) => {
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    out.push((k.clone(), self.eval_inner(v, env, rec)?));
                }
                self.arena.alloc_symbolic(1);
                Ok(Value::Record(out))
            }
            Term::Proj { expr, field } => {
                let Value::Record(fields) = self.eval_inner(expr, env, rec)? else {
                    return Err(EvalError::TypeError("Proj expected Record".into()));
                };
                fields
                    .into_iter()
                    .find(|(k, _)| k == field)
                    .map(|(_, v)| v)
                    .ok_or_else(|| EvalError::TypeError(format!("unknown record field '{field}'")))
            }
            Term::LazyVal(inner) => {
                self.arena.alloc_symbolic(1);
                Ok(Value::Lazy(Box::new(LazyHandle {
                    root_spec: Some(self.object.root_spec.clone()),
                    slot: None,
                    expr: (**inner).clone(),
                    env_data: env
                        .iter()
                        .map(|s| match s {
                            EnvSlot::Val(v) => v.clone(),
                            EnvSlot::SecondClass { .. } => Value::Erased,
                        })
                        .collect(),
                })))
            }
            Term::Force(expr) => {
                let Value::Lazy(handle) = self.eval_inner(expr, env, rec)? else {
                    return Err(EvalError::TypeError("Force expected Lazy".into()));
                };
                self.eval_term(&handle.expr, &handle.env_data)
            }
            Term::Ctor {
                data_name,
                ctor_idx,
                fields,
                ..
            } => {
                let mut vals = Vec::with_capacity(fields.len());
                for f in fields {
                    vals.push(self.eval_inner(f, env, rec)?);
                }
                self.arena.alloc_symbolic(1);
                Ok(Value::Data {
                    data_name: data_name.clone(),
                    ctor_idx: *ctor_idx,
                    fields: vals,
                })
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                let Value::Data {
                    ctor_idx, fields, ..
                } = self.eval_inner(scrutinee, env, rec)?
                else {
                    return Err(EvalError::TypeError("Match expected inductive Data".into()));
                };
                let arm = arms
                    .iter()
                    .find(|a| a.ctor_idx == ctor_idx)
                    .ok_or_else(|| {
                        EvalError::TypeError(format!("missing arm for ctor {ctor_idx}"))
                    })?;
                let mut next_env = Vec::with_capacity(env.len() + fields.len());
                next_env.extend_from_slice(env);
                next_env.extend(fields.into_iter().map(EnvSlot::Val));
                self.eval_inner(&arm.body, &next_env, rec)
            }
            Term::Borrow { target, obs, cont } => {
                let target_val = self.eval_inner(target, env, rec)?;
                let mut obs_env = Vec::with_capacity(env.len() + 1);
                obs_env.extend_from_slice(env);
                obs_env.push(EnvSlot::Val(target_val.clone()));
                let obs_val = self.eval_inner(obs, &obs_env, rec)?;
                let mut cont_env = Vec::with_capacity(env.len() + 2);
                cont_env.extend_from_slice(env);
                cont_env.push(EnvSlot::Val(target_val));
                cont_env.push(EnvSlot::Val(obs_val));
                self.eval_inner(cont, &cont_env, rec)
            }
            Term::TryAlt { primary, fallback } => {
                let mark = self.arena.mark();
                let p = self.eval_inner(primary, env, rec)?;
                if let Value::Pair(ref ok, _) = p
                    && matches!(**ok, Value::Bool(true))
                {
                    return Ok(p);
                }
                // `O(1)` bump-arena rewind reclaiming every failed-branch symbolic allocation!
                self.arena.rewind(mark);
                self.eval_inner(fallback, env, rec)
            }
            Term::App { .. } => self.eval_app_spine(term, env, rec),
        }
    }

    /// Evaluate an argument passed to a `Term::Lam` into either a first-order `EnvSlot::Val`
    /// or a non-escaping `EnvSlot::SecondClass` callable (for trait methods & callbacks!).
    fn eval_arg_slot(
        self: &Arc<Self>,
        arg: &Term,
        env: &[EnvSlot],
        rec: Option<RecCtx<'_>>,
    ) -> Result<EnvSlot, EvalError> {
        match arg {
            Term::Lam { .. } | Term::Rec { .. } => Ok(EnvSlot::SecondClass {
                term: arg.clone(),
                env: env.to_vec(),
            }),
            Term::Var(idx) => {
                let pos = env
                    .len()
                    .checked_sub(1 + *idx)
                    .ok_or(EvalError::UnboundVar(*idx))?;
                if let Some(r) = rec
                    && pos == r.rec_slot
                {
                    return Ok(EnvSlot::SecondClass {
                        term: r.rec_term.clone(),
                        env: r.rec_outer_env.to_vec(),
                    });
                }
                Ok(env[pos].clone())
            }
            Term::Global(name) if name != "dir_empty" => {
                if let Ok(elab) = self.resolve_global_eval_term(name)
                    && matches!(elab, Term::Lam { .. } | Term::Rec { .. })
                {
                    return Ok(EnvSlot::SecondClass {
                        term: elab,
                        env: Vec::new(),
                    });
                }
                Ok(EnvSlot::Val(self.eval_inner(arg, env, rec)?))
            }
            _ => Ok(EnvSlot::Val(self.eval_inner(arg, env, rec)?)),
        }
    }

    /// Collect a curried application spine `head arg_0 arg_1 ... arg_k` and dispatch
    /// directly to second-class builtins, lambdas, structural `Rec`, local second-class params,
    /// or object methods with ZERO escaping heap closures and TRUE `0`-multiplicity skipping!
    fn eval_app_spine(
        self: &Arc<Self>,
        term: &Term,
        env: &[EnvSlot],
        rec: Option<RecCtx<'_>>,
    ) -> Result<Value, EvalError> {
        let mut spine: Vec<&Term> = Vec::new();
        let mut head = term;
        while let Term::App { fun, arg } = head {
            spine.push(arg);
            head = fun;
        }
        spine.reverse();

        // Direct self-recursive call inside `Rec` OR local second-class function call (`$m.op`)!
        if let Term::Var(idx) = head {
            let pos = env
                .len()
                .checked_sub(1 + *idx)
                .ok_or(EvalError::UnboundVar(*idx))?;
            if let Some(r) = rec
                && pos == r.rec_slot
            {
                if spine.len() != 1 {
                    return Err(EvalError::FirstClassFunctionEscaped);
                }
                let a = self.eval_inner(spine[0], env, rec)?;
                return self.eval_rec_call(r.rec_term, r.rec_body, r.rec_outer_env, a);
            }
            if let EnvSlot::SecondClass {
                term: sc_term,
                env: sc_env,
            } = &env[pos]
            {
                return self.apply_callable_spine(sc_term, sc_env, &spine, env, rec);
            }
        }

        if let Term::Global(name) = head {
            if let Some(res) = self.try_eval_builtin(name, &spine, env, rec)? {
                return Ok(res);
            }
            let elab = self.resolve_global_eval_term(name)?;
            return self.apply_callable_spine(&elab, &[], &spine, env, rec);
        }

        self.apply_callable_spine(head, env, &spine, env, rec)
    }

    /// Apply a second-class callable term to an unevaluated `spine`, skipping evaluation of
    /// `Usage::Zero` arguments completely!
    fn apply_callable_spine(
        self: &Arc<Self>,
        callee: &Term,
        callee_env: &[EnvSlot],
        spine: &[&Term],
        arg_env: &[EnvSlot],
        arg_rec: Option<RecCtx<'_>>,
    ) -> Result<Value, EvalError> {
        let mut cur_term = callee;
        let mut cur_env = callee_env.to_vec();
        let mut idx = 0;

        while idx < spine.len() {
            match cur_term {
                Term::Lam { mult, body, .. } => {
                    let slot = if *mult == Usage::Zero {
                        EnvSlot::Val(Value::Erased)
                    } else {
                        self.eval_arg_slot(spine[idx], arg_env, arg_rec)?
                    };
                    cur_env.push(slot);
                    cur_term = body;
                    idx += 1;
                }
                Term::Let {
                    mult, val, body, ..
                } => {
                    let v = if *mult == Usage::Zero {
                        EnvSlot::Val(Value::Erased)
                    } else {
                        EnvSlot::Val(self.eval_inner(val, &cur_env, None)?)
                    };
                    cur_env.push(v);
                    cur_term = body;
                }
                Term::Rec { mult, body, .. } => {
                    let arg_val = if *mult == Usage::Zero {
                        Value::Erased
                    } else {
                        self.eval_inner(spine[idx], arg_env, arg_rec)?
                    };
                    let rec_res = self.eval_rec_call(cur_term, body, &cur_env, arg_val)?;
                    if idx + 1 == spine.len() {
                        return Ok(rec_res);
                    }
                    return Err(EvalError::FirstClassFunctionEscaped);
                }
                _ => {
                    return Err(EvalError::TypeError(format!(
                        "cannot apply non-callable term {:?}",
                        cur_term
                    )));
                }
            }
        }
        self.eval_inner(cur_term, &cur_env, None)
    }

    fn apply_callable_values(
        self: &Arc<Self>,
        callee: &Term,
        callee_env: &[EnvSlot],
        args: &[Value],
    ) -> Result<Value, EvalError> {
        let mut cur_term = callee;
        let mut cur_env = callee_env.to_vec();
        let mut idx = 0;

        while idx < args.len() {
            match cur_term {
                Term::Lam { mult, body, .. } => {
                    let v = if *mult == Usage::Zero {
                        Value::Erased
                    } else {
                        args[idx].clone()
                    };
                    cur_env.push(EnvSlot::Val(v));
                    cur_term = body;
                    idx += 1;
                }
                Term::Let {
                    mult, val, body, ..
                } => {
                    let v = if *mult == Usage::Zero {
                        Value::Erased
                    } else {
                        self.eval_inner(val, &cur_env, None)?
                    };
                    cur_env.push(EnvSlot::Val(v));
                    cur_term = body;
                }
                Term::Rec { mult, body, .. } => {
                    let arg_val = if *mult == Usage::Zero {
                        Value::Erased
                    } else {
                        args[idx].clone()
                    };
                    let rec_res = self.eval_rec_call(cur_term, body, &cur_env, arg_val)?;
                    if idx + 1 == args.len() {
                        return Ok(rec_res);
                    }
                    return Err(EvalError::FirstClassFunctionEscaped);
                }
                _ => {
                    return Err(EvalError::TypeError(format!(
                        "cannot apply non-callable term {:?}",
                        cur_term
                    )));
                }
            }
        }
        self.eval_inner(cur_term, &cur_env, None)
    }

    /// Execute a structurally terminating `Rec` call (`Var(0) = x`, `Var(1) = self_rec`).
    fn eval_rec_call(
        self: &Arc<Self>,
        rec_term: &Term,
        body: &Term,
        outer_env: &[EnvSlot],
        arg_val: Value,
    ) -> Result<Value, EvalError> {
        let mut env = outer_env.to_vec();
        let rec_slot = env.len();
        env.push(EnvSlot::Val(Value::Erased)); // placeholder for second-class `self_rec`
        env.push(EnvSlot::Val(arg_val));
        self.eval_inner(
            body,
            &env,
            Some(RecCtx {
                rec_slot,
                rec_term,
                rec_body: body,
                rec_outer_env: outer_env,
            }),
        )
    }

    fn invoke_sc(
        self: &Arc<Self>,
        sc: &SecondClassFn<'_>,
        args: &[Value],
    ) -> Result<Value, EvalError> {
        if let Term::Var(idx) = sc.term {
            let pos = sc
                .env
                .len()
                .checked_sub(1 + *idx)
                .ok_or(EvalError::UnboundVar(*idx))?;
            if let EnvSlot::SecondClass { term, env } = &sc.env[pos] {
                return self.apply_callable_values(term, env, args);
            }
        }
        if let Term::Global(name) = sc.term {
            let elab = self.resolve_global_eval_term(name)?;
            return self.apply_callable_values(&elab, &[], args);
        }
        self.apply_callable_values(sc.term, &sc.env, args)
    }

    fn try_eval_builtin(
        self: &Arc<Self>,
        name: &str,
        spine: &[&Term],
        env: &[EnvSlot],
        rec: Option<RecCtx<'_>>,
    ) -> Result<Option<Value>, EvalError> {
        match name {
            // `array_tabulate T n f`
            "array_tabulate" if spine.len() == 3 => {
                let n = self
                    .eval_inner(spine[1], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_tabulate n must be U64".into()))?
                    as usize;
                let sc = SecondClassFn {
                    term: spine[2],
                    env: env.to_vec(),
                };
                let vals = self.parallel_tabulate(n, &sc)?;
                Ok(Some(Value::Array(ArrayBuf::from_values(vals))))
            }
            // `array_map A B n f arr`
            "array_map" if spine.len() == 5 => {
                let sc = SecondClassFn {
                    term: spine[3],
                    env: env.to_vec(),
                };
                let Value::Array(buf) = self.eval_inner(spine[4], env, rec)? else {
                    return Err(EvalError::TypeError("array_map expected Array".into()));
                };
                let vals = self.parallel_map(&buf, &sc)?;
                Ok(Some(Value::Array(ArrayBuf::from_values(vals))))
            }
            // `array_get T n arr idx`
            "array_get" if spine.len() == 4 => {
                let Value::Array(buf) = self.eval_inner(spine[2], env, rec)? else {
                    return Err(EvalError::TypeError("array_get expected Array".into()));
                };
                let idx = self
                    .eval_inner(spine[3], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_get idx must be U64".into()))?
                    as usize;
                let v = buf
                    .get(idx)
                    .ok_or_else(|| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                Ok(Some(v))
            }
            // `array_set T n arr idx val` (in-place O(1) mutation!)
            "array_set" if spine.len() == 5 => {
                let Value::Array(mut buf) = self.eval_inner(spine[2], env, rec)? else {
                    return Err(EvalError::TypeError("array_set expected Array".into()));
                };
                let idx = self
                    .eval_inner(spine[3], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_set idx must be U64".into()))?
                    as usize;
                let val = self.eval_inner(spine[4], env, rec)?;
                buf.set_in_place(idx, val).map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Array(buf)))
            }
            // `array_reduce T n empty combine arr` (balanced parallel tree reduction!)
            "array_reduce" if spine.len() == 5 => {
                let empty = self.eval_inner(spine[2], env, rec)?;
                let sc = SecondClassFn {
                    term: spine[3],
                    env: env.to_vec(),
                };
                let Value::Array(buf) = self.eval_inner(spine[4], env, rec)? else {
                    return Err(EvalError::TypeError("array_reduce expected Array".into()));
                };
                let out = self.parallel_reduce(&buf, empty, &sc)?;
                Ok(Some(out))
            }
            // `array_scan T n empty combine arr` (Blelloch-style parallel exclusive prefix sum!)
            "array_scan" if spine.len() == 5 => {
                let empty = self.eval_inner(spine[2], env, rec)?;
                let sc = SecondClassFn {
                    term: spine[3],
                    env: env.to_vec(),
                };
                let Value::Array(buf) = self.eval_inner(spine[4], env, rec)? else {
                    return Err(EvalError::TypeError("array_scan expected Array".into()));
                };
                let (prefixes, total) = self.parallel_scan(&buf, empty, &sc)?;
                Ok(Some(Value::Pair(
                    Box::new(Value::Array(ArrayBuf::from_values(prefixes))),
                    Box::new(total),
                )))
            }
            // `array_u32_to_bytes_le n arr`
            "array_u32_to_bytes_le" if spine.len() == 2 => {
                let Value::Array(buf) = self.eval_inner(spine[1], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "array_u32_to_bytes_le expected Array".into(),
                    ));
                };
                let mut bytes = Vec::with_capacity(buf.len() * 4);
                match buf {
                    ArrayBuf::U32(v) => {
                        for x in v {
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
                Ok(Some(Value::Bytes(bytes)))
            }
            // `for_range` / `for_range_lin` S n init step (with ping-pong loop arena reclamation!)
            "for_range" | "for_range_lin" if spine.len() == 4 => {
                let n = self
                    .eval_inner(spine[1], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("for_range n must be U64".into()))?;
                let base_mark = self.arena.mark();
                let mut state = self.eval_inner(spine[2], env, rec)?;
                let sc = SecondClassFn {
                    term: spine[3],
                    env: env.to_vec(),
                };
                for i in 0..n {
                    state = self.invoke_sc(&sc, &[Value::Int(IntKind::U64, i), state])?;
                    self.arena
                        .ping_pong_swap(base_mark, symbolic_node_count(&state));
                }
                Ok(Some(state))
            }
            // `iterate_until S max_steps init step` (step returns `(done, next_state)` with ping-pong arena!)
            "iterate_until" if spine.len() == 4 => {
                let max_iters = self
                    .eval_inner(spine[1], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("iterate_until max must be U64".into()))?;
                let base_mark = self.arena.mark();
                let mut state = self.eval_inner(spine[2], env, rec)?;
                let sc = SecondClassFn {
                    term: spine[3],
                    env: env.to_vec(),
                };
                for _ in 0..max_iters {
                    let Value::Pair(done, next) = self.invoke_sc(&sc, &[state])? else {
                        return Err(EvalError::TypeError(
                            "iterate_until step must return (Bool, S)".into(),
                        ));
                    };
                    state = *next;
                    self.arena
                        .ping_pong_swap(base_mark, symbolic_node_count(&state));
                    if matches!(*done, Value::Bool(true)) {
                        break;
                    }
                }
                Ok(Some(state))
            }
            // `par_pair A B a b`
            "par_pair" if spine.len() == 4 => {
                let (va, vb) = if self.config.threads > 1 {
                    let me_a = Arc::clone(self);
                    let me_b = Arc::clone(self);
                    let ta = spine[2];
                    let tb = spine[3];
                    thread::scope(|s| {
                        let ha = s.spawn(move || me_a.eval_inner(ta, env, rec));
                        let rb = me_b.eval_inner(tb, env, rec);
                        let ra = ha.join().map_err(|_| {
                            EvalError::PrimOpError("par_pair worker panicked".into())
                        })?;
                        Ok::<(Value, Value), EvalError>((ra?, rb?))
                    })?
                } else {
                    (
                        self.eval_inner(spine[2], env, rec)?,
                        self.eval_inner(spine[3], env, rec)?,
                    )
                };
                Ok(Some(Value::Pair(Box::new(va), Box::new(vb))))
            }
            // `dir_insert_blob dir name bytes`
            "dir_insert_blob" if spine.len() == 3 => {
                let Value::Dir(mut dir) = self.eval_inner(spine[0], env, rec)? else {
                    return Err(EvalError::TypeError("dir_insert_blob expected Dir".into()));
                };
                let Value::Str(entry_name) = self.eval_inner(spine[1], env, rec)? else {
                    return Err(EvalError::TypeError("dir_insert_blob expected Str".into()));
                };
                let Value::Bytes(bytes) = self.eval_inner(spine[2], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "dir_insert_blob expected Bytes".into(),
                    ));
                };
                dir.try_insert(
                    entry_name,
                    LazyArtifact::eager(Artifact::Blob(BlobRope::from_bytes(bytes))),
                )
                .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir)))
            }
            // `dir_insert_dir dir name subdir`
            "dir_insert_dir" if spine.len() == 3 => {
                let Value::Dir(mut dir) = self.eval_inner(spine[0], env, rec)? else {
                    return Err(EvalError::TypeError("dir_insert_dir expected Dir".into()));
                };
                let Value::Str(entry_name) = self.eval_inner(spine[1], env, rec)? else {
                    return Err(EvalError::TypeError("dir_insert_dir expected Str".into()));
                };
                let Value::Dir(sub) = self.eval_inner(spine[2], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "dir_insert_dir expected sub Dir".into(),
                    ));
                };
                dir.try_insert(entry_name, LazyArtifact::eager(Artifact::Dir(sub)))
                    .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir)))
            }
            // `dir_insert_lazy_blob dir name lazy_bytes` — evaluates ONLY when opened!
            "dir_insert_lazy_blob" if spine.len() == 3 => {
                let Value::Dir(mut dir) = self.eval_inner(spine[0], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Dir".into(),
                    ));
                };
                let Value::Str(entry_name) = self.eval_inner(spine[1], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Str".into(),
                    ));
                };
                let Value::Lazy(handle) = self.eval_inner(spine[2], env, rec)? else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Lazy Bytes".into(),
                    ));
                };
                let me = Arc::clone(self);
                dir.try_insert(
                    entry_name,
                    LazyArtifact::lazy_fallible(move || {
                        match me.eval_term(&handle.expr, &handle.env_data) {
                            Ok(Value::Bytes(bytes)) => {
                                Ok(Artifact::Blob(BlobRope::from_bytes(bytes)))
                            }
                            Ok(other) => Err(format!(
                                "lazy Dir entry expected Bytes, evaluated to {other}"
                            )),
                            Err(e) => Err(e.to_string()),
                        }
                    }),
                )
                .map_err(EvalError::PrimOpError)?;
                Ok(Some(Value::Dir(dir)))
            }
            // `dir_tabulate_lazy n f` — builds an `O(N)` lazy Merkle `Dir` with ZERO forced thunks!
            "dir_tabulate_lazy" if spine.len() == 2 => {
                let n = self
                    .eval_inner(spine[0], env, rec)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("dir_tabulate_lazy n must be U64".into()))?
                    as usize;
                let sc = SecondClassFn {
                    term: spine[1],
                    env: env.to_vec(),
                };
                let pairs = self.parallel_tabulate(n, &sc)?;
                let mut dir = Dir::new();
                for p in pairs {
                    let Value::Pair(name_v, lazy_v) = p else {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy f must return (Str, Lazy Bytes)".into(),
                        ));
                    };
                    let Value::Str(entry_name) = *name_v else {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy entry name must be Str".into(),
                        ));
                    };
                    let Value::Lazy(handle) = *lazy_v else {
                        return Err(EvalError::TypeError(
                            "dir_tabulate_lazy entry value must be Lazy Bytes".into(),
                        ));
                    };
                    let me = Arc::clone(self);
                    dir.try_insert(
                        entry_name,
                        LazyArtifact::lazy_fallible(move || {
                            match me.eval_term(&handle.expr, &handle.env_data) {
                                Ok(Value::Bytes(bytes)) => {
                                    Ok(Artifact::Blob(BlobRope::from_bytes(bytes)))
                                }
                                Ok(other) => Err(format!(
                                    "lazy Dir entry expected Bytes, evaluated to {other}"
                                )),
                                Err(e) => Err(e.to_string()),
                            }
                        }),
                    )
                    .map_err(EvalError::PrimOpError)?;
                }
                Ok(Some(Value::Dir(dir)))
            }
            _ => Ok(None),
        }
    }

    fn parallel_tabulate(
        self: &Arc<Self>,
        n: usize,
        sc: &SecondClassFn<'_>,
    ) -> Result<Vec<Value>, EvalError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let workers = self.config.threads.max(1);
        if workers <= 1 || n < self.config.par_threshold {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(self.invoke_sc(sc, &[Value::Int(IntKind::U64, i as u64)])?);
            }
            return Ok(out);
        }
        let chunk_sz = n.div_ceil(workers);
        let parts: Vec<Result<Vec<Value>, EvalError>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for start in (0..n).step_by(chunk_sz) {
                let end = (start + chunk_sz).min(n);
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(end - start);
                    for i in start..end {
                        local.push(me.invoke_sc(sc, &[Value::Int(IntKind::U64, i as u64)])?);
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| EvalError::PrimOpError("tabulate worker panicked".into()))?
                })
                .collect()
        });
        let mut out = Vec::with_capacity(n);
        for p in parts {
            out.extend(p?);
        }
        Ok(out)
    }

    fn parallel_map(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        sc: &SecondClassFn<'_>,
    ) -> Result<Vec<Value>, EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let workers = self.config.threads.max(1);
        if workers <= 1 || n < self.config.par_threshold {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(self.invoke_sc(sc, &[buf.get(i).unwrap()])?);
            }
            return Ok(out);
        }
        let chunk_sz = n.div_ceil(workers);
        let parts: Vec<Result<Vec<Value>, EvalError>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for start in (0..n).step_by(chunk_sz) {
                let end = (start + chunk_sz).min(n);
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(end - start);
                    for i in start..end {
                        local.push(me.invoke_sc(sc, &[buf.get(i).unwrap()])?);
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| EvalError::PrimOpError("map worker panicked".into()))?
                })
                .collect()
        });
        let mut out = Vec::with_capacity(n);
        for p in parts {
            out.extend(p?);
        }
        Ok(out)
    }

    fn parallel_reduce(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        empty: Value,
        sc: &SecondClassFn<'_>,
    ) -> Result<Value, EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok(empty);
        }
        let workers = self.config.threads.max(1);
        if workers <= 1 || n < self.config.par_threshold {
            let mut acc = empty;
            for i in 0..n {
                acc = self.invoke_sc(sc, &[acc, buf.get(i).unwrap()])?;
            }
            return Ok(acc);
        }
        let chunk_sz = n.div_ceil(workers);
        let partials: Vec<Result<Value, EvalError>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for start in (0..n).step_by(chunk_sz) {
                let end = (start + chunk_sz).min(n);
                let me = Arc::clone(self);
                let e = empty.clone();
                handles.push(s.spawn(move || {
                    let mut acc = e;
                    for i in start..end {
                        acc = me.invoke_sc(sc, &[acc, buf.get(i).unwrap()])?;
                    }
                    Ok(acc)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| EvalError::PrimOpError("reduce worker panicked".into()))?
                })
                .collect()
        });
        let mut total = empty;
        for p in partials {
            total = self.invoke_sc(sc, &[total, p?])?;
        }
        Ok(total)
    }

    /// Two-pass Blelloch-style parallel exclusive prefix sum (`scan`) over any `Monoid`:
    /// Pass 1 reduces each parallel chunk to its chunk sum; Pass 2 scans chunk sums and
    /// computes final exclusive prefixes per chunk in parallel -> bit-identical to serial!
    fn parallel_scan(
        self: &Arc<Self>,
        buf: &ArrayBuf,
        empty: Value,
        sc: &SecondClassFn<'_>,
    ) -> Result<(Vec<Value>, Value), EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok((Vec::new(), empty));
        }
        let workers = self.config.threads.max(1);
        if workers <= 1 || n < self.config.par_threshold {
            let mut prefixes = Vec::with_capacity(n);
            let mut acc = empty;
            for i in 0..n {
                prefixes.push(acc.clone());
                acc = self.invoke_sc(sc, &[acc, buf.get(i).unwrap()])?;
            }
            return Ok((prefixes, acc));
        }

        let chunk_sz = n.div_ceil(workers);
        let ranges: Vec<(usize, usize)> = (0..n)
            .step_by(chunk_sz)
            .map(|start| (start, (start + chunk_sz).min(n)))
            .collect();

        // Pass 1 (parallel): compute chunk totals
        let chunk_sums: Vec<Result<Value, EvalError>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for &(start, end) in &ranges {
                let me = Arc::clone(self);
                let e = empty.clone();
                handles.push(s.spawn(move || {
                    let mut acc = e;
                    for i in start..end {
                        acc = me.invoke_sc(sc, &[acc, buf.get(i).unwrap()])?;
                    }
                    Ok(acc)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| EvalError::PrimOpError("scan pass1 panicked".into()))?
                })
                .collect()
        });

        let mut chunk_offsets = Vec::with_capacity(ranges.len());
        let mut running = empty;
        for cs in chunk_sums {
            chunk_offsets.push(running.clone());
            running = self.invoke_sc(sc, &[running, cs?])?;
        }
        let total = running;

        // Pass 2 (parallel): fill exclusive prefixes for each chunk from its offset
        let parts: Vec<Result<Vec<Value>, EvalError>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for (&(start, end), offset) in ranges.iter().zip(chunk_offsets) {
                let me = Arc::clone(self);
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(end - start);
                    let mut acc = offset;
                    for i in start..end {
                        local.push(acc.clone());
                        acc = me.invoke_sc(sc, &[acc, buf.get(i).unwrap()])?;
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| EvalError::PrimOpError("scan pass2 panicked".into()))?
                })
                .collect()
        });

        let mut out = Vec::with_capacity(n);
        for p in parts {
            out.extend(p?);
        }
        Ok((out, total))
    }
}

/// True iff `val` transitively holds a `Value::Dir` (whose lazy thunks may capture `Arc<ObjectEvaluator>`).
fn value_contains_dir(val: &Value) -> bool {
    match val {
        Value::Dir(_) => true,
        Value::Pair(a, b) => value_contains_dir(a) || value_contains_dir(b),
        Value::Record(fs) => fs.iter().any(|(_, v)| value_contains_dir(v)),
        Value::Data { fields, .. } => fields.iter().any(value_contains_dir),
        Value::Array(ArrayBuf::Generic(xs)) => xs.iter().any(value_contains_dir),
        Value::Lazy(lh) => lh.env_data.iter().any(value_contains_dir),
        _ => false,
    }
}

/// Evaluate a pure `PrimOp` directly on runtime `Value`s (fast path matching `PrimOp::eval_const`).
pub fn eval_prim_value(op: PrimOp, args: &[Value]) -> Result<Value, EvalError> {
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
                Ok(Value::Pair(
                    Box::new(Value::Bool(flag)),
                    Box::new(Value::Int(k, val)),
                ))
            }
            PrimOp::IntAddCarry(ok) if ok == k => {
                let (c, r) = eval_add_carry(k, na, nb);
                Ok(Value::Pair(
                    Box::new(Value::Bool(c)),
                    Box::new(Value::Int(k, r)),
                ))
            }
            PrimOp::IntSubBorrow(ok) if ok == k => {
                let (b_flag, r) = eval_sub_borrow(k, na, nb);
                Ok(Value::Pair(
                    Box::new(Value::Bool(b_flag)),
                    Box::new(Value::Int(k, r)),
                ))
            }
            PrimOp::IntMulWide(ok) if ok == k => {
                let (hi, lo) = eval_mul_wide(k, na, nb);
                Ok(Value::Pair(
                    Box::new(Value::Int(k, hi)),
                    Box::new(Value::Int(k.unsigned_kind(), lo)),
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
        (PrimOp::StrConcat, [Value::Str(a), Value::Str(b)]) => Ok(Value::Str(format!("{a}{b}"))),
        (PrimOp::StrFromU64, [Value::Int(IntKind::U64, n)]) => Ok(Value::Str(n.to_string())),
        (PrimOp::BytesLen, [Value::Bytes(b)]) => Ok(Value::Int(IntKind::U64, b.len() as u64)),
        (PrimOp::BytesConcat, [Value::Bytes(a), Value::Bytes(b)]) => {
            let mut out = Vec::with_capacity(a.len() + b.len());
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            Ok(Value::Bytes(out))
        }
        (PrimOp::BytesPushLe(k), [Value::Bytes(b), Value::Int(k1, v)]) if *k1 == k => {
            let mut out = Vec::with_capacity(b.len() + k.byte_len());
            out.extend_from_slice(b);
            out.extend_from_slice(&k.normalize(*v).to_le_bytes()[..k.byte_len()]);
            Ok(Value::Bytes(out))
        }
        (
            PrimOp::BytesSlice,
            [
                Value::Bytes(b),
                Value::Int(IntKind::U64, off),
                Value::Int(IntKind::U64, len),
            ],
        ) => {
            let s = (*off as usize).min(b.len());
            let e = s.saturating_add(*len as usize).min(b.len());
            Ok(Value::Bytes(b[s..e].to_vec()))
        }
        (PrimOp::BytesGet, [Value::Bytes(b), Value::Int(IntKind::U64, i)]) => {
            let (ok, val) = b.get(*i as usize).map_or((false, 0), |&v| (true, v as u64));
            Ok(Value::Pair(
                Box::new(Value::Bool(ok)),
                Box::new(Value::Int(IntKind::U8, val)),
            ))
        }
        (PrimOp::BytesEq, [Value::Bytes(a), Value::Bytes(b)]) => Ok(Value::Bool(a == b)),
        _ => Err(EvalError::TypeError(format!(
            "PrimOp {op:?} unexpected args"
        ))),
    }
}

fn rewrite_global_name(term: &Term, old: &str, new: &str) -> Term {
    match term {
        Term::Global(name) if name == old => Term::Global(new.to_string()),
        _ => term.map_children(&mut |_, child| rewrite_global_name(child, old, new)),
    }
}
