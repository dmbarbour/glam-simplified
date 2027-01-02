//! Erased staged evaluator over flat Goose-style `ErasedIr` (`IrArena` / `IrId(u32)`).
//!
//! Powered by `docs/plans/ErasedIr-2027-01-01.md`:
//! - **Static QTT erasure:** all `Usage::Zero` subterms, `Sort::Prop` proofs, types, `EqSubst`,
//!   `QuotMk`, `QuotLift`, and `:prop` `Match` (`Acc`/`EqF`) are erased statically by `glam-obj::ir`
//!   using `glam-kernel`'s authoritative `KernelSortTable`. Zero runtime type evaluation!
//! - **`O(1)`-stack trampoline TCO:** `Let`, `If`, `Match`, `LetPair`, `Borrow` (cont), `TryAlt`
//!   (fallback), and tail-position `App` (`is_tail: true` across `Rec`, `Lam`, `Slot`, `Layer`)
//!   execute in `O(1)` Rust call stack and reuse the active frame buffer.
//! - **Read-only static constant pool:** `IrNode::StaticRef(u32)` materializes closed unrestricted
//!   constants once via `OnceLock<Value>` with zero bump-arena allocation inside loops.
//! - **Multicore deterministic parallelism:** `array_tabulate`, `array_map`, `array_reduce`,
//!   `array_scan` (Blelloch 2-pass), and `par_pair` run via `std::thread::scope` with bit-identical
//!   results across `1..N` threads.
//! - **Linear `1` in-place mutation:** `IrOwn::Move` moves owned `Array`/`Dir`/`Data`/`Pair`
//!   handles in `O(1)` so `array_set` mutates unboxed `ArrayBuf` in place.

use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::{Arc, OnceLock, RwLock, atomic_try_update, thread};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use glam_hash::{CanonicalHasher, Digest};
use glam_kernel::{
    BuiltinId, Env, GlobalKey, IntKind, PrimOp, Term, eval_add_carry, eval_arith_checked,
    eval_mul_wide, eval_sub_borrow,
};
use glam_obj::{
    ArrayPatchSpec, AutoParConfig, AutoParProgram, AutoParStats, IrArena, IrId, IrNode, IrOwn,
    IrStatic, JoinPlan, ProjPlan, ResolvedObject, ResolvedSlot, SlotPath, StateRetShape, SymBound,
    build_term_kernel_env, compile_and_autopar_slot, compile_layer_to_ir_with_ind_cache,
    compile_term_to_ir, is_statically_erased_contract, lower_untyped_layer_to_ir,
    lower_untyped_term_to_ir,
};

use crate::arena::{ArenaStats, ArenaTracker, symbolic_node_count_with_work};
use crate::artifact::{Artifact, BlobRope, Dir, LazyArtifact};
use crate::value::{ArrayBuf, LazyHandle, LazyIrPayload, Value};

/// Hard non-tail call-depth ceiling preventing uncatchable Rust stack overflow even on
/// 2 MiB debug test stacks (`R2-S3-10`). Tail calls (`is_tail: true`) NEVER increment `depth`!
const MAX_EVAL_DEPTH: usize = 64;

/// Deterministic adversarial chunk-partitioning mode for concurrency testing (`Phase C1`).
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ChunkSplitMode {
    #[default]
    Even,
    /// `[0..1)` then `[1..n)`
    SkewedHead1,
    /// `[0..n-1)` then `[n-1..n)`
    SkewedTail1,
    /// `[0..1), [1..2), ..., [k..n)`
    SkewedSingles,
    /// Deterministic pseudo-random non-empty chunk boundaries derived from `seed`.
    RandomSplits(u64),
}

/// Deterministic adversarial branch/chunk scheduling order for concurrency testing (`Phase C1`).
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BranchOrderMode {
    #[default]
    Forward,
    /// Execute/spawn branches in strict reverse index order `(k-1)..=0`.
    Reverse,
    /// Explicit permutation of `0..k` (falls back to `Forward` when `len != k`).
    ExplicitPerm(Vec<usize>),
    /// Deterministic Fisher-Yates shuffle of `0..k` derived from `seed`.
    SeededShuffle(u64),
}

/// Test-only adversarial scheduling policy injected via `with_schedule_policy` (0 release cost!).
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SchedulePolicy {
    pub chunk_split: ChunkSplitMode,
    pub branch_order: BranchOrderMode,
    /// Optional forced `thread::yield_now()` stagger per branch to invert OS completion timing.
    pub yield_skew: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_SCHEDULE_POLICY: std::cell::RefCell<SchedulePolicy> =
        std::cell::RefCell::new(SchedulePolicy::default());
}

/// Run `f` under a scoped deterministic adversarial `SchedulePolicy` (restored on unwind!).
#[cfg(test)]
pub fn with_schedule_policy<R>(policy: SchedulePolicy, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<SchedulePolicy>);
    impl Drop for Reset {
        fn drop(&mut self) {
            if let Some(prev) = self.0.take() {
                TEST_SCHEDULE_POLICY.with(|cell| *cell.borrow_mut() = prev);
            }
        }
    }
    let prev = TEST_SCHEDULE_POLICY.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), policy));
    let _guard = Reset(Some(prev));
    f()
}

#[cfg(test)]
fn active_schedule_policy() -> SchedulePolicy {
    TEST_SCHEDULE_POLICY.with(|cell| cell.borrow().clone())
}

#[cfg(test)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(not(test))]
fn plan_chunk_ranges(n: usize, workers: usize) -> Vec<(usize, usize)> {
    let chunk_sz = n.div_ceil(workers.max(1));
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < n {
        let end = start.saturating_add(chunk_sz).min(n);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

#[cfg(test)]
fn plan_chunk_ranges(n: usize, workers: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let w = workers.max(1).min(n);
    match active_schedule_policy().chunk_split {
        ChunkSplitMode::Even => {
            let chunk_sz = n.div_ceil(w);
            let mut ranges = Vec::new();
            let mut start = 0usize;
            while start < n {
                let end = start.saturating_add(chunk_sz).min(n);
                ranges.push((start, end));
                start = end;
            }
            ranges
        }
        ChunkSplitMode::SkewedHead1 => {
            if n <= 1 || w <= 1 {
                vec![(0, n)]
            } else {
                vec![(0, 1), (1, n)]
            }
        }
        ChunkSplitMode::SkewedTail1 => {
            if n <= 1 || w <= 1 {
                vec![(0, n)]
            } else {
                vec![(0, n - 1), (n - 1, n)]
            }
        }
        ChunkSplitMode::SkewedSingles => {
            if w <= 1 {
                return vec![(0, n)];
            }
            let lead = (w - 1).min(n - 1);
            let mut ranges = Vec::with_capacity(lead + 1);
            for i in 0..lead {
                ranges.push((i, i + 1));
            }
            ranges.push((lead, n));
            ranges
        }
        ChunkSplitMode::RandomSplits(seed) => {
            if w <= 1 || n <= 1 {
                return vec![(0, n)];
            }
            let mut st = seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut cuts: Vec<usize> = Vec::with_capacity(w);
            cuts.push(0);
            cuts.push(n);
            for _ in 0..w.saturating_sub(1) {
                let c = 1 + (splitmix64(&mut st) as usize % (n - 1));
                cuts.push(c);
            }
            cuts.sort_unstable();
            cuts.dedup();
            cuts.windows(2).map(|w| (w[0], w[1])).collect()
        }
    }
}

#[cfg(not(test))]
fn plan_branch_order(k: usize) -> (Vec<usize>, usize) {
    ((0..k).collect(), 0)
}

#[cfg(test)]
fn plan_branch_order(k: usize) -> (Vec<usize>, usize) {
    let pol = active_schedule_policy();
    let mut order: Vec<usize> = (0..k).collect();
    match pol.branch_order {
        BranchOrderMode::Forward => {}
        BranchOrderMode::Reverse => order.reverse(),
        BranchOrderMode::ExplicitPerm(ref perm) => {
            if perm.len() == k {
                let mut seen = vec![false; k];
                let valid = perm.iter().all(|&x| {
                    if x < k && !seen[x] {
                        seen[x] = true;
                        true
                    } else {
                        false
                    }
                });
                if valid {
                    order = perm.clone();
                }
            }
        }
        BranchOrderMode::SeededShuffle(seed) => {
            let mut st = seed ^ (k as u64);
            for i in (1..k).rev() {
                let j = (splitmix64(&mut st) as usize) % (i + 1);
                order.swap(i, j);
            }
        }
    }
    (order, pol.yield_skew)
}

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
    glam_obj::builtin_runtime_env()
}

/// One compiled flat `IrArena` unit with lazy-materialized read-only static pool (`OnceLock`).
#[derive(Debug)]
pub struct CompiledIr {
    pub arena: IrArena,
    /// Optional local slot/layer roots rewritten inside this arena (e.g., whole-cone `autopar`).
    local_slots: HashMap<String, IrId>,
    local_layers: HashMap<(String, u32), IrId>,
    statics: Vec<OnceLock<Value>>,
    /// Per-`IrStatic` cached canonical structural `Digest` (`R1V-S3-02`).
    static_hashes: Vec<OnceLock<Digest>>,
    /// Per-`IrNode::Lazy` body cached structural `Digest` (`R1V-S3-02`).
    lazy_hashes: RwLock<HashMap<IrId, Digest>>,
    /// Memoized non-callable `local_slots`/`local_layers` values (without `Dir`) (`R1V-S3-07`).
    local_cache: RwLock<HashMap<IrId, Value>>,
}

impl CompiledIr {
    pub fn new(arena: IrArena) -> Arc<Self> {
        Self::with_local_roots(arena, HashMap::new(), HashMap::new())
    }

    #[inline(never)]
    pub fn with_local_roots(
        arena: IrArena,
        local_slots: HashMap<String, IrId>,
        local_layers: HashMap<(String, u32), IrId>,
    ) -> Arc<Self> {
        let n = arena.statics.len();
        let statics = (0..n).map(|_| OnceLock::new()).collect();
        let static_hashes = (0..n).map(|_| OnceLock::new()).collect();
        Arc::new(Self {
            arena,
            local_slots,
            local_layers,
            statics,
            static_hashes,
            lazy_hashes: RwLock::new(HashMap::new()),
            local_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Materialize an immutable constant entry from `arena.statics` iteratively post-order
    /// with bounds checks and cycle detection (`R1V-S3-04`: zero nested `OnceLock`, `O(1)` stack).
    #[inline(never)]
    pub fn materialize_static(&self, sid: u32) -> Result<Value, EvalError> {
        let idx = sid as usize;
        if idx >= self.statics.len() {
            return Err(EvalError::PrimOpError(format!(
                "IrStatic index {sid} out of bounds (len={})",
                self.statics.len()
            )));
        }
        if let Some(v) = self.statics[idx].get() {
            return Ok(v.clone());
        }
        let mut stack: Vec<(u32, bool)> = vec![(sid, false)];
        let mut in_progress: HashSet<u32> = HashSet::new();
        while let Some((cur, ready)) = stack.pop() {
            let cidx = cur as usize;
            if cidx >= self.statics.len() {
                return Err(EvalError::PrimOpError(format!(
                    "IrStatic index {cur} out of bounds (len={})",
                    self.statics.len()
                )));
            }
            if self.statics[cidx].get().is_some() {
                in_progress.remove(&cur);
                continue;
            }
            if !ready {
                if !in_progress.insert(cur) {
                    return Err(EvalError::TypeError(format!(
                        "cyclic IrStatic reference at index {cur}"
                    )));
                }
                stack.push((cur, true));
                match &self.arena.statics[cidx] {
                    IrStatic::Str(_) | IrStatic::Bytes(_) => {}
                    IrStatic::Ctor { fields, .. } => {
                        for &fid in self.arena.id_slice(*fields) {
                            if let IrNode::StaticRef(child) = self.arena.node(fid)
                                && self
                                    .statics
                                    .get(child as usize)
                                    .is_none_or(|c| c.get().is_none())
                            {
                                stack.push((child, false));
                            }
                        }
                    }
                    IrStatic::Pair { fst, snd } => {
                        for fid in [*fst, *snd] {
                            if let IrNode::StaticRef(child) = self.arena.node(fid)
                                && self
                                    .statics
                                    .get(child as usize)
                                    .is_none_or(|c| c.get().is_none())
                            {
                                stack.push((child, false));
                            }
                        }
                    }
                }
                continue;
            }
            in_progress.remove(&cur);
            let val = match &self.arena.statics[cidx] {
                IrStatic::Str(s) => Value::str(s.as_ref()),
                IrStatic::Bytes(b) => Value::bytes(b.as_ref()),
                IrStatic::Ctor {
                    data,
                    ctor_idx,
                    fields,
                } => {
                    let name = self.arena.string(*data).as_ref();
                    let mut vals = Vec::with_capacity(fields.len as usize);
                    for &fid in self.arena.id_slice(*fields) {
                        vals.push(self.eval_const_node_ready(fid)?);
                    }
                    Value::data(name, *ctor_idx as usize, vals)
                }
                IrStatic::Pair { fst, snd } => Value::pair(
                    self.eval_const_node_ready(*fst)?,
                    self.eval_const_node_ready(*snd)?,
                ),
            };
            let _ = self.statics[cidx].set(val);
        }
        Ok(self.statics[idx].get().expect("initialized").clone())
    }

    fn eval_const_node_ready(&self, id: IrId) -> Result<Value, EvalError> {
        match self.arena.node(id) {
            IrNode::Erased => Ok(Value::Erased),
            IrNode::Unit => Ok(Value::Unit),
            IrNode::Bool(b) => Ok(Value::Bool(b)),
            IrNode::Int(k, v) => Ok(Value::Int(k, v)),
            IrNode::StaticRef(s) => self
                .statics
                .get(s as usize)
                .and_then(|c| c.get())
                .cloned()
                .ok_or_else(|| EvalError::TypeError(format!("uninitialized IrStatic {s}"))),
            _ => Ok(Value::Erased),
        }
    }

    /// Compute and cache the canonical structural BLAKE3-256 `Digest` of `arena.statics[sid]`
    /// iteratively post-order (`R1V-S3-02`).
    #[inline(never)]
    pub fn static_hash(&self, sid: u32) -> Result<(Digest, usize), EvalError> {
        let idx = sid as usize;
        if idx >= self.static_hashes.len() {
            return Err(EvalError::PrimOpError(format!(
                "IrStatic index {sid} out of bounds (len={})",
                self.static_hashes.len()
            )));
        }
        if let Some(&d) = self.static_hashes[idx].get() {
            return Ok((d, 1));
        }
        let mut stack: Vec<(u32, bool)> = vec![(sid, false)];
        let mut in_progress: HashSet<u32> = HashSet::new();
        let mut work = 0usize;
        while let Some((cur, ready)) = stack.pop() {
            let cidx = cur as usize;
            if cidx >= self.static_hashes.len() {
                return Err(EvalError::PrimOpError(format!(
                    "IrStatic index {cur} out of bounds (len={})",
                    self.static_hashes.len()
                )));
            }
            if self.static_hashes[cidx].get().is_some() {
                in_progress.remove(&cur);
                continue;
            }
            if !ready {
                if !in_progress.insert(cur) {
                    return Err(EvalError::TypeError(format!(
                        "cyclic IrStatic reference at index {cur}"
                    )));
                }
                stack.push((cur, true));
                match &self.arena.statics[cidx] {
                    IrStatic::Str(_) | IrStatic::Bytes(_) => {}
                    IrStatic::Ctor { fields, .. } => {
                        for &fid in self.arena.id_slice(*fields) {
                            if let IrNode::StaticRef(child) = self.arena.node(fid)
                                && self
                                    .static_hashes
                                    .get(child as usize)
                                    .is_none_or(|c| c.get().is_none())
                            {
                                stack.push((child, false));
                            }
                        }
                    }
                    IrStatic::Pair { fst, snd } => {
                        for fid in [*fst, *snd] {
                            if let IrNode::StaticRef(child) = self.arena.node(fid)
                                && self
                                    .static_hashes
                                    .get(child as usize)
                                    .is_none_or(|c| c.get().is_none())
                            {
                                stack.push((child, false));
                            }
                        }
                    }
                }
                continue;
            }
            in_progress.remove(&cur);
            work = work.saturating_add(1);
            let mut h = CanonicalHasher::new(b"glam:ir_static:v1");
            let encode_const_child = |h: &mut CanonicalHasher,
                                      fid: IrId|
             -> Result<(), EvalError> {
                match self.arena.node(fid) {
                    IrNode::Erased => {
                        h.write_u8(0);
                    }
                    IrNode::Unit => {
                        h.write_u8(1);
                    }
                    IrNode::Bool(b) => {
                        h.write_u8(2).write_bool(b);
                    }
                    IrNode::Int(k, v) => {
                        h.write_u8(3).write_u8(k.tag()).write_u64(v);
                    }
                    IrNode::StaticRef(child) => {
                        let d = self
                            .static_hashes
                            .get(child as usize)
                            .and_then(|c| c.get())
                            .copied()
                            .ok_or_else(|| {
                                EvalError::TypeError(format!("uninitialized IrStatic hash {child}"))
                            })?;
                        h.write_u8(4).write_digest(d);
                    }
                    _ => {
                        h.write_u8(0);
                    }
                }
                Ok(())
            };
            match &self.arena.statics[cidx] {
                IrStatic::Str(s) => {
                    h.write_u8(0).write_str(s);
                }
                IrStatic::Bytes(b) => {
                    h.write_u8(1).write_bytes(b);
                }
                IrStatic::Ctor {
                    data,
                    ctor_idx,
                    fields,
                } => {
                    let fs = self.arena.id_slice(*fields);
                    h.write_u8(2)
                        .write_str(self.arena.string(*data))
                        .write_u32(*ctor_idx as u32)
                        .write_usize(fs.len());
                    for &f in fs {
                        encode_const_child(&mut h, f)?;
                    }
                }
                IrStatic::Pair { fst, snd } => {
                    h.write_u8(3);
                    encode_const_child(&mut h, *fst)?;
                    encode_const_child(&mut h, *snd)?;
                }
            }
            let _ = self.static_hashes[cidx].set(h.finish());
        }
        Ok((*self.static_hashes[idx].get().expect("initialized"), work))
    }
}

/// Builtin runtime arity and `Usage::Zero` erased-parameter bitmask (`bit i == 1` => arg `i` erased).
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
        BuiltinId::ParPair | BuiltinId::ParPairLin => Some((4, 0b0011)),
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

#[inline]
fn is_erased_proof_builtin(b: BuiltinId) -> bool {
    b.is_proof_builtin()
        && !matches!(
            b,
            BuiltinId::EqSubst | BuiltinId::Quot | BuiltinId::QuotMk | BuiltinId::QuotLift
        )
}

#[inline]
fn db_pos(len: usize, idx: usize) -> Result<usize, EvalError> {
    idx.checked_add(1)
        .and_then(|step| len.checked_sub(step))
        .ok_or(EvalError::UnboundVar(idx))
}

/// Argument slot held by a `PartialBuiltin` (`Thunk` defers `ParPair` branches for parallel execution).
#[derive(Clone, Debug)]
enum BuiltinArg {
    Slot(EnvSlot),
    Thunk {
        unit: Arc<CompiledIr>,
        node: IrId,
        env: Arc<[EnvSlot]>,
    },
}

/// Clean 3-variant runtime environment slot — zero type-flag guesswork!
/// All composite payloads (`env`, `applied`, `args`) are `Arc`-shared so `EnvSlot::clone()` is
/// strictly `O(1)` and iterative `Drop` prevents stack overflow on deep curried chains (`R2V-S3-01`).
#[derive(Clone, Debug)]
enum EnvSlot {
    /// First-order runtime value (`linear == true` iff `IrOwn::Move`, enabling `O(1)` in-place move).
    Val { val: Value, linear: bool },
    /// Second-class `Lam` or `Rec` closure (NEVER escapes into `Value`).
    Closure {
        unit: Arc<CompiledIr>,
        node: IrId,
        env: Arc<[EnvSlot]>,
        applied: Arc<[EnvSlot]>,
    },
    /// Partially applied runtime builtin intrinsic.
    PartialBuiltin {
        builtin: BuiltinId,
        args: Arc<[BuiltinArg]>,
    },
}

impl Drop for EnvSlot {
    fn drop(&mut self) {
        let mut slots: Vec<EnvSlot> = Vec::new();
        let mut bargs: Vec<BuiltinArg> = Vec::new();
        let drain_slot =
            |s: &mut EnvSlot, slots: &mut Vec<EnvSlot>, bargs: &mut Vec<BuiltinArg>| match s {
                EnvSlot::Val { .. } => {}
                EnvSlot::Closure { env, applied, .. } => {
                    let mut old_env = std::mem::replace(env, Arc::from([]));
                    if let Some(slice) = Arc::get_mut(&mut old_env) {
                        for item in slice.iter_mut() {
                            slots.push(std::mem::replace(item, EnvSlot::val(Value::Erased)));
                        }
                    }
                    let mut old_app = std::mem::replace(applied, Arc::from([]));
                    if let Some(slice) = Arc::get_mut(&mut old_app) {
                        for item in slice.iter_mut() {
                            slots.push(std::mem::replace(item, EnvSlot::val(Value::Erased)));
                        }
                    }
                }
                EnvSlot::PartialBuiltin { args, .. } => {
                    let mut old_args = std::mem::replace(args, Arc::from([]));
                    if let Some(slice) = Arc::get_mut(&mut old_args) {
                        for item in slice.iter_mut() {
                            bargs.push(std::mem::replace(
                                item,
                                BuiltinArg::Slot(EnvSlot::val(Value::Erased)),
                            ));
                        }
                    }
                }
            };
        drain_slot(self, &mut slots, &mut bargs);
        loop {
            if let Some(mut s) = slots.pop() {
                drain_slot(&mut s, &mut slots, &mut bargs);
            } else if let Some(b) = bargs.pop() {
                match b {
                    BuiltinArg::Slot(mut s) => drain_slot(&mut s, &mut slots, &mut bargs),
                    BuiltinArg::Thunk { mut env, .. } => {
                        if let Some(slice) = Arc::get_mut(&mut env) {
                            for item in slice.iter_mut() {
                                slots.push(std::mem::replace(item, EnvSlot::val(Value::Erased)));
                            }
                        }
                    }
                }
            } else {
                break;
            }
        }
    }
}

impl EnvSlot {
    #[inline]
    fn val(val: Value) -> Self {
        EnvSlot::Val { val, linear: false }
    }

    #[inline]
    fn with_own(mut self, own: IrOwn) -> Self {
        if let EnvSlot::Val { ref mut linear, .. } = self {
            *linear = own == IrOwn::Move;
        }
        self
    }

    #[inline]
    fn into_value(mut self) -> Result<Value, EvalError> {
        match &mut self {
            EnvSlot::Val { val, .. } => Ok(std::mem::replace(val, Value::Erased)),
            EnvSlot::Closure { .. } | EnvSlot::PartialBuiltin { .. } => {
                Err(EvalError::FirstClassFunctionEscaped)
            }
        }
    }
}

/// Cached compilation result for one `(SlotPath, Option<u32>)` layer.
#[derive(Clone, Debug)]
enum CompiledEntry {
    Compiled(Arc<CompiledIr>, IrId),
    Erased,
    Abstract(String),
    Unknown(String),
}

/// RAII decrement guard bounding total concurrent parallel worker threads (`R2-S3-10`).
pub struct MultiThreadSlotGuard<'a> {
    counter: &'a AtomicUsize,
    reserved: usize,
}

impl MultiThreadSlotGuard<'_> {
    /// Number of worker slots reserved by this guard.
    pub fn reserved(&self) -> usize {
        self.reserved
    }
}

impl Drop for MultiThreadSlotGuard<'_> {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.counter.fetch_sub(self.reserved, Ordering::Release);
        }
    }
}

/// Memoized, thread-safe staged evaluator executing flat `ErasedIr` with `O(1)`-stack TCO.
pub struct ObjectEvaluator {
    object: Arc<ResolvedObject>,
    base_env: RwLock<Env>,
    config: EvalConfig,
    compiled: RwLock<HashMap<(SlotPath, Option<u32>), CompiledEntry>>,
    memo: RwLock<HashMap<SlotPath, Value>>,
    layer_memo: RwLock<HashMap<(u32, String), Value>>,
    /// Leaf-level memoized `(eval_cone_hash, cone_len)` per slot for `hash_ir_subgraph` (`R2V-S3-03`).
    cone_hashes: RwLock<HashMap<SlotPath, (Digest, usize)>>,
    steps: AtomicUsize,
    active_par_threads: AtomicUsize,
    arena: ArenaTracker,
}

impl ObjectEvaluator {
    pub fn new(object: ResolvedObject, config: EvalConfig) -> Arc<Self> {
        Self::from_arc(Arc::new(object), config)
    }

    pub fn from_arc(object: Arc<ResolvedObject>, config: EvalConfig) -> Arc<Self> {
        Arc::new(Self {
            object,
            base_env: RwLock::new(std_eval_env()),
            config,
            compiled: RwLock::new(HashMap::new()),
            memo: RwLock::new(HashMap::new()),
            layer_memo: RwLock::new(HashMap::new()),
            cone_hashes: RwLock::new(HashMap::new()),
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

    #[cfg(any(test, feature = "shuttle", feature = "loom"))]
    pub fn active_par_threads(&self) -> usize {
        self.active_par_threads.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "shuttle", feature = "loom"))]
    pub fn acquire_worker_slots_for_test(&self, want: usize) -> MultiThreadSlotGuard<'_> {
        self.acquire_worker_slots(want)
    }

    #[inline]
    fn charge_steps(&self, n: usize) -> Result<(), EvalError> {
        let s = self.steps.fetch_add(n, Ordering::Relaxed).saturating_add(n);
        if s > self.config.max_steps {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        Ok(())
    }

    fn acquire_worker_slots(&self, want: usize) -> MultiThreadSlotGuard<'_> {
        let cap = self.config.threads.saturating_sub(1);
        if want == 0 || cap == 0 {
            return MultiThreadSlotGuard {
                counter: &self.active_par_threads,
                reserved: 0,
            };
        }
        let mut reserved = 0usize;
        let _ = atomic_try_update(
            &self.active_par_threads,
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                let avail = cap.saturating_sub(cur);
                let take = avail.min(want);
                reserved = take;
                (take > 0).then_some(cur + take)
            },
        );
        MultiThreadSlotGuard {
            counter: &self.active_par_threads,
            reserved,
        }
    }

    fn snapshot_env(&self, slice: &[EnvSlot]) -> Result<Arc<[EnvSlot]>, EvalError> {
        if slice.len() >= 16 {
            self.charge_steps(slice.len() / 16)?;
        }
        Ok(Arc::from(slice))
    }

    fn clone_env_metered(&self, slice: &[EnvSlot]) -> Result<Vec<EnvSlot>, EvalError> {
        if slice.len() >= 16 {
            self.charge_steps(slice.len() / 16)?;
        }
        Ok(slice.to_vec())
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

    /// Lazily compile a single `(SlotPath, Option<u32>)` layer to `ErasedIr` (`O(|cone(slot)|)`).
    fn get_or_compile_layer(
        &self,
        path: &SlotPath,
        layer: Option<u32>,
    ) -> Result<CompiledEntry, EvalError> {
        let key = (path.clone(), layer);
        if let Some(hit) = self
            .compiled
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(hit.clone());
        }
        let entry = match self.object.slots.get(path) {
            None => CompiledEntry::Unknown(path.to_dotted()),
            Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. }) => {
                CompiledEntry::Erased
            }
            Some(ResolvedSlot::Abstract { contract, .. }) => {
                let base_snap = self
                    .base_env
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if is_statically_erased_contract(&self.object, &base_snap, contract) {
                    CompiledEntry::Erased
                } else {
                    CompiledEntry::Abstract(path.to_dotted())
                }
            }
            Some(ResolvedSlot::Term { layers, .. }) => {
                let base_snap = self
                    .base_env
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let mut new_inds = Env::new();
                let mut arena = IrArena::new();
                match compile_layer_to_ir_with_ind_cache(
                    &self.object,
                    &base_snap,
                    path,
                    layer.map(|l| l as usize),
                    &mut arena,
                    Some(&mut new_inds),
                ) {
                    Ok(Some(IrId::ERASED)) => {
                        if new_inds.iter_inductives().next().is_some() {
                            let _ = self
                                .base_env
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .merge_inductives_from(&new_inds);
                        }
                        CompiledEntry::Erased
                    }
                    Ok(Some(root)) => {
                        if new_inds.iter_inductives().next().is_some() {
                            let _ = self
                                .base_env
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .merge_inductives_from(&new_inds);
                        }
                        CompiledEntry::Compiled(CompiledIr::new(arena), root)
                    }
                    Ok(None) => CompiledEntry::Unknown(path.to_dotted()),
                    Err(_) => {
                        // Graceful O(|term|) fallback for unchecked/synthetic `ResolvedObject`s or
                        // custom external envs (NEVER re-runs `register_inductive_group`!).
                        let idx = layer
                            .map(|l| l as usize)
                            .unwrap_or_else(|| layers.len().saturating_sub(1));
                        let Some(l) = layers.get(idx) else {
                            return Err(EvalError::UnknownSlot(path.to_dotted()));
                        };
                        let mut light_env = Env::new();
                        glam_obj::infer::register_used_synthetic_records(&mut light_env, &l.term);
                        arena = IrArena::new();
                        let root = lower_untyped_layer_to_ir(
                            &light_env,
                            0,
                            &l.term,
                            u32::try_from(idx).ok(),
                            &mut arena,
                        )
                        .map_err(|e| EvalError::TypeError(format!("IR lowering failed: {e}")))?;
                        if root == IrId::ERASED {
                            CompiledEntry::Erased
                        } else {
                            CompiledEntry::Compiled(CompiledIr::new(arena), root)
                        }
                    }
                }
            }
        };
        self.compiled
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry.clone());
        Ok(entry)
    }

    /// Evaluate a concrete slot by `SlotPath`, memoizing its first-order `Value`.
    ///
    /// Skips memoizing values that contain a `Dir` (whose lazy thunks capture `Arc<Self>`)
    /// to prevent strong reference cycles leaking `ObjectEvaluator` (AUD-058).
    pub fn eval_slot(self: &Arc<Self>, path: &SlotPath) -> Result<Value, EvalError> {
        let mut task_live = 0usize;
        self.eval_slot_or_layer(path, None, 0, &mut task_live)?
            .into_value()
    }

    /// Evaluate a concrete (possibly function-typed) slot and apply it to first-order `args`.
    pub fn eval_slot_apply(
        self: &Arc<Self>,
        path: &SlotPath,
        args: Vec<Value>,
    ) -> Result<Value, EvalError> {
        let mut task_live = 0usize;
        let slot = self.eval_slot_or_layer(path, None, 0, &mut task_live)?;
        if args.is_empty() {
            slot.into_value()
        } else {
            self.invoke_sc(&slot, args, 0, &mut task_live)
        }
    }

    /// Execute a standalone (e.g. Phase T4 specialized) `IrArena` root, optionally applying `args`.
    pub fn eval_ir_apply(
        self: &Arc<Self>,
        arena: IrArena,
        root: IrId,
        args: Vec<Value>,
    ) -> Result<Value, EvalError> {
        let unit = CompiledIr::new(arena);
        let mut task_live = 0usize;
        let mut frame = Vec::new();
        let slot = self.eval_trampoline(unit, root, &mut frame, 0, true, 0, &mut task_live)?;
        if args.is_empty() {
            slot.into_value()
        } else {
            self.invoke_sc(&slot, args, 0, &mut task_live)
        }
    }

    /// Execute a closed first-order `IrArena` root directly.
    pub fn eval_ir_unit(self: &Arc<Self>, arena: IrArena, root: IrId) -> Result<Value, EvalError> {
        self.eval_ir_apply(arena, root, Vec::new())
    }

    /// Execute a whole-cone `AutoParProgram` (with local rewritten `Slot`/`Layer` roots),
    /// optionally applying first-order `args`.
    pub fn eval_autopar_program(
        self: &Arc<Self>,
        prog: AutoParProgram,
        args: Vec<Value>,
    ) -> Result<Value, EvalError> {
        let unit = CompiledIr::with_local_roots(prog.arena, prog.slot_roots, prog.layer_roots);
        let mut task_live = 0usize;
        let mut frame = Vec::new();
        let slot = self.eval_trampoline(
            unit,
            prog.entry_root,
            &mut frame,
            0,
            true,
            0,
            &mut task_live,
        )?;
        if args.is_empty() {
            slot.into_value()
        } else {
            self.invoke_sc(&slot, args, 0, &mut task_live)
        }
    }

    /// Compile `path`'s reachable cone with static opportunistic auto-parallelism (`glam-obj::autopar`)
    /// and execute the resulting `IrNode::ParState`-scheduled IR, returning `(value, AutoParStats)`.
    pub fn eval_slot_autopar(
        self: &Arc<Self>,
        path: &SlotPath,
        cfg: AutoParConfig,
    ) -> Result<(Value, AutoParStats), EvalError> {
        let base_snap = self
            .base_env
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let prog = compile_and_autopar_slot(&self.object, &base_snap, path, cfg)
            .map_err(|e| EvalError::TypeError(format!("autopar compile failed: {e}")))?;
        let stats = prog.stats.clone();
        let val = self.eval_autopar_program(prog, Vec::new())?;
        Ok((val, stats))
    }

    /// Evaluate a slot or explicit layer, preferring locally rewritten roots inside `unit`
    /// (for whole-cone `AutoParProgram`s) before falling back to `self.eval_slot_or_layer`.
    #[inline(never)]
    fn eval_unit_slot_or_layer(
        self: &Arc<Self>,
        unit: &Arc<CompiledIr>,
        slot_name: &str,
        layer: Option<u32>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        let local_hit = match layer {
            None => unit.local_slots.get(slot_name).copied(),
            Some(l) => unit.local_layers.get(&(slot_name.to_string(), l)).copied(),
        };
        if let Some(root) = local_hit {
            if depth >= MAX_EVAL_DEPTH {
                return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
            }
            match unit.arena.node(root) {
                IrNode::Erased => return Ok(EnvSlot::val(Value::Erased)),
                IrNode::Lam { .. } | IrNode::Rec { .. } => {
                    return Ok(EnvSlot::Closure {
                        unit: Arc::clone(unit),
                        node: root,
                        env: Arc::from([]),
                        applied: Arc::from([]),
                    });
                }
                IrNode::Builtin(BuiltinId::DirEmpty) => {
                    return Ok(EnvSlot::val(Value::dir(Dir::new())));
                }
                IrNode::Builtin(b) => {
                    if is_erased_proof_builtin(b) || b == BuiltinId::Quot {
                        return Ok(EnvSlot::val(Value::Erased));
                    }
                    return Ok(EnvSlot::PartialBuiltin {
                        builtin: b,
                        args: Arc::from([]),
                    });
                }
                _ => {
                    // `R1V-S3-07`: memoize non-callable local slot/layer values inside `CompiledIr`
                    // (skipping `Dir`-containing values so `LazyArtifact` handles never pin `Arc<Self>`).
                    if let Some(cached) = unit
                        .local_cache
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&root)
                        .cloned()
                    {
                        return Ok(EnvSlot::val(cached));
                    }
                    let mut frame = Vec::new();
                    let res = self.eval_trampoline(
                        Arc::clone(unit),
                        root,
                        &mut frame,
                        0,
                        true,
                        depth + 1,
                        task_live,
                    )?;
                    if let EnvSlot::Val { ref val, .. } = res {
                        // `R1H-HC-07`: skip caching BOTH `Value::Dir` AND `Value::Lazy(ir: Some(..))`
                        // in `unit.local_cache` so `CompiledIr` never pins itself in an `Arc` cycle!
                        let (has_pinned, work) = value_contains_pinned_with_work(val, true);
                        if work >= 16 {
                            self.charge_steps(work / 16)?;
                        }
                        if !has_pinned {
                            unit.local_cache
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(root, val.clone());
                        }
                    }
                    return Ok(res);
                }
            }
        }
        let sp = SlotPath::from_dotted(slot_name);
        self.eval_slot_or_layer(&sp, layer, depth, task_live)
    }

    /// Evaluate a slot (or explicit cooperative layer `Some(idx)`) returning an `EnvSlot`
    /// (so function slots return `EnvSlot::Closure` in `O(1)` without escaping as `Value`).
    fn eval_slot_or_layer(
        self: &Arc<Self>,
        path: &SlotPath,
        layer: Option<u32>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        match layer {
            None => {
                if let Some(cached) = self
                    .memo
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(path)
                {
                    return Ok(EnvSlot::val(cached.clone()));
                }
            }
            Some(idx) => {
                let lk = (idx, path.to_dotted());
                if let Some(cached) = self
                    .layer_memo
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&lk)
                {
                    return Ok(EnvSlot::val(cached.clone()));
                }
            }
        }
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let (unit, root) = match self.get_or_compile_layer(path, layer)? {
            CompiledEntry::Compiled(u, r) => (u, r),
            CompiledEntry::Erased => return Ok(EnvSlot::val(Value::Erased)),
            CompiledEntry::Abstract(name) => return Err(EvalError::AbstractSlot(name)),
            CompiledEntry::Unknown(name) => return Err(EvalError::UnknownSlot(name)),
        };
        // Fast path: top-level `Lam`/`Rec`/`Builtin` slots return a callable in O(1) without memo!
        match unit.arena.node(root) {
            IrNode::Lam { .. } | IrNode::Rec { .. } => {
                return Ok(EnvSlot::Closure {
                    unit,
                    node: root,
                    env: Arc::from([]),
                    applied: Arc::from([]),
                });
            }
            IrNode::Builtin(BuiltinId::DirEmpty) => {
                return Ok(EnvSlot::val(Value::dir(Dir::new())));
            }
            IrNode::Builtin(b) => {
                if is_erased_proof_builtin(b) || b == BuiltinId::Quot {
                    return Ok(EnvSlot::val(Value::Erased));
                }
                return Ok(EnvSlot::PartialBuiltin {
                    builtin: b,
                    args: Arc::from([]),
                });
            }
            _ => {}
        }
        let mut frame = Vec::new();
        let slot = self.eval_trampoline(unit, root, &mut frame, 0, true, depth + 1, task_live)?;
        if let EnvSlot::Val { ref val, .. } = slot {
            let (has_dir, scanned) = value_contains_dir_with_work(val);
            if scanned >= 16 {
                self.charge_steps(scanned / 16)?;
            }
            if !has_dir {
                match layer {
                    None => {
                        self.memo
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(path.clone(), val.clone());
                    }
                    Some(idx) => {
                        self.layer_memo
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert((idx, path.to_dotted()), val.clone());
                    }
                }
            }
        }
        Ok(slot)
    }

    /// Evaluate any closed or locally-scoped `Term` against this object's slots.
    pub fn eval_term(self: &Arc<Self>, term: &Term, env: &[Value]) -> Result<Value, EvalError> {
        let mut task_live = 0usize;
        self.eval_term_depth(term, env, 0, &mut task_live)
    }

    fn eval_term_depth(
        self: &Arc<Self>,
        term: &Term,
        env: &[Value],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        if let Term::Var(i) = term
            && *i >= env.len()
        {
            return Err(EvalError::UnboundVar(*i));
        }
        if env.len() >= 16 {
            self.charge_steps(env.len() / 16)?;
        }
        let base_snap = self
            .base_env
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let kenv = build_term_kernel_env(&self.object, &base_snap, term);
        let mut arena = IrArena::new();
        let root = if env.is_empty() {
            match compile_term_to_ir(&kenv, &[], term, &mut arena) {
                Ok(id) => id,
                Err(_) => {
                    arena = IrArena::new();
                    lower_untyped_term_to_ir(&kenv, 0, term, &mut arena)
                        .map_err(|e| EvalError::TypeError(format!("term lowering failed: {e}")))?
                }
            }
        } else {
            lower_untyped_term_to_ir(&kenv, env.len(), term, &mut arena)
                .map_err(|e| EvalError::TypeError(format!("term lowering failed: {e}")))?
        };
        let unit = CompiledIr::new(arena);
        let mut frame: Vec<EnvSlot> = env.iter().cloned().map(EnvSlot::val).collect();
        self.eval_trampoline(unit, root, &mut frame, 0, true, depth, task_live)?
            .into_value()
    }

    /// Force a `LazyHandle` (used by `IrNode::Force` and `LazyArtifact::try_get`).
    pub(crate) fn force_lazy_handle(self: &Arc<Self>, lh: &LazyHandle) -> Result<Value, EvalError> {
        let mut task_live = 0usize;
        self.force_lazy_handle_depth(lh, 0, &mut task_live)
    }

    fn force_lazy_handle_depth(
        self: &Arc<Self>,
        lh: &LazyHandle,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        if let Some(ir) = &lh.ir {
            if lh.env_data.len() >= 16 {
                self.charge_steps(lh.env_data.len() / 16)?;
            }
            let mut frame: Vec<EnvSlot> = lh.env_data.iter().cloned().map(EnvSlot::val).collect();
            self.eval_trampoline(
                Arc::clone(&ir.unit),
                ir.root,
                &mut frame,
                0,
                true,
                depth + 1,
                task_live,
            )?
            .into_value()
        } else {
            self.eval_term_depth(&lh.expr, &lh.env_data, depth + 1, task_live)
        }
    }

    /// Evaluate a non-tail sub-expression while preserving caller locals `env[..saved_len]`.
    #[inline]
    fn eval_sub_slot(
        self: &Arc<Self>,
        unit: &Arc<CompiledIr>,
        node: IrId,
        env: &mut Vec<EnvSlot>,
        frame_base: usize,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        // Ultra-fast leaf path avoids trampoline setup & depth check overhead on constants/vars!
        match unit.arena.node(node) {
            IrNode::Erased => {
                self.charge_steps(1)?;
                return Ok(EnvSlot::val(Value::Erased));
            }
            IrNode::Unit => {
                self.charge_steps(1)?;
                return Ok(EnvSlot::val(Value::Unit));
            }
            IrNode::Bool(b) => {
                self.charge_steps(1)?;
                return Ok(EnvSlot::val(Value::Bool(b)));
            }
            IrNode::Int(k, v) => {
                self.charge_steps(1)?;
                return Ok(EnvSlot::val(Value::Int(k, v)));
            }
            IrNode::StaticRef(sid) => {
                self.charge_steps(1)?;
                return Ok(EnvSlot::val(unit.materialize_static(sid)?));
            }
            IrNode::Var(idx) => {
                self.charge_steps(1)?;
                return Self::read_env_var(env, frame_base, idx as usize);
            }
            _ => {}
        }
        self.eval_trampoline(
            Arc::clone(unit),
            node,
            env,
            frame_base,
            false,
            depth + 1,
            task_live,
        )
    }

    #[inline]
    fn eval_sub_val(
        self: &Arc<Self>,
        unit: &Arc<CompiledIr>,
        node: IrId,
        env: &mut Vec<EnvSlot>,
        frame_base: usize,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.eval_sub_slot(unit, node, env, frame_base, depth, task_live)?
            .into_value()
    }

    #[inline]
    fn read_env_var(
        env: &mut [EnvSlot],
        frame_base: usize,
        idx: usize,
    ) -> Result<EnvSlot, EvalError> {
        let local_len = env.len().saturating_sub(frame_base);
        let rel = db_pos(local_len, idx)?;
        let pos = frame_base + rel;
        match &mut env[pos] {
            EnvSlot::Val { val, linear } => {
                // Static QTT guarantees `linear == true` (`IrOwn::Move`) is read at most once
                // along every dynamic path: move owned heap handles in `O(1)` (`strong_count == 1`)!
                if *linear
                    && matches!(
                        val,
                        Value::Array(_) | Value::Dir(_) | Value::Data { .. } | Value::Pair(_)
                    )
                {
                    let moved = std::mem::replace(val, Value::Erased);
                    Ok(EnvSlot::Val {
                        val: moved,
                        linear: true,
                    })
                } else {
                    Ok(EnvSlot::Val {
                        val: val.clone(),
                        linear: *linear,
                    })
                }
            }
            other => Ok(other.clone()),
        }
    }

    /// Core `O(1)`-stack trampoline evaluator over flat `IrArena`.
    ///
    /// - When `can_tco == true`, `env[frame_base..]` belongs exclusively to this call frame:
    ///   every tail-position `Let`, `If`, `Match`, `LetPair`, `Borrow` (cont), `TryAlt` (fallback),
    ///   and saturated `App { is_tail: true }` (`Rec`/`Lam`/`Slot`/`Layer`) overwrites `env[frame_base..]`
    ///   in place and loops without growing the Rust call stack!
    /// - When `can_tco == false`, `env[..saved_len]` is preserved intact on return.
    #[allow(clippy::too_many_arguments)]
    fn eval_trampoline(
        self: &Arc<Self>,
        mut unit: Arc<CompiledIr>,
        mut node: IrId,
        env: &mut Vec<EnvSlot>,
        frame_base: usize,
        can_tco: bool,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let restore_len = if can_tco { frame_base } else { env.len() };
        let res = (|| -> Result<EnvSlot, EvalError> {
            'trampoline: loop {
                self.charge_steps(1)?;
                match unit.arena.node(node) {
                    IrNode::Erased => return Ok(EnvSlot::val(Value::Erased)),
                    IrNode::Unreachable => {
                        return Err(EvalError::TypeError(
                            "reached statically unreachable 0-arm match".into(),
                        ));
                    }
                    IrNode::Unit => return Ok(EnvSlot::val(Value::Unit)),
                    IrNode::Bool(b) => return Ok(EnvSlot::val(Value::Bool(b))),
                    IrNode::Int(k, v) => return Ok(EnvSlot::val(Value::Int(k, v))),
                    IrNode::StaticRef(sid) => {
                        return Ok(EnvSlot::val(unit.materialize_static(sid)?));
                    }
                    IrNode::Var(idx) => {
                        return Self::read_env_var(env, frame_base, idx as usize);
                    }
                    IrNode::Slot(sid) => {
                        return self.eval_unit_slot_or_layer(
                            &unit,
                            unit.arena.string(sid),
                            None,
                            depth,
                            task_live,
                        );
                    }
                    IrNode::Layer { slot, layer } => {
                        return self.eval_unit_slot_or_layer(
                            &unit,
                            unit.arena.string(slot),
                            Some(layer),
                            depth,
                            task_live,
                        );
                    }
                    IrNode::Builtin(BuiltinId::DirEmpty) => {
                        return Ok(EnvSlot::val(Value::dir(Dir::new())));
                    }
                    IrNode::Builtin(b) => {
                        if is_erased_proof_builtin(b) || b == BuiltinId::Quot {
                            return Ok(EnvSlot::val(Value::Erased));
                        }
                        return Ok(EnvSlot::PartialBuiltin {
                            builtin: b,
                            args: Arc::from([]),
                        });
                    }
                    IrNode::Lam { .. } | IrNode::Rec { .. } => {
                        let snap = self.snapshot_env(&env[frame_base..])?;
                        return Ok(EnvSlot::Closure {
                            unit,
                            node,
                            env: snap,
                            applied: Arc::from([]),
                        });
                    }
                    IrNode::Prim { op, args } => {
                        let arg_ids = unit.arena.id_slice(args);
                        let mut vals = Vec::with_capacity(arg_ids.len());
                        for &aid in arg_ids {
                            vals.push(
                                self.eval_sub_val(&unit, aid, env, frame_base, depth, task_live)?,
                            );
                        }
                        // Charge variable-length byte/string allocation or scan BEFORE allocating!
                        match (op, vals.as_slice()) {
                            (PrimOp::BytesConcat, [Value::Bytes(a), Value::Bytes(b)]) => {
                                self.charge_steps(a.len().saturating_add(b.len()) / 64)?;
                            }
                            (PrimOp::StrConcat, [Value::Str(a), Value::Str(b)]) => {
                                self.charge_steps(a.len().saturating_add(b.len()) / 64)?;
                            }
                            (PrimOp::BytesPushLe(k), [Value::Bytes(b), _]) => {
                                self.charge_steps(b.len().saturating_add(k.byte_len()) / 64)?;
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
                            (PrimOp::BytesEq, [Value::Bytes(a), Value::Bytes(b)])
                                if a.len() == b.len() && !Arc::ptr_eq(a, b) =>
                            {
                                self.charge_steps(a.len() / 64)?;
                            }
                            _ => {}
                        }
                        let out = eval_prim_value(op, &vals)?;
                        if matches!(out, Value::Pair(..)) {
                            self.arena.alloc_symbolic(task_live, 1);
                        }
                        return Ok(EnvSlot::val(out));
                    }
                    IrNode::Let { own, val, body } => {
                        let v_slot =
                            self.eval_sub_slot(&unit, val, env, frame_base, depth, task_live)?;
                        env.push(v_slot.with_own(own));
                        node = body;
                    }
                    IrNode::If {
                        cond,
                        then_br,
                        else_br,
                    } => {
                        let Value::Bool(b) =
                            self.eval_sub_val(&unit, cond, env, frame_base, depth, task_live)?
                        else {
                            return Err(EvalError::TypeError("If expected Bool".into()));
                        };
                        node = if b { then_br } else { else_br };
                    }
                    IrNode::Pair { fst, snd } => {
                        let v1 = if fst == IrId::ERASED {
                            Value::Erased
                        } else {
                            self.eval_sub_val(&unit, fst, env, frame_base, depth, task_live)?
                        };
                        let v2 = if snd == IrId::ERASED {
                            Value::Erased
                        } else {
                            self.eval_sub_val(&unit, snd, env, frame_base, depth, task_live)?
                        };
                        self.arena.alloc_symbolic(task_live, 1);
                        return Ok(EnvSlot::val(Value::pair(v1, v2)));
                    }
                    IrNode::LetPair {
                        own1,
                        own2,
                        scrut,
                        body,
                    } => {
                        let pv =
                            self.eval_sub_val(&unit, scrut, env, frame_base, depth, task_live)?;
                        let (v1, v2) = if pv.is_erased() {
                            (Value::Erased, Value::Erased)
                        } else if let Some(p) = pv.into_pair() {
                            p
                        } else {
                            return Err(EvalError::TypeError("LetPair expected Pair".into()));
                        };
                        if own1 != IrOwn::Erased {
                            env.push(EnvSlot::Val {
                                val: v1,
                                linear: own1 == IrOwn::Move,
                            });
                        }
                        if own2 != IrOwn::Erased {
                            env.push(EnvSlot::Val {
                                val: v2,
                                linear: own2 == IrOwn::Move,
                            });
                        }
                        node = body;
                    }
                    IrNode::Ctor {
                        data,
                        ctor_idx,
                        fields,
                    } => {
                        let fids = unit.arena.id_slice(fields);
                        let mut vals = Vec::with_capacity(fids.len());
                        for &fid in fids {
                            if fid == IrId::ERASED {
                                vals.push(Value::Erased);
                            } else {
                                vals.push(
                                    self.eval_sub_val(
                                        &unit, fid, env, frame_base, depth, task_live,
                                    )?,
                                );
                            }
                        }
                        self.arena.alloc_symbolic(task_live, 1);
                        return Ok(EnvSlot::val(Value::data(
                            unit.arena.string(data).as_ref(),
                            ctor_idx as usize,
                            vals,
                        )));
                    }
                    IrNode::Match { scrut, arms } => {
                        let scrut_val =
                            self.eval_sub_val(&unit, scrut, env, frame_base, depth, task_live)?;
                        let arm_slice = unit.arena.arm_slice(arms);
                        if scrut_val.is_erased() && arm_slice.len() == 1 {
                            let arm = arm_slice[0];
                            for &own in unit.arena.own_slice(arm.field_owns) {
                                if own != IrOwn::Erased {
                                    env.push(EnvSlot::val(Value::Erased));
                                }
                            }
                            node = arm.body;
                            continue;
                        }
                        let Some((_, ctor_idx, fields)) = scrut_val.into_data() else {
                            return Err(EvalError::TypeError(
                                "Match expected inductive Data".into(),
                            ));
                        };
                        let overhead = (arm_slice.len() / 16).saturating_add(fields.len() / 8);
                        if overhead > 0 {
                            self.charge_steps(overhead)?;
                        }
                        let Some(&arm) = arm_slice.iter().find(|a| a.ctor_idx as usize == ctor_idx)
                        else {
                            return Err(EvalError::TypeError(format!(
                                "missing arm for ctor {ctor_idx}"
                            )));
                        };
                        let field_owns = unit.arena.own_slice(arm.field_owns);
                        if fields.len() != field_owns.len() {
                            return Err(EvalError::TypeError(format!(
                                "Match arm field arity mismatch: got {}, expected {}",
                                fields.len(),
                                field_owns.len()
                            )));
                        }
                        for (fv, &own) in fields.into_iter().zip(field_owns.iter()) {
                            if own != IrOwn::Erased {
                                env.push(EnvSlot::Val {
                                    val: fv,
                                    linear: own == IrOwn::Move,
                                });
                            }
                        }
                        node = arm.body;
                    }
                    IrNode::Borrow {
                        target,
                        obs,
                        cont,
                        target_own,
                        obs_own,
                        obs_erased,
                    } => {
                        let target_slot =
                            self.eval_sub_slot(&unit, target, env, frame_base, depth, task_live)?;
                        let obs_slot = if obs_erased {
                            EnvSlot::val(Value::Erased)
                        } else {
                            // Push non-linear borrowed clone for `obs`; pop before `cont` so
                            // `Arc::strong_count` returns to 1 for linear `target_own`!
                            let borrowed = match &target_slot {
                                EnvSlot::Val { val, .. } => EnvSlot::Val {
                                    val: val.clone(),
                                    linear: false,
                                },
                                other => other.clone(),
                            };
                            env.push(borrowed);
                            let res =
                                self.eval_sub_slot(&unit, obs, env, frame_base, depth, task_live);
                            env.pop();
                            res?
                        };
                        env.push(target_slot.with_own(target_own));
                        if !obs_erased {
                            env.push(obs_slot.with_own(obs_own));
                        }
                        node = cont;
                    }
                    IrNode::Lazy { body } => {
                        let lh =
                            self.build_lazy_handle(&unit, body, &env[frame_base..], task_live)?;
                        return Ok(EnvSlot::val(lh));
                    }
                    IrNode::Force(inner) => {
                        let lv =
                            self.eval_sub_val(&unit, inner, env, frame_base, depth, task_live)?;
                        if lv.is_erased() {
                            return Ok(EnvSlot::val(Value::Erased));
                        }
                        let Some(lh) = lv.into_lazy() else {
                            return Err(EvalError::TypeError("Force expected Lazy handle".into()));
                        };
                        let v = self.force_lazy_handle_depth(&lh, depth, task_live)?;
                        return Ok(EnvSlot::val(v));
                    }
                    IrNode::TryAlt { primary, fallback } => {
                        let mark = *task_live;
                        let mut prim_env = self.clone_env_metered(&env[frame_base..])?;
                        let p_val = self
                            .eval_trampoline(
                                Arc::clone(&unit),
                                primary,
                                &mut prim_env,
                                0,
                                false,
                                depth + 1,
                                task_live,
                            )?
                            .into_value()?;
                        if let Value::Pair(ref ab) = p_val
                            && matches!(ab.0, Value::Bool(true))
                        {
                            return Ok(EnvSlot::val(p_val));
                        }
                        self.arena.rewind(task_live, mark);
                        node = fallback;
                    }
                    IrNode::ParState { plan } => {
                        let (merged_state, side_rets, state_own, side_owns, cont) =
                            self.eval_par_state(&unit, plan, env, frame_base, depth, task_live)?;
                        env.push(EnvSlot::Val {
                            val: merged_state,
                            linear: state_own == IrOwn::Move,
                        });
                        for (sv, sown) in side_rets.into_iter().zip(side_owns) {
                            env.push(EnvSlot::Val {
                                val: sv,
                                linear: sown == IrOwn::Move,
                            });
                        }
                        node = cont;
                    }
                    IrNode::App { fun, args, is_tail } => {
                        let arg_ids: Vec<IrId> = unit.arena.id_slice(args).to_vec();
                        let mut cur_fun =
                            self.eval_sub_slot(&unit, fun, env, frame_base, depth, task_live)?;
                        let mut idx = 0usize;
                        while idx < arg_ids.len() {
                            match cur_fun {
                                EnvSlot::Val {
                                    val: Value::Erased, ..
                                } => return Ok(EnvSlot::val(Value::Erased)),
                                EnvSlot::Val { ref val, .. } => {
                                    return Err(EvalError::TypeError(format!(
                                        "cannot apply non-callable value {val}"
                                    )));
                                }
                                EnvSlot::PartialBuiltin {
                                    builtin,
                                    args: ref prev_arc,
                                } => {
                                    let Some((arity, erased_mask)) = builtin_spec(builtin) else {
                                        return Err(EvalError::UnknownSlot(format!("{builtin:?}")));
                                    };
                                    if prev_arc.len() >= 16 {
                                        self.charge_steps(prev_arc.len() / 16)?;
                                    }
                                    let rem = arg_ids.len() - idx;
                                    let take = rem.min(arity.saturating_sub(prev_arc.len()));
                                    let mut prev = Vec::with_capacity(prev_arc.len() + take);
                                    prev.extend(prev_arc.iter().cloned());
                                    for j in 0..take {
                                        let pos = prev.len();
                                        let aid = arg_ids[idx + j];
                                        if aid == IrId::ERASED
                                            || (pos < 32 && (erased_mask & (1u32 << pos)) != 0)
                                        {
                                            prev.push(BuiltinArg::Slot(EnvSlot::val(
                                                Value::Erased,
                                            )));
                                        } else if builtin == BuiltinId::ParPair
                                            || builtin == BuiltinId::ParPairLin
                                        {
                                            let slice = &env[frame_base..];
                                            let (free, scanned) = ir_free_vars(&unit.arena, aid);
                                            if scanned >= 16 {
                                                self.charge_steps(scanned / 16)?;
                                            }
                                            let mut pruned = Vec::with_capacity(slice.len());
                                            for (i, slot) in slice.iter().enumerate() {
                                                let db = slice.len() - 1 - i;
                                                if free.contains(&db) {
                                                    pruned.push(slot.clone());
                                                } else {
                                                    pruned.push(EnvSlot::val(Value::Erased));
                                                }
                                            }
                                            if slice.len() >= 16 {
                                                self.charge_steps(slice.len() / 16)?;
                                            }
                                            prev.push(BuiltinArg::Thunk {
                                                unit: Arc::clone(&unit),
                                                node: aid,
                                                env: Arc::from(pruned),
                                            });
                                        } else {
                                            let s = self.eval_sub_slot(
                                                &unit, aid, env, frame_base, depth, task_live,
                                            )?;
                                            prev.push(BuiltinArg::Slot(s));
                                        }
                                    }
                                    idx += take;
                                    if prev.len() < arity {
                                        return Ok(EnvSlot::PartialBuiltin {
                                            builtin,
                                            args: Arc::from(prev),
                                        });
                                    }
                                    cur_fun = self.eval_builtin_saturated(
                                        builtin,
                                        prev,
                                        depth + 1,
                                        task_live,
                                    )?;
                                }
                                EnvSlot::Closure {
                                    unit: ref c_unit_ref,
                                    node: c_node,
                                    env: ref c_env_ref,
                                    applied: ref app_arc,
                                } => {
                                    let c_unit = Arc::clone(c_unit_ref);
                                    let c_env = Arc::clone(c_env_ref);
                                    let (params_range, c_body, is_rec) = match c_unit
                                        .arena
                                        .node(c_node)
                                    {
                                        IrNode::Lam { params, body } => (params, body, false),
                                        IrNode::Rec { params, body } => (params, body, true),
                                        other => {
                                            return Err(EvalError::TypeError(format!(
                                                "closure pointed to non-callable IR node {other:?}"
                                            )));
                                        }
                                    };
                                    let params = c_unit.arena.own_slice(params_range);
                                    if app_arc.len() >= 16 {
                                        self.charge_steps(app_arc.len() / 16)?;
                                    }
                                    let need = params.len().saturating_sub(app_arc.len());
                                    let rem = arg_ids.len() - idx;
                                    let take = rem.min(need);
                                    let mut applied = Vec::with_capacity(app_arc.len() + take);
                                    applied.extend(app_arc.iter().cloned());
                                    for j in 0..take {
                                        let p_own = params[applied.len()];
                                        let aid = arg_ids[idx + j];
                                        if p_own == IrOwn::Erased || aid == IrId::ERASED {
                                            applied.push(EnvSlot::val(Value::Erased));
                                        } else {
                                            let s = self.eval_sub_slot(
                                                &unit, aid, env, frame_base, depth, task_live,
                                            )?;
                                            applied.push(s.with_own(p_own));
                                        }
                                    }
                                    idx += take;
                                    if applied.len() < params.len() {
                                        return Ok(EnvSlot::Closure {
                                            unit: c_unit,
                                            node: c_node,
                                            env: c_env,
                                            applied: Arc::from(applied),
                                        });
                                    }
                                    let final_call = idx == arg_ids.len();
                                    if final_call && is_tail && can_tco {
                                        // TRUE `O(1)`-STACK TRAMPOLINE TAIL-CALL!
                                        if c_env.len() >= 16 {
                                            self.charge_steps(c_env.len() / 16)?;
                                        }
                                        env.truncate(frame_base);
                                        env.extend_from_slice(&c_env);
                                        if is_rec {
                                            env.push(EnvSlot::Closure {
                                                unit: Arc::clone(&c_unit),
                                                node: c_node,
                                                env: Arc::clone(&c_env),
                                                applied: Arc::from([]),
                                            });
                                        }
                                        for (&p_own, slot) in params.iter().zip(applied) {
                                            if p_own != IrOwn::Erased {
                                                env.push(slot.with_own(p_own));
                                            }
                                        }
                                        unit = c_unit;
                                        node = c_body;
                                        continue 'trampoline;
                                    }
                                    if c_env.len() >= 16 {
                                        self.charge_steps(c_env.len() / 16)?;
                                    }
                                    let callee_base = env.len();
                                    env.extend_from_slice(&c_env);
                                    if is_rec {
                                        env.push(EnvSlot::Closure {
                                            unit: Arc::clone(&c_unit),
                                            node: c_node,
                                            env: Arc::clone(&c_env),
                                            applied: Arc::from([]),
                                        });
                                    }
                                    for (&p_own, slot) in params.iter().zip(applied) {
                                        if p_own != IrOwn::Erased {
                                            env.push(slot.with_own(p_own));
                                        }
                                    }
                                    cur_fun = self.eval_trampoline(
                                        c_unit,
                                        c_body,
                                        env,
                                        callee_base,
                                        true,
                                        depth + 1,
                                        task_live,
                                    )?;
                                }
                            }
                        }
                        return Ok(cur_fun);
                    }
                }
            }
        })();
        env.truncate(restore_len);
        res
    }

    /// Construct a first-order `Value::Lazy(LazyHandle)` capturing ONLY referenced runtime locals.
    fn build_lazy_handle(
        &self,
        unit: &Arc<CompiledIr>,
        body: IrId,
        frame: &[EnvSlot],
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let (free_vars, scanned) = ir_free_vars(&unit.arena, body);
        if scanned >= 8 {
            self.charge_steps(scanned / 8)?;
        }
        let env_data = if free_vars.is_empty() || frame.is_empty() {
            Vec::new()
        } else {
            if frame.len() >= 8 {
                self.charge_steps(frame.len() / 8)?;
            }
            let mut data = Vec::with_capacity(frame.len());
            for (pos, slot) in frame.iter().enumerate() {
                let db_idx = frame.len() - 1 - pos;
                if free_vars.contains(&db_idx) {
                    match slot {
                        EnvSlot::Val { val, .. } => data.push(val.clone()),
                        EnvSlot::Closure { .. } | EnvSlot::PartialBuiltin { .. } => {
                            return Err(EvalError::FirstClassFunctionEscaped);
                        }
                    }
                } else {
                    data.push(Value::Erased);
                }
            }
            data
        };
        let body_hash = {
            if let Some(&cached) = unit
                .lazy_hashes
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&body)
            {
                cached
            } else {
                let d = self.hash_ir_subgraph(unit, body)?;
                unit.lazy_hashes
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(body, d);
                d
            }
        };
        self.arena.alloc_symbolic(task_live, 1);
        Ok(Value::lazy(LazyHandle {
            root_spec: None,
            slot: None,
            expr: Term::UnitVal,
            ir: Some(LazyIrPayload {
                unit: Arc::clone(unit),
                root: body,
                body_hash,
            }),
            env_data,
        }))
    }

    fn force_builtin_arg(
        self: &Arc<Self>,
        arg: BuiltinArg,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        match arg {
            BuiltinArg::Slot(s) => Ok(s),
            BuiltinArg::Thunk { unit, node, env } => {
                let mut frame = self.clone_env_metered(&env)?;
                self.eval_trampoline(unit, node, &mut frame, 0, true, depth + 1, task_live)
            }
        }
    }

    fn force_builtin_val(
        self: &Arc<Self>,
        arg: BuiltinArg,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.force_builtin_arg(arg, depth, task_live)?.into_value()
    }

    /// Apply concrete `EnvSlot` arguments to a second-class callable `sc`, returning the
    /// resulting `EnvSlot` directly (preserving partial applications / curried closures for
    /// `BuiltinId::QuotLift`, `R1H-HA-01` / `R1H-HB-03`).
    fn apply_sc_to_slot(
        self: &Arc<Self>,
        sc: &EnvSlot,
        args: Vec<EnvSlot>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        // `R2V-S3-02`: enforce `MAX_EVAL_DEPTH` across `apply_sc_to_slot <-> eval_builtin_saturated`
        // (e.g., nested `QuotLift` chains cannot overflow the native Rust stack!).
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let mut cur_fun = sc.clone();
        let mut pending: VecDeque<EnvSlot> = args.into();
        while !pending.is_empty() {
            match cur_fun {
                EnvSlot::Val {
                    val: Value::Erased, ..
                } => {
                    self.charge_steps(1)?;
                    return Ok(EnvSlot::val(Value::Erased));
                }
                EnvSlot::Val { ref val, .. } => {
                    return Err(EvalError::TypeError(format!(
                        "cannot invoke non-callable value {val}"
                    )));
                }
                EnvSlot::PartialBuiltin {
                    builtin,
                    args: ref prev_arc,
                } => {
                    let Some((arity, _)) = builtin_spec(builtin) else {
                        return Err(EvalError::UnknownSlot(format!("{builtin:?}")));
                    };
                    if prev_arc.len() >= 16 {
                        self.charge_steps(prev_arc.len() / 16)?;
                    }
                    let mut prev = Vec::with_capacity(arity.min(prev_arc.len() + pending.len()));
                    prev.extend(prev_arc.iter().cloned());
                    while prev.len() < arity {
                        let Some(a) = pending.pop_front() else {
                            return Ok(EnvSlot::PartialBuiltin {
                                builtin,
                                args: Arc::from(prev),
                            });
                        };
                        prev.push(BuiltinArg::Slot(a));
                    }
                    cur_fun = self.eval_builtin_saturated(builtin, prev, depth + 1, task_live)?;
                }
                EnvSlot::Closure {
                    unit: ref c_unit_ref,
                    node: c_node,
                    env: ref c_env_ref,
                    applied: ref app_arc,
                } => {
                    let c_unit = Arc::clone(c_unit_ref);
                    let c_env = Arc::clone(c_env_ref);
                    let (params_range, c_body, is_rec) = match c_unit.arena.node(c_node) {
                        IrNode::Lam { params, body } => (params, body, false),
                        IrNode::Rec { params, body } => (params, body, true),
                        other => {
                            return Err(EvalError::TypeError(format!(
                                "closure pointed to non-callable IR node {other:?}"
                            )));
                        }
                    };
                    let params = c_unit.arena.own_slice(params_range);
                    if app_arc.len() >= 16 {
                        self.charge_steps(app_arc.len() / 16)?;
                    }
                    let mut applied =
                        Vec::with_capacity(params.len().min(app_arc.len() + pending.len()));
                    applied.extend(app_arc.iter().cloned());
                    while applied.len() < params.len() {
                        let Some(a) = pending.pop_front() else {
                            return Ok(EnvSlot::Closure {
                                unit: c_unit,
                                node: c_node,
                                env: c_env,
                                applied: Arc::from(applied),
                            });
                        };
                        applied.push(a);
                    }
                    if c_env.len() >= 16 {
                        self.charge_steps(c_env.len() / 16)?;
                    }
                    let mut frame = Vec::with_capacity(c_env.len() + params.len() + 1);
                    frame.extend_from_slice(&c_env);
                    if is_rec {
                        frame.push(EnvSlot::Closure {
                            unit: Arc::clone(&c_unit),
                            node: c_node,
                            env: Arc::clone(&c_env),
                            applied: Arc::from([]),
                        });
                    }
                    for (&p_own, slot) in params.iter().zip(applied) {
                        if p_own != IrOwn::Erased {
                            frame.push(slot.with_own(p_own));
                        }
                    }
                    cur_fun = self.eval_trampoline(
                        c_unit,
                        c_body,
                        &mut frame,
                        0,
                        true,
                        depth + 1,
                        task_live,
                    )?;
                }
            }
        }
        Ok(cur_fun)
    }

    /// Invoke a second-class callable `sc` with concrete `EnvSlot` arguments, expecting a value.
    fn invoke_sc_slots(
        self: &Arc<Self>,
        sc: &EnvSlot,
        args: Vec<EnvSlot>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.apply_sc_to_slot(sc, args, depth, task_live)?
            .into_value()
    }

    fn invoke_sc(
        self: &Arc<Self>,
        sc: &EnvSlot,
        vals: Vec<Value>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        self.invoke_sc_slots(
            sc,
            vals.into_iter().map(EnvSlot::val).collect(),
            depth,
            task_live,
        )
    }

    /// Execute one saturated runtime builtin intrinsic.
    fn eval_builtin_saturated(
        self: &Arc<Self>,
        builtin: BuiltinId,
        args: Vec<BuiltinArg>,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<EnvSlot, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        self.charge_steps(1)?;
        let mut it = args.into_iter();
        let val = match builtin {
            BuiltinId::ArrayTabulate => {
                let _t = it.next().unwrap();
                let n_u64 = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_tabulate n must be U64".into()))?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let vals = self.parallel_tabulate(n, &sc, depth + 1, task_live)?;
                Value::Array(Arc::new(ArrayBuf::from_values(vals)))
            }
            BuiltinId::ArrayMap => {
                let (_a, _b, _n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let Some(buf) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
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
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_get expected Array".into()));
                };
                let idx = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_get idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                buf.get(idx)
                    .ok_or_else(|| EvalError::PrimOpError(format!("index {idx} out of bounds")))?
            }
            BuiltinId::ArraySet => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let Some(mut arc_buf) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_set expected Array".into()));
                };
                let idx = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("array_set idx must be U64".into()))?;
                let idx = usize::try_from(idx)
                    .map_err(|_| EvalError::PrimOpError(format!("index {idx} out of bounds")))?;
                let val = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
                if Arc::strong_count(&arc_buf) > 1 {
                    let cow_cost = arc_buf.cow_clone_step_cost();
                    if cow_cost > 0 {
                        self.charge_steps(cow_cost)?;
                    }
                }
                let arr_len = arc_buf.len();
                let dst_buf = Arc::make_mut(&mut arc_buf);
                if let Err(val_back) = dst_buf
                    .try_set_in_place_no_promote(idx, val)
                    .map_err(EvalError::PrimOpError)?
                {
                    // `R1V-S3-05` & `R2V-S3-06`: meter `Flat -> Generic` promotion scaled by
                    // `flat_logical_nodes()` BEFORE allocating `Vec<Value>`!
                    let promo_nodes = arr_len.saturating_mul(dst_buf.flat_logical_nodes());
                    self.charge_steps((promo_nodes / 8).max(1))?;
                    self.arena.alloc_symbolic(task_live, promo_nodes);
                    dst_buf
                        .set_in_place(idx, val_back)
                        .map_err(EvalError::PrimOpError)?;
                }
                Value::Array(arc_buf)
            }
            BuiltinId::ArrayReduce => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let empty = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let Some(buf) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError("array_reduce expected Array".into()));
                };
                self.parallel_reduce(&buf, empty, &sc, depth + 1, task_live)?
            }
            BuiltinId::ArrayScan => {
                let (_t, _n) = (it.next().unwrap(), it.next().unwrap());
                let empty = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let Some(buf) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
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
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_array()
                else {
                    return Err(EvalError::TypeError(
                        "array_u32_to_bytes_le expected Array".into(),
                    ));
                };
                let byte_len = buf.len().saturating_mul(4);
                self.charge_steps(byte_len / 64)?;
                let u32_layout = crate::value::FlatLayout::Int(IntKind::U32);
                let bytes = if let Some(raw) = buf.as_flat_bytes(&u32_layout) {
                    raw.to_vec()
                } else {
                    let mut out = Vec::with_capacity(byte_len);
                    for i in 0..buf.len() {
                        let Value::Int(IntKind::U32, x) = buf.get(i).unwrap() else {
                            return Err(EvalError::TypeError("expected U32 element".into()));
                        };
                        out.extend_from_slice(&(x as u32).to_le_bytes());
                    }
                    out
                };
                Value::bytes(bytes)
            }
            BuiltinId::ForRange | BuiltinId::ForRangeLin => {
                let is_lin = builtin == BuiltinId::ForRangeLin;
                let _s = it.next().unwrap();
                let n = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("for_range n must be U64".into()))?;
                let base_mark = *task_live;
                let mut state = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let mut last_live_nodes = 0usize;
                let mut allocs_since_swap = 0usize;
                for i in 0..n {
                    self.charge_steps(1)?;
                    let live_before = *task_live;
                    state = self.invoke_sc_slots(
                        &sc,
                        vec![
                            EnvSlot::val(Value::Int(IntKind::U64, i)),
                            EnvSlot::Val {
                                val: state,
                                linear: is_lin,
                            },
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
                state
            }
            BuiltinId::IterateUntil => {
                let _s = it.next().unwrap();
                let max_iters = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| EvalError::TypeError("iterate_until max must be U64".into()))?;
                let base_mark = *task_live;
                let mut state = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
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
            BuiltinId::ParPair | BuiltinId::ParPairLin => {
                let (_a, _b) = (it.next().unwrap(), it.next().unwrap());
                let pa = it.next().unwrap();
                let pb = it.next().unwrap();
                let (order, yield_skew) = plan_branch_order(2);
                let reversed = order.first().copied() == Some(1);
                let guard = self.acquire_worker_slots(1);
                let (va, vb) = if guard.reserved > 0 {
                    let me_a = Arc::clone(self);
                    let me_b = Arc::clone(self);
                    let (ra, w_live, rb) = thread::scope(|s| {
                        if reversed {
                            let hb = s.spawn(move || {
                                let mut wl = 0usize;
                                let r = me_b.force_builtin_val(pb, depth + 1, &mut wl);
                                (r, wl)
                            });
                            for _ in 0..yield_skew {
                                thread::yield_now();
                            }
                            let ra = me_a.force_builtin_val(pa, depth + 1, task_live);
                            let (rb, wl) = hb.join().map_err(|_| {
                                EvalError::PrimOpError("par_pair worker panicked".into())
                            })?;
                            Ok::<_, EvalError>((ra, wl, rb))
                        } else {
                            let ha = s.spawn(move || {
                                let mut wl = 0usize;
                                let r = me_a.force_builtin_val(pa, depth + 1, &mut wl);
                                (r, wl)
                            });
                            for _ in 0..yield_skew {
                                thread::yield_now();
                            }
                            let rb = me_b.force_builtin_val(pb, depth + 1, task_live);
                            let (ra, wl) = ha.join().map_err(|_| {
                                EvalError::PrimOpError("par_pair worker panicked".into())
                            })?;
                            Ok::<_, EvalError>((ra, wl, rb))
                        }
                    })?;
                    *task_live = task_live.saturating_add(w_live);
                    (ra?, rb?)
                } else if reversed {
                    let vb = self.force_builtin_val(pb, depth + 1, task_live)?;
                    let va = self.force_builtin_val(pa, depth + 1, task_live)?;
                    (va, vb)
                } else {
                    (
                        self.force_builtin_val(pa, depth + 1, task_live)?,
                        self.force_builtin_val(pb, depth + 1, task_live)?,
                    )
                };
                self.arena.alloc_symbolic(task_live, 1);
                Value::pair(va, vb)
            }
            BuiltinId::DirInsertBlob => {
                let Some(mut dir_arc) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_blob expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.force_builtin_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_blob expected Str",
                )?;
                let Some(bytes_arc) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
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
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError("dir_insert_dir expected Dir".into()));
                };
                let entry_name = self.take_str_metered(
                    self.force_builtin_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_dir expected Str",
                )?;
                let Some(sub_arc) = self
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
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
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .into_dir_arc()
                else {
                    return Err(EvalError::TypeError(
                        "dir_insert_lazy_blob expected Dir".into(),
                    ));
                };
                let entry_name = self.take_str_metered(
                    self.force_builtin_val(it.next().unwrap(), depth, task_live)?,
                    "dir_insert_lazy_blob expected Str",
                )?;
                let lazy_v = self.force_builtin_val(it.next().unwrap(), depth, task_live)?;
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
                    .force_builtin_val(it.next().unwrap(), depth, task_live)?
                    .as_u64()
                    .ok_or_else(|| {
                        EvalError::TypeError("dir_tabulate_lazy n must be U64".into())
                    })?;
                let n = usize::try_from(n_u64)
                    .map_err(|_| EvalError::StepBudgetExhausted(self.config.max_steps))?;
                let sc = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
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
                return self.force_builtin_arg(it.next().unwrap(), depth, task_live);
            }
            BuiltinId::Quot => return Ok(EnvSlot::val(Value::Erased)),
            BuiltinId::QuotMk => {
                let _ = it.next().unwrap();
                let _ = it.next().unwrap();
                return self.force_builtin_arg(it.next().unwrap(), depth, task_live);
            }
            BuiltinId::QuotLift => {
                for _ in 0..3 {
                    let _ = it.next().unwrap();
                }
                let f_slot = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                let _ = it.next().unwrap();
                let q_slot = self.force_builtin_arg(it.next().unwrap(), depth, task_live)?;
                return self.apply_sc_to_slot(&f_slot, vec![q_slot], depth + 1, task_live);
            }
            b if is_erased_proof_builtin(b) => return Ok(EnvSlot::val(Value::Erased)),
            _ => return Err(EvalError::UnknownSlot(format!("{builtin:?}"))),
        };
        Ok(EnvSlot::val(val))
    }

    fn parallel_tabulate(
        self: &Arc<Self>,
        n: usize,
        sc: &EnvSlot,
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
        let ranges = plan_chunk_ranges(n, workers);
        let (order, yield_skew) = plan_branch_order(ranges.len());
        type ChunkVecResult = (Result<Vec<Value>, EvalError>, usize);
        let mut ordered_parts: Vec<Option<ChunkVecResult>> =
            (0..ranges.len()).map(|_| None).collect();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(order.len());
            for (rank, &ci) in order.iter().enumerate() {
                let (start, end) = ranges[ci];
                let me = Arc::clone(self);
                let skew = yield_skew.saturating_mul(rank);
                handles.push((
                    ci,
                    s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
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
                    }),
                ));
            }
            for (ci, h) in handles {
                ordered_parts[ci] = Some(h.join().unwrap_or_else(|_| {
                    (
                        Err(EvalError::PrimOpError("tabulate worker panicked".into())),
                        0,
                    )
                }));
            }
        });
        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> =
            ordered_parts.into_iter().map(Option::unwrap).collect();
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
        sc: &EnvSlot,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Vec<Value>, EvalError> {
        let n = buf.len();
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
                out.push(self.invoke_sc(sc, vec![buf.get(i).unwrap()], depth, task_live)?);
            }
            return Ok(out);
        }
        let ranges = plan_chunk_ranges(n, workers);
        let (order, yield_skew) = plan_branch_order(ranges.len());
        type ChunkVecResult = (Result<Vec<Value>, EvalError>, usize);
        let mut ordered_parts: Vec<Option<ChunkVecResult>> =
            (0..ranges.len()).map(|_| None).collect();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(order.len());
            for (rank, &ci) in order.iter().enumerate() {
                let (start, end) = ranges[ci];
                let me = Arc::clone(self);
                let skew = yield_skew.saturating_mul(rank);
                handles.push((
                    ci,
                    s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
                        let mut wl = 0usize;
                        let mut local = Vec::with_capacity((end - start).min(4096));
                        for i in start..end {
                            match me.invoke_sc(sc, vec![buf.get(i).unwrap()], depth, &mut wl) {
                                Ok(v) => local.push(v),
                                Err(e) => return (Err(e), wl),
                            }
                        }
                        (Ok(local), wl)
                    }),
                ));
            }
            for (ci, h) in handles {
                ordered_parts[ci] = Some(h.join().unwrap_or_else(|_| {
                    (Err(EvalError::PrimOpError("map worker panicked".into())), 0)
                }));
            }
        });
        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> =
            ordered_parts.into_iter().map(Option::unwrap).collect();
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
        sc: &EnvSlot,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok(empty);
        }
        let remaining_steps = self
            .config
            .max_steps
            .saturating_sub(self.steps.load(Ordering::Relaxed));
        if n.saturating_sub(1) > remaining_steps {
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
            let mut acc = buf.get(0).unwrap();
            for i in 1..n {
                acc = self.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, task_live)?;
            }
            return Ok(acc);
        }
        let ranges = plan_chunk_ranges(n, workers);
        let (order, yield_skew) = plan_branch_order(ranges.len());
        let mut ordered_partials: Vec<Option<(Result<Value, EvalError>, usize)>> =
            (0..ranges.len()).map(|_| None).collect();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(order.len());
            for (rank, &ci) in order.iter().enumerate() {
                let (start, end) = ranges[ci];
                let me = Arc::clone(self);
                let skew = yield_skew.saturating_mul(rank);
                handles.push((
                    ci,
                    s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
                        let mut wl = 0usize;
                        let mut acc = buf.get(start).unwrap();
                        for i in (start + 1)..end {
                            match me.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, &mut wl) {
                                Ok(v) => acc = v,
                                Err(e) => return (Err(e), wl),
                            }
                        }
                        (Ok(acc), wl)
                    }),
                ));
            }
            for (ci, h) in handles {
                ordered_partials[ci] = Some(h.join().unwrap_or_else(|_| {
                    (
                        Err(EvalError::PrimOpError("reduce worker panicked".into())),
                        0,
                    )
                }));
            }
        });
        let partials: Vec<(Result<Value, EvalError>, usize)> =
            ordered_partials.into_iter().map(Option::unwrap).collect();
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
        sc: &EnvSlot,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(Vec<Value>, Value), EvalError> {
        let n = buf.len();
        if n == 0 {
            return Ok((Vec::new(), empty));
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
            let mut prefixes = Vec::with_capacity(n.min(4096));
            let mut acc = empty;
            for i in 0..n {
                prefixes.push(acc.clone());
                acc = self.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, task_live)?;
            }
            return Ok((prefixes, acc));
        }

        let ranges = plan_chunk_ranges(n, workers);
        let (order, yield_skew) = plan_branch_order(ranges.len());
        let mut ordered_sums: Vec<Option<(Result<Value, EvalError>, usize)>> =
            (0..ranges.len()).map(|_| None).collect();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(order.len());
            for (rank, &ci) in order.iter().enumerate() {
                let (start, end) = ranges[ci];
                let me = Arc::clone(self);
                let skew = yield_skew.saturating_mul(rank);
                handles.push((
                    ci,
                    s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
                        let mut wl = 0usize;
                        let mut acc = buf.get(start).unwrap();
                        for i in (start + 1)..end {
                            match me.invoke_sc(sc, vec![acc, buf.get(i).unwrap()], depth, &mut wl) {
                                Ok(v) => acc = v,
                                Err(e) => return (Err(e), wl),
                            }
                        }
                        (Ok(acc), wl)
                    }),
                ));
            }
            for (ci, h) in handles {
                ordered_sums[ci] = Some(h.join().unwrap_or_else(|_| {
                    (Err(EvalError::PrimOpError("scan pass1 panicked".into())), 0)
                }));
            }
        });
        let chunk_sums: Vec<(Result<Value, EvalError>, usize)> =
            ordered_sums.into_iter().map(Option::unwrap).collect();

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

        let mut offset_slots: Vec<Option<Value>> = chunk_offsets.into_iter().map(Some).collect();
        type ChunkVecResult = (Result<Vec<Value>, EvalError>, usize);
        let mut ordered_parts: Vec<Option<ChunkVecResult>> =
            (0..ranges.len()).map(|_| None).collect();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(order.len());
            for (rank, &ci) in order.iter().enumerate() {
                let (start, end) = ranges[ci];
                let offset = offset_slots[ci].take().unwrap();
                let me = Arc::clone(self);
                let skew = yield_skew.saturating_mul(rank);
                handles.push((
                    ci,
                    s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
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
                    }),
                ));
            }
            for (ci, h) in handles {
                ordered_parts[ci] = Some(h.join().unwrap_or_else(|_| {
                    (Err(EvalError::PrimOpError("scan pass2 panicked".into())), 0)
                }));
            }
        });
        let parts: Vec<(Result<Vec<Value>, EvalError>, usize)> =
            ordered_parts.into_iter().map(Option::unwrap).collect();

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

    /// Execute one statically inferred opportunistic parallel wave (`IrNode::ParState`):
    /// 1. Destructively project the incoming state into per-branch placeholder states
    ///    (`Value::Erased` in untouched fields — zero `Arc` sharing of exclusive unique fields —
    ///    and confluent identity `empty` in non-first confluent fields).
    /// 2. Execute all branches via `std::thread::scope` (or sequentially under `threads == 1`).
    /// 3. Deterministically stitch the joined state left-to-right (`KeepInput`, `TakeBranch`,
    ///    `ConfluentFold`, `ArrayDisjointMerge`, `StitchCtor`) and return `(merged_state, side_rets)`.
    #[allow(clippy::type_complexity)]
    fn eval_par_state(
        self: &Arc<Self>,
        unit: &Arc<CompiledIr>,
        plan_id: u32,
        env: &mut Vec<EnvSlot>,
        frame_base: usize,
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(Value, Vec<Value>, IrOwn, Vec<IrOwn>, IrId), EvalError> {
        let plan = unit.arena.par_plan(plan_id).clone();
        let state_in = self.eval_sub_val(unit, plan.state_in, env, frame_base, depth, task_live)?;

        // Evaluate confluent identity elements once before branching.
        let mut empties = Vec::with_capacity(plan.empty_slots.len());
        for &esid in &plan.empty_slots {
            let ev = self
                .eval_unit_slot_or_layer(unit, unit.arena.string(esid), None, depth + 1, task_live)?
                .into_value()?;
            empties.push(ev);
        }

        let proj_refs: Vec<&ProjPlan> = plan.branches.iter().map(|b| &b.input_proj).collect();
        let (preserved, branch_states) = project_all_branches(
            &unit.arena,
            state_in,
            &proj_refs,
            &empties,
            &plan.join,
            depth,
        )?;

        // Build pruned worker environments (`[pruned_outer..., projected_state]`).
        let outer_slice = &env[frame_base..];
        let outer_len = outer_slice.len();
        let mut tasks: Vec<(IrId, Vec<EnvSlot>, StateRetShape)> =
            Vec::with_capacity(plan.branches.len());
        for (br, br_state) in plan.branches.iter().zip(branch_states) {
            let mut br_env = vec![EnvSlot::val(Value::Erased); outer_len];
            for &db in &br.free_outer_vars {
                if let Ok(pos) = db_pos(outer_len, db as usize) {
                    br_env[pos] = outer_slice[pos].clone();
                }
            }
            if outer_len >= 16 {
                self.charge_steps(outer_len / 16)?;
            }
            br_env.push(EnvSlot::Val {
                val: br_state,
                linear: br.branch_state_own == IrOwn::Move,
            });
            tasks.push((br.expr, br_env, br.ret_shape));
        }

        let k = tasks.len();
        let (order, yield_skew) = plan_branch_order(k);
        let mut task_slots: Vec<Option<(IrId, Vec<EnvSlot>, StateRetShape)>> =
            tasks.into_iter().map(Some).collect();
        let guard = self.acquire_worker_slots(k.saturating_sub(1));
        let mut ordered_res: Vec<Option<Result<Value, EvalError>>> = (0..k).map(|_| None).collect();
        if guard.reserved > 0 && k >= 2 {
            // `R1V-S3-06`: partition `order` into at most `guard.reserved + 1` worker chunks
            // so we NEVER spawn more than `guard.reserved` OS threads even when `k >> threads`!
            let chunks = plan_chunk_ranges(k, (guard.reserved + 1).min(k));
            let mut local_chunk = Vec::new();
            let mut spawned_chunks = Vec::with_capacity(chunks.len().saturating_sub(1));
            for (ci, (start, end)) in chunks.into_iter().enumerate() {
                let mut batch = Vec::with_capacity(end - start);
                for &bi in &order[start..end] {
                    let (expr, br_env, _) = task_slots[bi].take().unwrap();
                    batch.push((bi, expr, br_env));
                }
                if ci == 0 {
                    local_chunk = batch;
                } else {
                    spawned_chunks.push((ci, batch));
                }
            }
            let (local_res, rest_res) = thread::scope(|s| {
                let mut handles = Vec::with_capacity(spawned_chunks.len());
                for (rank, batch) in spawned_chunks {
                    let me = Arc::clone(self);
                    let u = Arc::clone(unit);
                    let skew = yield_skew.saturating_mul(rank);
                    handles.push(s.spawn(move || {
                        for _ in 0..skew {
                            thread::yield_now();
                        }
                        let mut wl = 0usize;
                        let mut out = Vec::with_capacity(batch.len());
                        for (bi, expr, mut br_env) in batch {
                            let r = me
                                .eval_trampoline(
                                    Arc::clone(&u),
                                    expr,
                                    &mut br_env,
                                    0,
                                    true,
                                    depth + 1,
                                    &mut wl,
                                )
                                .and_then(EnvSlot::into_value);
                            out.push((bi, r));
                        }
                        (out, wl)
                    }));
                }
                let mut local_out = Vec::with_capacity(local_chunk.len());
                for (bi, expr, mut br_env) in local_chunk {
                    let r = self
                        .eval_trampoline(
                            Arc::clone(unit),
                            expr,
                            &mut br_env,
                            0,
                            true,
                            depth + 1,
                            task_live,
                        )
                        .and_then(EnvSlot::into_value);
                    local_out.push((bi, r));
                }
                let mut rest_out = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok((batch_out, wl)) => rest_out.push((batch_out, wl)),
                        Err(_) => {
                            return (
                                local_out,
                                Err(EvalError::PrimOpError("par_state worker panicked".into())),
                            );
                        }
                    }
                }
                (local_out, Ok(rest_out))
            });
            let rest_res = rest_res?;
            for (bi, r) in local_res {
                ordered_res[bi] = Some(r);
            }
            for (batch_out, wl) in rest_res {
                *task_live = task_live.saturating_add(wl);
                for (bi, r) in batch_out {
                    ordered_res[bi] = Some(r);
                }
            }
        } else {
            for &bi in &order {
                let (expr, mut br_env, _) = task_slots[bi].take().unwrap();
                let r = self
                    .eval_trampoline(
                        Arc::clone(unit),
                        expr,
                        &mut br_env,
                        0,
                        true,
                        depth + 1,
                        task_live,
                    )
                    .and_then(EnvSlot::into_value);
                ordered_res[bi] = Some(r);
            }
        }
        let mut raw_results = Vec::with_capacity(k);
        for slot in ordered_res {
            raw_results.push(slot.unwrap()?);
        }

        let mut branch_states_out: Vec<Option<Value>> = Vec::with_capacity(k);
        let mut side_rets: Vec<Value> = Vec::with_capacity(plan.side_owns.len());
        for (val, br) in raw_results.into_iter().zip(plan.branches.iter()) {
            match br.ret_shape {
                StateRetShape::Direct => branch_states_out.push(Some(val)),
                StateRetShape::PairFst => {
                    let Some((st, side)) = val.into_pair() else {
                        return Err(EvalError::TypeError(
                            "ParState PairFst branch did not return Pair".into(),
                        ));
                    };
                    branch_states_out.push(Some(st));
                    side_rets.push(side);
                }
                StateRetShape::PairFstErased => {
                    let Some((st, _)) = val.into_pair() else {
                        return Err(EvalError::TypeError(
                            "ParState PairFstErased branch did not return Pair".into(),
                        ));
                    };
                    branch_states_out.push(Some(st));
                }
            }
        }

        let merged = self.stitch_joined_state(
            unit,
            &plan.join,
            preserved,
            &mut branch_states_out,
            &env[frame_base..],
            depth + 1,
            task_live,
        )?;
        Ok((merged, side_rets, plan.state_own, plan.side_owns, plan.cont))
    }

    #[allow(clippy::too_many_arguments)]
    fn stitch_joined_state(
        self: &Arc<Self>,
        unit: &Arc<CompiledIr>,
        join: &JoinPlan,
        preserved: Option<Value>,
        branch_outs: &mut [Option<Value>],
        outer_env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<Value, EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let take_branch = |outs: &mut [Option<Value>],
                           bi: usize,
                           ctx: &str|
         -> Result<Option<Value>, EvalError> {
            outs.get_mut(bi).map(Option::take).ok_or_else(|| {
                EvalError::TypeError(format!(
                    "{ctx}: branch index {bi} out of bounds (len={})",
                    outs.len()
                ))
            })
        };
        match join {
            JoinPlan::KeepInput => Ok(preserved.unwrap_or(Value::Erased)),
            JoinPlan::TakeBranch(bi) => {
                Ok(take_branch(branch_outs, *bi, "TakeBranch")?.unwrap_or(Value::Erased))
            }
            JoinPlan::ConfluentFold { op_slot, branches } => {
                let op_fn = self.eval_unit_slot_or_layer(
                    unit,
                    unit.arena.string(*op_slot),
                    None,
                    depth,
                    task_live,
                )?;
                let mut iter = branches.iter();
                let first_bi = *iter
                    .next()
                    .ok_or_else(|| EvalError::TypeError("empty ConfluentFold join".into()))?;
                let mut acc =
                    take_branch(branch_outs, first_bi, "ConfluentFold")?.unwrap_or(Value::Erased);
                for &bi in iter {
                    let rhs =
                        take_branch(branch_outs, bi, "ConfluentFold")?.unwrap_or(Value::Erased);
                    acc = self.invoke_sc(&op_fn, vec![acc, rhs], depth + 1, task_live)?;
                }
                Ok(acc)
            }
            JoinPlan::ArrayDisjointMerge {
                base_branch,
                patches,
            } => {
                let base_v = take_branch(branch_outs, *base_branch, "ArrayDisjointMerge base")?
                    .ok_or_else(|| {
                        EvalError::TypeError("missing base branch in ArrayDisjointMerge".into())
                    })?;
                let Some(mut base_arc) = base_v.into_array() else {
                    return Err(EvalError::TypeError(
                        "ArrayDisjointMerge expected Array base".into(),
                    ));
                };
                if Arc::strong_count(&base_arc) > 1 {
                    let cow_cost = base_arc.cow_clone_step_cost();
                    if cow_cost > 0 {
                        self.charge_steps(cow_cost)?;
                    }
                }
                let dst_buf = Arc::make_mut(&mut base_arc);
                for (bi, spec) in patches {
                    let src_v = take_branch(branch_outs, *bi, "ArrayDisjointMerge patch")?
                        .ok_or_else(|| {
                            EvalError::TypeError(
                                "missing patch branch in ArrayDisjointMerge".into(),
                            )
                        })?;
                    let Some(src_arc) = src_v.into_array() else {
                        return Err(EvalError::TypeError(
                            "ArrayDisjointMerge expected Array patch".into(),
                        ));
                    };
                    self.apply_array_patch(
                        dst_buf,
                        &src_arc,
                        spec,
                        outer_env,
                        depth + 1,
                        task_live,
                    )?;
                }
                Ok(Value::Array(base_arc))
            }
            JoinPlan::StitchCtor {
                data,
                ctor_idx,
                fields,
            } => {
                let arity = fields.len();
                let expected_name = unit.arena.string(*data).as_ref();
                let expected_ctor = *ctor_idx as usize;
                let mut pres_fields: Vec<Option<Value>> = match preserved {
                    Some(v) if !v.is_erased() => {
                        let Some((dn, ci, fs)) = v.into_data() else {
                            return Err(EvalError::TypeError(
                                "StitchCtor preserved input expected Data".into(),
                            ));
                        };
                        if dn.as_str() != expected_name || ci != expected_ctor || fs.len() != arity
                        {
                            return Err(EvalError::TypeError(format!(
                                "StitchCtor preserved mismatch: got {dn}#{ci}({}), expected {expected_name}#{expected_ctor}({arity})",
                                fs.len()
                            )));
                        }
                        fs.into_iter().map(Some).collect()
                    }
                    _ => vec![None; arity],
                };
                let k = branch_outs.len();
                let mut br_fields: Vec<Vec<Option<Value>>> = vec![vec![None; k]; arity];
                for (bi, opt_v) in branch_outs.iter_mut().enumerate() {
                    if let Some(v) = opt_v.take()
                        && !v.is_erased()
                    {
                        let Some((dn, ci, fs)) = v.into_data() else {
                            return Err(EvalError::TypeError(
                                "StitchCtor branch output expected Data".into(),
                            ));
                        };
                        if dn.as_str() != expected_name || ci != expected_ctor || fs.len() != arity
                        {
                            return Err(EvalError::TypeError(format!(
                                "StitchCtor branch output mismatch: got {dn}#{ci}({}), expected {expected_name}#{expected_ctor}({arity})",
                                fs.len()
                            )));
                        }
                        for (fi, fv) in fs.into_iter().enumerate() {
                            br_fields[fi][bi] = Some(fv);
                        }
                    }
                }
                let mut out_fields = Vec::with_capacity(arity);
                for (fi, fjoin) in fields.iter().enumerate() {
                    let pf = pres_fields.get_mut(fi).and_then(Option::take);
                    out_fields.push(self.stitch_joined_state(
                        unit,
                        fjoin,
                        pf,
                        &mut br_fields[fi],
                        outer_env,
                        depth + 1,
                        task_live,
                    )?);
                }
                self.arena.alloc_symbolic(task_live, 1);
                Ok(Value::data(expected_name, expected_ctor, out_fields))
            }
        }
    }

    #[inline(never)]
    fn apply_array_patch(
        self: &Arc<Self>,
        dst: &mut ArrayBuf,
        src: &ArrayBuf,
        spec: &ArrayPatchSpec,
        outer_env: &[EnvSlot],
        depth: usize,
        task_live: &mut usize,
    ) -> Result<(), EvalError> {
        if depth >= MAX_EVAL_DEPTH {
            return Err(EvalError::StepBudgetExhausted(self.config.max_steps));
        }
        let len = dst.len();
        if src.len() != len {
            return Err(EvalError::TypeError(format!(
                "ArrayDisjointMerge length mismatch: {} vs {}",
                len,
                src.len()
            )));
        }
        match spec {
            ArrayPatchSpec::Range { lo, hi } => {
                let lo_u = eval_sym_bound(*lo, outer_env)?.min(len);
                let hi_u = eval_sym_bound(*hi, outer_env)?.min(len);
                if lo_u >= hi_u {
                    return Ok(());
                }
                let count = hi_u - lo_u;
                if let (ArrayBuf::Flat(ds), ArrayBuf::Flat(ss)) = (&mut *dst, src)
                    && ds.codec.canonical_layout().is_some()
                    && ds.codec.canonical_layout() == ss.codec.canonical_layout()
                {
                    let stride = ds.codec.stride();
                    let byte_len = count.saturating_mul(stride);
                    self.charge_steps((byte_len / 64).max(count / 64).max(1))?;
                    ds.data[lo_u * stride..hi_u * stride]
                        .copy_from_slice(&ss.data[lo_u * stride..hi_u * stride]);
                    return Ok(());
                }
                self.charge_steps(count.max(1))?;
                for i in lo_u..hi_u {
                    let v = src.get(i).ok_or_else(|| {
                        EvalError::PrimOpError(format!("ArrayDisjointMerge OOB read at {i}"))
                    })?;
                    if let Err(v_back) = dst
                        .try_set_in_place_no_promote(i, v)
                        .map_err(EvalError::PrimOpError)?
                    {
                        let promo_nodes = len.saturating_mul(dst.flat_logical_nodes());
                        self.charge_steps((promo_nodes / 8).max(1))?;
                        self.arena.alloc_symbolic(task_live, promo_nodes);
                        dst.set_in_place(i, v_back)
                            .map_err(EvalError::PrimOpError)?;
                    }
                }
                Ok(())
            }
            ArrayPatchSpec::Stride { stride, rem } => {
                if *stride == 0 {
                    return Err(EvalError::PrimOpError(
                        "ArrayDisjointMerge stride must be > 0".into(),
                    ));
                }
                let step = usize::try_from(*stride).unwrap_or(usize::MAX).max(1);
                let mut i = usize::try_from(*rem).unwrap_or(len);
                if i >= len {
                    return Ok(());
                }
                let count = 1 + (len - 1 - i) / step;
                if let (ArrayBuf::Flat(ds), ArrayBuf::Flat(ss)) = (&mut *dst, src)
                    && ds.codec.canonical_layout().is_some()
                    && ds.codec.canonical_layout() == ss.codec.canonical_layout()
                {
                    let es = ds.codec.stride();
                    self.charge_steps((count.saturating_mul(es) / 64).max(count / 64).max(1))?;
                    while i < len {
                        let off = i * es;
                        ds.data[off..off + es].copy_from_slice(&ss.data[off..off + es]);
                        i = i.saturating_add(step);
                    }
                    return Ok(());
                }
                self.charge_steps(count.max(1))?;
                while i < len {
                    let v = src.get(i).ok_or_else(|| {
                        EvalError::PrimOpError(format!("ArrayDisjointMerge OOB read at {i}"))
                    })?;
                    if let Err(v_back) = dst
                        .try_set_in_place_no_promote(i, v)
                        .map_err(EvalError::PrimOpError)?
                    {
                        let promo_nodes = len.saturating_mul(dst.flat_logical_nodes());
                        self.charge_steps((promo_nodes / 8).max(1))?;
                        self.arena.alloc_symbolic(task_live, promo_nodes);
                        dst.set_in_place(i, v_back)
                            .map_err(EvalError::PrimOpError)?;
                    }
                    i = i.saturating_add(step);
                }
                Ok(())
            }
            ArrayPatchSpec::Multi(specs) => {
                self.charge_steps(specs.len().max(1))?;
                for s in specs {
                    self.apply_array_patch(dst, src, s, outer_env, depth + 1, task_live)?;
                }
                Ok(())
            }
        }
    }

    /// Cached, metered evaluation-cone hash for `sp` (`R2V-S3-03`: leaf-level `cone_hashes` lock,
    /// charges `cone_len / 16` on miss and `1` on hit).
    fn slot_cone_hash_metered(&self, sp: &SlotPath) -> Result<Digest, EvalError> {
        if let Some(&(d, _)) = self
            .cone_hashes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(sp)
        {
            self.charge_steps(1)?;
            return Ok(d);
        }
        let cone_len = glam_obj::eval_cone(&self.object, sp).len();
        self.charge_steps((cone_len / 16).max(1))?;
        let d = glam_obj::eval_cone_hash(&self.object, sp);
        self.cone_hashes
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(sp.clone(), (d, cone_len));
        Ok(d)
    }

    /// Deterministic structural BLAKE3-256 Merkle-DAG digest of a reachable `IrArena` subgraph
    /// (`R1V-S3-01`/`02`, `R1H-HC-02`, `R2V-S3-03` cached/metered cone hashing, `R2V-S3-04`
    /// cycle detection + structural hashing of `local_slots`/`local_layers` overrides).
    #[inline(never)]
    fn hash_ir_subgraph(&self, unit: &CompiledIr, root: IrId) -> Result<Digest, EvalError> {
        let arena = &unit.arena;
        let encode_own = |h: &mut CanonicalHasher, o: IrOwn| {
            h.write_u8(match o {
                IrOwn::Erased => 0,
                IrOwn::Copy => 1,
                IrOwn::Move => 2,
                IrOwn::Borrow => 3,
            });
        };
        let mut memo: HashMap<IrId, Digest> = HashMap::new();
        let mut in_progress: HashSet<IrId> = HashSet::new();
        let mut stack: Vec<(IrId, bool)> = vec![(root, false)];
        let mut work = 0usize;
        while let Some((id, ready)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            if !ready {
                if !in_progress.insert(id) {
                    return Err(EvalError::TypeError(
                        "cyclic IrArena subgraph in lazy body hash".into(),
                    ));
                }
                stack.push((id, true));
                match arena.node(id) {
                    IrNode::Slot(sid) => {
                        let name = arena.string(sid);
                        if let Some(&lid) = unit.local_slots.get(name.as_ref())
                            && !memo.contains_key(&lid)
                            && !in_progress.contains(&lid)
                        {
                            stack.push((lid, false));
                        }
                    }
                    IrNode::Layer { slot, layer } => {
                        let name = arena.string(slot);
                        if let Some(&lid) =
                            unit.local_layers.get(&(name.as_ref().to_string(), layer))
                            && !memo.contains_key(&lid)
                            && !in_progress.contains(&lid)
                        {
                            stack.push((lid, false));
                        }
                    }
                    IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                        for &a in arena.id_slice(args) {
                            if !memo.contains_key(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                    IrNode::Lam { body, .. }
                    | IrNode::Rec { body, .. }
                    | IrNode::Lazy { body }
                    | IrNode::Force(body) => {
                        if !memo.contains_key(&body) {
                            stack.push((body, false));
                        }
                    }
                    IrNode::App { fun, args, .. } => {
                        if !memo.contains_key(&fun) {
                            stack.push((fun, false));
                        }
                        for &a in arena.id_slice(args) {
                            if !memo.contains_key(&a) {
                                stack.push((a, false));
                            }
                        }
                    }
                    IrNode::Let { val, body, .. }
                    | IrNode::LetPair {
                        scrut: val, body, ..
                    } => {
                        for c in [val, body] {
                            if !memo.contains_key(&c) {
                                stack.push((c, false));
                            }
                        }
                    }
                    IrNode::Pair { fst, snd } => {
                        for c in [fst, snd] {
                            if !memo.contains_key(&c) {
                                stack.push((c, false));
                            }
                        }
                    }
                    IrNode::Match { scrut, arms } => {
                        if !memo.contains_key(&scrut) {
                            stack.push((scrut, false));
                        }
                        for a in arena.arm_slice(arms) {
                            if !memo.contains_key(&a.body) {
                                stack.push((a.body, false));
                            }
                        }
                    }
                    IrNode::If {
                        cond,
                        then_br,
                        else_br,
                    } => {
                        for c in [cond, then_br, else_br] {
                            if !memo.contains_key(&c) {
                                stack.push((c, false));
                            }
                        }
                    }
                    IrNode::Borrow {
                        target,
                        obs,
                        cont,
                        obs_erased,
                        ..
                    } => {
                        if !memo.contains_key(&target) {
                            stack.push((target, false));
                        }
                        if !obs_erased && !memo.contains_key(&obs) {
                            stack.push((obs, false));
                        }
                        if !memo.contains_key(&cont) {
                            stack.push((cont, false));
                        }
                    }
                    IrNode::TryAlt { primary, fallback } => {
                        for c in [primary, fallback] {
                            if !memo.contains_key(&c) {
                                stack.push((c, false));
                            }
                        }
                    }
                    IrNode::ParState { plan } => {
                        let p = arena.par_plan(plan);
                        if !memo.contains_key(&p.state_in) {
                            stack.push((p.state_in, false));
                        }
                        for br in &p.branches {
                            if !memo.contains_key(&br.expr) {
                                stack.push((br.expr, false));
                            }
                        }
                        if !memo.contains_key(&p.cont) {
                            stack.push((p.cont, false));
                        }
                        for &es in &p.empty_slots {
                            let ename = arena.string(es);
                            if let Some(&lid) = unit.local_slots.get(ename.as_ref())
                                && !memo.contains_key(&lid)
                                && !in_progress.contains(&lid)
                            {
                                stack.push((lid, false));
                            }
                        }
                        let mut join_ops = Vec::new();
                        collect_join_op_slots(&p.join, &mut join_ops);
                        for op_sid in join_ops {
                            let oname = arena.string(op_sid);
                            if let Some(&lid) = unit.local_slots.get(oname.as_ref())
                                && !memo.contains_key(&lid)
                                && !in_progress.contains(&lid)
                            {
                                stack.push((lid, false));
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
            in_progress.remove(&id);
            work = work.saturating_add(1);
            if work.is_multiple_of(16) {
                self.charge_steps(1)?;
            }
            let mut h = CanonicalHasher::new(b"glam:ir_lazy_node:v3");
            let write_slot_binding = |h: &mut CanonicalHasher,
                                      name: &str,
                                      layer: Option<u32>,
                                      memo: &HashMap<IrId, Digest>|
             -> Result<(), EvalError> {
                let local_lid = match layer {
                    Some(l) => unit.local_layers.get(&(name.to_string(), l)).copied(),
                    None => unit.local_slots.get(name).copied(),
                };
                if let Some(lid) = local_lid {
                    if let Some(&d) = memo.get(&lid) {
                        h.write_u8(1).write_digest(d);
                    } else {
                        // Recursive back-edge to an in-progress local slot definition.
                        h.write_u8(2).write_str(name);
                    }
                } else {
                    let sp = SlotPath::from_dotted(name);
                    let cone_h = self.slot_cone_hash_metered(&sp)?;
                    h.write_u8(0).write_digest(cone_h);
                }
                Ok(())
            };
            match arena.node(id) {
                IrNode::Erased => {
                    h.write_u8(0);
                }
                IrNode::Unreachable => {
                    h.write_u8(1);
                }
                IrNode::Var(v) => {
                    h.write_u8(2).write_u32(v);
                }
                IrNode::StaticRef(sid) => {
                    let (sd, sw) = unit.static_hash(sid)?;
                    if sw >= 16 {
                        self.charge_steps(sw / 16)?;
                    }
                    work = work.saturating_add(sw);
                    h.write_u8(3).write_digest(sd);
                }
                IrNode::Slot(sid) => {
                    let name = arena.string(sid);
                    h.write_u8(4).write_str(name);
                    write_slot_binding(&mut h, name, None, &memo)?;
                }
                IrNode::Layer { slot, layer } => {
                    let name = arena.string(slot);
                    h.write_u8(5).write_str(name).write_u32(layer);
                    write_slot_binding(&mut h, name, Some(layer), &memo)?;
                }
                IrNode::Builtin(b) => {
                    h.write_u8(6);
                    GlobalKey::Builtin(b).encode(&mut h);
                }
                IrNode::Unit => {
                    h.write_u8(7);
                }
                IrNode::Bool(b) => {
                    h.write_u8(8).write_bool(b);
                }
                IrNode::Int(k, v) => {
                    h.write_u8(9).write_u8(k.tag()).write_u64(v);
                }
                IrNode::Prim { op, args } => {
                    let ids = arena.id_slice(args);
                    h.write_u8(10);
                    op.encode(&mut h);
                    h.write_usize(ids.len());
                    for &a in ids {
                        h.write_digest(memo[&a]);
                    }
                }
                IrNode::Lam { params, body } => {
                    let ps = arena.own_slice(params);
                    h.write_u8(11).write_usize(ps.len());
                    for &p in ps {
                        encode_own(&mut h, p);
                    }
                    h.write_digest(memo[&body]);
                }
                IrNode::App { fun, args, is_tail } => {
                    let ids = arena.id_slice(args);
                    h.write_u8(12)
                        .write_bool(is_tail)
                        .write_digest(memo[&fun])
                        .write_usize(ids.len());
                    for &a in ids {
                        h.write_digest(memo[&a]);
                    }
                }
                IrNode::Let { own, val, body } => {
                    h.write_u8(13);
                    encode_own(&mut h, own);
                    h.write_digest(memo[&val]).write_digest(memo[&body]);
                }
                IrNode::Pair { fst, snd } => {
                    h.write_u8(14)
                        .write_digest(memo[&fst])
                        .write_digest(memo[&snd]);
                }
                IrNode::LetPair {
                    own1,
                    own2,
                    scrut,
                    body,
                } => {
                    h.write_u8(15);
                    encode_own(&mut h, own1);
                    encode_own(&mut h, own2);
                    h.write_digest(memo[&scrut]).write_digest(memo[&body]);
                }
                IrNode::Ctor {
                    data,
                    ctor_idx,
                    fields,
                } => {
                    let fs = arena.id_slice(fields);
                    h.write_u8(16)
                        .write_str(arena.string(data))
                        .write_u32(ctor_idx as u32)
                        .write_usize(fs.len());
                    for &f in fs {
                        h.write_digest(memo[&f]);
                    }
                }
                IrNode::Match { scrut, arms } => {
                    let aslice = arena.arm_slice(arms);
                    h.write_u8(17)
                        .write_digest(memo[&scrut])
                        .write_usize(aslice.len());
                    for a in aslice {
                        let fowns = arena.own_slice(a.field_owns);
                        h.write_u32(a.ctor_idx as u32).write_usize(fowns.len());
                        for &o in fowns {
                            encode_own(&mut h, o);
                        }
                        h.write_digest(memo[&a.body]);
                    }
                }
                IrNode::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    h.write_u8(18)
                        .write_digest(memo[&cond])
                        .write_digest(memo[&then_br])
                        .write_digest(memo[&else_br]);
                }
                IrNode::Borrow {
                    target,
                    obs,
                    cont,
                    target_own,
                    obs_own,
                    obs_erased,
                } => {
                    h.write_u8(19).write_bool(obs_erased);
                    encode_own(&mut h, target_own);
                    encode_own(&mut h, obs_own);
                    h.write_digest(memo[&target]);
                    if !obs_erased {
                        h.write_digest(memo[&obs]);
                    }
                    h.write_digest(memo[&cont]);
                }
                IrNode::Lazy { body } => {
                    h.write_u8(20).write_digest(memo[&body]);
                }
                IrNode::Force(inner) => {
                    h.write_u8(21).write_digest(memo[&inner]);
                }
                IrNode::TryAlt { primary, fallback } => {
                    h.write_u8(22)
                        .write_digest(memo[&primary])
                        .write_digest(memo[&fallback]);
                }
                IrNode::Rec { params, body } => {
                    let ps = arena.own_slice(params);
                    h.write_u8(23).write_usize(ps.len());
                    for &p in ps {
                        encode_own(&mut h, p);
                    }
                    h.write_digest(memo[&body]);
                }
                IrNode::ParState { plan } => {
                    let p = arena.par_plan(plan);
                    h.write_u8(24)
                        .write_bool(p.state_in_linear)
                        .write_digest(memo[&p.state_in])
                        .write_digest(memo[&p.cont]);
                    encode_own(&mut h, p.state_own);
                    h.write_usize(p.side_owns.len());
                    for &so in &p.side_owns {
                        encode_own(&mut h, so);
                    }
                    h.write_usize(p.empty_slots.len());
                    for &es in &p.empty_slots {
                        let ename = arena.string(es);
                        h.write_str(ename);
                        write_slot_binding(&mut h, ename, None, &memo)?;
                    }
                    encode_join_plan(
                        arena,
                        &mut |op_name, h| write_slot_binding(h, op_name, None, &memo),
                        &mut h,
                        &p.join,
                    )?;
                    h.write_usize(p.branches.len());
                    for br in &p.branches {
                        h.write_u8(match br.ret_shape {
                            StateRetShape::Direct => 0,
                            StateRetShape::PairFst => 1,
                            StateRetShape::PairFstErased => 2,
                        });
                        encode_own(&mut h, br.branch_state_own);
                        encode_proj_plan(arena, &mut h, &br.input_proj);
                        h.write_usize(br.free_outer_vars.len());
                        for &fv in &br.free_outer_vars {
                            h.write_u32(fv);
                        }
                        h.write_digest(memo[&br.expr]);
                    }
                }
            }
            memo.insert(id, h.finish());
        }
        Ok(memo[&root])
    }
}

/// Destructively project an incoming `Value` across all parallel branches in one pass:
/// moves uniquely owned `ExclusiveWrite` fields with `Arc::strong_count == 1` (zero copies!),
/// inserts `Value::Erased` in `Untouched` slots, and inserts confluent identity `empty` in
/// non-first `ConfluentWrite` slots.
fn project_all_branches(
    arena: &IrArena,
    input: Value,
    plans: &[&ProjPlan],
    empties: &[Value],
    join: &JoinPlan,
    depth: usize,
) -> Result<(Option<Value>, Vec<Value>), EvalError> {
    if depth >= MAX_EVAL_DEPTH {
        return Err(EvalError::TypeError(
            "ParState projection nesting depth exceeded".into(),
        ));
    }
    let k = plans.len();
    let keep_input = join.needs_input();
    if plans.iter().all(|p| matches!(p, ProjPlan::Erase)) {
        return Ok((keep_input.then_some(input), vec![Value::Erased; k]));
    }
    if let Some((data, ctor_idx, arity)) = plans.iter().find_map(|p| match p {
        ProjPlan::Ctor {
            data,
            ctor_idx,
            fields,
        } => Some((*data, *ctor_idx, fields.len())),
        _ => None,
    }) {
        // `R1V-S3-08` & `R2V-S3-05`: validate sibling `ProjPlan` compatibility (reject
        // mismatched `Ctor` shapes AND incompatible `ConfluentEmpty` siblings!) + runtime tag!
        for p in plans {
            match p {
                ProjPlan::Ctor {
                    data: d2,
                    ctor_idx: c2,
                    fields: fs2,
                } => {
                    if *d2 != data || *c2 != ctor_idx || fs2.len() != arity {
                        return Err(EvalError::TypeError(format!(
                            "ParState Ctor projection sibling mismatch: got ({d2},{c2},{}) vs ({data},{ctor_idx},{arity})",
                            fs2.len()
                        )));
                    }
                }
                ProjPlan::Erase | ProjPlan::MoveOrClone => {}
                ProjPlan::ConfluentEmpty(idx) => {
                    return Err(EvalError::TypeError(format!(
                        "ParState Ctor projection incompatible with sibling ConfluentEmpty({idx})"
                    )));
                }
            }
        }
        let expected_name = arena.string(data).as_ref();
        let Some((dn, ci, in_fields)) = input.into_data() else {
            return Err(EvalError::TypeError(
                "ParState Ctor projection expected Data".into(),
            ));
        };
        if dn.as_str() != expected_name || ci != ctor_idx as usize || in_fields.len() != arity {
            return Err(EvalError::TypeError(format!(
                "ParState Ctor projection mismatch: got {dn}#{ci}({}), expected {expected_name}#{ctor_idx}({arity})",
                in_fields.len()
            )));
        }
        let join_fields = match join {
            JoinPlan::StitchCtor { fields, .. } if fields.len() == arity => Some(fields.as_slice()),
            _ => None,
        };
        let mut pres_fields: Option<Vec<Value>> = keep_input.then(|| Vec::with_capacity(arity));
        let mut per_branch_fields: Vec<Option<Vec<Value>>> = plans
            .iter()
            .map(|p| match p {
                ProjPlan::Erase => None,
                _ => Some(Vec::with_capacity(arity)),
            })
            .collect();
        for (fi, fv) in in_fields.into_iter().enumerate() {
            let sub_plans: Vec<&ProjPlan> = plans
                .iter()
                .map(|p| match p {
                    ProjPlan::Ctor { fields, .. } => &fields[fi],
                    ProjPlan::Erase => &ProjPlan::Erase,
                    other => other,
                })
                .collect();
            let sub_join = join_fields.map_or(join, |fs| &fs[fi]);
            let (pf, bfs) =
                project_all_branches(arena, fv, &sub_plans, empties, sub_join, depth + 1)?;
            if let Some(ref mut pvec) = pres_fields {
                pvec.push(pf.unwrap_or(Value::Erased));
            }
            for (bi, bv) in bfs.into_iter().enumerate() {
                if let Some(ref mut bvec) = per_branch_fields[bi] {
                    bvec.push(bv);
                }
            }
        }
        let name = arena.string(data).as_ref();
        let preserved = pres_fields.map(|fs| Value::data(name, ctor_idx as usize, fs));
        let br_vals: Vec<Value> = per_branch_fields
            .into_iter()
            .map(|opt| match opt {
                None => Value::Erased,
                Some(fs) => Value::data(name, ctor_idx as usize, fs),
            })
            .collect();
        return Ok((preserved, br_vals));
    }

    // Leaf projection: count how many consumers actually need the incoming `input` value!
    let mut need_input = usize::from(keep_input);
    for p in plans {
        if matches!(p, ProjPlan::MoveOrClone) {
            need_input += 1;
        }
    }
    let mut input_opt = Some(input);
    let mut take_or_clone = |rem: &mut usize| -> Value {
        *rem -= 1;
        if *rem == 0 {
            input_opt.take().unwrap_or(Value::Erased)
        } else {
            input_opt.as_ref().cloned().unwrap_or(Value::Erased)
        }
    };
    let preserved = if keep_input {
        Some(take_or_clone(&mut need_input))
    } else {
        None
    };
    let mut br_vals = Vec::with_capacity(k);
    for p in plans {
        match p {
            ProjPlan::Erase => br_vals.push(Value::Erased),
            ProjPlan::ConfluentEmpty(idx) => {
                let empty = empties.get(*idx).ok_or_else(|| {
                    EvalError::TypeError(format!("ParState ConfluentEmpty index {idx} OOB"))
                })?;
                br_vals.push(empty.clone());
            }
            ProjPlan::MoveOrClone => br_vals.push(take_or_clone(&mut need_input)),
            ProjPlan::Ctor { .. } => unreachable!(),
        }
    }
    Ok((preserved, br_vals))
}

fn eval_sym_bound(bound: SymBound, outer_env: &[EnvSlot]) -> Result<usize, EvalError> {
    let read_u64 = |db: u32| -> Result<i128, EvalError> {
        let pos = db_pos(outer_env.len(), db as usize)?;
        match &outer_env[pos] {
            EnvSlot::Val {
                val: Value::Int(k, v),
                ..
            } => Ok(if k.is_signed() {
                k.as_i64(*v) as i128
            } else {
                k.normalize(*v) as i128
            }),
            _ => Err(EvalError::TypeError(
                "ArrayDisjointMerge symbolic bound expected Int".into(),
            )),
        }
    };
    let val = match bound {
        SymBound::Const(c) => c,
        SymBound::VarPlus { outer_db, off } => read_u64(outer_db)?.saturating_add(off),
        SymBound::HalfVar { outer_db } => read_u64(outer_db)? / 2,
    };
    Ok(if val <= 0 {
        0
    } else {
        usize::try_from(val).unwrap_or(usize::MAX)
    })
}

/// Iteratively collect free runtime `Var` indices referenced inside `root` in `arena`
/// (deduplicated over `(IrId, depth)` so shared DAGs stay linear, `R1V-S3-02`).
fn ir_free_vars(arena: &IrArena, root: IrId) -> (HashSet<usize>, usize) {
    let mut free = HashSet::new();
    let mut visited: HashSet<(IrId, usize)> = HashSet::new();
    let mut stack: Vec<(IrId, usize)> = vec![(root, 0)];
    let mut scanned = 0usize;
    while let Some((id, d)) = stack.pop() {
        if !visited.insert((id, d)) {
            continue;
        }
        scanned = scanned.saturating_add(1);
        match arena.node(id) {
            IrNode::Erased
            | IrNode::Unreachable
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::Int(_, _)
            | IrNode::StaticRef(_)
            | IrNode::Slot(_)
            | IrNode::Layer { .. }
            | IrNode::Builtin(_) => {}
            IrNode::Var(idx) => {
                if let Some(f) = (idx as usize).checked_sub(d) {
                    free.insert(f);
                }
            }
            IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                for &a in arena.id_slice(args) {
                    stack.push((a, d));
                }
            }
            IrNode::Lam { params, body } => {
                let live = arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count();
                stack.push((body, d + live));
            }
            IrNode::Rec { params, body } => {
                let live = arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count();
                stack.push((body, d + 1 + live));
            }
            IrNode::App { fun, args, .. } => {
                stack.push((fun, d));
                for &a in arena.id_slice(args) {
                    stack.push((a, d));
                }
            }
            IrNode::Let { val, body, .. } => {
                stack.push((val, d));
                stack.push((body, d + 1));
            }
            IrNode::Pair { fst, snd } => {
                stack.push((fst, d));
                stack.push((snd, d));
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                stack.push((scrut, d));
                let add = usize::from(own1 != IrOwn::Erased) + usize::from(own2 != IrOwn::Erased);
                stack.push((body, d + add));
            }
            IrNode::Match { scrut, arms } => {
                stack.push((scrut, d));
                for arm in arena.arm_slice(arms) {
                    let live = arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count();
                    stack.push((arm.body, d + live));
                }
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                stack.push((cond, d));
                stack.push((then_br, d));
                stack.push((else_br, d));
            }
            IrNode::Borrow {
                target,
                obs,
                cont,
                obs_erased,
                ..
            } => {
                stack.push((target, d));
                if !obs_erased {
                    stack.push((obs, d + 1));
                }
                stack.push((cont, d + 1 + usize::from(!obs_erased)));
            }
            IrNode::Lazy { body } | IrNode::Force(body) => {
                stack.push((body, d));
            }
            IrNode::TryAlt { primary, fallback } => {
                stack.push((primary, d));
                stack.push((fallback, d));
            }
            IrNode::ParState { plan } => {
                let p = arena.par_plan(plan);
                stack.push((p.state_in, d));
                let mut ov = Vec::new();
                p.join.collect_outer_vars(&mut ov);
                for v in ov {
                    if let Some(f) = (v as usize).checked_sub(d) {
                        free.insert(f);
                    }
                }
                for br in &p.branches {
                    stack.push((br.expr, d + 1));
                }
                stack.push((p.cont, d + 1 + p.side_owns.len()));
            }
        }
    }
    (free, scanned)
}

fn encode_sym_bound(h: &mut CanonicalHasher, b: SymBound) {
    match b {
        SymBound::Const(c) => {
            h.write_u8(0)
                .write_u64(c as u64)
                .write_u64((c >> 64) as u64);
        }
        SymBound::VarPlus { outer_db, off } => {
            h.write_u8(1)
                .write_u32(outer_db)
                .write_u64(off as u64)
                .write_u64((off >> 64) as u64);
        }
        SymBound::HalfVar { outer_db } => {
            h.write_u8(2).write_u32(outer_db);
        }
    }
}

fn encode_array_patch_spec(h: &mut CanonicalHasher, spec: &ArrayPatchSpec) {
    match spec {
        ArrayPatchSpec::Range { lo, hi } => {
            h.write_u8(0);
            encode_sym_bound(h, *lo);
            encode_sym_bound(h, *hi);
        }
        ArrayPatchSpec::Stride { stride, rem } => {
            h.write_u8(1).write_u64(*stride).write_u64(*rem);
        }
        ArrayPatchSpec::Multi(specs) => {
            h.write_u8(2).write_usize(specs.len());
            for s in specs {
                encode_array_patch_spec(h, s);
            }
        }
    }
}

fn encode_proj_plan(arena: &IrArena, h: &mut CanonicalHasher, plan: &ProjPlan) {
    match plan {
        ProjPlan::Erase => {
            h.write_u8(0);
        }
        ProjPlan::MoveOrClone => {
            h.write_u8(1);
        }
        ProjPlan::ConfluentEmpty(idx) => {
            h.write_u8(2).write_usize(*idx);
        }
        ProjPlan::Ctor {
            data,
            ctor_idx,
            fields,
        } => {
            h.write_u8(3)
                .write_str(arena.string(*data))
                .write_u32(*ctor_idx as u32)
                .write_usize(fields.len());
            for f in fields {
                encode_proj_plan(arena, h, f);
            }
        }
    }
}

fn collect_join_op_slots(plan: &JoinPlan, out: &mut Vec<u32>) {
    match plan {
        JoinPlan::ConfluentFold { op_slot, .. } => out.push(*op_slot),
        JoinPlan::StitchCtor { fields, .. } => {
            for f in fields {
                collect_join_op_slots(f, out);
            }
        }
        JoinPlan::KeepInput | JoinPlan::TakeBranch(_) | JoinPlan::ArrayDisjointMerge { .. } => {}
    }
}

fn encode_join_plan(
    arena: &IrArena,
    write_op_binding: &mut impl FnMut(&str, &mut CanonicalHasher) -> Result<(), EvalError>,
    h: &mut CanonicalHasher,
    plan: &JoinPlan,
) -> Result<(), EvalError> {
    match plan {
        JoinPlan::KeepInput => {
            h.write_u8(0);
        }
        JoinPlan::TakeBranch(bi) => {
            h.write_u8(1).write_usize(*bi);
        }
        JoinPlan::ConfluentFold { op_slot, branches } => {
            let name = arena.string(*op_slot);
            h.write_u8(2).write_str(name);
            write_op_binding(name, h)?;
            h.write_usize(branches.len());
            for &b in branches {
                h.write_usize(b);
            }
        }
        JoinPlan::ArrayDisjointMerge {
            base_branch,
            patches,
        } => {
            h.write_u8(3)
                .write_usize(*base_branch)
                .write_usize(patches.len());
            for (b, spec) in patches {
                h.write_usize(*b);
                encode_array_patch_spec(h, spec);
            }
        }
        JoinPlan::StitchCtor {
            data,
            ctor_idx,
            fields,
        } => {
            h.write_u8(4)
                .write_str(arena.string(*data))
                .write_u32(*ctor_idx as u32)
                .write_usize(fields.len());
            for f in fields {
                encode_join_plan(arena, write_op_binding, h, f)?;
            }
        }
    }
    Ok(())
}

fn value_contains_dir_with_work(val: &Value) -> (bool, usize) {
    value_contains_pinned_with_work(val, false)
}

/// Iteratively check if `val` transitively holds a `Value::Dir` (or, when `include_lazy_ir`,
/// a `Value::Lazy` carrying a `CompiledIr` `Arc`, `R1H-HC-07`), memoizing `Arc`-shared DAG nodes
/// and returning `(found, scanned_nodes)` for step metering (`R2-S3-07`, `R3-S3-05`, `R6-S3-04`).
fn value_contains_pinned_with_work(val: &Value, include_lazy_ir: bool) -> (bool, usize) {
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
                if include_lazy_ir && lh.ir.is_some() {
                    return (true, scanned);
                }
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
