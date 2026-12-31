//! Scoped bump-arena choice-point rewind (`:try-alt` / `:speculate`) and
//! ping-pong loop arena reclamation (`for_range` / `for_range_lin` / `iterate_until`).
//!
//! 100% `#![forbid(unsafe_code)]`, zero-dependency, thread-safe tracking implementing
//! the three-part bounded-memory discipline from `docs/DataAndAcceleration.md` §1.B:
//! - Flat scalars & unboxed `ArrayBuf` slabs are excluded from symbolic node counts.
//! - Each evaluation task carries an explicit `task_live: &mut usize` watermark (no global
//!   TLS sharing across evaluators), and parallel worker threads fold their net live-node
//!   deltas back into their parent task on join so `1T == NT` bounded memory holds strictly.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::value::{ArrayBuf, Value};

/// Snapshot of bump-arena allocation, `O(1)` rewind, and ping-pong reclamation metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub total_symbolic_allocs: usize,
    pub peak_live_nodes: usize,
    pub current_live_nodes: usize,
    pub backtrack_rewinds: usize,
    pub nodes_reclaimed_on_rewind: usize,
    pub ping_pong_swaps: usize,
    pub nodes_reclaimed_on_ping_pong: usize,
}

/// Thread-safe scoped arena tracker embedded in `ObjectEvaluator`.
#[derive(Debug, Default)]
pub struct ArenaTracker {
    total_allocs: AtomicUsize,
    current_live: AtomicUsize,
    peak_live: AtomicUsize,
    rewinds: AtomicUsize,
    reclaimed_rewind: AtomicUsize,
    ping_pong_swaps: AtomicUsize,
    reclaimed_ping_pong: AtomicUsize,
}

impl ArenaTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record allocation of `n` symbolic heap nodes (`Data`, `Record`, `Pair`, `Lazy`)
    /// in the active task's explicit live counter `task_live`.
    #[inline]
    pub fn alloc_symbolic(&self, task_live: &mut usize, n: usize) {
        if n == 0 {
            return;
        }
        *task_live = task_live.saturating_add(n);
        self.total_allocs.fetch_add(n, Ordering::Relaxed);
        let cur = self
            .current_live
            .fetch_add(n, Ordering::Relaxed)
            .saturating_add(n);
        self.peak_live.fetch_max(cur, Ordering::Relaxed);
    }

    /// Rewind this task's bump arena back to `mark` in `O(1)` when a speculative branch fails.
    #[inline]
    pub fn rewind(&self, task_live: &mut usize, mark: usize) {
        let cur = *task_live;
        let reclaimed = cur.saturating_sub(mark);
        if cur > mark {
            *task_live = mark;
        }
        if reclaimed > 0 {
            let _ = self
                .current_live
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                    Some(c.saturating_sub(reclaimed))
                });
        }
        self.rewinds.fetch_add(1, Ordering::Relaxed);
        self.reclaimed_rewind
            .fetch_add(reclaimed, Ordering::Relaxed);
    }

    /// Evacuate `live_state_nodes` from the active ping-pong half into the next half and
    /// reset the previous half in `O(1)`, keeping live memory bounded to `O(live_state)`.
    #[inline]
    pub fn ping_pong_swap(&self, task_live: &mut usize, base_mark: usize, live_state_nodes: usize) {
        let target_live = base_mark.saturating_add(live_state_nodes);
        let cur = *task_live;
        let reclaimed = cur.saturating_sub(target_live);
        if cur > target_live {
            *task_live = target_live;
        }
        if reclaimed > 0 {
            let _ = self
                .current_live
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                    Some(c.saturating_sub(reclaimed))
                });
        }
        self.ping_pong_swaps.fetch_add(1, Ordering::Relaxed);
        self.reclaimed_ping_pong
            .fetch_add(reclaimed, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> ArenaStats {
        ArenaStats {
            total_symbolic_allocs: self.total_allocs.load(Ordering::Relaxed),
            peak_live_nodes: self.peak_live.load(Ordering::Relaxed),
            current_live_nodes: self.current_live.load(Ordering::Relaxed),
            backtrack_rewinds: self.rewinds.load(Ordering::Relaxed),
            nodes_reclaimed_on_rewind: self.reclaimed_rewind.load(Ordering::Relaxed),
            ping_pong_swaps: self.ping_pong_swaps.load(Ordering::Relaxed),
            nodes_reclaimed_on_ping_pong: self.reclaimed_ping_pong.load(Ordering::Relaxed),
        }
    }
}

/// Count unique symbolic nodes in `v` using a caller-supplied `visited` set and step `budget`
/// (`R4-S3-03`), returning `None` if `v` contains any `ArrayBuf::Generic`, exceeds `budget`,
/// or (when `reject_shared_arc`) encounters a shared `Arc` (`strong_count > 1`, `R7-S3-L1`).
pub(crate) fn symbolic_count_bounded_shared(
    v: &Value,
    visited: &mut HashSet<(u8, usize)>,
    budget: &mut usize,
) -> Option<usize> {
    symbolic_count_bounded_inner(v, visited, budget, false)
}

fn symbolic_count_bounded_inner(
    v: &Value,
    visited: &mut HashSet<(u8, usize)>,
    budget: &mut usize,
    reject_shared_arc: bool,
) -> Option<usize> {
    let mut stack: Vec<&Value> = vec![v];
    let mut count = 0usize;
    while let Some(cur) = stack.pop() {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        match cur {
            Value::Erased
            | Value::Unit
            | Value::Bool(_)
            | Value::Int(_, _)
            | Value::Str(_)
            | Value::Bytes(_)
            | Value::Blob(_)
            | Value::Dir(_) => {}
            Value::Pair(ab) => {
                if reject_shared_arc && Arc::strong_count(ab) > 1 {
                    return None;
                }
                if visited.insert((7, Arc::as_ptr(ab) as usize)) {
                    count = count.saturating_add(1);
                    stack.push(&ab.0);
                    stack.push(&ab.1);
                }
            }
            Value::Record(fs) => {
                if reject_shared_arc && Arc::strong_count(fs) > 1 {
                    return None;
                }
                if visited.insert((6, Arc::as_ptr(fs) as usize)) {
                    count = count.saturating_add(1);
                    for (_, x) in fs.iter() {
                        stack.push(x);
                    }
                }
            }
            Value::Data { fields, .. } => {
                if reject_shared_arc && Arc::strong_count(fields) > 1 {
                    return None;
                }
                if visited.insert((8, Arc::as_ptr(fields) as usize)) {
                    count = count.saturating_add(1);
                    for f in fields.iter() {
                        stack.push(f);
                    }
                }
            }
            Value::Lazy(lh) => {
                if reject_shared_arc && Arc::strong_count(lh) > 1 {
                    return None;
                }
                if visited.insert((10, Arc::as_ptr(lh) as usize)) {
                    count = count.saturating_add(1);
                    for x in &lh.env_data {
                        stack.push(x);
                    }
                }
            }
            Value::Array(buf) => match buf.as_ref() {
                ArrayBuf::U8(_) | ArrayBuf::U32(_) | ArrayBuf::I32(_) | ArrayBuf::U64(_) => {}
                ArrayBuf::Generic { .. } => return None,
            },
        }
    }
    Some(count)
}

/// Count unique symbolic nodes in `v` up to `max_steps` iff `v` contains NO nested
/// `ArrayBuf::Generic` and NO shared `Arc` (`strong_count > 1`, `R4-S3-03`, `R7-S3-L1`).
pub(crate) fn symbolic_count_if_no_generic_array_bounded(
    v: &Value,
    max_steps: usize,
) -> Option<usize> {
    let mut visited = HashSet::new();
    let mut budget = max_steps;
    symbolic_count_bounded_inner(v, &mut visited, &mut budget, true)
}

/// Iteratively count `(live_symbolic_nodes, scanned_values)` reachable from `v`, memoizing
/// all `Arc`-shared DAG nodes so depth-N binary DAGs stay `O(unique nodes)` and never overflow
/// the call stack (`R2-S3-07`, `R2-S3-10`, `R3-S3-05`, `R5-S3-05`).
pub fn symbolic_node_count_with_work(v: &Value) -> (usize, usize) {
    let mut visited: HashSet<(u8, usize)> = HashSet::new();
    let mut stack: Vec<&Value> = vec![v];
    let mut count = 0usize;
    let mut scanned = 0usize;
    while let Some(cur) = stack.pop() {
        scanned = scanned.saturating_add(1);
        match cur {
            Value::Erased
            | Value::Unit
            | Value::Bool(_)
            | Value::Int(_, _)
            | Value::Str(_)
            | Value::Bytes(_)
            | Value::Blob(_)
            | Value::Dir(_) => {}
            Value::Pair(ab) => {
                if visited.insert((7, Arc::as_ptr(ab) as usize)) {
                    count = count.saturating_add(1);
                    stack.push(&ab.0);
                    stack.push(&ab.1);
                }
            }
            Value::Record(fs) => {
                if visited.insert((6, Arc::as_ptr(fs) as usize)) {
                    count = count.saturating_add(1);
                    for (_, x) in fs.iter() {
                        stack.push(x);
                    }
                }
            }
            Value::Data { fields, .. } => {
                if visited.insert((8, Arc::as_ptr(fields) as usize)) {
                    count = count.saturating_add(1);
                    for f in fields.iter() {
                        stack.push(f);
                    }
                }
            }
            Value::Lazy(lh) => {
                if visited.insert((10, Arc::as_ptr(lh) as usize)) {
                    count = count.saturating_add(1);
                    for x in &lh.env_data {
                        stack.push(x);
                    }
                }
            }
            Value::Array(buf) => match buf.as_ref() {
                ArrayBuf::U8(_) | ArrayBuf::U32(_) | ArrayBuf::I32(_) | ArrayBuf::U64(_) => {}
                ArrayBuf::Generic {
                    items,
                    sym_nodes,
                    has_nested_array,
                } => {
                    if visited.insert((9, Arc::as_ptr(buf) as usize)) {
                        if !*has_nested_array {
                            count = count.saturating_add(*sym_nodes);
                        } else {
                            for x in items {
                                stack.push(x);
                            }
                        }
                    }
                }
            },
        }
    }
    (count, scanned)
}

/// Iteratively count unique retained symbolic heap nodes (`Data`, `Record`, `Pair`, `Lazy`)
/// reachable from `v`.
pub fn symbolic_node_count(v: &Value) -> usize {
    symbolic_node_count_with_work(v).0
}
