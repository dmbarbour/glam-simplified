//! Scoped bump-arena choice-point rewind (`:try-alt` / `:speculate`) and
//! ping-pong loop arena reclamation (`for_range` / `for_range_lin` / `iterate_until`).
//!
//! 100% `#![forbid(unsafe_code)]`, zero-dependency, thread-safe tracking implementing
//! the three-part bounded-memory discipline from `docs/DataAndAcceleration.md` §1.B:
//! - Flat scalars & unboxed `ArrayBuf` slabs are excluded from symbolic node counts.
//! - Every speculative `:try-alt` saves a bump-arena mark; a failed branch (`false`)
//!   rewinds to the mark in `O(1)`, reclaiming every transient symbolic allocation.
//! - Loops (`for_range`, `for_range_lin`, `iterate_until`) alternate ping-pong frames,
//!   evacuating only live `state` nodes and resetting the dead arena each step so peak
//!   live symbolic nodes stay strictly bounded to `O(live_state)`.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::value::Value;

thread_local! {
    /// Per-thread bump-arena watermark so `rewind` / `ping_pong_swap` on one worker thread
    /// NEVER clobbers live symbolic allocations on sibling threads (`1T == NT`, AUD-066).
    static LOCAL_LIVE: Cell<usize> = const { Cell::new(0) };
}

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

    /// Record allocation of `n` symbolic heap nodes (`Data`, `Record`, `Pair`, `Lazy`).
    #[inline]
    pub fn alloc_symbolic(&self, n: usize) {
        if n == 0 {
            return;
        }
        LOCAL_LIVE.with(|c| c.set(c.get().saturating_add(n)));
        self.total_allocs.fetch_add(n, Ordering::Relaxed);
        let cur = self.current_live.fetch_add(n, Ordering::Relaxed) + n;
        self.peak_live.fetch_max(cur, Ordering::Relaxed);
    }

    /// Save an `O(1)` thread-local bump-arena watermark before entering a choice point or loop.
    #[inline]
    pub fn mark(&self) -> usize {
        LOCAL_LIVE.with(Cell::get)
    }

    /// Rewind this thread's bump arena back to `mark` in `O(1)` when a speculative branch fails.
    #[inline]
    pub fn rewind(&self, mark: usize) {
        let reclaimed = LOCAL_LIVE.with(|c| {
            let cur = c.get();
            let rec = cur.saturating_sub(mark);
            if cur > mark {
                c.set(mark);
            }
            rec
        });
        if reclaimed > 0 {
            let _ = self
                .current_live
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(reclaimed))
                });
        }
        self.rewinds.fetch_add(1, Ordering::Relaxed);
        self.reclaimed_rewind
            .fetch_add(reclaimed, Ordering::Relaxed);
    }

    /// Evacuate `live_state_nodes` from the active ping-pong half into the next half and
    /// reset the previous half in `O(1)`, keeping live memory bounded to `O(live_state)`.
    #[inline]
    pub fn ping_pong_swap(&self, base_mark: usize, live_state_nodes: usize) {
        let target_live = base_mark.saturating_add(live_state_nodes);
        let reclaimed = LOCAL_LIVE.with(|c| {
            let cur = c.get();
            let rec = cur.saturating_sub(target_live);
            if cur > target_live {
                c.set(target_live);
            }
            rec
        });
        if reclaimed > 0 {
            let _ = self
                .current_live
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(reclaimed))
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

/// Count retained symbolic heap nodes (`Data`, `Record`, `Pair`, `Lazy`) reachable from `v`.
/// Flat scalars and unboxed flat `ArrayBuf` slabs contribute `0` symbolic nodes.
pub fn symbolic_node_count(v: &Value) -> usize {
    match v {
        Value::Erased
        | Value::Unit
        | Value::Bool(_)
        | Value::Int(_, _)
        | Value::Str(_)
        | Value::Bytes(_)
        | Value::Blob(_)
        | Value::Dir(_) => 0,
        Value::Pair(a, b) => 1 + symbolic_node_count(a) + symbolic_node_count(b),
        Value::Record(fs) => {
            1 + fs
                .iter()
                .map(|(_, x)| symbolic_node_count(x))
                .sum::<usize>()
        }
        Value::Data { fields, .. } => 1 + fields.iter().map(symbolic_node_count).sum::<usize>(),
        Value::Lazy(lh) => 1 + lh.env_data.iter().map(symbolic_node_count).sum::<usize>(),
        Value::Array(buf) => match buf.as_ref() {
            crate::value::ArrayBuf::U8(_)
            | crate::value::ArrayBuf::U32(_)
            | crate::value::ArrayBuf::I32(_)
            | crate::value::ArrayBuf::U64(_) => 0,
            crate::value::ArrayBuf::Generic(xs) => xs.iter().map(symbolic_node_count).sum(),
        },
    }
}
