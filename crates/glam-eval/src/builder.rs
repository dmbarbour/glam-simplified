//! Linear ordered builders (`LinearBuilder<M>`) and lock-free parallel
//! commutative accumulators (`ParallelAccum<L>`).
//!
//! Uses zero-dependency `std::thread::scope` for deterministic fork-join
//! parallelism with zero lock contention during emission.

use crate::algebra::{CommutativeMonoid, Monoid};
use crate::sync::thread;

/// Linearly-owned builder over any proven `Monoid`.
///
/// Supports fast in-place emission (`inner_mut`), disjoint `split`/`join` (including
/// out-of-order prologue-after-body writes), and parallel fork-join (`par_map_combine`).
pub struct LinearBuilder<M: Monoid> {
    acc: M,
}

impl<M: Monoid> Default for LinearBuilder<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Monoid> LinearBuilder<M> {
    pub fn new() -> Self {
        Self { acc: M::empty() }
    }

    pub fn from_value(acc: M) -> Self {
        Self { acc }
    }

    /// Fast in-place mutable access to the uniquely-owned builder state.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut M {
        &mut self.acc
    }

    #[inline]
    pub fn inner(&self) -> &M {
        &self.acc
    }

    /// Append a monoid chunk into this builder.
    #[inline]
    pub fn append(&mut self, chunk: M) {
        let prev = std::mem::replace(&mut self.acc, M::empty());
        self.acc = prev.combine(chunk);
    }

    /// Disjoint split: returns `(prefix, suffix)` builders that can be populated
    /// out-of-order (e.g., body before prologue) or concurrently, then spliced via `join`.
    pub fn split(self) -> (Self, Self) {
        (self, Self::new())
    }

    /// Splice two disjoint builders in exact left-to-right monoidal order.
    pub fn join(prefix: Self, suffix: Self) -> Self {
        Self {
            acc: prefix.acc.combine(suffix.acc),
        }
    }

    /// Finalize the builder, returning the assembled `Monoid` value.
    pub fn finish(self) -> M {
        self.acc
    }
}

/// Fork-join parallel execution over ordered tasks that each emit into:
/// - a disjoint `LinearBuilder<M>` (ordered `Monoid`, spliced left-to-right), and
/// - a private thread-local `L` (`CommutativeMonoid`, merged deterministically at the boundary).
///
/// Guarantees bit-identical results between `workers == 1` and `workers == N`.
pub fn par_emit<T, M, L, F>(items: &[T], workers: usize, emit_one: F) -> (M, L)
where
    T: Sync,
    M: Monoid,
    L: CommutativeMonoid,
    F: Fn(&T, &mut M, &mut L) + Sync,
{
    let workers = workers.max(1);
    if workers == 1 || items.len() <= 1 {
        let mut m = M::empty();
        let mut l = L::empty();
        for item in items {
            emit_one(item, &mut m, &mut l);
        }
        return (m, l);
    }

    let chunk_size = items.len().div_ceil(workers);
    let chunks: Vec<&[T]> = items.chunks(chunk_size).collect();

    let partials: Vec<(M, L)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let f = &emit_one;
            handles.push(s.spawn(move || {
                let mut local_m = M::empty();
                let mut local_l = L::empty();
                for item in chunk {
                    f(item, &mut local_m, &mut local_l);
                }
                (local_m, local_l)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });

    // Combine ordered monoids left-to-right and commutative accumulators via balanced tree.
    let mut total_m = M::empty();
    let mut ls = Vec::with_capacity(partials.len());
    for (m, l) in partials {
        total_m = total_m.combine(m);
        ls.push(l);
    }
    let total_l = reduce_balanced(ls);
    (total_m, total_l)
}

/// Test-only adversarial fork-join `par_emit` allowing explicit chunk partitions and
/// permuted worker execution order (`Phase C1`).
#[cfg(test)]
pub(crate) fn par_emit_with_schedule<T, M, L, F>(
    items: &[T],
    ranges: &[(usize, usize)],
    spawn_order: &[usize],
    emit_one: F,
) -> (M, L)
where
    T: Sync,
    M: Monoid,
    L: CommutativeMonoid,
    F: Fn(&T, &mut M, &mut L) + Sync,
{
    let k = ranges.len();
    let mut ordered: Vec<Option<(M, L)>> = (0..k).map(|_| None).collect();
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(k);
        for &ci in spawn_order {
            let (start, end) = ranges[ci];
            let slice = &items[start..end];
            let f = &emit_one;
            handles.push((
                ci,
                s.spawn(move || {
                    let mut local_m = M::empty();
                    let mut local_l = L::empty();
                    for item in slice {
                        f(item, &mut local_m, &mut local_l);
                    }
                    (local_m, local_l)
                }),
            ));
        }
        for (ci, h) in handles {
            ordered[ci] = Some(h.join().expect("par_emit_with_schedule worker panicked"));
        }
    });
    let mut total_m = M::empty();
    let mut ls = Vec::with_capacity(k);
    for (m, l) in ordered.into_iter().map(Option::unwrap) {
        total_m = total_m.combine(m);
        ls.push(l);
    }
    (total_m, reduce_balanced(ls))
}

/// Balanced pairwise tree reduction for any `Monoid` / `CommutativeMonoid`.
pub fn reduce_balanced<M: Monoid>(mut items: Vec<M>) -> M {
    if items.is_empty() {
        return M::empty();
    }
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut it = items.into_iter();
        while let Some(a) = it.next() {
            if let Some(b) = it.next() {
                next.push(a.combine(b));
            } else {
                next.push(a);
            }
        }
        items = next;
    }
    items.pop().unwrap_or_else(M::empty)
}
