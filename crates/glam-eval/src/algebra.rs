//! Proven algebraic concurrency interfaces (`Monoid`, `CommutativeMonoid`, `JoinSemilattice`)
//! and concrete CRDT / reduction instances (`WriteOncePool`, `ArgMin`).
//!
//! Concurrency rules follow directly from the algebra:
//! - `Monoid` (associative, non-commutative) -> ordered linear `split`/`join` builders.
//! - `CommutativeMonoid` / `JoinSemilattice` (CALM-confluent) -> lock-free thread-local
//!   parallel accumulation with deterministic canonical merge.

use std::collections::BTreeMap;

/// Associative monoid with identity: powers ordered `LinearBuilder<M>` and parallel splits.
pub trait Monoid: Sized + Send {
    fn empty() -> Self;
    fn combine(self, other: Self) -> Self;
}

/// Associative + commutative monoid: safe for unordered parallel `ParallelAccum<L>`.
pub trait CommutativeMonoid: Monoid {}

/// Associative + commutative + idempotent join-semilattice (state-based CRDT / LVar).
pub trait JoinSemilattice: CommutativeMonoid {}

/// One entry in a bounded write-once shared pool (`Pool<K, V>`).
///
/// Forms a flat lattice with top error element `Conflict`:
/// - `Value(v) ⊔ Value(v) = Value(v)` (idempotent deduplication)
/// - `Value(v1) ⊔ Value(v2) = Conflict(v1, v2)` when `v1 != v2` (deterministic write-once error)
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolEntry<V> {
    Value(V),
    Conflict(V, V),
}

/// Write-once keyed shared region (`Pool<K, V>`) for deduplicated globals, `.rodata`
/// strings, shared helper functions, and published symbol tables.
///
/// Uses `BTreeMap` so finalization order is strictly canonical (`1-core == N-core`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOncePool<K: Ord, V> {
    entries: BTreeMap<K, PoolEntry<V>>,
}

impl<K: Ord, V> Default for WriteOncePool<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, V> WriteOncePool<K, V> {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Ensure `key` is bound to `val` in this write-once pool.
    ///
    /// Idempotent when `val == existing`; deterministically records canonical sorted
    /// distinct `Conflict` witness otherwise (`1-core == N-core`, AUD-059).
    pub fn ensure(&mut self, key: K, val: V)
    where
        V: Ord + Clone,
    {
        match self.entries.remove(&key) {
            None => {
                self.entries.insert(key, PoolEntry::Value(val));
            }
            Some(PoolEntry::Value(existing)) => {
                if existing == val {
                    self.entries.insert(key, PoolEntry::Value(existing));
                } else {
                    self.entries
                        .insert(key, canonical_conflict_pair(vec![existing, val]));
                }
            }
            Some(PoolEntry::Conflict(a, b)) => {
                self.entries
                    .insert(key, canonical_conflict_pair(vec![a, b, val]));
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, key: &K) -> Option<&PoolEntry<V>> {
        self.entries.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &PoolEntry<V>)> {
        self.entries.iter()
    }

    /// Returns `Ok(canonical_pairs)` if zero write-once conflicts occurred, else lists conflicting keys.
    pub fn finalize(&self) -> Result<Vec<(&K, &V)>, Vec<&K>> {
        let mut conflicts = Vec::new();
        let mut out = Vec::with_capacity(self.entries.len());
        for (k, entry) in &self.entries {
            match entry {
                PoolEntry::Value(v) => out.push((k, v)),
                PoolEntry::Conflict(_, _) => conflicts.push(k),
            }
        }
        if conflicts.is_empty() {
            Ok(out)
        } else {
            Err(conflicts)
        }
    }
}

impl<K: Ord + Send, V: PartialEq + Ord + Clone + Send> Monoid for WriteOncePool<K, V> {
    fn empty() -> Self {
        Self::new()
    }

    fn combine(mut self, other: Self) -> Self {
        for (k, entry) in other.entries {
            match (self.entries.remove(&k), entry) {
                (None, e) => {
                    self.entries.insert(k, e);
                }
                (Some(PoolEntry::Value(a)), PoolEntry::Value(b)) => {
                    if a == b {
                        self.entries.insert(k, PoolEntry::Value(a));
                    } else if a < b {
                        self.entries.insert(k, PoolEntry::Conflict(a, b));
                    } else {
                        self.entries.insert(k, PoolEntry::Conflict(b, a));
                    }
                }
                (Some(PoolEntry::Conflict(a, b)), PoolEntry::Value(c))
                | (Some(PoolEntry::Value(c)), PoolEntry::Conflict(a, b)) => {
                    self.entries
                        .insert(k, canonical_conflict_pair(vec![a, b, c]));
                }
                (Some(PoolEntry::Conflict(a, b)), PoolEntry::Conflict(c, d)) => {
                    self.entries
                        .insert(k, canonical_conflict_pair(vec![a, b, c, d]));
                }
            }
        }
        self
    }
}

/// Canonical two-smallest-distinct witness preserving commutativity, associativity, AND idempotence (AUD-059).
fn canonical_conflict_pair<V: Ord>(mut vals: Vec<V>) -> PoolEntry<V> {
    vals.sort();
    vals.dedup();
    let mut it = vals.into_iter();
    let x = it.next().expect("non-empty conflict set");
    match it.next() {
        Some(y) => PoolEntry::Conflict(x, y),
        None => PoolEntry::Value(x),
    }
}

impl<K: Ord + Send, V: PartialEq + Ord + Clone + Send> CommutativeMonoid for WriteOncePool<K, V> {}
impl<K: Ord + Send, V: PartialEq + Ord + Clone + Send> JoinSemilattice for WriteOncePool<K, V> {}

/// Deterministic parallel `argmin` reducer over `(cost, canonical_tie_breaker)`.
///
/// Forms a `JoinSemilattice`, ensuring exhaustive parallel/GPU search produces
/// the exact same bit-for-bit winner regardless of thread scheduling (`1-core == N-core`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgMin<C, V> {
    Empty,
    Best { cost: C, value: V },
}

impl<C: Ord, V: Ord> ArgMin<C, V> {
    pub fn candidate(cost: C, value: V) -> Self {
        ArgMin::Best { cost, value }
    }

    pub fn into_best(self) -> Option<(C, V)> {
        match self {
            ArgMin::Empty => None,
            ArgMin::Best { cost, value } => Some((cost, value)),
        }
    }
}

impl<C: Ord + Send, V: Ord + Send> Monoid for ArgMin<C, V> {
    fn empty() -> Self {
        ArgMin::Empty
    }

    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (ArgMin::Empty, x) | (x, ArgMin::Empty) => x,
            (
                ArgMin::Best {
                    cost: c1,
                    value: v1,
                },
                ArgMin::Best {
                    cost: c2,
                    value: v2,
                },
            ) => {
                if (&c1, &v1) <= (&c2, &v2) {
                    ArgMin::Best {
                        cost: c1,
                        value: v1,
                    }
                } else {
                    ArgMin::Best {
                        cost: c2,
                        value: v2,
                    }
                }
            }
        }
    }
}

impl<C: Ord + Send, V: Ord + Send> CommutativeMonoid for ArgMin<C, V> {}
impl<C: Ord + Send, V: Ord + Send> JoinSemilattice for ArgMin<C, V> {}
