//! Static Opportunistic Auto-Parallelism over `ErasedIr` (`docs/plans/OpportunisticAutoPar-2027-01-01.md`).
//!
//! Zero new kernel LOC (`#![forbid(unsafe_code)]`):
//! 1. **Surface-agnostic `ErasedIr` pass:** runs post-check (and optionally post-`specialize_ir`)
//!    over flat `IrArena`, where `:state`, `:seq`, `:let`, `:focus`, and `:zoom` already normalize
//!    to the same `Let`/`LetPair`/`Match`/`Ctor`/`Borrow`/`App` representation.
//! 2. **Bottom-up interprocedural footprint & cost summaries:** computes height-4 bounded-depth
//!    field-trie footprints (`Untouched < ReadOnly < ConfluentWrite | ArrayIndexed < ExclusiveWrite`)
//!    and compositional work costs (`Tiny < Loop < Par`) across the closed call graph (including
//!    OOP `prior` layers).
//! 3. **Proven `ConfluentAccum` metadata:** extracts confluent combinators strictly from
//!    kernel-checked `ConfluentAccum` trait instances (verified `law_id_left`, `law_id_right`,
//!    `law_assoc`, `law_comm`), never ad-hoc syntax guessing.
//! 4. **Intermediate disjoint array range & stride tier (§2.6):** tracks wrap-free affine ranges
//!    (`[lo, hi)`) and power-of-two residue classes (`stride * k + rem`) over array fields/cells.
//! 5. **Confluent-aware DAG scheduler & placeholder-projected `IrNode::ParState` rewriter:**
//!    emits `IrParPlan` waves only when `>= 2` mutually independent branches meet the compositional
//!    cost threshold, and records inspectable `AutoParStats` + serialization `ConflictRecord`s.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use glam_kernel::{ArithOp, BuiltinId, Env, GlobalKey, PrimOp, Term};

use crate::ObjError;
use crate::ir::{
    ArrayPatchSpec, IrArena, IrArm, IrId, IrNode, IrOwn, IrParBranch, IrParPlan, JoinPlan,
    ProjPlan, StateRetShape, SymBound, compile_layer_to_ir_with_ind_cache,
};
use crate::path::SlotPath;
use crate::resolve::{ResolvedObject, ResolvedSlot};

/// Default compositional cost threshold (IR nodes) for opportunistic forking.
/// Any `IrCost::Loop(_)` or `IrCost::Par` always meets the threshold.
pub const DEFAULT_AUTOPAR_COST_THRESHOLD: u32 = 32;
/// Default maximum struct field-path trie depth (deeper paths widen to `ExclusiveWrite`).
pub const DEFAULT_MAX_TRIE_DEPTH: usize = 5;
const MAX_INDEX_SET_TERMS: usize = 8;
const MAX_FIXED_POINT_ROUNDS: usize = 16;

/// Configuration for static opportunistic auto-parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoParConfig {
    /// Minimum `IrCost::Tiny(nodes)` threshold before spawning a parallel fork (`Loop`/`Par` always qualify).
    pub par_cost_threshold: u32,
    /// Maximum struct field-path trie nesting depth (deeper accesses widen to `ExclusiveWrite`).
    pub max_trie_depth: usize,
    /// Enable §2.6 statically proven disjoint array index-range & stride tracking.
    pub enable_array_disjoint: bool,
}

impl Default for AutoParConfig {
    fn default() -> Self {
        Self {
            par_cost_threshold: DEFAULT_AUTOPAR_COST_THRESHOLD,
            max_trie_depth: DEFAULT_MAX_TRIE_DEPTH,
            enable_array_disjoint: true,
        }
    }
}

/// Kernel-checked `ConfluentAccum` combinator metadata extracted from a `ResolvedObject`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfluentOpInfo {
    /// Trait instance prefix (e.g., `StatsBagConfluent`).
    pub instance_prefix: SlotPath,
    /// Canonical binary merge slot (e.g., `stats_merge` or `StatsBagConfluent.merge`).
    pub op_slot: SlotPath,
    /// All resolved slot aliases referring to this exact commutative-monoid merge op.
    pub op_aliases: Vec<SlotPath>,
    /// Canonical identity element slot (e.g., `stats_empty` or `StatsBagConfluent.empty`).
    pub empty_slot: SlotPath,
}

/// Compositional static work estimate (`Tiny < Loop < Par`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IrCost {
    /// Straight-line / small computation with approximate compositional static node count.
    Tiny(u32),
    /// Contains a loop (`for_range`, `iterate_until`, `Rec`) or bulk array op (`0` = dynamic count).
    Loop(u32),
    /// Contains an explicit or inferred parallel fork (`par_pair`, `ParState`).
    Par,
}

impl Default for IrCost {
    fn default() -> Self {
        Self::ZERO
    }
}

impl IrCost {
    pub const ZERO: Self = IrCost::Tiny(0);

    #[inline]
    pub fn seq_add(self, other: Self) -> Self {
        match (self, other) {
            (IrCost::Par, _) | (_, IrCost::Par) => IrCost::Par,
            (IrCost::Loop(a), IrCost::Loop(b)) => IrCost::Loop(a.saturating_add(b)),
            (IrCost::Loop(a), IrCost::Tiny(_)) | (IrCost::Tiny(_), IrCost::Loop(a)) => {
                IrCost::Loop(a)
            }
            (IrCost::Tiny(a), IrCost::Tiny(b)) => IrCost::Tiny(a.saturating_add(b)),
        }
    }

    #[inline]
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }

    #[inline]
    pub fn meets_threshold(self, tiny_threshold: u32) -> bool {
        match self {
            IrCost::Par | IrCost::Loop(_) => true,
            IrCost::Tiny(n) => n >= tiny_threshold,
        }
    }
}

/// Static index-set atom for array accesses (§2.6).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IndexAccess {
    /// Half-open contiguous sub-range `[lo, hi)` proven free of wraparound.
    Range { lo: SymBound, hi: SymBound },
    /// Affine strided residue class `{ stride * k + rem | k >= 0 }` (`stride >= 2`, `rem < stride`).
    Stride { stride: u64, rem: u64 },
}

impl IndexAccess {
    #[inline]
    pub fn is_disjoint(&self, other: &Self) -> bool {
        match (self, other) {
            (IndexAccess::Range { lo: lo1, hi: hi1 }, IndexAccess::Range { lo: lo2, hi: hi2 }) => {
                sym_le(*hi1, *lo2) || sym_le(*hi2, *lo1)
            }
            (
                IndexAccess::Stride {
                    stride: s1,
                    rem: r1,
                },
                IndexAccess::Stride {
                    stride: s2,
                    rem: r2,
                },
            ) => {
                let g = gcd_u64(*s1, *s2);
                g > 1 && (*r1 % g) != (*r2 % g)
            }
            // Constant single-element range `[c, c+1)` vs stride `{ s*k + r }`:
            (
                IndexAccess::Range {
                    lo: SymBound::Const(lo),
                    hi: SymBound::Const(hi),
                },
                IndexAccess::Stride { stride, rem },
            )
            | (
                IndexAccess::Stride { stride, rem },
                IndexAccess::Range {
                    lo: SymBound::Const(lo),
                    hi: SymBound::Const(hi),
                },
            ) => {
                if *lo < 0 || *hi <= *lo {
                    return true;
                }
                if *hi - *lo == 1 {
                    (*lo as u64) % *stride != *rem
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn to_patch_spec(&self) -> ArrayPatchSpec {
        match self {
            IndexAccess::Range { lo, hi } => ArrayPatchSpec::Range { lo: *lo, hi: *hi },
            IndexAccess::Stride { stride, rem } => ArrayPatchSpec::Stride {
                stride: *stride,
                rem: *rem,
            },
        }
    }
}

/// Finite union of statically tracked `IndexAccess` atoms, or `All` (unknown / widened).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IndexSet {
    Empty,
    Set(Vec<IndexAccess>),
    All,
}

impl IndexSet {
    #[inline]
    pub fn singleton(a: IndexAccess) -> Self {
        IndexSet::Set(vec![a])
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, IndexSet::Empty)
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        matches!(self, IndexSet::All)
    }

    pub fn union(&self, other: &Self) -> Self {
        match (self, other) {
            (IndexSet::Empty, x) | (x, IndexSet::Empty) => x.clone(),
            (IndexSet::All, _) | (_, IndexSet::All) => IndexSet::All,
            (IndexSet::Set(a), IndexSet::Set(b)) => {
                let mut out = a.clone();
                for item in b {
                    if !out.contains(item) {
                        out.push(item.clone());
                    }
                    if out.len() > MAX_INDEX_SET_TERMS {
                        return IndexSet::All;
                    }
                }
                IndexSet::Set(out)
            }
        }
    }

    pub fn is_disjoint(&self, other: &Self) -> bool {
        match (self, other) {
            (IndexSet::Empty, _) | (_, IndexSet::Empty) => true,
            (IndexSet::All, _) | (_, IndexSet::All) => false,
            (IndexSet::Set(a), IndexSet::Set(b)) => {
                a.iter().all(|x| b.iter().all(|y| x.is_disjoint(y)))
            }
        }
    }

    fn to_patch_spec(&self) -> Option<ArrayPatchSpec> {
        match self {
            IndexSet::Empty | IndexSet::All => None,
            IndexSet::Set(v) if v.is_empty() => None,
            IndexSet::Set(v) if v.len() == 1 => Some(v[0].to_patch_spec()),
            IndexSet::Set(v) => Some(ArrayPatchSpec::Multi(
                v.iter().map(IndexAccess::to_patch_spec).collect(),
            )),
        }
    }

    fn remap_vars<F>(&self, f: &F) -> Self
    where
        F: Fn(u32) -> Option<SymBound>,
    {
        match self {
            IndexSet::Empty => IndexSet::Empty,
            IndexSet::All => IndexSet::All,
            IndexSet::Set(v) => {
                let mut out = Vec::with_capacity(v.len());
                for item in v {
                    match item {
                        IndexAccess::Stride { stride, rem } => {
                            out.push(IndexAccess::Stride {
                                stride: *stride,
                                rem: *rem,
                            });
                        }
                        IndexAccess::Range { lo, hi } => {
                            let Some(nlo) = remap_sym_bound(*lo, f) else {
                                return IndexSet::All;
                            };
                            let Some(nhi) = remap_sym_bound(*hi, f) else {
                                return IndexSet::All;
                            };
                            out.push(IndexAccess::Range { lo: nlo, hi: nhi });
                        }
                    }
                }
                IndexSet::Set(out)
            }
        }
    }
}

fn remap_sym_bound<F>(b: SymBound, f: &F) -> Option<SymBound>
where
    F: Fn(u32) -> Option<SymBound>,
{
    match b {
        SymBound::Const(c) => Some(SymBound::Const(c)),
        SymBound::VarPlus { outer_db, off } => match f(outer_db)? {
            SymBound::Const(c) => c.checked_add(off).map(SymBound::Const),
            SymBound::VarPlus {
                outer_db: nv,
                off: o2,
            } => o2.checked_add(off).map(|sum| SymBound::VarPlus {
                outer_db: nv,
                off: sum,
            }),
            SymBound::HalfVar { outer_db: nv } if off == 0 => {
                Some(SymBound::HalfVar { outer_db: nv })
            }
            _ => None,
        },
        SymBound::HalfVar { outer_db } => match f(outer_db)? {
            SymBound::Const(c) if c >= 0 => Some(SymBound::Const(c / 2)),
            SymBound::VarPlus {
                outer_db: nv,
                off: 0,
            } => Some(SymBound::HalfVar { outer_db: nv }),
            _ => None,
        },
    }
}

#[inline]
fn sym_le(a: SymBound, b: SymBound) -> bool {
    match (a, b) {
        (SymBound::Const(x), SymBound::Const(y)) => x <= y,
        (
            SymBound::VarPlus {
                outer_db: v1,
                off: o1,
            },
            SymBound::VarPlus {
                outer_db: v2,
                off: o2,
            },
        ) => v1 == v2 && o1 <= o2,
        (SymBound::HalfVar { outer_db: v1 }, SymBound::HalfVar { outer_db: v2 }) => v1 == v2,
        _ => false,
    }
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Height-4 footprint access mode (+ §2.6 statically tracked disjoint array index sets).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FieldAccess {
    /// Never observed and forwarded verbatim to output state.
    Untouched,
    /// Read-only observation, forwarded verbatim to output state.
    ReadOnly,
    /// Updated solely via kernel-checked `ConfluentAccum` combinator `op_id` with path-independent deltas.
    ConfluentWrite(u32),
    /// Single array cell accessed strictly on statically tracked disjoint index sets (§2.6).
    ArrayIndexed { reads: IndexSet, writes: IndexSet },
    /// Exclusive read/write or incompatible accesses.
    ExclusiveWrite,
}

impl FieldAccess {
    /// Monotonic lattice join (branch join `If`/`Match` and sequential intra-step widening).
    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (FieldAccess::Untouched, x) | (x, FieldAccess::Untouched) => x.clone(),
            (FieldAccess::ReadOnly, FieldAccess::ReadOnly) => FieldAccess::ReadOnly,
            (FieldAccess::ConfluentWrite(a), FieldAccess::ConfluentWrite(b)) if a == b => {
                FieldAccess::ConfluentWrite(*a)
            }
            (
                FieldAccess::ArrayIndexed {
                    reads: r1,
                    writes: w1,
                },
                FieldAccess::ArrayIndexed {
                    reads: r2,
                    writes: w2,
                },
            ) => {
                let reads = r1.union(r2);
                let writes = w1.union(w2);
                if writes.is_all() {
                    FieldAccess::ExclusiveWrite
                } else {
                    FieldAccess::ArrayIndexed { reads, writes }
                }
            }
            (FieldAccess::ReadOnly, FieldAccess::ArrayIndexed { writes, .. })
            | (FieldAccess::ArrayIndexed { writes, .. }, FieldAccess::ReadOnly)
                if writes.is_empty() =>
            {
                FieldAccess::ReadOnly
            }
            _ => FieldAccess::ExclusiveWrite,
        }
    }

    /// True iff two consecutive steps with access `self` and `other` on the SAME leaf path
    /// satisfy Bernstein + confluence + disjoint-index independence.
    pub fn is_independent(&self, other: &Self) -> bool {
        match (self, other) {
            (FieldAccess::Untouched, _) | (_, FieldAccess::Untouched) => true,
            (FieldAccess::ReadOnly, FieldAccess::ReadOnly) => true,
            (FieldAccess::ConfluentWrite(a), FieldAccess::ConfluentWrite(b)) => a == b,
            (
                FieldAccess::ArrayIndexed {
                    reads: r1,
                    writes: w1,
                },
                FieldAccess::ArrayIndexed {
                    reads: r2,
                    writes: w2,
                },
            ) => {
                !w1.is_all()
                    && !w2.is_all()
                    && w1.is_disjoint(w2)
                    && w1.is_disjoint(r2)
                    && r1.is_disjoint(w2)
            }
            (FieldAccess::ReadOnly, FieldAccess::ArrayIndexed { writes, .. })
            | (FieldAccess::ArrayIndexed { writes, .. }, FieldAccess::ReadOnly) => {
                writes.is_empty()
            }
            _ => false,
        }
    }

    fn remap_vars<F>(&self, f: &F) -> Self
    where
        F: Fn(u32) -> Option<SymBound>,
    {
        match self {
            FieldAccess::ArrayIndexed { reads, writes } => {
                let nr = reads.remap_vars(f);
                let nw = writes.remap_vars(f);
                if nw.is_all() {
                    FieldAccess::ExclusiveWrite
                } else {
                    FieldAccess::ArrayIndexed {
                        reads: nr,
                        writes: nw,
                    }
                }
            }
            other => other.clone(),
        }
    }
}

/// Bounded-depth field-path trie footprint over one state parameter (`Struct`/`Data` fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FieldTrie {
    Leaf(FieldAccess),
    Node {
        data: u32,
        ctor_idx: u16,
        fields: Vec<FieldTrie>,
    },
}

impl FieldTrie {
    pub fn untouched() -> Self {
        FieldTrie::Leaf(FieldAccess::Untouched)
    }

    pub fn exclusive() -> Self {
        FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
    }

    pub fn is_all_untouched(&self) -> bool {
        match self {
            FieldTrie::Leaf(FieldAccess::Untouched) => true,
            FieldTrie::Leaf(_) => false,
            FieldTrie::Node { fields, .. } => fields.iter().all(FieldTrie::is_all_untouched),
        }
    }

    pub fn is_all_readonly_or_untouched(&self) -> bool {
        match self {
            FieldTrie::Leaf(FieldAccess::Untouched | FieldAccess::ReadOnly) => true,
            FieldTrie::Leaf(FieldAccess::ArrayIndexed { writes, .. }) => writes.is_empty(),
            FieldTrie::Leaf(_) => false,
            FieldTrie::Node { fields, .. } => {
                fields.iter().all(FieldTrie::is_all_readonly_or_untouched)
            }
        }
    }

    /// Collapse uniform `Untouched` / `ExclusiveWrite` subtrees while keeping structured `Node`s.
    pub fn normalize(self) -> Self {
        match self {
            FieldTrie::Leaf(a) => FieldTrie::Leaf(a),
            FieldTrie::Node {
                data,
                ctor_idx,
                fields,
            } => {
                let norm: Vec<FieldTrie> = fields.into_iter().map(FieldTrie::normalize).collect();
                if norm
                    .iter()
                    .all(|f| matches!(f, FieldTrie::Leaf(FieldAccess::Untouched)))
                {
                    return FieldTrie::Leaf(FieldAccess::Untouched);
                }
                if norm
                    .iter()
                    .all(|f| matches!(f, FieldTrie::Leaf(FieldAccess::ExclusiveWrite)))
                {
                    return FieldTrie::Leaf(FieldAccess::ExclusiveWrite);
                }
                FieldTrie::Node {
                    data,
                    ctor_idx,
                    fields: norm,
                }
            }
        }
    }

    /// Monotonic branch join `self ⊔ other`.
    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (FieldTrie::Leaf(FieldAccess::Untouched), x)
            | (x, FieldTrie::Leaf(FieldAccess::Untouched)) => x.clone(),
            (FieldTrie::Leaf(a), FieldTrie::Leaf(b)) => FieldTrie::Leaf(a.join(b)),
            (
                FieldTrie::Node {
                    data: d1,
                    ctor_idx: c1,
                    fields: f1,
                },
                FieldTrie::Node {
                    data: d2,
                    ctor_idx: c2,
                    fields: f2,
                },
            ) if d1 == d2 && c1 == c2 && f1.len() == f2.len() => FieldTrie::Node {
                data: *d1,
                ctor_idx: *c1,
                fields: f1.iter().zip(f2.iter()).map(|(a, b)| a.join(b)).collect(),
            }
            .normalize(),
            (
                FieldTrie::Leaf(a),
                FieldTrie::Node {
                    data,
                    ctor_idx,
                    fields,
                },
            )
            | (
                FieldTrie::Node {
                    data,
                    ctor_idx,
                    fields,
                },
                FieldTrie::Leaf(a),
            ) => {
                if matches!(a, FieldAccess::ReadOnly) {
                    FieldTrie::Node {
                        data: *data,
                        ctor_idx: *ctor_idx,
                        fields: fields
                            .iter()
                            .map(|f| f.join(&FieldTrie::Leaf(FieldAccess::ReadOnly)))
                            .collect(),
                    }
                    .normalize()
                } else {
                    FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
                }
            }
            _ => FieldTrie::Leaf(FieldAccess::ExclusiveWrite),
        }
    }

    /// Check Bernstein + confluence + disjoint-index independence between two steps.
    /// Returns `Ok(())` if independent, or `Err((path, reason))` with the first conflicting path.
    pub fn check_independent(&self, other: &Self) -> Result<(), (Vec<usize>, String)> {
        let mut path = Vec::new();
        self.check_independent_inner(other, &mut path)
    }

    fn check_independent_inner(
        &self,
        other: &Self,
        path: &mut Vec<usize>,
    ) -> Result<(), (Vec<usize>, String)> {
        match (self, other) {
            (FieldTrie::Leaf(FieldAccess::Untouched), _)
            | (_, FieldTrie::Leaf(FieldAccess::Untouched)) => Ok(()),
            (FieldTrie::Leaf(a), FieldTrie::Leaf(b)) => {
                if a.is_independent(b) {
                    Ok(())
                } else {
                    Err((path.clone(), format!("{a:?} vs {b:?}")))
                }
            }
            (
                FieldTrie::Node {
                    data: d1,
                    ctor_idx: c1,
                    fields: f1,
                },
                FieldTrie::Node {
                    data: d2,
                    ctor_idx: c2,
                    fields: f2,
                },
            ) if d1 == d2 && c1 == c2 && f1.len() == f2.len() => {
                for (i, (a, b)) in f1.iter().zip(f2.iter()).enumerate() {
                    path.push(i);
                    let r = a.check_independent_inner(b, path);
                    path.pop();
                    r?;
                }
                Ok(())
            }
            (FieldTrie::Leaf(a), FieldTrie::Node { fields, .. }) => {
                if matches!(a, FieldAccess::ReadOnly) {
                    for (i, f) in fields.iter().enumerate() {
                        path.push(i);
                        let r =
                            FieldTrie::Leaf(FieldAccess::ReadOnly).check_independent_inner(f, path);
                        path.pop();
                        r?;
                    }
                    Ok(())
                } else if fields.iter().all(FieldTrie::is_all_untouched) {
                    Ok(())
                } else {
                    Err((path.clone(), format!("{a:?} vs nested struct")))
                }
            }
            (FieldTrie::Node { fields, .. }, FieldTrie::Leaf(b)) => {
                if matches!(b, FieldAccess::ReadOnly) {
                    for (i, f) in fields.iter().enumerate() {
                        path.push(i);
                        let r = f
                            .check_independent_inner(&FieldTrie::Leaf(FieldAccess::ReadOnly), path);
                        path.pop();
                        r?;
                    }
                    Ok(())
                } else if fields.iter().all(FieldTrie::is_all_untouched) {
                    Ok(())
                } else {
                    Err((path.clone(), format!("nested struct vs {b:?}")))
                }
            }
            _ => Err((path.clone(), "incompatible struct shapes".into())),
        }
    }

    fn remap_vars<F>(&self, f: &F) -> Self
    where
        F: Fn(u32) -> Option<SymBound>,
    {
        match self {
            FieldTrie::Leaf(a) => FieldTrie::Leaf(a.remap_vars(f)),
            FieldTrie::Node {
                data,
                ctor_idx,
                fields,
            } => FieldTrie::Node {
                data: *data,
                ctor_idx: *ctor_idx,
                fields: fields.iter().map(|c| c.remap_vars(f)).collect(),
            },
        }
    }
}

/// Summary of one state parameter transformed by a callable (`S -> S` or `S -> (S, R)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamStateEffect {
    pub param_idx: usize,
    pub ret_shape: StateRetShape,
    pub trie: FieldTrie,
}

/// Bottom-up interprocedural summary for one callable (`Slot` or `Layer`) in `ErasedIr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnSummary {
    pub runtime_arity: usize,
    pub cost: IrCost,
    pub has_barrier: bool,
    pub state_transforms: Vec<ParamStateEffect>,
    pub param_reads: Vec<bool>,
    pub confluent_op_id: Option<u32>,
}

/// Recorded reason why two sequential state steps were serialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictRecord {
    pub step_a: usize,
    pub step_b: usize,
    pub path: Vec<usize>,
    pub reason: String,
}

/// Observable diagnostics returned by the static opportunistic auto-parallelizer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoParStats {
    pub inferred_forks: usize,
    pub parallelized_branches: usize,
    pub confluent_joins: usize,
    pub array_disjoint_joins: usize,
    pub skipped_below_cost_threshold: usize,
    pub serialized_conflicts: Vec<ConflictRecord>,
}

// =============================================================================
// 1. Proven `ConfluentAccum` Metadata Extraction (Zero Ad-Hoc Syntax Guessing)
// =============================================================================

/// Extract kernel-checked `ConfluentAccum` trait instances from a `ResolvedObject`.
///
/// Only accepts prefixes `P` having concrete `empty`, `merge`, `law_id_left`, `law_id_right`,
/// `law_assoc`, and `law_comm` slots whose 4 law contracts structurally verify the commutative
/// monoid equations over `P.merge` and `P.empty`.
pub fn extract_confluent_ops(obj: &ResolvedObject) -> Vec<ConfluentOpInfo> {
    let mut prefixes: BTreeSet<SlotPath> = BTreeSet::new();
    for sp in obj.slots.keys() {
        if sp.0.last().is_some_and(|s| s == "law_comm") && sp.0.len() >= 2 {
            prefixes.insert(SlotPath::new(sp.0[..sp.0.len() - 1].to_vec()));
        }
    }

    let mut out = Vec::new();
    for prefix in prefixes {
        let mk = |leaf: &str| {
            let mut segs = prefix.0.clone();
            segs.push(leaf.to_string());
            SlotPath::new(segs)
        };
        let sp_empty = mk("empty");
        let sp_merge = mk("merge");
        let sp_id_l = mk("law_id_left");
        let sp_id_r = mk("law_id_right");
        let sp_assoc = mk("law_assoc");
        let sp_comm = mk("law_comm");

        let (
            Some(ResolvedSlot::Term {
                layers: l_empty, ..
            }),
            Some(ResolvedSlot::Term {
                layers: l_merge, ..
            }),
        ) = (obj.slots.get(&sp_empty), obj.slots.get(&sp_merge))
        else {
            continue;
        };
        let (
            Some(ResolvedSlot::Term {
                contract: c_id_l,
                layers: lidl,
                ..
            }),
            Some(ResolvedSlot::Term {
                contract: c_id_r,
                layers: lidr,
                ..
            }),
            Some(ResolvedSlot::Term {
                contract: c_assoc,
                layers: lass,
                ..
            }),
            Some(ResolvedSlot::Term {
                contract: c_comm,
                layers: lcom,
                ..
            }),
        ) = (
            obj.slots.get(&sp_id_l),
            obj.slots.get(&sp_id_r),
            obj.slots.get(&sp_assoc),
            obj.slots.get(&sp_comm),
        )
        else {
            continue;
        };
        if l_empty.is_empty()
            || l_merge.is_empty()
            || lidl.is_empty()
            || lidr.is_empty()
            || lass.is_empty()
            || lcom.is_empty()
        {
            continue;
        }

        // Follow single-hop slot aliases (`(:override merge = ^stats_merge)`).
        let mut op_aliases = vec![sp_merge.clone()];
        let mut op_slot = sp_merge.clone();
        if let Some(Term::Global(GlobalKey::Slot(target))) = l_merge.last().map(|l| &l.term) {
            let tsp = SlotPath::from_dotted(target);
            if tsp != sp_merge {
                op_aliases.push(tsp.clone());
                op_slot = tsp;
            }
        }
        let mut empty_aliases = vec![sp_empty.clone()];
        let mut empty_slot = sp_empty.clone();
        if let Some(Term::Global(GlobalKey::Slot(target))) = l_empty.last().map(|l| &l.term) {
            let tsp = SlotPath::from_dotted(target);
            if tsp != sp_empty {
                empty_aliases.push(tsp.clone());
                empty_slot = tsp;
            }
        }

        let op_names: HashSet<String> = op_aliases.iter().map(SlotPath::env_symbol).collect();
        let empty_names: HashSet<String> = empty_aliases.iter().map(SlotPath::env_symbol).collect();
        if !verify_confluent_law_contracts(c_id_l, c_id_r, c_assoc, c_comm, &op_names, &empty_names)
        {
            continue;
        }

        out.push(ConfluentOpInfo {
            instance_prefix: prefix,
            op_slot,
            op_aliases,
            empty_slot,
        });
    }
    out
}

fn is_slot_in(t: &Term, names: &HashSet<String>) -> bool {
    matches!(t, Term::Global(GlobalKey::Slot(s)) if names.contains(s))
}

fn as_bin_op<'a>(t: &'a Term, op_names: &HashSet<String>) -> Option<(&'a Term, &'a Term)> {
    let Term::App { fun, arg: rhs } = t else {
        return None;
    };
    let Term::App {
        fun: head,
        arg: lhs,
    } = fun.as_ref()
    else {
        return None;
    };
    if is_slot_in(head, op_names) {
        Some((lhs, rhs))
    } else {
        None
    }
}

fn peel_pi(mut t: &Term, count: usize) -> Option<&Term> {
    for _ in 0..count {
        match t {
            Term::Pi { body_ty, .. } => t = body_ty,
            _ => return None,
        }
    }
    Some(t)
}

fn verify_confluent_law_contracts(
    c_id_l: &Term,
    c_id_r: &Term,
    c_assoc: &Term,
    c_comm: &Term,
    op_names: &HashSet<String>,
    empty_names: &HashSet<String>,
) -> bool {
    // 1. law_id_left: forall a, op empty a == a
    let ok_l = peel_pi(c_id_l, 1).is_some_and(|b| {
        if let Term::Eq { lhs, rhs, .. } = b
            && let Some((a0, a1)) = as_bin_op(lhs, op_names)
        {
            is_slot_in(a0, empty_names) && a1 == &Term::Var(0) && rhs.as_ref() == &Term::Var(0)
        } else {
            false
        }
    });
    // 2. law_id_right: forall a, op a empty == a
    let ok_r = peel_pi(c_id_r, 1).is_some_and(|b| {
        if let Term::Eq { lhs, rhs, .. } = b
            && let Some((a0, a1)) = as_bin_op(lhs, op_names)
        {
            a0 == &Term::Var(0) && is_slot_in(a1, empty_names) && rhs.as_ref() == &Term::Var(0)
        } else {
            false
        }
    });
    // 3. law_assoc: forall a b c, op (op a b) c == op a (op b c)
    let ok_a = peel_pi(c_assoc, 3).is_some_and(|b| {
        if let Term::Eq { lhs, rhs, .. } = b
            && let Some((ll, lr)) = as_bin_op(lhs, op_names)
            && let Some((lll, llr)) = as_bin_op(ll, op_names)
            && let Some((rl, rr)) = as_bin_op(rhs, op_names)
            && let Some((rrl, rrr)) = as_bin_op(rr, op_names)
        {
            lll == &Term::Var(2)
                && llr == &Term::Var(1)
                && lr == &Term::Var(0)
                && rl == &Term::Var(2)
                && rrl == &Term::Var(1)
                && rrr == &Term::Var(0)
        } else {
            false
        }
    });
    // 4. law_comm: forall a b, op a b == op b a
    let ok_c = peel_pi(c_comm, 2).is_some_and(|b| {
        if let Term::Eq { lhs, rhs, .. } = b
            && let Some((ll, lr)) = as_bin_op(lhs, op_names)
            && let Some((rl, rr)) = as_bin_op(rhs, op_names)
        {
            ll == &Term::Var(1) && lr == &Term::Var(0) && rl == &Term::Var(0) && rr == &Term::Var(1)
        } else {
            false
        }
    });
    ok_l && ok_r && ok_a && ok_c
}

// =============================================================================
// 2. Closed-Call-Graph Compilation (Reachable Cone Including `prior` Layers)
// =============================================================================

/// Callable identifier inside one `IrArena` (`(slot_string_id, layer_idx)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct CallKey {
    slot: u32,
    layer: u32,
}

/// Compile the reachable closed call graph of `entry` (including all referenced `prior` layers
/// and `ConfluentAccum` merge/empty slots) into a single flat `IrArena`.
#[allow(clippy::type_complexity)]
pub fn compile_cone_layers_to_ir(
    obj: &ResolvedObject,
    base_env: &Env,
    entry: &SlotPath,
) -> Result<(IrArena, BTreeMap<SlotPath, Vec<IrId>>, Vec<ConfluentOpInfo>), ObjError> {
    let confluent_ops = extract_confluent_ops(obj);
    let mut arena = IrArena::new();
    let mut ind_cache = base_env.clone();
    let mut compiled: BTreeMap<(SlotPath, usize), IrId> = BTreeMap::new();
    let mut queued: HashSet<(SlotPath, usize)> = HashSet::new();
    let mut worklist: Vec<(SlotPath, usize)> = Vec::new();

    let enqueue_top = |sp: &SlotPath,
                       queued: &mut HashSet<(SlotPath, usize)>,
                       worklist: &mut Vec<(SlotPath, usize)>| {
        if let Some(ResolvedSlot::Term { layers, .. }) = obj.slots.get(sp)
            && !layers.is_empty()
        {
            let top = layers.len() - 1;
            if queued.insert((sp.clone(), top)) {
                worklist.push((sp.clone(), top));
            }
        }
    };

    enqueue_top(entry, &mut queued, &mut worklist);
    for cop in &confluent_ops {
        enqueue_top(&cop.op_slot, &mut queued, &mut worklist);
        enqueue_top(&cop.empty_slot, &mut queued, &mut worklist);
        for alias in &cop.op_aliases {
            enqueue_top(alias, &mut queued, &mut worklist);
        }
    }

    while let Some((sp, lidx)) = worklist.pop() {
        let mut new_inds = Env::new();
        let Some(root) = compile_layer_to_ir_with_ind_cache(
            obj,
            &ind_cache,
            &sp,
            Some(lidx),
            &mut arena,
            Some(&mut new_inds),
        )?
        else {
            continue;
        };
        ind_cache.copy_inductives_from(&new_inds);
        compiled.insert((sp.clone(), lidx), root);

        // Discover transitive `Slot` and `Layer` references inside `root`.
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match arena.node(id) {
                IrNode::Slot(sid) => {
                    let target = SlotPath::from_dotted(arena.string(sid));
                    enqueue_top(&target, &mut queued, &mut worklist);
                }
                IrNode::Layer { slot, layer } => {
                    let target = SlotPath::from_dotted(arena.string(slot));
                    let li = layer as usize;
                    if let Some(ResolvedSlot::Term { layers, .. }) = obj.slots.get(&target)
                        && li < layers.len()
                        && queued.insert((target.clone(), li))
                    {
                        worklist.push((target, li));
                    }
                }
                IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                    stack.extend_from_slice(arena.id_slice(args));
                }
                IrNode::Lam { body, .. }
                | IrNode::Rec { body, .. }
                | IrNode::Lazy { body }
                | IrNode::Force(body) => stack.push(body),
                IrNode::App { fun, args, .. } => {
                    stack.push(fun);
                    stack.extend_from_slice(arena.id_slice(args));
                }
                IrNode::Let { val, body, .. }
                | IrNode::LetPair {
                    scrut: val, body, ..
                } => {
                    stack.push(val);
                    stack.push(body);
                }
                IrNode::Pair { fst, snd } => {
                    stack.push(fst);
                    stack.push(snd);
                }
                IrNode::Match { scrut, arms } => {
                    stack.push(scrut);
                    for a in arena.arm_slice(arms) {
                        stack.push(a.body);
                    }
                }
                IrNode::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    stack.push(cond);
                    stack.push(then_br);
                    stack.push(else_br);
                }
                IrNode::Borrow {
                    target,
                    obs,
                    cont,
                    obs_erased,
                    ..
                } => {
                    stack.push(target);
                    if !obs_erased {
                        stack.push(obs);
                    }
                    stack.push(cont);
                }
                IrNode::TryAlt { primary, fallback } => {
                    stack.push(primary);
                    stack.push(fallback);
                }
                IrNode::ParState { plan } => {
                    let p = arena.par_plan(plan).clone();
                    stack.push(p.state_in);
                    for b in &p.branches {
                        stack.push(b.expr);
                    }
                    stack.push(p.cont);
                }
                _ => {}
            }
        }
    }

    // Assemble per-slot dense `Vec<IrId>` indexed by layer index (uncompiled lower layers = `ERASED`).
    let mut slot_layers: BTreeMap<SlotPath, Vec<IrId>> = BTreeMap::new();
    for ((sp, lidx), root) in compiled {
        let total = match obj.slots.get(&sp) {
            Some(ResolvedSlot::Term { layers, .. }) => layers.len(),
            _ => lidx + 1,
        };
        let vec = slot_layers
            .entry(sp)
            .or_insert_with(|| vec![IrId::ERASED; total]);
        if lidx < vec.len() {
            vec[lidx] = root;
        }
    }
    Ok((arena, slot_layers, confluent_ops))
}

// =============================================================================
// 3. Abstract Semantics & Bottom-Up Interprocedural Fixed Point (Phase P1)
// =============================================================================

type FieldPath = Vec<usize>;

/// Tracked affine integer expression for §2.6 array bounds & strides.
#[derive(Clone, Debug, PartialEq, Eq)]
enum AbsIdx {
    Const(i128),
    /// Outer runtime var `var_id` (caller outer db or callee param idx) + constant offset.
    VarPlus {
        var: u32,
        off: i128,
    },
    /// Half of an outer runtime var (`var >> 1`).
    HalfVar {
        var: u32,
    },
    /// Contiguous wrap-free range `[lo, hi)` (e.g., `for-range` counter `$i` or `$base + $i`).
    LoopRange {
        lo: SymBound,
        hi: SymBound,
    },
    /// Exact difference `n - mid` (kernel-proven `mid <= n` from `IntExact(Sub)`).
    ExactDiff {
        hi: SymBound,
        lo: SymBound,
    },
    /// Power-of-two residue class `{ stride * k + rem }` (wrap-invariant mod `2^k`!).
    Stride {
        stride: u64,
        rem: u64,
    },
}

impl AbsIdx {
    fn to_sym_bound(&self) -> Option<SymBound> {
        match self {
            AbsIdx::Const(c) => Some(SymBound::Const(*c)),
            AbsIdx::VarPlus { var, off } => Some(SymBound::VarPlus {
                outer_db: *var,
                off: *off,
            }),
            AbsIdx::HalfVar { var } => Some(SymBound::HalfVar { outer_db: *var }),
            _ => None,
        }
    }

    fn to_index_access(&self) -> Option<IndexAccess> {
        match self {
            AbsIdx::Const(c) if *c >= 0 => Some(IndexAccess::Range {
                lo: SymBound::Const(*c),
                hi: SymBound::Const(*c + 1),
            }),
            AbsIdx::LoopRange { lo, hi } => Some(IndexAccess::Range { lo: *lo, hi: *hi }),
            AbsIdx::Stride { stride, rem } if *stride >= 2 && *rem < *stride => {
                Some(IndexAccess::Stride {
                    stride: *stride,
                    rem: *rem,
                })
            }
            _ => None,
        }
    }
}

/// Abstract provenance value tracked during footprint analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
enum AbsVal {
    /// Exact unmodified incoming value at `path` of the tracked state root.
    Origin(FieldPath),
    /// Single-constructor `Data` rebuilt from child abstract values.
    Ctor {
        data: u32,
        ctor_idx: u16,
        fields: Vec<AbsVal>,
    },
    /// 2-tuple `(fst, snd)` (handles `S -> (S, R)` state-plus-return steps).
    Pair(Box<AbsVal>, Box<AbsVal>),
    /// Incoming `Origin(path)` combined strictly via proven confluent `op_id` with `path`-independent deltas.
    Confluent { path: FieldPath, op_id: u32 },
    /// Incoming array `Origin(path)` updated strictly on statically tracked disjoint indices (§2.6).
    ArrayMod {
        path: FieldPath,
        reads: IndexSet,
        writes: IndexSet,
    },
    /// Tracked affine integer index/bound expression.
    Idx(AbsIdx),
    /// Untracked / state-independent value.
    Unknown,
}

impl AbsVal {
    fn contains_path_overlap(&self, target: &[usize]) -> bool {
        match self {
            AbsVal::Origin(p)
            | AbsVal::Confluent { path: p, .. }
            | AbsVal::ArrayMod { path: p, .. } => paths_overlap(p, target),
            AbsVal::Ctor { fields, .. } => fields.iter().any(|f| f.contains_path_overlap(target)),
            AbsVal::Pair(a, b) => {
                a.contains_path_overlap(target) || b.contains_path_overlap(target)
            }
            AbsVal::Idx(_) | AbsVal::Unknown => false,
        }
    }

    fn join(&self, other: &Self) -> Self {
        if self == other {
            return self.clone();
        }
        match (self, other) {
            (AbsVal::Origin(p1), AbsVal::Confluent { path: p2, op_id })
            | (AbsVal::Confluent { path: p2, op_id }, AbsVal::Origin(p1))
                if p1 == p2 =>
            {
                AbsVal::Confluent {
                    path: p1.clone(),
                    op_id: *op_id,
                }
            }
            (
                AbsVal::Origin(p1),
                AbsVal::ArrayMod {
                    path: p2,
                    reads,
                    writes,
                },
            )
            | (
                AbsVal::ArrayMod {
                    path: p2,
                    reads,
                    writes,
                },
                AbsVal::Origin(p1),
            ) if p1 == p2 => AbsVal::ArrayMod {
                path: p1.clone(),
                reads: reads.clone(),
                writes: writes.clone(),
            },
            (
                AbsVal::ArrayMod {
                    path: p1,
                    reads: r1,
                    writes: w1,
                },
                AbsVal::ArrayMod {
                    path: p2,
                    reads: r2,
                    writes: w2,
                },
            ) if p1 == p2 => {
                let writes = w1.union(w2);
                if writes.is_all() {
                    AbsVal::Unknown
                } else {
                    AbsVal::ArrayMod {
                        path: p1.clone(),
                        reads: r1.union(r2),
                        writes,
                    }
                }
            }
            (
                AbsVal::Ctor {
                    data: d1,
                    ctor_idx: c1,
                    fields: f1,
                },
                AbsVal::Ctor {
                    data: d2,
                    ctor_idx: c2,
                    fields: f2,
                },
            ) if d1 == d2 && c1 == c2 && f1.len() == f2.len() => AbsVal::Ctor {
                data: *d1,
                ctor_idx: *c1,
                fields: f1.iter().zip(f2.iter()).map(|(a, b)| a.join(b)).collect(),
            },
            (AbsVal::Pair(a1, b1), AbsVal::Pair(a2, b2)) => {
                AbsVal::Pair(Box::new(a1.join(a2)), Box::new(b1.join(b2)))
            }
            _ => AbsVal::Unknown,
        }
    }
}

#[inline]
fn paths_overlap(a: &[usize], b: &[usize]) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

#[derive(Clone, Debug, Default)]
struct EffectAcc {
    reads: HashSet<FieldPath>,
    writes_excl: HashSet<FieldPath>,
    array_reads: HashMap<FieldPath, IndexSet>,
    cost: IrCost,
    has_barrier: bool,
}

impl EffectAcc {
    fn new() -> Self {
        Self {
            reads: HashSet::new(),
            writes_excl: HashSet::new(),
            array_reads: HashMap::new(),
            cost: IrCost::ZERO,
            has_barrier: false,
        }
    }

    fn merge_from(&mut self, other: &EffectAcc) {
        self.reads.extend(other.reads.iter().cloned());
        self.writes_excl.extend(other.writes_excl.iter().cloned());
        for (p, r) in &other.array_reads {
            self.array_reads
                .entry(p.clone())
                .and_modify(|cur| *cur = cur.union(r))
                .or_insert_with(|| r.clone());
        }
        self.cost = self.cost.join(other.cost);
        self.has_barrier |= other.has_barrier;
    }

    fn mark_read(&mut self, v: &AbsVal) {
        match v {
            AbsVal::Origin(p) => {
                self.reads.insert(p.clone());
            }
            AbsVal::Confluent { path, .. } | AbsVal::ArrayMod { path, .. } => {
                self.reads.insert(path.clone());
                self.writes_excl.insert(path.clone());
            }
            AbsVal::Ctor { fields, .. } => {
                for f in fields {
                    self.mark_read(f);
                }
            }
            AbsVal::Pair(a, b) => {
                self.mark_read(a);
                self.mark_read(b);
            }
            AbsVal::Idx(_) | AbsVal::Unknown => {}
        }
    }

    fn mark_excl(&mut self, v: &AbsVal) {
        match v {
            AbsVal::Origin(p)
            | AbsVal::Confluent { path: p, .. }
            | AbsVal::ArrayMod { path: p, .. } => {
                self.writes_excl.insert(p.clone());
            }
            AbsVal::Ctor { fields, .. } => {
                for f in fields {
                    self.mark_excl(f);
                }
            }
            AbsVal::Pair(a, b) => {
                self.mark_excl(a);
                self.mark_excl(b);
            }
            AbsVal::Idx(_) | AbsVal::Unknown => {}
        }
    }

    fn is_read_overlapping(&self, path: &[usize]) -> bool {
        self.reads.iter().any(|r| paths_overlap(r, path))
    }

    fn is_excl_overlapping(&self, path: &[usize]) -> bool {
        self.writes_excl.iter().any(|w| paths_overlap(w, path))
    }
}

struct AnalyzerCtx<'a> {
    arena: &'a IrArena,
    top_layer_of_slot: &'a HashMap<u32, u32>,
    summaries: &'a HashMap<CallKey, FnSummary>,
    confluent_by_slot: &'a HashMap<u32, u32>,
    cfg: AutoParConfig,
}

impl<'a> AnalyzerCtx<'a> {
    fn lookup_call_key(&self, id: IrId) -> Option<CallKey> {
        match self.arena.node(id) {
            IrNode::Slot(sid) => self
                .top_layer_of_slot
                .get(&sid)
                .map(|&layer| CallKey { slot: sid, layer }),
            IrNode::Layer { slot, layer } => Some(CallKey { slot, layer }),
            _ => None,
        }
    }

    fn eval_prim_idx(&self, op: PrimOp, args: &[AbsVal]) -> AbsVal {
        if !self.cfg.enable_array_disjoint {
            return AbsVal::Unknown;
        }
        let idxs: Option<Vec<&AbsIdx>> = args
            .iter()
            .map(|a| match a {
                AbsVal::Idx(i) => Some(i),
                _ => None,
            })
            .collect();
        let Some(idxs) = idxs else {
            return AbsVal::Unknown;
        };
        match (op, idxs.as_slice()) {
            // Constant folding for small affine integer ops
            (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => a
                .checked_add(*b)
                .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c))),
            (
                PrimOp::IntSubWrap(_) | PrimOp::IntExact(_, ArithOp::Sub),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => a
                .checked_sub(*b)
                .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c))),
            (
                PrimOp::IntMulWrap(_) | PrimOp::IntExact(_, ArithOp::Mul),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => a
                .checked_mul(*b)
                .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c))),
            // Exact difference `n - mid` (kernel-proven `mid <= n`!)
            (PrimOp::IntExact(_, ArithOp::Sub), [hi, lo]) => {
                if let (Some(hb), Some(lb)) = (hi.to_sym_bound(), lo.to_sym_bound()) {
                    AbsVal::Idx(AbsIdx::ExactDiff { hi: hb, lo: lb })
                } else {
                    AbsVal::Unknown
                }
            }
            // Half-division `n / 2` or `n >> 1`
            (PrimOp::IntShr(_), [AbsIdx::VarPlus { var, off: 0 }, AbsIdx::Const(1)])
            | (
                PrimOp::IntExact(_, ArithOp::Div),
                [AbsIdx::VarPlus { var, off: 0 }, AbsIdx::Const(2)],
            ) => AbsVal::Idx(AbsIdx::HalfVar { var: *var }),
            // `var + c` or `c + var` (with `IntExact(Add)` or constant base + range)
            (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [AbsIdx::VarPlus { var, off }, AbsIdx::Const(c)],
            )
            | (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [AbsIdx::Const(c), AbsIdx::VarPlus { var, off }],
            ) => off.checked_add(*c).map_or(AbsVal::Unknown, |no| {
                AbsVal::Idx(AbsIdx::VarPlus { var: *var, off: no })
            }),
            // Constant offset + constant-bounded LoopRange: `base + i` where `base + hi <= u64::MAX` (wrap-free!)
            (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [
                    AbsIdx::Const(base),
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(lo),
                        hi: SymBound::Const(hi),
                    },
                ],
            )
            | (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(lo),
                        hi: SymBound::Const(hi),
                    },
                    AbsIdx::Const(base),
                ],
            ) if *base >= 0
                && *lo >= 0
                && *hi >= *lo
                && base.saturating_add(*hi) <= u64::MAX as i128 =>
            {
                AbsVal::Idx(AbsIdx::LoopRange {
                    lo: SymBound::Const(*base + *lo),
                    hi: SymBound::Const(*base + *hi),
                })
            }
            // Exact wrap-free `mid + i` where `i in [0, hi - mid)` -> exact range `[mid, hi)`!
            (PrimOp::IntExact(_, ArithOp::Add), [base, AbsIdx::ExactDiff { hi, lo }])
            | (PrimOp::IntExact(_, ArithOp::Add), [AbsIdx::ExactDiff { hi, lo }, base])
                if base.to_sym_bound() == Some(*lo) =>
            {
                AbsVal::Idx(AbsIdx::LoopRange { lo: *lo, hi: *hi })
            }
            // Symbolic wrap-free `IntExact(Add)` (`mid + i` where `i in [0, hi)`):
            (
                PrimOp::IntExact(_, ArithOp::Add),
                [
                    base,
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(0),
                        hi,
                    },
                ],
            )
            | (
                PrimOp::IntExact(_, ArithOp::Add),
                [
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(0),
                        hi,
                    },
                    base,
                ],
            ) => {
                if let Some(SymBound::VarPlus { outer_db, off }) = base.to_sym_bound() {
                    let nhi = match hi {
                        SymBound::Const(c) => off
                            .checked_add(*c)
                            .map(|sum| SymBound::VarPlus { outer_db, off: sum }),
                        _ => None,
                    };
                    if let Some(nhi) = nhi {
                        return AbsVal::Idx(AbsIdx::LoopRange {
                            lo: SymBound::VarPlus { outer_db, off },
                            hi: nhi,
                        });
                    }
                }
                AbsVal::Unknown
            }
            // Power-of-two strided residue classes (wrap-invariant mod 2^k even under wrapping ops!):
            // `s * i` or `i * s` where `s` is power of 2 >= 2:
            (PrimOp::IntMulWrap(_) | PrimOp::IntExact(_, ArithOp::Mul), [AbsIdx::Const(s), _])
            | (PrimOp::IntMulWrap(_) | PrimOp::IntExact(_, ArithOp::Mul), [_, AbsIdx::Const(s)])
                if *s >= 2 && (*s as u64).is_power_of_two() =>
            {
                AbsVal::Idx(AbsIdx::Stride {
                    stride: *s as u64,
                    rem: 0,
                })
            }
            // `i << k` (`1 <= k <= 16`) -> `Stride(2^k, 0)`:
            (PrimOp::IntShl(_), [_, AbsIdx::Const(k)]) if (1..=16).contains(k) => {
                AbsVal::Idx(AbsIdx::Stride {
                    stride: 1u64 << (*k as u32),
                    rem: 0,
                })
            }
            // `Stride(s, r) + c` or `Stride(s, r) | c` (for power-of-two `s`):
            (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [AbsIdx::Stride { stride, rem }, AbsIdx::Const(c)],
            )
            | (
                PrimOp::IntAddWrap(_) | PrimOp::IntExact(_, ArithOp::Add),
                [AbsIdx::Const(c), AbsIdx::Stride { stride, rem }],
            ) if *c >= 0 && stride.is_power_of_two() => AbsVal::Idx(AbsIdx::Stride {
                stride: *stride,
                rem: rem.wrapping_add(*c as u64) % *stride,
            }),
            (PrimOp::IntOr(_), [AbsIdx::Stride { stride, rem: 0 }, AbsIdx::Const(c)])
            | (PrimOp::IntOr(_), [AbsIdx::Const(c), AbsIdx::Stride { stride, rem: 0 }])
                if *c >= 0 && (*c as u64) < *stride && stride.is_power_of_two() =>
            {
                AbsVal::Idx(AbsIdx::Stride {
                    stride: *stride,
                    rem: *c as u64,
                })
            }
            _ => AbsVal::Unknown,
        }
    }

    fn eval_abs(
        &self,
        id: IrId,
        env: &mut Vec<AbsVal>,
        acc: &mut EffectAcc,
        depth: usize,
    ) -> AbsVal {
        if depth >= 64 {
            acc.has_barrier = true;
            return AbsVal::Unknown;
        }
        acc.cost = acc.cost.seq_add(IrCost::Tiny(1));
        match self.arena.node(id) {
            IrNode::Erased
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::StaticRef(_)
            | IrNode::Slot(_)
            | IrNode::Layer { .. }
            | IrNode::Builtin(_)
            | IrNode::Lam { .. }
            | IrNode::Rec { .. } => AbsVal::Unknown,
            IrNode::Unreachable => {
                acc.has_barrier = true;
                AbsVal::Unknown
            }
            IrNode::Int(_, v) => AbsVal::Idx(AbsIdx::Const(v as i128)),
            IrNode::Var(db) => {
                let idx = db as usize;
                if let Some(pos) = env.len().checked_sub(idx + 1) {
                    env[pos].clone()
                } else {
                    AbsVal::Unknown
                }
            }
            IrNode::Prim { op, args } => {
                let ids = self.arena.id_slice(args);
                let mut vals = Vec::with_capacity(ids.len());
                for &aid in ids {
                    let v = self.eval_abs(aid, env, acc, depth + 1);
                    acc.mark_read(&v);
                    vals.push(v);
                }
                self.eval_prim_idx(op, &vals)
            }
            IrNode::Ctor {
                data,
                ctor_idx,
                fields,
            } => {
                let ids = self.arena.id_slice(fields);
                let mut vals = Vec::with_capacity(ids.len());
                for &fid in ids {
                    vals.push(self.eval_abs(fid, env, acc, depth + 1));
                }
                AbsVal::Ctor {
                    data,
                    ctor_idx,
                    fields: vals,
                }
            }
            IrNode::Pair { fst, snd } => {
                let a = self.eval_abs(fst, env, acc, depth + 1);
                let b = self.eval_abs(snd, env, acc, depth + 1);
                AbsVal::Pair(Box::new(a), Box::new(b))
            }
            IrNode::Let { val, body, .. } => {
                let v = self.eval_abs(val, env, acc, depth + 1);
                env.push(v);
                let r = self.eval_abs(body, env, acc, depth + 1);
                env.pop();
                r
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                let sv = self.eval_abs(scrut, env, acc, depth + 1);
                let (v1, v2) = match sv {
                    AbsVal::Pair(a, b) => (*a, *b),
                    other => {
                        acc.mark_read(&other);
                        (AbsVal::Unknown, AbsVal::Unknown)
                    }
                };
                if own1 != IrOwn::Erased {
                    env.push(v1);
                }
                if own2 != IrOwn::Erased {
                    env.push(v2);
                }
                let r = self.eval_abs(body, env, acc, depth + 1);
                if own2 != IrOwn::Erased {
                    env.pop();
                }
                if own1 != IrOwn::Erased {
                    env.pop();
                }
                r
            }
            IrNode::Match { scrut, arms } => {
                let sv = self.eval_abs(scrut, env, acc, depth + 1);
                let arm_slice = self.arena.arm_slice(arms);
                if arm_slice.is_empty() {
                    acc.has_barrier = true;
                    return AbsVal::Unknown;
                }
                // Fast path 1: matching a statically known `AbsVal::Ctor`!
                if let AbsVal::Ctor {
                    ctor_idx, fields, ..
                } = &sv
                    && let Some(arm) = arm_slice.iter().find(|a| a.ctor_idx == *ctor_idx)
                {
                    let live = self
                        .arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count();
                    if live == fields.len() {
                        for f in fields {
                            env.push(f.clone());
                        }
                        let r = self.eval_abs(arm.body, env, acc, depth + 1);
                        for _ in 0..live {
                            env.pop();
                        }
                        return r;
                    }
                }
                // Fast path 2: single-ctor struct destructuring on `AbsVal::Origin(path)`!
                if let AbsVal::Origin(ref base_path) = sv
                    && arm_slice.len() == 1
                    && base_path.len() < self.cfg.max_trie_depth
                {
                    let arm = arm_slice[0];
                    let live = self
                        .arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count();
                    for fi in 0..live {
                        let mut p = base_path.clone();
                        p.push(fi);
                        env.push(AbsVal::Origin(p));
                    }
                    let r = self.eval_abs(arm.body, env, acc, depth + 1);
                    for _ in 0..live {
                        env.pop();
                    }
                    return r;
                }
                // General multi-arm match: scrutinee tag is read; join all arms!
                acc.mark_read(&sv);
                let mut joined_ret: Option<AbsVal> = None;
                let mut branch_acc = EffectAcc::new();
                for arm in arm_slice {
                    let live = self
                        .arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count();
                    let mut a_acc = acc.clone();
                    for _ in 0..live {
                        env.push(AbsVal::Unknown);
                    }
                    let rv = self.eval_abs(arm.body, env, &mut a_acc, depth + 1);
                    for _ in 0..live {
                        env.pop();
                    }
                    branch_acc.merge_from(&a_acc);
                    joined_ret = Some(match joined_ret {
                        None => rv,
                        Some(prev) => prev.join(&rv),
                    });
                }
                acc.merge_from(&branch_acc);
                joined_ret.unwrap_or(AbsVal::Unknown)
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                let cv = self.eval_abs(cond, env, acc, depth + 1);
                acc.mark_read(&cv);
                let mut t_acc = acc.clone();
                let tv = self.eval_abs(then_br, env, &mut t_acc, depth + 1);
                let mut e_acc = acc.clone();
                let ev = self.eval_abs(else_br, env, &mut e_acc, depth + 1);
                acc.merge_from(&t_acc);
                acc.merge_from(&e_acc);
                tv.join(&ev)
            }
            IrNode::Borrow {
                target,
                obs,
                cont,
                obs_erased,
                ..
            } => {
                let tv = self.eval_abs(target, env, acc, depth + 1);
                if !obs_erased {
                    env.push(tv.clone());
                    let ov = self.eval_abs(obs, env, acc, depth + 1);
                    env.pop();
                    // Observing a field via `&` and returning it from `obs` is a ReadOnly observation!
                    acc.mark_read(&ov);
                }
                env.push(tv);
                if !obs_erased {
                    env.push(AbsVal::Unknown);
                }
                let r = self.eval_abs(cont, env, acc, depth + 1);
                if !obs_erased {
                    env.pop();
                }
                env.pop();
                r
            }
            IrNode::Lazy { body } => {
                // Lazy thunk captures free vars read-only; be conservative on any captured state!
                let mut sub = EffectAcc::new();
                let _ = self.eval_abs(body, env, &mut sub, depth + 1);
                acc.reads.extend(sub.reads);
                acc.writes_excl.extend(sub.writes_excl);
                AbsVal::Unknown
            }
            IrNode::Force(inner) => {
                let iv = self.eval_abs(inner, env, acc, depth + 1);
                acc.mark_read(&iv);
                acc.has_barrier = true;
                AbsVal::Unknown
            }
            IrNode::TryAlt { primary, fallback } => {
                acc.has_barrier = true;
                let mut p_acc = acc.clone();
                let pv = self.eval_abs(primary, env, &mut p_acc, depth + 1);
                let mut f_acc = acc.clone();
                let fv = self.eval_abs(fallback, env, &mut f_acc, depth + 1);
                acc.merge_from(&p_acc);
                acc.merge_from(&f_acc);
                pv.join(&fv)
            }
            IrNode::ParState { plan } => {
                let p = self.arena.par_plan(plan);
                acc.cost = IrCost::Par;
                let sv = self.eval_abs(p.state_in, env, acc, depth + 1);
                acc.mark_excl(&sv);
                AbsVal::Unknown
            }
            IrNode::App { fun, args, .. } => self.eval_abs_app(fun, args, env, acc, depth),
        }
    }

    fn eval_abs_app(
        &self,
        fun: IrId,
        args_range: crate::ir::IrRange,
        env: &mut Vec<AbsVal>,
        acc: &mut EffectAcc,
        depth: usize,
    ) -> AbsVal {
        let arg_ids = self.arena.id_slice(args_range);

        // 1. Handle Builtins (ArrayGet, ArraySet, ForRange/ForRangeLin, bulk parallel ops).
        if let IrNode::Builtin(b) = self.arena.node(fun) {
            return self.eval_abs_builtin(b, arg_ids, env, acc, depth);
        }

        // 2. Evaluate argument expressions first (CBV).
        let mut arg_vals = Vec::with_capacity(arg_ids.len());
        for &aid in arg_ids {
            if aid == IrId::ERASED {
                arg_vals.push(AbsVal::Unknown);
            } else {
                arg_vals.push(self.eval_abs(aid, env, acc, depth + 1));
            }
        }

        // 3. Inline `Lam` beta-redex (preserves exact provenance with zero precision loss!).
        if let IrNode::Lam { params, body } = self.arena.node(fun) {
            let owns = self.arena.own_slice(params);
            if arg_vals.len() == owns.len() {
                let mut pushed = 0usize;
                for (&o, av) in owns.iter().zip(arg_vals) {
                    if o != IrOwn::Erased {
                        env.push(av);
                        pushed += 1;
                    }
                }
                let r = self.eval_abs(body, env, acc, depth + 1);
                for _ in 0..pushed {
                    env.pop();
                }
                return r;
            }
        }

        // 4. Kernel-proven `ConfluentAccum` binary combinator (`op(s, delta)` OR `op(delta, s)`!).
        if let IrNode::Slot(sid) = self.arena.node(fun)
            && let Some(&op_id) = self.confluent_by_slot.get(&sid)
        {
            let rt_args: Vec<&AbsVal> = arg_ids
                .iter()
                .zip(arg_vals.iter())
                .filter(|&(aid, _)| *aid != IrId::ERASED)
                .map(|(_, v)| v)
                .collect();
            if rt_args.len() == 2 {
                if let Some(key) = self.lookup_call_key(fun)
                    && let Some(sum) = self.summaries.get(&key)
                {
                    acc.cost = acc.cost.seq_add(sum.cost);
                    acc.has_barrier |= sum.has_barrier;
                }
                let a = rt_args[0];
                let b = rt_args[1];
                let check_side = |state_arg: &AbsVal, delta_arg: &AbsVal| -> Option<FieldPath> {
                    match state_arg {
                        AbsVal::Origin(p) if !delta_arg.contains_path_overlap(p) => Some(p.clone()),
                        AbsVal::Confluent {
                            path: p,
                            op_id: oid,
                        } if *oid == op_id && !delta_arg.contains_path_overlap(p) => {
                            Some(p.clone())
                        }
                        _ => None,
                    }
                };
                if let Some(p) = check_side(a, b) {
                    acc.mark_read(b);
                    return AbsVal::Confluent { path: p, op_id };
                }
                if let Some(p) = check_side(b, a) {
                    acc.mark_read(a);
                    return AbsVal::Confluent { path: p, op_id };
                }
                // Both operands depended on same path (e.g. `stats_merge(s, s)`): NOT confluent!
                acc.mark_read(a);
                acc.mark_read(b);
                return AbsVal::Unknown;
            }
        }

        // 5. Summarized `Slot` or `Layer` call (interprocedural bottom-up propagation!).
        if let Some(key) = self.lookup_call_key(fun)
            && let Some(sum) = self.summaries.get(&key)
        {
            acc.cost = acc.cost.seq_add(sum.cost);
            acc.has_barrier |= sum.has_barrier;
            // Collect non-erased runtime arguments matching `sum.runtime_arity`.
            let rt_args: Vec<&AbsVal> = arg_ids
                .iter()
                .zip(arg_vals.iter())
                .filter(|&(aid, _)| *aid != IrId::ERASED)
                .map(|(_, v)| v)
                .collect();
            if rt_args.len() == sum.runtime_arity {
                // Build parameter-to-caller-SymBound remap for §2.6 symbolic array bounds!
                let remap_param = |p_idx: u32| -> Option<SymBound> {
                    rt_args.get(p_idx as usize).and_then(|v| match v {
                        AbsVal::Idx(i) => i.to_sym_bound(),
                        _ => None,
                    })
                };
                // Check if any `ParamStateEffect` matches a state-bearing argument!
                for eff in &sum.state_transforms {
                    let Some(state_arg) = rt_args.get(eff.param_idx) else {
                        continue;
                    };
                    if matches!(
                        state_arg,
                        AbsVal::Origin(_)
                            | AbsVal::Ctor { .. }
                            | AbsVal::Confluent { .. }
                            | AbsVal::ArrayMod { .. }
                    ) {
                        for (i, other) in rt_args.iter().enumerate() {
                            if i != eff.param_idx && sum.param_reads.get(i).copied().unwrap_or(true)
                            {
                                acc.mark_read(other);
                            }
                        }
                        let remapped_trie = eff.trie.remap_vars(&remap_param);
                        let new_state = apply_trie_to_absval(&remapped_trie, state_arg, acc);
                        return match eff.ret_shape {
                            StateRetShape::Direct => new_state,
                            StateRetShape::PairFst => {
                                AbsVal::Pair(Box::new(new_state), Box::new(AbsVal::Unknown))
                            }
                        };
                    }
                }
                // Pure reader / non-state-returning helper call: mark read params only!
                for (i, a) in rt_args.iter().enumerate() {
                    if sum.param_reads.get(i).copied().unwrap_or(true) {
                        acc.mark_read(a);
                    }
                }
                return AbsVal::Unknown;
            }
        }

        // Conservative fallback (unknown / dynamic callable): mark all args read/exclusive!
        let _ = self.eval_abs(fun, env, acc, depth + 1);
        for v in &arg_vals {
            acc.mark_excl(v);
        }
        AbsVal::Unknown
    }

    fn eval_abs_builtin(
        &self,
        b: BuiltinId,
        arg_ids: &[IrId],
        env: &mut Vec<AbsVal>,
        acc: &mut EffectAcc,
        depth: usize,
    ) -> AbsVal {
        match b {
            BuiltinId::ArrayGet if arg_ids.len() == 4 => {
                let arr = self.eval_abs(arg_ids[2], env, acc, depth + 1);
                let idx = self.eval_abs(arg_ids[3], env, acc, depth + 1);
                acc.mark_read(&idx);
                if self.cfg.enable_array_disjoint
                    && let AbsVal::Idx(ref i) = idx
                    && let Some(ia) = i.to_index_access()
                {
                    match &arr {
                        AbsVal::Origin(p) | AbsVal::ArrayMod { path: p, .. } => {
                            acc.array_reads
                                .entry(p.clone())
                                .and_modify(|cur| {
                                    *cur = cur.union(&IndexSet::singleton(ia.clone()))
                                })
                                .or_insert_with(|| IndexSet::singleton(ia));
                            return AbsVal::Unknown;
                        }
                        _ => {}
                    }
                }
                acc.mark_read(&arr);
                AbsVal::Unknown
            }
            BuiltinId::ArraySet if arg_ids.len() == 5 => {
                let arr = self.eval_abs(arg_ids[2], env, acc, depth + 1);
                let idx = self.eval_abs(arg_ids[3], env, acc, depth + 1);
                let val = self.eval_abs(arg_ids[4], env, acc, depth + 1);
                acc.mark_read(&idx);
                acc.mark_read(&val);
                if self.cfg.enable_array_disjoint
                    && let AbsVal::Idx(ref i) = idx
                    && let Some(ia) = i.to_index_access()
                {
                    let wset = IndexSet::singleton(ia);
                    match arr {
                        AbsVal::Origin(p) => {
                            return AbsVal::ArrayMod {
                                path: p,
                                reads: IndexSet::Empty,
                                writes: wset,
                            };
                        }
                        AbsVal::ArrayMod {
                            path,
                            reads,
                            writes,
                        } => {
                            let nw = writes.union(&wset);
                            if !nw.is_all() {
                                return AbsVal::ArrayMod {
                                    path,
                                    reads,
                                    writes: nw,
                                };
                            }
                            acc.writes_excl.insert(path);
                            return AbsVal::Unknown;
                        }
                        _ => {}
                    }
                }
                acc.mark_excl(&arr);
                AbsVal::Unknown
            }
            BuiltinId::ForRange | BuiltinId::ForRangeLin if arg_ids.len() == 4 => {
                let bound_v = self.eval_abs(arg_ids[1], env, acc, depth + 1);
                acc.mark_read(&bound_v);
                let static_n = match &bound_v {
                    AbsVal::Idx(AbsIdx::Const(c)) if *c >= 0 => {
                        u32::try_from(*c).unwrap_or(u32::MAX)
                    }
                    _ => 0,
                };
                acc.cost = acc.cost.seq_add(IrCost::Loop(static_n));
                let init_v = self.eval_abs(arg_ids[2], env, acc, depth + 1);
                // Inline step lambda `(:lam ($i !acc) body)`:
                if let IrNode::Lam { params, body } = self.arena.node(arg_ids[3]) {
                    let owns = self.arena.own_slice(params);
                    let live: Vec<IrOwn> = owns
                        .iter()
                        .copied()
                        .filter(|&o| o != IrOwn::Erased)
                        .collect();
                    if live.len() == 2 {
                        let counter_idx = match &bound_v {
                            AbsVal::Idx(AbsIdx::Const(c)) if *c >= 0 => {
                                AbsVal::Idx(AbsIdx::LoopRange {
                                    lo: SymBound::Const(0),
                                    hi: SymBound::Const(*c),
                                })
                            }
                            AbsVal::Idx(AbsIdx::ExactDiff { hi, lo }) => {
                                // `for-range (n - mid)` with counter `$i` => `$i in [0, n - mid)`
                                // and we can also recognize `ExactDiff` in `mid + $i`!
                                let _ = (hi, lo);
                                AbsVal::Idx(AbsIdx::LoopRange {
                                    lo: SymBound::Const(0),
                                    hi: SymBound::Const(0),
                                })
                            }
                            AbsVal::Idx(i) => i.to_sym_bound().map_or(AbsVal::Unknown, |hi| {
                                AbsVal::Idx(AbsIdx::LoopRange {
                                    lo: SymBound::Const(0),
                                    hi,
                                })
                            }),
                            _ => AbsVal::Unknown,
                        };
                        // Special case: if `bound_v` is `ExactDiff { hi, lo }` (`n - mid`),
                        // track `counter_idx` as `LoopRange { lo: Const(0), hi: Const(0) }`?
                        // Better: analyze body cleanly — if `bound_v` is `ExactDiff { hi: H, lo: L }`,
                        // `add.exact(L, i)` has exact range `[L, H)`! Handle via `ExactDiff` directly:
                        let counter_val =
                            if let AbsVal::Idx(AbsIdx::ExactDiff { hi, lo }) = &bound_v {
                                // Encode as `LoopRange { lo, hi }` shifted? No: counter `$i` itself is `[0, hi - lo)`,
                                // so keep `AbsIdx::ExactDiff { hi, lo }` only when added to `lo`!
                                AbsVal::Idx(AbsIdx::ExactDiff { hi: *hi, lo: *lo })
                            } else {
                                counter_idx
                            };
                        env.push(counter_val);
                        env.push(init_v.clone());
                        let body_ret = self.eval_abs(body, env, acc, depth + 1);
                        env.pop();
                        env.pop();
                        // Idempotent loop invariant: if `body_ret` is `init_v` joined with `Confluent`
                        // or `ArrayMod` on the same path, running `0..bound` iterations stays in that class!
                        let joined = init_v.join(&body_ret);
                        match joined {
                            AbsVal::Origin(_)
                            | AbsVal::Confluent { .. }
                            | AbsVal::ArrayMod { .. } => return joined,
                            _ => {}
                        }
                    }
                }
                acc.mark_excl(&init_v);
                AbsVal::Unknown
            }
            BuiltinId::IterateUntil if arg_ids.len() == 4 => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in &arg_ids[1..] {
                    let v = self.eval_abs(aid, env, acc, depth + 1);
                    acc.mark_excl(&v);
                }
                AbsVal::Unknown
            }
            BuiltinId::ArrayTabulate
            | BuiltinId::ArrayMap
            | BuiltinId::ArrayReduce
            | BuiltinId::ArrayScan => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                AbsVal::Unknown
            }
            BuiltinId::ParPair | BuiltinId::ParPairLin if arg_ids.len() == 4 => {
                acc.cost = IrCost::Par;
                let a = self.eval_abs(arg_ids[2], env, acc, depth + 1);
                let b = self.eval_abs(arg_ids[3], env, acc, depth + 1);
                AbsVal::Pair(Box::new(a), Box::new(b))
            }
            _ => {
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                AbsVal::Unknown
            }
        }
    }
}

/// Apply a callee's `FieldTrie` summary to an incoming caller `AbsVal`.
fn apply_trie_to_absval(trie: &FieldTrie, val: &AbsVal, acc: &mut EffectAcc) -> AbsVal {
    match trie {
        FieldTrie::Leaf(FieldAccess::Untouched) => val.clone(),
        FieldTrie::Leaf(FieldAccess::ReadOnly) => {
            acc.mark_read(val);
            val.clone()
        }
        FieldTrie::Leaf(FieldAccess::ConfluentWrite(op_id)) => match val {
            AbsVal::Origin(p) => AbsVal::Confluent {
                path: p.clone(),
                op_id: *op_id,
            },
            AbsVal::Confluent { path: p, op_id: o2 } if o2 == op_id => AbsVal::Confluent {
                path: p.clone(),
                op_id: *op_id,
            },
            other => {
                acc.mark_excl(other);
                AbsVal::Unknown
            }
        },
        FieldTrie::Leaf(FieldAccess::ArrayIndexed { reads, writes }) => match val {
            AbsVal::Origin(p) => {
                if !reads.is_empty() {
                    acc.array_reads
                        .entry(p.clone())
                        .and_modify(|cur| *cur = cur.union(reads))
                        .or_insert_with(|| reads.clone());
                }
                if writes.is_empty() {
                    AbsVal::Origin(p.clone())
                } else {
                    AbsVal::ArrayMod {
                        path: p.clone(),
                        reads: reads.clone(),
                        writes: writes.clone(),
                    }
                }
            }
            AbsVal::ArrayMod {
                path: p,
                reads: r0,
                writes: w0,
            } => {
                let nr = r0.union(reads);
                let nw = w0.union(writes);
                if nw.is_all() {
                    acc.writes_excl.insert(p.clone());
                    AbsVal::Unknown
                } else {
                    AbsVal::ArrayMod {
                        path: p.clone(),
                        reads: nr,
                        writes: nw,
                    }
                }
            }
            other => {
                acc.mark_excl(other);
                AbsVal::Unknown
            }
        },
        FieldTrie::Leaf(FieldAccess::ExclusiveWrite) => {
            acc.mark_excl(val);
            AbsVal::Unknown
        }
        FieldTrie::Node {
            data,
            ctor_idx,
            fields,
        } => match val {
            AbsVal::Origin(base) => {
                let out_fields: Vec<AbsVal> = fields
                    .iter()
                    .enumerate()
                    .map(|(fi, ft)| {
                        let mut p = base.clone();
                        p.push(fi);
                        apply_trie_to_absval(ft, &AbsVal::Origin(p), acc)
                    })
                    .collect();
                AbsVal::Ctor {
                    data: *data,
                    ctor_idx: *ctor_idx,
                    fields: out_fields,
                }
            }
            AbsVal::Ctor {
                data: d2,
                ctor_idx: c2,
                fields: vf,
            } if d2 == data && c2 == ctor_idx && vf.len() == fields.len() => {
                let out_fields: Vec<AbsVal> = fields
                    .iter()
                    .zip(vf.iter())
                    .map(|(ft, fv)| apply_trie_to_absval(ft, fv, acc))
                    .collect();
                AbsVal::Ctor {
                    data: *data,
                    ctor_idx: *ctor_idx,
                    fields: out_fields,
                }
            }
            other => {
                acc.mark_excl(other);
                AbsVal::Unknown
            }
        },
    }
}

/// Extract a sound `FieldTrie` from the abstract return value `st_out` and recorded `EffectAcc`.
fn extract_trie_from_state_out(
    st_out: &AbsVal,
    acc: &EffectAcc,
    path: &mut FieldPath,
    max_depth: usize,
) -> FieldTrie {
    match st_out {
        AbsVal::Origin(p) if p == path => {
            if acc.is_excl_overlapping(path) {
                FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
            } else if acc.is_read_overlapping(path) {
                FieldTrie::Leaf(FieldAccess::ReadOnly)
            } else if let Some(ar) = acc.array_reads.get(path)
                && !ar.is_empty()
            {
                if ar.is_all() {
                    FieldTrie::Leaf(FieldAccess::ReadOnly)
                } else {
                    FieldTrie::Leaf(FieldAccess::ArrayIndexed {
                        reads: ar.clone(),
                        writes: IndexSet::Empty,
                    })
                }
            } else {
                FieldTrie::Leaf(FieldAccess::Untouched)
            }
        }
        AbsVal::Confluent { path: cp, op_id } if cp == path => {
            if acc.is_excl_overlapping(path) || acc.is_read_overlapping(path) {
                FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
            } else {
                FieldTrie::Leaf(FieldAccess::ConfluentWrite(*op_id))
            }
        }
        AbsVal::ArrayMod {
            path: ap,
            reads,
            writes,
        } if ap == path => {
            if acc.is_excl_overlapping(path) || acc.is_read_overlapping(path) || writes.is_all() {
                FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
            } else {
                let total_reads = match acc.array_reads.get(path) {
                    Some(ar) => reads.union(ar),
                    None => reads.clone(),
                };
                FieldTrie::Leaf(FieldAccess::ArrayIndexed {
                    reads: total_reads,
                    writes: writes.clone(),
                })
            }
        }
        AbsVal::Ctor {
            data,
            ctor_idx,
            fields,
        } if path.len() < max_depth => {
            let mut children = Vec::with_capacity(fields.len());
            for (fi, f) in fields.iter().enumerate() {
                path.push(fi);
                children.push(extract_trie_from_state_out(f, acc, path, max_depth));
                path.pop();
            }
            FieldTrie::Node {
                data: *data,
                ctor_idx: *ctor_idx,
                fields: children,
            }
            .normalize()
        }
        _ => FieldTrie::Leaf(FieldAccess::ExclusiveWrite),
    }
}

/// Analyze one expression's footprint & cost on a specific state variable at `state_env_pos`
/// inside `env_template` (where non-state slots carry `AbsVal::Idx(VarPlus)` for symbolic bounds).
fn analyze_expr_footprint(
    ctx: &AnalyzerCtx<'_>,
    expr: IrId,
    env_template: &[AbsVal],
    state_env_pos: usize,
) -> (StateRetShape, FieldTrie, IrCost, bool) {
    let mut env = env_template.to_vec();
    env[state_env_pos] = AbsVal::Origin(Vec::new());
    let mut acc = EffectAcc::new();
    let ret_val = ctx.eval_abs(expr, &mut env, &mut acc, 0);
    let (shape, st_out) = match ret_val {
        AbsVal::Pair(st, side) => {
            acc.mark_read(&side);
            (StateRetShape::PairFst, *st)
        }
        other => (StateRetShape::Direct, other),
    };
    let mut path = Vec::new();
    let trie = extract_trie_from_state_out(&st_out, &acc, &mut path, ctx.cfg.max_trie_depth);
    (shape, trie, acc.cost, acc.has_barrier)
}

/// Compute bottom-up interprocedural `FnSummary` for every compiled callable in `arena`
/// via bounded monotonic fixed-point iteration over the closed call graph.
#[allow(clippy::type_complexity)]
fn compute_interprocedural_summaries(
    arena: &IrArena,
    slot_layers: &BTreeMap<SlotPath, Vec<IrId>>,
    confluent_ops: &[ConfluentOpInfo],
    cfg: AutoParConfig,
) -> (
    HashMap<CallKey, FnSummary>,
    HashMap<u32, u32>,
    HashMap<u32, u32>,
    BTreeMap<SlotPath, Vec<FnSummary>>,
) {
    let mut name_to_id: HashMap<String, u32> = HashMap::new();
    for (idx, s) in arena.strings.iter().enumerate() {
        name_to_id.insert(s.as_ref().to_string(), idx as u32);
    }

    let mut top_layer_of_slot: HashMap<u32, u32> = HashMap::new();
    let mut callables: Vec<(SlotPath, CallKey, IrId)> = Vec::new();
    for (sp, layers) in slot_layers {
        let sym = sp.env_symbol();
        let Some(&sid) = name_to_id.get(&sym) else {
            continue;
        };
        if !layers.is_empty() {
            top_layer_of_slot.insert(sid, (layers.len() - 1) as u32);
        }
        for (li, &root) in layers.iter().enumerate() {
            if root != IrId::ERASED {
                callables.push((
                    sp.clone(),
                    CallKey {
                        slot: sid,
                        layer: li as u32,
                    },
                    root,
                ));
            }
        }
    }

    let mut confluent_by_slot: HashMap<u32, u32> = HashMap::new();
    for (op_id, cop) in confluent_ops.iter().enumerate() {
        for alias in &cop.op_aliases {
            if let Some(&sid) = name_to_id.get(&alias.env_symbol()) {
                confluent_by_slot.insert(sid, op_id as u32);
            }
        }
        if let Some(&sid) = name_to_id.get(&cop.op_slot.env_symbol()) {
            confluent_by_slot.insert(sid, op_id as u32);
        }
    }

    // Initialize bottom summaries (`Tiny(0)`, no barrier, `Untouched`).
    let mut summaries: HashMap<CallKey, FnSummary> = HashMap::new();
    for &(_, key, root) in &callables {
        let (arity, is_rec) = match arena.node(root) {
            IrNode::Lam { params, .. } => (
                arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count(),
                false,
            ),
            IrNode::Rec { params, .. } => (
                arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count(),
                true,
            ),
            _ => (0, false),
        };
        summaries.insert(
            key,
            FnSummary {
                runtime_arity: arity,
                cost: if is_rec {
                    IrCost::Loop(0)
                } else {
                    IrCost::ZERO
                },
                has_barrier: false,
                state_transforms: Vec::new(),
                param_reads: vec![false; arity],
                confluent_op_id: confluent_by_slot.get(&key.slot).copied(),
            },
        );
    }

    // Monotonic bottom-up fixed-point iteration (height-4 lattice converges in <= 4 rounds!).
    for _round in 0..MAX_FIXED_POINT_ROUNDS {
        let mut changed = false;
        let snapshot = summaries.clone();
        let ctx = AnalyzerCtx {
            arena,
            top_layer_of_slot: &top_layer_of_slot,
            summaries: &snapshot,
            confluent_by_slot: &confluent_by_slot,
            cfg,
        };
        for &(_, key, root) in &callables {
            let next = analyze_one_callable(&ctx, key, root);
            if summaries.get(&key) != Some(&next) {
                summaries.insert(key, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out_by_slot: BTreeMap<SlotPath, Vec<FnSummary>> = BTreeMap::new();
    for (sp, layers) in slot_layers {
        let Some(&sid) = name_to_id.get(&sp.env_symbol()) else {
            continue;
        };
        let mut v = Vec::with_capacity(layers.len());
        for li in 0..layers.len() {
            let k = CallKey {
                slot: sid,
                layer: li as u32,
            };
            if let Some(s) = summaries.get(&k) {
                v.push(s.clone());
            } else {
                v.push(FnSummary {
                    runtime_arity: 0,
                    cost: IrCost::ZERO,
                    has_barrier: false,
                    state_transforms: Vec::new(),
                    param_reads: Vec::new(),
                    confluent_op_id: None,
                });
            }
        }
        out_by_slot.insert(sp.clone(), v);
    }
    (summaries, top_layer_of_slot, confluent_by_slot, out_by_slot)
}

fn analyze_one_callable(ctx: &AnalyzerCtx<'_>, key: CallKey, root: IrId) -> FnSummary {
    let confluent_op_id = ctx.confluent_by_slot.get(&key.slot).copied();
    let (body, runtime_arity, is_rec) = match ctx.arena.node(root) {
        IrNode::Lam { params, body } => (
            body,
            ctx.arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count(),
            false,
        ),
        IrNode::Rec { params, body } => (
            body,
            ctx.arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count(),
            true,
        ),
        _ => {
            let mut env = Vec::new();
            let mut acc = EffectAcc::new();
            let _ = ctx.eval_abs(root, &mut env, &mut acc, 0);
            return FnSummary {
                runtime_arity: 0,
                cost: acc.cost,
                has_barrier: acc.has_barrier,
                state_transforms: Vec::new(),
                param_reads: Vec::new(),
                confluent_op_id,
            };
        }
    };

    // Build baseline env template: for `Rec`, slot 0 is `self_rec` (`Unknown`), followed by params `0..runtime_arity`.
    let base_offset = usize::from(is_rec);
    let mut env_template = Vec::with_capacity(base_offset + runtime_arity);
    if is_rec {
        env_template.push(AbsVal::Unknown);
    }
    for p in 0..runtime_arity {
        env_template.push(AbsVal::Idx(AbsIdx::VarPlus {
            var: p as u32,
            off: 0,
        }));
    }

    let mut total_cost = if is_rec {
        IrCost::Loop(0)
    } else {
        IrCost::ZERO
    };
    let mut any_barrier = false;
    let mut state_transforms = Vec::new();
    let mut param_reads = vec![false; runtime_arity];

    if runtime_arity == 0 {
        let mut env = env_template;
        let mut acc = EffectAcc::new();
        let _ = ctx.eval_abs(body, &mut env, &mut acc, 0);
        total_cost = total_cost.join(acc.cost);
        any_barrier |= acc.has_barrier;
    } else {
        for p in 0..runtime_arity {
            let (shape, trie, cost, barrier) =
                analyze_expr_footprint(ctx, body, &env_template, base_offset + p);
            total_cost = total_cost.join(cost);
            any_barrier |= barrier;
            // Detect whether param `p` was actually read/used at all:
            let mut env_chk = env_template.clone();
            env_chk[base_offset + p] = AbsVal::Origin(Vec::new());
            let mut acc_chk = EffectAcc::new();
            let rv_chk = ctx.eval_abs(body, &mut env_chk, &mut acc_chk, 0);
            acc_chk.mark_read(&rv_chk);
            param_reads[p] = !acc_chk.reads.is_empty()
                || !acc_chk.writes_excl.is_empty()
                || !acc_chk.array_reads.is_empty();

            // Record structured state transforms (not bare `ExclusiveWrite` unless a genuine state pass!).
            if !matches!(trie, FieldTrie::Leaf(FieldAccess::ExclusiveWrite)) {
                state_transforms.push(ParamStateEffect {
                    param_idx: p,
                    ret_shape: shape,
                    trie,
                });
            }
        }
    }

    FnSummary {
        runtime_arity,
        cost: total_cost,
        has_barrier: any_barrier,
        state_transforms,
        param_reads,
        confluent_op_id,
    }
}

// =============================================================================
// 4. Phase P2: Confluent-Aware DAG Scheduler & `IrNode::ParState` Rewriter
// =============================================================================

/// Collect free runtime variable indices (0-based de Bruijn) referenced inside `root`.
fn collect_free_vars(arena: &IrArena, root: IrId) -> HashSet<u32> {
    let mut free = HashSet::new();
    let mut stack = vec![(root, 0u32)];
    while let Some((id, d)) = stack.pop() {
        match arena.node(id) {
            IrNode::Var(idx) => {
                if let Some(f) = idx.checked_sub(d) {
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
                    .count() as u32;
                stack.push((body, d + live));
            }
            IrNode::Rec { params, body } => {
                let live = arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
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
                let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                stack.push((body, d + add));
            }
            IrNode::Match { scrut, arms } => {
                stack.push((scrut, d));
                for a in arena.arm_slice(arms) {
                    let live = arena
                        .own_slice(a.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    stack.push((a.body, d + live));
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
                stack.push((cont, d + 1 + u32::from(!obs_erased)));
            }
            IrNode::Lazy { body } | IrNode::Force(body) => stack.push((body, d)),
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
                    if let Some(f) = v.checked_sub(d) {
                        free.insert(f);
                    }
                }
                for br in &p.branches {
                    stack.push((br.expr, d + 1));
                }
                stack.push((p.cont, d + 1 + p.side_owns.len() as u32));
            }
            _ => {}
        }
    }
    free
}

/// Remap free variables in `root` using absolute de Bruijn levels:
/// a free var `db >= cutoff` has old level `old_depth - 1 - (db - cutoff)`, mapped via `level_map`
/// to `new_level`, producing new index `cutoff + (new_depth - 1 - new_level)`.
fn remap_ir_levels(
    arena: &mut IrArena,
    root: IrId,
    old_depth: u32,
    new_depth: u32,
    level_map: &HashMap<u32, u32>,
    cutoff: u32,
) -> Result<IrId, ObjError> {
    match arena.node(root) {
        IrNode::Erased
        | IrNode::Unreachable
        | IrNode::StaticRef(_)
        | IrNode::Slot(_)
        | IrNode::Layer { .. }
        | IrNode::Builtin(_)
        | IrNode::Unit
        | IrNode::Bool(_)
        | IrNode::Int(_, _) => Ok(root),
        IrNode::Var(idx) => {
            if idx < cutoff {
                return Ok(root);
            }
            let rel = idx - cutoff;
            let old_lvl = old_depth
                .checked_sub(rel + 1)
                .ok_or_else(|| ObjError::ResourceLimitExceeded("autopar remap underflow".into()))?;
            let new_lvl = *level_map.get(&old_lvl).ok_or_else(|| {
                ObjError::ResourceLimitExceeded(format!("autopar remap missing level {old_lvl}"))
            })?;
            let new_idx = cutoff + (new_depth - 1 - new_lvl);
            arena.push_node(IrNode::Var(new_idx))
        }
        IrNode::Prim { op, args } => {
            let ids: Vec<IrId> = arena.id_slice(args).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(remap_ir_levels(
                    arena, id, old_depth, new_depth, level_map, cutoff,
                )?);
            }
            let r = arena.push_ids(&out)?;
            arena.push_node(IrNode::Prim { op, args: r })
        }
        IrNode::Lam { params, body } => {
            let live = arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count() as u32;
            let nb = remap_ir_levels(arena, body, old_depth, new_depth, level_map, cutoff + live)?;
            arena.push_node(IrNode::Lam { params, body: nb })
        }
        IrNode::Rec { params, body } => {
            let live = arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count() as u32;
            let nb = remap_ir_levels(
                arena,
                body,
                old_depth,
                new_depth,
                level_map,
                cutoff + 1 + live,
            )?;
            arena.push_node(IrNode::Rec { params, body: nb })
        }
        IrNode::App { fun, args, is_tail } => {
            let nf = remap_ir_levels(arena, fun, old_depth, new_depth, level_map, cutoff)?;
            let ids: Vec<IrId> = arena.id_slice(args).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(remap_ir_levels(
                    arena, id, old_depth, new_depth, level_map, cutoff,
                )?);
            }
            let r = arena.push_ids(&out)?;
            arena.push_node(IrNode::App {
                fun: nf,
                args: r,
                is_tail,
            })
        }
        IrNode::Let { own, val, body } => {
            let nv = remap_ir_levels(arena, val, old_depth, new_depth, level_map, cutoff)?;
            let nb = remap_ir_levels(arena, body, old_depth, new_depth, level_map, cutoff + 1)?;
            arena.push_node(IrNode::Let {
                own,
                val: nv,
                body: nb,
            })
        }
        IrNode::Pair { fst, snd } => {
            let nf = remap_ir_levels(arena, fst, old_depth, new_depth, level_map, cutoff)?;
            let ns = remap_ir_levels(arena, snd, old_depth, new_depth, level_map, cutoff)?;
            arena.push_node(IrNode::Pair { fst: nf, snd: ns })
        }
        IrNode::LetPair {
            own1,
            own2,
            scrut,
            body,
        } => {
            let ns = remap_ir_levels(arena, scrut, old_depth, new_depth, level_map, cutoff)?;
            let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
            let nb = remap_ir_levels(arena, body, old_depth, new_depth, level_map, cutoff + add)?;
            arena.push_node(IrNode::LetPair {
                own1,
                own2,
                scrut: ns,
                body: nb,
            })
        }
        IrNode::Ctor {
            data,
            ctor_idx,
            fields,
        } => {
            let ids: Vec<IrId> = arena.id_slice(fields).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(remap_ir_levels(
                    arena, id, old_depth, new_depth, level_map, cutoff,
                )?);
            }
            let r = arena.push_ids(&out)?;
            arena.push_node(IrNode::Ctor {
                data,
                ctor_idx,
                fields: r,
            })
        }
        IrNode::Match { scrut, arms } => {
            let ns = remap_ir_levels(arena, scrut, old_depth, new_depth, level_map, cutoff)?;
            let arm_list: Vec<IrArm> = arena.arm_slice(arms).to_vec();
            let mut out = Vec::with_capacity(arm_list.len());
            for a in arm_list {
                let live = arena
                    .own_slice(a.field_owns)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                let nb = remap_ir_levels(
                    arena,
                    a.body,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff + live,
                )?;
                out.push(IrArm {
                    ctor_idx: a.ctor_idx,
                    field_owns: a.field_owns,
                    body: nb,
                });
            }
            let r = arena.push_arms(&out)?;
            arena.push_node(IrNode::Match { scrut: ns, arms: r })
        }
        IrNode::If {
            cond,
            then_br,
            else_br,
        } => {
            let nc = remap_ir_levels(arena, cond, old_depth, new_depth, level_map, cutoff)?;
            let nt = remap_ir_levels(arena, then_br, old_depth, new_depth, level_map, cutoff)?;
            let ne = remap_ir_levels(arena, else_br, old_depth, new_depth, level_map, cutoff)?;
            arena.push_node(IrNode::If {
                cond: nc,
                then_br: nt,
                else_br: ne,
            })
        }
        IrNode::Borrow {
            target,
            obs,
            cont,
            target_own,
            obs_own,
            obs_erased,
        } => {
            let nt = remap_ir_levels(arena, target, old_depth, new_depth, level_map, cutoff)?;
            let no = if obs_erased {
                IrId::ERASED
            } else {
                remap_ir_levels(arena, obs, old_depth, new_depth, level_map, cutoff + 1)?
            };
            let nc = remap_ir_levels(
                arena,
                cont,
                old_depth,
                new_depth,
                level_map,
                cutoff + 1 + u32::from(!obs_erased),
            )?;
            arena.push_node(IrNode::Borrow {
                target: nt,
                obs: no,
                cont: nc,
                target_own,
                obs_own,
                obs_erased,
            })
        }
        IrNode::Lazy { body } => {
            let nb = remap_ir_levels(arena, body, old_depth, new_depth, level_map, cutoff)?;
            arena.push_node(IrNode::Lazy { body: nb })
        }
        IrNode::Force(inner) => {
            let ni = remap_ir_levels(arena, inner, old_depth, new_depth, level_map, cutoff)?;
            arena.push_node(IrNode::Force(ni))
        }
        IrNode::TryAlt { primary, fallback } => {
            let np = remap_ir_levels(arena, primary, old_depth, new_depth, level_map, cutoff)?;
            let nf = remap_ir_levels(arena, fallback, old_depth, new_depth, level_map, cutoff)?;
            arena.push_node(IrNode::TryAlt {
                primary: np,
                fallback: nf,
            })
        }
        IrNode::ParState { plan } => {
            let orig = arena.par_plan(plan).clone();
            let ns = remap_ir_levels(
                arena,
                orig.state_in,
                old_depth,
                new_depth,
                level_map,
                cutoff,
            )?;
            let mut new_branches = Vec::with_capacity(orig.branches.len());
            for br in orig.branches {
                let ne =
                    remap_ir_levels(arena, br.expr, old_depth, new_depth, level_map, cutoff + 1)?;
                let mut fset: Vec<u32> = collect_free_vars(arena, ne)
                    .into_iter()
                    .filter_map(|v| v.checked_sub(1))
                    .collect();
                fset.sort_unstable();
                new_branches.push(IrParBranch {
                    expr: ne,
                    input_proj: br.input_proj,
                    ret_shape: br.ret_shape,
                    branch_state_own: br.branch_state_own,
                    free_outer_vars: fset,
                });
            }
            let remap_bound = |v: u32| -> Option<SymBound> {
                let old_lvl = old_depth.checked_sub(v + 1)?;
                let new_lvl = *level_map.get(&old_lvl)?;
                Some(SymBound::VarPlus {
                    outer_db: new_depth - 1 - new_lvl,
                    off: 0,
                })
            };
            let njoin = remap_join_plan(&orig.join, &remap_bound);
            let cont_add = 1 + orig.side_owns.len() as u32;
            let nc = remap_ir_levels(
                arena,
                orig.cont,
                old_depth,
                new_depth,
                level_map,
                cutoff + cont_add,
            )?;
            let pid = arena.push_par_plan(IrParPlan {
                state_in: ns,
                state_in_linear: orig.state_in_linear,
                empty_slots: orig.empty_slots,
                branches: new_branches,
                join: njoin,
                cont: nc,
                state_own: orig.state_own,
                side_owns: orig.side_owns,
            })?;
            arena.push_node(IrNode::ParState { plan: pid })
        }
    }
}

fn remap_join_plan<F>(jp: &JoinPlan, f: &F) -> JoinPlan
where
    F: Fn(u32) -> Option<SymBound>,
{
    match jp {
        JoinPlan::KeepInput => JoinPlan::KeepInput,
        JoinPlan::TakeBranch(b) => JoinPlan::TakeBranch(*b),
        JoinPlan::ConfluentFold { op_slot, branches } => JoinPlan::ConfluentFold {
            op_slot: *op_slot,
            branches: branches.clone(),
        },
        JoinPlan::ArrayDisjointMerge {
            base_branch,
            patches,
        } => JoinPlan::ArrayDisjointMerge {
            base_branch: *base_branch,
            patches: patches
                .iter()
                .map(|(b, p)| (*b, remap_patch_spec(p, f)))
                .collect(),
        },
        JoinPlan::StitchCtor {
            data,
            ctor_idx,
            fields,
        } => JoinPlan::StitchCtor {
            data: *data,
            ctor_idx: *ctor_idx,
            fields: fields.iter().map(|c| remap_join_plan(c, f)).collect(),
        },
    }
}

fn remap_patch_spec<F>(ps: &ArrayPatchSpec, f: &F) -> ArrayPatchSpec
where
    F: Fn(u32) -> Option<SymBound>,
{
    match ps {
        ArrayPatchSpec::Range { lo, hi } => ArrayPatchSpec::Range {
            lo: remap_sym_bound(*lo, f).unwrap_or(*lo),
            hi: remap_sym_bound(*hi, f).unwrap_or(*hi),
        },
        ArrayPatchSpec::Stride { stride, rem } => ArrayPatchSpec::Stride {
            stride: *stride,
            rem: *rem,
        },
        ArrayPatchSpec::Multi(v) => {
            ArrayPatchSpec::Multi(v.iter().map(|x| remap_patch_spec(x, f)).collect())
        }
    }
}

/// One step extracted from a sequential `Let`/`LetPair` chain.
#[derive(Clone, Debug)]
enum ChainItem {
    StateStep {
        /// Original step index (0-based among state steps for deterministic tie-breaking & conflict logs).
        step_idx: usize,
        /// Original IR expression (relative to `orig_depth`).
        expr: IrId,
        /// Original env depth where `expr` was evaluated.
        orig_depth: u32,
        /// Absolute level of the incoming state variable consumed by `expr`.
        in_state_lvl: u32,
        /// Absolute level of the new state variable bound by this step.
        out_state_lvl: u32,
        /// Ownership of the bound state variable.
        state_own: IrOwn,
        /// Optional `(side_ret_lvl, side_own)` for `LetPair (state, side)`.
        side_ret: Option<(u32, IrOwn)>,
        /// Free variable levels (excluding `in_state_lvl`) referenced by `expr`.
        dep_levels: HashSet<u32>,
        /// Inferred footprint on `in_state_lvl` (with `SymBound.outer_db` storing absolute levels!).
        trie: FieldTrie,
        cost: IrCost,
        has_barrier: bool,
    },
    PureLet {
        expr: IrId,
        orig_depth: u32,
        out_lvl: u32,
        own: IrOwn,
        dep_levels: HashSet<u32>,
    },
}

struct Rewriter<'a> {
    arena: &'a mut IrArena,
    top_layer_of_slot: &'a HashMap<u32, u32>,
    summaries: &'a HashMap<CallKey, FnSummary>,
    confluent_by_slot: &'a HashMap<u32, u32>,
    confluent_op_strs: Vec<(u32, u32)>, // (op_slot_str_id, empty_slot_str_id)
    cfg: AutoParConfig,
    stats: AutoParStats,
}

impl<'a> Rewriter<'a> {
    fn rewrite(&mut self, id: IrId, depth: u32) -> Result<IrId, ObjError> {
        match self.arena.node(id) {
            IrNode::Let { .. } | IrNode::LetPair { .. } => self.rewrite_chain(id, depth),
            IrNode::Lam { params, body } => {
                let live = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                let nb = self.rewrite(body, depth + live)?;
                if nb == body {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::Lam { params, body: nb })
                }
            }
            IrNode::Rec { params, body } => {
                let live = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                let nb = self.rewrite(body, depth + 1 + live)?;
                if nb == body {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::Rec { params, body: nb })
                }
            }
            IrNode::Borrow {
                target,
                obs,
                cont,
                target_own,
                obs_own,
                obs_erased,
            } => {
                let nt = self.rewrite(target, depth)?;
                let no = if obs_erased {
                    IrId::ERASED
                } else {
                    self.rewrite(obs, depth + 1)?
                };
                let nc = self.rewrite(cont, depth + 1 + u32::from(!obs_erased))?;
                if nt == target && no == obs && nc == cont {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::Borrow {
                        target: nt,
                        obs: no,
                        cont: nc,
                        target_own,
                        obs_own,
                        obs_erased,
                    })
                }
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                let nc = self.rewrite(cond, depth)?;
                let nt = self.rewrite(then_br, depth)?;
                let ne = self.rewrite(else_br, depth)?;
                if nc == cond && nt == then_br && ne == else_br {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::If {
                        cond: nc,
                        then_br: nt,
                        else_br: ne,
                    })
                }
            }
            IrNode::Match { scrut, arms } => {
                let ns = self.rewrite(scrut, depth)?;
                let arm_list: Vec<IrArm> = self.arena.arm_slice(arms).to_vec();
                let mut changed = ns != scrut;
                let mut new_arms = Vec::with_capacity(arm_list.len());
                for a in arm_list {
                    let live = self
                        .arena
                        .own_slice(a.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    let nb = self.rewrite(a.body, depth + live)?;
                    if nb != a.body {
                        changed = true;
                    }
                    new_arms.push(IrArm {
                        ctor_idx: a.ctor_idx,
                        field_owns: a.field_owns,
                        body: nb,
                    });
                }
                if !changed {
                    Ok(id)
                } else {
                    let r = self.arena.push_arms(&new_arms)?;
                    self.arena.push_node(IrNode::Match { scrut: ns, arms: r })
                }
            }
            _ => Ok(id),
        }
    }

    fn analyze_step_at_depth(
        &self,
        expr: IrId,
        depth: u32,
        state_lvl: u32,
    ) -> (StateRetShape, FieldTrie, IrCost, bool) {
        let mut env_template = Vec::with_capacity(depth as usize);
        for lvl in 0..depth {
            // Store absolute level `lvl` in `VarPlus.var` so remapping after wave reordering is exact!
            env_template.push(AbsVal::Idx(AbsIdx::VarPlus { var: lvl, off: 0 }));
        }
        let ctx = AnalyzerCtx {
            arena: self.arena,
            top_layer_of_slot: self.top_layer_of_slot,
            summaries: self.summaries,
            confluent_by_slot: self.confluent_by_slot,
            cfg: self.cfg,
        };
        analyze_expr_footprint(&ctx, expr, &env_template, state_lvl as usize)
    }

    fn expr_has_barrier(&self, expr: IrId, depth: u32) -> bool {
        let mut env = vec![AbsVal::Unknown; depth as usize];
        let mut acc = EffectAcc::new();
        let ctx = AnalyzerCtx {
            arena: self.arena,
            top_layer_of_slot: self.top_layer_of_slot,
            summaries: self.summaries,
            confluent_by_slot: self.confluent_by_slot,
            cfg: self.cfg,
        };
        let _ = ctx.eval_abs(expr, &mut env, &mut acc, 0);
        acc.has_barrier
    }

    /// Detect and rewrite a sequential state-threading `Let`/`LetPair` chain starting at `id`.
    fn rewrite_chain(&mut self, start_id: IrId, start_depth: u32) -> Result<IrId, ObjError> {
        // Check if `start_id` begins a state-threading chain on some live variable `init_state_lvl`.
        let first_val = match self.arena.node(start_id) {
            IrNode::Let { val, .. } => val,
            IrNode::LetPair { scrut, own1, .. } if own1 != IrOwn::Erased => scrut,
            _ => return self.rewrite_single_binding(start_id, start_depth),
        };
        let first_free: Vec<u32> = {
            let mut v: Vec<u32> = collect_free_vars(self.arena, first_val)
                .into_iter()
                .filter_map(|db| start_depth.checked_sub(db + 1))
                .collect();
            v.sort_unstable();
            v.reverse(); // prefer innermost bound candidate state var first
            v
        };
        let expected_shape = match self.arena.node(start_id) {
            IrNode::Let { .. } => StateRetShape::Direct,
            IrNode::LetPair { .. } => StateRetShape::PairFst,
            _ => unreachable!(),
        };
        let mut init_state_lvl: Option<u32> = None;
        for cand_lvl in first_free {
            // Candidate state var must NOT remain live in `body` after step 0 consumes it!
            let (body_id, body_add) = match self.arena.node(start_id) {
                IrNode::Let { body, .. } => (body, 1u32),
                IrNode::LetPair {
                    body, own1, own2, ..
                } => (
                    body,
                    u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased),
                ),
                _ => unreachable!(),
            };
            let body_free_lvls: HashSet<u32> = collect_free_vars(self.arena, body_id)
                .into_iter()
                .filter_map(|db| (start_depth + body_add).checked_sub(db + 1))
                .collect();
            if body_free_lvls.contains(&cand_lvl) {
                continue;
            }
            let (shape, trie, _, _) = self.analyze_step_at_depth(first_val, start_depth, cand_lvl);
            if shape == expected_shape
                && !matches!(trie, FieldTrie::Leaf(FieldAccess::ExclusiveWrite))
            {
                init_state_lvl = Some(cand_lvl);
                break;
            }
        }
        let Some(init_lvl) = init_state_lvl else {
            return self.rewrite_single_binding(start_id, start_depth);
        };

        // Greedily extract the maximal chain of state steps + interleaved pure non-state Lets!
        let mut items: Vec<ChainItem> = Vec::new();
        let mut cur = start_id;
        let mut cur_depth = start_depth;
        let mut cur_state_lvl = init_lvl;
        let mut state_step_count = 0usize;

        loop {
            match self.arena.node(cur) {
                IrNode::Let { own, val, body } => {
                    let fvars = collect_free_vars(self.arena, val);
                    let dep_lvls: HashSet<u32> = fvars
                        .into_iter()
                        .filter_map(|db| cur_depth.checked_sub(db + 1))
                        .collect();
                    let body_lvls: HashSet<u32> = collect_free_vars(self.arena, body)
                        .into_iter()
                        .filter_map(|db| (cur_depth + 1).checked_sub(db + 1))
                        .collect();
                    if dep_lvls.contains(&cur_state_lvl) {
                        if body_lvls.contains(&cur_state_lvl) {
                            break; // old state still live -> chain boundary
                        }
                        let (shape, trie, cost, has_barrier) =
                            self.analyze_step_at_depth(val, cur_depth, cur_state_lvl);
                        if shape != StateRetShape::Direct {
                            break;
                        }
                        let mut deps = dep_lvls;
                        deps.remove(&cur_state_lvl);
                        let out_lvl = cur_depth;
                        items.push(ChainItem::StateStep {
                            step_idx: state_step_count,
                            expr: val,
                            orig_depth: cur_depth,
                            in_state_lvl: cur_state_lvl,
                            out_state_lvl: out_lvl,
                            state_own: own,
                            side_ret: None,
                            dep_levels: deps,
                            trie,
                            cost,
                            has_barrier,
                        });
                        state_step_count += 1;
                        cur_state_lvl = out_lvl;
                        cur_depth += 1;
                        cur = body;
                    } else if !self.expr_has_barrier(val, cur_depth) {
                        let out_lvl = cur_depth;
                        items.push(ChainItem::PureLet {
                            expr: val,
                            orig_depth: cur_depth,
                            out_lvl,
                            own,
                            dep_levels: dep_lvls,
                        });
                        cur_depth += 1;
                        cur = body;
                    } else {
                        break;
                    }
                }
                IrNode::LetPair {
                    own1,
                    own2,
                    scrut,
                    body,
                } if own1 != IrOwn::Erased => {
                    let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                    let fvars = collect_free_vars(self.arena, scrut);
                    let dep_lvls: HashSet<u32> = fvars
                        .into_iter()
                        .filter_map(|db| cur_depth.checked_sub(db + 1))
                        .collect();
                    let body_lvls: HashSet<u32> = collect_free_vars(self.arena, body)
                        .into_iter()
                        .filter_map(|db| (cur_depth + add).checked_sub(db + 1))
                        .collect();
                    if !dep_lvls.contains(&cur_state_lvl) || body_lvls.contains(&cur_state_lvl) {
                        break;
                    }
                    let (shape, trie, cost, has_barrier) =
                        self.analyze_step_at_depth(scrut, cur_depth, cur_state_lvl);
                    if shape != StateRetShape::PairFst {
                        break;
                    }
                    let mut deps = dep_lvls;
                    deps.remove(&cur_state_lvl);
                    let out_state_lvl = cur_depth;
                    let side_ret = if own2 != IrOwn::Erased {
                        Some((cur_depth + 1, own2))
                    } else {
                        None
                    };
                    items.push(ChainItem::StateStep {
                        step_idx: state_step_count,
                        expr: scrut,
                        orig_depth: cur_depth,
                        in_state_lvl: cur_state_lvl,
                        out_state_lvl,
                        state_own: own1,
                        side_ret,
                        dep_levels: deps,
                        trie,
                        cost,
                        has_barrier,
                    });
                    state_step_count += 1;
                    cur_state_lvl = out_state_lvl;
                    cur_depth += add;
                    cur = body;
                }
                _ => break,
            }
        }

        if state_step_count < 2 {
            return self.rewrite_single_binding(start_id, start_depth);
        }

        // Recursively optimize the tail expression first (in its original `cur_depth`!).
        let tail_ir = self.rewrite(cur, cur_depth)?;

        // Schedule `items` into topological waves (hoisting ready `PureLet`s ahead of parallel waves).
        let n = items.len();
        let mut scheduled = vec![false; n];
        let mut available_lvls: HashSet<u32> = (0..start_depth).collect();
        // Record conflicts between every pair of state steps (once) for diagnostics.
        let mut conflicts_recorded: HashSet<(usize, usize)> = HashSet::new();

        enum ScheduledWave {
            PureLet(usize),
            SeqStep(usize),
            ParWave(Vec<usize>),
        }
        let mut waves: Vec<ScheduledWave> = Vec::new();
        let mut emitted_par = false;

        while scheduled.iter().any(|&s| !s) {
            // 1. Emit any ready `PureLet` items first so downstream state steps become immediately ready!
            let mut hoisted_pure = false;
            for i in 0..n {
                if scheduled[i] {
                    continue;
                }
                if let ChainItem::PureLet {
                    out_lvl,
                    dep_levels,
                    ..
                } = &items[i]
                    && dep_levels.iter().all(|l| available_lvls.contains(l))
                {
                    scheduled[i] = true;
                    available_lvls.insert(*out_lvl);
                    waves.push(ScheduledWave::PureLet(i));
                    hoisted_pure = true;
                }
            }
            if hoisted_pure {
                continue;
            }

            // 2. Collect all ready `StateStep` items (no unscheduled earlier conflicting/dependent step).
            let mut ready: Vec<usize> = Vec::new();
            for i in 0..n {
                if scheduled[i] {
                    continue;
                }
                let ChainItem::StateStep {
                    step_idx: si,
                    dep_levels,
                    trie: trie_i,
                    has_barrier: bar_i,
                    ..
                } = &items[i]
                else {
                    continue;
                };
                if !dep_levels.iter().all(|l| available_lvls.contains(l)) {
                    continue;
                }
                let mut blocked = false;
                for j in 0..i {
                    if scheduled[j] {
                        continue;
                    }
                    let ChainItem::StateStep {
                        step_idx: sj,
                        trie: trie_j,
                        has_barrier: bar_j,
                        ..
                    } = &items[j]
                    else {
                        continue;
                    };
                    if *bar_j || *bar_i {
                        if conflicts_recorded.insert((*sj, *si)) {
                            self.stats.serialized_conflicts.push(ConflictRecord {
                                step_a: *sj,
                                step_b: *si,
                                path: Vec::new(),
                                reason: "serialization barrier".into(),
                            });
                        }
                        blocked = true;
                        break;
                    }
                    if let Err((cpath, creason)) = trie_j.check_independent(trie_i) {
                        if conflicts_recorded.insert((*sj, *si)) {
                            self.stats.serialized_conflicts.push(ConflictRecord {
                                step_a: *sj,
                                step_b: *si,
                                path: cpath,
                                reason: creason,
                            });
                        }
                        blocked = true;
                        break;
                    }
                }
                if !blocked {
                    // Also check pairwise independence against steps already selected in `ready`!
                    let mut ok_with_ready = true;
                    for &rk in &ready {
                        if let ChainItem::StateStep {
                            trie: trie_k,
                            has_barrier: bar_k,
                            ..
                        } = &items[rk]
                            && (*bar_k || *bar_i || trie_k.check_independent(trie_i).is_err())
                        {
                            ok_with_ready = false;
                            break;
                        }
                    }
                    if ok_with_ready {
                        ready.push(i);
                    }
                }
            }

            if ready.is_empty() {
                // Fallback: pick earliest unscheduled item (guaranteed progress).
                let first = (0..n).find(|&i| !scheduled[i]).unwrap();
                scheduled[first] = true;
                match &items[first] {
                    ChainItem::PureLet { out_lvl, .. } => {
                        available_lvls.insert(*out_lvl);
                        waves.push(ScheduledWave::PureLet(first));
                    }
                    ChainItem::StateStep {
                        out_state_lvl,
                        side_ret,
                        ..
                    } => {
                        available_lvls.insert(*out_state_lvl);
                        if let Some((sl, _)) = side_ret {
                            available_lvls.insert(*sl);
                        }
                        waves.push(ScheduledWave::SeqStep(first));
                    }
                }
                continue;
            }

            if ready.len() >= 2 {
                // Check compositional cost heuristic: require >= 2 independent steps meeting threshold!
                let heavy_count = ready
                    .iter()
                    .filter(|&&idx| match &items[idx] {
                        ChainItem::StateStep { cost, .. } => {
                            cost.meets_threshold(self.cfg.par_cost_threshold)
                        }
                        _ => false,
                    })
                    .count();
                if heavy_count >= 2 {
                    for &idx in &ready {
                        scheduled[idx] = true;
                        if let ChainItem::StateStep {
                            out_state_lvl,
                            side_ret,
                            ..
                        } = &items[idx]
                        {
                            available_lvls.insert(*out_state_lvl);
                            if let Some((sl, _)) = side_ret {
                                available_lvls.insert(*sl);
                            }
                        }
                    }
                    emitted_par = true;
                    waves.push(ScheduledWave::ParWave(ready));
                    continue;
                } else {
                    self.stats.skipped_below_cost_threshold += 1;
                }
            }

            // Emit the earliest ready step sequentially.
            let first = ready[0];
            scheduled[first] = true;
            if let ChainItem::StateStep {
                out_state_lvl,
                side_ret,
                ..
            } = &items[first]
            {
                available_lvls.insert(*out_state_lvl);
                if let Some((sl, _)) = side_ret {
                    available_lvls.insert(*sl);
                }
            }
            waves.push(ScheduledWave::SeqStep(first));
        }

        if !emitted_par {
            // Nothing parallelized: preserve exact original chain structure, with rewritten tail!
            return self.rebuild_unchanged_chain(&items, tail_ir, start_depth);
        }

        // Reconstruct IR bottom-up through `waves` using exact absolute-level remapping!
        let mut level_map: HashMap<u32, u32> = (0..start_depth).map(|l| (l, l)).collect();
        let mut new_depth = start_depth;
        let mut cur_new_state_lvl = init_lvl;

        // Forward pass: build each wave's remapped expressions & track new level assignments!
        enum BuiltWave {
            PureLet {
                own: IrOwn,
                val: IrId,
            },
            SeqLet {
                own: IrOwn,
                val: IrId,
            },
            SeqLetPair {
                own1: IrOwn,
                own2: IrOwn,
                scrut: IrId,
            },
            ParState {
                state_in: IrId,
                state_in_linear: bool,
                empty_slots: Vec<u32>,
                branches: Vec<IrParBranch>,
                join: JoinPlan,
                state_own: IrOwn,
                side_owns: Vec<IrOwn>,
            },
        }
        let mut built: Vec<BuiltWave> = Vec::with_capacity(waves.len());

        for w in waves {
            match w {
                ScheduledWave::PureLet(idx) => {
                    let ChainItem::PureLet {
                        expr,
                        orig_depth,
                        out_lvl,
                        own,
                        ..
                    } = &items[idx]
                    else {
                        unreachable!()
                    };
                    let val =
                        remap_ir_levels(self.arena, *expr, *orig_depth, new_depth, &level_map, 0)?;
                    level_map.insert(*out_lvl, new_depth);
                    new_depth += 1;
                    built.push(BuiltWave::PureLet { own: *own, val });
                }
                ScheduledWave::SeqStep(idx) => {
                    let ChainItem::StateStep {
                        expr,
                        orig_depth,
                        in_state_lvl,
                        out_state_lvl,
                        state_own,
                        side_ret,
                        ..
                    } = &items[idx]
                    else {
                        unreachable!()
                    };
                    let mut step_map = level_map.clone();
                    step_map.insert(*in_state_lvl, cur_new_state_lvl);
                    let remapped =
                        remap_ir_levels(self.arena, *expr, *orig_depth, new_depth, &step_map, 0)?;
                    level_map.insert(*out_state_lvl, new_depth);
                    cur_new_state_lvl = new_depth;
                    new_depth += 1;
                    if let Some((side_lvl, side_own)) = *side_ret {
                        level_map.insert(side_lvl, new_depth);
                        new_depth += 1;
                        built.push(BuiltWave::SeqLetPair {
                            own1: *state_own,
                            own2: side_own,
                            scrut: remapped,
                        });
                    } else {
                        built.push(BuiltWave::SeqLet {
                            own: *state_own,
                            val: remapped,
                        });
                    }
                }
                ScheduledWave::ParWave(indices) => {
                    let wave_tries: Vec<FieldTrie> = indices
                        .iter()
                        .map(|&idx| match &items[idx] {
                            ChainItem::StateStep { trie, .. } => {
                                // Remap absolute levels in `SymBound` to current outer de Bruijn indices!
                                let remap_to_db = |abs_lvl: u32| -> Option<SymBound> {
                                    let nl = *level_map.get(&abs_lvl)?;
                                    Some(SymBound::VarPlus {
                                        outer_db: new_depth - 1 - nl,
                                        off: 0,
                                    })
                                };
                                trie.remap_vars(&remap_to_db)
                            }
                            _ => unreachable!(),
                        })
                        .collect();

                    let mut empty_slots: Vec<u32> = Vec::new();
                    let mut empty_slot_idx: HashMap<u32, usize> = HashMap::new();
                    let mut used_confluent = false;
                    let mut used_array_disjoint = false;

                    let (proj_plans, join) = build_proj_and_join(
                        &wave_tries,
                        &self.confluent_op_strs,
                        &mut empty_slots,
                        &mut empty_slot_idx,
                        &mut used_confluent,
                        &mut used_array_disjoint,
                    );

                    self.stats.inferred_forks += 1;
                    self.stats.parallelized_branches += indices.len();
                    if used_confluent {
                        self.stats.confluent_joins += 1;
                    }
                    if used_array_disjoint {
                        self.stats.array_disjoint_joins += 1;
                    }

                    let state_in_db = new_depth - 1 - cur_new_state_lvl;
                    let state_in = self.arena.push_node(IrNode::Var(state_in_db))?;

                    let mut branches = Vec::with_capacity(indices.len());
                    let mut side_owns = Vec::new();
                    let mut wave_state_own = IrOwn::Copy;
                    let mut new_side_bindings: Vec<u32> = Vec::new();
                    let mut wave_out_state_lvls: Vec<u32> = Vec::new();

                    for (bi, (&idx, proj)) in indices.iter().zip(proj_plans).enumerate() {
                        let _ = bi;
                        let ChainItem::StateStep {
                            expr,
                            orig_depth,
                            in_state_lvl,
                            out_state_lvl,
                            state_own,
                            side_ret,
                            ..
                        } = &items[idx]
                        else {
                            unreachable!()
                        };
                        if *state_own == IrOwn::Move {
                            wave_state_own = IrOwn::Move;
                        }
                        // Branch executes with `[outer_0..outer_{new_depth-1}, projected_state]`
                        // so `projected_state` is at level `new_depth` (`Var(0)`)!
                        let mut br_map = level_map.clone();
                        br_map.insert(*in_state_lvl, new_depth);
                        let br_expr = remap_ir_levels(
                            self.arena,
                            *expr,
                            *orig_depth,
                            new_depth + 1,
                            &br_map,
                            0,
                        )?;
                        let mut free_outer: Vec<u32> = collect_free_vars(self.arena, br_expr)
                            .into_iter()
                            .filter_map(|v| v.checked_sub(1))
                            .collect();
                        free_outer.sort_unstable();
                        free_outer.dedup();

                        let ret_shape = if let Some((slvl, sown)) = *side_ret {
                            side_owns.push(sown);
                            new_side_bindings.push(slvl);
                            StateRetShape::PairFst
                        } else {
                            StateRetShape::Direct
                        };
                        wave_out_state_lvls.push(*out_state_lvl);

                        branches.push(IrParBranch {
                            expr: br_expr,
                            input_proj: proj,
                            ret_shape,
                            branch_state_own: *state_own,
                            free_outer_vars: free_outer,
                        });
                    }

                    // Bind `merged_state` at `new_depth`, followed by each side return!
                    let merged_lvl = new_depth;
                    for old_st in wave_out_state_lvls {
                        level_map.insert(old_st, merged_lvl);
                    }
                    cur_new_state_lvl = merged_lvl;
                    new_depth += 1;
                    for old_side in new_side_bindings {
                        level_map.insert(old_side, new_depth);
                        new_depth += 1;
                    }

                    built.push(BuiltWave::ParState {
                        state_in,
                        state_in_linear: wave_state_own == IrOwn::Move,
                        empty_slots,
                        branches,
                        join,
                        state_own: wave_state_own,
                        side_owns,
                    });
                }
            }
        }

        // Remap the tail expression from `cur_depth` to `new_depth`!
        let mut tail_map = level_map;
        tail_map.insert(cur_state_lvl, cur_new_state_lvl);
        let mut acc_ir = remap_ir_levels(self.arena, tail_ir, cur_depth, new_depth, &tail_map, 0)?;

        // Fold waves bottom-up into nested `Let` / `LetPair` / `ParState` nodes!
        for bw in built.into_iter().rev() {
            acc_ir = match bw {
                BuiltWave::PureLet { own, val } | BuiltWave::SeqLet { own, val } => {
                    self.arena.push_node(IrNode::Let {
                        own,
                        val,
                        body: acc_ir,
                    })?
                }
                BuiltWave::SeqLetPair { own1, own2, scrut } => {
                    self.arena.push_node(IrNode::LetPair {
                        own1,
                        own2,
                        scrut,
                        body: acc_ir,
                    })?
                }
                BuiltWave::ParState {
                    state_in,
                    state_in_linear,
                    empty_slots,
                    branches,
                    join,
                    state_own,
                    side_owns,
                } => {
                    let pid = self.arena.push_par_plan(IrParPlan {
                        state_in,
                        state_in_linear,
                        empty_slots,
                        branches,
                        join,
                        cont: acc_ir,
                        state_own,
                        side_owns,
                    })?;
                    self.arena.push_node(IrNode::ParState { plan: pid })?
                }
            };
        }
        Ok(acc_ir)
    }

    fn rebuild_unchanged_chain(
        &mut self,
        items: &[ChainItem],
        tail_ir: IrId,
        _start_depth: u32,
    ) -> Result<IrId, ObjError> {
        let mut acc = tail_ir;
        for item in items.iter().rev() {
            acc = match item {
                ChainItem::PureLet { expr, own, .. } => self.arena.push_node(IrNode::Let {
                    own: *own,
                    val: *expr,
                    body: acc,
                })?,
                ChainItem::StateStep {
                    expr,
                    state_own,
                    side_ret: None,
                    ..
                } => self.arena.push_node(IrNode::Let {
                    own: *state_own,
                    val: *expr,
                    body: acc,
                })?,
                ChainItem::StateStep {
                    expr,
                    state_own,
                    side_ret: Some((_, own2)),
                    ..
                } => self.arena.push_node(IrNode::LetPair {
                    own1: *state_own,
                    own2: *own2,
                    scrut: *expr,
                    body: acc,
                })?,
            };
        }
        Ok(acc)
    }

    fn rewrite_single_binding(&mut self, id: IrId, depth: u32) -> Result<IrId, ObjError> {
        match self.arena.node(id) {
            IrNode::Let { own, val, body } => {
                let nv = self.rewrite(val, depth)?;
                let nb = self.rewrite(body, depth + 1)?;
                if nv == val && nb == body {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::Let {
                        own,
                        val: nv,
                        body: nb,
                    })
                }
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                let ns = self.rewrite(scrut, depth)?;
                let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                let nb = self.rewrite(body, depth + add)?;
                if ns == scrut && nb == body {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::LetPair {
                        own1,
                        own2,
                        scrut: ns,
                        body: nb,
                    })
                }
            }
            _ => Ok(id),
        }
    }
}

/// Construct per-branch placeholder `ProjPlan`s and deterministic field-wise `JoinPlan`
/// for a mutually independent wave of `FieldTrie`s!
fn build_proj_and_join(
    tries: &[FieldTrie],
    confluent_op_strs: &[(u32, u32)],
    empty_slots: &mut Vec<u32>,
    empty_slot_idx: &mut HashMap<u32, usize>,
    used_confluent: &mut bool,
    used_array_disjoint: &mut bool,
) -> (Vec<ProjPlan>, JoinPlan) {
    let k = tries.len();

    // Check if any trie splits into `Node { data, ctor_idx, fields }`!
    let split_shape = tries.iter().find_map(|t| match t {
        FieldTrie::Node {
            data,
            ctor_idx,
            fields,
        } => Some((*data, *ctor_idx, fields.len())),
        _ => None,
    });
    if let Some((data, ctor_idx, arity)) = split_shape {
        let mut child_projs: Vec<Vec<ProjPlan>> = vec![Vec::with_capacity(arity); k];
        let mut child_joins: Vec<JoinPlan> = Vec::with_capacity(arity);
        for fi in 0..arity {
            let sub_tries: Vec<FieldTrie> = tries
                .iter()
                .map(|t| match t {
                    FieldTrie::Node { fields, .. } => fields[fi].clone(),
                    FieldTrie::Leaf(a) => FieldTrie::Leaf(a.clone()),
                })
                .collect();
            let (ps, jp) = build_proj_and_join(
                &sub_tries,
                confluent_op_strs,
                empty_slots,
                empty_slot_idx,
                used_confluent,
                used_array_disjoint,
            );
            for (bi, p) in ps.into_iter().enumerate() {
                child_projs[bi].push(p);
            }
            child_joins.push(jp);
        }
        let projs: Vec<ProjPlan> = tries
            .iter()
            .zip(child_projs)
            .map(|(t, fps)| {
                if t.is_all_untouched() {
                    ProjPlan::Erase
                } else {
                    ProjPlan::Ctor {
                        data,
                        ctor_idx,
                        fields: fps,
                    }
                }
            })
            .collect();
        return (
            projs,
            JoinPlan::StitchCtor {
                data,
                ctor_idx,
                fields: child_joins,
            },
        );
    }

    // All tries are `Leaf(FieldAccess)`!
    let accesses: Vec<&FieldAccess> = tries
        .iter()
        .map(|t| match t {
            FieldTrie::Leaf(a) => a,
            _ => unreachable!(),
        })
        .collect();

    // 1. Confluent writers?
    let confluent_writers: Vec<(usize, u32)> = accesses
        .iter()
        .enumerate()
        .filter_map(|(bi, a)| match a {
            FieldAccess::ConfluentWrite(op) => Some((bi, *op)),
            _ => None,
        })
        .collect();
    if !confluent_writers.is_empty() {
        let op_id = confluent_writers[0].1;
        let (op_slot, empty_slot) = confluent_op_strs[op_id as usize];
        let eidx = *empty_slot_idx.entry(empty_slot).or_insert_with(|| {
            let i = empty_slots.len();
            empty_slots.push(empty_slot);
            i
        });
        let first_writer = confluent_writers[0].0;
        let projs: Vec<ProjPlan> = accesses
            .iter()
            .enumerate()
            .map(|(bi, a)| match a {
                FieldAccess::Untouched => ProjPlan::Erase,
                FieldAccess::ConfluentWrite(_) => {
                    if bi == first_writer {
                        ProjPlan::MoveOrClone
                    } else {
                        ProjPlan::ConfluentEmpty(eidx)
                    }
                }
                _ => ProjPlan::MoveOrClone,
            })
            .collect();
        if confluent_writers.len() == 1 {
            return (projs, JoinPlan::TakeBranch(first_writer));
        }
        *used_confluent = true;
        return (
            projs,
            JoinPlan::ConfluentFold {
                op_slot,
                branches: confluent_writers.into_iter().map(|(bi, _)| bi).collect(),
            },
        );
    }

    // 2. Disjoint array writers (§2.6)?
    let array_writers: Vec<(usize, ArrayPatchSpec)> = accesses
        .iter()
        .enumerate()
        .filter_map(|(bi, a)| match a {
            FieldAccess::ArrayIndexed { writes, .. } => writes.to_patch_spec().map(|ps| (bi, ps)),
            _ => None,
        })
        .collect();
    if !array_writers.is_empty() {
        let projs: Vec<ProjPlan> = accesses
            .iter()
            .map(|a| match a {
                FieldAccess::Untouched => ProjPlan::Erase,
                _ => ProjPlan::MoveOrClone,
            })
            .collect();
        if array_writers.len() == 1 {
            return (projs, JoinPlan::TakeBranch(array_writers[0].0));
        }
        *used_array_disjoint = true;
        let base_branch = array_writers[0].0;
        let patches = array_writers[1..].to_vec();
        return (
            projs,
            JoinPlan::ArrayDisjointMerge {
                base_branch,
                patches,
            },
        );
    }

    // 3. Single `ExclusiveWrite` branch?
    if let Some((writer, _)) = accesses
        .iter()
        .enumerate()
        .find(|(_, a)| matches!(a, FieldAccess::ExclusiveWrite))
    {
        let projs: Vec<ProjPlan> = accesses
            .iter()
            .map(|a| match a {
                FieldAccess::Untouched => ProjPlan::Erase,
                _ => ProjPlan::MoveOrClone,
            })
            .collect();
        return (projs, JoinPlan::TakeBranch(writer));
    }

    // 4. All `Untouched` or `ReadOnly`!
    let projs: Vec<ProjPlan> = accesses
        .iter()
        .map(|a| match a {
            FieldAccess::Untouched => ProjPlan::Erase,
            _ => ProjPlan::MoveOrClone,
        })
        .collect();
    (projs, JoinPlan::KeepInput)
}

// =============================================================================
// 5. Public Entrypoints (`AutoParProgram`, `autopar_ir_program`, `compile_and_autopar_slot`)
// =============================================================================

/// Whole-cone opportunistic auto-parallelized `ErasedIr` program ready for `glam-eval`.
#[derive(Clone, Debug)]
pub struct AutoParProgram {
    pub arena: IrArena,
    pub entry_root: IrId,
    /// Rewritten top-layer roots for every reachable slot (keyed by dotted `env_symbol()`).
    pub slot_roots: HashMap<String, IrId>,
    /// Rewritten explicit layer roots for every reachable `(slot, layer_idx)`.
    pub layer_roots: HashMap<(String, u32), IrId>,
    pub stats: AutoParStats,
    pub summaries: BTreeMap<SlotPath, Vec<FnSummary>>,
}

/// Run bottom-up interprocedural footprint/cost analysis and opportunistic parallel DAG
/// rewriting across ALL reachable slots/layers in a pre-compiled `IrArena` (e.g., directly
/// or after Phase T4 `specialize_ir`).
#[allow(clippy::type_complexity)]
pub fn autopar_ir_program(
    arena: &mut IrArena,
    slot_layers: &BTreeMap<SlotPath, Vec<IrId>>,
    confluent_ops: &[ConfluentOpInfo],
    entry: &SlotPath,
    cfg: AutoParConfig,
) -> Result<
    (
        IrId,
        HashMap<String, IrId>,
        HashMap<(String, u32), IrId>,
        AutoParStats,
        BTreeMap<SlotPath, Vec<FnSummary>>,
    ),
    ObjError,
> {
    if !slot_layers.get(entry).is_some_and(|v| !v.is_empty()) {
        return Err(ObjError::MissingDependency {
            from: entry.clone(),
            missing: entry.clone(),
        });
    }

    // Ensure every slot name in `slot_layers` and every confluent op/empty slot is interned.
    for sp in slot_layers.keys() {
        let _ = arena.intern_str(&sp.env_symbol())?;
    }
    let mut confluent_op_strs = Vec::with_capacity(confluent_ops.len());
    for cop in confluent_ops {
        let op_s = arena.intern_str(&cop.op_slot.env_symbol())?;
        let emp_s = arena.intern_str(&cop.empty_slot.env_symbol())?;
        confluent_op_strs.push((op_s, emp_s));
    }

    let (summaries, top_layer_of_slot, confluent_by_slot, summary_report) =
        compute_interprocedural_summaries(arena, slot_layers, confluent_ops, cfg);

    let mut rewriter = Rewriter {
        arena,
        top_layer_of_slot: &top_layer_of_slot,
        summaries: &summaries,
        confluent_by_slot: &confluent_by_slot,
        confluent_op_strs,
        cfg,
        stats: AutoParStats::default(),
    };

    let mut slot_roots = HashMap::new();
    let mut layer_roots = HashMap::new();
    for (sp, layers) in slot_layers {
        let sym = sp.env_symbol();
        for (li, &orig_root) in layers.iter().enumerate() {
            if orig_root == IrId::ERASED {
                continue;
            }
            let rw = rewriter.rewrite(orig_root, 0)?;
            layer_roots.insert((sym.clone(), li as u32), rw);
            if li + 1 == layers.len() {
                slot_roots.insert(sym.clone(), rw);
            }
        }
    }
    let entry_root = slot_roots
        .get(&entry.env_symbol())
        .copied()
        .unwrap_or(IrId::ERASED);
    let stats = rewriter.stats;
    Ok((entry_root, slot_roots, layer_roots, stats, summary_report))
}

/// Compile `entry`'s reachable cone in `obj` to `ErasedIr`, compute bottom-up footprint & cost
/// summaries across all slots and `prior` layers, and emit opportunistic `IrNode::ParState` waves.
pub fn compile_and_autopar_slot(
    obj: &ResolvedObject,
    base_env: &Env,
    entry: &SlotPath,
    cfg: AutoParConfig,
) -> Result<AutoParProgram, ObjError> {
    let (mut arena, slot_layers, confluent_ops) = compile_cone_layers_to_ir(obj, base_env, entry)?;
    let (entry_root, slot_roots, layer_roots, stats, summaries) =
        autopar_ir_program(&mut arena, &slot_layers, &confluent_ops, entry, cfg)?;
    Ok(AutoParProgram {
        arena,
        entry_root,
        slot_roots,
        layer_roots,
        stats,
        summaries,
    })
}
