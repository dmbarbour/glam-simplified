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

use glam_kernel::{ArithOp, BuiltinId, Env, GlobalKey, IntKind, PrimOp, Term};

use crate::ObjError;
use crate::ir::{
    ArrayPatchSpec, IrArena, IrArm, IrId, IrNode, IrOwn, IrParBranch, IrParPlan, JoinPlan,
    ProjPlan, StateRetShape, SymBound, build_layer_kernel_env, compile_layer_to_ir_with_ind_cache,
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
const MAX_CHAIN_WINDOW: usize = 128;
const MAX_AUTOPAR_REWRITE_DEPTH: usize = 64;
/// Cap total stored elements in `Rewriter::free_vars_cache` to prevent `O(N^2)` RAM blowup (`R1H-HC-05`).
const MAX_FREE_VARS_CACHE_ELEMS: usize = 500_000;
/// Cap innermost free-var candidates checked per chain-start step (`R1H-HC-05`).
const MAX_CHAIN_CANDIDATES: usize = 16;
/// Cap transitive layers checked per `ConfluentAccum` law cone (`R1H-HC-08`).
const MAX_CONFLUENT_LAW_CONE_LAYERS: usize = 256;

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
            // Constant single-element range `[c, c+1)` vs stride `{ s*k + r }` (`R1V-S1-05` / `R1V-S2-07`):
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
                // Empty or entirely negative range `[lo, hi)` cannot intersect non-negative stride indices.
                if *hi <= 0 || *hi <= *lo {
                    return true;
                }
                if *lo >= 0 && *hi - *lo == 1 && *stride > 0 {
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
            FieldTrie::Node { fields, .. } => {
                !fields.is_empty() && fields.iter().all(FieldTrie::is_all_untouched)
            }
        }
    }

    pub fn is_all_readonly_or_untouched(&self) -> bool {
        match self {
            FieldTrie::Leaf(FieldAccess::Untouched | FieldAccess::ReadOnly) => true,
            FieldTrie::Leaf(FieldAccess::ArrayIndexed { writes, .. }) => writes.is_empty(),
            FieldTrie::Leaf(_) => false,
            FieldTrie::Node { fields, .. } => {
                !fields.is_empty() && fields.iter().all(FieldTrie::is_all_readonly_or_untouched)
            }
        }
    }

    /// Collapse uniform `Untouched` / `ExclusiveWrite` subtrees while keeping structured `Node`s.
    /// Empty `Node`s (0-field constructors) NEVER classify as `Untouched` (`R2H-HB-01`).
    pub fn normalize(self) -> Self {
        match self {
            FieldTrie::Leaf(a) => FieldTrie::Leaf(a),
            FieldTrie::Node {
                data,
                ctor_idx,
                fields,
            } => {
                let norm: Vec<FieldTrie> = fields.into_iter().map(FieldTrie::normalize).collect();
                if norm.is_empty() {
                    return FieldTrie::Leaf(FieldAccess::ExclusiveWrite);
                }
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
            ) if d1 == d2 && c1 == c2 && f1.len() == f2.len() && !f1.is_empty() => {
                for (i, (a, b)) in f1.iter().zip(f2.iter()).enumerate() {
                    path.push(i);
                    let r = a.check_independent_inner(b, path);
                    path.pop();
                    r?;
                }
                Ok(())
            }
            (FieldTrie::Leaf(a), FieldTrie::Node { fields, .. }) => {
                if fields.is_empty() {
                    Err((path.clone(), "empty struct node".into()))
                } else if matches!(a, FieldAccess::ReadOnly) {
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
                if fields.is_empty() {
                    Err((path.clone(), "empty struct node".into()))
                } else if matches!(b, FieldAccess::ReadOnly) {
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
    /// Exact parameter ownership slice from the callee's `IrNode::Lam`/`Rec` (`R2H-HB-02`).
    pub param_owns: Vec<IrOwn>,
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
        // `R1V-S2-09`: reject any `ConfluentAccum` instance whose law proof cone depends on an
        // unproven `:abstract` axiom (or unsolved unification meta)!
        if [&sp_id_l, &sp_id_r, &sp_assoc, &sp_comm]
            .iter()
            .any(|law_sp| slot_cone_has_abstract(obj, law_sp))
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

/// Returns `true` if `root_slot` or any slot transitively referenced by its proof terms/contracts
/// Collect the transitive `(SlotPath, layer_idx)` cone rooted at `roots`, returning `None` if
/// any reached slot is `ResolvedSlot::Abstract`, contains `GlobalKey::Meta`, has an invalid
/// `Prior` reference at layer 0, or exceeds `MAX_CONFLUENT_LAW_CONE_LAYERS` (`R1V-S2-09`, `R1H-HC-08`).
fn collect_concrete_slot_cone(
    obj: &ResolvedObject,
    roots: &[SlotPath],
) -> Option<Vec<(SlotPath, usize)>> {
    let mut visited: HashSet<(SlotPath, usize)> = HashSet::new();
    let mut worklist: Vec<(SlotPath, usize)> = Vec::new();
    let mut ordered: Vec<(SlotPath, usize)> = Vec::new();
    let enqueue = |sp: SlotPath,
                   lidx: Option<usize>,
                   obj: &ResolvedObject,
                   visited: &mut HashSet<(SlotPath, usize)>,
                   worklist: &mut Vec<(SlotPath, usize)>,
                   ordered: &mut Vec<(SlotPath, usize)>|
     -> bool {
        match obj.slots.get(&sp) {
            Some(ResolvedSlot::Abstract { .. }) => false,
            Some(ResolvedSlot::Term { layers, .. }) => {
                if layers.is_empty() {
                    return true;
                }
                let li = match lidx {
                    Some(i) if i < layers.len() => i,
                    Some(_) => return false,
                    None => layers.len() - 1,
                };
                if visited.insert((sp.clone(), li)) {
                    if ordered.len() >= MAX_CONFLUENT_LAW_CONE_LAYERS {
                        return false;
                    }
                    ordered.push((sp.clone(), li));
                    worklist.push((sp, li));
                }
                true
            }
            _ => true,
        }
    };
    for root in roots {
        if !enqueue(
            root.clone(),
            None,
            obj,
            &mut visited,
            &mut worklist,
            &mut ordered,
        ) {
            return None;
        }
    }
    while let Some((sp, li)) = worklist.pop() {
        let Some(ResolvedSlot::Term { layers, .. }) = obj.slots.get(&sp) else {
            continue;
        };
        let Some(layer) = layers.get(li) else {
            continue;
        };
        let mut tstack: Vec<&Term> = vec![&layer.term, &layer.contract];
        while let Some(t) = tstack.pop() {
            match t {
                Term::Global(GlobalKey::Slot(s)) => {
                    if !enqueue(
                        SlotPath::from_dotted(s),
                        None,
                        obj,
                        &mut visited,
                        &mut worklist,
                        &mut ordered,
                    ) {
                        return None;
                    }
                }
                Term::Global(GlobalKey::Layer { slot, idx }) => {
                    if !enqueue(
                        SlotPath::from_dotted(slot),
                        Some(*idx as usize),
                        obj,
                        &mut visited,
                        &mut worklist,
                        &mut ordered,
                    ) {
                        return None;
                    }
                }
                Term::Global(GlobalKey::Prior(s)) => {
                    let prev = li.checked_sub(1)?;
                    if !enqueue(
                        SlotPath::from_dotted(s),
                        Some(prev),
                        obj,
                        &mut visited,
                        &mut worklist,
                        &mut ordered,
                    ) {
                        return None;
                    }
                }
                Term::Global(GlobalKey::Meta(_)) => return None,
                _ => {}
            }
            let _ = t.try_visit_children(&mut |_, c| {
                tstack.push(c);
                Ok::<(), ()>(())
            });
        }
    }
    Some(ordered)
}

fn slot_cone_has_abstract(obj: &ResolvedObject, root_slot: &SlotPath) -> bool {
    collect_concrete_slot_cone(obj, std::slice::from_ref(root_slot)).is_none()
}

/// Kernel-check ALL transitive layers in the cone of all 4 `ConfluentAccum` law slots against
/// `base_env` (`R1V-S2-09`, `R1H-HC-08`) so unchecked `ResolvedObject`s cannot sneak forged
/// commutativity/associativity proofs through lower `prior` layers or opaque helper lemmas!
fn verify_confluent_op_laws(obj: &ResolvedObject, base_env: &Env, cop: &ConfluentOpInfo) -> bool {
    let mut roots = Vec::with_capacity(4);
    for leaf in ["law_id_left", "law_id_right", "law_assoc", "law_comm"] {
        let mut segs = cop.instance_prefix.0.clone();
        segs.push(leaf.to_string());
        let sp = SlotPath::new(segs);
        if !matches!(obj.slots.get(&sp), Some(ResolvedSlot::Term { .. })) {
            return false;
        }
        roots.push(sp);
    }
    let Some(cone) = collect_concrete_slot_cone(obj, &roots) else {
        return false;
    };
    let mut ind_cache = base_env.clone();
    for path in obj.slots.keys() {
        ind_cache.remove(&GlobalKey::slot(path.env_symbol()));
    }
    for (sp, li) in cone {
        let Ok((kenv, term, contract, _)) = build_layer_kernel_env(obj, &ind_cache, &sp, Some(li))
        else {
            return false;
        };
        if glam_kernel::check(&kenv, &term, &contract).is_err() {
            return false;
        }
        if ind_cache.merge_inductives_from(&kenv).is_err() {
            return false;
        }
    }
    true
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
    let confluent_ops: Vec<ConfluentOpInfo> = extract_confluent_ops(obj)
        .into_iter()
        .filter(|cop| verify_confluent_op_laws(obj, base_env, cop))
        .collect();
    let mut arena = IrArena::new();
    let mut ind_cache = base_env.clone();
    for path in obj.slots.keys() {
        ind_cache.remove(&GlobalKey::slot(path.env_symbol()));
    }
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
        ind_cache
            .merge_inductives_from(&new_inds)
            .map_err(|(name, err)| ObjError::KernelCheckFailed {
                slot: SlotPath::from_dotted(&name),
                err,
            })?;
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
    /// Exact scalar difference `hi - lo` (kernel-proven `lo <= hi` from `IntExact(U64, Sub)`).
    /// NEVER treated as a loop counter range (`R1V-S2-07`)!
    ExactDiff {
        hi: SymBound,
        lo: SymBound,
    },
    /// Loop counter `$i ∈ [0, hi - lo)` produced ONLY by `ForRange`/`ForRangeLin` whose bound is
    /// `ExactDiff { hi, lo }` (`R1V-S2-07`); `IntExact(U64, Add)(lo, LoopCounterDiff)` yields `[lo, hi)`.
    LoopCounterDiff {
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

/// Maximum `AbsVal` nesting depth before collapsing to `Unknown` (`R2H-HC-01`).
const MAX_ABSVAL_DEPTH: usize = 12;
/// Maximum cumulative abstract-evaluation work units per `eval_abs` pass (`R2H-HC-01`).
const MAX_EVAL_ABS_WORK: usize = 16_384;

impl AbsVal {
    fn has_tracked_info(&self) -> bool {
        match self {
            AbsVal::Origin(_)
            | AbsVal::Confluent { .. }
            | AbsVal::ArrayMod { .. }
            | AbsVal::Idx(_) => true,
            AbsVal::Ctor { fields, .. } => fields.iter().any(AbsVal::has_tracked_info),
            AbsVal::Pair(a, b) => a.has_tracked_info() || b.has_tracked_info(),
            AbsVal::Unknown => false,
        }
    }

    fn depth(&self) -> usize {
        match self {
            AbsVal::Ctor { fields, .. } => 1 + fields.iter().map(AbsVal::depth).max().unwrap_or(0),
            AbsVal::Pair(a, b) => 1 + a.depth().max(b.depth()),
            _ => 0,
        }
    }

    fn node_count(&self) -> usize {
        match self {
            AbsVal::Ctor { fields, .. } => 1 + fields.iter().map(AbsVal::node_count).sum::<usize>(),
            AbsVal::Pair(a, b) => 1 + a.node_count() + b.node_count(),
            _ => 1,
        }
    }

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

    fn join(&self, other: &Self, acc: &mut EffectAcc) -> Self {
        if !acc.charge_work(1) {
            acc.mark_read(self);
            acc.mark_read(other);
            return AbsVal::Unknown;
        }
        if self == other {
            if !acc.charge_work(self.node_count()) {
                acc.mark_read(self);
                return AbsVal::Unknown;
            }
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
                    // `R2V-S2-01`: widening to `Unknown` MUST record both reads and excl write!
                    acc.mark_read(self);
                    acc.mark_read(other);
                    acc.writes_excl.insert(p1.clone());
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
                fields: f1
                    .iter()
                    .zip(f2.iter())
                    .map(|(a, b)| a.join(b, acc))
                    .collect(),
            },
            (AbsVal::Pair(a1, b1), AbsVal::Pair(a2, b2)) => {
                AbsVal::Pair(Box::new(a1.join(a2, acc)), Box::new(b1.join(b2, acc)))
            }
            _ => {
                // `R2V-S2-01`: whenever disagreeing branches drop provenance to `Unknown`,
                // conservatively record all discarded state reads/writes in `acc`!
                acc.mark_read(self);
                acc.mark_read(other);
                AbsVal::Unknown
            }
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
    /// `R3H-HB-01`: paths dereferenced by `ArraySet` / `ConfluentAccum` / callee transforms whose
    /// result may later be discarded (`let _dead = array_set(a, ...)`), ensuring an unchanged
    /// `Origin(p)` return is classified `ReadOnly` rather than `Untouched` (`ProjPlan::Erase`)!
    touched_paths: HashSet<FieldPath>,
    cost: IrCost,
    has_barrier: bool,
    work: usize,
    budget_hit: bool,
}

impl EffectAcc {
    fn new() -> Self {
        Self {
            reads: HashSet::new(),
            writes_excl: HashSet::new(),
            array_reads: HashMap::new(),
            touched_paths: HashSet::new(),
            cost: IrCost::ZERO,
            has_barrier: false,
            work: 0,
            budget_hit: false,
        }
    }

    fn with_work_from(parent: &EffectAcc) -> Self {
        Self {
            reads: HashSet::new(),
            writes_excl: HashSet::new(),
            array_reads: HashMap::new(),
            touched_paths: HashSet::new(),
            cost: IrCost::ZERO,
            has_barrier: false,
            work: parent.work,
            budget_hit: parent.budget_hit,
        }
    }

    /// Charge abstract-evaluation work; when `MAX_EVAL_ABS_WORK` is exceeded, fail CLOSED by
    /// marking the entire state root (`[]`) exclusively written and setting `has_barrier = true`
    /// (`R2H-HC-01`).
    fn charge_work(&mut self, units: usize) -> bool {
        if self.budget_hit {
            return false;
        }
        self.work = self.work.saturating_add(units);
        if self.work > MAX_EVAL_ABS_WORK {
            self.budget_hit = true;
            self.has_barrier = true;
            self.writes_excl.insert(Vec::new());
            return false;
        }
        true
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
        self.touched_paths
            .extend(other.touched_paths.iter().cloned());
        self.cost = self.cost.join(other.cost);
        self.has_barrier |= other.has_barrier;
        self.work = self.work.max(other.work);
        if other.budget_hit {
            self.budget_hit = true;
            self.has_barrier = true;
            self.writes_excl.insert(Vec::new());
        }
    }

    /// Merge a branch summary whose `EffectAcc` started fresh via `with_work_from`, combining
    /// its branch-joined cost sequentially after `self.cost` (`R3V-S2-03`).
    fn merge_seq_branch(&mut self, branch: &EffectAcc) {
        let prev_cost = self.cost;
        self.merge_from(branch);
        self.cost = prev_cost.seq_add(branch.cost);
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

    /// `R1H-HB-01`: true iff any `array_reads` entry overlaps `path` (exact, ancestor, or descendant).
    fn is_array_read_overlapping(&self, path: &[usize]) -> bool {
        self.array_reads
            .iter()
            .any(|(p, iset)| !iset.is_empty() && paths_overlap(p, path))
    }

    /// `R1H-HB-01`: true iff any strictly-different `array_reads` entry (ancestor/descendant) overlaps `path`.
    fn is_array_read_overlapping_other(&self, path: &[usize]) -> bool {
        self.array_reads
            .iter()
            .any(|(p, iset)| !iset.is_empty() && p.as_slice() != path && paths_overlap(p, path))
    }

    /// `R3H-HB-01`: true iff any `touched_paths` entry overlaps `path`.
    fn is_touched_overlapping(&self, path: &[usize]) -> bool {
        self.touched_paths.iter().any(|t| paths_overlap(t, path))
    }

    /// `R3H-HB-01`: true iff any strictly-different `touched_paths` entry overlaps `path`.
    fn is_touched_overlapping_other(&self, path: &[usize]) -> bool {
        self.touched_paths
            .iter()
            .any(|t| t.as_slice() != path && paths_overlap(t, path))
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
            // Constant folding strictly on `U64` (`R1V-S2-07`): wrapping ops normalize mod 2^64,
            // exact ops stay in `0..=u64::MAX`!
            (PrimOp::IntAddWrap(IntKind::U64), [AbsIdx::Const(a), AbsIdx::Const(b)]) => {
                if let (Ok(ua), Ok(ub)) = (u64::try_from(*a), u64::try_from(*b)) {
                    AbsVal::Idx(AbsIdx::Const(ua.wrapping_add(ub) as i128))
                } else {
                    AbsVal::Unknown
                }
            }
            (PrimOp::IntSubWrap(IntKind::U64), [AbsIdx::Const(a), AbsIdx::Const(b)]) => {
                if let (Ok(ua), Ok(ub)) = (u64::try_from(*a), u64::try_from(*b)) {
                    AbsVal::Idx(AbsIdx::Const(ua.wrapping_sub(ub) as i128))
                } else {
                    AbsVal::Unknown
                }
            }
            (PrimOp::IntMulWrap(IntKind::U64), [AbsIdx::Const(a), AbsIdx::Const(b)]) => {
                if let (Ok(ua), Ok(ub)) = (u64::try_from(*a), u64::try_from(*b)) {
                    AbsVal::Idx(AbsIdx::Const(ua.wrapping_mul(ub) as i128))
                } else {
                    AbsVal::Unknown
                }
            }
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => match (u64::try_from(*a), u64::try_from(*b)) {
                (Ok(ua), Ok(ub)) => ua
                    .checked_add(ub)
                    .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c as i128))),
                _ => AbsVal::Unknown,
            },
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Sub),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => match (u64::try_from(*a), u64::try_from(*b)) {
                (Ok(ua), Ok(ub)) => ua
                    .checked_sub(ub)
                    .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c as i128))),
                _ => AbsVal::Unknown,
            },
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Mul),
                [AbsIdx::Const(a), AbsIdx::Const(b)],
            ) => match (u64::try_from(*a), u64::try_from(*b)) {
                (Ok(ua), Ok(ub)) => ua
                    .checked_mul(ub)
                    .map_or(AbsVal::Unknown, |c| AbsVal::Idx(AbsIdx::Const(c as i128))),
                _ => AbsVal::Unknown,
            },
            // Exact difference `hi - lo` (kernel-proven `lo <= hi`, scalar only!)
            (PrimOp::IntExact(IntKind::U64, ArithOp::Sub), [hi, lo]) => {
                if let (Some(hb), Some(lb)) = (hi.to_sym_bound(), lo.to_sym_bound()) {
                    AbsVal::Idx(AbsIdx::ExactDiff { hi: hb, lo: lb })
                } else {
                    AbsVal::Unknown
                }
            }
            // Half-division `n / 2` or `n >> 1` on `U64`
            (PrimOp::IntShr(IntKind::U64), [AbsIdx::VarPlus { var, off: 0 }, AbsIdx::Const(1)])
            | (
                PrimOp::IntExact(IntKind::U64, ArithOp::Div),
                [AbsIdx::VarPlus { var, off: 0 }, AbsIdx::Const(2)],
            ) => AbsVal::Idx(AbsIdx::HalfVar { var: *var }),
            // Wrap-free `var + c` or `c + var`: strictly `IntExact(U64, Add)` (`R1V-S2-07`, NEVER `IntAddWrap`)!
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::VarPlus { var, off }, AbsIdx::Const(c)],
            )
            | (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::Const(c), AbsIdx::VarPlus { var, off }],
            ) if *c >= 0 => off
                .checked_add(*c)
                .filter(|&no| no >= 0 && no <= u64::MAX as i128)
                .map_or(AbsVal::Unknown, |no| {
                    AbsVal::Idx(AbsIdx::VarPlus { var: *var, off: no })
                }),
            // Constant offset + constant-bounded LoopRange: `base + i` where `base + hi <= u64::MAX` (wrap-free!)
            (
                PrimOp::IntAddWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [
                    AbsIdx::Const(base),
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(lo),
                        hi: SymBound::Const(hi),
                    },
                ],
            )
            | (
                PrimOp::IntAddWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Add),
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
            // Exact wrap-free `mid + i` where `$i` is a `ForRange` `LoopCounterDiff` in `[0, hi - mid)` -> `[mid, hi)`!
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [base, AbsIdx::LoopCounterDiff { hi, lo }],
            )
            | (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::LoopCounterDiff { hi, lo }, base],
            ) if base.to_sym_bound() == Some(*lo) => {
                AbsVal::Idx(AbsIdx::LoopRange { lo: *lo, hi: *hi })
            }
            // Symbolic wrap-free `IntExact(U64, Add)` (`mid + i` where `i in [0, hi)`):
            (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [
                    base,
                    AbsIdx::LoopRange {
                        lo: SymBound::Const(0),
                        hi,
                    },
                ],
            )
            | (
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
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
                        SymBound::Const(c) if *c >= 0 => off
                            .checked_add(*c)
                            .filter(|&sum| sum >= 0 && sum <= u64::MAX as i128)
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
            // Power-of-two strided residue classes on `U64` (wrap-invariant mod 2^k even under wrapping ops!):
            (
                PrimOp::IntMulWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Mul),
                [AbsIdx::Const(s), _],
            )
            | (
                PrimOp::IntMulWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Mul),
                [_, AbsIdx::Const(s)],
            ) if *s >= 2 && (*s as u64).is_power_of_two() => AbsVal::Idx(AbsIdx::Stride {
                stride: *s as u64,
                rem: 0,
            }),
            // `i << k` (`1 <= k <= 16`) -> `Stride(2^k, 0)`:
            (PrimOp::IntShl(IntKind::U64), [_, AbsIdx::Const(k)]) if (1..=16).contains(k) => {
                AbsVal::Idx(AbsIdx::Stride {
                    stride: 1u64 << (*k as u32),
                    rem: 0,
                })
            }
            // `Stride(s, r) + c` or `Stride(s, r) | c` (for power-of-two `s` on `U64`):
            (
                PrimOp::IntAddWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::Stride { stride, rem }, AbsIdx::Const(c)],
            )
            | (
                PrimOp::IntAddWrap(IntKind::U64) | PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                [AbsIdx::Const(c), AbsIdx::Stride { stride, rem }],
            ) if *c >= 0 && (*c <= u64::MAX as i128) && stride.is_power_of_two() => {
                AbsVal::Idx(AbsIdx::Stride {
                    stride: *stride,
                    rem: rem.wrapping_add(*c as u64) % *stride,
                })
            }
            (
                PrimOp::IntOr(IntKind::U64),
                [AbsIdx::Stride { stride, rem: 0 }, AbsIdx::Const(c)],
            )
            | (
                PrimOp::IntOr(IntKind::U64),
                [AbsIdx::Const(c), AbsIdx::Stride { stride, rem: 0 }],
            ) if *c >= 0 && (*c as u64) < *stride && stride.is_power_of_two() => {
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
        if !acc.charge_work(1) {
            return AbsVal::Unknown;
        }
        if depth >= 64 {
            acc.has_barrier = true;
            acc.writes_excl.insert(Vec::new());
            return AbsVal::Unknown;
        }
        acc.cost = acc.cost.seq_add(IrCost::Tiny(1));
        match self.arena.node(id) {
            IrNode::Erased
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::StaticRef(_)
            | IrNode::Builtin(_) => AbsVal::Unknown,
            // `R2H-HB-04` / `R3V-S2-01`: propagate slot/layer barriers unconditionally (even on
            // non-0-arity function values, so 1-hop forwarding aliases and curried wrappers cannot
            // strip `has_barrier`), propagate 0-arity cost, and fail closed on missing summaries!
            IrNode::Slot(_) | IrNode::Layer { .. } => {
                match self
                    .lookup_call_key(id)
                    .and_then(|k| self.summaries.get(&k))
                {
                    Some(sum) => {
                        acc.has_barrier |= sum.has_barrier;
                        if sum.param_owns.is_empty() {
                            acc.cost = acc.cost.seq_add(sum.cost);
                        }
                    }
                    None => {
                        acc.has_barrier = true;
                    }
                }
                AbsVal::Unknown
            }
            // `R1V-S2-05`: scan closure bodies conservatively so captured state reads/writes
            // and barriers inside unapplied/escaping `Lam`/`Rec` are NEVER dropped!
            IrNode::Lam { params, body } => {
                let live = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count();
                for _ in 0..live {
                    env.push(AbsVal::Unknown);
                }
                let mut sub = EffectAcc::with_work_from(acc);
                let ret = self.eval_abs(body, env, &mut sub, depth + 1);
                sub.mark_read(&ret);
                for _ in 0..live {
                    env.pop();
                }
                acc.reads.extend(sub.reads);
                acc.writes_excl.extend(sub.writes_excl);
                acc.touched_paths.extend(sub.touched_paths);
                for (p, r) in sub.array_reads {
                    acc.array_reads
                        .entry(p)
                        .and_modify(|cur| *cur = cur.union(&r))
                        .or_insert(r);
                }
                acc.has_barrier |= sub.has_barrier;
                acc.work = sub.work;
                if sub.budget_hit {
                    acc.budget_hit = true;
                    acc.has_barrier = true;
                    acc.writes_excl.insert(Vec::new());
                }
                AbsVal::Unknown
            }
            IrNode::Rec { params, body } => {
                let live = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count();
                env.push(AbsVal::Unknown); // self_rec
                for _ in 0..live {
                    env.push(AbsVal::Unknown);
                }
                let mut sub = EffectAcc::with_work_from(acc);
                let ret = self.eval_abs(body, env, &mut sub, depth + 1);
                sub.mark_read(&ret);
                for _ in 0..(live + 1) {
                    env.pop();
                }
                acc.reads.extend(sub.reads);
                acc.writes_excl.extend(sub.writes_excl);
                acc.touched_paths.extend(sub.touched_paths);
                for (p, r) in sub.array_reads {
                    acc.array_reads
                        .entry(p)
                        .and_modify(|cur| *cur = cur.union(&r))
                        .or_insert(r);
                }
                acc.has_barrier |= sub.has_barrier;
                acc.work = sub.work;
                if sub.budget_hit {
                    acc.budget_hit = true;
                    acc.has_barrier = true;
                    acc.writes_excl.insert(Vec::new());
                }
                AbsVal::Unknown
            }
            IrNode::Unreachable => {
                acc.has_barrier = true;
                AbsVal::Unknown
            }
            IrNode::Int(IntKind::U64, v) => AbsVal::Idx(AbsIdx::Const(v as i128)),
            IrNode::Int(_, _) => AbsVal::Unknown,
            IrNode::Var(db) => {
                let idx = db as usize;
                if let Some(pos) = env.len().checked_sub(idx + 1) {
                    let cost = env[pos].node_count();
                    if !acc.charge_work(cost) {
                        acc.mark_excl(&env[pos]);
                        return AbsVal::Unknown;
                    }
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
                let mut any_tracked = false;
                let mut max_child_depth = 0usize;
                for &fid in ids {
                    let fv = self.eval_abs(fid, env, acc, depth + 1);
                    if fv.has_tracked_info() {
                        any_tracked = true;
                        max_child_depth = max_child_depth.max(fv.depth());
                    }
                    vals.push(fv);
                }
                // `R2H-HC-01` & `R2H-HB-01`: collapse 0-field or purely untracked constructors
                // immediately to `Unknown`, and cap depth at `MAX_ABSVAL_DEPTH`!
                if vals.is_empty() || !any_tracked {
                    return AbsVal::Unknown;
                }
                if max_child_depth + 1 > MAX_ABSVAL_DEPTH || !acc.charge_work(vals.len()) {
                    for v in &vals {
                        acc.mark_read(v);
                        acc.mark_excl(v);
                    }
                    return AbsVal::Unknown;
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
                if !a.has_tracked_info() && !b.has_tracked_info() {
                    return AbsVal::Unknown;
                }
                if a.depth().max(b.depth()) + 1 > MAX_ABSVAL_DEPTH || !acc.charge_work(2) {
                    acc.mark_read(&a);
                    acc.mark_excl(&a);
                    acc.mark_read(&b);
                    acc.mark_excl(&b);
                    return AbsVal::Unknown;
                }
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
                // `R3V-S2-03`: start each arm with a fresh `EffectAcc::with_work_from` (avoiding
                // `O(M * |acc|)` parent-set cloning) and short-circuit immediately on `budget_hit`.
                acc.mark_read(&sv);
                let mut joined_ret: Option<AbsVal> = None;
                let mut branch_acc = EffectAcc::with_work_from(acc);
                for arm in arm_slice {
                    if branch_acc.budget_hit {
                        break;
                    }
                    let live = self
                        .arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count();
                    let mut a_acc = EffectAcc::with_work_from(&branch_acc);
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
                        Some(prev) => prev.join(&rv, &mut branch_acc),
                    });
                }
                acc.merge_seq_branch(&branch_acc);
                joined_ret.unwrap_or(AbsVal::Unknown)
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                let cv = self.eval_abs(cond, env, acc, depth + 1);
                acc.mark_read(&cv);
                let mut t_acc = EffectAcc::with_work_from(acc);
                let tv = self.eval_abs(then_br, env, &mut t_acc, depth + 1);
                let mut e_acc = EffectAcc::with_work_from(&t_acc);
                let ev = self.eval_abs(else_br, env, &mut e_acc, depth + 1);
                let mut branch_acc = t_acc;
                branch_acc.merge_from(&e_acc);
                let joined = tv.join(&ev, &mut branch_acc);
                acc.merge_seq_branch(&branch_acc);
                joined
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
                    let obs_tv = if acc.charge_work(tv.node_count()) {
                        tv.clone()
                    } else {
                        acc.mark_excl(&tv);
                        AbsVal::Unknown
                    };
                    env.push(obs_tv);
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
                // Lazy thunk captures free vars read-only; conservatively propagate reads,
                // writes, array_reads, return value, and barriers!
                let mut sub = EffectAcc::with_work_from(acc);
                let ret = self.eval_abs(body, env, &mut sub, depth + 1);
                sub.mark_read(&ret);
                acc.reads.extend(sub.reads);
                acc.writes_excl.extend(sub.writes_excl);
                acc.touched_paths.extend(sub.touched_paths);
                for (p, r) in sub.array_reads {
                    acc.array_reads
                        .entry(p)
                        .and_modify(|cur| *cur = cur.union(&r))
                        .or_insert(r);
                }
                acc.has_barrier |= sub.has_barrier;
                acc.work = sub.work;
                if sub.budget_hit {
                    acc.budget_hit = true;
                    acc.has_barrier = true;
                    acc.writes_excl.insert(Vec::new());
                }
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
                let mut p_acc = EffectAcc::with_work_from(acc);
                let pv = self.eval_abs(primary, env, &mut p_acc, depth + 1);
                let mut f_acc = EffectAcc::with_work_from(&p_acc);
                let fv = self.eval_abs(fallback, env, &mut f_acc, depth + 1);
                let mut branch_acc = p_acc;
                branch_acc.merge_from(&f_acc);
                let joined = pv.join(&fv, &mut branch_acc);
                acc.merge_seq_branch(&branch_acc);
                joined
            }
            IrNode::ParState { plan } => {
                // `R2H-HB-06`/`HA-05`: conservatively mark barrier + scan branches & continuation!
                let p = self.arena.par_plan(plan);
                acc.cost = IrCost::Par;
                acc.has_barrier = true;
                let sv = self.eval_abs(p.state_in, env, acc, depth + 1);
                acc.mark_excl(&sv);
                for br in &p.branches {
                    env.push(AbsVal::Unknown);
                    let bv = self.eval_abs(br.expr, env, acc, depth + 1);
                    acc.mark_read(&bv);
                    env.pop();
                }
                let pushed = 1 + p.side_owns.len();
                for _ in 0..pushed {
                    env.push(AbsVal::Unknown);
                }
                let cv = self.eval_abs(p.cont, env, acc, depth + 1);
                acc.mark_read(&cv);
                for _ in 0..pushed {
                    env.pop();
                }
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
        // `R2H-HB-02`: align strictly against `sum.param_owns` (NEVER filter `*aid != IrId::ERASED`).
        if let IrNode::Slot(sid) = self.arena.node(fun)
            && let Some(&op_id) = self.confluent_by_slot.get(&sid)
            && let Some(key) = self.lookup_call_key(fun)
            && let Some(sum) = self.summaries.get(&key)
            && arg_ids.len() == sum.param_owns.len()
        {
            let rt_args: Vec<&AbsVal> = sum
                .param_owns
                .iter()
                .zip(arg_vals.iter())
                .filter(|&(&o, _)| o != IrOwn::Erased)
                .map(|(_, v)| v)
                .collect();
            if rt_args.len() == 2 {
                acc.cost = acc.cost.seq_add(sum.cost);
                acc.has_barrier |= sum.has_barrier;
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
                    acc.touched_paths.insert(p.clone());
                    return AbsVal::Confluent { path: p, op_id };
                }
                if let Some(p) = check_side(b, a) {
                    acc.mark_read(a);
                    acc.touched_paths.insert(p.clone());
                    return AbsVal::Confluent { path: p, op_id };
                }
                // Both operands depended on same path (e.g. `stats_merge(s, s)`): NOT confluent!
                acc.mark_read(a);
                acc.mark_read(b);
                return AbsVal::Unknown;
            }
        }

        // 5. Summarized `Slot` or `Layer` call (interprocedural bottom-up propagation!).
        // `R2H-HB-02`: require exact `arg_ids.len() == sum.param_owns.len()` and select runtime
        // args by `sum.param_owns[i] != IrOwn::Erased` so non-Zero erased `Prop`/`Type` args
        // never shift subsequent parameters out of alignment!
        if let Some(key) = self.lookup_call_key(fun)
            && let Some(sum) = self.summaries.get(&key)
        {
            acc.cost = acc.cost.seq_add(sum.cost);
            acc.has_barrier |= sum.has_barrier;
            if arg_ids.len() == sum.param_owns.len() {
                let rt_args: Vec<&AbsVal> = sum
                    .param_owns
                    .iter()
                    .zip(arg_vals.iter())
                    .filter(|&(&o, _)| o != IrOwn::Erased)
                    .map(|(_, v)| v)
                    .collect();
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
                            StateRetShape::PairFst | StateRetShape::PairFstErased => {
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

        // Conservative fallback (unknown / dynamic / partial / over-applied callable):
        // mark all args exclusive AND set serialization barrier (`R2H-HB-04`)!
        let _ = self.eval_abs(fun, env, acc, depth + 1);
        for v in &arg_vals {
            acc.mark_excl(v);
        }
        acc.has_barrier = true;
        AbsVal::Unknown
    }

    /// True iff callback IR node `cb_id` accepts `expected_arity` runtime arguments directly AND
    /// has already had its barriers propagated (inline `Lam`/`Rec`) or names a summarized
    /// `Slot`/`Layer` known to have `has_barrier == false` (`R2H-HB-04`, `R3V-S2-01`).
    /// Curried/under-arity callbacks (which may return an unknown dynamic callable) fail closed!
    fn is_known_barrier_free_callback(&self, cb_id: IrId, expected_arity: usize) -> bool {
        match self.arena.node(cb_id) {
            IrNode::Lam { params, .. } | IrNode::Rec { params, .. } => {
                let live = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count();
                live == expected_arity
            }
            IrNode::Slot(_) | IrNode::Layer { .. } => self
                .lookup_call_key(cb_id)
                .and_then(|k| self.summaries.get(&k))
                .is_some_and(|sum| !sum.has_barrier && sum.runtime_arity == expected_arity),
            _ => false,
        }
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
                        AbsVal::Origin(p) => {
                            acc.array_reads
                                .entry(p.clone())
                                .and_modify(|cur| {
                                    *cur = cur.union(&IndexSet::singleton(ia.clone()))
                                })
                                .or_insert_with(|| IndexSet::singleton(ia));
                            return AbsVal::Unknown;
                        }
                        AbsVal::ArrayMod { path: p, reads, .. } => {
                            // `R2V-S2-03`: preserve prior `ArrayMod.reads` when reading from a modified array!
                            let combined = reads.union(&IndexSet::singleton(ia));
                            acc.array_reads
                                .entry(p.clone())
                                .and_modify(|cur| *cur = cur.union(&combined))
                                .or_insert(combined);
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
                            acc.touched_paths.insert(p.clone());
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
                            acc.touched_paths.insert(path.clone());
                            let nw = writes.union(&wset);
                            if !nw.is_all() {
                                return AbsVal::ArrayMod {
                                    path,
                                    reads,
                                    writes: nw,
                                };
                            }
                            if !reads.is_empty() {
                                acc.array_reads
                                    .entry(path.clone())
                                    .and_modify(|cur| *cur = cur.union(&reads))
                                    .or_insert(reads);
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
                let mut handled_inline = false;
                if let IrNode::Lam { params, body } = self.arena.node(arg_ids[3]) {
                    let owns = self.arena.own_slice(params);
                    let live: Vec<IrOwn> = owns
                        .iter()
                        .copied()
                        .filter(|&o| o != IrOwn::Erased)
                        .collect();
                    if live.len() == 2 {
                        handled_inline = true;
                        let counter_idx = match &bound_v {
                            AbsVal::Idx(AbsIdx::Const(c)) if *c >= 0 => {
                                AbsVal::Idx(AbsIdx::LoopRange {
                                    lo: SymBound::Const(0),
                                    hi: SymBound::Const(*c),
                                })
                            }
                            AbsVal::Idx(AbsIdx::ExactDiff { hi, lo }) => {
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
                        let counter_val = match &bound_v {
                            AbsVal::Idx(AbsIdx::ExactDiff { hi, lo }) => {
                                AbsVal::Idx(AbsIdx::LoopCounterDiff { hi: *hi, lo: *lo })
                            }
                            _ => counter_idx,
                        };
                        env.push(counter_val);
                        env.push(init_v.clone());
                        let body_ret = self.eval_abs(body, env, acc, depth + 1);
                        env.pop();
                        env.pop();
                        // Idempotent loop invariant: if `body_ret` is `init_v` joined with `Confluent`
                        // or `ArrayMod` on the same path, running `0..bound` iterations stays in that class!
                        let joined = init_v.join(&body_ret, acc);
                        match joined {
                            AbsVal::Origin(_)
                            | AbsVal::Confluent { .. }
                            | AbsVal::ArrayMod { .. } => return joined,
                            _ => {
                                // `R2V-S2-01`: flush any provenance in `body_ret` on fallback!
                                acc.mark_read(&body_ret);
                            }
                        }
                    }
                }
                if !handled_inline {
                    // `R2V-S2-02` / `R2H-HB-04` / `R3V-S2-01`: ALWAYS analyze non-inline step
                    // closures (`arg_ids[3]`) and propagate barriers unless exact-arity barrier-free!
                    let step_v = self.eval_abs(arg_ids[3], env, acc, depth + 1);
                    acc.mark_excl(&step_v);
                    if !self.is_known_barrier_free_callback(arg_ids[3], 2) {
                        acc.has_barrier = true;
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
                if !self.is_known_barrier_free_callback(arg_ids[3], 1) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::DirTabulateLazy => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if arg_ids.len() != 2 || !self.is_known_barrier_free_callback(arg_ids[1], 1) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::ArrayTabulate => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if arg_ids.len() != 3 || !self.is_known_barrier_free_callback(arg_ids[2], 1) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::ArrayMap => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if arg_ids.len() != 5 || !self.is_known_barrier_free_callback(arg_ids[3], 1) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::ArrayReduce | BuiltinId::ArrayScan => {
                acc.cost = acc.cost.seq_add(IrCost::Loop(0));
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if arg_ids.len() != 5 || !self.is_known_barrier_free_callback(arg_ids[3], 2) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::QuotLift => {
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if arg_ids.len() != 6 || !self.is_known_barrier_free_callback(arg_ids[3], 1) {
                    acc.has_barrier = true;
                }
                AbsVal::Unknown
            }
            BuiltinId::ParPair | BuiltinId::ParPairLin if arg_ids.len() == 4 => {
                acc.cost = IrCost::Par;
                let a = self.eval_abs(arg_ids[2], env, acc, depth + 1);
                let b = self.eval_abs(arg_ids[3], env, acc, depth + 1);
                if !a.has_tracked_info() && !b.has_tracked_info() {
                    return AbsVal::Unknown;
                }
                if a.depth().max(b.depth()) + 1 > MAX_ABSVAL_DEPTH || !acc.charge_work(2) {
                    acc.mark_read(&a);
                    acc.mark_excl(&a);
                    acc.mark_read(&b);
                    acc.mark_excl(&b);
                    return AbsVal::Unknown;
                }
                AbsVal::Pair(Box::new(a), Box::new(b))
            }
            _ => {
                for &aid in arg_ids {
                    if aid != IrId::ERASED {
                        let v = self.eval_abs(aid, env, acc, depth + 1);
                        acc.mark_read(&v);
                    }
                }
                if matches!(
                    b,
                    BuiltinId::ForRange | BuiltinId::ForRangeLin | BuiltinId::IterateUntil
                ) {
                    acc.has_barrier = true;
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
            AbsVal::Origin(p) => {
                acc.touched_paths.insert(p.clone());
                AbsVal::Confluent {
                    path: p.clone(),
                    op_id: *op_id,
                }
            }
            AbsVal::Confluent { path: p, op_id: o2 } if o2 == op_id => {
                acc.touched_paths.insert(p.clone());
                AbsVal::Confluent {
                    path: p.clone(),
                    op_id: *op_id,
                }
            }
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
                    acc.touched_paths.insert(p.clone());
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
                // `R2V-S2-03`: always merge callee `reads` into `acc.array_reads` immediately so
                // reads on an intermediate `ArrayMod` are never lost if the returned array is discarded!
                let nr = r0.union(reads);
                if !nr.is_empty() {
                    acc.array_reads
                        .entry(p.clone())
                        .and_modify(|cur| *cur = cur.union(&nr))
                        .or_insert_with(|| nr.clone());
                }
                if !writes.is_empty() {
                    acc.touched_paths.insert(p.clone());
                }
                let nw = w0.union(writes);
                if nw.is_all() {
                    acc.reads.insert(p.clone());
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
            } else if acc.is_read_overlapping(path)
                || acc.is_array_read_overlapping_other(path)
                || acc.is_touched_overlapping(path)
            {
                // `R1H-HB-01` & `R3H-HB-01`: descendant/ancestor `ArrayGet` reads OR discarded
                // `ArraySet`/`ConfluentAccum` dereferences MUST mark `path` ReadOnly, NEVER
                // `Untouched` (which projects `Value::Erased` via `ProjPlan::Erase`)!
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
            if acc.is_excl_overlapping(path)
                || acc.is_read_overlapping(path)
                || acc.is_array_read_overlapping(path)
                || acc.is_touched_overlapping_other(path)
            {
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
            if acc.is_excl_overlapping(path)
                || acc.is_read_overlapping(path)
                || acc.is_array_read_overlapping_other(path)
                || acc.is_touched_overlapping_other(path)
                || writes.is_all()
            {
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
        } if !fields.is_empty() && path.len() < max_depth => {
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

/// `R1V-S2-04`: Before building the output `FieldTrie`, record reads on ANY incoming state field
/// that moved across paths (`Origin(p != path)`, `Confluent(p != path)`, `ArrayMod(p != path)`),
/// or resides inside an over-depth `Ctor` / `Pair` that will widen to `ExclusiveWrite`!
fn mark_cross_path_reads(
    st_out: &AbsVal,
    path: &mut FieldPath,
    max_depth: usize,
    acc: &mut EffectAcc,
) {
    match st_out {
        AbsVal::Origin(p) => {
            if p != path {
                acc.mark_read(st_out);
            }
        }
        AbsVal::Confluent { path: cp, .. } => {
            if cp != path {
                acc.mark_read(st_out);
            }
        }
        AbsVal::ArrayMod { path: ap, .. } => {
            if ap != path {
                acc.mark_read(st_out);
            }
        }
        AbsVal::Ctor { fields, .. } => {
            if path.len() < max_depth {
                for (fi, f) in fields.iter().enumerate() {
                    path.push(fi);
                    mark_cross_path_reads(f, path, max_depth, acc);
                    path.pop();
                }
            } else {
                acc.mark_read(st_out);
            }
        }
        AbsVal::Pair(_, _) => acc.mark_read(st_out),
        AbsVal::Idx(_) | AbsVal::Unknown => {}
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
    analyze_expr_footprint_in_buf(ctx, expr, &mut env, state_env_pos)
}

/// Zero-allocation reusable-buffer variant of `analyze_expr_footprint` (`R1H-HC-05`).
fn analyze_expr_footprint_in_buf(
    ctx: &AnalyzerCtx<'_>,
    expr: IrId,
    env: &mut Vec<AbsVal>,
    state_env_pos: usize,
) -> (StateRetShape, FieldTrie, IrCost, bool) {
    let orig_len = env.len();
    let saved = std::mem::replace(&mut env[state_env_pos], AbsVal::Origin(Vec::new()));
    let mut acc = EffectAcc::new();
    let ret_val = ctx.eval_abs(expr, env, &mut acc, 0);
    env.truncate(orig_len);
    env[state_env_pos] = saved;
    let (shape, st_out) = match ret_val {
        AbsVal::Pair(st, side) => {
            acc.mark_read(&side);
            (StateRetShape::PairFst, *st)
        }
        other => (StateRetShape::Direct, other),
    };
    let mut path = Vec::new();
    mark_cross_path_reads(&st_out, &mut path, ctx.cfg.max_trie_depth, &mut acc);
    let trie = extract_trie_from_state_out(&st_out, &acc, &mut path, ctx.cfg.max_trie_depth);
    (shape, trie, acc.cost, acc.has_barrier)
}

/// Collect direct `CallKey` callees referenced inside `root` (memoized over `IrArena` DAG).
fn collect_direct_callees(
    arena: &IrArena,
    root: IrId,
    top_layer_of_slot: &HashMap<u32, u32>,
) -> Vec<CallKey> {
    let mut seen: HashSet<IrId> = HashSet::new();
    let mut callees: BTreeSet<CallKey> = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match arena.node(id) {
            IrNode::Slot(sid) => {
                if let Some(&layer) = top_layer_of_slot.get(&sid) {
                    callees.insert(CallKey { slot: sid, layer });
                }
            }
            IrNode::Layer { slot, layer } => {
                callees.insert(CallKey { slot, layer });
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
                let p = arena.par_plan(plan);
                stack.push(p.state_in);
                for br in &p.branches {
                    stack.push(br.expr);
                }
                stack.push(p.cont);
            }
            _ => {}
        }
    }
    callees.into_iter().collect()
}

/// Iterative Tarjan SCC decomposition returning SCCs in **reverse topological order**
/// (callees strictly before callers!) (`R1V-S2-08`).
fn tarjan_sccs_reverse_topo(n: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut index = 0usize;
    let mut disc: Vec<usize> = vec![usize::MAX; n];
    let mut low: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if disc[start] != usize::MAX {
            continue;
        }
        disc[start] = index;
        low[start] = index;
        index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, ei)) = call_stack.last_mut() {
            let v_val = *v;
            if *ei < adj[v_val].len() {
                let w = adj[v_val][*ei];
                *ei += 1;
                if disc[w] == usize::MAX {
                    disc[w] = index;
                    low[w] = index;
                    index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    low[v_val] = low[v_val].min(disc[w]);
                }
            } else {
                call_stack.pop();
                if let Some((parent, _)) = call_stack.last() {
                    low[*parent] = low[*parent].min(low[v_val]);
                }
                if low[v_val] == disc[v_val] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v_val {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

fn widen_summary_top(s: &FnSummary) -> FnSummary {
    FnSummary {
        param_owns: s.param_owns.clone(),
        runtime_arity: s.runtime_arity,
        cost: s.cost.max(IrCost::Loop(0)),
        has_barrier: true,
        state_transforms: Vec::new(),
        param_reads: vec![true; s.runtime_arity],
        confluent_op_id: s.confluent_op_id,
    }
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
        let (param_owns, is_rec) = match arena.node(root) {
            IrNode::Lam { params, .. } => (arena.own_slice(params).to_vec(), false),
            IrNode::Rec { params, .. } => (arena.own_slice(params).to_vec(), true),
            _ => (Vec::new(), false),
        };
        let arity = param_owns.iter().filter(|&&o| o != IrOwn::Erased).count();
        summaries.insert(
            key,
            FnSummary {
                param_owns,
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

    // `R1V-S2-08`: Reverse-topological SCC Gauss-Seidel fixed-point iteration with sound `⊤`
    // widening! Acyclic call chains of ANY depth converge in 1 pass; non-converging cyclic SCCs
    // widen to sound `⊤` (`has_barrier = true`, `param_reads = all true`, no `state_transforms`).
    let key_to_idx: HashMap<CallKey, usize> = callables
        .iter()
        .enumerate()
        .map(|(i, &(_, k, _))| (k, i))
        .collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); callables.len()];
    for (i, &(_, _, root)) in callables.iter().enumerate() {
        for callee in collect_direct_callees(arena, root, &top_layer_of_slot) {
            if let Some(&ci) = key_to_idx.get(&callee) {
                adj[i].push(ci);
            }
        }
    }
    let sccs = tarjan_sccs_reverse_topo(callables.len(), &adj);
    for scc in sccs {
        let is_cyclic = scc.len() > 1 || adj[scc[0]].contains(&scc[0]);
        if !is_cyclic {
            let (_, key, root) = callables[scc[0]];
            let ctx = AnalyzerCtx {
                arena,
                top_layer_of_slot: &top_layer_of_slot,
                summaries: &summaries,
                confluent_by_slot: &confluent_by_slot,
                cfg,
            };
            let next = analyze_one_callable(&ctx, key, root);
            summaries.insert(key, next);
            continue;
        }
        let mut converged = false;
        for _round in 0..MAX_FIXED_POINT_ROUNDS {
            let mut changed = false;
            for &idx in &scc {
                let (_, key, root) = callables[idx];
                let next = {
                    let ctx = AnalyzerCtx {
                        arena,
                        top_layer_of_slot: &top_layer_of_slot,
                        summaries: &summaries,
                        confluent_by_slot: &confluent_by_slot,
                        cfg,
                    };
                    analyze_one_callable(&ctx, key, root)
                };
                if summaries.get(&key) != Some(&next) {
                    summaries.insert(key, next);
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for &idx in &scc {
                let key = callables[idx].1;
                if let Some(cur) = summaries.get(&key).cloned() {
                    summaries.insert(key, widen_summary_top(&cur));
                }
            }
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
                    param_owns: Vec::new(),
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
    let (body, param_owns, is_rec) = match ctx.arena.node(root) {
        IrNode::Lam { params, body } => (body, ctx.arena.own_slice(params).to_vec(), false),
        IrNode::Rec { params, body } => (body, ctx.arena.own_slice(params).to_vec(), true),
        _ => {
            let mut env = Vec::new();
            let mut acc = EffectAcc::new();
            let _ = ctx.eval_abs(root, &mut env, &mut acc, 0);
            return FnSummary {
                param_owns: Vec::new(),
                runtime_arity: 0,
                cost: acc.cost,
                has_barrier: acc.has_barrier,
                state_transforms: Vec::new(),
                param_reads: Vec::new(),
                confluent_op_id,
            };
        }
    };
    let runtime_arity = param_owns.iter().filter(|&&o| o != IrOwn::Erased).count();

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
                || !acc_chk.array_reads.is_empty()
                || !acc_chk.touched_paths.is_empty();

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
        param_owns,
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

/// Collect free runtime variable indices (0-based de Bruijn) referenced inside `root`
/// (memoized over `(IrId, depth)` to avoid exponential blowup on DAGs, `R1V-S2-14`).
fn collect_free_vars(arena: &IrArena, root: IrId) -> HashSet<u32> {
    let mut free = HashSet::new();
    let mut visited: HashSet<(IrId, u32)> = HashSet::new();
    let mut stack = vec![(root, 0u32)];
    while let Some((id, d)) = stack.pop() {
        if !visited.insert((id, d)) {
            continue;
        }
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

/// Count syntactic occurrences of runtime `Var(0)` inside `root`, stopping at `2`
/// (`R1V-S2-06`: ensures `branch_state_own = IrOwn::Move` is only emitted when `Var(0)` is single-use).
fn count_var0_uses(arena: &IrArena, root: IrId) -> usize {
    let mut stack = vec![(root, 0u32)];
    let mut count = 0usize;
    let mut steps = 0usize;
    while let Some((id, target)) = stack.pop() {
        steps += 1;
        if steps > 1024 {
            return 2;
        }
        match arena.node(id) {
            IrNode::Var(idx) => {
                if idx == target {
                    count += 1;
                    if count >= 2 {
                        return 2;
                    }
                }
            }
            IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                for &a in arena.id_slice(args) {
                    stack.push((a, target));
                }
            }
            IrNode::Lam { params, body } => {
                let live = arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                stack.push((body, target + live));
            }
            IrNode::Rec { params, body } => {
                let live = arena
                    .own_slice(params)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                stack.push((body, target + 1 + live));
            }
            IrNode::App { fun, args, .. } => {
                stack.push((fun, target));
                for &a in arena.id_slice(args) {
                    stack.push((a, target));
                }
            }
            IrNode::Let { val, body, .. } => {
                stack.push((val, target));
                stack.push((body, target + 1));
            }
            IrNode::Pair { fst, snd } => {
                stack.push((fst, target));
                stack.push((snd, target));
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                stack.push((scrut, target));
                let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                stack.push((body, target + add));
            }
            IrNode::Match { scrut, arms } => {
                stack.push((scrut, target));
                for a in arena.arm_slice(arms) {
                    let live = arena
                        .own_slice(a.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    stack.push((a.body, target + live));
                }
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                stack.push((cond, target));
                stack.push((then_br, target));
                stack.push((else_br, target));
            }
            IrNode::Borrow {
                target: tgt,
                obs,
                cont,
                obs_erased,
                ..
            } => {
                stack.push((tgt, target));
                if !obs_erased {
                    stack.push((obs, target + 1));
                }
                stack.push((cont, target + 1 + u32::from(!obs_erased)));
            }
            IrNode::Lazy { body } | IrNode::Force(body) => stack.push((body, target)),
            IrNode::TryAlt { primary, fallback } => {
                stack.push((primary, target));
                stack.push((fallback, target));
            }
            IrNode::ParState { .. } => return 2,
            _ => {}
        }
    }
    count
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
    remap_ir_levels_depth(arena, root, old_depth, new_depth, level_map, cutoff, 0)
}

#[inline(never)]
fn remap_ir_levels_depth(
    arena: &mut IrArena,
    root: IrId,
    old_depth: u32,
    new_depth: u32,
    level_map: &HashMap<u32, u32>,
    cutoff: u32,
    rec_depth: usize,
) -> Result<IrId, ObjError> {
    if rec_depth >= MAX_AUTOPAR_REWRITE_DEPTH {
        return Err(ObjError::ResourceLimitExceeded(
            "autopar remap_ir_levels depth limit exceeded".into(),
        ));
    }
    // `R1V-S2-14` & `R1H-HC-05`: peel `Let`, `LetPair`, AND `ParState` spines iteratively so
    // arbitrary sequential chains stay `O(1)` Rust stack!
    enum RemapSpineFrame {
        Let {
            own: IrOwn,
            val: IrId,
        },
        LetPair {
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
    if matches!(
        arena.node(root),
        IrNode::Let { .. } | IrNode::LetPair { .. } | IrNode::ParState { .. }
    ) {
        let mut frames: Vec<RemapSpineFrame> = Vec::new();
        let mut cur = root;
        let mut cur_cut = cutoff;
        loop {
            match arena.node(cur) {
                IrNode::Let { own, val, body } => {
                    let nv = remap_ir_levels_depth(
                        arena,
                        val,
                        old_depth,
                        new_depth,
                        level_map,
                        cur_cut,
                        rec_depth + 1,
                    )?;
                    frames.push(RemapSpineFrame::Let { own, val: nv });
                    cur_cut += 1;
                    cur = body;
                }
                IrNode::LetPair {
                    own1,
                    own2,
                    scrut,
                    body,
                } => {
                    let ns = remap_ir_levels_depth(
                        arena,
                        scrut,
                        old_depth,
                        new_depth,
                        level_map,
                        cur_cut,
                        rec_depth + 1,
                    )?;
                    frames.push(RemapSpineFrame::LetPair {
                        own1,
                        own2,
                        scrut: ns,
                    });
                    cur_cut += u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                    cur = body;
                }
                IrNode::ParState { plan } => {
                    let orig = arena.par_plan(plan).clone();
                    let ns = remap_ir_levels_depth(
                        arena,
                        orig.state_in,
                        old_depth,
                        new_depth,
                        level_map,
                        cur_cut,
                        rec_depth + 1,
                    )?;
                    let mut new_branches = Vec::with_capacity(orig.branches.len());
                    for br in orig.branches {
                        let ne = remap_ir_levels_depth(
                            arena,
                            br.expr,
                            old_depth,
                            new_depth,
                            level_map,
                            cur_cut + 1,
                            rec_depth + 1,
                        )?;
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
                    // `R1H-HA-02` / `R1H-HB-02`: mirror `IrNode::Var` cutoff handling on nested
                    // `ParState` `SymBound`s and fail closed if any level is missing!
                    let remap_bound = |v: u32| -> Option<SymBound> {
                        if v < cur_cut {
                            return Some(SymBound::VarPlus {
                                outer_db: v,
                                off: 0,
                            });
                        }
                        let rel = v - cur_cut;
                        let old_lvl = old_depth.checked_sub(rel + 1)?;
                        let new_lvl = *level_map.get(&old_lvl)?;
                        Some(SymBound::VarPlus {
                            outer_db: cur_cut + (new_depth - 1 - new_lvl),
                            off: 0,
                        })
                    };
                    let njoin = remap_join_plan(&orig.join, &remap_bound)?;
                    let cont_add = 1 + orig.side_owns.len() as u32;
                    frames.push(RemapSpineFrame::ParState {
                        state_in: ns,
                        state_in_linear: orig.state_in_linear,
                        empty_slots: orig.empty_slots,
                        branches: new_branches,
                        join: njoin,
                        state_own: orig.state_own,
                        side_owns: orig.side_owns,
                    });
                    cur_cut += cont_add;
                    cur = orig.cont;
                }
                _ => break,
            }
        }
        let mut acc = remap_ir_levels_depth(
            arena,
            cur,
            old_depth,
            new_depth,
            level_map,
            cur_cut,
            rec_depth + 1,
        )?;
        for frame in frames.into_iter().rev() {
            acc = match frame {
                RemapSpineFrame::Let { own, val } => arena.push_node(IrNode::Let {
                    own,
                    val,
                    body: acc,
                })?,
                RemapSpineFrame::LetPair { own1, own2, scrut } => {
                    arena.push_node(IrNode::LetPair {
                        own1,
                        own2,
                        scrut,
                        body: acc,
                    })?
                }
                RemapSpineFrame::ParState {
                    state_in,
                    state_in_linear,
                    empty_slots,
                    branches,
                    join,
                    state_own,
                    side_owns,
                } => {
                    let pid = arena.push_par_plan(IrParPlan {
                        state_in,
                        state_in_linear,
                        empty_slots,
                        branches,
                        join,
                        cont: acc,
                        state_own,
                        side_owns,
                    })?;
                    arena.push_node(IrNode::ParState { plan: pid })?
                }
            };
        }
        return Ok(acc);
    }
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
                out.push(remap_ir_levels_depth(
                    arena,
                    id,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff,
                    rec_depth + 1,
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
            let nb = remap_ir_levels_depth(
                arena,
                body,
                old_depth,
                new_depth,
                level_map,
                cutoff + live,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::Lam { params, body: nb })
        }
        IrNode::Rec { params, body } => {
            let live = arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count() as u32;
            let nb = remap_ir_levels_depth(
                arena,
                body,
                old_depth,
                new_depth,
                level_map,
                cutoff + 1 + live,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::Rec { params, body: nb })
        }
        IrNode::App { fun, args, is_tail } => {
            let nf = remap_ir_levels_depth(
                arena,
                fun,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let ids: Vec<IrId> = arena.id_slice(args).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(remap_ir_levels_depth(
                    arena,
                    id,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff,
                    rec_depth + 1,
                )?);
            }
            let r = arena.push_ids(&out)?;
            arena.push_node(IrNode::App {
                fun: nf,
                args: r,
                is_tail,
            })
        }
        IrNode::Let { .. } => unreachable!("handled iteratively above"),
        IrNode::Pair { fst, snd } => {
            let nf = remap_ir_levels_depth(
                arena,
                fst,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let ns = remap_ir_levels_depth(
                arena,
                snd,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::Pair { fst: nf, snd: ns })
        }
        IrNode::LetPair { .. } => unreachable!("handled iteratively above"),
        IrNode::Ctor {
            data,
            ctor_idx,
            fields,
        } => {
            let ids: Vec<IrId> = arena.id_slice(fields).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(remap_ir_levels_depth(
                    arena,
                    id,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff,
                    rec_depth + 1,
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
            let ns = remap_ir_levels_depth(
                arena,
                scrut,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let arm_list: Vec<IrArm> = arena.arm_slice(arms).to_vec();
            let mut out = Vec::with_capacity(arm_list.len());
            for a in arm_list {
                let live = arena
                    .own_slice(a.field_owns)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                let nb = remap_ir_levels_depth(
                    arena,
                    a.body,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff + live,
                    rec_depth + 1,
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
            let nc = remap_ir_levels_depth(
                arena,
                cond,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let nt = remap_ir_levels_depth(
                arena,
                then_br,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let ne = remap_ir_levels_depth(
                arena,
                else_br,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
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
            let nt = remap_ir_levels_depth(
                arena,
                target,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let no = if obs_erased {
                IrId::ERASED
            } else {
                remap_ir_levels_depth(
                    arena,
                    obs,
                    old_depth,
                    new_depth,
                    level_map,
                    cutoff + 1,
                    rec_depth + 1,
                )?
            };
            let nc = remap_ir_levels_depth(
                arena,
                cont,
                old_depth,
                new_depth,
                level_map,
                cutoff + 1 + u32::from(!obs_erased),
                rec_depth + 1,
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
            let nb = remap_ir_levels_depth(
                arena,
                body,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::Lazy { body: nb })
        }
        IrNode::Force(inner) => {
            let ni = remap_ir_levels_depth(
                arena,
                inner,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::Force(ni))
        }
        IrNode::TryAlt { primary, fallback } => {
            let np = remap_ir_levels_depth(
                arena,
                primary,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            let nf = remap_ir_levels_depth(
                arena,
                fallback,
                old_depth,
                new_depth,
                level_map,
                cutoff,
                rec_depth + 1,
            )?;
            arena.push_node(IrNode::TryAlt {
                primary: np,
                fallback: nf,
            })
        }
        IrNode::ParState { .. } => unreachable!("handled iteratively above"),
    }
}

fn remap_join_plan<F>(jp: &JoinPlan, f: &F) -> Result<JoinPlan, ObjError>
where
    F: Fn(u32) -> Option<SymBound>,
{
    Ok(match jp {
        JoinPlan::KeepInput => JoinPlan::KeepInput,
        JoinPlan::TakeBranch(b) => JoinPlan::TakeBranch(*b),
        JoinPlan::ConfluentFold { op_slot, branches } => JoinPlan::ConfluentFold {
            op_slot: *op_slot,
            branches: branches.clone(),
        },
        JoinPlan::ArrayDisjointMerge {
            base_branch,
            patches,
        } => {
            let mut np = Vec::with_capacity(patches.len());
            for (b, p) in patches {
                np.push((*b, remap_patch_spec(p, f)?));
            }
            JoinPlan::ArrayDisjointMerge {
                base_branch: *base_branch,
                patches: np,
            }
        }
        JoinPlan::StitchCtor {
            data,
            ctor_idx,
            fields,
        } => {
            let mut nf = Vec::with_capacity(fields.len());
            for c in fields {
                nf.push(remap_join_plan(c, f)?);
            }
            JoinPlan::StitchCtor {
                data: *data,
                ctor_idx: *ctor_idx,
                fields: nf,
            }
        }
    })
}

fn remap_patch_spec<F>(ps: &ArrayPatchSpec, f: &F) -> Result<ArrayPatchSpec, ObjError>
where
    F: Fn(u32) -> Option<SymBound>,
{
    Ok(match ps {
        ArrayPatchSpec::Range { lo, hi } => ArrayPatchSpec::Range {
            lo: remap_sym_bound(*lo, f).ok_or_else(|| {
                ObjError::ResourceLimitExceeded("autopar remap missing symbolic bound (lo)".into())
            })?,
            hi: remap_sym_bound(*hi, f).ok_or_else(|| {
                ObjError::ResourceLimitExceeded("autopar remap missing symbolic bound (hi)".into())
            })?,
        },
        ArrayPatchSpec::Stride { stride, rem } => ArrayPatchSpec::Stride {
            stride: *stride,
            rem: *rem,
        },
        ArrayPatchSpec::Multi(v) => {
            let mut out = Vec::with_capacity(v.len());
            for x in v {
                out.push(remap_patch_spec(x, f)?);
            }
            ArrayPatchSpec::Multi(out)
        }
    })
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
        /// Exact return shape (`Direct`, `PairFst`, or `PairFstErased` for proof-carrying sigmas, `R2H-HB-03`/`HA-01`).
        ret_shape: StateRetShape,
        /// Optional `(side_ret_lvl, side_own)` for `LetPair (state, side)` with live `side`.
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
    /// Bottom-up memoized sorted free-var de Bruijn indices per immutable `IrId` (`R1V-S2-14`).
    free_vars_cache: HashMap<IrId, Vec<u32>>,
    /// Total elements cached in `free_vars_cache` (`R1H-HC-05` `O(N^2)` RAM guard).
    free_vars_cache_elems: usize,
    free_vars_budget_hit: bool,
    /// Amortized `O(1)` reusable `AbsVal::Idx(VarPlus)` template buffer (`R1H-HC-05`).
    abs_env_buf: Vec<AbsVal>,
    /// Amortized `O(1)` reusable `AbsVal::Unknown` barrier buffer (`R1H-HC-05`).
    unknown_env_buf: Vec<AbsVal>,
}

impl<'a> Rewriter<'a> {
    /// Iterative post-order bottom-up computation of sorted free runtime de Bruijn indices for
    /// `root`, cached per immutable `IrId` with total element budget (`R1V-S2-14`, `R1H-HC-05`,
    /// `R2V-S2-04`: returns `None` on budget exhaustion so callers ALWAYS fail closed!).
    fn free_vars_cached(&mut self, root: IrId) -> Option<&[u32]> {
        if self.free_vars_budget_hit {
            return None;
        }
        if !self.free_vars_cache.contains_key(&root) {
            let mut stack: Vec<(IrId, bool)> = vec![(root, false)];
            while let Some((id, expanded)) = stack.pop() {
                if self.free_vars_cache.contains_key(&id) {
                    continue;
                }
                if !expanded {
                    stack.push((id, true));
                    match self.arena.node(id) {
                        IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                            for &a in self.arena.id_slice(args) {
                                if !self.free_vars_cache.contains_key(&a) {
                                    stack.push((a, false));
                                }
                            }
                        }
                        IrNode::Lam { body, .. }
                        | IrNode::Rec { body, .. }
                        | IrNode::Lazy { body }
                        | IrNode::Force(body) => {
                            if !self.free_vars_cache.contains_key(&body) {
                                stack.push((body, false));
                            }
                        }
                        IrNode::App { fun, args, .. } => {
                            if !self.free_vars_cache.contains_key(&fun) {
                                stack.push((fun, false));
                            }
                            for &a in self.arena.id_slice(args) {
                                if !self.free_vars_cache.contains_key(&a) {
                                    stack.push((a, false));
                                }
                            }
                        }
                        IrNode::Let { val, body, .. }
                        | IrNode::LetPair {
                            scrut: val, body, ..
                        } => {
                            if !self.free_vars_cache.contains_key(&val) {
                                stack.push((val, false));
                            }
                            if !self.free_vars_cache.contains_key(&body) {
                                stack.push((body, false));
                            }
                        }
                        IrNode::Pair { fst, snd } => {
                            if !self.free_vars_cache.contains_key(&fst) {
                                stack.push((fst, false));
                            }
                            if !self.free_vars_cache.contains_key(&snd) {
                                stack.push((snd, false));
                            }
                        }
                        IrNode::Match { scrut, arms } => {
                            if !self.free_vars_cache.contains_key(&scrut) {
                                stack.push((scrut, false));
                            }
                            for a in self.arena.arm_slice(arms) {
                                if !self.free_vars_cache.contains_key(&a.body) {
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
                                if !self.free_vars_cache.contains_key(&c) {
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
                            if !self.free_vars_cache.contains_key(&target) {
                                stack.push((target, false));
                            }
                            if !obs_erased && !self.free_vars_cache.contains_key(&obs) {
                                stack.push((obs, false));
                            }
                            if !self.free_vars_cache.contains_key(&cont) {
                                stack.push((cont, false));
                            }
                        }
                        IrNode::TryAlt { primary, fallback } => {
                            for c in [primary, fallback] {
                                if !self.free_vars_cache.contains_key(&c) {
                                    stack.push((c, false));
                                }
                            }
                        }
                        IrNode::ParState { plan } => {
                            let p = self.arena.par_plan(plan).clone();
                            if !self.free_vars_cache.contains_key(&p.state_in) {
                                stack.push((p.state_in, false));
                            }
                            for br in &p.branches {
                                if !self.free_vars_cache.contains_key(&br.expr) {
                                    stack.push((br.expr, false));
                                }
                            }
                            if !self.free_vars_cache.contains_key(&p.cont) {
                                stack.push((p.cont, false));
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
                let mut out: Vec<u32> = Vec::new();
                let add_shifted = |out: &mut Vec<u32>,
                                   cache: &HashMap<IrId, Vec<u32>>,
                                   child: IrId,
                                   shift: u32| {
                    if let Some(fv) = cache.get(&child) {
                        for &v in fv {
                            if let Some(sv) = v.checked_sub(shift) {
                                out.push(sv);
                            }
                        }
                    }
                };
                match self.arena.node(id) {
                    IrNode::Var(idx) => out.push(idx),
                    IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                        for &a in self.arena.id_slice(args) {
                            add_shifted(&mut out, &self.free_vars_cache, a, 0);
                        }
                    }
                    IrNode::Lam { params, body } => {
                        let live = self
                            .arena
                            .own_slice(params)
                            .iter()
                            .filter(|&&o| o != IrOwn::Erased)
                            .count() as u32;
                        add_shifted(&mut out, &self.free_vars_cache, body, live);
                    }
                    IrNode::Rec { params, body } => {
                        let live = self
                            .arena
                            .own_slice(params)
                            .iter()
                            .filter(|&&o| o != IrOwn::Erased)
                            .count() as u32;
                        add_shifted(&mut out, &self.free_vars_cache, body, 1 + live);
                    }
                    IrNode::App { fun, args, .. } => {
                        add_shifted(&mut out, &self.free_vars_cache, fun, 0);
                        for &a in self.arena.id_slice(args) {
                            add_shifted(&mut out, &self.free_vars_cache, a, 0);
                        }
                    }
                    IrNode::Let { val, body, .. } => {
                        add_shifted(&mut out, &self.free_vars_cache, val, 0);
                        add_shifted(&mut out, &self.free_vars_cache, body, 1);
                    }
                    IrNode::Pair { fst, snd } => {
                        add_shifted(&mut out, &self.free_vars_cache, fst, 0);
                        add_shifted(&mut out, &self.free_vars_cache, snd, 0);
                    }
                    IrNode::LetPair {
                        own1,
                        own2,
                        scrut,
                        body,
                    } => {
                        add_shifted(&mut out, &self.free_vars_cache, scrut, 0);
                        let add =
                            u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                        add_shifted(&mut out, &self.free_vars_cache, body, add);
                    }
                    IrNode::Match { scrut, arms } => {
                        add_shifted(&mut out, &self.free_vars_cache, scrut, 0);
                        for a in self.arena.arm_slice(arms) {
                            let live = self
                                .arena
                                .own_slice(a.field_owns)
                                .iter()
                                .filter(|&&o| o != IrOwn::Erased)
                                .count() as u32;
                            add_shifted(&mut out, &self.free_vars_cache, a.body, live);
                        }
                    }
                    IrNode::If {
                        cond,
                        then_br,
                        else_br,
                    } => {
                        add_shifted(&mut out, &self.free_vars_cache, cond, 0);
                        add_shifted(&mut out, &self.free_vars_cache, then_br, 0);
                        add_shifted(&mut out, &self.free_vars_cache, else_br, 0);
                    }
                    IrNode::Borrow {
                        target,
                        obs,
                        cont,
                        obs_erased,
                        ..
                    } => {
                        add_shifted(&mut out, &self.free_vars_cache, target, 0);
                        if !obs_erased {
                            add_shifted(&mut out, &self.free_vars_cache, obs, 1);
                        }
                        add_shifted(
                            &mut out,
                            &self.free_vars_cache,
                            cont,
                            1 + u32::from(!obs_erased),
                        );
                    }
                    IrNode::Lazy { body } | IrNode::Force(body) => {
                        add_shifted(&mut out, &self.free_vars_cache, body, 0);
                    }
                    IrNode::TryAlt { primary, fallback } => {
                        add_shifted(&mut out, &self.free_vars_cache, primary, 0);
                        add_shifted(&mut out, &self.free_vars_cache, fallback, 0);
                    }
                    IrNode::ParState { plan } => {
                        let p = self.arena.par_plan(plan);
                        add_shifted(&mut out, &self.free_vars_cache, p.state_in, 0);
                        p.join.collect_outer_vars(&mut out);
                        for br in &p.branches {
                            add_shifted(&mut out, &self.free_vars_cache, br.expr, 1);
                        }
                        add_shifted(
                            &mut out,
                            &self.free_vars_cache,
                            p.cont,
                            1 + p.side_owns.len() as u32,
                        );
                    }
                    _ => {}
                }
                out.sort_unstable();
                out.dedup();
                self.free_vars_cache_elems =
                    self.free_vars_cache_elems.saturating_add(out.len().max(1));
                if self.free_vars_cache_elems > MAX_FREE_VARS_CACHE_ELEMS {
                    self.free_vars_budget_hit = true;
                    return None;
                }
                self.free_vars_cache.insert(id, out);
            }
        }
        self.free_vars_cache.get(&root).map(Vec::as_slice)
    }

    #[inline]
    fn contains_free_lvl(&mut self, id: IrId, depth: u32, target_lvl: u32) -> bool {
        let Some(db) = depth.checked_sub(target_lvl + 1) else {
            return false;
        };
        // `R2V-S2-04`: fail CLOSED (`true`) when free-vars budget is exhausted!
        match self.free_vars_cached(id) {
            Some(fvs) => fvs.binary_search(&db).is_ok(),
            None => true,
        }
    }

    #[inline]
    fn free_lvls_set(&mut self, id: IrId, depth: u32) -> Option<HashSet<u32>> {
        let fvs = self.free_vars_cached(id)?;
        Some(
            fvs.iter()
                .filter_map(|&db| depth.checked_sub(db + 1))
                .collect(),
        )
    }

    #[inline(never)]
    fn rewrite(
        &mut self,
        id: IrId,
        lvl_owns: &mut Vec<IrOwn>,
        rw_depth: usize,
    ) -> Result<IrId, ObjError> {
        if rw_depth >= MAX_AUTOPAR_REWRITE_DEPTH {
            return Ok(id);
        }
        match self.arena.node(id) {
            IrNode::Let { .. } | IrNode::LetPair { .. } => {
                self.rewrite_let_spine(id, lvl_owns, rw_depth)
            }
            IrNode::Lam { params, body } => {
                let owns: Vec<IrOwn> = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .copied()
                    .filter(|&o| o != IrOwn::Erased)
                    .collect();
                let saved = lvl_owns.len();
                lvl_owns.extend(owns);
                let nb = self.rewrite(body, lvl_owns, rw_depth + 1);
                lvl_owns.truncate(saved);
                let nb = nb?;
                if nb == body {
                    Ok(id)
                } else {
                    self.arena.push_node(IrNode::Lam { params, body: nb })
                }
            }
            IrNode::Rec { params, body } => {
                let owns: Vec<IrOwn> = self
                    .arena
                    .own_slice(params)
                    .iter()
                    .copied()
                    .filter(|&o| o != IrOwn::Erased)
                    .collect();
                let saved = lvl_owns.len();
                lvl_owns.push(IrOwn::Copy); // self_rec
                lvl_owns.extend(owns);
                let nb = self.rewrite(body, lvl_owns, rw_depth + 1);
                lvl_owns.truncate(saved);
                let nb = nb?;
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
                let nt = self.rewrite(target, lvl_owns, rw_depth + 1)?;
                let no = if obs_erased {
                    IrId::ERASED
                } else {
                    lvl_owns.push(IrOwn::Borrow);
                    let r = self.rewrite(obs, lvl_owns, rw_depth + 1);
                    lvl_owns.pop();
                    r?
                };
                let saved = lvl_owns.len();
                lvl_owns.push(target_own);
                if !obs_erased {
                    lvl_owns.push(obs_own);
                }
                let nc = self.rewrite(cont, lvl_owns, rw_depth + 1);
                lvl_owns.truncate(saved);
                let nc = nc?;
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
                let nc = self.rewrite(cond, lvl_owns, rw_depth + 1)?;
                let nt = self.rewrite(then_br, lvl_owns, rw_depth + 1)?;
                let ne = self.rewrite(else_br, lvl_owns, rw_depth + 1)?;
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
                let ns = self.rewrite(scrut, lvl_owns, rw_depth + 1)?;
                let arm_list: Vec<IrArm> = self.arena.arm_slice(arms).to_vec();
                let mut changed = ns != scrut;
                let mut new_arms = Vec::with_capacity(arm_list.len());
                for a in arm_list {
                    let fowns: Vec<IrOwn> = self
                        .arena
                        .own_slice(a.field_owns)
                        .iter()
                        .copied()
                        .filter(|&o| o != IrOwn::Erased)
                        .collect();
                    let saved = lvl_owns.len();
                    lvl_owns.extend(fowns);
                    let nb = self.rewrite(a.body, lvl_owns, rw_depth + 1);
                    lvl_owns.truncate(saved);
                    let nb = nb?;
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

    /// `R1V-S2-14`: Iteratively peel non-chain `Let`/`LetPair` spines in `O(1)` Rust stack!
    fn rewrite_let_spine(
        &mut self,
        start_id: IrId,
        lvl_owns: &mut Vec<IrOwn>,
        rw_depth: usize,
    ) -> Result<IrId, ObjError> {
        enum SpineFrame {
            Let {
                orig: IrId,
                own: IrOwn,
                orig_val: IrId,
                new_val: IrId,
                orig_body: IrId,
            },
            LetPair {
                orig: IrId,
                own1: IrOwn,
                own2: IrOwn,
                orig_scrut: IrId,
                new_scrut: IrId,
                orig_body: IrId,
            },
        }
        let saved = lvl_owns.len();
        let mut frames: Vec<SpineFrame> = Vec::new();
        let mut cur = start_id;
        let tail_res = loop {
            match self.arena.node(cur) {
                IrNode::Let { .. } | IrNode::LetPair { .. } => {
                    if let Some(rewritten) = self.try_rewrite_chain(cur, lvl_owns, rw_depth)? {
                        break Ok(rewritten);
                    }
                    match self.arena.node(cur) {
                        IrNode::Let { own, val, body } => {
                            let nv = match self.rewrite(val, lvl_owns, rw_depth + 1) {
                                Ok(v) => v,
                                Err(e) => break Err(e),
                            };
                            frames.push(SpineFrame::Let {
                                orig: cur,
                                own,
                                orig_val: val,
                                new_val: nv,
                                orig_body: body,
                            });
                            lvl_owns.push(own);
                            cur = body;
                        }
                        IrNode::LetPair {
                            own1,
                            own2,
                            scrut,
                            body,
                        } => {
                            let ns = match self.rewrite(scrut, lvl_owns, rw_depth + 1) {
                                Ok(v) => v,
                                Err(e) => break Err(e),
                            };
                            frames.push(SpineFrame::LetPair {
                                orig: cur,
                                own1,
                                own2,
                                orig_scrut: scrut,
                                new_scrut: ns,
                                orig_body: body,
                            });
                            if own1 != IrOwn::Erased {
                                lvl_owns.push(own1);
                            }
                            if own2 != IrOwn::Erased {
                                lvl_owns.push(own2);
                            }
                            cur = body;
                        }
                        _ => unreachable!(),
                    }
                }
                _ => break self.rewrite(cur, lvl_owns, rw_depth + 1),
            }
        };
        lvl_owns.truncate(saved);
        let mut acc = tail_res?;
        for fr in frames.into_iter().rev() {
            acc = match fr {
                SpineFrame::Let {
                    orig,
                    own,
                    orig_val,
                    new_val,
                    orig_body,
                } => {
                    if new_val == orig_val && acc == orig_body {
                        orig
                    } else {
                        self.arena.push_node(IrNode::Let {
                            own,
                            val: new_val,
                            body: acc,
                        })?
                    }
                }
                SpineFrame::LetPair {
                    orig,
                    own1,
                    own2,
                    orig_scrut,
                    new_scrut,
                    orig_body,
                } => {
                    if new_scrut == orig_scrut && acc == orig_body {
                        orig
                    } else {
                        self.arena.push_node(IrNode::LetPair {
                            own1,
                            own2,
                            scrut: new_scrut,
                            body: acc,
                        })?
                    }
                }
            };
        }
        Ok(acc)
    }

    fn analyze_step_at_depth(
        &mut self,
        expr: IrId,
        depth: u32,
        state_lvl: u32,
    ) -> (StateRetShape, FieldTrie, IrCost, bool) {
        // `R1H-HC-05`: lazily grow reusable `abs_env_buf` once so deep `Let` spines stay `O(1)`!
        let target_len = depth as usize;
        let cur_len = self.abs_env_buf.len();
        if cur_len < target_len {
            self.abs_env_buf.reserve(target_len - cur_len);
            for lvl in cur_len..target_len {
                self.abs_env_buf.push(AbsVal::Idx(AbsIdx::VarPlus {
                    var: lvl as u32,
                    off: 0,
                }));
            }
        } else if cur_len > target_len {
            self.abs_env_buf.truncate(target_len);
        }
        let ctx = AnalyzerCtx {
            arena: self.arena,
            top_layer_of_slot: self.top_layer_of_slot,
            summaries: self.summaries,
            confluent_by_slot: self.confluent_by_slot,
            cfg: self.cfg,
        };
        analyze_expr_footprint_in_buf(&ctx, expr, &mut self.abs_env_buf, state_lvl as usize)
    }

    fn expr_has_barrier(&mut self, expr: IrId, depth: u32) -> bool {
        let target_len = depth as usize;
        if self.unknown_env_buf.len() < target_len {
            self.unknown_env_buf.resize(target_len, AbsVal::Unknown);
        } else {
            self.unknown_env_buf.truncate(target_len);
        }
        let mut acc = EffectAcc::new();
        let ctx = AnalyzerCtx {
            arena: self.arena,
            top_layer_of_slot: self.top_layer_of_slot,
            summaries: self.summaries,
            confluent_by_slot: self.confluent_by_slot,
            cfg: self.cfg,
        };
        let _ = ctx.eval_abs(expr, &mut self.unknown_env_buf, &mut acc, 0);
        self.unknown_env_buf.truncate(target_len);
        acc.has_barrier
    }

    /// Try to detect and rewrite a sequential state-threading `Let`/`LetPair` chain starting at
    /// `start_id` (returns `Ok(None)` if `start_id` does not begin a `>= 2`-step chain).
    #[inline(never)]
    fn try_rewrite_chain(
        &mut self,
        start_id: IrId,
        lvl_owns: &mut Vec<IrOwn>,
        rw_depth: usize,
    ) -> Result<Option<IrId>, ObjError> {
        if self.free_vars_budget_hit {
            return Ok(None);
        }
        let start_depth = lvl_owns.len() as u32;
        // Check if `start_id` begins a state-threading chain on some live variable `init_state_lvl`.
        let first_val = match self.arena.node(start_id) {
            IrNode::Let { val, .. } => val,
            IrNode::LetPair { scrut, own1, .. } if own1 != IrOwn::Erased => scrut,
            _ => return Ok(None),
        };
        let first_free: Vec<u32> = {
            let Some(fvs) = self.free_vars_cached(first_val) else {
                return Ok(None);
            };
            let mut v: Vec<u32> = fvs
                .iter()
                .filter_map(|&db| start_depth.checked_sub(db + 1))
                .collect();
            v.sort_unstable();
            v.reverse(); // prefer innermost bound candidate state var first
            v.truncate(MAX_CHAIN_CANDIDATES);
            v
        };
        let expected_shape = match self.arena.node(start_id) {
            IrNode::Let { .. } => StateRetShape::Direct,
            IrNode::LetPair { .. } => StateRetShape::PairFst,
            _ => unreachable!(),
        };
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
        let mut init_state_lvl: Option<u32> = None;
        for cand_lvl in first_free {
            // Check cheap `first_val` footprint BEFORE checking body liveness (`R1V-S2-14`).
            let (shape, trie, _, _) = self.analyze_step_at_depth(first_val, start_depth, cand_lvl);
            if shape != expected_shape
                || matches!(trie, FieldTrie::Leaf(FieldAccess::ExclusiveWrite))
            {
                continue;
            }
            // Candidate state var must NOT remain live in `body` after step 0 consumes it!
            if self.contains_free_lvl(body_id, start_depth + body_add, cand_lvl) {
                if self.free_vars_budget_hit {
                    return Ok(None);
                }
                continue;
            }
            init_state_lvl = Some(cand_lvl);
            break;
        }
        let Some(init_lvl) = init_state_lvl else {
            return Ok(None);
        };

        // Greedily extract up to `MAX_CHAIN_WINDOW` items (state steps + interleaved pure Lets).
        let mut items: Vec<ChainItem> = Vec::new();
        let mut cur = start_id;
        let mut cur_depth = start_depth;
        let mut cur_state_lvl = init_lvl;
        let mut state_step_count = 0usize;

        while items.len() < MAX_CHAIN_WINDOW {
            if self.free_vars_budget_hit {
                return Ok(None);
            }
            match self.arena.node(cur) {
                IrNode::Let { own, val, body } => {
                    let Some(dep_lvls) = self.free_lvls_set(val, cur_depth) else {
                        return Ok(None);
                    };
                    if dep_lvls.contains(&cur_state_lvl) {
                        if self.contains_free_lvl(body, cur_depth + 1, cur_state_lvl) {
                            if self.free_vars_budget_hit {
                                return Ok(None);
                            }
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
                            ret_shape: StateRetShape::Direct,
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
                    let Some(dep_lvls) = self.free_lvls_set(scrut, cur_depth) else {
                        return Ok(None);
                    };
                    if !dep_lvls.contains(&cur_state_lvl)
                        || self.contains_free_lvl(body, cur_depth + add, cur_state_lvl)
                    {
                        if self.free_vars_budget_hit {
                            return Ok(None);
                        }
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
                    let (ret_shape, side_ret) = if own2 != IrOwn::Erased {
                        (StateRetShape::PairFst, Some((cur_depth + 1, own2)))
                    } else {
                        (StateRetShape::PairFstErased, None)
                    };
                    items.push(ChainItem::StateStep {
                        step_idx: state_step_count,
                        expr: scrut,
                        orig_depth: cur_depth,
                        in_state_lvl: cur_state_lvl,
                        out_state_lvl,
                        state_own: own1,
                        ret_shape,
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
            return Ok(None);
        }

        // Recursively optimize the tail expression first (with exact `lvl_owns` for `cur_depth`!).
        let saved_owns = lvl_owns.len();
        for item in &items {
            match item {
                ChainItem::PureLet { own, .. } => lvl_owns.push(*own),
                ChainItem::StateStep {
                    state_own,
                    side_ret,
                    ..
                } => {
                    lvl_owns.push(*state_own);
                    if let Some((_, sown)) = side_ret {
                        lvl_owns.push(*sown);
                    }
                }
            }
        }
        let tail_res = self.rewrite(cur, lvl_owns, rw_depth + 1);
        lvl_owns.truncate(saved_owns);
        let tail_ir = tail_res?;

        // `R1V-S2-14`: Precompute dependency/conflict DAG once and run Kahn topological wave
        // scheduling (`O(W^2)` build on bounded `W <= 128`, `O(W + E)` wave scheduling).
        let n = items.len();
        let mut producer: HashMap<u32, usize> = HashMap::with_capacity(n * 2);
        for (idx, item) in items.iter().enumerate() {
            match item {
                ChainItem::PureLet { out_lvl, .. } => {
                    producer.insert(*out_lvl, idx);
                }
                ChainItem::StateStep {
                    out_state_lvl,
                    side_ret,
                    ..
                } => {
                    producer.insert(*out_state_lvl, idx);
                    if let Some((sl, _)) = side_ret {
                        producer.insert(*sl, idx);
                    }
                }
            }
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree: Vec<usize> = vec![0; n];
        let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
        let mut add_edge = |u: usize, v: usize| {
            if u < v && edge_set.insert((u, v)) {
                adj[u].push(v);
                indegree[v] += 1;
            }
        };
        let mut last_barrier_idx: Option<usize> = None;
        for i in 0..n {
            let deps = match &items[i] {
                ChainItem::PureLet { dep_levels, .. } | ChainItem::StateStep { dep_levels, .. } => {
                    dep_levels
                }
            };
            for &lvl in deps {
                if let Some(&j) = producer.get(&lvl) {
                    add_edge(j, i);
                }
            }
            // `R2H-HB-05`: enforce barrier dominance for BOTH `PureLet` and `StateStep` items
            // so no `PureLet` after a barrier can ever be hoisted ahead of it!
            if let Some(b_idx) = last_barrier_idx {
                add_edge(b_idx, i);
            }
            if let ChainItem::StateStep {
                step_idx: si,
                trie: trie_i,
                has_barrier: bar_i,
                ..
            } = &items[i]
            {
                if *bar_i {
                    for (j, item_j) in items.iter().enumerate().take(i) {
                        if matches!(item_j, ChainItem::PureLet { .. }) {
                            add_edge(j, i);
                        }
                    }
                    last_barrier_idx = Some(i);
                }
                for (j, item_j) in items.iter().enumerate().take(i) {
                    let ChainItem::StateStep {
                        step_idx: sj,
                        trie: trie_j,
                        has_barrier: bar_j,
                        ..
                    } = item_j
                    else {
                        continue;
                    };
                    if *bar_j || *bar_i {
                        self.stats.serialized_conflicts.push(ConflictRecord {
                            step_a: *sj,
                            step_b: *si,
                            path: Vec::new(),
                            reason: "serialization barrier".into(),
                        });
                        add_edge(j, i);
                    } else if let Err((cpath, creason)) = trie_j.check_independent(trie_i) {
                        self.stats.serialized_conflicts.push(ConflictRecord {
                            step_a: *sj,
                            step_b: *si,
                            path: cpath,
                            reason: creason,
                        });
                        add_edge(j, i);
                    }
                }
            }
        }

        enum ScheduledWave {
            PureLet(usize),
            SeqStep(usize),
            ParWave(Vec<usize>),
        }
        let mut waves: Vec<ScheduledWave> = Vec::with_capacity(n);
        let mut emitted_par = false;
        let mut ready_pure: BTreeSet<usize> = BTreeSet::new();
        let mut ready_steps: BTreeSet<usize> = BTreeSet::new();
        for (i, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                match items[i] {
                    ChainItem::PureLet { .. } => {
                        ready_pure.insert(i);
                    }
                    ChainItem::StateStep { .. } => {
                        ready_steps.insert(i);
                    }
                }
            }
        }
        let release = |u: usize,
                       adj: &[Vec<usize>],
                       indegree: &mut [usize],
                       items: &[ChainItem],
                       ready_pure: &mut BTreeSet<usize>,
                       ready_steps: &mut BTreeSet<usize>| {
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    match items[v] {
                        ChainItem::PureLet { .. } => {
                            ready_pure.insert(v);
                        }
                        ChainItem::StateStep { .. } => {
                            ready_steps.insert(v);
                        }
                    }
                }
            }
        };

        while !ready_pure.is_empty() || !ready_steps.is_empty() {
            if let Some(p) = ready_pure.pop_first() {
                waves.push(ScheduledWave::PureLet(p));
                release(
                    p,
                    &adj,
                    &mut indegree,
                    &items,
                    &mut ready_pure,
                    &mut ready_steps,
                );
                continue;
            }
            // All items simultaneously in `ready_steps` have `indegree == 0`, so every pair
            // is already proven mutually independent by the precomputed conflict DAG!
            if ready_steps.len() >= 2 {
                let heavy_count = ready_steps
                    .iter()
                    .filter(|&&idx| match &items[idx] {
                        ChainItem::StateStep { cost, .. } => {
                            cost.meets_threshold(self.cfg.par_cost_threshold)
                        }
                        _ => false,
                    })
                    .count();
                if heavy_count >= 2 {
                    let batch: Vec<usize> = std::mem::take(&mut ready_steps).into_iter().collect();
                    emitted_par = true;
                    for &idx in &batch {
                        release(
                            idx,
                            &adj,
                            &mut indegree,
                            &items,
                            &mut ready_pure,
                            &mut ready_steps,
                        );
                    }
                    waves.push(ScheduledWave::ParWave(batch));
                    continue;
                } else {
                    self.stats.skipped_below_cost_threshold += 1;
                }
            }
            let first = ready_steps.pop_first().unwrap();
            waves.push(ScheduledWave::SeqStep(first));
            release(
                first,
                &adj,
                &mut indegree,
                &items,
                &mut ready_pure,
                &mut ready_steps,
            );
        }

        if !emitted_par {
            // Nothing parallelized: preserve exact original chain structure, with rewritten tail!
            return Ok(Some(self.rebuild_unchanged_chain(
                &items,
                tail_ir,
                start_depth,
            )?));
        }

        // Reconstruct IR bottom-up through `waves` using exact absolute-level remapping and
        // tracked per-level ownership (`R1V-S2-06`)!
        let mut level_map: HashMap<u32, u32> = (0..start_depth).map(|l| (l, l)).collect();
        let mut new_lvl_owns: Vec<IrOwn> = lvl_owns.clone();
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
                    new_lvl_owns.push(*own);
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
                        ret_shape,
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
                    new_lvl_owns.push(*state_own);
                    cur_new_state_lvl = new_depth;
                    new_depth += 1;
                    match *ret_shape {
                        StateRetShape::Direct => {
                            built.push(BuiltWave::SeqLet {
                                own: *state_own,
                                val: remapped,
                            });
                        }
                        StateRetShape::PairFst => {
                            let (side_lvl, side_own) = side_ret.expect("PairFst has side_ret");
                            level_map.insert(side_lvl, new_depth);
                            new_lvl_owns.push(side_own);
                            new_depth += 1;
                            built.push(BuiltWave::SeqLetPair {
                                own1: *state_own,
                                own2: side_own,
                                scrut: remapped,
                            });
                        }
                        StateRetShape::PairFstErased => {
                            built.push(BuiltWave::SeqLetPair {
                                own1: *state_own,
                                own2: IrOwn::Erased,
                                scrut: remapped,
                            });
                        }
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
                    // `R1V-S2-06`: derive `state_in_linear` strictly from the incoming state slot's
                    // declared `IrOwn`, `wave_state_own` from all wave outputs being `Move`, and
                    // `branch_state_own` from `in_own == Move && single-use Var(0)`!
                    let in_own = new_lvl_owns
                        .get(cur_new_state_lvl as usize)
                        .copied()
                        .unwrap_or(IrOwn::Copy);
                    let state_in_linear = in_own == IrOwn::Move;
                    let wave_state_own = if indices.iter().all(|&idx| {
                        matches!(
                            items[idx],
                            ChainItem::StateStep {
                                state_own: IrOwn::Move,
                                ..
                            }
                        )
                    }) {
                        IrOwn::Move
                    } else {
                        IrOwn::Copy
                    };

                    let mut branches = Vec::with_capacity(indices.len());
                    let mut side_owns = Vec::new();
                    let mut new_side_bindings: Vec<(u32, IrOwn)> = Vec::new();
                    let mut wave_out_state_lvls: Vec<u32> = Vec::new();

                    for (&idx, proj) in indices.iter().zip(proj_plans) {
                        let ChainItem::StateStep {
                            expr,
                            orig_depth,
                            in_state_lvl,
                            out_state_lvl,
                            ret_shape: step_ret_shape,
                            side_ret,
                            ..
                        } = &items[idx]
                        else {
                            unreachable!()
                        };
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
                        let branch_state_own =
                            if in_own == IrOwn::Move && count_var0_uses(self.arena, br_expr) <= 1 {
                                IrOwn::Move
                            } else {
                                IrOwn::Copy
                            };
                        let mut free_outer: Vec<u32> = collect_free_vars(self.arena, br_expr)
                            .into_iter()
                            .filter_map(|v| v.checked_sub(1))
                            .collect();
                        free_outer.sort_unstable();
                        free_outer.dedup();

                        if let Some((slvl, sown)) = *side_ret {
                            side_owns.push(sown);
                            new_side_bindings.push((slvl, sown));
                        }
                        let ret_shape = *step_ret_shape;
                        wave_out_state_lvls.push(*out_state_lvl);

                        branches.push(IrParBranch {
                            expr: br_expr,
                            input_proj: proj,
                            ret_shape,
                            branch_state_own,
                            free_outer_vars: free_outer,
                        });
                    }

                    // Bind `merged_state` at `new_depth`, followed by each side return!
                    let merged_lvl = new_depth;
                    for old_st in wave_out_state_lvls {
                        level_map.insert(old_st, merged_lvl);
                    }
                    cur_new_state_lvl = merged_lvl;
                    new_lvl_owns.push(wave_state_own);
                    new_depth += 1;
                    for (old_side, sown) in new_side_bindings {
                        level_map.insert(old_side, new_depth);
                        new_lvl_owns.push(sown);
                        new_depth += 1;
                    }

                    built.push(BuiltWave::ParState {
                        state_in,
                        state_in_linear,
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
        Ok(Some(acc_ir))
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
                    ret_shape: StateRetShape::Direct,
                    ..
                } => self.arena.push_node(IrNode::Let {
                    own: *state_own,
                    val: *expr,
                    body: acc,
                })?,
                ChainItem::StateStep {
                    expr,
                    state_own,
                    ret_shape: StateRetShape::PairFst,
                    side_ret: Some((_, own2)),
                    ..
                } => self.arena.push_node(IrNode::LetPair {
                    own1: *state_own,
                    own2: *own2,
                    scrut: *expr,
                    body: acc,
                })?,
                ChainItem::StateStep {
                    expr,
                    state_own,
                    ret_shape: StateRetShape::PairFstErased | StateRetShape::PairFst,
                    ..
                } => self.arena.push_node(IrNode::LetPair {
                    own1: *state_own,
                    own2: IrOwn::Erased,
                    scrut: *expr,
                    body: acc,
                })?,
            };
        }
        Ok(acc)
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
        free_vars_cache: HashMap::new(),
        free_vars_cache_elems: 0,
        free_vars_budget_hit: false,
        abs_env_buf: Vec::new(),
        unknown_env_buf: Vec::new(),
    };

    let mut slot_roots = HashMap::new();
    let mut layer_roots = HashMap::new();
    for (sp, layers) in slot_layers {
        let sym = sp.env_symbol();
        for (li, &orig_root) in layers.iter().enumerate() {
            if orig_root == IrId::ERASED {
                continue;
            }
            let mut lvl_owns = Vec::new();
            let rw = rewriter.rewrite(orig_root, &mut lvl_owns, 0)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CheckCache, SpecNode, SpecStore, builtin_runtime_env, check_object, parse_tx_sexpr,
    };

    #[test]
    fn audit_r1v_3_autopar_index_bounds_confluent_axioms_and_deep_let_scaling() {
        // 1. R1V-S1-05 / R1V-S2-07: signed Range vs Stride disjointness
        let neg_pos = IndexAccess::Range {
            lo: SymBound::Const(-5),
            hi: SymBound::Const(10),
        };
        let even = IndexAccess::Stride { stride: 2, rem: 0 };
        assert!(
            !neg_pos.is_disjoint(&even),
            "R1V-S1-05: [-5, 10) contains 0,2,4,6,8 and MUST NOT be disjoint from evens!"
        );
        let all_neg = IndexAccess::Range {
            lo: SymBound::Const(-5),
            hi: SymBound::Const(0),
        };
        assert!(
            all_neg.is_disjoint(&even),
            "[-5, 0) has no non-negative indices so it IS disjoint from evens"
        );
        let singleton_odd = IndexAccess::Range {
            lo: SymBound::Const(3),
            hi: SymBound::Const(4),
        };
        assert!(singleton_odd.is_disjoint(&even));
        let singleton_even = IndexAccess::Range {
            lo: SymBound::Const(4),
            hi: SymBound::Const(5),
        };
        assert!(!singleton_even.is_disjoint(&even));

        // 2. R1V-S2-09: ConfluentAccum whose law_comm depends on an `:abstract` axiom MUST be rejected!
        {
            let src = r#"(:tx
              (:abstract fake_comm_ax :
                (:pi ((~a : :U64) (~b : :U64))
                  (:Eq :U64 (:u64.sub.wrap ~a ~b) (:u64.sub.wrap ~b ~a))))
              (:abstract fake_assoc_ax :
                (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:Eq :U64 (:u64.sub.wrap (:u64.sub.wrap ~a ~b) ~c)
                            (:u64.sub.wrap ~a (:u64.sub.wrap ~b ~c)))))
              (:abstract fake_idl_ax :
                (:pi ((~a : :U64)) (:Eq :U64 (:u64.sub.wrap 0 ~a) ~a)))
              (:abstract fake_idr_ax :
                (:pi ((~a : :U64)) (:Eq :U64 (:u64.sub.wrap ~a 0) ~a)))
              (:introduce sub_empty : :U64 = 0)
              (:introduce sub_merge : (:-> ($ :U64) ($ :U64) :U64) =
                (:lam (($x : :U64) ($y : :U64)) (:u64.sub.wrap $x $y)))
              (:extend FakeSubC
                (:introduce Carrier : (:Type 0) = :U64)
                (:introduce empty : :U64 = ^sub_empty)
                (:introduce merge : (:-> ($ :U64) ($ :U64) :U64) = ^sub_merge)
                (:introduce law_id_left : (:pi ((~a : :U64)) (:Eq :U64 (merge empty ~a) ~a)) =
                  (:lam ((~a : :U64))
                    (:let (~u1 : :U64) ((:unfold merge) (:unfold empty) ~a)
                      (:let (~u2 : :U64) ((:unfold ^sub_merge) (:unfold ^sub_empty) ~a)
                        (^fake_idl_ax ~a)))))
                (:introduce law_id_right : (:pi ((~a : :U64)) (:Eq :U64 (merge ~a empty) ~a)) =
                  (:lam ((~a : :U64))
                    (:let (~u1 : :U64) ((:unfold merge) ~a (:unfold empty))
                      (:let (~u2 : :U64) ((:unfold ^sub_merge) ~a (:unfold ^sub_empty))
                        (^fake_idr_ax ~a)))))
                (:introduce law_assoc :
                  (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                    (:Eq :U64 (merge (merge ~a ~b) ~c) (merge ~a (merge ~b ~c)))) =
                  (:lam ((~a : :U64) (~b : :U64) (~c : :U64))
                    (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                      (:let (~u2 : :U64) ((:unfold ^sub_merge) ~a ~b)
                        (^fake_assoc_ax ~a ~b ~c)))))
                (:introduce law_comm :
                  (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (merge ~a ~b) (merge ~b ~a))) =
                  (:lam ((~a : :U64) (~b : :U64))
                    (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                      (:let (~u2 : :U64) ((:unfold ^sub_merge) ~a ~b)
                        (^fake_comm_ax ~a ~b)))))))"#;
            let doc = parse_tx_sexpr(src).expect("parse fake confluent");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let env = builtin_runtime_env();
            let rep = check_object(&mut store, &mut CheckCache::new(), &env, h)
                .expect("object checks with abstract axioms");
            let ops = extract_confluent_ops(&rep.resolved);
            assert!(
                ops.is_empty(),
                "R1V-S2-09: ConfluentAccum depending on :abstract axiom MUST be rejected, got {ops:?}"
            );
        }

        // 3. R1V-S2-14: 2,000-deep non-state `IrNode::Let` chain MUST rewrite in O(1) Rust stack
        //    and O(N) time without stack overflow!
        {
            let mut arena = IrArena::new();
            let one = arena.push_node(IrNode::Int(IntKind::U64, 1)).unwrap();
            let mut cur = arena.push_node(IrNode::Var(0)).unwrap();
            for _ in 0..2_000 {
                let v0 = arena.push_node(IrNode::Var(0)).unwrap();
                let args = arena.push_ids(&[v0, one]).unwrap();
                let val = arena
                    .push_node(IrNode::Prim {
                        op: PrimOp::IntAddWrap(IntKind::U64),
                        args,
                    })
                    .unwrap();
                cur = arena
                    .push_node(IrNode::Let {
                        own: IrOwn::Copy,
                        val,
                        body: cur,
                    })
                    .unwrap();
            }
            let params = arena.push_owns(&[IrOwn::Copy]).unwrap();
            let root = arena.push_node(IrNode::Lam { params, body: cur }).unwrap();
            let mut slot_layers = BTreeMap::new();
            slot_layers.insert(SlotPath::single("deep2k"), vec![root]);
            let t0 = std::time::Instant::now();
            let (rw_root, _, _, _, _) = autopar_ir_program(
                &mut arena,
                &slot_layers,
                &[],
                &SlotPath::single("deep2k"),
                AutoParConfig::default(),
            )
            .expect("R1V-S2-14: 2000-deep Let chain must succeed without stack overflow");
            assert!(matches!(arena.node(rw_root), IrNode::Lam { .. }));
            assert!(
                t0.elapsed().as_secs_f64() < 5.0,
                "R1V-S2-14: 2000-deep Let chain took {:.2}s (must be < 5s even under parallel load)",
                t0.elapsed().as_secs_f64()
            );
        }
    }

    #[test]
    fn audit_r1h_2_autopar_array_reads_overlap_parstate_cutoff_and_confluent_cone() {
        // 1. R1H-HB-01: Overlapping `array_reads` at descendant `[0, 0]` MUST prevent `Origin([0])`
        //    from collapsing to `Untouched`, and MUST widen `Confluent([0])` to `ExclusiveWrite`!
        {
            let mut acc = EffectAcc::new();
            acc.array_reads.insert(
                vec![0, 0],
                IndexSet::singleton(IndexAccess::Range {
                    lo: SymBound::Const(0),
                    hi: SymBound::Const(1),
                }),
            );
            let mut path = vec![0];
            let t_origin =
                extract_trie_from_state_out(&AbsVal::Origin(vec![0]), &acc, &mut path, 4);
            assert_eq!(
                t_origin,
                FieldTrie::Leaf(FieldAccess::ReadOnly),
                "R1H-HB-01: Origin([0]) with descendant array_reads[[0,0]] must be ReadOnly, NOT Untouched"
            );
            let t_conf = extract_trie_from_state_out(
                &AbsVal::Confluent {
                    path: vec![0],
                    op_id: 0,
                },
                &acc,
                &mut path,
                4,
            );
            assert_eq!(
                t_conf,
                FieldTrie::Leaf(FieldAccess::ExclusiveWrite),
                "R1H-HB-01: Confluent([0]) with overlapping array_reads must widen to ExclusiveWrite"
            );
            let t_amod = extract_trie_from_state_out(
                &AbsVal::ArrayMod {
                    path: vec![0],
                    reads: IndexSet::Empty,
                    writes: IndexSet::singleton(IndexAccess::Range {
                        lo: SymBound::Const(1),
                        hi: SymBound::Const(2),
                    }),
                },
                &acc,
                &mut path,
                4,
            );
            assert_eq!(
                t_amod,
                FieldTrie::Leaf(FieldAccess::ExclusiveWrite),
                "R1H-HB-01: ArrayMod([0]) with overlapping descendant array_reads must widen to ExclusiveWrite"
            );
        }

        // 2. R1H-HA-02 / R1H-HB-02: `remap_ir_levels` on nested `ParState` MUST respect `cutoff`
        //    for BOTH local (`v < cutoff`) AND outer (`v >= cutoff`) `SymBound`s and fail on missing!
        {
            let mut arena = IrArena::new();
            let v_state = arena.push_node(IrNode::Var(0)).unwrap();
            let br_expr = arena.push_node(IrNode::Var(0)).unwrap();
            let cont_expr = arena.push_node(IrNode::Var(0)).unwrap();
            // Outer env `old_depth = 5` ([a=0, n=1, s0=2, s1=3, s2=4]) -> `new_depth = 4` ([a=0, n=1, s0=2, s2=3]).
            // Inside `tail_ir` with `cutoff = 2` (2 local binders `k1` at db=1, `k2` at db=0):
            //   - `lo` references local `k1` (`v = 1 < cutoff = 2`) -> MUST STAY `1`!
            //   - `hi` references outer `n` (`v = cutoff + (5 - 1 - 1) = 5`) -> MUST BECOME `2 + (4 - 1 - 1) = 4`!
            let pid = arena
                .push_par_plan(IrParPlan {
                    state_in: v_state,
                    state_in_linear: false,
                    empty_slots: vec![],
                    branches: vec![IrParBranch {
                        expr: br_expr,
                        input_proj: ProjPlan::MoveOrClone,
                        ret_shape: StateRetShape::Direct,
                        branch_state_own: IrOwn::Copy,
                        free_outer_vars: vec![],
                    }],
                    join: JoinPlan::ArrayDisjointMerge {
                        base_branch: 0,
                        patches: vec![(
                            0,
                            ArrayPatchSpec::Range {
                                lo: SymBound::VarPlus {
                                    outer_db: 1,
                                    off: 0,
                                },
                                hi: SymBound::HalfVar { outer_db: 5 },
                            },
                        )],
                    },
                    cont: cont_expr,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let par_node = arena.push_node(IrNode::ParState { plan: pid }).unwrap();
            let mut lmap = HashMap::new();
            lmap.insert(0, 0);
            lmap.insert(1, 1);
            lmap.insert(2, 2);
            lmap.insert(4, 3);
            let remapped = remap_ir_levels(&mut arena, par_node, 5, 4, &lmap, 2)
                .expect("R1H-HA-02: nested ParState remap with cutoff=2 must succeed");
            let IrNode::ParState { plan: rpid } = arena.node(remapped) else {
                panic!("expected ParState");
            };
            let JoinPlan::ArrayDisjointMerge { patches, .. } = &arena.par_plan(rpid).join else {
                panic!("expected ArrayDisjointMerge");
            };
            assert_eq!(
                patches[0].1,
                ArrayPatchSpec::Range {
                    lo: SymBound::VarPlus {
                        outer_db: 1,
                        off: 0
                    },
                    hi: SymBound::HalfVar { outer_db: 4 },
                },
                "R1H-HA-02: local bound (v=1 < cutoff=2) stays 1 and outer bound (n: 5 -> 4) remaps with cutoff!"
            );

            // Missing level in `level_map` (level 3 was dropped!) MUST return Err, NOT silently keep stale bound!
            let pid_bad = arena
                .push_par_plan(IrParPlan {
                    state_in: v_state,
                    state_in_linear: false,
                    empty_slots: vec![],
                    branches: vec![],
                    join: JoinPlan::ArrayDisjointMerge {
                        base_branch: 0,
                        patches: vec![(
                            0,
                            ArrayPatchSpec::Range {
                                lo: SymBound::Const(0),
                                hi: SymBound::VarPlus {
                                    outer_db: 3,
                                    off: 0,
                                }, // rel=1 -> old_lvl=3 (dropped!)
                            },
                        )],
                    },
                    cont: cont_expr,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let par_bad = arena.push_node(IrNode::ParState { plan: pid_bad }).unwrap();
            assert!(
                remap_ir_levels(&mut arena, par_bad, 5, 4, &lmap, 2).is_err(),
                "R1H-HA-02: dropped SymBound level must fail closed instead of leaving stale index"
            );
        }

        // 3. R1H-HC-08: `verify_confluent_op_laws` MUST reject forged `ConfluentAccum` proofs
        //    hidden behind a lower `prior` layer OR an opaque helper lemma on an unchecked object!
        {
            let src_prior = r#"(:tx
              (:introduce fake_comm : (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (:u64.sub.wrap ~a ~b) (:u64.sub.wrap ~b ~a))) = 42)
              (:extend BadSub
                (:introduce op : (:-> ($ :U64) ($ :U64) :U64) = (:lam (($a : :U64) ($b : :U64)) (:u64.sub.wrap $a $b)))
                (:introduce empty : :U64 = 0)
                (:introduce law_id_left : (:pi ((~x : :U64)) (:Eq :U64 (op empty ~x) ~x)) = (:lam ((~x : :U64)) (:refl :U64 ~x)))
                (:introduce law_id_right : (:pi ((~x : :U64)) (:Eq :U64 (op ~x empty) ~x)) = (:lam ((~x : :U64)) (:refl :U64 ~x)))
                (:introduce law_assoc : (:pi ((~a : :U64) (~b : :U64) (~c : :U64)) (:Eq :U64 (op (op ~a ~b) ~c) (op ~a (op ~b ~c)))) = (:lam ((~a : :U64) (~b : :U64) (~c : :U64)) (:refl :U64 ~a)))
                (:introduce law_comm : (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (op ~a ~b) (op ~b ~a))) = ^fake_comm)))"#;
            let doc = crate::parse_tx_sexpr(src_prior).expect("parse forged confluent helper");
            let mut store = crate::SpecStore::new();
            let sh = store.insert(crate::SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let obj = crate::resolve_object(&mut store, sh).expect("resolve unchecked object");
            let cops: Vec<_> = extract_confluent_ops(&obj)
                .into_iter()
                .filter(|cop| verify_confluent_op_laws(&obj, &Env::new(), cop))
                .collect();
            assert!(
                cops.is_empty(),
                "R1H-HC-08: forged law_comm delegating to ill-typed helper slot MUST NOT pass verify_confluent_op_laws: {cops:?}"
            );
        }
    }

    #[test]
    fn audit_r2v_2_autopar_join_forrange_arraymod_and_budget_failclosed() {
        // 1. `R2V-S2-01`: `AbsVal::join` MUST preserve state provenance when branches disagree!
        {
            let mut acc = EffectAcc::new();
            let j = AbsVal::Origin(vec![0]).join(&AbsVal::Idx(AbsIdx::Const(0)), &mut acc);
            assert_eq!(j, AbsVal::Unknown);
            assert!(
                acc.reads.contains(&vec![0]),
                "R2V-S2-01: joining Origin([0]) with Idx(0) must record read on [0]!"
            );

            // End-to-end AutoPar check: Step 0 writes `a`, Step 1 does `if flag then s1.a else 0` -> MUST NOT parallelize!
            let src = r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce run : (:-> (! S) ($ :Bool) S) =
                (:lam ((!s0 : S) ($flag : :Bool))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (heavy $a))
                    (:let (!s2 : S)
                      (:match !s1 S S
                        (:arm Mk ($a $b)
                          (:let ($v : :U64) (:if $flag $a 0)
                            (:ctor S.Mk $a $v))))
                      !s2)))))"#;
            let tx = crate::parse_tx_sexpr(src).expect("parse S2-01");
            let mut store = crate::SpecStore::new();
            let sh = store.insert(crate::SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = crate::CheckCache::new();
            let env = builtin_runtime_env();
            let rep = crate::check_object(&mut store, &mut cache, &env, sh).expect("check S2-01");
            let prog = compile_and_autopar_slot(
                &rep.resolved,
                &env,
                &SlotPath::single("run"),
                AutoParConfig {
                    par_cost_threshold: 1,
                    ..AutoParConfig::default()
                },
            )
            .expect("autopar S2-01");
            assert_eq!(
                prog.stats.inferred_forks, 0,
                "R2V-S2-01: Step 1 reading s1.a inside an `if` branch MUST NOT parallelize with Step 0 writing a!"
            );
        }

        // 2. `R2V-S2-02`: `ForRange` with non-inline step closure MUST analyze `arg_ids[3]`!
        {
            let src = r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce make_step : (:-> ($ :U64) (:-> ($ :U64) ($ :U64) :U64)) =
                (:lam (($x : :U64) ($i : :U64) ($acc : :U64)) (:u64.add.wrap $x $acc)))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (heavy $a))
                    (:let (!s2 : S)
                      (:match !s1 S S
                        (:arm Mk ($a $b)
                          (:let ($nb : :U64) (:for-range :U64 20 $b (make_step $a))
                            (:ctor S.Mk $a $nb))))
                      !s2)))))"#;
            let tx = crate::parse_tx_sexpr(src).expect("parse S2-02");
            let mut store = crate::SpecStore::new();
            let sh = store.insert(crate::SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = crate::CheckCache::new();
            let env = builtin_runtime_env();
            let rep = crate::check_object(&mut store, &mut cache, &env, sh).expect("check S2-02");
            let prog = compile_and_autopar_slot(
                &rep.resolved,
                &env,
                &SlotPath::single("run"),
                AutoParConfig {
                    par_cost_threshold: 1,
                    ..AutoParConfig::default()
                },
            )
            .expect("autopar S2-02");
            assert_eq!(
                prog.stats.inferred_forks, 0,
                "R2V-S2-02: non-inline ForRange step closure capturing s1.a MUST NOT parallelize with Step 0 writing a!"
            );
        }

        // 3. `R2V-S2-03`: `apply_trie_to_absval` on `ArrayMod` MUST flush callee `reads` into `acc.array_reads`!
        {
            let pt = |k: i128| IndexAccess::Range {
                lo: SymBound::Const(k),
                hi: SymBound::Const(k + 1),
            };
            let mut acc = EffectAcc::new();
            let arr_mod = AbsVal::ArrayMod {
                path: vec![0],
                reads: IndexSet::Empty,
                writes: IndexSet::singleton(pt(1)),
            };
            let callee_trie = FieldTrie::Leaf(FieldAccess::ArrayIndexed {
                reads: IndexSet::singleton(pt(0)),
                writes: IndexSet::singleton(pt(2)),
            });
            let _ = apply_trie_to_absval(&callee_trie, &arr_mod, &mut acc);
            assert!(
                acc.array_reads
                    .get(&vec![0])
                    .is_some_and(|s| !s.is_disjoint(&IndexSet::singleton(pt(0)))),
                "R2V-S2-03: apply_trie_to_absval on ArrayMod must immediately record callee reads {{0}} in acc.array_reads!"
            );
        }

        // 4. `R2V-S2-04`: `free_vars_cached` MUST fail CLOSED (`None` / `contains_free_lvl == true`) on budget hit!
        {
            let mut arena = IrArena::new();
            let v0 = arena.push_node(IrNode::Var(0)).unwrap();
            let top = HashMap::new();
            let sums = HashMap::new();
            let conf = HashMap::new();
            let mut rw = Rewriter {
                arena: &mut arena,
                top_layer_of_slot: &top,
                summaries: &sums,
                confluent_by_slot: &conf,
                confluent_op_strs: Vec::new(),
                cfg: AutoParConfig::default(),
                stats: AutoParStats::default(),
                free_vars_cache: HashMap::new(),
                free_vars_cache_elems: MAX_FREE_VARS_CACHE_ELEMS + 1,
                free_vars_budget_hit: true,
                abs_env_buf: Vec::new(),
                unknown_env_buf: Vec::new(),
            };
            assert!(rw.free_vars_cached(v0).is_none());
            assert!(
                rw.contains_free_lvl(v0, 2, 0),
                "R2V-S2-04: contains_free_lvl must fail CLOSED (true) when free_vars_budget_hit is set"
            );
            assert!(rw.free_lvls_set(v0, 2).is_none());
        }
    }

    #[test]
    fn audit_r2h_1_autopar_cluster_soundness_barriers_and_dag_budget() {
        let env = builtin_runtime_env();
        let compile = |src: &str, slot: &str| {
            let tx = crate::parse_tx_sexpr(src).expect("parse R2H-1");
            let mut store = crate::SpecStore::new();
            let sh = store.insert(crate::SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = crate::CheckCache::new();
            let rep = crate::check_object(&mut store, &mut cache, &env, sh).expect("check R2H-1");
            compile_and_autopar_slot(
                &rep.resolved,
                &env,
                &SlotPath::single(slot),
                AutoParConfig {
                    par_cost_threshold: 1,
                    ..AutoParConfig::default()
                },
            )
            .expect("autopar R2H-1")
        };

        // 1. `R2H-HB-01`: Empty `FieldTrie::Node` must NEVER collapse to `Untouched`, and a
        //    0-field substructural `:affine Flag` write must NEVER be dropped or parallelized with a reader!
        assert_eq!(
            FieldTrie::Node {
                data: 0,
                ctor_idx: 1,
                fields: vec![],
            }
            .normalize(),
            FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
        );
        assert!(
            !FieldTrie::Node {
                data: 0,
                ctor_idx: 1,
                fields: vec![],
            }
            .is_all_untouched()
        );
        let prog_flag = compile(
            r#"(:tx
              (:data :linear Flag () (Off) (On))
              (:struct :linear S (a : :U64) (b : :U64) (flag : ^Flag))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S)
                    (:match !s0 S S
                      (:arm Mk ($a $b !f)
                        (:let ($old : :U64)
                          (:match !f Flag :U64 (:arm Off () 0) (:arm On () 1))
                          (:ctor S.Mk (:u64.add.wrap (heavy $a) $old) $b (:ctor Flag.On)))))
                    (:let (!s2 : S)
                      (:match !s1 S S
                        (:arm Mk ($a $b !f)
                          (:let ($add : :U64)
                            (:match !f Flag :U64
                              (:arm Off () 1)
                              (:arm On () 100))
                            (:ctor S.Mk $a (:u64.add.wrap (heavy $b) $add) (:ctor Flag.Off)))))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_flag.stats.inferred_forks, 0,
            "R2H-HB-01: 0-field affine Flag write-then-read must NEVER parallelize!"
        );

        // 2. `R2H-HB-02`: Non-`Usage::Zero` `Prop` parameter lowered to `IrId::ERASED` at callsite
        //    must NEVER misalign subsequent arguments in `eval_abs_app`!
        let prog_prop_arg = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce read_a :
                (:pi (($p : (:Eq :U64 0 0)) ($a : :U64)) (:-> ($ :U64) :U64)) =
                (:lam (($p : (:Eq :U64 0 0)) ($a : :U64))
                  (:let ($tmp : :U64) 1
                    (:lam (($k : :U64)) (:u64.add.wrap $a $k)))))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (heavy $a))
                    (:let (!s2 : S)
                      (:match !s1 S S
                        (:arm Mk ($a $b)
                          (:let ($v : :U64) (read_a (:refl :U64 0) $a (heavy $b))
                            (:ctor S.Mk $a $v))))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_prop_arg.stats.inferred_forks, 0,
            "R2H-HB-02: over-applied non-Zero Prop param call reading s.a must NEVER parallelize!"
        );

        // 3. `R2H-HB-04`: 0-arity barrier slot, dynamic closure param, and ArrayMap barrier callback
        //    must ALL propagate `has_barrier` and serialize!
        let prog_bar_slot = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce bar0 : :U64 =
                (:let-pair ($ok $v)
                  (:try-alt
                    (:pair :true 1 : (:sigma ($b : :Bool) :U64))
                    (:pair :true 2 : (:sigma ($b : :Bool) :U64)))
                  $v))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (:u64.add.wrap (heavy $a) bar0))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_bar_slot.stats.inferred_forks, 0,
            "R2H-HB-04a: 0-arity TryAlt slot must propagate barrier!"
        );

        let prog_dyn_cb = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce run : (:-> (! S) ($ (:-> ($ :U64) :U64)) S) =
                (:lam ((!s0 : S) ($cb : (:-> ($ :U64) :U64)))
                  (:let (!s1 : S) (:focus S !s0 a ($a) ($cb (heavy $a)))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_dyn_cb.stats.inferred_forks, 0,
            "R2H-HB-04b: dynamic closure callback must propagate barrier!"
        );

        let prog_arr_cb = compile(
            r#"(:tx
              (:struct :linear S (a : (:Array 4 :U64)) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce bar_fn : (:-> ($ :U64) :U64) =
                (:lam (($x : :U64)) (:force (:lazy $x))))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (:array-map :U64 :U64 4 bar_fn $a))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_arr_cb.stats.inferred_forks, 0,
            "R2H-HB-04c: ArrayMap with barrier-bearing named slot must propagate barrier!"
        );

        // 4. `R2H-HB-05`: `PureLet` appearing syntactically AFTER a barrier `StateStep` must NEVER
        //    be hoisted ahead of the barrier step!
        let prog_hoist = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S) (:focus S !s0 a ($a) (:force (:lazy $a)))
                    (:let ($pure_after : :U64) 777
                      (:let (!s2 : S) (:focus S !s1 a ($a) (:u64.add.wrap (heavy $a) $pure_after))
                        (:let (!s3 : S) (:focus S !s2 b ($b) (heavy $b))
                          !s3)))))))"#,
            "run",
        );
        // The outermost `Lam`'s body MUST begin with Step 0 (the `TryAlt` barrier), NOT `Let(777)`!
        let body_root = match prog_hoist.arena.node(prog_hoist.entry_root) {
            IrNode::Lam { body, .. } => body,
            other => panic!("expected Lam root, got {other:?}"),
        };
        match prog_hoist.arena.node(body_root) {
            IrNode::Let { val, .. } => {
                assert!(
                    !matches!(prog_hoist.arena.node(val), IrNode::Int(_, 777)),
                    "R2H-HB-05: PureLet(777) after a TryAlt barrier step MUST NOT be hoisted ahead of it!"
                );
            }
            other => panic!("expected Let root, got {other:?}"),
        }

        // 5. `R2H-HC-01`: 24-deep 4-way `Ctor` DAG (`4^24` logical nodes) MUST finish in << 1s!
        let mut dag = String::from(
            "(:tx\n  (:data Tree () (Leaf) (Node ($a : .) ($b : .) ($c : .) ($d : .)))\n  (:struct :linear S (a : :U64) (b : :U64))\n  (:introduce bomb : (:-> (! S) S) =\n    (:lam ((!s : S))\n      (:let* ((($t0 : Tree) (:ctor Tree.Leaf))\n",
        );
        for i in 1..=24 {
            dag.push_str(&format!(
                "              (($t{i} : Tree) (:ctor Tree.Node $t{} $t{} $t{} $t{}))\n",
                i - 1,
                i - 1,
                i - 1,
                i - 1
            ));
        }
        dag.push_str("              (($u : :U64) 0))\n        !s))))\n");
        let t0 = std::time::Instant::now();
        let _ = compile(&dag, "bomb");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R2H-HC-01: 4^24 Ctor DAG bomb must stay bounded, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn audit_r3v_s2_autopar_barrier_match_clone_and_empty_trie() {
        let env = builtin_runtime_env();
        let compile = |src: &str, slot: &str| {
            let tx = crate::parse_tx_sexpr(src).expect("parse");
            let mut store = crate::SpecStore::new();
            let sh = store.insert(crate::SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = crate::CheckCache::new();
            let rep = crate::check_object(&mut store, &mut cache, &env, sh).expect("check");
            compile_and_autopar_slot(
                &rep.resolved,
                &env,
                &SlotPath::single(slot),
                AutoParConfig {
                    par_cost_threshold: 1,
                    ..AutoParConfig::default()
                },
            )
            .expect("compile")
        };

        // 1a. `R3V-S2-01` vector 1: 1-hop slot alias forwarding a barrier callback MUST keep
        //     `has_barrier = true` and refuse to parallelize into `ParState`!
        let prog_alias = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce barrier_cb : (:-> ($ :U64) :U64) =
                (:lam (($i : :U64)) (:force (:lazy $i))))
              (:introduce alias_cb : (:-> ($ :U64) :U64) = barrier_cb)
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S)
                    (:focus S !s0 a ($a)
                      (:let ($arr : (:Array 4 :U64)) (:array-tabulate :U64 4 alias_cb)
                        (:u64.add.wrap (heavy $a) (:array-get :U64 4 $arr 0))))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_alias.stats.inferred_forks, 0,
            "R3V-S2-01a: 1-hop alias of a barrier callback MUST NOT parallelize: {:?}",
            prog_alias.stats
        );

        // 1b. `R3V-S2-01` vector 2: curried 1-arg `Lam` returning a dynamic `$dyn_cb` passed to
        //     2-arg `:for-range` MUST fail closed (`has_barrier = true`, 0 forks)!
        let prog_curried = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce run : (:-> ($ (:-> ($ :U64) :U64)) (! S) S) =
                (:lam (($dyn_cb : (:-> ($ :U64) :U64)) (!s0 : S))
                  (:let (!s1 : S)
                    (:focus S !s0 a ($a)
                      (:for-range :U64 4 (heavy $a) (:lam (($i : :U64)) $dyn_cb)))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_curried.stats.inferred_forks, 0,
            "R3V-S2-01b: curried Lam returning dynamic callback MUST NOT parallelize: {:?}",
            prog_curried.stats
        );

        // 1c. `R3V-S2-01` vector 3: `:dir-tabulate-lazy` with a barrier callback MUST fail closed!
        let prog_dir = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce dir_barrier_cb : (:-> ($ :U64) (:prod :Str (:Lazy :Bytes))) =
                (:lam (($i : :U64))
                  (:let ($u : :U64) (:force (:lazy $i))
                    (:pair ($ "k") (:lazy #x"00") : (:prod :Str (:Lazy :Bytes))))))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S)
                    (:focus S !s0 a ($a)
                      (:let ($d : :Dir) (:dir-tabulate-lazy 4 dir_barrier_cb)
                        (heavy $a)))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert_eq!(
            prog_dir.stats.inferred_forks, 0,
            "R3V-S2-01c: :dir-tabulate-lazy with barrier callback MUST NOT parallelize: {:?}",
            prog_dir.stats
        );

        // 1d. Negative control: exact-arity barrier-free `pure_cb` in `:array-tabulate` MUST still parallelize!
        let prog_pure = compile(
            r#"(:tx
              (:struct :linear S (a : :U64) (b : :U64))
              (:introduce heavy : (:-> ($ :U64) :U64) =
                (:lam (($n : :U64))
                  (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
              (:introduce pure_cb : (:-> ($ :U64) :U64) =
                (:lam (($i : :U64)) (:u64.add.wrap $i 1)))
              (:introduce run : (:-> (! S) S) =
                (:lam ((!s0 : S))
                  (:let (!s1 : S)
                    (:focus S !s0 a ($a)
                      (:let ($arr : (:Array 4 :U64)) (:array-tabulate :U64 4 pure_cb)
                        (:u64.add.wrap (heavy $a) (:array-get :U64 4 $arr 0))))
                    (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                      !s2)))))"#,
            "run",
        );
        assert!(
            prog_pure.stats.inferred_forks >= 1,
            "R3V-S2-01 negative control: exact-arity pure callback MUST still parallelize: {:?}",
            prog_pure.stats
        );

        // 2. `R3V-S2-03`: many struct field reads followed by a 100-arm `Match` MUST stay fast
        //    (no `O(M * |acc|)` `EffectAcc::clone()` amplification)!
        let mut src_match = String::from("(:tx\n  (:data BigEnum ()");
        for i in 0..100 {
            src_match.push_str(&format!(" (E{i})"));
        }
        src_match.push_str(")\n  (:struct :linear BigS");
        for i in 0..32 {
            src_match.push_str(&format!(" (f{i} : :U64)"));
        }
        src_match.push_str(
            ")\n  (:introduce run : (:-> ($ BigEnum) (! BigS) BigS) =\n    (:lam (($e : BigEnum) (!s0 : BigS))\n      (:match !s0 BigS BigS\n        (:arm Mk (",
        );
        for i in 0..32 {
            src_match.push_str(&format!("$x{i} "));
        }
        src_match.push_str(")\n          (:let ($sum : :U64) ");
        for i in 0..31 {
            src_match.push_str(&format!("(:u64.add.wrap $x{i} "));
        }
        src_match.push_str("$x31");
        for _ in 0..31 {
            src_match.push(')');
        }
        src_match.push_str("\n            (:let ($m : :U64) (:match $e BigEnum :U64");
        for i in 0..100 {
            src_match.push_str(&format!(" (:arm E{i} () {i})"));
        }
        src_match.push_str(")\n              (:ctor BigS.Mk (:u64.add.wrap $sum $m)");
        for i in 1..32 {
            src_match.push_str(&format!(" $x{i}"));
        }
        src_match.push_str("))))))))\n");
        let t0 = std::time::Instant::now();
        let _ = compile(&src_match, "run");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R3V-S2-03: 100-arm Match after 32 field reads must stay fast, took {:?}",
            t0.elapsed()
        );

        // 3. `R3V-S2-L1`: empty `FieldTrie::Node` MUST fail closed in `check_independent` against
        //    empty `Node`, `Leaf(ReadOnly)`, and `Leaf(ExclusiveWrite)`, while remaining independent
        //    of `Leaf(Untouched)`.
        let empty_node = FieldTrie::Node {
            data: 0,
            ctor_idx: 0,
            fields: vec![],
        };
        assert!(
            empty_node.check_independent(&empty_node).is_err(),
            "R3V-S2-L1: empty Node vs empty Node must fail closed"
        );
        assert!(
            empty_node
                .check_independent(&FieldTrie::Leaf(FieldAccess::ReadOnly))
                .is_err(),
            "R3V-S2-L1: empty Node vs ReadOnly must fail closed"
        );
        assert!(
            FieldTrie::Leaf(FieldAccess::ExclusiveWrite)
                .check_independent(&empty_node)
                .is_err(),
            "R3V-S2-L1: ExclusiveWrite vs empty Node must fail closed"
        );
        assert!(
            FieldTrie::Leaf(FieldAccess::Untouched)
                .check_independent(&empty_node)
                .is_ok(),
            "R3V-S2-L1: Untouched vs empty Node remains independent"
        );
    }
}
