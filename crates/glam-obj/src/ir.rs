//! Post-check `ErasedIr` (`IrArena` / `IrId(u32)`) & `SortTable` lowering (`docs/plans/ErasedIr-2027-01-01.md`).
//!
//! Ephemeral, purely derived representation (never hashed into durable CAS envelopes):
//! - **Goose-style pool-relative `IrArena`:** flat `Vec<IrNode>` indexed by 4-byte `Copy`
//!   `IrId(u32)` handles and 6-byte `IrRange { start, len }` slices — zero per-node `Box`/`Vec`
//!   allocations, zero recursive `Drop` boilerplate, `O(1)` bulk reset/drop.
//! - **Static QTT erasure:** every `Usage::Zero` subterm, `Sort::Prop` expression, type/sort
//!   expression, `EqSubst`, `QuotMk`, `QuotLift` wrapper, `:prop` `Match` (`Acc`/`EqF`), and
//!   proof-carrying `Fin`/`Range` `Sigma` collapses statically during lowering.
//! - **Static ownership & tail-call flags:** every runtime binder/arg carries `IrOwn`, and
//!   every `IrNode::App` carries `is_tail: bool` for `O(1)`-stack trampoline TCO in `glam-eval`.
//! - **Immutable static constant pool (`IrNode::StaticRef(u32)`):** closed strings, byte blobs,
//!   and closed unrestricted constant `Ctor`/`Pair` trees lift into deduplicated read-only entries.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use glam_kernel::{
    BuiltinId, CtorDecl, Env, GlobalKey, InductiveSpec, IntKind, KernelSortTable,
    NODE_FLAG_ARG_LINEAR, NODE_FLAG_ARG_ZERO, NODE_FLAG_BORROW_OBS_LIN, NODE_FLAG_BORROW_TGT_LIN,
    NODE_FLAG_BORROWED, NODE_FLAG_LP_FST_ZERO, NODE_FLAG_LP_SND_PROP, NODE_FLAG_MATCH_PROP,
    NodeSortInfo, PrimOp, Term, Usage, check_with_sorts, infer_with_sorts, whnf,
};

use crate::ObjError;
use crate::path::SlotPath;
use crate::resolve::{ResolvedObject, ResolvedSlot, elaborate_layers};
use crate::spec::ReadDep;

/// 4-byte pool-relative handle into `IrArena::nodes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IrId(pub u32);

impl IrId {
    /// Reserved canonical index `0` in every `IrArena` pointing to `IrNode::Erased`.
    pub const ERASED: Self = Self(0);
}

/// Compact 6-byte slice handle `(start, len)` into an `IrArena` side pool (`ids`, `owns`, `arms`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct IrRange {
    pub start: u32,
    pub len: u16,
}

impl IrRange {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn as_range(self) -> std::ops::Range<usize> {
        let s = self.start as usize;
        s..(s + self.len as usize)
    }
}

/// Static ownership / erasure mode for a runtime binder or parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrOwn {
    /// Erased (`Usage::Zero`) parameter slot — preserved in `Lam`/`Rec` arity for exact
    /// partial application, never pushed to the runtime environment.
    Erased,
    /// Unrestricted copyable runtime binding.
    Copy,
    /// Linear / unique owned runtime binding (enables `O(1)` in-place `array_set` / move).
    Move,
    /// Scoped read-only borrowed runtime binding (`&T`).
    Borrow,
}

/// One pattern-match arm in `IrNode::Match`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IrArm {
    pub ctor_idx: u16,
    /// Slice into `IrArena::owns` for this arm's RUNTIME (non-`Usage::Zero`) fields only.
    pub field_owns: IrRange,
    pub body: IrId,
}

/// Immutable read-only constant entry in `IrArena::statics` (`IrNode::StaticRef(u32)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IrStatic {
    Str(Arc<str>),
    Bytes(Arc<[u8]>),
    Ctor {
        data: u32,
        ctor_idx: u16,
        /// Slice into `IrArena::ids` pointing to closed constant `IrNode`s.
        fields: IrRange,
    },
    Pair {
        fst: IrId,
        snd: IrId,
    },
}

/// Static return shape of a state-transforming expression or parallel branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRetShape {
    /// Returns the updated state `S` directly.
    Direct,
    /// Returns a 2-tuple `(S, R)` where `fst` is the updated state and `snd` is a runtime side result.
    PairFst,
    /// Returns a 2-tuple `(S, Value::Erased)` where `fst` is the updated state and `snd` is erased (`R2H-HB-03`/`HA-01`).
    PairFstErased,
}

/// Symbolic bound expression referencing outer runtime variables (for §2.6 disjoint array ranges).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymBound {
    /// Constant integer bound.
    Const(i128),
    /// Outer runtime variable `outer_db` plus signed constant offset `off`.
    VarPlus { outer_db: u32, off: i128 },
    /// Half of an outer runtime variable (`outer_db >> 1`).
    HalfVar { outer_db: u32 },
}

impl SymBound {
    #[inline]
    pub fn shift(self, delta: u32, cutoff: u32) -> Self {
        match self {
            SymBound::Const(c) => SymBound::Const(c),
            SymBound::VarPlus { outer_db, off } => SymBound::VarPlus {
                outer_db: if outer_db >= cutoff {
                    outer_db + delta
                } else {
                    outer_db
                },
                off,
            },
            SymBound::HalfVar { outer_db } => SymBound::HalfVar {
                outer_db: if outer_db >= cutoff {
                    outer_db + delta
                } else {
                    outer_db
                },
            },
        }
    }

    #[inline]
    pub fn outer_var(self) -> Option<u32> {
        match self {
            SymBound::Const(_) => None,
            SymBound::VarPlus { outer_db, .. } | SymBound::HalfVar { outer_db } => Some(outer_db),
        }
    }
}

/// Per-branch input projection plan for `IrNode::ParState` (placeholder-projected execution).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProjPlan {
    /// Replace untouched field with `Value::Erased` (zero cloning of other workers' unique state).
    Erase,
    /// Replace confluent field on non-first branch with evaluated `empty_slots[idx]`.
    ConfluentEmpty(usize),
    /// Pass the incoming field value (moved when unique to this branch, `Arc::clone`d if shared).
    MoveOrClone,
    /// Recursively project a single-constructor `Data` (`:struct`/`:Record`).
    Ctor {
        data: u32,
        ctor_idx: u16,
        fields: Vec<ProjPlan>,
    },
}

/// Disjoint array write-set patch copied from a parallel branch on join (§2.6).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ArrayPatchSpec {
    /// Contiguous half-open index range `[lo, hi)`.
    Range { lo: SymBound, hi: SymBound },
    /// Affine strided residue class `{ stride * k + rem | k >= 0 }`.
    Stride { stride: u64, rem: u64 },
    /// Finite union of disjoint patch specs.
    Multi(Vec<ArrayPatchSpec>),
}

impl ArrayPatchSpec {
    pub fn shift(&self, delta: u32, cutoff: u32) -> Self {
        match self {
            ArrayPatchSpec::Range { lo, hi } => ArrayPatchSpec::Range {
                lo: lo.shift(delta, cutoff),
                hi: hi.shift(delta, cutoff),
            },
            ArrayPatchSpec::Stride { stride, rem } => ArrayPatchSpec::Stride {
                stride: *stride,
                rem: *rem,
            },
            ArrayPatchSpec::Multi(v) => {
                ArrayPatchSpec::Multi(v.iter().map(|p| p.shift(delta, cutoff)).collect())
            }
        }
    }

    pub fn collect_outer_vars(&self, out: &mut Vec<u32>) {
        match self {
            ArrayPatchSpec::Range { lo, hi } => {
                if let Some(v) = lo.outer_var() {
                    out.push(v);
                }
                if let Some(v) = hi.outer_var() {
                    out.push(v);
                }
            }
            ArrayPatchSpec::Stride { .. } => {}
            ArrayPatchSpec::Multi(v) => {
                for p in v {
                    p.collect_outer_vars(out);
                }
            }
        }
    }
}

/// Deterministic field-wise stitch plan merging parallel branch outputs back into joined state `S`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum JoinPlan {
    /// Keep original incoming field (`Untouched` or `ReadOnly` across all branches).
    KeepInput,
    /// Take branch `branch_idx`'s output directly (`ExclusiveWrite` in one branch).
    TakeBranch(usize),
    /// Combine outputs left-to-right via kernel-proven `ConfluentAccum` `op_slot`.
    ConfluentFold { op_slot: u32, branches: Vec<usize> },
    /// Merge disjoint array writes from `patches` onto `base_branch`'s array output (§2.6).
    ArrayDisjointMerge {
        base_branch: usize,
        patches: Vec<(usize, ArrayPatchSpec)>,
    },
    /// Recursively stitch a single-constructor `Data` (`:struct`/`:Record`).
    StitchCtor {
        data: u32,
        ctor_idx: u16,
        fields: Vec<JoinPlan>,
    },
}

impl JoinPlan {
    pub fn needs_input(&self) -> bool {
        match self {
            JoinPlan::KeepInput => true,
            JoinPlan::TakeBranch(_)
            | JoinPlan::ConfluentFold { .. }
            | JoinPlan::ArrayDisjointMerge { .. } => false,
            JoinPlan::StitchCtor { fields, .. } => fields.iter().any(JoinPlan::needs_input),
        }
    }

    pub fn shift(&self, delta: u32, cutoff: u32) -> Self {
        match self {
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
                    .map(|(b, p)| (*b, p.shift(delta, cutoff)))
                    .collect(),
            },
            JoinPlan::StitchCtor {
                data,
                ctor_idx,
                fields,
            } => JoinPlan::StitchCtor {
                data: *data,
                ctor_idx: *ctor_idx,
                fields: fields.iter().map(|f| f.shift(delta, cutoff)).collect(),
            },
        }
    }

    pub fn collect_outer_vars(&self, out: &mut Vec<u32>) {
        match self {
            JoinPlan::KeepInput | JoinPlan::TakeBranch(_) | JoinPlan::ConfluentFold { .. } => {}
            JoinPlan::ArrayDisjointMerge { patches, .. } => {
                for (_, p) in patches {
                    p.collect_outer_vars(out);
                }
            }
            JoinPlan::StitchCtor { fields, .. } => {
                for f in fields {
                    f.collect_outer_vars(out);
                }
            }
        }
    }
}

/// One independent branch inside an `IrNode::ParState` opportunistic parallel wave.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IrParBranch {
    /// Expression evaluated with `[outer_env..., projected_state]` (`Var(0)` = projected state).
    pub expr: IrId,
    /// Placeholder projection applied to the incoming state for this branch.
    pub input_proj: ProjPlan,
    /// `Direct` (`S`) or `PairFst` (`(S, R)`).
    pub ret_shape: StateRetShape,
    /// Ownership of the projected state `Var(0)` inside `expr`.
    pub branch_state_own: IrOwn,
    /// Free outer env de Bruijn indices referenced by `expr` (for O(1) pruned worker snapshots).
    pub free_outer_vars: Vec<u32>,
}

/// Side-table entry describing one statically inferred opportunistic parallel wave (`IrNode::ParState`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IrParPlan {
    /// Incoming state expression in outer env.
    pub state_in: IrId,
    /// Ownership of `state_in` (`Move` when consumed linearly).
    pub state_in_linear: bool,
    /// Confluent empty-value slot names (`arena.strings` indices) referenced by `ProjPlan::ConfluentEmpty`.
    pub empty_slots: Vec<u32>,
    /// Independent branches to run concurrently via `std::thread::scope`.
    pub branches: Vec<IrParBranch>,
    /// Deterministic field-wise stitch merging branch outputs into the joined state.
    pub join: JoinPlan,
    /// Continuation evaluated with `[outer_env..., merged_state, side_rets...]`.
    pub cont: IrId,
    /// Ownership of `merged_state` in `cont`.
    pub state_own: IrOwn,
    /// Ownerships of `PairFst` side-return bindings pushed in branch order for `cont`.
    pub side_owns: Vec<IrOwn>,
}

/// Compact `Copy` IR node stored contiguously inside `IrArena::nodes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrNode {
    /// Statically erased value (`Prop` proof, type, `Usage::Zero` term, or pure proof builtin).
    Erased,
    /// Statically unreachable 0-arm match (`Empty` or refuted GADT branch).
    Unreachable,
    /// Runtime de Bruijn index into the dense non-erased runtime environment stack.
    Var(u32),
    /// Index into `IrArena::statics` (immutable constant pool, materialized once).
    StaticRef(u32),
    /// Global resolved slot (string index in `IrArena::strings`).
    Slot(u32),
    /// Explicit prior layer of a cooperative override slot (`slot`: string index, `layer`: 0-based).
    Layer {
        slot: u32,
        layer: u32,
    },
    /// Runtime staged builtin intrinsic (`Array*`, `ForRange*`, `IterateUntil`, `ParPair`, `Dir*`,
    /// or partially applied `EqSubst`/`QuotMk`/`QuotLift`).
    Builtin(BuiltinId),
    Unit,
    Bool(bool),
    Int(IntKind, u64),
    /// Primitive operation (`args`: slice into `IrArena::ids`; `IntExact` carries 2 args, proof dropped).
    Prim {
        op: PrimOp,
        args: IrRange,
    },
    /// Flattened multi-parameter lambda (`params`: slice into `IrArena::owns`, including `IrOwn::Erased`
    /// markers so arity/partial-application stays exact while `Erased` args never enter runtime env).
    Lam {
        params: IrRange,
        body: IrId,
    },
    /// Flattened multi-argument call (`args`: slice into `IrArena::ids`, `is_tail` marks tail position).
    App {
        fun: IrId,
        args: IrRange,
        is_tail: bool,
    },
    /// Scoped runtime binding (`val` bound onto runtime env stack with `own` for `body`).
    Let {
        own: IrOwn,
        val: IrId,
        body: IrId,
    },
    /// Runtime 2-tuple (only emitted when BOTH `fst` and `snd` are non-erased).
    Pair {
        fst: IrId,
        snd: IrId,
    },
    /// Runtime 2-tuple destructuring (only emitted when BOTH `fst` and `snd` are non-erased).
    LetPair {
        own1: IrOwn,
        own2: IrOwn,
        scrut: IrId,
        body: IrId,
    },
    /// Runtime inductive constructor (`data`: string index in `IrArena::strings`, `fields`: runtime fields only).
    Ctor {
        data: u32,
        ctor_idx: u16,
        fields: IrRange,
    },
    /// Runtime inductive pattern match (`arms`: slice into `IrArena::arms`).
    Match {
        scrut: IrId,
        arms: IrRange,
    },
    If {
        cond: IrId,
        then_br: IrId,
        else_br: IrId,
    },
    /// Scoped read-only borrow (`obs` sees `&target`; `cont` sees `(target, obs_res)` unless `obs_erased`).
    Borrow {
        target: IrId,
        obs: IrId,
        cont: IrId,
        target_own: IrOwn,
        obs_own: IrOwn,
        obs_erased: bool,
    },
    /// First-order lazy thunk (`body` evaluated under captured runtime env snapshot).
    Lazy {
        body: IrId,
    },
    Force(IrId),
    /// Speculative choice point (`O(1)` arena rewind on failure; `fallback` may tail-call).
    TryAlt {
        primary: IrId,
        fallback: IrId,
    },
    /// Structurally recursive function (`params`: slice into `IrArena::owns`; inside `body`, runtime
    /// stack has `[outer..., self_rec, non-erased params...]`).
    Rec {
        params: IrRange,
        body: IrId,
    },
    /// Statically inferred opportunistic parallel state-transform wave (`plan`: index into
    /// `IrArena::par_plans`; executes branches in parallel via placeholder projection + deterministic join).
    ParState {
        plan: u32,
    },
}

/// Flat Goose-style pool-relative IR arena for one or more lowered slots/expressions.
#[derive(Clone, Debug)]
pub struct IrArena {
    pub nodes: Vec<IrNode>,
    pub ids: Vec<IrId>,
    pub owns: Vec<IrOwn>,
    pub arms: Vec<IrArm>,
    pub strings: Vec<Arc<str>>,
    pub statics: Vec<IrStatic>,
    pub par_plans: Vec<IrParPlan>,
    str_intern: HashMap<Arc<str>, u32>,
    static_str_dedup: HashMap<Arc<str>, u32>,
    static_bytes_dedup: HashMap<Arc<[u8]>, u32>,
    static_ctor_dedup: HashMap<(u32, u16, Vec<IrId>), u32>,
    static_pair_dedup: HashMap<(IrId, IrId), u32>,
}

impl Default for IrArena {
    fn default() -> Self {
        Self::new()
    }
}

impl IrArena {
    pub fn new() -> Self {
        Self {
            nodes: vec![IrNode::Erased], // index 0 == `IrId::ERASED`
            ids: Vec::new(),
            owns: Vec::new(),
            arms: Vec::new(),
            strings: Vec::new(),
            statics: Vec::new(),
            par_plans: Vec::new(),
            str_intern: HashMap::new(),
            static_str_dedup: HashMap::new(),
            static_bytes_dedup: HashMap::new(),
            static_ctor_dedup: HashMap::new(),
            static_pair_dedup: HashMap::new(),
        }
    }

    #[inline]
    pub fn par_plan(&self, id: u32) -> &IrParPlan {
        &self.par_plans[id as usize]
    }

    pub fn push_par_plan(&mut self, plan: IrParPlan) -> Result<u32, ObjError> {
        let idx = u32::try_from(self.par_plans.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr par_plan pool exceeded u32".into())
        })?;
        self.par_plans.push(plan);
        Ok(idx)
    }

    #[inline]
    pub fn node(&self, id: IrId) -> IrNode {
        self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn id_slice(&self, r: IrRange) -> &[IrId] {
        &self.ids[r.as_range()]
    }

    #[inline]
    pub fn own_slice(&self, r: IrRange) -> &[IrOwn] {
        &self.owns[r.as_range()]
    }

    #[inline]
    pub fn arm_slice(&self, r: IrRange) -> &[IrArm] {
        &self.arms[r.as_range()]
    }

    #[inline]
    pub fn string(&self, idx: u32) -> &Arc<str> {
        &self.strings[idx as usize]
    }

    pub fn push_node(&mut self, node: IrNode) -> Result<IrId, ObjError> {
        if node == IrNode::Erased {
            return Ok(IrId::ERASED);
        }
        let idx = u32::try_from(self.nodes.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr node pool exceeded u32".into())
        })?;
        self.nodes.push(node);
        Ok(IrId(idx))
    }

    pub fn push_ids(&mut self, slice: &[IrId]) -> Result<IrRange, ObjError> {
        if slice.is_empty() {
            return Ok(IrRange::EMPTY);
        }
        let start = u32::try_from(self.ids.len())
            .map_err(|_| ObjError::ResourceLimitExceeded("ErasedIr id pool exceeded u32".into()))?;
        let len = u16::try_from(slice.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr id range exceeded u16".into())
        })?;
        self.ids.extend_from_slice(slice);
        Ok(IrRange { start, len })
    }

    pub fn push_owns(&mut self, slice: &[IrOwn]) -> Result<IrRange, ObjError> {
        if slice.is_empty() {
            return Ok(IrRange::EMPTY);
        }
        let start = u32::try_from(self.owns.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr own pool exceeded u32".into())
        })?;
        let len = u16::try_from(slice.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr own range exceeded u16".into())
        })?;
        self.owns.extend_from_slice(slice);
        Ok(IrRange { start, len })
    }

    pub fn push_arms(&mut self, slice: &[IrArm]) -> Result<IrRange, ObjError> {
        if slice.is_empty() {
            return Ok(IrRange::EMPTY);
        }
        let start = u32::try_from(self.arms.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr arm pool exceeded u32".into())
        })?;
        let len = u16::try_from(slice.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr arm range exceeded u16".into())
        })?;
        self.arms.extend_from_slice(slice);
        Ok(IrRange { start, len })
    }

    pub fn intern_str(&mut self, s: &str) -> Result<u32, ObjError> {
        if let Some(&id) = self.str_intern.get(s) {
            return Ok(id);
        }
        let id = u32::try_from(self.strings.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr string pool exceeded u32".into())
        })?;
        let arc: Arc<str> = Arc::from(s);
        self.strings.push(Arc::clone(&arc));
        self.str_intern.insert(arc, id);
        Ok(id)
    }

    pub fn intern_static_str(&mut self, s: &str) -> Result<IrId, ObjError> {
        if let Some(&sid) = self.static_str_dedup.get(s) {
            return self.push_node(IrNode::StaticRef(sid));
        }
        let sid = u32::try_from(self.statics.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr static pool exceeded u32".into())
        })?;
        let arc: Arc<str> = Arc::from(s);
        self.statics.push(IrStatic::Str(Arc::clone(&arc)));
        self.static_str_dedup.insert(arc, sid);
        self.push_node(IrNode::StaticRef(sid))
    }

    pub fn intern_static_bytes(&mut self, b: &[u8]) -> Result<IrId, ObjError> {
        if let Some(&sid) = self.static_bytes_dedup.get(b) {
            return self.push_node(IrNode::StaticRef(sid));
        }
        let sid = u32::try_from(self.statics.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr static pool exceeded u32".into())
        })?;
        let arc: Arc<[u8]> = Arc::from(b);
        self.statics.push(IrStatic::Bytes(Arc::clone(&arc)));
        self.static_bytes_dedup.insert(arc, sid);
        self.push_node(IrNode::StaticRef(sid))
    }

    pub fn intern_static_ctor(
        &mut self,
        data: u32,
        ctor_idx: u16,
        fields: Vec<IrId>,
    ) -> Result<IrId, ObjError> {
        let key = (data, ctor_idx, fields);
        if let Some(&sid) = self.static_ctor_dedup.get(&key) {
            return self.push_node(IrNode::StaticRef(sid));
        }
        let sid = u32::try_from(self.statics.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr static pool exceeded u32".into())
        })?;
        let range = self.push_ids(&key.2)?;
        self.statics.push(IrStatic::Ctor {
            data,
            ctor_idx,
            fields: range,
        });
        self.static_ctor_dedup.insert(key, sid);
        self.push_node(IrNode::StaticRef(sid))
    }

    pub fn intern_static_pair(&mut self, fst: IrId, snd: IrId) -> Result<IrId, ObjError> {
        let key = (fst, snd);
        if let Some(&sid) = self.static_pair_dedup.get(&key) {
            return self.push_node(IrNode::StaticRef(sid));
        }
        let sid = u32::try_from(self.statics.len()).map_err(|_| {
            ObjError::ResourceLimitExceeded("ErasedIr static pool exceeded u32".into())
        })?;
        self.statics.push(IrStatic::Pair { fst, snd });
        self.static_pair_dedup.insert(key, sid);
        self.push_node(IrNode::StaticRef(sid))
    }

    /// True iff `id` is a closed pure constant eligible to lift into `IrStatic`.
    #[inline]
    pub fn is_closed_const(&self, id: IrId) -> bool {
        matches!(
            self.node(id),
            IrNode::Erased
                | IrNode::Unit
                | IrNode::Bool(_)
                | IrNode::Int(_, _)
                | IrNode::StaticRef(_)
        )
    }
}

/// Active local-binder mapping from source de Bruijn stack to dense runtime stack position.
/// `Some(runtime_pos)` = live runtime binding at stack index `runtime_pos` (0 = oldest);
/// `None` = statically erased binding (`Usage::Zero`, `Prop`, or stripped `Pair`/`Match` field).
struct LowerCtx<'a> {
    env: &'a Env,
    sorts: &'a KernelSortTable,
    arena: &'a mut IrArena,
    current_layer: Option<u32>,
    /// Source de Bruijn stack (`last()` = `Var(0)`).
    locals: Vec<Option<u32>>,
    local_data_names: Vec<Option<String>>,
    runtime_depth: u32,
}

fn extract_term_data_name(ty: &Term) -> Option<String> {
    match ty {
        Term::DataTy { name, .. } => Some(name.clone()),
        Term::BorrowTy(inner) => extract_term_data_name(inner),
        _ => None,
    }
}

impl<'a> LowerCtx<'a> {
    fn new(
        env: &'a Env,
        sorts: &'a KernelSortTable,
        arena: &'a mut IrArena,
        current_layer: Option<u32>,
    ) -> Self {
        Self {
            env,
            sorts,
            arena,
            current_layer,
            locals: Vec::new(),
            local_data_names: Vec::new(),
            runtime_depth: 0,
        }
    }

    #[inline]
    fn push_runtime(&mut self) {
        self.push_runtime_typed(None);
    }

    #[inline]
    fn push_runtime_typed(&mut self, data_name: Option<String>) {
        self.locals.push(Some(self.runtime_depth));
        self.local_data_names.push(data_name);
        self.runtime_depth += 1;
    }

    #[inline]
    fn push_erased(&mut self) {
        self.push_erased_typed(None);
    }

    #[inline]
    fn push_erased_typed(&mut self, data_name: Option<String>) {
        self.locals.push(None);
        self.local_data_names.push(data_name);
    }

    #[inline]
    fn pop_local(&mut self) {
        self.local_data_names.pop();
        if let Some(Some(_)) = self.locals.pop() {
            self.runtime_depth -= 1;
        }
    }

    fn infer_untyped_data_name(&self, term: &Term) -> Option<String> {
        match term {
            Term::Ctor { data_name, .. } => Some(data_name.clone()),
            Term::Var(idx) => {
                let pos = self
                    .local_data_names
                    .len()
                    .checked_sub(idx.checked_add(1)?)?;
                self.local_data_names[pos].clone()
            }
            Term::Global(key) => self
                .env
                .get(key)
                .and_then(|d| extract_term_data_name(&d.ty)),
            Term::App { .. } => {
                let mut argc = 0usize;
                let mut head = term;
                while let Term::App { fun, .. } = head {
                    argc += 1;
                    head = fun;
                }
                if let Term::Global(key) = head {
                    let mut ty = &self.env.get(key)?.ty;
                    for _ in 0..argc {
                        match ty {
                            Term::Pi { body_ty, .. } => ty = body_ty,
                            _ => return None,
                        }
                    }
                    extract_term_data_name(ty)
                } else {
                    None
                }
            }
            Term::If {
                then_br, else_br, ..
            } => self
                .infer_untyped_data_name(then_br)
                .or_else(|| self.infer_untyped_data_name(else_br)),
            Term::Match {
                motive_arity,
                ret_ty,
                ..
            } => {
                let mut ty = ret_ty.as_ref();
                for _ in 0..*motive_arity {
                    match ty {
                        Term::Pi { body_ty, .. } => ty = body_ty,
                        _ => break,
                    }
                }
                extract_term_data_name(ty)
            }
            _ => None,
        }
    }

    /// Fallback inductive lookup for untyped lowering (`R1V-S2-13`): keeps `Term::Match`
    /// `Usage::Zero` field stripping aligned with `Term::Ctor` when `KernelSortTable` is empty.
    fn infer_untyped_match_decl(
        &self,
        scrutinee: &Term,
        arms: &[glam_kernel::MatchArm],
    ) -> Option<&'a glam_kernel::InductiveDecl> {
        if let Some(dn) = self.infer_untyped_data_name(scrutinee)
            && let Some(decl) = self.env.get_inductive(&dn)
        {
            return Some(decl);
        }
        let mut candidate: Option<&'a glam_kernel::InductiveDecl> = None;
        for (_, decl) in self.env.iter_inductives() {
            if decl.is_prop {
                continue;
            }
            let shape_ok = arms.iter().all(|a| {
                decl.ctors
                    .get(a.ctor_idx)
                    .is_some_and(|c| c.fields.len() == a.field_count)
            });
            if !shape_ok {
                continue;
            }
            if let Some(prev) = candidate {
                // Only unambiguous if every matching inductive agrees on `Usage::Zero` masks.
                let same_zero_mask = arms.iter().all(|a| {
                    let pf = &prev.ctors[a.ctor_idx].fields;
                    let cf = &decl.ctors[a.ctor_idx].fields;
                    pf.iter()
                        .zip(cf.iter())
                        .all(|((pu, _), (cu, _))| (*pu == Usage::Zero) == (*cu == Usage::Zero))
                });
                if !same_zero_mask {
                    return None;
                }
            } else {
                candidate = Some(decl);
            }
        }
        candidate
    }

    #[inline]
    fn lookup_var(&self, db_idx: usize) -> Option<u32> {
        let pos = self.locals.len().checked_sub(db_idx.checked_add(1)?)?;
        let rt_pos = self.locals[pos]?;
        Some(self.runtime_depth - 1 - rt_pos)
    }

    #[inline]
    fn info(&self, term: &Term) -> Option<&NodeSortInfo> {
        self.sorts.get(term)
    }

    #[inline]
    fn is_statically_erased(&self, term: &Term) -> bool {
        if matches!(
            term,
            Term::Sort(_)
                | Term::Pi { .. }
                | Term::Sigma { .. }
                | Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::ArrayTy { .. }
                | Term::LazyTy(_)
                | Term::BorrowTy(_)
                | Term::DataTy { .. }
                | Term::IsFlat(_)
                | Term::FlatProof(_)
                | Term::Eq { .. }
                | Term::Refl { .. }
        ) {
            return true;
        }
        if let Some(info) = self.info(term) {
            return info.mode == Usage::Zero || info.is_type || info.erased_value;
        }
        false
    }

    fn lower(&mut self, term: &Term, in_tail: bool) -> Result<IrId, ObjError> {
        if self.is_statically_erased(term) {
            return Ok(IrId::ERASED);
        }
        if matches!(term, Term::Let { .. }) {
            return self.lower_let_chain(term, in_tail);
        }
        match term {
            Term::Sort(_)
            | Term::Pi { .. }
            | Term::Sigma { .. }
            | Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::BorrowTy(_)
            | Term::DataTy { .. }
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::Eq { .. }
            | Term::Refl { .. } => Ok(IrId::ERASED),

            Term::UnitVal => self.arena.push_node(IrNode::Unit),
            Term::BoolVal(b) => self.arena.push_node(IrNode::Bool(*b)),
            Term::IntVal(k, v) => self.arena.push_node(IrNode::Int(*k, k.normalize(*v))),
            Term::StrVal(s) => self.arena.intern_static_str(s),
            Term::BytesVal(b) => self.arena.intern_static_bytes(b),

            Term::Var(idx) => match self.lookup_var(*idx) {
                Some(rt_idx) => self.arena.push_node(IrNode::Var(rt_idx)),
                None => Ok(IrId::ERASED),
            },

            Term::Global(key) => match key {
                GlobalKey::Slot(s) => {
                    let sid = self.arena.intern_str(s)?;
                    self.arena.push_node(IrNode::Slot(sid))
                }
                GlobalKey::Builtin(b) => {
                    if (b.is_proof_builtin()
                        && !matches!(
                            b,
                            BuiltinId::EqSubst | BuiltinId::QuotMk | BuiltinId::QuotLift
                        ))
                        || matches!(
                            b,
                            BuiltinId::Dir
                                | BuiltinId::Blob
                                | BuiltinId::Cursor
                                | BuiltinId::Obligation
                        )
                    {
                        Ok(IrId::ERASED)
                    } else {
                        self.arena.push_node(IrNode::Builtin(*b))
                    }
                }
                GlobalKey::Prior(s) => {
                    let Some(cur_layer) = self.current_layer.and_then(|l| l.checked_sub(1)) else {
                        return Err(ObjError::ResourceLimitExceeded(format!(
                            "unexpected prior reference '{s}' with no preceding layer"
                        )));
                    };
                    let sid = self.arena.intern_str(s)?;
                    self.arena.push_node(IrNode::Layer {
                        slot: sid,
                        layer: cur_layer,
                    })
                }
                GlobalKey::Layer { slot, idx } => {
                    let sid = self.arena.intern_str(slot)?;
                    self.arena.push_node(IrNode::Layer {
                        slot: sid,
                        layer: *idx,
                    })
                }
                GlobalKey::Meta(m) => Err(ObjError::ResourceLimitExceeded(format!(
                    "unexpected unification meta ?{m} during ErasedIr lowering"
                ))),
            },

            Term::PrimOp { op, args } => {
                // `IntExact` carries an erased proof at arg 2: strip it statically!
                let live_args = if matches!(op, PrimOp::IntExact(_, _)) && args.len() == 3 {
                    &args[..2]
                } else {
                    args.as_slice()
                };
                let mut lowered = Vec::with_capacity(live_args.len());
                for a in live_args {
                    lowered.push(self.lower(a, false)?);
                }
                let range = self.arena.push_ids(&lowered)?;
                self.arena.push_node(IrNode::Prim {
                    op: *op,
                    args: range,
                })
            }

            Term::Lam { .. } => self.lower_lam_chain(term),

            Term::App { .. } => self.lower_app_spine(term, in_tail),

            Term::Let { .. } => unreachable!("handled iteratively above"),

            Term::Pair {
                fst_mult, fst, snd, ..
            } => {
                // Keep `Value::Pair` uniform across polymorphic/monomorphic `Sigma` (`Prop : Type 0`),
                // while statically erasing `fst_zero`/`snd_prop` halves to `IrId::ERASED` (zero runtime
                // evaluation) and lifting closed unrestricted constant pairs into `IrStatic`.
                let flags = self.info(term).map_or(0, |i| i.flags);
                let fst_zero = *fst_mult == Usage::Zero || (flags & NODE_FLAG_LP_FST_ZERO) != 0;
                let snd_prop = (flags & NODE_FLAG_LP_SND_PROP) != 0;
                let lf = if fst_zero {
                    IrId::ERASED
                } else {
                    self.lower(fst, false)?
                };
                let ls = if snd_prop {
                    IrId::ERASED
                } else {
                    self.lower(snd, false)?
                };
                let substruct = self
                    .info(term)
                    .is_some_and(|i| i.sort.mode().is_substructural());
                if !substruct && self.arena.is_closed_const(lf) && self.arena.is_closed_const(ls) {
                    return self.arena.intern_static_pair(lf, ls);
                }
                self.arena.push_node(IrNode::Pair { fst: lf, snd: ls })
            }

            Term::LetPair { pair, body } => {
                let flags = self.info(term).map_or(0, |i| i.flags);
                let fst_zero = (flags & NODE_FLAG_LP_FST_ZERO) != 0;
                let snd_prop = (flags & NODE_FLAG_LP_SND_PROP) != 0;
                let own1 = if fst_zero {
                    IrOwn::Erased
                } else if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                let own2 = if snd_prop {
                    IrOwn::Erased
                } else if (flags & NODE_FLAG_BORROW_OBS_LIN) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                let l_scrut = self.lower(pair, false)?;
                if fst_zero {
                    self.push_erased();
                } else {
                    self.push_runtime();
                }
                if snd_prop {
                    self.push_erased();
                } else {
                    self.push_runtime();
                }
                let lb = self.lower(body, in_tail);
                self.pop_local();
                self.pop_local();
                self.arena.push_node(IrNode::LetPair {
                    own1,
                    own2,
                    scrut: l_scrut,
                    body: lb?,
                })
            }

            Term::Ctor {
                data_name,
                ctor_idx,
                fields,
                ..
            } => {
                let decl = self.env.get_inductive(data_name);
                if decl.is_some_and(|d| d.is_prop) {
                    return Ok(IrId::ERASED);
                }
                let ctor_fields = decl
                    .and_then(|d| d.ctors.get(*ctor_idx))
                    .map(|c| c.fields.as_slice());
                let rec_sorts = data_name
                    .starts_with('{')
                    .then(|| crate::infer::parse_canonical_record_data_name(data_name))
                    .flatten();
                let mut lowered = Vec::with_capacity(fields.len());
                let mut all_const = decl.is_some_and(|d| !d.mode.is_substructural());
                for (fi, f) in fields.iter().enumerate() {
                    if ctor_fields
                        .and_then(|fs| fs.get(fi))
                        .is_some_and(|(fm, _)| *fm == Usage::Zero)
                    {
                        continue;
                    }
                    let lf = if rec_sorts
                        .as_ref()
                        .and_then(|rs| rs.get(fi))
                        .is_some_and(|(_, s)| s.is_prop())
                    {
                        IrId::ERASED
                    } else {
                        self.lower(f, false)?
                    };
                    if !self.arena.is_closed_const(lf) {
                        all_const = false;
                    }
                    lowered.push(lf);
                }
                let data_sym = self.arena.intern_str(data_name)?;
                let cidx = u16::try_from(*ctor_idx)
                    .map_err(|_| ObjError::ResourceLimitExceeded("ctor_idx exceeded u16".into()))?;
                if all_const {
                    return self.arena.intern_static_ctor(data_sym, cidx, lowered);
                }
                let range = self.arena.push_ids(&lowered)?;
                self.arena.push_node(IrNode::Ctor {
                    data: data_sym,
                    ctor_idx: cidx,
                    fields: range,
                })
            }

            Term::Match {
                scrutinee, arms, ..
            } => {
                let flags = self.info(term).map_or(0, |i| i.flags);
                let match_prop = (flags & NODE_FLAG_MATCH_PROP) != 0;
                let is_borrowed = (flags & NODE_FLAG_BORROWED) != 0;
                if arms.is_empty() {
                    return self.arena.push_node(IrNode::Unreachable);
                }
                if match_prop && arms.len() == 1 {
                    // Single-ctor `:prop` large elimination (`Acc`, `EqF`, `LeNat`):
                    // all fields are erased (`Usage::Zero`), unwrap directly to arm body!
                    for _ in 0..arms[0].field_count {
                        self.push_erased();
                    }
                    let lb = self.lower(&arms[0].body, in_tail);
                    for _ in 0..arms[0].field_count {
                        self.pop_local();
                    }
                    return lb;
                }
                let l_scrut = self.lower(scrutinee, false)?;
                let decl = self
                    .sorts
                    .match_data_name(term)
                    .and_then(|dn| self.env.get_inductive(dn))
                    .or_else(|| self.infer_untyped_match_decl(scrutinee, arms));
                let mut ir_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let ctor_fields = decl
                        .and_then(|d| d.ctors.get(arm.ctor_idx))
                        .map(|c| c.fields.as_slice());
                    let mut field_owns = Vec::with_capacity(arm.field_count);
                    for fi in 0..arm.field_count {
                        let (fm, fdn) = ctor_fields
                            .and_then(|fs| fs.get(fi))
                            .map_or((Usage::Many, None), |(u, ft)| {
                                (*u, extract_term_data_name(ft))
                            });
                        if fm == Usage::Zero {
                            self.push_erased_typed(fdn);
                        } else {
                            self.push_runtime_typed(fdn);
                            let own = if is_borrowed {
                                IrOwn::Borrow
                            } else if fm == Usage::One {
                                IrOwn::Move
                            } else {
                                IrOwn::Copy
                            };
                            field_owns.push(own);
                        }
                    }
                    let lb = self.lower(&arm.body, in_tail);
                    for _ in 0..arm.field_count {
                        self.pop_local();
                    }
                    let owns_range = self.arena.push_owns(&field_owns)?;
                    let cidx = u16::try_from(arm.ctor_idx).map_err(|_| {
                        ObjError::ResourceLimitExceeded("Match arm ctor_idx exceeded u16".into())
                    })?;
                    ir_arms.push(IrArm {
                        ctor_idx: cidx,
                        field_owns: owns_range,
                        body: lb?,
                    });
                }
                let arms_range = self.arena.push_arms(&ir_arms)?;
                self.arena.push_node(IrNode::Match {
                    scrut: l_scrut,
                    arms: arms_range,
                })
            }

            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let lc = self.lower(cond, false)?;
                let lt = self.lower(then_br, in_tail)?;
                let le = self.lower(else_br, in_tail)?;
                self.arena.push_node(IrNode::If {
                    cond: lc,
                    then_br: lt,
                    else_br: le,
                })
            }

            Term::Borrow { target, obs, cont } => {
                let flags = self.info(term).map_or(0, |i| i.flags);
                let target_own = if (flags & NODE_FLAG_BORROW_TGT_LIN) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                let obs_erased =
                    (flags & NODE_FLAG_LP_SND_PROP) != 0 || self.is_statically_erased(obs);
                let obs_own = if (flags & NODE_FLAG_BORROW_OBS_LIN) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                let l_target = self.lower(target, false)?;
                let target_dn = self.infer_untyped_data_name(target);
                // `obs` sees `&target` as a single borrowed runtime local (or erased if target erased).
                let target_erased = self.is_statically_erased(target);
                if target_erased {
                    self.push_erased_typed(target_dn.clone());
                } else {
                    self.push_runtime_typed(target_dn.clone());
                }
                let l_obs = if obs_erased {
                    IrId::ERASED
                } else {
                    self.lower(obs, false)?
                };
                self.pop_local();
                // `cont` sees `(target, obs_res)`.
                if target_erased {
                    self.push_erased_typed(target_dn);
                } else {
                    self.push_runtime_typed(target_dn);
                }
                if obs_erased {
                    self.push_erased();
                } else {
                    self.push_runtime();
                }
                let l_cont = self.lower(cont, in_tail);
                self.pop_local();
                self.pop_local();
                if target_erased && obs_erased {
                    return l_cont;
                }
                if target_erased {
                    return self.arena.push_node(IrNode::Let {
                        own: obs_own,
                        val: l_obs,
                        body: l_cont?,
                    });
                }
                self.arena.push_node(IrNode::Borrow {
                    target: l_target,
                    obs: l_obs,
                    cont: l_cont?,
                    target_own,
                    obs_own,
                    obs_erased,
                })
            }

            Term::LazyVal(inner) => {
                let lb = self.lower(inner, false)?;
                self.arena.push_node(IrNode::Lazy { body: lb })
            }

            Term::Force(inner) => {
                let li = self.lower(inner, false)?;
                self.arena.push_node(IrNode::Force(li))
            }

            Term::TryAlt { primary, fallback } => {
                let lp = self.lower(primary, false)?;
                let lf = self.lower(fallback, in_tail)?;
                self.arena.push_node(IrNode::TryAlt {
                    primary: lp,
                    fallback: lf,
                })
            }

            Term::Rec {
                mult,
                index_params,
                arg_ty,
                body,
                ..
            } => {
                let flags = self.info(term).map_or(0, |i| i.flags);
                let mut params = Vec::with_capacity(index_params.len() + 1);
                // Bind `self_rec` first (runtime slot!).
                self.push_runtime();
                for (im, ity) in index_params {
                    let idn = extract_term_data_name(ity);
                    if *im == Usage::Zero {
                        params.push(IrOwn::Erased);
                        self.push_erased_typed(idn);
                    } else {
                        params.push(if *im == Usage::One {
                            IrOwn::Move
                        } else {
                            IrOwn::Copy
                        });
                        self.push_runtime_typed(idn);
                    }
                }
                let arg_dn = extract_term_data_name(arg_ty);
                if *mult == Usage::Zero {
                    params.push(IrOwn::Erased);
                    self.push_erased_typed(arg_dn);
                } else {
                    let dec_own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                        IrOwn::Move
                    } else {
                        IrOwn::Copy
                    };
                    params.push(dec_own);
                    self.push_runtime_typed(arg_dn);
                }
                let lb = self.lower(body, true);
                for _ in 0..(index_params.len() + 2) {
                    self.pop_local();
                }
                let params_range = self.arena.push_owns(&params)?;
                self.arena.push_node(IrNode::Rec {
                    params: params_range,
                    body: lb?,
                })
            }
        }
    }

    fn lower_let_chain(&mut self, term: &Term, in_tail: bool) -> Result<IrId, ObjError> {
        let mut frames: Vec<Option<(IrOwn, IrId)>> = Vec::new();
        let mut cur = term;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            if self.is_statically_erased(cur) {
                // Entire remaining let-chain is statically erased!
                let mut res = IrId::ERASED;
                while let Some(fr) = frames.pop() {
                    self.pop_local();
                    if let Some((own, lval)) = fr {
                        res = self.arena.push_node(IrNode::Let {
                            own,
                            val: lval,
                            body: res,
                        })?;
                    }
                }
                return Ok(res);
            }
            let flags = self.info(cur).map_or(0, |i| i.flags);
            let is_zero = *mult == Usage::Zero || (flags & NODE_FLAG_ARG_ZERO) != 0;
            let val_dn = extract_term_data_name(ty).or_else(|| self.infer_untyped_data_name(val));
            if is_zero {
                self.push_erased_typed(val_dn);
                frames.push(None);
            } else {
                let lval = self.lower(val, false)?;
                let own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                self.push_runtime_typed(val_dn);
                frames.push(Some((own, lval)));
            }
            cur = body;
        }
        let mut acc = self.lower(cur, in_tail)?;
        while let Some(fr) = frames.pop() {
            self.pop_local();
            if let Some((own, lval)) = fr {
                acc = self.arena.push_node(IrNode::Let {
                    own,
                    val: lval,
                    body: acc,
                })?;
            }
        }
        Ok(acc)
    }

    fn lower_lam_chain(&mut self, term: &Term) -> Result<IrId, ObjError> {
        let mut params: Vec<IrOwn> = Vec::new();
        let mut cur = term;
        let mut pushed = 0usize;
        while let Term::Lam {
            mult,
            param_ty,
            body,
        } = cur
        {
            if pushed > 0 && self.is_statically_erased(cur) {
                break;
            }
            let flags = self.info(cur).map_or(0, |i| i.flags);
            let pdn = extract_term_data_name(param_ty);
            if *mult == Usage::Zero {
                params.push(IrOwn::Erased);
                self.push_erased_typed(pdn);
            } else {
                let own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                params.push(own);
                self.push_runtime_typed(pdn);
            }
            pushed += 1;
            cur = body;
        }
        let lb = self.lower(cur, true);
        for _ in 0..pushed {
            self.pop_local();
        }
        let params_range = self.arena.push_owns(&params)?;
        self.arena.push_node(IrNode::Lam {
            params: params_range,
            body: lb?,
        })
    }

    fn lower_app_spine(&mut self, term: &Term, in_tail: bool) -> Result<IrId, ObjError> {
        let mut spine: Vec<(&Term, bool)> = Vec::new();
        let mut head = term;
        while let Term::App { fun, arg } = head {
            let is_zero = self
                .info(head)
                .is_some_and(|i| (i.flags & NODE_FLAG_ARG_ZERO) != 0);
            spine.push((arg, is_zero));
            head = fun;
        }
        spine.reverse();

        // Zero-cost lowering of `EqSubst`, `QuotMk`, `QuotLift`!
        if let Term::Global(GlobalKey::Builtin(b)) = head {
            match b {
                BuiltinId::EqSubst if spine.len() >= 6 => {
                    let v_id = self.lower(spine[5].0, in_tail && spine.len() == 6)?;
                    if spine.len() == 6 {
                        return Ok(v_id);
                    }
                    let mut extra = Vec::with_capacity(spine.len() - 6);
                    for &(a, is_zero) in &spine[6..] {
                        extra.push(if is_zero {
                            IrId::ERASED
                        } else {
                            self.lower(a, false)?
                        });
                    }
                    let range = self.arena.push_ids(&extra)?;
                    return self.arena.push_node(IrNode::App {
                        fun: v_id,
                        args: range,
                        is_tail: in_tail,
                    });
                }
                BuiltinId::QuotMk if spine.len() == 3 => {
                    return self.lower(spine[2].0, in_tail);
                }
                BuiltinId::QuotLift if spine.len() >= 5 => {
                    let f_id = self.lower(spine[3].0, in_tail && spine.len() == 5)?;
                    if spine.len() == 5 {
                        return Ok(f_id);
                    }
                    let mut call_args = Vec::with_capacity(spine.len() - 5);
                    call_args.push(self.lower(spine[5].0, false)?);
                    for &(a, is_zero) in &spine[6..] {
                        call_args.push(if is_zero {
                            IrId::ERASED
                        } else {
                            self.lower(a, false)?
                        });
                    }
                    let range = self.arena.push_ids(&call_args)?;
                    return self.arena.push_node(IrNode::App {
                        fun: f_id,
                        args: range,
                        is_tail: in_tail,
                    });
                }
                _ => {}
            }
        }

        let l_head = self.lower(head, false)?;
        let mut l_args = Vec::with_capacity(spine.len());
        for &(a, is_zero) in &spine {
            if is_zero {
                l_args.push(IrId::ERASED);
            } else {
                l_args.push(self.lower(a, false)?);
            }
        }
        let range = self.arena.push_ids(&l_args)?;
        // Builtins execute host operations (e.g. `for_range`, `par_pair`), never direct tail-jumps.
        let is_builtin_head = matches!(self.arena.node(l_head), IrNode::Builtin(_));
        self.arena.push_node(IrNode::App {
            fun: l_head,
            args: range,
            is_tail: in_tail && !is_builtin_head,
        })
    }
}

/// Lower an already-checked `Term` using its authoritative `KernelSortTable` into `arena`.
pub fn lower_term_to_ir(
    env: &Env,
    term: &Term,
    sorts: &KernelSortTable,
    arena: &mut IrArena,
) -> Result<IrId, ObjError> {
    lower_term_to_ir_at_layer(env, term, sorts, arena, None)
}

fn lower_term_to_ir_at_layer(
    env: &Env,
    term: &Term,
    sorts: &KernelSortTable,
    arena: &mut IrArena,
    current_layer: Option<u32>,
) -> Result<IrId, ObjError> {
    let mut ctx = LowerCtx::new(env, sorts, arena, current_layer);
    ctx.lower(term, true)
}

/// Lower an arbitrary closed (or open under `locals`) `Term` by running `infer_with_sorts`
/// and lowering directly into `arena`.
pub fn compile_term_to_ir(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
    arena: &mut IrArena,
) -> Result<IrId, ObjError> {
    let (_, sorts) = infer_with_sorts(env, locals, term, Usage::One).map_err(|err| {
        ObjError::KernelCheckFailed {
            slot: SlotPath::from_dotted("<term>"),
            err,
        }
    })?;
    let mut ctx = LowerCtx::new(env, &sorts, arena, None);
    for (u, _) in locals {
        if *u == Usage::Zero {
            ctx.push_erased();
        } else {
            ctx.push_runtime();
        }
    }
    ctx.lower(term, true)
}

/// Lower a raw (potentially untyped/synthetic) `Term` with `local_count` runtime binders using
/// an empty `KernelSortTable` (fallback for unchecked objects or synthetic test terms).
pub fn lower_untyped_term_to_ir(
    env: &Env,
    local_count: usize,
    term: &Term,
    arena: &mut IrArena,
) -> Result<IrId, ObjError> {
    lower_untyped_layer_to_ir(env, local_count, term, None, arena)
}

/// Lower a raw layer `Term` with optional `current_layer` (preserving `GlobalKey::Prior` links).
pub fn lower_untyped_layer_to_ir(
    env: &Env,
    local_count: usize,
    term: &Term,
    current_layer: Option<u32>,
    arena: &mut IrArena,
) -> Result<IrId, ObjError> {
    let empty_sorts = KernelSortTable::default();
    let mut ctx = LowerCtx::new(env, &empty_sorts, arena, current_layer);
    for _ in 0..local_count {
        ctx.push_runtime();
    }
    ctx.lower(term, true)
}

/// Build the minimal `O(|cone(path)|)` kernel `Env` needed to type-check & sort-record one
/// layer (`layer_idx`, or top layer if `None`) of concrete slot `path` in `obj`.
pub fn build_layer_kernel_env(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
    layer_idx: Option<usize>,
) -> Result<(Env, Term, Term, u32), ObjError> {
    let Some(ResolvedSlot::Term { layers, .. }) = obj.slots.get(path) else {
        return Err(ObjError::MissingDependency {
            from: path.clone(),
            missing: path.clone(),
        });
    };
    if layers.is_empty() {
        return Err(ObjError::MissingDependency {
            from: path.clone(),
            missing: path.clone(),
        });
    }
    let idx = match layer_idx {
        Some(i) if i < layers.len() => i,
        Some(_) => {
            return Err(ObjError::MissingDependency {
                from: path.clone(),
                missing: path.clone(),
            });
        }
        None => layers.len() - 1,
    };
    let layer = &layers[idx];
    let term = layer.term.clone();
    let contract = layer.contract.clone();

    let mut env = base_env.clone();
    // `R1H-HC-01`: strip any `base_env` slot decls shadowed by `obj.slots`!
    for sp in obj.slots.keys() {
        env.remove(&GlobalKey::slot(sp.env_symbol()));
    }
    let mut visited_impl: HashSet<SlotPath> = HashSet::new();
    let mut visited_iface: HashSet<SlotPath> = HashSet::new();
    let mut needed_inductives: BTreeSet<String> = BTreeSet::new();
    let mut scanned_inds: HashSet<String> = HashSet::new();
    let mut pending_terms: Vec<Term> = vec![contract.clone(), term.clone()];
    let mut dep_worklist: Vec<(SlotPath, bool)> = Vec::new(); // (dep_path, is_impl)
    let mut env_node_budget: usize = glam_kernel::MAX_SUBST_NODES;
    let check_budget = |t: &Term, budget: &mut usize| -> Result<(), ObjError> {
        let mut st = vec![t];
        while let Some(cur) = st.pop() {
            if *budget == 0 {
                return Err(ObjError::ResourceLimitExceeded(
                    "ErasedIr slot env exceeded AST node budget".into(),
                ));
            }
            *budget -= 1;
            let _ = cur.try_visit_children(&mut |_, c| {
                st.push(c);
                Ok::<(), ()>(())
            });
        }
        Ok(())
    };

    // Bind `GlobalKey::Prior(path)` to layer `idx - 1` when cooperative (matching `cache.rs`).
    if layer.uses_prior && idx > 0 {
        let prev = &layers[idx - 1];
        let transparent_prior = layer
            .deps
            .iter()
            .any(|d| matches!(d, ReadDep::PriorImpl { path: bp, .. } if bp == path));
        if transparent_prior {
            for lower in &layers[..idx] {
                for ldep in &lower.deps {
                    match ldep {
                        ReadDep::Interface { path: dp, .. } => {
                            dep_worklist.push((dp.clone(), false));
                        }
                        ReadDep::Impl { path: dp, .. } => {
                            dep_worklist.push((dp.clone(), true));
                        }
                        ReadDep::PriorInterface { .. }
                        | ReadDep::PriorImpl { .. }
                        | ReadDep::RootAnchored { .. } => {}
                    }
                }
            }
            let prev_nodes: usize = layers[..idx]
                .iter()
                .map(|l| {
                    crate::resolve::count_term_nodes_capped(
                        &l.term,
                        crate::resolve::MAX_PRIOR_ELAB_NODES,
                    )
                })
                .fold(0usize, usize::saturating_add);
            if prev_nodes > env_node_budget {
                return Err(ObjError::ResourceLimitExceeded(format!(
                    "IR kernel-env PriorImpl node budget exceeded at '{}'",
                    path
                )));
            }
            let prev_term = elaborate_layers(path, &layers[..idx]);
            pending_terms.push(prev.contract.clone());
            pending_terms.push(prev_term.clone());
            env.insert_transparent(
                GlobalKey::Prior(path.env_symbol()),
                prev.contract.clone(),
                prev_term,
            );
        } else {
            pending_terms.push(prev.contract.clone());
            env.insert_opaque(GlobalKey::Prior(path.env_symbol()), prev.contract.clone());
        }
    }

    for d in &layer.deps {
        match d {
            ReadDep::Interface { path: dp, .. } => dep_worklist.push((dp.clone(), false)),
            ReadDep::Impl { path: dp, .. } => dep_worklist.push((dp.clone(), true)),
            ReadDep::PriorInterface { .. }
            | ReadDep::PriorImpl { .. }
            | ReadDep::RootAnchored { .. } => {}
        }
    }

    let enqueue_term_refs = |t: &Term,
                             env: &mut Env,
                             worklist: &mut Vec<(SlotPath, bool)>,
                             inds: &mut BTreeSet<String>| {
        crate::infer::register_used_synthetic_records(env, t);
        crate::abelian::insert_used_proof_builtins(env, t);
        let mut refs = BTreeSet::new();
        crate::infer::collect_term_globals(t, &mut refs);
        for r in refs {
            let sp = SlotPath::from_dotted(&r);
            match obj.slots.get(&sp) {
                Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. }) => {
                    inds.insert(r);
                }
                Some(ResolvedSlot::Term { contract: ct, .. }) => {
                    let is_alias = crate::infer::is_type_alias_contract(ct);
                    worklist.push((sp, is_alias));
                }
                Some(ResolvedSlot::Abstract { .. }) => {
                    worklist.push((sp, false));
                }
                None => {}
            }
        }
    };

    // Single fixpoint loop discovering all transitive slot deps, aliases, and inductives.
    loop {
        let mut progressed = false;
        while let Some(t) = pending_terms.pop() {
            progressed = true;
            check_budget(&t, &mut env_node_budget)?;
            enqueue_term_refs(&t, &mut env, &mut dep_worklist, &mut needed_inductives);
        }
        while let Some((dp, want_impl)) = dep_worklist.pop() {
            if dp == *path {
                continue;
            }
            let Some(target) = obj.slots.get(&dp) else {
                continue;
            };
            match target {
                ResolvedSlot::Abstract {
                    contract: ct,
                    impl_deps,
                    ..
                } => {
                    if !visited_iface.insert(dp.clone()) {
                        continue;
                    }
                    progressed = true;
                    pending_terms.push(ct.clone());
                    env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                }
                ResolvedSlot::Term {
                    contract: ct,
                    layers: dlayers,
                    ..
                } => {
                    let is_alias = crate::infer::is_type_alias_contract(ct);
                    let do_impl = want_impl || is_alias;
                    if do_impl {
                        if !visited_impl.insert(dp.clone()) {
                            continue;
                        }
                        progressed = true;
                        let impl_nodes: usize = dlayers
                            .iter()
                            .map(|l| {
                                crate::resolve::count_term_nodes_capped(
                                    &l.term,
                                    crate::resolve::MAX_PRIOR_ELAB_NODES,
                                )
                            })
                            .fold(0usize, usize::saturating_add);
                        if impl_nodes > env_node_budget {
                            return Err(ObjError::ResourceLimitExceeded(format!(
                                "IR kernel-env Impl dep node budget exceeded at '{}'",
                                dp
                            )));
                        }
                        let body = elaborate_layers(&dp, dlayers);
                        pending_terms.push(ct.clone());
                        pending_terms.push(body.clone());
                        env.insert_transparent(GlobalKey::slot(dp.env_symbol()), ct.clone(), body);
                        for dl in dlayers {
                            for d in &dl.deps {
                                match d {
                                    ReadDep::Impl { path: sub, .. } => {
                                        dep_worklist.push((sub.clone(), true));
                                    }
                                    ReadDep::Interface { path: sub, .. } => {
                                        dep_worklist.push((sub.clone(), false));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    } else if visited_iface.insert(dp.clone()) && !visited_impl.contains(&dp) {
                        progressed = true;
                        pending_terms.push(ct.clone());
                        env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                    }
                }
                ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {
                    if needed_inductives.insert(dp.env_symbol()) {
                        progressed = true;
                    }
                }
            }
        }
        let unscanned: Vec<String> = needed_inductives
            .iter()
            .filter(|n| !scanned_inds.contains(*n))
            .cloned()
            .collect();
        for ind_name in unscanned {
            scanned_inds.insert(ind_name.clone());
            progressed = true;
            let sp = SlotPath::from_dotted(&ind_name);
            match obj.slots.get(&sp) {
                Some(ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    impl_deps,
                    ..
                }) => {
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                    for (_, pty) in params.iter().chain(indices.iter()) {
                        pending_terms.push(pty.clone());
                    }
                    for c in ctors {
                        for (_, fty) in &c.fields {
                            pending_terms.push(fty.clone());
                        }
                        for r in &c.ret_indices {
                            pending_terms.push(r.clone());
                        }
                    }
                }
                Some(ResolvedSlot::StructDecl {
                    fields, impl_deps, ..
                }) => {
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                    for (_, fty) in fields {
                        pending_terms.push(fty.clone());
                    }
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }

    // Build pre-mode env (for nominal structs) and register needed inductives in topological SCC order.
    let mut data_items: Vec<InductiveSpec> = Vec::new();
    let mut nom_structs: Vec<(String, glam_kernel::ResourceMode)> = Vec::new();
    for ind_name in &needed_inductives {
        if env.get_inductive(ind_name).is_some() {
            continue;
        }
        let sp = SlotPath::from_dotted(ind_name);
        match obj.slots.get(&sp) {
            Some(ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                mode,
                is_prop,
                ..
            }) => {
                data_items.push(
                    InductiveSpec::new(ind_name.clone(), params.clone(), ctors.clone(), *mode)
                        .with_indices(indices.clone())
                        .with_prop(*is_prop),
                );
            }
            Some(ResolvedSlot::StructDecl {
                is_opaque, mode, ..
            }) if *is_opaque || mode.is_substructural() => {
                nom_structs.push((ind_name.clone(), *mode));
            }
            _ => {}
        }
    }
    if !data_items.is_empty() || !nom_structs.is_empty() {
        let pre_env = (!nom_structs.is_empty())
            .then(|| crate::infer::build_pre_mode_env(&env, &data_items, &nom_structs));
        let mut full_group = data_items;
        for (sname, smode) in &nom_structs {
            let sp = SlotPath::from_dotted(sname);
            if let Some(ResolvedSlot::StructDecl { fields, .. }) = obj.slots.get(&sp) {
                let pe = pre_env.as_ref().expect("pre_mode_env");
                let ctor_fields: Vec<(Usage, Term)> = fields
                    .iter()
                    .map(|(_, fty)| {
                        let u = if glam_kernel::type_resource_mode(pe, fty).is_substructural() {
                            Usage::One
                        } else {
                            Usage::Many
                        };
                        (u, fty.clone())
                    })
                    .collect();
                full_group.push(InductiveSpec::new(
                    sname.clone(),
                    Vec::new(),
                    vec![CtorDecl::new("Mk", ctor_fields)],
                    *smode,
                ));
            }
        }
        for scc in crate::infer::partition_inductives_by_scc(&full_group, &env) {
            let group: Vec<InductiveSpec> =
                scc.into_iter().map(|i| full_group[i].clone()).collect();
            env.register_inductive_group(group).map_err(|(n, err)| {
                ObjError::KernelCheckFailed {
                    slot: SlotPath::from_dotted(&n),
                    err,
                }
            })?;
        }
    }
    let layer_u32 = u32::try_from(idx)
        .map_err(|_| ObjError::ResourceLimitExceeded("layer index exceeded u32".into()))?;
    Ok((env, term, contract, layer_u32))
}

/// Build the minimal `O(|cone(path)|)` kernel `Env` for the top layer of slot `path`.
pub fn build_slot_kernel_env(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
) -> Result<(Env, Term, Term), ObjError> {
    let (env, term, contract, _) = build_layer_kernel_env(obj, base_env, path, None)?;
    Ok((env, term, contract))
}

/// Build the minimal kernel `Env` containing all slots, type aliases, proof builtins, synthetic
/// records, and inductives referenced by an arbitrary `term` inside `obj`.
pub fn build_term_kernel_env(obj: &ResolvedObject, base_env: &Env, term: &Term) -> Env {
    let mut env = base_env.clone();
    // `R1H-HC-01`: strip any `base_env` slot decls shadowed by `obj.slots`!
    for sp in obj.slots.keys() {
        env.remove(&GlobalKey::slot(sp.env_symbol()));
    }
    let mut visited_impl: HashSet<SlotPath> = HashSet::new();
    let mut visited_iface: HashSet<SlotPath> = HashSet::new();
    let mut needed_inductives: BTreeSet<String> = BTreeSet::new();
    let mut scanned_inds: HashSet<String> = HashSet::new();
    let mut pending_terms: Vec<Term> = vec![term.clone()];
    let mut dep_worklist: Vec<(SlotPath, bool)> = Vec::new();

    loop {
        let mut progressed = false;
        while let Some(t) = pending_terms.pop() {
            progressed = true;
            crate::infer::register_used_synthetic_records(&mut env, &t);
            crate::abelian::insert_used_proof_builtins(&mut env, &t);
            let mut refs = BTreeSet::new();
            crate::infer::collect_term_globals(&t, &mut refs);
            for r in refs {
                let sp = SlotPath::from_dotted(&r);
                match obj.slots.get(&sp) {
                    Some(ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. }) => {
                        needed_inductives.insert(r);
                    }
                    Some(ResolvedSlot::Term { contract: ct, .. }) => {
                        dep_worklist.push((sp, crate::infer::is_type_alias_contract(ct)));
                    }
                    Some(ResolvedSlot::Abstract { .. }) => {
                        dep_worklist.push((sp, false));
                    }
                    None => {}
                }
            }
        }
        while let Some((dp, want_impl)) = dep_worklist.pop() {
            let Some(target) = obj.slots.get(&dp) else {
                continue;
            };
            match target {
                ResolvedSlot::Abstract {
                    contract: ct,
                    impl_deps,
                    ..
                } => {
                    if !visited_iface.insert(dp.clone()) {
                        continue;
                    }
                    progressed = true;
                    pending_terms.push(ct.clone());
                    env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                }
                ResolvedSlot::Term {
                    contract: ct,
                    layers: dlayers,
                    ..
                } => {
                    let do_impl = want_impl || crate::infer::is_type_alias_contract(ct);
                    if do_impl {
                        if !visited_impl.insert(dp.clone()) {
                            continue;
                        }
                        progressed = true;
                        let impl_nodes: usize = dlayers
                            .iter()
                            .map(|l| {
                                crate::resolve::count_term_nodes_capped(
                                    &l.term,
                                    crate::resolve::MAX_PRIOR_ELAB_NODES,
                                )
                            })
                            .fold(0usize, usize::saturating_add);
                        if impl_nodes > crate::resolve::MAX_PRIOR_ELAB_NODES {
                            continue;
                        }
                        let body = elaborate_layers(&dp, dlayers);
                        pending_terms.push(ct.clone());
                        pending_terms.push(body.clone());
                        env.insert_transparent(GlobalKey::slot(dp.env_symbol()), ct.clone(), body);
                        for dl in dlayers {
                            for d in &dl.deps {
                                match d {
                                    ReadDep::Impl { path: sub, .. } => {
                                        dep_worklist.push((sub.clone(), true));
                                    }
                                    ReadDep::Interface { path: sub, .. } => {
                                        dep_worklist.push((sub.clone(), false));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    } else if visited_iface.insert(dp.clone()) && !visited_impl.contains(&dp) {
                        progressed = true;
                        pending_terms.push(ct.clone());
                        env.insert_opaque(GlobalKey::slot(dp.env_symbol()), ct.clone());
                    }
                }
                ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {
                    if needed_inductives.insert(dp.env_symbol()) {
                        progressed = true;
                    }
                }
            }
        }
        let unscanned: Vec<String> = needed_inductives
            .iter()
            .filter(|n| !scanned_inds.contains(*n))
            .cloned()
            .collect();
        for ind_name in unscanned {
            scanned_inds.insert(ind_name.clone());
            progressed = true;
            let sp = SlotPath::from_dotted(&ind_name);
            match obj.slots.get(&sp) {
                Some(ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    impl_deps,
                    ..
                }) => {
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                    for (_, pty) in params.iter().chain(indices.iter()) {
                        pending_terms.push(pty.clone());
                    }
                    for c in ctors {
                        for (_, fty) in &c.fields {
                            pending_terms.push(fty.clone());
                        }
                        for r in &c.ret_indices {
                            pending_terms.push(r.clone());
                        }
                    }
                }
                Some(ResolvedSlot::StructDecl {
                    fields, impl_deps, ..
                }) => {
                    for idp in impl_deps {
                        dep_worklist.push((idp.clone(), true));
                    }
                    for (_, fty) in fields {
                        pending_terms.push(fty.clone());
                    }
                }
                _ => {}
            }
        }
        if !progressed {
            break;
        }
    }

    let mut data_items = Vec::new();
    let mut nom_structs = Vec::new();
    for ind_name in &needed_inductives {
        if env.get_inductive(ind_name).is_some() {
            continue;
        }
        let sp = SlotPath::from_dotted(ind_name);
        match obj.slots.get(&sp) {
            Some(ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                mode,
                is_prop,
                ..
            }) => {
                data_items.push(
                    InductiveSpec::new(ind_name.clone(), params.clone(), ctors.clone(), *mode)
                        .with_indices(indices.clone())
                        .with_prop(*is_prop),
                );
            }
            Some(ResolvedSlot::StructDecl {
                is_opaque, mode, ..
            }) if *is_opaque || mode.is_substructural() => {
                nom_structs.push((ind_name.clone(), *mode));
            }
            _ => {}
        }
    }
    if !data_items.is_empty() || !nom_structs.is_empty() {
        let pre_env = (!nom_structs.is_empty())
            .then(|| crate::infer::build_pre_mode_env(&env, &data_items, &nom_structs));
        let mut full_group = data_items;
        for (sname, smode) in &nom_structs {
            let sp = SlotPath::from_dotted(sname);
            if let Some(ResolvedSlot::StructDecl { fields, .. }) = obj.slots.get(&sp) {
                let pe = pre_env.as_ref().expect("pre_env");
                let ctor_fields: Vec<(Usage, Term)> = fields
                    .iter()
                    .map(|(_, fty)| {
                        let u = if glam_kernel::type_resource_mode(pe, fty).is_substructural() {
                            Usage::One
                        } else {
                            Usage::Many
                        };
                        (u, fty.clone())
                    })
                    .collect();
                full_group.push(InductiveSpec::new(
                    sname.clone(),
                    Vec::new(),
                    vec![CtorDecl::new("Mk", ctor_fields)],
                    *smode,
                ));
            }
        }
        for scc in crate::infer::partition_inductives_by_scc(&full_group, &env) {
            let group: Vec<InductiveSpec> =
                scc.into_iter().map(|i| full_group[i].clone()).collect();
            let _ = env.register_inductive_group(group);
        }
    }
    env
}

/// Return `true` iff `contract` is statically erased (`Sort`-codomain type alias or `Sort::Prop`).
pub fn is_statically_erased_contract(
    obj: &ResolvedObject,
    base_env: &Env,
    contract: &Term,
) -> bool {
    if crate::infer::is_type_alias_contract(contract) {
        return true;
    }
    let env = build_term_kernel_env(obj, base_env, contract);
    if let Ok(ty) = glam_kernel::infer_closed(&env, contract)
        && let Ok(Term::Sort(s)) = whnf(&env, &ty, glam_kernel::DEFAULT_WHNF_FUEL)
    {
        return s.is_prop();
    }
    false
}

/// Compile one resolved concrete slot layer into `ErasedIr` inside `arena`.
pub fn compile_layer_to_ir(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
    layer_idx: Option<usize>,
    arena: &mut IrArena,
) -> Result<Option<IrId>, ObjError> {
    compile_layer_to_ir_with_ind_cache(obj, base_env, path, layer_idx, arena, None)
}

/// Compile one resolved concrete slot layer into `ErasedIr`, optionally populating `ind_cache_out`
/// with any newly verified `InductiveDecl`s so callers reuse them across slots in `O(1)`.
pub fn compile_layer_to_ir_with_ind_cache(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
    layer_idx: Option<usize>,
    arena: &mut IrArena,
    ind_cache_out: Option<&mut Env>,
) -> Result<Option<IrId>, ObjError> {
    let Some(ResolvedSlot::Term { layers, .. }) = obj.slots.get(path) else {
        return Ok(None);
    };
    let idx = layer_idx.unwrap_or_else(|| layers.len().saturating_sub(1));
    let Some(layer) = layers.get(idx) else {
        return Ok(None);
    };
    if crate::infer::is_type_alias_contract(&layer.contract) {
        return Ok(Some(IrId::ERASED));
    }
    let (env, term, contract, layer_u32) = build_layer_kernel_env(obj, base_env, path, Some(idx))?;
    if let Some(out) = ind_cache_out
        && env.iter_inductives().count() > base_env.iter_inductives().count()
    {
        *out = env.clone();
    }
    if let Ok(Term::Sort(s)) = glam_kernel::infer_closed(&env, &contract)
        .and_then(|st| whnf(&env, &st, glam_kernel::DEFAULT_WHNF_FUEL))
        && s.is_prop()
    {
        return Ok(Some(IrId::ERASED));
    }
    let sorts =
        check_with_sorts(&env, &term, &contract).map_err(|err| ObjError::KernelCheckFailed {
            slot: path.clone(),
            err,
        })?;
    let root = lower_term_to_ir_at_layer(&env, &term, &sorts, arena, Some(layer_u32))?;
    Ok(Some(root))
}

/// Compile the top layer of one resolved concrete slot `path` into `ErasedIr` inside `arena`.
pub fn compile_slot_to_ir(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
    arena: &mut IrArena,
) -> Result<Option<IrId>, ObjError> {
    compile_layer_to_ir(obj, base_env, path, None, arena)
}

/// Authoritative per-layer `KernelSortTable` for `glam-verify/src/lean_export.rs` (Phase I1).
pub fn layer_sort_table(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
    layer_idx: Option<usize>,
) -> Result<(Term, KernelSortTable), ObjError> {
    let (env, term, contract, _) = build_layer_kernel_env(obj, base_env, path, layer_idx)?;
    let sorts =
        check_with_sorts(&env, &term, &contract).map_err(|err| ObjError::KernelCheckFailed {
            slot: path.clone(),
            err,
        })?;
    Ok((term, sorts))
}

/// Authoritative top-layer `KernelSortTable` for `glam-verify/src/lean_export.rs` (Phase I1).
pub fn slot_sort_table(
    obj: &ResolvedObject,
    base_env: &Env,
    path: &SlotPath,
) -> Result<(Term, KernelSortTable), ObjError> {
    layer_sort_table(obj, base_env, path, None)
}

/// Compile all concrete term slots of `obj` into a single shared `IrArena` (useful for
/// inspection, testing, and whole-module compilation).
pub fn compile_object_to_ir(
    obj: &ResolvedObject,
    base_env: &Env,
) -> Result<(IrArena, BTreeMap<SlotPath, IrId>), ObjError> {
    let mut arena = IrArena::new();
    let mut roots = BTreeMap::new();
    let mut ind_cache = base_env.clone();
    for path in obj.slots.keys() {
        ind_cache.remove(&GlobalKey::slot(path.env_symbol()));
    }
    for path in obj.slots.keys() {
        let mut new_inds = Env::new();
        if let Some(root) = compile_layer_to_ir_with_ind_cache(
            obj,
            &ind_cache,
            path,
            None,
            &mut arena,
            Some(&mut new_inds),
        )? {
            ind_cache
                .merge_inductives_from(&new_inds)
                .map_err(|(name, err)| ObjError::KernelCheckFailed {
                    slot: SlotPath::from_dotted(&name),
                    err,
                })?;
            roots.insert(path.clone(), root);
        }
    }
    Ok((arena, roots))
}

/// Statistics collected during and after Phase T4 assembly-time `ErasedIr` specialization.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecializeStats {
    pub folded_prims: usize,
    pub algebraic_simplifications: usize,
    pub eliminated_matches: usize,
    pub eliminated_ifs: usize,
    pub eliminated_let_pairs: usize,
    pub unfolded_recs: usize,
    pub unfolded_lams: usize,
    pub residual_nodes: usize,
    pub residual_matches: usize,
    pub residual_recs: usize,
    pub residual_ctors: usize,
    pub residual_static_ctors: usize,
    pub residual_prims: usize,
    pub residual_ifs: usize,
    pub residual_slots: usize,
}

/// Default unfolding fuel for `specialize_ir`.
pub const DEFAULT_SPECIALIZE_FUEL: usize = 4_096;
const MAX_SPECIALIZE_DEPTH: usize = 64;
const MAX_RESIDUALIZE_DEPTH: usize = 96;
/// Cap cumulative `SpecVal` environment copy/capture work in `Specializer` (`R1H-HC-06`).
const MAX_SPECIALIZE_ENV_WORK: usize = 2_000_000;
const MAX_SPECIALIZE_ARENA_GROWTH: usize = 65_536;

/// Static compile-time binding value (uses absolute residual de Bruijn **levels** so
/// captured closure environments never need shifting when entering inner binders!).
#[derive(Clone, Debug)]
enum SpecVal {
    /// Closed constant `IrId` (`Erased`, `Unit`, `Bool`, `Int`, `StaticRef`).
    Const(IrId),
    /// Residual runtime variable bound at absolute de Bruijn level `level` (`0` = outermost).
    ResidualVar { level: u32, own: IrOwn },
    /// Statically known constructor with atomic non-`Move` fields.
    KnownCtor {
        data: u32,
        ctor_idx: u16,
        fields: Vec<SpecVal>,
    },
    /// Statically known pair with atomic non-`Move` halves.
    KnownPair(Box<SpecVal>, Box<SpecVal>),
    /// Statically known `Lam` or `Rec` closure with `Arc`-shared captured env & partial args.
    /// `has_move` and `depth` are precomputed at construction so `clone()`, `contains_move()`,
    /// and nesting-depth checks are all strictly `O(1)` (`R1V-S2-03`/`11`, `R2V-S2-05`).
    Closure {
        node: IrId,
        env: Arc<[SpecVal]>,
        applied: Arc<[SpecVal]>,
        has_move: bool,
        depth: u8,
    },
}

const MAX_SPEC_CLOSURE_DEPTH: u8 = 32;

impl SpecVal {
    #[inline]
    fn closure(node: IrId, env: Arc<[SpecVal]>, applied: Arc<[SpecVal]>) -> Self {
        let has_move =
            env.iter().any(Self::contains_move) || applied.iter().any(Self::contains_move);
        let depth = env
            .iter()
            .chain(applied.iter())
            .map(Self::closure_depth)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        Self::Closure {
            node,
            env,
            applied,
            has_move,
            depth,
        }
    }

    #[inline]
    fn closure_depth(&self) -> u8 {
        match self {
            Self::Closure { depth, .. } => *depth,
            _ => 0,
        }
    }

    /// `O(1)` linear/move containment check (`R1V-S2-03`/`11`): `KnownCtor` and `KnownPair`
    /// never hold `Move` bindings, and `Closure` caches `has_move` across `Arc`-shared envs.
    #[inline]
    fn contains_move(&self) -> bool {
        match self {
            Self::Const(_) | Self::KnownCtor { .. } | Self::KnownPair(_, _) => false,
            Self::ResidualVar { own, .. } => *own == IrOwn::Move,
            Self::Closure { has_move, .. } => *has_move,
        }
    }
}

impl Drop for SpecVal {
    fn drop(&mut self) {
        let mut stack: Vec<SpecVal> = Vec::new();
        let drain_into = |v: &mut SpecVal, stack: &mut Vec<SpecVal>| match v {
            SpecVal::KnownCtor { fields, .. } => stack.extend(std::mem::take(fields)),
            SpecVal::KnownPair(a, b) => {
                stack.push(std::mem::replace(a.as_mut(), SpecVal::Const(IrId::ERASED)));
                stack.push(std::mem::replace(b.as_mut(), SpecVal::Const(IrId::ERASED)));
            }
            SpecVal::Closure { env, applied, .. } => {
                let mut old_env = std::mem::replace(env, Arc::from([]));
                if let Some(slice) = Arc::get_mut(&mut old_env) {
                    for item in slice.iter_mut() {
                        stack.push(std::mem::replace(item, SpecVal::Const(IrId::ERASED)));
                    }
                }
                let mut old_app = std::mem::replace(applied, Arc::from([]));
                if let Some(slice) = Arc::get_mut(&mut old_app) {
                    for item in slice.iter_mut() {
                        stack.push(std::mem::replace(item, SpecVal::Const(IrId::ERASED)));
                    }
                }
            }
            SpecVal::Const(_) | SpecVal::ResidualVar { .. } => {}
        };
        drain_into(self, &mut stack);
        while let Some(mut next) = stack.pop() {
            drain_into(&mut next, &mut stack);
        }
    }
}

/// Count occurrences of runtime de Bruijn index `target_db` in `root`, capping at `2`
/// (and returning `2` conservatively if traversal exceeds `256` steps) (`R1V-S2-11`).
fn count_ir_var_uses(arena: &IrArena, root: IrId, target_db: u32) -> usize {
    let mut stack: Vec<(IrId, u32)> = vec![(root, target_db)];
    let mut count = 0usize;
    let mut steps = 0usize;
    while let Some((id, target)) = stack.pop() {
        steps += 1;
        if steps > 256 {
            return 2;
        }
        match arena.node(id) {
            IrNode::Erased
            | IrNode::Unreachable
            | IrNode::StaticRef(_)
            | IrNode::Slot(_)
            | IrNode::Layer { .. }
            | IrNode::Builtin(_)
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::Int(_, _) => {}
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
                for arm in arena.arm_slice(arms) {
                    let live = arena
                        .own_slice(arm.field_owns)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    stack.push((arm.body, target + live));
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
            IrNode::Lazy { body } | IrNode::Force(body) => {
                stack.push((body, target));
            }
            IrNode::TryAlt { primary, fallback } => {
                stack.push((primary, target));
                stack.push((fallback, target));
            }
            IrNode::ParState { .. } => return 2,
        }
    }
    count
}

/// Result of specializing one `IrId` at current residual `depth`.
#[derive(Clone, Debug)]
struct SpecOut {
    /// Residual `IrId` valid at current `depth` (always usable directly in residual AST!).
    ir: IrId,
    /// Optional atomic static knowledge about `ir`.
    known: Option<SpecVal>,
}

impl SpecOut {
    #[inline]
    fn runtime(ir: IrId) -> Self {
        Self { ir, known: None }
    }

    #[inline]
    fn constant(ir: IrId) -> Self {
        Self {
            ir,
            known: Some(SpecVal::Const(ir)),
        }
    }
}

struct Specializer<'a> {
    arena: &'a mut IrArena,
    slot_roots: HashMap<u32, IrId>,
    substructural_data: HashSet<u32>,
    slot_const_cache: HashMap<u32, Option<IrId>>,
    resolving_slots: HashSet<u32>,
    fuel: usize,
    soft_arena_nodes: usize,
    max_arena_nodes: usize,
    env_work_budget: usize,
    stats: SpecializeStats,
}

impl<'a> Specializer<'a> {
    fn new(
        arena: &'a mut IrArena,
        slots: &BTreeMap<SlotPath, IrId>,
        substructural_names: &HashSet<String>,
        fuel: usize,
    ) -> Result<Self, ObjError> {
        let mut slot_roots = HashMap::with_capacity(slots.len());
        for (sp, &root) in slots {
            let sym = arena.intern_str(&sp.env_symbol())?;
            slot_roots.insert(sym, root);
        }
        let mut substructural_data = HashSet::with_capacity(substructural_names.len());
        for name in substructural_names {
            let sym = arena.intern_str(name)?;
            substructural_data.insert(sym);
        }
        let start_nodes = arena.nodes.len();
        Ok(Self {
            arena,
            slot_roots,
            substructural_data,
            slot_const_cache: HashMap::new(),
            resolving_slots: HashSet::new(),
            fuel,
            soft_arena_nodes: start_nodes.saturating_add(MAX_SPECIALIZE_ARENA_GROWTH / 2),
            max_arena_nodes: start_nodes.saturating_add(MAX_SPECIALIZE_ARENA_GROWTH),
            env_work_budget: MAX_SPECIALIZE_ENV_WORK,
            stats: SpecializeStats::default(),
        })
    }

    #[inline]
    fn charge_env_work(&mut self, cost: usize) -> Result<(), ObjError> {
        let c = cost.max(1);
        if self.env_work_budget < c {
            return Err(ObjError::ResourceLimitExceeded(
                "specialize_ir environment capture/copy budget exceeded".into(),
            ));
        }
        self.env_work_budget -= c;
        Ok(())
    }

    #[inline]
    fn clone_env(&mut self, env: &[SpecVal]) -> Result<Vec<SpecVal>, ObjError> {
        self.charge_env_work(env.len())?;
        Ok(env.to_vec())
    }

    #[inline]
    fn check_arena_budget(&mut self) -> Result<(), ObjError> {
        let n = self.arena.nodes.len();
        if n >= self.soft_arena_nodes {
            self.fuel = 0;
        }
        if n > self.max_arena_nodes {
            return Err(ObjError::ResourceLimitExceeded(format!(
                "specialize_ir arena exceeded limit ({n} > {})",
                self.max_arena_nodes
            )));
        }
        Ok(())
    }

    /// Pure non-unfolding residualization (`R1V-S2-01`): strictly substitutes `env` into `id`
    /// at residual `depth` with zero beta/rec unfolding so depth cutoffs NEVER leak stale de Bruijn
    /// indices or drop partial closure environments/arguments!
    #[inline(never)]
    fn residualize_val(
        &mut self,
        v: &SpecVal,
        depth: u32,
        res_depth: usize,
    ) -> Result<IrId, ObjError> {
        self.check_arena_budget()?;
        if res_depth >= MAX_RESIDUALIZE_DEPTH {
            return Err(ObjError::ResourceLimitExceeded(
                "specialize_ir residualize_val depth limit exceeded".into(),
            ));
        }
        match v {
            SpecVal::Const(id) => Ok(*id),
            SpecVal::ResidualVar { level, .. } => {
                let db = depth.checked_sub(level + 1).ok_or_else(|| {
                    ObjError::ResourceLimitExceeded("specializer de Bruijn level underflow".into())
                })?;
                self.arena.push_node(IrNode::Var(db))
            }
            SpecVal::KnownCtor {
                data,
                ctor_idx,
                fields,
            } => {
                let mut fids = Vec::with_capacity(fields.len());
                let mut all_const = !self.substructural_data.contains(data);
                for f in fields {
                    let fid = self.residualize_val(f, depth, res_depth + 1)?;
                    if !self.arena.is_closed_const(fid) {
                        all_const = false;
                    }
                    fids.push(fid);
                }
                if all_const {
                    self.arena.intern_static_ctor(*data, *ctor_idx, fids)
                } else {
                    let range = self.arena.push_ids(&fids)?;
                    self.arena.push_node(IrNode::Ctor {
                        data: *data,
                        ctor_idx: *ctor_idx,
                        fields: range,
                    })
                }
            }
            SpecVal::KnownPair(a, b) => {
                let fa = self.residualize_val(a, depth, res_depth + 1)?;
                let fb = self.residualize_val(b, depth, res_depth + 1)?;
                if self.arena.is_closed_const(fa) && self.arena.is_closed_const(fb) {
                    self.arena.intern_static_pair(fa, fb)
                } else {
                    self.arena.push_node(IrNode::Pair { fst: fa, snd: fb })
                }
            }
            SpecVal::Closure {
                node, env, applied, ..
            } => self.residualize_closure(*node, env, applied, depth, res_depth + 1),
        }
    }

    #[inline(never)]
    fn residualize_closure(
        &mut self,
        node: IrId,
        captured: &[SpecVal],
        applied: &[SpecVal],
        depth: u32,
        res_depth: usize,
    ) -> Result<IrId, ObjError> {
        self.check_arena_budget()?;
        if res_depth >= MAX_RESIDUALIZE_DEPTH {
            return Err(ObjError::ResourceLimitExceeded(
                "specialize_ir residualize_closure depth limit exceeded".into(),
            ));
        }
        let base = match self.arena.node(node) {
            IrNode::Lam { params, body } => {
                let owns: Vec<IrOwn> = self.arena.own_slice(params).to_vec();
                self.charge_env_work(captured.len().saturating_add(applied.len()))?;
                let mut inner_env = captured.to_vec();
                let mut cur_depth = depth;
                for &o in &owns {
                    if o != IrOwn::Erased {
                        inner_env.push(SpecVal::ResidualVar {
                            level: cur_depth,
                            own: o,
                        });
                        cur_depth += 1;
                    }
                }
                let body_ir = self.residualize_expr(body, &inner_env, cur_depth, res_depth + 1)?;
                let prange = self.arena.push_owns(&owns)?;
                self.arena.push_node(IrNode::Lam {
                    params: prange,
                    body: body_ir,
                })?
            }
            IrNode::Rec { params, body } => {
                let owns: Vec<IrOwn> = self.arena.own_slice(params).to_vec();
                self.charge_env_work(captured.len().saturating_add(applied.len()))?;
                let mut inner_env = captured.to_vec();
                let mut cur_depth = depth;
                inner_env.push(SpecVal::ResidualVar {
                    level: cur_depth,
                    own: IrOwn::Copy,
                });
                cur_depth += 1;
                for &o in &owns {
                    if o != IrOwn::Erased {
                        inner_env.push(SpecVal::ResidualVar {
                            level: cur_depth,
                            own: o,
                        });
                        cur_depth += 1;
                    }
                }
                let body_ir = self.residualize_expr(body, &inner_env, cur_depth, res_depth + 1)?;
                let prange = self.arena.push_owns(&owns)?;
                self.arena.push_node(IrNode::Rec {
                    params: prange,
                    body: body_ir,
                })?
            }
            _ => self.residualize_expr(node, captured, depth, res_depth + 1)?,
        };
        if applied.is_empty() {
            return Ok(base);
        }
        let mut a_ids = Vec::with_capacity(applied.len());
        for av in applied {
            a_ids.push(self.residualize_val(av, depth, res_depth + 1)?);
        }
        let arange = self.arena.push_ids(&a_ids)?;
        self.arena.push_node(IrNode::App {
            fun: base,
            args: arange,
            is_tail: false,
        })
    }

    #[inline(never)]
    fn residualize_expr(
        &mut self,
        id: IrId,
        env: &[SpecVal],
        depth: u32,
        res_depth: usize,
    ) -> Result<IrId, ObjError> {
        self.check_arena_budget()?;
        if res_depth >= MAX_RESIDUALIZE_DEPTH {
            return Err(ObjError::ResourceLimitExceeded(
                "specialize_ir residualize_expr depth limit exceeded".into(),
            ));
        }
        // Peel `Let` spines iteratively so deep chains never blow the Rust stack.
        if matches!(self.arena.node(id), IrNode::Let { .. }) {
            let mut frames: Vec<(IrOwn, IrId)> = Vec::new();
            let mut cur_env = self.clone_env(env)?;
            let mut cur_depth = depth;
            let mut cur = id;
            while let IrNode::Let { own, val, body } = self.arena.node(cur) {
                let lval = self.residualize_expr(val, &cur_env, cur_depth, res_depth + 1)?;
                frames.push((own, lval));
                cur_env.push(SpecVal::ResidualVar {
                    level: cur_depth,
                    own,
                });
                cur_depth += 1;
                cur = body;
            }
            let mut acc = self.residualize_expr(cur, &cur_env, cur_depth, res_depth + 1)?;
            for (own, lval) in frames.into_iter().rev() {
                acc = self.arena.push_node(IrNode::Let {
                    own,
                    val: lval,
                    body: acc,
                })?;
            }
            return Ok(acc);
        }
        match self.arena.node(id) {
            IrNode::Erased
            | IrNode::Unreachable
            | IrNode::StaticRef(_)
            | IrNode::Slot(_)
            | IrNode::Layer { .. }
            | IrNode::Builtin(_)
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::Int(_, _) => Ok(id),
            IrNode::Var(idx) => {
                let Some(pos) = env.len().checked_sub((idx as usize) + 1) else {
                    return Ok(id);
                };
                self.residualize_val(&env[pos], depth, res_depth + 1)
            }
            IrNode::Prim { op, args } => {
                let arg_ids: Vec<IrId> = self.arena.id_slice(args).to_vec();
                let mut out = Vec::with_capacity(arg_ids.len());
                for a in arg_ids {
                    out.push(self.residualize_expr(a, env, depth, res_depth + 1)?);
                }
                let r = self.arena.push_ids(&out)?;
                self.arena.push_node(IrNode::Prim { op, args: r })
            }
            IrNode::Lam { .. } | IrNode::Rec { .. } => {
                self.residualize_closure(id, env, &[], depth, res_depth + 1)
            }
            IrNode::App { fun, args, is_tail } => {
                let nf = self.residualize_expr(fun, env, depth, res_depth + 1)?;
                let arg_ids: Vec<IrId> = self.arena.id_slice(args).to_vec();
                let mut out = Vec::with_capacity(arg_ids.len());
                for a in arg_ids {
                    out.push(self.residualize_expr(a, env, depth, res_depth + 1)?);
                }
                let r = self.arena.push_ids(&out)?;
                self.arena.push_node(IrNode::App {
                    fun: nf,
                    args: r,
                    is_tail,
                })
            }
            IrNode::Let { .. } => unreachable!("handled iteratively above"),
            IrNode::Pair { fst, snd } => {
                let nf = self.residualize_expr(fst, env, depth, res_depth + 1)?;
                let ns = self.residualize_expr(snd, env, depth, res_depth + 1)?;
                self.arena.push_node(IrNode::Pair { fst: nf, snd: ns })
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                let ns = self.residualize_expr(scrut, env, depth, res_depth + 1)?;
                let mut next_env = self.clone_env(env)?;
                let mut cur_depth = depth;
                if own1 != IrOwn::Erased {
                    next_env.push(SpecVal::ResidualVar {
                        level: cur_depth,
                        own: own1,
                    });
                    cur_depth += 1;
                }
                if own2 != IrOwn::Erased {
                    next_env.push(SpecVal::ResidualVar {
                        level: cur_depth,
                        own: own2,
                    });
                    cur_depth += 1;
                }
                let nb = self.residualize_expr(body, &next_env, cur_depth, res_depth + 1)?;
                self.arena.push_node(IrNode::LetPair {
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
                let fids: Vec<IrId> = self.arena.id_slice(fields).to_vec();
                let mut out = Vec::with_capacity(fids.len());
                for f in fids {
                    out.push(self.residualize_expr(f, env, depth, res_depth + 1)?);
                }
                let r = self.arena.push_ids(&out)?;
                self.arena.push_node(IrNode::Ctor {
                    data,
                    ctor_idx,
                    fields: r,
                })
            }
            IrNode::Match { scrut, arms } => {
                let ns = self.residualize_expr(scrut, env, depth, res_depth + 1)?;
                let arm_list: Vec<IrArm> = self.arena.arm_slice(arms).to_vec();
                let mut out = Vec::with_capacity(arm_list.len());
                for a in arm_list {
                    let fowns: Vec<IrOwn> = self.arena.own_slice(a.field_owns).to_vec();
                    let mut next_env = self.clone_env(env)?;
                    let mut cur_depth = depth;
                    for &o in &fowns {
                        if o != IrOwn::Erased {
                            next_env.push(SpecVal::ResidualVar {
                                level: cur_depth,
                                own: o,
                            });
                            cur_depth += 1;
                        }
                    }
                    let nb = self.residualize_expr(a.body, &next_env, cur_depth, res_depth + 1)?;
                    out.push(IrArm {
                        ctor_idx: a.ctor_idx,
                        field_owns: a.field_owns,
                        body: nb,
                    });
                }
                let r = self.arena.push_arms(&out)?;
                self.arena.push_node(IrNode::Match { scrut: ns, arms: r })
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                let nc = self.residualize_expr(cond, env, depth, res_depth + 1)?;
                let nt = self.residualize_expr(then_br, env, depth, res_depth + 1)?;
                let ne = self.residualize_expr(else_br, env, depth, res_depth + 1)?;
                self.arena.push_node(IrNode::If {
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
                let nt = self.residualize_expr(target, env, depth, res_depth + 1)?;
                let no = if obs_erased {
                    IrId::ERASED
                } else {
                    let mut obs_env = self.clone_env(env)?;
                    obs_env.push(SpecVal::ResidualVar {
                        level: depth,
                        own: IrOwn::Borrow,
                    });
                    self.residualize_expr(obs, &obs_env, depth + 1, res_depth + 1)?
                };
                let mut cont_env = self.clone_env(env)?;
                cont_env.push(SpecVal::ResidualVar {
                    level: depth,
                    own: target_own,
                });
                let cont_depth = if obs_erased {
                    depth + 1
                } else {
                    cont_env.push(SpecVal::ResidualVar {
                        level: depth + 1,
                        own: obs_own,
                    });
                    depth + 2
                };
                let nc = self.residualize_expr(cont, &cont_env, cont_depth, res_depth + 1)?;
                self.arena.push_node(IrNode::Borrow {
                    target: nt,
                    obs: no,
                    cont: nc,
                    target_own,
                    obs_own,
                    obs_erased,
                })
            }
            IrNode::Lazy { body } => {
                let nb = self.residualize_expr(body, env, depth, res_depth + 1)?;
                self.arena.push_node(IrNode::Lazy { body: nb })
            }
            IrNode::Force(inner) => {
                let ni = self.residualize_expr(inner, env, depth, res_depth + 1)?;
                self.arena.push_node(IrNode::Force(ni))
            }
            IrNode::TryAlt { primary, fallback } => {
                let np = self.residualize_expr(primary, env, depth, res_depth + 1)?;
                let nf = self.residualize_expr(fallback, env, depth, res_depth + 1)?;
                self.arena.push_node(IrNode::TryAlt {
                    primary: np,
                    fallback: nf,
                })
            }
            IrNode::ParState { plan } => {
                if env.is_empty() && depth == 0 {
                    self.arena.push_node(IrNode::ParState { plan })
                } else {
                    Err(ObjError::ResourceLimitExceeded(
                        "unexpected ParState inside non-empty specializer env".into(),
                    ))
                }
            }
        }
    }

    #[inline]
    fn emit_val(&mut self, v: &SpecVal, depth: u32, spec_depth: usize) -> Result<IrId, ObjError> {
        self.check_arena_budget()?;
        match v {
            SpecVal::Const(id) => Ok(*id),
            SpecVal::ResidualVar { level, .. } => {
                let db = depth.checked_sub(level + 1).ok_or_else(|| {
                    ObjError::ResourceLimitExceeded("specializer de Bruijn level underflow".into())
                })?;
                self.arena.push_node(IrNode::Var(db))
            }
            SpecVal::KnownCtor {
                data,
                ctor_idx,
                fields,
            } => {
                let mut fids = Vec::with_capacity(fields.len());
                let mut all_const = !self.substructural_data.contains(data);
                for f in fields {
                    let fid = self.emit_val(f, depth, spec_depth)?;
                    if !self.arena.is_closed_const(fid) {
                        all_const = false;
                    }
                    fids.push(fid);
                }
                if all_const {
                    self.arena.intern_static_ctor(*data, *ctor_idx, fids)
                } else {
                    let range = self.arena.push_ids(&fids)?;
                    self.arena.push_node(IrNode::Ctor {
                        data: *data,
                        ctor_idx: *ctor_idx,
                        fields: range,
                    })
                }
            }
            SpecVal::KnownPair(a, b) => {
                let fa = self.emit_val(a, depth, spec_depth)?;
                let fb = self.emit_val(b, depth, spec_depth)?;
                if self.arena.is_closed_const(fa) && self.arena.is_closed_const(fb) {
                    self.arena.intern_static_pair(fa, fb)
                } else {
                    self.arena.push_node(IrNode::Pair { fst: fa, snd: fb })
                }
            }
            SpecVal::Closure {
                node, env, applied, ..
            } => self.materialize_closure(*node, env, applied, depth, spec_depth),
        }
    }

    #[inline(never)]
    fn materialize_closure(
        &mut self,
        node: IrId,
        captured: &[SpecVal],
        applied: &[SpecVal],
        depth: u32,
        spec_depth: usize,
    ) -> Result<IrId, ObjError> {
        self.check_arena_budget()?;
        if spec_depth >= MAX_SPECIALIZE_DEPTH {
            return self.residualize_closure(node, captured, applied, depth, 0);
        }
        match self.arena.node(node) {
            IrNode::Lam { params, body } => {
                let owns: Vec<IrOwn> = self.arena.own_slice(params).to_vec();
                let rem_owns = if applied.len() < owns.len() {
                    &owns[applied.len()..]
                } else {
                    &[]
                };
                self.charge_env_work(captured.len().saturating_add(applied.len()))?;
                let mut inner_env = captured.to_vec();
                for (&o, av) in owns.iter().zip(applied.iter()) {
                    if o != IrOwn::Erased {
                        inner_env.push(av.clone());
                    }
                }
                let mut cur_depth = depth;
                for &o in rem_owns {
                    if o != IrOwn::Erased {
                        inner_env.push(SpecVal::ResidualVar {
                            level: cur_depth,
                            own: o,
                        });
                        cur_depth += 1;
                    }
                }
                let body_out = self.spec(body, &inner_env, cur_depth, true, spec_depth + 1)?;
                let body_ir = self.finalize_out(body_out, cur_depth, spec_depth + 1)?;
                if rem_owns.is_empty() {
                    return Ok(body_ir);
                }
                let prange = self.arena.push_owns(rem_owns)?;
                self.arena.push_node(IrNode::Lam {
                    params: prange,
                    body: body_ir,
                })
            }
            IrNode::Rec { params, body } if applied.is_empty() => {
                let owns: Vec<IrOwn> = self.arena.own_slice(params).to_vec();
                self.charge_env_work(captured.len())?;
                let mut inner_env = captured.to_vec();
                // Bind `self_rec` as a residual var (prevents infinite self-materialization!).
                let mut cur_depth = depth;
                inner_env.push(SpecVal::ResidualVar {
                    level: cur_depth,
                    own: IrOwn::Copy,
                });
                cur_depth += 1;
                for &o in &owns {
                    if o != IrOwn::Erased {
                        inner_env.push(SpecVal::ResidualVar {
                            level: cur_depth,
                            own: o,
                        });
                        cur_depth += 1;
                    }
                }
                let body_out = self.spec(body, &inner_env, cur_depth, true, spec_depth + 1)?;
                let body_ir = self.finalize_out(body_out, cur_depth, spec_depth + 1)?;
                let prange = self.arena.push_owns(&owns)?;
                self.arena.push_node(IrNode::Rec {
                    params: prange,
                    body: body_ir,
                })
            }
            IrNode::Rec { .. } => {
                // Partially applied `Rec`: emit residual `App(rec, applied)`.
                let base_rec =
                    self.materialize_closure(node, captured, &[], depth, spec_depth + 1)?;
                let mut a_ids = Vec::with_capacity(applied.len());
                for av in applied {
                    a_ids.push(self.emit_val(av, depth, spec_depth + 1)?);
                }
                let arange = self.arena.push_ids(&a_ids)?;
                self.arena.push_node(IrNode::App {
                    fun: base_rec,
                    args: arange,
                    is_tail: false,
                })
            }
            _ => self.residualize_closure(node, captured, applied, depth, 0),
        }
    }

    /// Ensure any escaping `KnownVal::Closure` is materialized into its specialized `Lam`/`Rec`.
    fn finalize_out(
        &mut self,
        out: SpecOut,
        depth: u32,
        spec_depth: usize,
    ) -> Result<IrId, ObjError> {
        if let Some(SpecVal::Closure {
            node,
            ref env,
            ref applied,
            ..
        }) = out.known
        {
            // Preserve untouched top-level `Slot` references when `applied` and `env` are empty
            // and `out.ir` is already `IrNode::Slot(_)`.
            if env.is_empty()
                && applied.is_empty()
                && matches!(self.arena.node(out.ir), IrNode::Slot(_))
            {
                return Ok(out.ir);
            }
            let env = Arc::clone(env);
            let applied = Arc::clone(applied);
            return self.materialize_closure(node, &env, &applied, depth, spec_depth);
        }
        Ok(out.ir)
    }

    /// True iff `v` has a statically known constructor tag (safe structural argument for `Rec`).
    fn is_known_ctor(&self, v: &SpecVal) -> bool {
        match v {
            SpecVal::KnownCtor { .. } => true,
            SpecVal::Const(cid) => {
                matches!(
                    self.arena.node(*cid),
                    IrNode::StaticRef(sid)
                        if matches!(self.arena.statics[sid as usize], IrStatic::Ctor { .. })
                )
            }
            _ => false,
        }
    }

    fn ir_const_to_term(&self, id: IrId) -> Option<Term> {
        match self.arena.node(id) {
            IrNode::Unit => Some(Term::UnitVal),
            IrNode::Bool(b) => Some(Term::BoolVal(b)),
            IrNode::Int(k, v) => Some(Term::IntVal(k, v)),
            IrNode::StaticRef(sid) => match &self.arena.statics[sid as usize] {
                IrStatic::Str(s) => Some(Term::StrVal(s.to_string())),
                IrStatic::Bytes(b) => Some(Term::BytesVal(b.to_vec())),
                _ => None,
            },
            _ => None,
        }
    }

    fn term_const_to_ir(&mut self, t: &Term) -> Result<Option<IrId>, ObjError> {
        match t {
            Term::UnitVal => Ok(Some(self.arena.push_node(IrNode::Unit)?)),
            Term::BoolVal(b) => Ok(Some(self.arena.push_node(IrNode::Bool(*b))?)),
            Term::IntVal(k, v) => Ok(Some(
                self.arena.push_node(IrNode::Int(*k, k.normalize(*v)))?,
            )),
            Term::StrVal(s) => Ok(Some(self.arena.intern_static_str(s)?)),
            Term::BytesVal(b) => Ok(Some(self.arena.intern_static_bytes(b)?)),
            Term::Pair { fst, snd, .. } => {
                let Some(lf) = self.term_const_to_ir(fst)? else {
                    return Ok(None);
                };
                let Some(ls) = self.term_const_to_ir(snd)? else {
                    return Ok(None);
                };
                Ok(Some(self.arena.intern_static_pair(lf, ls)?))
            }
            _ => Ok(None),
        }
    }

    fn try_fold_prim(&mut self, op: PrimOp, args: &[SpecOut]) -> Result<Option<SpecOut>, ObjError> {
        // 1. Full constant folding via authoritative `PrimOp::eval_const` (`0` duplicated semantics!).
        let mut const_terms = Vec::with_capacity(args.len() + 1);
        let mut all_const = true;
        for a in args {
            let Some(SpecVal::Const(cid)) = a.known else {
                all_const = false;
                break;
            };
            let Some(t) = self.ir_const_to_term(cid) else {
                all_const = false;
                break;
            };
            const_terms.push(t);
        }
        if all_const {
            // Respect `MAX_WHNF_CONCAT_BYTES` cap on string/bytes concatenation during folding.
            let too_big = match (op, const_terms.as_slice()) {
                (PrimOp::StrConcat, [Term::StrVal(a), Term::StrVal(b)]) => {
                    a.len().saturating_add(b.len()) > glam_kernel::MAX_WHNF_CONCAT_BYTES
                }
                (PrimOp::BytesConcat, [Term::BytesVal(a), Term::BytesVal(b)]) => {
                    a.len().saturating_add(b.len()) > glam_kernel::MAX_WHNF_CONCAT_BYTES
                }
                (PrimOp::BytesPushLe(k), [Term::BytesVal(b), _]) => {
                    b.len().saturating_add(k.byte_len()) > glam_kernel::MAX_WHNF_CONCAT_BYTES
                }
                _ => false,
            };
            if !too_big {
                if matches!(op, PrimOp::IntExact(_, _)) && const_terms.len() == 2 {
                    const_terms.push(Term::UnitVal);
                }
                if let Some(res) = op.eval_const(&const_terms)
                    && let Some(rid) = self.term_const_to_ir(&res)?
                {
                    self.stats.folded_prims += 1;
                    return Ok(Some(SpecOut::constant(rid)));
                }
            }
        }

        // 2. Sound algebraic identities on pure non-trapping ops (never drop effectful/trapping args!).
        let is_pure_atom = |a: &SpecOut| {
            matches!(
                self.arena.node(a.ir),
                IrNode::Var(_) | IrNode::Int(_, _) | IrNode::Bool(_) | IrNode::Unit
            )
        };
        let as_int = |a: &SpecOut| -> Option<(IntKind, u64)> {
            match a.known {
                Some(SpecVal::Const(cid)) => match self.arena.node(cid) {
                    IrNode::Int(k, v) => Some((k, v)),
                    _ => None,
                },
                _ => None,
            }
        };
        let as_bool = |a: &SpecOut| -> Option<bool> {
            match a.known {
                Some(SpecVal::Const(cid)) => match self.arena.node(cid) {
                    IrNode::Bool(b) => Some(b),
                    _ => None,
                },
                _ => None,
            }
        };
        match (op, args) {
            (PrimOp::IntAddWrap(k), [a, b]) => {
                if as_int(b) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
                if as_int(a) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(b.clone()));
                }
            }
            (PrimOp::IntSubWrap(k), [a, b]) => {
                if as_int(b) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
            }
            (PrimOp::IntMulWrap(k), [a, b]) => {
                if as_int(b) == Some((k, 1)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
                if as_int(a) == Some((k, 1)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(b.clone()));
                }
                if (as_int(b) == Some((k, 0)) && is_pure_atom(a))
                    || (as_int(a) == Some((k, 0)) && is_pure_atom(b))
                {
                    let z = self.arena.push_node(IrNode::Int(k, 0))?;
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(SpecOut::constant(z)));
                }
            }
            (PrimOp::IntOr(k) | PrimOp::IntXor(k), [a, b]) => {
                if as_int(b) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
                if as_int(a) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(b.clone()));
                }
            }
            (PrimOp::IntShl(k) | PrimOp::IntShr(k), [a, b]) => {
                if as_int(b) == Some((k, 0)) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
            }
            (PrimOp::BoolAnd, [a, b]) => {
                if as_bool(a) == Some(true) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(b.clone()));
                }
                if as_bool(b) == Some(true) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
            }
            (PrimOp::BoolOr, [a, b]) => {
                if as_bool(a) == Some(false) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(b.clone()));
                }
                if as_bool(b) == Some(false) {
                    self.stats.algebraic_simplifications += 1;
                    return Ok(Some(a.clone()));
                }
            }
            _ => {}
        }
        Ok(None)
    }

    #[inline(never)]
    fn spec(
        &mut self,
        id: IrId,
        env: &[SpecVal],
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        self.check_arena_budget()?;
        if spec_depth >= MAX_SPECIALIZE_DEPTH {
            let rid = self.residualize_expr(id, env, depth, 0)?;
            return Ok(SpecOut::runtime(rid));
        }
        if matches!(self.arena.node(id), IrNode::Let { .. }) {
            return self.spec_let_chain(id, env, depth, in_tail, spec_depth);
        }
        match self.arena.node(id) {
            IrNode::Erased | IrNode::Unit | IrNode::Bool(_) | IrNode::Int(_, _) => {
                Ok(SpecOut::constant(id))
            }
            IrNode::StaticRef(_) => Ok(SpecOut::constant(id)),
            IrNode::Unreachable | IrNode::Layer { .. } | IrNode::Builtin(_) => {
                Ok(SpecOut::runtime(id))
            }
            IrNode::Var(idx) => {
                let Some(pos) = env.len().checked_sub((idx as usize) + 1) else {
                    return Ok(SpecOut::runtime(id));
                };
                let v = env[pos].clone();
                let ir = match &v {
                    SpecVal::Closure { node, .. } => *node,
                    _ => self.emit_val(&v, depth, spec_depth)?,
                };
                Ok(SpecOut { ir, known: Some(v) })
            }
            IrNode::Slot(sym) => self.spec_slot(id, sym, spec_depth),
            IrNode::Prim { op, args } => self.spec_prim(op, args, env, depth, spec_depth),
            IrNode::Lam { .. } | IrNode::Rec { .. } => {
                self.charge_env_work(env.len())?;
                Ok(SpecOut {
                    ir: id,
                    known: Some(SpecVal::closure(id, Arc::from(env), Arc::from([]))),
                })
            }
            IrNode::App { fun, args, .. } => {
                self.spec_app(fun, args, env, depth, in_tail, spec_depth)
            }
            IrNode::Let { .. } => unreachable!("handled iteratively above"),
            IrNode::Pair { .. }
            | IrNode::LetPair { .. }
            | IrNode::Ctor { .. }
            | IrNode::Match { .. } => self.spec_data(id, env, depth, in_tail, spec_depth),
            IrNode::If { .. }
            | IrNode::Borrow { .. }
            | IrNode::Lazy { .. }
            | IrNode::Force(_)
            | IrNode::TryAlt { .. }
            | IrNode::ParState { .. } => self.spec_ctrl(id, env, depth, in_tail, spec_depth),
        }
    }

    #[inline(never)]
    fn spec_let_chain(
        &mut self,
        id: IrId,
        env: &[SpecVal],
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        let mut frames: Vec<(IrOwn, IrId)> = Vec::new();
        let mut cur_env = self.clone_env(env)?;
        let mut cur_depth = depth;
        let mut cur = id;
        while let IrNode::Let { own, val, body } = self.arena.node(cur) {
            self.check_arena_budget()?;
            let v_out = self.spec(val, &cur_env, cur_depth, false, spec_depth + 1)?;
            let inline_val = if own == IrOwn::Move {
                None
            } else {
                match &v_out.known {
                    Some(SpecVal::Const(_)) => v_out.known.clone(),
                    Some(v @ SpecVal::Closure { .. }) if !v.contains_move() => Some(v.clone()),
                    Some(SpecVal::ResidualVar { level, own: v_own }) if *v_own != IrOwn::Move => {
                        Some(SpecVal::ResidualVar { level: *level, own })
                    }
                    _ => None,
                }
            };
            if let Some(iv) = inline_val {
                cur_env.push(iv);
            } else {
                let val_ir = self.finalize_out(v_out, cur_depth, spec_depth + 1)?;
                frames.push((own, val_ir));
                cur_env.push(SpecVal::ResidualVar {
                    level: cur_depth,
                    own,
                });
                cur_depth += 1;
            }
            cur = body;
        }
        let b_out = self.spec(cur, &cur_env, cur_depth, in_tail, spec_depth + 1)?;
        if frames.is_empty() {
            return Ok(b_out);
        }
        let mut acc = self.finalize_out(b_out, cur_depth, spec_depth + 1)?;
        for (own, val_ir) in frames.into_iter().rev() {
            acc = self.arena.push_node(IrNode::Let {
                own,
                val: val_ir,
                body: acc,
            })?;
        }
        Ok(SpecOut::runtime(acc))
    }

    #[inline(never)]
    fn spec_slot(&mut self, id: IrId, sym: u32, spec_depth: usize) -> Result<SpecOut, ObjError> {
        let Some(&sroot) = self.slot_roots.get(&sym) else {
            return Ok(SpecOut::runtime(id));
        };
        match self.arena.node(sroot) {
            IrNode::Lam { .. } | IrNode::Rec { .. } => Ok(SpecOut {
                ir: id,
                known: Some(SpecVal::closure(sroot, Arc::from([]), Arc::from([]))),
            }),
            _ => {
                if let Some(&cached) = self.slot_const_cache.get(&sym) {
                    return match cached {
                        Some(cid) => Ok(SpecOut::constant(cid)),
                        None => Ok(SpecOut::runtime(id)),
                    };
                }
                if !self.resolving_slots.insert(sym) {
                    return Ok(SpecOut::runtime(id));
                }
                let sub = self.spec(sroot, &[], 0, true, spec_depth + 1);
                self.resolving_slots.remove(&sym);
                let sub = sub?;
                match sub.known {
                    Some(SpecVal::Const(cid)) => {
                        self.slot_const_cache.insert(sym, Some(cid));
                        Ok(SpecOut::constant(cid))
                    }
                    Some(SpecVal::Closure {
                        node,
                        ref env,
                        ref applied,
                        has_move,
                        depth,
                    }) if env.is_empty() && !has_move => Ok(SpecOut {
                        ir: id,
                        known: Some(SpecVal::Closure {
                            node,
                            env: Arc::clone(env),
                            applied: Arc::clone(applied),
                            has_move,
                            depth,
                        }),
                    }),
                    _ => {
                        self.slot_const_cache.insert(sym, None);
                        Ok(SpecOut::runtime(id))
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn spec_prim(
        &mut self,
        op: PrimOp,
        args: IrRange,
        env: &[SpecVal],
        depth: u32,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        let arg_ids: Vec<IrId> = self.arena.id_slice(args).to_vec();
        let mut spec_args = Vec::with_capacity(arg_ids.len());
        for aid in arg_ids {
            spec_args.push(self.spec(aid, env, depth, false, spec_depth + 1)?);
        }
        if let Some(folded) = self.try_fold_prim(op, &spec_args)? {
            return Ok(folded);
        }
        let mut res_ids = Vec::with_capacity(spec_args.len());
        for s in spec_args {
            res_ids.push(self.finalize_out(s, depth, spec_depth + 1)?);
        }
        let range = self.arena.push_ids(&res_ids)?;
        let rid = self.arena.push_node(IrNode::Prim { op, args: range })?;
        Ok(SpecOut::runtime(rid))
    }

    #[inline(never)]
    fn spec_app(
        &mut self,
        fun: IrId,
        args: IrRange,
        env: &[SpecVal],
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        let arg_ids: Vec<IrId> = self.arena.id_slice(args).to_vec();
        let fun_out = self.spec(fun, env, depth, false, spec_depth + 1)?;
        let mut spec_args = Vec::with_capacity(arg_ids.len());
        for aid in arg_ids {
            spec_args.push(self.spec(aid, env, depth, false, spec_depth + 1)?);
        }
        self.spec_apply(fun_out, spec_args, depth, in_tail, spec_depth)
    }

    #[inline(never)]
    fn spec_data(
        &mut self,
        id: IrId,
        env: &[SpecVal],
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        match self.arena.node(id) {
            IrNode::Pair { fst, snd } => {
                let f_out = self.spec(fst, env, depth, false, spec_depth + 1)?;
                let s_out = self.spec(snd, env, depth, false, spec_depth + 1)?;
                if let (Some(SpecVal::Const(fc)), Some(SpecVal::Const(sc))) =
                    (&f_out.known, &s_out.known)
                {
                    let pid = self.arena.intern_static_pair(*fc, *sc)?;
                    return Ok(SpecOut::constant(pid));
                }
                let f_ir = self.finalize_out(f_out.clone(), depth, spec_depth + 1)?;
                let s_ir = self.finalize_out(s_out.clone(), depth, spec_depth + 1)?;
                let pid = self.arena.push_node(IrNode::Pair {
                    fst: f_ir,
                    snd: s_ir,
                })?;
                let known = match (f_out.known, s_out.known) {
                    (Some(fk), Some(sk))
                        if !fk.contains_move()
                            && !sk.contains_move()
                            && matches!(fk, SpecVal::Const(_) | SpecVal::ResidualVar { .. })
                            && matches!(sk, SpecVal::Const(_) | SpecVal::ResidualVar { .. }) =>
                    {
                        Some(SpecVal::KnownPair(Box::new(fk), Box::new(sk)))
                    }
                    _ => None,
                };
                Ok(SpecOut { ir: pid, known })
            }
            IrNode::LetPair {
                own1,
                own2,
                scrut,
                body,
            } => {
                let sc_out = self.spec(scrut, env, depth, false, spec_depth + 1)?;
                let known_halves = match &sc_out.known {
                    Some(SpecVal::Const(cid)) => match self.arena.node(*cid) {
                        IrNode::StaticRef(sid) => match &self.arena.statics[sid as usize] {
                            IrStatic::Pair { fst, snd } => {
                                Some((SpecVal::Const(*fst), SpecVal::Const(*snd)))
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    Some(SpecVal::KnownPair(a, b)) => Some(((**a).clone(), (**b).clone())),
                    _ => None,
                };
                if let Some((v1, v2)) = known_halves {
                    self.stats.eliminated_let_pairs += 1;
                    let mut next_env = self.clone_env(env)?;
                    if own1 != IrOwn::Erased {
                        next_env.push(v1);
                    }
                    if own2 != IrOwn::Erased {
                        next_env.push(v2);
                    }
                    return self.spec(body, &next_env, depth, in_tail, spec_depth + 1);
                }
                let sc_ir = self.finalize_out(sc_out, depth, spec_depth + 1)?;
                let mut next_env = self.clone_env(env)?;
                let mut cur_depth = depth;
                if own1 != IrOwn::Erased {
                    next_env.push(SpecVal::ResidualVar {
                        level: cur_depth,
                        own: own1,
                    });
                    cur_depth += 1;
                }
                if own2 != IrOwn::Erased {
                    next_env.push(SpecVal::ResidualVar {
                        level: cur_depth,
                        own: own2,
                    });
                    cur_depth += 1;
                }
                let b_out = self.spec(body, &next_env, cur_depth, in_tail, spec_depth + 1)?;
                let body_ir = self.finalize_out(b_out, cur_depth, spec_depth + 1)?;
                let lpid = self.arena.push_node(IrNode::LetPair {
                    own1,
                    own2,
                    scrut: sc_ir,
                    body: body_ir,
                })?;
                Ok(SpecOut::runtime(lpid))
            }
            IrNode::Ctor {
                data,
                ctor_idx,
                fields,
            } => {
                let fids: Vec<IrId> = self.arena.id_slice(fields).to_vec();
                let mut spec_fields = Vec::with_capacity(fids.len());
                let mut all_const = !self.substructural_data.contains(&data);
                let mut all_atomic = !self.substructural_data.contains(&data);
                for fid in fids {
                    let fo = self.spec(fid, env, depth, false, spec_depth + 1)?;
                    if !matches!(fo.known, Some(SpecVal::Const(_))) {
                        all_const = false;
                    }
                    if !fo.known.as_ref().is_some_and(|v| {
                        !v.contains_move()
                            && matches!(
                                v,
                                SpecVal::Const(_)
                                    | SpecVal::ResidualVar { .. }
                                    | SpecVal::KnownCtor { .. }
                            )
                    }) {
                        all_atomic = false;
                    }
                    spec_fields.push(fo);
                }
                if all_const {
                    let cids: Vec<IrId> = spec_fields
                        .iter()
                        .map(|f| match f.known {
                            Some(SpecVal::Const(c)) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    let sid = self.arena.intern_static_ctor(data, ctor_idx, cids)?;
                    return Ok(SpecOut::constant(sid));
                }
                let mut res_ids = Vec::with_capacity(spec_fields.len());
                for f in &spec_fields {
                    res_ids.push(self.finalize_out(f.clone(), depth, spec_depth + 1)?);
                }
                let frange = self.arena.push_ids(&res_ids)?;
                let cid = self.arena.push_node(IrNode::Ctor {
                    data,
                    ctor_idx,
                    fields: frange,
                })?;
                let known = all_atomic.then(|| SpecVal::KnownCtor {
                    data,
                    ctor_idx,
                    fields: spec_fields.into_iter().map(|f| f.known.unwrap()).collect(),
                });
                Ok(SpecOut { ir: cid, known })
            }
            IrNode::Match { scrut, arms } => {
                let sc_out = self.spec(scrut, env, depth, false, spec_depth + 1)?;
                let arm_list: Vec<IrArm> = self.arena.arm_slice(arms).to_vec();
                let known_ctor: Option<(u16, Vec<SpecVal>)> = match &sc_out.known {
                    Some(SpecVal::Const(cid)) => match self.arena.node(*cid) {
                        IrNode::StaticRef(sid) => match &self.arena.statics[sid as usize] {
                            IrStatic::Ctor {
                                ctor_idx, fields, ..
                            } => {
                                let fs = self
                                    .arena
                                    .id_slice(*fields)
                                    .iter()
                                    .map(|&f| SpecVal::Const(f))
                                    .collect();
                                Some((*ctor_idx, fs))
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    Some(SpecVal::KnownCtor {
                        ctor_idx, fields, ..
                    }) => Some((*ctor_idx, fields.clone())),
                    _ => None,
                };
                if let Some((cidx, fields)) = known_ctor
                    && let Some(arm) = arm_list.iter().find(|a| a.ctor_idx == cidx)
                {
                    let fowns: Vec<IrOwn> = self.arena.own_slice(arm.field_owns).to_vec();
                    if fowns.len() == fields.len() {
                        self.stats.eliminated_matches += 1;
                        let mut next_env = self.clone_env(env)?;
                        for (&o, fv) in fowns.iter().zip(fields) {
                            if o != IrOwn::Erased {
                                next_env.push(fv);
                            }
                        }
                        return self.spec(arm.body, &next_env, depth, in_tail, spec_depth + 1);
                    }
                }
                let sc_ir = self.finalize_out(sc_out, depth, spec_depth + 1)?;
                let mut new_arms = Vec::with_capacity(arm_list.len());
                for arm in arm_list {
                    let fowns: Vec<IrOwn> = self.arena.own_slice(arm.field_owns).to_vec();
                    let mut next_env = self.clone_env(env)?;
                    let mut cur_depth = depth;
                    for &o in &fowns {
                        if o != IrOwn::Erased {
                            next_env.push(SpecVal::ResidualVar {
                                level: cur_depth,
                                own: o,
                            });
                            cur_depth += 1;
                        }
                    }
                    let b_out =
                        self.spec(arm.body, &next_env, cur_depth, in_tail, spec_depth + 1)?;
                    let body_ir = self.finalize_out(b_out, cur_depth, spec_depth + 1)?;
                    new_arms.push(IrArm {
                        ctor_idx: arm.ctor_idx,
                        field_owns: arm.field_owns,
                        body: body_ir,
                    });
                }
                let arange = self.arena.push_arms(&new_arms)?;
                let mid = self.arena.push_node(IrNode::Match {
                    scrut: sc_ir,
                    arms: arange,
                })?;
                Ok(SpecOut::runtime(mid))
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn spec_ctrl(
        &mut self,
        id: IrId,
        env: &[SpecVal],
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        match self.arena.node(id) {
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                let c_out = self.spec(cond, env, depth, false, spec_depth + 1)?;
                if let Some(SpecVal::Const(cid)) = c_out.known
                    && let IrNode::Bool(b) = self.arena.node(cid)
                {
                    self.stats.eliminated_ifs += 1;
                    let chosen = if b { then_br } else { else_br };
                    return self.spec(chosen, env, depth, in_tail, spec_depth + 1);
                }
                let c_ir = self.finalize_out(c_out, depth, spec_depth + 1)?;
                let t_out = self.spec(then_br, env, depth, in_tail, spec_depth + 1)?;
                let t_ir = self.finalize_out(t_out, depth, spec_depth + 1)?;
                let e_out = self.spec(else_br, env, depth, in_tail, spec_depth + 1)?;
                let e_ir = self.finalize_out(e_out, depth, spec_depth + 1)?;
                let iid = self.arena.push_node(IrNode::If {
                    cond: c_ir,
                    then_br: t_ir,
                    else_br: e_ir,
                })?;
                Ok(SpecOut::runtime(iid))
            }
            IrNode::Borrow {
                target,
                obs,
                cont,
                target_own,
                obs_own,
                obs_erased,
            } => {
                let t_out = self.spec(target, env, depth, false, spec_depth + 1)?;
                let t_ir = self.finalize_out(t_out, depth, spec_depth + 1)?;
                let o_ir = if obs_erased {
                    IrId::ERASED
                } else {
                    let mut obs_env = self.clone_env(env)?;
                    obs_env.push(SpecVal::ResidualVar {
                        level: depth,
                        own: IrOwn::Borrow,
                    });
                    let o_out = self.spec(obs, &obs_env, depth + 1, false, spec_depth + 1)?;
                    self.finalize_out(o_out, depth + 1, spec_depth + 1)?
                };
                let mut cont_env = self.clone_env(env)?;
                cont_env.push(SpecVal::ResidualVar {
                    level: depth,
                    own: target_own,
                });
                let cont_depth = if obs_erased {
                    depth + 1
                } else {
                    cont_env.push(SpecVal::ResidualVar {
                        level: depth + 1,
                        own: obs_own,
                    });
                    depth + 2
                };
                let c_out = self.spec(cont, &cont_env, cont_depth, in_tail, spec_depth + 1)?;
                let c_ir = self.finalize_out(c_out, cont_depth, spec_depth + 1)?;
                let bid = self.arena.push_node(IrNode::Borrow {
                    target: t_ir,
                    obs: o_ir,
                    cont: c_ir,
                    target_own,
                    obs_own,
                    obs_erased,
                })?;
                Ok(SpecOut::runtime(bid))
            }
            IrNode::Lazy { body } => {
                let b_out = self.spec(body, env, depth, false, spec_depth + 1)?;
                let b_ir = self.finalize_out(b_out, depth, spec_depth + 1)?;
                let lid = self.arena.push_node(IrNode::Lazy { body: b_ir })?;
                Ok(SpecOut::runtime(lid))
            }
            IrNode::Force(inner) => {
                let i_out = self.spec(inner, env, depth, false, spec_depth + 1)?;
                let i_ir = self.finalize_out(i_out, depth, spec_depth + 1)?;
                let fid = self.arena.push_node(IrNode::Force(i_ir))?;
                Ok(SpecOut::runtime(fid))
            }
            IrNode::TryAlt { primary, fallback } => {
                let p_out = self.spec(primary, env, depth, false, spec_depth + 1)?;
                let p_ir = self.finalize_out(p_out, depth, spec_depth + 1)?;
                let f_out = self.spec(fallback, env, depth, in_tail, spec_depth + 1)?;
                let f_ir = self.finalize_out(f_out, depth, spec_depth + 1)?;
                let tid = self.arena.push_node(IrNode::TryAlt {
                    primary: p_ir,
                    fallback: f_ir,
                })?;
                Ok(SpecOut::runtime(tid))
            }
            IrNode::ParState { plan } => {
                // `ParState` is emitted post-specialization; preserve intact if env is empty.
                if env.is_empty() && depth == 0 {
                    let pid = self.arena.push_node(IrNode::ParState { plan })?;
                    Ok(SpecOut::runtime(pid))
                } else {
                    Err(ObjError::ResourceLimitExceeded(
                        "unexpected ParState inside non-empty specializer env".into(),
                    ))
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn spec_apply(
        &mut self,
        fun_out: SpecOut,
        args: Vec<SpecOut>,
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        self.check_arena_budget()?;
        let closure_info = match fun_out.known.as_ref() {
            Some(SpecVal::Closure {
                node,
                env,
                applied,
                has_move,
                depth,
            }) => Some((
                *node,
                Arc::clone(env),
                Arc::clone(applied),
                *has_move,
                *depth,
            )),
            _ => None,
        };
        if let Some((node, captured, applied, has_move, c_depth)) = closure_info
            && self.fuel > 0
            && spec_depth < MAX_SPECIALIZE_DEPTH
        {
            let (is_rec, params_range, body) = match self.arena.node(node) {
                IrNode::Lam { params, body } => (false, params, body),
                IrNode::Rec { params, body } => (true, params, body),
                _ => {
                    return self.emit_residual_app(fun_out, args, depth, in_tail, spec_depth);
                }
            };
            if is_rec && has_move {
                return self.emit_residual_app(fun_out, args, depth, in_tail, spec_depth);
            }
            let owns: Vec<IrOwn> = self.arena.own_slice(params_range).to_vec();
            let total_args = applied.len() + args.len();
            if total_args < owns.len() {
                // Partial application (`R1V-S2-03`, `R2V-S2-05`): ONLY accumulate when neither
                // closure nor partial args contain `Move`, closure nesting depth is bounded,
                // and work/fuel are metered!
                let arg_max_depth = args
                    .iter()
                    .filter_map(|a| a.known.as_ref().map(SpecVal::closure_depth))
                    .max()
                    .unwrap_or(0);
                let next_depth = c_depth.max(arg_max_depth.saturating_add(1));
                if !has_move
                    && next_depth <= MAX_SPEC_CLOSURE_DEPTH
                    && owns[applied.len()..total_args]
                        .iter()
                        .all(|&o| o != IrOwn::Move)
                    && args
                        .iter()
                        .all(|a| a.known.as_ref().is_some_and(|v| !v.contains_move()))
                {
                    self.fuel -= 1;
                    self.charge_env_work(applied.len().saturating_add(args.len()))?;
                    let mut next_applied = Vec::with_capacity(total_args);
                    next_applied.extend(applied.iter().cloned());
                    for a in &args {
                        next_applied.push(a.known.clone().unwrap());
                    }
                    let res = self.emit_residual_app(fun_out, args, depth, false, spec_depth)?;
                    return Ok(SpecOut {
                        ir: res.ir,
                        known: Some(SpecVal::closure(node, captured, Arc::from(next_applied))),
                    });
                }
                return self.emit_residual_app(fun_out, args, depth, in_tail, spec_depth);
            }

            // Saturated (or over-saturated) application!
            let need = owns.len() - applied.len();
            let (call_args, rest_args) = args.split_at(need);

            let live_param_count = owns.iter().filter(|&&o| o != IrOwn::Erased).count() as u32;

            // For `Rec`, ONLY unfold when the decreasing final parameter is a statically known
            // Ctor (and if non-const `KnownCtor`, used at most once in `body` so it can be inlined).
            if is_rec {
                let dec_val = if let Some(last_new) = call_args.last() {
                    last_new.known.as_ref()
                } else {
                    applied.last()
                };
                let dec_is_static = match dec_val {
                    Some(v @ SpecVal::Const(_)) => self.is_known_ctor(v),
                    Some(SpecVal::KnownCtor { .. }) => {
                        owns.last().copied() != Some(IrOwn::Move)
                            && count_ir_var_uses(self.arena, body, 0) <= 1
                    }
                    _ => false,
                };
                if !dec_is_static {
                    return self.emit_residual_app(fun_out, args, depth, in_tail, spec_depth);
                }
            }

            self.fuel -= 1;
            if is_rec {
                self.stats.unfolded_recs += 1;
            } else {
                self.stats.unfolded_lams += 1;
            }

            // Bind any non-atomic runtime arguments via `IrNode::Let` to preserve CBV & linearity!
            let mut let_bindings: Vec<(IrOwn, IrId)> = Vec::new();
            let mut cur_depth = depth;
            self.charge_env_work(captured.len().saturating_add(applied.len()))?;
            let mut inner_env = captured.to_vec();
            if is_rec {
                inner_env.push(SpecVal::closure(node, Arc::clone(&captured), Arc::from([])));
            }
            let mut live_pos = 0u32;
            for (&o, av) in owns.iter().zip(applied.iter()) {
                if o != IrOwn::Erased {
                    inner_env.push(av.clone());
                    live_pos += 1;
                }
            }
            for (&o, a) in owns[applied.len()..].iter().zip(call_args.iter()) {
                if o == IrOwn::Erased {
                    continue;
                }
                let param_db = live_param_count.saturating_sub(live_pos + 1);
                live_pos += 1;
                let atomic_arg = if o == IrOwn::Move {
                    match &a.known {
                        Some(SpecVal::Const(_)) => a.known.clone(),
                        _ => None,
                    }
                } else {
                    match &a.known {
                        Some(SpecVal::Const(_)) => a.known.clone(),
                        Some(v @ SpecVal::Closure { .. }) if !v.contains_move() => Some(v.clone()),
                        Some(SpecVal::ResidualVar { level, own: v_own })
                            if *v_own != IrOwn::Move =>
                        {
                            Some(SpecVal::ResidualVar {
                                level: *level,
                                own: o,
                            })
                        }
                        // Avoid duplicating non-const `KnownCtor`/`KnownPair` allocations (`R1V-S2-11`).
                        Some(v @ (SpecVal::KnownCtor { .. } | SpecVal::KnownPair(_, _)))
                            if !v.contains_move()
                                && count_ir_var_uses(self.arena, body, param_db) <= 1 =>
                        {
                            Some(v.clone())
                        }
                        _ => None,
                    }
                };
                if let Some(av) = atomic_arg {
                    inner_env.push(av);
                } else {
                    // `a` was specialized at `depth`; shift its free vars by `let_bindings.len()`
                    // so nested `Let` wrappers keep exact de Bruijn indices for all prior args!
                    let raw_ir = self.finalize_out(a.clone(), depth, spec_depth + 1)?;
                    let shift_by = let_bindings.len() as u32;
                    let a_ir = if shift_by == 0 {
                        raw_ir
                    } else {
                        shift_ir_vars(self.arena, raw_ir, shift_by, 0, self.max_arena_nodes)?
                    };
                    let_bindings.push((o, a_ir));
                    inner_env.push(SpecVal::ResidualVar {
                        level: cur_depth,
                        own: o,
                    });
                    cur_depth += 1;
                }
            }

            let body_tail = in_tail && rest_args.is_empty();
            let mut res = self.spec(body, &inner_env, cur_depth, body_tail, spec_depth + 1)?;
            if !rest_args.is_empty() {
                // `R1V-S2-02`: `rest_args` were specialized at `depth`, while `res` lives at
                // `cur_depth = depth + let_bindings.len()`. Shift `r.ir` by `delta` before applying!
                let delta = let_bindings.len() as u32;
                let shifted_rest = if delta == 0 {
                    rest_args.to_vec()
                } else {
                    let mut out = Vec::with_capacity(rest_args.len());
                    for r in rest_args {
                        let shifted_ir = if matches!(r.known, Some(SpecVal::Closure { .. })) {
                            r.ir
                        } else {
                            shift_ir_vars(self.arena, r.ir, delta, 0, self.max_arena_nodes)?
                        };
                        out.push(SpecOut {
                            ir: shifted_ir,
                            known: r.known.clone(),
                        });
                    }
                    out
                };
                res = self.spec_apply(res, shifted_rest, cur_depth, in_tail, spec_depth + 1)?;
            }
            if let_bindings.is_empty() {
                return Ok(res);
            }
            let mut acc = self.finalize_out(res, cur_depth, spec_depth + 1)?;
            for (o, val_ir) in let_bindings.into_iter().rev() {
                acc = self.arena.push_node(IrNode::Let {
                    own: o,
                    val: val_ir,
                    body: acc,
                })?;
            }
            return Ok(SpecOut::runtime(acc));
        }

        self.emit_residual_app(fun_out, args, depth, in_tail, spec_depth)
    }

    fn emit_residual_app(
        &mut self,
        fun_out: SpecOut,
        args: Vec<SpecOut>,
        depth: u32,
        in_tail: bool,
        spec_depth: usize,
    ) -> Result<SpecOut, ObjError> {
        let fun_ir = self.finalize_out(fun_out, depth, spec_depth + 1)?;
        let mut arg_ids = Vec::with_capacity(args.len());
        for a in args {
            arg_ids.push(self.finalize_out(a, depth, spec_depth + 1)?);
        }
        let arange = self.arena.push_ids(&arg_ids)?;
        let is_builtin = matches!(self.arena.node(fun_ir), IrNode::Builtin(_));
        let aid = self.arena.push_node(IrNode::App {
            fun: fun_ir,
            args: arange,
            is_tail: in_tail && !is_builtin,
        })?;
        Ok(SpecOut::runtime(aid))
    }
}

/// Shift all free runtime de Bruijn indices (`>= cutoff`) inside `root` by `+delta`, enforcing
/// `max_arena_nodes` (`R1H-HC-06`).
fn shift_ir_vars(
    arena: &mut IrArena,
    root: IrId,
    delta: u32,
    cutoff: u32,
    max_arena_nodes: usize,
) -> Result<IrId, ObjError> {
    shift_ir_vars_depth(arena, root, delta, cutoff, 0, max_arena_nodes)
}

#[inline(never)]
fn shift_ir_vars_depth(
    arena: &mut IrArena,
    root: IrId,
    delta: u32,
    cutoff: u32,
    depth: usize,
    max_arena_nodes: usize,
) -> Result<IrId, ObjError> {
    if delta == 0 {
        return Ok(root);
    }
    if arena.nodes.len() > max_arena_nodes {
        return Err(ObjError::ResourceLimitExceeded(format!(
            "shift_ir_vars arena exceeded limit ({} > {max_arena_nodes})",
            arena.nodes.len()
        )));
    }
    if depth >= MAX_RESIDUALIZE_DEPTH {
        return Err(ObjError::ResourceLimitExceeded(
            "shift_ir_vars depth limit exceeded".into(),
        ));
    }
    if matches!(arena.node(root), IrNode::Let { .. }) {
        let mut frames: Vec<(IrOwn, IrId)> = Vec::new();
        let mut cur = root;
        let mut cur_cut = cutoff;
        while let IrNode::Let { own, val, body } = arena.node(cur) {
            let nv = shift_ir_vars_depth(arena, val, delta, cur_cut, depth + 1, max_arena_nodes)?;
            frames.push((own, nv));
            cur_cut += 1;
            cur = body;
        }
        let mut acc = shift_ir_vars_depth(arena, cur, delta, cur_cut, depth + 1, max_arena_nodes)?;
        for (own, nv) in frames.into_iter().rev() {
            acc = arena.push_node(IrNode::Let {
                own,
                val: nv,
                body: acc,
            })?;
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
            if idx >= cutoff {
                arena.push_node(IrNode::Var(idx + delta))
            } else {
                Ok(root)
            }
        }
        IrNode::Prim { op, args } => {
            let ids: Vec<IrId> = arena.id_slice(args).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(shift_ir_vars_depth(
                    arena,
                    id,
                    delta,
                    cutoff,
                    depth + 1,
                    max_arena_nodes,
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
            let nb = shift_ir_vars_depth(
                arena,
                body,
                delta,
                cutoff + live,
                depth + 1,
                max_arena_nodes,
            )?;
            arena.push_node(IrNode::Lam { params, body: nb })
        }
        IrNode::Rec { params, body } => {
            let live = arena
                .own_slice(params)
                .iter()
                .filter(|&&o| o != IrOwn::Erased)
                .count() as u32;
            let nb = shift_ir_vars_depth(
                arena,
                body,
                delta,
                cutoff + 1 + live,
                depth + 1,
                max_arena_nodes,
            )?;
            arena.push_node(IrNode::Rec { params, body: nb })
        }
        IrNode::App { fun, args, is_tail } => {
            let nf = shift_ir_vars_depth(arena, fun, delta, cutoff, depth + 1, max_arena_nodes)?;
            let ids: Vec<IrId> = arena.id_slice(args).to_vec();
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                out.push(shift_ir_vars_depth(
                    arena,
                    id,
                    delta,
                    cutoff,
                    depth + 1,
                    max_arena_nodes,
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
            let nf = shift_ir_vars_depth(arena, fst, delta, cutoff, depth + 1, max_arena_nodes)?;
            let ns = shift_ir_vars_depth(arena, snd, delta, cutoff, depth + 1, max_arena_nodes)?;
            arena.push_node(IrNode::Pair { fst: nf, snd: ns })
        }
        IrNode::LetPair {
            own1,
            own2,
            scrut,
            body,
        } => {
            let ns = shift_ir_vars_depth(arena, scrut, delta, cutoff, depth + 1, max_arena_nodes)?;
            let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
            let nb =
                shift_ir_vars_depth(arena, body, delta, cutoff + add, depth + 1, max_arena_nodes)?;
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
                out.push(shift_ir_vars_depth(
                    arena,
                    id,
                    delta,
                    cutoff,
                    depth + 1,
                    max_arena_nodes,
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
            let ns = shift_ir_vars_depth(arena, scrut, delta, cutoff, depth + 1, max_arena_nodes)?;
            let arm_list: Vec<IrArm> = arena.arm_slice(arms).to_vec();
            let mut out = Vec::with_capacity(arm_list.len());
            for a in arm_list {
                let live = arena
                    .own_slice(a.field_owns)
                    .iter()
                    .filter(|&&o| o != IrOwn::Erased)
                    .count() as u32;
                let nb = shift_ir_vars_depth(
                    arena,
                    a.body,
                    delta,
                    cutoff + live,
                    depth + 1,
                    max_arena_nodes,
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
            let nc = shift_ir_vars_depth(arena, cond, delta, cutoff, depth + 1, max_arena_nodes)?;
            let nt =
                shift_ir_vars_depth(arena, then_br, delta, cutoff, depth + 1, max_arena_nodes)?;
            let ne =
                shift_ir_vars_depth(arena, else_br, delta, cutoff, depth + 1, max_arena_nodes)?;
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
            let nt = shift_ir_vars_depth(arena, target, delta, cutoff, depth + 1, max_arena_nodes)?;
            let no = if obs_erased {
                IrId::ERASED
            } else {
                shift_ir_vars_depth(arena, obs, delta, cutoff + 1, depth + 1, max_arena_nodes)?
            };
            let nc = shift_ir_vars_depth(
                arena,
                cont,
                delta,
                cutoff + 1 + u32::from(!obs_erased),
                depth + 1,
                max_arena_nodes,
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
            let nb = shift_ir_vars_depth(arena, body, delta, cutoff, depth + 1, max_arena_nodes)?;
            arena.push_node(IrNode::Lazy { body: nb })
        }
        IrNode::Force(inner) => {
            let ni = shift_ir_vars_depth(arena, inner, delta, cutoff, depth + 1, max_arena_nodes)?;
            arena.push_node(IrNode::Force(ni))
        }
        IrNode::TryAlt { primary, fallback } => {
            let np =
                shift_ir_vars_depth(arena, primary, delta, cutoff, depth + 1, max_arena_nodes)?;
            let nf =
                shift_ir_vars_depth(arena, fallback, delta, cutoff, depth + 1, max_arena_nodes)?;
            arena.push_node(IrNode::TryAlt {
                primary: np,
                fallback: nf,
            })
        }
        IrNode::ParState { plan } => {
            let orig = arena.par_plan(plan).clone();
            let ns = shift_ir_vars_depth(
                arena,
                orig.state_in,
                delta,
                cutoff,
                depth + 1,
                max_arena_nodes,
            )?;
            let mut new_branches = Vec::with_capacity(orig.branches.len());
            for br in orig.branches {
                let ne = shift_ir_vars_depth(
                    arena,
                    br.expr,
                    delta,
                    cutoff + 1,
                    depth + 1,
                    max_arena_nodes,
                )?;
                let nf: Vec<u32> = br
                    .free_outer_vars
                    .into_iter()
                    .map(|v| if v >= cutoff { v + delta } else { v })
                    .collect();
                new_branches.push(IrParBranch {
                    expr: ne,
                    input_proj: br.input_proj,
                    ret_shape: br.ret_shape,
                    branch_state_own: br.branch_state_own,
                    free_outer_vars: nf,
                });
            }
            let njoin = orig.join.shift(delta, cutoff);
            let cont_add = 1 + orig.side_owns.len() as u32;
            let nc = shift_ir_vars_depth(
                arena,
                orig.cont,
                delta,
                cutoff + cont_add,
                depth + 1,
                max_arena_nodes,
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

/// Count reachable residual node categories from `root` in `arena`.
fn collect_residual_stats(arena: &IrArena, root: IrId, stats: &mut SpecializeStats) {
    let mut visited: HashSet<IrId> = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        stats.residual_nodes += 1;
        match arena.node(id) {
            IrNode::Erased
            | IrNode::Unreachable
            | IrNode::Var(_)
            | IrNode::Layer { .. }
            | IrNode::Builtin(_)
            | IrNode::Unit
            | IrNode::Bool(_)
            | IrNode::Int(_, _) => {}
            IrNode::Slot(_) => {
                stats.residual_slots += 1;
            }
            IrNode::StaticRef(sid) => match &arena.statics[sid as usize] {
                IrStatic::Ctor { fields, .. } => {
                    stats.residual_static_ctors += 1;
                    for &f in arena.id_slice(*fields) {
                        stack.push(f);
                    }
                }
                IrStatic::Pair { fst, snd } => {
                    stack.push(*fst);
                    stack.push(*snd);
                }
                IrStatic::Str(_) | IrStatic::Bytes(_) => {}
            },
            IrNode::Prim { args, .. } => {
                stats.residual_prims += 1;
                for &a in arena.id_slice(args) {
                    stack.push(a);
                }
            }
            IrNode::Lam { body, .. } => {
                stack.push(body);
            }
            IrNode::Rec { body, .. } => {
                stats.residual_recs += 1;
                stack.push(body);
            }
            IrNode::App { fun, args, .. } => {
                stack.push(fun);
                for &a in arena.id_slice(args) {
                    stack.push(a);
                }
            }
            IrNode::Let { val, body, .. } => {
                stack.push(val);
                stack.push(body);
            }
            IrNode::Pair { fst, snd } => {
                stack.push(fst);
                stack.push(snd);
            }
            IrNode::LetPair { scrut, body, .. } => {
                stack.push(scrut);
                stack.push(body);
            }
            IrNode::Ctor { fields, .. } => {
                stats.residual_ctors += 1;
                for &f in arena.id_slice(fields) {
                    stack.push(f);
                }
            }
            IrNode::Match { scrut, arms } => {
                stats.residual_matches += 1;
                stack.push(scrut);
                for arm in arena.arm_slice(arms) {
                    stack.push(arm.body);
                }
            }
            IrNode::If {
                cond,
                then_br,
                else_br,
            } => {
                stats.residual_ifs += 1;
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
            IrNode::Lazy { body } | IrNode::Force(body) => {
                stack.push(body);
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
        }
    }
}

/// Phase T4 assembly-time partial evaluation & GADT specialization over `ErasedIr` (`0` kernel LOC!).
///
/// Unfolds static `Rec` interpreters applied to statically known `Ctor`/`StaticRef(Ctor)` trees,
/// folds constant `PrimOp` expressions (delegating to `PrimOp::eval_const`), eliminates static
/// `Match`/`If`/`LetPair`, and re-lifts newly folded closed unrestricted structures into `IrStatic`.
pub fn specialize_ir(
    arena: &mut IrArena,
    root: IrId,
    slots: &BTreeMap<SlotPath, IrId>,
    substructural_data: &HashSet<String>,
    fuel: usize,
) -> Result<(IrId, SpecializeStats), ObjError> {
    let mut sp = Specializer::new(arena, slots, substructural_data, fuel)?;
    let out = sp.spec(root, &[], 0, true, 0)?;
    let new_root = sp.finalize_out(out, 0, 0)?;
    let mut stats = sp.stats;
    collect_residual_stats(arena, new_root, &mut stats);
    Ok((new_root, stats))
}

/// Compile `obj` into a shared `IrArena` and specialize `target` slot with `fuel` unfolding budget.
pub fn compile_and_specialize_slot(
    obj: &ResolvedObject,
    base_env: &Env,
    target: &SlotPath,
    fuel: usize,
) -> Result<(IrArena, IrId, SpecializeStats), ObjError> {
    let (mut arena, roots) = compile_object_to_ir(obj, base_env)?;
    let &root = roots
        .get(target)
        .ok_or_else(|| ObjError::MissingDependency {
            from: target.clone(),
            missing: target.clone(),
        })?;
    let mut substructural = HashSet::new();
    for (sp, slot) in &obj.slots {
        match slot {
            ResolvedSlot::DataDecl { mode, .. } | ResolvedSlot::StructDecl { mode, .. }
                if mode.is_substructural() =>
            {
                substructural.insert(sp.env_symbol());
            }
            _ => {}
        }
    }
    let (spec_root, stats) = specialize_ir(&mut arena, root, &roots, &substructural, fuel)?;
    Ok((arena, spec_root, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CheckCache, SpecNode, SpecStore, builtin_runtime_env, check_object, parse_tx_sexpr,
    };

    fn check_src(src: &str) -> ResolvedObject {
        let tx = parse_tx_sexpr(src).expect("parse tx");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(
            &mut store,
            &mut CheckCache::new(),
            &builtin_runtime_env(),
            root,
        )
        .expect("check object");
        rep.resolved
    }

    #[test]
    fn phase_i2_erased_ir_strips_gadts_prop_acc_quot_fin_and_lifts_statics() {
        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:pi (($t : Ty)) (:Type 0)) =
            (:lam (($t : Ty)) (:match $t Ty (:Type 0) (:arm TU64 () :U64) (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (LitBool ($b : :Bool) : ((:ctor ^Ty.TBool)))
            (IfE (~t : ^Ty) ($c : (. (:ctor ^Ty.TBool))) ($th : (. ~t)) ($el : (. ~t)) : (~t)))
          (:introduce eval : (:pi ((~t : Ty) ($e : (:Data Expr ~t))) (interp ~t)) =
            (:rec ($self (~t : Ty) ($e : (:Data Expr ~t))) -> (interp ~t)
              (:match $e Expr (:motive (~ti ~s) (interp ~ti))
                (:arm LitU64 ($n) $n)
                (:arm LitBool ($b) $b)
                (:arm IfE (~u $c $th $el)
                  (:if ($self (:ctor Ty.TBool) $c) ($self ~u $th) ($self ~u $el))))))
          (:introduce const_expr : (:Data Expr (:ctor Ty.TU64)) =
            (:ctor Expr.IfE (:ctor Ty.TU64)
              (:ctor Expr.LitBool :true)
              (:ctor Expr.LitU64 42)
              (:ctor Expr.LitU64 0)))
          (:introduce fin_wrap : (:pi (($n : :U64)) (:sigma ($v : :U64) (:Eq :U64 $v $v))) =
            (:lam (($n : :U64))
              (:pair ($ $n) (:refl :U64 $n) : (:sigma ($v : :U64) (:Eq :U64 $v $v)))))
          (:introduce fin_unwrap : (:pi (($p : (:sigma ($v : :U64) (:Eq :U64 $v $v)))) :U64) =
            (:lam (($p : (:sigma ($v : :U64) (:Eq :U64 $v $v))))
              (:let-pair ($v ~pf) $p $v)))
          (:struct PairU64 (a : :U64) (b : :U64))
          (:introduce PairEqv : (:pi ((~x : PairU64) (~y : PairU64)) :Prop) =
            (:lam ((~x : PairU64) (~y : PairU64))
              (:Eq :U64 (:u64.add.wrap (:proj ~x a) (:proj ~x b))
                        (:u64.add.wrap (:proj ~y a) (:proj ~y b)))))
          (:introduce sum_q : (:pi (($q : (:Quot PairU64 PairEqv))) :U64) =
            (:lam (($q : (:Quot PairU64 PairEqv)))
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                $q)))
          (:introduce thm_zero : (:Eq :U64 0 0) = (:refl :U64 0))
          (:data :linear LinBox () (LMk ($ :U64)))
          (:introduce mk_lin : LinBox = (:ctor LinBox.LMk 7)))"#;
        let obj = check_src(src);
        let (arena, roots) =
            compile_object_to_ir(&obj, &builtin_runtime_env()).expect("compile_object_to_ir");

        // 1. Type alias (`interp`), predicate (`PairEqv`), and theorem (`thm_zero`) erase to `IrId::ERASED`!
        assert_eq!(roots[&SlotPath::from_dotted("interp")], IrId::ERASED);
        assert_eq!(roots[&SlotPath::from_dotted("PairEqv")], IrId::ERASED);
        assert_eq!(roots[&SlotPath::from_dotted("thm_zero")], IrId::ERASED);

        // 2. Closed unrestricted GADT tree `const_expr` lifts into `IrStatic` (`StaticRef`)
        //    with `~t` stripped (`IfE` has 3 fields, NOT 4)!
        let ce = roots[&SlotPath::from_dotted("const_expr")];
        let IrNode::StaticRef(sid) = arena.node(ce) else {
            panic!(
                "const_expr must lift into StaticRef, got {:?}",
                arena.node(ce)
            );
        };
        let IrStatic::Ctor { fields, .. } = &arena.statics[sid as usize] else {
            panic!("expected StaticRef::Ctor");
        };
        assert_eq!(
            fields.len(),
            3,
            "GADT IfE must strip Usage::Zero ~t field (3 runtime fields)"
        );

        // 3. `:linear` `mk_lin` is NEVER lifted to `StaticRef` (preserves fresh linear ownership)!
        let ml = roots[&SlotPath::from_dotted("mk_lin")];
        assert!(
            matches!(arena.node(ml), IrNode::Ctor { .. }),
            "linear Ctor must NOT lift to StaticRef, got {:?}",
            arena.node(ml)
        );

        // 4. `fin_wrap` erases proof `snd` to `IrId::ERASED` while preserving uniform `Pair` layout!
        let fw = roots[&SlotPath::from_dotted("fin_wrap")];
        let IrNode::Lam { body, .. } = arena.node(fw) else {
            panic!("expected Lam for fin_wrap");
        };
        let IrNode::Pair { fst, snd } = arena.node(body) else {
            panic!("expected Pair for fin_wrap, got {:?}", arena.node(body));
        };
        assert_eq!(arena.node(fst), IrNode::Var(0));
        assert_eq!(snd, IrId::ERASED);

        // 5. `fin_unwrap` omits proof `snd` from the runtime env via `own2: IrOwn::Erased`!
        let fu = roots[&SlotPath::from_dotted("fin_unwrap")];
        let IrNode::Lam { body: fu_b, .. } = arena.node(fu) else {
            panic!("expected Lam for fin_unwrap");
        };
        assert!(
            matches!(
                arena.node(fu_b),
                IrNode::LetPair {
                    own1: IrOwn::Copy,
                    own2: IrOwn::Erased,
                    ..
                }
            ),
            "Prop-snd LetPair must mark own2=Erased, got {:?}",
            arena.node(fu_b)
        );

        // 6. `sum_q` erases `:quot.lift` directly to a tail `App(f, [q])` with NO `Builtin(QuotLift)`!
        let sq = roots[&SlotPath::from_dotted("sum_q")];
        let IrNode::Lam { body: sq_b, .. } = arena.node(sq) else {
            panic!("expected Lam for sum_q");
        };
        let IrNode::App {
            fun: sq_fun,
            args: sq_args,
            is_tail,
        } = arena.node(sq_b)
        else {
            panic!(
                "expected direct App for quot.lift, got {:?}",
                arena.node(sq_b)
            );
        };
        assert!(
            is_tail,
            "quot.lift in tail position must preserve is_tail=true"
        );
        assert_eq!(sq_args.len(), 1);
        assert!(matches!(arena.node(sq_fun), IrNode::Lam { .. }));

        // 7. `eval` marks tail calls in `IfE` branches (`then`/`else` `is_tail = true`, `cond` `is_tail = false`)!
        let ev = roots[&SlotPath::from_dotted("eval")];
        let IrNode::Rec { params, body } = arena.node(ev) else {
            panic!("expected Rec for eval");
        };
        assert_eq!(arena.own_slice(params), &[IrOwn::Erased, IrOwn::Copy]);
        let IrNode::Match { arms, .. } = arena.node(body) else {
            panic!("expected Match in eval");
        };
        // Find the `If` arm (IfE has 3 runtime fields: c, th, el — `~u` stripped!).
        let if_arm = arena
            .arm_slice(arms)
            .iter()
            .find(|a| a.field_owns.len() == 3)
            .expect("IfE arm with 3 runtime fields");
        let IrNode::If {
            cond,
            then_br,
            else_br,
        } = arena.node(if_arm.body)
        else {
            panic!("expected If in IfE arm");
        };
        assert!(matches!(
            arena.node(cond),
            IrNode::App { is_tail: false, .. }
        ));
        assert!(matches!(
            arena.node(then_br),
            IrNode::App { is_tail: true, .. }
        ));
        assert!(matches!(
            arena.node(else_br),
            IrNode::App { is_tail: true, .. }
        ));
    }

    #[test]
    fn phase_i2_stdlib_wf_erases_acc_and_deep_let_chain_stays_stack_safe() {
        // 1. Compile all of `stdlib/wf.glam` and verify `wf_fix` erases `Acc` match completely!
        let wf_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/wf.glam");
        let wf_src = std::fs::read_to_string(&wf_path).expect("read stdlib/wf.glam");
        let wf_obj = check_src(&wf_src);
        let (arena, roots) =
            compile_object_to_ir(&wf_obj, &builtin_runtime_env()).expect("compile stdlib/wf.glam");
        assert_eq!(roots[&SlotPath::from_dotted("nat_lt_wf")], IrId::ERASED);
        assert_eq!(roots[&SlotPath::from_dotted("le_trans")], IrId::ERASED);
        assert_eq!(roots[&SlotPath::from_dotted("div2_lt")], IrId::ERASED);
        let wf_fix = roots[&SlotPath::from_dotted("wf_fix")];
        let IrNode::Lam { params, body } = arena.node(wf_fix) else {
            panic!("expected Lam for wf_fix, got {:?}", arena.node(wf_fix));
        };
        assert_eq!(
            arena.own_slice(params),
            &[IrOwn::Erased, IrOwn::Erased, IrOwn::Erased, IrOwn::Copy]
        );
        let IrNode::Rec {
            params: rec_params,
            body: rec_body,
        } = arena.node(body)
        else {
            panic!("expected Rec inside wf_fix, got {:?}", arena.node(body));
        };
        assert_eq!(arena.own_slice(rec_params), &[IrOwn::Copy, IrOwn::Erased]);
        // Notice: `Acc` match was completely eliminated — NO `IrNode::Match` inside `wf_fix`'s Rec body!
        assert!(
            !matches!(arena.node(rec_body), IrNode::Match { .. }),
            "Acc Match inside wf_fix must erase completely"
        );

        // 2. Stack-safe lowering of a 2,500-deep `Let` chain!
        let mut deep = Term::Var(0);
        for i in 0..2_500u64 {
            deep = Term::let_in(Usage::Many, Term::u64_ty(), Term::u64_val(i), deep);
        }
        let mut arena2 = IrArena::new();
        let root_id = compile_term_to_ir(&Env::new(), &[], &deep, &mut arena2)
            .expect("compile 2500-deep Let chain");
        assert!(matches!(arena2.node(root_id), IrNode::Let { .. }));
        assert!(arena2.nodes.len() > 2_500);
    }

    #[test]
    fn phase_i2_all_stdlib_modules_compile_to_erased_ir() {
        let stdlib_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
        let base_env = builtin_runtime_env();
        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let load = |name: &str, parents: Vec<crate::ParentEdge>, store: &mut SpecStore| {
            let src = std::fs::read_to_string(stdlib_dir.join(name))
                .unwrap_or_else(|e| panic!("read {name}: {e}"));
            let tx = parse_tx_sexpr(&src).unwrap_or_else(|e| panic!("parse {name}: {e:?}"));
            let mut all_parents = parents;
            all_parents.extend(tx.delta.add_parents);
            store.insert(SpecNode {
                parents: all_parents,
                clauses: tx.delta.clauses,
            })
        };
        let genesis_tx =
            parse_tx_sexpr(r#"(:tx (:introduce META.doc.summary : :Str = "genesis"))"#)
                .expect("parse genesis");
        let genesis_h = store.insert(SpecNode {
            parents: vec![],
            clauses: genesis_tx.delta.clauses,
        });
        let logic_h = load(
            "logic.glam",
            vec![crate::ParentEdge::static_parent(genesis_h.clone())],
            &mut store,
        );
        let elf_h = load(
            "elf64.glam",
            vec![crate::ParentEdge::static_parent(logic_h.clone())],
            &mut store,
        );
        let effects_h = load("effects.glam", vec![], &mut store);
        let mut targets = vec![
            ("logic.glam", logic_h.clone()),
            ("elf64.glam", elf_h.clone()),
            ("effects.glam", effects_h.clone()),
            (
                "effects_state_stress.glam",
                load(
                    "effects_state_stress.glam",
                    vec![crate::ParentEdge::static_parent(effects_h)],
                    &mut store,
                ),
            ),
            ("arith.glam", load("arith.glam", vec![], &mut store)),
            ("wf.glam", load("wf.glam", vec![], &mut store)),
            (
                "blob_rope_stress.glam",
                load("blob_rope_stress.glam", vec![], &mut store),
            ),
            (
                "codata_lazy_dir_stress.glam",
                load("codata_lazy_dir_stress.glam", vec![], &mut store),
            ),
            (
                "refines_view_stress.glam",
                load(
                    "refines_view_stress.glam",
                    vec![crate::ParentEdge::static_parent(logic_h.clone())],
                    &mut store,
                ),
            ),
            (
                "speculate_crdt_stress.glam",
                load(
                    "speculate_crdt_stress.glam",
                    vec![crate::ParentEdge::static_parent(logic_h.clone())],
                    &mut store,
                ),
            ),
            (
                "substructural_stress.glam",
                load("substructural_stress.glam", vec![], &mut store),
            ),
            (
                "ranged_int_stress.glam",
                load(
                    "ranged_int_stress.glam",
                    vec![crate::ParentEdge::static_parent(logic_h.clone())],
                    &mut store,
                ),
            ),
            (
                "rv64_codecs.glam",
                load(
                    "rv64_codecs.glam",
                    vec![crate::ParentEdge::static_parent(logic_h.clone())],
                    &mut store,
                ),
            ),
            (
                "tlv_proto.glam",
                load(
                    "tlv_proto.glam",
                    vec![crate::ParentEdge::static_parent(logic_h.clone())],
                    &mut store,
                ),
            ),
            (
                "units_stress.glam",
                load(
                    "units_stress.glam",
                    vec![crate::ParentEdge::static_parent(logic_h)],
                    &mut store,
                ),
            ),
            (
                "isa_rv64i.glam",
                load(
                    "isa_rv64i.glam",
                    vec![crate::ParentEdge::static_parent(elf_h.clone())],
                    &mut store,
                ),
            ),
            (
                "isa_x86_64.glam",
                load(
                    "isa_x86_64.glam",
                    vec![crate::ParentEdge::static_parent(elf_h.clone())],
                    &mut store,
                ),
            ),
            (
                "loops_rv64i.glam",
                load(
                    "loops_rv64i.glam",
                    vec![crate::ParentEdge::static_parent(elf_h.clone())],
                    &mut store,
                ),
            ),
            (
                "gadt_compiler_stress.glam",
                load(
                    "gadt_compiler_stress.glam",
                    vec![crate::ParentEdge::static_parent(elf_h)],
                    &mut store,
                ),
            ),
            (
                "quotient_crdt_stress.glam",
                load("quotient_crdt_stress.glam", vec![], &mut store),
            ),
        ];
        let mut total_slots = 0usize;
        for (name, h) in targets.drain(..) {
            let rep = check_object(&mut store, &mut cache, &base_env, h)
                .unwrap_or_else(|e| panic!("check_object failed for {name}: {e:?}"));
            let (arena, roots) = compile_object_to_ir(&rep.resolved, &base_env)
                .unwrap_or_else(|e| panic!("compile_object_to_ir failed for {name}: {e:?}"));
            total_slots += roots.len();
            assert!(!arena.nodes.is_empty(), "{name} produced empty arena");
        }
        assert!(
            total_slots > 300,
            "compiled {total_slots} total stdlib slots"
        );
    }

    #[test]
    fn phase_t4_gadt_partial_eval_specializes_interpreter_and_static_table() {
        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:pi (($t : Ty)) (:Type 0)) =
            (:lam (($t : Ty)) (:match $t Ty (:Type 0) (:arm TU64 () :U64) (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (LitBool ($b : :Bool) : ((:ctor ^Ty.TBool)))
            (VarX : ((:ctor ^Ty.TU64)))
            (VarY : ((:ctor ^Ty.TU64)))
            (CoeffGet ($idx : :U64) : ((:ctor ^Ty.TU64)))
            (Add ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (Mul ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (LtU64 ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TBool)))
            (IfE (~t : ^Ty) ($c : (. (:ctor ^Ty.TBool))) ($th : (. ~t)) ($el : (. ~t)) : (~t)))
          (:introduce coeff_table : :Bytes = #x"03070b11")
          (:introduce lookup_coeff : (:-> ($ :U64) :U64) =
            (:lam (($idx : :U64))
              (:let-pair ($ok $b) (:bytes.get coeff_table $idx)
                (:if $ok (:u8.cast.u64 $b) 0))))
          (:introduce eval_expr :
            (:pi ((~t : Ty) ($e : (:Data Expr ~t)) ($x : :U64) ($y : :U64)) (interp ~t)) =
            (:rec ($self (~t : Ty) ($e : (:Data Expr ~t))) -> (:-> ($ :U64) ($ :U64) (interp ~t))
              (:lam (($x : :U64) ($y : :U64))
                (:match $e Expr (:motive (~ti ~s) (interp ~ti))
                  (:arm LitU64 ($n) $n)
                  (:arm LitBool ($b) $b)
                  (:arm VarX () $x)
                  (:arm VarY () $y)
                  (:arm CoeffGet ($i) (lookup_coeff $i))
                  (:arm Add ($l $r)
                    (:u64.add.wrap ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm Mul ($l $r)
                    (:u64.mul.wrap ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm LtU64 ($l $r)
                    (:u64.lt ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm IfE (~u $c $th $el)
                    (:if ($self (:ctor Ty.TBool) $c $x $y)
                      ($self ~u $th $x $y)
                      ($self ~u $el $x $y)))))))
          (:introduce poly_ast : (:Data Expr (:ctor Ty.TU64)) =
            (:ctor Expr.IfE (:ctor Ty.TU64)
              (:ctor Expr.LtU64 (:ctor Expr.VarX) (:ctor Expr.VarY))
              (:ctor Expr.Add
                (:ctor Expr.Mul (:ctor Expr.VarX) (:ctor Expr.CoeffGet 0))
                (:ctor Expr.Add (:ctor Expr.VarY) (:ctor Expr.CoeffGet 2)))
              (:ctor Expr.Add
                (:ctor Expr.Mul (:ctor Expr.VarX) (:ctor Expr.LitU64 1))
                (:ctor Expr.LitU64 0))))
          (:introduce run_poly : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($x : :U64) ($y : :U64)) (eval_expr (:ctor Ty.TU64) poly_ast $x $y)))
          (:introduce run_poly_staged : (:-> ($ :U64) ($ :U64) :U64) =
            (eval_expr (:ctor Ty.TU64) poly_ast))
          (:introduce pair_helper : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($a : :U64) ($b : :U64)) (:u64.sub.wrap (:u64.mul.wrap $a 10) $b)))
          (:introduce call_non_atomic : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($x : :U64) ($y : :U64))
              (pair_helper (:u64.add.wrap $x 1) (:u64.add.wrap $y 2)))))"#;
        let obj = check_src(src);
        let base_env = builtin_runtime_env();

        // 1. Direct specialization of `run_poly`: ZERO Match/Rec/Ctor/StaticCtor/Slot left!
        let (arena, spec_root, stats) = compile_and_specialize_slot(
            &obj,
            &base_env,
            &SlotPath::from_dotted("run_poly"),
            DEFAULT_SPECIALIZE_FUEL,
        )
        .expect("specialize run_poly");
        assert_eq!(stats.residual_matches, 0, "no Match left: {stats:?}");
        assert_eq!(stats.residual_recs, 0, "no Rec left: {stats:?}");
        assert_eq!(stats.residual_ctors, 0, "no Ctor left: {stats:?}");
        assert_eq!(
            stats.residual_static_ctors, 0,
            "no StaticRef(Ctor) left: {stats:?}"
        );
        assert_eq!(stats.residual_slots, 0, "no Slot left: {stats:?}");
        assert_eq!(
            stats.residual_ifs, 1,
            "exactly 1 runtime If (x < y) remains: {stats:?}"
        );
        assert!(stats.eliminated_matches >= 10, "{stats:?}");
        assert!(
            stats.folded_prims >= 4,
            "coeff_table BytesGet + cast must fold: {stats:?}"
        );
        assert!(
            stats.algebraic_simplifications >= 2,
            "x * 1 + 0 must simplify to x: {stats:?}"
        );
        assert!(matches!(arena.node(spec_root), IrNode::Lam { .. }));

        // 2. Staged partial application `run_poly_staged = (eval_expr TU64 poly_ast)` ALSO
        //    specializes into straight-line Lam([Copy, Copy], If(...)) with 0 Match/Rec/Ctor!
        let (arena2, spec2, stats2) = compile_and_specialize_slot(
            &obj,
            &base_env,
            &SlotPath::from_dotted("run_poly_staged"),
            DEFAULT_SPECIALIZE_FUEL,
        )
        .expect("specialize run_poly_staged");
        assert_eq!(stats2.residual_matches, 0, "{stats2:?}");
        assert_eq!(stats2.residual_recs, 0, "{stats2:?}");
        assert_eq!(stats2.residual_ctors, 0, "{stats2:?}");
        assert_eq!(stats2.residual_static_ctors, 0, "{stats2:?}");
        assert_eq!(stats2.residual_ifs, 1, "{stats2:?}");
        assert!(matches!(arena2.node(spec2), IrNode::Lam { .. }));

        // 3. Multi-arg non-atomic call binds via nested Lets with shifted de Bruijn vars!
        let (arena3, spec3, stats3) = compile_and_specialize_slot(
            &obj,
            &base_env,
            &SlotPath::from_dotted("call_non_atomic"),
            DEFAULT_SPECIALIZE_FUEL,
        )
        .expect("specialize call_non_atomic");
        assert_eq!(stats3.residual_slots, 0, "{stats3:?}");
        assert!(matches!(arena3.node(spec3), IrNode::Lam { .. }));
    }

    #[test]
    fn audit_r1v_2_specializer_and_untyped_match_regressions() {
        let base_env = builtin_runtime_env();

        // Helper: verify every `IrNode::Var(db)` reachable from `root` is strictly `< depth`.
        fn assert_well_scoped(arena: &IrArena, id: IrId, depth: u32) {
            match arena.node(id) {
                IrNode::Var(db) => assert!(db < depth, "out-of-scope Var({db}) at depth {depth}"),
                IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => {
                    for &a in arena.id_slice(args) {
                        assert_well_scoped(arena, a, depth);
                    }
                }
                IrNode::Lam { params, body } => {
                    let live = arena
                        .own_slice(params)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    assert_well_scoped(arena, body, depth + live);
                }
                IrNode::Rec { params, body } => {
                    let live = arena
                        .own_slice(params)
                        .iter()
                        .filter(|&&o| o != IrOwn::Erased)
                        .count() as u32;
                    assert_well_scoped(arena, body, depth + 1 + live);
                }
                IrNode::App { fun, args, .. } => {
                    assert_well_scoped(arena, fun, depth);
                    for &a in arena.id_slice(args) {
                        assert_well_scoped(arena, a, depth);
                    }
                }
                IrNode::Let { val, body, .. } => {
                    assert_well_scoped(arena, val, depth);
                    assert_well_scoped(arena, body, depth + 1);
                }
                IrNode::Pair { fst, snd } => {
                    assert_well_scoped(arena, fst, depth);
                    assert_well_scoped(arena, snd, depth);
                }
                IrNode::LetPair {
                    own1,
                    own2,
                    scrut,
                    body,
                } => {
                    assert_well_scoped(arena, scrut, depth);
                    let add = u32::from(own1 != IrOwn::Erased) + u32::from(own2 != IrOwn::Erased);
                    assert_well_scoped(arena, body, depth + add);
                }
                IrNode::Match { scrut, arms } => {
                    assert_well_scoped(arena, scrut, depth);
                    for a in arena.arm_slice(arms) {
                        let live = arena
                            .own_slice(a.field_owns)
                            .iter()
                            .filter(|&&o| o != IrOwn::Erased)
                            .count() as u32;
                        assert_well_scoped(arena, a.body, depth + live);
                    }
                }
                IrNode::If {
                    cond,
                    then_br,
                    else_br,
                } => {
                    assert_well_scoped(arena, cond, depth);
                    assert_well_scoped(arena, then_br, depth);
                    assert_well_scoped(arena, else_br, depth);
                }
                IrNode::Borrow {
                    target,
                    obs,
                    cont,
                    obs_erased,
                    ..
                } => {
                    assert_well_scoped(arena, target, depth);
                    if !obs_erased {
                        assert_well_scoped(arena, obs, depth + 1);
                    }
                    assert_well_scoped(arena, cont, depth + 1 + u32::from(!obs_erased));
                }
                IrNode::Lazy { body } | IrNode::Force(body) => {
                    assert_well_scoped(arena, body, depth);
                }
                IrNode::TryAlt { primary, fallback } => {
                    assert_well_scoped(arena, primary, depth);
                    assert_well_scoped(arena, fallback, depth);
                }
                _ => {}
            }
        }

        // 1. R1V-S2-01: Cross-slot call chain exceeding `MAX_SPECIALIZE_DEPTH` (64) with inlined
        //    outer const + closure MUST residualize env accurately (never returning raw unremapped `id`)!
        {
            let mut src = String::from("(:tx\n");
            // 25 chained helper slots: each adds 3 spec_depth frames -> 75 > MAX_SPECIALIZE_DEPTH (64)!
            src.push_str(
                "  (:introduce h0 : (:-> ($ :U64) ($ :U64) :U64) = (:lam (($c : :U64) ($x : :U64)) (:u64.add.wrap $c $x)))\n",
            );
            for i in 1..25 {
                src.push_str(&format!(
                    "  (:introduce h{i} : (:-> ($ :U64) ($ :U64) :U64) = (:lam (($c : :U64) ($x : :U64)) (:let ($y : :U64) (:u64.add.wrap $x 1) (h{} $c $y))))\n",
                    i - 1
                ));
            }
            src.push_str(
                "  (:introduce deep_cutoff : (:-> ($ :U64) :U64) = (:lam (($outer : :U64)) (:let ($c0 : :U64) 100 (h24 $c0 $outer)))))\n",
            );
            let obj = check_src(&src);
            let (arena, spec_root, _) = compile_and_specialize_slot(
                &obj,
                &base_env,
                &SlotPath::from_dotted("deep_cutoff"),
                DEFAULT_SPECIALIZE_FUEL,
            )
            .expect("R1V-S2-01: deep cutoff must succeed");
            assert_well_scoped(&arena, spec_root, 0);
            fn has_int(arena: &IrArena, id: IrId, target: u64) -> bool {
                match arena.node(id) {
                    IrNode::Int(_, v) => v == target,
                    IrNode::Lam { body, .. } | IrNode::Rec { body, .. } => {
                        has_int(arena, body, target)
                    }
                    IrNode::Let { val, body, .. } => {
                        has_int(arena, val, target) || has_int(arena, body, target)
                    }
                    IrNode::Prim { args, .. } | IrNode::Ctor { fields: args, .. } => arena
                        .id_slice(args)
                        .iter()
                        .any(|&a| has_int(arena, a, target)),
                    IrNode::App { fun, args, .. } => {
                        has_int(arena, fun, target)
                            || arena
                                .id_slice(args)
                                .iter()
                                .any(|&a| has_int(arena, a, target))
                    }
                    _ => false,
                }
            }
            assert!(
                has_int(&arena, spec_root, 100),
                "R1V-S2-01: outer const $c0=100 must be substituted inside residualized tail past depth 64"
            );
        }

        // 2. R1V-S2-02: Over-saturated call with non-atomic first arg shifts `rest_args` by `let_bindings.len()`!
        {
            let src = r#"(:tx
              (:introduce curried : (:-> ($ :U64) (:-> ($ :U64) :U64)) =
                (:lam (($a : :U64))
                  (:lam (($b : :U64)) (:u64.sub.wrap (:u64.mul.wrap $a 10) $b))))
              (:introduce caller : (:-> ($ :U64) ($ :U64) :U64) =
                (:lam (($x : :U64) ($y : :U64))
                  ((curried (:u64.add.wrap $x 3)) (:u64.add.wrap $y 5)))))"#;
            let obj = check_src(src);
            let (arena, spec_root, _) = compile_and_specialize_slot(
                &obj,
                &base_env,
                &SlotPath::from_dotted("caller"),
                DEFAULT_SPECIALIZE_FUEL,
            )
            .expect("R1V-S2-02: oversaturated call");
            assert_well_scoped(&arena, spec_root, 0);
            // Inside `Lam([x, y], Let(a = x+3, Let(b = y+5, a*10 - b)))`:
            // At `b`'s rhs (`y+5`), `a` is bound at Var(0), `y` MUST be Var(1) (NOT Var(0)!)!
            let IrNode::Lam { body, .. } = arena.node(spec_root) else {
                panic!("expected Lam");
            };
            let IrNode::Let {
                val: _a_val,
                body: inner,
                ..
            } = arena.node(body)
            else {
                panic!("expected outer Let for a");
            };
            let IrNode::Let { val: b_val, .. } = arena.node(inner) else {
                panic!("expected inner Let for b");
            };
            let IrNode::Prim { args, .. } = arena.node(b_val) else {
                panic!("expected Prim for b = y + 5");
            };
            assert_eq!(
                arena.node(arena.id_slice(args)[0]),
                IrNode::Var(1),
                "R1V-S2-02: shifted rest_arg must reference y=Var(1), NOT a=Var(0)!"
            );
        }

        // 3. R1V-S2-03: Linear `Move` variable in `Pair` + `LetPair` / `Let` MUST NOT be dropped or duplicated!
        {
            let src = r#"(:tx
              (:data :linear Tok () (Mk ($ :U64)))
              (:introduce drop_tok : (:-> (! Tok) :U64) =
                (:lam ((!t : Tok)) (:match !t Tok :U64 (:arm Mk ($v) $v))))
              (:introduce keep_move : (:-> (! Tok) :U64) =
                (:lam ((!t : Tok))
                  (:let (!p : (:sigma (!a : Tok) :U64))
                    (:pair (! !t) 9 : (:sigma (!a : Tok) :U64))
                    (:let-pair (!a $n) !p (:u64.add.wrap (drop_tok !a) $n))))))"#;
            let obj = check_src(src);
            let (arena, spec_root, stats) = compile_and_specialize_slot(
                &obj,
                &base_env,
                &SlotPath::from_dotted("keep_move"),
                DEFAULT_SPECIALIZE_FUEL,
            )
            .expect("R1V-S2-03: linear Pair/LetPair must specialize safely");
            assert_well_scoped(&arena, spec_root, 0);
            assert_eq!(
                stats.eliminated_let_pairs, 0,
                "R1V-S2-03: Pair holding Move var must NOT form KnownPair or eliminate LetPair"
            );
        }

        // 4. R1V-S2-11: (a) 30-deep chained `let` closures stay O(N^2) via `Arc<[SpecVal]>`;
        //               (b) multi-use `dup (Mk $x)` MUST NOT duplicate non-const `IrNode::Ctor`!
        {
            let mut body = String::from("(f29 $x)");
            for i in (0..30).rev() {
                let rhs = if i == 0 {
                    "(:lam (($u : :U64)) (:u64.add.wrap $u 1))".to_string()
                } else {
                    format!("(:lam (($u : :U64)) (f{} $u))", i - 1)
                };
                body = format!("(:let ($f{i} : (:-> ($ :U64) :U64)) {rhs} {body})");
            }
            // Note: local vars use `$f{i}` syntax.
            let body = body.replace("(f", "($f");
            let src = format!(
                "(:tx (:introduce chain30 : (:-> ($ :U64) :U64) = (:lam (($x : :U64)) {body})))"
            );
            let obj = check_src(&src);
            let t0 = std::time::Instant::now();
            let (arena, spec_root, _) = compile_and_specialize_slot(
                &obj,
                &base_env,
                &SlotPath::from_dotted("chain30"),
                DEFAULT_SPECIALIZE_FUEL,
            )
            .expect("R1V-S2-11a: 30-deep closure chain must not blow up");
            assert_well_scoped(&arena, spec_root, 0);
            assert!(
                t0.elapsed().as_secs_f64() < 1.0,
                "R1V-S2-11a: 30-deep closure chain took {:.2}s (expected << 1s)",
                t0.elapsed().as_secs_f64()
            );

            let src_dup = r#"(:tx
              (:data Box () (Mk ($ :U64)))
              (:introduce dup : (:-> ($ Box) (:sigma ($a : Box) Box)) =
                (:lam (($b : Box)) (:pair ($ $b) $b : (:sigma ($a : Box) Box))))
              (:introduce call_dup : (:-> ($ :U64) (:sigma ($a : Box) Box)) =
                (:lam (($x : :U64)) (dup (:ctor Box.Mk $x)))))"#;
            let obj_dup = check_src(src_dup);
            let (_, _, stats_dup) = compile_and_specialize_slot(
                &obj_dup,
                &base_env,
                &SlotPath::from_dotted("call_dup"),
                DEFAULT_SPECIALIZE_FUEL,
            )
            .expect("R1V-S2-11b: dup(Mk x)");
            assert_eq!(
                stats_dup.residual_ctors, 1,
                "R1V-S2-11b: non-const KnownCtor passed to multi-use param must emit 1 Ctor, got {}",
                stats_dup.residual_ctors
            );
        }

        // 5. R1V-S2-13: `lower_untyped_term_to_ir` strips `Usage::Zero` fields in BOTH Ctor AND Match!
        {
            let mut env = Env::new();
            env.register_inductive(
                "ZeroBox",
                vec![],
                vec![glam_kernel::CtorDecl::new(
                    "Mk",
                    vec![(Usage::Zero, Term::u64_ty()), (Usage::Many, Term::u64_ty())],
                )],
            )
            .unwrap();
            let term = Term::Match {
                scrutinee: Box::new(Term::Ctor {
                    data_name: "ZeroBox".into(),
                    ctor_idx: 0,
                    type_args: vec![],
                    fields: vec![Term::u64_val(999), Term::u64_val(42)],
                }),
                motive_arity: 0,
                ret_ty: Box::new(Term::u64_ty()),
                arms: vec![glam_kernel::MatchArm {
                    ctor_idx: 0,
                    field_count: 2,
                    body: Term::Var(0),
                }],
            };
            let mut arena = IrArena::new();
            let root = lower_untyped_term_to_ir(&env, 0, &term, &mut arena)
                .expect("R1V-S2-13: untyped lower");
            let IrNode::Match { scrut, arms } = arena.node(root) else {
                panic!("expected Match");
            };
            let ctor_field_count = match arena.node(scrut) {
                IrNode::Ctor { fields, .. } => arena.id_slice(fields).len(),
                IrNode::StaticRef(sid) => match &arena.statics[sid as usize] {
                    IrStatic::Ctor { fields, .. } => arena.id_slice(*fields).len(),
                    _ => panic!("expected static Ctor"),
                },
                other => panic!("expected Ctor scrut, got {other:?}"),
            };
            let arm_owns = arena.own_slice(arena.arm_slice(arms)[0].field_owns);
            assert_eq!(
                ctor_field_count, 1,
                "Ctor must strip Usage::Zero field -> 1 runtime field"
            );
            assert_eq!(
                arm_owns.len(),
                1,
                "R1V-S2-13: untyped Match arm must ALSO strip Usage::Zero field -> 1 runtime field"
            );
        }

        // 6. R1H-HC-06: 4,000-deep closure-capture `Let` chain MUST trip `env_work_budget`
        //    (`ResourceLimitExceeded`) cleanly instead of allocating >1 GiB of `Arc<[SpecVal]>`!
        {
            let mut arena = IrArena::new();
            let mut cur = arena.push_node(IrNode::Int(IntKind::U64, 0)).unwrap();
            let lam_body = arena.push_node(IrNode::Var(0)).unwrap();
            let lam_params = arena.push_owns(&[IrOwn::Copy]).unwrap();
            let lam_node = arena
                .push_node(IrNode::Lam {
                    params: lam_params,
                    body: lam_body,
                })
                .unwrap();
            for _ in 0..3_000 {
                cur = arena
                    .push_node(IrNode::Let {
                        own: IrOwn::Copy,
                        val: lam_node,
                        body: cur,
                    })
                    .unwrap();
            }
            let mut slots = BTreeMap::new();
            slots.insert(SlotPath::single("closure_bomb"), cur);
            let res = specialize_ir(
                &mut arena,
                cur,
                &slots,
                &HashSet::new(),
                DEFAULT_SPECIALIZE_FUEL,
            );
            assert!(
                matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
                "R1H-HC-06: 3000-deep closure capture chain must trip env_work_budget, got {res:?}"
            );
        }
    }

    #[test]
    fn audit_r2v_2_specializer_partial_app_closure_bomb() {
        // `R2V-S2-05`: 29-deep doubling partial-application chain `k_{i} = g k_{i-1} k_{i-1}`
        // MUST complete quickly in O(N) memory (Arc-shared `applied` + depth cap + iterative Drop)
        // instead of allocating 2^29 SpecVal::Closure nodes!
        let mut arena = IrArena::new();
        let p3 = arena
            .push_owns(&[IrOwn::Copy, IrOwn::Copy, IrOwn::Copy])
            .unwrap();
        let v0 = arena.push_node(IrNode::Var(0)).unwrap();
        let g_lam = arena
            .push_node(IrNode::Lam {
                params: p3,
                body: v0,
            })
            .unwrap();
        let p1 = arena.push_owns(&[IrOwn::Copy]).unwrap();
        let id_lam = arena
            .push_node(IrNode::Lam {
                params: p1,
                body: v0,
            })
            .unwrap();
        let zero = arena.push_node(IrNode::Int(IntKind::U64, 0)).unwrap();
        let app_zero_args = arena.push_ids(&[zero]).unwrap();
        let mut body = arena
            .push_node(IrNode::App {
                fun: v0,
                args: app_zero_args,
                is_tail: true,
            })
            .unwrap();
        for depth in (1..=29u32).rev() {
            // `g` is at de Bruijn index `depth` (outermost Let); previous `k_{i-1}` is `Var(0)`!
            let g_var = arena.push_node(IrNode::Var(depth)).unwrap();
            let args2 = arena.push_ids(&[v0, v0]).unwrap();
            let val = arena
                .push_node(IrNode::App {
                    fun: g_var,
                    args: args2,
                    is_tail: false,
                })
                .unwrap();
            body = arena
                .push_node(IrNode::Let {
                    own: IrOwn::Copy,
                    val,
                    body,
                })
                .unwrap();
        }
        // Bind `k0 = id_lam` and outermost `g = g_lam`.
        body = arena
            .push_node(IrNode::Let {
                own: IrOwn::Copy,
                val: id_lam,
                body,
            })
            .unwrap();
        let root = arena
            .push_node(IrNode::Let {
                own: IrOwn::Copy,
                val: g_lam,
                body,
            })
            .unwrap();
        let mut slots = BTreeMap::new();
        slots.insert(SlotPath::single("bomb"), root);
        let t0 = std::time::Instant::now();
        let res = specialize_ir(
            &mut arena,
            root,
            &slots,
            &HashSet::new(),
            DEFAULT_SPECIALIZE_FUEL,
        );
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "R2V-S2-05: doubling partial-app chain must finish in O(N) time"
        );
        assert!(
            res.is_ok() || matches!(res, Err(ObjError::ResourceLimitExceeded(_))),
            "R2V-S2-05: unexpected error: {res:?}"
        );
    }
}
