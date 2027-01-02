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
            str_intern: HashMap::new(),
            static_str_dedup: HashMap::new(),
            static_bytes_dedup: HashMap::new(),
            static_ctor_dedup: HashMap::new(),
            static_pair_dedup: HashMap::new(),
        }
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
    runtime_depth: u32,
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
            runtime_depth: 0,
        }
    }

    #[inline]
    fn push_runtime(&mut self) {
        self.locals.push(Some(self.runtime_depth));
        self.runtime_depth += 1;
    }

    #[inline]
    fn push_erased(&mut self) {
        self.locals.push(None);
    }

    #[inline]
    fn pop_local(&mut self) {
        if let Some(Some(_)) = self.locals.pop() {
            self.runtime_depth -= 1;
        }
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
                    .and_then(|dn| self.env.get_inductive(dn));
                let mut ir_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let ctor_fields = decl
                        .and_then(|d| d.ctors.get(arm.ctor_idx))
                        .map(|c| c.fields.as_slice());
                    let mut field_owns = Vec::with_capacity(arm.field_count);
                    for fi in 0..arm.field_count {
                        let fm = ctor_fields
                            .and_then(|fs| fs.get(fi))
                            .map_or(Usage::Many, |(u, _)| *u);
                        if fm == Usage::Zero {
                            self.push_erased();
                        } else {
                            self.push_runtime();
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
                // `obs` sees `&target` as a single borrowed runtime local (or erased if target erased).
                let target_erased = self.is_statically_erased(target);
                if target_erased {
                    self.push_erased();
                } else {
                    self.push_runtime();
                }
                let l_obs = if obs_erased {
                    IrId::ERASED
                } else {
                    self.lower(obs, false)?
                };
                self.pop_local();
                // `cont` sees `(target, obs_res)`.
                if target_erased {
                    self.push_erased();
                } else {
                    self.push_runtime();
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
                body,
                ..
            } => {
                let flags = self.info(term).map_or(0, |i| i.flags);
                let mut params = Vec::with_capacity(index_params.len() + 1);
                // Bind `self_rec` first (runtime slot!).
                self.push_runtime();
                for (im, _) in index_params {
                    if *im == Usage::Zero {
                        params.push(IrOwn::Erased);
                        self.push_erased();
                    } else {
                        params.push(if *im == Usage::One {
                            IrOwn::Move
                        } else {
                            IrOwn::Copy
                        });
                        self.push_runtime();
                    }
                }
                if *mult == Usage::Zero {
                    params.push(IrOwn::Erased);
                    self.push_erased();
                } else {
                    let dec_own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                        IrOwn::Move
                    } else {
                        IrOwn::Copy
                    };
                    params.push(dec_own);
                    self.push_runtime();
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
            mult, val, body, ..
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
            if is_zero {
                self.push_erased();
                frames.push(None);
            } else {
                let lval = self.lower(val, false)?;
                let own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                self.push_runtime();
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
        while let Term::Lam { mult, body, .. } = cur {
            if pushed > 0 && self.is_statically_erased(cur) {
                break;
            }
            let flags = self.info(cur).map_or(0, |i| i.flags);
            if *mult == Usage::Zero {
                params.push(IrOwn::Erased);
                self.push_erased();
            } else {
                let own = if (flags & NODE_FLAG_ARG_LINEAR) != 0 {
                    IrOwn::Move
                } else {
                    IrOwn::Copy
                };
                params.push(own);
                self.push_runtime();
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
    if let Some(out) = ind_cache_out {
        out.copy_inductives_from(&env);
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
    for path in obj.slots.keys() {
        if let Some(root) = compile_slot_to_ir(obj, base_env, path, &mut arena)? {
            roots.insert(path.clone(), root);
        }
    }
    Ok((arena, roots))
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
        let mut targets = vec![
            ("logic.glam", logic_h.clone()),
            ("elf64.glam", elf_h.clone()),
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
                    vec![crate::ParentEdge::static_parent(elf_h)],
                    &mut store,
                ),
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
}
