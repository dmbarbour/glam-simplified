//! Typed surface / specification AST (`ObjTerm`) for `glam-obj` prior to Phase 5 lowering.
//!
//! Replaces all stringly-typed `Term::Global(String)` sentinel conventions (`@prior.`, `^`,
//! `@root.`, `@new:`, `@with:`, `@match:`, `__scrut__`, `__motive__`, `arm:`, `@using:`,
//! `@bundle:`, `@bundle-var:`, `@infer`, `@auto`, `D::Ctor`, `usize::MAX`) with compiler-checked
//! Rust enum variants.
//!
//! All traversals, `Drop`, `Clone`, `PartialEq`, `Debug`, `encode`, `shift`, `try_map_refs`, and
//! `obj_term_to_kernel` are strictly iterative (`O(1)` Rust stack) so `8,192`-deep `Let` spines
//! and `256`-deep wire ASTs never overflow debug stacks.

use glam_hash::CanonicalHasher;
use glam_kernel::{
    BuiltinId, GlobalKey, IntKind, MatchArm, PrimOp, ResourceMode, Sort, Term, Usage,
};

use crate::ObjError;
use crate::path::SlotPath;

/// Typed reference to an object slot in `ObjTerm` (before Phase 5 lowering).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotRef {
    /// Late-bound `final` reference at relative lexical `depth` (`foo`, `^a.b`, `.`).
    Final { depth: usize, path: SlotPath },
    /// Cooperative `prior` reference at relative lexical `depth` (`_foo`, `^_a.b`).
    Prior { depth: usize, path: SlotPath },
    /// Internal-only root-anchored reference produced transiently during Phase 2 `relativize_term`
    /// when synthesizing a sub-object's `local_spec`.
    /// **Never wire-decodable**: smuggling `RootAnchored` via wire envelopes is unrepresentable.
    RootAnchored { is_prior: bool, path: SlotPath },
}

impl SlotRef {
    pub fn final_at(depth: usize, path: SlotPath) -> Self {
        Self::Final { depth, path }
    }

    pub fn prior_at(depth: usize, path: SlotPath) -> Self {
        Self::Prior { depth, path }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Self::Final { depth, path } => {
                h.write_u8(0).write_usize(*depth);
                path.encode(h);
            }
            Self::Prior { depth, path } => {
                h.write_u8(1).write_usize(*depth);
                path.encode(h);
            }
            Self::RootAnchored { is_prior, path } => {
                h.write_u8(2).write_bool(*is_prior);
                path.encode(h);
            }
        }
    }
}

/// Typed `final`-only schema/trait/instance reference (`:data`, `:struct`, `:using`, `:bundle`,
/// `:new`, `:with`, `:match`). `Prior` is unrepresentable in schema positions at compile time.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SchemaRef {
    /// Late-bound `final` schema/prefix reference at relative lexical `depth`.
    Final { depth: usize, path: SlotPath },
    /// Internal-only root-anchored reference produced transiently during Phase 2 `relativize_term`.
    /// **Never wire-decodable**.
    RootAnchored(SlotPath),
}

impl SchemaRef {
    pub fn final_at(depth: usize, path: SlotPath) -> Self {
        Self::Final { depth, path }
    }

    pub fn single(name: impl Into<String>) -> Self {
        Self::Final {
            depth: 0,
            path: SlotPath::single(name),
        }
    }

    pub fn from_dotted(s: &str) -> Self {
        Self::Final {
            depth: 0,
            path: SlotPath::from_dotted(s),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Self::Final { depth, path } => {
                h.write_u8(0).write_usize(*depth);
                path.encode(h);
            }
            Self::RootAnchored(path) => {
                h.write_u8(1);
                path.encode(h);
            }
        }
    }
}

/// Constructor selector inside `ObjTerm::Ctor` (replaces `D::Mk` + `usize::MAX` sentinels).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjCtorRef {
    ByIdx(usize),
    ByName(String),
}

impl ObjCtorRef {
    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Self::ByIdx(idx) => _ = h.write_u8(0).write_usize(*idx),
            Self::ByName(name) => _ = h.write_u8(1).write_str(name),
        }
    }
}

/// Positional match arm for low-level `ObjTerm::Match`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjMatchArm {
    pub ctor_idx: usize,
    pub field_count: usize,
    pub body: ObjTerm,
}

/// Surface named match arm for `ObjTerm::MatchData` (replaces `__scrut__`/`__motive__`/`arm:`
/// record encoding and dummy lambda peeling).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjNamedMatchArm {
    pub ctor_name: String,
    pub binders: Vec<Usage>,
    pub body: ObjTerm,
}

/// Typed object-specification term (stored in `SpecNode`, `SpecDelta`, `CasEnvelope`, and Phase 1–5).
#[derive(Eq)]
pub enum ObjTerm {
    // --- Core QTT terms ---
    Sort(Sort),
    Var(usize),
    Slot(SlotRef),
    Builtin(BuiltinId),
    Pi {
        mult: Usage,
        fn_mode: ResourceMode,
        param_ty: Box<ObjTerm>,
        body_ty: Box<ObjTerm>,
    },
    Lam {
        mult: Usage,
        param_ty: Box<ObjTerm>,
        body: Box<ObjTerm>,
    },
    App {
        fun: Box<ObjTerm>,
        arg: Box<ObjTerm>,
    },
    Let {
        mult: Usage,
        ty: Box<ObjTerm>,
        val: Box<ObjTerm>,
        body: Box<ObjTerm>,
    },
    Sigma {
        fst_mult: Usage,
        fst_ty: Box<ObjTerm>,
        snd_ty: Box<ObjTerm>,
    },
    Pair {
        fst_mult: Usage,
        fst: Box<ObjTerm>,
        snd: Box<ObjTerm>,
        sigma_ty: Box<ObjTerm>,
    },
    LetPair {
        pair: Box<ObjTerm>,
        body: Box<ObjTerm>,
    },
    UnitTy,
    UnitVal,
    BoolTy,
    BoolVal(bool),
    If {
        cond: Box<ObjTerm>,
        then_br: Box<ObjTerm>,
        else_br: Box<ObjTerm>,
    },
    IntTy(IntKind),
    IntVal(IntKind, u64),
    StrTy,
    StrVal(String),
    BytesTy,
    BytesVal(Vec<u8>),
    PrimOp {
        op: PrimOp,
        args: Vec<ObjTerm>,
    },
    RecordTy(Vec<(String, ObjTerm)>),
    RecordVal(Vec<(String, ObjTerm)>),
    Proj {
        expr: Box<ObjTerm>,
        field: String,
    },
    ArrayTy {
        len: Box<ObjTerm>,
        elem_ty: Box<ObjTerm>,
    },
    LazyTy(Box<ObjTerm>),
    LazyVal(Box<ObjTerm>),
    Force(Box<ObjTerm>),
    IsFlat(Box<ObjTerm>),
    FlatProof(Box<ObjTerm>),
    DataTy {
        data: SchemaRef,
        args: Vec<ObjTerm>,
    },
    Ctor {
        data: SchemaRef,
        ctor: ObjCtorRef,
        type_args: Vec<ObjTerm>,
        fields: Vec<ObjTerm>,
    },
    Match {
        scrutinee: Box<ObjTerm>,
        motive_arity: usize,
        ret_ty: Box<ObjTerm>,
        arms: Vec<ObjMatchArm>,
    },
    Rec {
        mult: Usage,
        index_params: Vec<(Usage, ObjTerm)>,
        arg_ty: Box<ObjTerm>,
        ret_ty: Box<ObjTerm>,
        body: Box<ObjTerm>,
    },
    Eq {
        ty: Box<ObjTerm>,
        lhs: Box<ObjTerm>,
        rhs: Box<ObjTerm>,
    },
    Refl {
        ty: Box<ObjTerm>,
        val: Box<ObjTerm>,
    },
    BorrowTy(Box<ObjTerm>),
    Borrow {
        target: Box<ObjTerm>,
        obs: Box<ObjTerm>,
        cont: Box<ObjTerm>,
    },
    TryAlt {
        primary: Box<ObjTerm>,
        fallback: Box<ObjTerm>,
    },

    // --- Typed object / surface elaboration constructs (lowered in Phase 5 / 5.5) ---
    /// Implicit argument / proof hole (`:_`).
    Infer,
    /// Implicit-inserting application (`(:auto callee args...)`).
    Auto {
        callee: Box<ObjTerm>,
        args: Vec<ObjTerm>,
    },
    /// Open `:struct` constructor (`(:new S (f1 v1) ...)`).
    NewStruct {
        schema: SchemaRef,
        fields: Vec<(String, ObjTerm)>,
    },
    /// Open `:struct` functional update (`(:with S base (f1 v1) ...)`).
    WithStruct {
        schema: SchemaRef,
        base: Box<ObjTerm>,
        updates: Vec<(String, ObjTerm)>,
    },
    /// Compile-time single-field linear/unique lens (`(:focus S base field (!x) body)`).
    /// `body` binds `Var(0)` = focused field and returns the updated field value.
    FocusField {
        schema: SchemaRef,
        base: Box<ObjTerm>,
        field: String,
        body: Box<ObjTerm>,
    },
    /// Compile-time multi-field sub-row lens (`(:zoom Outer base Sub (!sub) body)` or
    /// `(:zoom-pair Outer base Sub (!sub) ResTy body)`).
    ZoomStruct {
        outer: SchemaRef,
        sub: SchemaRef,
        base: Box<ObjTerm>,
        body: Box<ObjTerm>,
        result_ty: Option<Box<ObjTerm>>,
    },
    /// Compile-time disjoint linear state partition (`(:split-state Outer base Left Right ((!l) (!r)) [:borrow f &rf] body)`).
    /// `body` binds `[!l, !r]` (or `[&rf, !l, !r]` when `borrow_field.is_some()`) and returns `(:sigma (! : Left) Right)`.
    SplitState {
        outer: SchemaRef,
        left: SchemaRef,
        right: SchemaRef,
        base: Box<ObjTerm>,
        borrow_field: Option<String>,
        body: Box<ObjTerm>,
    },
    /// Surface named pattern match (`(:match D scrut [(:motive (...) ret)] ((Ctor $x ...) body) ...)`).
    MatchData {
        data: SchemaRef,
        scrutinee: Box<ObjTerm>,
        motive_arity: usize,
        ret_ty: Box<ObjTerm>,
        arms: Vec<ObjNamedMatchArm>,
    },
    /// Second-class trait bundle `Pi` binder (`(:pi [:linear] [:unique] ((:using $m : T)) body_ty)`).
    /// `guard_id` is populated internally during Phase 1/2 `EdgeMap` resolution and is never wire-encoded.
    UsingPi {
        trait_ref: SchemaRef,
        fn_mode: ResourceMode,
        body_ty: Box<ObjTerm>,
        guard_id: Option<String>,
    },
    /// Second-class trait bundle `Lam` binder (`(:lam ((:using $m : T)) body)`).
    /// `guard_id` is populated internally during Phase 1/2 `EdgeMap` resolution and is never wire-encoded.
    UsingLam {
        trait_ref: SchemaRef,
        body: Box<ObjTerm>,
        guard_id: Option<String>,
    },
    /// Second-class trait bundle instantiation (`(:bundle T Inst)`).
    /// `guard_id` / `trait_guard_id` are populated internally during Phase 1/2 `EdgeMap` resolution
    /// and are never wire-encoded.
    Bundle {
        trait_ref: SchemaRef,
        inst_ref: SchemaRef,
        guard_id: Option<String>,
        trait_guard_id: Option<String>,
    },
    /// Second-class trait bundle variable forwarding (`(:bundle T $m)`).
    /// `guard_id` is populated internally during Phase 1/2 `EdgeMap` resolution and is never wire-encoded.
    BundleVar {
        trait_ref: SchemaRef,
        var_idx: usize,
        guard_id: Option<String>,
    },
}

fn clone_leaf(t: &ObjTerm) -> Option<ObjTerm> {
    Some(match t {
        ObjTerm::Sort(s) => ObjTerm::Sort(*s),
        ObjTerm::Var(i) => ObjTerm::Var(*i),
        ObjTerm::Slot(r) => ObjTerm::Slot(r.clone()),
        ObjTerm::Builtin(b) => ObjTerm::Builtin(*b),
        ObjTerm::UnitTy => ObjTerm::UnitTy,
        ObjTerm::UnitVal => ObjTerm::UnitVal,
        ObjTerm::BoolTy => ObjTerm::BoolTy,
        ObjTerm::BoolVal(b) => ObjTerm::BoolVal(*b),
        ObjTerm::IntTy(k) => ObjTerm::IntTy(*k),
        ObjTerm::IntVal(k, n) => ObjTerm::IntVal(*k, *n),
        ObjTerm::StrTy => ObjTerm::StrTy,
        ObjTerm::StrVal(s) => ObjTerm::StrVal(s.clone()),
        ObjTerm::BytesTy => ObjTerm::BytesTy,
        ObjTerm::BytesVal(b) => ObjTerm::BytesVal(b.clone()),
        ObjTerm::Infer => ObjTerm::Infer,
        ObjTerm::Bundle {
            trait_ref,
            inst_ref,
            guard_id,
            trait_guard_id,
        } => ObjTerm::Bundle {
            trait_ref: trait_ref.clone(),
            inst_ref: inst_ref.clone(),
            guard_id: guard_id.clone(),
            trait_guard_id: trait_guard_id.clone(),
        },
        ObjTerm::BundleVar {
            trait_ref,
            var_idx,
            guard_id,
        } => ObjTerm::BundleVar {
            trait_ref: trait_ref.clone(),
            var_idx: *var_idx,
            guard_id: guard_id.clone(),
        },
        _ => return None,
    })
}

fn transform_iter(
    term: &ObjTerm,
    init: usize,
    mut on_leaf: impl FnMut(usize, &ObjTerm) -> Option<ObjTerm>,
) -> ObjTerm {
    if let Some(leaf) = on_leaf(init, term) {
        return leaf;
    }
    enum Op<'a> {
        Visit(&'a ObjTerm, usize),
        Build(&'a ObjTerm, usize),
    }
    let mut vals: Vec<ObjTerm> = Vec::new();
    let mut ops: Vec<Op<'_>> = vec![Op::Visit(term, init)];
    let mut tmp: Vec<(usize, &ObjTerm)> = Vec::new();
    while let Some(op) = ops.pop() {
        match op {
            Op::Visit(t, d) => {
                if let Some(leaf) = on_leaf(d, t) {
                    vals.push(leaf);
                } else {
                    tmp.clear();
                    let _ = t.try_visit_children(&mut |delta, c| {
                        tmp.push((d.saturating_add(delta), c));
                        Ok::<(), ()>(())
                    });
                    ops.push(Op::Build(t, tmp.len()));
                    ops.extend(tmp.drain(..).rev().map(|(nd, c)| Op::Visit(c, nd)));
                }
            }
            Op::Build(t, n) => {
                let start = vals.len() - n;
                let built = {
                    let mut it = vals.drain(start..);
                    t.map_children(&mut |_, _| it.next().unwrap())
                };
                vals.push(built);
            }
        }
    }
    vals.pop().unwrap()
}

pub(crate) fn push_obj_children<'a>(t: &'a ObjTerm, out: &mut Vec<&'a ObjTerm>) {
    out.clear();
    let _ = t.try_visit_children(&mut |_, c| {
        out.push(c);
        Ok::<(), ()>(())
    });
}

impl core::fmt::Debug for ObjTerm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use ObjTerm::*;
        const MAX_DBG_NODES: usize = 4_096;
        enum Dbg<'a> {
            T(&'a ObjTerm),
            Lit(&'static str),
        }
        let mut stack = vec![Dbg::T(self)];
        let mut ch = Vec::new();
        let mut budget = MAX_DBG_NODES;
        while let Some(item) = stack.pop() {
            match item {
                Dbg::Lit(s) => f.write_str(s)?,
                Dbg::T(_) if budget == 0 => f.write_str("...")?,
                Dbg::T(t) => {
                    budget -= 1;
                    match t {
                        Sort(s) => match s {
                            glam_kernel::Sort::Prop => f.write_str("Prop")?,
                            glam_kernel::Sort::Val(u, m) if !m.is_substructural() => {
                                write!(f, "Type({u})")?
                            }
                            other => write!(f, "Sort({other:?})")?,
                        },
                        Var(i) => write!(f, "Var({i})")?,
                        Slot(r) => write!(f, "Slot({r:?})")?,
                        Builtin(b) => write!(f, "Builtin({b:?})")?,
                        UnitTy => f.write_str("UnitTy")?,
                        UnitVal => f.write_str("UnitVal")?,
                        BoolTy => f.write_str("BoolTy")?,
                        BoolVal(b) => write!(f, "BoolVal({b})")?,
                        IntTy(k) => write!(f, "IntTy({k:?})")?,
                        IntVal(k, v) => write!(f, "IntVal({k:?}, {v})")?,
                        StrTy => f.write_str("StrTy")?,
                        StrVal(s) => write!(f, "StrVal({s:?})")?,
                        BytesTy => f.write_str("BytesTy")?,
                        BytesVal(b) => write!(f, "BytesVal({}B)", b.len())?,
                        Infer => f.write_str("Infer")?,
                        Bundle {
                            trait_ref,
                            inst_ref,
                            guard_id,
                            trait_guard_id,
                        } => write!(
                            f,
                            "Bundle({trait_ref:?}, {inst_ref:?}, {guard_id:?}, {trait_guard_id:?})"
                        )?,
                        BundleVar {
                            trait_ref, var_idx, ..
                        } => write!(f, "BundleVar({trait_ref:?}, #{var_idx})")?,
                        other => {
                            match other {
                                Pi {
                                    mult: m,
                                    fn_mode: fm,
                                    ..
                                } => {
                                    if fm.is_substructural() {
                                        write!(f, "Pi({m:?}, {fm:?}, ")?
                                    } else {
                                        write!(f, "Pi({m:?}, ")?
                                    }
                                }
                                Lam { mult: m, .. } => write!(f, "Lam({m:?}, ")?,
                                App { .. } => f.write_str("App(")?,
                                Let { mult: m, .. } => write!(f, "Let({m:?}, ")?,
                                Sigma { fst_mult: m, .. } => write!(f, "Sigma({m:?}, ")?,
                                Pair { fst_mult: m, .. } => write!(f, "Pair({m:?}, ")?,
                                LetPair { .. } => f.write_str("LetPair(")?,
                                If { .. } => f.write_str("If(")?,
                                PrimOp { op, .. } => write!(f, "PrimOp({op:?}, ")?,
                                RecordTy(_) => f.write_str("RecordTy(")?,
                                RecordVal(_) => f.write_str("RecordVal(")?,
                                Proj { field, .. } => write!(f, "Proj({field:?}, ")?,
                                ArrayTy { .. } => f.write_str("ArrayTy(")?,
                                LazyTy(_) => f.write_str("LazyTy(")?,
                                LazyVal(_) => f.write_str("LazyVal(")?,
                                Force(_) => f.write_str("Force(")?,
                                IsFlat(_) => f.write_str("IsFlat(")?,
                                FlatProof(_) => f.write_str("FlatProof(")?,
                                DataTy { data, .. } => write!(f, "DataTy({data:?}, ")?,
                                Ctor { data, ctor, .. } => write!(f, "Ctor({data:?}::{ctor:?}, ")?,
                                Match {
                                    motive_arity: 0, ..
                                } => f.write_str("Match(")?,
                                Match { motive_arity, .. } => {
                                    write!(f, "Match(m={motive_arity}, ")?
                                }
                                Rec {
                                    mult: m,
                                    index_params,
                                    ..
                                } => {
                                    if index_params.is_empty() {
                                        write!(f, "Rec({m:?}, ")?
                                    } else {
                                        write!(f, "Rec({m:?}, idx={}, ", index_params.len())?
                                    }
                                }
                                Eq { .. } => f.write_str("Eq(")?,
                                Refl { .. } => f.write_str("Refl(")?,
                                BorrowTy(_) => f.write_str("BorrowTy(")?,
                                Borrow { .. } => f.write_str("Borrow(")?,
                                TryAlt { .. } => f.write_str("TryAlt(")?,
                                Auto { .. } => f.write_str("Auto(")?,
                                NewStruct { schema, .. } => write!(f, "NewStruct({schema:?}, ")?,
                                WithStruct { schema, .. } => write!(f, "WithStruct({schema:?}, ")?,
                                FocusField { schema, field, .. } => {
                                    write!(f, "FocusField({schema:?}.{field}, ")?
                                }
                                ZoomStruct { outer, sub, .. } => {
                                    write!(f, "ZoomStruct({outer:?}->{sub:?}, ")?
                                }
                                SplitState {
                                    outer,
                                    left,
                                    right,
                                    borrow_field,
                                    ..
                                } => write!(
                                    f,
                                    "SplitState({outer:?}->{left:?}+{right:?}, borrow={borrow_field:?}, "
                                )?,
                                MatchData { data, .. } => write!(f, "MatchData({data:?}, ")?,
                                UsingPi {
                                    trait_ref, fn_mode, ..
                                } => {
                                    if fn_mode.is_substructural() {
                                        write!(f, "UsingPi({trait_ref:?}, {fn_mode:?}, ")?
                                    } else {
                                        write!(f, "UsingPi({trait_ref:?}, ")?
                                    }
                                }
                                UsingLam { trait_ref, .. } => {
                                    write!(f, "UsingLam({trait_ref:?}, ")?
                                }
                                _ => unreachable!(),
                            }
                            stack.push(Dbg::Lit(")"));
                            push_obj_children(other, &mut ch);
                            for (i, c) in ch.drain(..).enumerate().rev() {
                                stack.push(Dbg::T(c));
                                if i > 0 {
                                    stack.push(Dbg::Lit(", "));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl ObjTerm {
    /// Iterative structural equality ignoring internal Phase 1/2 `EdgeMap` provenance
    /// (`guard_id` / `trait_guard_id`) so Phase 3 contract comparisons across mounted parents
    /// and child clauses compare surface contracts cleanly (`R16-HA-03`).
    pub fn eq_ignoring_guards(&self, other: &Self) -> bool {
        self.eq_inner(other, false)
    }

    fn eq_inner(&self, other: &Self, check_guards: bool) -> bool {
        let mut stack = vec![(self, other)];
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        while let Some((a, b)) = stack.pop() {
            if core::ptr::eq(a, b) {
                continue;
            }
            if !a.same_shallow(b, check_guards) {
                return false;
            }
            if a.is_leaf() {
                continue;
            }
            push_obj_children(a, &mut ca);
            push_obj_children(b, &mut cb);
            stack.extend(ca.iter().copied().zip(cb.iter().copied()));
        }
        true
    }
}

impl PartialEq for ObjTerm {
    fn eq(&self, other: &Self) -> bool {
        self.eq_inner(other, true)
    }
}

impl Drop for ObjTerm {
    fn drop(&mut self) {
        if self.is_leaf() {
            return;
        }
        let mut stack = Vec::new();
        self.drain_children(&mut stack);
        while let Some(mut t) = stack.pop() {
            if !t.is_leaf() {
                t.drain_children(&mut stack);
            }
        }
    }
}

impl Clone for ObjTerm {
    fn clone(&self) -> Self {
        transform_iter(self, 0, |_, t| clone_leaf(t))
    }
}

impl ObjTerm {
    /// Convenience constructor for a `final` slot reference at `depth = 0` from a dotted path.
    pub fn slot(dotted: &str) -> Self {
        ObjTerm::Slot(SlotRef::Final {
            depth: 0,
            path: SlotPath::from_dotted(dotted),
        })
    }

    pub fn slot_final(depth: usize, path: SlotPath) -> Self {
        ObjTerm::Slot(SlotRef::Final { depth, path })
    }

    pub fn slot_prior(depth: usize, path: SlotPath) -> Self {
        ObjTerm::Slot(SlotRef::Prior { depth, path })
    }

    pub const fn builtin(b: BuiltinId) -> Self {
        ObjTerm::Builtin(b)
    }

    pub const fn u64_ty() -> Self {
        ObjTerm::IntTy(IntKind::U64)
    }
    pub const fn u64_val(n: u64) -> Self {
        ObjTerm::IntVal(IntKind::U64, n)
    }
    pub const fn u32_ty() -> Self {
        ObjTerm::IntTy(IntKind::U32)
    }
    pub const fn u32_val(n: u32) -> Self {
        ObjTerm::IntVal(IntKind::U32, n as u64)
    }
    pub const fn u8_ty() -> Self {
        ObjTerm::IntTy(IntKind::U8)
    }
    pub const fn sort(s: Sort) -> Self {
        ObjTerm::Sort(s)
    }
    pub const fn prop() -> Self {
        ObjTerm::Sort(Sort::Prop)
    }
    pub const fn type_u(u: u32) -> Self {
        ObjTerm::Sort(Sort::Val(u, ResourceMode::UNRESTRICTED))
    }
    pub const fn val_sort(u: u32, mode: ResourceMode) -> Self {
        ObjTerm::Sort(Sort::Val(u, mode))
    }
    pub const fn comp_sort(u: u32) -> Self {
        ObjTerm::Sort(Sort::Comp(u, ResourceMode::UNRESTRICTED))
    }
    pub const fn comp_sort_mode(u: u32, mode: ResourceMode) -> Self {
        ObjTerm::Sort(Sort::Comp(u, mode))
    }
    pub const fn borrow_sort(u: u32) -> Self {
        ObjTerm::Sort(Sort::Borrow(u))
    }
    pub const fn u8_val(n: u8) -> Self {
        ObjTerm::IntVal(IntKind::U8, n as u64)
    }
    pub fn pi(mult: Usage, p: ObjTerm, b: ObjTerm) -> Self {
        Self::pi_mode(mult, ResourceMode::UNRESTRICTED, p, b)
    }
    pub fn pi_mode(mult: Usage, fn_mode: ResourceMode, p: ObjTerm, b: ObjTerm) -> Self {
        ObjTerm::Pi {
            mult,
            fn_mode,
            param_ty: p.into(),
            body_ty: b.into(),
        }
    }
    pub fn arrow(mult: Usage, p: ObjTerm, r: ObjTerm) -> Self {
        ObjTerm::pi(mult, p, r.shift(1, 0))
    }
    pub fn arrow_mode(mult: Usage, fn_mode: ResourceMode, p: ObjTerm, r: ObjTerm) -> Self {
        ObjTerm::pi_mode(mult, fn_mode, p, r.shift(1, 0))
    }
    pub fn lam(mult: Usage, p: ObjTerm, b: ObjTerm) -> Self {
        ObjTerm::Lam {
            mult,
            param_ty: p.into(),
            body: b.into(),
        }
    }
    pub fn app(f: ObjTerm, a: ObjTerm) -> Self {
        ObjTerm::App {
            fun: f.into(),
            arg: a.into(),
        }
    }
    pub fn let_in(mult: Usage, ty: ObjTerm, val: ObjTerm, body: ObjTerm) -> Self {
        ObjTerm::Let {
            mult,
            ty: ty.into(),
            val: val.into(),
            body: body.into(),
        }
    }
    pub fn sigma(fst_mult: Usage, f: ObjTerm, s: ObjTerm) -> Self {
        ObjTerm::Sigma {
            fst_mult,
            fst_ty: f.into(),
            snd_ty: s.into(),
        }
    }
    pub fn pair(fst_mult: Usage, f: ObjTerm, s: ObjTerm, t: ObjTerm) -> Self {
        ObjTerm::Pair {
            fst_mult,
            fst: f.into(),
            snd: s.into(),
            sigma_ty: t.into(),
        }
    }
    pub fn let_pair(p: ObjTerm, b: ObjTerm) -> Self {
        ObjTerm::LetPair {
            pair: p.into(),
            body: b.into(),
        }
    }
    pub fn prim(op: PrimOp, args: Vec<ObjTerm>) -> Self {
        ObjTerm::PrimOp { op, args }
    }
    pub fn proj(e: ObjTerm, f: impl Into<String>) -> Self {
        ObjTerm::Proj {
            expr: e.into(),
            field: f.into(),
        }
    }
    pub fn array_ty(l: ObjTerm, e: ObjTerm) -> Self {
        ObjTerm::ArrayTy {
            len: l.into(),
            elem_ty: e.into(),
        }
    }
    pub fn lazy_ty(t: ObjTerm) -> Self {
        ObjTerm::LazyTy(t.into())
    }
    pub fn lazy_val(t: ObjTerm) -> Self {
        ObjTerm::LazyVal(t.into())
    }
    pub fn force(t: ObjTerm) -> Self {
        ObjTerm::Force(t.into())
    }
    pub fn is_flat(t: ObjTerm) -> Self {
        ObjTerm::IsFlat(t.into())
    }
    pub fn flat_proof(t: ObjTerm) -> Self {
        ObjTerm::FlatProof(t.into())
    }
    pub fn eq(t: ObjTerm, l: ObjTerm, r: ObjTerm) -> Self {
        ObjTerm::Eq {
            ty: t.into(),
            lhs: l.into(),
            rhs: r.into(),
        }
    }
    pub fn refl(t: ObjTerm, v: ObjTerm) -> Self {
        ObjTerm::Refl {
            ty: t.into(),
            val: v.into(),
        }
    }
    pub fn borrow_ty(t: ObjTerm) -> Self {
        ObjTerm::BorrowTy(t.into())
    }
    pub fn borrow(t: ObjTerm, o: ObjTerm, c: ObjTerm) -> Self {
        ObjTerm::Borrow {
            target: t.into(),
            obs: o.into(),
            cont: c.into(),
        }
    }
    pub fn try_alt(p: ObjTerm, f: ObjTerm) -> Self {
        ObjTerm::TryAlt {
            primary: p.into(),
            fallback: f.into(),
        }
    }

    #[inline]
    pub fn node_weight(&self) -> usize {
        match self {
            ObjTerm::StrVal(s) => 1usize.saturating_add(s.len() / 64),
            ObjTerm::BytesVal(b) => 1usize.saturating_add(b.len() / 64),
            _ => 1,
        }
    }

    pub fn is_leaf(&self) -> bool {
        matches!(
            self,
            ObjTerm::Sort(_)
                | ObjTerm::Var(_)
                | ObjTerm::Slot(_)
                | ObjTerm::Builtin(_)
                | ObjTerm::UnitTy
                | ObjTerm::UnitVal
                | ObjTerm::BoolTy
                | ObjTerm::BoolVal(_)
                | ObjTerm::IntTy(_)
                | ObjTerm::IntVal(_, _)
                | ObjTerm::StrTy
                | ObjTerm::StrVal(_)
                | ObjTerm::BytesTy
                | ObjTerm::BytesVal(_)
                | ObjTerm::Infer
                | ObjTerm::Bundle { .. }
                | ObjTerm::BundleVar { .. }
        )
    }

    /// Shift free de Bruijn indices `>= cutoff` by `delta` (`O(1)` Rust stack).
    pub fn shift(&self, delta: isize, cutoff: usize) -> ObjTerm {
        transform_iter(self, cutoff, |cut, t| match t {
            ObjTerm::Var(i) if *i >= cut => Some(ObjTerm::Var(if delta >= 0 {
                i.saturating_add(delta as usize)
            } else {
                i.saturating_sub(delta.unsigned_abs())
            })),
            ObjTerm::BundleVar {
                trait_ref,
                var_idx,
                guard_id,
            } if *var_idx >= cut => Some(ObjTerm::BundleVar {
                trait_ref: trait_ref.clone(),
                var_idx: if delta >= 0 {
                    var_idx.saturating_add(delta as usize)
                } else {
                    var_idx.saturating_sub(delta.unsigned_abs())
                },
                guard_id: guard_id.clone(),
            }),
            _ => clone_leaf(t),
        })
    }

    /// Replace free `Var(0)` with `Var(target_var)` and shift all outer free `Var(k >= 1)`
    /// by `+outer_shift - 1` (`Var(k) -> Var(k - 1 + outer_shift)`), in `O(1)` Rust stack.
    pub fn remap_var0_and_shift(&self, target_var: usize, outer_shift: usize) -> ObjTerm {
        transform_iter(self, 0, |cut, t| match t {
            ObjTerm::Var(i) if *i == cut => Some(ObjTerm::Var(cut.saturating_add(target_var))),
            ObjTerm::Var(i) if *i > cut => Some(ObjTerm::Var((*i - 1).saturating_add(outer_shift))),
            ObjTerm::BundleVar {
                trait_ref,
                var_idx,
                guard_id,
            } if *var_idx > cut => Some(ObjTerm::BundleVar {
                trait_ref: trait_ref.clone(),
                var_idx: (*var_idx - 1).saturating_add(outer_shift),
                guard_id: guard_id.clone(),
            }),
            _ => clone_leaf(t),
        })
    }

    pub fn map_children<'a>(
        &'a self,
        f: &mut impl FnMut(usize, &'a ObjTerm) -> ObjTerm,
    ) -> ObjTerm {
        use ObjTerm::*;
        fn mv<'a>(
            f: &mut impl FnMut(usize, &'a ObjTerm) -> ObjTerm,
            ts: &'a [ObjTerm],
        ) -> Vec<ObjTerm> {
            ts.iter().map(|a| f(0, a)).collect()
        }
        fn mf<'a>(
            f: &mut impl FnMut(usize, &'a ObjTerm) -> ObjTerm,
            fs: &'a [(String, ObjTerm)],
        ) -> Vec<(String, ObjTerm)> {
            fs.iter().map(|(k, v)| (k.clone(), f(0, v))).collect()
        }
        match self {
            Pi {
                mult: m,
                fn_mode: fm,
                param_ty: p,
                body_ty: b,
            } => Self::pi_mode(*m, *fm, f(0, p), f(1, b)),
            Lam {
                mult: m,
                param_ty: p,
                body: b,
            } => Self::lam(*m, f(0, p), f(1, b)),
            App { fun, arg } => Self::app(f(0, fun), f(0, arg)),
            Let {
                mult: m,
                ty,
                val,
                body,
            } => Self::let_in(*m, f(0, ty), f(0, val), f(1, body)),
            Sigma {
                fst_mult: m,
                fst_ty: a,
                snd_ty: b,
            } => Self::sigma(*m, f(0, a), f(1, b)),
            Pair {
                fst_mult: m,
                fst,
                snd,
                sigma_ty: t,
            } => Self::pair(*m, f(0, fst), f(0, snd), f(0, t)),
            LetPair { pair, body } => Self::let_pair(f(0, pair), f(2, body)),
            If {
                cond: c,
                then_br: t,
                else_br: e,
            } => If {
                cond: f(0, c).into(),
                then_br: f(0, t).into(),
                else_br: f(0, e).into(),
            },
            PrimOp { op, args } => Self::prim(*op, mv(f, args)),
            RecordTy(fs) => RecordTy(mf(f, fs)),
            RecordVal(fs) => RecordVal(mf(f, fs)),
            Proj { expr, field } => Self::proj(f(0, expr), field.clone()),
            ArrayTy { len, elem_ty } => Self::array_ty(f(0, len), f(0, elem_ty)),
            LazyTy(t) => Self::lazy_ty(f(0, t)),
            LazyVal(t) => Self::lazy_val(f(0, t)),
            Force(t) => Self::force(f(0, t)),
            IsFlat(t) => Self::is_flat(f(0, t)),
            FlatProof(t) => Self::flat_proof(f(0, t)),
            DataTy { data, args } => DataTy {
                data: data.clone(),
                args: mv(f, args),
            },
            Ctor {
                data,
                ctor,
                type_args,
                fields,
            } => Ctor {
                data: data.clone(),
                ctor: ctor.clone(),
                type_args: mv(f, type_args),
                fields: mv(f, fields),
            },
            Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => Match {
                scrutinee: f(0, scrutinee).into(),
                motive_arity: *motive_arity,
                ret_ty: f(*motive_arity, ret_ty).into(),
                arms: arms
                    .iter()
                    .map(|a| ObjMatchArm {
                        ctor_idx: a.ctor_idx,
                        field_count: a.field_count,
                        body: f(a.field_count, &a.body),
                    })
                    .collect(),
            },
            Rec {
                mult,
                index_params,
                arg_ty,
                ret_ty,
                body,
            } => {
                let q = index_params.len();
                let ip = index_params
                    .iter()
                    .enumerate()
                    .map(|(j, (u, t))| (*u, f(j, t)))
                    .collect();
                Rec {
                    mult: *mult,
                    index_params: ip,
                    arg_ty: f(q, arg_ty).into(),
                    ret_ty: f(q + 1, ret_ty).into(),
                    body: f(q + 2, body).into(),
                }
            }
            Eq { ty, lhs, rhs } => Self::eq(f(0, ty), f(0, lhs), f(0, rhs)),
            Refl { ty, val } => Self::refl(f(0, ty), f(0, val)),
            BorrowTy(t) => Self::borrow_ty(f(0, t)),
            Borrow { target, obs, cont } => Self::borrow(f(0, target), f(1, obs), f(2, cont)),
            TryAlt { primary, fallback } => Self::try_alt(f(0, primary), f(0, fallback)),
            Auto { callee, args } => Auto {
                callee: f(0, callee).into(),
                args: mv(f, args),
            },
            NewStruct { schema, fields } => NewStruct {
                schema: schema.clone(),
                fields: mf(f, fields),
            },
            WithStruct {
                schema,
                base,
                updates,
            } => WithStruct {
                schema: schema.clone(),
                base: f(0, base).into(),
                updates: mf(f, updates),
            },
            FocusField {
                schema,
                base,
                field,
                body,
            } => FocusField {
                schema: schema.clone(),
                base: f(0, base).into(),
                field: field.clone(),
                body: f(1, body).into(),
            },
            ZoomStruct {
                outer,
                sub,
                base,
                body,
                result_ty,
            } => ZoomStruct {
                outer: outer.clone(),
                sub: sub.clone(),
                base: f(0, base).into(),
                body: f(1, body).into(),
                result_ty: result_ty.as_ref().map(|r| f(0, r).into()),
            },
            SplitState {
                outer,
                left,
                right,
                base,
                borrow_field,
                body,
            } => SplitState {
                outer: outer.clone(),
                left: left.clone(),
                right: right.clone(),
                base: f(0, base).into(),
                borrow_field: borrow_field.clone(),
                body: f(2 + usize::from(borrow_field.is_some()), body).into(),
            },
            MatchData {
                data,
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => MatchData {
                data: data.clone(),
                scrutinee: f(0, scrutinee).into(),
                motive_arity: *motive_arity,
                ret_ty: f(*motive_arity, ret_ty).into(),
                arms: arms
                    .iter()
                    .map(|a| ObjNamedMatchArm {
                        ctor_name: a.ctor_name.clone(),
                        binders: a.binders.clone(),
                        body: f(a.binders.len(), &a.body),
                    })
                    .collect(),
            },
            UsingPi {
                trait_ref,
                fn_mode,
                body_ty,
                guard_id,
            } => UsingPi {
                trait_ref: trait_ref.clone(),
                fn_mode: *fn_mode,
                body_ty: f(1, body_ty).into(),
                guard_id: guard_id.clone(),
            },
            UsingLam {
                trait_ref,
                body,
                guard_id,
            } => UsingLam {
                trait_ref: trait_ref.clone(),
                body: f(1, body).into(),
                guard_id: guard_id.clone(),
            },
            leaf => leaf.clone(),
        }
    }

    pub fn try_visit_children<'a, E>(
        &'a self,
        f: &mut impl FnMut(usize, &'a ObjTerm) -> Result<(), E>,
    ) -> Result<(), E> {
        use ObjTerm::*;
        match self {
            Pi {
                param_ty: a,
                body_ty: b,
                ..
            }
            | Lam {
                param_ty: a,
                body: b,
                ..
            }
            | Sigma {
                fst_ty: a,
                snd_ty: b,
                ..
            } => {
                f(0, a)?;
                f(1, b)
            }
            App { fun: a, arg: b }
            | ArrayTy { len: a, elem_ty: b }
            | Refl { ty: a, val: b }
            | TryAlt {
                primary: a,
                fallback: b,
            } => {
                f(0, a)?;
                f(0, b)
            }
            Let {
                ty: a,
                val: b,
                body: c,
                ..
            } => {
                f(0, a)?;
                f(0, b)?;
                f(1, c)
            }
            Pair {
                fst: a,
                snd: b,
                sigma_ty: c,
                ..
            }
            | If {
                cond: a,
                then_br: b,
                else_br: c,
            }
            | Eq {
                ty: a,
                lhs: b,
                rhs: c,
            } => {
                f(0, a)?;
                f(0, b)?;
                f(0, c)
            }
            LetPair { pair: a, body: b } => {
                f(0, a)?;
                f(2, b)
            }
            Proj { expr: a, .. }
            | LazyTy(a)
            | LazyVal(a)
            | Force(a)
            | IsFlat(a)
            | FlatProof(a)
            | BorrowTy(a) => f(0, a),
            UsingPi { body_ty: b, .. } | UsingLam { body: b, .. } => f(1, b),
            PrimOp { args, .. } | DataTy { args, .. } => args.iter().try_for_each(|a| f(0, a)),
            RecordTy(fs) | RecordVal(fs) | NewStruct { fields: fs, .. } => {
                fs.iter().try_for_each(|(_, v)| f(0, v))
            }
            WithStruct { base, updates, .. } => {
                f(0, base)?;
                updates.iter().try_for_each(|(_, v)| f(0, v))
            }
            FocusField { base, body, .. } => {
                f(0, base)?;
                f(1, body)
            }
            ZoomStruct {
                base,
                body,
                result_ty,
                ..
            } => {
                f(0, base)?;
                f(1, body)?;
                if let Some(r) = result_ty {
                    f(0, r)?;
                }
                Ok(())
            }
            SplitState {
                base,
                borrow_field,
                body,
                ..
            } => {
                f(0, base)?;
                f(2 + usize::from(borrow_field.is_some()), body)
            }
            Auto { callee, args } => {
                f(0, callee)?;
                args.iter().try_for_each(|a| f(0, a))
            }
            Ctor {
                type_args, fields, ..
            } => type_args.iter().chain(fields).try_for_each(|a| f(0, a)),
            Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                f(0, scrutinee)?;
                f(*motive_arity, ret_ty)?;
                arms.iter().try_for_each(|a| f(a.field_count, &a.body))
            }
            MatchData {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
                ..
            } => {
                f(0, scrutinee)?;
                f(*motive_arity, ret_ty)?;
                arms.iter().try_for_each(|a| f(a.binders.len(), &a.body))
            }
            Rec {
                index_params,
                arg_ty: a,
                ret_ty: b,
                body: c,
                ..
            } => {
                let q = index_params.len();
                for (j, (_, ity)) in index_params.iter().enumerate() {
                    f(j, ity)?;
                }
                f(q, a)?;
                f(q + 1, b)?;
                f(q + 2, c)
            }
            Borrow {
                target: a,
                obs: b,
                cont: c,
            } => {
                f(0, a)?;
                f(1, b)?;
                f(2, c)
            }
            _ => Ok(()),
        }
    }

    fn same_shallow(&self, other: &Self, check_guards: bool) -> bool {
        use ObjTerm::*;
        if core::mem::discriminant(self) != core::mem::discriminant(other) {
            return false;
        }
        match (self, other) {
            (Sort(a), Sort(b)) => a == b,
            (Var(a), Var(b)) => a == b,
            (Slot(a), Slot(b)) => a == b,
            (Builtin(a), Builtin(b)) => a == b,
            (StrVal(a), StrVal(b)) => a == b,
            (
                Pi {
                    mult: a,
                    fn_mode: fa,
                    ..
                },
                Pi {
                    mult: b,
                    fn_mode: fb,
                    ..
                },
            ) => a == b && fa == fb,
            (Lam { mult: a, .. }, Lam { mult: b, .. })
            | (Let { mult: a, .. }, Let { mult: b, .. })
            | (Sigma { fst_mult: a, .. }, Sigma { fst_mult: b, .. })
            | (Pair { fst_mult: a, .. }, Pair { fst_mult: b, .. }) => a == b,
            (
                Rec {
                    mult: a,
                    index_params: ia,
                    ..
                },
                Rec {
                    mult: b,
                    index_params: ib,
                    ..
                },
            ) => {
                a == b
                    && ia.len() == ib.len()
                    && ia.iter().zip(ib).all(|((u1, _), (u2, _))| u1 == u2)
            }
            (BoolVal(a), BoolVal(b)) => a == b,
            (IntTy(a), IntTy(b)) => a == b,
            (IntVal(k1, v1), IntVal(k2, v2)) => k1 == k2 && k1.normalize(*v1) == k2.normalize(*v2),
            (BytesVal(a), BytesVal(b)) => a == b,
            (PrimOp { op: o1, args: a1 }, PrimOp { op: o2, args: a2 }) => {
                o1 == o2 && a1.len() == a2.len()
            }
            (RecordTy(a), RecordTy(b)) | (RecordVal(a), RecordVal(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|((k1, _), (k2, _))| k1 == k2)
            }
            (Proj { field: a, .. }, Proj { field: b, .. }) => a == b,
            (DataTy { data: d1, args: a1 }, DataTy { data: d2, args: a2 }) => {
                d1 == d2 && a1.len() == a2.len()
            }
            (
                Ctor {
                    data: d1,
                    ctor: c1,
                    type_args: t1,
                    fields: f1,
                },
                Ctor {
                    data: d2,
                    ctor: c2,
                    type_args: t2,
                    fields: f2,
                },
            ) => d1 == d2 && c1 == c2 && t1.len() == t2.len() && f1.len() == f2.len(),
            (
                Match {
                    motive_arity: m1,
                    arms: a,
                    ..
                },
                Match {
                    motive_arity: m2,
                    arms: b,
                    ..
                },
            ) => {
                m1 == m2
                    && a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.ctor_idx == y.ctor_idx && x.field_count == y.field_count)
            }
            (Auto { args: a, .. }, Auto { args: b, .. }) => a.len() == b.len(),
            (
                NewStruct {
                    schema: s1,
                    fields: f1,
                },
                NewStruct {
                    schema: s2,
                    fields: f2,
                },
            ) => {
                s1 == s2
                    && f1.len() == f2.len()
                    && f1.iter().zip(f2).all(|((k1, _), (k2, _))| k1 == k2)
            }
            (
                WithStruct {
                    schema: s1,
                    updates: u1,
                    ..
                },
                WithStruct {
                    schema: s2,
                    updates: u2,
                    ..
                },
            ) => {
                s1 == s2
                    && u1.len() == u2.len()
                    && u1.iter().zip(u2).all(|((k1, _), (k2, _))| k1 == k2)
            }
            (
                FocusField {
                    schema: s1,
                    field: f1,
                    ..
                },
                FocusField {
                    schema: s2,
                    field: f2,
                    ..
                },
            ) => s1 == s2 && f1 == f2,
            (
                ZoomStruct {
                    outer: o1,
                    sub: s1,
                    result_ty: r1,
                    ..
                },
                ZoomStruct {
                    outer: o2,
                    sub: s2,
                    result_ty: r2,
                    ..
                },
            ) => o1 == o2 && s1 == s2 && r1.is_some() == r2.is_some(),
            (
                SplitState {
                    outer: o1,
                    left: l1,
                    right: r1,
                    borrow_field: b1,
                    ..
                },
                SplitState {
                    outer: o2,
                    left: l2,
                    right: r2,
                    borrow_field: b2,
                    ..
                },
            ) => o1 == o2 && l1 == l2 && r1 == r2 && b1 == b2,
            (
                MatchData {
                    data: d1,
                    motive_arity: m1,
                    arms: a1,
                    ..
                },
                MatchData {
                    data: d2,
                    motive_arity: m2,
                    arms: a2,
                    ..
                },
            ) => {
                d1 == d2
                    && m1 == m2
                    && a1.len() == a2.len()
                    && a1
                        .iter()
                        .zip(a2)
                        .all(|(x, y)| x.ctor_name == y.ctor_name && x.binders == y.binders)
            }
            (
                UsingPi {
                    trait_ref: a,
                    fn_mode: fa,
                    guard_id: ga,
                    ..
                },
                UsingPi {
                    trait_ref: b,
                    fn_mode: fb,
                    guard_id: gb,
                    ..
                },
            ) => a == b && fa == fb && (!check_guards || ga == gb),
            (
                UsingLam {
                    trait_ref: a,
                    guard_id: ga,
                    ..
                },
                UsingLam {
                    trait_ref: b,
                    guard_id: gb,
                    ..
                },
            ) => a == b && (!check_guards || ga == gb),
            (
                Bundle {
                    trait_ref: t1,
                    inst_ref: i1,
                    guard_id: g1,
                    trait_guard_id: tg1,
                },
                Bundle {
                    trait_ref: t2,
                    inst_ref: i2,
                    guard_id: g2,
                    trait_guard_id: tg2,
                },
            ) => t1 == t2 && i1 == i2 && (!check_guards || (g1 == g2 && tg1 == tg2)),
            (
                BundleVar {
                    trait_ref: t1,
                    var_idx: v1,
                    guard_id: g1,
                },
                BundleVar {
                    trait_ref: t2,
                    var_idx: v2,
                    guard_id: g2,
                },
            ) => t1 == t2 && v1 == v2 && (!check_guards || g1 == g2),
            _ => true,
        }
    }

    fn drain_children(&mut self, out: &mut Vec<ObjTerm>) {
        use ObjTerm::*;
        let mut take = |b: &mut Box<ObjTerm>| out.push(core::mem::replace(&mut **b, UnitVal));
        match self {
            Pi {
                param_ty: a,
                body_ty: b,
                ..
            }
            | Lam {
                param_ty: a,
                body: b,
                ..
            }
            | Sigma {
                fst_ty: a,
                snd_ty: b,
                ..
            }
            | App { fun: a, arg: b }
            | ArrayTy { len: a, elem_ty: b }
            | Refl { ty: a, val: b }
            | TryAlt {
                primary: a,
                fallback: b,
            }
            | LetPair { pair: a, body: b } => {
                take(a);
                take(b);
            }
            Let {
                ty: a,
                val: b,
                body: c,
                ..
            }
            | Pair {
                fst: a,
                snd: b,
                sigma_ty: c,
                ..
            }
            | If {
                cond: a,
                then_br: b,
                else_br: c,
            }
            | Eq {
                ty: a,
                lhs: b,
                rhs: c,
            }
            | Borrow {
                target: a,
                obs: b,
                cont: c,
            } => {
                take(a);
                take(b);
                take(c);
            }
            Rec {
                index_params,
                arg_ty: a,
                ret_ty: b,
                body: c,
                ..
            } => {
                take(a);
                take(b);
                take(c);
                out.extend(index_params.drain(..).map(|(_, t)| t));
            }
            Proj { expr: a, .. }
            | LazyTy(a)
            | LazyVal(a)
            | Force(a)
            | IsFlat(a)
            | FlatProof(a)
            | BorrowTy(a)
            | UsingPi { body_ty: a, .. }
            | UsingLam { body: a, .. } => take(a),
            PrimOp { args, .. } | DataTy { args, .. } => out.append(args),
            Auto { callee, args } => {
                take(callee);
                out.append(args);
            }
            RecordTy(fs) | RecordVal(fs) | NewStruct { fields: fs, .. } => {
                out.extend(fs.drain(..).map(|(_, v)| v))
            }
            WithStruct { base, updates, .. } => {
                take(base);
                out.extend(updates.drain(..).map(|(_, v)| v));
            }
            FocusField { base, body, .. } | SplitState { base, body, .. } => {
                take(base);
                take(body);
            }
            ZoomStruct {
                base,
                body,
                result_ty,
                ..
            } => {
                take(base);
                take(body);
                if let Some(r) = result_ty {
                    take(r);
                }
            }
            Ctor {
                type_args, fields, ..
            } => {
                out.append(type_args);
                out.append(fields);
            }
            Match {
                scrutinee,
                ret_ty,
                arms,
                ..
            } => {
                take(scrutinee);
                take(ret_ty);
                out.extend(arms.drain(..).map(|a| a.body));
            }
            MatchData {
                scrutinee,
                ret_ty,
                arms,
                ..
            } => {
                take(scrutinee);
                take(ret_ty);
                out.extend(arms.drain(..).map(|a| a.body));
            }
            _ => {}
        }
    }

    /// Single shared `O(1)`-stack iterative mapper rewriting all `SlotRef`s, leaf `SchemaRef`s,
    /// and directory-guarded trait/bundle `SchemaRef`s (`UsingPi`/`UsingLam`/`Bundle`/`BundleVar`)
    /// across an `ObjTerm` (powering Phase 1 `EdgeMap` mapping, Phase 2 `remount_local_term`,
    /// and Phase 2 `relativize_term` with zero duplicated traversal logic, `R15-S2-02`).
    pub fn try_map_refs<E>(
        &self,
        mut on_slot: impl FnMut(&SlotRef) -> Result<SlotRef, E>,
        mut on_schema: impl FnMut(&SchemaRef) -> Result<SchemaRef, E>,
        mut on_guarded_dir: impl FnMut(
            &SchemaRef,
            Option<&str>,
        ) -> Result<(SchemaRef, Option<String>), E>,
    ) -> Result<ObjTerm, E> {
        enum Op<'a> {
            Visit(&'a ObjTerm),
            Build(&'a ObjTerm, usize),
        }
        let mut vals: Vec<ObjTerm> = Vec::new();
        let mut ops: Vec<Op<'_>> = vec![Op::Visit(self)];
        let mut tmp: Vec<&ObjTerm> = Vec::new();
        while let Some(op) = ops.pop() {
            match op {
                Op::Visit(cur) => match cur {
                    ObjTerm::Slot(sr) => vals.push(ObjTerm::Slot(on_slot(sr)?)),
                    ObjTerm::Bundle {
                        trait_ref,
                        inst_ref,
                        guard_id,
                        trait_guard_id,
                    } => {
                        let (mt, mtg) = on_guarded_dir(trait_ref, trait_guard_id.as_deref())?;
                        let (mi, mig) = on_guarded_dir(inst_ref, guard_id.as_deref())?;
                        vals.push(ObjTerm::Bundle {
                            trait_ref: mt,
                            inst_ref: mi,
                            guard_id: mig,
                            trait_guard_id: mtg,
                        });
                    }
                    ObjTerm::BundleVar {
                        trait_ref,
                        var_idx,
                        guard_id,
                    } => {
                        let (mt, mg) = on_guarded_dir(trait_ref, guard_id.as_deref())?;
                        vals.push(ObjTerm::BundleVar {
                            trait_ref: mt,
                            var_idx: *var_idx,
                            guard_id: mg,
                        });
                    }
                    _ if cur.is_leaf() => vals.push(cur.clone()),
                    _ => {
                        push_obj_children(cur, &mut tmp);
                        ops.push(Op::Build(cur, tmp.len()));
                        ops.extend(tmp.drain(..).rev().map(Op::Visit));
                    }
                },
                Op::Build(cur, n) => {
                    let start = vals.len() - n;
                    let mut it = vals.drain(start..);
                    let mut built = cur.map_children(&mut |_, _| it.next().unwrap());
                    drop(it);
                    match &mut built {
                        ObjTerm::DataTy { data, .. }
                        | ObjTerm::Ctor { data, .. }
                        | ObjTerm::MatchData { data, .. } => {
                            *data = on_schema(data)?;
                        }
                        ObjTerm::NewStruct { schema, .. }
                        | ObjTerm::WithStruct { schema, .. }
                        | ObjTerm::FocusField { schema, .. } => {
                            *schema = on_schema(schema)?;
                        }
                        ObjTerm::ZoomStruct { outer, sub, .. } => {
                            *outer = on_schema(outer)?;
                            *sub = on_schema(sub)?;
                        }
                        ObjTerm::SplitState {
                            outer, left, right, ..
                        } => {
                            *outer = on_schema(outer)?;
                            *left = on_schema(left)?;
                            *right = on_schema(right)?;
                        }
                        ObjTerm::UsingPi {
                            trait_ref,
                            guard_id,
                            ..
                        }
                        | ObjTerm::UsingLam {
                            trait_ref,
                            guard_id,
                            ..
                        } => {
                            let (mt, mg) = on_guarded_dir(trait_ref, guard_id.as_deref())?;
                            *trait_ref = mt;
                            *guard_id = mg;
                        }
                        _ => {}
                    }
                    vals.push(built);
                }
            }
        }
        Ok(vals.pop().unwrap())
    }

    /// Encode canonically into `CanonicalHasher` (`O(1)` Rust stack).
    pub fn encode(&self, h: &mut CanonicalHasher) {
        use ObjTerm::*;
        enum Enc<'a> {
            T(&'a ObjTerm),
            S(&'a str),
            U(usize),
            Usages(&'a [Usage]),
        }
        let mut stack: Vec<Enc<'_>> = vec![Enc::T(self)];
        let mut tmp: Vec<&ObjTerm> = Vec::new();
        while let Some(item) = stack.pop() {
            match item {
                Enc::S(s) => _ = h.write_str(s),
                Enc::U(n) => _ = h.write_usize(n),
                Enc::Usages(us) => {
                    h.write_usize(us.len());
                    for u in us {
                        h.write_u8(u.tag());
                    }
                }
                Enc::T(cur) => match cur {
                    Sort(s) => match s {
                        glam_kernel::Sort::Val(u, m) if !m.is_substructural() => {
                            _ = h.write_u8(0).write_u32(*u);
                        }
                        glam_kernel::Sort::Prop => _ = h.write_u8(1),
                        glam_kernel::Sort::Val(u, m) => {
                            _ = h.write_u8(51).write_u32(*u).write_u8(m.tag());
                        }
                        glam_kernel::Sort::Comp(u, m) if !m.is_substructural() => {
                            _ = h.write_u8(52).write_u32(*u);
                        }
                        glam_kernel::Sort::Comp(u, m) => {
                            _ = h.write_u8(54).write_u32(*u).write_u8(m.tag());
                        }
                        glam_kernel::Sort::Borrow(u) => _ = h.write_u8(53).write_u32(*u),
                    },
                    Var(i) => _ = h.write_u8(2).write_usize(*i),
                    Slot(r) => {
                        h.write_u8(3);
                        r.encode(h);
                    }
                    Builtin(b) => _ = h.write_u8(41).write_u32(b.tag() as u32),
                    UnitTy => _ = h.write_u8(11),
                    UnitVal => _ = h.write_u8(12),
                    BoolTy => _ = h.write_u8(13),
                    BoolVal(b) => _ = h.write_u8(14).write_bool(*b),
                    IntTy(k) => _ = h.write_u8(16).write_u8(k.tag()),
                    IntVal(k, n) => _ = h.write_u8(17).write_u8(k.tag()).write_u64(k.normalize(*n)),
                    StrTy => _ = h.write_u8(20),
                    StrVal(s) => _ = h.write_u8(21).write_str(s),
                    BytesTy => _ = h.write_u8(22),
                    BytesVal(b) => _ = h.write_u8(23).write_bytes(b),
                    Infer => _ = h.write_u8(42),
                    PrimOp { op, args } => {
                        h.write_u8(24);
                        op.encode(h);
                        h.write_usize(args.len());
                        stack.extend(args.iter().rev().map(Enc::T));
                    }
                    RecordTy(fs) | RecordVal(fs) => {
                        h.write_u8(if matches!(cur, RecordTy(_)) { 25 } else { 26 })
                            .write_usize(fs.len());
                        for (k, v) in fs.iter().rev() {
                            stack.extend([Enc::T(v), Enc::S(k)]);
                        }
                    }
                    Proj { expr, field } => {
                        h.write_u8(27);
                        stack.extend([Enc::S(field), Enc::T(expr)]);
                    }
                    DataTy { data, args } => {
                        h.write_u8(34);
                        data.encode(h);
                        h.write_usize(args.len());
                        stack.extend(args.iter().rev().map(Enc::T));
                    }
                    Ctor {
                        data,
                        ctor,
                        type_args,
                        fields,
                    } => {
                        h.write_u8(35);
                        data.encode(h);
                        ctor.encode(h);
                        h.write_usize(type_args.len());
                        stack.extend(fields.iter().rev().map(Enc::T));
                        stack.push(Enc::U(fields.len()));
                        stack.extend(type_args.iter().rev().map(Enc::T));
                    }
                    Match {
                        scrutinee,
                        motive_arity,
                        ret_ty,
                        arms,
                    } => {
                        if *motive_arity == 0 {
                            h.write_u8(36);
                        } else {
                            h.write_u8(57).write_usize(*motive_arity);
                        }
                        for arm in arms.iter().rev() {
                            stack.extend([
                                Enc::T(&arm.body),
                                Enc::U(arm.field_count),
                                Enc::U(arm.ctor_idx),
                            ]);
                        }
                        stack.extend([Enc::U(arms.len()), Enc::T(ret_ty), Enc::T(scrutinee)]);
                    }
                    Auto { callee, args } => {
                        h.write_u8(43).write_usize(args.len());
                        stack.extend(args.iter().rev().map(Enc::T));
                        stack.push(Enc::T(callee));
                    }
                    NewStruct { schema, fields } => {
                        h.write_u8(44);
                        schema.encode(h);
                        h.write_usize(fields.len());
                        for (k, v) in fields.iter().rev() {
                            stack.extend([Enc::T(v), Enc::S(k)]);
                        }
                    }
                    WithStruct {
                        schema,
                        base,
                        updates,
                    } => {
                        h.write_u8(45);
                        schema.encode(h);
                        h.write_usize(updates.len());
                        for (k, v) in updates.iter().rev() {
                            stack.extend([Enc::T(v), Enc::S(k)]);
                        }
                        stack.push(Enc::T(base));
                    }
                    FocusField {
                        schema,
                        base,
                        field,
                        body,
                    } => {
                        h.write_u8(60);
                        schema.encode(h);
                        h.write_str(field);
                        stack.push(Enc::T(body));
                        stack.push(Enc::T(base));
                    }
                    ZoomStruct {
                        outer,
                        sub,
                        base,
                        body,
                        result_ty,
                    } => {
                        h.write_u8(if result_ty.is_some() { 62 } else { 61 });
                        outer.encode(h);
                        sub.encode(h);
                        if let Some(r) = result_ty {
                            stack.push(Enc::T(r));
                        }
                        stack.push(Enc::T(body));
                        stack.push(Enc::T(base));
                    }
                    SplitState {
                        outer,
                        left,
                        right,
                        base,
                        borrow_field,
                        body,
                    } => {
                        if let Some(bf) = borrow_field {
                            h.write_u8(64);
                            outer.encode(h);
                            left.encode(h);
                            right.encode(h);
                            h.write_str(bf);
                        } else {
                            h.write_u8(63);
                            outer.encode(h);
                            left.encode(h);
                            right.encode(h);
                        }
                        stack.push(Enc::T(body));
                        stack.push(Enc::T(base));
                    }
                    MatchData {
                        data,
                        scrutinee,
                        motive_arity,
                        ret_ty,
                        arms,
                    } => {
                        if *motive_arity == 0 {
                            h.write_u8(46);
                        } else {
                            h.write_u8(58).write_usize(*motive_arity);
                        }
                        data.encode(h);
                        for arm in arms.iter().rev() {
                            stack.extend([
                                Enc::T(&arm.body),
                                Enc::Usages(&arm.binders),
                                Enc::S(&arm.ctor_name),
                            ]);
                        }
                        stack.extend([Enc::U(arms.len()), Enc::T(ret_ty), Enc::T(scrutinee)]);
                    }
                    Rec {
                        mult,
                        index_params,
                        arg_ty,
                        ret_ty,
                        body,
                    } if !index_params.is_empty() => {
                        h.write_u8(59)
                            .write_u8(mult.tag())
                            .write_usize(index_params.len());
                        for (u, _) in index_params {
                            h.write_u8(u.tag());
                        }
                        stack.extend([Enc::T(body), Enc::T(ret_ty), Enc::T(arg_ty)]);
                        stack.extend(index_params.iter().rev().map(|(_, t)| Enc::T(t)));
                    }
                    UsingPi {
                        trait_ref,
                        fn_mode,
                        body_ty,
                        guard_id,
                    } => {
                        if fn_mode.is_substructural() {
                            h.write_u8(56).write_u8(fn_mode.tag());
                        } else {
                            h.write_u8(47);
                        }
                        trait_ref.encode(h);
                        match guard_id {
                            None => _ = h.write_u8(0),
                            Some(g) => _ = h.write_u8(1).write_str(g),
                        }
                        stack.push(Enc::T(body_ty));
                    }
                    UsingLam {
                        trait_ref,
                        body,
                        guard_id,
                    } => {
                        h.write_u8(48);
                        trait_ref.encode(h);
                        match guard_id {
                            None => _ = h.write_u8(0),
                            Some(g) => _ = h.write_u8(1).write_str(g),
                        }
                        stack.push(Enc::T(body));
                    }
                    Bundle {
                        trait_ref,
                        inst_ref,
                        guard_id,
                        trait_guard_id,
                    } => {
                        h.write_u8(49);
                        trait_ref.encode(h);
                        inst_ref.encode(h);
                        match guard_id {
                            None => _ = h.write_u8(0),
                            Some(g) => _ = h.write_u8(1).write_str(g),
                        }
                        match trait_guard_id {
                            None => _ = h.write_u8(0),
                            Some(tg) => _ = h.write_u8(1).write_str(tg),
                        }
                    }
                    BundleVar {
                        trait_ref,
                        var_idx,
                        guard_id,
                    } => {
                        h.write_u8(50);
                        trait_ref.encode(h);
                        h.write_usize(*var_idx);
                        match guard_id {
                            None => _ = h.write_u8(0),
                            Some(g) => _ = h.write_u8(1).write_str(g),
                        }
                    }
                    Pi {
                        mult: m,
                        fn_mode: fm,
                        ..
                    } if fm.is_substructural() => {
                        h.write_u8(55).write_u8(fm.tag()).write_u8(m.tag());
                        push_obj_children(cur, &mut tmp);
                        stack.extend(tmp.drain(..).rev().map(Enc::T));
                    }
                    other => {
                        let (tag, u) = match other {
                            Pi { mult: m, .. } => (4, Some(*m)),
                            Lam { mult: m, .. } => (5, Some(*m)),
                            App { .. } => (6, None),
                            Let { mult: m, .. } => (7, Some(*m)),
                            Sigma { fst_mult: m, .. } => (8, Some(*m)),
                            Pair { fst_mult: m, .. } => (9, Some(*m)),
                            LetPair { .. } => (10, None),
                            If { .. } => (15, None),
                            Eq { .. } => (18, None),
                            Refl { .. } => (19, None),
                            ArrayTy { .. } => (28, None),
                            LazyTy(_) => (29, None),
                            LazyVal(_) => (30, None),
                            Force(_) => (31, None),
                            IsFlat(_) => (32, None),
                            FlatProof(_) => (33, None),
                            Rec { mult: m, .. } => (37, Some(*m)),
                            BorrowTy(_) => (38, None),
                            Borrow { .. } => (39, None),
                            TryAlt { .. } => (40, None),
                            _ => unreachable!(),
                        };
                        h.write_u8(tag);
                        if let Some(m) = u {
                            h.write_u8(m.tag());
                        }
                        push_obj_children(other, &mut tmp);
                        stack.extend(tmp.drain(..).rev().map(Enc::T));
                    }
                },
            }
        }
    }
}

/// Convert a fully lowered `ObjTerm` (no unconsumed surface macros, `Infer`, `Auto`,
/// `ByName`, `depth > 0`, or `RootAnchored`) into a core `glam_kernel::Term` in `O(1)` stack.
pub fn obj_term_to_kernel(root: &ObjTerm, caller: &SlotPath) -> Result<Term, ObjError> {
    enum Op<'a> {
        Visit(&'a ObjTerm),
        Build(&'a ObjTerm, usize),
    }
    let mut vals: Vec<Term> = Vec::new();
    let mut ops: Vec<Op<'_>> = vec![Op::Visit(root)];
    let mut tmp: Vec<&ObjTerm> = Vec::new();
    while let Some(op) = ops.pop() {
        match op {
            Op::Visit(cur) => match cur {
                ObjTerm::Sort(s) => vals.push(Term::Sort(*s)),
                ObjTerm::Var(i) => vals.push(Term::Var(*i)),
                ObjTerm::Slot(sr) => match sr {
                    SlotRef::Final { depth: 0, path } => {
                        vals.push(Term::Global(GlobalKey::Slot(path.env_symbol())));
                    }
                    SlotRef::Prior { depth: 0, path } => {
                        vals.push(Term::Global(GlobalKey::Prior(path.env_symbol())));
                    }
                    SlotRef::Final { depth, path } | SlotRef::Prior { depth, path } => {
                        return Err(ObjError::ExcessParentDepth {
                            prefix: caller.clone(),
                            depth: *depth,
                            target: path.clone(),
                        });
                    }
                    SlotRef::RootAnchored { path, .. } => {
                        return Err(ObjError::EnvelopeDecode(format!(
                            "unlowered RootAnchored slot reference '{}'",
                            path.to_dotted()
                        )));
                    }
                },
                ObjTerm::Builtin(b) => vals.push(Term::builtin(*b)),
                ObjTerm::UnitTy => vals.push(Term::UnitTy),
                ObjTerm::UnitVal => vals.push(Term::UnitVal),
                ObjTerm::BoolTy => vals.push(Term::BoolTy),
                ObjTerm::BoolVal(b) => vals.push(Term::BoolVal(*b)),
                ObjTerm::IntTy(k) => vals.push(Term::IntTy(*k)),
                ObjTerm::IntVal(k, v) => vals.push(Term::IntVal(*k, *v)),
                ObjTerm::StrTy => vals.push(Term::StrTy),
                ObjTerm::StrVal(s) => vals.push(Term::StrVal(s.clone())),
                ObjTerm::BytesTy => vals.push(Term::BytesTy),
                ObjTerm::BytesVal(b) => vals.push(Term::BytesVal(b.clone())),
                ObjTerm::Infer | ObjTerm::Auto { .. } => {
                    return Err(ObjError::CannotInferImplicit {
                        slot: caller.clone(),
                        reason: "unresolved `:_` / `:auto` implicit outside synthesis position"
                            .into(),
                    });
                }
                ObjTerm::NewStruct { .. }
                | ObjTerm::WithStruct { .. }
                | ObjTerm::FocusField { .. }
                | ObjTerm::ZoomStruct { .. }
                | ObjTerm::SplitState { .. }
                | ObjTerm::MatchData { .. }
                | ObjTerm::RecordTy(_)
                | ObjTerm::RecordVal(_)
                | ObjTerm::Proj { .. }
                | ObjTerm::UsingPi { .. }
                | ObjTerm::UsingLam { .. }
                | ObjTerm::Bundle { .. }
                | ObjTerm::BundleVar { .. } => {
                    return Err(ObjError::InvalidTraitBundle {
                        slot: caller.clone(),
                        reason: format!(
                            "unlowered surface construct in kernel conversion: {cur:?}"
                        ),
                    });
                }
                _ => {
                    push_obj_children(cur, &mut tmp);
                    ops.push(Op::Build(cur, tmp.len()));
                    ops.extend(tmp.drain(..).rev().map(Op::Visit));
                }
            },
            Op::Build(cur, n) => {
                let start = vals.len() - n;
                let built = {
                    let mut it = vals.drain(start..);
                    match cur {
                        ObjTerm::Pi { mult, fn_mode, .. } => {
                            Term::pi_mode(*mult, *fn_mode, it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::Lam { mult, .. } => {
                            Term::lam(*mult, it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::App { .. } => Term::app(it.next().unwrap(), it.next().unwrap()),
                        ObjTerm::Let { mult, .. } => Term::let_in(
                            *mult,
                            it.next().unwrap(),
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        ObjTerm::Sigma { fst_mult, .. } => {
                            Term::sigma(*fst_mult, it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::Pair { fst_mult, .. } => Term::pair(
                            *fst_mult,
                            it.next().unwrap(),
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        ObjTerm::LetPair { .. } => {
                            Term::let_pair(it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::If { .. } => Term::If {
                            cond: it.next().unwrap().into(),
                            then_br: it.next().unwrap().into(),
                            else_br: it.next().unwrap().into(),
                        },
                        ObjTerm::PrimOp { op, .. } => Term::prim(*op, it.collect()),
                        ObjTerm::ArrayTy { .. } => {
                            Term::array_ty(it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::LazyTy(_) => Term::lazy_ty(it.next().unwrap()),
                        ObjTerm::LazyVal(_) => Term::lazy_val(it.next().unwrap()),
                        ObjTerm::Force(_) => Term::force(it.next().unwrap()),
                        ObjTerm::IsFlat(_) => Term::is_flat(it.next().unwrap()),
                        ObjTerm::FlatProof(_) => Term::flat_proof(it.next().unwrap()),
                        ObjTerm::DataTy { data, .. } => {
                            let SchemaRef::Final { depth: 0, path } = data else {
                                return Err(ObjError::EnvelopeDecode(format!(
                                    "unlowered DataTy SchemaRef: {data:?}"
                                )));
                            };
                            Term::DataTy {
                                name: path.env_symbol(),
                                args: it.collect(),
                            }
                        }
                        ObjTerm::Ctor {
                            data,
                            ctor,
                            type_args,
                            ..
                        } => {
                            let SchemaRef::Final { depth: 0, path } = data else {
                                return Err(ObjError::EnvelopeDecode(format!(
                                    "unlowered Ctor SchemaRef: {data:?}"
                                )));
                            };
                            let ObjCtorRef::ByIdx(ctor_idx) = ctor else {
                                return Err(ObjError::UnknownCtor {
                                    data: path.clone(),
                                    ctor: format!("{ctor:?}"),
                                });
                            };
                            let ta: Vec<Term> =
                                (0..type_args.len()).map(|_| it.next().unwrap()).collect();
                            let fs: Vec<Term> = it.collect();
                            Term::Ctor {
                                data_name: path.env_symbol(),
                                ctor_idx: *ctor_idx,
                                type_args: ta,
                                fields: fs,
                            }
                        }
                        ObjTerm::Match {
                            motive_arity, arms, ..
                        } => {
                            let scrutinee = it.next().unwrap().into();
                            let ret_ty = it.next().unwrap().into();
                            let k_arms = arms
                                .iter()
                                .map(|a| MatchArm {
                                    ctor_idx: a.ctor_idx,
                                    field_count: a.field_count,
                                    body: it.next().unwrap(),
                                })
                                .collect();
                            Term::Match {
                                scrutinee,
                                motive_arity: *motive_arity,
                                ret_ty,
                                arms: k_arms,
                            }
                        }
                        ObjTerm::Rec {
                            mult, index_params, ..
                        } => {
                            let ip = index_params
                                .iter()
                                .map(|(u, _)| (*u, it.next().unwrap()))
                                .collect();
                            Term::Rec {
                                mult: *mult,
                                index_params: ip,
                                arg_ty: it.next().unwrap().into(),
                                ret_ty: it.next().unwrap().into(),
                                body: it.next().unwrap().into(),
                            }
                        }
                        ObjTerm::Eq { .. } => {
                            Term::eq(it.next().unwrap(), it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::Refl { .. } => Term::refl(it.next().unwrap(), it.next().unwrap()),
                        ObjTerm::BorrowTy(_) => Term::borrow_ty(it.next().unwrap()),
                        ObjTerm::Borrow { .. } => {
                            Term::borrow(it.next().unwrap(), it.next().unwrap(), it.next().unwrap())
                        }
                        ObjTerm::TryAlt { .. } => {
                            Term::try_alt(it.next().unwrap(), it.next().unwrap())
                        }
                        _ => unreachable!(),
                    }
                };
                vals.push(built);
            }
        }
    }
    Ok(vals.pop().unwrap())
}

/// Convert a core `glam_kernel::Term` into an `ObjTerm` (`O(1)` stack, useful for roundtrip tests).
pub fn kernel_term_to_obj(root: &Term) -> ObjTerm {
    enum Op<'a> {
        Visit(&'a Term),
        Build(&'a Term, usize),
    }
    let mut vals: Vec<ObjTerm> = Vec::new();
    let mut ops: Vec<Op<'_>> = vec![Op::Visit(root)];
    let mut tmp: Vec<&Term> = Vec::new();
    while let Some(op) = ops.pop() {
        match op {
            Op::Visit(cur) => match cur {
                Term::Sort(s) => vals.push(ObjTerm::Sort(*s)),
                Term::Var(i) => vals.push(ObjTerm::Var(*i)),
                Term::Global(key) => match key {
                    GlobalKey::Slot(s) => vals.push(ObjTerm::slot(s)),
                    GlobalKey::Prior(s) => {
                        vals.push(ObjTerm::slot_prior(0, SlotPath::from_dotted(s)))
                    }
                    GlobalKey::Builtin(b) => vals.push(ObjTerm::builtin(*b)),
                    GlobalKey::Layer { slot, .. } => vals.push(ObjTerm::slot(slot)),
                    GlobalKey::Meta(_) => vals.push(ObjTerm::Infer),
                },
                Term::UnitTy => vals.push(ObjTerm::UnitTy),
                Term::UnitVal => vals.push(ObjTerm::UnitVal),
                Term::BoolTy => vals.push(ObjTerm::BoolTy),
                Term::BoolVal(b) => vals.push(ObjTerm::BoolVal(*b)),
                Term::IntTy(k) => vals.push(ObjTerm::IntTy(*k)),
                Term::IntVal(k, v) => vals.push(ObjTerm::IntVal(*k, *v)),
                Term::StrTy => vals.push(ObjTerm::StrTy),
                Term::StrVal(s) => vals.push(ObjTerm::StrVal(s.clone())),
                Term::BytesTy => vals.push(ObjTerm::BytesTy),
                Term::BytesVal(b) => vals.push(ObjTerm::BytesVal(b.clone())),
                _ => {
                    tmp.clear();
                    let _ = cur.try_visit_children(&mut |_, c| {
                        tmp.push(c);
                        Ok::<(), ()>(())
                    });
                    ops.push(Op::Build(cur, tmp.len()));
                    ops.extend(tmp.drain(..).rev().map(Op::Visit));
                }
            },
            Op::Build(cur, n) => {
                let start = vals.len() - n;
                let built = {
                    let mut it = vals.drain(start..);
                    match cur {
                        Term::Pi { mult, fn_mode, .. } => ObjTerm::pi_mode(
                            *mult,
                            *fn_mode,
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        Term::Lam { mult, .. } => {
                            ObjTerm::lam(*mult, it.next().unwrap(), it.next().unwrap())
                        }
                        Term::App { .. } => ObjTerm::app(it.next().unwrap(), it.next().unwrap()),
                        Term::Let { mult, .. } => ObjTerm::let_in(
                            *mult,
                            it.next().unwrap(),
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        Term::Sigma { fst_mult, .. } => {
                            ObjTerm::sigma(*fst_mult, it.next().unwrap(), it.next().unwrap())
                        }
                        Term::Pair { fst_mult, .. } => ObjTerm::pair(
                            *fst_mult,
                            it.next().unwrap(),
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        Term::LetPair { .. } => {
                            ObjTerm::let_pair(it.next().unwrap(), it.next().unwrap())
                        }
                        Term::If { .. } => ObjTerm::If {
                            cond: it.next().unwrap().into(),
                            then_br: it.next().unwrap().into(),
                            else_br: it.next().unwrap().into(),
                        },
                        Term::PrimOp { op, .. } => ObjTerm::prim(*op, it.collect()),
                        Term::ArrayTy { .. } => {
                            ObjTerm::array_ty(it.next().unwrap(), it.next().unwrap())
                        }
                        Term::LazyTy(_) => ObjTerm::lazy_ty(it.next().unwrap()),
                        Term::LazyVal(_) => ObjTerm::lazy_val(it.next().unwrap()),
                        Term::Force(_) => ObjTerm::force(it.next().unwrap()),
                        Term::IsFlat(_) => ObjTerm::is_flat(it.next().unwrap()),
                        Term::FlatProof(_) => ObjTerm::flat_proof(it.next().unwrap()),
                        Term::DataTy { name, .. } => {
                            let args: Vec<ObjTerm> = it.collect();
                            if let Some(parsed) =
                                crate::infer::parse_canonical_record_data_name(name)
                                && parsed.len() == args.len()
                            {
                                ObjTerm::RecordTy(
                                    parsed
                                        .into_iter()
                                        .zip(args)
                                        .map(|((k, _), a)| (k, a))
                                        .collect(),
                                )
                            } else {
                                ObjTerm::DataTy {
                                    data: SchemaRef::from_dotted(name),
                                    args,
                                }
                            }
                        }
                        Term::Ctor {
                            data_name,
                            ctor_idx,
                            type_args,
                            ..
                        } => {
                            let ta: Vec<ObjTerm> =
                                (0..type_args.len()).map(|_| it.next().unwrap()).collect();
                            let fs: Vec<ObjTerm> = it.collect();
                            if *ctor_idx == 0
                                && let Some(parsed) =
                                    crate::infer::parse_canonical_record_data_name(data_name)
                                && parsed.len() == fs.len()
                            {
                                ObjTerm::RecordVal(
                                    parsed
                                        .into_iter()
                                        .zip(fs)
                                        .map(|((k, _), f)| (k, f))
                                        .collect(),
                                )
                            } else {
                                ObjTerm::Ctor {
                                    data: SchemaRef::from_dotted(data_name),
                                    ctor: ObjCtorRef::ByIdx(*ctor_idx),
                                    type_args: ta,
                                    fields: fs,
                                }
                            }
                        }
                        Term::Match {
                            motive_arity, arms, ..
                        } => {
                            let scrutinee = it.next().unwrap().into();
                            let ret_ty = it.next().unwrap().into();
                            let o_arms = arms
                                .iter()
                                .map(|a| ObjMatchArm {
                                    ctor_idx: a.ctor_idx,
                                    field_count: a.field_count,
                                    body: it.next().unwrap(),
                                })
                                .collect();
                            ObjTerm::Match {
                                scrutinee,
                                motive_arity: *motive_arity,
                                ret_ty,
                                arms: o_arms,
                            }
                        }
                        Term::Rec {
                            mult, index_params, ..
                        } => {
                            let ip = index_params
                                .iter()
                                .map(|(u, _)| (*u, it.next().unwrap()))
                                .collect();
                            ObjTerm::Rec {
                                mult: *mult,
                                index_params: ip,
                                arg_ty: it.next().unwrap().into(),
                                ret_ty: it.next().unwrap().into(),
                                body: it.next().unwrap().into(),
                            }
                        }
                        Term::Eq { .. } => {
                            ObjTerm::eq(it.next().unwrap(), it.next().unwrap(), it.next().unwrap())
                        }
                        Term::Refl { .. } => ObjTerm::refl(it.next().unwrap(), it.next().unwrap()),
                        Term::BorrowTy(_) => ObjTerm::borrow_ty(it.next().unwrap()),
                        Term::Borrow { .. } => ObjTerm::borrow(
                            it.next().unwrap(),
                            it.next().unwrap(),
                            it.next().unwrap(),
                        ),
                        Term::TryAlt { .. } => {
                            ObjTerm::try_alt(it.next().unwrap(), it.next().unwrap())
                        }
                        _ => unreachable!(),
                    }
                };
                vals.push(built);
            }
        }
    }
    vals.pop().unwrap()
}
