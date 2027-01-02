//! Core QTT term AST (de Bruijn indexed, alpha-invariant by construction).

use glam_hash::{CanonicalHasher, TermHash};

use crate::prim::{IntKind, PrimOp, WrapArithOp};
use crate::usage::{ResourceMode, Sort, Usage};

/// Pattern-match arm for inductive `data` elimination (`Match`).
///
/// Binds `field_count` de Bruijn variables in `body` (`Var(0)` = last field,
/// `Var(field_count - 1)` = first field).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchArm {
    pub ctor_idx: usize,
    pub field_count: usize,
    pub body: Term,
}

/// Closed set of staged runtime & proof intrinsics recognized by `glam-eval`/`glam-obj` and typed in `Env`.
///
/// Structurally disjoint from user-defined `GlobalKey::Slot` names at the Rust type level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltinId {
    Dir,
    Blob,
    Cursor,
    Obligation,
    DirEmpty,
    DirInsertBlob,
    DirInsertDir,
    DirInsertLazyBlob,
    DirTabulateLazy,
    ArrayTabulate,
    ArrayMap,
    ArrayGet,
    ArraySet,
    ArrayReduce,
    ArrayScan,
    ArrayU32ToBytesLe,
    ForRange,
    ForRangeLin,
    IterateUntil,
    ParPair,
    ParPairLin,
    EqSubst,
    EqSubstProp,
    Quot,
    QuotMk,
    QuotLift,
    QuotInd,
    QuotSound,
    FunExt,
    FunExtZero,
    IntAddComm(IntKind),
    IntAddAssoc(IntKind),
    IntAddZero(IntKind),
    IntSubEqAddNeg(IntKind),
    IntAddNegCancel(IntKind),
    IntExactEqWrap(IntKind, WrapArithOp),
}

const BI_K: u16 = IntKind::ALL.len() as u16;
const BI_W: u16 = WrapArithOp::ALL.len() as u16;
const BI_COMM_BASE: u16 = 32;
const BI_ASSOC_BASE: u16 = BI_COMM_BASE + BI_K;
const BI_ZERO_BASE: u16 = BI_ASSOC_BASE + BI_K;
const BI_SUB_NEG_BASE: u16 = BI_ZERO_BASE + BI_K;
const BI_NEG_CANCEL_BASE: u16 = BI_SUB_NEG_BASE + BI_K;
const BI_EXACT_BASE: u16 = BI_NEG_CANCEL_BASE + BI_K;
const BI_EXACT_END: u16 = BI_EXACT_BASE + BI_K * BI_W;

macro_rules! define_fixed_builtins {
    (runtime { $($rv:ident = $rid:literal),+ $(,)? } proof { $($pv:ident = $pid:literal),+ $(,)? }) => {
        impl BuiltinId {
            pub const fn tag(self) -> u16 {
                match self {
                    $(Self::$rv => $rid,)+
                    $(Self::$pv => $pid,)+
                    Self::IntAddComm(k) => BI_COMM_BASE + k.tag() as u16,
                    Self::IntAddAssoc(k) => BI_ASSOC_BASE + k.tag() as u16,
                    Self::IntAddZero(k) => BI_ZERO_BASE + k.tag() as u16,
                    Self::IntSubEqAddNeg(k) => BI_SUB_NEG_BASE + k.tag() as u16,
                    Self::IntAddNegCancel(k) => BI_NEG_CANCEL_BASE + k.tag() as u16,
                    Self::IntExactEqWrap(k, op) => BI_EXACT_BASE + (k.tag() as u16) * BI_W + (op.tag() as u16),
                }
            }
            pub const fn from_tag(tag: u16) -> Option<Self> {
                Some(match tag {
                    $($rid => Self::$rv,)+
                    $($pid => Self::$pv,)+
                    t if t >= BI_COMM_BASE && t < BI_ASSOC_BASE => Self::IntAddComm(match IntKind::from_tag((t - BI_COMM_BASE) as u8) { Some(k) => k, None => return None }),
                    t if t >= BI_ASSOC_BASE && t < BI_ZERO_BASE => Self::IntAddAssoc(match IntKind::from_tag((t - BI_ASSOC_BASE) as u8) { Some(k) => k, None => return None }),
                    t if t >= BI_ZERO_BASE && t < BI_SUB_NEG_BASE => Self::IntAddZero(match IntKind::from_tag((t - BI_ZERO_BASE) as u8) { Some(k) => k, None => return None }),
                    t if t >= BI_SUB_NEG_BASE && t < BI_NEG_CANCEL_BASE => Self::IntSubEqAddNeg(match IntKind::from_tag((t - BI_SUB_NEG_BASE) as u8) { Some(k) => k, None => return None }),
                    t if t >= BI_NEG_CANCEL_BASE && t < BI_EXACT_BASE => Self::IntAddNegCancel(match IntKind::from_tag((t - BI_NEG_CANCEL_BASE) as u8) { Some(k) => k, None => return None }),
                    t if t >= BI_EXACT_BASE && t < BI_EXACT_END => {
                        let d = t - BI_EXACT_BASE;
                        match (IntKind::from_tag((d / BI_W) as u8), WrapArithOp::from_tag((d % BI_W) as u8)) {
                            (Some(k), Some(op)) => Self::IntExactEqWrap(k, op),
                            _ => return None,
                        }
                    }
                    _ => return None,
                })
            }
            pub const fn is_proof_builtin(self) -> bool {
                match self {
                    $(Self::$rv => false,)+
                    $(Self::$pv => true,)+
                    Self::IntAddComm(_) | Self::IntAddAssoc(_) | Self::IntAddZero(_)
                    | Self::IntSubEqAddNeg(_) | Self::IntAddNegCancel(_)
                    | Self::IntExactEqWrap(_, _) => true,
                }
            }
            pub fn all_proof_builtins() -> Vec<Self> {
                let mut out = vec![$(Self::$pv),+];
                for k in IntKind::ALL {
                    out.extend([Self::IntAddComm(k), Self::IntAddAssoc(k), Self::IntAddZero(k), Self::IntSubEqAddNeg(k), Self::IntAddNegCancel(k)]);
                    for op in WrapArithOp::ALL { out.push(Self::IntExactEqWrap(k, op)); }
                }
                out
            }
        }
    };
}

define_fixed_builtins! {
    runtime {
        Dir = 0, Blob = 1, Cursor = 2, Obligation = 3, DirEmpty = 4, DirInsertBlob = 5,
        DirInsertDir = 6, DirInsertLazyBlob = 7, DirTabulateLazy = 8, ArrayTabulate = 9,
        ArrayMap = 10, ArrayGet = 11, ArraySet = 12, ArrayReduce = 13, ArrayScan = 14,
        ArrayU32ToBytesLe = 15, ForRange = 16, ForRangeLin = 17, IterateUntil = 18, ParPair = 19,
        ParPairLin = 29,
    }
    proof {
        EqSubst = 20,
        EqSubstProp = 21,
        Quot = 22,
        QuotMk = 23,
        QuotLift = 24,
        QuotInd = 25,
        QuotSound = 26,
        FunExt = 27,
        FunExtZero = 28,
    }
}

/// Typed external global key inside core `Term`s and `Env`.
///
/// Replaces stringly-typed `Term::Global(String)` prefix conventions (`:`, `@layer.`)
/// with compiler-checked variants.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GlobalKey {
    /// Resolved user-defined `final` slot (or local opaque axiom in standalone kernel tests).
    Slot(String),
    /// Cooperative `prior` reference to the preceding layer of a resolved slot.
    Prior(String),
    /// Staged runtime builtin intrinsic (structurally disjoint from `Slot`).
    Builtin(BuiltinId),
    /// Lowered per-layer reference for cooperative `prior` chains in `glam-eval`.
    Layer { idx: u32, slot: String },
    /// Transient unification metavariable used inside `glam-obj::infer` (never reaches runtime).
    Meta(u32),
}

impl From<BuiltinId> for GlobalKey {
    fn from(b: BuiltinId) -> Self {
        Self::Builtin(b)
    }
}

impl GlobalKey {
    pub fn slot(s: impl Into<String>) -> Self {
        Self::Slot(s.into())
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            Self::Slot(s) => _ = h.write_u8(0).write_str(s),
            Self::Builtin(b) => _ = h.write_u8(1).write_u32(b.tag() as u32),
            Self::Layer { idx, slot } => _ = h.write_u8(2).write_u32(*idx).write_str(slot),
            Self::Prior(s) => _ = h.write_u8(3).write_str(s),
            Self::Meta(m) => _ = h.write_u8(4).write_u32(*m),
        }
    }
}

/// Core QTT term in de Bruijn representation.
///
/// Local variable names are absent from the kernel AST so alpha-equivalent
/// terms hash identically.
#[derive(Eq)]
pub enum Term {
    Sort(Sort),
    Var(usize),
    Global(GlobalKey),
    Pi {
        mult: Usage,
        fn_mode: ResourceMode,
        param_ty: Box<Term>,
        body_ty: Box<Term>,
    },
    Lam {
        mult: Usage,
        param_ty: Box<Term>,
        body: Box<Term>,
    },
    App {
        fun: Box<Term>,
        arg: Box<Term>,
    },
    Let {
        mult: Usage,
        ty: Box<Term>,
        val: Box<Term>,
        body: Box<Term>,
    },
    Sigma {
        fst_mult: Usage,
        fst_ty: Box<Term>,
        snd_ty: Box<Term>,
    },
    Pair {
        fst_mult: Usage,
        fst: Box<Term>,
        snd: Box<Term>,
        sigma_ty: Box<Term>,
    },
    LetPair {
        pair: Box<Term>,
        body: Box<Term>,
    },
    UnitTy,
    UnitVal,
    BoolTy,
    BoolVal(bool),
    If {
        cond: Box<Term>,
        then_br: Box<Term>,
        else_br: Box<Term>,
    },
    IntTy(IntKind),
    IntVal(IntKind, u64),
    StrTy,
    StrVal(String),
    BytesTy,
    BytesVal(Vec<u8>),
    PrimOp {
        op: PrimOp,
        args: Vec<Term>,
    },
    ArrayTy {
        len: Box<Term>,
        elem_ty: Box<Term>,
    },
    LazyTy(Box<Term>),
    LazyVal(Box<Term>),
    Force(Box<Term>),
    IsFlat(Box<Term>),
    FlatProof(Box<Term>),
    DataTy {
        name: String,
        args: Vec<Term>,
    },
    Ctor {
        data_name: String,
        ctor_idx: usize,
        type_args: Vec<Term>,
        fields: Vec<Term>,
    },
    Match {
        scrutinee: Box<Term>,
        /// Number of dependent motive binders wrapping `ret_ty`:
        /// `0` = non-dependent return type in outer context;
        /// `indices.len() + 1` = dependent motive `[idx_0..idx_{q-1}, scrut]` -> `ret_ty`.
        motive_arity: usize,
        ret_ty: Box<Term>,
        arms: Vec<MatchArm>,
    },
    Rec {
        mult: Usage,
        /// Optional leading index binders `[(u_0, I_0), ...]` for indexed inductive recursion.
        index_params: Vec<(Usage, Term)>,
        arg_ty: Box<Term>,
        ret_ty: Box<Term>,
        body: Box<Term>,
    },
    Eq {
        ty: Box<Term>,
        lhs: Box<Term>,
        rhs: Box<Term>,
    },
    Refl {
        ty: Box<Term>,
        val: Box<Term>,
    },
    BorrowTy(Box<Term>),
    Borrow {
        target: Box<Term>,
        obs: Box<Term>,
        cont: Box<Term>,
    },
    TryAlt {
        primary: Box<Term>,
        fallback: Box<Term>,
    },
}

macro_rules! leaf_term_pat {
    () => {
        Term::Sort(_)
            | Term::Var(_)
            | Term::Global(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::BoolTy
            | Term::BoolVal(_)
            | Term::IntTy(_)
            | Term::IntVal(_, _)
            | Term::StrTy
            | Term::StrVal(_)
            | Term::BytesTy
            | Term::BytesVal(_)
    };
}

macro_rules! compound_term_pat {
    () => {
        Term::Pi { .. }
            | Term::Lam { .. }
            | Term::App { .. }
            | Term::Let { .. }
            | Term::Sigma { .. }
            | Term::Pair { .. }
            | Term::LetPair { .. }
            | Term::If { .. }
            | Term::PrimOp { .. }
            | Term::ArrayTy { .. }
            | Term::LazyTy(_)
            | Term::LazyVal(_)
            | Term::Force(_)
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::DataTy { .. }
            | Term::Ctor { .. }
            | Term::Match { .. }
            | Term::Rec { .. }
            | Term::Eq { .. }
            | Term::Refl { .. }
            | Term::BorrowTy(_)
            | Term::Borrow { .. }
            | Term::TryAlt { .. }
    };
}

fn clone_leaf(t: &Term) -> Option<Term> {
    Some(match t {
        Term::Sort(s) => Term::Sort(*s),
        Term::Var(i) => Term::Var(*i),
        Term::Global(s) => Term::Global(s.clone()),
        Term::UnitTy => Term::UnitTy,
        Term::UnitVal => Term::UnitVal,
        Term::BoolTy => Term::BoolTy,
        Term::BoolVal(b) => Term::BoolVal(*b),
        Term::IntTy(k) => Term::IntTy(*k),
        Term::IntVal(k, n) => Term::IntVal(*k, *n),
        Term::StrTy => Term::StrTy,
        Term::StrVal(s) => Term::StrVal(s.clone()),
        Term::BytesTy => Term::BytesTy,
        Term::BytesVal(b) => Term::BytesVal(b.clone()),
        compound_term_pat!() => return None,
    })
}

fn transform_iter(
    term: &Term,
    init: usize,
    mut on_leaf: impl FnMut(usize, &Term) -> Option<Term>,
) -> Term {
    if let Some(leaf) = on_leaf(init, term) {
        return leaf;
    }
    enum Op<'a> {
        Visit(&'a Term, usize),
        Build(&'a Term, usize),
    }
    let mut vals: Vec<Term> = Vec::new();
    let mut ops: Vec<Op<'_>> = vec![Op::Visit(term, init)];
    let mut tmp: Vec<(usize, &Term)> = Vec::new();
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

pub(crate) fn push_children<'a>(t: &'a Term, out: &mut Vec<&'a Term>) {
    out.clear();
    let _ = t.try_visit_children(&mut |_, c| {
        out.push(c);
        Ok::<(), ()>(())
    });
}

impl core::fmt::Debug for Term {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use Term::*;
        const MAX_DBG_NODES: usize = 4_096;
        enum Dbg<'a> {
            T(&'a Term),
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
                            crate::usage::Sort::Prop => f.write_str("Prop")?,
                            crate::usage::Sort::Val(u, m) if !m.is_substructural() => {
                                write!(f, "Type({u})")?
                            }
                            other => write!(f, "Sort({other:?})")?,
                        },
                        Var(i) => write!(f, "Var({i})")?,
                        Global(s) => write!(f, "Global({s:?})")?,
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
                        ArrayTy { .. } => f.write_str("ArrayTy(")?,
                        LazyTy(_) => f.write_str("LazyTy(")?,
                        LazyVal(_) => f.write_str("LazyVal(")?,
                        Force(_) => f.write_str("Force(")?,
                        IsFlat(_) => f.write_str("IsFlat(")?,
                        FlatProof(_) => f.write_str("FlatProof(")?,
                        DataTy { name, .. } => write!(f, "DataTy({name:?}, ")?,
                        Ctor {
                            data_name,
                            ctor_idx,
                            ..
                        } => write!(f, "Ctor({data_name:?}#{ctor_idx}, ")?,
                        Match { .. } => f.write_str("Match(")?,
                        Rec { mult: m, .. } => write!(f, "Rec({m:?}, ")?,
                        Eq { .. } => f.write_str("Eq(")?,
                        Refl { .. } => f.write_str("Refl(")?,
                        BorrowTy(_) => f.write_str("BorrowTy(")?,
                        Borrow { .. } => f.write_str("Borrow(")?,
                        TryAlt { .. } => f.write_str("TryAlt(")?,
                    }
                    if !t.is_leaf() {
                        stack.push(Dbg::Lit(")"));
                        push_children(t, &mut ch);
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
        Ok(())
    }
}

impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        while let Some((a, b)) = stack.pop() {
            if core::ptr::eq(a, b) {
                continue;
            }
            if !a.same_shallow(b) {
                return false;
            }
            if a.is_leaf() {
                continue;
            }
            push_children(a, &mut ca);
            push_children(b, &mut cb);
            stack.extend(ca.iter().copied().zip(cb.iter().copied()));
        }
        true
    }
}

impl Drop for Term {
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

impl Clone for Term {
    fn clone(&self) -> Self {
        transform_iter(self, 0, |_, t| clone_leaf(t))
    }
}

impl Term {
    pub const fn prop() -> Term {
        Term::Sort(Sort::Prop)
    }
    pub const fn type_u(u: u32) -> Term {
        Term::Sort(Sort::Val(u, ResourceMode::UNRESTRICTED))
    }
    pub const fn val_sort(u: u32, mode: ResourceMode) -> Term {
        Term::Sort(Sort::Val(u, mode))
    }
    pub const fn comp_sort(u: u32) -> Term {
        Term::Sort(Sort::Comp(u, ResourceMode::UNRESTRICTED))
    }
    pub const fn comp_sort_mode(u: u32, mode: ResourceMode) -> Term {
        Term::Sort(Sort::Comp(u, mode))
    }
    pub const fn borrow_sort(u: u32) -> Term {
        Term::Sort(Sort::Borrow(u))
    }
    pub fn slot(s: impl Into<String>) -> Term {
        Term::Global(GlobalKey::Slot(s.into()))
    }
    pub const fn builtin(b: BuiltinId) -> Term {
        Term::Global(GlobalKey::Builtin(b))
    }
    pub const fn u64_ty() -> Term {
        Term::IntTy(IntKind::U64)
    }
    pub const fn u64_val(n: u64) -> Term {
        Term::IntVal(IntKind::U64, n)
    }
    pub const fn u32_ty() -> Term {
        Term::IntTy(IntKind::U32)
    }
    pub const fn u32_val(n: u32) -> Term {
        Term::IntVal(IntKind::U32, n as u64)
    }
    pub const fn u8_ty() -> Term {
        Term::IntTy(IntKind::U8)
    }
    pub const fn u8_val(n: u8) -> Term {
        Term::IntVal(IntKind::U8, n as u64)
    }
    pub fn pi(mult: Usage, p: Term, b: Term) -> Term {
        Self::pi_mode(mult, ResourceMode::UNRESTRICTED, p, b)
    }
    pub fn pi_mode(mult: Usage, fn_mode: ResourceMode, p: Term, b: Term) -> Term {
        Term::Pi {
            mult,
            fn_mode,
            param_ty: p.into(),
            body_ty: b.into(),
        }
    }
    pub fn arrow(mult: Usage, p: Term, r: Term) -> Term {
        Term::pi(mult, p, r.shift(1, 0))
    }
    pub fn arrow_mode(mult: Usage, fn_mode: ResourceMode, p: Term, r: Term) -> Term {
        Term::pi_mode(mult, fn_mode, p, r.shift(1, 0))
    }
    pub fn lam(mult: Usage, p: Term, b: Term) -> Term {
        Term::Lam {
            mult,
            param_ty: p.into(),
            body: b.into(),
        }
    }
    pub fn app(f: Term, a: Term) -> Term {
        Term::App {
            fun: f.into(),
            arg: a.into(),
        }
    }
    pub fn let_in(mult: Usage, ty: Term, val: Term, body: Term) -> Term {
        Term::Let {
            mult,
            ty: ty.into(),
            val: val.into(),
            body: body.into(),
        }
    }
    pub fn sigma(fst_mult: Usage, f: Term, s: Term) -> Term {
        Term::Sigma {
            fst_mult,
            fst_ty: f.into(),
            snd_ty: s.into(),
        }
    }
    pub fn pair(fst_mult: Usage, f: Term, s: Term, t: Term) -> Term {
        Term::Pair {
            fst_mult,
            fst: f.into(),
            snd: s.into(),
            sigma_ty: t.into(),
        }
    }
    pub fn let_pair(p: Term, b: Term) -> Term {
        Term::LetPair {
            pair: p.into(),
            body: b.into(),
        }
    }
    pub fn prim(op: PrimOp, args: Vec<Term>) -> Term {
        Term::PrimOp { op, args }
    }
    pub fn array_ty(l: Term, e: Term) -> Term {
        Term::ArrayTy {
            len: l.into(),
            elem_ty: e.into(),
        }
    }
    pub fn lazy_ty(t: Term) -> Term {
        Term::LazyTy(t.into())
    }
    pub fn lazy_val(t: Term) -> Term {
        Term::LazyVal(t.into())
    }
    pub fn force(t: Term) -> Term {
        Term::Force(t.into())
    }
    pub fn is_flat(t: Term) -> Term {
        Term::IsFlat(t.into())
    }
    pub fn flat_proof(t: Term) -> Term {
        Term::FlatProof(t.into())
    }
    pub fn eq(t: Term, l: Term, r: Term) -> Term {
        Term::Eq {
            ty: t.into(),
            lhs: l.into(),
            rhs: r.into(),
        }
    }
    pub fn refl(t: Term, v: Term) -> Term {
        Term::Refl {
            ty: t.into(),
            val: v.into(),
        }
    }
    pub fn borrow_ty(t: Term) -> Term {
        Term::BorrowTy(t.into())
    }
    pub fn borrow(t: Term, o: Term, c: Term) -> Term {
        Term::Borrow {
            target: t.into(),
            obs: o.into(),
            cont: c.into(),
        }
    }
    pub fn try_alt(p: Term, f: Term) -> Term {
        Term::TryAlt {
            primary: p.into(),
            fallback: f.into(),
        }
    }

    /// Single authoritative binder-aware recursive transform over immediate children.
    ///
    /// Calls `f(binder_delta, child)` on every immediate subterm, guaranteeing exact
    /// de Bruijn depth tracking across all AST variants in one place.
    pub fn map_children<'a>(&'a self, f: &mut impl FnMut(usize, &'a Term) -> Term) -> Term {
        use Term::*;
        fn mv<'a>(f: &mut impl FnMut(usize, &'a Term) -> Term, ts: &'a [Term]) -> Vec<Term> {
            ts.iter().map(|a| f(0, a)).collect()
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
            ArrayTy { len, elem_ty } => Self::array_ty(f(0, len), f(0, elem_ty)),
            LazyTy(t) => Self::lazy_ty(f(0, t)),
            LazyVal(t) => Self::lazy_val(f(0, t)),
            Force(t) => Self::force(f(0, t)),
            IsFlat(t) => Self::is_flat(f(0, t)),
            FlatProof(t) => Self::flat_proof(f(0, t)),
            DataTy { name, args } => DataTy {
                name: name.clone(),
                args: mv(f, args),
            },
            Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => Ctor {
                data_name: data_name.clone(),
                ctor_idx: *ctor_idx,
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
                    .map(|a| MatchArm {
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
                let new_idx = index_params
                    .iter()
                    .enumerate()
                    .map(|(j, (u, ity))| (*u, f(j, ity)))
                    .collect();
                Rec {
                    mult: *mult,
                    index_params: new_idx,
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
            leaf @ leaf_term_pat!() => clone_leaf(leaf).unwrap(),
        }
    }

    pub fn try_visit_children<'a, E>(
        &'a self,
        f: &mut impl FnMut(usize, &'a Term) -> Result<(), E>,
    ) -> Result<(), E> {
        use Term::*;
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
            LazyTy(a) | LazyVal(a) | Force(a) | IsFlat(a) | FlatProof(a) | BorrowTy(a) => f(0, a),
            PrimOp { args, .. } | DataTy { args, .. } => args.iter().try_for_each(|a| f(0, a)),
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
            leaf_term_pat!() => Ok(()),
        }
    }

    /// Returns `true` iff `self` and `other` have identical head variant, scalars, and child arities.
    pub(crate) fn same_shallow(&self, other: &Self) -> bool {
        use Term::*;
        match self {
            Sort(a) => matches!(other, Sort(b) if a == b),
            Var(a) => matches!(other, Var(b) if a == b),
            Global(a) => matches!(other, Global(b) if a == b),
            StrVal(a) => matches!(other, StrVal(b) if a == b),
            BoolVal(a) => matches!(other, BoolVal(b) if a == b),
            IntTy(a) => matches!(other, IntTy(b) if a == b),
            IntVal(k1, v1) => {
                matches!(other, IntVal(k2, v2) if k1 == k2 && k1.normalize(*v1) == k2.normalize(*v2))
            }
            BytesVal(a) => matches!(other, BytesVal(b) if a == b),
            Pi {
                mult: a,
                fn_mode: fa,
                ..
            } => matches!(other, Pi { mult: b, fn_mode: fb, .. } if a == b && fa == fb),
            Lam { mult: a, .. } => matches!(other, Lam { mult: b, .. } if a == b),
            Let { mult: a, .. } => matches!(other, Let { mult: b, .. } if a == b),
            Sigma { fst_mult: a, .. } => matches!(other, Sigma { fst_mult: b, .. } if a == b),
            Pair { fst_mult: a, .. } => matches!(other, Pair { fst_mult: b, .. } if a == b),
            Rec {
                mult: a,
                index_params: ia,
                ..
            } => matches!(
                other,
                Rec { mult: b, index_params: ib, .. }
                    if a == b
                        && ia.len() == ib.len()
                        && ia.iter().zip(ib).all(|((u1, _), (u2, _))| u1 == u2)
            ),
            PrimOp { op: o1, args: a1 } => {
                matches!(other, PrimOp { op: o2, args: a2 } if o1 == o2 && a1.len() == a2.len())
            }
            DataTy { name: n1, args: a1 } => {
                matches!(other, DataTy { name: n2, args: a2 } if n1 == n2 && a1.len() == a2.len())
            }
            Ctor {
                data_name: n1,
                ctor_idx: c1,
                type_args: t1,
                fields: f1,
            } => matches!(
                other,
                Ctor { data_name: n2, ctor_idx: c2, type_args: t2, fields: f2 }
                    if n1 == n2 && c1 == c2 && t1.len() == t2.len() && f1.len() == f2.len()
            ),
            Match {
                motive_arity: ma,
                arms: a,
                ..
            } => matches!(
                other,
                Match { motive_arity: mb, arms: b, .. }
                    if ma == mb
                        && a.len() == b.len()
                        && a.iter().zip(b).all(|(x, y)| x.ctor_idx == y.ctor_idx && x.field_count == y.field_count)
            ),
            UnitTy
            | UnitVal
            | BoolTy
            | StrTy
            | BytesTy
            | App { .. }
            | LetPair { .. }
            | If { .. }
            | ArrayTy { .. }
            | LazyTy(_)
            | LazyVal(_)
            | Force(_)
            | IsFlat(_)
            | FlatProof(_)
            | Eq { .. }
            | Refl { .. }
            | BorrowTy(_)
            | Borrow { .. }
            | TryAlt { .. } => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }

    fn drain_children(&mut self, out: &mut Vec<Term>) {
        use Term::*;
        let mut take = |b: &mut Box<Term>| out.push(core::mem::replace(&mut **b, UnitVal));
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
            LazyTy(a) | LazyVal(a) | Force(a) | IsFlat(a) | FlatProof(a) | BorrowTy(a) => take(a),
            PrimOp { args, .. } | DataTy { args, .. } => out.append(args),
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
            leaf_term_pat!() => {}
        }
    }

    /// Returns `true` iff `self` is an atomic leaf term with zero child `Term`s.
    pub fn is_leaf(&self) -> bool {
        match self {
            leaf_term_pat!() => true,
            compound_term_pat!() => false,
        }
    }

    /// Shift free de Bruijn indices `>= cutoff` by `delta` (O(1) Rust stack across all variants).
    pub fn shift(&self, delta: isize, cutoff: usize) -> Term {
        transform_iter(self, cutoff, |cut, t| match t {
            Term::Var(i) if *i >= cut => Some(Term::Var(if delta >= 0 {
                i.saturating_add(delta as usize)
            } else {
                i.saturating_sub(delta.unsigned_abs())
            })),
            _ => clone_leaf(t),
        })
    }

    /// Capture-avoiding substitution of `replacement` for de Bruijn index `target` (O(1) Rust stack).
    pub fn subst(&self, target: usize, replacement: &Term) -> Term {
        transform_iter(self, 0, |depth, t| match t {
            Term::Var(i) if *i == target.saturating_add(depth) => Some(if depth == 0 {
                replacement.clone()
            } else {
                replacement.shift(isize::try_from(depth).unwrap_or(isize::MAX), 0)
            }),
            _ => clone_leaf(t),
        })
    }

    /// Standard beta-substitution: replace `Var(0)` with `arg` and shift free vars down by 1.
    pub fn subst_top(&self, arg: &Term) -> Term {
        self.subst(0, &arg.shift(1, 0)).shift(-1, 0)
    }

    /// Encode canonically into `CanonicalHasher` (alpha-invariant, O(1) Rust stack, `R8-S1-03`).
    pub fn encode(&self, h: &mut CanonicalHasher) {
        use Term::*;
        enum Enc<'a> {
            T(&'a Term),
            U(usize),
        }
        fn enc_node<'a>(
            h: &mut CanonicalHasher,
            stack: &mut Vec<Enc<'a>>,
            tmp: &mut Vec<&'a Term>,
            cur: &'a Term,
            tag: u8,
            u: Option<Usage>,
        ) {
            h.write_u8(tag);
            if let Some(m) = u {
                h.write_u8(m.tag());
            }
            push_children(cur, tmp);
            stack.extend(tmp.drain(..).rev().map(Enc::T));
        }
        let mut stack: Vec<Enc<'_>> = vec![Enc::T(self)];
        let mut tmp: Vec<&Term> = Vec::new();
        while let Some(item) = stack.pop() {
            match item {
                Enc::U(n) => _ = h.write_usize(n),
                Enc::T(cur) => match cur {
                    Sort(s) => match s {
                        crate::usage::Sort::Val(u, m) if !m.is_substructural() => {
                            _ = h.write_u8(0).write_u32(*u);
                        }
                        crate::usage::Sort::Prop => _ = h.write_u8(1),
                        crate::usage::Sort::Val(u, m) => {
                            _ = h.write_u8(41).write_u32(*u).write_u8(m.tag());
                        }
                        crate::usage::Sort::Comp(u, m) if !m.is_substructural() => {
                            _ = h.write_u8(42).write_u32(*u);
                        }
                        crate::usage::Sort::Comp(u, m) => {
                            _ = h.write_u8(44).write_u32(*u).write_u8(m.tag());
                        }
                        crate::usage::Sort::Borrow(u) => _ = h.write_u8(43).write_u32(*u),
                    },
                    Var(i) => _ = h.write_u8(2).write_usize(*i),
                    Global(k) => {
                        h.write_u8(3);
                        k.encode(h);
                    }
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
                    PrimOp { op, args } => {
                        h.write_u8(24);
                        op.encode(h);
                        h.write_usize(args.len());
                        stack.extend(args.iter().rev().map(Enc::T));
                    }
                    DataTy { name, args } => {
                        h.write_u8(34).write_str(name).write_usize(args.len());
                        stack.extend(args.iter().rev().map(Enc::T));
                    }
                    Ctor {
                        data_name,
                        ctor_idx,
                        type_args,
                        fields,
                    } => {
                        h.write_u8(35)
                            .write_str(data_name)
                            .write_usize(*ctor_idx)
                            .write_usize(type_args.len());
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
                            h.write_u8(46).write_usize(*motive_arity);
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
                    Pi {
                        mult: m,
                        fn_mode: fm,
                        ..
                    } => {
                        if fm.is_substructural() {
                            h.write_u8(45).write_u8(fm.tag()).write_u8(m.tag());
                            push_children(cur, &mut tmp);
                            stack.extend(tmp.drain(..).rev().map(Enc::T));
                        } else {
                            enc_node(h, &mut stack, &mut tmp, cur, 4, Some(*m));
                        }
                    }
                    Lam { mult: m, .. } => enc_node(h, &mut stack, &mut tmp, cur, 5, Some(*m)),
                    App { .. } => enc_node(h, &mut stack, &mut tmp, cur, 6, None),
                    Let { mult: m, .. } => enc_node(h, &mut stack, &mut tmp, cur, 7, Some(*m)),
                    Sigma { fst_mult: m, .. } => {
                        enc_node(h, &mut stack, &mut tmp, cur, 8, Some(*m))
                    }
                    Pair { fst_mult: m, .. } => enc_node(h, &mut stack, &mut tmp, cur, 9, Some(*m)),
                    LetPair { .. } => enc_node(h, &mut stack, &mut tmp, cur, 10, None),
                    If { .. } => enc_node(h, &mut stack, &mut tmp, cur, 15, None),
                    Eq { .. } => enc_node(h, &mut stack, &mut tmp, cur, 18, None),
                    Refl { .. } => enc_node(h, &mut stack, &mut tmp, cur, 19, None),
                    ArrayTy { .. } => enc_node(h, &mut stack, &mut tmp, cur, 28, None),
                    LazyTy(_) => enc_node(h, &mut stack, &mut tmp, cur, 29, None),
                    LazyVal(_) => enc_node(h, &mut stack, &mut tmp, cur, 30, None),
                    Force(_) => enc_node(h, &mut stack, &mut tmp, cur, 31, None),
                    IsFlat(_) => enc_node(h, &mut stack, &mut tmp, cur, 32, None),
                    FlatProof(_) => enc_node(h, &mut stack, &mut tmp, cur, 33, None),
                    Rec {
                        mult: m,
                        index_params,
                        ..
                    } => {
                        if index_params.is_empty() {
                            enc_node(h, &mut stack, &mut tmp, cur, 37, Some(*m));
                        } else {
                            h.write_u8(47)
                                .write_u8(m.tag())
                                .write_usize(index_params.len());
                            for (u, _) in index_params {
                                h.write_u8(u.tag());
                            }
                            push_children(cur, &mut tmp);
                            stack.extend(tmp.drain(..).rev().map(Enc::T));
                        }
                    }
                    BorrowTy(_) => enc_node(h, &mut stack, &mut tmp, cur, 38, None),
                    Borrow { .. } => enc_node(h, &mut stack, &mut tmp, cur, 39, None),
                    TryAlt { .. } => enc_node(h, &mut stack, &mut tmp, cur, 40, None),
                },
            }
        }
    }

    pub fn term_hash(&self) -> TermHash {
        let mut h = TermHash::hasher();
        self.encode(&mut h);
        TermHash::from_digest(h.finish())
    }
}
