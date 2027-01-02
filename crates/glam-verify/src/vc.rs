//! Symbolic BV64 machine-state expressions, Hoare verification conditions (`VC`),
//! parallel `VCSet` (`JoinSemilattice`), hash-cached proof certificates, built-in
//! algebraic/modular simplifier, and SMT-LIB2 export.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use glam_eval::{CommutativeMonoid, JoinSemilattice, Monoid};
use glam_hash::{CanonicalHasher, GoalHash, HashError, WireReader, WireWriter};

/// Maximum symbolic VC/Pred/Expr/Mem AST nesting depth across `vc_sexpr`, `vc_value`, and wire codecs (`H2`).
pub const MAX_VC_AST_DEPTH: usize = 256;

macro_rules! define_vc_tags {
    ($vis:vis enum $tag_ty:ident for $ty:ident { $($v:ident $(($($p:tt)*))? = $id:literal),+ $(,)? }) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $tag_ty { $($v = $id),+ }
        impl $tag_ty {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];
            pub const fn from_u8(b: u8) -> Option<Self> {
                match b { $($id => Some(Self::$v),)+ _ => None }
            }
        }
        impl $ty {
            pub const fn tag(&self) -> $tag_ty {
                match self { $(Self::$v $(($($p)*))? => $tag_ty::$v),+ }
            }
        }
        const _: () = {
            let mut i = 0;
            while i < $tag_ty::ALL.len() {
                let t = $tag_ty::ALL[i];
                let Some(rt) = $tag_ty::from_u8(t as u8) else {
                    panic!("VC tag bijection broken");
                };
                assert!(rt as u8 == t as u8);
                let mut j = i + 1;
                while j < $tag_ty::ALL.len() {
                    assert!($tag_ty::ALL[j] as u8 != t as u8);
                    j += 1;
                }
                i += 1;
            }
        };
    };
}

/// Symbolic 64-bit byte/word-addressed memory array (SMT-LIB2 `(Array (_ BitVec 64) (_ BitVec 64))`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymMem {
    /// Initial uninterpreted memory array (e.g. `"init.mem"`).
    Init(String),
    /// Pure functional store `(store mem addr val)`.
    Store(Box<SymMem>, Box<SymExpr>, Box<SymExpr>),
}

impl SymMem {
    pub fn store(mem: SymMem, addr: SymExpr, val: SymExpr) -> SymMem {
        SymMem::Store(
            Box::new(mem.simplify()),
            Box::new(addr.simplify()),
            Box::new(val.simplify()),
        )
    }

    /// Construct a `Store` node when `mem`, `addr`, and `val` are already simplified
    /// (`O(1)` instead of `O(|mem|)` recursive re-simplification, `R10-S4-02`).
    pub(crate) fn store_presimplified(mem: SymMem, addr: SymExpr, val: SymExpr) -> SymMem {
        SymMem::Store(Box::new(mem), Box::new(addr), Box::new(val))
    }

    pub fn simplify(&self) -> SymMem {
        match self {
            SymMem::Init(s) => SymMem::Init(s.clone()),
            SymMem::Store(m, a, v) => SymMem::Store(
                Box::new(m.simplify()),
                Box::new(a.simplify()),
                Box::new(v.simplify()),
            ),
        }
    }

    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> SymMem {
        match self {
            SymMem::Init(s) => SymMem::Init(s.clone()),
            SymMem::Store(m, a, v) => SymMem::store(
                m.instantiate(bindings),
                a.instantiate(bindings),
                v.instantiate(bindings),
            ),
        }
    }

    pub fn subst_sym(&self, sym: &str, replacement: &SymExpr) -> SymMem {
        match self {
            SymMem::Init(s) => SymMem::Init(s.clone()),
            SymMem::Store(m, a, v) => SymMem::store(
                m.subst_sym(sym, replacement),
                a.subst_sym(sym, replacement),
                v.subst_sym(sym, replacement),
            ),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_u8(self.tag() as u8);
        match self {
            SymMem::Init(s) => {
                h.write_str(s);
            }
            SymMem::Store(m, a, v) => {
                m.encode(h);
                a.encode(h);
                v.encode(h);
            }
        }
    }

    pub fn encode_wire(&self, w: &mut WireWriter) {
        w.write_u8(self.tag() as u8);
        match self {
            SymMem::Init(s) => {
                w.write_str(s);
            }
            SymMem::Store(inner, a, v) => {
                inner.encode_wire(w);
                a.encode_wire(w);
                v.encode_wire(w);
            }
        }
    }

    pub fn decode_wire(r: &mut WireReader<'_>) -> Result<Self, HashError> {
        Self::decode_wire_depth(r, 0)
    }

    pub(crate) fn decode_wire_depth(
        r: &mut WireReader<'_>,
        depth: usize,
    ) -> Result<Self, HashError> {
        if depth >= MAX_VC_AST_DEPTH {
            return Err(HashError::MaxDepthExceeded(MAX_VC_AST_DEPTH));
        }
        let next = depth + 1;
        let raw = r.read_u8()?;
        let tag = SymMemTag::from_u8(raw).ok_or(HashError::InvalidWireTag("SymMem", raw))?;
        Ok(match tag {
            SymMemTag::Init => SymMem::Init(r.read_str()?),
            SymMemTag::Store => SymMem::Store(
                Box::new(SymMem::decode_wire_depth(r, next)?),
                Box::new(SymExpr::decode_wire_depth(r, next)?),
                Box::new(SymExpr::decode_wire_depth(r, next)?),
            ),
        })
    }

    pub fn to_smt2(&self) -> String {
        match self {
            SymMem::Init(s) => format!("mem_{}", smt_ident(s)),
            SymMem::Store(m, a, v) => {
                format!("(store {} {} {})", m.to_smt2(), a.to_smt2(), v.to_smt2())
            }
        }
    }
}

/// Symbolic 64-bit bitvector expression over target-agnostic symbols & memory arrays.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymExpr {
    /// Concrete 64-bit constant.
    Const(u64),
    /// Symbolic entry value of numeric register `r` (legacy Scenario A compat).
    InitReg(u8),
    /// Symbolic parameter (e.g., `"frame_sz"`, `"stack_align"`), instantiated during Hoare splice.
    Param(String),
    /// Symbolic address of a deduplicated `.rodata` pool item.
    PoolAddr(u64),
    /// Wrapping 64-bit addition `a + b (mod 2^64)`.
    Add(Box<SymExpr>, Box<SymExpr>),
    /// Wrapping 64-bit subtraction `a - b (mod 2^64)`.
    Sub(Box<SymExpr>, Box<SymExpr>),
    /// Target-agnostic symbolic 64-bit variable (e.g., `"x86.init.rsp"`, `"rv64.init.s0"`).
    Sym(String),
    /// Bitwise AND `bvand`.
    And(Box<SymExpr>, Box<SymExpr>),
    /// Bitwise OR `bvor`.
    Or(Box<SymExpr>, Box<SymExpr>),
    /// Bitwise XOR `bvxor`.
    Xor(Box<SymExpr>, Box<SymExpr>),
    /// Logical shift left `bvshl`.
    Shl(Box<SymExpr>, Box<SymExpr>),
    /// Logical shift right `bvlshr`.
    LShr(Box<SymExpr>, Box<SymExpr>),
    /// Arithmetic shift right `bvashr`.
    AShr(Box<SymExpr>, Box<SymExpr>),
    /// Wrapping 64-bit multiplication `bvmul`.
    Mul(Box<SymExpr>, Box<SymExpr>),
    /// Memory array load `(select mem addr)` with McCarthy read-over-write simplification.
    Select(Box<SymMem>, Box<SymExpr>),
}

enum DropSymNode {
    Expr(SymExpr),
    Mem(SymMem),
}

fn drain_sym_drop_queue(mut stack: Vec<DropSymNode>) {
    while let Some(node) = stack.pop() {
        match node {
            DropSymNode::Expr(mut e) => match &mut e {
                SymExpr::Add(a, b)
                | SymExpr::Sub(a, b)
                | SymExpr::And(a, b)
                | SymExpr::Or(a, b)
                | SymExpr::Xor(a, b)
                | SymExpr::Shl(a, b)
                | SymExpr::LShr(a, b)
                | SymExpr::AShr(a, b)
                | SymExpr::Mul(a, b) => {
                    stack.push(DropSymNode::Expr(std::mem::replace(
                        a.as_mut(),
                        SymExpr::Const(0),
                    )));
                    stack.push(DropSymNode::Expr(std::mem::replace(
                        b.as_mut(),
                        SymExpr::Const(0),
                    )));
                }
                SymExpr::Select(m, a) => {
                    stack.push(DropSymNode::Mem(std::mem::replace(
                        m.as_mut(),
                        SymMem::Init(String::new()),
                    )));
                    stack.push(DropSymNode::Expr(std::mem::replace(
                        a.as_mut(),
                        SymExpr::Const(0),
                    )));
                }
                SymExpr::Const(_)
                | SymExpr::InitReg(_)
                | SymExpr::Param(_)
                | SymExpr::PoolAddr(_)
                | SymExpr::Sym(_) => {}
            },
            DropSymNode::Mem(mut m) => {
                if let SymMem::Store(inner, a, v) = &mut m {
                    stack.push(DropSymNode::Mem(std::mem::replace(
                        inner.as_mut(),
                        SymMem::Init(String::new()),
                    )));
                    stack.push(DropSymNode::Expr(std::mem::replace(
                        a.as_mut(),
                        SymExpr::Const(0),
                    )));
                    stack.push(DropSymNode::Expr(std::mem::replace(
                        v.as_mut(),
                        SymExpr::Const(0),
                    )));
                }
            }
        }
    }
}

impl Drop for SymExpr {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match self {
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::LShr(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Mul(a, b) => {
                stack.push(DropSymNode::Expr(std::mem::replace(
                    a.as_mut(),
                    SymExpr::Const(0),
                )));
                stack.push(DropSymNode::Expr(std::mem::replace(
                    b.as_mut(),
                    SymExpr::Const(0),
                )));
            }
            SymExpr::Select(m, a) => {
                stack.push(DropSymNode::Mem(std::mem::replace(
                    m.as_mut(),
                    SymMem::Init(String::new()),
                )));
                stack.push(DropSymNode::Expr(std::mem::replace(
                    a.as_mut(),
                    SymExpr::Const(0),
                )));
            }
            SymExpr::Const(_)
            | SymExpr::InitReg(_)
            | SymExpr::Param(_)
            | SymExpr::PoolAddr(_)
            | SymExpr::Sym(_) => return,
        }
        drain_sym_drop_queue(stack);
    }
}

define_vc_tags! {
    pub enum SymMemTag for SymMem {
        Init(_) = 0,
        Store(_, _, _) = 1,
    }
}

define_vc_tags! {
    pub enum SymExprTag for SymExpr {
        Const(_) = 0,
        InitReg(_) = 1,
        Param(_) = 2,
        PoolAddr(_) = 3,
        Add(_, _) = 4,
        Sub(_, _) = 5,
        Sym(_) = 6,
        And(_, _) = 7,
        Or(_, _) = 8,
        Xor(_, _) = 9,
        Shl(_, _) = 10,
        LShr(_, _) = 11,
        AShr(_, _) = 12,
        Mul(_, _) = 13,
        Select(_, _) = 14,
    }
}

impl Drop for SymMem {
    fn drop(&mut self) {
        if let SymMem::Store(inner, a, v) = self {
            let stack = vec![
                DropSymNode::Mem(std::mem::replace(
                    inner.as_mut(),
                    SymMem::Init(String::new()),
                )),
                DropSymNode::Expr(std::mem::replace(a.as_mut(), SymExpr::Const(0))),
                DropSymNode::Expr(std::mem::replace(v.as_mut(), SymExpr::Const(0))),
            ];
            drain_sym_drop_queue(stack);
        }
    }
}

/// Immediate child of a `SymExpr` node (`H1` zero-wildcard traversal).
#[derive(Clone, Copy)]
pub enum SymChild<'a> {
    Expr(&'a SymExpr),
    Mem(&'a SymMem),
}

impl SymExpr {
    pub fn bv_add(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Add(Box::new(a), Box::new(b)).simplify()
    }

    pub fn bv_sub(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Sub(Box::new(a), Box::new(b)).simplify()
    }

    pub fn select(mem: SymMem, addr: SymExpr) -> SymExpr {
        SymExpr::Select(Box::new(mem), Box::new(addr)).simplify()
    }

    /// McCarthy read-over-write select borrowing `mem` without upfront cloning (`R3V-S4-04`).
    pub fn select_ref(mem: &SymMem, addr: &SymExpr) -> SymExpr {
        simplify_select(mem, &addr.simplify())
    }

    /// Fast iterative read-over-write select over an ALREADY-presimplified `SymMem` (built via
    /// `SymMem::store_presimplified`) and already-simplified `addr`, returning `(result, walk_work)`
    /// without cloning `mem` on hits or disjoint skips (`R3V-S4-04`).
    pub(crate) fn select_ref_presimplified(mem: &SymMem, addr: &SymExpr) -> (SymExpr, usize) {
        let mut cur = mem;
        let mut work = 0usize;
        loop {
            work = work.saturating_add(1);
            match cur {
                SymMem::Init(s) => {
                    return (
                        SymExpr::Select(Box::new(SymMem::Init(s.clone())), Box::new(addr.clone())),
                        work,
                    );
                }
                SymMem::Store(inner, store_addr, val) => {
                    match linear_const_diff_presimplified_metered(store_addr, addr, &mut work) {
                        Some(0) => return (val.as_ref().clone(), work),
                        Some(_) => cur = inner,
                        None => {
                            return (
                                SymExpr::Select(Box::new(cur.clone()), Box::new(addr.clone())),
                                work,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Single exhaustive immediate-child visitor over `SymExpr` (zero wildcards, `H1`).
    pub fn try_visit_children<'a, E>(
        &'a self,
        f: &mut impl FnMut(SymChild<'a>) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::LShr(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Mul(a, b) => {
                f(SymChild::Expr(a))?;
                f(SymChild::Expr(b))
            }
            SymExpr::Select(m, a) => {
                f(SymChild::Mem(m))?;
                f(SymChild::Expr(a))
            }
            SymExpr::Const(_)
            | SymExpr::InitReg(_)
            | SymExpr::Param(_)
            | SymExpr::PoolAddr(_)
            | SymExpr::Sym(_) => Ok(()),
        }
    }

    /// Instantiate symbolic parameters (used during out-of-order Hoare splicing!).
    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> SymExpr {
        match self {
            SymExpr::Param(name) => bindings
                .get(name)
                .cloned()
                .unwrap_or_else(|| SymExpr::Param(name.clone())),
            SymExpr::Add(a, b) => SymExpr::bv_add(a.instantiate(bindings), b.instantiate(bindings)),
            SymExpr::Sub(a, b) => SymExpr::bv_sub(a.instantiate(bindings), b.instantiate(bindings)),
            SymExpr::And(a, b) => SymExpr::And(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::Or(a, b) => SymExpr::Or(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::Xor(a, b) => SymExpr::Xor(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::Shl(a, b) => SymExpr::Shl(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::LShr(a, b) => SymExpr::LShr(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::AShr(a, b) => SymExpr::AShr(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::Mul(a, b) => SymExpr::Mul(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            )
            .simplify(),
            SymExpr::Select(m, a) => {
                SymExpr::select(m.instantiate(bindings), a.instantiate(bindings))
            }
            SymExpr::Const(_) | SymExpr::InitReg(_) | SymExpr::PoolAddr(_) | SymExpr::Sym(_) => {
                self.clone()
            }
        }
    }

    pub fn subst_sym(&self, target: &str, replacement: &SymExpr) -> SymExpr {
        match self {
            SymExpr::Sym(s) if s == target => replacement.clone(),
            SymExpr::Add(a, b) => SymExpr::bv_add(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            SymExpr::Sub(a, b) => SymExpr::bv_sub(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            SymExpr::And(a, b) => SymExpr::And(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::Or(a, b) => SymExpr::Or(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::Xor(a, b) => SymExpr::Xor(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::Shl(a, b) => SymExpr::Shl(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::LShr(a, b) => SymExpr::LShr(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::AShr(a, b) => SymExpr::AShr(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::Mul(a, b) => SymExpr::Mul(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            )
            .simplify(),
            SymExpr::Select(m, a) => SymExpr::select(
                m.subst_sym(target, replacement),
                a.subst_sym(target, replacement),
            ),
            SymExpr::Const(_)
            | SymExpr::InitReg(_)
            | SymExpr::Param(_)
            | SymExpr::PoolAddr(_)
            | SymExpr::Sym(_) => self.clone(),
        }
    }

    /// Canonical algebraic & McCarthy read-over-write simplification in `Z / 2^64 Z`.
    /// Single-pass `LinearForm` avoids `O(D * N)` re-simplification & subtree cloning on nested
    /// `Mul(const, ...)` chains (`R3V-S4-03`).
    pub fn simplify(&self) -> SymExpr {
        simplify_to_linear(self).into_expr()
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_u8(self.tag() as u8);
        match self {
            SymExpr::Const(v) | SymExpr::PoolAddr(v) => {
                h.write_u64(*v);
            }
            SymExpr::InitReg(r) => {
                h.write_u8(*r);
            }
            SymExpr::Param(s) | SymExpr::Sym(s) => {
                h.write_str(s);
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::LShr(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Mul(a, b) => {
                a.encode(h);
                b.encode(h);
            }
            SymExpr::Select(m, a) => {
                m.encode(h);
                a.encode(h);
            }
        }
    }

    pub fn encode_wire(&self, w: &mut WireWriter) {
        w.write_u8(self.tag() as u8);
        match self {
            SymExpr::Const(v) | SymExpr::PoolAddr(v) => {
                w.write_u64(*v);
            }
            SymExpr::InitReg(r) => {
                w.write_u8(*r);
            }
            SymExpr::Param(s) | SymExpr::Sym(s) => {
                w.write_str(s);
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::LShr(a, b)
            | SymExpr::AShr(a, b)
            | SymExpr::Mul(a, b) => {
                a.encode_wire(w);
                b.encode_wire(w);
            }
            SymExpr::Select(m, a) => {
                m.encode_wire(w);
                a.encode_wire(w);
            }
        }
    }

    pub fn decode_wire(r: &mut WireReader<'_>) -> Result<Self, HashError> {
        Self::decode_wire_depth(r, 0)
    }

    pub(crate) fn decode_wire_depth(
        r: &mut WireReader<'_>,
        depth: usize,
    ) -> Result<Self, HashError> {
        if depth >= MAX_VC_AST_DEPTH {
            return Err(HashError::MaxDepthExceeded(MAX_VC_AST_DEPTH));
        }
        let next = depth + 1;
        let raw = r.read_u8()?;
        let tag = SymExprTag::from_u8(raw).ok_or(HashError::InvalidWireTag("SymExpr", raw))?;
        let mut pair = || -> Result<(Box<SymExpr>, Box<SymExpr>), HashError> {
            Ok((
                Box::new(SymExpr::decode_wire_depth(r, next)?),
                Box::new(SymExpr::decode_wire_depth(r, next)?),
            ))
        };
        Ok(match tag {
            SymExprTag::Const => SymExpr::Const(r.read_u64()?),
            SymExprTag::InitReg => SymExpr::InitReg(r.read_u8()?),
            SymExprTag::Param => SymExpr::Param(r.read_str()?),
            SymExprTag::PoolAddr => SymExpr::PoolAddr(r.read_u64()?),
            SymExprTag::Add => {
                let (a, b) = pair()?;
                SymExpr::Add(a, b)
            }
            SymExprTag::Sub => {
                let (a, b) = pair()?;
                SymExpr::Sub(a, b)
            }
            SymExprTag::Sym => SymExpr::Sym(r.read_str()?),
            SymExprTag::And => {
                let (a, b) = pair()?;
                SymExpr::And(a, b)
            }
            SymExprTag::Or => {
                let (a, b) = pair()?;
                SymExpr::Or(a, b)
            }
            SymExprTag::Xor => {
                let (a, b) = pair()?;
                SymExpr::Xor(a, b)
            }
            SymExprTag::Shl => {
                let (a, b) = pair()?;
                SymExpr::Shl(a, b)
            }
            SymExprTag::LShr => {
                let (a, b) = pair()?;
                SymExpr::LShr(a, b)
            }
            SymExprTag::AShr => {
                let (a, b) = pair()?;
                SymExpr::AShr(a, b)
            }
            SymExprTag::Mul => {
                let (a, b) = pair()?;
                SymExpr::Mul(a, b)
            }
            SymExprTag::Select => SymExpr::Select(
                Box::new(SymMem::decode_wire_depth(r, next)?),
                Box::new(SymExpr::decode_wire_depth(r, next)?),
            ),
        })
    }

    /// Render to standard SMT-LIB2 `(_ BitVec 64)` syntax.
    pub fn to_smt2(&self) -> String {
        match self {
            SymExpr::Const(v) => format!("(_ bv{v} 64)"),
            SymExpr::InitReg(r) => format!("init_x{r}"),
            SymExpr::Param(s) => format!("param_{}", smt_ident(s)),
            SymExpr::PoolAddr(k) => format!("pool_{k}"),
            SymExpr::Add(a, b) => format!("(bvadd {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Sub(a, b) => format!("(bvsub {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Sym(s) => format!("sym_{}", smt_ident(s)),
            SymExpr::And(a, b) => format!("(bvand {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Or(a, b) => format!("(bvor {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Xor(a, b) => format!("(bvxor {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Shl(a, b) => format!("(bvshl {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::LShr(a, b) => format!("(bvlshr {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::AShr(a, b) => format!("(bvashr {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Mul(a, b) => format!("(bvmul {} {})", a.to_smt2(), b.to_smt2()),
            SymExpr::Select(m, a) => format!("(select {} {})", m.to_smt2(), a.to_smt2()),
        }
    }
}

/// Check if `a - b` cancels to a 64-bit constant `k` modulo `2^64` when `a` and `b` are ALREADY
/// simplified, without re-invoking `.simplify()` on opaque subexpressions (`O(N)` linear on nested
/// `Select`s and `Mul(Const(k), x)` linear combinations, `R9-S4-02`, `R10-S4-01`).
fn linear_const_diff_presimplified(a: &SymExpr, b: &SymExpr) -> Option<u64> {
    let mut work = 0usize;
    linear_const_diff_presimplified_metered(a, b, &mut work)
}

fn linear_const_diff_presimplified_metered(
    a: &SymExpr,
    b: &SymExpr,
    work: &mut usize,
) -> Option<u64> {
    let mut coeffs: BTreeMap<SymAtom, u64> = BTreeMap::new();
    let mut const_acc: u64 = 0;
    collect_linear_presimplified(a, 1, &mut coeffs, &mut const_acc, work);
    collect_linear_presimplified(b, u64::MAX, &mut coeffs, &mut const_acc, work);
    if coeffs.values().all(|&c| c == 0) {
        Some(const_acc)
    } else {
        None
    }
}

fn rebuild_linear(mut coeffs: BTreeMap<SymAtom, u64>, const_acc: u64) -> SymExpr {
    coeffs.retain(|_, c| *c != 0);

    let mut pos: Vec<SymExpr> = Vec::new();
    let mut neg: Vec<SymExpr> = Vec::new();
    for (atom, c) in coeffs {
        let is_opaque = matches!(atom, SymAtom::Opaque(_));
        let expr = atom.into_expr();
        let neg_c = c.wrapping_neg();
        if c == 1 {
            pos.push(expr);
        } else if neg_c == 1 {
            neg.push(expr);
        } else if !is_opaque && c <= 4 {
            for _ in 0..c {
                pos.push(expr.clone());
            }
        } else if !is_opaque && neg_c <= 4 {
            for _ in 0..neg_c {
                neg.push(expr.clone());
            }
        } else if (c as i64) < 0 && (c as i64) > -4096 {
            neg.push(SymExpr::Mul(
                Box::new(SymExpr::Const(neg_c)),
                Box::new(expr),
            ));
        } else {
            pos.push(SymExpr::Mul(Box::new(SymExpr::Const(c)), Box::new(expr)));
        }
    }

    // Fold into a balanced `O(log k)` Add tree so deep linear sums never create `O(k)` stack spines (`R12-S4-02`).
    fn fold_balanced_add(mut terms: Vec<SymExpr>) -> Option<SymExpr> {
        if terms.is_empty() {
            return None;
        }
        while terms.len() > 1 {
            let mut next = Vec::with_capacity(terms.len().div_ceil(2));
            let mut it = terms.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    next.push(SymExpr::Add(Box::new(a), Box::new(b)));
                } else {
                    next.push(a);
                }
            }
            terms = next;
        }
        terms.pop()
    }

    let mut acc = fold_balanced_add(pos);
    if let Some(neg_sum) = fold_balanced_add(neg) {
        acc = Some(match acc {
            None => SymExpr::Sub(Box::new(SymExpr::Const(0)), Box::new(neg_sum)),
            Some(prev) => SymExpr::Sub(Box::new(prev), Box::new(neg_sum)),
        });
    }
    match (acc, const_acc) {
        (None, c) => SymExpr::Const(c),
        (Some(e), 0) => e,
        (Some(e), c) => {
            let signed = c as i64;
            if signed < 0 && signed > -4096 {
                SymExpr::Sub(Box::new(e), Box::new(SymExpr::Const((-signed) as u64)))
            } else {
                SymExpr::Add(Box::new(e), Box::new(SymExpr::Const(c)))
            }
        }
    }
}

/// Iterative `O(1)`-stack check for whether `root` contains any `SymExpr::Select` (`R11-S4-03`).
pub(crate) fn expr_contains_select(root: &SymExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            SymExpr::Select(_, _) => return true,
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::And(a, b)
            | SymExpr::Or(a, b)
            | SymExpr::Xor(a, b)
            | SymExpr::Shl(a, b)
            | SymExpr::LShr(a, b)
            | SymExpr::AShr(a, b) => {
                stack.push(a);
                stack.push(b);
            }
            SymExpr::Const(_)
            | SymExpr::InitReg(_)
            | SymExpr::Param(_)
            | SymExpr::PoolAddr(_)
            | SymExpr::Sym(_) => {}
        }
    }
    false
}

/// Returns `true` when an unresolved memory load should be bound to a fresh symbolic `Param`
/// + exact equality assumption to prevent `O(2^N)` / `O(M^N)` AST cloning (`R10-S4-02`, `R11-S4-02`, `R11-S4-03`).
pub(crate) fn needs_load_binding(expr: &SymExpr) -> bool {
    match expr {
        SymExpr::Select(m, addr) => matches!(**m, SymMem::Store(..)) || expr_contains_select(addr),
        _ => false,
    }
}

/// Iterative `O(1)`-stack AST node counter capped at `cap` (`R10-S4-02`).
pub(crate) fn expr_node_count_capped(root: &SymExpr, cap: usize) -> usize {
    enum Item<'a> {
        E(&'a SymExpr),
        M(&'a SymMem),
    }
    let mut stack = vec![Item::E(root)];
    let mut count = 0usize;
    while let Some(it) = stack.pop() {
        count += 1;
        if count >= cap {
            return cap;
        }
        match it {
            Item::E(e) => {
                let _ = e.try_visit_children(&mut |child| {
                    match child {
                        SymChild::Expr(sub) => stack.push(Item::E(sub)),
                        SymChild::Mem(mem) => stack.push(Item::M(mem)),
                    }
                    Ok::<(), ()>(())
                });
            }
            Item::M(m) => {
                if let SymMem::Store(inner, a, v) = m {
                    stack.push(Item::M(inner));
                    stack.push(Item::E(a));
                    stack.push(Item::E(v));
                }
            }
        }
    }
    count
}

pub(crate) fn mem_node_count_capped(root: &SymMem, cap: usize) -> usize {
    let mut cur = root;
    let mut count = 0usize;
    loop {
        count += 1;
        if count >= cap {
            return cap;
        }
        match cur {
            SymMem::Init(_) => return count,
            SymMem::Store(inner, a, v) => {
                let rem = cap - count;
                count += expr_node_count_capped(a, rem);
                if count >= cap {
                    return cap;
                }
                let rem2 = cap - count;
                count += expr_node_count_capped(v, rem2);
                if count >= cap {
                    return cap;
                }
                cur = inner;
            }
        }
    }
}

pub(crate) fn pred_node_count_capped(root: &Pred, cap: usize) -> usize {
    let mut stack = vec![root];
    let mut count = 0usize;
    while let Some(p) = stack.pop() {
        count += 1;
        if count >= cap {
            return cap;
        }
        match p {
            Pred::True | Pred::False => {}
            Pred::Eq(a, b)
            | Pred::Ne(a, b)
            | Pred::ULt(a, b)
            | Pred::ULe(a, b)
            | Pred::SLt(a, b)
            | Pred::SLe(a, b) => {
                count += expr_node_count_capped(a, cap - count);
                if count >= cap {
                    return cap;
                }
                count += expr_node_count_capped(b, cap - count);
                if count >= cap {
                    return cap;
                }
            }
            Pred::Aligned(a, _) => {
                count += expr_node_count_capped(a, cap - count);
                if count >= cap {
                    return cap;
                }
            }
            Pred::Not(sub) => stack.push(sub),
            Pred::Implies(a, b) => {
                stack.push(a);
                stack.push(b);
            }
            Pred::And(ps) | Pred::Or(ps) => {
                for sub in ps {
                    stack.push(sub);
                }
            }
        }
    }
    count
}

/// McCarthy read-over-write simplification for `(select mem addr)` where `addr` is ALREADY simplified:
/// - `select(store(m, a, v), b)` -> `v` when `a - b == 0`
/// - `select(store(m, a, v), b)` -> `select(m, b)` when `a - b == Const(k)` with `k != 0` (disjoint slots!)
fn simplify_select(mem: &SymMem, addr: &SymExpr) -> SymExpr {
    match mem {
        SymMem::Init(s) => {
            SymExpr::Select(Box::new(SymMem::Init(s.clone())), Box::new(addr.clone()))
        }
        SymMem::Store(inner, store_addr, val) => {
            let sa = store_addr.simplify();
            match linear_const_diff_presimplified(&sa, addr) {
                Some(0) => val.simplify(),
                Some(_) => simplify_select(inner, addr),
                None => SymExpr::Select(
                    Box::new(SymMem::Store(
                        Box::new(inner.simplify()),
                        Box::new(sa),
                        Box::new(val.simplify()),
                    )),
                    Box::new(addr.clone()),
                ),
            }
        }
    }
}

fn smt_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() {
            out.push(b as char);
        } else {
            out.push_str(&format!("_{b:02x}_"));
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SymAtom {
    InitReg(u8),
    Param(String),
    PoolAddr(u64),
    Sym(String),
    Opaque(SymExpr),
}

impl SymAtom {
    fn into_expr(self) -> SymExpr {
        match self {
            SymAtom::InitReg(r) => SymExpr::InitReg(r),
            SymAtom::Param(s) => SymExpr::Param(s),
            SymAtom::PoolAddr(k) => SymExpr::PoolAddr(k),
            SymAtom::Sym(s) => SymExpr::Sym(s),
            SymAtom::Opaque(e) => e,
        }
    }
}

fn collect_linear_presimplified(
    root: &SymExpr,
    init_scale: u64,
    coeffs: &mut BTreeMap<SymAtom, u64>,
    const_acc: &mut u64,
    work: &mut usize,
) {
    if init_scale == 0 {
        return;
    }
    let mut stack: Vec<(&SymExpr, u64)> = vec![(root, init_scale)];
    while let Some((expr, scale)) = stack.pop() {
        *work = work.saturating_add(1);
        if scale == 0 {
            continue;
        }
        match expr {
            SymExpr::Const(v) => {
                *const_acc = const_acc.wrapping_add(scale.wrapping_mul(*v));
            }
            SymExpr::InitReg(r) => {
                let e = coeffs.entry(SymAtom::InitReg(*r)).or_insert(0);
                *e = e.wrapping_add(scale);
            }
            SymExpr::Param(s) => {
                let e = coeffs.entry(SymAtom::Param(s.clone())).or_insert(0);
                *e = e.wrapping_add(scale);
            }
            SymExpr::PoolAddr(k) => {
                let e = coeffs.entry(SymAtom::PoolAddr(*k)).or_insert(0);
                *e = e.wrapping_add(scale);
            }
            SymExpr::Sym(s) => {
                let e = coeffs.entry(SymAtom::Sym(s.clone())).or_insert(0);
                *e = e.wrapping_add(scale);
            }
            SymExpr::Add(a, b) => {
                stack.push((b, scale));
                stack.push((a, scale));
            }
            SymExpr::Sub(a, b) => {
                stack.push((b, scale.wrapping_neg()));
                stack.push((a, scale));
            }
            // Fold constant-scaled products linearly modulo 2^64 (`R10-S4-01`)!
            SymExpr::Mul(a, b) => {
                if let SymExpr::Const(k) = a.as_ref() {
                    stack.push((b, scale.wrapping_mul(*k)));
                } else if let SymExpr::Const(k) = b.as_ref() {
                    stack.push((a, scale.wrapping_mul(*k)));
                } else {
                    let e = coeffs.entry(SymAtom::Opaque(expr.clone())).or_insert(0);
                    *e = e.wrapping_add(scale);
                }
            }
            other => {
                let e = coeffs.entry(SymAtom::Opaque(other.clone())).or_insert(0);
                *e = e.wrapping_add(scale);
            }
        }
    }
}

/// Multiplicative inverse of an odd `u64` in `Z / 2^64 Z` (5 Newton-Raphson iterations).
#[inline]
fn mod_inv_odd_u64(a: u64) -> u64 {
    debug_assert!(a & 1 == 1);
    let mut x = a;
    for _ in 0..5 {
        x = x.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

/// Lazy-scaled linear form `const_acc + scale * sum(c * atom)` in `Z / 2^64 Z` (`R3V-S4-03`).
/// Constant scaling is `O(1)` with zero cloning; small-to-large merging + 2-adic even-scale
/// flushing guarantees `O(N log^2 N)` worst-case across arbitrary `Add`/`Sub`/`Mul` trees.
struct LinearForm {
    scale: u64,
    coeffs: BTreeMap<SymAtom, u64>,
    const_acc: u64,
}

impl LinearForm {
    fn const_val(v: u64) -> Self {
        Self {
            scale: 1,
            coeffs: BTreeMap::new(),
            const_acc: v,
        }
    }

    fn flush_scale(&mut self) {
        if self.scale == 1 {
            return;
        }
        let s = self.scale;
        self.scale = 1;
        if s == 0 {
            self.coeffs.clear();
            return;
        }
        self.coeffs.retain(|_, c| {
            *c = c.wrapping_mul(s);
            *c != 0
        });
    }

    fn is_const(&mut self) -> bool {
        if self.scale & 1 == 0 {
            self.flush_scale();
        }
        self.coeffs.is_empty()
    }

    fn mul_const(&mut self, k: u64) {
        if k == 0 {
            self.coeffs.clear();
            self.scale = 1;
            self.const_acc = 0;
        } else {
            self.scale = self.scale.wrapping_mul(k);
            self.const_acc = self.const_acc.wrapping_mul(k);
            if self.scale == 0 {
                self.coeffs.clear();
                self.scale = 1;
            }
        }
    }

    fn add_atom(&mut self, atom: SymAtom, eff_coeff: u64) {
        if eff_coeff == 0 {
            return;
        }
        if self.coeffs.is_empty() {
            self.scale = 1;
            self.coeffs.insert(atom, eff_coeff);
            return;
        }
        if self.scale & 1 == 0 {
            self.flush_scale();
        }
        let stored_delta = if self.scale == 1 {
            eff_coeff
        } else {
            eff_coeff.wrapping_mul(mod_inv_odd_u64(self.scale))
        };
        if stored_delta == 0 {
            return;
        }
        match self.coeffs.entry(atom) {
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let next = o.get().wrapping_add(stored_delta);
                if next == 0 {
                    o.remove();
                } else {
                    *o.get_mut() = next;
                }
            }
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(stored_delta);
            }
        }
    }

    fn add_scaled(&mut self, mut other: LinearForm, factor: u64) {
        if factor == 0 {
            return;
        }
        other.mul_const(factor);
        self.const_acc = self.const_acc.wrapping_add(other.const_acc);
        if other.coeffs.is_empty() {
            return;
        }
        if self.coeffs.is_empty() {
            self.scale = other.scale;
            self.coeffs = other.coeffs;
            return;
        }
        if other.coeffs.len() > self.coeffs.len() {
            std::mem::swap(&mut self.scale, &mut other.scale);
            std::mem::swap(&mut self.coeffs, &mut other.coeffs);
        }
        if self.scale & 1 == 0 {
            self.flush_scale();
        }
        let inv = if self.scale == 1 {
            1
        } else {
            mod_inv_odd_u64(self.scale)
        };
        let other_scale = other.scale;
        for (atom, oc) in other.coeffs {
            let eff = oc.wrapping_mul(other_scale);
            if eff == 0 {
                continue;
            }
            let stored_delta = if inv == 1 { eff } else { eff.wrapping_mul(inv) };
            match self.coeffs.entry(atom) {
                std::collections::btree_map::Entry::Occupied(mut o) => {
                    let next = o.get().wrapping_add(stored_delta);
                    if next == 0 {
                        o.remove();
                    } else {
                        *o.get_mut() = next;
                    }
                }
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(stored_delta);
                }
            }
        }
    }

    fn add_presimplified_owned(&mut self, expr: SymExpr, init_scale: u64) {
        if init_scale == 0 {
            return;
        }
        let mut stack: Vec<(SymExpr, u64)> = vec![(expr, init_scale)];
        while let Some((mut cur, scale)) = stack.pop() {
            if scale == 0 {
                continue;
            }
            match &mut cur {
                SymExpr::Const(v) => {
                    self.const_acc = self.const_acc.wrapping_add(scale.wrapping_mul(*v));
                }
                SymExpr::InitReg(r) => self.add_atom(SymAtom::InitReg(*r), scale),
                SymExpr::Param(s) => self.add_atom(SymAtom::Param(std::mem::take(s)), scale),
                SymExpr::PoolAddr(k) => self.add_atom(SymAtom::PoolAddr(*k), scale),
                SymExpr::Sym(s) => self.add_atom(SymAtom::Sym(std::mem::take(s)), scale),
                SymExpr::Add(a, b) => {
                    let lhs = std::mem::replace(a.as_mut(), SymExpr::Const(0));
                    let rhs = std::mem::replace(b.as_mut(), SymExpr::Const(0));
                    stack.push((rhs, scale));
                    stack.push((lhs, scale));
                }
                SymExpr::Sub(a, b) => {
                    let lhs = std::mem::replace(a.as_mut(), SymExpr::Const(0));
                    let rhs = std::mem::replace(b.as_mut(), SymExpr::Const(0));
                    stack.push((rhs, scale.wrapping_neg()));
                    stack.push((lhs, scale));
                }
                SymExpr::Mul(a, b) => {
                    if let SymExpr::Const(k) = a.as_ref() {
                        let k = *k;
                        let rhs = std::mem::replace(b.as_mut(), SymExpr::Const(0));
                        stack.push((rhs, scale.wrapping_mul(k)));
                    } else if let SymExpr::Const(k) = b.as_ref() {
                        let k = *k;
                        let lhs = std::mem::replace(a.as_mut(), SymExpr::Const(0));
                        stack.push((lhs, scale.wrapping_mul(k)));
                    } else {
                        self.add_atom(SymAtom::Opaque(cur), scale);
                    }
                }
                _ => self.add_atom(SymAtom::Opaque(cur), scale),
            }
        }
    }

    fn into_expr(mut self) -> SymExpr {
        self.flush_scale();
        rebuild_linear(self.coeffs, self.const_acc)
    }
}

fn simplify_nonlinear(expr: &SymExpr) -> SymExpr {
    match expr {
        SymExpr::And(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                return SymExpr::Const(x & y);
            }
            if sa == SymExpr::Const(0) || sb == SymExpr::Const(0) {
                return SymExpr::Const(0);
            }
            if sa == sb {
                return sa;
            }
            SymExpr::And(Box::new(sa), Box::new(sb))
        }
        SymExpr::Or(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                return SymExpr::Const(x | y);
            }
            if sa == SymExpr::Const(0) {
                return sb;
            }
            if sb == SymExpr::Const(0) {
                return sa;
            }
            if sa == sb {
                return sa;
            }
            SymExpr::Or(Box::new(sa), Box::new(sb))
        }
        SymExpr::Xor(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                return SymExpr::Const(x ^ y);
            }
            if sa == sb {
                return SymExpr::Const(0);
            }
            if sa == SymExpr::Const(0) {
                return sb;
            }
            if sb == SymExpr::Const(0) {
                return sa;
            }
            SymExpr::Xor(Box::new(sa), Box::new(sb))
        }
        SymExpr::Shl(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                return SymExpr::Const(if *y >= 64 {
                    0
                } else {
                    x.wrapping_shl(*y as u32)
                });
            }
            SymExpr::Shl(Box::new(sa), Box::new(sb))
        }
        SymExpr::LShr(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                return SymExpr::Const(if *y >= 64 { 0 } else { x >> (*y as u32) });
            }
            SymExpr::LShr(Box::new(sa), Box::new(sb))
        }
        SymExpr::AShr(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (&sa, &sb) {
                let sh = (*y).min(63) as u32;
                return SymExpr::Const(((*x as i64) >> sh) as u64);
            }
            SymExpr::AShr(Box::new(sa), Box::new(sb))
        }
        SymExpr::Select(m, addr) => simplify_select(m, &addr.simplify()),
        other => other.clone(),
    }
}

fn simplify_to_linear(root: &SymExpr) -> LinearForm {
    let mut out = LinearForm::const_val(0);
    let mut stack: Vec<(&SymExpr, u64)> = vec![(root, 1)];
    while let Some((expr, scale)) = stack.pop() {
        if scale == 0 {
            continue;
        }
        match expr {
            SymExpr::Const(v) => {
                out.const_acc = out.const_acc.wrapping_add(scale.wrapping_mul(*v));
            }
            SymExpr::InitReg(r) => out.add_atom(SymAtom::InitReg(*r), scale),
            SymExpr::Param(s) => out.add_atom(SymAtom::Param(s.clone()), scale),
            SymExpr::PoolAddr(k) => out.add_atom(SymAtom::PoolAddr(*k), scale),
            SymExpr::Sym(s) => out.add_atom(SymAtom::Sym(s.clone()), scale),
            SymExpr::Add(a, b) => {
                stack.push((b, scale));
                stack.push((a, scale));
            }
            SymExpr::Sub(a, b) => {
                stack.push((b, scale.wrapping_neg()));
                stack.push((a, scale));
            }
            SymExpr::Mul(a, b) => {
                if let SymExpr::Const(k) = a.as_ref() {
                    stack.push((b, scale.wrapping_mul(*k)));
                } else if let SymExpr::Const(k) = b.as_ref() {
                    stack.push((a, scale.wrapping_mul(*k)));
                } else {
                    let mut la = simplify_to_linear(a);
                    if la.is_const() {
                        stack.push((b, scale.wrapping_mul(la.const_acc)));
                    } else {
                        let mut lb = simplify_to_linear(b);
                        if lb.is_const() {
                            out.add_scaled(la, scale.wrapping_mul(lb.const_acc));
                        } else {
                            let sa = la.into_expr();
                            let sb = lb.into_expr();
                            out.add_atom(
                                SymAtom::Opaque(SymExpr::Mul(Box::new(sa), Box::new(sb))),
                                scale,
                            );
                        }
                    }
                }
            }
            other => {
                let simp = simplify_nonlinear(other);
                out.add_presimplified_owned(simp, scale);
            }
        }
    }
    out
}

/// First-order machine-state predicate (SMT-LIB2 `QF_ABV` aligned, erased `0` at runtime).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pred {
    True,
    False,
    Eq(SymExpr, SymExpr),
    Ne(SymExpr, SymExpr),
    /// `expr % align == 0` (where `align` is a power of two).
    Aligned(SymExpr, u64),
    And(Vec<Pred>),
    ULt(SymExpr, SymExpr),
    ULe(SymExpr, SymExpr),
    SLt(SymExpr, SymExpr),
    SLe(SymExpr, SymExpr),
    Not(Box<Pred>),
    Or(Vec<Pred>),
    Implies(Box<Pred>, Box<Pred>),
}

define_vc_tags! {
    pub enum PredTag for Pred {
        True = 0,
        False = 1,
        Eq(_, _) = 2,
        Ne(_, _) = 3,
        Aligned(_, _) = 4,
        And(_) = 5,
        ULt(_, _) = 6,
        ULe(_, _) = 7,
        SLt(_, _) = 8,
        SLe(_, _) = 9,
        Not(_) = 10,
        Or(_) = 11,
        Implies(_, _) = 12,
    }
}

impl Pred {
    pub fn eq(a: SymExpr, b: SymExpr) -> Pred {
        Pred::Eq(a.simplify(), b.simplify())
    }

    pub fn ne(a: SymExpr, b: SymExpr) -> Pred {
        Pred::Ne(a.simplify(), b.simplify())
    }

    pub fn aligned(e: SymExpr, align: u64) -> Pred {
        Pred::Aligned(e.simplify(), align)
    }

    pub fn and(preds: Vec<Pred>) -> Pred {
        let mut flat = Vec::new();
        for p in preds {
            match p {
                Pred::True => {}
                Pred::False => return Pred::False,
                Pred::And(sub) => flat.extend(sub),
                other => flat.push(other),
            }
        }
        match flat.len() {
            0 => Pred::True,
            1 => flat.pop().unwrap(),
            _ => Pred::And(flat),
        }
    }

    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> Pred {
        match self {
            Pred::True => Pred::True,
            Pred::False => Pred::False,
            Pred::Eq(a, b) => Pred::eq(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::Ne(a, b) => Pred::ne(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::Aligned(e, a) => Pred::aligned(e.instantiate(bindings), *a),
            Pred::And(ps) => Pred::and(ps.iter().map(|p| p.instantiate(bindings)).collect()),
            Pred::ULt(a, b) => Pred::ULt(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::ULe(a, b) => Pred::ULe(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::SLt(a, b) => Pred::SLt(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::SLe(a, b) => Pred::SLe(a.instantiate(bindings), b.instantiate(bindings)),
            Pred::Not(p) => Pred::Not(Box::new(p.instantiate(bindings))),
            Pred::Or(ps) => Pred::Or(ps.iter().map(|p| p.instantiate(bindings)).collect()),
            Pred::Implies(a, b) => Pred::Implies(
                Box::new(a.instantiate(bindings)),
                Box::new(b.instantiate(bindings)),
            ),
        }
    }

    pub fn subst_sym(&self, target: &str, replacement: &SymExpr) -> Pred {
        match self {
            Pred::True => Pred::True,
            Pred::False => Pred::False,
            Pred::Eq(a, b) => Pred::eq(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::Ne(a, b) => Pred::ne(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::Aligned(e, a) => Pred::aligned(e.subst_sym(target, replacement), *a),
            Pred::And(ps) => Pred::and(
                ps.iter()
                    .map(|p| p.subst_sym(target, replacement))
                    .collect(),
            ),
            Pred::ULt(a, b) => Pred::ULt(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::ULe(a, b) => Pred::ULe(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::SLt(a, b) => Pred::SLt(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::SLe(a, b) => Pred::SLe(
                a.subst_sym(target, replacement),
                b.subst_sym(target, replacement),
            ),
            Pred::Not(p) => Pred::Not(Box::new(p.subst_sym(target, replacement))),
            Pred::Or(ps) => Pred::Or(
                ps.iter()
                    .map(|p| p.subst_sym(target, replacement))
                    .collect(),
            ),
            Pred::Implies(a, b) => Pred::Implies(
                Box::new(a.subst_sym(target, replacement)),
                Box::new(b.subst_sym(target, replacement)),
            ),
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_u8(self.tag() as u8);
        match self {
            Pred::True | Pred::False => {}
            Pred::Eq(a, b)
            | Pred::Ne(a, b)
            | Pred::ULt(a, b)
            | Pred::ULe(a, b)
            | Pred::SLt(a, b)
            | Pred::SLe(a, b) => {
                a.encode(h);
                b.encode(h);
            }
            Pred::Aligned(e, a) => {
                h.write_u64(*a);
                e.encode(h);
            }
            Pred::And(ps) | Pred::Or(ps) => {
                h.write_usize(ps.len());
                for p in ps {
                    p.encode(h);
                }
            }
            Pred::Not(p) => {
                p.encode(h);
            }
            Pred::Implies(a, b) => {
                a.encode(h);
                b.encode(h);
            }
        }
    }

    pub fn encode_wire(&self, w: &mut WireWriter) {
        w.write_u8(self.tag() as u8);
        match self {
            Pred::True | Pred::False => {}
            Pred::Eq(a, b)
            | Pred::Ne(a, b)
            | Pred::ULt(a, b)
            | Pred::ULe(a, b)
            | Pred::SLt(a, b)
            | Pred::SLe(a, b) => {
                a.encode_wire(w);
                b.encode_wire(w);
            }
            Pred::Aligned(e, a) => {
                w.write_u64(*a);
                e.encode_wire(w);
            }
            Pred::And(ps) | Pred::Or(ps) => {
                w.write_u32(ps.len() as u32);
                for sub in ps {
                    sub.encode_wire(w);
                }
            }
            Pred::Not(sub) => {
                sub.encode_wire(w);
            }
            Pred::Implies(a, b) => {
                a.encode_wire(w);
                b.encode_wire(w);
            }
        }
    }

    pub fn decode_wire(r: &mut WireReader<'_>) -> Result<Self, HashError> {
        Self::decode_wire_depth(r, 0)
    }

    fn decode_wire_depth(r: &mut WireReader<'_>, depth: usize) -> Result<Self, HashError> {
        if depth >= MAX_VC_AST_DEPTH {
            return Err(HashError::MaxDepthExceeded(MAX_VC_AST_DEPTH));
        }
        let next = depth + 1;
        let raw = r.read_u8()?;
        let tag = PredTag::from_u8(raw).ok_or(HashError::InvalidWireTag("Pred", raw))?;
        Ok(match tag {
            PredTag::True => Pred::True,
            PredTag::False => Pred::False,
            PredTag::Eq => Pred::Eq(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::Ne => Pred::Ne(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::Aligned => {
                let align = r.read_u64()?;
                Pred::Aligned(SymExpr::decode_wire_depth(r, next)?, align)
            }
            PredTag::And => {
                let len = r.read_u32()? as usize;
                let mut ps = Vec::with_capacity(len.min(128));
                for _ in 0..len {
                    ps.push(Pred::decode_wire_depth(r, next)?);
                }
                Pred::And(ps)
            }
            PredTag::ULt => Pred::ULt(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::ULe => Pred::ULe(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::SLt => Pred::SLt(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::SLe => Pred::SLe(
                SymExpr::decode_wire_depth(r, next)?,
                SymExpr::decode_wire_depth(r, next)?,
            ),
            PredTag::Not => Pred::Not(Box::new(Pred::decode_wire_depth(r, next)?)),
            PredTag::Or => {
                let len = r.read_u32()? as usize;
                let mut ps = Vec::with_capacity(len.min(128));
                for _ in 0..len {
                    ps.push(Pred::decode_wire_depth(r, next)?);
                }
                Pred::Or(ps)
            }
            PredTag::Implies => Pred::Implies(
                Box::new(Pred::decode_wire_depth(r, next)?),
                Box::new(Pred::decode_wire_depth(r, next)?),
            ),
        })
    }

    pub fn to_smt2(&self) -> String {
        match self {
            Pred::True => "true".into(),
            Pred::False => "false".into(),
            Pred::Eq(a, b) => format!("(= {} {})", a.to_smt2(), b.to_smt2()),
            Pred::Ne(a, b) => format!("(not (= {} {}))", a.to_smt2(), b.to_smt2()),
            Pred::Aligned(e, align) => {
                if *align == 0 {
                    "false".into()
                } else if *align == 1 {
                    "true".into()
                } else if align.is_power_of_two() {
                    let mask = align - 1;
                    format!("(= (bvand {} (_ bv{mask} 64)) (_ bv0 64))", e.to_smt2())
                } else {
                    format!("(= (bvurem {} (_ bv{align} 64)) (_ bv0 64))", e.to_smt2())
                }
            }
            Pred::And(ps) => {
                if ps.is_empty() {
                    return "true".into();
                }
                if ps.len() == 1 {
                    return ps[0].to_smt2();
                }
                let parts: Vec<String> = ps.iter().map(Pred::to_smt2).collect();
                format!("(and {})", parts.join(" "))
            }
            Pred::ULt(a, b) => format!("(bvult {} {})", a.to_smt2(), b.to_smt2()),
            Pred::ULe(a, b) => format!("(bvule {} {})", a.to_smt2(), b.to_smt2()),
            Pred::SLt(a, b) => format!("(bvslt {} {})", a.to_smt2(), b.to_smt2()),
            Pred::SLe(a, b) => format!("(bvsle {} {})", a.to_smt2(), b.to_smt2()),
            Pred::Not(p) => format!("(not {})", p.to_smt2()),
            Pred::Or(ps) => {
                if ps.is_empty() {
                    return "false".into();
                }
                if ps.len() == 1 {
                    return ps[0].to_smt2();
                }
                let parts: Vec<String> = ps.iter().map(Pred::to_smt2).collect();
                format!("(or {})", parts.join(" "))
            }
            Pred::Implies(a, b) => format!("(=> {} {})", a.to_smt2(), b.to_smt2()),
        }
    }
}

/// One self-contained verification condition: `assumptions ==> goal`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VerificationCondition {
    pub name: String,
    pub assumptions: Vec<Pred>,
    pub goal: Pred,
}

impl VerificationCondition {
    pub fn new(name: impl Into<String>, assumptions: Vec<Pred>, goal: Pred) -> Self {
        Self {
            name: name.into(),
            assumptions,
            goal,
        }
    }

    /// Prune assumptions down to the transitive variable cone-of-influence of `goal`
    /// (and drop all assumptions for tautological `e == e` / `True` goals).
    ///
    /// Keeps `GoalHash` stable against unrelated ambient assumptions (e.g., changing
    /// `stack_align` from 16 to 32 does not bust caches for functional or callee-saved VCs)
    /// and yields smaller, faster SMT-LIB2 queries.
    pub fn relevant_assumptions(&self) -> Vec<Pred> {
        let mut flat = Vec::new();
        for a in &self.assumptions {
            flatten_and(a, &mut flat);
        }
        match &self.goal {
            Pred::True => return Vec::new(),
            Pred::Eq(l, r)
                if SymExpr::bv_sub(l.clone(), r.clone()).simplify() == SymExpr::Const(0) =>
            {
                return Vec::new();
            }
            _ => {}
        }
        // Build inverted var -> assumption index ONCE and run O(V + E) BFS from goal vars (`R13-S4-02`).
        let mut goal_vars = BTreeMap::<String, ()>::new();
        collect_pred_vars(&self.goal, &mut goal_vars);

        let mut assump_vars: Vec<Vec<String>> = Vec::with_capacity(flat.len());
        let mut var_to_assumps: HashMap<String, Vec<usize>> = HashMap::new();
        let mut used = vec![false; flat.len()];
        let mut kept: Vec<Pred> = Vec::new();
        let mut seen_vars: HashSet<String> = HashSet::with_capacity(goal_vars.len() + flat.len());
        let mut queue: VecDeque<String> = VecDeque::with_capacity(goal_vars.len());

        for k in goal_vars.into_keys() {
            if seen_vars.insert(k.clone()) {
                queue.push_back(k);
            }
        }

        for (i, a) in flat.iter().enumerate() {
            let mut avars = BTreeMap::new();
            collect_pred_vars(a, &mut avars);
            let vars: Vec<String> = avars.into_keys().collect();
            if matches!(a, Pred::False) || vars.is_empty() {
                used[i] = true;
                kept.push(a.clone());
                for v in &vars {
                    if seen_vars.insert(v.clone()) {
                        queue.push_back(v.clone());
                    }
                }
            } else {
                for v in &vars {
                    var_to_assumps.entry(v.clone()).or_default().push(i);
                }
            }
            assump_vars.push(vars);
        }

        while let Some(v) = queue.pop_front() {
            if let Some(indices) = var_to_assumps.get(&v) {
                for &i in indices {
                    if !used[i] {
                        used[i] = true;
                        kept.push(flat[i].clone());
                        for u in &assump_vars[i] {
                            if seen_vars.insert(u.clone()) {
                                queue.push_back(u.clone());
                            }
                        }
                    }
                }
            }
        }
        kept.sort();
        kept.dedup();
        kept
    }

    /// Semantic `GoalHash` over the pruned cone-of-influence (excludes human `name` and
    /// unrelated ambient assumptions so renaming or unrelated overrides never bust caches!).
    pub fn goal_hash(&self) -> GoalHash {
        let mut h = GoalHash::hasher();
        let relevant = self.relevant_assumptions();
        h.write_usize(relevant.len());
        for a in &relevant {
            a.encode(&mut h);
        }
        self.goal.encode(&mut h);
        GoalHash::from_digest(h.finish())
    }

    /// Render a complete, self-contained SMT-LIB2 `(set-logic QF_BV|QF_ABV)` query (`check-sat` of `¬goal`).
    pub fn to_smt2_query(&self) -> String {
        let relevant = self.relevant_assumptions();
        let mut bv_vars = BTreeMap::<String, ()>::new();
        let mut mem_vars = BTreeMap::<String, ()>::new();
        for a in &relevant {
            collect_pred_vars_split(a, &mut bv_vars, &mut mem_vars);
        }
        collect_pred_vars_split(&self.goal, &mut bv_vars, &mut mem_vars);

        let logic = if mem_vars.is_empty() {
            "QF_BV"
        } else {
            "QF_ABV"
        };
        let mut s = format!("(set-logic {logic})\n");
        for v in bv_vars.keys() {
            s.push_str(&format!("(declare-const {v} (_ BitVec 64))\n"));
        }
        for m in mem_vars.keys() {
            s.push_str(&format!(
                "(declare-const {m} (Array (_ BitVec 64) (_ BitVec 64)))\n"
            ));
        }
        for a in &relevant {
            s.push_str(&format!("(assert {})\n", a.to_smt2()));
        }
        s.push_str(&format!(
            "(assert (not {}))\n(check-sat)\n",
            self.goal.to_smt2()
        ));
        s
    }
}

fn collect_pred_vars(p: &Pred, out: &mut BTreeMap<String, ()>) {
    let mut mems = BTreeMap::new();
    collect_pred_vars_split(p, out, &mut mems);
    out.extend(mems);
}

fn collect_pred_vars_split(
    p: &Pred,
    bv_out: &mut BTreeMap<String, ()>,
    mem_out: &mut BTreeMap<String, ()>,
) {
    match p {
        Pred::True | Pred::False => {}
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => {
            collect_expr_vars(a, bv_out, mem_out);
            collect_expr_vars(b, bv_out, mem_out);
        }
        Pred::Aligned(e, _) => collect_expr_vars(e, bv_out, mem_out),
        Pred::Not(sub) => collect_pred_vars_split(sub, bv_out, mem_out),
        Pred::And(ps) | Pred::Or(ps) => {
            for sub in ps {
                collect_pred_vars_split(sub, bv_out, mem_out);
            }
        }
        Pred::Implies(a, b) => {
            collect_pred_vars_split(a, bv_out, mem_out);
            collect_pred_vars_split(b, bv_out, mem_out);
        }
    }
}

fn collect_mem_vars(
    m: &SymMem,
    bv_out: &mut BTreeMap<String, ()>,
    mem_out: &mut BTreeMap<String, ()>,
) {
    match m {
        SymMem::Init(s) => {
            mem_out.insert(format!("mem_{}", smt_ident(s)), ());
        }
        SymMem::Store(inner, a, v) => {
            collect_mem_vars(inner, bv_out, mem_out);
            collect_expr_vars(a, bv_out, mem_out);
            collect_expr_vars(v, bv_out, mem_out);
        }
    }
}

fn collect_expr_vars(
    e: &SymExpr,
    bv_out: &mut BTreeMap<String, ()>,
    mem_out: &mut BTreeMap<String, ()>,
) {
    match e {
        SymExpr::Const(_) => {}
        SymExpr::InitReg(r) => {
            bv_out.insert(format!("init_x{r}"), ());
        }
        SymExpr::Param(p) => {
            bv_out.insert(format!("param_{}", smt_ident(p)), ());
        }
        SymExpr::PoolAddr(k) => {
            bv_out.insert(format!("pool_{k}"), ());
        }
        SymExpr::Sym(s) => {
            bv_out.insert(format!("sym_{}", smt_ident(s)), ());
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::And(a, b)
        | SymExpr::Or(a, b)
        | SymExpr::Xor(a, b)
        | SymExpr::Shl(a, b)
        | SymExpr::LShr(a, b)
        | SymExpr::AShr(a, b)
        | SymExpr::Mul(a, b) => {
            collect_expr_vars(a, bv_out, mem_out);
            collect_expr_vars(b, bv_out, mem_out);
        }
        SymExpr::Select(m, a) => {
            collect_mem_vars(m, bv_out, mem_out);
            collect_expr_vars(a, bv_out, mem_out);
        }
    }
}

/// Content-addressed set of verification conditions forming a `JoinSemilattice`
/// so VCs accumulate in parallel across branches alongside code emission.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VCSet {
    vcs: BTreeMap<GoalHash, VerificationCondition>,
}

impl VCSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, vc: VerificationCondition) {
        let gh = vc.goal_hash();
        self.vcs.entry(gh).or_insert(vc);
    }

    pub fn len(&self) -> usize {
        self.vcs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vcs.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&GoalHash, &VerificationCondition)> {
        self.vcs.iter()
    }
}

impl Monoid for VCSet {
    fn empty() -> Self {
        Self::new()
    }

    fn combine(mut self, other: Self) -> Self {
        for (gh, vc) in other.vcs {
            self.vcs.entry(gh).or_insert(vc);
        }
        self
    }
}

impl CommutativeMonoid for VCSet {}
impl JoinSemilattice for VCSet {}

/// Independently checkable sidecar proof certificate (stored in `/proofs/*.cert`,
/// decoupled from binary hashes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofCertificate {
    pub goal_hash: GoalHash,
    pub backend: String,
    pub witness_trace: String,
}

/// Outcome of attempting to discharge a `VerificationCondition`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyOutcome {
    Valid(ProofCertificate),
    Refuted {
        vc_name: String,
        reason: String,
    },
    /// Solver hit a timeout or bit-blast resource limit without proving validity OR a counterexample (`R12-S5-02`).
    Inconclusive {
        vc_name: String,
        reason: String,
        timed_out: bool,
    },
}

/// Detailed failure from verifying a `VCSet`, distinguishing real refutations from inconclusive/timed-out solvers (`R12-S5-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyFailure {
    Refuted {
        vc_name: String,
        reason: String,
    },
    Inconclusive {
        vc_name: String,
        reason: String,
        timed_out: bool,
    },
}

/// Abstract solver/certificate backend boundary (built-in symbolic prover, Z3/cvc5, or LRAT checker).
pub trait SolverBackend {
    fn name(&self) -> &'static str;
    fn solve(&self, vc: &VerificationCondition) -> VerifyOutcome;
}

/// Fast zero-dependency symbolic BV64/alignment/equality solver for compositional Hoare VCs.
///
/// Discharges:
/// - Reflexive & ring-simplified BV64 equalities (`(sp - 16) + 16 == sp`, `a0 + a1 == a1 + a0`)
/// - Assumption-rewritten equalities (e.g., `a0 + a1 == 0 ==> 0 == a0 + a1`)
/// - Modular alignment preservation (`sp % A == 0 ∧ k % A == 0 ==> (sp ± k) % A == 0`)
/// - Conjunction splitting
pub struct BuiltInSymbolicSolver;

impl SolverBackend for BuiltInSymbolicSolver {
    fn name(&self) -> &'static str {
        "glam-sym-bv64-v1"
    }

    fn solve(&self, vc: &VerificationCondition) -> VerifyOutcome {
        let flat_assumps = vc.relevant_assumptions();
        let index = AssumpIndex::build_overlay(None, &flat_assumps);
        let mut trace = Vec::new();
        let mut work_budget: usize = 262_144;
        match discharge_goal_indexed(&index, &vc.goal, &mut trace, true, 0, &mut work_budget) {
            Ok(()) => VerifyOutcome::Valid(ProofCertificate {
                goal_hash: vc.goal_hash(),
                backend: self.name().into(),
                witness_trace: trace.join("; "),
            }),
            Err(reason) => VerifyOutcome::Refuted {
                vc_name: vc.name.clone(),
                reason,
            },
        }
    }
}

fn flatten_and(p: &Pred, out: &mut Vec<Pred>) {
    match p {
        Pred::True => {}
        Pred::And(ps) => {
            for sub in ps {
                flatten_and(sub, out);
            }
        }
        other => out.push(other.clone()),
    }
}

/// Split a simplified `SymExpr` into `(symbolic_part, additive_const)` so `a - b == Const(k)`
/// reduces to `a_sym == b_sym && k == a_const.wrapping_sub(b_const)` in `O(1)` (`R13-S4-02`).
fn split_const_offset(simp: &SymExpr) -> (SymExpr, u64) {
    match simp {
        SymExpr::Const(c) => (SymExpr::Const(0), *c),
        SymExpr::Add(lhs, rhs) => match (&**lhs, &**rhs) {
            (_, SymExpr::Const(c)) => ((**lhs).clone(), *c),
            (SymExpr::Const(c), _) => ((**rhs).clone(), *c),
            _ => (simp.clone(), 0),
        },
        SymExpr::Sub(lhs, rhs) => match &**rhs {
            SymExpr::Const(c) => ((**lhs).clone(), 0u64.wrapping_sub(*c)),
            _ => (simp.clone(), 0),
        },
        _ => (simp.clone(), 0),
    }
}

/// Pre-indexed `O(N)` assumption summary supporting lightweight `O(|lhs|)` parent overlays for
/// `Pred::Implies` and symbol-indexed `sym_subst_map` so irrelevant assumptions are NEVER scanned
/// (`R13-S4-02`, `R14-S4-01`).
struct AssumpIndex<'a> {
    parent: Option<&'a AssumpIndex<'a>>,
    contradiction: Option<String>,
    eq_diffs: HashSet<SymExpr>,
    ne_diffs: HashSet<SymExpr>,
    exact_preds: HashSet<&'a Pred>,
    aligned_by_base: HashMap<SymExpr, Vec<(u64, u64)>>,
    sym_subst_map: HashMap<&'a str, Vec<&'a SymExpr>>,
}

impl<'a> AssumpIndex<'a> {
    fn has_eq_diff(&self, d: &SymExpr) -> bool {
        let mut cur = Some(self);
        while let Some(idx) = cur {
            if idx.eq_diffs.contains(d) {
                return true;
            }
            cur = idx.parent;
        }
        false
    }

    fn has_ne_diff(&self, d: &SymExpr) -> bool {
        let mut cur = Some(self);
        while let Some(idx) = cur {
            if idx.ne_diffs.contains(d) {
                return true;
            }
            cur = idx.parent;
        }
        false
    }

    fn has_exact_pred(&self, p: &Pred) -> bool {
        let mut cur = Some(self);
        while let Some(idx) = cur {
            if idx.exact_preds.contains(p) {
                return true;
            }
            cur = idx.parent;
        }
        false
    }

    fn has_any_substs(&self) -> bool {
        let mut cur = Some(self);
        while let Some(idx) = cur {
            if !idx.sym_subst_map.is_empty() {
                return true;
            }
            cur = idx.parent;
        }
        false
    }

    fn build_overlay(parent: Option<&'a AssumpIndex<'a>>, assumps: &'a [Pred]) -> Self {
        let mut contradiction: Option<String> = parent.and_then(|p| p.contradiction.clone());
        let mut eq_diffs: HashSet<SymExpr> = HashSet::new();
        let mut ne_diffs: HashSet<SymExpr> = HashSet::new();
        let mut exact_preds: HashSet<&'a Pred> = HashSet::with_capacity(assumps.len());
        let mut aligned_by_base: HashMap<SymExpr, Vec<(u64, u64)>> = HashMap::new();
        let mut sym_subst_map: HashMap<&'a str, Vec<&'a SymExpr>> = HashMap::new();

        for a in assumps {
            exact_preds.insert(a);
            match a {
                Pred::False => {
                    if contradiction.is_none() {
                        contradiction = Some("ex_falso(False)".into());
                    }
                }
                Pred::Eq(l, r) => {
                    let d = SymExpr::bv_sub(l.clone(), r.clone()).simplify();
                    if let SymExpr::Const(c) = d
                        && c != 0
                        && contradiction.is_none()
                    {
                        contradiction = Some(format!("ex_falso(eq_diff={c})"));
                    }
                    let neg_d = SymExpr::bv_sub(r.clone(), l.clone()).simplify();
                    if contradiction.is_none()
                        && (ne_diffs.contains(&d)
                            || ne_diffs.contains(&neg_d)
                            || parent.is_some_and(|p| p.has_ne_diff(&d) || p.has_ne_diff(&neg_d)))
                    {
                        contradiction = Some("ex_falso(eq_ne_conflict)".into());
                    }
                    eq_diffs.insert(d);
                    eq_diffs.insert(neg_d);
                    match (l, r) {
                        (SymExpr::Sym(k), rhs) if !mentions_sym(rhs, k) => {
                            sym_subst_map.entry(k.as_str()).or_default().push(rhs);
                        }
                        (lhs, SymExpr::Sym(k)) if !mentions_sym(lhs, k) => {
                            sym_subst_map.entry(k.as_str()).or_default().push(lhs);
                        }
                        _ => {}
                    }
                }
                Pred::Ne(l, r) => {
                    let d = SymExpr::bv_sub(l.clone(), r.clone()).simplify();
                    if d == SymExpr::Const(0) && contradiction.is_none() {
                        contradiction = Some("ex_falso(ne_self)".into());
                    }
                    let neg_d = SymExpr::bv_sub(r.clone(), l.clone()).simplify();
                    if contradiction.is_none()
                        && (eq_diffs.contains(&d)
                            || eq_diffs.contains(&neg_d)
                            || parent.is_some_and(|p| p.has_eq_diff(&d) || p.has_eq_diff(&neg_d)))
                    {
                        contradiction = Some("ex_falso(eq_ne_conflict)".into());
                    }
                    ne_diffs.insert(d);
                    ne_diffs.insert(neg_d);
                }
                Pred::Aligned(base, base_align) if base_align.is_power_of_two() => {
                    let (sym_base, c0) = split_const_offset(&base.simplify());
                    let entry = aligned_by_base.entry(sym_base).or_default();
                    if !entry.contains(&(*base_align, c0)) {
                        entry.push((*base_align, c0));
                    }
                }
                _ => {}
            }
        }

        Self {
            parent,
            contradiction,
            eq_diffs,
            ne_diffs,
            exact_preds,
            aligned_by_base,
            sym_subst_map,
        }
    }
}

fn collect_sym_names_expr(e: &SymExpr, out: &mut HashSet<String>) {
    match e {
        SymExpr::Sym(s) => {
            out.insert(s.clone());
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::And(a, b)
        | SymExpr::Or(a, b)
        | SymExpr::Xor(a, b)
        | SymExpr::Shl(a, b)
        | SymExpr::LShr(a, b)
        | SymExpr::AShr(a, b)
        | SymExpr::Mul(a, b) => {
            collect_sym_names_expr(a, out);
            collect_sym_names_expr(b, out);
        }
        SymExpr::Select(mem, addr) => {
            collect_sym_names_mem(mem, out);
            collect_sym_names_expr(addr, out);
        }
        SymExpr::Const(_) | SymExpr::InitReg(_) | SymExpr::Param(_) | SymExpr::PoolAddr(_) => {}
    }
}

fn collect_sym_names_mem(m: &SymMem, out: &mut HashSet<String>) {
    match m {
        SymMem::Init(_) => {}
        SymMem::Store(mem, addr, val) => {
            collect_sym_names_mem(mem, out);
            collect_sym_names_expr(addr, out);
            collect_sym_names_expr(val, out);
        }
    }
}

fn collect_sym_names_pred(p: &Pred, out: &mut HashSet<String>) {
    match p {
        Pred::True | Pred::False => {}
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => {
            collect_sym_names_expr(a, out);
            collect_sym_names_expr(b, out);
        }
        Pred::Aligned(a, _) => collect_sym_names_expr(a, out),
        Pred::Not(sub) => collect_sym_names_pred(sub, out),
        Pred::And(ps) | Pred::Or(ps) => {
            for sub in ps {
                collect_sym_names_pred(sub, out);
            }
        }
        Pred::Implies(a, b) => {
            collect_sym_names_pred(a, out);
            collect_sym_names_pred(b, out);
        }
    }
}

fn charge_solver_work(budget: &mut usize, cost: usize) -> Result<(), String> {
    let c = cost.max(1);
    if c > *budget {
        return Err("symbolic solver work budget exhausted; escalate to Tier 2".into());
    }
    *budget -= c;
    Ok(())
}

fn discharge_goal_indexed(
    index: &AssumpIndex<'_>,
    goal: &Pred,
    trace: &mut Vec<String>,
    run_subst: bool,
    implies_depth: usize,
    work_budget: &mut usize,
) -> Result<(), String> {
    charge_solver_work(work_budget, 1)?;
    if let Some(reason) = &index.contradiction {
        trace.push(reason.clone());
        return Ok(());
    }

    // Substitute ONLY `Sym(k) == rhs` equalities whose `k` actually appears in `goal` (`O(|goal|)`),
    // enforcing both `MAX_SUBST_NODES` and cumulative `work_budget` (`R2-S4-06`, `R14-S4-01`).
    const MAX_SUBST_NODES: usize = 4096;
    const MAX_IMPLIES_DEPTH: usize = 64;
    let rewritten_owned: Option<Pred> = if run_subst && index.has_any_substs() {
        let mut cur_nodes = pred_node_count_capped(goal, MAX_SUBST_NODES + 1);
        if cur_nodes <= MAX_SUBST_NODES {
            charge_solver_work(work_budget, cur_nodes)?;
            let mut present: HashSet<String> = HashSet::new();
            collect_sym_names_pred(goal, &mut present);
            let mut queue: Vec<String> = present.iter().cloned().collect();
            let mut processed: HashSet<String> = HashSet::new();
            let mut rewritten: Option<Pred> = None;
            while let Some(sym) = queue.pop() {
                if !processed.insert(sym.clone()) {
                    continue;
                }
                // Gather substitutions for `sym` from outermost to innermost scope (deterministic order).
                let mut scopes: Vec<&AssumpIndex<'_>> = Vec::new();
                let mut cur_sc = Some(index);
                while let Some(sc) = cur_sc {
                    scopes.push(sc);
                    cur_sc = sc.parent;
                }
                for sc in scopes.into_iter().rev() {
                    let Some(rhss) = sc.sym_subst_map.get(sym.as_str()) else {
                        continue;
                    };
                    for &rhs in rhss {
                        let target = rewritten.as_ref().unwrap_or(goal);
                        let occ = count_sym_pred(target, &sym);
                        if occ == 0 {
                            continue;
                        }
                        let rhs_nodes = expr_node_count_capped(rhs, MAX_SUBST_NODES + 1);
                        let projected = cur_nodes.saturating_add(occ.saturating_mul(rhs_nodes));
                        if projected > MAX_SUBST_NODES {
                            return Err(format!(
                                "symbolic substitution exceeded AST node budget ({projected} > {MAX_SUBST_NODES}); escalate to Tier 2"
                            ));
                        }
                        charge_solver_work(work_budget, projected)?;
                        let next = target.subst_sym(&sym, rhs);
                        cur_nodes = pred_node_count(&next);
                        let mut new_syms = HashSet::new();
                        collect_sym_names_expr(rhs, &mut new_syms);
                        for ns in new_syms {
                            if !processed.contains(&ns) {
                                queue.push(ns);
                            }
                        }
                        rewritten = Some(next);
                    }
                }
            }
            rewritten
        } else {
            None
        }
    } else {
        None
    };
    let rewritten_goal = rewritten_owned.as_ref().unwrap_or(goal);

    match rewritten_goal {
        Pred::True => {
            trace.push("trivial(True)".into());
            Ok(())
        }
        Pred::False => Err("goal is False with consistent assumptions".into()),
        Pred::And(ps) => {
            for p in ps {
                discharge_goal_indexed(index, p, trace, false, implies_depth, work_budget)?;
            }
            Ok(())
        }
        Pred::Or(ps) => {
            for p in ps {
                let mut sub_trace = Vec::new();
                if discharge_goal_indexed(
                    index,
                    p,
                    &mut sub_trace,
                    false,
                    implies_depth,
                    work_budget,
                )
                .is_ok()
                {
                    trace.extend(sub_trace);
                    return Ok(());
                }
            }
            Err(format!(
                "no disjunct of {} could be proved",
                rewritten_goal.to_smt2()
            ))
        }
        Pred::Implies(lhs, rhs) => {
            if implies_depth >= MAX_IMPLIES_DEPTH {
                return Err(format!(
                    "implication nesting exceeded limit ({MAX_IMPLIES_DEPTH}); escalate to Tier 2"
                ));
            }
            let mut delta = Vec::new();
            flatten_and(lhs, &mut delta);
            charge_solver_work(work_budget, delta.len().max(1))?;
            if delta.is_empty() {
                discharge_goal_indexed(index, rhs, trace, false, implies_depth + 1, work_budget)
            } else {
                let ext_index = AssumpIndex::build_overlay(Some(index), &delta);
                let has_new_substs = !ext_index.sym_subst_map.is_empty();
                discharge_goal_indexed(
                    &ext_index,
                    rhs,
                    trace,
                    has_new_substs,
                    implies_depth + 1,
                    work_budget,
                )
            }
        }
        Pred::Not(inner) => match &**inner {
            Pred::True => Err("cannot prove (not true)".into()),
            Pred::False => {
                trace.push("not_false".into());
                Ok(())
            }
            Pred::Not(sub) => {
                discharge_goal_indexed(index, sub, trace, false, implies_depth, work_budget)
            }
            Pred::Eq(a, b) => discharge_goal_indexed(
                index,
                &Pred::ne(a.clone(), b.clone()),
                trace,
                false,
                implies_depth,
                work_budget,
            ),
            Pred::Ne(a, b) => discharge_goal_indexed(
                index,
                &Pred::eq(a.clone(), b.clone()),
                trace,
                false,
                implies_depth,
                work_budget,
            ),
            other => {
                if index.has_exact_pred(rewritten_goal) {
                    trace.push("assumption_not".into());
                    Ok(())
                } else {
                    Err(format!("cannot prove (not {})", other.to_smt2()))
                }
            }
        },
        Pred::ULt(a, b) => {
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (a.simplify(), b.simplify()) {
                return if x < y {
                    trace.push("const_ult".into());
                    Ok(())
                } else {
                    Err(format!("const {x} < {y} is false"))
                };
            }
            if index.has_exact_pred(rewritten_goal) {
                trace.push("assumption_ult".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove (bvult {} {})",
                a.to_smt2(),
                b.to_smt2()
            ))
        }
        Pred::ULe(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if sa == sb {
                trace.push("ule_refl".into());
                return Ok(());
            }
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (sa, sb) {
                return if x <= y {
                    trace.push("const_ule".into());
                    Ok(())
                } else {
                    Err(format!("const {x} <= {y} is false"))
                };
            }
            if index.has_exact_pred(rewritten_goal) {
                trace.push("assumption_ule".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove (bvule {} {})",
                a.to_smt2(),
                b.to_smt2()
            ))
        }
        Pred::SLt(a, b) => {
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (a.simplify(), b.simplify()) {
                return if (x as i64) < (y as i64) {
                    trace.push("const_slt".into());
                    Ok(())
                } else {
                    Err(format!(
                        "const {} < {} (signed) is false",
                        x as i64, y as i64
                    ))
                };
            }
            if index.has_exact_pred(rewritten_goal) {
                trace.push("assumption_slt".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove (bvslt {} {})",
                a.to_smt2(),
                b.to_smt2()
            ))
        }
        Pred::SLe(a, b) => {
            let (sa, sb) = (a.simplify(), b.simplify());
            if sa == sb {
                trace.push("sle_refl".into());
                return Ok(());
            }
            if let (SymExpr::Const(x), SymExpr::Const(y)) = (sa, sb) {
                return if (x as i64) <= (y as i64) {
                    trace.push("const_sle".into());
                    Ok(())
                } else {
                    Err(format!(
                        "const {} <= {} (signed) is false",
                        x as i64, y as i64
                    ))
                };
            }
            if index.has_exact_pred(rewritten_goal) {
                trace.push("assumption_sle".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove (bvsle {} {})",
                a.to_smt2(),
                b.to_smt2()
            ))
        }
        Pred::Eq(lhs, rhs) => {
            let diff = SymExpr::bv_sub(lhs.clone(), rhs.clone()).simplify();
            if diff == SymExpr::Const(0) {
                trace.push("bv64_ring_refl".into());
                return Ok(());
            }
            if index.has_eq_diff(&diff) {
                trace.push("assumption_eq".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove {} == {} (residual diff: {:?})",
                lhs.to_smt2(),
                rhs.to_smt2(),
                diff
            ))
        }
        Pred::Ne(lhs, rhs) => {
            let diff = SymExpr::bv_sub(lhs.clone(), rhs.clone()).simplify();
            if let SymExpr::Const(c) = diff
                && c != 0
            {
                trace.push("const_ne".into());
                return Ok(());
            }
            if index.has_ne_diff(&diff) {
                trace.push("assumption_ne".into());
                return Ok(());
            }
            Err(format!(
                "cannot prove {} != {}",
                lhs.to_smt2(),
                rhs.to_smt2()
            ))
        }
        Pred::Aligned(expr, align) => {
            if *align == 0 {
                return Err("alignment 0 is unsatisfiable".into());
            }
            if *align == 1 {
                trace.push("align_1".into());
                return Ok(());
            }
            let simp = expr.simplify();
            if let SymExpr::Const(c) = simp {
                if c % align == 0 {
                    trace.push(format!("const_align({c}%{align}==0)"));
                    return Ok(());
                }
                return Err(format!("constant {c} is not aligned to {align}"));
            }
            if !align.is_power_of_two() {
                return Err(format!("non-power-of-two alignment {align}"));
            }
            let (simp_sym, c1) = split_const_offset(&simp);
            let mut cur_sc = Some(index);
            while let Some(sc) = cur_sc {
                if let Some(entries) = sc.aligned_by_base.get(&simp_sym) {
                    for &(base_align, c0) in entries {
                        if base_align >= *align {
                            let k = c1.wrapping_sub(c0);
                            if k % align == 0 {
                                trace.push(format!(
                                    "align_preserve(base%{base_align}==0, delta%{align}==0)"
                                ));
                                return Ok(());
                            }
                            return Err(format!(
                                "misaligned offset delta={k} (as i64: {}) for alignment {align}",
                                k as i64
                            ));
                        }
                    }
                }
                cur_sc = sc.parent;
            }
            Err(format!(
                "cannot prove {} aligned to {align}",
                simp.to_smt2()
            ))
        }
    }
}

fn expr_node_count(e: &SymExpr) -> usize {
    let mut total = 1usize;
    let _ = e.try_visit_children(&mut |child| {
        total = total.saturating_add(match child {
            SymChild::Expr(sub) => expr_node_count(sub),
            SymChild::Mem(mem) => mem_node_count(mem),
        });
        Ok::<(), ()>(())
    });
    total
}

fn mem_node_count(m: &SymMem) -> usize {
    match m {
        SymMem::Init(_) => 1,
        SymMem::Store(inner, a, v) => 1usize
            .saturating_add(mem_node_count(inner))
            .saturating_add(expr_node_count(a))
            .saturating_add(expr_node_count(v)),
    }
}

fn pred_node_count(p: &Pred) -> usize {
    match p {
        Pred::True | Pred::False => 1,
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => 1usize
            .saturating_add(expr_node_count(a))
            .saturating_add(expr_node_count(b)),
        Pred::Aligned(a, _) => 1usize.saturating_add(expr_node_count(a)),
        Pred::Not(sub) => 1usize.saturating_add(pred_node_count(sub)),
        Pred::Implies(a, b) => 1usize
            .saturating_add(pred_node_count(a))
            .saturating_add(pred_node_count(b)),
        Pred::And(ps) | Pred::Or(ps) => ps
            .iter()
            .fold(1usize, |acc, sub| acc.saturating_add(pred_node_count(sub))),
    }
}

fn count_sym_expr(e: &SymExpr, target: &str) -> usize {
    let mut total = usize::from(matches!(e, SymExpr::Sym(s) if s == target));
    let _ = e.try_visit_children(&mut |child| {
        total = total.saturating_add(match child {
            SymChild::Expr(sub) => count_sym_expr(sub, target),
            SymChild::Mem(mem) => count_sym_mem(mem, target),
        });
        Ok::<(), ()>(())
    });
    total
}

fn count_sym_mem(m: &SymMem, target: &str) -> usize {
    match m {
        SymMem::Init(_) => 0,
        SymMem::Store(inner, a, v) => count_sym_mem(inner, target)
            .saturating_add(count_sym_expr(a, target))
            .saturating_add(count_sym_expr(v, target)),
    }
}

fn count_sym_pred(p: &Pred, target: &str) -> usize {
    match p {
        Pred::True | Pred::False => 0,
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => count_sym_expr(a, target).saturating_add(count_sym_expr(b, target)),
        Pred::Aligned(a, _) => count_sym_expr(a, target),
        Pred::Not(sub) => count_sym_pred(sub, target),
        Pred::Implies(a, b) => count_sym_pred(a, target).saturating_add(count_sym_pred(b, target)),
        Pred::And(ps) | Pred::Or(ps) => ps.iter().fold(0usize, |acc, sub| {
            acc.saturating_add(count_sym_pred(sub, target))
        }),
    }
}

fn mentions_sym(e: &SymExpr, target: &str) -> bool {
    if matches!(e, SymExpr::Sym(s) if s == target) {
        return true;
    }
    e.try_visit_children(&mut |child| {
        let hit = match child {
            SymChild::Expr(sub) => mentions_sym(sub, target),
            SymChild::Mem(mem) => mentions_sym_mem(mem, target),
        };
        if hit { Err(()) } else { Ok(()) }
    })
    .is_err()
}

fn mentions_sym_mem(m: &SymMem, target: &str) -> bool {
    match m {
        SymMem::Init(_) => false,
        SymMem::Store(inner, a, v) => {
            mentions_sym_mem(inner, target) || mentions_sym(a, target) || mentions_sym(v, target)
        }
    }
}

/// Content-addressed verification cache keyed by `GoalHash`.
#[derive(Clone, Debug, Default)]
pub struct VerifyCache {
    certs: HashMap<GoalHash, ProofCertificate>,
}

impl VerifyCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.certs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.certs.is_empty()
    }

    pub fn insert_cert(&mut self, cert: ProofCertificate) {
        self.certs.insert(cert.goal_hash, cert);
    }

    pub fn get_cert(&self, goal: &GoalHash) -> Option<&ProofCertificate> {
        self.certs.get(goal)
    }

    pub fn iter_certs(&self) -> impl Iterator<Item = (&GoalHash, &ProofCertificate)> {
        self.certs.iter()
    }
}

/// Summary of verifying a `VCSet` with caching.
#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub certificates: Vec<ProofCertificate>,
    pub solved_count: usize,
    pub cached_count: usize,
}

/// Verify all VCs in `vc_set`, reusing cached certificates by semantic `GoalHash` and
/// distinguishing real refutations from inconclusive/timed-out solver exits (`R12-S5-02`).
pub fn verify_vc_set_detailed<S: SolverBackend>(
    solver: &S,
    cache: &mut VerifyCache,
    vc_set: &VCSet,
) -> Result<VerifyReport, VerifyFailure> {
    let mut certificates = Vec::with_capacity(vc_set.len());
    let mut solved_count = 0;
    let mut cached_count = 0;

    for (gh, vc) in vc_set.iter() {
        if let Some(cert) = cache.certs.get(gh) {
            certificates.push(cert.clone());
            cached_count += 1;
            continue;
        }
        match solver.solve(vc) {
            VerifyOutcome::Valid(cert) => {
                cache.certs.insert(*gh, cert.clone());
                certificates.push(cert);
                solved_count += 1;
            }
            VerifyOutcome::Refuted { vc_name, reason } => {
                return Err(VerifyFailure::Refuted { vc_name, reason });
            }
            VerifyOutcome::Inconclusive {
                vc_name,
                reason,
                timed_out,
            } => {
                return Err(VerifyFailure::Inconclusive {
                    vc_name,
                    reason,
                    timed_out,
                });
            }
        }
    }

    Ok(VerifyReport {
        certificates,
        solved_count,
        cached_count,
    })
}

/// Verify all VCs in `vc_set`, reusing cached certificates by semantic `GoalHash`.
pub fn verify_vc_set<S: SolverBackend>(
    solver: &S,
    cache: &mut VerifyCache,
    vc_set: &VCSet,
) -> Result<VerifyReport, (String, String)> {
    verify_vc_set_detailed(solver, cache, vc_set).map_err(|f| match f {
        VerifyFailure::Refuted { vc_name, reason }
        | VerifyFailure::Inconclusive {
            vc_name, reason, ..
        } => (vc_name, reason),
    })
}
