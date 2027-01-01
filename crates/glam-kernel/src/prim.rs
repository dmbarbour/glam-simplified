//! Fixed-width integer kinds (`U8`..`U64`, `I8`..`I64`) and total primitive
//! operations (`PrimOp`) with explicit overflow disciplines (`wrap`, `exact`,
//! `ok`, `opt`, `carry`, `borrow`, `wide`) that fold in `O(1)` inside `whnf`.

use core::fmt;

use crate::term::Term;
use crate::usage::Usage;

macro_rules! define_int_kinds {
    ($(($v:ident = $tag:literal, $name:literal, $lower:literal, $bits:literal, $signed:literal, $u:ident)),+ $(,)?) => {
        /// Fixed-width unboxed machine integer types (GPU & JIT native).
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum IntKind { $($v = $tag),+ }
        impl IntKind {
            pub const ALL: [Self; 8] = [$(Self::$v),+];
            pub const fn tag(self) -> u8 { self as u8 }
            pub const fn from_tag(tag: u8) -> Option<Self> {
                match tag { $($tag => Some(Self::$v),)+ _ => None }
            }
            pub const fn name(self) -> &'static str { match self { $(Self::$v => $name),+ } }
            pub const fn lower_name(self) -> &'static str { match self { $(Self::$v => $lower),+ } }
            pub fn from_name(s: &str) -> Option<Self> { match s { $($name => Some(Self::$v),)+ _ => None } }
            pub fn from_lower_name(s: &str) -> Option<Self> { match s { $($lower => Some(Self::$v),)+ _ => None } }
            pub const fn bits(self) -> u32 { match self { $(Self::$v => $bits),+ } }
            pub const fn byte_len(self) -> usize { (self.bits() / 8) as usize }
            pub const fn is_signed(self) -> bool { match self { $(Self::$v => $signed),+ } }
            pub const fn unsigned_kind(self) -> Self { match self { $(Self::$v => Self::$u),+ } }
            pub const fn mask(self) -> u64 { u64::MAX >> (64 - self.bits()) }
            pub const fn min_i128(self) -> i128 { if self.is_signed() { -(1i128 << (self.bits() - 1)) } else { 0 } }
            pub const fn max_i128(self) -> i128 { if self.is_signed() { (1i128 << (self.bits() - 1)) - 1 } else { self.mask() as i128 } }
            pub const fn normalize(self, raw: u64) -> u64 { raw & self.mask() }
            pub const fn as_i64(self, raw: u64) -> i64 { let sh = 64 - self.bits(); ((self.normalize(raw) << sh) as i64) >> sh }
        }
    };
}

define_int_kinds! {
    (U8 = 0, "U8", "u8", 8, false, U8),
    (U16 = 1, "U16", "u16", 16, false, U16),
    (U32 = 2, "U32", "u32", 32, false, U32),
    (U64 = 3, "U64", "u64", 64, false, U64),
    (I8 = 4, "I8", "i8", 8, true, U8),
    (I16 = 5, "I16", "i16", 16, true, U16),
    (I32 = 6, "I32", "i32", 32, true, U32),
    (I64 = 7, "I64", "i64", 64, true, U64),
}

impl fmt::Display for IntKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

macro_rules! define_arith_enum {
    ($(#[$m:meta])* pub enum $name:ident ($n:literal) { $($v:ident = $t:literal => $s:literal),+ $(,)? }) => {
        $(#[$m])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name { $($v = $t),+ }
        impl $name {
            pub const ALL: [Self; $n] = [$(Self::$v),+];
            pub const fn tag(self) -> u8 { self as u8 }
            pub const fn from_tag(tag: u8) -> Option<Self> { match tag { $($t => Some(Self::$v),)+ _ => None } }
            pub const fn name(self) -> &'static str { match self { $(Self::$v => $s),+ } }
            pub fn from_name(s: &str) -> Option<Self> { match s { $($s => Some(Self::$v),)+ _ => None } }
        }
    };
}

define_arith_enum! {
    /// Potentially overflowing or partial integer arithmetic operator.
    pub enum ArithOp(5) { Add = 0 => "add", Sub = 1 => "sub", Mul = 2 => "mul", Div = 3 => "div", Rem = 4 => "rem" }
}
define_arith_enum! {
    /// Subset of `ArithOp` that also has a total modular-wrapping counterpart (`Add`/`Sub`/`Mul`).
    pub enum WrapArithOp(3) { Add = 0 => "add", Sub = 1 => "sub", Mul = 2 => "mul" }
}
impl WrapArithOp {
    pub const fn as_arith_op(self) -> ArithOp {
        match self {
            Self::Add => ArithOp::Add,
            Self::Sub => ArithOp::Sub,
            Self::Mul => ArithOp::Mul,
        }
    }
    pub const fn from_arith_op(op: ArithOp) -> Option<Self> {
        match op {
            ArithOp::Add => Some(Self::Add),
            ArithOp::Sub => Some(Self::Sub),
            ArithOp::Mul => Some(Self::Mul),
            ArithOp::Div | ArithOp::Rem => None,
        }
    }
}

/// Exact 128-bit checked arithmetic for all 8 fixed-width `IntKind`s.
/// Returns `None` on overflow, underflow, division/remainder by zero, or signed `MIN / -1` / `MIN % -1`.
pub fn eval_arith_checked(k: IntKind, op: ArithOp, a: u64, b: u64) -> Option<u64> {
    let (na, nb) = (k.normalize(a), k.normalize(b));
    if k.is_signed() {
        let (sa, sb) = (k.as_i64(na) as i128, k.as_i64(nb) as i128);
        let res = match op {
            ArithOp::Add => sa + sb,
            ArithOp::Sub => sa - sb,
            ArithOp::Mul => sa * sb,
            ArithOp::Div | ArithOp::Rem => {
                if sb == 0 || (sa == k.min_i128() && sb == -1) {
                    return None;
                }
                if op == ArithOp::Div { sa / sb } else { sa % sb }
            }
        };
        (res >= k.min_i128() && res <= k.max_i128()).then(|| k.normalize(res as i64 as u64))
    } else {
        let (ua, ub) = (na as u128, nb as u128);
        let res = match op {
            ArithOp::Add => ua + ub,
            ArithOp::Sub => ua.checked_sub(ub)?,
            ArithOp::Mul => ua * ub,
            ArithOp::Div => ua.checked_div(ub)?,
            ArithOp::Rem => ua.checked_rem(ub)?,
        };
        (res <= k.mask() as u128).then_some(res as u64)
    }
}

/// Wrapping addition with explicit carry/overflow flag: `(overflow, wrapped_sum)`.
pub fn eval_add_carry(k: IntKind, a: u64, b: u64) -> (bool, u64) {
    let (na, nb) = (k.normalize(a), k.normalize(b));
    (
        eval_arith_checked(k, ArithOp::Add, na, nb).is_none(),
        k.normalize(na.wrapping_add(nb)),
    )
}

/// Wrapping subtraction with explicit borrow/overflow flag: `(borrow_or_overflow, wrapped_diff)`.
pub fn eval_sub_borrow(k: IntKind, a: u64, b: u64) -> (bool, u64) {
    let (na, nb) = (k.normalize(a), k.normalize(b));
    (
        eval_arith_checked(k, ArithOp::Sub, na, nb).is_none(),
        k.normalize(na.wrapping_sub(nb)),
    )
}

/// Full double-width multiply `(hi, lo)` where exact value = `hi * 2^w + lo` (`hi : k`, `lo : unsigned(k)`).
pub fn eval_mul_wide(k: IntKind, a: u64, b: u64) -> (u64, u64) {
    let ((na, nb), uk) = ((k.normalize(a), k.normalize(b)), k.unsigned_kind());
    if k.is_signed() {
        let p = (k.as_i64(na) as i128) * (k.as_i64(nb) as i128);
        (
            k.normalize((p >> k.bits()) as i64 as u64),
            uk.normalize(p as u64),
        )
    } else {
        let p = (na as u128) * (nb as u128);
        (k.normalize((p >> k.bits()) as u64), uk.normalize(p as u64))
    }
}

fn pair_bool_int(k: IntKind, (flag, val): (bool, u64)) -> Term {
    Term::pair(
        Usage::Many,
        Term::BoolVal(flag),
        Term::IntVal(k, val),
        Term::sigma(Usage::Many, Term::BoolTy, Term::IntTy(k)),
    )
}

/// Pure, total, deterministic primitive scalar/string/bytes operators (`O(1)` folding in `whnf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrimOp {
    IntAddWrap(IntKind),
    IntSubWrap(IntKind),
    IntMulWrap(IntKind),
    IntArithOk(IntKind, ArithOp),
    IntExact(IntKind, ArithOp),
    IntOpt(IntKind, ArithOp),
    IntAddCarry(IntKind),
    IntSubBorrow(IntKind),
    IntMulWide(IntKind),
    IntAnd(IntKind),
    IntOr(IntKind),
    IntXor(IntKind),
    IntShl(IntKind),
    IntShr(IntKind),
    IntEq(IntKind),
    IntNe(IntKind),
    IntLt(IntKind),
    IntLe(IntKind),
    IntCast { from: IntKind, to: IntKind },
    BoolNot,
    BoolAnd,
    BoolOr,
    StrConcat,
    StrFromU64,
    BytesLen,
    BytesConcat,
    BytesPushLe(IntKind),
    BytesSlice,
    BytesGet,
    BytesEq,
}

macro_rules! define_prim_tags {
    (
        fixed { $($fv:ident $(($($fp:tt)*))? $({$($fs:tt)*})? = $fid:literal),+ $(,)? }
        var_bytes { $($vv:ident $(($($vp:tt)*))? $({$($vs:tt)*})? = $vid:literal),+ $(,)? }
    ) => {
        /// Single-source wire & hash tag enum for `PrimOp`.
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum PrimOpTag { $($fv = $fid,)+ $($vv = $vid),+ }
        impl PrimOpTag {
            pub const ALL: &'static [Self] = &[$(Self::$fv,)+ $(Self::$vv),+];
            pub const fn from_u8(b: u8) -> Option<Self> {
                match b { $($fid => Some(Self::$fv),)+ $($vid => Some(Self::$vv),)+ _ => None }
            }
        }
        impl PrimOp {
            pub const fn tag(self) -> PrimOpTag {
                match self {
                    $(Self::$fv $(($($fp)*))? $({$($fs)*})? => PrimOpTag::$fv,)+
                    $(Self::$vv $(($($vp)*))? $({$($vs)*})? => PrimOpTag::$vv,)+
                }
            }
            /// `true` iff constant folding cannot allocate or scan variable-length buffers.
            pub const fn is_fixed_work(self) -> bool {
                match self {
                    $(Self::$fv $(($($fp)*))? $({$($fs)*})? => true,)+
                    $(Self::$vv $(($($vp)*))? $({$($vs)*})? => false,)+
                }
            }
        }
    };
}

define_prim_tags! {
    fixed {
        IntAddWrap(_) = 0, IntSubWrap(_) = 1, IntMulWrap(_) = 2, IntArithOk(_, _) = 3,
        IntExact(_, _) = 4, IntAnd(_) = 5, IntOr(_) = 6, IntXor(_) = 7, IntShl(_) = 8,
        IntShr(_) = 9, IntEq(_) = 10, IntNe(_) = 11, IntLt(_) = 12, IntLe(_) = 13,
        IntCast { .. } = 14, BoolNot = 15, BoolAnd = 16, BoolOr = 17,
        StrFromU64 = 19, BytesLen = 20, IntOpt(_, _) = 23, IntAddCarry(_) = 24,
        IntSubBorrow(_) = 25, IntMulWide(_) = 26, BytesGet = 28,
    }
    var_bytes {
        StrConcat = 18, BytesConcat = 21, BytesPushLe(_) = 22, BytesSlice = 27, BytesEq = 29,
    }
}

impl PrimOp {
    pub fn signature(self) -> (Vec<Term>, Term) {
        use Term::{BoolTy, BytesTy, IntTy, StrTy};
        match self {
            Self::IntAddWrap(k)
            | Self::IntSubWrap(k)
            | Self::IntMulWrap(k)
            | Self::IntAnd(k)
            | Self::IntOr(k)
            | Self::IntXor(k)
            | Self::IntShl(k)
            | Self::IntShr(k) => (vec![IntTy(k), IntTy(k)], IntTy(k)),
            Self::IntExact(k, _) => (vec![IntTy(k), IntTy(k), Term::prop()], IntTy(k)),
            Self::IntArithOk(k, _)
            | Self::IntEq(k)
            | Self::IntNe(k)
            | Self::IntLt(k)
            | Self::IntLe(k) => (vec![IntTy(k), IntTy(k)], BoolTy),
            Self::IntOpt(k, _) | Self::IntAddCarry(k) | Self::IntSubBorrow(k) => (
                vec![IntTy(k), IntTy(k)],
                Term::sigma(Usage::Many, BoolTy, IntTy(k)),
            ),
            Self::IntMulWide(k) => (
                vec![IntTy(k), IntTy(k)],
                Term::sigma(Usage::Many, IntTy(k), IntTy(k.unsigned_kind())),
            ),
            Self::IntCast { from, to } => (vec![IntTy(from)], IntTy(to)),
            Self::BoolNot => (vec![BoolTy], BoolTy),
            Self::BoolAnd | Self::BoolOr => (vec![BoolTy, BoolTy], BoolTy),
            Self::StrConcat => (vec![StrTy, StrTy], StrTy),
            Self::StrFromU64 => (vec![IntTy(IntKind::U64)], StrTy),
            Self::BytesLen => (vec![BytesTy], IntTy(IntKind::U64)),
            Self::BytesConcat => (vec![BytesTy, BytesTy], BytesTy),
            Self::BytesPushLe(k) => (vec![BytesTy, IntTy(k)], BytesTy),
            Self::BytesSlice => (
                vec![BytesTy, IntTy(IntKind::U64), IntTy(IntKind::U64)],
                BytesTy,
            ),
            Self::BytesGet => (
                vec![BytesTy, IntTy(IntKind::U64)],
                Term::sigma(Usage::Many, BoolTy, IntTy(IntKind::U8)),
            ),
            Self::BytesEq => (vec![BytesTy, BytesTy], BoolTy),
        }
    }

    pub fn eval_const(self, args: &[Term]) -> Option<Term> {
        let bin = |k: IntKind| -> Option<(u64, u64, u32)> {
            let [Term::IntVal(k1, a), Term::IntVal(k2, b)] = args else {
                return None;
            };
            (*k1 == k && *k2 == k).then(|| {
                (
                    k.normalize(*a),
                    k.normalize(*b),
                    (*b as u32) & (k.bits() - 1),
                )
            })
        };
        let cmp = |k: IntKind, na: u64, nb: u64| {
            if k.is_signed() {
                k.as_i64(na).cmp(&k.as_i64(nb))
            } else {
                na.cmp(&nb)
            }
        };
        match self {
            Self::IntExact(k, op) => match args {
                [Term::IntVal(k1, a), Term::IntVal(k2, b), _] if *k1 == k && *k2 == k => {
                    eval_arith_checked(k, op, *a, *b).map(|r| Term::IntVal(k, r))
                }
                _ => None,
            },
            Self::IntAddWrap(k) => {
                bin(k).map(|(a, b, _)| Term::IntVal(k, k.normalize(a.wrapping_add(b))))
            }
            Self::IntSubWrap(k) => {
                bin(k).map(|(a, b, _)| Term::IntVal(k, k.normalize(a.wrapping_sub(b))))
            }
            Self::IntMulWrap(k) => {
                bin(k).map(|(a, b, _)| Term::IntVal(k, k.normalize(a.wrapping_mul(b))))
            }
            Self::IntAnd(k) => bin(k).map(|(a, b, _)| Term::IntVal(k, a & b)),
            Self::IntOr(k) => bin(k).map(|(a, b, _)| Term::IntVal(k, a | b)),
            Self::IntXor(k) => bin(k).map(|(a, b, _)| Term::IntVal(k, a ^ b)),
            Self::IntShl(k) => {
                bin(k).map(|(a, _, sh)| Term::IntVal(k, k.normalize(a.wrapping_shl(sh))))
            }
            Self::IntShr(k) => bin(k).map(|(a, _, sh)| {
                let r = if k.is_signed() {
                    (k.as_i64(a) >> sh) as u64
                } else {
                    a >> sh
                };
                Term::IntVal(k, k.normalize(r))
            }),
            Self::IntArithOk(k, op) => {
                bin(k).map(|(a, b, _)| Term::BoolVal(eval_arith_checked(k, op, a, b).is_some()))
            }
            Self::IntAddCarry(k) => {
                bin(k).map(|(a, b, _)| pair_bool_int(k, eval_add_carry(k, a, b)))
            }
            Self::IntSubBorrow(k) => {
                bin(k).map(|(a, b, _)| pair_bool_int(k, eval_sub_borrow(k, a, b)))
            }
            Self::IntOpt(k, op) => bin(k).map(|(a, b, _)| {
                pair_bool_int(
                    k,
                    eval_arith_checked(k, op, a, b).map_or((false, 0), |r| (true, r)),
                )
            }),
            Self::IntMulWide(k) => bin(k).map(|(a, b, _)| {
                let ((hi, lo), uk) = (eval_mul_wide(k, a, b), k.unsigned_kind());
                Term::pair(
                    Usage::Many,
                    Term::IntVal(k, hi),
                    Term::IntVal(uk, lo),
                    Term::sigma(Usage::Many, Term::IntTy(k), Term::IntTy(uk)),
                )
            }),
            Self::IntEq(k) => bin(k).map(|(a, b, _)| Term::BoolVal(a == b)),
            Self::IntNe(k) => bin(k).map(|(a, b, _)| Term::BoolVal(a != b)),
            Self::IntLt(k) => bin(k).map(|(a, b, _)| Term::BoolVal(cmp(k, a, b).is_lt())),
            Self::IntLe(k) => bin(k).map(|(a, b, _)| Term::BoolVal(cmp(k, a, b).is_le())),
            Self::IntCast { from, to } => match args {
                [Term::IntVal(k1, a)] if *k1 == from => {
                    let v = if from.is_signed() {
                        from.as_i64(*a) as u64
                    } else {
                        from.normalize(*a)
                    };
                    Some(Term::IntVal(to, to.normalize(v)))
                }
                _ => None,
            },
            Self::BoolNot => match args {
                [Term::BoolVal(b)] => Some(Term::BoolVal(!b)),
                _ => None,
            },
            Self::BoolAnd => match args {
                [Term::BoolVal(a), Term::BoolVal(b)] => Some(Term::BoolVal(*a && *b)),
                _ => None,
            },
            Self::BoolOr => match args {
                [Term::BoolVal(a), Term::BoolVal(b)] => Some(Term::BoolVal(*a || *b)),
                _ => None,
            },
            Self::StrConcat => match args {
                [Term::StrVal(a), Term::StrVal(b)] => Some(Term::StrVal(format!("{a}{b}"))),
                _ => None,
            },
            Self::StrFromU64 => match args {
                [Term::IntVal(IntKind::U64, n)] => Some(Term::StrVal(n.to_string())),
                _ => None,
            },
            Self::BytesLen => match args {
                [Term::BytesVal(b)] => Some(Term::IntVal(IntKind::U64, b.len() as u64)),
                _ => None,
            },
            Self::BytesConcat => match args {
                [Term::BytesVal(a), Term::BytesVal(b)] => {
                    Some(Term::BytesVal([a.as_slice(), b.as_slice()].concat()))
                }
                _ => None,
            },
            Self::BytesPushLe(k) => match args {
                [Term::BytesVal(b), Term::IntVal(k1, v)] if *k1 == k => {
                    let le = k.normalize(*v).to_le_bytes();
                    Some(Term::BytesVal([b.as_slice(), &le[..k.byte_len()]].concat()))
                }
                _ => None,
            },
            Self::BytesSlice => match args {
                [
                    Term::BytesVal(b),
                    Term::IntVal(IntKind::U64, off),
                    Term::IntVal(IntKind::U64, len),
                ] => {
                    let s = usize::try_from(*off).unwrap_or(usize::MAX).min(b.len());
                    let e = s
                        .saturating_add(usize::try_from(*len).unwrap_or(usize::MAX))
                        .min(b.len());
                    Some(Term::BytesVal(b[s..e].to_vec()))
                }
                _ => None,
            },
            Self::BytesGet => match args {
                [Term::BytesVal(b), Term::IntVal(IntKind::U64, i)] => Some(pair_bool_int(
                    IntKind::U8,
                    usize::try_from(*i)
                        .ok()
                        .and_then(|idx| b.get(idx))
                        .map_or((false, 0), |&v| (true, v as u64)),
                )),
                _ => None,
            },
            Self::BytesEq => match args {
                [Term::BytesVal(a), Term::BytesVal(b)] => Some(Term::BoolVal(a == b)),
                _ => None,
            },
        }
    }

    pub fn encode(self, h: &mut glam_hash::CanonicalHasher) {
        h.write_u8(self.tag() as u8);
        match self {
            Self::IntAddWrap(k)
            | Self::IntSubWrap(k)
            | Self::IntMulWrap(k)
            | Self::IntAnd(k)
            | Self::IntOr(k)
            | Self::IntXor(k)
            | Self::IntShl(k)
            | Self::IntShr(k)
            | Self::IntEq(k)
            | Self::IntNe(k)
            | Self::IntLt(k)
            | Self::IntLe(k)
            | Self::BytesPushLe(k)
            | Self::IntAddCarry(k)
            | Self::IntSubBorrow(k)
            | Self::IntMulWide(k) => _ = h.write_u8(k.tag()),
            Self::IntArithOk(k, op) | Self::IntExact(k, op) | Self::IntOpt(k, op) => {
                _ = h.write_u8(k.tag()).write_u8(op.tag());
            }
            Self::IntCast { from, to } => _ = h.write_u8(from.tag()).write_u8(to.tag()),
            Self::BoolNot
            | Self::BoolAnd
            | Self::BoolOr
            | Self::StrConcat
            | Self::StrFromU64
            | Self::BytesLen
            | Self::BytesConcat
            | Self::BytesSlice
            | Self::BytesGet
            | Self::BytesEq => {}
        }
    }
}
