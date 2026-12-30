//! Fixed-width integer kinds (`U8`..`U64`, `I8`..`I64`) and total primitive
//! operations (`PrimOp`) with explicit overflow disciplines (`wrap`, `exact`,
//! `ok`, `opt`, `carry`, `borrow`, `wide`) that fold in `O(1)` inside `whnf`.

use core::fmt;

use crate::term::Term;
use crate::usage::Usage;

/// Fixed-width unboxed machine integer types (GPU & JIT native).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntKind {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    U64 = 3,
    I8 = 4,
    I16 = 5,
    I32 = 6,
    I64 = 7,
}

impl IntKind {
    const ALL: [Self; 8] = [
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
    ];
    const NAMES: [&'static str; 8] = ["U8", "U16", "U32", "U64", "I8", "I16", "I32", "I64"];

    pub const fn tag(self) -> u8 {
        self as u8
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        if (tag as usize) < 8 {
            Some(Self::ALL[tag as usize])
        } else {
            None
        }
    }

    pub const fn name(self) -> &'static str {
        Self::NAMES[self.tag() as usize]
    }

    pub const fn bits(self) -> u32 {
        8 << (self.tag() & 3)
    }

    pub const fn byte_len(self) -> usize {
        (self.bits() / 8) as usize
    }

    pub const fn is_signed(self) -> bool {
        self.tag() >= 4
    }

    pub const fn unsigned_kind(self) -> Self {
        Self::ALL[(self.tag() & 3) as usize]
    }

    pub const fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits())
    }

    pub const fn min_i128(self) -> i128 {
        if self.is_signed() {
            -(1i128 << (self.bits() - 1))
        } else {
            0
        }
    }

    pub const fn max_i128(self) -> i128 {
        if self.is_signed() {
            (1i128 << (self.bits() - 1)) - 1
        } else {
            self.mask() as i128
        }
    }

    pub const fn normalize(self, raw: u64) -> u64 {
        raw & self.mask()
    }

    pub const fn as_i64(self, raw: u64) -> i64 {
        let m = self.normalize(raw);
        match self {
            Self::I8 => (m as u8 as i8) as i64,
            Self::I16 => (m as u16 as i16) as i64,
            Self::I32 => (m as u32 as i32) as i64,
            _ => m as i64,
        }
    }
}

impl fmt::Display for IntKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Potentially overflowing or partial integer arithmetic operator.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArithOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Rem = 4,
}

impl ArithOp {
    const ALL: [Self; 5] = [Self::Add, Self::Sub, Self::Mul, Self::Div, Self::Rem];
    const NAMES: [&'static str; 5] = ["add", "sub", "mul", "div", "rem"];

    pub const fn tag(self) -> u8 {
        self as u8
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        if (tag as usize) < 5 {
            Some(Self::ALL[tag as usize])
        } else {
            None
        }
    }

    pub const fn name(self) -> &'static str {
        Self::NAMES[self.tag() as usize]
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
    let wrapped = k.normalize(na.wrapping_add(nb));
    (
        eval_arith_checked(k, ArithOp::Add, na, nb).is_none(),
        wrapped,
    )
}

/// Wrapping subtraction with explicit borrow/overflow flag: `(borrow_or_overflow, wrapped_diff)`.
pub fn eval_sub_borrow(k: IntKind, a: u64, b: u64) -> (bool, u64) {
    let (na, nb) = (k.normalize(a), k.normalize(b));
    let wrapped = k.normalize(na.wrapping_sub(nb));
    (
        eval_arith_checked(k, ArithOp::Sub, na, nb).is_none(),
        wrapped,
    )
}

/// Full double-width multiply `(hi, lo)` where exact value = `hi * 2^w + lo` (`hi : k`, `lo : unsigned(k)`).
pub fn eval_mul_wide(k: IntKind, a: u64, b: u64) -> (u64, u64) {
    let (na, nb) = (k.normalize(a), k.normalize(b));
    let uk = k.unsigned_kind();
    if k.is_signed() {
        let prod = (k.as_i64(na) as i128) * (k.as_i64(nb) as i128);
        (
            k.normalize((prod >> k.bits()) as i64 as u64),
            uk.normalize(prod as u64),
        )
    } else {
        let prod = (na as u128) * (nb as u128);
        (
            k.normalize((prod >> k.bits()) as u64),
            uk.normalize(prod as u64),
        )
    }
}

fn pair_bool_int(k: IntKind, flag: bool, val: u64) -> Term {
    let ty = Term::sigma(Usage::Many, Term::BoolTy, Term::IntTy(k));
    Term::pair(Usage::Many, Term::BoolVal(flag), Term::IntVal(k, val), ty)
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
            Self::IntExact(k, _) => (vec![IntTy(k), IntTy(k), Term::Prop], IntTy(k)),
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
        }
    }

    pub fn eval_const(self, args: &[Term]) -> Option<Term> {
        if let (Self::IntExact(ok, aop), [Term::IntVal(k1, a), Term::IntVal(k2, b), _pf]) =
            (self, args)
            && *k1 == ok
            && *k2 == ok
        {
            return eval_arith_checked(ok, aop, *a, *b).map(|r| Term::IntVal(ok, r));
        }
        if let [Term::IntVal(k1, a), Term::IntVal(k2, b)] = args
            && k1 == k2
        {
            let k = *k1;
            let (na, nb) = (k.normalize(*a), k.normalize(*b));
            let sh = (*b as u32) & (k.bits() - 1);
            return match self {
                Self::IntAddWrap(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_add(nb))))
                }
                Self::IntSubWrap(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_sub(nb))))
                }
                Self::IntMulWrap(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_mul(nb))))
                }
                Self::IntArithOk(ok, aop) if ok == k => {
                    Some(Term::BoolVal(eval_arith_checked(k, aop, na, nb).is_some()))
                }
                Self::IntOpt(ok, aop) if ok == k => {
                    let (flag, val) = match eval_arith_checked(k, aop, na, nb) {
                        Some(r) => (true, r),
                        None => (false, 0),
                    };
                    Some(pair_bool_int(k, flag, val))
                }
                Self::IntAddCarry(ok) if ok == k => {
                    let (c, r) = eval_add_carry(k, na, nb);
                    Some(pair_bool_int(k, c, r))
                }
                Self::IntSubBorrow(ok) if ok == k => {
                    let (b_flag, r) = eval_sub_borrow(k, na, nb);
                    Some(pair_bool_int(k, b_flag, r))
                }
                Self::IntMulWide(ok) if ok == k => {
                    let (hi, lo) = eval_mul_wide(k, na, nb);
                    let uk = k.unsigned_kind();
                    let ty = Term::sigma(Usage::Many, Term::IntTy(k), Term::IntTy(uk));
                    Some(Term::pair(
                        Usage::Many,
                        Term::IntVal(k, hi),
                        Term::IntVal(uk, lo),
                        ty,
                    ))
                }
                Self::IntAnd(ok) if ok == k => Some(Term::IntVal(k, na & nb)),
                Self::IntOr(ok) if ok == k => Some(Term::IntVal(k, na | nb)),
                Self::IntXor(ok) if ok == k => Some(Term::IntVal(k, na ^ nb)),
                Self::IntShl(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_shl(sh))))
                }
                Self::IntShr(ok) if ok == k => {
                    let r = if k.is_signed() {
                        (k.as_i64(na) >> sh) as u64
                    } else {
                        na >> sh
                    };
                    Some(Term::IntVal(k, k.normalize(r)))
                }
                Self::IntEq(ok) if ok == k => Some(Term::BoolVal(na == nb)),
                Self::IntNe(ok) if ok == k => Some(Term::BoolVal(na != nb)),
                Self::IntLt(ok) if ok == k => Some(Term::BoolVal(if k.is_signed() {
                    k.as_i64(na) < k.as_i64(nb)
                } else {
                    na < nb
                })),
                Self::IntLe(ok) if ok == k => Some(Term::BoolVal(if k.is_signed() {
                    k.as_i64(na) <= k.as_i64(nb)
                } else {
                    na <= nb
                })),
                _ => None,
            };
        }
        match (self, args) {
            (Self::IntCast { from, to }, [Term::IntVal(k1, a)]) if *k1 == from => {
                let v = if from.is_signed() {
                    from.as_i64(*a) as u64
                } else {
                    from.normalize(*a)
                };
                Some(Term::IntVal(to, to.normalize(v)))
            }
            (Self::BoolNot, [Term::BoolVal(b)]) => Some(Term::BoolVal(!b)),
            (Self::BoolAnd, [Term::BoolVal(a), Term::BoolVal(b)]) => Some(Term::BoolVal(*a && *b)),
            (Self::BoolOr, [Term::BoolVal(a), Term::BoolVal(b)]) => Some(Term::BoolVal(*a || *b)),
            (Self::StrConcat, [Term::StrVal(a), Term::StrVal(b)]) => {
                Some(Term::StrVal(format!("{a}{b}")))
            }
            (Self::StrFromU64, [Term::IntVal(IntKind::U64, n)]) => {
                Some(Term::StrVal(n.to_string()))
            }
            (Self::BytesLen, [Term::BytesVal(b)]) => {
                Some(Term::IntVal(IntKind::U64, b.len() as u64))
            }
            (Self::BytesConcat, [Term::BytesVal(a), Term::BytesVal(b)]) => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Some(Term::BytesVal(out))
            }
            (Self::BytesPushLe(k), [Term::BytesVal(b), Term::IntVal(k1, v)]) if *k1 == k => {
                let mut out = Vec::with_capacity(b.len() + k.byte_len());
                out.extend_from_slice(b);
                out.extend_from_slice(&k.normalize(*v).to_le_bytes()[..k.byte_len()]);
                Some(Term::BytesVal(out))
            }
            _ => None,
        }
    }

    pub fn encode(self, h: &mut glam_hash::CanonicalHasher) {
        let (tag, a, b): (u8, Option<u8>, Option<u8>) = match self {
            Self::IntAddWrap(k) => (0, Some(k.tag()), None),
            Self::IntSubWrap(k) => (1, Some(k.tag()), None),
            Self::IntMulWrap(k) => (2, Some(k.tag()), None),
            Self::IntArithOk(k, op) => (3, Some(k.tag()), Some(op.tag())),
            Self::IntExact(k, op) => (4, Some(k.tag()), Some(op.tag())),
            Self::IntAnd(k) => (5, Some(k.tag()), None),
            Self::IntOr(k) => (6, Some(k.tag()), None),
            Self::IntXor(k) => (7, Some(k.tag()), None),
            Self::IntShl(k) => (8, Some(k.tag()), None),
            Self::IntShr(k) => (9, Some(k.tag()), None),
            Self::IntEq(k) => (10, Some(k.tag()), None),
            Self::IntNe(k) => (11, Some(k.tag()), None),
            Self::IntLt(k) => (12, Some(k.tag()), None),
            Self::IntLe(k) => (13, Some(k.tag()), None),
            Self::IntCast { from, to } => (14, Some(from.tag()), Some(to.tag())),
            Self::BoolNot => (15, None, None),
            Self::BoolAnd => (16, None, None),
            Self::BoolOr => (17, None, None),
            Self::StrConcat => (18, None, None),
            Self::StrFromU64 => (19, None, None),
            Self::BytesLen => (20, None, None),
            Self::BytesConcat => (21, None, None),
            Self::BytesPushLe(k) => (22, Some(k.tag()), None),
            Self::IntOpt(k, op) => (23, Some(k.tag()), Some(op.tag())),
            Self::IntAddCarry(k) => (24, Some(k.tag()), None),
            Self::IntSubBorrow(k) => (25, Some(k.tag()), None),
            Self::IntMulWide(k) => (26, Some(k.tag()), None),
        };
        h.write_u8(tag);
        if let Some(x) = a {
            h.write_u8(x);
        }
        if let Some(y) = b {
            h.write_u8(y);
        }
    }
}
