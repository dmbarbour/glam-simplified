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
    pub fn from_tag(tag: u8) -> Option<Self> {
        Self::ALL.get(tag as usize).copied()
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
        let shift = 64 - self.bits();
        ((self.normalize(raw) << shift) as i64) >> shift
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
    pub fn from_tag(tag: u8) -> Option<Self> {
        Self::ALL.get(tag as usize).copied()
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
        if let (Self::IntExact(ok, aop), [Term::IntVal(k1, a), Term::IntVal(k2, b), _]) =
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
            let (na, nb, sh) = (
                k.normalize(*a),
                k.normalize(*b),
                (*b as u32) & (k.bits() - 1),
            );
            let int = |v: u64| Some(Term::IntVal(k, k.normalize(v)));
            let ord = if k.is_signed() {
                k.as_i64(na).cmp(&k.as_i64(nb))
            } else {
                na.cmp(&nb)
            };
            let shr = if k.is_signed() {
                (k.as_i64(na) >> sh) as u64
            } else {
                na >> sh
            };
            let pb = |p| Some(pair_bool_int(k, p));
            return match self {
                Self::IntAddWrap(ok) if ok == k => int(na.wrapping_add(nb)),
                Self::IntSubWrap(ok) if ok == k => int(na.wrapping_sub(nb)),
                Self::IntMulWrap(ok) if ok == k => int(na.wrapping_mul(nb)),
                Self::IntAnd(ok) if ok == k => int(na & nb),
                Self::IntOr(ok) if ok == k => int(na | nb),
                Self::IntXor(ok) if ok == k => int(na ^ nb),
                Self::IntShl(ok) if ok == k => int(na.wrapping_shl(sh)),
                Self::IntShr(ok) if ok == k => int(shr),
                Self::IntArithOk(ok, aop) if ok == k => {
                    Some(Term::BoolVal(eval_arith_checked(k, aop, na, nb).is_some()))
                }
                Self::IntAddCarry(ok) if ok == k => pb(eval_add_carry(k, na, nb)),
                Self::IntSubBorrow(ok) if ok == k => pb(eval_sub_borrow(k, na, nb)),
                Self::IntOpt(ok, aop) if ok == k => {
                    pb(eval_arith_checked(k, aop, na, nb).map_or((false, 0), |r| (true, r)))
                }
                Self::IntMulWide(ok) if ok == k => {
                    let ((hi, lo), uk) = (eval_mul_wide(k, na, nb), k.unsigned_kind());
                    Some(Term::pair(
                        Usage::Many,
                        Term::IntVal(k, hi),
                        Term::IntVal(uk, lo),
                        Term::sigma(Usage::Many, Term::IntTy(k), Term::IntTy(uk)),
                    ))
                }
                Self::IntEq(ok) if ok == k => Some(Term::BoolVal(na == nb)),
                Self::IntNe(ok) if ok == k => Some(Term::BoolVal(na != nb)),
                Self::IntLt(ok) if ok == k => Some(Term::BoolVal(ord.is_lt())),
                Self::IntLe(ok) if ok == k => Some(Term::BoolVal(ord.is_le())),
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
                Some(Term::BytesVal([a.as_slice(), b.as_slice()].concat()))
            }
            (Self::BytesPushLe(k), [Term::BytesVal(b), Term::IntVal(k1, v)]) if *k1 == k => {
                let le = k.normalize(*v).to_le_bytes();
                Some(Term::BytesVal([b.as_slice(), &le[..k.byte_len()]].concat()))
            }
            (
                Self::BytesSlice,
                [
                    Term::BytesVal(b),
                    Term::IntVal(IntKind::U64, off),
                    Term::IntVal(IntKind::U64, len),
                ],
            ) => {
                let s = usize::try_from(*off).unwrap_or(usize::MAX).min(b.len());
                let e = s
                    .saturating_add(usize::try_from(*len).unwrap_or(usize::MAX))
                    .min(b.len());
                Some(Term::BytesVal(b[s..e].to_vec()))
            }
            (Self::BytesGet, [Term::BytesVal(b), Term::IntVal(IntKind::U64, i)]) => {
                Some(pair_bool_int(
                    IntKind::U8,
                    usize::try_from(*i)
                        .ok()
                        .and_then(|idx| b.get(idx))
                        .map_or((false, 0), |&v| (true, v as u64)),
                ))
            }
            (Self::BytesEq, [Term::BytesVal(a), Term::BytesVal(b)]) => Some(Term::BoolVal(a == b)),
            _ => None,
        }
    }

    pub fn encode(self, h: &mut glam_hash::CanonicalHasher) {
        let bytes: &[u8] = match self {
            Self::IntAddWrap(k) => &[0, k.tag()],
            Self::IntSubWrap(k) => &[1, k.tag()],
            Self::IntMulWrap(k) => &[2, k.tag()],
            Self::IntArithOk(k, op) => &[3, k.tag(), op.tag()],
            Self::IntExact(k, op) => &[4, k.tag(), op.tag()],
            Self::IntAnd(k) => &[5, k.tag()],
            Self::IntOr(k) => &[6, k.tag()],
            Self::IntXor(k) => &[7, k.tag()],
            Self::IntShl(k) => &[8, k.tag()],
            Self::IntShr(k) => &[9, k.tag()],
            Self::IntEq(k) => &[10, k.tag()],
            Self::IntNe(k) => &[11, k.tag()],
            Self::IntLt(k) => &[12, k.tag()],
            Self::IntLe(k) => &[13, k.tag()],
            Self::IntCast { from, to } => &[14, from.tag(), to.tag()],
            Self::BoolNot => &[15],
            Self::BoolAnd => &[16],
            Self::BoolOr => &[17],
            Self::StrConcat => &[18],
            Self::StrFromU64 => &[19],
            Self::BytesLen => &[20],
            Self::BytesConcat => &[21],
            Self::BytesPushLe(k) => &[22, k.tag()],
            Self::IntOpt(k, op) => &[23, k.tag(), op.tag()],
            Self::IntAddCarry(k) => &[24, k.tag()],
            Self::IntSubBorrow(k) => &[25, k.tag()],
            Self::IntMulWide(k) => &[26, k.tag()],
            Self::BytesSlice => &[27],
            Self::BytesGet => &[28],
            Self::BytesEq => &[29],
        };
        for &b in bytes {
            h.write_u8(b);
        }
    }
}
