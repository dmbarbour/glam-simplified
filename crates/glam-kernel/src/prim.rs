//! Fixed-width integer kinds (`U8`..`U64`, `I8`..`I64`) and pure primitive
//! operations (`PrimOp`) that constant-fold in `O(1)` inside `glam-kernel::whnf`.

use core::fmt;

use crate::term::Term;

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
    pub const fn tag(self) -> u8 {
        self as u8
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::U8),
            1 => Some(Self::U16),
            2 => Some(Self::U32),
            3 => Some(Self::U64),
            4 => Some(Self::I8),
            5 => Some(Self::I16),
            6 => Some(Self::I32),
            7 => Some(Self::I64),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "U8",
            Self::U16 => "U16",
            Self::U32 => "U32",
            Self::U64 => "U64",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
        }
    }

    pub const fn bits(self) -> u32 {
        match self {
            Self::U8 | Self::I8 => 8,
            Self::U16 | Self::I16 => 16,
            Self::U32 | Self::I32 => 32,
            Self::U64 | Self::I64 => 64,
        }
    }

    pub const fn byte_len(self) -> usize {
        (self.bits() / 8) as usize
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub const fn mask(self) -> u64 {
        match self.bits() {
            8 => 0xff,
            16 => 0xffff,
            32 => 0xffff_ffff,
            _ => u64::MAX,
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

/// Pure, deterministic primitive scalar/string/bytes operators (`O(1)` constant-folding in `whnf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrimOp {
    IntAdd(IntKind),
    IntSub(IntKind),
    IntMul(IntKind),
    IntDiv(IntKind),
    IntRem(IntKind),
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
            Self::IntAdd(k)
            | Self::IntSub(k)
            | Self::IntMul(k)
            | Self::IntDiv(k)
            | Self::IntRem(k)
            | Self::IntAnd(k)
            | Self::IntOr(k)
            | Self::IntXor(k)
            | Self::IntShl(k)
            | Self::IntShr(k) => (vec![IntTy(k), IntTy(k)], IntTy(k)),
            Self::IntEq(k) | Self::IntNe(k) | Self::IntLt(k) | Self::IntLe(k) => {
                (vec![IntTy(k), IntTy(k)], BoolTy)
            }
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
        if let [Term::IntVal(k1, a), Term::IntVal(k2, b)] = args
            && k1 == k2
        {
            let k = *k1;
            let (na, nb) = (k.normalize(*a), k.normalize(*b));
            let sh = (*b as u32) & (k.bits() - 1);
            return match self {
                Self::IntAdd(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_add(nb))))
                }
                Self::IntSub(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_sub(nb))))
                }
                Self::IntMul(ok) if ok == k => {
                    Some(Term::IntVal(k, k.normalize(na.wrapping_mul(nb))))
                }
                Self::IntDiv(ok) if ok == k && nb != 0 => {
                    let r = if k.is_signed() {
                        k.as_i64(na).wrapping_div(k.as_i64(nb)) as u64
                    } else {
                        na / nb
                    };
                    Some(Term::IntVal(k, k.normalize(r)))
                }
                Self::IntRem(ok) if ok == k && nb != 0 => {
                    let r = if k.is_signed() {
                        k.as_i64(na).wrapping_rem(k.as_i64(nb)) as u64
                    } else {
                        na % nb
                    };
                    Some(Term::IntVal(k, k.normalize(r)))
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
            Self::IntAdd(k) => (0, Some(k.tag()), None),
            Self::IntSub(k) => (1, Some(k.tag()), None),
            Self::IntMul(k) => (2, Some(k.tag()), None),
            Self::IntDiv(k) => (3, Some(k.tag()), None),
            Self::IntRem(k) => (4, Some(k.tag()), None),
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
