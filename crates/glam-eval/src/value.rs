//! Pure first-order runtime values for the erased `glam-eval` staged evaluator.
//!
//! By construction (`DataAndAcceleration.md`), `Value` contains **zero escaping runtime
//! closures**: every runtime value is hashable, serializable, inspectable first-order data
//! (unboxed flat scalars/arrays, inductive `data`, records, `Bytes`/`Str`, lazy CAS handles,
//! or Merkle `Dir`/`BlobRope` artifacts).

use std::fmt;
use std::sync::Arc;

use glam_hash::{CanonicalHasher, Digest, SpecHash};
use glam_kernel::{IntKind, Term};
use glam_obj::SlotPath;

use crate::artifact::{BlobRope, Dir};

/// Compact unboxed-fast-path array backing buffer (representation-independent `PartialEq`/`content_hash`, AUD-067).
#[derive(Clone, Debug)]
pub enum ArrayBuf {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    Generic(Vec<Value>),
}

impl PartialEq for ArrayBuf {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ArrayBuf::U8(a), ArrayBuf::U8(b)) => a == b,
            (ArrayBuf::U32(a), ArrayBuf::U32(b)) => a == b,
            (ArrayBuf::I32(a), ArrayBuf::I32(b)) => a == b,
            (ArrayBuf::U64(a), ArrayBuf::U64(b)) => a == b,
            (ArrayBuf::Generic(a), ArrayBuf::Generic(b)) => a == b,
            _ => self.len() == other.len() && (0..self.len()).all(|i| self.get(i) == other.get(i)),
        }
    }
}

impl Eq for ArrayBuf {}

impl ArrayBuf {
    pub fn len(&self) -> usize {
        match self {
            ArrayBuf::U8(v) => v.len(),
            ArrayBuf::U32(v) => v.len(),
            ArrayBuf::I32(v) => v.len(),
            ArrayBuf::U64(v) => v.len(),
            ArrayBuf::Generic(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, idx: usize) -> Option<Value> {
        match self {
            ArrayBuf::U8(v) => v.get(idx).map(|&x| Value::Int(IntKind::U8, x as u64)),
            ArrayBuf::U32(v) => v.get(idx).map(|&x| Value::Int(IntKind::U32, x as u64)),
            ArrayBuf::I32(v) => v
                .get(idx)
                .map(|&x| Value::Int(IntKind::I32, IntKind::I32.normalize(x as i64 as u64))),
            ArrayBuf::U64(v) => v.get(idx).map(|&x| Value::Int(IntKind::U64, x)),
            ArrayBuf::Generic(v) => v.get(idx).cloned(),
        }
    }

    /// `O(1)` in-place mutation consuming linear (`1`) ownership of the buffer.
    pub fn set_in_place(&mut self, idx: usize, val: Value) -> Result<(), String> {
        if idx >= self.len() {
            return Err(format!(
                "array index {idx} out of bounds (len={})",
                self.len()
            ));
        }
        match (self, val) {
            (ArrayBuf::U8(v), Value::Int(IntKind::U8, x)) => {
                v[idx] = x as u8;
                Ok(())
            }
            (ArrayBuf::U32(v), Value::Int(IntKind::U32, x)) => {
                v[idx] = x as u32;
                Ok(())
            }
            (ArrayBuf::I32(v), Value::Int(IntKind::I32, x)) => {
                v[idx] = IntKind::I32.as_i64(x) as i32;
                Ok(())
            }
            (ArrayBuf::U64(v), Value::Int(IntKind::U64, x)) => {
                v[idx] = x;
                Ok(())
            }
            (ArrayBuf::Generic(v), val) => {
                v[idx] = val;
                Ok(())
            }
            (buf, val) => {
                // Fallback: promote specialized buffer to generic if element tag differs.
                let mut items: Vec<Value> = (0..buf.len()).map(|i| buf.get(i).unwrap()).collect();
                items[idx] = val;
                *buf = ArrayBuf::Generic(items);
                Ok(())
            }
        }
    }

    /// Build the tightest unboxed backing buffer from a slice of homogeneous `Value`s.
    pub fn from_values(vals: Vec<Value>) -> Self {
        match vals.first() {
            Some(Value::Int(IntKind::U8, _))
                if vals.iter().all(|v| matches!(v, Value::Int(IntKind::U8, _))) =>
            {
                ArrayBuf::U8(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x as u8,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::U32, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::U32, _))) =>
            {
                ArrayBuf::U32(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x as u32,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::I32, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::I32, _))) =>
            {
                ArrayBuf::I32(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(IntKind::I32, x) => IntKind::I32.as_i64(x) as i32,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            Some(Value::Int(IntKind::U64, _))
                if vals
                    .iter()
                    .all(|v| matches!(v, Value::Int(IntKind::U64, _))) =>
            {
                ArrayBuf::U64(
                    vals.into_iter()
                        .map(|v| match v {
                            Value::Int(_, x) => x,
                            _ => unreachable!(),
                        })
                        .collect(),
                )
            }
            _ => ArrayBuf::Generic(vals),
        }
    }
}

/// First-order latent data demand handle (`Lazy A` — NEVER represents a function closure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyHandle {
    pub root_spec: Option<SpecHash>,
    pub slot: Option<SlotPath>,
    pub expr: Term,
    /// First-order captured data values only (guaranteed closure-free!).
    pub env_data: Vec<Value>,
}

/// Pure first-order runtime value produced by `glam-eval`.
#[derive(Clone, Debug)]
pub enum Value {
    /// Erased (`0`-multiplicity) proof or type witness — zero runtime computation!
    Erased,
    Unit,
    Bool(bool),
    Int(IntKind, u64),
    Str(String),
    Bytes(Vec<u8>),
    Record(Vec<(String, Value)>),
    Pair(Box<Value>, Box<Value>),
    Data {
        data_name: String,
        ctor_idx: usize,
        fields: Vec<Value>,
    },
    Array(Arc<ArrayBuf>),
    Lazy(Box<LazyHandle>),
    Blob(BlobRope),
    Dir(Dir),
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Erased, Value::Erased) | (Value::Unit, Value::Unit) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(ka, a), Value::Int(kb, b)) => {
                ka == kb && ka.normalize(*a) == kb.normalize(*b)
            }
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Bytes(a), Value::Bytes(b)) => a == b,
            (Value::Record(a), Value::Record(b)) => a == b,
            (Value::Pair(a1, a2), Value::Pair(b1, b2)) => a1 == b1 && a2 == b2,
            (
                Value::Data {
                    data_name: na,
                    ctor_idx: ca,
                    fields: fa,
                },
                Value::Data {
                    data_name: nb,
                    ctor_idx: cb,
                    fields: fb,
                },
            ) => na == nb && ca == cb && fa == fb,
            (Value::Array(a), Value::Array(b)) => a == b,
            (Value::Lazy(a), Value::Lazy(b)) => a == b,
            (Value::Blob(a), Value::Blob(b)) => a.content_hash() == b.content_hash(),
            (Value::Dir(a), Value::Dir(b)) => a.content_hash() == b.content_hash(),
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Int(IntKind::U64, n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(b) => Some(b),
            _ => None,
        }
    }

    /// Canonical BLAKE3-256 content hash of any pure first-order runtime `Value`.
    pub fn content_hash(&self) -> Digest {
        let mut h = CanonicalHasher::new(b"glam:value:v1");
        self.encode_hash(&mut h);
        h.finish()
    }

    fn encode_hash(&self, h: &mut CanonicalHasher) {
        match self {
            Value::Erased => {
                h.write_u8(0);
            }
            Value::Unit => {
                h.write_u8(1);
            }
            Value::Bool(b) => {
                h.write_u8(2).write_bool(*b);
            }
            Value::Int(k, v) => {
                h.write_u8(3).write_u8(k.tag()).write_u64(k.normalize(*v));
            }
            Value::Str(s) => {
                h.write_u8(4).write_str(s);
            }
            Value::Bytes(b) => {
                h.write_u8(5).write_bytes(b);
            }
            Value::Record(fields) => {
                h.write_u8(6).write_usize(fields.len());
                for (k, v) in fields {
                    h.write_str(k);
                    v.encode_hash(h);
                }
            }
            Value::Pair(a, b) => {
                h.write_u8(7);
                a.encode_hash(h);
                b.encode_hash(h);
            }
            Value::Data {
                data_name,
                ctor_idx,
                fields,
            } => {
                h.write_u8(8)
                    .write_str(data_name)
                    .write_usize(*ctor_idx)
                    .write_usize(fields.len());
                for f in fields {
                    f.encode_hash(h);
                }
            }
            Value::Array(buf) => {
                // Canonical representation-independent element hashing (U8([x]) == Generic([Int(U8, x)]), AUD-067)!
                h.write_u8(9).write_usize(buf.len());
                match buf.as_ref() {
                    ArrayBuf::U8(v) => {
                        for &x in v {
                            h.write_u8(3)
                                .write_u8(IntKind::U8.tag())
                                .write_u64(x as u64);
                        }
                    }
                    ArrayBuf::U32(v) => {
                        for &x in v {
                            h.write_u8(3)
                                .write_u8(IntKind::U32.tag())
                                .write_u64(x as u64);
                        }
                    }
                    ArrayBuf::I32(v) => {
                        for &x in v {
                            h.write_u8(3)
                                .write_u8(IntKind::I32.tag())
                                .write_u64(IntKind::I32.normalize(x as i64 as u64));
                        }
                    }
                    ArrayBuf::U64(v) => {
                        for &x in v {
                            h.write_u8(3).write_u8(IntKind::U64.tag()).write_u64(x);
                        }
                    }
                    ArrayBuf::Generic(v) => {
                        for x in v {
                            x.encode_hash(h);
                        }
                    }
                }
            }
            Value::Lazy(lh) => {
                h.write_u8(10);
                if let Some(sh) = &lh.root_spec {
                    h.write_u8(1).write_spec_hash(sh);
                } else {
                    h.write_u8(0);
                }
                if let Some(sp) = &lh.slot {
                    h.write_u8(1);
                    sp.encode(h);
                } else {
                    h.write_u8(0);
                }
                lh.expr.encode(h);
                h.write_usize(lh.env_data.len());
                for v in &lh.env_data {
                    v.encode_hash(h);
                }
            }
            Value::Blob(b) => {
                h.write_u8(11).write_digest(b.content_hash().digest());
            }
            Value::Dir(d) => {
                h.write_u8(12).write_digest(d.content_hash().digest());
            }
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Erased => write!(f, "<erased>"),
            Value::Unit => write!(f, "()"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(k, v) => {
                if k.is_signed() {
                    write!(f, "{}", k.as_i64(*v))
                } else {
                    write!(f, "{}", k.normalize(*v))
                }
            }
            Value::Str(s) => write!(f, "{s}"),
            Value::Bytes(b) => write!(f, "Bytes({} B)", b.len()),
            Value::Record(fields) => {
                write!(f, "{{ ")?;
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                write!(f, " }}")
            }
            Value::Pair(a, b) => write!(f, "({a}, {b})"),
            Value::Data {
                data_name,
                ctor_idx,
                fields,
            } => write!(f, "{data_name}#{ctor_idx}({} fields)", fields.len()),
            Value::Array(buf) => write!(f, "Array[{}]", buf.len()),
            Value::Lazy(_) => write!(f, "<lazy>"),
            Value::Blob(b) => write!(f, "Blob({} B, {})", b.len(), b.content_hash().short_hex()),
            Value::Dir(d) => write!(f, "Dir({})", d.content_hash().short_hex()),
        }
    }
}
