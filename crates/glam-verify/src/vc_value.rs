//! Direct translation from evaluated first-order `glam_eval::Value` (`stdlib/logic.glam`
//! `data` constructors `Expr`, `Mem`, `Pred`, `PredList`, `VC`, `VCList`) into `glam-verify::VCSet`.
//!
//! Zero string concatenation, zero string reparsing: proof obligations are ordinary
//! QTT-typechecked `glam` algebraic data evaluated to `Value::Data`.

use glam_eval::Value;
use glam_kernel::IntKind;

use crate::vc::{Pred, SymExpr, SymMem, VCSet, VerificationCondition};

fn leaf_name(data_name: &str) -> &str {
    data_name.rsplit('.').next().unwrap_or(data_name)
}

/// Returns true iff a `DataTy` name refers to `VC` or `VCList` (allowing `PathMap` prefixes).
pub fn is_vc_data_type(data_name: &str) -> bool {
    matches!(leaf_name(data_name), "VC" | "VCList")
}

/// Translate an evaluated `Value::Data` (`VC` or `VCList`) directly into a `VCSet`.
pub fn vc_set_from_value(val: &Value) -> Result<VCSet, String> {
    let mut out = VCSet::new();
    match val {
        Value::Data { data_name, .. } if leaf_name(data_name) == "VC" => {
            out.push(decode_vc(val)?);
            Ok(out)
        }
        Value::Data { data_name, .. } if leaf_name(data_name) == "VCList" => {
            decode_vc_list(val, &mut out)?;
            Ok(out)
        }
        other => Err(format!(
            "expected typed `VC` or `VCList` data value, got {other}"
        )),
    }
}

fn decode_vc_list(val: &Value, out: &mut VCSet) -> Result<(), String> {
    let mut cur = val;
    for _ in 0..65_536 {
        let Value::Data {
            data_name,
            ctor_idx,
            fields,
        } = cur
        else {
            return Err(format!("expected `VCList` data value, got {cur}"));
        };
        if leaf_name(data_name) != "VCList" {
            return Err(format!("expected `VCList`, got `{data_name}`"));
        }
        match (*ctor_idx, fields.as_slice()) {
            (0, []) => return Ok(()), // VNil
            (1, [head, tail]) => {
                // VCons
                out.push(decode_vc(head)?);
                cur = tail;
            }
            _ => {
                return Err(format!(
                    "malformed `VCList` ctor #{ctor_idx} (fields={})",
                    fields.len()
                ));
            }
        }
    }
    Err("VCList exceeded maximum length (65536)".into())
}

fn decode_vc(val: &Value) -> Result<VerificationCondition, String> {
    let Value::Data {
        data_name,
        ctor_idx: 0,
        fields,
    } = val
    else {
        return Err(format!("expected `VC::MkVC`, got {val}"));
    };
    if leaf_name(data_name) != "VC" || fields.len() != 3 {
        return Err(format!("malformed `VC` value: {val}"));
    }
    let Value::Str(name) = &fields[0] else {
        return Err(format!("VC name must be Str, got {}", fields[0]));
    };
    let assumptions = decode_pred_list(&fields[1])?;
    let goal = decode_pred(&fields[2])?;
    Ok(VerificationCondition::new(name.clone(), assumptions, goal))
}

fn decode_pred_list(val: &Value) -> Result<Vec<Pred>, String> {
    let mut out = Vec::new();
    let mut cur = val;
    for _ in 0..65_536 {
        let Value::Data {
            data_name,
            ctor_idx,
            fields,
        } = cur
        else {
            return Err(format!("expected `PredList`, got {cur}"));
        };
        if leaf_name(data_name) != "PredList" {
            return Err(format!("expected `PredList`, got `{data_name}`"));
        }
        match (*ctor_idx, fields.as_slice()) {
            (0, []) => return Ok(out), // PNil
            (1, [head, tail]) => {
                // PCons
                out.push(decode_pred(head)?);
                cur = tail;
            }
            _ => {
                return Err(format!(
                    "malformed `PredList` ctor #{ctor_idx} (fields={})",
                    fields.len()
                ));
            }
        }
    }
    Err("PredList exceeded maximum length".into())
}

/// Decode `stdlib/logic.glam`'s `Pred` inductive type:
/// `0=True | 1=False | 2=Eq | 3=Ne | 4=ULt | 5=ULe | 6=SLt | 7=SLe | 8=Aligned | 9=Not | 10=And | 11=Or | 12=Implies`.
pub fn decode_pred(val: &Value) -> Result<Pred, String> {
    let Value::Data {
        data_name,
        ctor_idx,
        fields,
    } = val
    else {
        return Err(format!("expected `Pred` data value, got {val}"));
    };
    if leaf_name(data_name) != "Pred" {
        return Err(format!("expected `Pred`, got `{data_name}`"));
    }
    match (*ctor_idx, fields.as_slice()) {
        (0, []) => Ok(Pred::True),
        (1, []) => Ok(Pred::False),
        (2, [a, b]) => Ok(Pred::eq(decode_expr(a)?, decode_expr(b)?)),
        (3, [a, b]) => Ok(Pred::ne(decode_expr(a)?, decode_expr(b)?)),
        (4, [a, b]) => Ok(Pred::ULt(
            decode_expr(a)?.simplify(),
            decode_expr(b)?.simplify(),
        )),
        (5, [a, b]) => Ok(Pred::ULe(
            decode_expr(a)?.simplify(),
            decode_expr(b)?.simplify(),
        )),
        (6, [a, b]) => Ok(Pred::SLt(
            decode_expr(a)?.simplify(),
            decode_expr(b)?.simplify(),
        )),
        (7, [a, b]) => Ok(Pred::SLe(
            decode_expr(a)?.simplify(),
            decode_expr(b)?.simplify(),
        )),
        (8, [e, Value::Int(IntKind::U64, align)]) => Ok(Pred::aligned(decode_expr(e)?, *align)),
        (9, [p]) => Ok(Pred::Not(Box::new(decode_pred(p)?))),
        (10, [a, b]) => Ok(Pred::and(vec![decode_pred(a)?, decode_pred(b)?])),
        (11, [a, b]) => Ok(Pred::Or(vec![decode_pred(a)?, decode_pred(b)?])),
        (12, [a, b]) => Ok(Pred::Implies(
            Box::new(decode_pred(a)?),
            Box::new(decode_pred(b)?),
        )),
        _ => Err(format!(
            "unknown `Pred` ctor #{ctor_idx} with {} fields",
            fields.len()
        )),
    }
}

/// Decode `stdlib/logic.glam`'s `Expr` inductive type:
/// `0=Const | 1=Sym | 2=Add | 3=Sub | 4=And | 5=Or | 6=Xor | 7=Shl | 8=LShr | 9=AShr | 10=Mul | 11=Select`.
pub fn decode_expr(val: &Value) -> Result<SymExpr, String> {
    let Value::Data {
        data_name,
        ctor_idx,
        fields,
    } = val
    else {
        return Err(format!("expected `Expr` data value, got {val}"));
    };
    if leaf_name(data_name) != "Expr" {
        return Err(format!("expected `Expr`, got `{data_name}`"));
    }
    match (*ctor_idx, fields.as_slice()) {
        (0, [Value::Int(IntKind::U64, n)]) => Ok(SymExpr::Const(*n)),
        (1, [Value::Str(s)]) => Ok(SymExpr::Sym(s.clone())),
        (2, [a, b]) => Ok(SymExpr::bv_add(decode_expr(a)?, decode_expr(b)?)),
        (3, [a, b]) => Ok(SymExpr::bv_sub(decode_expr(a)?, decode_expr(b)?)),
        (4, [a, b]) => {
            Ok(SymExpr::And(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (5, [a, b]) => {
            Ok(SymExpr::Or(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (6, [a, b]) => {
            Ok(SymExpr::Xor(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (7, [a, b]) => {
            Ok(SymExpr::Shl(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (8, [a, b]) => {
            Ok(SymExpr::LShr(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (9, [a, b]) => {
            Ok(SymExpr::AShr(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (10, [a, b]) => {
            Ok(SymExpr::Mul(Box::new(decode_expr(a)?), Box::new(decode_expr(b)?)).simplify())
        }
        (11, [m, addr]) => Ok(SymExpr::select(decode_mem(m)?, decode_expr(addr)?)),
        _ => Err(format!(
            "unknown `Expr` ctor #{ctor_idx} with {} fields",
            fields.len()
        )),
    }
}

/// Decode `stdlib/logic.glam`'s `Mem` inductive type:
/// `0=InitMem(Str) | 1=Store(Mem, Expr, Expr)`.
pub fn decode_mem(val: &Value) -> Result<SymMem, String> {
    let Value::Data {
        data_name,
        ctor_idx,
        fields,
    } = val
    else {
        return Err(format!("expected `Mem` data value, got {val}"));
    };
    if leaf_name(data_name) != "Mem" {
        return Err(format!("expected `Mem`, got `{data_name}`"));
    }
    match (*ctor_idx, fields.as_slice()) {
        (0, [Value::Str(s)]) => Ok(SymMem::Init(s.clone())),
        (1, [m, addr, v]) => Ok(SymMem::store(
            decode_mem(m)?,
            decode_expr(addr)?,
            decode_expr(v)?,
        )),
        _ => Err(format!(
            "unknown `Mem` ctor #{ctor_idx} with {} fields",
            fields.len()
        )),
    }
}
