//! Direct translation from evaluated first-order `glam_eval::Value` (`stdlib/logic.glam`
//! open `:data` constructors `Expr`, `Mem`, `Pred`, `PredList`, `VC`, `VCList`) into
//! `glam-verify::VCSet`.
//!
//! Zero string concatenation, zero string reparsing: proof obligations are ordinary
//! QTT-typechecked `glam` algebraic data evaluated to `Value::Data`.
//!
//! Constructors are decoded **by constructor name** using the `ResolvedObject`'s
//! `ResolvedSlot::DataDecl` table (`vc_set_from_value_with_obj`), making verification
//! immune to users adding or removing constructors on `Expr`/`Pred`/`Mem`!
//! A standalone `vc_set_from_value` helper is also provided using canonical alphabetical
//! constructor order for `stdlib/logic.glam`'s standard schemas.

use glam_eval::Value;
use glam_kernel::IntKind;
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::vc::{Pred, SymExpr, SymMem, VCSet, VerificationCondition};

const CANONICAL_EXPR_CTORS: &[&str] = &[
    "AShr", "Add", "And", "Const", "LShr", "Mul", "Or", "Select", "Shl", "Sub", "Sym", "Xor",
];
const CANONICAL_MEM_CTORS: &[&str] = &["InitMem", "Store"];
const CANONICAL_PRED_CTORS: &[&str] = &[
    "Aligned", "And", "Eq", "False", "Implies", "Ne", "Not", "Or", "SLe", "SLt", "True", "ULe",
    "ULt",
];
const CANONICAL_PRED_LIST_CTORS: &[&str] = &["PCons", "PNil"];
const CANONICAL_VC_CTORS: &[&str] = &["MkVC"];
const CANONICAL_VC_LIST_CTORS: &[&str] = &["VCons", "VNil"];

fn leaf_name(data_name: &str) -> &str {
    data_name.rsplit('.').next().unwrap_or(data_name)
}

/// Returns true iff a `DataTy` name refers to `VC` or `VCList` (allowing `PathMap` prefixes).
pub fn is_vc_data_type(data_name: &str) -> bool {
    matches!(leaf_name(data_name), "VC" | "VCList")
}

/// Maximum nesting depth when recursively decoding `Pred` / `Expr` / `Mem` `Value::Data` trees.
const MAX_DECODE_DEPTH: usize = 256;
/// Maximum total AST nodes decoded across a single `VC` / `VCList` / `Pred` / `Expr` / `Mem`
/// call, preventing `O(2^N)` `Arc`-DAG expansion DoS (`R4-S4-08`).
const MAX_DECODE_NODES: usize = 65_536;

#[inline]
fn charge_decode_node(budget: &mut usize) -> Result<(), String> {
    if *budget == 0 {
        return Err(format!(
            "VC value decoding exceeded maximum node budget ({MAX_DECODE_NODES})"
        ));
    }
    *budget -= 1;
    Ok(())
}

/// Resolve a `(data_name, ctor_idx)` pair to its canonical constructor name.
/// When a live `ResolvedObject` is supplied, lookup MUST succeed in `resolved.slots`
/// (fail-closed — never silently falling back to hardcoded canonical indices on miss!).
fn lookup_ctor_name<'a>(
    obj: Option<&'a ResolvedObject>,
    data_name: &str,
    ctor_idx: usize,
) -> Result<&'a str, String> {
    if let Some(resolved) = obj {
        let sp = SlotPath::from_dotted(data_name);
        let Some(ResolvedSlot::DataDecl { ctors, .. }) = resolved.slots.get(&sp) else {
            return Err(format!(
                "data schema `{data_name}` not found in ResolvedObject"
            ));
        };
        return ctors.get(ctor_idx).map(|c| c.name.as_str()).ok_or_else(|| {
            format!(
                "ctor index {ctor_idx} out of range for `{data_name}` (has {} ctors)",
                ctors.len()
            )
        });
    }
    let table: &'static [&'static str] = match leaf_name(data_name) {
        "Expr" => CANONICAL_EXPR_CTORS,
        "Mem" => CANONICAL_MEM_CTORS,
        "Pred" => CANONICAL_PRED_CTORS,
        "PredList" => CANONICAL_PRED_LIST_CTORS,
        "VC" => CANONICAL_VC_CTORS,
        "VCList" => CANONICAL_VC_LIST_CTORS,
        other => {
            return Err(format!(
                "no schema found for `{data_name}` (leaf `{other}`)"
            ));
        }
    };
    table.get(ctor_idx).copied().ok_or_else(|| {
        format!(
            "ctor index {ctor_idx} out of range for canonical `{data_name}` (has {} ctors)",
            table.len()
        )
    })
}

/// Translate an evaluated `Value::Data` (`VC` or `VCList`) directly into a `VCSet`
/// using the live `ResolvedObject`'s open `:data` constructor tables.
pub fn vc_set_from_value_with_obj(obj: &ResolvedObject, val: &Value) -> Result<VCSet, String> {
    vc_set_from_value_inner(Some(obj), val)
}

/// Translate an evaluated `Value::Data` (`VC` or `VCList`) using canonical sorted
/// `stdlib/logic.glam` constructor order (for tests or unextended schemas).
pub fn vc_set_from_value(val: &Value) -> Result<VCSet, String> {
    vc_set_from_value_inner(None, val)
}

fn vc_set_from_value_inner(obj: Option<&ResolvedObject>, val: &Value) -> Result<VCSet, String> {
    let mut out = VCSet::new();
    let mut budget = MAX_DECODE_NODES;
    match val {
        Value::Data { data_name, .. } if leaf_name(data_name) == "VC" => {
            out.push(decode_vc_inner(obj, val, &mut budget)?);
            Ok(out)
        }
        Value::Data { data_name, .. } if leaf_name(data_name) == "VCList" => {
            decode_vc_list_inner(obj, val, &mut out, &mut budget)?;
            Ok(out)
        }
        other => Err(format!(
            "expected typed `VC` or `VCList` data value, got {other}"
        )),
    }
}

fn decode_vc_list_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    out: &mut VCSet,
    budget: &mut usize,
) -> Result<(), String> {
    let mut cur = val;
    for _ in 0..65_536 {
        charge_decode_node(budget)?;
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
        let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
        match (ctor_name, fields.as_slice()) {
            ("VNil", []) => return Ok(()),
            ("VCons", [head, tail]) => {
                out.push(decode_vc_inner(obj, head, budget)?);
                cur = tail;
            }
            _ => {
                return Err(format!(
                    "malformed `VCList` ctor `{ctor_name}` (#{ctor_idx}, fields={})",
                    fields.len()
                ));
            }
        }
    }
    Err("VCList exceeded maximum length (65536)".into())
}

fn decode_vc_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    budget: &mut usize,
) -> Result<VerificationCondition, String> {
    charge_decode_node(budget)?;
    let Value::Data {
        data_name,
        ctor_idx,
        fields,
    } = val
    else {
        return Err(format!("expected `VC::MkVC`, got {val}"));
    };
    if leaf_name(data_name) != "VC" {
        return Err(format!("expected `VC`, got `{data_name}`"));
    }
    let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
    if ctor_name != "MkVC" || fields.len() != 3 {
        return Err(format!(
            "malformed `VC` ctor `{ctor_name}` (fields={})",
            fields.len()
        ));
    }
    let Value::Str(name) = &fields[0] else {
        return Err(format!("VC name must be Str, got {}", fields[0]));
    };
    let assumptions = decode_pred_list_inner(obj, &fields[1], budget)?;
    let goal = decode_pred_inner(obj, &fields[2], 0, budget)?;
    Ok(VerificationCondition::new(name.as_str(), assumptions, goal))
}

fn decode_pred_list_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    budget: &mut usize,
) -> Result<Vec<Pred>, String> {
    let mut out = Vec::new();
    let mut cur = val;
    for _ in 0..65_536 {
        charge_decode_node(budget)?;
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
        let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
        match (ctor_name, fields.as_slice()) {
            ("PNil", []) => return Ok(out),
            ("PCons", [head, tail]) => {
                out.push(decode_pred_inner(obj, head, 0, budget)?);
                cur = tail;
            }
            _ => {
                return Err(format!(
                    "malformed `PredList` ctor `{ctor_name}` (#{ctor_idx}, fields={})",
                    fields.len()
                ));
            }
        }
    }
    Err("PredList exceeded maximum length".into())
}

/// Decode `stdlib/logic.glam`'s `Pred` inductive type by constructor name.
pub fn decode_pred(val: &Value) -> Result<Pred, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_pred_inner(None, val, 0, &mut budget)
}

/// Decode `Pred` using the live `ResolvedObject`'s constructor table.
pub fn decode_pred_with_obj(obj: &ResolvedObject, val: &Value) -> Result<Pred, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_pred_inner(Some(obj), val, 0, &mut budget)
}

fn decode_pred_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    depth: usize,
    budget: &mut usize,
) -> Result<Pred, String> {
    if depth >= MAX_DECODE_DEPTH {
        return Err(format!("Pred nesting exceeded limit ({MAX_DECODE_DEPTH})"));
    }
    charge_decode_node(budget)?;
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
    let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
    let d = depth + 1;
    match (ctor_name, fields.as_slice()) {
        ("True", []) => Ok(Pred::True),
        ("False", []) => Ok(Pred::False),
        ("Eq", [a, b]) => Ok(Pred::eq(
            decode_expr_inner(obj, a, d, budget)?,
            decode_expr_inner(obj, b, d, budget)?,
        )),
        ("Ne", [a, b]) => Ok(Pred::ne(
            decode_expr_inner(obj, a, d, budget)?,
            decode_expr_inner(obj, b, d, budget)?,
        )),
        ("ULt", [a, b]) => Ok(Pred::ULt(
            decode_expr_inner(obj, a, d, budget)?.simplify(),
            decode_expr_inner(obj, b, d, budget)?.simplify(),
        )),
        ("ULe", [a, b]) => Ok(Pred::ULe(
            decode_expr_inner(obj, a, d, budget)?.simplify(),
            decode_expr_inner(obj, b, d, budget)?.simplify(),
        )),
        ("SLt", [a, b]) => Ok(Pred::SLt(
            decode_expr_inner(obj, a, d, budget)?.simplify(),
            decode_expr_inner(obj, b, d, budget)?.simplify(),
        )),
        ("SLe", [a, b]) => Ok(Pred::SLe(
            decode_expr_inner(obj, a, d, budget)?.simplify(),
            decode_expr_inner(obj, b, d, budget)?.simplify(),
        )),
        ("Aligned", [e, Value::Int(IntKind::U64, align)]) => {
            Ok(Pred::aligned(decode_expr_inner(obj, e, d, budget)?, *align))
        }
        ("Not", [p]) => Ok(Pred::Not(Box::new(decode_pred_inner(obj, p, d, budget)?))),
        ("And", [a, b]) => Ok(Pred::and(vec![
            decode_pred_inner(obj, a, d, budget)?,
            decode_pred_inner(obj, b, d, budget)?,
        ])),
        ("Or", [a, b]) => Ok(Pred::Or(vec![
            decode_pred_inner(obj, a, d, budget)?,
            decode_pred_inner(obj, b, d, budget)?,
        ])),
        ("Implies", [a, b]) => Ok(Pred::Implies(
            Box::new(decode_pred_inner(obj, a, d, budget)?),
            Box::new(decode_pred_inner(obj, b, d, budget)?),
        )),
        _ => Err(format!(
            "unknown `Pred` ctor `{ctor_name}` (#{ctor_idx}) with {} fields",
            fields.len()
        )),
    }
}

/// Decode `stdlib/logic.glam`'s `Expr` inductive type by constructor name.
pub fn decode_expr(val: &Value) -> Result<SymExpr, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_expr_inner(None, val, 0, &mut budget)
}

/// Decode `Expr` using the live `ResolvedObject`'s constructor table.
pub fn decode_expr_with_obj(obj: &ResolvedObject, val: &Value) -> Result<SymExpr, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_expr_inner(Some(obj), val, 0, &mut budget)
}

fn decode_expr_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    depth: usize,
    budget: &mut usize,
) -> Result<SymExpr, String> {
    if depth >= MAX_DECODE_DEPTH {
        return Err(format!("Expr nesting exceeded limit ({MAX_DECODE_DEPTH})"));
    }
    charge_decode_node(budget)?;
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
    let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
    let d = depth + 1;
    match (ctor_name, fields.as_slice()) {
        ("Const", [Value::Int(IntKind::U64, n)]) => Ok(SymExpr::Const(*n)),
        ("Sym", [Value::Str(s)]) => Ok(SymExpr::Sym((**s).clone())),
        ("Add", [a, b]) => Ok(SymExpr::bv_add(
            decode_expr_inner(obj, a, d, budget)?,
            decode_expr_inner(obj, b, d, budget)?,
        )),
        ("Sub", [a, b]) => Ok(SymExpr::bv_sub(
            decode_expr_inner(obj, a, d, budget)?,
            decode_expr_inner(obj, b, d, budget)?,
        )),
        ("And", [a, b]) => Ok(SymExpr::And(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("Or", [a, b]) => Ok(SymExpr::Or(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("Xor", [a, b]) => Ok(SymExpr::Xor(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("Shl", [a, b]) => Ok(SymExpr::Shl(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("LShr", [a, b]) => Ok(SymExpr::LShr(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("AShr", [a, b]) => Ok(SymExpr::AShr(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("Mul", [a, b]) => Ok(SymExpr::Mul(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )
        .simplify()),
        ("Select", [m, addr]) => Ok(SymExpr::select(
            decode_mem_inner(obj, m, d, budget)?,
            decode_expr_inner(obj, addr, d, budget)?,
        )),
        _ => Err(format!(
            "unknown `Expr` ctor `{ctor_name}` (#{ctor_idx}) with {} fields",
            fields.len()
        )),
    }
}

/// Decode `stdlib/logic.glam`'s `Mem` inductive type by constructor name.
pub fn decode_mem(val: &Value) -> Result<SymMem, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_mem_inner(None, val, 0, &mut budget)
}

/// Decode `Mem` using the live `ResolvedObject`'s constructor table.
pub fn decode_mem_with_obj(obj: &ResolvedObject, val: &Value) -> Result<SymMem, String> {
    let mut budget = MAX_DECODE_NODES;
    decode_mem_inner(Some(obj), val, 0, &mut budget)
}

fn decode_mem_inner(
    obj: Option<&ResolvedObject>,
    val: &Value,
    depth: usize,
    budget: &mut usize,
) -> Result<SymMem, String> {
    if depth >= MAX_DECODE_DEPTH {
        return Err(format!("Mem nesting exceeded limit ({MAX_DECODE_DEPTH})"));
    }
    charge_decode_node(budget)?;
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
    let ctor_name = lookup_ctor_name(obj, data_name, *ctor_idx)?;
    let d = depth + 1;
    match (ctor_name, fields.as_slice()) {
        ("InitMem", [Value::Str(s)]) => Ok(SymMem::Init((**s).clone())),
        ("Store", [m, addr, v]) => Ok(SymMem::store(
            decode_mem_inner(obj, m, d, budget)?,
            decode_expr_inner(obj, addr, d, budget)?,
            decode_expr_inner(obj, v, d, budget)?,
        )),
        _ => Err(format!(
            "unknown `Mem` ctor `{ctor_name}` (#{ctor_idx}) with {} fields",
            fields.len()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_ctor_tables_are_strictly_sorted() {
        for table in [
            CANONICAL_EXPR_CTORS,
            CANONICAL_MEM_CTORS,
            CANONICAL_PRED_CTORS,
            CANONICAL_PRED_LIST_CTORS,
            CANONICAL_VC_CTORS,
            CANONICAL_VC_LIST_CTORS,
        ] {
            assert!(
                table.windows(2).all(|w| w[0] < w[1]),
                "table not strictly sorted: {table:?}"
            );
        }
    }
}
