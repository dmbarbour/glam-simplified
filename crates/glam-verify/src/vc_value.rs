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
    Ok(decode_expr_inner(None, val, 0, &mut budget)?.simplify())
}

/// Decode `Expr` using the live `ResolvedObject`'s constructor table.
pub fn decode_expr_with_obj(obj: &ResolvedObject, val: &Value) -> Result<SymExpr, String> {
    let mut budget = MAX_DECODE_NODES;
    Ok(decode_expr_inner(Some(obj), val, 0, &mut budget)?.simplify())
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
    // `R2H-HC-05`: build raw AST bottom-up in O(N) and simplify ONCE at the Pred/top-level boundary!
    match (ctor_name, fields.as_slice()) {
        ("Const", [Value::Int(IntKind::U64, n)]) => Ok(SymExpr::Const(*n)),
        ("Sym", [Value::Str(s)]) => Ok(SymExpr::Sym((**s).clone())),
        ("Add", [a, b]) => Ok(SymExpr::Add(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Sub", [a, b]) => Ok(SymExpr::Sub(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("And", [a, b]) => Ok(SymExpr::And(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Or", [a, b]) => Ok(SymExpr::Or(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Xor", [a, b]) => Ok(SymExpr::Xor(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Shl", [a, b]) => Ok(SymExpr::Shl(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("LShr", [a, b]) => Ok(SymExpr::LShr(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("AShr", [a, b]) => Ok(SymExpr::AShr(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Mul", [a, b]) => Ok(SymExpr::Mul(
            Box::new(decode_expr_inner(obj, a, d, budget)?),
            Box::new(decode_expr_inner(obj, b, d, budget)?),
        )),
        ("Select", [m, addr]) => Ok(SymExpr::Select(
            Box::new(decode_mem_inner(obj, m, d, budget)?),
            Box::new(decode_expr_inner(obj, addr, d, budget)?),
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
    Ok(decode_mem_inner(None, val, 0, &mut budget)?.simplify())
}

/// Decode `Mem` using the live `ResolvedObject`'s constructor table.
pub fn decode_mem_with_obj(obj: &ResolvedObject, val: &Value) -> Result<SymMem, String> {
    let mut budget = MAX_DECODE_NODES;
    Ok(decode_mem_inner(Some(obj), val, 0, &mut budget)?.simplify())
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
        ("Store", [m, addr, v]) => Ok(SymMem::store_presimplified(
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

    #[test]
    fn audit_r2h_3_vc_value_and_sexpr_linear_simplify_and_shared_budget() {
        use std::sync::Arc;
        // 1. `R2H-HC-05a`: 200-deep `And` spine wrapping a 4,095-node balanced `Xor` tree MUST
        //    decode & simplify in a SINGLE O(N) pass (<< 1s)!
        let sym = |name: &str| Value::Data {
            data_name: "Expr".to_string(),
            ctor_idx: CANONICAL_EXPR_CTORS
                .iter()
                .position(|&c| c == "Sym")
                .unwrap(),
            fields: Arc::new(vec![Value::Str(Arc::new(name.to_string()))]),
        };
        let xor_idx = CANONICAL_EXPR_CTORS
            .iter()
            .position(|&c| c == "Xor")
            .unwrap();
        let and_idx = CANONICAL_EXPR_CTORS
            .iter()
            .position(|&c| c == "And")
            .unwrap();
        fn build_balanced_xor(
            depth: usize,
            idx: usize,
            xor_idx: usize,
            sym: &dyn Fn(&str) -> Value,
        ) -> Value {
            if depth == 0 {
                return sym(&format!("x{idx}"));
            }
            Value::Data {
                data_name: "Expr".to_string(),
                ctor_idx: xor_idx,
                fields: Arc::new(vec![
                    build_balanced_xor(depth - 1, idx * 2, xor_idx, sym),
                    build_balanced_xor(depth - 1, idx * 2 + 1, xor_idx, sym),
                ]),
            }
        }
        let mut cur = build_balanced_xor(11, 0, xor_idx, &sym); // 4,095 nodes, depth 11
        for i in 0..200 {
            cur = Value::Data {
                data_name: "Expr".to_string(),
                ctor_idx: and_idx,
                fields: Arc::new(vec![cur, sym(&format!("y{i}"))]),
            };
        }
        let t0 = std::time::Instant::now();
        let decoded = decode_expr(&cur).expect("R2H-HC-05a: O(N) decode must succeed");
        assert!(
            t0.elapsed().as_secs_f64() < 1.0,
            "R2H-HC-05a: single-pass simplify must finish rapidly, took {:?}",
            t0.elapsed()
        );
        assert!(matches!(decoded, SymExpr::And(_, _)));

        // 2. `R2H-HC-05b`: Multi-form `(vcs (vc ...) ...)` shares ONE cumulative `total_nodes`
        //    budget (`MAX_HOARE_PROG_NODES = 65_536`) instead of resetting per form!
        let mut many_vcs = String::from("(vcs");
        for i in 0..22_000 {
            // Each `(vc ...)` consumes 3 nodes (`Pred::Eq`, `Const`, `Const`).
            many_vcs.push_str(&format!(" (vc \"v{i}\" (goal (= 1 1)))"));
        }
        many_vcs.push(')');
        let err = crate::vc_sexpr::parse_vc_spec(&many_vcs).expect_err(
            "R2H-HC-05b: cumulative multi-form VC nodes must exceed MAX_HOARE_PROG_NODES",
        );
        assert!(
            err.contains("node limit"),
            "R2H-HC-05b: expected shared node limit error, got: {err}"
        );
    }

    #[test]
    fn audit_r3v_s4_03_04_mul_linear_form_and_hoare_ld_no_clone() {
        // 1. `R3V-S4-03`: nested `Mul(Const(3), ...)`, `Mul(Add(1, 2), ...)`, and left-nested
        //    `Mul(..., Add(1, 2))` wrapping large `Xor` and `Add` trees must simplify in O(N)
        //    without O(D * N) subtree cloning, while preserving exact Z / 2^64 Z semantics!
        let sym = |s: &str| SymExpr::Sym(s.to_string());
        fn build_xor(depth: usize, seed: usize) -> SymExpr {
            if depth == 0 {
                return SymExpr::Sym(format!("x{seed}"));
            }
            SymExpr::Xor(
                Box::new(build_xor(depth - 1, seed * 2)),
                Box::new(build_xor(depth - 1, seed * 2 + 1)),
            )
        }
        fn build_add(depth: usize, seed: usize) -> SymExpr {
            if depth == 0 {
                return SymExpr::Sym(format!("a{seed}"));
            }
            SymExpr::Add(
                Box::new(build_add(depth - 1, seed * 2)),
                Box::new(build_add(depth - 1, seed * 2 + 1)),
            )
        }
        let mut mul_const_xor = build_xor(13, 0); // 16,383 nodes
        let mut mul_add_left = build_add(11, 0); // 2,048 distinct Syms
        let mut mul_add_right = build_add(11, 0);
        for _ in 0..238 {
            mul_const_xor = SymExpr::Mul(Box::new(SymExpr::Const(3)), Box::new(mul_const_xor));
            mul_add_left = SymExpr::Mul(
                Box::new(mul_add_left),
                Box::new(SymExpr::Add(
                    Box::new(SymExpr::Const(1)),
                    Box::new(SymExpr::Const(2)),
                )),
            );
            mul_add_right = SymExpr::Mul(
                Box::new(SymExpr::Add(
                    Box::new(SymExpr::Const(1)),
                    Box::new(SymExpr::Const(2)),
                )),
                Box::new(mul_add_right),
            );
        }
        let t0 = std::time::Instant::now();
        let s_xor = mul_const_xor.simplify();
        let s_left = mul_add_left.simplify();
        let s_right = mul_add_right.simplify();
        assert!(
            t0.elapsed().as_secs_f64() < 1.5,
            "R3V-S4-03: 238-deep Mul simplification must stay fast, took {:?}",
            t0.elapsed()
        );
        assert_eq!(
            s_left, s_right,
            "R3V-S4-03: left/right Mul(3, Add) canonical parity"
        );
        let expected_k = 3u64.wrapping_pow(238);
        assert!(
            matches!(s_xor, SymExpr::Mul(ref k, _) if **k == SymExpr::Const(expected_k)),
            "R3V-S4-03: 3^238 * xor must fold to Mul(Const(3^238), xor)"
        );
        // Check even-scale 2-adic cancellation: `2^64 * (x + y) + z == z`!
        let mut even_cancel = SymExpr::Add(Box::new(sym("x")), Box::new(sym("y")));
        for _ in 0..64 {
            even_cancel = SymExpr::Mul(
                Box::new(SymExpr::Add(
                    Box::new(SymExpr::Const(1)),
                    Box::new(SymExpr::Const(1)),
                )),
                Box::new(even_cancel),
            );
        }
        let with_z = SymExpr::Add(Box::new(even_cancel), Box::new(sym("z"))).simplify();
        assert_eq!(
            with_z,
            sym("z"),
            "R3V-S4-03: 2^64 * (x + y) + z must cancel identically to z mod 2^64"
        );

        // 2. `R3V-S4-04`: `eval_hoare_prog` `"ld"` must NOT deep-clone `st.mem` on hits,
        //    AND must meter `Store` walk work against `MAX_HOARE_PROG_NODES`!
        let mut prog = String::from("(hoare-prog \"ld_fast\" (ops\n");
        // Build a 64-term `t1` and store it 6 times, then store 0 at sp+48, then load sp+48 1500 times.
        prog.push_str("  (pool t1 1)\n");
        for i in 2..=64 {
            prog.push_str(&format!("  (pool t0 {i})\n  (add t1 t1 t0)\n"));
        }
        for i in 0..6 {
            prog.push_str(&format!("  (sd t1 sp {})\n", i * 8));
        }
        prog.push_str("  (sd x0 sp 48)\n");
        for _ in 0..1_500 {
            prog.push_str("  (ld t0 sp 48)\n");
        }
        prog.push_str("))");
        let t1 = std::time::Instant::now();
        let vcs = crate::vc_sexpr::parse_vc_spec(&prog)
            .expect("R3V-S4-04a: top-store ld hits must fit comfortably within node budget");
        assert!(vcs.len() >= 7);
        assert!(
            t1.elapsed().as_secs_f64() < 1.0,
            "R3V-S4-04a: 1500 top-store ld hits must avoid st.mem.clone() and stay fast, took {:?}",
            t1.elapsed()
        );

        // Disjoint `ld` walking through 200 stores on every load MUST hit `MAX_HOARE_PROG_NODES`!
        let mut prog_scan = String::from("(hoare-prog \"ld_scan\" (ops\n");
        for i in 0..200 {
            prog_scan.push_str(&format!("  (sd x0 sp {})\n", i * 8));
        }
        for _ in 0..400 {
            prog_scan.push_str("  (ld t0 sp 0)\n");
        }
        prog_scan.push_str("))");
        let err = crate::vc_sexpr::parse_vc_spec(&prog_scan)
            .expect_err("R3V-S4-04b: deep Store-walk ld loop must be metered and capped");
        assert!(
            err.contains("node limit"),
            "R3V-S4-04b: expected node limit error, got: {err}"
        );
    }
}
