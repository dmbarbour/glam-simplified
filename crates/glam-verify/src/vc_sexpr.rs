//! Legacy `:Str`-based declarative S-expression parser for object-level `*.META.proof.*`
//! verification obligations (`VC` / `VCSet` / symbolic `hoare-prog`), keeping `glam-verify`
//! zero-dependency. (Primary path is typed `VCList` data decoded in `vc_value.rs`.)
//!
//! Supported forms (evaluated live from `<slot>.META.proof.<name> : :Str`):
//! - `(vc "name" (assume <pred> ...) (goal <pred>))`
//! - `(vcs (vc ...) ...)`
//! - `(hoare-prog "name" (align <u64>) (pre <pred> ...) (ops <op> ...) (post <pred> ...))`
//!   where `<op>` symbolically executes on a 64-bit register+stack `SymState`:
//!   - `(addi rd rs imm)` — `rd := rs + imm`
//!   - `(add rd rs1 rs2)` — `rd := rs1 + rs2`
//!   - `(sub rd rs1 rs2)` — `rd := rs1 - rs2`
//!   - `(mv rd rs)` — `rd := rs`
//!   - `(mov64 rd imm)` — `rd := imm`
//!   - `(sd rs2 rs1 off)` — `mem[rs1 + off] := rs2`
//!   - `(ld rd rs1 off)` — `rd := mem[rs1 + off]`
//!   - `(pool rd key)` — `rd := PoolAddr(key)`
//!   - `(assert-aligned rs align)` — emits alignment VC at this program point
//!   - `(assert-eq expr1 expr2)` — emits equality VC at this program point
//!   - `(assert-ne expr1 expr2)` — emits inequality VC at this program point

use std::collections::BTreeMap;

use glam_obj::sexpr::{Sexpr, parse_sexprs};

use crate::vc::{Pred, SymExpr, SymMem, VCSet, VerificationCondition};

/// Maximum recursive nesting depth in `vc_sexpr` forms, predicates, and expressions (`R3-S4-07`, unified `H2`).
const MAX_SEXPR_DEPTH: usize = crate::vc::MAX_VC_AST_DEPTH;
/// Cumulative AST node budget across symbolic state, assumptions, and emitted VCs (`R10-S4-02`, `R13-S4-03`).
const MAX_HOARE_PROG_NODES: usize = 65_536;

#[inline]
fn charge_spec_nodes(total: &mut usize, n: usize, label: &str) -> Result<(), String> {
    *total = total.saturating_add(n);
    if *total > MAX_HOARE_PROG_NODES {
        return Err(format!(
            "{label} exceeded symbolic AST node limit ({MAX_HOARE_PROG_NODES})"
        ));
    }
    Ok(())
}

/// Parse one or more declarative S-expr VCs / Hoare programs into a `VCSet`.
pub fn parse_vc_spec(src: &str) -> Result<VCSet, String> {
    let forms = parse_sexprs(src).map_err(|e| format!("vc_sexpr parse error: {e}"))?;
    if forms.is_empty() {
        return Err("empty proof obligation spec".into());
    }
    let mut set = VCSet::new();
    // `R2H-HC-05`: share ONE cumulative `total_nodes` budget across ALL forms in the spec!
    let mut total_nodes = 0usize;
    for form in &forms {
        eval_vc_form(form, &mut set, 0, &mut total_nodes)?;
    }
    Ok(set)
}

fn eval_vc_form(
    form: &Sexpr,
    out: &mut VCSet,
    depth: usize,
    total_nodes: &mut usize,
) -> Result<(), String> {
    if depth >= MAX_SEXPR_DEPTH {
        return Err(format!(
            "VC spec nesting exceeded limit ({MAX_SEXPR_DEPTH})"
        ));
    }
    let Sexpr::List(items) = form else {
        return Err("VC spec must be a list `(vc ...)` / `(vcs ...)` / `(hoare-prog ...)`".into());
    };
    let head = atom_of(items.first(), "VC form head")?;
    match head {
        "vc" => {
            let vc = parse_single_vc(&items[1..], depth + 1, total_nodes)?;
            out.push(vc);
            Ok(())
        }
        "vcs" => {
            for sub in &items[1..] {
                eval_vc_form(sub, out, depth + 1, total_nodes)?;
            }
            Ok(())
        }
        "hoare-prog" => eval_hoare_prog(&items[1..], out, depth + 1, total_nodes),
        other => Err(format!("unknown proof spec form '{other}'")),
    }
}

fn parse_single_vc(
    args: &[Sexpr],
    depth: usize,
    total_nodes: &mut usize,
) -> Result<VerificationCondition, String> {
    if args.is_empty() {
        return Err("`vc` requires a name".into());
    }
    let name = str_or_atom(&args[0], "vc name")?;
    let mut assumptions = Vec::new();
    let mut goal: Option<Pred> = None;
    let label = format!("vc '{name}'");
    for item in &args[1..] {
        let Sexpr::List(parts) = item else {
            return Err("`vc` body expects `(assume ...)` and `(goal ...)`".into());
        };
        match atom_of(parts.first(), "vc clause")? {
            "assume" => {
                for p in &parts[1..] {
                    assumptions.push(parse_pred(p, None, depth + 1, total_nodes, &label)?);
                }
            }
            "goal" => {
                if parts.len() != 2 {
                    return Err("`goal` expects exactly 1 predicate".into());
                }
                if goal.is_some() {
                    return Err(format!("duplicate `(goal ...)` clause in vc '{name}'"));
                }
                goal = Some(parse_pred(&parts[1], None, depth + 1, total_nodes, &label)?);
            }
            other => return Err(format!("unknown `vc` clause '{other}'")),
        }
    }
    let goal = goal.ok_or_else(|| format!("vc '{name}' missing `(goal ...)`"))?;
    Ok(VerificationCondition::new(name, assumptions, goal))
}

/// Symbolic machine state for declarative `(hoare-prog ...)` execution:
/// RV64I registers live in `0..=31` (`0`/`zero` is hardwired `0`), and x86-64 registers live
/// in `32..=47` (`rsp=36`, disjoint from RV64 `sp=2` and x86 `rdx=34`).
/// Memory uses McCarthy functional `SymMem` (`Store`/`Select`) for sound aliasing semantics.
struct ProgState {
    regs: BTreeMap<u8, (SymExpr, usize)>,
    mem: SymMem,
}

impl ProgState {
    fn new() -> Self {
        Self {
            regs: BTreeMap::new(),
            mem: SymMem::Init("mem".into()),
        }
    }

    /// Charge the cached node weight BEFORE cloning `regs[r]` (`R13-S4-03`, `R14-S4-02`).
    fn get_reg_metered(
        &self,
        r: u8,
        total_nodes: &mut usize,
        label: &str,
    ) -> Result<SymExpr, String> {
        if r == 0 {
            charge_spec_nodes(total_nodes, 1, label)?;
            return Ok(SymExpr::Const(0));
        }
        if let Some((e, cost)) = self.regs.get(&r) {
            charge_spec_nodes(total_nodes, *cost, label)?;
            Ok(e.clone())
        } else {
            charge_spec_nodes(total_nodes, 1, label)?;
            Ok(SymExpr::InitReg(r))
        }
    }

    fn set_reg(&mut self, r: u8, v: SymExpr, cost: usize) {
        if r == 0 {
            return;
        }
        self.regs.insert(r, (v, cost.max(1)));
    }
}

fn eval_hoare_prog(
    args: &[Sexpr],
    out: &mut VCSet,
    depth: usize,
    total_nodes: &mut usize,
) -> Result<(), String> {
    if depth >= MAX_SEXPR_DEPTH {
        return Err(format!(
            "VC spec nesting exceeded limit ({MAX_SEXPR_DEPTH})"
        ));
    }
    if args.is_empty() {
        return Err("`hoare-prog` requires a name".into());
    }
    let prog_name = str_or_atom(&args[0], "hoare-prog name")?;
    let mut used_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    {
        let mut sstack: Vec<&Sexpr> = args.iter().collect();
        while let Some(node) = sstack.pop() {
            match node {
                Sexpr::Atom(a) | Sexpr::Str(a) => {
                    used_names.insert(a.clone());
                }
                Sexpr::Bytes(_) => {}
                Sexpr::List(items) => sstack.extend(items.iter()),
            }
        }
    }
    let mut assumptions = Vec::new();
    let mut ops_list: Vec<&Sexpr> = Vec::new();
    let mut post_list: Vec<&Sexpr> = Vec::new();

    let mut assumptions_nodes: usize = 0;
    let label = format!("hoare-prog '{prog_name}'");

    for clause in &args[1..] {
        let Sexpr::List(parts) = clause else {
            return Err("`hoare-prog` clause must be a list".into());
        };
        match atom_of(parts.first(), "hoare-prog clause")? {
            "align" => {
                if parts.len() != 2 {
                    return Err("`align` expects 1 u64".into());
                }
                let a = parse_u64_sexpr(&parts[1])?;
                // Automatically emit an ABI power-of-two / >=16 check if caller passes `align`!
                let valid = a >= 16 && a.is_power_of_two();
                out.push(VerificationCondition::new(
                    format!("{prog_name}::abi_align_valid"),
                    vec![],
                    if valid { Pred::True } else { Pred::False },
                ));
                // Default entry SP alignment assumption (reg 2 = RV64 sp / reg 36 = x86 rsp, disjoint from rdx=34).
                let p1 = Pred::aligned(SymExpr::InitReg(2), a);
                let p2 = Pred::aligned(SymExpr::InitReg(36), a);
                assumptions_nodes = assumptions_nodes.saturating_add(4);
                charge_spec_nodes(total_nodes, 4, &label)?;
                assumptions.push(p1);
                assumptions.push(p2);
            }
            "pre" => {
                for p in &parts[1..] {
                    let pred = parse_pred(p, None, depth + 1, total_nodes, &label)?;
                    let pn = crate::vc::pred_node_count_capped(&pred, MAX_HOARE_PROG_NODES);
                    assumptions_nodes = assumptions_nodes.saturating_add(pn);
                    assumptions.push(pred);
                }
            }
            "ops" => {
                ops_list.extend(&parts[1..]);
            }
            "post" => {
                post_list.extend(&parts[1..]);
            }
            other => return Err(format!("unknown `hoare-prog` clause '{other}'")),
        }
    }

    let mut st = ProgState::new();
    let mut assert_idx = 0usize;
    let mut ld_seq = 0usize;
    for op in ops_list {
        let Sexpr::List(parts) = op else {
            return Err("`ops` item must be a list".into());
        };
        let mnem = atom_of(parts.first(), "op mnemonic")?;
        match mnem {
            "addi" => {
                expect_arity(mnem, parts, 3)?;
                let rd = parse_reg(&parts[1])?;
                let rs = parse_reg(&parts[2])?;
                let imm = parse_i64_sexpr(&parts[3])?;
                let base = st.get_reg_metered(rs, total_nodes, &label)?;
                let val = if imm >= 0 {
                    SymExpr::bv_add(base, SymExpr::Const(imm as u64))
                } else {
                    SymExpr::bv_sub(base, SymExpr::Const(imm.unsigned_abs()))
                };
                let cost = crate::vc::expr_node_count_capped(&val, MAX_HOARE_PROG_NODES);
                charge_spec_nodes(total_nodes, cost, &label)?;
                st.set_reg(rd, val, cost);
            }
            "add" => {
                expect_arity(mnem, parts, 3)?;
                let rd = parse_reg(&parts[1])?;
                let rs1 = parse_reg(&parts[2])?;
                let rs2 = parse_reg(&parts[3])?;
                let lhs = st.get_reg_metered(rs1, total_nodes, &label)?;
                let rhs = st.get_reg_metered(rs2, total_nodes, &label)?;
                let v = SymExpr::bv_add(lhs, rhs);
                let cost = crate::vc::expr_node_count_capped(&v, MAX_HOARE_PROG_NODES);
                charge_spec_nodes(total_nodes, cost, &label)?;
                st.set_reg(rd, v, cost);
            }
            "sub" => {
                expect_arity(mnem, parts, 3)?;
                let rd = parse_reg(&parts[1])?;
                let rs1 = parse_reg(&parts[2])?;
                let rs2 = parse_reg(&parts[3])?;
                let lhs = st.get_reg_metered(rs1, total_nodes, &label)?;
                let rhs = st.get_reg_metered(rs2, total_nodes, &label)?;
                let v = SymExpr::bv_sub(lhs, rhs);
                let cost = crate::vc::expr_node_count_capped(&v, MAX_HOARE_PROG_NODES);
                charge_spec_nodes(total_nodes, cost, &label)?;
                st.set_reg(rd, v, cost);
            }
            "mv" => {
                expect_arity(mnem, parts, 2)?;
                let rd = parse_reg(&parts[1])?;
                let rs = parse_reg(&parts[2])?;
                let v = st.get_reg_metered(rs, total_nodes, &label)?;
                let cost = crate::vc::expr_node_count_capped(&v, MAX_HOARE_PROG_NODES);
                st.set_reg(rd, v, cost);
            }
            "mov64" => {
                expect_arity(mnem, parts, 2)?;
                let rd = parse_reg(&parts[1])?;
                let imm = parse_u64_sexpr(&parts[2])?;
                charge_spec_nodes(total_nodes, 1, &label)?;
                st.set_reg(rd, SymExpr::Const(imm), 1);
            }
            "pool" => {
                expect_arity(mnem, parts, 2)?;
                let rd = parse_reg(&parts[1])?;
                let key = parse_u64_sexpr(&parts[2])?;
                charge_spec_nodes(total_nodes, 1, &label)?;
                st.set_reg(rd, SymExpr::PoolAddr(key), 1);
            }
            "sd" | "store64" => {
                expect_arity(mnem, parts, 3)?;
                let rs_val = parse_reg(&parts[1])?;
                let rs_base = parse_reg(&parts[2])?;
                let off = parse_i64_sexpr(&parts[3])?;
                let base = st.get_reg_metered(rs_base, total_nodes, &label)?;
                let addr = add_signed(base, off);
                assert_idx += 1;
                let align_pred = Pred::aligned(addr.clone(), 8);
                let vc_nodes = assumptions_nodes.saturating_add(crate::vc::pred_node_count_capped(
                    &align_pred,
                    MAX_HOARE_PROG_NODES,
                ));
                charge_spec_nodes(total_nodes, vc_nodes, &label)?;
                out.push(VerificationCondition::new(
                    format!("{prog_name}::sd_{assert_idx}_align8"),
                    assumptions.clone(),
                    align_pred,
                ));
                let val = st.get_reg_metered(rs_val, total_nodes, &label)?;
                st.mem = SymMem::store_presimplified(st.mem, addr, val);
                charge_spec_nodes(
                    total_nodes,
                    crate::vc::mem_node_count_capped(&st.mem, MAX_HOARE_PROG_NODES),
                    &label,
                )?;
            }
            "ld" | "load64" => {
                expect_arity(mnem, parts, 3)?;
                let rd = parse_reg(&parts[1])?;
                let rs_base = parse_reg(&parts[2])?;
                let off = parse_i64_sexpr(&parts[3])?;
                let base = st.get_reg_metered(rs_base, total_nodes, &label)?;
                let addr = add_signed(base, off);
                assert_idx += 1;
                let align_pred = Pred::aligned(addr.clone(), 8);
                let vc_nodes = assumptions_nodes.saturating_add(crate::vc::pred_node_count_capped(
                    &align_pred,
                    MAX_HOARE_PROG_NODES,
                ));
                charge_spec_nodes(total_nodes, vc_nodes, &label)?;
                out.push(VerificationCondition::new(
                    format!("{prog_name}::ld_{assert_idx}_align8"),
                    assumptions.clone(),
                    align_pred,
                ));
                let (loaded, walk_work) = SymExpr::select_ref_presimplified(&st.mem, &addr);
                charge_spec_nodes(total_nodes, walk_work, &label)?;
                // Bind unresolved `Select(Store(..), ..)` and pointer-chasing `Select(Init(..), ..)`
                // to a fresh symbolic `Param` + exact equality assumption (`R10-S4-02`, `R11-S4-03`)!
                let (reg_val, reg_cost) = if crate::vc::needs_load_binding(&loaded) {
                    let pname = loop {
                        ld_seq += 1;
                        let cand = format!("__ld#{ld_seq}");
                        if used_names.insert(cand.clone()) {
                            break cand;
                        }
                    };
                    let eq_pred = Pred::Eq(SymExpr::Param(pname.clone()), loaded);
                    let pn = crate::vc::pred_node_count_capped(&eq_pred, MAX_HOARE_PROG_NODES);
                    assumptions_nodes = assumptions_nodes.saturating_add(pn);
                    charge_spec_nodes(total_nodes, pn, &label)?;
                    assumptions.push(eq_pred);
                    (SymExpr::Param(pname), 1)
                } else {
                    let c = crate::vc::expr_node_count_capped(&loaded, MAX_HOARE_PROG_NODES);
                    charge_spec_nodes(total_nodes, c, &label)?;
                    (loaded, c)
                };
                st.set_reg(rd, reg_val, reg_cost);
            }
            "assert-aligned" => {
                expect_arity(mnem, parts, 2)?;
                let rs = parse_reg(&parts[1])?;
                let a = parse_u64_sexpr(&parts[2])?;
                assert_idx += 1;
                let reg_e = st.get_reg_metered(rs, total_nodes, &label)?;
                let pred = Pred::aligned(reg_e, a);
                charge_spec_nodes(total_nodes, assumptions_nodes, &label)?;
                out.push(VerificationCondition::new(
                    format!("{prog_name}::assert_{assert_idx}_aligned"),
                    assumptions.clone(),
                    pred,
                ));
            }
            "assert-eq" => {
                expect_arity(mnem, parts, 2)?;
                let lhs = parse_expr(&parts[1], Some(&st), depth + 1, total_nodes, &label)?;
                let rhs = parse_expr(&parts[2], Some(&st), depth + 1, total_nodes, &label)?;
                assert_idx += 1;
                let pred = Pred::eq(lhs, rhs);
                charge_spec_nodes(total_nodes, assumptions_nodes, &label)?;
                out.push(VerificationCondition::new(
                    format!("{prog_name}::assert_{assert_idx}_eq"),
                    assumptions.clone(),
                    pred,
                ));
            }
            "assert-ne" => {
                expect_arity(mnem, parts, 2)?;
                let lhs = parse_expr(&parts[1], Some(&st), depth + 1, total_nodes, &label)?;
                let rhs = parse_expr(&parts[2], Some(&st), depth + 1, total_nodes, &label)?;
                assert_idx += 1;
                let pred = Pred::ne(lhs, rhs);
                charge_spec_nodes(total_nodes, assumptions_nodes, &label)?;
                out.push(VerificationCondition::new(
                    format!("{prog_name}::assert_{assert_idx}_ne"),
                    assumptions.clone(),
                    pred,
                ));
            }
            other => return Err(format!("unknown symbolic op '{other}'")),
        }
    }

    for (idx, p) in post_list.iter().enumerate() {
        let pred = parse_pred(p, Some(&st), depth + 1, total_nodes, &label)?;
        charge_spec_nodes(total_nodes, assumptions_nodes, &label)?;
        out.push(VerificationCondition::new(
            format!("{prog_name}::post_{idx}"),
            assumptions.clone(),
            pred,
        ));
    }
    Ok(())
}

fn parse_pred(
    s: &Sexpr,
    st: Option<&ProgState>,
    depth: usize,
    total_nodes: &mut usize,
    label: &str,
) -> Result<Pred, String> {
    if depth >= MAX_SEXPR_DEPTH {
        return Err(format!(
            "VC predicate nesting exceeded limit ({MAX_SEXPR_DEPTH})"
        ));
    }
    charge_spec_nodes(total_nodes, 1, label)?;
    match s {
        Sexpr::Atom(a) if a == "true" => Ok(Pred::True),
        Sexpr::Atom(a) if a == "false" => Ok(Pred::False),
        Sexpr::List(parts) => match atom_of(parts.first(), "pred")? {
            "=" | "eq" => {
                expect_arity("=", parts, 2)?;
                Ok(Pred::eq(
                    parse_expr(&parts[1], st, depth + 1, total_nodes, label)?,
                    parse_expr(&parts[2], st, depth + 1, total_nodes, label)?,
                ))
            }
            "!=" | "ne" => {
                expect_arity("!=", parts, 2)?;
                Ok(Pred::ne(
                    parse_expr(&parts[1], st, depth + 1, total_nodes, label)?,
                    parse_expr(&parts[2], st, depth + 1, total_nodes, label)?,
                ))
            }
            "aligned" => {
                expect_arity("aligned", parts, 2)?;
                Ok(Pred::aligned(
                    parse_expr(&parts[1], st, depth + 1, total_nodes, label)?,
                    parse_u64_sexpr(&parts[2])?,
                ))
            }
            "and" => {
                let mut subs = Vec::with_capacity(parts.len() - 1);
                for p in &parts[1..] {
                    subs.push(parse_pred(p, st, depth + 1, total_nodes, label)?);
                }
                Ok(Pred::And(subs))
            }
            other => Err(format!("unknown predicate '{other}'")),
        },
        _ => Err("expected predicate S-expression".into()),
    }
}

fn parse_expr(
    s: &Sexpr,
    st: Option<&ProgState>,
    depth: usize,
    total_nodes: &mut usize,
    label: &str,
) -> Result<SymExpr, String> {
    if depth >= MAX_SEXPR_DEPTH {
        return Err(format!(
            "VC expression nesting exceeded limit ({MAX_SEXPR_DEPTH})"
        ));
    }
    match s {
        Sexpr::Atom(a) => {
            if let Ok(v) = parse_u64_str(a) {
                charge_spec_nodes(total_nodes, 1, label)?;
                return Ok(SymExpr::Const(v));
            }
            // Symbolic register names: `cur.<reg>` reads current `ProgState`, `init.<reg>` reads entry!
            // RV64I `x0`/`zero` is hardwired to `Const(0)` everywhere (`R2-S4-Low1`).
            if let Some(rname) = a.strip_prefix("cur.") {
                let r = parse_reg_name(rname)?;
                return match st {
                    Some(s) => s.get_reg_metered(r, total_nodes, label),
                    None => {
                        charge_spec_nodes(total_nodes, 1, label)?;
                        Ok(if r == 0 {
                            SymExpr::Const(0)
                        } else {
                            SymExpr::InitReg(r)
                        })
                    }
                };
            }
            if let Some(rname) = a.strip_prefix("init.") {
                let r = parse_reg_name(rname)?;
                charge_spec_nodes(total_nodes, 1, label)?;
                return Ok(if r == 0 {
                    SymExpr::Const(0)
                } else {
                    SymExpr::InitReg(r)
                });
            }
            if let Ok(r) = parse_reg_name(a) {
                return match st {
                    Some(s) => s.get_reg_metered(r, total_nodes, label),
                    None => {
                        charge_spec_nodes(total_nodes, 1, label)?;
                        Ok(if r == 0 {
                            SymExpr::Const(0)
                        } else {
                            SymExpr::InitReg(r)
                        })
                    }
                };
            }
            charge_spec_nodes(total_nodes, 1, label)?;
            Ok(SymExpr::Param(a.clone()))
        }
        Sexpr::List(parts) => match atom_of(parts.first(), "sym expr")? {
            "init" | "reg" => {
                expect_arity("reg", parts, 1)?;
                let r = parse_reg(&parts[1])?;
                charge_spec_nodes(total_nodes, 1, label)?;
                Ok(if r == 0 {
                    SymExpr::Const(0)
                } else {
                    SymExpr::InitReg(r)
                })
            }
            "cur" => {
                expect_arity("cur", parts, 1)?;
                let r = parse_reg(&parts[1])?;
                match st {
                    Some(s) => s.get_reg_metered(r, total_nodes, label),
                    None => {
                        charge_spec_nodes(total_nodes, 1, label)?;
                        Ok(if r == 0 {
                            SymExpr::Const(0)
                        } else {
                            SymExpr::InitReg(r)
                        })
                    }
                }
            }
            "param" => {
                expect_arity("param", parts, 1)?;
                charge_spec_nodes(total_nodes, 1, label)?;
                Ok(SymExpr::Param(str_or_atom(&parts[1], "param")?))
            }
            "pool" => {
                expect_arity("pool", parts, 1)?;
                charge_spec_nodes(total_nodes, 1, label)?;
                Ok(SymExpr::PoolAddr(parse_u64_sexpr(&parts[1])?))
            }
            "+" => {
                expect_arity("+", parts, 2)?;
                charge_spec_nodes(total_nodes, 1, label)?;
                Ok(SymExpr::Add(
                    Box::new(parse_expr(&parts[1], st, depth + 1, total_nodes, label)?),
                    Box::new(parse_expr(&parts[2], st, depth + 1, total_nodes, label)?),
                ))
            }
            "-" => {
                expect_arity("-", parts, 2)?;
                charge_spec_nodes(total_nodes, 1, label)?;
                Ok(SymExpr::Sub(
                    Box::new(parse_expr(&parts[1], st, depth + 1, total_nodes, label)?),
                    Box::new(parse_expr(&parts[2], st, depth + 1, total_nodes, label)?),
                ))
            }
            other => Err(format!("unknown symbolic expr '{other}'")),
        },
        _ => Err("expected symbolic expression".into()),
    }
}

fn add_signed(base: SymExpr, off: i64) -> SymExpr {
    if off >= 0 {
        SymExpr::bv_add(base, SymExpr::Const(off as u64))
    } else {
        SymExpr::bv_sub(base, SymExpr::Const(off.unsigned_abs()))
    }
}

fn parse_reg(s: &Sexpr) -> Result<u8, String> {
    let a = atom_of(Some(s), "register")?;
    parse_reg_name(a)
}

/// Supports numeric registers (`0..31`), RV64I ABI names (`ra`, `sp`, `s0`, `a0`, `a1`, `t0`),
/// and x86-64 ABI names (`rax`, `rcx`, `rdx`, `rbx`, `rsp`, `rbp`, `rsi`, `rdi`, `r8`..`r15`).
fn parse_reg_name(a: &str) -> Result<u8, String> {
    if let Ok(n) = a.parse::<u8>() {
        return Ok(n);
    }
    match a {
        // RV64I ABI
        "zero" | "x0" => Ok(0),
        "ra" | "x1" => Ok(1),
        "sp" | "x2" => Ok(2),
        "t0" | "x5" => Ok(5),
        "t1" | "x6" => Ok(6),
        "s0" | "fp" | "x8" => Ok(8),
        "s1" | "x9" => Ok(9),
        "a0" | "x10" => Ok(10),
        "a1" | "x11" => Ok(11),
        "a2" | "x12" => Ok(12),
        "a7" | "x17" => Ok(17),
        // x86-64 ABI (mapped cleanly into 32..47, completely disjoint from RV64 0..31!)
        "rax" => Ok(32),
        "rcx" => Ok(33),
        "rdx" => Ok(34),
        "rbx" => Ok(35),
        "rsp" => Ok(36),
        "rbp" => Ok(37),
        "rsi" => Ok(38),
        "rdi" => Ok(39),
        "r8" => Ok(40),
        "r9" => Ok(41),
        "r10" => Ok(42),
        "r11" => Ok(43),
        "r12" => Ok(44),
        "r13" => Ok(45),
        "r14" => Ok(46),
        "r15" => Ok(47),
        _ => Err(format!("unknown register '{a}'")),
    }
}

fn atom_of<'a>(s: Option<&'a Sexpr>, what: &str) -> Result<&'a str, String> {
    match s {
        Some(Sexpr::Atom(a)) => Ok(a.as_str()),
        _ => Err(format!("expected symbol for {what}")),
    }
}

fn str_or_atom(s: &Sexpr, what: &str) -> Result<String, String> {
    match s {
        Sexpr::Atom(a) | Sexpr::Str(a) => Ok(a.clone()),
        _ => Err(format!("expected string/symbol for {what}")),
    }
}

fn expect_arity(name: &str, parts: &[Sexpr], args: usize) -> Result<(), String> {
    if parts.len() != args + 1 {
        return Err(format!(
            "`{name}` expects {args} args, got {}",
            parts.len() - 1
        ));
    }
    Ok(())
}

fn parse_u64_str(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
    }
    .map_err(|_| format!("invalid u64 '{s}'"))
}

fn parse_u64_sexpr(s: &Sexpr) -> Result<u64, String> {
    parse_u64_str(atom_of(Some(s), "u64")?)
}

fn parse_i64_sexpr(s: &Sexpr) -> Result<i64, String> {
    let a = atom_of(Some(s), "i64")?;
    a.parse::<i64>().map_err(|_| format!("invalid i64 '{a}'"))
}
