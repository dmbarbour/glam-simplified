//! Independent Lean 4.37.1 verification & erased dependent-type export (`Workstream B2`).
//!
//! Honors `glam`'s **Absolute Control / Don't Trust One TCB** principle by translating:
//! 1. Symbolic `QF_ABV` Hoare `VerificationCondition`s (`SymExpr`/`SymMem`/`Pred`) into
//!    standalone, zero-dependency (no Mathlib) Lean 4.37.1 theorems discharged by Lean's
//!    kernel-checked `bv_decide` / `grind` / `rfl` tactics with `#print axioms` verification.
//! 2. The pure erased dependent-type fragment of a `ResolvedObject` (`DataDecl`, `StructDecl`,
//!    canonical desugared record inductives, `Abstract` interface slots, and `Term` definitions /
//!    `Prop` theorems using `Eq`, `Refl`, `PrimOp`, and proved `Glam.*` Abelian/exact builtins)
//!    into standalone Lean 4.37.1 declarations.
//!
//! **Explicit Substructurality Boundary:** Lean 4 checks dependent types, definitional equality,
//! inductive positivity, and propositional proofs, while QTT `{0, 1, ω}`, `:linear`/`:unique`
//! resource modes, and structural `&T` borrow non-escape are checked by `glam-kernel` (whose
//! metatheory is independently machine-checked in `formal/lean/GlamKernel/`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use glam_hash::GoalHash;
#[cfg(test)]
use glam_kernel::IntKind;
use glam_kernel::{
    BuiltinId, CtorDecl, DEFAULT_WHNF_FUEL, Env, GlobalKey, MAX_SUBST_NODES, PrimOp, Sort, Term,
    Usage, WrapArithOp, infer_with_locals, is_copyable_type_with_locals, whnf,
};
use glam_obj::abelian::proof_builtin_decl;
use glam_obj::infer::{
    IndGroupItem, canonical_record_inductive_spec, parse_canonical_record_data_name,
    partition_inductives_by_scc, try_subst_params,
};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::vc::{Pred, SymExpr, SymMem, VCSet, VerificationCondition};

/// Pinned Lean 4 toolchain matching `formal/lean/lean-toolchain`.
pub const LEAN_TOOLCHAIN_VERSION: &str = "leanprover/lean4:v4.37.1";

const MAX_TERM_EXPORT_DEPTH: usize = 128;
const EXPORT_WHNF_FUEL: usize = DEFAULT_WHNF_FUEL;

#[inline]
fn borrow_wrap(wt: Term) -> Term {
    if matches!(wt, Term::BorrowTy(_)) {
        wt
    } else {
        Term::borrow_ty(wt)
    }
}

/// Configuration for exporting a `VCSet` to standalone Lean 4.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanExportConfig {
    /// Human label included in the exported module header comment.
    pub module_name: String,
    /// Emit `#print axioms <theorem>` lines at the bottom of the exported Lean file.
    pub emit_print_axioms: bool,
}

impl Default for LeanExportConfig {
    fn default() -> Self {
        Self {
            module_name: "HoareVCs".into(),
            emit_print_axioms: true,
        }
    }
}

/// Metadata for a single exported Hoare VC theorem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedLeanVc {
    pub theorem_name: String,
    pub vc_name: String,
    pub goal_hash: GoalHash,
    pub uses_memory: bool,
}

/// Result of exporting a `VCSet` to a standalone Lean 4 file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanVcExport {
    pub lean_source: String,
    pub theorems: Vec<ExportedLeanVc>,
}

/// Result of exporting the pure erased dependent-type fragment of a `ResolvedObject`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanObjectExport {
    pub lean_source: String,
    pub exported_data: Vec<String>,
    pub exported_structs: Vec<String>,
    pub exported_abstracts: Vec<String>,
    pub exported_terms: Vec<String>,
    pub skipped_slots: Vec<(String, String)>,
}

/// Complete multi-file Lean 4 verification package emitted by `glam verify --export-lean`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeanExportPackage {
    pub toolchain: String,
    pub hoare_vcs: LeanVcExport,
    pub object_terms: LeanObjectExport,
    pub readme: String,
}

/// Injective, collision-free ASCII identifier encoder for Lean 4.
///
/// Always pair with a lowercase ASCII prefix (`sym_`, `param_`, `mem_`, `vc_`, `slot_`, `rec_`, `c_`)
/// so the resulting identifier is valid Lean 4 syntax, never collides with keywords or `.rec`,
/// and satisfies `lean_escape_ident(a) == lean_escape_ident(b) <=> a == b`.
pub fn lean_escape_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() {
            out.push(b as char);
        } else {
            let _ = write!(out, "_{b:02x}_");
        }
    }
    out
}

/// Sanitize arbitrary text for single-line Lean `-- ...` comments (prevents newline / block-comment breakout).
pub fn sanitize_lean_comment(raw: &str) -> String {
    raw.replace(['\r', '\n'], " ")
        .replace("/-", "/ -")
        .replace("-/", "- /")
}

/// Escape a Rust `&str` as a valid Lean 4 string literal `"..."`.
fn lean_string_lit(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// =============================================================================
// Part 1: Iterative `O(1)`-Stack Hoare / `QF_ABV` VC -> Lean 4.37.1 Export
// =============================================================================

fn collect_vc_vars_iter(
    preds: &[Pred],
    goal: &Pred,
    bv_vars: &mut BTreeSet<String>,
    mem_vars: &mut BTreeSet<String>,
) {
    enum Item<'a> {
        P(&'a Pred),
        E(&'a SymExpr),
        M(&'a SymMem),
    }
    let mut stack: Vec<Item<'_>> = Vec::with_capacity(preds.len() + 1);
    stack.push(Item::P(goal));
    for p in preds {
        stack.push(Item::P(p));
    }
    while let Some(it) = stack.pop() {
        match it {
            Item::P(p) => match p {
                Pred::True | Pred::False => {}
                Pred::Eq(a, b)
                | Pred::Ne(a, b)
                | Pred::ULt(a, b)
                | Pred::ULe(a, b)
                | Pred::SLt(a, b)
                | Pred::SLe(a, b) => {
                    stack.push(Item::E(a));
                    stack.push(Item::E(b));
                }
                Pred::Aligned(e, _) => stack.push(Item::E(e)),
                Pred::Not(sub) => stack.push(Item::P(sub)),
                Pred::Implies(a, b) => {
                    stack.push(Item::P(a));
                    stack.push(Item::P(b));
                }
                Pred::And(ps) | Pred::Or(ps) => {
                    for sub in ps {
                        stack.push(Item::P(sub));
                    }
                }
            },
            Item::E(e) => match e {
                SymExpr::Const(_) => {}
                SymExpr::InitReg(r) => {
                    bv_vars.insert(format!("init_x{r}"));
                }
                SymExpr::Param(p) => {
                    bv_vars.insert(format!("param_{}", lean_escape_ident(p)));
                }
                SymExpr::PoolAddr(k) => {
                    bv_vars.insert(format!("pool_{k}"));
                }
                SymExpr::Sym(s) => {
                    bv_vars.insert(format!("sym_{}", lean_escape_ident(s)));
                }
                SymExpr::Add(a, b)
                | SymExpr::Sub(a, b)
                | SymExpr::Mul(a, b)
                | SymExpr::And(a, b)
                | SymExpr::Or(a, b)
                | SymExpr::Xor(a, b)
                | SymExpr::Shl(a, b)
                | SymExpr::LShr(a, b)
                | SymExpr::AShr(a, b) => {
                    stack.push(Item::E(a));
                    stack.push(Item::E(b));
                }
                SymExpr::Select(m, a) => {
                    stack.push(Item::M(m));
                    stack.push(Item::E(a));
                }
            },
            Item::M(m) => match m {
                SymMem::Init(s) => {
                    mem_vars.insert(format!("mem_{}", lean_escape_ident(s)));
                }
                SymMem::Store(inner, a, v) => {
                    stack.push(Item::M(inner));
                    stack.push(Item::E(a));
                    stack.push(Item::E(v));
                }
            },
        }
    }
}

enum VcFmtTask<'a> {
    EvalPred(&'a Pred),
    EvalExpr(&'a SymExpr),
    EvalMem(&'a SymMem),
    BinInfix(&'static str),
    BinPrefix(&'static str),
    BinCmpBool(&'static str),
    Not,
    Aligned(u64),
    Select,
    Store,
    JoinPred(&'static str, usize),
}

fn format_pred_lean_iter(root: &Pred) -> String {
    let mut tasks: Vec<VcFmtTask<'_>> = vec![VcFmtTask::EvalPred(root)];
    let mut vals: Vec<String> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            VcFmtTask::EvalPred(p) => match p {
                Pred::True => vals.push("True".into()),
                Pred::False => vals.push("False".into()),
                Pred::Eq(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("="));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::Ne(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("≠"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::ULt(a, b) => {
                    tasks.push(VcFmtTask::BinCmpBool("BitVec.ult"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::ULe(a, b) => {
                    tasks.push(VcFmtTask::BinCmpBool("BitVec.ule"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::SLt(a, b) => {
                    tasks.push(VcFmtTask::BinCmpBool("BitVec.slt"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::SLe(a, b) => {
                    tasks.push(VcFmtTask::BinCmpBool("BitVec.sle"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                Pred::Aligned(e, align) => {
                    if *align == 0 {
                        vals.push("False".into());
                    } else if *align == 1 {
                        vals.push("True".into());
                    } else {
                        tasks.push(VcFmtTask::Aligned(*align));
                        tasks.push(VcFmtTask::EvalExpr(e));
                    }
                }
                Pred::Not(sub) => {
                    tasks.push(VcFmtTask::Not);
                    tasks.push(VcFmtTask::EvalPred(sub));
                }
                Pred::Implies(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("→"));
                    tasks.push(VcFmtTask::EvalPred(b));
                    tasks.push(VcFmtTask::EvalPred(a));
                }
                Pred::And(ps) => {
                    if ps.is_empty() {
                        vals.push("True".into());
                    } else if ps.len() == 1 {
                        tasks.push(VcFmtTask::EvalPred(&ps[0]));
                    } else {
                        tasks.push(VcFmtTask::JoinPred(" ∧ ", ps.len()));
                        for sub in ps.iter().rev() {
                            tasks.push(VcFmtTask::EvalPred(sub));
                        }
                    }
                }
                Pred::Or(ps) => {
                    if ps.is_empty() {
                        vals.push("False".into());
                    } else if ps.len() == 1 {
                        tasks.push(VcFmtTask::EvalPred(&ps[0]));
                    } else {
                        tasks.push(VcFmtTask::JoinPred(" ∨ ", ps.len()));
                        for sub in ps.iter().rev() {
                            tasks.push(VcFmtTask::EvalPred(sub));
                        }
                    }
                }
            },
            VcFmtTask::EvalExpr(e) => match e {
                SymExpr::Const(v) => vals.push(format!("{v}#64")),
                SymExpr::InitReg(r) => vals.push(format!("init_x{r}")),
                SymExpr::Param(p) => vals.push(format!("param_{}", lean_escape_ident(p))),
                SymExpr::PoolAddr(k) => vals.push(format!("pool_{k}")),
                SymExpr::Sym(s) => vals.push(format!("sym_{}", lean_escape_ident(s))),
                SymExpr::Add(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("+"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Sub(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("-"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Mul(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("*"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::And(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("&&&"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Or(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("|||"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Xor(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("^^^"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Shl(a, b) => {
                    tasks.push(VcFmtTask::BinInfix("<<<"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::LShr(a, b) => {
                    tasks.push(VcFmtTask::BinInfix(">>>"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::AShr(a, b) => {
                    tasks.push(VcFmtTask::BinPrefix("BitVec.sshiftRight'"));
                    tasks.push(VcFmtTask::EvalExpr(b));
                    tasks.push(VcFmtTask::EvalExpr(a));
                }
                SymExpr::Select(m, a) => {
                    tasks.push(VcFmtTask::Select);
                    tasks.push(VcFmtTask::EvalExpr(a));
                    tasks.push(VcFmtTask::EvalMem(m));
                }
            },
            VcFmtTask::EvalMem(m) => match m {
                SymMem::Init(s) => vals.push(format!("mem_{}", lean_escape_ident(s))),
                SymMem::Store(inner, a, v) => {
                    tasks.push(VcFmtTask::Store);
                    tasks.push(VcFmtTask::EvalExpr(v));
                    tasks.push(VcFmtTask::EvalExpr(a));
                    tasks.push(VcFmtTask::EvalMem(inner));
                }
            },
            VcFmtTask::BinInfix(op) => {
                let rhs = vals.pop().unwrap();
                let lhs = vals.pop().unwrap();
                vals.push(format!("({lhs} {op} {rhs})"));
            }
            VcFmtTask::BinPrefix(func) => {
                let rhs = vals.pop().unwrap();
                let lhs = vals.pop().unwrap();
                vals.push(format!("({func} {lhs} {rhs})"));
            }
            VcFmtTask::BinCmpBool(func) => {
                let rhs = vals.pop().unwrap();
                let lhs = vals.pop().unwrap();
                vals.push(format!("({func} {lhs} {rhs} = true)"));
            }
            VcFmtTask::Not => {
                let sub = vals.pop().unwrap();
                vals.push(format!("(¬ {sub})"));
            }
            VcFmtTask::Aligned(align) => {
                let expr = vals.pop().unwrap();
                if align.is_power_of_two() {
                    let mask = align - 1;
                    vals.push(format!("(({expr} &&& {mask}#64) = 0#64)"));
                } else {
                    vals.push(format!("(({expr} % {align}#64) = 0#64)"));
                }
            }
            VcFmtTask::Select => {
                let addr = vals.pop().unwrap();
                let mem = vals.pop().unwrap();
                vals.push(format!("({mem} {addr})"));
            }
            VcFmtTask::Store => {
                let val = vals.pop().unwrap();
                let addr = vals.pop().unwrap();
                let mem = vals.pop().unwrap();
                vals.push(format!("(memStore {mem} {addr} {val})"));
            }
            VcFmtTask::JoinPred(sep, count) => {
                let start = vals.len() - count;
                let joined = vals[start..].join(sep);
                vals.truncate(start);
                vals.push(format!("({joined})"));
            }
        }
    }
    vals.pop().unwrap_or_else(|| "True".into())
}

/// Translate one `VerificationCondition` into a standalone Lean 4 theorem declaration.
///
/// Returns `(theorem_source, uses_memory)`.
pub fn vc_to_lean_theorem(vc: &VerificationCondition, theorem_name: &str) -> (String, bool) {
    let relevant = vc.relevant_assumptions();
    let mut bv_vars = BTreeSet::new();
    let mut mem_vars = BTreeSet::new();
    collect_vc_vars_iter(&relevant, &vc.goal, &mut bv_vars, &mut mem_vars);
    let uses_memory = !mem_vars.is_empty();

    let mut out = String::new();
    let _ = writeln!(out, "-- VC: {}", sanitize_lean_comment(&vc.name));
    let _ = writeln!(out, "-- GoalHash: {}", vc.goal_hash());
    let _ = write!(out, "theorem {theorem_name}");
    if !bv_vars.is_empty() {
        let vars: Vec<&str> = bv_vars.iter().map(String::as_str).collect();
        let _ = write!(out, "\n    ({} : BitVec 64)", vars.join(" "));
    }
    if !mem_vars.is_empty() {
        let vars: Vec<&str> = mem_vars.iter().map(String::as_str).collect();
        let _ = write!(out, "\n    ({} : Mem64)", vars.join(" "));
    }
    for (idx, a) in relevant.iter().enumerate() {
        let _ = write!(out, "\n    (_h{idx} : {})", format_pred_lean_iter(a));
    }
    let goal_str = format_pred_lean_iter(&vc.goal);
    let _ = writeln!(out, " :\n    {goal_str} := by");
    let _ = writeln!(out, "  glam_vc_prove");
    (out, uses_memory)
}

/// Export an entire `VCSet` into a self-contained, Mathlib-free Lean 4.37.1 module.
pub fn export_vc_set_to_lean(vcs: &VCSet, cfg: &LeanExportConfig) -> LeanVcExport {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "-- Auto-generated by `glam verify --export-lean` (module: {})",
        sanitize_lean_comment(&cfg.module_name)
    );
    let _ = writeln!(
        out,
        "-- Independent Lean 4.37.1 Hoare / QF_ABV verification certificate."
    );
    let _ = writeln!(
        out,
        "-- Zero Mathlib dependencies; check directly via `lean HoareVCs.lean`."
    );
    out.push_str(
        r#"
import Std.Tactic.BVDecide

namespace GlamHoareExport

abbrev Mem64 := BitVec 64 → BitVec 64

def memStore (m : Mem64) (addr val : BitVec 64) : Mem64 :=
  fun k => if k = addr then val else m k

macro "glam_vc_prove" : tactic => `(tactic|
  first
  | trivial
  | rfl
  | grind
  | bv_decide
  | (intros;
     simp only [memStore] at *;
     first
     | grind
     | bv_decide
     | (repeat' (split <;> first | trivial | rfl | grind | (exfalso; bv_decide) | bv_decide))))

"#,
    );

    let mut theorems = Vec::new();
    if vcs.is_empty() {
        out.push_str("-- No Hoare verification conditions present in this bundle.\n");
    } else {
        for (idx, (gh, vc)) in vcs.iter().enumerate() {
            let short_name = lean_escape_ident(&vc.name);
            let theorem_name = format!("vc_{idx:03}_{short_name}");
            let (src, uses_memory) = vc_to_lean_theorem(vc, &theorem_name);
            out.push_str(&src);
            out.push('\n');
            theorems.push(ExportedLeanVc {
                theorem_name,
                vc_name: vc.name.clone(),
                goal_hash: *gh,
                uses_memory,
            });
        }
    }

    out.push_str("end GlamHoareExport\n");
    if cfg.emit_print_axioms && !theorems.is_empty() {
        out.push('\n');
        for t in &theorems {
            let _ = writeln!(out, "#print axioms GlamHoareExport.{}", t.theorem_name);
        }
    }

    LeanVcExport {
        lean_source: out,
        theorems,
    }
}

// =============================================================================
// Part 2: Pure Erased Dependent-Type `Term` & `ResolvedObject` -> Lean 4 Export
// =============================================================================

const GLAM_OBJECT_PRELUDE: &str = r#"namespace Glam

def eqSubst.{u, v} (A : Sort u) (P : A → Sort v) (x y : A) (pf : Eq x y) (v : P x) : P y :=
  pf ▸ v

theorem eqSubstProp.{u} (A : Sort u) (P : A → Prop) (x y : A) (pf : Eq x y) (v : P x) : P y :=
  pf ▸ v

theorem intAddComm (w : Nat) (x y : BitVec w) : x + y = y + x :=
  BitVec.add_comm x y

theorem intAddAssoc (w : Nat) (x y z : BitVec w) : (x + y) + z = x + (y + z) :=
  BitVec.add_assoc x y z

theorem intAddZero (w : Nat) (x : BitVec w) : (0 : BitVec w) + x = x :=
  BitVec.zero_add x

theorem intSubEqAddNeg (w : Nat) (x y : BitVec w) : x - y = x + ((0 : BitVec w) - y) := by
  simp [BitVec.sub_eq_add_neg]

theorem intAddNegCancel (w : Nat) (x : BitVec w) : x + ((0 : BitVec w) - x) = (0 : BitVec w) := by
  simp [BitVec.zero_sub, ← BitVec.sub_eq_add_neg, BitVec.sub_self]

def uArithOk (w : Nat) (op : Nat) (a b : BitVec w) : Bool :=
  let lim : Nat := 2 ^ w
  match op with
  | 0 => a.toNat + b.toNat < lim
  | 1 => b.toNat ≤ a.toNat
  | 2 => a.toNat * b.toNat < lim
  | 3 => b.toNat ≠ 0
  | _ => b.toNat ≠ 0

def sArithOk (w : Nat) (op : Nat) (a b : BitVec w) : Bool :=
  let half : Int := Int.ofNat (2 ^ (w - 1))
  let lo : Int := -half
  let hi : Int := half - 1
  let sa : Int := a.toInt
  let sb : Int := b.toInt
  match op with
  | 0 => decide (lo ≤ sa + sb ∧ sa + sb ≤ hi)
  | 1 => decide (lo ≤ sa - sb ∧ sa - sb ≤ hi)
  | 2 => decide (lo ≤ sa * sb ∧ sa * sb ≤ hi)
  | 3 => decide (sb ≠ 0 ∧ ¬ (sa = lo ∧ sb = -1))
  | _ => decide (sb ≠ 0 ∧ ¬ (sa = lo ∧ sb = -1))

def uExact {w : Nat} (op : Nat) (a b : BitVec w) (_pf : Eq (uArithOk w op a b) true) : BitVec w :=
  match op with
  | 0 => a + b
  | 1 => a - b
  | 2 => a * b
  | 3 => a / b
  | _ => a % b

def sExact {w : Nat} (op : Nat) (a b : BitVec w) (_pf : Eq (sArithOk w op a b) true) : BitVec w :=
  match op with
  | 0 => a + b
  | 1 => a - b
  | 2 => a * b
  | 3 => BitVec.sdiv a b
  | _ => BitVec.srem a b

theorem uExactEqWrapAdd (w : Nat) (a b : BitVec w) (pf : Eq (uArithOk w 0 a b) true) :
    uExact 0 a b pf = a + b := rfl
theorem uExactEqWrapSub (w : Nat) (a b : BitVec w) (pf : Eq (uArithOk w 1 a b) true) :
    uExact 1 a b pf = a - b := rfl
theorem uExactEqWrapMul (w : Nat) (a b : BitVec w) (pf : Eq (uArithOk w 2 a b) true) :
    uExact 2 a b pf = a * b := rfl
theorem sExactEqWrapAdd (w : Nat) (a b : BitVec w) (pf : Eq (sArithOk w 0 a b) true) :
    sExact 0 a b pf = a + b := rfl
theorem sExactEqWrapSub (w : Nat) (a b : BitVec w) (pf : Eq (sArithOk w 1 a b) true) :
    sExact 1 a b pf = a - b := rfl
theorem sExactEqWrapMul (w : Nat) (a b : BitVec w) (pf : Eq (sArithOk w 2 a b) true) :
    sExact 2 a b pf = a * b := rfl

def uOpt {w : Nat} (op : Nat) (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  if uArithOk w op a b then
    let r := match op with
      | 0 => a + b
      | 1 => a - b
      | 2 => a * b
      | 3 => a / b
      | _ => a % b
    PSigma.mk true r
  else
    PSigma.mk false (0 : BitVec w)

def sOpt {w : Nat} (op : Nat) (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  if sArithOk w op a b then
    let r := match op with
      | 0 => a + b
      | 1 => a - b
      | 2 => a * b
      | 3 => BitVec.sdiv a b
      | _ => BitVec.srem a b
    PSigma.mk true r
  else
    PSigma.mk false (0 : BitVec w)

def uAddCarry {w : Nat} (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  PSigma.mk (!uArithOk w 0 a b) (a + b)

def uSubBorrow {w : Nat} (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  PSigma.mk (!uArithOk w 1 a b) (a - b)

def sAddCarry {w : Nat} (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  PSigma.mk (!sArithOk w 0 a b) (a + b)

def sSubBorrow {w : Nat} (a b : BitVec w) : PSigma (fun (_ : Bool) => BitVec w) :=
  PSigma.mk (!sArithOk w 1 a b) (a - b)

def uMulWide {w : Nat} (a b : BitVec w) : PSigma (fun (_ : BitVec w) => BitVec w) :=
  let p : Nat := a.toNat * b.toNat
  PSigma.mk (BitVec.ofNat w (p / 2 ^ w)) (BitVec.ofNat w p)

def sMulWide {w : Nat} (a b : BitVec w) : PSigma (fun (_ : BitVec w) => BitVec w) :=
  let p : Int := a.toInt * b.toInt
  PSigma.mk (BitVec.ofInt w (Int.fdiv p (Int.ofNat (2 ^ w)))) (BitVec.ofInt w p)

def intShl {w : Nat} (a b : BitVec w) : BitVec w := a <<< (b.toNat % w)
def intLShr {w : Nat} (a b : BitVec w) : BitVec w := a >>> (b.toNat % w)
def intAShr {w : Nat} (a b : BitVec w) : BitVec w := a.sshiftRight (b.toNat % w)

def intCastU {w1 : Nat} (w2 : Nat) (a : BitVec w1) : BitVec w2 := BitVec.ofNat w2 a.toNat
def intCastS {w1 : Nat} (w2 : Nat) (a : BitVec w1) : BitVec w2 := BitVec.ofInt w2 a.toInt

def strFromU64 (n : BitVec 64) : String := toString n.toNat
def bytesLen (b : ByteArray) : BitVec 64 := BitVec.ofNat 64 b.size
def bytesConcat (a b : ByteArray) : ByteArray := a ++ b
def bytesPushLe {w : Nat} (nbytes : Nat) (b : ByteArray) (v : BitVec w) : ByteArray :=
  let rec go (i : Nat) (acc : ByteArray) : ByteArray :=
    if i < nbytes then
      go (i + 1) (acc.push (UInt8.ofNat ((v.toNat >>> (8 * i)) % 256)))
    else acc
  termination_by nbytes - i
  go 0 b
def bytesSlice (b : ByteArray) (off len : BitVec 64) : ByteArray :=
  let s := min off.toNat b.size
  let e := min (s + len.toNat) b.size
  b.extract s e
def bytesGet (b : ByteArray) (i : BitVec 64) : PSigma (fun (_ : Bool) => BitVec 8) :=
  if h : i.toNat < b.size then
    PSigma.mk true (BitVec.ofNat 8 (b.get i.toNat h).toNat)
  else
    PSigma.mk false (0#8)
def bytesEq (a b : ByteArray) : Bool := a.data == b.data

end Glam
"#;

fn slot_lean_name(dotted: &str) -> String {
    format!("slot_{}", lean_escape_ident(dotted))
}

fn rec_lean_name(canonical_name: &str) -> String {
    format!("rec_{}", lean_escape_ident(canonical_name))
}

fn ctor_lean_name(ctor_name: &str) -> String {
    format!("c_{}", lean_escape_ident(ctor_name))
}

fn sort_to_lean(s: Sort) -> String {
    match s {
        Sort::Prop => "Prop".into(),
        Sort::Val(0, _) | Sort::Comp(0, _) | Sort::Borrow(0) => "Type".into(),
        Sort::Val(u, _) | Sort::Comp(u, _) | Sort::Borrow(u) => format!("Type {u}"),
    }
}

fn proof_builtin_to_lean(b: BuiltinId) -> Option<String> {
    Some(match b {
        BuiltinId::EqSubst => "Glam.eqSubst".into(),
        BuiltinId::EqSubstProp => "Glam.eqSubstProp".into(),
        BuiltinId::IntAddComm(k) => format!("(Glam.intAddComm {})", k.bits()),
        BuiltinId::IntAddAssoc(k) => format!("(Glam.intAddAssoc {})", k.bits()),
        BuiltinId::IntAddZero(k) => format!("(Glam.intAddZero {})", k.bits()),
        BuiltinId::IntSubEqAddNeg(k) => format!("(Glam.intSubEqAddNeg {})", k.bits()),
        BuiltinId::IntAddNegCancel(k) => format!("(Glam.intAddNegCancel {})", k.bits()),
        BuiltinId::IntExactEqWrap(k, op) => {
            let prefix = if k.is_signed() { "s" } else { "u" };
            let suffix = match op {
                WrapArithOp::Add => "Add",
                WrapArithOp::Sub => "Sub",
                WrapArithOp::Mul => "Mul",
            };
            format!("(Glam.{prefix}ExactEqWrap{suffix} {})", k.bits())
        }
        _ => return None,
    })
}

/// Inspect a `Term` iteratively (`O(1)` stack) for pure-erased Lean exportability,
/// collecting referenced slot names, data/struct names, and canonical record schemas.
fn scan_term_for_lean_export(
    root: &Term,
    slot_deps: &mut BTreeSet<String>,
    canonical_records: &mut BTreeMap<String, Vec<(String, Sort)>>,
) -> Result<(), String> {
    let mut stack: Vec<&Term> = vec![root];
    while let Some(t) = stack.pop() {
        match t {
            Term::Global(gk) => match gk {
                GlobalKey::Slot(s) => {
                    slot_deps.insert(s.clone());
                }
                GlobalKey::Builtin(b) => {
                    if proof_builtin_to_lean(*b).is_none() {
                        return Err(format!("uses staged host runtime builtin {b:?}"));
                    }
                }
                GlobalKey::Prior(s) => {
                    return Err(format!("unelaborated prior reference '{s}'"));
                }
                GlobalKey::Layer { slot, .. } => {
                    return Err(format!("internal layer reference '{slot}'"));
                }
                GlobalKey::Meta(m) => {
                    return Err(format!("unresolved metavariable ?{m}"));
                }
            },
            Term::ArrayTy { .. } => return Err("uses staged host ArrayTy".into()),
            Term::TryAlt { .. } => return Err("uses staged host TryAlt speculation".into()),
            Term::Rec { .. } => {
                return Err("uses general Rec (structural termination export deferred)".into());
            }
            Term::DataTy { name, .. } => {
                if let Some(fields) = parse_canonical_record_data_name(name) {
                    canonical_records.entry(name.clone()).or_insert(fields);
                } else {
                    slot_deps.insert(name.clone());
                }
            }
            Term::Ctor { data_name, .. } => {
                if let Some(rec_fields) = parse_canonical_record_data_name(data_name) {
                    canonical_records
                        .entry(data_name.clone())
                        .or_insert(rec_fields);
                } else {
                    slot_deps.insert(data_name.clone());
                }
            }
            _ => {}
        }
        let _ = t.try_visit_children(&mut |_, child| {
            stack.push(child);
            Ok::<(), ()>(())
        });
    }
    Ok(())
}

/// Tarjan's strongly connected components algorithm returning SCCs in reverse topological order
/// (dependencies appear BEFORE dependents). Deterministic via `BTreeMap`/`BTreeSet`.
fn tarjan_sccs(nodes: &[String], deps: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
    struct State<'a> {
        index: usize,
        indices: HashMap<&'a str, usize>,
        lowlink: HashMap<&'a str, usize>,
        on_stack: BTreeSet<&'a str>,
        stack: Vec<&'a str>,
        sccs: Vec<Vec<String>>,
        deps: &'a BTreeMap<String, BTreeSet<String>>,
        node_set: BTreeSet<&'a str>,
    }
    fn strongconnect<'a>(v: &'a str, st: &mut State<'a>) {
        st.indices.insert(v, st.index);
        st.lowlink.insert(v, st.index);
        st.index += 1;
        st.stack.push(v);
        st.on_stack.insert(v);

        if let Some(adj) = st.deps.get(v) {
            for w in adj {
                let w_str = w.as_str();
                if !st.node_set.contains(w_str) {
                    continue;
                }
                if !st.indices.contains_key(w_str) {
                    strongconnect(w_str, st);
                    let lw = st.lowlink[w_str];
                    let lv = st.lowlink.get_mut(v).unwrap();
                    if lw < *lv {
                        *lv = lw;
                    }
                } else if st.on_stack.contains(w_str) {
                    let iw = st.indices[w_str];
                    let lv = st.lowlink.get_mut(v).unwrap();
                    if iw < *lv {
                        *lv = iw;
                    }
                }
            }
        }

        if st.lowlink[v] == st.indices[v] {
            let mut scc = Vec::new();
            while let Some(w) = st.stack.pop() {
                st.on_stack.remove(w);
                scc.push(w.to_string());
                if w == v {
                    break;
                }
            }
            scc.sort();
            st.sccs.push(scc);
        }
    }

    let node_set: BTreeSet<&str> = nodes.iter().map(String::as_str).collect();
    let mut st = State {
        index: 0,
        indices: HashMap::new(),
        lowlink: HashMap::new(),
        on_stack: BTreeSet::new(),
        stack: Vec::new(),
        sccs: Vec::new(),
        deps,
        node_set,
    };
    for n in nodes {
        if !st.indices.contains_key(n.as_str()) {
            strongconnect(n.as_str(), &mut st);
        }
    }
    st.sccs
}

fn populate_proof_builtins(env: &mut Env) {
    for b in BuiltinId::all_proof_builtins() {
        if let Some(ty) = proof_builtin_decl(b) {
            env.insert_opaque(b, ty);
        }
    }
}

/// Build a local `glam_kernel::Env` for an object's pure slots & inductives so `TermExporter`
/// can resolve `Match` scrutinee types, `Prop`-sorted `Sigma`s, and `InductiveDecl.level`.
fn build_export_env(
    obj: &ResolvedObject,
    canonical_records: &BTreeMap<String, Vec<(String, Sort)>>,
) -> Env {
    let mut env = Env::new();
    populate_proof_builtins(&mut env);

    for (name, fields) in canonical_records {
        let _ = env.register_inductive_group(vec![canonical_record_inductive_spec(name, fields)]);
    }

    // Insert all `Abstract` and `Term` slot declarations first so `DataDecl` / `StructDecl`
    // fields that reference type-alias slots resolve cleanly in `register_inductive_group`.
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        match slot {
            ResolvedSlot::Abstract { contract, .. } => {
                env.insert_opaque(GlobalKey::Slot(sym), contract.clone());
            }
            ResolvedSlot::Term { contract, .. } => {
                if let Some(elab) = slot.elaborate_term(sp) {
                    env.insert_transparent(GlobalKey::Slot(sym), contract.clone(), elab);
                } else {
                    env.insert_opaque(GlobalKey::Slot(sym), contract.clone());
                }
            }
            ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {}
        }
    }

    // Register all `DataDecl` and `StructDecl` slots in reverse-topological SCC order using
    // `glam_obj::infer::partition_inductives_by_scc` (`H2`).
    let mut items: Vec<IndGroupItem> = Vec::new();
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        match slot {
            ResolvedSlot::DataDecl {
                params,
                ctors,
                mode,
                ..
            } => {
                items.push((sym, params.clone(), ctors.clone(), *mode));
            }
            ResolvedSlot::StructDecl { fields, mode, .. } => {
                let ctor_fields: Vec<(Usage, Term)> = fields
                    .iter()
                    .map(|(_, fty)| {
                        let u = if mode.is_substructural() {
                            Usage::One
                        } else {
                            Usage::Many
                        };
                        (u, fty.clone())
                    })
                    .collect();
                items.push((
                    sym,
                    Vec::new(),
                    vec![CtorDecl {
                        name: "Mk".into(),
                        fields: ctor_fields,
                    }],
                    *mode,
                ));
            }
            _ => {}
        }
    }
    for scc in partition_inductives_by_scc(&items, &env) {
        let group: Vec<IndGroupItem> = scc.into_iter().map(|i| items[i].clone()).collect();
        if !group.is_empty() {
            let _ = env.register_inductive_group(group);
        }
    }
    env
}

struct TermExporter<'a> {
    env: &'a Env,
    obj: Option<&'a ResolvedObject>,
    allowed_slots: Option<&'a BTreeSet<String>>,
    structure_inds: &'a BTreeSet<String>,
    indexed_inds: &'a BTreeMap<String, usize>,
    locals: Vec<(Usage, Term)>,
}

impl<'a> TermExporter<'a> {
    fn new(
        env: &'a Env,
        obj: Option<&'a ResolvedObject>,
        allowed_slots: Option<&'a BTreeSet<String>>,
        structure_inds: &'a BTreeSet<String>,
        indexed_inds: &'a BTreeMap<String, usize>,
    ) -> Self {
        Self {
            env,
            obj,
            allowed_slots,
            structure_inds,
            indexed_inds,
            locals: Vec::new(),
        }
    }

    fn is_prop_type(&self, ty: &Term) -> bool {
        let Ok(sort_ty) = infer_with_locals(self.env, &self.locals, ty) else {
            return false;
        };
        matches!(
            whnf(self.env, &sort_ty, EXPORT_WHNF_FUEL),
            Ok(Term::Sort(Sort::Prop))
        )
    }

    /// True iff `ty` has Lean 4 sort `Prop` after erasing `BorrowTy` (`BUG-X4`):
    /// e.g. `(&A) -> Eq ...` has sort `Comp(0)` in `glam-kernel`, yet `(A → Eq ...)` has sort `Prop` in Lean 4!
    fn is_lean_prop_valued_type(&mut self, ty: &Term) -> bool {
        let w = whnf(self.env, ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| ty.clone());
        match &w {
            Term::Eq { .. } | Term::IsFlat(_) => true,
            Term::LazyTy(inner) | Term::BorrowTy(inner) => self.is_lean_prop_valued_type(inner),
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => self.is_prop_sigma(*fst_mult, fst_ty, snd_ty),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
                ..
            } => {
                self.locals.push((*mult, (**param_ty).clone()));
                let res = self.is_lean_prop_valued_type(body_ty);
                self.locals.pop();
                res
            }
            _ => self.is_prop_type(&w),
        }
    }

    fn is_prop_sigma(&mut self, fst_mult: Usage, fst_ty: &Term, snd_ty: &Term) -> bool {
        if !self.is_prop_type(fst_ty) {
            return false;
        }
        self.locals.push((fst_mult, fst_ty.clone()));
        let res = self.is_prop_type(snd_ty);
        self.locals.pop();
        res
    }

    fn lookup_inductive_and_ctors(&self, data_name: &str) -> Result<(String, Vec<String>), String> {
        if parse_canonical_record_data_name(data_name).is_some() {
            return Ok((rec_lean_name(data_name), vec![ctor_lean_name("Mk")]));
        }
        if let Some(allowed) = self.allowed_slots
            && !allowed.contains(data_name)
        {
            return Err(format!("references skipped inductive '{data_name}'"));
        }
        if let Some(obj) = self.obj {
            let sp = SlotPath::from_dotted(data_name);
            match obj.slots.get(&sp) {
                Some(ResolvedSlot::DataDecl { ctors, .. }) => {
                    let names = ctors.iter().map(|c| ctor_lean_name(&c.name)).collect();
                    return Ok((slot_lean_name(data_name), names));
                }
                Some(ResolvedSlot::StructDecl { .. }) => {
                    return Ok((slot_lean_name(data_name), vec![ctor_lean_name("Mk")]));
                }
                _ => {}
            }
        }
        if let Some(decl) = self.env.get_inductive(data_name) {
            let names = decl.ctors.iter().map(|c| ctor_lean_name(&c.name)).collect();
            return Ok((slot_lean_name(data_name), names));
        }
        Err(format!("unknown inductive '{data_name}'"))
    }

    fn emit_term(&mut self, term: &Term, depth: usize) -> Result<String, String> {
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }

        // Flatten arbitrarily deep `Let` spines iteratively so `O(N)` `Let` chains use `O(1)` stack.
        if matches!(term, Term::Let { .. }) {
            let mut prefixes: Vec<String> = Vec::new();
            let mut pushed = 0usize;
            let mut cur = term;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                let vname = format!("v{}", self.locals.len());
                let ty_s = if matches!(ty.as_ref(), Term::Sort(Sort::Comp(0, _)))
                    && self.is_lean_prop_valued_type(val)
                {
                    "Prop".to_string()
                } else {
                    self.emit_term(ty, depth + 1)?
                };
                let val_s = self.emit_term(val, depth + 1)?;
                prefixes.push(format!("(let {vname} : {ty_s} := {val_s}; "));
                self.locals.push((*mult, (**ty).clone()));
                pushed += 1;
                cur = body;
            }
            let tail = self.emit_term(cur, depth + 1);
            for _ in 0..pushed {
                self.locals.pop();
            }
            let tail = tail?;
            let mut out = String::new();
            for p in &prefixes {
                out.push_str(p);
            }
            out.push_str(&tail);
            for _ in 0..prefixes.len() {
                out.push(')');
            }
            return Ok(out);
        }

        match term {
            Term::Sort(s) => Ok(sort_to_lean(*s)),
            Term::Var(idx) => {
                let n = self.locals.len();
                if *idx >= n {
                    return Err(format!("unbound de Bruijn Var({idx}) at depth {n}"));
                }
                Ok(format!("v{}", n - 1 - *idx))
            }
            Term::Global(gk) => match gk {
                GlobalKey::Slot(s) => {
                    if let Some(allowed) = self.allowed_slots
                        && !allowed.contains(s)
                    {
                        return Err(format!("references skipped slot '{s}'"));
                    }
                    Ok(slot_lean_name(s))
                }
                GlobalKey::Builtin(b) => proof_builtin_to_lean(*b)
                    .ok_or_else(|| format!("uses staged host runtime builtin {b:?}")),
                GlobalKey::Prior(s) => Err(format!("unelaborated prior reference '{s}'")),
                GlobalKey::Layer { slot, .. } => Err(format!("internal layer reference '{slot}'")),
                GlobalKey::Meta(m) => Err(format!("unresolved metavariable ?{m}")),
            },
            Term::Pi {
                mult,
                param_ty,
                body_ty,
                ..
            } => {
                let vname = format!("v{}", self.locals.len());
                let pt = self.emit_term(param_ty, depth + 1)?;
                self.locals.push((*mult, (**param_ty).clone()));
                let bt = self.emit_term(body_ty, depth + 1);
                self.locals.pop();
                Ok(format!("(({vname} : {pt}) → {})", bt?))
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                let vname = format!("v{}", self.locals.len());
                let pt = self.emit_term(param_ty, depth + 1)?;
                self.locals.push((*mult, (**param_ty).clone()));
                let b = self.emit_term(body, depth + 1);
                self.locals.pop();
                Ok(format!("(fun ({vname} : {pt}) => {})", b?))
            }
            Term::App { fun, arg } => {
                let f = self.emit_term(fun, depth + 1)?;
                let a = self.emit_term(arg, depth + 1)?;
                Ok(format!("({f} {a})"))
            }
            Term::Let { .. } => unreachable!("handled iteratively above"),
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                let is_prop = self.is_prop_sigma(*fst_mult, fst_ty, snd_ty);
                let vname = format!("v{}", self.locals.len());
                let ft = self.emit_term(fst_ty, depth + 1)?;
                self.locals.push((*fst_mult, (**fst_ty).clone()));
                let st = self.emit_term(snd_ty, depth + 1);
                self.locals.pop();
                let st = st?;
                if is_prop {
                    Ok(format!("(Exists fun ({vname} : {ft}) => {st})"))
                } else {
                    Ok(format!("(PSigma fun ({vname} : {ft}) => {st})"))
                }
            }
            Term::Pair {
                fst, snd, sigma_ty, ..
            } => {
                let f = self.emit_term(fst, depth + 1)?;
                let s = self.emit_term(snd, depth + 1)?;
                let sig_whnf = whnf(self.env, sigma_ty, EXPORT_WHNF_FUEL)
                    .unwrap_or_else(|_| (**sigma_ty).clone());
                if let Term::Sigma {
                    fst_mult,
                    ref fst_ty,
                    ref snd_ty,
                } = sig_whnf
                {
                    let is_prop = self.is_prop_sigma(fst_mult, fst_ty, snd_ty);
                    let vname = format!("v{}", self.locals.len());
                    let ft = self.emit_term(fst_ty, depth + 1)?;
                    self.locals.push((fst_mult, (**fst_ty).clone()));
                    let st = self.emit_term(snd_ty, depth + 1);
                    self.locals.pop();
                    let st = st?;
                    if is_prop {
                        Ok(format!(
                            "(@Exists.intro {ft} (fun ({vname} : {ft}) => {st}) {f} {s})"
                        ))
                    } else {
                        Ok(format!(
                            "(@PSigma.mk {ft} (fun ({vname} : {ft}) => {st}) {f} {s})"
                        ))
                    }
                } else {
                    Ok(format!("(PSigma.mk {f} {s})"))
                }
            }
            Term::LetPair { pair, body } => {
                let pair_s = self.emit_term(pair, depth + 1)?;
                let pair_ty = infer_with_locals(self.env, &self.locals, pair)
                    .map_err(|e| format!("cannot infer LetPair type: {e:?}"))?;
                let pair_whnf = whnf(self.env, &pair_ty, EXPORT_WHNF_FUEL)
                    .map_err(|e| format!("cannot normalize LetPair type: {e:?}"))?;
                let Term::Sigma {
                    fst_mult,
                    ref fst_ty,
                    ref snd_ty,
                } = pair_whnf
                else {
                    return Err("LetPair scrutinee did not reduce to Sigma".into());
                };
                let is_prop = self.is_prop_sigma(fst_mult, fst_ty, snd_ty);
                let res_ty_s = if is_prop {
                    infer_with_locals(self.env, &self.locals, term)
                        .ok()
                        .and_then(|rt| self.emit_term(&rt, depth + 1).ok())
                } else {
                    None
                };
                let v1 = format!("v{}", self.locals.len());
                let v2 = format!("v{}", self.locals.len() + 1);
                self.locals.push((fst_mult, (**fst_ty).clone()));
                self.locals.push((Usage::Many, (**snd_ty).clone()));
                let body_s = self.emit_term(body, depth + 1);
                self.locals.pop();
                self.locals.pop();
                let ctor = if is_prop { "Exists.intro" } else { "PSigma.mk" };
                let body_s = body_s?;
                if let Some(rt) = res_ty_s {
                    Ok(format!(
                        "((match {pair_s} with | {ctor} {v1} {v2} => {body_s}) : {rt})"
                    ))
                } else {
                    Ok(format!(
                        "(match {pair_s} with | {ctor} {v1} {v2} => {body_s})"
                    ))
                }
            }
            Term::UnitTy => Ok("Unit".into()),
            Term::UnitVal => Ok("()".into()),
            Term::BoolTy => Ok("Bool".into()),
            Term::BoolVal(b) => Ok(if *b { "true" } else { "false" }.into()),
            Term::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = self.emit_term(cond, depth + 1)?;
                let t = self.emit_term(then_br, depth + 1)?;
                let e = self.emit_term(else_br, depth + 1)?;
                Ok(format!("(if {c} then {t} else {e})"))
            }
            Term::IntTy(k) => Ok(format!("(BitVec {})", k.bits())),
            Term::IntVal(k, v) => Ok(format!("({}#{})", k.normalize(*v), k.bits())),
            Term::StrTy => Ok("String".into()),
            Term::StrVal(s) => Ok(lean_string_lit(s)),
            Term::BytesTy => Ok("ByteArray".into()),
            Term::BytesVal(bs) => {
                let elems: Vec<String> = bs.iter().map(|b| format!("({b} : UInt8)")).collect();
                Ok(format!("(ByteArray.mk #[{}])", elems.join(", ")))
            }
            Term::PrimOp { op, args } => self.emit_prim_op(*op, args, depth + 1),
            Term::LazyTy(inner) | Term::LazyVal(inner) | Term::Force(inner) => {
                self.emit_term(inner, depth + 1)
            }
            Term::IsFlat(_) => Ok("True".into()),
            Term::FlatProof(_) => Ok("True.intro".into()),
            Term::BorrowTy(inner) => self.emit_term(inner, depth + 1),
            Term::Borrow { target, obs, cont } => {
                let tgt_s = self.emit_term(target, depth + 1)?;
                let tgt_ty = infer_with_locals(self.env, &self.locals, target)
                    .map_err(|e| format!("cannot infer Borrow target type: {e:?}"))?;
                let tgt_ty_s = self.emit_term(&tgt_ty, depth + 1)?;
                let tgt_whnf =
                    whnf(self.env, &tgt_ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| tgt_ty.clone());
                let v_tgt = format!("v{}", self.locals.len());
                // `BUG-X1`: `obs` sees `BorrowTy(whnf(tgt_ty))` matching `glam-kernel`.
                self.locals.push((Usage::Many, borrow_wrap(tgt_whnf)));
                let obs_s = self.emit_term(obs, depth + 1);
                let obs_ty = infer_with_locals(self.env, &self.locals, obs)
                    .map_err(|e| format!("cannot infer Borrow obs type: {e:?}"));
                let obs_ty_s = obs_ty
                    .as_ref()
                    .ok()
                    .and_then(|ot| self.emit_term(ot, depth + 1).ok());
                self.locals.pop();
                let obs_s = obs_s?;
                let obs_ty = obs_ty?;
                let v_obs = format!("v{}", self.locals.len() + 1);
                self.locals.push((Usage::Many, tgt_ty));
                self.locals.push((Usage::Many, obs_ty));
                let cont_s = self.emit_term(cont, depth + 1);
                self.locals.pop();
                self.locals.pop();
                let cont_s = cont_s?;
                if let Some(ots) = obs_ty_s {
                    Ok(format!(
                        "(let {v_tgt} : {tgt_ty_s} := {tgt_s}; let {v_obs} : {ots} := {obs_s}; {cont_s})"
                    ))
                } else {
                    Ok(format!(
                        "(let {v_tgt} : {tgt_ty_s} := {tgt_s}; let {v_obs} := {obs_s}; {cont_s})"
                    ))
                }
            }
            Term::DataTy { name, args } => {
                let (ind_name, _) = self.lookup_inductive_and_ctors(name)?;
                if args.is_empty() {
                    Ok(ind_name)
                } else {
                    let mut parts = vec![ind_name];
                    for a in args {
                        parts.push(self.emit_term(a, depth + 1)?);
                    }
                    Ok(format!("({})", parts.join(" ")))
                }
            }
            Term::Ctor {
                data_name,
                ctor_idx,
                type_args,
                fields,
            } => {
                let (ind_name, ctor_names) = self.lookup_inductive_and_ctors(data_name)?;
                let cname = ctor_names
                    .get(*ctor_idx)
                    .ok_or_else(|| format!("invalid ctor_idx {ctor_idx} on '{data_name}'"))?;
                let mut parts = vec![format!("@{ind_name}.{cname}")];
                for a in type_args {
                    parts.push(self.emit_term(a, depth + 1)?);
                }
                for f in fields {
                    parts.push(self.emit_term(f, depth + 1)?);
                }
                Ok(format!("({})", parts.join(" ")))
            }
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                let scrut_s = self.emit_term(scrutinee, depth + 1)?;
                let ret_s = self.emit_term(ret_ty, depth + 1)?;
                let scrut_ty = infer_with_locals(self.env, &self.locals, scrutinee)
                    .map_err(|e| format!("cannot infer Match scrutinee type: {e:?}"))?;
                let mut inner_ty = whnf(self.env, &scrut_ty, EXPORT_WHNF_FUEL)
                    .map_err(|e| format!("cannot normalize Match scrutinee type: {e:?}"))?;
                let is_borrowed = matches!(inner_ty, Term::BorrowTy(_));
                if let Term::BorrowTy(ref inner) = inner_ty {
                    inner_ty = whnf(self.env, inner, EXPORT_WHNF_FUEL)
                        .map_err(|e| format!("cannot normalize BorrowTy scrutinee: {e:?}"))?;
                }
                let Term::DataTy {
                    name: ref data_name,
                    args: ref type_args,
                } = inner_ty
                else {
                    return Err("Match scrutinee did not reduce to DataTy".into());
                };
                // `BUG-X3`: emit Lean 4 structure projection `((scrut).f{idx} : ret)` for single-arm
                // variable projections on emitted `structure`s so kernel structure-eta `Refl` proofs hold!
                if self.structure_inds.contains(data_name)
                    && arms.len() == 1
                    && arms[0].ctor_idx == 0
                    && let Term::Var(v) = arms[0].body
                    && v < arms[0].field_count
                {
                    let field_idx = arms[0].field_count - 1 - v;
                    return Ok(format!("(({scrut_s}).f{field_idx} : {ret_s})"));
                }
                let (ind_name, ctor_names) = self.lookup_inductive_and_ctors(data_name)?;
                let decl = self.env.get_inductive(data_name).ok_or_else(|| {
                    format!("inductive '{data_name}' not registered in export Env")
                })?;
                if arms.is_empty() {
                    return Ok(format!("((nomatch {scrut_s}) : {ret_s})"));
                }
                let n_idx_wildcards = self.indexed_inds.get(data_name).copied().unwrap_or(0);
                let mut subst_budget = MAX_SUBST_NODES;
                let mut rendered_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let cname = ctor_names
                        .get(arm.ctor_idx)
                        .ok_or_else(|| format!("invalid Match arm ctor_idx {}", arm.ctor_idx))?;
                    let cdecl = decl
                        .ctors
                        .get(arm.ctor_idx)
                        .ok_or_else(|| format!("missing CtorDecl {}", arm.ctor_idx))?;
                    let base = self.locals.len();
                    let mut pat_vars = Vec::with_capacity(n_idx_wildcards + arm.field_count);
                    for _ in 0..n_idx_wildcards {
                        pat_vars.push("_".to_string());
                    }
                    for (fi, (fm, ft)) in cdecl.fields.iter().enumerate() {
                        let inst = try_subst_params(ft, type_args, &mut subst_budget)?;
                        let shifted = inst.shift(fi as isize, 0);
                        pat_vars.push(format!("v{}", base + fi));
                        // `BUG-X1`: under borrowed Match, non-copyable fields are wrapped in `BorrowTy`.
                        let field_local = if is_borrowed
                            && !is_copyable_type_with_locals(self.env, &self.locals, &shifted)
                        {
                            (Usage::Many, borrow_wrap(shifted))
                        } else {
                            (*fm, shifted)
                        };
                        self.locals.push(field_local);
                    }
                    let arm_body = self.emit_term(&arm.body, depth + 1);
                    for _ in 0..cdecl.fields.len() {
                        self.locals.pop();
                    }
                    let arm_body = arm_body?;
                    if pat_vars.is_empty() {
                        rendered_arms.push(format!("| {ind_name}.{cname} => {arm_body}"));
                    } else {
                        rendered_arms.push(format!(
                            "| {ind_name}.{cname} {} => {arm_body}",
                            pat_vars.join(" ")
                        ));
                    }
                }
                Ok(format!(
                    "((match {scrut_s} with {}) : {ret_s})",
                    rendered_arms.join(" ")
                ))
            }
            Term::Eq { ty, lhs, rhs } => {
                let t = self.emit_term(ty, depth + 1)?;
                let l = self.emit_term(lhs, depth + 1)?;
                let r = self.emit_term(rhs, depth + 1)?;
                Ok(format!("(@Eq {t} {l} {r})"))
            }
            Term::Refl { ty, val } => {
                let t = self.emit_term(ty, depth + 1)?;
                let v = self.emit_term(val, depth + 1)?;
                Ok(format!("(@Eq.refl {t} {v})"))
            }
            Term::ArrayTy { .. } => Err("uses staged host ArrayTy".into()),
            Term::Rec { .. } => Err("uses general Rec".into()),
            Term::TryAlt { .. } => Err("uses staged host TryAlt".into()),
        }
    }

    fn emit_prim_op(&mut self, op: PrimOp, args: &[Term], depth: usize) -> Result<String, String> {
        let mut r = Vec::with_capacity(args.len());
        for a in args {
            r.push(self.emit_term(a, depth)?);
        }
        let expect_n = |n: usize| -> Result<(), String> {
            if r.len() == n {
                Ok(())
            } else {
                Err(format!("PrimOp {op:?} expected {n} args, got {}", r.len()))
            }
        };
        Ok(match op {
            PrimOp::IntAddWrap(_) => {
                expect_n(2)?;
                format!("({} + {})", r[0], r[1])
            }
            PrimOp::IntSubWrap(_) => {
                expect_n(2)?;
                format!("({} - {})", r[0], r[1])
            }
            PrimOp::IntMulWrap(_) => {
                expect_n(2)?;
                format!("({} * {})", r[0], r[1])
            }
            PrimOp::IntAnd(_) => {
                expect_n(2)?;
                format!("({} &&& {})", r[0], r[1])
            }
            PrimOp::IntOr(_) => {
                expect_n(2)?;
                format!("({} ||| {})", r[0], r[1])
            }
            PrimOp::IntXor(_) => {
                expect_n(2)?;
                format!("({} ^^^ {})", r[0], r[1])
            }
            PrimOp::IntShl(_) => {
                expect_n(2)?;
                format!("(Glam.intShl {} {})", r[0], r[1])
            }
            PrimOp::IntShr(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.intAShr"
                } else {
                    "Glam.intLShr"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntEq(_) => {
                expect_n(2)?;
                format!("({} == {})", r[0], r[1])
            }
            PrimOp::IntNe(_) => {
                expect_n(2)?;
                format!("({} != {})", r[0], r[1])
            }
            PrimOp::IntLt(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "BitVec.slt"
                } else {
                    "BitVec.ult"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntLe(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "BitVec.sle"
                } else {
                    "BitVec.ule"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntArithOk(k, aop) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.sArithOk"
                } else {
                    "Glam.uArithOk"
                };
                format!("({f} {} {} {} {})", k.bits(), aop.tag(), r[0], r[1])
            }
            PrimOp::IntExact(k, aop) => {
                expect_n(3)?;
                let f = if k.is_signed() {
                    "Glam.sExact"
                } else {
                    "Glam.uExact"
                };
                format!("({f} {} {} {} {})", aop.tag(), r[0], r[1], r[2])
            }
            PrimOp::IntOpt(k, aop) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.sOpt"
                } else {
                    "Glam.uOpt"
                };
                format!("({f} {} {} {})", aop.tag(), r[0], r[1])
            }
            PrimOp::IntAddCarry(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.sAddCarry"
                } else {
                    "Glam.uAddCarry"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntSubBorrow(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.sSubBorrow"
                } else {
                    "Glam.uSubBorrow"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntMulWide(k) => {
                expect_n(2)?;
                let f = if k.is_signed() {
                    "Glam.sMulWide"
                } else {
                    "Glam.uMulWide"
                };
                format!("({f} {} {})", r[0], r[1])
            }
            PrimOp::IntCast { from, to } => {
                expect_n(1)?;
                let f = if from.is_signed() {
                    "Glam.intCastS"
                } else {
                    "Glam.intCastU"
                };
                format!("({f} {} {})", to.bits(), r[0])
            }
            PrimOp::BoolNot => {
                expect_n(1)?;
                format!("(!{})", r[0])
            }
            PrimOp::BoolAnd => {
                expect_n(2)?;
                format!("({} && {})", r[0], r[1])
            }
            PrimOp::BoolOr => {
                expect_n(2)?;
                format!("({} || {})", r[0], r[1])
            }
            PrimOp::StrConcat => {
                expect_n(2)?;
                format!("({} ++ {})", r[0], r[1])
            }
            PrimOp::StrFromU64 => {
                expect_n(1)?;
                format!("(Glam.strFromU64 {})", r[0])
            }
            PrimOp::BytesLen => {
                expect_n(1)?;
                format!("(Glam.bytesLen {})", r[0])
            }
            PrimOp::BytesConcat => {
                expect_n(2)?;
                format!("(Glam.bytesConcat {} {})", r[0], r[1])
            }
            PrimOp::BytesPushLe(k) => {
                expect_n(2)?;
                format!("(Glam.bytesPushLe {} {} {})", k.byte_len(), r[0], r[1])
            }
            PrimOp::BytesSlice => {
                expect_n(3)?;
                format!("(Glam.bytesSlice {} {} {})", r[0], r[1], r[2])
            }
            PrimOp::BytesGet => {
                expect_n(2)?;
                format!("(Glam.bytesGet {} {})", r[0], r[1])
            }
            PrimOp::BytesEq => {
                expect_n(2)?;
                format!("(Glam.bytesEq {} {})", r[0], r[1])
            }
        })
    }
}

/// Export a standalone closed `glam-kernel::Term` (optionally referencing `obj` slots/inductives)
/// into erased Lean 4 expression syntax.
pub fn export_erased_term_to_lean(
    term: &Term,
    obj: Option<&ResolvedObject>,
) -> Result<String, String> {
    let mut slot_deps = BTreeSet::new();
    let mut canonical_records = BTreeMap::new();
    scan_term_for_lean_export(term, &mut slot_deps, &mut canonical_records)?;
    let env = if let Some(o) = obj {
        build_export_env(o, &canonical_records)
    } else {
        let mut e = Env::new();
        populate_proof_builtins(&mut e);
        for (name, fields) in &canonical_records {
            let _ = e.register_inductive_group(vec![canonical_record_inductive_spec(name, fields)]);
        }
        e
    };
    let structure_inds: BTreeSet<String> = canonical_records.keys().cloned().collect();
    let indexed_inds: BTreeMap<String, usize> = BTreeMap::new();
    let mut exporter = TermExporter::new(&env, obj, None, &structure_inds, &indexed_inds);
    exporter.emit_term(term, 0)
}

/// Export the pure erased dependent-type fragment of a `ResolvedObject` into a standalone,
/// Mathlib-free Lean 4.37.1 file (`ObjectTerms.lean`).
pub fn export_resolved_object_to_lean(
    obj: &ResolvedObject,
    module_label: &str,
) -> LeanObjectExport {
    // 1. Scan every slot to gather dependencies, canonical record schemas, and initial exclusions.
    let mut slot_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut canonical_records: BTreeMap<String, Vec<(String, Sort)>> = BTreeMap::new();
    let mut skipped: BTreeMap<String, String> = BTreeMap::new();
    let mut elab_terms: BTreeMap<String, Term> = BTreeMap::new();

    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        let mut deps = BTreeSet::new();
        let res = match slot {
            ResolvedSlot::Abstract { contract, .. } => {
                scan_term_for_lean_export(contract, &mut deps, &mut canonical_records)
            }
            ResolvedSlot::Term { contract, .. } => {
                let mut r = scan_term_for_lean_export(contract, &mut deps, &mut canonical_records);
                if r.is_ok() {
                    if let Some(elab) = slot.elaborate_term(sp) {
                        r = scan_term_for_lean_export(&elab, &mut deps, &mut canonical_records);
                        if r.is_ok() {
                            elab_terms.insert(sym.clone(), elab);
                        }
                    } else {
                        r = Err("missing elaborated term".into());
                    }
                }
                r
            }
            ResolvedSlot::DataDecl { params, ctors, .. } => {
                let mut r = Ok(());
                for (_, pty) in params {
                    if r.is_ok() {
                        r = scan_term_for_lean_export(pty, &mut deps, &mut canonical_records);
                    }
                }
                for c in ctors {
                    for (_, fty) in &c.fields {
                        if r.is_ok() {
                            r = scan_term_for_lean_export(fty, &mut deps, &mut canonical_records);
                        }
                    }
                }
                r
            }
            ResolvedSlot::StructDecl { fields, .. } => {
                let mut r = Ok(());
                for (_, fty) in fields {
                    if r.is_ok() {
                        r = scan_term_for_lean_export(fty, &mut deps, &mut canonical_records);
                    }
                }
                r
            }
        };
        match res {
            Ok(()) => {
                slot_deps.insert(sym, deps);
            }
            Err(reason) => {
                skipped.insert(sym, reason);
            }
        }
    }

    // 2. Build local `Env` for `Match` scrutinee resolution & inductive universe levels.
    let env = build_export_env(obj, &canonical_records);

    // 3. Also discover hidden `Match` scrutinee inductive dependencies so topological ordering
    //    always places matched inductives before matchers!
    let mut hidden_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        if skipped.contains_key(&sym) {
            continue;
        }
        let Some(elab) = elab_terms.get(&sym) else {
            continue;
        };
        if let ResolvedSlot::Term { .. } = slot {
            let mut probe_deps = BTreeSet::new();
            if let Err(reason) =
                collect_match_ind_deps(&env, elab, &mut probe_deps, &mut canonical_records)
            {
                skipped.insert(sym, reason);
            } else {
                hidden_deps.insert(sym, probe_deps);
            }
        }
    }
    for (sym, extra) in hidden_deps {
        if let Some(d) = slot_deps.get_mut(&sym) {
            d.extend(extra);
        }
    }

    // 4. Fixed-point propagation: skip any slot depending on a skipped or missing slot.
    let all_slot_names: BTreeSet<String> = obj.slots.keys().map(SlotPath::env_symbol).collect();
    loop {
        let mut newly_skipped = Vec::new();
        for (sym, deps) in &slot_deps {
            if skipped.contains_key(sym) {
                continue;
            }
            for dep in deps {
                if dep == sym {
                    // Self-reference is allowed ONLY for `DataDecl` (recursive inductive).
                    let sp = SlotPath::from_dotted(sym);
                    if !matches!(obj.slots.get(&sp), Some(ResolvedSlot::DataDecl { .. })) {
                        newly_skipped
                            .push((sym.clone(), format!("non-inductive self-reference '{dep}'")));
                        break;
                    }
                    continue;
                }
                if !all_slot_names.contains(dep) {
                    newly_skipped.push((sym.clone(), format!("unresolved external slot '{dep}'")));
                    break;
                }
                if skipped.contains_key(dep) {
                    newly_skipped.push((sym.clone(), format!("depends on skipped slot '{dep}'")));
                    break;
                }
            }
        }
        if newly_skipped.is_empty() {
            break;
        }
        for (sym, reason) in newly_skipped {
            skipped.insert(sym, reason);
        }
    }

    // 5. Compute SCCs of surviving slots in reverse-topological order (deps first!).
    let surviving: Vec<String> = all_slot_names
        .iter()
        .filter(|s| !skipped.contains_key(*s))
        .cloned()
        .collect();
    let sccs = tarjan_sccs(&surviving, &slot_deps);

    // Filter out any non-`DataDecl` multi-node cycle before emitting.
    let mut allowed: BTreeSet<String> = surviving.into_iter().collect();
    let mut valid_sccs: Vec<Vec<String>> = Vec::new();
    for scc in sccs {
        let is_cycle = scc.len() > 1;
        let all_data = scc.iter().all(|name| {
            matches!(
                obj.slots.get(&SlotPath::from_dotted(name)),
                Some(ResolvedSlot::DataDecl { .. })
            )
        });
        if is_cycle && !all_data {
            for name in &scc {
                allowed.remove(name);
                skipped.insert(name.clone(), "mutually cyclic non-data slot group".into());
            }
        } else {
            valid_sccs.push(scc);
        }
    }

    // 6. Emit Lean 4 declarations!
    let mut body = String::new();
    let mut exported_data = Vec::new();
    let mut exported_structs = Vec::new();
    let mut exported_abstracts = Vec::new();
    let mut exported_terms = Vec::new();
    let mut theorem_names = Vec::new();
    let mut structure_inds: BTreeSet<String> = canonical_records.keys().cloned().collect();
    let mut indexed_inds: BTreeMap<String, usize> = BTreeMap::new();

    // 6a. Canonical synthetic record `structure`s (gives Lean 4 definitional structure eta, `BUG-X3`!).
    for (rec_name, fields) in &canonical_records {
        let ind_name = rec_lean_name(rec_name);
        let mut param_binders = Vec::with_capacity(fields.len());
        let mut max_u = 0u32;
        for (i, (_, sort)) in fields.iter().enumerate() {
            let v = format!("v{i}");
            param_binders.push(format!("({v} : {})", sort_to_lean(*sort)));
            if let Sort::Val(u, _) | Sort::Comp(u, _) | Sort::Borrow(u) = sort {
                max_u = max_u.max(*u);
            }
        }
        let target_ty = if max_u == 0 {
            "Type".to_string()
        } else {
            format!("Type {max_u}")
        };
        let _ = writeln!(
            body,
            "-- Canonical desugared record structure `{}`",
            sanitize_lean_comment(rec_name)
        );
        if param_binders.is_empty() {
            let _ = writeln!(body, "structure {ind_name} : {target_ty} where");
        } else {
            let _ = writeln!(
                body,
                "structure {ind_name} {} : {target_ty} where",
                param_binders.join(" ")
            );
        }
        let _ = writeln!(body, "  c_Mk ::");
        for i in 0..fields.len() {
            let _ = writeln!(body, "  f{i} : v{i}");
        }
        body.push('\n');
    }

    // 6b. Emit each SCC in dependency order.
    for scc in valid_sccs {
        if scc.iter().any(|n| !allowed.contains(n)) {
            continue;
        }
        if scc.len() > 1 {
            // Mutually recursive `:data` SCC (`BUG-X5`: detect non-uniform recursion or differing params!).
            let scc_set: BTreeSet<String> = scc.iter().cloned().collect();
            let first_params =
                obj.slots
                    .get(&SlotPath::from_dotted(&scc[0]))
                    .and_then(|s| match s {
                        ResolvedSlot::DataDecl { params, .. } => Some(params),
                        _ => None,
                    });
            let mut use_indices = false;
            for name in &scc {
                if let Some(ResolvedSlot::DataDecl { params, ctors, .. }) =
                    obj.slots.get(&SlotPath::from_dotted(name))
                    && (first_params != Some(params)
                        || data_decl_has_nonuniform_recursion(&scc_set, params, ctors))
                {
                    use_indices = true;
                    break;
                }
            }
            let mut block = String::from("mutual\n");
            let mut ok = true;
            for name in &scc {
                let sp = SlotPath::from_dotted(name);
                if let Some(ResolvedSlot::DataDecl { params, ctors, .. }) = obj.slots.get(&sp) {
                    match emit_data_decl_lean(
                        &env,
                        obj,
                        &allowed,
                        &structure_inds,
                        &indexed_inds,
                        name,
                        params,
                        ctors,
                        false,
                        use_indices,
                    ) {
                        Ok(src) => {
                            block.push_str(&src);
                        }
                        Err(e) => {
                            skipped.insert(name.clone(), e);
                            allowed.remove(name);
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                if use_indices {
                    for name in &scc {
                        if let Some(ResolvedSlot::DataDecl { params, .. }) =
                            obj.slots.get(&SlotPath::from_dotted(name))
                            && !params.is_empty()
                        {
                            indexed_inds.insert(name.clone(), params.len());
                        }
                    }
                }
                block.push_str("end\n\n");
                body.push_str(&block);
                exported_data.extend(scc);
            } else {
                for name in scc {
                    allowed.remove(&name);
                    skipped
                        .entry(name)
                        .or_insert_with(|| "member of unexportable mutual data group".into());
                }
            }
            continue;
        }

        let name = &scc[0];
        let sp = SlotPath::from_dotted(name);
        let Some(slot) = obj.slots.get(&sp) else {
            continue;
        };
        match slot {
            ResolvedSlot::DataDecl { params, ctors, .. } => {
                let is_self_rec = slot_deps.get(name).is_some_and(|ds| ds.contains(name));
                let emit_as_struct = !is_self_rec && ctors.len() == 1;
                let scc_set: BTreeSet<String> = std::iter::once(name.clone()).collect();
                let use_indices = is_self_rec
                    && !params.is_empty()
                    && data_decl_has_nonuniform_recursion(&scc_set, params, ctors);
                match emit_data_decl_lean(
                    &env,
                    obj,
                    &allowed,
                    &structure_inds,
                    &indexed_inds,
                    name,
                    params,
                    ctors,
                    emit_as_struct,
                    use_indices,
                ) {
                    Ok(src) => {
                        if emit_as_struct {
                            structure_inds.insert(name.clone());
                        } else if use_indices {
                            indexed_inds.insert(name.clone(), params.len());
                        }
                        body.push_str(&src);
                        body.push('\n');
                        exported_data.push(name.clone());
                    }
                    Err(e) => {
                        allowed.remove(name);
                        skipped.insert(name.clone(), e);
                    }
                }
            }
            ResolvedSlot::StructDecl { fields, .. } => {
                match emit_struct_decl_lean(
                    &env,
                    obj,
                    &allowed,
                    &structure_inds,
                    &indexed_inds,
                    name,
                    fields,
                ) {
                    Ok(src) => {
                        structure_inds.insert(name.clone());
                        body.push_str(&src);
                        body.push('\n');
                        exported_structs.push(name.clone());
                    }
                    Err(e) => {
                        allowed.remove(name);
                        skipped.insert(name.clone(), e);
                    }
                }
            }
            ResolvedSlot::Abstract { contract, .. } => {
                let mut exp = TermExporter::new(
                    &env,
                    Some(obj),
                    Some(&allowed),
                    &structure_inds,
                    &indexed_inds,
                );
                match exp.emit_term(contract, 0) {
                    Ok(ty_s) => {
                        let _ = writeln!(
                            body,
                            "-- Open abstract interface slot `{}`",
                            sanitize_lean_comment(name)
                        );
                        let _ = writeln!(body, "axiom {} : {ty_s}\n", slot_lean_name(name));
                        exported_abstracts.push(name.clone());
                    }
                    Err(e) => {
                        allowed.remove(name);
                        skipped.insert(name.clone(), e);
                    }
                }
            }
            ResolvedSlot::Term { contract, .. } => {
                let Some(elab) = elab_terms.get(name) else {
                    allowed.remove(name);
                    skipped.insert(name.clone(), "missing elaborated term".into());
                    continue;
                };
                let mut exp = TermExporter::new(
                    &env,
                    Some(obj),
                    Some(&allowed),
                    &structure_inds,
                    &indexed_inds,
                );
                let ct_whnf =
                    whnf(&env, contract, EXPORT_WHNF_FUEL).unwrap_or_else(|_| contract.clone());
                let is_lean_prop_alias = matches!(ct_whnf, Term::Sort(Sort::Comp(0, _)))
                    && exp.is_lean_prop_valued_type(elab);
                let is_prop = !is_lean_prop_alias && exp.is_lean_prop_valued_type(contract);
                let ty_res = if is_lean_prop_alias {
                    Ok("Prop".to_string())
                } else {
                    exp.emit_term(contract, 0)
                };
                let val_res = exp.emit_term(elab, 0);
                match (ty_res, val_res) {
                    (Ok(ty_s), Ok(val_s)) => {
                        let lname = slot_lean_name(name);
                        let _ = writeln!(body, "-- Slot `{}`", sanitize_lean_comment(name));
                        if is_prop {
                            let _ = writeln!(body, "theorem {lname} : {ty_s} :=\n  {val_s}\n");
                            theorem_names.push(lname);
                        } else {
                            let _ = writeln!(body, "def {lname} : {ty_s} :=\n  {val_s}\n");
                        }
                        exported_terms.push(name.clone());
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        allowed.remove(name);
                        skipped.insert(name.clone(), e);
                    }
                }
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "-- Auto-generated by `glam verify --export-lean` (object: {})",
        sanitize_lean_comment(module_label)
    );
    let _ = writeln!(
        out,
        "-- Pure erased dependent-type fragment for independent Lean 4.37.1 checking."
    );
    let _ = writeln!(
        out,
        "-- Substructurality boundary: QTT {{0, 1, ω}}, :linear/:unique modes, and structural"
    );
    let _ = writeln!(
        out,
        "-- &T borrows are enforced by glam-kernel (formalized in formal/lean/GlamKernel/)."
    );
    let _ = writeln!(
        out,
        "-- Exported: {} data, {} structs, {} abstracts, {} terms; skipped: {} host/deferred slots.",
        exported_data.len(),
        exported_structs.len(),
        exported_abstracts.len(),
        exported_terms.len(),
        skipped.len()
    );
    if !skipped.is_empty() {
        out.push_str("-- Skipped slots (honestly excluded rather than stubbed):\n");
        for (slot, reason) in &skipped {
            let _ = writeln!(
                out,
                "--   - {}: {}",
                sanitize_lean_comment(slot),
                sanitize_lean_comment(reason)
            );
        }
    }
    out.push('\n');
    out.push_str("set_option linter.unusedVariables false\n\n");
    out.push_str(GLAM_OBJECT_PRELUDE);
    out.push_str("\nnamespace GlamObjectExport\nnoncomputable section\n\n");
    if body.is_empty() {
        out.push_str("-- No pure erased dependent-type slots exported for this object.\n");
    } else {
        out.push_str(&body);
    }
    out.push_str("end\nend GlamObjectExport\n");
    if !theorem_names.is_empty() {
        out.push('\n');
        for thm in &theorem_names {
            let _ = writeln!(out, "#print axioms GlamObjectExport.{thm}");
        }
    }

    LeanObjectExport {
        lean_source: out,
        exported_data,
        exported_structs,
        exported_abstracts,
        exported_terms,
        skipped_slots: skipped.into_iter().collect(),
    }
}

/// Discover inductive names matched by `Term::Match` inside `root` so topological sorting places
/// matched inductives before functions that eliminate them.
fn collect_match_ind_deps(
    env: &Env,
    root: &Term,
    out_deps: &mut BTreeSet<String>,
    canonical_records: &mut BTreeMap<String, Vec<(String, Sort)>>,
) -> Result<(), String> {
    fn walk(
        env: &Env,
        locals: &mut Vec<(Usage, Term)>,
        term: &Term,
        depth: usize,
        out_deps: &mut BTreeSet<String>,
        canonical_records: &mut BTreeMap<String, Vec<(String, Sort)>>,
    ) -> Result<(), String> {
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        if matches!(term, Term::Let { .. }) {
            let mut pushed = 0usize;
            let mut cur = term;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                walk(env, locals, ty, depth + 1, out_deps, canonical_records)?;
                walk(env, locals, val, depth + 1, out_deps, canonical_records)?;
                locals.push((*mult, (**ty).clone()));
                pushed += 1;
                cur = body;
            }
            let r = walk(env, locals, cur, depth + 1, out_deps, canonical_records);
            for _ in 0..pushed {
                locals.pop();
            }
            return r;
        }
        match term {
            Term::Match {
                scrutinee,
                ret_ty,
                arms,
            } => {
                walk(
                    env,
                    locals,
                    scrutinee,
                    depth + 1,
                    out_deps,
                    canonical_records,
                )?;
                walk(env, locals, ret_ty, depth + 1, out_deps, canonical_records)?;
                let scrut_ty = infer_with_locals(env, locals, scrutinee)
                    .map_err(|e| format!("cannot infer Match scrutinee type: {e:?}"))?;
                let mut inner_ty = whnf(env, &scrut_ty, EXPORT_WHNF_FUEL)
                    .map_err(|e| format!("cannot normalize Match scrutinee: {e:?}"))?;
                let is_borrowed = matches!(inner_ty, Term::BorrowTy(_));
                if let Term::BorrowTy(ref inner) = inner_ty {
                    inner_ty = whnf(env, inner, EXPORT_WHNF_FUEL)
                        .map_err(|e| format!("cannot normalize BorrowTy scrutinee: {e:?}"))?;
                }
                let Term::DataTy {
                    name: ref data_name,
                    args: ref type_args,
                } = inner_ty
                else {
                    return Err("Match scrutinee did not reduce to DataTy".into());
                };
                if let Some(fields) = parse_canonical_record_data_name(data_name) {
                    canonical_records.entry(data_name.clone()).or_insert(fields);
                } else {
                    out_deps.insert(data_name.clone());
                }
                let decl = env
                    .get_inductive(data_name)
                    .ok_or_else(|| format!("inductive '{data_name}' not found"))?;
                let mut subst_budget = MAX_SUBST_NODES;
                for arm in arms {
                    let cdecl = decl
                        .ctors
                        .get(arm.ctor_idx)
                        .ok_or_else(|| format!("missing CtorDecl {}", arm.ctor_idx))?;
                    for (fi, (fm, ft)) in cdecl.fields.iter().enumerate() {
                        let inst = try_subst_params(ft, type_args, &mut subst_budget)?;
                        let shifted = inst.shift(fi as isize, 0);
                        let field_local = if is_borrowed
                            && !is_copyable_type_with_locals(env, locals, &shifted)
                        {
                            (Usage::Many, borrow_wrap(shifted))
                        } else {
                            (*fm, shifted)
                        };
                        locals.push(field_local);
                    }
                    let r = walk(
                        env,
                        locals,
                        &arm.body,
                        depth + 1,
                        out_deps,
                        canonical_records,
                    );
                    for _ in 0..cdecl.fields.len() {
                        locals.pop();
                    }
                    r?;
                }
                Ok(())
            }
            Term::Pi {
                mult,
                param_ty,
                body_ty,
                ..
            } => {
                walk(
                    env,
                    locals,
                    param_ty,
                    depth + 1,
                    out_deps,
                    canonical_records,
                )?;
                locals.push((*mult, (**param_ty).clone()));
                let r = walk(env, locals, body_ty, depth + 1, out_deps, canonical_records);
                locals.pop();
                r
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                walk(
                    env,
                    locals,
                    param_ty,
                    depth + 1,
                    out_deps,
                    canonical_records,
                )?;
                locals.push((*mult, (**param_ty).clone()));
                let r = walk(env, locals, body, depth + 1, out_deps, canonical_records);
                locals.pop();
                r
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                walk(env, locals, fst_ty, depth + 1, out_deps, canonical_records)?;
                locals.push((*fst_mult, (**fst_ty).clone()));
                let r = walk(env, locals, snd_ty, depth + 1, out_deps, canonical_records);
                locals.pop();
                r
            }
            Term::LetPair { pair, body } => {
                walk(env, locals, pair, depth + 1, out_deps, canonical_records)?;
                let pair_ty = infer_with_locals(env, locals, pair)
                    .map_err(|e| format!("cannot infer LetPair type: {e:?}"))?;
                let pair_whnf = whnf(env, &pair_ty, EXPORT_WHNF_FUEL)
                    .map_err(|e| format!("cannot normalize LetPair type: {e:?}"))?;
                let Term::Sigma {
                    fst_mult,
                    ref fst_ty,
                    ref snd_ty,
                } = pair_whnf
                else {
                    return Err("LetPair scrutinee did not reduce to Sigma".into());
                };
                locals.push((fst_mult, (**fst_ty).clone()));
                locals.push((Usage::Many, (**snd_ty).clone()));
                let r = walk(env, locals, body, depth + 1, out_deps, canonical_records);
                locals.pop();
                locals.pop();
                r
            }
            Term::Borrow { target, obs, cont } => {
                walk(env, locals, target, depth + 1, out_deps, canonical_records)?;
                let tgt_ty = infer_with_locals(env, locals, target)
                    .map_err(|e| format!("cannot infer Borrow target type: {e:?}"))?;
                let tgt_whnf =
                    whnf(env, &tgt_ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| tgt_ty.clone());
                locals.push((Usage::Many, borrow_wrap(tgt_whnf)));
                let r_obs = walk(env, locals, obs, depth + 1, out_deps, canonical_records);
                let obs_ty = infer_with_locals(env, locals, obs)
                    .map_err(|e| format!("cannot infer Borrow obs type: {e:?}"));
                locals.pop();
                r_obs?;
                let obs_ty = obs_ty?;
                locals.push((Usage::Many, tgt_ty));
                locals.push((Usage::Many, obs_ty));
                let r_cont = walk(env, locals, cont, depth + 1, out_deps, canonical_records);
                locals.pop();
                locals.pop();
                r_cont
            }
            other => other.try_visit_children(&mut |_, child| {
                walk(env, locals, child, depth + 1, out_deps, canonical_records)
            }),
        }
    }
    let mut locals = Vec::new();
    walk(env, &mut locals, root, 0, out_deps, canonical_records)
}

/// Detect whether any constructor of `DataDecl` recursively invokes any member of `scc_names`
/// with non-uniform parameter arguments (`args != [Var(k-1), ..., Var(0)]`) (`BUG-X5`).
fn data_decl_has_nonuniform_recursion(
    scc_names: &BTreeSet<String>,
    params: &[(Usage, Term)],
    ctors: &[CtorDecl],
) -> bool {
    let k = params.len();
    for c in ctors {
        for (_, fty) in &c.fields {
            let mut stack: Vec<(&Term, usize)> = vec![(fty, 0)];
            while let Some((t, d)) = stack.pop() {
                if let Term::DataTy { name, args } = t
                    && scc_names.contains(name)
                {
                    if args.len() != k {
                        return true;
                    }
                    for (i, a) in args.iter().enumerate() {
                        let expected = Term::Var(d + (k - 1 - i));
                        if a != &expected {
                            return true;
                        }
                    }
                }
                let _ = t.try_visit_children(&mut |delta, child| {
                    stack.push((child, d + delta));
                    Ok::<(), ()>(())
                });
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn emit_data_decl_lean(
    env: &Env,
    obj: &ResolvedObject,
    allowed: &BTreeSet<String>,
    structure_inds: &BTreeSet<String>,
    indexed_inds: &BTreeMap<String, usize>,
    name: &str,
    params: &[(Usage, Term)],
    ctors: &[CtorDecl],
    emit_as_struct: bool,
    use_indices: bool,
) -> Result<String, String> {
    let ind_name = slot_lean_name(name);
    let mut level = env.get_inductive(name).map_or(0, |d| d.level);

    let mut exp = TermExporter::new(env, Some(obj), Some(allowed), structure_inds, indexed_inds);
    let mut param_binders = Vec::with_capacity(params.len());
    let mut param_vars = Vec::with_capacity(params.len());
    for (i, (pm, pty)) in params.iter().enumerate() {
        if use_indices
            && let Ok(psort) = infer_with_locals(env, &exp.locals, pty)
            && let Ok(Term::Sort(s)) = whnf(env, &psort, EXPORT_WHNF_FUEL)
        {
            // When promoting a parameter into an index (`inductive F : (v : T) → Type u`),
            // Lean 4 requires `u >= level(sort(T))` (`Type : Type 1` => `u >= 1`).
            level = level.max(s.level());
        }
        let pt = exp.emit_term(pty, 0)?;
        let v = format!("v{i}");
        param_binders.push(format!("({v} : {pt})"));
        param_vars.push(v);
        exp.locals.push((*pm, pty.clone()));
    }

    let target_ty = if level == 0 {
        "Type".to_string()
    } else {
        format!("Type {level}")
    };

    let app_head = if param_vars.is_empty() {
        ind_name.clone()
    } else {
        format!("{ind_name} {}", param_vars.join(" "))
    };

    let mut out = String::new();
    if emit_as_struct && ctors.len() == 1 {
        let c = &ctors[0];
        let cname = ctor_lean_name(&c.name);
        let _ = writeln!(
            out,
            "-- Non-recursive single-ctor `:data` structure `{}`",
            sanitize_lean_comment(name)
        );
        if param_binders.is_empty() {
            let _ = writeln!(out, "structure {ind_name} : {target_ty} where");
        } else {
            let _ = writeln!(
                out,
                "structure {ind_name} {} : {target_ty} where",
                param_binders.join(" ")
            );
        }
        let _ = writeln!(out, "  {cname} ::");
        for (fi, (_, fty)) in c.fields.iter().enumerate() {
            let ft = exp.emit_term(fty, 0)?;
            let _ = writeln!(out, "  f{fi} : {ft}");
        }
        return Ok(out);
    }

    let _ = writeln!(
        out,
        "-- Inductive `:data` `{}`",
        sanitize_lean_comment(name)
    );
    if use_indices && !param_binders.is_empty() {
        let _ = writeln!(
            out,
            "inductive {ind_name} : {} → {target_ty} where",
            param_binders.join(" → ")
        );
        let binders_prefix = param_binders.join(" ");
        for c in ctors {
            let cname = ctor_lean_name(&c.name);
            if c.fields.is_empty() {
                let _ = writeln!(out, "  | {cname} {binders_prefix} : {app_head}");
            } else {
                let mut ftys = Vec::with_capacity(c.fields.len());
                for (_, fty) in &c.fields {
                    ftys.push(exp.emit_term(fty, 0)?);
                }
                let _ = writeln!(
                    out,
                    "  | {cname} {binders_prefix} : {} → {app_head}",
                    ftys.join(" → ")
                );
            }
        }
    } else {
        if param_binders.is_empty() {
            let _ = writeln!(out, "inductive {ind_name} : {target_ty} where");
        } else {
            let _ = writeln!(
                out,
                "inductive {ind_name} {} : {target_ty} where",
                param_binders.join(" ")
            );
        }
        for c in ctors {
            let cname = ctor_lean_name(&c.name);
            if c.fields.is_empty() {
                let _ = writeln!(out, "  | {cname} : {app_head}");
            } else {
                let mut ftys = Vec::with_capacity(c.fields.len());
                for (_, fty) in &c.fields {
                    ftys.push(exp.emit_term(fty, 0)?);
                }
                let _ = writeln!(out, "  | {cname} : {} → {app_head}", ftys.join(" → "));
            }
        }
    }
    Ok(out)
}

fn emit_struct_decl_lean(
    env: &Env,
    obj: &ResolvedObject,
    allowed: &BTreeSet<String>,
    structure_inds: &BTreeSet<String>,
    indexed_inds: &BTreeMap<String, usize>,
    name: &str,
    fields: &[(String, Term)],
) -> Result<String, String> {
    let ind_name = slot_lean_name(name);
    let level = env.get_inductive(name).map_or(0, |d| d.level);
    let target_ty = if level == 0 {
        "Type".to_string()
    } else {
        format!("Type {level}")
    };

    let mut exp = TermExporter::new(env, Some(obj), Some(allowed), structure_inds, indexed_inds);
    let mut ftys = Vec::with_capacity(fields.len());
    for (_, fty) in fields {
        ftys.push(exp.emit_term(fty, 0)?);
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "-- Extensible `:struct` structure `{}`",
        sanitize_lean_comment(name)
    );
    let _ = writeln!(out, "structure {ind_name} : {target_ty} where");
    let _ = writeln!(out, "  c_Mk ::");
    for (fi, fty) in ftys.iter().enumerate() {
        let _ = writeln!(out, "  f{fi} : {fty}");
    }
    Ok(out)
}

/// Build the complete multi-file Lean 4.37.1 verification package for a verified object & `VCSet`.
pub fn build_lean_export_package(
    obj: &ResolvedObject,
    vcs: &VCSet,
    project_label: &str,
    ref_label: &str,
    spec_hash_uri: &str,
) -> LeanExportPackage {
    let label = format!("{project_label}/{ref_label}");
    let hoare_vcs = export_vc_set_to_lean(
        vcs,
        &LeanExportConfig {
            module_name: label.clone(),
            emit_print_axioms: true,
        },
    );
    let object_terms = export_resolved_object_to_lean(obj, &label);
    let exported_slot_total = object_terms.exported_data.len()
        + object_terms.exported_structs.len()
        + object_terms.exported_abstracts.len()
        + object_terms.exported_terms.len();
    let readme = format!(
        "# Independent Lean 4 Verification Export (`{label}`)\n\n\
         - **Spec Hash:** `{spec_hash_uri}`\n\
         - **Lean Toolchain:** `{LEAN_TOOLCHAIN_VERSION}` (zero external dependencies / no Mathlib)\n\
         - **Hoare / QF_ABV VC Theorems (`HoareVCs.lean`):** {}\n\
         - **Erased Dependent-Type Slots (`ObjectTerms.lean`):** {} exported ({} data, {} structs, {} abstracts, {} terms), {} skipped\n\n\
         ## Independent Verification Commands\n\n\
         ```bash\n\
         lean HoareVCs.lean\n\
         lean ObjectTerms.lean\n\
         ```\n\n\
         ## Substructurality Boundary\n\n\
         Lean 4 independently verifies all bitvector/memory Hoare VCs (`bv_decide` / `grind` / `rfl`)\n\
         and all pure erased dependent-type definitions, inductive schemas, and propositional `Eq` proofs.\n\
         QTT `{{0, 1, ω}}`, `:linear`/`:unique` modes, and structural `&T` borrow non-escape are checked\n\
         by `glam-kernel`, whose metatheory is machine-checked in `formal/lean/GlamKernel/`.\n",
        hoare_vcs.theorems.len(),
        exported_slot_total,
        object_terms.exported_data.len(),
        object_terms.exported_structs.len(),
        object_terms.exported_abstracts.len(),
        object_terms.exported_terms.len(),
        object_terms.skipped_slots.len(),
    );
    LeanExportPackage {
        toolchain: format!("{LEAN_TOOLCHAIN_VERSION}\n"),
        hoare_vcs,
        object_terms,
        readme,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use glam_eval::std_eval_env;
    use glam_obj::{CheckCache, SpecNode, SpecStore, check_object, parse_tx_sexpr};

    use super::*;
    use crate::hoare::{FnLogAddBug, build_fn_log_add};

    fn load_and_check_stdlib(rel_path: &str) -> ResolvedObject {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel_path);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let doc =
            parse_tx_sexpr(&src).unwrap_or_else(|e| panic!("parse {}: {e:?}", path.display()));
        let mut store = SpecStore::new();
        let needs_base = doc.delta.clauses.iter().any(|c| {
            matches!(
                c.kind,
                glam_obj::ClauseKind::Override { .. } | glam_obj::ClauseKind::Replace { .. }
            ) && c.path == SlotPath::from_dotted("META.doc.summary")
        });
        let mut parents = Vec::new();
        if needs_base {
            let base_doc =
                parse_tx_sexpr(r#"(:tx (:introduce META.doc.summary : :Str = "base"))"#).unwrap();
            let base_sh = store.insert(SpecNode {
                parents: base_doc.delta.add_parents,
                clauses: base_doc.delta.clauses,
            });
            if rel_path == "stdlib/logic.glam" {
                parents.push(glam_obj::ParentEdge::static_parent(base_sh));
            } else {
                let logic_path =
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/logic.glam");
                let logic_src = std::fs::read_to_string(&logic_path).unwrap();
                let logic_doc = parse_tx_sexpr(&logic_src).unwrap();
                let mut logic_parents = vec![glam_obj::ParentEdge::static_parent(base_sh)];
                logic_parents.extend(logic_doc.delta.add_parents);
                let logic_sh = store.insert(SpecNode {
                    parents: logic_parents,
                    clauses: logic_doc.delta.clauses,
                });
                parents.push(glam_obj::ParentEdge::static_parent(logic_sh));
            }
        }
        parents.extend(doc.delta.add_parents);
        let sh = store.insert(SpecNode {
            parents,
            clauses: doc.delta.clauses,
        });
        let env = std_eval_env();
        let mut cache = CheckCache::new();
        check_object(&mut store, &mut cache, &env, sh)
            .unwrap_or_else(|e| panic!("check {}: {e:?}", path.display()))
            .resolved
    }

    fn maybe_dump_lean(filename: &str, content: &str) {
        if let Ok(dir) = std::env::var("GLAM_DUMP_LEAN_TEST_DIR") {
            let p = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&p);
            let _ = std::fs::write(p.join(filename), content);
        }
    }

    #[test]
    fn lean_ident_bijection_and_comment_sanitization() {
        // Collision-freedom across punctuation, underscores, keywords, and unicode.
        let cases = [
            "a.b", "a_b", "a-b", "a_2e_b", "a_5f_b", "def", "theorem", "match", "rec", "where",
            "λ", "",
        ];
        let mut seen = BTreeSet::new();
        for c in cases {
            let esc = lean_escape_ident(c);
            assert!(
                esc.chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_'),
                "non-ASCII/invalid char in escaped ident '{esc}' from '{c}'"
            );
            assert!(
                seen.insert(esc.clone()),
                "collision in lean_escape_ident for '{c}' -> '{esc}'"
            );
        }

        // Comment breakout injection must be neutralized.
        let hostile = "evil\n-/ axiom bad : False /-\r\nnext";
        let clean = sanitize_lean_comment(hostile);
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\r'));
        assert!(!clean.contains("-/"));
        assert!(!clean.contains("/-"));
    }

    #[test]
    fn lean_vc_export_covers_hoare_qfabv_alignment_and_deep_spines() {
        // 1. Scenario A `fn_log_add` (align=16) exports all VCs with `#print axioms`.
        let (frag, _pool) = build_fn_log_add(16, FnLogAddBug::None);
        let exp = export_vc_set_to_lean(&frag.vcs, &LeanExportConfig::default());
        assert_eq!(exp.theorems.len(), frag.vcs.len());
        assert!(exp.lean_source.contains("import Std.Tactic.BVDecide"));
        assert!(exp.lean_source.contains("macro \"glam_vc_prove\""));
        assert!(exp.lean_source.contains("#print axioms GlamHoareExport."));
        assert!(!exp.lean_source.contains("sorry"));

        // 2. QF_ABV memory + non-pow2 + align=0 + bitwise/shift/cmp VCs.
        let sp = SymExpr::Sym("sp".into());
        let ptr = SymExpr::Sym("ptr".into());
        let val = SymExpr::Sym("val".into());
        let m0 = SymMem::Init("mem".into());
        let m1 = SymMem::store(m0, sp.clone(), val.clone());
        let mut vcs = VCSet::new();
        vcs.push(VerificationCondition::new(
            "mem_alias_load",
            vec![Pred::eq(ptr.clone(), sp.clone())],
            Pred::eq(SymExpr::select(m1, ptr), val),
        ));
        vcs.push(VerificationCondition::new(
            "non_pow2_align3",
            vec![Pred::eq(SymExpr::Sym("k".into()), SymExpr::Const(9))],
            Pred::aligned(SymExpr::Sym("k".into()), 3),
        ));
        vcs.push(VerificationCondition::new(
            "align_zero_false",
            vec![Pred::aligned(SymExpr::Sym("z".into()), 0)],
            Pred::eq(SymExpr::Sym("z".into()), SymExpr::Const(1)),
        ));
        vcs.push(VerificationCondition::new(
            "ops_mix",
            vec![Pred::eq(SymExpr::Sym("a".into()), SymExpr::Sym("b".into()))],
            Pred::And(vec![
                Pred::ULe(SymExpr::Sym("a".into()), SymExpr::Sym("b".into())),
                Pred::SLe(SymExpr::Sym("a".into()), SymExpr::Sym("b".into())),
                Pred::Not(Box::new(Pred::ULt(
                    SymExpr::Sym("a".into()),
                    SymExpr::Sym("b".into()),
                ))),
                Pred::Not(Box::new(Pred::SLt(
                    SymExpr::Sym("a".into()),
                    SymExpr::Sym("b".into()),
                ))),
                Pred::eq(
                    SymExpr::AShr(SymExpr::Sym("a".into()).into(), SymExpr::Const(3).into()),
                    SymExpr::AShr(SymExpr::Sym("b".into()).into(), SymExpr::Const(3).into()),
                ),
            ]),
        ));
        let exp2 = export_vc_set_to_lean(&vcs, &LeanExportConfig::default());
        assert_eq!(exp2.theorems.len(), 4);
        assert!(exp2.theorems.iter().any(|t| t.uses_memory));
        assert!(exp2.lean_source.contains("memStore"));
        assert!(exp2.lean_source.contains("% 3#64"));
        assert!(exp2.lean_source.contains("BitVec.sshiftRight'"));
        assert!(exp2.lean_source.contains("(_h0 : False)"));
        maybe_dump_lean("qfabv_mix.lean", &exp2.lean_source);

        // 3. Deep 2,000-node SymExpr spine must NOT stack-overflow!
        let mut deep = SymExpr::Sym("x".into());
        for _ in 0..2_000 {
            deep = SymExpr::Xor(Box::new(deep), Box::new(SymExpr::Const(1)));
        }
        let deep_vc = VerificationCondition::new("deep_xor", vec![], Pred::Eq(deep.clone(), deep));
        let (thm, uses_mem) = vc_to_lean_theorem(&deep_vc, "vc_deep");
        assert!(!uses_mem);
        assert!(thm.contains("theorem vc_deep"));

        // 4. Deep 2,000-node Term::Let spine must NOT stack-overflow!
        let mut deep_let = Term::Var(0);
        for _ in 0..2_000 {
            deep_let = Term::let_in(
                Usage::Many,
                Term::IntTy(IntKind::U64),
                Term::IntVal(IntKind::U64, 1),
                deep_let,
            );
        }
        let lean_let = export_erased_term_to_lean(&deep_let, None).expect("deep let export");
        assert!(lean_let.starts_with("(let v0 : (BitVec 64) := (1#64);"));
    }

    #[test]
    fn lean_object_export_covers_real_stdlib_modules_cleanly() {
        // 1. `stdlib/arith.glam`: Option, U128, exact arithmetic + synthesized Abelian proofs!
        let arith = load_and_check_stdlib("stdlib/arith.glam");
        let arith_exp = export_resolved_object_to_lean(&arith, "stdlib/arith");
        assert!(
            arith_exp.skipped_slots.is_empty(),
            "arith.glam should export 100% cleanly, skipped: {:?}",
            arith_exp.skipped_slots
        );
        assert!(arith_exp.exported_data.iter().any(|s| s == "Option"));
        assert!(arith_exp.exported_structs.iter().any(|s| s == "U128"));
        assert!(
            arith_exp
                .exported_terms
                .iter()
                .any(|s| s == "exact.thm_exact_comm")
        );
        assert!(arith_exp.lean_source.contains("theorem slot_exact_2e_thm"));
        assert!(arith_exp.lean_source.contains("Glam.eqSubstProp"));
        maybe_dump_lean("stdlib_arith.lean", &arith_exp.lean_source);

        // 2. `stdlib/units_stress.glam`: dependent units-of-measure & Abelian EqSubst proofs!
        let units = load_and_check_stdlib("stdlib/units_stress.glam");
        let units_exp = export_resolved_object_to_lean(&units, "stdlib/units_stress");
        assert!(
            units_exp.skipped_slots.is_empty(),
            "units_stress.glam should export 100% cleanly, skipped: {:?}",
            units_exp.skipped_slots
        );
        assert!(units_exp.lean_source.contains("Glam.eqSubst"));
        maybe_dump_lean("stdlib_units.lean", &units_exp.lean_source);

        // 3. `stdlib/logic.glam`: recursive inductive VC AST (Expr, Mem, Pred, PredList, VC, VCList)!
        let logic = load_and_check_stdlib("stdlib/logic.glam");
        let logic_exp = export_resolved_object_to_lean(&logic, "stdlib/logic");
        assert!(
            logic_exp.skipped_slots.is_empty(),
            "logic.glam should export 100% cleanly, skipped: {:?}",
            logic_exp.skipped_slots
        );
        assert!(logic_exp.exported_data.len() >= 6);
        maybe_dump_lean("stdlib_logic.lean", &logic_exp.lean_source);

        // 4. `stdlib/ranged_int_stress.glam` & `stdlib/substructural_stress.glam`: pure erased export!
        let ranged = load_and_check_stdlib("stdlib/ranged_int_stress.glam");
        let ranged_exp = export_resolved_object_to_lean(&ranged, "stdlib/ranged_int_stress");
        assert!(
            !ranged_exp.exported_terms.is_empty(),
            "ranged_int_stress.glam should export terms"
        );
        maybe_dump_lean("stdlib_ranged.lean", &ranged_exp.lean_source);
        let substruct = load_and_check_stdlib("stdlib/substructural_stress.glam");
        let substruct_exp =
            export_resolved_object_to_lean(&substruct, "stdlib/substructural_stress");
        assert!(
            !substruct_exp.exported_terms.is_empty(),
            "substructural_stress.glam should export terms"
        );
        maybe_dump_lean("stdlib_substruct.lean", &substruct_exp.lean_source);
    }

    #[test]
    fn audit_h3_lean_export_parity_x1_through_x6() {
        let src = r#"(:tx
          (:data :linear Inner () (MkInner ($ :U64)))
          (:data :linear Outer () (MkOuter (! (:Data ^Inner))))
          (:abstract read_inner : (:pi (($b : (:& (:Data Inner)))) :U64))
          (:abstract consume_outer : (:pi ((!o : (:Data Outer))) :U64))

          ;; BUG-X1 + BUG-X6: Nested borrowed Match + explicit Borrow let annotations
          (:introduce x1_nested_borrow : (:pi ((!o : (:Data Outer))) :U64) =
            (:lam ((!o : (:Data Outer)))
              (:borrow !o as &bo ($v : :U64)
                (:match &bo Outer :U64
                  (:arm MkOuter (&bi) (read_inner &bi)))
                (:u64.add.wrap $v (consume_outer !o)))))

          ;; BUG-X2: Multi-param DataDecl substitution without De Bruijn capture
          (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0)))
            (MkPair2 ($ ~A) ($ ~B)))
          (:introduce x2_swap :
            (:pi ((~X : (:Type 0)) (~Y : (:Type 0)) ($p : (:Data Pair2 ~Y ~X)))
              (:Data Pair2 ~X ~Y)) =
            (:lam ((~X : (:Type 0)) (~Y : (:Type 0)) ($p : (:Data Pair2 ~Y ~X)))
              (:match $p Pair2 (:Data Pair2 ~X ~Y)
                (:arm MkPair2 ($y $x) (:ctor Pair2.MkPair2 (:type-args ~X ~Y) $x $y)))))

          ;; BUG-X3: Structure-eta Refl proofs on :Record and :struct!
          (:struct Point (x : :U64) (y : :U64))
          (:introduce x3_rec_eta :
            (:pi (($r : (:Record (a :U64) (b :Bool))))
              (:Eq (:Record (a :U64) (b :Bool))
                (:record (a (:proj $r a)) (b (:proj $r b)))
                $r)) =
            (:lam (($r : (:Record (a :U64) (b :Bool))))
              (:refl (:Record (a :U64) (b :Bool)) $r)))
          (:introduce x3_struct_eta :
            (:pi (($p : Point))
              (:Eq Point
                (:new Point
                  (x (:proj $p x))
                  (y (:proj $p y)))
                $p)) =
            (:lam (($p : Point)) (:refl Point $p)))

          ;; BUG-X4: Borrow -> Prop Comp(0) type alias and theorem
          (:introduce x4_prop_alias : (:Comp 0) =
            (:pi (($b : (:& :U64))) (:Eq :U64 0 0)))
          (:introduce x4_prop_thm : x4_prop_alias =
            (:lam (($b : (:& :U64))) (:refl :U64 0)))

          ;; BUG-X5: Non-uniform recursive DataDecl (nested type arg) + match
          (:data Nested ((~A : (:Type 0)))
            (Leaf ($ ~A))
            (Nest ($ (:Data ^Nested (:Data ^Pair2 ~A ~A)))))
          (:introduce x5_is_leaf : (:pi ((~A : (:Type 0)) ($n : (:Data Nested ~A))) :Bool) =
            (:lam ((~A : (:Type 0)) ($n : (:Data Nested ~A)))
              (:match $n Nested :Bool
                (:arm Leaf ($a) :true)
                (:arm Nest ($m) :false))))

          ;; BUG-X6: Prop-Sigma (Exists) LetPair elimination producing Prop
          (:introduce x6_exists_elim :
            (:pi (($e : (:sigma ($p : (:Eq :U64 0 0)) (:Eq :U64 1 1))))
              (:Eq :U64 1 1)) =
            (:lam (($e : (:sigma ($p : (:Eq :U64 0 0)) (:Eq :U64 1 1))))
              (:let-pair ($p $q) $e $q)))
        )"#;
        let doc = parse_tx_sexpr(src).expect("parse x1..x6 tx");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("glam-kernel check x1..x6");
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit/h3_x1_x6");
        maybe_dump_lean("audit_h3_x1_x6.lean", &exp.lean_source);
        assert!(
            exp.skipped_slots.is_empty(),
            "BUG-X1..X6 test object must export 100% cleanly, skipped: {:?}",
            exp.skipped_slots
        );
        assert!(exp.lean_source.contains("structure slot_Point"));
        assert!(
            exp.lean_source
                .contains("def slot_x4_5f_prop_5f_alias : Prop")
        );
        assert!(exp.lean_source.contains("theorem slot_x4_5f_prop_5f_thm"));
        assert!(
            exp.lean_source
                .contains("inductive slot_Nested : (v0 : Type) → Type 1")
        );
    }
}
