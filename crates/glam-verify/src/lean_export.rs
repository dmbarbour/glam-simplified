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

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;

use glam_hash::{CanonicalHasher, Digest, GoalHash};
#[cfg(test)]
use glam_kernel::IntKind;
use glam_kernel::{
    BuiltinId, CtorDecl, DEFAULT_WHNF_FUEL, Env, GlobalKey, KernelSortTable, LocalEntry,
    MAX_SUBST_NODES, PrimOp, Sort, Term, Usage, WrapArithOp, check_with_sorts, infer_with_ctx,
    infer_with_locals, infer_with_sorts, is_copyable_type_with_ctx, whnf,
};
use glam_obj::abelian::proof_builtin_decl;
use glam_obj::infer::{
    IndGroupItem, canonical_record_inductive_spec, parse_canonical_record_data_name,
    partition_inductives_by_scc, try_subst_params, try_subst_params_under_binders,
};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::vc::{Pred, SymExpr, SymMem, VCSet, VerificationCondition};

/// Pinned Lean 4 toolchain matching `formal/lean/lean-toolchain`.
pub const LEAN_TOOLCHAIN_VERSION: &str = "leanprover/lean4:v4.37.1";

const MAX_TERM_EXPORT_DEPTH: usize = 128;
const MAX_SLOT_EXPORT_WORK: usize = 65_536;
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

/// Validate a Lean 4 theorem identifier; preserves clean ASCII identifiers (e.g. `vc_000_foo`)
/// and escapes anything invalid, empty, or matching a Lean 4 keyword (`R15-S4-06`).
fn sanitize_lean_theorem_name(raw: &str) -> String {
    const LEAN_KEYWORDS: &[&str] = &[
        "abbrev",
        "attribute",
        "axiom",
        "by",
        "calc",
        "catch",
        "class",
        "def",
        "deriving",
        "do",
        "elab",
        "else",
        "end",
        "example",
        "exists",
        "export",
        "extends",
        "false",
        "False",
        "finally",
        "for",
        "forall",
        "from",
        "fun",
        "have",
        "hiding",
        "if",
        "import",
        "in",
        "inductive",
        "infix",
        "infixl",
        "infixr",
        "instance",
        "lemma",
        "let",
        "local",
        "macro",
        "macro_rules",
        "match",
        "mut",
        "mutual",
        "namespace",
        "nomatch",
        "noncomputable",
        "notation",
        "opaque",
        "open",
        "partial",
        "postfix",
        "prefix",
        "private",
        "Prop",
        "protected",
        "renaming",
        "return",
        "scoped",
        "section",
        "set_option",
        "show",
        "sorry",
        "Sort",
        "structure",
        "syntax",
        "tactic",
        "then",
        "theorem",
        "true",
        "True",
        "try",
        "Type",
        "unless",
        "unsafe",
        "variable",
        "where",
        "while",
        "with",
        "universe",
    ];
    let bytes = raw.as_bytes();
    let valid_ident = !bytes.is_empty()
        && bytes[0].is_ascii_alphabetic()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
        && !LEAN_KEYWORDS.contains(&raw);
    if valid_ident {
        raw.to_string()
    } else {
        format!("vc_{}", lean_escape_ident(raw))
    }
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
    let safe_name = sanitize_lean_theorem_name(theorem_name);
    let relevant = vc.relevant_assumptions();
    let mut bv_vars = BTreeSet::new();
    let mut mem_vars = BTreeSet::new();
    collect_vc_vars_iter(&relevant, &vc.goal, &mut bv_vars, &mut mem_vars);
    let uses_memory = !mem_vars.is_empty();

    let mut out = String::new();
    let _ = writeln!(out, "-- VC: {}", sanitize_lean_comment(&vc.name));
    let _ = writeln!(out, "-- GoalHash: {}", vc.goal_hash());
    let _ = write!(out, "theorem {safe_name}");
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

abbrev quot.{u} (A : Sort u) (r : A → A → Prop) : Sort u := Quot r

abbrev quotMk.{u} (A : Sort u) (r : A → A → Prop) (a : A) : Quot r := Quot.mk r a

abbrev quotLift.{u, v} (A : Sort u) (r : A → A → Prop) (B : Sort v) (f : A → B)
    (h : ∀ a b, r a b → f a = f b) (q : Quot r) : B := Quot.lift f h q

theorem quotInd.{u} (A : Sort u) (r : A → A → Prop) (P : Quot r → Prop)
    (h : ∀ a, P (Quot.mk r a)) (q : Quot r) : P q := Quot.ind h q

theorem quotSound.{u} (A : Sort u) (r : A → A → Prop) (a b : A)
    (h : r a b) : Quot.mk r a = Quot.mk r b := Quot.sound h

theorem funExt.{u, v} (A : Sort u) (B : A → Sort v) (f g : (x : A) → B x)
    (h : ∀ x, f x = g x) : f = g := funext h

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
  let rec go (rem i : Nat) (acc : ByteArray) : ByteArray :=
    match rem with
    | 0 => acc
    | rem' + 1 => go rem' (i + 1) (acc.push (UInt8.ofNat ((v.toNat >>> (8 * i)) % 256)))
  go nbytes 0 b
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
        Sort::Val(u, _) | Sort::Comp(u, _) | Sort::Borrow(u) => format!("(Type {u})"),
    }
}

/// Iterative check: returns `true` iff `term` contains any free de Bruijn variable strictly
/// below `cutoff` (`idx < cutoff` at binder depth 0). Used to identify non-dependent indices in
/// multi-index GADTs (`R1V-S4-02`).
fn term_mentions_any_below(term: &Term, cutoff: usize) -> bool {
    if cutoff == 0 {
        return false;
    }
    let mut stack: Vec<(usize, &Term)> = vec![(0, term)];
    while let Some((depth, cur)) = stack.pop() {
        if let Term::Var(idx) = cur
            && *idx >= depth
            && *idx - depth < cutoff
        {
            return true;
        }
        let _ = cur.try_visit_children(&mut |delta, ch| {
            stack.push((depth + delta, ch));
            Ok::<(), ()>(())
        });
    }
    false
}

/// One projection/injection step down an index-disjointness witness (`R2V-S4-01`).
#[derive(Debug, Clone)]
enum InjectStep {
    /// Structure field projection (`congrArg (fun x => x.f{fi}) h_absurd`) — immune to preceding `Prop` fields.
    StructField(usize),
    /// Non-dependent `PSigma` projection (`congrArg (fun x => x.fst/snd) h_absurd`) — immune to `Prop` `fst`.
    PairField(bool),
    /// Non-structure `inductive` `injection` skipping `skip` preceding non-`Prop` fields.
    InjectSkip(usize),
}

impl InjectStep {
    fn write_lean(&self, out: &mut String) {
        match *self {
            Self::StructField(fi) => {
                let _ = write!(
                    out,
                    "have h_absurd := congrArg (fun x => x.f{fi}) h_absurd; "
                );
            }
            Self::PairField(is_snd) => {
                let field = if is_snd { "snd" } else { "fst" };
                let _ = write!(
                    out,
                    "have h_absurd := congrArg (fun x => x.{field}) h_absurd; "
                );
            }
            Self::InjectSkip(skip) => {
                out.push_str("injection h_absurd with ");
                for _ in 0..skip {
                    out.push_str("_ ");
                }
                out.push_str("h_absurd; ");
            }
        }
    }
}

/// Certified discharge strategy for an omitted indexed-`Match` constructor arm (`R1V-S4-02`, `R2V-S4-01`).
#[derive(Debug, Clone)]
enum IndexDisjoint {
    TopNoMatch,
    TopDecide,
    TopBytesDecide,
    NestedCases,
    /// Outermost-last sequence of projection/injection steps down to a `String`/`BitVec` mismatch.
    NestedInject(Vec<InjectStep>),
    /// Outermost-last sequence of projection/injection steps down to a `ByteArray` mismatch.
    NestedBytesInject(Vec<InjectStep>),
}

impl IndexDisjoint {
    fn to_lean_discharge(&self) -> String {
        match self {
            Self::TopNoMatch => "(nomatch h_absurd)".into(),
            Self::TopDecide => "(False.elim (absurd h_absurd (by decide)))".into(),
            Self::TopBytesDecide => {
                "(False.elim (absurd (congrArg (fun b => b.data.toList) h_absurd) (by decide)))"
                    .into()
            }
            Self::NestedCases => "(False.elim (by cases h_absurd))".into(),
            Self::NestedInject(path) => {
                let mut steps = String::new();
                for step in path.iter().rev() {
                    step.write_lean(&mut steps);
                }
                format!("(False.elim (by {steps}exact absurd h_absurd (by decide)))")
            }
            Self::NestedBytesInject(path) => {
                let mut steps = String::new();
                for step in path.iter().rev() {
                    step.write_lean(&mut steps);
                }
                format!(
                    "(False.elim (by {steps}exact absurd (congrArg (fun b => b.data.toList) h_absurd) (by decide)))"
                )
            }
        }
    }
}

fn proof_builtin_to_lean(b: BuiltinId) -> Option<String> {
    Some(match b {
        BuiltinId::EqSubst => "Glam.eqSubst".into(),
        BuiltinId::EqSubstProp => "Glam.eqSubstProp".into(),
        BuiltinId::Quot => "Glam.quot".into(),
        BuiltinId::QuotMk => "Glam.quotMk".into(),
        BuiltinId::QuotLift => "Glam.quotLift".into(),
        BuiltinId::QuotInd => "Glam.quotInd".into(),
        BuiltinId::QuotSound => "Glam.quotSound".into(),
        BuiltinId::FunExt | BuiltinId::FunExtZero => "Glam.funExt".into(),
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

/// Iterative (`O(1)` call stack) Tarjan's strongly connected components algorithm returning SCCs
/// in reverse topological order (dependencies appear BEFORE dependents). Deterministic via
/// `BTreeMap`/`BTreeSet` (`R15-S4-03`).
fn tarjan_sccs(nodes: &[String], deps: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
    struct Frame<'a> {
        v: &'a str,
        neighbors: Vec<&'a str>,
        next_idx: usize,
    }

    let node_set: BTreeSet<&str> = nodes.iter().map(String::as_str).collect();
    let mut index: usize = 0;
    let mut indices: HashMap<&str, usize> = HashMap::new();
    let mut lowlink: HashMap<&str, usize> = HashMap::new();
    let mut on_stack: BTreeSet<&str> = BTreeSet::new();
    let mut tarjan_stack: Vec<&str> = Vec::new();
    let mut sccs: Vec<Vec<String>> = Vec::new();
    let mut call_stack: Vec<Frame<'_>> = Vec::new();

    for n in nodes {
        let root = n.as_str();
        if indices.contains_key(root) {
            continue;
        }
        indices.insert(root, index);
        lowlink.insert(root, index);
        index += 1;
        tarjan_stack.push(root);
        on_stack.insert(root);
        let neighbors = deps
            .get(root)
            .map(|adj| {
                adj.iter()
                    .map(String::as_str)
                    .filter(|w| node_set.contains(*w))
                    .collect()
            })
            .unwrap_or_default();
        call_stack.push(Frame {
            v: root,
            neighbors,
            next_idx: 0,
        });

        while let Some(frame) = call_stack.last_mut() {
            if frame.next_idx < frame.neighbors.len() {
                let w = frame.neighbors[frame.next_idx];
                frame.next_idx += 1;
                if !indices.contains_key(w) {
                    indices.insert(w, index);
                    lowlink.insert(w, index);
                    index += 1;
                    tarjan_stack.push(w);
                    on_stack.insert(w);
                    let w_neighbors = deps
                        .get(w)
                        .map(|adj| {
                            adj.iter()
                                .map(String::as_str)
                                .filter(|u| node_set.contains(*u))
                                .collect()
                        })
                        .unwrap_or_default();
                    call_stack.push(Frame {
                        v: w,
                        neighbors: w_neighbors,
                        next_idx: 0,
                    });
                } else if on_stack.contains(w) {
                    let iw = indices[w];
                    let lv = lowlink.get_mut(frame.v).unwrap();
                    if iw < *lv {
                        *lv = iw;
                    }
                }
            } else {
                let v = frame.v;
                call_stack.pop();
                if lowlink[v] == indices[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(w);
                        scc.push(w.to_string());
                        if w == v {
                            break;
                        }
                    }
                    scc.sort();
                    sccs.push(scc);
                }
                if let Some(parent) = call_stack.last() {
                    let lv = lowlink[v];
                    let lp = lowlink.get_mut(parent.v).unwrap();
                    if lv < *lp {
                        *lp = lv;
                    }
                }
            }
        }
    }
    sccs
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

    // Insert `Abstract` and `Term` slot declarations BEFORE `register_inductive_group`, keeping
    // ONLY type-alias contracts transparent during registration (exact parity with `cache.rs` so
    // deep value DAGs like `t0..t30` never exhaust `mentions_target` fuel during registration!).
    let mut deferred_transparent: Vec<(String, Term, Term)> = Vec::new();
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        match slot {
            ResolvedSlot::Abstract { contract, .. } => {
                env.insert_opaque(GlobalKey::Slot(sym), contract.clone());
            }
            ResolvedSlot::Term { contract, .. } => {
                if let Some(elab) = slot.elaborate_term(sp) {
                    if glam_obj::infer::is_type_alias_contract(contract) {
                        env.insert_transparent(GlobalKey::Slot(sym), contract.clone(), elab);
                    } else {
                        env.insert_opaque(GlobalKey::Slot(sym.clone()), contract.clone());
                        deferred_transparent.push((sym, contract.clone(), elab));
                    }
                } else {
                    env.insert_opaque(GlobalKey::Slot(sym), contract.clone());
                }
            }
            ResolvedSlot::DataDecl { .. } | ResolvedSlot::StructDecl { .. } => {}
        }
    }

    // Register all `DataDecl` and `StructDecl` slots in reverse-topological SCC order using
    // `glam_obj::infer::partition_inductives_by_scc` (`H2`), computing per-field substructural
    // usages via `build_pre_mode_env` so `check_with_sorts` matches `glam-obj` (`R1H-HA-05`)!
    let mut data_items: Vec<IndGroupItem> = Vec::new();
    let mut nominal_structs: Vec<(String, glam_kernel::ResourceMode)> = Vec::new();
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        match slot {
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                is_prop,
                mode,
                ..
            } => {
                data_items.push(
                    glam_kernel::InductiveSpec::new(sym, params.clone(), ctors.clone(), *mode)
                        .with_indices(indices.clone())
                        .with_prop(*is_prop),
                );
            }
            ResolvedSlot::StructDecl { mode, .. } => {
                nominal_structs.push((sym, *mode));
            }
            _ => {}
        }
    }
    let pre_mode_env = glam_obj::infer::build_pre_mode_env(&env, &data_items, &nominal_structs);
    let mut items: Vec<IndGroupItem> = data_items;
    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        if let ResolvedSlot::StructDecl { fields, mode, .. } = slot {
            let ctor_fields: Vec<(Usage, Term)> = fields
                .iter()
                .map(|(_, fty)| {
                    let u = if mode.is_substructural()
                        && glam_kernel::type_resource_mode(&pre_mode_env, fty).is_substructural()
                    {
                        Usage::One
                    } else {
                        Usage::Many
                    };
                    (u, fty.clone())
                })
                .collect();
            items.push(glam_kernel::InductiveSpec::new(
                sym,
                Vec::new(),
                vec![CtorDecl::new("Mk", ctor_fields)],
                *mode,
            ));
        }
    }
    for scc in partition_inductives_by_scc(&items, &env) {
        let group: Vec<IndGroupItem> = scc.into_iter().map(|i| items[i].clone()).collect();
        if !group.is_empty() {
            let _ = env.register_inductive_group(group);
        }
    }
    for (sym, contract, elab) in deferred_transparent {
        env.insert_transparent(GlobalKey::Slot(sym), contract, elab);
    }
    env
}

struct ResolvedMatchScrutinee {
    data_name: String,
    type_args: Vec<Term>,
    is_borrowed: bool,
}

struct TermExporter<'a> {
    env: &'a Env,
    obj: Option<&'a ResolvedObject>,
    allowed_slots: Option<&'a BTreeSet<String>>,
    structure_inds: &'a BTreeSet<String>,
    indexed_inds: &'a BTreeMap<String, usize>,
    /// Memoized per-slot `Comp`/`Borrow` -> Lean `Prop` rewritten codomain arity (`Some(k)` iff
    /// the slot had a `Comp`/`Borrow` codomain in `glam-kernel` rewritten to Lean `Prop` after `k`
    /// `Pi` binders) (`R15-S4-02`, `R15-S4-03`).
    slot_rewritten_prop_arity: &'a BTreeMap<String, Option<usize>>,
    /// Memoized per-slot effective Lean `Prop` codomain arity (either natively `Sort::Prop` or
    /// rewritten from `Comp`/`Borrow` -> `Prop`) (`R16-HC-03`).
    slot_lean_prop_arity: &'a BTreeMap<String, Option<usize>>,
    /// Memoized per-slot effective Lean 4 universe level keyed by `(slot, applied_args)` for
    /// `Sort`- and `Pi(..., Sort)`-typed slots (`R16-HC-03`, `R18-HC-02`).
    slot_effective_universe: &'a BTreeMap<(String, usize), u32>,
    /// Per-slot on-demand memo & cycle guard for `effective_lean_universe_after_apps` (`R18-HC-02`).
    after_apps_memo: BTreeMap<(String, usize), u32>,
    after_apps_active: BTreeSet<(String, usize)>,
    /// Per-slot on-demand memo for polymorphic `Term::App` nodes in `is_lean_prop_valued_type_inner`
    /// keyed by exact `(term, locals, local_prop_arity)` digest (`R20-HC-03`).
    prop_valued_app_memo: HashMap<Digest, bool>,
    /// Inductives promoted to a higher Lean universe `u_lean > d.level` (`R15-S4-01`).
    promoted_levels: &'a BTreeMap<String, u32>,
    /// Optional authoritative per-subterm `KernelSortTable` from `check_with_sorts`/`infer_with_sorts` (`ErasedIr` Phase I1).
    sorts: Option<&'a KernelSortTable>,
    locals: Vec<LocalEntry>,
    local_prop_arity: Vec<Option<usize>>,
    /// Shared per-slot analysis + emission step budget preventing exponential DAG blowups (`R16-HC-03`).
    work_budget: usize,
}

/// Normalize `ty` to WHNF while peeling Lean-erased `LazyTy` / `BorrowTy` wrappers (`R3H-HA-01`).
/// Because `TermExporter::emit_term` erases both `(:Lazy T)` and `(:& T)` directly to `T`,
/// every expected-type / codomain analyzer must look through arbitrary `LazyTy`/`BorrowTy` chains.
fn whnf_unwrap_erased_ty(env: &Env, ty: &Term) -> Term {
    let mut cur = ty.clone();
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        let w = whnf(env, &cur, EXPORT_WHNF_FUEL).unwrap_or(cur);
        match w {
            Term::LazyTy(ref inner) | Term::BorrowTy(ref inner) => cur = (**inner).clone(),
            other => return other,
        }
    }
    cur
}

/// Return `true` iff `root` has no free de Bruijn variables (bounded at 128 AST nodes so
/// huge dependent parameter types cleanly fall back to metered inference, `R4T-T2-02`).
fn term_is_closed_small(root: &Term) -> bool {
    let mut stack = vec![(root, 0usize)];
    let mut seen = 0usize;
    while let Some((cur, depth)) = stack.pop() {
        seen += 1;
        if seen > 128 {
            return false;
        }
        if let Term::Var(idx) = cur
            && *idx >= depth
        {
            return false;
        }
        let _ = cur.try_visit_children(&mut |binders, child| -> Result<(), ()> {
            stack.push((child, depth + binders));
            Ok(())
        });
    }
    true
}

/// Zero-clone `O(k)` fast-path lookup of the expected `param_ty` for a curried global call
/// `App(...App(Global(gk), a_0)..., a_{k-1})` applied to `arg` (`R4T-T2-02`):
/// if the `k`-th `Pi` parameter type of `gk` is closed (`term_is_closed_small`), substituting
/// `a_0..a_{k-1}` is the identity, so we return `&param_ty` directly without cloning `d.ty`,
/// re-inferring `a_0..a_{k-1}`, or allocating `UsageVec::zeros(L)`!
fn fast_global_app_param_ty<'a>(env: &'a Env, mut fun: &Term) -> Option<&'a Term> {
    let mut skipped = 0usize;
    while let Term::App { fun: inner, .. } = fun {
        skipped += 1;
        if skipped > MAX_TERM_EXPORT_DEPTH {
            return None;
        }
        fun = inner;
    }
    let Term::Global(gk) = fun else {
        return None;
    };
    let mut cur: &'a Term = &env.get(gk)?.ty;
    for _ in 0..skipped {
        let Term::Pi { body_ty, .. } = cur else {
            return None;
        };
        cur = body_ty;
    }
    let Term::Pi { param_ty, .. } = cur else {
        return None;
    };
    if skipped == 0 || term_is_closed_small(param_ty) {
        Some(param_ty)
    } else {
        None
    }
}

/// If `ty` reduces (through `k >= 0` leading `Pi` binders and erased `LazyTy`/`BorrowTy` wrappers)
/// to `Term::Sort(s)`, return `Some((k, s))`.
fn sort_codomain_arity_and_sort(env: &Env, ty: &Term) -> Option<(usize, Sort)> {
    let mut cur = ty.clone();
    let mut arity = 0usize;
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        let w = whnf_unwrap_erased_ty(env, &cur);
        match &w {
            Term::Sort(s) => return Some((arity, *s)),
            Term::Pi { body_ty, .. } => {
                arity += 1;
                cur = (**body_ty).clone();
            }
            _ => return None,
        }
    }
    None
}

/// If `ty` reduces (through `Pi` binders and erased `LazyTy`/`BorrowTy` wrappers) to
/// `Sort::Comp(_, _) | Sort::Borrow(_)`, return the number of stripped `Pi` binders; else `None`.
fn comp_borrow_codomain_arity(env: &Env, ty: &Term) -> Option<usize> {
    let mut cur = ty.clone();
    let mut arity = 0usize;
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        let w = whnf_unwrap_erased_ty(env, &cur);
        match &w {
            Term::Sort(Sort::Comp(_, _) | Sort::Borrow(_)) => return Some(arity),
            Term::Pi { body_ty, .. } => {
                arity += 1;
                cur = (**body_ty).clone();
            }
            _ => return None,
        }
    }
    None
}

/// If `ty` reduces (through `Pi` binders and erased `LazyTy`/`BorrowTy` wrappers) to `Sort::Prop`,
/// return the number of stripped `Pi` binders; otherwise `None`.
fn native_prop_codomain_arity(env: &Env, ty: &Term) -> Option<usize> {
    let mut cur = ty.clone();
    let mut arity = 0usize;
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        let w = whnf_unwrap_erased_ty(env, &cur);
        match &w {
            Term::Sort(Sort::Prop) => return Some(arity),
            Term::Pi { body_ty, .. } => {
                arity += 1;
                cur = (**body_ty).clone();
            }
            _ => return None,
        }
    }
    None
}

/// Returns true iff applying one more argument to `fun` supplies a universe-polymorphic
/// type/motive parameter of `Glam.eqSubst.{u, v}` (arg 0 `A` or arg 1 `P`) or
/// `Glam.eqSubstProp.{u}` (arg 0 `A`) — NEVER skipping value/proof arguments (`x`, `y`, `h`, `v`)
/// (`R20-HA-06`)!
fn is_universe_poly_builtin_arg(mut fun: &Term) -> bool {
    let mut arg_idx = 0usize;
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        match fun {
            Term::App { fun: inner, .. } => {
                arg_idx += 1;
                fun = inner;
            }
            Term::Global(GlobalKey::Builtin(BuiltinId::EqSubst)) => return arg_idx <= 1,
            Term::Global(GlobalKey::Builtin(BuiltinId::EqSubstProp)) => return arg_idx == 0,
            Term::Global(GlobalKey::Builtin(
                BuiltinId::Quot | BuiltinId::QuotMk | BuiltinId::QuotInd | BuiltinId::QuotSound,
            )) => return arg_idx == 0,
            Term::Global(GlobalKey::Builtin(BuiltinId::QuotLift)) => {
                return arg_idx == 0 || arg_idx == 2;
            }
            Term::Global(GlobalKey::Builtin(BuiltinId::FunExt | BuiltinId::FunExtZero)) => {
                return arg_idx <= 1;
            }
            _ => return false,
        }
    }
    false
}

/// If `term` is an `App` spine headed by `BuiltinId::EqSubst` with `>= 6` arguments
/// (`A, P, x, y, h, v, ...extra`) or `BuiltinId::QuotLift` with `>= 6` arguments
/// (`A, r, B, f, h, q, ...extra`), return `Some((val_or_f, extra_apps))` so stuck
/// expressions propagate the effective Lean universe (`R20-HA-06`, Phase T3).
fn eq_subst_transported_val_arg(mut term: &Term) -> Option<(&Term, usize)> {
    let mut rev_args: Vec<&Term> = Vec::new();
    for _ in 0..MAX_TERM_EXPORT_DEPTH {
        match term {
            Term::App { fun, arg } => {
                rev_args.push(arg);
                term = fun;
            }
            Term::Global(GlobalKey::Builtin(BuiltinId::EqSubst)) if rev_args.len() >= 6 => {
                let n = rev_args.len();
                return Some((rev_args[n - 6], n - 6));
            }
            Term::Global(GlobalKey::Builtin(BuiltinId::QuotLift)) if rev_args.len() >= 6 => {
                let n = rev_args.len();
                return Some((rev_args[n - 4], n - 5));
            }
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastPropArity {
    KnownProp(usize),
    KnownNonProp,
    Unknown,
}

impl<'a> TermExporter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        env: &'a Env,
        obj: Option<&'a ResolvedObject>,
        allowed_slots: Option<&'a BTreeSet<String>>,
        structure_inds: &'a BTreeSet<String>,
        indexed_inds: &'a BTreeMap<String, usize>,
        slot_rewritten_prop_arity: &'a BTreeMap<String, Option<usize>>,
        slot_lean_prop_arity: &'a BTreeMap<String, Option<usize>>,
        slot_effective_universe: &'a BTreeMap<(String, usize), u32>,
        promoted_levels: &'a BTreeMap<String, u32>,
    ) -> Self {
        Self {
            env,
            obj,
            allowed_slots,
            structure_inds,
            indexed_inds,
            slot_rewritten_prop_arity,
            slot_lean_prop_arity,
            slot_effective_universe,
            after_apps_memo: BTreeMap::new(),
            after_apps_active: BTreeSet::new(),
            prop_valued_app_memo: HashMap::new(),
            promoted_levels,
            sorts: None,
            locals: Vec::new(),
            local_prop_arity: Vec::new(),
            work_budget: MAX_SLOT_EXPORT_WORK,
        }
    }

    #[inline]
    fn with_sorts(mut self, sorts: Option<&'a KernelSortTable>) -> Self {
        self.sorts = sorts;
        self
    }

    #[inline]
    fn charge_work(&mut self, cost: usize) -> Result<(), String> {
        if self.work_budget < cost {
            return Err("exceeded Lean export per-slot analysis work budget".into());
        }
        self.work_budget -= cost;
        Ok(())
    }

    #[inline]
    fn push_local(&mut self, mult: Usage, ty: Term, prop_arity: Option<usize>) {
        self.locals.push(LocalEntry { mult, ty });
        self.local_prop_arity.push(prop_arity);
    }

    #[inline]
    fn pop_local(&mut self) {
        self.locals.pop();
        self.local_prop_arity.pop();
    }

    #[inline]
    fn pop_locals(&mut self, n: usize) {
        for _ in 0..n {
            self.pop_local();
        }
    }

    /// Zero-clone metered kernel type inference under `self.locals` (`R4T-T2-02`):
    /// - Fast-paths closed `Term::Global` without touching `self.locals` or allocating `UsageVec`.
    /// - Uses `infer_with_ctx` (zero `Term` cloning of `self.locals`) and charges
    ///   `(self.locals.len() / 16).max(1)` for kernel `UsageVec::zeros(L)` allocation.
    fn infer_term_metered(&mut self, term: &Term) -> Result<Option<Term>, String> {
        if let Term::Global(gk) = term {
            return Ok(self.env.get(gk).map(|d| d.ty.clone()));
        }
        self.charge_work((self.locals.len() / 16).max(1))?;
        Ok(infer_with_ctx(self.env, &mut self.locals, term).ok())
    }

    /// Infallible saturating-budget variant for boolean predicates; saturating `work_budget` to 0
    /// guarantees the next fallible `charge_work(1)?` fails closed immediately (`R4T-T2-02`).
    fn infer_term_opt(&mut self, term: &Term) -> Option<Term> {
        if let Term::Global(gk) = term {
            return self.env.get(gk).map(|d| d.ty.clone());
        }
        let cost = (self.locals.len() / 16).max(1);
        if cost > self.work_budget {
            self.work_budget = 0;
            return None;
        }
        self.work_budget -= cost;
        infer_with_ctx(self.env, &mut self.locals, term).ok()
    }

    /// Compute the rewritten Lean `Prop`-codomain arity of a bound value `val` against its
    /// declared `expected_ty` (shared by `Let` and `Borrow` across all walkers, `R16-HA-06`/`HB-09`).
    fn bound_prop_arity(
        &mut self,
        expected_ty: &Term,
        val: &Term,
        depth: usize,
    ) -> Result<Option<usize>, String> {
        let Some(k) = comp_borrow_codomain_arity(self.env, expected_ty) else {
            return Ok(None);
        };
        if k == 0 {
            if self.is_lean_prop_valued_type_inner(val, depth)? {
                return Ok(Some(0));
            }
            return Ok(None);
        }
        if self.term_emitted_prop_arity(val, depth)? == Some(k) {
            Ok(Some(k))
        } else {
            Ok(None)
        }
    }

    /// Resolve a `LetPair` scrutinee to `(fst_mult, fst_ty, snd_ty)`.
    fn resolve_let_pair_sigma(&mut self, pair: &Term) -> Result<(Usage, Term, Term), String> {
        let pair_ty = self
            .infer_term_metered(pair)?
            .ok_or_else(|| "cannot infer LetPair type".to_string())?;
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
        Ok((fst_mult, (**fst_ty).clone(), (**snd_ty).clone()))
    }

    /// Push the two `cont` locals `(v_tgt, v_obs)` of `Term::Borrow { target, obs, cont }`,
    /// propagating both `tgt_prop_arity` and `obs_prop_arity` (`R16-HA-06`, `R16-HB-09`).
    fn push_borrow_cont_locals(
        &mut self,
        target: &Term,
        obs: &Term,
        depth: usize,
    ) -> Result<(), String> {
        let tgt_ty = self
            .infer_term_metered(target)?
            .ok_or_else(|| "cannot infer Borrow target type".to_string())?;
        let tgt_arity = self.bound_prop_arity(&tgt_ty, target, depth)?;
        let tgt_whnf = whnf(self.env, &tgt_ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| tgt_ty.clone());
        self.push_local(Usage::Many, borrow_wrap(tgt_whnf), tgt_arity);
        let obs_ty_res = self
            .infer_term_metered(obs)
            .and_then(|o| o.ok_or_else(|| "cannot infer Borrow obs type".to_string()));
        let obs_arity = match &obs_ty_res {
            Ok(ot) => self.bound_prop_arity(ot, obs, depth),
            Err(_) => Ok(None),
        };
        self.pop_local();
        let obs_ty = obs_ty_res?;
        let obs_arity = obs_arity?;
        self.push_local(Usage::Many, tgt_ty, tgt_arity);
        self.push_local(Usage::Many, obs_ty, obs_arity);
        Ok(())
    }

    /// Resolve a `Match` scrutinee to `(data_name, type_args, is_borrowed)`.
    fn resolve_match_scrutinee(
        &mut self,
        scrutinee: &Term,
    ) -> Result<ResolvedMatchScrutinee, String> {
        let scrut_ty = self
            .infer_term_metered(scrutinee)?
            .ok_or_else(|| "cannot infer Match scrutinee type".to_string())?;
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
        Ok(ResolvedMatchScrutinee {
            data_name: data_name.clone(),
            type_args: type_args.clone(),
            is_borrowed,
        })
    }

    /// Push all field locals for one `Match` arm, honoring `BUG-X1` + `R15-S4-05` borrow wrapping.
    /// Rolls back `self.locals` cleanly on any budget error (`R17-S4-L2`) without cloning
    /// `self.locals` (`R4T-T2-02`).
    /// Returns the number of pushed field locals to pass to `pop_locals`.
    fn push_match_arm_locals(
        &mut self,
        scrut: &ResolvedMatchScrutinee,
        ctor_idx: usize,
        subst_budget: &mut usize,
    ) -> Result<usize, String> {
        let decl = self.env.get_inductive(&scrut.data_name).ok_or_else(|| {
            format!(
                "inductive '{}' not registered in export Env",
                scrut.data_name
            )
        })?;
        let cdecl = decl
            .ctors
            .get(ctor_idx)
            .ok_or_else(|| format!("missing CtorDecl {ctor_idx}"))?;
        let p_len = decl.params.len().min(scrut.type_args.len());
        let param_args = &scrut.type_args[..p_len];
        let base_len = self.locals.len();
        for (fi, (fm, ft)) in cdecl.fields.iter().enumerate() {
            let shifted = match try_subst_params_under_binders(ft, param_args, fi, subst_budget) {
                Ok(s) => s,
                Err(e) => {
                    self.pop_locals(self.locals.len() - base_len);
                    return Err(e);
                }
            };
            let (u, ty) = if scrut.is_borrowed && *fm != Usage::Zero {
                if let Err(e) = self.charge_work((self.locals.len() / 16).max(1)) {
                    self.pop_locals(self.locals.len() - base_len);
                    return Err(e);
                }
                if !is_copyable_type_with_ctx(self.env, &mut self.locals, &shifted) {
                    (Usage::Many, borrow_wrap(shifted))
                } else {
                    (*fm, shifted)
                }
            } else {
                (*fm, shifted)
            };
            self.push_local(u, ty, None);
        }
        Ok(self.locals.len() - base_len)
    }

    fn is_prop_type(&mut self, ty: &Term) -> bool {
        if let Some(info) = self.sorts.and_then(|s| s.get(ty)) {
            return info.is_type && info.sort.is_prop();
        }
        self.is_prop_type_inferred(ty)
    }

    /// Sort check via direct kernel inference without consulting pointer-keyed `self.sorts`
    /// (`R1V-S4-01`: safe for stack-allocated clones, `whnf` temporaries, and shifted terms;
    /// `R4T-T2-01`: peels Lean-erased `LazyTy`/`BorrowTy` wrappers via `whnf_unwrap_erased_ty`).
    fn is_prop_type_inferred(&mut self, ty: &Term) -> bool {
        let Some(sort_ty) = self.infer_term_opt(ty) else {
            return false;
        };
        matches!(
            whnf_unwrap_erased_ty(self.env, &sort_ty),
            Term::Sort(Sort::Prop)
        )
    }

    fn is_prop_sigma_inferred(&mut self, fst_mult: Usage, fst_ty: &Term, snd_ty: &Term) -> bool {
        if !self.is_prop_type_inferred(fst_ty) {
            return false;
        }
        self.push_local(fst_mult, fst_ty.clone(), None);
        let res = self.is_prop_type_inferred(snd_ty);
        self.pop_local();
        res
    }

    /// Classify whether a field type `ty` (in current `self.locals`) erases to Lean `Prop`
    /// (so Lean 4's `injection` tactic omits an equation for it), returning `Ok(None)` to fail
    /// closed whenever its sort cannot be reliably inferred (`R2V-S4-01`, `R4T-T2-01`).
    fn classify_lean_prop_for_injection(&mut self, ty: &Term) -> Result<Option<bool>, String> {
        let Some(sort_ty) = self.infer_term_metered(ty)? else {
            return Ok(None);
        };
        let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &sort_ty) else {
            return Ok(None);
        };
        if s.is_prop() {
            return Ok(Some(true));
        }
        Ok(Some(self.is_lean_prop_valued_type(ty)?))
    }

    /// Recursively prove structural disjointness between normalized index terms `ia` and `ra`
    /// under `self.locals` (`R1V-S4-02`, `R1H-HA-03`/`HB-06`/`HC-04`, `R2V-S4-01`):
    /// - Uses `congrArg (fun x => x.f{fi})` for `structure_inds` and `x.fst`/`x.snd` for
    ///   non-dependent `PSigma` (100% immune to Lean 4 `injection` skipping `Prop` fields).
    /// - For non-structure `inductive`s, counts only non-`Prop` preceding fields, skips
    ///   dependent fields and demoted-index inductives, and fails closed if any field sort
    ///   cannot be verified.
    fn check_indices_disjoint(
        &mut self,
        ia: &Term,
        ra: &Term,
        depth: usize,
    ) -> Result<Option<IndexDisjoint>, String> {
        if depth >= 32 || ia == ra {
            return Ok(None);
        }
        self.charge_work(1)?;
        let ia_w = whnf(self.env, ia, EXPORT_WHNF_FUEL).unwrap_or_else(|_| ia.clone());
        let ra_w = whnf(self.env, ra, EXPORT_WHNF_FUEL).unwrap_or_else(|_| ra.clone());
        if ia_w == ra_w {
            return Ok(None);
        }
        match (&ia_w, &ra_w) {
            (
                Term::Ctor {
                    data_name: d1,
                    ctor_idx: c1,
                    type_args: ta1,
                    fields: f1,
                },
                Term::Ctor {
                    data_name: d2,
                    ctor_idx: c2,
                    fields: f2,
                    ..
                },
            ) if d1 == d2 => {
                let Some(decl) = self.env.get_inductive(d1).cloned() else {
                    return Ok(None);
                };
                if decl.is_prop {
                    return Ok(None);
                }
                if c1 != c2 {
                    return Ok(Some(if depth == 0 {
                        IndexDisjoint::TopNoMatch
                    } else {
                        IndexDisjoint::NestedCases
                    }));
                }
                if f1.len() != f2.len() {
                    return Ok(None);
                }
                if self.structure_inds.contains(d1) {
                    for (fi, (a, b)) in f1.iter().zip(f2.iter()).enumerate() {
                        match self.check_indices_disjoint(a, b, depth + 1)? {
                            Some(IndexDisjoint::TopDecide) => {
                                return Ok(Some(IndexDisjoint::NestedInject(vec![
                                    InjectStep::StructField(fi),
                                ])));
                            }
                            Some(IndexDisjoint::NestedInject(mut path)) => {
                                path.push(InjectStep::StructField(fi));
                                return Ok(Some(IndexDisjoint::NestedInject(path)));
                            }
                            Some(IndexDisjoint::TopBytesDecide) => {
                                return Ok(Some(IndexDisjoint::NestedBytesInject(vec![
                                    InjectStep::StructField(fi),
                                ])));
                            }
                            Some(IndexDisjoint::NestedBytesInject(mut path)) => {
                                path.push(InjectStep::StructField(fi));
                                return Ok(Some(IndexDisjoint::NestedBytesInject(path)));
                            }
                            Some(_) => return Ok(Some(IndexDisjoint::NestedCases)),
                            None => {}
                        }
                    }
                    return Ok(None);
                }
                // Demoted-index (`use_indices`) AND natively indexed (`!decl.indices.is_empty()`)
                // inductives have Lean index parameters whose `injection` arity/HEq behavior is
                // non-uniform; fail closed on nested same-constructor injection (different
                // constructors already succeeded above) (`R2V-S4-01`, `R2H-HA-02`).
                if self.indexed_inds.contains_key(d1) || !decl.indices.is_empty() {
                    return Ok(None);
                }
                let Some(cdecl) = decl.ctors.get(*c1) else {
                    return Ok(None);
                };
                let p = decl.params.len();
                if cdecl.fields.len() != f1.len() || ta1.len() < p {
                    return Ok(None);
                }
                let mut subst_budget = MAX_SUBST_NODES;
                let mut non_prop_skip = 0usize;
                for (fi, (a, b)) in f1.iter().zip(f2.iter()).enumerate() {
                    let mut env_vals = Vec::with_capacity(p + fi);
                    env_vals.extend_from_slice(&ta1[..p]);
                    env_vals.extend_from_slice(&f1[..fi]);
                    let Ok(inst_fty) =
                        try_subst_params(&cdecl.fields[fi].1, &env_vals, &mut subst_budget)
                    else {
                        break;
                    };
                    let Some(is_prop) = self.classify_lean_prop_for_injection(&inst_fty)? else {
                        break;
                    };
                    if is_prop {
                        continue;
                    }
                    // Dependent fields produce `HEq` under Lean 4 `injection`; skip safely.
                    if !term_mentions_any_below(&cdecl.fields[fi].1, fi) {
                        match self.check_indices_disjoint(a, b, depth + 1)? {
                            Some(IndexDisjoint::TopDecide) => {
                                return Ok(Some(IndexDisjoint::NestedInject(vec![
                                    InjectStep::InjectSkip(non_prop_skip),
                                ])));
                            }
                            Some(IndexDisjoint::NestedInject(mut path)) => {
                                path.push(InjectStep::InjectSkip(non_prop_skip));
                                return Ok(Some(IndexDisjoint::NestedInject(path)));
                            }
                            Some(IndexDisjoint::TopBytesDecide) => {
                                return Ok(Some(IndexDisjoint::NestedBytesInject(vec![
                                    InjectStep::InjectSkip(non_prop_skip),
                                ])));
                            }
                            Some(IndexDisjoint::NestedBytesInject(mut path)) => {
                                path.push(InjectStep::InjectSkip(non_prop_skip));
                                return Ok(Some(IndexDisjoint::NestedBytesInject(path)));
                            }
                            Some(_) => return Ok(Some(IndexDisjoint::NestedCases)),
                            None => {}
                        }
                    }
                    non_prop_skip += 1;
                }
                Ok(None)
            }
            (
                Term::Pair {
                    fst: a1,
                    snd: b1,
                    sigma_ty: st1,
                    ..
                },
                Term::Pair {
                    fst: a2, snd: b2, ..
                },
            ) => {
                let st_w =
                    whnf(self.env, st1, EXPORT_WHNF_FUEL).unwrap_or_else(|_| (**st1).clone());
                let (fst_is_prop, snd_is_prop, snd_dep) = match &st_w {
                    Term::Sigma {
                        fst_mult,
                        fst_ty,
                        snd_ty,
                    } => {
                        let fst_p = self.is_lean_prop_valued_type(fst_ty)?;
                        let dep = term_mentions_any_below(snd_ty, 1);
                        let snd_p = if dep {
                            self.push_local(*fst_mult, (**fst_ty).clone(), None);
                            let r = self.is_lean_prop_valued_type(snd_ty);
                            self.pop_local();
                            r?
                        } else {
                            self.is_lean_prop_valued_type(snd_ty)?
                        };
                        (fst_p, snd_p, dep)
                    }
                    _ => (false, false, true),
                };
                if fst_is_prop && snd_is_prop {
                    return Ok(None);
                }
                let mut pairs: Vec<(bool, &Term, &Term)> = Vec::with_capacity(2);
                if !fst_is_prop {
                    pairs.push((false, a1.as_ref(), a2.as_ref()));
                }
                if !snd_dep && !snd_is_prop {
                    pairs.push((true, b1.as_ref(), b2.as_ref()));
                }
                for (is_snd, a, b) in pairs {
                    match self.check_indices_disjoint(a, b, depth + 1)? {
                        Some(IndexDisjoint::TopDecide) => {
                            return Ok(Some(IndexDisjoint::NestedInject(vec![
                                InjectStep::PairField(is_snd),
                            ])));
                        }
                        Some(IndexDisjoint::NestedInject(mut path)) => {
                            path.push(InjectStep::PairField(is_snd));
                            return Ok(Some(IndexDisjoint::NestedInject(path)));
                        }
                        Some(IndexDisjoint::TopBytesDecide) => {
                            return Ok(Some(IndexDisjoint::NestedBytesInject(vec![
                                InjectStep::PairField(is_snd),
                            ])));
                        }
                        Some(IndexDisjoint::NestedBytesInject(mut path)) => {
                            path.push(InjectStep::PairField(is_snd));
                            return Ok(Some(IndexDisjoint::NestedBytesInject(path)));
                        }
                        Some(_) => return Ok(Some(IndexDisjoint::NestedCases)),
                        None => {}
                    }
                }
                Ok(None)
            }
            (Term::BoolVal(b1), Term::BoolVal(b2)) if b1 != b2 => Ok(Some(if depth == 0 {
                IndexDisjoint::TopNoMatch
            } else {
                IndexDisjoint::NestedCases
            })),
            (Term::IntVal(k1, v1), Term::IntVal(k2, v2))
                if k1 == k2 && k1.normalize(*v1) != k2.normalize(*v2) =>
            {
                Ok(Some(IndexDisjoint::TopDecide))
            }
            (Term::StrVal(s1), Term::StrVal(s2)) if s1 != s2 => Ok(Some(IndexDisjoint::TopDecide)),
            (Term::BytesVal(b1), Term::BytesVal(b2)) if b1 != b2 => {
                Ok(Some(IndexDisjoint::TopBytesDecide))
            }
            _ => Ok(None),
        }
    }

    /// True iff `term` syntactically contains any inductive in `self.promoted_levels` or any
    /// non-trivial `App`/`Global` that could supply a promoted universe argument
    /// (`R18-HC-02`, `R19-S4-01`, `R20-HC-03`).
    fn term_may_supply_promoted_type(&mut self, term: &Term) -> bool {
        if self.promoted_levels.is_empty() {
            return false;
        }
        if let Some(info) = self.sorts.and_then(|s| s.get(term))
            && !info.is_type
            && matches!(info.sort, Sort::Prop | Sort::Val(0, _))
        {
            return false;
        }
        // Any first-order level-0 value or `Prop` proof (`ity` is not a `Sort`, and `ity`'s own
        // sort is `Prop` or `Val(0, _)`) can never carry or supply a promoted higher-universe type
        // (covers scalars AND level-0 inductives like `Box`, `Nat`, etc., `R19-S4-01`, `R20-HC-03`).
        if let Some(ity) = self.infer_term_opt(term) {
            let w_ity = whnf_unwrap_erased_ty(self.env, &ity);
            if !matches!(w_ity, Term::Sort(_))
                && let Some(sort_ty) = self.infer_term_opt(&w_ity)
                && matches!(
                    whnf(self.env, &sort_ty, EXPORT_WHNF_FUEL),
                    Ok(Term::Sort(Sort::Prop | Sort::Val(0, _)))
                )
            {
                return false;
            }
        }
        let mut stack = vec![term];
        let mut seen = 0usize;
        while let Some(cur) = stack.pop() {
            seen += 1;
            if seen > 64 {
                return true;
            }
            match cur {
                Term::DataTy { name, .. } if self.promoted_levels.contains_key(name) => {
                    return true;
                }
                Term::Global(GlobalKey::Slot(s)) => {
                    if let Some(decl) = self.env.get(&GlobalKey::Slot(s.clone())) {
                        if let Some((arity, _)) = sort_codomain_arity_and_sort(self.env, &decl.ty) {
                            if self
                                .slot_effective_universe
                                .get(&(s.clone(), arity))
                                .copied()
                                .unwrap_or(1)
                                > 0
                            {
                                return true;
                            }
                        } else {
                            let w_ty = whnf_unwrap_erased_ty(self.env, &decl.ty);
                            let is_level0_val = !matches!(w_ty, Term::Sort(_))
                                && infer_with_locals(self.env, &[], &w_ty).is_ok_and(|st| {
                                    matches!(
                                        whnf(self.env, &st, EXPORT_WHNF_FUEL),
                                        Ok(Term::Sort(Sort::Prop | Sort::Val(0, _)))
                                    )
                                });
                            if !is_level0_val {
                                return true;
                            }
                        }
                    } else {
                        return true;
                    }
                }
                Term::UnitVal
                | Term::BoolVal(_)
                | Term::IntVal(_, _)
                | Term::StrVal(_)
                | Term::BytesVal(_)
                | Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::Var(_) => {}
                _ => {
                    let _ = cur.try_visit_children(&mut |_, c| {
                        stack.push(c);
                        Ok::<(), ()>(())
                    });
                }
            }
        }
        false
    }

    /// True iff `term` is an `App` spine headed by `Global(Slot(_))` whose arguments cannot
    /// supply any promoted higher-universe inductive (`R19-S4-01`).
    fn app_spine_has_safe_slot_head(&mut self, mut term: &Term) -> bool {
        let mut saw_app = false;
        for _ in 0..MAX_TERM_EXPORT_DEPTH {
            match term {
                Term::App { fun, arg } => {
                    if self.term_may_supply_promoted_type(arg) {
                        return false;
                    }
                    saw_app = true;
                    term = fun;
                }
                Term::Global(GlobalKey::Slot(_)) => return saw_app,
                _ => return false,
            }
        }
        false
    }

    /// Fast-path O(1) lookup of an uncurried `App` spine headed by a memoized `Slot` in
    /// `slot_effective_universe` or `after_apps_memo`, BEFORE calling `whnf`, provided no
    /// argument can supply a promoted higher-universe inductive (`R18-HC-02`).
    fn head_effective_universe_fast(&mut self, mut term: &Term, mut applied: usize) -> Option<u32> {
        for _ in 0..MAX_TERM_EXPORT_DEPTH {
            match term {
                Term::App { fun, arg } => {
                    if self.term_may_supply_promoted_type(arg) {
                        return None;
                    }
                    applied += 1;
                    term = fun;
                }
                Term::Global(GlobalKey::Slot(s)) => {
                    let key = (s.clone(), applied);
                    return self
                        .slot_effective_universe
                        .get(&key)
                        .or_else(|| self.after_apps_memo.get(&key))
                        .copied();
                }
                _ => return None,
            }
        }
        None
    }

    /// Fast-path head arity lookup for uncurried `App` spines over memoized slots or locals,
    /// distinguishing memoized non-`Prop` monomorphic `Sort`-codomain slots from unknown slots (`R19-S4-02`).
    fn head_prop_arity_fast(&self, term: &Term) -> FastPropArity {
        let mut cur = term;
        let mut applied = 0usize;
        for _ in 0..MAX_TERM_EXPORT_DEPTH {
            match cur {
                Term::App { fun, .. } => {
                    applied += 1;
                    cur = fun;
                }
                Term::Global(GlobalKey::Slot(s)) => {
                    return match self.slot_lean_prop_arity.get(s) {
                        Some(Some(arity)) => match arity.checked_sub(applied) {
                            Some(rem) => FastPropArity::KnownProp(rem),
                            None => FastPropArity::Unknown,
                        },
                        Some(None) => {
                            if let Some(decl) = self.env.get(&GlobalKey::Slot(s.clone()))
                                && let Some((arity, _)) =
                                    sort_codomain_arity_and_sort(self.env, &decl.ty)
                                && applied <= arity
                            {
                                FastPropArity::KnownNonProp
                            } else {
                                FastPropArity::Unknown
                            }
                        }
                        None => FastPropArity::Unknown,
                    };
                }
                Term::Var(idx) => {
                    let n = self.locals.len();
                    if *idx >= n {
                        return FastPropArity::Unknown;
                    }
                    return match self.local_prop_arity[n - 1 - *idx]
                        .and_then(|arity| arity.checked_sub(applied))
                    {
                        Some(rem) => FastPropArity::KnownProp(rem),
                        None => FastPropArity::Unknown,
                    };
                }
                _ => return FastPropArity::Unknown,
            }
        }
        FastPropArity::Unknown
    }

    /// Iterative, depth-bounded, work-budgeted, exhaustive check: true iff `ty` has Lean 4 sort
    /// `Prop` after erasing `BorrowTy`/`LazyTy` (`BUG-X4`, `R15-S4-02`, `R15-S4-03`, `R16-HA-06`).
    fn is_lean_prop_valued_type(&mut self, ty: &Term) -> Result<bool, String> {
        self.is_lean_prop_valued_type_inner(ty, 0)
    }

    /// Bounded canonical digest for memoizing polymorphic `Term::App` checks in
    /// `is_lean_prop_valued_type_inner` (`R20-HC-03`). Returns `None` if `cur` + `self.locals`
    /// exceed 512 AST nodes so hashing stays O(1) bounded.
    fn prop_valued_app_memo_key(&self, cur: &Term) -> Option<Digest> {
        let mut nodes = 0usize;
        let mut count_bounded = |t: &Term| -> bool {
            let mut stack = vec![t];
            while let Some(c) = stack.pop() {
                nodes += 1;
                if nodes > 512 {
                    return false;
                }
                let _ = c.try_visit_children(&mut |_, ch| {
                    stack.push(ch);
                    Ok::<(), ()>(())
                });
            }
            true
        };
        if !count_bounded(cur) {
            return None;
        }
        for entry in &self.locals {
            if !count_bounded(&entry.ty) {
                return None;
            }
        }
        let mut h = CanonicalHasher::new(b"glam:lean-prop-app:v1");
        cur.encode(&mut h);
        h.write_usize(self.locals.len());
        for (entry, lpa) in self.locals.iter().zip(&self.local_prop_arity) {
            h.write_u8(entry.mult.tag());
            entry.ty.encode(&mut h);
            match lpa {
                Some(a) => {
                    h.write_u8(1);
                    h.write_usize(*a);
                }
                None => {
                    h.write_u8(0);
                }
            }
        }
        Some(h.finish())
    }

    fn is_lean_prop_valued_type_inner(&mut self, ty: &Term, depth: usize) -> Result<bool, String> {
        if depth >= MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        let mut pushed = 0usize;
        let mut cur = ty.clone();
        let mut steps = depth;
        let mut pending_memo_keys: Vec<Digest> = Vec::new();
        let res = loop {
            if let Err(e) = self.charge_work(1) {
                break Err(e);
            }
            if steps >= MAX_TERM_EXPORT_DEPTH {
                break Err("exceeded Lean export nesting depth limit".to_string());
            }
            steps += 1;
            match &cur {
                Term::Eq { .. } | Term::IsFlat(_) => break Ok(true),
                Term::DataTy { name, .. } => {
                    break Ok(self.env.get_inductive(name).is_some_and(|d| d.is_prop));
                }
                Term::Sort(_)
                | Term::UnitTy
                | Term::BoolTy
                | Term::IntTy(_)
                | Term::StrTy
                | Term::BytesTy
                | Term::ArrayTy { .. }
                | Term::Lam { .. }
                | Term::Pair { .. }
                | Term::UnitVal
                | Term::BoolVal(_)
                | Term::IntVal(_, _)
                | Term::StrVal(_)
                | Term::BytesVal(_)
                | Term::PrimOp { .. }
                | Term::FlatProof(_)
                | Term::Ctor { .. }
                | Term::Refl { .. }
                | Term::Rec { .. }
                | Term::TryAlt { .. } => break Ok(false),
                Term::LazyTy(inner)
                | Term::BorrowTy(inner)
                | Term::LazyVal(inner)
                | Term::Force(inner) => {
                    cur = (**inner).clone();
                }
                Term::Sigma {
                    fst_mult,
                    fst_ty,
                    snd_ty,
                } => {
                    let r = self.is_prop_sigma_inferred(*fst_mult, fst_ty, snd_ty);
                    break Ok(r);
                }
                Term::Pi {
                    mult,
                    param_ty,
                    body_ty,
                    ..
                } => {
                    self.push_local(*mult, (**param_ty).clone(), None);
                    pushed += 1;
                    cur = (**body_ty).clone();
                }
                Term::Let {
                    mult,
                    ty: lty,
                    val,
                    body,
                } => {
                    let lty_c = (**lty).clone();
                    let val_c = (**val).clone();
                    let body_c = (**body).clone();
                    let bound_arity = match self.bound_prop_arity(&lty_c, &val_c, steps) {
                        Ok(a) => a,
                        Err(e) => break Err(e),
                    };
                    self.push_local(*mult, lty_c, bound_arity);
                    pushed += 1;
                    cur = body_c;
                }
                Term::LetPair { pair, body } => {
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w != cur {
                        cur = w;
                        continue;
                    }
                    let body_c = (**body).clone();
                    let (fst_mult, fst_ty, snd_ty) = match self.resolve_let_pair_sigma(pair) {
                        Ok(s) => s,
                        Err(e) => break Err(e),
                    };
                    self.push_local(fst_mult, fst_ty, None);
                    self.push_local(Usage::Many, snd_ty, None);
                    pushed += 2;
                    cur = body_c;
                }
                Term::Borrow { target, obs, cont } => {
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w != cur {
                        cur = w;
                        continue;
                    }
                    let target_c = (**target).clone();
                    let obs_c = (**obs).clone();
                    let cont_c = (**cont).clone();
                    if let Err(e) = self.push_borrow_cont_locals(&target_c, &obs_c, steps) {
                        break Err(e);
                    }
                    pushed += 2;
                    cur = cont_c;
                }
                Term::Global(GlobalKey::Slot(s)) => {
                    if let Some(opt_arity) = self.slot_lean_prop_arity.get(s) {
                        break Ok(*opt_arity == Some(0));
                    }
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w == cur {
                        break Ok(false);
                    }
                    cur = w;
                }
                Term::Global(_) => break Ok(self.is_prop_type_inferred(&cur)),
                Term::Var(idx) => {
                    let n = self.locals.len();
                    if *idx < n && self.local_prop_arity[n - 1 - *idx] == Some(0) {
                        break Ok(true);
                    }
                    break Ok(self.is_prop_type_inferred(&cur));
                }
                Term::If {
                    then_br, else_br, ..
                } => {
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w != cur {
                        cur = w;
                        continue;
                    }
                    let tb = (**then_br).clone();
                    let eb = (**else_br).clone();
                    let t_is = match self.is_lean_prop_valued_type_inner(&tb, steps) {
                        Ok(b) => b,
                        Err(e) => break Err(e),
                    };
                    if !t_is {
                        break Ok(false);
                    }
                    let e_is = match self.is_lean_prop_valued_type_inner(&eb, steps) {
                        Ok(b) => b,
                        Err(e) => break Err(e),
                    };
                    break Ok(e_is);
                }
                Term::Match {
                    scrutinee, arms, ..
                } => {
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w != cur {
                        cur = w;
                        continue;
                    }
                    if arms.is_empty() {
                        break Ok(false);
                    }
                    let scrut = match self.resolve_match_scrutinee(scrutinee) {
                        Ok(s) => s,
                        Err(e) => break Err(e),
                    };
                    let arms_c = arms.clone();
                    let mut sb = MAX_SUBST_NODES;
                    let mut all_prop = true;
                    let mut arm_err: Option<String> = None;
                    for arm in &arms_c {
                        let n_fields =
                            match self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut sb) {
                                Ok(n) => n,
                                Err(e) => {
                                    arm_err = Some(e);
                                    break;
                                }
                            };
                        let r = self.is_lean_prop_valued_type_inner(&arm.body, steps);
                        self.pop_locals(n_fields);
                        match r {
                            Ok(true) => {}
                            Ok(false) => {
                                all_prop = false;
                                break;
                            }
                            Err(e) => {
                                arm_err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = arm_err {
                        break Err(e);
                    }
                    break Ok(all_prop);
                }
                Term::App { fun, .. } => {
                    match self.head_prop_arity_fast(&cur) {
                        FastPropArity::KnownProp(0) => break Ok(true),
                        FastPropArity::KnownNonProp => break Ok(false),
                        _ => {}
                    }
                    if let Some(mk) = self.prop_valued_app_memo_key(&cur) {
                        if let Some(&cached) = self.prop_valued_app_memo.get(&mk) {
                            break Ok(cached);
                        }
                        pending_memo_keys.push(mk);
                    }
                    if self.is_prop_type_inferred(&cur) {
                        break Ok(true);
                    }
                    // Blocked `App` whose head lowers to `k=1` Lean `Prop` (e.g. `((:if $b f1 f2) $x)`,
                    // `R17-S4-01`) lowers to `Prop` in Lean 4 even when `whnf` stays blocked!
                    let fun_c = (**fun).clone();
                    match self.term_emitted_prop_arity(&fun_c, steps) {
                        Ok(Some(1)) => break Ok(true),
                        Ok(_) => {}
                        Err(e) => break Err(e),
                    }
                    let w = whnf(self.env, &cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                    if w == cur {
                        break Ok(false);
                    }
                    cur = w;
                }
            }
        };
        self.pop_locals(pushed);
        if let Ok(b) = res {
            for mk in pending_memo_keys {
                self.prop_valued_app_memo.insert(mk, b);
            }
        }
        res
    }

    /// Returns `Some(k)` iff `term` has a `Comp`/`Borrow` codomain in `glam-kernel` whose erased
    /// Lean 4 type lowers to `Prop` after `k` `Pi` binders (`R15-S4-02`, `R16-HA-06`, `R16-HB-07`).
    fn term_emitted_prop_arity(
        &mut self,
        term: &Term,
        depth: usize,
    ) -> Result<Option<usize>, String> {
        self.charge_work(1)?;
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        match term {
            Term::Var(idx) => {
                let n = self.locals.len();
                Ok(if *idx < n {
                    self.local_prop_arity[n - 1 - *idx]
                } else {
                    None
                })
            }
            Term::Global(GlobalKey::Slot(s)) => {
                Ok(self.slot_rewritten_prop_arity.get(s).copied().flatten())
            }
            Term::Global(_) => Ok(None),
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                self.push_local(*mult, (**param_ty).clone(), None);
                let inner = self.term_emitted_prop_arity(body, depth + 1);
                self.pop_local();
                Ok(inner?.map(|k| k + 1))
            }
            Term::App { fun, .. } => {
                if let Some(k) = self.term_emitted_prop_arity(fun, depth + 1)?
                    && k > 0
                {
                    return Ok(Some(k - 1));
                }
                if let Some(ity) = self.infer_term_metered(term)?
                    && comp_borrow_codomain_arity(self.env, &ity) == Some(0)
                    && self.is_lean_prop_valued_type_inner(term, depth)?
                {
                    return Ok(Some(0));
                }
                Ok(None)
            }
            Term::Let { .. } => {
                let mut pushed = 0usize;
                let mut cur = term;
                let mut loop_err: Option<String> = None;
                while let Term::Let {
                    mult,
                    ty,
                    val,
                    body,
                } = cur
                {
                    if let Err(e) = self.charge_work(1) {
                        loop_err = Some(e);
                        break;
                    }
                    let bound_arity = match self.bound_prop_arity(ty, val, depth + 1) {
                        Ok(a) => a,
                        Err(e) => {
                            loop_err = Some(e);
                            break;
                        }
                    };
                    self.push_local(*mult, (**ty).clone(), bound_arity);
                    pushed += 1;
                    cur = body;
                }
                let res = if let Some(e) = loop_err {
                    Err(e)
                } else {
                    self.term_emitted_prop_arity(cur, depth + 1)
                };
                self.pop_locals(pushed);
                res
            }
            Term::LetPair { pair, body } => {
                let (fst_mult, fst_ty, snd_ty) = self.resolve_let_pair_sigma(pair)?;
                self.push_local(fst_mult, fst_ty, None);
                self.push_local(Usage::Many, snd_ty, None);
                let res = self.term_emitted_prop_arity(body, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::Borrow { target, obs, cont } => {
                self.push_borrow_cont_locals(target, obs, depth + 1)?;
                let res = self.term_emitted_prop_arity(cont, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::If {
                then_br, else_br, ..
            } => {
                let ta = self.term_emitted_prop_arity(then_br, depth + 1)?;
                let ea = self.term_emitted_prop_arity(else_br, depth + 1)?;
                if ta == ea { Ok(ta) } else { Ok(None) }
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                if arms.is_empty() {
                    return Ok(None);
                }
                let scrut = self.resolve_match_scrutinee(scrutinee)?;
                let mut sb = MAX_SUBST_NODES;
                let mut agreed: Option<Option<usize>> = None;
                for arm in arms {
                    let n_fields = self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut sb)?;
                    let r = self.term_emitted_prop_arity(&arm.body, depth + 1);
                    self.pop_locals(n_fields);
                    let a = r?;
                    match agreed {
                        None => {
                            if a.is_none() {
                                return Ok(None);
                            }
                            agreed = Some(a);
                        }
                        Some(prev) => {
                            if a != prev {
                                return Ok(None);
                            }
                        }
                    }
                }
                Ok(agreed.flatten())
            }
            Term::LazyVal(inner) | Term::Force(inner) => {
                self.term_emitted_prop_arity(inner, depth + 1)
            }
            Term::Pi { .. } | Term::BorrowTy(_) | Term::LazyTy(_) | Term::Sigma { .. } => {
                if let Some(ity) = self.infer_term_metered(term)?
                    && comp_borrow_codomain_arity(self.env, &ity) == Some(0)
                    && self.is_lean_prop_valued_type_inner(term, depth)?
                {
                    return Ok(Some(0));
                }
                Ok(None)
            }
            Term::Sort(_)
            | Term::UnitTy
            | Term::UnitVal
            | Term::BoolTy
            | Term::BoolVal(_)
            | Term::IntTy(_)
            | Term::IntVal(_, _)
            | Term::StrTy
            | Term::StrVal(_)
            | Term::BytesTy
            | Term::BytesVal(_)
            | Term::PrimOp { .. }
            | Term::ArrayTy { .. }
            | Term::IsFlat(_)
            | Term::FlatProof(_)
            | Term::DataTy { .. }
            | Term::Ctor { .. }
            | Term::Pair { .. }
            | Term::Eq { .. }
            | Term::Refl { .. }
            | Term::Rec { .. }
            | Term::TryAlt { .. } => Ok(None),
        }
    }

    /// Rewrite a `k`-arg `Pi` telescope ending in `Sort::Comp(_, _) | Sort::Borrow(_)` so its
    /// codomain becomes `Prop` (peeling Lean-erased `LazyTy`/`BorrowTy` wrappers, `R3H-HA-01`).
    fn rewrite_pi_codomain_to_prop(
        &mut self,
        ty: &Term,
        k: usize,
        depth: usize,
    ) -> Result<Option<String>, String> {
        self.charge_work(1)?;
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        let ty_w = whnf_unwrap_erased_ty(self.env, ty);
        if k == 0 {
            return if matches!(ty_w, Term::Sort(Sort::Comp(_, _) | Sort::Borrow(_))) {
                Ok(Some("Prop".into()))
            } else {
                Ok(None)
            };
        }
        if let Term::Pi {
            mult,
            ref param_ty,
            ref body_ty,
            ..
        } = ty_w
        {
            let vname = format!("v{}", self.locals.len());
            let pt = self.emit_term(param_ty, depth + 1)?;
            self.push_local(mult, (**param_ty).clone(), None);
            let inner = self.rewrite_pi_codomain_to_prop(body_ty, k - 1, depth + 1);
            self.pop_local();
            Ok(inner?.map(|bt| format!("(({vname} : {pt}) → {bt})")))
        } else {
            Ok(None)
        }
    }

    /// Rewrite `ty`'s `Comp(u)`/`Borrow(u)` codomain (including across matching `Pi`/`Lam`
    /// telescopes and erased `LazyTy`/`BorrowTy`/`LazyVal`/`Force` wrappers) to `Prop` when `val`
    /// is Lean-`Prop`-valued (`R15-S4-02`, `R16-HB-07`, `R3H-HA-01`).
    fn rewrite_lean_prop_type_for_val(
        &mut self,
        ty: &Term,
        val: &Term,
        depth: usize,
    ) -> Result<Option<(String, usize)>, String> {
        self.charge_work(1)?;
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        let ty_w = whnf_unwrap_erased_ty(self.env, ty);
        match ty_w {
            Term::Sort(Sort::Comp(_, _) | Sort::Borrow(_)) => {
                if self.is_lean_prop_valued_type_inner(val, depth)? {
                    Ok(Some(("Prop".to_string(), 0)))
                } else {
                    Ok(None)
                }
            }
            Term::Pi {
                mult,
                ref param_ty,
                ref body_ty,
                ..
            } => {
                let mut val_unwrapped = val;
                for _ in 0..MAX_TERM_EXPORT_DEPTH {
                    match val_unwrapped {
                        Term::LazyVal(inner) | Term::Force(inner) => val_unwrapped = inner,
                        _ => break,
                    }
                }
                if let Term::Lam { body, .. } = val_unwrapped {
                    let vname = format!("v{}", self.locals.len());
                    let pt = self.emit_term(param_ty, depth + 1)?;
                    self.push_local(mult, (**param_ty).clone(), None);
                    let inner = self.rewrite_lean_prop_type_for_val(body_ty, body, depth + 1);
                    self.pop_local();
                    if let Some((bt, arity)) = inner? {
                        return Ok(Some((format!("(({vname} : {pt}) → {bt})"), arity + 1)));
                    }
                    return Ok(None);
                }
                if let Some(k) = self.term_emitted_prop_arity(val_unwrapped, depth + 1)?
                    && k > 0
                    && let Some(rewritten) =
                        self.rewrite_pi_codomain_to_prop(&ty_w, k, depth + 1)?
                {
                    return Ok(Some((rewritten, k)));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// Actual Lean 4 universe level `u` of a type expression `ty` accounting for inductives
    /// promoted in `self.promoted_levels` (`R15-S4-01`, `R16-HB-08`, `R16-HC-03`).
    fn effective_lean_universe_of_type(&mut self, ty: &Term, depth: usize) -> Result<u32, String> {
        self.charge_work(1)?;
        if depth >= MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        match ty {
            Term::Sort(Sort::Prop) => Ok(0),
            Term::Sort(s) => Ok(s.level() + 1),
            Term::DataTy { name, args } => {
                if let Some(rec_fields) = parse_canonical_record_data_name(name) {
                    let mut u = 0u32;
                    for (i, a) in args.iter().enumerate() {
                        if let Some((_, fsort)) = rec_fields.get(i)
                            && !fsort.is_prop()
                        {
                            u = u.max(self.effective_lean_universe_of_type(a, depth + 1)?);
                        }
                    }
                    return Ok(u);
                }
                Ok(self
                    .promoted_levels
                    .get(name)
                    .copied()
                    .unwrap_or_else(|| self.env.get_inductive(name).map_or(0, |d| d.level)))
            }
            Term::LazyTy(inner)
            | Term::BorrowTy(inner)
            | Term::LazyVal(inner)
            | Term::Force(inner) => self.effective_lean_universe_of_type(inner, depth + 1),
            Term::Pi {
                mult,
                param_ty,
                body_ty,
                ..
            } => {
                if self.is_lean_prop_valued_type_inner(ty, depth)? {
                    return Ok(0);
                }
                let u_dom = if self.is_lean_prop_valued_type_inner(param_ty, depth + 1)? {
                    0
                } else {
                    self.effective_lean_universe_of_type(param_ty, depth + 1)?
                };
                self.push_local(*mult, (**param_ty).clone(), None);
                let u_cod = self.effective_lean_universe_of_type(body_ty, depth + 1);
                self.pop_local();
                Ok(u_dom.max(u_cod?))
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                if self.is_prop_sigma_inferred(*fst_mult, fst_ty, snd_ty) {
                    return Ok(0);
                }
                let u_fst = if self.is_lean_prop_valued_type_inner(fst_ty, depth + 1)? {
                    0
                } else {
                    self.effective_lean_universe_of_type(fst_ty, depth + 1)?
                };
                self.push_local(*fst_mult, (**fst_ty).clone(), None);
                let u_snd = self.effective_lean_universe_of_type(snd_ty, depth + 1);
                self.pop_local();
                Ok(u_fst.max(u_snd?))
            }
            Term::If {
                then_br, else_br, ..
            } => {
                let u1 = self.effective_lean_universe_of_type(then_br, depth + 1)?;
                let u2 = self.effective_lean_universe_of_type(else_br, depth + 1)?;
                Ok(u1.max(u2))
            }
            Term::Let { .. } => {
                let mut pushed = 0usize;
                let mut cur = ty;
                let mut loop_err: Option<String> = None;
                while let Term::Let {
                    mult,
                    ty: lty,
                    val,
                    body,
                } = cur
                {
                    if let Err(e) = self.charge_work(1) {
                        loop_err = Some(e);
                        break;
                    }
                    let bound_arity = match self.bound_prop_arity(lty, val, depth + 1) {
                        Ok(a) => a,
                        Err(e) => {
                            loop_err = Some(e);
                            break;
                        }
                    };
                    self.push_local(*mult, (**lty).clone(), bound_arity);
                    pushed += 1;
                    cur = body;
                }
                let res = if let Some(e) = loop_err {
                    Err(e)
                } else {
                    self.effective_lean_universe_of_type(cur, depth + 1)
                };
                self.pop_locals(pushed);
                res
            }
            Term::LetPair { pair, body } => {
                let (fst_mult, fst_ty, snd_ty) = self.resolve_let_pair_sigma(pair)?;
                self.push_local(fst_mult, fst_ty, None);
                self.push_local(Usage::Many, snd_ty, None);
                let res = self.effective_lean_universe_of_type(body, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::Borrow { target, obs, cont } => {
                self.push_borrow_cont_locals(target, obs, depth + 1)?;
                let res = self.effective_lean_universe_of_type(cont, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                if arms.is_empty() {
                    return Ok(0);
                }
                let scrut = self.resolve_match_scrutinee(scrutinee)?;
                let mut sb = MAX_SUBST_NODES;
                let mut u_max = 0u32;
                for arm in arms {
                    let n_fields = self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut sb)?;
                    let r = self.effective_lean_universe_of_type(&arm.body, depth + 1);
                    self.pop_locals(n_fields);
                    u_max = u_max.max(r?);
                }
                Ok(u_max)
            }
            Term::Global(GlobalKey::Slot(s)) => {
                if let Some(&u) = self.slot_effective_universe.get(&(s.clone(), 0)) {
                    return Ok(u);
                }
                let w = whnf(self.env, ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| ty.clone());
                if w == *ty {
                    Ok(0)
                } else {
                    self.effective_lean_universe_of_type(&w, depth + 1)
                }
            }
            Term::Global(_) => Ok(0),
            Term::Var(_) => {
                if let Some(s_ty) = self.infer_term_metered(ty)?
                    && let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &s_ty)
                {
                    return Ok(if s.is_prop() { 0 } else { s.level() });
                }
                Ok(0)
            }
            Term::App { fun, .. } => {
                let infer_u = |this: &mut Self| -> Result<u32, String> {
                    if let Some(s_ty) = this.infer_term_metered(ty)?
                        && let Term::Sort(s) = whnf_unwrap_erased_ty(this.env, &s_ty)
                    {
                        Ok(if s.is_prop() { 0 } else { s.level() })
                    } else {
                        Ok(0)
                    }
                };
                if let Some((v_arg, extra)) = eq_subst_transported_val_arg(ty) {
                    let u_v = self.effective_lean_universe_after_apps(v_arg, extra, depth + 1)?;
                    return Ok(u_v.max(infer_u(self)?));
                }
                if let Term::App { fun: qf, .. } = ty
                    && let Term::App {
                        fun: qhead,
                        arg: qa,
                    } = qf.as_ref()
                    && matches!(
                        qhead.as_ref(),
                        Term::Global(GlobalKey::Builtin(BuiltinId::Quot))
                    )
                {
                    return self.effective_lean_universe_of_type(qa, depth + 1);
                }
                if let Some(u) = self.head_effective_universe_fast(ty, 0) {
                    return Ok(u.max(infer_u(self)?));
                }
                // For safe slot-headed `App` spines (no promoted args), delegate through
                // `effective_lean_universe_after_apps` BEFORE eager `whnf` so `after_apps_memo`
                // caches polymorphic/unmemoized slot DAGs in O(N) (`R19-S4-01`).
                if self.app_spine_has_safe_slot_head(ty) {
                    let u_head = self.effective_lean_universe_after_apps(fun, 1, depth + 1)?;
                    return Ok(u_head.max(infer_u(self)?));
                }
                let w = whnf(self.env, ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| ty.clone());
                if w != *ty {
                    return self.effective_lean_universe_of_type(&w, depth + 1);
                }
                // Blocked `App` (e.g. `((:if $b lam1 lam2) arg)`): peel `applied = 1` through the
                // blocked head so promoted Lean universes in branches are never hidden (`R17-S4-02`)!
                let u_head = self.effective_lean_universe_after_apps(fun, 1, depth + 1)?;
                Ok(u_head.max(infer_u(self)?))
            }
            Term::UnitTy
            | Term::BoolTy
            | Term::IntTy(_)
            | Term::StrTy
            | Term::BytesTy
            | Term::Eq { .. }
            | Term::IsFlat(_)
            | Term::ArrayTy { .. }
            | Term::Lam { .. }
            | Term::Pair { .. }
            | Term::UnitVal
            | Term::BoolVal(_)
            | Term::IntVal(_, _)
            | Term::StrVal(_)
            | Term::BytesVal(_)
            | Term::PrimOp { .. }
            | Term::FlatProof(_)
            | Term::Ctor { .. }
            | Term::Refl { .. }
            | Term::Rec { .. }
            | Term::TryAlt { .. } => Ok(0),
        }
    }

    /// Effective Lean 4 universe level of `term` after applying `applied` leading arguments,
    /// peeling through `App`, `Lam`, `If`, `Match`, `Let`, `LetPair`, `Borrow`, `LazyVal`,
    /// `Force`, and `whnf` (`R17-S4-02`, `R17-S4-03`).
    fn effective_lean_universe_after_apps(
        &mut self,
        term: &Term,
        applied: usize,
        depth: usize,
    ) -> Result<u32, String> {
        if applied == 0 {
            return self.effective_lean_universe_of_type(term, depth);
        }
        self.charge_work(1)?;
        if depth >= MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        match term {
            Term::App { .. } => {
                if let Some((v_arg, extra)) = eq_subst_transported_val_arg(term) {
                    return self.effective_lean_universe_after_apps(
                        v_arg,
                        extra.saturating_add(applied),
                        depth + 1,
                    );
                }
                let mut cur = term;
                let mut total_applied = applied;
                let mut spine_args: Vec<&Term> = Vec::new();
                while let Term::App { fun, arg } = cur {
                    self.charge_work(1)?;
                    if self.term_may_supply_promoted_type(arg) {
                        let w =
                            whnf(self.env, cur, EXPORT_WHNF_FUEL).unwrap_or_else(|_| cur.clone());
                        if w != *cur {
                            return self.effective_lean_universe_after_apps(
                                &w,
                                total_applied,
                                depth + 1,
                            );
                        }
                    }
                    spine_args.push(arg);
                    total_applied += 1;
                    cur = fun;
                }
                // `R3V-S4-02`: partial application `(:Quot <PromotedType>)` with `applied = 1`
                // (or saturated `(:Quot <PromotedType> r)` with `applied = 0`) retains the
                // promoted Lean 4 universe of `<PromotedType>`!
                if matches!(cur, Term::Global(GlobalKey::Builtin(BuiltinId::Quot)))
                    && !spine_args.is_empty()
                    && total_applied == 2
                {
                    return self.effective_lean_universe_of_type(
                        spine_args[spine_args.len() - 1],
                        depth + 1,
                    );
                }
                self.effective_lean_universe_after_apps(cur, total_applied, depth + 1)
            }
            Term::Lam { .. } => {
                let mut cur = term;
                let mut rem = applied;
                let mut pushed = 0usize;
                while rem > 0
                    && let Term::Lam {
                        mult,
                        param_ty,
                        body,
                    } = cur
                {
                    self.charge_work(1)?;
                    self.push_local(*mult, (**param_ty).clone(), None);
                    pushed += 1;
                    rem -= 1;
                    cur = body;
                }
                let r = self.effective_lean_universe_after_apps(cur, rem, depth + 1);
                self.pop_locals(pushed);
                r
            }
            Term::If {
                then_br, else_br, ..
            } => {
                let u1 = self.effective_lean_universe_after_apps(then_br, applied, depth + 1)?;
                let u2 = self.effective_lean_universe_after_apps(else_br, applied, depth + 1)?;
                Ok(u1.max(u2))
            }
            Term::LazyVal(inner) | Term::Force(inner) => {
                self.effective_lean_universe_after_apps(inner, applied, depth + 1)
            }
            Term::Let { .. } => {
                let mut pushed = 0usize;
                let mut cur = term;
                let mut loop_err: Option<String> = None;
                while let Term::Let {
                    mult,
                    ty: lty,
                    val,
                    body,
                } = cur
                {
                    if let Err(e) = self.charge_work(1) {
                        loop_err = Some(e);
                        break;
                    }
                    let bound_arity = match self.bound_prop_arity(lty, val, depth + 1) {
                        Ok(a) => a,
                        Err(e) => {
                            loop_err = Some(e);
                            break;
                        }
                    };
                    self.push_local(*mult, (**lty).clone(), bound_arity);
                    pushed += 1;
                    cur = body;
                }
                let res = if let Some(e) = loop_err {
                    Err(e)
                } else {
                    self.effective_lean_universe_after_apps(cur, applied, depth + 1)
                };
                self.pop_locals(pushed);
                res
            }
            Term::LetPair { pair, body } => {
                let (fst_mult, fst_ty, snd_ty) = self.resolve_let_pair_sigma(pair)?;
                self.push_local(fst_mult, fst_ty, None);
                self.push_local(Usage::Many, snd_ty, None);
                let res = self.effective_lean_universe_after_apps(body, applied, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::Borrow { target, obs, cont } => {
                self.push_borrow_cont_locals(target, obs, depth + 1)?;
                let res = self.effective_lean_universe_after_apps(cont, applied, depth + 1);
                self.pop_locals(2);
                res
            }
            Term::Match {
                scrutinee, arms, ..
            } => {
                if arms.is_empty() {
                    return Ok(0);
                }
                let scrut = self.resolve_match_scrutinee(scrutinee)?;
                let mut sb = MAX_SUBST_NODES;
                let mut u_max = 0u32;
                for arm in arms {
                    let n_fields = self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut sb)?;
                    let r = self.effective_lean_universe_after_apps(&arm.body, applied, depth + 1);
                    self.pop_locals(n_fields);
                    u_max = u_max.max(r?);
                }
                Ok(u_max)
            }
            Term::Global(GlobalKey::Slot(s)) => {
                let key = (s.clone(), applied);
                if let Some(&u) = self.slot_effective_universe.get(&key) {
                    return Ok(u);
                }
                if let Some(&u) = self.after_apps_memo.get(&key) {
                    return Ok(u);
                }
                if !self.after_apps_active.insert(key.clone()) {
                    return Ok(0);
                }
                let w = whnf(self.env, term, EXPORT_WHNF_FUEL).unwrap_or_else(|_| term.clone());
                let res = if w != *term {
                    self.effective_lean_universe_after_apps(&w, applied, depth + 1)
                } else if let Some(mut ty) = self.infer_term_metered(term)? {
                    let mut rem = applied;
                    while rem > 0 {
                        let tw = whnf_unwrap_erased_ty(self.env, &ty);
                        if let Term::Pi { ref body_ty, .. } = tw {
                            ty = (**body_ty).clone();
                            rem -= 1;
                        } else {
                            break;
                        }
                    }
                    if rem == 0
                        && let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &ty)
                    {
                        Ok(if s.is_prop() { 0 } else { s.level() })
                    } else {
                        Ok(0)
                    }
                } else {
                    Ok(0)
                };
                self.after_apps_active.remove(&key);
                if let Ok(u) = res {
                    self.after_apps_memo.insert(key, u);
                }
                res
            }
            _ => {
                let w = whnf(self.env, term, EXPORT_WHNF_FUEL).unwrap_or_else(|_| term.clone());
                if w != *term {
                    return self.effective_lean_universe_after_apps(&w, applied, depth + 1);
                }
                if let Some(mut ty) = self.infer_term_metered(term)? {
                    let mut rem = applied;
                    while rem > 0 {
                        let tw = whnf_unwrap_erased_ty(self.env, &ty);
                        if let Term::Pi { ref body_ty, .. } = tw {
                            ty = (**body_ty).clone();
                            rem -= 1;
                        } else {
                            return Ok(0);
                        }
                    }
                    if let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &ty) {
                        return Ok(if s.is_prop() { 0 } else { s.level() });
                    }
                }
                Ok(0)
            }
        }
    }

    /// Reject passing or annotating a promoted higher-universe inductive where Lean 4 pins a lower
    /// fixed `Type u` (`R15-S4-01`, `R16-HB-08`, `R17-S4-02`, `R3H-HA-01`). Zero-cost fast path
    /// when `self.promoted_levels` is empty.
    fn check_no_promoted_universe_clash(
        &mut self,
        expected_ty: &Term,
        expr: &Term,
        depth: usize,
    ) -> Result<(), String> {
        if self.promoted_levels.is_empty() {
            return Ok(());
        }
        self.charge_work(1)?;
        if depth >= MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }
        let exp_w = whnf_unwrap_erased_ty(self.env, expected_ty);
        match exp_w {
            Term::Sort(s) if !s.is_prop() => {
                let u_exp = s.level();
                let u_act = self.effective_lean_universe_of_type(expr, depth + 1)?;
                if u_act > u_exp {
                    return Err(format!(
                        "promoted inductive universe Type {u_act} exceeds fixed Type {u_exp} in Lean 4"
                    ));
                }
            }
            Term::Pi {
                mult,
                ref param_ty,
                ref body_ty,
                ..
            } => match expr {
                Term::Lam { body, .. } => {
                    self.push_local(mult, (**param_ty).clone(), None);
                    let r = self.check_no_promoted_universe_clash(body_ty, body, depth + 1);
                    self.pop_local();
                    r?;
                }
                Term::If {
                    then_br, else_br, ..
                } => {
                    self.check_no_promoted_universe_clash(&exp_w, then_br, depth + 1)?;
                    self.check_no_promoted_universe_clash(&exp_w, else_br, depth + 1)?;
                }
                Term::LazyVal(inner) | Term::Force(inner) => {
                    self.check_no_promoted_universe_clash(&exp_w, inner, depth + 1)?;
                }
                Term::Let { .. } => {
                    let mut pushed = 0usize;
                    let mut cur = expr;
                    let mut loop_err: Option<String> = None;
                    while let Term::Let {
                        mult: lmult,
                        ty: lty,
                        val,
                        body,
                    } = cur
                    {
                        if let Err(e) = self.charge_work(1) {
                            loop_err = Some(e);
                            break;
                        }
                        let bound_arity = match self.bound_prop_arity(lty, val, depth + 1) {
                            Ok(a) => a,
                            Err(e) => {
                                loop_err = Some(e);
                                break;
                            }
                        };
                        self.push_local(*lmult, (**lty).clone(), bound_arity);
                        pushed += 1;
                        cur = body;
                    }
                    let res = if let Some(e) = loop_err {
                        Err(e)
                    } else {
                        let shifted_exp = exp_w.shift(pushed as isize, 0);
                        self.check_no_promoted_universe_clash(&shifted_exp, cur, depth + 1)
                    };
                    self.pop_locals(pushed);
                    res?;
                }
                Term::LetPair { pair, body } => {
                    let (fst_mult, fst_ty, snd_ty) = self.resolve_let_pair_sigma(pair)?;
                    self.push_local(fst_mult, fst_ty, None);
                    self.push_local(Usage::Many, snd_ty, None);
                    let shifted_exp = exp_w.shift(2, 0);
                    let res = self.check_no_promoted_universe_clash(&shifted_exp, body, depth + 1);
                    self.pop_locals(2);
                    res?;
                }
                Term::Borrow { target, obs, cont } => {
                    self.push_borrow_cont_locals(target, obs, depth + 1)?;
                    let shifted_exp = exp_w.shift(2, 0);
                    let res = self.check_no_promoted_universe_clash(&shifted_exp, cont, depth + 1);
                    self.pop_locals(2);
                    res?;
                }
                Term::Match {
                    scrutinee, arms, ..
                } => {
                    if !arms.is_empty() {
                        let scrut = self.resolve_match_scrutinee(scrutinee)?;
                        let mut sb = MAX_SUBST_NODES;
                        for arm in arms {
                            let n_fields =
                                self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut sb)?;
                            let shifted_exp = if n_fields == 0 {
                                exp_w.clone()
                            } else {
                                exp_w.shift(n_fields as isize, 0)
                            };
                            let r = self.check_no_promoted_universe_clash(
                                &shifted_exp,
                                &arm.body,
                                depth + 1,
                            );
                            self.pop_locals(n_fields);
                            r?;
                        }
                    }
                }
                Term::App { .. } => {
                    if let Some((arity, s)) = sort_codomain_arity_and_sort(self.env, &exp_w)
                        && !s.is_prop()
                    {
                        if let Some(u_act) = self.head_effective_universe_fast(expr, arity) {
                            if u_act > s.level() {
                                return Err(format!(
                                    "promoted inductive universe Type {u_act} exceeds fixed Type {} in Lean 4",
                                    s.level()
                                ));
                            }
                            return Ok(());
                        }
                        if self.app_spine_has_safe_slot_head(expr) {
                            let u_act =
                                self.effective_lean_universe_after_apps(expr, arity, depth + 1)?;
                            if u_act > s.level() {
                                return Err(format!(
                                    "promoted inductive universe Type {u_act} exceeds fixed Type {} in Lean 4",
                                    s.level()
                                ));
                            }
                            return Ok(());
                        }
                    }
                    let w = whnf(self.env, expr, EXPORT_WHNF_FUEL).unwrap_or_else(|_| expr.clone());
                    if w != *expr {
                        self.check_no_promoted_universe_clash(&exp_w, &w, depth + 1)?;
                    } else {
                        // Blocked `App` expected to have a `Pi(..., Type u)` type (`R17-S4-02`,
                        // `R3H-HA-01`): peel `exp_w`'s `Pi` arity (and erased `LazyTy`/`BorrowTy`)
                        // and check effective Lean codomain universe!
                        let mut arity = 0usize;
                        let mut cur_e = exp_w.clone();
                        while let Term::Pi { ref body_ty, .. } =
                            whnf_unwrap_erased_ty(self.env, &cur_e)
                        {
                            arity += 1;
                            cur_e = (**body_ty).clone();
                            if arity >= MAX_TERM_EXPORT_DEPTH {
                                break;
                            }
                        }
                        if let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &cur_e)
                            && !s.is_prop()
                        {
                            let u_act =
                                self.effective_lean_universe_after_apps(expr, arity, depth + 1)?;
                            if u_act > s.level() {
                                return Err(format!(
                                    "promoted inductive universe Type {u_act} exceeds fixed Type {} in Lean 4",
                                    s.level()
                                ));
                            }
                        }
                    }
                }
                Term::Sort(_)
                | Term::Var(_)
                | Term::Global(_)
                | Term::Pi { .. }
                | Term::Sigma { .. }
                | Term::Pair { .. }
                | Term::UnitTy
                | Term::UnitVal
                | Term::BoolTy
                | Term::BoolVal(_)
                | Term::IntTy(_)
                | Term::IntVal(_, _)
                | Term::StrTy
                | Term::StrVal(_)
                | Term::BytesTy
                | Term::BytesVal(_)
                | Term::PrimOp { .. }
                | Term::ArrayTy { .. }
                | Term::LazyTy(_)
                | Term::IsFlat(_)
                | Term::FlatProof(_)
                | Term::DataTy { .. }
                | Term::Ctor { .. }
                | Term::Rec { .. }
                | Term::Eq { .. }
                | Term::Refl { .. }
                | Term::BorrowTy(_)
                | Term::TryAlt { .. } => {}
            },
            _ => {}
        }
        Ok(())
    }

    fn is_prop_sigma(&mut self, fst_mult: Usage, fst_ty: &Term, snd_ty: &Term) -> bool {
        if !self.is_prop_type(fst_ty) {
            return false;
        }
        self.push_local(fst_mult, fst_ty.clone(), None);
        let res = self.is_prop_type(snd_ty);
        self.pop_local();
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
        self.charge_work(1)?;
        if depth > MAX_TERM_EXPORT_DEPTH {
            return Err("exceeded Lean export nesting depth limit".into());
        }

        // Flatten arbitrarily deep `Let` spines iteratively so `O(N)` `Let` chains use `O(1)` stack.
        if matches!(term, Term::Let { .. }) {
            let mut prefixes: Vec<String> = Vec::new();
            let mut pushed = 0usize;
            let mut cur = term;
            let mut loop_err: Option<String> = None;
            while let Term::Let {
                mult,
                ty,
                val,
                body,
            } = cur
            {
                if let Err(e) = self.charge_work(1) {
                    loop_err = Some(e);
                    break;
                }
                let vname = format!("v{}", self.locals.len());
                let (ty_s, bound_prop_arity) =
                    match self.rewrite_lean_prop_type_for_val(ty, val, depth + 1) {
                        Ok(Some((rewritten, arity))) => (rewritten, Some(arity)),
                        Ok(None) => {
                            if let Err(e) =
                                self.check_no_promoted_universe_clash(ty, val, depth + 1)
                            {
                                loop_err = Some(e);
                                break;
                            }
                            match self.emit_term(ty, depth + 1) {
                                Ok(s) => (s, None),
                                Err(e) => {
                                    loop_err = Some(e);
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            loop_err = Some(e);
                            break;
                        }
                    };
                let val_s = match self.emit_term(val, depth + 1) {
                    Ok(s) => s,
                    Err(e) => {
                        loop_err = Some(e);
                        break;
                    }
                };
                prefixes.push(format!("(let {vname} : {ty_s} := {val_s}; "));
                self.push_local(*mult, (**ty).clone(), bound_prop_arity);
                pushed += 1;
                cur = body;
            }
            let tail = if let Some(e) = loop_err {
                Err(e)
            } else {
                self.emit_term(cur, depth + 1)
            };
            for _ in 0..pushed {
                self.pop_local();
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
                self.push_local(*mult, (**param_ty).clone(), None);
                let bt = self.emit_term(body_ty, depth + 1);
                self.pop_local();
                Ok(format!("(({vname} : {pt}) → {})", bt?))
            }
            Term::Lam {
                mult,
                param_ty,
                body,
            } => {
                let vname = format!("v{}", self.locals.len());
                let pt = self.emit_term(param_ty, depth + 1)?;
                self.push_local(*mult, (**param_ty).clone(), None);
                let b = self.emit_term(body, depth + 1);
                self.pop_local();
                Ok(format!("(fun ({vname} : {pt}) => {})", b?))
            }
            Term::App { fun, arg } => {
                // Detect Lean 4 `Prop` vs `Type u` (`R15-S4-02`) and promoted universe clashes (`R15-S4-01`).
                // Fast-path closed `Term::Global` heads without cloning `d.ty` or allocating `UsageVec` (`R4T-T2-02`)!
                let check_param = |this: &mut Self, param_ty: &Term| -> Result<(), String> {
                    if let Some(p_arity) = comp_borrow_codomain_arity(this.env, param_ty)
                        && this.term_emitted_prop_arity(arg, depth + 1)? == Some(p_arity)
                    {
                        return Err(
                            "erased Borrow/Prop term applied to Type-sorted Comp/Borrow parameter in Lean 4"
                                .into(),
                        );
                    }
                    if !this.promoted_levels.is_empty() && !is_universe_poly_builtin_arg(fun) {
                        this.check_no_promoted_universe_clash(param_ty, arg, depth + 1)?;
                    }
                    Ok(())
                };
                if let Some(param_ty) = fast_global_app_param_ty(self.env, fun) {
                    check_param(self, param_ty)?;
                } else if let Term::Global(gk) = fun.as_ref() {
                    if let Some(d) = self.env.get(gk)
                        && let Ok(Term::Pi { ref param_ty, .. }) =
                            whnf(self.env, &d.ty, EXPORT_WHNF_FUEL)
                    {
                        check_param(self, param_ty)?;
                    }
                } else if let Some(fun_ty) = self.infer_term_metered(fun)?
                    && let Ok(Term::Pi { ref param_ty, .. }) =
                        whnf(self.env, &fun_ty, EXPORT_WHNF_FUEL)
                {
                    check_param(self, param_ty)?;
                }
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
                self.push_local(*fst_mult, (**fst_ty).clone(), None);
                let st = self.emit_term(snd_ty, depth + 1);
                self.pop_local();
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
                    if let Some(p_arity) = comp_borrow_codomain_arity(self.env, fst_ty)
                        && self.term_emitted_prop_arity(fst, depth + 1)? == Some(p_arity)
                    {
                        return Err(
                            "erased Borrow/Prop pair element clashes with Type-sorted Sigma in Lean 4"
                                .into(),
                        );
                    }
                    self.check_no_promoted_universe_clash(fst_ty, fst, depth + 1)?;
                    let mut sb = MAX_SUBST_NODES;
                    if let Ok(inst_snd_ty) =
                        try_subst_params(snd_ty, &[fst.as_ref().clone()], &mut sb)
                    {
                        if let Some(p_arity) = comp_borrow_codomain_arity(self.env, &inst_snd_ty)
                            && self.term_emitted_prop_arity(snd, depth + 1)? == Some(p_arity)
                        {
                            return Err(
                                "erased Borrow/Prop pair element clashes with Type-sorted Sigma in Lean 4"
                                    .into(),
                            );
                        }
                        self.check_no_promoted_universe_clash(&inst_snd_ty, snd, depth + 1)?;
                    }
                    let is_prop = self.is_prop_sigma_inferred(fst_mult, fst_ty, snd_ty);
                    let vname = format!("v{}", self.locals.len());
                    let ft = self.emit_term(fst_ty, depth + 1)?;
                    self.push_local(fst_mult, (**fst_ty).clone(), None);
                    let st = self.emit_term(snd_ty, depth + 1);
                    self.pop_local();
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
                let pair_ty = self
                    .infer_term_metered(pair)?
                    .ok_or_else(|| "cannot infer LetPair type".to_string())?;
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
                let is_prop = self.is_prop_sigma_inferred(fst_mult, fst_ty, snd_ty);
                let res_ty_s = if is_prop {
                    self.infer_term_metered(term)?
                        .and_then(|rt| self.emit_term(&rt, depth + 1).ok())
                } else {
                    None
                };
                let v1 = format!("v{}", self.locals.len());
                let v2 = format!("v{}", self.locals.len() + 1);
                self.push_local(fst_mult, (**fst_ty).clone(), None);
                self.push_local(Usage::Many, (**snd_ty).clone(), None);
                let body_s = self.emit_term(body, depth + 1);
                self.pop_local();
                self.pop_local();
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
                let ta = self.term_emitted_prop_arity(then_br, depth + 1)?;
                let ea = self.term_emitted_prop_arity(else_br, depth + 1)?;
                if ta != ea {
                    return Err("If branches mix erased Lean Prop and Type sorts".into());
                }
                if !self.promoted_levels.is_empty()
                    && let Some(t_sort) = self.infer_term_metered(then_br)?
                {
                    // Strip leading `Pi` binders (and erased `LazyTy`/`BorrowTy` wrappers) from
                    // `t_sort` so `If` returning `Pi(..., Type u)` or `(:Lazy (:Type u))` also
                    // detects mixed promoted Lean universes (`R17-S4-03`, `R3H-HA-01`)!
                    let mut arity = 0usize;
                    let mut cur_s = t_sort;
                    while let Term::Pi { ref body_ty, .. } = whnf_unwrap_erased_ty(self.env, &cur_s)
                    {
                        arity += 1;
                        cur_s = (**body_ty).clone();
                        if arity >= MAX_TERM_EXPORT_DEPTH {
                            break;
                        }
                    }
                    if let Term::Sort(s) = whnf_unwrap_erased_ty(self.env, &cur_s)
                        && !s.is_prop()
                    {
                        let u1 =
                            self.effective_lean_universe_after_apps(then_br, arity, depth + 1)?;
                        let u2 =
                            self.effective_lean_universe_after_apps(else_br, arity, depth + 1)?;
                        if u1 != u2 {
                            return Err(format!(
                                "If branches mix promoted Lean universes Type {u1} and Type {u2}"
                            ));
                        }
                    }
                }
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
                let tgt_ty = self
                    .infer_term_metered(target)?
                    .ok_or_else(|| "cannot infer Borrow target type".to_string())?;
                // `R16-HB-09`: mirror `Term::Let` — rewrite `Comp`/`Borrow` -> `Prop` codomain
                // (or verify no promoted universe clash) and propagate `tgt_prop_arity`.
                let (tgt_ty_s, tgt_prop_arity) =
                    match self.rewrite_lean_prop_type_for_val(&tgt_ty, target, depth + 1)? {
                        Some((rewritten, arity)) => (rewritten, Some(arity)),
                        None => {
                            self.check_no_promoted_universe_clash(&tgt_ty, target, depth + 1)?;
                            (self.emit_term(&tgt_ty, depth + 1)?, None)
                        }
                    };
                let tgt_whnf =
                    whnf(self.env, &tgt_ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| tgt_ty.clone());
                let v_tgt = format!("v{}", self.locals.len());
                // `BUG-X1` + `R16-HB-09`: `obs` sees `BorrowTy(whnf(tgt_ty))` and `tgt_prop_arity`.
                self.push_local(Usage::Many, borrow_wrap(tgt_whnf), tgt_prop_arity);
                let obs_s = self.emit_term(obs, depth + 1);
                let obs_ty = self
                    .infer_term_metered(obs)
                    .and_then(|o| o.ok_or_else(|| "cannot infer Borrow obs type".to_string()));
                let obs_meta = match &obs_ty {
                    Ok(ot) => match self.rewrite_lean_prop_type_for_val(ot, obs, depth + 1) {
                        Ok(Some((rewritten, arity))) => Ok((Some(rewritten), Some(arity))),
                        Ok(None) => {
                            if let Err(e) =
                                self.check_no_promoted_universe_clash(ot, obs, depth + 1)
                            {
                                Err(e)
                            } else {
                                Ok((self.emit_term(ot, depth + 1).ok(), None))
                            }
                        }
                        Err(e) => Err(e),
                    },
                    Err(_) => Ok((None, None)),
                };
                self.pop_local();
                let obs_s = obs_s?;
                let obs_ty = obs_ty?;
                let (obs_ty_s, obs_prop_arity) = obs_meta?;
                let v_obs = format!("v{}", self.locals.len() + 1);
                self.push_local(Usage::Many, tgt_ty, tgt_prop_arity);
                self.push_local(Usage::Many, obs_ty, obs_prop_arity);
                let cont_s = self.emit_term(cont, depth + 1);
                self.pop_locals(2);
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
                self.check_inductive_type_args(name, args, depth + 1)?;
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
                self.check_inductive_type_args(data_name, type_args, depth + 1)?;
                if let Some(decl) = self.env.get_inductive(data_name)
                    && let Some(cdecl) = decl.ctors.get(*ctor_idx)
                {
                    let mut sb = MAX_SUBST_NODES;
                    let mut env_vals = type_args.to_vec();
                    for ((_, fty), fval) in cdecl.fields.iter().zip(fields.iter()) {
                        if let Ok(inst_fty) = try_subst_params(fty, &env_vals, &mut sb) {
                            if let Some(p_arity) = comp_borrow_codomain_arity(self.env, &inst_fty)
                                && self.term_emitted_prop_arity(fval, depth + 1)? == Some(p_arity)
                            {
                                return Err(
                                    "erased Borrow/Prop ctor field clashes with Type-sorted field in Lean 4"
                                        .into(),
                                );
                            }
                            self.check_no_promoted_universe_clash(&inst_fty, fval, depth + 1)?;
                        }
                        env_vals.push(fval.clone());
                    }
                }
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
                motive_arity,
                ret_ty,
                arms,
            } => {
                let scrut_s = self.emit_term(scrutinee, depth + 1)?;
                let scrut = self.resolve_match_scrutinee(scrutinee)?;
                let maybe_decl = self.env.get_inductive(&scrut.data_name).cloned();
                let needs_indexed_motive =
                    *motive_arity > 0 || maybe_decl.as_ref().is_some_and(|d| !d.indices.is_empty());
                if needs_indexed_motive {
                    let decl = maybe_decl.ok_or_else(|| {
                        format!("unknown inductive '{}' in Match", scrut.data_name)
                    })?;
                    let p = decl.params.len();
                    let m = decl.indices.len();
                    if (*motive_arity > 0 && *motive_arity != m + 1)
                        || scrut.type_args.len() != p + m
                    {
                        return Err(format!(
                            "dependent Match motive arity {} mismatch on '{}'",
                            motive_arity, scrut.data_name
                        ));
                    }
                    let param_args = &scrut.type_args[..p];
                    let index_args = &scrut.type_args[p..];
                    let mut subst_budget = MAX_SUBST_NODES;
                    let has_omitted = arms.len() < decl.ctors.len() && m > 0;
                    if arms.is_empty() && !has_omitted {
                        let inst_ret = if *motive_arity > 0 {
                            let mut vals = index_args.to_vec();
                            vals.push((**scrutinee).clone());
                            try_subst_params(ret_ty, &vals, &mut subst_budget)?
                        } else {
                            ret_ty.as_ref().clone()
                        };
                        let inst_ret_s = self.emit_term(&inst_ret, depth + 1)?;
                        return Ok(format!("((nomatch {scrut_s}) : {inst_ret_s})"));
                    }
                    let (ind_name, ctor_names) =
                        self.lookup_inductive_and_ctors(&scrut.data_name)?;
                    let n_idx_wildcards = self
                        .indexed_inds
                        .get(&scrut.data_name)
                        .copied()
                        .unwrap_or(0);
                    if n_idx_wildcards > 0 {
                        return Err(format!(
                            "dependent/indexed Match on demoted-index inductive '{}' is not supported in Lean export",
                            scrut.data_name
                        ));
                    }
                    let mut idx_ty_s = Vec::with_capacity(m);
                    let mut non_dep_indices = Vec::with_capacity(m);
                    let mut discrs = Vec::with_capacity(m + 1 + if has_omitted { m } else { 0 });
                    let mut idx_expr_s = Vec::with_capacity(m);
                    for idx_a in index_args {
                        let s = self.emit_term(idx_a, depth + 1)?;
                        idx_expr_s.push(s.clone());
                        discrs.push(s);
                    }
                    discrs.push(scrut_s);
                    let mbase = self.locals.len();
                    let mut motive_binders =
                        Vec::with_capacity(m + 1 + if has_omitted { m } else { 0 });
                    for (j, (im, ity_decl)) in decl.indices.iter().enumerate() {
                        let mut env_vals = Vec::with_capacity(p + j);
                        for pa in param_args {
                            env_vals.push(if j == 0 {
                                pa.clone()
                            } else {
                                pa.shift(j as isize, 0)
                            });
                        }
                        for k in 0..j {
                            env_vals.push(Term::Var(j - 1 - k));
                        }
                        let inst_ity = try_subst_params(ity_decl, &env_vals, &mut subst_budget)?;
                        // `R1V-S4-02`: only indices whose types do NOT reference earlier index
                        // binders can carry `@Eq` equality witnesses without unbound/ill-typed
                        // dependent index variables.
                        if !term_mentions_any_below(&inst_ity, j) {
                            non_dep_indices.push(j);
                        }
                        let ity_s = self.emit_term(&inst_ity, depth + 1);
                        let ity_s = match ity_s {
                            Ok(s) => s,
                            Err(e) => {
                                self.pop_locals(j);
                                return Err(e);
                            }
                        };
                        idx_ty_s.push(ity_s.clone());
                        motive_binders.push(format!("(v{} : {ity_s})", mbase + j));
                        self.push_local(*im, inst_ity, None);
                    }
                    let mut s_args = Vec::with_capacity(p + m);
                    for pa in param_args {
                        s_args.push(if m == 0 {
                            pa.clone()
                        } else {
                            pa.shift(m as isize, 0)
                        });
                    }
                    for j in 0..m {
                        s_args.push(Term::Var(m - 1 - j));
                    }
                    let raw_scrut_ty = Term::DataTy {
                        name: scrut.data_name.clone(),
                        args: s_args,
                    };
                    let scrut_binder_ty = if scrut.is_borrowed {
                        borrow_wrap(raw_scrut_ty)
                    } else {
                        raw_scrut_ty
                    };
                    let s_ty_s = match self.emit_term(&scrut_binder_ty, depth + 1) {
                        Ok(s) => s,
                        Err(e) => {
                            self.pop_locals(m);
                            return Err(e);
                        }
                    };
                    motive_binders.push(format!("(v{} : {s_ty_s})", mbase + m));
                    self.push_local(Usage::Many, scrut_binder_ty, None);
                    let effective_ret_ty = if *motive_arity > 0 {
                        ret_ty.as_ref().clone()
                    } else {
                        ret_ty.shift((m + 1) as isize, 0)
                    };
                    let ret_comp_arity = comp_borrow_codomain_arity(self.env, &effective_ret_ty);
                    let motive_body_res = self.emit_term(&effective_ret_ty, depth + 1);
                    let motive_body_prop_res = match (&motive_body_res, ret_comp_arity) {
                        (Ok(_), Some(k)) => {
                            self.rewrite_pi_codomain_to_prop(&effective_ret_ty, k, depth + 1)
                        }
                        _ => Ok(None),
                    };
                    self.pop_locals(m + 1);
                    let mut motive_body_s = motive_body_res?;
                    let motive_body_prop_s = motive_body_prop_res?;
                    let n_eq_witnesses = if has_omitted {
                        for &j in &non_dep_indices {
                            discrs.push(format!("(@Eq.refl {} {})", idx_ty_s[j], idx_expr_s[j]));
                            motive_binders.push(format!(
                                "(h{}_{j} : (@Eq {} {} v{}))",
                                mbase,
                                idx_ty_s[j],
                                idx_expr_s[j],
                                mbase + j
                            ));
                        }
                        non_dep_indices.len()
                    } else {
                        0
                    };
                    let mut rendered_arms = Vec::with_capacity(decl.ctors.len());
                    let mut present_ctors: BTreeSet<usize> = BTreeSet::new();
                    let mut arm_prop_arities: Vec<Option<usize>> = Vec::with_capacity(arms.len());
                    for arm in arms {
                        present_ctors.insert(arm.ctor_idx);
                        let cname = ctor_names.get(arm.ctor_idx).ok_or_else(|| {
                            format!("invalid Match arm ctor_idx {}", arm.ctor_idx)
                        })?;
                        let base = self.locals.len();
                        let n_fields =
                            self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut subst_budget)?;
                        let mut pat_vars = Vec::with_capacity(n_idx_wildcards + n_fields);
                        for _ in 0..n_idx_wildcards {
                            pat_vars.push("_".to_string());
                        }
                        for fi in 0..n_fields {
                            pat_vars.push(format!("v{}", base + fi));
                        }
                        let arm_arity = if ret_comp_arity.is_some() {
                            self.term_emitted_prop_arity(&arm.body, depth + 1)
                        } else {
                            Ok(None)
                        };
                        let arm_clash = if self.promoted_levels.is_empty() {
                            Ok(())
                        } else {
                            let cdecl = &decl.ctors[arm.ctor_idx];
                            let mut field_env = Vec::with_capacity(p + n_fields);
                            for pa in param_args {
                                field_env.push(if n_fields == 0 {
                                    pa.clone()
                                } else {
                                    pa.shift(n_fields as isize, 0)
                                });
                            }
                            for fi in 0..n_fields {
                                field_env.push(Term::Var(n_fields - 1 - fi));
                            }
                            let mut mvals = Vec::with_capacity(m + 1);
                            for ridx in &cdecl.ret_indices {
                                mvals.push(try_subst_params(ridx, &field_env, &mut subst_budget)?);
                            }
                            mvals.push(Term::Ctor {
                                data_name: scrut.data_name.clone(),
                                ctor_idx: arm.ctor_idx,
                                type_args: field_env[..p].to_vec(),
                                fields: (0..n_fields)
                                    .map(|fi| Term::Var(n_fields - 1 - fi))
                                    .collect(),
                            });
                            let shifted_ret = if n_fields == 0 {
                                effective_ret_ty.clone()
                            } else {
                                effective_ret_ty.shift(n_fields as isize, m + 1)
                            };
                            let arm_ret_ty =
                                try_subst_params(&shifted_ret, &mvals, &mut subst_budget)?;
                            self.check_no_promoted_universe_clash(&arm_ret_ty, &arm.body, depth + 1)
                        };
                        let arm_body = self.emit_term(&arm.body, depth + 1);
                        self.pop_locals(n_fields);
                        arm_clash?;
                        arm_prop_arities.push(arm_arity?);
                        let arm_body = arm_body?;
                        let ctor_pat = if pat_vars.is_empty() {
                            format!("{ind_name}.{cname}")
                        } else {
                            format!("{ind_name}.{cname} {}", pat_vars.join(" "))
                        };
                        let mut pats = vec!["_".to_string(); m];
                        pats.push(ctor_pat);
                        if n_eq_witnesses > 0 {
                            pats.extend(std::iter::repeat_n("_".to_string(), n_eq_witnesses));
                        }
                        rendered_arms.push(format!("| {} => {arm_body}", pats.join(", ")));
                    }
                    if let Some(k) = ret_comp_arity
                        && !arm_prop_arities.is_empty()
                    {
                        let first = arm_prop_arities[0];
                        if arm_prop_arities.iter().any(|&a| a != first) {
                            return Err("Match arms mix erased Lean Prop and Type sorts".into());
                        }
                        if first == Some(k)
                            && let Some(rw) = motive_body_prop_s
                        {
                            motive_body_s = rw;
                        }
                    }
                    if has_omitted {
                        for (ci, cdecl) in decl.ctors.iter().enumerate() {
                            if present_ctors.contains(&ci) {
                                continue;
                            }
                            let cname = ctor_names.get(ci).ok_or_else(|| {
                                format!("invalid omitted Match arm ctor_idx {ci}")
                            })?;
                            let n_fields = cdecl.fields.len();
                            let n_pat = n_idx_wildcards + n_fields;
                            let ctor_pat = if n_pat == 0 {
                                format!("{ind_name}.{cname}")
                            } else {
                                format!("{ind_name}.{cname} {}", vec!["_"; n_pat].join(" "))
                            };
                            let mut field_env = Vec::with_capacity(p + n_fields);
                            for pa in param_args {
                                field_env.push(if n_fields == 0 {
                                    pa.clone()
                                } else {
                                    pa.shift(n_fields as isize, 0)
                                });
                            }
                            for fi in 0..n_fields {
                                field_env.push(Term::Var(n_fields - 1 - fi));
                            }
                            // `R1V-S4-02` / `R2V-S4-01`: push omitted constructor's field locals
                            // so `check_indices_disjoint` types `ia`/`ra` in the exact arm context,
                            // normalize both sides via `whnf`, and find a non-dependent index with
                            // a certified discharge; fail closed otherwise.
                            let pushed_omitted =
                                self.push_match_arm_locals(&scrut, ci, &mut subst_budget)?;
                            let mut witness_res: Result<Option<(usize, IndexDisjoint)>, String> =
                                Ok(None);
                            for (eq_pos, &j) in non_dep_indices.iter().enumerate() {
                                let Some(raw_ra) = cdecl.ret_indices.get(j) else {
                                    continue;
                                };
                                let ia = if n_fields == 0 {
                                    index_args[j].clone()
                                } else {
                                    index_args[j].shift(n_fields as isize, 0)
                                };
                                let ra =
                                    match try_subst_params(raw_ra, &field_env, &mut subst_budget) {
                                        Ok(t) => t,
                                        Err(e) => {
                                            witness_res = Err(e);
                                            break;
                                        }
                                    };
                                match self.check_indices_disjoint(&ia, &ra, 0) {
                                    Ok(Some(disj)) => {
                                        witness_res = Ok(Some((eq_pos, disj)));
                                        break;
                                    }
                                    Ok(None) => {}
                                    Err(e) => {
                                        witness_res = Err(e);
                                        break;
                                    }
                                }
                            }
                            self.pop_locals(pushed_omitted);
                            let Some((witness_eq_pos, disj)) = witness_res? else {
                                return Err(format!(
                                    "omitted Match arm '{}.{}' cannot be discharged by non-dependent index disjointness in Lean 4",
                                    scrut.data_name, cdecl.name
                                ));
                            };
                            let mut pats = vec!["_".to_string(); m];
                            pats.push(ctor_pat);
                            for eq_pos in 0..n_eq_witnesses {
                                if eq_pos == witness_eq_pos {
                                    pats.push("h_absurd".to_string());
                                } else {
                                    pats.push("_".to_string());
                                }
                            }
                            let discharge = disj.to_lean_discharge();
                            rendered_arms.push(format!("| {} => {discharge}", pats.join(", ")));
                        }
                    }
                    return Ok(format!(
                        "(match (motive := {} → {motive_body_s}) {} with {})",
                        motive_binders.join(" → "),
                        discrs.join(", "),
                        rendered_arms.join(" ")
                    ));
                }
                let mut ret_s = self.emit_term(ret_ty, depth + 1)?;
                let ret_comp_arity = comp_borrow_codomain_arity(self.env, ret_ty);
                // `BUG-X3`: emit Lean 4 structure projection `((scrut).f{idx} : ret)` for single-arm
                // variable projections on emitted `structure`s so kernel structure-eta `Refl` proofs hold!
                if self.structure_inds.contains(&scrut.data_name)
                    && arms.len() == 1
                    && arms[0].ctor_idx == 0
                    && let Term::Var(v) = arms[0].body
                    && v < arms[0].field_count
                {
                    let field_idx = arms[0].field_count - 1 - v;
                    return Ok(format!("(({scrut_s}).f{field_idx} : {ret_s})"));
                }
                let (ind_name, ctor_names) = self.lookup_inductive_and_ctors(&scrut.data_name)?;
                if arms.is_empty() {
                    return Ok(format!("((nomatch {scrut_s}) : {ret_s})"));
                }
                let n_idx_wildcards = self
                    .indexed_inds
                    .get(&scrut.data_name)
                    .copied()
                    .unwrap_or(0);
                let mut subst_budget = MAX_SUBST_NODES;
                let mut rendered_arms = Vec::with_capacity(arms.len());
                let mut arm_prop_arities: Vec<Option<usize>> = Vec::with_capacity(arms.len());
                for arm in arms {
                    let cname = ctor_names
                        .get(arm.ctor_idx)
                        .ok_or_else(|| format!("invalid Match arm ctor_idx {}", arm.ctor_idx))?;
                    let base = self.locals.len();
                    let n_fields =
                        self.push_match_arm_locals(&scrut, arm.ctor_idx, &mut subst_budget)?;
                    let mut pat_vars = Vec::with_capacity(n_idx_wildcards + n_fields);
                    for _ in 0..n_idx_wildcards {
                        pat_vars.push("_".to_string());
                    }
                    for fi in 0..n_fields {
                        pat_vars.push(format!("v{}", base + fi));
                    }
                    let arm_arity = if ret_comp_arity.is_some() {
                        self.term_emitted_prop_arity(&arm.body, depth + 1)
                    } else {
                        Ok(None)
                    };
                    // `R16-HB-08`: check each arm body against `ret_ty` (shifted for arm fields)
                    // for promoted higher-universe clashes!
                    let arm_clash = if self.promoted_levels.is_empty() {
                        Ok(())
                    } else {
                        let ret_ty_arm = if n_fields == 0 {
                            ret_ty.as_ref().clone()
                        } else {
                            ret_ty.shift(n_fields as isize, 0)
                        };
                        self.check_no_promoted_universe_clash(&ret_ty_arm, &arm.body, depth + 1)
                    };
                    let arm_body = self.emit_term(&arm.body, depth + 1);
                    self.pop_locals(n_fields);
                    arm_clash?;
                    arm_prop_arities.push(arm_arity?);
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
                if let Some(k) = ret_comp_arity {
                    let first = arm_prop_arities[0];
                    if arm_prop_arities.iter().any(|&a| a != first) {
                        return Err("Match arms mix erased Lean Prop and Type sorts".into());
                    }
                    if first == Some(k)
                        && let Some(rw) = self.rewrite_pi_codomain_to_prop(ret_ty, k, depth + 1)?
                    {
                        ret_s = rw;
                    }
                }
                Ok(format!(
                    "((match {scrut_s} with {}) : {ret_s})",
                    rendered_arms.join(" ")
                ))
            }
            Term::Eq { ty, lhs, rhs } => {
                self.check_no_promoted_universe_clash(ty, lhs, depth + 1)?;
                self.check_no_promoted_universe_clash(ty, rhs, depth + 1)?;
                // `R16-HB-06`: rewrite `Comp`/`Borrow` -> `Prop` at ANY arity `k >= 0`.
                let t = if let Some(k) = comp_borrow_codomain_arity(self.env, ty) {
                    let la = self.term_emitted_prop_arity(lhs, depth + 1)?;
                    let ra = self.term_emitted_prop_arity(rhs, depth + 1)?;
                    if la != ra {
                        return Err("Eq mixes erased Lean Prop and Type sorts".into());
                    }
                    if la == Some(k)
                        && let Some(rw) = self.rewrite_pi_codomain_to_prop(ty, k, depth + 1)?
                    {
                        rw
                    } else {
                        self.emit_term(ty, depth + 1)?
                    }
                } else {
                    self.emit_term(ty, depth + 1)?
                };
                let l = self.emit_term(lhs, depth + 1)?;
                let r = self.emit_term(rhs, depth + 1)?;
                Ok(format!("(@Eq {t} {l} {r})"))
            }
            Term::Refl { ty, val } => {
                self.check_no_promoted_universe_clash(ty, val, depth + 1)?;
                // `R16-HB-06`: rewrite `Comp`/`Borrow` -> `Prop` at ANY arity `k >= 0`.
                let t = if let Some(k) = comp_borrow_codomain_arity(self.env, ty)
                    && self.term_emitted_prop_arity(val, depth + 1)? == Some(k)
                    && let Some(rw) = self.rewrite_pi_codomain_to_prop(ty, k, depth + 1)?
                {
                    rw
                } else {
                    self.emit_term(ty, depth + 1)?
                };
                let v = self.emit_term(val, depth + 1)?;
                Ok(format!("(@Eq.refl {t} {v})"))
            }
            Term::ArrayTy { .. } => Err("uses staged host ArrayTy".into()),
            Term::Rec { .. } => Err("uses general Rec".into()),
            Term::TryAlt { .. } => Err("uses staged host TryAlt".into()),
        }
    }

    /// Check `DataTy` / `Ctor` type arguments against fixed `Type u` / `Comp`/`Borrow` parameters
    /// of canonical records and declared inductives (`R15-S4-01`, `R15-S4-02`).
    fn check_inductive_type_args(
        &mut self,
        data_name: &str,
        args: &[Term],
        depth: usize,
    ) -> Result<(), String> {
        if let Some(rec_fields) = parse_canonical_record_data_name(data_name) {
            for (i, a) in args.iter().enumerate() {
                if let Some((_, fsort)) = rec_fields.get(i)
                    && matches!(fsort, Sort::Comp(_, _) | Sort::Borrow(_))
                    && self.term_emitted_prop_arity(a, depth)? == Some(0)
                {
                    return Err(
                        "erased Borrow/Prop field type clashes with Type-sorted canonical record in Lean 4"
                            .into(),
                    );
                }
            }
            return Ok(());
        }
        if let Some(decl) = self.env.get_inductive(data_name) {
            let mut sb = MAX_SUBST_NODES;
            for (i, a) in args.iter().enumerate() {
                let pty_opt = if i < decl.params.len() {
                    Some(&decl.params[i].1)
                } else {
                    decl.indices.get(i - decl.params.len()).map(|(_, t)| t)
                };
                if let Some(pty) = pty_opt {
                    let inst_pty = try_subst_params(pty, &args[..i], &mut sb)?;
                    if let Some(p_arity) = comp_borrow_codomain_arity(self.env, &inst_pty)
                        && self.term_emitted_prop_arity(a, depth)? == Some(p_arity)
                    {
                        return Err(format!(
                            "erased Borrow/Prop type arg clashes with Type-sorted param of '{data_name}' in Lean 4"
                        ));
                    }
                    self.check_no_promoted_universe_clash(&inst_pty, a, depth)?;
                }
            }
        }
        Ok(())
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

/// Shared classification of a `DataDecl` SCC (`R15-S4-07`): determines whether a mutual `:data`
/// group needs index promotion (`use_indices`).
fn mutual_data_scc_uses_indices(obj: &ResolvedObject, scc: &[String]) -> bool {
    let scc_set: BTreeSet<String> = scc.iter().cloned().collect();
    let first_params = obj
        .slots
        .get(&SlotPath::from_dotted(&scc[0]))
        .and_then(|s| match s {
            ResolvedSlot::DataDecl { params, .. } => Some(params),
            _ => None,
        });
    for name in scc {
        if let Some(ResolvedSlot::DataDecl {
            params,
            indices,
            ctors,
            ..
        }) = obj.slots.get(&SlotPath::from_dotted(name))
            && (first_params != Some(params)
                || data_decl_has_nonuniform_recursion(&scc_set, params, indices, ctors))
        {
            return true;
        }
    }
    false
}

fn ctor_has_dependent_fields(c: &CtorDecl) -> bool {
    c.fields.iter().enumerate().any(|(fi, (_, fty))| {
        if fi == 0 {
            return false;
        }
        let mut stack = vec![(fty, 0usize)];
        while let Some((t, d)) = stack.pop() {
            if let Term::Var(v) = t
                && v.checked_sub(d).is_some_and(|r| r < fi)
            {
                return true;
            }
            let _ = t.try_visit_children(&mut |delta, ch| {
                stack.push((ch, d + delta));
                Ok::<(), ()>(())
            });
        }
        false
    })
}

/// Shared classification of a single `DataDecl`: returns `(emit_as_struct, use_indices)`.
fn single_data_classification(
    name: &str,
    params: &[(Usage, Term)],
    indices: &[(Usage, Term)],
    ctors: &[CtorDecl],
    is_prop: bool,
    is_self_rec: bool,
) -> (bool, bool) {
    let emit_as_struct = !is_self_rec
        && !is_prop
        && indices.is_empty()
        && ctors.len() == 1
        && !ctor_has_dependent_fields(&ctors[0]);
    let scc_set: BTreeSet<String> = std::iter::once(name.to_string()).collect();
    let use_indices = is_self_rec
        && !params.is_empty()
        && data_decl_has_nonuniform_recursion(&scc_set, params, indices, ctors);
    (emit_as_struct, use_indices)
}

/// Compute `structure_inds` and `indexed_inds` for `obj` using the exact same classification
/// rules as `export_resolved_object_to_lean` so `export_erased_term_to_lean(_, Some(obj))`
/// emits identical `.f{idx}` projections and `_` index wildcards (`R15-S4-07`).
fn classify_object_inductives(
    obj: &ResolvedObject,
    canonical_records: &BTreeMap<String, Vec<(String, Sort)>>,
) -> (BTreeSet<String>, BTreeMap<String, usize>) {
    let mut structure_inds: BTreeSet<String> = canonical_records.keys().cloned().collect();
    let mut indexed_inds: BTreeMap<String, usize> = BTreeMap::new();
    let mut data_nodes: Vec<String> = Vec::new();
    let mut data_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut scratch_recs: BTreeMap<String, Vec<(String, Sort)>> = BTreeMap::new();

    for (sp, slot) in &obj.slots {
        let sym = sp.env_symbol();
        match slot {
            ResolvedSlot::StructDecl { .. } => {
                structure_inds.insert(sym);
            }
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                ..
            } => {
                let mut deps = BTreeSet::new();
                for (_, pty) in params.iter().chain(indices.iter()) {
                    let _ = scan_term_for_lean_export(pty, &mut deps, &mut scratch_recs);
                }
                for c in ctors {
                    for (_, fty) in &c.fields {
                        let _ = scan_term_for_lean_export(fty, &mut deps, &mut scratch_recs);
                    }
                    for r in &c.ret_indices {
                        let _ = scan_term_for_lean_export(r, &mut deps, &mut scratch_recs);
                    }
                }
                data_nodes.push(sym.clone());
                data_deps.insert(sym, deps);
            }
            _ => {}
        }
    }

    for scc in tarjan_sccs(&data_nodes, &data_deps) {
        if scc.len() > 1 {
            if mutual_data_scc_uses_indices(obj, &scc) {
                for name in &scc {
                    if let Some(ResolvedSlot::DataDecl { params, .. }) =
                        obj.slots.get(&SlotPath::from_dotted(name))
                        && !params.is_empty()
                    {
                        indexed_inds.insert(name.clone(), params.len());
                    }
                }
            }
        } else if let Some(name) = scc.first()
            && let Some(ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                is_prop,
                ..
            }) = obj.slots.get(&SlotPath::from_dotted(name))
        {
            let is_self_rec = data_deps.get(name).is_some_and(|ds| ds.contains(name));
            let (emit_as_struct, use_indices) =
                single_data_classification(name, params, indices, ctors, *is_prop, is_self_rec);
            if emit_as_struct {
                structure_inds.insert(name.clone());
            } else if use_indices {
                indexed_inds.insert(name.clone(), params.len());
            }
        }
    }
    (structure_inds, indexed_inds)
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
    let (env, structure_inds, indexed_inds) = if let Some(o) = obj {
        let e = build_export_env(o, &canonical_records);
        let (s_inds, i_inds) = classify_object_inductives(o, &canonical_records);
        (e, s_inds, i_inds)
    } else {
        let mut e = Env::new();
        populate_proof_builtins(&mut e);
        for (name, fields) in &canonical_records {
            let _ = e.register_inductive_group(vec![canonical_record_inductive_spec(name, fields)]);
        }
        (
            e,
            canonical_records.keys().cloned().collect(),
            BTreeMap::new(),
        )
    };
    let empty_prop_arity = BTreeMap::new();
    let empty_lean_prop_arity = BTreeMap::new();
    let empty_eff_univ = BTreeMap::new();
    let empty_promoted = BTreeMap::new();
    let mut exporter = TermExporter::new(
        &env,
        obj,
        None,
        &structure_inds,
        &indexed_inds,
        &empty_prop_arity,
        &empty_lean_prop_arity,
        &empty_eff_univ,
        &empty_promoted,
    );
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
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                ..
            } => {
                let mut r = Ok(());
                for (_, pty) in params.iter().chain(indices.iter()) {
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
                    for ridx in &c.ret_indices {
                        if r.is_ok() {
                            r = scan_term_for_lean_export(ridx, &mut deps, &mut canonical_records);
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

    // 4. `O(V + E)` reverse-adjacency worklist propagation (`R3H-HC-04`): skip any slot with a
    //    non-inductive self-reference, an unresolved external dep, or a transitive dep on a
    //    skipped slot (replacing the previous `O(N^2)` fixed-point scan).
    let all_slot_names: BTreeSet<String> = obj.slots.keys().map(SlotPath::env_symbol).collect();
    let mut rev_deps: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut skip_queue: VecDeque<String> = skipped.keys().cloned().collect();
    for (sym, deps) in &slot_deps {
        if skipped.contains_key(sym) {
            continue;
        }
        let mut initial_reason: Option<String> = None;
        for dep in deps {
            if dep == sym {
                // Self-reference is allowed ONLY for `DataDecl` (recursive inductive).
                let sp = SlotPath::from_dotted(sym);
                if !matches!(obj.slots.get(&sp), Some(ResolvedSlot::DataDecl { .. })) {
                    initial_reason = Some(format!("non-inductive self-reference '{dep}'"));
                    break;
                }
                continue;
            }
            if !all_slot_names.contains(dep) {
                initial_reason = Some(format!("unresolved external slot '{dep}'"));
                break;
            }
            if skipped.contains_key(dep) {
                initial_reason = Some(format!("depends on skipped slot '{dep}'"));
                break;
            }
        }
        if let Some(reason) = initial_reason {
            skipped.insert(sym.clone(), reason);
            skip_queue.push_back(sym.clone());
        } else {
            for dep in deps {
                if dep != sym {
                    rev_deps.entry(dep.as_str()).or_default().push(sym.as_str());
                }
            }
        }
    }
    while let Some(bad) = skip_queue.pop_front() {
        if let Some(dependents) = rev_deps.get(bad.as_str()) {
            for &dependent in dependents {
                if !skipped.contains_key(dependent) {
                    skipped.insert(
                        dependent.to_string(),
                        format!("depends on skipped slot '{bad}'"),
                    );
                    skip_queue.push_back(dependent.to_string());
                }
            }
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
    let mut slot_rewritten_prop_arity: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut slot_lean_prop_arity: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut slot_effective_universe: BTreeMap<(String, usize), u32> = BTreeMap::new();
    let mut promoted_levels: BTreeMap<String, u32> = BTreeMap::new();

    // 6a. Canonical synthetic record `structure`s (gives Lean 4 definitional structure eta, `BUG-X3`,
    //     and universe polymorphism over promoted higher-universe inductives, `R15-S4-01`!).
    for (rec_name, fields) in &canonical_records {
        let ind_name = rec_lean_name(rec_name);
        let mut param_binders = Vec::with_capacity(fields.len());
        let mut u_params: Vec<String> = Vec::new();
        for (i, (_, sort)) in fields.iter().enumerate() {
            let v = format!("v{i}");
            if sort.is_prop() {
                param_binders.push(format!("({v} : Prop)"));
            } else {
                let u = format!("u{i}");
                param_binders.push(format!("({v} : Type {u})"));
                u_params.push(u);
            }
        }
        let u_suffix = if u_params.is_empty() {
            String::new()
        } else {
            format!(".{{{}}}", u_params.join(", "))
        };
        let target_ty = match u_params.as_slice() {
            [] => "Type".to_string(),
            [u] => format!("Type {u}"),
            _ => {
                let mut expr = u_params.last().unwrap().clone();
                for u in u_params[..u_params.len() - 1].iter().rev() {
                    expr = format!("(max {u} {expr})");
                }
                format!("Type {expr}")
            }
        };
        let _ = writeln!(
            body,
            "-- Canonical desugared record structure `{}`",
            sanitize_lean_comment(rec_name)
        );
        if param_binders.is_empty() {
            let _ = writeln!(body, "structure {ind_name}{u_suffix} : {target_ty} where");
        } else {
            let _ = writeln!(
                body,
                "structure {ind_name}{u_suffix} {} : {target_ty} where",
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
        // `R16-HC-03`: immediately skip any slot/SCC whose upstream dependency was dropped during
        // emission so downstream slots don't waste `TermExporter` work on already-doomed closures.
        let scc_set: BTreeSet<&str> = scc.iter().map(String::as_str).collect();
        if let Some(bad_dep) = scc.iter().find_map(|name| {
            slot_deps.get(name).and_then(|deps| {
                deps.iter()
                    .find(|d| !scc_set.contains(d.as_str()) && !allowed.contains(*d))
            })
        }) {
            let reason = format!("depends on skipped slot '{bad_dep}'");
            for name in scc {
                allowed.remove(&name);
                skipped.insert(name, reason.clone());
            }
            continue;
        }
        if scc.len() > 1 {
            // Mutually recursive `:data` SCC (`BUG-X5` + `R15-S4-01`): unify `scc_level` across all
            // members of the `mutual` block and propagate promoted universe levels downstream.
            let use_indices = mutual_data_scc_uses_indices(obj, &scc);
            let mut scc_level = 0u32;
            let mut level_err: Option<String> = None;
            for name in &scc {
                if let Some(ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    is_prop,
                    ..
                }) = obj.slots.get(&SlotPath::from_dotted(name))
                {
                    match compute_data_lean_level(
                        &env,
                        obj,
                        &allowed,
                        &structure_inds,
                        &indexed_inds,
                        &slot_rewritten_prop_arity,
                        &slot_lean_prop_arity,
                        &slot_effective_universe,
                        &promoted_levels,
                        name,
                        params,
                        indices,
                        ctors,
                        *is_prop,
                        use_indices,
                    ) {
                        Ok(l) => scc_level = scc_level.max(l),
                        Err(e) => {
                            level_err = Some(e);
                            break;
                        }
                    }
                }
            }
            if let Some(e) = level_err {
                for name in scc {
                    allowed.remove(&name);
                    skipped.insert(name, e.clone());
                }
                continue;
            }
            // `R1V-S4-03`: Lean 4 forbids mixing `Prop` and `Type u` inductives in a single
            // `mutual` block, and a `Prop` inductive must never be promoted into `scc_promoted`.
            let mut has_prop_ind = false;
            let mut has_type_ind = false;
            for name in &scc {
                if let Some(ResolvedSlot::DataDecl { is_prop, .. }) =
                    obj.slots.get(&SlotPath::from_dotted(name))
                {
                    if *is_prop {
                        has_prop_ind = true;
                    } else {
                        has_type_ind = true;
                    }
                }
            }
            if has_prop_ind && has_type_ind {
                for name in scc {
                    allowed.remove(&name);
                    skipped.insert(
                        name,
                        "mutual data group mixes Prop and Type inductives in Lean 4".into(),
                    );
                }
                continue;
            }
            // Tentatively record promoted levels for SCC members in-place (rolling back on error)
            // so intra-SCC fixed-universe checks work without `O(N^2)` `BTreeMap` cloning (`R4T-T2-02`).
            let mut scc_added_promoted: Vec<(String, Option<u32>)> = Vec::new();
            for name in &scc {
                if let Some(d) = env.get_inductive(name)
                    && !d.is_prop
                    && scc_level > d.level
                {
                    let prev = promoted_levels.insert(name.clone(), scc_level);
                    scc_added_promoted.push((name.clone(), prev));
                }
            }
            let mut block = String::from("mutual\n");
            let mut ok = true;
            for name in &scc {
                let sp = SlotPath::from_dotted(name);
                if let Some(ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    is_prop,
                    ..
                }) = obj.slots.get(&sp)
                {
                    match emit_data_decl_lean(
                        &env,
                        obj,
                        &allowed,
                        &structure_inds,
                        &indexed_inds,
                        &slot_rewritten_prop_arity,
                        &slot_lean_prop_arity,
                        &slot_effective_universe,
                        &promoted_levels,
                        name,
                        params,
                        indices,
                        ctors,
                        *is_prop,
                        false,
                        use_indices,
                        scc_level,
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
                for (name, prev) in scc_added_promoted.into_iter().rev() {
                    if let Some(p) = prev {
                        promoted_levels.insert(name, p);
                    } else {
                        promoted_levels.remove(&name);
                    }
                }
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
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                is_prop,
                ..
            } => {
                let is_self_rec = slot_deps.get(name).is_some_and(|ds| ds.contains(name));
                let (emit_as_struct, use_indices) =
                    single_data_classification(name, params, indices, ctors, *is_prop, is_self_rec);
                let decl_level = match compute_data_lean_level(
                    &env,
                    obj,
                    &allowed,
                    &structure_inds,
                    &indexed_inds,
                    &slot_rewritten_prop_arity,
                    &slot_lean_prop_arity,
                    &slot_effective_universe,
                    &promoted_levels,
                    name,
                    params,
                    indices,
                    ctors,
                    *is_prop,
                    use_indices,
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        allowed.remove(name);
                        skipped.insert(name.clone(), e);
                        continue;
                    }
                };
                let orig = env.get_inductive(name).map_or(0, |d| d.level);
                let added_prev = if decl_level > orig {
                    Some(promoted_levels.insert(name.clone(), decl_level))
                } else {
                    None
                };
                match emit_data_decl_lean(
                    &env,
                    obj,
                    &allowed,
                    &structure_inds,
                    &indexed_inds,
                    &slot_rewritten_prop_arity,
                    &slot_lean_prop_arity,
                    &slot_effective_universe,
                    &promoted_levels,
                    name,
                    params,
                    indices,
                    ctors,
                    *is_prop,
                    emit_as_struct,
                    use_indices,
                    decl_level,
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
                        if let Some(prev) = added_prev {
                            if let Some(p) = prev {
                                promoted_levels.insert(name.clone(), p);
                            } else {
                                promoted_levels.remove(name);
                            }
                        }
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
                    &slot_rewritten_prop_arity,
                    &slot_lean_prop_arity,
                    &slot_effective_universe,
                    &promoted_levels,
                    name,
                    fields,
                ) {
                    Ok((src, decl_level)) => {
                        let orig = env.get_inductive(name).map_or(0, |d| d.level);
                        if decl_level > orig {
                            promoted_levels.insert(name.clone(), decl_level);
                        }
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
                let contract_sorts = infer_with_sorts(&env, &[], contract, Usage::Zero)
                    .ok()
                    .map(|(_, s)| s);
                let mut exp = TermExporter::new(
                    &env,
                    Some(obj),
                    Some(&allowed),
                    &structure_inds,
                    &indexed_inds,
                    &slot_rewritten_prop_arity,
                    &slot_lean_prop_arity,
                    &slot_effective_universe,
                    &promoted_levels,
                )
                .with_sorts(contract_sorts.as_ref());
                match exp.emit_term(contract, 0) {
                    Ok(ty_s) => {
                        let _ = writeln!(
                            body,
                            "-- Open abstract interface slot `{}`",
                            sanitize_lean_comment(name)
                        );
                        let _ = writeln!(body, "axiom {} : {ty_s}\n", slot_lean_name(name));
                        slot_rewritten_prop_arity.insert(name.clone(), None);
                        slot_lean_prop_arity
                            .insert(name.clone(), native_prop_codomain_arity(&env, contract));
                        if let Some((arity, s)) = sort_codomain_arity_and_sort(&env, contract) {
                            slot_effective_universe.insert(
                                (name.clone(), arity),
                                if s.is_prop() { 0 } else { s.level() },
                            );
                        }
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
                // Record authoritative per-subterm sorts once via `glam-kernel` (`ErasedIr` Phase I1)
                // so `TermExporter` resolves sorts/Prop in `O(1)` without redundant re-inference.
                let mut merged_sorts = check_with_sorts(&env, elab, contract).ok();
                if let Ok((_, cs)) = infer_with_sorts(&env, &[], contract, Usage::Zero) {
                    match &mut merged_sorts {
                        Some(ms) => {
                            ms.nodes.extend(cs.nodes);
                            ms.match_data.extend(cs.match_data);
                        }
                        None => merged_sorts = Some(cs),
                    }
                }
                let mut exp = TermExporter::new(
                    &env,
                    Some(obj),
                    Some(&allowed),
                    &structure_inds,
                    &indexed_inds,
                    &slot_rewritten_prop_arity,
                    &slot_lean_prop_arity,
                    &slot_effective_universe,
                    &promoted_levels,
                )
                .with_sorts(merged_sorts.as_ref());
                let (ty_res, rewritten_prop_arity) = match exp
                    .rewrite_lean_prop_type_for_val(contract, elab, 0)
                {
                    Ok(Some((rewritten, arity))) => (Ok(rewritten), Some(arity)),
                    Ok(None) => {
                        if let Err(e) = exp.check_no_promoted_universe_clash(contract, elab, 0) {
                            (Err(e), None)
                        } else {
                            (exp.emit_term(contract, 0), None)
                        }
                    }
                    Err(e) => (Err(e), None),
                };
                let is_prop = if rewritten_prop_arity.is_some() {
                    false
                } else {
                    match exp.is_lean_prop_valued_type(contract) {
                        Ok(b) => b,
                        Err(e) => {
                            allowed.remove(name);
                            skipped.insert(name.clone(), e);
                            continue;
                        }
                    }
                };
                let val_res = exp.emit_term(elab, 0);
                let eff_u_res: Result<Option<(usize, u32)>, String> =
                    if ty_res.is_ok() && val_res.is_ok() {
                        if let Some((arity, s)) = sort_codomain_arity_and_sort(&env, contract) {
                            if s.is_prop() || rewritten_prop_arity == Some(arity) {
                                Ok(Some((arity, 0)))
                            } else {
                                exp.effective_lean_universe_after_apps(elab, arity, 0)
                                    .map(|u| Some((arity, u)))
                            }
                        } else {
                            Ok(None)
                        }
                    } else {
                        Ok(None)
                    };
                match (ty_res, val_res, eff_u_res) {
                    (Ok(ty_s), Ok(val_s), Ok(eff_u)) => {
                        let lname = slot_lean_name(name);
                        let _ = writeln!(body, "-- Slot `{}`", sanitize_lean_comment(name));
                        if is_prop {
                            let _ = writeln!(body, "theorem {lname} : {ty_s} :=\n  {val_s}\n");
                            theorem_names.push(lname);
                        } else {
                            let _ = writeln!(body, "def {lname} : {ty_s} :=\n  {val_s}\n");
                        }
                        slot_rewritten_prop_arity.insert(name.clone(), rewritten_prop_arity);
                        let lean_prop_arity = rewritten_prop_arity
                            .or_else(|| native_prop_codomain_arity(&env, contract));
                        slot_lean_prop_arity.insert(name.clone(), lean_prop_arity);
                        if let Some((arity, u)) = eff_u {
                            slot_effective_universe.insert((name.clone(), arity), u);
                        }
                        exported_terms.push(name.clone());
                    }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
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
/// matched inductives before functions that eliminate them (`R4T-T2-02`: zero-clone
/// `Vec<LocalEntry>` + strict `MAX_SLOT_EXPORT_WORK` budget).
fn collect_match_ind_deps(
    env: &Env,
    root: &Term,
    out_deps: &mut BTreeSet<String>,
    canonical_records: &mut BTreeMap<String, Vec<(String, Sort)>>,
) -> Result<(), String> {
    fn charge(budget: &mut usize, cost: usize) -> Result<(), String> {
        if cost > *budget {
            return Err("exceeded Lean export work budget".into());
        }
        *budget -= cost;
        Ok(())
    }
    fn infer_metered(
        env: &Env,
        locals: &mut Vec<LocalEntry>,
        term: &Term,
        budget: &mut usize,
    ) -> Result<Term, String> {
        if let Term::Global(gk) = term {
            return env
                .get(gk)
                .map(|d| d.ty.clone())
                .ok_or_else(|| format!("unknown global {gk:?}"));
        }
        charge(budget, (locals.len() / 16).max(1))?;
        infer_with_ctx(env, locals, term).map_err(|e| format!("{e:?}"))
    }
    fn walk(
        env: &Env,
        locals: &mut Vec<LocalEntry>,
        term: &Term,
        depth: usize,
        out_deps: &mut BTreeSet<String>,
        canonical_records: &mut BTreeMap<String, Vec<(String, Sort)>>,
        budget: &mut usize,
    ) -> Result<(), String> {
        charge(budget, 1)?;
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
                if let Err(e) = charge(budget, 1)
                    .and_then(|()| {
                        walk(
                            env,
                            locals,
                            ty,
                            depth + 1,
                            out_deps,
                            canonical_records,
                            budget,
                        )
                    })
                    .and_then(|()| {
                        walk(
                            env,
                            locals,
                            val,
                            depth + 1,
                            out_deps,
                            canonical_records,
                            budget,
                        )
                    })
                {
                    locals.truncate(locals.len() - pushed);
                    return Err(e);
                }
                locals.push(LocalEntry {
                    mult: *mult,
                    ty: (**ty).clone(),
                });
                pushed += 1;
                cur = body;
            }
            let r = walk(
                env,
                locals,
                cur,
                depth + 1,
                out_deps,
                canonical_records,
                budget,
            );
            locals.truncate(locals.len() - pushed);
            return r;
        }
        match term {
            Term::Match {
                scrutinee,
                motive_arity,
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
                    budget,
                )?;
                let scrut_ty = infer_metered(env, locals, scrutinee, budget)
                    .map_err(|e| format!("cannot infer Match scrutinee type: {e}"))?;
                let mut inner_ty = whnf(env, &scrut_ty, EXPORT_WHNF_FUEL)
                    .map_err(|e| format!("cannot normalize Match scrutinee: {e:?}"))?;
                let is_borrowed = matches!(inner_ty, Term::BorrowTy(_));
                if let Term::BorrowTy(ref inner) = inner_ty {
                    inner_ty = whnf(env, inner, EXPORT_WHNF_FUEL)
                        .map_err(|e| format!("cannot normalize BorrowTy scrutinee: {e:?}"))?;
                }
                let Term::DataTy {
                    name: ref data_name,
                    args: ref all_args,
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
                let p_len = decl.params.len().min(all_args.len());
                let type_args = &all_args[..p_len];
                let mut subst_budget = MAX_SUBST_NODES;
                if *motive_arity == 0 {
                    walk(
                        env,
                        locals,
                        ret_ty,
                        depth + 1,
                        out_deps,
                        canonical_records,
                        budget,
                    )?;
                } else {
                    let base = locals.len();
                    for (j, (_, ity)) in decl.indices.iter().enumerate() {
                        let inst = match try_subst_params_under_binders(
                            ity,
                            type_args,
                            j,
                            &mut subst_budget,
                        ) {
                            Ok(t) => t,
                            Err(e) => {
                                locals.truncate(base);
                                return Err(e);
                            }
                        };
                        locals.push(LocalEntry {
                            mult: Usage::Zero,
                            ty: inst,
                        });
                    }
                    let q = decl.indices.len();
                    let mut margs: Vec<Term> =
                        type_args.iter().map(|a| a.shift(q as isize, 0)).collect();
                    for j in (0..q).rev() {
                        margs.push(Term::Var(j));
                    }
                    let dt = Term::DataTy {
                        name: decl.name.clone(),
                        args: margs,
                    };
                    locals.push(LocalEntry {
                        mult: Usage::Zero,
                        ty: if is_borrowed { borrow_wrap(dt) } else { dt },
                    });
                    let r = walk(
                        env,
                        locals,
                        ret_ty,
                        depth + 1,
                        out_deps,
                        canonical_records,
                        budget,
                    );
                    locals.truncate(base);
                    r?;
                }
                for arm in arms {
                    let cdecl = decl
                        .ctors
                        .get(arm.ctor_idx)
                        .ok_or_else(|| format!("missing CtorDecl {}", arm.ctor_idx))?;
                    let base = locals.len();
                    for (fi, (fm, ft)) in cdecl.fields.iter().enumerate() {
                        let shifted = match try_subst_params_under_binders(
                            ft,
                            type_args,
                            fi,
                            &mut subst_budget,
                        ) {
                            Ok(s) => s,
                            Err(e) => {
                                locals.truncate(base);
                                return Err(e);
                            }
                        };
                        let field_local = if is_borrowed && *fm != Usage::Zero {
                            if let Err(e) = charge(budget, (locals.len() / 16).max(1)) {
                                locals.truncate(base);
                                return Err(e);
                            }
                            if !is_copyable_type_with_ctx(env, locals, &shifted) {
                                LocalEntry {
                                    mult: Usage::Many,
                                    ty: borrow_wrap(shifted),
                                }
                            } else {
                                LocalEntry {
                                    mult: *fm,
                                    ty: shifted,
                                }
                            }
                        } else {
                            LocalEntry {
                                mult: *fm,
                                ty: shifted,
                            }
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
                        budget,
                    );
                    locals.truncate(base);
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
                    budget,
                )?;
                locals.push(LocalEntry {
                    mult: *mult,
                    ty: (**param_ty).clone(),
                });
                let r = walk(
                    env,
                    locals,
                    body_ty,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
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
                    budget,
                )?;
                locals.push(LocalEntry {
                    mult: *mult,
                    ty: (**param_ty).clone(),
                });
                let r = walk(
                    env,
                    locals,
                    body,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
                locals.pop();
                r
            }
            Term::Sigma {
                fst_mult,
                fst_ty,
                snd_ty,
            } => {
                walk(
                    env,
                    locals,
                    fst_ty,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                )?;
                locals.push(LocalEntry {
                    mult: *fst_mult,
                    ty: (**fst_ty).clone(),
                });
                let r = walk(
                    env,
                    locals,
                    snd_ty,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
                locals.pop();
                r
            }
            Term::LetPair { pair, body } => {
                walk(
                    env,
                    locals,
                    pair,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                )?;
                let pair_ty = infer_metered(env, locals, pair, budget)
                    .map_err(|e| format!("cannot infer LetPair type: {e}"))?;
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
                locals.push(LocalEntry {
                    mult: fst_mult,
                    ty: (**fst_ty).clone(),
                });
                locals.push(LocalEntry {
                    mult: Usage::Many,
                    ty: (**snd_ty).clone(),
                });
                let r = walk(
                    env,
                    locals,
                    body,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
                locals.pop();
                locals.pop();
                r
            }
            Term::Borrow { target, obs, cont } => {
                walk(
                    env,
                    locals,
                    target,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                )?;
                let tgt_ty = infer_metered(env, locals, target, budget)
                    .map_err(|e| format!("cannot infer Borrow target type: {e}"))?;
                let tgt_whnf =
                    whnf(env, &tgt_ty, EXPORT_WHNF_FUEL).unwrap_or_else(|_| tgt_ty.clone());
                locals.push(LocalEntry {
                    mult: Usage::Many,
                    ty: borrow_wrap(tgt_whnf),
                });
                let r_obs = walk(
                    env,
                    locals,
                    obs,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
                let obs_ty = infer_metered(env, locals, obs, budget)
                    .map_err(|e| format!("cannot infer Borrow obs type: {e}"));
                locals.pop();
                r_obs?;
                let obs_ty = obs_ty?;
                locals.push(LocalEntry {
                    mult: Usage::Many,
                    ty: tgt_ty,
                });
                locals.push(LocalEntry {
                    mult: Usage::Many,
                    ty: obs_ty,
                });
                let r_cont = walk(
                    env,
                    locals,
                    cont,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                );
                locals.pop();
                locals.pop();
                r_cont
            }
            other => other.try_visit_children(&mut |_, child| {
                walk(
                    env,
                    locals,
                    child,
                    depth + 1,
                    out_deps,
                    canonical_records,
                    budget,
                )
            }),
        }
    }
    let mut locals = Vec::new();
    let mut budget = MAX_SLOT_EXPORT_WORK;
    walk(
        env,
        &mut locals,
        root,
        0,
        out_deps,
        canonical_records,
        &mut budget,
    )
}

/// Detect whether any constructor of `DataDecl` recursively invokes any member of `scc_names`
/// with non-uniform parameter arguments (`args[..k] != [Var(d+fi+k-1), ..., Var(d+fi)]`) (`BUG-X5`).
fn data_decl_has_nonuniform_recursion(
    scc_names: &BTreeSet<String>,
    params: &[(Usage, Term)],
    indices: &[(Usage, Term)],
    ctors: &[CtorDecl],
) -> bool {
    let k = params.len();
    let total = k + indices.len();
    for c in ctors {
        for (fi, (_, fty)) in c.fields.iter().enumerate() {
            let mut stack: Vec<(&Term, usize)> = vec![(fty, 0)];
            while let Some((t, d)) = stack.pop() {
                if let Term::DataTy { name, args } = t
                    && scc_names.contains(name)
                {
                    if args.len() != total {
                        return true;
                    }
                    for (i, a) in args[..k].iter().enumerate() {
                        let expected = Term::Var(d + fi + (k - 1 - i));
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

/// Compute the minimum Lean 4 universe level required for a `:data` declaration, accounting
/// for index promotion (`use_indices`) and any promoted upstream inductives (`R15-S4-01`).
#[allow(clippy::too_many_arguments)]
fn compute_data_lean_level(
    env: &Env,
    obj: &ResolvedObject,
    allowed: &BTreeSet<String>,
    structure_inds: &BTreeSet<String>,
    indexed_inds: &BTreeMap<String, usize>,
    slot_rewritten_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_lean_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_effective_universe: &BTreeMap<(String, usize), u32>,
    promoted_levels: &BTreeMap<String, u32>,
    name: &str,
    params: &[(Usage, Term)],
    indices: &[(Usage, Term)],
    ctors: &[CtorDecl],
    is_prop: bool,
    use_indices: bool,
) -> Result<u32, String> {
    if is_prop {
        return Ok(0);
    }
    let mut level = env.get_inductive(name).map_or(0, |d| d.level);
    let mut exp = TermExporter::new(
        env,
        Some(obj),
        Some(allowed),
        structure_inds,
        indexed_inds,
        slot_rewritten_prop_arity,
        slot_lean_prop_arity,
        slot_effective_universe,
        promoted_levels,
    );
    for (pm, pty) in params {
        if use_indices {
            if let Some(psort) = exp.infer_term_metered(pty)?
                && let Term::Sort(s) = whnf_unwrap_erased_ty(env, &psort)
            {
                level = level.max(s.level());
            }
            if !promoted_levels.is_empty() && !exp.is_lean_prop_valued_type(pty)? {
                level = level.max(exp.effective_lean_universe_of_type(pty, 0)?);
            }
        }
        exp.push_local(*pm, pty.clone(), None);
    }
    let p_len = exp.locals.len();
    for (im, ity) in indices {
        if let Some(isort) = exp.infer_term_metered(ity)?
            && let Term::Sort(s) = whnf_unwrap_erased_ty(env, &isort)
        {
            level = level.max(s.level());
        }
        if !promoted_levels.is_empty() && !exp.is_lean_prop_valued_type(ity)? {
            level = level.max(exp.effective_lean_universe_of_type(ity, 0)?);
        }
        exp.push_local(*im, ity.clone(), None);
    }
    exp.pop_locals(exp.locals.len() - p_len);
    if !promoted_levels.is_empty() {
        for c in ctors {
            for (fm, fty) in &c.fields {
                if !exp.is_lean_prop_valued_type(fty)? {
                    level = level.max(exp.effective_lean_universe_of_type(fty, 0)?);
                }
                exp.push_local(*fm, fty.clone(), None);
            }
            exp.pop_locals(c.fields.len());
        }
    }
    Ok(level)
}

#[allow(clippy::too_many_arguments)]
fn emit_data_decl_lean(
    env: &Env,
    obj: &ResolvedObject,
    allowed: &BTreeSet<String>,
    structure_inds: &BTreeSet<String>,
    indexed_inds: &BTreeMap<String, usize>,
    slot_rewritten_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_lean_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_effective_universe: &BTreeMap<(String, usize), u32>,
    promoted_levels: &BTreeMap<String, u32>,
    name: &str,
    params: &[(Usage, Term)],
    indices: &[(Usage, Term)],
    ctors: &[CtorDecl],
    is_prop: bool,
    emit_as_struct: bool,
    use_indices: bool,
    level: u32,
) -> Result<String, String> {
    let ind_name = slot_lean_name(name);

    let mut exp = TermExporter::new(
        env,
        Some(obj),
        Some(allowed),
        structure_inds,
        indexed_inds,
        slot_rewritten_prop_arity,
        slot_lean_prop_arity,
        slot_effective_universe,
        promoted_levels,
    );
    let mut param_binders = Vec::with_capacity(params.len());
    let mut param_vars = Vec::with_capacity(params.len());
    for (i, (pm, pty)) in params.iter().enumerate() {
        let pt = exp.emit_term(pty, 0)?;
        let v = format!("v{i}");
        param_binders.push(format!("({v} : {pt})"));
        param_vars.push(v);
        exp.push_local(*pm, pty.clone(), None);
    }
    let p_len = exp.locals.len();
    let mut index_binders = Vec::with_capacity(indices.len());
    for (j, (im, ity)) in indices.iter().enumerate() {
        let it = exp.emit_term(ity, 0)?;
        let v = format!("v{}", p_len + j);
        index_binders.push(format!("({v} : {it})"));
        exp.push_local(*im, ity.clone(), None);
    }
    exp.pop_locals(indices.len());

    let target_ty = if is_prop {
        "Prop".to_string()
    } else if level == 0 {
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
        for (fi, (fm, fty)) in c.fields.iter().enumerate() {
            let ft = exp.emit_term(fty, 0)?;
            let _ = writeln!(out, "  f{fi} : {ft}");
            exp.push_local(*fm, fty.clone(), None);
        }
        exp.pop_locals(c.fields.len());
        return Ok(out);
    }

    let _ = writeln!(
        out,
        "-- Inductive `:data` `{}`",
        sanitize_lean_comment(name)
    );
    let mut right_arrows = Vec::new();
    if use_indices {
        right_arrows.extend(param_binders.iter().cloned());
    }
    right_arrows.extend(index_binders.iter().cloned());
    let header_rhs = if right_arrows.is_empty() {
        target_ty.clone()
    } else {
        format!("{} → {target_ty}", right_arrows.join(" → "))
    };
    if use_indices || param_binders.is_empty() {
        let _ = writeln!(out, "inductive {ind_name} : {header_rhs} where");
    } else {
        let _ = writeln!(
            out,
            "inductive {ind_name} {} : {header_rhs} where",
            param_binders.join(" ")
        );
    }
    let binders_prefix = if use_indices && !param_binders.is_empty() {
        format!(" {}", param_binders.join(" "))
    } else {
        String::new()
    };
    for c in ctors {
        let cname = ctor_lean_name(&c.name);
        let mut field_binders = Vec::with_capacity(c.fields.len());
        for (fi, (fm, fty)) in c.fields.iter().enumerate() {
            let ft = exp.emit_term(fty, 0)?;
            let fv = format!("v{}", p_len + fi);
            field_binders.push(format!("({fv} : {ft})"));
            exp.push_local(*fm, fty.clone(), None);
        }
        let mut ret_parts = Vec::with_capacity(1 + c.ret_indices.len());
        ret_parts.push(app_head.clone());
        let mut idx_sb = MAX_SUBST_NODES;
        for (j, ridx) in c.ret_indices.iter().enumerate() {
            // `R3V-S4-01`: validate constructor `ret_indices` against instantiated index types
            // for BOTH `Comp`/`Borrow`->`Prop` clashes AND promoted-universe clashes!
            if let Some((_, ity)) = indices.get(j) {
                let shifted_ity = ity.shift(c.fields.len() as isize, j);
                let exp_ity = try_subst_params(&shifted_ity, &c.ret_indices[..j], &mut idx_sb)?;
                if let Some(p_arity) = comp_borrow_codomain_arity(env, &exp_ity)
                    && exp.term_emitted_prop_arity(ridx, 0)? == Some(p_arity)
                {
                    exp.pop_locals(c.fields.len());
                    return Err(format!(
                        "erased Borrow/Prop constructor return index clashes with Type-sorted index of '{name}' in Lean 4"
                    ));
                }
                if let Err(e) = exp.check_no_promoted_universe_clash(&exp_ity, ridx, 0) {
                    exp.pop_locals(c.fields.len());
                    return Err(e);
                }
            }
            match exp.emit_term(ridx, 0) {
                Ok(s) => ret_parts.push(s),
                Err(e) => {
                    exp.pop_locals(c.fields.len());
                    return Err(e);
                }
            }
        }
        exp.pop_locals(c.fields.len());
        let ret_ty_s = ret_parts.join(" ");
        if field_binders.is_empty() {
            let _ = writeln!(out, "  | {cname}{binders_prefix} : {ret_ty_s}");
        } else {
            let _ = writeln!(
                out,
                "  | {cname}{binders_prefix} {} : {ret_ty_s}",
                field_binders.join(" ")
            );
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_struct_decl_lean(
    env: &Env,
    obj: &ResolvedObject,
    allowed: &BTreeSet<String>,
    structure_inds: &BTreeSet<String>,
    indexed_inds: &BTreeMap<String, usize>,
    slot_rewritten_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_lean_prop_arity: &BTreeMap<String, Option<usize>>,
    slot_effective_universe: &BTreeMap<(String, usize), u32>,
    promoted_levels: &BTreeMap<String, u32>,
    name: &str,
    fields: &[(String, Term)],
) -> Result<(String, u32), String> {
    let ind_name = slot_lean_name(name);
    let mut level = env.get_inductive(name).map_or(0, |d| d.level);

    let mut exp = TermExporter::new(
        env,
        Some(obj),
        Some(allowed),
        structure_inds,
        indexed_inds,
        slot_rewritten_prop_arity,
        slot_lean_prop_arity,
        slot_effective_universe,
        promoted_levels,
    );
    let mut ftys = Vec::with_capacity(fields.len());
    for (_, fty) in fields {
        if !promoted_levels.is_empty() && !exp.is_lean_prop_valued_type(fty)? {
            level = level.max(exp.effective_lean_universe_of_type(fty, 0)?);
        }
        ftys.push(exp.emit_term(fty, 0)?);
    }

    let target_ty = if level == 0 {
        "Type".to_string()
    } else {
        format!("Type {level}")
    };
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
    Ok((out, level))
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

    #[test]
    fn audit_r15_s4_lean_export_universes_prop_stack_bytes_borrow_sanitization_api() {
        // R15-S4-01a: Mutual `:data` SCCs with differing params (`Even`/`Odd`) and differing
        // kernel levels (`MutA`/`MutB`) must unify `scc_level` across all members.
        let src_01a = r#"(:tx
          (:data Even ((~A : (:Type 0)))
            (ENil)
            (ECons ($ ~A) ($ (:Data ^Odd))))
          (:data Odd ()
            (OCons ($ (:Data ^Even :U64))))
          (:introduce mk_even : (:Data Even :U64) =
            (:ctor Even.ECons (:type-args :U64) 42
              (:ctor Odd.OCons (:ctor Even.ENil (:type-args :U64)))))
          (:introduce is_even_nil : (:pi ((~A : (:Type 0)) ($e : (:Data Even ~A))) :Bool) =
            (:lam ((~A : (:Type 0)) ($e : (:Data Even ~A)))
              (:match $e Even :Bool
                (:arm ENil () :true)
                (:arm ECons ($a $o) :false))))
          (:data MutA ()
            (MkA ($ (:Type 0)) ($ (:Data ^MutB))))
          (:data MutB ()
            (MkB (~ (:IsFlat (:Data ^MutA)))))
        )"#;
        let doc_01a = parse_tx_sexpr(src_01a).expect("parse 01a");
        let mut store = SpecStore::new();
        let root_01a = store.insert(SpecNode {
            parents: doc_01a.delta.add_parents,
            clauses: doc_01a.delta.clauses,
        });
        let rep_01a = check_object(
            &mut store,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_01a,
        )
        .expect("check 01a");
        let exp_01a = export_resolved_object_to_lean(&rep_01a.resolved, "audit/r15_s4_01a");
        maybe_dump_lean("audit_r15_s4_01a.lean", &exp_01a.lean_source);
        assert!(
            exp_01a.skipped_slots.is_empty(),
            "R15-S4-01a mutual SCCs must export cleanly, skipped: {:?}",
            exp_01a.skipped_slots
        );
        assert!(
            exp_01a
                .lean_source
                .contains("inductive slot_Even : (v0 : Type) → Type 1 where"),
            "Even must be Type 1:\n{}",
            exp_01a.lean_source
        );
        assert!(
            exp_01a
                .lean_source
                .contains("inductive slot_Odd : Type 1 where"),
            "Odd must be unified to Type 1:\n{}",
            exp_01a.lean_source
        );
        assert!(
            exp_01a
                .lean_source
                .contains("inductive slot_MutA : Type 1 where")
                && exp_01a
                    .lean_source
                    .contains("inductive slot_MutB : Type 1 where"),
            "MutA and MutB must be unified to Type 1:\n{}",
            exp_01a.lean_source
        );

        // R15-S4-01b: Promoted non-uniform `Nested` propagates Type 1 into downstream `:struct`
        // (`BoxedNested`) while honestly skipping fixed `Type 0` incompatible slots.
        let src_01b = r#"(:tx
          (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0)))
            (MkPair2 ($ ~A) ($ ~B)))
          (:data Nested ((~A : (:Type 0)))
            (Leaf ($ ~A))
            (Nest ($ (:Data ^Nested (:Data ^Pair2 ~A ~A)))))
          (:struct BoxedNested (inner : (:Data ^Nested :U64)))
          (:introduce get_bn : (:pi (($b : BoxedNested)) (:Data Nested :U64)) =
            (:lam (($b : BoxedNested)) (:proj $b inner)))
          (:introduce nested_u64 : (:Type 0) = (:Data Nested :U64))
          (:introduce rec_nested : (:Type 0) = (:Record (n (:Data Nested :U64))))
          (:data Box0 ((~A : (:Type 0))) (MkBox0 ($ ~A)))
          (:struct BadBox (b : (:Data ^Box0 (:Data ^Nested :U64))))
        )"#;
        let doc_01b = parse_tx_sexpr(src_01b).expect("parse 01b");
        let root_01b = store.insert(SpecNode {
            parents: doc_01b.delta.add_parents,
            clauses: doc_01b.delta.clauses,
        });
        let rep_01b = check_object(
            &mut store,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_01b,
        )
        .expect("check 01b");
        let exp_01b = export_resolved_object_to_lean(&rep_01b.resolved, "audit/r15_s4_01b");
        maybe_dump_lean("audit_r15_s4_01b.lean", &exp_01b.lean_source);
        assert!(
            exp_01b
                .lean_source
                .contains("structure slot_BoxedNested : Type 1 where"),
            "BoxedNested must be promoted to Type 1:\n{}",
            exp_01b.lean_source
        );
        assert!(
            exp_01b.exported_terms.iter().any(|s| s == "get_bn"),
            "get_bn must export cleanly"
        );
        let skipped_01b: BTreeSet<&str> = exp_01b
            .skipped_slots
            .iter()
            .map(|(s, _)| s.as_str())
            .collect();
        for must_skip in ["nested_u64", "rec_nested", "BadBox"] {
            assert!(
                skipped_01b.contains(must_skip),
                "R15-S4-01b: incompatible fixed-Type0 slot '{must_skip}' must be cleanly skipped; exported: {:?}, skipped: {:?}",
                exp_01b.exported_terms,
                exp_01b.skipped_slots
            );
        }

        // R15-S4-02: General `Comp(u)`/`Borrow(u)` -> `Prop` erasure across `Pi`/`Lam`, `u >= 1`,
        // `Borrow(0)` of `Prop`, WHNF `Term::Let`, plus clean skipping of `Prop`-to-`Comp`/`If` clashes.
        let src_02 = r#"(:tx
          (:introduce borrow_prop_pred : (:pi (($x : :U64)) (:Comp 0)) =
            (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x))))
          (:introduce use_pred : (borrow_prop_pred 7) =
            (:lam (($b : (:& :U64))) (:refl :U64 7)))
          (:introduce borrow_type_prop : (:Comp 1) =
            (:pi (($b : (:& (:Type 0)))) (:Eq :U64 0 0)))
          (:introduce bp : (:Borrow 0) = (:& (:Eq :U64 0 0)))
          (:introduce x4_prop_alias : (:Comp 0) =
            (:pi (($b : (:& :U64))) (:Eq :U64 0 0)))
          (:introduce id_comp : (:pi (($T : (:Comp 0))) (:Comp 0)) =
            (:lam (($T : (:Comp 0))) $T))
          (:introduce use_alias : (:Comp 0) = (id_comp x4_prop_alias))
          (:introduce if_mixed : (:pi (($c : :Bool)) (:Comp 0)) =
            (:lam (($c : :Bool)) (:if $c x4_prop_alias :U64)))
          (:introduce let_bp : :U64 =
            (:let (~p : (:Borrow 0)) (:& (:Eq :U64 0 0)) 1))
        )"#;
        let doc_02 = parse_tx_sexpr(src_02).expect("parse 02");
        let root_02 = store.insert(SpecNode {
            parents: doc_02.delta.add_parents,
            clauses: doc_02.delta.clauses,
        });
        let rep_02 = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root_02)
            .expect("check 02");
        let exp_02 = export_resolved_object_to_lean(&rep_02.resolved, "audit/r15_s4_02");
        maybe_dump_lean("audit_r15_s4_02.lean", &exp_02.lean_source);
        assert!(
            exp_02
                .lean_source
                .contains("def slot_borrow_5f_prop_5f_pred : ((v0 : (BitVec 64)) → Prop)"),
            "borrow_prop_pred must rewrite codomain to Prop:\n{}",
            exp_02.lean_source
        );
        assert!(
            exp_02
                .lean_source
                .contains("theorem slot_use_5f_pred : (slot_borrow_5f_prop_5f_pred (7#64))"),
            "use_pred must emit as theorem:\n{}",
            exp_02.lean_source
        );
        assert!(
            exp_02
                .lean_source
                .contains("def slot_borrow_5f_type_5f_prop : Prop"),
            "Comp(1) Borrow->Prop must rewrite to Prop:\n{}",
            exp_02.lean_source
        );
        assert!(
            exp_02.lean_source.contains("def slot_bp : Prop"),
            "Borrow(0) of Prop must rewrite to Prop:\n{}",
            exp_02.lean_source
        );
        assert!(
            exp_02.lean_source.contains("(let v0 : Prop :="),
            "Term::Let Borrow(0) of Prop must rewrite to Prop:\n{}",
            exp_02.lean_source
        );
        let skipped_02: BTreeSet<&str> = exp_02
            .skipped_slots
            .iter()
            .map(|(s, _)| s.as_str())
            .collect();
        assert!(
            skipped_02.contains("use_alias"),
            "R15-S4-02: Prop applied to Comp(0) param must be skipped"
        );
        assert!(
            skipped_02.contains("if_mixed"),
            "R15-S4-02: If mixing Prop and Type must be skipped"
        );

        // R15-S4-04 & R15-S4-05: Structural `Glam.bytesPushLe` (`@Eq.refl` parity) and
        // borrowed `Match` not wrapping `Usage::Zero` non-copyable fields in `BorrowTy`.
        let src_04_05 = r##"(:tx
          (:introduce push_le_rfl :
            (:Eq :Bytes (:bytes.push-le.u64 #x"" 65) #x"4100000000000000") =
            (:refl :Bytes #x"4100000000000000"))
          (:data :linear Inner () (MkInner ($ :U64)))
          (:data :linear GhostWrap () (MkWrap (~ (:Data ^Inner)) ($ :U64)))
          (:abstract use_prop : (:pi ((~P : :Prop)) :U64))
          (:abstract consume_wrap : (:pi ((!w : (:Data GhostWrap))) :U64))
          (:introduce ghost_in_borrow : (:pi ((!w : (:Data GhostWrap))) :U64) =
            (:lam ((!w : (:Data GhostWrap)))
              (:borrow !w as &bw ($x : :U64)
                (:match &bw GhostWrap :U64
                  (:arm MkWrap (~g $v)
                    (use_prop (:sigma (~a : (:Eq (:Data Inner) ~g ~g)) (:Eq :U64 0 0)))))
                (:u64.add.wrap $x (consume_wrap !w)))))
        )"##;
        let doc_04_05 = parse_tx_sexpr(src_04_05).expect("parse 04_05");
        let root_04_05 = store.insert(SpecNode {
            parents: doc_04_05.delta.add_parents,
            clauses: doc_04_05.delta.clauses,
        });
        let rep_04_05 = check_object(
            &mut store,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_04_05,
        )
        .expect("check 04_05");
        let exp_04_05 = export_resolved_object_to_lean(&rep_04_05.resolved, "audit/r15_s4_04_05");
        maybe_dump_lean("audit_r15_s4_04_05.lean", &exp_04_05.lean_source);
        assert!(
            exp_04_05.skipped_slots.is_empty(),
            "R15-S4-04/05 must export cleanly, skipped: {:?}",
            exp_04_05.skipped_slots
        );
        assert!(
            !exp_04_05.lean_source.contains("termination_by"),
            "R15-S4-04: Glam.bytesPushLe must use structural recursion, not termination_by"
        );
        assert!(
            exp_04_05.lean_source.contains("(Exists fun"),
            "R15-S4-05: erased non-copyable field in borrowed Match must produce Exists (Prop), not PSigma:\n{}",
            exp_04_05.lean_source
        );

        // R15-S4-06: Public `vc_to_lean_theorem` must sanitize hostile/keyword `theorem_name`.
        let trivial_vc = VerificationCondition::new("ok", vec![], Pred::True);
        let (injected, _) = vc_to_lean_theorem(
            &trivial_vc,
            "x : True := trivial\naxiom backdoor : False\ntheorem y",
        );
        assert!(
            !injected.contains("axiom backdoor"),
            "R15-S4-06: vc_to_lean_theorem must neutralize code injection:\n{injected}"
        );
        let thm_lines: Vec<&str> = injected
            .lines()
            .filter(|l| l.starts_with("theorem "))
            .collect();
        assert_eq!(thm_lines.len(), 1, "must emit exactly one theorem header");
        let (kw_src, _) = vc_to_lean_theorem(&trivial_vc, "theorem");
        assert!(
            kw_src.contains("theorem vc_"),
            "R15-S4-06: Lean keyword theorem_name must be escaped:\n{kw_src}"
        );
        let (clean_src, _) = vc_to_lean_theorem(&trivial_vc, "vc_000_clean");
        assert!(clean_src.contains("theorem vc_000_clean"));

        // R15-S4-07: Public `export_erased_term_to_lean(_, Some(obj))` must match `ObjectTerms.lean`
        // structure projections (`.f0`) and indexed inductive wildcards (`_`).
        let src_07 = r#"(:tx
          (:struct Point (x : :U64) (y : :U64))
          (:introduce proj_x : (:pi (($p : Point)) :U64) =
            (:lam (($p : Point)) (:proj $p x)))
          (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0)))
            (MkPair2 ($ ~A) ($ ~B)))
          (:data Nested ((~A : (:Type 0)))
            (Leaf ($ ~A))
            (Nest ($ (:Data ^Nested (:Data ^Pair2 ~A ~A)))))
          (:introduce is_leaf : (:pi ((~A : (:Type 0)) ($n : (:Data Nested ~A))) :Bool) =
            (:lam ((~A : (:Type 0)) ($n : (:Data Nested ~A)))
              (:match $n Nested :Bool
                (:arm Leaf ($a) :true)
                (:arm Nest ($m) :false))))
        )"#;
        let doc_07 = parse_tx_sexpr(src_07).expect("parse 07");
        let root_07 = store.insert(SpecNode {
            parents: doc_07.delta.add_parents,
            clauses: doc_07.delta.clauses,
        });
        let rep_07 = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root_07)
            .expect("check 07");
        let proj_sp = SlotPath::single("proj_x");
        let proj_elab = rep_07.resolved.slots[&proj_sp]
            .elaborate_term(&proj_sp)
            .unwrap();
        let proj_lean =
            export_erased_term_to_lean(&proj_elab, Some(&rep_07.resolved)).expect("export proj_x");
        assert!(
            proj_lean.contains(").f0"),
            "R15-S4-07: Point projection must emit `.f0`, got: {proj_lean}"
        );
        let leaf_sp = SlotPath::single("is_leaf");
        let leaf_elab = rep_07.resolved.slots[&leaf_sp]
            .elaborate_term(&leaf_sp)
            .unwrap();
        let leaf_lean =
            export_erased_term_to_lean(&leaf_elab, Some(&rep_07.resolved)).expect("export is_leaf");
        assert!(
            leaf_lean.contains("slot_Nested.c_Leaf _ "),
            "R15-S4-07: Nested match arm must include `_` index wildcard, got: {leaf_lean}"
        );

        // R15-S4-03: Bounded iterative `is_lean_prop_valued_type` and iterative `tarjan_sccs`
        // must not stack-overflow or go O(N^2).
        let mut deep_lazy = Term::eq(
            Term::IntTy(IntKind::U64),
            Term::IntVal(IntKind::U64, 0),
            Term::IntVal(IntKind::U64, 0),
        );
        for _ in 0..20_000 {
            deep_lazy = Term::lazy_ty(deep_lazy);
        }
        let deep_let_comp = Term::let_in(
            Usage::Zero,
            Term::Sort(Sort::Comp(0, glam_kernel::ResourceMode::UNRESTRICTED)),
            deep_lazy,
            Term::UnitVal,
        );
        assert!(
            export_erased_term_to_lean(&deep_let_comp, None).is_err(),
            "R15-S4-03: 20,000-deep LazyTy in Comp(0) Let must return depth error without stack overflow"
        );

        let chain_n = 4_000usize;
        let nodes: Vec<String> = (0..chain_n).map(|i| format!("n{i}")).collect();
        let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for i in 1..chain_n {
            let mut s = BTreeSet::new();
            s.insert(format!("n{}", i - 1));
            deps.insert(format!("n{i}"), s);
        }
        let sccs = tarjan_sccs(&nodes, &deps);
        assert_eq!(sccs.len(), chain_n);
        assert_eq!(sccs[0], vec!["n0".to_string()]);
        assert_eq!(sccs[chain_n - 1], vec![format!("n{}", chain_n - 1)]);

        // 60-slot checked Comp(0) Borrow->Prop chain + 2,000-slot ResolvedObject chain must
        // export in O(N) without stack overflow or O(N^2) blowup.
        let mut chain_src = String::from(
            "(:tx\n  (:introduce t0 : (:Comp 0) = (:pi (($b : (:& :U64))) (:Eq :U64 0 0)))\n",
        );
        for i in 1..60 {
            let _ = writeln!(
                chain_src,
                "  (:introduce t{i} : (:Comp 0) = (:pi (($b : (:& :U64))) t{}))",
                i - 1
            );
        }
        chain_src.push(')');
        let doc_chain = parse_tx_sexpr(&chain_src).expect("parse 60-slot chain");
        let root_chain = store.insert(SpecNode {
            parents: doc_chain.delta.add_parents,
            clauses: doc_chain.delta.clauses,
        });
        let rep_chain = check_object(
            &mut store,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_chain,
        )
        .expect("check 60-slot chain");
        let exp_chain = export_resolved_object_to_lean(&rep_chain.resolved, "audit/r15_s4_03");
        assert_eq!(exp_chain.exported_terms.len(), 60);
        assert!(exp_chain.skipped_slots.is_empty());
        assert!(exp_chain.lean_source.contains("def slot_t59 : Prop"));
        maybe_dump_lean("audit_r15_s4_03.lean", &exp_chain.lean_source);

        // 2,000-slot ResolvedObject chain exercises iterative tarjan_sccs + O(1) slot_prop_arity memo.
        let mut big_obj = rep_chain.resolved.clone();
        let template_slot = big_obj.slots[&SlotPath::single("t0")].clone();
        big_obj.slots.clear();
        let borrow_u64 = Term::borrow_ty(Term::IntTy(IntKind::U64));
        for i in 0..2_000usize {
            let mut slot_i = template_slot.clone();
            if i > 0
                && let ResolvedSlot::Term { ref mut layers, .. } = slot_i
            {
                layers[0].term = Term::pi(
                    Usage::Many,
                    borrow_u64.clone(),
                    Term::Global(GlobalKey::Slot(format!("c{}", i - 1))),
                );
            }
            big_obj
                .slots
                .insert(SlotPath::single(format!("c{i}")), slot_i);
        }
        let exp_big = export_resolved_object_to_lean(&big_obj, "audit/r15_s4_03_2000");
        assert_eq!(exp_big.exported_terms.len(), 2_000);
        assert!(exp_big.skipped_slots.is_empty());
        assert!(exp_big.lean_source.contains("def slot_c1999 : Prop"));
    }

    #[test]
    fn audit_r16_c_lean_export_unified_borrow_ctor_eq_match_dos() {
        let mut store = SpecStore::new();
        let check_and_export =
            |store: &mut SpecStore, src: &str, label: &str| -> LeanObjectExport {
                let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse {label}: {e:?}"));
                let root = store.insert(SpecNode {
                    parents: doc.delta.add_parents,
                    clauses: doc.delta.clauses,
                });
                let rep = check_object(store, &mut CheckCache::new(), &std_eval_env(), root)
                    .unwrap_or_else(|e| panic!("check {label}: {e:?}"));
                export_resolved_object_to_lean(&rep.resolved, label)
            };

        // 1. R16-HA-06 & R16-HB-09 & R16-HB-06 & R16-HB-07:
        //    Borrow of Comp/Prop, Match returning Comp/Prop (arity 0 & arity 1), Let returning
        //    arity-1 Comp/Prop, and higher-arity (k=1) Eq/Refl over Comp(0) -> Prop!
        let src_prop_erasure = r#"(:tx
          (:data Flag () (A) (B))
          (:introduce borrow_comp_prop : (:Eq :U64 42 42) =
            (:let ($t : (:Comp 0)) (:pi (($b : (:& :U64))) (:Eq :U64 0 0))
              (:borrow $t as &br ($u : :Unit)
                ()
                (:refl :U64 42))))
          (:introduce borrow_lin_comp : (:Comp 0 :linear) =
            (:let (!t : (:Comp 0 :linear)) (:pi :linear (($x : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 0 0)))
              (:borrow !t as &b ($r : :U64)
                0
                !t)))
          (:introduce match_arity0 : (:pi (($x : Flag)) (:Comp 0 :linear)) =
            (:lam (($x : Flag))
              (:match $x Flag (:Comp 0 :linear)
                (:arm A () (:pi :linear (($y : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 0 0))))
                (:arm B () (:pi :linear (($y : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 1 1)))))))
          (:introduce match_arity1 : (:pi (($t : Flag)) (:pi (($x : :U64)) (:Comp 0))) =
            (:lam (($t : Flag))
              (:match $t Flag (:pi (($x : :U64)) (:Comp 0))
                (:arm A () (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x))))
                (:arm B () (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x)))))))
          (:introduce let_arity1 : (:pi (($x : :U64)) (:Comp 0)) =
            (:let ($k : :U64) 0
              (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x)))))
          (:abstract my_prop_abs : :Prop)
          (:introduce use_my_prop_abs : (:pi ((~p : my_prop_abs)) my_prop_abs) =
            (:lam ((~p : my_prop_abs)) ~p))
          (:introduce eq_fn_borrow_prop :
            (:Eq (:pi (($x : :U64)) (:Comp 0))
                 (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x)))
                 (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x)))) =
            (:refl (:pi (($x : :U64)) (:Comp 0))
                   (:lam (($x : :U64)) (:pi (($b : (:& :U64))) (:Eq :U64 $x $x)))))
        )"#;
        let exp_prop = check_and_export(&mut store, src_prop_erasure, "audit/r16_c_prop");
        maybe_dump_lean("audit_r16_c_prop.lean", &exp_prop.lean_source);
        assert!(
            exp_prop.skipped_slots.is_empty(),
            "R16-HA-06/HB-06/HB-07/HB-09 slots must export cleanly, skipped: {:?}",
            exp_prop.skipped_slots
        );
        assert!(
            exp_prop
                .lean_source
                .contains("def slot_match_5f_arity0 : ((v0 : slot_Flag) → Prop)"),
            "R16-HA-06: match_arity0 must rewrite codomain to Prop:\n{}",
            exp_prop.lean_source
        );
        assert!(
            exp_prop.lean_source.contains(
                "def slot_match_5f_arity1 : ((v0 : slot_Flag) → ((v1 : (BitVec 64)) → Prop))"
            ),
            "R16-HB-07: match_arity1 must rewrite codomain to Prop:\n{}",
            exp_prop.lean_source
        );
        assert!(
            exp_prop
                .lean_source
                .contains("def slot_let_5f_arity1 : ((v0 : (BitVec 64)) → Prop)"),
            "R16-HB-07: let_arity1 must rewrite codomain to Prop:\n{}",
            exp_prop.lean_source
        );
        assert!(
            exp_prop
                .lean_source
                .contains("(@Eq ((v0 : (BitVec 64)) → Prop)"),
            "R16-HB-06: Eq/Refl over k=1 Comp(0)->Prop must rewrite to Prop:\n{}",
            exp_prop.lean_source
        );
        assert!(
            exp_prop
                .lean_source
                .contains("def slot_borrow_5f_lin_5f_comp : Prop"),
            "R16-HA-06/HB-09: borrow_lin_comp must rewrite to Prop:\n{}",
            exp_prop.lean_source
        );
        assert!(
            exp_prop
                .lean_source
                .contains("theorem slot_use_5f_my_5f_prop_5f_abs : ((v0 : slot_my_5f_prop_5f_abs) → slot_my_5f_prop_5f_abs)"),
            "native Prop abstract slot must preserve theorem emission:\n{}",
            exp_prop.lean_source
        );

        // 2. R16-HB-05 & R16-HB-08: Ctor field index bug (`&fields[..fi]`), Match/If promoted
        //    universe clashes must ALL be cleanly skipped (never emitting ill-typed Lean 4!).
        let src_clashes = r#"(:tx
          (:data Tag () (A) (B))
          (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0)))
            (MkPair2 ($ ~A) ($ ~B)))
          (:data NonUnif ((~T : (:Type 0)))
            (leaf ($ ~T))
            (nest ($ (:Data ^NonUnif (:Data ^Pair2 ~T ~T)))))
          (:data Holder ((~S : (:Type 1)))
            (mk ($ :U64) (~ ~S)))
          (:data HolderComp ((~S : (:Comp 1)))
            (mk ($ :U64) (~ ~S)))
          (:introduce bad_ctor_univ : (:Data Holder (:Type 0)) =
            (:ctor Holder.mk (:type-args (:Type 0)) 0 (:Data NonUnif :U64)))
          (:introduce bad_ctor_prop : (:Data HolderComp (:Comp 0)) =
            (:ctor HolderComp.mk (:type-args (:Comp 0)) 0 (:pi (($b : (:& :U64))) (:Eq :U64 0 0))))
          (:introduce bad_match_ty : (:pi (($t : Tag)) (:Type 0)) =
            (:lam (($t : Tag))
              (:match $t Tag (:Type 0)
                (:arm A () :U64)
                (:arm B () (:Data NonUnif :U64)))))
          (:introduce mk_nonunif : (:pi (($b : :Bool)) (:pi ((~T : (:Type 0))) (:Type 0))) =
            (:lam (($b : :Bool))
              (:if $b
                (:lam ((~T : (:Type 0))) (:Data NonUnif ~T))
                (:lam ((~T : (:Type 0))) (:Data NonUnif ~T)))))
        )"#;
        let exp_clashes = check_and_export(&mut store, src_clashes, "audit/r16_c_clashes");
        maybe_dump_lean("audit_r16_c_clashes.lean", &exp_clashes.lean_source);
        let skipped_clashes: BTreeSet<&str> = exp_clashes
            .skipped_slots
            .iter()
            .map(|(s, _)| s.as_str())
            .collect();
        for must_skip in [
            "bad_ctor_univ",
            "bad_ctor_prop",
            "bad_match_ty",
            "mk_nonunif",
        ] {
            assert!(
                skipped_clashes.contains(must_skip),
                "R16-HB-05/08: '{must_skip}' must be cleanly skipped; exported={:?}, skipped={:?}",
                exp_clashes.exported_terms,
                exp_clashes.skipped_slots
            );
        }

        // 3. R16-HC-03: Exponential `O(2^N)` slot-DAG CPU DoS in `effective_lean_universe_of_type`
        //    (`Z00..Z30`) AND `is_lean_prop_valued_type_inner` (`G00..G30`) must finish in O(N) (< 1s)!
        let mut src_dag_a = String::from(
            "(:tx\n  (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0))) (MkPair2 ($ ~A) ($ ~B)))\n\
             (:data Nested ((~A : (:Type 0))) (Leaf ($ ~A)) (Nest ($ (:Data ^Nested (:Data ^Pair2 ~A ~A)))))\n\
             (:introduce Z00 : (:Type 0) = :U64)\n",
        );
        for i in 1..=30 {
            let _ = writeln!(
                src_dag_a,
                "  (:introduce Z{i:02} : (:Type 0) = (:sigma ($x : Z{:02}) Z{:02}))",
                i - 1,
                i - 1
            );
        }
        src_dag_a.push(')');
        let t0 = std::time::Instant::now();
        let exp_dag_a = check_and_export(&mut store, &src_dag_a, "audit/r16_c_dag_a");
        assert!(
            t0.elapsed().as_secs_f64() < 1.5,
            "R16-HC-03a: Z00..Z30 DAG took {:.2}s (expected O(N) << 1.5s)",
            t0.elapsed().as_secs_f64()
        );
        assert_eq!(exp_dag_a.exported_terms.len(), 31);
        maybe_dump_lean("audit_r16_c_dag_a.lean", &exp_dag_a.lean_source);

        let mut src_dag_b = String::from(
            "(:tx\n  (:introduce id_comp : (:pi (($T : (:Comp 0))) (:Comp 0)) = (:lam (($T : (:Comp 0))) $T))\n\
             (:introduce G00 : (:pi (($b : :Bool)) (:Comp 0)) = (:lam (($b : :Bool)) (:pi (($x : (:& :U64))) (:Eq :U64 0 0))))\n",
        );
        for i in 1..=30 {
            let _ = writeln!(
                src_dag_b,
                "  (:introduce G{i:02} : (:pi (($b : :Bool)) (:Comp 0)) = (:lam (($b : :Bool)) (:if $b (id_comp (G{:02} $b)) (id_comp (G{:02} $b)))))",
                i - 1,
                i - 1
            );
        }
        src_dag_b.push(')');
        let t1 = std::time::Instant::now();
        let exp_dag_b = check_and_export(&mut store, &src_dag_b, "audit/r16_c_dag_b");
        assert!(
            t1.elapsed().as_secs_f64() < 1.5,
            "R16-HC-03b: G00..G30 DAG took {:.2}s (expected bounded << 1.5s)",
            t1.elapsed().as_secs_f64()
        );
        assert!(
            exp_dag_b.skipped_slots.iter().any(|(s, _)| s == "G01"),
            "R16-HC-03b: G01 passing Prop to id_comp must be skipped"
        );
        maybe_dump_lean("audit_r16_c_dag_b.lean", &exp_dag_b.lean_source);
    }

    #[test]
    fn audit_r17_s4_blocked_app_prop_promoted_if_pi() {
        let mut store = SpecStore::new();
        let check_and_export =
            |store: &mut SpecStore, src: &str, label: &str| -> LeanObjectExport {
                let doc = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse {label}: {e:?}"));
                let root = store.insert(SpecNode {
                    parents: doc.delta.add_parents,
                    clauses: doc.delta.clauses,
                });
                let rep = check_object(store, &mut CheckCache::new(), &std_eval_env(), root)
                    .unwrap_or_else(|e| panic!("check {label}: {e:?}"));
                export_resolved_object_to_lean(&rep.resolved, label)
            };
        let src = r#"(:tx
          (:data Pair2 ((~A : (:Type 0)) (~B : (:Type 0)))
            (MkPair2 ($ ~A) ($ ~B)))
          (:data NonUnif ((~T : (:Type 0)))
            (leaf ($ ~T))
            (nest ($ (:Data ^NonUnif (:Data ^Pair2 ~T ~T)))))
          (:introduce id_comp : (:pi (($T : (:Comp 0))) (:Comp 0)) =
            (:lam (($T : (:Comp 0))) $T))
          (:introduce f1 : (:pi (($n : :U64)) (:Comp 0)) =
            (:lam (($n : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 $n $n))))
          (:introduce f2 : (:pi (($n : :U64)) (:Comp 0)) =
            (:lam (($n : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 0 0))))
          (:introduce use_blocked_app : (:pi (($b : :Bool) ($x : :U64)) (:Comp 0)) =
            (:lam (($b : :Bool) ($x : :U64)) ((:if $b f1 f2) $x)))
          (:introduce bad_app_to_comp : (:pi (($b : :Bool)) (:Comp 0)) =
            (:lam (($b : :Bool)) (id_comp ((:if $b f1 f2) 0))))
          (:introduce bad_blocked_app_univ : (:pi (($b : :Bool)) (:Type 0)) =
            (:lam (($b : :Bool))
              ((:if $b
                (:lam ((~T : (:Type 0))) (:Data NonUnif ~T))
                (:lam ((~T : (:Type 0))) :U64))
               :U64)))
          (:introduce bad_blocked_app_pi : (:pi (($b : :Bool)) (:pi ((~T : (:Type 0))) (:Type 0))) =
            (:lam (($b : :Bool))
              ((:if $b
                (:lam (($u : :Unit) (~T : (:Type 0))) (:Data NonUnif ~T))
                (:lam (($u : :Unit) (~T : (:Type 0))) :U64))
               ())))
          (:introduce bad_if_pi_univ : (:pi (($b : :Bool)) (:pi ((~T : (:Type 0))) (:Type 0))) =
            (:lam (($b : :Bool))
              (:if $b
                (:lam ((~T : (:Type 0))) (:Data NonUnif ~T))
                (:lam ((~T : (:Type 0))) :U64))))
          (:introduce bad_if_pi_inside : (:pi (($b : :Bool)) :U64) =
            (:lam (($b : :Bool))
              (:let ($g : (:pi ((~T : (:Type 0))) (:Type 0)))
                (:if $b
                  (:lam ((~T : (:Type 0))) (:Data NonUnif ~T))
                  (:lam ((~T : (:Type 0))) :U64))
                0)))
        )"#;
        let exp = check_and_export(&mut store, src, "audit/r17_s4");
        maybe_dump_lean("audit_r17_s4.lean", &exp.lean_source);
        assert!(
            exp.lean_source.contains(
                "def slot_use_5f_blocked_5f_app : ((v0 : Bool) → ((v1 : (BitVec 64)) → Prop))"
            ),
            "R17-S4-01a: use_blocked_app must rewrite return sort to Prop:\n{}",
            exp.lean_source
        );
        let skipped: BTreeSet<&str> = exp.skipped_slots.iter().map(|(s, _)| s.as_str()).collect();
        for must_skip in [
            "bad_app_to_comp",
            "bad_blocked_app_univ",
            "bad_blocked_app_pi",
            "bad_if_pi_univ",
            "bad_if_pi_inside",
        ] {
            assert!(
                skipped.contains(must_skip),
                "R17-S4-01/02/03: '{must_skip}' must be cleanly skipped; exported={:?}, skipped={:?}",
                exp.exported_terms,
                exp.skipped_slots
            );
        }
    }

    #[test]
    fn audit_r18_d_after_apps_dag_memo() {
        let mut store = SpecStore::new();
        let mut src = String::from(
            "(:tx\n\
               (:data APair2 ((~A : (:Type 0)) (~B : (:Type 0))) (MkPair2 ($ ~A) ($ ~B)))\n\
               (:data ANonUnif ((~T : (:Type 0))) (leaf ($ ~T)) (nest ($ (:Data ^ANonUnif (:Data ^APair2 ~T ~T)))))\n\
               (:introduce G00 : (:pi (($x : :U64)) (:Type 0)) = (:lam (($x : :U64)) :U64))\n\
               (:introduce G01 : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b G00 G00)))\n",
        );
        for k in 2..=18 {
            let _ = writeln!(
                src,
                "  (:introduce G{k:02} : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b (G{:02} $b) (G{:02} $b))))",
                k - 1,
                k - 1
            );
        }
        for h in 0..20 {
            let _ = writeln!(
                src,
                "  (:introduce H{h:02} : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b (G18 $b) (G18 $b))))"
            );
        }
        src.push(')');
        let doc = parse_tx_sexpr(&src).expect("parse R18-HC-02 DAG");
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R18-HC-02 DAG");
        let t0 = std::time::Instant::now();
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit/r18_d");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R18-HC-02: G00..G18 + H00..H19 DAG export took {:.2}s (expected << 2.0s)",
            t0.elapsed().as_secs_f64()
        );
        assert!(
            exp.skipped_slots.is_empty(),
            "R18-HC-02: memoized effective_lean_universe_after_apps must not falsely skip G16..G18 / H00..H19; skipped={:?}",
            exp.skipped_slots
        );
        maybe_dump_lean("audit_r18_d.lean", &exp.lean_source);
    }

    #[test]
    fn audit_r19_s4_value_slot_poly_and_comp0_dag_memo() {
        let mut store = SpecStore::new();
        let mut src = String::from(
            "(:tx\n\
               (:data APair2 ((~A : (:Type 0)) (~B : (:Type 0))) (MkPair2 ($ ~A) ($ ~B)))\n\
               (:data ANonUnif ((~T : (:Type 0))) (leaf ($ ~T)) (nest ($ (:Data ^ANonUnif (:Data ^APair2 ~T ~T)))))\n\
               (:abstract B0 : :Bool)\n\
               (:introduce G00 : (:pi (($x : :U64)) (:Type 0)) = (:lam (($x : :U64)) :U64))\n\
               (:introduce G01 : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b G00 G00)))\n",
        );
        // R19-S4-01a: Value slot argument `B0 : Bool` across G02..G18 + H00..H19
        for k in 2..=18 {
            let _ = writeln!(
                src,
                "  (:introduce G{k:02} : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b (G{:02} B0) (G{:02} B0))))",
                k - 1,
                k - 1
            );
        }
        for h in 0..20 {
            let _ = writeln!(
                src,
                "  (:introduce H{h:02} : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b (G18 B0) (G18 B0))))"
            );
        }
        // R19-S4-01b: Polymorphic slot DAG P00..P18 + safe UseP18 + promoted clash BadUseP18
        src.push_str(
            "  (:introduce P00 : (:pi ((~A : (:Type 1)) ($x : ~A)) ~A) = (:lam ((~A : (:Type 1)) ($x : ~A)) $x))\n\
               (:introduce P01 : (:pi ((~A : (:Type 1)) ($b : :Bool) ($x : ~A)) ~A) = (:lam ((~A : (:Type 1)) ($b : :Bool) ($x : ~A)) (:if $b (P00 ~A $x) (P00 ~A $x))))\n",
        );
        for k in 2..=18 {
            let _ = writeln!(
                src,
                "  (:introduce P{k:02} : (:pi ((~A : (:Type 1)) ($b : :Bool) ($x : ~A)) ~A) = (:lam ((~A : (:Type 1)) ($b : :Bool) ($x : ~A)) (:if $b (P{:02} ~A $b $x) (P{:02} ~A $b $x))))",
                k - 1,
                k - 1
            );
        }
        src.push_str(
            "  (:introduce UseP18 : (:pi (($b : :Bool)) (:Type 0)) = (:lam (($b : :Bool)) (P18 (:Type 0) $b :U64)))\n\
               (:introduce BadUseP01 : (:pi (($b : :Bool)) (:Type 0)) = (:lam (($b : :Bool)) (P01 (:Type 0) $b (:Data ANonUnif :U64))))\n",
        );
        // R19-S4-02: Non-Prop Comp(0) DAG F00..F18 + FH00..FH19
        src.push_str(
            "  (:introduce F00 : (:pi (($b : :Bool)) (:Comp 0)) = (:lam (($b : :Bool)) (:pi (($y : :U64)) :U64)))\n",
        );
        for k in 1..=18 {
            let _ = writeln!(
                src,
                "  (:introduce F{k:02} : (:pi (($b : :Bool)) (:Comp 0)) = (:lam (($b : :Bool)) (:if $b (F{:02} $b) (F{:02} $b))))",
                k - 1,
                k - 1
            );
        }
        for h in 0..20 {
            let _ = writeln!(
                src,
                "  (:introduce FH{h:02} : (:pi (($b : :Bool)) (:Comp 0)) = (:lam (($b : :Bool)) (:if $b (F18 $b) (F18 $b))))"
            );
        }
        src.push(')');
        let doc = parse_tx_sexpr(&src).expect("parse R19-S4 DAG");
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R19-S4 DAG");
        let t0 = std::time::Instant::now();
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit/r19_s4");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R19-S4: DAG export took {:.2}s (expected << 2.0s)",
            t0.elapsed().as_secs_f64()
        );
        let skipped: BTreeSet<&str> = exp.skipped_slots.iter().map(|(s, _)| s.as_str()).collect();
        assert!(
            skipped.contains("BadUseP01"),
            "R19-S4-01b negative control: BadUseP01 passing promoted ANonUnif MUST be skipped; skipped={:?}",
            exp.skipped_slots
        );
        assert_eq!(
            skipped.len(),
            1,
            "R19-S4: ONLY BadUseP01 may be skipped (G00..G18, H00..H19, P00..P18, UseP18, F00..F18, FH00..FH19 must all export cleanly); skipped={:?}",
            exp.skipped_slots
        );
        maybe_dump_lean("audit_r19_s4.lean", &exp.lean_source);
    }

    #[test]
    fn audit_r20_d_eqsubst_poly_prop_box_and_same_if() {
        let mut store = SpecStore::new();
        let mut src = String::from(
            "(:tx\n\
               (:data APair2 ((~A : (:Type 0)) (~B : (:Type 0))) (MkPair2 ($ ~A) ($ ~B)))\n\
               (:data ANonUnif ((~T : (:Type 0))) (leaf ($ ~T)) (nest ($ (:Data ^ANonUnif (:Data ^APair2 ~T ~T)))))\n\
               (:data Box () (BMk ($ :U64)))\n\
               (:abstract B0 : Box)\n\
               (:abstract eq_u : (:Eq :U64 1 1))\n\
               (:introduce GoodEqSubst : (:Data ANonUnif :U64) =\n\
                 (:eq-subst :U64 (:lam ((~n : :U64)) (:Data ANonUnif :U64)) 1 1 eq_u (:ctor ANonUnif.leaf (:type-args :U64) 7)))\n\
               (:introduce G00 : (:pi (($x : :U64)) (:Type 0)) = (:lam (($x : :U64)) :U64))\n\
               (:introduce G01 : (:pi (($b : Box) ($x : :U64)) (:Type 0)) = (:lam (($b : Box)) G00))\n",
        );
        // R20-HC-03(2): Level-0 non-promoted `Box` value slot `B0 : Box` across G02..G18 + H00..H19
        for k in 2..=18 {
            let _ = writeln!(
                src,
                "  (:introduce G{k:02} : (:pi (($b : Box) ($x : :U64)) (:Type 0)) = (:lam (($b : Box)) (:match $b Box (:pi (($x : :U64)) (:Type 0)) (:arm BMk ($n) (:if (:u64.eq $n 0) (G{:02} B0) (G{:02} B0))))))",
                k - 1,
                k - 1
            );
        }
        for h in 0..20 {
            let _ = writeln!(
                src,
                "  (:introduce H{h:02} : (:pi (($b : :Bool) ($x : :U64)) (:Type 0)) = (:lam (($b : :Bool)) (:if $b (G18 B0) (G18 B0))))"
            );
        }
        // R20-HC-03(1): Polymorphic `Comp 0` Prop-valued DAG P00..P18 + UseP18
        src.push_str(
            "  (:introduce P00 : (:pi ((~A : (:Comp 1)) ($x : ~A)) ~A) = (:lam ((~A : (:Comp 1)) ($x : ~A)) $x))\n\
               (:introduce P01 : (:pi ((~A : (:Comp 1)) ($b : :Bool) ($x : ~A)) ~A) = (:lam ((~A : (:Comp 1)) ($b : :Bool) ($x : ~A)) (:if $b (P00 ~A $x) (P00 ~A $x))))\n",
        );
        for k in 2..=18 {
            let _ = writeln!(
                src,
                "  (:introduce P{k:02} : (:pi ((~A : (:Comp 1)) ($b : :Bool) ($x : ~A)) ~A) = (:lam ((~A : (:Comp 1)) ($b : :Bool) ($x : ~A)) (:if $b (P{:02} ~A $b $x) (P{:02} ~A $b $x))))",
                k - 1,
                k - 1
            );
        }
        src.push_str(
            "  (:introduce UseP18Good : (:pi (($b : :Bool)) (:Comp 0)) =\n\
                 (:lam (($b : :Bool)) (P18 (:Comp 0) $b (:pi (($u : :U64)) :U64))))\n\
               (:introduce UseP18Bad : (:pi (($b : :Bool)) (:Comp 0)) =\n\
                 (:lam (($b : :Bool)) (P18 (:Comp 0) $b (:pi (($u : (:& :U64))) (:Eq :U64 1 1)))))\n\
               (:introduce Poly2 : (:pi ((~A : (:Type 2)) ($x : ~A)) ~A) = (:lam ((~A : (:Type 2)) ($x : ~A)) $x))\n\
               (:introduce SameIf : (:pi (($b : :Bool)) (:Type 1)) =\n\
                 (:lam (($b : :Bool)) (:if $b (Poly2 (:Type 1) (:Type 0)) (Poly2 (:Type 1) (:Type 0)))))\n\
               )",
        );
        let doc = parse_tx_sexpr(&src).expect("parse R20-D test");
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R20-D test");
        let t0 = std::time::Instant::now();
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit/r20_d");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R20-D: export took {:.2}s (expected << 2.0s)",
            t0.elapsed().as_secs_f64()
        );
        assert_eq!(
            exp.skipped_slots.len(),
            1,
            "R20-D: ONLY UseP18Bad may be skipped (GoodEqSubst, G00..G18, H00..H19, P00..P18, UseP18Good, Poly2, SameIf must all export cleanly); skipped={:?}",
            exp.skipped_slots
        );
        assert_eq!(exp.skipped_slots[0].0, "UseP18Bad");
        assert!(
            exp.skipped_slots[0].1.contains("erased Borrow/Prop"),
            "R20-HC-03: UseP18Bad must skip for erased Borrow/Prop (NOT work budget); got {:?}",
            exp.skipped_slots[0]
        );
        maybe_dump_lean("audit_r20_d.lean", &exp.lean_source);

        // Direct unit verification for `R20-HA-06`: `is_universe_poly_builtin_arg` only exempts
        // arg 0 (`A`) & arg 1 (`P`) of `EqSubst` and arg 0 (`A`) of `EqSubstProp`, NEVER args 2..=5,
        // and stuck `EqSubst` propagates arg 5 (`v`)'s promoted Lean universe!
        let mut u1_env = std_eval_env();
        let u1 = Term::type_u(1);
        let p_ty_u1 = Term::pi(Usage::Zero, Term::Var(0), u1.clone());
        let eq_subst_u1_ty = Term::pi(
            Usage::Zero,
            u1,
            Term::pi(
                Usage::Zero,
                p_ty_u1,
                Term::pi(
                    Usage::Zero,
                    Term::Var(1),
                    Term::pi(
                        Usage::Zero,
                        Term::Var(2),
                        Term::pi(
                            Usage::Zero,
                            Term::eq(Term::Var(3), Term::Var(1), Term::Var(0)),
                            Term::pi(
                                Usage::One,
                                Term::app(Term::Var(3), Term::Var(2)),
                                Term::app(Term::Var(4), Term::Var(2)),
                            ),
                        ),
                    ),
                ),
            ),
        );
        u1_env.insert_opaque(BuiltinId::EqSubst, eq_subst_u1_ty);
        u1_env.insert_opaque(
            GlobalKey::slot("pf00"),
            Term::eq(Term::u64_ty(), Term::u64_val(0), Term::u64_val(0)),
        );
        let mut promoted = BTreeMap::new();
        promoted.insert("ANonUnif".to_string(), 1u32);
        let empty_set = BTreeSet::new();
        let empty_idx = BTreeMap::new();
        let empty_prop = BTreeMap::new();
        let empty_u = BTreeMap::new();
        let mut exporter = TermExporter::new(
            &u1_env,
            None,
            None,
            &empty_set,
            &empty_idx,
            &empty_prop,
            &empty_prop,
            &empty_u,
            &promoted,
        );
        let eq_subst_bad = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::app(
                            Term::app(Term::builtin(BuiltinId::EqSubst), Term::u64_ty()),
                            Term::lam(Usage::Zero, Term::u64_ty(), Term::type_u(0)),
                        ),
                        Term::u64_val(0),
                    ),
                    Term::u64_val(0),
                ),
                Term::Global(GlobalKey::slot("pf00")),
            ),
            Term::DataTy {
                name: "ANonUnif".into(),
                args: vec![Term::u64_ty()],
            },
        );
        assert_eq!(
            exporter
                .effective_lean_universe_of_type(&eq_subst_bad, 0)
                .expect("effective universe of stuck EqSubst"),
            1,
            "R20-HA-06: stuck EqSubst transporting promoted ANonUnif must report Lean universe 1"
        );
        assert!(
            exporter.emit_term(&eq_subst_bad, 0).is_err(),
            "R20-HA-06: EqSubst arg 5 transporting promoted ANonUnif into Type 0 MUST be rejected"
        );
        // Verify arg index discrimination for EqSubstProp too.
        let esp_a0 = Term::builtin(BuiltinId::EqSubstProp);
        let esp_a1 = Term::app(esp_a0.clone(), Term::u64_ty());
        assert!(is_universe_poly_builtin_arg(&esp_a0));
        assert!(!is_universe_poly_builtin_arg(&esp_a1));
    }

    #[test]
    fn phase_t1_indexed_gadts_prop_and_dependent_match_export_to_lean() {
        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:pi (($t : Ty)) (:Type 0)) =
            (:lam (($t : Ty))
              (:match $t Ty (:Type 0)
                (:arm TU64 () :U64)
                (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (LitBool ($b : :Bool) : ((:ctor ^Ty.TBool))))
          (:introduce eval_leaf :
            (:pi ((~t : Ty) ($e : (:Data Expr ~t))) (interp ~t)) =
            (:lam ((~t : Ty) ($e : (:Data Expr ~t)))
              (:match $e Expr (:motive (~ti ~s) (interp ~ti))
                (:arm LitU64 ($n) $n)
                (:arm LitBool ($b) $b))))
          (:introduce extract_u64 :
            (:pi (($e : (:Data Expr (:ctor Ty.TU64)))) :U64) =
            (:lam (($e : (:Data Expr (:ctor Ty.TU64))))
              (:match $e Expr :U64
                (:arm LitU64 ($n) $n))))
          (:data :prop Empty ())
          (:introduce absurd : (:pi ((~A : (:Type 0)) (~e : Empty)) ~A) =
            (:lam ((~A : (:Type 0)) (~e : Empty))
              (:match ~e Empty ~A)))
          (:data :prop EqF ((~A : (:Type 0)) (~x : ~A)) : ((~y : ~A))
            (ReflF : (~x)))
          (:introduce absurd_0_1 :
            (:pi ((~A : (:Type 0)) (~e : (:Data EqF :U64 0 1))) ~A) =
            (:lam ((~A : (:Type 0)) (~e : (:Data EqF :U64 0 1)))
              (:match ~e EqF ~A)))
          (:data :prop Acc ((~A : (:Type 0)) (~r : (:pi ((~x : ~A) (~y : ~A)) :Prop))) : ((~x : ~A))
            (AccIntro (~x : ~A) (~h : (:pi ((~y : ~A) (~p : (~r ~y ~x))) (. ~A ~r ~y))) : (~x)))
          (:introduce acc_inv :
            (:pi ((~A : (:Type 0))
                  (~r : (:pi ((~x : ~A) (~y : ~A)) :Prop))
                  (~x : ~A)
                  (~a : (:Data Acc ~A ~r ~x))
                  (~y : ~A)
                  (~p : (~r ~y ~x)))
              (:Data Acc ~A ~r ~y)) =
            (:lam ((~A : (:Type 0))
                   (~r : (:pi ((~x : ~A) (~y : ~A)) :Prop))
                   (~x : ~A)
                   (~a : (:Data Acc ~A ~r ~x))
                   (~y : ~A)
                   (~p : (~r ~y ~x)))
              ((:match ~a Acc
                (:motive (~xi ~s)
                  (:pi ((~yy : ~A) (~pp : (~r ~yy ~xi))) (:Data Acc ~A ~r ~yy)))
                (:arm AccIntro (~xx ~h) ~h))
                ~y ~p)))
          (:introduce sample_u64 : :U64 =
            (eval_leaf (:ctor Ty.TU64) (:ctor Expr.LitU64 42)))
          (:introduce thm_sample :
            (:Eq :U64
              (:match (:ctor Expr.LitU64 42) Expr (:motive (~ti ~s) (interp ~ti))
                (:arm LitU64 ($n) $n)
                (:arm LitBool ($b) $b))
              42) =
            (:refl :U64 42)))"#;
        let doc = parse_tx_sexpr(src).expect("parse T1 Lean export test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check T1 Lean export test");
        let exp = export_resolved_object_to_lean(&rep.resolved, "phase_t1/gadts_prop");
        assert!(
            exp.skipped_slots.is_empty(),
            "Phase T1 Lean export must export EVERY GADT / Prop / dependent-match slot with 0 skips; skipped={:?}",
            exp.skipped_slots
        );
        assert!(exp.lean_source.contains("inductive slot_Expr :"));
        assert!(
            exp.lean_source
                .contains("inductive slot_Empty : Prop where")
        );
        assert!(exp.lean_source.contains("inductive slot_EqF"));
        assert!(exp.lean_source.contains("inductive slot_Acc"));
        assert!(exp.lean_source.contains("match (motive := (v"));
        maybe_dump_lean("phase_t1_gadts_prop.lean", &exp.lean_source);

        // Also export `stdlib/wf.glam` (Phase T2: Empty, EqF, Acc, LeNat, absurd discharges,
        // eq_to_eqf, eqf_to_eq, eq_symm, eq_trans, acc_inv, le_s_inv, absurd_le_s_z)!
        let wf = load_and_check_stdlib("stdlib/wf.glam");
        let wf_exp = export_resolved_object_to_lean(&wf, "stdlib/wf");
        assert!(wf_exp.exported_data.contains(&"Empty".to_string()));
        assert!(wf_exp.exported_data.contains(&"EqF".to_string()));
        assert!(wf_exp.exported_data.contains(&"Acc".to_string()));
        assert!(wf_exp.exported_data.contains(&"LeNat".to_string()));
        for must_export in [
            "absurd",
            "absurd_prop",
            "eq_to_eqf",
            "eqf_to_eq",
            "eq_symm",
            "eq_trans",
            "absurd_bool_ft",
            "absurd_u64_0_1",
            "acc_inv",
            "le_s_inv",
            "absurd_le_s_z",
        ] {
            assert!(
                wf_exp.exported_terms.contains(&must_export.to_string()),
                "stdlib/wf.glam slot '{must_export}' must export to Lean; skipped={:?}",
                wf_exp.skipped_slots
            );
        }
        maybe_dump_lean("stdlib_wf.lean", &wf_exp.lean_source);
    }

    #[test]
    fn phase_t3_prop_quotients_and_funext_export_to_lean() {
        let src = r#"(:tx
          (:struct PairU64 (a : :U64) (b : :U64))
          (:introduce PairEqv : (:pi ((~x : PairU64) (~y : PairU64)) :Prop) =
            (:lam ((~x : PairU64) (~y : PairU64))
              (:Eq :U64
                (:u64.add.wrap (:proj ~x a) (:proj ~x b))
                (:u64.add.wrap (:proj ~y a) (:proj ~y b)))))
          (:introduce SumBag : (:Type 0) = (:Quot PairU64 PairEqv))
          (:introduce mk_bag : (:pi (($a : :U64) ($b : :U64)) SumBag) =
            (:lam (($a : :U64) ($b : :U64))
              (:quot.mk PairU64 PairEqv (:record (a $a) (b $b)))))
          (:introduce sum_of : (:pi (($q : SumBag)) :U64) =
            (:lam (($q : SumBag))
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                $q)))
          (:introduce thm_beta :
            (:Eq :U64
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                (:quot.mk PairU64 PairEqv (:record (a 19) (b 23))))
              42) =
            (:refl :U64 42))
          (:introduce thm_swap_eq :
            (:Eq SumBag
              (:quot.mk PairU64 PairEqv (:record (a 19) (b 23)))
              (:quot.mk PairU64 PairEqv (:record (a 23) (b 19)))) =
            (:quot.sound PairU64 PairEqv
              (:record (a 19) (b 23))
              (:record (a 23) (b 19))
              (:refl :U64 42)))
          (:introduce thm_ind_sum_self :
            (:pi ((~q : SumBag))
              (:Eq :U64 (sum_of ~q) (sum_of ~q))) =
            (:lam ((~q : SumBag))
              (:quot.ind PairU64 PairEqv
                (:lam ((~x : SumBag)) (:Eq :U64 (sum_of ~x) (sum_of ~x)))
                (:lam ((~p : PairU64)) (:refl :U64 (sum_of (:quot.mk PairU64 PairEqv ~p))))
                ~q)))
          (:introduce thm_funext_add0 :
            (:Eq (:pi (($x : :U64)) :U64)
              (:lam (($x : :U64)) (:u64.add.wrap 0 $x))
              (:lam (($x : :U64)) $x)) =
            (:funext :U64 (:lam ((~x : :U64)) :U64)
              (:lam (($x : :U64)) (:u64.add.wrap 0 $x))
              (:lam (($x : :U64)) $x)
              (:lam ((~x : :U64)) (:u64.add.zero ~x)))))"#;
        let doc = parse_tx_sexpr(src).expect("parse T3 Lean export test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check T3 Lean export test");
        let exp = export_resolved_object_to_lean(&rep.resolved, "phase_t3/quotients_funext");
        assert!(
            exp.skipped_slots.is_empty(),
            "Phase T3 Lean export must export EVERY Quotient + FunExt slot with 0 skips; skipped={:?}",
            exp.skipped_slots
        );
        assert!(exp.lean_source.contains("Glam.quot"));
        assert!(exp.lean_source.contains("Glam.quotMk"));
        assert!(exp.lean_source.contains("Glam.quotLift"));
        assert!(exp.lean_source.contains("Glam.quotInd"));
        assert!(exp.lean_source.contains("Glam.quotSound"));
        assert!(exp.lean_source.contains("Glam.funExt"));
        maybe_dump_lean("phase_t3_quotients_funext.lean", &exp.lean_source);
    }

    #[test]
    fn audit_r1v_5_lean_export_match_sorts_and_mixed_mutual_scc() {
        // 1. `R1V-S4-02`:
        //   - 0-arm `Fin Zero` match (non-empty inductive with omitted constructors via index!)
        //   - `motive_arity == 0` partial GADT match (`extract_u64` & `extract_nested`)
        //   - Nested `Ctor` index disjointness (`S (S Z)` vs `S (S (S n))`) AND nested `Str` (`BoxS "a"` vs `BoxS "b"`)
        //   - Dependent 2-index GADT (`Dep (t : Tag) (v : tagTy t)`) omitting `MkB` via non-dependent index `t`
        //   - `motive_arity > 0` `Comp`/`Borrow` -> `Prop` rewrite!
        let src_ok = r#"(:tx
          (:data MyNat () (Z) (S ($n : .)))
          (:data Fin () : ((~n : ^MyNat))
            (Fz (~k : ^MyNat) : ((:ctor ^MyNat.S ~k)))
            (Fs (~k : ^MyNat) ($f : (. ~k)) : ((:ctor ^MyNat.S ~k))))
          (:introduce fin_zero_absurd :
            (:pi ((~A : (:Type 0)) ($f : (:Data Fin (:ctor MyNat.Z)))) ~A) =
            (:lam ((~A : (:Type 0)) ($f : (:Data Fin (:ctor MyNat.Z))))
              (:match $f Fin ~A)))
          (:data BoxS () (MkS ($s : :Str)))
          (:data Tagged () : ((~b : ^BoxS) (~n : ^MyNat))
            (T1 ($x : :U64) : ((:ctor ^BoxS.MkS "a") (:ctor ^MyNat.S (:ctor ^MyNat.S (:ctor ^MyNat.Z)))))
            (T2 ($y : :U64) : ((:ctor ^BoxS.MkS "b") (:ctor ^MyNat.S (:ctor ^MyNat.S (:ctor ^MyNat.Z)))))
            (T3 ($k : ^MyNat) : ((:ctor ^BoxS.MkS "a") (:ctor ^MyNat.S (:ctor ^MyNat.S (:ctor ^MyNat.S $k))))))
          (:introduce only_t1 :
            (:pi (($t : (:Data Tagged (:ctor BoxS.MkS "a") (:ctor MyNat.S (:ctor MyNat.S (:ctor MyNat.Z)))))) :U64) =
            (:lam (($t : (:Data Tagged (:ctor BoxS.MkS "a") (:ctor MyNat.S (:ctor MyNat.S (:ctor MyNat.Z))))))
              (:match $t Tagged :U64
                (:arm T1 ($x) $x))))
          (:data Tag () (TA) (TB))
          (:introduce tag_ty : (:pi (($t : Tag)) (:Type 0)) =
            (:lam (($t : Tag))
              (:match $t Tag (:Type 0)
                (:arm TA () :U64)
                (:arm TB () :Bool))))
          (:data Dep () : ((~t : ^Tag) (~v : (^tag_ty ~t)))
            (MkA ($n : :U64) : ((:ctor ^Tag.TA) $n))
            (MkB ($b : :Bool) : ((:ctor ^Tag.TB) $b)))
          (:introduce dep_only_a :
            (:pi (($n : :U64) ($d : (:Data Dep (:ctor Tag.TA) $n))) :U64) =
            (:lam (($n : :U64) ($d : (:Data Dep (:ctor Tag.TA) $n)))
              (:match $d Dep (:motive (~ti ~vi ~s) :U64)
                (:arm MkA ($x) $x))))
          (:introduce dep_prop_borrow :
            (:pi (($t : Tag) ($v : (tag_ty $t)) ($d : (:Data Dep $t $v)))
              (:Comp 0)) =
            (:lam (($t : Tag) ($v : (tag_ty $t)) ($d : (:Data Dep $t $v)))
              (:match $d Dep (:motive (~ti ~vi ~s) (:Comp 0))
                (:arm MkA ($x) (:pi (($u : (:& :U64))) (:Eq :U64 $x $x)))
                (:arm MkB ($b) (:pi (($u : (:& :U64))) (:Eq :Bool $b $b))))))
        )"#;
        let doc = parse_tx_sexpr(src_ok).expect("parse R1V-5 Lean ok test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R1V-5 Lean ok test");
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit_r1v_5/match_ok");
        assert!(
            exp.skipped_slots.is_empty(),
            "R1V-S4-02 ok test must export every slot with 0 skips; skipped={:?}",
            exp.skipped_slots
        );
        assert!(
            exp.lean_source.contains(
                "have h_absurd := congrArg (fun x => x.f0) h_absurd; exact absurd h_absurd (by decide)"
            ),
            "expected nested String structure-field congrArg discharge for BoxS.MkS \"a\" vs \"b\":\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source.contains("(False.elim (by cases h_absurd))"),
            "expected nested Ctor cases discharge for S (S Z) vs S (S (S k)):\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source.contains("→ Prop)"),
            "expected motive_arity > 0 Comp/Borrow -> Prop rewrite on dep_prop_borrow:\n{}",
            exp.lean_source
        );
        maybe_dump_lean("audit_r1v_5_match_ok.lean", &exp.lean_source);

        // 2. `R1V-S4-02` negative: `motive_arity > 0` mixing erased `Prop` and `Type` MUST be rejected!
        let src_mixed_arms = r#"(:tx
          (:data Tag () (TA) (TB))
          (:data Box () : ((~t : ^Tag))
            (MkA : ((:ctor ^Tag.TA)))
            (MkB : ((:ctor ^Tag.TB))))
          (:introduce bad_dep_mix :
            (:pi (($t : Tag) ($b : (:Data Box $t))) (:Comp 0)) =
            (:lam (($t : Tag) ($b : (:Data Box $t)))
              (:match $b Box (:motive (~ti ~s) (:Comp 0))
                (:arm MkA () (:pi (($u : (:& :U64))) (:Eq :U64 0 0)))
                (:arm MkB () (:pi (($u : (:& :U64))) :U64)))))
        )"#;
        let doc2 = parse_tx_sexpr(src_mixed_arms).expect("parse R1V-5 mixed arms");
        let mut store2 = SpecStore::new();
        let root2 = store2.insert(SpecNode {
            parents: doc2.delta.add_parents,
            clauses: doc2.delta.clauses,
        });
        let rep2 = check_object(&mut store2, &mut CheckCache::new(), &std_eval_env(), root2)
            .expect("check R1V-5 mixed arms");
        let exp2 = export_resolved_object_to_lean(&rep2.resolved, "audit_r1v_5/mixed_arms");
        assert!(
            exp2.skipped_slots
                .iter()
                .any(|(k, m)| k == "bad_dep_mix" && m.contains("mix erased Lean Prop and Type")),
            "R1V-S4-02: motive_arity > 0 mixing Prop and Type arms must be skipped; skipped={:?}",
            exp2.skipped_slots
        );

        // 3. `R1V-S4-03` negative: mutual `:data` SCC mixing `:prop` and `Type` MUST be skipped!
        let src_mixed_scc = r#"(:tx
          (:data :prop MutP () (MkP (~b : ^MutT)))
          (:data MutT () (MkT (~p : ^MutP)))
        )"#;
        let doc3 = parse_tx_sexpr(src_mixed_scc).expect("parse R1V-5 mixed mutual SCC");
        let mut store3 = SpecStore::new();
        let root3 = store3.insert(SpecNode {
            parents: doc3.delta.add_parents,
            clauses: doc3.delta.clauses,
        });
        let rep3 = check_object(&mut store3, &mut CheckCache::new(), &std_eval_env(), root3)
            .expect("check R1V-5 mixed mutual SCC");
        let exp3 = export_resolved_object_to_lean(&rep3.resolved, "audit_r1v_5/mixed_scc");
        assert!(
            exp3.skipped_slots
                .iter()
                .any(|(k, m)| k == "MutP" && m.contains("mixes Prop and Type"))
                && exp3
                    .skipped_slots
                    .iter()
                    .any(|(k, m)| k == "MutT" && m.contains("mixes Prop and Type")),
            "R1V-S4-03: mutual SCC mixing Prop and Type must skip both members; skipped={:?}",
            exp3.skipped_slots
        );
        assert!(
            !exp3.lean_source.contains("mutual\n"),
            "R1V-S4-03: mixed Prop/Type mutual block must not be emitted:\n{}",
            exp3.lean_source
        );
    }

    #[test]
    fn audit_r1h_4_lean_export_prop_index_bytes_dag_and_substruct_fields() {
        // 1. R1H-HA-03 / R1H-HB-06 / R1H-HC-04:
        //    - Index 0 is `:prop PropOr` (MUST be skipped!), index 1 is `Bool` -> discharges via Bool!
        //    - Nested `BoxU64` (`0` vs `1`), top-level `Bytes`, and nested `BoxBytes` -> Lean 4 valid!
        //    - `:struct :linear Wallet (bal : :U64) (tok : LinTok)` dropping unrestricted `bal`!
        let src = r#"(:tx
          (:data :prop PropOr () (Inl) (Inr))
          (:data GPropIdx () : ((~p : ^PropOr) (~b : :Bool))
            (C0 ($n : :U64) : ((:ctor ^PropOr.Inl) :true))
            (C1 ($n : :U64) : ((:ctor ^PropOr.Inr) :false)))
          (:introduce only_c0 :
            (:pi (($g : (:Data GPropIdx (:ctor PropOr.Inl) :true))) :U64) =
            (:lam (($g : (:Data GPropIdx (:ctor PropOr.Inl) :true)))
              (:match $g GPropIdx :U64
                (:arm C0 ($n) $n))))
          (:data BoxU () (MkU ($n : :U64)))
          (:data BoxY () (MkY ($b : :Bytes)))
          (:data GBytes () : ((~u : ^BoxU) (~y : :Bytes) (~wy : ^BoxY))
            (B0 ($x : :U64) : ((:ctor ^BoxU.MkU 0) #x"00" (:ctor ^BoxY.MkY #x"aa")))
            (B1 ($x : :U64) : ((:ctor ^BoxU.MkU 1) #x"00" (:ctor ^BoxY.MkY #x"aa")))
            (B2 ($x : :U64) : ((:ctor ^BoxU.MkU 0) #x"01" (:ctor ^BoxY.MkY #x"aa")))
            (B3 ($x : :U64) : ((:ctor ^BoxU.MkU 0) #x"00" (:ctor ^BoxY.MkY #x"bb"))))
          (:introduce only_b0 :
            (:pi (($g : (:Data GBytes (:ctor BoxU.MkU 0) #x"00" (:ctor BoxY.MkY #x"aa")))) :U64) =
            (:lam (($g : (:Data GBytes (:ctor BoxU.MkU 0) #x"00" (:ctor BoxY.MkY #x"aa"))))
              (:match $g GBytes :U64
                (:arm B0 ($x) $x))))
          (:data :linear LinTok () (MkTok))
          (:struct :linear Wallet (bal : :U64) (tok : ^LinTok))
          (:introduce take_tok : (:-> (! Wallet) LinTok) =
            (:lam ((!w : Wallet))
              (:match !w Wallet LinTok
                (:arm Mk ($bal !tok) !tok))))
        )"#;
        let doc = parse_tx_sexpr(src).expect("parse R1H-4 Lean export test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R1H-4 Lean export test");
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit_r1h_4/prop_bytes_wallet");
        assert!(
            exp.skipped_slots.is_empty(),
            "R1H-4 ok test must export every slot cleanly; skipped={:?}",
            exp.skipped_slots
        );
        assert!(
            exp.lean_source.contains("b.data.toList"),
            "R1H-HA-03: BytesVal discharge must use congrArg b.data.toList:\n{}",
            exp.lean_source
        );
        maybe_dump_lean("audit_r1h_4_prop_bytes_wallet.lean", &exp.lean_source);

        // 2. R1H-HC-04: 30-deep DAG `Tree` (`t0..t30`) as index 0 + `Bool` index 1 MUST finish
        //    in << 1s (no O(2^31) blowup!) and export cleanly!
        let mut dag_src = String::from("(:tx\n  (:data Tree () (Leaf) (Node ($l : .) ($r : .)))\n");
        dag_src.push_str("  (:introduce t0 : Tree = (:ctor Tree.Leaf))\n");
        for i in 1..=30 {
            dag_src.push_str(&format!(
                "  (:introduce t{i} : Tree = (:ctor Tree.Node t{} t{}))\n",
                i - 1,
                i - 1
            ));
        }
        dag_src.push_str(
            "  (:data TagDag () : ((~x : ^Tree) (~b : :Bool))\n\
               (A : (^t30 :true))\n\
               (B : (^t30 :false)))\n\
             (:introduce only_b : (:pi (($v : (:Data TagDag t30 :false))) :U64) =\n\
               (:lam (($v : (:Data TagDag t30 :false)))\n\
                 (:match $v TagDag :U64 (:arm B () 7)))))\n",
        );
        let doc_dag = parse_tx_sexpr(&dag_src).expect("parse R1H-HC-04 DAG");
        let mut store_dag = SpecStore::new();
        let root_dag = store_dag.insert(SpecNode {
            parents: doc_dag.delta.add_parents,
            clauses: doc_dag.delta.clauses,
        });
        let rep_dag = check_object(
            &mut store_dag,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_dag,
        )
        .expect("check R1H-HC-04 DAG");
        let t0 = std::time::Instant::now();
        let exp_dag = export_resolved_object_to_lean(&rep_dag.resolved, "audit_r1h_4/tree_dag30");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "R1H-HC-04: 30-deep identical DAG index must short-circuit in O(1), took {:?}",
            t0.elapsed()
        );
        assert!(
            exp_dag.skipped_slots.is_empty(),
            "R1H-HC-04: only_b must export cleanly via Bool index 1; skipped={:?}",
            exp_dag.skipped_slots
        );
        maybe_dump_lean("audit_r1h_4_tree_dag30.lean", &exp_dag.lean_source);
    }

    #[test]
    fn audit_r2v_4_lean_export_prop_field_struct_full_arm_gadt_and_nonunif() {
        // 1. `R2V-S4-01` + `R2V-S4-03`:
        //    - `BoxP` (structure) with a `Prop` field BEFORE a `U64` field -> `congrArg (fun x => x.f1)`!
        //    - `IndP` (2-ctor non-structure inductive) with a `Prop` field BEFORE a `U64` field
        //      -> `injection h_absurd with h_absurd;` (0 skipped `_` because `Prop` is omitted)!
        //    - `PSigma` with `Prop` `fst` and `U64` `snd` -> `congrArg (fun x => x.snd)`!
        //    - Full-arm `motive_arity == 0` `Match` on indexed GADT `GBool : Bool -> Type 0`
        //      with concrete scrutinee `GBool true` -> emits `(match (motive := ...) ...)`!
        let src_ok = r#"(:tx
          (:data BoxP () (MkP (~h : (:Eq :U64 0 0)) ($n : :U64)))
          (:data IndP ()
            (MkI (~h : (:Eq :U64 0 0)) ($n : :U64))
            (EmptyI))
          (:data GPropFields ()
            : ((~bp : ^BoxP)
               (~ip : ^IndP)
               (~ps : (:sigma ($h : (:Eq :U64 0 0)) :U64)))
            (K0 ($x : :U64)
              : ((:ctor ^BoxP.MkP (:refl :U64 0) 0)
                 (:ctor ^IndP.MkI (:refl :U64 0) 0)
                 (:pair (:refl :U64 0) 0 : (:sigma ($h : (:Eq :U64 0 0)) :U64))))
            (K1 ($x : :U64)
              : ((:ctor ^BoxP.MkP (:refl :U64 0) 1)
                 (:ctor ^IndP.MkI (:refl :U64 0) 0)
                 (:pair (:refl :U64 0) 0 : (:sigma ($h : (:Eq :U64 0 0)) :U64))))
            (K2 ($x : :U64)
              : ((:ctor ^BoxP.MkP (:refl :U64 0) 0)
                 (:ctor ^IndP.MkI (:refl :U64 0) 1)
                 (:pair (:refl :U64 0) 0 : (:sigma ($h : (:Eq :U64 0 0)) :U64))))
            (K3 ($x : :U64)
              : ((:ctor ^BoxP.MkP (:refl :U64 0) 0)
                 (:ctor ^IndP.MkI (:refl :U64 0) 0)
                 (:pair (:refl :U64 0) 1 : (:sigma ($h : (:Eq :U64 0 0)) :U64)))))
          (:introduce only_k0 :
            (:pi (($g : (:Data GPropFields
                          (:ctor BoxP.MkP (:refl :U64 0) 0)
                          (:ctor IndP.MkI (:refl :U64 0) 0)
                          (:pair (:refl :U64 0) 0 : (:sigma ($h : (:Eq :U64 0 0)) :U64)))))
              :U64) =
            (:lam (($g : (:Data GPropFields
                           (:ctor BoxP.MkP (:refl :U64 0) 0)
                           (:ctor IndP.MkI (:refl :U64 0) 0)
                           (:pair (:refl :U64 0) 0 : (:sigma ($h : (:Eq :U64 0 0)) :U64)))))
              (:match $g GPropFields :U64
                (:arm K0 ($x) $x))))
          (:data GBool () : ((~b : :Bool))
            (GT ($n : :U64) : (:true))
            (GF ($s : :Str) : (:false)))
          (:introduce full_arm_indexed :
            (:pi (($g : (:Data GBool :true))) :U64) =
            (:lam (($g : (:Data GBool :true)))
              (:match $g GBool :U64
                (:arm GT ($n) $n)
                (:arm GF ($s) 99))))
        )"#;
        let doc = parse_tx_sexpr(src_ok).expect("parse R2V-4 ok test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R2V-4 ok test");
        let exp =
            export_resolved_object_to_lean(&rep.resolved, "audit_r2v_4/prop_fields_full_gadt");
        assert!(
            exp.skipped_slots.is_empty(),
            "R2V-4 ok test must export every slot cleanly; skipped={:?}",
            exp.skipped_slots
        );
        assert!(
            exp.lean_source.contains(
                "have h_absurd := congrArg (fun x => x.f1) h_absurd; exact absurd h_absurd (by decide)"
            ),
            "R2V-S4-01: BoxP structure must project .f1 via congrArg:\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source
                .contains("injection h_absurd with h_absurd; exact absurd h_absurd (by decide)"),
            "R2V-S4-01: IndP with preceding Prop field must use 0 `_` skips in injection:\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source.contains(
                "have h_absurd := congrArg (fun x => x.snd) h_absurd; exact absurd h_absurd (by decide)"
            ),
            "R2V-S4-01: PSigma with Prop fst must project .snd via congrArg:\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source
                .contains(&format!("def {}", slot_lean_name("full_arm_indexed")))
                && exp.lean_source.contains("(match (motive :="),
            "R2V-S4-03: full-arm indexed Match must use indexed motive:\n{}",
            exp.lean_source
        );
        maybe_dump_lean("audit_r2v_4_prop_fields_full_gadt.lean", &exp.lean_source);

        // 2. `R2V-S4-02` negative: dependent `Match` on a demoted-index (`use_indices`) inductive
        //    MUST fail closed into `skipped_slots` rather than emitting ill-typed Lean 4!
        let src_nonunif = r#"(:tx
          (:data NonUnif ((~A : (:Type 0)))
            (Leaf ($x : ~A))
            (Nest ($sub : (. (:sigma ($x : ~A) ~A)))))
          (:introduce dep_nonunif :
            (:pi (($t : (:Data NonUnif :U64))) :U64) =
            (:lam (($t : (:Data NonUnif :U64)))
              (:match $t NonUnif (:motive (~s) :U64)
                (:arm Leaf ($x) $x)
                (:arm Nest ($sub) 0))))
        )"#;
        let doc_nu = parse_tx_sexpr(src_nonunif).expect("parse R2V-4 nonunif test");
        let mut store_nu = SpecStore::new();
        let root_nu = store_nu.insert(SpecNode {
            parents: doc_nu.delta.add_parents,
            clauses: doc_nu.delta.clauses,
        });
        let rep_nu = check_object(
            &mut store_nu,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_nu,
        )
        .expect("check R2V-4 nonunif test");
        let exp_nu = export_resolved_object_to_lean(&rep_nu.resolved, "audit_r2v_4/nonunif_dep");
        assert!(
            exp_nu
                .skipped_slots
                .iter()
                .any(|(k, m)| k == "dep_nonunif" && m.contains("demoted-index")),
            "R2V-S4-02: dependent Match on demoted-index inductive must be skipped; skipped={:?}",
            exp_nu.skipped_slots
        );
        assert!(
            !exp_nu
                .lean_source
                .contains(&format!("def {}", slot_lean_name("dep_nonunif"))),
            "R2V-S4-02: skipped dep_nonunif must not be emitted:\n{}",
            exp_nu.lean_source
        );
        maybe_dump_lean("audit_r2v_4_nonunif_dep.lean", &exp_nu.lean_source);

        // 3. `R2H-HA-02` negative: natively indexed inductive (`!decl.indices.is_empty()`) used
        //    as a nested index value MUST fail closed into `skipped_slots` rather than emitting
        //    naive non-indexed `injection` skips!
        let src_native_idx = r#"(:tx
          (:data IdxBox () : ((~n : :U64))
            (Mk ($n : :U64) ($x : :U64) : ($n)))
          (:data Outer () : ((~b : (:Data ^IdxBox 0)))
            (O0 ($v : :U64) : ((:ctor ^IdxBox.Mk 0 0)))
            (O1 ($v : :U64) : ((:ctor ^IdxBox.Mk 0 1))))
          (:introduce only_o0 :
            (:pi (($o : (:Data Outer (:ctor IdxBox.Mk 0 0)))) :U64) =
            (:lam (($o : (:Data Outer (:ctor IdxBox.Mk 0 0))))
              (:match $o Outer :U64
                (:arm O0 ($v) $v))))
        )"#;
        let doc_ni = parse_tx_sexpr(src_native_idx).expect("parse R2H-HA-02 native idx test");
        let mut store_ni = SpecStore::new();
        let root_ni = store_ni.insert(SpecNode {
            parents: doc_ni.delta.add_parents,
            clauses: doc_ni.delta.clauses,
        });
        let rep_ni = check_object(
            &mut store_ni,
            &mut CheckCache::new(),
            &std_eval_env(),
            root_ni,
        )
        .expect("check R2H-HA-02 native idx test");
        let exp_ni =
            export_resolved_object_to_lean(&rep_ni.resolved, "audit_r2h_3/native_idx_failclosed");
        assert!(
            exp_ni.skipped_slots.iter().any(|(k, m)| k == "only_o0"
                && m.contains("cannot be discharged by non-dependent index disjointness")),
            "R2H-HA-02: nested natively-indexed inductive injection must fail closed into skipped_slots; skipped={:?}",
            exp_ni.skipped_slots
        );
        assert!(
            !exp_ni
                .lean_source
                .contains(&format!("def {}", slot_lean_name("only_o0"))),
            "R2H-HA-02: skipped only_o0 must not be emitted:\n{}",
            exp_ni.lean_source
        );
        maybe_dump_lean(
            "audit_r2h_3_native_idx_failclosed.lean",
            &exp_ni.lean_source,
        );
    }

    #[test]
    fn audit_r3v_s4_01_02_ret_indices_and_partial_quot_universe() {
        use glam_eval::std_eval_env;
        use glam_obj::{CheckCache, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        // 1. `R3V-S4-01a` (promoted higher-universe clash in ctor `ret_indices`)
        //  + `R3V-S4-01b` (`Comp`/`Borrow` -> `Prop` clash in ctor `ret_indices`)
        //  + `R3V-S4-02`  (partially applied `(:Quot <PromotedType>)` losing promoted universe)
        //  + negative controls (`GoodIdx` with `:U64` index and `q_u64 = (:Quot :U64)`).
        let src = r#"(:tx
          (:data NonUnif ((~A : (:Type 0)))
            (Leaf ($x : ~A))
            (Nest ($sub : (. (:sigma ($x : ~A) ~A)))))
          (:data BadIdx () : ((~T : (:Type 0)))
            (Mk : ((:Data ^NonUnif :U64))))
          (:data BadPropIdx () : ((~T : (:Comp 0)))
            (Mk : ((:pi (($u : (:& :U64))) (:Eq :U64 0 0)))))
          (:data GoodIdx () : ((~n : :U64))
            (MkGood : (42)))
          (:introduce q_ctor :
            (:pi ((~r : (:pi ((~a : (:Data NonUnif :U64)) (~b : (:Data NonUnif :U64))) :Prop)))
              (:Type 0)) =
            (:Quot (:Data NonUnif :U64)))
          (:introduce q_u64 :
            (:pi ((~r : (:pi ((~a : :U64) (~b : :U64)) :Prop))) (:Type 0)) =
            (:Quot :U64))
        )"#;
        let doc = parse_tx_sexpr(src).expect("parse R3V-S4-01/02");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R3V-S4-01/02");
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit_r3v_3/ret_idx_and_quot");

        for bad in ["BadIdx", "BadPropIdx", "q_ctor"] {
            assert!(
                exp.skipped_slots.iter().any(|(k, _)| k == bad),
                "R3V-S4-01/02: `{bad}` MUST fail closed into skipped_slots; skipped={:?}",
                exp.skipped_slots
            );
            assert!(
                !exp.lean_source
                    .contains(&format!("inductive {}", slot_lean_name(bad)))
                    && !exp
                        .lean_source
                        .contains(&format!("def {}", slot_lean_name(bad))),
                "R3V-S4-01/02: skipped `{bad}` must not be emitted:\n{}",
                exp.lean_source
            );
        }
        assert!(
            exp.lean_source
                .contains(&format!("inductive {}", slot_lean_name("GoodIdx"))),
            "R3V-S4-01 negative control: `GoodIdx` must still be emitted"
        );
        assert!(
            exp.lean_source
                .contains(&format!("def {}", slot_lean_name("q_u64"))),
            "R3V-S4-02 negative control: `q_u64` must still be emitted"
        );
        maybe_dump_lean("audit_r3v_3_ret_idx_and_quot.lean", &exp.lean_source);
    }

    #[test]
    fn audit_r3h_ha_01_and_hc_04_erased_lazy_borrow_guards_and_linear_skip_worklist() {
        use glam_eval::std_eval_env;
        use glam_obj::{CheckCache, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        // 1. `R3H-HA-01`: Erased `LazyTy` / `BorrowTy` wrappers must NOT bypass promoted-universe
        //    or `Comp`/`Borrow`->`Prop` checks across slot defs, `Term::If`, ctor `ret_indices`,
        //    or `Term::App` (`(:& (:Comp 0))`), while valid `(:lazy :U64)` and `(:Lazy (:Comp 0))`
        //    rewritten to `Prop` export cleanly to valid Lean 4.37.1!
        let src = r#"(:tx
          (:data NonUnif ((~A : (:Type 0)))
            (Leaf ($x : ~A))
            (Nest ($sub : (. (:sigma ($x : ~A) ~A)))))
          (:introduce lazy_bad : (:Lazy (:Type 0)) =
            (:lazy (:Data NonUnif :U64)))
          (:introduce if_lazy_bad : (:pi (($b : :Bool)) (:Lazy (:Type 0))) =
            (:lam (($b : :Bool))
              (:if $b (:lazy (:Data NonUnif :U64)) (:lazy :U64))))
          (:data BadLazyIdx () : ((~T : (:Lazy (:Type 0))))
            (Mk : ((:lazy (:Data ^NonUnif :U64)))))
          (:introduce take_bcomp : (:pi ((&T : (:& (:Comp 0)))) :U64) =
            (:lam ((&T : (:& (:Comp 0)))) 0))
          (:introduce bad_bcomp_thm :
            (:Eq :U64
              (:borrow (:pi (($u : (:& :U64))) (:Eq :U64 0 0)) &b (!t $v) (take_bcomp &b) $v)
              (:borrow (:pi (($u : (:& :U64))) (:Eq :U64 0 0)) &b (!t $v) (take_bcomp &b) $v)) =
            (:refl :U64
              (:borrow (:pi (($u : (:& :U64))) (:Eq :U64 0 0)) &b (!t $v) (take_bcomp &b) $v)))
          (:introduce lazy_u64 : (:Lazy (:Type 0)) = (:lazy :U64))
          (:introduce lazy_prop : (:Lazy :Prop) = (:lazy (:Eq :U64 0 0)))
          (:introduce ok_bcomp_thm :
            (:Eq :U64
              (:borrow (:pi (($u : :U64)) :U64) &b (!t $v) (take_bcomp &b) $v)
              (:borrow (:pi (($u : :U64)) :U64) &b (!t $v) (take_bcomp &b) $v)) =
            (:refl :U64
              (:borrow (:pi (($u : :U64)) :U64) &b (!t $v) (take_bcomp &b) $v)))
        )"#;
        let doc = parse_tx_sexpr(src).expect("parse R3H-HA-01");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check R3H-HA-01");
        let exp = export_resolved_object_to_lean(&rep.resolved, "audit_r3h_3/lazy_borrow_guards");

        for bad in ["lazy_bad", "if_lazy_bad", "BadLazyIdx", "bad_bcomp_thm"] {
            assert!(
                exp.skipped_slots.iter().any(|(k, _)| k == bad),
                "R3H-HA-01: `{bad}` MUST fail closed into skipped_slots; skipped={:?}",
                exp.skipped_slots
            );
            assert!(
                !exp.lean_source
                    .contains(&format!("inductive {}", slot_lean_name(bad)))
                    && !exp
                        .lean_source
                        .contains(&format!("def {}", slot_lean_name(bad)))
                    && !exp
                        .lean_source
                        .contains(&format!("theorem {}", slot_lean_name(bad))),
                "R3H-HA-01: skipped `{bad}` must not be emitted:\n{}",
                exp.lean_source
            );
        }
        assert!(
            exp.lean_source
                .contains(&format!("def {} : Type", slot_lean_name("lazy_u64"))),
            "R3H-HA-01 negative control: `lazy_u64` must still export cleanly:\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source
                .contains(&format!("def {} : Prop", slot_lean_name("lazy_prop"))),
            "R3H-HA-01 negative control: `lazy_prop` (:Lazy :Prop) must export cleanly:\n{}",
            exp.lean_source
        );
        assert!(
            exp.lean_source
                .contains(&format!("theorem {}", slot_lean_name("ok_bcomp_thm"))),
            "R3H-HA-01 negative control: `ok_bcomp_thm` applying `take_bcomp` to `:U64` must still export cleanly:\n{}",
            exp.lean_source
        );
        maybe_dump_lean("audit_r3h_3_lazy_borrow_guards.lean", &exp.lean_source);

        // 2. `R3H-HC-04`: `O(V + E)` skip-propagation worklist on a 1,500-slot linear dependency
        //    chain rooted at an unexportable `:Dir` slot must skip all 1,500 slots in << 1.5s!
        let mut chain_src = String::from("(:tx\n  (:introduce s0 : :Dir = (:dir-empty))\n");
        for i in 1..1500 {
            chain_src.push_str(&format!("  (:introduce s{i} : :Dir = s{})\n", i - 1));
        }
        chain_src.push_str("  (:introduce ok_leaf : :U64 = 7)\n)");
        let cdoc = parse_tx_sexpr(&chain_src).expect("parse HC-04 chain");
        let mut cstore = SpecStore::new();
        let croot = cstore.insert(SpecNode {
            parents: cdoc.delta.add_parents,
            clauses: cdoc.delta.clauses,
        });
        let cobj = glam_obj::resolve_object(&mut cstore, croot).expect("resolve HC-04 chain");
        let t0 = std::time::Instant::now();
        let cexp = export_resolved_object_to_lean(&cobj, "audit_r3h_3/skip_worklist");
        assert_eq!(
            cexp.skipped_slots.len(),
            1500,
            "R3H-HC-04: all 1,500 :Dir-chain slots must be skipped"
        );
        assert!(
            cexp.exported_terms.iter().any(|s| s == "ok_leaf"),
            "R3H-HC-04: independent `ok_leaf` must still export"
        );
        assert!(
            t0.elapsed().as_secs_f64() < 1.5,
            "R3H-HC-04: 1,500-slot skip propagation must be O(V+E), took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn audit_r4t_t2_lazy_prop_inferred_and_zero_clone_export_budget() {
        use glam_eval::std_eval_env;
        use glam_obj::{CheckCache, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        // 1. `R4T-T2-01`: `is_prop_type_inferred` must peel `LazyTy` via `whnf_unwrap_erased_ty`
        //    so `(:force ~p)` where `~p : (:Lazy :Prop)` rewrites `Comp 0 -> Prop`, rejects
        //    `take_comp` application fail-closed, and emits `theorem` + `#print axioms`!
        {
            let src = r#"(:tx
              (:introduce bad_lazy_prop_comp :
                (:pi ((~p : (:Lazy :Prop))) (:Comp 0)) =
                (:lam ((~p : (:Lazy :Prop)))
                  (:pi ((&u : (:& :U64))) (:force ~p))))
              (:introduce take_comp : (:pi ((~T : (:Comp 0))) :U64) =
                (:lam ((~T : (:Comp 0))) 0))
              (:introduce bad_app_lazy_prop : (:pi ((~p : (:Lazy :Prop))) :U64) =
                (:lam ((~p : (:Lazy :Prop)))
                  (take_comp (:pi ((&u : (:& :U64))) (:force ~p)))))
              (:introduce lazy_prop_thm :
                (:pi ((~p : (:Lazy :Prop)) ($h : (:force ~p))) (:force ~p)) =
                (:lam ((~p : (:Lazy :Prop)) ($h : (:force ~p))) $h))
            )"#;
            let doc = parse_tx_sexpr(src).expect("parse R4T-T2-01");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
                .expect("check R4T-T2-01");
            let exp =
                export_resolved_object_to_lean(&rep.resolved, "audit_r4t_2/lazy_prop_inferred");

            assert!(
                exp.skipped_slots
                    .iter()
                    .any(|(k, _)| k == "bad_app_lazy_prop"),
                "R4T-T2-01: bad_app_lazy_prop must fail closed into skipped_slots; skipped={:?}",
                exp.skipped_slots
            );
            assert!(
                !exp.lean_source
                    .contains(&format!("def {}", slot_lean_name("bad_app_lazy_prop"))),
                "R4T-T2-01: bad_app_lazy_prop must not be emitted:\n{}",
                exp.lean_source
            );
            assert!(
                exp.lean_source.contains(&format!(
                    "def {} : ((v0 : Prop) → Prop)",
                    slot_lean_name("bad_lazy_prop_comp")
                )),
                "R4T-T2-01: bad_lazy_prop_comp must rewrite Comp 0 -> Prop:\n{}",
                exp.lean_source
            );
            assert!(
                exp.lean_source
                    .contains(&format!("theorem {}", slot_lean_name("lazy_prop_thm")))
                    && exp.lean_source.contains(&format!(
                        "#print axioms GlamObjectExport.{}",
                        slot_lean_name("lazy_prop_thm")
                    )),
                "R4T-T2-01: lazy_prop_thm must emit as theorem with #print axioms:\n{}",
                exp.lean_source
            );
            maybe_dump_lean("audit_r4t_2_lazy_prop_inferred.lean", &exp.lean_source);
        }

        // 2. `R4T-T2-02`: Zero-clone `LocalEntry` context + closed-global `Term::App` fast-path +
        //    budgeted `collect_match_ind_deps` must export/bound deep `Let` + `App` / `Borrow`
        //    terms rapidly without `O(L * M * |T|)` allocation blowups!
        {
            fn balanced_prod(depth: usize) -> String {
                if depth == 0 {
                    ":U64".to_string()
                } else {
                    let sub = balanced_prod(depth - 1);
                    format!("(:prod {sub} {sub})")
                }
            }
            fn balanced_calls(depth: usize) -> String {
                if depth == 0 {
                    "1".to_string()
                } else {
                    let sub = balanced_calls(depth - 1);
                    format!("(f {sub} {sub})")
                }
            }
            let big_ty = balanced_prod(5); // 63 AST nodes, depth 5
            let mut src = format!(
                "(:tx\n  (:abstract t_val : {big_ty})\n  (:introduce f : (:pi (($a : :U64) ($b : :U64)) :U64) = (:lam (($a : :U64) ($b : :U64)) $a))\n  (:introduce big : :U64 = (:let* (\n"
            );
            for i in 0..200 {
                src.push_str(&format!("    ((~x{i} : {big_ty}) t_val)\n"));
            }
            let tree = balanced_calls(9); // 511 `(f ... ...)` calls = 1,022 App nodes
            src.push_str(&format!(
                "  ) {tree}))\n  (:introduce big_borrow : :U64 = (:let* (\n"
            ));
            for i in 0..150 {
                src.push_str(&format!("    ((~y{i} : {big_ty}) t_val)\n"));
            }
            for i in 0..250 {
                src.push_str(&format!(
                    "    (($b{i} : :U64) (:borrow 0 &r (!t $v) 0 $v))\n"
                ));
            }
            src.push_str("  ) $b249))\n)");

            let doc = parse_tx_sexpr(&src).expect("parse R4T-T2-02");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
                .expect("check R4T-T2-02");
            let t0 = std::time::Instant::now();
            let exp = export_resolved_object_to_lean(&rep.resolved, "audit_r4t_2/zero_clone");
            assert!(
                exp.exported_terms.iter().any(|s| s == "big"),
                "R4T-T2-02: `big` must export cleanly with zero-clone locals + global App fast-path; skipped={:?}",
                exp.skipped_slots
            );
            assert!(
                t0.elapsed().as_secs_f64() < 4.0,
                "R4T-T2-02: zero-clone export & budgeted collect_match_ind_deps must finish fast, took {:?}",
                t0.elapsed()
            );
        }
    }
}
