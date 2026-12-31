# Plan: `glam-kernel` Simplification & Lean 4 Formalization / Verification Export

- **Date:** 2026-12-31
- **Status:** In Progress — A1 DONE (`1a6b60e`, `5,425` LOC); A2 (`TryAlt` / `Lazy*` / `IsFlat` / `Record*` demotion) Next Up
- **Owner:** Pre-Phase-5 TCB Hardening Track
- **Current Measurement (`1a6b60e`, post-A1):** `5,425` non-test LOC across `crates/glam-kernel/src/` (`check.rs`: `3,814` [`-193`], `term.rs`: `1,111`, `prim.rs`: `396`, `usage.rs`: `91`, `lib.rs`: `13`; `guardrails.toml` `kernel_max_loc = 5450`).

---

## 1. Motivation & Root-Cause Diagnosis

During the Pre-Phase-5 adversarial audit (Rounds 1–14), `glam-kernel` grew from ~`2,496` to `5,477` non-test LOC while closing every discovered soundness, Subject Reduction, congruence, and DoS defect. Inspecting the codebase shows **two distinct drivers** behind that size:

1. **Defensive Rust tree plumbing (~1,500–1,800 LOC):** Hand-written iterative state machines for `Drop`, `Clone`, `PartialEq`, `Debug`, `encode`, `shift`, `subst`, `whnf`, `check_depth`, `type_resource_mode`, and `TypeWalk` to prevent 2 MiB debug stack overflows and OOMs on `8,192`-deep `Let` spines and hostile wire ASTs. This is representation overhead rather than type-theory complexity.
2. **Broad primitive feature surface inside the TCB (~2,200–2,500 LOC):** Every built-in `Term` variant multiplies across ~12 kernel passes (`shift`, `subst`, `whnf`, `def_eq`, `infer`, `check_usage`, `type_resource_mode`, `check_val_type_level`, `is_prop`, `TypeWalk`, `encode`, `Drop`/`Clone`/`PartialEq`). Today the kernel natively embeds:
   - QTT (`0`/`1`/`ω`) + distinct `:unique`/`:linear` resource modes + structural `:borrow` (`BorrowTy`/`Borrow`),
   - Built-in `RecordTy`/`RecordVal`/`Proj` + type-directed record-eta,
   - Built-in `ArrayTy` + `IsFlat`/`FlatProof`,
   - Built-in `LazyTy`/`LazyVal`/`Force`,
   - Built-in `TryAlt`,
   - Mutual inductives with SCC strict positivity, `Match`, and structurally guarded `Rec`,
   - 30 fixed-width total/checked `PrimOp`s (`prim.rs`),
   - An **Abelian integer-ring decision procedure inside definitional equality (`def_eq`)** (`abelian_eq`/`abelian_collect`/`try_fold_abelian_const`).

By comparison, Lean 4's own C++ kernel is ~5k–7k LOC *without* QTT, uniqueness, borrows, records, arrays, laziness, `TryAlt`, or Abelian `def_eq`. Continuing to rely exclusively on manual adversarial auditing of a 5.5k-LOC Rust TCB has diminishing returns — both **simplifying the core calculus** and **elevating Lean 4 formalization + independent verification export** directly solve the underlying problem.

---

## 2. Workstream A — Structural `glam-kernel` Trimming (Target: `<= 3,000`–`3,500` LOC)

Execute in small, independently verified slices (each preserving `#![forbid(unsafe_code)]`, zero 3rd-party deps, and 100% test parity):

### A1. Move Abelian Normalization Out of Definitional Equality (`def_eq`)
- **Why:** `abelian_eq` inside `def_eq` caused recurring subtle congruence/transitivity/Subject-Reduction bugs (`R10-S1`, `R11-S1`, `R14-S1-01`) because `def_eq` equated `x - x == 0` while `whnf` had to chase every stuck redex context to keep congruence intact.
- **Change:** Keep `def_eq` purely structural + β/ι/ζ/η + `Prop` irrelevance + concrete `PrimOp` constant folding. Discharge unit-of-measure / linear integer-ring equalities as **propositional `Eq` proofs** synthesized by an untrusted normalizer in `glam-obj::infer` (or `glam-verify` / Lean export) using standard ring/group axioms in `stdlib/arith.glam` + `stdlib/units.glam`, checked by the kernel via ordinary `Eq` elimination (`J`/transport).
- **Revisit trigger:** If propositional rewriting introduces ergonomic or performance regressions on `stress_test_4_units_of_measure_arithmetic` that cannot be absorbed by `(:auto ...)` synthesis.

### A2. Demote Non-Core `Term` Constructors to Standard-Library Intrinsics / Encodings
Evaluate and demote each candidate that does not require bespoke typing judgments impossible to express with polymorphic intrinsics or inductives:
1. **`TryAlt`** → polymorphic intrinsic `:try_alt` with its exact QTT/non-unique type signature (`glam-eval` already handles rollback/arena rewinding at runtime). Removes 1 `Term` variant from all ~12 passes.
2. **`LazyTy` / `LazyVal` / `Force`** → opaque type constructor `:Lazy : (Type u) -> Type u` + `:lazy` / `:force` intrinsics (or a singlethunk primitive), provided `glam-eval` preserves zero-closure lazy evaluation and `Prop` erasure parity. Removes up to 3 `Term` variants.
3. **`IsFlat` / `FlatProof`** → evaluate replacing bespoke `Term` variants with a single opaque predicate + elaborator-checked flat-witness proof (or keep minimal if `FlatSlab` needs kernel-level structural `IsFlat` computation across open inductives).
4. **Structural `RecordTy` / `RecordVal` / `Proj`** → evaluate keeping minimal (without ad-hoc one-sided eta) vs. desugaring to single-constructor `DataTy` / nested `Sigma` (preserving zero-overhead field projection in `glam-eval`).

### A3. Collapse Iterative AST Boilerplate (Arena/DAG `TermId(u32)` or Generic Iterative Fold)
- **Option 1 (Lower churn):** Introduce a single iterative AST cursor/fold engine in `term.rs` that powers `Drop`, `Clone`, `PartialEq`, `Debug`, `encode`, `shift`, `subst`, and depth checking from one shared child-descriptor table (~`-600` to `-900` LOC).
- **Option 2 (Higher payoff):** Switch internal kernel representation to an **arena/hash-consed `TermId(u32)` DAG** (keeping a thin boundary conversion from wire/object `Term`). Eliminates stack overflow structurally (`O(1)` drop/clone/hash-consed `def_eq`), cuts ~`1,000+` LOC of manual iterative stacks, and dramatically speeds up `whnf`/`def_eq`.
- **Recommendation:** Prototype Option 1 first if minimal API churn is desired, or go directly to Option 2 right after A1–A2 settle the minimal `Term` enum.

---

## 3. Workstream B — Elevated Priority: Lean 4 Formalization & Independent Verification Export

Promoted from tentative Phase 6 into an **early Phase-5 / post-trim milestone** with two complementary tracks:

### B1. Track 1 — Core Metatheory Formalization in Lean 4 (`formal/lean/`)
- Formalize the **trimmed core calculus** (QTT `{0, 1, ω}`, substructural `{Unrestricted, Linear, Unique}`, structural borrows `&T`, `Prop` irrelevance, inductive positivity) as a compact (~400–600 line) Lean 4 specification (`--trust=0`, zero `sorry`, zero custom axioms).
- Target theorems:
  1. **Context & Substitution Admissibility** (weakening, exchange, QTT usage scaling/addition, De Bruijn shift lemmas),
  2. **Type Regularity** (`Γ ⊢ e : T ⇒ Γ ⊢ T : s`),
  3. **Subject Reduction / Preservation** (`Γ ⊢ e : T ∧ e ⟶ e' ⇒ Γ ⊢ e' : T`),
  4. **Borrow Non-Escape & Resource Preservation** (`BorrowTy` never escapes `Borrow.obs`; `:unique`/`:linear` values never duplicate or drop silently).
- **Value:** Catches cross-feature soundness bugs (`R7-S1-01`, `R11-S1-01`, `R14-S1-02`, `Prop` vs `BorrowTy`) *by machine-checked proof* before implementation, permanently ending the manual kernel whack-a-mole cycle.

### B2. Track 2 — Independent Verification & Proof Export to Lean 4 (`glam verify --export-lean`)
- Honor `glam`'s **Absolute Control / Don't Trust One TCB** principle by exporting checkable `.lean` verification artifacts:
  1. **Artifact / Hoare VC Export:** Translate `glam-verify` `VerificationCondition`s (`SymExpr`/`Pred` over `BitVec 64` + functional memory `BitVec 64 → BitVec 8`) and LRAT/bit-blast/symbolic obligations into standalone `.lean` theorems checkable by `lean` (using `bv_decide` / `omega` / exported LRAT witnesses).
  2. **Dependent-Type Term Export:** Translate the erased dependent-type fragment of `glam` slots (`Pi`, `Lam`, `Sigma`, `DataTy`, `Match`, `Rec`, `Eq`, `Refl`, `PrimOp`) into Lean 4 declarations so users can independently type-check logical/mathematical proofs in Lean's kernel.
  3. **Substructurality Boundary (Explicit & Honest):** Because Lean 4's native type system does not enforce QTT `{0,1,ω}` or uniqueness/borrows, substructural checking stays either in (a) a tiny (~300–400 LOC) standalone Rust QTT/resource checker audited 1-to-1 against the Lean B1 spec, or (b) an explicit Lean typing-derivation witness (`HasType Γ Δ e T`) exported alongside the term for maximum assurance.

---

## 4. Sequencing & Exit Criteria

1. **Prerequisite 1 (DONE — `e7a43ae`):** Ambient built-ins eliminated — runtime builtins moved into the structurally disjoint `:`-prefixed global namespace (`:Dir`, `:dir_empty`, etc.), `AmbientGuard`/`is_ambient_builtin_global` and leaked test fixtures `wrap_cycles`/`wrap_taint` deleted (`-358` net LOC, `-450+` LOC in `resolve.rs`), `166/166` fast + `10/10` stress + `9/9` guardrails green.
2. **Prerequisite 2 (DONE — `fc65191`, `e70d152`, [TypedAstSeparation-2026-12-31.md](TypedAstSeparation-2026-12-31.md)):** Replaced all stringly-typed `Term::Global(String)` multiplexing with typed `GlobalKey` (`Slot` / `Builtin(BuiltinId)` / `Layer` / `Prior` / `Meta`) and a dedicated `O(1)`-stack `ObjTerm` AST + typed wire envelope in `glam-obj` lowering cleanly to `glam_kernel::Term` at Phase 5.5 → 6. `SpecNode`/wire/object ASTs are now decoupled from `glam-kernel`, ready for A1–A3.
3. **Step 1 (A1 — DONE `1a6b60e`):** Deleted `abelian_op`/`abelian_collect`/`abelian_eq`/`try_fold_abelian_const` (`-193` LOC in `check.rs`, net `5,549 -> 5,425`, tightened `kernel_max_loc = 5450`); added `BuiltinId::{EqSubst, EqSubstProp, IntAddComm, IntAddAssoc, IntAddZero, IntSubEqAddNeg, IntAddNegCancel, IntExactEqWrap}` and untrusted kernel-checked propositional synthesizer in `glam-obj/src/abelian.rs`; `167/167` fast (`18.895s`), `11/11` stress (`15.152s`), `9/9` guardrails `[OK]`.
4. **Step 2 (A2–A3 — Next Up):** Demote `TryAlt` (+ evaluate `Lazy*`/`IsFlat`/`Record*`) into `BuiltinId` and collapse iterative AST boilerplate; tighten `guardrails.toml` `kernel_max_loc` to reflect the trimmed kernel.
5. **Step 3 (B1–B2):** Bootstrap `formal/lean/` core metatheory proof + `glam verify --export-lean` VC/proof export smoke gate (with `lean` checked in CI/optional stress gate).
6. **Step 4:** Run final Pre-Phase-5 adversarial convergence check (combining vertical slices + horizontal cross-cutting architectural passes) on the simplified codebase + sweep the Deferred Low-Priority Backlog in [PrePhase5Audit-2026-12-30.md](../reviews/PrePhase5Audit-2026-12-30.md).
