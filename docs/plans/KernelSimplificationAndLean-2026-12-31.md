# Plan: `glam-kernel` Simplification & Lean 4 Formalization / Verification Export

- **Date:** 2026-12-31
- **Status:** In Progress — A1 DONE (`1a6b60e`, `5,425` LOC); A2 Stratified Sorts DONE (`caff4e7`, `4,524` LOC); A3a Record Desugaring + Structure Eta DONE (`de79269`, `4,391` LOC); Arena DAG moved to Tentative; B1–B2 (Lean 4.37.1 Core Metatheory & Verification Export) Active Now
- **Owner:** Pre-Phase-5 TCB Hardening Track
- **Current Measurement (`de79269`, post-Record-Desugaring):** `4,391` non-test LOC across `crates/glam-kernel/src/` (`check.rs`: `2,727` [`-1,280` cumulative from `4,007`], `term.rs`: `1,085`, `prim.rs`: `396`, `usage.rs`: `169`, `lib.rs`: `14`; `-1,158` cumulative from `5,549`; `guardrails.toml` `kernel_max_loc = 4420`).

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

### A2. Stratified Sorts (`Prop` / `Val(u, ResourceMode)` / `Comp(u)` / `Borrow(u)`) & Re-Evaluated Demotions
- **Audit finding on original demotion candidates:** Profiling showed `TryAlt` (`~42` LOC), `LazyTy`/`LazyVal`/`Force` (`~49` LOC), and `IsFlat`/`FlatProof` (`~35` LOC) are small and encode bespoke QTT/capture/flatness judgments (`join_branch_usages`, `UniqueCapturedInSpeculation`, non-substructural lazy captures, open structural `IsFlat`) that cannot be expressed as ordinary `BuiltinId` functions without breaking linear-in-speculation or zero-closure thunks. Only structural `RecordTy`/`RecordVal`/`Proj` + `def_eq_by_type_eta` (`~250` LOC) remains a meaningful optional demotion candidate (desugaring to single-ctor `DataTy` in `glam-obj`).
- **Root-cause simplification (DONE — `caff4e7`):** Replaced unstratified `Term::Type(u)` / `Term::Prop` with `Term::Sort(Sort)` where `Sort::{Prop, Val(u, ResourceMode), Comp(u), Borrow(u)}` forms a subsorting partial order (`Val(u, m1) <: Val(u, m2) <: Comp(u)`, `Prop` and `Borrow(u)` isolated; `Comp(u) : Comp(u+1)`, `Borrow(u) : Borrow(u+1)`), with WHNF-refined `ensure_sort`, `sub_ty` (contravariant/covariant `Pi`, covariant `RecordTy`), branch-type `join_types` on `If`, and surface syntax `(:Type u [:linear] [:unique])`, `(:Comp u)`, `(:Borrow u)`, optional `: Sort` on `:alias`, and canonical wire tags `0`/`1`/`51`/`52`/`53`.
- **Outcome:** Deleted all `~1,009` LOC of post-hoc AST crawlers in `check.rs` (`TypeWalk`, `type_has`, `validate_nested_data_tys`, `validate_data_ty`, `check_type_level_term`, `type_props_scoped`, `may_contain_type_or_prop`, `is_type_level_rec`, `term_mentions_universe`, `has_escaping_borrow_return`, and `Decl.linear_type_params_mask`), dropping `glam-kernel` `5,425 -> 4,524` LOC (`guardrails.toml` `kernel_max_loc = 4550`), eliminating the root cause of R1–R14 soundness/DoS crawls (strictly-positive nested inductives like `Grow16` now check in `O(1)` without OOM), with `169/169` fast + `11/11` stress + `9/9` guardrails green.

### A3a. Desugar Structural `RecordTy`/`RecordVal`/`Proj` to Canonical Inductives + Lean 4-Style Structure Eta (DONE — `de79269`)
- **Change:** Deleted `Term::RecordTy`, `Term::RecordVal`, `Term::Proj`, `KernelError::ExpectedRecord`/`UnknownField`, and `glam_eval::Value::Record`. Lowered `ObjTerm::RecordTy`/`RecordVal`/`Proj` in `glam-obj` Phase 5.5 to canonical zero-dependency single-constructor inductives (`"{f0:s0,...}"`) with lossless S-expr printing roundtrip, allowed `Match` return types in `Borrow(u)` for borrowed field projections, and added Lean 4-style structure eta-equality (`def_eq_struct_eta`) for non-recursive single-constructor inductives (both canonical records and user `:struct`/`:data` structures).
- **Outcome:** `glam-kernel` dropped `4,524 -> 4,391` non-test LOC (`-133` LOC; `-1,158` cumulative from `5,549`; `guardrails.toml` `kernel_max_loc = 4420`), `glam-eval` + `glam-db` dropped `-372` net LOC, and `170/170` fast + `11/11` stress + `9/9` guardrails passed.

### A3b. Collapse Iterative AST Boilerplate / Arena DAG (`TermId(u32)`) *(Moved to Tentative)*
- **Status:** Deferred to **Tentative** — record desugaring already delivered a minimalist core logic without taking on cross-cutting representation churn.
- **Constraints & Revisit Trigger:** Ephemeral arena IDs / pointer indices must **never** leak into persistent CAS hashes (which must remain content-addressed and stable across unrelated edits; pointer/ID equality is only permissible as an in-memory fast-path shortcut for deep structural equality). Revisit only if profiling shows `Term` tree cloning/allocation or remaining iterative boilerplate in `term.rs` becomes a real performance or maintenance bottleneck, benchmarking arena vs. generic iterative cursor tradeoffs first.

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
4. **Step 2 (A2 Stratified Sorts — DONE `caff4e7`):** Replaced unstratified `Type(u)`/`Prop` with `Term::Sort(Sort::{Prop, Val(u, ResourceMode), Comp(u), Borrow(u)})`, deleting `TypeWalk`, `validate_nested_data_tys`, `check_type_level_term`, `type_has`, `type_props_scoped`, and `linear_type_params_mask` (`-1,009` LOC in `check.rs`, net `5,425 -> 4,524`, tightened `kernel_max_loc = 4550`); `169/169` fast, `11/11` stress (`14.653s`), `9/9` guardrails `[OK]`.
5. **Step 3 (A3a Record Desugaring — DONE `de79269`):** Deleted `RecordTy`/`RecordVal`/`Proj` and `Value::Record`, lowered structural records to canonical zero-dependency single-constructor inductives in `glam-obj` Phase 5.5, and added Lean 4-style `def_eq_struct_eta` (`4,524 -> 4,391` LOC, `kernel_max_loc = 4420`; `170/170` fast + `11/11` stress + `9/9` guardrails green). Moved Arena `TermId(u32)` DAG (A3b) to Tentative.
6. **Step 4 (B1–B2 — Active Next):** Bootstrap `formal/lean/` Lean 4.37.1 (`--trust=0`, zero `sorry`, zero custom axioms, zero external deps) core metatheory formalization + `glam verify --export-lean` independent VC/proof export smoke gate.
7. **Step 5:** Run final Pre-Phase-5 adversarial convergence check (combining vertical slices + horizontal cross-cutting architectural passes) on the simplified codebase + sweep the Deferred Low-Priority Backlog in [PrePhase5Audit-2026-12-30.md](../reviews/PrePhase5Audit-2026-12-30.md).
