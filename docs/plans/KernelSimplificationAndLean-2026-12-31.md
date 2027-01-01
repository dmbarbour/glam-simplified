# Plan: `glam-kernel` Simplification & Lean 4 Formalization / Verification Export

- **Date:** 2026-12-31
- **Status:** Core Workstreams & Horizontal Cross-Cutting Audits Complete (A1 DONE `1a6b60e`, A2 Stratified Sorts DONE `caff4e7`, A3a Record Desugaring + Structure Eta DONE `de79269`, Arena DAG deferred to Tentative, B1 Lean 4.37.1 Core Metatheory DONE `b3ee0cc` + `H3/BUG-L-TRYALT` `fb4562c`, B2 `glam verify --export-lean` DONE `75b853a` + `H3/BUG-X1..X6` `fb4562c`, Horizontal `H1`–`H4` & 29-Item Lows Sweep DONE `2e9fea9`, `fb4562c`) — Ready for Optional Final Vertical Convergence Check before Opening Phase 5
- **Owner:** Pre-Phase-5 TCB Hardening Track
- **Current Measurement (`fb4562c`, post-Horizontal-Audit `H1`–`H4`):** `4,545` non-test LOC across `crates/glam-kernel/src/` (`check.rs`: `2,743` [`-1,264` cumulative from `4,007`], with compile-time `const` tag/bijection tables & `H3/BUG-K1` fix; `guardrails.toml` `kernel_max_loc = 4560`).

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

### B1. Track 1 — Core Metatheory Formalization in Lean 4 (`formal/lean/`) *(DONE — `b3ee0cc`)*
- Formalized the trimmed core calculus (`formal/lean/GlamKernel/`, `5,766` LOC across 7 files, Lean `4.37.1`, zero external dependencies / no Mathlib, zero `sorry`, zero custom axioms verified via `#print axioms`):
  - `Usage.lean` (QTT `{0, 1, ω}` semiring, `ResourceMode` 2-bit lattice, `UsageVec` algebra & `joinBranch`),
  - `Sort.lean` (`GlamSort::{prop, val u m, comp u, borrow u}` subsorting lattice, `prop`/`borrow` isolation, `piSort`/`sigmaSort`),
  - `Syntax.lean` (22-constructor de Bruijn `Term` AST + Autosubst parallel `ren`/`subst` composition laws),
  - `Reduction.lean` (small-step `Step` with 8 redexes & 33 congruences, Takahashi `ParStep`, **Church-Rosser Confluence `steps_confluent`**, `Conv` head injectivity/disjointness, depth-indexed stratified `SubTy` + transitivity `SubTy.trans`),
  - `Typing.lean` (`HasType Γ mode e T u` mirroring `check.rs`, including `H3/BUG-L-TRYALT` discardable failure payload premise on `HasType.tryAlt` [`fb4562c`], usage length/zero-mode laws, inversion lemmas),
  - `Metatheory.lean` (`weaken`, `subst_zero`, contravariant `narrow_zero`, `type_regularity`, `borrowTy_forbidden_in_{pi_return,sigma_snd,lazyTy}`, `second_class_function_not_first_order`, `speculation_unique_isolation`, `speculation_failure_payload_discardable` [`fb4562c`], `prop_sigma_no_large_elim`, full 41-rule `subject_reduction_zero` / `subject_reduction_zero_steps`, and quantitative CBV `subject_reduction_quant` with exact linear conservation `UsageCompat`),
  - `GlamKernel.lean` (root re-export + `#print axioms` check across all **17** flagship theorems: standard core axioms `[propext, Classical.choice, Quot.sound]` only).

### B2. Track 2 — Independent Verification & Proof Export to Lean 4 (`glam verify --export-lean`) *(DONE — `75b853a`, Parity-Hardened `fb4562c`)*
- Added zero-dependency `crates/glam-verify/src/lean_export.rs`, `GlamDb::export_spec_lean_package`, and CLI flag `glam verify [<ref>] --export-lean <dir> [--json]` (also wired into `glam shell`), emitting a self-contained, Mathlib-free Lean 4.37.1 package (`lean-toolchain`, `HoareVCs.lean`, `ObjectTerms.lean`, `README.md`):
  1. **Artifact / Hoare VC Export (`HoareVCs.lean`):** Iterative `O(1)`-stack translation of `VerificationCondition`s (`SymExpr`/`SymMem`/`Pred` over `BitVec 64` + functional `Mem64 := BitVec 64 → BitVec 64`) into standalone Lean 4 theorems discharged by `glam_vc_prove` (`trivial`/`rfl`/`grind`/`bv_decide` + `memStore` splitting) with `#print axioms` verification. Live-checked in Lean 4.37.1 with zero warnings: `20/20` VCs on `main/head`, `22/22` VCs on `main/align-32`, plus `QF_ABV` memory aliasing, non-power-of-two `Aligned`, `Aligned(_, 0) = False`, shifts, and comparisons.
  2. **Erased Dependent-Type Export (`ObjectTerms.lean`):** Exports canonical synthetic record inductives, `:data` (including mutual SCCs & non-uniform recursive parameter promotion), `:struct` (and non-recursive 1-ctor `:data` as Lean 4 `structure` with `.f{idx}` projection for kernel structure-eta `Refl` parity), `:abstract` (honestly marked `axiom` inside `noncomputable section`), and pure `Term` definitions/`Prop` theorems (all 30 `PrimOp`s, `Borrow` + borrowed `Match` wrapping, `Borrow -> Prop` `Comp(0)` handling, `Exists` `LetPair` annotations, and proved `Glam.*` Abelian/exact builtins — `H3/BUG-X1..X6` closed in `fb4562c`) in deterministic Tarjan topological order, cleanly skipping and listing host staged runtime slots (`:Dir`, `:Blob`, `:Array*`, `TryAlt`, `Rec`). Live-checked in Lean 4.37.1 with zero errors, zero warnings, and zero custom axioms on `main/head`, `audit_h3_x1_x6`, `qfabv_mix`, and 5 `stdlib/*.glam` modules (`arith`, `logic`, `ranged`, `substruct`, `units`).
  3. **Substructurality Boundary (Explicit & Honest):** Documented in every exported file header & `README.md` — Lean 4 checks dependent types, definitional equality, inductive positivity, propositional `Eq` proofs, and `QF_ABV` Hoare VCs, while QTT `{0, 1, ω}`, `:linear`/`:unique` modes, and structural `&T` borrow non-escape are checked by `glam-kernel` (formalized in `formal/lean/GlamKernel/`).

---

## 4. Sequencing & Exit Criteria

1. **Prerequisite 1 (DONE — `e7a43ae`):** Ambient built-ins eliminated — runtime builtins moved into the structurally disjoint `:`-prefixed global namespace (`:Dir`, `:dir_empty`, etc.), `AmbientGuard`/`is_ambient_builtin_global` and leaked test fixtures `wrap_cycles`/`wrap_taint` deleted (`-358` net LOC, `-450+` LOC in `resolve.rs`), `166/166` fast + `10/10` stress + `9/9` guardrails green.
2. **Prerequisite 2 (DONE — `fc65191`, `e70d152`, [TypedAstSeparation-2026-12-31.md](TypedAstSeparation-2026-12-31.md)):** Replaced all stringly-typed `Term::Global(String)` multiplexing with typed `GlobalKey` (`Slot` / `Builtin(BuiltinId)` / `Layer` / `Prior` / `Meta`) and a dedicated `O(1)`-stack `ObjTerm` AST + typed wire envelope in `glam-obj` lowering cleanly to `glam_kernel::Term` at Phase 5.5 → 6. `SpecNode`/wire/object ASTs are now decoupled from `glam-kernel`, ready for A1–A3.
3. **Step 1 (A1 — DONE `1a6b60e`):** Deleted `abelian_op`/`abelian_collect`/`abelian_eq`/`try_fold_abelian_const` (`-193` LOC in `check.rs`, net `5,549 -> 5,425`, tightened `kernel_max_loc = 5450`); added `BuiltinId::{EqSubst, EqSubstProp, IntAddComm, IntAddAssoc, IntAddZero, IntSubEqAddNeg, IntAddNegCancel, IntExactEqWrap}` and untrusted kernel-checked propositional synthesizer in `glam-obj/src/abelian.rs`; `167/167` fast (`18.895s`), `11/11` stress (`15.152s`), `9/9` guardrails `[OK]`.
4. **Step 2 (A2 Stratified Sorts — DONE `caff4e7`):** Replaced unstratified `Type(u)`/`Prop` with `Term::Sort(Sort::{Prop, Val(u, ResourceMode), Comp(u), Borrow(u)})`, deleting `TypeWalk`, `validate_nested_data_tys`, `check_type_level_term`, `type_has`, `type_props_scoped`, and `linear_type_params_mask` (`-1,009` LOC in `check.rs`, net `5,425 -> 4,524`, tightened `kernel_max_loc = 4550`); `169/169` fast, `11/11` stress (`14.653s`), `9/9` guardrails `[OK]`.
5. **Step 3 (A3a Record Desugaring — DONE `de79269`):** Deleted `RecordTy`/`RecordVal`/`Proj` and `Value::Record`, lowered structural records to canonical zero-dependency single-constructor inductives in `glam-obj` Phase 5.5, and added Lean 4-style `def_eq_struct_eta` (`4,524 -> 4,391` LOC, `kernel_max_loc = 4420`; `170/170` fast + `11/11` stress + `9/9` guardrails green). Moved Arena `TermId(u32)` DAG (A3b) to Tentative.
6. **Step 4 (B1–B2 — DONE `b3ee0cc`, `75b853a`):** Completed `formal/lean/` Lean 4.37.1 (`5,766` LOC, 17/17 Lake build jobs, zero `sorry`, zero custom axioms, zero external deps) core metatheory formalization + `glam verify --export-lean` independent Hoare VC & erased dependent-type export (`174/174` fast + `11/11` stress + `9/9` guardrails green, and live `lean` 4.37.1 verification green across `main/head`, `main/align-32`, and 5 `stdlib/*.glam` modules).
7. **Step 5a (DONE — `2e9fea9`, `fb4562c`):** Executed 4-way Horizontal Cross-Cutting Audits (`H1` tag/exhaustiveness/bijections, `H2` boundary cruft & seam dedup, `H3` 4-engine semantic parity across `glam-kernel`/`formal/lean`/`glam-eval`/`lean_export`, `H4` complete 29-item Deferred Low-Priority Backlog sweep: `10` superseded, `11` fixed with RTG tests, `8` intentionally deferred) — `182/182` fast (`19.37s`), `11/11` stress, `9/9` guardrails, Lean 4.37.1 `17/17` Lake jobs & `7/7` live exported `.lean` files GREEN.
8. **Step 5b (Optional Final Sign-Off):** Run one final vertical convergence check across the simplified `S1`–`S5` codebase (and refresh `cargo llvm-cov`) to certify [PrePhase5Audit-2026-12-30.md](../reviews/PrePhase5Audit-2026-12-30.md) before opening Phase 5.
