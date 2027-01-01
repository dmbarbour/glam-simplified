# Plan: Pragmatic Type-Theory Expressiveness (GADTs, `Prop` Quotients, Well-Founded Recursion & Staging)

- **Date:** 2027-01-01
- **Status:** Queued (Step 2 after Fast-Gate Re-Tiering; precedes `ErasedIr` lowering so `Term` settles once)
- **Target Crates:** `glam-kernel`, `formal/lean/`, `glam-obj`, `glam-eval`, `glam-verify`, `stdlib/`
- **Depends On:** Stratified Sorts (`caff4e7`), Canonical Record Desugaring (`de79269`), Pre-Phase-5 Audit R1–R20 (`5f5955f`)

---

## 1. Motivation & Design Rationale

`glam` aims for the **pragmatic ~90% expressiveness at <10% TCB cost** sweet spot (Lean 4 / Observational TT discipline rather than Cubical Kan machinery or experimental Directed Type Theory):

- **Why kernel-native indexed inductives (GADTs) over surface Fording?**
  - Currently `InductiveDecl` in `crates/glam-kernel/src/check.rs` supports uniform `params`, not per-constructor varying `indices`.
  - Emulating GADTs via Fording (`Eq` fields + synthesized `:eq.subst`) leaks equality fields into constructor prints/signatures, makes nested GADT matching brittle, and shifts complex motive synthesis into `glam-obj`.
  - Kernel-native indexed inductives (~250–300 LOC in `check.rs`, synced to `formal/lean/`) keep constructors clean, erase `Usage::Zero` indices completely in `ErasedIr`, export cleanly to Lean 4, and give **well-founded / measure-guarded recursion (`Acc`) for free as a stdlib library (`0` extra kernel primitives)**.
- **Why `Prop` Quotients + FunExt over Cubical HoTT?**
  - Plain Book HoTT breaks canonicity (stuck `transport` breaks concrete assembly extraction); Cubical TT doubles kernel/evaluator complexity and clashes with QTT linearity/uniqueness.
  - Lean-style `Prop` Quotients (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind` — ~40 LOC in `glam-kernel`) + Function Extensionality + verified `Codec`/`Refines` lenses deliver quotiented CRDTs, unordered sets, and representation transport with zero runtime overhead and full Lean 4 parity.
- **Revisit trigger:** Revisit Cubical/Observational extensions only if proof-level transport across non-trivial higher structures becomes a recurring bottleneck in Phase 6+ verification stressors.

---

## 2. Implementation Phases

### Phase T1 — Kernel-Native Indexed Inductives (GADTs) & Absurd-Branch Elimination
- **AST & Env (`glam-kernel/src/{term,check}.rs`):**
  - Extend `InductiveDecl` with `indices: Vec<(Usage, Term)>` (always `Usage::Zero` at runtime for zero-cost erasure) and each `CtorDecl` with `ret_indices: Vec<Term>`.
  - Extend `Term::DataTy` / `Term::Ctor` / `Term::Match` to carry index arguments cleanly while preserving backward compatibility for 0-index parametric inductives (`indices.is_empty()`).
  - Add index-refining dependent `Match` checking (motive parameterized over indices + scrutinee) and constructor-discriminant absurd elimination (`noConfusion` / impossible-index discharge such as `(:Eq :U64 0 1) -> A` and disjoint-ctor refutation).
  - Update `register_inductive_group` strict positivity, universe level, and `is_recursive` checks for indexed families.
- **Surface & Lowering (`glam-obj`):**
  - Extend `(:data Name (params...) : (indices...) -> :Sort | Ctor (fields...) : (Name p... idx...))` syntax, canonical wire encoding, printer roundtrip, and `CheckCache` `data_digest` (hashing `indices` + `ret_indices`).
- **Lean 4 Metatheory Sync (`formal/lean/GlamKernel/`):**
  - Sync indexed `InductiveDecl`, index-refined `Match`, and absurd elimination rules; verify `lake build` (`0 sorryAx`).

### Phase T2 — Well-Founded Recursion (`Acc`) in `stdlib/`
- Define `Acc` (`(:data Acc (~A : :Type) (~r : (:-> A (:-> A :Prop))) : (~x : A) -> :Prop | acc (~x : A) (~h : (:pi ((~y : A) (~p : (r y x))) (Acc A r y))) : (Acc A r x))`) and well-founded combinators (`wf_fix`, measure-guided recursion on `U64`/lexicographic pairs) purely in `stdlib/wf.glam` using Phase T1 indexed inductives + structural `:rec` on `Acc`!
- Zero new kernel primitives; `Acc` lives in `Prop` and erases completely in `ErasedIr`.

### Phase T3 — `Prop` Quotients & Function Extensionality
- Add Lean-style `Prop` quotient primitives (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`, ~40 LOC in `glam-kernel`, with `Quot.lift f h (Quot.mk r a) == f a` definitional reduction in `whnf` — strictly `O(1)` head reduction!).
- Add `funext` (`Prop`-valued extensionality axiom/builtin consistent with `formal/lean/` and `lean_export.rs`).
- Sync to `formal/lean/GlamKernel/` and `glam-verify/src/lean_export.rs`.

### Phase T4 — Partial Evaluation / Staging & Constant Statics (Paired with `ErasedIr`)
- Allow assembly-time specialization of static GADT ASTs (`(:static e)`) and lifting of constant tables/blobs/structs into immutable read-only static pools (`Ir::StaticRef` / `.rodata` / `NodeKind::Blob`) so verified DSL compilers generate unboxed code and never rebuild or copy static data on the stack.

### Phase T5 — Stressors 11 & 12
- **Stressor 11 (`gadt_compiler_stress`):** A single GADT typed math/expression DSL in `stdlib/` that is (1) interpreted directly in `glam`, (2) partially evaluated/specialized over static ASTs + constant static lookup tables, and (3) compiled to verified RV64I/x86-64 machine code with semantic equivalence + Hoare proofs and killed law mutants.
- **Stressor 12 (`quotient_crdt_stress`):** Quotiented CRDTs (`GCounter`, `PNCounter`, `ORSet` / `LWWMap`) using `Prop` Quotients to statically enforce that every observer respects CRDT equivalence under arbitrary merge reordering and duplication.

---

## 3. Guardrails & Exit Criteria
- `glam-kernel` stays clean, readable, and within its explicit TCB budget (offsetting ~300 LOC of indexed inductives + Quotients by trimming non-typing-rule weight such as `replace_inductive_group` or future arena consolidation).
- All 3 engines (`glam-kernel::whnf`, `glam-eval`, `lean_export` verified live with `lean` 4.37.1) agree on indexed GADTs, `Acc`, and `Quot.lift` reduction.
- `formal/lean/` passes `lake build` with `0 sorryAx` and `0` unexpected axioms.
- Stressors 11 & 12 run under the optimized stress profile and pass with zero skipped assertions.
