# Plan: Pragmatic Type-Theory Expressiveness (GADTs, `Prop` Quotients, Well-Founded Recursion & Staging)

- **Date:** 2027-01-01
- **Status:** Completed (Phases T1–T5 delivered & verified)
- **Target Crates:** `glam-kernel`, `formal/lean/`, `glam-obj`, `glam-eval`, `glam-verify`, `stdlib/`
- **Depends On:** Stratified Sorts (`caff4e7`), Canonical Record Desugaring (`de79269`), Pre-Phase-5 Audit R1–R20 (`5f5955f`), Post-Check `ErasedIr` (`eae7764`)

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

---

## 4. Completion Summary (2027-01-02)

- **Phase T1 (`glam-kernel`, `glam-obj`, `formal/lean/`):** Kernel-native indexed inductives (GADTs), dependent `:match` with `:motive`, sound constructor-discriminant absurd-branch elimination (`indices_disjoint` + 0-arm linear discharge), CIC subsingleton `allows_large_elim`, and Lean 4.37.1 metatheory sync (`0 sorryAx`).
- **Phase T2 (`stdlib/wf.glam`):** Well-founded recursion (`Acc`, `wf_fix`, `nat_lt_wf`, `le_trans`, `div2_lt`, `log2_nat`) implemented purely in `stdlib/` with `0` new kernel primitives and 100% static `Prop` erasure in `ErasedIr`.
- **Phase T3 (`glam-kernel`, `glam-obj`, `glam-verify`, `formal/lean/`):** Lean-style `Prop` Quotients (`:Quot`, `:quot.mk`, `:quot.lift` with `O(1)` head reduction, `:quot.ind`, `:quot.sound`) + `:funext`/`:funext-zero`, forbidding substructural domains and exporting cleanly to Lean 4.37.1.
- **Phase T4 (`glam-obj::ir`, `glam-eval` — `0` kernel LOC):** Fuel-bounded assembly-time partial evaluation & GADT specialization (`specialize_ir`, `compile_and_specialize_slot`, `SpecializeStats`) over flat `IrArena` using de Bruijn levels + `PrimOp::eval_const` constant folding + algebraic identities + static `IrStatic` lookup-table folding + CBV/linearity-preserving `Let`-binding with `shift_ir_vars`; paired with `ObjectEvaluator::{eval_ir_unit, eval_ir_apply, eval_slot_apply}`.
- **Phase T5 — Stressor 11 (`stdlib/gadt_compiler_stress.glam`, `crates/glam-cli/tests/gadt_compiler_stress.rs`):** Single GADT `Ast : (~t : AstTy) -> Type 0` interpreted directly (`eval_ast`), specialized via Phase T4 (`run_poly`, `run_poly_staged`, `run_arith` → `0` `Match`/`Rec`/`Ctor`/`StaticRef(Ctor)`/`Slot`, bit-identical across inputs, `>3x` step reduction), and compiled via linear `Rv64Cursor` to real Linux RV64I ELF64 binaries verified symbolically across all $2^{128}$ 64-bit `(a0, a1)` inputs via `glam verify` (LRAT), 4/4 killed compiler law mutants via `glam mutate`, `readelf -h -l`, and live `/usr/bin/qemu-riscv64` execution across both `poly_ast` branches and `arith_ast`.
- **Phase T5 — Stressor 12 (`stdlib/quotient_crdt_stress.glam`, `crates/glam-cli/tests/quotient_crdt_stress.rs`):** Quotiented CRDTs (`PNCounterQ` full Abelian group with kernel-checked `comm`/`assoc`/`zero_left`/`add_neg_cancel`/`rep_collapse`, `GCounterQ`, 3-replica `MetricBagQ`, and bitwise tombstone-compacting `TwoPSetQ`), `0` `Builtin(Quot*)` nodes in `ErasedIr`, `1T == 4T` parallel 2,048-element `array_reduce`, 5 statically rejected representation-leak/linear-quotient negative controls, and Lean 4.37.1 export verification.
