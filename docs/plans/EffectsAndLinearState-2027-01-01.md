# Plan: Composable Effects, Aggregate Linear Stack State, Backtracking & Parallelism

- **Date:** 2027-01-01
- **Status:** Completed (Phases E1–E3 delivered & verified)
- **Target Crates:** `glam-kernel` (`+2` LOC enum entry `BuiltinId::ParPairLin = 29`; `0` typing-rule LOC), `glam-obj` (sub-row lenses & `:state` sugar), `glam-eval` (`:par_pair_lin` & pruned worker env snapshots), `stdlib/` (`effects.glam`, `effects_state_stress.glam`), `docs/FoundationAndEffects.md`
- **Kernel Impact:** **`0` new typing-rule LOC** (`+2` enum lines for `BuiltinId::ParPairLin` mirroring `ForRangeLin`; builds entirely on existing QTT `{0, 1, ω}`, `:linear`/`:unique`, `&T` borrows, canonical desugared records, second-class trait bundles, `:try-alt`/`:speculate`, and `Prop` Quotients).

---

## 1. Problem Statement

`glam` avoids first-class functions (only callers pass second-class functions/bundles down to callees—matching `glas`), and uses open C3 mixin objects + second-class trait bundles (`:using $eff : EffApi`) for OOP-style effect APIs.

What has not yet been pinned down cleanly is **composable stateful effects on the stack under backtracking (`:try-alt` / `:speculate`) and parallelism (`par_*` / `ArgMin`)**:
1. Threading 4–6 separate linear/unique state tokens (`!cursor`, `!labels`, `!fuel`, `!vcs`, `!env`) through nested calls creates heavy tuple boilerplate.
2. When a computation combines stateful effects with speculative backtracking or parallel forks, different state cells have *fundamentally different* rollback/merge laws—and mixing them unsafely must be a **compile-time type error**, not a hidden copy, RC overhead, or race condition.

---

## 2. Architecture: Aggregate Linear State Row + 4-Tier Handler Lattice + OOP Mixins

### A. Aggregate Linear/Unique Stack State (`!st : StateRow`) with Sub-Row Lenses
- Represent composed local state as a single unboxed `:linear`/`:unique` canonical structural record on the stack (e.g., `{ cursor : LinearBuilder, fuel : U64, vcs : ParallelAccum VCSet }`).
- **`glam-obj` Sub-Row Lens & Splitting Elaboration (`0` kernel LOC):**
  - **Zoom / Sub-Row Projection:** A callee requiring `(:state !sub : { cursor : LinearBuilder, fuel : U64 })` can be called directly with a wider caller state `!st : { cursor, fuel, labels, vcs }`. `glam-obj` elaborates the call into destructuring `!st`, passing `{ cursor, fuel }` on the stack, and reassembling `!st` with the untouched `labels`/`vcs` framed around the call (zero heap allocation, zero runtime lens closures!).
  - **Disjoint Parallel Split:** A parallel combinator splits `{ a, b, shared, vcs }` into disjoint owned sub-rows `{ a }` and `{ b }`, read-only borrows `&shared` for both branches, and split/merged confluent handles for `vcs`.
  - **Threading Sugar (`:state` / `:do`):** Inside a block with active state `!st` and effect bundle `$eff`, effectful calls desugar cleanly to explicit linear state threading (`(!st, r) <- eff.op !st args...`), keeping user code direct-style while preserving 100% pure QTT linearity in the kernel.

### B. 4-Tier Algebraic Handler Classification (Backtracking × Parallelism Matrix)
Every state cell / effect handler belongs to one of 4 trait-classified algebraic tiers (defined in `stdlib/effects.glam`, checked statically by second-class trait bounds):

| Tier | Trait / Discipline | Sequential `:try-alt` Backtracking | Parallel Fork / `ArgMin` | Runtime Cost |
|---|---|---|---|---|
| **1. Read-Only** | `&S` borrow / static pool | Shared read-only (zero undo) | Shared read-only (zero lock/copy) | `0` |
| **2a. Speculable (Parallel-Safe)** | `DeltaState` / `OverlayState` over `&S` | Branch-local arena delta `!d`; `O(1)` rewind on `:fail`, `apply` on commit | Branch-local arena delta `!d` per worker; winning delta applied once | `O(\|delta\|)` |
| **2b. Speculable (Seq-Only)** | `ReversibleState` (undo trail) | In-place mutation + stack trail; unwind on `:fail` | **Statically forbidden** (lacks `ParSpeculable` bundle) | `O(\|writes\|)` |
| **3. Confluent** | `ParallelAccum` (`CommutativeMonoid` / Quotiented CRDT) | Branch-local delta discarded on `:fail`, merged on commit | Thread-local accumulators merged deterministically on join | Lock-free |
| **4. Irrevocable Linear** | Raw `:linear` obligation (e.g., `LabelDef`) | Must discharge identically across mutually exclusive branches (or stay outside speculative scope) | Disjoint split only (never duplicated across forks) | `0` |

### C. Extensible OOP Effect Mixins (Independent Utility; Tentative Phase 7 Direction)
Because every effect API is an open C3 prefix-object namespace paired with second-class trait bundles:
- A caller can apply an **OOP mixin** (`:extend` / `:override` with `prior`) to the effect API handed to any subprogram—intercepting state operations (logging, telemetry, instrumentation, policy checks, backend substitution) cleanly without first-class monad closures.
- This has direct standalone utility for compilers, profilers, and instrumented passes today; it also provides a useful building block (though not by itself a complete mechanism) for exploring Phase 7 `glas`-style transaction-loop optimizations later:
  - **Read/write logging mixins** for instrumentation and potential read/write-set capture,
  - **Non-deterministic choice** (`:speculate` / `par_speculate_best` + `ParSpeculable`/`ConfluentAccum` rows) for parallel exploration,
  - **Pluggable CRDT state cells** (`Prop`-quotiented `ConfluentAccum`) for order-independent accumulation.

---

## 3. Implementation Phases

### Phase E1 — `stdlib/effects.glam` Core Algebraic Handler Traits
- Define `ReadState`, `DeltaState`, `OverlayState`, `ReversibleState`, `ConfluentState`, and `EffectRow` combinators in `stdlib/effects.glam` using second-class trait bundles + `Prop` Quotients (for CRDT confluence).
- Write negative-control tests proving that passing a `ReversibleState` (seq-only trail) into parallel `ArgMin` is statically rejected by QTT/trait checking, while `DeltaState` + `ConfluentState` + `&S` compose cleanly.

### Phase E2 — `glam-obj` Sub-Row Lens & `:state` Threading Sugar
- Implement compile-time structural sub-row framing (zoom/split/reassemble over canonical linear records) and `:state` / `:do` threading sugar in `glam-obj/src/{sexpr,infer}.rs`, with lossless S-expr printing and `CheckCache` parity.
- Verify `0` new kernel LOC and `0` heap allocation in `ErasedIr` (scalar/flat fields stay unboxed on stack).

### Phase E3 — Stressor: Stateful Backtracking + Parallel Compiler/Search Pass
- Exercise an OOP-mixin instrumented multi-cell state row (`{ cursor : DeltaState, trail_or_stats : ConfluentState, cfg : &Config, fuel : U64 }`) running both sequential `:try-alt` backtracking and parallel deterministic `ArgMin` (`1T == 4T` bit-exact) with an OOP read/write-set logging mixin wrapped around the subprogram.

---

## 4. Completion Summary (2027-01-02)

- **Disjoint Parallel Fork-Join (`BuiltinId::ParPairLin`):** Added `:par_pair_lin` (`(0 A B : Val(0, LINEAR_UNIQUE)) -> (! A) -> (! B) -> (:sigma (! A) B)`) mirroring `:for_range_lin` (`+2` lines in `glam-kernel/src/term.rs`, `0` typing-rule LOC) plus `ir_free_vars`-pruned worker `Thunk` snapshots in `glam-eval/src/eval.rs`.
- **Compile-Time Sub-Row Lenses & `:state` Sugar (`glam-obj`):**
  - Added typed `ObjTerm::{FocusField, ZoomStruct, SplitState}` (`:focus`, `:zoom`, `:zoom-pair`, `:split-state ... [:borrow f &rf]`) with lossless CAS wire tags `60..64`, `EdgeMap` prefix rewriting, static Phase 5 subset + triple-disjointness validation (`ObjError::InvalidStateLens` / `UnknownField`), and `0`-kernel-LOC lowering to `Match` / `Borrow` / `Let` / `LetPair` / `Ctor`.
  - Added `:state (!st : StateTy) ...` block sugar in `sexpr.rs` supporting `:peek`, `:focus`, `:zoom`, `:split`, `<-` result binding (including `:zoom-pair`), `:let`, and state-only effect steps.
- **Phase E1 (`stdlib/effects.glam`):** Implemented 4-tier trait hierarchy (`effects.{ReadOnly, ParSpeculable, SeqReversible, ConfluentAccum}`), generic `effects.{par_speculate_best, try_reversible, par_accum_2048}`, reusable `Obligation`, `BufState`/`BufDelta` (`BufParSpec`), `TrailState` (`TrailSeqRev`), and `Prop`-quotiented CRDT `StatsBagQ` (`StatsBagConfluent` with kernel-checked `id_left`/`id_right`/`assoc`/`comm`).
- **Phase E3 — Stressor 13 (`stdlib/effects_state_stress.glam`, `crates/glam-cli/tests/effects_state_stress.rs`):** Exercises a 6-field 4-tier `:linear` `PipelineState` through `:state`, `:focus`, `:zoom`, `:zoom-pair`, `:split-state :borrow` + `:par_pair_lin`, OOP `audited_emit_api` mixin instrumentation (`prior`), sequential `:speculate` with bump-arena rewind, parallel `par_speculate_best`, sequential `try_reversible`, 2,048-element parallel `ConfluentAccum` (`1T == 4T` bit-exact), `0` `Builtin(Quot*)` nodes in `ErasedIr`, and **7 static negative controls**.
