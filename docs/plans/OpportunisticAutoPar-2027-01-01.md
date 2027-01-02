# Plan: Static Opportunistic Auto-Parallelism over `ErasedIr` (Refactoring-Robust Footprint & Cost Summaries)

- **Date:** 2027-01-01 *(completed 2027-01-02)*
- **Status:** Completed (Phases P1–P3) & Retired to [`docs/FoundationAndEffects.md`](../FoundationAndEffects.md)
- **Target Crates:** `glam-obj` (`ir.rs`, `autopar.rs`), `glam-eval` (`eval.rs`), `glam-cli` (`commands.rs`, `tests/autopar_stress.rs`)
- **Kernel Impact:** **`0` new kernel LOC** (`kernel_loc = 6013` unchanged).

---

## 1. Motivation & Scope

Explicit parallel combinators (`:par_pair`, `:par_pair_lin`, `:split-state`, `:array_*`) work well when a caller locally knows the concrete state layout and disjointness of sub-tasks. However, with late-bound OOP effect APIs and mixins (`emit_api` → `audited_emit_api`), a caller writing sequential `:state` steps often does *not* locally know which abstract state cells each effect (or a downstream mixin override) touches.

This plan adds **static opportunistic parallelism** over `ErasedIr` that:
1. Preserves exact sequential logical semantics (bit-identical `1T == NT`),
2. Uses compositional work-size heuristics so trivial steps stay sequential and coarse steps parallelize automatically, and
3. Is **robust to refactoring** (helper extraction/inlining, OOP `prior` layering, struct flattening/nesting, `:state` ↔ `:seq` ↔ `:let` ↔ `:focus`/`:zoom` rewrites, and `ConfluentAccum` operand reordering never silently degrade inferred parallelism).

Out of scope here: full runtime speculative conflict tracking (STM / Phase 7 transaction-loop experiments). As a **middle tier** between pure field-path tries and runtime STM, dynamic array indexing can still parallelize statically whenever disjoint index ranges or strides are statically proven (see §2.6).

---

## 2. Five Pillars for Refactoring Robustness

1. **Core `ErasedIr` Operation (Surface-Agnostic):**
   - Run strictly after Phase 5/6 lowering on `IrArena` (`Let` / `Match` / `Borrow` / `Ctor` / `If` / `App`), where `:state`, `:seq`, `:let`, `:focus`, and `:zoom` are already normalized to the same IR.
   - Join branch summaries across `If` and `Match` (`L ⊔ R`).
   - Run *after* Phase T4 `specialize_ir` when available so static GADT/config branches are already folded away before footprint inference.

2. **Bottom-Up Interprocedural Footprint & Cost Summaries (Closed Call Graph):**
   - Because `glam` has no first-class functions and C3 OOP mixins linearize statically before `ErasedIr`, the call graph is statically closed.
   - **Footprint lattice (height 4):**
     `Untouched < ReadOnly < ConfluentWrite(op, empty) < ExclusiveWrite`
   - **Compositional cost lattice:**
     `Tiny(nodes) < Loop(bound_or_dynamic) < Par`
   - Compute both summaries bottom-up across slots and `prior` layers (bounded fixed-point iteration over `Rec`, converging rapidly due to finite height 4). Extracting a helper, inlining it, or wrapping it in `prior` mixins preserves both summaries identically.

3. **Bounded-Depth Path-Tree (Trie) Footprints:**
   - Represent per-parameter state access as a field-index trie (depth cap 4–6, widening deeper paths to `ExclusiveWrite`) rather than flat top-level field indices.
   - Restructuring `{ a, b, c }` ↔ `{ io: { a, b }, c }` yields the exact same disjointness graph (`io.a` and `io.b` stay disjoint).

4. **Proven `ConfluentAccum` Metadata (No Ad-Hoc Syntax Guessing):**
   - Carry lightweight `ConfluentOpInfo { op_slot, empty_slot }` metadata into `ErasedIr` for operations backed by a kernel-checked `effects.ConfluentAccum` trait instance (proven `assoc`, `comm`, `id_left`, `id_right`).
   - Any step whose only update to path `p` combines `p` with `p`-independent delta expressions via `op` (in either operand order, including nested chains or helper calls) summarizes to `ConfluentWrite(p, op, empty)`.
   - Consecutive `ConfluentWrite(p, op, empty)` steps commute and parallelize; any subsequent `ReadOnly(p)` or `ExclusiveWrite(p)` acts as a natural join barrier.

5. **Placeholder-Projected Execution & Field-Wise Join (No Mandatory Cloning/Inlining):**
   - Two independent steps `f(!st)` and `g(!st)` taking the full state record `S` do not need to be inlined or rewritten into custom sub-row signatures:
     - Because `Untouched(p)` statically proves `f` only forwards path `p` verbatim into its output `Ctor`, `f` executes on a projected `S` with `Value::Erased` in its `Untouched` slots (zero `Arc` sharing of `g`'s linear/unique fields!) and `empty` in `ConfluentWrite` slots (for non-first parallel branches).
     - On join, a deterministic field-wise stitch constructs the merged `S`: taking each worker's `ExclusiveWrite` paths, combining `ConfluentWrite` paths via deterministic left-to-right `op(...)`, and preserving original outer values for `ReadOnly`/`Untouched` paths.
   - Steps containing `SeqReversible`, `:try-alt` fallibles, or potentially trapping `IntExact` ops act as conservative serialization barriers unless confined to parallel-safe cells.

6. **Intermediate Tier — Statically Proven Disjoint Dynamic Index Ranges & Strides:**
   - Between static struct field-path tries and full runtime STM sits **affine/index-set disjointness** over a single `Array` (or packed `FlatSlab`) cell:
     - **Disjoint sub-ranges:** e.g. worker 1 writes `[lo1, hi1)` and worker 2 writes `[lo2, hi2)` with a statically discharged proof `hi1 <= lo2` (or `hi2 <= lo1`).
     - **Disjoint strides / residue classes:** e.g. even indices `2*k` vs. odd indices `2*k + 1` (or general `s*k + r1` vs. `s*k + r2` with `r1 != r2 mod s`, useful for red-black Gauss-Seidel, FFT butterflies, and SIMD lane passes).
   - Disjointness obligations can be discharged via `Prop` witnesses or existing `glam-verify` `QF_ABV` checks (`0` new kernel LOC), enabling safe parallel in-place slab/array writes without full runtime read/write-set tracking.

---

## 3. Heuristics & Regression Observability

- **Fork Threshold:** Only emit a parallel DAG node when at least two independent ready subgraphs meet the compositional cost threshold (e.g., `Cost::Loop` or `Cost::Tiny(nodes >= threshold)` — configurable alongside `EvalConfig::par_threshold`).
- **Diagnostics (`AutoParStats`):** Record `inferred_forks`, `skipped_below_cost_threshold`, and per-barrier conflict reasons (e.g. `serialized on ExclusiveWrite(left_buf)` vs. `parallelized via ConfluentWrite(stats)`), inspectable from tests and CLI so refactoring never silently destroys expected parallelism.

---

## 4. Implementation Phases (Completed)

### Phase P1 — Interprocedural Footprint Trie & Cost Summary Pass (`glam-obj::autopar`) — **COMPLETED**
- Implemented `extract_confluent_ops` (structurally validating all 4 `ConfluentAccum` law contracts over `merge`/`empty` aliases), `compile_cone_layers_to_ir` (compiling reachable call graphs including OOP `prior` layers), and bounded-height monotonic fixed-point `compute_interprocedural_summaries` computing `FieldTrie` (`Untouched < ReadOnly < ConfluentWrite | ArrayIndexed < ExclusiveWrite`, depth cap `5`) and `IrCost` (`Tiny < Loop < Par`).
- Implemented §2.6 wrap-free disjoint array index tracking (`IndexAccess::Range` for constant & `IntExact`-proven symbolic `[0, mid)` vs `[mid, n)` splits, and `IndexAccess::Stride` for wrap-invariant power-of-two residue classes `2*k` vs `2*k + 1`).

### Phase P2 — Confluent-Aware DAG Scheduler & Placeholder-Projected `ParState` Runtime (`glam-obj`, `glam-eval`, `glam-cli`) — **COMPLETED**
- Added compact `IrNode::ParState { plan: u32 }` backed by `IrArena::par_plans` (`IrParPlan`, `IrParBranch`, `ProjPlan`, `JoinPlan`, `ArrayPatchSpec`, `SymBound`).
- Implemented whole-cone `autopar_ir_program` / `compile_and_autopar_slot` hoisting pure barrier-free `Let`s, scheduling mutually independent waves above the compositional cost threshold, and emitting inspectable `AutoParStats` + `ConflictRecord`s.
- Implemented zero-copy destructive placeholder projection (`project_all_branches` moving exclusive linear/unique fields with `Arc::strong_count == 1`), `std::thread::scope` execution, deterministic field-wise stitching (`KeepInput`, `TakeBranch`, `ConfluentFold`, `ArrayDisjointMerge` with fast `FlatSlab` byte-slice copies, `StitchCtor`), `ObjectEvaluator::eval_slot_autopar`, and `glam query autopar <slot> [<ref>] [--threshold N] [--json]`.

### Phase P3 — Refactoring-Invariance Stress Test (`stdlib/autopar_stress.glam`) — **COMPLETED**
- Authored Stressor 14 (`stdlib/autopar_stress.glam` + `crates/glam-cli/tests/autopar_stress.rs`, registered in `guardrails.toml`) over real `stdlib/effects.glam` (`BufState`, `Obligation`, `Prop`-quotiented `StatsBagQ`/`StatsBagConfluent`).
- Verified bit-exact `1T == 4T == sequential` outputs and identical 4-way `inferred_forks = 1, parallelized_branches = 4` across flat `:state`, interleaved `:let`, inlined bodies, nested `IoBuffers` struct, and confluent `prior` `audited_api` mixin (opposite operand orders), plus disjoint `[0, 64)`/`[64, 128)`, symbolic `[0, mid)`/`[mid, 64)`, negative-control conflict mixins & stencils, and `glam query autopar --json`.

---

## 5. Exit Criteria & Revisit Triggers
- `0` new `glam-kernel` LOC; `100%` `#![forbid(unsafe_code)]`; bit-identical `1T == 4T` results across all tests.
- Every refactoring-invariance test preserves exact `inferred_forks` count without manual `:split-state` annotations.
- **Revisit trigger:** Only consider dynamic runtime conflict tracking if real workloads frequently bottleneck on data-dependent array/map indexing that cannot be expressed via bulk `array_*` or struct partitioning.
