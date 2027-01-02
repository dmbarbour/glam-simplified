# Plan: Deterministic Concurrency Testing, Interleaving Fuzzing & Formal Non-Interference

- **Date:** 2027-01-02
- **Status:** Completed & Retired (Phases C1–C5 delivered; lasting invariants extracted to [`docs/BootstrapAndGuardrails.md`](../BootstrapAndGuardrails.md) §2.D and [`docs/Roadmap.md`](../Roadmap.md))
- **Target Crates:** `glam-eval`, `glam-obj` (`autopar`), `glam-verify` (`search`, `mutate`), `glam-db` (`vcs`, `backend`), `glam-cli` (`http_server`), `formal/lean/`
- **Core Constraints:** `#![forbid(unsafe_code)]`, **`0` new `glam-kernel` LOC**, **`0` third-party dependencies in default builds** of the 5 core crates (`shuttle`/`loom` strictly optional behind `--features shuttle` / `--features loom` dev-test targets), warm `fast_gate_s <= 15.0 s` (heavy interleaving sweeps live in cone-gated stress targets).

### Delivered Red-Green Catches & Outcomes
- **Phase C1 (Zero-Dep Adversarial Schedules & `autopar` Fuzzer):** Added `#[cfg(test)]` `SchedulePolicy` (`ChunkSplitMode`, `BranchOrderMode`, `yield_skew`) across `ParPair`/`ParPairLin`, `ParState`, `parallel_tabulate`/`map`/`reduce`/`scan`, `par_emit`, and `parallel_argmin_search`, plus exhaustive `4!` `ParState` permutations, non-commutative affine monoid scan/reduce matrix, nested fork slot saturation, step-budget cliffs, concurrent `LazyArtifact` races + panic recovery, and a 30-seed randomized `autopar` soundness differential fuzzer.
- **Phase C2 (Zero-Dep Deterministic Rendezvous Barriers):** Added `#[cfg(test)]` OCC hooks (`OccHookPoint`) in `glam-db/src/vcs.rs` and atomic CAS blob rename hooks in `glam-db/src/backend.rs` forcing FF→Tier1, FF→Tier2 (`:unfold`), FF→Tier3 conflict, Tier1→Tier1 double-retry cascade, and 4-thread >64 KiB identical-blob rename races without `thread::sleep`; added barrier handshakes for `glam-verify::mutate` cancel/panic races and `glam-cli::http_server` `ConnGuard` saturation — upgrading `try_acquire_conn` from `fetch_add`/`fetch_sub` overshoot to lock-free `AtomicUsize::try_update` (fixing a real transient overshoot window).
- **Phase C3 (Feature-Gated `shuttle` 0.9.12 PCT Suite):** Added zero-overhead `sync.rs` shims in `glam-eval` and `glam-verify` (0 default deps; safe `OnceLock` wrapper under `shuttle`/`loom`), registered 4 cone-gated PCT depth-3 stress targets (`shuttle_concurrency_stress`, `shuttle_search_stress`) plus a deterministic `shuttle::replay` harness.
- **Phase C4 (Feature-Gated `loom` 0.7.3 Exhaustive DPOR):** Registered 4 cone-gated `loom` DPOR stress targets (`loom_sync_stress`) exhaustively verifying `LazyArtifact` / `BlobRope::lazy`, `MultiThreadSlotGuard`, `ArenaTracker`, and `ObjectEvaluator`'s 4-`RwLock` hierarchy. **`loom` caught a real concurrent mid-flight snapshot invariant violation in `ArenaTracker::snapshot()` (`current_live = 8 > peak_live = 3`)**, fixed red-green via `Acquire` clamping (`peak.max(cur)`) plus `AcqRel`/`Release` ordering on `MultiThreadSlotGuard`.
- **Phase C5 (Lean 4.37.1 Formal Non-Interference):** Proved 9 zero-dependency (`0 sorryAx`, `--trust=0`) theorems in `formal/lean/GlamKernel/AutoPar.lean` covering §2.6 `IndexAtom`/`IndexSet` range & stride `gcd` disjointness, `FieldAccess` symmetry, `ArrayDisjointMerge` soundness & commutativity, `ConfluentAccum` monoid non-interference (0 axioms), recursive `ShapeTrie` placeholder-projected non-interference (`Value::Erased` + `ConfluentSeed`), and `k`-way `ParState` wave swap/reversal invariance (`23/23` Lake jobs).

---

## 1. Motivation & Complete Inventory of Existing Multithreaded Surfaces

Straight `1T == 4T` tests provide weak assurance: OS thread schedulers routinely finish workers in the same order on a quiet machine, masking join-order dependencies, chunk-boundary bugs, lock-order inversions, and OCC race windows—and when a bug *does* occur, a bare OS-threaded test cannot reliably force the failing schedule for red-green regression testing.

Because all 8 crates enforce `#![forbid(unsafe_code)]`, **Miri** is low-ROI here (its primary strength is `unsafe` UB/data races, it is 50–200× slower, and it cannot execute SQLite or CaDiCaL FFI). Instead, `glam`'s real concurrency risks are **logical races, non-deterministic ordering/budget cliffs, lock-hierarchy deadlocks, compiler soundness bugs in `autopar`, and multi-process OCC windows**.

### Full Workspace Concurrency Inventory (Pre-Existing & Recent)

| Crate / Module | Concurrency Primitives | Existing Tests | Current Blind Spots |
|---|---|---|---|
| **`glam-eval/src/eval.rs`** | `ObjectEvaluator`: 4 `RwLock`s (`base_env`, `compiled`, `memo`, `layer_memo`), `steps: AtomicUsize`, `active_par_threads: AtomicUsize` (`try_update`), `thread::scope` in `ParPair`/`ParPairLin`, `ParState`, `parallel_tabulate`, `parallel_map`, `parallel_reduce`, `parallel_scan` (Blelloch 2-pass) | `staged_evaluator_..._parallel_scan`, `track6_grammar_differential_whnf_vs_eval_1t_4t_and_threshold_matrix`, `audit_r2_s3`, `audit_r3_s3`, Stressors 7, 10, 12, 13, 14 | Even `n.div_ceil(w)` chunks only (never skewed splits); OS usually completes branches in ascending order; concurrent lazy compilation + memo races untested; step-budget cliff (`max_steps ± 1`) under parallel workers untested; nested fork slot exhaustion untested |
| **`glam-eval/src/builder.rs` & `algebra.rs`** | `par_emit` (`thread::scope`), `reduce_balanced`, `WriteOncePool`, `ArgMin` | `parallel_emission_is_bit_identical_between_1_core_and_4_cores`, `argmin_parallel_reduction_is_deterministic_join_semilattice`, `audit_r4_s3` | Fixed even chunks; no randomized chunk-partition or permutation fuzzing over `reduce_balanced` / `par_emit` |
| **`glam-eval/src/artifact.rs`** | `LazyArtifactInner` (`OnceLock<Result<Artifact, String>>` + `Mutex<Option<LazyThunk>>`), `BlobRope` (`Arc<OnceLock<Arc<[u8]>>>`) | `lazy_dir_and_blob_rope_only_evaluate_demanded_slice` (**single-threaded!**) | Zero concurrent `try_get` / `open_path` tests; no panic-during-init recovery test under concurrent waiters; no lock-order / nested-lazy-force deadlock test |
| **`glam-eval/src/arena.rs`** | `ArenaTracker`: 7 `AtomicUsize`s (`Relaxed` `fetch_add`/`fetch_max`/`try_update`) | `audit_r2_s3` (`1T == 4T` snapshot check) | Concurrent `alloc_symbolic` vs. `rewind` / `ping_pong_swap` interleavings never systematically explored |
| **`glam-obj/src/autopar.rs`** | Static `FieldTrie`, `ConfluentAccum`, §2.6 `ArrayIndexed` (`Range`/`Stride`), DAG rewriter | Unit tests + Stressor 14 (`stdlib/autopar_stress.glam`) | Hand-written programs only — no randomized differential fuzzer testing arbitrary nested structs, mixed footprints, refactorings, and near-miss conflicts against sequential eval |
| **`glam-verify/src/search.rs`** | `parallel_argmin_search`: `AtomicUsize` work-stealing across `thread::scope` | `glam-solver/src/lib.rs` (`1T == 4T` ArgMin) | Work-stealing order under arbitrary thread preemption & multi-winner tie-breaking never forced adversarially |
| **`glam-verify/src/mutate.rs`** | `run_mutants`: `thread::spawn`, `mpsc::channel`, `AtomicBool` cancel, `thread::sleep(1ms)` grace loop | `glam-verify/src/lib.rs` (4 tests using `thread::sleep(2..80ms)`) | Timing-dependent `sleep` tests; cancellation-vs-completion race window never deterministically forced |
| **`glam-db/src/{vcs,backend}.rs`** | SQLite WAL multi-connection OCC (`land_draft` 3-tier CAS), `create_project`, CAS tmpfile atomic rename (`TMP_SEQ`) | `concurrent_multi_connection_wal_agents_...` (6 threads + `sleep(2ms)`), `R12-S5-L2` (`Barrier::new(4)`) | Only `create_project` uses a `Barrier`; `land_draft` Tier-1 / Tier-2 / Tier-3 OCC collision windows rely on lucky OS timing rather than forced rendezvous |
| **`glam-cli/src/{http_client,http_server}.rs` & `multi_process_cli.rs`** | 8-way parallel wave pull (`thread::scope`), `ConnGuard` (`AtomicUsize` `AcqRel`), 5 concurrent OS `glam` processes | `multi_process_wal_concurrent_agents_...`, HTTP server tests (`sleep(40ms)`) | `ConnGuard` cap-boundary rejection race and concurrent pull-wave partial failure ordering rely on wall-clock timing |

---

## 2. Five-Layer Deterministic Architecture (Red-Green First)

Every layer below produces an **explicit, replayable failure artifact** so any concurrency bug discovered immediately becomes a fast, 100%-reproducible red-green regression test:

1. **Zero-Dep Adversarial Execution-Order & Differential Fuzzing (`glam-eval`, `glam-obj`, `glam-verify`):**
   - Replay artifact: integer PRNG `seed: u64` + explicit branch permutation / chunk-split vector.
2. **Zero-Dep Deterministic Rendezvous Barriers / Failpoints (`glam-db`, `glam-verify`, `glam-cli`):**
   - Replay artifact: declarative barrier script forcing the exact race window (e.g., Agent B commits strictly between Agent A's base read and CAS write) with zero `thread::sleep` flakiness.
3. **`shuttle` PCT Controlled Scheduler (`--features shuttle` stress target):**
   - Replay artifact: compact base64 schedule seed (`shuttle::replay(test, "<seed>")`) replaying the exact thread interleaving across full `ObjectEvaluator` / `ParState` / `LazyArtifact` / `ArgMin` runs in milliseconds.
4. **`loom` Exhaustive DPOR Model Checking (`--features loom` stress target):**
   - Replay artifact: minimal exhaustive counterexample trace for small bounded sync primitives (`LazyArtifact`, `acquire_worker_slots`, `ArenaTracker`, `ObjectEvaluator` lock hierarchy).
5. **Formal Metatheory (`formal/lean/Glam/AutoPar.lean`, `--trust=0`):**
   - Proves the *logic* of `autopar` (`FieldTrie` independence, `Value::Erased` placeholder projection, `ConfluentAccum` monoid join, and §2.6 `ArrayDisjointMerge`) once for *all* programs and schedules.

---

## 3. Implementation Phases

### Phase C1 — Zero-Dep Adversarial Schedule Harness & `autopar` Differential Fuzzer
**Files:** `crates/glam-eval/src/{eval,builder,lib}.rs`, `crates/glam-verify/src/search.rs`

1. **Test-only `SchedulePolicy` hook (`#[cfg(test)]`, zero production overhead):**
   - Add deterministic adversarial execution modes for `ParPair`/`ParPairLin`, `ParState`, `parallel_tabulate`, `parallel_map`, `parallel_reduce`, `parallel_scan`, `par_emit`, and `parallel_argmin_search`:
     - **Branch order:** `Forward`, `Reverse`, `ExplicitPerm(Vec<usize>)` (exhaustive `k!` for `k <= 4`!), and `SeededShuffle(u64)`.
     - **Chunk partitions:** `Even`, `SkewedHead1` (`[1, n-1]`), `SkewedTail1` (`[n-1, 1]`), `SkewedSingles` (`[1, 1, ..., rest]`), `PrimeChunks`, and boundary matrix `n ∈ {0, 1, 2, 3, w-1, w, w+1}`.
     - **Slot saturation & budget cliffs:** force nested forks (`ParState` inside `parallel_tabulate` and `par_pair` inside `ParState`) at `threads ∈ {1, 2, 3, 4, 8}`, and probe `max_steps ∈ {exact-1, exact, exact+1}` verifying clean `StepBudgetExhausted` without panics or corrupted memo entries.
2. **Retroactively harden pre-existing multithread tests:**
   - Upgrade `parallel_emission_is_bit_identical_between_1_core_and_4_cores`, `argmin_parallel_reduction_is_deterministic_join_semilattice`, `staged_evaluator_..._parallel_scan`, `track6_grammar_differential_...`, and `parallel_argmin_search` to assert bit-identity across the full adversarial split/permutation matrix.
3. **Seeded `autopar` Soundness Differential Fuzzer:**
   - Generate randomized flat & nested struct/array programs (mixing `ReadOnly`, `ExclusiveWrite`, `ConfluentWrite` [both operand orders], `ArrayIndexed` ranges & strides, interleaved pure `Let`s, `If`/`Match`, `prior` overrides, and deliberate near-miss conflict mutations like `sum_merge(s, s)` or `R1 ∩ W2 != ∅`).
   - Assert `eval_seq == eval_autopar(perm)` across all branch permutations and verify `inferred_forks` invariance across automated refactorings (extract/inline helper, flat↔nested struct). Print failing `seed` for instant red-green unit test capture.

### Phase C2 — Deterministic Rendezvous Barriers for `glam-db` OCC, `glam-verify::mutate`, & `glam-cli`
**Files:** `crates/glam-db/src/{vcs,backend,lib}.rs`, `crates/glam-verify/src/{mutate,lib}.rs`, `crates/glam-cli/src/http_server.rs`

1. **`glam-db` `#[cfg(test)]` OCC Failpoint Hooks (`LandHook`):**
   - Insert zero-cost `#[cfg(test)]` hook points inside `land_draft` (immediately after reading `target_head` and immediately before atomic CAS update) and inside `backend.rs` CAS blob staging.
   - Add deterministic barrier tests (zero `thread::sleep`!) that **force** every OCC race window on 100% of runs:
     - **Forced Tier-1 race:** Agent B lands a disjoint slot strictly between Agent A's initial read and CAS attempt → verify Agent A deterministically retries and lands via `Tier1Commuted` with zero lost updates.
     - **Forced Tier-2 race:** Agent B lands an `InterfaceHash`-changing edit strictly inside Agent A's window → verify Agent A deterministically re-checks and lands via `Tier2Rebased` (or rejects cleanly if invalidated).
     - **Forced Tier-3 conflict race:** Agent B modifies the *same* slot strictly inside Agent A's window → verify Agent A deterministically returns `Tier3Conflict` while preserving both drafts intact.
     - **Forced CAS identical-blob race:** Two writers stage the same content-addressed envelope concurrently and hit atomic rename simultaneously → verify both succeed without corrupting the file.
2. **Harden `glam-verify::mutate` & `glam-cli::http_server` timing tests:**
   - Replace timing-sensitive `thread::sleep` races with deterministic `Barrier` / channel handshakes testing cooperative cancel-vs-finish in `run_mutants` and exact `MAX_CONCURRENT_CONNS` boundary saturation + `ConnGuard` drop restoration in `http_server.rs`.

### Phase C3 — `shuttle` PCT Controlled Concurrency Testing (`--features shuttle`)
**Files:** `crates/glam-eval/src/sync.rs` (new ~30-line shim), `crates/glam-eval/Cargo.toml`, `crates/glam-eval/tests/shuttle_concurrency_stress.rs`, `crates/glam-verify/src/sync.rs`, `guardrails.toml`

1. **Zero-impact `sync.rs` shim:**
   - Re-export `Arc`, `Mutex`, `RwLock`, `OnceLock` (or `shuttle`-compatible once cell wrapper), `AtomicUsize`, `AtomicBool`, `Ordering`, `thread::spawn`, and `thread::scope` from `std` by default, switching to `shuttle::sync` / `shuttle::thread` only under `--features shuttle`.
   - Keep `shuttle` strictly an optional dependency behind `features = ["shuttle"]` so default builds of `glam-eval` and `glam-verify` remain **100% zero third-party deps** and `core_binary_bytes` is unchanged.
2. **PCT Randomized Scheduler Stress Suite (`PctScheduler::new(depth = 3, iterations = 200)`):**
   - Concurrent `LazyArtifact::try_get` + `BlobRope` materialization + error caching + nested lazy evaluation.
   - Concurrent `ObjectEvaluator` shared slot compilation + `memo` / `layer_memo` / `base_env` lock-order fuzzing across `ParPair`, `ParState`, `parallel_scan`, and `parallel_reduce`.
   - Concurrent `ArenaTracker` `alloc_symbolic` / `rewind` / `ping_pong_swap` invariants (`current_live <= peak_live`, zero underflow, exact post-join reclamation).
   - `parallel_argmin_search` work-stealing `AtomicUsize` under adversarial thread preemption.
3. **Red-Green Replay Harness:**
   - Include a dedicated `shuttle_regressions` test module where any future bug's printed base64 schedule seed is pinned via `shuttle::replay(..., "<seed>")` for permanent deterministic regression checking.
   - Register in `guardrails.toml` as a cone-gated stress target (`features = ["shuttle"]`, or invoked from `scripts/run_tests.py` when `glam-eval/src` or `glam-verify/src` changes).

### Phase C4 — `loom` Exhaustive DPOR for Core Sync Primitives (`--features loom`)
**Files:** `crates/glam-eval/src/sync.rs`, `crates/glam-eval/Cargo.toml`, `crates/glam-eval/tests/loom_sync_stress.rs`

- Reuse the same `sync.rs` shim under `--features loom` to exhaustively model-check every interleaving and weak-memory ordering (2–3 threads, bounded ops) of:
  1. `LazyArtifactInner` concurrent `try_get` + single-execution guarantee + panic-unwind recovery,
  2. `MultiThreadSlotGuard` / `acquire_worker_slots` (`AtomicUsize::try_update` cap never exceeded, always returns to `0` on drop/panic),
  3. `ArenaTracker` concurrent `alloc_symbolic` / `rewind` / `ping_pong_swap` (verify whether `Relaxed` ordering on `peak_live`/`current_live` has any observable invariant violation vs. `AcqRel`),
  4. `ObjectEvaluator`'s 4-`RwLock` lock acquisition discipline (proving deadlock freedom under concurrent compilation + memoization).

### Phase C5 — Lean 4 Formal Non-Interference & Join Soundness (`formal/lean/Glam/AutoPar.lean`)
**Files:** `formal/lean/Glam/AutoPar.lean`, `formal/lean/Glam.lean`

- Self-contained zero-dependency Lean 4.37.1 proof (`lake build`, `--trust=0`, `0 sorryAx`) modeling:
  1. Finite-height `FieldAccess` / `FieldTrie` independence (`Untouched`, `ReadOnly`, `ConfluentWrite`, `ArrayIndexed`, `ExclusiveWrite`),
  2. **Placeholder-Projected Non-Interference Theorem:** for any two state transforms `f, g` respecting independent `FieldTrie`s (and any commutative monoid `(empty, merge)` satisfying `id_left`, `id_right`, `assoc`, `comm`), `g (f s) = stitch (f (proj_a s)) (g (proj_b s))` even with `Erased` in untouched slots and `empty` in branch B's confluent slots,
  3. **Disjoint Array Patch Theorem (§2.6):** when `W1 ∩ W2 = ∅`, `W1 ∩ R2 = ∅`, and `R1 ∩ W2 = ∅`, `patch(f(a), g(a), W2) = g(f(a))`.

---

## 4. Guardrails, Execution Order & Revisit Triggers

- **Recommended Execution Order:** `C1` → `C2` → `C3` → `C4` → `C5` (C1 and C2 require zero external crates and immediately harden every existing multithreaded test across `glam-eval`, `glam-obj`, `glam-verify`, `glam-db`, and `glam-cli`; C3/C4 add controlled scheduler fuzzing and exhaustive DPOR behind feature flags; C5 locks in mathematical soundness of `autopar` in Lean).
- **Guardrail Compliance:**
  - `0` new `glam-kernel` LOC; `#![forbid(unsafe_code)]`; `0` default third-party deps in the 5 core crates.
  - Fast gate remains `<= 15 s` warm (short C1/C2 barrier & permutation checks run in fast gate; high-iteration fuzz, `shuttle`, and `loom` targets run in cone-gated stress targets).
- **Revisit Trigger:** Only add nightly ThreadSanitizer (`-Z sanitizer=thread`) to CI if we later introduce `unsafe` FFI concurrency in `glam-solver` or a native JIT/GPU runtime in Phase 6.
