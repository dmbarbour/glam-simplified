# `glam` Bootstrap Architecture & Performance Guardrails (Working Plan)

This document defines the low-risk hybrid bootstrap architecture, strict engineering guardrails for iteration speed and footprint, and the Stage 3 validation spikes.

---

## 1. Hybrid Bootstrap Architecture

`glam` bootstraps as a **small, strictly acyclic Rust workspace** paired with a clean kernel boundary designed for a future post-bootstrap **Lean 4** (`--trust=0`) formalization and cross-check of the trusted proof kernel.

### Strictly Acyclic Crate DAG

Every crate stays narrow, independently testable, and free of cyclic dependencies so editing one layer never rebuilds unrelated subsystems or a monolithic test binary:

| Layer | Crate | Responsibility | Notes |
|---|---|---|---|
| **0** | `glam-hash` | BLAKE3-256 content addressing, crypto-agile `CasEnvelope` (`HashAlg` + `RefIdx(u32)`), typed hashes & canonical wire encoding | Zero third-party deps |
| **1** | `glam-kernel` | Tiny QTT (`0`/`1`/`ω`) core AST, multiplicity checker, dependent type checker, strict `Prop` irrelevance, second-class function & `IsFlat` enforcement | Target `<= 3,000` LOC (currently `2,944`, raised from `2,500` after Pre-Phase-5 soundness hardening), zero IO, zero third-party deps; clean 1-to-1 mirror target for future Lean 4 verification |
| **2** | `glam-obj` | Unified open prefix-objects (`SpecNode`), greedy `PathMap` / split `EdgeMap`, `LateBound` inheritance with strict relative `depth` (`^`), C3 MRO, **7-form conflict lattice** (incl. `remove`/`remove-tree`), cooperative `prior`, open `:data`/`:struct` schemas + `:with`, context-free QTT-sigil S-expr parser/printer, `InterfaceHash`/`ImplHash` incremental cache | Pure library; zero IO, zero third-party deps |
| **3** | `glam-eval` | Erased multicore `ObjectEvaluator` (`0`-erasure, parallel Blelloch `array_scan`/`reduce`/`tabulate`/`map`, linear in-place `array_set`), `LinearBuilder<Monoid>` with disjoint `split`, `WriteOncePool`/`ArgMin` CRDTs, lazy Merkle `BlobRope`/`Dir`, RV64I/RVC relaxation | Zero third-party deps; zero custom GC |
| **4** | `glam-verify` | `QF_ABV` Hoare VC collector (`VCSet`), name-based typed `VCList` decoder (`vc_value.rs`), zero-dep Ackermannizer + Tseitin bit-blaster, linear-time LRAT checker (`lrat.rs`), deterministic parallel `ArgMin` superopt (`search.rs`), timeout-guarded law mutation checker | Zero third-party deps; `#![forbid(unsafe_code)]` |
| **5** | `glam-solver` | Isolated untrusted proof discovery: CaDiCaL 2.2.1 (`rustsat-cadical`, online LRAT tracing + backward RUP proof trimming) and optional `z3`/`cvc5` SMT-LIB2 subprocess escalation & differential oracle | Isolates `rustsat` / `rustsat-cadical` outside core crates |
| **6** | `glam-db` | Two-tier SQLite WAL store (`durable.sqlite` + `cache.sqlite` + `blobs/`), refs/remotes, `CommitNode` DAG, 3-tier multi-agent OCC (`land_draft`), derived `discovery_index` over `META.doc.*`, scoped `O(cone)` law mutation runner, crypto-agile `glam-bundle-v1` (offline LRAT re-verification by default) | Isolates `rusqlite` (`bundled`) |
| **7** | `glam-cli` | Thin `glam` binary (`tx`, `edit`, `land`, `check`, `eval`, `verify`, `mutate`, `view`, `query`, `diff`, `extract`, `export`, `import`, `remote`, `pull`, `cache`, `shell`, `serve`, `:<macro>`) | Workspace deps only; future heavy backends (`glam-fuse`, GPU/JIT) live in optional crates/features |

---

## 2. Performance & Iteration-Speed Guardrails

Guardrails are concrete, measured budgets configured in [`guardrails.toml`](../guardrails.toml) (easy to review and adjust as the project evolves) and tracked longitudinally in a git-ignored SQLite telemetry store (`results/metrics.sqlite`, managed by `scripts/metrics.py`) so we can inspect drift over time and update baselines intelligently.

### A. Development Gates & Compilation Latency
- **Single-crate inner loop (`cargo test -p <crate>` after a 1-line edit)**: target **`<= 3 s`** (hard cap **`<= 8 s`**).
- **Full workspace fast gate (`./scripts/check.sh`: `fmt + clippy + parallel non-stress tests`)**: target **`<= 15 s`** warm (hard cap **`<= 30 s`**). [`scripts/run_tests.py`](../scripts/run_tests.py) compiles all non-stress test targets in one `cargo test --no-run` pass and executes the resulting test binaries in parallel.
- **Cone-of-effect stress gating**: Heavy proof/type/external-solver suites declared under `[[stress_tests]]` in [`guardrails.toml`](../guardrails.toml) are compiled and run concurrently only when files in their declared source cone have changed since their last recorded pass in `results/metrics.sqlite` (pass `--all-stress` to force all; bare `cargo test` always runs everything).
- **No monolithic test target**: Keep tests partitioned per crate; never accumulate thousands of tests in one root compilation unit.
- **No silent hangs**: Every unit test and every law-mutation run executes under a strict hard timeout (default `<= 5 s` per test, `<= 1 s` per mutant).

### B. Binary Size & Dependency Diet
- **Core stripped release binary (`glam`, default features)**: target **`<= 5 MB`** (hard cap **`<= 10 MB`**).
- **Feature-gated heavy integrations**: FUSE (`glam-fuse`), static SMT solvers, and GPGPU backends remain optional crates/features so core CLI builds and sizes stay lean.
- **Minimal dependency tree**: Avoid heavy proc-macro or async mega-frameworks in core crates.

### C. CLI & Query Latency (Interactive / AI-Agent Speed)
- **Cold CLI startup (`glam --version` / trivial metadata query)**: **`<= 15 ms`**.
- **Incremental single-slot edit (`check` / `query` on a 1,000-slot workspace, contract-preserving override)**: **`<= 50 ms`** (verifying `O(change)` via `InterfaceHash` cutoff).
- **Surgical lazy slice extraction (1 function or 1 file from a 10,000-slot system expression)**: **`<= 100 ms`**, verifying untouched siblings are never evaluated.

### D. Runtime Throughput, Scaling & Determinism
- **Direct-style emission throughput (`LinearBuilder` + `ParallelAccum`)**: target **`<= 200` CPU instructions per emitted op** (measured via `perf` / microbenchmarks; >5,000x faster than the legacy ~1M instructions/op freer-monad overhead).
- **Asymptotic scaling check (`n`, `2n`, `4n`)**: Benchmark core passes (C3 linearization, footprint caching, Merkle rope slicing, parallel pool merge) at `n`, `2n`, `4n` to catch accidental `O(n^2)` superlinear creep early (`<= O(n log n)` target).
- **Parallel determinism & five-layer concurrency assurance:** Every parallel pass asserts bit-identical BLAKE3 output hashes between `1` worker thread and `N` worker threads (`1-core == N-core`), reinforced by five red-green concurrency layers:
  1. Zero-dep `#[cfg(test)]` adversarial schedules (`SchedulePolicy`: skewed chunk splits, reverse/exhaustive `k!` branch permutations, yield skew, step-budget cliffs) and seeded `autopar` differential fuzzing (`glam-eval`, `glam-verify`).
  2. Zero-dep deterministic `#[cfg(test)]` rendezvous barriers forcing exact multi-connection OCC collision windows (`FF→Tier1/Tier2/Tier3`, double-retry cascade, CAS rename races), mutant cancel/panic handshakes, and lock-free `ConnGuard` cap saturation without `thread::sleep` flakiness (`glam-db`, `glam-verify`, `glam-cli`).
  3. Feature-gated `shuttle` PCT randomized interleaving (`--features shuttle`, depth 3, with `shuttle::replay` base64 schedule pinning) routed via zero-cost `sync.rs` shims (`0` default third-party deps).
  4. Feature-gated `loom` exhaustive DPOR (`--features loom`) verifying weak-memory orderings and deadlock freedom across `LazyArtifact`, `MultiThreadSlotGuard`, `ArenaTracker`, and `ObjectEvaluator`'s 4-`RwLock` hierarchy; both `shuttle` and `loom` targets are cone-gated in `guardrails.toml`.
  5. Zero-dependency Lean 4.37.1 (`--trust=0`) non-interference and order-invariance proofs for `autopar` (`formal/lean/GlamKernel/AutoPar.lean`).

### E. Tiny Trusted Computing Base (TCB)
- **`glam-kernel` size budget**: target **`<= 3,000` LOC** (kept tight to preserve manual auditability and post-bootstrap Lean 4 verification), zero unsafe code, zero IO, zero heavy dependencies.

---

## 3. Stage 3 Validation Spikes *(Historical — Completed in Phase 0)*

Before scaling out all crates, we validated the three highest-risk design pillars with focused, benchmarked spikes (subsequently expanded in Phases 1–4.5 to unified prefix-objects, the 7-form lattice, `final`/`prior`+`depth`, and LRAT-certified `QF_ABV`):

1. **Spike 1 — Open Objects + `InterfaceHash`/`ImplHash` Caching + Minimal QTT Kernel (`glam-hash`, `glam-kernel`, `glam-obj`)**
   - Validate: `PathMap` (`mount`/`remap`), late-bound `inherit self.*`, `SpecDelta` parent edits, C3 + 6-form conflict lattice, tiny `0`/`1`/`ω` QTT checker (testing linear `LabelDef` / `Obligation` rejection on drop/dup and `0`-erasure).
   - Measure: `1k`-slot workspace single-slot edit check latency (`<= 50 ms`), `0` recomputed callers on contract-preserving leaf override, and `n`/`2n`/`4n` scaling.
2. **Spike 2 — Fast Parallel/Lazy Emission (`glam-eval`)**
   - Validate: In-place `LinearBuilder<Monoid>` with disjoint `split`, lock-free `ParallelAccum<Pool>`, lazy Merkle `BlobRope`/`Dir`, and RV64I branch-relaxation Knaster-Tarski fixpoint on a 100k-instruction synthetic binary.
   - Measure: Instructions/op (`<= 200`), `1-thread == N-thread` bit-identical hash, and `O(log N)` lazy slice extraction without realizing siblings.
3. **Spike 3 — Verified Assembly Slice + Built-In Law Mutation Checker (`glam-verify`)**
   - Validate: Scenario A (`fn_log_add` with prologue-after-body Hoare splice, linear-split labels, `RelaxChoice` equivalence, cached VC discharge) plus timeout-guarded built-in law mutation testing.
   - Measure: Ergonomics (checking for dependent-type transport friction) and warm/cold VC check latency.
