# `glam` Bootstrap Architecture & Performance Guardrails (Working Plan)

This document defines the low-risk hybrid bootstrap architecture, strict engineering guardrails for iteration speed and footprint, and the Stage 3 validation spikes.

---

## 1. Hybrid Bootstrap Architecture

`glam` bootstraps as a **small, strictly acyclic Rust workspace** paired with a clean kernel boundary designed for a future post-bootstrap **Lean 4** (`--trust=0`) formalization and cross-check of the trusted proof kernel.

### Strictly Acyclic Crate DAG

Every crate stays narrow, independently testable, and free of cyclic dependencies so editing one layer never rebuilds unrelated subsystems or a monolithic test binary:

| Layer | Crate | Responsibility | Notes |
|---|---|---|---|
| **0** | `glam-hash` | BLAKE3 content addressing & canonical wire encoding (`SpecHash`, `TermHash`, `InterfaceHash`, `ImplHash`, `ArtifactHash`, `GoalHash`) | Minimal deps; deterministic canonical encoding |
| **0** | `glam-kernel` | Tiny QTT (`0`/`1`/`ω`) core AST, multiplicity checker, dependent type checker, and certificate boundary | Target `<= 2,500` LOC, zero ambient IO, zero heavy deps; clean 1-to-1 mirror target for future Lean 4 verification |
| **1** | `glam-obj` | Open `spec` objects, `PathMap` (`mount`/`remap`), late-bound `inherit self.*`, C3 linearization, 6-form conflict lattice, `SpecDelta` parent edits, per-slot read footprints, elaboration to `glam-kernel` | Pure library; zero filesystem IO |
| **1** | `glam-db` | Two-tier CAS store (durable Source+Witness vs. evictable Cache+Artifact), out-of-band branch/doc metadata, atomic/speculative transactions, incremental `FactNode` memoizer, query engine | Drives `O(change)` incremental rebuilds and AI/human queries |
| **2** | `glam-eval` | Fast native evaluator: in-place `LinearBuilder<Monoid>` with disjoint `split`, lock-free `ParallelAccum<L>` (work-stealing), lazy Merkle `BlobRope`/`Dir` trees, deterministic `argmin` scoped search | Zero custom GC / zero custom interaction-net VM |
| **2** | `glam-verify` | Hoare VC collector (`VCSet`), abstract certificate interface, hash-cached SMT adapter, and built-in timeout-guarded law mutation checker | Heavy external solvers (Z3/cvc5/CaDiCaL) isolated behind adapter/features |
| **3** | `glam-cli` | Thin CLI (`check`, `query`, `eval`, `extract`, `diff`, `mutate`, `bench`) | Heavy optional backends (`glam-fuse`, GPU/accelerator adapters) live in separate optional crates/features |

---

## 2. Performance & Iteration-Speed Guardrails

Guardrails are concrete, measured budgets configured in [`guardrails.toml`](../guardrails.toml) (easy to review and adjust as the project evolves) and tracked longitudinally in a git-ignored SQLite telemetry store (`results/metrics.sqlite`, managed by `scripts/metrics.py`) so we can inspect drift over time and update baselines intelligently.

### A. Development Gates & Compilation Latency
- **Single-crate inner loop (`cargo test -p <crate>` after a 1-line edit)**: target **`<= 3 s`** (hard cap **`<= 8 s`**).
- **Full workspace fast gate (`fmt + clippy + unit tests`)**: target **`<= 15 s`** warm (hard cap **`<= 30 s`**).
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
- **Parallel determinism invariant**: Every parallel pass asserts bit-identical BLAKE3 output hashes between `1` worker thread and `N` worker threads (`1-core == N-core`).

### E. Tiny Trusted Computing Base (TCB)
- **`glam-kernel` size budget**: target **`<= 2,500` LOC**, zero unsafe code, zero IO, zero heavy dependencies—keeping manual auditability high and post-bootstrap Lean 4 verification straightforward.

---

## 3. Stage 3 Validation Spikes (Before Full Engine Buildout)

Before scaling out all crates, validate the three highest-risk design pillars with focused, benchmarked spikes:

1. **Spike 1 — Open Objects + `InterfaceHash`/`ImplHash` Caching + Minimal QTT Kernel (`glam-hash`, `glam-kernel`, `glam-obj`)**
   - Validate: `PathMap` (`mount`/`remap`), late-bound `inherit self.*`, `SpecDelta` parent edits, C3 + 6-form conflict lattice, tiny `0`/`1`/`ω` QTT checker (testing linear `LabelDef` / `Obligation` rejection on drop/dup and `0`-erasure).
   - Measure: `1k`-slot workspace single-slot edit check latency (`<= 50 ms`), `0` recomputed callers on contract-preserving leaf override, and `n`/`2n`/`4n` scaling.
2. **Spike 2 — Fast Parallel/Lazy Emission (`glam-eval`)**
   - Validate: In-place `LinearBuilder<Monoid>` with disjoint `split`, lock-free `ParallelAccum<Pool>`, lazy Merkle `BlobRope`/`Dir`, and RV64I branch-relaxation Knaster-Tarski fixpoint on a 100k-instruction synthetic binary.
   - Measure: Instructions/op (`<= 200`), `1-thread == N-thread` bit-identical hash, and `O(log N)` lazy slice extraction without realizing siblings.
3. **Spike 3 — Verified Assembly Slice + Built-In Law Mutation Checker (`glam-verify`)**
   - Validate: Scenario A (`fn_log_add` with prologue-after-body Hoare splice, linear-split labels, `RelaxChoice` equivalence, cached VC discharge) plus timeout-guarded built-in law mutation testing.
   - Measure: Ergonomics (checking for dependent-type transport friction) and warm/cold VC check latency.
