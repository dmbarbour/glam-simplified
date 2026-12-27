# `glam` Development Roadmap

This roadmap separates **Design Sessions** (high-leverage architectural decisions best made collaboratively) from **Autonomous Implementation Phases** (which can be executed independently on feature branches against `./scripts/check.sh` and `guardrails.toml` once designs settle).

---

## Phase 0 — Bootstrap & Validated Vertical Slice *(Complete)*
- 7 `#![forbid(unsafe_code)]` Rust crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`, `glam-db`, `glam-cli`); 5 core crates zero-dependency, `rusqlite` (`bundled`) isolated in `glam-db`.
- Verified foundations:
  - Pure-Rust BLAKE3-256 + crypto-agile `CasEnvelope` (`HashAlg` + `RefIdx(u32)` indirection).
  - Tiny QTT (`0`/`1`/`ω`) kernel (`1,154` non-test LOC `<= 2,500` cap) with strict `Prop` irrelevance.
  - Open-object C3 MRO, 6-form conflict lattice, cooperative `@base` elaboration, late-bound `inherit self.*`, `InterfaceHash`/`ImplHash` caching.
  - Parallel RV64I/RVC direct-style emission + Knaster-Tarski relaxation, lazy Merkle `BlobRope`/`Dir`.
  - Symbolic BV64 Hoare splicing, cone-of-influence `GoalHash`, SMT-LIB2 export, sidecar PCC, timeout-guarded law mutation testing.
  - Two-tier SQLite WAL (`$GLAM_HOME/durable.sqlite` + `cache.sqlite` + lock-free `blobs/`), unified refs, 3-tier multi-agent OCC (`glam land`), `glam-bundle-v1` (eager proof verification by default), `glam shell`, concurrent `glam serve` (`/v1/...` + sandboxed HTML/cache UI) + parallel BFS `glam pull`.
- Baseline metrics: `3.66 MiB` stripped release binary, `3.31 ms` cold CLI metadata latency, `3.15 s` warm 7-crate gate.

---

## Phase 1 — Core Language, Data/Recursion Model & Staged Evaluator *(Next Big Target)*
> **Goal:** Move assembly generators, docs/views, and verification specs out of Rust into real, QTT-checked `glam` objects evaluated at high speed into lazy Merkle artifacts.

- **Design Session 1 (In Progress):**
  - Data types, recursion, and totality in `glam-kernel` (`<= 2,500` LOC TCB) designed cleanly for **JIT and GPGPU acceleration** (flat/unboxed layouts, bulk data-parallel primitives vs. symbolic recursive types, QTT linearity `1` for in-place buffer reuse).
  - Exact erased-runtime primitive boundary in `glam-eval` (scalars/bitvectors, `Bytes`/`BlobRope`, `Dir`, `LinearBuilder`, `WriteOncePool`, `ArgMin`, parallel `map`/`scan`/`reduce`).
  - Unified greedy prefix-to-`Option<Prefix>` `PathMap` refinement in `glam-obj` (unifying `mount`, `remap`, `strip_prefix`, and selective `None` hiding).
- **Autonomous Build:**
  - Upgrade `glam-obj::PathMap` to greedy `Prefix -> Option<Prefix>`.
  - Extend `glam-kernel` with the agreed data/recursion/termination rules.
  - Build the erased staged evaluator (`glam-eval`) with lazy memoized `self`/`@base` slots, real evaluated `doc.*`/`view.*`/`user.cli.*`, and data-parallel/algebraic primitives.
  - Benchmark throughput and scaling in `results/metrics.sqlite`.

---

## Phase 2 — AI-Native Authoring Format & Object-Level Verification Specs
> **Goal:** Enable AI agents and humans to author, query, diff, and verify arbitrary `glam` objects without writing Rust.

- **Design Session 2:**
  - Canonical AI authoring & batch transaction format (`glam tx` / structured IR + lossless pretty-printer + structured typed/VC diagnostics).
  - Linear threading ergonomics (`&c`, `c :=`, or compressed notation based on comprehension analysis).
  - Declaring Hoare assumptions, obligations, proof-tactic hints, and law-mutation suites directly as object slots.
- **Autonomous Build:**
  - `glam tx` batch edits, `glam view --src`, machine-readable error/counterexample output.
  - Object-defined Hoare VC extraction and law-mutation suites (removing hardcoded Rust `fn_log_add` hooks from `glam-db`).
  - Standard library patterns for open-record lenses and multimethod dispatch tables.

---

## Phase 3 — First Real Runnable Verified Binary ("Hello Verified ELF64")
> **Goal:** Assemble, Hoare-verify, law-mutate, extract, and **execute** a real statically linked Linux ELF64 binary authored 100% in `glam` objects inside `$GLAM_HOME`.

- **Design Session 3 (Short):** Target ISA(s) (`x86-64`, `RV64I`, or shared `std/elf64` + both) and standard library module layout.
- **Autonomous Build:**
  - Pure-`glam` `std/elf64`, target ISA encoder(s), direct-style cursor/label library, and `std/hoare`.
  - End-to-end test: extract binary -> run natively (or under QEMU) -> verify exit code/output + sidecar `/proofs/*.cert` + `<= 50 ms` incremental rebuild on a single-slot edit.

---

## Phase 4 — External SMT Solvers, Checkable Proof Certificates & Program Search
> **Goal:** Scale beyond the built-in BV64 simplifier to external SMT discovery with fast local certificate checking, plus deterministic parallel program search.

- **Design Session 4:** External solver runner (`z3`/`cvc5`/`bitwuzla`), checkable proof formats (Alethe/LRAT), Tier 3 deterministic tactic replay, and bounded backtracking / `ArgMin` branch-and-bound search.
- **Autonomous Build:**
  - Timeout-guarded external solver plugin + fast local certificate verifier (`VerifiedLocally`).
  - Parallel deterministic search combinators (`ArgMin` + pruning) exercised on instruction selection / superoptimization.

---

## Phase 5 — Scale (100k+ Slots), GC, `glam fuse` & Distribution
> **Goal:** Scale `$GLAM_HOME` smoothly to whole-system assemblies and multi-machine workflows. *(Mostly autonomous.)*

- True `O(change)` parent-overlay `ResolvedObject` caching in `glam-db` (benchmarked at 100k+ slots).
- Mark-and-sweep CAS GC (`glam gc`) walking `envelope.refs` from all `refs` + pinned witnesses.
- `glam push`, PKI-signed bundles & trusted CAs (upgrading `TrustedExternally`).
- `glam fuse` lazy filesystem projection (read-only Merkle browsing first, then editable slot projections wired into draft transactions).

---

## Phase 6 — Post-Bootstrap Hardening *(Low Priority / Long Term)*
- Lean 4 1-to-1 formalization mirroring `glam-kernel` TCB.
- JIT / GPGPU backend for the staged evaluator (or self-hosted `glam` compiling itself) and distributed build/proof caches across machines.
