# `glam` Development Roadmap

This roadmap separates **Design Sessions** (high-leverage architectural decisions best made collaboratively) from **Autonomous Implementation Phases** (which can be executed independently on feature branches against `./scripts/check.sh` and `guardrails.toml` once designs settle).

---

## Phase 0 — Bootstrap & Validated Vertical Slice *(Complete)*
- 7 `#![forbid(unsafe_code)]` Rust crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`, `glam-db`, `glam-cli`); 5 core crates zero-dependency, `rusqlite` (`bundled`) isolated in `glam-db`.
- Verified foundations:
  - Pure-Rust BLAKE3-256 + crypto-agile `CasEnvelope` (`HashAlg` + `RefIdx(u32)` indirection).
  - Tiny QTT (`0`/`1`/`ω`) kernel (`1,154` non-test LOC `<= 2,500` cap) with strict `Prop` irrelevance.
  - Open-object C3 MRO, 6-form conflict lattice, cooperative `@base` elaboration, late-bound `inherit self.*`, `InterfaceHash`/`ImplHash` caching *(superseded in Phase 4.5 by unified prefix-objects, 7-form lattice with `:remove`, and `final`/`prior`+`depth`)*.
  - Parallel RV64I/RVC direct-style emission + Knaster-Tarski relaxation, lazy Merkle `BlobRope`/`Dir`.
  - Symbolic BV64 Hoare splicing, cone-of-influence `GoalHash`, SMT-LIB2 export, sidecar PCC, timeout-guarded law mutation testing.
  - Two-tier SQLite WAL (`$GLAM_HOME/durable.sqlite` + `cache.sqlite` + lock-free `blobs/`), unified refs, 3-tier multi-agent OCC (`glam land`), `glam-bundle-v1` (eager proof verification by default), `glam shell`, concurrent `glam serve` (`/v1/...` + sandboxed HTML/cache UI) + parallel BFS `glam pull`.
- Phase 0 baseline metrics: `3.66 MiB` stripped release binary, `3.31 ms` cold CLI metadata latency, `3.15 s` warm 7-crate gate.

---

## Phase 1 — Core Language, Data/Recursion Model & Staged Evaluator *(Complete)*
> **Goal:** Move assembly generators, docs/views, and verification specs out of Rust into real, QTT-checked `glam` objects evaluated at high speed into lazy Merkle artifacts.

- **Design Session 1 (Complete — [`docs/DataAndAcceleration.md`](DataAndAcceleration.md), [`docs/ObjectModel.md`](ObjectModel.md)):**
  - Second-class runtime functions, `IsFlat` unboxed machine types + arena-allocated inductive `data`, operational data refinement (`Refines Rep Spec`), NaN-free floats (deferred), defunctionalized coalgebras + first-order `Lazy A`.
  - Greedy longest-prefix `PathMap` (`BTreeMap<Vec<String>, Option<Vec<String>>>`) with terminal `""` leaf marker, hard-forbid `None`, and associative split `EdgeMap` (`Unified` / `Split { defs, refs }`).
- **Implementation (Complete):**
  - Extended `glam-kernel` (`2,308 / 2,500` non-test LOC) with `U8`..`I64`, 23 `O(1)` `PrimOp`s, `Bytes`, `Record`, `Array`, `Lazy`, `IsFlat`, strictly positive `DataTy`/`Ctor`/`Match`, structural `Rec`, and second-class function enforcement.
  - Built zero-closure multicore `glam-eval::ObjectEvaluator` (`0`-erasure, linear `1` in-place `array_set`, Blelloch parallel `array_scan`/`array_reduce`/`array_tabulate`/`array_map`, `for_range`, `iterate_until`, lazy Merkle `Dir`), migrated `glam-db`/`glam-cli` to the reserved `META` sandbox with live-evaluated `META.doc.*`/`META.view.html`/`META.out` and `glam eval`.
  - Benchmark: 10,000 pure-`glam` RV64I instructions + Blelloch `array_scan` in `18.30 ms` on 4 threads (`1.73x` speedup, bit-identical to 1 thread).

---

## Phase 2 — AI-Native Authoring Format & Object-Level Verification Specs *(Complete)*
> **Goal:** Enable AI agents and humans to author, query, diff, and verify arbitrary `glam` objects without writing Rust.

- **Design Session 2 (Complete — [`docs/AuthoringAndSpecs.md`](AuthoringAndSpecs.md)):**
  - Canonical zero-dependency S-expression transaction & source IR, explicit linear `(:seq (!c : Ty) ...)` sugar *(originally `(seq (&c : Ty) ...)` before Phase 4.5 sigils)*, automatic `ReadDep::Interface` + explicit `(:unfold ...)` for `Impl`, and the reserved `META` sandbox (`*.META.{doc,view,proof,tactic,mutant}.*`).
- **Implementation (Complete):**
  - `glam-obj::sexpr` parser/elaborator/lossless printer (`glam tx`, `glam view --src`), `--json` machine diagnostics across CLI commands, and `glam-verify::vc_sexpr` declarative S-expr `(vc ...)` / `(hoare-prog ...)` verification.
  - Object-level `*.META.proof.*`, `*.META.tactic.*`, and speculative in-memory `*.META.mutant.*` execution integrated into `glam-db` (`verify`, `mutate`, and pure `extract` sidecar `proofs/obligations.{cert,smt2}`).

---

## Phase 3 — First Real Runnable Verified Binary ("Hello Verified ELF64") *(Complete)*
> **Goal:** Assemble, Hoare-verify, law-mutate, extract, and **execute** real statically linked Linux ELF64 binaries authored 100% in `glam` objects inside `$GLAM_HOME`.

- **Design Session 3 (Complete):** Dual-ISA targets (`x86-64` + `RV64I`) sharing one pure-`glam` `std/elf64` parent object by content hash.
- **Implementation (Complete):**
  - Authored pure-`glam` [`stdlib/elf64.glam`](../stdlib/elf64.glam), [`stdlib/isa_x86_64.glam`](../stdlib/isa_x86_64.glam), and [`stdlib/isa_rv64i.glam`](../stdlib/isa_rv64i.glam) (upgraded in Phase 4 / 4.5 to single-source typed `VCList` cursors, open `:struct State` + polymorphic `:with`, QTT-sigil `(:seq (!c : ...) ...)` syntax, and 5/5 killed code-body & ABI law mutants per target).
  - End-to-end integration test (`phase3_verified_elf64.rs`): verified both ELF64 binaries with `readelf`, **executed `bin/hello_x86_64` natively on Linux** (`stdout = "Hello from glam x86-64!\n"`, exit `42` -> 1-slot override exit `7`), and executed `bin/hello_rv64i` in a reference RV64I ELF64 emulator (`stdout = "Hello from glam RV64I!\n"`, exit `42` -> 1-slot override exit `77`).

---

## Phase 4 — External SMT Solvers, Checkable Proof Certificates & Program Search *(Complete)*
> **Goal:** Scale beyond the built-in BV64 simplifier to external SMT discovery with fast local certificate checking, plus deterministic parallel program search.

- **Design Session 4 (Complete — [`docs/VerificationAndSearch.md`](VerificationAndSearch.md)):**
  - Discovery vs. Checking separation: tiny zero-dep `#![forbid(unsafe_code)]` `QF_ABV` Ackermannizer + Tseitin bit-blaster + linear-time LRAT proof checker inside `glam-verify`; isolated `glam-solver` crate wrapping CaDiCaL 2.2.1 (`rustsat-cadical`, in-memory online LRAT tracing + backward RUP proof trimming) and optional `z3`/`cvc5` SMT-LIB2 subprocess escalation (`TrustedExternally`) & differential oracle.
  - Explicit `O(local blast radius)` scoped law mutation (`(:mutant (:expect-vc ...) ...)` / `(:expect-qtt)`) with localized per-mutant cache keys and accidental-kill rejection.
  - Deterministic cost-level parallel `ArgMin` branch-and-bound search with two-stage CEGIS filtering and LRAT-certified `2^64` equivalence.
- **Implementation & Proof Stress Tests (Complete):**
  - `glam-verify::{lrat, bitblast, search}` (zero deps) + `glam-solver::{cadical, external_smt}` verified via 8/8 differential agreement against `Z3 4.13.3` and `cvc5 1.3.2`, plus offline zero-solver LRAT re-verification on `glam import` / `glam pull` (with tamper rejection).
  - Parallel deterministic `ArgMin` superoptimizer synthesized LRAT-certified optimal `align_up_16`, `branchless_abs`, and shift-add `mul_by_10` (1T == 4T bit-identical).
  - Three non-toy pure-`glam` proof stress tests verified end-to-end:
    1. [`stdlib/tlv_proto.glam`](../stdlib/tlv_proto.glam) — wraparound-safe zero-copy TLV wire protocol & typestate (4/4 LRAT proofs, 4/4 scoped mutants killed, 4/4 offline bundle re-verification + tamper check).
    2. [`stdlib/loops_rv64i.glam`](../stdlib/loops_rv64i.glam) — real executable RV64I loops with dynamic PC-relative label backpatching, disjoint `memcpy`, termination variants, and overflow-safe binary search midpoint (4/4 scoped mutants killed, `readelf`-validated, executed to exit `102`).
    3. [`stdlib/rv64_codecs.glam`](../stdlib/rv64_codecs.glam) — bit-exact RV64I I-type & scattered B-type encoder/decoder round-trip proofs (3/3 scoped mutants killed, including B-type bit-11 bug).

---

## Phase 4.5 — Unified Object Model, Substructural Hardening & Core Ergonomics *(In Progress)*
> **Goal:** Solidify the object/type-theory boundary, eliminate silent semantic traps, and stress-test ergonomic dependent-type patterns before scaling to 100k+ slots and JIT/GPGPU.

- **Completed:**
  - Unified prefix-object hierarchy (`(:introduce a.b ...)` == `(:extend a (:introduce b ...))`), open extensible `:data` & `:struct` schemas with type inheritance (`ExtExpr` inheriting `^Expr`, `TracedState` inheriting `^State`), polymorphic `(:with Struct $st ...)`, non-monotonic 7th conflict lattice form (`:remove` / `:remove-tree`), `final`/`prior` + strict lexical `depth` (`^` forbidden to escape a spec's root), and context-free QTT-sigil syntax (`:kw`, `$x`, `!c`, `~p`).
  - Name-based `VC`/`Pred`/`Expr` decoding via `ResolvedObject` (`glam-verify::vc_value`) and full migration of all 7 existing `stdlib/*.glam` modules.
  - Design lock-in for subjective `:opaque` + `:linear` vs. `:unique` disciplines, structural second-class read-only borrows (`BorrowTy`, `(:borrow !x as &rx in body)` / `(obs &!x)`, zero `'a` lifetimes and zero intermediate edits), second-class object-based trait bundles, speculative `:try-alt`/`:speculate` (`DeltaBuilder`/`OverlayBuilder`/`Reversible`), bump-arena `O(1)` rewind + ping-pong loop arenas, top-level `asm.result` + `conf.*` separation, uniform composable `-p`/`-u` CLI specifiers (`proj[/ref]`, `@<alg>:<hex>`, `http(s)://...`, `./file.glam`, `(...)`/`glam:(...)`), and total type-first integer overflow semantics.
  - Cone-of-effect stress-test gating & parallel fast gate ([`scripts/check.sh`](../scripts/check.sh), [`scripts/metrics.py`](../scripts/metrics.py), [`guardrails.toml`](../guardrails.toml)): single parallel `--lib --tests` fast pass + content-hashed source cones in `results/metrics.sqlite` cutting warm gate from `26.99s` to `~9.8s`.
  - Multi-function QTT `0`-erased **Units-of-Measure stressor** ([`stdlib/units_stress.glam`](../stdlib/units_stress.glam), `units_of_measure_stress.rs`): 4D `(Bytes, Words, Cycles, Insns)` algebra across 9 functions, 5/5 QTT dimensional-safety mutants killed, verified `0`-erasure, and fixed dependent telescope scoping in multi-binder `:lam`/`:pi`.
  - **Top-level convention cleanup, strict crypto-agile `@<alg>:<hex>` hashes & uniform multi-layer CLI flavors**: migrated extraction target from `META.out` -> `asm.result` (with `--target <slot>` override) and user profile configuration from `META.user.*` -> `conf.*`; enforced canonical algorithm-tagged `@<alg>:<hex>` (e.g. `@blake3-256:<64-hex>`, dropping ambiguous bare hex and `@b3:` aliases); implemented uniform composable `-p`/`-u` CLI layers (`proj[/ref]`, `@<alg>:<hex>`, `http(s)://...`, `./file.glam` / `file:///...`, and inline `(...)` / `glam:(...)`) producing anonymous cached C3 composites without mutating named `refs` (`cli_flavors_and_conventions.rs`).
  - **Dependent-type ergonomics & Stressor 5 (Ranged Integers `Range`/`Fin`)**: added exact modular `(ℤ / 2^w ℤ, +, -, 0)` Abelian-group normalization in `glam-kernel::def_eq` (`~b - ~b == 0`, `0 + ~b == ~b`, commutativity, cancellation); added transparent `:alias` type synonyms and Phase 5.5 erased implicit-argument synthesis (`:_`, `(:auto ...)`, omitted `:ctor` type-args, auto `:refl`/`:flat-proof`) in `glam-obj` (`0` kernel LOC); upgraded [`stdlib/units_stress.glam`](../stdlib/units_stress.glam) (6/6 QTT mutants killed + symbolic abelian theorems) and built **Stressor 5** ([`stdlib/ranged_int_stress.glam`](../stdlib/ranged_int_stress.glam), `ranged_int_stress.rs`: `Reg5`, `Imm12`, `Fin n` `array_get`, `IsFlat` layouts, bit-exact RV64I I-type encoder, 6/6 QTT+VC mutants killed).
  - **Single-hash `SpecHash` unification**: unified `glam_hash::SpecHash(ContentHash)` directly with `SpecNode::to_envelope(alg).content_hash()` via canonical `glam_obj::envelope` `RefIdx(u32)` packing; eliminated `spec_map` SQLite table and all closure-threaded hash lookups in `glam-db`; made `CasEnvelope::rehash`, `glam import`, and `glam pull` 100% zero-parse for `Spec` nodes, and verified `glam query spec-hash` directly addresses `/v1/cas/<alg>/<hex>` end-to-end.
  - **Type-first total arithmetic, overflow disciplines & linear lexer/parser scaling**: eliminated silent wraparound and division-by-zero traps across all 8 integer widths (`u8`..`u64`, `i8`..`i64`) with strict type-first naming (`:<t>.{add,sub,mul}.wrap`, `:<t>.{add,sub,mul,div,rem}.{ok,exact,opt}`, `:<t>.add.carry`, `:<t>.sub.borrow`, `:<t>.mul.wide`, `:<from>.cast.<to>`, `:bool.*`, `:str.*`, `:bytes.*`), `0`-erased `IntExact` proof arguments + auto `:_` synthesis + Abelian `def_eq` unification across `.exact` and `.wrap`, signed `MIN / -1` & `MIN % -1` rejection, pure-`glam` `U128` + `Option` stdlib ([`stdlib/arith.glam`](../stdlib/arith.glam), 6/6 overflow/partiality mutants killed), and migrated all `stdlib/*.glam` modules. Fixed `O(N^2)` local-binding lookup in `ElabCtx` to `O(1)`, converted `Lexer::parse_one` to an iterative stack-safe parser, and added `parser_doubling_ratio` (`<= 2.6x`, covering wide tx, deep `:let*`, large `#x"..."` hex blobs, and escaped strings) to `spike1_bench` and `scripts/metrics.py`.
  - **Subjective `:opaque` + `:linear`/`:unique`, structural `&T` borrows, `:try-alt`, second-class trait bundles & Stressor 9**: added `ResourceMode` (`UNRESTRICTED`/`LINEAR`/`UNIQUE`), 3-part `Term::Borrow` / `Term::BorrowTy` (zero `'a` lifetimes, structurally forbidding intermediate edits and borrow escapes), speculative `Term::TryAlt` (permitting `:linear` obligations and `&T` borrows while rejecting owned `:unique` capture), CBV copyable QTT rules, and top-level `Prop` proof-mode checking in `glam-kernel` (`2,491 / 2,500` non-test LOC). Wired `:opaque`/`:linear`/`:unique` `:data` & nominal 1-ctor `:struct` schemas (`:new`, linear-safe `:with`, `:proj`), subjective opacity enforcement (`OpaqueTypeViolation` unless inside `(:extend T ...)` or explicit `(:unfold T)`), `&name`/`(:& T)`/`(:borrow ...)`/`&!x` sugar, and elaboration-time second-class trait bundle flattening (`(:using $m : Trait)` / `(:bundle Trait Inst)`, `0` kernel LOC, zero-escape `EnvSlot::SecondClass` evaluator dispatch) across `glam-obj`, `glam-eval`, and `glam-db`. Verified end-to-end in **Stressor 9** ([`stdlib/substructural_stress.glam`](../stdlib/substructural_stress.glam), `substructural_stress.rs`: `Obligation`, `MutBuf`, `par_pair` + `:try-alt` on `&rb`, coexisting same-carrier `Monoid` instances + parallel `array_reduce`, lossless `view --src` + CAS bundle roundtrip, 8/8 QTT law mutants killed).
- **Up Next (Remaining Cone-Gated Core Stressors):**
  - *Stressor 6 — Generalized View-Based Refinement (`Refines Rep Spec` — AoS <-> SoA)*: item-level & column-level `0`-erased commuting proofs across AoS, SoA, and bit-packed views.
  - *Stressor 7 — Balanced Ropes (`BlobRope`)*: pure-`glam` chunked rope with non-bijective `Refines` (`flatten(concat r1 r2) == flatten r1 ++ flatten r2`) and `O(log N)` slicing.
  - *Stressor 8 — Defunctionalized Codata (`CoIter F`) & Pure-`glam` `Lazy A`*: productive streaming emission + surgical 1-slice extraction from a 10k-entry `Dir` without forcing siblings.
  - *Stressor 10 — Speculative `:speculate` (`DeltaBuilder` / `OverlayBuilder` / `Reversible`) + `ST` Local Mutables + Parallel CRDTs*: pure-`glam` `Cursor.split` + propositional Hoare splicing, `WriteOncePool` deduplication, Knaster-Tarski relaxation, bump-arena rewind + ping-pong loop arenas, bit-identical 1T vs. 4T.

---

## Phase 5 — Scale (100k+ Slots), Full TCO, GC, `glam fuse`, LSP & Distribution
> **Goal:** Scale `$GLAM_HOME` and deep pure-`glam` recursion smoothly to whole-system assemblies and multi-machine workflows. *(Mostly autonomous.)*

- **Full Tail-Call Optimization (TCO) & Accumulator-Passing Structural Recursion:**
  - `O(1)`-stack trampoline TCO in `glam-eval` for `Term::Rec` across tail positions (`:let`, `:if`, `:match`, `:let-pair`, `:borrow`) so deep inductive traversals (100k+ nodes) never overflow the host stack (`0` kernel LOC).
  - Multi-argument / accumulator-passing structural `:rec` (designated structurally decreasing inductive argument plus arbitrary tail-updated accumulators, keeping non-structural tail loops total via `iterate_until` or well-founded measure proofs).
- True `O(change)` parent-overlay `ResolvedObject` caching in `glam-db` (benchmarked at 100k+ slots).
- Mark-and-sweep CAS GC (`glam gc`) walking `envelope.refs` from all `refs` + pinned witnesses (reclaiming anonymous CLI composite specs).
- `glam push`, PKI-signed bundles & trusted CAs (upgrading `TrustedExternally`).
- `glam fuse` lazy filesystem projection (read-only Merkle browsing first, then editable slot projections wired into draft transactions) and LSP / IDE projection over `$GLAM_HOME`.

---

## Phase 6 — Post-Bootstrap Hardening & Grand-Challenge Verification *(Long Term)*
- **Kernel & Runtime Hardening**:
  - Lean 4 1-to-1 formalization mirroring `glam-kernel` TCB.
  - NaN-free `F32`/`F64` (strict IEEE-754 RNE, SoA validity bitmasks, pure-`glam` transcendentals).
  - JIT / GPGPU backend for the staged evaluator (or self-hosted `glam` compiling itself) and distributed build/proof caches across machines.
- **Parametric & Algebraic Logic Extensions** (`stdlib/logic.glam` + `glam-verify` seam):
  - Parametric bit-widths `BV<N>` + `popcount` + algebraic / word-level / ring proof tactics (routing wide modular/polynomial arithmetic to algebraic/SMT/Lean checkers while keeping `<= 64`-bit machine/protocol VCs on local LRAT).
- **Grand-Challenge Artifact Verification Stressors**:
  1. *Memory Safety (Spatial + Temporal)*: Separation Logic permission/region maps layered over `SymMem`.
  2. *Progress, Termination & Bounded Signal/Interrupt Responsiveness*: WCET ghost cycle/poll counters (`cycles_since_poll <=u K`) added non-invasively to open `State` via `:extend` + `prior`.
  3. *Hostile / Radiation Environments (Multi-Bit Flip / SEU Recovery)*: Fault-injection ISA transition relation (`popcount(fault_mask) <= k`) proving TMR majority-voting, ECC, and control-flow signature recovery—paired with fault-injection law mutants.
  4. *Cryptography & Data-Independent Timing (Constant-Time Resistance)*: Ghost `Public | Secret` taint tracking (zero secret-dependent branches, memory addresses, or variable-latency ops) and 2-state relational Hoare non-interference `(State_L, State_R)` on real crypto primitives (e.g., ChaCha20 / Curve25519 / bitsliced AES).
  5. *Homomorphic Encryption (FHE) Circuit Synthesis & Verification*: FHE gates modeled as an oblivious target ISA tracking multiplicative depth and noise budgets via erased `Qty`/`Expr`, minimized via parallel `ArgMin`, and proved sound under `noise < threshold`.
