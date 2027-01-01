# `glam` Development Roadmap

This file is a concise living index of **active reviews**, **active/queued plans**, **tentative future phases**, and **retired phases**.

## Document Lifecycle & Revisable Decisions

- **Active Plans (`docs/plans/<Subject>-<YYYY-MM-DD>.md`):** Concrete, time-bounded design and implementation plans. When completed, extract lasting invariants and rationale into the relevant core topic doc (`docs/*.md`), mark the plan retired, and link it in the history table below.
- **Reviews & Audits (`docs/reviews/<Subject>-<YYYY-MM-DD>.md`):** Structured audit plans, cross-reviews, and forensic finding ledgers.
- **Core Topic Docs (`docs/*.md`) & Revisable Rationale:** Rather than rigid, immutable ADRs, architectural decisions live inline in the topic docs paired with their **rationale** and explicit **revisit triggers**—meant to be revisited and changed whenever new evidence, measurements, or requirements justify it.

---

## Active Reviews

- **[Pre-Phase-5 Comprehensive Audit](reviews/PrePhase5Audit-2026-12-30.md)** *(R1–R14 `452/452` + Horizontal `H1`–`H4` `27/27` + 29-Item Lows Sweep DONE in `2e9fea9`, `fb4562c`)* — 9-track verification audit, 14 vertical adversarial rounds, and 4 cross-cutting horizontal passes (`H1` compile-time tag/bijection tables & exhaustiveness, `H2` boundary dedup, `H3` 4-engine semantic parity across `glam-kernel`/`formal/lean`/`glam-eval`/`lean_export`, `H4` 29-item deferred lows sweep: `10` superseded, `11` fixed, `8` kept deferred). Ready for optional final vertical convergence sign-off before opening Phase 5.

---

## Active & Queued Plans

- **[`glam-kernel` Simplification & Lean 4 Formalization / Verification Export](plans/KernelSimplificationAndLean-2026-12-31.md)** *(Core Workstreams & Horizontal Audits `H1`–`H4` DONE — A1 `1a6b60e`, A2 Stratified Sorts `caff4e7`, A3a Record Desugaring `de79269`, B1 Lean 4.37.1 Core Metatheory `b3ee0cc` + `BUG-L-TRYALT` `fb4562c` [`17` flagship theorems], B2 `glam verify --export-lean` `75b853a` + `BUG-X1..X6` `fb4562c`, H1–H4 `2e9fea9`, `fb4562c` [`4,545` kernel LOC, `check.rs` `2,743`])* — Trimmed `glam-kernel`, formalized core QTT/stratified-sort/borrow/speculation metatheory in zero-dependency Lean 4.37.1 (`formal/lean/`), added independent Lean 4 Hoare VC & erased dependent-type export, and closed all H1–H4 horizontal parity & backlog items.
- **[Safe Packed Little-Endian `FlatSlab` Byte-Codec for `ArrayBuf`](plans/FlatSlabArrayBuf-2026-12-30.md)** *(Queued)* — Collapse `ArrayBuf::{U8, U32, I32, U64, Generic}` into `ArrayBuf::{Flat(FlatSlab), Generic(Vec<Value>)}` using `#![forbid(unsafe_code)]` little-endian codecs covering all `IsFlat` scalars, flat structs (`AoS`), flat enums, and nested fixed arrays (`0` kernel LOC).

---

## Tentative Future Phases

*(Short summaries; break out into `docs/plans/<Subject>-<Date>.md` before implementation.)*

### Phase 5 — Scale (100k+ Slots), Full TCO, Ergonomics, GC, `glam fuse`, LSP & Distribution
- **Full TCO & Accumulator-Passing Structural `:rec`:** `O(1)`-stack trampoline TCO in `glam-eval` across tail positions (`:let`, `:if`, `:match`, `:let-pair`, `:borrow`) plus multi-argument accumulator-passing structural `:rec` (`0` kernel LOC for trampoline; totality preserved via structural decrease or `iterate_until`/well-founded measures).
- **100k+-Slot Incremental Scaling:** True `O(change)` parent-overlay `ResolvedObject` caching in `glam-db`, benchmarked at 100k+ slots.
- **Database-Native Binary & Text Asset Ingestion (`:Blob` / `:Bytes`):** `glam blob put <file>` (and stdin) storing raw assets directly as `NodeKind::Blob` CAS envelopes, referenced from specs as `(:blob @blake3-256:<hex>)` via `CasEnvelope.refs` (plus `glam tx -f -` stdin and `(:include-bytes ...)` / `(:include-str ...)` / `--attach` commit-time ingestion sugar) so large HTML templates, images, or sprites never require CLI hex encoding or bloat `SpecNode` payloads.
- **AI Onboarding & Mechanically Verified Reference Guide:** Concise, high-density `docs/AiReference.md` (and optional `glam guide [topic]`) covering S-expr grammar, QTT sigils, every `PrimOp`/overflow tier, builtins, and canonical object/verification idioms, backed by runnable tests so examples never drift.
- **PathMap-Safe Opaque Name References (`%refl.name`) & Parameterized Views (`ViewCtx`):** Opaque abstract `:SlotRef` tokens rewritten transparently under `EdgeMap.refs` (unobservable in pure logic/proofs to preserve PathMap cache invariance) paired with host-provided `ViewCtx` capabilities (`href : (:-> :SlotRef :Str)`, project/ref, theme) for `*.META.view.html` hyperlinking.
- **CAS GC & Distribution:** Mark-and-sweep `glam gc` walking `envelope.refs` from live refs/witnesses; `glam push`; PKI-signed bundles & trusted CAs (upgrading `TrustedExternally`).
- **Projections:** `glam fuse` lazy Merkle filesystem projection (read-only first, then editable draft projections) and LSP / IDE projection over `$GLAM_HOME`.

### Phase 6 — Post-Bootstrap Hardening, Reusable Cross-Layer Logics & Grand-Challenge Verification
- **Indexed Inductives (GADTs), Dependent `Match` & Reusable Cross-Layer Logics:** Extend parametric `:data` to indexed families (GADTs) paired with second-class Tagless-Final trait bundles so math/DSL libraries can be written once and interpreted in `glam`, optimized as ASTs, compiled to machine/GPU code, or exported to proofs without reflection hazards (leaving capability-gated extraction-boundary quoting strictly optional if a concrete need arises).
- **Holistic Virtual-Register Allocation & Restoration (`VCursor`):** Generalize out-of-order `frame_sz` splicing and `layout_and_relax` to unlimited scoped logical registers with monoidal interference/clobber/ABI-pin summaries, untrusted allocators (linear scan, graph coloring, or parallel `ArgMin` optimal allocation), and physical `SymState` Hoare verification so allocator bugs can never miscompile binaries.
- **Kernel & Execution Hardening:** Expand Lean 4 (`--trust=0`) formalization to full 1-to-1 equivalence with `glam-kernel` (including mutual inductives & `PrimOp` semantics); optional Arena `TermId(u32)` DAG or generic iterative AST cursor in `glam-kernel` (keeping ephemeral IDs strictly out of persistent CAS hashes, benchmarked for perf tradeoffs); NaN-free IEEE-754 RNE `F32`/`F64` (SoA validity bitmasks, pure-`glam` transcendentals); JIT / GPGPU backend for `glam-eval` (or self-hosted `glam`); distributed build/proof caches.
- **Parametric & Algebraic Logics:** Parametric `BV<N>`, `popcount`, and word-level/algebraic ring tactics layered cleanly over `stdlib/logic.glam` + `glam-verify` while keeping `<= 64`-bit machine VCs on local LRAT.
- **Grand-Challenge Artifact Stressors:** (1) Spatial/temporal memory safety (separation-logic regions over `SymMem`), (2) WCET progress & bounded interrupt responsiveness via open-`State` ghost counters, (3) SEU/multi-bit-flip radiation recovery (TMR/ECC + fault-injection mutants), (4) constant-time cryptography & 2-state relational non-interference (e.g., ChaCha20/Curve25519/bitsliced AES), and (5) FHE circuit synthesis minimizing multiplicative depth/noise via parallel `ArgMin`.

---

## Completed Phases (Retired to Core Topic Docs)

| Phase | Summary of Delivered Capabilities | Core Topic Docs |
|---|---|---|
| **Phase 0** | 7-crate `#![forbid(unsafe_code)]` bootstrap workspace, BLAKE3-256 `CasEnvelope`, initial QTT kernel, C3 objects + incremental `InterfaceHash`/`ImplHash` cache, parallel RV64I relaxation + lazy Merkle `BlobRope`/`Dir`, SQLite WAL `$GLAM_HOME`, 3-tier OCC `glam land`, `glam serve`/`pull`, `glam-bundle-v1`, `guardrails.toml` + `results/metrics.sqlite`. | [`DesignPrinciples.md`](DesignPrinciples.md), [`BootstrapAndGuardrails.md`](BootstrapAndGuardrails.md), [`CodeDatabase.md`](CodeDatabase.md) |
| **Phase 1** | Second-class runtime functions, `IsFlat` unboxed tier + arena `data`, `Refines Rep Spec`, greedy `PathMap` + split `EdgeMap`, zero-closure multicore `glam-eval::ObjectEvaluator` (Blelloch parallel `array_scan`/`reduce`/`tabulate`/`map`, linear `array_set`, `META` sandbox). | [`DataAndAcceleration.md`](DataAndAcceleration.md), [`ObjectModel.md`](ObjectModel.md) |
| **Phase 2** | Canonical zero-dep S-expr IR (`glam tx`, `glam view --src`, `--json` diagnostics), declarative object-level `*.META.{doc,view,proof,tactic,mutant}.*`, sidecar PCC extraction. | [`AuthoringAndSpecs.md`](AuthoringAndSpecs.md), [`VerificationAndSearch.md`](VerificationAndSearch.md) |
| **Phase 3** | Real runnable pure-`glam` Linux ELF64 binaries (`stdlib/{elf64,isa_x86_64,isa_rv64i}.glam`) verified by Hoare VCs, `readelf`, 5/5 killed law mutants per target, and native `x86-64` + emulated `RV64I` execution. | [`FoundationAndEffects.md`](FoundationAndEffects.md), [`AuthoringAndSpecs.md`](AuthoringAndSpecs.md) |
| **Phase 4** | Zero-dep `QF_ABV` Ackermannizer + Tseitin bit-blaster + linear-time LRAT checker (`glam-verify`), isolated CaDiCaL 2.2.1 + `z3`/`cvc5` differential oracle (`glam-solver`), deterministic parallel `ArgMin` superopt, scoped `O(cone)` law mutation, and Proof Stressors 1–3 (`tlv_proto`, `loops_rv64i`, `rv64_codecs`). | [`VerificationAndSearch.md`](VerificationAndSearch.md), [`BootstrapAndGuardrails.md`](BootstrapAndGuardrails.md) |
| **Phase 4.5** | Unified prefix-object hierarchy, open `:data`/`:struct` inheritance, 7-form lattice (`:remove`), `final`/`prior` + strict `depth`, QTT-sigil syntax, single-hash `SpecHash`, `asm.result` + `conf.*`, composable `-p`/`-u` CLI flavors, total type-first overflow arithmetic (`stdlib/arith.glam`), subjective `:opaque`/`:linear`/`:unique`, structural `&T` borrows, `:try-alt`/`:speculate`, second-class trait bundles, Abelian `def_eq` + implicit synthesis, cone-of-effect parallel fast gate, and Core Stressors 4–10 (`units`, `ranged_int`, `substructural`, `refines_view`, `blob_rope`, `codata_lazy_dir`, `speculate_crdt`). | [`ObjectModel.md`](ObjectModel.md), [`FoundationAndEffects.md`](FoundationAndEffects.md), [`DataAndAcceleration.md`](DataAndAcceleration.md), [`AuthoringAndSpecs.md`](AuthoringAndSpecs.md), [`CodeDatabase.md`](CodeDatabase.md) |
| **Typed AST Separation** | Completed (`fc65191`, `e70d152`): closed `BuiltinId` + typed `GlobalKey` (`Slot`/`Builtin`/`Layer`/`Prior`/`Meta`) in `glam-kernel`, dedicated `O(1)`-stack `ObjTerm` + `SlotRef` + `SchemaRef` + `ObjCtorRef` + `ReadDep::RootAnchored` + typed wire envelope in `glam-obj` lowering cleanly to `glam_kernel::Term` at Phase 5.5 → 6; zero residual `@...:`/`:` string sentinels across all 8 crates. | [`plans/TypedAstSeparation-2026-12-31.md`](plans/TypedAstSeparation-2026-12-31.md) |
