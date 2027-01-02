# Pre-Phase-5 Comprehensive Audit Plan *(Archived — Superseded by `PrePhase5Audit-2027-01-02.md`)*

> **Archival Notice (2027-01-02):** Rounds 1–20 (`569/569` C/H/M closed at `5f5955f`) are retained here as historical record. Post-`ErasedIr` / GADT+Quotient / Linear-State-Lenses / `FlatSlab` / `AutoPar` / Deterministic-Concurrency auditing continues in [`PrePhase5Audit-2027-01-02.md`](PrePhase5Audit-2027-01-02.md), with all 6 still-live deferred Low items migrated there (`R12-S3-L3` and `R12-S3-L4` were superseded by `ErasedIr`).

- **Date:** 2026-12-30
- **Status:** Archived / Superseded by [`PrePhase5Audit-2027-01-02.md`](PrePhase5Audit-2027-01-02.md) (Rounds 1–20 `569/569` C/H/M closed at `5f5955f`).
- **Baseline Commit:** `f1063a6` (`main`, post-Phase 4.5e + `rustc 1.101.0` clippy cleanup; `glam-kernel` at `2,496 / 2,500` non-test LOC; warm gate `4.72 s`, 67/67 fast + 11/11 stress green)
- **Scope:** All 8 workspace crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`, `glam-solver`, `glam-db`, `glam-cli`), all **15** `stdlib/*.glam` modules, build/test scripts (`scripts/check.sh`, `scripts/run_tests.py`, `scripts/metrics.py`), and `docs/*.md`.
- **Methodology Source:** Adapted for `glam` from [`ZedPL/language-debugging-checklist/SKILL.md`](https://github.com/ZedPL/language-debugging-checklist/blob/main/SKILL.md) (two-track top-down + bottom-up verification).

> **Why audit before Phase 5?**
> Phase 5 scales `$GLAM_HOME` to 100k+ slots, adds full evaluator TCO, mark-and-sweep GC, `glam fuse`, LSP, and distribution. Any latent soundness hole in `glam-kernel`, cache-key mismatch in `glam-obj`/`glam-db`, arithmetic discrepancy between `whnf`/`eval`/`bitblast`, or dead/stubbed path in `glam-eval`/`glam-verify`/`glam-cli` becomes far more expensive to diagnose once overlaid caching, TCO trampolines, and network distribution sit on top.

---

## 0. Core Operating Laws (Anti-Self-Deception Rules)

1. **Zero-Trust Reachability (`main()` Outward):** Assume every pass, optimization, proof checker, and stdlib function is dead, stubbed, or silently bypassed until proven live on a production path reachable from `crates/glam-cli/src/main.rs` (or an explicitly documented library API boundary).
2. **Mandatory Red-Then-Green (RTG) Regression Test per Bug:** Never fix a bug without first writing a minimal failing regression test that reproduces the exact failure mode (`RED`), verifying it fails for the right reason, applying the fix, and proving it passes (`GREEN`).
3. **Negative Controls Prove Every Gate Can Fail:** Every check, invariant verifier, scaling test, soundness guard, and law mutant must have an adversarial negative control proving it actually rejects violations (e.g., an intentional `O(n^2)` loop breaks the scaling gate; a flipped LRAT clause ID breaks the proof checker; a leaked `&T` or duplicate `!x` breaks QTT checking).
4. **Anti-Shadow-Test & Fail-Closed Discipline:** Never assert on mocked/re-implemented Rust formulas when a real `glam` object/CLI invocation is being audited; never silently coerce, wrap, drop proofs, or fall back to an unchecked path when an invariant fails.
5. **Equal Rigor for `stdlib/*.glam`:** Treat all **15** `stdlib/*.glam` modules as first-class production code (same mutant-kill quality, zero accidental kills, zero shadow proofs, real execution/extraction verification).
6. **Forensic Bug-Fix Workflow (Adapted to Repo Git Policy):**
   - Fix **one unique bug (or tightly coupled root cause) per commit/feature branch**, with its RTG test, root-cause note, and updated ledger entry below.
   - Merge `--no-ff` into local `main` once `./scripts/check.sh` (and any impacted stress cones) pass; **never `git push` unless explicitly requested by the user**.
   - Record every finding (including `FALSE POSITIVE` rejections) in the **Findings & Adjudication Ledger** (§11) so audit work stays auditable and non-repetitive.

---

## 1. Track 1 — Completeness, Reachability Census, CLI/HTTP Honesty & Real Coverage

**Goal:** Eliminate dead passes, orphaned prototype code, silent CLI/HTTP stubs, and coverage theater.

### 1.1 Transitive Reachability Census from `glam-cli/src/main.rs`
- Trace public modules and functions across all 8 crates from `crates/glam-cli/src/main.rs`.
- **Specific suspected dead/legacy seams to inspect closely:**
  - `crates/glam-eval/src/asm.rs` & `crates/glam-eval/src/builder.rs` (Phase 0 direct-style Rust emitters vs. live Phase 1–4.5 pure-`glam` `ObjectEvaluator` path — confirm what is actively used by `glam-cli`, `glam-verify`, or benchmarks vs. historical Spike 2 code).
  - `crates/glam-verify/src/hoare.rs` & `crates/glam-verify/src/vc_sexpr.rs` vs. `vc_value.rs` (confirm whether legacy string/S-expr VC paths still handle real CLI/DB objects or have diverged from typed `VCList` decoding).
  - `crates/glam-db/src/demo.rs` (confirm clear isolation from production commands).
  - Unreferenced `PrimOp`s or `Term` variants in `glam-kernel` that are never elaborated by `glam-obj::sexpr` or never handled by `glam-eval::eval`.
- Classify every unreachable item as: `(a) wire it into production`, `(b) explicitly document as public library/benchmark surface`, or `(c) delete`.

### 1.2 CLI, Flag, Config & HTTP Endpoint Honesty Audit
- Audit every subcommand and flag in `crates/glam-cli/src/main.rs`, `commands.rs`, `layers.rs`, `http_server.rs`, `http_client.rs`, and `glam shell`:
  - Every flag (`-p`, `-u`, `--target`, `--entry`, `--json`, `--trust-proofs`, `--home`, `GLAM_HOME`, `GLAM_PROJECT`, `GLAM_USER`, `glam:(...)` inline specs, remote URLs, multi-layer C3 composition) must actually affect behavior and emit non-zero exit codes + structured `--json` errors on invalid input.
  - Check HTTP `/v1/...` endpoints for malformed requests, path traversal, unbounded body sizes, wrong HTTP status codes, and XSS/escaping on rendered `META.view.html` / sandboxed pages.

### 1.3 Real Coverage & Phase-Change Boundary Matrix (`T-1, T, T+1`)
- Run real line/branch coverage (`cargo llvm-cov` if available, or instrumentation check) on core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`).
- Explicitly test phase-change thresholds at **`T-1, T, T+1`**:
  - Parallel thread-dispatch chunk thresholds in `glam-eval` (`parallel_tabulate`, `parallel_map`, `parallel_reduce`, `parallel_scan`, `dir_tabulate_lazy`).
  - `glam-kernel` `whnf` / `def_eq` fuel limits and `abelian_eq` term-size edges.
  - `glam-eval` `BlobRope` chunking/rebalancing thresholds and ping-pong arena watermark boundaries.
  - `glam-hash` BLAKE3 chunk boundaries (`1023, 1024, 1025`, `2047, 2048, 2049` bytes) vs. reference `b3sum` / official test vectors.
  - `glam-obj` C3 diamond merge limits, `PathMap` empty/exact/prefix/terminal-`""` boundaries, and `glam-db` bundle/SQLite batch sizes.

**Pass Criteria:** Zero unexamined unreachable modules; 100% of CLI flags & HTTP routes verified live with error-path tests; BLAKE3 matches official test vectors across chunk boundaries; all `T-1, T, T+1` phase transitions pass bit-identically.

---

## 2. Track 2 — Multi-Pass Independent Line-by-Line Critical Code Review

**Goal:** Catch subtle logic bugs, edge-case panics, unsound shortcuts, and cache-invalidation gaps via structured independent review.

### Review Slices (5 Focused Passes)
| Slice | Target Files | Primary Bug Classes to Hunt |
|---|---|---|
| **S1: Kernel TCB** | `crates/glam-kernel/src/{term,usage,prim,check,lib}.rs` | De Bruijn shift/subst off-by-one, QTT multiplicity leaks, `Borrow`/`TryAlt`/`Lazy` escape, `Prop` irrelevance leaks into `Type`, `def_eq` congruence/eta unsoundness, `check_structural_rec` termination bypass, `whnf` non-termination or silent fuel truncation |
| **S2: Object & Surface IR** | `crates/glam-obj/src/{path,spec,c3,resolve,cache,infer,envelope,sexpr}.rs` | Split `EdgeMap` (`defs`/`refs`) composition bugs, C3 linearization non-determinism, 7-form lattice (`:remove` + re-`:introduce`) corner cases, `InterfaceHash`/`ImplHash` under-invalidation, `:alias`/`:auto`/`:_` elaboration bugs, printer/parser lossiness |
| **S3: Staged Evaluator** | `crates/glam-eval/src/{value,eval,arena,artifact,algebra,asm,builder}.rs` | `0`-erasure skipping live side-checks, `ArrayBuf` type/bounds/promotion bugs, `LazyHandle` closure or unique-value capture, `1T != 4T` nondeterminism, `ArenaTracker` underflow/skew under parallel execution, `BlobRope`/`Dir` Merkle hash collisions |
| **S4: Verifier & Solvers** | `crates/glam-verify/src/{vc,vc_value,vc_sexpr,bitblast,lrat,hoare,mutate,search}.rs`, `crates/glam-solver/src/{cadical,external_smt}.rs` | `QF_ABV` Ackermannization unsoundness, signed/unsigned BV bit-blast mismatches, LRAT checker accepting invalid/empty/out-of-range/duplicate-literal proofs, `GoalHash` missing assumptions/types, mutant timeout/accidental-kill misclassification, `ArgMin` tie-breaking instability |
| **S5: DB, Bundles & CLI** | `crates/glam-db/src/{backend,bundle,codec,types,vcs,error}.rs`, `crates/glam-cli/src/{main,commands,layers,http_server,http_client,json}.rs` | `CasEnvelope` decode/rehash panics or trailing-byte acceptance, OCC race conditions in `land_draft`, proof-cache trust confusion (`--trust-proofs` vs verified), `SpecHash` vs `ContentHash` mismatches, SQLite transaction atomicity, CLI error swallowing |

### Adjudication Protocol
- Each candidate finding must be independently verified against the source code and adjudicated as **`CONFIRMED`**, **`PARTIAL`**, or **`FALSE POSITIVE`** with file:line citations.
- Every `CONFIRMED` or `PARTIAL` bug enters the §11 ledger and requires an RTG test before patching.

### Methodology Lesson Learned (Post-Round 14 — Vertical vs. Horizontal Cross-Cutting Passes)
Running 14 consecutive rounds with the **same 5 vertical crate-boundary slices (`S1`–`S5`)** was highly effective at finding local soundness, metering, and cache bugs (`452/452` fixed), but it created a structural blind spot: each slice auditor stayed inside its crate boundary and patched *symptoms* at its seams rather than challenging *cross-cutting architectural flaws* shared across crates. Two major examples only became obvious when stepping back after Round 14:
1. **Stringly-typed `Term::Global(String)` multiplexing across 4 crates** (`@prior.`, `^`, `@root.`, `:builtin`, `@new:`, `@with:`, `@match:`, `@using:`, `@bundle:`, `@infer`, `@auto`, `@layer.<k>.`), which drove repeated firewall, wire-sentinel, shadowing, and cache-invalidation findings across `S2`, `S3`, and `S5` -> now addressed by [TypedAstSeparation-2026-12-31.md](../plans/TypedAstSeparation-2026-12-31.md).
2. **Abelian normalization inside `glam-kernel::def_eq` + broad `Term` surface**, which forced `S1` (`whnf`/`def_eq`) and `S3` (erasure/type-hinting) to chase recurring congruence/SR bugs while pushing `glam-kernel` to `5,477` LOC -> now addressed by [KernelSimplificationAndLean-2026-12-31.md](../plans/KernelSimplificationAndLean-2026-12-31.md).

**Updated Audit Protocol for Future Rounds (Pre-Phase-5 Certification & Beyond):**
- **Alternate Vertical & Horizontal Passes:** Pair crate slices (`S1`–`S5`) with explicit **Horizontal Cross-Cutting Architectural Slices**:
  - **H1 (AST & Representation Boundaries):** Hunt stringly-typed invariants, sentinel smuggling, and missing phase-separation types across crate seams.
  - **H2 (Invariant Duplication & TCB Minimization):** Identify invariants checked in 2+ crates (`envelope` vs `resolve` vs `kernel` vs `eval` vs `vcs`) or logic that can be moved out of `glam-kernel` without weakening soundness.
  - **H3 (End-to-End Threat & Cost Flows):** Trace hostile inputs and cache invalidations end-to-end across `sexpr`/`envelope` -> `resolve` -> `kernel` -> `eval` -> `verify` -> `db`.
- **Root-Cause Clustering Trigger (`>= 3` findings rule):** Whenever a single mechanism (e.g., ambient builtins, wire sentinels, `abelian_eq`) generates `>= 3` findings across rounds, pause local patching and evaluate a structural refactor instead of layering another guard.

---

## 3. Track 3 — Top-Down Pipeline, Lexer/Parser Torture & Cache-Poisoning Torture

**Goal:** Ensure the front-end and incremental cache cannot be tricked, desynchronized, or poisoned.

### 3.1 Lexer, Unicode & Literals Corner-Case Matrix
- Stress `crates/glam-obj/src/sexpr.rs` tokenizer & parser on:
  - Deeply nested parentheses (`10k+` depth — must not stack-overflow).
  - Unterminated strings, invalid hex escapes, odd-length `#x"..."` blobs, embedded NUL/control bytes, UTF-8 multi-byte identifiers & comments, BOM, `\r\n` vs `\n`, EOF mid-comment / mid-token.
  - Integer literal boundary values (`0`, `1`, `i8::MIN` = `-128`, `i8::MAX` = `127`, `u8::MAX`, `i64::MIN`, `i64::MAX`, `u64::MAX`, overflow by `+1`/`-1`, negative literals on unsigned types).
  - Invalid `@<alg>:<hex>` hash literals (wrong alg, wrong length, uppercase vs lowercase normalization, bare `@<hex>` or `@b3:...` must be rejected).
  - Sigil collisions (`$`, `!`, `~`, `&`, `^`, `_`, `:`) in every syntactic position.

### 3.2 Lossless `parse(print(t)) == t` Roundtrip Suite
- Construct a comprehensive AST corpus covering **every** `SpecNode`, `PatchOp` (all 7 lattice forms), `EdgeMap` (`Unified` & `Split`), `DataDecl`, `StructDecl`, `Term` variant, `PrimOp`, `Borrow`, `TryAlt`, `Lazy`, `Rec`, `Match`, and `META.*` forms.
- Verify `parse(print(spec)) == spec` produces bit-identical `SpecHash` (and `parse(print(parse(src)))` is idempotent).

### 3.3 `InterfaceHash` / `ImplHash` Cache-Poisoning Torture
- Adversarially mutate **every** subtle dependency boundary and assert cached `ResolvedObject`, `CheckCache`, `EvalCache`, and `ProofCache` (`GoalHash`) never return stale results:
  1. Change a transparent `:alias` or `:unfold`-ed slot body -> downstream `Impl` dependents MUST invalidate; pure `Interface` dependents MUST stay cached.
  2. Change an `:opaque` type's representation -> callers without `(:unfold T)` stay cached; methods inside `:extend T` or with `(:unfold T)` invalidate.
  3. Change a `PathMap` / split `EdgeMap` (`defs` vs `refs`) on an inherited parent -> resolved slots, `prior` chains, and `GoalHash`es update cleanly.
  4. `:remove` and re-`:introduce` a slot with a different type or body -> zero stale cache reuse.
  5. Edit a `META.doc.*` slot -> proof cache and `asm.result` cache MUST NOT invalidate (zero false invalidation), while doc queries DO reflect the edit.
  6. Import a `glam-bundle-v1` with a tampered LRAT certificate or mismatched `GoalHash` -> default `glam import` MUST reject (fail-closed) and leave `durable.sqlite` / `cache.sqlite` untouched.

---

## 4. Track 4 — Adversarial `glam-kernel` QTT & Type-System Soundness Probing

**Goal:** Actively try to break `glam-kernel` (`2,496 / 2,500` LOC TCB) across every soundness axis. Every attack below MUST be rejected by `glam-kernel::check` (and recorded as permanent adversarial unit tests).

1. **`0`-Erasure Leak Attacks:** Attempt to branch (`:if`, `:match`), return, project, or emit bytes from a `Usage::Zero` (`~x`) variable into a `1`/`ω` runtime term (both directly, via `:let`, via `:proj`, via `:match` scrutinee, and inside `:lazy`).
2. **`:linear` / `:unique` Drop & Duplication Attacks:**
   - Duplicate `!x` in two branches of a pair/record/ctor/application.
   - Drop `!x` in only one branch of `:if` / `:match` / `:try-alt`.
   - Use `!x` inside a `:rec` body or `for_range` / `array_map` / `array_tabulate` closure invoked `0` or `>1` times.
   - Capture `!x` or `&x` inside `Term::LazyVal`.
3. **Structural Read-Only Borrow (`&T`) Escape & Mutation Attacks:**
   - Return `&x` out of `(:borrow !x as &rx in ...)` (directly, inside a pair/record/ctor/array, or via `:let`).
   - Mutate or consume `!x` inside the borrow scope while `&rx` is live.
   - Forge `&T` without a valid linear/unique source or smuggle `&T` across `:try-alt` / `Rec`.
4. **Second-Class Function & Closure-Smuggling Attacks:**
   - Store a runtime `1`/`ω` `:lam` inside a `:record`, `:pair`, `:ctor` (monomorphic & polymorphic `:data`), `:array`, or `:lazy`.
   - Return an escaping runtime `:lam` from a `:match` / `:if` / `:let` / polymorphic identity function.
   - Ensure `0`-erased `:pi`/`:lam` proofs remain allowed where valid and cannot leak into runtime positions.
5. **Subjective `:opaque` Encapsulation Attacks:**
   - Construct, pattern-match, or `:proj` an `:opaque` type from outside its defining `:extend` prefix without explicit `(:unfold T)`.
   - Attempt to bypass `:linear`/`:unique` via an external `:override` or `:extend` that is not privileged to see the representation.
6. **Inductive Positivity & Termination Bypass Attacks:**
   - Negative / non-strictly-positive recursive `:data` definitions (e.g., `(Bad -> Bad) -> Bad`, nested through polymorphic containers).
   - Non-structurally-decreasing `:rec` calls (passing unchanged scrutinee, reconstructed term, or indirect alias).
   - Universe/level inconsistencies (`Type : Type` Girard-style loops) and `Prop` elimination into `Type` (large elimination of erased proofs).
7. **`whnf` / `def_eq` / `abelian_eq` / Record-Eta Soundness Attacks:**
   - Test `def_eq` fuel exhaustion: confirm fuel exhaustion fails closed (`false` / error), never silently treats distinct terms as equal.
   - Test `abelian_eq` across mixed widths (`U8` vs `U32` vs `U64`), mixed signed/unsigned casts, and `add.exact` vs `add.wrap` (verify `add.exact` without a valid proof is never forged).
   - Test record-eta on empty records, linear records, mismatched field order, and open `:struct` subtypes.
   - Test simultaneous multi-parameter `subst_params` and `Match` binder De Bruijn shifting on nested 3+ parameter polymorphic inductives.

---

## 5. Track 5 — Numerics, 3-Way Parity & Adversarial Proof/Solver Integrity

**Goal:** Guarantee bit-exact agreement across all 3 evaluation engines and prove the verifier cannot accept forged proofs.

### 5.1 Total Integer Arithmetic 3-Way Parity (`whnf == eval == bitblast`)
- Exhaustive boundary + randomized matrix across **all 8 integer widths** (`U8, U16, U32, U64, I8, I16, I32, I64`) and **every** arithmetic/bitwise/shift/cast `PrimOp`:
  - Edge values: `0, 1, 2, MAX-1, MAX`, and for signed: `MIN, MIN+1, -2, -1`.
  - Critical corners: `MIN / -1`, `MIN % -1`, `x / 0`, `x % 0`, `MIN.sub.wrap(1)`, `MAX.add.wrap(1)`, shift amounts `0, 1, w-1, w, w+1, 64, u64::MAX`, widening `mul.wide` (`hi * 2^w + lo == exact`), `add.carry`, `sub.borrow`, signed/unsigned `IntCast` widening & truncation.
  - Assert **exact 3-way agreement** between:
    1. `glam-kernel::prim::eval_prim` (`whnf` compile-time reduction),
    2. `glam-eval::ObjectEvaluator` (runtime evaluation), and
    3. `glam-verify::bitblast` (SAT/CNF bit-blasting checked via CaDiCaL + `z3`/`cvc5`).

### 5.2 Adversarial LRAT Witness Forgery & `QF_ABV` Soundness
- Feed corrupted/forged LRAT certificates directly into `glam-verify::lrat::verify_lrat`:
  - Missing empty clause `[]`; premature empty clause without valid RUP chain; invalid/missing hint ID; deleted clause referenced later; duplicate clause ID; out-of-range literal `0` or `> max_var`; duplicate/complementary literals in a clause; truncated/trailing bytes; RAT clauses (verify explicit rejection if unsupported).
- Run `QF_ABV` Ackermannizer + bit-blaster differential corpus against **`z3` and `cvc5`** covering:
  - Read-over-write (`select(store(m, a, v), b)`) with aliasing and non-aliasing symbolic addresses, overlapping multi-byte loads/stores, nested `ite`, array equality, and intentionally `SAT` (counterexample) formulas alongside `UNSAT` formulas.
- Verify `TrustedExternally` results are clearly tagged and never masquerade as locally checked `LratVerified` certificates.

---

## 6. Track 6 — Coverage-Guided Fuzzing & Structured Differential Fuzzing

**Goal:** Find panics, OOMs, hangs, and semantic divergences that hand-written tests miss.

### 6.1 Untrusted-Input Crash/Hang Fuzzing (Bounded Harnesses)
Run deterministic seed-replayable fuzz harnesses (and `cargo-fuzz`/libFuzzer if installed, or fast in-repo seeded corpus fuzzers with hard per-input timeouts) over every parser/decoder surface:
1. `glam_obj::sexpr::parse_tx` / `parse_term` (arbitrary UTF-8 & malformed S-exprs).
2. `glam_hash::CasEnvelope::decode` & `glam_obj::envelope::decode_spec` (arbitrary bytes, bogus `RefIdx`, truncated lengths, unknown `HashAlg`).
3. `glam_db::bundle::import_bundle` (`glam-bundle-v1` wire decoder).
4. `glam_verify::lrat::verify_lrat` & `vc_sexpr` decoder.
5. `glam_cli::http_server` request parser / router.

**Invariant:** Zero panics, zero stack overflows, zero unbounded allocations, zero hangs (`<= 50 ms` per malformed input).

### 6.2 Grammar-Aware Structured Differential Fuzzing
Generate thousands of valid well-typed random `glam` terms / small specs and assert:
1. **Printer/Parser Roundtrip Oracle:** `parse(print(spec)) == spec` and identical `SpecHash`.
2. **Evaluator Determinism & Type-Preservation Oracle:** `whnf(term) == eval_1T(term) == eval_4T(term)` (on terminating pure expressions) and `check(whnf(term), ty)` succeeds (subject reduction sanity check).
3. **Solver Differential Oracle:** Random `QF_ABV` VCs satisfy `cadical_plus_lrat(vc) == z3(vc) == cvc5(vc)` (and every `UNSAT` LRAT certificate passes zero-solver `verify_lrat`).

---

## 7. Track 7 — Bottom-Up Emitted Binary & Disassembly Audit (`x86-64` & `RV64I`)

**Goal:** Inspect the *actual emitted bytes* of our pure-`glam` binaries from the bottom up, without trusting the generator's claims.

- Extract and inspect all real ELF64 artifacts emitted by `stdlib/{elf64,isa_x86_64,isa_rv64i,loops_rv64i}.glam`:
  1. **`readelf -a` structural audit:** valid `ELF64` header, exact `e_entry` inside executable `PT_LOAD`, strict **W^X** segment flags (`PF_R | PF_X` for code, `PF_R` for rodata — zero `RWE` segments), exact `p_offset % p_align == p_vaddr % p_align`, `p_filesz <= p_memsz`, zero overlapping segments, zero trailing unreferenced junk bytes.
  2. **Direct disassembly inspection (`objdump -d` / `llvm-objdump` / decoder cross-check):**
     - Verify every emitted `x86-64` instruction matches its stated Hoare transition in `stdlib/isa_x86_64.glam` (register numbers, sign-extended immediates, syscall register conventions `rax`/`rdi`/`rsi`/`rdx`, stack alignment, exit code).
     - Verify every emitted `RV64I` instruction (including backpatched loop branches in `stdlib/loops_rv64i.glam` and scattered B-type immediates in `stdlib/rv64_codecs.glam`) decodes identically under an independent disassembler/decoder (`objdump`/reference decoder), with exact PC-relative branch targets.
  3. **Real execution + determinism:** Execute native `x86-64` ELF64 on Linux and `RV64I` ELF64s on our emulator (and `qemu-riscv64` if installed), confirming exact `stdout`, exit codes, and `1T == 4T` bit-identical SHA/BLAKE3 digests of emitted binaries.

---

## 8. Track 8 — Concentric Algorithmic Scaling, Multi-Core Scaling & Profiling

**Goal:** Prove every pipeline ring scales at `<= O(n log n)` (`1x -> 8x` time ratio `<= 9.5x`) and catch hidden allocations, lock contention, or superlinear regressions before Phase 5's 100k-slot target.

### 8.1 Concentric Rings (`1x -> 2x -> 4x -> 8x` + Intentional `O(n^2)` Negative Control)
| Ring | Component / Pass | Workload | Target Scaling |
|---|---|---|---|
| **Ring 0** | `glam-hash` | BLAKE3 hashing + `CasEnvelope` encode/decode/rehash | `O(n)` (`1x->8x <= 9.5x`) |
| **Ring 1** | `glam-obj::sexpr` | Wide `:tx`, deep `:let*`, large `#x"..."` blobs, escaped strings | `O(n)` (`doubling <= 2.6x`) |
| **Ring 2** | `glam-obj` (`c3`/`resolve`/`cache`) + `glam-kernel::check` | Wide flat object, deep inheritance chain, 1-slot contract-preserving leaf override | `O(n log n)` full, `O(change)` incremental (`<= 50 ms` @ 1k slots) |
| **Ring 3** | `glam-eval` (`ObjectEvaluator`, `BlobRope`, `Dir`, `ArenaTracker`) | `array_tabulate`/`map`/`reduce`/`scan`, `BlobRope` slice, 10k-entry lazy `Dir` surgical 1-entry extract, ping-pong `for_range` | `O(n)` bulk, `O(log n)` rope/dir slice, `O(live_state)` peak nodes |
| **Ring 4** | `glam-verify` (`lrat`, `bitblast`) + `glam-db` (`export`/`import`/`verify`) | Linear-time LRAT verification on growing proofs; bundle export/import; incremental `glam check`/`verify` | `O(n)` LRAT check; `O(cone)` verification |

- **Mandatory Negative Control:** Include a harness self-test verifying that an intentional `O(n^2)` probe cleanly trips the scaling threshold (`> 9.5x` on `1x -> 8x`), proving the gate cannot silently rubber-stamp quadratic code.

### 8.2 Physical Multi-Core Scaling & System Profiling
- Benchmark `glam-eval` bulk ops (`array_tabulate`, `array_scan`, `par_reduce`, `ArgMin` superopt) at `1T -> 2T -> 4T` (asserting bit-identical BLAKE3 hashes across all thread counts and measuring real wall-clock speedup).
- Run `perf stat` (or `/usr/bin/time -v` + `strace -c` if `perf_event_paranoid` restricts hardware counters) on key `glam` workloads to inspect:
  - Peak RSS (confirm ping-pong arenas and lazy `Dir` do not bloat RSS).
  - Syscall count on cold `glam --version` / incremental `glam check` (confirm SQLite/blob I/O stays tight).
  - Hot Rust functions in `glam-eval` / `glam-obj` / `glam-kernel` (informing both the `FlatSlab` refactor and Phase 5 overlay cache).

---

## 9. Track 9 — `stdlib/*.glam` Equal-Rigor Audit, Hygiene & Doc/Spec Lockstep

**Goal:** Guarantee zero technical debt in stdlib, strict workspace hygiene, and zero doc/code drift.

1. **All 15 `stdlib/*.glam` Modules Audit:**
   - Modules: `arith`, `blob_rope_stress`, `codata_lazy_dir_stress`, `elf64`, `isa_rv64i`, `isa_x86_64`, `logic`, `loops_rv64i`, `ranged_int_stress`, `refines_view_stress`, `rv64_codecs`, `speculate_crdt_stress`, `substructural_stress`, `tlv_proto`, `units_stress`.
   - For every module:
     - Verify every `META.proof.*` checks cleanly and every `META.mutant.*` kills for its **exact declared failure class** (zero accidental `ExcessParentDepth`, parse, or wrong-slot kills).
     - Verify zero shadow tests (all assertions test real `glam`-evaluated values and real `glam-verify` certificates).
     - Audit for stale conventions (e.g., old `META.out`, `self.`, bare `@<hex>`, or dead slots).
2. **Workspace & TCB Hygiene:**
   - Verify `#![forbid(unsafe_code)]` at the top of every crate (`lib.rs` and `main.rs`).
   - Verify zero third-party crates in the 5 core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`) via `cargo tree`.
   - Verify `glam-kernel` non-test LOC `<= 2,500`, stripped release binary `<= 5 MiB` target (`<= 10 MiB` cap), cold CLI latency `<= 15 ms`, warm fast gate `<= 15 s` target (`<= 30 s` cap), and `./scripts/check.sh --all-stress` 100% green.
3. **Documentation & Spec Lockstep:**
   - Check all `docs/*.md` files against the actual codebase (`PrimOp` names, CLI subcommands/flags, `guardrails.toml` thresholds, `SpecHash` / `CasEnvelope` wire layout, `Roadmap.md` links) and fix any drift.

---

## 10. Explicitly Deferred / N/A Checks (Revisit in Phase 5–6)

The following items from the generic ZedPL checklist do not apply to `glam`'s current Phase 4.5 architecture and have explicit revisit triggers:

| Checklist Area | Current Status in `glam` | Revisit Trigger |
|---|---|---|
| IEEE-754 Floats & `libm` ULP Oracle | Integer/bitvector-only by design (`DataAndAcceleration.md` §1.E) | Phase 6 when NaN-free `F32`/`F64` + pure-`glam` transcendentals are added |
| Valgrind Client Requests on Custom C Allocators & ASan/UBSan on Generated Runtime | Host workspace is 100% `#![forbid(unsafe_code)]` Rust (zero unsafe/C runtime; `CaDiCaL` is untrusted discovery isolated behind pure-Rust LRAT checking) | Phase 6 when native JIT/GPGPU or C/FFI runtime backends are introduced |
| C `-O3` Runtime Benchmark & Disassembly Parity (`gcc`/`clang`) | `glam` is a staged assembly language whose `glam-eval` is a Rust tree-walking/bulk-array interpreter, not yet a native AOT/JIT compiler | Phase 6 when JIT/GPGPU evaluator compilation lands |
| Self-Hosting Bootstrap Fixpoint & Diverse Double-Compiling (DDC) | Bootstrapped in Rust (Lean 4 mirror planned for kernel TCB first) | Phase 6 if/when `glam` self-hosts |
| Interactive LSP / FUSE Protocol Hardening | `glam fuse` and LSP are not yet implemented | Phase 5 as each subsystem lands |

---

## 11. Findings & Adjudication Ledger

### Track 1 Baseline Telemetry (`f1063a6`, `rustc 1.101.0`)
- **Workspace hygiene:** All 8 crates inherit `[workspace.lints.rust] unsafe_code = "forbid"` with zero `unsafe` occurrences; `cargo tree` confirms 0 third-party deps in all 5 core crates (`glam-hash`, `glam-kernel`, `glam-obj`, `glam-eval`, `glam-verify`); all 30 `PrimOp` and 41 `Term` variants are covered across `sexpr.rs`, `eval.rs`, and `check.rs`.
- **Reachability census:** `glam-verify::{hoare, vc_sexpr, vc_value}` are all live from `glam-db/src/vcs.rs`; `glam-db::demo` is isolated behind `glam seed-demo`; `glam-eval::{asm, builder}` serve legacy Scenario A `hoare.rs` + `spike2_bench.rs`; `glam-verify::search` is a library API exercised by `glam-solver` (no CLI subcommand yet).
- **Real coverage (`cargo llvm-cov --workspace --summary-only`):** **82.06%** lines (`27,397` lines, `78.00%` regions, `77.11%` functions). Strong TCB coverage (`blake3.rs` 98.7%, `term.rs` 98.1%, `usage.rs` 100%, `check.rs` 89.6%); lowest-coverage hotspots targeted in Tracks 3–9: `glam-obj/spec.rs` (47.1%), `glam-cli/commands.rs` (56.0%), `glam-eval/value.rs` (57.4%), `glam-verify/{vc_sexpr,vc_value,vc,lrat}.rs` (63.7%–76.1%), `glam-cli/http_server.rs` (67.3%), `glam-kernel/prim.rs` (77.7%).

### Deduplicated Track 2 Findings Ledger (82 Items: 21 Critical, 38 High, 19 Medium, 4 Low)

*Status tags: `CONFIRMED` = directly verified in live source; `CANDIDATE` = line-cited by slice auditor, awaiting RTG reproduction before fix.*

| ID | Track/Slice | Severity | Location | Summary | Adjudication | RTG Test | Fix Commit |
|---|---|---|---|---|---|---|---|
| **AUD-001** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:1213,1223,1288` | Sequential `.subst_top().subst_top()` in `whnf` (`Rec`, `LetPair`, `Borrow`) causes De Bruijn capture -> proves `Eq U64 0 1` in `Env::new()` | **FIXED** | `audit_k1_debruijn_simultaneous_subst_and_shift_escape` | `f03667d` |
| **AUD-002** | T2/S1 | **Critical** | `glam-kernel/src/term.rs:400`, `check.rs:802,1037,1135` | Unchecked negative `Term::shift` in `LetPair`, `Borrow.cont`, `Match` wraps bound vars to `Var(usize::MAX - k)` -> proves `Eq U64 1 0` | **FIXED** | `audit_k1_debruijn_simultaneous_subst_and_shift_escape` | `f03667d` |
| **AUD-003** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:85-130,317,534,949` | Strict positivity & universe bypasses (`DataTy` hardcoded `Type(0)`, no `env` unfolding/polarity check, `type_has` exempts `A -> Eq`, forward `ResourceMode`) -> proves `Eq Bool true false` & diverges | **FIXED** | `audit_k2_inductive_positivity_universe_and_dependent_params` | `27b7658` |
| **AUD-004** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:869-880` | `Term::Proj` silently drops unprojected owned `:linear`/`:unique` fields of records | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-005** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:1069-1078` | `Term::Rec` duplicates outer `:linear`/`:unique` vars captured across recursive calls | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-006** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:781-803,1158-1172` | Polymorphic `sigma_snd_usage` mismatch duplicates & drops `:linear`/`:unique` via `Sigma`/`Pair`/`LetPair` | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-007** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:478,891,1109` | Structural `&T` escape & UAF via closures returned from `Borrow.obs` and `LazyVal` capturing local closures | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-008** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:342-348,879,1017` | Owned `:unique`/`:linear` cloning out of `&T` via `borrow_field_ty` on polymorphic `Var` & opaque `Cursor` | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-009** | T2/S1 | **Critical** | `glam-kernel/src/check.rs:377,424,941,1146` | 4 `TryAlt` bypasses (linear closure, polymorphic `Var`, `DataTy` dropping `UNIQUE` from `type_args`, fail-open `type_props` `depth == 0`) | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-010** | T2/S1 | **High** | `glam-kernel/src/check.rs:311,747,858,952` | Polymorphic closure/`&T` smuggling, unvalidated `Ctor.type_args`, `LazyVal` closure capture, `U64 -> Prop` misclassified | **FIXED** | `audit_k4_ctor_type_args_polymorphic_smuggling_record_eta_and_defeq` | `eb55d18` |
| **AUD-011** | T2/S1 | **High** | `glam-kernel/src/check.rs:847-878,1461` | Duplicate record field names break record-eta (`{a=0,a=0} == {a=0,a=1}`) | **FIXED** | `audit_k4_ctor_type_args_polymorphic_smuggling_record_eta_and_defeq` | `eb55d18` |
| **AUD-012** | T2/S1 | **High** | `glam-kernel/src/check.rs:413-426,459` | Non-uniform recursive `DataTy` breaks `type_props` `copyable` analysis | **FIXED** | `audit_k3_substructural_borrow_rec_proj_sigma_tryalt_soundness` | `9b6696d` |
| **AUD-013** | T2/S1 | **High** | `glam-kernel/src/check.rs:616,644,656`, `term.rs:424` | Panics & release wrap on `Type(u32::MAX)`, `Var(usize::MAX)`, `MatchArm { field_count: usize::MAX }` | **FIXED** | `audit_k1_debruijn_simultaneous_subst_and_shift_escape` | `f03667d` |
| **AUD-014** | T2/S1 | **Medium** | `glam-kernel/src/check.rs:924-931` | `Term::DataTy` missing dependent `decl.params` substitution | **FIXED** | `audit_k2_inductive_positivity_universe_and_dependent_params` | `27b7658` |
| **AUD-015** | T2/S1 | **Medium** | `glam-kernel/src/check.rs:1345-1564` | `def_eq`/`abelian_eq`: unnormalized `IntVal`, unchecked lambda-eta, missing congruence (`Match`/`LetPair`/`Rec`), fuel reset/swallow | **FIXED** | `audit_k4_ctor_type_args_polymorphic_smuggling_record_eta_and_defeq` | `eb55d18` |
| **AUD-016** | T2/S1 | **Low** | `glam-kernel/src/prim.rs:369-377` | 32-bit `usize` truncation in `PrimOp::BytesSlice`/`BytesGet` | **FIXED** | `audit_k4_ctor_type_args_polymorphic_smuggling_record_eta_and_defeq` | `eb55d18` |
| **AUD-017** | T2/S4 | **Critical** | `glam-verify/src/vc.rs:824-883,1093`, `bitblast.rs:789` | `GoalHash` (`relevant_assumptions`) vs `BuiltInSymbolicSolver` (all `assumptions`) mismatch -> proves `Pred::False` Valid locally & via `glam import --verify-eager` | **FIXED** | `audit_v1_goalhash_smt_ident_aligned_and_model_soundness` | `eb5a598` |
| **AUD-018** | T2/S4 | **Critical** | `glam-verify/src/vc.rs:502-512` | Lossy `smt_ident` collisions (`a.b` vs `a_b`) cause false `Valid` in `z3`/`cvc5` | **FIXED** | `audit_v1_goalhash_smt_ident_aligned_and_model_soundness` | `eb5a598` |
| **AUD-019** | T2/S4 | **Critical** | `glam-verify/src/vc.rs:773,1362`, `bitblast.rs:727` | `Pred::Aligned(e, align)`: `align == 0` vacuously true; non-power-of-two `align` causes `ex_falso` in LRAT & false `Valid` in SMT2 | **FIXED** | `audit_v1_goalhash_smt_ident_aligned_and_model_soundness` | `eb5a598` |
| **AUD-020** | T2/S4+S5 | **Critical** | `glam-db/src/backend.rs:664,699`, `vcs.rs:854-899`, `bundle.rs:193` | `--trust-proofs` / `TrustedExternally` silently laundered into `VerifiedLocally`; untrusted import overwrites valid `witness_trace`; ignored `checker_ver` | **FIXED** | `audit_v2_proof_trust_boundary_qtt_on_verify_and_atomic_import` | `193a5c7` |
| **AUD-021** | T2/S4 | **Critical** | `glam-verify/src/vc_sexpr.rs:95-145,218-243,400` | `hoare-prog` syntax-keyed memory map (no aliasing), `(align A)` falsely asserts `Aligned(rdx, A)` on x86-64, mutable RV64 `x0` | **FIXED** | `audit_v3_vc_sexpr_hoare_and_vc_value_soundness` | `b470857` |
| **AUD-022** | T2/S4 | **Critical** | `glam-verify/src/hoare.rs:32,209-413,496-529` | Scenario A `hoare.rs`: `emit_opaque_call` misses `RA` clobber, silent 12-bit `imm12` masking, epilogue `SymState` divergence, unsound CFG joins/splice | **FIXED** | `audit_v3_vc_sexpr_hoare_and_vc_value_soundness` | `b470857` |
| **AUD-023** | T2/S4 | **High** | `glam-verify/src/lrat.rs:112,210,284,372,444` | Trusted LRAT checker: 20-byte 32 GiB OOM DoS (`ensure_var`), `-i32::MIN`/`-i64::MIN` negation overflow, missing `lit == 0`, trailing-`0`, duplicate-lit handling | **FIXED** | `audit_v4_lrat_hardening_mutate_panic_and_search_determinism` | `144316f` |
| **AUD-024** | T2/S4 | **High** | `glam-solver/src/external_smt.rs:97-164` | Pipe deadlock on `> 64 KiB` models/queries + unconditional `(get-model)` exit-1 forcing ignored exit status/stderr | **FIXED** | `audit_v4_external_smt_pipe_deadlock_errors_and_cadical_duration_max` | `144316f` |
| **AUD-025** | T2/S4 | **High** | `glam-verify/src/vc_sexpr.rs:70-87` | Duplicate `(goal ...)` silently drops earlier proof obligations | **FIXED** | `audit_v3_vc_sexpr_hoare_and_vc_value_soundness` | `b470857` |
| **AUD-026** | T2/S4 | **High** | `glam-verify/src/mutate.rs:93-175`, `bitblast.rs:910` | `mutate.rs` caches panics & solver timeouts as `Killed`, leaks zombie threads, slow `Survived` passes `all_caught()` via `TimedOut` | **FIXED** | `audit_v4_lrat_hardening_mutate_panic_and_search_determinism` | `144316f` |
| **AUD-027** | T2/S4 | **High** | `glam-verify/src/search.rs:64-111,236-277,384,484` | `parallel_argmin_search` `1T != 4T` tie-break nondeterminism, panic on `max_len > 16`, CEGIS `__cand_out__` collision & over-pruning | **FIXED** | `audit_v4_lrat_hardening_mutate_panic_and_search_determinism` | `144316f` |
| **AUD-028** | T2/S4 | **High** | `glam-verify/src/vc_value.rs:44-78,219-400` | Silent fallback to hardcoded canonical ctor indices on `DataDecl` lookup miss + unbounded recursion in `decode_*_inner` | **FIXED** | `audit_v3_vc_sexpr_hoare_and_vc_value_soundness` | `b470857` |
| **AUD-029** | T2/S4 | **Medium** | `glam-verify/src/bitblast.rs:108-125,999` | `decode_full_model` `sym:reg:r0` namespace collision overwrites `reg:r0` | **FIXED** | `audit_v1_goalhash_smt_ident_aligned_and_model_soundness` | `eb5a598` |
| **AUD-030** | T2/S4 | **Medium** | `glam-verify/src/vc.rs:335-360,777-796` | Unary `(and p)`/`(or p)` invalid SMT2 for `cvc5`; exponential AST blowup in `SymExpr::simplify()` | **FIXED** | `audit_v1_goalhash_smt_ident_aligned_and_model_soundness` | `eb5a598` |
| **AUD-031** | T2/S4 | **Medium** | `glam-solver/src/cadical.rs:53-87,118` | LRAT collector ignores `restored == true` clauses, silently drops unmapped hints, `Instant::now() + Duration::MAX` panic | **FIXED** | `audit_v4_external_smt_pipe_deadlock_errors_and_cadical_duration_max` | `144316f` |
| **AUD-032** | T2/S4 | **Medium** | `glam-verify/src/hoare.rs:565-575` | `package_pcc_dir` corrupted by multi-line LRAT traces + SMT2 newline injection via `vc.name` | **FIXED** | `audit_v3_vc_sexpr_hoare_and_vc_value_soundness` | `b470857` |
| **AUD-033** | T2/S2 | **Critical** | `glam-obj/src/cache.rs:95-169`, `infer.rs:176-226` | Alphabetical / Data-before-Struct registration & missing `:alias` unfolding breaks QTT linearity, uniqueness, first-order & strict positivity | **FIXED** | `audit_033_alphabetical_substructural_and_alias_positivity_rejected` | `27b7658` |
| **AUD-034** | T2/S2 | **Critical** | `glam-obj/src/cache.rs:179-195` | `CheckCache` omits `base_env` from `fact_key` (direct cache poisoning across envs) | **FIXED** | `audit_o1_cache_base_env_alias_invalidation_ctor_sentinel_and_wire_depth` | `199fee4` |
| **AUD-035** | T2/S2 | **Critical** | `glam-obj/src/resolve.rs:568-602`, `infer.rs:1452`, `cache.rs:344` | `CheckCache` & `eval_cone_hash` under-invalidation when `:alias` used by nominal `:struct` or `Ctor`-only `:data` changes | **FIXED** | `audit_o1_cache_base_env_alias_invalidation_ctor_sentinel_and_wire_depth` | `199fee4` |
| **AUD-036** | T2/S2 | **High** | `glam-obj/src/envelope.rs:537,713`, `sexpr.rs:1085` | `ctor_idx = usize::MAX` truncates to `u32::MAX` in `CasEnvelope` -> breaks roundtrip & triggers `OverrideContractMismatch` | **FIXED** | `audit_o1_cache_base_env_alias_invalidation_ctor_sentinel_and_wire_depth` | `199fee4` |
| **AUD-037** | T2/S2+S5 | **High** | `glam-obj/src/envelope.rs:592,1026`, `glam-db/src/codec.rs:195`, `vcs.rs:478` | Unbounded recursion stack-overflow DoS in wire decoders (`read_term`, `read_slot_clause`, `read_sym_*`, `read_pred`) & CAS DAG traversals | **FIXED** | `audit_o1_wire_pred_depth_and_iterative_dag_traversal` | `199fee4` |
| **AUD-038** | T2/S2 | **High** | `glam-obj/src/c3.rs:55-64,111`, `resolve.rs:1399` | Duplicate direct `MappedSpec` parents cause spurious `InconsistentMro` in `c3_merge` | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-039** | T2/S2 | **High** | `glam-obj/src/resolve.rs:1799-1838` | `ClauseKind::Extend` & `RemoveTree` inside static sub-parents converted to `FlatClauseKind::Remove` | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-040** | T2/S2 | **High** | `glam-obj/src/resolve.rs:1016-1022` | `ParentEdge::Static` inside `Extend` bypasses enclosing `EdgeMap` firewall & remaps | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-041** | T2/S2 | **High** | `glam-obj/src/resolve.rs:797-843` | Eager Phase-1 `RemoveTree` breaks Phase-2 inherited subtrees & is order-dependent in diamonds | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-042** | T2/S2 | **High** | `glam-obj/src/resolve.rs:2166-2304` | 7-form conflict lattice asymmetries (`Abstract`/`Remove` stale contract, `Remove`+re-`Introduce` vs `Override(uses_prior)`, early `AmbiguousIntroduction`) | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-043** | T2/S2 | **High** | `glam-obj/src/resolve.rs:3427`, `cache.rs:197-245` | Cross-slot `@prior` hashes wrong slot & drops binding; same-slot `PriorImpl` omits lower layers' `deps` | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-044** | T2/S2 | **High** | `glam-obj/src/resolve.rs:2555,2855-2936`, `infer.rs:212` | `(:bundle Trait Inst)` fails to lower schema members, `is_substructural_term_ty` ignores `:alias`, `(:using)` drops non-alias deps, standalone `@bundle:` leaks | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-045** | T2/S2 | **High** | `glam-obj/src/resolve.rs:750,1195,1254-1277,1582` | `EdgeMap` checks unresolved relative path in `explicit_forbid_match` & skips mapping empty path `.` | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-046** | T2/S2 | **High** | `glam-obj/src/infer.rs:843-876,1444-1450` | `infer.rs` `subst_params` De Bruijn capture & `synth_match` missing `.shift(fi)` and `BorrowTy` wrapping | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-047** | T2/S2 | **High** | `glam-obj/src/infer.rs:69-135,589-840`, `resolve.rs:619` | `synth_term` skips type/proof constructors (`Refl`, `Eq`, `Pi`, ...) and Phase 5.5 skips contracts | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-048** | T2/S2 | **High** | `glam-obj/src/sexpr.rs:604,622,3597-3634` | Silent integer literal overflow/negative-to-unsigned wrap (`256u8 -> 0u8`, `-1u8 -> 255u8`, `-129i8 -> 127i8`), `(:Type 4294967296 -> 0)`, bare `u64::MAX+1` -> `Global` | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-049** | T2/S2 | **High** | `glam-obj/src/sexpr.rs:767-809` | `(:seq (!c : Ty) ...)` fails to shift `var_ty` across nested `Let`s & breaks `(:auto ...)` steps | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-050** | T2/S2 | **High** | `glam-obj/src/sexpr.rs:2424,2892-2945,3329-3365` | Printer/parser lossiness (`Term::Match` ctor-count guessing, `fmt_term_shifted`, dropped `:unfold`, unparseable `:bytes_concat`) | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-051** | T2/S2 | **Medium** | `glam-obj/src/resolve.rs:502-513` | `lowered_contracts` ignores `impl_deps` (false `OpaqueTypeViolation` on contracts using `(:unfold T)`) | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-052** | T2/S2 | **Medium** | `glam-obj/src/resolve.rs:1418-1548` | Phase 2 prefix inheritance ignores prefix containment order (`Outer` vs `Outer.Inner`) & flattens multi-spec ancestry | **FIXED** | `audit_o2_c3_resolve_lattice_remount_edgemap_and_traits` | `19330a8` |
| **AUD-053** | T2/S2 | **Medium** | `glam-obj/src/infer.rs:1265-1360` | `infer::unify` omits `BorrowTy`, ignores post-`whnf` conflicts, mis-scopes `locals` at `depth > 0` | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-054** | T2/S2 | **Medium** | `glam-obj/src/sexpr.rs:397,1248,2021`, `envelope.rs:62` | `(:borrow)`/`:speculate` reject non-linear targets as shadowing; bare `"w"` parsed as `Usage::Many`; unvalidated `a.`/`a..b`/`_foo` slot names | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-055** | T2/S2 | **Low** | `glam-obj/src/envelope.rs:1173`, `sexpr.rs:547`, `glam-hash/src/wire.rs:60` | `unpack_spec_envelope` accepts unused/non-canonical `env.refs`; deep recursive `elab_term`/`Drop` stack overflow; `WireWriter` `u32`/`u8` truncation | **FIXED** | `audit_o3_infer_sexpr_literals_seq_printer_and_envelope_checks` | `8aad142` |
| **AUD-056** | T2/S3+S5 | **Critical** | `glam-eval/src/artifact.rs:268`, `eval.rs:1231`, `glam-db/src/vcs.rs:1357-1396` | Unvalidated `Dir` entry names (`""`, `.`, `..`, `/`, `\`, NUL) allow arbitrary path traversal / disk overwrite in `glam extract` & flattening collisions | **FIXED** | `audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope` | `fe437f2` |
| **AUD-057** | T2/S3 | **Critical** | `glam-eval/src/eval.rs:1285,1326`, `artifact.rs:227-253` | `LazyArtifact` infallible thunk silently turns eval errors / `StepBudgetExhausted` into permanent 0-byte `BlobRope::Empty` cached in `OnceLock` | **FIXED** | `audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope` | `fe437f2` |
| **AUD-058** | T2/S3 | **High** | `glam-eval/src/eval.rs:539,1282,1323`, `artifact.rs:227` | Strong `Arc<ObjectEvaluator>` reference cycle leaks every evaluator memoizing a lazy `Dir` | **FIXED** | `audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope` | `fe437f2` |
| **AUD-059** | T2/S3 | **High** | `glam-eval/src/algebra.rs:59-75,132-145` | `WriteOncePool::combine` missing `.dedup()` (breaks idempotence/associativity) & unsorted `ensure` (`1T != NT`) | **FIXED** | `audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope` | `fe437f2` |
| **AUD-060** | T2/S3 | **High** | `glam-eval/src/artifact.rs:56,75,136,145,184` | `BlobRope::read_into` panics on `offset + count` overflow & `LazyLeaf` length mismatch (`content_hash != to_bytes`) | **FIXED** | `audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope` | `fe437f2` |
| **AUD-061** | T2/S3 | **High** | `glam-eval/src/eval.rs:628-639,722-738` | `0`-erasure parity: `Term::Ctor` eagerly evaluates `Usage::Zero` fields & `Term::Pair` eagerly evaluates `Prop` `snd` | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-062** | T2/S3 | **High** | `glam-eval/src/eval.rs:853-1042` | Structural `Rec` self-reference crashes inside lambdas, combinators, `LazyVal`, nested `Rec`; curried `Rec` rejected | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-063** | T2/S3 | **High** | `glam-eval/src/eval.rs:701-715` | `Term::LazyVal` silently erases captured second-class callables to `Value::Erased` | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-064** | T2/S3 | **High** | `glam-eval/src/eval.rs:614,789,884-1042` | Second-class callable dispatch failures on `Term::Let`, slot aliases / `@prior` function overrides, partial apps, conditional heads | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-065** | T2/S3 | **High** | `glam-eval/src/eval.rs:1208,1352-1365` | `parallel_tabulate` unbounded `Vec::with_capacity(n)` DoS & `start + chunk_sz` overflow bypassing `max_steps`; unbounded threads in `par_pair` | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-066** | T2/S3 | **High** | `glam-eval/src/arena.rs:59-133`, `eval.rs:1131,1228,1608,1703` | `ArenaTracker` concurrent cross-thread clobbering (`1T != 4T`), missing `alloc_symbolic(1)` on 7 `Pair` sites, `Dir` lazy-handle omission | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-067** | T2/S3 | **Medium** | `glam-eval/src/value.rs:17-24,82,155,211,296` | `ArrayBuf` `PartialEq`/`content_hash` discriminant dependence (subsumed by `FlatSlab` plan) & `LazyHandle.slot` hash mismatch | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-068** | T2/S3 | **Medium** | `glam-eval/src/eval.rs:533,1433-1570` | `parallel_reduce`/`parallel_scan` inject `empty` `1 + num_chunks` times (`1T != 4T`); step-budget `1T != 4T` divergence | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-069** | T2/S3 | **Medium** | `glam-eval/src/eval.rs:598,1093-1106` | `array_set` performs `O(N)` full-buffer clone on every call instead of `O(1)` in-place linear mutation | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-070** | T2/S3 | **Low** | `glam-eval/src/eval.rs:132,1575`, `artifact.rs:23`, `asm.rs:241,499` | `eval_prim_value` 3-arg `IntExact` arity mismatch; unused `Leaf.hash` BLAKE3 recomputation; `std_eval_env` `array_map` usage mismatch; dead legacy items | **FIXED** | `audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace` | `ddc5c2f` |
| **AUD-071** | T2/S5 | **Critical** | `glam-db/src/vcs.rs:146-156,820-858,1456` | `verify_spec_hoare` (and `extract`) accepts ill-typed `Eq`/`Prop` `META.proof.*` slots as `VERIFIED` without running `check_object` | **FIXED** | `audit_v2_proof_trust_boundary_qtt_on_verify_and_atomic_import` | `193a5c7` |
| **AUD-072** | T2/S5 | **Critical** | `glam-cli/src/http_server.rs:124-184,517` | HTTP server unbounded `read_line` header OOM, unbounded thread-per-connection & missing timeouts (Slowloris), unstreamed `/v1/bundle` RAM spike | **FIXED** | `audit_d2_http_hardening_and_cli_flag_honesty` | `9d6a2ba` |
| **AUD-073** | T2/S5 | **High** | `glam-db/src/bundle.rs:138-206`, `glam-cli/src/http_client.rs:171-279` | Non-atomic import/pull persists rejected forged witnesses before verification -> 2nd `glam pull` sees `has_envelope` and silently accepts them | **FIXED** | `audit_v2_proof_trust_boundary_qtt_on_verify_and_atomic_import` | `193a5c7` |
| **AUD-074** | T2/S5 | **High** | `glam-db/src/vcs.rs:2178-2212`, `http_server.rs:517` | Unvalidated `0x02` ref hints in `import_bundle` overwrite `user/head` macros or create dangling refs; `--as` no-ops on empty `ref_hints` | **FIXED** | `audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards` | `4353b3a` |
| **AUD-075** | T2/S5 | **High** | `glam-db/src/vcs.rs:1526,1697-1930,2320,2402` | 3-tier OCC `land_draft` missing symmetric `W(draft) ∩ R(target)` check, `RemoveTree` miss, hardcoded `abi.stack_align` Hoare re-check, `--expect-base` TOCTOU | **FIXED** | `audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards` | `4353b3a` |
| **AUD-076** | T2/S5 | **High** | `glam-db/src/codec.rs:470-476`, `glam-cli/src/commands.rs:1703` | UTF-8 slicing panic `&s[..64]` in `format_term_brief`; cyclic `conf.cli.*` macro stack overflow | **FIXED** | `audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards`, `audit_d1_cyclic_user_macro_and_shell_quoting` | `4353b3a` |
| **AUD-077** | T2/S5 | **High** | `glam-cli/src/commands.rs:445-460` | `glam tx -e <sexpr>` returns early ignoring all subsequent flags (`--into`, `--expect-base`, `-m`, `--author`) | **FIXED** | `audit_d2_http_hardening_and_cli_flag_honesty` | `9d6a2ba` |
| **AUD-078** | T2/S5 | **High** | `glam-cli/src/commands.rs`, `layers.rs:344`, `main.rs:25` | CLI honesty/flag bugs: `cache clear --only` wipes all caches, `pull <hash> --as` no-op, flag-before-ref ignored in `mutate`/`export`, unknown flags ignored, swallowed `-u` errors, inconsistent `--json` errors | **FIXED** | `audit_d2_http_hardening_and_cli_flag_honesty` | `9d6a2ba` |
| **AUD-079** | T2/S5 | **High** | `glam-cli/src/http_server.rs:88,270,361,444,546` | HTML `href` attribute injection, incomplete `json_escape` control chars, `HEAD` sends body (RFC 9110), inconsistent `user/head` exposure | **FIXED** | `audit_d2_http_hardening_and_cli_flag_honesty` | `9d6a2ba` |
| **AUD-080** | T2/S5 | **High** | `glam-cli/src/http_client.rs:43-220,310` | Unbounded response reads, no timeouts, broken HTTP/1.1 chunked/`Content-Length` framing, BFS graph-bomb OOM, CRLF header injection, fragile JSON/IPv6 | **FIXED** | `audit_d2_http_hardening_and_cli_flag_honesty` | `9d6a2ba` |
| **AUD-081** | T2/S5 | **Medium** | `glam-db/src/backend.rs:795,907`, `vcs.rs:647,756,985,2553`, `commands.rs:1732` | `cache.sqlite` non-atomic discovery, stale `discovery_index`, swallowed `fs::rename`, `O(total_facts)` hit storm, `law_mutations` 1-hop staleness & silent skip; `glam shell` drops `use` ref/quotes | **FIXED** | `audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards`, `audit_d1_cyclic_user_macro_and_shell_quoting` | `4353b3a` |
| **AUD-082** | T2/S5 | **Medium** | `glam-db/src/vcs.rs:832,1228,1419`, `demo.rs:467`, `backend.rs:235,881` | Hardcoded `fn_log_add` magic hooks in `vcs.rs` (immortal thread leak & suppresses sidecar proofs), destructive `seed_demo_projects`, dead write-only tables (`resolved_cache`, `artifact_index`, `proof_certs.hits`) | **FIXED** | `audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards` | `4353b3a` |
| **AUD-083** | T3/S2 | **Medium** | `glam-obj/src/sexpr.rs` | Lexer accepted raw ASCII control bytes inside string literals during Track 3/6 fuzzing & torture tests | **FIXED** | Tracks 3–9 verification suite (`55abe95`) | `55abe95` |

---

### Multi-Round Convergence Trajectory (Rounds 1–14 + Horizontal Cross-Cutting Pass `H1`–`H4`)

Each vertical round runs 5 fresh parallel slice auditors (`S1`: `glam-hash`+`glam-kernel`, `S2`: `glam-obj`, `S3`: `glam-eval`, `S4`: `glam-verify`+`glam-solver`, `S5`: `glam-db`+`glam-cli`) with mandatory Red-Then-Green (RTG) regression tests for every fix. Convergence criterion: **0 Critical, 0 High, 0 Medium** across all 5 slices.

| Round | Base Commit | Critical | High | Medium | Actionable Total | Status | Merge / Fix Commits |
|---|---|---:|---:|---:|---:|---|---|
| **Round 1** (+ Tracks 3–9) | `f1063a6` | 21 | 38 | 20 | **79** (+4L = 83) | **100% FIXED** | `f03667d`..`9d6a2ba`, `55abe95` |
| **Round 2** | `548bb30` | 11 | 18 | 22 | **51** (+Lows fixed) | **100% FIXED** | `36e9ec6`, `a4d80d6`, `2e356cb`, `e299a59`, `a1dc2c1` |
| **Round 3** | `8556978` | 5 | 16 | 16 | **37** (+4L deferred) | **100% FIXED** | `71851c4`, `c7d6aca`, `252ead8`, `11803f1`, `851d8a1` |
| **Round 4** | `13185a5` | 6 | 15 | 15 | **36** (+Lows) | **100% FIXED** | `9badb7d`, `bb4e3b4`, `c203caa`, `148f097`, `09aec06` |
| **Round 5** | `0c7538d` | 3 | 13 | 13 | **29** (+6L deferred) | **100% FIXED** | `82b55bf`, `fd0aa85`, `3147b0e`, `23ccc47`, `c1a13e5` |
| **Round 6** | `58e51f3` | 2 | 13 | 13 | **28** (+17L: 10 fixed, 7 deferred) | **100% FIXED** | `5295208` (`S1`), `cd7c75b` (`S2`), `0045e2f` (`S3`), `b98a690` (`S4`), `2ae0cf1` (`S5`) |
| **Round 7** | `273e177` | 2 | 14 | 10 | **26** (+6L fixed) | **100% FIXED** | `aa9c6ca` (`S4`), `953fa70` (`S5`), `7f1d39d` (`S2`), `3a21a1f` (`S1`), `4de8f8a` (`S3`) |
| **Round 8** | `0e2d733` | 2 | 17 | 6 | **25** | **100% FIXED** | `bf669cc` (`S4`), `e3b3a5e` (`S1`), `194930a` (`S3`), `ee67c43` (`S5`), `8c090b1` (`S2`) |
| **Round 9** | `864f74a` | 2 | 18 | 4 | **24** | **100% FIXED** | `61364e6` (`S1`), `b97dbe0` (`S2`), `20f8e77` (`S3`), `45d0dc3` (`S4`), `04c4d5a` (`S5`) |
| **Round 10** | `edd90b8` | 2 | 20 | 5 | **27** (+2L deferred) | **100% FIXED** | `079e43a` (`S1`), `0959739` (`S2`), `f3818af` (`S3`), `82a413c` (`S4`), `d60b3b7` (`S5`) |
| **Round 11** | `6df1068` | 3 | 19 | 3 | **25** (+1L fixed) | **100% FIXED** | `2615a94` (`S1`), `7173ff4` (`S2`), `930702d` (`S3`), `2640e4c` (`S4`), `3651f22` (`S5`) |
| **Round 12** | `b4dc5c9` | 4 | 13 | 4 | **21** (+14L: 2 fixed, 12 deferred) | **100% FIXED** | `4770de8` (`S1`), `29db9f9` (`S2`), `aef36c7` (`S3`), `506226c` (`S4`), `6d95592` (`S5`) |
| **Round 13** | `464fdb6` | 0 | 15 | 7 | **22** (+1L fixed) | **100% FIXED** | `ad6f7f5` (`S1`), `b1d345b` (`S2`), `13ea154` (`S3`), `9dc3dcf` (`S4`), `93289e1` (`S5`) |
| **Round 14** | `7ebb2a6` | 1 | 14 | 7 | **22** | **100% FIXED** | `6c6160f` (`S1`), `de63f43` (`S2`), `559b6f6` (`S3`), `15e8651` (`S4`), `cb4b2e4` (`S5`) |
| **Horizontal `H1`–`H4`** | `0690f19` | 0 | 12 | 15 | **27** (+11L fixed, 10L superseded, 8L kept deferred) | **100% FIXED** | `2e9fea9` (`7ac4a16`: core crates), `fb4562c` (`be4916a`: verify/db/cli/Lean 4) |
| **Total (R1–R14 + H1–H4)** | — | **64** | **255** | **160** | **479** (+8 intentionally deferred Lows) | **479/479 C/H/M FIXED** | *(Post ambient-builtin cleanup, Typed AST, A1–A3a, Lean 4 B1–B2, & H1–H4)* |

*Workspace telemetry after Horizontal Audits `H1`–`H4` (`fb4562c`):*
- **Test gates (`fb4562c`)**: `182/182` fast tests (`19.37 s <= 30.0 s` cap) + `11/11` stress tests (including live `z3` + `cvc5` differential) + `9/9` guardrails GREEN; `glam-kernel` non-test LOC `4,545` (`check.rs`: `2,743`, down `-1,264` from `4,007`; `kernel_max_loc = 4560`); core release binary `6.22 MiB <= 10 MiB`; cold CLI `2.46 ms <= 15 ms`.
- **Lean 4.37.1 Verification (`fb4562c`)**: `lake -d formal/lean build` (`17/17` jobs, zero errors/warnings/`sorry`, all `17/17` flagship theorems verified via `#print axioms` using strictly `[propext, Classical.choice, Quot.sound]`); independent live `lean` 4.37.1 check passed `7/7` exported `.lean` files (`audit_h3_x1_x6.lean`, `qfabv_mix.lean`, and `stdlib_{arith,logic,ranged,substruct,units}.lean`) with zero errors, zero warnings, and zero custom axioms.
- **Coverage (`cargo llvm-cov --workspace --summary-only` at `273e177`)**: **85.94%** line coverage (`50,308` lines, `7,071` missed; `82.46%` regions; `79.16%` functions) — final rerun scheduled upon certification.

---

### Rounds 2–5 Summary Ledger (153 Actionable Items — 100% FIXED)

| Wave | Slice | Scope & Key Defects Closed | Fix Commit |
|---|---|---|---|
| **R2-1** | S1 (`glam-kernel`) | TCB positivity, substructural, borrow, `def_eq` soundness | `36e9ec6` |
| **R2-2** | S2 (`glam-obj`) | Cache keys, non-nominal struct cycles, `EdgeMap` firewalls, `infer`, deferred `RemoveTree`, printer | `a4d80d6` |
| **R2-3** | S3 (`glam-eval`) | Linear move/capture tracking, second-class callables, arena accounting, DAG blowup | `2e356cb` |
| **R2-4** | S4 (`glam-verify`/`glam-solver`) | Hoare logic, LRAT verifier, VC simplification/encoding, deterministic search | `e299a59` |
| **R2-5** | S5 (`glam-db`/`glam-cli`) | Proof trust boundary, OCC checks, HTTP server/client hardening, CLI honesty | `a1dc2c1` |
| **R3-1** | S1 (`glam-kernel`) | Soundness, strict positivity, substructural mode checks, fuel/depth DoS (`R3-S1-01..06`) | `71851c4` |
| **R3-2** | S2 (`glam-obj`) | Cache invalidation, `:opaque` access control, Phase 2 resolve, `infer`, printer, lattice (`R3-S2-01..12`) | `c7d6aca` |
| **R3-3** | S3 (`glam-eval`) | Linear moves, step metering, `Arc` DAG values, `0`-erasure (`R3-S3-01..06`) | `252ead8` |
| **R3-4** | S4 (`glam-verify`) | Hoare memory/label/call soundness, `O(N)` LRAT, search, `vc_sexpr` depth (`R3-S4-01..07`) | `11803f1` |
| **R3-5** | S5 (`glam-db`/`glam-cli`) | Schema OCC, extract gate, `fn_log_add` cone, missing delta, JSON dup, pull validation (`R3-S5-01..06`) | `851d8a1` |
| **R4-1** | S1 (`glam-kernel`/`glam-hash`) | `type_has_rec` Pi, `check_type_level_sub` depth, `def_eq` fuel, `subst_params` OOM, `Str` weighting (`R4-S1-01..08`) | `9badb7d` |
| **R4-2** | S2 (`glam-obj`) | Slot cycles, `PathMap` reserved segments, `:opaque` checks, `Replace` lattice symmetry, wire caps (`R4-S2-01..10`) | `bb4e3b4` |
| **R4-3** | S3 (`glam-eval`) | `Arc` sharing, `Dir`, lazy drop/error propagation, arena accounting, erasure (`R4-S3-01..07`) | `c203caa` |
| **R4-4** | S4 (`glam-verify`) | Hoare soundness, LRAT checks, `vc_value` decoding, DAG memoization (`R4-S4-01..08`) | `148f097` |
| **R4-5** | S5 (`glam-db`/`glam-cli`) | OCC traits/builtins/align, CLI pull budget & shell hardening (`R4-S5-01..08`) | `09aec06` |
| **R5-1** | S1 (`glam-kernel`) | `Rec` `field_count`, iterative `Let` chains, bounded `subst`, `DepthGuard` in `def_eq` (`R5-S1-01..04`) | `82b55bf` |
| **R5-2** | S2 (`glam-obj`) | Opacity context, `is_valid_slot_segment`, sub-parent ordering, lattice symmetry, `Rec`/`Let*` printer (`R5-S2-01..07`) | `fd0aa85` |
| **R5-3** | S3 (`glam-eval`) | Capture tracking, `Arc` env OOM, `Dir`, Cheney scans, erasure, `Debug` bounds (`R5-S3-01..08`) | `3147b0e` |
| **R5-4** | S4 (`glam-verify`) | `concat_verified` bindings capture, sticky `frame_escaped`, trailing-body publish rejection (`R5-S4-01..03`) | `23ccc47` |
| **R5-5** | S5 (`glam-db`/`glam-cli`) | Symmetric write-skew OCC, mutant QTT cone cache, symlink-safe extract, atomic bundle import, HTTP deadline (`R5-S5-01..07`) | `c1a13e5` |

---

### Round 6 Active Findings Ledger (`58e51f3` — 28 Actionable: 2 Critical, 13 High, 13 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R6-S1-01** | S1 | **Critical** | `glam-kernel/src/check.rs:493-579,1253,2008` | Borrow UAF, closure escape, & unsound `IsFlat` witness via non-erased `Prop`-returning closures | **FIXED** | `5295208` |
| **R6-S1-02** | S1 | **Critical** | `glam-kernel/src/check.rs:2018-2053,2267-2285` | Silent drop of `Usage::One` linear obligations & `:unique` handles via `Prop`-typed suspended closures | **FIXED** | `5295208` |
| **R6-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:765,1719-1727,2018` | Unbounded type-cloning OOM via `Term::Var` raw `.shift()` + `Borrow` + `RecordVal` | **FIXED** | `5295208` |
| **R6-S1-04** | S1 | **High** | `glam-kernel/src/check.rs:1499-1537` | Zero-fuel truncation (`out_nodes / 128 == 0`) in `subst_top_bounded_with_fuel` (`Some(f)`) | **FIXED** | `5295208` |
| **R6-S1-05** | S1 | **Medium** | `glam-kernel/src/term.rs:495`, `check.rs:1217,1725` | Recursive `Term::Clone`/`shift`/`subst`/`term_any` stack overflow on deep `Term::Let` spines | **FIXED** | `5295208` |
| **R6-S2-01** | S2 | **High** | `glam-obj/src/cache.rs:137-141,369-374,487-495` | Unchecked `Abstract` contracts allow open De Bruijn capture (`Term::Var(0)`) & ill-typed/escaping-borrow contracts | **FIXED** | `cd7c75b` |
| **R6-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs:3251-3340,3421-3431` | Conflict lattice asymmetries (`Abstract`/`Default` pruning `Exclusive`/`Cooperative`, `Default` skipping `currently_removed`, `Remove`+`Intro` vs `Abstract`) | **FIXED** | `cd7c75b` |
| **R6-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:1985-2046,2443-2488` | Phase 2 sub-parent mounting pollutes `ancestors[Base]` & prepends at `order = (0, k)`, breaking `Replace` & post-`RemoveTree` slots | **FIXED** | `cd7c75b` |
| **R6-S2-04** | S2 | **High** | `glam-obj/src/c3.rs:42-119`, `path.rs:364-415`, `resolve.rs:549-601` | Exponential OOM/stack bombs (<2 KB inputs) in C3 `MappedSpec`, `PathMap::compose`, & non-nominal `:struct` inlining | **FIXED** | `cd7c75b` |
| **R6-S2-05** | S2 | **Medium** | `glam-obj/src/resolve.rs:133,148,2652,2978,3844`, `infer.rs:514,1066` | Remaining recursive `Term::Let` walkers + `O(N^2)` `expected.shift` in `SynthCtx::synth_term` | **FIXED** | `cd7c75b` |
| **R6-S2-06** | S2 | **Medium** | `glam-obj/src/sexpr.rs:360-437,2255-2306`, `path.rs:426-437` | S-expr vs wire `is_valid_slot_segment` roundtrip mismatch & wire-to-Sexpr syntax injection | **FIXED** | `cd7c75b` |
| **R6-S2-07** | S2 | **Medium** | `glam-obj/src/resolve.rs:1703-1710,1879-1888,2245` | Dead `UnresolvedLateBoundParent` check (`\|\| prefix_spec_hashes.contains_key` tautology) | **FIXED** | `cd7c75b` |
| **R6-S2-08** | S2 | **Medium** | `glam-obj/src/resolve.rs:2166-2204` | Phase 2 `local_spec` emits unmatched/duplicate `Remove` on idempotent diamond `Remove` vs `Remove` | **FIXED** | `cd7c75b` |
| **R6-S2-09** | S2 | **Medium** | `glam-obj/src/cache.rs:369-415`, `resolve.rs:31-35,664` | `cache.rs` drops `impl_deps` on `Abstract`/`DataDecl`/`StructDecl` contracts, falsely rejecting valid `(:unfold ...)` matches | **FIXED** | `cd7c75b` |
| **R6-S2-10** | S2 | **Medium** | `glam-obj/src/sexpr.rs:3628-3655` | `fmt_term` `Term::Borrow` unshifted `Term::Var(idx)` local type hint corrupts printed `Match` target | **FIXED** | `cd7c75b` |
| **R6-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1329-1367,2597,...` | Unmetered `LazyVal` `env_data` OOM and `Arc<[EnvSlot]>::to_vec()` CPU amplification | **FIXED** | `0045e2f` |
| **R6-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:3051-3252,3658-3878,4081` | Stack overflow on valid `MAX_LET_CHAIN = 8192` in `rewrite_global_name`, `term_mentions_runtime_free_var`, `runtime_var_uses_at_most_one` | **FIXED** | `0045e2f` |
| **R6-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:1387-1396` | Missed unbounded `Term::subst_top` + `shift` in `eval_inner` for `Term::Ctor` | **FIXED** | `0045e2f` |
| **R6-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:671-673,2344-2874,3882-3925` | Unmetered `O(\|state\|)` Cheney scan reset on nested loops & unmetered `value_contains_dir` rescan | **FIXED** | `0045e2f` |
| **R6-S3-05** | S3 | **High** | `glam-eval/src/artifact.rs:538-578` | `Dir::try_content_hash` fails to memoize shared `Arc<Dir>` and `BlobRope::SharedLeaf` | **FIXED** | `0045e2f` |
| **R6-S3-06** | S3 | **High** | `glam-eval/src/value.rs:888-997`, `artifact.rs:821` | `Value::Display` & `Value::Debug` lack cumulative output byte caps (DAG OOM) | **FIXED** | `0045e2f` |
| **R6-S3-07** | S3 | **Medium** | `glam-eval/src/eval.rs:985-1028,1166,1218,1495,1560` | Incomplete `0`/proof erasure (`LetPair` on erased `Sigma`, `Term::Rec`/proof-id `Lam`, applied `Proj`/`Force` heads) | **FIXED** | `0045e2f` |
| **R6-S4-01** | S4 | **High** | `glam-verify/src/hoare.rs:539-541,574,812,1222` | `emit_opaque_call_arity` fails to set sticky `frame_escaped = true` when `!args_non_aliasing` | **FIXED** | `b98a690` |
| **R6-S4-02** | S4 | **Medium** | `glam-verify/src/hoare.rs:526,539-541` | `emit_opaque_call_arity` silently clamps `arg_count > 8` to `8`, retaining stack-passed arg slots | **FIXED** | `b98a690` |
| **R6-S4-03** | S4 | **Medium** | `glam-verify/src/hoare.rs:57-60,284-308,1090,1245` | `SymState::reg(0)`, `VerifiedFragBuilder::new`, `concat_verified` fail to hardwire RV64I `x0 == 0` | **FIXED** | `b98a690` |
| **R6-S5-01** | S5 | **Medium** | `glam-db/src/vcs.rs:1149-1215,3525-3656` | Mutant QTT cone / local law hash misses late-bound inheritance, trait-bundle members, transitive schema `delta_reads`, & `abi.stack_align` sibling cone | **FIXED** | `2ae0cf1` |
| **R6-S5-02** | S5 | **Medium** | `glam-db/src/vcs.rs:1053,1218-1225` | `mutate_spec_laws` ignores `delta.remove_parents`/`replace_parents` and omits static-parent hydration | **FIXED** | `2ae0cf1` |
| **R6-S5-03** | S5 | **Medium** | `glam-cli/src/http_client.rs:495-591`, `commands.rs:1864`, `layers.rs:124` | HTTP pull omits Phase-1 transitive `NodeKind::Spec` closure & `root_spec` verification before persisting envelopes/certs | **FIXED** | `2ae0cf1` |

---

### Round 7 Active Findings Ledger (`273e177` / `1c1cd12` — 26 Actionable: 2 Critical, 14 High, 10 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R7-S1-01** | S1 | **Critical** | `glam-kernel/src/check.rs:972-980,1797-2373` | Passing `mode = Usage::Many` into `infer` collapses inner `Usage::One` binders to `Many`, allowing `:unique`/`:linear` drop & duplication | **FIXED** | `3a21a1f` |
| **R7-S1-02** | S1 | **Critical** | `glam-kernel/src/check.rs:1824-1827,1971-1988,2275-2293` | Missing `forbid_prop_runtime_capture` in `Term::App`, `Term::Borrow` (`target`), & `Term::LetPair` (`pair`) re-opens `R6-S1-02` | **FIXED** | `3a21a1f` |
| **R7-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:2316-2335,2502-2512` | `Term::TryAlt` discards `snd` of `primary` on `BoolVal(false)` without checking `snd_ty[false/0]` is droppable | **FIXED** | `3a21a1f` |
| **R7-S1-04** | S1 | **High** | `glam-kernel/src/check.rs:1826-1827,1034-1043` | Refactor regression (`4524109`): `app_allows_substructural_arg` runs `whnf` unconditionally on every `Term::App` | **FIXED** | `3a21a1f` |
| **R7-S1-05** | S1 | **Medium** | `glam-kernel/src/check.rs:2274-2314` | Missing `check_val_type_level` on `Term::Borrow` (`target` & `obs`) breaks Subject Reduction and allows smuggling `BorrowTy`/`Pi` | **FIXED** | `3a21a1f` |
| **R7-S1-06** | S1 | **Medium** | `glam-kernel/src/check.rs:451-457` | `is_flat_in_ctx` checks only top-level `Pi\|BorrowTy` on `Prop`-sorted fields (bypass via `Prop`-sorted `Sigma`/`LazyTy`/`ArrayTy`/`Var`) | **FIXED** | `3a21a1f` |
| **R7-S1-07** | S1 | **Medium** | `glam-kernel/src/term.rs:25`, `check.rs:2660,2396` | Recursive `Term::PartialEq` & `Drop` overflow stack on deep `Term::Let` spines (and non-`Let` ASTs before depth check) | **FIXED** | `3a21a1f` |
| **R7-S1-08** | S1 | **Medium** | `glam-kernel/src/check.rs:2392-2516,1522-1525` | Uncharged `whnf(..., DEFAULT_FUEL)` calls in `infer` allow ~40 GB heap churn without tripping `MAX_INFER_STEPS` | **FIXED** | `3a21a1f` |
| **R7-S2-01** | S2 | **High** | `glam-obj/src/infer.rs:245-250,1508-1551,1689-1834` | Phase 5.5 (`infer.rs`) infinite loop/OOM & `unify` stack-overflow crash on cyclic `:alias` before Phase 6 cycle check | **FIXED** | `7f1d39d` |
| **R7-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs:1417-1434,1581-1594,4679-4695` | `EdgeMap.refs()` access-control firewall bypass via `(:bundle Trait Prefix)` & `LateBound` subtree mount | **FIXED** | `7f1d39d` |
| **R7-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:1990-2035,2117-2142,2233-2258` | Phase 2 sub-parent `edge_origins` overwrite & over-broad `direct_authors` ancestry swallow `DiamondConflict` / cause spurious `OverrideUndefined` | **FIXED** | `7f1d39d` |
| **R7-S2-04** | S2 | **High** | `glam-obj/src/resolve.rs:2178-2222` | Phase 2 `local_spec` drops host-declared nested sub-parents on `LateBound` inheritance | **FIXED** | `7f1d39d` |
| **R7-S2-05** | S2 | **High** | `glam-obj/src/envelope.rs:1199,1219`, `sexpr.rs:3483-3522` | Unbounded wire `MatchArm::field_count` triggers OOM/hang DoS in S-expr printer (`glam view --src`) | **FIXED** | `7f1d39d` |
| **R7-S2-06** | S2 | **High** | `glam-obj/src/sexpr.rs:759-832,1265-1357,2223-2240` | Unbounded flat N-ary AST folds in `sexpr.rs` bypass `MAX_ELAB_DEPTH` -> stack overflow & wire roundtrip break | **FIXED** | `7f1d39d` |
| **R7-S2-07** | S2 | **Medium** | `glam-obj/src/resolve.rs:3515,3608-3630,3695-3705,3805-3820,3949` | Three conflict-lattice C3-order symmetry violations (`Default(None)` ambient capture, deferred ancestor mismatch, suppressed `RemoveUndefined`) | **FIXED** | `7f1d39d` |
| **R7-S2-08** | S2 | **Medium** | `glam-obj/src/resolve.rs:1595,2731,3108`, `infer.rs:170,308`, `sexpr.rs:2513` | Shadowing ambient builtin names (`Cursor`, `Dir`, `wrap_cycles`, ...) breaks mounting, late-bound inheritance, implicit synthesis, & firewalls | **FIXED** | `7f1d39d` |
| **R7-S2-09** | S2 | **Medium** | `glam-obj/src/sexpr.rs:3827-3897` | `print_resolved_slot_with_data` drops `impl_deps` (`:unfold`) on `DataDecl` and `StructDecl` | **FIXED** | `7f1d39d` |
| **R7-S2-10** | S2 | **Medium** | `glam-obj/src/envelope.rs:845,942,1091`, `sexpr.rs:3140-3173` | Unvalidated `RecordTy`/`RecordVal`/`Proj` field names in wire decode break roundtrip & allow S-expr syntax injection | **FIXED** | `7f1d39d` |
| **R7-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1196,1352,1370,1399,1437,1566,2015` | Unmetered cloning/allocation in `StrVal`/`BytesVal`, `eval_lazy_val`, `RecordVal`/`Ctor`, `apply_callable_to_slot`, `Match`, & `Proj` | **FIXED** | `4de8f8a` |
| **R7-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:791-798,1530-1548` | `eval_lazy_val` unmetered `O(\|env\|*\|inner\|)` free-var rescans & `unfold_type_head` swallows `StepBudgetExhausted` | **FIXED** | `4de8f8a` |
| **R7-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:1510,1593,1946,3803-4027` | Unmetered `runtime_var_uses_at_most_one` causes `O(N^2)` on `Usage::One` `Let` chains & `O(K*\|body\|)` on loops | **FIXED** | `4de8f8a` |
| **R7-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:1017-1091` | `is_erased_proof_term_in_scope` ignores runtime `env` `Value::Erased` slots & truncates depth at 64 bits (`u64` mask) | **FIXED** | `4de8f8a` |
| **R7-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs:3243-3264` | `term_mentions_runtime_free_var` does not strip `@layer.<k>.` prefixes, rejecting valid `LazyVal` calls to `@prior` functions | **FIXED** | `4de8f8a` |
| **R7-S4-01** | S4 | **High** | `glam-verify/src/hoare.rs:659-662,411-421,1261-1425,1519` | `VerifiedFragBuilder::emit_ret()` leaves `reachable = true`, letting dead post-`ret` code/splices discharge VCs and rejecting valid early-return functions | **FIXED** | `aa9c6ca` |
| **R7-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:3630-3905` | Mutant QTT cone / `scoped_mutant_law_v3` cache unsoundness under late-bound inheritance into traits, 0-slot mid-hops, & nested late-bound projections | **FIXED** | `953fa70` |
| **R7-S5-02** | S5 | **Medium** | `glam-db/src/vcs.rs:1135-1146,1278-1300,3984` | Destructive parent-edit `root_parent_digest` omits `root_node.clauses` / `root_sh` | **FIXED** | `953fa70` |

*(Also tracked & bundled with waves: `R7-S4-02` Low FIXED `aa9c6ca`, `R7-S5-L1..L2` Low FIXED `953fa70`, `R7-S2-11` Low FIXED `7f1d39d`, `R7-S3-L1..L2` Low FIXED `4de8f8a`.)*

---

### Round 8 Active Findings Ledger (`0e2d733` — 25 Actionable: 2 Critical, 17 High, 6 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R8-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:1072-1086,1230-1244,1871-1884,2087,2312` | Closed-term Subject Reduction failure & `BorrowTy` escape via `Prop`-containing containers + `Term::Borrow` / `Sigma(Zero, ...)` | **FIXED** | `e3b3a5e` |
| **R8-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:135-298,442-480,1362-1384,1722` | Unbounded exponential CPU hang (`>10^9` `whnf` calls) in `register_inductive_group` & `is_flat_type` missing shared `DepthGuard`/fuel | **FIXED** | `e3b3a5e` |
| **R8-S1-03** | S1 | **High** | `glam-kernel/src/term.rs:213-233,808-963`, `check.rs:2483-2587` | Recursive `Term::clone` & `Term::encode`/`term_hash` stack-overflow on deep non-`Let` ASTs (`whnf_cow` clones before depth check) | **FIXED** | `e3b3a5e` |
| **R8-S1-04** | S1 | **Medium** | `glam-kernel/src/check.rs:2204-2271,1245-1255` | Closed-term Subject Reduction failure via `Term::Match` on `:linear` inductive holding `Type(0)` | **FIXED** | `e3b3a5e` |
| **R8-S1-05** | S1 | **Medium** | `glam-kernel/src/check.rs:2519-2548,887,1117,2255,2296,2790` | Unmetered heap-churn DoS in `whnf_cow` `BytesPushLe`/`BytesSlice`/`BytesEq`/`into_owned` & raw `.shift()` calls | **FIXED** | `e3b3a5e` |
| **R8-S2-01** | S2 | **Critical** | `glam-obj/src/resolve.rs:1611-1628,3043-3056,3624,3844` | `EdgeMap` `forbid_leaf` firewall bypassed via `LateBound` sub-parent mount (`apply_dir_prefix` vs `apply_leaf` on empty relative path) | **FIXED** | `8c090b1` |
| **R8-S2-02** | S2 | **Critical** | `glam-obj/src/sexpr.rs:703`, `path.rs:403-413`, `resolve.rs:1794-1812` | Default-deny whitelist `EdgeMap.refs()` (`[] -> None`) bypassed for root slots shadowing ambient builtin names (`:Dir`, etc.) | **FIXED** | `8c090b1` |
| **R8-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:1244-1279,1621-1628,5472-5486`, `path.rs:421-438` | `PathMap` subtree remap/virtualization rules bypassed by `(:bundle ...)` & `LateBound` mounts + unpruned `PathMap` in `forbid_overlay_under` | **FIXED** | `8c090b1` |
| **R8-S2-04** | S2 | **High** | `glam-obj/src/sexpr.rs:729`, `resolve.rs:5363,5879`, `infer.rs:942`, `cache.rs:755`, `c3.rs:52` | Debug stack-overflow DoS across monolithic recursive AST (`elab_list` 53 KiB/lvl, `synth_term` 41 KiB, `lower_term` 39 KiB) & unbounded DAG passes | **FIXED** | `8c090b1` |
| **R8-S2-05** | S2 | **High** | `glam-obj/src/infer.rs:169-203,1716-1865` | Exponential `2^N` CPU hang in `SynthCtx::unify_rec` & `insert_pending_impl_deps` bypassing `acyclic_aliases` filter | **FIXED** | `8c090b1` |
| **R8-S2-06** | S2 | **High** | `glam-obj/src/resolve.rs:4165-4733` | Four conflict-lattice C3 order-independence violations turning `Err` into `Ok` (`Remove`+`Abstract`/`Default` vs `Override`, duplicate `Introduce`, `PriorUndefined`, `Default(None)`) | **FIXED** | `8c090b1` |
| **R8-S2-07** | S2 | **High** | `glam-obj/src/resolve.rs:2120-2165,2740-2795` | Phase 2 `outer_has_static` ordering freezes `local_spec(A)` before host-declared nested sub-parents (`A.Inner`) | **FIXED** | `8c090b1` |
| **R8-S2-08** | S2 | **High** | `glam-obj/src/resolve.rs:2565-2588,3032-3037,3162-3206` | Deferred `local_remove_trees` use local `p_mro` order instead of host causal order | **FIXED** | `8c090b1` |
| **R8-S2-09** | S2 | **Medium** | `glam-obj/src/resolve.rs:914-920`, `infer.rs:150-166,1121` | Phase 5.5 Pass 1a drops `Abstract` `impl_deps`, falsely rejecting `(:abstract ... (:unfold OpaqueStruct) ... (:proj ...))` | **FIXED** | `8c090b1` |
| **R8-S2-10** | S2 | **Medium** | `glam-obj/src/sexpr.rs:2659-2770,3525-3575,3883-3997` | `print_resolved_object` corrupts `Term::Match` scrutinizing `@prior.<slot>` and emits unparseable empty path for top-level `.` slots | **FIXED** | `8c090b1` |
| **R8-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1846-1895,1685-1701,3598-3606` | `eval_lazy_val` drops `env_data` to `[]` when `inner` only references erased `Prop` local vars -> `UnboundVar`/`FirstClassFunctionEscaped` on `Force` | **FIXED** | `194930a` |
| **R8-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:1159-1374,1685-1701` | `0`-erasure parity gaps in `is_erased_proof_term_in_scope`, `is_erased_type`, & `Term::Force` (`Match`/`Proj`/`Force`/`LetPair`/`Borrow`/polymorphic `Prop`/`Prop`-sorted wrappers) | **FIXED** | `194930a` |
| **R8-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:893-960,1722-1727,3733,3746,3930-3936` | Unmetered `Term::clone()` & pre-charge AST scans in `Term::Ctor`, `subst_params_bounded_eval`, `subst_top_bounded_eval`, & `collect_runtime_free_vars` | **FIXED** | `194930a` |
| **R8-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:1435-1439`, `artifact.rs:392-399` | `ObjectEvaluator::eval_term` omits `env.len() / 16` step charge on `LazyArtifact::EvalLazyBlob` (`~38 GiB` unmetered `Vec<EnvSlot>` churn) | **FIXED** | `194930a` |
| **R8-S4-01** | S4 | **High** | `glam-verify/src/hoare.rs:914-958,1264-1276` | `pred_leaks_init_sp` / `expr_is_pure_sp_offset` bypasses `frame_escaped` via unconstrained `Pred::Aligned` modulus & correlated `Param` | **FIXED** | `bf669cc` |
| **R8-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:3747-3759,3873-3905` | `collect_store_late_bound_and_trait_deps` discards `edge_map` on `ParentEdge::LateBound`, causing stale `scoped_mutant_law_v4` hits | **FIXED** | `ee67c43` |
| **R8-S5-02** | S5 | **High** | `glam-db/src/vcs.rs:3321-3367,1188-1197,4024-4026` | `collect_delta_reads` ignores raw `Term::Global` ambient builtins in mutant deltas, causing stale hits when builtins are shadowed | **FIXED** | `ee67c43` |
| **R8-S5-03** | S5 | **High** | `glam-db/src/vcs.rs:4068-4081` | `scoped_mutant_law_v4` omits `Default` vs `Introduce` (`is_default_only`) slot provenance | **FIXED** | `ee67c43` |
| **R8-S5-04** | S5 | **Medium** | `glam-db/src/vcs.rs:1275,2997-3004` | `mutate_spec_laws` omits `root_parent_digest` for non-destructive `add_parents` mutants | **FIXED** | `ee67c43` |
| **R8-S5-05** | S5 | **Medium** | `glam-db/src/vcs.rs:551-560,1255-1266` | `hydrate_spec_into` silently skips missing transitive `Spec` parents, poisoning `ext_parent_states` | **FIXED** | `ee67c43` |

---

### Round 9 Active Findings Ledger (`864f74a` — 24 Actionable: 2 Critical, 18 High, 4 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R9-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:2663-2666,2799-2803` | `whnf_cow` on `Term::Borrow` substitutes owned `target` for `BorrowTy(T)`, breaking Subject Reduction, QTT linearity, & `Prop` proof irrelevance | **FIXED** | `61364e6` |
| **R9-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:2328-2357,1082-1091,1115-1135` | Missing `check_prop_borrow` in `Term::Rec` + level-0 `is_type_level(Nat -> Prop)` breaks Subject Reduction & escapes `BorrowTy` | **FIXED** | `61364e6` |
| **R9-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:479-510,446-451` | Exponential unmetered CPU hang in `is_flat_in_ctx` via non-recursive `:linear` inductive DAG (`0` `INFER_STEPS`) | **FIXED** | `61364e6` |
| **R9-S1-04** | S1 | **High** | `glam-kernel/src/check.rs:2486-2489,2525-2678,2779-2793` | Unmetered heap-churn & `PartialEq` DoS in non-`PrimOp` `whnf_cow` arms (`Force`/`Proj`/`If`/`TryAlt`/`IntExact`), `whnf()`, & `def_eq_inner` | **FIXED** | `61364e6` |
| **R9-S1-05** | S1 | **Medium** | `glam-kernel/src/term.rs:23-24`, `check.rs:357-361` | Recursive `#[derive(Debug)]` on `Term` overflows stack when formatting `KernelError` on deep `Let` chains / wire terms | **FIXED** | `61364e6` |
| **R9-S2-01** | S2 | **Critical** | `glam-obj/src/resolve.rs:790-845,5045-5070,1129-1165,3295-3365`, `path.rs:155-161` | QTT type soundness & `EdgeMap` virtualization bypass via dropped `contract_bundle_guards` on `Override` and `@root.` in `local_spec` | **FIXED** | `b97dbe0` |
| **R9-S2-02** | S2 | **Critical** | `glam-obj/src/resolve.rs:4191-4293,4345-4360,1129-1204` | Default-deny `EdgeMap.refs()` firewall bypass in Phase 2 (`remount_local_sym`) for ambient-named host subtrees (`:bundle`/`:using`) & wire `DataTy`/`Ctor` | **FIXED** | `b97dbe0` |
| **R9-S2-03** | S2 | **High** | `glam-obj/src/infer.rs:1676-1697,1894-1925,2307-2342` | Exponential OOM bomb in Phase 5.5 proof synthesis (`finalize_app_metas`/`finalize_ctor_metas`) via unbounded `subst_metas` | **FIXED** | `b97dbe0` |
| **R9-S2-04** | S2 | **High** | `glam-obj/src/resolve.rs:1071-1097,563-641,2740-2765`, `cache.rs:630-668`, `infer.rs:145-185` | Debug stack-overflow DoS across 4 unbounded recursive graph DFS passes (`collect_mapped_ancestors`, `lower_non_nominal_dfs`, `insert_impl_dep_transitive`/`add_impl`, `dfs_prefix`) | **FIXED** | `b97dbe0` |
| **R9-S2-05** | S2 | **High** | `glam-obj/src/resolve.rs:5039-5044,4693-4748` | Two conflict-lattice C3 order-independence violations (`Override(uses_prior)` checking `active_layers.is_empty()` & `Default(None)` under `currently_removed`) | **FIXED** | `b97dbe0` |
| **R9-S2-06** | S2 | **High** | `glam-obj/src/resolve.rs:2787-2789` | Phase 2 `has_newly_discovered` omits `prefix.starts_with(k)`, freezing stale `local_spec` for descendant prefixes | **FIXED** | `b97dbe0` |
| **R9-S2-07** | S2 | **Medium** | `glam-obj/src/sexpr.rs:1153-1180,1236-1240,1383`, `resolve.rs:5980,6583` | Wire round-trip corruption: `sexpr.rs`/`resolve.rs` accept invalid `:Record`/`:record`/`:proj`/`:arm` field names rejected by `unpack_spec_envelope` | **FIXED** | `b97dbe0` |
| **R9-S2-08** | S2 | **Medium** | `glam-obj/src/sexpr.rs:2835-2855,2903-2925,3364-3395`, `cache.rs:161,582`, `path.rs:28-34` | `print_resolved_object` & top-level `.` round-trip/resolution breaks (`@prior`, `.` global, non-alias `ReadDep::Impl` match target, flat >64-binder `:lam`/`:pi`) | **FIXED** | `b97dbe0` |
| **R9-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1256-1325,2102-2108,2595-2603` | `is_erased_type_in_scope` over-erases `Type 0`-sorted `ArrayTy`/`LazyTy`/`Sigma` (R8-S3-02 regression), crashing array builtins | **FIXED** | `20f8e77` |
| **R9-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:3413-3442,2241-2246` | `invoke_sc_slots` crashes with `TypeError` on erased `Prop`/`Type`-returning callables in higher-order builtins | **FIXED** | `20f8e77` |
| **R9-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:1384-1442,1519-1565` | `infer_erasure_type_hint`/`is_erased_proof_term_in_scope` ignore outer `env` `Record`/`Pair` values and `Term::App` return types | **FIXED** | `20f8e77` |
| **R9-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:4028-4119,4201-4206,4286-4301` | `collect_runtime_free_vars` ignores `0`-erased args of local `Var`-headed `App`, `LetPair` `Sigma` erasure, & `Match` ctor field erasure | **FIXED** | `20f8e77` |
| **R9-S3-05** | S3 | **High** | `glam-eval/src/eval.rs:1412-1418` | Unmetered `UnfoldTerm::into_owned()` clone of cached `Arc<Term>` in `infer_erasure_type_hint` (`BorrowTy`) | **FIXED** | `20f8e77` |
| **R9-S3-06** | S3 | **Medium** | `glam-eval/src/eval.rs:640-646,1784-1787` | Intermediate `@layer.<k>.<slot>` evaluations unmemoized -> `O(2^L)` re-evaluation on cooperative `@prior` override chains | **FIXED** | `20f8e77` |
| **R9-S4-01** | S4 | **High** | `glam-verify/src/hoare.rs:790-806,636-646,844-857` | `emit_relax_beqz` on `reg::SP` pins concrete `InitReg(SP)` without poisoning `frame_escaped`, bypassing spill-retention soundness | **FIXED** | `45d0dc3` |
| **R9-S4-02** | S4 | **High** | `glam-verify/src/vc.rs:297-299,483-507,577-586`, `vc_sexpr.rs:259`, `bitblast.rs:633` | Exponential `O(3^k)` CPU DoS in `SymExpr::simplify()` / `simplify_select()` bypassing decode/sexpr/bitblast limits | **FIXED** | `45d0dc3` |
| **R9-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:1277-1289,4253-4349` | `scoped_mutant_law_v5` omits `EdgeMap` firewalls/remaps (`AmbientGuard`, `LateBound` `EdgeMap`, `BundleGuard`) -> stale mutant-cache hits | **FIXED** | `04c4d5a` |
| **R9-S5-02** | S5 | **High** | `glam-db/src/vcs.rs:4076-4177,4275-4307` | `compute_mutant_qtt_cone` omits forward/contract deps of `delta_writes` -> stale mutant-cache hits on `:abstract` overrides | **FIXED** | `04c4d5a` |
| **R9-S5-03** | S5 | **High** | `glam-db/src/vcs.rs:1861-1865,2050-2275,3140-3189` | `diff_resolved_slot_paths` ignores `slot_provenance`, letting `land_draft` Tier 1 commutation commit unresolvable objects onto `head` | **FIXED** | `04c4d5a` |

---

### Round 10 Active Findings Ledger (`edd90b8` — 27 Actionable: 2 Critical, 20 High, 5 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R10-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:650-662,1236-1244,1311-1315,1328-1330` | Closed-term Subject Reduction violation from `check_type_level_term` (`Pi` `is_prop` carve-out, `Eq`/`IsFlat`, `Sigma`) vs `TypeWalk::type_has` mismatch | **FIXED** | `079e43a` |
| **R10-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:750-815,1229-1343` | R9-S1-01 regression: neutral `Term::Borrow` skips `obs`/`cont` in `check_type_level_term` & hits `fail_closed` in `TypeWalk::type_props` | **FIXED** | `079e43a` |
| **R10-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:2482-2501` | Closed-term Subject Reduction violation in `sigma_snd_usage` `Term::Var(_)` carve-out (`Type(0)` / opaque `Cursor`) | **FIXED** | `079e43a` |
| **R10-S1-04** | S1 | **High** | `glam-kernel/src/check.rs:623,629,3315,3333-3336` | R9-S1-04 metering bypass: unmetered multi-GiB heap-churn DoS in `TypeWalk::with_visit` & `abelian_eq` | **FIXED** | `079e43a` |
| **R10-S1-05** | S1 | **High** | `glam-kernel/src/check.rs:2970-3016,1798-1834` | 2 MiB debug stack overflow via `def_eq_inner` -> `try_infer_zero` -> `infer` -> `def_eq` `MAX_WHNF_DEPTH` reset amplification | **FIXED** | `079e43a` |
| **R10-S2-01** | S2 | **Critical** | `glam-obj/src/resolve.rs:3265-3272,3708-3715,3869-3902` | 2-hop `LateBound` `spec_hash_to_prefix` collision drops/swaps `BundleGuard`s & `AmbientGuard`s (`R9-S2-01` bypass) | **FIXED** | `0959739` |
| **R10-S2-02** | S2 | **Critical** | `glam-obj/src/resolve.rs:3112-3115,3177-3180,3533-3536` | Phase-2 `rel_edges` & `resolved_sub_edges` drop `SubParentOp::outer_map`, bypassing `EdgeMap` virtualization & `defs` isolation | **FIXED** | `0959739` |
| **R10-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:6553-6558,1443-1474,2705-2720` | `lower_bundle` overwrites `mpath` on colliding `mapped_inst` `BundleGuard`s within one slot, bypassing virtualization | **FIXED** | `0959739` |
| **R10-S2-04** | S2 | **High** | `glam-obj/src/infer.rs:1656-1662,1809-1827,2021-2029` | Exponential `2^N` OOM/CPU DoS bypassing `R9-S2-03` `subst_budget` via `(:lazy :_)` in `synth_app_plain` & `synth_ctor_explicit` | **FIXED** | `0959739` |
| **R10-S2-05** | S2 | **High** | `glam-obj/src/resolve.rs:5816-5895` | Exponential `2^N` CPU hang & debug stack-overflow DoS in `is_substructural_term_ty` via backtracking `visited.remove(&sp)` | **FIXED** | `0959739` |
| **R10-S2-06** | S2 | **High** | `glam-obj/src/resolve.rs:4980-4994,5106-5119,5365-5375,5559-5561` | Two conflict-lattice C3 order-independence violations (`Remove+Default(None)+Override\|Remove` vs `Remove`; `Remove+Abstract+Override` vs `Override` + `Replace`) | **FIXED** | `0959739` |
| **R10-S2-07** | S2 | **High** | `glam-obj/src/resolve.rs:2903-2930` | Phase-2 prefix ordering freezes stale `local_spec` when `outer` has only `LateBound` parents and is a `late_target` | **FIXED** | `0959739` |
| **R10-S2-08** | S2 | **Medium** | `glam-obj/src/resolve.rs:6445,6669,6724,6794,6851`, `sexpr.rs:4365` | Top-level `.` `:data` and nominal `:struct` lower with `""` instead of `"."` (`R9-S2-08` incomplete) | **FIXED** | `0959739` |
| **R10-S2-09** | S2 | **Medium** | `glam-obj/src/sexpr.rs:677-689,1346-1352` | `$var.member` and `(:ctor .<name>)` skip `is_valid_slot_segment`, failing `unpack_spec_envelope` (`R9-S2-07` incomplete) | **FIXED** | `0959739` |
| **R10-S2-10** | S2 | **Medium** | `glam-obj/src/cache.rs:198-221`, `infer.rs:506-526`, `sexpr.rs:2761-2785` | `pre_mode_env` registers `DataDecl` ctors against empty nominal `StructDecl`s, rolling back substructural modes | **FIXED** | `0959739` |
| **R10-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1456-1492,1674-1688,2354-2369` | `R9-S3-03` + `LazyVal`/`Force` regression: `eval_lazy_val` strips outer `Record` referenced only in erased `Proj` to `Value::Erased`, failing at `Force` | **FIXED** | `f3818af` |
| **R10-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:1521,1537-1560,4169-4176,4255` | `infer_erasure_type_hint` returns bare `ret_ty` instead of `Pi` for `Term::Rec` & `collect_runtime_free_vars` pushes `LocalTy::None` for `rec_self` | **FIXED** | `f3818af` |
| **R10-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:1625,1666,1802-1813,2214,2544,2775,2879` | Missing local `Prop`-binder (`prop_vars`) tracking, missing `infer_erasure_type_hint` in `App` erasure, & missing `Match` `ret_ty` erasure | **FIXED** | `f3818af` |
| **R10-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:1497-1600,4290-4338` | `R9-S3-04` bypass: `collect_runtime_free_vars` + `infer_erasure_type_hint` miss `If`/`Let`/`LetPair`/`Borrow`/`Lam` application heads in `LazyVal` | **FIXED** | `f3818af` |
| **R10-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs:2238,2514,2973` | `Term::Borrow` evaluates `target` via `eval_inner` instead of `eval_to_slot`, crashing on kernel-valid borrows of second-class functions | **FIXED** | `f3818af` |
| **R10-S3-06** | S3 | **Medium** | `glam-eval/src/eval.rs:1285-1324,1410-1452,1630-1815` | Missing stuck `Term::Match` handling in `is_prop_type_in_scope`/`is_erased_type_in_scope` & missing `Term::Pair` (`Sigma(Prop, Prop)`) in `is_erased_proof_term_in_scope` | **FIXED** | `f3818af` |
| **R10-S4-01** | S4 | **High** | `glam-verify/src/vc.rs:312-391,558-637` | `SymExpr::simplify()`/`collect_linear` treats its own `Mul(Const(k), x)` output as opaque -> `O(1.38^N)` AST/stack-overflow blowup on 70 `add` ops | **FIXED** | `82a413c` |
| **R10-S4-02** | S4 | **High** | `glam-verify/src/vc_sexpr.rs:241-271`, `hoare.rs:75-81,527-572`, `vc.rs:11-38` | Alternating `ld`/`sd` with unknown aliasing causes `O(2^N)` `SymMem::Store` tree-cloning OOM on 51 flat ops (`vc_sexpr` & `VerifiedFragBuilder`) | **FIXED** | `82a413c` |
| **R10-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:2109-2320,3127-3197` | `land_draft` Tier 1 commutation commits unresolvable `ObjError::DiamondConflict` onto `head` across diamond `LateBound` prototypes | **FIXED** | `d60b3b7` |
| **R10-S5-02** | S5 | **High** | `glam-obj/src/resolve.rs:1137-1141,3078,3142`, `glam-db/src/vcs.rs:4310-4425` | `R9-S5-01` bypass: `phase2_firewall_edges` & `non_id_mro` in `firewall_digest` omit `target_slot`/`spec`, yielding stale `Killed` mutant cache hits | **FIXED** | `0959739`, `d60b3b7` |
| **R10-S5-03** | S5 | **High** | `glam-db/src/vcs.rs:4176-4254,4363-4390` | `mutate_commit_laws` stale `Survived`/`Killed` cache hit across diamond `LateBound` sibling prototypes (`qtt_cone` omits sibling parents) | **FIXED** | `d60b3b7` |
| **R10-S5-04** | S5 | **High** | `glam-db/src/vcs.rs:4363-4390`, `glam-obj/src/resolve.rs:7156-7206` | `compute_local_mutant_law_hash` omits `impl_deps` on `Abstract`/`DataDecl`/`StructDecl` -> single-project stale cache hits on `:opaque`/`:unfold` | **FIXED** | `d60b3b7` |

---

### Round 11 Active Findings Ledger (`6df1068` — 25 Actionable: 3 Critical, 19 High, 3 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R11-S1-01** | S1 | **Critical** | `glam-kernel/src/check.rs:759-808` | First-class runtime function escape & Subject Reduction failure via unshifted `self.ctx` in `TypeWalk::type_has` (`LetPair`, `Match`, `Rec`/`other`, `Borrow` fallback) | **FIXED** | `2615a94` |
| **R11-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:212,907-982,1476,2414` | Closed-term Subject Reduction failure: `validate_data_ty` & `validate_nested_data_tys` drop local `ctx` (`&[]`) and omit `Term::Borrow` | **FIXED** | `2615a94` |
| **R11-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:674-677,729-735,755-784,801-808` | Closed-term Subject Reduction failure: `TypeWalk::type_has` walks value-level terms and rejects non-escaping local `Lam(BorrowTy)` annotations | **FIXED** | `2615a94` |
| **R11-S1-04** | S1 | **High** | `glam-kernel/src/check.rs:591,786,895,899,2029` | Unmetered multi-GiB heap-churn DoS via `TypeWalk::with_ctx` (`ctx.to_vec()`), `Term::Global` (`d.ty.clone()`), and `TypeWalk::type_props` (`target.clone()`) | **FIXED** | `2615a94` |
| **R11-S1-05** | S1 | **High** | `glam-kernel/src/check.rs:660,814,936,1265,1368` | Debug stack overflow via `check_type_level_term` / `TypeWalk::type_has` mutual depth-reset amplification bypassing `DepthGuard` | **FIXED** | `2615a94` |
| **R11-S1-06** | S1 | **Medium** | `glam-kernel/src/check.rs:1090-1096,1860-1884,3096-3111` | Cross-call thread-local `INFER_STEPS` poisoning corrupts `type_resource_mode`, `is_copyable_type`, and `def_eq_with_locals` | **FIXED** | `2615a94` |
| **R11-S2-01** | S2 | **Critical** | `glam-obj/src/resolve.rs:3397-3420,4185-4207,6828-6848` | `R10-S2-02` `@sanitized#<id>` key breaks `BundleGuard` prefix stripping in `flatten_local_clauses`, bypassing `LateBound` firewalls & virtualization | **FIXED** | `7173ff4` |
| **R11-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs:3281,3322-3395,3780` | `R10-S2-02` `needs_sanitize` resurrects `RemoveTree`/`Remove`-deleted slots, drops nested `Extend` sub-parents, & triggers spurious `AmbiguousIntroduction` | **FIXED** | `7173ff4` |
| **R11-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:5341-5365,5652-5679,5755-5815` | Conflict-lattice C3 order-independence violation (`Remove -> Abstract\|Default(Some) -> Override\|Introduce` vs `Abstract\|Default`) | **FIXED** | `7173ff4` |
| **R11-S2-04** | S2 | **High** | `glam-obj/src/c3.rs:25-33,199-215`, `resolve.rs:456-491` | Multiplicative owned-`EdgeMap` deep-cloning OOM bomb (`O(K*L*R)` / `O(N^2*R)`) in `c3::linearize` and `resolve_object` Phase 0 | **FIXED** | `7173ff4` |
| **R11-S2-05** | S2 | **Medium** | `glam-obj/src/resolve.rs:120-137`, `infer.rs:455-491`, `cache.rs:501-555` | `elaborate_layers` / `ResolvedSlot::elaborate_term` hardcodes `Usage::Many` for `@prior` `Let`-binders on `:linear`/`:unique` slots | **FIXED** | `7173ff4` |
| **R11-S3-01** | S3 | **Critical** | `glam-eval/src/eval.rs:2114,2451,2916,4779` | Off-by-1 De Bruijn binder shift on `Term::Rec.ret_ty` silently evaluates well-typed `Rec` returning `42 : U64` to `Value::Erased` | **FIXED** | `930702d` |
| **R11-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:4808-4810,4921-4926,5261-5289` | Missing De Bruijn `+fi`/`+1` shifts on `LocalTy` in `collect_runtime_free_vars` (`Match` fields & `Rec.arg_ty`) strip live runtime vars in `LazyVal` | **FIXED** | `930702d` |
| **R11-S3-03** | S3 | **High** | `glam-eval/src/value.rs:212-218`, `eval.rs:2491,2619,2677,2707,2926,4684`, `artifact.rs:385` | `prop_family` metadata dropped across `LazyHandle`/`Force`/`LazyArtifact`, `LetPair`, `Match`, and `Borrow` | **FIXED** | `930702d` |
| **R11-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:1477-1524,1675-1785,4591-4645` | `app_head_returns_prop` discards type-position `App` args; multi-stage dependent `Pi` spines un-substituted in `app_ret_type_is_erased`/`peel_pi_erased_args` | **FIXED** | `930702d` |
| **R11-S3-05** | S3 | **High** | `glam-eval/src/eval.rs:1421,1581,2505,3005,3251,3340,3491` | Missing `0`-erasure for `Term::If`, un-instantiated polymorphic/dependent `Lam` args, and stuck `Term::Proj`/`Force`/`LetPair` in type position | **FIXED** | `930702d` |
| **R11-S3-06** | S3 | **High** | `glam-eval/src/eval.rs:1205-1215,2306` | `unfold_type_head` omits `Term::Rec` on `Term::Ctor` and `Term::TryAlt`, breaking recursive type families & `is_function_global` | **FIXED** | `930702d` |
| **R11-S3-07** | S3 | **Medium** | `glam-eval/src/eval.rs:1631-1663,1796-1817` | `lookup_env_val` / `infer_erasure_type_hint` fail on `Term::Proj` of outer-`env` record via `If`, `Force`, or `array_get` | **FIXED** | `930702d` |
| **R11-S4-01** | S4 | **High** | `glam-verify/src/vc.rs:333-344,474-481`, `vc_value.rs:370-404` | Exponential `O(4^d)` AST/CPU OOM blowup in `rebuild_linear` cloning `SymAtom::Opaque` for `c in 2..=4` / `-c in 2..=4` | **FIXED** | `2640e4c` |
| **R11-S4-02** | S4 | **High** | `glam-verify/src/hoare.rs:701,717,731-733` | Exponential `O(M^k)` AST/CPU OOM blowup in `emit_opaque_call_arity` re-storing raw unresolved `Select(Store(..), ..)` spill snapshots into `stack_mem` | **FIXED** | `2640e4c` |
| **R11-S4-03** | S4 | **High** | `glam-verify/src/hoare.rs:569-593` | Exponential `O(2^k)` AST/CPU OOM blowup in `emit_ld` leaving nested `Select(Init(..), ..)` pointer-chases unbound without AST cap | **FIXED** | `2640e4c` |
| **R11-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:4235-4247,4305-4368` | `compute_mutant_qtt_cone` does not climb from `LateBound`-propagated child slots to nested owning `:data`/`:struct` schemas | **FIXED** | `3651f22` |
| **R11-S5-02** | S5 | **High** | `glam-db/src/vcs.rs:4211,4449-4475` | `compute_mutant_qtt_cone` does not propagate `delta_reads` forward through `late_bound_rev` to open-recursion inheritor overrides | **FIXED** | `3651f22` |
| **R11-S5-03** | S5 | **High** | `glam-db/src/vcs.rs:4225-4233` | `compute_mutant_qtt_cone` omits `obj.slot_provenance` keys when seeding `RemoveTree` prefixes | **FIXED** | `3651f22` |
| **R11-S5-04** | S5 | **High** | `glam-db/src/vcs.rs:1094-1109,1205-1228,4580-4589` | `compute_local_mutant_law_hash` omits `full_eval_cone_hash` for non-`*.META.proof.*` targets of `(:expect-proof ...)` / `(:expect-vc ...)` | **FIXED** | `3651f22` |

---

### Round 12 Active Findings Ledger (`b4dc5c9` — 21 Actionable: 4 Critical, 13 High, 4 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R12-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:1197-1203,1545-1547,2601` | Closed-term Subject Reduction failure via non-substitution-invariant `borrow_field_ty` in `Term::Proj` and `Term::Match` | **FIXED** | `4770de8` |
| **R12-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:205-210,1085-1186` | Incomplete `validate_nested_data_tys` / `validate_data_ty` skips `App`/`Proj`/`Force`/`TryAlt`/`Lam`/`Rec`, sub-exprs, `Usage::Zero` fields, & unshifted fallbacks | **FIXED** | `4770de8` |
| **R12-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:943-967` | Closed-term Subject Reduction failure via `TypeWalk::type_has` walking value-level subterms in `other =>` and `Term::App.fun` | **FIXED** | `4770de8` |
| **R12-S2-01** | S2 | **Critical** | `glam-obj/src/envelope.rs:85-98,775-779,882-903`, `path.rs:164-195`, `resolve.rs:1482-7485` | Empty-string wire sentinels (`@using:`, `@bundle:\|`, `@match:`, `@new:`, `@with:`, `DataTy("")`, `Ctor("::Mk")`) bypass `EdgeMap.refs()` firewalls & mounts | **FIXED** | `29db9f9` |
| **R12-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs:5418-5428,5627-5659,5723-5785` | Conflict-lattice C3 order-independence violations (`pending_contract_mismatch`, `Default(Some)` after `Remove`, `Remove -> Default(Some) -> Override(prior)` vs sibling) | **FIXED** | `29db9f9` |
| **R12-S2-03** | S2 | **High** | `glam-obj/src/resolve.rs:3410-3414,3682-3730,3749-3842` | Phase-2 `local_spec` drops nested `remove_parents`/`replace_parents` and flattens pre-`Replace` diamond clauses alongside incomparable `Abstract`/`Default(None)` | **FIXED** | `29db9f9` |
| **R12-S2-04** | S2 | **High** | `glam-obj/src/resolve.rs:1402-1441,3347-3403` | Phase-2 `collect_mapped_ancestors` runs before `c3::linearize` with owned `MappedSpec` sets and zero `MAX_C3_TOTAL_RULES` cap | **FIXED** | `29db9f9` |
| **R12-S2-05** | S2 | **High** | `glam-obj/src/cache.rs:753-761,850`, `sexpr.rs:3982`, `infer.rs:2333-2509`, `resolve.rs:6346-7298` | Unmetered exponential `subst_params` OOM in `verify_match_opacity` & `fmt_match`, plus unweighted `StrVal`/`BytesVal` & unmetered trait-bundle cloning | **FIXED** | `29db9f9` |
| **R12-S2-06** | S2 | **Medium** | `glam-obj/src/resolve.rs:124-143,6258-6463,7825-7834`, `cache.rs:611-629` | `is_substructural_term_ty` diverges from `glam_kernel::type_resource_mode`, causing ill-typed `elaborate_term()` & wrong trait member `Usage` | **FIXED** | `29db9f9` |
| **R12-S2-07** | S2 | **Medium** | `glam-obj/src/resolve.rs:5343-5346,5527,5777-5780` | `Default(None)` preceding `Abstract(C)` / `Override(Some(C))` leaves `active_layers[0].contract` stuck at `Term::Type(0)` | **FIXED** | `29db9f9` |
| **R12-S2-08** | S2 | **Medium** | `glam-obj/src/cache.rs:198-217,243`, `infer.rs:519-550`, `sexpr.rs:2876-2911` | `pre_mode_env` empty-ctor rollback causes `type_resource_mode` to fail closed, turning unrestricted `:data` fields of nominal `:struct`s linear | **FIXED** | `29db9f9` |
| **R12-S3-01** | S3 | **Critical** | `glam-eval/src/eval.rs:1820-1843,2138-2140` | `stuck_elim_has_sort` returns `true` for `Term::Type(_)`, silently erasing live `U64` values typed by `Proj(r, T)` or `Force(lz)` | **FIXED** | `aef36c7` |
| **R12-S3-02** | S3 | **Critical** | `glam-eval/src/eval.rs:2252,2261,4089` | `let_pair_slots` & `eval_to_slot(Term::Match)` set `erased_type_val = true` for `Term::Type(_)` binders, silently erasing live `U64` values | **FIXED** | `aef36c7` |
| **R12-S3-03** | S3 | **Critical** | `glam-eval/src/eval.rs:4362-4412,5786-5795,6102-6208` | Off-by-`k` De Bruijn scope-shift mismatch after `subst_params_bounded_eval` (and unshifted `&spine[idx..]`) silently erases live `U64` values | **FIXED** | `aef36c7` |
| **R12-S3-04** | S3 | **High** | `glam-eval/src/value.rs:240-250`, `eval.rs:2580-4630` | `ty_hint` dropped across `LazyHandle`/`Force`, `Term::Rec`, `Term::Borrow`, `eval_to_slot` fallback, & `Term::TryAlt` | **FIXED** | `aef36c7` |
| **R12-S3-05** | S3 | **High** | `glam-eval/src/eval.rs:2788-2818,3222-3247` | Swapped `Term::array_ty(elem_ty, len)`, wrong `array_scan` type, missing arity checks, & missing builtin `App` erasure | **FIXED** | `aef36c7` |
| **R12-S3-06** | S3 | **Medium** | `glam-eval/src/eval.rs:2938-2956` | Unmetered `O(AST_size)` `lh.expr.clone()` DoS amplification in `proj_is_erased_in_scope` | **FIXED** | `aef36c7` |
| **R12-S4-01** | S4 | **High** | `glam-verify/src/hoare.rs:583-599,704-734` | `emit_opaque_call_arity` + `bind_fresh_load_param` strips `InitReg(SP)` / `sp_offset_params` taint, allowing unsound spill retention across opaque calls | **FIXED** | `506226c` |
| **R12-S4-02** | S4 | **High** | `glam-verify/src/vc_sexpr.rs:226-274`, `vc.rs:496-508,795-845` | Unmetered `addi`/`add`/`sub`/`mv`/`mov64`/`pool` ops in `eval_hoare_prog` bypass `MAX_HOARE_PROG_NODES` & cause `O(N^2)` / stack-overflow DoS | **FIXED** | `506226c` |
| **R12-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:4224-4298,4585-4638`, `glam-obj/src/resolve.rs:710-775,6010-6056` | Pre-existing orphan `:ctor`/`:field` clauses omitted from `compute_mutant_qtt_cone` & `slot_provenance` payloads -> stale `Killed`/`Survived` cache hits | **FIXED** | `6d95592` |
| **R12-S5-02** | S5 | **High** | `glam-db/src/vcs.rs:1359-1532`, `glam-verify/src/bitblast.rs:953-1017` | `mutate_spec_laws` treats inconclusive / timed-out Tier-2 SAT outcomes as `MutantOutcome::Killed` and permanently poisons `cache.sqlite` | **FIXED** | `6d95592` |

---

### Round 13 Active Findings Ledger (`464fdb6` — 22 Actionable: 0 Critical, 15 High, 7 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R13-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:1120-1137,1185-1201` | `TypeWalk::type_props` tests raw syntactic `mentions_var` in `Sigma`/`Borrow`, breaking `def_eq` invariance and Closed-Term Subject Reduction | **FIXED** | `ad6f7f5` |
| **R13-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:815-867,1058-1078,1625-1657` | `is_type_level_rec` vs `may_contain_type_or_prop` mismatch breaks Type Regularity & Subject Reduction on `Prop`-containing records / opaque `Type 0` | **FIXED** | `ad6f7f5` |
| **R13-S1-03** | S1 | **Medium** | `glam-kernel/src/check.rs:1239-1244,2826-2838` | `validate_nested_data_tys` omits `DataTy` argument `check_type_level_term`/`check_prop_borrow` checks, violating context well-formedness | **FIXED** | `ad6f7f5` |
| **R13-S2-01** | S2 | **High** | `glam-obj/src/resolve.rs:6956-7063,7349-7380` | Unmetered quadratic OOM bomb in `expand_using_binder_body` before `lower_term` runs (bypasses `MAX_LOWERED_NODES`/`MAX_OBJECT_LOWERED_NODES`) | **FIXED** | `b1d345b` |
| **R13-S2-02** | S2 | **High** | `glam-obj/src/path.rs:473-526`, `c3.rs:179-191`, `resolve.rs:585-610,1475-1505` | Unmetered `O(R^2 * MAX_PATH_SEGMENTS)` CPU DoS in `PathMap::try_compose` × `c3::linearize` / `AncestorMap` | **FIXED** | `b1d345b` |
| **R13-S2-03** | S2 | **High** | `glam-obj/src/path.rs:166-200`, `envelope.rs:88-175`, `resolve.rs:2868-2948,7315-7330` | `parse_slot_symbol` & `envelope.rs` accept malformed/empty-segment/reserved/overlong symbols (`PathMap` leaf-marker bypass & S-expr injection) | **FIXED** | `b1d345b` |
| **R13-S2-04** | S2 | **High** | `glam-obj/src/resolve.rs:3130-3160,3837-3849,4100-4149` | `local_spec` nested `replace_parents` drops `LateBound` guard lineage AND turns `remove_parents` into destructive `replace_parents` | **FIXED** | `b1d345b` |
| **R13-S2-05** | S2 | **High** | `glam-obj/src/resolve.rs:5463-5473,6033-6082` | `backfill_default_layers` skips layers after `Default(None) -> Override(None)` (C3 order dependence & `Type(0)` contract) | **FIXED** | `b1d345b` |
| **R13-S2-06** | S2 | **High** | `glam-obj/src/infer.rs:700-736`, `resolve.rs:6652-6683` | `build_synth_env` & `build_mode_env` still register all inductives atomically instead of by topological SCC | **FIXED** | `b1d345b` |
| **R13-S2-07** | S2 | **Medium** | `glam-obj/src/resolve.rs:6706-6731,8099-8111` | Multi-layer cooperative `@prior` type aliases are not elaborated in `build_mode_env` | **FIXED** | `b1d345b` |
| **R13-S2-08** | S2 | **Medium** | `glam-obj/src/resolve.rs:5463-5473,5584,6391-6403` | `Abstract` contract `ReadDep::Impl` (`:unfold`) silently dropped when realized by `Default(None)` / `Override(None)` | **FIXED** | `b1d345b` |
| **R13-S2-09** | S2 | **Medium** | `glam-obj/src/sexpr.rs:630-664,851-920,3425` | `fmt_binder` cap `64` still fails round-trip (`1 + 64 = 65 >= MAX_ELAB_DEPTH = 64`), and flat spines `>= 63` fail parsing | **FIXED** | `b1d345b` |
| **R13-S3-01** | S3 | **High** | `glam-eval/src/eval.rs:1801-1926,2126-2147` | `stuck_elim_is_prop`/`let_pair_prop_flags`/`app_head_returns_prop` discard local binder types (`LocalTy::None`), crashing on valid `Prop` proofs | **FIXED** | `13ea154` |
| **R13-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:3114-3116,3592,3608` | `Term::Force \| Term::LazyVal` in `is_erased_proof_term_in_scope` over-erases `Lazy Prop` AND under-erases `Force(lz : Lazy Prop)` | **FIXED** | `13ea154` |
| **R13-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:896-905,2578-2883,4276,5311` | `ty_hint` plumbing omits `RecordVal`/`LazyVal`/`Eq`/`IsFlat`/`Refl`/`FlatProof`, `EnvSlot::SecondClass`, and `eval_app_spine_to_slot` | **FIXED** | `13ea154` |
| **R13-S3-04** | S3 | **High** | `glam-eval/src/eval.rs:3968,3980,4260,4362,4702-4819` | `eval_app_spine_to_slot`, `eval_to_slot(Lam/Rec)`, and `apply_callable_to_slot` return bare `Value::Erased`, stripping `prop_family`/`erased_type_val` | **FIXED** | `13ea154` |
| **R13-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs:3868-3876,5930-6720` | `eval_lazy_val` drops runtime `Bool`/`Record`/`Data` values referenced only in dependent type annotations, breaking `Force` erasure | **FIXED** | `13ea154` |
| **R13-S3-06** | S3 | **Medium** | `glam-eval/src/eval.rs:1778-1793,2102-2118` | `Term::Match` in `is_erased_type_in_scope` / `is_prop_type_in_scope` ignores known runtime `Value::Data` scrutinees in `env` | **FIXED** | `13ea154` |
| **R13-S4-01** | S4 | **High** | `glam-verify/src/lrat.rs:524-721` | Cubic `O(N^3)` and quadratic `O(N^2)` CPU DoS in `verify_lrat` on untrusted LRAT witnesses (`verify_rat_groups`, tautology hints, `iter_active`) | **FIXED** | `9dc3dcf` |
| **R13-S4-02** | S4 | **High** | `glam-verify/src/vc.rs:1311-1341,1561-1658` | Cubic `O(N^3)` CPU DoS in `BuiltInSymbolicSolver::discharge_goal` and quadratic `O(N^2)` in `relevant_assumptions` | **FIXED** | `9dc3dcf` |
| **R13-S4-03** | S4 | **High** | `glam-verify/src/vc_sexpr.rs:348-465` | Unmetered OOM/CPU bypass of `R12-S4-02` in `eval_hoare_prog` (`post`, `assert-eq`, `assert-ne`) cloning register ASTs inside `parse_pred`/`parse_expr` | **FIXED** | `9dc3dcf` |
| **R13-S5-01** | S5 | **Medium** | `glam-obj/src/resolve.rs:794-827`, `glam-db/src/vcs.rs:4379-4784` | `orphan_schema_deps` omits stripping unlowered `@new:`/`@with:`/`@match:`/`@ctor:` prefixes, causing stale mutant cache hits on wire `SpecNode`s | **FIXED** | `93289e1` |

---

### Round 14 Active Findings Ledger (`7ebb2a6` — 22 Actionable: 1 Critical, 14 High, 7 Medium)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R14-S1-01** | S1 | **High** | `glam-kernel/src/check.rs:3282-3325,3688-3690,3876-3959` | `abelian_eq` vs `whnf_primop` mismatch breaks `def_eq` congruence, Closed-Term Subject Reduction, and Type Regularity (`x - x == 0`) | **FIXED** | `6c6160f` |
| **R14-S1-02** | S1 | **High** | `glam-kernel/src/check.rs:2380,2639,2777-2790,3358-3375` | `Prop`-sorted `Sigma` + `LetPair` large/value elimination breaks `def_eq` congruence, Closed-Term Subject Reduction, and Type Regularity | **FIXED** | `6c6160f` |
| **R14-S1-03** | S1 | **High** | `glam-kernel/src/check.rs:3710-3734,3844-3857` | One-sided syntactic Record-eta (and `Pi`-into-eta-record) violates `def_eq` transitivity, Closed-Term Subject Reduction, and Type Regularity | **FIXED** | `6c6160f` |
| **R14-S1-04** | S1 | **Medium** | `glam-kernel/src/check.rs:1277-1422` | `TypeWalk::validate_nested_data_tys` omits type-level/substructural checks on `App`, `Pair`, `RecordVal`, `LazyVal`, `Ctor`, and `Borrow` | **FIXED** | `6c6160f` |
| **R14-S2-01** | S2 | **High** | `glam-obj/src/sexpr.rs:864-928,1639-1700,1918-1934,2386-2398` | `sexpr.rs` `ast_depth` metering bypassed by `push_binder_telescope` / `:alias` and nested `(:let* ...)` `:borrow` chains | **FIXED** | `de63f43` |
| **R14-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs:7126,7541-7572,7785-7814` | Unmetered Phase-5 AST/RAM amplification in nominal `lower_with_sentinel` and unweighted `StrVal`/`BytesVal` cloning in `expand_using_binder_body` | **FIXED** | `de63f43` |
| **R14-S2-03** | S2 | **High** | `glam-obj/src/path.rs:482-487`, `resolve.rs:3388-3491,4249` | `PathMap::try_compose_metered` identity fast-path charges zero work & Phase-2 `seed_proto_lineage` runs unmetered exponential `try_compose` | **FIXED** | `de63f43` |
| **R14-S2-04** | S2 | **High** | `glam-obj/src/infer.rs:527-542` | `partition_inductives_by_scc` omits `def.ty` of opaque/non-alias slots (alphabetical `UnknownInductive` rejection & wrong `ResourceMode`) | **FIXED** | `de63f43` |
| **R14-S2-05** | S2 | **High** | `glam-obj/src/resolve.rs:5566,6022,6120-6160,6513-6523` | Contract `ReadDep::Impl` (`:unfold`) dropped across `Introduce`/`Default`/`Replace` -> `Override(None)` and C3 order-dependence in `Abstract`-vs-`Introduce` | **FIXED** | `de63f43` |
| **R14-S2-06** | S2 | **Medium** | `glam-obj/src/resolve.rs:5238-5244` | `remount_local_sym` omits `R13-S2-03` malformed-`Global` rejection in Phase-2 static sub-parents | **FIXED** | `de63f43` |
| **R14-S2-07** | S2 | **Medium** | `glam-obj/src/resolve.rs:5968-6016` | Conflict-lattice C3 order-dependence in `Introduce` vs `Remove + Introduce` diamond (`AmbiguousIntroduction` vs `DiamondConflict`) | **FIXED** | `de63f43` |
| **R14-S2-08** | S2 | **Medium** | `glam-obj/src/resolve.rs:6858,6924,6946` | `build_trait_infos` drops `impl_deps` and `bundle_guards` when lowering trait member contracts and type aliases | **FIXED** | `de63f43` |
| **R14-S3-01** | S3 | **Critical** | `glam-eval/src/eval.rs:2707-2721` | Cross-scope De Bruijn capture in `infer_erasure_type_hint_ref` (`EnvSlot::SecondClass` fallback) silently erases live runtime values to `Value::Erased` | **FIXED** | `559b6f6` |
| **R14-S3-02** | S3 | **High** | `glam-eval/src/eval.rs:3333-3334,3860,6794` | Over-broad `Term::LazyVal(_) => false` breaks erasure of `Prop`-sorted `LazyVal`s (`FirstClassFunctionEscaped` & β-equivalence violation) | **FIXED** | `559b6f6` |
| **R14-S3-03** | S3 | **High** | `glam-eval/src/eval.rs:240-245,3090-3111,4724-4726,4836-4882` | Missing `ty_hint` on `Usage::One` args in `eval_app_spine_to_slot` & dependent `RecordTy`s with open sibling fields crashes proof lambdas | **FIXED** | `559b6f6` |
| **R14-S3-04** | S3 | **Medium** | `glam-eval/src/eval.rs:1828-1872,2168-2213` | `Term::Match` discards constructor `fields` and `Term::LetPair` ignores `Value::Pair` in `is_erased_type_in_scope` / `is_prop_type_in_scope` | **FIXED** | `559b6f6` |
| **R14-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs:1813,2154,2456-2492,4126-4134` | `PrimOp` conditions on known `env` values in dependent type `If`s fail to fold, and `eval_lazy_val` drops `Value::Int`/`Unit`/`Str`/`Bytes` | **FIXED** | `559b6f6` |
| **R14-S4-01** | S4 | **High** | `glam-verify/src/vc.rs:1713-1734,1765-1780` | Remaining `O(D * M * \|goal\|)` and `O(K * M)` CPU DoS in `BuiltInSymbolicSolver::discharge_goal_indexed` (`sym_substs` & sibling `Implies`) | **FIXED** | `15e8651` |
| **R14-S4-02** | S4 | **High** | `glam-verify/src/vc_sexpr.rs:138-145,268-347` | Unmetered `st.get_reg` in `eval_hoare_prog` `ops` loop allows ~8,000x `MAX_HOARE_PROG_NODES` bypass via cancelling `sub`/`add` | **FIXED** | `15e8651` |
| **R14-S4-03** | S4 | **Medium** | `glam-verify/src/lrat.rs:429-431,476-488,556,801-817` | `ClauseDb::lit_occ` lazy pruning breaks RAT completeness and amplifies work on reused deleted LRAT clause IDs | **FIXED** | `15e8651` |
| **R14-S5-01** | S5 | **High** | `glam-obj/src/resolve.rs:946-1112,7650-7937`, `glam-db/src/vcs.rs:1162-1174,3395-3455,4633-4784` | Phase-5 lowering erases non-nominal `:struct`/`@new:`/`@with:`/`@match:` schema refs from `Abstract`/`StructDecl`/`DataDecl`, causing stale mutant cache hits | **FIXED** | `de63f43`, `cb4b2e4` |
| **R14-S5-02** | S5 | **High** | `glam-db/src/vcs.rs:3219-3251,1162-1174`, `glam-obj/src/resolve.rs:102-109` | `collect_slot_raw_refs` omits `impl_deps` on `Abstract`/`DataDecl`/`StructDecl`, causing stale `Killed`/`Survived` mutant cache hits | **FIXED** | `cb4b2e4` |

---

### Horizontal Cross-Cutting Audits (`H1`–`H4`, Base `0690f19` — 27 Architectural/Parity Fixes + 29-Item Lows Sweep)

Executed after completing ambient built-in elimination (`e7a43ae`), typed `GlobalKey`/`ObjTerm` AST separation (`fc65191`, `e70d152`), `glam-kernel` simplifications A1–A3a (`1a6b60e`, `caff4e7`, `de79269`), and Lean 4 B1–B2 (`b3ee0cc`, `75b853a`) to address cross-crate architectural blind spots left by vertical crate-slice rounds.

| Stream | Scope | Key Fixes Landed | RTG / Verification Evidence | Merge Commit |
|---|---|---|---|---|
| **H1 (Tags, Bijections & Exhaustiveness)** | All 8 crates | Added compile-time `const` bijection checks & single-source enum macros across `glam-hash` (`define_u8_enum!` for `HashAlg`/`NodeKind`), `glam-kernel` (`WrapArithOp`, `PrimOpTag` + `is_fixed_work`, derived `BuiltinId` bases, `all_proof_builtins()`, zero-wildcard matches on `Term`/`PrimOp`/`Usage`/`Sort`), `glam-obj` (typed `TermFrame` + `PrimOpTag`/`WrapArithOp`), `glam-eval` (exhaustive `eval_prim_value`, typed `BranchTier` + `VAL_TAG_INT`), `glam-verify` (`define_vc_tags!` for `SymMemTag`/`SymExprTag`/`PredTag`, exhaustive `SymExpr::try_visit_children`, zero wildcards in `vc.rs`/`hoare.rs`), `glam-db` (`define_str_enum!` for `RefKind`/`VerificationStatus`/`CacheCategory`, `BundleRecordTag`, `LandPolicy::parse`, exhaustive `slot_structurally_changed`), and `glam-cli` (single-source `define_cli_commands!` driving `dispatch`, `shell_target_spec`, and `print_help`, fixing missing `seed-demo`/`shell`/`query search` & dead `--output`). | Compile-time `const _: ()` assertions + `audit_h1_h2_h4_{obj,verify,db,cli}_regressions` | `2e9fea9`, `fb4562c` |
| **H2 (Boundary Cruft & Seam Dedup)** | All 8 crates | Eliminated cross-crate duplication & dead glue: single-source `glam_obj::builtin_runtime_env()` shared with `glam-eval::std_eval_env()` (aligning `IterateUntil`/`ParPair`); collapsed duplicated `term_within_nodes`/`term_is_closed_metered`/`is_erased_or_prop_type_in_scope` (`-600` LOC in `eval.rs`); deleted `279` lines of duplicate `SymExpr`/`Pred` wire codecs in `glam-db/codec.rs` (delegating to `glam_verify::Pred::{encode_wire,decode_wire}`, unifying `MAX_VC_AST_DEPTH = 256`); shared `verify_witness_envelope`, `validate_staged_spec_closure`, and `collect_static_spec_refs` between `glam-db` and `glam-cli`; shared `try_subst_params`/`canonical_record_inductive_spec`/`partition_inductives_by_scc` between `glam-obj` and `glam-verify/lean_export.rs`; unified `DEFAULT_WHNF_FUEL`/`MAX_SUBST_NODES`/`MAX_WHNF_CONCAT_BYTES`/`PROOF_EVAL_MAX_STEPS`; deleted dead `DbError::UnknownRemote` & dead bundle import wrappers. | `182/182` fast + `11/11` stress + `-1,000+` duplicated lines removed | `2e9fea9`, `fb4562c` |
| **H3 (4-Engine Semantic Parity)** | `glam-kernel`, `formal/lean`, `glam-eval`, `glam-verify/lean_export` | Closed all 12 cross-engine parity gaps: **`BUG-K1`** (forbid non-`Prop` linear/unique runtime capture in `Prop`-sorted `Lam`, including `Borrow -> Prop` `Comp(0)`); **`BUG-L-TRYALT`** (parameterized `HasType.tryAlt` by `{sFail}` requiring discardable failure payload + proved flagship theorem `speculation_failure_payload_discardable` in Lean 4); **`BUG-E1..E4`** (aligned `glam-eval` `LetPair`/`Match`/`Borrow`/`TryAlt` erasure & `IsFlat`/proof-builtin parity with `glam-kernel`); **`BUG-X1..X6`** (`lean_export.rs`: `Borrow` + borrowed `Match` wrapping, capture-free `try_subst_params`, Lean 4 `structure` emission + `.f{idx}` projections for kernel structure-eta `Refl` parity, `Borrow -> Prop` `Comp(0)` `Prop` classification, non-uniform inductive parameter promotion + `_` arm wildcards, `Exists` `LetPair` / `Borrow` `let` annotations, and `noncomputable section`). | `audit_h3_bug_k1_*`, `audit_h3_h4_eval_parity_regressions`, `audit_h3_lean_export_parity_x1_through_x6`, `lake -d formal/lean build` (`17/17` jobs, 0 `sorry`), live `lean` 4.37.1 check on `7/7` exported `.lean` files | `2e9fea9`, `fb4562c` |

---

### Deferred Low-Priority Findings Backlog (Rounds 1–14 — All 29 Triaged in `H4`: 10 Superseded, 11 Fixed, 8 Kept Deferred)

Every one of the **29** unfixed Low findings logged across Rounds 1–14 was re-verified line-by-line against live source in Horizontal Audit **H4**. **10** were already superseded/fixed by prior refactors (`A2`, `A3a`, typed `GlobalKey`, R7–R12 inline fixes), **11** live findings were fixed with RTG regression tests in Branches 1–2 (`2e9fea9`, `fb4562c`), and **8** low-risk/by-design items remain intentionally deferred with explicit Phase 5/6 triggers.

| ID | Round / Slice | Crate | Location | Summary | Final Status (`H4`) | Commit / Rationale |
|---|---|---|---|---|---|---|
| **R3-S3-L5** | R3 / S3 | `glam-eval` | `crates/glam-eval/src/artifact.rs:618` | Infallible `Dir::content_hash()` fallback on errored `Dir`s hashes entry names + error message only (`try_content_hash()` is unaffected). | **KEPT DEFERRED** | `try_content_hash()` is the canonical storage/CLI path |
| **R3-S5-L5** *(also R12-S5-L4)* | R3, R12 / S5 | `glam-cli` | `crates/glam-cli/src/layers.rs` (`resolve_user_config_readonly`) | Reject `http://`/`https://` remote user layers in read-only mode so `GET`/`HEAD` requests never trigger outbound fetches or DB writes. | **FIXED** | `fb4562c` (`be4916a`, `audit_h1_h2_h4_cli_regressions`) |
| **R3-S5-L6** | R3 / S5 | `glam-cli` | `crates/glam-cli/src/commands.rs` | Reject silent extra trailing positional args across `project list\|refs`, `draft list\|drop`, `view`, `query *`, `diff`, `remote *`, `cache stats`. | **FIXED** | `fb4562c` (`be4916a`, `audit_h1_h2_h4_cli_regressions`) |
| **R5-S1-L3** | R5 / S1 | `glam-hash` | `crates/glam-hash/src/envelope.rs` (`CasEnvelope::rehash`) | Does not verify remapped `refs` match `new_alg` / `digest_len()`. | **KEPT DEFERRED** | Moot while only `Blake3_256` exists; revisit when adding 2nd hash alg |
| **R5-S1-L4** | R5 / S1 | `glam-hash` | `crates/glam-hash/src/lib.rs` | Fixed `track6_cas_envelope_wire_fuzzer_zero_panics_or_hangs` biased header bytes to match `CasEnvelope::decode_wire` v1 layout. | **FIXED** | `2e9fea9` (`7ac4a16`) |
| **R5-S2-L2** | R5 / S2 | `glam-obj` | `crates/glam-obj/src/path.rs` (`from_dotted`) | `SlotPath::from_dotted(".")` now returns `SlotPath([])` matching `.env_symbol()`. | **SUPERSEDED** | Fixed in `b97dbe0` + typed `GlobalKey` refactor (`fc65191`) |
| **R5-S2-L3a** | R5 / S2 | `glam-obj` | `crates/glam-obj/src/sexpr.rs` (`parse_local_sigil`) | Reject `.` inside local binder sigils (`$`, `&`, `!`, `~`) so unreachable `$x.a` binders fail at parse time. | **FIXED** | `2e9fea9` (`7ac4a16`, `audit_h1_h2_h4_obj_regressions`) |
| **R5-S2-L3b** | R5 / S2 | `glam-obj` | `crates/glam-obj/src/infer.rs` | Pass 2 now includes lower layers' `ReadDep::Impl` when unfolding transparent `PriorImpl` during implicit synthesis. | **FIXED** | `2e9fea9` (`7ac4a16`, `audit_h1_h2_h4_obj_regressions`) |
| **R5-S3-L2** | R5 / S3 | `glam-eval` | `crates/glam-eval/src/{eval,artifact}.rs` | `eval.rs` `StrVal`/`BytesVal` step metering already fixed (`4de8f8a`/`cec21bb`); `BlobRope::concat` `usize::MAX` `.expect` unreachable from glam terms. | **KEPT DEFERRED** | Primary half fixed; secondary `Monoid::append` `.expect` unreachable |
| **R6-S1-L2** *(also R12-S1-L5)* | R6, R12 / S1 | `glam-hash` | `crates/glam-hash/src/envelope.rs` | `ContentHash` `pub` fields asserted in `encode_wire`/`content_hash` (unreachable from wire/hex/storage decoders). | **KEPT DEFERRED** | Low-risk breaking Rust-API hardening (private fields later) |
| **R6-S2-L2** | R6 / S2 | `glam-obj` | `crates/glam-obj/src/resolve.rs` | Causal `PriorUndefined` and `OverrideContractMismatch` now execute before `if currently_removed`. | **SUPERSEDED** | Fixed in `7f1d39d` (`R7-S2-07b`) & `8c090b1` (`R8-S2-06`) |
| **R6-S3-L2b** | R6 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` | `@layer.<k>.` string prefix replaced by typed `GlobalKey::Layer { idx, slot }` + `lookup_slot_contract`. | **SUPERSEDED** | Fixed by `R9-S3-06` + typed `GlobalKey` (`fc65191`) |
| **R6-S3-L4** | R6 / S3 | `glam-eval` | `crates/glam-eval/src/asm.rs` | Added signed 32-bit `auipc+addi` reach check (`LayoutError::AddrOutOfRange`) in `emit_auipc_addi` & corrected pass-bound comment to `<= 2*N + 1`. | **FIXED** | `2e9fea9` (`7ac4a16`, `r6_s3_l4_auipc_addi_enforces_signed_32bit_reach`) |
| **R6-S3-L5** | R6 / S3 | `glam-eval` | `crates/glam-eval/src/value.rs` (`ArrayBuf::set_in_place`) | Cached `sym_nodes` diagnostic doesn't account for cross-element `Arc` sharing. | **KEPT DEFERRED** | Diagnostic-only (`ArenaStats`); revisit with Phase 5 `FlatSlab` |
| **R6-S4-L1** *(also R12-S4-L3)* | R6, R12 / S4 | `glam-solver` | `crates/glam-solver/src/cadical.rs` (`trim_rup_lrat`) | `has_rat` misses positive-hint-only zero-negative-hint RAT steps. | **KEPT DEFERRED** | Strictly fail-closed completeness nit; `verify_lrat` always checks |
| **R6-S4-L3** | R6 / S4 | `glam-verify` | `crates/glam-verify/src/hoare.rs` (`emit_ret`) | `VerifiedFragBuilder::emit_ret` sets `self.reachable = false`. | **SUPERSEDED** | Fixed in `aa9c6ca` (`R7-S4-01`) |
| **R10-S3-L1** | R10 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` (`parallel_scan`) | Capped multi-worker `Vec::with_capacity` allocations in `parallel_scan` with `.min(4096)` matching `parallel_map`. | **FIXED** | `2e9fea9` (`7ac4a16`, `audit_h3_h4_eval_parity_regressions`) |
| **R10-S3-L2** | R10 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` | `Term::RecordTy`/`RecordVal`/`Proj` deleted from kernel and evaluator. | **SUPERSEDED** | Eliminated by A3a Record Desugaring (`de79269`) |
| **R12-S1-L2** | R12 / S1 | `glam-kernel` | `crates/glam-kernel/src/check.rs` (`register_inductive_group`) | `check_params` calls `ensure_no_borrow(ps, name, pty)`, rejecting `BorrowTy` params. | **SUPERSEDED** | Eliminated by A2 Stratified Sorts (`caff4e7`) |
| **R12-S1-L3** | R12 / S1 | `glam-kernel` | `crates/glam-kernel/src/check.rs` (`is_flat_in_ctx`) | `is_flat_in_ctx` no longer takes `ctx` or clones `fst_ty`. | **SUPERSEDED** | Eliminated by A2 kernel trim (`caff4e7`) |
| **R12-S1-L4** | R12 / S1 | `glam-kernel` | `crates/glam-kernel/src/check.rs` (`def_eq_structural`, `Borrow`) | Now uses `pop_type(&oty_raw, 1)` instead of `shift_bounded(&t, -1, 0)`. | **SUPERSEDED** | Eliminated by A2 kernel trim (`caff4e7`) |
| **R12-S3-L1** | R12 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` (`infer_erasure_type_hint_ref`) | Returns `shift_bounded_eval(...).map(UnfoldTerm::Owned)` (`None` on overflow, never unshifted `raw`). | **SUPERSEDED** | Fixed inline in `40d6b6d` (R12-S3) |
| **R12-S3-L2** | R12 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` (`Term::Pair`) | Direct `eval_inner(Term::Pair)` now erases `Prop`-sorted `Sigma` pairs to `Value::Erased`, matching `eval_slot`/`Let`. | **FIXED** | `2e9fea9` (`7ac4a16`, `audit_h3_h4_eval_parity_regressions`) |
| **R12-S3-L3** | R12 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` (`project_arg_for_param_ty`) | Projects higher-order `Prop`-family var (`U64 -> Prop`) to ground `Eq(Unit, (), ())`. | **KEPT DEFERRED** | Narrow edge case (dependent `Usage::One` arg over HO `Prop`-family var) |
| **R12-S3-L4** | R12 / S3 | `glam-eval` | `crates/glam-eval/src/eval.rs` (`rewrite_global_key`) | Iterates flat `Term::Let` spines only; recurses on non-`Let` children. | **KEPT DEFERRED** | Unreachable >5k non-`Let` depth outside synthetic Rust `ResolvedObject`s |
| **R12-S4-L1** | R12 / S4 | `glam-verify` | `crates/glam-verify/src/hoare.rs` (`load_stack`) | Dropped redundant `.simplify()` pass in `SymState::load_stack` (`ProgState::set_reg` was already clean). | **FIXED** | `fb4562c` (`be4916a`, `audit_h1_h2_h4_verify_regressions`) |
| **R12-S4-L2** | R12 / S4 | `glam-verify` | `crates/glam-verify/src/hoare.rs` (`emit_ld`) | Guards `rd != reg::ZERO` before `bind_fresh_load_param`. | **SUPERSEDED** | Fixed inline in `db0f267` |
| **R12-S4-L4** | R12 / S4 | `glam-verify` | `crates/glam-verify/src/hoare.rs` | Enforced `assert_reg(r)` (`r < 32`) before `self.buf.emit_*` across all 8 emit methods (including `!self.reachable` paths). | **FIXED** | `fb4562c` (`be4916a`, `audit_h1_h2_h4_verify_regressions`) |
| **R12-S5-L1..L3,L5** | R12 / S5 | `glam-db` | `crates/glam-db/src/vcs.rs` | **(L1)** Set `overflow = true` on 32-iter `LateBound` non-convergence; **(L2)** `cas_swap_ref(None, ...)` in `create_project`; **(L3)** preserve `target_entry.base_commit` in `land_draft`; **(L5)** `replace_discovery_records` in derived `cache.sqlite` remains intentionally deferred (self-heals on `glam check`). | **L1–L3 FIXED** *(L5 deferred)* | `fb4562c` (`be4916a`, `audit_h1_h2_h4_db_regressions`) |

---

### Round 15 Vertical Audit Ledger (`d21e8d8` — 29 Actionable: 3 Critical, 12 High, 14 Medium — ALL 29/29 FIXED)

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R15-S1-01** | S1 | **Critical** | `glam-kernel/src/{usage,check}.rs`, `formal/lean/GlamKernel/` | `Val(u, LINEAR/UNIQUE) <: Comp(u)` dropped resource mode, breaking linearity, uniqueness, `TryAlt` isolation, and Lean metatheory -> stratified `Sort::Comp(u32, ResourceMode)` | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S1-02** | S1 | **Critical** | `glam-kernel/src/{term,usage,check}.rs`, `formal/lean/GlamKernel/` | Closures capturing `:linear`/`:unique` values could bind at `Usage::Many` -> added `Term::Pi { fn_mode }` and `Lam` closure-capture discipline | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S1-03** | S1 | **High** | `glam-kernel/src/check.rs` | `def_eq_struct_eta` violated transitivity / Subject Reduction on 1-ctor structs with `Prop`/0-field fields -> added `is_def_subsingleton` and type-directed `def_eq_at` | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S1-04** | S1 | **High** | `glam-kernel/src/check.rs` | `Prop` proof irrelevance and lambda-eta in `def_eq` violated Subject Reduction under stratified `Pi` subtyping -> type-directed `def_eq_at`/`def_eq_pi_eta` | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S1-05** | S1 | **Medium** | `glam-kernel/src/check.rs` | `Term::Rec` omitted `BUG-K1` (`forbid_prop_runtime_capture`) before popping its own parameter | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S1-06** | S1 | **Medium** | `glam-kernel/src/check.rs` | Unmetered `O(P * F)` / `O(G^3)` CPU DoS in `Env::register_inductive_group` (`PosCheck`/`mentions_target`/`check_params`) | **FIXED** | `27e24df` (`bb507b5`) |
| **R15-S2-01** | S2 | **High** | `glam-obj/src/{abelian,infer}.rs` | Unmetered OOM / CPU DoS in propositional Abelian synthesizer -> weighted `*_budgeted` wired to `SynthCtx::subst_budget` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-02** | S2 | **High** | `glam-obj/src/{ast,envelope,sexpr,resolve}.rs` | `EdgeMap.refs()` firewall & virtualization bypass via second-class traits (`UsingPi`/`UsingLam`/`BundleVar`/`Bundle.trait_ref`) -> internal `guard_id`/`trait_guard_id` + `on_guarded_dir` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-03** | S2 | **High** | `glam-obj/src/cache.rs` | Missing proof builtins in `cache.rs` opacity checks, `PriorImpl`, and non-nominal `StructDecl` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-04** | S2 | **Medium** | `glam-obj/src/path.rs` | User `SlotPath` `"{}"` collided with canonical empty record name `"{}"` -> reject `{`, `}`, `,` in segments | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-05** | S2 | **Medium** | `glam-obj/src/abelian.rs` | Wrong eliminator / universe (`EqSubst` on `Prop`, `eq_trans` on `Val(u >= 1)`) -> WHNF sort check + direct `IntTy(k)` `eq_subst_prop` transport | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-06** | S2 | **Medium** | `glam-obj/src/infer.rs` | Phase 5.5 Pass 1 ordering broke alphabetically-later `:Record` contracts & `:alias` chains -> unified Kahn topo order with pass-through nodes | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-07** | S2 | **Medium** | `glam-obj/src/infer.rs` | Stage 2 hardcoded 3-round cap & fallback stub mode -> bound by `data + struct + 2` and join substructural field modes | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S2-08** | S2 | **Medium** | `glam-obj/src/sexpr.rs` | `print_resolved_object` broke S-expr roundtrip on `:proj`/`:match` with proof builtins or non-alias `PriorImpl` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S3-01** | S3 | **Critical** | `glam-eval/src/eval.rs` | `eval_to_slot` set `erased_type_val = true` on runtime type builtins (`Dir`/`Blob`/`Cursor`/`Obligation`), erasing live `Value::Dir` values | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S3-02** | S3 | **High** | `glam-eval/src/eval.rs` | `Prop`-returning builtins (`EqSubst`, `ArrayGet`, `ForRange`, `ForRangeLin`, `ArrayReduce`, `IterateUntil`) missed by `app_head_returns_prop` / `EqSubst` motive hint | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S3-03** | S3 | **High** | `glam-eval/src/eval.rs` | `Term::LazyVal` over proof/Prop-returning builtins failed to erase to `Value::Erased` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S3-04** | S3 | **High** | `glam-eval/src/eval.rs` | `project_small_closed_ty_hint` dropped open `Sigma`, nested `DataTy`, and `ArrayTy` hints -> recursive depth/node-capped projection | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs` | Out-of-order eager `Usage::One` pre-eval on uninstantiated dependent params + `eval_env_val` missing multi-arm `Term::Match`/`If` | **FIXED** | `266ddd1` (`0add87e`) |
| **R15-S4-01** | S4 | **High** | `glam-verify/src/lean_export.rs` | Universe mismatch in `mutual` inductives & promoted non-uniform inductives (`BUG-X5`) -> unified `scc_level`, universe-poly canonical records, `promoted_levels` propagation & clean skipping | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-02** | S4 | **High** | `glam-verify/src/lean_export.rs` | Incomplete `BUG-X4` `Comp`/`Borrow` -> `Prop` erasure -> generalized across `Pi`/`Lam`/WHNF `Let` + clash detection in `App`/`If`/`Match`/`Pair`/`Ctor`/`Eq` | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-03** | S4 | **High** | `glam-verify/src/lean_export.rs` | Unbounded recursion & `O(N^2)` work in `is_lean_prop_valued_type` and `tarjan_sccs` -> iterative bounded algorithms + per-slot `slot_prop_arity` memo | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-04** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | `Glam.bytesPushLe` used `termination_by` well-founded recursion, breaking definitional `@Eq.refl` parity -> structural `Nat` recursion | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-05** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | Borrowed `Match` wrapped erased (`Usage::Zero`) non-copyable fields in `BorrowTy` -> added `&& *fm != Usage::Zero` | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-06** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | Public `vc_to_lean_theorem` spliced `theorem_name` unsanitized -> added `sanitize_lean_theorem_name` | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S4-07** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | Public `export_erased_term_to_lean(_, Some(obj))` omitted `structure_inds`/`indexed_inds` -> shared `classify_object_inductives` helper | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S5-01** | S5 | **High** | `glam-db/src/vcs.rs:2635` | `land_draft` Tier-2 CAS swap wiped `target_entry.base_commit` to `None`, dropping commits on nested draft landing | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S5-02** | S5 | **Medium** | `glam-cli/src/commands.rs:1132-1155` | `glam verify --export-lean <dir>` lacked symlink traversal & canonicalization guards | **FIXED** | `a279a61` (`6d60f6b`) |
| **R15-S5-03** | S5 | **Medium** | `glam-db/src/vcs.rs:1751-1760` | Trailing `/` or `/.` bypassed `out_dir.symlink_metadata()` `lstat(2)` check in `extract_spec_artifacts_entry` | **FIXED** | `a279a61` (`6d60f6b`) |

---

### Round 16 Horizontal Audit Ledger (`8fa98b1` — 22 Unique Actionable: 1 Critical, 14 High, 7 Medium — ALL 22/22 FIXED)

Horizontal passes exercised the 3-theme protocol (`HA`: AST & Representation Boundaries, `HB`: Invariant Duplication & TCB Minimization, `HC`: End-to-End Threat & Cost Flows). Notably, `glam-kernel`, `formal/lean/`, `glam-hash`, and `glam-solver` recorded **0 Critical / 0 High / 0 Medium** findings. Two `>= 3` root-cause clusters (`glam-eval` erasure and `glam-verify/src/lean_export.rs` partial walkers) received structural unifications rather than point patches.

| ID | Pass | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R16-HA-01** | HA | **High** | `glam-obj/src/{ast,envelope,sexpr,infer}.rs` | `ObjTerm::UsingPi` lacked `fn_mode` (wire tag `56`), breaking `:linear`/`:unique` trait-parameterized closures & `:alias` multi-binder `fn_mode` | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HA-02** | HA | **High** | `glam-eval/src/eval.rs` | `is_erased_or_prop_type_in_scope` dropped `fn_mode.is_substructural()` / `is_borrow_sort_type` on `Pi` and non-`Prop` `Sort` on `Global` under `strict_prop` | **FIXED** | `68beb9f` (R16-B) |
| **R16-HA-03** | HA | **High** | `glam-obj/src/resolve.rs` | Phase 3 contract checks compared raw `ObjTerm` equality including `guard_id` (spurious `ContractMismatch` across guarded mounts) & dropped `extra_guarded_contracts` firewall preservation | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HA-04** | HA | **Medium** | `glam-obj/src/ast.rs` | `ObjTerm::encode` omitted `0`/`1` presence discriminant for `UsingPi`/`UsingLam`/`Bundle`/`BundleVar` guards (canonical hash collision risk) | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HA-05** | HA | **Medium** | `glam-db/src/codec.rs` | Non-canonical `Witness` `env.refs`, unused/duplicate/permuted `Commit` `env.refs`, and unsorted/duplicate `FootprintSummary` keys accepted on decode | **FIXED** | `16e8016` (R16-D) |
| **R16-HA-06** | HA | **Medium** | `glam-verify/src/lean_export.rs` | Partial AST walkers (`is_lean_prop_valued_type_inner` / `term_emitted_prop_arity`) omitted `Term::Match` & `Term::Borrow` (`Comp`/`Borrow` -> `Prop` erasure parity) | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-01** | HB | **High** | `glam-eval/src/eval.rs` | Destructive `std::mem::replace(val, Value::Erased)` in `eval_to_slot` & `take_linear_val` wiped non-unique linear values shared across borrows/closures -> restricted to `Value::Array(_) \| Value::Dir(_)` | **FIXED** | `68beb9f` (R16-B) |
| **R16-HB-02** | HB | **High** | `glam-eval/src/eval.rs` | `project_arg_for_param_ty` evaluated `is_prop_type_in_scope` before checking `prop_family: true` vars, and `eval_to_slot_let_chain` missed `is_erased_proof_term` fast-path | **FIXED** | `68beb9f` (R16-B) |
| **R16-HB-03** | HB | **High** | `glam-eval/src/{value,arena,eval}.rs` | Erasure metadata (`prop_family`, `erased_type_val`) lost across `Pair`/`LetPair`, `Ctor`/`Match`, and `Value::Var` -> unified proof-irrelevant `Value::ErasedMeta(u8)` | **FIXED** | `68beb9f` (R16-B) |
| **R16-HB-04** | HB | **Medium** | `glam-eval/src/eval.rs` | `project_closed_ty_inner` missed `Term::Pi` arm and lacked `binder_depth` tracking across nested binders | **FIXED** | `68beb9f` (R16-B) |
| **R16-HB-05** | HB | **High** | `glam-verify/src/lean_export.rs:2051` | `Term::Ctor` field check erroneously appended `&fields[..fi]` into `try_subst_params`, shifting de Bruijn indices past `type_args` | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-06** | HB | **High** | `glam-verify/src/lean_export.rs:2189` | `Term::Eq` and `Term::Refl` only rewrote `Comp`/`Borrow` -> `Prop` at arity `0`, missing higher-arity `k >= 1` function types | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-07** | HB | **High** | `glam-verify/src/lean_export.rs` | `term_emitted_prop_arity` missed `Term::Let`, `Term::LetPair`, `Term::Borrow`, and `Term::Match` (overlaps `R16-HA-06`) -> exhaustive binder-aware walker | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-08** | HB | **High** | `glam-verify/src/lean_export.rs` | `effective_lean_universe_of_type` & `check_no_promoted_universe_clash` missed `Let`/`LetPair`/`Borrow`/`Match`/`If` under `Pi` & `Match` arms -> exhaustive walkers + per-arm clash checks | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-09** | HB | **Medium** | `glam-verify/src/lean_export.rs` | `emit_term(Term::Borrow)` did not rewrite `Comp`/`Borrow` -> `Prop` target/obs types or propagate `tgt_prop_arity`/`obs_prop_arity` to `obs`/`cont` | **FIXED** | `99d4c91` (R16-C) |
| **R16-HB-10** | HB | **Medium** | `glam-obj/src/cache.rs` | `verify_match_opacity` shifted `inst_raw` prematurely before substituting ctor fields -> use unshifted `&inst_raw` | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HC-01** | HC | **Critical** | `glam-db/src/vcs.rs` | Trojan/crafted imported `CommitNode` bypassed QTT on Fast-Forward/Tier-1, replayed unauthenticated `C.delta != C.root_spec`, and trusted spoofed `write_set`/`read_set` -> full in-memory delta replay verification + recomputed writes/reads + cached `check_spec` on FF/Tier-1 | **FIXED** | `16e8016` (R16-D) |
| **R16-HC-02** | HC | **High** | `glam-obj/src/sexpr.rs` | Unbounded AST node expansion in `ElabCtx` / `:seq` desugaring -> `MAX_ELAB_NODES = 500_000` + `:seq` pre-charging | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HC-03** | HC | **High** | `glam-verify/src/lean_export.rs` | Exponential `O(2^N)` slot-DAG CPU DoS in `effective_lean_universe_of_type` & `is_lean_prop_valued_type_inner` -> shared `MAX_SLOT_EXPORT_WORK = 65_536`, `slot_effective_universe`/`slot_lean_prop_arity` memos, and early `slot_deps` pre-filter | **FIXED** | `99d4c91` (R16-C) |
| **R16-HC-04** | HC | **High** | `glam-eval/src/eval.rs` | Exponential / repeated `project_closed_ty_inner` calls in `eval_app_spine_to_slot` -> strict 64-node budget + single hoisted projection | **FIXED** | `68beb9f` (R16-B) |
| **R16-HC-05** | HC | **High** | `glam-obj/src/infer.rs`, `glam-kernel/src/check.rs` | Stage-2 inductive fixed-point re-registered all groups in `O(N^3)` -> topological SCC + dirty-worklist + atomic `Env::replace_inductive_group` (`O(N)`) | **FIXED** | `86f4eb0` (R16-A) |
| **R16-HC-06** | HC | **High** | `glam-db/src/vcs.rs`, `glam-eval/src/artifact.rs` | DAG shared-leaf `Dir` extraction disk/hash bomb -> upfront `MAX_EXTRACT_TOTAL_BYTES = 512 MiB` cap + `BlobRope::shared_leaf_key`/`as_contiguous_slice` dedup | **FIXED** | `16e8016` (R16-D) |
| **R16-HC-07** | HC | **Medium** | `glam-db/src/{bundle,vcs}.rs`, `glam-cli/src/http_client.rs` | `O(C * S)` repeated `validate_staged_spec_closure` + duplicate `RefHint` refresh amplification + unbounded bundle counts -> shared `verified_specs` memo, deduplicated `refs_to_refresh`/`staged_ref_entries`, `MAX_BUNDLE_RECORDS`/`MAX_BUNDLE_REF_HINTS` | **FIXED** | `16e8016` (R16-D) |
| **R16-HB-L3/L4** | HB *(Low)* | **Low** | `glam-cli/src/commands.rs`, `glam-kernel/src/{check,usage}.rs` | Added shared `reject_symlink_path` guard to `glam export -o` (matching `--export-lean`); trimmed dead `Term::Pi` branch & redundant `whnf_cow` in `def_eq_struct_eta` and unused `Sort::is_first_order` (`kernel_loc` 4,909 -> 4,906) | **FIXED** | `86f4eb0`, `16e8016` |

---

### Round 17 Vertical Audit Ledger (`e7275e5` — 22 Actionable: 3 Critical, 10 High, 9 Medium — ALL 22/22 FIXED)

Vertical slices `S1`–`S5` were audited against `e7275e5`. Three `>= 3` root-cause clusters (`glam-kernel` + `formal/lean` `Prop`/subtyping/inductive-replacement, `glam-obj` Phase-2/Stage-2 hashing & contract/guard tracking, and `glam-eval` `Sort::Borrow`/`ErasedMeta`/dynamic type flags) received structural fixes rather than point patches, plus 5 bonus Low findings closed alongside.

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R17-S1-01** | S1 | **Critical** | `glam-kernel/src/check.rs` | `Env::replace_inductive_group` allowed upgrading/replacing an inductive while outside inductives depended on it (directly or via transparent aliases) -> added dependent-group check & atomic rollback | **FIXED** | `74fb896` (`0e910e4`) |
| **R17-S1-02** | S1 | **Critical** | `glam-kernel/src/check.rs` | `Prop`-sorted `Pi` could declare `Usage::One` non-`Prop` parameters (erased proof consuming linear token) -> rejected in `Pi` formation + defense-in-depth in `App` | **FIXED** | `74fb896` (`0e910e4`) |
| **R17-S1-03** | S1 | **High** | `glam-kernel/src/check.rs`, `formal/lean/` | `Prop`-codomain `Pi` with substructural `fn_mode` & `Prop`-sorted `Pi <: Comp(0, LINEAR)` subtyping/`join_types` violated `Prop` isolation -> rejected & proved `prop_pi_subtyping_isolated` in Lean 4 | **FIXED** | `74fb896` (`0e910e4`) |
| **R17-S1-04** | S1 | **High** | `glam-kernel/src/check.rs` | `rigid_substructural_status` treated opaque `Global` with `Val(0, UNR)` sort as `NonCopyable`, rejecting valid neutral `If` joins -> check rigid global sort | **FIXED** | `74fb896` (`0e910e4`) |
| **R17-S1-05** | S1 | **Medium** | `formal/lean/GlamKernel/` | Lean 4 `HasType` / `SubTy` / `speculation_failure_payload_discardable` drifted slightly behind `R15`–`R17` kernel rules -> aligned & re-proved all `22/22` theorems (`17/17` Lake jobs, 0 `sorryAx`) | **FIXED** | `74fb896` (`0e910e4`) |
| **R17-S2-01** | S2 | **Critical** | `glam-obj/src/{envelope,resolve}.rs` | Phase-2 synthesized `local_spec`s carrying `RootAnchored` `SlotRef`/`SchemaRef` collided on content hash across distinct anchors -> domain-separated `RootAnchored` envelope hashing | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S2-02** | S2 | **High** | `glam-obj/src/cache.rs` | `CheckCache` `data_digest` omitted nominal constructor field usages & `:abstract` substructural sorts, yielding stale cache hits after `:linear` changes | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S2-03** | S2 | **High** | `glam-obj/src/sexpr.rs` | `:seq` AST node cap charged unweighted node count, permitting string-duplication OOM bombs -> charge `node_weight()` | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S2-04** | S2 | **High** | `glam-obj/src/resolve.rs` | `extra_guarded_contracts` omitted from contract equivalence & persisted across `Remove` + post-`Remove` `Default(Some)` -> compared & cleared on re-introduction | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S2-05** | S2 | **Medium** | `glam-obj/src/resolve.rs` | Contract-less cooperative `Override` in a C3 diamond failed to inherit `causal_c`'s own `BundleGuards` | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S2-06** | S2 | **Medium** | `glam-obj/src/infer.rs` | Stage-2 schema fixpoint missed multi-hop aliases, early-alias invalidation, and slot-contract schema deps -> full transitive invalidation & clean `base_env` rebuild | **FIXED** | `a8f2b7e` (`29ebe58`) |
| **R17-S3-01** | S3 | **High** | `glam-eval/src/eval.rs` | `project_closed_ty_inner` collapsed open `Term::BorrowTy` inside `Pi` to `UnitTy`, falsely erasing `Comp(0)` `Array`s -> always preserve `BorrowTy` wrapper | **FIXED** | `5e7ba8e` (`423bbd6`) |
| **R17-S3-02** | S3 | **High** | `glam-eval/src/{value,eval}.rs` | `Sort::Borrow` erasure bypasses (`:& Eq` under `strict_prop`, `~B : Borrow 0`, `If` returning `BorrowTy`) -> 3-bit `Value::ErasedMeta` (`borrow_type_val`) + `is_borrow_sort_type` + `app_ret_type_is_erased_ex` guard | **FIXED** | `5e7ba8e` (`423bbd6`), `7f3c10c` |
| **R17-S3-03** | S3 | **High** | `glam-eval/src/eval.rs` | `Match` & `LetPair` inside `is_erased_or_prop_type_in_scope` failed to extract `ErasedMeta` flags from scrutinee/pair fields | **FIXED** | `5e7ba8e` (`423bbd6`) |
| **R17-S3-04** | S3 | **Medium** | `glam-eval/src/eval.rs` | `apply_callable_to_slot` `Borrow` arm dropped `Value::ErasedMeta` and stored unnormalized `ErasedMeta` directly in `EnvSlot` -> normalizing `EnvSlot::from_val` | **FIXED** | `5e7ba8e` (`423bbd6`) |
| **R17-S3-05** | S3 | **Medium** | `glam-eval/src/eval.rs` | `Lazy (Type 0)` failed to distinguish `:Prop` vs `:U64` across `mk_lazy_ty` / `(:lazy (id_ty :U64))` -> dynamic `ErasedMeta` propagation on `Force`/`LazyVal` | **FIXED** | `5e7ba8e` (`423bbd6`) |
| **R17-S3-06** | S3 | **Medium** | `glam-eval/src/eval.rs` | Dynamic runtime `If ($f ()) :Prop :U64` in `Let` and `Borrow` used static flags instead of evaluating branch flags -> `eval_dynamic_type_flags` | **FIXED** | `5e7ba8e` (`423bbd6`) |
| **R17-S4-01** | S4 | **High** | `glam-verify/src/lean_export.rs` | `is_lean_prop_valued_type_inner(Term::App)` missed blocked `App` returning `Prop` when `whnf` stays stuck -> check `term_emitted_prop_arity(&fun_c, steps) == Some(1)` | **FIXED** | `7f3c10c` (`0a7f143`) |
| **R17-S4-02** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | `effective_lean_universe_of_type` & `check_no_promoted_universe_clash` missed blocked `App` under `Pi` -> unified `effective_lean_universe_after_apps` | **FIXED** | `7f3c10c` (`0a7f143`) |
| **R17-S4-03** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | `emit_term(Term::If)` hid promoted Lean universes when `t_sort` had leading `Pi` binders -> strip `Pi` binders via `effective_lean_universe_after_apps` | **FIXED** | `7f3c10c` (`0a7f143`) |
| **R17-S5-01** | S5 | **High** | `glam-db/src/{backend,bundle,lib}.rs` | Duplicate `BundleRecordTag::Envelope` / cert records amplified CPU verification & SQLite writes -> dedup by `env_hash`/`goal_hash` before verify + batched WAL `put_proof_certs_atomic` | **FIXED** | `7f3c10c` (`0a7f143`) |
| **R17-S5-02** | S5 | **Medium** | `glam-db/src/{bundle,vcs}.rs`, `glam-cli/src/http_client.rs` | Imported commits lacked `witnesses`/`parents` `NodeKind` & `delta` static-parent closure checks; `land_draft` didn't locally authenticate witnesses; witness-stripped commits failed re-export -> `validate_staged_commit_refs`, `filter_verified_witnesses`, skip `commit.witnesses` when `!include_witnesses` | **FIXED** | `7f3c10c` (`0a7f143`) |
| **R17-Bonus-Lows** | S3/S4/S5 *(Low)* | **Low** | `glam-eval/src/artifact.rs`, `glam-verify/src/lean_export.rs`, `glam-db/src/vcs.rs` | `R17-S3-L1/L3` (`BlobRope` `(u8, usize, usize)` leaf key); `R17-S4-L2` (staged `push_match_arm_locals`); `R17-S5-L1/L2/L4` (recomputed read-set `.insert`, FF `verify_draft_deltas_match_resolved`, check all matching `SpecificVc` names); plus zero-step `Sigma`/closed `snd_ty` fast-paths keeping `codata_lazy_dir_stress` `< 250k` steps | **FIXED** | `5e7ba8e`, `7f3c10c` |

---

### Round 18 Horizontal Audit Ledger (`91d4702` — 11 Unique Actionable: 0 Critical, 8 High, 3 Medium — ALL 11/11 FIXED)

Horizontal passes (`HA`: AST & Representation Boundaries, `HB`: Invariant Duplication & TCB Minimization, `HC`: End-to-End Threat & Cost Flows) audited commit `91d4702` and achieved **0 Critical findings** across all 8 crates + Lean 4 formalization (`29 -> 22 -> 22 -> 11`). Two `>= 3` root-cause clusters (`glam-eval` dynamic `Sort`-returning erasure and `glam-obj` Stage-2/guards/Env reuse) received structural fixes, plus `R18-HB-06` reclaimed 38 non-test LOC inside `glam-kernel` (`4,988 -> 4,950 <= 4,990`).

| ID | Pass | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R18-HB-01 / HA-04** | HB, HA | **High** | `glam-kernel/src/check.rs` | `Env::replace_inductive_group` missed `self.decls` dependents (deriving `true = false`) and opaque-global refs; `mentions_target` missed `Term::Ctor` -> scan `self.decls` & match `Term::Ctor` | **FIXED** | `f37f986` (`de943af`) |
| **R18-HB-05 / HA-05** | HB, HA | **Medium** | `glam-kernel/src/check.rs` | `Term::Lam` omitted `R17-S1-02` `Prop`-sorted `Pi(One, non-Prop, Prop)` check in `Zero` mode (`infer_with_locals`), diverging from `Typing.lean` -> unified `ensure_pi_prop_mult` | **FIXED** | `f37f986` (`de943af`) |
| **R18-HB-06** | HB *(Low)* | **Low** | `glam-kernel/src/{check,term}.rs` | TCB minimization: factored `for_used_ctx_entries`, `def_eq_eta_by_type`, `ensure_pi_prop_mult`; deleted redundant `(Lam, other)` eta arm & unused `Term::sort`/`Term::layer` (`kernel_loc` `4,988 -> 4,950`) | **FIXED** | `f37f986` (`de943af`) |
| **R18-HA-01 / HB-02 / HC-05** | HA, HB, HC | **High** | `glam-eval/src/eval.rs` | `eval_inner(Term::Match)` short-circuited `Sort`-returning `Match` to flagless `Value::Erased`, and `apply_callable_to_slot(Term::If)` used static `erased_slot_for_term` -> strict-`Prop` short-circuit & dynamic `eval_dynamic_type_flags` | **FIXED** | `c61a7cb` (`83a3772`) |
| **R18-HA-02 / HB-03** | HA, HB | **High** | `glam-eval/src/eval.rs` | `Pi(..., Sort)` type-returning functions (`A -> Type u`) were erased in `Let`/`Lam`/HO `App`/`Global`/`If`-callable/`is_function_global` -> preserve `EnvSlot::SecondClass` via `is_runnable_type_fn_ty`/`is_runnable_type_fn_term` | **FIXED** | `c61a7cb` (`83a3772`) |
| **R18-HA-06** | HA | **Medium** | `glam-eval/src/eval.rs` | Dependent `Term::Pair` ignored `v1`'s runtime `ErasedMeta`; `eval_dynamic_type_flags`/`eval_slot_depth`/`eval_inner(Global)` skipped `Sort::Comp` and dynamic `Sort`-typed globals -> `pair_snd_erased_by_v1` & concrete `Sort`-slot execution | **FIXED** | `c61a7cb` (`83a3772`) |
| **R18-HC-01** | HC | **High** | `glam-obj/src/infer.rs` | `O(N^3)` Stage-2 schema fixpoint DoS (per-SCC `build_synth_env` rebuilds, `stage2_ops` bypass, unmemoized `O(M * K)` `partition_inductives_by_scc`) -> batched per-round rebuild with full `registered_meta` sync, metered `stage2_ops`, and `O(M + K)` Tarjan memoization | **FIXED** | `f1dfec7` (`7ccbf33`) |
| **R18-HA-03** | HA | **High** | `glam-obj/src/resolve.rs` | Asymmetric `extra_guarded_contracts` retention across `Abstract`/`Default`/`Introduce`/`Override` caused C3 order-dependence & silent guarded contract changes -> symmetric `!cl.bundle_guards.is_empty() \|\| !contract_bundle_guards.is_empty()` | **FIXED** | `f1dfec7` (`7ccbf33`) |
| **R18-HC-04** | HC | **Medium** | `glam-obj/src/{cache,infer}.rs` | Unconditional full-`Env` cloning in `check_resolved` (`Abstract`) and `synthesize_object_implicits` Stage 0/1 & Pass 1/2 -> borrow `&schema_env` / `&mut base_env` when `impl_deps.is_empty() && !uses_prior` | **FIXED** | `f1dfec7` (`7ccbf33`) |
| **R18-HC-02** | HC | **High** | `glam-verify/src/lean_export.rs` | `O(2^N)` slot-DAG blowup & false skipping in `effective_lean_universe_after_apps` / `check_no_promoted_universe_clash` -> cross-slot `slot_effective_universe[(slot, applied)]` + intra-slot `after_apps_memo` + promoted-arg-safe `head_effective_universe_fast` | **FIXED** | `49ddfa0` (`8c49e28`) |
| **R18-HC-03** | HC | **High** | `glam-db/src/vcs.rs`, `glam-cli/src/http_client.rs` | Witness-auth bypass via `GoalHash`-only cache lookup in `filter_verified_witnesses` and `glam pull` -> verify exact `(backend, witness_trace)` match against `VerifiedLocally` cert or run live local verifier | **FIXED** | `49ddfa0` (`8c49e28`) |
| **R18-HB-04** | HB | **High** | `glam-obj/src/{envelope,lib}.rs`, `glam-db/src/vcs.rs` | Duplicated `collect_delta_static_spec_refs` omitted `delta.remove_parents` (bundle/pull bypass + `put_spec_tree` CAS corruption) -> single-source `glam_obj::{collect_spec_refs, collect_delta_refs}` | **FIXED** | `49ddfa0` (`8c49e28`) |

---

### Round 19 Vertical Audit Ledger (`872e6b1` — 20 Actionable: 0 Critical, 12 High, 8 Medium + 3 Low — ALL 20/20 + 3/3 LOW FIXED)

Vertical slices `S1`–`S5` were audited against `872e6b1`. **Zero Critical findings for two consecutive rounds (R18 and R19)**; `glam-hash`, `formal/lean/`, `glam-solver`, and 7/8 modules of `glam-verify` (`lrat`, `bitblast`, `vc`, `vc_sexpr`, `vc_value`, `hoare`, `mutate`, `search`) recorded **0** findings. Two `>= 3` root-cause clusters (`glam-obj` Stage-2/guard/alias/builtin synthesis and `glam-eval` dynamic `Sort`/polymorphic `Sort` erasure) received unified structural fixes across 5 feature branches (`R19-A` through `R19-E`), verified at `41eeb85` with `209/209` fast tests (`24.78s <= 30.0s`), `11/11` stress tests, `9/9` guardrails (`kernel_loc = 4,956 <= 4,990`), and live Lean 4.37.1 verification of `audit_r19_s4.lean`.

| ID | Slice | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R19-S1-01** | S1 | **High** | `glam-kernel/src/check.rs` | `Env::register_inductive_group` computed `d.is_recursive` AFTER `check_params` and the fixpoint loop, allowing non-positive/unstratified inductive checks to see stale `false` -> hoisted `reach` & `is_recursive` before `check_params` | **FIXED** | `ae85e2b` (`0a4d769`) |
| **R19-S1-02** | S1 | **Medium** | `glam-kernel/src/check.rs` | `Term::Lam` skipped `check_mult` when `s1.is_prop() && exp == Usage::One`, diverging from `Term::Let` and `Typing.lean` -> unconditional `check_mult` | **FIXED** | `ae85e2b` (`0a4d769`) |
| **R19-S1-03** | S1 | **Medium** | `glam-kernel/src/check.rs` | `Env::replace_inductive_group` lacked `DepthGuard::enter()` entry protection -> added `DepthGuard` + empty-group early return | **FIXED** | `ae85e2b` (`0a4d769`) |
| **R19-S1-04** | S1 *(Low)* | **Low** | `glam-kernel/src/term.rs` | `same_shallow` compared raw unnormalized `IntVal(k, v)` payloads -> normalized via `k.normalize(*v)` | **FIXED** | `ae85e2b` (`0a4d769`) |
| **R19-S2-01** | S2 | **High** | `glam-obj/src/infer.rs` | R18-C Stage-2 `need_env_rebuild` deferral left 0-ctor placeholders for downstream SCCs and missed `(0, UNR)` ctor transitions -> `stale_schemas` transitive propagation + mid-round flush + `ctors.len()` in `registered_meta` + `stage2_needed_decls` filter | **FIXED** | `e78e9aa` (`7c15a68`) |
| **R19-S2-02** | S2 | **High** | `glam-obj/src/resolve.rs` | Blind `.clear()` of `extra_guarded_contracts`/`contract_deps` on `Replace`/`Remove` bypassed incomparable `Abstract` sibling `BundleGuard` firewalls in one C3 order -> owner-tagged `contract_source`, `extra_guarded_contracts`, and `contract_deps` retaining unsuperseded entries | **FIXED** | `e78e9aa` (`7c15a68`) |
| **R19-S2-03** | S2 | **High** | `glam-obj/src/infer.rs` | Stage-1/2 early-alias trial synthesis baked `Val(0, UNR)` on unresolved `Abstract`/`uses_prior` and dropped `extra_globals` from `layer.deps` -> `alias_non_schema_deps_ready` pre-check, `@prior` binding, `strict_record_sort: true`, and `layer.deps` recording | **FIXED** | `e78e9aa` (`7c15a68`) |
| **R19-S2-04** | S2 | **Medium** | `glam-obj/src/{cache,infer}.rs` | Missing `insert_used_proof_builtins` on opaque `ReadDep::Interface` contracts (`cache.rs:637,764,772`), `build_synth_env`, `insert_pending_impl_paths`, and `cloned_env` promotions | **FIXED** | `e78e9aa` (`7c15a68`) |
| **R19-S3-01** | S3 | **High** | `glam-eval/src/eval.rs` | `eval_inner(Term::Sort(_))` dropped `erased_type_val` for `Sort::Val`/`Comp`/`Borrow` -> emit `erased_with_flags(false, true, is_borrow)` | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-02** | S3 | **High** | `glam-eval/src/eval.rs` | Polymorphic `Sort` vars (`~S : Type 1`) broke `is_runnable_type_fn_ty`, `eval_dynamic_type_flags`, and `project_arg_for_param_ty` -> `(scope, env)`-aware `is_runnable_type_fn_ty_in_scope`, `is_non_prop_sort_var`, and preserving `lam_scope` flags | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-03** | S3 | **High** | `glam-eval/src/eval.rs` | `is_runnable_type_fn_term_depth` defaulted `None` to `true` on dynamic `Lam` bodies (`FirstClassFunctionEscaped` on pure `Prop` proofs) -> positive check + preserve `PendingArg::Slot` `ty_hint` | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-04** | S3 | **High** | `glam-eval/src/eval.rs` | `eval_lazy_val` wiped captured `Value::Array`/`Blob`/`Dir` used inside dynamic `Sort` `Let`/`Match` -> retain `Array`/`Blob`/`Dir` in `syntactic_free_vars` match | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-05** | S3 | **High** | `glam-eval/src/eval.rs` | `invoke_sc_slots` stripped `prop_family`/`erased_type_val`/`borrow_type_val` on erased second-class callables -> return `erased_with_flags(*prop_family, *prop_family, *borrow_type_val)` | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-06** | S3 (+Low) | **High** | `glam-eval/src/eval.rs` | Unmetered deep `Term::clone()` of ctor field types in `eval_inner(Term::Ctor)` + unmetered arm scan in `match_erased_short_circuit` -> `Option<Cow<'_, Term>>` borrow + 1 step per 16 arms | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S3-07** | S3 | **Medium** | `glam-eval/src/eval.rs` | Direct dynamic type annotations (`dyn_ty`, `(choose_ty ($f ()))`) and `Borrow` on `If` with `:abstract` cond broke erasure parity -> `type_is_erased_runtime` + type-constructor hints in `infer_erasure_type_hint_ref` & `is_erased_proof_term_in_scope` | **FIXED** | `7df8d11` (`1b55b68`) |
| **R19-S4-01** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | `term_may_supply_promoted_type` treated value slots as promoted & polymorphic `App` spines bypassed `after_apps_memo` -> scalar/arity-aware check, `app_spine_has_safe_slot_head` memo delegation, and iterative `App`/`Lam` peeling | **FIXED** | `b8e6b9f` (`e503fa0`) |
| **R19-S4-02** | S4 | **Medium** | `glam-verify/src/lean_export.rs` | `O(2^N)` blowup in `is_lean_prop_valued_type_inner` on non-`Prop` `Comp(0)` DAGs -> `FastPropArity::KnownNonProp` + `Term::If` short-circuit (`audit_r19_s4.lean` verified live with Lean 4.37.1) | **FIXED** | `b8e6b9f` (`e503fa0`) |
| **R19-S5-01** | S5 | **High** | `glam-db/src/vcs.rs` | `commit_delta_on_ref_expect_base` skipped validating `delta` static `SpecHash` refs (`remove_parents`) and `put_spec_tree` skipped missing child refs -> upfront `validate_spec_closure` + fail-closed `put_spec_tree` | **FIXED** | `679a2dc` (`5bf64ad`) |
| **R19-S5-02** | S5 | **High** | `glam-db/src/vcs.rs` | `land_draft` squashed multi-commit `draft_deltas` via `merge_deltas`, breaking `CommitNode.delta <-> root_spec` provenance on `wip/feat -> wip/staging -> head` -> `put_rebased_commit_chain` 1-to-1 linear chain | **FIXED** | `679a2dc` (`5bf64ad`) |
| **R19-S5-03** | S5 | **Medium** | `glam-db/src/bundle.rs` | `VerifyEager` bundle import skipped already-local `NodeKind::Witness` envelopes referenced by imported commits or `0x02` `RefHint`s -> walk & authenticate reachable local witnesses by exact `(backend, witness_trace)` | **FIXED** | `679a2dc` (`5bf64ad`) |
| **R19-S5-04** | S5 | **Medium** | `glam-db/src/{bundle,vcs,backend}.rs` | `O(R * \|parents + witnesses\|)` & `O(R)` fsync amplification DoS on wide-parent / multi-`RefHint` bundles -> `verified_commits` memo, deduplicated `validate_staged_commit_refs`, memoized `resolve_commit`, batched `replace_discovery_records_batch`, and prepared SQL statements | **FIXED** | `679a2dc` (`5bf64ad`), `41eeb85` (`5314000`) |
| **R19-S5-05** | S5 *(Low)* | **Low** | `glam-cli/src/layers.rs` | `compose_layers` & `resolve_user_config_readonly` applied `add_parents` before `remove_parents` and skipped `add_parents` with `replace_parents` -> unified `apply_delta_parents` matching `vcs.rs` | **FIXED** | `679a2dc` (`5bf64ad`) |

---

### Round 20 Horizontal Audit Ledger (`d3b9e32` — 13 Unique Actionable: 0 Critical, 8 High, 5 Medium + 2 Low — ALL 13/13 + 2/2 LOW FIXED)

Horizontal passes (`HA`: AST & Representation Boundaries, `HB`: Invariant Duplication & TCB Minimization, `HC`: End-to-End Threat & Cost Flows) audited commit `d3b9e32`. **Zero Critical findings for three consecutive rounds (R18, R19, R20)**, with **0 Critical / 0 High / 0 Medium** in **`glam-kernel`**, **`formal/lean/`**, **`glam-hash`**, **`glam-solver`**, **`glam-cli`**, and 7/8 modules of **`glam-verify`**. All 13 actionable + 2 Low findings (plus 2 bonus catches uncovered during RTG/live-Lean verification) were closed across 5 feature branches (`R20-A` through `R20-E`) and verified at `5f5955f` with `./scripts/check.sh --all-stress` (`213/213` fast tests in `23.67s <= 30.0s`, `11/11` stress, `9/9` guardrails, `kernel_loc = 4,949 <= 4,990`) and live host Lean 4.37.1 (`audit_r20_d.lean` exit 0).

| ID | Pass | Severity | Location | Summary | Status | Fix Commit |
|---|---|---|---|---|---|---|
| **R20-HB-06** | HB *(Low)* | **Low** | `glam-kernel/src/check.rs` | TCB minimization: removed redundant `mentions_target`/`whnf` scan & `DepthGuard` in `Env::replace_inductive_group` (`kernel_loc` `4,956 -> 4,949`) | **FIXED** | `68bb7d6` (`f11d2dd`) |
| **R20-HB-01 / HA-01** | HB, HA | **High** | `glam-obj/src/resolve.rs` | C3-order-dependent `BundleGuard` firewall / virtualized `OverrideContractMismatch` bypass & dropped `contract_deps` when incomparable `Abstract`/`Default(Some)` survived alongside `Remove` or unguarded sibling -> unconditionally retain owner-tagged guarded/unguarded contracts across `Abstract`/`Default`/`Introduce`/`Override` | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HC-04** | HC | **Medium** | `glam-obj/src/infer.rs` | Stage-2 mid-round `stale_schemas` rebuild caused `O(N^2)` work and false `ReductionFuelExhausted` at ~46 valid schemas -> incremental `O(N)` staging (`unregistered_schemas` + `deferred_remaining` + `skip_inductive_bodies` in `build_synth_env`) | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HB-04** | HB | **Medium** | `glam-obj/src/infer.rs` | Four diverging copies of `:alias` layer synthesis broke non-alias `ReadDep::Impl` readiness, lower-layer `PriorImpl` deps, and synthesis order -> unified Kahn `ordered_paths` over all term slots + shared `try_synth_early_alias` across Stage 1/2 & Pass 1 | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HB-05 / HA-02** | HB, HA | **Medium** | `glam-obj/src/{infer,cache}.rs` | Stage-2 `stage2_needed_decls` and `insert_pending_impl_paths` omitted globals & opaque `ReadDep::Interface` deps of unfolded non-alias slots (plus bonus catch: schema explicit/alias `impl_deps` missing in `infer.rs` & `cache.rs` `reg_env`/`data_digest`) -> full `impl_reached` closure + `schema_used_aliases` propagation | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HA-03** | HA | **Medium** | `glam-obj/src/resolve.rs` | `build_mode_env`, `build_trait_infos`, and `synth_term_for_mode` omitted `insert_used_proof_builtins`, misclassifying unrestricted proof-bearing slots/traits -> inject used proof builtins in all 3 mode-env builders | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HA-L1 / HB-07a** | HA, HB *(Low)* | **Low** | `glam-obj/src/ast.rs` | `ObjTerm::same_shallow` compared unnormalized `IntVal` payloads -> compare `k1.normalize(*v1) == k2.normalize(*v2)` | **FIXED** | `6238c00` (`2d98d36`) |
| **R20-HA-04 / HC-02a** | HA, HC | **High** | `glam-eval/src/{value,eval}.rs` | `is_non_prop_sort_var` conflated `Sort::Prop` with `Sort::Val`/`Comp`/`Borrow` -> 4th bit `ENV_FLAG_NON_PROP_SORT = 8` (`non_prop_sort_val`) propagated across `ErasedMeta`, `EnvSlot`, `ErasureScope`, `reconstruct_lazy_slots`, `eval_dynamic_type_flags`, and bijective `eval_lazy_val` `canon_expr` | **FIXED** | `cad23e6` (`622d24b`) |
| **R20-HA-05 / HC-02b** | HA, HC | **High** | `glam-eval/src/eval.rs` | `infer_erasure_type_hint_ref` omitted `Pi`/`Sigma` and mis-sorted `ArrayTy`/`LazyTy`, and `eval_inner(Term::Pi)` / `is_erased_or_prop_type_in_scope(Term::Pi)` drifted -> complete hints + 0-step ground fast path in `is_runnable_type_fn_ty_in_scope` | **FIXED** | `cad23e6` (`622d24b`) |
| **R20-HB-03** | HB | **High** | `glam-eval/src/eval.rs` | Incomplete rollout of `type_is_erased_runtime` across `eval_app_spine_to_slot`, `eval_slot_depth`, `eval_global_layer`, `eval_to_slot(Global)`, and 3 duplicated `Term::Borrow` sites -> full rollout with dynamic-type fast paths + unified `#[inline(never)] eval_borrow_slots` | **FIXED** | `cad23e6` (`622d24b`) |
| **R20-HA-L2 / HB-07b** | HA, HB *(Low)* | **Low** | `glam-eval/src/eval.rs` | `eval_env_val_inner` returned unnormalized `Value::Int(*k, *v)` -> normalize via `k.normalize(*v)` | **FIXED** | `cad23e6` (`622d24b`) |
| **R20-HA-06** | HA | **High** | `glam-verify/src/lean_export.rs` | `is_universe_poly_builtin_app` exempted value args (`x`, `y`, `p`, `v`) of `EqSubst`/`EqSubstProp` from promoted-universe checks & dropped arg-5 universe propagation -> arg-index-aware `is_universe_poly_builtin_arg`, `eq_subst_transported_val_arg`, and generalized non-`Sort` level-0/`Prop` check in `term_may_supply_promoted_type` | **FIXED** | `ddfc58a` (`472de30`) |
| **R20-HC-03** | HC | **High** | `glam-verify/src/lean_export.rs` | Exponential `O(2^N)` DAG blowup in `is_lean_prop_valued_type_inner` (`App`) & `head_effective_universe_fast` memo missing `SameIf` max (plus bonus live-Lean catch: unparenthesized `Type {u}` in `emit_sort`) -> bounded `Digest`-keyed `prop_valued_app_memo`, `.max(infer_u)` in `App`, and parenthesized `(Type {u})` (verified live with Lean 4.37.1) | **FIXED** | `ddfc58a` (`472de30`) |
| **R20-HC-01** | HC | **High** | `glam-db/src/{vcs,backend}.rs` | Multi-RefHint + uncapped `META.doc.tags` CPU/RAM/disk amplification bomb in `import_bundle` / `build_discovery_records` -> memoize discovery per unique `commit_h`, borrow `&[DiscoveryRecord]` slices in `replace_discovery_records_batch` (zero per-ref cloning), UTF-8-safe 512 B field truncation, `MAX_DISCOVERY_EVAL_CALLS = 128`, and `MAX_IMPORT_DISCOVERY_ROWS = 20_000` | **FIXED** | `5f5955f` (`4baf6a6`) |
| **R20-HB-02** | HB | **High** | `glam-db/src/vcs.rs` | Multi-commit draft Fast-Forward in `land_draft` checked `filter_verified_witnesses` only on tip commit, allowing a follow-up commit to smuggle forged witnesses on intermediate commits -> collect deduplicated witnesses across all commits in `collect_draft_chain` and authenticate full chain | **FIXED** | `5f5955f` (`4baf6a6`) |
| **R20-HC-05** | HC | **Medium** | `glam-db/src/vcs.rs` | `O(D^2)` SQLite hydration & pre-validation orphan `SpecNode` writes in `land_draft` / `apply_delta_to_spec` -> unified pure in-memory `apply_delta_in_store`, in-memory `check_store_spec` & `verify_resolved_hoare`, and single atomic `put_rebased_specs_and_commit_chain` only after Tier 1/2 succeeds (`0` orphan `SpecNode`s on failed Tier-2 QTT/Hoare) | **FIXED** | `5f5955f` (`4baf6a6`) |

---

## 12. Pre-Phase-5 Certification Scorecard

Before retiring this review and opening Phase 5 implementation branches, every row below records concrete, reproducible evidence:

| Gate | Pass Criterion | Measured Result (`5f5955f`) | Status |
|---|---|---|---|
| **G1. Reachability & CLI/HTTP Honesty** | Zero unexamined dead passes; 100% CLI flags & HTTP routes verified with error paths | All 8 crates audited; single-source `CliCommand` table + `R3-S5-L5`/`R3-S5-L6` fixed (`fb4562c`); `glam-cli` 0 C/H/M in R20 | `[x]` |
| **G2. Multi-Pass Line-by-Line & Horizontal Review** | Alternating Vertical + Horizontal passes converged at 0 open `Critical`/`High`/`Medium` confirmed bugs | R1–R14 (`452/452`), H1–H4 (`27/27`), R15 (`29/29`), R16 (`22/22`), R17 (`22/22`), R18 (`11/11`, `0C`), R19 (`20/20`, `0C`), R20 (`13/13`, `0C`) ALL closed; **paused at R20 per user instruction** (`glam-kernel`, `formal/lean/`, `glam-hash`, `glam-solver`, `glam-cli` all at 0 C/H/M in R20) | `[~]` |
| **G3. Lexer/Parser/Roundtrip & Cache Torture** | 100% AST roundtrip parity; 0 cache-poisoning or false-invalidation bugs | Track 3 + Typed `GlobalKey`/`ObjTerm` + R1–R20 cache/hash/guard hardening (`5f5955f`) 100% green | `[x]` |
| **G4. Adversarial `glam-kernel` Soundness & Lean 4 Metatheory** | All 7 adversarial attack classes rejected; kernel simplified & formalized | A1–A3a + R15–R20 soundness & TCB trim (`4,949 <= 4,990` LOC, 0 C/H/M in R20); Lean 4.37.1 `GlamKernel` (`17/17` Lake jobs, `22/22` theorems, 0 `sorryAx`, 0 custom axioms) + live `lean_export` (`20/20` `.lean` files including `audit_r20_d.lean`) GREEN | `[x]` |
| **G5. 3-Way Numerics & LRAT/SMT Integrity** | `whnf == eval == bitblast` across all 8 int widths; 0 forged LRAT accepted; `z3`/`cvc5` 100% agreement | Track 5 + R1–R20 `S4`/`HC` + live `z3`/`cvc5` differential (`stress_test_external_smt_differential_z3_and_cvc5`, `4.68s`) 100% green | `[x]` |
| **G6. Fuzzing & Structured Differential** | 0 crashes/hangs across 5 wire/parser fuzzers; 0 differential mismatches | Track 6 fuzzers green (`5f5955f`) | `[x]` |
| **G7. Bottom-Up Binary & Disasm Audit** | `readelf` + independent disasm + real execution clean on `x86-64` & `RV64I` (`1T == 4T`) | Track 7 suite green (`qemu-riscv64` + `objdump` + `readelf` verified) + `R6-S3-L4` reach check | `[x]` |
| **G8. Concentric Scaling & Profiling** | Rings 0–4 `1x->8x <= 9.5x` (+ working `O(n^2)` negative control); `1T == 4T` determinism | Track 8 + doubling ratios (`2.238x`, `2.202x`, `1.956x <= 2.6x`) + `1T == 4T` determinism green | `[x]` |
| **G9. Stdlib, Hygiene & Full Gate** | All 15 `stdlib/*.glam` audited; `#![forbid(unsafe_code)]`; `./scripts/check.sh --all-stress` green | `213/213` fast (`23.67s <= 30.0s`), `11/11` stress (`14.84s`), `9/9` guardrails GREEN (`5f5955f`) | `[x]` |
