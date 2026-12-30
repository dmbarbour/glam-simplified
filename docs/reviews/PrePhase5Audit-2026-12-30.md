# Pre-Phase-5 Comprehensive Audit Plan

- **Date:** 2026-12-30
- **Status:** Planned (Ready to Execute)
- **Baseline Commit:** `21cfc9a` (`main`, post-Phase 4.5e; `glam-kernel` at `2,496 / 2,500` non-test LOC)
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

*Populate during audit execution. Every candidate finding gets a unique ID (`AUD-001`, ...), severity (`Critical`, `High`, `Medium`, `Low`, `Info`), adjudication status (`CONFIRMED`, `PARTIAL`, `FALSE POSITIVE`), RTG test name, and fix commit.*

| ID | Track | Severity | Location | Summary | Adjudication | RTG Test | Fix Commit |
|---|---|---|---|---|---|---|---|
| *(none yet)* | — | — | — | — | — | — | — |

---

## 12. Pre-Phase-5 Certification Scorecard

Before retiring this review and opening Phase 5 implementation branches, every row below must record concrete, reproducible evidence:

| Gate | Pass Criterion | Measured Result | Status |
|---|---|---|---|
| **G1. Reachability & CLI/HTTP Honesty** | Zero unexamined dead passes; 100% CLI flags & HTTP routes verified with error paths | *Pending* | `[ ]` |
| **G2. Multi-Pass Line-by-Line Review** | All 5 slices reviewed; 0 open `Critical`/`High` confirmed bugs | *Pending* | `[ ]` |
| **G3. Lexer/Parser/Roundtrip & Cache Torture** | 100% AST roundtrip parity; 0 cache-poisoning or false-invalidation bugs | *Pending* | `[ ]` |
| **G4. Adversarial `glam-kernel` Soundness** | All 7 adversarial attack classes rejected; `kernel_loc <= 2,500` | *Pending* | `[ ]` |
| **G5. 3-Way Numerics & LRAT/SMT Integrity** | `whnf == eval == bitblast` across all 8 int widths; 0 forged LRAT accepted; `z3`/`cvc5` 100% agreement | *Pending* | `[ ]` |
| **G6. Fuzzing & Structured Differential** | 0 crashes/hangs across 5 wire/parser fuzzers; 0 differential mismatches | *Pending* | `[ ]` |
| **G7. Bottom-Up Binary & Disasm Audit** | `readelf` + independent disasm + real execution clean on `x86-64` & `RV64I` (`1T == 4T`) | *Pending* | `[ ]` |
| **G8. Concentric Scaling & Profiling** | Rings 0–4 `1x->8x <= 9.5x` (+ working `O(n^2)` negative control); `1T == 4T` determinism | *Pending* | `[ ]` |
| **G9. Stdlib, Hygiene & Full Gate** | All 15 `stdlib/*.glam` audited; `#![forbid(unsafe_code)]`; `./scripts/check.sh --all-stress` green | *Pending* | `[ ]` |
