# `glam` Phase 4 — Verification Architecture, Local Certificate Checking & Program Search

This document specifies the Phase 4 verification stack and deterministic parallel search combinators for `glam`.

---

## 1. Core Architectural Principle: Discovery vs. Checking

In `glam`, **proof discovery is untrusted** and **proof checking is minimal, local, and deterministic**:

- **Discovery** (CDCL SAT search, SMT solvers, backtracking/parallel heuristics) may be large, heuristic, or non-deterministic. It is never part of the Trusted Computing Base (TCB) for `VerifiedLocally` facts.
- **Checking** runs inside zero-dependency `#![forbid(unsafe_code)]` Rust in `glam-verify`, takes linear time in the certificate size, and produces a content-addressed `NodeKind::Witness` verifiable on bundle import **without invoking any external solver**.

---

## 2. Three-Tier `QF_ABV` Verification Stack

Every `VerificationCondition` (64-bit bitvectors + functional memory arrays + alignment + signed/unsigned comparisons) passes through a clean 3-tier pipeline:

### Tier 1 — Algebraic & McCarthy Simplifier (`glam-verify`, `< 0.1 ms`, `VerifiedLocally`)
- Fast ring canonicalization in `Z / 2^64 Z`, constant-offset McCarthy read-over-write (`select(store(m, a, v), b)`), and power-of-two alignment preservation.
- Discharges simple ABI/frame invariants with zero SAT/SMT overhead.

### Tier 2 — Canonical `QF_ABV` Bit-Blaster + LRAT Certificate Checking (`VerifiedLocally`)
- **TCB inside `glam-verify` (zero third-party deps, `#![forbid(unsafe_code)]`)**:
  1. **Exact Array Ackermannization**: Eliminates `SymMem::Store` via `ite(a == b, v, select(m, b))` and adds congruence axioms `(a_i == a_j) => (select(m, a_i) == select(m, a_j))` over remaining `Init` array reads.
  2. **Deterministic Tseitin Bit-Blasting**: Lowers every 64-bit operator (`add`, `sub`, `and`, `or`, `xor`, `shl`, `lshr`, `ashr`, `mul` by constant or bounded widths, `eq`, `ne`, `ult`, `ule`, `slt`, `sle`, `aligned`, boolean connectives) into a canonical DIMACS CNF formula (`CnfFormula`) plus a symbol-to-bit-vector variable map.
  3. **Linear-Time LRAT Proof Checker (`lrat.rs`, ~485 non-test LOC)**: Verifies step-by-step RUP (Reverse Unit Propagation) and RAT (Resolution Asymmetric Tautology) clause additions and deletions using explicit clause-ID hints until the empty clause `⊥` is derived.
- **Untrusted SAT Discovery inside `glam-solver` (isolated crate, matching `rusqlite` in `glam-db`)**:
  - Uses `rustsat-cadical` (CaDiCaL >= 2.0 with native online LRAT proof emission and backward RUP dead-clause trimming).
  - On **`UNSAT`**: CaDiCaL emits an LRAT proof, which `glam-verify::verify_lrat` validates **before** `glam` accepts the VC as `VerifiedLocally`! The LRAT proof is serialized into the `NodeKind::Witness` envelope so `glam import` / `glam verify` can re-check it locally in microseconds without re-solving.
  - On **`SAT`**: Reads back the 64-bit variable assignment from the SAT model and formats an exact **concrete counterexample** (e.g. `len = 0xffffffffffffffff`, `lo = 0x8000000000000000`) in diagnostics!

### Tier 3 — External SMT Subprocess Escalation & Differential Oracle (`z3` / `cvc5`)
- Zero-dependency SMT-LIB2 subprocess adapter in `glam-solver` with hard per-VC timeouts and model extraction (`(get-value ...)`).
- Used for:
  1. **Escalation**: VCs exceeding bit-blasting thresholds (e.g., unconstrained `64×64` symbolic multiplication or large array chains). Results without a locally checked certificate are explicitly tagged **`TrustedExternally { solver, version }`** in `cache.sqlite`—never silently upgraded to `VerifiedLocally`.
  2. **Differential Oracle**: Test suites cross-check Tier 2's bit-blaster against `z3` and `cvc5` across randomized and stress-test `QF_ABV` formulas to guard against encoding bugs in the bit-blaster.

---

## 3. Deterministic Parallel Program Search (`ArgMin`)

- `glam-verify::search` provides deterministic fork-join branch-and-bound **`ArgMin`** search over candidate instruction/expression spaces:
  1. **Deterministic tie-breaking**: Candidates are ordered canonically by `(cost, canonical_encoding)` so parallel execution across any thread count returns the exact same winner bit-for-bit.
  2. **Two-stage equivalence filter (CEGIS-style fast reject + proof)**:
     - **Stage A (Fast Reject, nanoseconds)**: Evaluates each candidate on edge-case + pseudorandom 64-bit test vectors (`0`, `1`, `-1`, `INT64_MIN`, `INT64_MAX`, `2^63`, etc.)—eliminating >99.9% of non-equivalent candidates before touching SAT/SMT.
     - **Stage B (Certified Equivalence)**: Only candidates passing Stage A are submitted to the Tier 2 Bit-Blaster + CaDiCaL + LRAT verifier to prove equivalence across **all `2^64` inputs** (or emit a new concrete counterexample that immediately enriches Stage A's test vectors!).
  3. **Verified artifact output**: Winning sequences carry their `GoalHash` + checked LRAT certificate into the emitted `glam` artifact and sidecar PCC bundle.

---

## 4. Non-Toy Verification Stress Tests

To verify that our logic IR, cursor model, solver, and certificate checker handle real systems verification rather than toy equalities:

1. **Wraparound-Safe Binary Wire Protocol (TLV Framing Parser + Typestate)** (`stdlib/tlv_proto.glam`):
   - Proves overflow-safe bounds (`len <= cap - pos`), strict cursor progress (`pos' > pos`), and typestate/linear-obligation discharge across normal and error paths.
   - Mutants catch classic `pos + len <= cap` 64-bit wraparound (`len = 0xffffffffffffffff`), zero-length DoS, and auth-state bypass.
2. **Real Machine-Code Loops & Label Backpatching (`binary_search` & Disjoint `memcpy`)** (`stdlib/loops_rv64i.glam`):
   - Real RV64I loops with PC-relative label backpatching proving `branch_pc + sext(imm) == target_label_pc`, inductive loop invariants, termination variants (`rem' < rem`), overflow-safe midpoint `lo <= lo + ((hi - lo) >> 1) < hi` (catching `(lo + hi) >> 1` with concrete counterexample `lo = 2^63, hi = 2^63 + 2`), and disjoint `[dst, dst+n)` / `[src, src+n)` memory preservation—plus full execution in the RV64I emulator!
3. **Bit-Exact RV64I Instruction Encoder/Decoder Codec Proofs** (`stdlib/rv64_codecs.glam`):
   - Proves `decode_itype(enc_itype(op, rd, rs1, imm)) == (op, rd, rs1, imm)` and `decode_btype(enc_btype(funct3, rs1, rs2, off)) == (funct3, rs1, rs2, off)` for *all* valid registers (`0..32`) and signed immediates (`[-4096, 4094]` even), catching scattered B-type bit-11 bugs that small positive offsets (`+8`) miss.
4. **Verified Superoptimization (`ArgMin` + LRAT Equivalence)**:
   - Synthesizes minimal bit-exact instruction sequences for `branchless_abs`, `align_up_16`, and `mul_by_10` (shift-add multiply by 10), certified by LRAT across all `2^64` inputs.

---

## 5. Independent Lean 4.37.1 Metatheory & Verification Export (`Don't Trust One TCB`)

To avoid relying on a single Rust TCB (`glam-kernel` + `glam-verify`), `glam` maintains two zero-dependency Lean 4.37.1 artifacts (no Mathlib, zero `sorry`, zero custom axioms):

1. **Machine-Checked Core Metatheory (`formal/lean/GlamKernel/`):** Formalizes QTT `{0, 1, ω}`, `ResourceMode` (`:linear`/`:unique`), stratified sorts (`Prop`/`Val`/`Comp`/`Borrow`), parallel reduction + Church-Rosser confluence, stratified subtyping transitivity, type regularity, borrow non-escape, second-class function isolation, speculation `:unique` isolation, `Prop`-`Sigma` no-large-elim, zero-mode Subject Reduction across all 41 rules, and quantitative CBV Subject Reduction with exact linear conservation (`lake -d formal/lean build`).
2. **Independent Verification Export (`glam verify [<ref>] --export-lean <dir>`):** Emits a standalone Lean 4.37.1 bundle (`lean-toolchain`, `HoareVCs.lean`, `ObjectTerms.lean`, `README.md`) checkable directly via `lean HoareVCs.lean` and `lean ObjectTerms.lean`:
   - `HoareVCs.lean` translates every `QF_ABV` `VerificationCondition` (`BitVec 64` + functional `Mem64 := BitVec 64 → BitVec 64`) into Lean theorems discharged by Lean's built-in `rfl`/`grind`/`bv_decide` tactics with `#print axioms` checks.
   - `ObjectTerms.lean` exports the pure erased dependent-type fragment (`:data`, `:struct`, canonical desugared records, `:abstract`, `Term` defs/`Prop` theorems, all 30 `PrimOp`s, and proved `Glam.*` Abelian/exact lemmas) while explicitly documenting the substructurality boundary (QTT/linearity/uniqueness/borrows checked by `glam-kernel` against `formal/lean/GlamKernel/`) and cleanly listing any skipped host staged-runtime slots.

---

## 6. Extension Seam for Phase 5/6 Logics (Parametric `BV<N>`, Algebraic Rings & Grand Challenges)

Our current `QF_ABV` stack hardcodes 64-bit bitvectors solely inside `glam-verify` (`vc.rs`, `bitblast.rs`, `vc_value.rs`), while `stdlib/logic.glam` is already an open extensible `:data` object and `NodeKind::Witness` is versioned—leaving a clean future extension seam (no `glam-kernel` or `glam-db` rework required):
- **Parametric bit-widths (`BV<N>`) & `popcount`**: Extends `Expr` to `(:data Expr ((~w : :U32)) ...)` with width-indexed `Concat`/`Extract`/`Popcount` for 128/256-bit cryptography, ECC/radiation-hardened Hamming-distance bounds, and FHE rings.
- **Algebraic / word-level / ring proof tactics**: Routes wide modular arithmetic (e.g., Curve25519 fields, FHE polynomial rings) that cannot be SAT bit-blasted to algebraic rewrite / Groebner / Lean-checked ring tactics while keeping `<= 64`-bit machine/protocol VCs on our fast local LRAT bit-blaster.
- **Ghost-state & relational extensions on open `State`**: Memory safety (Separation Logic permission maps over `SymMem`), bounded signal/interrupt responsiveness (WCET `cycles_since_poll` ghost counter), hostile multi-bit-flip fault injection (`popcount(fault_mask) <= k`), constant-time taint / 2-state relational non-interference `(State_L, State_R)`, and FHE multiplicative-depth/noise tracking all compose non-invasively via `:extend` + `:with` + `prior`.
