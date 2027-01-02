# `glam` Data Types, Recursion, Codata & Acceleration Model

This document locks in the core data representation, recursion, and JIT/GPGPU acceleration invariants for Phase 1 and beyond. It explicitly separates **hard-to-change structural invariants** (enforced from day one) from **additive two-way doors** (started lean and expanded with hindsight).

---

## 1. Structural Invariants (Locked In From Day One)

### A. Second-Class Runtime Functions (No Escaping Closures)
- **Allowed:**
  - Second-class functions and open-object methods (`final` / `prior`, e.g., `foo` / `^foo` / `_foo`), including non-escaping higher-order arguments (e.g., `map (:lam ($x : :U64) ...) $xs`, `reduce combine $xs`) and second-class trait/method bundles that statically specialize and inline at every call site.
  - Full dependent `Pi` types and universal proofs at multiplicity **`0` (erased)** inside `glam-kernel` (`∀ x : A, P x` never exists at runtime).
  - First-order defunctionalized data (tagged payloads + object-level `apply` methods) and CAS-backed **`Lazy A`** data thunks.
- **Forbidden:**
  - Storing runtime (`1`/`ω`) functions inside `Flat` structs, `data` fields, or `Array` elements, or returning escaping runtime closures.
- **Payoffs:**
  1. Direct, zero-closure lowering of bulk operations to SIMD CPU JITs and GPGPU kernels.
  2. 100% of runtime values (and `Lazy A` handles) are pure first-order data—universally hashable, serializable, and cacheable in `glam-db`.
  3. Eliminates linear-closure complexity (`Fn`/`FnMut`/`FnOnce`): QTT linearity (`1`) is purely structural on stack arguments and data fields.
  4. Simplifies strict positivity and termination checking in `glam-kernel`.

### B. Unified Two-Tier Memory Model (`IsFlat` + Arena `data`)
One QTT type system governs two cleanly distinguished runtime layouts:
1. **Unboxed / GPU-Native Tier (`IsFlat` erased witness):**
   - Fixed-width scalars (`Bool`, `U8`..`U64`, `I8`..`I64`; future NaN-free `F32`/`F64`).
   - Flat records/structs and non-recursive tagged unions (`enum`) over `Flat` fields (fixed stride, zero pointers).
   - Contiguous length-indexed arrays (`Array n T` where `IsFlat T`) and `Bytes` slices, backed by `ArrayBuf::Flat(FlatSlab)` over a safe `#![forbid(unsafe_code)]` pluggable `BytesCodec` boundary (`FlatCodec::Canonical(Arc<FlatLayout>)` packed little-endian default + `FlatCodec::Custom(Arc<dyn BytesCodec>)`). Covers `Erased` (`Fin`/`Range` pairs at 8 B/elem), `Unit`, `Bool`, all 8 `IntKind`s, `Pair`, single- & multi-constructor flat `Data` (covering all desugared `:Record`/`:struct`s at `tag_bytes = 0` and enums at `tag_bytes = 1|2` with zero-padded tail bytes), and bounded nested `FixedArray` (`depth <= 8`, `logical_nodes <= 64`, preserving `Arc` DAG sharing), with `0` symbolic arena nodes, atomic `set_in_place`, zero-alloc representation-independent `AUD-067` hashing, and direct byte-slab `array_u32_to_bytes_le` slicing (see [`docs/plans/FlatSlabArrayBuf-2026-12-30.md`](plans/FlatSlabArrayBuf-2026-12-30.md)).
   - GPU/JIT kernels simply require `(~pf : (:IsFlat ~T))` on boundary types and forbid heap allocation inside kernel bodies.
2. **Symbolic / Recursive Tier (Conventional `data` ADTs):**
   - User-defined inductive datatypes (`Option`, `Either`, `List`, `SymExpr`, `Pred`, `Dir`, ASTs) with strict positivity and pattern matching.
   - **Bounded memory without GC or fine-grained RC (three-part discipline):**
     - **Unique (`:unique`) flat slabs & builders (`MutArray`, `MutBytes`, `LinearBuilder`):** Single contiguous allocation with `O(1)` in-place mutation, deterministic RAII `drop`, `O(1)` zero-copy `freeze` into immutable `ω` handles, and structural second-class read-only borrows (`BorrowTy`, `&u`, forbidding intermediate edits during the borrow with zero `'a` lifetime annotations) enabling zero-copy observation inside `:try-alt` / `:speculate` and `par_*` / `ArgMin` without hidden COW/RC.
     - **Scoped hierarchical bump arenas for `ω` symbolic `data`:** Opened per slot evaluation, `Lazy` force, or sub-scope. Because there are no escaping closures or cyclic pointers, only the live first-order return value evacuates into the parent arena (skipping flat slabs and CAS-interned blobs), resetting the child arena in `O(1)`.
     - **Ping-pong loop arenas & `O(1)` backtrack rewind:** `for_range` / `iterate_until` alternate two arenas (reading `state_k` from Arena A, allocating into Arena B, resetting Arena A each step) to strictly bound RAM to `O(live_state)` across arbitrarily long loops. Every `:alt` choice point saves a bump-arena mark so `:fail` reclaims the entire failed branch in `O(1)`.

### C. Zero-Cost `0`-Erased Refinements (Ranged Integers & Units of Measure)
- **Ranged Integers (`Range(lo, hi)`, `Fin n`):** `($val : Scalar) ⊗ (~pf : lo <= $val && $val <= hi)`. Erases bit-for-bit to the tightest unboxed integer register with zero runtime bounds checks (e.g., `I32[-2048..2047]` for RV64I `imm12`, `U8[0..31]` for register indices, `Fin n` for array indexing; validated in [`stdlib/ranged_int_stress.glam`](../stdlib/ranged_int_stress.glam)).
- **Units of Measure (`Qty Scalar Dim`):** `0`-erased abelian dimension exponents (`Byte`, `Word`, `Cycle`, `Insn`) erasing bit-for-bit to bare registers (validated in [`stdlib/units_stress.glam`](../stdlib/units_stress.glam)).
- **Ergonomic Proof Discharge:** Concrete scalar arithmetic reduces in `O(1)` inside `glam-kernel::whnf`; symbolic modular integer identities discharge directly in `glam-kernel::def_eq` via exact `(ℤ / 2^w ℤ, +, -, 0)` Abelian-group normalization, while `glam-obj` synthesizes erased implicit arguments (`:_`, `(:auto ...)`, omitted `:ctor` type-args, `:refl`, and `:flat-proof`) and unfolds `:alias` type synonyms automatically (avoiding Peano `Nat` transport hell).

### D. Operational Data Refinement (`Refines Rep Spec`) — Unifying AoS <-> SoA, Bit-Packing & Accelerated Reps
Rather than relying solely on coarse full-container `decode (encode x) == x` codecs, accelerated representations are modeled as **extensible open objects** (generalizing into composable view-based data access) carrying:
- An **erased (`0`) abstraction function** `~abs : Rep -> Spec` (plus optional erased invariant `~inv : Rep -> :Prop`).
- **Representation-level observations and updates**, each backed by a `0`-erased commuting proof:
  - **SoA (`{ op: Array n U8, rd: Array n Reg5, imm: Array n SInt12 }` refining `Array n Insn`):** item-level `get_item`/`set_item` (`get_item rep i == (abs rep)[i]`) *and* coalesced column-level `get_col`/`map_col` ops with zero full-array conversion (validated across AoS, SoA, and bit-packed views in [`stdlib/refines_view_stress.glam`](../stdlib/refines_view_stress.glam)).
  - **Bit-packed machine words (`U32` refining `ITypeRec`):** field getters/setters proved against `abs` (validated in [`stdlib/rv64_codecs.glam`](../stdlib/rv64_codecs.glam) and [`stdlib/refines_view_stress.glam`](../stdlib/refines_view_stress.glam)).
  - **Non-bijective structures (`BlobRope`, finger-tree ropes, hash maps, bitsets):** `abs (op r1 r2) == spec_op (abs r1) (abs r2)` even when multiple internal trees represent the same logical value (validated with verified `O(log N)` lazy slicing in [`stdlib/blob_rope_stress.glam`](../stdlib/blob_rope_stress.glam)).
- Bijective `Codec A B` (`encode`/`decode`/roundtrip) is simply the special case where `abs = decode`.
- Downstream users can `extend` any representation object with new fused GPU/SIMD column operations simply by supplying their `0`-erased correspondence proof.

### E. Future Floating-Point Policy (Deferred Past Phase 1)
- Phase 1 is **integer/bitvector-only** (target float constants are `U32`/`U64` bit patterns).
- When `F32`/`F64` are added later, they will be **NaN-free** (ruling out `NaN` via `0`-erased preconditions or out-of-band `Option` / SoA validity bitmasks `(Array n F32, BitArray n)`), compiled under strict IEEE-754 RNE (`DenormPreserve`, no implicit FMA contraction), with transcendentals implemented in pure `glam` libraries—guaranteeing total ordering (`Eq`/`Ord`/`ArgMin`) and cross-ISA bit-exact reproducibility without runtime NaN-canonicalization branches.

### F. Type-First Total Integer Arithmetic & Overflow Discipline (No Trapping Divergence)
- To eliminate silent wraparound surprises *without* introducing trapping partiality (`⊥`, which undermines kernel totality and proofs), built-in scalar operations follow strict type-first namespace naming (`:<t>.*`, `:<from>.cast.<to>`, `:bool.*`, `:str.*`, `:bytes.*`) with **no bare ambiguous `:u64.add` or `:u64.div`** and explicit total overflow modes across all 8 integer widths (`u8`..`u64`, `i8`..`i64`):
  - **Explicit modular wrapping**: `:<t>.add.wrap`, `:<t>.sub.wrap`, `:<t>.mul.wrap` (deliberate bitvector wraparound for hardware ALU modeling, offsets, hashes, and Abelian exponent algebras).
  - **Exactness predicates & proof-guarded exact ops (zero runtime cost, GPU/JIT-native)**: `:<t>.{add,sub,mul,div,rem}.ok -> :Bool` and `:<t>.{add,sub,mul,div,rem}.exact` taking an erased `~pf : (:Eq :Bool (:<t>.<op>.ok $a $b) :true)` witness (`Usage::Zero`, skipped completely by `glam-eval`, auto-synthesized via `:_` on concrete expressions, and forbidding signed `MIN / -1` & `MIN % -1` alongside division by zero). `glam-kernel::def_eq` also unifies `add.exact`/`sub.exact` with `add.wrap`/`sub.wrap` under Abelian normalization whenever valid proofs exist.
  - **Carry / borrow / widening ops (`IsFlat`)**: `:<t>.add.carry -> (:prod :Bool :T)`, `:<t>.sub.borrow -> (:prod :Bool :T)`, and `:<t>.mul.wide -> (:prod :T :Unsigned(T))` (`(hi, lo)` where exact value = `hi * 2^w + lo`, powering pure-`glam` multi-word `U128` in [`stdlib/arith.glam`](../stdlib/arith.glam)).
  - **Total optional ops**: `:<t>.{add,sub,mul,div,rem}.opt -> (:prod :Bool :T)` (unboxed `IsFlat` `(is_valid, val_or_0)` pair in `glam-kernel` so GPU kernels allocate zero heap nodes, paired with algebraic `Option T` adapters in [`stdlib/arith.glam`](../stdlib/arith.glam) and future lexical `:try`/`:catch` or indexed `:shift`/`:reset` sugar).
  - **Assembly-time exact `Int` / `Rat`** (non-`IsFlat` tier, future): optional arbitrary-precision integers and rationals for exact layout/frequency/clock calculations, lowered explicitly to fixed-width scalars with range proofs at emission.

---

## 2. Lean Phase 1 Basis (Extensible Two-Way Doors)

These components are intentionally kept small in Phase 1 and designed as additive extension points:

### Recursion, Loops & Bulk Data-Parallel Primitives
- **Symbolic recursion:** Structural recursion on inductive `data` (checked for totality by `glam-kernel`).
- **Flat/GPU-safe scalar loops:** Bounded `for (i : Fin n)` folds over `Flat` state.
- **Pull / Manifest `Array n T` fusion:**
  - **Pull arrays** (`tabulate : (n : U64) -> (Fin n -> T) -> Array n T`) fuse `map`, `zip`, `Codec`, and SoA views with zero intermediate buffers.
  - **Unique manifest arrays** (`!arr : MutArray ~n ~T`) support `O(1)` alias-free in-place `set`, scoped read-only `&arr` borrows, and `O(1)` `freeze` to immutable `Array ~n ~T`.
- **Algebraic bulk combinators (CPU multicore in Phase 1 -> SIMD JIT / GPGPU in Phase 6):**
  - `map`, `reduce` (over `Monoid`), `scan` (Blelloch parallel prefix sum over `Monoid` for `O(log N)` instruction/label offset layout), `gather`, `scatter_reduce` (over `CommutativeMonoid`/`JoinSemilattice`), and `iterate_until` (monotone Knaster-Tarski fixpoint for parallel branch relaxation).
- **Additive future extensions:** Mutual SCC recursion, `segmented_scan`, `radix_sort`, `BitArray`.
- **Post-Check `ErasedIr` (`IrArena`/`IrId(u32)`), Static Constant Pool & `O(1)` Trampoline TCO:** After `glam-kernel` checks a slot and records an ephemeral `KernelSortTable`, `glam-obj::ir` lowers checked `Term`s into a flat Goose-style pool-relative `IrArena` (4-byte `Copy` `IrId(u32)` handles, `IrRange` slices, explicit `IrOwn::{Erased, Copy, Move, Borrow}` ownership, `is_tail: bool` call markers, and deduplicated read-only `IrStatic` constant pooling for closed strings/bytes/unrestricted constant data). `glam-eval` executes `ErasedIr` directly in an `O(1)`-stack trampoline loop (100,000+ tail-recursive steps in `O(1)` Rust stack, zero runtime type evaluation, zero `Value::ErasedMeta`, `0` heap allocations for pooled static literals inside loops), while `ErasedIr` remains strictly derived and never enters durable CAS hashes.

### Codata & Lazy Data Thunks
- **Productive codata via defunctionalized coalgebras:** `CoIter F = ∃ (S : Type). (S × (S -> F S))`. Guarantees observation progress without adding a syntactic guardedness checker to `glam-kernel`, and unboxes cleanly when `IsFlat S` (validated in [`stdlib/codata_lazy_dir_stress.glam`](../stdlib/codata_lazy_dir_stress.glam)).
- **First-order `Lazy A` handles:** Represented internally as memoized CAS demand descriptors `(SpecHash, SlotPath, ArgsData)` forcing to `A` on demand (powering 10k-entry lazy Merkle `Dir` trees in [`stdlib/codata_lazy_dir_stress.glam`](../stdlib/codata_lazy_dir_stress.glam), `BlobRope` chunks, and surgical `glam extract --entry` extraction). Internal scheduling/streaming remains encapsulated and freely evolvable.

---

## 3. Rationale & Revisit Triggers

Decisions in this document are revisable engineering commitments, not immutable laws:
- **Second-class runtime functions (no escaping closures):** Revisit only if a major pure-`glam` library cannot be expressed cleanly via defunctionalized coalgebras + open-object methods + second-class trait bundles without severe boilerplate.
- **No GC / fine-grained RC (unique slabs + scoped/ping-pong bump arenas, validated in [`stdlib/speculate_crdt_stress.glam`](../stdlib/speculate_crdt_stress.glam)):** Revisit if real 100k+-slot whole-system workloads exhibit excessive arena evacuation copying or cross-scope DAG sharing where hash-consing or region inference outperforms bump-arena copying.
- **NaN-free floating point:** Revisit if a concrete target domain requires preserving IEEE-754 quiet/signaling NaN payloads as first-class numeric values rather than out-of-band validity bitmasks or `U32`/`U64` bit patterns.
