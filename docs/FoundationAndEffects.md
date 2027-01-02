# `glam` Foundation: QTT, Proven Algebraic Concurrency & Verification Hooks (Working Design)

This document captures the working foundation beneath assembly styles (such as direct-style assembly, IR compilers, Datalog codegen, and whole-system image builders), addressing performance, implicit parallelism, laziness, and binary reasoning.

---

## 1. Core Split: Built-In Substructural Kernel vs. Proven Concurrency Algebras

To keep the Trusted Computing Base (TCB) tiny while eliminating the closure/dispatch overhead and static opacity of ambient first-class monads (`Eff(\api -> ...)`), `glam` splits responsibilities across two layers:

### A. Built Into the Tiny Kernel: Quantitative Type Theory (`0 / 1 / ω`) + Linear vs. Unique Disciplines
Every binder carries a usage multiplicity (`~` = `0`, `!` = `1`, `$` = `ω`), paired with object-scoped subjective opacity (`:opaque`) distinguishing two substructural disciplines:
- **`0` (Erased)**: Types, proofs, ghost machine state, data-representation descriptors, and Hoare assertions. Guaranteed erased from runtime evaluation and emitted artifacts—formalizing *Zero Abstraction Floor* and *Proof Erasure*.
- **`:linear` (`1`, Future-Facing Obligation / Capability)**: Opaque outside `(:extend T ...)`; must be discharged exactly once and cannot be implicitly dropped, duplicated, or frozen into `ω` (e.g., `Obligation`, `LabelDef`, frame-balance tokens). Across mutually-exclusive branches (`:if`, `:match`, or sequential `:alt`), *each* branch consumes the same outer linear obligations because at most one branch commits.
- **`:unique` (`1`, Past-Facing No-Aliasing / In-Place Mutation)**: Opaque outside `(:extend T ...)`; statically unique ownership enabling `O(1)` alias-free in-place updates (`MutBytes`, `MutArray`, `LinearBuilder`), explicit affine `drop`, and `O(1)` zero-copy `freeze` into an immutable `ω` value. **Forbidden to capture across speculative (`:alt`) or parallel (`par_*` / `ArgMin`) forks**—preventing aliasing races and avoiding hidden COW/RC.
- **`ω` (Unrestricted)**: Pure, copyable, content-addressed immutable values and lazy persistent trees, freely shared across `:alt` and parallel/GPU branches.
- **Scoped Read-Only Borrows (`&x : &T`, second-class)**: Generalizes non-linear observation to **both `:unique` and `:linear` types** while preventing torn intermediate writes under concurrency or speculation. Rather than proving only `final == initial` (which would still allow temporary intermediate edits that later restore the original value), `glam-kernel` enforces immutability **structurally** via a distinct second-class read-only type `BorrowTy(T)`: mutators (`array_set`) and linear consumers (`discharge`) require owned `!T`; matching `&T` inside `(:extend T ...)` yields only `&FieldTy` borrows; `(:borrow !x as &rx in body)` lexically masks `!x` while QTT `Usage::One` guarantees zero aliasing; and second-class enforcement prevents `&rx` from escaping its lexical frame (zero `'a` lifetime annotations, with single-call sugar `(obs &!x)` desugaring to `(:borrow !x as &tmp in (obs &tmp))`). Because the borrowed value is structurally immutable at every intermediate execution step, `&rx` safely allows simultaneous read-only observations across speculative (`:try-alt` / `:speculate`) and parallel (`par_*` / `ArgMin`) contexts with zero copies and zero RC.

### B. Proven Concepts (Library-Defined, Runtime-Accelerated)
Concurrency and accumulation structures are **not** hardcoded assembly primitives—they are user-extensible objects with **proven algebraic laws** whose parallel execution rules follow directly from those proofs:

1. **Ordered Builders (`Monoid`: proven `empty` + `assoc`)**
   - Generic `LinearBuilder<M>` (multiplicity `1`) provides fast in-place `write`, disjoint `split` (forking into parallel prefix/suffix builders joined via `combine`), and lazy tree/rope construction.
   - Section cursors, Merkle `Blob` ropes, and symbolic `Fragment` streams are all proven `Monoid` instances.
2. **Parallel Shared Accumulators / CRDTs (`CommutativeMonoid` or `JoinSemilattice`: proven `assoc` + `comm` [+ `idem`])**
   - Generic `ParallelAccum<L>` can be freely shared across parallel branches because commutativity is mathematically proven—compiling to lock-free thread-local accumulation with deterministic merge (a formally checked realization of CALM/confluence).
   - **Taming confluence for locality and laziness**: Accumulators are lexically scoped and key-indexed (e.g., `Pool<K, V>` storing lazy value thunks) rather than forcing eager global merges, so demanding one key or slice avoids forcing unrelated contributors.
   - Write-once shared regions (`Pool<K, V>` with a conflict `Top` element), sets, bags, Datalog fact tables, deterministic `argmin` parallel search reducers, and proof-obligation bags (`VCSet`) are all proven instances of this single mechanism.
3. **Scoped Local State & Composable Linear State Rows (`!st : StateRow`, `:unique` / `:linear`)**
   - Private, `ST`-style in-place mutable state strictly bounded to a lexical scope, never leaking across parallel siblings (read-only observations inside nested scopes use scoped `&s`).
   - Multiple stateful effects compose on the stack as an **aggregate linear/unique canonical record** (`!st : { cursor, fuel, vcs, ... }`) paired with compile-time **sub-row lens framing** (zooming into a callee's required subset of fields or splitting disjoint fields across parallel workers with `0` kernel LOC and `:state`/`:do` threading sugar in `glam-obj`).
   - **OOP Effect Mixins:** Because effect APIs are open C3 prefix-object namespaces paired with second-class trait bundles (`:extend` / `:override` / `prior`), a caller can wrap or instrument any subprogram's effects API (logging, telemetry, policy checks, backend substitution) without first-class monad closures—valuable in its own right for compiler/verifier passes and a useful building block toward Phase 7 transaction-loop experiments (see [EffectsAndLinearState-2027-01-01.md](plans/EffectsAndLinearState-2027-01-01.md)).
   - **4-Tier Algebraic Handler Classification (Backtracking × Parallelism):** Each state cell declares its algebraic tier via trait bundles: *(1)* **Read-Only** (`&S` / static pool — free in both `:try-alt` and parallel forks), *(2a)* **Parallel-Safe Speculable** (`DeltaState`/`OverlayState` over `&S` with arena-backed branch deltas), *(2b)* **Sequential-Only Speculable** (`ReversibleState` undo trail — statically forbidden in parallel forks), *(3)* **Confluent** (`ParallelAccum` / `Prop`-quotiented CRDT — thread-local deltas merged deterministically on join, discarded on `:fail`), and *(4)* **Irrevocable `:linear` Obligation** (discharged identically across exclusive branches or framed outside speculation).
4. **Scoped Total Search, Speculative Conditionals & Control**
   - Deterministic `:if` and `:match` remain fast 1-branch operations that mutate outer `:unique` handles directly in place.
   - Speculative "what-if" conditionals (`:try-alt` / `:guard` / `:fail` / `:cut`), scoped exception handlers, and optional delimited continuations (`:shift` / `:reset`) are **100% total** scoped capabilities (e.g., `(:search-first ...)` -> `Option A`, `(:search-best ...)` -> `Option A`, `:try`/`:catch` elaborating to second-class CPS/`Either`)—never introducing untracked divergence (`⊥`) into proofs and never penalizing pure code outside the scope.
   - **Ergonomic speculation over `:unique` without RC or whole-buffer copies**:
     - **`DeltaBuilder` + `(:speculate !c ...)` (works sequentially AND in parallel/GPU `ArgMin`)**: temporarily lends `!c` read-only (`&c`) while handing each speculative branch a fresh branch-local `:unique` delta (`!d`) backed by a bump-arena mark (`O(1)` rewind on `:fail`). On success, the winning small delta commits once into `!c` via `delta_apply`.
     - **`OverlayBuilder` (parallel-safe random-access speculation)**: borrows `&st` read-only, records tentative random writes in an arena-allocated overlay map, and flushes on commit.
     - **`Reversible` trail (`checkpoint` / `restore`, sequential-only DFS)**: mutates `!st` in place while pushing `(idx, old_val)` undo entries onto a trail stack; statically disallowed inside parallel `ArgMin`.
   - Exhaustive parallel/GPU search stays reproducible via deterministic `ArgMin` monoidal reduction; time-bounded/heuristic search pins a deterministic witness/choice trace in the code DB.
5. **Exact Rationals & Acceleration Boundary**
   - Exact rational arithmetic is available at assembly time so rounding or precision loss is always explicit. Performance-critical pure reference functions (e.g., GPU search kernels, emulators, bulk generators) may be substituted by native/hardware accelerators via configuration without altering observable results.

---

## 2. Static Region Footprints, Implicit Parallelism & Laziness

Moving extensibility to the statically linearized open prefix-object layer (`final` / `prior`) and expressing side effects via second-class, region-indexed capabilities makes every function's output footprint statically visible before evaluation:

- **Direct-style performance**: `x86.mov` (or `^x86.mov`) and `LinearBuilder` writes specialize to direct calls and in-place chunk buffers rather than per-op closure wrapping and dynamic dictionary lookups.
- **Hybrid execution boundary**: Inside a function or block (`(build_frag (:lam (!c : Cursor) ...))`), emission uses a fast, in-place `LinearBuilder`; across function and split boundaries, it returns pure, immutable, lazy, content-addressed `VerifiedFrag` ropes—giving both raw speed inside and clean parallelism, caching, and Hoare splicing outside.
- **Implicit parallelism**: Two computations operating on disjoint split builders and shared proven-commutative `ParallelAccum` pools are statically guaranteed non-interfering and parallelize automatically. Post-check `ErasedIr` implements this via **static opportunistic auto-parallelism** (`glam-obj::autopar` + `IrNode::ParState` in `glam-eval`, `0` kernel LOC): bottom-up interprocedural field-trie footprint summaries (`Untouched < ReadOnly < ConfluentWrite | ArrayIndexed < ExclusiveWrite`, depth cap 5) and compositional cost summaries (`Tiny < Loop < Par`) run across the closed call graph (including OOP `prior` layers), extract confluent ops strictly from kernel-checked `ConfluentAccum` trait instances, track statically proven disjoint array sub-ranges (`[lo, hi)`) and power-of-two strides (`2*k` vs `2*k + 1`), execute independent heavy waves via zero-copy destructive placeholder projection (`Value::Erased` in untouched slots) and deterministic left-to-right field-wise joins (`ConfluentFold`, `ArrayDisjointMerge`), and expose inspectable `AutoParStats` + serialization conflicts via `glam query autopar <slot> [<ref>] [--json]` (validated in [`stdlib/autopar_stress.glam`](../stdlib/autopar_stress.glam); see [`OpportunisticAutoPar-2027-01-01.md`](plans/OpportunisticAutoPar-2027-01-01.md)).
- **Implicit laziness**: Tools (FUSE, LSP, IDEs) demanding only one section, directory entry, or artifact slice skip subcomputations whose static region footprints cannot influence the requested output.

---

## 3. Direct-Style Assembly as a Library Layer

Direct-style assembly emerges cleanly as one style built atop this foundation:
1. **Emission pass**: Writes symbolic `Fragment`s (`Bytes`/`Bits`, `DefLabel`, `Reloc`, `RelaxChoice`, erased `Annot`) inside `build_frag` local builders and shared `Pool` accumulators (deduplicated helpers, `.rodata`, `.symtab`).
2. **Safe Labels & Separate Published Symbols**:
   - **Bound-at-cursor structural labels**: Splitting off a destination region and capturing a label at its head (`cursor.label`) produces an immediately bound, immutable boundary marker—preventing unbound or duplicate labels structurally.
   - **Linear-split intra-cursor labels**: `(with_label ~pred (:lam (($ref : (:Data LabelRef ~pred)) (!def : (:Data LabelDef ~pred))) ...))` splits a label into a copyable `$ref` (jump target; each jump spawns `cur_state ==> ~pred`) and a linear `!def` (placed via `define_label` **exactly once**), statically guaranteeing zero missing/duplicate labels and uniform Hoare checking for both forward branches and backward loops.
   - **Published symbols (separate from internal labels)**: Named external/linkage symbols (e.g., `_start`, ELF exports, aliases) are published explicitly via `.publish Name Label` rather than conflating symbol names with anonymous control-flow labels.
3. **Out-of-order splitting & propositional Hoare splicing**: When emitting a function body *before* its prologue (`Cursor.split`), `frag_body` is verified against a symbolically parameterized precondition `M(saved_regs, frame_sz)`. Once `frag_pro` is emitted with concrete `used_regs` and `frame_sz`, `concat_verified(frag_pro, frag_body)` instantiates the unknowns and checks the **propositional implication** `Post(frag_pro) ==> Pre(frag_body)` via a linear obligation (avoiding definitional-equality transport hell).
4. **Layout & branch-specialization pass (decoupled, overridable)**: Lowers the accumulated pile of fragments, labels, and relaxable branches into concrete bytes via parallel prefix-sum (`scan`) for fixed-width spans and deterministic Knaster-Tarski monotone fixpoints (or scoped search/constraint solvers) for branch relaxation and alignment.
   - Each `RelaxChoice` carries a **one-time ISA-library equivalence proof** that every candidate `(cond_i, bytes_i)` matches the abstract branch semantics whenever `cond_i(addr(here), addr(target))` holds. Post-layout only checks `cond_i` numerically—keeping pre-layout functional proofs 100% offset-independent.

---

## 4. Lightweight Binary Reasoning Hooks & Proof-System Guards

QTT (`0` and `1`) + proven accumulators integrate reasoning directly into emission without runtime cost:
- **Structured Data Representations (`0` erased)**: Zero-cost descriptors tracking register/memory types, struct layouts, alignment, bitfields, and calling conventions—overridable as `final` prefix-object slots.
- **Ghost Machine State & Assumptions (`0` erased)**: Compositional tracking of known register values, stack offsets, callee-saved invariants, and separation-logic memory ownership; trivial invariants discharge inline without SMT.
- **Proof Obligations (`1` linear tokens + `ParallelAccum<VCSet>`)**: Non-trivial assertions produce linear obligation tokens (cannot be silently dropped) discharged by kernel proofs, overridable tactics, or collected in parallel into content-addressed Verification Conditions (`VCSet`) for cached SMT/certificate checking.
- **Pre-Layout vs. Post-Layout & Retroactive Verification**:
  - Functional correctness, ABI, and memory safety verify **pre-layout** on symbolic fragments (`InterfaceHash`-cached for callers).
  - Branch reachability, non-overlapping sections, page permissions, and `hash(binary)` certificate binding verify **post-layout**.
  - Downstream analyses (e.g., constant-time taint, WCET cycle bounds) can inspect reified symbolic `Fragment`s explicitly (`ImplHash` dependency) to prove brand-new properties over unmodified upstream code.

### Key Proof-System Design Guards
1. **Avoid Transport Hell**: Keep runtime types lightly indexed and express arithmetic/layout invariants as extrinsic erased (`0`) predicates discharged propositionally/via SMT; include strict proof irrelevance (`Prop`) and record eta-laws in the kernel.
2. **Opaque Contracts by Default**: Sibling proofs depend on `InterfaceHash` unless opting into concrete `Fragment` inspection.
3. **Abstract Certificate Boundary**: Verification sits behind an abstract certificate interface (`glam-verify` already implements Tier-1 algebraic simplification and Tier-2 zero-dep linear-time LRAT proof checking alongside optional Tier-3 SMT escalation in `glam-solver`), so future Alethe/Lean/ring proof checkers drop in without changing user code.
4. **Separate Fast Evaluator from Symbolic Kernel**: Never reduce materialized megabyte binaries inside the symbolic proof checker; compose proofs over small symbolic fragments, primitive bitvectors/byte arrays, and Merkle hashes.
5. **First-Class Law Mutation Testing**: Make law/spec mutation checking (running intentional mutations and constructor-built counterexample witnesses against stated laws, cached per law) a built-in language/DB check rather than an external script overlay, guarding against vacuous invariants and unreachable premises.
6. **Defer General Reflection**: Do not build verification or typechecking on a general reflection API; keep caching clean and revisit reflection only if a strong use case emerges.
