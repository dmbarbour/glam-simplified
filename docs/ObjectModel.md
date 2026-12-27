# `glam` Object Model & Type-Theory Boundary (Working Design)

This document captures the working design for `glam`'s purely functional OOP module system, hierarchical objects, multimethods, and how they interface with a sound dependent type theory.

---

## 1. Unified Objects (`spec` + Lazy Closed Dictionary)

Every object in `glam` unifies its closed dictionary view and its open inheritance specification under one referent—no explicit "close" step is required:

- **`obj.spec`** = `(mixin, parents, id)`:
  - `mixin`: purely functional slot delta (`base -> self -> Delta`).
  - `parents`: ordered list of parent edges, where each edge is either:
    - **`Static(SpecHash, EdgeMap)`**: pinned content-addressed ancestor spec, or
    - **`LateBound(SelfRef, EdgeMap)`**: late-bound prototype inheritance (e.g., `inherit self.OpProto`), enabling virtual superclasses / family polymorphism.
  - `id`: content hash `Hash(mixin, resolved_parents)`—providing exact diamond identity for C3 linearization and serving as the sole global namespace.
- **Topological resolution of late-bound parents**: As long as the dependency graph among `spec` slots is acyclic (e.g., `Op.ADD` inherits `self.OpProto`, not vice versa), topological resolution linearizes `self.OpProto` first into a concrete `SpecHash` and then runs ordinary content-addressed C3 on `Op.ADD`.
- **Lazy closed view**: Accessing concrete slots evaluates only their transitive dependencies. An *abstract object* simply has one or more unfulfilled `abstract` slots; any concrete slot whose dependency footprint avoids those `abstract` slots remains immediately usable.

---

## 2. Deterministic Slot Identity: Structured Paths, Greedy `PathMap`, `EdgeMap`, & Scope Depth

To keep slot identities 100% deterministic, shareable across distributed projects (no minted UUIDs), and edit-stable across unrelated changes and upgrades, canonical slot keys are **pure structured paths** of non-empty segments (e.g., `["abi", "stack_align"]`, `["Op", "ADD", "encode"]`, `["db1", "edges"]`):

- **Collision resistance without silent clobbering**:
  - Shared ancestors in a diamond deduplicate by `(SpecHash, EdgeMap)` -> a single `introduce` -> clean merge.
  - Two unrelated ancestors both having `introduce` for the same path in the same namespace -> **deterministic ambiguity error**.

### Greedy `Prefix -> Option<Prefix>` `PathMap` & Terminal `""` Leaf Marker
A `PathMap` is a canonical longest-prefix rewrite table `BTreeMap<Prefix, Option<Prefix>>` (defaulting `[] -> Some([])` unless overridden):

- **Implicit terminal `""` leaf suffix**: For `PathMap` matching, every concrete slot definition `a.b` is implicitly treated as `["a", "b", ""]` (with ordinary path segments required to be non-empty).
  - **Directory-style moves are the default**: `["foo"] -> Some(["bar"])` moves `foo` (`["foo", ""] -> ["bar", ""]`) *together* with attached attributes (`foo.doc.*`, `foo.view.*`, `foo.law.*`).
  - **Surgical leaf-exact rules**: `["foo", ""] -> Some(["bar", ""])` moves *only* the definition `foo` while leaving `foo.doc.*` untouched—and allows a concrete slot `foo` to coexist cleanly with `foo.doc.summary`.
  - **Well-formedness invariant**: A rule's LHS ends in `""` iff its `Some(rhs)` ends in `""`, ensuring valid leaves always map to valid leaves.
- **One mechanism covers every namespace transform**:
  - **Mount**: `{ [] -> Some(["mountpoint"]) }`
  - **Selective lift + mount** (replacing ad-hoc cross-mount bindings): `{ [] -> Some(["app"]), ["std"] -> Some(["std"]) }` — mounts `app`'s internals under `app.*` while wiring `std.*` straight into host `std.*` (and verifying `abstract` contracts automatically!).
  - **Subtree or leaf remap**: `{ ["foo"] -> Some(["c_foo"]) }` or `{ ["foo", ""] -> Some(["c_foo", ""]) }`
  - **Strip prefix (unmount)**: `{ ["prefix"] -> Some([]) }`
  - **Hard-forbid (`None`)**: `{ ["foo"] -> None }` shunts `foo.*` into an invalid space—it is a **hard error to define or reference** any slot matching a `None` prefix. Rather than creating un-overridable anonymous hidden spaces (which would violate Inverted Access Control / Absolute Control), `None` acts as an enforceable namespace isolation contract (especially useful on late-bound `inherit self.*` edges).
- **Associative composition & canonicalization**: `outer ∘ inner` composes associatively with redundant-rule pruning so `mount(a) ∘ mount(b) == mount(a.b)` and `strip(a) ∘ mount(a) == identity`, preserving exact C3 diamond deduplication.

### Split `EdgeMap` (`Unified` vs. `Split { defs, refs }`)
Each inheritance edge carries an **`EdgeMap`**:
- **`EdgeMap::Unified(PathMap)`** (default for 95% of edges, including `abstract` dependency wiring): uses the same `PathMap` for both definitions and references.
- **`EdgeMap::Split { defs: PathMap, refs: PathMap }`** (canonicalized to `Unified` whenever `defs == refs`):
  - Clause targets (`abstract`/`default`/`introduce`/`override`/`extend`/`replace`) and `@base.<path>` map through **`defs`**.
  - `self` references (`Term::Global`, `ReadDep::Interface`/`Impl`, `ParentEdge::LateBound`) map through **`refs`**.
  - Composes pairwise associatively: `(d2, r2) ∘ (d1, r1) = (d2 ∘ d1, r2 ∘ r1)`.
  - Unlocks two patterns a single map cannot express cleanly:
    1. **Non-cyclic multi-parent wrapping**: Mount `A` at `defs = { [] -> ["a"] }` and `B` at `defs = { [] -> ["b"] }` while setting `refs = { [] -> ["a"|"b"], ["foo"] -> ["foo"] }` so host `foo` combines `a.foo` and `b.foo` while internal calls inside both `A` and `B` dispatch to host `foo` with zero cycles.
    2. **Asymmetric read vs. write firewalls**: Allow reading host `abi.*` (`refs: ["abi"] -> Some(["abi"])`) while forbidding defining/overriding `abi.*` (`defs: ["abi"] -> None`), or forbid reading `secret.*` (`refs: ["secret"] -> None`).

### Relative Lexical Scope Depth & Reference Propagation
- **Relative lexical scope depth**: Canonical slot references use `Self(depth, path)` and `Base(depth, path)` (`depth = 0` = current object, `depth = 1` = enclosing object)—invariant under mounting at arbitrary depths.
- **Top-level reference propagation (avoiding deep hash cascades)**: Modules declare external library dependencies as `abstract` sub-objects (`abstract std`) and a top-level `System` object mounts and wires them via `{ [] -> Some(["app"]), ["std"] -> Some(["std"]) }`. Upgrading a shared library is a single override on `System`, while `Hash(System)` cryptographically pins the full reproducible build.

---

## 3. Slot Declaration, Modification Lattice & Inheritance-Graph Edits

Linearization uses C3 over content-addressed `(SpecHash, EdgeMap)` nodes, paired with six explicit slot forms:

| Form | Role | Resolution / Conflict Semantics |
|---|---|---|
| **`abstract`** | Declares a slot with a contract/type, no body | Satisfied by any concrete form |
| **`default`** | Weak implementation (new slot or fallback for `abstract`) | Silently superseded by `introduce`, `override`, `replace`, or `extend` regardless of inheritance order |
| **`introduce`** | Strong introduction of a new concrete slot | Error if an ancestor already strongly introduced that path |
| **`override`** | Normal modification of an inherited slot | Fast-path contract-preserving; cooperative `base`-wrapping chains in C3 order; two competing independent non-`base` `override`s in a diamond raise a conflict error |
| **`extend`** | Deep structural/algebraic extension (nested object, open record, dispatch table, Datalog relation) | Carries a **`SpecDelta`** supporting *both* slot clauses and parent-graph edits (`add_parents`, `insert_parent_before`, `remove_parent`, `replace_parents`), composed cooperatively across diamonds in C3 order |
| **`replace`** | Strong override discarding `base` and/or resolving sibling conflicts | Explicitly resolves diamond `override` conflicts; also marks intentional contract/type-changing overrides (Absolute Control) |

---

## 4. Kernel Boundary & Soundness Without General Fixpoints

`glam` separates a rich, extensible **elaborator / high-level object layer** from a tiny, auditable **Quantitative Type Theory (QTT) kernel (TCB)** (dependent `Pi`/`Sigma`, inductives, universes, proof-irrelevant `Prop`, multiplicities `0`/`1`/`ω`):

- **Static-structure objects** (modules, nested objects, keyword-arg methods, multimethods, functors) elaborate down to plain kernel telescopes/records. External proof-carrying-code verifiers only need to trust the tiny kernel, never the OOP elaborator.
- **Dynamic first-class objects** are handled either by assembly-time staging (evaluating to a concrete static object before checking) or via plain interface record types in the kernel.

### Avoiding Unsound General `fix`
Almost every OOP and assembly pattern reduces to sound, terminating recursion principles:
1. **Acyclic cross-slot dispatch (~90% of OOP)** -> topologically ordered dependent `let`-telescopes.
2. **Self-recursive / mutually recursive methods** -> well-founded / structural recursion checked per strongly connected component (SCC) of the slot dependency graph.
3. **Datalog tables & binary layout / branch relaxation** -> monotone least fixpoints over finite lattices (Knaster-Tarski).
4. **Extensible grammars** -> reified non-terminal graphs or guarded/well-founded parsers.
5. **Unbounded search / heuristics** -> quarantined in explicit `Partial` / `Search` effects that produce artifacts/witnesses without inhabiting `Prop`.

---

## 5. Two-Part Slot Hashes, Open-Record Contracts & Two-Mode Checking

Every slot records its exact **read footprint** and exposes **two content hashes**:
- **`InterfaceHash`**: Hash of the slot's type, Hoare/projection contract, and (if recursive) termination measure.
- **`ImplHash`**: Hash of the slot's concrete body/output.

Slot bodies are **opaque to sibling proofs by default**: normal callers depend only on `InterfaceHash`, preventing leaf-implementation overrides (e.g., speeding up `memcpy`) from busting caches across hundreds of callers (`O(1)` cache reuse). Downstream verification passes that want to prove a *brand-new* property over unmodified upstream code explicitly inspect its reified `Fragment`, taking an `ImplHash` dependency only for that new proof.

### Open-Record Schemas & Projection-Scoped Contracts
Extensible state models (such as ISA `MachineState`) are represented as **nested open objects** updated via open record lenses (`s with { regs := ... }`) rather than closed struct literals. Base-theory contracts are **projection-scoped** (constraining only their own fields while staying polymorphic over downstream ghost fields). When independent extensions add disjoint ghost fields (e.g., `taint` and `cycles`) across a diamond, lens non-interference laws discharge the base projection contract automatically—leaving upstream functional proofs 100% valid and cached (`O(1)`).

### Two-Mode Typechecking
1. **Modular Fast Path (Contract-Preserving Overrides)**: Overrides satisfying the ancestor's `InterfaceHash` reuse all dependent sibling typechecks and proofs in `O(1)`.
2. **Deep Override Path (Absolute Control)**: `replace`-style overrides that incompatibly change a type, theory, or contract are permitted rather than blocked by rigid subtyping. Only transitive dependents of the changed slot are re-checked against the new `self` signature, allowing generic siblings to adapt automatically and pinpointing exact broken proofs/slots needing overrides.

---

## 6. Multimethods + Dependent Types

A multimethod is an object containing:
- A dependent result-type family `ReturnType : (args : Args) -> Type`.
- An extensible collection of handlers `(guard : Args -> Option Captured, impl : (c : Captured) -> ReturnType (reconstruct c))` plus specificity/priority metadata.
- An overridable `dispatch` resolver/heuristic.

Because `glam` is staged:
- **Per-handler soundness** is always checked modularly against `ReturnType`.
- **Exhaustiveness & unambiguity** can be checked either *lazily at each concrete assembly-time call* (erroring or triggering backtracking if missing/ambiguous) or *parametrically* via an explicit totality proof slot `(x : D) -> UniqueMatch(self.handlers, x)` when desired.
