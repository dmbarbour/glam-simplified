# `glam` Design Principles

`glam` is a purely functional, staged, general-purpose assembly language built on open-fixpoint OOP, dependent type theory, content-addressed code storage, and dual-level formal verification.

## Core Principles

1. **Absolute Control (Zero Floor, Unbounded Ceiling)**
   Every language abstraction—functions, types, objects, effects, search, proofs—exists strictly at assembly time and is erased by staging. Users are never forced to write low-level code, nor locked out of any lever when they want it: from individual bits up to whole systems, and across any imported module's definitions, types, or theories. Access control is *inverted*: modules cannot hide internals from clients, while clients strictly control what modules observe (via top-level bindings and configuration).

2. **Deep, Non-Invasive Composition**
   Modularity and namespaces are built on purely functional OOP (open fixpoints and multiple inheritance). Users can deeply override or extend upstream code, types, specs, proof tactics, and foundational theories without forking upstream modules.

3. **Reproducibility & Comprehensibility**
   The same source graph deterministically expresses the exact same artifact (bit-for-bit). Reproducible **assembly** is kept strictly separate from host **configuration** (accelerators, remote caches, solver backends, worker pools, interactive tools). Both the output artifact and the chain of definitions and overrides that produced it remain inspectable and verifiable.

4. **Dual-Level Verification**
   A sound type theory governs the *generator* (interfaces, totality/productivity, compositional invariants), while checkable object-level logic (Hoare logic, SMT, proof-carrying certificates) governs the *emitted artifact*. Law mutation testing is treated as a first-class verification discipline to catch vacuous specs and proofs.

5. **Separate Discovery from Verification**
   Expensive or non-deterministic search (proof discovery, superoptimization, backtracking program search, SMT solving, AI authoring) produces explicit artifacts, witnesses, or deterministic tactic scripts; checking them is fast, local, and deterministic.

6. **Lazy, Content-Addressed Incrementality & Iteration Speed**
   Every semantic unit and output artifact slice is content-addressed and evaluated lazily on demand. Iteration speed is a first-class priority: incremental edits should cost `O(change)` rather than `O(system)`, inner-loop tooling should stay fast, and tooling (FUSE, LSP, IDEs, AI agents) can query, browse, or extract small slices of whole-system expressions without realizing the rest.

7. **Parallelism by Construction**
   Artifact-building and search algebras minimize sequential coupling (guided by CALM/confluence, tamed for locality and laziness), scaling cleanly across CPU cores, clusters, and accelerators (such as GPGPUs for search or bulk data generation).

8. **Database-First, AI-Native Representation**
   The canonical source is a typed, context-free, content-addressed code graph rather than text files. Local explicitness beats terseness; human-readable syntax is an optional projected view. User-defined syntax/macros and a general reflection API are explicitly deferred unless a strong use case demands them.

---

## Foundational Commitments

### Primitive Output: Lazy Merkle Artifact Trees
At the bottom of the stack, an assembled output is a lazy persistent tree:
- **`Blob`**: A lazy, content-addressed bit/byte sequence (internally a chunked Merkle rope for `O(log N)` slicing, FUSE random access, and incremental patching).
- **`Dir`**: A lazy map `Name -> Artifact`, content-addressed by Merkle hash.

This preserves a zero abstraction floor (any `Blob` is raw bit-exact data, and a `Dir` can always be folded into a `.tar`, `.iso`, or disk-image `Blob` in pure `glam`) while natively supporting lazy browsing, FUSE mounts, IDE/LSP views, and sidecar metadata/proof files.

### Proof-Carrying Code & Reproducibility
To combine bit-for-bit reproducible binaries with non-deterministic proof discovery:
1. **Deterministic Artifact + Sidecar Certificates**: Reproducible binaries (e.g., `/bin/foo`) are paired in the artifact tree with independently checkable certificates (e.g., `/proofs/foo.cert`) referencing `hash(/bin/foo)`. Proof erasure ensures proof discovery never perturbs artifact bits.
2. **Pinned Witnesses & Replayable Traces**: Non-deterministically discovered proofs (or synthesized instruction sequences) can emit compact deterministic witnesses or tactic traces stored in the code DB, enabling fast deterministic replay and—when needed—bit-reproducible embedded proof-carrying code.
3. **Overridable Strategies**: Proof tactics and heuristics live as overridable `final` slots (e.g., `*.META.tactic.*`), allowing users to tighten determinism, proof size, or replay speed wherever needed.
