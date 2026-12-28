# `glam` AI-Native Authoring Surface & Object-Level Verification Specs

This document locks in Design Session 2: the canonical AI-native authoring & transaction format, automatic read-footprint inference, and the reserved `META` metadata/verification namespace.

---

## 1. Canonical Authoring & Viewing Surface (`glam tx` & `glam view --src`)

Rather than editing text files parsed from scratch, AI agents (and humans) interact with `$GLAM_HOME` via structured transactions and lossless canonical projections:

### S-Expression Transaction & Source IR
- **Why canonical S-expressions for authoring/viewing:**
  - ~3–5x fewer tokens per AST node than JSON ASTs (preserving AI context budgets).
  - Zero operator-precedence ambiguity and zero whitespace sensitivity; trivial zero-dependency recursive-descent parser (~150–250 LOC).
  - **100% explicit & context-independent:** explicit `0`/`1`/`ω` multiplicities, explicit `self.<path>` vs. `@base.<path>`, explicit `PathMap`/`EdgeMap` rules, and explicit 6-form verbs (`abstract`, `default`, `introduce`, `override`, `extend`, `replace`).
  - **Named local binders** in the authoring/viewing surface elaborate deterministically to alpha-invariant de Bruijn indices inside `glam-kernel` (preventing off-by-one index errors on edits).
  - **Lossless round-trip:** `glam view --src <ref> [<slot>]` renders any stored `SpecNode` or slot back into canonical S-expr form.
- **Minimal explicit linear-threading sugar:**
  - A 1-to-1 desugaring form `(seq (&c) (op1 a b) (op2 x))` expands directly to nested linear bindings `(let (1 c) (op1 c a b) (let (1 c) (op2 c x) c))`—keeping linearity explicit while eliminating boilerplate noise.
- **Illustrative transaction (`glam tx`):**
  ```lisp
  (tx (into main/wip/agent-1)
      (expect-base <commit-hash>)
      (message "tighten prologue alignment")
    (override abi.stack_align = 32)
    (introduce fn_add
      : (1 c : Cursor) (ω a : Reg5) (ω b : Reg5) -> Cursor
      = (seq (&c)
          (self.rv64.emit_add a b)
          (self.rv64.emit_ret))))
  ```
- **Structured Machine Diagnostics (`--json`):**
  - `glam check`, `glam verify`, `glam mutate`, `glam diff`, `glam query`, and `glam land` support `--json` emitting deterministic machine-readable records (exact `SlotPath`, expected vs. inferred QTT type/multiplicity, failing VC SMT-LIB2 & counterexample, and 3-way Tier 3 conflict diffs).

---

## 2. Automatic `Interface` Footprints + Explicit `Impl` Unfolding

Read dependencies (`ReadDep`) are **never duplicated redundantly** in authoring syntax:
- **Opaque by default (automatic):** Every `self.<p>` reference in a slot body automatically records `ReadDep::Interface(p)`, and every `@base.<p>` reference automatically records `ReadDep::BaseInterface(p)`.
- **Transparent on explicit opt-in:** Taking a concrete `ImplHash` dependency (e.g., for cross-slot constant folding or proving a brand-new property over an unmodified upstream fragment) is marked explicitly in the term via `(unfold self.<p>)` / `(unfold @base.<p>)`, which automatically records `ReadDep::Impl(p)` / `ReadDep::BaseImpl(p)`.
- **Payoff:** Zero manual dependency boilerplate, zero risk of forgotten `ReadDep`s, and `O(1)` opaque caching enforced by construction.

---

## 3. Reserved `META` Sandbox for System-Recognized Metadata & Verification

To ensure future tool/compiler conventions can **never collide** with user slot names, all system-recognized metadata, documentation, views, artifacts, verification obligations, tactics, and law-mutation suites live exclusively under a single reserved path segment: **`META`**.

### Per-Slot Attached Sub-Namespace (`<slot>.META.*`)
Leveraging the implicit terminal `""` leaf marker in `PathMap`:
- `foo` (`["foo", ""]`) — the concrete definition itself.
- `foo.META.doc.summary`, `foo.META.doc.tags` — documentation (indexed by `discovery_index`).
- `foo.META.view.html` — object-defined sandboxed HTML/view projection.
- `foo.META.proof.<name>` — erased (`0`) `Prop` / `VCSet` verification obligation checked by `glam verify`.
- `foo.META.tactic.<name>` — optional deterministic proof-guidance hint (Tier 3 reproducible discovery; overridable without altering `foo`'s `ImplHash` or binary `ArtifactHash`).
- `foo.META.mutant.<name>` — declarative `SpecDelta` mutation tested speculatively by `glam mutate` (verifying that at least one declared `*.META.proof.*` or kernel typecheck rejects it under `per_mutant_timeout_s`, cached by `(goal_hash, mutant_spec_hash)`).

### Object-Root System Conventions (`META.*`)
- `META.doc.*`, `META.view.*` — object-level documentation and default views.
- `META.out` — conventional `Lazy Dir` artifact root evaluated purely by `glam extract`.
- `META.user.cli.*`, `META.user.view.*`, `META.user.shell.*` — user-profile configuration slots inside `<user>/head` (strictly excluded from pure `check`/`verify`/`extract`/`export`).

### Composability with `PathMap` & Absolute Control
- Directory moves (`["foo"] -> Some(["bar"])`) automatically move `foo` together with `foo.META.*` (docs, views, proofs, tactics, and mutants).
- Leaf-exact rules (`["foo", ""] -> Some(["bar", ""])`) move only the definition while leaving `foo.META.*` untouched.
- A single `PathMap` rule (`["META"] -> None` or `["META"] -> Some(["upstream_meta"])`) cleanly isolates or redirects all system metadata on an inheritance edge.
- Downstream users retain full Absolute Control to `override` a tactic, `introduce` brand-new `*.META.proof.*` properties, or `extend` law-mutation suites without editing upstream objects.
