# `glam` Object Model & Type-Theory Boundary

This document specifies `glam`'s unified prefix-object module system, open extensible data & record schemas, 7-form conflict lattice (including non-monotonic `remove`), relative lexical `depth`, greedy `PathMap` / split `EdgeMap`, and how they elaborate cleanly to the tiny QTT kernel.

---

## 1. Unified Prefix-Object Hierarchy

Every level of an object's namespace **is** an open object—there is no artificial distinction between flat dotted paths (`logic.or`) and hierarchical nested objects (`(:extend logic ...)`):

- **Every path prefix `p`** (including root `[]`) may hold:
  1. An optional **leaf definition** at `p ++ [""]` (term, abstract contract, variant schema header, or struct schema header),
  2. Child slots / sub-objects `p.<seg>`, and
  3. Its own **inheritance list (`parents`)** attached directly to prefix `p`.
- **Canonical equivalence**: `(:introduce logic.or : ... = ...)` and `(:extend logic (:introduce or : ... = ...))` normalize to the **exact same slot** `["logic", "or"]`. Adding prototype inheritance `(:extend foo (:add-parent ...))` works on *any* prefix `foo` without refactoring existing dotted paths or overrides.
- **Unified Open & Closed View**: Every object exposes its open `SpecNode` (`parents`, `clauses`, content hash `SpecHash`) and lazily resolves to its closed `ResolvedObject`—no explicit "close" step required. Unfulfilled `abstract` slots leave unrelated concrete slots immediately usable.
- **Late-bound prototype inheritance (`LateBound`)**: Any prefix `p` can inherit from another prefix `target` via `LateBound { depth, target_slot, edge_map }` (e.g., `(:extend Op.ADD (:add-parent ^^OpProto))` or `(:extend ExtExpr (:add-parent ^Expr))`). Acyclic late-bound parent graphs resolve topologically before C3 linearization.

---

## 2. Deterministic Slot Identity, Greedy `PathMap`, Split `EdgeMap` & Relative `depth`

Canonical slot keys are **pure structured paths** of non-empty segments (zero minted UUIDs).

### Greedy `Prefix -> Option<Prefix>` `PathMap` & Terminal `""` Leaf Marker
- A `PathMap` is a canonical longest-prefix rewrite table `BTreeMap<Prefix, Option<Prefix>>` (implicit default `[] -> Some([])`).
- Concrete slot leaves carry an implicit terminal `""` suffix (`["foo", ""]`):
  - **Directory rules** (`["foo"] -> Some(["bar"])`) move `foo` together with attached attributes (`foo.META.*`, child slots).
  - **Leaf-exact rules** (`["foo", ""] -> Some(["bar", ""])`) move only the leaf definition at `foo`.
  - **Hard-forbid (`None`)** shunts matching prefixes into an invalid space across an inheritance edge (error to define or reference).
- Composes associatively (`outer ∘ inner`) with redundant-rule pruning so diamond identity is exact.

### Split `EdgeMap` (`Unified` vs. `Split { defs, refs }`)
- **`defs`**: maps clause targets (`abstract`/`default`/`introduce`/`override`/`replace`/`remove`/`extend`) and `prior` references.
- **`refs`**: maps `final` references (in **both** bodies and contracts/types, plus `LateBound` parent targets and open `:data`/`:struct` schemas).
- Composes pairwise associatively: `(d2, r2) ∘ (d1, r1) = (d2 ∘ d1, r2 ∘ r1)`.

### `final` / `prior` & Mount-Invariant Relative Lexical `depth`
- **`final`** refers to the fully composed fixpoint definition of a slot (surface syntax: `foo`, `a.b`, `.` for this object itself).
- **`prior`** refers to the immediately preceding layer of a slot—uniformly covering both C3 cooperative wrapping across ancestors **and** sequential overrides within a single object/transaction (surface syntax: `_foo`, `_a.b`).
- **Relative lexical `depth`** (`depth = 0` = current prefix, `depth = 1` = parent `^`, `depth = k` = `k` path segments up):
  - **1 path segment = 1 `^` level, always** — ensuring `(:extend a.b ...)` and `(:extend a (:extend b ...))` have identical scoping.
  - **Strict lexical scope (`depth <= L`)**: Inside prefix `P` of length `L`, `depth <= L` resolves internally to `P[..L - depth] ++ path` *before* `EdgeMap` runs (so internal `^` links move rigidly with any mounted subtree). Reaching past a spec's own root (`depth > L`) is **forbidden** (`ExcessParentDepth`)—upholding **Inverted Access Control**: a mounted module never peeks into its host's enclosing namespace; any external host input is declared `:abstract` at `depth = 0` and wired explicitly by the client via selective-lift `EdgeMap` or a host-scoped `:extend` override.

---

## 3. Seven-Form Conflict Lattice (Monotonic & Non-Monotonic Control)

C3 linearization runs over `(SpecHash, EdgeMap)` nodes (`MappedSpec`), tracking ancestry per `MappedSpec` and allowing ordered sequential overrides within the same `SpecNode`.

| Form | Role | Resolution / Conflict Semantics |
|---|---|---|
| **`abstract`** | Declares a slot contract/type without body | Satisfied by any concrete form |
| **`default`** | Weak fallback implementation | Silently yields to `introduce`, `override`, `replace`, `extend`, or `remove` |
| **`introduce`** | Strong introduction of a new slot (or re-introduction after a descendant `remove`) | Error if slot is already strongly introduced and not retracted |
| **`override`** | Contract-preserving modification (supports cooperative `prior` chaining) | Competing non-`prior` overrides on incomparable diamond branches raise `DiamondConflict` |
| **`replace`** | Strong override discarding `prior`, resolving conflicts, and/or changing contract | Explicitly resolves diamond conflicts & enables incompatible type/contract overrides |
| **`remove` / `remove-tree`** | Explicit non-monotonic retraction of a leaf slot (or entire subtree + sub-parents) | Descendant `remove` acts like `replace` against its ancestors; incomparable sibling `remove` vs. `override`/`replace`/`introduce` raises a **symmetric `DiamondConflict`** (order-independent); sibling `remove` vs. `remove` merges idempotently; descendant `introduce` may re-introduce cleanly |
| **`extend`** | Scoped sub-object extension carrying a `SpecDelta` (parent edits + sub-clauses) | Composes cooperatively across diamonds in C3 order; equivalent to prefixed clauses plus sub-object parent updates |

---

## 4. Open Extensible Data (`:data`) & Record Schemas (`:struct`)

Variant data types and structured records are **first-class prefix-objects** in the unified hierarchy, elaborated completely inside `glam-obj` down to `glam-kernel`'s existing `DataTy`/`Ctor`/`Match`/`RecordTy`/`RecordVal` (**0 LOC added to `glam-kernel`**):

### Open Variant Data Objects (`:data`)
- A variant type `Expr` is a prefix-object marked with a `:data-header (params...)` leaf whose constructors are individual named child slots (`Expr.Const`, `Expr.Add`, `Expr.Mul`, ...) carrying `SlotBody::CtorDecl`.
- **Open self-recursion**: Inside `Expr`, `.` (`depth = 0, path = []`) refers to this data type itself.
- **Data type inheritance**: A new type `ExtExpr` can inherit `^Expr` (`(:extend ExtExpr (:add-parent ^Expr) (:introduce Div : (:ctor ($ .) ($ .))))`), automatically inheriting all constructors of `Expr` with their recursive self-type `.` rebound to `ExtExpr` while leaving `Expr` untouched!
- **Monotonic diamond extension**: Independent branches adding `Expr.Div` and `Expr.Mod` merge cleanly.
- **Non-monotonic removal**: `(:remove Expr.Mul)` retracts `Mul` (and QTT catches any stale constructor call or match arm).
- **Name-based construction & matching**: `(:ctor Expr.Add $a $b)` and `(:match $e Expr (:arm Add ($x $y) ...))` never rely on fragile numeric tags; `glam-obj` assigns deterministic kernel tags by canonical sorted constructor name at resolution time.

### Open Record / Struct Objects (`:struct`) & Polymorphic `:with`
- A record schema `Rv64State` is a prefix-object marked with a `:struct-header` leaf whose fields are individual named child slots (`Rv64State.ra`, `Rv64State.sp`, ...), supporting inheritance (`(:extend TracedState (:add-parent ^Rv64State) (:introduce cycles : (:field ^Expr)))`), diamond ghost-field additions, and non-monotonic `(:remove ...)` field retraction.
- **Polymorphic functional update (`:with`)**: `(:with Rv64State $st (sp $new_sp) (mem $mem2))` elaborates against `Rv64State`'s final resolved field set, preserving all untouched fields (including downstream ghost fields unknown to the base module!).

---

## 5. Two-Part Slot Hashes & Two-Mode QTT Checking

- **`InterfaceHash`**: Contract/type (or resolved `:data`/`:struct` schema) hash; opaque default dependency for `O(1)` incremental reuse.
- **`ImplHash`**: Concrete body/elaboration hash; opted into via `(:unfold ...)` or checked for runtime evaluation cones (`eval_cone_hash`).
- **Two-Mode Checking**: Contract-preserving overrides stay on the `O(1)` modular fast path; `replace` / schema changes re-check only affected dependents while preserving Absolute Control.

---

## 6. Subjective Abstraction, Substructural Disciplines & Second-Class Trait Bundles

- **Object-Scoped Subjective Opacity & Structural Read-Only Borrows (`&T`)**: Substructural guarantees require that consumer code cannot inspect and clone raw representations behind the producer's back. An `:opaque` `:data` or `:struct` schema (with resource discipline `:linear` for undischarged obligations or `:unique` for alias-free in-place mutation) exposes its constructors/fields **only** inside `(:extend T ...)` (methods directly extending `T`, which may expose `drop`, `clone`, or `O(1)` `freeze` -> `ω`). Outside `T`, consumers see an abstract interface unless a system-level client explicitly opts into `:unfold T` (recorded in `ReadDep::Impl` and controllable via `EdgeMap`/Inverted Access Control). Read-only inspection of both `:unique` and `:linear` values is enforced **structurally** via a distinct second-class read-only type `BorrowTy(T)` (`(:borrow !x as &rx in body)` and single-call sugar `(obs &!x)`): `!x` is lexically masked during the borrow, mutators/consumers require owned `!T`, matching `&T` inside `(:extend T ...)` yields only `&FieldTy`, and second-class enforcement prevents `&rx` from escaping its lexical scope (zero `'a` lifetime annotations, guaranteeing bit-for-bit immutability at every intermediate execution step rather than merely `final == initial`).
- **Second-Class Object-Based Traits (Method Bundles)**: Algebras and capability interfaces (`Monoid`, `CommutativeMonoid`, `JoinSemilattice`, `Reversible`, `CursorOps`) are ordinary open prefix-object protocols (with `:abstract` types, methods, and `0`-erased law slots)—eliminating global coherence/orphan rules so multiple instances (e.g., `U64Sum`, `U64Prod`, `U64Max`) coexist and remain deeply overridable. Passing a trait bundle to a second-class function desugars/flattens at elaboration time into flat second-class function, type, and erased-proof parameters—zero escaping closures and zero runtime vtable overhead.
