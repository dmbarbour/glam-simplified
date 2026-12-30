# `glam` AI-Native Authoring Surface & Object-Level Verification Specs

This document specifies `glam`'s canonical, context-free S-expression authoring & viewing surface (`glam tx`, `glam view --src`), QTT-encoded local sigils, automatic read-footprint inference, and the reserved `META` sandbox.

---

## 1. Context-Free Sigil Grammar (`glam tx` & `glam view --src`)

Every token in `glam`'s canonical S-expression IR is **100% context-independent**: an AI agent or parser knows whether any atom is a builtin, local binder (with its exact QTT multiplicity), `final` slot, `prior` slot, enclosing-scope reference, or content hash from the token alone—eliminating keyword collisions and local-vs-slot shadowing bugs permanently.

| Token Form | Namespace / Semantics | Shadowing Rule |
|---|---|---|
| `:name` | Builtin keyword, type, or type-first `PrimOp` (`:lam`, `:let`, `:match`, `:ctor`, `:new`, `:with`, `:borrow`, `:try-alt`, `:speculate`, `:&`, `:using`, `:bundle`, `:alias`, `:auto`, `:_`, `:U64`, `:u64.add.wrap`, `:u64.add.exact`, `:u64.add.opt`, `:u64.add.carry`, `:u64.sub.borrow`, `:u64.mul.wide`, `:u64.cast.u32`, `:bool.and`, `:str.concat`, `:bytes.push-le.u32`, `:bytes.slice`, `:bytes.get`, `:bytes.eq`, `:dir-tabulate-lazy`, `:for-range-lin`, `:introduce`, `:override`, `:replace`, `:remove`, `:remove-tree`, `:extend`, `:data`, `:struct`, `:opaque`, `:linear`, `:unique`, `:tx`) | Reserved (future builtins can never collide with user slots) |
| `$name` | Local variable, **unrestricted (`ω` / `Usage::Many`)**; supports `$var.member` projection / trait-bundle member access | **Shadowing forbidden** |
| `!name` | Local variable, **linear (`1` / `Usage::One`)** | **Shadowing allowed** — ergonomic linear cursor rebinding (`!c` → `!c`); QTT guarantees the outer `!c` must be consumed by the RHS (zero silent leaks) |
| `~name` | Local variable, **erased (`0` / `Usage::Zero`)** (types / proofs) | **Shadowing forbidden** |
| `&name` | Second-class **structural read-only borrow** (`BorrowTy(T)`, `(:& T)`) over `:unique` or `:linear` values via `(:borrow !x as &rx in body)` or single-call sugar `(obs &!x)` inside `:let`/`:let*` (structurally forbids intermediate edits, never escapes lexical frame, zero `'a` lifetime annotations) | **Shadowing forbidden** |
| `.` | Current prefix-object itself (`final`, `depth = 0`, `path = []`) — e.g. open self-type inside `:data` | Object slot |
| `foo`, `a.b` | **`final`** slot at current prefix (`depth = 0`) | Object slot |
| `_foo`, `_a.b` | **`prior`** layer of slot at current prefix (`depth = 0`) | Prior C3 / sequential override layer |
| `^foo`, `^^foo` | **`final`** slot `1, 2, ...` enclosing prefix levels up (`depth = 1, 2, ...`) | Relative lexical depth (1 segment = 1 `^`) |
| `^_foo`, `^^_foo` | **`prior`** layer `1, 2, ...` enclosing prefix levels up | Relative lexical depth |
| `@<alg>:<hex>` | Crypto-agile content-addressed `SpecHash` reference (explicit algorithm required, e.g., `@blake3-256:<64-hex>`) | Global content address |
| `#x"..."`, `"..."` | Hex `Bytes` literal, UTF-8 `Str` literal | Literals |
| `42`, `7u32`, `-8i32` | Typed numeric literals (`U64` default, or `u8`/`u16`/`u32`/`u64`/`i8`/`i16`/`i32`/`i64` suffix) | Literals |

### Illustrative Transaction (`glam tx`)
```lisp
(:tx (:into main/wip/agent-1)
     (:expect-base <commit-hash>)
     (:message "open struct + linear cursor step")
  (:extend rv64
    (:struct State
      (ra : ^^Expr)
      (sp : ^^Expr)
      (mem : ^^Mem))

    (:data Cursor ()
      (MkCursor (! :Bytes) ($ ^State) ($ ^^PredList) ($ ^^VCList)))

    (:introduce alloc_frame : (:-> (! Cursor) Cursor) =
      (:lam (!c : Cursor)
        (:match !c Cursor Cursor
          (:arm MkCursor (!buf $st $path $vcs)
            (:let ($new_sp : ^Expr) (^logic.sub (:proj $st sp) (^logic.const ^abi.stack_align))
              (:let ($st2 : State) (:with State $st (sp $new_sp))
                (:let (!buf : :Bytes) (:bytes.push-le.u32 !buf (enc_addi 2u32 2u32 -16i32))
                  (:ctor Cursor.MkCursor !buf $st2 $path $vcs))))))))))
```

### Linear Threading, Structural Borrows & Second-Class Trait Bundles
- **Linear threading sugar (`:seq`)**: `(:seq (!c : Cursor) (op1 $a) (op2 $b))` desugars 1-to-1 into nested linear rebindings: `(:let (!c : Cursor) (op1 !c $a) (:let (!c : Cursor) (op2 !c $b) !c))`.
- **Subjective `:opaque` + `:linear` / `:unique` schemas**: `(:data :opaque :linear Obligation () (Mk ($ :U64)))` and `(:struct :opaque :unique MutBuf (count : :U64) (acc : :U64))` restrict construction (`:ctor`/`:new`), matching (`:match`), projection (`:proj`), and linear-safe update (`:with`) to `(:extend T ...)` unless a client explicitly opts into `(:unfold T)` (`ReadDep::Impl`).
- **Structural read-only borrows (`:&`, `:borrow`, `&!x`)**:
  - Block form: `(:let ($r : Ty) (:borrow !buf as &rb in (obs &rb)) cont)` or `(:borrow !buf as &rb ($r : Ty) obs cont)`.
  - Single-call sugar (in `:let` / `:let*`): `(:let ($n : :U64) (MutBuf.len &!buf) cont)`.
  - Speculative `(:try-alt primary fallback)` returns `(:prod :Bool T)`, permits `:linear` obligations (discharged identically in both branches) and `&T` borrows, and statically rejects capturing owned `:unique` handles.
  - Speculative delta sugar `(:speculate !target as &rt with (!d : DeltaTy) init_delta primary fallback ($ok !win) commit_body)` elaborates directly to `Borrow` + `TryAlt` + `LetPair` (`0` kernel LOC), lending `!target` read-only while giving each branch a fresh `:unique` delta backed by `O(1)` bump-arena rewind on failure.
- **Second-class object-based trait bundles (`:using`, `:bundle`)**:
  - Declare `(:using $m : TraitPath)` in `:pi`/`:lam` telescopes (accessing members via `$m.Carrier`, `$m.op`, `$m.law_assoc`, forwarding via `(:bundle TraitPath $m)`), and pass any matching prefix-object instance via `(:bundle TraitPath InstPath)`. Flattened at elaboration time in `glam-obj` (`0` kernel LOC, zero runtime vtables, zero orphan rules).

---

## 2. Automatic `Interface` Footprints + Explicit `:unfold`

- Every `final` slot reference (`foo`, `^bar`) automatically records `ReadDep::Interface { depth, path }`; every `prior` reference (`_foo`, `^_bar`) records `ReadDep::PriorInterface { depth, path }`.
- Transparent `ImplHash` dependencies are opted into explicitly with `(:unfold foo)` / `(:unfold _foo)`, recording `ReadDep::Impl` / `ReadDep::PriorImpl`.
- Struct/data type references (`$st : Rv64State`, `(:with Rv64State ...)`, `(:ctor Expr.Add ...)`) record schema dependencies automatically so extending or retracting fields/variants invalidates only dependent slots.

---

## 3. Reserved `META` Sandbox vs. Top-Level Entry Conventions

All auxiliary metadata attached to any object or slot lives under the reserved `META` segment so future system extensions never collide with user namespaces:
- `<slot>.META.doc.{summary,tags}`, `<slot>.META.view.html`
- `<slot>.META.proof.<name>` (`VCList` / `(:Data ...)` / `:Prop` / `:Eq` / legacy `:Str`)
- `<slot>.META.tactic.<name>`
- `<slot>.META.mutant.<name>`: `(:mutant [(:expect-qtt) | (:expect-proof <slot>...) | (:expect-vc <slot> "<vc-name>")] <delta>...)`

**Top-level non-metadata entrypoints:**
- Primary top-level targets live outside `META`:
  - **`asm.result`** — default assembly output (`:Dir`/`:Bytes`) for `glam extract` (overridable via `--target <slot>` / `-t <slot>`, with surgical lazy single-file extraction via `--entry <rel/path>` / `-e <rel/path>`).
  - **`conf.*`** — top-level namespace for user/host configuration objects (`conf.cli.<macro>`, `conf.view.*`, `conf.shell.*`, `conf.solver.*`, `conf.accel.*`), keeping extensions collision-free without mislabeling configuration as metadata.
