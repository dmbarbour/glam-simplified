import GlamKernel.Usage
import GlamKernel.Sort

/-!
# Indexed Inductives (GADTs), `Prop` Subsingleton Elimination, `indicesDisjoint`,
  Higher-Order `RecGuard`, and 0-Arm Linear Discharge (`Phase T1`)

Exact Lean 4 formalization of the Phase T1 soundness invariants added to
`crates/glam-kernel/src/check.rs`:
1. `allowsLargeElim`: CIC / Lean 4 subsingleton elimination criterion (0 ctors like
   `Empty`, OR 1 ctor whose every field is either `Prop`-sorted or uniquely pinned as a
   bare variable in `ret_indices`, like `Acc` / `EqF`). Proves `Empty`/`EqF`/`Acc` pass,
   `PropExists`/`PropOr` fail, and any large-eliminating `Prop` inductive preserves proof
   irrelevance (uniqueness of non-`Prop` payloads given fixed indices).
2. `indicesDisjoint`: sound head-disjointness refutation for GADT absurd-arm omission,
   explicitly requiring `!isProp` on `Ctor` heads so proof-irrelevant `Prop` constructors
   (`Or.Inl` vs `Or.Inr`) are never falsely refuted.
3. `isRecursiveFieldTy` & `GlamAcc` / `GlamAccRec`: models `RecGuard`'s uninstantiated
   recursive-field check (`Pi ..., DataTy(rec_ind_name, ...)`) blocking impredicative
   `Prop` `PBox` exploits while certifying well-foundedness of higher-order `Acc` subterms.
4. `zeroArmDischarge`: proves that 0-arm unreachable matches soundly discharge outer
   `Usage.one` linear obligations under `UsageVec.joinBranch`.
-/

namespace GlamKernel

namespace IndexedInductive

-- ============================================================================
-- 1. Subsingleton Large Elimination (`allowsLargeElim` in `check.rs`)
-- ============================================================================

/-- Abstract specification of one constructor field for large-elimination analysis. -/
structure FieldSpec where
  isPropField : Bool
  /-- De Bruijn index of this field in constructor return-index scope (`k - 1 - fi`). -/
  varIdx : Nat
  deriving DecidableEq, Repr

/-- Abstract constructor specification: fields + bare-variable `ret_indices` pins. -/
structure CtorSpec where
  fields : List FieldSpec
  /-- Bare variable indices appearing directly as entries of `ret_indices`. -/
  pinnedRetVars : List Nat
  deriving DecidableEq, Repr

/-- Abstract inductive family specification mirroring `InductiveDecl` in `check.rs`. -/
structure IndSpec where
  isProp : Bool
  mode   : ResourceMode
  ctors  : List CtorSpec
  deriving DecidableEq, Repr

/-- Exact Lean 4 mirror of `InductiveDecl::allows_large_elim` (`check.rs`):
    non-`Prop` inductives always allow large elim; `Prop` inductives allow large elim iff
    they have 0 ctors (`Empty`), OR 1 ctor where every field is either `Prop`-sorted or
    uniquely pinned as a bare `Var` in `ret_indices` (`Acc`, `EqF`, `And`). -/
def allowsLargeElim (d : IndSpec) : Bool :=
  if !d.isProp then true
  else match d.ctors with
  | [] => true
  | [c] => c.fields.all (fun f => f.isPropField || c.pinnedRetVars.contains f.varIdx)
  | _ => false

/-- `Prop` inductives must be unrestricted (`check.rs`: `register_inductive_group`). -/
def propModeWf (d : IndSpec) : Prop :=
  d.isProp = true → d.mode = .unr

-- Canonical examples & negative controls

def emptySpec : IndSpec := { isProp := true, mode := .unr, ctors := [] }
def eqfSpec : IndSpec := { isProp := true, mode := .unr, ctors := [{ fields := [], pinnedRetVars := [] }] }
def accSpec : IndSpec :=
  { isProp := true, mode := .unr,
    ctors := [{
      fields := [{ isPropField := false, varIdx := 1 }, { isPropField := true, varIdx := 0 }],
      pinnedRetVars := [1]
    }] }
def propExistsSpec : IndSpec :=
  { isProp := true, mode := .unr,
    ctors := [{
      fields := [{ isPropField := false, varIdx := 1 }, { isPropField := true, varIdx := 0 }],
      pinnedRetVars := []
    }] }
def propOrSpec : IndSpec :=
  { isProp := true, mode := .unr,
    ctors := [
      { fields := [{ isPropField := true, varIdx := 0 }], pinnedRetVars := [] },
      { fields := [{ isPropField := true, varIdx := 0 }], pinnedRetVars := [] }
    ] }

theorem empty_allows_large_elim : allowsLargeElim emptySpec = true := rfl
theorem eqf_allows_large_elim : allowsLargeElim eqfSpec = true := rfl
theorem acc_allows_large_elim : allowsLargeElim accSpec = true := rfl
theorem prop_exists_forbids_large_elim : allowsLargeElim propExistsSpec = false := rfl
theorem prop_or_forbids_large_elim : allowsLargeElim propOrSpec = false := rfl

/-- Semantic proof-irrelevance soundness of `allowsLargeElim`:
    Suppose a `Prop` inductive `d` satisfies `allowsLargeElim d = true`, and two values
    inhabit `d` at the SAME concrete index vector (with constructors `ci1, ci2` and
    field valuations `env1, env2` agreeing on every `pinnedRetVars` entry). Then
    `ci1 = ci2` and for every non-`Prop` field `f`, `env1 f.varIdx = env2 f.varIdx`,
    so large elimination into `Type u` cannot distinguish proof-irrelevant witnesses! -/
theorem large_elim_preserves_proof_irrelevance {α : Type}
    (d : IndSpec) (hProp : d.isProp = true) (hAllow : allowsLargeElim d = true)
    (ci1 ci2 : Nat) (h1 : ci1 < d.ctors.length) (h2 : ci2 < d.ctors.length)
    (env1 env2 : Nat → α)
    (hPins : ∀ v, v ∈ (d.ctors[ci1]'h1).pinnedRetVars → env1 v = env2 v) :
    ci1 = ci2 ∧
    ∀ f ∈ (d.ctors[ci1]'h1).fields, f.isPropField = false → env1 f.varIdx = env2 f.varIdx := by
  cases d with
  | mk isProp mode ctors =>
    simp only at hProp h1 h2 hPins ⊢
    subst hProp
    unfold allowsLargeElim at hAllow
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hAllow
    cases ctors with
    | nil => cases h1
    | cons c rest =>
      cases rest with
      | nil =>
        have hci1 : ci1 = 0 := by simp at h1; omega
        have hci2 : ci2 = 0 := by simp at h2; omega
        subst hci1; subst hci2
        refine ⟨rfl, ?_⟩
        intro f hf hNotProp
        simp only [List.getElem_cons_zero] at hPins hf ⊢
        simp only [List.all_eq_true, Bool.or_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hAllow
        rcases hAllow f hf with hp | hpin
        · rw [hNotProp] at hp; cases hp
        · exact hPins f.varIdx hpin
      | cons c2 rest2 =>
        simp at hAllow

-- ============================================================================
-- 2. Sound Head-Disjointness (`indicesDisjoint` in `check.rs`)
-- ============================================================================

/-- Canonical value-head model for `indices_disjoint` (`check.rs`). -/
inductive IndexHead where
  | var (idx : Nat)
  | ctor (indName : String) (isPropInd : Bool) (ctorIdx : Nat) (args : List IndexHead)
  | boolVal (b : Bool)
  | intVal (width : Nat) (val : Nat)
  | strVal (s : String)
  | pair (fst snd : IndexHead)
  | other
  deriving Repr

mutual
/-- Exact Lean 4 mirror of `indices_disjoint` (`check.rs`), including the critical
    `!isPropInd` guard blocking false disjointness of `Prop` constructors (`Or.Inl`/`Inr`). -/
def indicesDisjoint : IndexHead → IndexHead → Bool
  | .var _, _ => false
  | _, .var _ => false
  | .ctor d1 p1 c1 f1, .ctor d2 p2 c2 f2 =>
    if d1 == d2 && !p1 && !p2 then
      if c1 != c2 then true
      else if f1.length == f2.length then
        indicesDisjointList f1 f2
      else false
    else false
  | .boolVal a, .boolVal b => a != b
  | .intVal w1 x, .intVal w2 y => w1 == w2 && (x % (2 ^ w1) != y % (2 ^ w2))
  | .strVal a, .strVal b => a != b
  | .pair a1 b1, .pair a2 b2 => indicesDisjoint a1 a2 || indicesDisjoint b1 b2
  | _, _ => false

def indicesDisjointList : List IndexHead → List IndexHead → Bool
  | [], [] => false
  | x :: xs, y :: ys => indicesDisjoint x y || indicesDisjointList xs ys
  | _, _ => false
end

/-- Ground semantic values (with `Prop` constructors collapsed to a single proof-irrelevant
    point `propUnit`, matching definitional proof irrelevance in `glam-kernel`). -/
inductive GroundVal where
  | propUnit (indName : String)
  | dataCtor (indName : String) (ctorIdx : Nat) (args : List GroundVal)
  | boolVal (b : Bool)
  | intVal (width : Nat) (normVal : Nat)
  | strVal (s : String)
  | pair (fst snd : GroundVal)
  | opaque
  deriving Repr

mutual
/-- Interpretation of an `IndexHead` under ANY substitution `σ : Nat → GroundVal`. -/
def evalHead (σ : Nat → GroundVal) : IndexHead → GroundVal
  | .var i => σ i
  | .ctor d p c args =>
    if p then .propUnit d
    else .dataCtor d c (evalHeadList σ args)
  | .boolVal b => .boolVal b
  | .intVal w v => .intVal w (v % (2 ^ w))
  | .strVal s => .strVal s
  | .pair a b => .pair (evalHead σ a) (evalHead σ b)
  | .other => .opaque

def evalHeadList (σ : Nat → GroundVal) : List IndexHead → List GroundVal
  | [] => []
  | x :: xs => evalHead σ x :: evalHeadList σ xs
end

mutual
/-- Soundness of `indicesDisjoint`: whenever `indicesDisjoint a b = true`, NO variable
    instantiation `σ` can make `a` and `b` denote the same ground value! -/
theorem indicesDisjoint_sound (a b : IndexHead) (h : indicesDisjoint a b = true)
    (σ : Nat → GroundVal) : evalHead σ a ≠ evalHead σ b := by
  cases a with
  | var _ => cases b <;> simp [indicesDisjoint] at h
  | other => cases b <;> simp [indicesDisjoint] at h
  | boolVal x =>
    cases b <;> simp [indicesDisjoint] at h
    rename_i y
    simp [evalHead, h]
  | intVal w1 x =>
    cases b <;> simp [indicesDisjoint] at h
    rename_i w2 y
    rcases h with ⟨hw, hv⟩
    subst hw
    simp [evalHead, hv]
  | strVal s1 =>
    cases b <;> simp [indicesDisjoint] at h
    rename_i s2
    simp [evalHead, h]
  | pair a1 a2 =>
    cases b <;> simp [indicesDisjoint] at h
    rename_i b1 b2
    intro heq
    simp [evalHead] at heq
    rcases h with h1 | h2
    · exact indicesDisjoint_sound a1 b1 h1 σ heq.1
    · exact indicesDisjoint_sound a2 b2 h2 σ heq.2
  | ctor d1 p1 c1 f1 =>
    cases b <;> simp [indicesDisjoint] at h
    rename_i d2 p2 c2 f2
    rcases h with ⟨⟨⟨hd, hp1⟩, hp2⟩, hrest⟩
    subst hd
    simp [evalHead, hp1, hp2]
    by_cases hc : c1 = c2
    · subst hc
      simp at hrest
      rcases hrest with ⟨_, hlist⟩
      intro _ heq
      exact indicesDisjointList_sound f1 f2 hlist σ heq
    · intro heq _
      exact hc heq

theorem indicesDisjointList_sound (xs ys : List IndexHead)
    (h : indicesDisjointList xs ys = true) (σ : Nat → GroundVal) :
    evalHeadList σ xs ≠ evalHeadList σ ys := by
  cases xs with
  | nil => cases ys <;> simp [indicesDisjointList] at h
  | cons x xt =>
    cases ys with
    | nil => simp [indicesDisjointList] at h
    | cons y yt =>
      simp [indicesDisjointList] at h
      intro heq
      simp [evalHeadList] at heq
      rcases h with hx | hxt
      · exact indicesDisjoint_sound x y hx σ heq.1
      · exact indicesDisjointList_sound xt yt hxt σ heq.2
end

/-- Negative control: constructors of a `Prop` inductive (`Or.Inl` vs `Or.Inr`) are NEVER
    treated as disjoint by `indicesDisjoint`, preserving proof irrelevance. -/
theorem prop_ctors_never_disjoint (d : String) (c1 c2 : Nat) (f1 f2 : List IndexHead) :
    indicesDisjoint (.ctor d true c1 f1) (.ctor d true c2 f2) = false := by
  unfold indicesDisjoint
  simp

-- ============================================================================
-- 3. Higher-Order `RecGuard` (`isRecursiveFieldTy` & `Acc` Well-Foundedness)
-- ============================================================================

/-- Uninstantiated constructor field type skeleton checked by `is_recursive_field_ty`
    in `crates/glam-kernel/src/check.rs`. -/
inductive FieldTySkel where
  | paramVar (idx : Nat)
  | dataTy (name : String)
  | pi (dom cod : FieldTySkel)
  | other
  deriving DecidableEq, Repr

/-- Exact Lean 4 mirror of `is_recursive_field_ty` (`check.rs`): returns `true` ONLY when
    the uninstantiated constructor field type peels `Pi` binders to `DataTy(recIndName)`. -/
def isRecursiveFieldTy (recIndName : String) : FieldTySkel → Bool
  | .dataTy name => name == recIndName
  | .pi _ cod => isRecursiveFieldTy recIndName cod
  | .paramVar _ | .other => false

/-- `Acc.AccIntro`'s higher-order field `∀ y, r y x → Acc A r y` IS a valid recursive field. -/
theorem acc_field_is_recursive :
    isRecursiveFieldTy "Acc" (.pi .other (.pi .other (.dataTy "Acc"))) = true := rfl

/-- Negative control (`PBox` impredicative `Prop` exploit): a polymorphic field `x : A`
    where `A` is a parameter variable (`paramVar 0`) is NEVER treated as recursive,
    even if `A` is later instantiated with `∀ X, PBox X → PBox X`! -/
theorem pbox_param_not_recursive (indName : String) (paramIdx : Nat) :
    isRecursiveFieldTy indName (.paramVar paramIdx) = false := rfl

/-- Higher-order well-founded accessibility tree `GlamAcc r x`, modeling `stdlib/wf.glam`'s
    `Acc` inductive; proves directly in Lean 4 (0 axioms!) that the higher-order subterm
    relation `h y p < AccIntro x h` accepted by `RecGuard` eliminates soundly into `Type`! -/
inductive GlamAcc {α : Type} (r : α → α → Prop) : α → Prop where
  | intro (x : α) (h : ∀ y, r y x → GlamAcc r y) : GlamAcc r x

/-- Large-eliminating recursor over `GlamAcc`, matching `stdlib/wf.glam`'s `wf_fix`! -/
noncomputable def GlamAccRec {α : Type} {r : α → α → Prop} {P : α → Type}
    (step : ∀ x, (∀ y, r y x → P y) → P x) :
    ∀ x, GlamAcc r x → P x :=
  fun x a => @GlamAcc.rec α r (fun z _ => P z) (fun z _ ih => step z ih) x a

/-- Equational reduction rule matching `whnf_app` on saturated indexed `Term::Rec`
    over `Acc` (`GlamAccRec step x (intro x h) = step x (fun y hy => GlamAccRec step y (h y hy))`). -/
theorem glam_acc_rec_beta {α : Type} {r : α → α → Prop} {P : α → Type}
    (step : ∀ x, (∀ y, r y x → P y) → P x)
    (x : α) (h : ∀ y, r y x → GlamAcc r y) :
    GlamAccRec step x (.intro x h) = step x (fun y hy => GlamAccRec step y (h y hy)) := rfl

-- ============================================================================
-- 4. 0-Arm Unreachable Match Polymorphic Absurd Usage (`check.rs`, `R1V-S1-04`)
-- ============================================================================

/-- Usage vector augmented with `absurd : Bool` tracking strict ex-falso execution paths
    (exact mirror of `UsageVec { uses, absurd }` in `crates/glam-kernel/src/usage.rs`). -/
structure AbsurdUsageVec where
  uses   : UsageVec
  absurd : Bool
  deriving DecidableEq, Repr

/-- Checks compatibility of an absurd branch (`u_absurd`) joined with a live sibling (`u_live`)
    (`join_absurd_with_live` in `check.rs`, `R2V-S1-02`):
    - `Usage.zero` locals can NEVER be used at runtime (`ua == .zero`),
    - `Usage.one` locals can NEVER be duplicated (`ua != .many`) or silently captured when unused
      in the live sibling (`ul == .zero → ua == .zero`). -/
def absurdCompatibleLive : List Usage → UsageVec → UsageVec → Bool
  | [], [], [] => true
  | m :: ms, ua :: uas, ul :: uls =>
    let ok :=
      match m with
      | .zero => ua == .zero
      | .one  => ua != .many && !(ul == .zero && ua != .zero)
      | .many => true
    ok && absurdCompatibleLive ms uas uls
  | _, _, _ => false

/-- Exact Lean 4 mirror of `join_branch_usages` (`check.rs`, `R1V-S1-04`, hardened `R2V-S1-02`).
    Merges with `Usage.max` so second-class `&T`/`Comp` captures in absurd branches never vanish! -/
def joinBranchAbsurd (mults : List Usage) (u1 u2 : AbsurdUsageVec) : Option AbsurdUsageVec :=
  match u1.absurd, u2.absurd with
  | true, false  =>
    if absurdCompatibleLive mults u1.uses u2.uses then
      some { uses := List.zipWith Usage.max u2.uses u1.uses, absurd := false }
    else none
  | false, true  =>
    if absurdCompatibleLive mults u2.uses u1.uses then
      some { uses := List.zipWith Usage.max u1.uses u2.uses, absurd := false }
    else none
  | true, true   =>
    if u1.uses.length == u2.uses.length then
      some { uses := List.zipWith Usage.max u1.uses u2.uses, absurd := true }
    else none
  | false, false =>
    (UsageVec.joinBranch mults u1.uses u2.uses).map (fun u => { uses := u, absurd := false })

/-- Exact Lean 4 mirror of `check_mult_absurd`: when `absurd = true`, an unconsumed linear
    binding (`Zero`) is discharged by ex-falso, while duplication (`Many`) is STILL rejected! -/
def checkMultAbsurd (declared consumed : Usage) (absurd : Bool) : Bool :=
  if absurd && declared == .one && consumed == .zero then true
  else declared.allows consumed

/-- Polymorphic absurd branch joins with a compatible live sibling, preserving `Usage.max`
    (so second-class `&T`/`Comp` captures are never dropped while ex-falso still discharges
    live linear consumptions). -/
theorem zero_arm_discharge_joins_live (mults : List Usage)
    (u_live : UsageVec) (u_absurd : UsageVec)
    (hCompat : absurdCompatibleLive mults u_absurd u_live = true) :
    joinBranchAbsurd mults { uses := u_live, absurd := false } { uses := u_absurd, absurd := true } =
      some { uses := List.zipWith Usage.max u_live u_absurd, absurd := false } := by
  simp [joinBranchAbsurd, hCompat]

/-- Joining an absurd branch with a live sibling NEVER drops a non-zero capture (`R2V-S1-02`). -/
theorem absurd_join_preserves_capture (ul ua : Usage) (h : ua ≠ .zero) :
    Usage.max ul ua ≠ .zero := by
  cases ul <;> cases ua <;> simp_all [Usage.max]

/-- An absurd branch NEVER permits runtime use of an erased `Usage.zero` local (`R2V-S1-02`). -/
theorem absurd_forbids_zero_runtime_use (ua ul : Usage) (ms uas uls : List Usage)
    (h : ua ≠ .zero) :
    absurdCompatibleLive (.zero :: ms) (ua :: uas) (ul :: uls) = false := by
  cases ua <;> simp_all [absurdCompatibleLive]

/-- An absurd branch NEVER hides a `Usage.one` consumption when the live sibling is `Usage.zero` (`R2V-S1-02`). -/
theorem absurd_forbids_hidden_linear_capture (ms uas uls : List Usage) :
    absurdCompatibleLive (.one :: ms) (.one :: uas) (.zero :: uls) = false := by
  rfl

/-- Absurd ex-falso NEVER permits linear duplication (`Usage.one` with `Usage.many`). -/
theorem absurd_forbids_linear_duplication (absurd : Bool) :
    checkMultAbsurd .one .many absurd = false := by
  cases absurd <;> rfl

/-- Zero-scaled (erased) subterms and suspended closures (`Lam`/`Rec`/`LazyVal`) cannot
    discharge outer linear obligations because `absurd` is reset to `false`. -/
theorem non_absurd_forbids_linear_drop :
    checkMultAbsurd .one .zero false = false := rfl

end IndexedInductive

end GlamKernel
