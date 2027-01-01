import GlamKernel.Usage

/-!
# Stratified Universe Sorts (`GlamSort`)

Exact 1-to-1 Lean 4 formalization of `glam_kernel::usage::Sort` and `pi_sort`/`sigma_sort`
from `crates/glam-kernel/src/{usage.rs, check.rs}`:
- `prop`: proof-irrelevant erased propositions (isolated under subsorting)
- `val u m`: first-order, borrow-free value types at level `u` with resource mode `m`
- `comp u m`: second-class computation / function types (`Pi` returning non-`Prop` or
  capturing substructural resources) indexed by resource mode `m` (`R15-S1-01`/`R15-S1-02`)
- `borrow u`: second-class non-escaping borrow types (`&T`, isolated under subsorting)

Proves the partial order, join-semilattice, universal `ResourceMode` monotonicity
(`mode_mono`), downward-closure, and stratification-isolation theorems that justify
replacing ad-hoc post-hoc AST crawlers with stratified sorts.
-/

namespace GlamKernel

/-- Stratified universe sort mirroring `glam_kernel::usage::Sort`. -/
inductive GlamSort where
  | prop
  | val (u : Nat) (m : ResourceMode)
  | comp (u : Nat) (m : ResourceMode)
  | borrow (u : Nat)
  deriving DecidableEq, Repr, Inhabited

namespace GlamSort

def type0 : GlamSort := .val 0 .unr

/-- Subsorting partial order `s1 <: s2`:
    - `prop <: prop`
    - `val u m1 <: val u m2` iff `m1 ⊆ m2`
    - `val u m1 <: comp u m2` iff `m1 ⊆ m2` (`R15-S1-01`: never erases linearity/uniqueness)
    - `comp u m1 <: comp u m2` iff `m1 ⊆ m2` (`R15-S1-02`: `Fn <: FnOnce`)
    - `borrow u <: borrow u` -/
def sub : GlamSort → GlamSort → Bool
  | .prop, .prop => true
  | .val u1 m1, .val u2 m2 => decide (u1 = u2) && m1.sub m2
  | .val u1 m1, .comp u2 m2 => decide (u1 = u2) && m1.sub m2
  | .comp u1 m1, .comp u2 m2 => decide (u1 = u2) && m1.sub m2
  | .borrow u1, .borrow u2 => decide (u1 = u2)
  | _, _ => false

/-- Least upper bound in the stratified sort partial order (when comparable). -/
def join : GlamSort → GlamSort → Option GlamSort
  | .prop, .prop => some .prop
  | .val u1 m1, .val u2 m2 => if u1 = u2 then some (.val u1 (m1.join m2)) else none
  | .val u1 m1, .comp u2 m2 => if u1 = u2 then some (.comp u1 (m1.join m2)) else none
  | .comp u1 m1, .val u2 m2 => if u1 = u2 then some (.comp u1 (m1.join m2)) else none
  | .comp u1 m1, .comp u2 m2 => if u1 = u2 then some (.comp u1 (m1.join m2)) else none
  | .borrow u1, .borrow u2 => if u1 = u2 then some (.borrow u1) else none
  | _, _ => none

def isProp : GlamSort → Bool
  | .prop => true
  | _ => false

def isBorrow : GlamSort → Bool
  | .borrow _ => true
  | _ => false

def isComp : GlamSort → Bool
  | .comp _ _ => true
  | _ => false

def isFirstOrder : GlamSort → Bool
  | .prop => true
  | .val _ _ => true
  | .comp _ _ => false
  | .borrow _ => false

def mode : GlamSort → ResourceMode
  | .val _ m => m
  | .comp _ m => m
  | .prop => .unr
  | .borrow _ => .unr

def level : GlamSort → Nat
  | .prop => 0
  | .val u _ => u
  | .comp u _ => u
  | .borrow u => u

/-- Universe sort of the sort term `Term.sort s` itself (`Sort::sort_of_sort`). -/
def sortOf : GlamSort → GlamSort
  | .prop => .val 0 .unr
  | .val u _ => .val (u + 1) .unr
  | .comp u _ => .comp (u + 1) .unr
  | .borrow u => .borrow (u + 1)

/-- Sort of `Pi (fnMode, mult x : A) -> B` (`pi_sort` in `check.rs`). -/
def piSort (fnMode : ResourceMode) (s1 s2 : GlamSort) : GlamSort :=
  if s2.isProp && !s1.isBorrow && !fnMode.isSubstructural then
    .prop
  else
    .comp (Nat.max s1.level s2.level) fnMode

/-- Sort of `Sigma (fstMult x : A) * B` (`sigma_sort` in `check.rs`). -/
def sigmaSort (fstMult : Usage) (s1 s2 : GlamSort) : GlamSort :=
  if s1.isProp && s2.isProp then
    .prop
  else
    let m1 := if fstMult == .zero then .unr else s1.mode
    .val (Nat.max s1.level s2.level) (m1.join s2.mode)

-- Partial order laws

theorem sub_refl (s : GlamSort) : s.sub s = true := by
  cases s with
  | prop => rfl
  | val u m => simp [sub, ResourceMode.sub_refl]
  | comp u m => simp [sub, ResourceMode.sub_refl]
  | borrow u => simp [sub]

theorem sub_trans {a b c : GlamSort} :
    a.sub b = true → b.sub c = true → a.sub c = true := by
  cases a <;> cases b <;> cases c <;> simp [sub]
  · rintro rfl h1 rfl h2; exact ⟨rfl, ResourceMode.sub_trans h1 h2⟩
  · rintro rfl h1 rfl h2; exact ⟨rfl, ResourceMode.sub_trans h1 h2⟩
  · rintro rfl h1 rfl h2; exact ⟨rfl, ResourceMode.sub_trans h1 h2⟩
  · rintro rfl h1 rfl h2; exact ⟨rfl, ResourceMode.sub_trans h1 h2⟩
  · rintro rfl rfl; rfl

theorem sub_antisymm {a b : GlamSort} :
    a.sub b = true → b.sub a = true → a = b := by
  cases a <;> cases b <;> simp [sub]
  · rintro rfl h1 _ h2; exact ⟨rfl, ResourceMode.sub_antisymm h1 h2⟩
  · rintro rfl h1 _ h2; exact ⟨rfl, ResourceMode.sub_antisymm h1 h2⟩
  · rintro rfl _; rfl

-- Join-semilattice laws

theorem join_self (s : GlamSort) : s.join s = some s := by
  cases s with
  | prop => rfl
  | val _ _ => simp [join, ResourceMode.join_idem]
  | comp _ _ => simp [join, ResourceMode.join_idem]
  | borrow _ => simp [join]

theorem join_comm (a b : GlamSort) : a.join b = b.join a := by
  cases a <;> cases b <;> simp only [join] <;>
    first
    | rfl
    | (split <;> rename_i h
       · subst h; simp [ResourceMode.join_comm]
       · have h' : ¬ (_ = _) := Ne.symm h; simp [h'])

theorem join_some_left {a b c : GlamSort} (h : a.join b = some c) : a.sub c = true := by
  cases a <;> cases b <;> simp [join] at h
  · subst h; rfl
  · rcases h with ⟨rfl, rfl⟩; simp [sub, ResourceMode.sub_join_left]
  · rcases h with ⟨rfl, rfl⟩; simp [sub, ResourceMode.sub_join_left]
  · rcases h with ⟨rfl, rfl⟩; simp [sub, ResourceMode.sub_join_left]
  · rcases h with ⟨rfl, rfl⟩; simp [sub, ResourceMode.sub_join_left]
  · rcases h with ⟨rfl, rfl⟩; simp [sub]

theorem join_some_right {a b c : GlamSort} (h : a.join b = some c) : b.sub c = true := by
  rw [join_comm] at h
  exact join_some_left h

theorem join_lub {a b c : GlamSort} (h1 : a.sub c = true) (h2 : b.sub c = true) :
    ∃ j, a.join b = some j ∧ j.sub c = true := by
  cases a <;> cases b <;> cases c <;> simp [sub, join] at h1 h2 ⊢
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · subst h1; subst h2; exact ⟨_, ⟨rfl, rfl⟩, by simp⟩

-- Stratification & Isolation Theorems

theorem prop_isolated_left {s : GlamSort} : GlamSort.prop.sub s = true ↔ s = .prop := by
  cases s <;> simp [sub]

theorem prop_isolated_right {s : GlamSort} : s.sub .prop = true ↔ s = .prop := by
  cases s <;> simp [sub]

theorem borrow_isolated_left {u : Nat} {s : GlamSort} :
    (GlamSort.borrow u).sub s = true ↔ s = .borrow u := by
  cases s <;> simp [sub, eq_comm]

theorem borrow_isolated_right {u : Nat} {s : GlamSort} :
    s.sub (.borrow u) = true ↔ s = .borrow u := by
  cases s <;> simp [sub]

theorem firstOrder_downward_closed {s1 s2 : GlamSort}
    (hsub : s1.sub s2 = true) (hfo : s2.isFirstOrder = true) :
    s1.isFirstOrder = true := by
  cases s1 <;> cases s2 <;> simp [sub, isFirstOrder] at hsub hfo ⊢

theorem no_borrow_downward_closed {s1 s2 : GlamSort}
    (hsub : s1.sub s2 = true) (hnb : s2.isBorrow = false) :
    s1.isBorrow = false := by
  cases s1 <;> cases s2 <;> simp [sub, isBorrow] at hsub hnb ⊢

/-- **Universal Subsorting Resource-Mode Monotonicity (`R15-S1-01`):**
    subsorting across ALL sorts (including `Val <: Comp` and `Comp <: Comp`) is
    monotonic in `ResourceMode` — a substructural type (`LINEAR` / `UNIQUE`) can
    NEVER subsort to an unrestricted sort (neither `Val u UNR` nor `Comp u UNR`). -/
theorem mode_mono {s1 s2 : GlamSort} (hsub : s1.sub s2 = true) :
    s1.mode.sub s2.mode = true := by
  cases s1 <;> cases s2 <;> simp [sub, mode] at hsub ⊢
  · rfl
  · exact hsub.2
  · exact hsub.2
  · exact hsub.2
  · rfl

theorem substructural_val_not_sub_unr_comp {u1 u2 : Nat} {m1 : ResourceMode}
    (hsub : m1.isSubstructural = true) :
    (GlamSort.val u1 m1).sub (.comp u2 .unr) = false := by
  cases h : (GlamSort.val u1 m1).sub (.comp u2 .unr) with
  | false => rfl
  | true =>
    have hm := mode_mono h
    simp only [mode] at hm
    have hunr := (ResourceMode.sub_unr_iff m1).mp hm
    subst hunr
    cases hsub

theorem mode_mono_firstOrder {s1 s2 : GlamSort}
    (hsub : s1.sub s2 = true) (_hfo : s2.isFirstOrder = true) :
    s1.mode.sub s2.mode = true :=
  mode_mono hsub

/-- `Val(u, UNRESTRICTED)` is minimal in the subsort order, justifying
    `copy_status` Subject Reduction invariance in `check.rs`. -/
theorem val_unr_minimal {s : GlamSort} {u : Nat}
    (hsub : s.sub (.val u .unr) = true) :
    s = .val u .unr := by
  cases s with
  | val u1 m1 =>
    simp [sub] at hsub
    rcases hsub with ⟨rfl, hm⟩
    rw [(ResourceMode.sub_unr_iff m1).mp hm]
  | prop => cases hsub
  | comp _ _ => cases hsub
  | borrow _ => cases hsub

theorem piSort_never_borrow (fnMode : ResourceMode) (s1 s2 : GlamSort) :
    (piSort fnMode s1 s2).isBorrow = false := by
  unfold piSort; split <;> rfl

theorem piSort_nonprop_is_comp {fnMode : ResourceMode} {s1 s2 : GlamSort} (h : s2.isProp = false) :
    ∃ u, piSort fnMode s1 s2 = .comp u fnMode := by
  refine ⟨Nat.max s1.level s2.level, ?_⟩
  simp [piSort, h]

theorem piSort_from_borrow_is_comp {fnMode : ResourceMode} {s1 s2 : GlamSort}
    (h : s1.isBorrow = true) :
    ∃ u, piSort fnMode s1 s2 = .comp u fnMode := by
  refine ⟨Nat.max s1.level s2.level, ?_⟩
  simp [piSort, h]

theorem piSort_substructural_is_comp {fnMode : ResourceMode} {s1 s2 : GlamSort}
    (h : fnMode.isSubstructural = true) :
    piSort fnMode s1 s2 = .comp (Nat.max s1.level s2.level) fnMode := by
  simp [piSort, h]

theorem piSort_mode_sub (fnMode : ResourceMode) (s1 s2 : GlamSort) :
    fnMode.sub (piSort fnMode s1 s2).mode = true := by
  cases h : fnMode.isSubstructural with
  | false =>
    have hunr := (ResourceMode.isSubstructural_eq_false_iff fnMode).mp h
    subst hunr
    exact ResourceMode.unr_sub _
  | true =>
    rw [piSort_substructural_is_comp h]
    exact ResourceMode.sub_refl fnMode

theorem piSort_nonprop_not_firstOrder {fnMode : ResourceMode} {s1 s2 : GlamSort}
    (h : s2.isProp = false) :
    (piSort fnMode s1 s2).isFirstOrder = false := by
  rcases piSort_nonprop_is_comp (fnMode := fnMode) (s1 := s1) h with ⟨u, hu⟩
  rw [hu]; rfl

/-- **Prop Sort-Isolation for `Pi` Subtyping (`R17-S1-03`):**
    under the well-formedness rule that `Prop`-codomain `Pi` types carry unrestricted `fnMode`
    (`s2.isProp = true → fnMode.isSubstructural = false`), `piSort` is strictly monotonic
    with respect to `SubTy` (contravariant in domain sort `s1`, covariant in codomain sort `s2`
    and closure mode `fnMode`), and a `Prop`-sorted `Pi` can NEVER subtype a `Comp`-sorted `Pi`. -/
theorem piSort_sub_of_well_formed {fm1 fm2 : ResourceMode} {s1a s1b s2a s2b : GlamSort}
    (hfm : fm1.sub fm2 = true)
    (h1 : s1b.sub s1a = true)
    (h2 : s2a.sub s2b = true)
    (hwf2 : s2b.isProp = true → fm2.isSubstructural = false) :
    (piSort fm1 s1a s2a).sub (piSort fm2 s1b s2b) = true := by
  have h1_lvl : s1b.level = s1a.level := by
    cases s1b <;> cases s1a <;> simp [sub, level] at h1 ⊢ <;> omega
  have h2_lvl : s2a.level = s2b.level := by
    cases s2a <;> cases s2b <;> simp [sub, level] at h2 ⊢ <;> omega
  have h1_bor : s1b.isBorrow = s1a.isBorrow := by
    cases s1b <;> cases s1a <;> simp [sub, isBorrow] at h1 ⊢
  have h2_prop : s2a.isProp = s2b.isProp := by
    cases s2a <;> cases s2b <;> simp [sub, isProp] at h2 ⊢
  unfold piSort
  cases hp : s2b.isProp with
  | true =>
    have hfm2 : fm2.isSubstructural = false := hwf2 hp
    have hfm1 : fm1.isSubstructural = false := by
      cases h : fm1.isSubstructural with
      | false => rfl
      | true =>
        have hc := ResourceMode.isSubstructural_mono hfm h
        rw [hfm2] at hc; cases hc
    simp only [h2_prop, hp, h1_bor, hfm1, hfm2, Bool.not_false, Bool.and_true, Bool.true_and]
    cases s1a.isBorrow <;> simp [sub, h1_lvl, h2_lvl, hfm]
  | false =>
    simp only [h2_prop, hp, Bool.false_and, Bool.false_eq_true, ↓reduceIte, sub,
      h1_lvl, h2_lvl, decide_true, Bool.true_and, hfm]

theorem sigmaSort_isFirstOrder (m : Usage) (s1 s2 : GlamSort) :
    (sigmaSort m s1 s2).isFirstOrder = true := by
  unfold sigmaSort; split <;> rfl

theorem sigmaSort_never_borrow (m : Usage) (s1 s2 : GlamSort) :
    (sigmaSort m s1 s2).isBorrow = false := by
  unfold sigmaSort; split <;> rfl

theorem sigmaSort_preserves_substructural_snd {m : Usage} {s1 s2 : GlamSort}
    (h : s2.mode.isSubstructural = true) :
    (sigmaSort m s1 s2).mode.isSubstructural = true := by
  have hnp : s2.isProp = false := by
    cases s2 <;> simp [mode, isProp, ResourceMode.isSubstructural, ResourceMode.unr] at h ⊢
  unfold sigmaSort
  simp only [hnp, Bool.and_false, Bool.false_eq_true, ↓reduceIte, mode]
  exact ResourceMode.isSubstructural_mono (ResourceMode.sub_join_right _ _) h

theorem sigmaSort_preserves_substructural_fst {m : Usage} {s1 s2 : GlamSort}
    (hm : m ≠ .zero) (h : s1.mode.isSubstructural = true) :
    (sigmaSort m s1 s2).mode.isSubstructural = true := by
  have hnp : s1.isProp = false := by
    cases s1 <;> simp [mode, isProp, ResourceMode.isSubstructural, ResourceMode.unr] at h ⊢
  have hmz : (m == .zero) = false := by
    cases m <;> simp_all
  unfold sigmaSort
  simp only [hnp, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hmz, mode]
  exact ResourceMode.isSubstructural_mono (ResourceMode.sub_join_left _ _) h

theorem sortOf_firstOrder {s : GlamSort} (h : s.isFirstOrder = true) :
    (sortOf s).isFirstOrder = true := by
  cases s <;> simp [isFirstOrder, sortOf] at h ⊢

theorem sortOf_borrow_is_borrow (u : Nat) :
    (sortOf (.borrow u)).isBorrow = true := rfl

theorem sortOf_comp_not_firstOrder (u : Nat) (m : ResourceMode) :
    (sortOf (.comp u m)).isFirstOrder = false := rfl

end GlamSort

end GlamKernel
