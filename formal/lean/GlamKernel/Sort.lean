import GlamKernel.Usage

/-!
# Stratified Universe Sorts (`GlamSort`)

Exact 1-to-1 Lean 4 formalization of `glam_kernel::usage::Sort` and `pi_sort`/`sigma_sort`
from `crates/glam-kernel/src/{usage.rs, check.rs}`:
- `prop`: proof-irrelevant erased propositions (isolated under subsorting)
- `val u m`: first-order, borrow-free value types at level `u` with resource mode `m`
- `comp u`: second-class computation / function types (`Pi` returning non-`Prop`)
- `borrow u`: second-class non-escaping borrow types (`&T`, isolated under subsorting)

Proves the partial order, join-semilattice, downward-closure, and stratification-isolation
theorems that justify replacing ad-hoc post-hoc AST crawlers with stratified sorts.
-/

namespace GlamKernel

/-- Stratified universe sort mirroring `glam_kernel::usage::Sort`. -/
inductive GlamSort where
  | prop
  | val (u : Nat) (m : ResourceMode)
  | comp (u : Nat)
  | borrow (u : Nat)
  deriving DecidableEq, Repr, Inhabited

namespace GlamSort

def type0 : GlamSort := .val 0 .unr

/-- Subsorting partial order `s1 <: s2`:
    - `prop <: prop`
    - `val u m1 <: val u m2` iff `m1 ⊆ m2`
    - `val u _ <: comp u` and `comp u <: comp u`
    - `borrow u <: borrow u` -/
def sub : GlamSort → GlamSort → Bool
  | .prop, .prop => true
  | .val u1 m1, .val u2 m2 => decide (u1 = u2) && m1.sub m2
  | .val u1 _, .comp u2 => decide (u1 = u2)
  | .comp u1, .comp u2 => decide (u1 = u2)
  | .borrow u1, .borrow u2 => decide (u1 = u2)
  | _, _ => false

/-- Least upper bound in the stratified sort partial order (when comparable). -/
def join : GlamSort → GlamSort → Option GlamSort
  | .prop, .prop => some .prop
  | .val u1 m1, .val u2 m2 => if u1 = u2 then some (.val u1 (m1.join m2)) else none
  | .val u1 _, .comp u2 => if u1 = u2 then some (.comp u1) else none
  | .comp u1, .val u2 _ => if u1 = u2 then some (.comp u1) else none
  | .comp u1, .comp u2 => if u1 = u2 then some (.comp u1) else none
  | .borrow u1, .borrow u2 => if u1 = u2 then some (.borrow u1) else none
  | _, _ => none

def isProp : GlamSort → Bool
  | .prop => true
  | _ => false

def isBorrow : GlamSort → Bool
  | .borrow _ => true
  | _ => false

def isComp : GlamSort → Bool
  | .comp _ => true
  | _ => false

def isFirstOrder : GlamSort → Bool
  | .prop => true
  | .val _ _ => true
  | .comp _ => false
  | .borrow _ => false

def mode : GlamSort → ResourceMode
  | .val _ m => m
  | .prop => .unr
  | .comp _ => .unr
  | .borrow _ => .unr

def level : GlamSort → Nat
  | .prop => 0
  | .val u _ => u
  | .comp u => u
  | .borrow u => u

/-- Universe sort of the sort term `Term.sort s` itself (`Sort::sort_of_sort`). -/
def sortOf : GlamSort → GlamSort
  | .prop => .val 0 .unr
  | .val u _ => .val (u + 1) .unr
  | .comp u => .comp (u + 1)
  | .borrow u => .borrow (u + 1)

/-- Sort of `Pi (mult x : A) -> B` (`pi_sort` in `check.rs`). -/
def piSort (s1 s2 : GlamSort) : GlamSort :=
  if s2.isProp && !s1.isBorrow then
    .prop
  else
    .comp (Nat.max s1.level s2.level)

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
  | comp u => simp [sub]
  | borrow u => simp [sub]

theorem sub_trans {a b c : GlamSort} :
    a.sub b = true → b.sub c = true → a.sub c = true := by
  cases a <;> cases b <;> cases c <;> simp [sub]
  · rintro rfl h1 rfl h2; exact ⟨rfl, ResourceMode.sub_trans h1 h2⟩
  · rintro rfl _ rfl; rfl
  · rintro rfl rfl; rfl
  · rintro rfl rfl; rfl
  · rintro rfl rfl; rfl

theorem sub_antisymm {a b : GlamSort} :
    a.sub b = true → b.sub a = true → a = b := by
  cases a <;> cases b <;> simp [sub]
  · rintro rfl h1 _ h2; exact ⟨rfl, ResourceMode.sub_antisymm h1 h2⟩
  · rintro rfl _; rfl
  · rintro rfl _; rfl

-- Join-semilattice laws

theorem join_self (s : GlamSort) : s.join s = some s := by
  cases s with
  | prop => rfl
  | val _ _ => simp [join, ResourceMode.join_idem]
  | comp _ => simp [join]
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
  · rcases h with ⟨rfl, rfl⟩; simp [sub]
  · rcases h with ⟨rfl, rfl⟩; simp [sub]
  · rcases h with ⟨rfl, rfl⟩; simp [sub]
  · rcases h with ⟨rfl, rfl⟩; simp [sub]

theorem join_some_right {a b c : GlamSort} (h : a.join b = some c) : b.sub c = true := by
  rw [join_comm] at h
  exact join_some_left h

theorem join_lub {a b c : GlamSort} (h1 : a.sub c = true) (h2 : b.sub c = true) :
    ∃ j, a.join b = some j ∧ j.sub c = true := by
  cases a <;> cases b <;> cases c <;> simp [sub, join] at h1 h2 ⊢
  · rcases h1 with ⟨rfl, hm1⟩; rcases h2 with ⟨rfl, hm2⟩
    exact ⟨_, ⟨rfl, rfl⟩, by simp [ResourceMode.join_lub hm1 hm2]⟩
  · subst h1; subst h2; exact ⟨_, ⟨rfl, rfl⟩, by simp⟩
  · subst h1; subst h2; exact ⟨_, ⟨rfl, rfl⟩, by simp⟩
  · subst h1; subst h2; exact ⟨_, ⟨rfl, rfl⟩, by simp⟩
  · subst h1; subst h2; exact ⟨_, ⟨rfl, rfl⟩, by simp⟩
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

/-- Subsorting on first-order value types is monotonic in `ResourceMode`:
    a substructural type (`LINEAR` / `UNIQUE`) can NEVER subsort to `UNRESTRICTED`. -/
theorem mode_mono_firstOrder {s1 s2 : GlamSort}
    (hsub : s1.sub s2 = true) (hfo : s2.isFirstOrder = true) :
    s1.mode.sub s2.mode = true := by
  cases s1 <;> cases s2 <;> simp [sub, isFirstOrder, mode] at hsub hfo ⊢
  · rfl
  · exact hsub.2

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
  | comp _ => cases hsub
  | borrow _ => cases hsub

theorem piSort_never_borrow (s1 s2 : GlamSort) : (piSort s1 s2).isBorrow = false := by
  unfold piSort; split <;> rfl

theorem piSort_nonprop_is_comp {s1 s2 : GlamSort} (h : s2.isProp = false) :
    ∃ u, piSort s1 s2 = .comp u := by
  refine ⟨Nat.max s1.level s2.level, ?_⟩
  simp [piSort, h]

theorem piSort_from_borrow_is_comp {s1 s2 : GlamSort} (h : s1.isBorrow = true) :
    ∃ u, piSort s1 s2 = .comp u := by
  refine ⟨Nat.max s1.level s2.level, ?_⟩
  simp [piSort, h]

theorem piSort_nonprop_not_firstOrder {s1 s2 : GlamSort} (h : s2.isProp = false) :
    (piSort s1 s2).isFirstOrder = false := by
  rcases piSort_nonprop_is_comp (s1 := s1) h with ⟨u, hu⟩
  rw [hu]; rfl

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

theorem sortOf_comp_not_firstOrder (u : Nat) :
    (sortOf (.comp u)).isFirstOrder = false := rfl

end GlamSort

end GlamKernel
