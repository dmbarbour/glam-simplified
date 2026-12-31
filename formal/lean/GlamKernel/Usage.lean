/-!
# Quantitative Type Theory (QTT) Usage Semiring & Resource Mode Lattice

Exact 1-to-1 Lean 4 formalization of `crates/glam-kernel/src/usage.rs`:
- `Usage`: `{0, 1, ω}` commutative semiring with `allows` consumption check.
- `ResourceMode`: 2-bit join-semilattice (`UNRESTRICTED`, `LINEAR`, `UNIQUE`, `LINEAR_UNIQUE`).
- `UsageVec`: context-aligned per-binder usage vectors (head = de Bruijn `Var 0`).
-/

namespace GlamKernel

/-- QTT usage multiplicity `{0, 1, ω}` mirroring `glam_kernel::usage::Usage`. -/
inductive Usage where
  | zero
  | one
  | many
  deriving DecidableEq, Repr, Inhabited

namespace Usage

/-- Semiring addition on `{0, 1, ω}` (`1 + 1 = ω`). -/
def add : Usage → Usage → Usage
  | .zero, x => x
  | x, .zero => x
  | _, _ => .many

/-- Semiring multiplication on `{0, 1, ω}`. -/
def mul : Usage → Usage → Usage
  | .zero, _ => .zero
  | _, .zero => .zero
  | .one, x => x
  | x, .one => x
  | .many, .many => .many

/-- Lattice join / max used across mutually exclusive branches (`0 ≤ 1 ≤ ω`). -/
def max : Usage → Usage → Usage
  | .many, _ => .many
  | _, .many => .many
  | .one, _ => .one
  | _, .one => .one
  | .zero, .zero => .zero

/-- Total order `a ≤ b` on `0 ≤ 1 ≤ ω`. -/
def le : Usage → Usage → Bool
  | .zero, _ => true
  | .one, .zero => false
  | .one, _ => true
  | .many, .many => true
  | .many, _ => false

/-- Checks whether actual consumption `used` satisfies declared availability `decl`. -/
def allows (decl used : Usage) : Bool :=
  match decl, used with
  | .many, _ => true
  | .one, .one => true
  | .zero, .zero => true
  | _, _ => false

/-- Ambient checking mode predicate matching `debug_assert!(mode != Usage::Many)`. -/
def IsMode (m : Usage) : Prop :=
  m = .zero ∨ m = .one

instance : Add Usage := ⟨Usage.add⟩
instance : Mul Usage := ⟨Usage.mul⟩

-- Commutative semiring laws

theorem add_comm (a b : Usage) : a + b = b + a := by cases a <;> cases b <;> rfl
theorem add_assoc (a b c : Usage) : (a + b) + c = a + (b + c) := by cases a <;> cases b <;> cases c <;> rfl
theorem zero_add (a : Usage) : Usage.zero + a = a := by cases a <;> rfl
theorem add_zero (a : Usage) : a + Usage.zero = a := by cases a <;> rfl

theorem mul_comm (a b : Usage) : a * b = b * a := by cases a <;> cases b <;> rfl
theorem mul_assoc (a b c : Usage) : (a * b) * c = a * (b * c) := by cases a <;> cases b <;> cases c <;> rfl
theorem one_mul (a : Usage) : Usage.one * a = a := by cases a <;> rfl
theorem mul_one (a : Usage) : a * Usage.one = a := by cases a <;> rfl
theorem zero_mul (a : Usage) : Usage.zero * a = Usage.zero := by cases a <;> rfl
theorem mul_zero (a : Usage) : a * Usage.zero = Usage.zero := by cases a <;> rfl

theorem mul_add (a b c : Usage) : a * (b + c) = a * b + a * c := by
  cases a <;> cases b <;> cases c <;> rfl

theorem add_mul (a b c : Usage) : (a + b) * c = a * c + b * c := by
  cases a <;> cases b <;> cases c <;> rfl

theorem add_eq_zero_iff (a b : Usage) : a + b = .zero ↔ a = .zero ∧ b = .zero := by
  cases a <;> cases b <;> decide

theorem mul_eq_zero_iff (a b : Usage) : a * b = .zero ↔ a = .zero ∨ b = .zero := by
  cases a <;> cases b <;> decide

-- Ordering, max, and `allows` laws

theorem max_comm (a b : Usage) : max a b = max b a := by cases a <;> cases b <;> rfl
theorem max_assoc (a b c : Usage) : max (max a b) c = max a (max b c) := by
  cases a <;> cases b <;> cases c <;> rfl
theorem max_self (a : Usage) : max a a = a := by cases a <;> rfl
theorem max_zero_left (a : Usage) : max .zero a = a := by cases a <;> rfl
theorem max_zero_right (a : Usage) : max a .zero = a := by cases a <;> rfl
theorem max_eq_zero_iff (a b : Usage) : max a b = .zero ↔ a = .zero ∧ b = .zero := by
  cases a <;> cases b <;> decide

theorem le_refl (a : Usage) : le a a = true := by cases a <;> rfl
theorem le_trans {a b c : Usage} : le a b = true → le b c = true → le a c = true := by
  cases a <;> cases b <;> cases c <;> decide
theorem le_antisymm {a b : Usage} : le a b = true → le b a = true → a = b := by
  cases a <;> cases b <;> decide
theorem le_max_left (a b : Usage) : le a (max a b) = true := by cases a <;> cases b <;> rfl
theorem le_max_right (a b : Usage) : le b (max a b) = true := by cases a <;> cases b <;> rfl

theorem allows_self (a : Usage) : allows a a = true := by cases a <;> rfl
theorem allows_many (u : Usage) : allows .many u = true := by cases u <;> rfl
theorem allows_zero_iff (u : Usage) : allows .zero u = true ↔ u = .zero := by cases u <;> decide
theorem allows_one_iff (u : Usage) : allows .one u = true ↔ u = .one := by cases u <;> decide

end Usage

/-- Substructural resource discipline (2-bit join-semilattice) mirroring
    `glam_kernel::usage::ResourceMode`. -/
structure ResourceMode where
  isLinear : Bool
  isUnique : Bool
  deriving DecidableEq, Repr, Inhabited

namespace ResourceMode

def unr : ResourceMode := ⟨false, false⟩
def lin : ResourceMode := ⟨true, false⟩
def uniq : ResourceMode := ⟨false, true⟩
def linUniq : ResourceMode := ⟨true, true⟩

def isSubstructural (m : ResourceMode) : Bool := m.isLinear || m.isUnique

def join (a b : ResourceMode) : ResourceMode :=
  ⟨a.isLinear || b.isLinear, a.isUnique || b.isUnique⟩

/-- `a ⊆ b`: every substructural obligation bit in `a` is permitted by `b`. -/
def sub (a b : ResourceMode) : Bool :=
  (!a.isLinear || b.isLinear) && (!a.isUnique || b.isUnique)

theorem sub_refl (a : ResourceMode) : a.sub a = true := by
  cases a with | mk l u => cases l <;> cases u <;> rfl

theorem sub_trans {a b c : ResourceMode} :
    a.sub b = true → b.sub c = true → a.sub c = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases c with | mk l3 u3 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> cases l3 <;> cases u3 <;> decide

theorem sub_antisymm {a b : ResourceMode} :
    a.sub b = true → b.sub a = true → a = b := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> decide

theorem unr_sub (a : ResourceMode) : unr.sub a = true := by
  cases a with | mk l u => cases l <;> cases u <;> rfl

theorem sub_unr_iff (a : ResourceMode) : a.sub unr = true ↔ a = unr := by
  cases a with | mk l u => cases l <;> cases u <;> decide

theorem sub_linUniq (a : ResourceMode) : a.sub linUniq = true := by
  cases a with | mk l u => cases l <;> cases u <;> rfl

theorem join_comm (a b : ResourceMode) : a.join b = b.join a := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> rfl

theorem join_assoc (a b c : ResourceMode) : (a.join b).join c = a.join (b.join c) := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases c with | mk l3 u3 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> cases l3 <;> cases u3 <;> rfl

theorem join_idem (a : ResourceMode) : a.join a = a := by
  cases a with | mk l u => cases l <;> cases u <;> rfl

theorem sub_join_left (a b : ResourceMode) : a.sub (a.join b) = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> rfl

theorem sub_join_right (a b : ResourceMode) : b.sub (a.join b) = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> rfl

theorem join_lub {a b c : ResourceMode} :
    a.sub c = true → b.sub c = true → (a.join b).sub c = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases c with | mk l3 u3 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> cases l3 <;> cases u3 <;> decide

theorem isSubstructural_mono {a b : ResourceMode} :
    a.sub b = true → a.isSubstructural = true → b.isSubstructural = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> decide

theorem isUnique_mono {a b : ResourceMode} :
    a.sub b = true → a.isUnique = true → b.isUnique = true := by
  cases a with | mk l1 u1 =>
  cases b with | mk l2 u2 =>
  cases l1 <;> cases u1 <;> cases l2 <;> cases u2 <;> decide

theorem isSubstructural_eq_false_iff (a : ResourceMode) :
    a.isSubstructural = false ↔ a = unr := by
  cases a with | mk l u => cases l <;> cases u <;> decide

end ResourceMode

/-- Per-binder usage vector aligned with the typing context (head = de Bruijn `Var 0`). -/
abbrev UsageVec := List Usage

namespace UsageVec

def zeros : Nat → UsageVec
  | 0 => []
  | n + 1 => .zero :: zeros n

def add : UsageVec → UsageVec → UsageVec
  | a :: as, b :: bs => (a + b) :: add as bs
  | _, _ => []

def scale (k : Usage) : UsageVec → UsageVec
  | [] => []
  | x :: xs => (k * x) :: scale k xs

/-- Usage vector of length `n` with `m` at de Bruijn index `i` and `0` elsewhere. -/
def single : Nat → Nat → Usage → UsageVec
  | 0, _, _ => []
  | n + 1, 0, m => m :: zeros n
  | n + 1, i + 1, m => .zero :: single n i m

def getU (u : UsageVec) (i : Nat) : Usage :=
  u.getD i .zero

theorem length_zeros : ∀ (n : Nat), (zeros n).length = n
  | 0 => rfl
  | n + 1 => by simp [zeros, length_zeros n]

theorem length_add : ∀ {u v : UsageVec}, u.length = v.length → (add u v).length = u.length
  | [], [], _ => rfl
  | _ :: as, _ :: bs, h => by
    simp only [add, List.length_cons] at h ⊢
    exact congrArg (· + 1) (length_add (Nat.succ.inj h))

theorem length_scale (k : Usage) : ∀ (u : UsageVec), (scale k u).length = u.length
  | [] => rfl
  | _ :: xs => by simp [scale, length_scale k xs]

theorem length_single : ∀ (n i : Nat) (m : Usage), (single n i m).length = n
  | 0, _, _ => rfl
  | n + 1, 0, _ => by simp [single, length_zeros]
  | n + 1, i + 1, m => by simp [single, length_single n i m]

theorem add_comm : ∀ (u v : UsageVec), add u v = add v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by simp [add, Usage.add_comm, add_comm as bs]

theorem add_assoc : ∀ (u v w : UsageVec), add (add u v) w = add u (add v w)
  | [], _, _ => by simp [add]
  | _ :: _, [], _ => by simp [add]
  | _ :: _, _ :: _, [] => by simp [add]
  | a :: as, b :: bs, c :: cs => by simp [add, Usage.add_assoc, add_assoc as bs cs]

theorem add_zeros_left : ∀ (u : UsageVec), add (zeros u.length) u = u
  | [] => rfl
  | a :: as => by simp [zeros, add, Usage.zero_add, add_zeros_left as]

theorem add_zeros_right (u : UsageVec) : add u (zeros u.length) = u := by
  rw [add_comm, add_zeros_left]

theorem add_zeros_zeros : ∀ (n : Nat), add (zeros n) (zeros n) = zeros n
  | 0 => rfl
  | n + 1 => by simp [zeros, add, Usage.zero_add, add_zeros_zeros n]

theorem scale_zero : ∀ (u : UsageVec), scale .zero u = zeros u.length
  | [] => rfl
  | _ :: as => by simp [scale, zeros, Usage.zero_mul, scale_zero as]

theorem scale_one : ∀ (u : UsageVec), scale .one u = u
  | [] => rfl
  | _ :: as => by simp [scale, Usage.one_mul, scale_one as]

theorem scale_zeros (k : Usage) : ∀ (n : Nat), scale k (zeros n) = zeros n
  | 0 => rfl
  | n + 1 => by simp [scale, zeros, Usage.mul_zero, scale_zeros k n]

theorem scale_add (k : Usage) : ∀ (u v : UsageVec), scale k (add u v) = add (scale k u) (scale k v)
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | _ :: as, _ :: bs => by simp [scale, add, Usage.mul_add, scale_add k as bs]

theorem scale_mul (k1 k2 : Usage) : ∀ (u : UsageVec), scale k1 (scale k2 u) = scale (k1 * k2) u
  | [] => rfl
  | _ :: as => by simp [scale, Usage.mul_assoc, scale_mul k1 k2 as]

theorem add_scale_dist (k1 k2 : Usage) :
    ∀ (u : UsageVec), add (scale k1 u) (scale k2 u) = scale (k1 + k2) u
  | [] => rfl
  | _ :: as => by simp [scale, add, Usage.add_mul, add_scale_dist k1 k2 as]

theorem single_zero_mode : ∀ (n i : Nat), single n i .zero = zeros n
  | 0, _ => rfl
  | n + 1, 0 => rfl
  | n + 1, i + 1 => by simp [single, zeros, single_zero_mode n i]

theorem getU_zeros : ∀ (n i : Nat), getU (zeros n) i = .zero
  | 0, _ => rfl
  | _ + 1, 0 => rfl
  | n + 1, i + 1 => getU_zeros n i

theorem getU_add : ∀ {u v : UsageVec}, u.length = v.length → ∀ i,
    getU (add u v) i = getU u i + getU v i
  | [], [], _, _ => rfl
  | _ :: _, _ :: _, _, 0 => rfl
  | _ :: _, _ :: _, h, i + 1 =>
    getU_add (Nat.succ.inj h) i

theorem getU_scale (k : Usage) : ∀ (u : UsageVec) (i : Nat),
    getU (scale k u) i = k * getU u i
  | [], _ => by simp [scale, getU, Usage.mul_zero]
  | _ :: _, 0 => rfl
  | _ :: as, i + 1 => getU_scale k as i

theorem getU_single_eq : ∀ {n i : Nat}, i < n → ∀ (m : Usage),
    getU (single n i m) i = m
  | 0, _, h, _ => nomatch h
  | _ + 1, 0, _, _ => rfl
  | _ + 1, _ + 1, h, m => getU_single_eq (Nat.lt_of_succ_lt_succ h) m

theorem getU_single_ne : ∀ {n i j : Nat}, i ≠ j → ∀ (m : Usage),
    getU (single n i m) j = .zero
  | 0, _, _, _, _ => rfl
  | _ + 1, 0, 0, hne, _ => absurd rfl hne
  | n + 1, 0, j + 1, _, _ => getU_zeros n j
  | _ + 1, _ + 1, 0, _, _ => rfl
  | _ + 1, _ + 1, _ + 1, hne, m =>
    getU_single_ne (fun h => hne (congrArg Nat.succ h)) m

/-- Branch usage join mirroring `join_branch_usages` in `check.rs`:
    every linear (`One`) binder must be consumed identically in both branches;
    other binders take `Usage.max`. -/
def joinBranch : List Usage → UsageVec → UsageVec → Option UsageVec
  | [], [], [] => some []
  | m :: ms, a :: as, b :: bs =>
    if m == .one && a != b then
      none
    else
      (joinBranch ms as bs).map (fun rest => Usage.max a b :: rest)
  | _, _, _ => none

theorem joinBranch_zeros : ∀ (ms : List Usage),
    joinBranch ms (zeros ms.length) (zeros ms.length) = some (zeros ms.length)
  | [] => rfl
  | m :: ms => by
    simp [joinBranch, zeros, Usage.max_self, joinBranch_zeros ms]

theorem joinBranch_length : ∀ {ms : List Usage} {u1 u2 res : UsageVec},
    joinBranch ms u1 u2 = some res → res.length = ms.length
  | [], [], [], _, h => by cases h; rfl
  | m :: ms, a :: as, b :: bs, res, h => by
    unfold joinBranch at h
    split at h
    · cases h
    · cases hrec : joinBranch ms as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        simp [joinBranch_length hrec]

theorem joinBranch_linear_eq : ∀ {ms : List Usage} {u1 u2 res : UsageVec},
    joinBranch ms u1 u2 = some res →
    ∀ i, ms.getD i .zero = .one →
      getU u1 i = getU res i ∧ getU u2 i = getU res i
  | [], [], [], _, h, _, h1 => by cases h; cases h1
  | m :: ms, a :: as, b :: bs, res, h, 0, h1 => by
    unfold joinBranch at h
    simp [List.getD] at h1
    subst h1
    split at h
    · cases h
    · rename_i hne
      have hab : a = b := by
        cases a <;> cases b <;> simp_all
      cases hrec : joinBranch ms as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        subst hab
        simp [getU, Usage.max_self]
  | m :: ms, a :: as, b :: bs, res, h, i + 1, h1 => by
    unfold joinBranch at h
    split at h
    · cases h
    · cases hrec : joinBranch ms as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        exact joinBranch_linear_eq hrec i h1

theorem joinBranch_getU : ∀ {ms : List Usage} {u1 u2 res : UsageVec},
    joinBranch ms u1 u2 = some res →
    ∀ i, getU res i = Usage.max (getU u1 i) (getU u2 i)
  | [], [], [], _, h, _ => by cases h; rfl
  | m :: ms, a :: as, b :: bs, res, h, 0 => by
    unfold joinBranch at h
    split at h
    · cases h
    · cases hrec : joinBranch ms as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        rfl
  | m :: ms, a :: as, b :: bs, res, h, i + 1 => by
    unfold joinBranch at h
    split at h
    · cases h
    · cases hrec : joinBranch ms as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        exact joinBranch_getU hrec i

end UsageVec

end GlamKernel
