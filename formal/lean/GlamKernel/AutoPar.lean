/-!
# Static Opportunistic Auto-Parallelism (`autopar`) Soundness & Non-Interference (`Phase C5` + `R1V-S1-05`)

Zero-dependency Lean 4.37.1 formalization of the `autopar` soundness invariants implemented in
`crates/glam-obj/src/autopar.rs` and `crates/glam-eval/src/eval.rs`:
1. **§2.6 Signed-Bound Static Array Index Sets (`IndexAtom`, `IndexSet`):**
   Models `IndexAtom.range (lo hi : Int)` over signed integers (mirroring `SymBound::Const(i128)`),
   enforcing `hi ≤ 0 ∨ hi ≤ lo` (never the unsound `lo < 0` check!) and `s > 0` before `%`.
   Proves `indexAtom_isDisjoint_sound` and `indexSet_isDisjoint_sound`.
2. **Height-4 Footprint Lattice (`FieldAccess`, `ShapeTrie`):**
   Models `Untouched`, `ReadOnly`, `ConfluentWrite`, `ArrayIndexed`, and `ExclusiveWrite`
   with pairwise independence (`FieldAccess.isIndependent`) and proves symmetry and exclusivity.
3. **§2.6 `ArrayDisjointMerge` Soundness & Commutativity:**
   Proves that read-local, write-framed array transforms over disjoint index sets patch
   soundly (`patchArray (f a) (g a) W2 = g (f a)`) and commute (`g (f a) = f (g a)`).
4. **Whole-State Placeholder-Projected Non-Interference (`tree_placeholder_noninterference`):**
   Generalizes beyond decoupled coordinatewise transforms to **whole-state read-locality +
   write-framing** (`RespectsWholeTrie`), directly covering cross-field `ReadOnly` reads
   (e.g., `s.b := f(s.a, s.b) || s.c := g(s.a, s.c)` certified explicitly in
   `example_cross_field_readonly_parallel`), `Value::Erased` placeholders in untouched slots,
   `ConfluentSeed(empty)` + `ConfluentFold(merge)` for proven `CommMonoid`s, and §2.6
   `ArrayDisjointMerge`.
5. **`k`-Way `ParState` Wave Swap & Reversal Invariance (`wave_swap_invariance`, `wave_reverse_invariance`).**
-/

namespace GlamKernel

namespace AutoPar

-- ============================================================================
-- 1. §2.6 Signed-Bound Static Array Index Sets (`IndexAtom` & `IndexSet`)
-- ============================================================================

/-- Static index-set atom mirroring `glam_obj::autopar::IndexAccess` over signed `Int` bounds
    (`SymBound::Const(i128)`). -/
inductive IndexAtom where
  | range (lo hi : Int)
  | stride (s r : Nat)
  deriving DecidableEq, Repr

/-- Denotation of an `IndexAtom` over non-negative array indices `i : Nat`. -/
def IndexAtom.mem (a : IndexAtom) (i : Nat) : Prop :=
  match a with
  | .range lo hi => lo ≤ (i : Int) ∧ (i : Int) < hi
  | .stride s r  => s > 0 ∧ i % s = r

/-- Computable membership test matching runtime `ArrayPatchSpec` matching. -/
def IndexAtom.memBool (a : IndexAtom) (i : Nat) : Bool :=
  match a with
  | .range lo hi => decide (lo ≤ (i : Int)) && decide ((i : Int) < hi)
  | .stride s r  => decide (s > 0) && decide (i % s = r)

theorem IndexAtom.memBool_iff (a : IndexAtom) (i : Nat) :
    a.memBool i = true ↔ a.mem i := by
  cases a with
  | range lo hi => simp [IndexAtom.memBool, IndexAtom.mem]
  | stride s r  => simp [IndexAtom.memBool, IndexAtom.mem]

/-- Exact Lean 4 mirror of `IndexAccess::is_disjoint` (`crates/glam-obj/src/autopar.rs`),
    with the sound `hi ≤ 0 || hi ≤ lo` non-negative intersection guard (`R1V-S1-05`). -/
def IndexAtom.isDisjoint (a b : IndexAtom) : Bool :=
  match a, b with
  | .range lo1 hi1, .range lo2 hi2 =>
    decide (hi1 ≤ lo2) || decide (hi2 ≤ lo1) || decide (hi1 ≤ 0) || decide (hi2 ≤ 0)
  | .stride s1 r1, .stride s2 r2 =>
    let g := Nat.gcd s1 s2
    decide (g > 1) && decide (r1 % g ≠ r2 % g)
  | .range lo hi, .stride s r =>
    decide (hi ≤ 0) || decide (hi ≤ lo) ||
    (decide (0 ≤ lo) && decide (hi = lo + 1) && decide (s > 0) && decide (lo.toNat % s ≠ r))
  | .stride s r, .range lo hi =>
    decide (hi ≤ 0) || decide (hi ≤ lo) ||
    (decide (0 ≤ lo) && decide (hi = lo + 1) && decide (s > 0) && decide (lo.toNat % s ≠ r))

theorem indexAtom_isDisjoint_symm (a b : IndexAtom) :
    a.isDisjoint b = b.isDisjoint a := by
  cases a with
  | range lo1 hi1 =>
    cases b with
    | range lo2 hi2 =>
      simp only [IndexAtom.isDisjoint]
      cases decide (hi1 ≤ lo2) <;> cases decide (hi2 ≤ lo1) <;>
      cases decide (hi1 ≤ 0) <;> cases decide (hi2 ≤ 0) <;> rfl
    | stride s2 r2 => rfl
  | stride s1 r1 =>
    cases b with
    | range lo2 hi2 => rfl
    | stride s2 r2 =>
      simp only [IndexAtom.isDisjoint]
      rw [Nat.gcd_comm s1 s2]
      by_cases h : Nat.gcd s2 s1 > 1 <;> simp [h, ne_comm]

theorem indexAtom_isDisjoint_sound (a b : IndexAtom)
    (hDisj : a.isDisjoint b = true) :
    ∀ i, ¬ (a.mem i ∧ b.mem i) := by
  intro i ⟨ha, hb⟩
  cases a with
  | range lo1 hi1 =>
    cases b with
    | range lo2 hi2 =>
      simp [IndexAtom.isDisjoint] at hDisj
      simp [IndexAtom.mem] at ha hb
      omega
    | stride s r =>
      simp [IndexAtom.isDisjoint] at hDisj
      simp [IndexAtom.mem] at ha hb
      rcases hDisj with ((hNeg | hEmpty) | ⟨⟨⟨hGe0, hEq⟩, _⟩, hNe⟩)
      · omega
      · omega
      · have hiEq : i = lo1.toNat := by omega
        subst hiEq
        exact hNe hb.2
  | stride s1 r1 =>
    cases b with
    | range lo2 hi2 =>
      simp [IndexAtom.isDisjoint] at hDisj
      simp [IndexAtom.mem] at ha hb
      rcases hDisj with ((hNeg | hEmpty) | ⟨⟨⟨hGe0, hEq⟩, _⟩, hNe⟩)
      · omega
      · omega
      · have hiEq : i = lo2.toNat := by omega
        subst hiEq
        exact hNe ha.2
    | stride s2 r2 =>
      simp [IndexAtom.isDisjoint] at hDisj
      simp [IndexAtom.mem] at ha hb
      rcases hDisj with ⟨_, hModNe⟩
      have h1 : i % Nat.gcd s1 s2 = r1 % Nat.gcd s1 s2 := by
        rw [← ha.2]
        exact (Nat.mod_mod_of_dvd i (Nat.gcd_dvd_left s1 s2)).symm
      have h2 : i % Nat.gcd s1 s2 = r2 % Nat.gcd s1 s2 := by
        rw [← hb.2]
        exact (Nat.mod_mod_of_dvd i (Nat.gcd_dvd_right s1 s2)).symm
      exact hModNe (h1.symm.trans h2)

/-- Finite union of tracked `IndexAtom`s or `all` (mirroring `glam_obj::autopar::IndexSet`). -/
inductive IndexSet where
  | empty
  | set (atoms : List IndexAtom)
  | all
  deriving DecidableEq, Repr

def IndexSet.isAll : IndexSet → Bool
  | .all => true
  | _    => false

def IndexSet.isEmpty : IndexSet → Bool
  | .empty => true
  | _      => false

def IndexSet.memBool (s : IndexSet) (i : Nat) : Bool :=
  match s with
  | .empty     => false
  | .set atoms => atoms.any (fun a => a.memBool i)
  | .all       => true

def IndexSet.mem (s : IndexSet) (i : Nat) : Prop :=
  s.memBool i = true

def IndexSet.isDisjoint (s1 s2 : IndexSet) : Bool :=
  match s1, s2 with
  | .empty, _ | _, .empty => true
  | .all, _ | _, .all     => false
  | .set a, .set b        => a.all (fun x => b.all (fun y => x.isDisjoint y))

theorem indexSet_isDisjoint_symm (s1 s2 : IndexSet) :
    s1.isDisjoint s2 = s2.isDisjoint s1 := by
  cases s1 with
  | empty => cases s2 <;> rfl
  | all => cases s2 <;> rfl
  | set a =>
    cases s2 with
    | empty => rfl
    | all => rfl
    | set b =>
      apply Bool.eq_iff_iff.mpr
      simp only [IndexSet.isDisjoint, List.all_eq_true]
      constructor
      · intro h y hy x hx
        rw [indexAtom_isDisjoint_symm]
        exact h x hx y hy
      · intro h x hx y hy
        rw [indexAtom_isDisjoint_symm]
        exact h y hy x hx

theorem indexSet_isDisjoint_sound (s1 s2 : IndexSet)
    (hDisj : s1.isDisjoint s2 = true) :
    ∀ i, ¬ (s1.mem i ∧ s2.mem i) := by
  intro i ⟨h1, h2⟩
  cases s1 with
  | empty => simp [IndexSet.mem, IndexSet.memBool] at h1
  | all => cases s2 <;> simp [IndexSet.isDisjoint] at hDisj <;> simp [IndexSet.mem, IndexSet.memBool] at h2
  | set a =>
    cases s2 with
    | empty => simp [IndexSet.mem, IndexSet.memBool] at h2
    | all => simp [IndexSet.isDisjoint] at hDisj
    | set b =>
      simp only [IndexSet.mem, IndexSet.memBool, List.any_eq_true] at h1 h2
      rcases h1 with ⟨x, hx, hxi⟩
      rcases h2 with ⟨y, hy, hyi⟩
      simp only [IndexSet.isDisjoint, List.all_eq_true] at hDisj
      have hxy : x.isDisjoint y = true := hDisj x hx y hy
      exact indexAtom_isDisjoint_sound x y hxy i
        ⟨(IndexAtom.memBool_iff x i).mp hxi, (IndexAtom.memBool_iff y i).mp hyi⟩

-- ============================================================================
-- 2. Height-4 `FieldAccess` Lattice & Independence (`autopar.rs`)
-- ============================================================================

/-- Height-4 footprint access mode (+ §2.6 tracked array index sets). -/
inductive FieldAccess where
  | untouched
  | readOnly
  | confluentWrite (opId : Nat)
  | arrayIndexed (reads writes : IndexSet)
  | exclusiveWrite
  deriving DecidableEq, Repr

/-- Exact Lean 4 mirror of `FieldAccess::is_independent` (`crates/glam-obj/src/autopar.rs`). -/
def FieldAccess.isIndependent (a b : FieldAccess) : Bool :=
  match a, b with
  | .untouched, _ | _, .untouched => true
  | .readOnly, .readOnly => true
  | .confluentWrite op1, .confluentWrite op2 => decide (op1 = op2)
  | .arrayIndexed r1 w1, .arrayIndexed r2 w2 =>
    (!w1.isAll) && (!w2.isAll) &&
    w1.isDisjoint w2 && w1.isDisjoint r2 && r1.isDisjoint w2
  | .readOnly, .arrayIndexed _ w => w.isEmpty
  | .arrayIndexed _ w, .readOnly => w.isEmpty
  | _, _ => false

theorem fieldAccess_independent_symm (a b : FieldAccess) :
    a.isIndependent b = b.isIndependent a := by
  cases a with
  | untouched => cases b <;> rfl
  | readOnly => cases b <;> rfl
  | confluentWrite op1 =>
    cases b with
    | confluentWrite op2 => simp only [FieldAccess.isIndependent, eq_comm]
    | _ => rfl
  | arrayIndexed r1 w1 =>
    cases b with
    | arrayIndexed r2 w2 =>
      simp only [FieldAccess.isIndependent]
      rw [indexSet_isDisjoint_symm w1 w2, indexSet_isDisjoint_symm w1 r2,
          indexSet_isDisjoint_symm r1 w2]
      cases w1.isAll <;> cases w2.isAll <;>
      cases w2.isDisjoint w1 <;> cases r2.isDisjoint w1 <;> cases w2.isDisjoint r1 <;> rfl
    | _ => rfl
  | exclusiveWrite => cases b <;> rfl

theorem fieldAccess_untouched_independent (x : FieldAccess) :
    FieldAccess.untouched.isIndependent x = true ∧ x.isIndependent .untouched = true := by
  cases x <;> simp [FieldAccess.isIndependent]

theorem fieldAccess_exclusive_conflicts (x : FieldAccess) (hx : x ≠ .untouched) :
    FieldAccess.exclusiveWrite.isIndependent x = false := by
  cases x with
  | untouched => exact absurd rfl hx
  | _ => rfl

-- ============================================================================
-- 3. §2.6 `ArrayDisjointMerge` Soundness & Commutativity
-- ============================================================================

structure RespectsArrayAccess {E : Type} (R W : IndexSet)
    (f : (Nat → E) → (Nat → E)) : Prop where
  readLocal : ∀ a b, (∀ j, R.mem j → a j = b j) → ∀ i, W.mem i → f a i = f b i
  writeFrame : ∀ a i, ¬ W.mem i → f a i = a i

def patchArray {E : Type} (outA outB : Nat → E) (wB : IndexSet) : Nat → E :=
  fun i => if wB.memBool i then outB i else outA i

theorem array_disjoint_merge_sound {E : Type}
    {R1 W1 R2 W2 : IndexSet}
    {f g : (Nat → E) → (Nat → E)}
    (hf : RespectsArrayAccess R1 W1 f)
    (hg : RespectsArrayAccess R2 W2 g)
    (hWR : W1.isDisjoint R2 = true)
    (a : Nat → E) :
    patchArray (f a) (g a) W2 = g (f a) := by
  funext i
  unfold patchArray
  by_cases hi : W2.memBool i = true
  · simp only [hi, ite_true]
    have hAgree : ∀ j, R2.mem j → a j = f a j := by
      intro j hj
      have hNotW1 : ¬ W1.mem j := fun hw1 => indexSet_isDisjoint_sound W1 R2 hWR j ⟨hw1, hj⟩
      exact (hf.writeFrame a j hNotW1).symm
    exact hg.readLocal a (f a) hAgree i hi
  · simp only [hi]
    have hNotW2 : ¬ W2.mem i := hi
    exact (hg.writeFrame (f a) i hNotW2).symm

theorem array_disjoint_commute {E : Type}
    {R1 W1 R2 W2 : IndexSet}
    {f g : (Nat → E) → (Nat → E)}
    (hf : RespectsArrayAccess R1 W1 f)
    (hg : RespectsArrayAccess R2 W2 g)
    (hWW : W1.isDisjoint W2 = true)
    (hWR : W1.isDisjoint R2 = true)
    (hRW : R1.isDisjoint W2 = true)
    (a : Nat → E) :
    g (f a) = f (g a) := by
  funext i
  by_cases h1 : W1.mem i
  · have hNotW2 : ¬ W2.mem i := fun h2 => indexSet_isDisjoint_sound W1 W2 hWW i ⟨h1, h2⟩
    rw [hg.writeFrame (f a) i hNotW2]
    have hAgree : ∀ j, R1.mem j → a j = g a j := by
      intro j hj
      have hNotW2j : ¬ W2.mem j := fun h2 => indexSet_isDisjoint_sound R1 W2 hRW j ⟨hj, h2⟩
      exact (hg.writeFrame a j hNotW2j).symm
    exact hf.readLocal a (g a) hAgree i h1
  · by_cases h2 : W2.mem i
    · rw [hf.writeFrame (g a) i h1]
      have hAgree : ∀ j, R2.mem j → f a j = a j := by
        intro j hj
        have hNotW1j : ¬ W1.mem j := fun hw1 => indexSet_isDisjoint_sound W1 R2 hWR j ⟨hw1, hj⟩
        exact hf.writeFrame a j hNotW1j
      exact hg.readLocal (f a) a hAgree i h2
    · rw [hg.writeFrame (f a) i h2, hf.writeFrame a i h1,
          hf.writeFrame (g a) i h1, hg.writeFrame a i h2]

-- ============================================================================
-- 4. Proven `ConfluentAccum` Commutative Monoid Soundness
-- ============================================================================

structure CommMonoid (M : Type) where
  empty   : M
  merge   : M → M → M
  idLeft  : ∀ a, merge empty a = a
  idRight : ∀ a, merge a empty = a
  assoc   : ∀ a b c, merge (merge a b) c = merge a (merge b c)
  comm    : ∀ a b, merge a b = merge b a

def RespectsConfluent {M : Type} (cm : CommMonoid M) (f : M → M) : Prop :=
  ∃ δ : M, ∀ x : M, f x = cm.merge x δ

theorem respectsConfluent_of_left_delta {M : Type} (cm : CommMonoid M) (δ : M) :
    RespectsConfluent cm (fun x => cm.merge δ x) :=
  ⟨δ, fun x => cm.comm δ x⟩

theorem confluent_leaf_noninterference {M : Type} (cm : CommMonoid M)
    {f g : M → M}
    (hf : RespectsConfluent cm f)
    (hg : RespectsConfluent cm g)
    (s : M) :
    cm.merge (f s) (g cm.empty) = g (f s) ∧ g (f s) = f (g s) := by
  rcases hf with ⟨df, hdf⟩
  rcases hg with ⟨dg, hdg⟩
  constructor
  · rw [hdf s, hdg cm.empty, cm.idLeft dg, hdg (cm.merge s df)]
  · rw [hdf s, hdg (cm.merge s df), hdg s, hdf (cm.merge s dg),
        cm.assoc s df dg, cm.comm df dg, ← cm.assoc s dg df]

-- ============================================================================
-- 5. Whole-State Arbitrary-Depth Product Tree (`Shape`, `ShapeTrie`, Cross-Field `ReadOnly`)
-- ============================================================================

inductive Shape where
  | scalar
  | accum (opId : Nat)
  | arr
  | pair (l r : Shape)
  deriving DecidableEq, Repr

abbrev StateVal (S M E : Type) : Shape → Type
  | .scalar     => S
  | .accum _    => M
  | .arr        => Nat → E
  | .pair l r   => StateVal S M E l × StateVal S M E r

abbrev ProjVal (S M E : Type) : Shape → Type
  | .scalar     => Option S
  | .accum _    => Option M
  | .arr        => Option (Nat → E)
  | .pair l r   => ProjVal S M E l × ProjVal S M E r

inductive ShapeTrie : Shape → Type where
  | scalarLeaf (acc : FieldAccess) : ShapeTrie .scalar
  | accumLeaf  (acc : FieldAccess) : ShapeTrie (.accum opId)
  | arrLeaf    (acc : FieldAccess) : ShapeTrie .arr
  | pairNode   {l r : Shape} (tl : ShapeTrie l) (tr : ShapeTrie r) : ShapeTrie (.pair l r)

def ShapeTrie.isIndependent : {sh : Shape} → ShapeTrie sh → ShapeTrie sh → Bool
  | .scalar,    .scalarLeaf a, .scalarLeaf b => a.isIndependent b
  | .accum _,   .accumLeaf a,  .accumLeaf b  => a.isIndependent b
  | .arr,       .arrLeaf a,    .arrLeaf b    => a.isIndependent b
  | .pair _ _,  .pairNode l1 r1, .pairNode l2 r2 => l1.isIndependent l2 && r1.isIndependent r2

theorem shapeTrie_independent_symm {sh : Shape} (t1 t2 : ShapeTrie sh) :
    t1.isIndependent t2 = t2.isIndependent t1 := by
  induction sh with
  | scalar => cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | accum opId => cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | arr => cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | pair l r ihl ihr =>
    cases t1 with | pairNode l1 r1 =>
    cases t2 with | pairNode l2 r2 =>
    simp [ShapeTrie.isIndependent, ihl l1 l2, ihr r1 r2]

def projLeafA {V : Type} (acc : FieldAccess) (v : V) : Option V :=
  match acc with
  | .untouched => none
  | _          => some v

def projBranchA {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → ProjVal S M E sh
  | .scalar,   .scalarLeaf a, v        => projLeafA a v
  | .accum _,  .accumLeaf a,  v        => projLeafA a v
  | .arr,      .arrLeaf a,    v        => projLeafA a v
  | .pair _ _, .pairNode tl tr, (a, b) => (projBranchA tl a, projBranchA tr b)

def projAccumB {M : Type} (cm : CommMonoid M) (op : Nat) (accA accB : FieldAccess) (v : M) : Option M :=
  match accA, accB with
  | _, .untouched => none
  | .confluentWrite op1, .confluentWrite op2 =>
    if op1 = op2 ∧ op1 = op then some cm.empty else some v
  | _, _ => some v

def projBranchB {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh → ShapeTrie sh → StateVal S M E sh → ProjVal S M E sh
  | .scalar,   .scalarLeaf _,  .scalarLeaf b, v      => projLeafA b v
  | .accum op, .accumLeaf a,   .accumLeaf b,  v      => projAccumB (cm op) op a b v
  | .arr,      .arrLeaf _,     .arrLeaf b,    v      => projLeafA b v
  | .pair _ _, .pairNode la ra, .pairNode lb rb, (a, b) =>
    (projBranchB cm la lb a, projBranchB cm ra rb b)

def stitchScalar {S : Type} (accA _accB : FieldAccess) (s : S) (oa ob : Option S) : S :=
  match accA with
  | .untouched => ob.getD s
  | _          => oa.getD s

def stitchAccum {M : Type} (cm : CommMonoid M) (op : Nat) (accA accB : FieldAccess)
    (s : M) (oa ob : Option M) : M :=
  match accA, accB with
  | .untouched, _ => ob.getD s
  | .confluentWrite op1, .confluentWrite op2 =>
    if op1 = op2 ∧ op1 = op then cm.merge (oa.getD s) (ob.getD cm.empty) else oa.getD s
  | _, _ => oa.getD s

def stitchArr {E : Type} (accA accB : FieldAccess)
    (s : Nat → E) (oa ob : Option (Nat → E)) : Nat → E :=
  match accA, accB with
  | .untouched, _ => ob.getD s
  | .arrayIndexed _ _, .arrayIndexed _ w2 => patchArray (oa.getD s) (ob.getD s) w2
  | _, _ => oa.getD s

def stitchState {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh → ShapeTrie sh →
    StateVal S M E sh → ProjVal S M E sh → ProjVal S M E sh → StateVal S M E sh
  | .scalar,   .scalarLeaf a,  .scalarLeaf b,  s, oa, ob => stitchScalar a b s oa ob
  | .accum op, .accumLeaf a,   .accumLeaf b,   s, oa, ob => stitchAccum (cm op) op a b s oa ob
  | .arr,      .arrLeaf a,     .arrLeaf b,     s, oa, ob => stitchArr a b s oa ob
  | .pair _ _, .pairNode la ra, .pairNode lb rb, (sa, sb), (oa1, oa2), (ob1, ob2) =>
    (stitchState cm la lb sa oa1 ob1, stitchState cm ra rb sb oa2 ob2)

-- ============================================================================
-- 5a. Whole-State Read-Locality, Write-Framing & Projection Fidelity (`R1V-S1-05`)
-- ============================================================================

/-- Two concrete states agree on all non-confluent fields read by `t` (fields may depend on
    sibling `ReadOnly` fields anywhere in the product tree!). -/
def AgreeOnReads {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → StateVal S M E sh → Prop
  | .scalar, .scalarLeaf .untouched, _, _ => True
  | .scalar, .scalarLeaf _, s1, s2 => s1 = s2
  | .accum _, .accumLeaf .untouched, _, _ => True
  | .accum _, .accumLeaf (.confluentWrite _), _, _ => True
  | .accum _, .accumLeaf _, s1, s2 => s1 = s2
  | .arr, .arrLeaf .untouched, _, _ => True
  | .arr, .arrLeaf (.arrayIndexed r _), a1, a2 => ∀ j, r.mem j → a1 j = a2 j
  | .arr, .arrLeaf _, a1, a2 => a1 = a2
  | .pair _ _, .pairNode tl tr, (a1, b1), (a2, b2) =>
    AgreeOnReads tl a1 a2 ∧ AgreeOnReads tr b1 b2

def projMatchScalar {S : Type} (acc : FieldAccess) (s : S) (pv : Option S) : Prop :=
  match acc with
  | .untouched => True
  | _ => pv = some s

def projMatchAccum {M : Type} (acc : FieldAccess) (s : M) (pv : Option M) : Prop :=
  match acc with
  | .untouched => True
  | .confluentWrite _ => pv.isSome = true
  | _ => pv = some s

def projMatchArr {E : Type} (acc : FieldAccess) (a : Nat → E) (pv : Option (Nat → E)) : Prop :=
  match acc with
  | .untouched => True
  | _ => pv = some a

/-- A projected input `pv` supplies all values read by `t` matching concrete state `s`
    (while allowing `none` = `Value::Erased` in `untouched` slots and `some cm.empty` or
    `some v` in `confluentWrite` slots). -/
def ProjMatches {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → ProjVal S M E sh → Prop
  | .scalar,   .scalarLeaf a, s, pv      => projMatchScalar a s pv
  | .accum _,  .accumLeaf a,  s, pv      => projMatchAccum a s pv
  | .arr,      .arrLeaf a,    a', pv     => projMatchArr a a' pv
  | .pair _ _, .pairNode tl tr, (a, b), (pa, pb) =>
    ProjMatches tl a pa ∧ ProjMatches tr b pb

/-- Every field NOT written by `t` is preserved verbatim from `s` to `s'`. -/
def PreservesNonWrites {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → StateVal S M E sh → Prop
  | .scalar, .scalarLeaf .untouched, s, s' => s' = s
  | .scalar, .scalarLeaf .readOnly, s, s' => s' = s
  | .scalar, .scalarLeaf _, _, _ => True
  | .accum _, .accumLeaf .untouched, s, s' => s' = s
  | .accum _, .accumLeaf .readOnly, s, s' => s' = s
  | .accum _, .accumLeaf _, _, _ => True
  | .arr, .arrLeaf .untouched, a, a' => a' = a
  | .arr, .arrLeaf .readOnly, a, a' => a' = a
  | .arr, .arrLeaf (.arrayIndexed _ w), a, a' => ∀ i, ¬ w.mem i → a' i = a i
  | .arr, .arrLeaf _, _, _ => True
  | .pair _ _, .pairNode tl tr, (a, b), (a', b') =>
    PreservesNonWrites tl a a' ∧ PreservesNonWrites tr b b'

/-- Per-leaf delta carrier for `ConfluentWrite` fields (`Unit` on non-confluent shapes). -/
abbrev DeltaVal (M : Type) : Shape → Type
  | .scalar   => Unit
  | .accum _  => M
  | .arr      => Unit
  | .pair l r => DeltaVal M l × DeltaVal M r

/-- Two delta trees agree on every `ConfluentWrite` leaf of `t`. -/
def AgreeOnDeltas {M : Type} :
    {sh : Shape} → ShapeTrie sh → DeltaVal M sh → DeltaVal M sh → Prop
  | .scalar,   .scalarLeaf _,                _, _ => True
  | .accum _,  .accumLeaf (.confluentWrite _), d1, d2 => d1 = d2
  | .accum _,  .accumLeaf _,                 _, _ => True
  | .arr,      .arrLeaf _,                   _, _ => True
  | .pair _ _, .pairNode tl tr, (d1l, d1r), (d2l, d2r) =>
    AgreeOnDeltas tl d1l d2l ∧ AgreeOnDeltas tr d1r d2r

/-- On every `ConfluentWrite op` leaf of `t`, `o = (cm op).merge s d`. -/
def ConfluentMatches {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh →
    StateVal S M E sh → DeltaVal M sh → StateVal S M E sh → Prop
  | .scalar,   .scalarLeaf _,                     _, _, _ => True
  | .accum op, .accumLeaf (.confluentWrite op'),  s, d, o => op' = op ∧ o = (cm op).merge s d
  | .accum _,  .accumLeaf _,                      _, _, _ => True
  | .arr,      .arrLeaf _,                        _, _, _ => True
  | .pair _ _, .pairNode tl tr, (sl, sr), (dl, dr), (ol, or_) =>
    ConfluentMatches cm tl sl dl ol ∧ ConfluentMatches cm tr sr dr or_

/-- Two outputs `o1, o2` agree on all non-confluent fields written by `t`. -/
def AgreeOnWrites {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → StateVal S M E sh → Prop
  | .scalar, .scalarLeaf .untouched, _, _ => True
  | .scalar, .scalarLeaf .readOnly, _, _ => True
  | .scalar, .scalarLeaf _, o1, o2 => o1 = o2
  | .accum _, .accumLeaf .untouched, _, _ => True
  | .accum _, .accumLeaf .readOnly, _, _ => True
  | .accum _, .accumLeaf (.confluentWrite _), _, _ => True
  | .accum _, .accumLeaf _, o1, o2 => o1 = o2
  | .arr, .arrLeaf .untouched, _, _ => True
  | .arr, .arrLeaf .readOnly, _, _ => True
  | .arr, .arrLeaf (.arrayIndexed _ w), o1, o2 => ∀ i, w.mem i → o1 i = o2 i
  | .arr, .arrLeaf _, o1, o2 => o1 = o2
  | .pair _ _, .pairNode tl tr, (oa1, ob1), (oa2, ob2) =>
    AgreeOnWrites tl oa1 oa2 ∧ AgreeOnWrites tr ob1 ob2

/-- Projected output `po` of `fp pv` agrees with concrete output `o = f s` on every field
    written by `t` (using the exact same read-determined delta `d` on confluent leaves, so
    non-cancellative monoids like `max`/`OR`/`GSet` are covered unconditionally!). -/
def ProjOutputMatches {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh →
    StateVal S M E sh → ProjVal S M E sh → DeltaVal M sh →
    StateVal S M E sh → ProjVal S M E sh → Prop
  | .scalar, .scalarLeaf .untouched, _, pv, _, _, po => po = pv
  | .scalar, .scalarLeaf .readOnly, s, _, _, _, po => po = some s
  | .scalar, .scalarLeaf _, _, _, _, o, po => po = some o
  | .accum _, .accumLeaf .untouched, _, pv, _, _, po => po = pv
  | .accum _, .accumLeaf .readOnly, s, _, _, _, po => po = some s
  | .accum op, .accumLeaf (.confluentWrite op'), _, pv, d, _, po =>
    op' = op ∧ ∀ v, pv = some v → po = some ((cm op).merge v d)
  | .accum _, .accumLeaf _, _, _, _, o, po => po = some o
  | .arr, .arrLeaf .untouched, _, pv, _, _, po => po = pv
  | .arr, .arrLeaf .readOnly, s, _, _, _, po => po = some s
  | .arr, .arrLeaf _, _, _, _, o, po => po = some o
  | .pair _ _, .pairNode tl tr, (a, b), (pa, pb), (dl, dr), (oa, ob), (poa, pob) =>
    ProjOutputMatches cm tl a pa dl oa poa ∧ ProjOutputMatches cm tr b pb dr ob pob

def wfScalar : FieldAccess → Bool
  | .confluentWrite _ | .arrayIndexed _ _ => false
  | _ => true

def wfAccum : FieldAccess → Bool
  | .arrayIndexed _ _ => false
  | _ => true

def wfArr : FieldAccess → Bool
  | .confluentWrite _ => false
  | _ => true

/-- Shape well-formedness: every leaf's `FieldAccess` matches its leaf kind
    (scalars never carry `confluentWrite`/`arrayIndexed`; accumulators never carry `arrayIndexed`;
    arrays never carry `confluentWrite`). -/
def ShapeTrie.wf : {sh : Shape} → ShapeTrie sh → Bool
  | .scalar,   .scalarLeaf a   => wfScalar a
  | .accum _,  .accumLeaf a    => wfAccum a
  | .arr,      .arrLeaf a      => wfArr a
  | .pair _ _, .pairNode tl tr => tl.wf && tr.wf

/-- **Whole-State Footprint Adherence (`RespectsWholeTrie`):**
    Allows arbitrary cross-field `ReadOnly` reads across the entire `StateVal` product tree
    (including confluent deltas and array writes computed from sibling `ReadOnly` fields!). -/
structure RespectsWholeTrie {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} (t : ShapeTrie sh)
    (f : StateVal S M E sh → StateVal S M E sh)
    (fp : ProjVal S M E sh → ProjVal S M E sh) : Type where
  wf : t.wf = true
  delta : StateVal S M E sh → DeltaVal M sh
  frame : ∀ s, PreservesNonWrites t s (f s)
  confluentAct : ∀ s, ConfluentMatches cm t s (delta s) (f s)
  deltaLocal : ∀ s1 s2, AgreeOnReads t s1 s2 → AgreeOnDeltas t (delta s1) (delta s2)
  localWrites : ∀ s1 s2, AgreeOnReads t s1 s2 → AgreeOnWrites t (f s1) (f s2)
  projSound : ∀ s pv, ProjMatches t s pv → ProjOutputMatches cm t s pv (delta s) (f s) (fp pv)

private theorem array_empty_writes_preserves {E : Type} {W : IndexSet}
    {a a' : Nat → E}
    (hPres : ∀ i, ¬ W.mem i → a' i = a i) (hEmp : W.isEmpty = true) :
    a' = a := by
  cases W with
  | empty => funext i; exact hPres i (by simp [IndexSet.mem, IndexSet.memBool])
  | set _ => simp [IndexSet.isEmpty] at hEmp
  | all   => simp [IndexSet.isEmpty] at hEmp

/-- Key framing lemma: if `tA` and `tB` are independent and `s'` preserves `tA`'s non-writes,
    then `s` and `s'` agree on all of `tB`'s read footprint! -/
theorem independent_preserves_reads {S M E : Type}
    {sh : Shape} {tA tB : ShapeTrie sh}
    (hWfA : tA.wf = true) (hWfB : tB.wf = true)
    (hIndep : tA.isIndependent tB = true)
    {s s' : StateVal S M E sh}
    (hFrame : PreservesNonWrites tA s s') :
    AgreeOnReads tB s s' := by
  induction sh with
  | scalar =>
    cases tA with | scalarLeaf a =>
    cases tB with | scalarLeaf b =>
    cases b with
    | untouched => trivial
    | confluentWrite _ => cases hWfB
    | arrayIndexed _ _ => cases hWfB
    | _ =>
      cases a with
      | untouched => exact hFrame.symm
      | readOnly => exact hFrame.symm
      | confluentWrite _ => cases hWfA
      | arrayIndexed _ _ => cases hWfA
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | accum op =>
    cases tA with | accumLeaf a =>
    cases tB with | accumLeaf b =>
    cases b with
    | untouched => trivial
    | confluentWrite _ => trivial
    | arrayIndexed _ _ => cases hWfB
    | _ =>
      cases a with
      | untouched => exact hFrame.symm
      | readOnly => exact hFrame.symm
      | arrayIndexed _ _ => cases hWfA
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | arr =>
    cases tA with | arrLeaf a =>
    cases tB with | arrLeaf b =>
    cases b with
    | untouched => trivial
    | confluentWrite _ => cases hWfB
    | readOnly =>
      cases a with
      | untouched => exact hFrame.symm
      | readOnly => exact hFrame.symm
      | arrayIndexed r1 w1 =>
        simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
        exact (array_empty_writes_preserves hFrame hIndep).symm
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | arrayIndexed r2 w2 =>
      cases a with
      | untouched => intro j _; exact congrFun hFrame.symm j
      | readOnly => intro j _; exact congrFun hFrame.symm j
      | arrayIndexed r1 w1 =>
        simp only [ShapeTrie.isIndependent, FieldAccess.isIndependent, Bool.and_eq_true] at hIndep
        rcases hIndep with ⟨⟨⟨⟨_, _⟩, _⟩, hWR⟩, _⟩
        intro j hj
        have hNotW1 : ¬ w1.mem j := fun hw1 => indexSet_isDisjoint_sound w1 r2 hWR j ⟨hw1, hj⟩
        exact (hFrame j hNotW1).symm
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | _ =>
      cases a with
      | untouched => exact hFrame.symm
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | pair l r ihl ihr =>
    cases tA with | pairNode la ra =>
    cases tB with | pairNode lb rb =>
    simp only [ShapeTrie.wf, Bool.and_eq_true] at hWfA hWfB
    simp only [ShapeTrie.isIndependent, Bool.and_eq_true] at hIndep
    rcases s with ⟨sl, sr⟩
    rcases s' with ⟨sl', sr'⟩
    exact ⟨ihl hWfA.1 hWfB.1 hIndep.1 hFrame.1, ihr hWfA.2 hWfB.2 hIndep.2 hFrame.2⟩

theorem projBranchA_matches {S M E : Type} {sh : Shape} (tA : ShapeTrie sh)
    (s : StateVal S M E sh) : ProjMatches tA s (projBranchA tA s) := by
  induction sh with
  | scalar => cases tA with | scalarLeaf a => cases a <;> simp [ProjMatches, projMatchScalar, projBranchA, projLeafA]
  | accum op => cases tA with | accumLeaf a => cases a <;> simp [ProjMatches, projMatchAccum, projBranchA, projLeafA]
  | arr => cases tA with | arrLeaf a => cases a <;> simp [ProjMatches, projMatchArr, projBranchA, projLeafA]
  | pair l r ihl ihr =>
    cases tA with | pairNode la ra =>
    rcases s with ⟨sl, sr⟩
    exact ⟨ihl la sl, ihr ra sr⟩

theorem projBranchB_matches {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} (tA tB : ShapeTrie sh) (s : StateVal S M E sh) :
    ProjMatches tB s (projBranchB cm tA tB s) := by
  induction sh with
  | scalar =>
    cases tA with | scalarLeaf a =>
    cases tB with | scalarLeaf b =>
    cases b <;> simp [ProjMatches, projMatchScalar, projBranchB, projLeafA]
  | accum op =>
    cases tA with | accumLeaf a =>
    cases tB with | accumLeaf b =>
    cases b with
    | untouched => trivial
    | confluentWrite op2 =>
      cases a with
      | confluentWrite op1 =>
        simp only [ProjMatches, projMatchAccum, projBranchB, projAccumB]
        split <;> rfl
      | _ => simp [ProjMatches, projMatchAccum, projBranchB, projAccumB]
    | _ => cases a <;> simp [ProjMatches, projMatchAccum, projBranchB, projAccumB]
  | arr =>
    cases tA with | arrLeaf a =>
    cases tB with | arrLeaf b =>
    cases b <;> simp [ProjMatches, projMatchArr, projBranchB, projLeafA]
  | pair l r ihl ihr =>
    cases tA with | pairNode la ra =>
    cases tB with | pairNode lb rb =>
    rcases s with ⟨sl, sr⟩
    exact ⟨ihl la lb sl, ihr ra rb sr⟩

/-- Coordinatewise stitching & commutation lemma driven by whole-state properties! -/
private theorem stitch_and_commute_core {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} (tA tB : ShapeTrie sh)
    (hWfA : tA.wf = true) (hWfB : tB.wf = true)
    (hIndep : tA.isIndependent tB = true)
    (s fa ga gfa fga : StateVal S M E sh)
    (dAs dAga dBs dBfa : DeltaVal M sh)
    (poA poB : ProjVal S M E sh)
    (hFrameA_s   : PreservesNonWrites tA s fa)
    (hFrameA_ga  : PreservesNonWrites tA ga fga)
    (hFrameB_s   : PreservesNonWrites tB s ga)
    (hFrameB_fa  : PreservesNonWrites tB fa gfa)
    (hConfA_s    : ConfluentMatches cm tA s dAs fa)
    (hConfA_ga   : ConfluentMatches cm tA ga dAga fga)
    (hConfB_s    : ConfluentMatches cm tB s dBs ga)
    (hConfB_fa   : ConfluentMatches cm tB fa dBfa gfa)
    (hDeltaA     : AgreeOnDeltas tA dAs dAga)
    (hDeltaB     : AgreeOnDeltas tB dBs dBfa)
    (hWrA        : AgreeOnWrites tA fa fga)
    (hWrB        : AgreeOnWrites tB ga gfa)
    (hProjA      : ProjOutputMatches cm tA s (projBranchA tA s) dAs fa poA)
    (hProjB      : ProjOutputMatches cm tB s (projBranchB cm tA tB s) dBs ga poB) :
    stitchState cm tA tB s poA poB = gfa ∧ gfa = fga := by
  induction sh with
  | scalar =>
    cases tA with | scalarLeaf a =>
    cases tB with | scalarLeaf b =>
    cases a with
    | confluentWrite _ => cases hWfA
    | arrayIndexed _ _ => cases hWfA
    | untouched =>
      cases b with
      | confluentWrite _ => cases hWfB
      | arrayIndexed _ _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchScalar, projBranchB, projLeafA] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchScalar] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | exclusiveWrite =>
        simp [stitchState, stitchScalar] at hProjB ⊢
        rw [hProjB, hFrameA_ga, ← hWrB]
        exact ⟨rfl, rfl⟩
    | readOnly =>
      cases b with
      | confluentWrite _ => cases hWfB
      | arrayIndexed _ _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchScalar] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchScalar] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | exclusiveWrite => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | exclusiveWrite =>
      cases b with
      | untouched =>
        simp [stitchState, stitchScalar] at hProjA ⊢
        rw [hProjA, hFrameB_fa, ← hWrA]
        exact ⟨rfl, rfl⟩
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | accum op =>
    cases tA with | accumLeaf a =>
    cases tB with | accumLeaf b =>
    cases a with
    | arrayIndexed _ _ => cases hWfA
    | untouched =>
      cases b with
      | arrayIndexed _ _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchAccum, projBranchB, projAccumB] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchAccum] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | confluentWrite op2 =>
        rcases hProjB with ⟨rfl, hpb⟩
        rcases hConfB_s with ⟨_, hga⟩
        rcases hConfB_fa with ⟨_, hgfa⟩
        have hpoB : poB = some ((cm op2).merge s dBs) := hpb s rfl
        have hDeq : dBs = dBfa := hDeltaB
        simp only [stitchState, stitchAccum, hpoB, Option.getD_some]
        rw [hFrameA_s] at hgfa
        rw [hFrameA_ga, hgfa, ← hDeq, ← hga]
        exact ⟨rfl, rfl⟩
      | exclusiveWrite =>
        simp [stitchState, stitchAccum] at hProjB ⊢
        rw [hProjB, hFrameA_ga, ← hWrB]
        exact ⟨rfl, rfl⟩
    | readOnly =>
      cases b with
      | arrayIndexed _ _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchAccum] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchAccum] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | confluentWrite op1 =>
      cases b with
      | arrayIndexed _ _ => cases hWfB
      | untouched =>
        rcases hProjA with ⟨rfl, hpa⟩
        rcases hConfA_s with ⟨_, hfa⟩
        rcases hConfA_ga with ⟨_, hfga⟩
        have hpoA : poA = some ((cm op1).merge s dAs) := hpa s rfl
        have hDeq : dAs = dAga := hDeltaA
        simp only [stitchState, stitchAccum, hpoA, Option.getD_some]
        rw [hFrameB_s] at hfga
        rw [hFrameB_fa, hfga, ← hDeq, ← hfa]
        exact ⟨rfl, rfl⟩
      | confluentWrite op2 =>
        simp only [ShapeTrie.isIndependent, FieldAccess.isIndependent, decide_eq_true_eq] at hIndep
        subst hIndep
        rcases hProjA with ⟨rfl, hpa⟩
        rcases hProjB with ⟨_, hpb⟩
        rcases hConfA_s with ⟨_, hfa⟩
        rcases hConfA_ga with ⟨_, hfga⟩
        rcases hConfB_s with ⟨_, hga⟩
        rcases hConfB_fa with ⟨_, hgfa⟩
        have hDa : dAs = dAga := hDeltaA
        have hDb : dBs = dBfa := hDeltaB
        have hpoA : poA = some ((cm op1).merge s dAs) := hpa s rfl
        have hpoB : poB = some ((cm op1).merge (cm op1).empty dBs) :=
          hpb (cm op1).empty (by simp [projBranchB, projAccumB])
        simp only [stitchState, stitchAccum, and_self, ite_true, hpoA, hpoB, Option.getD_some]
        rw [(cm op1).idLeft dBs, ← hfa, hDb, ← hgfa]
        constructor
        · rfl
        · rw [hgfa, hfa, hfga, hga, ← hDa, ← hDb,
              (cm op1).assoc s dAs dBs, (cm op1).comm dAs dBs, ← (cm op1).assoc s dBs dAs]
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | exclusiveWrite =>
      cases b with
      | untouched =>
        simp [stitchState, stitchAccum] at hProjA ⊢
        rw [hProjA, hFrameB_fa, ← hWrA]
        exact ⟨rfl, rfl⟩
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | arr =>
    cases tA with | arrLeaf a =>
    cases tB with | arrLeaf b =>
    cases a with
    | confluentWrite _ => cases hWfA
    | untouched =>
      cases b with
      | confluentWrite _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchArr, projBranchB, projLeafA] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchArr] at hProjB ⊢
        rw [hProjB, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | arrayIndexed r2 w2 =>
        simp [stitchState, stitchArr] at hProjB ⊢
        rw [hProjB, hFrameA_ga]
        have hEq : ga = gfa := by
          funext i
          by_cases hi : w2.mem i
          · exact hWrB i hi
          · rw [hFrameB_s i hi, hFrameB_fa i hi, hFrameA_s]
        exact ⟨hEq, hEq.symm⟩
      | exclusiveWrite =>
        simp [stitchState, stitchArr] at hProjB ⊢
        rw [hProjB, hFrameA_ga, ← hWrB]
        exact ⟨rfl, rfl⟩
    | readOnly =>
      cases b with
      | confluentWrite _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | readOnly =>
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hFrameA_s, hFrameA_ga, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | arrayIndexed r2 w2 =>
        simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
        have hB1 : ga = s := array_empty_writes_preserves hFrameB_s hIndep
        have hB2 : gfa = fa := array_empty_writes_preserves hFrameB_fa hIndep
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hB2, hFrameA_s, hFrameA_ga, hB1]
        exact ⟨rfl, rfl⟩
      | exclusiveWrite => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | arrayIndexed r1 w1 =>
      cases b with
      | confluentWrite _ => cases hWfB
      | untouched =>
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hFrameB_fa]
        have hEq : fa = fga := by
          funext i
          by_cases hi : w1.mem i
          · exact hWrA i hi
          · rw [hFrameA_s i hi, hFrameA_ga i hi, hFrameB_s]
        exact ⟨rfl, hEq⟩
      | readOnly =>
        simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
        have hA1 : fa = s := array_empty_writes_preserves hFrameA_s hIndep
        have hA2 : fga = ga := array_empty_writes_preserves hFrameA_ga hIndep
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hFrameB_fa, hA1, hA2, hFrameB_s]
        exact ⟨rfl, rfl⟩
      | arrayIndexed r2 w2 =>
        simp only [ShapeTrie.isIndependent, FieldAccess.isIndependent, Bool.and_eq_true] at hIndep
        rcases hIndep with ⟨⟨⟨⟨_, _⟩, hWW⟩, _⟩, _⟩
        simp only [stitchState, stitchArr]
        rw [hProjA, hProjB]
        simp only [Option.getD_some]
        constructor
        · funext i
          unfold patchArray
          by_cases hi : w2.memBool i = true
          · simp only [hi, ite_true]
            exact hWrB i hi
          · simp only [hi]
            exact (hFrameB_fa i hi).symm
        · funext i
          by_cases h1 : w1.mem i
          · have hNotW2 : ¬ w2.mem i := fun h2 => indexSet_isDisjoint_sound w1 w2 hWW i ⟨h1, h2⟩
            rw [hFrameB_fa i hNotW2, hWrA i h1]
          · by_cases h2 : w2.mem i
            · rw [hFrameA_ga i h1, ← hWrB i h2]
            · rw [hFrameB_fa i h2, hFrameA_s i h1, hFrameA_ga i h1, hFrameB_s i h2]
      | exclusiveWrite => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | exclusiveWrite =>
      cases b with
      | untouched =>
        simp [stitchState, stitchArr] at hProjA ⊢
        rw [hProjA, hFrameB_fa, ← hWrA]
        exact ⟨rfl, rfl⟩
      | _ => simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | pair l r ihl ihr =>
    cases tA with | pairNode la ra =>
    cases tB with | pairNode lb rb =>
    simp only [ShapeTrie.wf, Bool.and_eq_true] at hWfA hWfB
    simp only [ShapeTrie.isIndependent, Bool.and_eq_true] at hIndep
    rcases s with ⟨sl, sr⟩
    rcases fa with ⟨fal, far⟩
    rcases ga with ⟨gal, gar⟩
    rcases gfa with ⟨gfal, gfar⟩
    rcases fga with ⟨fgal, fgar⟩
    rcases dAs with ⟨dAsl, dAsr⟩
    rcases dAga with ⟨dAgal, dAgar⟩
    rcases dBs with ⟨dBsl, dBsr⟩
    rcases dBfa with ⟨dBfal, dBfar⟩
    rcases poA with ⟨poAl, poAr⟩
    rcases poB with ⟨poBl, poBr⟩
    have ⟨hL1, hL2⟩ := ihl la lb hWfA.1 hWfB.1 hIndep.1 sl fal gal gfal fgal dAsl dAgal dBsl dBfal poAl poBl
      hFrameA_s.1 hFrameA_ga.1 hFrameB_s.1 hFrameB_fa.1
      hConfA_s.1 hConfA_ga.1 hConfB_s.1 hConfB_fa.1
      hDeltaA.1 hDeltaB.1 hWrA.1 hWrB.1 hProjA.1 hProjB.1
    have ⟨hR1, hR2⟩ := ihr ra rb hWfA.2 hWfB.2 hIndep.2 sr far gar gfar fgar dAsr dAgar dBsr dBfar poAr poBr
      hFrameA_s.2 hFrameA_ga.2 hFrameB_s.2 hFrameB_fa.2
      hConfA_s.2 hConfA_ga.2 hConfB_s.2 hConfB_fa.2
      hDeltaA.2 hDeltaB.2 hWrA.2 hWrB.2 hProjA.2 hProjB.2
    exact ⟨Prod.ext hL1 hR1, Prod.ext hL2 hR2⟩

/-- **MAIN THEOREM 1 — Whole-State Placeholder-Projected Non-Interference & Order Invariance:**
    Covers arbitrary finite product trees WITH cross-field `ReadOnly` reads, `Value::Erased`
    placeholders in untouched slots, `ConfluentSeed(empty)` + `ConfluentFold(merge)` for any
    commutative monoid (even non-cancellative!), and §2.6 `ArrayDisjointMerge`. -/
theorem tree_placeholder_noninterference {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} {tA tB : ShapeTrie sh}
    {f g : StateVal S M E sh → StateVal S M E sh}
    {fp gp : ProjVal S M E sh → ProjVal S M E sh}
    (hA : RespectsWholeTrie cm tA f fp)
    (hB : RespectsWholeTrie cm tB g gp)
    (hIndep : tA.isIndependent tB = true)
    (s : StateVal S M E sh) :
    stitchState cm tA tB s (fp (projBranchA tA s)) (gp (projBranchB cm tA tB s)) = g (f s) ∧
    g (f s) = f (g s) := by
  have hIndepSymm : tB.isIndependent tA = true := by
    rw [shapeTrie_independent_symm]; exact hIndep
  have hReadsB : AgreeOnReads tB s (f s) :=
    independent_preserves_reads hA.wf hB.wf hIndep (hA.frame s)
  have hReadsA : AgreeOnReads tA s (g s) :=
    independent_preserves_reads hB.wf hA.wf hIndepSymm (hB.frame s)
  exact stitch_and_commute_core cm tA tB hA.wf hB.wf hIndep s (f s) (g s) (g (f s)) (f (g s))
    (hA.delta s) (hA.delta (g s)) (hB.delta s) (hB.delta (f s))
    (fp (projBranchA tA s)) (gp (projBranchB cm tA tB s))
    (hA.frame s) (hA.frame (g s)) (hB.frame s) (hB.frame (f s))
    (hA.confluentAct s) (hA.confluentAct (g s)) (hB.confluentAct s) (hB.confluentAct (f s))
    (hA.deltaLocal s (g s) hReadsA) (hB.deltaLocal s (f s) hReadsB)
    (hA.localWrites s (g s) hReadsA) (hB.localWrites s (f s) hReadsB)
    (hA.projSound s (projBranchA tA s) (projBranchA_matches tA s))
    (hB.projSound s (projBranchB cm tA tB s) (projBranchB_matches cm tA tB s))

/-- Concrete cross-field `ReadOnly` witness (`R1V-S1-05`):
    `s = (a, (b, c))`; Branch A reads `a` and updates `b := a + b` (`c` is `Erased`!);
    Branch B reads `a` and updates `c := a * c` (`b` is `Erased`!).
    Directly certified by `tree_placeholder_noninterference`! -/
theorem example_cross_field_readonly_parallel (cm : Nat → CommMonoid Nat)
    (s : StateVal Nat Nat Nat (.pair .scalar (.pair .scalar .scalar))) :
    let sh := Shape.pair .scalar (.pair .scalar .scalar)
    let tA : ShapeTrie sh := .pairNode (.scalarLeaf .readOnly) (.pairNode (.scalarLeaf .exclusiveWrite) (.scalarLeaf .untouched))
    let tB : ShapeTrie sh := .pairNode (.scalarLeaf .readOnly) (.pairNode (.scalarLeaf .untouched) (.scalarLeaf .exclusiveWrite))
    let f  : StateVal Nat Nat Nat sh → StateVal Nat Nat Nat sh := fun (a, (b, c)) => (a, (a + b, c))
    let fp : ProjVal  Nat Nat Nat sh → ProjVal  Nat Nat Nat sh := fun (pa, (pb, pc)) =>
      (pa, (match pa, pb with | some a, some b => some (a + b) | _, _ => none, pc))
    let g  : StateVal Nat Nat Nat sh → StateVal Nat Nat Nat sh := fun (a, (b, c)) => (a, (b, a * c))
    let gp : ProjVal  Nat Nat Nat sh → ProjVal  Nat Nat Nat sh := fun (pa, (pb, pc)) =>
      (pa, (pb, match pa, pc with | some a, some c => some (a * c) | _, _ => none))
    stitchState cm tA tB s (fp (projBranchA tA s)) (gp (projBranchB cm tA tB s)) = g (f s) ∧
    g (f s) = f (g s) := by
  intro sh tA tB f fp g gp
  have hA : RespectsWholeTrie cm tA f fp := {
    wf := rfl
    delta := fun _ => ((), ((), ()))
    frame := fun (a, (b, c)) => ⟨rfl, ⟨trivial, rfl⟩⟩
    confluentAct := fun _ => ⟨trivial, ⟨trivial, trivial⟩⟩
    deltaLocal := fun _ _ _ => ⟨trivial, ⟨trivial, trivial⟩⟩
    localWrites := fun (a1, (b1, _)) (a2, (b2, _)) ⟨ha, hb, _⟩ => by
      subst ha; subst hb; exact ⟨trivial, ⟨rfl, trivial⟩⟩
    projSound := fun (a, (b, c)) (pa, (pb, pc)) ⟨hpa, hpb, _⟩ => by
      dsimp [ProjMatches, projMatchScalar] at hpa hpb
      subst hpa; subst hpb; exact ⟨rfl, ⟨rfl, rfl⟩⟩
  }
  have hB : RespectsWholeTrie cm tB g gp := {
    wf := rfl
    delta := fun _ => ((), ((), ()))
    frame := fun (a, (b, c)) => ⟨rfl, ⟨rfl, trivial⟩⟩
    confluentAct := fun _ => ⟨trivial, ⟨trivial, trivial⟩⟩
    deltaLocal := fun _ _ _ => ⟨trivial, ⟨trivial, trivial⟩⟩
    localWrites := fun (a1, (_, c1)) (a2, (_, c2)) ⟨ha, _, hc⟩ => by
      subst ha; subst hc; exact ⟨trivial, ⟨trivial, rfl⟩⟩
    projSound := fun (a, (b, c)) (pa, (pb, pc)) ⟨hpa, _, hpc⟩ => by
      dsimp [ProjMatches, projMatchScalar] at hpa hpc
      subst hpa; subst hpc; exact ⟨rfl, ⟨rfl, rfl⟩⟩
  }
  exact tree_placeholder_noninterference cm hA hB rfl s

-- ============================================================================
-- 6. `k`-Way `ParState` Wave Commutation & Order-Invariance Theorem
-- ============================================================================

def seqSteps {α : Type} : List (α → α) → α → α
  | [],      s => s
  | f :: fs, s => seqSteps fs (f s)

theorem wave_swap_invariance {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} {tA tB : ShapeTrie sh}
    {f g : StateVal S M E sh → StateVal S M E sh}
    {fp gp : ProjVal S M E sh → ProjVal S M E sh}
    (hA : RespectsWholeTrie cm tA f fp)
    (hB : RespectsWholeTrie cm tB g gp)
    (hIndep : tA.isIndependent tB = true)
    (prefix_steps suffix_steps : List (StateVal S M E sh → StateVal S M E sh))
    (s : StateVal S M E sh) :
    seqSteps (prefix_steps ++ [f, g] ++ suffix_steps) s =
    seqSteps (prefix_steps ++ [g, f] ++ suffix_steps) s := by
  induction prefix_steps generalizing s with
  | nil =>
    simp only [List.nil_append, List.cons_append, seqSteps]
    have hComm := (tree_placeholder_noninterference cm hA hB hIndep s).2
    rw [hComm]
  | cons p ps ih =>
    simp only [List.cons_append, seqSteps]
    exact ih (p s)

theorem seqSteps_append {α : Type} (xs ys : List (α → α)) (s : α) :
    seqSteps (xs ++ ys) s = seqSteps ys (seqSteps xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih => exact ih (x s)

theorem wave_commute_head {α : Type} (f : α → α) (fs : List (α → α))
    (hComm : ∀ g ∈ fs, ∀ s, g (f s) = f (g s)) (s : α) :
    seqSteps fs (f s) = f (seqSteps fs s) := by
  induction fs generalizing s with
  | nil => rfl
  | cons g gs ih =>
    simp only [seqSteps]
    rw [hComm g (by simp) s]
    exact ih (fun h hh => hComm h (by simp [hh])) (g s)

theorem wave_reverse_invariance {α : Type} (steps : List (α → α))
    (hPairComm : ∀ f ∈ steps, ∀ g ∈ steps, ∀ s, g (f s) = f (g s))
    (s : α) :
    seqSteps steps.reverse s = seqSteps steps s := by
  induction steps generalizing s with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.reverse_cons, seqSteps_append, seqSteps]
    have hSub : ∀ a ∈ fs, ∀ b ∈ fs, ∀ x, b (a x) = a (b x) :=
      fun a ha b hb => hPairComm a (by simp [ha]) b (by simp [hb])
    rw [ih hSub s]
    exact (wave_commute_head f fs (fun g hg => hPairComm f (by simp) g (by simp [hg])) s).symm

end AutoPar

end GlamKernel
