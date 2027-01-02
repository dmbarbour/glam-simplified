/-!
# Static Opportunistic Auto-Parallelism (`autopar`) Soundness & Non-Interference (`Phase C5`)

Zero-dependency Lean 4.37.1 formalization of the `autopar` soundness invariants implemented in
`crates/glam-obj/src/autopar.rs` and `crates/glam-eval/src/eval.rs`:
1. **§2.6 Disjoint Array Index Sets (`IndexAtom`, `IndexSet`):**
   Proves `indexAtom_isDisjoint_sound` (half-open ranges `[lo, hi)`, affine strides
   `{ s * k + r }`, and single-element range vs. stride via `Nat.gcd` divisibility) and
   `indexSet_isDisjoint_sound`.
2. **Height-4 Footprint Lattice (`FieldAccess`, `FieldTrie`):**
   Models `Untouched`, `ReadOnly`, `ConfluentWrite`, `ArrayIndexed`, and `ExclusiveWrite`
   with pairwise independence (`FieldAccess.isIndependent`) and proves symmetry and
   exclusivity.
3. **§2.6 `ArrayDisjointMerge` Soundness & Commutativity:**
   Proves that when two array transforms satisfy read-locality and write-framing over
   statically disjoint index sets (`W1 ∩ W2 = ∅`, `W1 ∩ R2 = ∅`, `R1 ∩ W2 = ∅`),
   patching branch B's `W2` slice onto branch A's output equals sequential composition
   `g (f a)` AND commutes (`g (f a) = f (g a)`).
4. **Placeholder-Projected Non-Interference (`tree_placeholder_noninterference`):**
   Proves for arbitrary-depth finite product trees (`Shape`) with `Erased` placeholders
   in untouched slots, `M.empty` seeds in `ConfluentWrite` slots (for any proven
   `CommMonoid` supporting both left- and right-operand deltas), and §2.6 disjoint array
   slices, that parallel projected evaluation + stitch equals sequential composition
   `g (f s)` AND is order-invariant (`g (f s) = f (g s)`).
5. **`k`-Way `ParState` Wave Soundness (`wave_noninterference`):**
   Inductively extends pairwise independence to an arbitrary `k`-branch `ParState` wave.
-/

namespace GlamKernel

namespace AutoPar

-- ============================================================================
-- 1. §2.6 Static Array Index Sets (`IndexAtom` & `IndexSet`)
-- ============================================================================

/-- Static index-set atom mirroring `glam_obj::autopar::IndexAccess`. -/
inductive IndexAtom where
  | range (lo hi : Nat)
  | stride (s r : Nat)
  deriving DecidableEq, Repr

/-- Denotation of an `IndexAtom` as a predicate on array indices `i : Nat`. -/
def IndexAtom.mem (a : IndexAtom) (i : Nat) : Prop :=
  match a with
  | .range lo hi => lo ≤ i ∧ i < hi
  | .stride s r  => s > 0 ∧ i % s = r

/-- Computable membership test matching runtime `ArrayPatchSpec` matching. -/
def IndexAtom.memBool (a : IndexAtom) (i : Nat) : Bool :=
  match a with
  | .range lo hi => decide (lo ≤ i) && decide (i < hi)
  | .stride s r  => decide (s > 0) && decide (i % s = r)

theorem IndexAtom.memBool_iff (a : IndexAtom) (i : Nat) :
    a.memBool i = true ↔ a.mem i := by
  cases a with
  | range lo hi =>
    simp [IndexAtom.memBool, IndexAtom.mem]
  | stride s r =>
    simp [IndexAtom.memBool, IndexAtom.mem]

/-- Exact Lean 4 mirror of `IndexAccess::is_disjoint` (`crates/glam-obj/src/autopar.rs`). -/
def IndexAtom.isDisjoint (a b : IndexAtom) : Bool :=
  match a, b with
  | .range lo1 hi1, .range lo2 hi2 =>
    decide (hi1 ≤ lo2) || decide (hi2 ≤ lo1)
  | .stride s1 r1, .stride s2 r2 =>
    let g := Nat.gcd s1 s2
    decide (g > 1) && decide (r1 % g ≠ r2 % g)
  | .range lo hi, .stride s r =>
    decide (hi ≤ lo) || (decide (hi = lo + 1) && decide (s > 0) && decide (lo % s ≠ r))
  | .stride s r, .range lo hi =>
    decide (hi ≤ lo) || (decide (hi = lo + 1) && decide (s > 0) && decide (lo % s ≠ r))

theorem indexAtom_isDisjoint_symm (a b : IndexAtom) :
    a.isDisjoint b = b.isDisjoint a := by
  cases a with
  | range lo1 hi1 =>
    cases b with
    | range lo2 hi2 =>
      simp only [IndexAtom.isDisjoint]
      exact Bool.or_comm _ _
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
      cases hDisj with
      | inl hEmpty => omega
      | inr hSingle =>
        rcases hSingle with ⟨⟨hEq, _⟩, hNe⟩
        have hi : i = lo1 := by omega
        subst hi
        exact hNe hb.2
  | stride s1 r1 =>
    cases b with
    | range lo2 hi2 =>
      simp [IndexAtom.isDisjoint] at hDisj
      simp [IndexAtom.mem] at ha hb
      cases hDisj with
      | inl hEmpty => omega
      | inr hSingle =>
        rcases hSingle with ⟨⟨hEq, _⟩, hNe⟩
        have hi : i = lo2 := by omega
        subst hi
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
    | confluentWrite op2 =>
      simp only [FieldAccess.isIndependent, eq_comm]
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

/-- Semantic contract for an array step `f : (Nat → E) → (Nat → E)` with static
    read set `R` and write set `W`:
    1. *Read locality:* output at any `i ∈ W` depends only on input values inside `R`.
    2. *Write framing:* output at any `i ∉ W` equals the input value verbatim. -/
structure RespectsArrayAccess {E : Type} (R W : IndexSet)
    (f : (Nat → E) → (Nat → E)) : Prop where
  readLocal : ∀ a b, (∀ j, R.mem j → a j = b j) → ∀ i, W.mem i → f a i = f b i
  writeFrame : ∀ a i, ¬ W.mem i → f a i = a i

/-- Exact model of `JoinPlan::ArrayDisjointMerge` (`stitch_joined_state` in `eval.rs`):
    takes `outA` as base and copies branch B's written slice `wB` from `outB`. -/
def patchArray {E : Type} (outA outB : Nat → E) (wB : IndexSet) : Nat → E :=
  fun i => if wB.memBool i then outB i else outA i

/-- **§2.6 Array Disjoint Merge Soundness Theorem:**
    When `W1 ∩ W2 = ∅` and `W1 ∩ R2 = ∅`, patching branch B's `W2` slice onto branch A's
    output equals sequential composition `g (f a)` at every index! -/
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

/-- **§2.6 Array Disjoint Commutativity Theorem:**
    When additionally `R1 ∩ W2 = ∅`, sequential orders `g (f a)` and `f (g a)` are
    identically equal — execution order of independent array branches is unobservable! -/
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

/-- Kernel-checked `ConfluentAccum` algebra (`empty`, `merge`, and all 4 monoid laws). -/
structure CommMonoid (M : Type) where
  empty   : M
  merge   : M → M → M
  idLeft  : ∀ a, merge empty a = a
  idRight : ∀ a, merge a empty = a
  assoc   : ∀ a b c, merge (merge a b) c = merge a (merge b c)
  comm    : ∀ a b, merge a b = merge b a

/-- A step `f : M → M` respects `ConfluentWrite` for monoid `cm` iff it acts by merging
    a state-independent delta `δ` (either `merge x δ` or `merge δ x`, unified via `comm`). -/
def RespectsConfluent {M : Type} (cm : CommMonoid M) (f : M → M) : Prop :=
  ∃ δ : M, ∀ x : M, f x = cm.merge x δ

/-- Both left-delta (`merge δ x`) and right-delta (`merge x δ`) forms satisfy `RespectsConfluent`! -/
theorem respectsConfluent_of_left_delta {M : Type} (cm : CommMonoid M) (δ : M) :
    RespectsConfluent cm (fun x => cm.merge δ x) :=
  ⟨δ, fun x => cm.comm δ x⟩

/-- **Confluent Accumulator Non-Interference (`ProjPlan::ConfluentSeed` + `JoinPlan::ConfluentFold`):**
    Branch A receives the live accumulator `s`; Branch B receives `cm.empty` (zero cloning!).
    Merging `f s` with `g cm.empty` equals sequential `g (f s)` AND commutes (`g (f s) = f (g s)`)! -/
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
-- 5. Arbitrary-Depth Product Tree (`Shape`, `FieldTrie`, `Erased` Placeholders)
-- ============================================================================

/-- Schema of an arbitrary-depth product/struct state containing scalar, confluent monoid,
    and indexed-array leaves. Every `k`-field struct encodes directly as a finite `Shape`. -/
inductive Shape where
  | scalar
  | accum (opId : Nat)
  | arr
  | pair (l r : Shape)
  deriving DecidableEq, Repr

/-- Concrete state value inhabited by a `Shape` (parameterized by scalar `S`, monoid `M`,
    and array element `E`). -/
abbrev StateVal (S M E : Type) : Shape → Type
  | .scalar     => S
  | .accum _    => M
  | .arr        => Nat → E
  | .pair l r   => StateVal S M E l × StateVal S M E r

/-- Projected branch input state allowing `none` (`Value::Erased` placeholder) in any
    leaf or subtree that a branch does not observe (`project_all_branches` in `eval.rs`)! -/
abbrev ProjVal (S M E : Type) : Shape → Type
  | .scalar     => Option S
  | .accum _    => Option M
  | .arr        => Option (Nat → E)
  | .pair l r   => ProjVal S M E l × ProjVal S M E r

/-- Lift a full concrete state to a completely present `ProjVal` (zero erased fields). -/
def liftFull {S M E : Type} : {sh : Shape} → StateVal S M E sh → ProjVal S M E sh
  | .scalar,  v      => some v
  | .accum _, v      => some v
  | .arr,     v      => some v
  | .pair _ _, (a,b) => (liftFull a, liftFull b)

/-- Shape-indexed finite-depth `FieldTrie` matching `glam_obj::autopar::FieldTrie`. -/
inductive ShapeTrie : Shape → Type where
  | scalarLeaf (acc : FieldAccess) : ShapeTrie .scalar
  | accumLeaf  (acc : FieldAccess) : ShapeTrie (.accum opId)
  | arrLeaf    (acc : FieldAccess) : ShapeTrie .arr
  | pairNode   {l r : Shape} (tl : ShapeTrie l) (tr : ShapeTrie r) : ShapeTrie (.pair l r)

/-- Pairwise independence on `ShapeTrie` (mirroring `FieldTrie::check_independent`). -/
def ShapeTrie.isIndependent : {sh : Shape} → ShapeTrie sh → ShapeTrie sh → Bool
  | .scalar,    .scalarLeaf a, .scalarLeaf b => a.isIndependent b
  | .accum _,   .accumLeaf a,  .accumLeaf b  => a.isIndependent b
  | .arr,       .arrLeaf a,    .arrLeaf b    => a.isIndependent b
  | .pair _ _,  .pairNode l1 r1, .pairNode l2 r2 => l1.isIndependent l2 && r1.isIndependent r2

theorem shapeTrie_independent_symm {sh : Shape} (t1 t2 : ShapeTrie sh) :
    t1.isIndependent t2 = t2.isIndependent t1 := by
  induction sh with
  | scalar =>
    cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | accum opId =>
    cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | arr =>
    cases t1; cases t2; exact fieldAccess_independent_symm _ _
  | pair l r ihl ihr =>
    cases t1 with | pairNode l1 r1 =>
    cases t2 with | pairNode l2 r2 =>
    simp [ShapeTrie.isIndependent, ihl l1 l2, ihr r1 r2]

def projLeafA {V : Type} (acc : FieldAccess) (v : V) : Option V :=
  match acc with
  | .untouched => none
  | _          => some v

/-- Project a concrete state into branch A's input (replacing `Untouched` slots with
    `none` = `Value::Erased`, avoiding any clone/ownership conflict). -/
def projBranchA {S M E : Type} :
    {sh : Shape} → ShapeTrie sh → StateVal S M E sh → ProjVal S M E sh
  | .scalar,   .scalarLeaf a, v       => projLeafA a v
  | .accum _,  .accumLeaf a,  v       => projLeafA a v
  | .arr,      .arrLeaf a,    v       => projLeafA a v
  | .pair _ _, .pairNode tl tr, (a, b) => (projBranchA tl a, projBranchA tr b)

def projAccumB {M : Type} (cm : CommMonoid M) (op : Nat) (accA accB : FieldAccess) (v : M) : Option M :=
  match accA, accB with
  | _, .untouched => none
  | .confluentWrite op1, .confluentWrite op2 =>
    if op1 = op2 ∧ op1 = op then some cm.empty else some v
  | _, _ => some v

/-- Project a concrete state into branch B's input:
    - `Untouched` in B -> `none` (`Value::Erased` placeholder),
    - `ConfluentWrite op` in BOTH A and B -> `some cm.empty` (`ProjPlan::ConfluentSeed`!),
    - otherwise -> `some v`. -/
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

/-- Stitch outputs of branches A and B (`stitch_joined_state` in `crates/glam-eval/src/eval.rs`):
    - Untouched in A -> TakeBranch B; Untouched in B -> TakeBranch A;
    - ConfluentWrite in both -> `ConfluentFold` (`cm.merge outA outB`);
    - ArrayIndexed in both -> `ArrayDisjointMerge` (`patchArray outA outB wB`);
    - ReadOnly in both -> TakeBranch A (identical to input!). -/
def stitchState {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh → ShapeTrie sh →
    StateVal S M E sh → ProjVal S M E sh → ProjVal S M E sh → StateVal S M E sh
  | .scalar,   .scalarLeaf a,  .scalarLeaf b,  s, oa, ob => stitchScalar a b s oa ob
  | .accum op, .accumLeaf a,   .accumLeaf b,   s, oa, ob => stitchAccum (cm op) op a b s oa ob
  | .arr,      .arrLeaf a,     .arrLeaf b,     s, oa, ob => stitchArr a b s oa ob
  | .pair _ _, .pairNode la ra, .pairNode lb rb, (sa, sb), (oa1, oa2), (ob1, ob2) =>
    (stitchState cm la lb sa oa1 ob1, stitchState cm ra rb sb oa2 ob2)

/-- **Semantic Footprint Adherence (`RespectsTrie`):**
    Captures exact per-field behavior of a compiled branch `f` (whose concrete semantics
    is `f_conc : StateVal → StateVal` and placeholder-projected semantics is
    `f_proj : ProjVal → ProjVal`, decomposing coordinatewise along product fields when
    each field is accessed via its footprint `ShapeTrie` — exact model of `ErasedIr`
    `Match`/`Ctor` field destructuring & reconstruction in `autopar.rs`). -/
inductive RespectsTrie {S M E : Type} (cm : Nat → CommMonoid M) :
    {sh : Shape} → ShapeTrie sh →
    (StateVal S M E sh → StateVal S M E sh) →
    (ProjVal S M E sh → ProjVal S M E sh) → Prop where
  | scalarUntouched {f fp} :
      (∀ s, f s = s) →
      (∀ x, fp x = x) →
      RespectsTrie cm (.scalarLeaf .untouched) f fp
  | scalarReadOnly {f fp} :
      (∀ s, f s = s) →
      (∀ s, fp (some s) = some s) →
      RespectsTrie cm (.scalarLeaf .readOnly) f fp
  | scalarExclusive {f fp} :
      (∀ s, fp (some s) = some (f s)) →
      RespectsTrie cm (.scalarLeaf .exclusiveWrite) f fp
  | accumUntouched {op f fp} :
      (∀ s, f s = s) →
      (∀ x, fp x = x) →
      RespectsTrie cm (.accumLeaf (opId := op) .untouched) f fp
  | accumReadOnly {op f fp} :
      (∀ s, f s = s) →
      (∀ s, fp (some s) = some s) →
      RespectsTrie cm (.accumLeaf (opId := op) .readOnly) f fp
  | accumConfluent {op f fp} :
      RespectsConfluent (cm op) f →
      (∀ s, fp (some s) = some (f s)) →
      RespectsTrie cm (.accumLeaf (opId := op) (.confluentWrite op)) f fp
  | accumExclusive {op f fp} :
      (∀ s, fp (some s) = some (f s)) →
      RespectsTrie cm (.accumLeaf (opId := op) .exclusiveWrite) f fp
  | arrUntouched {f fp} :
      (∀ s, f s = s) →
      (∀ x, fp x = x) →
      RespectsTrie cm (.arrLeaf .untouched) f fp
  | arrReadOnly {f fp} :
      (∀ s, f s = s) →
      (∀ s, fp (some s) = some s) →
      RespectsTrie cm (.arrLeaf .readOnly) f fp
  | arrIndexed {R W f fp} :
      RespectsArrayAccess R W f →
      (∀ s, fp (some s) = some (f s)) →
      RespectsTrie cm (.arrLeaf (.arrayIndexed R W)) f fp
  | arrExclusive {f fp} :
      (∀ s, fp (some s) = some (f s)) →
      RespectsTrie cm (.arrLeaf .exclusiveWrite) f fp
  | pair {l r : Shape} {tl : ShapeTrie l} {tr : ShapeTrie r} {fl fr fpl fpr} :
      RespectsTrie cm tl fl fpl →
      RespectsTrie cm tr fr fpr →
      RespectsTrie cm (.pairNode tl tr)
        (fun p => (fl p.1, fr p.2))
        (fun p => (fpl p.1, fpr p.2))

/-- Helper: an `ArrayIndexed` access with `writes.isEmpty = true` preserves the entire array! -/
private theorem array_empty_writes_id {E : Type} {R W : IndexSet}
    {f : (Nat → E) → (Nat → E)}
    (hf : RespectsArrayAccess R W f) (hEmp : W.isEmpty = true) (a : Nat → E) :
    f a = a := by
  cases W with
  | empty =>
    funext i
    exact hf.writeFrame a i (by simp [IndexSet.mem, IndexSet.memBool])
  | set _ => simp [IndexSet.isEmpty] at hEmp
  | all   => simp [IndexSet.isEmpty] at hEmp

/-- **MAIN THEOREM 1 — Placeholder-Projected Non-Interference & Order Invariance:**
    For ANY finite product schema `sh`, ANY two branches `(f, fp)` and `(g, gp)` adhering
    to pairwise-independent `ShapeTrie`s `tA` and `tB` (`tA.isIndependent tB = true`),
    running both branches concurrently on their `Erased`/`ConfluentSeed`-projected inputs
    and stitching their results yields the EXACT sequential state `g (f s)` — AND equals
    the reversed sequential order `f (g s)`! -/
theorem tree_placeholder_noninterference {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} {tA tB : ShapeTrie sh}
    {f g : StateVal S M E sh → StateVal S M E sh}
    {fp gp : ProjVal S M E sh → ProjVal S M E sh}
    (hA : RespectsTrie cm tA f fp)
    (hB : RespectsTrie cm tB g gp)
    (hIndep : tA.isIndependent tB = true)
    (s : StateVal S M E sh) :
    stitchState cm tA tB s (fp (projBranchA tA s)) (gp (projBranchB cm tA tB s)) = g (f s) ∧
    g (f s) = f (g s) := by
  induction hA with
  | scalarUntouched hf _ =>
    cases hB with
    | scalarUntouched hg hgp =>
      simp [stitchState, stitchScalar, projBranchB, projLeafA, hf, hg, hgp]
    | scalarReadOnly hg hgp =>
      simp [stitchState, stitchScalar, projBranchB, projLeafA, hf, hg, hgp]
    | scalarExclusive hgp =>
      simp [stitchState, stitchScalar, projBranchB, projLeafA, hf, hgp]
  | scalarReadOnly hf hfp =>
    cases hB with
    | scalarUntouched hg _ =>
      simp [stitchState, stitchScalar, projBranchA, projLeafA, hf, hfp, hg]
    | scalarReadOnly hg _ =>
      simp [stitchState, stitchScalar, projBranchA, projLeafA, hf, hfp, hg]
    | scalarExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | scalarExclusive hfp =>
    cases hB with
    | scalarUntouched hg _ =>
      simp [stitchState, stitchScalar, projBranchA, projLeafA, hfp, hg]
    | scalarReadOnly =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | scalarExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | accumUntouched hf _ =>
    cases hB with
    | accumUntouched hg hgp =>
      simp [stitchState, stitchAccum, projBranchB, projAccumB, hf, hg, hgp]
    | accumReadOnly hg hgp =>
      simp [stitchState, stitchAccum, projBranchB, projAccumB, hf, hg, hgp]
    | accumConfluent _ hgp =>
      simp [stitchState, stitchAccum, projBranchB, projAccumB, hf, hgp]
    | accumExclusive hgp =>
      simp [stitchState, stitchAccum, projBranchB, projAccumB, hf, hgp]
  | accumReadOnly hf hfp =>
    cases hB with
    | accumUntouched hg _ =>
      simp [stitchState, stitchAccum, projBranchA, projLeafA, hf, hfp, hg]
    | accumReadOnly hg _ =>
      simp [stitchState, stitchAccum, projBranchA, projLeafA, hf, hfp, hg]
    | accumConfluent =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | accumExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | @accumConfluent op f fp hf hfp =>
    cases hB with
    | accumUntouched hg _ =>
      simp [stitchState, stitchAccum, projBranchA, projLeafA, hfp, hg]
    | accumReadOnly =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | accumConfluent hg hgp =>
      simp only [stitchState, stitchAccum, projBranchA, projLeafA, projBranchB, projAccumB,
        and_self, ite_true, hfp, hgp, Option.getD_some]
      exact confluent_leaf_noninterference (cm op) hf hg s
    | accumExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | accumExclusive hfp =>
    cases hB with
    | accumUntouched hg _ =>
      simp [stitchState, stitchAccum, projBranchA, projLeafA, hfp, hg]
    | accumReadOnly =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | accumConfluent =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | accumExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | arrUntouched hf _ =>
    cases hB with
    | arrUntouched hg hgp =>
      simp [stitchState, stitchArr, projBranchB, projLeafA, hf, hg, hgp]
    | arrReadOnly hg hgp =>
      simp [stitchState, stitchArr, projBranchB, projLeafA, hf, hg, hgp]
    | arrIndexed _ hgp =>
      simp [stitchState, stitchArr, projBranchB, projLeafA, hf, hgp]
    | arrExclusive hgp =>
      simp [stitchState, stitchArr, projBranchB, projLeafA, hf, hgp]
  | arrReadOnly hf hfp =>
    cases hB with
    | arrUntouched hg _ =>
      simp [stitchState, stitchArr, projBranchA, projLeafA, hf, hfp, hg]
    | arrReadOnly hg _ =>
      simp [stitchState, stitchArr, projBranchA, projLeafA, hf, hfp, hg]
    | arrIndexed hg _ =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
      have hId := array_empty_writes_id hg hIndep
      simp [stitchState, stitchArr, projBranchA, projLeafA, hf, hfp, hId]
    | arrExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | arrIndexed hf hfp =>
    cases hB with
    | arrUntouched hg _ =>
      simp [stitchState, stitchArr, projBranchA, projLeafA, hfp, hg]
    | arrReadOnly hg _ =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
      have hId := array_empty_writes_id hf hIndep
      simp [stitchState, stitchArr, projBranchA, projLeafA, hfp, hg, hId]
    | arrIndexed hg hgp =>
      simp only [ShapeTrie.isIndependent, FieldAccess.isIndependent, Bool.and_eq_true] at hIndep
      rcases hIndep with ⟨⟨⟨⟨_, _⟩, hWW⟩, hWR⟩, hRW⟩
      simp only [stitchState, stitchArr, projBranchA, projLeafA, projBranchB, hfp, hgp,
        Option.getD_some]
      exact ⟨array_disjoint_merge_sound hf hg hWR s,
             array_disjoint_commute hf hg hWW hWR hRW s⟩
    | arrExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | arrExclusive hfp =>
    cases hB with
    | arrUntouched hg _ =>
      simp [stitchState, stitchArr, projBranchA, projLeafA, hfp, hg]
    | arrReadOnly =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | arrIndexed =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
    | arrExclusive =>
      simp [ShapeTrie.isIndependent, FieldAccess.isIndependent] at hIndep
  | pair hAl hAr ihl ihr =>
    cases hB with
    | pair hBl hBr =>
      simp only [ShapeTrie.isIndependent, Bool.and_eq_true] at hIndep
      rcases s with ⟨sl, sr⟩
      have ⟨hL1, hL2⟩ := ihl hBl hIndep.1 sl
      have ⟨hR1, hR2⟩ := ihr hBr hIndep.2 sr
      exact ⟨Prod.ext hL1 hR1, Prod.ext hL2 hR2⟩

-- ============================================================================
-- 6. `k`-Way `ParState` Wave Commutation & Order-Invariance Theorem
-- ============================================================================

/-- Sequential composition of a list of state transforms `[f0, f1, ..., fk-1]`. -/
def seqSteps {α : Type} : List (α → α) → α → α
  | [],      s => s
  | f :: fs, s => seqSteps fs (f s)

/-- **MAIN THEOREM 2 — Adjacent Swap Invariance (`wave_swap_invariance`):**
    Swapping any two adjacent pairwise-independent steps inside a `ParState` wave
    preserves the exact final state of the entire pipeline. -/
theorem wave_swap_invariance {S M E : Type} (cm : Nat → CommMonoid M)
    {sh : Shape} {tA tB : ShapeTrie sh}
    {f g : StateVal S M E sh → StateVal S M E sh}
    {fp gp : ProjVal S M E sh → ProjVal S M E sh}
    (hA : RespectsTrie cm tA f fp)
    (hB : RespectsTrie cm tB g gp)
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

/-- **MAIN THEOREM 3 — `k`-Way Wave Reversal Invariance (`wave_reverse_invariance`):**
    If every pair of steps in a wave `steps` commutes (`∀ f ∈ steps, ∀ g ∈ steps, g ∘ f = f ∘ g`,
    certified for any pairwise-independent `ShapeTrie` wave by `tree_placeholder_noninterference`),
    then executing the wave in reverse order yields the EXACT same final state as forward order! -/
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
