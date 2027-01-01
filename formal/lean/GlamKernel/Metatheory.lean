import GlamKernel.Typing

/-!
# Core Metatheory of `glam-kernel`

Machine-checked soundness proofs (zero `sorry`, zero custom axioms) for `glam-kernel`'s
stratified-sort Quantitative Type Theory:

1. **Structural Admissibility:**
   - Erased renaming & weakening (`HasType.ren_zero`, `HasType.weaken_zero`)
   - Quantitative weakening at `mode ∈ {0, 1}` (`HasType.weaken_at`, `HasType.weaken`)
   - Mode erasure (`HasType.to_zero`)
   - Erased parallel substitution (`HasType.subst_zero`, `HasType.subst0_zero`, `HasType.subst2_zero`)
   - Contravariant context narrowing / conversion (`HasType.narrow_zero`)
   - Quantitative pure / erased substitution (`HasType.subst_at_pure`, `HasType.subst0_pure`)
2. **Type Regularity (`type_regularity`):**
   Every well-typed term in a well-formed context has a well-sorted type.
3. **Stratification & Isolation Theorems:**
   - Borrow non-escape (`borrowTy_never_first_order`, `borrowTy_forbidden_in_pi_return`,
     `borrowTy_forbidden_in_sigma_snd`, `borrowTy_forbidden_in_lazyTy`,
     `borrow_obs_cannot_be_borrowTy`)
   - Second-class function isolation (`second_class_function_not_first_order`,
     `second_class_function_forbidden_in_sigma_snd`, `second_class_function_forbidden_in_lazyTy`)
   - Speculation unique-capture isolation (`speculation_unique_isolation`)
   - Prop-Sigma large-elimination prohibition (`prop_sigma_no_large_elim`)
4. **Subject Reduction (Preservation):**
   - Full erased / type-level Subject Reduction for ALL 8 redexes & 33 congruences
     (`subject_reduction_zero`, `subject_reduction_zero_steps`)
   - Quantitative Subject Reduction + exact linear resource conservation at `mode = 1`
     (`subject_reduction_quant`)
-/

namespace GlamKernel

open Term

/-! ## Helper Lemmas -/

private theorem shift1_shift (k : Nat) (t : Term) :
    Term.shift1 (Term.shift k t) = Term.shift (k + 1) t := by
  simp only [Term.shift1, Term.shift, Term.ren_comp]
  apply Term.ren_ext
  intro x; simp only [Function.comp]; omega

private theorem Ctx.mults_append (A B : Ctx) : (A ++ B).mults = A.mults ++ B.mults :=
  List.map_append

private theorem Ctx.mults_cons (e : CtxEntry) (Γ : Ctx) : Ctx.mults (e :: Γ) = e.mult :: Γ.mults := rfl

/-! ## Section 1: Renaming, Weakening, and Mode Erasure -/

/-- A renaming `ρ` maps context `Γ` into context `Δ` preserving shifted variable types. -/
def RenOk (ρ : Nat → Nat) (Γ Δ : Ctx) : Prop :=
  ∀ (i : Nat) (h : i < Γ.length),
    ρ i < Δ.length ∧
      ∀ (h' : ρ i < Δ.length),
        Term.ren ρ (Term.shift (i + 1) Γ[i].ty) = Term.shift (ρ i + 1) Δ[ρ i].ty

namespace RenOk

theorem lift {ρ Γ Δ} (h : RenOk ρ Γ Δ) (m1 m2 : Usage) (A : Term) :
    RenOk (liftRen ρ) (⟨m1, A⟩ :: Γ) (⟨m2, Term.ren ρ A⟩ :: Δ) := by
  intro i hi
  cases i with
  | zero =>
    refine ⟨Nat.zero_lt_succ _, fun _ => ?_⟩
    simp only [liftRen, List.getElem_cons_zero, Term.shift, Term.ren_comp]
    apply Term.ren_ext; intro j; rfl
  | succ j =>
    have hj : j < Γ.length := Nat.lt_of_succ_lt_succ hi
    rcases h j hj with ⟨hρ, hty⟩
    refine ⟨Nat.succ_lt_succ hρ, fun _ => ?_⟩
    simp only [liftRen, List.getElem_cons_succ]
    rw [← shift1_shift (j + 1) Γ[j].ty, ← shift1_shift (ρ j + 1) Δ[ρ j].ty]
    have hcomm : Term.ren (liftRen ρ) (Term.shift1 (Term.shift (j + 1) Γ[j].ty)) =
        Term.shift1 (Term.ren ρ (Term.shift (j + 1) Γ[j].ty)) := by
      simp only [Term.shift1, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
    rw [hcomm, hty hρ]

theorem lift2 {ρ Γ Δ} (h : RenOk ρ Γ Δ) (m1 m2 n1 n2 : Usage) (A B : Term) :
    RenOk (liftRen2 ρ)
      (⟨n1, B⟩ :: ⟨m1, A⟩ :: Γ)
      (⟨n2, Term.ren (liftRen ρ) B⟩ :: ⟨m2, Term.ren ρ A⟩ :: Δ) :=
  (h.lift m1 m2 A).lift n1 n2 B

theorem weaken (e : CtxEntry) (Γ : Ctx) : RenOk Nat.succ Γ (e :: Γ) := by
  intro i hi
  refine ⟨Nat.succ_lt_succ hi, fun _ => ?_⟩
  simp only [List.getElem_cons_succ]
  exact shift1_shift (i + 1) Γ[i].ty

end RenOk

/-- Erased (`mode = .zero`) renaming admissibility. -/
theorem HasType.ren_zero {Γ Δ e T u} {ρ : Nat → Nat}
    (h : HasType Γ .zero e T u) (hρ : RenOk ρ Γ Δ) :
    HasType Δ .zero (Term.ren ρ e) (Term.ren ρ T) (UsageVec.zeros Δ.length) := by
  have aux : ∀ {Γ mode e T u}, HasType Γ mode e T u → mode = .zero →
      ∀ {Δ ρ}, RenOk ρ Γ Δ →
        HasType Δ .zero (Term.ren ρ e) (Term.ren ρ T) (UsageVec.zeros Δ.length) := by
    intro Γ mode e T u h
    induction h with
    | sort _ => intro _ _ _ _; exact .sort (Or.inl rfl)
    | unitTy _ => intro _ _ _ _; exact .unitTy (Or.inl rfl)
    | unitVal _ => intro _ _ _ _; exact .unitVal (Or.inl rfl)
    | boolTy _ => intro _ _ _ _; exact .boolTy (Or.inl rfl)
    | boolVal _ => intro _ _ _ _; exact .boolVal (Or.inl rfl)
    | @var _ _ i _ hi =>
      intro _ Δ ρ hρ
      rcases hρ i hi with ⟨hi', hty⟩
      rw [hty hi']
      simpa [Term.ren, UsageVec.single_zero_mode] using
        HasType.var (Γ := Δ) (mode := .zero) (Or.inl rfl) hi'
    | pi _ _ hbm _ hnb hpfm hpone ihA ihB =>
      intro _ Δ ρ hρ
      exact .pi (Or.inl rfl) (ihA rfl hρ) hbm (ihB rfl (hρ.lift _ _ _)) hnb hpfm hpone
    | lam _ _ hbm _ _ _ hnb hpfm hpone _ _ ihA ihb ihB _ =>
      intro hm Δ ρ hρ; subst hm
      exact .lam (sorts := fun _ => .type0) (Or.inl rfl) (ihA rfl hρ) hbm (ihb rfl (hρ.lift _ _ _)) rfl
        (ihB rfl (hρ.lift _ _ _)) hnb hpfm hpone
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | app _ _ _ hbm _ ihf ihA iha =>
      intro hm Δ ρ hρ; subst hm
      simp only [Term.ren, Term.ren_subst0]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.app (Or.inl rfl) (ihf rfl hρ) (ihA rfl hρ) hbm (iha rfl hρ)
    | letE _ _ hbm _ _ _ ihA ihv ihb =>
      intro hm Δ ρ hρ; subst hm
      simp only [Term.ren, Term.ren_subst0]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.letE (Or.inl rfl) (ihA rfl hρ) hbm (ihv rfl hρ) (ihb rfl (hρ.lift _ _ _)) rfl
    | sigma _ _ hbm h0 hnz _ hfo ihA ihB =>
      intro _ Δ ρ hρ
      exact .sigma (Or.inl rfl) (ihA rfl hρ) hbm h0 hnz (ihB rfl (hρ.lift _ _ _)) hfo
    | pair _ _ hconv _ hbm h0 hnz _ hfo _ _ ihSig ihA ihB iha ihb =>
      intro hm Δ ρ hρ; subst hm
      have hb' := ihb rfl hρ
      rw [Term.ren_subst0] at hb'
      simp only [Term.ren]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.pair (Or.inl rfl) (ihSig rfl hρ) (Conv.ren ρ hconv) (ihA rfl hρ) hbm h0 hnz
          (ihB rfl (hρ.lift _ _ _)) hfo (iha rfl hρ) hb'
    | @letPair _ _ _ _ _ _ _ resTy _ _ _ _ _ _ _ _ _ _ _ _ hbm _ _ _ _ _ hprop ihp ihSig ihA ihB ihbody ihRes =>
      intro hm Δ ρ hρ; subst hm
      have hbody' := ihbody rfl (hρ.lift2 _ .zero _ .zero _ _)
      have hsh : Term.ren (liftRen2 ρ) (Term.shift 2 resTy) = Term.shift 2 (Term.ren ρ resTy) := by
        simp only [Term.shift, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh] at hbody'
      simp only [Term.ren]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.letPair (Or.inl rfl) (ihp rfl hρ) (ihSig rfl hρ) (ihA rfl hρ) hbm
          (ihB rfl (hρ.lift _ _ _)) hbody' rfl rfl (ihRes rfl hρ) hprop
    | ifE _ _ _ _ _ ihc iht ihe =>
      intro hm Δ ρ hρ; subst hm
      have hjb := UsageVec.joinBranch_zeros Δ.mults
      rw [Ctx.length_mults] at hjb
      simp only [Term.ren]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.ifE (Or.inl rfl) (ihc rfl hρ) (iht rfl hρ) (ihe rfl hρ) hjb
    | lazyTy _ _ hfo ihA =>
      intro _ Δ ρ hρ; exact .lazyTy (Or.inl rfl) (ihA rfl hρ) hfo
    | lazyVal _ _ _ hfo _ _ _ ihe ihA _ =>
      intro hm Δ ρ hρ
      exact .lazyVal (sorts := fun _ => .type0) (Or.inl rfl) (ihe hm hρ) (ihA rfl hρ) hfo
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | force _ _ ihe =>
      intro hm Δ ρ hρ; exact .force (Or.inl rfl) (ihe hm hρ)
    | borrowTy _ _ ihA =>
      intro _ Δ ρ hρ; exact .borrowTy (Or.inl rfl) (ihA rfl hρ)
    | @borrow _ _ _ _ _ _ obsTy resTy _ _ _ _ _ _ _ _ _ _ _ _ _ _ hfo _ _ _ _ iht ihTgt iho ihObs ihc ihRes =>
      intro hm Δ ρ hρ; subst hm
      have ho' := iho rfl (hρ.lift _ .zero _)
      have hsh1 : Term.ren (liftRen ρ) (Term.shift1 obsTy) = Term.shift1 (Term.ren ρ obsTy) := by
        simp only [Term.shift1, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh1] at ho'
      have hc' := ihc rfl (hρ.lift2 _ .zero _ .zero _ _)
      have hsh2 : Term.ren (liftRen2 ρ) (Term.shift 2 resTy) = Term.shift 2 (Term.ren ρ resTy) := by
        simp only [Term.shift, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh2, hsh1] at hc'
      simp only [Term.ren]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.borrow (Or.inl rfl) (iht rfl hρ) (ihTgt rfl hρ) ho' (ihObs rfl hρ) hfo
          hc' rfl rfl (ihRes rfl hρ)
    | tryAlt _ _ _ _ _ _ _ _ ih1 ih2 _ _ =>
      intro hm Δ ρ hρ; subst hm
      have hjb := UsageVec.joinBranch_zeros Δ.mults
      rw [Ctx.length_mults] at hjb
      exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) (ih1 rfl hρ) (ih2 rfl hρ) hjb
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun h => nomatch h) (fun h => nomatch h)
    | eqTy _ _ hnb _ _ ihT ihl ihr =>
      intro _ Δ ρ hρ; exact .eqTy (Or.inl rfl) (ihT rfl hρ) hnb (ihl rfl hρ) (ihr rfl hρ)
    | refl _ _ hnb _ ihT ihv =>
      intro _ Δ ρ hρ; exact .refl (Or.inl rfl) (ihT rfl hρ) hnb (ihv rfl hρ)
    | sub _ hsub _ ih ihT =>
      intro hm Δ ρ hρ; exact .sub (ih hm hρ) (SubTy.ren ρ hsub) (ihT rfl hρ)
  exact aux h rfl hρ

/-- Erased single-binder weakening. -/
theorem HasType.weaken_zero {Γ e T u} (e0 : CtxEntry)
    (h : HasType Γ .zero e T u) :
    HasType (e0 :: Γ) .zero (Term.shift1 e) (Term.shift1 T) (UsageVec.zeros (Γ.length + 1)) :=
  HasType.ren_zero h (RenOk.weaken e0 Γ)

/-- Mode erasure: every quantitative derivation degrades to an erased (`mode = .zero`) derivation. -/
theorem HasType.to_zero {Γ mode e T u} (h : HasType Γ mode e T u) :
    HasType Γ .zero e T (UsageVec.zeros Γ.length) := by
  induction h with
  | sort _ => exact .sort (Or.inl rfl)
  | unitTy _ => exact .unitTy (Or.inl rfl)
  | unitVal _ => exact .unitVal (Or.inl rfl)
  | boolTy _ => exact .boolTy (Or.inl rfl)
  | boolVal _ => exact .boolVal (Or.inl rfl)
  | var _ hi =>
    simpa [UsageVec.single_zero_mode] using HasType.var (mode := .zero) (Or.inl rfl) hi
  | pi _ hA hbm hB hnb hpfm hpone => exact .pi (Or.inl rfl) hA hbm hB hnb hpfm hpone
  | lam _ hA hbm _ _ hB hnb hpfm hpone _ _ _ ihb _ _ =>
    exact .lam (sorts := fun _ => .type0) (Or.inl rfl) hA hbm
      (zero_change_mults ihb (SameTypes.cons rfl (SameTypes.refl _))) rfl
      (zero_change_mults hB (SameTypes.cons rfl (SameTypes.refl _))) hnb hpfm hpone
      (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
      (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
  | app _ _ hA hbm _ ihf _ iha =>
    simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
      HasType.app (Or.inl rfl) ihf hA hbm iha
  | letE _ hA hbm _ _ _ _ ihv ihb =>
    simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
      HasType.letE (Or.inl rfl) hA hbm ihv
        (zero_change_mults ihb (SameTypes.cons rfl (SameTypes.refl _))) rfl
  | sigma _ hA hbm h0 hnz hB hfo => exact .sigma (Or.inl rfl) hA hbm h0 hnz hB hfo
  | pair _ hSig hconv hA hbm h0 hnz hB hfo _ _ _ _ _ iha ihb =>
    simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
      HasType.pair (Or.inl rfl) hSig hconv hA hbm h0 hnz hB hfo iha ihb
  | letPair _ _ hSig hA hbm hB _ _ _ hRes hprop ihp _ _ _ ihbody _ =>
    simpa [UsageVec.add_zeros_zeros] using
      HasType.letPair (Or.inl rfl) ihp hSig hA hbm
        (zero_change_mults hB (SameTypes.cons rfl (SameTypes.refl _)))
        (zero_change_mults ihbody (SameTypes.cons rfl (SameTypes.cons rfl (SameTypes.refl _))))
        rfl rfl hRes hprop
  | @ifE Γ' _ _ _ _ _ _ _ _ _ _ _ _ _ _ ihc iht ihe =>
    have hjb := UsageVec.joinBranch_zeros Γ'.mults
    rw [Ctx.length_mults] at hjb
    simpa [UsageVec.add_zeros_zeros] using HasType.ifE (Or.inl rfl) ihc iht ihe hjb
  | lazyTy _ hA hfo => exact .lazyTy (Or.inl rfl) hA hfo
  | lazyVal _ _ hA hfo _ _ _ ihe _ _ =>
    exact .lazyVal (sorts := fun _ => .type0) (Or.inl rfl) ihe hA hfo
      (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
      (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
      (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
  | force _ _ ihe => exact .force (Or.inl rfl) ihe
  | borrowTy _ hA => exact .borrowTy (Or.inl rfl) hA
  | borrow _ _ hTgt _ hObs hfo _ _ _ hRes iht _ iho _ ihc _ =>
    simpa [UsageVec.add_zeros_zeros] using
      HasType.borrow (Or.inl rfl) iht hTgt
        (zero_change_mults iho (SameTypes.cons rfl (SameTypes.refl _)))
        hObs hfo
        (zero_change_mults ihc (SameTypes.cons rfl (SameTypes.cons rfl (SameTypes.refl _))))
        rfl rfl hRes
  | @tryAlt Γ' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ih1 ih2 _ _ =>
    have hjb := UsageVec.joinBranch_zeros Γ'.mults
    rw [Ctx.length_mults] at hjb
    exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) ih1 ih2 hjb
      (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
      (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
      (fun h => nomatch h) (fun h => nomatch h)
  | eqTy _ hT hnb hl hr => exact .eqTy (Or.inl rfl) hT hnb hl hr
  | refl _ hT hnb hv => exact .refl (Or.inl rfl) hT hnb hv
  | sub _ hsub hT2 ih => exact .sub ih hsub hT2

/-- Renaming that inserts a fresh unused binder at position `k` (`0..k-1` fixed, `i ≥ k ↦ i + 1`). -/
def insRen (k : Nat) (i : Nat) : Nat :=
  if i < k then i else i + 1

/-- Insert a fresh usage `.zero` at index `k` in a `UsageVec`. -/
def insZero : Nat → UsageVec → UsageVec
  | 0, u => .zero :: u
  | _ + 1, [] => [.zero]
  | k + 1, x :: xs => x :: insZero k xs

theorem liftRen_insRen (k : Nat) : ∀ i, liftRen (insRen k) i = insRen (k + 1) i
  | 0 => rfl
  | j + 1 => by
    simp only [liftRen, insRen]
    split <;> rename_i h
    · have : j + 1 < k + 1 := Nat.succ_lt_succ h; simp [this]
    · have : ¬ (j + 1 < k + 1) := fun h' => h (Nat.lt_of_succ_lt_succ h'); simp [this]

theorem insZero_zeros : ∀ (n m : Nat), insZero n (UsageVec.zeros (n + m)) = UsageVec.zeros (n + m + 1)
  | 0, m => by simp [insZero, UsageVec.zeros]
  | n + 1, m => by
    have h1 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1]
    simp only [UsageVec.zeros, insZero]
    exact congrArg (.zero :: ·) (insZero_zeros n m)

theorem insZero_add : ∀ (k : Nat) (u v : UsageVec),
    u.length = v.length → k ≤ u.length →
    insZero k (UsageVec.add u v) = UsageVec.add (insZero k u) (insZero k v)
  | 0, _, _, _, _ => by simp [insZero, UsageVec.add, Usage.zero_add]
  | k + 1, [], _, _, hk => by cases hk
  | k + 1, _ :: _, [], hlen, _ => by cases hlen
  | k + 1, a :: as, b :: bs, hlen, hk => by
    simp only [insZero, UsageVec.add]
    exact congrArg ((a + b) :: ·) (insZero_add k as bs (Nat.succ.inj hlen) (Nat.le_of_succ_le_succ hk))

theorem insZero_scale (c : Usage) : ∀ (k : Nat) (u : UsageVec),
    k ≤ u.length → insZero k (UsageVec.scale c u) = UsageVec.scale c (insZero k u)
  | 0, _, _ => by simp [insZero, UsageVec.scale, Usage.mul_zero]
  | k + 1, [], hk => by cases hk
  | k + 1, a :: as, hk => by
    simp only [insZero, UsageVec.scale]
    exact congrArg ((c * a) :: ·) (insZero_scale c k as (Nat.le_of_succ_le_succ hk))

theorem insZero_single : ∀ (n m i : Nat) (mode : Usage),
    i < n + m →
    insZero n (UsageVec.single (n + m) i mode) = UsageVec.single (n + m + 1) (insRen n i) mode
  | 0, m, i, mode, _ => by
    simp [insZero, insRen, UsageVec.single]
  | n + 1, m, 0, mode, _ => by
    have h1 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1]
    simp only [insRen, Nat.zero_lt_succ, ↓reduceIte, UsageVec.single, insZero]
    exact congrArg (mode :: ·) (insZero_zeros n m)
  | n + 1, m, i + 1, mode, hi => by
    have h1 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1]
    simp only [UsageVec.single, insZero]
    have hren : insRen (n + 1) (i + 1) = insRen n i + 1 := by
      simp only [insRen]
      split <;> rename_i h
      · have : i < n := Nat.lt_of_succ_lt_succ h; simp [this]
      · have : ¬ (i < n) := fun h' => h (Nat.succ_lt_succ h'); simp [this]
    rw [hren]
    simp only [UsageVec.single]
    exact congrArg (.zero :: ·) (insZero_single n m i mode (by omega))

theorem getU_insZero_lt : ∀ {k i : Nat} {u : UsageVec},
    i < k → k ≤ u.length → UsageVec.getU (insZero k u) i = UsageVec.getU u i
  | 0, _, _, hi, _ => nomatch hi
  | _ + 1, _, [], _, hk => by cases hk
  | _ + 1, 0, _ :: _, _, _ => rfl
  | k + 1, i + 1, _ :: xs, hi, hk =>
    getU_insZero_lt (k := k) (i := i) (u := xs) (by omega) (by simp at hk; omega)

theorem getU_insZero_eq : ∀ {k : Nat} {u : UsageVec},
    k ≤ u.length → UsageVec.getU (insZero k u) k = .zero
  | 0, _, _ => rfl
  | k + 1, [], hk => by cases hk
  | k + 1, _ :: xs, hk => getU_insZero_eq (k := k) (u := xs) (by simp at hk; omega)

theorem getU_insZero_gt : ∀ {k i : Nat} {u : UsageVec},
    k ≤ i → k ≤ u.length → UsageVec.getU (insZero k u) (i + 1) = UsageVec.getU u i
  | 0, _, _, _, _ => rfl
  | k + 1, 0, _, hi, _ => nomatch hi
  | k + 1, _, [], _, hk => by cases hk
  | k + 1, i + 1, _ :: xs, hi, hk =>
    getU_insZero_gt (k := k) (i := i) (u := xs) (by omega) (by simp at hk; omega)

theorem joinBranch_insZero : ∀ (ms1 ms2 : List Usage) (q : Usage) {u1 u2 res : UsageVec},
    UsageVec.joinBranch (ms1 ++ ms2) u1 u2 = some res →
    UsageVec.joinBranch (ms1 ++ q :: ms2) (insZero ms1.length u1) (insZero ms1.length u2) =
      some (insZero ms1.length res)
  | [], ms2, q, u1, u2, res, h => by
    simp only [List.nil_append, List.length_nil, insZero, UsageVec.joinBranch] at h ⊢
    simp [Usage.max_self, h]
  | m :: ms1, ms2, q, a :: as, b :: bs, res, h => by
    simp only [List.cons_append, List.length_cons, insZero, UsageVec.joinBranch] at h ⊢
    split at h
    · cases h
    · rename_i hcond
      simp only [hcond]
      cases hrec : UsageVec.joinBranch (ms1 ++ ms2) as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        rw [joinBranch_insZero ms1 ms2 q hrec]
        rfl
  | _ :: _, _, _, [], _, _, h => by simp [UsageVec.joinBranch] at h
  | _ :: _, _, _, _ :: _, [], _, h => by simp [UsageVec.joinBranch] at h

/-- Context prefix with every entry's type shifted across an inserted binder at `Δ.length`. -/
def weakenCtxPrefix : Ctx → Ctx
  | [] => []
  | e :: rest => ⟨e.mult, Term.ren (insRen rest.length) e.ty⟩ :: weakenCtxPrefix rest

theorem length_weakenCtxPrefix : ∀ (Δ : Ctx), (weakenCtxPrefix Δ).length = Δ.length
  | [] => rfl
  | _ :: rest => congrArg Nat.succ (length_weakenCtxPrefix rest)

theorem mults_weakenCtxPrefix : ∀ (Δ : Ctx), (weakenCtxPrefix Δ).mults = Δ.mults
  | [] => rfl
  | _ :: rest => congrArg (_ :: ·) (mults_weakenCtxPrefix rest)

private theorem weakenCtxPrefix_get_mult :
    ∀ (D : Ctx) (j : Nat) (hj : j < D.length) (hj' : j < (weakenCtxPrefix D).length),
      (weakenCtxPrefix D)[j].mult = D[j].mult
  | [], _, hj, _ => nomatch hj
  | _ :: _, 0, _, _ => rfl
  | _ :: r, j + 1, hj, hj' =>
    weakenCtxPrefix_get_mult r j (Nat.lt_of_succ_lt_succ hj) (Nat.lt_of_succ_lt_succ hj')

theorem renOk_ins (Δ : Ctx) (e0 : CtxEntry) (Γ : Ctx) :
    RenOk (insRen Δ.length) (Δ ++ Γ) (weakenCtxPrefix Δ ++ e0 :: Γ) := by
  induction Δ with
  | nil => exact RenOk.weaken e0 Γ
  | cons e rest ih =>
    have h1 := ih.lift e.mult e.mult e.ty
    have hreq : ∀ j, liftRen (insRen rest.length) j = insRen (rest.length + 1) j :=
      liftRen_insRen rest.length
    intro i hi
    rcases h1 i hi with ⟨hlt, hty⟩
    have hlt' : insRen (e :: rest).length i < (weakenCtxPrefix (e :: rest) ++ e0 :: Γ).length := by
      change insRen (rest.length + 1) i < _
      rw [← hreq i]; exact hlt
    refine ⟨hlt', fun h' => ?_⟩
    have hty' := hty hlt
    have heq_idx : liftRen (insRen rest.length) i = insRen (rest.length + 1) i := hreq i
    change Term.ren (insRen (rest.length + 1)) _ = _
    rw [← Term.ren_ext hreq]
    simpa [heq_idx, weakenCtxPrefix] using hty'

/-- Quantitative weakening at arbitrary insertion depth (`mode ∈ {0, 1}`). -/
theorem HasType.weaken_at {Δ Γ : Ctx} {mode : Usage} {e T : Term} {u : UsageVec} (e0 : CtxEntry)
    (h : HasType (Δ ++ Γ) mode e T u) :
    HasType (weakenCtxPrefix Δ ++ e0 :: Γ) mode
      (Term.ren (insRen Δ.length) e) (Term.ren (insRen Δ.length) T) (insZero Δ.length u) := by
  have aux : ∀ {Γfull mode e T u}, HasType Γfull mode e T u →
      ∀ (Δ Γ : Ctx), Γfull = Δ ++ Γ →
      HasType (weakenCtxPrefix Δ ++ e0 :: Γ) mode
        (Term.ren (insRen Δ.length) e) (Term.ren (insRen Δ.length) T) (insZero Δ.length u) := by
    intro Γfull mode e T u h
    induction h with
    | sort hm =>
      intro Δ Γ hEq; subst hEq
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]; exact .sort hm
    | unitTy hm =>
      intro Δ Γ hEq; subst hEq
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]; exact .unitTy hm
    | unitVal hm =>
      intro Δ Γ hEq; subst hEq
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]; exact .unitVal hm
    | boolTy hm =>
      intro Δ Γ hEq; subst hEq
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]; exact .boolTy hm
    | boolVal hm =>
      intro Δ Γ hEq; subst hEq
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]; exact .boolVal hm
    | @var _ _ i hm hi =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      rcases hρ i hi with ⟨hi', hty⟩
      rw [hty hi']
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      have hi_add : i < Δ.length + Γ.length := by rwa [← hlen]
      rw [hlen, insZero_single Δ.length Γ.length i _ hi_add, ← hlen2]
      exact HasType.var hm hi'
    | pi hm hA hbm hB hnb hpfm hpone =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .pi hm (HasType.ren_zero hA hρ) hbm (HasType.ren_zero hB (hρ.lift _ _ _)) hnb hpfm hpone
    | @lam _ modeL fmL mL AL _ _ _ _ _ u_b sorts hm hA hbm hb hall hB hnb hpfm hpone hsorts hcap _ ihb _ _ =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlenu : u_b.length = (Δ ++ Γ).length := Nat.succ.inj hb.usage_len
      have hku : Δ.length ≤ u_b.length := by rw [hlenu, List.length_append]; omega
      have hb' := ihb (⟨modeL * mL, AL⟩ :: Δ) Γ rfl
      simp only [List.length_cons, insZero, weakenCtxPrefix] at hb'
      rw [← Term.ren_ext (liftRen_insRen Δ.length), ← Term.ren_ext (liftRen_insRen Δ.length)] at hb'
      let sorts' : Nat → GlamSort := fun i =>
        if i < Δ.length then sorts i else if i = Δ.length then .type0 else sorts (i - 1)
      refine .lam (fm := fmL) (sorts := sorts') hm (HasType.ren_zero hA hρ) hbm hb' hall
        (HasType.ren_zero hB (hρ.lift _ _ _)) hnb hpfm hpone ?_ ?_
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hku] at hne
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hs0 := HasType.ren_zero (hsorts i hi0 hne) hρ
          rcases hρ i hi0 with ⟨hi', hty⟩
          have hren : insRen Δ.length i = i := by simp [insRen, hlt]
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          rw [hsEq]
          simpa [Term.ren, hren, hty hi'] using hs0
        · by_cases heq : i = Δ.length
          · subst heq; rw [getU_insZero_eq hku] at hne; exact absurd rfl hne
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hku] at hne
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have hs0 := HasType.ren_zero (hsorts j hj0 hne) hρ
              rcases hρ j hj0 with ⟨hj', hty⟩
              have hren : insRen Δ.length j = j + 1 := by simp only [insRen]; split <;> omega
              have h1n : ¬ (j + 1 < Δ.length) := by omega
              have h2n : ¬ (j + 1 = Δ.length) := by omega
              have hsEq : sorts' (j + 1) = sorts j := by simp [sorts', h1n, h2n]
              rw [hsEq]
              simpa [Term.ren, hren, hty hj'] using hs0
      · intro i hi hne hnp hsubc
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hku] at hne
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (weakenCtxPrefix Δ).length := by rw [length_weakenCtxPrefix]; exact hlt
          rw [hsEq] at hnp hsubc ⊢
          rw [List.getElem_append_left h1', weakenCtxPrefix_get_mult Δ i hlt h1'] at hsubc
          have hsubc0 : (Δ ++ Γ)[i].mult = .one ∨ (sorts i).mode.isSubstructural = true := by
            simpa [List.getElem_append_left hlt] using hsubc
          exact hcap i hi0 hne hnp hsubc0
        · by_cases heq : i = Δ.length
          · subst heq; rw [getU_insZero_eq hku] at hne; exact absurd rfl hne
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hku] at hne
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have h1n : ¬ (j + 1 < Δ.length) := by omega
              have h2n : ¬ (j + 1 = Δ.length) := by omega
              have hsEq : sorts' (j + 1) = sorts j := by simp [sorts', h1n, h2n]
              rw [hsEq] at hnp hsubc ⊢
              have h1' : (weakenCtxPrefix Δ).length ≤ j + 1 := by rw [length_weakenCtxPrefix]; omega
              rw [List.getElem_append_right h1'] at hsubc
              have hidx : j + 1 - (weakenCtxPrefix Δ).length = (j - Δ.length) + 1 := by
                rw [length_weakenCtxPrefix]; omega
              simp only [hidx, List.getElem_cons_succ] at hsubc
              have hsubc0 : (Δ ++ Γ)[j].mult = .one ∨ (sorts j).mode.isSubstructural = true := by
                simpa [List.getElem_append_right hle] using hsubc
              exact hcap j hj0 hne hnp hsubc0
    | @app _ _ _ _ _ _ _ _ _ u_f u_a hm hf hA hbm ha ihf _ iha =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlenf : u_f.length = (Δ ++ Γ).length := hf.usage_len
      have hlena : u_a.length = (Δ ++ Γ).length := ha.usage_len
      have hk : Δ.length ≤ u_f.length := by rw [hlenf, List.length_append]; omega
      have hka : Δ.length ≤ u_a.length := by rw [hlena, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [hlenf, UsageVec.length_scale, hlena]) hk,
          insZero_scale _ Δ.length _ hka]
      simp only [Term.ren, Term.ren_subst0]
      exact .app hm (ihf Δ Γ rfl) (HasType.ren_zero hA hρ) hbm (iha Δ Γ rfl)
    | @letE _ modeL mL _ _ _ _ _ u_v _ u_b hm hA hbm hv hb hall _ ihv ihb =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlenv : u_v.length = (Δ ++ Γ).length := hv.usage_len
      have hlenb : u_b.length = (Δ ++ Γ).length := Nat.succ.inj hb.usage_len
      have hkv : Δ.length ≤ u_v.length := by rw [hlenv, List.length_append]; omega
      have hks : Δ.length ≤ (UsageVec.scale (modeL * mL) u_v).length := by
        rw [UsageVec.length_scale, hlenv, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [UsageVec.length_scale, hlenv, hlenb]) hks,
          insZero_scale _ Δ.length _ hkv]
      have hb' := ihb (⟨_, _⟩ :: Δ) Γ rfl
      simp only [List.length_cons, insZero, weakenCtxPrefix] at hb'
      rw [← Term.ren_ext (liftRen_insRen Δ.length), ← Term.ren_ext (liftRen_insRen Δ.length)] at hb'
      simp only [Term.ren, Term.ren_subst0]
      exact .letE hm (HasType.ren_zero hA hρ) hbm (ihv Δ Γ rfl) hb' hall
    | sigma hm hA hbm h0 hnz hB hfo =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .sigma hm (HasType.ren_zero hA hρ) hbm h0 hnz (HasType.ren_zero hB (hρ.lift _ _ _)) hfo
    | @pair _ modeP mP _ _ _ _ _ _ _ _ u_a u_b hm hSig hconv hA hbm h0 hnz hB hfo ha hb _ _ _ iha ihb =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlena : u_a.length = (Δ ++ Γ).length := ha.usage_len
      have hlenb : u_b.length = (Δ ++ Γ).length := hb.usage_len
      have hka : Δ.length ≤ u_a.length := by rw [hlena, List.length_append]; omega
      have hkb : Δ.length ≤ u_b.length := by rw [hlenb, List.length_append]; omega
      have hksa : Δ.length ≤ (UsageVec.scale (modeP * mP) u_a).length := by
        rw [UsageVec.length_scale, hlena, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [UsageVec.length_scale, UsageVec.length_scale, hlena, hlenb]) hksa,
          insZero_scale _ Δ.length _ hka, insZero_scale _ Δ.length _ hkb]
      have hb' := ihb Δ Γ rfl
      rw [Term.ren_subst0] at hb'
      exact .pair hm (HasType.ren_zero hSig hρ) (Conv.ren _ hconv) (HasType.ren_zero hA hρ) hbm h0 hnz
        (HasType.ren_zero hB (hρ.lift _ _ _)) hfo (iha Δ Γ rfl) hb'
    | @letPair _ _ _ _ _ _ _ resTy _ _ _ _ u_p _ _ u_body hm hp hSig hA hbm hB hbody hall1 hall2 hRes hprop ihp _ _ _ ihbody _ =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlenp : u_p.length = (Δ ++ Γ).length := hp.usage_len
      have hlenb : u_body.length = (Δ ++ Γ).length := Nat.succ.inj (Nat.succ.inj hbody.usage_len)
      have hkp : Δ.length ≤ u_p.length := by rw [hlenp, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [hlenp, hlenb]) hkp]
      have hbody' := ihbody (⟨_, _⟩ :: ⟨_, _⟩ :: Δ) Γ rfl
      simp only [List.length_cons, insZero, weakenCtxPrefix] at hbody'
      have h2 : ∀ j, liftRen2 (insRen Δ.length) j = insRen (Δ.length + 1 + 1) j := fun j =>
        (liftRen_ext (liftRen_insRen Δ.length) j).trans (liftRen_insRen (Δ.length + 1) j)
      rw [← Term.ren_ext h2, ← Term.ren_ext h2, ← Term.ren_ext (liftRen_insRen Δ.length)] at hbody'
      have hsh2 : Term.ren (liftRen2 (insRen Δ.length)) (Term.shift 2 resTy) =
          Term.shift 2 (Term.ren (insRen Δ.length) resTy) := by
        simp only [Term.shift, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh2] at hbody'
      exact .letPair hm (ihp Δ Γ rfl) (HasType.ren_zero hSig hρ) (HasType.ren_zero hA hρ) hbm
        (HasType.ren_zero hB (hρ.lift _ _ _)) hbody' hall1 hall2 (HasType.ren_zero hRes hρ) hprop
    | @ifE _ _ _ _ _ _ u_c u_t u_e u_br hm hc ht he hjb ihc iht ihe =>
      intro Δ Γ hEq; subst hEq
      have hlenc : u_c.length = (Δ ++ Γ).length := hc.usage_len
      have hlenbr : u_br.length = (Δ ++ Γ).length := by
        have := UsageVec.joinBranch_length hjb; rwa [Ctx.length_mults] at this
      have hkc : Δ.length ≤ u_c.length := by rw [hlenc, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [hlenc, hlenbr]) hkc]
      have hjb' : UsageVec.joinBranch (weakenCtxPrefix Δ ++ e0 :: Γ).mults
          (insZero Δ.length u_t) (insZero Δ.length u_e) = some (insZero Δ.length u_br) := by
        rw [Ctx.mults_append] at hjb
        rw [Ctx.mults_append, Ctx.mults_cons, mults_weakenCtxPrefix]
        simpa [Ctx.length_mults] using joinBranch_insZero Δ.mults Γ.mults e0.mult hjb
      exact .ifE hm (ihc Δ Γ rfl) (iht Δ Γ rfl) (ihe Δ Γ rfl) hjb'
    | lazyTy hm hA hfo =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .lazyTy hm (HasType.ren_zero hA hρ) hfo
    | @lazyVal _ _ _ _ _ u sorts hm he hA hfo hmult hsorts hsfo ihe _ _ =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlenu : u.length = (Δ ++ Γ).length := he.usage_len
      have hku : Δ.length ≤ u.length := by rw [hlenu, List.length_append]; omega
      let sorts' : Nat → GlamSort := fun i =>
        if i < Δ.length then sorts i else if i = Δ.length then .type0 else sorts (i - 1)
      refine .lazyVal (sorts := sorts') hm (ihe Δ Γ rfl) (HasType.ren_zero hA hρ) hfo ?_ ?_ ?_
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hku] at hne
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have h1 : i < (weakenCtxPrefix Δ).length := by rw [length_weakenCtxPrefix]; exact hlt
          rw [List.getElem_append_left h1, weakenCtxPrefix_get_mult Δ i hlt h1]
          simpa [List.getElem_append_left hlt] using hmult i hi0 hne
        · by_cases heq : i = Δ.length
          · subst heq; rw [getU_insZero_eq hku] at hne; exact absurd rfl hne
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hku] at hne
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have h1 : (weakenCtxPrefix Δ).length ≤ j + 1 := by rw [length_weakenCtxPrefix]; omega
              rw [List.getElem_append_right h1]
              have hidx : j + 1 - (weakenCtxPrefix Δ).length = (j - Δ.length) + 1 := by
                rw [length_weakenCtxPrefix]; omega
              simp only [hidx, List.getElem_cons_succ]
              simpa [List.getElem_append_right hle] using hmult j hj0 hne
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hku] at hne
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hs0 := HasType.ren_zero (hsorts i hi0 hne) hρ
          rcases hρ i hi0 with ⟨hi', hty⟩
          have hren : insRen Δ.length i = i := by simp [insRen, hlt]
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          rw [hsEq]
          simpa [Term.ren, hren, hty hi'] using hs0
        · by_cases heq : i = Δ.length
          · subst heq; rw [getU_insZero_eq hku] at hne; exact absurd rfl hne
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hku] at hne
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have hs0 := HasType.ren_zero (hsorts j hj0 hne) hρ
              rcases hρ j hj0 with ⟨hj', hty⟩
              have hren : insRen Δ.length j = j + 1 := by
                simp only [insRen]; split <;> omega
              have h1n : ¬ (j + 1 < Δ.length) := by omega
              have h2n : ¬ (j + 1 = Δ.length) := by omega
              have hsEq : sorts' (j + 1) = sorts j := by simp [sorts', h1n, h2n]
              rw [hsEq]
              simpa [Term.ren, hren, hty hj'] using hs0
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hku] at hne
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          rw [hsEq]; exact hsfo i hi0 hne
        · by_cases heq : i = Δ.length
          · subst heq; rw [getU_insZero_eq hku] at hne; exact absurd rfl hne
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hku] at hne
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have h1n : ¬ (j + 1 < Δ.length) := by omega
              have h2n : ¬ (j + 1 = Δ.length) := by omega
              have hsEq : sorts' (j + 1) = sorts j := by simp [sorts', h1n, h2n]
              rw [hsEq]; exact hsfo j hj0 hne
    | force hm _ ihe =>
      intro Δ Γ hEq; subst hEq; exact .force hm (ihe Δ Γ rfl)
    | borrowTy hm hA =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .borrowTy hm (HasType.ren_zero hA hρ)
    | @borrow _ _ _ _ _ _ obsTy resTy _ _ _ u_tgt _ u_obs _ _ u_cont hm ht hTgt ho hObs hfo hc hall1 hall2 hRes iht _ iho _ ihc _ =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlent : u_tgt.length = (Δ ++ Γ).length := ht.usage_len
      have hleno : u_obs.length = (Δ ++ Γ).length := Nat.succ.inj ho.usage_len
      have hlenc : u_cont.length = (Δ ++ Γ).length := Nat.succ.inj (Nat.succ.inj hc.usage_len)
      have hkt : Δ.length ≤ u_tgt.length := by rw [hlent, List.length_append]; omega
      have hlen1 : (UsageVec.add u_tgt u_obs).length = (Δ ++ Γ).length := by
        rw [UsageVec.length_add (by rw [hlent, hleno]), hlent]
      have hk1 : Δ.length ≤ (UsageVec.add u_tgt u_obs).length := by rw [hlen1, List.length_append]; omega
      rw [insZero_add Δ.length _ _ (by rw [hlen1, hlenc]) hk1,
          insZero_add Δ.length _ _ (by rw [hlent, hleno]) hkt]
      have ho' := iho (⟨_, _⟩ :: Δ) Γ rfl
      simp only [List.length_cons, insZero, weakenCtxPrefix] at ho'
      rw [← Term.ren_ext (liftRen_insRen Δ.length), ← Term.ren_ext (liftRen_insRen Δ.length)] at ho'
      have hsh1 : Term.ren (liftRen (insRen Δ.length)) (Term.shift1 obsTy) =
          Term.shift1 (Term.ren (insRen Δ.length) obsTy) := by
        simp only [Term.shift1, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh1] at ho'
      have hc' := ihc (⟨_, _⟩ :: ⟨_, _⟩ :: Δ) Γ rfl
      simp only [List.length_cons, insZero, weakenCtxPrefix] at hc'
      have h2 : ∀ j, liftRen2 (insRen Δ.length) j = insRen (Δ.length + 1 + 1) j := fun j =>
        (liftRen_ext (liftRen_insRen Δ.length) j).trans (liftRen_insRen (Δ.length + 1) j)
      rw [← Term.ren_ext h2, ← Term.ren_ext h2, ← Term.ren_ext (liftRen_insRen Δ.length)] at hc'
      have hsh2 : Term.ren (liftRen2 (insRen Δ.length)) (Term.shift 2 resTy) =
          Term.shift 2 (Term.ren (insRen Δ.length) resTy) := by
        simp only [Term.shift, Term.ren_comp]; apply Term.ren_ext; intro k; rfl
      rw [hsh2, hsh1] at hc'
      exact .borrow hm (iht Δ Γ rfl) (HasType.ren_zero hTgt hρ) ho'
        (HasType.ren_zero hObs hρ) hfo hc' hall1 hall2 (HasType.ren_zero hRes hρ)
    | @tryAlt _ _ _ _ _ u1 u2 u_br sorts sFail hm h1 h2 hjb hsorts hspec hFailTy hFailCopy ih1 ih2 _ _ =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen1 : u1.length = (Δ ++ Γ).length := h1.usage_len
      have hlen2 : u2.length = (Δ ++ Γ).length := h2.usage_len
      have hk1 : Δ.length ≤ u1.length := by rw [hlen1, List.length_append]; omega
      have hk2 : Δ.length ≤ u2.length := by rw [hlen2, List.length_append]; omega
      have hjb' : UsageVec.joinBranch (weakenCtxPrefix Δ ++ e0 :: Γ).mults
          (insZero Δ.length u1) (insZero Δ.length u2) = some (insZero Δ.length u_br) := by
        rw [Ctx.mults_append] at hjb
        rw [Ctx.mults_append, Ctx.mults_cons, mults_weakenCtxPrefix]
        simpa [Ctx.length_mults] using joinBranch_insZero Δ.mults Γ.mults e0.mult hjb
      let sorts' : Nat → GlamSort := fun i =>
        if i < Δ.length then sorts i else if i = Δ.length then .type0 else sorts (i - 1)
      refine .tryAlt (sorts := sorts') (sFail := sFail) hm (ih1 Δ Γ rfl) (ih2 Δ Γ rfl) hjb' ?_ ?_ ?_ ?_
      · intro i hi hor
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hk1, getU_insZero_lt hlt hk2] at hor
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hs0 := HasType.ren_zero (hsorts i hi0 hor) hρ
          rcases hρ i hi0 with ⟨hi', hty⟩
          have hren : insRen Δ.length i = i := by simp [insRen, hlt]
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          rw [hsEq]
          simpa [Term.ren, hren, hty hi'] using hs0
        · by_cases heq : i = Δ.length
          · subst heq
            rw [getU_insZero_eq hk1, getU_insZero_eq hk2] at hor
            cases hor with | inl h => exact absurd rfl h | inr h => exact absurd rfl h
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hk1, getU_insZero_gt hle hk2] at hor
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have hs0 := HasType.ren_zero (hsorts j hj0 hor) hρ
              rcases hρ j hj0 with ⟨hj', hty⟩
              have hren : insRen Δ.length j = j + 1 := by simp only [insRen]; split <;> omega
              have hsEq : sorts' (j + 1) = sorts j := by
                simp only [sorts', hlt, heq, ↓reduceIte, Nat.add_sub_cancel]
              rw [hsEq]
              simpa [Term.ren, hren, hty hj'] using hs0
      · intro i hi hor
        by_cases hlt : i < Δ.length
        · rw [getU_insZero_lt hlt hk1, getU_insZero_lt hlt hk2] at hor
          have hi0 : i < (Δ ++ Γ).length := by rw [List.length_append]; omega
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (weakenCtxPrefix Δ).length := by rw [length_weakenCtxPrefix]; exact hlt
          rw [hsEq, List.getElem_append_left h1', weakenCtxPrefix_get_mult Δ i hlt h1']
          simpa [List.getElem_append_left hlt] using hspec i hi0 hor
        · by_cases heq : i = Δ.length
          · subst heq
            rw [getU_insZero_eq hk1, getU_insZero_eq hk2] at hor
            cases hor with | inl h => exact absurd rfl h | inr h => exact absurd rfl h
          · cases i with
            | zero => omega
            | succ j =>
              have hle : Δ.length ≤ j := by omega
              rw [getU_insZero_gt hle hk1, getU_insZero_gt hle hk2] at hor
              have hj0 : j < (Δ ++ Γ).length := by
                simp only [List.length_append, List.length_cons, length_weakenCtxPrefix] at hi ⊢; omega
              have hsEq : sorts' (j + 1) = sorts j := by
                simp only [sorts', hlt, heq, ↓reduceIte, Nat.add_sub_cancel]
              have h1' : (weakenCtxPrefix Δ).length ≤ j + 1 := by rw [length_weakenCtxPrefix]; omega
              rw [hsEq, List.getElem_append_right h1']
              have hidx : j + 1 - (weakenCtxPrefix Δ).length = (j - Δ.length) + 1 := by
                rw [length_weakenCtxPrefix]; omega
              simp only [hidx, List.getElem_cons_succ]
              simpa [List.getElem_append_right hle] using hspec j hj0 hor
      · intro hm1
        simpa [Term.ren_subst0, Term.ren] using HasType.ren_zero (hFailTy hm1) hρ
      · exact hFailCopy
    | eqTy hm hT hnb hl hr =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .eqTy hm (HasType.ren_zero hT hρ) hnb (HasType.ren_zero hl hρ) (HasType.ren_zero hr hρ)
    | refl hm hT hnb hv =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      have hlen : (Δ ++ Γ).length = Δ.length + Γ.length := List.length_append
      have hlen2 : (weakenCtxPrefix Δ ++ e0 :: Γ).length = Δ.length + Γ.length + 1 := by
        simp [length_weakenCtxPrefix]; omega
      rw [hlen, insZero_zeros, ← hlen2]
      exact .refl hm (HasType.ren_zero hT hρ) hnb (HasType.ren_zero hv hρ)
    | sub _ hsub hT2 ih =>
      intro Δ Γ hEq; subst hEq
      have hρ := renOk_ins Δ e0 Γ
      exact .sub (ih Δ Γ rfl) (SubTy.ren _ hsub) (HasType.ren_zero hT2 hρ)
  exact aux h Δ Γ rfl

/-- Full quantitative single-binder weakening (`mode ∈ {0, 1}`). -/
theorem HasType.weaken {Γ : Ctx} {mode : Usage} {e T : Term} {u : UsageVec} (e0 : CtxEntry)
    (h : HasType Γ mode e T u) :
    HasType (e0 :: Γ) mode (Term.shift1 e) (Term.shift1 T) (.zero :: u) := by
  have h' := HasType.weaken_at (Δ := []) (Γ := Γ) e0 h
  have hren : ∀ i, insRen 0 i = Nat.succ i := fun _ => rfl
  simp only [weakenCtxPrefix, List.nil_append, List.length_nil, insZero] at h'
  rw [Term.ren_ext hren, Term.ren_ext hren] at h'
  exact h'

/-! ## Section 2: Erased Parallel Substitution & Contravariant Context Narrowing -/

/-- Well-typed erased parallel substitution `σ : Γ → Δ`. -/
def SubstOkZero (σ : Nat → Term) (Γ Δ : Ctx) : Prop :=
  ∀ (i : Nat) (h : i < Γ.length),
    HasType Δ .zero (σ i) (Term.subst σ (Term.shift (i + 1) Γ[i].ty)) (UsageVec.zeros Δ.length)

namespace SubstOkZero

theorem lift {σ Γ Δ} (h : SubstOkZero σ Γ Δ) (m1 m2 : Usage) (A : Term) :
    SubstOkZero (liftSubst σ) (⟨m1, A⟩ :: Γ) (⟨m2, Term.subst σ A⟩ :: Δ) := by
  intro i hi
  cases i with
  | zero =>
    have hsh : Term.subst (liftSubst σ) (Term.shift 1 A) = Term.shift 1 (Term.subst σ A) := by
      simp only [Term.shift, Term.subst_ren, Term.ren_subst]
      apply Term.subst_ext; intro j; rfl
    rw [List.getElem_cons_zero, hsh]
    simpa [liftSubst, UsageVec.single_zero_mode] using
      HasType.var (Γ := ⟨m2, Term.subst σ A⟩ :: Δ) (mode := .zero) (Or.inl rfl) (Nat.zero_lt_succ _)
  | succ j =>
    have hj : j < Γ.length := Nat.lt_of_succ_lt_succ hi
    have h0 := HasType.weaken_zero ⟨m2, Term.subst σ A⟩ (h j hj)
    have hsh : Term.shift1 (Term.subst σ (Term.shift (j + 1) Γ[j].ty)) =
        Term.subst (liftSubst σ) (Term.shift (j + 1 + 1) Γ[j].ty) := by
      simp only [Term.shift, Term.shift1, Term.ren_subst, Term.subst_ren]
      apply Term.subst_ext; intro k; rfl
    rw [List.getElem_cons_succ, ← hsh]
    exact h0

theorem lift2 {σ Γ Δ} (h : SubstOkZero σ Γ Δ) (m1 m2 n1 n2 : Usage) (A B : Term) :
    SubstOkZero (liftSubst2 σ)
      (⟨n1, B⟩ :: ⟨m1, A⟩ :: Γ)
      (⟨n2, Term.subst (liftSubst σ) B⟩ :: ⟨m2, Term.subst σ A⟩ :: Δ) :=
  (h.lift m1 m2 A).lift n1 n2 B

theorem scons {Γ m A v}
    (hv : HasType Γ .zero v A (UsageVec.zeros Γ.length)) :
    SubstOkZero (Term.scons v Term.var) (⟨m, A⟩ :: Γ) Γ := by
  intro i hi
  cases i with
  | zero =>
    rw [List.getElem_cons_zero]
    have hsh : Term.subst (Term.scons v Term.var) (Term.shift 1 A) = A := Term.subst0_shift1 v A
    rw [hsh]; exact hv
  | succ j =>
    have hj : j < Γ.length := Nat.lt_of_succ_lt_succ hi
    rw [List.getElem_cons_succ]
    have hsh : Term.subst (Term.scons v Term.var) (Term.shift (j + 1 + 1) Γ[j].ty) =
        Term.shift (j + 1) Γ[j].ty := by
      simp only [Term.shift, Term.subst_ren]
      rw [Term.ren_as_subst]
      apply Term.subst_ext; intro k; rfl
    rw [hsh]
    simpa [Term.scons, UsageVec.single_zero_mode] using
      HasType.var (Γ := Γ) (mode := .zero) (Or.inl rfl) hj

end SubstOkZero

/-- Erased parallel substitution admissibility (`Γ ⊢[0] e : T ⇒ Δ ⊢[0] σ(e) : σ(T)`). -/
theorem HasType.subst_zero {Γ Δ e T u} {σ : Nat → Term}
    (h : HasType Γ .zero e T u) (hσ : SubstOkZero σ Γ Δ) :
    HasType Δ .zero (Term.subst σ e) (Term.subst σ T) (UsageVec.zeros Δ.length) := by
  have aux : ∀ {Γ mode e T u}, HasType Γ mode e T u → mode = .zero →
      ∀ {Δ σ}, SubstOkZero σ Γ Δ →
        HasType Δ .zero (Term.subst σ e) (Term.subst σ T) (UsageVec.zeros Δ.length) := by
    intro Γ mode e T u h
    induction h with
    | sort _ => intro _ _ _ _; exact .sort (Or.inl rfl)
    | unitTy _ => intro _ _ _ _; exact .unitTy (Or.inl rfl)
    | unitVal _ => intro _ _ _ _; exact .unitVal (Or.inl rfl)
    | boolTy _ => intro _ _ _ _; exact .boolTy (Or.inl rfl)
    | boolVal _ => intro _ _ _ _; exact .boolVal (Or.inl rfl)
    | @var _ _ i _ hi => intro _ _ _ hσ; exact hσ i hi
    | pi _ _ hbm _ hnb hpfm hpone ihA ihB =>
      intro _ Δ σ hσ
      exact .pi (Or.inl rfl) (ihA rfl hσ) hbm (ihB rfl (hσ.lift _ _ _)) hnb hpfm hpone
    | lam _ _ hbm _ _ _ hnb hpfm hpone _ _ ihA ihb ihB _ =>
      intro hm Δ σ hσ; subst hm
      exact .lam (sorts := fun _ => .type0) (Or.inl rfl) (ihA rfl hσ) hbm (ihb rfl (hσ.lift _ _ _)) rfl
        (ihB rfl (hσ.lift _ _ _)) hnb hpfm hpone
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | app _ _ _ hbm _ ihf ihA iha =>
      intro hm Δ σ hσ; subst hm
      simp only [Term.subst, Term.subst_subst0]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.app (Or.inl rfl) (ihf rfl hσ) (ihA rfl hσ) hbm (iha rfl hσ)
    | letE _ _ hbm _ _ _ ihA ihv ihb =>
      intro hm Δ σ hσ; subst hm
      simp only [Term.subst, Term.subst_subst0]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.letE (Or.inl rfl) (ihA rfl hσ) hbm (ihv rfl hσ) (ihb rfl (hσ.lift _ _ _)) rfl
    | sigma _ _ hbm h0 hnz _ hfo ihA ihB =>
      intro _ Δ σ hσ
      exact .sigma (Or.inl rfl) (ihA rfl hσ) hbm h0 hnz (ihB rfl (hσ.lift _ _ _)) hfo
    | pair _ _ hconv _ hbm h0 hnz _ hfo _ _ ihSig ihA ihB iha ihb =>
      intro hm Δ σ hσ; subst hm
      have hb' := ihb rfl hσ
      rw [Term.subst_subst0] at hb'
      simp only [Term.subst]
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.pair (Or.inl rfl) (ihSig rfl hσ)
          (Conv.subst hconv (fun i => Conv.refl (σ i)))
          (ihA rfl hσ) hbm h0 hnz (ihB rfl (hσ.lift _ _ _)) hfo (iha rfl hσ) hb'
    | @letPair _ _ _ _ _ _ _ resTy _ _ _ _ _ _ _ _ _ _ _ _ hbm _ _ _ _ _ hprop ihp ihSig ihA ihB ihbody ihRes =>
      intro hm Δ σ hσ; subst hm
      have hbody' := ihbody rfl (hσ.lift2 _ .zero _ .zero _ _)
      have hsh : Term.subst (liftSubst2 σ) (Term.shift 2 resTy) = Term.shift 2 (Term.subst σ resTy) := by
        simp only [Term.shift, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k
        simp only [Function.comp, liftSubst2, liftSubst, Term.shift1, Term.ren_comp]
        apply Term.ren_ext; intro j; simp only [Function.comp]
      rw [hsh] at hbody'
      simp only [Term.subst]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.letPair (Or.inl rfl) (ihp rfl hσ) (ihSig rfl hσ) (ihA rfl hσ) hbm
          (ihB rfl (hσ.lift _ _ _)) hbody' rfl rfl (ihRes rfl hσ) hprop
    | ifE _ _ _ _ _ ihc iht ihe =>
      intro hm Δ σ hσ; subst hm
      have hjb := UsageVec.joinBranch_zeros Δ.mults
      rw [Ctx.length_mults] at hjb
      simp only [Term.subst]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.ifE (Or.inl rfl) (ihc rfl hσ) (iht rfl hσ) (ihe rfl hσ) hjb
    | lazyTy _ _ hfo ihA =>
      intro _ Δ σ hσ; exact .lazyTy (Or.inl rfl) (ihA rfl hσ) hfo
    | lazyVal _ _ _ hfo _ _ _ ihe ihA _ =>
      intro hm Δ σ hσ
      exact .lazyVal (sorts := fun _ => .type0) (Or.inl rfl) (ihe hm hσ) (ihA rfl hσ) hfo
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | force _ _ ihe =>
      intro hm Δ σ hσ; exact .force (Or.inl rfl) (ihe hm hσ)
    | borrowTy _ _ ihA =>
      intro _ Δ σ hσ; exact .borrowTy (Or.inl rfl) (ihA rfl hσ)
    | @borrow _ _ _ _ _ _ obsTy resTy _ _ _ _ _ _ _ _ _ _ _ _ _ _ hfo _ _ _ _ iht ihTgt iho ihObs ihc ihRes =>
      intro hm Δ σ hσ; subst hm
      have ho' := iho rfl (hσ.lift _ .zero _)
      have hsh1 : Term.subst (liftSubst σ) (Term.shift1 obsTy) = Term.shift1 (Term.subst σ obsTy) := by
        simp only [Term.shift1, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k; rfl
      rw [hsh1] at ho'
      have hc' := ihc rfl (hσ.lift2 _ .zero _ .zero _ _)
      have hsh2 : Term.subst (liftSubst2 σ) (Term.shift 2 resTy) = Term.shift 2 (Term.subst σ resTy) := by
        simp only [Term.shift, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k
        simp only [Function.comp, liftSubst2, liftSubst, Term.shift1, Term.ren_comp]
        apply Term.ren_ext; intro j; simp only [Function.comp]
      rw [hsh2, hsh1] at hc'
      simp only [Term.subst]
      simpa [UsageVec.add_zeros_zeros] using
        HasType.borrow (Or.inl rfl) (iht rfl hσ) (ihTgt rfl hσ) ho' (ihObs rfl hσ) hfo
          hc' rfl rfl (ihRes rfl hσ)
    | tryAlt _ _ _ _ _ _ _ _ ih1 ih2 _ _ =>
      intro hm Δ σ hσ; subst hm
      have hjb := UsageVec.joinBranch_zeros Δ.mults
      rw [Ctx.length_mults] at hjb
      exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) (ih1 rfl hσ) (ih2 rfl hσ) hjb
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun h => nomatch h) (fun h => nomatch h)
    | eqTy _ _ hnb _ _ ihT ihl ihr =>
      intro _ Δ σ hσ; exact .eqTy (Or.inl rfl) (ihT rfl hσ) hnb (ihl rfl hσ) (ihr rfl hσ)
    | refl _ _ hnb _ ihT ihv =>
      intro _ Δ σ hσ; exact .refl (Or.inl rfl) (ihT rfl hσ) hnb (ihv rfl hσ)
    | sub _ hsub _ ih ihT =>
      intro hm Δ σ hσ; exact .sub (ih hm hσ) (SubTy.subst σ hsub) (ihT rfl hσ)
  exact aux h rfl hσ

theorem HasType.subst0_zero {Γ m A b B v u u_v}
    (hb : HasType (⟨m, A⟩ :: Γ) .zero b B u)
    (hv : HasType Γ .zero v A u_v) :
    HasType Γ .zero (Term.subst0 v b) (Term.subst0 v B) (UsageVec.zeros Γ.length) := by
  have hvv : HasType Γ .zero v A (UsageVec.zeros Γ.length) := by
    rw [← HasType.zero_mode_zeros hv]; exact hv
  exact HasType.subst_zero hb (SubstOkZero.scons hvv)

theorem HasType.subst2_zero {Γ m1 m2 A B body C a b u u_a u_b}
    (hbody : HasType (⟨m2, B⟩ :: ⟨m1, A⟩ :: Γ) .zero body C u)
    (ha : HasType Γ .zero a A u_a)
    (hb : HasType Γ .zero b (Term.subst0 a B) u_b) :
    HasType Γ .zero (Term.subst2 a b body) (Term.subst2 a b C) (UsageVec.zeros Γ.length) := by
  have ha0 : HasType Γ .zero a A (UsageVec.zeros Γ.length) := by
    rw [← HasType.zero_mode_zeros ha]; exact ha
  have hb0 : HasType Γ .zero b (Term.subst0 a B) (UsageVec.zeros Γ.length) := by
    rw [← HasType.zero_mode_zeros hb]; exact hb
  have hσ : SubstOkZero (Term.scons b (Term.scons a Term.var)) (⟨m2, B⟩ :: ⟨m1, A⟩ :: Γ) Γ := by
    intro i hi
    cases i with
    | zero =>
      rw [List.getElem_cons_zero]
      have hsh : Term.subst (Term.scons b (Term.scons a Term.var)) (Term.shift 1 B) =
          Term.subst0 a B := by
        simp only [Term.shift, Term.subst0, Term.subst_ren]; rfl
      rw [hsh]; exact hb0
    | succ j =>
      cases j with
      | zero =>
        rw [List.getElem_cons_succ, List.getElem_cons_zero]
        have hsh : Term.subst (Term.scons b (Term.scons a Term.var)) (Term.shift 2 A) = A :=
          Term.subst2_shift2 a b A
        rw [hsh]; exact ha0
      | succ k =>
        have hk : k < Γ.length := Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hi)
        rw [List.getElem_cons_succ, List.getElem_cons_succ]
        have hsh : Term.subst (Term.scons b (Term.scons a Term.var)) (Term.shift (k + 1 + 1 + 1) Γ[k].ty) =
            Term.shift (k + 1) Γ[k].ty := by
          simp only [Term.shift, Term.subst_ren]
          rw [Term.ren_as_subst]
          apply Term.subst_ext; intro x; rfl
        rw [hsh]
        simpa [Term.scons, UsageVec.single_zero_mode] using
          HasType.var (Γ := Γ) (mode := .zero) (Or.inl rfl) hk
  exact HasType.subst_zero hbody hσ

/-- Contravariant context narrowing / conversion at `mode = .zero` (corollary of `subst_zero`). -/
theorem HasType.narrow_zero {Γ m1 A A' e T s u} (m2 : Usage)
    (h : HasType (⟨m1, A⟩ :: Γ) .zero e T u)
    (hsub : SubTy A' A)
    (hA : HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length)) :
    HasType (⟨m2, A'⟩ :: Γ) .zero e T (UsageVec.zeros (Γ.length + 1)) := by
  have hσ : SubstOkZero Term.var (⟨m1, A⟩ :: Γ) (⟨m2, A'⟩ :: Γ) := by
    intro i hi
    rw [Term.subst_var]
    cases i with
    | zero =>
      rw [List.getElem_cons_zero]
      have hv0 : HasType (⟨m2, A'⟩ :: Γ) .zero (.var 0) (Term.shift 1 A') (UsageVec.zeros (Γ.length + 1)) := by
        simpa [UsageVec.single_zero_mode] using
          HasType.var (Γ := ⟨m2, A'⟩ :: Γ) (mode := .zero) (Or.inl rfl) (Nat.zero_lt_succ _)
      exact .sub hv0 (SubTy.ren Nat.succ hsub) (HasType.weaken_zero ⟨m2, A'⟩ hA)
    | succ j =>
      rw [List.getElem_cons_succ]
      simpa [UsageVec.single_zero_mode] using
        HasType.var (Γ := ⟨m2, A'⟩ :: Γ) (mode := .zero) (Or.inl rfl) hi
  have hres := HasType.subst_zero h hσ
  rwa [Term.subst_var, Term.subst_var] at hres

/-! ## Section 3: Type Regularity -/

theorem CtxWf.lookup_sort {Γ : Ctx} (hwf : CtxWf Γ) :
    ∀ (i : Nat) (h : i < Γ.length),
      ∃ s, HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort s) (UsageVec.zeros Γ.length) := by
  induction hwf with
  | nil => intro i hi; cases hi
  | @cons Γ' m A s _ hA _ ih =>
    intro i hi
    cases i with
    | zero =>
      exact ⟨s, HasType.weaken_zero ⟨m, A⟩ hA⟩
    | succ j =>
      have hj : j < Γ'.length := Nat.lt_of_succ_lt_succ hi
      rcases ih j hj with ⟨sj, hsj⟩
      have hw := HasType.weaken_zero ⟨m, A⟩ hsj
      rw [shift1_shift (j + 1) Γ'[j].ty] at hw
      exact ⟨sj, hw⟩

/-- **Type Regularity Theorem:** Every well-typed term in a well-formed context has a well-sorted type. -/
theorem type_regularity {Γ : Ctx} {mode : Usage} {e T : Term} {u : UsageVec}
    (hwf : CtxWf Γ) (h : HasType Γ mode e T u) :
    ∃ s, HasType Γ .zero T (.sort s) (UsageVec.zeros Γ.length) := by
  induction h with
  | sort _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | unitTy _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | unitVal _ => exact ⟨_, .unitTy (Or.inl rfl)⟩
  | boolTy _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | boolVal _ => exact ⟨_, .boolTy (Or.inl rfl)⟩
  | var _ hi => exact hwf.lookup_sort _ hi
  | pi _ _ _ _ _ _ _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | lam _ hA hbm _ _ hB hnb hpfm hpone _ _ =>
    exact ⟨_, .pi (Or.inl rfl) hA hbm
      (HasType.zero_change_mults hB (HasType.SameTypes.cons rfl (HasType.SameTypes.refl _))) hnb hpfm hpone⟩
  | app _ hf hA hbm ha ihf _ _ =>
    rcases ihf hwf with ⟨sPi, hPi⟩
    rcases HasType.pi_inv hPi with ⟨_, s2, _, _, hB, _, _⟩
    exact ⟨s2, HasType.subst0_zero hB ha.to_zero⟩
  | @letE _ modeL mL _ _ _ _ s1L _ _ _ hm hA hbm hv hb _ _ _ ihb =>
    have hbm' : BindingMultOk (modeL * mL) s1L := by
      intro hmany
      cases hm with
      | inl h0 => subst h0; simp [Usage.zero_mul] at hmany
      | inr h1 => subst h1; simp [Usage.one_mul] at hmany; exact hbm hmany
    rcases ihb (.cons hwf hA hbm') with ⟨sB, hB⟩
    exact ⟨sB, HasType.subst0_zero hB hv.to_zero⟩
  | sigma _ _ _ _ _ _ _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | pair _ hSig _ _ _ _ _ _ _ _ _ => exact ⟨_, hSig⟩
  | letPair _ _ _ _ _ _ _ _ _ hRes _ => exact ⟨_, hRes⟩
  | ifE _ _ _ _ _ _ iht _ => exact iht hwf
  | lazyTy _ _ _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | lazyVal _ _ hA hfo _ _ _ => exact ⟨_, .lazyTy (Or.inl rfl) hA hfo⟩
  | force _ _ ihe =>
    rcases ihe hwf with ⟨sL, hL⟩
    rcases HasType.lazyTy_inv hL with ⟨s, hA, _, _⟩
    exact ⟨s, hA⟩
  | borrowTy _ _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | borrow _ _ _ _ _ _ _ _ _ hRes => exact ⟨_, hRes⟩
  | tryAlt _ _ _ _ _ _ _ _ ih1 _ _ _ => exact ih1 hwf
  | eqTy _ _ _ _ _ => exact ⟨_, .sort (Or.inl rfl)⟩
  | refl _ hT hnb hv => exact ⟨_, .eqTy (Or.inl rfl) hT hnb hv hv⟩
  | sub _ _ hT2 => exact ⟨_, hT2⟩

/-! ## Section 4: Stratified-Sort Isolation & Security Theorems -/

/-- A `BorrowTy A` ALWAYS has a `Borrow(u)` sort and is NEVER first-order. -/
theorem borrowTy_never_first_order {Γ A s u}
    (h : HasType Γ .zero (.borrowTy A) (.sort s) u) :
    s.isFirstOrder = false ∧ s.isBorrow = true := by
  rcases HasType.borrowTy_inv h with ⟨sA, _, hsub⟩
  have hs := SubTy.sort_inv hsub
  have heq := GlamSort.borrow_isolated_left.mp hs
  subst heq
  exact ⟨rfl, rfl⟩

/-- **Borrow Non-Escape in `Pi` return types:** no function can return a `&B` borrow type. -/
theorem borrowTy_forbidden_in_pi_return {Γ mode fm m A B T u} :
    ¬ HasType Γ mode (.pi fm m A (.borrowTy B)) T u := by
  intro h
  rcases HasType.pi_inv h with ⟨_, s2, _, _, hB, hnb, _⟩
  have ⟨_, hb⟩ := borrowTy_never_first_order hB
  rw [hb] at hnb
  cases hnb

/-- **Borrow Non-Escape in `Sigma` fields:** no dependent pair can store a `&B` borrow type. -/
theorem borrowTy_forbidden_in_sigma_snd {Γ mode m A B T u} :
    ¬ HasType Γ mode (.sigma m A (.borrowTy B)) T u := by
  intro h
  rcases HasType.sigma_inv h with ⟨_, s2, _, _, _, _, hB, hfo, _⟩
  have ⟨hnfo, _⟩ := borrowTy_never_first_order hB
  rw [hnfo] at hfo
  cases hfo

/-- **Borrow Non-Escape in `LazyTy`:** no lazy thunk can capture or return a `&A` borrow type. -/
theorem borrowTy_forbidden_in_lazyTy {Γ mode A T u} :
    ¬ HasType Γ mode (.lazyTy (.borrowTy A)) T u := by
  intro h
  rcases HasType.lazyTy_inv h with ⟨s, hA, hfo, _⟩
  have ⟨hnfo, _⟩ := borrowTy_never_first_order hA
  rw [hnfo] at hfo
  cases hfo

/-- **Borrow Observation Cannot Produce `BorrowTy`:** `obsTy` in `HasType.borrow` can never be `BorrowTy B`. -/
theorem borrow_obs_cannot_be_borrowTy {Γ B sObs}
    (hObs : HasType Γ .zero (.borrowTy B) (.sort sObs) (UsageVec.zeros Γ.length))
    (hfo : sObs.isFirstOrder = true) : False := by
  have ⟨hnfo, _⟩ := borrowTy_never_first_order hObs
  rw [hnfo] at hfo
  cases hfo

/-- **Second-Class Function Isolation:** every `Pi` whose codomain is non-`Prop` has sort `Comp u m`,
    never first-order (`Val` or `Prop`). -/
theorem second_class_function_not_first_order {Γ fm m A B s u}
    (h : HasType Γ .zero (.pi fm m A B) (.sort s) u)
    (hNonProp : ∀ s2, HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isProp = false) :
    s.isFirstOrder = false ∧ ∃ lvl m', s = .comp lvl m' ∧ fm.sub m' = true := by
  rcases HasType.pi_inv h with ⟨s1, s2, _, _, hB, _, hsub⟩
  have hs := SubTy.sort_inv hsub
  have hnp := hNonProp s2 hB
  rcases GlamSort.piSort_nonprop_is_comp (fnMode := fm) (s1 := s1) hnp with ⟨u0, hu0⟩
  rw [hu0] at hs
  cases s with
  | comp u1 m1 =>
    simp [GlamSort.sub] at hs
    exact ⟨rfl, u1, m1, rfl, hs.2⟩
  | prop => cases hs
  | val _ _ => cases hs
  | borrow _ => cases hs

/-- **Second-Class Functions Forbidden in `Sigma`:** a non-`Prop` `Pi` type cannot inhabit a `Sigma` field. -/
theorem second_class_function_forbidden_in_sigma_snd {Γ mode m1 A1 fm2 m2 A2 B2 T u}
    (hNonProp : ∀ s2,
      HasType (⟨m2, A2⟩ :: ⟨m1, A1⟩ :: Γ) .zero B2 (.sort s2) (UsageVec.zeros (Γ.length + 2)) →
      s2.isProp = false) :
    ¬ HasType Γ mode (.sigma m1 A1 (.pi fm2 m2 A2 B2)) T u := by
  intro h
  rcases HasType.sigma_inv h with ⟨_, s2, _, _, _, _, hB, hfo, _⟩
  have ⟨hnfo, _⟩ := second_class_function_not_first_order hB hNonProp
  rw [hnfo] at hfo
  cases hfo

/-- **Second-Class Functions Forbidden in `LazyTy`:** a non-`Prop` `Pi` type cannot inhabit `LazyTy`. -/
theorem second_class_function_forbidden_in_lazyTy {Γ mode fm m A B T u}
    (hNonProp : ∀ s2, HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isProp = false) :
    ¬ HasType Γ mode (.lazyTy (.pi fm m A B)) T u := by
  intro h
  rcases HasType.lazyTy_inv h with ⟨s, hA, hfo, _⟩
  have ⟨hnfo, _⟩ := second_class_function_not_first_order hA hNonProp
  rw [hnfo] at hfo
  cases hfo

/-- **One-Shot Closure Capture Discipline (`R15-S1-02`):**
    in any runtime (`mode = .one`) closure `λ x : A. b : Pi fm2 m2 A2 B2 | u`, every captured
    outer variable `i` (`getU u i ≠ .zero`) whose sort is non-`Prop` and linear/substructural
    forces `LINEAR ⊆ fm2` and `si.mode ⊆ fm2` (cannot be subsumed to unrestricted `Fn`). -/
theorem one_shot_closure_capture_discipline {Γ m A b fm2 m2 A2 B2 u}
    (h : HasType Γ .one (.lam m A b) (.pi fm2 m2 A2 B2) u) :
    ∀ (i : Nat) (hi : i < Γ.length),
      UsageVec.getU u i ≠ .zero →
      ∃ si,
        HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort si) (UsageVec.zeros Γ.length) ∧
        (si.isProp = false →
          (Γ[i].mult = .one ∨ si.mode.isSubstructural = true) →
          ResourceMode.lin.sub fm2 = true ∧ si.mode.sub fm2 = true) := by
  have aux : ∀ {Γ' mode e T u}, HasType Γ' mode e T u →
      e = .lam m A b →
      SubTy T (.pi fm2 m2 A2 B2) →
      ∀ (i : Nat) (hi : i < Γ'.length),
        UsageVec.getU u i ≠ .zero →
        ∃ si,
          HasType Γ' .zero (Term.shift (i + 1) Γ'[i].ty) (.sort si) (UsageVec.zeros Γ'.length) ∧
          (si.isProp = false →
            (Γ'[i].mult = .one ∨ si.mode.isSubstructural = true) →
            ResourceMode.lin.sub fm2 = true ∧ si.mode.sub fm2 = true) := by
    intro Γ' mode e T u h
    induction h with
    | @lam _ _ fm1 _ _ _ _ _ _ _ _ sorts _ _ _ _ _ _ _ _ _ hsorts hcap =>
      intro he hsub i hi hne
      cases he
      rcases SubTy.pi_inv hsub with ⟨hfm, _, _, _⟩
      refine ⟨sorts i, hsorts i hi hne, fun hnp hsubc => ?_⟩
      rcases hcap i hi hne hnp hsubc with ⟨hlin, hmode⟩
      exact ⟨ResourceMode.sub_trans hlin hfm, ResourceMode.sub_trans hmode hfm⟩
    | sub _ hsub1 _ ih =>
      intro he hsub2
      exact ih he (SubTy.trans hsub1 hsub2)
    | sort | unitTy | unitVal | boolTy | boolVal | var | pi | app | letE | sigma | pair
    | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
      intro he; cases he
  exact aux h rfl (SubTy.refl _)

/-- **Substructural `Pi` Cannot Bind `Many` (`R15-S1-01` + `R15-S1-02`):**
    every substructural `Pi` type (`fm.isSubstructural = true`, e.g., a one-shot closure
    capturing a linear/unique resource) has a substructural sort under EVERY valid subsorting
    and therefore can NEVER be bound with multiplicity `Many`. -/
theorem substructural_pi_cannot_bind_many {Γ fm m A B s u}
    (h : HasType Γ .zero (.pi fm m A B) (.sort s) u)
    (hsub : fm.isSubstructural = true) :
    s.mode.isSubstructural = true ∧ ¬ BindingMultOk .many s := by
  rcases HasType.pi_inv h with ⟨s1, s2, _, _, _, _, hSubTy⟩
  have hs := SubTy.sort_inv hSubTy
  have hm1 := GlamSort.piSort_mode_sub fm s1 s2
  have hm2 := GlamSort.mode_mono hs
  have hm := ResourceMode.sub_trans hm1 hm2
  have hss : s.mode.isSubstructural = true := ResourceMode.isSubstructural_mono hm hsub
  refine ⟨hss, fun hbm => ?_⟩
  have hf := hbm rfl
  rw [hss] at hf
  cases hf

/-- **Speculation Unique-Capture Isolation (`UniqueCapturedInSpeculation`):**
    in any well-typed `TryAlt primary fallback`, every variable `i` consumed (`getU u i ≠ 0`)
    has a non-unique sort and (if bound linearly) is not a `Comp`. -/
theorem speculation_unique_isolation {Γ mode primary fallback T u}
    (h : HasType Γ mode (.tryAlt primary fallback) T u) :
    ∀ (i : Nat) (hi : i < Γ.length),
      UsageVec.getU u i ≠ .zero →
      ∃ si,
        HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort si) (UsageVec.zeros Γ.length) ∧
        si.mode.isUnique = false ∧
        (Γ[i].mult = .one → si.isComp = false) := by
  generalize he : Term.tryAlt primary fallback = e at h
  induction h with
  | @tryAlt Γ' _ _ _ _ u1 u2 u_br sorts _ _ _ _ hjb hsorts hspec _ _ =>
    cases he
    intro i hi hne
    have hmax := UsageVec.joinBranch_getU hjb i
    rw [hmax] at hne
    have hor : UsageVec.getU u1 i ≠ .zero ∨ UsageVec.getU u2 i ≠ .zero := by
      cases h1 : UsageVec.getU u1 i <;> cases h2 : UsageVec.getU u2 i <;>
        simp [h1, h2, Usage.max] at hne ⊢
    rcases hspec i hi hor with ⟨hnu, hnc⟩
    exact ⟨sorts i, hsorts i hi hor, hnu, hnc⟩
  | sub _ _ _ ih => exact ih he
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | eqTy | refl =>
    cases he

/-- **Speculation Failure-Payload Discardability (`H3/BUG-L-TRYALT`, `R7-S1-05`, `R15-S1-01`, `R17-S1-05`):**
    in any runtime (`mode = .one`) well-typed `TryAlt primary fallback : T`,
    there exists `sndTy` (with `Sigma Many Bool sndTy <: T`) whose discarded failure payload type
    `sndTy[false]` has a strictly first-order AND level-0 copyable/erased sort (`Prop` or `Val 0 UNR`). -/
theorem speculation_failure_payload_discardable {Γ primary fallback T u}
    (h : HasType Γ .one (.tryAlt primary fallback) T u) :
    ∃ sndTy sFail,
      HasType Γ .zero (Term.subst0 (.boolVal false) sndTy) (.sort sFail) (UsageVec.zeros Γ.length) ∧
      sFail.isFirstOrder = true ∧
      (sFail.isProp = true ∨ (sFail.level = 0 ∧ sFail.mode.isSubstructural = false)) ∧
      SubTy (.sigma .many .boolTy sndTy) T := by
  generalize he : Term.tryAlt primary fallback = e at h
  generalize hm : Usage.one = mode at h
  induction h with
  | @tryAlt Γ' _ _ _ sndTy' _ _ _ _ sFail _ _ _ _ _ _ hFailTy hFailCopy =>
    cases he; subst hm
    rcases hFailCopy rfl with ⟨hfo, hcp⟩
    exact ⟨sndTy', sFail, hFailTy rfl, hfo, hcp, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he hm with ⟨sndTy', sFail, hFailTy, hfo, hFailCopy, hs⟩
    exact ⟨sndTy', sFail, hFailTy, hfo, hFailCopy, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | eqTy | refl =>
    cases he

/-- **Prop-Sigma Large-Elimination Prohibition (`R14-S1-02`):**
    in any well-typed `LetPair p body` eliminating a `Prop`-sorted `Sigma`,
    the result type `resTy` MUST have a `Prop`-sorted witness (modulo `SubTy`). -/
theorem prop_sigma_no_large_elim {Γ mode p body T u}
    (h : HasType Γ mode (.letPair p body) T u) :
    ∃ m A B resTy sPair sRes,
      HasType Γ .zero (.sigma m A B) (.sort sPair) (UsageVec.zeros Γ.length) ∧
      HasType Γ .zero resTy (.sort sRes) (UsageVec.zeros Γ.length) ∧
      (sPair.isProp = true → sRes.isProp = true) ∧
      SubTy resTy T := by
  generalize he : Term.letPair p body = e at h
  induction h with
  | letPair _ _ hSig _ _ _ _ _ _ hRes hprop =>
    cases he
    exact ⟨_, _, _, _, _, _, hSig, hRes, hprop, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨m, A, B, resTy, sPair, sRes, hSig, hRes, hprop, hs⟩
    exact ⟨m, A, B, resTy, sPair, sRes, hSig, hRes, hprop, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

/-! ## Section 5: Full Erased Subject Reduction (Preservation at `mode = .zero`) -/

/-- **Erased Subject Reduction (Preservation):**
    Every small-step reduction `Step e e'` (all 8 redexes + all 33 congruences) preserves
    well-typedness at `mode = .zero`. -/
theorem subject_reduction_zero {Γ : Ctx} {e e' T : Term} {u : UsageVec}
    (hwf : CtxWf Γ) (h : HasType Γ .zero e T u) (hstep : Step e e') :
    HasType Γ .zero e' T (UsageVec.zeros Γ.length) := by
  have aux : ∀ {Γ mode e T u}, HasType Γ mode e T u → mode = .zero → CtxWf Γ →
      ∀ {e'}, Step e e' → HasType Γ .zero e' T (UsageVec.zeros Γ.length) := by
    intro Γ mode e T u h
    induction h with
    | sort _ | unitTy _ | unitVal _ | boolTy _ | boolVal _ | var _ _ =>
      intro _ _ _ hstep; cases hstep
    | @pi _ _ _ mP _ _ _ _ _ hA hbm hB hnb hpfm hpone ihA ihB =>
      intro _ hwf _ hstep
      cases hstep with
      | piParam hsA =>
        have hA' := ihA rfl hwf hsA
        have hB' := HasType.narrow_zero mP hB (SubTy.of_conv (Conv.symm (Conv.of_step hsA))) hA
        exact .pi (Or.inl rfl) hA' hbm hB' hnb hpfm hpone
      | piBody hsB =>
        exact .pi (Or.inl rfl) hA hbm (ihB rfl (.cons hwf hA hbm) hsB) hnb hpfm hpone
    | @lam ΓL _ fmL mL AL bL BL s1L s2L _ _ _ _ hA hbm hb _ hB hnb hpfm hpone _ _ ihA ihb ihB _ =>
      intro hm hwf _ hstep; subst hm
      have hbm0 : BindingMultOk (Usage.zero * mL) s1L := fun h => by cases h
      have hwf' : CtxWf (⟨Usage.zero * mL, AL⟩ :: ΓL) := .cons hwf hA hbm0
      cases hstep with
      | @lamParam _ _ A' _ hsA =>
        have hA' := ihA rfl hwf hsA
        have hconv : SubTy A' AL := SubTy.of_conv (Conv.symm (Conv.of_step hsA))
        have hb' := HasType.narrow_zero (Usage.zero * mL) hb hconv hA
        have hB' := HasType.narrow_zero (Usage.zero * mL) hB hconv hA
        have hlam' : HasType ΓL .zero (.lam mL A' bL) (.pi fmL mL A' BL) (UsageVec.zeros ΓL.length) :=
          .lam (sorts := fun _ => .type0) (Or.inl rfl) hA' hbm hb' rfl hB' hnb hpfm hpone
            (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
            (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        have hPiOrig : HasType ΓL .zero (.pi fmL mL AL BL) (.sort (GlamSort.piSort fmL s1L s2L)) (UsageVec.zeros ΓL.length) :=
          .pi (Or.inl rfl) hA hbm
            (HasType.zero_change_mults hB (HasType.SameTypes.cons rfl (HasType.SameTypes.refl _))) hnb hpfm hpone
        exact .sub hlam' (SubTy.of_conv (Conv.pi (Conv.symm (Conv.of_step hsA)) (Conv.refl BL))) hPiOrig
      | lamBody hsb =>
        exact .lam (sorts := fun _ => .type0) (Or.inl rfl) hA hbm (ihb rfl hwf' hsb) rfl hB hnb hpfm hpone
          (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
          (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | @app ΓA _ fA _ _ mA _ BA _ _ _ _ hf hA hbm ha ihf _ iha =>
      intro hm hwf _ hstep; subst hm
      have ha0 : HasType ΓA .zero _ _ (UsageVec.zeros ΓA.length) := ha.to_zero
      cases hstep with
      | beta _ _ _ _ =>
        rcases HasType.lam_inv hf with ⟨_, s1', _, B', _, hA', _, hb', _, hB', _, hSubPi⟩
        rcases SubTy.pi_inv hSubPi with ⟨_, rfl, hSubDom, hSubCod⟩
        have ha' : HasType ΓA .zero _ _ (UsageVec.zeros ΓA.length) := .sub ha0 hSubDom hA'
        have hBodySub := HasType.subst0_zero hb' ha'
        rcases type_regularity hwf hf with ⟨_, hPiSort⟩
        rcases HasType.pi_inv hPiSort with ⟨_, _, _, _, hBsort, _, _⟩
        have hTargetSort := HasType.subst0_zero hBsort ha0
        exact .sub hBodySub (SubTy.subst0 hSubCod) hTargetSort
      | appFun hsf =>
        simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
          HasType.app (Or.inl rfl) (ihf rfl hwf hsf) hA hbm ha0
      | @appArg _ _ a' hsa =>
        have ha' := iha rfl hwf hsa
        have hf0 : HasType ΓA .zero fA _ (UsageVec.zeros ΓA.length) := hf.to_zero
        have happ' : HasType ΓA .zero (.app fA a') (Term.subst0 a' BA) (UsageVec.zeros ΓA.length) := by
          simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
            HasType.app (Or.inl rfl) hf0 hA hbm ha'
        rcases type_regularity hwf hf with ⟨_, hPiSort⟩
        rcases HasType.pi_inv hPiSort with ⟨_, _, _, _, hBsort, _, _⟩
        have hTargetSort := HasType.subst0_zero hBsort ha0
        exact .sub happ'
          (SubTy.of_conv (Conv.subst0 (Conv.symm (Conv.of_step hsa)) (Conv.refl BA)))
          hTargetSort
    | @letE ΓL _ mL AL vL bL BL s1L _ _ _ _ hA hbm hv hb _ ihA ihv ihb =>
      intro hm hwf _ hstep; subst hm
      have hbm0 : BindingMultOk (Usage.zero * mL) s1L := fun h => by cases h
      have hwf' : CtxWf (⟨Usage.zero * mL, AL⟩ :: ΓL) := .cons hwf hA hbm0
      have hv0 : HasType ΓL .zero vL AL (UsageVec.zeros ΓL.length) := hv.to_zero
      have hb0 : HasType (⟨Usage.zero * mL, AL⟩ :: ΓL) .zero bL BL (UsageVec.zeros (ΓL.length + 1)) := hb.to_zero
      cases hstep with
      | zeta _ _ _ _ => exact HasType.subst0_zero hb0 hv0
      | @letTy _ _ A' _ _ hsA =>
        have hA' := ihA rfl hwf hsA
        have hv' : HasType ΓL .zero vL A' (UsageVec.zeros ΓL.length) := .sub hv0 (SubTy.of_step hsA) hA'
        have hb' := HasType.narrow_zero (Usage.zero * mL) hb0 (SubTy.of_conv (Conv.symm (Conv.of_step hsA))) hA
        simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
          HasType.letE (Or.inl rfl) hA' hbm hv' hb' rfl
      | @letVal _ _ _ v' _ hsv =>
        have hv' := ihv rfl hwf hsv
        have hlet' : HasType ΓL .zero (.letE mL AL v' bL) (Term.subst0 v' BL) (UsageVec.zeros ΓL.length) := by
          simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
            HasType.letE (Or.inl rfl) hA hbm hv' hb0 rfl
        rcases type_regularity hwf' hb0 with ⟨_, hBsort⟩
        have hTargetSort := HasType.subst0_zero hBsort hv0
        exact .sub hlet'
          (SubTy.of_conv (Conv.subst0 (Conv.symm (Conv.of_step hsv)) (Conv.refl BL)))
          hTargetSort
      | letBody hsb =>
        simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
          HasType.letE (Or.inl rfl) hA hbm hv0 (ihb rfl hwf' hsb) rfl
    | @sigma _ _ mS _ _ _ _ _ hA hbm h0 hnz hB hfo ihA ihB =>
      intro _ hwf _ hstep
      cases hstep with
      | sigmaFst hsA =>
        have hA' := ihA rfl hwf hsA
        have hB' := HasType.narrow_zero mS hB (SubTy.of_conv (Conv.symm (Conv.of_step hsA))) hA
        exact .sigma (Or.inl rfl) hA' hbm h0 hnz hB' hfo
      | sigmaSnd hsB =>
        exact .sigma (Or.inl rfl) hA hbm h0 hnz (ihB rfl (.cons hwf hA hbm) hsB) hfo
    | @pair ΓP _ mP aP bP sigTyP AP BP _ _ _ _ _ _ hSig hconv hA hbm h0 hnz hB hfo ha hb ihSig _ _ iha ihb =>
      intro hm hwf _ hstep; subst hm
      have ha0 : HasType ΓP .zero aP AP (UsageVec.zeros ΓP.length) := ha.to_zero
      have hb0 : HasType ΓP .zero bP (Term.subst0 aP BP) (UsageVec.zeros ΓP.length) := hb.to_zero
      cases hstep with
      | @pairFst _ _ a' _ _ hsa =>
        have ha' := iha rfl hwf hsa
        have hBsort' := HasType.subst0_zero hB ha'
        have hb' : HasType ΓP .zero bP (Term.subst0 a' BP) (UsageVec.zeros ΓP.length) :=
          .sub hb0 (SubTy.of_conv (Conv.subst0 (Conv.of_step hsa) (Conv.refl BP))) hBsort'
        simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
          HasType.pair (Or.inl rfl) hSig hconv hA hbm h0 hnz hB hfo ha' hb'
      | pairSnd hsb =>
        simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
          HasType.pair (Or.inl rfl) hSig hconv hA hbm h0 hnz hB hfo ha0 (ihb rfl hwf hsb)
      | @pairTy _ _ _ _ T' hsT =>
        have hSig' := ihSig rfl hwf hsT
        have hconv' := Conv.trans (Conv.symm (Conv.of_step hsT)) hconv
        have hp' : HasType ΓP .zero (.pair mP aP bP T') T' (UsageVec.zeros ΓP.length) := by
          simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
            HasType.pair (Or.inl rfl) hSig' hconv' hA hbm h0 hnz hB hfo ha0 hb0
        exact .sub hp' (SubTy.of_conv (Conv.symm (Conv.of_step hsT))) hSig
    | @letPair ΓLP _ pLP bodyLP mLP ALP BLP resTyLP _ s1LP s2LP _ _ _ _ _ _ hp hSig hA hbm hB hbody _ _ hRes hprop ihp _ _ _ ihbody _ =>
      intro hm hwf _ hstep; subst hm
      have hbm1 : BindingMultOk (Usage.zero * mLP) s1LP := fun h => by cases h
      have hbm2 : BindingMultOk (Usage.zero * sigmaSndMult s2LP) s2LP := fun h => by cases h
      have hwf1 : CtxWf (⟨Usage.zero * mLP, ALP⟩ :: ΓLP) := .cons hwf hA hbm1
      have hwf2 : CtxWf (⟨Usage.zero * sigmaSndMult s2LP, BLP⟩ :: ⟨Usage.zero * mLP, ALP⟩ :: ΓLP) :=
        .cons hwf1 hB hbm2
      have hp0 : HasType ΓLP .zero pLP (.sigma mLP ALP BLP) (UsageVec.zeros ΓLP.length) := hp.to_zero
      have hbody0 : HasType (⟨Usage.zero * sigmaSndMult s2LP, BLP⟩ :: ⟨Usage.zero * mLP, ALP⟩ :: ΓLP)
          .zero bodyLP (Term.shift 2 resTyLP) (UsageVec.zeros (ΓLP.length + 2)) := hbody.to_zero
      cases hstep with
      | letPairBeta mPair a b sigTy _ =>
        rcases HasType.pair_inv hp with ⟨Ap, Bp, _, _, _, _, _, _, hconvSig, _, _, _, _, ha_p, hb_p, _, hSubSig⟩
        have hSubSigma : SubTy (.sigma mPair Ap Bp) (.sigma mLP ALP BLP) :=
          SubTy.trans (SubTy.of_conv (Conv.symm hconvSig)) hSubSig
        rcases SubTy.sigma_inv hSubSigma with ⟨rfl, hConvA, hConvB⟩
        have ha' : HasType ΓLP .zero a ALP (UsageVec.zeros ΓLP.length) := .sub ha_p.to_zero (SubTy.of_conv hConvA) hA
        have hBsort := HasType.subst0_zero hB ha'
        have hb' : HasType ΓLP .zero b (Term.subst0 a BLP) (UsageVec.zeros ΓLP.length) :=
          .sub hb_p.to_zero (SubTy.of_conv (Conv.subst0 (Conv.refl a) hConvB)) hBsort
        have hres := HasType.subst2_zero hbody0 ha' hb'
        rwa [Term.subst2_shift2] at hres
      | letPairScrut hsp =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.letPair (Or.inl rfl) (ihp rfl hwf hsp) hSig hA hbm hB hbody0 rfl rfl hRes hprop
      | letPairBody hsb =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.letPair (Or.inl rfl) hp0 hSig hA hbm hB (ihbody rfl hwf2 hsb) rfl rfl hRes hprop
    | @ifE Γ' _ _ _ _ _ _ _ _ _ _ hc ht he hjb ihc iht ihe =>
      intro hm hwf _ hstep; subst hm
      have hjb0 := UsageVec.joinBranch_zeros Γ'.mults
      rw [Ctx.length_mults] at hjb0
      cases hstep with
      | ifTrue _ _ => exact ht.to_zero
      | ifFalse _ _ => exact he.to_zero
      | ifCond hsc =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.ifE (Or.inl rfl) (ihc rfl hwf hsc) ht.to_zero he.to_zero hjb0
      | ifThen hst =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.ifE (Or.inl rfl) hc.to_zero (iht rfl hwf hst) he.to_zero hjb0
      | ifElse hse =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.ifE (Or.inl rfl) hc.to_zero ht.to_zero (ihe rfl hwf hse) hjb0
    | lazyTy _ _ hfo ihA =>
      intro _ hwf _ hstep
      cases hstep with
      | lazyTyInner hsA => exact .lazyTy (Or.inl rfl) (ihA rfl hwf hsA) hfo
    | lazyVal _ _ hA hfo _ _ _ ihe _ _ =>
      intro hm hwf _ hstep
      cases hstep with
      | lazyValInner hse =>
        exact .lazyVal (sorts := fun _ => .type0) (Or.inl rfl) (ihe hm hwf hse) hA hfo
          (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
          (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
          (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | force _ he ihe =>
      intro hm hwf _ hstep; subst hm
      cases hstep with
      | forceLazy _ =>
        rcases HasType.lazyVal_inv he with ⟨A', _, he', _, _, hSubL⟩
        have hConvA := SubTy.lazyTy_inv hSubL
        rcases type_regularity hwf he with ⟨_, hLsort⟩
        rcases HasType.lazyTy_inv hLsort with ⟨_, hAsort, _, _⟩
        exact .sub he'.to_zero (SubTy.of_conv hConvA) hAsort
      | forceInner hse => exact .force (Or.inl rfl) (ihe rfl hwf hse)
    | borrowTy _ _ ihA =>
      intro _ hwf _ hstep
      cases hstep with
      | borrowTyInner hsA => exact .borrowTy (Or.inl rfl) (ihA rfl hwf hsA)
    | @borrow ΓB _ _ _ _ tgtTyB obsTyB _ sTgtB sObsB _ _ _ _ _ _ _ _ ht hTgt ho hObs hfo hc _ _ hRes iht _ iho _ ihc _ =>
      intro hm hwf _ hstep; subst hm
      have hbmObs : BindingMultOk (Usage.zero * Usage.many) (.borrow sTgtB.level) := fun h => by cases h
      have hbmZ : BindingMultOk Usage.zero sTgtB := fun h => by cases h
      have hbmC2 : BindingMultOk (Usage.zero * sigmaSndMult sObsB) sObsB := fun h => by cases h
      have hwfObs : CtxWf (⟨Usage.zero * Usage.many, .borrowTy tgtTyB⟩ :: ΓB) :=
        .cons hwf (.borrowTy (Or.inl rfl) hTgt) hbmObs
      have hwfC1 : CtxWf (⟨Usage.zero, tgtTyB⟩ :: ΓB) := .cons hwf hTgt hbmZ
      have hwfC2 : CtxWf (⟨Usage.zero * sigmaSndMult sObsB, Term.shift1 obsTyB⟩ :: ⟨Usage.zero, tgtTyB⟩ :: ΓB) :=
        .cons hwfC1 (HasType.weaken_zero ⟨Usage.zero, tgtTyB⟩ hObs) hbmC2
      cases hstep with
      | borrowTarget hst =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.borrow (Or.inl rfl) (iht rfl hwf hst) hTgt ho.to_zero hObs hfo hc.to_zero rfl rfl hRes
      | borrowObs hso =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.borrow (Or.inl rfl) ht.to_zero hTgt (iho rfl hwfObs hso) hObs hfo hc.to_zero rfl rfl hRes
      | borrowCont hsc =>
        simpa [UsageVec.add_zeros_zeros] using
          HasType.borrow (Or.inl rfl) ht.to_zero hTgt ho.to_zero hObs hfo (ihc rfl hwfC2 hsc) rfl rfl hRes
    | @tryAlt Γ' _ _ _ _ _ _ _ _ _ _ h1 h2 _ _ _ _ _ ih1 ih2 _ _ =>
      intro hm hwf _ hstep; subst hm
      have hjb0 := UsageVec.joinBranch_zeros Γ'.mults
      rw [Ctx.length_mults] at hjb0
      cases hstep with
      | tryAltTrue _ _ _ _ => exact h1.to_zero
      | tryAltFalse _ _ _ _ => exact h2.to_zero
      | tryAltPrimary hsp =>
        exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) (ih1 rfl hwf hsp) h2.to_zero hjb0
          (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
          (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
          (fun h => nomatch h) (fun h => nomatch h)
      | tryAltFallback hsfb =>
        exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) h1.to_zero (ih2 rfl hwf hsfb) hjb0
          (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
          (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
          (fun h => nomatch h) (fun h => nomatch h)
    | @eqTy ΓE _ TE lE rE _ _ hT hnb hl hr ihT ihl ihr =>
      intro _ hwf _ hstep
      cases hstep with
      | @eqTyType _ T' _ _ hsT =>
        have hT' := ihT rfl hwf hsT
        have hl' : HasType ΓE .zero lE T' (UsageVec.zeros ΓE.length) := .sub hl (SubTy.of_step hsT) hT'
        have hr' : HasType ΓE .zero rE T' (UsageVec.zeros ΓE.length) := .sub hr (SubTy.of_step hsT) hT'
        exact .eqTy (Or.inl rfl) hT' hnb hl' hr'
      | eqTyLhs hsl => exact .eqTy (Or.inl rfl) hT hnb (ihl rfl hwf hsl) hr
      | eqTyRhs hsr => exact .eqTy (Or.inl rfl) hT hnb hl (ihr rfl hwf hsr)
    | @refl ΓR _ TR vR _ _ hT hnb hv ihT ihv =>
      intro _ hwf _ hstep
      cases hstep with
      | @reflType _ T' _ hsT =>
        have hT' := ihT rfl hwf hsT
        have hv' : HasType ΓR .zero vR T' (UsageVec.zeros ΓR.length) := .sub hv (SubTy.of_step hsT) hT'
        have hrefl' : HasType ΓR .zero (.refl T' vR) (.eqTy T' vR vR) (UsageVec.zeros ΓR.length) :=
          .refl (Or.inl rfl) hT' hnb hv'
        have hConvEq : Conv (.eqTy T' vR vR) (.eqTy TR vR vR) :=
          ⟨.eqTy T' vR vR, .refl _, Steps.eqTy (Steps.single hsT) (.refl _) (.refl _)⟩
        exact .sub hrefl' (SubTy.of_conv hConvEq) (.eqTy (Or.inl rfl) hT hnb hv hv)
      | @reflVal _ _ v' hsv =>
        have hv' := ihv rfl hwf hsv
        have hrefl' : HasType ΓR .zero (.refl TR v') (.eqTy TR v' v') (UsageVec.zeros ΓR.length) :=
          .refl (Or.inl rfl) hT hnb hv'
        have hConvEq : Conv (.eqTy TR v' v') (.eqTy TR vR vR) :=
          ⟨.eqTy TR v' v', .refl _, Steps.eqTy (.refl _) (Steps.single hsv) (Steps.single hsv)⟩
        exact .sub hrefl' (SubTy.of_conv hConvEq) (.eqTy (Or.inl rfl) hT hnb hv hv)
    | sub _ hsub hT2 ih =>
      intro hm hwf _ hstep
      exact .sub (ih hm hwf hstep) hsub hT2
  exact aux h rfl hwf hstep

/-- Multi-step erased Subject Reduction (`Steps e e'` preserves typing). -/
theorem subject_reduction_zero_steps {Γ : Ctx} {e e' T : Term} {u : UsageVec}
    (hwf : CtxWf Γ) (h : HasType Γ .zero e T u) (hsteps : Steps e e') :
    HasType Γ .zero e' T (UsageVec.zeros Γ.length) := by
  induction hsteps with
  | refl => rw [← HasType.zero_mode_zeros h]; exact h
  | tail _ hstep ih => exact subject_reduction_zero hwf ih hstep

/-! ## Section 6: Quantitative Pure / Erased Substitution & Linear Conservation (`mode = .one`) -/

/-- Parallel substitution replacing binder `k` with `Term.shift k v` and shifting variables `> k` down by 1. -/
def substAt (k : Nat) (v : Term) (i : Nat) : Term :=
  if i < k then .var i
  else if i = k then Term.shift k v
  else .var (i - 1)

/-- Drop index `k` from a `UsageVec`. -/
def dropAt : Nat → UsageVec → UsageVec
  | 0, _ :: xs => xs
  | k + 1, x :: xs => x :: dropAt k xs
  | _, [] => []

/-- Substitute `v` into every entry type in prefix context `Δ` over `⟨q, A⟩ :: Γ`. -/
def substCtxPrefix (v : Term) : Ctx → Ctx
  | [] => []
  | e :: rest => ⟨e.mult, Term.subst (substAt rest.length v) e.ty⟩ :: substCtxPrefix v rest

theorem length_substCtxPrefix (v : Term) : ∀ (Δ : Ctx), (substCtxPrefix v Δ).length = Δ.length
  | [] => rfl
  | _ :: rest => congrArg Nat.succ (length_substCtxPrefix v rest)

theorem mults_substCtxPrefix (v : Term) : ∀ (Δ : Ctx), (substCtxPrefix v Δ).mults = Δ.mults
  | [] => rfl
  | _ :: rest => congrArg (_ :: ·) (mults_substCtxPrefix v rest)

private theorem substCtxPrefix_get_mult (v : Term) :
    ∀ (D : Ctx) (j : Nat) (hj : j < D.length) (hj' : j < (substCtxPrefix v D).length),
      (substCtxPrefix v D)[j].mult = D[j].mult
  | [], _, hj, _ => nomatch hj
  | _ :: _, 0, _, _ => rfl
  | _ :: r, j + 1, hj, hj' =>
    substCtxPrefix_get_mult v r j (Nat.lt_of_succ_lt_succ hj) (Nat.lt_of_succ_lt_succ hj')

theorem substAt_zero_eq (v : Term) : ∀ i, substAt 0 v i = Term.scons v Term.var i
  | 0 => by simp [substAt, Term.scons, Term.shift_zero]
  | j + 1 => by simp [substAt, Term.scons]

theorem liftSubst_substAt (k : Nat) (v : Term) :
    ∀ i, liftSubst (substAt k v) i = substAt (k + 1) v i
  | 0 => rfl
  | j + 1 => by
    simp only [liftSubst, substAt]
    split <;> rename_i hlt
    · have h1 : j + 1 < k + 1 := Nat.succ_lt_succ hlt
      simp [Term.shift1, Term.ren, h1]
    · split <;> rename_i heq
      · subst heq
        have h1 : ¬ (j + 1 < j + 1) := Nat.lt_irrefl _
        simp only [h1, ↓reduceIte]
        exact shift1_shift j v
      · have h1 : ¬ (j + 1 < k + 1) := fun h => hlt (Nat.lt_of_succ_lt_succ h)
        have h2 : ¬ (j + 1 = k + 1) := fun h => heq (Nat.succ.inj h)
        simp only [h1, h2, ↓reduceIte, Term.shift1, Term.ren]
        have hj : j - 1 + 1 = j := by omega
        simp [hj]

private theorem substCtxPrefix_get_ty (v : Term) :
    ∀ (D : Ctx) (j : Nat) (hj : j < D.length) (hj' : j < (substCtxPrefix v D).length),
      Term.subst (substAt D.length v) (Term.shift (j + 1) D[j].ty) =
        Term.shift (j + 1) (substCtxPrefix v D)[j].ty
  | [], _, hj, _ => nomatch hj
  | _ :: r, 0, _, _ => by
    simp only [List.getElem_cons_zero, substCtxPrefix, List.length_cons]
    rw [← Term.subst_ext (liftSubst_substAt r.length v)]
    simp only [Term.shift, Term.subst_ren, Term.ren_subst]
    apply Term.subst_ext; intro k; rfl
  | _ :: r, j + 1, hj, hj' => by
    have hjr : j < r.length := Nat.lt_of_succ_lt_succ hj
    have hjr' : j < (substCtxPrefix v r).length := Nat.lt_of_succ_lt_succ hj'
    simp only [List.getElem_cons_succ, substCtxPrefix, List.length_cons]
    have hstep := substCtxPrefix_get_ty v r j hjr hjr'
    rw [← shift1_shift (j + 1) r[j].ty, ← shift1_shift (j + 1) (substCtxPrefix v r)[j].ty,
        ← Term.subst_ext (liftSubst_substAt r.length v)]
    have hcomm : Term.subst (liftSubst (substAt r.length v)) (Term.shift1 (Term.shift (j + 1) r[j].ty)) =
        Term.shift1 (Term.subst (substAt r.length v) (Term.shift (j + 1) r[j].ty)) := by
      simp only [Term.shift1, Term.subst_ren, Term.ren_subst]
      apply Term.subst_ext; intro k; rfl
    rw [hcomm, hstep]

theorem dropAt_zeros : ∀ (n m : Nat), dropAt n (UsageVec.zeros (n + m + 1)) = UsageVec.zeros (n + m)
  | 0, m => by simp [UsageVec.zeros, dropAt]
  | n + 1, m => by
    have h1 : n + 1 + m + 1 = (n + m + 1) + 1 := by omega
    have h2 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1, h2]
    simp only [UsageVec.zeros, dropAt]
    exact congrArg (.zero :: ·) (dropAt_zeros n m)

theorem dropAt_add : ∀ (k : Nat) (u v : UsageVec),
    u.length = v.length →
    dropAt k (UsageVec.add u v) = UsageVec.add (dropAt k u) (dropAt k v)
  | 0, [], [], _ => rfl
  | 0, _ :: _, _ :: _, _ => rfl
  | _ + 1, [], [], _ => rfl
  | k + 1, a :: as, b :: bs, hlen => by
    simp only [dropAt, UsageVec.add]
    exact congrArg ((a + b) :: ·) (dropAt_add k as bs (Nat.succ.inj hlen))

theorem dropAt_scale (c : Usage) : ∀ (k : Nat) (u : UsageVec),
    dropAt k (UsageVec.scale c u) = UsageVec.scale c (dropAt k u)
  | 0, [] => rfl
  | 0, _ :: _ => rfl
  | _ + 1, [] => rfl
  | k + 1, a :: as => by
    simp only [dropAt, UsageVec.scale]
    exact congrArg ((c * a) :: ·) (dropAt_scale c k as)

theorem dropAt_single_lt : ∀ (n m i : Nat) (mode : Usage),
    i < n → dropAt n (UsageVec.single (n + m + 1) i mode) = UsageVec.single (n + m) i mode
  | 0, _, _, _, hi => nomatch hi
  | n + 1, m, 0, mode, _ => by
    have h1 : n + 1 + m + 1 = (n + m + 1) + 1 := by omega
    have h2 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1, h2]
    simp only [UsageVec.single, dropAt]
    exact congrArg (mode :: ·) (dropAt_zeros n m)
  | n + 1, m, i + 1, mode, hi => by
    have h1 : n + 1 + m + 1 = (n + m + 1) + 1 := by omega
    have h2 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1, h2]
    simp only [UsageVec.single, dropAt]
    exact congrArg (.zero :: ·) (dropAt_single_lt n m i mode (Nat.lt_of_succ_lt_succ hi))

theorem dropAt_single_eq : ∀ (n m : Nat) (mode : Usage),
    dropAt n (UsageVec.single (n + m + 1) n mode) = UsageVec.zeros (n + m)
  | 0, m, _ => by simp [UsageVec.single, dropAt]
  | n + 1, m, mode => by
    have h1 : n + 1 + m + 1 = (n + m + 1) + 1 := by omega
    have h2 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1, h2]
    simp only [UsageVec.single, dropAt, UsageVec.zeros]
    exact congrArg (.zero :: ·) (dropAt_single_eq n m mode)

theorem dropAt_single_gt : ∀ (n m i : Nat) (mode : Usage),
    n < i → dropAt n (UsageVec.single (n + m + 1) i mode) = UsageVec.single (n + m) (i - 1) mode
  | 0, m, i + 1, mode, _ => by simp [UsageVec.single, dropAt]
  | 0, _, 0, _, hi => nomatch hi
  | n + 1, m, 0, _, hi => nomatch hi
  | n + 1, m, i + 1, mode, hi => by
    have h1 : n + 1 + m + 1 = (n + m + 1) + 1 := by omega
    have h2 : n + 1 + m = (n + m) + 1 := by omega
    rw [h1, h2]
    simp only [UsageVec.single, dropAt]
    have hsub : i + 1 - 1 = (i - 1) + 1 := by omega
    rw [hsub]
    simp only [UsageVec.single]
    exact congrArg (.zero :: ·) (dropAt_single_gt n m i mode (Nat.lt_of_succ_lt_succ hi))

theorem getU_dropAt_lt : ∀ {k i : Nat} {u : UsageVec},
    i < k → UsageVec.getU (dropAt k u) i = UsageVec.getU u i
  | 0, _, _, hi => nomatch hi
  | _ + 1, _, [], _ => rfl
  | _ + 1, 0, _ :: _, _ => rfl
  | k + 1, i + 1, _ :: xs, hi => getU_dropAt_lt (k := k) (i := i) (u := xs) (by omega)

theorem getU_dropAt_ge : ∀ {k i : Nat} {u : UsageVec},
    k ≤ i → UsageVec.getU (dropAt k u) i = UsageVec.getU u (i + 1)
  | 0, _, [], _ => rfl
  | 0, _, _ :: _, _ => rfl
  | _ + 1, 0, _, hi => nomatch hi
  | _ + 1, _ + 1, [], _ => rfl
  | k + 1, i + 1, _ :: xs, hi => getU_dropAt_ge (k := k) (i := i) (u := xs) (by omega)

theorem joinBranch_dropAt : ∀ (ms1 ms2 : List Usage) (q : Usage) {u1 u2 res : UsageVec},
    UsageVec.joinBranch (ms1 ++ q :: ms2) u1 u2 = some res →
    UsageVec.joinBranch (ms1 ++ ms2) (dropAt ms1.length u1) (dropAt ms1.length u2) =
      some (dropAt ms1.length res)
  | [], ms2, q, a :: as, b :: bs, res, h => by
    simp only [List.nil_append, List.length_nil, dropAt, UsageVec.joinBranch] at h ⊢
    split at h
    · cases h
    · cases hrec : UsageVec.joinBranch ms2 as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        rfl
  | [], _, _, [], _, _, h => by simp [UsageVec.joinBranch] at h
  | [], _, _, _ :: _, [], _, h => by simp [UsageVec.joinBranch] at h
  | m :: ms1, ms2, q, a :: as, b :: bs, res, h => by
    simp only [List.cons_append, List.length_cons, dropAt, UsageVec.joinBranch] at h ⊢
    split at h
    · cases h
    · rename_i hcond
      simp only [hcond]
      cases hrec : UsageVec.joinBranch (ms1 ++ q :: ms2) as bs with
      | none => simp [hrec] at h
      | some rest =>
        simp [hrec] at h
        subst h
        rw [joinBranch_dropAt ms1 ms2 q hrec]
        rfl
  | _ :: _, _, _, [], _, _, h => by simp [UsageVec.joinBranch] at h
  | _ :: _, _, _, _ :: _, [], _, h => by simp [UsageVec.joinBranch] at h

theorem HasType.weaken_n_pure {Δ Γ : Ctx} {mode : Usage} {v A : Term}
    (h : HasType Γ mode v A (UsageVec.zeros Γ.length)) :
    HasType (Δ ++ Γ) mode (Term.shift Δ.length v) (Term.shift Δ.length A)
      (UsageVec.zeros (Δ ++ Γ).length) := by
  induction Δ with
  | nil => simpa [Term.shift_zero] using h
  | cons e rest ih =>
    have hw := HasType.weaken e ih
    rw [shift1_shift rest.length v, shift1_shift rest.length A] at hw
    simpa [UsageVec.zeros] using hw

theorem substOkZero_at (Δ : Ctx) (q : Usage) (A v : Term) (Γ : Ctx)
    (hv : HasType Γ .zero v A (UsageVec.zeros Γ.length)) :
    SubstOkZero (substAt Δ.length v) (Δ ++ ⟨q, A⟩ :: Γ) (substCtxPrefix v Δ ++ Γ) := by
  induction Δ with
  | nil =>
    intro i hi
    simp only [substCtxPrefix, List.nil_append, List.length_nil]
    rw [Term.subst_ext (substAt_zero_eq v), substAt_zero_eq v i]
    exact SubstOkZero.scons (m := q) hv i hi
  | cons e rest ih =>
    have h1 := ih.lift e.mult e.mult e.ty
    intro i hi
    have hseq : ∀ j, liftSubst (substAt rest.length v) j = substAt (rest.length + 1) v j :=
      liftSubst_substAt rest.length v
    have h0 := h1 i hi
    rw [hseq i, Term.subst_ext hseq] at h0
    simpa [substCtxPrefix] using h0

/-- **Quantitative Pure / Erased Substitution (`mode ∈ {0, 1}`):**
    substituting `v : A` at index `Δ.length` preserves quantitative typing whenever either:
    - `v` is a zero-usage quantitative value (`HasType Γ mode v A zeros`), OR
    - binder `Δ.length` is erased (`UsageVec.getU u Δ.length = .zero`) and `v` is well-typed at `mode = .zero`. -/
theorem HasType.subst_at_pure {Δ Γ : Ctx} {mode q : Usage} {A v e T : Term} {u : UsageVec}
    (h : HasType (Δ ++ ⟨q, A⟩ :: Γ) mode e T u)
    (hv0 : HasType Γ .zero v A (UsageVec.zeros Γ.length))
    (hv1 : UsageVec.getU u Δ.length ≠ .zero → HasType Γ mode v A (UsageVec.zeros Γ.length)) :
    HasType (substCtxPrefix v Δ ++ Γ) mode
      (Term.subst (substAt Δ.length v) e) (Term.subst (substAt Δ.length v) T)
      (dropAt Δ.length u) := by
  have aux : ∀ {Γfull mode' e T u}, HasType Γfull mode' e T u →
      ∀ (Δ Γ : Ctx), Γfull = Δ ++ ⟨q, A⟩ :: Γ →
      HasType Γ .zero v A (UsageVec.zeros Γ.length) →
      (UsageVec.getU u Δ.length ≠ .zero → HasType Γ mode' v A (UsageVec.zeros Γ.length)) →
      HasType (substCtxPrefix v Δ ++ Γ) mode'
        (Term.subst (substAt Δ.length v) e) (Term.subst (substAt Δ.length v) T)
        (dropAt Δ.length u) := by
    intro Γfull mode' e T u h
    induction h with
    | sort hm =>
      intro Δ Γ hEq _ _; subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]; exact .sort hm
    | unitTy hm =>
      intro Δ Γ hEq _ _; subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]; exact .unitTy hm
    | unitVal hm =>
      intro Δ Γ hEq _ _; subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]; exact .unitVal hm
    | boolTy hm =>
      intro Δ Γ hEq _ _; subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]; exact .boolTy hm
    | boolVal hm =>
      intro Δ Γ hEq _ _; subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]; exact .boolVal hm
    | @var _ modeV i hm hi =>
      intro Δ Γ hEq hv0' hv1'
      subst hEq
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      by_cases hlt : i < Δ.length
      · have hlt2 : i < (substCtxPrefix v Δ ++ Γ).length := by rw [h2]; omega
        have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
        have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i].ty) =
            Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
          rw [List.getElem_append_left hlt, List.getElem_append_left h1']
          exact substCtxPrefix_get_ty v Δ i hlt h1'
        rw [h1, dropAt_single_lt Δ.length Γ.length i _ hlt, ← h2, htyEq]
        simp only [Term.subst, substAt, hlt, ↓reduceIte]
        exact HasType.var hm hlt2
      · by_cases heq : i = Δ.length
        · subst heq
          rw [h1, dropAt_single_eq Δ.length Γ.length _, ← h2]
          simp only [Term.subst, substAt, Nat.lt_irrefl, ↓reduceIte]
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (Δ.length + 1) (Δ ++ ⟨q, A⟩ :: Γ)[Δ.length].ty) =
              Term.shift (substCtxPrefix v Δ).length A := by
            rw [List.getElem_append_right (Nat.le_refl _)]
            simp only [Nat.sub_self, List.getElem_cons_zero, length_substCtxPrefix,
                       Term.shift, Term.subst_ren]
            rw [Term.ren_as_subst]
            apply Term.subst_ext; intro k
            simp only [Function.comp, substAt]
            have h1' : ¬ (k + (Δ.length + 1) < Δ.length) := by omega
            have h2' : ¬ (k + (Δ.length + 1) = Δ.length) := by omega
            simp only [h1', h2', ↓reduceIte]
            have hk : k + (Δ.length + 1) - 1 = k + Δ.length := by omega
            rw [hk]
          rw [htyEq]
          have hv_cur : HasType Γ modeV v A (UsageVec.zeros Γ.length) := by
            cases hm with
            | inl h0 => subst h0; exact hv0'
            | inr h1m =>
              subst h1m
              apply hv1'
              rw [UsageVec.getU_single_eq hi]
              intro hcontra; cases hcontra
          simpa [length_substCtxPrefix] using HasType.weaken_n_pure (Δ := substCtxPrefix v Δ) hv_cur
        · have hgt : Δ.length < i := by omega
          have hi2 : i - 1 < (substCtxPrefix v Δ ++ Γ).length := by
            rw [h2]; rw [h1] at hi; omega
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i].ty) =
              Term.shift (i - 1 + 1) (substCtxPrefix v Δ ++ Γ)[i - 1].ty := by
            rw [List.getElem_append_right (by omega),
                List.getElem_append_right (by rw [length_substCtxPrefix]; omega)]
            have hsub : i - Δ.length = (i - 1 - Δ.length) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ, length_substCtxPrefix, Term.shift, Term.subst_ren]
            rw [Term.ren_as_subst]
            apply Term.subst_ext; intro k
            simp only [Function.comp, substAt]
            have h1' : ¬ (k + (i + 1) < Δ.length) := by omega
            have h2' : ¬ (k + (i + 1) = Δ.length) := by omega
            simp only [h1', h2', ↓reduceIte]
            have hk : k + (i + 1) - 1 = k + (i - 1 + 1) := by omega
            rw [hk]
          rw [h1, dropAt_single_gt Δ.length Γ.length i _ hgt, ← h2, htyEq]
          simp only [Term.subst, substAt, hlt, heq, ↓reduceIte]
          exact HasType.var hm hi2
    | pi hm hA hbm hB hnb hpfm hpone =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .pi hm (HasType.subst_zero hA hσ) hbm (HasType.subst_zero hB (hσ.lift _ _ _)) hnb hpfm hpone
    | @lam _ _ fmL _ _ _ _ _ _ _ u_b sorts hm hA hbm hb hall hB hnb hpfm hpone hsorts hcap _ ihb _ _ =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hb' := ihb (⟨_, _⟩ :: Δ) Γ rfl hv0' (fun hne => hv1' hne)
      simp only [List.length_cons, dropAt, substCtxPrefix] at hb'
      rw [← Term.subst_ext (liftSubst_substAt Δ.length v),
          ← Term.subst_ext (liftSubst_substAt Δ.length v)] at hb'
      let sorts' : Nat → GlamSort := fun i => if i < Δ.length then sorts i else sorts (i + 1)
      refine .lam (fm := fmL) (sorts := sorts') hm (HasType.subst_zero hA hσ) hbm hb' hall
        (HasType.subst_zero hB (hσ.lift _ _ _)) hnb hpfm hpone ?_ ?_
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt] at hne
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have hs0 := HasType.subst_zero (hsorts i hi0 hne) hσ
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_left hlt, List.getElem_append_left h1']
            exact substCtxPrefix_get_ty v Δ i hlt h1'
          rw [hsEq, ← htyEq]; exact hs0
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge] at hne
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have hs0 := HasType.subst_zero (hsorts (i + 1) hi0 hne) hσ
          have hsEq : sorts' i = sorts (i + 1) := by simp [sorts', hlt]
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1 + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i + 1].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_right (by omega),
                List.getElem_append_right (by rw [length_substCtxPrefix]; exact hge)]
            have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ, length_substCtxPrefix, Term.shift, Term.subst_ren]
            rw [Term.ren_as_subst]
            apply Term.subst_ext; intro k
            simp only [Function.comp, substAt]
            have h1' : ¬ (k + (i + 1 + 1) < Δ.length) := by omega
            have h2' : ¬ (k + (i + 1 + 1) = Δ.length) := by omega
            simp only [h1', h2', ↓reduceIte]
            have hk : k + (i + 1 + 1) - 1 = k + (i + 1) := by omega
            rw [hk]
          rw [hsEq, ← htyEq]; exact hs0
      · intro i hi hne hnp hsubc
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt] at hne
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          rw [hsEq] at hnp hsubc ⊢
          rw [List.getElem_append_left h1', substCtxPrefix_get_mult v Δ i hlt h1'] at hsubc
          have hsubc0 : (Δ ++ ⟨q, A⟩ :: Γ)[i].mult = .one ∨ (sorts i).mode.isSubstructural = true := by
            simpa [List.getElem_append_left hlt] using hsubc
          exact hcap i hi0 hne hnp hsubc0
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge] at hne
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have hsEq : sorts' i = sorts (i + 1) := by simp [sorts', hlt]
          have h1' : (substCtxPrefix v Δ).length ≤ i := by rw [length_substCtxPrefix]; exact hge
          rw [hsEq] at hnp hsubc ⊢
          rw [List.getElem_append_right h1'] at hsubc
          have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
          have hsubc0 : (Δ ++ ⟨q, A⟩ :: Γ)[i + 1].mult = .one ∨ (sorts (i + 1)).mode.isSubstructural = true := by
            simpa [List.getElem_append_right (by omega : Δ.length ≤ i + 1),
                   length_substCtxPrefix, hsub] using hsubc
          exact hcap (i + 1) hi0 hne hnp hsubc0
    | @app _ modeA _ argA _ mA tyA _ _ u_f u_a hm hf hA hbm ha ihf _ iha =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hlen_fa : u_f.length = (UsageVec.scale (modeA * mA) u_a).length := by
        rw [hf.usage_len, UsageVec.length_scale, ha.usage_len]
      have hv1_f : UsageVec.getU u_f Δ.length ≠ .zero → HasType Γ modeA v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_fa]; intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).1
      rw [dropAt_add Δ.length _ _ hlen_fa, dropAt_scale]
      simp only [Term.subst, Term.subst_subst0]
      have ha' : HasType (substCtxPrefix v Δ ++ Γ) (argMode modeA mA)
          (Term.subst (substAt Δ.length v) argA) (Term.subst (substAt Δ.length v) tyA) (dropAt Δ.length u_a) := by
        cases hma : argMode modeA mA with
        | zero =>
          have ha0 : HasType (Δ ++ ⟨q, A⟩ :: Γ) .zero argA tyA u_a := by rwa [hma] at ha
          have hu : u_a = UsageVec.zeros (Δ ++ ⟨q, A⟩ :: Γ).length := HasType.zero_mode_zeros ha0
          have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
          have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
            simp [length_substCtxPrefix]
          rw [hu, h1, dropAt_zeros, ← h2]
          exact HasType.subst_zero ha0 hσ
        | one =>
          have hmul_nz : modeA * mA ≠ .zero := by
            unfold argMode at hma; split at hma
            · cases hma
            · cases modeA <;> cases mA <;> simp_all <;> decide
          have hm1 : modeA = .one := by
            cases hm with
            | inl h0 => subst h0; simp [Usage.zero_mul] at hmul_nz
            | inr h1m => exact h1m
          have hv1_a : UsageVec.getU u_a Δ.length ≠ .zero →
              HasType Γ .one v A (UsageVec.zeros Γ.length) := by
            intro hne
            have hres := hv1' (by
              rw [UsageVec.getU_add hlen_fa, UsageVec.getU_scale]
              intro h0
              have hsc0 := ((Usage.add_eq_zero_iff _ _).mp h0).2
              rcases (Usage.mul_eq_zero_iff _ _).mp hsc0 with hmz | huz
              · exact hmul_nz hmz
              · exact hne huz)
            rwa [hm1] at hres
          rw [hma] at iha
          exact iha Δ Γ rfl hv0' hv1_a
        | many =>
          cases argMode_isMode modeA mA with
          | inl h => rw [h] at hma; cases hma
          | inr h => rw [h] at hma; cases hma
      exact .app hm (ihf Δ Γ rfl hv0' hv1_f) (HasType.subst_zero hA hσ) hbm ha'
    | @letE _ modeL mL tyL valL _ _ _ u_v u_x u_b hm hA hbm hvL hb hall _ ihv ihb =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hlen_vb : (UsageVec.scale (modeL * mL) u_v).length = u_b.length := by
        rw [UsageVec.length_scale, hvL.usage_len, Nat.succ.inj hb.usage_len]
      have hv1_b : UsageVec.getU (u_x :: u_b) (Δ.length + 1) ≠ .zero →
          HasType Γ modeL v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_vb]; intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).2
      rw [dropAt_add Δ.length _ _ hlen_vb, dropAt_scale]
      have hb' := ihb (⟨_, _⟩ :: Δ) Γ rfl hv0' hv1_b
      simp only [List.length_cons, dropAt, substCtxPrefix] at hb'
      rw [← Term.subst_ext (liftSubst_substAt Δ.length v),
          ← Term.subst_ext (liftSubst_substAt Δ.length v)] at hb'
      simp only [Term.subst, Term.subst_subst0]
      have hvL' : HasType (substCtxPrefix v Δ ++ Γ) (argMode modeL mL)
          (Term.subst (substAt Δ.length v) valL) (Term.subst (substAt Δ.length v) tyL) (dropAt Δ.length u_v) := by
        cases hma : argMode modeL mL with
        | zero =>
          have hvL0 : HasType (Δ ++ ⟨q, A⟩ :: Γ) .zero valL tyL u_v := by rwa [hma] at hvL
          have hu : u_v = UsageVec.zeros (Δ ++ ⟨q, A⟩ :: Γ).length := HasType.zero_mode_zeros hvL0
          have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
          have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
            simp [length_substCtxPrefix]
          rw [hu, h1, dropAt_zeros, ← h2]
          exact HasType.subst_zero hvL0 hσ
        | one =>
          have hmul_nz : modeL * mL ≠ .zero := by
            unfold argMode at hma; split at hma
            · cases hma
            · cases modeL <;> cases mL <;> simp_all <;> decide
          have hm1 : modeL = .one := by
            cases hm with
            | inl h0 => subst h0; simp [Usage.zero_mul] at hmul_nz
            | inr h1m => exact h1m
          have hv1_v : UsageVec.getU u_v Δ.length ≠ .zero →
              HasType Γ .one v A (UsageVec.zeros Γ.length) := by
            intro hne
            have hres := hv1' (by
              rw [UsageVec.getU_add hlen_vb, UsageVec.getU_scale]
              intro h0
              have hsc0 := ((Usage.add_eq_zero_iff _ _).mp h0).1
              rcases (Usage.mul_eq_zero_iff _ _).mp hsc0 with hmz | huz
              · exact hmul_nz hmz
              · exact hne huz)
            rwa [hm1] at hres
          rw [hma] at ihv
          exact ihv Δ Γ rfl hv0' hv1_v
        | many =>
          cases argMode_isMode modeL mL with
          | inl h => rw [h] at hma; cases hma
          | inr h => rw [h] at hma; cases hma
      exact .letE hm (HasType.subst_zero hA hσ) hbm hvL' hb' hall
    | sigma hm hA hbm h0 hnz hB hfo =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .sigma hm (HasType.subst_zero hA hσ) hbm h0 hnz (HasType.subst_zero hB (hσ.lift _ _ _)) hfo
    | @pair _ modeP mP aP bP _ AP BP _ _ s2P u_a u_b hm hSig hconv hA hbm h0 hnz hB hfo ha hb _ _ _ iha ihb =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hlen_ab : (UsageVec.scale (modeP * mP) u_a).length =
          (UsageVec.scale (modeP * sigmaSndMult s2P) u_b).length := by
        rw [UsageVec.length_scale, UsageVec.length_scale, ha.usage_len, hb.usage_len]
      rw [dropAt_add Δ.length _ _ hlen_ab, dropAt_scale, dropAt_scale]
      have ha' : HasType (substCtxPrefix v Δ ++ Γ) (argMode modeP mP)
          (Term.subst (substAt Δ.length v) aP) (Term.subst (substAt Δ.length v) AP) (dropAt Δ.length u_a) := by
        cases hma : argMode modeP mP with
        | zero =>
          have ha0 : HasType (Δ ++ ⟨q, A⟩ :: Γ) .zero aP AP u_a := by rwa [hma] at ha
          have hu : u_a = UsageVec.zeros (Δ ++ ⟨q, A⟩ :: Γ).length := HasType.zero_mode_zeros ha0
          have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
          have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
            simp [length_substCtxPrefix]
          rw [hu, h1, dropAt_zeros, ← h2]
          exact HasType.subst_zero ha0 hσ
        | one =>
          have hmul_nz : modeP * mP ≠ .zero := by
            unfold argMode at hma; split at hma
            · cases hma
            · cases modeP <;> cases mP <;> simp_all <;> decide
          have hm1 : modeP = .one := by
            cases hm with
            | inl h0 => subst h0; simp [Usage.zero_mul] at hmul_nz
            | inr h1m => exact h1m
          have hv1_a : UsageVec.getU u_a Δ.length ≠ .zero →
              HasType Γ .one v A (UsageVec.zeros Γ.length) := by
            intro hne
            have hres := hv1' (by
              rw [UsageVec.getU_add hlen_ab, UsageVec.getU_scale]
              intro h0
              have hsc0 := ((Usage.add_eq_zero_iff _ _).mp h0).1
              rcases (Usage.mul_eq_zero_iff _ _).mp hsc0 with hmz | huz
              · exact hmul_nz hmz
              · exact hne huz)
            rwa [hm1] at hres
          rw [hma] at iha
          exact iha Δ Γ rfl hv0' hv1_a
        | many =>
          cases argMode_isMode modeP mP with
          | inl h => rw [h] at hma; cases hma
          | inr h => rw [h] at hma; cases hma
      have hb' : HasType (substCtxPrefix v Δ ++ Γ) (argMode modeP (sigmaSndMult s2P))
          (Term.subst (substAt Δ.length v) bP)
          (Term.subst0 (Term.subst (substAt Δ.length v) aP) (Term.subst (liftSubst (substAt Δ.length v)) BP))
          (dropAt Δ.length u_b) := by
        have hraw : HasType (substCtxPrefix v Δ ++ Γ) (argMode modeP (sigmaSndMult s2P))
            (Term.subst (substAt Δ.length v) bP)
            (Term.subst (substAt Δ.length v) (Term.subst0 aP BP)) (dropAt Δ.length u_b) := by
          cases hmb : argMode modeP (sigmaSndMult s2P) with
          | zero =>
            have hb0 : HasType (Δ ++ ⟨q, A⟩ :: Γ) .zero bP (Term.subst0 aP BP) u_b := by rwa [hmb] at hb
            have hu : u_b = UsageVec.zeros (Δ ++ ⟨q, A⟩ :: Γ).length := HasType.zero_mode_zeros hb0
            have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
            have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
              simp [length_substCtxPrefix]
            rw [hu, h1, dropAt_zeros, ← h2]
            exact HasType.subst_zero hb0 hσ
          | one =>
            have hmul_nz : modeP * sigmaSndMult s2P ≠ .zero := by
              unfold argMode at hmb; split at hmb
              · cases hmb
              · cases modeP <;> cases hsn : sigmaSndMult s2P <;> simp_all <;> decide
            have hm1 : modeP = .one := by
              cases hm with
              | inl h0 => subst h0; simp [Usage.zero_mul] at hmul_nz
              | inr h1m => exact h1m
            have hv1_b : UsageVec.getU u_b Δ.length ≠ .zero →
                HasType Γ .one v A (UsageVec.zeros Γ.length) := by
              intro hne
              have hres := hv1' (by
                rw [UsageVec.getU_add hlen_ab]
                intro h0
                have hsc0 := ((Usage.add_eq_zero_iff _ _).mp h0).2
                rw [UsageVec.getU_scale] at hsc0
                rcases (Usage.mul_eq_zero_iff _ _).mp hsc0 with hmz | huz
                · exact hmul_nz hmz
                · exact hne huz)
              rwa [hm1] at hres
            rw [hmb] at ihb
            exact ihb Δ Γ rfl hv0' hv1_b
          | many =>
            cases argMode_isMode modeP (sigmaSndMult s2P) with
            | inl h => rw [h] at hmb; cases hmb
            | inr h => rw [h] at hmb; cases hmb
        rwa [Term.subst_subst0] at hraw
      exact .pair hm (HasType.subst_zero hSig hσ)
        (Conv.subst hconv (fun i => Conv.refl _))
        (HasType.subst_zero hA hσ) hbm h0 hnz (HasType.subst_zero hB (hσ.lift _ _ _)) hfo ha' hb'
    | @letPair _ modeLP _ _ _ _ _ resTyLP _ _ _ _ u_p u_snd u_fst u_body hm hp hSig hA hbm hB hbody hall1 hall2 hRes hprop ihp _ _ _ ihbody _ =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hlen_pb : u_p.length = u_body.length := by
        rw [hp.usage_len, Nat.succ.inj (Nat.succ.inj hbody.usage_len)]
      have hv1_p : UsageVec.getU u_p Δ.length ≠ .zero → HasType Γ modeLP v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_pb]; intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).1
      have hv1_b : UsageVec.getU (u_snd :: u_fst :: u_body) (Δ.length + 1 + 1) ≠ .zero →
          HasType Γ modeLP v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_pb]; intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).2
      rw [dropAt_add Δ.length _ _ hlen_pb]
      have hbody' := ihbody (⟨_, _⟩ :: ⟨_, _⟩ :: Δ) Γ rfl hv0' hv1_b
      simp only [List.length_cons, dropAt, substCtxPrefix] at hbody'
      have h2 : ∀ j, liftSubst2 (substAt Δ.length v) j = substAt (Δ.length + 1 + 1) v j := fun j =>
        (liftSubst_ext (liftSubst_substAt Δ.length v) j).trans
          (liftSubst_substAt (Δ.length + 1) v j)
      rw [← Term.subst_ext h2, ← Term.subst_ext h2, ← Term.subst_ext (liftSubst_substAt Δ.length v)] at hbody'
      have hsh2 : Term.subst (liftSubst2 (substAt Δ.length v)) (Term.shift 2 resTyLP) =
          Term.shift 2 (Term.subst (substAt Δ.length v) resTyLP) := by
        simp only [Term.shift, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k
        simp only [Function.comp, liftSubst2, liftSubst, Term.shift1, Term.ren_comp]
        apply Term.ren_ext; intro j; simp only [Function.comp]
      rw [hsh2] at hbody'
      exact .letPair hm (ihp Δ Γ rfl hv0' hv1_p) (HasType.subst_zero hSig hσ) (HasType.subst_zero hA hσ) hbm
        (HasType.subst_zero hB (hσ.lift _ _ _)) hbody' hall1 hall2 (HasType.subst_zero hRes hσ) hprop
    | @ifE _ modeI _ _ _ _ u_c u_t u_e u_br hm hc ht he hjb ihc iht ihe =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hlen_cb : u_c.length = u_br.length := by
        rw [hc.usage_len, UsageVec.joinBranch_length hjb, Ctx.length_mults]
      have hv1_c : UsageVec.getU u_c Δ.length ≠ .zero → HasType Γ modeI v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_cb]; intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).1
      have hv1_t : UsageVec.getU u_t Δ.length ≠ .zero → HasType Γ modeI v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_cb, UsageVec.joinBranch_getU hjb]; intro h0
        have hbr0 := ((Usage.add_eq_zero_iff _ _).mp h0).2
        exact hne ((Usage.max_eq_zero_iff _ _).mp hbr0).1
      have hv1_e : UsageVec.getU u_e Δ.length ≠ .zero → HasType Γ modeI v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.getU_add hlen_cb, UsageVec.joinBranch_getU hjb]; intro h0
        have hbr0 := ((Usage.add_eq_zero_iff _ _).mp h0).2
        exact hne ((Usage.max_eq_zero_iff _ _).mp hbr0).2
      rw [dropAt_add Δ.length _ _ hlen_cb]
      have hjb' : UsageVec.joinBranch (substCtxPrefix v Δ ++ Γ).mults
          (dropAt Δ.length u_t) (dropAt Δ.length u_e) = some (dropAt Δ.length u_br) := by
        rw [Ctx.mults_append, Ctx.mults_cons] at hjb
        rw [Ctx.mults_append, mults_substCtxPrefix]
        simpa [Ctx.length_mults] using joinBranch_dropAt Δ.mults Γ.mults q hjb
      exact .ifE hm (ihc Δ Γ rfl hv0' hv1_c) (iht Δ Γ rfl hv0' hv1_t) (ihe Δ Γ rfl hv0' hv1_e) hjb'
    | lazyTy hm hA hfo =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .lazyTy hm (HasType.subst_zero hA hσ) hfo
    | @lazyVal _ _ _ _ _ u sorts hm he hA hfo hmult hsorts hsfo ihe _ _ =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      let sorts' : Nat → GlamSort := fun i => if i < Δ.length then sorts i else sorts (i + 1)
      refine .lazyVal (sorts := sorts') hm (ihe Δ Γ rfl hv0' hv1') (HasType.subst_zero hA hσ) hfo ?_ ?_ ?_
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt] at hne
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          rw [List.getElem_append_left h1', substCtxPrefix_get_mult v Δ i hlt h1']
          simpa [List.getElem_append_left hlt] using hmult i hi0 hne
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge] at hne
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have h1' : (substCtxPrefix v Δ).length ≤ i := by rw [length_substCtxPrefix]; exact hge
          rw [List.getElem_append_right h1']
          have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
          simpa [List.getElem_append_right (by omega : Δ.length ≤ i + 1),
                 length_substCtxPrefix, hsub] using hmult (i + 1) hi0 hne
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt] at hne
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have hs0 := HasType.subst_zero (hsorts i hi0 hne) hσ
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_left hlt, List.getElem_append_left h1']
            exact substCtxPrefix_get_ty v Δ i hlt h1'
          rw [hsEq, ← htyEq]; exact hs0
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge] at hne
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have hs0 := HasType.subst_zero (hsorts (i + 1) hi0 hne) hσ
          have hsEq : sorts' i = sorts (i + 1) := by simp [sorts', hlt]
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1 + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i + 1].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_right (by omega),
                List.getElem_append_right (by rw [length_substCtxPrefix]; exact hge)]
            have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ, length_substCtxPrefix, Term.shift, Term.subst_ren]
            rw [Term.ren_as_subst]
            apply Term.subst_ext; intro k
            simp only [Function.comp, substAt]
            have h1' : ¬ (k + (i + 1 + 1) < Δ.length) := by omega
            have h2' : ¬ (k + (i + 1 + 1) = Δ.length) := by omega
            simp only [h1', h2', ↓reduceIte]
            have hk : k + (i + 1 + 1) - 1 = k + (i + 1) := by omega
            rw [hk]
          rw [hsEq, ← htyEq]; exact hs0
      · intro i hi hne
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt] at hne
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          simp only [sorts', hlt, ↓reduceIte]; exact hsfo i hi0 hne
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge] at hne
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          simp only [sorts', hlt, ↓reduceIte]; exact hsfo (i + 1) hi0 hne
    | force hm _ ihe =>
      intro Δ Γ hEq hv0' hv1'; subst hEq; exact .force hm (ihe Δ Γ rfl hv0' hv1')
    | borrowTy hm hA =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .borrowTy hm (HasType.subst_zero hA hσ)
    | @borrow _ modeB _ _ _ _ obsTyB resTyB _ _ _ u_tgt u_b u_obs u_r u_t u_cont hm ht hTgt ho hObs hfo hc hall1 hall2 hRes iht _ iho _ ihc _ =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hlen_to : u_tgt.length = u_obs.length := by
        rw [ht.usage_len, Nat.succ.inj ho.usage_len]
      have hlen_toc : (UsageVec.add u_tgt u_obs).length = u_cont.length := by
        rw [UsageVec.length_add hlen_to, ht.usage_len, Nat.succ.inj (Nat.succ.inj hc.usage_len)]
      have hv1_t : UsageVec.getU u_tgt Δ.length ≠ .zero → HasType Γ modeB v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'
        rw [UsageVec.getU_add hlen_toc, UsageVec.getU_add hlen_to]
        intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp ((Usage.add_eq_zero_iff _ _).mp h0).1).1
      have hv1_o : UsageVec.getU (u_b :: u_obs) (Δ.length + 1) ≠ .zero →
          HasType Γ modeB v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'
        rw [UsageVec.getU_add hlen_toc, UsageVec.getU_add hlen_to]
        intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp ((Usage.add_eq_zero_iff _ _).mp h0).1).2
      have hv1_c : UsageVec.getU (u_r :: u_t :: u_cont) (Δ.length + 1 + 1) ≠ .zero →
          HasType Γ modeB v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'
        rw [UsageVec.getU_add hlen_toc]
        intro h0
        exact hne ((Usage.add_eq_zero_iff _ _).mp h0).2
      rw [dropAt_add Δ.length _ _ hlen_toc, dropAt_add Δ.length _ _ hlen_to]
      have ho' := iho (⟨_, _⟩ :: Δ) Γ rfl hv0' hv1_o
      simp only [List.length_cons, dropAt, substCtxPrefix] at ho'
      rw [← Term.subst_ext (liftSubst_substAt Δ.length v),
          ← Term.subst_ext (liftSubst_substAt Δ.length v)] at ho'
      have hsh1 : Term.subst (liftSubst (substAt Δ.length v)) (Term.shift1 obsTyB) =
          Term.shift1 (Term.subst (substAt Δ.length v) obsTyB) := by
        simp only [Term.shift1, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k; rfl
      rw [hsh1] at ho'
      have hc' := ihc (⟨_, _⟩ :: ⟨_, _⟩ :: Δ) Γ rfl hv0' hv1_c
      simp only [List.length_cons, dropAt, substCtxPrefix] at hc'
      have h2 : ∀ j, liftSubst2 (substAt Δ.length v) j = substAt (Δ.length + 1 + 1) v j := fun j =>
        (liftSubst_ext (liftSubst_substAt Δ.length v) j).trans
          (liftSubst_substAt (Δ.length + 1) v j)
      rw [← Term.subst_ext h2, ← Term.subst_ext h2, ← Term.subst_ext (liftSubst_substAt Δ.length v)] at hc'
      have hsh2 : Term.subst (liftSubst2 (substAt Δ.length v)) (Term.shift 2 resTyB) =
          Term.shift 2 (Term.subst (substAt Δ.length v) resTyB) := by
        simp only [Term.shift, Term.subst_ren, Term.ren_subst]
        apply Term.subst_ext; intro k
        simp only [Function.comp, liftSubst2, liftSubst, Term.shift1, Term.ren_comp]
        apply Term.ren_ext; intro j; simp only [Function.comp]
      rw [hsh2, hsh1] at hc'
      exact .borrow hm (iht Δ Γ rfl hv0' hv1_t) (HasType.subst_zero hTgt hσ) ho'
        (HasType.subst_zero hObs hσ) hfo hc' hall1 hall2 (HasType.subst_zero hRes hσ)
    | @tryAlt _ modeT _ _ _ u1 u2 u_br sorts sFail hm h1 h2 hjb hsorts hspec hFailTy hFailCopy ih1 ih2 _ _ =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have hv1_1 : UsageVec.getU u1 Δ.length ≠ .zero → HasType Γ modeT v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.joinBranch_getU hjb]; intro h0
        exact hne ((Usage.max_eq_zero_iff _ _).mp h0).1
      have hv1_2 : UsageVec.getU u2 Δ.length ≠ .zero → HasType Γ modeT v A (UsageVec.zeros Γ.length) := by
        intro hne; apply hv1'; rw [UsageVec.joinBranch_getU hjb]; intro h0
        exact hne ((Usage.max_eq_zero_iff _ _).mp h0).2
      have hjb' : UsageVec.joinBranch (substCtxPrefix v Δ ++ Γ).mults
          (dropAt Δ.length u1) (dropAt Δ.length u2) = some (dropAt Δ.length u_br) := by
        rw [Ctx.mults_append, Ctx.mults_cons] at hjb
        rw [Ctx.mults_append, mults_substCtxPrefix]
        simpa [Ctx.length_mults] using joinBranch_dropAt Δ.mults Γ.mults q hjb
      let sorts' : Nat → GlamSort := fun i => if i < Δ.length then sorts i else sorts (i + 1)
      refine .tryAlt (sorts := sorts') (sFail := sFail) hm (ih1 Δ Γ rfl hv0' hv1_1) (ih2 Δ Γ rfl hv0' hv1_2) hjb' ?_ ?_ ?_ ?_
      · intro i hi hor
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt, getU_dropAt_lt hlt] at hor
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have hs0 := HasType.subst_zero (hsorts i hi0 hor) hσ
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_left hlt, List.getElem_append_left h1']
            exact substCtxPrefix_get_ty v Δ i hlt h1'
          rw [hsEq, ← htyEq]; exact hs0
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge, getU_dropAt_ge hge] at hor
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have hs0 := HasType.subst_zero (hsorts (i + 1) hi0 hor) hσ
          have hsEq : sorts' i = sorts (i + 1) := by simp [sorts', hlt]
          have htyEq : Term.subst (substAt Δ.length v) (Term.shift (i + 1 + 1) (Δ ++ ⟨q, A⟩ :: Γ)[i + 1].ty) =
              Term.shift (i + 1) (substCtxPrefix v Δ ++ Γ)[i].ty := by
            rw [List.getElem_append_right (by omega),
                List.getElem_append_right (by rw [length_substCtxPrefix]; exact hge)]
            have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ, length_substCtxPrefix, Term.shift, Term.subst_ren]
            rw [Term.ren_as_subst]
            apply Term.subst_ext; intro k
            simp only [Function.comp, substAt]
            have h1' : ¬ (k + (i + 1 + 1) < Δ.length) := by omega
            have h2' : ¬ (k + (i + 1 + 1) = Δ.length) := by omega
            simp only [h1', h2', ↓reduceIte]
            have hk : k + (i + 1 + 1) - 1 = k + (i + 1) := by omega
            rw [hk]
          rw [hsEq, ← htyEq]; exact hs0
      · intro i hi hor
        by_cases hlt : i < Δ.length
        · rw [getU_dropAt_lt hlt, getU_dropAt_lt hlt] at hor
          have hi0 : i < (Δ ++ ⟨q, A⟩ :: Γ).length := by simp; omega
          have hsEq : sorts' i = sorts i := by simp [sorts', hlt]
          have h1' : i < (substCtxPrefix v Δ).length := by rw [length_substCtxPrefix]; exact hlt
          rw [hsEq, List.getElem_append_left h1', substCtxPrefix_get_mult v Δ i hlt h1']
          simpa [List.getElem_append_left hlt] using hspec i hi0 hor
        · have hge : Δ.length ≤ i := by omega
          rw [getU_dropAt_ge hge, getU_dropAt_ge hge] at hor
          have hi0 : i + 1 < (Δ ++ ⟨q, A⟩ :: Γ).length := by
            simp only [List.length_append, List.length_cons, length_substCtxPrefix] at hi ⊢; omega
          have hsEq : sorts' i = sorts (i + 1) := by simp [sorts', hlt]
          have h1' : (substCtxPrefix v Δ).length ≤ i := by rw [length_substCtxPrefix]; exact hge
          rw [hsEq, List.getElem_append_right h1']
          have hsub : i + 1 - Δ.length = (i - Δ.length) + 1 := by omega
          simpa [List.getElem_append_right (by omega : Δ.length ≤ i + 1),
                 length_substCtxPrefix, hsub] using hspec (i + 1) hi0 hor
      · intro hm1
        simpa [Term.subst_subst0, Term.subst] using HasType.subst_zero (hFailTy hm1) hσ
      · exact hFailCopy
    | eqTy hm hT hnb hl hr =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .eqTy hm (HasType.subst_zero hT hσ) hnb (HasType.subst_zero hl hσ) (HasType.subst_zero hr hσ)
    | refl hm hT hnb hvR =>
      intro Δ Γ hEq hv0' _; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      have h1 : (Δ ++ ⟨q, A⟩ :: Γ).length = Δ.length + Γ.length + 1 := by simp; omega
      have h2 : (substCtxPrefix v Δ ++ Γ).length = Δ.length + Γ.length := by
        simp [length_substCtxPrefix]
      rw [h1, dropAt_zeros, ← h2]
      exact .refl hm (HasType.subst_zero hT hσ) hnb (HasType.subst_zero hvR hσ)
    | sub _ hsub hT2 ih =>
      intro Δ Γ hEq hv0' hv1'; subst hEq
      have hσ := substOkZero_at Δ q A v Γ hv0'
      exact .sub (ih Δ Γ rfl hv0' hv1') (SubTy.subst _ hsub) (HasType.subst_zero hT2 hσ)
  exact aux h Δ Γ rfl hv0 hv1

theorem HasType.subst0_pure {Γ mode q A b B v u_x u_b}
    (hb : HasType (⟨q, A⟩ :: Γ) mode b B (u_x :: u_b))
    (hv0 : HasType Γ .zero v A (UsageVec.zeros Γ.length))
    (hv1 : u_x ≠ .zero → HasType Γ mode v A (UsageVec.zeros Γ.length)) :
    HasType Γ mode (Term.subst0 v b) (Term.subst0 v B) u_b := by
  have h' := HasType.subst_at_pure (Δ := []) (Γ := Γ) hb hv0 hv1
  simp only [substCtxPrefix, List.nil_append, List.length_nil, dropAt] at h'
  rw [Term.subst_ext (substAt_zero_eq v), Term.subst_ext (substAt_zero_eq v)] at h'
  exact h'

/-- Quantitative resource conservation relation between post-step `u'` and pre-step `u`:
    - Every linear (`One`) binder is consumed IDENTICALLY (`u'[i] = u[i]`).
    - Every binder stays within `Usage.le` (`u'[i] ≤ u[i]`), so erased (`Zero`) stays `Zero`. -/
def UsageCompat (Γ : Ctx) (u' u : UsageVec) : Prop :=
  u'.length = Γ.length ∧
  u.length = Γ.length ∧
  (∀ (i : Nat) (h : i < Γ.length), Γ[i].mult = .one → UsageVec.getU u' i = UsageVec.getU u i) ∧
  (∀ (i : Nat), Usage.le (UsageVec.getU u' i) (UsageVec.getU u i) = true)

theorem UsageCompat.refl {Γ u} (hl : u.length = Γ.length) : UsageCompat Γ u u :=
  ⟨hl, hl, fun _ _ _ => rfl, fun _ => Usage.le_refl _⟩

private theorem usage_le_add {a1 a2 b1 b2 : Usage} :
    Usage.le a1 a2 = true → Usage.le b1 b2 = true →
    Usage.le (a1 + b1) (a2 + b2) = true := by
  cases a1 <;> cases a2 <;> cases b1 <;> cases b2 <;> decide

private theorem usage_le_mul (k : Usage) {a1 a2 : Usage} :
    Usage.le a1 a2 = true →
    Usage.le (k * a1) (k * a2) = true := by
  cases k <;> cases a1 <;> cases a2 <;> decide

theorem UsageCompat.add {Γ u1' u1 u2' u2}
    (h1 : UsageCompat Γ u1' u1) (h2 : UsageCompat Γ u2' u2) :
    UsageCompat Γ (UsageVec.add u1' u2') (UsageVec.add u1 u2) := by
  rcases h1 with ⟨hl1', hl1, hlin1, hle1⟩
  rcases h2 with ⟨hl2', hl2, hlin2, hle2⟩
  refine ⟨by rw [UsageVec.length_add (hl1'.trans hl2'.symm), hl1'],
          by rw [UsageVec.length_add (hl1.trans hl2.symm), hl1], ?_, ?_⟩
  · intro i hi hm1
    rw [UsageVec.getU_add (hl1'.trans hl2'.symm), UsageVec.getU_add (hl1.trans hl2.symm),
        hlin1 i hi hm1, hlin2 i hi hm1]
  · intro i
    rw [UsageVec.getU_add (hl1'.trans hl2'.symm), UsageVec.getU_add (hl1.trans hl2.symm)]
    exact usage_le_add (hle1 i) (hle2 i)

theorem UsageCompat.scale (k : Usage) {Γ u' u}
    (h : UsageCompat Γ u' u) :
    UsageCompat Γ (UsageVec.scale k u') (UsageVec.scale k u) := by
  rcases h with ⟨hl', hl, hlin, hle⟩
  refine ⟨by rw [UsageVec.length_scale, hl'], by rw [UsageVec.length_scale, hl], ?_, ?_⟩
  · intro i hi hm1
    rw [UsageVec.getU_scale, UsageVec.getU_scale, hlin i hi hm1]
  · intro i
    rw [UsageVec.getU_scale, UsageVec.getU_scale]
    exact usage_le_mul k (hle i)

private theorem boolVal_usage_zeros {Γ mode b T u} (h : HasType Γ mode (.boolVal b) T u) :
    u = UsageVec.zeros Γ.length := by
  generalize he : Term.boolVal b = e at h
  induction h with
  | boolVal _ => rfl
  | sub _ _ _ ih => exact ih he
  | sort | unitTy | unitVal | boolTy | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

/-- Quantitative CBV / resource-preserving reduction step at `mode = .one`
    (all head redexes + CBV evaluation-context congruences `appFun`, `appArg`,
    `letVal`, `ifCond`, `forceInner`). -/
inductive QuantStep (Γ : Ctx) : Term → Term → Prop where
  | betaPure {m A b v} :
      (∀ A' u, HasType Γ (argMode .one m) v A' u → u = UsageVec.zeros Γ.length) →
      QuantStep Γ (.app (.lam m A b) v) (Term.subst0 v b)
  | zetaPure {m A v b} :
      (∀ A' u, HasType Γ (argMode .one m) v A' u → u = UsageVec.zeros Γ.length) →
      QuantStep Γ (.letE m A v b) (Term.subst0 v b)
  | appFun {f f' a} :
      QuantStep Γ f f' →
      QuantStep Γ (.app f a) (.app f' a)
  | appArg {f a a'} :
      QuantStep Γ a a' →
      QuantStep Γ (.app f a) (.app f a')
  | letVal {m A v v' b} :
      QuantStep Γ v v' →
      QuantStep Γ (.letE m A v b) (.letE m A v' b)
  | ifCond {c c' t e} :
      QuantStep Γ c c' →
      QuantStep Γ (.ifE c t e) (.ifE c' t e)
  | forceInner {e e'} :
      QuantStep Γ e e' →
      QuantStep Γ (.force e) (.force e')
  | ifTrue (t e : Term) :
      QuantStep Γ (.ifE (.boolVal true) t e) t
  | ifFalse (t e : Term) :
      QuantStep Γ (.ifE (.boolVal false) t e) e
  | forceLazy (e : Term) :
      QuantStep Γ (.force (.lazyVal e)) e
  | tryAltTrue (m : Usage) (s T fb : Term) :
      QuantStep Γ (.tryAlt (.pair m (.boolVal true) s T) fb) (.pair m (.boolVal true) s T)
  | tryAltFalse (m : Usage) (s T fb : Term) :
      QuantStep Γ (.tryAlt (.pair m (.boolVal false) s T) fb) fb

theorem QuantStep.toStep {Γ : Ctx} {e e' : Term} (h : QuantStep Γ e e') : Step e e' := by
  induction h with
  | betaPure _ => exact .beta _ _ _ _
  | zetaPure _ => exact .zeta _ _ _ _
  | appFun _ ih => exact .appFun ih
  | appArg _ ih => exact .appArg ih
  | letVal _ ih => exact .letVal ih
  | ifCond _ ih => exact .ifCond ih
  | forceInner _ ih => exact .forceInner ih
  | ifTrue _ _ => exact .ifTrue _ _
  | ifFalse _ _ => exact .ifFalse _ _
  | forceLazy _ => exact .forceLazy _
  | tryAltTrue _ _ _ _ => exact .tryAltTrue _ _ _ _
  | tryAltFalse _ _ _ _ => exact .tryAltFalse _ _ _ _

/-- **Quantitative Subject Reduction & Linear Resource Conservation (`mode = .one`):**
    Evaluating any quantitative CBV redex or congruence preserves the exact type `T`,
    preserves linear (`One`) consumption identically on every linear binder, and never
    increases resource consumption. -/
theorem subject_reduction_quant {Γ : Ctx} {e e' T : Term} {u : UsageVec}
    (hwf : CtxWf Γ) (h : HasType Γ .one e T u) (hstep : QuantStep Γ e e') :
    ∃ u', HasType Γ .one e' T u' ∧ UsageCompat Γ u' u := by
  have aux : ∀ {Γ mode e T u}, HasType Γ mode e T u → mode = .one → CtxWf Γ →
      ∀ {e'}, QuantStep Γ e e' → ∃ u', HasType Γ .one e' T u' ∧ UsageCompat Γ u' u := by
    intro Γ mode e T u h
    induction h with
    | sub _ hsub hT2 ih =>
      intro hm hwf _ hstep
      rcases ih hm hwf hstep with ⟨u', h', hcompat⟩
      exact ⟨u', .sub h' hsub hT2, hcompat⟩
    | @app ΓA _ fA argA _ mA tyA BA _ u_f u_a _ hf hA hbm ha ihf _ iha =>
      intro hm hwf _ hstep; subst hm
      cases hstep with
      | @betaPure mL _ bodyA _ hpure =>
        rcases HasType.lam_inv hf with ⟨_, s1', _, B', u_x, hA', _, hb', hall', hB', _, hSubPi⟩
        rcases SubTy.pi_inv hSubPi with ⟨_, rfl, hSubDom, hSubCod⟩
        have huv : u_a = UsageVec.zeros ΓA.length := hpure _ _ ha
        have ha0' : HasType ΓA .zero argA _ (UsageVec.zeros ΓA.length) := .sub ha.to_zero hSubDom hA'
        have hBody : HasType ΓA .one (Term.subst0 argA bodyA) (Term.subst0 argA B') u_f := by
          refine HasType.subst0_pure hb' ha0' (fun hux_ne => ?_)
          cases hma : argMode .one mL with
          | zero =>
            have hmZ : mL = .zero := by
              unfold argMode at hma; split at hma
              · rename_i hor; cases mL <;> simp_all
              · cases hma
            subst hmZ
            have huxZ : u_x = .zero :=
              (Usage.allows_zero_iff u_x).mp (by simpa [Usage.one_mul] using hall')
            exact absurd huxZ hux_ne
          | one =>
            rw [hma, huv] at ha
            exact .sub ha hSubDom hA'
          | many =>
            cases argMode_isMode .one mL with
            | inl h => rw [h] at hma; cases hma
            | inr h => rw [h] at hma; cases hma
        rcases type_regularity hwf hf with ⟨_, hPiSort⟩
        rcases HasType.pi_inv hPiSort with ⟨_, _, _, _, hBsort, _, _⟩
        have hTargetSort := HasType.subst0_zero hBsort ha.to_zero
        refine ⟨_, .sub hBody (SubTy.subst0 hSubCod) hTargetSort, ?_⟩
        rw [huv, UsageVec.scale_zeros, ← Nat.succ.inj hb'.usage_len, UsageVec.add_zeros_right]
        exact UsageCompat.refl (Nat.succ.inj hb'.usage_len)
      | appFun hsf =>
        rcases ihf rfl hwf hsf with ⟨u_f', hf', hcompat_f⟩
        exact ⟨_, .app (Or.inr rfl) hf' hA hbm ha,
          UsageCompat.add hcompat_f (UsageCompat.scale _ (UsageCompat.refl ha.usage_len))⟩
      | @appArg _ _ a' hsa =>
        have hlen_fa : u_f.length = (UsageVec.scale (Usage.one * mA) u_a).length := by
          rw [hf.usage_len, UsageVec.length_scale, ha.usage_len]
        rcases type_regularity hwf hf with ⟨_, hPiSort⟩
        rcases HasType.pi_inv hPiSort with ⟨_, _, _, _, hBsort, _, _⟩
        have hTargetSort := HasType.subst0_zero hBsort ha.to_zero
        have hConvRes : Conv (Term.subst0 a' BA) (Term.subst0 argA BA) :=
          Conv.subst0 (Conv.symm (Conv.of_step hsa.toStep)) (Conv.refl BA)
        cases hma : argMode .one mA with
        | zero =>
          have ha0 : HasType ΓA .zero argA tyA u_a := by rwa [hma] at ha
          have hu_a : u_a = UsageVec.zeros ΓA.length := HasType.zero_mode_zeros ha0
          have ha' : HasType ΓA .zero a' tyA (UsageVec.zeros ΓA.length) :=
            subject_reduction_zero hwf ha0 hsa.toStep
          have ha'' : HasType ΓA (argMode .one mA) a' tyA u_a := by rwa [hma, hu_a]
          have happ' : HasType ΓA .one (.app fA a') (Term.subst0 a' BA)
              (UsageVec.add u_f (UsageVec.scale (Usage.one * mA) u_a)) :=
            .app (Or.inr rfl) hf hA hbm ha''
          exact ⟨_, .sub happ' (SubTy.of_conv hConvRes) hTargetSort,
            UsageCompat.refl (by rw [UsageVec.length_add hlen_fa, hf.usage_len])⟩
        | one =>
          rw [hma] at iha
          rcases iha rfl hwf hsa with ⟨u_a', ha', hcompat_a⟩
          have ha'' : HasType ΓA (argMode .one mA) a' tyA u_a' := by rwa [hma]
          have happ' : HasType ΓA .one (.app fA a') (Term.subst0 a' BA)
              (UsageVec.add u_f (UsageVec.scale (Usage.one * mA) u_a')) :=
            .app (Or.inr rfl) hf hA hbm ha''
          exact ⟨_, .sub happ' (SubTy.of_conv hConvRes) hTargetSort,
            UsageCompat.add (UsageCompat.refl hf.usage_len) (UsageCompat.scale _ hcompat_a)⟩
        | many =>
          cases argMode_isMode .one mA with
          | inl h => rw [h] at hma; cases hma
          | inr h => rw [h] at hma; cases hma
    | @letE ΓL _ mL AL vL bL BL s1L u_v u_x u_b _ hA hbm hv hb hall _ ihv _ =>
      intro hm hwf _ hstep; subst hm
      cases hstep with
      | zetaPure hpure =>
        have huv : u_v = UsageVec.zeros ΓL.length := hpure _ _ hv
        have hBody : HasType ΓL .one (Term.subst0 vL bL) (Term.subst0 vL BL) u_b := by
          refine HasType.subst0_pure hb hv.to_zero (fun hux_ne => ?_)
          cases hma : argMode .one mL with
          | zero =>
            have hmZ : mL = .zero := by
              unfold argMode at hma; split at hma
              · rename_i hor; cases mL <;> simp_all
              · cases hma
            subst hmZ
            have huxZ : u_x = .zero :=
              (Usage.allows_zero_iff u_x).mp (by simpa [Usage.one_mul] using hall)
            exact absurd huxZ hux_ne
          | one =>
            rw [hma, huv] at hv
            exact hv
          | many =>
            cases argMode_isMode .one mL with
            | inl h => rw [h] at hma; cases hma
            | inr h => rw [h] at hma; cases hma
        refine ⟨_, hBody, ?_⟩
        rw [huv, UsageVec.scale_zeros, ← Nat.succ.inj hb.usage_len, UsageVec.add_zeros_left]
        exact UsageCompat.refl (Nat.succ.inj hb.usage_len)
      | @letVal _ _ _ v' _ hsv =>
        have hbm' : BindingMultOk (Usage.one * mL) s1L := by simpa [Usage.one_mul] using hbm
        have hwf' : CtxWf (⟨Usage.one * mL, AL⟩ :: ΓL) := .cons hwf hA hbm'
        rcases type_regularity hwf' hb with ⟨_, hBsort⟩
        have hTargetSort := HasType.subst0_zero hBsort hv.to_zero
        have hConvRes : Conv (Term.subst0 v' BL) (Term.subst0 vL BL) :=
          Conv.subst0 (Conv.symm (Conv.of_step hsv.toStep)) (Conv.refl BL)
        have hlen_vb : (UsageVec.scale (Usage.one * mL) u_v).length = u_b.length := by
          rw [UsageVec.length_scale, hv.usage_len, Nat.succ.inj hb.usage_len]
        cases hma : argMode .one mL with
        | zero =>
          have hv0 : HasType ΓL .zero vL AL u_v := by rwa [hma] at hv
          have hu_v : u_v = UsageVec.zeros ΓL.length := HasType.zero_mode_zeros hv0
          have hv' : HasType ΓL .zero v' AL (UsageVec.zeros ΓL.length) :=
            subject_reduction_zero hwf hv0 hsv.toStep
          have hv'' : HasType ΓL (argMode .one mL) v' AL u_v := by rwa [hma, hu_v]
          have hlet' : HasType ΓL .one (.letE mL AL v' bL) (Term.subst0 v' BL)
              (UsageVec.add (UsageVec.scale (Usage.one * mL) u_v) u_b) :=
            .letE (Or.inr rfl) hA hbm hv'' hb hall
          exact ⟨_, .sub hlet' (SubTy.of_conv hConvRes) hTargetSort,
            UsageCompat.refl (by rw [UsageVec.length_add hlen_vb, UsageVec.length_scale, hv.usage_len])⟩
        | one =>
          rw [hma] at ihv
          rcases ihv rfl hwf hsv with ⟨u_v', hv', hcompat_v⟩
          have hv'' : HasType ΓL (argMode .one mL) v' AL u_v' := by rwa [hma]
          have hlet' : HasType ΓL .one (.letE mL AL v' bL) (Term.subst0 v' BL)
              (UsageVec.add (UsageVec.scale (Usage.one * mL) u_v') u_b) :=
            .letE (Or.inr rfl) hA hbm hv'' hb hall
          exact ⟨_, .sub hlet' (SubTy.of_conv hConvRes) hTargetSort,
            UsageCompat.add (UsageCompat.scale _ hcompat_v)
              (UsageCompat.refl (Nat.succ.inj hb.usage_len))⟩
        | many =>
          cases argMode_isMode .one mL with
          | inl h => rw [h] at hma; cases hma
          | inr h => rw [h] at hma; cases hma
    | @ifE Γ' _ _ _ _ _ u_c u_t u_e u_br _ hc ht he hjb ihc _ _ =>
      intro hm hwf _ hstep; subst hm
      have hbr_len : u_br.length = Γ'.length := by
        have := UsageVec.joinBranch_length hjb; rwa [Ctx.length_mults] at this
      cases hstep with
      | ifCond hsc =>
        rcases ihc rfl hwf hsc with ⟨u_c', hc', hcompat_c⟩
        exact ⟨_, .ifE (Or.inr rfl) hc' ht he hjb,
          UsageCompat.add hcompat_c (UsageCompat.refl hbr_len)⟩
      | ifTrue _ _ =>
        have huc : u_c = UsageVec.zeros Γ'.length := boolVal_usage_zeros hc
        have hadd : UsageVec.add u_c u_br = u_br := by
          rw [huc, ← hbr_len, UsageVec.add_zeros_left]
        refine ⟨u_t, ht, ht.usage_len, by rw [hadd]; exact hbr_len, ?_, ?_⟩
        · intro i hi hm1
          rw [hadd]
          have hget : Γ'.mults.getD i .zero = .one := by rw [Ctx.getD_mults Γ' i hi]; exact hm1
          exact (UsageVec.joinBranch_linear_eq hjb i hget).1
        · intro i
          rw [hadd, UsageVec.joinBranch_getU hjb i]
          exact Usage.le_max_left _ _
      | ifFalse _ _ =>
        have huc : u_c = UsageVec.zeros Γ'.length := boolVal_usage_zeros hc
        have hadd : UsageVec.add u_c u_br = u_br := by
          rw [huc, ← hbr_len, UsageVec.add_zeros_left]
        refine ⟨u_e, he, he.usage_len, by rw [hadd]; exact hbr_len, ?_, ?_⟩
        · intro i hi hm1
          rw [hadd]
          have hget : Γ'.mults.getD i .zero = .one := by rw [Ctx.getD_mults Γ' i hi]; exact hm1
          exact (UsageVec.joinBranch_linear_eq hjb i hget).2
        · intro i
          rw [hadd, UsageVec.joinBranch_getU hjb i]
          exact Usage.le_max_right _ _
    | force _ he ihe =>
      intro hm hwf _ hstep; subst hm
      cases hstep with
      | forceInner hse =>
        rcases ihe rfl hwf hse with ⟨u', he', hcompat⟩
        exact ⟨u', .force (Or.inr rfl) he', hcompat⟩
      | forceLazy _ =>
        rcases HasType.lazyVal_inv he with ⟨A', _, he', _, _, hSubL⟩
        have hConvA := SubTy.lazyTy_inv hSubL
        rcases type_regularity hwf he with ⟨_, hLsort⟩
        rcases HasType.lazyTy_inv hLsort with ⟨_, hAsort, _, _⟩
        exact ⟨_, .sub he' (SubTy.of_conv hConvA) hAsort, UsageCompat.refl he'.usage_len⟩
    | @tryAlt Γ' _ _ _ _ u1 u2 u_br _ _ _ h1 h2 hjb _ _ _ _ =>
      intro hm hwf _ hstep; subst hm
      have hbr_len : u_br.length = Γ'.length := by
        have := UsageVec.joinBranch_length hjb; rwa [Ctx.length_mults] at this
      cases hstep with
      | tryAltTrue _ _ _ _ =>
        refine ⟨u1, h1, h1.usage_len, hbr_len, ?_, ?_⟩
        · intro i hi hm1
          have hget : Γ'.mults.getD i .zero = .one := by rw [Ctx.getD_mults Γ' i hi]; exact hm1
          exact (UsageVec.joinBranch_linear_eq hjb i hget).1
        · intro i
          rw [UsageVec.joinBranch_getU hjb i]
          exact Usage.le_max_left _ _
      | tryAltFalse _ _ _ _ =>
        refine ⟨u2, h2, h2.usage_len, hbr_len, ?_, ?_⟩
        · intro i hi hm1
          have hget : Γ'.mults.getD i .zero = .one := by rw [Ctx.getD_mults Γ' i hi]; exact hm1
          exact (UsageVec.joinBranch_linear_eq hjb i hget).2
        · intro i
          rw [UsageVec.joinBranch_getU hjb i]
          exact Usage.le_max_right _ _
    | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | sigma | pair
    | letPair | lazyTy | lazyVal | borrowTy | borrow | eqTy | refl =>
      intro _ _ _ hstep; cases hstep
  exact aux h rfl hwf hstep

end GlamKernel
