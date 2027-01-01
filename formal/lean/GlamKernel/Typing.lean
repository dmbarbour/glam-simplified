import GlamKernel.Reduction

/-!
# Stratified-Sort Quantitative Typing Judgment (`HasType`)

Formalizes `glam-kernel`'s core typing rules from `crates/glam-kernel/src/check.rs`:
- Local contexts `Ctx` (head = de Bruijn `Var 0`) and context well-formedness `CtxWf`
- `HasType Γ mode e T u`: QTT judgment at ambient mode `mode ∈ {0, 1}`, producing usage vector `u`
- Stratified sort discipline (`ensure_no_borrow`, `ensure_first_order`, `ensure_binding_mult`)
- Structural borrow non-escape (`borrow` rule)
- Speculative `tryAlt` unique-capture isolation (`UniqueCapturedInSpeculation`)
- Prop-Sigma elimination restriction (`R14-S1-02`)
- Stratified subtyping subsumption (`HasType.sub`)
- Foundational structural lemmas: usage-vector length, erased zero-usage invariant,
  multiplicity-irrelevance at `mode = 0`, and syntactic inversion lemmas for `Sort`/`Pi`/`Lam`/`Pair`/`LazyTy`/`LazyVal`.
-/

namespace GlamKernel

open Term

/-- Local context entry `(mult, ty)` mirroring `LocalEntry` in `check.rs`. -/
structure CtxEntry where
  mult : Usage
  ty   : Term
  deriving DecidableEq, Repr, Inhabited

/-- Typing context with head = de Bruijn `Var 0`. -/
abbrev Ctx := List CtxEntry

namespace Ctx

/-- Declared binder multiplicities aligned with `UsageVec`. -/
def mults (Γ : Ctx) : List Usage :=
  Γ.map CtxEntry.mult

theorem length_mults (Γ : Ctx) : Γ.mults.length = Γ.length := by
  simp [mults]

theorem getD_mults (Γ : Ctx) (i : Nat) (h : i < Γ.length) :
    Γ.mults.getD i .zero = Γ[i].mult := by
  induction Γ generalizing i with
  | nil => cases h
  | cons e rest ih =>
    cases i with
    | zero => rfl
    | succ j => exact ih j (Nat.lt_of_succ_lt_succ h)

end Ctx

/-- `ensure_binding_mult` (`check.rs`): substructural types (`LINEAR`/`UNIQUE`) cannot be
    bound with multiplicity `Many`. -/
def BindingMultOk (m : Usage) (s : GlamSort) : Prop :=
  m = .many → s.mode.isSubstructural = false

/-- Checking mode for an argument at binder multiplicity `m` under ambient `mode ∈ {0, 1}`. -/
def argMode (mode m : Usage) : Usage :=
  if mode == .zero || m == .zero then .zero else .one

theorem argMode_isMode (mode m : Usage) : (argMode mode m).IsMode := by
  unfold argMode; split
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem argMode_zero_left (m : Usage) : argMode .zero m = .zero := rfl

theorem argMode_zero_right (mode : Usage) : argMode mode .zero = .zero := by
  cases mode <;> rfl

theorem argMode_one_one : argMode .one .one = .one := rfl

theorem argMode_one_many : argMode .one .many = .one := rfl

/-- Second-component binder multiplicity of `Sigma` (`Prop` second component is erased `Zero`). -/
def sigmaSndMult (s2 : GlamSort) : Usage :=
  if s2.isProp then .zero else .one

/-- Core stratified-sort QTT typing judgment `Γ ⊢[mode] e : T | u`. -/
inductive HasType : Ctx → Usage → Term → Term → UsageVec → Prop where
  | sort {Γ mode s} :
      mode.IsMode →
      HasType Γ mode (.sort s) (.sort s.sortOf) (UsageVec.zeros Γ.length)
  | unitTy {Γ mode} :
      mode.IsMode →
      HasType Γ mode .unitTy (.sort .type0) (UsageVec.zeros Γ.length)
  | unitVal {Γ mode} :
      mode.IsMode →
      HasType Γ mode .unitVal .unitTy (UsageVec.zeros Γ.length)
  | boolTy {Γ mode} :
      mode.IsMode →
      HasType Γ mode .boolTy (.sort .type0) (UsageVec.zeros Γ.length)
  | boolVal {Γ mode b} :
      mode.IsMode →
      HasType Γ mode (.boolVal b) .boolTy (UsageVec.zeros Γ.length)
  | var {Γ mode i} :
      mode.IsMode →
      (h : i < Γ.length) →
      HasType Γ mode (.var i) (Term.shift (i + 1) Γ[i].ty) (UsageVec.single Γ.length i mode)
  | pi {Γ mode fm m A B s1 s2} :
      mode.IsMode →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isBorrow = false →
      (s2.isProp = true → fm.isSubstructural = false) →
      (GlamSort.piSort fm s1 s2 = .prop → s1.isProp = false → m ≠ .one) →
      HasType Γ mode (.pi fm m A B) (.sort (GlamSort.piSort fm s1 s2)) (UsageVec.zeros Γ.length)
  | lam {Γ mode fm m A b B s1 s2 u_x u_b} {sorts : Nat → GlamSort} :
      mode.IsMode →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      HasType (⟨mode * m, A⟩ :: Γ) mode b B (u_x :: u_b) →
      Usage.allows (mode * m) u_x = true →
      HasType (⟨mode * m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isBorrow = false →
      (s2.isProp = true → fm.isSubstructural = false) →
      (GlamSort.piSort fm s1 s2 = .prop → s1.isProp = false → m ≠ .one) →
      (∀ (i : Nat) (h : i < Γ.length), UsageVec.getU u_b i ≠ .zero →
        HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort (sorts i)) (UsageVec.zeros Γ.length)) →
      (∀ (i : Nat) (h : i < Γ.length), UsageVec.getU u_b i ≠ .zero →
        (sorts i).isProp = false →
        (Γ[i].mult = .one ∨ (sorts i).mode.isSubstructural = true) →
        ResourceMode.lin.sub fm = true ∧ (sorts i).mode.sub fm = true) →
      HasType Γ mode (.lam m A b) (.pi fm m A B) u_b
  | app {Γ mode f a fm m A B s1 u_f u_a} :
      mode.IsMode →
      HasType Γ mode f (.pi fm m A B) u_f →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      HasType Γ (argMode mode m) a A u_a →
      HasType Γ mode (.app f a) (Term.subst0 a B)
        (UsageVec.add u_f (UsageVec.scale (mode * m) u_a))
  | letE {Γ mode m A v b B s1 u_v u_x u_b} :
      mode.IsMode →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      HasType Γ (argMode mode m) v A u_v →
      HasType (⟨mode * m, A⟩ :: Γ) mode b B (u_x :: u_b) →
      Usage.allows (mode * m) u_x = true →
      HasType Γ mode (.letE m A v b) (Term.subst0 v B)
        (UsageVec.add (UsageVec.scale (mode * m) u_v) u_b)
  | sigma {Γ mode m A B s1 s2} :
      mode.IsMode →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      (m = .zero → s1.isBorrow = false) →
      (m ≠ .zero → s1.isFirstOrder = true) →
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isFirstOrder = true →
      HasType Γ mode (.sigma m A B) (.sort (GlamSort.sigmaSort m s1 s2)) (UsageVec.zeros Γ.length)
  | pair {Γ mode m a b sigTy A B sSig s1 s2 u_a u_b} :
      mode.IsMode →
      HasType Γ .zero sigTy (.sort sSig) (UsageVec.zeros Γ.length) →
      Conv sigTy (.sigma m A B) →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      (m = .zero → s1.isBorrow = false) →
      (m ≠ .zero → s1.isFirstOrder = true) →
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      s2.isFirstOrder = true →
      HasType Γ (argMode mode m) a A u_a →
      HasType Γ (argMode mode (sigmaSndMult s2)) b (Term.subst0 a B) u_b →
      HasType Γ mode (.pair m a b sigTy) sigTy
        (UsageVec.add (UsageVec.scale (mode * m) u_a)
          (UsageVec.scale (mode * sigmaSndMult s2) u_b))
  | letPair {Γ mode p body m A B resTy sPair s1 s2 sRes u_p u_snd u_fst u_body} :
      mode.IsMode →
      HasType Γ mode p (.sigma m A B) u_p →
      HasType Γ .zero (.sigma m A B) (.sort sPair) (UsageVec.zeros Γ.length) →
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) →
      BindingMultOk m s1 →
      HasType (⟨mode * m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) →
      HasType (⟨mode * sigmaSndMult s2, B⟩ :: ⟨mode * m, A⟩ :: Γ) mode
        body (Term.shift 2 resTy) (u_snd :: u_fst :: u_body) →
      Usage.allows (mode * sigmaSndMult s2) u_snd = true →
      Usage.allows (mode * m) u_fst = true →
      HasType Γ .zero resTy (.sort sRes) (UsageVec.zeros Γ.length) →
      (sPair.isProp = true → sRes.isProp = true) →
      HasType Γ mode (.letPair p body) resTy (UsageVec.add u_p u_body)
  | ifE {Γ mode c t e T u_c u_t u_e u_br} :
      mode.IsMode →
      HasType Γ mode c .boolTy u_c →
      HasType Γ mode t T u_t →
      HasType Γ mode e T u_e →
      UsageVec.joinBranch Γ.mults u_t u_e = some u_br →
      HasType Γ mode (.ifE c t e) T (UsageVec.add u_c u_br)
  | lazyTy {Γ mode A s} :
      mode.IsMode →
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) →
      s.isFirstOrder = true →
      HasType Γ mode (.lazyTy A) (.sort s) (UsageVec.zeros Γ.length)
  | lazyVal {Γ mode e A s u} {sorts : Nat → GlamSort} :
      mode.IsMode →
      HasType Γ mode e A u →
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) →
      s.isFirstOrder = true →
      (∀ (i : Nat) (h : i < Γ.length), UsageVec.getU u i ≠ .zero → Γ[i].mult = .many) →
      (∀ (i : Nat) (h : i < Γ.length), UsageVec.getU u i ≠ .zero →
        HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort (sorts i)) (UsageVec.zeros Γ.length)) →
      (∀ (i : Nat), i < Γ.length → UsageVec.getU u i ≠ .zero → (sorts i).isFirstOrder = true) →
      HasType Γ mode (.lazyVal e) (.lazyTy A) u
  | force {Γ mode e A u} :
      mode.IsMode →
      HasType Γ mode e (.lazyTy A) u →
      HasType Γ mode (.force e) A u
  | borrowTy {Γ mode A s} :
      mode.IsMode →
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) →
      HasType Γ mode (.borrowTy A) (.sort (.borrow s.level)) (UsageVec.zeros Γ.length)
  | borrow {Γ mode tgt obs cont tgtTy obsTy resTy sTgt sObs sRes
      u_tgt u_b u_obs u_r u_t u_cont} :
      mode.IsMode →
      HasType Γ mode tgt tgtTy u_tgt →
      HasType Γ .zero tgtTy (.sort sTgt) (UsageVec.zeros Γ.length) →
      HasType (⟨mode * .many, .borrowTy tgtTy⟩ :: Γ) mode obs (Term.shift1 obsTy) (u_b :: u_obs) →
      HasType Γ .zero obsTy (.sort sObs) (UsageVec.zeros Γ.length) →
      sObs.isFirstOrder = true →
      HasType (⟨mode * sigmaSndMult sObs, Term.shift1 obsTy⟩ :: ⟨mode, tgtTy⟩ :: Γ) mode
        cont (Term.shift 2 resTy) (u_r :: u_t :: u_cont) →
      Usage.allows (mode * sigmaSndMult sObs) u_r = true →
      Usage.allows mode u_t = true →
      HasType Γ .zero resTy (.sort sRes) (UsageVec.zeros Γ.length) →
      HasType Γ mode (.borrow tgt obs cont) resTy
        (UsageVec.add (UsageVec.add u_tgt u_obs) u_cont)
  | tryAlt {Γ mode primary fallback sndTy u1 u2 u_br} {sorts : Nat → GlamSort} {sFail : GlamSort} :
      mode.IsMode →
      HasType Γ mode primary (.sigma .many .boolTy sndTy) u1 →
      HasType Γ mode fallback (.sigma .many .boolTy sndTy) u2 →
      UsageVec.joinBranch Γ.mults u1 u2 = some u_br →
      (∀ (i : Nat) (h : i < Γ.length),
        UsageVec.getU u1 i ≠ .zero ∨ UsageVec.getU u2 i ≠ .zero →
        HasType Γ .zero (Term.shift (i + 1) Γ[i].ty) (.sort (sorts i)) (UsageVec.zeros Γ.length)) →
      (∀ (i : Nat) (h : i < Γ.length),
        UsageVec.getU u1 i ≠ .zero ∨ UsageVec.getU u2 i ≠ .zero →
        (sorts i).mode.isUnique = false ∧ (Γ[i].mult = .one → (sorts i).isComp = false)) →
      (mode = .one →
        HasType Γ .zero (Term.subst0 (.boolVal false) sndTy) (.sort sFail) (UsageVec.zeros Γ.length)) →
      (mode = .one → sFail.isFirstOrder = true ∧
        (sFail.isProp = true ∨ (sFail.level = 0 ∧ sFail.mode.isSubstructural = false))) →
      HasType Γ mode (.tryAlt primary fallback) (.sigma .many .boolTy sndTy) u_br
  | eqTy {Γ mode T l r s} :
      mode.IsMode →
      HasType Γ .zero T (.sort s) (UsageVec.zeros Γ.length) →
      s.isBorrow = false →
      HasType Γ .zero l T (UsageVec.zeros Γ.length) →
      HasType Γ .zero r T (UsageVec.zeros Γ.length) →
      HasType Γ mode (.eqTy T l r) (.sort .prop) (UsageVec.zeros Γ.length)
  | refl {Γ mode T v s} :
      mode.IsMode →
      HasType Γ .zero T (.sort s) (UsageVec.zeros Γ.length) →
      s.isBorrow = false →
      HasType Γ .zero v T (UsageVec.zeros Γ.length) →
      HasType Γ mode (.refl T v) (.eqTy T v v) (UsageVec.zeros Γ.length)
  | sub {Γ mode e T1 T2 s2 u} :
      HasType Γ mode e T1 u →
      SubTy T1 T2 →
      HasType Γ .zero T2 (.sort s2) (UsageVec.zeros Γ.length) →
      HasType Γ mode e T2 u

/-- Well-formed typing context: every entry's type is well-sorted in the enclosing prefix
    context and satisfies `BindingMultOk`. -/
inductive CtxWf : Ctx → Prop where
  | nil : CtxWf []
  | cons {Γ : Ctx} {m : Usage} {A : Term} {s : GlamSort} :
      CtxWf Γ →
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) →
      BindingMultOk m s →
      CtxWf (⟨m, A⟩ :: Γ)

namespace HasType

theorem isMode {Γ mode e T u} (h : HasType Γ mode e T u) : mode.IsMode := by
  induction h with
  | sub _ _ _ ih => exact ih
  | sort hm | unitTy hm | unitVal hm | boolTy hm | boolVal hm | var hm _
  | pi hm _ _ _ _ | lam hm _ _ _ _ _ _ _ _ | app hm _ _ _ _ | letE hm _ _ _ _ _
  | sigma hm _ _ _ _ _ _ | pair hm _ _ _ _ _ _ _ _ _ _ | letPair hm _ _ _ _ _ _ _ _ _ _
  | ifE hm _ _ _ _ | lazyTy hm _ _ | lazyVal hm _ _ _ _ _ _ | force hm _ | borrowTy hm _
  | borrow hm _ _ _ _ _ _ _ _ _ | tryAlt hm _ _ _ _ _ _ _ | eqTy hm _ _ _ _ | refl hm _ _ _ =>
    exact hm

theorem usage_len {Γ mode e T u} (h : HasType Γ mode e T u) : u.length = Γ.length := by
  induction h with
  | sort _ | unitTy _ | unitVal _ | boolTy _ | boolVal _
  | pi _ _ _ _ _ _ _ | sigma _ _ _ _ _ _ _ | lazyTy _ _ _ | borrowTy _ _
  | eqTy _ _ _ _ _ | refl _ _ _ _ =>
    exact UsageVec.length_zeros _
  | var _ _ => exact UsageVec.length_single _ _ _
  | lam _ _ _ _ _ _ _ _ _ _ _ _ ihb _ _ => exact Nat.succ.inj ihb
  | app _ _ _ _ _ ihf _ iha =>
    rw [UsageVec.length_add (by rw [ihf, UsageVec.length_scale, iha]), ihf]
  | letE _ _ _ _ _ _ _ ihv ihb =>
    have hb : _ = _ := Nat.succ.inj ihb
    rw [UsageVec.length_add (by rw [UsageVec.length_scale, ihv, hb]), UsageVec.length_scale, ihv]
  | pair _ _ _ _ _ _ _ _ _ _ _ _ _ _ iha ihb =>
    rw [UsageVec.length_add (by rw [UsageVec.length_scale, UsageVec.length_scale, iha, ihb]),
        UsageVec.length_scale, iha]
  | letPair _ _ _ _ _ _ _ _ _ _ _ ihp _ _ _ ihbody _ =>
    have hb := Nat.succ.inj (Nat.succ.inj ihbody)
    rw [UsageVec.length_add (by rw [ihp, hb]), ihp]
  | ifE _ _ _ _ hjb ihc _ _ =>
    have hbr := UsageVec.joinBranch_length hjb
    rw [Ctx.length_mults] at hbr
    rw [UsageVec.length_add (by rw [ihc, hbr]), ihc]
  | lazyVal _ _ _ _ _ _ _ ihe _ _ => exact ihe
  | force _ _ ihe => exact ihe
  | borrow _ _ _ _ _ _ _ _ _ _ iht _ iho _ ihc _ =>
    have ho : _ = _ := Nat.succ.inj iho
    have hc : _ = _ := Nat.succ.inj (Nat.succ.inj ihc)
    have hlen1 := UsageVec.length_add (iht.trans ho.symm)
    rw [iht] at hlen1
    have hlen2 := UsageVec.length_add (hlen1.trans hc.symm)
    rw [hlen2, hlen1]
  | tryAlt _ _ _ hjb _ _ _ _ _ _ _ =>
    have hbr := UsageVec.joinBranch_length hjb
    rw [Ctx.length_mults] at hbr
    exact hbr
  | sub _ _ _ ih => exact ih

/-- Erased (`mode = .zero`) derivations ALWAYS consume zero resources. -/
theorem zero_mode_zeros {Γ e T u} (h : HasType Γ .zero e T u) :
    u = UsageVec.zeros Γ.length := by
  generalize hm : Usage.zero = mode at h
  induction h with
  | sort _ | unitTy _ | unitVal _ | boolTy _ | boolVal _
  | pi _ _ _ _ _ _ _ | sigma _ _ _ _ _ _ _ | lazyTy _ _ _ | borrowTy _ _
  | eqTy _ _ _ _ _ | refl _ _ _ _ => rfl
  | var _ _ => subst hm; exact UsageVec.single_zero_mode _ _
  | lam _ _ _ _ _ _ _ _ _ _ _ _ ihb _ _ =>
    have h0 := ihb hm
    cases h0; rfl
  | app _ _ _ _ _ ihf _ iha =>
    subst hm
    have hf := ihf rfl
    have ha := iha rfl
    rw [hf, ha, Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros]
  | letE _ _ _ _ _ _ _ ihv ihb =>
    subst hm
    have hv := ihv rfl
    have hb := ihb rfl
    cases hb
    rw [hv, Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros]
  | pair _ _ _ _ _ _ _ _ _ _ _ _ _ _ iha ihb =>
    subst hm
    have ha := iha rfl
    have hb := ihb rfl
    rw [ha, hb, UsageVec.scale_zeros, UsageVec.scale_zeros, UsageVec.add_zeros_zeros]
  | letPair _ _ _ _ _ _ _ _ _ _ _ ihp _ _ _ ihbody _ =>
    subst hm
    have hp := ihp rfl
    have hb := ihbody rfl
    cases hb
    rw [hp, UsageVec.add_zeros_zeros]
  | @ifE Γ' _ _ _ _ _ _ _ _ _ _ _ _ _ hjb ihc iht ihe =>
    subst hm
    have hc := ihc rfl
    have ht := iht rfl
    have he := ihe rfl
    rw [ht, he] at hjb
    have hzm := UsageVec.joinBranch_zeros Γ'.mults
    rw [Ctx.length_mults] at hzm
    rw [hzm] at hjb
    injection hjb with hbr
    subst hbr
    rw [hc, UsageVec.add_zeros_zeros]
  | lazyVal _ _ _ _ _ _ _ ihe _ _ => exact ihe hm
  | force _ _ ihe => exact ihe hm
  | borrow _ _ _ _ _ _ _ _ _ _ iht _ iho _ ihc _ =>
    subst hm
    have ht := iht rfl
    have ho := iho rfl
    have hc := ihc rfl
    cases ho; cases hc
    rw [ht, UsageVec.add_zeros_zeros, UsageVec.add_zeros_zeros]
  | @tryAlt Γ' _ _ _ _ _ _ _ _ _ _ _ _ hjb _ _ _ _ ih1 ih2 _ =>
    subst hm
    have h1 := ih1 rfl
    have h2 := ih2 rfl
    rw [h1, h2] at hjb
    have hzm := UsageVec.joinBranch_zeros Γ'.mults
    rw [Ctx.length_mults] at hzm
    rw [hzm] at hjb
    injection hjb with hbr
    exact hbr.symm
  | sub _ _ _ ih => exact ih hm

/-- Two contexts have identical types (possibly differing binder multiplicities). -/
def SameTypes : Ctx → Ctx → Prop
  | [], [] => True
  | e1 :: r1, e2 :: r2 => e1.ty = e2.ty ∧ SameTypes r1 r2
  | _, _ => False

theorem SameTypes.refl : ∀ Γ, SameTypes Γ Γ
  | [] => trivial
  | _ :: r => ⟨rfl, SameTypes.refl r⟩

theorem SameTypes.length {Γ1 Γ2} (h : SameTypes Γ1 Γ2) : Γ1.length = Γ2.length := by
  induction Γ1 generalizing Γ2 with
  | nil => cases Γ2 with | nil => rfl | cons => cases h
  | cons _ r1 ih =>
    cases Γ2 with
    | nil => cases h
    | cons _ r2 => exact congrArg Nat.succ (ih h.2)

theorem SameTypes.get_ty {Γ1 Γ2} (h : SameTypes Γ1 Γ2) :
    ∀ i (h1 : i < Γ1.length) (h2 : i < Γ2.length), Γ1[i].ty = Γ2[i].ty := by
  induction Γ1 generalizing Γ2 with
  | nil => intro i h1; cases h1
  | cons e1 r1 ih =>
    cases Γ2 with
    | nil => cases h
    | cons e2 r2 =>
      intro i h1 h2
      cases i with
      | zero => exact h.1
      | succ j => exact ih h.2 j (Nat.lt_of_succ_lt_succ h1) (Nat.lt_of_succ_lt_succ h2)

theorem SameTypes.cons {e1 e2 : CtxEntry} {Γ1 Γ2 : Ctx}
    (ht : e1.ty = e2.ty) (hr : SameTypes Γ1 Γ2) : SameTypes (e1 :: Γ1) (e2 :: Γ2) :=
  ⟨ht, hr⟩

/-- Erased (`mode = .zero`) derivations depend ONLY on context types, never on binder
    multiplicities (`zero_change_mults`). -/
theorem zero_change_mults {Γ1 Γ2 e T u} (h : HasType Γ1 .zero e T u)
    (hs : SameTypes Γ1 Γ2) : HasType Γ2 .zero e T (UsageVec.zeros Γ2.length) := by
  have aux : ∀ {Γ1 mode e T u}, HasType Γ1 mode e T u → mode = .zero →
      ∀ {Γ2}, SameTypes Γ1 Γ2 → HasType Γ2 .zero e T (UsageVec.zeros Γ2.length) := by
    intro Γ1 mode e T u h
    induction h with
    | sort _ => intro _ _ _; exact .sort (Or.inl rfl)
    | unitTy _ => intro _ _ _; exact .unitTy (Or.inl rfl)
    | unitVal _ => intro _ _ _; exact .unitVal (Or.inl rfl)
    | boolTy _ => intro _ _ _; exact .boolTy (Or.inl rfl)
    | boolVal _ => intro _ _ _; exact .boolVal (Or.inl rfl)
    | @var _ _ i _ hi =>
      intro _ Γ2 hs
      have hi2 : i < Γ2.length := by rw [← hs.length]; exact hi
      have hty := hs.get_ty i hi hi2
      rw [hty]
      simpa [UsageVec.single_zero_mode] using HasType.var (Γ := Γ2) (mode := .zero) (Or.inl rfl) hi2
    | pi _ _ hbm _ hnb hpfm hpone ihA ihB =>
      intro _ Γ2 hs
      exact .pi (Or.inl rfl) (ihA rfl hs) hbm (ihB rfl (SameTypes.cons rfl hs)) hnb hpfm hpone
    | lam _ _ hbm _ _ _ hnb hpfm hpone _ _ ihA ihb ihB _ =>
      intro hm Γ2 hs
      subst hm
      have hb := ihb rfl (SameTypes.cons rfl hs)
      have hB := ihB rfl (SameTypes.cons rfl hs)
      exact .lam (sorts := fun _ => .type0) (Or.inl rfl) (ihA rfl hs) hbm hb rfl hB hnb hpfm hpone
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | app _ _ _ hbm _ ihf ihA iha =>
      intro hm Γ2 hs
      subst hm
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.app (Or.inl rfl) (ihf rfl hs) (ihA rfl hs) hbm (iha rfl hs)
    | letE _ _ hbm _ _ _ ihA ihv ihb =>
      intro hm Γ2 hs
      subst hm
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.letE (Or.inl rfl) (ihA rfl hs) hbm (ihv rfl hs) (ihb rfl (SameTypes.cons rfl hs)) rfl
    | sigma _ _ hbm h0 hnz _ hfo ihA ihB =>
      intro _ Γ2 hs
      exact .sigma (Or.inl rfl) (ihA rfl hs) hbm h0 hnz (ihB rfl (SameTypes.cons rfl hs)) hfo
    | pair _ _ hconv _ hbm h0 hnz _ hfo _ _ ihSig ihA ihB iha ihb =>
      intro hm Γ2 hs
      subst hm
      simpa [Usage.zero_mul, UsageVec.scale_zeros, UsageVec.add_zeros_zeros] using
        HasType.pair (Or.inl rfl) (ihSig rfl hs) hconv (ihA rfl hs) hbm h0 hnz
          (ihB rfl (SameTypes.cons rfl hs)) hfo (iha rfl hs) (ihb rfl hs)
    | letPair _ _ _ _ hbm _ _ _ _ _ hprop ihp ihSig ihA ihB ihbody ihRes =>
      intro hm Γ2 hs
      subst hm
      simpa [UsageVec.add_zeros_zeros] using
        HasType.letPair (Or.inl rfl) (ihp rfl hs) (ihSig rfl hs) (ihA rfl hs) hbm
          (ihB rfl (SameTypes.cons rfl hs))
          (ihbody rfl (SameTypes.cons rfl (SameTypes.cons rfl hs)))
          rfl rfl (ihRes rfl hs) hprop
    | ifE _ _ _ _ _ ihc iht ihe =>
      intro hm Γ2 hs
      subst hm
      have hjb := UsageVec.joinBranch_zeros Γ2.mults
      rw [Ctx.length_mults] at hjb
      simpa [UsageVec.add_zeros_zeros] using
        HasType.ifE (Or.inl rfl) (ihc rfl hs) (iht rfl hs) (ihe rfl hs) hjb
    | lazyTy _ _ hfo ihA =>
      intro _ Γ2 hs; exact .lazyTy (Or.inl rfl) (ihA rfl hs) hfo
    | lazyVal _ _ _ hfo _ _ _ ihe ihA _ =>
      intro hm Γ2 hs
      exact .lazyVal (sorts := fun _ => .type0) (Or.inl rfl) (ihe hm hs) (ihA rfl hs) hfo
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
        (fun i _ hne => by simp [UsageVec.getU_zeros] at hne)
    | force _ _ ihe =>
      intro hm Γ2 hs; exact .force (Or.inl rfl) (ihe hm hs)
    | borrowTy _ _ ihA =>
      intro _ Γ2 hs; exact .borrowTy (Or.inl rfl) (ihA rfl hs)
    | borrow _ _ _ _ _ hfo _ _ _ _ iht ihTgt iho ihObs ihc ihRes =>
      intro hm Γ2 hs
      subst hm
      simpa [UsageVec.add_zeros_zeros] using
        HasType.borrow (Or.inl rfl) (iht rfl hs) (ihTgt rfl hs)
          (iho rfl (SameTypes.cons rfl hs))
          (ihObs rfl hs) hfo
          (ihc rfl (SameTypes.cons rfl (SameTypes.cons rfl hs)))
          rfl rfl (ihRes rfl hs)
    | tryAlt _ _ _ _ _ _ _ _ ih1 ih2 _ _ =>
      intro hm Γ2 hs
      subst hm
      have hjb := UsageVec.joinBranch_zeros Γ2.mults
      rw [Ctx.length_mults] at hjb
      exact .tryAlt (sorts := fun _ => .type0) (sFail := .type0) (Or.inl rfl) (ih1 rfl hs) (ih2 rfl hs) hjb
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun i _ hor => by simp [UsageVec.getU_zeros] at hor)
        (fun h => nomatch h) (fun h => nomatch h)
    | eqTy _ _ hnb _ _ ihT ihl ihr =>
      intro _ Γ2 hs; exact .eqTy (Or.inl rfl) (ihT rfl hs) hnb (ihl rfl hs) (ihr rfl hs)
    | refl _ _ hnb _ ihT ihv =>
      intro _ Γ2 hs; exact .refl (Or.inl rfl) (ihT rfl hs) hnb (ihv rfl hs)
    | sub _ hsub _ ih ihT =>
      intro hm Γ2 hs; exact .sub (ih hm hs) hsub (ihT rfl hs)
  exact aux h rfl hs

-- Syntactic Inversion Lemmas (modulo stratified subtyping `SubTy`)

theorem sort_inv {Γ mode s T u} (h : HasType Γ mode (.sort s) T u) :
    SubTy (.sort s.sortOf) T := by
  generalize he : Term.sort s = e at h
  induction h with
  | sort _ => cases he; exact SubTy.refl _
  | sub _ hsub _ ih => exact SubTy.trans (ih he) hsub
  | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem pi_inv {Γ mode fm m A B T u} (h : HasType Γ mode (.pi fm m A B) T u) :
    ∃ s1 s2,
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) ∧
      BindingMultOk m s1 ∧
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) ∧
      s2.isBorrow = false ∧
      SubTy (.sort (GlamSort.piSort fm s1 s2)) T := by
  generalize he : Term.pi fm m A B = e at h
  induction h with
  | pi _ hA hbm hB hnb _ _ =>
    cases he
    exact ⟨_, _, hA, hbm, hB, hnb, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨s1, s2, hA, hbm, hB, hnb, hs⟩
    exact ⟨s1, s2, hA, hbm, hB, hnb, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem lam_inv {Γ mode m A b T u} (h : HasType Γ mode (.lam m A b) T u) :
    ∃ fm s1 s2 B u_x,
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) ∧
      BindingMultOk m s1 ∧
      HasType (⟨mode * m, A⟩ :: Γ) mode b B (u_x :: u) ∧
      Usage.allows (mode * m) u_x = true ∧
      HasType (⟨mode * m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) ∧
      s2.isBorrow = false ∧
      SubTy (.pi fm m A B) T := by
  generalize he : Term.lam m A b = e at h
  induction h with
  | lam _ hA hbm hb hall hB hnb _ _ _ _ =>
    cases he
    exact ⟨_, _, _, _, _, hA, hbm, hb, hall, hB, hnb, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨fm, s1, s2, B, u_x, hA, hbm, hb, hall, hB, hnb, hs⟩
    exact ⟨fm, s1, s2, B, u_x, hA, hbm, hb, hall, hB, hnb, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem sigma_inv {Γ mode m A B T u} (h : HasType Γ mode (.sigma m A B) T u) :
    ∃ s1 s2,
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) ∧
      BindingMultOk m s1 ∧
      (m = .zero → s1.isBorrow = false) ∧
      (m ≠ .zero → s1.isFirstOrder = true) ∧
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) ∧
      s2.isFirstOrder = true ∧
      SubTy (.sort (GlamSort.sigmaSort m s1 s2)) T := by
  generalize he : Term.sigma m A B = e at h
  induction h with
  | sigma _ hA hbm h0 hnz hB hfo =>
    cases he
    exact ⟨_, _, hA, hbm, h0, hnz, hB, hfo, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨s1, s2, hA, hbm, h0, hnz, hB, hfo, hs⟩
    exact ⟨s1, s2, hA, hbm, h0, hnz, hB, hfo, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem pair_inv {Γ mode m a b sigTy T u} (h : HasType Γ mode (.pair m a b sigTy) T u) :
    ∃ A B sSig s1 s2 u_a u_b,
      HasType Γ .zero sigTy (.sort sSig) (UsageVec.zeros Γ.length) ∧
      Conv sigTy (.sigma m A B) ∧
      HasType Γ .zero A (.sort s1) (UsageVec.zeros Γ.length) ∧
      BindingMultOk m s1 ∧
      HasType (⟨m, A⟩ :: Γ) .zero B (.sort s2) (UsageVec.zeros (Γ.length + 1)) ∧
      s2.isFirstOrder = true ∧
      HasType Γ (argMode mode m) a A u_a ∧
      HasType Γ (argMode mode (sigmaSndMult s2)) b (Term.subst0 a B) u_b ∧
      u = UsageVec.add (UsageVec.scale (mode * m) u_a)
            (UsageVec.scale (mode * sigmaSndMult s2) u_b) ∧
      SubTy sigTy T := by
  generalize he : Term.pair m a b sigTy = e at h
  induction h with
  | pair _ hSig hconv hA hbm _ _ hB hfo ha hb =>
    cases he
    exact ⟨_, _, _, _, _, _, _, hSig, hconv, hA, hbm, hB, hfo, ha, hb, rfl, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨A, B, sSig, s1, s2, u_a, u_b, hSig, hconv, hA, hbm, hB, hfo, ha, hb, hu, hs⟩
    exact ⟨A, B, sSig, s1, s2, u_a, u_b, hSig, hconv, hA, hbm, hB, hfo, ha, hb, hu, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma
  | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem lazyTy_inv {Γ mode A T u} (h : HasType Γ mode (.lazyTy A) T u) :
    ∃ s,
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) ∧
      s.isFirstOrder = true ∧
      SubTy (.sort s) T := by
  generalize he : Term.lazyTy A = e at h
  induction h with
  | lazyTy _ hA hfo => cases he; exact ⟨_, hA, hfo, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨s, hA, hfo, hs⟩
    exact ⟨s, hA, hfo, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem lazyVal_inv {Γ mode e T u} (h : HasType Γ mode (.lazyVal e) T u) :
    ∃ A s,
      HasType Γ mode e A u ∧
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) ∧
      s.isFirstOrder = true ∧
      SubTy (.lazyTy A) T := by
  generalize he : Term.lazyVal e = t at h
  induction h with
  | lazyVal _ hE hA hfo _ _ _ => cases he; exact ⟨_, _, hE, hA, hfo, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨A, s, hE, hA, hfo, hs⟩
    exact ⟨A, s, hE, hA, hfo, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | force | borrowTy | borrow | tryAlt | eqTy | refl =>
    cases he

theorem borrowTy_inv {Γ mode A T u} (h : HasType Γ mode (.borrowTy A) T u) :
    ∃ s,
      HasType Γ .zero A (.sort s) (UsageVec.zeros Γ.length) ∧
      SubTy (.sort (.borrow s.level)) T := by
  generalize he : Term.borrowTy A = t at h
  induction h with
  | borrowTy _ hA => cases he; exact ⟨_, hA, SubTy.refl _⟩
  | sub _ hsub _ ih =>
    rcases ih he with ⟨s, hA, hs⟩
    exact ⟨s, hA, SubTy.trans hs hsub⟩
  | sort | unitTy | unitVal | boolTy | boolVal | var | pi | lam | app | letE | sigma | pair
  | letPair | ifE | lazyTy | lazyVal | force | borrow | tryAlt | eqTy | refl =>
    cases he

end HasType

end GlamKernel
