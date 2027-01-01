import GlamKernel.Sort
import GlamKernel.Typing

/-!
# Lean-Style `Prop` Quotients & Function Extensionality (`Phase T3`)

Formalizes the Phase T3 soundness and zero-cost erasure properties of `glam`'s
6 Quotient + FunExt builtins (`BuiltinId::{Quot, QuotMk, QuotLift, QuotInd, QuotSound, FunExt, FunExtZero}`):
1. **Stratified-sort safety**: `Quot` requires an unrestricted domain `Val(0, UNR)`;
   proves that substructural types (`LINEAR`, `UNIQUE`, `LINEAR_UNIQUE`) can NEVER be
   passed as `Quot`'s domain (`substructural_cannot_quotient`), preventing resource
   identification or duplication.
2. **Curried multi-argument lifting**: `QuotLift`'s codomain `Comp(0, UNR)` accepts both
   first-order unrestricted values (`Val(0, UNR) <: Comp(0, UNR)`) AND unrestricted
   second-class functions (`Comp(0, UNR) <: Comp(0, UNR)`), while still rejecting
   borrows and substructural codomains.
3. **O(1) head beta reduction**: `Quot.lift f h (Quot.mk r a) = f a` holds definitionally (`rfl`),
   matching `whnf_app` in `crates/glam-kernel/src/check.rs`.
4. **Zero-cost identity erasure adequacy**: erasing `Quot.mk r a ↦ a` and
   `Quot.lift f h q ↦ f q` produces identical observable outputs across equivalent
   representatives (`r a b → f a = f b`).
-/

namespace GlamKernel

namespace Quotient

/-- `Quot`'s domain sort is `Val(0, UNR)`: no substructural `Val(0, m)` is a subsort of it. -/
theorem substructural_cannot_quotient (m : ResourceMode) (hSub : m.isSubstructural = true) :
    GlamSort.sub (.val 0 m) (.val 0 .unr) = false := by
  cases m with
  | mk l u =>
    cases l <;> cases u <;>
      simp [ResourceMode.isSubstructural, ResourceMode.unr, GlamSort.sub, ResourceMode.sub] at hSub ⊢

/-- `QuotLift`'s codomain sort `Comp(0, UNR)` accepts any unrestricted `Val(0, UNR)` by subsorting. -/
theorem quotLift_accepts_unr_val :
    GlamSort.sub (.val 0 .unr) (.comp 0 .unr) = true := rfl

/-- `QuotLift`'s codomain sort `Comp(0, UNR)` accepts curried unrestricted functions `Comp(0, UNR)`. -/
theorem quotLift_accepts_unr_comp :
    GlamSort.sub (.comp 0 .unr) (.comp 0 .unr) = true := rfl

/-- `QuotLift`'s codomain sort `Comp(0, UNR)` rejects substructural `Val(0, m)` and `Comp(0, m)`. -/
theorem quotLift_rejects_substructural (m : ResourceMode) (hSub : m.isSubstructural = true) :
    GlamSort.sub (.val 0 m) (.comp 0 .unr) = false ∧
    GlamSort.sub (.comp 0 m) (.comp 0 .unr) = false := by
  cases m with
  | mk l u =>
    cases l <;> cases u <;>
      simp [ResourceMode.isSubstructural, ResourceMode.unr, GlamSort.sub, ResourceMode.sub] at hSub ⊢

/-- `QuotLift`'s codomain sort `Comp(0, UNR)` rejects second-class borrows (`Borrow 0`). -/
theorem quotLift_rejects_borrow :
    GlamSort.sub (.borrow 0) (.comp 0 .unr) = false := rfl

/-- Definitional `O(1)` head beta reduction matching `whnf_app` (`check.rs`):
    `Quot.lift f h (Quot.mk r a) ≡ f a`. -/
theorem quot_lift_beta {α : Type} {r : α → α → Prop} {β : Type}
    (f : α → β) (h : ∀ a b, r a b → f a = f b) (a : α) :
    Quot.lift f h (Quot.mk r a) = f a := rfl

/-- Propositional quotient soundness (`:quot.sound`). -/
theorem quot_sound {α : Type} {r : α → α → Prop} {a b : α} (h : r a b) :
    Quot.mk r a = Quot.mk r b :=
  Quot.sound h

/-- Quotient induction (`:quot.ind`). -/
theorem quot_ind {α : Type} {r : α → α → Prop} {P : Quot r → Prop}
    (h : ∀ a, P (Quot.mk r a)) (q : Quot r) : P q :=
  Quot.ind h q

/-- Function extensionality (`:funext` / `:funext.erased`). -/
theorem fun_ext {α : Type} {β : α → Type} {f g : (x : α) → β x}
    (h : ∀ x, f x = g x) : f = g :=
  funext h

/-- Zero-cost identity erasure adequacy for `glam-eval`:
    representing `Quot.mk r a` directly as raw `a` and evaluating `Quot.lift f h` as
    direct application `f a` agrees with semantic `Quot.lift f h (Quot.mk r a)` on
    every representative AND yields equal results on any two `r`-related representatives! -/
theorem quot_erasure_adequacy {α : Type} {r : α → α → Prop} {β : Type}
    (f : α → β) (h : ∀ a b, r a b → f a = f b) {a b : α} (hab : r a b) :
    f a = Quot.lift f h (Quot.mk r a) ∧
    Quot.lift f h (Quot.mk r a) = Quot.lift f h (Quot.mk r b) ∧
    f a = f b :=
  ⟨rfl, congrArg (Quot.lift f h) (Quot.sound hab), h a b hab⟩

/-- Curried binary quotient lifting via `Quot.lift` + `Quot.ind` + `funext`
    (the exact combinator pattern used for CRDT `merge_q : Quot A r → Quot A r → Quot A r`). -/
def quotLift2 {α : Type} {r : α → α → Prop} {β : Type}
    (f : α → α → β)
    (hL : ∀ a1 a2 b, r a1 a2 → f a1 b = f a2 b)
    (hR : ∀ a b1 b2, r b1 b2 → f a b1 = f a b2) :
    Quot r → Quot r → β :=
  Quot.lift
    (fun a => Quot.lift (f a) (hR a))
    (fun a1 a2 ha => funext (fun qb =>
      Quot.ind (β := fun q => Quot.lift (f a1) (hR a1) q = Quot.lift (f a2) (hR a2) q)
        (fun b => hL a1 a2 b ha) qb))

theorem quotLift2_beta {α : Type} {r : α → α → Prop} {β : Type}
    (f : α → α → β)
    (hL : ∀ a1 a2 b, r a1 a2 → f a1 b = f a2 b)
    (hR : ∀ a b1 b2, r b1 b2 → f a b1 = f a b2)
    (a b : α) :
    quotLift2 f hL hR (Quot.mk r a) (Quot.mk r b) = f a b := rfl

end Quotient

end GlamKernel
