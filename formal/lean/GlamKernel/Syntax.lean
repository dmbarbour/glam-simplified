import GlamKernel.Sort

/-!
# Core De Bruijn Syntax & Parallel Renaming / Substitution (Autosubst Laws)

Faithful de Bruijn AST for `glam-kernel`'s trimmed core calculus (post-A1/A2/A3a):
stratified sorts, QTT `Pi`/`Lam`/`App`/`Let`, dependent `Sigma`/`Pair`/`LetPair`,
`Unit`, `Bool`/`If`, `LazyTy`/`LazyVal`/`Force`, structural `BorrowTy`/`Borrow`,
speculative `TryAlt`, and propositional `Eq`/`Refl`.

Uses parallel renamings (`ren`) and parallel substitutions (`subst`) so all
de Bruijn shift/substitution composition laws hold with zero index-cutoff arithmetic.
-/

namespace GlamKernel

/-- Core de Bruijn term AST mirroring `glam_kernel::term::Term`. -/
inductive Term where
  | sort     (s : GlamSort)
  | var      (idx : Nat)
  | unitTy
  | unitVal
  | boolTy
  | boolVal  (b : Bool)
  | pi       (fnMode : ResourceMode) (mult : Usage) (paramTy : Term) (bodyTy : Term)
  | lam      (mult : Usage) (paramTy : Term) (body : Term)
  | app      (fn : Term) (arg : Term)
  | letE     (mult : Usage) (ty : Term) (val : Term) (body : Term)
  | sigma    (fstMult : Usage) (fstTy : Term) (sndTy : Term)
  | pair     (fstMult : Usage) (fst : Term) (snd : Term) (sigmaTy : Term)
  | letPair  (pair : Term) (body : Term)
  | ifE      (cond : Term) (thenBr : Term) (elseBr : Term)
  | lazyTy   (inner : Term)
  | lazyVal  (expr : Term)
  | force    (expr : Term)
  | borrowTy (inner : Term)
  | borrow   (target : Term) (obs : Term) (cont : Term)
  | tryAlt   (primary : Term) (fallback : Term)
  | eqTy     (ty : Term) (lhs : Term) (rhs : Term)
  | refl     (ty : Term) (val : Term)
  deriving DecidableEq, Repr, Inhabited

namespace Term

/-- Lift a variable renaming under one binder (`0 ↦ 0`, `i + 1 ↦ ρ i + 1`). -/
def liftRen (ρ : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => ρ i + 1

/-- Lift a variable renaming under two binders. -/
def liftRen2 (ρ : Nat → Nat) : Nat → Nat :=
  liftRen (liftRen ρ)

/-- Parallel variable renaming on `Term`. -/
def ren (ρ : Nat → Nat) : Term → Term
  | .sort s => .sort s
  | .var i => .var (ρ i)
  | .unitTy => .unitTy
  | .unitVal => .unitVal
  | .boolTy => .boolTy
  | .boolVal b => .boolVal b
  | .pi fm m A B => .pi fm m (ren ρ A) (ren (liftRen ρ) B)
  | .lam m A b => .lam m (ren ρ A) (ren (liftRen ρ) b)
  | .app f a => .app (ren ρ f) (ren ρ a)
  | .letE m A v b => .letE m (ren ρ A) (ren ρ v) (ren (liftRen ρ) b)
  | .sigma m A B => .sigma m (ren ρ A) (ren (liftRen ρ) B)
  | .pair m a b T => .pair m (ren ρ a) (ren ρ b) (ren ρ T)
  | .letPair p b => .letPair (ren ρ p) (ren (liftRen2 ρ) b)
  | .ifE c t e => .ifE (ren ρ c) (ren ρ t) (ren ρ e)
  | .lazyTy A => .lazyTy (ren ρ A)
  | .lazyVal e => .lazyVal (ren ρ e)
  | .force e => .force (ren ρ e)
  | .borrowTy A => .borrowTy (ren ρ A)
  | .borrow tgt obs cont =>
    .borrow (ren ρ tgt) (ren (liftRen ρ) obs) (ren (liftRen2 ρ) cont)
  | .tryAlt p fb => .tryAlt (ren ρ p) (ren ρ fb)
  | .eqTy T l r => .eqTy (ren ρ T) (ren ρ l) (ren ρ r)
  | .refl T v => .refl (ren ρ T) (ren ρ v)

/-- Shift all free variables up by `k`. -/
def shift (k : Nat) (t : Term) : Term :=
  ren (· + k) t

/-- Shift all free variables up by 1. -/
abbrev shift1 (t : Term) : Term := ren Nat.succ t

/-- Lift a parallel substitution under one binder (`0 ↦ var 0`, `i + 1 ↦ shift1 (σ i)`). -/
def liftSubst (σ : Nat → Term) : Nat → Term
  | 0 => .var 0
  | i + 1 => shift1 (σ i)

/-- Lift a parallel substitution under two binders. -/
def liftSubst2 (σ : Nat → Term) : Nat → Term :=
  liftSubst (liftSubst σ)

/-- Parallel substitution on `Term`. -/
def subst (σ : Nat → Term) : Term → Term
  | .sort s => .sort s
  | .var i => σ i
  | .unitTy => .unitTy
  | .unitVal => .unitVal
  | .boolTy => .boolTy
  | .boolVal b => .boolVal b
  | .pi fm m A B => .pi fm m (subst σ A) (subst (liftSubst σ) B)
  | .lam m A b => .lam m (subst σ A) (subst (liftSubst σ) b)
  | .app f a => .app (subst σ f) (subst σ a)
  | .letE m A v b => .letE m (subst σ A) (subst σ v) (subst (liftSubst σ) b)
  | .sigma m A B => .sigma m (subst σ A) (subst (liftSubst σ) B)
  | .pair m a b T => .pair m (subst σ a) (subst σ b) (subst σ T)
  | .letPair p b => .letPair (subst σ p) (subst (liftSubst2 σ) b)
  | .ifE c t e => .ifE (subst σ c) (subst σ t) (subst σ e)
  | .lazyTy A => .lazyTy (subst σ A)
  | .lazyVal e => .lazyVal (subst σ e)
  | .force e => .force (subst σ e)
  | .borrowTy A => .borrowTy (subst σ A)
  | .borrow tgt obs cont =>
    .borrow (subst σ tgt) (subst (liftSubst σ) obs) (subst (liftSubst2 σ) cont)
  | .tryAlt p fb => .tryAlt (subst σ p) (subst σ fb)
  | .eqTy T l r => .eqTy (subst σ T) (subst σ l) (subst σ r)
  | .refl T v => .refl (subst σ T) (subst σ v)

/-- Cons a term onto a substitution (`v .: σ`). -/
def scons (v : Term) (σ : Nat → Term) : Nat → Term
  | 0 => v
  | i + 1 => σ i

/-- Substitute `v` for de Bruijn `Var 0` and decrement remaining variables (`body[v/0]`). -/
def subst0 (v : Term) (body : Term) : Term :=
  subst (scons v Term.var) body

/-- Substitute `fst` for `Var 1` and `snd` for `Var 0` (matching `LetPair` / `subst_params_bounded`). -/
def subst2 (fst snd : Term) (body : Term) : Term :=
  subst (scons snd (scons fst Term.var)) body

-- Autosubst composition laws

theorem liftRen_ext {ρ1 ρ2 : Nat → Nat} (h : ∀ i, ρ1 i = ρ2 i) :
    ∀ i, liftRen ρ1 i = liftRen ρ2 i
  | 0 => rfl
  | i + 1 => congrArg Nat.succ (h i)

theorem liftRen2_ext {ρ1 ρ2 : Nat → Nat} (h : ∀ i, ρ1 i = ρ2 i) :
    ∀ i, liftRen2 ρ1 i = liftRen2 ρ2 i :=
  liftRen_ext (liftRen_ext h)

theorem ren_ext {ρ1 ρ2 : Nat → Nat} (h : ∀ i, ρ1 i = ρ2 i) :
    ∀ t, ren ρ1 t = ren ρ2 t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ => rfl
  | .var i => congrArg Term.var (h i)
  | .pi fm m A B => by simp [ren, ren_ext h A, ren_ext (liftRen_ext h) B]
  | .lam m A b => by simp [ren, ren_ext h A, ren_ext (liftRen_ext h) b]
  | .app f a => by simp [ren, ren_ext h f, ren_ext h a]
  | .letE m A v b => by simp [ren, ren_ext h A, ren_ext h v, ren_ext (liftRen_ext h) b]
  | .sigma m A B => by simp [ren, ren_ext h A, ren_ext (liftRen_ext h) B]
  | .pair m a b T => by simp [ren, ren_ext h a, ren_ext h b, ren_ext h T]
  | .letPair p b => by simp [ren, ren_ext h p, ren_ext (liftRen2_ext h) b]
  | .ifE c t e => by simp [ren, ren_ext h c, ren_ext h t, ren_ext h e]
  | .lazyTy A => by simp [ren, ren_ext h A]
  | .lazyVal e => by simp [ren, ren_ext h e]
  | .force e => by simp [ren, ren_ext h e]
  | .borrowTy A => by simp [ren, ren_ext h A]
  | .borrow tgt obs cont => by
    simp [ren, ren_ext h tgt, ren_ext (liftRen_ext h) obs, ren_ext (liftRen2_ext h) cont]
  | .tryAlt p fb => by simp [ren, ren_ext h p, ren_ext h fb]
  | .eqTy T l r => by simp [ren, ren_ext h T, ren_ext h l, ren_ext h r]
  | .refl T v => by simp [ren, ren_ext h T, ren_ext h v]

theorem liftRen_id : ∀ i, liftRen id i = id i
  | 0 => rfl
  | _ + 1 => rfl

theorem liftRen2_id (i : Nat) : liftRen2 id i = id i := by
  simp only [liftRen2]
  rw [liftRen_ext liftRen_id, liftRen_id]

theorem ren_id : ∀ t, ren id t = t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by simp only [ren]; rw [ren_id A, ren_ext liftRen_id B, ren_id B]
  | .lam _ A b => by simp only [ren]; rw [ren_id A, ren_ext liftRen_id b, ren_id b]
  | .app f a => by simp only [ren]; rw [ren_id f, ren_id a]
  | .letE _ A v b => by simp only [ren]; rw [ren_id A, ren_id v, ren_ext liftRen_id b, ren_id b]
  | .sigma _ A B => by simp only [ren]; rw [ren_id A, ren_ext liftRen_id B, ren_id B]
  | .pair _ a b T => by simp only [ren]; rw [ren_id a, ren_id b, ren_id T]
  | .letPair p b => by simp only [ren]; rw [ren_id p, ren_ext liftRen2_id b, ren_id b]
  | .ifE c t e => by simp only [ren]; rw [ren_id c, ren_id t, ren_id e]
  | .lazyTy A => by simp only [ren]; rw [ren_id A]
  | .lazyVal e => by simp only [ren]; rw [ren_id e]
  | .force e => by simp only [ren]; rw [ren_id e]
  | .borrowTy A => by simp only [ren]; rw [ren_id A]
  | .borrow tgt obs cont => by
    simp only [ren]
    rw [ren_id tgt, ren_ext liftRen_id obs, ren_id obs, ren_ext liftRen2_id cont, ren_id cont]
  | .tryAlt p fb => by simp only [ren]; rw [ren_id p, ren_id fb]
  | .eqTy T l r => by simp only [ren]; rw [ren_id T, ren_id l, ren_id r]
  | .refl T v => by simp only [ren]; rw [ren_id T, ren_id v]

theorem liftRen_comp (ρ1 ρ2 : Nat → Nat) :
    ∀ i, (liftRen ρ1 ∘ liftRen ρ2) i = liftRen (ρ1 ∘ ρ2) i
  | 0 => rfl
  | _ + 1 => rfl

theorem liftRen2_comp (ρ1 ρ2 : Nat → Nat) (i : Nat) :
    (liftRen2 ρ1 ∘ liftRen2 ρ2) i = liftRen2 (ρ1 ∘ ρ2) i :=
  (liftRen_comp (liftRen ρ1) (liftRen ρ2) i).trans
    (liftRen_ext (liftRen_comp ρ1 ρ2) i)

theorem ren_comp (ρ1 ρ2 : Nat → Nat) :
    ∀ t, ren ρ1 (ren ρ2 t) = ren (ρ1 ∘ ρ2) t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 A, ren_comp (liftRen ρ1) (liftRen ρ2) B, ren_ext (liftRen_comp ρ1 ρ2) B]
  | .lam _ A b => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 A, ren_comp (liftRen ρ1) (liftRen ρ2) b, ren_ext (liftRen_comp ρ1 ρ2) b]
  | .app f a => by simp only [ren]; rw [ren_comp ρ1 ρ2 f, ren_comp ρ1 ρ2 a]
  | .letE _ A v b => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 A, ren_comp ρ1 ρ2 v,
        ren_comp (liftRen ρ1) (liftRen ρ2) b, ren_ext (liftRen_comp ρ1 ρ2) b]
  | .sigma _ A B => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 A, ren_comp (liftRen ρ1) (liftRen ρ2) B, ren_ext (liftRen_comp ρ1 ρ2) B]
  | .pair _ a b T => by
    simp only [ren]; rw [ren_comp ρ1 ρ2 a, ren_comp ρ1 ρ2 b, ren_comp ρ1 ρ2 T]
  | .letPair p b => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 p, ren_comp (liftRen2 ρ1) (liftRen2 ρ2) b,
        ren_ext (liftRen2_comp ρ1 ρ2) b]
  | .ifE c t e => by
    simp only [ren]; rw [ren_comp ρ1 ρ2 c, ren_comp ρ1 ρ2 t, ren_comp ρ1 ρ2 e]
  | .lazyTy A => by simp only [ren]; rw [ren_comp ρ1 ρ2 A]
  | .lazyVal e => by simp only [ren]; rw [ren_comp ρ1 ρ2 e]
  | .force e => by simp only [ren]; rw [ren_comp ρ1 ρ2 e]
  | .borrowTy A => by simp only [ren]; rw [ren_comp ρ1 ρ2 A]
  | .borrow tgt obs cont => by
    simp only [ren]
    rw [ren_comp ρ1 ρ2 tgt,
        ren_comp (liftRen ρ1) (liftRen ρ2) obs, ren_ext (liftRen_comp ρ1 ρ2) obs,
        ren_comp (liftRen2 ρ1) (liftRen2 ρ2) cont, ren_ext (liftRen2_comp ρ1 ρ2) cont]
  | .tryAlt p fb => by simp only [ren]; rw [ren_comp ρ1 ρ2 p, ren_comp ρ1 ρ2 fb]
  | .eqTy T l r => by
    simp only [ren]; rw [ren_comp ρ1 ρ2 T, ren_comp ρ1 ρ2 l, ren_comp ρ1 ρ2 r]
  | .refl T v => by simp only [ren]; rw [ren_comp ρ1 ρ2 T, ren_comp ρ1 ρ2 v]

theorem liftSubst_ext {σ1 σ2 : Nat → Term} (h : ∀ i, σ1 i = σ2 i) :
    ∀ i, liftSubst σ1 i = liftSubst σ2 i
  | 0 => rfl
  | i + 1 => congrArg shift1 (h i)

theorem liftSubst2_ext {σ1 σ2 : Nat → Term} (h : ∀ i, σ1 i = σ2 i) :
    ∀ i, liftSubst2 σ1 i = liftSubst2 σ2 i :=
  liftSubst_ext (liftSubst_ext h)

theorem subst_ext {σ1 σ2 : Nat → Term} (h : ∀ i, σ1 i = σ2 i) :
    ∀ t, subst σ1 t = subst σ2 t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ => rfl
  | .var i => h i
  | .pi _ _ A B => by simp only [subst]; rw [subst_ext h A, subst_ext (liftSubst_ext h) B]
  | .lam _ A b => by simp only [subst]; rw [subst_ext h A, subst_ext (liftSubst_ext h) b]
  | .app f a => by simp only [subst]; rw [subst_ext h f, subst_ext h a]
  | .letE _ A v b => by
    simp only [subst]; rw [subst_ext h A, subst_ext h v, subst_ext (liftSubst_ext h) b]
  | .sigma _ A B => by simp only [subst]; rw [subst_ext h A, subst_ext (liftSubst_ext h) B]
  | .pair _ a b T => by simp only [subst]; rw [subst_ext h a, subst_ext h b, subst_ext h T]
  | .letPair p b => by simp only [subst]; rw [subst_ext h p, subst_ext (liftSubst2_ext h) b]
  | .ifE c t e => by simp only [subst]; rw [subst_ext h c, subst_ext h t, subst_ext h e]
  | .lazyTy A => by simp only [subst]; rw [subst_ext h A]
  | .lazyVal e => by simp only [subst]; rw [subst_ext h e]
  | .force e => by simp only [subst]; rw [subst_ext h e]
  | .borrowTy A => by simp only [subst]; rw [subst_ext h A]
  | .borrow tgt obs cont => by
    simp only [subst]
    rw [subst_ext h tgt, subst_ext (liftSubst_ext h) obs, subst_ext (liftSubst2_ext h) cont]
  | .tryAlt p fb => by simp only [subst]; rw [subst_ext h p, subst_ext h fb]
  | .eqTy T l r => by simp only [subst]; rw [subst_ext h T, subst_ext h l, subst_ext h r]
  | .refl T v => by simp only [subst]; rw [subst_ext h T, subst_ext h v]

theorem liftSubst_var : ∀ i, liftSubst Term.var i = Term.var i
  | 0 => rfl
  | _ + 1 => rfl

theorem liftSubst2_var (i : Nat) : liftSubst2 Term.var i = Term.var i := by
  simp only [liftSubst2]
  rw [liftSubst_ext liftSubst_var, liftSubst_var]

theorem subst_var : ∀ t, subst Term.var t = t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by simp only [subst]; rw [subst_var A, subst_ext liftSubst_var B, subst_var B]
  | .lam _ A b => by simp only [subst]; rw [subst_var A, subst_ext liftSubst_var b, subst_var b]
  | .app f a => by simp only [subst]; rw [subst_var f, subst_var a]
  | .letE _ A v b => by
    simp only [subst]; rw [subst_var A, subst_var v, subst_ext liftSubst_var b, subst_var b]
  | .sigma _ A B => by simp only [subst]; rw [subst_var A, subst_ext liftSubst_var B, subst_var B]
  | .pair _ a b T => by simp only [subst]; rw [subst_var a, subst_var b, subst_var T]
  | .letPair p b => by
    simp only [subst]; rw [subst_var p, subst_ext liftSubst2_var b, subst_var b]
  | .ifE c t e => by simp only [subst]; rw [subst_var c, subst_var t, subst_var e]
  | .lazyTy A => by simp only [subst]; rw [subst_var A]
  | .lazyVal e => by simp only [subst]; rw [subst_var e]
  | .force e => by simp only [subst]; rw [subst_var e]
  | .borrowTy A => by simp only [subst]; rw [subst_var A]
  | .borrow tgt obs cont => by
    simp only [subst]
    rw [subst_var tgt, subst_ext liftSubst_var obs, subst_var obs,
        subst_ext liftSubst2_var cont, subst_var cont]
  | .tryAlt p fb => by simp only [subst]; rw [subst_var p, subst_var fb]
  | .eqTy T l r => by simp only [subst]; rw [subst_var T, subst_var l, subst_var r]
  | .refl T v => by simp only [subst]; rw [subst_var T, subst_var v]

theorem liftSubst_ren (σ : Nat → Term) (ρ : Nat → Nat) :
    ∀ i, (liftSubst σ ∘ liftRen ρ) i = liftSubst (σ ∘ ρ) i
  | 0 => rfl
  | _ + 1 => rfl

theorem liftSubst2_ren (σ : Nat → Term) (ρ : Nat → Nat) (i : Nat) :
    (liftSubst2 σ ∘ liftRen2 ρ) i = liftSubst2 (σ ∘ ρ) i :=
  (liftSubst_ren (liftSubst σ) (liftRen ρ) i).trans
    (liftSubst_ext (liftSubst_ren σ ρ) i)

theorem subst_ren (σ : Nat → Term) (ρ : Nat → Nat) :
    ∀ t, subst σ (ren ρ t) = subst (σ ∘ ρ) t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by
    simp only [ren, subst]
    rw [subst_ren σ ρ A, subst_ren (liftSubst σ) (liftRen ρ) B,
        subst_ext (liftSubst_ren σ ρ) B]
  | .lam _ A b => by
    simp only [ren, subst]
    rw [subst_ren σ ρ A, subst_ren (liftSubst σ) (liftRen ρ) b,
        subst_ext (liftSubst_ren σ ρ) b]
  | .app f a => by simp only [ren, subst]; rw [subst_ren σ ρ f, subst_ren σ ρ a]
  | .letE _ A v b => by
    simp only [ren, subst]
    rw [subst_ren σ ρ A, subst_ren σ ρ v,
        subst_ren (liftSubst σ) (liftRen ρ) b, subst_ext (liftSubst_ren σ ρ) b]
  | .sigma _ A B => by
    simp only [ren, subst]
    rw [subst_ren σ ρ A, subst_ren (liftSubst σ) (liftRen ρ) B,
        subst_ext (liftSubst_ren σ ρ) B]
  | .pair _ a b T => by
    simp only [ren, subst]; rw [subst_ren σ ρ a, subst_ren σ ρ b, subst_ren σ ρ T]
  | .letPair p b => by
    simp only [ren, subst]
    rw [subst_ren σ ρ p, subst_ren (liftSubst2 σ) (liftRen2 ρ) b,
        subst_ext (liftSubst2_ren σ ρ) b]
  | .ifE c t e => by
    simp only [ren, subst]; rw [subst_ren σ ρ c, subst_ren σ ρ t, subst_ren σ ρ e]
  | .lazyTy A => by simp only [ren, subst]; rw [subst_ren σ ρ A]
  | .lazyVal e => by simp only [ren, subst]; rw [subst_ren σ ρ e]
  | .force e => by simp only [ren, subst]; rw [subst_ren σ ρ e]
  | .borrowTy A => by simp only [ren, subst]; rw [subst_ren σ ρ A]
  | .borrow tgt obs cont => by
    simp only [ren, subst]
    rw [subst_ren σ ρ tgt,
        subst_ren (liftSubst σ) (liftRen ρ) obs, subst_ext (liftSubst_ren σ ρ) obs,
        subst_ren (liftSubst2 σ) (liftRen2 ρ) cont, subst_ext (liftSubst2_ren σ ρ) cont]
  | .tryAlt p fb => by simp only [ren, subst]; rw [subst_ren σ ρ p, subst_ren σ ρ fb]
  | .eqTy T l r => by
    simp only [ren, subst]; rw [subst_ren σ ρ T, subst_ren σ ρ l, subst_ren σ ρ r]
  | .refl T v => by simp only [ren, subst]; rw [subst_ren σ ρ T, subst_ren σ ρ v]

theorem ren_liftSubst (ρ : Nat → Nat) (σ : Nat → Term) :
    ∀ i, ren (liftRen ρ) (liftSubst σ i) = liftSubst (fun j => ren ρ (σ j)) i
  | 0 => rfl
  | i + 1 => by
    simp only [liftSubst, shift1, ren_comp]
    rfl

theorem ren_liftSubst2 (ρ : Nat → Nat) (σ : Nat → Term) (i : Nat) :
    ren (liftRen2 ρ) (liftSubst2 σ i) = liftSubst2 (fun j => ren ρ (σ j)) i :=
  (ren_liftSubst (liftRen ρ) (liftSubst σ) i).trans
    (liftSubst_ext (ren_liftSubst ρ σ) i)

theorem ren_subst (ρ : Nat → Nat) (σ : Nat → Term) :
    ∀ t, ren ρ (subst σ t) = subst (fun i => ren ρ (σ i)) t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by
    simp only [ren, subst]
    rw [ren_subst ρ σ A, ren_subst (liftRen ρ) (liftSubst σ) B,
        subst_ext (ren_liftSubst ρ σ) B]
  | .lam _ A b => by
    simp only [ren, subst]
    rw [ren_subst ρ σ A, ren_subst (liftRen ρ) (liftSubst σ) b,
        subst_ext (ren_liftSubst ρ σ) b]
  | .app f a => by simp only [ren, subst]; rw [ren_subst ρ σ f, ren_subst ρ σ a]
  | .letE _ A v b => by
    simp only [ren, subst]
    rw [ren_subst ρ σ A, ren_subst ρ σ v,
        ren_subst (liftRen ρ) (liftSubst σ) b, subst_ext (ren_liftSubst ρ σ) b]
  | .sigma _ A B => by
    simp only [ren, subst]
    rw [ren_subst ρ σ A, ren_subst (liftRen ρ) (liftSubst σ) B,
        subst_ext (ren_liftSubst ρ σ) B]
  | .pair _ a b T => by
    simp only [ren, subst]; rw [ren_subst ρ σ a, ren_subst ρ σ b, ren_subst ρ σ T]
  | .letPair p b => by
    simp only [ren, subst]
    rw [ren_subst ρ σ p, ren_subst (liftRen2 ρ) (liftSubst2 σ) b,
        subst_ext (ren_liftSubst2 ρ σ) b]
  | .ifE c t e => by
    simp only [ren, subst]; rw [ren_subst ρ σ c, ren_subst ρ σ t, ren_subst ρ σ e]
  | .lazyTy A => by simp only [ren, subst]; rw [ren_subst ρ σ A]
  | .lazyVal e => by simp only [ren, subst]; rw [ren_subst ρ σ e]
  | .force e => by simp only [ren, subst]; rw [ren_subst ρ σ e]
  | .borrowTy A => by simp only [ren, subst]; rw [ren_subst ρ σ A]
  | .borrow tgt obs cont => by
    simp only [ren, subst]
    rw [ren_subst ρ σ tgt,
        ren_subst (liftRen ρ) (liftSubst σ) obs, subst_ext (ren_liftSubst ρ σ) obs,
        ren_subst (liftRen2 ρ) (liftSubst2 σ) cont, subst_ext (ren_liftSubst2 ρ σ) cont]
  | .tryAlt p fb => by simp only [ren, subst]; rw [ren_subst ρ σ p, ren_subst ρ σ fb]
  | .eqTy T l r => by
    simp only [ren, subst]; rw [ren_subst ρ σ T, ren_subst ρ σ l, ren_subst ρ σ r]
  | .refl T v => by simp only [ren, subst]; rw [ren_subst ρ σ T, ren_subst ρ σ v]

theorem liftSubst_comp (σ1 σ2 : Nat → Term) :
    ∀ i, subst (liftSubst σ1) (liftSubst σ2 i) = liftSubst (fun j => subst σ1 (σ2 j)) i
  | 0 => rfl
  | i + 1 => by
    simp only [liftSubst, shift1, subst_ren, ren_subst]
    rfl

theorem liftSubst2_comp (σ1 σ2 : Nat → Term) (i : Nat) :
    subst (liftSubst2 σ1) (liftSubst2 σ2 i) = liftSubst2 (fun j => subst σ1 (σ2 j)) i :=
  (liftSubst_comp (liftSubst σ1) (liftSubst σ2) i).trans
    (liftSubst_ext (liftSubst_comp σ1 σ2) i)

theorem subst_comp (σ1 σ2 : Nat → Term) :
    ∀ t, subst σ1 (subst σ2 t) = subst (fun i => subst σ1 (σ2 i)) t
  | .sort _ | .unitTy | .unitVal | .boolTy | .boolVal _ | .var _ => rfl
  | .pi _ _ A B => by
    simp only [subst]
    rw [subst_comp σ1 σ2 A, subst_comp (liftSubst σ1) (liftSubst σ2) B,
        subst_ext (liftSubst_comp σ1 σ2) B]
  | .lam _ A b => by
    simp only [subst]
    rw [subst_comp σ1 σ2 A, subst_comp (liftSubst σ1) (liftSubst σ2) b,
        subst_ext (liftSubst_comp σ1 σ2) b]
  | .app f a => by simp only [subst]; rw [subst_comp σ1 σ2 f, subst_comp σ1 σ2 a]
  | .letE _ A v b => by
    simp only [subst]
    rw [subst_comp σ1 σ2 A, subst_comp σ1 σ2 v,
        subst_comp (liftSubst σ1) (liftSubst σ2) b, subst_ext (liftSubst_comp σ1 σ2) b]
  | .sigma _ A B => by
    simp only [subst]
    rw [subst_comp σ1 σ2 A, subst_comp (liftSubst σ1) (liftSubst σ2) B,
        subst_ext (liftSubst_comp σ1 σ2) B]
  | .pair _ a b T => by
    simp only [subst]; rw [subst_comp σ1 σ2 a, subst_comp σ1 σ2 b, subst_comp σ1 σ2 T]
  | .letPair p b => by
    simp only [subst]
    rw [subst_comp σ1 σ2 p, subst_comp (liftSubst2 σ1) (liftSubst2 σ2) b,
        subst_ext (liftSubst2_comp σ1 σ2) b]
  | .ifE c t e => by
    simp only [subst]; rw [subst_comp σ1 σ2 c, subst_comp σ1 σ2 t, subst_comp σ1 σ2 e]
  | .lazyTy A => by simp only [subst]; rw [subst_comp σ1 σ2 A]
  | .lazyVal e => by simp only [subst]; rw [subst_comp σ1 σ2 e]
  | .force e => by simp only [subst]; rw [subst_comp σ1 σ2 e]
  | .borrowTy A => by simp only [subst]; rw [subst_comp σ1 σ2 A]
  | .borrow tgt obs cont => by
    simp only [subst]
    rw [subst_comp σ1 σ2 tgt,
        subst_comp (liftSubst σ1) (liftSubst σ2) obs, subst_ext (liftSubst_comp σ1 σ2) obs,
        subst_comp (liftSubst2 σ1) (liftSubst2 σ2) cont,
        subst_ext (liftSubst2_comp σ1 σ2) cont]
  | .tryAlt p fb => by simp only [subst]; rw [subst_comp σ1 σ2 p, subst_comp σ1 σ2 fb]
  | .eqTy T l r => by
    simp only [subst]; rw [subst_comp σ1 σ2 T, subst_comp σ1 σ2 l, subst_comp σ1 σ2 r]
  | .refl T v => by simp only [subst]; rw [subst_comp σ1 σ2 T, subst_comp σ1 σ2 v]

-- Derived single/double substitution & shifting corollaries (2 lines each!)

theorem ren_as_subst (ρ : Nat → Nat) (t : Term) :
    ren ρ t = subst (fun i => .var (ρ i)) t := by
  rw [← subst_var (ren ρ t), subst_ren]
  rfl

theorem subst0_shift1 (v t : Term) : subst0 v (shift1 t) = t := by
  simp only [subst0, shift1, subst_ren]
  exact subst_var t

theorem subst2_shift2 (a b t : Term) : subst2 a b (shift 2 t) = t := by
  simp only [subst2, shift, subst_ren]
  exact subst_var t

theorem subst_subst0 (σ : Nat → Term) (v t : Term) :
    subst σ (subst0 v t) = subst0 (subst σ v) (subst (liftSubst σ) t) := by
  simp only [subst0, subst_comp]
  apply subst_ext
  intro i
  cases i with
  | zero => rfl
  | succ j =>
    simp only [scons, liftSubst, shift1, subst_ren]
    exact (subst_var (σ j)).symm

theorem ren_subst0 (ρ : Nat → Nat) (v t : Term) :
    ren ρ (subst0 v t) = subst0 (ren ρ v) (ren (liftRen ρ) t) := by
  simp only [subst0, ren_subst, subst_ren]
  apply subst_ext
  intro i
  cases i <;> rfl

theorem subst_subst2 (σ : Nat → Term) (a b t : Term) :
    subst σ (subst2 a b t) = subst2 (subst σ a) (subst σ b) (subst (liftSubst2 σ) t) := by
  simp only [subst2, subst_comp]
  apply subst_ext
  intro i
  cases i with
  | zero => rfl
  | succ j =>
    cases j with
    | zero => rfl
    | succ k =>
      simp only [scons, liftSubst2, liftSubst, shift1, subst_ren]
      exact (subst_var (σ k)).symm

theorem ren_subst2 (ρ : Nat → Nat) (a b t : Term) :
    ren ρ (subst2 a b t) = subst2 (ren ρ a) (ren ρ b) (ren (liftRen2 ρ) t) := by
  simp only [subst2, ren_subst, subst_ren]
  apply subst_ext
  intro i
  cases i with
  | zero => rfl
  | succ j =>
    cases j with
    | zero => rfl
    | succ _ => rfl

theorem subst2_eq_subst0_subst0 (a b t : Term) :
    subst2 a b t = subst0 a (subst0 (shift1 b) t) := by
  simp only [subst2, subst0, subst_comp]
  apply subst_ext
  intro i
  cases i with
  | zero => exact (subst0_shift1 a b).symm
  | succ j =>
    cases j with
    | zero => rfl
    | succ _ => rfl

theorem shift_zero (t : Term) : shift 0 t = t := by
  simp only [shift]
  exact ren_id t

theorem shift_add (k1 k2 : Nat) (t : Term) :
    shift k1 (shift k2 t) = shift (k2 + k1) t := by
  simp only [shift, ren_comp]
  apply ren_ext
  intro i
  simp [Nat.add_assoc]

theorem shift1_eq_shift (t : Term) : shift1 t = shift 1 t := rfl

end Term

end GlamKernel
