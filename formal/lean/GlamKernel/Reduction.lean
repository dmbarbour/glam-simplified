import GlamKernel.Syntax

/-!
# Operational Reduction, Church-Rosser Confluence, Conversion, & Stratified Subtyping

Formalizes `glam-kernel`'s reduction semantics and stratified subtyping:
- Small-step reduction `Step` (all 8 core β/ζ/letPair/if/force/tryAlt redexes + congruences)
- Multi-step reduction `Steps`
- Takahashi parallel reduction `ParStep` + complete development `dev`
- Machine-checked **Church-Rosser Confluence** (`steps_confluent`)
- Definitional conversion `Conv` (equivalence relation + head-constructor injectivity + disjointness)
- Stratified subtyping `SubTy` (`Sort` subsorting + contravariant/covariant `Pi` + `Conv`):
  reflexivity, **transitivity** (`SubTy.trans`), closure under renaming/substitution,
  and exact inversion lemmas for every type former.
-/

namespace GlamKernel

open Term

/-- Small-step operational / type-level reduction mirroring `whnf_cow` in `check.rs`. -/
inductive Step : Term → Term → Prop where
  -- Head redexes
  | beta (m : Usage) (A b v : Term) :
      Step (.app (.lam m A b) v) (subst0 v b)
  | zeta (m : Usage) (A v b : Term) :
      Step (.letE m A v b) (subst0 v b)
  | letPairBeta (m : Usage) (a b T body : Term) :
      Step (.letPair (.pair m a b T) body) (subst2 a b body)
  | ifTrue (t e : Term) :
      Step (.ifE (.boolVal true) t e) t
  | ifFalse (t e : Term) :
      Step (.ifE (.boolVal false) t e) e
  | forceLazy (e : Term) :
      Step (.force (.lazyVal e)) e
  | tryAltTrue (m : Usage) (s T fb : Term) :
      Step (.tryAlt (.pair m (.boolVal true) s T) fb) (.pair m (.boolVal true) s T)
  | tryAltFalse (m : Usage) (s T fb : Term) :
      Step (.tryAlt (.pair m (.boolVal false) s T) fb) fb
  -- Congruence rules
  | piParam {fm m A A' B} : Step A A' → Step (.pi fm m A B) (.pi fm m A' B)
  | piBody {fm m A B B'} : Step B B' → Step (.pi fm m A B) (.pi fm m A B')
  | lamParam {m A A' b} : Step A A' → Step (.lam m A b) (.lam m A' b)
  | lamBody {m A b b'} : Step b b' → Step (.lam m A b) (.lam m A b')
  | appFun {f f' a} : Step f f' → Step (.app f a) (.app f' a)
  | appArg {f a a'} : Step a a' → Step (.app f a) (.app f a')
  | letTy {m A A' v b} : Step A A' → Step (.letE m A v b) (.letE m A' v b)
  | letVal {m A v v' b} : Step v v' → Step (.letE m A v b) (.letE m A v' b)
  | letBody {m A v b b'} : Step b b' → Step (.letE m A v b) (.letE m A v b')
  | sigmaFst {m A A' B} : Step A A' → Step (.sigma m A B) (.sigma m A' B)
  | sigmaSnd {m A B B'} : Step B B' → Step (.sigma m A B) (.sigma m A B')
  | pairFst {m a a' b T} : Step a a' → Step (.pair m a b T) (.pair m a' b T)
  | pairSnd {m a b b' T} : Step b b' → Step (.pair m a b T) (.pair m a b' T)
  | pairTy {m a b T T'} : Step T T' → Step (.pair m a b T) (.pair m a b T')
  | letPairScrut {p p' b} : Step p p' → Step (.letPair p b) (.letPair p' b)
  | letPairBody {p b b'} : Step b b' → Step (.letPair p b) (.letPair p b')
  | ifCond {c c' t e} : Step c c' → Step (.ifE c t e) (.ifE c' t e)
  | ifThen {c t t' e} : Step t t' → Step (.ifE c t e) (.ifE c t' e)
  | ifElse {c t e e'} : Step e e' → Step (.ifE c t e) (.ifE c t e')
  | lazyTyInner {A A'} : Step A A' → Step (.lazyTy A) (.lazyTy A')
  | lazyValInner {e e'} : Step e e' → Step (.lazyVal e) (.lazyVal e')
  | forceInner {e e'} : Step e e' → Step (.force e) (.force e')
  | borrowTyInner {A A'} : Step A A' → Step (.borrowTy A) (.borrowTy A')
  | borrowTarget {t t' o c} : Step t t' → Step (.borrow t o c) (.borrow t' o c)
  | borrowObs {t o o' c} : Step o o' → Step (.borrow t o c) (.borrow t o' c)
  | borrowCont {t o c c'} : Step c c' → Step (.borrow t o c) (.borrow t o c')
  | tryAltPrimary {p p' fb} : Step p p' → Step (.tryAlt p fb) (.tryAlt p' fb)
  | tryAltFallback {p fb fb'} : Step fb fb' → Step (.tryAlt p fb) (.tryAlt p fb')
  | eqTyType {T T' l r} : Step T T' → Step (.eqTy T l r) (.eqTy T' l r)
  | eqTyLhs {T l l' r} : Step l l' → Step (.eqTy T l r) (.eqTy T l' r)
  | eqTyRhs {T l r r'} : Step r r' → Step (.eqTy T l r) (.eqTy T l r')
  | reflType {T T' v} : Step T T' → Step (.refl T v) (.refl T' v)
  | reflVal {T v v'} : Step v v' → Step (.refl T v) (.refl T v')

/-- Reflexive-transitive closure of `Step`. -/
inductive Steps : Term → Term → Prop where
  | refl (t : Term) : Steps t t
  | tail {a b c : Term} : Steps a b → Step b c → Steps a c

namespace Steps

theorem single {a b : Term} (h : Step a b) : Steps a b :=
  .tail (.refl a) h

theorem trans {a b c : Term} (h1 : Steps a b) (h2 : Steps b c) : Steps a c := by
  induction h2 with
  | refl => exact h1
  | tail _ hstep ih => exact .tail ih hstep

theorem head {a b c : Term} (h1 : Step a b) (h2 : Steps b c) : Steps a c :=
  trans (single h1) h2

-- Congruence combinators for `Steps`

theorem pi {fm m A A' B B'} (hA : Steps A A') (hB : Steps B B') :
    Steps (.pi fm m A B) (.pi fm m A' B') := by
  have h1 : Steps (.pi fm m A B) (.pi fm m A' B) := by
    induction hA with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.piParam hs)
  have h2 : Steps (.pi fm m A' B) (.pi fm m A' B') := by
    induction hB with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.piBody hs)
  exact trans h1 h2

theorem lam {m A A' b b'} (hA : Steps A A') (hb : Steps b b') :
    Steps (.lam m A b) (.lam m A' b') := by
  have h1 : Steps (.lam m A b) (.lam m A' b) := by
    induction hA with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.lamParam hs)
  have h2 : Steps (.lam m A' b) (.lam m A' b') := by
    induction hb with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.lamBody hs)
  exact trans h1 h2

theorem app {f f' a a'} (hf : Steps f f') (ha : Steps a a') :
    Steps (.app f a) (.app f' a') := by
  have h1 : Steps (.app f a) (.app f' a) := by
    induction hf with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.appFun hs)
  have h2 : Steps (.app f' a) (.app f' a') := by
    induction ha with
    | refl => exact .refl _
    | tail _ hs ih => exact .tail ih (.appArg hs)
  exact trans h1 h2

theorem letE {m A A' v v' b b'} (hA : Steps A A') (hv : Steps v v') (hb : Steps b b') :
    Steps (.letE m A v b) (.letE m A' v' b') := by
  have h1 : Steps (.letE m A v b) (.letE m A' v b) := by
    induction hA with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.letTy hs)
  have h2 : Steps (.letE m A' v b) (.letE m A' v' b) := by
    induction hv with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.letVal hs)
  have h3 : Steps (.letE m A' v' b) (.letE m A' v' b') := by
    induction hb with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.letBody hs)
  exact trans (trans h1 h2) h3

theorem sigma {m A A' B B'} (hA : Steps A A') (hB : Steps B B') :
    Steps (.sigma m A B) (.sigma m A' B') := by
  have h1 : Steps (.sigma m A B) (.sigma m A' B) := by
    induction hA with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.sigmaFst hs)
  have h2 : Steps (.sigma m A' B) (.sigma m A' B') := by
    induction hB with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.sigmaSnd hs)
  exact trans h1 h2

theorem pair {m a a' b b' T T'} (ha : Steps a a') (hb : Steps b b') (hT : Steps T T') :
    Steps (.pair m a b T) (.pair m a' b' T') := by
  have h1 : Steps (.pair m a b T) (.pair m a' b T) := by
    induction ha with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.pairFst hs)
  have h2 : Steps (.pair m a' b T) (.pair m a' b' T) := by
    induction hb with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.pairSnd hs)
  have h3 : Steps (.pair m a' b' T) (.pair m a' b' T') := by
    induction hT with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.pairTy hs)
  exact trans (trans h1 h2) h3

theorem letPair {p p' b b'} (hp : Steps p p') (hb : Steps b b') :
    Steps (.letPair p b) (.letPair p' b') := by
  have h1 : Steps (.letPair p b) (.letPair p' b) := by
    induction hp with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.letPairScrut hs)
  have h2 : Steps (.letPair p' b) (.letPair p' b') := by
    induction hb with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.letPairBody hs)
  exact trans h1 h2

theorem ifE {c c' t t' e e'} (hc : Steps c c') (ht : Steps t t') (he : Steps e e') :
    Steps (.ifE c t e) (.ifE c' t' e') := by
  have h1 : Steps (.ifE c t e) (.ifE c' t e) := by
    induction hc with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.ifCond hs)
  have h2 : Steps (.ifE c' t e) (.ifE c' t' e) := by
    induction ht with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.ifThen hs)
  have h3 : Steps (.ifE c' t' e) (.ifE c' t' e') := by
    induction he with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.ifElse hs)
  exact trans (trans h1 h2) h3

theorem lazyTy {A A'} (h : Steps A A') : Steps (.lazyTy A) (.lazyTy A') := by
  induction h with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.lazyTyInner hs)

theorem lazyVal {e e'} (h : Steps e e') : Steps (.lazyVal e) (.lazyVal e') := by
  induction h with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.lazyValInner hs)

theorem force {e e'} (h : Steps e e') : Steps (.force e) (.force e') := by
  induction h with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.forceInner hs)

theorem borrowTy {A A'} (h : Steps A A') : Steps (.borrowTy A) (.borrowTy A') := by
  induction h with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.borrowTyInner hs)

theorem borrow {t t' o o' c c'} (ht : Steps t t') (ho : Steps o o') (hc : Steps c c') :
    Steps (.borrow t o c) (.borrow t' o' c') := by
  have h1 : Steps (.borrow t o c) (.borrow t' o c) := by
    induction ht with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.borrowTarget hs)
  have h2 : Steps (.borrow t' o c) (.borrow t' o' c) := by
    induction ho with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.borrowObs hs)
  have h3 : Steps (.borrow t' o' c) (.borrow t' o' c') := by
    induction hc with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.borrowCont hs)
  exact trans (trans h1 h2) h3

theorem tryAlt {p p' fb fb'} (hp : Steps p p') (hfb : Steps fb fb') :
    Steps (.tryAlt p fb) (.tryAlt p' fb') := by
  have h1 : Steps (.tryAlt p fb) (.tryAlt p' fb) := by
    induction hp with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.tryAltPrimary hs)
  have h2 : Steps (.tryAlt p' fb) (.tryAlt p' fb') := by
    induction hfb with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.tryAltFallback hs)
  exact trans h1 h2

theorem eqTy {T T' l l' r r'} (hT : Steps T T') (hl : Steps l l') (hr : Steps r r') :
    Steps (.eqTy T l r) (.eqTy T' l' r') := by
  have h1 : Steps (.eqTy T l r) (.eqTy T' l r) := by
    induction hT with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.eqTyType hs)
  have h2 : Steps (.eqTy T' l r) (.eqTy T' l' r) := by
    induction hl with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.eqTyLhs hs)
  have h3 : Steps (.eqTy T' l' r) (.eqTy T' l' r') := by
    induction hr with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.eqTyRhs hs)
  exact trans (trans h1 h2) h3

theorem reflE {T T' v v'} (hT : Steps T T') (hv : Steps v v') :
    Steps (.refl T v) (.refl T' v') := by
  have h1 : Steps (.refl T v) (.refl T' v) := by
    induction hT with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.reflType hs)
  have h2 : Steps (.refl T' v) (.refl T' v') := by
    induction hv with | refl => exact .refl _ | tail _ hs ih => exact .tail ih (.reflVal hs)
  exact trans h1 h2

end Steps

/-- Takahashi parallel reduction `t ▷ t'`. -/
inductive ParStep : Term → Term → Prop where
  | sort (s) : ParStep (.sort s) (.sort s)
  | var (i) : ParStep (.var i) (.var i)
  | unitTy : ParStep .unitTy .unitTy
  | unitVal : ParStep .unitVal .unitVal
  | boolTy : ParStep .boolTy .boolTy
  | boolVal (b) : ParStep (.boolVal b) (.boolVal b)
  | pi {fm m A A' B B'} : ParStep A A' → ParStep B B' → ParStep (.pi fm m A B) (.pi fm m A' B')
  | lam {m A A' b b'} : ParStep A A' → ParStep b b' → ParStep (.lam m A b) (.lam m A' b')
  | app {f f' a a'} : ParStep f f' → ParStep a a' → ParStep (.app f a) (.app f' a')
  | letE {m A A' v v' b b'} :
      ParStep A A' → ParStep v v' → ParStep b b' → ParStep (.letE m A v b) (.letE m A' v' b')
  | sigma {m A A' B B'} : ParStep A A' → ParStep B B' → ParStep (.sigma m A B) (.sigma m A' B')
  | pair {m a a' b b' T T'} :
      ParStep a a' → ParStep b b' → ParStep T T' → ParStep (.pair m a b T) (.pair m a' b' T')
  | letPair {p p' b b'} : ParStep p p' → ParStep b b' → ParStep (.letPair p b) (.letPair p' b')
  | ifE {c c' t t' e e'} :
      ParStep c c' → ParStep t t' → ParStep e e' → ParStep (.ifE c t e) (.ifE c' t' e')
  | lazyTy {A A'} : ParStep A A' → ParStep (.lazyTy A) (.lazyTy A')
  | lazyVal {e e'} : ParStep e e' → ParStep (.lazyVal e) (.lazyVal e')
  | force {e e'} : ParStep e e' → ParStep (.force e) (.force e')
  | borrowTy {A A'} : ParStep A A' → ParStep (.borrowTy A) (.borrowTy A')
  | borrow {t t' o o' c c'} :
      ParStep t t' → ParStep o o' → ParStep c c' → ParStep (.borrow t o c) (.borrow t' o' c')
  | tryAlt {p p' fb fb'} : ParStep p p' → ParStep fb fb' → ParStep (.tryAlt p fb) (.tryAlt p' fb')
  | eqTy {T T' l l' r r'} :
      ParStep T T' → ParStep l l' → ParStep r r' → ParStep (.eqTy T l r) (.eqTy T' l' r')
  | reflE {T T' v v'} : ParStep T T' → ParStep v v' → ParStep (.refl T v) (.refl T' v')
  -- Parallel redex contractions
  | beta {m A b b' v v'} :
      ParStep b b' → ParStep v v' → ParStep (.app (.lam m A b) v) (subst0 v' b')
  | zeta {m A v v' b b'} :
      ParStep v v' → ParStep b b' → ParStep (.letE m A v b) (subst0 v' b')
  | letPairBeta {m a a' b b' T body body'} :
      ParStep a a' → ParStep b b' → ParStep body body' →
      ParStep (.letPair (.pair m a b T) body) (subst2 a' b' body')
  | ifTrue {t t' e} : ParStep t t' → ParStep (.ifE (.boolVal true) t e) t'
  | ifFalse {t e e'} : ParStep e e' → ParStep (.ifE (.boolVal false) t e) e'
  | forceLazy {e e'} : ParStep e e' → ParStep (.force (.lazyVal e)) e'
  | tryAltTrue {m s s' T T' fb} :
      ParStep s s' → ParStep T T' →
      ParStep (.tryAlt (.pair m (.boolVal true) s T) fb) (.pair m (.boolVal true) s' T')
  | tryAltFalse {m s T fb fb'} :
      ParStep fb fb' → ParStep (.tryAlt (.pair m (.boolVal false) s T) fb) fb'

namespace ParStep

theorem refl : ∀ t, ParStep t t
  | .sort s => .sort s
  | .var i => .var i
  | .unitTy => .unitTy
  | .unitVal => .unitVal
  | .boolTy => .boolTy
  | .boolVal b => .boolVal b
  | .pi _ _ A B => .pi (refl A) (refl B)
  | .lam _ A b => .lam (refl A) (refl b)
  | .app f a => .app (refl f) (refl a)
  | .letE _ A v b => .letE (refl A) (refl v) (refl b)
  | .sigma _ A B => .sigma (refl A) (refl B)
  | .pair _ a b T => .pair (refl a) (refl b) (refl T)
  | .letPair p b => .letPair (refl p) (refl b)
  | .ifE c t e => .ifE (refl c) (refl t) (refl e)
  | .lazyTy A => .lazyTy (refl A)
  | .lazyVal e => .lazyVal (refl e)
  | .force e => .force (refl e)
  | .borrowTy A => .borrowTy (refl A)
  | .borrow t o c => .borrow (refl t) (refl o) (refl c)
  | .tryAlt p fb => .tryAlt (refl p) (refl fb)
  | .eqTy T l r => .eqTy (refl T) (refl l) (refl r)
  | .refl T v => .reflE (refl T) (refl v)

theorem of_step {a b : Term} (h : Step a b) : ParStep a b := by
  induction h with
  | beta => exact .beta (refl _) (refl _)
  | zeta => exact .zeta (refl _) (refl _)
  | letPairBeta => exact .letPairBeta (refl _) (refl _) (refl _)
  | ifTrue => exact .ifTrue (refl _)
  | ifFalse => exact .ifFalse (refl _)
  | forceLazy => exact .forceLazy (refl _)
  | tryAltTrue => exact .tryAltTrue (refl _) (refl _)
  | tryAltFalse => exact .tryAltFalse (refl _)
  | piParam _ ih => exact .pi ih (refl _)
  | piBody _ ih => exact .pi (refl _) ih
  | lamParam _ ih => exact .lam ih (refl _)
  | lamBody _ ih => exact .lam (refl _) ih
  | appFun _ ih => exact .app ih (refl _)
  | appArg _ ih => exact .app (refl _) ih
  | letTy _ ih => exact .letE ih (refl _) (refl _)
  | letVal _ ih => exact .letE (refl _) ih (refl _)
  | letBody _ ih => exact .letE (refl _) (refl _) ih
  | sigmaFst _ ih => exact .sigma ih (refl _)
  | sigmaSnd _ ih => exact .sigma (refl _) ih
  | pairFst _ ih => exact .pair ih (refl _) (refl _)
  | pairSnd _ ih => exact .pair (refl _) ih (refl _)
  | pairTy _ ih => exact .pair (refl _) (refl _) ih
  | letPairScrut _ ih => exact .letPair ih (refl _)
  | letPairBody _ ih => exact .letPair (refl _) ih
  | ifCond _ ih => exact .ifE ih (refl _) (refl _)
  | ifThen _ ih => exact .ifE (refl _) ih (refl _)
  | ifElse _ ih => exact .ifE (refl _) (refl _) ih
  | lazyTyInner _ ih => exact .lazyTy ih
  | lazyValInner _ ih => exact .lazyVal ih
  | forceInner _ ih => exact .force ih
  | borrowTyInner _ ih => exact .borrowTy ih
  | borrowTarget _ ih => exact .borrow ih (refl _) (refl _)
  | borrowObs _ ih => exact .borrow (refl _) ih (refl _)
  | borrowCont _ ih => exact .borrow (refl _) (refl _) ih
  | tryAltPrimary _ ih => exact .tryAlt ih (refl _)
  | tryAltFallback _ ih => exact .tryAlt (refl _) ih
  | eqTyType _ ih => exact .eqTy ih (refl _) (refl _)
  | eqTyLhs _ ih => exact .eqTy (refl _) ih (refl _)
  | eqTyRhs _ ih => exact .eqTy (refl _) (refl _) ih
  | reflType _ ih => exact .reflE ih (refl _)
  | reflVal _ ih => exact .reflE (refl _) ih

theorem toSteps {a b : Term} (h : ParStep a b) : Steps a b := by
  induction h with
  | sort | var | unitTy | unitVal | boolTy | boolVal => exact .refl _
  | pi _ _ ih1 ih2 => exact Steps.pi ih1 ih2
  | lam _ _ ih1 ih2 => exact Steps.lam ih1 ih2
  | app _ _ ih1 ih2 => exact Steps.app ih1 ih2
  | letE _ _ _ ih1 ih2 ih3 => exact Steps.letE ih1 ih2 ih3
  | sigma _ _ ih1 ih2 => exact Steps.sigma ih1 ih2
  | pair _ _ _ ih1 ih2 ih3 => exact Steps.pair ih1 ih2 ih3
  | letPair _ _ ih1 ih2 => exact Steps.letPair ih1 ih2
  | ifE _ _ _ ih1 ih2 ih3 => exact Steps.ifE ih1 ih2 ih3
  | lazyTy _ ih => exact Steps.lazyTy ih
  | lazyVal _ ih => exact Steps.lazyVal ih
  | force _ ih => exact Steps.force ih
  | borrowTy _ ih => exact Steps.borrowTy ih
  | borrow _ _ _ ih1 ih2 ih3 => exact Steps.borrow ih1 ih2 ih3
  | tryAlt _ _ ih1 ih2 => exact Steps.tryAlt ih1 ih2
  | eqTy _ _ _ ih1 ih2 ih3 => exact Steps.eqTy ih1 ih2 ih3
  | reflE _ _ ih1 ih2 => exact Steps.reflE ih1 ih2
  | beta _ _ ihb ihv =>
    exact Steps.tail (Steps.app (Steps.lam (.refl _) ihb) ihv) (.beta _ _ _ _)
  | zeta _ _ ihv ihb =>
    exact Steps.tail (Steps.letE (.refl _) ihv ihb) (.zeta _ _ _ _)
  | letPairBeta _ _ _ iha ihb ihbody =>
    exact Steps.tail (Steps.letPair (Steps.pair iha ihb (.refl _)) ihbody) (.letPairBeta _ _ _ _ _)
  | ifTrue _ iht => exact Steps.tail (Steps.ifE (.refl _) iht (.refl _)) (.ifTrue _ _)
  | ifFalse _ ihe => exact Steps.tail (Steps.ifE (.refl _) (.refl _) ihe) (.ifFalse _ _)
  | forceLazy _ ihe => exact Steps.tail (Steps.force (Steps.lazyVal ihe)) (.forceLazy _)
  | tryAltTrue _ _ ihs ihT =>
    exact Steps.tail (Steps.tryAlt (Steps.pair (.refl _) ihs ihT) (.refl _)) (.tryAltTrue _ _ _ _)
  | tryAltFalse _ ihfb =>
    exact Steps.tail (Steps.tryAlt (.refl _) ihfb) (.tryAltFalse _ _ _ _)

theorem ren {a b : Term} (ρ : Nat → Nat) (h : ParStep a b) :
    ParStep (Term.ren ρ a) (Term.ren ρ b) := by
  induction h generalizing ρ with
  | sort s => exact .sort s
  | var i => exact .var (ρ i)
  | unitTy => exact .unitTy
  | unitVal => exact .unitVal
  | boolTy => exact .boolTy
  | boolVal b => exact .boolVal b
  | pi _ _ ih1 ih2 => exact .pi (ih1 ρ) (ih2 (liftRen ρ))
  | lam _ _ ih1 ih2 => exact .lam (ih1 ρ) (ih2 (liftRen ρ))
  | app _ _ ih1 ih2 => exact .app (ih1 ρ) (ih2 ρ)
  | letE _ _ _ ih1 ih2 ih3 => exact .letE (ih1 ρ) (ih2 ρ) (ih3 (liftRen ρ))
  | sigma _ _ ih1 ih2 => exact .sigma (ih1 ρ) (ih2 (liftRen ρ))
  | pair _ _ _ ih1 ih2 ih3 => exact .pair (ih1 ρ) (ih2 ρ) (ih3 ρ)
  | letPair _ _ ih1 ih2 => exact .letPair (ih1 ρ) (ih2 (liftRen2 ρ))
  | ifE _ _ _ ih1 ih2 ih3 => exact .ifE (ih1 ρ) (ih2 ρ) (ih3 ρ)
  | lazyTy _ ih => exact .lazyTy (ih ρ)
  | lazyVal _ ih => exact .lazyVal (ih ρ)
  | force _ ih => exact .force (ih ρ)
  | borrowTy _ ih => exact .borrowTy (ih ρ)
  | borrow _ _ _ ih1 ih2 ih3 => exact .borrow (ih1 ρ) (ih2 (liftRen ρ)) (ih3 (liftRen2 ρ))
  | tryAlt _ _ ih1 ih2 => exact .tryAlt (ih1 ρ) (ih2 ρ)
  | eqTy _ _ _ ih1 ih2 ih3 => exact .eqTy (ih1 ρ) (ih2 ρ) (ih3 ρ)
  | reflE _ _ ih1 ih2 => exact .reflE (ih1 ρ) (ih2 ρ)
  | beta _ _ ihb ihv =>
    simp only [Term.ren, Term.ren_subst0]
    exact .beta (ihb (liftRen ρ)) (ihv ρ)
  | zeta _ _ ihv ihb =>
    simp only [Term.ren, Term.ren_subst0]
    exact .zeta (ihv ρ) (ihb (liftRen ρ))
  | letPairBeta _ _ _ iha ihb ihbody =>
    simp only [Term.ren, Term.ren_subst2]
    exact .letPairBeta (iha ρ) (ihb ρ) (ihbody (liftRen2 ρ))
  | ifTrue _ iht => exact .ifTrue (iht ρ)
  | ifFalse _ ihe => exact .ifFalse (ihe ρ)
  | forceLazy _ ihe => exact .forceLazy (ihe ρ)
  | tryAltTrue _ _ ihs ihT => exact .tryAltTrue (ihs ρ) (ihT ρ)
  | tryAltFalse _ ihfb => exact .tryAltFalse (ihfb ρ)

theorem liftSubst_par {σ σ' : Nat → Term} (h : ∀ i, ParStep (σ i) (σ' i)) :
    ∀ i, ParStep (liftSubst σ i) (liftSubst σ' i)
  | 0 => .var 0
  | i + 1 => ren Nat.succ (h i)

theorem liftSubst2_par {σ σ' : Nat → Term} (h : ∀ i, ParStep (σ i) (σ' i)) :
    ∀ i, ParStep (liftSubst2 σ i) (liftSubst2 σ' i) :=
  liftSubst_par (liftSubst_par h)

theorem subst {a b : Term} {σ σ' : Nat → Term}
    (ht : ParStep a b) (hσ : ∀ i, ParStep (σ i) (σ' i)) :
    ParStep (Term.subst σ a) (Term.subst σ' b) := by
  induction ht generalizing σ σ' with
  | sort s => exact .sort s
  | var i => exact hσ i
  | unitTy => exact .unitTy
  | unitVal => exact .unitVal
  | boolTy => exact .boolTy
  | boolVal b => exact .boolVal b
  | pi _ _ ih1 ih2 => exact .pi (ih1 hσ) (ih2 (liftSubst_par hσ))
  | lam _ _ ih1 ih2 => exact .lam (ih1 hσ) (ih2 (liftSubst_par hσ))
  | app _ _ ih1 ih2 => exact .app (ih1 hσ) (ih2 hσ)
  | letE _ _ _ ih1 ih2 ih3 => exact .letE (ih1 hσ) (ih2 hσ) (ih3 (liftSubst_par hσ))
  | sigma _ _ ih1 ih2 => exact .sigma (ih1 hσ) (ih2 (liftSubst_par hσ))
  | pair _ _ _ ih1 ih2 ih3 => exact .pair (ih1 hσ) (ih2 hσ) (ih3 hσ)
  | letPair _ _ ih1 ih2 => exact .letPair (ih1 hσ) (ih2 (liftSubst2_par hσ))
  | ifE _ _ _ ih1 ih2 ih3 => exact .ifE (ih1 hσ) (ih2 hσ) (ih3 hσ)
  | lazyTy _ ih => exact .lazyTy (ih hσ)
  | lazyVal _ ih => exact .lazyVal (ih hσ)
  | force _ ih => exact .force (ih hσ)
  | borrowTy _ ih => exact .borrowTy (ih hσ)
  | borrow _ _ _ ih1 ih2 ih3 =>
    exact .borrow (ih1 hσ) (ih2 (liftSubst_par hσ)) (ih3 (liftSubst2_par hσ))
  | tryAlt _ _ ih1 ih2 => exact .tryAlt (ih1 hσ) (ih2 hσ)
  | eqTy _ _ _ ih1 ih2 ih3 => exact .eqTy (ih1 hσ) (ih2 hσ) (ih3 hσ)
  | reflE _ _ ih1 ih2 => exact .reflE (ih1 hσ) (ih2 hσ)
  | beta _ _ ihb ihv =>
    simp only [Term.subst, Term.subst_subst0]
    exact .beta (ihb (liftSubst_par hσ)) (ihv hσ)
  | zeta _ _ ihv ihb =>
    simp only [Term.subst, Term.subst_subst0]
    exact .zeta (ihv hσ) (ihb (liftSubst_par hσ))
  | letPairBeta _ _ _ iha ihb ihbody =>
    simp only [Term.subst, Term.subst_subst2]
    exact .letPairBeta (iha hσ) (ihb hσ) (ihbody (liftSubst2_par hσ))
  | ifTrue _ iht => exact .ifTrue (iht hσ)
  | ifFalse _ ihe => exact .ifFalse (ihe hσ)
  | forceLazy _ ihe => exact .forceLazy (ihe hσ)
  | tryAltTrue _ _ ihs ihT => exact .tryAltTrue (ihs hσ) (ihT hσ)
  | tryAltFalse _ ihfb => exact .tryAltFalse (ihfb hσ)

theorem subst0_par {v v' b b' : Term} (hv : ParStep v v') (hb : ParStep b b') :
    ParStep (subst0 v b) (subst0 v' b') :=
  subst hb (fun i => by cases i with | zero => exact hv | succ j => exact .var j)

theorem subst2_par {a a' b b' body body' : Term}
    (ha : ParStep a a') (hb : ParStep b b') (hbody : ParStep body body') :
    ParStep (subst2 a b body) (subst2 a' b' body') :=
  subst hbody (fun i => by
    cases i with
    | zero => exact hb
    | succ j => cases j with | zero => exact ha | succ k => exact .var k)

/-- Takahashi complete development function contracting every visible redex simultaneously. -/
def dev : Term → Term
  | .sort s => .sort s
  | .var i => .var i
  | .unitTy => .unitTy
  | .unitVal => .unitVal
  | .boolTy => .boolTy
  | .boolVal b => .boolVal b
  | .pi fm m A B => .pi fm m (dev A) (dev B)
  | .lam m A b => .lam m (dev A) (dev b)
  | .app (.lam _ _ b) v => subst0 (dev v) (dev b)
  | .app f a => .app (dev f) (dev a)
  | .letE _ _ v b => subst0 (dev v) (dev b)
  | .sigma m A B => .sigma m (dev A) (dev B)
  | .pair m a b T => .pair m (dev a) (dev b) (dev T)
  | .letPair (.pair _ a b _) body => subst2 (dev a) (dev b) (dev body)
  | .letPair p body => .letPair (dev p) (dev body)
  | .ifE (.boolVal true) t _ => dev t
  | .ifE (.boolVal false) _ e => dev e
  | .ifE c t e => .ifE (dev c) (dev t) (dev e)
  | .lazyTy A => .lazyTy (dev A)
  | .lazyVal e => .lazyVal (dev e)
  | .force (.lazyVal e) => dev e
  | .force e => .force (dev e)
  | .borrowTy A => .borrowTy (dev A)
  | .borrow t o c => .borrow (dev t) (dev o) (dev c)
  | .tryAlt (.pair m (.boolVal true) s T) _ => .pair m (.boolVal true) (dev s) (dev T)
  | .tryAlt (.pair _ (.boolVal false) _ _) fb => dev fb
  | .tryAlt p fb => .tryAlt (dev p) (dev fb)
  | .eqTy T l r => .eqTy (dev T) (dev l) (dev r)
  | .refl T v => .refl (dev T) (dev v)

/-- Takahashi's Triangle Property: every parallel step `t ▷ t'` can be completed to `dev t`. -/
theorem triangle {t t' : Term} (h : ParStep t t') : ParStep t' (dev t) := by
  induction h with
  | sort s => exact .sort s
  | var i => exact .var i
  | unitTy => exact .unitTy
  | unitVal => exact .unitVal
  | boolTy => exact .boolTy
  | boolVal b => exact .boolVal b
  | pi _ _ ih1 ih2 => exact .pi ih1 ih2
  | lam _ _ ih1 ih2 => exact .lam ih1 ih2
  | app hf ha ihf iha =>
    cases hf with
    | lam hA hb =>
      cases ihf with
      | lam _ ihb => exact .beta ihb iha
    | sort | var | unitTy | unitVal | boolTy | boolVal | pi | app | letE | sigma | pair
    | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | reflE
    | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
      exact .app ihf iha
  | letE _ _ _ _ ihv ihb => exact .zeta ihv ihb
  | sigma _ _ ih1 ih2 => exact .sigma ih1 ih2
  | pair _ _ _ ih1 ih2 ih3 => exact .pair ih1 ih2 ih3
  | letPair hp hb ihp ihb =>
    cases hp with
    | pair ha hbb hT =>
      cases ihp with
      | pair iha ihbb _ => exact .letPairBeta iha ihbb ihb
    | sort | var | unitTy | unitVal | boolTy | boolVal | pi | lam | app | letE | sigma
    | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | reflE
    | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
      exact .letPair ihp ihb
  | ifE hc ht he ihc iht ihe =>
    cases hc with
    | boolVal b =>
      cases b
      · exact .ifFalse ihe
      · exact .ifTrue iht
    | sort | var | unitTy | unitVal | boolTy | pi | lam | app | letE | sigma | pair
    | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | reflE
    | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
      exact .ifE ihc iht ihe
  | lazyTy _ ih => exact .lazyTy ih
  | lazyVal _ ih => exact .lazyVal ih
  | force he ihe =>
    cases he with
    | lazyVal _ =>
      cases ihe with
      | lazyVal ih => exact .forceLazy ih
    | sort | var | unitTy | unitVal | boolTy | boolVal | pi | lam | app | letE | sigma | pair
    | letPair | ifE | lazyTy | force | borrowTy | borrow | tryAlt | eqTy | reflE
    | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
      exact .force ihe
  | borrowTy _ ih => exact .borrowTy ih
  | borrow _ _ _ ih1 ih2 ih3 => exact .borrow ih1 ih2 ih3
  | tryAlt hp hfb ihp ihfb =>
    cases hp with
    | pair ha hs hT =>
      cases ha with
      | boolVal b =>
        cases b
        · exact .tryAltFalse ihfb
        · cases ihp with
          | pair _ ihs ihT => exact .tryAltTrue ihs ihT
      | sort | var | unitTy | unitVal | boolTy | pi | lam | app | letE | sigma | pair
      | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | reflE
      | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
        exact .tryAlt ihp ihfb
    | sort | var | unitTy | unitVal | boolTy | boolVal | pi | lam | app | letE | sigma
    | letPair | ifE | lazyTy | lazyVal | force | borrowTy | borrow | tryAlt | eqTy | reflE
    | beta | zeta | letPairBeta | ifTrue | ifFalse | forceLazy | tryAltTrue | tryAltFalse =>
      exact .tryAlt ihp ihfb
  | eqTy _ _ _ ih1 ih2 ih3 => exact .eqTy ih1 ih2 ih3
  | reflE _ _ ih1 ih2 => exact .reflE ih1 ih2
  | beta _ _ ihb ihv => exact subst0_par ihv ihb
  | zeta _ _ ihv ihb => exact subst0_par ihv ihb
  | letPairBeta _ _ _ iha ihb ihbody => exact subst2_par iha ihb ihbody
  | ifTrue _ iht => exact iht
  | ifFalse _ ihe => exact ihe
  | forceLazy _ ihe => exact ihe
  | tryAltTrue _ _ ihs ihT => exact .pair (.boolVal true) ihs ihT
  | tryAltFalse _ ihfb => exact ihfb

/-- Diamond property of parallel reduction. -/
theorem diamond {a b c : Term} (h1 : ParStep a b) (h2 : ParStep a c) :
    ∃ d, ParStep b d ∧ ParStep c d :=
  ⟨dev a, triangle h1, triangle h2⟩

end ParStep

/-- Multi-step parallel reduction (`ParStep*`). -/
inductive ParSteps : Term → Term → Prop where
  | refl (t : Term) : ParSteps t t
  | tail {a b c : Term} : ParSteps a b → ParStep b c → ParSteps a c

namespace ParSteps

theorem single {a b : Term} (h : ParStep a b) : ParSteps a b :=
  .tail (.refl a) h

theorem trans {a b c : Term} (h1 : ParSteps a b) (h2 : ParSteps b c) : ParSteps a c := by
  induction h2 with
  | refl => exact h1
  | tail _ hstep ih => exact .tail ih hstep

theorem of_steps {a b : Term} (h : Steps a b) : ParSteps a b := by
  induction h with
  | refl => exact .refl _
  | tail _ hs ih => exact .tail ih (ParStep.of_step hs)

theorem toSteps {a b : Term} (h : ParSteps a b) : Steps a b := by
  induction h with
  | refl => exact .refl _
  | tail _ hp ih => exact Steps.trans ih hp.toSteps

theorem strip {a b c : Term} (h1 : ParSteps a b) (h2 : ParStep a c) :
    ∃ d, ParStep b d ∧ ParSteps c d := by
  induction h1 generalizing c with
  | refl => exact ⟨c, h2, .refl c⟩
  | tail _ hp ih =>
    rcases ih h2 with ⟨d1, hd1, hcd1⟩
    rcases ParStep.diamond hp hd1 with ⟨d2, hbd2, hd1d2⟩
    exact ⟨d2, hbd2, .tail hcd1 hd1d2⟩

theorem confluent {a b c : Term} (h1 : ParSteps a b) (h2 : ParSteps a c) :
    ∃ d, ParSteps b d ∧ ParSteps c d := by
  induction h2 generalizing b with
  | refl => exact ⟨b, .refl b, h1⟩
  | tail _ hp ih =>
    rcases ih h1 with ⟨d1, hbd1, hcd1⟩
    rcases strip hcd1 hp with ⟨d2, hd2, hd1d2⟩
    exact ⟨d2, trans hbd1 (single hd2), hd1d2⟩

end ParSteps

/-- **Church-Rosser (Confluence) Theorem** for `glam-kernel`'s multi-step reduction `Steps`. -/
theorem steps_confluent {a b c : Term} (h1 : Steps a b) (h2 : Steps a c) :
    ∃ d, Steps b d ∧ Steps c d := by
  rcases ParSteps.confluent (ParSteps.of_steps h1) (ParSteps.of_steps h2) with ⟨d, hbd, hcd⟩
  exact ⟨d, hbd.toSteps, hcd.toSteps⟩

theorem Steps.ren {a b : Term} (ρ : Nat → Nat) (h : Steps a b) :
    Steps (Term.ren ρ a) (Term.ren ρ b) := by
  induction h with
  | refl => exact .refl _
  | tail _ hs ih => exact Steps.trans ih (ParStep.ren ρ (ParStep.of_step hs)).toSteps

theorem Steps.subst_args : ∀ (t : Term) {σ σ' : Nat → Term},
    (∀ i, Steps (σ i) (σ' i)) → Steps (Term.subst σ t) (Term.subst σ' t)
  | .sort _, _, _, _ | .unitTy, _, _, _ | .unitVal, _, _, _
  | .boolTy, _, _, _ | .boolVal _, _, _, _ => .refl _
  | .var i, _, _, hσ => hσ i
  | .pi _ _ A B, _, _, hσ =>
    Steps.pi (Steps.subst_args A hσ)
      (Steps.subst_args B (fun i => by
        cases i with | zero => exact .refl _ | succ j => exact Steps.ren Nat.succ (hσ j)))
  | .lam _ A b, _, _, hσ =>
    Steps.lam (Steps.subst_args A hσ)
      (Steps.subst_args b (fun i => by
        cases i with | zero => exact .refl _ | succ j => exact Steps.ren Nat.succ (hσ j)))
  | .app f a, _, _, hσ => Steps.app (Steps.subst_args f hσ) (Steps.subst_args a hσ)
  | .letE _ A v b, _, _, hσ =>
    Steps.letE (Steps.subst_args A hσ) (Steps.subst_args v hσ)
      (Steps.subst_args b (fun i => by
        cases i with | zero => exact .refl _ | succ j => exact Steps.ren Nat.succ (hσ j)))
  | .sigma _ A B, _, _, hσ =>
    Steps.sigma (Steps.subst_args A hσ)
      (Steps.subst_args B (fun i => by
        cases i with | zero => exact .refl _ | succ j => exact Steps.ren Nat.succ (hσ j)))
  | .pair _ a b T, _, _, hσ =>
    Steps.pair (Steps.subst_args a hσ) (Steps.subst_args b hσ) (Steps.subst_args T hσ)
  | .letPair p b, _, _, hσ =>
    Steps.letPair (Steps.subst_args p hσ)
      (Steps.subst_args b (fun i => by
        cases i with
        | zero => exact .refl _
        | succ j =>
          cases j with
          | zero => exact .refl _
          | succ k => exact Steps.ren Nat.succ (Steps.ren Nat.succ (hσ k))))
  | .ifE c t e, _, _, hσ =>
    Steps.ifE (Steps.subst_args c hσ) (Steps.subst_args t hσ) (Steps.subst_args e hσ)
  | .lazyTy A, _, _, hσ => Steps.lazyTy (Steps.subst_args A hσ)
  | .lazyVal e, _, _, hσ => Steps.lazyVal (Steps.subst_args e hσ)
  | .force e, _, _, hσ => Steps.force (Steps.subst_args e hσ)
  | .borrowTy A, _, _, hσ => Steps.borrowTy (Steps.subst_args A hσ)
  | .borrow t o c, _, _, hσ =>
    Steps.borrow (Steps.subst_args t hσ)
      (Steps.subst_args o (fun i => by
        cases i with | zero => exact .refl _ | succ j => exact Steps.ren Nat.succ (hσ j)))
      (Steps.subst_args c (fun i => by
        cases i with
        | zero => exact .refl _
        | succ j =>
          cases j with
          | zero => exact .refl _
          | succ k => exact Steps.ren Nat.succ (Steps.ren Nat.succ (hσ k))))
  | .tryAlt p fb, _, _, hσ => Steps.tryAlt (Steps.subst_args p hσ) (Steps.subst_args fb hσ)
  | .eqTy T l r, _, _, hσ =>
    Steps.eqTy (Steps.subst_args T hσ) (Steps.subst_args l hσ) (Steps.subst_args r hσ)
  | .refl T v, _, _, hσ => Steps.reflE (Steps.subst_args T hσ) (Steps.subst_args v hσ)

theorem Steps.subst {a b : Term} {σ σ' : Nat → Term}
    (h : Steps a b) (hσ : ∀ i, Steps (σ i) (σ' i)) :
    Steps (Term.subst σ a) (Term.subst σ' b) := by
  have h1 : Steps (Term.subst σ a) (Term.subst σ b) := by
    induction h with
    | refl => exact .refl _
    | tail _ hs ih =>
      exact Steps.trans ih (ParStep.subst (ParStep.of_step hs) (fun i => ParStep.refl (σ i))).toSteps
  exact Steps.trans h1 (Steps.subst_args b hσ)

-- Head-constructor preservation under `Steps` (used for injectivity & disjointness)

theorem steps_sort_inv {s : GlamSort} {w : Term} (h : Steps (.sort s) w) : w = .sort s := by
  induction h with
  | refl => rfl
  | tail _ hs ih => subst ih; cases hs

theorem steps_unitTy_inv {w : Term} (h : Steps .unitTy w) : w = .unitTy := by
  induction h with
  | refl => rfl
  | tail _ hs ih => subst ih; cases hs

theorem steps_boolTy_inv {w : Term} (h : Steps .boolTy w) : w = .boolTy := by
  induction h with
  | refl => rfl
  | tail _ hs ih => subst ih; cases hs

theorem steps_boolVal_inv {b : Bool} {w : Term} (h : Steps (.boolVal b) w) : w = .boolVal b := by
  induction h with
  | refl => rfl
  | tail _ hs ih => subst ih; cases hs

theorem steps_pi_inv {fm : ResourceMode} {m : Usage} {A B w : Term} (h : Steps (.pi fm m A B) w) :
    ∃ A' B', w = .pi fm m A' B' ∧ Steps A A' ∧ Steps B B' := by
  induction h with
  | refl => exact ⟨A, B, rfl, .refl A, .refl B⟩
  | tail _ hs ih =>
    rcases ih with ⟨A1, B1, rfl, hA, hB⟩
    cases hs with
    | piParam hstep => exact ⟨_, B1, rfl, .tail hA hstep, hB⟩
    | piBody hstep => exact ⟨A1, _, rfl, hA, .tail hB hstep⟩

theorem steps_sigma_inv {m : Usage} {A B w : Term} (h : Steps (.sigma m A B) w) :
    ∃ A' B', w = .sigma m A' B' ∧ Steps A A' ∧ Steps B B' := by
  induction h with
  | refl => exact ⟨A, B, rfl, .refl A, .refl B⟩
  | tail _ hs ih =>
    rcases ih with ⟨A1, B1, rfl, hA, hB⟩
    cases hs with
    | sigmaFst hstep => exact ⟨_, B1, rfl, .tail hA hstep, hB⟩
    | sigmaSnd hstep => exact ⟨A1, _, rfl, hA, .tail hB hstep⟩

theorem steps_lazyTy_inv {A w : Term} (h : Steps (.lazyTy A) w) :
    ∃ A', w = .lazyTy A' ∧ Steps A A' := by
  induction h with
  | refl => exact ⟨A, rfl, .refl A⟩
  | tail _ hs ih =>
    rcases ih with ⟨A1, rfl, hA⟩
    cases hs with
    | lazyTyInner hstep => exact ⟨_, rfl, .tail hA hstep⟩

theorem steps_borrowTy_inv {A w : Term} (h : Steps (.borrowTy A) w) :
    ∃ A', w = .borrowTy A' ∧ Steps A A' := by
  induction h with
  | refl => exact ⟨A, rfl, .refl A⟩
  | tail _ hs ih =>
    rcases ih with ⟨A1, rfl, hA⟩
    cases hs with
    | borrowTyInner hstep => exact ⟨_, rfl, .tail hA hstep⟩

theorem steps_eqTy_inv {T l r w : Term} (h : Steps (.eqTy T l r) w) :
    ∃ T' l' r', w = .eqTy T' l' r' ∧ Steps T T' ∧ Steps l l' ∧ Steps r r' := by
  induction h with
  | refl => exact ⟨T, l, r, rfl, .refl T, .refl l, .refl r⟩
  | tail _ hs ih =>
    rcases ih with ⟨T1, l1, r1, rfl, hT, hl, hr⟩
    cases hs with
    | eqTyType hstep => exact ⟨_, l1, r1, rfl, .tail hT hstep, hl, hr⟩
    | eqTyLhs hstep => exact ⟨T1, _, r1, rfl, hT, .tail hl hstep, hr⟩
    | eqTyRhs hstep => exact ⟨T1, l1, _, rfl, hT, hl, .tail hr hstep⟩

/-- Definitional conversion via joinability (`∃ c, Steps a c ∧ Steps b c`). -/
def Conv (a b : Term) : Prop :=
  ∃ c, Steps a c ∧ Steps b c

namespace Conv

theorem refl (a : Term) : Conv a a := ⟨a, .refl a, .refl a⟩

theorem symm {a b : Term} (h : Conv a b) : Conv b a :=
  let ⟨c, ha, hb⟩ := h; ⟨c, hb, ha⟩

theorem trans {a b c : Term} (h1 : Conv a b) (h2 : Conv b c) : Conv a c := by
  rcases h1 with ⟨d1, had1, hbd1⟩
  rcases h2 with ⟨d2, hbd2, hcd2⟩
  rcases steps_confluent hbd1 hbd2 with ⟨e, hd1e, hd2e⟩
  exact ⟨e, Steps.trans had1 hd1e, Steps.trans hcd2 hd2e⟩

theorem of_step {a b : Term} (h : Step a b) : Conv a b :=
  ⟨b, Steps.single h, .refl b⟩

theorem of_steps {a b : Term} (h : Steps a b) : Conv a b :=
  ⟨b, h, .refl b⟩

theorem ren {a b : Term} (ρ : Nat → Nat) (h : Conv a b) : Conv (Term.ren ρ a) (Term.ren ρ b) :=
  let ⟨c, ha, hb⟩ := h
  ⟨Term.ren ρ c, Steps.ren ρ ha, Steps.ren ρ hb⟩

theorem subst {a b : Term} {σ σ' : Nat → Term}
    (h : Conv a b) (hσ : ∀ i, Conv (σ i) (σ' i)) :
    Conv (Term.subst σ a) (Term.subst σ' b) := by
  -- Construct common reduct of `σ` and `σ'` via choice-free pointwise witness on `a` & `b`?
  -- Even simpler: prove `subst_left` (fixed σ) and `subst_term` (fixed term)!
  rcases h with ⟨c, ha, hb⟩
  have hL : Conv (Term.subst σ a) (Term.subst σ c) :=
    of_steps (Steps.subst ha (fun i => .refl (σ i)))
  have hR : Conv (Term.subst σ' b) (Term.subst σ' c) :=
    of_steps (Steps.subst hb (fun i => .refl (σ' i)))
  have hM : ∀ t, ∀ (τ τ' : Nat → Term), (∀ i, Conv (τ i) (τ' i)) →
      Conv (Term.subst τ t) (Term.subst τ' t) := by
    intro t
    induction t with
    | sort _ | unitTy | unitVal | boolTy | boolVal _ => intro _ _ _; exact refl _
    | var i => intro _ _ hτ; exact hτ i
    | pi _ _ A B ihA ihB =>
      intro τ τ' hτ
      rcases ihA τ τ' hτ with ⟨cA, hA1, hA2⟩
      rcases ihB (liftSubst τ) (liftSubst τ') (fun i => by
        cases i with | zero => exact refl _ | succ j => exact ren Nat.succ (hτ j)) with ⟨cB, hB1, hB2⟩
      exact ⟨.pi _ _ cA cB, Steps.pi hA1 hB1, Steps.pi hA2 hB2⟩
    | lam _ A b ihA ihb =>
      intro τ τ' hτ
      rcases ihA τ τ' hτ with ⟨cA, hA1, hA2⟩
      rcases ihb (liftSubst τ) (liftSubst τ') (fun i => by
        cases i with | zero => exact refl _ | succ j => exact ren Nat.succ (hτ j)) with ⟨cb, hb1, hb2⟩
      exact ⟨.lam _ cA cb, Steps.lam hA1 hb1, Steps.lam hA2 hb2⟩
    | app f a ihf iha =>
      intro τ τ' hτ
      rcases ihf τ τ' hτ with ⟨cf, hf1, hf2⟩
      rcases iha τ τ' hτ with ⟨ca, ha1, ha2⟩
      exact ⟨.app cf ca, Steps.app hf1 ha1, Steps.app hf2 ha2⟩
    | letE _ A v b ihA ihv ihb =>
      intro τ τ' hτ
      rcases ihA τ τ' hτ with ⟨cA, hA1, hA2⟩
      rcases ihv τ τ' hτ with ⟨cv, hv1, hv2⟩
      rcases ihb (liftSubst τ) (liftSubst τ') (fun i => by
        cases i with | zero => exact refl _ | succ j => exact ren Nat.succ (hτ j)) with ⟨cb, hb1, hb2⟩
      exact ⟨.letE _ cA cv cb, Steps.letE hA1 hv1 hb1, Steps.letE hA2 hv2 hb2⟩
    | sigma _ A B ihA ihB =>
      intro τ τ' hτ
      rcases ihA τ τ' hτ with ⟨cA, hA1, hA2⟩
      rcases ihB (liftSubst τ) (liftSubst τ') (fun i => by
        cases i with | zero => exact refl _ | succ j => exact ren Nat.succ (hτ j)) with ⟨cB, hB1, hB2⟩
      exact ⟨.sigma _ cA cB, Steps.sigma hA1 hB1, Steps.sigma hA2 hB2⟩
    | pair _ a b T iha ihb ihT =>
      intro τ τ' hτ
      rcases iha τ τ' hτ with ⟨ca, ha1, ha2⟩
      rcases ihb τ τ' hτ with ⟨cb, hb1, hb2⟩
      rcases ihT τ τ' hτ with ⟨cT, hT1, hT2⟩
      exact ⟨.pair _ ca cb cT, Steps.pair ha1 hb1 hT1, Steps.pair ha2 hb2 hT2⟩
    | letPair p b ihp ihb =>
      intro τ τ' hτ
      rcases ihp τ τ' hτ with ⟨cp, hp1, hp2⟩
      rcases ihb (liftSubst2 τ) (liftSubst2 τ') (fun i => by
        cases i with
        | zero => exact refl _
        | succ j =>
          cases j with
          | zero => exact refl _
          | succ k => exact ren Nat.succ (ren Nat.succ (hτ k))) with ⟨cb, hb1, hb2⟩
      exact ⟨.letPair cp cb, Steps.letPair hp1 hb1, Steps.letPair hp2 hb2⟩
    | ifE c t e ihc iht ihe =>
      intro τ τ' hτ
      rcases ihc τ τ' hτ with ⟨cc, hc1, hc2⟩
      rcases iht τ τ' hτ with ⟨ct, ht1, ht2⟩
      rcases ihe τ τ' hτ with ⟨ce, he1, he2⟩
      exact ⟨.ifE cc ct ce, Steps.ifE hc1 ht1 he1, Steps.ifE hc2 ht2 he2⟩
    | lazyTy A ih =>
      intro τ τ' hτ; rcases ih τ τ' hτ with ⟨cA, h1, h2⟩
      exact ⟨.lazyTy cA, Steps.lazyTy h1, Steps.lazyTy h2⟩
    | lazyVal e ih =>
      intro τ τ' hτ; rcases ih τ τ' hτ with ⟨ce, h1, h2⟩
      exact ⟨.lazyVal ce, Steps.lazyVal h1, Steps.lazyVal h2⟩
    | force e ih =>
      intro τ τ' hτ; rcases ih τ τ' hτ with ⟨ce, h1, h2⟩
      exact ⟨.force ce, Steps.force h1, Steps.force h2⟩
    | borrowTy A ih =>
      intro τ τ' hτ; rcases ih τ τ' hτ with ⟨cA, h1, h2⟩
      exact ⟨.borrowTy cA, Steps.borrowTy h1, Steps.borrowTy h2⟩
    | borrow t o c iht iho ihc =>
      intro τ τ' hτ
      rcases iht τ τ' hτ with ⟨ct, ht1, ht2⟩
      rcases iho (liftSubst τ) (liftSubst τ') (fun i => by
        cases i with | zero => exact refl _ | succ j => exact ren Nat.succ (hτ j)) with ⟨co, ho1, ho2⟩
      rcases ihc (liftSubst2 τ) (liftSubst2 τ') (fun i => by
        cases i with
        | zero => exact refl _
        | succ j =>
          cases j with
          | zero => exact refl _
          | succ k => exact ren Nat.succ (ren Nat.succ (hτ k))) with ⟨cc, hc1, hc2⟩
      exact ⟨.borrow ct co cc, Steps.borrow ht1 ho1 hc1, Steps.borrow ht2 ho2 hc2⟩
    | tryAlt p fb ihp ihfb =>
      intro τ τ' hτ
      rcases ihp τ τ' hτ with ⟨cp, hp1, hp2⟩
      rcases ihfb τ τ' hτ with ⟨cfb, hfb1, hfb2⟩
      exact ⟨.tryAlt cp cfb, Steps.tryAlt hp1 hfb1, Steps.tryAlt hp2 hfb2⟩
    | eqTy T l r ihT ihl ihr =>
      intro τ τ' hτ
      rcases ihT τ τ' hτ with ⟨cT, hT1, hT2⟩
      rcases ihl τ τ' hτ with ⟨cl, hl1, hl2⟩
      rcases ihr τ τ' hτ with ⟨cr, hr1, hr2⟩
      exact ⟨.eqTy cT cl cr, Steps.eqTy hT1 hl1 hr1, Steps.eqTy hT2 hl2 hr2⟩
    | refl T v ihT ihv =>
      intro τ τ' hτ
      rcases ihT τ τ' hτ with ⟨cT, hT1, hT2⟩
      rcases ihv τ τ' hτ with ⟨cv, hv1, hv2⟩
      exact ⟨.refl cT cv, Steps.reflE hT1 hv1, Steps.reflE hT2 hv2⟩
  exact trans hL (trans (hM c σ σ' hσ) (symm hR))

theorem subst0 {v v' b b' : Term} (hv : Conv v v') (hb : Conv b b') :
    Conv (Term.subst0 v b) (Term.subst0 v' b') :=
  subst hb (fun i => by cases i with | zero => exact hv | succ j => exact refl (.var j))

theorem subst2 {a a' b b' body body' : Term}
    (ha : Conv a a') (hb : Conv b b') (hbody : Conv body body') :
    Conv (Term.subst2 a b body) (Term.subst2 a' b' body') :=
  subst hbody (fun i => by
    cases i with
    | zero => exact hb
    | succ j => cases j with | zero => exact ha | succ k => exact refl (.var k))

theorem pi {fm m A A' B B'} (hA : Conv A A') (hB : Conv B B') :
    Conv (.pi fm m A B) (.pi fm m A' B') := by
  rcases hA with ⟨cA, hA1, hA2⟩
  rcases hB with ⟨cB, hB1, hB2⟩
  exact ⟨.pi fm m cA cB, Steps.pi hA1 hB1, Steps.pi hA2 hB2⟩

theorem sigma {m A A' B B'} (hA : Conv A A') (hB : Conv B B') :
    Conv (.sigma m A B) (.sigma m A' B') := by
  rcases hA with ⟨cA, hA1, hA2⟩
  rcases hB with ⟨cB, hB1, hB2⟩
  exact ⟨.sigma m cA cB, Steps.sigma hA1 hB1, Steps.sigma hA2 hB2⟩

theorem lazyTy {A A'} (hA : Conv A A') : Conv (.lazyTy A) (.lazyTy A') := by
  rcases hA with ⟨cA, h1, h2⟩; exact ⟨.lazyTy cA, Steps.lazyTy h1, Steps.lazyTy h2⟩

theorem borrowTy {A A'} (hA : Conv A A') : Conv (.borrowTy A) (.borrowTy A') := by
  rcases hA with ⟨cA, h1, h2⟩; exact ⟨.borrowTy cA, Steps.borrowTy h1, Steps.borrowTy h2⟩

-- Head-constructor injectivity & consistency

theorem sort_inj {s1 s2 : GlamSort} (h : Conv (.sort s1) (.sort s2)) : s1 = s2 := by
  rcases h with ⟨w, h1, h2⟩
  have e1 := steps_sort_inv h1
  have e2 := steps_sort_inv h2
  rw [e1] at e2
  exact Term.sort.inj e2

theorem boolVal_inj {b1 b2 : Bool} (h : Conv (.boolVal b1) (.boolVal b2)) : b1 = b2 := by
  rcases h with ⟨w, h1, h2⟩
  have e1 := steps_boolVal_inv h1
  have e2 := steps_boolVal_inv h2
  rw [e1] at e2
  exact Term.boolVal.inj e2

theorem pi_inj {fm1 fm2 m1 m2 A1 A2 B1 B2}
    (h : Conv (.pi fm1 m1 A1 B1) (.pi fm2 m2 A2 B2)) :
    fm1 = fm2 ∧ m1 = m2 ∧ Conv A1 A2 ∧ Conv B1 B2 := by
  rcases h with ⟨w, h1, h2⟩
  rcases steps_pi_inv h1 with ⟨A1', B1', rfl, hA1, hB1⟩
  rcases steps_pi_inv h2 with ⟨A2', B2', heq, hA2, hB2⟩
  injection heq with hfm hm hA hB
  subst hfm; subst hm; subst hA; subst hB
  exact ⟨rfl, rfl, ⟨A1', hA1, hA2⟩, ⟨B1', hB1, hB2⟩⟩

theorem sigma_inj {m1 m2 A1 A2 B1 B2} (h : Conv (.sigma m1 A1 B1) (.sigma m2 A2 B2)) :
    m1 = m2 ∧ Conv A1 A2 ∧ Conv B1 B2 := by
  rcases h with ⟨w, h1, h2⟩
  rcases steps_sigma_inv h1 with ⟨A1', B1', rfl, hA1, hB1⟩
  rcases steps_sigma_inv h2 with ⟨A2', B2', heq, hA2, hB2⟩
  injection heq with hm hA hB
  subst hm; subst hA; subst hB
  exact ⟨rfl, ⟨A1', hA1, hA2⟩, ⟨B1', hB1, hB2⟩⟩

theorem lazyTy_inj {A1 A2} (h : Conv (.lazyTy A1) (.lazyTy A2)) : Conv A1 A2 := by
  rcases h with ⟨w, h1, h2⟩
  rcases steps_lazyTy_inv h1 with ⟨A1', rfl, hA1⟩
  rcases steps_lazyTy_inv h2 with ⟨A2', heq, hA2⟩
  injection heq with hA; subst hA
  exact ⟨A1', hA1, hA2⟩

theorem borrowTy_inj {A1 A2} (h : Conv (.borrowTy A1) (.borrowTy A2)) : Conv A1 A2 := by
  rcases h with ⟨w, h1, h2⟩
  rcases steps_borrowTy_inv h1 with ⟨A1', rfl, hA1⟩
  rcases steps_borrowTy_inv h2 with ⟨A2', heq, hA2⟩
  injection heq with hA; subst hA
  exact ⟨A1', hA1, hA2⟩

theorem eqTy_inj {T1 T2 l1 l2 r1 r2} (h : Conv (.eqTy T1 l1 r1) (.eqTy T2 l2 r2)) :
    Conv T1 T2 ∧ Conv l1 l2 ∧ Conv r1 r2 := by
  rcases h with ⟨w, h1, h2⟩
  rcases steps_eqTy_inv h1 with ⟨T1', l1', r1', rfl, hT1, hl1, hr1⟩
  rcases steps_eqTy_inv h2 with ⟨T2', l2', r2', heq, hT2, hl2, hr2⟩
  injection heq with hT hl hr
  subst hT; subst hl; subst hr
  exact ⟨⟨T1', hT1, hT2⟩, ⟨l1', hl1, hl2⟩, ⟨r1', hr1, hr2⟩⟩

theorem sort_ne_pi {s fm m A B} : ¬ Conv (.sort s) (.pi fm m A B) := by
  rintro ⟨w, h1, h2⟩
  have e1 := steps_sort_inv h1
  rcases steps_pi_inv h2 with ⟨_, _, e2, _, _⟩
  rw [e1] at e2; cases e2

end Conv

/-- Depth-indexed syntax-directed stratified subtyping `SubTyN n a b`
    matching `sub_ty_inner` in `check.rs`. Depth indexing yields a 100% elementary
    transitivity proof with contravariant `Pi` domains and covariant `Pi` closure modes. -/
inductive SubTyN : Nat → Term → Term → Prop where
  | conv {a b : Term} : Conv a b → SubTyN 0 a b
  | sort {a b : Term} {s1 s2 : GlamSort} :
      Steps a (.sort s1) → Steps b (.sort s2) → s1.sub s2 = true → SubTyN 0 a b
  | pi {n1 n2 : Nat} {a b : Term} {fm1 fm2 : ResourceMode} {m : Usage} {A1 A2 B1 B2 : Term} :
      Steps a (.pi fm1 m A1 B1) → Steps b (.pi fm2 m A2 B2) →
      fm1.sub fm2 = true →
      SubTyN n1 A2 A1 → SubTyN n2 B1 B2 →
      SubTyN (Nat.max n1 n2 + 1) a b

/-- Stratified subtyping preorder `a <: b` (`sub_ty_inner` in `check.rs`). -/
def SubTy (a b : Term) : Prop :=
  ∃ n, SubTyN n a b

namespace SubTyN

theorem conv_both {n : Nat} {a b : Term} (h : SubTyN n a b) :
    (∀ {a'}, Conv a' a → SubTyN n a' b) ∧ (∀ {b'}, Conv b b' → SubTyN n a b') := by
  induction h with
  | conv h2 =>
    exact ⟨fun hc => .conv (Conv.trans hc h2), fun hc => .conv (Conv.trans h2 hc)⟩
  | sort ha hb hs =>
    refine ⟨?_, ?_⟩
    · intro a' hc
      rcases hc with ⟨w, ha'w, haw⟩
      rcases steps_confluent haw ha with ⟨e, hwe, hse⟩
      have he := steps_sort_inv hse
      subst he
      exact .sort (Steps.trans ha'w hwe) hb hs
    · intro b' hc
      rcases hc with ⟨w, hbw, hb'w⟩
      rcases steps_confluent hbw hb with ⟨e, hwe, hse⟩
      have he := steps_sort_inv hse
      subst he
      exact .sort ha (Steps.trans hb'w hwe) hs
  | pi ha hb hfm _ _ ihA ihB =>
    refine ⟨?_, ?_⟩
    · intro a' hc
      rcases hc with ⟨w, ha'w, haw⟩
      rcases steps_confluent haw ha with ⟨e, hwe, hpe⟩
      rcases steps_pi_inv hpe with ⟨A1', B1', rfl, hA1, hB1⟩
      exact .pi (Steps.trans ha'w hwe) hb hfm
        (ihA.2 (Conv.of_steps hA1))
        (ihB.1 (Conv.symm (Conv.of_steps hB1)))
    · intro b' hc
      rcases hc with ⟨w, hbw, hb'w⟩
      rcases steps_confluent hbw hb with ⟨e, hwe, hpe⟩
      rcases steps_pi_inv hpe with ⟨A2', B2', rfl, hA2, hB2⟩
      exact .pi ha (Steps.trans hb'w hwe) hfm
        (ihA.1 (Conv.symm (Conv.of_steps hA2)))
        (ihB.2 (Conv.of_steps hB2))

theorem conv_left {n : Nat} {a' a b : Term} (hc : Conv a' a) (h : SubTyN n a b) :
    SubTyN n a' b :=
  (conv_both h).1 hc

theorem conv_right {n : Nat} {a b b' : Term} (h : SubTyN n a b) (hc : Conv b b') :
    SubTyN n a b' :=
  (conv_both h).2 hc

theorem trans_aux : ∀ k, ∀ {n1 n2 : Nat} {a b c : Term},
    n1 + n2 ≤ k → SubTyN n1 a b → SubTyN n2 b c → SubTy a c
  | k, n1, n2, a, b, c, hk, h1, h2 => by
    cases h1 with
    | conv hab => exact ⟨n2, conv_left hab h2⟩
    | sort ha hb1 hs1 =>
      cases h2 with
      | conv hbc => exact ⟨0, conv_right (.sort ha hb1 hs1) hbc⟩
      | sort hb2 hc hs2 =>
        rcases steps_confluent hb1 hb2 with ⟨e, he1, he2⟩
        have e1 := steps_sort_inv he1
        have e2 := steps_sort_inv he2
        rw [e1] at e2
        have hs := Term.sort.inj e2
        subst hs
        exact ⟨0, .sort ha hc (GlamSort.sub_trans hs1 hs2)⟩
      | pi hb2 _ _ _ _ =>
        rcases steps_confluent hb1 hb2 with ⟨e, he1, he2⟩
        have e1 := steps_sort_inv he1
        rcases steps_pi_inv he2 with ⟨_, _, e2, _, _⟩
        rw [e1] at e2; cases e2
    | @pi mA1 mB1 _ _ fm1 fm2 m1 A1 A2 B1 B2 ha hb1 hfm1 hA1 hB1 =>
      cases h2 with
      | conv hbc => exact ⟨_, conv_right (.pi ha hb1 hfm1 hA1 hB1) hbc⟩
      | sort hb2 _ _ =>
        rcases steps_confluent hb1 hb2 with ⟨e, he1, he2⟩
        rcases steps_pi_inv he1 with ⟨_, _, e1, _, _⟩
        have e2 := steps_sort_inv he2
        rw [e2] at e1; cases e1
      | @pi mA2 mB2 _ _ fm2' fm3 m2 A2' A3 B2' B3 hb2 hc hfm2 hA2 hB2 =>
        rcases steps_confluent hb1 hb2 with ⟨e, he1, he2⟩
        rcases steps_pi_inv he1 with ⟨wA1, wB1, rfl, hwA1, hwB1⟩
        rcases steps_pi_inv he2 with ⟨wA2, wB2, heq, hwA2, hwB2⟩
        injection heq with hfmEq hm hAw hBw
        subst hfmEq; subst hm; subst hAw; subst hBw
        have hConvA : Conv A2' A2 := ⟨wA1, hwA2, hwA1⟩
        have hConvB : Conv B2 B2' := ⟨wB1, hwB1, hwB2⟩
        cases k with
        | zero => omega
        | succ k' =>
          have h1L : mA1 ≤ Nat.max mA1 mB1 := by simp [Nat.max_def]; split <;> omega
          have h1R : mB1 ≤ Nat.max mA1 mB1 := by simp [Nat.max_def]; split <;> omega
          have h2L : mA2 ≤ Nat.max mA2 mB2 := by simp [Nat.max_def]; split <;> omega
          have h2R : mB2 ≤ Nat.max mA2 mB2 := by simp [Nat.max_def]; split <;> omega
          have hkA : mA2 + mA1 ≤ k' := by omega
          have hkB : mB1 + mB2 ≤ k' := by omega
          rcases trans_aux k' hkA (conv_right hA2 hConvA) hA1 with ⟨rA, hrA⟩
          rcases trans_aux k' hkB (conv_right hB1 hConvB) hB2 with ⟨rB, hrB⟩
          exact ⟨Nat.max rA rB + 1, .pi ha hc (ResourceMode.sub_trans hfm1 hfm2) hrA hrB⟩

theorem ren {n : Nat} {a b : Term} (ρ : Nat → Nat) (h : SubTyN n a b) :
    SubTyN n (Term.ren ρ a) (Term.ren ρ b) := by
  induction h generalizing ρ with
  | conv hc => exact .conv (Conv.ren ρ hc)
  | sort ha hb hs => exact .sort (Steps.ren ρ ha) (Steps.ren ρ hb) hs
  | pi ha hb hfm _ _ ihA ihB =>
    exact .pi (Steps.ren ρ ha) (Steps.ren ρ hb) hfm (ihA ρ) (ihB (liftRen ρ))

theorem subst {n : Nat} {a b : Term} {σ : Nat → Term} (h : SubTyN n a b) :
    SubTyN n (Term.subst σ a) (Term.subst σ b) := by
  induction h generalizing σ with
  | conv hc => exact .conv (Conv.subst hc (fun i => Conv.refl (σ i)))
  | sort ha hb hs =>
    exact .sort (Steps.subst ha (fun i => .refl (σ i)))
      (Steps.subst hb (fun i => .refl (σ i))) hs
  | pi ha hb hfm _ _ ihA ihB =>
    exact .pi (Steps.subst ha (fun i => .refl (σ i)))
      (Steps.subst hb (fun i => .refl (σ i))) hfm
      (ihA (σ := σ)) (ihB (σ := liftSubst σ))

end SubTyN

namespace SubTy

theorem refl (a : Term) : SubTy a a := ⟨0, .conv (Conv.refl a)⟩

theorem of_conv {a b : Term} (h : Conv a b) : SubTy a b := ⟨0, .conv h⟩

theorem of_step {a b : Term} (h : Step a b) : SubTy a b := of_conv (Conv.of_step h)

theorem of_steps {a b : Term} (h : Steps a b) : SubTy a b := of_conv (Conv.of_steps h)

theorem sort {s1 s2 : GlamSort} (h : s1.sub s2 = true) : SubTy (.sort s1) (.sort s2) :=
  ⟨0, .sort (.refl _) (.refl _) h⟩

theorem pi {fm1 fm2 : ResourceMode} {m : Usage} {A1 A2 B1 B2 : Term}
    (hfm : fm1.sub fm2 = true) (hA : SubTy A2 A1) (hB : SubTy B1 B2) :
    SubTy (.pi fm1 m A1 B1) (.pi fm2 m A2 B2) :=
  let ⟨n1, h1⟩ := hA
  let ⟨n2, h2⟩ := hB
  ⟨Nat.max n1 n2 + 1, .pi (.refl _) (.refl _) hfm h1 h2⟩

theorem trans {a b c : Term} (h1 : SubTy a b) (h2 : SubTy b c) : SubTy a c :=
  let ⟨n1, d1⟩ := h1
  let ⟨n2, d2⟩ := h2
  SubTyN.trans_aux (n1 + n2) (Nat.le_refl _) d1 d2

theorem ren {a b : Term} (ρ : Nat → Nat) (h : SubTy a b) :
    SubTy (Term.ren ρ a) (Term.ren ρ b) :=
  let ⟨n, d⟩ := h; ⟨n, SubTyN.ren ρ d⟩

theorem subst {a b : Term} (σ : Nat → Term) (h : SubTy a b) :
    SubTy (Term.subst σ a) (Term.subst σ b) :=
  let ⟨n, d⟩ := h; ⟨n, SubTyN.subst (σ := σ) d⟩

theorem subst0 {v a b : Term} (h : SubTy a b) : SubTy (Term.subst0 v a) (Term.subst0 v b) :=
  subst (scons v Term.var) h

-- Exact Inversion Lemmas for Stratified Subtyping

theorem sort_inv {s1 s2 : GlamSort} (h : SubTy (.sort s1) (.sort s2)) : s1.sub s2 = true := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc => rw [Conv.sort_inj hc]; exact GlamSort.sub_refl s2
  | sort ha hb hs =>
    have e1 := steps_sort_inv ha
    have e2 := steps_sort_inv hb
    cases e1; cases e2; exact hs
  | pi ha _ _ _ _ =>
    have e1 := steps_sort_inv ha; cases e1

theorem pi_inv {fm1 fm2 m1 m2 A1 A2 B1 B2}
    (h : SubTy (.pi fm1 m1 A1 B1) (.pi fm2 m2 A2 B2)) :
    fm1.sub fm2 = true ∧ m1 = m2 ∧ SubTy A2 A1 ∧ SubTy B1 B2 := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc =>
    rcases Conv.pi_inj hc with ⟨rfl, rfl, hA, hB⟩
    exact ⟨ResourceMode.sub_refl _, rfl, of_conv (Conv.symm hA), of_conv hB⟩
  | sort ha _ _ =>
    rcases steps_pi_inv ha with ⟨_, _, e, _, _⟩; cases e
  | pi ha hb hfm hA hB =>
    rcases steps_pi_inv ha with ⟨A1', B1', e1, hA1, hB1⟩
    rcases steps_pi_inv hb with ⟨A2', B2', e2, hA2, hB2⟩
    injection e1 with hfm1 hm1 hA1e hB1e
    injection e2 with hfm2 hm2 hA2e hB2e
    subst hfm1; subst hfm2; subst hm1; subst hm2
    subst hA1e; subst hB1e; subst hA2e; subst hB2e
    refine ⟨hfm, rfl, ?_, ?_⟩
    · exact trans (of_steps hA2) (trans ⟨_, hA⟩ (of_conv (Conv.symm (Conv.of_steps hA1))))
    · exact trans (of_steps hB1) (trans ⟨_, hB⟩ (of_conv (Conv.symm (Conv.of_steps hB2))))

theorem sigma_inv {m1 m2 A1 A2 B1 B2} (h : SubTy (.sigma m1 A1 B1) (.sigma m2 A2 B2)) :
    m1 = m2 ∧ Conv A1 A2 ∧ Conv B1 B2 := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.sigma_inj hc
  | sort ha _ _ => rcases steps_sigma_inv ha with ⟨_, _, e, _, _⟩; cases e
  | pi ha _ _ _ _ => rcases steps_sigma_inv ha with ⟨_, _, e, _, _⟩; cases e

theorem lazyTy_inv {A1 A2} (h : SubTy (.lazyTy A1) (.lazyTy A2)) : Conv A1 A2 := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.lazyTy_inj hc
  | sort ha _ _ => rcases steps_lazyTy_inv ha with ⟨_, e, _⟩; cases e
  | pi ha _ _ _ _ => rcases steps_lazyTy_inv ha with ⟨_, e, _⟩; cases e

theorem borrowTy_inv {A1 A2} (h : SubTy (.borrowTy A1) (.borrowTy A2)) : Conv A1 A2 := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.borrowTy_inj hc
  | sort ha _ _ => rcases steps_borrowTy_inv ha with ⟨_, e, _⟩; cases e
  | pi ha _ _ _ _ => rcases steps_borrowTy_inv ha with ⟨_, e, _⟩; cases e

theorem eqTy_inv {T1 T2 l1 l2 r1 r2} (h : SubTy (.eqTy T1 l1 r1) (.eqTy T2 l2 r2)) :
    Conv T1 T2 ∧ Conv l1 l2 ∧ Conv r1 r2 := by
  rcases h with ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.eqTy_inj hc
  | sort ha _ _ => rcases steps_eqTy_inv ha with ⟨_, _, _, e, _, _, _⟩; cases e
  | pi ha _ _ _ _ => rcases steps_eqTy_inv ha with ⟨_, _, _, e, _, _, _⟩; cases e

theorem sort_ne_pi {s fm m A B} : ¬ SubTy (.sort s) (.pi fm m A B) := by
  rintro ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.sort_ne_pi hc
  | sort _ hb _ => rcases steps_pi_inv hb with ⟨_, _, e, _, _⟩; cases e
  | pi ha _ _ _ _ => have e := steps_sort_inv ha; cases e

theorem pi_ne_sort {fm m A B s} : ¬ SubTy (.pi fm m A B) (.sort s) := by
  rintro ⟨_, d⟩
  cases d with
  | conv hc => exact Conv.sort_ne_pi (Conv.symm hc)
  | sort ha _ _ => rcases steps_pi_inv ha with ⟨_, _, e, _, _⟩; cases e
  | pi _ hb _ _ _ => have e := steps_sort_inv hb; cases e

theorem pi_ne_sigma {fm1 m1 A1 B1 m2 A2 B2} : ¬ SubTy (.pi fm1 m1 A1 B1) (.sigma m2 A2 B2) := by
  rintro ⟨_, d⟩
  cases d with
  | conv hc =>
    rcases hc with ⟨w, h1, h2⟩
    rcases steps_pi_inv h1 with ⟨_, _, rfl, _, _⟩
    rcases steps_sigma_inv h2 with ⟨_, _, e, _, _⟩; cases e
  | sort ha _ _ => rcases steps_pi_inv ha with ⟨_, _, e, _, _⟩; cases e
  | pi _ hb _ _ _ => rcases steps_sigma_inv hb with ⟨_, _, e, _, _⟩; cases e

theorem sigma_ne_pi {m1 A1 B1 fm2 m2 A2 B2} : ¬ SubTy (.sigma m1 A1 B1) (.pi fm2 m2 A2 B2) := by
  rintro ⟨_, d⟩
  cases d with
  | conv hc =>
    rcases hc with ⟨w, h1, h2⟩
    rcases steps_sigma_inv h1 with ⟨_, _, rfl, _, _⟩
    rcases steps_pi_inv h2 with ⟨_, _, e, _, _⟩; cases e
  | sort ha _ _ => rcases steps_sigma_inv ha with ⟨_, _, e, _, _⟩; cases e
  | pi ha _ _ _ _ => rcases steps_sigma_inv ha with ⟨_, _, e, _, _⟩; cases e

end SubTy

end GlamKernel
