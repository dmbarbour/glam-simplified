//! Untrusted propositional Abelian-group & exact-arithmetic proof synthesizer (`Workstream A1`).
//!
//! Replaces `glam-kernel`'s ad-hoc Abelian `def_eq` normalization with explicit, kernel-checked
//! propositional `Eq` proof terms built strictly from:
//! - `Term::Refl`
//! - `BuiltinId::EqSubst` / `BuiltinId::EqSubstProp` (subsingleton `Eq` transport, erased at runtime)
//! - Six sound modular two's-complement axioms (`IntAddComm`, `IntAddAssoc`, `IntAddZero`,
//!   `IntSubEqAddNeg`, `IntAddNegCancel`, `IntExactEqWrap`), each a 1-line `BitVec` theorem in Lean 4.
//!
//! Because `glam-kernel` type-checks every synthesized term structurally, bugs in this module can
//! never compromise soundness — they can only fail to synthesize a proof.

use glam_kernel::{
    BuiltinId, Env, GlobalKey, IntKind, PrimOp, ResourceMode, Sort, Term, Usage, WrapArithOp,
    def_eq_with_locals, infer_with_locals, whnf,
};

const WHNF_FUEL: usize = 512;
const MAX_ABELIAN_ITEMS: usize = 64;
const MAX_DIFF_DEPTH: usize = 32;
const MAX_REWRITES: usize = 32;
const MAX_SYNTH_NODES: usize = 16_384;

/// Iterative `O(1)`-stack weighted AST node counter (capped at `cap + 1`) so proof synthesis
/// charges actual synthesized term volume against its shared budget (`R15-S2-01`).
fn term_node_weight_capped(term: &Term, cap: usize) -> usize {
    let mut weight = 0usize;
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        let extra = match cur {
            Term::StrVal(s) => s.len() / 64,
            Term::BytesVal(b) => b.len() / 64,
            _ => 0,
        };
        weight = weight.saturating_add(1).saturating_add(extra);
        if weight > cap {
            return cap.saturating_add(1);
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
    weight
}

#[inline]
fn charge_budget(budget: &mut usize, cost: usize) -> Option<()> {
    *budget = budget.checked_sub(cost)?;
    Some(())
}

/// Return the canonical kernel type declaration for any proof builtin.
pub fn proof_builtin_decl(b: BuiltinId) -> Option<Term> {
    let any_val0 = Term::val_sort(0, ResourceMode::LINEAR_UNIQUE);
    match b {
        // Π (0 A : Val(0, LIN_UNIQ)) (0 P : (0 _ : A) -> Val(0, LIN_UNIQ)) (0 x : A) (0 y : A)
        //   (0 pf : Eq A x y) (1 v : P x) -> P y
        BuiltinId::EqSubst => {
            let p_ty = Term::pi(Usage::Zero, Term::Var(0), any_val0.clone());
            let ty = Term::pi(
                Usage::Zero,
                any_val0,
                Term::pi(
                    Usage::Zero,
                    p_ty,
                    Term::pi(
                        Usage::Zero,
                        Term::Var(1),
                        Term::pi(
                            Usage::Zero,
                            Term::Var(2),
                            Term::pi(
                                Usage::Zero,
                                Term::eq(Term::Var(3), Term::Var(1), Term::Var(0)),
                                Term::pi(
                                    Usage::One,
                                    Term::app(Term::Var(3), Term::Var(2)),
                                    Term::app(Term::Var(4), Term::Var(2)),
                                ),
                            ),
                        ),
                    ),
                ),
            );
            Some(ty)
        }
        // Π (0 A : Val(0, LIN_UNIQ)) (0 P : (0 _ : A) -> Prop) (0 x : A) (0 y : A)
        //   (0 pf : Eq A x y) (0 v : P x) -> P y
        BuiltinId::EqSubstProp => {
            let p_ty = Term::pi(Usage::Zero, Term::Var(0), Term::prop());
            let ty = Term::pi(
                Usage::Zero,
                any_val0,
                Term::pi(
                    Usage::Zero,
                    p_ty,
                    Term::pi(
                        Usage::Zero,
                        Term::Var(1),
                        Term::pi(
                            Usage::Zero,
                            Term::Var(2),
                            Term::pi(
                                Usage::Zero,
                                Term::eq(Term::Var(3), Term::Var(1), Term::Var(0)),
                                Term::pi(
                                    Usage::Zero,
                                    Term::app(Term::Var(3), Term::Var(2)),
                                    Term::app(Term::Var(4), Term::Var(2)),
                                ),
                            ),
                        ),
                    ),
                ),
            );
            Some(ty)
        }
        // `Quot : Π (0 A : Type 0) (0 r : (0 _ : A) -> (0 _ : A) -> Prop) -> Type 0`
        BuiltinId::Quot => {
            let rel_ty = Term::pi(
                Usage::Zero,
                Term::Var(0),
                Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
            );
            Some(Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(Usage::Zero, rel_ty, Term::type_u(0)),
            ))
        }
        // `QuotMk : Π (0 A : Type 0) (0 r : A -> A -> Prop) (ω a : A) -> Quot A r`
        BuiltinId::QuotMk => {
            let rel_ty = Term::pi(
                Usage::Zero,
                Term::Var(0),
                Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
            );
            let quot_ar = app_n(
                Term::builtin(BuiltinId::Quot),
                &[Term::Var(2), Term::Var(1)],
            );
            Some(Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(
                    Usage::Zero,
                    rel_ty,
                    Term::pi(Usage::Many, Term::Var(1), quot_ar),
                ),
            ))
        }
        // `QuotLift : Π (0 A : Type 0) (0 r : A -> A -> Prop) (0 B : Comp 0)
        //              (ω f : (ω _ : A) -> B)
        //              (0 h : Π (0 a b : A) (0 p : r a b), Eq B (f a) (f b))
        //              (ω q : Quot A r) -> B`
        BuiltinId::QuotLift => {
            let rel_ty = Term::pi(
                Usage::Zero,
                Term::Var(0),
                Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
            );
            let f_ty = Term::pi(Usage::Many, Term::Var(2), Term::Var(1));
            let h_ty = Term::pi(
                Usage::Zero,
                Term::Var(3),
                Term::pi(
                    Usage::Zero,
                    Term::Var(4),
                    Term::pi(
                        Usage::Zero,
                        app_n(Term::Var(4), &[Term::Var(1), Term::Var(0)]),
                        Term::eq(
                            Term::Var(4),
                            Term::app(Term::Var(3), Term::Var(2)),
                            Term::app(Term::Var(3), Term::Var(1)),
                        ),
                    ),
                ),
            );
            let quot_ar = app_n(
                Term::builtin(BuiltinId::Quot),
                &[Term::Var(4), Term::Var(3)],
            );
            Some(Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(
                    Usage::Zero,
                    rel_ty,
                    Term::pi(
                        Usage::Zero,
                        Term::comp_sort(0),
                        Term::pi(
                            Usage::Many,
                            f_ty,
                            Term::pi(
                                Usage::Zero,
                                h_ty,
                                Term::pi(Usage::Many, quot_ar, Term::Var(3)),
                            ),
                        ),
                    ),
                ),
            ))
        }
        // `QuotInd : Π (0 A : Type 0) (0 r : A -> A -> Prop) (0 P : (0 _ : Quot A r) -> Prop)
        //             (0 h : Π (0 a : A), P (QuotMk A r a)) (0 q : Quot A r) -> P q`
        BuiltinId::QuotInd => {
            let rel_ty = Term::pi(
                Usage::Zero,
                Term::Var(0),
                Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
            );
            let p_ty = Term::pi(
                Usage::Zero,
                app_n(
                    Term::builtin(BuiltinId::Quot),
                    &[Term::Var(1), Term::Var(0)],
                ),
                Term::prop(),
            );
            let h_ty = Term::pi(
                Usage::Zero,
                Term::Var(2),
                Term::app(
                    Term::Var(1),
                    app_n(
                        Term::builtin(BuiltinId::QuotMk),
                        &[Term::Var(3), Term::Var(2), Term::Var(0)],
                    ),
                ),
            );
            let quot_ar = app_n(
                Term::builtin(BuiltinId::Quot),
                &[Term::Var(3), Term::Var(2)],
            );
            Some(Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(
                    Usage::Zero,
                    rel_ty,
                    Term::pi(
                        Usage::Zero,
                        p_ty,
                        Term::pi(
                            Usage::Zero,
                            h_ty,
                            Term::pi(Usage::Zero, quot_ar, Term::app(Term::Var(2), Term::Var(0))),
                        ),
                    ),
                ),
            ))
        }
        // `QuotSound : Π (0 A : Type 0) (0 r : A -> A -> Prop) (0 a b : A) (0 h : r a b)
        //               -> Eq (Quot A r) (QuotMk A r a) (QuotMk A r b)`
        BuiltinId::QuotSound => {
            let rel_ty = Term::pi(
                Usage::Zero,
                Term::Var(0),
                Term::pi(Usage::Zero, Term::Var(1), Term::prop()),
            );
            let quot_ar = app_n(
                Term::builtin(BuiltinId::Quot),
                &[Term::Var(4), Term::Var(3)],
            );
            let mk_a = app_n(
                Term::builtin(BuiltinId::QuotMk),
                &[Term::Var(4), Term::Var(3), Term::Var(2)],
            );
            let mk_b = app_n(
                Term::builtin(BuiltinId::QuotMk),
                &[Term::Var(4), Term::Var(3), Term::Var(1)],
            );
            Some(Term::pi(
                Usage::Zero,
                Term::type_u(0),
                Term::pi(
                    Usage::Zero,
                    rel_ty,
                    Term::pi(
                        Usage::Zero,
                        Term::Var(1),
                        Term::pi(
                            Usage::Zero,
                            Term::Var(2),
                            Term::pi(
                                Usage::Zero,
                                app_n(Term::Var(2), &[Term::Var(1), Term::Var(0)]),
                                Term::eq(quot_ar, mk_a, mk_b),
                            ),
                        ),
                    ),
                ),
            ))
        }
        // `FunExt` (`m = Many`) / `FunExtZero` (`m = Zero`):
        // `Π (0 A : Comp 0) (0 B : (0 _ : A) -> Comp 0)
        //   (0 f g : Π (m x : A), B x)
        //   (0 h : Π (0 x : A), Eq (B x) (f x) (g x))
        //   -> Eq (Π (m x : A), B x) f g`
        BuiltinId::FunExt | BuiltinId::FunExtZero => {
            let fm = if b == BuiltinId::FunExt {
                Usage::Many
            } else {
                Usage::Zero
            };
            let b_ty = Term::pi(Usage::Zero, Term::Var(0), Term::comp_sort(0));
            let f_ty = Term::pi(fm, Term::Var(1), Term::app(Term::Var(1), Term::Var(0)));
            let g_ty = Term::pi(fm, Term::Var(2), Term::app(Term::Var(2), Term::Var(0)));
            let h_ty = Term::pi(
                Usage::Zero,
                Term::Var(3),
                Term::eq(
                    Term::app(Term::Var(3), Term::Var(0)),
                    Term::app(Term::Var(2), Term::Var(0)),
                    Term::app(Term::Var(1), Term::Var(0)),
                ),
            );
            let fn_ty = Term::pi(fm, Term::Var(4), Term::app(Term::Var(4), Term::Var(0)));
            Some(Term::pi(
                Usage::Zero,
                Term::comp_sort(0),
                Term::pi(
                    Usage::Zero,
                    b_ty,
                    Term::pi(
                        Usage::Zero,
                        f_ty,
                        Term::pi(
                            Usage::Zero,
                            g_ty,
                            Term::pi(
                                Usage::Zero,
                                h_ty,
                                Term::eq(fn_ty, Term::Var(2), Term::Var(1)),
                            ),
                        ),
                    ),
                ),
            ))
        }
        // ∀ (0 x y : K). Eq K (x + y) (y + x)
        BuiltinId::IntAddComm(k) => {
            let kt = Term::IntTy(k);
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::pi(
                    Usage::Zero,
                    kt.clone(),
                    Term::eq(
                        kt,
                        add_wrap(k, Term::Var(1), Term::Var(0)),
                        add_wrap(k, Term::Var(0), Term::Var(1)),
                    ),
                ),
            );
            Some(ty)
        }
        // ∀ (0 x y z : K). Eq K ((x + y) + z) (x + (y + z))
        BuiltinId::IntAddAssoc(k) => {
            let kt = Term::IntTy(k);
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::pi(
                    Usage::Zero,
                    kt.clone(),
                    Term::pi(
                        Usage::Zero,
                        kt.clone(),
                        Term::eq(
                            kt,
                            add_wrap(k, add_wrap(k, Term::Var(2), Term::Var(1)), Term::Var(0)),
                            add_wrap(k, Term::Var(2), add_wrap(k, Term::Var(1), Term::Var(0))),
                        ),
                    ),
                ),
            );
            Some(ty)
        }
        // ∀ (0 x : K). Eq K (0 + x) x
        BuiltinId::IntAddZero(k) => {
            let kt = Term::IntTy(k);
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::eq(
                    kt,
                    add_wrap(k, Term::IntVal(k, 0), Term::Var(0)),
                    Term::Var(0),
                ),
            );
            Some(ty)
        }
        // ∀ (0 x y : K). Eq K (x - y) (x + (0 - y))
        BuiltinId::IntSubEqAddNeg(k) => {
            let kt = Term::IntTy(k);
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::pi(
                    Usage::Zero,
                    kt.clone(),
                    Term::eq(
                        kt,
                        sub_wrap(k, Term::Var(1), Term::Var(0)),
                        add_wrap(k, Term::Var(1), neg_wrap(k, Term::Var(0))),
                    ),
                ),
            );
            Some(ty)
        }
        // ∀ (0 x : K). Eq K (x + (0 - x)) 0
        BuiltinId::IntAddNegCancel(k) => {
            let kt = Term::IntTy(k);
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::eq(
                    kt,
                    add_wrap(k, Term::Var(0), neg_wrap(k, Term::Var(0))),
                    Term::IntVal(k, 0),
                ),
            );
            Some(ty)
        }
        // ∀ (0 x y : K) (0 pf : Eq Bool (ok x y) true). Eq K (exact x y pf) (wrap x y)
        BuiltinId::IntExactEqWrap(k, wop) => {
            let op = wop.as_arith_op();
            let wrap_op = match wop {
                WrapArithOp::Add => PrimOp::IntAddWrap(k),
                WrapArithOp::Sub => PrimOp::IntSubWrap(k),
                WrapArithOp::Mul => PrimOp::IntMulWrap(k),
            };
            let kt = Term::IntTy(k);
            let ok_ty = Term::eq(
                Term::BoolTy,
                Term::prim(PrimOp::IntArithOk(k, op), vec![Term::Var(1), Term::Var(0)]),
                Term::BoolVal(true),
            );
            let ty = Term::pi(
                Usage::Zero,
                kt.clone(),
                Term::pi(
                    Usage::Zero,
                    kt.clone(),
                    Term::pi(
                        Usage::Zero,
                        ok_ty,
                        Term::eq(
                            kt,
                            Term::prim(
                                PrimOp::IntExact(k, op),
                                vec![Term::Var(2), Term::Var(1), Term::Var(0)],
                            ),
                            Term::prim(wrap_op, vec![Term::Var(2), Term::Var(1)]),
                        ),
                    ),
                ),
            );
            Some(ty)
        }
        _ => None,
    }
}

fn insert_proof_builtin_with_deps(env: &mut Env, b: BuiltinId) {
    if !b.is_proof_builtin() || env.get(&GlobalKey::Builtin(b)).is_some() {
        return;
    }
    match b {
        BuiltinId::QuotMk | BuiltinId::QuotLift => {
            insert_proof_builtin_with_deps(env, BuiltinId::Quot);
        }
        BuiltinId::QuotInd | BuiltinId::QuotSound => {
            insert_proof_builtin_with_deps(env, BuiltinId::Quot);
            insert_proof_builtin_with_deps(env, BuiltinId::QuotMk);
        }
        _ => {}
    }
    if let Some(ty) = proof_builtin_decl(b) {
        env.insert_opaque(b, ty);
    }
}

/// Insert declarations into `env` ONLY for proof builtins actually referenced inside `term`
/// (iterative `O(1)` stack; zero allocation when `term` mentions no proof builtins).
pub fn collect_used_proof_builtins(term: &Term, out: &mut std::collections::BTreeSet<BuiltinId>) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if let Term::Global(GlobalKey::Builtin(b)) = cur {
            out.insert(*b);
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
}

pub fn insert_proof_builtins(env: &mut Env, builtins: &[BuiltinId]) {
    for &b in builtins {
        insert_proof_builtin_with_deps(env, b);
    }
}

pub fn insert_used_proof_builtins(env: &mut Env, term: &Term) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if let Term::Global(GlobalKey::Builtin(b)) = cur {
            insert_proof_builtin_with_deps(env, *b);
        }
        let _ = cur.try_visit_children(&mut |_, c| {
            stack.push(c);
            Ok::<(), ()>(())
        });
    }
}

/// Insert all proof builtins referenced by `term` into `env` (for `ObjTerm` before lowering).
pub fn insert_used_obj_proof_builtins(env: &mut Env, term: &crate::ast::ObjTerm) {
    let mut stack = vec![term];
    let mut children = Vec::new();
    while let Some(cur) = stack.pop() {
        if let crate::ast::ObjTerm::Builtin(b) = cur {
            insert_proof_builtin_with_deps(env, *b);
        }
        crate::ast::push_obj_children(cur, &mut children);
        stack.extend(children.iter().copied());
    }
}

#[inline]
fn add_wrap(k: IntKind, a: Term, b: Term) -> Term {
    Term::prim(PrimOp::IntAddWrap(k), vec![a, b])
}

#[inline]
fn sub_wrap(k: IntKind, a: Term, b: Term) -> Term {
    Term::prim(PrimOp::IntSubWrap(k), vec![a, b])
}

#[inline]
fn neg_wrap(k: IntKind, a: Term) -> Term {
    sub_wrap(k, Term::IntVal(k, 0), a)
}

fn app_n(mut head: Term, args: &[Term]) -> Term {
    for a in args {
        head = Term::app(head, a.clone());
    }
    head
}

fn eq_subst(ty_a: Term, motive: Term, x: Term, y: Term, pf: Term, v: Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::EqSubst),
        &[ty_a, motive, x, y, pf, v],
    )
}

fn eq_subst_prop(ty_a: Term, motive: Term, x: Term, y: Term, pf: Term, v: Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::EqSubstProp),
        &[ty_a, motive, x, y, pf, v],
    )
}

fn eq_symm(ty: &Term, x: &Term, y: &Term, pf: Term) -> Term {
    if matches!(pf, Term::Refl { .. }) {
        return Term::refl(ty.clone(), x.clone());
    }
    let motive = Term::lam(
        Usage::Zero,
        ty.clone(),
        Term::eq(ty.shift(1, 0), Term::Var(0), x.shift(1, 0)),
    );
    eq_subst_prop(
        ty.clone(),
        motive,
        x.clone(),
        y.clone(),
        pf,
        Term::refl(ty.clone(), x.clone()),
    )
}

fn eq_trans(ty: &Term, x: &Term, y: &Term, z: &Term, p1: Term, p2: Term) -> Term {
    if matches!(p1, Term::Refl { .. }) {
        return p2;
    }
    if matches!(p2, Term::Refl { .. }) {
        return p1;
    }
    let motive = Term::lam(
        Usage::Zero,
        ty.clone(),
        Term::eq(ty.shift(1, 0), x.shift(1, 0), Term::Var(0)),
    );
    eq_subst_prop(ty.clone(), motive, y.clone(), z.clone(), p2, p1)
}

/// Combine a sequence of `(next_term, step_proof)` rewrites from `start` into a balanced
/// binary tree of `eq_trans` applications so AST depth stays `O(log N)` (well under `MAX_NON_LET_DEPTH = 128`).
fn eq_trans_chain(ty: &Term, start: &Term, steps: &[(Term, Term)]) -> Term {
    match steps {
        [] => Term::refl(ty.clone(), start.clone()),
        [(_, p)] => p.clone(),
        _ => {
            let mid = steps.len() / 2;
            let left = eq_trans_chain(ty, start, &steps[..mid]);
            let mid_term = &steps[mid - 1].0;
            let right = eq_trans_chain(ty, mid_term, &steps[mid..]);
            let end_term = &steps.last().unwrap().0;
            eq_trans(ty, start, mid_term, end_term, left, right)
        }
    }
}

/// Congruence `Eq ty_b (ctx[x]) (ctx[y])` where `ctx_hole` is already shifted by `+1` with `Var(0)` at the hole.
fn eq_congr_1(
    ty_a: &Term,
    ty_b: &Term,
    ctx_hole: Term,
    fx: &Term,
    x: &Term,
    y: &Term,
    pf: Term,
) -> Term {
    if matches!(pf, Term::Refl { .. }) {
        return Term::refl(ty_b.clone(), fx.clone());
    }
    let motive = Term::lam(
        Usage::Zero,
        ty_a.clone(),
        Term::eq(ty_b.shift(1, 0), fx.shift(1, 0), ctx_hole),
    );
    eq_subst_prop(
        ty_a.clone(),
        motive,
        x.clone(),
        y.clone(),
        pf,
        Term::refl(ty_b.clone(), fx.clone()),
    )
}

fn congr_add_left(k: IntKind, a: &Term, b: &Term, r: &Term, pf: Term) -> Term {
    let kt = Term::IntTy(k);
    let hole = add_wrap(k, Term::Var(0), r.shift(1, 0));
    let fx = add_wrap(k, a.clone(), r.clone());
    eq_congr_1(&kt, &kt, hole, &fx, a, b, pf)
}

fn congr_add_right(k: IntKind, l: &Term, a: &Term, b: &Term, pf: Term) -> Term {
    let kt = Term::IntTy(k);
    let hole = add_wrap(k, l.shift(1, 0), Term::Var(0));
    let fx = add_wrap(k, l.clone(), a.clone());
    eq_congr_1(&kt, &kt, hole, &fx, a, b, pf)
}

fn congr_neg(k: IntKind, a: &Term, b: &Term, pf: Term) -> Term {
    let kt = Term::IntTy(k);
    let hole = neg_wrap(k, Term::Var(0));
    let fx = neg_wrap(k, a.clone());
    eq_congr_1(&kt, &kt, hole, &fx, a, b, pf)
}

fn ax_add_comm(k: IntKind, x: &Term, y: &Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::IntAddComm(k)),
        &[x.clone(), y.clone()],
    )
}

fn ax_add_assoc(k: IntKind, x: &Term, y: &Term, z: &Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::IntAddAssoc(k)),
        &[x.clone(), y.clone(), z.clone()],
    )
}

fn ax_add_zero(k: IntKind, x: &Term) -> Term {
    Term::app(Term::builtin(BuiltinId::IntAddZero(k)), x.clone())
}

fn ax_sub_def(k: IntKind, x: &Term, y: &Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::IntSubEqAddNeg(k)),
        &[x.clone(), y.clone()],
    )
}

fn ax_add_neg_cancel(k: IntKind, x: &Term) -> Term {
    Term::app(Term::builtin(BuiltinId::IntAddNegCancel(k)), x.clone())
}

fn ax_exact_eq_wrap(k: IntKind, op: WrapArithOp, x: &Term, y: &Term, pf: &Term) -> Term {
    app_n(
        Term::builtin(BuiltinId::IntExactEqWrap(k, op)),
        &[x.clone(), y.clone(), pf.clone()],
    )
}

/// `x + 0 == x`
fn lemma_add_zero_right(k: IntKind, x: &Term) -> Term {
    let kt = Term::IntTy(k);
    let z = Term::IntVal(k, 0);
    let xz = add_wrap(k, x.clone(), z.clone());
    let zx = add_wrap(k, z, x.clone());
    eq_trans(
        &kt,
        &xz,
        &zx,
        x,
        ax_add_comm(k, x, &Term::IntVal(k, 0)),
        ax_add_zero(k, x),
    )
}

/// `(0 - x) + x == 0`
fn lemma_neg_add_cancel(k: IntKind, x: &Term) -> Term {
    let kt = Term::IntTy(k);
    let nx = neg_wrap(k, x.clone());
    let lhs = add_wrap(k, nx.clone(), x.clone());
    let mid = add_wrap(k, x.clone(), nx.clone());
    let z = Term::IntVal(k, 0);
    eq_trans(
        &kt,
        &lhs,
        &mid,
        &z,
        ax_add_comm(k, &nx, x),
        ax_add_neg_cancel(k, x),
    )
}

/// `0 - (0 - x) == x`
fn lemma_neg_neg(k: IntKind, x: &Term) -> Term {
    let kt = Term::IntTy(k);
    let z = Term::IntVal(k, 0);
    let nx = neg_wrap(k, x.clone());
    let nnx = neg_wrap(k, nx.clone());
    let z_nnx = add_wrap(k, z.clone(), nnx.clone());
    let x_nx = add_wrap(k, x.clone(), nx.clone());
    let l_assoc = add_wrap(k, x_nx.clone(), nnx.clone());
    let r_assoc = add_wrap(k, x.clone(), add_wrap(k, nx.clone(), nnx.clone()));
    let x_z = add_wrap(k, x.clone(), z.clone());

    let p1 = eq_symm(&kt, &z_nnx, &nnx, ax_add_zero(k, &nnx));
    let p2 = congr_add_left(
        k,
        &z,
        &x_nx,
        &nnx,
        eq_symm(&kt, &x_nx, &z, ax_add_neg_cancel(k, x)),
    );
    let p3 = ax_add_assoc(k, x, &nx, &nnx);
    let p4 = congr_add_right(
        k,
        x,
        &add_wrap(k, nx.clone(), nnx.clone()),
        &z,
        ax_add_neg_cancel(k, &nx),
    );
    let p5 = lemma_add_zero_right(k, x);

    let p = eq_trans(&kt, &nnx, &z_nnx, &l_assoc, p1, p2);
    let p = eq_trans(&kt, &nnx, &l_assoc, &r_assoc, p, p3);
    let p = eq_trans(&kt, &nnx, &r_assoc, &x_z, p, p4);
    eq_trans(&kt, &nnx, &x_z, x, p, p5)
}

/// `0 - (x + y) == (0 - x) + (0 - y)`
fn lemma_neg_add(k: IntKind, x: &Term, y: &Term) -> Term {
    let kt = Term::IntTy(k);
    let z = Term::IntVal(k, 0);
    let nx = neg_wrap(k, x.clone());
    let ny = neg_wrap(k, y.clone());
    let xy = add_wrap(k, x.clone(), y.clone());
    let yx = add_wrap(k, y.clone(), x.clone());
    let nxy = neg_wrap(k, xy.clone());
    let nx_ny = add_wrap(k, nx.clone(), ny.clone());

    // First prove `pf_sum_zero : (nx + ny) + (x + y) == 0`
    let s0 = add_wrap(k, nx_ny.clone(), xy.clone());
    let s1 = add_wrap(k, nx.clone(), add_wrap(k, ny.clone(), xy.clone()));
    let s2 = add_wrap(k, nx.clone(), add_wrap(k, ny.clone(), yx.clone()));
    let ny_y = add_wrap(k, ny.clone(), y.clone());
    let s3 = add_wrap(k, nx.clone(), add_wrap(k, ny_y.clone(), x.clone()));
    let s4 = add_wrap(k, nx.clone(), add_wrap(k, z.clone(), x.clone()));
    let s5 = add_wrap(k, nx.clone(), x.clone());

    let q1 = ax_add_assoc(k, &nx, &ny, &xy);
    let q2 = congr_add_right(
        k,
        &nx,
        &add_wrap(k, ny.clone(), xy.clone()),
        &add_wrap(k, ny.clone(), yx.clone()),
        congr_add_right(k, &ny, &xy, &yx, ax_add_comm(k, x, y)),
    );
    let q3 = congr_add_right(
        k,
        &nx,
        &add_wrap(k, ny.clone(), yx.clone()),
        &add_wrap(k, ny_y.clone(), x.clone()),
        eq_symm(
            &kt,
            &add_wrap(k, ny_y.clone(), x.clone()),
            &add_wrap(k, ny.clone(), yx.clone()),
            ax_add_assoc(k, &ny, y, x),
        ),
    );
    let q4 = congr_add_right(
        k,
        &nx,
        &add_wrap(k, ny_y.clone(), x.clone()),
        &add_wrap(k, z.clone(), x.clone()),
        congr_add_left(k, &ny_y, &z, x, lemma_neg_add_cancel(k, y)),
    );
    let q5 = congr_add_right(
        k,
        &nx,
        &add_wrap(k, z.clone(), x.clone()),
        x,
        ax_add_zero(k, x),
    );
    let q6 = lemma_neg_add_cancel(k, x);

    let pf_sz = eq_trans(&kt, &s0, &s1, &s2, q1, q2);
    let pf_sz = eq_trans(&kt, &s0, &s2, &s3, pf_sz, q3);
    let pf_sz = eq_trans(&kt, &s0, &s3, &s4, pf_sz, q4);
    let pf_sz = eq_trans(&kt, &s0, &s4, &s5, pf_sz, q5);
    let pf_sz = eq_trans(&kt, &s0, &s5, &z, pf_sz, q6);

    // Now `nxy == 0 + nxy == ((nx + ny) + (x + y)) + nxy == (nx + ny) + ((x + y) + nxy) == (nx + ny) + 0 == nx + ny`
    let t1 = add_wrap(k, z.clone(), nxy.clone());
    let t2 = add_wrap(k, s0.clone(), nxy.clone());
    let t3 = add_wrap(k, nx_ny.clone(), add_wrap(k, xy.clone(), nxy.clone()));
    let t4 = add_wrap(k, nx_ny.clone(), z.clone());

    let r1 = eq_symm(&kt, &t1, &nxy, ax_add_zero(k, &nxy));
    let r2 = congr_add_left(k, &z, &s0, &nxy, eq_symm(&kt, &s0, &z, pf_sz));
    let r3 = ax_add_assoc(k, &nx_ny, &xy, &nxy);
    let r4 = congr_add_right(
        k,
        &nx_ny,
        &add_wrap(k, xy.clone(), nxy.clone()),
        &z,
        ax_add_neg_cancel(k, &xy),
    );
    let r5 = lemma_add_zero_right(k, &nx_ny);

    let p = eq_trans(&kt, &nxy, &t1, &t2, r1, r2);
    let p = eq_trans(&kt, &nxy, &t2, &t3, p, r3);
    let p = eq_trans(&kt, &nxy, &t3, &t4, p, r4);
    eq_trans(&kt, &nxy, &t4, &nx_ny, p, r5)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Const(u64),
    Pos(usize),
    Neg(usize),
}

struct AbelianProver<'a> {
    env: &'a Env,
    locals: &'a [(Usage, Term)],
    k: IntKind,
    atoms: Vec<Term>,
    atom_weights: Vec<usize>,
    budget: &'a mut usize,
}

impl<'a> AbelianProver<'a> {
    fn new(env: &'a Env, locals: &'a [(Usage, Term)], k: IntKind, budget: &'a mut usize) -> Self {
        Self {
            env,
            locals,
            k,
            atoms: Vec::new(),
            atom_weights: Vec::new(),
            budget,
        }
    }

    fn charge(&mut self, n: usize) -> Option<()> {
        charge_budget(self.budget, n)
    }

    fn item_weight(&self, item: Item) -> usize {
        match item {
            Item::Const(_) => 1,
            Item::Pos(id) => self.atom_weights[id],
            Item::Neg(id) => self.atom_weights[id].saturating_add(2),
        }
    }

    fn items_weight(&self, items: &[Item]) -> usize {
        if items.is_empty() {
            return 1;
        }
        items.iter().fold(0usize, |acc, &it| {
            acc.saturating_add(self.item_weight(it)).saturating_add(1)
        })
    }

    fn intern_atom(&mut self, t: Term) -> Option<usize> {
        let cap = (*self.budget).min(MAX_SYNTH_NODES / 4);
        let w = term_node_weight_capped(&t, cap);
        if w > cap {
            return None;
        }
        self.charge(w)?;
        for (i, a) in self.atoms.iter().enumerate() {
            if def_eq_with_locals(self.env, self.locals, a, &t).unwrap_or(false) {
                return Some(i);
            }
        }
        if self.atoms.len() >= MAX_ABELIAN_ITEMS {
            return None;
        }
        let id = self.atoms.len();
        self.atoms.push(t);
        self.atom_weights.push(w);
        Some(id)
    }

    fn item_term(&self, item: Item) -> Term {
        match item {
            Item::Const(c) => Term::IntVal(self.k, c),
            Item::Pos(id) => self.atoms[id].clone(),
            Item::Neg(id) => neg_wrap(self.k, self.atoms[id].clone()),
        }
    }

    fn sum_term(&self, items: &[Item]) -> Term {
        match items {
            [] => Term::IntVal(self.k, 0),
            [u] => self.item_term(*u),
            [u, rest @ ..] => add_wrap(self.k, self.item_term(*u), self.sum_term(rest)),
        }
    }

    fn refl_sum(&self, items: &[Item]) -> Term {
        Term::refl(Term::IntTy(self.k), self.sum_term(items))
    }

    /// Prove `sum(a) + sum(b) == sum(a ++ b)`.
    fn append_proof(&mut self, a: &[Item], b: &[Item]) -> Option<Term> {
        let wa = self.items_weight(a);
        let wb = self.items_weight(b);
        self.charge(wa.saturating_add(wb).saturating_mul(6).saturating_add(4))?;
        let kt = Term::IntTy(self.k);
        if a.is_empty() {
            return Some(ax_add_zero(self.k, &self.sum_term(b)));
        }
        if b.is_empty() {
            return Some(lemma_add_zero_right(self.k, &self.sum_term(a)));
        }
        if a.len() == 1 {
            return Some(Term::refl(
                kt,
                add_wrap(self.k, self.item_term(a[0]), self.sum_term(b)),
            ));
        }
        let u = self.item_term(a[0]);
        let rest_a = &a[1..];
        let sa = self.sum_term(rest_a);
        let sb = self.sum_term(b);
        let mut combined = Vec::with_capacity(rest_a.len() + b.len());
        combined.extend_from_slice(rest_a);
        combined.extend_from_slice(b);
        let sab = self.sum_term(&combined);

        let lhs = add_wrap(self.k, add_wrap(self.k, u.clone(), sa.clone()), sb.clone());
        let mid = add_wrap(self.k, u.clone(), add_wrap(self.k, sa.clone(), sb.clone()));
        let rhs = add_wrap(self.k, u.clone(), sab.clone());

        let p1 = ax_add_assoc(self.k, &u, &sa, &sb);
        let p_rec = self.append_proof(rest_a, b)?;
        let p2 = congr_add_right(self.k, &u, &add_wrap(self.k, sa, sb), &sab, p_rec);
        Some(eq_trans(&kt, &lhs, &mid, &rhs, p1, p2))
    }

    /// Flatten `t` into `items` with a proof `Eq K t (sum(items))`.
    fn flatten_pos(&mut self, t: &Term, depth: usize) -> Option<(Vec<Item>, Term)> {
        self.charge(4)?;
        if depth == 0 {
            return None;
        }
        let kt = Term::IntTy(self.k);
        let w = whnf(self.env, t, WHNF_FUEL).ok()?;
        match &w {
            Term::IntVal(k2, v) if *k2 == self.k => {
                let n = self.k.normalize(*v);
                if n == 0 {
                    Some((vec![], Term::refl(kt, Term::IntVal(self.k, 0))))
                } else {
                    Some((
                        vec![Item::Const(n)],
                        Term::refl(kt, Term::IntVal(self.k, n)),
                    ))
                }
            }
            Term::PrimOp {
                op: PrimOp::IntExact(k2, op),
                args,
            } if *k2 == self.k && args.len() == 3 && WrapArithOp::from_arith_op(*op).is_some() => {
                let wop = WrapArithOp::from_arith_op(*op).unwrap();
                let wrap_op = match wop {
                    WrapArithOp::Add => PrimOp::IntAddWrap(self.k),
                    WrapArithOp::Sub => PrimOp::IntSubWrap(self.k),
                    WrapArithOp::Mul => PrimOp::IntMulWrap(self.k),
                };
                let wrapped = Term::prim(wrap_op, vec![args[0].clone(), args[1].clone()]);
                let p0 = ax_exact_eq_wrap(self.k, wop, &args[0], &args[1], &args[2]);
                if wop == WrapArithOp::Mul {
                    let id = self.intern_atom(wrapped.clone())?;
                    return Some((vec![Item::Pos(id)], p0));
                }
                let (items, p1) = self.flatten_pos(&wrapped, depth - 1)?;
                let target = self.sum_term(&items);
                Some((items, eq_trans(&kt, &w, &wrapped, &target, p0, p1)))
            }
            Term::PrimOp {
                op: PrimOp::IntAddWrap(k2),
                args,
            } if *k2 == self.k && args.len() == 2 => {
                let (la, pa) = self.flatten_pos(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_pos(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
                let w_comb = self
                    .items_weight(&la)
                    .saturating_add(self.items_weight(&lb));
                self.charge(w_comb.saturating_mul(8).saturating_add(8))?;
                let sa = self.sum_term(&la);
                let sb = self.sum_term(&lb);
                let p_l = congr_add_left(self.k, &args[0], &sa, &args[1], pa);
                let p_r = congr_add_right(self.k, &sa, &args[1], &sb, pb);
                let p_app = self.append_proof(&la, &lb)?;
                let mut combined = la;
                combined.extend(lb);
                let s_comb = self.sum_term(&combined);
                let m1 = add_wrap(self.k, sa.clone(), args[1].clone());
                let m2 = add_wrap(self.k, sa, sb);
                let p = eq_trans(&kt, &w, &m1, &m2, p_l, p_r);
                Some((combined, eq_trans(&kt, &w, &m2, &s_comb, p, p_app)))
            }
            Term::PrimOp {
                op: PrimOp::IntSubWrap(k2),
                args,
            } if *k2 == self.k && args.len() == 2 => {
                if let Term::IntVal(kz, vz) = args[0]
                    && kz == self.k
                    && self.k.normalize(vz) == 0
                {
                    return self.flatten_neg(&args[1], depth - 1);
                }
                let p0 = ax_sub_def(self.k, &args[0], &args[1]);
                let neg_b = neg_wrap(self.k, args[1].clone());
                let add_form = add_wrap(self.k, args[0].clone(), neg_b.clone());
                let (la, pa) = self.flatten_pos(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_neg(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
                let w_comb = self
                    .items_weight(&la)
                    .saturating_add(self.items_weight(&lb));
                self.charge(w_comb.saturating_mul(10).saturating_add(12))?;
                let sa = self.sum_term(&la);
                let sb = self.sum_term(&lb);
                let p_l = congr_add_left(self.k, &args[0], &sa, &neg_b, pa);
                let p_r = congr_add_right(self.k, &sa, &neg_b, &sb, pb);
                let p_app = self.append_proof(&la, &lb)?;
                let mut combined = la;
                combined.extend(lb);
                let s_comb = self.sum_term(&combined);
                let m1 = add_wrap(self.k, sa.clone(), neg_b);
                let m2 = add_wrap(self.k, sa, sb);
                let p = eq_trans(&kt, &w, &add_form, &m1, p0, p_l);
                let p = eq_trans(&kt, &w, &m1, &m2, p, p_r);
                Some((combined, eq_trans(&kt, &w, &m2, &s_comb, p, p_app)))
            }
            _ => {
                let id = self.intern_atom(w)?;
                let rep = self.atoms[id].clone();
                Some((vec![Item::Pos(id)], Term::refl(kt, rep)))
            }
        }
    }

    /// Flatten `0 - t` into `items` with a proof `Eq K (0 - t) (sum(items))`.
    fn flatten_neg(&mut self, t: &Term, depth: usize) -> Option<(Vec<Item>, Term)> {
        self.charge(4)?;
        if depth == 0 {
            return None;
        }
        let kt = Term::IntTy(self.k);
        let w = whnf(self.env, t, WHNF_FUEL).ok()?;
        let neg_w = neg_wrap(self.k, w.clone());
        match &w {
            Term::IntVal(k2, v) if *k2 == self.k => {
                let n = self.k.normalize(0u64.wrapping_sub(self.k.normalize(*v)));
                if n == 0 {
                    Some((vec![], Term::refl(kt, Term::IntVal(self.k, 0))))
                } else {
                    Some((
                        vec![Item::Const(n)],
                        Term::refl(kt, Term::IntVal(self.k, n)),
                    ))
                }
            }
            Term::PrimOp {
                op: PrimOp::IntExact(k2, op),
                args,
            } if *k2 == self.k && args.len() == 3 && WrapArithOp::from_arith_op(*op).is_some() => {
                let wop = WrapArithOp::from_arith_op(*op).unwrap();
                let wrap_op = match wop {
                    WrapArithOp::Add => PrimOp::IntAddWrap(self.k),
                    WrapArithOp::Sub => PrimOp::IntSubWrap(self.k),
                    WrapArithOp::Mul => PrimOp::IntMulWrap(self.k),
                };
                let wrapped = Term::prim(wrap_op, vec![args[0].clone(), args[1].clone()]);
                let neg_wrapped = neg_wrap(self.k, wrapped.clone());
                let p0 = congr_neg(
                    self.k,
                    &w,
                    &wrapped,
                    ax_exact_eq_wrap(self.k, wop, &args[0], &args[1], &args[2]),
                );
                if wop == WrapArithOp::Mul {
                    let id = self.intern_atom(wrapped)?;
                    return Some((vec![Item::Neg(id)], p0));
                }
                let (items, p1) = self.flatten_neg(&wrapped, depth - 1)?;
                let target = self.sum_term(&items);
                Some((items, eq_trans(&kt, &neg_w, &neg_wrapped, &target, p0, p1)))
            }
            Term::PrimOp {
                op: PrimOp::IntAddWrap(k2),
                args,
            } if *k2 == self.k && args.len() == 2 => {
                let (la, pa) = self.flatten_neg(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_neg(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
                let w_comb = self
                    .items_weight(&la)
                    .saturating_add(self.items_weight(&lb));
                self.charge(w_comb.saturating_mul(32).saturating_add(32))?;
                let p0 = lemma_neg_add(self.k, &args[0], &args[1]);
                let na = neg_wrap(self.k, args[0].clone());
                let nb = neg_wrap(self.k, args[1].clone());
                let split = add_wrap(self.k, na.clone(), nb.clone());
                let sa = self.sum_term(&la);
                let sb = self.sum_term(&lb);
                let p_l = congr_add_left(self.k, &na, &sa, &nb, pa);
                let p_r = congr_add_right(self.k, &sa, &nb, &sb, pb);
                let p_app = self.append_proof(&la, &lb)?;
                let mut combined = la;
                combined.extend(lb);
                let s_comb = self.sum_term(&combined);
                let m1 = add_wrap(self.k, sa.clone(), nb);
                let m2 = add_wrap(self.k, sa, sb);
                let p = eq_trans(&kt, &neg_w, &split, &m1, p0, p_l);
                let p = eq_trans(&kt, &neg_w, &m1, &m2, p, p_r);
                Some((combined, eq_trans(&kt, &neg_w, &m2, &s_comb, p, p_app)))
            }
            Term::PrimOp {
                op: PrimOp::IntSubWrap(k2),
                args,
            } if *k2 == self.k && args.len() == 2 => {
                let (la, pa) = self.flatten_neg(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_pos(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
                let w_comb = self
                    .items_weight(&la)
                    .saturating_add(self.items_weight(&lb));
                self.charge(w_comb.saturating_mul(40).saturating_add(40))?;
                // `0 - (a - b) == 0 - (a + (0 - b)) == (0 - a) + (0 - (0 - b)) == (0 - a) + b`
                let nb = neg_wrap(self.k, args[1].clone());
                let a_nb = add_wrap(self.k, args[0].clone(), nb.clone());
                let neg_a_nb = neg_wrap(self.k, a_nb.clone());
                let na = neg_wrap(self.k, args[0].clone());
                let nnb = neg_wrap(self.k, nb.clone());
                let na_nnb = add_wrap(self.k, na.clone(), nnb.clone());
                let na_b = add_wrap(self.k, na.clone(), args[1].clone());

                let p0 = congr_neg(self.k, &w, &a_nb, ax_sub_def(self.k, &args[0], &args[1]));
                let p1 = lemma_neg_add(self.k, &args[0], &nb);
                let p2 =
                    congr_add_right(self.k, &na, &nnb, &args[1], lemma_neg_neg(self.k, &args[1]));

                let sa = self.sum_term(&la);
                let sb = self.sum_term(&lb);
                let p_l = congr_add_left(self.k, &na, &sa, &args[1], pa);
                let p_r = congr_add_right(self.k, &sa, &args[1], &sb, pb);
                let p_app = self.append_proof(&la, &lb)?;
                let mut combined = la;
                combined.extend(lb);
                let s_comb = self.sum_term(&combined);
                let m1 = add_wrap(self.k, sa.clone(), args[1].clone());
                let m2 = add_wrap(self.k, sa, sb);

                let p = eq_trans(&kt, &neg_w, &neg_a_nb, &na_nnb, p0, p1);
                let p = eq_trans(&kt, &neg_w, &na_nnb, &na_b, p, p2);
                let p = eq_trans(&kt, &neg_w, &na_b, &m1, p, p_l);
                let p = eq_trans(&kt, &neg_w, &m1, &m2, p, p_r);
                Some((combined, eq_trans(&kt, &neg_w, &m2, &s_comb, p, p_app)))
            }
            _ => {
                let id = self.intern_atom(w)?;
                let rep_neg = neg_wrap(self.k, self.atoms[id].clone());
                Some((vec![Item::Neg(id)], Term::refl(kt, rep_neg)))
            }
        }
    }

    /// Swap adjacent items at `i` and `i + 1`, returning proof `sum(old) == sum(new)`.
    fn swap_adj_proof(&mut self, items: &[Item], i: usize) -> Option<Term> {
        let wi = self.items_weight(items);
        let mult = if i == 0 { 16 } else { 5 };
        self.charge(wi.saturating_mul(mult).saturating_add(4))?;
        let kt = Term::IntTy(self.k);
        if i == 0 {
            let a = self.item_term(items[0]);
            let b = self.item_term(items[1]);
            if items.len() == 2 {
                return Some(ax_add_comm(self.k, &a, &b));
            }
            let r = self.sum_term(&items[2..]);
            let s0 = add_wrap(self.k, a.clone(), add_wrap(self.k, b.clone(), r.clone()));
            let s1 = add_wrap(self.k, add_wrap(self.k, a.clone(), b.clone()), r.clone());
            let s2 = add_wrap(self.k, add_wrap(self.k, b.clone(), a.clone()), r.clone());
            let s3 = add_wrap(self.k, b.clone(), add_wrap(self.k, a.clone(), r.clone()));
            let p1 = eq_symm(&kt, &s1, &s0, ax_add_assoc(self.k, &a, &b, &r));
            let p2 = congr_add_left(
                self.k,
                &add_wrap(self.k, a.clone(), b.clone()),
                &add_wrap(self.k, b.clone(), a.clone()),
                &r,
                ax_add_comm(self.k, &a, &b),
            );
            let p3 = ax_add_assoc(self.k, &b, &a, &r);
            let p = eq_trans(&kt, &s0, &s1, &s2, p1, p2);
            return Some(eq_trans(&kt, &s0, &s2, &s3, p, p3));
        }
        let head = self.item_term(items[0]);
        let old_tail = self.sum_term(&items[1..]);
        let mut new_tail_items = items[1..].to_vec();
        new_tail_items.swap(i - 1, i);
        let new_tail = self.sum_term(&new_tail_items);
        let p_rec = self.swap_adj_proof(&items[1..], i - 1)?;
        Some(congr_add_right(self.k, &head, &old_tail, &new_tail, p_rec))
    }

    /// Cancel adjacent inverse pair at `i, i+1` (`Pos(id)` + `Neg(id)` or vice versa).
    fn cancel_adj_proof(&mut self, items: &[Item], i: usize) -> Option<Term> {
        let wi = self.items_weight(items);
        let mult = if i == 0 { 16 } else { 6 };
        self.charge(wi.saturating_mul(mult).saturating_add(4))?;
        let kt = Term::IntTy(self.k);
        if i == 0 {
            let (id, pos_first) = match (items[0], items[1]) {
                (Item::Pos(id1), Item::Neg(id2)) if id1 == id2 => (id1, true),
                (Item::Neg(id1), Item::Pos(id2)) if id1 == id2 => (id1, false),
                _ => return None,
            };
            let a = self.atoms[id].clone();
            let p_pair = if pos_first {
                ax_add_neg_cancel(self.k, &a)
            } else {
                lemma_neg_add_cancel(self.k, &a)
            };
            if items.len() == 2 {
                return Some(p_pair);
            }
            let u = self.item_term(items[0]);
            let v = self.item_term(items[1]);
            let r = self.sum_term(&items[2..]);
            let z = Term::IntVal(self.k, 0);
            let uv = add_wrap(self.k, u.clone(), v.clone());
            let s0 = add_wrap(self.k, u.clone(), add_wrap(self.k, v.clone(), r.clone()));
            let s1 = add_wrap(self.k, uv.clone(), r.clone());
            let s2 = add_wrap(self.k, z.clone(), r.clone());
            let p1 = eq_symm(&kt, &s1, &s0, ax_add_assoc(self.k, &u, &v, &r));
            let p2 = congr_add_left(self.k, &uv, &z, &r, p_pair);
            let p3 = ax_add_zero(self.k, &r);
            let p = eq_trans(&kt, &s0, &s1, &s2, p1, p2);
            return Some(eq_trans(&kt, &s0, &s2, &r, p, p3));
        }
        let head = self.item_term(items[0]);
        let old_tail = self.sum_term(&items[1..]);
        let mut new_tail_items = items[1..].to_vec();
        new_tail_items.drain((i - 1)..=i);
        let new_tail = self.sum_term(&new_tail_items);
        let p_rec = self.cancel_adj_proof(&items[1..], i - 1)?;
        let p_step = congr_add_right(self.k, &head, &old_tail, &new_tail, p_rec);
        if new_tail_items.is_empty() {
            let lhs = add_wrap(self.k, head.clone(), old_tail);
            let mid = add_wrap(self.k, head.clone(), new_tail);
            Some(eq_trans(
                &kt,
                &lhs,
                &mid,
                &head,
                p_step,
                lemma_add_zero_right(self.k, &head),
            ))
        } else {
            Some(p_step)
        }
    }

    fn sort_key(item: Item) -> (u8, usize, u8) {
        match item {
            Item::Const(_) => (0, 0, 0),
            Item::Pos(id) => (1, id, 0),
            Item::Neg(id) => (1, id, 1),
        }
    }

    /// Normalize `t` into a unique canonical sorted/canceled `Vec<Item>` with proof `Eq K t (sum(canon))`.
    fn normalize(&mut self, t: &Term) -> Option<(Vec<Item>, Term)> {
        let kt = Term::IntTy(self.k);
        let (mut items, flat_pf) = self.flatten_pos(t, 32)?;
        let mut steps: Vec<(Term, Term)> = Vec::new();
        if !matches!(flat_pf, Term::Refl { .. }) {
            steps.push((self.sum_term(&items), flat_pf));
        }

        // 1. Insertion-sort items by `(is_atom, atom_id, is_neg)` using adjacent swaps.
        for i in 1..items.len() {
            let mut j = i;
            while j > 0 && Self::sort_key(items[j - 1]) > Self::sort_key(items[j]) {
                let step = self.swap_adj_proof(&items, j - 1)?;
                items.swap(j - 1, j);
                if !matches!(step, Term::Refl { .. }) {
                    steps.push((self.sum_term(&items), step));
                }
                j -= 1;
            }
        }

        // 2. Fold leading `Const` items via `symm(add_assoc)` + concrete `whnf_primop` folding.
        while items.len() >= 2
            && let (Item::Const(c1), Item::Const(c2)) = (items[0], items[1])
        {
            let wi = self.items_weight(&items);
            self.charge(wi.saturating_mul(6).saturating_add(4))?;
            let prev_sum = self.sum_term(&items);
            let sum_c = self.k.normalize(c1.wrapping_add(c2));
            let step = if items.len() == 2 {
                Term::refl(kt.clone(), Term::IntVal(self.k, sum_c))
            } else {
                let t1 = Term::IntVal(self.k, c1);
                let t2 = Term::IntVal(self.k, c2);
                let r = self.sum_term(&items[2..]);
                let lhs_assoc =
                    add_wrap(self.k, add_wrap(self.k, t1.clone(), t2.clone()), r.clone());
                eq_symm(
                    &kt,
                    &lhs_assoc,
                    &prev_sum,
                    ax_add_assoc(self.k, &t1, &t2, &r),
                )
            };
            items.drain(0..2);
            items.insert(0, Item::Const(sum_c));
            if !matches!(step, Term::Refl { .. }) {
                steps.push((self.sum_term(&items), step));
            }
        }

        // 3. Drop leading `Const(0)`.
        if matches!(items.first(), Some(Item::Const(0))) {
            let step = if items.len() == 1 {
                Term::refl(kt.clone(), Term::IntVal(self.k, 0))
            } else {
                ax_add_zero(self.k, &self.sum_term(&items[1..]))
            };
            items.remove(0);
            if !matches!(step, Term::Refl { .. }) {
                steps.push((self.sum_term(&items), step));
            }
        }

        // 4. Cancel adjacent `(Pos(id), Neg(id))` pairs (grouping all `Pos(id)` before `Neg(id)`
        //    guarantees that any surviving pair meets at the boundary between `Pos(id)` and `Neg(id)`!).
        let mut idx = 0usize;
        while idx + 1 < items.len() {
            let cancels = matches!(
                (items[idx], items[idx + 1]),
                (Item::Pos(a), Item::Neg(b)) | (Item::Neg(a), Item::Pos(b)) if a == b
            );
            if cancels {
                let step = self.cancel_adj_proof(&items, idx)?;
                items.drain(idx..=(idx + 1));
                if !matches!(step, Term::Refl { .. }) {
                    steps.push((self.sum_term(&items), step));
                }
                idx = idx.saturating_sub(1);
            } else {
                idx += 1;
            }
        }

        // Re-drop trailing zero if cancellation emptied the list after a `Const(0)`.
        if matches!(items.first(), Some(Item::Const(0))) {
            let step = if items.len() == 1 {
                self.refl_sum(&[])
            } else {
                ax_add_zero(self.k, &self.sum_term(&items[1..]))
            };
            items.remove(0);
            if !matches!(step, Term::Refl { .. }) {
                steps.push((self.sum_term(&items), step));
            }
        }

        if !steps.is_empty() {
            let depth_factor = (steps.len().ilog2() as usize).saturating_add(1);
            let step_w = self
                .items_weight(&items)
                .saturating_add(term_node_weight_capped(t, MAX_SYNTH_NODES / 4))
                .saturating_mul(steps.len())
                .saturating_mul(depth_factor)
                .saturating_mul(2);
            self.charge(step_w)?;
        }
        let proof = eq_trans_chain(&kt, t, &steps);
        Some((items, proof))
    }
}

/// Try to synthesize a kernel-checked propositional proof of `Eq (IntTy(k)) lhs rhs`.
pub fn prove_int_abelian_eq(
    env: &Env,
    locals: &[(Usage, Term)],
    k: IntKind,
    lhs: &Term,
    rhs: &Term,
) -> Option<Term> {
    let mut budget = MAX_SYNTH_NODES;
    prove_int_abelian_eq_budgeted(env, locals, k, lhs, rhs, &mut budget)
}

/// Budget-tracked variant of `prove_int_abelian_eq` sharing a caller's synthesis budget (`R15-S2-01`).
pub fn prove_int_abelian_eq_budgeted(
    env: &Env,
    locals: &[(Usage, Term)],
    k: IntKind,
    lhs: &Term,
    rhs: &Term,
    budget: &mut usize,
) -> Option<Term> {
    let kt = Term::IntTy(k);
    if def_eq_with_locals(env, locals, lhs, rhs).unwrap_or(false) {
        return Some(Term::refl(kt, lhs.clone()));
    }
    let mut prover = AbelianProver::new(env, locals, k, budget);
    let (cl, pl) = prover.normalize(lhs)?;
    let (cr, pr) = prover.normalize(rhs)?;
    if cl != cr {
        return None;
    }
    let norm_w = prover.items_weight(&cl);
    prover.charge(norm_w.saturating_mul(8).saturating_add(16))?;
    let norm = prover.sum_term(&cl);
    let pr_symm = eq_symm(&kt, rhs, &norm, pr);
    Some(eq_trans(&kt, lhs, &norm, rhs, pl, pr_symm))
}

#[derive(Clone, Copy, Debug)]
enum Step {
    CtorTypeArg(usize),
    CtorField(usize),
    DataArg(usize),
    MatchScrut,
    ArrayLen,
    ArrayElem,
    PairFst,
    PairSnd,
    PairSigma,
    SigmaFst,
    SigmaSnd,
    AppFun,
    AppArg,
    PrimArg(usize),
    LazyInner,
    ForceInner,
    IfCond,
    IfThen,
    IfElse,
    EqTy,
    EqLhs,
    EqRhs,
    BorrowInner,
}

struct IntRewrite {
    path: Vec<Step>,
    binder_depth: usize,
    k: IntKind,
    lhs: Term,
    rhs: Term,
    proof: Term,
}

fn unshift_outer(term: &Term, depth: usize) -> Option<Term> {
    if depth == 0 {
        return Some(term.clone());
    }
    // Reject if `term` mentions any inner bound variable `0..depth`.
    let mut stack = vec![(term, 0usize)];
    while let Some((cur, d)) = stack.pop() {
        if let Term::Var(i) = cur
            && *i >= d
            && *i < d + depth
        {
            return None;
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta)));
            Ok::<(), ()>(())
        });
    }
    Some(term.shift(-(depth as isize), depth))
}

fn infer_int_kind(env: &Env, locals: &[(Usage, Term)], t: &Term) -> Option<IntKind> {
    if let Term::IntVal(k, _) = t {
        return Some(*k);
    }
    if let Term::PrimOp {
        op:
            PrimOp::IntAddWrap(k)
            | PrimOp::IntSubWrap(k)
            | PrimOp::IntMulWrap(k)
            | PrimOp::IntExact(k, _),
        ..
    } = t
    {
        return Some(*k);
    }
    let ty = infer_with_locals(env, locals, t).ok()?;
    match whnf(env, &ty, WHNF_FUEL).ok()? {
        Term::IntTy(k) => Some(k),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_int_rewrites(
    env: &Env,
    outer_locals: &[(Usage, Term)],
    cur_locals: &mut Vec<(Usage, Term)>,
    a: &Term,
    b: &Term,
    path: &mut Vec<Step>,
    binder_depth: usize,
    depth: usize,
    out: &mut Vec<IntRewrite>,
    budget: &mut usize,
) -> Option<Term> {
    if depth == 0 || out.len() >= MAX_REWRITES {
        return None;
    }
    charge_budget(budget, 1)?;
    if def_eq_with_locals(env, cur_locals, a, b).unwrap_or(false) {
        return Some(a.clone());
    }
    let wa = whnf(env, a, WHNF_FUEL).ok()?;
    let wb = whnf(env, b, WHNF_FUEL).ok()?;
    if def_eq_with_locals(env, cur_locals, &wa, &wb).unwrap_or(false) {
        return Some(wa);
    }
    if let (Some(ka), Some(kb)) = (
        infer_int_kind(env, cur_locals, &wa),
        infer_int_kind(env, cur_locals, &wb),
    ) && ka == kb
        && let (Some(ua), Some(ub)) = (
            unshift_outer(&wa, binder_depth),
            unshift_outer(&wb, binder_depth),
        )
        && let Some(pf) = prove_int_abelian_eq_budgeted(env, outer_locals, ka, &ua, &ub, budget)
    {
        out.push(IntRewrite {
            path: path.clone(),
            binder_depth,
            k: ka,
            lhs: ua,
            rhs: ub,
            proof: pf,
        });
        return Some(wa);
    }
    match (&wa, &wb) {
        (
            Term::Ctor {
                data_name: n1,
                ctor_idx: c1,
                type_args: t1,
                fields: f1,
            },
            Term::Ctor {
                data_name: n2,
                ctor_idx: c2,
                type_args: t2,
                fields: f2,
            },
        ) if n1 == n2 && c1 == c2 && t1.len() == t2.len() && f1.len() == f2.len() => {
            let mut nt = Vec::with_capacity(t1.len());
            for (i, (x, y)) in t1.iter().zip(t2.iter()).enumerate() {
                path.push(Step::CtorTypeArg(i));
                let nx = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    x,
                    y,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                    budget,
                );
                path.pop();
                nt.push(nx?);
            }
            let mut nf = Vec::with_capacity(f1.len());
            for (i, (x, y)) in f1.iter().zip(f2.iter()).enumerate() {
                path.push(Step::CtorField(i));
                let nx = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    x,
                    y,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                    budget,
                );
                path.pop();
                nf.push(nx?);
            }
            Some(Term::Ctor {
                data_name: n1.clone(),
                ctor_idx: *c1,
                type_args: nt,
                fields: nf,
            })
        }
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 })
            if n1 == n2 && a1.len() == a2.len() =>
        {
            let mut na = Vec::with_capacity(a1.len());
            for (i, (x, y)) in a1.iter().zip(a2.iter()).enumerate() {
                path.push(Step::DataArg(i));
                let nx = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    x,
                    y,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                    budget,
                );
                path.pop();
                na.push(nx?);
            }
            Some(Term::DataTy {
                name: n1.clone(),
                args: na,
            })
        }
        (
            Term::ArrayTy {
                len: l1,
                elem_ty: e1,
            },
            Term::ArrayTy {
                len: l2,
                elem_ty: e2,
            },
        ) => {
            path.push(Step::ArrayLen);
            let nl = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                l1,
                l2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nl = nl?;
            path.push(Step::ArrayElem);
            let ne = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                e1,
                e2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::array_ty(nl, ne?))
        }
        (
            Term::Sigma {
                fst_mult: m1,
                fst_ty: f1,
                snd_ty: s1,
            },
            Term::Sigma {
                fst_mult: m2,
                fst_ty: f2,
                snd_ty: s2,
            },
        ) if m1 == m2 => {
            path.push(Step::SigmaFst);
            let nf = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                f1,
                f2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nf = nf?;
            cur_locals.push((*m1, (**f1).clone()));
            path.push(Step::SigmaSnd);
            let ns = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                s1,
                s2,
                path,
                binder_depth + 1,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            cur_locals.pop();
            Some(Term::sigma(*m1, nf, ns?))
        }
        (
            Term::Pair {
                fst_mult: m1,
                fst: f1,
                snd: s1,
                sigma_ty: st1,
            },
            Term::Pair {
                fst_mult: m2,
                fst: f2,
                snd: s2,
                sigma_ty: st2,
            },
        ) if m1 == m2 => {
            path.push(Step::PairFst);
            let nf = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                f1,
                f2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nf = nf?;
            path.push(Step::PairSnd);
            let ns = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                s1,
                s2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let ns = ns?;
            path.push(Step::PairSigma);
            let nst = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                st1,
                st2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::pair(*m1, nf, ns, nst?))
        }
        (Term::App { fun: f1, arg: a1 }, Term::App { fun: f2, arg: a2 }) => {
            path.push(Step::AppFun);
            let nf = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                f1,
                f2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nf = nf?;
            path.push(Step::AppArg);
            let na = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                a1,
                a2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::app(nf, na?))
        }
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 })
            if o1 == o2 && a1.len() == a2.len() =>
        {
            let mut na = Vec::with_capacity(a1.len());
            for (i, (x, y)) in a1.iter().zip(a2.iter()).enumerate() {
                path.push(Step::PrimArg(i));
                let nx = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    x,
                    y,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                    budget,
                );
                path.pop();
                na.push(nx?);
            }
            Some(Term::prim(*o1, na))
        }
        (
            Term::Match {
                scrutinee: s1,
                motive_arity: m1,
                ret_ty: r1,
                arms: a1,
            },
            Term::Match {
                scrutinee: s2,
                motive_arity: m2,
                ret_ty: r2,
                arms: a2,
            },
        ) if m1 == m2 && r1 == r2 && a1 == a2 => {
            path.push(Step::MatchScrut);
            let ns = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                s1,
                s2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::Match {
                scrutinee: Box::new(ns?),
                motive_arity: *m1,
                ret_ty: r1.clone(),
                arms: a1.clone(),
            })
        }
        (Term::LazyVal(x), Term::LazyVal(y)) => {
            path.push(Step::LazyInner);
            let nx = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                x,
                y,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::lazy_val(nx?))
        }
        (Term::LazyTy(x), Term::LazyTy(y)) => {
            path.push(Step::LazyInner);
            let nx = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                x,
                y,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::lazy_ty(nx?))
        }
        (Term::Force(x), Term::Force(y)) => {
            path.push(Step::ForceInner);
            let nx = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                x,
                y,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::force(nx?))
        }
        (Term::BorrowTy(x), Term::BorrowTy(y)) => {
            path.push(Step::BorrowInner);
            let nx = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                x,
                y,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::borrow_ty(nx?))
        }
        (
            Term::If {
                cond: c1,
                then_br: t1,
                else_br: e1,
            },
            Term::If {
                cond: c2,
                then_br: t2,
                else_br: e2,
            },
        ) => {
            path.push(Step::IfCond);
            let nc = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                c1,
                c2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nc = nc?;
            path.push(Step::IfThen);
            let nt = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                t1,
                t2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nt = nt?;
            path.push(Step::IfElse);
            let ne = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                e1,
                e2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::If {
                cond: nc.into(),
                then_br: nt.into(),
                else_br: ne?.into(),
            })
        }
        (
            Term::Eq {
                ty: t1,
                lhs: l1,
                rhs: r1,
            },
            Term::Eq {
                ty: t2,
                lhs: l2,
                rhs: r2,
            },
        ) => {
            path.push(Step::EqTy);
            let nt = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                t1,
                t2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nt = nt?;
            path.push(Step::EqLhs);
            let nl = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                l1,
                l2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            let nl = nl?;
            path.push(Step::EqRhs);
            let nr = collect_int_rewrites(
                env,
                outer_locals,
                cur_locals,
                r1,
                r2,
                path,
                binder_depth,
                depth - 1,
                out,
                budget,
            );
            path.pop();
            Some(Term::eq(nt, nl, nr?))
        }
        _ => None,
    }
}

fn replace_at_path(term: &Term, path: &[Step], replacement: Term) -> Term {
    let Some((first, rest)) = path.split_first() else {
        return replacement;
    };
    let mut out = term.clone();
    match (first, &mut out) {
        (Step::CtorTypeArg(i), Term::Ctor { type_args, .. }) => {
            type_args[*i] = replace_at_path(&type_args[*i], rest, replacement);
        }
        (Step::CtorField(i), Term::Ctor { fields, .. }) => {
            fields[*i] = replace_at_path(&fields[*i], rest, replacement);
        }
        (Step::DataArg(i), Term::DataTy { args, .. }) => {
            args[*i] = replace_at_path(&args[*i], rest, replacement);
        }
        (Step::ArrayLen, Term::ArrayTy { len, .. }) => {
            **len = replace_at_path(len, rest, replacement);
        }
        (Step::ArrayElem, Term::ArrayTy { elem_ty, .. }) => {
            **elem_ty = replace_at_path(elem_ty, rest, replacement);
        }
        (Step::PairFst, Term::Pair { fst, .. }) => {
            **fst = replace_at_path(fst, rest, replacement);
        }
        (Step::PairSnd, Term::Pair { snd, .. }) => {
            **snd = replace_at_path(snd, rest, replacement);
        }
        (Step::PairSigma, Term::Pair { sigma_ty, .. }) => {
            **sigma_ty = replace_at_path(sigma_ty, rest, replacement);
        }
        (Step::SigmaFst, Term::Sigma { fst_ty, .. }) => {
            **fst_ty = replace_at_path(fst_ty, rest, replacement);
        }
        (Step::SigmaSnd, Term::Sigma { snd_ty, .. }) => {
            **snd_ty = replace_at_path(snd_ty, rest, replacement);
        }
        (Step::AppFun, Term::App { fun, .. }) => {
            **fun = replace_at_path(fun, rest, replacement);
        }
        (Step::AppArg, Term::App { arg, .. }) => {
            **arg = replace_at_path(arg, rest, replacement);
        }
        (Step::PrimArg(i), Term::PrimOp { args, .. }) => {
            args[*i] = replace_at_path(&args[*i], rest, replacement);
        }
        (Step::MatchScrut, Term::Match { scrutinee, .. }) => {
            **scrutinee = replace_at_path(scrutinee, rest, replacement);
        }
        (Step::LazyInner, Term::LazyVal(x) | Term::LazyTy(x)) => {
            **x = replace_at_path(x, rest, replacement);
        }
        (Step::ForceInner, Term::Force(x)) => {
            **x = replace_at_path(x, rest, replacement);
        }
        (Step::BorrowInner, Term::BorrowTy(x)) => {
            **x = replace_at_path(x, rest, replacement);
        }
        (Step::IfCond, Term::If { cond, .. }) => {
            **cond = replace_at_path(cond, rest, replacement);
        }
        (Step::IfThen, Term::If { then_br, .. }) => {
            **then_br = replace_at_path(then_br, rest, replacement);
        }
        (Step::IfElse, Term::If { else_br, .. }) => {
            **else_br = replace_at_path(else_br, rest, replacement);
        }
        (Step::EqTy, Term::Eq { ty, .. }) => {
            **ty = replace_at_path(ty, rest, replacement);
        }
        (Step::EqLhs, Term::Eq { lhs, .. }) => {
            **lhs = replace_at_path(lhs, rest, replacement);
        }
        (Step::EqRhs, Term::Eq { rhs, .. }) => {
            **rhs = replace_at_path(rhs, rest, replacement);
        }
        _ => {}
    }
    out
}

/// Try to synthesize a propositional proof term of `Eq ty lhs rhs` (direct Abelian or
/// congruent over nested records/ctors/pairs/apps/primops).
pub fn try_prove_eq(
    env: &Env,
    locals: &[(Usage, Term)],
    ty: &Term,
    lhs: &Term,
    rhs: &Term,
) -> Option<Term> {
    let mut budget = MAX_SYNTH_NODES;
    try_prove_eq_budgeted(env, locals, ty, lhs, rhs, &mut budget)
}

/// Budget-tracked variant of `try_prove_eq` sharing a caller's synthesis budget (`R15-S2-01`, `R15-S2-05`).
pub fn try_prove_eq_budgeted(
    env: &Env,
    locals: &[(Usage, Term)],
    ty: &Term,
    lhs: &Term,
    rhs: &Term,
    budget: &mut usize,
) -> Option<Term> {
    if def_eq_with_locals(env, locals, lhs, rhs).unwrap_or(false) {
        return Some(Term::refl(ty.clone(), lhs.clone()));
    }
    let wty = whnf(env, ty, WHNF_FUEL).ok()?;
    if let Term::IntTy(k) = wty {
        return prove_int_abelian_eq_budgeted(env, locals, k, lhs, rhs, budget);
    }
    let mut cur_locals = locals.to_vec();
    let mut path = Vec::new();
    let mut rewrites = Vec::new();
    let expanded_lhs = collect_int_rewrites(
        env,
        locals,
        &mut cur_locals,
        lhs,
        rhs,
        &mut path,
        0,
        MAX_DIFF_DEPTH,
        &mut rewrites,
        budget,
    )?;
    if rewrites.is_empty() {
        return None;
    }
    let ty_w = term_node_weight_capped(ty, *budget);
    let lhs_w = term_node_weight_capped(&expanded_lhs, *budget);
    let mut cur_term = expanded_lhs.clone();
    // Transport `cur_pf : Eq ty expanded_lhs cur_term` directly over `Term::IntTy(rw.k)`
    // (which always lives in `Val(0, UNR)`) instead of calling `eq_trans(ty, ...)`, so
    // `>= 2` rewrites on higher-universe `ty : Val(u >= 1, _)` stay well-typed (`R15-S2-05`)!
    let mut cur_pf = Term::refl(ty.clone(), expanded_lhs.clone());
    for rw in rewrites {
        let cur_w = term_node_weight_capped(&cur_term, *budget);
        let step_cost = ty_w
            .saturating_add(lhs_w)
            .saturating_add(cur_w)
            .saturating_mul(3)
            .saturating_add(8);
        charge_budget(budget, step_cost)?;
        let hole_term =
            replace_at_path(&cur_term.shift(1, 0), &rw.path, Term::Var(rw.binder_depth));
        let next_term = replace_at_path(
            &cur_term,
            &rw.path,
            rw.rhs.shift(rw.binder_depth as isize, 0),
        );
        if !matches!(rw.proof, Term::Refl { .. }) {
            let motive = Term::lam(
                Usage::Zero,
                Term::IntTy(rw.k),
                Term::eq(ty.shift(1, 0), expanded_lhs.shift(1, 0), hole_term),
            );
            cur_pf = eq_subst_prop(Term::IntTy(rw.k), motive, rw.lhs, rw.rhs, rw.proof, cur_pf);
        }
        cur_term = next_term;
    }
    if !def_eq_with_locals(env, locals, &cur_term, rhs).unwrap_or(false) {
        return None;
    }
    Some(cur_pf)
}

/// Try to coerce `expr : got_ty` to `exp_ty` by wrapping it in `BuiltinId::EqSubst` /
/// `BuiltinId::EqSubstProp` steps for each differing Abelian-equivalent integer subterm.
pub fn try_coerce_via_eq_subst(
    env: &Env,
    locals: &[(Usage, Term)],
    expr: &Term,
    got_ty: &Term,
    exp_ty: &Term,
) -> Option<Term> {
    let mut budget = MAX_SYNTH_NODES;
    try_coerce_via_eq_subst_budgeted(env, locals, expr, got_ty, exp_ty, &mut budget)
}

/// Budget-tracked variant of `try_coerce_via_eq_subst` (`R15-S2-01`, `R15-S2-05`).
pub fn try_coerce_via_eq_subst_budgeted(
    env: &Env,
    locals: &[(Usage, Term)],
    expr: &Term,
    got_ty: &Term,
    exp_ty: &Term,
    budget: &mut usize,
) -> Option<Term> {
    // Select `EqSubstProp` for `Prop` types, `EqSubst` for `Val(0, _)` types, and decline
    // higher-universe / `Comp` / `Borrow` types instead of emitting ill-typed transport (`R15-S2-05`).
    let got_sort_raw = infer_with_locals(env, locals, got_ty).ok()?;
    let use_prop = match whnf(env, &got_sort_raw, WHNF_FUEL).ok()? {
        Term::Sort(Sort::Prop) => true,
        Term::Sort(Sort::Val(0, _)) => false,
        _ => return None,
    };
    let mut cur_locals = locals.to_vec();
    let mut path = Vec::new();
    let mut rewrites = Vec::new();
    let mut cur_ty = collect_int_rewrites(
        env,
        locals,
        &mut cur_locals,
        got_ty,
        exp_ty,
        &mut path,
        0,
        MAX_DIFF_DEPTH,
        &mut rewrites,
        budget,
    )?;
    if rewrites.is_empty() {
        return None;
    }
    let mut cur_expr = expr.clone();
    for rw in rewrites {
        let cur_w = term_node_weight_capped(&cur_ty, *budget);
        charge_budget(budget, cur_w.saturating_mul(3).saturating_add(8))?;
        let motive_body =
            replace_at_path(&cur_ty.shift(1, 0), &rw.path, Term::Var(rw.binder_depth));
        let motive = Term::lam(Usage::Zero, Term::IntTy(rw.k), motive_body);
        cur_expr = if use_prop {
            eq_subst_prop(
                Term::IntTy(rw.k),
                motive,
                rw.lhs,
                rw.rhs.clone(),
                rw.proof,
                cur_expr,
            )
        } else {
            eq_subst(
                Term::IntTy(rw.k),
                motive,
                rw.lhs,
                rw.rhs.clone(),
                rw.proof,
                cur_expr,
            )
        };
        cur_ty = replace_at_path(&cur_ty, &rw.path, rw.rhs.shift(rw.binder_depth as isize, 0));
    }
    if !def_eq_with_locals(env, locals, &cur_ty, exp_ty).unwrap_or(false) {
        return None;
    }
    Some(cur_expr)
}
