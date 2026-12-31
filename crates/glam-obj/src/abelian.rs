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
    ArithOp, BuiltinId, Env, GlobalKey, IntKind, PrimOp, Term, Usage, def_eq_with_locals,
    infer_with_locals, whnf,
};

const WHNF_FUEL: usize = 512;
const MAX_ABELIAN_ITEMS: usize = 64;
const MAX_DIFF_DEPTH: usize = 32;
const MAX_REWRITES: usize = 32;
const MAX_SYNTH_NODES: usize = 16_384;

/// Return the canonical `(Type, linear_type_params_mask)` kernel declaration for any proof builtin.
pub fn proof_builtin_decl(b: BuiltinId) -> Option<(Term, u32)> {
    match b {
        // Π (0 A : Type 0) (0 P : (0 _ : A) -> Type 0) (0 x : A) (0 y : A)
        //   (0 pf : Eq A x y) (1 v : P x) -> P y
        BuiltinId::EqSubst => {
            let p_ty = Term::pi(Usage::Zero, Term::Var(0), Term::Type(0));
            let ty = Term::pi(
                Usage::Zero,
                Term::Type(0),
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
            // Bits 0 & 1: both `A` and `P` may be/return substructural (`:linear`/`:unique`) types.
            Some((ty, 0b000011))
        }
        // Π (0 A : Type 0) (0 P : (0 _ : A) -> Prop) (0 x : A) (0 y : A)
        //   (0 pf : Eq A x y) (0 v : P x) -> P y
        BuiltinId::EqSubstProp => {
            let p_ty = Term::pi(Usage::Zero, Term::Var(0), Term::Prop);
            let ty = Term::pi(
                Usage::Zero,
                Term::Type(0),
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
            // Bit 0: `A` may be substructural (equalities over erased linear/unique values).
            Some((ty, 0b000001))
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
            Some((ty, 0))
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
            Some((ty, 0))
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
            Some((ty, 0))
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
            Some((ty, 0))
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
            Some((ty, 0))
        }
        // ∀ (0 x y : K) (0 pf : Eq Bool (ok x y) true). Eq K (exact x y pf) (wrap x y)
        BuiltinId::IntExactEqWrap(k, op) => {
            let wrap_op = match op {
                ArithOp::Add => PrimOp::IntAddWrap(k),
                ArithOp::Sub => PrimOp::IntSubWrap(k),
                ArithOp::Mul => PrimOp::IntMulWrap(k),
                ArithOp::Div | ArithOp::Rem => return None,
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
            Some((ty, 0))
        }
        _ => None,
    }
}

/// Insert declarations into `env` ONLY for proof builtins actually referenced inside `term`
/// (iterative `O(1)` stack; zero allocation when `term` mentions no proof builtins).
pub fn insert_used_proof_builtins(env: &mut Env, term: &Term) {
    let mut stack = vec![term];
    while let Some(cur) = stack.pop() {
        if let Term::Global(GlobalKey::Builtin(b)) = cur
            && b.is_proof_builtin()
            && env.get(&GlobalKey::Builtin(*b)).is_none()
            && let Some((ty, mask)) = proof_builtin_decl(*b)
        {
            env.insert_opaque_linear_poly(*b, ty, mask);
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
        if let crate::ast::ObjTerm::Builtin(b) = cur
            && b.is_proof_builtin()
            && env.get(&GlobalKey::Builtin(*b)).is_none()
            && let Some((ty, mask)) = proof_builtin_decl(*b)
        {
            env.insert_opaque_linear_poly(*b, ty, mask);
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

fn ax_exact_eq_wrap(k: IntKind, op: ArithOp, x: &Term, y: &Term, pf: &Term) -> Term {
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
    budget: usize,
}

impl<'a> AbelianProver<'a> {
    fn new(env: &'a Env, locals: &'a [(Usage, Term)], k: IntKind) -> Self {
        Self {
            env,
            locals,
            k,
            atoms: Vec::new(),
            budget: MAX_SYNTH_NODES,
        }
    }

    fn charge(&mut self, n: usize) -> Option<()> {
        self.budget = self.budget.checked_sub(n)?;
        Some(())
    }

    fn intern_atom(&mut self, t: Term) -> Option<usize> {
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
        self.charge(4)?;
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
                op: PrimOp::IntExact(k2, op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul)),
                args,
            } if *k2 == self.k && args.len() == 3 => {
                let wrap_op = match op {
                    ArithOp::Add => PrimOp::IntAddWrap(self.k),
                    ArithOp::Sub => PrimOp::IntSubWrap(self.k),
                    ArithOp::Mul => PrimOp::IntMulWrap(self.k),
                    _ => unreachable!(),
                };
                let wrapped = Term::prim(wrap_op, vec![args[0].clone(), args[1].clone()]);
                let p0 = ax_exact_eq_wrap(self.k, *op, &args[0], &args[1], &args[2]);
                if *op == ArithOp::Mul {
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
                op: PrimOp::IntExact(k2, op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul)),
                args,
            } if *k2 == self.k && args.len() == 3 => {
                let wrap_op = match op {
                    ArithOp::Add => PrimOp::IntAddWrap(self.k),
                    ArithOp::Sub => PrimOp::IntSubWrap(self.k),
                    ArithOp::Mul => PrimOp::IntMulWrap(self.k),
                    _ => unreachable!(),
                };
                let wrapped = Term::prim(wrap_op, vec![args[0].clone(), args[1].clone()]);
                let neg_wrapped = neg_wrap(self.k, wrapped.clone());
                let p0 = congr_neg(
                    self.k,
                    &w,
                    &wrapped,
                    ax_exact_eq_wrap(self.k, *op, &args[0], &args[1], &args[2]),
                );
                if *op == ArithOp::Mul {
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
                let p0 = lemma_neg_add(self.k, &args[0], &args[1]);
                let na = neg_wrap(self.k, args[0].clone());
                let nb = neg_wrap(self.k, args[1].clone());
                let split = add_wrap(self.k, na.clone(), nb.clone());
                let (la, pa) = self.flatten_neg(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_neg(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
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

                let (la, pa) = self.flatten_neg(&args[0], depth - 1)?;
                let (lb, pb) = self.flatten_pos(&args[1], depth - 1)?;
                if la.len() + lb.len() > MAX_ABELIAN_ITEMS {
                    return None;
                }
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
        self.charge(4)?;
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
        self.charge(4)?;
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
            self.charge(4)?;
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
    let kt = Term::IntTy(k);
    if def_eq_with_locals(env, locals, lhs, rhs).unwrap_or(false) {
        return Some(Term::refl(kt, lhs.clone()));
    }
    let mut prover = AbelianProver::new(env, locals, k);
    let (cl, pl) = prover.normalize(lhs)?;
    let (cr, pr) = prover.normalize(rhs)?;
    if cl != cr {
        return None;
    }
    let norm = prover.sum_term(&cl);
    let pr_symm = eq_symm(&kt, rhs, &norm, pr);
    Some(eq_trans(&kt, lhs, &norm, rhs, pl, pr_symm))
}

#[derive(Clone, Copy, Debug)]
enum Step {
    RecordField(usize),
    CtorTypeArg(usize),
    CtorField(usize),
    DataArg(usize),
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
    ProjExpr,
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
) -> Option<Term> {
    if depth == 0 || out.len() >= MAX_REWRITES {
        return None;
    }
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
        && let Some(pf) = prove_int_abelian_eq(env, outer_locals, ka, &ua, &ub)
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
        (Term::RecordVal(f1), Term::RecordVal(f2)) if f1.len() == f2.len() => {
            let mut new_fs = Vec::with_capacity(f1.len());
            for (i, ((k1, v1), (k2, v2))) in f1.iter().zip(f2.iter()).enumerate() {
                if k1 != k2 {
                    return None;
                }
                path.push(Step::RecordField(i));
                let nv = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    v1,
                    v2,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                );
                path.pop();
                new_fs.push((k1.clone(), nv?));
            }
            Some(Term::RecordVal(new_fs))
        }
        (Term::RecordTy(f1), Term::RecordTy(f2)) if f1.len() == f2.len() => {
            let mut new_fs = Vec::with_capacity(f1.len());
            for (i, ((k1, v1), (k2, v2))) in f1.iter().zip(f2.iter()).enumerate() {
                if k1 != k2 {
                    return None;
                }
                path.push(Step::RecordField(i));
                let nv = collect_int_rewrites(
                    env,
                    outer_locals,
                    cur_locals,
                    v1,
                    v2,
                    path,
                    binder_depth,
                    depth - 1,
                    out,
                );
                path.pop();
                new_fs.push((k1.clone(), nv?));
            }
            Some(Term::RecordTy(new_fs))
        }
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
                );
                path.pop();
                na.push(nx?);
            }
            Some(Term::prim(*o1, na))
        }
        (
            Term::Proj {
                expr: e1,
                field: f1,
            },
            Term::Proj {
                expr: e2,
                field: f2,
            },
        ) if f1 == f2 => {
            path.push(Step::ProjExpr);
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
            );
            path.pop();
            Some(Term::proj(ne?, f1.clone()))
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
        (Step::RecordField(i), Term::RecordVal(fs) | Term::RecordTy(fs)) => {
            fs[*i].1 = replace_at_path(&fs[*i].1, rest, replacement);
        }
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
        (Step::ProjExpr, Term::Proj { expr, .. }) => {
            **expr = replace_at_path(expr, rest, replacement);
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
    if def_eq_with_locals(env, locals, lhs, rhs).unwrap_or(false) {
        return Some(Term::refl(ty.clone(), lhs.clone()));
    }
    let wty = whnf(env, ty, WHNF_FUEL).ok()?;
    if let Term::IntTy(k) = wty {
        return prove_int_abelian_eq(env, locals, k, lhs, rhs);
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
    )?;
    if rewrites.is_empty() {
        return None;
    }
    let mut cur_term = expanded_lhs.clone();
    let mut cur_pf: Option<Term> = None;
    for rw in rewrites {
        let hole_term =
            replace_at_path(&cur_term.shift(1, 0), &rw.path, Term::Var(rw.binder_depth));
        let next_term = replace_at_path(
            &cur_term,
            &rw.path,
            rw.rhs.shift(rw.binder_depth as isize, 0),
        );
        let step_pf = eq_congr_1(
            &Term::IntTy(rw.k),
            ty,
            hole_term,
            &cur_term,
            &rw.lhs,
            &rw.rhs,
            rw.proof,
        );
        cur_pf = Some(match cur_pf {
            None => step_pf,
            Some(prev) => eq_trans(ty, &expanded_lhs, &cur_term, &next_term, prev, step_pf),
        });
        cur_term = next_term;
    }
    if !def_eq_with_locals(env, locals, &cur_term, rhs).unwrap_or(false) {
        return None;
    }
    cur_pf
}

/// Try to coerce `expr : got_ty` to `exp_ty` by wrapping it in `BuiltinId::EqSubst` steps
/// for each differing Abelian-equivalent integer subterm inside `got_ty` vs `exp_ty`.
pub fn try_coerce_via_eq_subst(
    env: &Env,
    locals: &[(Usage, Term)],
    expr: &Term,
    got_ty: &Term,
    exp_ty: &Term,
) -> Option<Term> {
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
    )?;
    if rewrites.is_empty() {
        return None;
    }
    let mut cur_expr = expr.clone();
    for rw in rewrites {
        let motive_body =
            replace_at_path(&cur_ty.shift(1, 0), &rw.path, Term::Var(rw.binder_depth));
        let motive = Term::lam(Usage::Zero, Term::IntTy(rw.k), motive_body);
        cur_expr = eq_subst(
            Term::IntTy(rw.k),
            motive,
            rw.lhs,
            rw.rhs.clone(),
            rw.proof,
            cur_expr,
        );
        cur_ty = replace_at_path(&cur_ty, &rw.path, rw.rhs.shift(rw.binder_depth as isize, 0));
    }
    if !def_eq_with_locals(env, locals, &cur_ty, exp_ty).unwrap_or(false) {
        return None;
    }
    Some(cur_expr)
}
