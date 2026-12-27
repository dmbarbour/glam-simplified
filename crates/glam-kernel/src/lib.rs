//! `glam-kernel` — Tiny, zero-unsafe Quantitative Type Theory (`0`/`1`/`ω`) checker.
//!
//! Designed as a small, auditable Trusted Computing Base (`<= 2,500` LOC) with
//! strict proof irrelevance (`Prop`) and canonical de Bruijn hashing, ready to
//! mirror 1-to-1 in Lean 4 post-bootstrap.

pub mod check;
pub mod term;
pub mod usage;

pub use check::{Decl, Env, KernelError, check, infer_closed, whnf};
pub use term::Term;
pub use usage::Usage;

#[cfg(test)]
mod tests {
    use super::*;

    /// Environment modeling Scenario A's assembly primitives purely as abstract declarations
    /// (zero ISA primitives hardcoded inside `glam-kernel`).
    fn assembly_env() -> Env {
        let mut env = Env::new();
        // Cursor : Type 0
        env.insert_opaque("Cursor", Term::Type(0));
        // Obligation : Prop -> Type 0 (strictly linear — NO drop_obligation!)
        env.insert_opaque(
            "Obligation",
            Term::arrow(Usage::Zero, Term::Prop, Term::Type(0)),
        );
        // LabelDef : Prop -> Type 0 (strictly linear — must be placed once!)
        env.insert_opaque(
            "LabelDef",
            Term::arrow(Usage::Zero, Term::Prop, Term::Type(0)),
        );
        // split : (1 c : Cursor) -> (1 _ : Cursor) ⊗ Cursor
        env.insert_opaque(
            "split",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::sigma(
                    Usage::One,
                    Term::Global("Cursor".into()),
                    Term::Global("Cursor".into()),
                ),
            ),
        );
        // write_u64 : (1 c : Cursor) -> (ω v : U64) -> Cursor
        env.insert_opaque(
            "write_u64",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::arrow(Usage::Many, Term::U64Ty, Term::Global("Cursor".into())),
            ),
        );
        // concat : (1 a : Cursor) -> (1 b : Cursor) -> Cursor
        env.insert_opaque(
            "concat",
            Term::arrow(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::arrow(
                    Usage::One,
                    Term::Global("Cursor".into()),
                    Term::Global("Cursor".into()),
                ),
            ),
        );
        // drop_cursor : (1 c : Cursor) -> Unit (explicit affine drop for lazy slicing)
        env.insert_opaque(
            "drop_cursor",
            Term::arrow(Usage::One, Term::Global("Cursor".into()), Term::UnitTy),
        );
        // discharge : (0 p : Prop) -> (1 ob : Obligation p) -> (0 pf : p) -> Unit
        env.insert_opaque(
            "discharge",
            Term::pi(
                Usage::Zero,
                Term::Prop,
                Term::pi(
                    Usage::One,
                    Term::app(Term::Global("Obligation".into()), Term::Var(0)),
                    Term::pi(Usage::Zero, Term::Var(1), Term::UnitTy),
                ),
            ),
        );
        // Two distinct abstract proofs of the same Prop `P` (to test strict proof irrelevance).
        env.insert_opaque("P", Term::Prop);
        env.insert_opaque("p1", Term::Global("P".into()));
        env.insert_opaque("p2", Term::Global("P".into()));
        // Witness consumer indexed by a proof: F : (0 pf : P) -> Type 0
        env.insert_opaque(
            "F",
            Term::arrow(Usage::Zero, Term::Global("P".into()), Term::Type(0)),
        );
        env.insert_opaque(
            "mk_f",
            Term::app(Term::Global("F".into()), Term::Global("p1".into())),
        );
        env
    }

    #[test]
    fn qtt_semiring_laws() {
        let all = [Usage::Zero, Usage::One, Usage::Many];
        for &a in &all {
            assert_eq!(Usage::Zero + a, a);
            assert_eq!(a + Usage::Zero, a);
            assert_eq!(Usage::One * a, a);
            assert_eq!(a * Usage::One, a);
            assert_eq!(Usage::Zero * a, Usage::Zero);
            assert_eq!(a * Usage::Zero, Usage::Zero);
            for &b in &all {
                assert_eq!(a + b, b + a);
                assert_eq!(a * b, b * a);
                for &c in &all {
                    assert_eq!((a + b) + c, a + (b + c));
                    assert_eq!((a * b) * c, a * (b * c));
                    assert_eq!(a * (b + c), (a * b) + (a * c));
                }
            }
        }
    }

    #[test]
    fn linear_cursor_split_write_concat_passes() {
        let env = assembly_env();
        // \(1 c : Cursor) -> let (c1, c2) = split c in concat (write_u64 c1 1) (write_u64 c2 2)
        let term = Term::lam(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::let_pair(
                Term::app(Term::Global("split".into()), Term::Var(0)),
                Term::app(
                    Term::app(
                        Term::Global("concat".into()),
                        Term::app(
                            Term::app(Term::Global("write_u64".into()), Term::Var(1)),
                            Term::U64Val(1),
                        ),
                    ),
                    Term::app(
                        Term::app(Term::Global("write_u64".into()), Term::Var(0)),
                        Term::U64Val(2),
                    ),
                ),
            ),
        );
        let ty = Term::arrow(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::Global("Cursor".into()),
        );
        check(&env, &term, &ty).expect("valid linear cursor split/concat");
    }

    #[test]
    fn dropping_linear_obligation_is_rejected() {
        let env = assembly_env();
        // \(1 ob : Obligation P) -> ()   <-- ILLEGAL: silently drops linear obligation!
        let bad = Term::lam(
            Usage::One,
            Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
            Term::UnitVal,
        );
        let ty = Term::arrow(
            Usage::One,
            Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
            Term::UnitTy,
        );
        let err = check(&env, &bad, &ty).expect_err("must reject dropped obligation");
        assert!(matches!(
            err,
            KernelError::MultiplicityViolation {
                declared: Usage::One,
                consumed: Usage::Zero,
                ..
            }
        ));
    }

    #[test]
    fn duplicating_linear_cursor_is_rejected() {
        let env = assembly_env();
        // \(1 c : Cursor) -> concat c c   <-- ILLEGAL: duplicates linear cursor!
        let bad = Term::lam(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::app(
                Term::app(Term::Global("concat".into()), Term::Var(0)),
                Term::Var(0),
            ),
        );
        let ty = Term::arrow(
            Usage::One,
            Term::Global("Cursor".into()),
            Term::Global("Cursor".into()),
        );
        let err = check(&env, &bad, &ty).expect_err("must reject duplicated cursor");
        assert!(matches!(
            err,
            KernelError::MultiplicityViolation {
                declared: Usage::One,
                consumed: Usage::Many,
                ..
            }
        ));
    }

    #[test]
    fn runtime_use_of_erased_zero_binding_is_rejected() {
        let env = assembly_env();
        // \(0 x : U64) -> x   <-- ILLEGAL: erased value cannot leak to runtime!
        let bad = Term::lam(Usage::Zero, Term::U64Ty, Term::Var(0));
        let ty = Term::arrow(Usage::Zero, Term::U64Ty, Term::U64Ty);
        let err = check(&env, &bad, &ty).expect_err("must reject runtime use of erased binding");
        assert!(matches!(
            err,
            KernelError::MultiplicityViolation {
                declared: Usage::Zero,
                consumed: Usage::One,
                ..
            }
        ));
    }

    #[test]
    fn discharging_linear_obligation_with_erased_proof_passes() {
        let env = assembly_env();
        // \(0 pf : P) -> \(1 ob : Obligation P) -> discharge P ob pf
        let good = Term::lam(
            Usage::Zero,
            Term::Global("P".into()),
            Term::lam(
                Usage::One,
                Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
                Term::app(
                    Term::app(
                        Term::app(Term::Global("discharge".into()), Term::Global("P".into())),
                        Term::Var(0),
                    ),
                    Term::Var(1),
                ),
            ),
        );
        let ty = Term::arrow(
            Usage::Zero,
            Term::Global("P".into()),
            Term::arrow(
                Usage::One,
                Term::app(Term::Global("Obligation".into()), Term::Global("P".into())),
                Term::UnitTy,
            ),
        );
        check(&env, &good, &ty).expect("valid obligation discharge with erased proof");
    }

    #[test]
    fn branch_linear_mismatch_is_rejected() {
        let env = assembly_env();
        // \(ω b : Bool) -> \(1 c : Cursor) -> if b then drop_cursor c else ()
        let bad = Term::lam(
            Usage::Many,
            Term::BoolTy,
            Term::lam(
                Usage::One,
                Term::Global("Cursor".into()),
                Term::If {
                    cond: Box::new(Term::Var(1)),
                    then_br: Box::new(Term::app(Term::Global("drop_cursor".into()), Term::Var(0))),
                    else_br: Box::new(Term::UnitVal),
                },
            ),
        );
        let ty = Term::arrow(
            Usage::Many,
            Term::BoolTy,
            Term::arrow(Usage::One, Term::Global("Cursor".into()), Term::UnitTy),
        );
        let err = check(&env, &bad, &ty).expect_err("must reject mismatched linear branch");
        assert!(matches!(
            err,
            KernelError::BranchMultiplicityMismatch { .. }
        ));
    }

    #[test]
    fn strict_proof_irrelevance_identifies_distinct_proofs_of_same_prop() {
        let env = assembly_env();
        // `mk_f : F p1` must check against `F p2` because `p1, p2 : P` and `P : Prop`.
        let expected = Term::app(Term::Global("F".into()), Term::Global("p2".into()));
        check(&env, &Term::Global("mk_f".into()), &expected)
            .expect("strict Prop irrelevance should equate F p1 and F p2");
    }

    #[test]
    fn opaque_global_does_not_unfold_while_transparent_does() {
        let mut env = Env::new();
        env.insert_opaque("opaque_n", Term::U64Ty);
        env.insert_transparent("trans_n", Term::U64Ty, Term::U64Val(7));

        // refl : Eq U64 trans_n 7  -> PASSES (transparent unfolds)
        let eq_trans = Term::eq(Term::U64Ty, Term::Global("trans_n".into()), Term::U64Val(7));
        check(&env, &Term::refl(Term::U64Ty, Term::U64Val(7)), &eq_trans)
            .expect("transparent global unfolds");

        // refl : Eq U64 opaque_n 7 -> FAILS (opaque does NOT unfold)
        let eq_opaque = Term::eq(
            Term::U64Ty,
            Term::Global("opaque_n".into()),
            Term::U64Val(7),
        );
        assert!(check(&env, &Term::refl(Term::U64Ty, Term::U64Val(7)), &eq_opaque).is_err());
    }
}
