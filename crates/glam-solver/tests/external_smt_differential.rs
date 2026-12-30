//! External SMT differential oracle stress test (`z3` and `cvc5`).
//!
//! Kept in a dedicated integration target so the fast workspace gate runs with zero
//! external solver subprocesses while cone-of-effect gating (`guardrails.toml`)
//! automatically re-runs differential checking whenever `glam-verify` or `glam-solver`
//! changes.

use std::time::Duration;

use glam_solver::{ExternalSmtKind, ExternalSmtRunner, local_lrat_solver};
use glam_verify::{Pred, SymExpr, SymMem, VerificationCondition, VerifyOutcome};

fn c(v: u64) -> SymExpr {
    SymExpr::Const(v)
}

fn sym(n: &str) -> SymExpr {
    SymExpr::Sym(n.into())
}

fn add(a: SymExpr, b: SymExpr) -> SymExpr {
    SymExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: SymExpr, b: SymExpr) -> SymExpr {
    SymExpr::Sub(Box::new(a), Box::new(b))
}

fn bvand(a: SymExpr, b: SymExpr) -> SymExpr {
    SymExpr::And(Box::new(a), Box::new(b))
}

fn lshr(a: SymExpr, b: SymExpr) -> SymExpr {
    SymExpr::LShr(Box::new(a), Box::new(b))
}

fn ashr(a: SymExpr, b: SymExpr) -> SymExpr {
    SymExpr::AShr(Box::new(a), Box::new(b))
}

#[test]
fn stress_test_external_smt_differential_z3_and_cvc5() {
    let local = local_lrat_solver(Duration::from_secs(5));
    let solvers: Vec<ExternalSmtRunner> = [ExternalSmtKind::Z3, ExternalSmtKind::Cvc5]
        .into_iter()
        .filter_map(ExternalSmtRunner::detect)
        .collect();
    assert!(
        !solvers.is_empty(),
        "expected z3 or cvc5 installed for differential oracle testing"
    );

    let mask = ashr(sym("x"), c(63));
    let cases: Vec<(VerificationCondition, bool)> = vec![
        // Valid: align_up_16 with precondition
        (
            VerificationCondition::new(
                "diff_align_valid",
                vec![Pred::ULe(sym("x"), c(u64::MAX - 15))],
                Pred::ULe(sym("x"), bvand(add(sym("x"), c(15)), c(!15u64))),
            ),
            true,
        ),
        // Invalid: align_up_16 WITHOUT precondition (wraps on x >= 2^64 - 15!)
        (
            VerificationCondition::new(
                "diff_align_wrap_bug",
                vec![],
                Pred::ULe(sym("x"), bvand(add(sym("x"), c(15)), c(!15u64))),
            ),
            false,
        ),
        // Valid: overshift bvshl/bvlshr/bvashr semantics (shift >= 64)
        (
            VerificationCondition::new(
                "diff_overshift_zero",
                vec![Pred::ULe(c(64), sym("s"))],
                Pred::And(vec![
                    Pred::Eq(SymExpr::Shl(Box::new(sym("x")), Box::new(sym("s"))), c(0)),
                    Pred::Eq(lshr(sym("x"), sym("s")), c(0)),
                    Pred::Eq(ashr(sym("x"), sym("s")), mask),
                ]),
            ),
            true,
        ),
        // Valid: TLV wraparound-safe bounds check (`pos <= cap /\ len <= cap - pos ==> pos + len <= cap` and no wrap)
        (
            VerificationCondition::new(
                "diff_tlv_bounds_safe",
                vec![
                    Pred::ULe(sym("pos"), sym("cap")),
                    Pred::ULe(sym("len"), sub(sym("cap"), sym("pos"))),
                ],
                Pred::And(vec![
                    Pred::ULe(sym("pos"), add(sym("pos"), sym("len"))),
                    Pred::ULe(add(sym("pos"), sym("len")), sym("cap")),
                ]),
            ),
            true,
        ),
        // Invalid: classic buggy TLV check `pos + len <= cap` wraps when `len = 0xffffffffffffffff`!
        (
            VerificationCondition::new(
                "diff_tlv_bounds_wrap_bug",
                vec![
                    Pred::ULe(sym("pos"), sym("cap")),
                    Pred::ULe(add(sym("pos"), sym("len")), sym("cap")),
                ],
                Pred::ULe(sym("pos"), add(sym("pos"), sym("len"))),
            ),
            false,
        ),
        // Valid: SPSC ring buffer wraparound safety across 2^64 boundary!
        // `cap = 16`, `tail - head < 16`, `head != tail` ==> `(tail & 15) != (head & 15)`!
        (
            VerificationCondition::new(
                "diff_spsc_wraparound",
                vec![
                    Pred::ULt(sub(sym("tail"), sym("head")), c(16)),
                    Pred::Ne(sym("head"), sym("tail")),
                ],
                Pred::Ne(bvand(sym("tail"), c(15)), bvand(sym("head"), c(15))),
            ),
            true,
        ),
        // Invalid: SPSC off-by-one (`tail - head <= 16` allows collision!)
        (
            VerificationCondition::new(
                "diff_spsc_off_by_one",
                vec![
                    Pred::ULe(sub(sym("tail"), sym("head")), c(16)),
                    Pred::Ne(sym("head"), sym("tail")),
                ],
                Pred::Ne(bvand(sym("tail"), c(15)), bvand(sym("head"), c(15))),
            ),
            false,
        ),
        // Valid: McCarthy Ackermann array congruence
        (
            VerificationCondition::new(
                "diff_array_congruence",
                vec![Pred::Eq(sym("a"), sym("b"))],
                Pred::Eq(
                    SymExpr::Select(Box::new(SymMem::Init("m".into())), Box::new(sym("a"))),
                    SymExpr::Select(Box::new(SymMem::Init("m".into())), Box::new(sym("b"))),
                ),
            ),
            true,
        ),
        // Valid: Read-over-write same symbolic address (`select(store(m, a, v), b) == v` when `a == b`)
        (
            VerificationCondition::new(
                "diff_row_same_addr",
                vec![Pred::Eq(sym("a"), sym("b"))],
                Pred::Eq(
                    SymExpr::Select(
                        Box::new(SymMem::Store(
                            Box::new(SymMem::Init("m".into())),
                            Box::new(sym("a")),
                            Box::new(sym("v")),
                        )),
                        Box::new(sym("b")),
                    ),
                    sym("v"),
                ),
            ),
            true,
        ),
        // Invalid (SAT counterexample): Read-over-write WITHOUT `a != b` assumption may alias!
        (
            VerificationCondition::new(
                "diff_row_aliasing_sat_bug",
                vec![],
                Pred::Eq(
                    SymExpr::Select(
                        Box::new(SymMem::Store(
                            Box::new(SymMem::Init("m".into())),
                            Box::new(sym("a")),
                            Box::new(sym("v")),
                        )),
                        Box::new(sym("b")),
                    ),
                    SymExpr::Select(Box::new(SymMem::Init("m".into())), Box::new(sym("b"))),
                ),
            ),
            false,
        ),
        // Valid: Nested double store with non-aliasing (`a != c`, `b == c` -> reads second store `v2`)
        (
            VerificationCondition::new(
                "diff_row_nested_store",
                vec![Pred::Ne(sym("a"), sym("c")), Pred::Eq(sym("b"), sym("c"))],
                Pred::Eq(
                    SymExpr::Select(
                        Box::new(SymMem::Store(
                            Box::new(SymMem::Store(
                                Box::new(SymMem::Init("m".into())),
                                Box::new(sym("b")),
                                Box::new(sym("v2")),
                            )),
                            Box::new(sym("a")),
                            Box::new(sym("v1")),
                        )),
                        Box::new(sym("c")),
                    ),
                    sym("v2"),
                ),
            ),
            true,
        ),
        // Valid: Signed arithmetic right-shift sign preservation (`x <s 0 ==> (x >>s s) <s 0`)
        (
            VerificationCondition::new(
                "diff_signed_ashr_neg",
                vec![Pred::SLt(sym("x"), c(0))],
                Pred::SLt(ashr(sym("x"), sym("s")), c(0)),
            ),
            true,
        ),
        // Invalid (SAT counterexample): Signed vs unsigned comparison trap (`x <s 0` does NOT imply `x <u 10`!)
        (
            VerificationCondition::new(
                "diff_signed_vs_unsigned_trap",
                vec![Pred::SLt(sym("x"), c(0))],
                Pred::ULt(sym("x"), c(10)),
            ),
            false,
        ),
    ];

    for (vc, expect_valid) in &cases {
        let local_res = local.solve_via_lrat(vc);
        let local_ok = matches!(local_res, VerifyOutcome::Valid(_));
        assert_eq!(
            local_ok, *expect_valid,
            "local LRAT disagreed with expectation on {}: {local_res:?}",
            vc.name
        );
        if let VerifyOutcome::Valid(cert) = &local_res {
            glam_verify::verify_vc_lrat_witness(vc, &cert.witness_trace)
                .unwrap_or_else(|e| panic!("offline LRAT check failed on {}: {e}", vc.name));
        }
        for ext in &solvers {
            let ext_res = ext.solve_vc(vc, Duration::from_secs(5));
            let ext_ok = matches!(ext_res, VerifyOutcome::Valid(_));
            assert_eq!(
                local_ok,
                ext_ok,
                "DIFFERENTIAL MISMATCH between glam bit-blaster and {} on {}! ext={ext_res:?}",
                ext.kind.binary_name(),
                vc.name
            );
        }
    }
}
