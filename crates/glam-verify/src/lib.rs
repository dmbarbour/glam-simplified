//! `glam-verify` — Zero-dependency dual-level binary verification: symbolic `QF_ABV`
//! Hoare VCs, name-based typed `VCList` decoding (`vc_value`), Ackermannizer + Tseitin
//! bit-blaster + linear-time LRAT proof checker (`bitblast`/`lrat`), deterministic
//! parallel `ArgMin` superoptimization (`search`), SMT-LIB2 export, sidecar PCC
//! artifact packaging, and built-in timeout-guarded law mutation checking.

pub mod bitblast;
pub mod hoare;
pub mod lean_export;
pub mod lrat;
pub mod mutate;
pub mod search;
pub mod sync;
pub mod vc;
pub mod vc_sexpr;
pub mod vc_value;

pub use bitblast::{
    BitBlastError, BitBlastLimits, BitBlastedVc, ExternalSmtEscalation, SatDiscoveryBackend,
    SatDiscoveryResult, TieredSolver, bitblast_vc, eval_expr_concrete, eval_pred_concrete,
    verify_vc_lrat_witness, verify_witness_locally,
};
pub use hoare::{
    FnLogAddBug, LabelContract, SymState, TypedLabelDef, TypedLabelRef, VerifiedFrag,
    VerifiedFragBuilder, build_fn_log_add, concat_verified, package_pcc_dir, split_typed_label,
    split_typed_label_with_contract,
};
pub use lean_export::{
    ExportedLeanVc, LEAN_TOOLCHAIN_VERSION, LeanExportConfig, LeanExportPackage, LeanObjectExport,
    LeanVcExport, build_lean_export_package, export_erased_term_to_lean,
    export_resolved_object_to_lean, export_vc_set_to_lean, lean_escape_ident,
    sanitize_lean_comment, vc_to_lean_theorem,
};
pub use lrat::{CnfFormula, LratCheckStats, LratProof, LratStep, verify_lrat};
pub use mutate::{LawMutant, MutantOutcome, MutationCache, MutationReport, run_law_mutations};
pub use search::{
    ArgMinResult, SearchCandidate, SsaInst, SsaOp, SsaOpnd, StraightLineProg, SuperoptOutcome,
    SuperoptSpec, enumerate_ssa_candidates, parallel_argmin_search, superopt_bv64,
};
pub use vc::{
    BuiltInSymbolicSolver, MAX_VC_AST_DEPTH, Pred, PredTag, ProofCertificate, SolverBackend,
    SymExpr, SymExprTag, SymMem, SymMemTag, VCSet, VerificationCondition, VerifyCache,
    VerifyFailure, VerifyOutcome, VerifyReport, verify_vc_set, verify_vc_set_detailed,
};
pub use vc_sexpr::parse_vc_spec;
pub use vc_value::{
    decode_expr, decode_expr_with_obj, decode_mem, decode_mem_with_obj, decode_pred,
    decode_pred_with_obj, is_vc_data_type, vc_set_from_value, vc_set_from_value_with_obj,
};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glam_eval::{Artifact, Monoid, WriteOncePool};
    use glam_hash::GoalHash;

    use super::*;

    #[test]
    fn scenario_a_fn_log_add_verifies_for_align_16_and_32_with_sidecar_pcc() {
        let solver = BuiltInSymbolicSolver;
        let mut cache = VerifyCache::new();

        // 1. Default ABI (`stack_align = 16`): all Hoare splice + branch + postcondition VCs discharge!
        let (frag16, pool16) = build_fn_log_add(16, FnLogAddBug::None);
        let r1 = verify_vc_set(&solver, &mut cache, &frag16.vcs)
            .expect("fn_log_add (align=16) verifies cleanly");
        assert!(r1.solved_count >= 8);
        assert_eq!(r1.cached_count, 0);

        // 2. Re-verifying identical semantic VCs hits cache 100%!
        let r1_warm = verify_vc_set(&solver, &mut cache, &frag16.vcs).expect("warm cache");
        assert_eq!(r1_warm.solved_count, 0);
        assert_eq!(r1_warm.cached_count, r1.solved_count);

        // 3. Downstream deep override `ModTracing` changes `stack_align` from 16 -> 32:
        //    re-emits 32-byte frame and verifies automatically (reusing align-independent VCs!).
        let (frag32, pool32) = build_fn_log_add(32, FnLogAddBug::None);
        let r32 = verify_vc_set(&solver, &mut cache, &frag32.vcs)
            .expect("fn_log_add (align=32) verifies cleanly");
        assert!(
            r32.cached_count >= 3,
            "align-independent VCs should reuse cache"
        );

        // 4. Package sidecar PCC `Dir` and verify proof erasure & certificate binding!
        let (pcc_dir, bin_hash) =
            package_pcc_dir(&frag16, &pool16, &r1.certificates).expect("package pcc");
        let Artifact::Blob(bin_blob) = pcc_dir.open_path(&["bin", "fn_log_add"]).unwrap() else {
            panic!("expected binary blob");
        };
        let Artifact::Blob(cert_blob) = pcc_dir.open_path(&["proofs", "fn_log_add.cert"]).unwrap()
        else {
            panic!("expected cert blob");
        };
        let Artifact::Blob(smt_blob) = pcc_dir.open_path(&["proofs", "fn_log_add.smt2"]).unwrap()
        else {
            panic!("expected smt2 blob");
        };
        assert_eq!(bin_blob.content_hash(), bin_hash);
        let cert_str = String::from_utf8(cert_blob.to_bytes()).unwrap();
        assert!(cert_str.contains(&format!("binary_blake3={bin_hash}")));
        let smt_str = String::from_utf8(smt_blob.to_bytes()).unwrap();
        assert!(smt_str.contains("(set-logic QF_BV)"));

        // Ensure align=32 produced a distinct binary hash (different `addi sp, sp, -32`).
        let (_, bin_hash_32) =
            package_pcc_dir(&frag32, &pool32, &r32.certificates).expect("package 32");
        assert_ne!(bin_hash, bin_hash_32);
    }

    #[test]
    fn built_in_law_mutation_testing_kills_real_bugs_and_bounds_infinite_loops() {
        let mut law_h = GoalHash::hasher();
        law_h.write_str("fn_log_add_hoare_laws");
        let law_hash = GoalHash::from_digest(law_h.finish());

        let mutants = vec![
            LawMutant::new("forget_restore_s0", law_hash, "m1", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::ForgetRestoreS0);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("misaligned_stack_frame", law_hash, "m2", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::MisalignedFrame);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("off_by_one_return", law_hash, "m3", || {
                let (frag, _) = build_fn_log_add(16, FnLogAddBug::OffByOneReturn);
                let mut cache = VerifyCache::new();
                verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs)
                    .map(|_| ())
                    .map_err(|(n, r)| format!("{n}: {r}"))
            }),
            LawMutant::new("pool_drop_conflict_check", law_hash, "m4", || {
                // Broken merge that overwrites instead of detecting conflict breaks commutativity!
                let mut a = WriteOncePool::new();
                a.ensure(1u64, 10u64);
                let mut b = WriteOncePool::new();
                b.ensure(1u64, 20u64);
                let merged = a.combine(b);
                if merged.finalize().is_ok() {
                    Ok(())
                } else {
                    Err("conflict detected by JoinSemilattice law".into())
                }
            }),
            LawMutant::new_cancellable("infinite_loop_mutant", law_hash, "m5_loop", |cancel| {
                while !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(())
            })
            .with_allow_timeout(true),
        ];

        let mut mut_cache = MutationCache::new();
        let report = run_law_mutations(mutants, &mut mut_cache, Duration::from_millis(40));
        assert!(
            report.all_caught(),
            "zero mutants should survive: {report:?}"
        );
        assert_eq!(report.killed, 4);
        assert_eq!(report.timed_out, 1);
        assert_eq!(report.survived, 0);
        assert!(
            report.elapsed_ms < 250.0,
            "timeout-guarded suite must finish fast without hanging: {:.1}ms",
            report.elapsed_ms
        );

        // Re-running deterministic killed mutants hits `MutationCache`!
        let replay = vec![LawMutant::new("forget_restore_s0", law_hash, "m1", || {
            panic!("should hit cache without executing!")
        })];
        let r2 = run_law_mutations(replay, &mut mut_cache, Duration::from_millis(40));
        assert_eq!(r2.cached, 1);
        assert_eq!(r2.killed, 1);
    }

    #[test]
    fn declarative_hoare_prog_sexpr_verifies_rv64_and_x86_64_and_rejects_broken_frame() {
        let rv64_spec = r#"
            (hoare-prog "rv64_add_frame"
              (align 16)
              (ops
                (addi sp sp -16)
                (sd ra sp 8)
                (sd s0 sp 0)
                (assert-aligned sp 16)
                (add s0 a0 a1)
                (mv a0 s0)
                (ld s0 sp 0)
                (ld ra sp 8)
                (addi sp sp 16))
              (post
                (= cur.sp init.sp)
                (= cur.ra init.ra)
                (= cur.s0 init.s0)
                (= cur.a0 (+ init.a0 init.a1))))
        "#;
        let vcs = parse_vc_spec(rv64_spec).expect("parse rv64 hoare-prog");
        let mut cache = VerifyCache::new();
        let rep = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs)
            .expect("rv64 hoare-prog verifies!");
        assert!(rep.solved_count >= 5);

        let x86_spec = r#"
            (hoare-prog "x86_64_exit42"
              (align 16)
              (ops
                (addi rsp rsp -16)
                (sd rbp rsp 0)
                (assert-aligned rsp 16)
                (mov64 rax 60)
                (mov64 rdi 42)
                (ld rbp rsp 0)
                (addi rsp rsp 16))
              (post
                (= cur.rsp init.rsp)
                (= cur.rbp init.rbp)
                (= cur.rax 60)
                (= cur.rdi 42)))
        "#;
        let vcs_x86 = parse_vc_spec(x86_spec).expect("parse x86 hoare-prog");
        let rep_x86 = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs_x86)
            .expect("x86-64 hoare-prog verifies!");
        assert!(rep_x86.solved_count >= 5);

        // Broken mutant forgetting to restore `rbp` MUST fail verification!
        let broken = x86_spec.replace("(ld rbp rsp 0)", "(mov64 rbp 999)");
        let vcs_bad = parse_vc_spec(&broken).expect("parse broken");
        assert!(verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &vcs_bad).is_err());
    }

    #[test]
    fn qfabv_mccarthy_memory_implies_and_value_data_adapter_verify_cleanly() {
        use glam_eval::Value;
        use glam_kernel::IntKind;

        let sp = SymExpr::Sym("init.sp".into());
        let ra = SymExpr::Sym("init.ra".into());
        let s0 = SymExpr::Sym("init.s0".into());
        let m0 = SymMem::Init("init.mem".into());
        // Store `ra` at `sp + 8`, then store `s0` at `sp` -> `select(m2, sp + 8)` reduces to `ra`!
        let m1 = SymMem::store(
            m0,
            SymExpr::bv_add(sp.clone(), SymExpr::Const(8)),
            ra.clone(),
        );
        let m2 = SymMem::store(m1, sp.clone(), s0.clone());
        let loaded_ra = SymExpr::select(m2.clone(), SymExpr::bv_add(sp.clone(), SymExpr::Const(8)));
        assert_eq!(loaded_ra, ra);

        // Unreduced symbolic select produces valid `(set-logic QF_ABV)` SMT-LIB2!
        let unk_addr = SymExpr::Sym("ptr".into());
        let vc_abv = VerificationCondition::new(
            "abv_query",
            vec![Pred::eq(unk_addr.clone(), sp.clone())],
            Pred::eq(SymExpr::select(m2, unk_addr), s0),
        );
        let smt2 = vc_abv.to_smt2_query();
        assert!(smt2.contains("(set-logic QF_ABV)"));
        assert!(smt2.contains("(Array (_ BitVec 64) (_ BitVec 64))"));

        // Direct `Value::Data` (`VC` -> `VCSet`) decoding without strings!
        // Canonical alphabetical order: Expr: 0=AShr, 1=Add, 2=And, 3=Const; Pred: 2=Eq; PredList: 0=PCons, 1=PNil; VC: 0=MkVC.
        let v_const = |n: u64| Value::data("logic.Expr", 3, vec![Value::Int(IntKind::U64, n)]);
        let v_add = Value::data("logic.Expr", 1, vec![v_const(19), v_const(23)]);
        let v_eq = Value::data("logic.Pred", 2, vec![v_add, v_const(42)]);
        let v_vc = Value::data(
            "logic.VC",
            0,
            vec![
                Value::str("typed_19_plus_23"),
                Value::data("logic.PredList", 1, vec![]),
                v_eq,
            ],
        );
        let set = vc_set_from_value(&v_vc).expect("decode Value::Data VC");
        let mut cache = VerifyCache::new();
        let rep = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set)
            .expect("Value::Data VC verifies!");
        assert_eq!(rep.solved_count, 1);

        // Also test `vc_set_from_value_with_obj` when a user extends `Expr` with an extra
        // constructor (`AAExtra`) that shifts every constructor index by +1!
        use glam_obj::{SpecNode, SpecStore, parse_tx_sexpr, resolve_object};
        let mut store = SpecStore::new();
        let doc = parse_tx_sexpr(
            r#"(:tx
                (:data Expr () (AAExtra ($ :U64)) (Const ($ :U64)) (Add ($ .) ($ .)))
                (:data Pred () (Eq ($ ^Expr) ($ ^Expr)))
                (:data PredList () (PNil))
                (:data VC () (MkVC ($ :Str) ($ ^PredList) ($ ^Pred))))"#,
        )
        .expect("parse custom VC schema");
        let schema_spec = store.insert(SpecNode {
            parents: doc.delta.add_parents,
            clauses: doc.delta.clauses,
        });
        let obj = resolve_object(&mut store, schema_spec).expect("resolve schema");
        // In this custom Expr: 0=AAExtra, 1=Add, 2=Const!
        let c = |n: u64| Value::data("Expr", 2, vec![Value::Int(IntKind::U64, n)]);
        let custom_vc = Value::data(
            "VC",
            0,
            vec![
                Value::str("shifted_ctor_vc"),
                Value::data("PredList", 0, vec![]),
                Value::data(
                    "Pred",
                    0,
                    vec![Value::data("Expr", 1, vec![c(10), c(33)]), c(43)],
                ),
            ],
        );
        let custom_set = vc_set_from_value_with_obj(&obj, &custom_vc)
            .expect("decode shifted-ctor Value::Data via ResolvedObject");
        let rep2 = verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &custom_set)
            .expect("shifted VC verifies!");
        assert_eq!(rep2.solved_count, 1);
    }

    #[test]
    fn audit_v1_goalhash_smt_ident_aligned_and_model_soundness() {
        // AUD-017: Trojan disconnected contradictory assumptions MUST NOT prove Pred::False
        // or poison VerifyCache under identical GoalHash!
        let vc_trojan = VerificationCondition::new(
            "trojan",
            vec![
                Pred::eq(SymExpr::Sym("junk".into()), SymExpr::Const(0)),
                Pred::ne(SymExpr::Sym("junk".into()), SymExpr::Const(0)),
            ],
            Pred::False,
        );
        let vc_false = VerificationCondition::new("false", vec![], Pred::False);
        assert_eq!(vc_trojan.goal_hash(), vc_false.goal_hash());
        let mut cache = VerifyCache::new();
        let mut set1 = VCSet::new();
        set1.push(vc_trojan.clone());
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set1).is_err(),
            "AUD-017: BuiltInSymbolicSolver must evaluate only relevant_assumptions matching GoalHash"
        );
        let mut set2 = VCSet::new();
        set2.push(vc_false);
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &set2).is_err(),
            "AUD-017: VerifyCache must not be poisoned to prove Pred::False"
        );
        // Also verify_counterexample must check only relevant_assumptions (no spurious SECURITY error
        // on satisfiable disconnected assumption y == 1):
        let vc_disconn = VerificationCondition::new(
            "disconn_sat",
            vec![Pred::eq(SymExpr::Sym("y".into()), SymExpr::Const(1))],
            Pred::eq(SymExpr::Sym("x".into()), SymExpr::Const(0)),
        );
        let bb = bitblast_vc(&vc_disconn, &BitBlastLimits::default()).unwrap();
        // Model setting all vars to false gives x = 0? Set x = 1:
        let mut model = vec![false; bb.cnf.num_vars as usize + 1];
        if let Some(xbits) = bb.sym_bits.get("sym:x") {
            model[xbits[0] as usize] = true; // x = 1 != 0
        }
        bb.verify_counterexample(&vc_disconn, &model)
            .expect("AUD-017: disconnected assumption y==1 must not reject valid counterexample");

        // AUD-018: smt_ident must be collision-free (`a.b` vs `a_b` vs `a-b`)
        let vc_alias = VerificationCondition::new(
            "alias_bug",
            vec![],
            Pred::eq(SymExpr::Sym("a.b".into()), SymExpr::Sym("a_b".into())),
        );
        let smt = vc_alias.to_smt2_query();
        assert_eq!(
            smt.matches("(declare-const ").count(),
            2,
            "AUD-018: Sym(\"a.b\") and Sym(\"a_b\") must declare two distinct SMT2 constants:\n{smt}"
        );

        // AUD-019: Pred::Aligned(e, 0) must NEVER be vacuously true, and non-pow2 must be exact
        let vc_zero = VerificationCondition::new(
            "align_zero",
            vec![],
            Pred::aligned(SymExpr::Sym("x".into()), 0),
        );
        assert!(
            matches!(
                BuiltInSymbolicSolver.solve(&vc_zero),
                VerifyOutcome::Refuted { .. }
            ),
            "AUD-019: Aligned(x, 0) must be refuted in BuiltInSymbolicSolver"
        );
        assert!(
            !eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(0), 0),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: Aligned(0, 0) must be false concretely"
        );
        assert!(
            vc_zero.to_smt2_query().contains("(not false)"),
            "AUD-019: Aligned(x, 0) must emit false in SMT2:\n{}",
            vc_zero.to_smt2_query()
        );
        let vc_nonpow2_assump = VerificationCondition::new(
            "align_3_exfalso",
            vec![Pred::aligned(SymExpr::Sym("x".into()), 3)],
            Pred::eq(SymExpr::Sym("x".into()), SymExpr::Const(1)),
        );
        assert!(
            matches!(
                bitblast_vc(&vc_nonpow2_assump, &BitBlastLimits::default()),
                Err(BitBlastError::UnsupportedAlignment(3))
            ),
            "AUD-019: non-power-of-two Aligned(x, 3) must fail closed in bitblast (never FALSE_LIT)"
        );
        let smt3 = Pred::aligned(SymExpr::Const(1), 3).to_smt2();
        assert!(
            smt3.contains("bvurem"),
            "AUD-019: non-power-of-two Aligned must emit bvurem in SMT2, got {smt3}"
        );
        assert!(
            eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(9), 3),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: 9 % 3 == 0 must be true concretely"
        );
        assert!(
            !eval_pred_concrete(
                &Pred::aligned(SymExpr::Const(1), 3),
                &Default::default(),
                &Default::default()
            ),
            "AUD-019: 1 % 3 != 0 must be false concretely"
        );

        // AUD-029: decode_full_model must not let Sym("reg:r0") overwrite InitReg(0)
        let vc_ns = VerificationCondition::new(
            "ns_clash",
            vec![],
            Pred::eq(SymExpr::Sym("reg:r0".into()), SymExpr::InitReg(0)),
        );
        let bb_ns = bitblast_vc(&vc_ns, &BitBlastLimits::default()).unwrap();
        let mut model_ns = vec![false; bb_ns.cnf.num_vars as usize + 1];
        if let Some(sbits) = bb_ns.sym_bits.get("sym:reg:r0") {
            model_ns[sbits[0] as usize] = true; // sym:reg:r0 = 1, reg:r0 = 0
        }
        bb_ns
            .verify_counterexample(&vc_ns, &model_ns)
            .expect("AUD-029: sym:reg:r0 must not overwrite reg:r0 in decode_full_model");

        // AUD-030: Unary And/Or must not emit invalid SMT2 `(and p)` / `(or p)`
        assert_eq!(Pred::And(vec![Pred::True]).to_smt2(), "true");
        assert_eq!(Pred::Or(vec![Pred::False]).to_smt2(), "false");
    }

    #[test]
    fn audit_v3_vc_sexpr_hoare_and_vc_value_soundness() {
        use crate::hoare::reg;
        // AUD-021a: hoare-prog memory aliasing soundness (a0 == a1 overwritten with 99 must fail a0 == 42!)
        let alias_prog = r#"
            (hoare-prog "alias_bug"
              (pre (= init.a0 init.a1))
              (ops (mov64 t0 42) (mov64 t1 99) (sd t0 a0 0) (sd t1 a1 0) (ld a0 a0 0))
              (post (= cur.a0 42)))
        "#;
        let alias_vcs = parse_vc_spec(alias_prog).expect("parse alias_prog");
        let mut cache = VerifyCache::new();
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &alias_vcs).is_err(),
            "AUD-021a: aliasing store through a1 == a0 must refute cur.a0 == 42"
        );

        // AUD-021b: x86-64 `(align 16)` must NOT assert Aligned(init.rdx, 16)!
        let rdx_prog = r#"
            (hoare-prog "x86_rdx_bug"
              (align 16)
              (pre (= init.rdx 1))
              (ops)
              (post false))
        "#;
        let rdx_vcs = parse_vc_spec(rdx_prog).expect("parse rdx_prog");
        assert!(
            verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &rdx_vcs).is_err(),
            "AUD-021b: x86-64 align 16 must NOT assume init.rdx % 16 == 0 (proving false)"
        );

        // AUD-021c: RV64 zero/x0 must be immutable 0 (never writable, never alias rax)
        let zero_prog = r#"
            (hoare-prog "rv64_zero_immutable"
              (ops (mov64 zero 99))
              (post (= cur.zero 0)))
        "#;
        let zero_vcs = parse_vc_spec(zero_prog).expect("parse zero_prog");
        verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &zero_vcs)
            .expect("AUD-021c: RV64 zero/x0 must remain constant 0 after mov64 zero 99");

        // AUD-025: Duplicate `(goal ...)` in `(vc ...)` must be rejected (never drop earlier goal!)
        let dup_goal = r#"(vc "dropped_obligation" (goal (= 1 2)) (goal true))"#;
        assert!(
            parse_vc_spec(dup_goal).is_err(),
            "AUD-025: duplicate (goal ...) clause must return Err"
        );

        // AUD-022: hoare.rs emit_opaque_call must clobber RA!
        let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
            SymExpr::InitReg(reg::SP),
            16,
        )]));
        b.emit_opaque_call("fn_report", 16);
        assert_ne!(
            b.state().reg(reg::RA),
            SymExpr::InitReg(reg::RA),
            "AUD-022: emit_opaque_call (jal ra, 0) must clobber RA in SymState"
        );

        // AUD-028: vc_set_from_value_with_obj must FAIL CLOSED on missing DataDecl (no silent canonical fallback)
        let mut empty_store = glam_obj::SpecStore::new();
        let empty_sh = empty_store.insert(glam_obj::SpecNode::new());
        let empty_obj = glam_obj::resolve_object(&mut empty_store, empty_sh).unwrap();
        let dummy_vc_val = glam_eval::Value::data(
            "alias.VC",
            0,
            vec![
                glam_eval::Value::str("x"),
                glam_eval::Value::data("alias.PredList", 0, vec![]),
                glam_eval::Value::data("alias.Pred", 0, vec![]),
            ],
        );
        assert!(
            vc_set_from_value_with_obj(&empty_obj, &dummy_vc_val).is_err(),
            "AUD-028: vc_set_from_value_with_obj must fail closed when DataDecl is missing in ResolvedObject"
        );

        // AUD-032: package_pcc_dir must escape multi-line LRAT trace and strip newlines from vc.name
        let (mut frag, pool) = build_fn_log_add(16, FnLogAddBug::None);
        frag.vcs.push(VerificationCondition::new(
            "evil\n(assert false)",
            vec![],
            Pred::True,
        ));
        let certs = vec![ProofCertificate {
            goal_hash: *frag.vcs.iter().next().unwrap().0,
            backend: "glam-lrat-v1".into(),
            witness_trace: "lrat-v1:\n1 0 1 0\n".into(),
        }];
        let (dir, _) = package_pcc_dir(&frag, &pool, &certs).unwrap();
        let smt_bytes = match dir.open_path(&["proofs", "fn_log_add.smt2"]).unwrap() {
            glam_eval::Artifact::Blob(b) => String::from_utf8(b.to_bytes()).unwrap(),
            _ => panic!("expected blob"),
        };
        assert!(
            !smt_bytes.contains("\n(assert false)"),
            "AUD-032: vc.name newlines must be sanitized in .smt2 comments"
        );
        let cert_bytes = match dir.open_path(&["proofs", "fn_log_add.cert"]).unwrap() {
            glam_eval::Artifact::Blob(b) => String::from_utf8(b.to_bytes()).unwrap(),
            _ => panic!("expected blob"),
        };
        assert_eq!(
            cert_bytes
                .lines()
                .filter(|l| l.starts_with("goal="))
                .count(),
            1,
            "AUD-032: multi-line LRAT trace must stay framed on one cert line:\n{cert_bytes}"
        );
        assert!(
            !cert_bytes.lines().any(|l| l == "1 0 1 0"),
            "AUD-032: raw LRAT newline must be escaped in .cert:\n{cert_bytes}"
        );
    }

    #[test]
    fn audit_v4_lrat_hardening_mutate_panic_and_search_determinism() {
        // AUD-023a: i32::MIN literal, i64::MIN hint, huge OOM var, lit==0, truncated/trailing lines
        assert!(
            LratProof::parse_ascii("1 -2147483648 0 0\n").is_err(),
            "AUD-023a: i32::MIN literal must be rejected at parse time (no negation overflow)"
        );
        assert!(
            LratProof::parse_ascii("1 2000000000 0 0\n").is_err(),
            "AUD-023b: out-of-range variable ID must be rejected (no 32 GiB OOM DoS)"
        );
        assert!(
            LratProof::parse_ascii("1 1 0 -9223372036854775808 0\n").is_err(),
            "AUD-023c: i64::MIN RAT hint must be rejected (no negation overflow)"
        );
        assert!(
            LratProof::parse_ascii("1 1 2\n").is_err(),
            "AUD-023d: truncated add line missing trailing 0 must be rejected"
        );
        assert!(
            LratProof::parse_ascii("1 0 0 garbage\n").is_err(),
            "AUD-023e: trailing garbage after final 0 must be rejected"
        );
        // Rust API lit == 0 rejection
        let mut bad_cnf = CnfFormula::new();
        bad_cnf.add_clause(vec![0]);
        let empty_proof = LratProof::parse_ascii("2 0 1 0\n").unwrap();
        assert!(
            verify_lrat(&bad_cnf, &empty_proof).is_err(),
            "AUD-023f: literal 0 in CNF must be rejected"
        );
        // Duplicate literal [1, 1] in clause must propagate cleanly as unit 1
        let mut dup_cnf = CnfFormula::new();
        dup_cnf.add_clause(vec![1, 1]);
        dup_cnf.add_clause(vec![-1]);
        let dup_proof = LratProof::parse_ascii("3 0 1 2 0\n").unwrap();
        verify_lrat(&dup_cnf, &dup_proof)
            .expect("AUD-023g: duplicate literal [1, 1] should propagate as unit 1");

        // AUD-026: Panicking mutant harness must NOT be cached as `Killed` or pass `all_caught()`
        let mut mcache = MutationCache::new();
        let panic_gh = VerificationCondition::new("p", vec![], Pred::True).goal_hash();
        let panic_mut = LawMutant::new("panicking_harness", panic_gh, "panic_v4", || {
            panic!("accidental test harness panic");
        });
        let mrep = run_law_mutations(vec![panic_mut], &mut mcache, Duration::from_millis(500));
        assert!(
            !mrep.all_caught(),
            "AUD-026: panicking mutant must NOT pass all_caught(): {mrep:?}"
        );
        assert_eq!(
            mcache.len(),
            0,
            "AUD-026: panicking mutant must NOT be cached in MutationCache"
        );

        // AUD-027a: StraightLineProg::eval_concrete must NOT panic on > 16 instructions!
        let long_prog = StraightLineProg {
            input_names: vec!["x".into()],
            insts: vec![
                SsaInst {
                    op: SsaOp::Add,
                    lhs: SsaOpnd::Input(0),
                    rhs: SsaOpnd::Imm(1),
                };
                20
            ],
        };
        assert_eq!(
            long_prog.eval_concrete(&[41]),
            42,
            "AUD-027a: eval_concrete must handle > 16 instructions without panicking"
        );

        // AUD-027b: parallel_argmin_search must break equal-canonical-key ties deterministically (1T == 4T)
        let cands: Vec<SearchCandidate<usize>> = (0..16usize)
            .map(|i| SearchCandidate {
                cost: 1,
                canonical_key: "same_key".into(),
                item: i,
            })
            .collect();
        let r1 = parallel_argmin_search(cands.clone(), 1, &|&item| {
            if item == 0 {
                std::thread::sleep(Duration::from_millis(15));
            }
            Some(item)
        })
        .unwrap();
        let r4 = parallel_argmin_search(cands, 4, &|&item| {
            if item == 0 {
                std::thread::sleep(Duration::from_millis(15));
            }
            Some(item)
        })
        .unwrap();
        assert_eq!(
            r1.item, r4.item,
            "AUD-027b: parallel_argmin_search must select identical tie-break item on 1T vs 4T"
        );
    }

    #[test]
    fn track5_three_way_arith_parity_all_8_int_widths_and_lrat_forgery_fuzz() {
        use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
        use glam_kernel::{ArithOp, IntKind, PrimOp, Term};
        use glam_obj::{CheckCache, SpecNode, SpecStore, check_object};

        // Empty object evaluator for pure primop evaluation
        let mut store = SpecStore::new();
        let sh = store.insert(SpecNode::new());
        let k_env = std_eval_env();
        let rep = check_object(&mut store, &mut CheckCache::new(), &k_env, sh).unwrap();
        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());

        let all_kinds = [
            IntKind::U8,
            IntKind::U16,
            IntKind::U32,
            IntKind::U64,
            IntKind::I8,
            IntKind::I16,
            IntKind::I32,
            IntKind::I64,
        ];

        // 1. Track 5.1: Exhaustive boundary 3-way parity across ALL 8 integer widths!
        //    (glam-kernel::eval_prim == glam-eval::ObjectEvaluator == glam-verify::SymExpr/bitblast)
        for k in all_kinds {
            let max_u = k.mask();
            let half = 1u64 << (k.bits() - 1);
            let mut edges = vec![0u64, 1, 2, max_u.wrapping_sub(1) & max_u, max_u];
            if k.is_signed() {
                edges.extend([
                    half,                          // MIN
                    (half + 1) & max_u,            // MIN + 1
                    (half - 1) & max_u,            // MAX
                    (half - 2) & max_u,            // MAX - 1
                    max_u.wrapping_sub(1) & max_u, // -2
                ]);
            }
            edges.sort_unstable();
            edges.dedup();

            // Binary scalar ops (wrap arith, bitwise, compare, carry/borrow/wide, ok/opt)
            for &a in &edges {
                for &b in &edges {
                    for op in [
                        PrimOp::IntAddWrap(k),
                        PrimOp::IntSubWrap(k),
                        PrimOp::IntMulWrap(k),
                        PrimOp::IntAnd(k),
                        PrimOp::IntOr(k),
                        PrimOp::IntXor(k),
                        PrimOp::IntEq(k),
                        PrimOp::IntNe(k),
                        PrimOp::IntLt(k),
                        PrimOp::IntLe(k),
                        PrimOp::IntAddCarry(k),
                        PrimOp::IntSubBorrow(k),
                        PrimOp::IntMulWide(k),
                        PrimOp::IntArithOk(k, ArithOp::Add),
                        PrimOp::IntArithOk(k, ArithOp::Sub),
                        PrimOp::IntArithOk(k, ArithOp::Mul),
                        PrimOp::IntArithOk(k, ArithOp::Div),
                        PrimOp::IntArithOk(k, ArithOp::Rem),
                        PrimOp::IntOpt(k, ArithOp::Add),
                        PrimOp::IntOpt(k, ArithOp::Sub),
                        PrimOp::IntOpt(k, ArithOp::Mul),
                        PrimOp::IntOpt(k, ArithOp::Div),
                        PrimOp::IntOpt(k, ArithOp::Rem),
                    ] {
                        let args = vec![Term::IntVal(k, a), Term::IntVal(k, b)];
                        let term = Term::prim(op, args);
                        let whnf_res = glam_kernel::whnf(&k_env, &term, 1_000)
                            .unwrap_or_else(|e| panic!("whnf failed for {op:?}({a},{b}): {e}"));
                        let eval_res = ev
                            .eval_term(&term, &[])
                            .unwrap_or_else(|e| panic!("eval failed for {op:?}({a},{b}): {e}"));
                        match (&whnf_res, &eval_res) {
                            (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                assert_eq!(
                                    (*wk, *wv),
                                    (*ek, *evv),
                                    "whnf!=eval for {op:?}({a},{b})"
                                );
                            }
                            (Term::BoolVal(wb), Value::Bool(eb)) => {
                                assert_eq!(*wb, *eb, "whnf!=eval for {op:?}({a},{b})");
                            }
                            (Term::Pair { fst, snd, .. }, Value::Pair(pair)) => {
                                let (ef, es) = pair.as_ref();
                                match (fst.as_ref(), ef) {
                                    (Term::BoolVal(wb), Value::Bool(eb)) => {
                                        assert_eq!(*wb, *eb, "pair.fst mismatch {op:?}({a},{b})");
                                    }
                                    (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                        assert_eq!(
                                            (*wk, *wv),
                                            (*ek, *evv),
                                            "pair.fst mismatch {op:?}({a},{b})"
                                        );
                                    }
                                    other => panic!("unexpected pair.fst {other:?}"),
                                }
                                match (snd.as_ref(), es) {
                                    (Term::IntVal(wk, wv), Value::Int(ek, evv)) => {
                                        assert_eq!(
                                            (*wk, *wv),
                                            (*ek, *evv),
                                            "pair.snd mismatch {op:?}({a},{b})"
                                        );
                                    }
                                    other => panic!("unexpected pair.snd {other:?}"),
                                }
                            }
                            other => panic!("shape mismatch whnf vs eval for {op:?}: {other:?}"),
                        }

                        // 3rd engine check (`glam-verify` bitblast/symbolic) for 64-bit ops!
                        if k == IntKind::U64 {
                            let se = match op {
                                PrimOp::IntAddWrap(_) => Some(SymExpr::Add(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntSubWrap(_) => Some(SymExpr::Sub(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntMulWrap(_) => Some(SymExpr::Mul(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntAnd(_) => Some(SymExpr::And(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntOr(_) => Some(SymExpr::Or(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                PrimOp::IntXor(_) => Some(SymExpr::Xor(
                                    SymExpr::Const(a).into(),
                                    SymExpr::Const(b).into(),
                                )),
                                _ => None,
                            };
                            if let Some(expr) = se {
                                let Term::IntVal(IntKind::U64, expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new(
                                    "parity_u64",
                                    vec![],
                                    Pred::Eq(expr, SymExpr::Const(expected)),
                                );
                                assert!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    "3-way mismatch bitblast/symbolic for {op:?}({a},{b}) != {expected}"
                                );
                            }
                            let pr = match op {
                                PrimOp::IntLt(_) => {
                                    Some(Pred::ULt(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                PrimOp::IntLe(_) => {
                                    Some(Pred::ULe(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                _ => None,
                            };
                            if let Some(pred) = pr {
                                let Term::BoolVal(expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new("parity_u64_cmp", vec![], pred);
                                assert_eq!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    expected,
                                    "3-way cmp mismatch for {op:?}({a},{b})"
                                );
                            }
                        } else if k == IntKind::I64 {
                            let pr = match op {
                                PrimOp::IntLt(_) => {
                                    Some(Pred::SLt(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                PrimOp::IntLe(_) => {
                                    Some(Pred::SLe(SymExpr::Const(a), SymExpr::Const(b)))
                                }
                                _ => None,
                            };
                            if let Some(pred) = pr {
                                let Term::BoolVal(expected) = whnf_res else {
                                    unreachable!();
                                };
                                let vc = VerificationCondition::new("parity_i64_cmp", vec![], pred);
                                assert_eq!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    expected,
                                    "3-way signed cmp mismatch for {op:?}({a},{b})"
                                );
                            }
                        }
                    }

                    // Shift boundary amounts: 0, 1, w-1, w, w+1, 64, u64::MAX
                    for sh in [
                        0u64,
                        1,
                        (k.bits() - 1) as u64,
                        k.bits() as u64,
                        (k.bits() + 1) as u64,
                        64,
                        u64::MAX,
                    ] {
                        for op in [PrimOp::IntShl(k), PrimOp::IntShr(k)] {
                            let sh_norm = k.normalize(sh);
                            let term =
                                Term::prim(op, vec![Term::IntVal(k, a), Term::IntVal(k, sh_norm)]);
                            let Term::IntVal(wk, wv) =
                                glam_kernel::whnf(&k_env, &term, 1_000).unwrap()
                            else {
                                panic!("expected IntVal from shift");
                            };
                            let Value::Int(ek, evv) = ev.eval_term(&term, &[]).unwrap() else {
                                panic!("expected Value::Int from shift");
                            };
                            assert_eq!(
                                (wk, wv),
                                (ek, evv),
                                "shift whnf!=eval {op:?}({a},{sh_norm})"
                            );
                            // For in-range shifts (`sh_norm < 64`), SMT-LIB2 `bvshl`/`bvlshr`/`bvashr`
                            // agree bit-for-bit with hardware-masked `glam` shifts!
                            if sh_norm < 64
                                && (k == IntKind::U64
                                    || (k == IntKind::I64 && matches!(op, PrimOp::IntShr(_))))
                            {
                                let se = match op {
                                    PrimOp::IntShl(_) => SymExpr::Shl(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    PrimOp::IntShr(IntKind::U64) => SymExpr::LShr(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    PrimOp::IntShr(IntKind::I64) => SymExpr::AShr(
                                        SymExpr::Const(a).into(),
                                        SymExpr::Const(sh_norm).into(),
                                    ),
                                    _ => unreachable!(),
                                };
                                let vc = VerificationCondition::new(
                                    "parity_shift",
                                    vec![],
                                    Pred::Eq(se, SymExpr::Const(wv)),
                                );
                                assert!(
                                    matches!(
                                        BuiltInSymbolicSolver.solve(&vc),
                                        VerifyOutcome::Valid(_)
                                    ),
                                    "3-way shift mismatch for {op:?}({a},{sh_norm}) -> {wv}"
                                );
                            }
                        }
                    }
                }
                // Cross-width casts across all 8x8 = 64 pairs!
                for dst in all_kinds {
                    let op = PrimOp::IntCast { from: k, to: dst };
                    let term = Term::prim(op, vec![Term::IntVal(k, a)]);
                    let Term::IntVal(wk, wv) = glam_kernel::whnf(&k_env, &term, 1_000).unwrap()
                    else {
                        panic!("expected IntVal from cast");
                    };
                    let Value::Int(ek, evv) = ev.eval_term(&term, &[]).unwrap() else {
                        panic!("expected Value::Int from cast");
                    };
                    assert_eq!((wk, wv), (ek, evv), "cast whnf!=eval {k:?}->{dst:?}({a})");
                }
            }
        }

        // 2. Track 5.2: Exhaustive adversarial LRAT forgery battery (all 10 attack classes!)
        let mut cnf = CnfFormula::new();
        cnf.add_clause(vec![1, 2]);
        cnf.add_clause(vec![-1, 2]);
        cnf.add_clause(vec![1, -2]);
        cnf.add_clause(vec![-1, -2]);

        let check_lrat_str = |formula: &CnfFormula, s: &str| {
            LratProof::parse_ascii(s)
                .map_err(|e| e.to_string())
                .and_then(|p| verify_lrat(formula, &p).map_err(|e| format!("{e:?}")))
        };
        let valid_proof = "5 2 0 1 2 0\n6 0 5 3 4 0\n";
        assert!(
            check_lrat_str(&cnf, valid_proof).is_ok(),
            "sanity valid LRAT"
        );

        for (label, forged) in [
            ("missing_empty_clause", "5 2 0 1 2 0\n"),
            ("premature_empty_clause", "5 0 1 0\n"),
            ("invalid_hint_id", "5 2 0 1 999 0\n6 0 5 3 4 0\n"),
            (
                "deleted_clause_reused",
                "5 d 1 0\n6 2 0 1 2 0\n7 0 6 3 4 0\n",
            ),
            ("duplicate_clause_id", "1 2 0 1 2 0\n6 0 1 3 4 0\n"),
            ("out_of_range_var", "5 999999 0 1 2 0\n6 0 5 3 4 0\n"),
            (
                "tautological_complementary_dup",
                "5 1 -1 0 1 0\n6 0 5 3 4 0\n",
            ),
            ("truncated_no_trailing_zero", "5 2 0 1 2\n6 0 5 3 4 0\n"),
            ("rat_invalid_missing_resolvent", "5 2 0 -3 0\n6 0 5 3 4 0\n"),
            ("zero_clause_id", "0 0 1 2 0\n"),
        ] {
            assert!(
                check_lrat_str(&cnf, forged).is_err(),
                "Track 5.2 LRAT forgery `{label}` MUST be rejected!"
            );
        }

        // 3. Track 6.1: 1,000 seeded fuzz inputs to `verify_lrat` and `parse_vc_spec` (zero panics/OOMs/hangs)
        let mut seed = 0xCAFE_BEEF_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let lrat_alpha = b"0123456789- d\nc \t99999999999999999999";
        let vc_alpha = b"() \n\tvcgoalassume=+-*&|^<>!0123456789abcdefxyz\"selectstore";
        for i in 0..1000usize {
            let l1 = (next() as usize) % 128;
            let mut s1 = String::with_capacity(l1);
            for _ in 0..l1 {
                s1.push(lrat_alpha[(next() as usize) % lrat_alpha.len()] as char);
            }
            let t0 = std::time::Instant::now();
            let _ = check_lrat_str(&cnf, &s1);
            let l2 = (next() as usize) % 128;
            let mut s2 = String::with_capacity(l2);
            for _ in 0..l2 {
                s2.push(vc_alpha[(next() as usize) % vc_alpha.len()] as char);
            }
            let _ = parse_vc_spec(&s2);
            assert!(
                t0.elapsed().as_millis() < 50,
                "Track 6.1 LRAT/vc_sexpr fuzzer exceeded 50ms on case {i}"
            );
        }
    }

    #[test]
    fn audit_r2_s4_hoare_joins_splice_lrat_sparse_vc_oom_and_search() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;
        let mut cache = VerifyCache::new();

        // ------------------------------------------------------------------
        // R2-S4-01a: Join-point unsoundness — taken branch clobbers S0=999 while
        // fallthrough restores S0; define_label MUST havoc unspecified S0!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            let (ref_done, def_done) = split_typed_label(LabelId::new(9, 1), None, vec![]);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_li(reg::S0, 999);
            b.emit_relax_beqz(reg::A0, &ref_done);
            b.emit_ld(reg::S0, reg::SP, 0);
            b.define_label(def_done);
            b.add_vc(
                "post_s0",
                Pred::eq(b.state().reg(reg::S0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R2-S4-01a: clobbered S0 on taken branch must NOT verify as InitReg(S0) after join"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-01b: Dead-path state leak across unconditional `j`!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            let (ref_zero, def_zero) = split_typed_label(LabelId::new(9, 2), None, vec![]);
            let (ref_done, def_done) = split_typed_label(LabelId::new(9, 3), None, vec![]);
            b.emit_relax_beqz(reg::A0, &ref_zero);
            b.emit_li(reg::A1, 42);
            b.emit_relax_j(&ref_done);
            // Unreachable dead-code instruction must also NOT mutate state!
            b.emit_li(reg::S0, 777);
            b.define_label(def_zero);
            b.add_vc(
                "bogus_a1",
                Pred::eq(b.state().reg(reg::A1), SymExpr::Const(42)),
            );
            b.define_label(def_done);
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R2-S4-01b: A1=42 from fallthrough path must NOT leak across `j` into def_zero"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-02: `concat_verified` must verify preservation of A0 (and SP when None)!
        // ------------------------------------------------------------------
        {
            let mut body_b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            body_b.emit_add(reg::A0, reg::A0, reg::A1);
            body_b.add_vc(
                "sum",
                Pred::eq(
                    body_b.state().reg(reg::A0),
                    SymExpr::bv_add(SymExpr::InitReg(reg::A0), SymExpr::InitReg(reg::A1)),
                ),
            );
            let body_frag = body_b.finish();

            let mut pro_b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro_b.emit_li(reg::A0, 0); // BUG: prologue clobbers A0!
            let pro_frag = pro_b.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R2-S4-02: concat_verified must refute when prologue clobbers A0"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-03: `emit_opaque_call` must clobber ALL caller-saved regs (A1..A7, T1..T6)
        // and mint distinct fresh Params on repeated calls to the same callee!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_opaque_call("f", 16);
            b.add_vc(
                "a1_preserved",
                Pred::eq(b.state().reg(11), SymExpr::InitReg(11)),
            );
            let f1 = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f1.vcs).is_err(),
                "R2-S4-03a: opaque call must clobber caller-saved A1 (x11)"
            );

            let mut b2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b2.emit_opaque_call("f", 16);
            b2.emit_mv(reg::S0, reg::A0);
            b2.emit_opaque_call("f", 16);
            b2.add_vc(
                "equal_rets",
                Pred::eq(b2.state().reg(reg::A0), b2.state().reg(reg::S0)),
            );
            let f2 = b2.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f2.vcs).is_err(),
                "R2-S4-03b: two opaque calls to `f` must produce distinct symbolic return values"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-04: Unaligned overlapping 64-bit `sd`/`ld` (+0 and +4) must be rejected!
        // ------------------------------------------------------------------
        {
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_sd(reg::A0, reg::SP, 0);
            b.emit_sd(reg::A1, reg::SP, 4); // misaligned 64-bit store overlapping [sp..sp+8)!
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "ok",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::A0)),
            );
            let f = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f.vcs).is_err(),
                "R2-S4-04a: hoare.rs sd at sp+4 must fail 8-byte alignment VC"
            );

            let overlap_sexpr = r#"
                (hoare-prog "overlap"
                  (align 16)
                  (ops (sd a0 sp 0) (sd a1 sp 4) (ld t0 sp 0))
                  (post (= cur.t0 init.a0)))
            "#;
            let vcs = parse_vc_spec(overlap_sexpr).expect("parse overlap");
            assert!(
                verify_vc_set(&solver, &mut cache, &vcs).is_err(),
                "R2-S4-04b: vc_sexpr sd at sp+4 must fail 8-byte alignment VC"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-05 + Low #2: LRAT ClauseDb sparse->dense migration & pure-literal RAT!
        // ------------------------------------------------------------------
        {
            let mut cnf = CnfFormula::new();
            cnf.add_clause(vec![1, 2]);
            cnf.add_clause(vec![-1, 2]);
            cnf.add_clause(vec![1, -2]);
            cnf.add_clause(vec![-1, -2]);

            // 5000 goes to sparse (> 4101), then 4100 grows dense to 4101, then 5001 grows dense to 5002!
            // Clause 5000 MUST remain visible AND rejecting duplicate ID 5000 MUST work!
            let valid_sparse_grow = "\
5000 2 0 1 2 0
4100 -2 0 3 4 0
5001 -2 0 3 4 0
5002 0 5000 5001 0
";
            let p_ok = LratProof::parse_ascii(valid_sparse_grow).unwrap();
            verify_lrat(&cnf, &p_ok).expect(
                "R2-S4-05a: valid clause 5000 stored in sparse must survive dense growth past 5000",
            );

            let dup_after_grow = "\
5000 2 0 1 2 0
4100 -2 0 3 4 0
5001 -2 0 3 4 0
5000 -2 0 3 4 0
5002 0 5000 5001 0
";
            let p_dup = LratProof::parse_ascii(dup_after_grow).unwrap();
            assert!(
                verify_lrat(&cnf, &p_dup).is_err(),
                "R2-S4-05b: duplicate clause ID 5000 after dense growth must be rejected"
            );

            // Low #2: Pure-literal RAT addition `5 3 0 0` (empty hints, no clause contains -3)!
            let pure_rat = "\
5 3 0 0
6 2 0 1 2 0
7 -2 0 3 4 0
8 0 6 7 0
";
            let p_rat = LratProof::parse_ascii(pure_rat).unwrap();
            let stats = verify_lrat(&cnf, &p_rat)
                .expect("R2-S4-Low2: pure-literal RAT step with empty hints must be accepted");
            assert_eq!(stats.rat_steps, 1);
        }

        // ------------------------------------------------------------------
        // R2-S4-08: Search pruning completeness & Stage A `"sym:"` aliasing!
        // ------------------------------------------------------------------
        {
            // Synthesize `f(x) = -x` (`sub(x, x); sub(t0, x)`) with `imms = []`!
            let spec_neg = SuperoptSpec {
                name: "neg_no_imms".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Sub],
                imms: vec![],
                max_len: 2,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::bv_sub(SymExpr::Const(0), SymExpr::Sym("x".into())),
                    )
                }),
            };
            let out_neg = superopt_bv64(&spec_neg, &solver, 1);
            assert!(
                out_neg.is_some(),
                "R2-S4-08a: enum_rec must not prune sub(x, x) when 0 is not in imms"
            );

            // Synthesize identity `f(x) = x` with `ops = [Or]`, `imms = []`!
            let spec_id = SuperoptSpec {
                name: "id_or".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Or],
                imms: vec![],
                max_len: 1,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Sym("x".into()))),
            };
            assert!(
                superopt_bv64(&spec_id, &solver, 1).is_some(),
                "R2-S4-08b: enum_rec must allow or(x, x) at target_len == 1 for identity"
            );

            // Stage A CEGIS input name aliasing `["x", "sym:x"]`!
            let spec_alias = SuperoptSpec {
                name: "sym_alias".into(),
                input_names: vec!["x".into(), "sym:x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Or],
                imms: vec![],
                max_len: 1,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Sym("x".into()))),
            };
            assert!(
                superopt_bv64(&spec_alias, &solver, 1).is_some(),
                "R2-S4-08c: Stage A CEGIS must not alias input `x` with input `sym:x`"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-06: 35 chained `a_i == a_{i+1} * a_{i+1}` equalities MUST NOT OOM!
        // ------------------------------------------------------------------
        {
            let mut assumps = Vec::new();
            for i in 0..35usize {
                let lhs = SymExpr::Sym(format!("a{i:02}"));
                let next = SymExpr::Sym(format!("a{:02}", i + 1));
                assumps.push(Pred::eq(
                    lhs,
                    SymExpr::Mul(next.clone().into(), next.into()),
                ));
            }
            let vc = VerificationCondition::new(
                "oom_chain_35",
                assumps,
                Pred::eq(SymExpr::Sym("a00".into()), SymExpr::Const(0)),
            );
            let t0 = std::time::Instant::now();
            assert!(
                matches!(solver.solve(&vc), VerifyOutcome::Refuted { .. }),
                "R2-S4-06: 35-chain substitution must hit AST budget and return Refuted (escalate to Tier 2)"
            );
            assert!(
                t0.elapsed().as_millis() < 200,
                "R2-S4-06: 35-chain VC must bail out in <200ms without OOM (took {:?})",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-08 extra: `(Imm, Imm)` constant synthesis (`~x = xor(x, sub(0, 1))`) & `AShr >= 64`!
        // ------------------------------------------------------------------
        {
            let spec_not = SuperoptSpec {
                name: "bitnot_imm_synth".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Sub, SsaOp::Xor],
                imms: vec![0, 1],
                max_len: 2,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::Xor(
                            SymExpr::Sym("x".into()).into(),
                            SymExpr::Const(u64::MAX).into(),
                        ),
                    )
                }),
            };
            assert!(
                superopt_bv64(&spec_not, &solver, 1).is_some(),
                "R2-S4-08d: enum_rec must allow sub(0, 1) when u64::MAX is not in imms"
            );

            let spec_sign = SuperoptSpec {
                name: "sign_mask_ashr64".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::AShr],
                imms: vec![64],
                max_len: 1,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        res,
                        SymExpr::AShr(SymExpr::Sym("x".into()).into(), SymExpr::Const(64).into()),
                    )
                }),
            };
            assert!(
                superopt_bv64(&spec_sign, &solver, 1).is_some(),
                "R2-S4-08e: enum_rec must not prune AShr(_, 64) when 63 is not in imms"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-Low1: `init.zero` and `zero` in `(pre ...)` must parse as Const(0)!
        // ------------------------------------------------------------------
        {
            let z1 = r#"(hoare-prog "z" (ops) (post (= cur.zero init.zero)))"#;
            let z2 = r#"(hoare-prog "z2" (pre (= a0 zero)) (ops) (post (= cur.a0 0)))"#;
            verify_vc_set(&solver, &mut cache, &parse_vc_spec(z1).unwrap())
                .expect("R2-S4-Low1a: cur.zero == init.zero must verify as 0 == 0");
            verify_vc_set(&solver, &mut cache, &parse_vc_spec(z2).unwrap())
                .expect("R2-S4-Low1b: pre (= a0 zero) must prove cur.a0 == 0");
        }

        // ------------------------------------------------------------------
        // R2-S4-07: Unexpected timeout must NOT pass `all_caught()`!
        // ------------------------------------------------------------------
        {
            let mut lh = GoalHash::hasher();
            lh.write_str("r2_s4_07_law");
            let law_hash = GoalHash::from_digest(lh.finish());
            let mut mcache = MutationCache::new();
            let slow_unannotated = LawMutant::new("slow_unannotated", law_hash, "slow", || {
                std::thread::sleep(Duration::from_millis(80));
                Ok(())
            });
            let rep = run_law_mutations(
                vec![slow_unannotated],
                &mut mcache,
                Duration::from_millis(15),
            );
            assert_eq!(rep.timed_out, 1);
            assert!(
                !rep.all_caught(),
                "R2-S4-07: unexpected timeout on unannotated mutant must NOT silently pass all_caught()"
            );
        }

        // ------------------------------------------------------------------
        // R2-S4-Low3: BitBlaster must bound num_vars <= MAX_LRAT_VAR cleanly!
        // ------------------------------------------------------------------
        {
            let mut assumps = Vec::with_capacity(31_500);
            for i in 0..31_500usize {
                assumps.push(Pred::aligned(SymExpr::Sym(format!("v{i}")), 2));
            }
            // Reference one symbol in goal or connect via chain so all stay relevant?
            // Actually `goal = Pred::And(assumps)` keeps all 31,500 symbols relevant with ~31,500 clauses!
            let vc = VerificationCondition::new("many_vars", vec![], Pred::And(assumps));
            assert!(
                matches!(
                    bitblast_vc(&vc, &BitBlastLimits::default()),
                    Err(BitBlastError::VarLimitExceeded { limit }) if limit == crate::lrat::MAX_LRAT_VAR
                ),
                "R2-S4-Low3: >MAX_LRAT_VAR variables must return VarLimitExceeded instead of failing LRAT"
            );
        }
    }

    #[test]
    fn audit_r3_s4_hoare_mem_label_call_lrat_search_and_sexpr() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;
        let mut cache = VerifyCache::new();

        // ------------------------------------------------------------------
        // R3-S4-01: `concat_verified` MUST reject uncontracted `pro` stack writes
        //           and havoced `pro` memory bases!
        // ------------------------------------------------------------------
        {
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro.emit_sd(reg::ZERO, reg::SP, 0); // corrupts caller's [sp+0] = 0!
            let pro_frag = pro.finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            body.emit_ld(reg::A0, reg::SP, 0);
            body.add_vc(
                "caller_slot_preserved",
                Pred::eq(
                    body.state().reg(reg::A0),
                    SymExpr::select(SymMem::Init("stack".into()), SymExpr::InitReg(reg::SP)),
                ),
            );
            let body_frag = body.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R3-S4-01a: concat_verified must catch uncontracted pro store corrupting [sp+0]"
            );

            // Havoced memory base in `pro` (via define_label) must also fail splice!
            let (r_l, d_l) = split_typed_label_with_contract(
                LabelId::new(9, 1),
                LabelContract {
                    expected_regs: (1..32u8).map(|r| (r, SymExpr::InitReg(r))).collect(),
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)],
                },
            );
            let mut pro2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro2.emit_relax_j(&r_l);
            pro2.define_label(d_l);
            let pro2_frag = pro2.finish();

            let body2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]))
            .finish();
            let spliced2 = concat_verified(pro2_frag, body2, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced2.vcs).is_err(),
                "R3-S4-01b: concat_verified must reject havoced pro stack_mem base != 'stack'"
            );
        }

        // ------------------------------------------------------------------
        // R3-S4-02: `define_label` must NOT inject `self.pre_assumptions`
        //           (prevents cross-fragment ex_falso forgery of `Pred::False`)!
        // ------------------------------------------------------------------
        {
            let (ref_target, def_target) = split_typed_label_with_contract(
                LabelId::new(10, 1),
                LabelContract {
                    expected_regs: BTreeMap::new(),
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::eq(SymExpr::InitReg(reg::A0), SymExpr::Const(0))],
                },
            );
            let (ref_exit, def_exit) = split_typed_label(LabelId::new(10, 2), None, vec![]);

            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro.emit_relax_beqz(reg::A0, &ref_target);
            let pro_frag = pro.finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![Pred::ne(
                SymExpr::InitReg(reg::A0),
                SymExpr::Const(0),
            )]));
            body.emit_relax_j(&ref_exit);
            body.define_label(def_target);
            body.add_vc("reachable_false", Pred::False);
            body.define_label(def_exit);
            body.emit_ret();
            let body_frag = body.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R3-S4-02: cross-fragment jump into body label must NOT prove reachable Pred::False"
            );
        }

        // ------------------------------------------------------------------
        // R3-S4-03: `emit_opaque_call` MUST havoc memory below `sp` (no RV64I
        //           red zone!) and non-`sp` heap/global pointers!
        // ------------------------------------------------------------------
        {
            let mut b1 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b1.emit_sd(reg::S0, reg::SP, -8);
            b1.emit_opaque_call("fn_report", 16);
            b1.emit_ld(reg::T0, reg::SP, -8);
            b1.add_vc(
                "red_zone_survives",
                Pred::eq(b1.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let f1 = b1.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f1.vcs).is_err(),
                "R3-S4-03a: RV64I has no red zone; [sp - 8] must be havoced by emit_opaque_call"
            );

            let mut b2 = VerifiedFragBuilder::new(SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(SymExpr::InitReg(9), 8), // s1
            ]));
            b2.emit_sd(reg::S0, 9, 0);
            b2.emit_opaque_call("fn_mutate_heap", 16);
            b2.emit_ld(reg::T0, 9, 0);
            b2.add_vc(
                "heap_survives",
                Pred::eq(b2.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let f2 = b2.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &f2.vcs).is_err(),
                "R3-S4-03b: non-sp memory [s1 + 0] must be havoced by emit_opaque_call"
            );
        }

        // ------------------------------------------------------------------
        // R3-S4-04: `define_raw_label_and_publish` MUST NOT succeed mid-fragment!
        // ------------------------------------------------------------------
        {
            let mid_result = std::panic::catch_unwind(|| {
                let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
                let (ref_l, _def_l) = split_typed_label(LabelId::new(11, 9), None, vec![]);
                b.emit_li(reg::A0, 99);
                b.emit_relax_beqz(reg::A1, &ref_l);
                b.emit_li(reg::A0, 42);
                b.define_raw_label_and_publish(ref_l.id(), "bypass");
            });
            assert!(
                mid_result.is_err(),
                "R3-S4-04: define_raw_label_and_publish must reject mid-fragment calls"
            );
        }

        // ------------------------------------------------------------------
        // R3-S4-05: LRAT `ClauseDb::insert` & RAT `iter_active` MUST be O(proof size)
        //           (no O(N^2) sparse->dense scan, no 2M empty-slot RAT scan)!
        // ------------------------------------------------------------------
        {
            let cnf = CnfFormula {
                num_vars: 3,
                clauses: vec![vec![1], vec![-1]],
            };
            let mut steps = Vec::new();
            // 15,000 high-ID clauses stay in `sparse`
            for i in 0..15_000u64 {
                steps.push(LratStep::Add {
                    id: 3_000_000 + i,
                    lits: vec![1, -1],
                    hints: vec![],
                });
            }
            // 15,000 contiguous low-ID clauses grow `dense` 1-by-1
            for i in 0..15_000u64 {
                steps.push(LratStep::Add {
                    id: 3 + i,
                    lits: vec![1, -1],
                    hints: vec![],
                });
            }
            steps.push(LratStep::Add {
                id: 20_000,
                lits: vec![],
                hints: vec![1, 2],
            });
            let t0 = std::time::Instant::now();
            verify_lrat(&cnf, &LratProof { steps }).expect("R3-S4-05a valid proof");
            assert!(
                t0.elapsed().as_millis() < 500,
                "R3-S4-05a: sparse+dense LRAT verification must be O(N), took {:?}",
                t0.elapsed()
            );

            // Strided IDs + 1,000 pure-literal RAT steps must NOT scan 2M None slots!
            let mut rat_steps = Vec::new();
            for k in 1..=480u64 {
                rat_steps.push(LratStep::Add {
                    id: k * 4096,
                    lits: vec![1, -1],
                    hints: vec![],
                });
            }
            for i in 0..1_000u64 {
                let cid = 2_500_000 + i;
                rat_steps.push(LratStep::Add {
                    id: cid,
                    lits: vec![3],
                    hints: vec![],
                });
                rat_steps.push(LratStep::Delete { ids: vec![cid] });
            }
            rat_steps.push(LratStep::Add {
                id: 3_000_000,
                lits: vec![],
                hints: vec![1, 2],
            });
            let t1 = std::time::Instant::now();
            verify_lrat(&cnf, &LratProof { steps: rat_steps }).expect("R3-S4-05b valid RAT proof");
            assert!(
                t1.elapsed().as_millis() < 500,
                "R3-S4-05b: strided RAT verification must not scan empty dense gaps, took {:?}",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R3-S4-06 + Low #1: `search::enum_rec` must synthesize 1-op constants
        //                    even when in `imms`, and `cand_out` probe must not annihilate!
        // ------------------------------------------------------------------
        {
            let spec_c5 = SuperoptSpec {
                name: "const_5".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Or],
                imms: vec![5],
                max_len: 3,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Const(5))),
            };
            let out_c5 = superopt_bv64(&spec_c5, &solver, 1)
                .expect("R3-S4-06a: 1-op constant synthesis `or(5, 5)` must succeed");
            assert_eq!(
                out_c5.program.insts.len(),
                1,
                "R3-S4-06a: must find 1-op optimal"
            );

            let spec_z = SuperoptSpec {
                name: "const_0_xor".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Xor],
                imms: vec![0],
                max_len: 2,
                spec_goal: Box::new(|res| Pred::eq(res, SymExpr::Const(0))),
            };
            let out_z = superopt_bv64(&spec_z, &solver, 1)
                .expect("R3-S4-06b: 1-op constant 0 via xor must succeed");
            assert_eq!(
                out_z.program.insts.len(),
                1,
                "R3-S4-06b: must find 1-op optimal xor(x, x) or xor(0, 0), not 2-op"
            );

            // Low #1: `res * Sym("__cand_out__") == 0` where probing with Const(0) would hide `__cand_out__`!
            let spec_probe = SuperoptSpec {
                name: "probe_annihilation".into(),
                input_names: vec!["x".into()],
                preconditions: vec![],
                ops: vec![SsaOp::Xor],
                imms: vec![0],
                max_len: 1,
                spec_goal: Box::new(|res| {
                    Pred::eq(
                        SymExpr::Mul(Box::new(res), Box::new(SymExpr::Sym("__cand_out__".into())))
                            .simplify(),
                        SymExpr::Const(0),
                    )
                }),
            };
            let out_probe = superopt_bv64(&spec_probe, &solver, 1)
                .expect("R3-S4-Low1: Mul(res, Sym(__cand_out__)) == 0 must synthesize 0");
            assert_eq!(out_probe.program.insts.len(), 1);
        }

        // ------------------------------------------------------------------
        // R3-S4-07: `vc_sexpr::parse_vc_spec` MUST enforce MAX_SEXPR_DEPTH!
        // ------------------------------------------------------------------
        for depth in [400usize, 20_000] {
            let mut src = String::from("(vc \"deep\" (goal (= ");
            for _ in 0..depth {
                src.push_str("(+ 1 ");
            }
            src.push('0');
            for _ in 0..depth {
                src.push(')');
            }
            src.push_str(" 0)))");
            assert!(
                parse_vc_spec(&src).is_err(),
                "R3-S4-07: deeply nested vc_sexpr (depth={depth}) must fail closed without stack overflow"
            );
        }
    }

    #[test]
    fn audit_r4_s4_hoare_splice_rawlabel_lrat_and_vcvalue_dag() {
        use crate::hoare::reg;
        use glam_eval::{LabelId, Value};
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R4-S4-01: `concat_verified` param_capture VC MUST be unconditional
        // (`assumptions = vec![]`), immune to dead-fallthrough `ex_falso`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let (ref_target, def_target) = split_typed_label_with_contract(
                LabelId::new(42, 1),
                LabelContract {
                    expected_regs: BTreeMap::new(),
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::eq(
                        SymExpr::Param("f#1_ret".into()),
                        SymExpr::Const(0),
                    )],
                },
            );
            let (ref_exit, def_exit) = split_typed_label(LabelId::new(42, 2), None, vec![]);

            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro.emit_opaque_call("f", 16);
            pro.emit_relax_beqz(reg::A0, &ref_target);
            pro.emit_li(reg::T0, 0);
            pro.emit_relax_beqz(reg::T0, &ref_exit); // dead fallthrough (`0 != 0`)
            let pro_frag = pro.finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![]));
            body.emit_ret();
            body.define_label(def_target);
            body.add_vc("forged_false", Pred::False);
            body.define_label(def_exit);
            body.emit_ret();
            let body_frag = body.finish();

            let mut bindings = BTreeMap::new();
            bindings.insert("f#1_ret".into(), SymExpr::Const(1));
            let spliced = concat_verified(pro_frag, body_frag, &bindings);
            let cap_vc = spliced
                .vcs
                .iter()
                .map(|(_, vc)| vc)
                .find(|vc| vc.name == "hoare_splice_param_capture_f#1_ret")
                .expect("R4-S4-01: param_capture VC must be emitted");
            assert!(
                cap_vc.assumptions.is_empty(),
                "R4-S4-01: param_capture VC must be unconditional (empty assumptions)"
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R4-S4-01: dead-fallthrough ex_falso MUST NOT discharge param_capture VC"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-02: Jumping to a `define_raw_label_and_publish` entry label
        // (backward or cross-fragment) MUST fail verification!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let entry_id = LabelId::new(101, 0);
            let (ref_entry, _def_entry) = split_typed_label(entry_id, None, vec![]);
            let (ref_loop, def_loop) = split_typed_label(LabelId::new(101, 1), None, vec![]);
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::eq(
                SymExpr::InitReg(reg::A0),
                SymExpr::Const(0),
            )]));
            b.define_raw_label_and_publish(entry_id, "entry");
            b.emit_relax_beqz(reg::A0, &ref_loop);
            let a0 = b.state().reg(reg::A0);
            b.add_vc(
                "reachable_absurd",
                Pred::eq(a0.clone(), SymExpr::bv_add(a0, SymExpr::Const(1))),
            );
            b.define_label(def_loop);
            b.emit_li(reg::A0, 1);
            b.emit_relax_j(&ref_entry);
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R4-S4-02: backward jump to raw published entry label must fail verification"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-03: LRAT `ClauseDb::insert` MUST preserve dense/sparse disjointness
        // after deletions when `max_dense_grow < id < dense.len()`!
        // ------------------------------------------------------------------
        {
            let cnf = CnfFormula {
                num_vars: 1,
                clauses: vec![vec![1], vec![-1]],
            };
            let proof_txt = "\
4098 1 -1 0 0
4102 1 -1 0 0
4102 d 4098 4102 0
4101 1 0 1 0
4103 0 4101 2 0
";
            let lrat = LratProof::parse_ascii(proof_txt).expect("parse R4-S4-03 proof");
            verify_lrat(&cnf, &lrat)
                .expect("R4-S4-03: valid LRAT proof inserting id in (max_dense_grow, dense.len()) must verify");

            // Duplicate active clause ID at 4101 MUST be rejected!
            let dup_txt = "\
4098 1 -1 0 0
4102 1 -1 0 0
4102 d 4098 4102 0
4101 1 0 1 0
4101 1 0 1 0
4103 0 4101 2 0
";
            let dup_lrat = LratProof::parse_ascii(dup_txt).expect("parse dup proof");
            assert!(
                verify_lrat(&cnf, &dup_lrat).is_err(),
                "R4-S4-03: duplicate active clause ID 4101 must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-04: Mid-fragment `require_entry_*` panics (`!self.emitted`), AND
        // `concat_verified` checks custom `entry_state.regs` & `body_entry_mem` stores!
        // ------------------------------------------------------------------
        {
            let mid_req = std::panic::catch_unwind(|| {
                let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                    SymExpr::InitReg(reg::SP),
                    16,
                )]));
                b.emit_sd(reg::ZERO, reg::SP, 0);
                b.require_entry_stack_slot(SymExpr::InitReg(reg::SP), SymExpr::Const(1));
            });
            assert!(
                mid_req.is_err(),
                "R4-S4-04a: mid-fragment require_entry_stack_slot must panic"
            );

            let mut cache = VerifyCache::new();
            let mut body_entry = SymState::entry(vec![]);
            body_entry.set_reg(reg::A0, SymExpr::Const(0));
            let mut body = VerifiedFragBuilder::new(body_entry);
            let (ref_skip, def_skip) = split_typed_label(LabelId::new(102, 1), None, vec![]);
            body.emit_relax_beqz(reg::A0, &ref_skip);
            body.add_vc("forged_false", Pred::False);
            body.define_label(def_skip);
            body.emit_ret();
            let spliced = concat_verified(
                VerifiedFragBuilder::new(SymState::entry(vec![])).finish(),
                body.finish(),
                &BTreeMap::new(),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R4-S4-04b: concat_verified must check custom body entry_state.regs"
            );

            // Custom body entry_state.stack_mem store must also be checked!
            let mut body_mem_entry = SymState::entry(vec![]);
            body_mem_entry.store_stack(SymExpr::InitReg(reg::SP), SymExpr::Const(0));
            let mut body_m = VerifiedFragBuilder::new(body_mem_entry);
            body_m.emit_ret();
            let spliced_m = concat_verified(
                VerifiedFragBuilder::new(SymState::entry(vec![])).finish(),
                body_m.finish(),
                &BTreeMap::new(),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced_m.vcs).is_err(),
                "R4-S4-04c: concat_verified must check body entry_state.stack_mem stores"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-05: Distinct `emit_opaque_call("f")` across `concat_verified`
        // MUST NOT collide on `f#1_ret` to prove `f()_1 == f()_2`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut contract_regs = BTreeMap::new();
            contract_regs.insert(reg::S0, SymExpr::Param("f#1_ret".into()));
            contract_regs.insert(reg::SP, SymExpr::InitReg(reg::SP));
            let (ref_l, def_l) = split_typed_label_with_contract(
                LabelId::new(103, 1),
                LabelContract {
                    expected_regs: contract_regs,
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)],
                },
            );
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro.emit_opaque_call("f", 16);
            pro.emit_mv(reg::S0, reg::A0);
            pro.emit_li(reg::T0, 0);
            pro.emit_relax_beqz(reg::T0, &ref_l);
            let pro_frag = pro.finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![]));
            body.emit_ret();
            body.define_label(def_l);
            body.emit_opaque_call("f", 16);
            body.add_vc(
                "two_calls_equal",
                Pred::eq(body.state().reg(reg::A0), body.state().reg(reg::S0)),
            );
            body.emit_ret();
            let spliced = concat_verified(pro_frag, body.finish(), &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R4-S4-05: two distinct opaque calls to f() MUST NOT equate via colliding f#1_ret"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-06: Duplicate `LabelId` with mismatching `LabelContract` MUST fail!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let lid = LabelId::new(107, 1);
            let (ref_empty, _) = split_typed_label_with_contract(lid, LabelContract::default());
            let (_, def_false) = split_typed_label_with_contract(
                lid,
                LabelContract {
                    expected_regs: BTreeMap::new(),
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::False],
                },
            );
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            b.emit_relax_j(&ref_empty);
            b.define_label(def_false);
            b.add_vc("forged_false", Pred::False);
            b.emit_ret();
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R4-S4-06: spoofing LabelId with mismatched LabelContract must fail verification"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-07: `emit_opaque_call` MUST NOT retain caller-frame spill slots
        // when `InitReg(SP)` escapes via argument registers `a0..=a7` or memory!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_mv(reg::A0, reg::SP); // passes pointer to [sp+0] to callee!
            b.emit_opaque_call("fn_zero_ptr", 16);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R4-S4-07: escaping stack pointer in a0 must havoc caller spill slots"
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-08: `vc_value::decode_expr` MUST reject O(2^N) Arc-DAG bomb!
        // ------------------------------------------------------------------
        {
            let mut e = Value::data("Expr", 10, vec![Value::str("x")]); // Sym("x")
            for _ in 0..32 {
                e = Value::data("Expr", 5, vec![e.clone(), e]); // Mul(e, e), depth=32, 2^33-1 nodes
            }
            let t0 = std::time::Instant::now();
            assert!(
                decode_expr(&e).is_err(),
                "R4-S4-08: depth-32 2^33-node Arc-DAG must fail closed under MAX_DECODE_NODES"
            );
            assert!(
                t0.elapsed().as_millis() < 2000,
                "R4-S4-08: DAG budget check should reject quickly, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R4-S4-Low3: `eval_expr_concrete` must NOT collide `Sym("sym:x")` with `sym:x`!
        // ------------------------------------------------------------------
        {
            let mut env = BTreeMap::new();
            env.insert("sym:x".to_string(), 999u64);
            assert_eq!(
                eval_expr_concrete(&SymExpr::Sym("sym:x".into()), &env, &BTreeMap::new()),
                0,
                "R4-S4-Low3: Sym(\"sym:x\") must look up only \"sym:sym:x\", not fallback to \"sym:x\""
            );
        }
    }

    #[test]
    fn audit_r5_s4_hoare_splice_bindings_escape_and_body_publish() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R5-S4-01a: `concat_verified` MUST forbid `bindings` from instantiating
        // `body.builder_params` (opaque call returns)!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let (ref_skip, def_skip) = split_typed_label(LabelId::new(200, 1), None, vec![]);
            let pro_frag = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]))
            .finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            body.emit_opaque_call("fn_returns_1", 16);
            body.emit_relax_beqz(reg::A0, &ref_skip);
            body.add_vc("reachable_false", Pred::False);
            body.define_label(def_skip);
            body.emit_ret();
            let body_frag = body.finish();

            let mut bindings = BTreeMap::new();
            bindings.insert("fn_returns_1#1_ret".into(), SymExpr::Const(0));
            let spliced = concat_verified(pro_frag, body_frag, &bindings);
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R5-S4-01a: bindings must NOT instantiate body's opaque-call builder param"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-01b: `concat_verified` MUST forbid `bindings` from instantiating
        // `body.builder_params` (label-join havoc params)!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let (ref_join, def_join) = split_typed_label(LabelId::new(200, 2), None, vec![]);
            let pro_frag = VerifiedFragBuilder::new(SymState::entry(vec![])).finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![]));
            body.emit_li(reg::S0, 999);
            body.emit_relax_j(&ref_join);
            body.define_label(def_join);
            body.add_vc(
                "s0_preserved",
                Pred::eq(body.state().reg(reg::S0), SymExpr::InitReg(reg::S0)),
            );
            body.emit_ret();
            let body_frag = body.finish();

            let mut bindings = BTreeMap::new();
            bindings.insert("label#1_havoc_x8".into(), SymExpr::InitReg(reg::S0));
            let spliced = concat_verified(pro_frag, body_frag, &bindings);
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R5-S4-01b: bindings must NOT instantiate body's label-havoc builder param"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-01c: `concat_verified` MUST forbid `bindings.values()` from
        // capturing `body.builder_params` OR `body.builder_mems`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro.emit_li(reg::S0, 7);
            let pro_frag = pro.finish();

            let mut body_entry =
                SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)]);
            body_entry.regs[reg::S0 as usize] = SymExpr::Param("guess".into());
            let mut body = VerifiedFragBuilder::new(body_entry);
            body.emit_opaque_call("fn_oracle", 16);
            body.add_vc(
                "predicted_future_call",
                Pred::eq(body.state().reg(reg::A0), body.state().reg(reg::S0)),
            );
            body.emit_ret();
            let body_frag = body.finish();

            let mut bindings = BTreeMap::new();
            bindings.insert("guess".into(), SymExpr::Param("fn_oracle#1_ret".into()));
            let spliced = concat_verified(pro_frag, body_frag, &bindings);
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R5-S4-01c: bindings values must NOT capture body.builder_params"
            );

            // Also test capturing `body.builder_mems` in bindings value:
            let pro2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]))
            .finish();
            let mut body2_entry =
                SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)]);
            body2_entry.regs[reg::S0 as usize] = SymExpr::Param("mem_guess".into());
            let mut body2 = VerifiedFragBuilder::new(body2_entry);
            body2.emit_opaque_call("fn_oracle", 16);
            body2.emit_ld(reg::T0, reg::SP, 0);
            body2.add_vc(
                "predicted_future_mem",
                Pred::eq(body2.state().reg(reg::T0), body2.state().reg(reg::S0)),
            );
            body2.emit_ret();
            let mut b2 = BTreeMap::new();
            b2.insert(
                "mem_guess".into(),
                SymExpr::select(
                    SymMem::Init("fn_oracle#1_mem".into()),
                    SymExpr::InitReg(reg::SP),
                ),
            );
            let spliced2 = concat_verified(pro2, body2.finish(), &b2);
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced2.vcs).is_err(),
                "R5-S4-01c: bindings values must NOT capture body.builder_mems"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-02a: Two-call global stash MUST NOT retain caller spills!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_mv(reg::A0, reg::SP);
            b.emit_opaque_call("fn_stash_ptr", 16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_load_pool(reg::A0, 100);
            b.emit_opaque_call_arity("fn_clobber_global", 16, 1);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R5-S4-02a: two-call global SP stash must disable caller spill retention"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-02b: Semantic aliasing (`a0 == sp - 16`) AND unconstrained `a0`
        // MUST NOT retain caller spills!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::eq(
                    SymExpr::InitReg(reg::A0),
                    SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16)),
                ),
            ]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_opaque_call("fn_zero_ptr", 16);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R5-S4-02b: semantic aliasing assumption `a0 == sp - 16` must disable spill retention"
            );

            // Even WITHOUT any explicit equality assumption, unconstrained `InitReg(A0)` may alias!
            let mut b2 = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b2.emit_addi(reg::SP, reg::SP, -16);
            b2.emit_sd(reg::S0, reg::SP, 0);
            b2.emit_opaque_call("fn_zero_ptr", 16);
            b2.emit_ld(reg::T0, reg::SP, 0);
            b2.add_vc(
                "spill_intact_unconstrained_a0",
                Pred::eq(b2.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b2.finish().vcs).is_err(),
                "R5-S4-02b: unconstrained arg register `InitReg(A0)` must disable spill retention"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-02c: Storing `sp` to memory before `define_label` MUST remain
        // sticky across `define_label`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let sp_frame = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16));
            let mut regs = BTreeMap::new();
            regs.insert(reg::SP, sp_frame.clone());
            let mut stack = BTreeMap::new();
            stack.insert(sp_frame.clone().simplify(), SymExpr::InitReg(reg::S0));
            let (ref_l, def_l) = split_typed_label_with_contract(
                LabelId::new(200, 3),
                LabelContract {
                    expected_regs: regs,
                    expected_stack: stack,
                    extra_pre: vec![Pred::aligned(sp_frame, 16)],
                },
            );
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(SymExpr::InitReg(reg::A1), 8),
            ]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::SP, reg::A1, 0); // leaks SP into global memory!
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_relax_j(&ref_l);
            b.define_label(def_l);
            b.emit_load_pool(reg::A0, 100);
            b.emit_opaque_call_arity("fn_clobber_global", 16, 1);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact_after_label",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R5-S4-02c: memory SP escape before define_label must remain sticky"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-02d: Cross-fragment SP escape (`pro` leaks SP into `s1`, `body`
        // retains spill) MUST fail `concat_verified`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let sp_frame = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16));
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            pro.emit_addi(reg::SP, reg::SP, -16);
            pro.emit_mv(reg::T0, reg::SP); // leaks SP into T0!
            pro.emit_li(reg::T0, 0); // hides it from post_state!
            pro.emit_sd(reg::S0, reg::SP, 0);
            let pro_frag = pro.finish();

            let mut body_entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(sp_frame.clone(), 16),
            ]);
            body_entry.regs[reg::T0 as usize] = SymExpr::Const(0);
            let mut body = VerifiedFragBuilder::new(body_entry);
            body.require_entry_sp(sp_frame.clone());
            body.require_entry_stack_slot(sp_frame, SymExpr::InitReg(reg::S0));
            body.emit_load_pool(reg::A0, 100);
            body.emit_opaque_call_arity("fn_report", 16, 1);
            body.emit_ld(reg::T0, reg::SP, 0);
            body.add_vc(
                "cross_frag_spill",
                Pred::eq(body.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let spliced = concat_verified(pro_frag, body.finish(), &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R5-S4-02d: SP escape in pro must invalidate spill retention in body"
            );

            // R5-S4-02e: Backward loop SP escape AFTER call MUST also invalidate spill retention!
            let sp_loop = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16));
            let mut lregs = BTreeMap::new();
            lregs.insert(reg::SP, sp_loop.clone());
            let mut lstack = BTreeMap::new();
            lstack.insert(sp_loop.clone().simplify(), SymExpr::InitReg(reg::S0));
            let (ref_loop, def_loop) = split_typed_label_with_contract(
                LabelId::new(200, 6),
                LabelContract {
                    expected_regs: lregs,
                    expected_stack: lstack,
                    extra_pre: vec![Pred::aligned(sp_loop, 16)],
                },
            );
            let mut lp = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            lp.emit_addi(reg::SP, reg::SP, -16);
            lp.emit_sd(reg::S0, reg::SP, 0);
            lp.emit_relax_j(&ref_loop);
            lp.define_label(def_loop);
            lp.emit_load_pool(reg::A0, 100);
            lp.emit_opaque_call_arity("fn_clobber_global", 16, 1);
            lp.emit_ld(reg::T0, reg::SP, 0);
            lp.add_vc(
                "loop_spill_intact",
                Pred::eq(lp.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            lp.emit_mv(reg::A0, reg::SP); // escapes on iteration 1 before jumping back!
            lp.emit_opaque_call_arity("fn_stash_ptr", 16, 1);
            lp.emit_relax_j(&ref_loop);
            assert!(
                verify_vc_set(&solver, &mut cache, &lp.finish().vcs).is_err(),
                "R5-S4-02e: post-call SP escape on backward loop must fail verification"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-03: `concat_verified` MUST reject `body` containing
        // `define_raw_label_and_publish` (even after dead fallthrough)!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let (ref_skip, def_skip) = split_typed_label(LabelId::new(200, 4), None, vec![]);
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro.emit_li(reg::T0, 0);
            pro.emit_relax_beqz(reg::T0, &ref_skip); // dead fallthrough: 0 != 0
            let pro_frag = pro.finish();

            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![Pred::False]));
            body.define_raw_label_and_publish(LabelId::new(200, 5), "exported_fn");
            body.add_vc("anything_goes", Pred::False);
            body.emit_ret();
            body.define_label(def_skip);
            body.emit_ret();
            let body_frag = body.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R5-S4-03: concat_verified must reject raw published entry labels inside trailing body"
            );
        }

        // ------------------------------------------------------------------
        // R5-S4-Low1: `concat_verified` MUST union `pro` & `body` `used_callee_saved`!
        // ------------------------------------------------------------------
        {
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro.emit_li(reg::S0, 1);
            let pro_frag = pro.finish();

            let mut body_entry = SymState::entry(vec![]);
            body_entry.regs[reg::S0 as usize] = SymExpr::Const(1);
            let mut body = VerifiedFragBuilder::new(body_entry);
            body.emit_li(9, 2); // s1 = x9
            let body_frag = body.finish();

            let spliced = concat_verified(pro_frag, body_frag, &BTreeMap::new());
            assert!(
                spliced.post_state.used_callee_saved.contains(&reg::S0)
                    && spliced.post_state.used_callee_saved.contains(&9),
                "R5-S4-Low1: concat_verified must union used_callee_saved from both pro and body"
            );
        }
    }

    #[test]
    fn audit_r6_s4_hoare_opaque_call_escape_arity_and_x0() {
        use crate::hoare::{SymState, VerifiedFragBuilder, concat_verified, reg};
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R6-S4-01: `emit_opaque_call_arity` with `!args_non_aliasing` MUST set
        //           sticky `frame_escaped = true` so a subsequent call (or earlier
        //           call in the same fragment/splice) cannot retain caller spills!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            // Call 1 passes unknown `InitReg(A0)` (NOT `PoolAddr`) -> may stash alias!
            b.emit_opaque_call_arity("fn_alias", 16, 1);
            // Re-spill S0, then Call 2 passes `PoolAddr` -> MUST NOT retain spill because
            // Call 1 set sticky `frame_escaped = true`!
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_load_pool(reg::A0, 100);
            b.emit_opaque_call_arity("fn_clobber", 16, 1);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_after_unsafe_call",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R6-S4-01: call with non-PoolAddr arg must poison frame_escaped and prevent later spill retention"
            );
        }

        // ------------------------------------------------------------------
        // R6-S4-02: `emit_opaque_call_arity(..., arg_count > 8)` passes args on
        //           the stack and MUST NOT clamp to 8 / retain caller-frame spills!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            for i in 0..8u8 {
                b.emit_load_pool(reg::A0 + i, 100 + u64::from(i));
            }
            // 9 arguments: 9th arg is passed on stack `[sp+0]`, aliasing the spill!
            b.emit_opaque_call_arity("fn_nine_args", 16, 9);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_after_9arg_call",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R6-S4-02: arg_count > 8 uses stack args and must NOT retain caller-frame spills"
            );
        }

        // ------------------------------------------------------------------
        // R6-S4-03: RV64I `x0` is hardwired to `0` across `SymState::reg(0)`,
        //           `SymState::instantiate`, `VerifiedFragBuilder::new`, and `concat_verified`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut bad_state = SymState::entry(vec![]);
            bad_state.regs[0] = SymExpr::Const(1);
            // `SymState::reg(0)` must always read 0 regardless of direct struct mutation!
            assert_eq!(
                bad_state.reg(0),
                SymExpr::Const(0),
                "R6-S4-03a: SymState::reg(0) must always return Const(0)"
            );
            // `SymState::instantiate` must also enforce `regs[0] == Const(0)`!
            let inst = bad_state.instantiate(&BTreeMap::new());
            assert_eq!(
                inst.regs[0],
                SymExpr::Const(0),
                "R6-S4-03b: SymState::instantiate must force regs[0] = Const(0)"
            );
            // `VerifiedFragBuilder::new` must reject corrupted `entry_state.regs[0] != 0` via VC!
            let mut b = VerifiedFragBuilder::new(bad_state.clone());
            b.add_vc("trivial", Pred::True);
            assert!(
                verify_vc_set(&solver, &mut cache, &b.finish().vcs).is_err(),
                "R6-S4-03c: VerifiedFragBuilder::new with entry_state.regs[0] != 0 must fail verification"
            );
            // `concat_verified` with corrupted `body.pre_entry_regs[0] != 0` must fail verification!
            let pro = VerifiedFragBuilder::new(SymState::entry(vec![])).finish();
            let body = VerifiedFragBuilder::new(bad_state).finish();
            let spliced = concat_verified(pro, body, &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R6-S4-03d: concat_verified with non-zero x0 in entry state must fail verification"
            );
        }
    }

    #[test]
    fn audit_r7_s4_hoare_emit_ret_reachability_and_x0() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R7-S4-01a: Dead epilogue after `emit_ret()` MUST NOT mutate `SymState`
        // or silently discharge postcondition VCs!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![Pred::aligned(
                SymExpr::InitReg(reg::SP),
                16,
            )]));
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_li(reg::S0, 999);
            b.emit_li(reg::A0, 0);
            b.emit_ret();
            // Dead unreachable code after `ret`!
            b.emit_ld(reg::S0, reg::SP, 0);
            b.emit_addi(reg::SP, reg::SP, 16);
            b.emit_li(reg::A0, 42);
            b.add_vc(
                "post_sp",
                Pred::eq(b.state().reg(reg::SP), SymExpr::InitReg(reg::SP)),
            );
            b.add_vc(
                "post_s0",
                Pred::eq(b.state().reg(reg::S0), SymExpr::InitReg(reg::S0)),
            );
            b.add_vc(
                "post_a0",
                Pred::eq(b.state().reg(reg::A0), SymExpr::Const(42)),
            );
            let frag = b.finish();
            assert_eq!(
                frag.post_state.reg(reg::A0),
                SymExpr::Const(0),
                "R7-S4-01a: dead instructions after emit_ret must not update post_state"
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R7-S4-01a: dead epilogue + add_vc after emit_ret MUST fail verification"
            );
        }

        // ------------------------------------------------------------------
        // R7-S4-01b: `concat_verified(pro_ending_in_ret, body)` MUST fail!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut pro = VerifiedFragBuilder::new(SymState::entry(vec![]));
            pro.emit_li(reg::A0, 0);
            pro.emit_ret();
            let pro_frag = pro.finish();

            let mut body_entry = SymState::entry(vec![]);
            body_entry.regs[reg::A0 as usize] = SymExpr::Const(0);
            let mut body = VerifiedFragBuilder::new(body_entry);
            body.emit_li(reg::A0, 42);
            body.add_vc(
                "post_a0",
                Pred::eq(body.state().reg(reg::A0), SymExpr::Const(42)),
            );
            body.emit_ret();
            let spliced = concat_verified(pro_frag, body.finish(), &BTreeMap::new());
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R7-S4-01b: concat_verified must reject non-fallthrough pro ending in emit_ret"
            );
        }

        // ------------------------------------------------------------------
        // R7-S4-01c: Valid multi-exit function with early `emit_ret()` followed by
        // `define_label(def_zero)` MUST succeed without spurious fallthrough VCs!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let mut zero_regs = BTreeMap::new();
            zero_regs.insert(reg::A0, SymExpr::Const(0));
            let (ref_zero, def_zero) = split_typed_label_with_contract(
                LabelId::new(701, 1),
                LabelContract {
                    expected_regs: zero_regs,
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![],
                },
            );
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            b.emit_relax_beqz(reg::A0, &ref_zero);
            b.emit_addi(reg::A0, reg::A0, 1);
            b.add_vc(
                "post_nonzero",
                Pred::eq(
                    b.state().reg(reg::A0),
                    SymExpr::bv_add(SymExpr::InitReg(reg::A0), SymExpr::Const(1)),
                ),
            );
            b.emit_ret();
            b.define_label(def_zero);
            b.emit_li(reg::A0, 0);
            b.add_vc(
                "post_zero",
                Pred::eq(b.state().reg(reg::A0), SymExpr::Const(0)),
            );
            b.emit_ret();
            let frag = b.finish();
            verify_vc_set(&solver, &mut cache, &frag.vcs)
                .expect("R7-S4-01c: valid early-ret followed by define_label must verify cleanly");
        }

        // ------------------------------------------------------------------
        // R7-S4-02: `concat_verified` with mutated `body.post_state.regs[0] != 0`
        // MUST emit `hoare_splice_x0_must_be_zero` and fail!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let pro = VerifiedFragBuilder::new(SymState::entry(vec![])).finish();
            let mut body = VerifiedFragBuilder::new(SymState::entry(vec![])).finish();
            body.post_state.regs[0] = SymExpr::Const(1);
            let spliced = concat_verified(pro, body, &BTreeMap::new());
            assert!(
                spliced
                    .vcs
                    .iter()
                    .any(|(_, vc)| vc.name == "hoare_splice_x0_must_be_zero"),
                "R7-S4-02: concat_verified must check body.post_state.regs[0] == 0"
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R7-S4-02: mutated body.post_state.regs[0] must fail verification"
            );
        }
    }

    #[test]
    fn audit_r8_s4_hoare_aligned_modulus_param_and_splice_escape() {
        use crate::hoare::reg;
        use glam_eval::LabelId;
        use std::collections::BTreeMap;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R8-S4-01a: Exact 64-bit SP pinning via `Pred::Aligned(..., 1<<63)` + `Aligned(..., 3)`
        // MUST poison `frame_escaped` and reject caller spill retention across opaque call!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(
                    SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(0x10010)),
                    1u64 << 63,
                ),
                Pred::aligned(
                    SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(0x10010)),
                    3,
                ),
            ]);
            let mut b = VerifiedFragBuilder::new(entry);
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_opaque_call_arity("fn_clobber_0x10000", 16, 0);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R8-S4-01a: Aligned(SP - 0x10010, 1<<63) + Aligned(..., 3) pins SP and MUST reject spill retention"
            );
        }

        // ------------------------------------------------------------------
        // R8-S4-01b: Correlated `Param("p")` inside `Pred::Aligned(SP - p, 16)` + `Eq(p, PoolAddr(100) + 16)`
        // MUST poison `frame_escaped` and reject caller spill retention!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(
                    SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Param("p".into())),
                    16,
                ),
                Pred::eq(
                    SymExpr::Param("p".into()),
                    SymExpr::bv_add(SymExpr::PoolAddr(100), SymExpr::Const(16)),
                ),
            ]);
            let mut b = VerifiedFragBuilder::new(entry);
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_load_pool(reg::A0, 100);
            b.emit_opaque_call_arity("fn_zero_ptr", 16, 1);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R8-S4-01b: Param correlated between SP-Aligned and PoolAddr Eq MUST poison frame_escaped"
            );
        }

        // ------------------------------------------------------------------
        // R8-S4-01c: `concat_verified` instantiating a label contract's `extra_pre`
        // or SP-offset `Param` with an aliasable `PoolAddr` MUST poison `combined_escaped`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let pro_entry = SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)]);
            let mut pro = VerifiedFragBuilder::new(pro_entry);
            pro.emit_addi(reg::SP, reg::SP, -16);
            pro.emit_sd(reg::S0, reg::SP, 0);
            pro.emit_load_pool(reg::A0, 100);
            pro.emit_opaque_call_arity("fn_report", 16, 1);
            let pro_frag = pro.finish();

            let sp_after = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16));
            let body_entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(sp_after.clone(), 16),
            ]);
            let mut body = VerifiedFragBuilder::new(body_entry);
            body.require_entry_sp(sp_after.clone());
            let mut lbl_regs = BTreeMap::new();
            lbl_regs.insert(reg::SP, sp_after.clone());
            let (lref, ldef) = split_typed_label_with_contract(
                LabelId::new(801, 1),
                LabelContract {
                    expected_regs: lbl_regs,
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::aligned(
                        SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Param("k".into())),
                        16,
                    )],
                },
            );
            body.emit_relax_j(&lref);
            body.define_label(ldef);
            let mut bindings = BTreeMap::new();
            bindings.insert("k".into(), SymExpr::PoolAddr(100));
            let spliced = concat_verified(pro_frag, body.finish(), &bindings);
            assert!(
                spliced
                    .vcs
                    .iter()
                    .any(|(_, vc)| vc.name == "hoare_splice_escaped_frame_spill_retention"),
                "R8-S4-01c: concat_verified must detect SP leak inside instantiated label_contract.extra_pre"
            );
            assert!(
                verify_vc_set(&solver, &mut cache, &spliced.vcs).is_err(),
                "R8-S4-01c: spliced fragment with label-contract SP leak + call spill retention must fail"
            );
        }
    }

    #[test]
    fn audit_r9_s4_beqz_sp_leak_and_select_simplify_linearity() {
        use crate::hoare::{
            LabelContract, SymState, VerifiedFragBuilder, reg, split_typed_label_with_contract,
        };
        use crate::vc_sexpr::parse_vc_spec;
        use crate::vc_value::decode_expr;
        use glam_eval::{LabelId, Value};
        use std::collections::BTreeMap;
        use std::time::Instant;

        let solver = BuiltInSymbolicSolver;

        // ------------------------------------------------------------------
        // R9-S4-01a: `emit_relax_beqz(reg::SP, ...)` pins concrete `InitReg(SP)`
        // along the taken path and MUST poison `frame_escaped` so spill retention fails!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let entry = SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)]);
            let mut b = VerifiedFragBuilder::new(entry);
            b.emit_addi(reg::SP, reg::SP, -2048); // SP = InitReg(SP) - 0x800

            let sp_pinned = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(2048));
            let mut pinned_regs = BTreeMap::new();
            pinned_regs.insert(reg::SP, sp_pinned.clone());
            pinned_regs.insert(reg::S0, SymExpr::InitReg(reg::S0));
            let (ref_pinned, def_pinned) = split_typed_label_with_contract(
                LabelId::new(901, 1),
                LabelContract {
                    expected_regs: pinned_regs,
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::aligned(sp_pinned, 16)],
                },
            );
            b.emit_relax_beqz(reg::SP, &ref_pinned);
            b.emit_ret();

            b.define_label(def_pinned);
            b.emit_addi(reg::SP, reg::SP, 2032); // SP = InitReg(SP) - 16 == 0x7f0!
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_opaque_call_arity("fn_clobber_0x7f0", 16, 0);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R9-S4-01a: emit_relax_beqz(SP, ...) pins InitReg(SP) and MUST poison frame_escaped"
            );
        }

        // ------------------------------------------------------------------
        // R9-S4-01b: `define_label` omitting `reg::SP` (havocing SP) MUST poison `frame_escaped`!
        // ------------------------------------------------------------------
        {
            let mut cache = VerifyCache::new();
            let entry = SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), 16)]);
            let mut b = VerifiedFragBuilder::new(entry);
            let (lref, ldef) = split_typed_label_with_contract(
                LabelId::new(902, 1),
                LabelContract {
                    expected_regs: BTreeMap::new(), // omits SP!
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![],
                },
            );
            b.emit_relax_j(&lref);
            b.define_label(ldef);
            // Suppose subsequent label restores SP = InitReg(SP) - 16 via contract:
            let sp16 = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), SymExpr::Const(16));
            let mut r2 = BTreeMap::new();
            r2.insert(reg::SP, sp16.clone());
            r2.insert(reg::S0, SymExpr::InitReg(reg::S0));
            let (lref2, ldef2) = split_typed_label_with_contract(
                LabelId::new(902, 2),
                LabelContract {
                    expected_regs: r2,
                    expected_stack: BTreeMap::new(),
                    extra_pre: vec![Pred::aligned(sp16, 16)],
                },
            );
            b.emit_relax_j(&lref2);
            b.define_label(ldef2);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_opaque_call_arity("fn_after_havoc_sp", 16, 0);
            b.emit_ld(reg::T0, reg::SP, 0);
            b.add_vc(
                "spill_intact",
                Pred::eq(b.state().reg(reg::T0), SymExpr::InitReg(reg::S0)),
            );
            let frag = b.finish();
            assert!(
                verify_vc_set(&solver, &mut cache, &frag.vcs).is_err(),
                "R9-S4-01b: havocing reg::SP at define_label MUST poison frame_escaped"
            );
        }

        // ------------------------------------------------------------------
        // R9-S4-02a: 40-deep nested `Select(Store(m, a, v), ...)` in `SymExpr::simplify()`
        // MUST run in linear time (`O(k)`), not `O(3^k)`!
        // ------------------------------------------------------------------
        {
            let m = SymMem::Store(
                Box::new(SymMem::Init("m".into())),
                Box::new(SymExpr::Sym("a".into())),
                Box::new(SymExpr::Sym("v".into())),
            );
            let mut e = SymExpr::Sym("x".into());
            for _ in 0..40 {
                e = SymExpr::Select(Box::new(m.clone()), Box::new(e));
            }
            let t0 = Instant::now();
            let s = e.simplify();
            assert!(
                t0.elapsed().as_millis() < 250,
                "R9-S4-02a: 40-deep Select::simplify took {:?} (expected linear < 250ms)",
                t0.elapsed()
            );
            // Verify McCarthy read-over-write still reduces exact-match & disjoint-offset selects!
            let m2 = SymMem::Store(
                Box::new(SymMem::Store(
                    Box::new(SymMem::Init("m".into())),
                    Box::new(SymExpr::bv_add(SymExpr::Sym("p".into()), SymExpr::Const(8))),
                    Box::new(SymExpr::Const(77)),
                )),
                Box::new(SymExpr::bv_add(
                    SymExpr::Sym("p".into()),
                    SymExpr::Const(16),
                )),
                Box::new(SymExpr::Const(88)),
            );
            assert_eq!(
                SymExpr::select(
                    m2.clone(),
                    SymExpr::bv_add(SymExpr::Sym("p".into()), SymExpr::Const(8))
                ),
                SymExpr::Const(77)
            );
            assert_eq!(
                SymExpr::select(
                    m2,
                    SymExpr::bv_add(SymExpr::Sym("p".into()), SymExpr::Const(16))
                ),
                SymExpr::Const(88)
            );
            // Verify nested Select equality also still simplifies!
            let m3 = SymMem::Store(
                Box::new(SymMem::Init("m".into())),
                Box::new(SymExpr::bv_add(s.clone(), SymExpr::Const(8))),
                Box::new(SymExpr::Const(99)),
            );
            assert_eq!(
                SymExpr::select(m3, SymExpr::bv_add(s, SymExpr::Const(8))),
                SymExpr::Const(99)
            );
        }

        // ------------------------------------------------------------------
        // R9-S4-02b: `vc_sexpr::parse_vc_spec` pointer-chase chain `(sd a0 a1 0)` + 30x `(ld t0 t0 0)`
        // MUST finish linearly (< 250ms)!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(hoare-prog \"chase\" (ops (sd a0 a1 0)");
            for _ in 0..30 {
                src.push_str(" (ld t0 t0 0)");
            }
            src.push_str("))");
            let t0 = Instant::now();
            let vcs = parse_vc_spec(&src).expect("valid hoare-prog");
            assert_eq!(vcs.len(), 31);
            assert!(
                t0.elapsed().as_millis() < 250,
                "R9-S4-02b: 30-step pointer-chase parse_vc_spec took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R9-S4-02c: `vc_value::decode_expr` on 30-deep `Select(Store(...), ...)`
        // MUST finish linearly (< 250ms)!
        // ------------------------------------------------------------------
        {
            let m = Value::data(
                "Mem",
                1,
                vec![
                    Value::data("Mem", 0, vec![Value::str("m")]),
                    Value::data("Expr", 10, vec![Value::str("a")]),
                    Value::data("Expr", 10, vec![Value::str("v")]),
                ],
            );
            let mut e = Value::data("Expr", 10, vec![Value::str("x")]);
            for _ in 0..30 {
                e = Value::data("Expr", 7, vec![m.clone(), e]);
            }
            let t0 = Instant::now();
            let decoded = decode_expr(&e).expect("valid Select chain");
            assert!(matches!(decoded, SymExpr::Select(_, _)));
            assert!(
                t0.elapsed().as_millis() < 250,
                "R9-S4-02c: 30-deep decode_expr took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r10_s4_linear_mul_fold_and_ld_sd_mem_sharing() {
        use crate::hoare::reg;
        use std::time::Instant;

        // ------------------------------------------------------------------
        // R10-S4-01 (HIGH): `SymExpr::simplify()` & `collect_linear*` MUST fold
        // `Mul(Const(k), x)` modulo 2^64 so repeated linear `add`/`sub` stays `O(1)`!
        // ------------------------------------------------------------------
        {
            let x = SymExpr::InitReg(reg::A0);
            let five_x = SymExpr::Mul(Box::new(SymExpr::Const(5)), Box::new(x.clone()));
            let six_x = SymExpr::bv_add(five_x, x.clone());
            let expected_six_x = SymExpr::Mul(Box::new(SymExpr::Const(6)), Box::new(x.clone()));
            assert_eq!(
                six_x, expected_six_x,
                "R10-S4-01a: (5*x) + x must fold to 6*x (not opaque Add(x, Mul(5, x)))"
            );

            // McCarthy read-over-write with scaled linear addresses (`5*p + 8 == 3*p + 2*p + 8`):
            let p = SymExpr::Sym("p".into());
            let addr1 = SymExpr::bv_add(
                SymExpr::Mul(Box::new(SymExpr::Const(5)), Box::new(p.clone())),
                SymExpr::Const(8),
            );
            let addr2 = SymExpr::bv_add(
                SymExpr::bv_add(
                    SymExpr::Mul(Box::new(SymExpr::Const(3)), Box::new(p.clone())),
                    SymExpr::Mul(Box::new(SymExpr::Const(2)), Box::new(p)),
                ),
                SymExpr::Const(8),
            );
            let m = SymMem::store(SymMem::Init("m".into()), addr1, SymExpr::Const(77));
            assert_eq!(
                SymExpr::select(m, addr2),
                SymExpr::Const(77),
                "R10-S4-01b: linear_const_diff_presimplified must cancel Mul(Const, p) coefficients"
            );

            // 35 Fibonacci pairs (70 flat `add` ops) on a 2 MiB stack in `parse_vc_spec` AND `VerifiedFragBuilder`!
            let handle = std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    let mut src = String::from("(hoare-prog \"fib70\" (ops");
                    for _ in 0..35 {
                        src.push_str(" (add a0 a0 a1) (add a1 a0 a1)");
                    }
                    src.push_str(") (post (= a0 a0)))");
                    let t0 = Instant::now();
                    let vcs = parse_vc_spec(&src).expect("R10-S4-01c parse_vc_spec fib70");
                    assert_eq!(vcs.len(), 1);
                    assert!(
                        t0.elapsed().as_millis() < 250,
                        "R10-S4-01c: 70-add fib parse_vc_spec took {:?}",
                        t0.elapsed()
                    );

                    let entry = SymState::entry(vec![]);
                    let mut b = VerifiedFragBuilder::new(entry);
                    let t1 = Instant::now();
                    for _ in 0..35 {
                        b.emit_add(reg::A0, reg::A0, reg::A1);
                        b.emit_add(reg::A1, reg::A0, reg::A1);
                    }
                    assert!(
                        t1.elapsed().as_millis() < 250,
                        "R10-S4-01d: 70-add fib VerifiedFragBuilder took {:?}",
                        t1.elapsed()
                    );
                    // Exact Fibonacci coefficients modulo 2^64:
                    let (mut ca0, mut ca1) = (1u64, 0u64);
                    let (mut cb0, mut cb1) = (0u64, 1u64);
                    for _ in 0..35 {
                        ca0 = ca0.wrapping_add(cb0);
                        ca1 = ca1.wrapping_add(cb1);
                        cb0 = ca0.wrapping_add(cb0);
                        cb1 = ca1.wrapping_add(cb1);
                    }
                    let expected_a0 = SymExpr::bv_add(
                        SymExpr::Mul(Box::new(SymExpr::Const(ca0)), Box::new(SymExpr::InitReg(reg::A0))),
                        SymExpr::Mul(Box::new(SymExpr::Const(ca1)), Box::new(SymExpr::InitReg(reg::A1))),
                    );
                    assert_eq!(
                        b.state().reg(reg::A0),
                        expected_a0,
                        "R10-S4-01d: 70-add Fibonacci result must collapse to exact 2-atom linear form"
                    );
                })
                .expect("spawn r10-s4-01 thread");
            handle.join().expect("R10-S4-01 thread must not overflow");
        }

        // ------------------------------------------------------------------
        // R10-S4-02 (HIGH): 25 alternating `(ld, sd)` pairs with unknown aliasing
        // MUST stay linear (no 2^25 OOM!) in both `parse_vc_spec` and `VerifiedFragBuilder`,
        // AND oversized `hoare-prog` specs MUST fail closed cleanly under node budget!
        // ------------------------------------------------------------------
        {
            // (a) 25-word unrolled memcpy in `parse_vc_spec` (51 ops):
            let mut src = String::from(
                "(hoare-prog \"memcpy25\" (pre (aligned a1 8) (aligned a2 8)) (ops (sd a0 a1 0)",
            );
            for i in 0..25 {
                let off = i * 8;
                src.push_str(&format!(" (ld t0 a2 {off}) (sd t0 a1 {})", off + 8));
            }
            src.push_str(") (post (= t0 t0)))");
            let t0 = Instant::now();
            let vcs = parse_vc_spec(&src).expect("R10-S4-02a parse_vc_spec memcpy25");
            assert_eq!(vcs.len(), 52);
            assert!(
                t0.elapsed().as_millis() < 1_000,
                "R10-S4-02a: 25-word memcpy parse_vc_spec took {:?}",
                t0.elapsed()
            );

            // (b) 25-word unrolled memcpy in `VerifiedFragBuilder` (51 ops):
            let entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::A1), 8),
                Pred::aligned(SymExpr::InitReg(12), 8),
            ]);
            let mut b = VerifiedFragBuilder::new(entry);
            let t1 = Instant::now();
            b.emit_sd(reg::A0, reg::A1, 0);
            for i in 0..25 {
                let off = i * 8;
                b.emit_ld(reg::T0, 12, off);
                b.emit_sd(reg::T0, reg::A1, off + 8);
            }
            let frag = b.finish();
            assert!(
                t1.elapsed().as_millis() < 1_000,
                "R10-S4-02b: 25-word memcpy VerifiedFragBuilder took {:?}",
                t1.elapsed()
            );
            let solver = BuiltInSymbolicSolver;
            let mut cache = VerifyCache::new();
            verify_vc_set(&solver, &mut cache, &frag.vcs)
                .expect("R10-S4-02b: 25-word memcpy alignment VCs must verify cleanly");

            // (c) Pathological 400-pair unresolved load/store in `parse_vc_spec` fails closed under node cap!
            let mut huge = String::from("(hoare-prog \"huge_mem\" (ops (sd a0 a1 0)");
            for i in 0..400 {
                huge.push_str(&format!(" (ld t0 a2 {}) (sd t0 a1 {})", i * 8, (i + 1) * 8));
            }
            huge.push_str("))");
            let t2 = Instant::now();
            assert!(
                parse_vc_spec(&huge).is_err(),
                "R10-S4-02c: oversized hoare-prog must fail closed cleanly under AST node budget"
            );
            assert!(
                t2.elapsed().as_millis() < 2_500,
                "R10-S4-02c: budget rejection took {:?}",
                t2.elapsed()
            );
        }
    }

    #[test]
    fn audit_r11_s4_opaque_linear_spill_and_init_select_blowups() {
        use crate::hoare::{SymState, VerifiedFragBuilder, reg};
        use crate::vc::{expr_node_count_capped, mem_node_count_capped};
        use std::time::Instant;

        // ------------------------------------------------------------------
        // R11-S4-01 (HIGH): `rebuild_linear` MUST NOT clone `SymAtom::Opaque`
        // subtrees for coefficients 2..=4 / -4..=-2 (`O(4^d)` OOM blowup).
        // ------------------------------------------------------------------
        {
            let t0 = Instant::now();
            let mut e = SymExpr::Xor(
                Box::new(SymExpr::Sym("x".into())),
                Box::new(SymExpr::Sym("y".into())),
            );
            for _ in 0..20 {
                e = SymExpr::Xor(
                    Box::new(SymExpr::Mul(Box::new(SymExpr::Const(4)), Box::new(e))),
                    Box::new(SymExpr::Const(1)),
                )
                .simplify();
            }
            let nodes = expr_node_count_capped(&e, 2_000);
            assert!(
                nodes < 120,
                "R11-S4-01a: 20-deep Mul(4, Xor(..)) must stay linear (< 120 nodes), got {nodes}"
            );
            // Also verify negative coefficient `-4` (u64::MAX - 3):
            let mut en = SymExpr::Xor(
                Box::new(SymExpr::Sym("x".into())),
                Box::new(SymExpr::Sym("y".into())),
            );
            for _ in 0..20 {
                en = SymExpr::Xor(
                    Box::new(SymExpr::Mul(
                        Box::new(SymExpr::Const(4u64.wrapping_neg())),
                        Box::new(en),
                    )),
                    Box::new(SymExpr::Const(1)),
                )
                .simplify();
            }
            let neg_nodes = expr_node_count_capped(&en, 2_000);
            assert!(
                neg_nodes < 180,
                "R11-S4-01b: 20-deep Mul(-4, Xor(..)) must stay linear (< 180 nodes), got {neg_nodes}"
            );
            assert!(t0.elapsed().as_millis() < 500);
        }

        // ------------------------------------------------------------------
        // R11-S4-02 (HIGH): `emit_opaque_call_arity` retaining caller-frame spills
        // across unknown-alias stores MUST bind unresolved `Select(Store(..), ..)`
        // to fresh params instead of blowing up `O(M^k)`.
        // ------------------------------------------------------------------
        {
            let t0 = Instant::now();
            let entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(SymExpr::InitReg(reg::A0), 8),
            ]);
            let mut b = VerifiedFragBuilder::new(entry);
            b.emit_addi(reg::SP, reg::SP, -32);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_sd(9, reg::SP, 8);
            for _ in 0..30 {
                b.emit_sd(reg::T0, reg::A0, 0);
                b.emit_opaque_call_arity("f", 16, 0);
            }
            let frag = b.finish();
            let mnodes = mem_node_count_capped(&frag.post_state.stack_mem, 2_000);
            assert!(
                mnodes < 100,
                "R11-S4-02: 30 opaque calls with 2 retained spills must keep stack_mem O(M) (< 100 nodes), got {mnodes}"
            );
            assert!(t0.elapsed().as_millis() < 500);
        }

        // ------------------------------------------------------------------
        // R11-S4-03 (HIGH): `emit_ld` pointer-chasing `Select(Init(..), ..)`
        // MUST bind nested `Select` loads to fresh params instead of `O(2^k)`.
        // ------------------------------------------------------------------
        {
            let t0 = Instant::now();
            let mut b = VerifiedFragBuilder::new(SymState::entry(vec![]));
            for _ in 0..35 {
                b.emit_ld(reg::A0, reg::A0, 0);
                b.emit_ld(reg::A1, reg::A0, 8);
                b.emit_add(reg::A0, reg::A0, reg::A1);
            }
            let frag = b.finish();
            let anodes = expr_node_count_capped(&frag.post_state.reg(reg::A0), 2_000);
            assert!(
                anodes < 100,
                "R11-S4-03: 35-iter ld/ld/add pointer-chase must keep A0 O(1) (< 100 nodes), got {anodes}"
            );
            assert!(t0.elapsed().as_millis() < 500);
        }
    }

    #[test]
    fn audit_r12_s4_spill_sp_taint_and_hoare_prog_metering() {
        use crate::hoare::{SymState, VerifiedFragBuilder, reg};
        use glam_eval::LabelId;
        use std::time::Instant;

        // ------------------------------------------------------------------
        // R12-S4-01 (HIGH): `emit_opaque_call_arity` wrapping an unresolved
        // aliasing spill via `bind_fresh_load_param` MUST propagate `InitReg(SP)` /
        // `sp_offset_params` taint so `frame_escaped` fires (`hoare_escaped_frame_spill_retention`)
        // and cannot both prove `A0 == SP - 16` AND retain caller spills across `g`!
        // ------------------------------------------------------------------
        {
            let entry = SymState::entry(vec![
                Pred::aligned(SymExpr::InitReg(reg::SP), 16),
                Pred::aligned(SymExpr::InitReg(reg::A0), 8),
            ]);
            let mut b = VerifiedFragBuilder::new(entry);
            b.emit_addi(reg::SP, reg::SP, -16);
            b.emit_li(reg::S0, 0);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_li(reg::T0, 1);
            b.emit_sd(reg::T0, reg::A0, 0);
            b.emit_opaque_call_arity("f", 16, 0);
            let (ref_unaliased, _) = split_typed_label(LabelId::new(1, 1), None, vec![]);
            b.emit_ld(9, reg::SP, 0);
            b.emit_relax_beqz(9, &ref_unaliased);
            b.emit_li(reg::S0, 77);
            b.emit_sd(reg::S0, reg::SP, 0);
            b.emit_opaque_call_arity("g", 16, 0);
            b.emit_ld(6, reg::SP, 0);
            b.add_vc(
                "proves_spill_intact_across_g",
                Pred::eq(b.state().reg(6), SymExpr::Const(77)),
            );
            let frag = b.finish();
            let mut cache = VerifyCache::new();
            let rep = crate::vc::verify_vc_set(&BuiltInSymbolicSolver, &mut cache, &frag.vcs);
            assert!(
                rep.is_err()
                    && frag
                        .vcs
                        .iter()
                        .any(|(_, vc)| vc.name == "hoare_escaped_frame_spill_retention"),
                "R12-S4-01: unresolved aliasing spill retention MUST poison frame_escaped and emit hoare_escaped_frame_spill_retention, got rep={rep:?}"
            );
        }

        // ------------------------------------------------------------------
        // R12-S4-02 (HIGH): Unmetered `pool`+`add` chain in `eval_hoare_prog`
        // MUST hit `MAX_HOARE_PROG_NODES` cleanly in < 200ms without O(N^2)
        // blowup or stack overflow!
        // ------------------------------------------------------------------
        {
            let t0 = Instant::now();
            let mut src = String::from("(hoare-prog \"pool_chain\" (ops");
            for k in 1..=2_500u64 {
                src.push_str(&format!(" (pool t0 {k}) (add a0 a0 t0)"));
            }
            src.push_str("))");
            let res = parse_vc_spec(&src);
            assert!(
                res.is_err(),
                "R12-S4-02: 2,500 pool+add ops must trip MAX_HOARE_PROG_NODES, got Ok"
            );
            assert!(
                t0.elapsed().as_millis() < 500,
                "R12-S4-02: metering must reject fast (< 500ms), took {}ms",
                t0.elapsed().as_millis()
            );
        }
    }

    #[test]
    fn audit_r13_s4_lrat_vc_and_sexpr_dos_bounds() {
        use std::time::Instant;

        // ------------------------------------------------------------------
        // R13-S4-01 (HIGH): `verify_lrat` must NOT blow up O(M*R*K) on RAT
        // proofs with repeated satisfied RUP hints and multiple RAT groups
        // (both tautology-repeated lits AND distinct falsified lits), nor
        // O(N^2) scanning all active clauses on every RAT step!
        // ------------------------------------------------------------------
        {
            // (1a) Tautology `[100; 2000, -100]` + 2,000 repeated hints + 2,000 RAT groups.
            let cnf = CnfFormula {
                num_vars: 2000,
                clauses: vec![vec![1]],
            };
            let k = 2_000usize;
            let mut steps = Vec::new();
            steps.push(LratStep::Add {
                id: 2,
                lits: vec![-100, 1],
                hints: vec![1],
            });
            let mut taut = vec![100i32; k];
            taut.push(-100);
            steps.push(LratStep::Add {
                id: 3,
                lits: taut,
                hints: vec![],
            });
            let mut rat_hints: Vec<i64> = vec![3; k];
            for _ in 0..k {
                rat_hints.push(-2);
                rat_hints.push(1);
            }
            steps.push(LratStep::Add {
                id: 4,
                lits: vec![100],
                hints: rat_hints,
            });
            let t0 = Instant::now();
            let res = verify_lrat(&cnf, &LratProof { steps });
            let ms = t0.elapsed().as_millis();
            assert!(
                res.is_err() && ms < 1_000,
                "R13-S4-01a: tautology RAT step (k={k}) must reject fast (< 1000ms, took {ms}ms, res={res:?})"
            );

            // (1b) Distinct falsified literals `[200..699, -100, 1]` (blocked by unit `1`!) + 500
            //      distinct clauses `502..=1001` defeating naive dedup, proving base-trail checkpointing
            //      + hint dedup + lit_occ completeness check all run in < 100ms!
            let d = 500i32;
            let mut cnf_clauses = vec![vec![1]];
            for i in 0..d {
                cnf_clauses.push(vec![-(200 + i)]);
            }
            let cnf_b = CnfFormula {
                num_vars: 2000,
                clauses: cnf_clauses,
            };
            let base_id = (d as u64) + 2;
            let mut steps_b = Vec::new();
            for i in 0..d {
                steps_b.push(LratStep::Add {
                    id: base_id + (i as u64),
                    lits: vec![-100, 1],
                    hints: vec![1],
                });
            }
            let long_cid = base_id + (d as u64);
            // Clause `long_cid = [200..699, 100, -100, 1]` (tautology with 500 distinct falsified lits,
            // blocked on `1` when unit clause `1` is propagated in `rup_hints`).
            let mut distinct_cl: Vec<i32> = (200..(200 + d)).collect();
            distinct_cl.push(100);
            distinct_cl.push(-100);
            distinct_cl.push(1);
            steps_b.push(LratStep::Add {
                id: long_cid,
                lits: distinct_cl,
                hints: vec![],
            });
            // Pre-propagate unit clause `1` and all 500 unit clauses `2..=501` in `rup_hints`,
            // then repeat `long_cid` 500x, then 500 distinct RAT groups!
            let mut hints_b: Vec<i64> = (1..=(d as i64 + 1)).collect();
            hints_b.extend(std::iter::repeat_n(long_cid as i64, d as usize));
            for i in 0..d {
                hints_b.push(-((base_id + (i as u64)) as i64));
                hints_b.push(1);
            }
            steps_b.push(LratStep::Add {
                id: long_cid + 1,
                lits: vec![100],
                hints: hints_b,
            });
            let t1 = Instant::now();
            let res_b = verify_lrat(&cnf_b, &LratProof { steps: steps_b });
            let ms_b = t1.elapsed().as_millis();
            assert!(
                res_b.is_err()
                    && res_b
                        .as_ref()
                        .unwrap_err()
                        .contains("without deriving the empty clause")
                    && ms_b < 1_000,
                "R13-S4-01b: distinct-lit RAT step (d={d}) must pass RAT step cleanly in < 1000ms (took {ms_b}ms, res={res_b:?})"
            );
        }

        // ------------------------------------------------------------------
        // R13-S4-02a (HIGH): `BuiltInSymbolicSolver::solve` must NOT blow up
        // O(N^3) on `Pred::And` of K subgoals with 2*K Eq/Ne assumptions!
        // ------------------------------------------------------------------
        {
            let k = 100usize;
            let mut assumps = Vec::with_capacity(2 * k);
            for i in 0..k {
                assumps.push(Pred::eq(
                    SymExpr::bv_add(SymExpr::Sym("x".into()), SymExpr::Sym(format!("a{i}"))),
                    SymExpr::Const(0),
                ));
                assumps.push(Pred::ne(
                    SymExpr::bv_add(SymExpr::Sym("x".into()), SymExpr::Sym(format!("b{i}"))),
                    SymExpr::Const(1),
                ));
            }
            let goal = Pred::And(vec![
                Pred::eq(
                    SymExpr::Sym("x".into()),
                    SymExpr::Sym("x".into())
                );
                k
            ]);
            let vc = VerificationCondition::new("r13_s4_02a_cubic", assumps, goal);
            let t0 = Instant::now();
            let out = BuiltInSymbolicSolver.solve(&vc);
            let ms = t0.elapsed().as_millis();
            assert!(
                matches!(out, VerifyOutcome::Valid(_)) && ms < 1_000,
                "R13-S4-02a: BuiltInSymbolicSolver on K={k} And+Eq/Ne must finish Valid in < 1000ms (took {ms}ms, out={out:?})"
            );
        }

        // ------------------------------------------------------------------
        // R13-S4-02b (HIGH): `VerificationCondition::relevant_assumptions`
        // must scale linearly O(N) on chained equalities (not O(N^2))!
        // ------------------------------------------------------------------
        {
            let n = 2_000usize;
            let mut assumps = Vec::with_capacity(n);
            for i in 0..n {
                assumps.push(Pred::eq(
                    SymExpr::Sym(format!("p{i}")),
                    SymExpr::Sym(format!("p{}", i + 1)),
                ));
            }
            let goal = Pred::eq(SymExpr::Sym(format!("p{n}")), SymExpr::Const(0));
            let vc = VerificationCondition::new("r13_s4_02b_chain", assumps, goal);
            let t0 = Instant::now();
            let rel = vc.relevant_assumptions();
            let ms = t0.elapsed().as_millis();
            assert_eq!(rel.len(), n);
            assert!(
                ms < 1_000,
                "R13-S4-02b: relevant_assumptions on N={n} chain must finish in < 1000ms (took {ms}ms)"
            );
        }

        // ------------------------------------------------------------------
        // R13-S4-03 (HIGH): `eval_hoare_prog` must meter register clones
        // INSIDE `parse_pred`/`parse_expr` (`post`, `assert-eq`, `assert-ne`)
        // before allocating gigabytes!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(hoare-prog \"post_oom\" (ops");
            // Build a 7-level binary tree of `add` over regs 1..=128 into reg 255.
            let mut cur: Vec<u8> = (1..=128).collect();
            while cur.len() > 1 {
                let mut nxt = Vec::new();
                for pair in cur.chunks(2) {
                    let dst = if cur.len() == 2 { 255 } else { pair[0] };
                    src.push_str(&format!(" (add {dst} {} {})", pair[0], pair[1]));
                    nxt.push(dst);
                }
                cur = nxt;
            }
            // 16 distinct loads from reg 255 into regs 1..=16.
            for i in 1..=16u8 {
                src.push_str(&format!(" (ld {i} 255 {})", (i as i64) * 8));
            }
            // 4-level binary tree summing regs 1..=16 into reg 10 (`a0`).
            let mut cur2: Vec<u8> = (1..=16).collect();
            while cur2.len() > 1 {
                let mut nxt = Vec::new();
                for pair in cur2.chunks(2) {
                    let dst = if cur2.len() == 2 { 10 } else { pair[0] };
                    src.push_str(&format!(" (add {dst} {} {})", pair[0], pair[1]));
                    nxt.push(dst);
                }
                cur2 = nxt;
            }
            src.push_str(") (post (and");
            for _ in 0..800 {
                src.push_str(" (= a0 0)");
            }
            src.push_str(")))");

            let t0 = Instant::now();
            let res = parse_vc_spec(&src);
            let ms = t0.elapsed().as_millis();
            assert!(
                res.is_err() && ms < 1_000,
                "R13-S4-03: repeated large-reg clones in post MUST trip node budget immediately (< 1000ms, took {ms}ms, res={:?})",
                res.as_ref().err()
            );
        }
    }

    #[test]
    fn audit_r14_s4_vc_sexpr_and_lrat_gen() {
        use std::time::Instant;

        // ------------------------------------------------------------------
        // R14-S4-03a (MEDIUM): `ClauseDb::lit_occ` MUST NOT falsely reject a
        // valid RAT proof when a deleted clause ID is reused for a clause
        // without `-pivot`!
        // ------------------------------------------------------------------
        {
            let mut cnf = CnfFormula::new();
            cnf.add_clause(vec![-3, 1]); // id 1
            cnf.add_clause(vec![2]); // id 2
            cnf.add_clause(vec![-2]); // id 3
            let proof = LratProof {
                steps: vec![
                    LratStep::Delete { ids: vec![1] },
                    // Reuse deleted ID 1 with clause [2] (no longer contains -3!):
                    LratStep::Add {
                        id: 1,
                        lits: vec![2],
                        hints: vec![2],
                    },
                    // Pure-literal RAT on pivot 3 (no active clause contains -3!):
                    LratStep::Add {
                        id: 4,
                        lits: vec![3],
                        hints: vec![],
                    },
                    LratStep::Add {
                        id: 5,
                        lits: vec![],
                        hints: vec![2, 3],
                    },
                ],
            };
            verify_lrat(&cnf, &proof).expect(
                "R14-S4-03a: valid RAT step after reusing deleted ID 1 without -3 MUST pass",
            );
        }

        // ------------------------------------------------------------------
        // R14-S4-03b (MEDIUM): Repeated delete+reinsert of ID 1 MUST NOT
        // accumulate duplicate stale entries in `lit_occ[-3]`!
        // ------------------------------------------------------------------
        {
            let mut cnf = CnfFormula::new();
            cnf.add_clause(vec![-3, 2]); // id 1
            cnf.add_clause(vec![2]); // id 2
            cnf.add_clause(vec![-2]); // id 3
            let mut steps = Vec::new();
            for _ in 0..2_000 {
                steps.push(LratStep::Delete { ids: vec![1] });
                steps.push(LratStep::Add {
                    id: 1,
                    lits: vec![-3, 2],
                    hints: vec![2],
                });
            }
            // One RAT step on pivot 3 (clause 1 is blocked by literal 2 from rup hint 2):
            steps.push(LratStep::Add {
                id: 4,
                lits: vec![3],
                hints: vec![2],
            });
            steps.push(LratStep::Add {
                id: 5,
                lits: vec![],
                hints: vec![2, 3],
            });
            let t0 = Instant::now();
            verify_lrat(&cnf, &LratProof { steps }).expect(
                "R14-S4-03b: reused ID 1 must evict prior generations from lit_occ cleanly",
            );
            assert!(
                t0.elapsed().as_millis() < 1_000,
                "R14-S4-03b: took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R14-S4-01a & 01b (HIGH): `discharge_goal_indexed` MUST NOT scale
        // O(D*M*|goal|) on irrelevant `sym_substs` OR O(K*M) on sibling `Implies`!
        // ------------------------------------------------------------------
        {
            // (1a) 1,000 irrelevant Sym(x_i)==Sym(g) + 32 nested Implies wrapping 500-clause And:
            let mut assumps = Vec::with_capacity(1_000);
            for i in 0..1_000 {
                assumps.push(Pred::eq(
                    SymExpr::Sym(format!("x_{i}")),
                    SymExpr::Sym("g".into()),
                ));
            }
            let mut body = Pred::And(vec![
                Pred::eq(SymExpr::Sym("g".into()), SymExpr::Const(0));
                500
            ]);
            for j in 0..32 {
                body = Pred::Implies(
                    Box::new(Pred::eq(
                        SymExpr::Sym(format!("y_{j}")),
                        SymExpr::Sym("g".into()),
                    )),
                    Box::new(body),
                );
            }
            let vc_a = VerificationCondition::new("r14_s4_01a", assumps.clone(), body);
            let t0 = Instant::now();
            let _ = BuiltInSymbolicSolver.solve(&vc_a);
            assert!(
                t0.elapsed().as_millis() < 500,
                "R14-S4-01a: nested Implies + irrelevant sym_substs took {:?}",
                t0.elapsed()
            );

            // (1b) 1,000 assumptions + 1,000 sibling Implies(y_j == g, True):
            let mut siblings = Vec::with_capacity(1_000);
            for j in 0..1_000 {
                siblings.push(Pred::Implies(
                    Box::new(Pred::eq(
                        SymExpr::Sym(format!("y_{j}")),
                        SymExpr::Sym("g".into()),
                    )),
                    Box::new(Pred::True),
                ));
            }
            let vc_b = VerificationCondition::new("r14_s4_01b", assumps, Pred::And(siblings));
            let t1 = Instant::now();
            let out_b = BuiltInSymbolicSolver.solve(&vc_b);
            assert!(
                matches!(out_b, VerifyOutcome::Valid(_)) && t1.elapsed().as_millis() < 500,
                "R14-S4-01b: 1k sibling Implies over 1k assumptions must finish Valid in < 500ms (took {:?}, out={out_b:?})",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R14-S4-02 (HIGH): Cancelling `(sub 2 10 10)` in `eval_hoare_prog`
        // MUST meter `get_reg` clones BEFORE simplification!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(hoare-prog \"sub_cancel_bypass\" (ops");
            let mut cur: Vec<u8> = (1..=128).collect();
            while cur.len() > 1 {
                let mut nxt = Vec::new();
                for pair in cur.chunks(2) {
                    let dst = if cur.len() == 2 { 255 } else { pair[0] };
                    src.push_str(&format!(" (add {dst} {} {})", pair[0], pair[1]));
                    nxt.push(dst);
                }
                cur = nxt;
            }
            for i in 1..=8u8 {
                src.push_str(&format!(" (ld {i} 255 {})", (i as i64) * 8));
            }
            let mut cur2: Vec<u8> = (1..=8).collect();
            while cur2.len() > 1 {
                let mut nxt = Vec::new();
                for pair in cur2.chunks(2) {
                    let dst = if cur2.len() == 2 { 10 } else { pair[0] };
                    src.push_str(&format!(" (add {dst} {} {})", pair[0], pair[1]));
                    nxt.push(dst);
                }
                cur2 = nxt;
            }
            // Repeat cancelling `(sub 2 10 10)` 200 times (~800,000 cloned nodes >> 65,536!):
            for _ in 0..200 {
                src.push_str(" (sub 2 10 10)");
            }
            src.push_str(") (post (= x2 0)))");
            let t0 = Instant::now();
            let res = parse_vc_spec(&src);
            assert!(
                res.is_err() && t0.elapsed().as_millis() < 1_000,
                "R14-S4-02: cancelling (sub 2 10 10) must meter get_reg and reject (took {:?}, res={:?})",
                t0.elapsed(),
                res.as_ref().err()
            );
        }
    }

    #[test]
    fn audit_h1_h2_h4_verify_regressions() {
        use glam_hash::{HashError, WireReader, WireWriter};

        // R12-S4-L4: out-of-range register index (>= 32) panics even in unreachable code after emit_ret!
        let mut fb = VerifiedFragBuilder::new(SymState::entry(vec![]));
        fb.emit_ret();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            fb.emit_add(32, 1, 2);
        }));
        assert!(
            panic_res.is_err(),
            "R12-S4-L4: emit_add with invalid reg 32 must panic even when unreachable"
        );

        // H1/H2: depth-200 SymExpr & Pred roundtrip via unified MAX_VC_AST_DEPTH = 256, while depth-257 fails cleanly!
        let mut e200 = SymExpr::Const(1);
        for _ in 0..200 {
            e200 = SymExpr::Add(Box::new(e200), Box::new(SymExpr::Const(1)));
        }
        let p200 = Pred::Eq(e200.clone(), SymExpr::Const(0));
        let mut w = WireWriter::new();
        p200.encode_wire(&mut w);
        let bytes = w.into_bytes();
        let mut r = WireReader::new(&bytes);
        let dec =
            Pred::decode_wire(&mut r).expect("depth-200 Pred must wire-roundtrip under 256 cap");
        assert_eq!(dec, p200);
        assert!(r.is_eof());

        let mut e260 = SymExpr::Const(1);
        for _ in 0..260 {
            e260 = SymExpr::Add(Box::new(e260), Box::new(SymExpr::Const(1)));
        }
        let mut w2 = WireWriter::new();
        e260.encode_wire(&mut w2);
        let bytes2 = w2.into_bytes();
        let mut r2 = WireReader::new(&bytes2);
        assert!(matches!(
            SymExpr::decode_wire(&mut r2),
            Err(HashError::MaxDepthExceeded(MAX_VC_AST_DEPTH))
        ));
    }
}
