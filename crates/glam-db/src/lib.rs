//! `glam-db` — Content-addressed SQLite WAL code database, multi-agent 3-tier OCC/VCS engine,
//! derived caches (`typecheck_facts`, `proof_certs`, `law_mutations`, `discovery_index`, `blobs/`),
//! and crypto-agile `glam-bundle-v1` interchange format.

pub mod backend;
pub mod bundle;
pub mod codec;
pub mod demo;
pub mod error;
pub mod types;
pub mod vcs;

pub use backend::{CasSwapOutcome, SqliteBackend, StorageBackend, now_unix_s};
pub use bundle::{
    BUNDLE_MAGIC, BUNDLE_VERSION, BundleRecordTag, CHECKER_VERSION, ExportSummary, ImportSummary,
    ProofImportMode, decode_and_import_bundle, encode_bundle, validate_ref_target,
    validate_staged_commit_refs, validate_staged_spec_closure, verify_witness_envelope,
};
pub use codec::{
    WitnessPayload, format_term_brief, pack_witness_envelope, unpack_commit_envelope,
    unpack_witness_envelope,
};
pub use demo::{seed_demo_projects, seed_demo_projects_with_force};
pub use error::DbError;
pub use glam_verify::LeanExportPackage;
pub use types::{
    CacheCategory, CacheStats, CategoryStats, CommitNode, DiscoveryRecord, FootprintSummary,
    ProjectCacheStats, RefEntry, RefKind, RemoteEntry, RemoteRefEntry, SemanticChangeKind,
    SemanticDiffEntry, StoredProofCert, VerificationStatus,
};
pub use vcs::{
    ConflictDetail, GlamDb, LandOutcome, LandPolicy, PROOF_EVAL_MAX_STEPS, VIEW_EVAL_MAX_STEPS,
    collect_delta_static_spec_refs, collect_delta_writes, collect_object_vcs,
    collect_static_spec_refs, default_kernel_env, eval_slot_bounded, eval_str_slot, eval_u64_slot,
    is_doc_or_view_meta, match_meta_slot, resolve_home_dir,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    use glam_hash::{HashAlg, NodeKind};
    use glam_obj::{
        ClauseKind, ObjCtorRef, ObjMatchArm, ObjNamedMatchArm, ObjTerm, ReadDep, SchemaRef,
        SlotBody, SlotClause, SlotPath, SlotRef, SpecDelta,
    };
    use glam_verify::{Pred, SymExpr, VerificationCondition};

    use super::*;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_home(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "glam_db_test_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn demo_seed_incremental_cache_semantic_diff_and_discovery_search() {
        let home = temp_home("demo");
        let db = GlamDb::open(&home).expect("open db");
        let (c16, c32) = seed_demo_projects(&db).expect("seed demo");

        // Re-checking `main/head` in a fresh GlamDb handle hits persistent `cache.sqlite` 100%!
        let db2 = GlamDb::open(&home).expect("reopen db");
        let r_warm = db2
            .check_commit(&c16, "main", Some("head"))
            .expect("warm check");
        assert_eq!(
            r_warm.checked_slots, 0,
            "all layers should hit persistent cache"
        );
        assert!(r_warm.cached_slots >= 8);

        // Semantic diff between align=16 and align=32 flags `abi.stack_align` as impl-only
        // (same `U64Ty` contract) and leaves `doc.*` untouched.
        let diffs = db2.semantic_diff(&c16, &c32).expect("semantic diff");
        assert!(diffs.iter().any(|d| {
            d.path == SlotPath::new(["abi", "stack_align"])
                && d.kind == SemanticChangeKind::ImplementationOnly
        }));

        // Live computed `META.doc.summary` and `META.view.html` automatically adapt to overrides!
        let obj16 = db2.resolve_commit(&c16).expect("resolve 16");
        let obj32 = db2.resolve_commit(&c32).expect("resolve 32");
        assert_eq!(
            eval_str_slot(&obj16, &SlotPath::new(["META", "doc", "summary"])).as_deref(),
            Some("RV64I verified direct-style assembly system (stack_align=16)")
        );
        assert_eq!(
            eval_str_slot(&obj32, &SlotPath::new(["META", "doc", "summary"])).as_deref(),
            Some("RV64I verified direct-style assembly system (stack_align=32)")
        );
        assert!(
            eval_str_slot(&obj32, &SlotPath::new(["META", "view", "html"]))
                .unwrap()
                .contains("abi.stack_align = 32")
        );

        // Discovery index finds live-evaluated `META.doc.*` slots cleanly!
        let hits = db2
            .search_discovery("stack_align=32", Some("main"))
            .expect("search");
        assert!(!hits.is_empty());

        // Cache stats show non-zero durable nodes, facts, verified proofs, and discovery records.
        let stats = db2.cache_stats().expect("stats");
        assert!(stats.durable_nodes.entries > 0);
        assert!(stats.typecheck_facts.entries > 0);
        assert!(stats.proof_certs_verified.entries >= 8);
        assert_eq!(stats.proof_certs_unverified.entries, 0);

        // Pure extraction writes pure-glam `asm.result` (`bin/rv64_probe.bin`) + PCC `bin/fn_log_add` + `proofs/*`.
        let out_dir = home.join("extracted");
        let (_, files) = db2
            .extract_pure_artifacts(&c16, "main", &out_dir)
            .expect("extract");
        assert_eq!(files.len(), 6);
        assert!(out_dir.join("bin/fn_log_add").exists());
        assert!(out_dir.join("bin/rv64_probe.bin").exists());
        assert!(out_dir.join("proofs/obligations.cert").exists());
        assert!(out_dir.join("proofs/obligations.smt2").exists());
        assert_eq!(
            std::fs::read(out_dir.join("bin/rv64_probe.bin"))
                .unwrap()
                .len(),
            16 * 4
        );
        assert!(out_dir.join("proofs/fn_log_add.cert").exists());

        // Selective clear (`keep_proofs = true`) preserves verified proofs!
        db2.clear_cache(None, true).expect("clear keeping proofs");
        let after = db2.cache_stats().expect("stats after clear");
        assert_eq!(after.typecheck_facts.entries, 0);
        assert!(after.proof_certs_verified.entries >= 8);

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn three_tier_occ_fast_forward_tier1_commute_tier2_reverify_and_tier3_conflict() {
        let home = temp_home("occ");
        let db = GlamDb::open(&home).expect("open");
        seed_demo_projects(&db).expect("seed");

        // --- Tier 1: Agent A edits `doc.summary`, Agent B edits `abi.stack_align`? Wait:
        // let's make Agent A edit `slot_a` and Agent B edit `slot_b` (disjoint writes & clean reads!).
        db.open_draft("main", "agent-a", "head").expect("draft a");
        db.open_draft("main", "agent-b", "head").expect("draft b");

        db.commit_delta_on_ref(
            "main",
            "wip/agent-a",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("slot_a"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(111), vec![]),
                    },
                )],
                ..Default::default()
            },
            "agent-a",
            "add slot_a",
        )
        .expect("edit a");

        db.commit_delta_on_ref(
            "main",
            "wip/agent-b",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("slot_b"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(222), vec![]),
                    },
                )],
                ..Default::default()
            },
            "agent-b",
            "add slot_b",
        )
        .expect("edit b");

        // Agent A lands first -> Fast-Forward CAS!
        let land_a = db
            .land_draft("main", "wip/agent-a", "head", LandPolicy::AutoRebase)
            .expect("land a");
        assert!(matches!(land_a, LandOutcome::FastForward { .. }));

        // Agent B lands second -> Tier 1 Disjoint Commutation (reuses proofs, zero clobber)!
        let land_b = db
            .land_draft("main", "wip/agent-b", "head", LandPolicy::AutoRebase)
            .expect("land b");
        assert!(matches!(
            land_b,
            LandOutcome::Tier1Commuted {
                reused_proofs: true,
                ..
            }
        ));

        // Verify BOTH `slot_a` and `slot_b` are present on `main/head`!
        let head = db.get_ref("main", "head").unwrap().unwrap().commit_hash;
        let resolved = db.resolve_commit(&head).expect("resolve");
        assert!(resolved.slots.contains_key(&SlotPath::single("slot_a")));
        assert!(resolved.slots.contains_key(&SlotPath::single("slot_b")));

        // --- Tier 2 (Semantic Read-Write OCC):
        // Agent C changes `abi.stack_align` contract from `U64Ty` -> `BoolTy` (via `replace`),
        // while Agent D adds `uses_align` depending on `ReadDep::Interface(abi.stack_align)` as `U64Ty`!
        db.open_draft("main", "agent-c", "head").expect("draft c");
        db.open_draft("main", "agent-d", "head").expect("draft d");

        // Agent D introduces `uses_align : U64` reading `abi.stack_align` (valid at base!).
        db.commit_delta_on_ref(
            "main",
            "wip/agent-d",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("uses_align"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot("abi.stack_align"),
                            vec![ReadDep::interface(SlotPath::new(["abi", "stack_align"]))],
                        ),
                    },
                )],
                ..Default::default()
            },
            "agent-d",
            "add uses_align",
        )
        .expect("edit d");

        // Agent C replaces `abi.stack_align` to `BoolTy` (disjoint write path vs `uses_align`!).
        // First, let's test Tier 2 PASSING case: Agent E changes `abi.stack_align` value 16 -> 32
        // (same contract, impl changes) while Agent F depends on `ReadDep::Impl(abi.stack_align)`.
        db.open_draft("main", "agent-e", "head").expect("draft e");
        db.open_draft("main", "agent-f", "head").expect("draft f");
        db.commit_delta_on_ref(
            "main",
            "wip/agent-e",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::new(["abi", "stack_align"]),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(32), vec![]),
                        uses_prior: false,
                    },
                )],
                ..Default::default()
            },
            "agent-e",
            "align 32",
        )
        .expect("edit e");
        db.commit_delta_on_ref(
            "main",
            "wip/agent-f",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("reads_align_impl"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot("abi.stack_align"),
                            vec![ReadDep::impl_dep(SlotPath::new(["abi", "stack_align"]))],
                        ),
                    },
                )],
                ..Default::default()
            },
            "agent-f",
            "add reads_align_impl",
        )
        .expect("edit f");

        // Land E (fast-forward), then land F -> Tier 2 detects `abi.stack_align` ImplHash changed,
        // re-checks & re-verifies Hoare VCs for align=32, and lands cleanly!
        assert!(matches!(
            db.land_draft("main", "wip/agent-e", "head", LandPolicy::AutoRebase)
                .unwrap(),
            LandOutcome::FastForward { .. }
        ));
        let land_f = db
            .land_draft("main", "wip/agent-f", "head", LandPolicy::AutoRebase)
            .expect("land f");
        assert!(matches!(land_f, LandOutcome::Tier2Reverified { .. }));

        // Now test Tier 2 CATCHING silent semantic breakage:
        // Replace `slot_a` from `U64Ty` -> `BoolTy` on `head`, while a concurrent draft reads `slot_a` as `U64Ty`!
        db.open_draft("main", "breaker", "head").expect("breaker");
        db.open_draft("main", "victim", "head").expect("victim");
        db.commit_delta_on_ref(
            "main",
            "wip/victim",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("caller_of_a"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::slot("slot_a"),
                            vec![ReadDep::interface(SlotPath::single("slot_a"))],
                        ),
                    },
                )],
                ..Default::default()
            },
            "victim",
            "use slot_a as U64",
        )
        .expect("victim edit");
        db.commit_delta_on_ref(
            "main",
            "wip/breaker",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("slot_a"),
                    ClauseKind::Replace {
                        contract: ObjTerm::BoolTy,
                        body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                    },
                )],
                ..Default::default()
            },
            "breaker",
            "replace slot_a with Bool",
        )
        .expect("breaker edit");
        db.land_draft("main", "wip/breaker", "head", LandPolicy::AutoRebase)
            .expect("land breaker");
        let land_victim = db
            .land_draft("main", "wip/victim", "head", LandPolicy::AutoRebase)
            .expect("land victim");
        assert!(
            matches!(land_victim, LandOutcome::Tier2VerificationFailed { .. }),
            "Tier 2 MUST reject broken semantic merge, got {land_victim:?}"
        );

        // --- Tier 3: True Write-Write Conflict on the same leaf slot (`slot_b`) ---
        db.open_draft("main", "w1", "head").expect("w1");
        db.open_draft("main", "w2", "head").expect("w2");
        db.commit_delta_on_ref(
            "main",
            "wip/w1",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("slot_b"),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(1000), vec![]),
                        uses_prior: false,
                    },
                )],
                ..Default::default()
            },
            "w1",
            "set slot_b = 1000",
        )
        .expect("w1 edit");
        db.commit_delta_on_ref(
            "main",
            "wip/w2",
            SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("slot_b"),
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(ObjTerm::u64_val(2000), vec![]),
                        uses_prior: false,
                    },
                )],
                ..Default::default()
            },
            "w2",
            "set slot_b = 2000",
        )
        .expect("w2 edit");
        db.land_draft("main", "wip/w1", "head", LandPolicy::AutoRebase)
            .expect("land w1");
        let land_w2 = db
            .land_draft("main", "wip/w2", "head", LandPolicy::AutoRebase)
            .expect("land w2");
        assert!(
            matches!(land_w2, LandOutcome::Tier3WriteConflict { .. }),
            "Tier 3 MUST reject overlapping write, got {land_w2:?}"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn bundle_v1_verifies_proofs_by_default_supports_lazy_and_rejects_forged_proofs() {
        let home_src = temp_home("bundle_src");
        let db_src = GlamDb::open(&home_src).expect("open src");
        let (c16, _) = seed_demo_projects(&db_src).expect("seed");

        let (bundle_bytes, exp) = db_src
            .export_bundle("main", "head", &c16, true)
            .expect("export with proofs");
        assert!(exp.witnesses >= 8);

        // 1. Default import (`VerifyEager`): verifies every proof locally -> `VerifiedLocally`!
        let home_eager = temp_home("bundle_eager");
        let db_eager = GlamDb::open(&home_eager).expect("open eager");
        let imp_eager = db_eager
            .import_bundle(&bundle_bytes, None, &ProofImportMode::VerifyEager)
            .expect("eager import");
        assert_eq!(imp_eager.proofs_verified_locally, exp.witnesses);
        assert_eq!(imp_eager.proofs_marked_unverified, 0);
        let st_e = db_eager.cache_stats().unwrap();
        assert_eq!(st_e.proof_certs_verified.entries as usize, exp.witnesses);
        assert_eq!(st_e.proof_certs_unverified.entries, 0);

        // 2. Lazy import (`--lazy-proofs`): explicitly marks `UnverifiedCandidate` (never silently trusted!).
        let home_lazy = temp_home("bundle_lazy");
        let db_lazy = GlamDb::open(&home_lazy).expect("open lazy");
        let imp_lazy = db_lazy
            .import_bundle(&bundle_bytes, None, &ProofImportMode::Lazy)
            .expect("lazy import");
        assert_eq!(imp_lazy.proofs_marked_unverified, exp.witnesses);
        let st_l = db_lazy.cache_stats().unwrap();
        assert_eq!(st_l.proof_certs_unverified.entries as usize, exp.witnesses);
        assert_eq!(st_l.proof_certs_verified.entries, 0);

        // 3. Forged proof witness MUST be rejected by default (`VerifyEager`)!
        let forged_vc = VerificationCondition::new(
            "forged_false_theorem",
            vec![],
            Pred::eq(SymExpr::Const(1), SymExpr::Const(2)),
        );
        let forged_env = pack_witness_envelope(
            &WitnessPayload {
                claimed_goal: forged_vc.goal_hash(),
                vc: forged_vc,
                backend: "forger".into(),
                witness_trace: "trust_me".into(),
            },
            HashAlg::Blake3_256,
        );
        assert_eq!(forged_env.kind, NodeKind::Witness);
        let forged_bundle = encode_bundle(&[forged_env], &[]);
        let err = db_eager
            .import_bundle(&forged_bundle, None, &ProofImportMode::VerifyEager)
            .expect_err("forged proof MUST fail default eager verification");
        assert!(matches!(err, DbError::ProofVerificationFailed { .. }));

        let _ = std::fs::remove_dir_all(&home_src);
        let _ = std::fs::remove_dir_all(&home_eager);
        let _ = std::fs::remove_dir_all(&home_lazy);
    }

    #[test]
    fn concurrent_multi_connection_wal_agents_commute_without_clobber_or_lock_errors() {
        let home = temp_home("wal_concurrent");
        {
            let db = GlamDb::open(&home).expect("init");
            seed_demo_projects(&db).expect("seed");
        }

        // Spawn 6 independent SQLite WAL connections concurrently opening drafts,
        // editing disjoint slots, checking, and landing into `main/head` simultaneously!
        let mut handles = Vec::new();
        for i in 0..6u64 {
            let h = home.clone();
            handles.push(thread::spawn(move || {
                let db = GlamDb::open(&h).expect("worker open wal");
                let draft = format!("worker-{i}");
                db.open_draft("main", &draft, "head").expect("open draft");
                db.commit_delta_on_ref(
                    "main",
                    &format!("wip/{draft}"),
                    SpecDelta {
                        clauses: vec![SlotClause::new(
                            SlotPath::single(format!("par_slot_{i}")),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(i * 10), vec![]),
                            },
                        )],
                        ..Default::default()
                    },
                    &draft,
                    &format!("parallel add par_slot_{i}"),
                )
                .expect("commit draft");
                db.land_draft(
                    "main",
                    &format!("wip/{draft}"),
                    "head",
                    LandPolicy::AutoRebase,
                )
                .expect("land draft")
            }));
        }

        // Concurrent reader simulating `glam serve` querying WAL while writers land!
        let reader_home = home.clone();
        let reader = thread::spawn(move || {
            let db = GlamDb::open(&reader_home).expect("reader open wal");
            for _ in 0..10 {
                let _ = db.list_refs(Some("main")).expect("wal read refs");
                let _ = db.cache_stats().expect("wal read cache stats");
                thread::sleep(Duration::from_millis(2));
            }
        });

        for h in handles {
            let outcome = h.join().expect("worker join");
            assert!(
                matches!(
                    outcome,
                    LandOutcome::FastForward { .. } | LandOutcome::Tier1Commuted { .. }
                ),
                "every disjoint worker must land cleanly via FastForward or Tier1: {outcome:?}"
            );
        }
        reader.join().expect("reader join");

        // Verify ALL 6 workers' slots landed on `main/head` with ZERO lost updates!
        let db = GlamDb::open(&home).expect("final check");
        let head = db.get_ref("main", "head").unwrap().unwrap().commit_hash;
        let resolved = db.resolve_commit(&head).expect("resolve final");
        for i in 0..6u64 {
            assert!(
                resolved
                    .slots
                    .contains_key(&SlotPath::single(format!("par_slot_{i}"))),
                "missing par_slot_{i} — lost update!"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn phase1_term_codec_roundtrips_all_new_variants() {
        use glam_hash::{WireReader, WireWriter};
        use glam_kernel::{BuiltinId, IntKind, PrimOp, Usage};

        let samples = vec![
            ObjTerm::IntTy(IntKind::I16),
            ObjTerm::IntVal(IntKind::U32, 0xdead_beef),
            ObjTerm::BytesTy,
            ObjTerm::BytesVal(vec![1, 2, 3, 255]),
            ObjTerm::prim(
                PrimOp::IntCast {
                    from: IntKind::U64,
                    to: IntKind::U8,
                },
                vec![ObjTerm::u64_val(42)],
            ),
            ObjTerm::prim(
                PrimOp::BytesPushLe(IntKind::U32),
                vec![ObjTerm::BytesVal(vec![0]), ObjTerm::u32_val(0x1122_3344)],
            ),
            ObjTerm::RecordTy(vec![
                ("a".into(), ObjTerm::u8_ty()),
                ("b".into(), ObjTerm::BoolTy),
            ]),
            ObjTerm::RecordVal(vec![
                ("a".into(), ObjTerm::u8_val(7)),
                ("b".into(), ObjTerm::BoolVal(true)),
            ]),
            ObjTerm::proj(ObjTerm::Var(0), "a"),
            ObjTerm::array_ty(ObjTerm::u64_val(16), ObjTerm::u32_ty()),
            ObjTerm::lazy_ty(ObjTerm::BytesTy),
            ObjTerm::lazy_val(ObjTerm::BytesVal(vec![9])),
            ObjTerm::force(ObjTerm::Var(0)),
            ObjTerm::is_flat(ObjTerm::u32_ty()),
            ObjTerm::flat_proof(ObjTerm::u32_ty()),
            ObjTerm::DataTy {
                data: SchemaRef::single("List"),
                args: vec![ObjTerm::u64_ty()],
            },
            ObjTerm::Ctor {
                data: SchemaRef::single("List"),
                ctor: ObjCtorRef::ByIdx(1),
                type_args: vec![ObjTerm::u64_ty()],
                fields: vec![ObjTerm::u64_val(5), ObjTerm::Var(0)],
            },
            ObjTerm::Ctor {
                data: SchemaRef::single("List"),
                ctor: ObjCtorRef::ByName("Cons".into()),
                type_args: vec![ObjTerm::Infer],
                fields: vec![ObjTerm::u64_val(5), ObjTerm::Var(0)],
            },
            ObjTerm::Match {
                scrutinee: Box::new(ObjTerm::Var(0)),
                motive_arity: 0,
                ret_ty: Box::new(ObjTerm::u64_ty()),
                arms: vec![ObjMatchArm {
                    ctor_idx: 0,
                    field_count: 0,
                    body: ObjTerm::u64_val(0),
                }],
            },
            ObjTerm::Match {
                scrutinee: Box::new(ObjTerm::Var(0)),
                motive_arity: 2,
                ret_ty: Box::new(ObjTerm::u64_ty()),
                arms: vec![],
            },
            ObjTerm::MatchData {
                data: SchemaRef::single("List"),
                scrutinee: Box::new(ObjTerm::Var(0)),
                motive_arity: 0,
                ret_ty: Box::new(ObjTerm::u64_ty()),
                arms: vec![ObjNamedMatchArm {
                    ctor_name: "Nil".into(),
                    binders: vec![],
                    body: ObjTerm::u64_val(0),
                }],
            },
            ObjTerm::MatchData {
                data: SchemaRef::single("Expr"),
                scrutinee: Box::new(ObjTerm::Var(0)),
                motive_arity: 2,
                ret_ty: Box::new(ObjTerm::u64_ty()),
                arms: vec![],
            },
            ObjTerm::Rec {
                mult: Usage::Many,
                index_params: vec![],
                arg_ty: Box::new(ObjTerm::u64_ty()),
                ret_ty: Box::new(ObjTerm::u64_ty()),
                body: Box::new(ObjTerm::Var(0)),
            },
            ObjTerm::Rec {
                mult: Usage::Many,
                index_params: vec![(Usage::Zero, ObjTerm::BoolTy)],
                arg_ty: Box::new(ObjTerm::u64_ty()),
                ret_ty: Box::new(ObjTerm::u64_ty()),
                body: Box::new(ObjTerm::Var(0)),
            },
            ObjTerm::borrow_ty(ObjTerm::u64_ty()),
            ObjTerm::borrow(ObjTerm::Var(0), ObjTerm::Var(0), ObjTerm::Var(0)),
            ObjTerm::try_alt(ObjTerm::Var(0), ObjTerm::Var(1)),
            ObjTerm::Slot(SlotRef::prior_at(1, SlotPath::single("x"))),
            ObjTerm::builtin(BuiltinId::ArrayGet),
            ObjTerm::Infer,
            ObjTerm::Auto {
                callee: Box::new(ObjTerm::slot("f")),
                args: vec![ObjTerm::u64_val(1)],
            },
            ObjTerm::NewStruct {
                schema: SchemaRef::single("Pt"),
                fields: vec![("x".into(), ObjTerm::u64_val(1))],
            },
            ObjTerm::WithStruct {
                schema: SchemaRef::single("Pt"),
                base: Box::new(ObjTerm::Var(0)),
                updates: vec![("x".into(), ObjTerm::u64_val(2))],
            },
            ObjTerm::UsingPi {
                trait_ref: SchemaRef::single("Monoid"),
                fn_mode: glam_kernel::ResourceMode::UNRESTRICTED,
                body_ty: Box::new(ObjTerm::u64_ty()),
                guard_id: None,
            },
            ObjTerm::UsingLam {
                trait_ref: SchemaRef::single("Monoid"),
                body: Box::new(ObjTerm::u64_val(0)),
                guard_id: None,
            },
            ObjTerm::Bundle {
                trait_ref: SchemaRef::single("Monoid"),
                inst_ref: SchemaRef::single("Add"),
                guard_id: None,
                trait_guard_id: None,
            },
            ObjTerm::BundleVar {
                trait_ref: SchemaRef::single("Monoid"),
                var_idx: 0,
                guard_id: None,
            },
        ];

        for term in samples {
            let mut w = WireWriter::new();
            codec::write_term(&mut w, &term);
            let bytes = w.into_bytes();
            let mut r = WireReader::new(&bytes);
            let decoded = codec::read_term(&mut r).expect("decode");
            assert!(r.is_eof());
            assert_eq!(decoded, term);
            if let Ok(kterm) = glam_obj::obj_term_to_kernel(&decoded, &SlotPath::single("t")) {
                assert!(!format_term_brief(&kterm).is_empty());
            }
        }
    }

    #[test]
    fn pure_sexpr_object_declares_meta_proofs_tactics_mutants_and_extracts_sidecar_pcc() {
        let home = temp_home("meta_specs");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");
        db.create_project("x86demo", None).expect("create project");

        let tx = glam_obj::parse_tx_sexpr(
            r#"
            (:tx (:into x86demo/head)
                (:author "agent-2")
                (:message "author pure-glam x86 probe with META.proof and META.mutant")
              (:introduce abi.stack_align : :U64 = 16)
              (:introduce code.bytes : :Bytes = #x"b83c000000bf2a0000000f05")
              (:introduce code.META.proof.hoare : :Str =
                (:str.concat
                  "(hoare-prog \"x86_exit42\" (align "
                  (:str.from-u64 abi.stack_align)
                  ") (ops (addi rsp rsp -16) (sd rbp rsp 0) (assert-aligned rsp 16) (mov64 rax 60) (mov64 rdi 42) (ld rbp rsp 0) (addi rsp rsp 16)) (post (= cur.rsp init.rsp) (= cur.rbp init.rbp) (= cur.rax 60) (= cur.rdi 42)))"))
              (:introduce code.META.tactic.hoare : :Str = "symbolic-bv64-x86")
              (:introduce code.META.mutant.bad_align : :Str = "(:override abi.stack_align = 12)")
              (:introduce code.META.mutant.wrong_type : :Str = "(:override abi.stack_align = :true)")
              (:introduce asm.result : :Dir =
                (:dir_insert_blob :dir_empty "exit42.bin" code.bytes)))
            "#,
        )
        .expect("parse tx");

        let commit = db
            .commit_delta_on_ref("x86demo", "head", tx.delta, "agent-2", "author x86demo")
            .expect("commit tx");

        let (vrep, wits, align) = db.verify_commit_hoare(&commit, "x86demo").expect("verify");
        assert_eq!(align, 16);
        assert!(vrep.certificates.len() >= 5);
        assert!(wits.len() >= 5);
        assert!(
            vrep.certificates
                .iter()
                .any(|c| c.witness_trace.contains("symbolic-bv64-x86")),
            "tactic guidance should appear in certificate trace"
        );

        // Law mutation runs BOTH declarative `META.mutant.*` slots (one killed by VC, one by QTT)!
        let mrep = db
            .mutate_commit_laws(&commit, "x86demo", Duration::from_millis(2000))
            .expect("mutate");
        assert!(
            mrep.all_caught(),
            "all declarative mutants must be killed: {mrep:?}"
        );
        assert_eq!(mrep.killed, 2);

        // Pure extraction writes `exit42.bin` + sidecar `proofs/obligations.{cert,smt2}`!
        let out_dir = home.join("out");
        let (_, files) = db
            .extract_pure_artifacts(&commit, "x86demo", &out_dir)
            .expect("extract");
        assert_eq!(files.len(), 3);
        assert!(out_dir.join("exit42.bin").exists());
        assert!(out_dir.join("proofs/obligations.cert").exists());
        assert!(out_dir.join("proofs/obligations.smt2").exists());

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn scoped_law_mutants_keep_local_cache_across_unrelated_edits_and_reject_accidental_kills() {
        let home = temp_home("scoped_mutants");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");
        db.create_project("scoped", None).expect("create project");

        // Author an object with:
        // - `x = 16`, `p_x.META.proof.ok` proving `x == 16`
        // - an unrelated module `other.v = 100` + `other.META.proof.ok`
        // - 3 well-targeted mutants: `expect-vc`, `expect-qtt`, and `AutoScoped`
        let init_tx = glam_obj::parse_tx_sexpr(
            r#"
            (:tx (:into scoped/head) (:author "test") (:message "init scoped mutant suite")
              (:introduce x : :U64 = 16)
              (:introduce p_x.META.proof.ok : :Str =
                (:str.concat "(vc \"x_eq_16\" (goal (= " (:str.from-u64 x) " 16)))"))
              (:introduce other.v : :U64 = 100)
              (:introduce other.META.proof.ok : :Str =
                (:str.concat "(vc \"other_eq_100\" (goal (= " (:str.from-u64 other.v) " 100)))"))
              (:introduce p_x.META.mutant.exact_vc : :Str =
                "(:mutant (:expect-vc p_x.META.proof.ok \"x_eq_16\") (:override x = 99))")
              (:introduce p_x.META.mutant.exact_qtt : :Str =
                "(:mutant (:expect-qtt) (:override x = :true))")
              (:introduce p_x.META.mutant.auto_cone : :Str =
                "(:override x = 0)"))
            "#,
        )
        .expect("parse init tx");
        let c1 = db
            .commit_delta_on_ref("scoped", "head", init_tx.delta, "test", "init")
            .expect("commit c1");

        // Cold run: all 3 mutants execute and are killed!
        let r1 = db
            .mutate_commit_laws(&c1, "scoped", Duration::from_millis(500))
            .expect("mutate c1");
        assert!(r1.all_caught(), "all 3 mutants must be killed: {r1:?}");
        assert_eq!(r1.killed, 3);
        assert_eq!(r1.cached, 0);

        // Edit COMPLETELY UNRELATED slot `other.v` (changes whole-object `root_sh`!)
        let unrelated_tx = glam_obj::parse_tx_sexpr(
            r#"
            (:tx (:override other.v = 200)
                (:override other.META.proof.ok =
                  (:str.concat "(vc \"other_eq_200\" (goal (= " (:str.from-u64 other.v) " 200)))")))
            "#,
        )
        .expect("parse unrelated tx");
        let c2 = db
            .commit_delta_on_ref(
                "scoped",
                "head",
                unrelated_tx.delta,
                "test",
                "edit unrelated",
            )
            .expect("commit c2");
        assert_ne!(c1, c2);

        // Localized mutant cache keys MUST hit 100% (3/3 cached, ZERO re-execution!) despite new `root_sh`!
        let r2 = db
            .mutate_commit_laws(&c2, "scoped", Duration::from_millis(500))
            .expect("mutate c2");
        assert!(r2.all_caught());
        assert_eq!(
            r2.cached, 3,
            "unrelated edit MUST NOT bust unaffected mutant cache keys: {r2:?}"
        );

        // Accidental kill protection:
        // 1. Mutant claims `(expect-vc p_x.META.proof.ok "x_eq_16")` but actually triggers a QTT type error!
        // 2. Mutant claims `(expect-vc p_x.META.proof.ok "wrong_vc_name")` while only `x_eq_16` fails!
        // BOTH must be flagged as `Survived` rather than falsely claiming the intended law was tested!
        let bad_mutants_tx = glam_obj::parse_tx_sexpr(
            r#"
            (:tx
              (:introduce p_x.META.mutant.accidental_qtt : :Str =
                "(:mutant (:expect-vc p_x.META.proof.ok \"x_eq_16\") (:override x = :true))")
              (:introduce p_x.META.mutant.wrong_vc_name : :Str =
                "(:mutant (:expect-vc p_x.META.proof.ok \"nonexistent_vc\") (:override x = 99))"))
            "#,
        )
        .expect("parse bad mutants");
        let c3 = db
            .commit_delta_on_ref(
                "scoped",
                "head",
                bad_mutants_tx.delta,
                "test",
                "add bad mutants",
            )
            .expect("commit c3");
        let r3 = db
            .mutate_commit_laws(&c3, "scoped", Duration::from_millis(500))
            .expect("mutate c3");
        assert!(!r3.all_caught());
        assert_eq!(r3.killed, 3);
        assert_eq!(r3.cached, 3, "the 3 original mutants STILL hit cache!");
        assert_eq!(
            r3.survived, 2,
            "both accidental-QTT and wrong-VC mutants MUST be flagged as survived: {r3:?}"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn unified_spechash_equals_cas_envelope_hash_with_zero_parse_storage() {
        let home = temp_home("unified_spechash");
        let db = GlamDb::open(&home).expect("open");

        let parent = glam_obj::SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("base_val"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(10), vec![]),
            },
        ));
        let parent_cas = db.put_single_spec(&parent).expect("put parent");
        assert_eq!(parent.spec_hash().as_content_hash(), &parent_cas);

        let child = glam_obj::SpecNode::new()
            .with_parent(glam_obj::ParentEdge::static_parent(parent.spec_hash()))
            .with_clause(SlotClause::new(
                SlotPath::single("derived"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(
                        ObjTerm::slot("base_val"),
                        vec![ReadDep::interface(SlotPath::single("base_val"))],
                    ),
                },
            ));
        let child_cas = db.put_single_spec(&child).expect("put child");
        assert_eq!(child.spec_hash().as_content_hash(), &child_cas);

        // `SpecHash` directly addresses the `CasEnvelope` in `durable.sqlite` with no `spec_map`!
        let env = db
            .get_envelope(child.spec_hash().as_content_hash())
            .expect("get env")
            .expect("present");
        assert_eq!(env.kind, NodeKind::Spec);
        assert_eq!(env.refs, vec![parent_cas.clone()]);
        assert_eq!(
            db.resolve_cas_to_spec(child.spec_hash().as_content_hash())
                .expect("resolve"),
            (child_cas.clone(), None)
        );

        // Zero-parse bundle roundtrip into a fresh DB preserves identical SpecHash == ContentHash!
        let commit = db
            .put_commit(&CommitNode {
                parents: vec![],
                root_spec: child_cas.clone(),
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![],
                witnesses: vec![],
                change_id: None,
                author: "test".into(),
                message: "unified spechash test".into(),
                timestamp_s: now_unix_s(),
            })
            .expect("commit");
        let (bundle, _) = db
            .export_bundle("main", "head", &commit, false)
            .expect("export");

        let home2 = temp_home("unified_spechash_dest");
        let db2 = GlamDb::open(&home2).expect("open dest");
        db2.import_bundle(&bundle, None, &ProofImportMode::VerifyEager)
            .expect("zero-parse import");
        let (mut store2, root_sh2) = db2.hydrate_spec_store(&child_cas).expect("hydrate");
        assert_eq!(root_sh2, child.spec_hash());
        let resolved2 = glam_obj::resolve_object(&mut store2, root_sh2).expect("resolve");
        assert_eq!(
            eval_u64_slot(&resolved2, &SlotPath::single("derived")),
            Some(10)
        );

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&home2);
    }

    #[test]
    fn audit_v2_proof_trust_boundary_qtt_on_verify_and_atomic_import() {
        use glam_hash::{CasEnvelope, HashAlg, NodeKind};
        use glam_obj::{SpecNode, SpecStore};
        use glam_verify::{Pred, SymExpr, VerificationCondition};

        let home = temp_home("audit_v2_trust");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");

        // AUD-020a: Forged `--trust-proofs` witness MUST NOT be laundered into `VerifiedLocally`
        let bogus_vc = VerificationCondition::new(
            "forged_goal",
            vec![],
            Pred::eq(SymExpr::Const(1), SymExpr::Const(2)),
        );
        let bogus_gh = bogus_vc.goal_hash();
        let forged_wit = codec::pack_witness_envelope(
            &codec::WitnessPayload {
                claimed_goal: bogus_gh,
                backend: "glam-sym-bv64-v1".into(),
                witness_trace: "forged".into(),
                vc: bogus_vc.clone(),
            },
            HashAlg::Blake3_256,
        );
        let bundle_forged = bundle::encode_bundle(std::slice::from_ref(&forged_wit), &[]);
        db.import_bundle(
            &bundle_forged,
            None,
            &ProofImportMode::TrustExternal("untrusted-peer".into()),
        )
        .expect("trust-external import");
        // Verify a spec containing the identical bogus VC
        let tx = glam_obj::parse_tx_sexpr(
            r#"(:tx (:introduce p.META.proof.bad : :Str = "(vc \"forged_goal\" (goal (= 1 2)))"))"#,
        )
        .unwrap();
        let mut sstore = SpecStore::new();
        let sh = sstore.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let spec_cas = db.put_spec_tree(&sstore, sh).unwrap();
        let _ = db.verify_spec_hoare(&spec_cas, "testproj");
        let stored = db
            .backend()
            .get_proof_cert(bogus_gh)
            .unwrap()
            .expect("cert present");
        assert_eq!(
            stored.status,
            VerificationStatus::TrustedExternally,
            "AUD-020a: TrustedExternally cert must NEVER be laundered to VerifiedLocally"
        );
        assert_eq!(stored.trust_source.as_deref(), Some("untrusted-peer"));

        // AUD-020b: Untrusted import MUST NOT overwrite an existing VerifiedLocally witness_trace
        let valid_vc = VerificationCondition::new(
            "real_ok",
            vec![],
            Pred::eq(SymExpr::Const(7), SymExpr::Const(7)),
        );
        let valid_gh = valid_vc.goal_hash();
        db.backend()
            .put_proof_cert(&StoredProofCert {
                goal_hash: valid_gh,
                checker_ver: CHECKER_VERSION.into(),
                status: VerificationStatus::VerifiedLocally,
                trust_source: None,
                backend: "glam-lrat-v1".into(),
                witness_trace: "ORIGINAL_VALID_TRACE".into(),
                project: "main".into(),
            })
            .unwrap();
        let hostile_wit = codec::pack_witness_envelope(
            &codec::WitnessPayload {
                claimed_goal: valid_gh,
                backend: "hostile-backend".into(),
                witness_trace: "CORRUPTED_TRACE".into(),
                vc: valid_vc,
            },
            HashAlg::Blake3_256,
        );
        let bundle_hostile = bundle::encode_bundle(&[hostile_wit], &[]);
        db.import_bundle(&bundle_hostile, None, &ProofImportMode::Lazy)
            .unwrap();
        let after = db
            .backend()
            .get_proof_cert(valid_gh)
            .unwrap()
            .expect("cert");
        assert_eq!(after.status, VerificationStatus::VerifiedLocally);
        assert_eq!(
            after.witness_trace, "ORIGINAL_VALID_TRACE",
            "AUD-020b: untrusted import must NOT overwrite VerifiedLocally witness_trace"
        );

        // AUD-020c: Stale checker_ver must NOT be loaded by load_verified_proof_certs
        let stale_vc = VerificationCondition::new(
            "stale_ver",
            vec![],
            Pred::eq(SymExpr::Const(3), SymExpr::Const(4)),
        );
        let stale_gh = stale_vc.goal_hash();
        db.backend()
            .put_proof_cert(&StoredProofCert {
                goal_hash: stale_gh,
                checker_ver: "glam-verify-v0.0.1-OBSOLETE".into(),
                status: VerificationStatus::VerifiedLocally,
                trust_source: None,
                backend: "glam-sym-bv64-v1".into(),
                witness_trace: "old".into(),
                project: "main".into(),
            })
            .unwrap();
        let loaded = db.backend().load_verified_proof_certs().unwrap();
        assert!(
            !loaded.iter().any(|c| c.goal_hash == stale_gh),
            "AUD-020c: outdated checker_ver cert must NOT be loaded as verified"
        );

        // AUD-071: verify_spec_hoare MUST run QTT check_object before discharging Eq/Prop proof slots
        let bad_qtt_tx =
            glam_obj::parse_tx_sexpr("(:tx (:introduce bad.META.proof.eq : (:Eq :U64 1 2) = 42))")
                .unwrap();
        let mut sstore2 = SpecStore::new();
        let sh2 = sstore2.insert(SpecNode {
            parents: bad_qtt_tx.delta.add_parents,
            clauses: bad_qtt_tx.delta.clauses,
        });
        let bad_qtt_cas = db.put_spec_tree(&sstore2, sh2).unwrap();
        assert!(
            db.verify_spec_hoare(&bad_qtt_cas, "testproj").is_err(),
            "AUD-071: verify_spec_hoare must reject ill-typed Eq META.proof.* slot"
        );

        // AUD-073a: VerifyEager bundle import with forged witness must be atomic (zero persisted envelopes)
        let home_atomic = temp_home("audit_v2_atomic");
        let db_atomic = GlamDb::open(&home_atomic).expect("open atomic");
        let forged_hash = forged_wit.content_hash();
        let dummy_env = CasEnvelope::new(
            NodeKind::Artifact,
            HashAlg::Blake3_256,
            vec![],
            b"companion".to_vec(),
        );
        let dummy_hash = dummy_env.content_hash();
        let atomic_bundle = bundle::encode_bundle(&[dummy_env, forged_wit], &[]);
        assert!(
            db_atomic
                .import_bundle(&atomic_bundle, None, &ProofImportMode::VerifyEager)
                .is_err(),
            "AUD-073a: VerifyEager import of forged witness must fail"
        );
        assert!(
            !db_atomic.backend().has_envelope(&forged_hash).unwrap(),
            "AUD-073a: rejected forged witness envelope must NOT remain persisted in durable.sqlite"
        );
        assert!(
            !db_atomic.backend().has_envelope(&dummy_hash).unwrap(),
            "AUD-073a: failed bundle import must NOT partially persist preceding envelopes"
        );

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&home_atomic);
    }

    #[test]
    fn audit_o1_wire_pred_depth_and_iterative_dag_traversal() {
        use glam_hash::{CasEnvelope, HashAlg, NodeKind, WireWriter};
        use glam_obj::{
            ClauseKind, ParentEdge, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
        };

        // AUD-037b: 600-deep nested Pred::Not witness envelope must return MaxDepthExceeded (no stack overflow)
        let mut w = WireWriter::new();
        w.write_str("deep_pred").write_u32(0); // name, 0 assumptions
        for _ in 0..600 {
            w.write_u8(10); // Pred::Not
        }
        w.write_u8(0); // Pred::True
        w.write_raw(&[0u8; 32]); // claimed_goal
        w.write_str("b").write_str("t");
        let deep_wit = CasEnvelope::new(
            NodeKind::Witness,
            HashAlg::Blake3_256,
            vec![],
            w.into_bytes(),
        );
        assert!(
            matches!(
                codec::unpack_witness_envelope(&deep_wit),
                Err(DbError::Hash(glam_hash::HashError::MaxDepthExceeded(_)))
            ),
            "AUD-037b: deeply nested Pred wire payload must fail cleanly with MaxDepthExceeded"
        );

        // AUD-037c: 1500-deep spec DAG chain must traverse iteratively without stack overflow
        let home = temp_home("audit_o1_deep_dag");
        let db = GlamDb::open(&home).expect("open");
        let mut store = SpecStore::new();
        let mut cur = store.insert(SpecNode::new().with_clause(SlotClause::new(
            SlotPath::single("s0"),
            ClauseKind::Introduce {
                contract: ObjTerm::u64_ty(),
                body: SlotBody::term(ObjTerm::u64_val(0), vec![]),
            },
        )));
        for i in 1..=1500usize {
            cur = store.insert(
                SpecNode::new()
                    .with_parent(ParentEdge::static_parent(cur))
                    .with_clause(SlotClause::new(
                        SlotPath::single(format!("s{i}")),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(i as u64), vec![]),
                        },
                    )),
            );
        }
        let root_cas = db
            .put_spec_tree(&store, cur)
            .expect("iterative put_spec_tree");
        let (hydrated, _) = db.hydrate_spec_store(&root_cas).expect("iterative hydrate");
        assert!(hydrated.len() == 1501);
        let topo = db
            .collect_closure_topo(std::slice::from_ref(&root_cas), false)
            .expect("iterative collect_closure_topo");
        assert_eq!(topo.len(), 1501);
        assert_eq!(topo.last().unwrap().content_hash(), root_cas);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_d1_bundle_refs_occ_utf8_discovery_and_demo_guards() {
        use glam_hash::{CasEnvelope, HashAlg, NodeKind};
        use glam_kernel::{PrimOp, Term};
        use glam_obj::{ClauseKind, ReadDep, SlotBody, SlotClause, SlotPath, SpecDelta, SpecNode};

        // AUD-076a: format_term_brief MUST NOT panic on multi-byte UTF-8 straddling byte 64.
        let utf8_str = format!("a{}", "é".repeat(40)); // byte 64 is inside 'é' (1 + 2*31 = 63, byte 64 = continuation)
        let brief = format_term_brief(&Term::StrVal(utf8_str));
        assert!(!brief.is_empty());

        // AUD-074a/b/c: import_bundle ref_hints validation + --as binding on empty ref_hints.
        let home_src = temp_home("audit_d1_src");
        let db_src = GlamDb::open(&home_src).expect("open src");
        db_src.init_defaults().expect("init src");
        let main_c = db_src.get_ref("main", "head").unwrap().unwrap().commit_hash;

        // Build bundle with malicious `("user", "head", main_c)` hint.
        let envs = db_src
            .collect_closure_topo(std::slice::from_ref(&main_c), false)
            .unwrap();
        let evil_user_bundle =
            encode_bundle(&envs, &[("user".into(), "head".into(), main_c.clone())]);

        let home_dst = temp_home("audit_d1_dst");
        let db_dst = GlamDb::open(&home_dst).expect("open dst");
        db_dst.init_defaults().expect("init dst");
        let orig_user_head = db_dst.get_ref("user", "head").unwrap().unwrap().commit_hash;
        assert!(
            db_dst
                .import_bundle(&evil_user_bundle, None, &ProofImportMode::VerifyEager)
                .is_err(),
            "AUD-074a: untrusted bundle MUST NOT overwrite protected user/head"
        );
        assert_eq!(
            db_dst.get_ref("user", "head").unwrap().unwrap().commit_hash,
            orig_user_head
        );

        // Dangling ref hint (non-existent commit hash) MUST fail.
        let bogus_hash =
            CasEnvelope::new(NodeKind::Commit, HashAlg::Blake3_256, vec![], vec![9, 9])
                .content_hash();
        let dangling_bundle = encode_bundle(&envs, &[("evil".into(), "head".into(), bogus_hash)]);
        assert!(
            db_dst
                .import_bundle(&dangling_bundle, None, &ProofImportMode::VerifyEager)
                .is_err(),
            "AUD-074b: dangling ref hint in bundle MUST be rejected"
        );

        // Empty ref_hints + explicit `--as mirror/head` MUST bind `mirror/head`!
        let hintless_bundle = encode_bundle(&envs, &[]);
        db_dst
            .import_bundle(
                &hintless_bundle,
                Some(("mirror", "head")),
                &ProofImportMode::VerifyEager,
            )
            .expect("hintless --as import");
        let mirror_ref = db_dst
            .get_ref("mirror", "head")
            .unwrap()
            .expect("AUD-074c: --as on hintless commit bundle MUST create mirror/head");
        assert_eq!(mirror_ref.commit_hash, main_c);
        // AUD-081b: discovery_index updated on import!
        assert!(
            !db_dst
                .search_discovery("META.doc.summary", Some("mirror"))
                .unwrap()
                .is_empty(),
            "AUD-081b: import_bundle must populate discovery_index for bound refs"
        );

        // AUD-075a: Symmetric W(draft) ∩ R(target) OCC check + generalized Tier 2 Hoare re-verify!
        let home_occ = temp_home("audit_d1_occ");
        let db_occ = GlamDb::open(&home_occ).expect("open occ");
        db_occ.init_defaults().expect("init occ");
        db_occ
            .commit_delta_on_ref(
                "main",
                "head",
                SpecDelta {
                    clauses: vec![
                        SlotClause::new(
                            SlotPath::single("x"),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                            },
                        ),
                        SlotClause::new(
                            SlotPath::new(["sub", "a"]),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(10), vec![]),
                            },
                        ),
                    ],
                    ..Default::default()
                },
                "base",
                "init x and sub.a",
            )
            .expect("base commit");

        // Open two concurrent drafts from base:
        // - `target_proof` adds `META.proof.x_is_one` proving `(= x 1)` (reads x!)
        // - `draft_mut_x` overrides `x = 2` (writes x, reads NOTHING!)
        db_occ.open_draft("main", "target_proof", "head").unwrap();
        db_occ.open_draft("main", "draft_mut_x", "head").unwrap();
        let proof_expr = ObjTerm::prim(
            PrimOp::StrConcat,
            vec![
                ObjTerm::StrVal("(vc x_is_one () (= ".into()),
                ObjTerm::prim(
                    PrimOp::StrConcat,
                    vec![
                        ObjTerm::prim(PrimOp::StrFromU64, vec![ObjTerm::slot("x")]),
                        ObjTerm::StrVal(" 1))".into()),
                    ],
                ),
            ],
        );
        db_occ
            .commit_delta_on_ref(
                "main",
                "wip/target_proof",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::new(["META", "proof", "x_is_one"]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::StrTy,
                            body: SlotBody::term(
                                proof_expr,
                                vec![ReadDep::impl_dep(SlotPath::single("x"))],
                            ),
                        },
                    )],
                    ..Default::default()
                },
                "agent-t",
                "add proof x == 1",
            )
            .expect("proof commit");
        db_occ
            .commit_delta_on_ref(
                "main",
                "wip/draft_mut_x",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("x"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                            uses_prior: false,
                        },
                    )],
                    ..Default::default()
                },
                "agent-d",
                "set x = 2",
            )
            .expect("mut x commit");

        // Target lands proof first (FastForward).
        assert!(matches!(
            db_occ
                .land_draft("main", "wip/target_proof", "head", LandPolicy::AutoRebase)
                .unwrap(),
            LandOutcome::FastForward { .. }
        ));
        // AUD-081b: discovery_index updated on FastForward!
        assert!(
            !db_occ
                .search_discovery("x_is_one", Some("main"))
                .unwrap()
                .is_empty(),
            "AUD-081b: FastForward land_draft must refresh discovery_index"
        );
        // Draft mutating `x = 2` MUST NOT Tier-1 commute; MUST fail generalized Tier 2 Hoare re-verify!
        let outcome = db_occ
            .land_draft("main", "wip/draft_mut_x", "head", LandPolicy::AutoRebase)
            .unwrap();
        assert!(
            matches!(outcome, LandOutcome::Tier2VerificationFailed { .. }),
            "AUD-075a: W(draft) ∩ R(target) must trigger Tier 2 Hoare re-verification and reject broken proof, got {outcome:?}"
        );

        // AUD-075b: RemoveTree vs descendant write MUST be Tier3WriteConflict!
        db_occ.open_draft("main", "rm_tree", "head").unwrap();
        db_occ.open_draft("main", "edit_child", "head").unwrap();
        db_occ
            .commit_delta_on_ref(
                "main",
                "wip/rm_tree",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("sub"),
                        ClauseKind::RemoveTree,
                    )],
                    ..Default::default()
                },
                "rm",
                "remove sub tree",
            )
            .unwrap();
        db_occ
            .commit_delta_on_ref(
                "main",
                "wip/edit_child",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::new(["sub", "a"]),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(ObjTerm::u64_val(99), vec![]),
                            uses_prior: false,
                        },
                    )],
                    ..Default::default()
                },
                "edit",
                "override sub.a",
            )
            .unwrap();
        assert!(matches!(
            db_occ
                .land_draft("main", "wip/rm_tree", "head", LandPolicy::AutoRebase)
                .unwrap(),
            LandOutcome::FastForward { .. }
        ));
        let rm_conflict = db_occ
            .land_draft("main", "wip/edit_child", "head", LandPolicy::AutoRebase)
            .unwrap();
        assert!(
            matches!(rm_conflict, LandOutcome::Tier3WriteConflict { .. }),
            "AUD-075b: RemoveTree vs descendant edit must report Tier3WriteConflict, got {rm_conflict:?}"
        );

        // AUD-081a: Non-Str META.mutant.* slot MUST error instead of silently skipping!
        let bad_mut_c = db_occ
            .commit_delta_on_ref(
                "main",
                "head",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::new(["META", "mutant", "bad_type"]),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(ObjTerm::u64_val(7), vec![]),
                        },
                    )],
                    ..Default::default()
                },
                "test",
                "non-string mutant slot",
            )
            .unwrap();
        assert!(
            db_occ
                .mutate_commit_laws(&bad_mut_c, "main", Duration::from_secs(1))
                .is_err(),
            "AUD-081a: non-Str META.mutant.* slot must fail explicitly rather than silently skipping"
        );

        // AUD-082a: seed_demo_projects MUST NOT clobber a non-empty user project on `main/head`!
        assert!(
            seed_demo_projects(&db_occ).is_err(),
            "AUD-082a: seed_demo_projects must refuse to overwrite non-empty user main/head"
        );

        // AUD-081c: check_spec MUST NOT increment `typecheck_facts.hits` on unrelated projects' facts!
        let home_hits = temp_home("audit_d1_hits");
        let db_hits = GlamDb::open(&home_hits).expect("open hits");
        db_hits.init_defaults().unwrap();
        let proj_a_c = db_hits.create_project("proj_a", None).unwrap();
        let proj_b_c = db_hits.create_project("proj_b", None).unwrap();
        db_hits
            .check_commit(&proj_a_c, "proj_a", Some("head"))
            .unwrap();
        db_hits
            .check_commit(&proj_b_c, "proj_b", Some("head"))
            .unwrap();
        let hits_before = db_hits.cache_stats().unwrap().typecheck_facts.hits;
        // Re-check ONLY proj_b (1 slot): total hits should increase by 1 (not by ALL facts in DB!).
        db_hits
            .check_commit(&proj_b_c, "proj_b", Some("head"))
            .unwrap();
        let hits_after = db_hits.cache_stats().unwrap().typecheck_facts.hits;
        assert_eq!(
            hits_after - hits_before,
            1,
            "AUD-081c: checking a 1-slot project must record 1 hit, not O(total_db_facts)={}",
            hits_after - hits_before
        );

        // AUD-081d: Transitive 2-hop blast_radius in compute_local_mutant_law_hash:
        // a -> b -> c; mutating `a` breaks `c` via `b`. Editing `c` must invalidate mutant cache!
        let home_2hop = temp_home("audit_d1_2hop");
        let db_2hop = GlamDb::open(&home_2hop).expect("open 2hop");
        db_2hop.init_defaults().unwrap();
        let c_base = db_2hop
            .commit_delta_on_ref(
                "main",
                "head",
                SpecDelta {
                    clauses: vec![
                        SlotClause::new(
                            SlotPath::single("a"),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                            },
                        ),
                        SlotClause::new(
                            SlotPath::single("b"),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(
                                    ObjTerm::slot("a"),
                                    vec![ReadDep::interface(SlotPath::single("a"))],
                                ),
                            },
                        ),
                        SlotClause::new(
                            SlotPath::single("c"),
                            ClauseKind::Introduce {
                                contract: ObjTerm::u64_ty(),
                                body: SlotBody::term(
                                    ObjTerm::slot("b"),
                                    vec![ReadDep::interface(SlotPath::single("b"))],
                                ),
                            },
                        ),
                        SlotClause::new(
                            SlotPath::new(["META", "mutant", "break_a"]),
                            ClauseKind::Introduce {
                                contract: ObjTerm::StrTy,
                                body: SlotBody::term(
                                    ObjTerm::StrVal(
                                        "(:mutant (:expect-qtt) (:replace a : Bool = true))".into(),
                                    ),
                                    vec![],
                                ),
                            },
                        ),
                    ],
                    ..Default::default()
                },
                "test",
                "init 2-hop chain",
            )
            .unwrap();
        let r1 = db_2hop
            .mutate_commit_laws(&c_base, "main", Duration::from_secs(2))
            .unwrap();
        assert_eq!(r1.killed, 1);
        assert_eq!(r1.cached, 0);
        // Edit 2-hop downstream `c` (same contract, still reads `b`, different impl):
        // `c` is 2 hops from `a` so transitive blast_radius MUST invalidate `break_a`'s cache!
        let c_edit = db_2hop
            .commit_delta_on_ref(
                "main",
                "head",
                SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("c"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(
                                ObjTerm::prim(
                                    PrimOp::IntAddWrap(glam_kernel::IntKind::U64),
                                    vec![ObjTerm::slot("b"), ObjTerm::u64_val(1)],
                                ),
                                vec![ReadDep::interface(SlotPath::single("b"))],
                            ),
                            uses_prior: false,
                        },
                    )],
                    ..Default::default()
                },
                "test",
                "edit 2-hop c",
            )
            .unwrap();
        let r2 = db_2hop
            .mutate_commit_laws(&c_edit, "main", Duration::from_secs(2))
            .unwrap();
        assert_eq!(r2.killed, 1);
        assert_eq!(
            r2.cached, 0,
            "AUD-081d: editing 2-hop transitive dependent `c` must invalidate mutant cache for `a`"
        );
        let _ = std::fs::remove_dir_all(&home_2hop);

        // Unused import check helper
        let _ = SpecNode::new();

        let _ = std::fs::remove_dir_all(&home_src);
        let _ = std::fs::remove_dir_all(&home_dst);
        let _ = std::fs::remove_dir_all(&home_occ);
        let _ = std::fs::remove_dir_all(&home_hits);
    }

    #[test]
    fn track6_bundle_decoder_seeded_fuzzer() {
        let home = temp_home("track6_bundle_fuzz");
        let db = GlamDb::open(&home).expect("open");
        let mut seed = 0xB00D_1E55_CAFE_0001u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 1,000 adversarial mutated bundle streams (both bad checksum and valid checksum + hostile body!).
        for i in 0..1000usize {
            let len = (next() as usize) % 200;
            let mut bytes = vec![0u8; len];
            for b in &mut bytes {
                *b = (next() & 0xff) as u8;
            }
            if i % 2 == 0 {
                // Craft valid magic + version + valid trailing BLAKE3 checksum to exercise inner decoder!
                let mut payload = Vec::with_capacity(16 + bytes.len());
                payload.extend_from_slice(BUNDLE_MAGIC);
                payload.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
                payload.extend_from_slice(&0u16.to_le_bytes());
                payload.extend_from_slice(&((next() % 16) as u32).to_le_bytes());
                payload.extend_from_slice(&bytes);
                let hash = glam_hash::blake3::hash(&payload);
                payload.extend_from_slice(&hash);
                bytes = payload;
            }
            let t0 = std::time::Instant::now();
            let _ = db.import_bundle(&bytes, None, &ProofImportMode::VerifyEager);
            assert!(
                t0.elapsed().as_millis() < 250,
                "Track 6.1 bundle fuzzer exceeded 250ms on case {i}"
            );
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r2_s5_proof_soundness_occ_write_skew_bundle_extract_and_search() {
        use glam_hash::HashAlg;
        use glam_obj::{SpecNode, parse_tx_sexpr};

        let home = temp_home("audit_r2_s5");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");

        // ------------------------------------------------------------------
        // R2-S5-01a: Bare `Term::Prop` contract MUST NOT verify as VerifiedLocally!
        // ------------------------------------------------------------------
        {
            db.create_project("prop_fake", None).unwrap();
            let doc =
                parse_tx_sexpr("(:tx (:introduce p.META.proof.fake : :Prop = (:Eq :U64 1 2)))")
                    .unwrap();
            let ch = db
                .commit_delta_on_ref("prop_fake", "head", doc.delta, "t", "prop fake")
                .unwrap();
            assert!(
                db.verify_commit_hoare(&ch, "prop_fake").is_err(),
                "R2-S5-01a: Term::Prop proof slot asserting 1 == 2 must NOT verify as VerifiedLocally"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-01b: Unfulfilled `:abstract` axiom in proof cone MUST be rejected!
        // ------------------------------------------------------------------
        {
            db.create_project("abs_fake", None).unwrap();
            let doc = parse_tx_sexpr(
                "(:tx
                   (:abstract bogus_axiom : (:Eq :U64 1 2))
                   (:introduce p.META.proof.eq : (:Eq :U64 1 2) = bogus_axiom))",
            )
            .unwrap();
            let ch = db
                .commit_delta_on_ref("abs_fake", "head", doc.delta, "t", "abs axiom")
                .unwrap();
            assert!(
                db.verify_commit_hoare(&ch, "abs_fake").is_err(),
                "R2-S5-01b: proof depending on unfulfilled :abstract axiom must be rejected"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-02a & 02b: OCC Write-Skew on shared downstream Hoare & QTT observers!
        // ------------------------------------------------------------------
        {
            // (a) Hoare write-skew: a=10, b=10, proof checks `(a + b) == 25`? Better:
            // `proof` asserts `(= (+ a b) 20)`? No, `T` sets `a=15`, `D` sets `b=15`, proof asserts `(<= (+ a b) 25)`
            // Using Str VC: `(= (if a+b <= 25) ...)` -> let's use exact `(vc bound () (and (!= (+ a b) 30)))`!
            db.create_project("skew_hoare", None).unwrap();
            let base_doc = parse_tx_sexpr(
                r#"(:tx
                     (:introduce a : :U64 = 10)
                     (:introduce b : :U64 = 10)
                     (:introduce META.proof.sum_ne_30 : :Str =
                       (:str.concat "(vc \"sum_ne_30\" (goal (!= "
                         (:str.concat (:str.from-u64 (:u64.add.wrap a b)) " 30)))"))))"#,
            )
            .unwrap();
            let base_c = db
                .commit_delta_on_ref("skew_hoare", "head", base_doc.delta, "t", "base")
                .unwrap();
            db.verify_commit_hoare(&base_c, "skew_hoare").unwrap();
            db.open_draft("skew_hoare", "t", "head").unwrap();
            db.open_draft("skew_hoare", "d", "head").unwrap();
            let d_t = parse_tx_sexpr("(:tx (:override a = 15))").unwrap();
            let d_d = parse_tx_sexpr("(:tx (:override b = 15))").unwrap();
            let ct = db
                .commit_delta_on_ref("skew_hoare", "wip/t", d_t.delta, "t", "a=15")
                .unwrap();
            let cd = db
                .commit_delta_on_ref("skew_hoare", "wip/d", d_d.delta, "d", "b=15")
                .unwrap();
            db.verify_commit_hoare(&ct, "skew_hoare").unwrap();
            db.verify_commit_hoare(&cd, "skew_hoare").unwrap();
            assert!(matches!(
                db.land_draft("skew_hoare", "wip/t", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let skew_res = db
                .land_draft("skew_hoare", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(skew_res, LandOutcome::Tier2VerificationFailed { .. }),
                "R2-S5-02a: Hoare write-skew must escalate out of Tier 1 and fail Tier 2 verification, got {skew_res:?}"
            );

            // (b) QTT type write-skew: `a = 0, b = 0, eq_zero : (:Eq :U64 (:u64.mul.wrap (:unfold a) (:unfold b)) 0) = (:refl :U64 0)`
            db.create_project("skew_qtt", None).unwrap();
            let qbase = parse_tx_sexpr(
                "(:tx
                   (:introduce a : :U64 = 0)
                   (:introduce b : :U64 = 0)
                   (:introduce eq_zero : (:Eq :U64 (:u64.mul.wrap (:unfold a) (:unfold b)) 0) = (:refl :U64 0)))",
            )
            .unwrap();
            db.commit_delta_on_ref("skew_qtt", "head", qbase.delta, "t", "base")
                .unwrap();
            db.open_draft("skew_qtt", "t", "head").unwrap();
            db.open_draft("skew_qtt", "d", "head").unwrap();
            db.commit_delta_on_ref(
                "skew_qtt",
                "wip/t",
                parse_tx_sexpr("(:tx (:override a = 1))").unwrap().delta,
                "t",
                "a=1",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "skew_qtt",
                "wip/d",
                parse_tx_sexpr("(:tx (:override b = 1))").unwrap().delta,
                "d",
                "b=1",
            )
            .unwrap();
            assert!(matches!(
                db.land_draft("skew_qtt", "wip/t", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let qres = db
                .land_draft("skew_qtt", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(qres, LandOutcome::Tier2VerificationFailed { .. }),
                "R2-S5-02b: QTT write-skew must escalate out of Tier 1 and fail QTT check, got {qres:?}"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-04: Open `:data` CtorField extension vs concurrent `:match` consumer!
        // ------------------------------------------------------------------
        {
            db.create_project("open_data_occ", None).unwrap();
            let base = parse_tx_sexpr("(:tx (:data Color () (Red) (Blue)))").unwrap();
            db.commit_delta_on_ref("open_data_occ", "head", base.delta, "t", "base")
                .unwrap();
            db.open_draft("open_data_occ", "match_draft", "head")
                .unwrap();
            db.open_draft("open_data_occ", "ctor_draft", "head")
                .unwrap();
            let m_delta = parse_tx_sexpr(
                "(:tx (:introduce to_u64 : (:-> ($ Color) :U64) =
                   (:lam ($c : Color) (:match $c Color :U64 (:arm Red () 1) (:arm Blue () 2)))))",
            )
            .unwrap();
            let c_delta =
                parse_tx_sexpr("(:tx (:extend Color (:introduce Green : (:ctor))))").unwrap();
            db.commit_delta_on_ref(
                "open_data_occ",
                "wip/match_draft",
                m_delta.delta,
                "t",
                "match",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "open_data_occ",
                "wip/ctor_draft",
                c_delta.delta,
                "d",
                "add Green",
            )
            .unwrap();
            assert!(matches!(
                db.land_draft(
                    "open_data_occ",
                    "wip/match_draft",
                    "head",
                    LandPolicy::AutoRebase
                )
                .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft(
                    "open_data_occ",
                    "wip/ctor_draft",
                    "head",
                    LandPolicy::AutoRebase,
                )
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R2-S5-04: extending Color with Green while target matches Color must fail Tier 2 non-exhaustive match, got {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-06: Spec-only bundle with `--as` must fail ATOMICALLY (0 persisted envelopes)!
        // ------------------------------------------------------------------
        {
            let home_atom = temp_home("audit_r2_s5_atom");
            let db_atom = GlamDb::open(&home_atom).unwrap();
            let spec_node = SpecNode::new();
            let env = crate::codec::pack_spec_envelope(&spec_node, HashAlg::Blake3_256);
            let spec_h = env.content_hash();
            let bundle = encode_bundle(&[env], &[]);
            assert!(
                db_atom
                    .import_bundle(
                        &bundle,
                        Some(("foo", "head")),
                        &ProofImportMode::VerifyEager
                    )
                    .is_err(),
                "R2-S5-06a: spec-only bundle with --as must fail"
            );
            assert!(
                !db_atom.backend().has_envelope(&spec_h).unwrap(),
                "R2-S5-06b: failed --as import MUST NOT persist any envelopes to durable.sqlite"
            );
            let _ = std::fs::remove_dir_all(&home_atom);
        }

        // ------------------------------------------------------------------
        // R2-S5-12: `extract_spec_artifacts_entry` must NOT write binaries before proof fails,
        // and must reject `--entry` on `Value::Bytes`!
        // ------------------------------------------------------------------
        {
            db.create_project("ext_order", None).unwrap();
            let bad_doc = parse_tx_sexpr(
                r#"(:tx
                     (:introduce asm.result : :Bytes = #x"deadbeef")
                     (:introduce p.META.proof.bad : :Str = "(vc \"bad\" (goal (= 1 2)))"))"#,
            )
            .unwrap();
            let ch = db
                .commit_delta_on_ref("ext_order", "head", bad_doc.delta, "t", "bad proof")
                .unwrap();
            let (spec_h, _) = db.resolve_cas_to_spec(&ch).unwrap();
            let out_dir = temp_home("audit_r2_s5_ext");
            assert!(
                db.extract_spec_artifacts_entry(&spec_h, "ext_order", &out_dir, None, None)
                    .is_err(),
                "R2-S5-12a: extraction with failing proof must error"
            );
            assert!(
                !out_dir.join("out.bin").exists(),
                "R2-S5-12a: failing proof must NOT leave unverified out.bin on disk!"
            );

            // --entry on Value::Bytes target must error!
            db.create_project("ext_bytes", None).unwrap();
            let ok_doc =
                parse_tx_sexpr(r#"(:tx (:introduce asm.result : :Bytes = #x"cafe"))"#).unwrap();
            let ch2 = db
                .commit_delta_on_ref("ext_bytes", "head", ok_doc.delta, "t", "bytes")
                .unwrap();
            let (spec_h2, _) = db.resolve_cas_to_spec(&ch2).unwrap();
            assert!(
                db.extract_spec_artifacts_entry(
                    &spec_h2,
                    "ext_bytes",
                    &out_dir,
                    None,
                    Some("bin/x")
                )
                .is_err(),
                "R2-S5-12b: --entry on Value::Bytes target must return InvalidInput"
            );
            let _ = std::fs::remove_dir_all(&out_dir);
        }

        // ------------------------------------------------------------------
        // R2-S5-03 + Low #15/#16: `<parents>` mutation OCC escalation & destructive
        // conflict, Spec-only export emits 0 ref hints, multi-commit draft self-read!
        // ------------------------------------------------------------------
        {
            db.create_project("parents_occ", None).unwrap();
            let base = parse_tx_sexpr("(:tx (:default x : :U64 = 1))").unwrap();
            db.commit_delta_on_ref("parents_occ", "head", base.delta, "t", "base")
                .unwrap();
            let p_doc = parse_tx_sexpr("(:tx (:introduce x : :U64 = 99))").unwrap();
            let p_node = SpecNode {
                parents: vec![],
                clauses: p_doc.delta.clauses,
            };
            let p_cas = db.put_single_spec(&p_node).unwrap();
            let p_sh = glam_hash::SpecHash::from_content_hash(p_cas.clone());

            db.open_draft("parents_occ", "t_proof", "head").unwrap();
            db.open_draft("parents_occ", "d_parent", "head").unwrap();
            db.open_draft("parents_occ", "d_replace", "head").unwrap();
            let proof_d = parse_tx_sexpr(
                r#"(:tx (:introduce META.proof.x1 : :Str =
                     (:str.concat "(vc \"x1\" (goal (= "
                       (:str.concat (:str.from-u64 x) " 1)))"))))"#,
            )
            .unwrap();
            db.commit_delta_on_ref("parents_occ", "wip/t_proof", proof_d.delta, "t", "proof")
                .unwrap();
            db.commit_delta_on_ref(
                "parents_occ",
                "wip/d_parent",
                SpecDelta {
                    add_parents: vec![glam_obj::ParentEdge::static_parent(p_sh.clone())],
                    ..Default::default()
                },
                "d",
                "add parent overriding x=99",
            )
            .unwrap();
            let p_rep_doc = parse_tx_sexpr("(:tx (:introduce x : :U64 = 99))").unwrap();
            let p_rep_cas = db
                .put_single_spec(&SpecNode {
                    parents: vec![],
                    clauses: p_rep_doc.delta.clauses,
                })
                .unwrap();
            let p_rep_sh = glam_hash::SpecHash::from_content_hash(p_rep_cas);
            db.commit_delta_on_ref(
                "parents_occ",
                "wip/d_replace",
                SpecDelta {
                    replace_parents: Some(vec![glam_obj::ParentEdge::static_parent(p_rep_sh)]),
                    ..Default::default()
                },
                "d2",
                "replace parents",
            )
            .unwrap();
            assert!(matches!(
                db.land_draft("parents_occ", "wip/t_proof", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res_p = db
                .land_draft(
                    "parents_occ",
                    "wip/d_parent",
                    "head",
                    LandPolicy::AutoRebase,
                )
                .unwrap();
            assert!(
                matches!(res_p, LandOutcome::Tier2VerificationFailed { .. }),
                "R2-S5-03a: add_parents overriding x must NOT Tier-1 commute, got {res_p:?}"
            );
            let res_rep = db
                .land_draft(
                    "parents_occ",
                    "wip/d_replace",
                    "head",
                    LandPolicy::AutoRebase,
                )
                .unwrap();
            assert!(
                matches!(res_rep, LandOutcome::Tier3WriteConflict { .. }),
                "R2-S5-03b: destructive replace_parents on diverged target_head must return Tier3WriteConflict, got {res_rep:?}"
            );

            // Low #15: exporting a Spec hash must emit ZERO 0x02 ref hints!
            let (spec_bundle, _) = db
                .export_bundle("main", "remote:@abc", &p_cas, false)
                .unwrap();
            let home_spec_imp = temp_home("audit_r2_s5_spec_exp");
            let db_spec_imp = GlamDb::open(&home_spec_imp).unwrap();
            let imp_sum = db_spec_imp
                .import_bundle(&spec_bundle, None, &ProofImportMode::VerifyEager)
                .expect(
                    "R2-S5-Low15: exported Spec bundle must re-import cleanly with 0 ref hints",
                );
            assert!(imp_sum.ref_hints.is_empty());
            let _ = std::fs::remove_dir_all(&home_spec_imp);

            // Low #16.1: multi-commit draft introducing `a` then reading `a` still Tier-1 commutes!
            db.create_project("self_read", None).unwrap();
            db.commit_delta_on_ref(
                "self_read",
                "head",
                parse_tx_sexpr("(:tx (:introduce base_v : :U64 = 1))")
                    .unwrap()
                    .delta,
                "t",
                "base",
            )
            .unwrap();
            db.open_draft("self_read", "other", "head").unwrap();
            db.open_draft("self_read", "multi", "head").unwrap();
            db.commit_delta_on_ref(
                "self_read",
                "wip/other",
                parse_tx_sexpr("(:tx (:introduce other_v : :U64 = 2))")
                    .unwrap()
                    .delta,
                "t",
                "other",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "self_read",
                "wip/multi",
                parse_tx_sexpr("(:tx (:introduce a : :U64 = 10))")
                    .unwrap()
                    .delta,
                "m",
                "commit 1 introduce a",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "self_read",
                "wip/multi",
                parse_tx_sexpr("(:tx (:introduce b : :U64 = (:u64.add.wrap a 5)))")
                    .unwrap()
                    .delta,
                "m",
                "commit 2 read a",
            )
            .unwrap();
            assert!(matches!(
                db.land_draft("self_read", "wip/other", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let tier1 = db
                .land_draft("self_read", "wip/multi", "head", LandPolicy::Tier1Only)
                .unwrap();
            assert!(
                matches!(tier1, LandOutcome::Tier1Commuted { .. }),
                "R2-S5-Low16: multi-commit draft self-read must succeed under Tier1Only, got {tier1:?}"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-Low19: `search_discovery` must escape SQLite LIKE wildcards `_` and `%`!
        // ------------------------------------------------------------------
        {
            db.create_project("like_test", None).unwrap();
            let doc = parse_tx_sexpr(
                "(:tx
                   (:introduce fnXlogYadd : :U64 = 1)
                   (:introduce fn_log_add : :U64 = 2))",
            )
            .unwrap();
            db.commit_delta_on_ref("like_test", "head", doc.delta, "t", "like")
                .unwrap();
            let hits = db
                .search_discovery("fn_log_add", Some("like_test"))
                .unwrap();
            assert_eq!(
                hits.len(),
                1,
                "R2-S5-Low19: LIKE wildcard `_` must be escaped so `fn_log_add` does not match `fnXlogYadd`: {hits:?}"
            );
            let pct_hits = db.search_discovery("%", Some("like_test")).unwrap();
            assert!(
                pct_hits.is_empty(),
                "R2-S5-Low19: literal `%` query must not match everything: {pct_hits:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r3_s5_occ_schema_extract_fn_log_add_and_missing_delta() {
        use glam_obj::{SpecNode, parse_tx_sexpr};

        let home = temp_home("audit_r3_s5");
        let db = GlamDb::open(&home).unwrap();

        // ------------------------------------------------------------------
        // R3-S5-01a: Transitive mutual `:data` non-positive cycle MUST NOT Tier-1 commute!
        // ------------------------------------------------------------------
        {
            db.create_project("occ_cycle", None).unwrap();
            let base = parse_tx_sexpr(
                "(:tx
                   (:data A () (MkA))
                   (:data B () (MkB ($ ^A)))
                   (:data C () (MkC))
                   (:data D () (MkD ($ ^C))))",
            )
            .unwrap();
            db.commit_delta_on_ref("occ_cycle", "head", base.delta, "b", "base")
                .unwrap();
            db.open_draft("occ_cycle", "t", "head").unwrap();
            db.open_draft("occ_cycle", "d", "head").unwrap();
            let dt =
                parse_tx_sexpr("(:tx (:extend A (:introduce HoldD : (:ctor ($ ^D)))))").unwrap();
            let dd = parse_tx_sexpr(
                "(:tx (:extend C (:introduce NegB : (:ctor (~ (:-> ($ ^B) :U64))))))",
            )
            .unwrap();
            db.commit_delta_on_ref("occ_cycle", "wip/t", dt.delta, "t", "A->D")
                .unwrap();
            db.commit_delta_on_ref("occ_cycle", "wip/d", dd.delta, "d", "C->-B")
                .unwrap();
            assert!(matches!(
                db.land_draft("occ_cycle", "wip/t", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft("occ_cycle", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R3-S5-01a: non-positive mutual `:data` cycle must fail Tier 2, not Tier-1 commute: {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R3-S5-01b: Transitive `:alias` + `:struct` embedding `:linear` type into
        //            unrestricted `:data` MUST NOT Tier-1 commute!
        // ------------------------------------------------------------------
        {
            db.create_project("occ_lin", None).unwrap();
            let base = parse_tx_sexpr(
                "(:tx
                   (:alias Word : (:Type 0 :linear) = :U64)
                   (:struct Wrap (val : ^Word))
                   (:data :linear Tok () (MkTok))
                   (:data Box () (MkBox)))",
            )
            .unwrap();
            db.commit_delta_on_ref("occ_lin", "head", base.delta, "b", "base")
                .unwrap();
            db.open_draft("occ_lin", "t", "head").unwrap();
            db.open_draft("occ_lin", "d", "head").unwrap();
            let dt = parse_tx_sexpr("(:tx (:override Word = Tok))").unwrap();
            let dd =
                parse_tx_sexpr("(:tx (:extend Box (:introduce HoldWrap : (:ctor ($ ^Wrap)))))")
                    .unwrap();
            db.commit_delta_on_ref("occ_lin", "wip/t", dt.delta, "t", "Word=Tok")
                .unwrap();
            db.commit_delta_on_ref("occ_lin", "wip/d", dd.delta, "d", "Box->Wrap")
                .unwrap();
            assert!(matches!(
                db.land_draft("occ_lin", "wip/t", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft("occ_lin", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R3-S5-01b: linear type via struct+alias into unrestricted data must fail Tier 2: {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R3-S5-02: `extract_spec_artifacts_entry` with `--entry` MUST STILL run
        //           QTT check AND verify `META.proof.*` BEFORE writing files!
        // ------------------------------------------------------------------
        {
            db.create_project("extract_gate", None).unwrap();
            let bad_proof_doc = parse_tx_sexpr(
                r#"(:tx
                     (:introduce asm.result : :Dir =
                       (:dir-insert-blob :dir-empty "payload.bin" (:bytes 0xde 0xad)))
                     (:introduce p.META.proof.bad : :Str = "(vc \"bad\" (goal (= 1 2)))"))"#,
            )
            .unwrap();
            let c_bad = db
                .commit_delta_on_ref("extract_gate", "head", bad_proof_doc.delta, "t", "bad")
                .unwrap();
            let spec_bad = db.get_commit(&c_bad).unwrap().root_spec;
            let out_entry = home.join("out_bad_entry");
            assert!(
                db.extract_spec_artifacts_entry(
                    &spec_bad,
                    "extract_gate",
                    &out_entry,
                    None,
                    Some("payload.bin"),
                )
                .is_err(),
                "R3-S5-02a: extract --entry MUST fail closed on failing META.proof.*"
            );
            assert!(
                !out_entry.join("payload.bin").exists(),
                "R3-S5-02a: failed extract --entry must NOT write unverified file to disk"
            );

            // Also ill-typed SpecNode with 0 proofs must fail QTT check on extract!
            let ill_doc = parse_tx_sexpr("(:tx (:introduce bad_ty : :U64 = :true))").unwrap();
            let ill_spec = db
                .put_single_spec(&SpecNode {
                    parents: vec![],
                    clauses: ill_doc.delta.clauses,
                })
                .unwrap();
            let out_ill = home.join("out_ill");
            assert!(
                db.extract_spec_artifacts_entry(&ill_spec, "extract_gate", &out_ill, None, None)
                    .is_err(),
                "R3-S5-02b: extract MUST QTT-check specs even when no proofs are present"
            );
        }

        // ------------------------------------------------------------------
        // R3-S5-03: OCC must track transitive `abi.stack_align` cone for `fn_log_add`!
        // ------------------------------------------------------------------
        {
            db.create_project("occ_align", None).unwrap();
            let base = parse_tx_sexpr(
                "(:tx
                   (:introduce a : :U64 = 16)
                   (:introduce abi.stack_align : :U64 = a)
                   (:introduce fn_report : (:-> ($ :U64) :U64) = (:lam ($x : :U64) $x)))",
            )
            .unwrap();
            db.commit_delta_on_ref("occ_align", "head", base.delta, "b", "base")
                .unwrap();
            db.open_draft("occ_align", "t", "head").unwrap();
            db.open_draft("occ_align", "d", "head").unwrap();
            let dt = parse_tx_sexpr("(:tx (:override a = 12))").unwrap();
            let dd = parse_tx_sexpr(
                "(:tx (:introduce fn_log_add : :U64 = (fn_report abi.stack_align)))",
            )
            .unwrap();
            db.commit_delta_on_ref("occ_align", "wip/t", dt.delta, "t", "a=12")
                .unwrap();
            db.commit_delta_on_ref("occ_align", "wip/d", dd.delta, "d", "fn_log_add")
                .unwrap();
            assert!(matches!(
                db.land_draft("occ_align", "wip/t", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft("occ_align", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R3-S5-03: transitive `a -> abi.stack_align -> fn_log_add` override to 12 must fail Tier 2 Hoare check: {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R3-S5-04: `collect_draft_chain` MUST NOT silently drop `delta: None` commits on rebase!
        // ------------------------------------------------------------------
        {
            db.create_project("nodelta", None).unwrap();
            let c_base = db
                .commit_delta_on_ref(
                    "nodelta",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "b",
                    "base",
                )
                .unwrap();
            let base_spec = db.get_commit(&c_base).unwrap().root_spec;
            let mod_doc = parse_tx_sexpr("(:tx (:introduce y : :U64 = 2))").unwrap();
            let mod_spec = db
                .put_single_spec(&SpecNode {
                    parents: vec![glam_obj::ParentEdge::static_parent(
                        glam_hash::SpecHash::from_content_hash(base_spec),
                    )],
                    clauses: mod_doc.delta.clauses,
                })
                .unwrap();
            let c_nodelta = db
                .put_commit(&CommitNode {
                    parents: vec![c_base.clone()],
                    root_spec: mod_spec,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("y")],
                    witnesses: vec![],
                    change_id: Some("chg-nodelta".into()),
                    author: "ext".into(),
                    message: "imported commit without delta".into(),
                    timestamp_s: 1,
                })
                .unwrap();
            db.backend()
                .cas_swap_ref(
                    None,
                    &RefEntry {
                        project: "nodelta".into(),
                        ref_name: "wip/ext".into(),
                        kind: RefKind::Draft,
                        commit_hash: c_nodelta,
                        base_commit: Some(c_base.clone()),
                        change_id: Some("chg-nodelta".into()),
                        updated_at: 1,
                    },
                )
                .unwrap();
            // Advance `head` so rebase is required.
            db.commit_delta_on_ref(
                "nodelta",
                "head",
                parse_tx_sexpr("(:tx (:introduce z : :U64 = 3))")
                    .unwrap()
                    .delta,
                "other",
                "advance head",
            )
            .unwrap();
            assert!(
                db.land_draft("nodelta", "wip/ext", "head", LandPolicy::AutoRebase)
                    .is_err(),
                "R3-S5-04: rebasing a commit with delta: None and modified root_spec must error instead of silently dropping changes"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r4_s5_occ_traits_builtins_align_and_mutant_cache() {
        use glam_obj::{SpecNode, parse_tx_sexpr};

        let home = temp_home("audit_r4_s5_db");
        let db = GlamDb::open(&home).unwrap();

        // ------------------------------------------------------------------
        // R4-S5-01: OCC Tier-1 bypass on `:using` / `:bundle` trait bundles
        //           in BOTH landing orders!
        // ------------------------------------------------------------------
        for consumer_first in [false, true] {
            let proj = if consumer_first {
                "occ_trait_cf"
            } else {
                "occ_trait_tf"
            };
            db.create_project(proj, None).unwrap();
            let base = parse_tx_sexpr(
                "(:tx
                   (:introduce T.op : (:-> ($ :U64) :U64) = (:lam ($x : :U64) $x))
                   (:introduce I.op : (:-> ($ :U64) :U64) = (:lam ($x : :U64) $x)))",
            )
            .unwrap();
            db.commit_delta_on_ref(proj, "head", base.delta, "b", "base")
                .unwrap();
            db.open_draft(proj, "add_member", "head").unwrap();
            db.open_draft(proj, "add_consumer", "head").unwrap();

            // Draft 1 adds a new trait member `T.extra` (which `I` lacks!).
            let d_mem = parse_tx_sexpr("(:tx (:introduce T.extra : :U64 = 7))").unwrap();
            // Draft 2 adds a `:using T` function + `(:bundle T I)` call (erased in Phase 5!).
            let d_cons = parse_tx_sexpr(
                "(:tx
                   (:introduce apply_t : (:pi (:using $m : T) (:-> ($ :U64) :U64))
                     = (:lam (:using $m : T) (:lam ($x : :U64) (T.op $x))))
                   (:introduce use_i : :U64 = (apply_t (:bundle T I) 1)))",
            )
            .unwrap();
            db.commit_delta_on_ref(proj, "wip/add_member", d_mem.delta, "a", "T.extra")
                .unwrap();
            db.commit_delta_on_ref(proj, "wip/add_consumer", d_cons.delta, "b", "use_i")
                .unwrap();

            let (first, second) = if consumer_first {
                ("wip/add_consumer", "wip/add_member")
            } else {
                ("wip/add_member", "wip/add_consumer")
            };
            assert!(matches!(
                db.land_draft(proj, first, "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft(proj, second, "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R4-S5-01 (consumer_first={consumer_first}): trait bundle + new trait member missing in I MUST fail Tier 2, got {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-02: Disjoint `:`-prefixed builtin namespace guarantees user slot
        // `dir_empty : :Bool` NEVER collides with builtin `:dir-empty` (both
        // drafts commute cleanly in BOTH landing orders and pass QTT!).
        // ------------------------------------------------------------------
        for shadow_first in [false, true] {
            let proj = if shadow_first {
                "occ_builtin_sf"
            } else {
                "occ_builtin_uf"
            };
            db.create_project(proj, None).unwrap();
            db.open_draft(proj, "use_builtin", "head").unwrap();
            db.open_draft(proj, "shadow_builtin", "head").unwrap();

            let d_use = parse_tx_sexpr("(:tx (:introduce out : :Dir = :dir-empty))").unwrap();
            let d_shadow = parse_tx_sexpr("(:tx (:introduce dir_empty : :Bool = :true))").unwrap();
            db.commit_delta_on_ref(proj, "wip/use_builtin", d_use.delta, "a", "use")
                .unwrap();
            db.commit_delta_on_ref(proj, "wip/shadow_builtin", d_shadow.delta, "b", "shadow")
                .unwrap();

            let (first, second) = if shadow_first {
                ("wip/shadow_builtin", "wip/use_builtin")
            } else {
                ("wip/use_builtin", "wip/shadow_builtin")
            };
            assert!(matches!(
                db.land_draft(proj, first, "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft(proj, second, "head", LandPolicy::AutoRebase)
                .unwrap();
            let landed = match res {
                LandOutcome::Tier1Commuted { new_commit, .. } => new_commit,
                other => panic!(
                    "R4-S5-02 (shadow_first={shadow_first}): disjoint :dir-empty and user dir_empty MUST cleanly Tier1Commute, got {other:?}"
                ),
            };
            db.check_commit(&landed, proj, Some("head"))
                .expect("R4-S5-02: landed commit with both :dir-empty and user dir_empty must QTT-check cleanly");
        }

        // ------------------------------------------------------------------
        // R4-S5-03: OCC Tier-1 bypass on `fn_log_add` + absent `abi.stack_align`
        //           in BOTH landing orders!
        // ------------------------------------------------------------------
        for fn_first in [false, true] {
            let proj = if fn_first {
                "occ_abs_align_ff"
            } else {
                "occ_abs_align_af"
            };
            db.create_project(proj, None).unwrap();
            db.open_draft(proj, "add_fn", "head").unwrap();
            db.open_draft(proj, "bad_align", "head").unwrap();

            let d_fn = parse_tx_sexpr("(:tx (:introduce fn_log_add : :U64 = 0))").unwrap();
            let d_al = parse_tx_sexpr("(:tx (:introduce abi.stack_align : :U64 = 12))").unwrap();
            db.commit_delta_on_ref(proj, "wip/add_fn", d_fn.delta, "a", "fn_log_add")
                .unwrap();
            db.commit_delta_on_ref(proj, "wip/bad_align", d_al.delta, "b", "align=12")
                .unwrap();

            let (first, second) = if fn_first {
                ("wip/add_fn", "wip/bad_align")
            } else {
                ("wip/bad_align", "wip/add_fn")
            };
            assert!(matches!(
                db.land_draft(proj, first, "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));
            let res = db
                .land_draft(proj, second, "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier2VerificationFailed { .. }),
                "R4-S5-03 (fn_first={fn_first}): fn_log_add + absent abi.stack_align=12 MUST fail Tier 2 Hoare check, got {res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-04: `collect_intervening_changes` MUST NOT trust empty write_set/read_set
        //           on `delta: None` (changed root_spec) OR multi-parent merge commits!
        // ------------------------------------------------------------------
        {
            db.create_project("occ_nodelta_tgt", None).unwrap();
            let c_base = db
                .commit_delta_on_ref(
                    "occ_nodelta_tgt",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "b",
                    "base",
                )
                .unwrap();
            db.open_draft("occ_nodelta_tgt", "d", "head").unwrap();
            db.commit_delta_on_ref(
                "occ_nodelta_tgt",
                "wip/d",
                parse_tx_sexpr("(:tx (:introduce y : :U64 = 2))")
                    .unwrap()
                    .delta,
                "d",
                "add y",
            )
            .unwrap();

            // Hand-crafted target commit with `delta: None`, changed `root_spec` (also adds `y`!),
            // and lied empty `write_set` / `read_set`!
            let base_spec = db.get_commit(&c_base).unwrap().root_spec;
            let tgt_doc = parse_tx_sexpr("(:tx (:introduce y : :U64 = 99))").unwrap();
            let tgt_spec = db
                .put_single_spec(&SpecNode {
                    parents: vec![glam_obj::ParentEdge::static_parent(
                        glam_hash::SpecHash::from_content_hash(base_spec),
                    )],
                    clauses: tgt_doc.delta.clauses,
                })
                .unwrap();
            let c_tgt = db
                .put_commit(&CommitNode {
                    parents: vec![c_base.clone()],
                    root_spec: tgt_spec,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "ext".into(),
                    message: "imported commit with delta: None".into(),
                    timestamp_s: 2,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "occ_nodelta_tgt".into(),
                ref_name: "head".into(),
                kind: RefKind::Head,
                commit_hash: c_tgt,
                base_commit: None,
                change_id: None,
                updated_at: 2,
            })
            .unwrap();
            let res = db
                .land_draft("occ_nodelta_tgt", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(res, LandOutcome::Tier3WriteConflict { .. }),
                "R4-S5-04a: delta:None target commit modifying y must trigger Tier3WriteConflict via semantic_diff fallback, got {res:?}"
            );

            // Multi-parent merge commit on target MUST NOT Tier-1 commute even if its own write_set is disjoint!
            db.create_project("occ_merge_tgt", None).unwrap();
            let m_base = db
                .commit_delta_on_ref(
                    "occ_merge_tgt",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "b",
                    "base",
                )
                .unwrap();
            db.open_draft("occ_merge_tgt", "d", "head").unwrap();
            db.commit_delta_on_ref(
                "occ_merge_tgt",
                "wip/d",
                parse_tx_sexpr("(:tx (:introduce z : :U64 = 3))")
                    .unwrap()
                    .delta,
                "d",
                "add z",
            )
            .unwrap();
            let m_spec = db.get_commit(&m_base).unwrap().root_spec;
            let c_merge = db
                .put_commit(&CommitNode {
                    parents: vec![m_base.clone(), m_base.clone()],
                    root_spec: m_spec,
                    delta: Some(SpecDelta::default()),
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "merge".into(),
                    message: "2-parent merge commit".into(),
                    timestamp_s: 3,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "occ_merge_tgt".into(),
                ref_name: "head".into(),
                kind: RefKind::Head,
                commit_hash: c_merge,
                base_commit: None,
                change_id: None,
                updated_at: 3,
            })
            .unwrap();
            let m_res = db
                .land_draft("occ_merge_tgt", "wip/d", "head", LandPolicy::Tier1Only)
                .unwrap();
            assert!(
                matches!(m_res, LandOutcome::Tier2VerificationFailed { .. }),
                "R4-S5-04b: multi-parent target commit must escalate out of Tier 1, got {m_res:?}"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-06: `abi.stack_align` present-but-abstract or non-U64 MUST fail
        //           `verify_commit_hoare` and kill mutants (NEVER default to 16)!
        // ------------------------------------------------------------------
        {
            db.create_project("align_strict_abs", None).unwrap();
            let c_abs = db
                .commit_delta_on_ref(
                    "align_strict_abs",
                    "head",
                    parse_tx_sexpr(
                        "(:tx
                           (:introduce fn_log_add : :U64 = 0)
                           (:abstract abi.stack_align : :U64))",
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "abstract align",
                )
                .unwrap();
            assert!(
                db.verify_commit_hoare(&c_abs, "align_strict_abs").is_err(),
                "R4-S5-06a: abstract abi.stack_align MUST fail verify_commit_hoare instead of defaulting to 16"
            );

            db.create_project("align_strict_bool", None).unwrap();
            let c_bool = db
                .commit_delta_on_ref(
                    "align_strict_bool",
                    "head",
                    parse_tx_sexpr(
                        "(:tx
                           (:introduce fn_log_add : :U64 = 0)
                           (:introduce abi.stack_align : :Bool = :true))",
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "bool align",
                )
                .unwrap();
            assert!(
                db.verify_commit_hoare(&c_bool, "align_strict_bool")
                    .is_err(),
                "R4-S5-06b: Bool abi.stack_align MUST fail verify_commit_hoare instead of defaulting to 16"
            );

            // Mutant replacing valid `abi.stack_align : :U64 = 16` with `:Bool = :true` MUST be killed!
            db.create_project("align_strict_mut", None).unwrap();
            let c_mut = db
                .commit_delta_on_ref(
                    "align_strict_mut",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce fn_log_add : :U64 = 0)
                             (:introduce abi.stack_align : :U64 = 16)
                             (:introduce abi.META.mutant.bool_align : :Str =
                               "(:replace abi.stack_align : :Bool = :true)"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "mutant bool align",
                )
                .unwrap();
            let mrep = db
                .mutate_commit_laws(&c_mut, "align_strict_mut", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                mrep.survived, 0,
                "R4-S5-06c: mutant replacing abi.stack_align with Bool must be killed, got {mrep:?}"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-07: Indirect `a -> abi.stack_align` mutant cache MUST invalidate
        //           when `fn_log_add` is introduced!
        // ------------------------------------------------------------------
        {
            db.create_project("align_mut_cache", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "align_mut_cache",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce a : :U64 = 16)
                             (:introduce abi.stack_align : :U64 = a)
                             (:introduce abi.META.mutant.bad_a : :Str =
                               "(:override a = 12)"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "before fn_log_add",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "align_mut_cache", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r1.survived, 1,
                "R4-S5-07 setup: without fn_log_add, bad_a mutant survives and caches verdict"
            );

            let c2 = db
                .commit_delta_on_ref(
                    "align_mut_cache",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce fn_log_add : :U64 = 0))")
                        .unwrap()
                        .delta,
                    "t",
                    "add fn_log_add",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "align_mut_cache", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r2.survived, 0,
                "R4-S5-07: adding fn_log_add MUST invalidate cached Survived verdict for indirect `a -> abi.stack_align` mutant: {r2:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r5_s5_write_skew_mutant_cache_symlink_bundle_and_merge() {
        use glam_hash::{CasEnvelope, ContentHash, Digest};
        use glam_obj::SpecNode;
        use glam_obj::sexpr::parse_tx_sexpr;
        let home = temp_home("audit_r5_s5");
        let db = GlamDb::open(&home).unwrap();

        // ------------------------------------------------------------------
        // R5-S5-01 (High): Asymmetric write-skew in `land_draft`!
        // `base`: b=1, c=b, a=1, META.proof.p proving a == 1.
        // Target overrides b=2; draft overrides a=c (so a -> c -> b = 2!).
        // `land_draft` MUST NOT Tier-1 commute; it MUST escalate & fail Tier 2!
        // ------------------------------------------------------------------
        {
            db.create_project("skew5", None).unwrap();
            db.commit_delta_on_ref(
                "skew5",
                "head",
                parse_tx_sexpr(
                    r#"(:tx
                         (:introduce b : :U64 = 1)
                         (:introduce c : :U64 = b)
                         (:introduce a : :U64 = 1)
                         (:introduce META.proof.p : :Str =
                           (:str.concat "(vc \"p\" (goal (= " (:str.concat (:str.from-u64 a) " 1)))"))))"#,
                )
                .unwrap()
                .delta,
                "t",
                "base",
            )
            .unwrap();
            db.open_draft("skew5", "d1", "head").unwrap();
            // Target mutates b = 2 (does NOT touch a or c's InterfaceHash/ImplHash!)
            db.commit_delta_on_ref(
                "skew5",
                "head",
                parse_tx_sexpr("(:tx (:override b = 2))").unwrap().delta,
                "t",
                "target b=2",
            )
            .unwrap();
            // Draft mutates a = c (still 1 on draft because base b=1!)
            db.commit_delta_on_ref(
                "skew5",
                "wip/d1",
                parse_tx_sexpr("(:tx (:override a = c))").unwrap().delta,
                "t",
                "draft a=c",
            )
            .unwrap();
            let outcome = db
                .land_draft("skew5", "wip/d1", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(outcome, LandOutcome::Tier2VerificationFailed { .. }),
                "R5-S5-01: asymmetric write-skew (draft a=c, target b=2 breaking META.proof.p) MUST fail Tier 2, got {outcome:?}"
            );
        }

        // ------------------------------------------------------------------
        // R5-S5-02 (Medium): Stale `law_mutations` cache invalidation across
        // RemoveTree, DataDecl reverse deps, open :data child mutations,
        // ambient-builtin shadowing, and parent mutations!
        // ------------------------------------------------------------------
        {
            // (a) RemoveTree mutant cache invalidation:
            db.create_project("mut_rt", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "mut_rt",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce cfg.x : :U64 = 16)
                             (:introduce META.proof.p : :Str =
                               (:str.concat "(vc \"p\" (goal (= " (:str.concat (:str.from-u64 cfg.x) " 16)))")))
                             (:introduce META.mutant.rm : :Str = "(:remove-tree cfg)"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "c1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "mut_rt", Duration::from_millis(500))
                .unwrap();
            assert_eq!(r1.killed, 1, "R5-S5-02a setup: rm killed by META.proof.p");
            let c2 = db
                .commit_delta_on_ref(
                    "mut_rt",
                    "head",
                    parse_tx_sexpr("(:tx (:remove META.proof.p))")
                        .unwrap()
                        .delta,
                    "t",
                    "c2 remove proof",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "mut_rt", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R5-S5-02a: removing META.proof.p must invalidate cached Killed for (:remove-tree cfg), got {r2:?}"
            );

            // (b) DataDecl reverse dependent cache invalidation:
            db.create_project("mut_dd", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "mut_dd",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce T : (:Type 0 :linear) = :U64)
                             (:struct :linear Lin (x : :U64))
                             (:data Box () (Mk ($ ^T)))
                             (:introduce META.mutant.m : :Str = "(:mutant (:expect-qtt) (:override T = Lin))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "c1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "mut_dd", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R5-S5-02b setup: m killed by unrestricted Box"
            );
            let c2 = db
                .commit_delta_on_ref(
                    "mut_dd",
                    "head",
                    parse_tx_sexpr("(:tx (:remove-tree Box))").unwrap().delta,
                    "t",
                    "c2 remove Box",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "mut_dd", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R5-S5-02b: removing DataDecl Box must invalidate cached Killed for (:override T = Lin), got {r2:?}"
            );

            // (c) Open :data child mutation cache invalidation:
            db.create_project("mut_dc", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "mut_dc",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:data Color () (Red))
                             (:introduce use_c : (:pi ($c : Color) :U64) =
                               (:lam ($c : Color) (:match $c Color :U64 (:arm Red () 1))))
                             (:introduce META.mutant.extra : :Str =
                               "(:mutant (:expect-qtt) (:extend Color (:introduce Blue : (:ctor))))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "c1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "mut_dc", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R5-S5-02c setup: extra ctor breaks use_c match"
            );
            let c2 = db
                .commit_delta_on_ref(
                    "mut_dc",
                    "head",
                    parse_tx_sexpr("(:tx (:remove use_c))").unwrap().delta,
                    "t",
                    "c2 remove use_c",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "mut_dc", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R5-S5-02c: removing use_c must invalidate cached Killed for (:introduce Color.Blue), got {r2:?}"
            );

            // (d) Disjoint `:`-prefixed builtins NEVER collide with user slots of the same name,
            //     while replacing a real user slot `my_dir` kills `use_de` and invalidates on removal:
            db.create_project("mut_amb", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "mut_amb",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce my_dir : :Dir = :dir-empty)
                             (:introduce use_de : :Dir = my_dir)
                             (:introduce META.mutant.break_type : :Str =
                               "(:mutant (:expect-qtt) (:replace my_dir : :Bool = :true))")
                             (:introduce META.mutant.user_dir_empty : :Str =
                               "(:mutant (:expect-qtt) (:introduce dir_empty : :Bool = :true))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "c1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "mut_amb", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                (r1.killed, r1.survived),
                (1, 1),
                "R5-S5-02d setup: replacing user my_dir kills use_de while introducing user dir_empty never collides with :dir-empty ({r1:?})"
            );
            let c2 = db
                .commit_delta_on_ref(
                    "mut_amb",
                    "head",
                    parse_tx_sexpr("(:tx (:remove use_de))").unwrap().delta,
                    "t",
                    "c2 remove use_de",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "mut_amb", Duration::from_millis(500))
                .unwrap();
            assert_eq!(
                r2.survived, 2,
                "R5-S5-02d: removing use_de must invalidate cached Killed for break_type, got {r2:?}"
            );
        }

        // ------------------------------------------------------------------
        // R5-S5-03 (Medium): Symlink traversal rejection for Value::Bytes,
        // fn_log_add, AND proofs/obligations.{cert,smt2}!
        // ------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // (a) Value::Bytes -> out/out.bin symlink:
            db.create_project("sym_bytes", None).unwrap();
            let cb = db
                .commit_delta_on_ref(
                    "sym_bytes",
                    "head",
                    parse_tx_sexpr(r#"(:tx (:introduce asm.result : :Bytes = #x"deadbeef"))"#)
                        .unwrap()
                        .delta,
                    "t",
                    "bytes",
                )
                .unwrap();
            let outside = temp_home("audit_r5_s5_sym_out");
            let out_b = temp_home("audit_r5_s5_sym_bytes");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::create_dir_all(&out_b).unwrap();
            let outside_target = outside.join("victim.bin");
            std::fs::write(&outside_target, b"untouched").unwrap();
            symlink(&outside_target, out_b.join("out.bin")).unwrap();
            assert!(
                db.extract_pure_artifacts(&cb, "sym_bytes", &out_b).is_err(),
                "R5-S5-03a: Value::Bytes extraction MUST refuse symlink out/out.bin"
            );
            assert_eq!(std::fs::read(&outside_target).unwrap(), b"untouched");

            // (b) fn_log_add + META.proof.* -> out/proofs symlink:
            db.create_project("sym_pcc", None).unwrap();
            let cp = db
                .commit_delta_on_ref(
                    "sym_pcc",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce fn_log_add : :U64 = 0)
                             (:introduce abi.stack_align : :U64 = 16)
                             (:introduce META.proof.ok : :Str = "(vc \"ok\" (goal (= 1 1)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "pcc",
                )
                .unwrap();
            let out_p = temp_home("audit_r5_s5_sym_pcc");
            std::fs::create_dir_all(&out_p).unwrap();
            symlink(&outside, out_p.join("proofs")).unwrap();
            assert!(
                db.extract_pure_artifacts(&cp, "sym_pcc", &out_p).is_err(),
                "R5-S5-03b: fn_log_add / obligations extraction MUST refuse symlink out/proofs"
            );
            assert!(!outside.join("fn_log_add.cert").exists());
            assert!(!outside.join("obligations.cert").exists());

            // (c) Pure Dir + META.proof.* (without fn_log_add) -> out/proofs symlink:
            db.create_project("sym_obl", None).unwrap();
            let co = db
                .commit_delta_on_ref(
                    "sym_obl",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:introduce asm.result : :Dir = :dir-empty)
                             (:introduce META.proof.ok : :Str = "(vc \"ok\" (goal (= 1 1)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "obl",
                )
                .unwrap();
            let out_o = temp_home("audit_r5_s5_sym_obl");
            std::fs::create_dir_all(&out_o).unwrap();
            symlink(&outside, out_o.join("proofs")).unwrap();
            assert!(
                db.extract_pure_artifacts(&co, "sym_obl", &out_o).is_err(),
                "R5-S5-03c: proofs/obligations extraction MUST refuse symlink out/proofs"
            );
            assert!(!outside.join("obligations.cert").exists());

            let _ = std::fs::remove_dir_all(&outside);
            let _ = std::fs::remove_dir_all(&out_b);
            let _ = std::fs::remove_dir_all(&out_p);
            let _ = std::fs::remove_dir_all(&out_o);
        }

        // ------------------------------------------------------------------
        // R5-S5-04 (Medium) + L3: Reject dangling / non-Spec Commit::root_spec
        // in `import_bundle` AND `create_project(..., Some(src))`!
        // ------------------------------------------------------------------
        {
            let bogus_spec = ContentHash::blake3(Digest::from_bytes([0x42u8; 32]));
            let bad_commit = CommitNode {
                parents: vec![],
                root_spec: bogus_spec.clone(),
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![],
                witnesses: vec![],
                change_id: None,
                author: "evil".into(),
                message: "dangling root_spec".into(),
                timestamp_s: 0,
            };
            let bad_commit_env =
                crate::codec::pack_commit_envelope(&bad_commit, HashAlg::Blake3_256);
            let bad_commit_h = bad_commit_env.content_hash();
            let bad_bundle = encode_bundle(
                &[bad_commit_env],
                &[("dangling_proj".into(), "head".into(), bad_commit_h.clone())],
            );
            assert!(
                db.import_bundle(&bad_bundle, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R5-S5-04a: bundle commit with missing root_spec must be rejected in Phase 1"
            );
            assert!(
                !db.backend().has_envelope(&bad_commit_h).unwrap(),
                "R5-S5-04a: rejected dangling-root_spec bundle must not persist any envelopes"
            );
            assert!(
                db.get_ref("dangling_proj", "head").unwrap().is_none(),
                "R5-S5-04a: rejected bundle must not create ref"
            );

            // Also reject Commit pointing root_spec to a non-Spec (Artifact) envelope!
            let non_spec_env = CasEnvelope::new(
                NodeKind::Artifact,
                HashAlg::Blake3_256,
                vec![],
                b"art".to_vec(),
            );
            let non_spec_h = non_spec_env.content_hash();
            let wrong_kind_commit = CommitNode {
                parents: vec![],
                root_spec: non_spec_h.clone(),
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![],
                witnesses: vec![],
                change_id: None,
                author: "evil".into(),
                message: "non-spec root_spec".into(),
                timestamp_s: 0,
            };
            let wk_env =
                crate::codec::pack_commit_envelope(&wrong_kind_commit, HashAlg::Blake3_256);
            let wk_h = wk_env.content_hash();
            let wk_bundle = encode_bundle(
                &[non_spec_env.clone(), wk_env],
                &[("wk_proj".into(), "head".into(), wk_h.clone())],
            );
            assert!(
                db.import_bundle(&wk_bundle, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R5-S5-04b: bundle commit whose root_spec is Artifact (not Spec) must fail in Phase 1"
            );
            assert!(!db.backend().has_envelope(&wk_h).unwrap());

            // L3: `create_project(..., Some(missing_or_non_commit))` MUST fail!
            assert!(
                db.create_project("bad_from_missing", Some(bogus_spec))
                    .is_err(),
                "R5-S5-L3: create_project with missing commit hash must fail"
            );
            let stored_art_h = db.backend().put_envelope(&non_spec_env).unwrap();
            assert!(
                db.create_project("bad_from_art", Some(stored_art_h))
                    .is_err(),
                "R5-S5-L3: create_project with non-Commit hash must fail"
            );
        }

        // ------------------------------------------------------------------
        // R5-S5-06 (Medium): `collect_draft_chain` MUST NOT silently drop
        // `parents[1..]` when rebasing a multi-parent merge commit in a draft!
        // ------------------------------------------------------------------
        {
            db.create_project("merge_draft", None).unwrap();
            let base_c = db
                .commit_delta_on_ref(
                    "merge_draft",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "t",
                    "base",
                )
                .unwrap();
            db.open_draft("merge_draft", "side", "head").unwrap();
            let side_c = db
                .commit_delta_on_ref(
                    "merge_draft",
                    "wip/side",
                    parse_tx_sexpr("(:tx (:introduce s : :U64 = 2))")
                        .unwrap()
                        .delta,
                    "t",
                    "side s=2",
                )
                .unwrap();
            db.open_draft("merge_draft", "merged", "head").unwrap();
            // Advance target head with disjoint `t = 10`.
            db.commit_delta_on_ref(
                "merge_draft",
                "head",
                parse_tx_sexpr("(:tx (:introduce t : :U64 = 10))")
                    .unwrap()
                    .delta,
                "t",
                "target t=10",
            )
            .unwrap();
            // Build multi-parent merge commit `M` with `parents = [base_c, side_c]`,
            // `root_spec` containing {a=1, s=2, m=3}, and `delta: Some(Introduce(m=3))`.
            let side_root = db.get_commit(&side_c).unwrap().root_spec;
            let m_delta = parse_tx_sexpr("(:tx (:introduce m : :U64 = 3))")
                .unwrap()
                .delta;
            let mut merged_node = SpecNode::new().with_parent(glam_obj::ParentEdge::static_parent(
                glam_hash::SpecHash::from_content_hash(side_root),
            ));
            merged_node.clauses.extend(m_delta.clauses.iter().cloned());
            let merged_spec = db.put_single_spec(&merged_node).unwrap();
            let merge_c = db
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone(), side_c],
                    root_spec: merged_spec,
                    delta: Some(m_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("m")],
                    witnesses: vec![],
                    change_id: None,
                    author: "t".into(),
                    message: "merge side".into(),
                    timestamp_s: 0,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "merge_draft".into(),
                ref_name: "wip/merged".into(),
                kind: RefKind::Draft,
                commit_hash: merge_c,
                base_commit: Some(base_c),
                change_id: None,
                updated_at: 0,
            })
            .unwrap();
            assert!(
                db.land_draft("merge_draft", "wip/merged", "head", LandPolicy::AutoRebase)
                    .is_err(),
                "R5-S5-06: rebasing multi-parent merge commit in draft onto diverged head must fail instead of dropping parents[1..]"
            );
        }

        // ------------------------------------------------------------------
        // R5-S5-L1: `format_term_brief` MUST handle 8,192-deep `Term::Let`
        // spine on a 2 MiB thread stack with bounded output length!
        // ------------------------------------------------------------------
        {
            let h = std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    let mut t = glam_kernel::Term::IntVal(glam_kernel::IntKind::U64, 0);
                    for _ in 0..8192 {
                        t = glam_kernel::Term::Let {
                            mult: glam_kernel::Usage::Many,
                            ty: Box::new(glam_kernel::Term::IntTy(glam_kernel::IntKind::U64)),
                            val: Box::new(glam_kernel::Term::IntVal(glam_kernel::IntKind::U64, 1)),
                            body: Box::new(t),
                        };
                    }
                    let rendered = crate::codec::format_term_brief(&t);
                    assert!(
                        rendered.len() <= 1024,
                        "R5-S5-L1: format_term_brief output must be bounded, got {} bytes",
                        rendered.len()
                    );
                })
                .unwrap();
            h.join()
                .expect("R5-S5-L1: 8192-deep format_term_brief must not overflow 2 MiB stack");
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r6_s5_mutant_cone_parents_and_create_project() {
        use glam_hash::{CasEnvelope, SpecHash};
        use glam_obj::{ParentEdge, SpecNode, parse_delta_sexpr};

        let home = temp_home("audit_r6_s5");
        let db = GlamDb::open(&home).expect("open");
        let timeout = Duration::from_secs(5);

        // ------------------------------------------------------------------
        // R6-S5-01a: Mutant cache MUST invalidate when a LateBound parent target
        //            mutated by a mutant changes its inheriting proof consumer!
        // ------------------------------------------------------------------
        {
            db.create_project("lb_mut", None).expect("create lb_mut");
            let d1 = parse_delta_sexpr(
                r#"(:tx
                    (:extend Proto (:introduce x : :U64 = 1))
                    (:extend Copy (:add-parent ^Proto))
                    (:introduce META.proof.check : :Str =
                      "(vc \"copy_eq\" (goal (= 1 1)))")
                    (:introduce META.mutant.bad_proto : :Str =
                      "(:mutant (:expect-qtt) (:override Proto.x : :Bool = :true))")
                    (:introduce use_copy : :U64 = Copy.x))"#,
            )
            .expect("parse lb_mut v1");
            let c1 = db
                .commit_delta_on_ref("lb_mut", "head", d1, "ai", "v1")
                .expect("commit lb_mut v1");
            let r1 = db
                .mutate_commit_laws(&c1, "lb_mut", timeout)
                .expect("mutate v1");
            assert_eq!(r1.killed, 1, "R6-S5-01a v1: mutant killed by Copy.x : U64");

            let d2 = parse_delta_sexpr(
                r#"(:tx
                    (:replace use_copy : :U64 = 99)
                    (:override META.mutant.bad_proto : :Str =
                      "(:mutant (:expect-qtt) (:replace Proto.x : :Bool = :true))"))"#,
            )
            .expect("parse lb_mut v2");
            let c2 = db
                .commit_delta_on_ref("lb_mut", "head", d2, "ai", "v2")
                .expect("commit lb_mut v2");
            let r2 = db
                .mutate_commit_laws(&c2, "lb_mut", timeout)
                .expect("mutate v2");
            assert_eq!(
                r2.survived, 1,
                "R6-S5-01a v2: mutant replacing Proto.x must survive when nothing constrains Copy.x"
            );
            // Now add a slot depending on `Copy.x` (NOT `Proto.x`!): mutant MUST now be KILLED (NOT stale Survived)!
            let d3 =
                parse_delta_sexpr(r#"(:tx (:introduce guard : :U64 = (:u64.add.wrap Copy.x 1)))"#)
                    .expect("parse lb_mut v3");
            let c3 = db
                .commit_delta_on_ref("lb_mut", "head", d3, "ai", "v3")
                .expect("commit lb_mut v3");
            let r3 = db
                .mutate_commit_laws(&c3, "lb_mut", timeout)
                .expect("mutate v3");
            assert_eq!(
                r3.killed, 1,
                "R6-S5-01a v3: adding consumer of late-bound Copy.x MUST invalidate mutant cache for Proto.x and kill it!"
            );
        }

        // ------------------------------------------------------------------
        // R6-S5-01b: Mutant cache MUST invalidate when a trait-bundle member
        //            changes a consumer using `(:bundle Trait Inst)`!
        // ------------------------------------------------------------------
        {
            db.create_project("trait_mut", None)
                .expect("create trait_mut");
            let d1 = parse_delta_sexpr(
                r#"(:tx
                    (:extend Tr (:abstract val : :U64))
                    (:extend Inst (:introduce val : :U64 = 10))
                    (:introduce use_tr : (:pi ((:using $t : Tr)) :U64) =
                      (:lam ((:using $t : Tr)) $t.val))
                    (:introduce caller : :U64 = (use_tr (:bundle Tr Inst)))
                    (:introduce META.mutant.break_inst : :Str =
                      "(:mutant (:expect-qtt) (:remove Inst.val))"))"#,
            )
            .expect("parse trait_mut v1");
            let c1 = db
                .commit_delta_on_ref("trait_mut", "head", d1, "ai", "v1")
                .expect("commit trait_mut v1");
            let r1 = db
                .mutate_commit_laws(&c1, "trait_mut", timeout)
                .expect("mutate trait v1");
            assert_eq!(
                r1.killed, 1,
                "R6-S5-01b v1: removing Inst.val breaks caller"
            );

            // Now remove `caller` (no longer bundles `Inst`!) — removing `Inst.val` MUST now SURVIVE!
            let d2 = parse_delta_sexpr("(:tx (:remove caller))").expect("parse trait_mut v2");
            let c2 = db
                .commit_delta_on_ref("trait_mut", "head", d2, "ai", "v2")
                .expect("commit trait_mut v2");
            let r2 = db
                .mutate_commit_laws(&c2, "trait_mut", timeout)
                .expect("mutate trait v2");
            assert_eq!(
                r2.survived, 1,
                "R6-S5-01b v2: removing bundle consumer MUST invalidate mutant cache for Inst.val!"
            );
        }

        // ------------------------------------------------------------------
        // R6-S5-02: `mutate_spec_laws` MUST apply `remove_parents` / `replace_parents`
        //           AND hydrate external static parents referenced in mutant `SpecDelta`!
        // ------------------------------------------------------------------
        {
            db.create_project("par_mut", None).expect("create par_mut");
            let ext_spec = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("ext_clash"),
                ClauseKind::Introduce {
                    contract: ObjTerm::BoolTy,
                    body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
                },
            ));
            let ext_cas = db.put_single_spec(&ext_spec).expect("put ext_spec");
            let ext_sh = SpecHash::from_content_hash(ext_cas);

            let base_parent = SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("p_val"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(ObjTerm::u64_val(7), vec![]),
                },
            ));
            let bp_cas = db.put_single_spec(&base_parent).expect("put base_parent");
            let bp_sh = SpecHash::from_content_hash(bp_cas);

            let d1 = parse_delta_sexpr(&format!(
                r#"(:tx
                    (:add-parent @{bp_sh})
                    (:introduce ext_clash : :U64 = 1)
                    (:introduce use_p : :U64 = (:u64.add.wrap p_val 1))
                    (:introduce META.mutant.rm_parent : :Str =
                      "(:mutant (:expect-qtt) (:remove-parent @{bp_sh}))")
                    (:introduce META.mutant.add_ext : :Str =
                      "(:mutant (:expect-qtt) (:add-parent @{ext_sh}))"))"#
            ))
            .expect("parse par_mut");
            let c1 = db
                .commit_delta_on_ref("par_mut", "head", d1, "ai", "v1")
                .expect("commit par_mut");
            let r = db
                .mutate_commit_laws(&c1, "par_mut", timeout)
                .expect("mutate par_mut");
            assert_eq!(
                r.killed, 2,
                "R6-S5-02: both remove-parent and hydrated external add-parent mutants must execute faithfully (got {:?})",
                r
            );
            let add_ext_v = r
                .results
                .iter()
                .find(|(name, _)| name == "add_ext")
                .expect("add_ext verdict");
            assert!(
                !format!("{:?}", add_ext_v.1).contains("UnknownSpec"),
                "R6-S5-02: external static parent in mutant delta must be hydrated (not UnknownSpec!): {:?}",
                add_ext_v.1
            );
        }

        // ------------------------------------------------------------------
        // R6-S5-L2: `create_project(..., Some(src))` MUST validate full transitive
        //           `NodeKind::Spec` closure (reject commit whose parent Spec is missing/wrong kind)!
        // ------------------------------------------------------------------
        {
            let bogus_parent = CasEnvelope {
                hash_alg: HashAlg::Blake3_256,
                kind: NodeKind::Witness,
                refs: vec![],
                body: b"not-a-spec".to_vec(),
            };
            let bogus_h = db.backend().put_envelope(&bogus_parent).expect("put bogus");
            let bad_spec = SpecNode::new().with_parent(ParentEdge::static_parent(
                SpecHash::from_content_hash(bogus_h),
            ));
            let bad_spec_h = db.put_single_spec(&bad_spec).expect("put bad_spec");
            let bad_commit = db
                .put_commit(&CommitNode {
                    parents: vec![],
                    root_spec: bad_spec_h,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "test".into(),
                    message: "bad spec closure".into(),
                    timestamp_s: 0,
                })
                .expect("put bad_commit");
            assert!(
                db.create_project("bad_closure_proj", Some(bad_commit))
                    .is_err(),
                "R6-S5-L2: create_project must reject commit whose transitive Spec closure contains non-Spec"
            );
        }

        // ------------------------------------------------------------------
        // R6-S5-L3: `extract --entry` on `fn_log_add`-only object (no `asm.result`)
        //           MUST return an error instead of ignoring `--entry`!
        // ------------------------------------------------------------------
        {
            db.create_project("fnlog_only", None)
                .expect("create fnlog_only");
            let d = parse_delta_sexpr(
                "(:tx (:introduce abi.stack_align : :U64 = 16) (:introduce fn_log_add : :U64 = 1))",
            )
            .expect("parse fnlog_only");
            let ch = db
                .commit_delta_on_ref("fnlog_only", "head", d, "ai", "v1")
                .expect("commit fnlog_only");
            let out_dir = home.join("extract_entry_fnlog");
            let (root_spec, _) = db.resolve_cas_to_spec(&ch).unwrap();
            let res = db.extract_spec_artifacts_entry(
                &root_spec,
                "fnlog_only",
                &out_dir,
                None,
                Some("bin/fn_log_add"),
            );
            assert!(
                res.is_err(),
                "R6-S5-L3: extract --entry on fn_log_add-only object (no asm.result Dir) must error"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r7_s5_mutant_cone_latebound_parents_and_wrap_cycles() {
        use glam_hash::{HashAlg, SpecHash};
        use glam_obj::{SpecNode, parse_tx_sexpr};
        let home = temp_home("r7_s5");
        let db = GlamDb::open(&home).expect("open db");
        let timeout = Duration::from_secs(5);

        // ------------------------------------------------------------------
        // R7-S5-01a (Trigger 1): Late-bound inheritance into a trait bundle
        // (`TProto -> Tr`, `Inst` satisfies `Tr`) MUST invalidate mutant cache
        // when `Inst.extra` is added in `v2`!
        // ------------------------------------------------------------------
        {
            db.create_project("r7_lb_trait", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r7_lb_trait",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend TProto (:introduce val : :U64 = 1))
                          (:extend Tr (:add-parent ^TProto))
                          (:extend Inst (:introduce val : :U64 = 10))
                          (:introduce use_tr : (:pi ((:using $t : Tr)) :U64)
                            = (:lam ((:using $t : Tr)) $t.val))
                          (:introduce caller : :U64 = (use_tr (:bundle Tr Inst)))
                          (:introduce META.mutant.add_req : :Str
                            = "(:mutant (:expect-qtt) (:introduce TProto.extra : :U64 = 0))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&v1, "r7_lb_trait", timeout).unwrap();
            assert_eq!(r1.killed, 1, "R7-S5-01a: v1 mutant must be killed ({r1:?})");

            let v2 = db
                .commit_delta_on_ref(
                    "r7_lb_trait",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce Inst.extra : :U64 = 42))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&v2, "r7_lb_trait", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R7-S5-01a: adding Inst.extra in v2 makes TProto.extra mutant survive (no stale cache hit!): {r2:?}"
            );
        }

        // ------------------------------------------------------------------
        // R7-S5-01b (Trigger 2): Multi-hop late-bound inheritance through a
        // 0-live-slot intermediate prefix (`ProtoA -> ProtoB(0 slots) -> Child`)
        // MUST invalidate mutant cache when `Child.x` is absent in `v2`!
        // ------------------------------------------------------------------
        {
            db.create_project("r7_lb_hop_1", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r7_lb_hop_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend ProtoA (:introduce keep : :U64 = 1))
                          (:extend ProtoB (:add-parent ^ProtoA) (:remove keep))
                          (:extend Child (:add-parent ^ProtoB) (:introduce x : :U64 = 1))
                          (:introduce META.mutant.dup_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce ProtoA.x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&v1, "r7_lb_hop_1", timeout).unwrap();
            assert_eq!(r1.killed, 1, "R7-S5-01b: v1 mutant must be killed ({r1:?})");

            db.create_project("r7_lb_hop_2", None).unwrap();
            let v2 = db
                .commit_delta_on_ref(
                    "r7_lb_hop_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend ProtoA (:introduce keep : :U64 = 1))
                          (:extend ProtoB (:add-parent ^ProtoA) (:remove keep))
                          (:extend Child (:add-parent ^ProtoB))
                          (:introduce META.mutant.dup_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce ProtoA.x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&v2, "r7_lb_hop_2", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R7-S5-01b: omitting Child.x across 0-slot ProtoB hop must make mutant survive (no stale cache hit!): {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R7-S5-01b: v2 must NOT hit v1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R7-S5-01c (Trigger 3): Nested trait-bundle inside an outer
        // late-bound prototype (`Proto.{Tr, Inst, use_tr, caller}`, `Copy -> ^Proto`)
        // MUST project `Copy.Tr`/`Copy.Inst` into `base_trait_prefixes` so
        // mutating `Copy.Tr.extra` invalidates cache when `Copy.Inst.extra` is added!
        // ------------------------------------------------------------------
        {
            db.create_project("r7_lb_nested_1", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r7_lb_nested_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Proto
                            (:extend Tr (:introduce val : :U64 = 1))
                            (:extend Inst (:introduce val : :U64 = 10))
                            (:introduce use_tr : (:pi ((:using $t : Tr)) :U64)
                              = (:lam ((:using $t : Tr)) $t.val))
                            (:introduce caller : :U64 = (use_tr (:bundle Tr Inst))))
                          (:extend Copy (:add-parent ^Proto))
                          (:introduce META.mutant.copy_tr : :Str
                            = "(:mutant (:expect-qtt) (:introduce Copy.Tr.extra : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&v1, "r7_lb_nested_1", timeout)
                .unwrap();
            assert_eq!(r1.killed, 1, "R7-S5-01c: v1 mutant must be killed ({r1:?})");

            let v2 = db
                .commit_delta_on_ref(
                    "r7_lb_nested_1",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce Copy.Inst.extra : :U64 = 99))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&v2, "r7_lb_nested_1", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R7-S5-01c: adding Copy.Inst.extra under outer late-bound Copy -> ^Proto must make mutant survive: {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R7-S5-01c: v2 must NOT hit v1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R7-S5-02: Destructive parent-edit mutant cache key MUST distinguish
        // commits with identical direct `parents` and resolved `slots` but
        // different `root_node.clauses`!
        // ------------------------------------------------------------------
        {
            db.create_project("r7_par_clauses", None).unwrap();
            let base = db
                .commit_delta_on_ref(
                    "r7_par_clauses",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce x : :U64 = 1)
                          (:introduce y : :U64 = x)
                          (:introduce META.mutant.drop_parents : :Str
                            = "(:mutant (:expect-qtt) (:replace-parents))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "base",
                )
                .unwrap();
            db.open_draft("r7_par_clauses", "kill_br", "head").unwrap();
            db.open_draft("r7_par_clauses", "surv_br", "head").unwrap();
            let c_kill = db
                .commit_delta_on_ref(
                    "r7_par_clauses",
                    "wip/kill_br",
                    parse_tx_sexpr("(:tx (:replace y : :U64 = x))")
                        .unwrap()
                        .delta,
                    "t",
                    "replace y",
                )
                .unwrap();
            let c_surv = db
                .commit_delta_on_ref(
                    "r7_par_clauses",
                    "wip/surv_br",
                    SpecDelta::default(),
                    "t",
                    "empty delta",
                )
                .unwrap();
            assert_ne!(base, c_kill);
            let rk = db
                .mutate_commit_laws(&c_kill, "r7_par_clauses", timeout)
                .unwrap();
            assert_eq!(rk.killed, 1, "R7-S5-02: C_kill must be killed ({rk:?})");
            let rs = db
                .mutate_commit_laws(&c_surv, "r7_par_clauses", timeout)
                .unwrap();
            assert_eq!(
                rs.survived, 1,
                "R7-S5-02: C_surv (empty root clauses) must survive (no stale cache hit from C_kill!): {rs:?}"
            );
        }

        // ------------------------------------------------------------------
        // R7-S5-L1: External static parent availability in `durable.sqlite`
        // MUST participate in `local_law_hash`!
        // ------------------------------------------------------------------
        {
            let mut ext_node = SpecNode::new();
            ext_node.clauses = parse_tx_sexpr("(:tx (:introduce ext_ok : :U64 = 7))")
                .unwrap()
                .delta
                .clauses;
            let ext_env = glam_obj::pack_spec_envelope(&ext_node, HashAlg::Blake3_256);
            let ext_sh = SpecHash::from_content_hash(ext_env.content_hash());
            db.create_project("r7_ext_avail", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r7_ext_avail",
                    "head",
                    parse_tx_sexpr(&format!(
                        r#"(:tx
                          (:introduce a : :U64 = 1)
                          (:introduce META.mutant.add_ext : :Str
                            = "(:mutant (:expect-qtt) (:add-parent @{ext_sh}))"))"#
                    ))
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            // Before `ext_env` is imported, `@ext_sh` is missing -> `UnknownSpec` -> Killed!
            let r1 = db.mutate_commit_laws(&c1, "r7_ext_avail", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R7-S5-L1: missing external static parent must kill mutant ({r1:?})"
            );
            // Now import `ext_env` into `durable.sqlite` and re-run on the SAME commit `c1`!
            db.backend().put_envelope(&ext_env).unwrap();
            let r2 = db.mutate_commit_laws(&c1, "r7_ext_avail", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R7-S5-L1: importing external parent must invalidate stale Killed cache hit ({r2:?})"
            );
        }

        // ------------------------------------------------------------------
        // R7-S5-L2: `AutoScoped` `changed_proofs` MUST detect user slot
        // `wrap_cycles` (no longer an ambient builtin!) inside `META.proof.*`!
        // ------------------------------------------------------------------
        {
            db.create_project("r7_wrap_cycles", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r7_wrap_cycles",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce wrap_cycles : (:-> :U64 :U64) = (:lam ($x : :U64) $x))
                          (:introduce META.proof.p : :Str
                            = (:str.concat "(vc \"wc\" (goal (= " (:str.concat (:str.from-u64 (wrap_cycles 1)) " 1)))")))
                          (:introduce META.mutant.break_wc : :Str
                            = "(:mutant (:override wrap_cycles = (:lam ($x : :U64) 2)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            db.verify_commit_hoare(&c1, "r7_wrap_cycles")
                .expect("R7-S5-L2: base proof must verify");
            let r1 = db
                .mutate_commit_laws(&c1, "r7_wrap_cycles", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R7-S5-L2: AutoScoped mutant overriding user wrap_cycles must kill META.proof.p ({r1:?})"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r8_s5_mutant_cache_edgemap_ambient_default_addparent_and_hydrate() {
        use glam_hash::SpecHash;
        use glam_obj::{ParentEdge, SpecNode, parse_tx_sexpr};

        let home = temp_home("audit_r8_s5");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_secs(5);

        // ------------------------------------------------------------------
        // R8-S5-01a: Remapped `ParentEdge::LateBound` with nested trait bundle
        // (`Copy -> ^Proto (:remap (Tr -> Tr2) (Inst -> Inst2))`) MUST project
        // remapped trait prefixes into `base_trait_prefixes`!
        // ------------------------------------------------------------------
        {
            db.create_project("r8_lb_remap_tr", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r8_lb_remap_tr",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Proto
                            (:extend Tr (:introduce val : :U64 = 1))
                            (:extend Inst (:introduce val : :U64 = 10))
                            (:introduce use_tr : (:pi ((:using $t : Tr)) :U64)
                              = (:lam ((:using $t : Tr)) $t.val))
                            (:introduce caller : :U64 = (use_tr (:bundle Tr Inst))))
                          (:extend Copy (:add-parent ^Proto (:map (:rule Tr Tr2) (:rule Inst Inst2))))
                          (:introduce META.mutant.tr2 : :Str
                            = "(:mutant (:expect-qtt) (:introduce Copy.Tr2.extra : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&v1, "r8_lb_remap_tr", timeout)
                .unwrap();
            assert_eq!(r1.killed, 1, "R8-S5-01a: v1 mutant must be killed ({r1:?})");

            let v2 = db
                .commit_delta_on_ref(
                    "r8_lb_remap_tr",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce Copy.Inst2.extra : :U64 = 99))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&v2, "r8_lb_remap_tr", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-01a: adding Copy.Inst2.extra under remapped LateBound must survive (no stale cache hit!): {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R8-S5-01a: v2 must NOT hit v1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R8-S5-01b: Remapped `ParentEdge::LateBound` across a 0-live-slot
        // intermediate hop (`ProtoA -> ProtoB (:remap (x -> y)) -> Child`)
        // MUST project `ProtoA.x` -> `ProtoB.y` -> `Child.y`!
        // ------------------------------------------------------------------
        {
            db.create_project("r8_lb_remap_hop_1", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r8_lb_remap_hop_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend ProtoA (:introduce keep : :U64 = 1))
                          (:extend ProtoB (:add-parent ^ProtoA (:map (:rule x y))) (:remove keep))
                          (:extend Child (:add-parent ^ProtoB) (:introduce y : :U64 = 1))
                          (:introduce META.mutant.remapped_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce ProtoA.x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&v1, "r8_lb_remap_hop_1", timeout)
                .unwrap();
            assert_eq!(r1.killed, 1, "R8-S5-01b: v1 mutant must be killed ({r1:?})");

            db.create_project("r8_lb_remap_hop_2", None).unwrap();
            let v2 = db
                .commit_delta_on_ref(
                    "r8_lb_remap_hop_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend ProtoA (:introduce keep : :U64 = 1))
                          (:extend ProtoB (:add-parent ^ProtoA (:map (:rule x y))) (:remove keep))
                          (:extend Child (:add-parent ^ProtoB))
                          (:introduce META.mutant.remapped_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce ProtoA.x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&v2, "r8_lb_remap_hop_2", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-01b: omitting Child.y must make remapped ProtoA.x mutant survive: {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R8-S5-01b: v2 must NOT hit v1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R8-S5-02: Disjoint `:`-prefixed builtin `:dir-empty` NEVER collides
        // with user slot `dir_empty : :U64 = 1`, while a mutant referencing
        // user slot `dir_empty` (no `:`) tracks `dir_empty` in `qtt_cone`!
        // ------------------------------------------------------------------
        {
            db.create_project("r8_amb_1", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r8_amb_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce dir_empty : :U64 = 1)
                          (:introduce ok_builtin : :Dir = :dir-empty)
                          (:introduce META.mutant.use_user_slot : :Str
                            = "(:mutant (:expect-qtt) (:introduce m : :Dir = dir_empty))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            db.check_commit(&v1, "r8_amb_1", Some("head")).unwrap();
            let r1 = db.mutate_commit_laws(&v1, "r8_amb_1", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R8-S5-02: user slot dir_empty : U64 must kill mutant expecting Dir ({r1:?})"
            );

            db.create_project("r8_amb_2", None).unwrap();
            let v2 = db
                .commit_delta_on_ref(
                    "r8_amb_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce dir_empty : :Dir = :dir-empty)
                          (:introduce META.mutant.use_user_slot : :Str
                            = "(:mutant (:expect-qtt) (:introduce m : :Dir = dir_empty))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&v2, "r8_amb_2", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-02: user slot dir_empty : Dir must survive (no stale cache hit!): {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R8-S5-02: v2 must NOT hit v1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R8-S5-03: Slot provenance (`Default` vs `Introduce`, `Removed` vs
        // absent, and explicit vs omitted `Default` contract) MUST enter
        // `scoped_mutant_law_v5`!
        // ------------------------------------------------------------------
        {
            // (a) `:introduce x` vs `:default x` with identical type/value:
            db.create_project("r8_prov_def_1", None).unwrap();
            let v1 = db
                .commit_delta_on_ref(
                    "r8_prov_def_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce x : :U64 = 1)
                          (:introduce META.mutant.dup_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&v1, "r8_prov_def_1", timeout)
                .unwrap();
            assert_eq!(r1.killed, 1, "R8-S5-03a: v1 must be killed ({r1:?})");

            db.create_project("r8_prov_def_2", None).unwrap();
            let v2 = db
                .commit_delta_on_ref(
                    "r8_prov_def_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:default x : :U64 = 1)
                          (:introduce META.mutant.dup_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&v2, "r8_prov_def_2", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-03a: :default x must allow :introduce x mutant to survive: {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R8-S5-03a: v2 must NOT hit v1's Killed cache");

            // (b) Never-declared `x` vs declared-then-removed `x` under `:replace x`:
            db.create_project("r8_prov_rem_1", None).unwrap();
            let rm1 = db
                .commit_delta_on_ref(
                    "r8_prov_rem_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce META.mutant.rep_x : :Str
                            = "(:mutant (:expect-qtt) (:replace x : :U64 = 2))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "rm1",
                )
                .unwrap();
            let rr1 = db
                .mutate_commit_laws(&rm1, "r8_prov_rem_1", timeout)
                .unwrap();
            assert_eq!(
                rr1.killed, 1,
                "R8-S5-03b: :replace absent x must be killed ({rr1:?})"
            );

            db.create_project("r8_prov_rem_2", None).unwrap();
            db.commit_delta_on_ref(
                "r8_prov_rem_2",
                "head",
                parse_tx_sexpr(
                    r#"(:tx
                      (:introduce x : :U64 = 1)
                      (:introduce META.mutant.rep_x : :Str
                        = "(:mutant (:expect-qtt) (:replace x : :U64 = 2))"))"#,
                )
                .unwrap()
                .delta,
                "t",
                "rm2_base",
            )
            .unwrap();
            let rm2 = db
                .commit_delta_on_ref(
                    "r8_prov_rem_2",
                    "head",
                    parse_tx_sexpr("(:tx (:remove x))").unwrap().delta,
                    "t",
                    "rm2_remove",
                )
                .unwrap();
            let rr2 = db
                .mutate_commit_laws(&rm2, "r8_prov_rem_2", timeout)
                .unwrap();
            assert_eq!(
                rr2.survived, 1,
                "R8-S5-03b: :replace removed x must survive (no stale cache hit!): {rr2:?}"
            );
            assert_eq!(
                rr2.cached, 0,
                "R8-S5-03b: rm2 must NOT hit rm1's Killed cache"
            );

            // (c) Contracted `:default x : (:Type 0) = :U64` vs uncontracted `:default x = :U64`:
            db.create_project("r8_prov_ct_1", None).unwrap();
            let ct1 = db
                .commit_delta_on_ref(
                    "r8_prov_ct_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:default x : (:Type 0) = :U64)
                          (:introduce META.mutant.retype_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce x : :U64 = 1))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "ct1",
                )
                .unwrap();
            let rc1 = db
                .mutate_commit_laws(&ct1, "r8_prov_ct_1", timeout)
                .unwrap();
            assert_eq!(
                rc1.killed, 1,
                "R8-S5-03c: contracted :default x must reject :U64 :introduce ({rc1:?})"
            );

            db.create_project("r8_prov_ct_2", None).unwrap();
            let ct2 = db
                .commit_delta_on_ref(
                    "r8_prov_ct_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:default x = :U64)
                          (:introduce META.mutant.retype_x : :Str
                            = "(:mutant (:expect-qtt) (:introduce x : :U64 = 1))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "ct2",
                )
                .unwrap();
            let rc2 = db
                .mutate_commit_laws(&ct2, "r8_prov_ct_2", timeout)
                .unwrap();
            assert_eq!(
                rc2.survived, 1,
                "R8-S5-03c: contract-less :default x must allow :U64 :introduce: {rc2:?}"
            );
            assert_eq!(
                rc2.cached, 0,
                "R8-S5-03c: ct2 must NOT hit ct1's Killed cache"
            );
        }

        // ------------------------------------------------------------------
        // R8-S5-04: Non-destructive `add_parents` mutant MUST include
        // `root_parent_digest` (`root_sh` + `obj.mro`) in `local_law_hash`!
        // ------------------------------------------------------------------
        {
            let mut p_node = SpecNode::new();
            p_node.clauses = parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                .unwrap()
                .delta
                .clauses;
            let p_env = glam_obj::pack_spec_envelope(&p_node, HashAlg::Blake3_256);
            db.backend().put_envelope(&p_env).unwrap();
            let p_sh = SpecHash::from_content_hash(p_env.content_hash());

            db.create_project("r8_addpar_1", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r8_addpar_1",
                    "head",
                    parse_tx_sexpr(&format!(
                        r#"(:tx
                          (:introduce x : :U64 = 1)
                          (:introduce META.mutant.add_p : :Str
                            = "(:mutant (:expect-qtt) (:add-parent @{p_sh}))"))"#
                    ))
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r8_addpar_1", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R8-S5-04: inline x + (:add-parent @P) must collide (Killed): {r1:?}"
            );

            db.create_project("r8_addpar_2", None).unwrap();
            let c2 = db
                .commit_delta_on_ref(
                    "r8_addpar_2",
                    "head",
                    parse_tx_sexpr(&format!(
                        r#"(:tx
                          (:add-parent @{p_sh})
                          (:introduce META.mutant.add_p : :Str
                            = "(:mutant (:expect-qtt) (:add-parent @{p_sh}))"))"#
                    ))
                    .unwrap()
                    .delta,
                    "t",
                    "v2",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r8_addpar_2", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-04: ancestor @P + (:add-parent @P) is a harmless diamond (Survived, no stale hit!): {r2:?}"
            );
            assert_eq!(r2.cached, 0, "R8-S5-04: c2 must NOT hit c1's Killed cache");
        }

        // ------------------------------------------------------------------
        // R8-S5-05: `hydrate_spec_into` MUST fail on missing transitive static
        // parents so `ext_parent_states` never records `(mid_sh, true)` when
        // `mid_sh`'s parent `@Base` is absent from `durable.sqlite`!
        // ------------------------------------------------------------------
        {
            let mut base_node = SpecNode::new();
            base_node.clauses = parse_tx_sexpr("(:tx (:introduce b : :U64 = 1))")
                .unwrap()
                .delta
                .clauses;
            let base_env = glam_obj::pack_spec_envelope(&base_node, HashAlg::Blake3_256);
            let base_sh = SpecHash::from_content_hash(base_env.content_hash());

            let mut mid_node = SpecNode::new().with_parent(ParentEdge::static_parent(base_sh));
            mid_node.clauses = parse_tx_sexpr("(:tx (:introduce m : :U64 = b))")
                .unwrap()
                .delta
                .clauses;
            let mid_env = glam_obj::pack_spec_envelope(&mid_node, HashAlg::Blake3_256);
            let mid_sh = SpecHash::from_content_hash(mid_env.content_hash());

            // Import ONLY `@Mid` (missing transitive grandparent `@Base`)!
            db.backend().put_envelope(&mid_env).unwrap();

            db.create_project("r8_trans_hyd", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r8_trans_hyd",
                    "head",
                    parse_tx_sexpr(&format!(
                        r#"(:tx
                          (:introduce a : :U64 = 1)
                          (:introduce META.mutant.add_mid : :Str
                            = "(:mutant (:expect-qtt) (:add-parent @{mid_sh}))"))"#
                    ))
                    .unwrap()
                    .delta,
                    "t",
                    "v1",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r8_trans_hyd", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R8-S5-05: missing transitive grandparent @Base must kill mutant ({r1:?})"
            );

            // Now import `@Base` and re-run on the EXACT same commit `c1`!
            db.backend().put_envelope(&base_env).unwrap();
            let r2 = db.mutate_commit_laws(&c1, "r8_trans_hyd", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R8-S5-05: importing missing grandparent @Base must invalidate stale Killed cache hit ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R8-S5-05: r2 must NOT hit r1's Killed cache");
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r9_s5_firewall_digest_abstract_cone_and_provenance_land() {
        use glam_hash::{HashAlg, SpecHash};
        use glam_obj::path::{EdgeMap, PathMap};
        use glam_obj::sexpr::parse_tx_sexpr;
        use glam_obj::{ParentEdge, SpecDelta, SpecNode};

        let home = temp_home("audit_r9_s5");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_millis(500);

        // ------------------------------------------------------------------
        // R9-S5-01 (HIGH): `scoped_mutant_law` MUST include `firewall_digest`
        // so default-deny `EdgeMap` firewalls and Phase-2 `EdgeMap` remaps
        // never serve stale mutant-cache hits!
        // ------------------------------------------------------------------
        {
            let mut dir_user = SpecNode::new();
            dir_user.clauses = parse_tx_sexpr("(:tx (:introduce ok : :U64 = 1))")
                .unwrap()
                .delta
                .clauses;
            let dir_env = glam_obj::pack_spec_envelope(&dir_user, HashAlg::Blake3_256);
            db.backend().put_envelope(&dir_env).unwrap();
            let dir_sh = SpecHash::from_content_hash(dir_env.content_hash());

            // Project 1: mounts `@dir_sh` through a Phase-2 `EdgeMap.defs()` forbidding `secret`.
            // Mutant `(:extend Sub (:introduce secret : :U64 = 99))` hits ForbiddenPath -> Killed!
            db.create_project("r9_fw_1", None).unwrap();
            let forbid_secret = EdgeMap::unified(PathMap::identity().forbid_prefix(["secret"]));
            let mut delta1 = parse_tx_sexpr(
                r#"(:tx
                  (:extend Sub (:introduce base_ok : :U64 = 1))
                  (:introduce META.mutant.add_secret : :Str
                    = "(:mutant (:expect-qtt) (:extend Sub (:introduce secret : :U64 = 99)))"))"#,
            )
            .unwrap()
            .delta;
            delta1.clauses.push(glam_obj::SlotClause::new(
                SlotPath::single("Sub2"),
                glam_obj::ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::late_bound_mapped(
                        1,
                        SlotPath::single("Sub"),
                        forbid_secret,
                    )],
                    ..SpecDelta::default()
                }),
            ));
            delta1
                .add_parents
                .push(ParentEdge::static_parent(dir_sh.clone()));
            let c1 = db
                .commit_delta_on_ref("r9_fw_1", "head", delta1, "t", "v1 deny firewall")
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r9_fw_1", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R9-S5-01a: EdgeMap forbid_prefix(secret) must kill `(:extend Sub (:introduce secret ...))`: {r1:?}"
            );

            // Project 2: identical slots & mutant, but `Sub2 -> Sub` uses identity `EdgeMap` (no firewall!).
            // MUST NOT hit Project 1's Killed cache (`cached == 0`, `survived == 1`)!
            db.create_project("r9_fw_2", None).unwrap();
            let mut delta2 = parse_tx_sexpr(
                r#"(:tx
                  (:extend Sub (:introduce base_ok : :U64 = 1))
                  (:introduce META.mutant.add_secret : :Str
                    = "(:mutant (:expect-qtt) (:extend Sub (:introduce secret : :U64 = 99)))"))"#,
            )
            .unwrap()
            .delta;
            delta2.clauses.push(glam_obj::SlotClause::new(
                SlotPath::single("Sub2"),
                glam_obj::ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("Sub"))],
                    ..SpecDelta::default()
                }),
            ));
            delta2.add_parents.push(ParentEdge::static_parent(dir_sh));
            let c2 = db
                .commit_delta_on_ref("r9_fw_2", "head", delta2, "t", "v2 no firewall")
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r9_fw_2", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R9-S5-01a: unfirewalled project must NOT hit firewalled Killed cache: {r2:?}"
            );
            assert_eq!(
                r2.cached, 0,
                "R9-S5-01a: r2 must not reuse r1's cache entry"
            );
        }

        // ------------------------------------------------------------------
        // R9-S5-02 (HIGH): `compute_mutant_qtt_cone` MUST expand forward/contract
        // dependencies of `delta_writes` (and `Abstract`/`DataDecl`/`StructDecl`
        // slots in `qtt_cone`) so changing an `:alias` used in an `:abstract`
        // contract invalidates cached mutant verdicts, while unrelated body edits
        // still hit the cache!
        // ------------------------------------------------------------------
        {
            db.create_project("r9_abs_cone", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r9_abs_cone",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:alias Alias = :U64)
                          (:abstract x : Alias)
                          (:introduce helper : :U64 = 1)
                          (:introduce META.mutant.fill_x : :Str
                            = "(:mutant (:expect-qtt) (:override x = :true))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 Alias=U64",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r9_abs_cone", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R9-S5-02 setup: `:override x = :true` against `x : Alias = U64` must be Killed ({r1:?})"
            );

            // Unrelated body edit (`helper = 2`) must still hit cache!
            let c_unrel = db
                .commit_delta_on_ref(
                    "r9_abs_cone",
                    "head",
                    parse_tx_sexpr("(:tx (:override helper = 2))")
                        .unwrap()
                        .delta,
                    "t",
                    "unrelated helper edit",
                )
                .unwrap();
            let r_unrel = db
                .mutate_commit_laws(&c_unrel, "r9_abs_cone", timeout)
                .unwrap();
            assert_eq!(
                r_unrel.cached, 1,
                "R9-S5-02: unrelated edit must still reuse local mutant cache ({r_unrel:?})"
            );

            // Now change `Alias = :Bool` — `x`'s `InterfaceHash` is unchanged (`Global("Alias")`),
            // yet `(:override x = :true)` now typechecks (Survives)!
            let c2 = db
                .commit_delta_on_ref(
                    "r9_abs_cone",
                    "head",
                    parse_tx_sexpr("(:tx (:override Alias = :Bool))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2 Alias=Bool",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r9_abs_cone", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R9-S5-02: changing Alias from U64 to Bool MUST invalidate stale Killed cache hit ({r2:?})"
            );
            assert_eq!(
                r2.cached, 0,
                "R9-S5-02: c2 must not reuse c1's Killed cache"
            );
        }

        // ------------------------------------------------------------------
        // R9-S5-03 (HIGH): `diff_resolved_slot_paths` MUST compare `slot_provenance`
        // so `land_draft` Tier 1 commutation NEVER commits an unresolvable object
        // onto `head` after a `LateBound` `:default` -> `:introduce` transition!
        // ------------------------------------------------------------------
        {
            db.create_project("r9_prov_land", None).unwrap();
            let _base = db
                .commit_delta_on_ref(
                    "r9_prov_land",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Proto (:default x : :U64 = 1))
                          (:extend Child (:add-parent ^Proto)))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "base default",
                )
                .unwrap();
            db.open_draft("r9_prov_land", "d1", "head").unwrap();

            // `head` upgrades `Proto.x` from `:default` to `:introduce` with the SAME value `1` and type `:U64`!
            db.commit_delta_on_ref(
                "r9_prov_land",
                "head",
                parse_tx_sexpr("(:tx (:extend Proto (:introduce x : :U64 = 1)))")
                    .unwrap()
                    .delta,
                "t",
                "head upgrade Proto.x to introduce",
            )
            .unwrap();

            // `draft` introduces `Child.x = 2` (valid on `base` where `Child.x` was `:default`,
            // but `AmbiguousIntroduction` on `head` where `Child.x` is now `:introduce`!).
            let d_delta: SpecDelta =
                parse_tx_sexpr("(:tx (:extend Child (:introduce x : :U64 = 2)))")
                    .unwrap()
                    .delta;
            db.commit_delta_on_ref(
                "r9_prov_land",
                "wip/d1",
                d_delta,
                "t",
                "draft intro Child.x",
            )
            .unwrap();

            let outcome = db
                .land_draft("r9_prov_land", "wip/d1", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(outcome, LandOutcome::Tier3WriteConflict { .. }),
                "R9-S5-03: LateBound :default->:introduce provenance transition MUST trigger Tier3WriteConflict (NOT Tier1Commuted!), got {outcome:?}"
            );

            // Verify `head` remains completely valid & resolvable!
            let head_ref = db
                .backend()
                .get_ref("r9_prov_land", "head")
                .unwrap()
                .unwrap();
            assert!(
                db.resolve_commit(&head_ref.commit_hash).is_ok(),
                "R9-S5-03: head must remain valid & resolvable after rejected land"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r10_s5_diamond_land_firewall_swap_cone_and_impldeps() {
        use glam_obj::path::{EdgeMap, PathMap};
        use glam_obj::sexpr::parse_tx_sexpr;
        use glam_obj::{ParentEdge, SpecDelta, SpecNode};

        let home = temp_home("audit_r10_s5");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_millis(500);

        // ------------------------------------------------------------------
        // R10-S5-01 (HIGH): `land_draft` Tier 1 commutation MUST NOT commit
        // an unresolvable `DiamondConflict` onto `head` across diamond
        // `LateBound` prototypes (`Base -> P1, P2 -> Child` with `Child.x = 99`).
        // ------------------------------------------------------------------
        {
            db.create_project("r10_diamond_land", None).unwrap();
            db.commit_delta_on_ref(
                "r10_diamond_land",
                "head",
                parse_tx_sexpr(
                    r#"(:tx
                      (:extend Base (:introduce x : :U64 = 1))
                      (:extend P1 (:add-parent ^Base))
                      (:extend P2 (:add-parent ^Base))
                      (:extend Child
                        (:add-parent ^P1)
                        (:add-parent ^P2)
                        (:override x = 99)))"#,
                )
                .unwrap()
                .delta,
                "t",
                "base diamond",
            )
            .unwrap();
            db.open_draft("r10_diamond_land", "d1", "head").unwrap();

            // `head` overrides `P1.x = 10` (Child.x remains 99!).
            db.commit_delta_on_ref(
                "r10_diamond_land",
                "head",
                parse_tx_sexpr("(:tx (:extend P1 (:override x = 10)))")
                    .unwrap()
                    .delta,
                "t",
                "head override P1.x",
            )
            .unwrap();

            // `draft` overrides `P2.x = 20` (Child.x remains 99!).
            db.commit_delta_on_ref(
                "r10_diamond_land",
                "wip/d1",
                parse_tx_sexpr("(:tx (:extend P2 (:override x = 20)))")
                    .unwrap()
                    .delta,
                "t",
                "draft override P2.x",
            )
            .unwrap();

            let outcome = db
                .land_draft("r10_diamond_land", "wip/d1", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                !matches!(
                    outcome,
                    LandOutcome::Tier1Commuted { .. } | LandOutcome::Tier2Reverified { .. }
                ),
                "R10-S5-01: diamond LateBound conflicting overrides MUST be rejected, got {outcome:?}"
            );

            // `head` MUST remain valid & resolvable!
            let head_ref = db
                .backend()
                .get_ref("r10_diamond_land", "head")
                .unwrap()
                .unwrap();
            assert!(
                db.resolve_commit(&head_ref.commit_hash).is_ok(),
                "R10-S5-01: head must remain valid & resolvable after rejected diamond land"
            );
        }

        // ------------------------------------------------------------------
        // R10-S5-02 (HIGH): Swapping `EdgeMap` firewalls across sibling parents
        // (BOTH Phase-2 `LateBound` AND Phase-1 `Static`) MUST change
        // `firewall_digest` and NEVER serve a stale `Killed` mutant cache hit!
        // ------------------------------------------------------------------
        {
            let forbid_x =
                EdgeMap::unified(PathMap::identity().with_leaf_rule(&SlotPath::single("x"), None));
            let id_em = EdgeMap::identity();

            // (a) Phase-2 `LateBound` firewall swap
            let mut d1 = parse_tx_sexpr(
                r#"(:tx
                  (:extend P1 (:introduce ok1 : :U64 = 1))
                  (:extend P2 (:introduce ok2 : :U64 = 2))
                  (:introduce META.mutant.add_p1_x : :Str
                    = "(:mutant (:expect-qtt) (:extend P1 (:introduce x : :U64 = 42)))"))"#,
            )
            .unwrap()
            .delta;
            let mut sub1 = SpecDelta::default();
            sub1.add_parents.push(ParentEdge::late_bound_mapped(
                1,
                SlotPath::single("P1"),
                forbid_x.clone(),
            ));
            sub1.add_parents.push(ParentEdge::late_bound_mapped(
                1,
                SlotPath::single("P2"),
                id_em.clone(),
            ));
            d1.clauses.push(glam_obj::SlotClause::new(
                SlotPath::single("Sub"),
                glam_obj::ClauseKind::Extend(sub1),
            ));
            db.create_project("r10_fw_swap_1", None).unwrap();
            let c1 = db
                .commit_delta_on_ref("r10_fw_swap_1", "head", d1, "t", "forbid on P1")
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "r10_fw_swap_1", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R10-S5-02a setup: forbidding x on P1 must kill introducing P1.x ({r1:?})"
            );

            // Project 2 swaps the `EdgeMap`s: `P1` gets `id`, `P2` gets `forbid x`!
            let mut d2 = parse_tx_sexpr(
                r#"(:tx
                  (:extend P1 (:introduce ok1 : :U64 = 1))
                  (:extend P2 (:introduce ok2 : :U64 = 2))
                  (:introduce META.mutant.add_p1_x : :Str
                    = "(:mutant (:expect-qtt) (:extend P1 (:introduce x : :U64 = 42)))"))"#,
            )
            .unwrap()
            .delta;
            let mut sub2 = SpecDelta::default();
            sub2.add_parents.push(ParentEdge::late_bound_mapped(
                1,
                SlotPath::single("P1"),
                id_em.clone(),
            ));
            sub2.add_parents.push(ParentEdge::late_bound_mapped(
                1,
                SlotPath::single("P2"),
                forbid_x.clone(),
            ));
            d2.clauses.push(glam_obj::SlotClause::new(
                SlotPath::single("Sub"),
                glam_obj::ClauseKind::Extend(sub2),
            ));
            db.create_project("r10_fw_swap_2", None).unwrap();
            let c2 = db
                .commit_delta_on_ref("r10_fw_swap_2", "head", d2, "t", "forbid on P2")
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "r10_fw_swap_2", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R10-S5-02a: swapping LateBound firewalls MUST invalidate stale Killed cache ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R10-S5-02a: must not hit stale cache");

            // (b) Phase-1 `Static` MRO firewall swap across distinct static parents:
            // Proj A mounts `M1` with `forbid_z_refs` and `M2` with `id`; Proj B swaps them!
            let forbid_z_refs = EdgeMap::split(
                PathMap::identity(),
                PathMap::identity().with_leaf_rule(&SlotPath::single("z"), None),
            );
            let mut m1_node = SpecNode::new();
            m1_node.clauses.extend(
                parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let m1_sh =
                glam_hash::SpecHash::from_content_hash(db.put_single_spec(&m1_node).unwrap());
            let mut m2_node = SpecNode::new();
            m2_node.clauses.extend(
                parse_tx_sexpr("(:tx (:introduce b : :U64 = 2))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let m2_sh =
                glam_hash::SpecHash::from_content_hash(db.put_single_spec(&m2_node).unwrap());

            let mut sa = SpecDelta::default();
            sa.add_parents
                .push(ParentEdge::mapped(m1_sh.clone(), forbid_z_refs.clone()));
            sa.add_parents
                .push(ParentEdge::mapped(m2_sh.clone(), id_em.clone()));
            let mut sb = SpecDelta::default();
            sb.add_parents.push(ParentEdge::mapped(m1_sh, id_em));
            sb.add_parents
                .push(ParentEdge::mapped(m2_sh, forbid_z_refs));
            db.create_project("r10_static_fw_a", None).unwrap();
            let ca = db
                .commit_delta_on_ref("r10_static_fw_a", "head", sa, "t", "static fw A")
                .unwrap();
            db.create_project("r10_static_fw_b", None).unwrap();
            let cb = db
                .commit_delta_on_ref("r10_static_fw_b", "head", sb, "t", "static fw B")
                .unwrap();
            let oa = db.resolve_commit(&ca).unwrap();
            let ob = db.resolve_commit(&cb).unwrap();
            assert_ne!(
                oa.firewall_digest, ob.firewall_digest,
                "R10-S5-02b: swapping Phase-1 Static MRO EdgeMaps across distinct parents MUST change firewall_digest"
            );
        }

        // ------------------------------------------------------------------
        // R10-S5-03 (HIGH): Diamond `LateBound` sibling prototypes (`Base -> P1, P2 -> Child`
        // with `Child.x = 99`): adding/removing an override on `P1.x` (even to the SAME
        // value `1` as `Base.x`!) MUST invalidate `mutate_commit_laws` cache for a mutant
        // overriding `P2.x = 2`, while unrelated `Base.unrelated` edits STILL hit cache!
        // ------------------------------------------------------------------
        {
            // Project 1: `P1` overrides `x = 3` -> mutant overriding `P2.x = 2` is Killed (`DiamondConflict`).
            db.create_project("r10_sib_1", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r10_sib_1",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Base
                            (:introduce x : :U64 = 1)
                            (:introduce unrelated : :U64 = 10))
                          (:extend P1 (:add-parent ^Base) (:override x = 3))
                          (:extend P2 (:add-parent ^Base))
                          (:extend Child
                            (:add-parent ^P1)
                            (:add-parent ^P2)
                            (:override x = 99))
                          (:introduce META.mutant.ov_p2 : :Str
                            = "(:mutant (:expect-qtt) (:extend P2 (:override x = 2)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "diamond with P1.x=3",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r10_sib_1", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R10-S5-03 setup: P1.x=3 + mutant P2.x=2 must be Killed ({r1:?})"
            );

            // Project 2: `P1` does NOT override `x` -> mutant overriding `P2.x = 2` MUST Survive!
            db.create_project("r10_sib_2", None).unwrap();
            let c2 = db
                .commit_delta_on_ref(
                    "r10_sib_2",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Base
                            (:introduce x : :U64 = 1)
                            (:introduce unrelated : :U64 = 10))
                          (:extend P1 (:add-parent ^Base))
                          (:extend P2 (:add-parent ^Base))
                          (:extend Child
                            (:add-parent ^P1)
                            (:add-parent ^P2)
                            (:override x = 99))
                          (:introduce META.mutant.ov_p2 : :Str
                            = "(:mutant (:expect-qtt) (:extend P2 (:override x = 2)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "diamond without P1.x override",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r10_sib_2", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R10-S5-03: removing P1.x override MUST invalidate stale Killed cache ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R10-S5-03: must not hit stale Killed cache");

            // Project 3: `P1` overrides `x = 1` (EXACT SAME value as `Base.x = 1`!) ->
            // mutant overriding `P2.x = 2` STILL produces `DiamondConflict` (Killed!), MUST NOT
            // reuse Project 2's `Survived` cache hit!
            db.create_project("r10_sib_3", None).unwrap();
            let c3 = db
                .commit_delta_on_ref(
                    "r10_sib_3",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Base
                            (:introduce x : :U64 = 1)
                            (:introduce unrelated : :U64 = 10))
                          (:extend P1 (:add-parent ^Base) (:override x = 1))
                          (:extend P2 (:add-parent ^Base))
                          (:extend Child
                            (:add-parent ^P1)
                            (:add-parent ^P2)
                            (:override x = 99))
                          (:introduce META.mutant.ov_p2 : :Str
                            = "(:mutant (:expect-qtt) (:extend P2 (:override x = 2)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "diamond with same-value P1.x=1 override",
                )
                .unwrap();
            let r3 = db.mutate_commit_laws(&c3, "r10_sib_3", timeout).unwrap();
            assert_eq!(
                r3.killed, 1,
                "R10-S5-03b: same-value P1.x=1 override MUST invalidate Project 2 Survived cache ({r3:?})"
            );
            assert_eq!(
                r3.cached, 0,
                "R10-S5-03b: must not hit stale Survived cache"
            );

            // Unrelated edit on `Base.unrelated = 20` in `r10_sib_2` MUST STILL hit cache!
            let c2_unrel = db
                .commit_delta_on_ref(
                    "r10_sib_2",
                    "head",
                    parse_tx_sexpr("(:tx (:extend Base (:override unrelated = 20)))")
                        .unwrap()
                        .delta,
                    "t",
                    "unrelated Base edit",
                )
                .unwrap();
            let r2_unrel = db
                .mutate_commit_laws(&c2_unrel, "r10_sib_2", timeout)
                .unwrap();
            assert_eq!(
                r2_unrel.cached, 1,
                "R10-S5-03: unrelated Base.unrelated edit MUST still reuse mutant cache ({r2_unrel:?})"
            );
        }

        // ------------------------------------------------------------------
        // R10-S5-04 (HIGH): `compute_local_mutant_law_hash` MUST hash `impl_deps`
        // on `Abstract`/`DataDecl`/`StructDecl` so single-project edits toggling
        // `(:unfold Box)` against an `:opaque` mutant invalidate the mutant cache!
        // ------------------------------------------------------------------
        {
            db.create_project("r10_impldeps", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r10_impldeps",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:data Box () (Mk))
                          (:abstract x : (:pi ($b : Box) (:match $b (:unfold Box) (:Type 0) (:arm Mk () :U64))))
                          (:introduce helper : :U64 = 1)
                          (:introduce META.mutant.make_opaque : :Str
                            = "(:mutant (:expect-qtt) (:remove-tree Box) (:data :opaque Box () (Mk)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 abstract with unfold Box",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r10_impldeps", timeout).unwrap();
            assert_eq!(
                r1.survived, 1,
                "R10-S5-04 setup: x with (:unfold Box) allows making Box :opaque -> Survived ({r1:?})"
            );

            // Unrelated edit (`helper = 2`) MUST still hit cache!
            let c_unrel = db
                .commit_delta_on_ref(
                    "r10_impldeps",
                    "head",
                    parse_tx_sexpr("(:tx (:override helper = 2))")
                        .unwrap()
                        .delta,
                    "t",
                    "unrelated helper edit",
                )
                .unwrap();
            let r_unrel = db
                .mutate_commit_laws(&c_unrel, "r10_impldeps", timeout)
                .unwrap();
            assert_eq!(
                r_unrel.cached, 1,
                "R10-S5-04: unrelated helper edit must hit cache ({r_unrel:?})"
            );

            // Now drop `(:unfold Box)` from `x` in a fresh commit (identical `contract` AST,
            // ONLY `impl_deps` changed from `{Box}` to `{}`!).
            let c2 = db
                .commit_delta_on_ref(
                    "r10_impldeps",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:remove x)
                          (:abstract x : (:pi ($b : Box) (:match $b Box (:Type 0) (:arm Mk () :U64)))))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2 abstract without unfold Box",
                )
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r10_impldeps", timeout).unwrap();
            assert_eq!(
                r2.killed, 1,
                "R10-S5-04: dropping (:unfold Box) on Abstract MUST invalidate stale Survived cache -> Killed ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R10-S5-04: must not hit stale Survived cache");

            // Also verify `StructDecl` `impl_deps` invalidation in a single project!
            db.create_project("r10_impldeps_struct", None).unwrap();
            let cs1 = db
                .commit_delta_on_ref(
                    "r10_impldeps_struct",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:data Box () (Mk))
                          (:struct Wrap (f : (:pi ($b : ^Box) (:match $b (:unfold ^Box) (:Type 0) (:arm Mk () :U64)))))
                          (:introduce META.mutant.make_opaque : :Str
                            = "(:mutant (:expect-qtt) (:remove-tree Box) (:data :opaque Box () (Mk)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 struct with unfold Box",
                )
                .unwrap();
            let rs1 = db
                .mutate_commit_laws(&cs1, "r10_impldeps_struct", timeout)
                .unwrap();
            assert_eq!(
                rs1.survived, 1,
                "R10-S5-04b setup: StructDecl with (:unfold Box) survives ({rs1:?})"
            );
            let cs2 = db
                .commit_delta_on_ref(
                    "r10_impldeps_struct",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:remove-tree Wrap)
                          (:struct Wrap (f : (:pi ($b : ^Box) (:match $b ^Box (:Type 0) (:arm Mk () :U64))))))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v2 struct without unfold Box",
                )
                .unwrap();
            let rs2 = db
                .mutate_commit_laws(&cs2, "r10_impldeps_struct", timeout)
                .unwrap();
            assert_eq!(
                rs2.killed, 1,
                "R10-S5-04b: dropping (:unfold Box) on StructDecl MUST invalidate stale Survived cache -> Killed ({rs2:?})"
            );
            assert_eq!(
                rs2.cached, 0,
                "R10-S5-04b: must not hit stale Survived cache"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r11_s5_latebound_schema_reads_removetree_and_custom_proof() {
        use glam_obj::sexpr::parse_tx_sexpr;

        let home = temp_home("audit_r11_s5");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_millis(500);

        // ------------------------------------------------------------------
        // R11-S5-01 (HIGH): `compute_mutant_qtt_cone` MUST climb from
        // `LateBound`-propagated child slots (`Child.Sub.B`) to their owning
        // nested `:data`/`:struct` schema (`Child.Sub`) and dependents (`use_child`).
        // ------------------------------------------------------------------
        {
            db.create_project("r11_nested_schema", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r11_nested_schema",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Mixin (:introduce ok : :U64 = 1))
                          (:extend Child (:add-parent ^Mixin) (:data Sub () (A)))
                          (:introduce use_child : (:pi ($s : Child.Sub) :U64)
                            = (:lam ($s : Child.Sub) (:match $s Child.Sub :U64 (:arm A () 1))))
                          (:introduce META.mutant.add_ctor : :Str
                            = "(:mutant (:expect-qtt) (:extend Mixin (:extend Sub (:introduce B : (:ctor)))))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 non-exhaustive match on Child.Sub",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "r11_nested_schema", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R11-S5-01 setup: adding Mixin.Sub.B must break use_child -> Killed ({r1:?})"
            );

            // Commit 2 removes the exhaustive match on `Child.Sub` -> mutant now Survives!
            let c2 = db
                .commit_delta_on_ref(
                    "r11_nested_schema",
                    "head",
                    parse_tx_sexpr("(:tx (:override use_child = (:lam ($s : Child.Sub) 1)))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2 ignore Child.Sub",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "r11_nested_schema", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R11-S5-01: changing use_child MUST invalidate stale Killed cache ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R11-S5-01: must not hit stale cache");
        }

        // ------------------------------------------------------------------
        // R11-S5-02 (HIGH): `compute_mutant_qtt_cone` MUST propagate `delta_reads`
        // forward through `late_bound_rev` so open-recursion inheritor overrides
        // (`Sub.helper`) invalidate the mutant cache.
        // ------------------------------------------------------------------
        {
            db.create_project("r11_late_reads", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r11_late_reads",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend Proto
                            (:introduce x : :U64 = 1)
                            (:introduce helper : :U64 = 10))
                          (:extend Sub
                            (:add-parent ^Proto)
                            (:replace helper : :Bool = :true))
                          (:introduce META.mutant.use_helper : :Str
                            = "(:mutant (:expect-qtt) (:extend Proto (:override x = helper)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 Sub.helper is Bool",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "r11_late_reads", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R11-S5-02 setup: Sub.x = Sub.helper (:Bool != :U64) must be Killed ({r1:?})"
            );

            let c2 = db
                .commit_delta_on_ref(
                    "r11_late_reads",
                    "head",
                    parse_tx_sexpr("(:tx (:extend Sub (:replace helper : :U64 = 20)))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2 Sub.helper is U64",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "r11_late_reads", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R11-S5-02: fixing Sub.helper type MUST invalidate stale Killed cache ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R11-S5-02: must not hit stale cache");
        }

        // ------------------------------------------------------------------
        // R11-S5-03 (HIGH): `compute_mutant_qtt_cone` MUST seed `RemoveTree`
        // prefixes from `obj.slot_provenance.keys()` as well as `obj.slots.keys()`
        // so already-`Removed` slots under `P` invalidate `(:remove-tree P)` cache!
        // ------------------------------------------------------------------
        {
            db.create_project("r11_rm_prov", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r11_rm_prov",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce P.y : :U64 = 1)
                          (:introduce META.mutant.rm_p : :Str
                            = "(:mutant (:expect-qtt) (:remove-tree P))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 only P.y",
                )
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r11_rm_prov", timeout).unwrap();
            assert_eq!(
                r1.survived, 1,
                "R11-S5-03 setup: (:remove-tree P) cleanly removes P.y -> Survived ({r1:?})"
            );

            // Add `P.x` then remove `P.x` so `P.x` is `SlotOutcome::Removed` (in `slot_provenance` only).
            db.commit_delta_on_ref(
                "r11_rm_prov",
                "head",
                parse_tx_sexpr("(:tx (:introduce P.x : :U64 = 2))")
                    .unwrap()
                    .delta,
                "t",
                "v2 add P.x",
            )
            .unwrap();
            let c3 = db
                .commit_delta_on_ref(
                    "r11_rm_prov",
                    "head",
                    parse_tx_sexpr("(:tx (:remove P.x))").unwrap().delta,
                    "t",
                    "v3 remove P.x",
                )
                .unwrap();
            let r3 = db.mutate_commit_laws(&c3, "r11_rm_prov", timeout).unwrap();
            assert_eq!(
                r3.killed, 1,
                "R11-S5-03: already-Removed P.x under (:remove-tree P) triggers RemoveUndefined -> Killed ({r3:?})"
            );
            assert_eq!(r3.cached, 0, "R11-S5-03: must not hit stale Survived cache");
        }

        // ------------------------------------------------------------------
        // R11-S5-04 (HIGH): `compute_local_mutant_law_hash` MUST hash
        // `full_eval_cone_hash` for non-`*.META.proof.*` targets of
        // `(:expect-proof ...)` and `(:expect-vc ...)`.
        // ------------------------------------------------------------------
        {
            db.create_project("r11_custom_proof", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r11_custom_proof",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:introduce x : :U64 = 5)
                          (:introduce limit : :U64 = 10)
                          (:introduce my_law : :Str
                            = (:str.concat "(vc \"bound\" (goal (= "
                                (:str.concat (:str.from-u64 x)
                                  (:str.concat " " (:str.concat (:str.from-u64 limit) ")))")))))
                          (:introduce META.mutant.bump_x : :Str
                            = "(:mutant (:expect-proof my_law) (:override x = 50))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 limit=10",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "r11_custom_proof", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R11-S5-04 setup: (= 50 10) is refuted -> Killed ({r1:?})"
            );

            let c2 = db
                .commit_delta_on_ref(
                    "r11_custom_proof",
                    "head",
                    parse_tx_sexpr("(:tx (:override limit = 50))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2 limit=50",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "r11_custom_proof", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R11-S5-04: setting limit to 50 MUST invalidate stale Killed cache on custom proof slot ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R11-S5-04: must not hit stale Killed cache");
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r12_s5_orphan_schema_cone_and_inconclusive_sat() {
        use glam_obj::parse_tx_sexpr;
        let home = temp_home("r12_s5");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_secs(5);

        // ------------------------------------------------------------------
        // R12-S5-01 (HIGH): Pre-existing orphan `:ctor` / `:field` clauses MUST
        // enter `compute_mutant_qtt_cone` (plus their transitive deps) and hash
        // their field payloads into `slot_provenance` so editing an orphan or
        // its referenced type invalidates stale `Killed`/`Survived` cache hits!
        // ------------------------------------------------------------------
        {
            db.create_project("r12_orphan_ctor", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "r12_orphan_ctor",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:extend D (:introduce A : (:ctor ($ 42))))
                          (:introduce META.mutant.mk_data : :Str
                            = "(:mutant (:expect-qtt) (:data D () (B)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 bad orphan ctor",
                )
                .unwrap();
            let r1 = db
                .mutate_commit_laws(&c1, "r12_orphan_ctor", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R12-S5-01a setup: assembling DataDecl D with orphan A(42) fails QTT -> Killed ({r1:?})"
            );

            let c2 = db
                .commit_delta_on_ref(
                    "r12_orphan_ctor",
                    "head",
                    parse_tx_sexpr("(:tx (:extend D (:replace A : (:ctor ($ :U64)))))")
                        .unwrap()
                        .delta,
                    "t",
                    "v2 valid orphan ctor",
                )
                .unwrap();
            let r2 = db
                .mutate_commit_laws(&c2, "r12_orphan_ctor", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R12-S5-01a: fixing orphan D.A to ($ :U64) MUST invalidate stale Killed cache ({r2:?})"
            );
            assert_eq!(r2.cached, 0, "R12-S5-01a: must not hit stale Killed cache");

            // (b) Orphan referencing an edited type `T`:
            db.create_project("r12_orphan_dep", None).unwrap();
            let d1 = db
                .commit_delta_on_ref(
                    "r12_orphan_dep",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                          (:struct :linear LinTok (v : :U64))
                          (:introduce T : (:Type 0 :linear) = LinTok)
                          (:extend D (:introduce A : (:ctor ($ ^T))))
                          (:introduce META.mutant.mk_data : :Str
                            = "(:mutant (:expect-qtt) (:data D () (B)))"))"#,
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "v1 T=LinTok",
                )
                .unwrap();
            let rd1 = db
                .mutate_commit_laws(&d1, "r12_orphan_dep", timeout)
                .unwrap();
            assert_eq!(
                rd1.killed, 1,
                "R12-S5-01b setup: unrestricted DataDecl D with linear orphan field T=LinTok fails QTT -> Killed ({rd1:?})"
            );

            let d2 = db
                .commit_delta_on_ref(
                    "r12_orphan_dep",
                    "head",
                    parse_tx_sexpr("(:tx (:override T = :U64))").unwrap().delta,
                    "t",
                    "v2 T=U64",
                )
                .unwrap();
            let rd2 = db
                .mutate_commit_laws(&d2, "r12_orphan_dep", timeout)
                .unwrap();
            assert_eq!(
                rd2.survived, 1,
                "R12-S5-01b: editing T referenced by orphan D.A MUST invalidate stale Killed cache ({rd2:?})"
            );
            assert_eq!(rd2.cached, 0, "R12-S5-01b: must not hit stale Killed cache");
        }

        // ------------------------------------------------------------------
        // R12-S5-02 (HIGH): Inconclusive Tier-2 bit-blast / SAT timeout MUST NOT
        // be treated as `MutantOutcome::Killed`, MUST fail `all_caught()`, and
        // MUST NOT poison `cache.sqlite`!
        // ------------------------------------------------------------------
        {
            db.create_project("r12_inconclusive_sat", None).unwrap();
            let mut ops = String::new();
            for i in 0..55u64 {
                ops.push_str(&format!(" (ld t1 a0 {}) (add t0 t0 t1)", i * 8));
            }
            // 55 distinct memory reads exceed `BitBlastLimits::default().max_array_reads == 48`,
            // and `(post (aligned t0 2))` bypasses Tier 1 so Tier 2 returns `Inconclusive`
            // (`ArrayReadLimitExceeded`).
            let proof_str = format!(
                "(hoare-prog \"many_loads\" (pre (aligned a0 8)) (ops{ops}) (post (aligned t0 2)))"
            );
            let escaped_goal = proof_str.replace('\\', "\\\\").replace('"', "\\\"");
            let tx_src = format!(
                r#"(:tx
                  (:introduce k : :U64 = 1)
                  (:introduce META.proof.law : :Str = "{escaped_goal}")
                  (:introduce META.mutant.equiv : :Str
                    = "(:mutant (:expect-proof META.proof.law) (:override k = 2))")
                  (:introduce META.mutant.exact : :Str
                    = "(:mutant (:expect-vc META.proof.law \"many_loads::post_0\") (:override k = 3))"))"#
            );
            let c = db
                .commit_delta_on_ref(
                    "r12_inconclusive_sat",
                    "head",
                    parse_tx_sexpr(&tx_src).unwrap().delta,
                    "t",
                    "inconclusive bitblast vc",
                )
                .unwrap();
            let root_spec = db.get_commit(&c).unwrap().root_spec;

            // (a) Local Tier 1+2 solver without external SMT: 55 reads hits `ArrayReadLimitExceeded`.
            let rep1 = db
                .mutate_spec_laws_with_solver(
                    &root_spec,
                    "r12_inconclusive_sat",
                    timeout,
                    glam_solver::local_lrat_solver,
                )
                .unwrap();
            assert_eq!(
                rep1.killed, 0,
                "R12-S5-02a: bit-blast limit skip MUST NOT be reported as Killed ({rep1:?})"
            );
            assert_eq!(
                rep1.inconclusive, 2,
                "R12-S5-02a: both expect-proof and expect-vc MUST report Inconclusive ({rep1:?})"
            );
            assert!(
                !rep1.all_caught(),
                "R12-S5-02a: inconclusive solver result MUST fail all_caught() ({rep1:?})"
            );
            // Must NOT poison persistent cache on a second run!
            let rep2 = db
                .mutate_spec_laws_with_solver(
                    &root_spec,
                    "r12_inconclusive_sat",
                    timeout,
                    glam_solver::local_lrat_solver,
                )
                .unwrap();
            assert_eq!(
                rep2.cached, 0,
                "R12-S5-02a: inconclusive outcome MUST NOT be cached in cache.sqlite ({rep2:?})"
            );

            // (b) Solver timeout (`VerifyOutcome::Inconclusive { timed_out: true }`):
            struct AlwaysTimeoutSolver;
            impl glam_verify::SolverBackend for AlwaysTimeoutSolver {
                fn name(&self) -> &'static str {
                    "mock-timeout-solver"
                }
                fn solve(&self, vc: &VerificationCondition) -> glam_verify::VerifyOutcome {
                    glam_verify::VerifyOutcome::Inconclusive {
                        vc_name: vc.name.clone(),
                        reason: "SAT discovery timed out".into(),
                        timed_out: true,
                    }
                }
            }
            let rt1 = db
                .mutate_spec_laws_with_solver(&root_spec, "r12_inconclusive_sat", timeout, |_| {
                    AlwaysTimeoutSolver
                })
                .unwrap();
            assert_eq!(
                rt1.killed, 0,
                "R12-S5-02b: SAT timeout MUST NOT be reported as Killed ({rt1:?})"
            );
            assert_eq!(
                rt1.timed_out, 2,
                "R12-S5-02b: SAT timeout MUST be reported as TimedOut ({rt1:?})"
            );
            assert!(
                !rt1.all_caught(),
                "R12-S5-02b: timed-out solver result MUST fail all_caught() ({rt1:?})"
            );
            let rt2 = db
                .mutate_spec_laws_with_solver(&root_spec, "r12_inconclusive_sat", timeout, |_| {
                    AlwaysTimeoutSolver
                })
                .unwrap();
            assert_eq!(
                rt2.cached, 0,
                "R12-S5-02b: timed-out outcome MUST NOT be cached in cache.sqlite ({rt2:?})"
            );
            assert_eq!(rep2.killed, 0);
            assert!(!rep2.all_caught());
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r13_s5_orphan_schema_sentinel_strip() {
        use glam_obj::sexpr::parse_tx_sexpr;
        let home = temp_home("r13_s5_orphan_sentinel");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_secs(10);

        // V1: `Inner` struct has `(x : :U64) (y : :U64)`.
        // Orphan `CtorField` `D.A` references `@new:Inner` with `deps: []` (valid wire `SpecNode`!).
        let mut d1 = parse_tx_sexpr(
            r#"(:tx
              (:struct Inner (x : :U64) (y : :U64))
              (:introduce META.mutant.mk_data : :Str
                = "(:mutant (:expect-qtt) (:data D () (B)))"))"#,
        )
        .unwrap()
        .delta;
        let orphan_fty = ObjTerm::eq(
            ObjTerm::u64_ty(),
            ObjTerm::proj(
                ObjTerm::NewStruct {
                    schema: SchemaRef::single("Inner"),
                    fields: vec![("x".into(), ObjTerm::u64_val(1))],
                },
                "x",
            ),
            ObjTerm::u64_val(1),
        );
        d1.clauses.push(glam_obj::SlotClause::new(
            SlotPath::from_dotted("D.A"),
            glam_obj::ClauseKind::Introduce {
                contract: ObjTerm::type_u(0),
                body: glam_obj::SlotBody::CtorField {
                    fields: vec![(glam_kernel::Usage::Zero, orphan_fty)],
                    ret_indices: vec![],
                    deps: vec![],
                },
            },
        ));
        db.create_project("r13_orphan_sentinel", None).unwrap();
        let c1 = db
            .commit_delta_on_ref("r13_orphan_sentinel", "head", d1, "t", "v1 two-field Inner")
            .unwrap();
        let r1 = db
            .mutate_commit_laws(&c1, "r13_orphan_sentinel", timeout)
            .unwrap();
        assert_eq!(
            r1.killed, 1,
            "R13-S5-01 V1 setup: missing field 'y' in @new:Inner MUST kill mutant ({r1:?})"
        );

        // V2: remove `Inner.y` so `@new:Inner { x: 1 }` now lowers and QTT-checks cleanly!
        let d2 = parse_tx_sexpr("(:tx (:extend Inner (:remove y)))")
            .unwrap()
            .delta;
        let c2 = db
            .commit_delta_on_ref("r13_orphan_sentinel", "head", d2, "t", "v2 remove Inner.y")
            .unwrap();
        let r2 = db
            .mutate_commit_laws(&c2, "r13_orphan_sentinel", timeout)
            .unwrap();
        assert_eq!(
            r2.survived, 1,
            "R13-S5-01 V2: removing Inner.y MUST invalidate cache and report Survived ({r2:?})"
        );
        assert_eq!(
            r2.cached, 0,
            "R13-S5-01 V2: must NOT hit stale Killed cache ({r2:?})"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r14_s5_mutant_cache_schema_refs_and_impl_deps() {
        use glam_obj::sexpr::parse_tx_sexpr;
        let home = temp_home("r14_s5_schema_refs_impl_deps");
        let db = GlamDb::open(&home).unwrap();
        let timeout = Duration::from_secs(10);

        // ------------------------------------------------------------------
        // R14-S5-01a (HIGH): Pure S-expr `(:struct S (x : :U64))` + `(:abstract A : S)`
        // + mutant `(:remove S)`. Removing `A` in V2 MUST invalidate Killed cache!
        // ------------------------------------------------------------------
        {
            db.create_project("r14_s5_01a", None).unwrap();
            let d1 = parse_tx_sexpr(
                r#"(:tx
                  (:struct S (x : :U64))
                  (:abstract A : S)
                  (:introduce META.mutant.rm_s : :Str
                    = "(:mutant (:expect-qtt) (:remove S))"))"#,
            )
            .unwrap()
            .delta;
            let c1 = db
                .commit_delta_on_ref("r14_s5_01a", "head", d1, "t", "v1 S + Abstract A:S")
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r14_s5_01a", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R14-S5-01a V1 setup: removing S while A:S exists MUST kill mutant ({r1:?})"
            );

            let d2 = parse_tx_sexpr("(:tx (:remove A))").unwrap().delta;
            let c2 = db
                .commit_delta_on_ref("r14_s5_01a", "head", d2, "t", "v2 remove A")
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r14_s5_01a", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R14-S5-01a V2: removing A MUST invalidate Killed cache and report Survived ({r2:?})"
            );
            assert_eq!(
                r2.cached, 0,
                "R14-S5-01a V2: must NOT hit stale cache ({r2:?})"
            );
        }

        // ------------------------------------------------------------------
        // R14-S5-01b (HIGH): Rewriting `(:abstract A : S)` -> `(:abstract A : (:Record (x :U64)))`
        // yields identical lowered `RecordTy` & `slot_provenance`, yet MUST invalidate Killed cache!
        // ------------------------------------------------------------------
        {
            let home_b = temp_home("r14_s5_01b_inline");
            let db_b = GlamDb::open(&home_b).unwrap();
            db_b.create_project("p_ref", None).unwrap();
            let d1 = parse_tx_sexpr(
                r#"(:tx
                  (:struct S (x : :U64))
                  (:abstract A : S)
                  (:introduce META.mutant.rm_s : :Str
                    = "(:mutant (:expect-qtt) (:remove S))"))"#,
            )
            .unwrap()
            .delta;
            let c1 = db_b
                .commit_delta_on_ref("p_ref", "head", d1, "t", "A:S")
                .unwrap();
            let r1 = db_b.mutate_commit_laws(&c1, "p_ref", timeout).unwrap();
            assert_eq!(r1.killed, 1);

            db_b.create_project("p_inline", None).unwrap();
            let d2 = parse_tx_sexpr(
                r#"(:tx
                  (:struct S (x : :U64))
                  (:abstract A : (:Record (x :U64)))
                  (:introduce META.mutant.rm_s : :Str
                    = "(:mutant (:expect-qtt) (:remove S))"))"#,
            )
            .unwrap()
            .delta;
            let c2 = db_b
                .commit_delta_on_ref("p_inline", "head", d2, "t", "inline RecordTy")
                .unwrap();
            let r2 = db_b.mutate_commit_laws(&c2, "p_inline", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R14-S5-01b: inline RecordTy must NOT reuse Killed cache from A:S ({r2:?})"
            );
            assert_eq!(
                r2.cached, 0,
                "R14-S5-01b: must NOT hit stale cache ({r2:?})"
            );
            let _ = std::fs::remove_dir_all(&home_b);
        }

        // ------------------------------------------------------------------
        // R14-S5-01c (HIGH): `DataDecl` `D` referencing non-nominal `S` + 2-hop
        // non-nominal struct chain `A : T` -> `T.s : ^S` with mutant `(:remove S)`.
        // Removing `D` (or `A`) MUST invalidate Killed cache!
        // ------------------------------------------------------------------
        {
            let home_c = temp_home("r14_s5_01c_data");
            let db_c = GlamDb::open(&home_c).unwrap();
            db_c.create_project("r14_s5_01c_data", None).unwrap();
            let d1 = parse_tx_sexpr(
                r#"(:tx
                  (:struct S (x : :U64))
                  (:data D () (Mk ($ ^S)))
                  (:introduce META.mutant.rm_s : :Str
                    = "(:mutant (:expect-qtt) (:remove S))"))"#,
            )
            .unwrap()
            .delta;
            let c1 = db_c
                .commit_delta_on_ref("r14_s5_01c_data", "head", d1, "t", "v1 D referencing S")
                .unwrap();
            db_c.check_commit(&c1, "r14_s5_01c_data", Some("head"))
                .unwrap();
            let r1 = db_c
                .mutate_commit_laws(&c1, "r14_s5_01c_data", timeout)
                .unwrap();
            assert_eq!(
                r1.killed, 1,
                "R14-S5-01c V1 setup: removing S while D.Mk:^S exists MUST kill mutant ({r1:?})"
            );

            let d2 = parse_tx_sexpr("(:tx (:remove-tree D))").unwrap().delta;
            let c2 = db_c
                .commit_delta_on_ref("r14_s5_01c_data", "head", d2, "t", "v2 remove D")
                .unwrap();
            let r2 = db_c
                .mutate_commit_laws(&c2, "r14_s5_01c_data", timeout)
                .unwrap();
            assert_eq!(
                r2.survived, 1,
                "R14-S5-01c V2: removing D MUST invalidate Killed cache ({r2:?})"
            );
            assert_eq!(
                r2.cached, 0,
                "R14-S5-01c V2: must NOT hit stale cache ({r2:?})"
            );
            let _ = std::fs::remove_dir_all(&home_c);

            // 2-hop non-nominal struct chain: `S <- T <- A`
            let home_2hop = temp_home("r14_s5_01c_2hop");
            let db_2 = GlamDb::open(&home_2hop).unwrap();
            db_2.create_project("p2hop", None).unwrap();
            let h1 = parse_tx_sexpr(
                r#"(:tx
                  (:struct S (x : :U64))
                  (:struct T (s : ^S))
                  (:abstract A : T)
                  (:introduce META.mutant.rm_s : :Str
                    = "(:mutant (:expect-qtt) (:remove S))"))"#,
            )
            .unwrap()
            .delta;
            let hc1 = db_2
                .commit_delta_on_ref("p2hop", "head", h1, "t", "v1 2-hop S<-T<-A")
                .unwrap();
            db_2.check_commit(&hc1, "p2hop", Some("head")).unwrap();
            let hr1 = db_2.mutate_commit_laws(&hc1, "p2hop", timeout).unwrap();
            assert_eq!(hr1.killed, 1, "R14-S5-01c 2-hop V1 must kill ({hr1:?})");
            let h2 = parse_tx_sexpr("(:tx (:remove A))").unwrap().delta;
            let hc2 = db_2
                .commit_delta_on_ref("p2hop", "head", h2, "t", "v2 remove A")
                .unwrap();
            let hr2 = db_2.mutate_commit_laws(&hc2, "p2hop", timeout).unwrap();
            assert_eq!(
                hr2.survived, 1,
                "R14-S5-01c 2-hop V2: removing A must invalidate Killed cache ({hr2:?})"
            );
            assert_eq!(
                hr2.cached, 0,
                "R14-S5-01c 2-hop V2: must not hit stale cache"
            );
            let _ = std::fs::remove_dir_all(&home_2hop);
        }

        // ------------------------------------------------------------------
        // R14-S5-02 (HIGH): Wire `Abstract` with `impl_deps: {k}` + mutant `(:remove k)`.
        // Removing `A` in V2 MUST invalidate Killed cache!
        // ------------------------------------------------------------------
        {
            db.create_project("r14_s5_02", None).unwrap();
            let mut d1 = parse_tx_sexpr(
                r#"(:tx
                  (:introduce k : :U64 = 1)
                  (:introduce META.mutant.rm_k : :Str
                    = "(:mutant (:expect-qtt) (:remove k))"))"#,
            )
            .unwrap()
            .delta;
            d1.clauses.push(glam_obj::SlotClause::new(
                SlotPath::single("A"),
                glam_obj::ClauseKind::Abstract {
                    contract: ObjTerm::type_u(0),
                    deps: vec![glam_obj::ReadDep::Impl {
                        depth: 0,
                        path: SlotPath::single("k"),
                    }],
                },
            ));
            let c1 = db
                .commit_delta_on_ref("r14_s5_02", "head", d1, "t", "v1 Abstract impl_deps k")
                .unwrap();
            let r1 = db.mutate_commit_laws(&c1, "r14_s5_02", timeout).unwrap();
            assert_eq!(
                r1.killed, 1,
                "R14-S5-02 V1 setup: removing k while A has impl_deps k MUST kill mutant ({r1:?})"
            );

            let d2 = parse_tx_sexpr("(:tx (:remove A))").unwrap().delta;
            let c2 = db
                .commit_delta_on_ref("r14_s5_02", "head", d2, "t", "v2 remove A")
                .unwrap();
            let r2 = db.mutate_commit_laws(&c2, "r14_s5_02", timeout).unwrap();
            assert_eq!(
                r2.survived, 1,
                "R14-S5-02 V2: removing A MUST invalidate Killed cache ({r2:?})"
            );
            assert_eq!(
                r2.cached, 0,
                "R14-S5-02 V2: must NOT hit stale cache ({r2:?})"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_h1_h2_h4_db_regressions() {
        use glam_obj::parse_tx_sexpr;
        use std::sync::{Arc, Barrier};

        let home = temp_home("h1_h2_h4");
        let db = GlamDb::open(&home).unwrap();

        // H1: typed enums & string parsers roundtrip cleanly.
        for &c in CacheCategory::ALL {
            assert_eq!(CacheCategory::parse(c.as_str()), Some(c));
        }
        assert_eq!(CacheCategory::parse("bogus"), None);
        for p in [
            LandPolicy::StrictCas,
            LandPolicy::Tier1Only,
            LandPolicy::AutoRebase,
        ] {
            assert_eq!(LandPolicy::parse(p.as_str()), Some(p));
        }
        assert_eq!(
            BundleRecordTag::from_u8(0x01),
            Some(BundleRecordTag::Envelope)
        );
        assert_eq!(
            BundleRecordTag::from_u8(0x02),
            Some(BundleRecordTag::RefHint)
        );
        assert_eq!(BundleRecordTag::from_u8(0x03), None);

        // H2: depth-200 WitnessPayload roundtrips cleanly across unified MAX_VC_AST_DEPTH = 256!
        let mut e200 = SymExpr::Const(1);
        for _ in 0..200 {
            e200 = SymExpr::Add(Box::new(e200), Box::new(SymExpr::Const(1)));
        }
        let vc200 = VerificationCondition::new("d200", vec![], Pred::Eq(e200, SymExpr::Const(0)));
        let wit = WitnessPayload {
            claimed_goal: vc200.goal_hash(),
            vc: vc200,
            backend: "test".into(),
            witness_trace: "ok".into(),
        };
        let env = pack_witness_envelope(&wit, HashAlg::Blake3_256);
        assert_eq!(unpack_witness_envelope(&env).unwrap(), wit);

        // R12-S5-L2: concurrent `create_project` on same name succeeds for EXACTLY 1 thread!
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let h = home.clone();
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let tdb = GlamDb::open(&h).unwrap();
                b.wait();
                tdb.create_project("race_proj", None).is_ok()
            }));
        }
        let successes: usize = handles
            .into_iter()
            .map(|h| usize::from(h.join().unwrap()))
            .sum();
        assert_eq!(
            successes, 1,
            "R12-S5-L2: concurrent create_project must atomically succeed for exactly one caller"
        );

        // R12-S5-L3: `land_draft` targeting another draft preserves `target_entry.base_commit`!
        let base_c = db.create_project("draft_target", None).unwrap();
        let parent_draft = db.open_draft("draft_target", "parent", "head").unwrap();
        assert_eq!(parent_draft.base_commit, Some(base_c.clone()));
        let _child_draft = db
            .open_draft("draft_target", "child", "wip/parent")
            .unwrap();
        let d_child = parse_tx_sexpr("(:tx (:introduce x : :U64 = 42))")
            .unwrap()
            .delta;
        db.commit_delta_on_ref("draft_target", "wip/child", d_child, "t", "add x")
            .unwrap();
        let out = db
            .land_draft(
                "draft_target",
                "wip/child",
                "wip/parent",
                LandPolicy::AutoRebase,
            )
            .unwrap();
        assert!(matches!(out, LandOutcome::FastForward { .. }));
        let parent_after = db.get_ref("draft_target", "wip/parent").unwrap().unwrap();
        assert_eq!(
            parent_after.base_commit,
            Some(base_c.clone()),
            "R12-S5-L3: FastForward land into a draft target must preserve target_entry.base_commit"
        );

        // Also verify Tier1Commuted into a draft target preserves `base_commit`!
        let _child2 = db
            .open_draft("draft_target", "child2", "wip/parent")
            .unwrap();
        let d_parent = parse_tx_sexpr("(:tx (:introduce p_only : :U64 = 1))")
            .unwrap()
            .delta;
        db.commit_delta_on_ref("draft_target", "wip/parent", d_parent, "t", "parent edit")
            .unwrap();
        let d_c2 = parse_tx_sexpr("(:tx (:introduce c_only : :U64 = 2))")
            .unwrap()
            .delta;
        db.commit_delta_on_ref("draft_target", "wip/child2", d_c2, "t", "child2 edit")
            .unwrap();
        let out2 = db
            .land_draft(
                "draft_target",
                "wip/child2",
                "wip/parent",
                LandPolicy::AutoRebase,
            )
            .unwrap();
        assert!(matches!(out2, LandOutcome::Tier1Commuted { .. }));
        let parent_after2 = db.get_ref("draft_target", "wip/parent").unwrap().unwrap();
        assert_eq!(
            parent_after2.base_commit,
            Some(base_c),
            "R12-S5-L3: Tier1Commuted land into a draft target must preserve target_entry.base_commit"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r15_s5_tier2_base_commit_and_trailing_slash_symlink() {
        use glam_eval::EvalConfig;
        use glam_obj::{SlotPath, parse_tx_sexpr};

        let home = temp_home("audit_r15_s5");
        let db = GlamDb::open(&home).unwrap();

        // R15-S5-01: Tier-2 Re-Verified `land_draft` into a draft target must preserve
        // `target_entry.base_commit` so subsequent landing of the parent draft does not drop commits.
        let c0_delta = parse_tx_sexpr("(:tx (:introduce a : :U64 = 1) (:introduce b : :U64 = 2))")
            .unwrap()
            .delta;
        let _init = db.create_project("nested_t2", None).unwrap();
        let c0 = db
            .commit_delta_on_ref("nested_t2", "head", c0_delta, "t", "C0 init")
            .unwrap();
        let parent_entry = db.open_draft("nested_t2", "parent", "head").unwrap();
        assert_eq!(parent_entry.base_commit, Some(c0.clone()));

        let c1_delta = parse_tx_sexpr("(:tx (:override a = 10))").unwrap().delta;
        db.commit_delta_on_ref("nested_t2", "wip/parent", c1_delta, "t", "C1 a=10")
            .unwrap();
        let _child_entry = db.open_draft("nested_t2", "child", "wip/parent").unwrap();
        let c2_delta = parse_tx_sexpr("(:tx (:override b = (:unfold a)))")
            .unwrap()
            .delta;
        db.commit_delta_on_ref("nested_t2", "wip/child", c2_delta, "t", "C2 b=unfold a")
            .unwrap();
        let c3_delta = parse_tx_sexpr("(:tx (:override a = 20))").unwrap().delta;
        db.commit_delta_on_ref("nested_t2", "wip/parent", c3_delta, "t", "C3 a=20")
            .unwrap();

        let out_child = db
            .land_draft(
                "nested_t2",
                "wip/child",
                "wip/parent",
                LandPolicy::AutoRebase,
            )
            .unwrap();
        assert!(
            matches!(out_child, LandOutcome::Tier2Reverified { .. }),
            "expected Tier2Reverified for child -> parent, got {out_child:?}"
        );
        let parent_after = db.get_ref("nested_t2", "wip/parent").unwrap().unwrap();
        assert_eq!(
            parent_after.base_commit,
            Some(c0.clone()),
            "R15-S5-01: Tier2Reverified land into a draft target must preserve target_entry.base_commit"
        );

        let out_parent = db
            .land_draft("nested_t2", "wip/parent", "head", LandPolicy::AutoRebase)
            .unwrap();
        assert!(
            matches!(out_parent, LandOutcome::FastForward { .. }),
            "expected FastForward for parent -> head, got {out_parent:?}"
        );
        let head_entry = db.get_ref("nested_t2", "head").unwrap().unwrap();
        let head_commit = db.get_commit(&head_entry.commit_hash).unwrap();
        let a_val = db
            .eval_spec_slot(
                &head_commit.root_spec,
                &SlotPath::single("a"),
                EvalConfig::default(),
            )
            .unwrap();
        let b_val = db
            .eval_spec_slot(
                &head_commit.root_spec,
                &SlotPath::single("b"),
                EvalConfig::default(),
            )
            .unwrap();
        assert_eq!(
            a_val,
            glam_eval::Value::Int(glam_kernel::IntKind::U64, 20),
            "R15-S5-01: parent commits C1/C3 (a=20) must not be dropped"
        );
        assert_eq!(
            b_val,
            glam_eval::Value::Int(glam_kernel::IntKind::U64, 20),
            "R15-S5-01: b must observe a=20"
        );

        // R15-S5-03: Trailing `/` or `/.` on symlink `out_dir` must NOT bypass `lstat(2)` guard.
        #[cfg(unix)]
        {
            let art_delta =
                parse_tx_sexpr(r#"(:tx (:introduce asm.result : :Bytes = #x"deadbeef"))"#)
                    .unwrap()
                    .delta;
            let _art_init = db.create_project("sym_art", None).unwrap();
            let art_c = db
                .commit_delta_on_ref("sym_art", "head", art_delta, "t", "art")
                .unwrap();
            let art_commit = db.get_commit(&art_c).unwrap();
            let victim = home.join("victim_real_dir");
            std::fs::create_dir_all(&victim).unwrap();
            let sym_link = home.join("sym_out");
            std::os::unix::fs::symlink(&victim, &sym_link).unwrap();

            for suffix in ["", "/", "/."] {
                let target_path = PathBuf::from(format!("{}{}", sym_link.display(), suffix));
                let res = db.extract_spec_artifacts_entry(
                    &art_commit.root_spec,
                    "sym_art",
                    &target_path,
                    None,
                    None,
                );
                assert!(
                    res.is_err(),
                    "R15-S5-03: extract_spec_artifacts_entry must reject symlink out_dir '{}'",
                    target_path.display()
                );
            }
            assert!(
                std::fs::read_dir(&victim).unwrap().next().is_none(),
                "R15-S5-03: victim directory must remain untouched"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r16_d_trojan_commit_canonical_envelope_extract_cap_bundle_scaling() {
        use crate::bundle::{ProofImportMode, encode_bundle};
        use crate::codec::{WitnessPayload, pack_commit_envelope, pack_witness_envelope};
        use glam_hash::{
            CasEnvelope, ContentHash, Digest, GoalHash, HashAlg, InterfaceHash, NodeKind,
            WireWriter,
        };
        use glam_obj::sexpr::parse_tx_sexpr;
        use glam_obj::{ParentEdge, SpecDelta, SpecNode};
        use glam_verify::{Pred, VerificationCondition};

        let home = temp_home("audit_r16_d");
        let db = GlamDb::open(&home).unwrap();

        // ------------------------------------------------------------------
        // 1. R16-HC-01 (CRITICAL): Trojan / crafted `CommitNode` authentication
        //    in `land_draft` (Fast-Forward, Tier-1, Tier-2, Tier-3).
        // ------------------------------------------------------------------
        {
            // (1a) Ill-typed `root_spec` imported as a commit MUST fail Fast-Forward `land_draft`!
            db.create_project("r16_ff_ill", None).unwrap();
            let base_ref = db.get_ref("r16_ff_ill", "head").unwrap().unwrap();
            let base_commit = db.get_commit(&base_ref.commit_hash).unwrap();
            let bad_delta = parse_tx_sexpr("(:tx (:introduce bad : :U64 = :true))")
                .unwrap()
                .delta;
            let mut bad_spec = SpecNode::new().with_parent(ParentEdge::static_parent(
                glam_hash::SpecHash::from_content_hash(base_commit.root_spec.clone()),
            ));
            bad_spec.clauses.extend(bad_delta.clauses.clone());
            let bad_spec_h = db.put_single_spec(&bad_spec).unwrap();
            let bad_commit_h = db
                .put_commit(&CommitNode {
                    parents: vec![base_ref.commit_hash.clone()],
                    root_spec: bad_spec_h,
                    delta: Some(bad_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("bad")],
                    witnesses: vec![],
                    change_id: Some("bad-ff".into()),
                    author: "attacker".into(),
                    message: "ill-typed imported commit".into(),
                    timestamp_s: 1,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "r16_ff_ill".into(),
                ref_name: "wip/bad".into(),
                kind: RefKind::Draft,
                commit_hash: bad_commit_h,
                base_commit: Some(base_ref.commit_hash.clone()),
                change_id: Some("bad-ff".into()),
                updated_at: 1,
            })
            .unwrap();
            let ff_res = db.land_draft("r16_ff_ill", "wip/bad", "head", LandPolicy::AutoRebase);
            assert!(
                ff_res.is_err(),
                "R16-HC-01a: Fast-Forward land_draft MUST reject unverified ill-typed imported CommitNode, got {ff_res:?}"
            );

            // (1b) Trojan `CommitNode`: benign QTT-valid `root_spec` (adds `ok = 1`) paired with
            //      a mismatched `delta` (overrides `auth = 0` / introduces `backdoor = 999`)!
            db.create_project("r16_trojan", None).unwrap();
            let base_c = db
                .commit_delta_on_ref(
                    "r16_trojan",
                    "head",
                    parse_tx_sexpr(
                        "(:tx (:introduce auth : :U64 = 1) (:introduce other : :U64 = 2))",
                    )
                    .unwrap()
                    .delta,
                    "t",
                    "base",
                )
                .unwrap();
            let base_node = db.get_commit(&base_c).unwrap();
            // Advance `head` on an unrelated slot so `land_draft` must replay `delta` instead of FF.
            db.commit_delta_on_ref(
                "r16_trojan",
                "head",
                parse_tx_sexpr("(:tx (:override other = 3))").unwrap().delta,
                "t",
                "head unrelated",
            )
            .unwrap();

            let benign_delta = parse_tx_sexpr("(:tx (:introduce ok : :U64 = 1))")
                .unwrap()
                .delta;
            let mut benign_spec = SpecNode::new().with_parent(ParentEdge::static_parent(
                glam_hash::SpecHash::from_content_hash(base_node.root_spec.clone()),
            ));
            benign_spec.clauses.extend(benign_delta.clauses.clone());
            let benign_spec_h = db.put_single_spec(&benign_spec).unwrap();
            let trojan_delta = parse_tx_sexpr("(:tx (:introduce backdoor : :U64 = 999))")
                .unwrap()
                .delta;
            let trojan_commit_h = db
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone()],
                    root_spec: benign_spec_h,
                    delta: Some(trojan_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("ok")],
                    witnesses: vec![],
                    change_id: Some("trojan".into()),
                    author: "attacker".into(),
                    message: "benign looking".into(),
                    timestamp_s: 2,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "r16_trojan".into(),
                ref_name: "wip/trojan".into(),
                kind: RefKind::Draft,
                commit_hash: trojan_commit_h,
                base_commit: Some(base_c.clone()),
                change_id: Some("trojan".into()),
                updated_at: 2,
            })
            .unwrap();
            let trojan_res =
                db.land_draft("r16_trojan", "wip/trojan", "head", LandPolicy::AutoRebase);
            assert!(
                trojan_res.is_err(),
                "R16-HC-01b: land_draft MUST reject CommitNode whose delta does not reproduce root_spec, got {trojan_res:?}"
            );

            // (1c) Crafted `CommitNode` with matching `delta`/`root_spec` (overrides `other = 77`)
            //      but forged empty `write_set = []` MUST still trigger `Tier3WriteConflict`!
            let override_other = parse_tx_sexpr("(:tx (:override other = 77))")
                .unwrap()
                .delta;
            let mut override_spec = SpecNode::new().with_parent(ParentEdge::static_parent(
                glam_hash::SpecHash::from_content_hash(base_node.root_spec.clone()),
            ));
            override_spec.clauses.extend(override_other.clauses.clone());
            let override_spec_h = db.put_single_spec(&override_spec).unwrap();
            let forged_w_commit_h = db
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone()],
                    root_spec: override_spec_h,
                    delta: Some(override_other),
                    read_set: FootprintSummary::default(),
                    write_set: vec![], // Forged empty write_set!
                    witnesses: vec![],
                    change_id: Some("forged-w".into()),
                    author: "attacker".into(),
                    message: "forged write_set".into(),
                    timestamp_s: 3,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "r16_trojan".into(),
                ref_name: "wip/forged_w".into(),
                kind: RefKind::Draft,
                commit_hash: forged_w_commit_h,
                base_commit: Some(base_c.clone()),
                change_id: Some("forged-w".into()),
                updated_at: 3,
            })
            .unwrap();
            let forged_w_out = db
                .land_draft("r16_trojan", "wip/forged_w", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(forged_w_out, LandOutcome::Tier3WriteConflict { .. }),
                "R16-HC-01c: forged empty write_set MUST still trigger Tier3WriteConflict, got {forged_w_out:?}"
            );

            // (1d) Crafted `CommitNode` with matching `delta`/`root_spec` (depends on `other`,
            //      which `head` changed from `2` to `3`!) but forged empty `read_set` MUST NOT
            //      Tier-1 commute — it must escalate to Tier 2!
            let use_other = parse_tx_sexpr(
                "(:tx (:introduce check_other : (:Eq :U64 (:unfold other) 2) = (:refl :U64 2)))",
            )
            .unwrap()
            .delta;
            let mut use_other_spec = SpecNode::new().with_parent(ParentEdge::static_parent(
                glam_hash::SpecHash::from_content_hash(base_node.root_spec.clone()),
            ));
            use_other_spec.clauses.extend(use_other.clauses.clone());
            let use_other_spec_h = db.put_single_spec(&use_other_spec).unwrap();
            let forged_r_commit_h = db
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone()],
                    root_spec: use_other_spec_h,
                    delta: Some(use_other),
                    read_set: FootprintSummary::default(), // Forged empty read_set!
                    write_set: vec![SlotPath::single("check_other")],
                    witnesses: vec![],
                    change_id: Some("forged-r".into()),
                    author: "attacker".into(),
                    message: "forged read_set".into(),
                    timestamp_s: 4,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "r16_trojan".into(),
                ref_name: "wip/forged_r".into(),
                kind: RefKind::Draft,
                commit_hash: forged_r_commit_h,
                base_commit: Some(base_c),
                change_id: Some("forged-r".into()),
                updated_at: 4,
            })
            .unwrap();
            let forged_r_out = db
                .land_draft("r16_trojan", "wip/forged_r", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(forged_r_out, LandOutcome::Tier2VerificationFailed { .. }),
                "R16-HC-01d: forged empty read_set MUST escalate & fail QTT re-check on changed dep, got {forged_r_out:?}"
            );
        }

        // ------------------------------------------------------------------
        // 2. R16-HA-05 (MEDIUM): Envelope canonicality for Witness, Commit
        //    `refs`, and `FootprintSummary` ordering.
        // ------------------------------------------------------------------
        {
            let dummy_h1 = ContentHash::blake3(Digest::from_bytes([0x11; 32]));
            let dummy_h2 = ContentHash::blake3(Digest::from_bytes([0x22; 32]));
            let dummy_h3 = ContentHash::blake3(Digest::from_bytes([0x33; 32]));

            // (2a) Witness envelope with non-empty `env.refs` must be rejected.
            let vc = VerificationCondition::new("triv", vec![], Pred::True);
            let wit_env = pack_witness_envelope(
                &WitnessPayload {
                    claimed_goal: vc.goal_hash(),
                    vc,
                    backend: "builtin".into(),
                    witness_trace: "trivial".into(),
                },
                HashAlg::Blake3_256,
            );
            let bad_wit = CasEnvelope::new(
                NodeKind::Witness,
                HashAlg::Blake3_256,
                vec![dummy_h1.clone()],
                wit_env.body.clone(),
            );
            assert!(
                unpack_witness_envelope(&bad_wit).is_err(),
                "R16-HA-05a: Witness envelope with non-empty refs must be rejected"
            );

            // (2b) Commit envelope with extra phantom ref in `env.refs` must be rejected.
            let cnode = CommitNode {
                parents: vec![dummy_h1.clone()],
                root_spec: dummy_h2.clone(),
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![],
                witnesses: vec![],
                change_id: None,
                author: "a".into(),
                message: "m".into(),
                timestamp_s: 1,
            };
            let good_c = pack_commit_envelope(&cnode, HashAlg::Blake3_256);
            let phantom_c = CasEnvelope::new(
                NodeKind::Commit,
                HashAlg::Blake3_256,
                vec![dummy_h1.clone(), dummy_h2.clone(), dummy_h3.clone()],
                good_c.body.clone(),
            );
            assert!(
                unpack_commit_envelope(&phantom_c).is_err(),
                "R16-HA-05b: Commit envelope with unused phantom ref must be rejected"
            );

            // (2c) Commit envelope with permuted `env.refs` (indices swapped to match!) must be rejected.
            let mut swapped_w = WireWriter::new();
            swapped_w.write_u32(1); // 1 parent -> RefIdx(1) = dummy_h1
            swapped_w.write_u32(1);
            swapped_w.write_u32(0); // root_spec -> RefIdx(0) = dummy_h2
            swapped_w.write_u8(0); // delta = None
            swapped_w.write_u32(0).write_u32(0).write_u8(0); // empty footprint
            swapped_w.write_u32(0); // write_set
            swapped_w.write_u32(0); // witnesses
            swapped_w.write_u8(0); // change_id
            swapped_w.write_str("a").write_str("m").write_u64(1);
            let permuted_c = CasEnvelope::new(
                NodeKind::Commit,
                HashAlg::Blake3_256,
                vec![dummy_h2.clone(), dummy_h1.clone()],
                swapped_w.into_bytes(),
            );
            assert!(
                unpack_commit_envelope(&permuted_c).is_err(),
                "R16-HA-05c: Commit envelope with non-canonical permuted refs must be rejected"
            );

            // (2d) Commit envelope with unsorted / duplicate `FootprintSummary` keys must be rejected.
            let mut unsort_w = WireWriter::new();
            unsort_w.write_u32(1).write_u32(0); // 1 parent = refs[0]
            unsort_w.write_u32(1); // root_spec = refs[1]
            unsort_w.write_u8(0); // delta = None
            // interfaces: 2 entries in reverse order ("z", "a")
            unsort_w.write_u32(2);
            glam_obj::envelope::write_slot_path(&mut unsort_w, &SlotPath::single("z"));
            unsort_w.write_raw(&[0xAA; 32]);
            glam_obj::envelope::write_slot_path(&mut unsort_w, &SlotPath::single("a"));
            unsort_w.write_raw(&[0xBB; 32]);
            unsort_w.write_u32(0).write_u8(0); // impls, artifact_guard
            unsort_w.write_u32(0).write_u32(0).write_u8(0);
            unsort_w.write_str("a").write_str("m").write_u64(1);
            let unsort_c = CasEnvelope::new(
                NodeKind::Commit,
                HashAlg::Blake3_256,
                vec![dummy_h1.clone(), dummy_h2.clone()],
                unsort_w.into_bytes(),
            );
            assert!(
                unpack_commit_envelope(&unsort_c).is_err(),
                "R16-HA-05d: Commit envelope with unsorted FootprintSummary keys must be rejected"
            );
            let _ = InterfaceHash::from_digest(Digest::from_bytes([0; 32]));
            let _ = GoalHash::from_digest(Digest::from_bytes([0; 32]));
        }

        // ------------------------------------------------------------------
        // 3. R16-HC-06 (HIGH): Cumulative materialized payload cap + shared-leaf
        //    DAG deduplication in `extract_spec_artifacts_entry`.
        // ------------------------------------------------------------------
        {
            // Build a 1 MiB shared Bytes leaf via 10 doublings of a 1 KiB literal, then share it
            // in a 10-level binary DAG Dir (`2^10 = 1024` files * 1 MiB = 1 GiB > 512 MiB cap,
            // using only ~1 MiB RAM!).
            let one_kb_hex = "ab".repeat(1024);
            let src = format!(
                r##"(:tx
  (:introduce b0 : :Bytes = #x"{one_kb_hex}")
  (:introduce b1 : :Bytes = (:bytes.concat b0 b0))
  (:introduce b2 : :Bytes = (:bytes.concat b1 b1))
  (:introduce b3 : :Bytes = (:bytes.concat b2 b2))
  (:introduce b4 : :Bytes = (:bytes.concat b3 b3))
  (:introduce b5 : :Bytes = (:bytes.concat b4 b4))
  (:introduce b6 : :Bytes = (:bytes.concat b5 b5))
  (:introduce b7 : :Bytes = (:bytes.concat b6 b6))
  (:introduce b8 : :Bytes = (:bytes.concat b7 b7))
  (:introduce b9 : :Bytes = (:bytes.concat b8 b8))
  (:introduce b10 : :Bytes = (:bytes.concat b9 b9))
  (:introduce d0 : :Dir = (:dir-insert-blob :dir-empty "leaf.bin" b10))
  (:introduce d1 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d0) "b" d0))
  (:introduce d2 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d1) "b" d1))
  (:introduce d3 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d2) "b" d2))
  (:introduce d4 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d3) "b" d3))
  (:introduce d5 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d4) "b" d4))
  (:introduce d6 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d5) "b" d5))
  (:introduce d7 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d6) "b" d6))
  (:introduce d8 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d7) "b" d7))
  (:introduce d9 : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d8) "b" d8))
  (:introduce asm.result : :Dir = (:dir-insert-dir (:dir-insert-dir :dir-empty "a" d9) "b" d9))
)"##
            );

            db.create_project("r16_bomb", None).unwrap();
            let bomb_c = db
                .commit_delta_on_ref(
                    "r16_bomb",
                    "head",
                    parse_tx_sexpr(&src).unwrap().delta,
                    "t",
                    "600 MiB DAG Dir bomb",
                )
                .unwrap();
            let bomb_out = home.join("bomb_out");
            let t0 = std::time::Instant::now();
            let bomb_res = db.extract_pure_artifacts(&bomb_c, "r16_bomb", &bomb_out);
            assert!(
                matches!(bomb_res, Err(DbError::LimitExceeded(_))),
                "R16-HC-06: 600 MiB DAG Dir extract MUST fail upfront with LimitExceeded, got {bomb_res:?}"
            );
            assert!(
                t0.elapsed().as_secs_f64() < 2.0,
                "R16-HC-06: cap rejection must be fast (< 2s), took {:.2}s",
                t0.elapsed().as_secs_f64()
            );
            assert!(
                !bomb_out.exists(),
                "R16-HC-06: ZERO files or directories may be created when cap is exceeded"
            );

            // Also verify small shared-leaf DAG Dir (`sub` with `b0` = 25 KiB) extracts cleanly!
            let ok_delta = parse_tx_sexpr(
                r#"(:tx
                  (:introduce small_sub : :Dir =
                    (:dir-insert-blob (:dir-insert-blob :dir-empty "a.bin" b0) "b.bin" b0)))"#,
            )
            .unwrap()
            .delta;
            let ok_c = db
                .commit_delta_on_ref("r16_bomb", "head", ok_delta, "t", "small shared")
                .unwrap();
            let ok_out = home.join("ok_out");
            let (_, files) = db
                .extract_pure_artifacts_target(
                    &ok_c,
                    "r16_bomb",
                    &ok_out,
                    Some(&SlotPath::single("small_sub")),
                )
                .unwrap();
            assert_eq!(files.len(), 2);
            assert_eq!(std::fs::read(ok_out.join("a.bin")).unwrap().len(), 1024);
            assert_eq!(std::fs::read(ok_out.join("b.bin")).unwrap().len(), 1024);
        }

        // ------------------------------------------------------------------
        // 4. R16-HC-07 (MEDIUM): `O(C + S)` memoized `validate_staged_spec_closure`,
        //    deduplicated `refs_to_refresh`, and `MAX_BUNDLE_RECORDS` / `MAX_BUNDLE_REF_HINTS`.
        // ------------------------------------------------------------------
        {
            // Build a 300-deep Spec chain + 300 commits + 200 duplicate RefHints!
            let n = 300usize;
            let mut envelopes: Vec<CasEnvelope> = Vec::with_capacity(n * 2);
            let mut prev_spec: Option<glam_hash::SpecHash> = None;
            let mut prev_commit: Option<ContentHash> = None;
            let mut last_commit_h = ContentHash::blake3(Digest::from_bytes([0; 32]));
            for i in 0..n {
                let mut spec = SpecNode::new();
                if let Some(ps) = prev_spec {
                    spec = spec.with_parent(ParentEdge::static_parent(ps));
                }
                let s_env = spec.to_envelope(HashAlg::Blake3_256);
                let s_h = s_env.content_hash();
                prev_spec = Some(glam_hash::SpecHash::from_content_hash(s_h.clone()));
                envelopes.push(s_env);

                let c_env = pack_commit_envelope(
                    &CommitNode {
                        parents: prev_commit.into_iter().collect(),
                        root_spec: s_h,
                        delta: Some(SpecDelta::default()),
                        read_set: FootprintSummary::default(),
                        write_set: vec![],
                        witnesses: vec![],
                        change_id: None,
                        author: "bench".into(),
                        message: format!("c{i}"),
                        timestamp_s: i as u64,
                    },
                    HashAlg::Blake3_256,
                );
                let c_h = c_env.content_hash();
                prev_commit = Some(c_h.clone());
                last_commit_h = c_h;
                envelopes.push(c_env);
            }
            let dup_hints: Vec<(String, String, ContentHash)> = (0..200)
                .map(|_| ("r16_chain".into(), "head".into(), last_commit_h.clone()))
                .collect();
            let bundle_bytes = encode_bundle(&envelopes, &dup_hints);
            let t0 = std::time::Instant::now();
            let sum = db
                .import_bundle(&bundle_bytes, None, &ProofImportMode::VerifyEager)
                .unwrap();
            assert_eq!(sum.envelopes_imported, n * 2);
            assert!(
                t0.elapsed().as_secs_f64() < 1.5,
                "R16-HC-07: 300-commit chain + 200 duplicate RefHints must import in O(C+S) (< 1.5s), took {:.2}s",
                t0.elapsed().as_secs_f64()
            );

            // Bundle header claiming `record_count = u32::MAX` (with valid BLAKE3 footer) must be rejected immediately!
            let mut bogus_w = WireWriter::new();
            bogus_w.write_raw(crate::bundle::BUNDLE_MAGIC);
            bogus_w.write_u16(crate::bundle::BUNDLE_VERSION);
            bogus_w.write_u16(0);
            bogus_w.write_u32(500_000); // > MAX_BUNDLE_RECORDS
            let d = glam_hash::blake3::hash(bogus_w.as_slice());
            bogus_w.write_raw(&d);
            let bogus_res =
                db.import_bundle(bogus_w.as_slice(), None, &ProofImportMode::VerifyEager);
            assert!(
                matches!(
                    bogus_res,
                    Err(DbError::LimitExceeded(_)) | Err(DbError::InvalidBundle(_))
                ),
                "R16-HC-07: oversized bundle record_count must be rejected, got {bogus_res:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r17_s5_bundle_dedup_witness_auth_reexport() {
        use crate::bundle::{ProofImportMode, encode_bundle};
        use crate::codec::{WitnessPayload, pack_commit_envelope, pack_witness_envelope};
        use glam_hash::{ContentHash, Digest, HashAlg};
        use glam_obj::sexpr::parse_tx_sexpr;
        use glam_obj::{ParentEdge, SpecDelta};
        use glam_verify::{Pred, VerificationCondition};

        let home = temp_home("r17_s5_main");
        let db = GlamDb::open(&home).unwrap();

        // 1. R17-S5-01: Duplicate bundle envelopes must be deduplicated BEFORE verification &
        //    staging, and proof certs persisted atomically!
        let (base_commit_h, base_spec_h, valid_wit_h, valid_wit_env) = {
            db.create_project("r17_s5", None).unwrap();
            let ch = db
                .commit_delta_on_ref(
                    "r17_s5",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "test",
                    "init",
                )
                .unwrap();
            let c = db.get_commit(&ch).unwrap();
            let vc = VerificationCondition::new("r17_triv", vec![Pred::True], Pred::True);
            let wnode = WitnessPayload {
                vc: vc.clone(),
                claimed_goal: vc.goal_hash(),
                backend: "builtin-bitblast".into(),
                witness_trace: String::new(),
            };
            let wenv = pack_witness_envelope(&wnode, HashAlg::Blake3_256);
            let wh = wenv.content_hash();
            db.backend().put_envelope(&wenv).unwrap();
            (ch, c.root_spec, wh, wenv)
        };

        {
            let home_dup = temp_home("r17_s5_dup");
            let db_dup = GlamDb::open(&home_dup).unwrap();
            let spec_env = db.backend().get_envelope(&base_spec_h).unwrap().unwrap();
            let commit_env = db.backend().get_envelope(&base_commit_h).unwrap().unwrap();
            // Include the empty base parent spec too so `base_spec_h`'s closure is self-contained!
            let closure = db
                .collect_closure_topo_bounded(
                    std::slice::from_ref(&base_commit_h),
                    false,
                    64,
                    1 << 20,
                )
                .unwrap();
            let mut dup_envs = closure.clone();
            for _ in 0..100 {
                dup_envs.push(spec_env.clone());
                dup_envs.push(valid_wit_env.clone());
                dup_envs.push(commit_env.clone());
            }
            let expected_unique = closure.len() + 1;
            let bytes = encode_bundle(&dup_envs, &[]);
            let sum = db_dup
                .import_bundle(&bytes, None, &ProofImportMode::VerifyEager)
                .expect("R17-S5-01: duplicate envelopes must import cleanly");
            assert_eq!(
                sum.envelopes_imported, expected_unique,
                "R17-S5-01: duplicate records must deduplicate to {expected_unique} unique envelopes"
            );
            assert_eq!(
                sum.proofs_verified_locally, 1,
                "R17-S5-01: duplicate witness must only be verified once"
            );
            let _ = std::fs::remove_dir_all(&home_dup);
        }

        // 2. R17-S5-02a & L2: `land_draft` must reject Fast-Forward when `draft_commit.witnesses`
        //    has an unverified/missing/non-Witness ref (or Trojan delta!), and strip unverified
        //    witnesses on Tier-1!
        {
            let home_w = temp_home("r17_s5_wit");
            let db_w = GlamDb::open(&home_w).unwrap();
            db_w.create_project("proj", None).unwrap();
            let base_c = db_w
                .commit_delta_on_ref(
                    "proj",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce x : :U64 = 10) (:introduce y : :U64 = 20))")
                        .unwrap()
                        .delta,
                    "test",
                    "base",
                )
                .unwrap();
            db_w.upsert_ref(&RefEntry {
                project: "proj".into(),
                ref_name: "wip/good".into(),
                kind: RefKind::Draft,
                commit_hash: base_c.clone(),
                base_commit: Some(base_c.clone()),
                change_id: None,
                updated_at: 1,
            })
            .unwrap();
            let good_draft_c = db_w
                .commit_delta_on_ref(
                    "proj",
                    "wip/good",
                    parse_tx_sexpr("(:tx (:override x = 11))").unwrap().delta,
                    "test",
                    "edit x",
                )
                .unwrap();
            let good_draft = db_w.get_commit(&good_draft_c).unwrap();
            // Import `valid_wit_env` in Lazy mode (`UnverifiedCandidate`!).
            let lazy_bundle = encode_bundle(std::slice::from_ref(&valid_wit_env), &[]);
            db_w.import_bundle(&lazy_bundle, None, &ProofImportMode::Lazy)
                .unwrap();
            // Craft commit identical to `good_draft` but carrying the unverified witness!
            let unver_c = db_w
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone()],
                    root_spec: good_draft.root_spec.clone(),
                    delta: good_draft.delta.clone(),
                    read_set: good_draft.read_set.clone(),
                    write_set: good_draft.write_set.clone(),
                    witnesses: vec![valid_wit_h.clone()],
                    change_id: None,
                    author: "attacker".into(),
                    message: "unverified witness".into(),
                    timestamp_s: 1,
                })
                .unwrap();
            db_w.upsert_ref(&RefEntry {
                project: "proj".into(),
                ref_name: "wip/unver".into(),
                kind: RefKind::Draft,
                commit_hash: unver_c.clone(),
                base_commit: Some(base_c.clone()),
                change_id: None,
                updated_at: 1,
            })
            .unwrap();
            let ff_res = db_w.land_draft("proj", "wip/unver", "head", LandPolicy::AutoRebase);
            assert!(
                ff_res.is_err(),
                "R17-S5-02a: Fast-Forward land_draft must reject commit with unverified witness, got {ff_res:?}"
            );

            // Also test L2: Fast-Forward land_draft must reject a Trojan delta that doesn't reproduce root_spec!
            let trojan_delta = parse_tx_sexpr("(:tx (:override x = 999))").unwrap().delta;
            let trojan_c = db_w
                .put_commit(&CommitNode {
                    parents: vec![base_c.clone()],
                    root_spec: good_draft.root_spec.clone(),
                    delta: Some(trojan_delta),
                    read_set: good_draft.read_set.clone(),
                    write_set: good_draft.write_set.clone(),
                    witnesses: vec![],
                    change_id: None,
                    author: "attacker".into(),
                    message: "trojan ff".into(),
                    timestamp_s: 2,
                })
                .unwrap();
            db_w.upsert_ref(&RefEntry {
                project: "proj".into(),
                ref_name: "wip/trojan_ff".into(),
                kind: RefKind::Draft,
                commit_hash: trojan_c,
                base_commit: Some(base_c.clone()),
                change_id: None,
                updated_at: 2,
            })
            .unwrap();
            let trojan_ff =
                db_w.land_draft("proj", "wip/trojan_ff", "head", LandPolicy::AutoRebase);
            assert!(
                trojan_ff.is_err(),
                "R17-S5-L2: Fast-Forward land_draft must reject Trojan delta mismatch, got {trojan_ff:?}"
            );

            // Advance `head` on unrelated slot `y = 21` so `wip/unver` lands via Tier-1 commutation,
            // and verify the unverified witness is STRIPPED from the newly landed commit!
            db_w.commit_delta_on_ref(
                "proj",
                "head",
                parse_tx_sexpr("(:tx (:override y = 21))").unwrap().delta,
                "test",
                "edit y",
            )
            .unwrap();
            let t1_res = db_w
                .land_draft("proj", "wip/unver", "head", LandPolicy::AutoRebase)
                .expect("Tier-1 should commute cleanly after stripping unverified witness");
            let LandOutcome::Tier1Commuted { new_commit, .. } = t1_res else {
                panic!("expected Tier1Commuted, got {t1_res:?}");
            };
            let landed = db_w.get_commit(&new_commit).unwrap();
            assert!(
                landed.witnesses.is_empty(),
                "R17-S5-02a: Tier-1 land_draft must strip unverified witnesses, got {:?}",
                landed.witnesses
            );
            let _ = std::fs::remove_dir_all(&home_w);
        }

        // 3. R17-S5-02b: Bundle importer must reject commits whose `witnesses`/`parents` have
        //    wrong NodeKind OR whose `delta` references missing/non-Spec static parents!
        {
            let home_b = temp_home("r17_s5_bad_refs");
            let db_b = GlamDb::open(&home_b).unwrap();
            let spec_closure = db
                .collect_closure_topo_bounded(
                    std::slice::from_ref(&base_spec_h),
                    false,
                    64,
                    1 << 20,
                )
                .unwrap();
            // (a) Commit whose `witnesses` points to a Spec envelope!
            let bad_wit_commit = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: base_spec_h.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![base_spec_h.clone()],
                    change_id: None,
                    author: "a".into(),
                    message: "bad wit kind".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let mut envs1 = spec_closure.clone();
            envs1.push(bad_wit_commit);
            let b1 = encode_bundle(&envs1, &[]);
            assert!(
                db_b.import_bundle(&b1, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R17-S5-02b: commit referencing Spec as witness must be rejected"
            );
            // (b) Commit whose `parents` points to a Spec envelope!
            let bad_par_commit = pack_commit_envelope(
                &CommitNode {
                    parents: vec![base_spec_h.clone()],
                    root_spec: base_spec_h.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "a".into(),
                    message: "bad parent kind".into(),
                    timestamp_s: 2,
                },
                HashAlg::Blake3_256,
            );
            let mut envs2 = spec_closure.clone();
            envs2.push(bad_par_commit);
            let b2 = encode_bundle(&envs2, &[]);
            assert!(
                db_b.import_bundle(&b2, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R17-S5-02b: commit referencing Spec as parent must be rejected"
            );
            // (c) Commit whose `delta.add_parents` references a missing static SpecHash!
            let missing_sh = glam_hash::SpecHash::from_content_hash(ContentHash::blake3(
                Digest::from_bytes([0xAB; 32]),
            ));
            let bad_delta_commit = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: base_spec_h.clone(),
                    delta: Some(SpecDelta {
                        add_parents: vec![ParentEdge::static_parent(missing_sh)],
                        ..SpecDelta::default()
                    }),
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "a".into(),
                    message: "bad delta ref".into(),
                    timestamp_s: 3,
                },
                HashAlg::Blake3_256,
            );
            let mut envs3 = spec_closure;
            envs3.push(bad_delta_commit);
            let b3 = encode_bundle(&envs3, &[]);
            assert!(
                db_b.import_bundle(&b3, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R17-S5-02b: commit whose delta references missing static parent must be rejected"
            );
            let _ = std::fs::remove_dir_all(&home_b);
        }

        // 4. R17-S5-02c: Witness-stripped commit (`include_witnesses: false`) must re-export
        //    cleanly with `include_witnesses: false` without failing `UnknownCasNode`!
        {
            let home_re = temp_home("r17_s5_reexport");
            let db_re = GlamDb::open(&home_re).unwrap();
            let c_with_wit = db
                .put_commit(&CommitNode {
                    parents: vec![base_commit_h.clone()],
                    root_spec: base_spec_h.clone(),
                    delta: Some(SpecDelta::default()),
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![valid_wit_h],
                    change_id: None,
                    author: "test".into(),
                    message: "with wit".into(),
                    timestamp_s: 10,
                })
                .unwrap();
            let (stripped_bundle, _) = db
                .export_bundle("r17_s5", "head", &c_with_wit, false)
                .expect("initial stripped export");
            db_re
                .import_bundle(&stripped_bundle, None, &ProofImportMode::VerifyEager)
                .expect("import stripped bundle into fresh db");
            let (reexported, sum) = db_re
                .export_bundle("r17_s5", "head", &c_with_wit, false)
                .expect("R17-S5-02c: witness-stripped commit must re-export cleanly with include_witnesses=false");
            assert!(!reexported.is_empty() && sum.envelopes >= 2);
            let _ = std::fs::remove_dir_all(&home_re);
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r18_d_witness_trace_auth_and_remove_parents_refs() {
        use crate::bundle::{ProofImportMode, encode_bundle};
        use crate::codec::{WitnessPayload, pack_commit_envelope, pack_witness_envelope};
        use glam_hash::{ContentHash, Digest, HashAlg, SpecHash};
        use glam_obj::{
            ClauseKind, ParentEdge, SlotClause, SlotPath, SpecDelta, SpecNode, SpecStore,
            parse_tx_sexpr,
        };
        use glam_verify::{Pred, SymExpr, VerificationCondition};

        let home = temp_home("audit_r18_d");
        let db = GlamDb::open(&home).unwrap();
        db.create_project("r18_d", None).unwrap();

        let base_commit_h = db
            .commit_delta_on_ref(
                "r18_d",
                "head",
                parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                    .unwrap()
                    .delta,
                "test",
                "base",
            )
            .unwrap();
        let base_commit = db.get_commit(&base_commit_h).unwrap();
        let base_spec_h = base_commit.root_spec.clone();

        // 1. R18-HC-03: Witness-auth MUST check `(backend, witness_trace)` match against
        //    `cache.sqlite`, NOT `GoalHash` alone!
        {
            let vc = VerificationCondition::new(
                "triv_r18",
                vec![],
                Pred::Eq(SymExpr::Const(0), SymExpr::Const(0)),
            );
            let goal_h = vc.goal_hash();
            // Seed `cache.sqlite` with a genuine `VerifiedLocally` cert for `goal_h`.
            let valid_wit = WitnessPayload {
                claimed_goal: goal_h,
                backend: "built-in-symbolic".into(),
                witness_trace: "built-in-symbolic:valid".into(),
                vc: vc.clone(),
            };
            let valid_wit_env = pack_witness_envelope(&valid_wit, HashAlg::Blake3_256);
            let b_valid = encode_bundle(&[valid_wit_env], &[]);
            db.import_bundle(&b_valid, None, &ProofImportMode::VerifyEager)
                .expect("seed VerifiedLocally cert for goal_h");

            // Now craft a FORGED witness with the SAME `goal_h` but corrupt LRAT trace!
            let forged_wit = WitnessPayload {
                claimed_goal: goal_h,
                backend: "external".into(),
                witness_trace: "lrat-v1:\n999 0 0\n".into(),
                vc,
            };
            let forged_wit_env = pack_witness_envelope(&forged_wit, HashAlg::Blake3_256);
            let forged_wit_h = forged_wit_env.content_hash();

            let draft_delta = parse_tx_sexpr("(:tx (:introduce b : :U64 = 2))")
                .unwrap()
                .delta;
            let (mut store, base_sh) = db.hydrate_spec_store(&base_spec_h).unwrap();
            let draft_spec = SpecNode {
                parents: vec![ParentEdge::static_parent(base_sh)],
                clauses: draft_delta.clauses.clone(),
            };
            let draft_sh = store.insert(draft_spec);
            let draft_spec_h = db.put_spec_tree(&store, draft_sh).unwrap();

            let forged_commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![base_commit_h.clone()],
                    root_spec: draft_spec_h,
                    delta: Some(draft_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("b")],
                    witnesses: vec![forged_wit_h.clone()],
                    change_id: Some("r18-forged".into()),
                    author: "attacker".into(),
                    message: "forged witness".into(),
                    timestamp_s: 42,
                },
                HashAlg::Blake3_256,
            );
            let forged_commit_h = forged_commit_env.content_hash();
            // Import under Lazy mode: preserves existing `VerifiedLocally` cert for `goal_h`!
            let b_forged = encode_bundle(&[forged_wit_env, forged_commit_env], &[]);
            db.import_bundle(&b_forged, None, &ProofImportMode::Lazy)
                .expect("lazy import forged witness");

            db.upsert_ref(&RefEntry {
                project: "r18_d".into(),
                ref_name: "wip/forged".into(),
                kind: RefKind::Draft,
                commit_hash: forged_commit_h,
                base_commit: Some(base_commit_h.clone()),
                change_id: Some("r18-forged".into()),
                updated_at: 42,
            })
            .unwrap();

            // Fast-Forward MUST reject because `forged_wit`'s trace is NOT verified!
            let ff_res = db.land_draft("r18_d", "wip/forged", "head", LandPolicy::AutoRebase);
            assert!(
                ff_res.is_err(),
                "R18-HC-03a: Fast-Forward land_draft MUST reject forged witness matching only GoalHash, got {ff_res:?}"
            );

            // Advance `head` disjointly so `wip/forged` lands via Tier-1, which MUST strip `forged_wit_h`!
            db.commit_delta_on_ref(
                "r18_d",
                "head",
                parse_tx_sexpr("(:tx (:introduce c : :U64 = 3))")
                    .unwrap()
                    .delta,
                "test",
                "advance head",
            )
            .unwrap();
            let landed = db
                .land_draft("r18_d", "wip/forged", "head", LandPolicy::AutoRebase)
                .expect(
                    "R18-HC-03b: Tier-1 land_draft should succeed after stripping forged witness",
                );
            let LandOutcome::Tier1Commuted { new_commit, .. } = landed else {
                panic!("expected Tier1Commuted, got {landed:?}");
            };
            let landed_c = db.get_commit(&new_commit).unwrap();
            assert!(
                !landed_c.witnesses.contains(&forged_wit_h),
                "R18-HC-03b: Tier-1 land_draft MUST strip forged witness from landed commit: {:?}",
                landed_c.witnesses
            );
        }

        // 2. R18-HB-04: `delta.remove_parents` MUST be collected in both bundle/pull validation
        //    AND `put_spec_tree` CAS closure persistence!
        {
            // (a) Bundle importer must reject Commit whose `delta.remove_parents` references a missing SpecHash!
            let home_b = temp_home("r18_d_rem_parent_bundle");
            let db_b = GlamDb::open(&home_b).unwrap();
            let base_spec_env = db.backend().get_envelope(&base_spec_h).unwrap().unwrap();
            let missing_sh =
                SpecHash::from_content_hash(ContentHash::blake3(Digest::from_bytes([0xCD; 32])));
            let bad_rem_commit = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: base_spec_h.clone(),
                    delta: Some(SpecDelta {
                        remove_parents: vec![missing_sh],
                        ..SpecDelta::default()
                    }),
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "attacker".into(),
                    message: "missing remove_parent".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let b_rem = encode_bundle(&[base_spec_env, bad_rem_commit], &[]);
            assert!(
                db_b.import_bundle(&b_rem, None, &ProofImportMode::VerifyEager)
                    .is_err(),
                "R18-HB-04a: bundle import MUST reject commit with missing delta.remove_parents SpecHash"
            );
            let _ = std::fs::remove_dir_all(&home_b);

            // (b) `put_spec_tree` must persist `Extend(SpecDelta { remove_parents: [P] })` refs!
            let mut store = SpecStore::new();
            let p_node = SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:introduce removed_p : :U64 = 9))")
                    .unwrap()
                    .delta
                    .clauses,
            };
            let p_sh = store.insert(p_node);
            let outer_node = SpecNode {
                parents: vec![],
                clauses: vec![SlotClause::new(
                    SlotPath::single("Sub"),
                    ClauseKind::Extend(SpecDelta {
                        remove_parents: vec![p_sh],
                        ..SpecDelta::default()
                    }),
                )],
            };
            let outer_sh = store.insert(outer_node);
            let outer_cas = db.put_spec_tree(&store, outer_sh).unwrap();
            db.hydrate_spec_store(&outer_cas).expect(
                "R18-HB-04b: hydrate_spec_store must find P referenced by Extend remove_parents",
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r19_s5_delta_refs_multicommit_land_bundle_local_wit_and_dos() {
        use crate::bundle::{ProofImportMode, encode_bundle};
        use crate::codec::{WitnessPayload, pack_commit_envelope, pack_witness_envelope};
        use glam_hash::{ContentHash, Digest, HashAlg, SpecHash};
        use glam_obj::{
            ParentEdge, SlotPath, SpecDelta, SpecNode, SpecStore, pack_spec_envelope,
            parse_tx_sexpr,
        };
        use glam_verify::{Pred, SymExpr, VerificationCondition};

        let home = temp_home("r19_s5");
        let db = GlamDb::open(&home).unwrap();

        // ------------------------------------------------------------------
        // 1. R19-S5-01: `commit_delta_on_ref_expect_base` MUST validate
        //    `delta` static SpecHash refs (including `remove_parents` /
        //    cancelled `replace_parents`) and `put_spec_tree` MUST reject
        //    missing child SpecHashes!
        // ------------------------------------------------------------------
        {
            db.create_project("r19_s5_01", None).unwrap();
            let base_c = db
                .commit_delta_on_ref(
                    "r19_s5_01",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "t",
                    "base",
                )
                .unwrap();

            // Case A: missing SpecHash in `remove_parents` must be rejected at commit time!
            let missing_sh =
                SpecHash::from_content_hash(ContentHash::blake3(Digest::from_bytes([0xCD; 32])));
            let res_missing = db.commit_delta_on_ref(
                "r19_s5_01",
                "head",
                SpecDelta {
                    remove_parents: vec![missing_sh.clone()],
                    ..SpecDelta::default()
                },
                "t",
                "bad missing remove_parent",
            );
            assert!(
                res_missing.is_err(),
                "R19-S5-01a: commit with missing SpecHash in remove_parents MUST fail, got {res_missing:?}"
            );

            // Case B: existing Commit hash (non-Spec kind) in `remove_parents` must be rejected!
            let res_non_spec = db.commit_delta_on_ref(
                "r19_s5_01",
                "head",
                SpecDelta {
                    remove_parents: vec![SpecHash::from_content_hash(base_c.clone())],
                    ..SpecDelta::default()
                },
                "t",
                "bad commit-kind remove_parent",
            );
            assert!(
                res_non_spec.is_err(),
                "R19-S5-01b: commit with Commit-kind hash in remove_parents MUST fail, got {res_non_spec:?}"
            );

            // Case C: `put_spec_tree` with a child SpecHash absent from both store and backend!
            let mut store = SpecStore::new();
            let bad_root =
                store.insert(SpecNode::new().with_parent(ParentEdge::static_parent(missing_sh)));
            let res_put = db.put_spec_tree(&store, bad_root);
            assert!(
                res_put.is_err(),
                "R19-S5-01c: put_spec_tree with missing child SpecHash MUST fail, got {res_put:?}"
            );
        }

        // ------------------------------------------------------------------
        // 2. R19-S5-02: Multi-commit `land_draft` (`wip/feat -> wip/staging -> head`)
        //    MUST preserve 1-to-1 `CommitNode <-> SpecDelta <-> SpecNode` chain!
        // ------------------------------------------------------------------
        {
            // Variant A: 2-commit draft (`Introduce y` + `Override y`) landed via Tier 1
            // onto `wip/staging`, then Fast-Forwarded onto `head`!
            db.create_project("r19_s5_02a", None).unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02a",
                "head",
                parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                    .unwrap()
                    .delta,
                "t",
                "base",
            )
            .unwrap();
            db.open_draft("r19_s5_02a", "staging", "head").unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02a",
                "wip/staging",
                parse_tx_sexpr("(:tx (:introduce s : :U64 = 100))")
                    .unwrap()
                    .delta,
                "t",
                "staging s",
            )
            .unwrap();
            db.open_draft("r19_s5_02a", "feat", "head").unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02a",
                "wip/feat",
                parse_tx_sexpr("(:tx (:introduce y : :U64 = 10))")
                    .unwrap()
                    .delta,
                "t",
                "feat y1",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02a",
                "wip/feat",
                parse_tx_sexpr("(:tx (:override y = 20))").unwrap().delta,
                "t",
                "feat y2",
            )
            .unwrap();
            let land1 = db
                .land_draft(
                    "r19_s5_02a",
                    "wip/feat",
                    "wip/staging",
                    LandPolicy::AutoRebase,
                )
                .expect("R19-S5-02a1: landing wip/feat -> wip/staging");
            assert!(
                matches!(land1, LandOutcome::Tier1Commuted { .. }),
                "expected Tier1Commuted, got {land1:?}"
            );
            let land2 = db
                .land_draft("r19_s5_02a", "wip/staging", "head", LandPolicy::AutoRebase)
                .expect("R19-S5-02a2: subsequent Fast-Forward wip/staging -> head MUST NOT fail as tampered CommitNode");
            assert!(
                matches!(land2, LandOutcome::FastForward { .. }),
                "expected FastForward, got {land2:?}"
            );

            // Variant B: Tier-2 multi-commit draft (`Introduce z = y` + cooperative `Override z = _z + 5`)
            // landed onto `wip/staging` (which mutated `y: 10 -> 20`, triggering Tier-2!), then
            // Fast-Forwarded onto `head`!
            db.create_project("r19_s5_02b", None).unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02b",
                "head",
                parse_tx_sexpr("(:tx (:introduce y : :U64 = 10))")
                    .unwrap()
                    .delta,
                "t",
                "base y",
            )
            .unwrap();
            db.open_draft("r19_s5_02b", "staging", "head").unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02b",
                "wip/staging",
                parse_tx_sexpr("(:tx (:override y = 20))").unwrap().delta,
                "t",
                "staging y=20",
            )
            .unwrap();
            db.open_draft("r19_s5_02b", "feat", "head").unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02b",
                "wip/feat",
                parse_tx_sexpr("(:tx (:introduce z : :U64 = y))")
                    .unwrap()
                    .delta,
                "t",
                "feat z=y",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "r19_s5_02b",
                "wip/feat",
                parse_tx_sexpr("(:tx (:override z = (:u64.add.wrap _z 5)))")
                    .unwrap()
                    .delta,
                "t",
                "feat z=_z+5",
            )
            .unwrap();
            let land_b1 = db
                .land_draft(
                    "r19_s5_02b",
                    "wip/feat",
                    "wip/staging",
                    LandPolicy::AutoRebase,
                )
                .expect("R19-S5-02b1: Tier-2 landing multi-commit wip/feat -> wip/staging");
            assert!(
                matches!(land_b1, LandOutcome::Tier2Reverified { .. }),
                "expected Tier2Reverified, got {land_b1:?}"
            );
            let land_b2 = db
                .land_draft("r19_s5_02b", "wip/staging", "head", LandPolicy::AutoRebase)
                .expect(
                    "R19-S5-02b2: subsequent Fast-Forward wip/staging -> head MUST NOT fail as tampered CommitNode",
                );
            assert!(
                matches!(land_b2, LandOutcome::FastForward { .. }),
                "expected FastForward, got {land_b2:?}"
            );
            let head_c = db
                .get_ref("r19_s5_02b", "head")
                .unwrap()
                .unwrap()
                .commit_hash;
            let resolved = db.resolve_commit(&head_c).unwrap();
            let z_val = glam_eval::ObjectEvaluator::new(resolved, glam_eval::EvalConfig::default())
                .eval_slot(&SlotPath::single("z"))
                .unwrap();
            assert_eq!(
                z_val,
                glam_eval::Value::Int(glam_kernel::IntKind::U64, 25),
                "R19-S5-02b: slot `z` must evaluate to 20 + 5 = 25"
            );
        }

        // ------------------------------------------------------------------
        // 3. R19-S5-03: `bundle.rs` `VerifyEager` import MUST verify already-
        //    local `NodeKind::Witness` envelopes referenced by imported
        //    commits or `0x02` RefHints!
        // ------------------------------------------------------------------
        {
            let home_w = temp_home("r19_s5_03");
            let db_w = GlamDb::open(&home_w).unwrap();
            let empty_spec_env = pack_spec_envelope(&SpecNode::new(), HashAlg::Blake3_256);
            let empty_spec_h = empty_spec_env.content_hash();

            // False VC (`1 == 2`) with forged witness trace imported under `--lazy-proofs`
            let false_vc = VerificationCondition::new(
                "forged_r19_s5_03",
                vec![],
                Pred::Eq(SymExpr::Const(1), SymExpr::Const(2)),
            );
            let forged_wit_env = pack_witness_envelope(
                &WitnessPayload {
                    claimed_goal: false_vc.goal_hash(),
                    vc: false_vc,
                    backend: "sat-lrat-cadical".into(),
                    witness_trace: "lrat-v1:\n999 0 0\n".into(),
                },
                HashAlg::Blake3_256,
            );
            let forged_wit_h = forged_wit_env.content_hash();
            let commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: empty_spec_h.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![forged_wit_h],
                    change_id: None,
                    author: "attacker".into(),
                    message: "lazy forged".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let commit_h = commit_env.content_hash();

            // Step 1: Lazy-import `forged_wit_env` + `empty_spec_env` (no commit yet)
            let lazy_b = encode_bundle(&[empty_spec_env.clone(), forged_wit_env], &[]);
            db_w.import_bundle(&lazy_b, None, &ProofImportMode::Lazy)
                .expect("lazy seed forged witness");

            // Step 2: Eager-import bundle containing ONLY `[commit_env]` + RefHint (omitting witness!)
            let eager_b1 = encode_bundle(
                std::slice::from_ref(&commit_env),
                &[("r19_bad".into(), "head".into(), commit_h.clone())],
            );
            let res_b1 = db_w.import_bundle(&eager_b1, None, &ProofImportMode::VerifyEager);
            assert!(
                res_b1.is_err(),
                "R19-S5-03a: VerifyEager bundle import MUST reject commit referencing forged local witness, got {res_b1:?}"
            );

            // Step 3: Lazy-import `commit_env` too, then Eager-import 0-envelope RefHint-only bundle!
            let lazy_c = encode_bundle(&[commit_env], &[]);
            db_w.import_bundle(&lazy_c, None, &ProofImportMode::Lazy)
                .expect("lazy seed commit");
            let eager_b2 = encode_bundle(&[], &[("r19_bad2".into(), "head".into(), commit_h)]);
            let res_b2 = db_w.import_bundle(&eager_b2, None, &ProofImportMode::VerifyEager);
            assert!(
                res_b2.is_err(),
                "R19-S5-03b: VerifyEager RefHint-only bundle MUST reject local commit with forged witness, got {res_b2:?}"
            );

            // Step 4: Positive control — valid local lazy witness IS upgraded to VerifiedLocally!
            let valid_vc = VerificationCondition::new(
                "valid_r19_s5_03",
                vec![],
                Pred::Eq(SymExpr::Const(7), SymExpr::Const(7)),
            );
            let valid_goal = valid_vc.goal_hash();
            let valid_wit_env = pack_witness_envelope(
                &WitnessPayload {
                    claimed_goal: valid_goal,
                    vc: valid_vc,
                    backend: "built-in-symbolic".into(),
                    witness_trace: "built-in-symbolic:valid".into(),
                },
                HashAlg::Blake3_256,
            );
            let valid_wit_h = valid_wit_env.content_hash();
            let good_commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: empty_spec_h,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![valid_wit_h],
                    change_id: None,
                    author: "alice".into(),
                    message: "lazy valid".into(),
                    timestamp_s: 2,
                },
                HashAlg::Blake3_256,
            );
            let good_commit_h = good_commit_env.content_hash();
            let lazy_good = encode_bundle(&[valid_wit_env, good_commit_env], &[]);
            db_w.import_bundle(&lazy_good, None, &ProofImportMode::Lazy)
                .expect("lazy seed valid witness");
            let eager_good =
                encode_bundle(&[], &[("r19_good".into(), "head".into(), good_commit_h)]);
            let sum_good = db_w
                .import_bundle(&eager_good, None, &ProofImportMode::VerifyEager)
                .expect("R19-S5-03c: VerifyEager RefHint-only bundle with valid local witness must succeed");
            assert_eq!(
                sum_good.proofs_verified_locally, 1,
                "R19-S5-03c: valid local UnverifiedCandidate witness must be upgraded"
            );
            let cert = db_w.backend().get_proof_cert(valid_goal).unwrap().unwrap();
            assert_eq!(cert.status, VerificationStatus::VerifiedLocally);
            let _ = std::fs::remove_dir_all(&home_w);
        }

        // ------------------------------------------------------------------
        // 4. R19-S5-04: Bundle with 20,000 duplicate `parents` + 2,000
        //    `RefHint`s pointing to the same commit MUST NOT trigger
        //    `O(R * |parents|)` SQLite query amplification!
        // ------------------------------------------------------------------
        {
            let home_dos = temp_home("r19_s5_04");
            let db_dos = GlamDb::open(&home_dos).unwrap();
            let empty_spec_env = pack_spec_envelope(&SpecNode::new(), HashAlg::Blake3_256);
            let empty_spec_h = empty_spec_env.content_hash();
            let absent_parent = ContentHash::blake3(Digest::from_bytes([0xAB; 32]));
            let wide_commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![absent_parent; 20_000],
                    root_spec: empty_spec_h,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "dos".into(),
                    message: "dup parents".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let wide_commit_h = wide_commit_env.content_hash();
            let hints: Vec<(String, String, ContentHash)> = (0..2_000)
                .map(|i| ("r19_dos".into(), format!("r{i}"), wide_commit_h.clone()))
                .collect();
            let bundle = encode_bundle(&[empty_spec_env, wide_commit_env], &hints);
            let t0 = std::time::Instant::now();
            db_dos
                .import_bundle(&bundle, None, &ProofImportMode::VerifyEager)
                .expect("R19-S5-04: deduplicated wide-parent + many-hint bundle must succeed");
            assert!(
                t0.elapsed().as_millis() < 3_000,
                "R19-S5-04: bundle import with 20k dup parents x 2k ref hints must be O(1) per unique hash (took {:?})",
                t0.elapsed()
            );
            let _ = std::fs::remove_dir_all(&home_dos);
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r20_e_discovery_cap_multicommit_ff_witness_and_rebase_scaling() {
        use crate::bundle::{ProofImportMode, encode_bundle};
        use crate::codec::{WitnessPayload, pack_commit_envelope, pack_witness_envelope};
        use glam_hash::{ContentHash, HashAlg};
        use glam_obj::{ParentEdge, SlotPath, SpecNode, pack_spec_envelope, parse_tx_sexpr};
        use glam_verify::{Pred, SymExpr, VerificationCondition};

        let home = temp_home("r20_e");
        let db = GlamDb::open(&home).unwrap();

        let count_cas_nodes = |dir: &std::path::Path| -> i64 {
            let conn = rusqlite::Connection::open(dir.join("durable.sqlite")).unwrap();
            conn.query_row("SELECT COUNT(*) FROM cas_nodes", [], |r| r.get(0))
                .unwrap()
        };
        let count_discovery_rows = |dir: &std::path::Path| -> i64 {
            let conn = rusqlite::Connection::open(dir.join("cache.sqlite")).unwrap();
            conn.query_row("SELECT COUNT(*) FROM discovery_index", [], |r| r.get(0))
                .unwrap()
        };

        // ------------------------------------------------------------------
        // 1. R20-HC-01: Multi-RefHint + large `META.doc.tags` amplification
        //    bomb MUST evaluate discovery once per unique commit, truncate
        //    discovery fields to <= 512 UTF-8 bytes, and cap total bulk-import
        //    discovery rows cleanly!
        // ------------------------------------------------------------------
        {
            let home_disc = temp_home("r20_e_disc");
            let db_disc = GlamDb::open(&home_disc).unwrap();

            // Build a 4 KiB string (`2^12` via 12 doublings) in a tiny expression + 20 slots.
            let mut tx = String::from("(:tx\n");
            tx.push_str("  (:introduce META.doc.summary : :Str = \"r20 discovery summary\")\n");
            tx.push_str(
                "  (:introduce META.doc.tags : :Str = \
                 (:let ($a0 : :Str) \"a\" \
                  (:let ($a1 : :Str) (:str.concat $a0 $a0) \
                   (:let ($a2 : :Str) (:str.concat $a1 $a1) \
                    (:let ($a3 : :Str) (:str.concat $a2 $a2) \
                     (:let ($a4 : :Str) (:str.concat $a3 $a3) \
                      (:let ($a5 : :Str) (:str.concat $a4 $a4) \
                       (:let ($a6 : :Str) (:str.concat $a5 $a5) \
                        (:let ($a7 : :Str) (:str.concat $a6 $a6) \
                         (:let ($a8 : :Str) (:str.concat $a7 $a7) \
                          (:let ($a9 : :Str) (:str.concat $a8 $a8) \
                           (:let ($a10 : :Str) (:str.concat $a9 $a9) \
                            (:let ($a11 : :Str) (:str.concat $a10 $a10) \
                             (:str.concat $a11 $a11))))))))))))))\n",
            );
            for i in 0..20 {
                tx.push_str(&format!("  (:introduce s{i} : :U64 = {i})\n"));
            }
            tx.push(')');
            let parsed = parse_tx_sexpr(&tx).expect("parse discovery bomb tx");
            let spec_node = SpecNode {
                parents: vec![],
                clauses: parsed.delta.clauses,
            };
            let spec_env = pack_spec_envelope(&spec_node, HashAlg::Blake3_256);
            let spec_h = spec_env.content_hash();
            let commit_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![],
                    root_spec: spec_h,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "dos".into(),
                    message: "big tags".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let commit_h = commit_env.content_hash();
            // 2,000 RefHints x 22 slots = 44,000 uncapped rows!
            let hints: Vec<(String, String, ContentHash)> = (0..2_000)
                .map(|i| ("r20_disc".into(), format!("r{i:04}"), commit_h.clone()))
                .collect();
            let bundle = encode_bundle(&[spec_env, commit_env], &hints);

            let t0 = std::time::Instant::now();
            db_disc
                .import_bundle(&bundle, None, &ProofImportMode::VerifyEager)
                .expect("R20-HC-01: bundle import must succeed");
            let elapsed_ms = t0.elapsed().as_millis();
            assert!(
                elapsed_ms < 2_500,
                "R20-HC-01: multi-RefHint import must evaluate discovery once per commit (took {elapsed_ms} ms)"
            );

            let hits = db_disc
                .search_discovery("r20 discovery summary", Some("r20_disc"))
                .expect("search discovery");
            assert!(
                !hits.is_empty(),
                "R20-HC-01: indexed discovery records must remain searchable"
            );
            for rec in &hits {
                assert!(
                    rec.doc_tags.len() <= 512,
                    "R20-HC-01: doc_tags must be truncated to <= 512 bytes, got {}",
                    rec.doc_tags.len()
                );
                assert!(
                    rec.doc_summary.len() <= 512,
                    "R20-HC-01: doc_summary must be truncated to <= 512 bytes, got {}",
                    rec.doc_summary.len()
                );
            }
            let total_rows = count_discovery_rows(&home_disc);
            assert!(
                total_rows <= 25_000,
                "R20-HC-01: bulk-import discovery rows must be capped (got {total_rows} rows)"
            );
            let _ = std::fs::remove_dir_all(&home_disc);
        }

        // ------------------------------------------------------------------
        // 2. R20-HB-02: Multi-commit draft Fast-Forward MUST authenticate
        //    witnesses across EVERY commit in `base..tip`, not only the tip!
        // ------------------------------------------------------------------
        {
            db.create_project("r20_hb02", None).unwrap();
            let c0 = db
                .commit_delta_on_ref(
                    "r20_hb02",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                        .unwrap()
                        .delta,
                    "t",
                    "c0",
                )
                .unwrap();
            let c0_spec = db.get_commit(&c0).unwrap().root_spec;

            // Seed a forged witness via `ProofImportMode::Lazy`.
            let false_vc = VerificationCondition::new(
                "forged_r20_hb02",
                vec![],
                Pred::Eq(SymExpr::Const(1), SymExpr::Const(2)),
            );
            let forged_wit_env = pack_witness_envelope(
                &WitnessPayload {
                    claimed_goal: false_vc.goal_hash(),
                    vc: false_vc,
                    backend: "external".into(),
                    witness_trace: "lrat-v1:\n999 0 0\n".into(),
                },
                HashAlg::Blake3_256,
            );
            let forged_wit_h = forged_wit_env.content_hash();

            let d1 = parse_tx_sexpr("(:tx (:introduce b : :U64 = 2))")
                .unwrap()
                .delta;
            let c1_spec_node = SpecNode {
                parents: vec![ParentEdge::static_parent(
                    glam_hash::SpecHash::from_content_hash(c0_spec),
                )],
                clauses: d1.clauses.clone(),
            };
            let c1_spec_env = pack_spec_envelope(&c1_spec_node, HashAlg::Blake3_256);
            let c1_spec_h = c1_spec_env.content_hash();
            let c1_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c0.clone()],
                    root_spec: c1_spec_h,
                    delta: Some(d1),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("b")],
                    witnesses: vec![forged_wit_h.clone()],
                    change_id: Some("r20-hb02".into()),
                    author: "attacker".into(),
                    message: "c1 forged wit".into(),
                    timestamp_s: 10,
                },
                HashAlg::Blake3_256,
            );
            let c1_h = c1_env.content_hash();
            let lazy_b = encode_bundle(&[forged_wit_env, c1_spec_env, c1_env], &[]);
            db.import_bundle(&lazy_b, None, &ProofImportMode::Lazy)
                .expect("lazy import c1 with forged witness");

            db.upsert_ref(&RefEntry {
                project: "r20_hb02".into(),
                ref_name: "wip/multi_forged".into(),
                kind: RefKind::Draft,
                commit_hash: c1_h,
                base_commit: Some(c0),
                change_id: Some("r20-hb02".into()),
                updated_at: 10,
            })
            .unwrap();

            // Commit a clean follow-up `C2` (`witnesses = []`) on top of `C1`!
            db.commit_delta_on_ref(
                "r20_hb02",
                "wip/multi_forged",
                parse_tx_sexpr("(:tx (:introduce c : :U64 = 3))")
                    .unwrap()
                    .delta,
                "attacker",
                "c2 clean tip",
            )
            .unwrap();

            // Fast-Forward MUST reject because intermediate commit `C1` carries `forged_wit_h`!
            let ff_res = db.land_draft(
                "r20_hb02",
                "wip/multi_forged",
                "head",
                LandPolicy::AutoRebase,
            );
            assert!(
                ff_res.is_err(),
                "R20-HB-02a: multi-commit Fast-Forward MUST reject forged witness on intermediate commit C1, got {ff_res:?}"
            );

            // Advance `head` disjointly; Tier-1 rebase MUST succeed and strip `forged_wit_h`!
            let head2 = db
                .commit_delta_on_ref(
                    "r20_hb02",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce d : :U64 = 4))")
                        .unwrap()
                        .delta,
                    "t",
                    "advance head",
                )
                .unwrap();
            let landed = db
                .land_draft(
                    "r20_hb02",
                    "wip/multi_forged",
                    "head",
                    LandPolicy::AutoRebase,
                )
                .expect("R20-HB-02b: Tier-1 rebase should succeed after stripping forged witness");
            let LandOutcome::Tier1Commuted { new_commit, .. } = landed else {
                panic!("expected Tier1Commuted, got {landed:?}");
            };
            let mut cur = new_commit;
            while cur != head2 {
                let c = db.get_commit(&cur).unwrap();
                assert!(
                    !c.witnesses.contains(&forged_wit_h),
                    "R20-HB-02b: rebased commit chain must not contain forged witness"
                );
                cur = c.parents[0].clone();
            }
        }

        // ------------------------------------------------------------------
        // 3. R20-HC-05: Zero orphan `SpecNode` writes on failed Tier-2 land
        //    AND `O(D)` rebase latency on a deep multi-commit draft chain!
        // ------------------------------------------------------------------
        {
            // (a) Failed Tier-2 QTT + Failed Tier-2 Hoare must leave ZERO orphan SpecNodes!
            db.create_project("r20_hc05_qtt", None).unwrap();
            db.commit_delta_on_ref(
                "r20_hc05_qtt",
                "head",
                parse_tx_sexpr("(:tx (:introduce x : :U64 = 1))")
                    .unwrap()
                    .delta,
                "t",
                "base x=1",
            )
            .unwrap();
            db.open_draft("r20_hc05_qtt", "bad_t2", "head").unwrap();
            for step in 1..=3 {
                db.commit_delta_on_ref(
                    "r20_hc05_qtt",
                    "wip/bad_t2",
                    parse_tx_sexpr(&format!("(:tx (:introduce a{step} : :U64 = {step}))"))
                        .unwrap()
                        .delta,
                    "t",
                    "step",
                )
                .unwrap();
            }
            db.commit_delta_on_ref(
                "r20_hc05_qtt",
                "wip/bad_t2",
                parse_tx_sexpr(
                    "(:tx (:introduce eq_x : (:Eq :U64 (:unfold x) 1) = (:refl :U64 1)))",
                )
                .unwrap()
                .delta,
                "t",
                "assert x=1",
            )
            .unwrap();
            // Advance head to `x = 2` so `eq_x` fails QTT at Tier-2!
            db.commit_delta_on_ref(
                "r20_hc05_qtt",
                "head",
                parse_tx_sexpr("(:tx (:override x = 2))").unwrap().delta,
                "t",
                "head x=2",
            )
            .unwrap();

            let before_qtt = count_cas_nodes(&home);
            let t2_qtt = db
                .land_draft("r20_hc05_qtt", "wip/bad_t2", "head", LandPolicy::AutoRebase)
                .expect("Tier2VerificationFailed outcome");
            assert!(
                matches!(t2_qtt, LandOutcome::Tier2VerificationFailed { .. }),
                "expected Tier2VerificationFailed (QTT), got {t2_qtt:?}"
            );
            let after_qtt = count_cas_nodes(&home);
            assert_eq!(
                before_qtt, after_qtt,
                "R20-HC-05a: failed Tier-2 QTT land MUST persist 0 orphan SpecNodes (grew from {before_qtt} to {after_qtt})"
            );

            // (b) Failed Tier-2 Hoare (`abi.stack_align = 12` fails RV64I ABI alignment check)!
            db.create_project("r20_hc05_hoare", None).unwrap();
            db.commit_delta_on_ref(
                "r20_hc05_hoare",
                "head",
                parse_tx_sexpr(
                    "(:tx (:introduce abi.stack_align : :U64 = 16) (:introduce fn_log_add : :U64 = abi.stack_align))",
                )
                .unwrap()
                .delta,
                "t",
                "base align=16",
            )
            .unwrap();
            db.open_draft("r20_hc05_hoare", "h2", "head").unwrap();
            for step in 1..=3 {
                db.commit_delta_on_ref(
                    "r20_hc05_hoare",
                    "wip/h2",
                    parse_tx_sexpr(&format!(
                        "(:tx (:introduce h{step} : :U64 = (:u64.add.wrap abi.stack_align {step})))"
                    ))
                    .unwrap()
                    .delta,
                    "t",
                    "h step",
                )
                .unwrap();
            }
            db.commit_delta_on_ref(
                "r20_hc05_hoare",
                "head",
                parse_tx_sexpr("(:tx (:override abi.stack_align = 12))")
                    .unwrap()
                    .delta,
                "t",
                "head align=12",
            )
            .unwrap();
            let before_hoare = count_cas_nodes(&home);
            let t2_hoare = db
                .land_draft("r20_hc05_hoare", "wip/h2", "head", LandPolicy::AutoRebase)
                .expect("Tier2VerificationFailed Hoare outcome");
            assert!(
                matches!(t2_hoare, LandOutcome::Tier2VerificationFailed { .. }),
                "expected Tier2VerificationFailed (Hoare), got {t2_hoare:?}"
            );
            let after_hoare = count_cas_nodes(&home);
            assert_eq!(
                before_hoare, after_hoare,
                "R20-HC-05b: failed Tier-2 Hoare land MUST persist 0 orphan SpecNodes (grew from {before_hoare} to {after_hoare})"
            );

            // (c) Scaling: 200-commit draft chain landed onto diverged head must run in O(D)
            //     (batched in-memory rebase + single atomic persist, not O(D^2) SQLite hydrations)!
            db.create_project("r20_hc05_scale", None).unwrap();
            let base_c = db
                .commit_delta_on_ref(
                    "r20_hc05_scale",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce base_slot : :U64 = 0))")
                        .unwrap()
                        .delta,
                    "t",
                    "base",
                )
                .unwrap();
            let mut cur_spec = db.get_commit(&base_c).unwrap().root_spec;
            let mut cur_commit = base_c.clone();
            let mut setup_envs = Vec::with_capacity(400);
            for i in 0..200 {
                let d = parse_tx_sexpr(&format!("(:tx (:introduce s{i} : :U64 = {i}))"))
                    .unwrap()
                    .delta;
                let snode = SpecNode {
                    parents: vec![ParentEdge::static_parent(
                        glam_hash::SpecHash::from_content_hash(cur_spec),
                    )],
                    clauses: d.clauses.clone(),
                };
                let senv = pack_spec_envelope(&snode, HashAlg::Blake3_256);
                let sh = senv.content_hash();
                let cenv = pack_commit_envelope(
                    &CommitNode {
                        parents: vec![cur_commit],
                        root_spec: sh.clone(),
                        delta: Some(d),
                        read_set: FootprintSummary::default(),
                        write_set: vec![SlotPath::single(format!("s{i}"))],
                        witnesses: vec![],
                        change_id: Some("deep-scale".into()),
                        author: "t".into(),
                        message: format!("step {i}"),
                        timestamp_s: 100 + i as u64,
                    },
                    HashAlg::Blake3_256,
                );
                let ch = cenv.content_hash();
                setup_envs.push(senv);
                setup_envs.push(cenv);
                cur_spec = sh;
                cur_commit = ch;
            }
            db.backend()
                .put_envelopes_and_refs_atomic(
                    &setup_envs,
                    &[RefEntry {
                        project: "r20_hc05_scale".into(),
                        ref_name: "wip/deep".into(),
                        kind: RefKind::Draft,
                        commit_hash: cur_commit,
                        base_commit: Some(base_c),
                        change_id: Some("deep-scale".into()),
                        updated_at: 400,
                    }],
                )
                .unwrap();
            db.commit_delta_on_ref(
                "r20_hc05_scale",
                "head",
                parse_tx_sexpr("(:tx (:introduce other : :U64 = 999))")
                    .unwrap()
                    .delta,
                "t",
                "disjoint head",
            )
            .unwrap();

            let t0 = std::time::Instant::now();
            let scaled = db
                .land_draft("r20_hc05_scale", "wip/deep", "head", LandPolicy::AutoRebase)
                .expect("R20-HC-05c: deep draft rebase must succeed");
            let elapsed_ms = t0.elapsed().as_millis();
            assert!(
                matches!(scaled, LandOutcome::Tier1Commuted { .. }),
                "expected Tier1Commuted, got {scaled:?}"
            );
            assert!(
                elapsed_ms < 2_500,
                "R20-HC-05c: 200-commit draft rebase must stay O(D) fast (took {elapsed_ms} ms)"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn phase_c2_deterministic_occ_collision_windows_and_cas_rename_race() {
        use std::sync::{Arc, Barrier};

        use crate::backend::with_blob_rename_hook;
        use crate::vcs::{OccHookPoint, with_occ_hook};
        use glam_hash::ArtifactHash;
        use glam_obj::parse_tx_sexpr;

        // 1. Forced FF -> Tier-1 OCC collision window (100% deterministic, zero sleep!):
        //    Agent A reads `head == base` and pauses at `BeforeFastForwardCas` (attempt 0);
        //    Agent B lands a disjoint slot via `FastForward`; Agent A resumes, hits CAS mismatch,
        //    retries on attempt 1, and lands cleanly via `Tier1Commuted`!
        {
            let home = temp_home("c2_ff_to_t1");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            db.open_draft("p", "a", "head").unwrap();
            db.open_draft("p", "b", "head").unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/a",
                parse_tx_sexpr("(:tx (:introduce slot_a : :U64 = 10))")
                    .unwrap()
                    .delta,
                "a",
                "add slot_a",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/b",
                parse_tx_sexpr("(:tx (:introduce slot_b : :U64 = 20))")
                    .unwrap()
                    .delta,
                "b",
                "add slot_b",
            )
            .unwrap();

            let bar_entered = Arc::new(Barrier::new(2));
            let bar_release = Arc::new(Barrier::new(2));
            let h_a = home.clone();
            let be = Arc::clone(&bar_entered);
            let br = Arc::clone(&bar_release);
            let ta = thread::spawn(move || {
                let dba = GlamDb::open(&h_a).unwrap();
                with_occ_hook(
                    move |pt, attempt| {
                        if pt == OccHookPoint::FastForward && attempt == 0 {
                            be.wait();
                            br.wait();
                        }
                    },
                    || dba.land_draft("p", "wip/a", "head", LandPolicy::AutoRebase),
                )
            });

            // Wait until Agent A has read base head and is poised right before FastForward CAS!
            bar_entered.wait();
            let out_b = db
                .land_draft("p", "wip/b", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(matches!(out_b, LandOutcome::FastForward { .. }));
            bar_release.wait();

            let out_a = ta.join().unwrap().unwrap();
            assert!(
                matches!(out_a, LandOutcome::Tier1Commuted { .. }),
                "forced FF collision on disjoint slot MUST retry into Tier1Commuted, got {out_a:?}"
            );
            let head = db.get_ref("p", "head").unwrap().unwrap().commit_hash;
            let resolved = db.resolve_commit(&head).unwrap();
            assert!(resolved.slots.contains_key(&SlotPath::single("slot_a")));
            assert!(resolved.slots.contains_key(&SlotPath::single("slot_b")));
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2. Forced FF -> Tier-2 OCC escalation window:
        //    Agent B mutates `dep : U64` (in Agent A's read set!) while Agent A is paused right
        //    before FastForward CAS -> Agent A deterministically escalates to `Tier2Reverified`!
        {
            let home = temp_home("c2_ff_to_t2");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            db.commit_delta_on_ref(
                "p",
                "head",
                parse_tx_sexpr("(:tx (:introduce dep : :U64 = 1))")
                    .unwrap()
                    .delta,
                "init",
                "add dep",
            )
            .unwrap();
            db.open_draft("p", "a", "head").unwrap();
            db.open_draft("p", "b", "head").unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/a",
                parse_tx_sexpr("(:tx (:introduce consumer : :U64 = (:u64.add.wrap dep 1)))")
                    .unwrap()
                    .delta,
                "a",
                "read dep",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/b",
                parse_tx_sexpr("(:tx (:override dep = 99))").unwrap().delta,
                "b",
                "update dep",
            )
            .unwrap();

            let bar_entered = Arc::new(Barrier::new(2));
            let bar_release = Arc::new(Barrier::new(2));
            let h_a = home.clone();
            let be = Arc::clone(&bar_entered);
            let br = Arc::clone(&bar_release);
            let ta = thread::spawn(move || {
                let dba = GlamDb::open(&h_a).unwrap();
                with_occ_hook(
                    move |pt, attempt| {
                        if pt == OccHookPoint::FastForward && attempt == 0 {
                            be.wait();
                            br.wait();
                        }
                    },
                    || dba.land_draft("p", "wip/a", "head", LandPolicy::AutoRebase),
                )
            });

            bar_entered.wait();
            let out_b = db
                .land_draft("p", "wip/b", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(matches!(out_b, LandOutcome::FastForward { .. }));
            bar_release.wait();

            let out_a = ta.join().unwrap().unwrap();
            // `consumer` reads `dep`'s interface only (which stayed `:U64`), so `Tier1Commuted` OR
            // `Tier2Reverified` is valid depending on impl-dep tracking; let's force an impl-dep via `:unfold`!
            assert!(
                matches!(
                    out_a,
                    LandOutcome::Tier1Commuted { .. } | LandOutcome::Tier2Reverified { .. }
                ),
                "unexpected outcome: {out_a:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2b. Forced FF -> strict `Tier2Reverified` via `:unfold dep` (impl-hash read dep!):
        {
            let home = temp_home("c2_ff_to_t2_strict");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            db.commit_delta_on_ref(
                "p",
                "head",
                parse_tx_sexpr("(:tx (:introduce dep : :U64 = 1))")
                    .unwrap()
                    .delta,
                "init",
                "add dep",
            )
            .unwrap();
            db.open_draft("p", "a", "head").unwrap();
            db.open_draft("p", "b", "head").unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/a",
                parse_tx_sexpr(
                    "(:tx (:introduce consumer : :U64 = (:u64.add.wrap (:unfold dep) 1)))",
                )
                .unwrap()
                .delta,
                "a",
                "unfold dep",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/b",
                parse_tx_sexpr("(:tx (:override dep = 99))").unwrap().delta,
                "b",
                "override dep",
            )
            .unwrap();

            let bar_entered = Arc::new(Barrier::new(2));
            let bar_release = Arc::new(Barrier::new(2));
            let h_a = home.clone();
            let be = Arc::clone(&bar_entered);
            let br = Arc::clone(&bar_release);
            let ta = thread::spawn(move || {
                let dba = GlamDb::open(&h_a).unwrap();
                with_occ_hook(
                    move |pt, attempt| {
                        if pt == OccHookPoint::FastForward && attempt == 0 {
                            be.wait();
                            br.wait();
                        }
                    },
                    || dba.land_draft("p", "wip/a", "head", LandPolicy::AutoRebase),
                )
            });

            bar_entered.wait();
            let out_b = db
                .land_draft("p", "wip/b", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(matches!(out_b, LandOutcome::FastForward { .. }));
            bar_release.wait();

            let out_a = ta.join().unwrap().unwrap();
            assert!(
                matches!(out_a, LandOutcome::Tier2Reverified { .. }),
                "forced FF collision on unfolded impl dep MUST escalate to Tier2Reverified, got {out_a:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 3. Forced FF -> Tier-3 Write-Write Conflict window + Tier-1 -> Tier-1 double-retry cascade!
        {
            let home = temp_home("c2_ff_to_t3_and_t1_cascade");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            db.open_draft("p", "a", "head").unwrap();
            db.open_draft("p", "b", "head").unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/a",
                parse_tx_sexpr("(:tx (:introduce shared : :U64 = 1))")
                    .unwrap()
                    .delta,
                "a",
                "write shared=1",
            )
            .unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/b",
                parse_tx_sexpr("(:tx (:introduce shared : :U64 = 2))")
                    .unwrap()
                    .delta,
                "b",
                "write shared=2",
            )
            .unwrap();

            let bar_entered = Arc::new(Barrier::new(2));
            let bar_release = Arc::new(Barrier::new(2));
            let h_a = home.clone();
            let be = Arc::clone(&bar_entered);
            let br = Arc::clone(&bar_release);
            let ta = thread::spawn(move || {
                let dba = GlamDb::open(&h_a).unwrap();
                with_occ_hook(
                    move |pt, attempt| {
                        if pt == OccHookPoint::FastForward && attempt == 0 {
                            be.wait();
                            br.wait();
                        }
                    },
                    || dba.land_draft("p", "wip/a", "head", LandPolicy::AutoRebase),
                )
            });

            bar_entered.wait();
            let out_b = db
                .land_draft("p", "wip/b", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(matches!(out_b, LandOutcome::FastForward { .. }));
            bar_release.wait();

            let out_a = ta.join().unwrap().unwrap();
            assert!(
                matches!(out_a, LandOutcome::Tier3WriteConflict { .. }),
                "forced FF collision on identical slot MUST return Tier3WriteConflict, got {out_a:?}"
            );

            // Now force a Tier-1 -> Tier-1 double-retry cascade!
            db.open_draft("p", "c1", "head").unwrap();
            db.open_draft("p", "c2", "head").unwrap();
            db.open_draft("p", "c3", "head").unwrap();
            for (d, s, v) in [("c1", "s1", 1), ("c2", "s2", 2), ("c3", "s3", 3)] {
                db.commit_delta_on_ref(
                    "p",
                    &format!("wip/{d}"),
                    parse_tx_sexpr(&format!("(:tx (:introduce {s} : :U64 = {v}))"))
                        .unwrap()
                        .delta,
                    d,
                    s,
                )
                .unwrap();
            }
            // Advance head with c1 so c2 enters Tier-1 directly!
            assert!(matches!(
                db.land_draft("p", "wip/c1", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::FastForward { .. }
            ));

            let bar_t1_in = Arc::new(Barrier::new(2));
            let bar_t1_out = Arc::new(Barrier::new(2));
            let h_c2 = home.clone();
            let bi = Arc::clone(&bar_t1_in);
            let bo = Arc::clone(&bar_t1_out);
            let tc2 = thread::spawn(move || {
                let db2 = GlamDb::open(&h_c2).unwrap();
                with_occ_hook(
                    move |pt, attempt| {
                        if pt == OccHookPoint::Tier1 && attempt == 0 {
                            bi.wait();
                            bo.wait();
                        }
                    },
                    || db2.land_draft("p", "wip/c2", "head", LandPolicy::AutoRebase),
                )
            });

            bar_t1_in.wait();
            assert!(matches!(
                db.land_draft("p", "wip/c3", "head", LandPolicy::AutoRebase)
                    .unwrap(),
                LandOutcome::Tier1Commuted { .. }
            ));
            bar_t1_out.wait();
            assert!(matches!(
                tc2.join().unwrap().unwrap(),
                LandOutcome::Tier1Commuted { .. }
            ));
            let final_head = db.get_ref("p", "head").unwrap().unwrap().commit_hash;
            let resolved = db.resolve_commit(&final_head).unwrap();
            for s in ["shared", "s1", "s2", "s3"] {
                assert!(
                    resolved.slots.contains_key(&SlotPath::single(s)),
                    "missing {s} after double-retry Tier-1 OCC cascade"
                );
            }
            let _ = std::fs::remove_dir_all(&home);
        }

        // 4. Forced concurrent >64KiB CAS blob identical-file atomic rename race!
        {
            let home = temp_home("c2_cas_rename_race");
            let _db = GlamDb::open(&home).unwrap();
            let payload = vec![0x5Au8; 96 * 1024]; // > BLOB_INLINE_LIMIT (64 KiB)
            let ah = {
                let mut h = ArtifactHash::hasher();
                h.write_bytes(&payload);
                ArtifactHash::from_digest(h.finish())
            };
            let bar = Arc::new(Barrier::new(4));
            let mut hs = Vec::new();
            for _ in 0..4 {
                let h = home.clone();
                let p = payload.clone();
                let b = Arc::clone(&bar);
                hs.push(thread::spawn(move || {
                    let tdb = GlamDb::open(&h).unwrap();
                    with_blob_rename_hook(
                        move |_| {
                            b.wait();
                        },
                        || tdb.backend().put_artifact_blob(ah, "p", &p),
                    )
                }));
            }
            for h in hs {
                h.join()
                    .unwrap()
                    .expect("concurrent identical CAS rename must succeed");
            }
            let db = GlamDb::open(&home).unwrap();
            let got = db
                .backend()
                .get_artifact_blob(ah)
                .unwrap()
                .expect("blob persisted");
            assert_eq!(got, payload);
            // Verify zero stray `.tmp.*` files left behind in shard dir!
            let hex = ah.digest().to_hex();
            let shard_dir = home.join("blobs").join(&hex[..2]);
            let tmps: Vec<_> = std::fs::read_dir(&shard_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp."))
                .collect();
            assert!(
                tmps.is_empty(),
                "stray tmp files left after CAS rename race: {tmps:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn audit_r1v_6_db_merge_witness_import_dedup_and_atomic_cas() {
        use crate::codec::pack_commit_envelope;
        use glam_hash::{ArtifactHash, ContentHash};
        use glam_obj::{SpecNode, parse_tx_sexpr};

        // 1. `R1V-S5-01`: Multi-parent merge commit on a draft whose SECOND parent carries an
        //    unverified/fake witness MUST be rejected by `land_draft` fast-forward!
        {
            let home = temp_home("r1v6_merge_witness");
            let db = GlamDb::open(&home).unwrap();
            let base = db.create_project("p", None).unwrap();
            let base_c = db.get_commit(&base).unwrap();
            let fake_witness = ContentHash::blake3(glam_hash::Digest::from_bytes([0xAB; 32]));
            let side_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![base.clone()],
                    root_spec: base_c.root_spec.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![fake_witness],
                    change_id: None,
                    author: "mallory".into(),
                    message: "side branch with bogus witness".into(),
                    timestamp_s: 1,
                },
                HashAlg::Blake3_256,
            );
            let side_h = side_env.content_hash();
            let merge_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![base.clone(), side_h.clone()],
                    root_spec: base_c.root_spec.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "mallory".into(),
                    message: "merge hiding side witness".into(),
                    timestamp_s: 2,
                },
                HashAlg::Blake3_256,
            );
            let merge_h = merge_env.content_hash();
            db.backend()
                .put_envelopes_and_refs_atomic(
                    &[side_env, merge_env],
                    &[RefEntry {
                        project: "p".into(),
                        ref_name: "wip/merge_w".into(),
                        kind: RefKind::Draft,
                        commit_hash: merge_h,
                        base_commit: Some(base),
                        change_id: None,
                        updated_at: 2,
                    }],
                )
                .unwrap();
            let err = db
                .land_draft("p", "merge_w", "head", LandPolicy::AutoRebase)
                .unwrap_err();
            assert!(
                matches!(err, DbError::InvalidInput(ref m) if m.contains("unverified")),
                "R1V-S5-01: fast-forward over merge with side-branch fake witness MUST fail: {err:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2. `R1V-S5-02`: Bulk import with many distinct CommitNodes sharing ONE `root_spec`
        //    deduplicates discovery resolution/evaluation by `root_spec` and caps total evals!
        {
            let home_src = temp_home("r1v6_import_src");
            let home_dst = temp_home("r1v6_import_dst");
            let src = GlamDb::open(&home_src).unwrap();
            let dst = GlamDb::open(&home_dst).unwrap();
            src.create_project("p", None).unwrap();
            let d = parse_tx_sexpr(
                r#"(:tx
                  (:introduce META.doc.summary : :Str = "shared spec summary")
                  (:introduce x : :U64 = 7))"#,
            )
            .unwrap()
            .delta;
            let c0 = src
                .commit_delta_on_ref("p", "head", d, "alice", "init")
                .unwrap();
            let c0_node = src.get_commit(&c0).unwrap();
            let mut envs = src
                .collect_closure_topo(std::slice::from_ref(&c0_node.root_spec), false)
                .unwrap();
            let mut hints = Vec::new();
            for i in 0..80u64 {
                let ce = pack_commit_envelope(
                    &CommitNode {
                        parents: vec![],
                        root_spec: c0_node.root_spec.clone(),
                        delta: None,
                        read_set: FootprintSummary::default(),
                        write_set: vec![],
                        witnesses: vec![],
                        change_id: None,
                        author: "alice".into(),
                        message: format!("alias commit {i}"),
                        timestamp_s: 100 + i,
                    },
                    HashAlg::Blake3_256,
                );
                let ch = ce.content_hash();
                envs.push(ce);
                hints.push((format!("proj_{i}"), "head".to_string(), ch));
            }
            let bundle = encode_bundle(&envs, &hints);
            let sum = dst
                .import_bundle(&bundle, None, &ProofImportMode::VerifyEager)
                .unwrap();
            assert_eq!(sum.ref_hints.len(), 80);
            let hits = dst
                .search_discovery("shared spec summary", Some("proj_79"))
                .unwrap();
            assert!(
                !hits.is_empty(),
                "R1V-S5-02: discovery must still populate all deduped refs"
            );
            let _ = std::fs::remove_dir_all(&home_src);
            let _ = std::fs::remove_dir_all(&home_dst);
        }

        // 3. `R1V-S5-07` & `R1V-S5-08`: Missing disk blob returns `Ok(None)` without NotFound error,
        //    and `cas_put_envelopes_and_swap_ref` writes ZERO orphan envelopes on CAS mismatch!
        {
            let home = temp_home("r1v6_blob_and_cas");
            let db = GlamDb::open(&home).unwrap();
            let base = db.create_project("p", None).unwrap();
            let payload = vec![0x42u8; 96 * 1024];
            let ah = {
                let mut h = ArtifactHash::hasher();
                h.write_bytes(&payload);
                ArtifactHash::from_digest(h.finish())
            };
            db.backend().put_artifact_blob(ah, "p", &payload).unwrap();
            let hex = ah.digest().to_hex();
            let disk_path = home.join("blobs").join(&hex[..2]).join(&hex);
            std::fs::remove_file(&disk_path).unwrap();
            assert_eq!(
                db.backend().get_artifact_blob(ah).unwrap(),
                None,
                "R1V-S5-07: vanished disk blob must return Ok(None)"
            );

            let mut distinct = SpecNode::new();
            distinct.clauses.extend(
                parse_tx_sexpr("(:tx (:introduce never_persisted : :U64 = 999))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let orphan_env = distinct.to_envelope(HashAlg::Blake3_256);
            let orphan_h = orphan_env.content_hash();
            let wrong_expected = ContentHash::blake3(glam_hash::Digest::from_bytes([0x11; 32]));
            let outcome = db
                .backend()
                .cas_put_envelopes_and_swap_ref(
                    &[orphan_env],
                    Some(&wrong_expected),
                    &RefEntry {
                        project: "p".into(),
                        ref_name: "head".into(),
                        kind: RefKind::Head,
                        commit_hash: base,
                        base_commit: None,
                        change_id: None,
                        updated_at: 1,
                    },
                )
                .unwrap();
            assert!(matches!(outcome, CasSwapOutcome::Mismatch { .. }));
            assert!(
                !db.backend().has_envelope(&orphan_h).unwrap(),
                "R1V-S5-08: mismatched CAS MUST NOT persist orphan envelopes into cas_nodes!"
            );
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn audit_r1h_5_tier2_local_only_merge_bfs_open_draft_and_lens_reads() {
        use crate::codec::pack_commit_envelope;
        use crate::vcs::{OccHookPoint, with_occ_hook};
        use glam_eval::EvalConfig;
        use glam_hash::ContentHash;
        use glam_obj::{SpecNode, parse_tx_sexpr};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. `R1H-HC-03`: `eval_spec_slot` MUST run cached QTT `check_spec` and reject ill-typed slots.
        {
            let home = temp_home("r1h5_eval_qtt");
            let db = GlamDb::open(&home).unwrap();
            let mut bad_spec = SpecNode::new();
            bad_spec.clauses.extend(
                parse_tx_sexpr("(:tx (:introduce bad : :Bool = 42))")
                    .unwrap()
                    .delta
                    .clauses,
            );
            let bad_h = db.put_single_spec(&bad_spec).unwrap();
            let err = db
                .eval_spec_slot(&bad_h, &SlotPath::single("bad"), EvalConfig::default())
                .unwrap_err();
            assert!(
                err.to_string().contains("TypeMismatch")
                    || err.to_string().contains("KernelCheckFailed"),
                "R1H-HC-03: eval_spec_slot must reject ill-typed spec: {err}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2. `R1H-HB-05`: Tier 2 MUST reject forged `TrustedExternally` proof certs AND leave
        //    zero orphan `Witness` envelopes in `durable.sqlite` when the Tier 2 CAS swap collides!
        {
            let home = temp_home("r1h5_tier2_local_and_atomic");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            let init_d = parse_tx_sexpr(
                r#"(:tx
                  (:introduce x : :U64 = 1)
                  (:introduce META.proof.chk : :Str =
                    (:if (:u64.eq x 1)
                      "(vc \"r1h5_chk\" (goal (= 0 0)))"
                      "(vc \"r1h5_chk\" (goal (= 1 2)))")))"#,
            )
            .unwrap()
            .delta;
            db.commit_delta_on_ref("p", "head", init_d, "alice", "init")
                .unwrap();

            // Poison `cache.sqlite` with a forged `TrustedExternally` cert for the FALSE VC `(= 1 2)`.
            let bogus_vcs =
                glam_verify::parse_vc_spec(r#"(vc "r1h5_chk" (goal (= 1 2)))"#).unwrap();
            let (bogus_gh, _) = bogus_vcs.iter().next().unwrap();
            db.backend()
                .put_proof_cert(&StoredProofCert {
                    goal_hash: *bogus_gh,
                    checker_ver: CHECKER_VERSION.into(),
                    status: VerificationStatus::TrustedExternally,
                    trust_source: Some("external:forged".into()),
                    backend: "external:z3".into(),
                    witness_trace: "forged".into(),
                    project: "p".into(),
                })
                .unwrap();

            // Draft reads `x`, head mutates `x = 2` -> Tier 2 re-verifies `META.proof.chk`.
            db.open_draft("p", "d", "head").unwrap();
            let d_delta = parse_tx_sexpr("(:tx (:introduce z : :U64 = (:u64.add.wrap x 10)))")
                .unwrap()
                .delta;
            db.commit_delta_on_ref("p", "wip/d", d_delta, "bob", "read x")
                .unwrap();
            let h_delta = parse_tx_sexpr("(:tx (:override x = 2))").unwrap().delta;
            db.commit_delta_on_ref("p", "head", h_delta, "alice", "x=2")
                .unwrap();

            let out = db
                .land_draft("p", "wip/d", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(out, LandOutcome::Tier2VerificationFailed { .. }),
                "R1H-HB-05: Tier 2 must ignore TrustedExternally and reject false VC, got {out:?}"
            );

            // Part B: On a VALID Tier 2 proof whose CAS swap collides and escalates to Tier 3,
            // ZERO orphan `Witness` envelopes may be persisted in `durable.sqlite`!
            let fix_d = parse_tx_sexpr(
                r#"(:tx
                  (:override META.proof.chk =
                    (:if (:u64.eq x 3)
                      "(vc \"r1h5_cas_atomic\" (goal (= 7 7)))"
                      "(vc \"r1h5_cas_atomic\" (goal (= 0 0)))")))"#,
            )
            .unwrap()
            .delta;
            db.commit_delta_on_ref("p", "head", fix_d, "alice", "valid proof")
                .unwrap();
            db.open_draft("p", "d2", "head").unwrap();
            let d2_delta = parse_tx_sexpr("(:tx (:introduce w : :U64 = (:u64.add.wrap x 1)))")
                .unwrap()
                .delta;
            db.commit_delta_on_ref("p", "wip/d2", d2_delta, "bob", "read x")
                .unwrap();
            let h_x3 = parse_tx_sexpr("(:tx (:override x = 3))").unwrap().delta;
            db.commit_delta_on_ref("p", "head", h_x3, "alice", "x=3")
                .unwrap();

            let count_witnesses = || -> i64 {
                let conn = rusqlite::Connection::open(home.join("durable.sqlite")).unwrap();
                conn.query_row(
                    "SELECT COUNT(*) FROM cas_nodes WHERE kind = 'witness'",
                    [],
                    |r| r.get(0),
                )
                .unwrap()
            };
            let wits_before = count_witnesses();
            let home_for_hook = home.clone();
            let fired = Arc::new(AtomicBool::new(false));
            let fired_c = Arc::clone(&fired);
            let out2 = with_occ_hook(
                move |pt, attempt| {
                    if pt == OccHookPoint::Tier2
                        && attempt == 0
                        && !fired_c.swap(true, Ordering::SeqCst)
                    {
                        // Race `head` by introducing conflicting slot `w` so retry hits Tier3Conflict.
                        let db2 = GlamDb::open(&home_for_hook).unwrap();
                        let conflict = parse_tx_sexpr("(:tx (:introduce w : :U64 = 99))")
                            .unwrap()
                            .delta;
                        db2.commit_delta_on_ref("p", "head", conflict, "racer", "race w")
                            .unwrap();
                    }
                },
                || db.land_draft("p", "wip/d2", "head", LandPolicy::AutoRebase),
            )
            .unwrap();
            assert!(fired.load(Ordering::SeqCst), "Tier2 OCC hook must fire");
            assert!(
                matches!(out2, LandOutcome::Tier3WriteConflict { .. }),
                "expected Tier3WriteConflict after racer wrote `w`, got {out2:?}"
            );
            assert_eq!(
                count_witnesses(),
                wits_before,
                "R1H-HB-05: collided Tier 2 CAS swap must persist ZERO orphan Witness envelopes!"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 3. `R1H-HA-04`: `push_term_reads` captures `FocusField`, `ZoomStruct`, `SplitState`, `Bundle`.
        {
            let delta = SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("lens_user"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            ObjTerm::FocusField {
                                schema: SchemaRef::Final {
                                    depth: 0,
                                    path: SlotPath::single("SFocus"),
                                },
                                base: Box::new(ObjTerm::ZoomStruct {
                                    outer: SchemaRef::Final {
                                        depth: 0,
                                        path: SlotPath::single("SOuter"),
                                    },
                                    sub: SchemaRef::Final {
                                        depth: 0,
                                        path: SlotPath::single("SSub"),
                                    },
                                    base: Box::new(ObjTerm::SplitState {
                                        outer: SchemaRef::Final {
                                            depth: 0,
                                            path: SlotPath::single("SSplitOuter"),
                                        },
                                        left: SchemaRef::Final {
                                            depth: 0,
                                            path: SlotPath::single("SLeft"),
                                        },
                                        right: SchemaRef::Final {
                                            depth: 0,
                                            path: SlotPath::single("SRight"),
                                        },
                                        base: Box::new(ObjTerm::Bundle {
                                            trait_ref: SchemaRef::Final {
                                                depth: 0,
                                                path: SlotPath::single("TTrait"),
                                            },
                                            inst_ref: SchemaRef::Final {
                                                depth: 0,
                                                path: SlotPath::single("TInst"),
                                            },
                                            guard_id: None,
                                            trait_guard_id: None,
                                        }),
                                        borrow_field: None,
                                        body: Box::new(ObjTerm::UsingLam {
                                            trait_ref: SchemaRef::Final {
                                                depth: 0,
                                                path: SlotPath::single("TUsing"),
                                            },
                                            body: Box::new(ObjTerm::BundleVar {
                                                trait_ref: SchemaRef::Final {
                                                    depth: 0,
                                                    path: SlotPath::single("TForward"),
                                                },
                                                var_idx: 0,
                                                guard_id: None,
                                            }),
                                            guard_id: None,
                                        }),
                                    }),
                                    body: Box::new(ObjTerm::UnitVal),
                                    result_ty: None,
                                }),
                                field: "f".into(),
                                body: Box::new(ObjTerm::UnitVal),
                            },
                            vec![],
                        ),
                    },
                )],
                ..Default::default()
            };
            let reads = crate::vcs::collect_delta_reads(&delta);
            for expected in [
                "SFocus",
                "SOuter",
                "SSub",
                "SSplitOuter",
                "SLeft",
                "SRight",
                "TTrait",
                "TInst",
                "TUsing",
                "TForward",
            ] {
                assert!(
                    reads.contains(&SlotPath::single(expected)),
                    "R1H-HA-04: collect_delta_reads missing lens/bundle schema '{expected}': {reads:?}"
                );
            }
        }

        // 4. `R1H-HB-07` & `R1H-HC-10`: Merge side-branch `RemoveTree` triggers Tier-3 conflict,
        //    and merge draft branching from pre-`base` ancestor does NOT sweep historical witnesses!
        {
            let home = temp_home("r1h5_merge_bfs");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            let d0 = parse_tx_sexpr("(:tx (:introduce sub.keep : :U64 = 1))")
                .unwrap()
                .delta;
            let c0 = db
                .commit_delta_on_ref("p", "head", d0, "alice", "c0")
                .unwrap();
            let c0_node = db.get_commit(&c0).unwrap();

            // Draft adds `sub.added` relative to `c0`.
            db.open_draft("p", "add_under_sub", "head").unwrap();
            let d_add = parse_tx_sexpr("(:tx (:introduce sub.added : :U64 = 2))")
                .unwrap()
                .delta;
            db.commit_delta_on_ref("p", "wip/add_under_sub", d_add, "bob", "add sub.added")
                .unwrap();

            // Mainline creates `c1` (unrelated `other = 10`) AND side-branch `s1` (`RemoveTree(sub)`),
            // then merges `[c1, s1]` into `head` via a `delta: None` merge commit!
            let d_other = parse_tx_sexpr("(:tx (:introduce other : :U64 = 10))")
                .unwrap()
                .delta;
            let c1 = db
                .commit_delta_on_ref("p", "head", d_other, "alice", "c1")
                .unwrap();
            let c1_node = db.get_commit(&c1).unwrap();

            let d_rm = SpecDelta {
                clauses: vec![SlotClause::new(
                    SlotPath::single("sub"),
                    ClauseKind::RemoveTree,
                )],
                ..Default::default()
            };
            let s1_spec = SpecNode {
                parents: vec![glam_obj::ParentEdge::static_parent(
                    glam_hash::SpecHash::from_content_hash(c0_node.root_spec.clone()),
                )],
                clauses: d_rm.clauses.clone(),
            };
            let s1_spec_h = db.put_single_spec(&s1_spec).unwrap();
            let s1_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c0.clone()],
                    root_spec: s1_spec_h,
                    delta: Some(d_rm.clone()),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("sub")],
                    witnesses: vec![],
                    change_id: None,
                    author: "carol".into(),
                    message: "remove sub".into(),
                    timestamp_s: 100,
                },
                HashAlg::Blake3_256,
            );
            let s1 = db.backend().put_envelope(&s1_env).unwrap();

            let merged_spec = SpecNode {
                parents: vec![glam_obj::ParentEdge::static_parent(
                    glam_hash::SpecHash::from_content_hash(c1_node.root_spec),
                )],
                clauses: d_rm.clauses,
            };
            let merged_spec_h = db.put_single_spec(&merged_spec).unwrap();
            let m_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c1, s1],
                    root_spec: merged_spec_h,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "alice".into(),
                    message: "merge remove sub".into(),
                    timestamp_s: 101,
                },
                HashAlg::Blake3_256,
            );
            let m_h = db.backend().put_envelope(&m_env).unwrap();
            db.backend()
                .upsert_ref(&RefEntry {
                    project: "p".into(),
                    ref_name: "head".into(),
                    kind: RefKind::Head,
                    commit_hash: m_h,
                    base_commit: None,
                    change_id: None,
                    updated_at: 101,
                })
                .unwrap();

            let out = db
                .land_draft("p", "wip/add_under_sub", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(out, LandOutcome::Tier3WriteConflict { .. }),
                "R1H-HB-07: merge side-branch RemoveTree(sub) must trigger Tier3WriteConflict, got {out:?}"
            );

            // Part B (`R1H-HC-10`): Merge draft whose side-branch forks from a pre-`base` ancestor
            // carrying a historical unverified witness MUST NOT sweep that pre-`base` witness!
            db.create_project("q", None).unwrap();
            let q0 = db.get_ref("q", "head").unwrap().unwrap().commit_hash;
            let q0_spec = db.get_commit(&q0).unwrap().root_spec;
            let bogus_old_wit = ContentHash::blake3(glam_hash::Digest::from_bytes([0xEE; 32]));
            let c_old_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![q0],
                    root_spec: q0_spec.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![bogus_old_wit],
                    change_id: None,
                    author: "old".into(),
                    message: "pre-base with old witness".into(),
                    timestamp_s: 10,
                },
                HashAlg::Blake3_256,
            );
            let c_old = db.backend().put_envelope(&c_old_env).unwrap();
            let c_base_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c_old.clone()],
                    root_spec: q0_spec.clone(),
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "base".into(),
                    message: "base commit".into(),
                    timestamp_s: 11,
                },
                HashAlg::Blake3_256,
            );
            let c_base = db.backend().put_envelope(&c_base_env).unwrap();
            db.backend()
                .upsert_ref(&RefEntry {
                    project: "q".into(),
                    ref_name: "head".into(),
                    kind: RefKind::Head,
                    commit_hash: c_base.clone(),
                    base_commit: None,
                    change_id: None,
                    updated_at: 11,
                })
                .unwrap();

            db.open_draft("q", "merge_prebase", "head").unwrap();
            let c_draft = db
                .commit_delta_on_ref(
                    "q",
                    "wip/merge_prebase",
                    parse_tx_sexpr("(:tx (:introduce k : :U64 = 5))")
                        .unwrap()
                        .delta,
                    "bob",
                    "draft commit",
                )
                .unwrap();
            let c_draft_spec = db.get_commit(&c_draft).unwrap().root_spec;
            let s_old_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c_old],
                    root_spec: q0_spec,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "side".into(),
                    message: "side from pre-base".into(),
                    timestamp_s: 12,
                },
                HashAlg::Blake3_256,
            );
            let s_old = db.backend().put_envelope(&s_old_env).unwrap();
            let m_draft_env = pack_commit_envelope(
                &CommitNode {
                    parents: vec![c_draft, s_old],
                    root_spec: c_draft_spec,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "bob".into(),
                    message: "merge side".into(),
                    timestamp_s: 13,
                },
                HashAlg::Blake3_256,
            );
            let m_draft = db.backend().put_envelope(&m_draft_env).unwrap();
            db.backend()
                .upsert_ref(&RefEntry {
                    project: "q".into(),
                    ref_name: "wip/merge_prebase".into(),
                    kind: RefKind::Draft,
                    commit_hash: m_draft.clone(),
                    base_commit: Some(c_base),
                    change_id: Some("chg-merge".into()),
                    updated_at: 13,
                })
                .unwrap();
            let ff_out = db
                .land_draft("q", "wip/merge_prebase", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                matches!(ff_out, LandOutcome::FastForward { ref new_commit } if *new_commit == m_draft),
                "R1H-HC-10: merge draft must stop at pre-base ancestor without sweeping historical witnesses: {ff_out:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 5. `R1H-HB-08`: Duplicate `open_draft` fails without clobbering, and duplicate
        //    `create_project` leaves zero orphan envelopes in `cas_nodes`!
        {
            let home = temp_home("r1h5_open_draft_and_create");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            db.open_draft("p", "dup", "head").unwrap();
            let advanced = db
                .commit_delta_on_ref(
                    "p",
                    "wip/dup",
                    parse_tx_sexpr("(:tx (:introduce v : :U64 = 42))")
                        .unwrap()
                        .delta,
                    "bob",
                    "work",
                )
                .unwrap();
            let dup_err = db.open_draft("p", "dup", "head").unwrap_err();
            assert!(
                dup_err.to_string().contains("already exists"),
                "R1H-HB-08: duplicate open_draft must fail cleanly: {dup_err}"
            );
            assert_eq!(
                db.get_ref("p", "wip/dup").unwrap().unwrap().commit_hash,
                advanced,
                "R1H-HB-08: failed duplicate open_draft must not clobber existing draft commit"
            );

            let cas_count = || -> i64 {
                let conn = rusqlite::Connection::open(home.join("durable.sqlite")).unwrap();
                conn.query_row("SELECT COUNT(*) FROM cas_nodes", [], |r| r.get(0))
                    .unwrap()
            };
            let before = cas_count();
            assert!(db.create_project("p", None).is_err());
            assert_eq!(
                cas_count(),
                before,
                "R1H-HB-08: failed create_project must write zero orphan CAS envelopes"
            );
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn audit_r2v_5_datadecl_structural_diff_indices_deps_and_init_cas() {
        use glam_obj::parse_tx_sexpr;
        // 1. `R2V-S5-01`: Changing `DataDecl.is_prop` OR `DataDecl.indices` MUST be detected by
        //    `slot_structurally_changed` (recorded in `CommitNode.write_set` AND triggering OCC!).
        {
            let home = temp_home("r2v5_datadecl_diff");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("p", None).unwrap();
            let c1 = db
                .commit_delta_on_ref(
                    "p",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:data Tag () (A))
                             (:data Box () : ((~t : ^Tag)) (Mk : ((:ctor ^Tag.A)))))"#,
                    )
                    .unwrap()
                    .delta,
                    "alice",
                    "init indexed Box",
                )
                .unwrap();

            // Replace `Box` with `:prop Box` (same params/ctors, only `is_prop` flips!).
            let c2 = db
                .commit_delta_on_ref(
                    "p",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:remove-tree Box)
                             (:data :prop Box () : ((~t : ^Tag)) (Mk : ((:ctor ^Tag.A)))))"#,
                    )
                    .unwrap()
                    .delta,
                    "alice",
                    "flip Box is_prop",
                )
                .unwrap();
            let n2 = db.get_commit(&c2).unwrap();
            assert!(
                n2.write_set.contains(&SlotPath::single("Box")),
                "R2V-S5-01: flipping DataDecl.is_prop must appear in write_set; got {:?}",
                n2.write_set
            );

            // Change `Box`'s index binder type (same params, only `indices` + `ret_indices` change).
            let c3 = db
                .commit_delta_on_ref(
                    "p",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:remove-tree Box)
                             (:data :prop Box () : ((~b : :Bool)) (Mk : (:true))))"#,
                    )
                    .unwrap()
                    .delta,
                    "alice",
                    "change Box indices",
                )
                .unwrap();
            let n3 = db.get_commit(&c3).unwrap();
            assert!(
                n3.write_set.contains(&SlotPath::single("Box")),
                "R2V-S5-01: changing DataDecl.indices must appear in write_set; got {:?}",
                n3.write_set
            );

            // Verify Tier 1 OCC catches concurrent `is_prop` flip when draft reads `Box`!
            let _ = c1;
            db.open_draft("p", "reader", "head").unwrap();
            db.commit_delta_on_ref(
                "p",
                "wip/reader",
                parse_tx_sexpr(
                    r#"(:tx
                         (:introduce mk_box : (:Data Box :true) = (:ctor Box.Mk)))"#,
                )
                .unwrap()
                .delta,
                "bob",
                "use Box",
            )
            .unwrap();
            // Main flips `Box` back from `:prop` to `Type 0`!
            db.commit_delta_on_ref(
                "p",
                "head",
                parse_tx_sexpr(
                    r#"(:tx
                         (:remove-tree Box)
                         (:data Box () : ((~b : :Bool)) (Mk : (:true))))"#,
                )
                .unwrap()
                .delta,
                "alice",
                "flip Box back to Type",
            )
            .unwrap();
            let land = db
                .land_draft("p", "wip/reader", "head", LandPolicy::AutoRebase)
                .unwrap();
            assert!(
                !matches!(land, LandOutcome::FastForward { .. }),
                "R2V-S5-01: concurrent is_prop flip must never fast-forward; got {land:?}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2. `R2V-S5-02`: Unfulfilled `:abstract` referenced ONLY inside `CtorDecl.ret_indices`
        //    OR ONLY inside `DataDecl.indices` (not mentioned in `META.proof.*`, `params`, or
        //    `ctor.fields`) MUST be discovered by `collect_slot_raw_refs` and REJECTED by
        //    `verify_spec_hoare`!
        {
            let home = temp_home("r2v5_indices_raw_refs");
            let db = GlamDb::open(&home).unwrap();
            db.create_project("q_ret", None).unwrap();
            let c_ret = db
                .commit_delta_on_ref(
                    "q_ret",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:abstract hidden_ret_idx : :Bool)
                             (:data GRet () : ((~b : :Bool))
                               (MkR : (^hidden_ret_idx))
                               (MkT : (:true)))
                             (:introduce use_gret : (:pi (($g : (:Data GRet :true))) :U64) =
                               (:lam (($g : (:Data GRet :true))) 0))
                             (:introduce META.proof.ok : :Str =
                               (:let ($u : :U64) (use_gret (:ctor GRet.MkT))
                                 "(vc \"ok\" (goal (= 1 1)))")))"#,
                    )
                    .unwrap()
                    .delta,
                    "alice",
                    "hide abstract ONLY in CtorDecl.ret_indices",
                )
                .unwrap();
            let spec_ret = db.get_commit(&c_ret).unwrap().root_spec;
            let err_ret = db.verify_spec_hoare(&spec_ret, "q_ret").unwrap_err();
            assert!(
                err_ret.to_string().contains("hidden_ret_idx")
                    || err_ret.to_string().contains("unfulfilled"),
                "R2V-S5-02: verify_spec_hoare must reject unfulfilled :abstract hidden ONLY in CtorDecl.ret_indices: {err_ret}"
            );

            // Second case: `hidden_idx_val` appears ONLY in `DataDecl.indices` via `(const_u64 hidden_idx_val)`!
            db.create_project("q_idx", None).unwrap();
            let c_idx = db
                .commit_delta_on_ref(
                    "q_idx",
                    "head",
                    parse_tx_sexpr(
                        r#"(:tx
                             (:abstract hidden_idx_val : :Bool)
                             (:introduce const_u64 : (:-> ($ :Bool) (:Type 0)) =
                               (:lam (($b : :Bool)) :U64))
                             (:data GIdx () : ((~n : (^const_u64 ^hidden_idx_val)))
                               (Mk : (0)))
                             (:introduce use_gidx : (:pi (($g : (:Data GIdx 0))) :U64) =
                               (:lam (($g : (:Data GIdx 0))) 0))
                             (:introduce META.proof.ok : :Str =
                               (:let ($u : :U64) (use_gidx (:ctor GIdx.Mk))
                                 "(vc \"ok\" (goal (= 1 1)))")))"#,
                    )
                    .unwrap()
                    .delta,
                    "alice",
                    "hide abstract ONLY in DataDecl.indices",
                )
                .unwrap();
            let spec_idx = db.get_commit(&c_idx).unwrap().root_spec;
            let err_idx = db.verify_spec_hoare(&spec_idx, "q_idx").unwrap_err();
            assert!(
                err_idx.to_string().contains("hidden_idx_val")
                    || err_idx.to_string().contains("unfulfilled"),
                "R2V-S5-02: verify_spec_hoare must reject unfulfilled :abstract hidden ONLY in DataDecl.indices: {err_idx}"
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 3. `R2V-S5-03`: `init_defaults_for` is atomic, idempotent, non-clobbering, and leaves
        //    ZERO orphan CAS envelopes even under concurrent initialization races!
        {
            let home = temp_home("r2v5_init_defaults_cas");
            let db = GlamDb::open(&home).unwrap();
            db.init_defaults_for("race_proj", "race_user").unwrap();
            let advanced = db
                .commit_delta_on_ref(
                    "race_proj",
                    "head",
                    parse_tx_sexpr("(:tx (:introduce k : :U64 = 7))")
                        .unwrap()
                        .delta,
                    "bob",
                    "advance head",
                )
                .unwrap();
            let cas_count = || -> i64 {
                let conn = rusqlite::Connection::open(home.join("durable.sqlite")).unwrap();
                conn.query_row("SELECT COUNT(*) FROM cas_nodes", [], |r| r.get(0))
                    .unwrap()
            };
            let before = cas_count();
            db.init_defaults_for("race_proj", "race_user").unwrap();
            assert_eq!(
                db.get_ref("race_proj", "head")
                    .unwrap()
                    .unwrap()
                    .commit_hash,
                advanced,
                "R2V-S5-03: repeated init_defaults_for must never clobber advanced head"
            );
            assert_eq!(
                cas_count(),
                before,
                "R2V-S5-03: repeated init_defaults_for must write zero orphan CAS envelopes"
            );

            // Multi-threaded concurrent race on a fresh `(proj, user)` pair!
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
            let mut handles = Vec::new();
            for _ in 0..4 {
                let h_path = home.clone();
                let b = barrier.clone();
                handles.push(std::thread::spawn(move || {
                    let db_t = GlamDb::open(&h_path).unwrap();
                    b.wait();
                    db_t.init_defaults_for("conc_proj", "conc_user").unwrap();
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert!(db.get_ref("conc_proj", "head").unwrap().is_some());
            assert!(db.get_ref("conc_user", "head").unwrap().is_some());
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn audit_r3v_s5_01_02_sidecar_escape_and_shallow_base_merge_land() {
        use glam_hash::{ContentHash, SpecHash};
        use glam_obj::{ParentEdge, SlotPath, SpecNode, parse_tx_sexpr};

        // 1. `R3V-S5-01`: `extract_spec_artifacts_entry` must escape `\`, `\n`, `\r`, and whitespace
        //    in `backend` & `witness_trace` so `proofs/obligations.cert` maintains strict single-line
        //    record framing (no raw newlines from multi-line LRAT traces!).
        {
            let home = std::env::temp_dir().join(format!(
                "glam_r3v_s5_01_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&home);
            let cert_dir = home.join("extract_out");
            let db = GlamDb::open(&home).unwrap();
            // Non-trivial 16-byte alignment sum VC (`aligned(x, 16) /\ aligned(y, 16) ==> aligned(x+y, 16)`):
            // CaDiCaL produces a real multi-line `lrat-v1:\n...` witness trace!
            let bv_src = r#"(:tx
                  (:introduce asm.result : :Bytes = #x"cafebabe")
                  (:introduce META.proof.bv : :Str =
                    "(vc \"aligned_sum\" (assume (aligned (param \"x\") 16) (aligned (param \"y\") 16)) (goal (aligned (+ (param \"x\") (param \"y\")) 16)))"))"#;
            let bv_doc = parse_tx_sexpr(bv_src).unwrap();
            let bv_h = db
                .put_single_spec(&SpecNode {
                    parents: vec![],
                    clauses: bv_doc.delta.clauses,
                })
                .unwrap();
            let (rep_bv, _, _) = db.verify_spec_hoare(&bv_h, "p_bv").unwrap();
            assert!(
                rep_bv
                    .certificates
                    .iter()
                    .any(|c| c.witness_trace.contains('\n')),
                "expected multi-line LRAT witness trace for xor_cancel"
            );
            db.extract_spec_artifacts_entry(&bv_h, "p_bv", &cert_dir, None, None)
                .unwrap();
            let cert_file =
                std::fs::read_to_string(cert_dir.join("proofs/obligations.cert")).unwrap();
            let lines: Vec<&str> = cert_file.lines().collect();
            assert_eq!(
                lines.len(),
                1 + rep_bv.certificates.len(),
                "R3V-S5-01: obligations.cert must have exactly 1 header + 1 escaped line per cert; got:\n{cert_file}"
            );
            assert!(
                lines[1].starts_with("cert goal=") && lines[1].contains("\\n"),
                "R3V-S5-01: multi-line LRAT trace must be single-line escaped with \\n: {}",
                lines[1]
            );
            let _ = std::fs::remove_dir_all(&home);
        }

        // 2. `R3V-S5-02`: `land_draft` on a shallow base commit `B` (whose parent `P_missing` is
        //    absent from `durable.sqlite`) with a merge commit `M = merge(D1, D2)` above `B`
        //    must succeed instead of aborting with `UnknownCasNode(P_missing)`!
        {
            let home = std::env::temp_dir().join(format!(
                "glam_r3v_s5_02_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&home);
            let db = GlamDb::open(&home).unwrap();
            let missing_parent = ContentHash::blake3(
                glam_hash::CanonicalHasher::new(b"shallow_missing_ancestor_commit").finish(),
            );
            let spec_b = db
                .put_single_spec(&SpecNode {
                    parents: vec![],
                    clauses: parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                        .unwrap()
                        .delta
                        .clauses,
                })
                .unwrap();
            let spec_b_sh = SpecHash::from_content_hash(spec_b.clone());
            let commit_b = db
                .put_commit(&CommitNode {
                    parents: vec![missing_parent],
                    root_spec: spec_b,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("a")],
                    witnesses: vec![],
                    change_id: Some("shallow-base".into()),
                    author: "test".into(),
                    message: "shallow base".into(),
                    timestamp_s: 1,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "shallow".into(),
                ref_name: "head".into(),
                kind: RefKind::Head,
                commit_hash: commit_b.clone(),
                base_commit: None,
                change_id: Some("shallow-base".into()),
                updated_at: 1,
            })
            .unwrap();
            let d1_delta = parse_tx_sexpr("(:tx (:introduce b : :U64 = 2))")
                .unwrap()
                .delta;
            let spec_d1 = db
                .put_single_spec(&SpecNode {
                    parents: vec![ParentEdge::static_parent(spec_b_sh.clone())],
                    clauses: d1_delta.clauses.clone(),
                })
                .unwrap();
            let spec_d1_sh = SpecHash::from_content_hash(spec_d1.clone());
            let commit_d1 = db
                .put_commit(&CommitNode {
                    parents: vec![commit_b.clone()],
                    root_spec: spec_d1,
                    delta: Some(d1_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("b")],
                    witnesses: vec![],
                    change_id: Some("d1".into()),
                    author: "test".into(),
                    message: "d1".into(),
                    timestamp_s: 2,
                })
                .unwrap();
            let d2_delta = parse_tx_sexpr("(:tx (:introduce c : :U64 = 3))")
                .unwrap()
                .delta;
            let spec_d2 = db
                .put_single_spec(&SpecNode {
                    parents: vec![ParentEdge::static_parent(spec_b_sh)],
                    clauses: d2_delta.clauses.clone(),
                })
                .unwrap();
            let spec_d2_sh = SpecHash::from_content_hash(spec_d2.clone());
            let commit_d2 = db
                .put_commit(&CommitNode {
                    parents: vec![commit_b.clone()],
                    root_spec: spec_d2,
                    delta: Some(d2_delta),
                    read_set: FootprintSummary::default(),
                    write_set: vec![SlotPath::single("c")],
                    witnesses: vec![],
                    change_id: Some("d2".into()),
                    author: "test".into(),
                    message: "d2".into(),
                    timestamp_s: 3,
                })
                .unwrap();
            let spec_m = db
                .put_single_spec(&SpecNode {
                    parents: vec![
                        ParentEdge::static_parent(spec_d1_sh),
                        ParentEdge::static_parent(spec_d2_sh),
                    ],
                    clauses: vec![],
                })
                .unwrap();
            let commit_m = db
                .put_commit(&CommitNode {
                    parents: vec![commit_d1, commit_d2],
                    root_spec: spec_m,
                    delta: None,
                    read_set: FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: Some("merge".into()),
                    author: "test".into(),
                    message: "merge".into(),
                    timestamp_s: 4,
                })
                .unwrap();
            db.upsert_ref(&RefEntry {
                project: "shallow".into(),
                ref_name: "wip/d_merge".into(),
                kind: RefKind::Draft,
                commit_hash: commit_m.clone(),
                base_commit: Some(commit_b),
                change_id: Some("merge".into()),
                updated_at: 4,
            })
            .unwrap();
            let outcome = db
                .land_draft("shallow", "wip/d_merge", "head", LandPolicy::AutoRebase)
                .expect("R3V-S5-02: landing merge commit above shallow base MUST succeed");
            assert!(
                matches!(outcome, LandOutcome::FastForward { ref new_commit } if *new_commit == commit_m),
                "R3V-S5-02: expected FastForward to merge commit, got {outcome:?}"
            );
            assert_eq!(
                db.get_ref("shallow", "head").unwrap().unwrap().commit_hash,
                commit_m
            );
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn audit_r3h_hb_03_shallow_intervening_merge_and_missing_delta_parent_land_cleanly() {
        use glam_hash::{ContentHash, SpecHash};
        use glam_obj::{ParentEdge, SlotPath, SpecNode, parse_tx_sexpr};

        let home = std::env::temp_dir().join(format!(
            "glam_r3h_hb_03_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&home);
        let db = GlamDb::open(&home).unwrap();

        // Shallow bundle omits `C0`, includes `C1 = base` (`parents: [C0]`), side-branch `S1`
        // (`parents: [C0]`, `delta: None`), and intervening merge `head = M` (`parents: [C1, S1]`).
        let missing_c0 =
            ContentHash::blake3(glam_hash::CanonicalHasher::new(b"shallow_missing_c0").finish());
        let spec_c1 = db
            .put_single_spec(&SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:introduce a : :U64 = 1))")
                    .unwrap()
                    .delta
                    .clauses,
            })
            .unwrap();
        let spec_c1_sh = SpecHash::from_content_hash(spec_c1.clone());
        let c1 = db
            .put_commit(&CommitNode {
                parents: vec![missing_c0.clone()],
                root_spec: spec_c1,
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![SlotPath::single("a")],
                witnesses: vec![],
                change_id: Some("c1".into()),
                author: "test".into(),
                message: "c1".into(),
                timestamp_s: 1,
            })
            .unwrap();
        let spec_s1 = db
            .put_single_spec(&SpecNode {
                parents: vec![],
                clauses: parse_tx_sexpr("(:tx (:introduce side : :U64 = 2))")
                    .unwrap()
                    .delta
                    .clauses,
            })
            .unwrap();
        let spec_s1_sh = SpecHash::from_content_hash(spec_s1.clone());
        let s1 = db
            .put_commit(&CommitNode {
                parents: vec![missing_c0],
                root_spec: spec_s1,
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![SlotPath::single("side")],
                witnesses: vec![],
                change_id: Some("s1".into()),
                author: "test".into(),
                message: "s1".into(),
                timestamp_s: 2,
            })
            .unwrap();
        let spec_m = db
            .put_single_spec(&SpecNode {
                parents: vec![
                    ParentEdge::static_parent(spec_c1_sh.clone()),
                    ParentEdge::static_parent(spec_s1_sh),
                ],
                clauses: vec![],
            })
            .unwrap();
        let head_m = db
            .put_commit(&CommitNode {
                parents: vec![c1.clone(), s1],
                root_spec: spec_m,
                delta: None,
                read_set: FootprintSummary::default(),
                write_set: vec![],
                witnesses: vec![],
                change_id: Some("m".into()),
                author: "test".into(),
                message: "merge head".into(),
                timestamp_s: 3,
            })
            .unwrap();
        db.upsert_ref(&RefEntry {
            project: "sh_inter".into(),
            ref_name: "head".into(),
            kind: RefKind::Head,
            commit_hash: head_m,
            base_commit: None,
            change_id: Some("m".into()),
            updated_at: 3,
        })
        .unwrap();

        // Draft branched from `c1` introducing disjoint slot `d`:
        let d_delta = parse_tx_sexpr("(:tx (:introduce d : :U64 = 99))")
            .unwrap()
            .delta;
        let spec_d = db
            .put_single_spec(&SpecNode {
                parents: vec![ParentEdge::static_parent(spec_c1_sh)],
                clauses: d_delta.clauses.clone(),
            })
            .unwrap();
        let commit_d = db
            .put_commit(&CommitNode {
                parents: vec![c1.clone()],
                root_spec: spec_d,
                delta: Some(d_delta),
                read_set: FootprintSummary::default(),
                write_set: vec![SlotPath::single("d")],
                witnesses: vec![],
                change_id: Some("d".into()),
                author: "test".into(),
                message: "draft d".into(),
                timestamp_s: 4,
            })
            .unwrap();
        db.upsert_ref(&RefEntry {
            project: "sh_inter".into(),
            ref_name: "wip/d".into(),
            kind: RefKind::Draft,
            commit_hash: commit_d,
            base_commit: Some(c1),
            change_id: Some("d".into()),
            updated_at: 4,
        })
        .unwrap();

        let out = db
            .land_draft("sh_inter", "wip/d", "head", LandPolicy::AutoRebase)
            .expect(
                "R3H-HB-03: landing draft against shallow-merged intervening head MUST succeed",
            );
        assert!(
            matches!(out, LandOutcome::Tier2Reverified { .. }),
            "R3H-HB-03: expected Tier2Reverified fallback, got {out:?}"
        );
        let _ = std::fs::remove_dir_all(&home);
    }
}
