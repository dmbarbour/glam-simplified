//! Phase E3 Stressor 13 (`effects_state_stress`):
//! Composable aggregate linear stack state + sub-row lenses (`:focus`, `:zoom`, `:zoom-pair`,
//! `:split-state ... :borrow` with `:par_pair_lin`) + `:state` threading sugar + 4-tier
//! algebraic handler matrix (`ReadOnly`, `ParSpeculable`, `SeqReversible`, `ConfluentAccum`)
//! + extensible OOP effect API mixins (`stdlib/effects.glam` + `stdlib/effects_state_stress.glam`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
use glam_kernel::{BuiltinId, IntKind};
use glam_obj::{
    CheckCache, IrId, IrNode, ObjError, ParentEdge, SlotPath, SpecNode, SpecStore, check_object,
    compile_object_to_ir, parse_tx_sexpr,
};

fn glam_bin() -> &'static str {
    env!("CARGO_BIN_EXE_glam")
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_home(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "glam_effects_state_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&p);
    p
}

fn run_glam(home: &Path, args: &[&str]) -> String {
    let out = Command::new(glam_bin())
        .arg("--home")
        .arg(home)
        .args(args)
        .output()
        .expect("spawn glam");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "glam {args:?} failed ({:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    stdout
}

#[test]
fn stress_test_13_effects_linear_state_lenses_and_mixins() {
    let home = temp_home("eff");
    let root = workspace_root();
    run_glam(&home, &["init"]);

    // 1. Author `stdlib/effects.glam` -> inherit into `stdlib/effects_state_stress.glam`!
    run_glam(&home, &["project", "new", "std_effects"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/effects.glam").to_str().unwrap(),
            "--into",
            "std_effects/head",
        ],
    );
    let eff_spec = run_glam(&home, &["query", "spec-hash", "std_effects/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "eff_stress"]);
    let add_eff = format!("(:add-parent @{eff_spec})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "eff_stress/head",
            "-e",
            &add_eff,
            "-m",
            "inherit std/effects",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/effects_state_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "eff_stress/head",
        ],
    );

    let chk = run_glam(&home, &["check", "eff_stress/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    let db = GlamDb::open(&home).unwrap();
    let head = db
        .get_ref("eff_stress", "head")
        .unwrap()
        .unwrap()
        .commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();
    let base_env = std_eval_env();

    // 2. Zero-overhead `ErasedIr`: 0 `Builtin(Quot*)` nodes & all `ConfluentAccum` `law_*` erased!
    let (arena, roots) =
        compile_object_to_ir(&resolved, &base_env).expect("compile effects_state_stress to IR");
    for (idx, node) in arena.nodes.iter().enumerate() {
        if let IrNode::Builtin(b) = *node {
            assert!(
                !matches!(
                    b,
                    BuiltinId::Quot
                        | BuiltinId::QuotMk
                        | BuiltinId::QuotLift
                        | BuiltinId::QuotInd
                        | BuiltinId::QuotSound
                        | BuiltinId::FunExt
                        | BuiltinId::FunExtZero
                ),
                "Quotient/FunExt builtin {b:?} must be erased in ErasedIr (node {idx})"
            );
        }
    }
    for law in [
        "StatsBagConfluent.law_id_left",
        "StatsBagConfluent.law_id_right",
        "StatsBagConfluent.law_assoc",
        "StatsBagConfluent.law_comm",
    ] {
        assert_eq!(
            roots[&SlotPath::from_dotted(law)],
            IrId::ERASED,
            "ConfluentAccum law {law} must erase to IrId::ERASED"
        );
    }

    // 3. Evaluate 1T vs 4T across ALL 4 tiers, lenses, `:par_pair_lin`, and OOP effect mixins!
    let ev_1t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            max_steps: 20_000_000,
            threads: 1,
            par_threshold: 64,
        },
    );
    let ev_4t = ObjectEvaluator::new(
        resolved.clone(),
        EvalConfig {
            max_steps: 20_000_000,
            threads: 4,
            par_threshold: 64,
        },
    );

    // 3a. Base vs OOP-audited pipeline:
    //   `fuel`: 100 - 1 (zoom header) - 1 (zoom-pair emit_and_count) - 3 (charge_fuel) = 95
    //   `left_len`: 2 (write_left x2) + 2 (header) + 1 (emit_and_count) + 2 (par_worker_left) = 7
    //   `right_len`: 3 (par_worker_right)
    //   `ro_len`: 2 (untouched read-only borrow!)
    //   `ob_tag`: 42 (irrevocable linear obligation framed untouched across zoom & parallel split!)
    //   `ret`: f_start(100) + l_len_after_emit_and_count(5) + f_rem(95) = 200
    //   `stats_sum`: base = 0; audited = (1 + 0xAA) + (1 + 0xBB) = 171 + 188 = 359!
    let extract_summary = |v: Value| -> (u64, u64, u64, u64, u64, u64, u64) {
        let Value::Data {
            fields: ref outer, ..
        } = v
        else {
            panic!("expected outer record Data, got {v:?}");
        };
        let Value::Int(IntKind::U64, ret) = outer[0] else {
            panic!("expected ret U64");
        };
        let Value::Data { fields: sum, .. } = &outer[1] else {
            panic!("expected PipelineSummary Data");
        };
        // Canonical alphabetical order: fuel_out, left_len, ob_tag, right_len, ro_len, stats_sum
        let u = |i: usize| match sum[i] {
            Value::Int(IntKind::U64, n) => n,
            ref x => panic!("expected U64 at summary[{i}], got {x:?}"),
        };
        (ret, u(0), u(1), u(2), u(3), u(4), u(5))
    };

    let base_1t = extract_summary(
        ev_1t
            .eval_slot(&SlotPath::single("demo_base_pipeline"))
            .unwrap(),
    );
    let base_4t = extract_summary(
        ev_4t
            .eval_slot(&SlotPath::single("demo_base_pipeline"))
            .unwrap(),
    );
    assert_eq!(base_1t, (200, 95, 7, 42, 3, 2, 0));
    assert_eq!(base_4t, base_1t, "disjoint :par_pair_lin pipeline 1T == 4T");

    let aud_1t = extract_summary(
        ev_1t
            .eval_slot(&SlotPath::single("demo_audited_pipeline"))
            .unwrap(),
    );
    let aud_4t = extract_summary(
        ev_4t
            .eval_slot(&SlotPath::single("demo_audited_pipeline"))
            .unwrap(),
    );
    let expected_audit_stats = (1 + 0xAAu64) + (1 + 0xBBu64);
    assert_eq!(aud_1t, (200, 95, 7, 42, 3, 2, expected_audit_stats));
    assert_eq!(aud_4t, aud_1t, "OOP audited mixin pipeline 1T == 4T");

    // 3b. Tier 2a sequential `:speculate` with bump-arena rewind!
    let ev_rewind = ObjectEvaluator::new(resolved.clone(), EvalConfig::default());
    let spec_bytes = ev_rewind
        .eval_slot(&SlotPath::single("demo_seq_speculate_buf"))
        .unwrap();
    assert_eq!(spec_bytes, Value::bytes(vec![0x10, 0x21, 0x30]));
    assert!(
        ev_rewind.arena_stats().backtrack_rewinds >= 1,
        "failed primary branch must trigger O(1) bump-arena rewind"
    );

    // 3c. Tier 2a parallel deterministic `effects.par_speculate_best` (`1T == 4T`!)
    let par_spec_1t = ev_1t
        .eval_slot(&SlotPath::single("demo_par_speculate_best"))
        .unwrap();
    let par_spec_4t = ev_4t
        .eval_slot(&SlotPath::single("demo_par_speculate_best"))
        .unwrap();
    assert_eq!(par_spec_1t, Value::bytes(vec![0x01, 0xB1, 0xB1]));
    assert_eq!(par_spec_4t, par_spec_1t, "par_speculate_best 1T == 4T");

    // 3d. Tier 2b sequential-only `effects.try_reversible` undo trail!
    assert_eq!(
        ev_1t
            .eval_slot(&SlotPath::single("demo_seq_reversible"))
            .unwrap(),
        Value::pair(Value::Int(IntKind::U64, 77), Value::Int(IntKind::U64, 88))
    );

    // 3e. Tier 3 parallel 2,048-element `Prop`-quotiented `ConfluentAccum` (`1T == 4T`!)
    let expected_conf: u64 = (0..2048u64).map(|i| 3 * i + 1).sum();
    let conf_1t = ev_1t
        .eval_slot(&SlotPath::single("demo_par_confluent_2048"))
        .unwrap();
    let conf_4t = ev_4t
        .eval_slot(&SlotPath::single("demo_par_confluent_2048"))
        .unwrap();
    assert_eq!(conf_1t, Value::Int(IntKind::U64, expected_conf));
    assert_eq!(conf_4t, conf_1t, "ConfluentAccum 2048 parallel 1T == 4T");

    // 4. 7 Static Negative Controls (enforcing 4-tier discipline & disjoint state lenses!)
    let eff_src = fs::read_to_string(root.join("stdlib/effects.glam")).unwrap();
    let stress_src = fs::read_to_string(root.join("stdlib/effects_state_stress.glam")).unwrap();
    let mut store = SpecStore::new();
    let eff_tx = parse_tx_sexpr(&eff_src).unwrap();
    let eff_h = store.insert(SpecNode {
        parents: vec![],
        clauses: eff_tx.delta.clauses,
    });
    let st_tx = parse_tx_sexpr(&stress_src).unwrap();
    let base_h = store.insert(SpecNode {
        parents: vec![ParentEdge::static_parent(eff_h)],
        clauses: st_tx.delta.clauses,
    });
    let mut cache = CheckCache::new();

    let check_neg = |label: &str, src: &str, store: &mut SpecStore, cache: &mut CheckCache| {
        let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse {label}: {e:?}"));
        let child = store.insert(SpecNode {
            parents: vec![ParentEdge::static_parent(base_h.clone())],
            clauses: tx.delta.clauses,
        });
        check_object(store, cache, &base_env, child)
            .expect_err(&format!("negative control '{label}' MUST be rejected"))
    };

    // (1) Passing seq-only `TrailSeqRev` as `ParSpeculable` -> `InvalidTraitBundle`!
    let e1 = check_neg(
        "seq_reversible_in_par_speculate",
        r#"(:tx
          (:introduce bad_par_trail : (:-> (! TrailState) TrailState) =
            (:lam ((!t : TrailState))
              (effects.par_speculate_best
                (:bundle effects.ParSpeculable TrailSeqRev)
                !t
                (:lam ((&rt : (:& TrailState)) (!d : BufDelta))
                  (:pair ($ 1) (BufDelta.freeze !d) : (:prod :U64 FrozenBufDelta)))
                (:lam ((&rt : (:& TrailState)) (!d : BufDelta))
                  (:pair ($ 2) (BufDelta.freeze !d) : (:prod :U64 FrozenBufDelta)))))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e1, ObjError::InvalidTraitBundle { .. }), "{e1:?}");

    // (2) Overlapping `:split-state` sub-rows -> `InvalidStateLens`!
    let e2 = check_neg(
        "overlapping_split_state",
        r#"(:tx
          (:struct :unique OverlapRight (left_buf : ^BufState) (right_buf : ^BufState))
          (:introduce bad_ov : (:-> (! PipelineState) PipelineState) =
            (:lam ((!st : PipelineState))
              (:split-state PipelineState !st LeftWorkerRow OverlapRight ((!l) (!r))
                (:pair (! !l) !r : (:sigma (!x : LeftWorkerRow) OverlapRight))))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e2, ObjError::InvalidStateLens { .. }), "{e2:?}");

    // (3) `:split-state` `:borrow` overlapping `LeftWorkerRow` -> `InvalidStateLens`!
    let e3 = check_neg(
        "borrow_overlapping_left",
        r#"(:tx
          (:introduce bad_bov : (:-> (! PipelineState) PipelineState) =
            (:lam ((!st : PipelineState))
              (:split-state PipelineState !st LeftWorkerRow RightWorkerRow ((!l) (!r)) :borrow left_buf &bl
                (:pair (! !l) !r : (:sigma (!x : LeftWorkerRow) RightWorkerRow))))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e3, ObjError::InvalidStateLens { .. }), "{e3:?}");

    // (4) `:zoom` referencing unknown field -> `UnknownField`!
    let e4 = check_neg(
        "zoom_unknown_field",
        r#"(:tx
          (:struct :unique GhostSub (nonexistent : :U64))
          (:introduce bad_z : (:-> (! PipelineState) PipelineState) =
            (:lam ((!st : PipelineState))
              (:zoom PipelineState !st GhostSub (!sub) !sub))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e4, ObjError::UnknownField { .. }), "{e4:?}");

    // (5) `:zoom` with mismatched field type (`fuel : :Bool`) -> `KernelCheckFailed`!
    let e5 = check_neg(
        "zoom_wrong_field_type",
        r#"(:tx
          (:struct :unique WrongFuel (fuel : :Bool))
          (:introduce bad_zt : (:-> (! PipelineState) PipelineState) =
            (:lam ((!st : PipelineState))
              (:zoom PipelineState !st WrongFuel (!sub) !sub))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e5, ObjError::KernelCheckFailed { .. }), "{e5:?}");

    // (6) `:par_pair_lin` duplicating `!l` across both parallel workers -> `KernelCheckFailed`!
    let e6 = check_neg(
        "par_pair_lin_alias_unique",
        r#"(:tx
          (:introduce bad_pl : (:-> (! LeftWorkerRow) (:sigma (!x : LeftWorkerRow) LeftWorkerRow)) =
            (:lam ((!l : LeftWorkerRow))
              (:par_pair_lin LeftWorkerRow LeftWorkerRow !l !l))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e6, ObjError::KernelCheckFailed { .. }), "{e6:?}");

    // (7) Capturing owned `:unique BufState` directly inside `:try-alt` -> `KernelCheckFailed`!
    let e7 = check_neg(
        "unique_captured_in_try_alt",
        r#"(:tx
          (:introduce bad_ut : (:-> (! BufState) (:prod :Bool :U64)) =
            (:lam ((!b : BufState))
              (:try-alt
                (:pair ($ :false) (BufState.freeze_len !b) : (:prod :Bool :U64))
                (:pair ($ :true) (BufState.freeze_len !b) : (:prod :Bool :U64))))))"#,
        &mut store,
        &mut cache,
    );
    assert!(matches!(e7, ObjError::KernelCheckFailed { .. }), "{e7:?}");

    let _ = fs::remove_dir_all(&home);
}
