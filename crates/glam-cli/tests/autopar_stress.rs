//! Phase P3 Stressor 14 (`autopar_stress`):
//! Static Opportunistic Auto-Parallelism over `ErasedIr` — Refactoring-Invariance Stress Test!
//!
//! Verifies:
//! 1. Bit-exact `1T == 4T == sequential` determinism across 5 refactored pipeline variants
//!    (`:state` sugar, explicit `:let` with interleaved pure binding, inlined bodies, nested
//!    struct refactoring, and downstream confluent `prior` OOP auditing mixin over `Prop`-quotiented
//!    `StatsBagQ` with opposite operand orders).
//! 2. Exact `AutoParStats::inferred_forks` invariance across ALL refactorings (4-way wave combining
//!    unique `BufState` moves, shared `&ro_cfg`, framed `:linear` `Obligation`, `ConfluentFold`,
//!    and §2.6 even/odd `FlatSlab` `ArrayDisjointMerge`), plus disjoint `[0, 64)` vs `[64, 128)`.
//! 3. Safe automatic serialization & conflict diagnostics on negative controls (`conflict_mixin_api`
//!    writing `buf_a` in `emit_right`, and `demo_conflicting_stencil` reading odd while next writes odd).
//! 4. End-to-end `glam query autopar <slot> <ref> --json` CLI diagnostic inspection.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glam_db::GlamDb;
use glam_eval::{EvalConfig, ObjectEvaluator, Value};
use glam_kernel::IntKind;
use glam_obj::{AutoParConfig, AutoParStats, SlotPath};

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
        "glam_autopar_{tag}_{}_{}",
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
fn stress_test_14_opportunistic_autopar_refactoring_invariance() {
    let home = temp_home("p3");
    let root = workspace_root();
    run_glam(&home, &["init"]);

    // 1. Author `stdlib/effects.glam` -> inherit into `stdlib/autopar_stress.glam`!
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

    run_glam(&home, &["project", "new", "ap_stress"]);
    let add_eff = format!("(:add-parent @{eff_spec})");
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "ap_stress/head",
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
            root.join("stdlib/autopar_stress.glam").to_str().unwrap(),
            "--into",
            "ap_stress/head",
        ],
    );

    let chk = run_glam(&home, &["check", "ap_stress/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    let db = GlamDb::open(&home).unwrap();
    let head = db
        .get_ref("ap_stress", "head")
        .unwrap()
        .unwrap()
        .commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();

    let cfg = AutoParConfig::default();
    let eval_parity = |slot: &str| -> (Value, AutoParStats) {
        let sp = SlotPath::from_dotted(slot);
        let ev_seq = ObjectEvaluator::new(
            resolved.clone(),
            EvalConfig {
                max_steps: 20_000_000,
                threads: 1,
                par_threshold: 64,
            },
        );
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
        let v_seq = ev_seq
            .eval_slot(&sp)
            .unwrap_or_else(|e| panic!("seq eval {slot}: {e}"));
        let (v_p1, st_1) = ev_1t
            .eval_slot_autopar(&sp, cfg)
            .unwrap_or_else(|e| panic!("autopar 1T {slot}: {e}"));
        let (v_p4, st_4) = ev_4t
            .eval_slot_autopar(&sp, cfg)
            .unwrap_or_else(|e| panic!("autopar 4T {slot}: {e}"));
        assert_eq!(v_p1, v_seq, "{slot}: autopar 1T must match seq bit-for-bit");
        assert_eq!(v_p4, v_seq, "{slot}: autopar 4T must match seq bit-for-bit");
        assert_eq!(st_1, st_4, "{slot}: AutoParStats must be deterministic");
        (v_p4, st_4)
    };

    // 2. Refactoring invariance across ALL 4 base variants (flat :state, :let + pure helper,
    //    inlined bodies, nested IoBuffers struct): IDENTICAL values & IDENTICAL 4-way fork!
    //    Expected summary:
    //      a_len = 16, b_len = 20, grid_sum = sum(0..127) + 64*10 + 64*20 = 8128 + 1920 = 10048,
    //      ob_tag = 77, ro_len = 2, stats_sum = 0.
    let expected_base = Value::data(
        "{a_len:v0.0,b_len:v0.0,grid_sum:v0.0,ob_tag:v0.0,ro_len:v0.0,stats_sum:v0.0}",
        0,
        vec![
            Value::Int(IntKind::U64, 16),
            Value::Int(IntKind::U64, 20),
            Value::Int(IntKind::U64, 10_048),
            Value::Int(IntKind::U64, 77),
            Value::Int(IntKind::U64, 2),
            Value::Int(IntKind::U64, 0),
        ],
    );
    for slot in [
        "base_api.run_state_sugar",
        "base_api.run_let_interleaved",
        "base_api.run_inlined",
        "nested_api.run_nested",
    ] {
        let (v, st) = eval_parity(slot);
        assert_eq!(v, expected_base, "{slot}: unexpected AutoParSummary");
        assert_eq!(
            st.inferred_forks, 1,
            "{slot}: must infer exact 1 unified 4-way fork, got {st:?}"
        );
        assert_eq!(
            st.parallelized_branches, 4,
            "{slot}: must parallelize all 4 branches concurrently, got {st:?}"
        );
        assert_eq!(
            st.array_disjoint_joins, 1,
            "{slot}: must merge even/odd FlatSlab grid via ArrayDisjointMerge, got {st:?}"
        );
        assert!(
            st.serialized_conflicts.is_empty(),
            "{slot}: expected 0 conflicts, got {st:?}"
        );
    }

    // 3. Downstream confluent OOP `prior` mixin (`audited_api`):
    //    Logs `stats_mk(16, 3)` and `stats_mk(20, 5)` in opposite operand orders ->
    //    `stats_sum = (16 + 3) + (20 + 5) = 44`, STILL exact 4-way parallel wave + 1 ConfluentFold!
    let expected_audited = Value::data(
        "{a_len:v0.0,b_len:v0.0,grid_sum:v0.0,ob_tag:v0.0,ro_len:v0.0,stats_sum:v0.0}",
        0,
        vec![
            Value::Int(IntKind::U64, 16),
            Value::Int(IntKind::U64, 20),
            Value::Int(IntKind::U64, 10_048),
            Value::Int(IntKind::U64, 77),
            Value::Int(IntKind::U64, 2),
            Value::Int(IntKind::U64, 44),
        ],
    );
    let (v_aud, st_aud) = eval_parity("audited_api.run_state_sugar");
    assert_eq!(v_aud, expected_audited);
    assert_eq!(
        st_aud.inferred_forks, 1,
        "audited mixin must preserve 1 fork: {st_aud:?}"
    );
    assert_eq!(
        st_aud.parallelized_branches, 4,
        "audited mixin must keep 4-way fork: {st_aud:?}"
    );
    assert_eq!(
        st_aud.confluent_joins, 1,
        "audited mixin must use ConfluentFold: {st_aud:?}"
    );
    assert_eq!(st_aud.array_disjoint_joins, 1);

    // 4. Negative Control 1: `conflict_mixin_api` overrides `emit_right` to mutate `buf_a`!
    //    - `base_api.run_pair`: 1 fork (2 branches)
    //    - `conflict_mixin_api.run_pair`: 0 forks (automatically serialized, conflict logged!)
    //    - `conflict_mixin_api.run_state_sugar`: Wave 0 runs 3-way (`emit_left || pass_even || pass_odd`),
    //      Wave 1 serializes `emit_right` after `emit_left`, `a_len = 17` bit-exact!
    let (_, st_bp) = eval_parity("base_api.run_pair");
    assert_eq!(st_bp.inferred_forks, 1);
    assert_eq!(st_bp.parallelized_branches, 2);

    let (v_cp, st_cp) = eval_parity("conflict_mixin_api.run_pair");
    assert_eq!(
        st_cp.inferred_forks, 0,
        "conflict_mixin_api.run_pair MUST serialize on buf_a ExclusiveWrite: {st_cp:?}"
    );
    assert!(!st_cp.serialized_conflicts.is_empty());

    let (v_cf, st_cf) = eval_parity("conflict_mixin_api.run_state_sugar");
    assert_eq!(st_cf.inferred_forks, 1);
    assert_eq!(
        st_cf.parallelized_branches, 3,
        "conflict_mixin_api.run_state_sugar must run 3-way wave and serialize emit_right: {st_cf:?}"
    );
    assert!(!st_cf.serialized_conflicts.is_empty());
    // Both `run_pair` and `run_state_sugar` under `conflict_mixin_api` have `a_len = 17`!
    let (_, _, cp_fields) = v_cp.into_data().unwrap();
    let (_, _, cf_fields) = v_cf.into_data().unwrap();
    assert_eq!(cp_fields[0], Value::Int(IntKind::U64, 17));
    assert_eq!(cf_fields[0], Value::Int(IntKind::U64, 17));

    // 5. §2.6 Disjoint ranges `[0, 64)` vs `[64, 128)` & conflicting stencil negative control!
    //    sum = 8128 + 64*100 + 64*200 = 8128 + 19200 = 27328.
    let (v_rng, st_rng) = eval_parity("demo_disjoint_ranges");
    assert_eq!(v_rng, Value::Int(IntKind::U64, 27_328));
    assert_eq!(st_rng.inferred_forks, 1);
    assert_eq!(st_rng.array_disjoint_joins, 1);

    let (_, st_stn) = eval_parity("demo_conflicting_stencil");
    assert_eq!(
        st_stn.inferred_forks, 0,
        "conflicting stencil (RAW/WAR on odd indices) MUST serialize: {st_stn:?}"
    );
    assert!(!st_stn.serialized_conflicts.is_empty());

    // 6. CLI `glam query autopar <slot> <ref> --json` diagnostic inspection!
    let q_aud = run_glam(
        &home,
        &[
            "query",
            "autopar",
            "audited_api.run_state_sugar",
            "ap_stress/head",
            "--json",
        ],
    );
    assert!(
        q_aud.contains("\"inferred_forks\":1")
            && q_aud.contains("\"parallelized_branches\":4")
            && q_aud.contains("\"confluent_joins\":1")
            && q_aud.contains("\"array_disjoint_joins\":1")
            && q_aud.contains("\"serialized_conflicts\":[]"),
        "unexpected CLI autopar JSON for audited_api: {q_aud}"
    );

    let q_cnf = run_glam(
        &home,
        &[
            "query",
            "autopar",
            "conflict_mixin_api.run_pair",
            "ap_stress/head",
            "--json",
        ],
    );
    assert!(
        q_cnf.contains("\"inferred_forks\":0")
            && q_cnf.contains("\"ExclusiveWrite vs ExclusiveWrite\""),
        "unexpected CLI autopar JSON for conflict_mixin_api: {q_cnf}"
    );

    let _ = fs::remove_dir_all(&home);
}
