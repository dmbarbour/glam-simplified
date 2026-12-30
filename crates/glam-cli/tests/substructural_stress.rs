//! Stressor 9 — Subjective `:opaque` + `:linear`/`:unique` Disciplines, Structural Read-Only
//! Borrows, Speculative `:try-alt`, and Second-Class Trait Bundles (`stdlib/substructural_stress.glam`):
//! - Verifies `:opaque :linear Obligation` (unforgeable outside `Obligation`, opt-in `(:unfold ...)`
//!   escape hatch, linear discharge through speculative `:try-alt`).
//! - Verifies `:opaque :unique MutBuf` (nominal 1-ctor inductive, single-call `&!buf` borrow sugar,
//!   explicit `(:borrow !buf as &rb in ...)` sharing `&rb` across parallel `par_pair` AND `:try-alt`,
//!   and linear-safe nominal `(:with . !b ...)` functional update).
//! - Verifies second-class object-based trait bundles (`(:using $m : Monoid)` / `(:bundle Monoid Inst)`)
//!   with 3 coexisting instances (2 on the exact same carrier `:U64` + 1 on `:U32`), erased kernel-checked
//!   monoid laws, bundle forwarding, and multicore parallel `array_reduce` parameterized by `$m.op`.
//! - Verifies lossless `glam view --src` + `glam-bundle-v1` CAS export/import roundtrip.
//! - Kills 8/8 declarative QTT law mutants!

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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
        "glam_substruct_stress_{tag}_{}_{}",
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
fn stress_test_6_substructural_borrows_and_traits() {
    let home = temp_home("substruct");
    let root = workspace_root();
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "substruct"]);

    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/substructural_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "substruct/head",
        ],
    );

    // 1. QTT typecheck! (`Monoid.*` are expected unfulfilled abstracts on the trait template.)
    let chk = run_glam(&home, &["check", "substruct/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Evaluate all concrete substructural, borrow, `:try-alt`, and trait-bundle demos!
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_linear_primary"]).contains("= 52 "),
        "expected linear :try-alt primary = 42 + 10 = 52"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_linear_fallback"]).contains("= 142 "),
        "expected linear :try-alt fallback = 42 + 100 = 142"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_debug_unfold"]).contains("= 1007 "),
        "expected explicit (:unfold Obligation) = 7 + 1000 = 1007"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_mutbuf_workflow"]).contains("= 3149 "),
        "expected MutBuf borrow + par_pair + :try-alt + push + freeze = 3149"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_sum_fold4"]).contains("= 100 "),
        "expected U64Sum fold4(10,20,30,40) = 100"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_shifted_fold3"]).contains("= 16 "),
        "expected U64ShiftedSum fold3(11,12,13) = 16"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_u32_fold3"]).contains("= 18 "),
        "expected U32Sum fold3(5u32,6u32,7u32) = 18"
    );
    assert!(
        run_glam(&home, &["eval", "substruct/head", "demo_par_reduce_sum"]).contains("= 136 "),
        "expected parallel array_reduce(U64Sum, 1..=16) = 136"
    );
    assert!(
        run_glam(
            &home,
            &["eval", "substruct/head", "demo_par_reduce_shifted"]
        )
        .contains("= 20 "),
        "expected parallel array_reduce(U64ShiftedSum, [11,12,13,14]) = 20"
    );

    // 3. Kill ALL 8/8 declarative QTT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "substruct/head", "--timeout-ms", "2000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":8") && mrep.contains("\"survived\":0"),
        "expected 8/8 substructural/borrow/trait mutants killed: {mrep}"
    );

    // 4. Verify `glam view --src` prints `:opaque :linear` / `:opaque :unique` / `:&` / `:borrow` / `:try-alt`
    //    AND `glam export` -> `glam import` CAS bundle roundtrips losslessly!
    let src_view = run_glam(&home, &["view", "substruct/head", "--src"]);
    assert!(
        src_view.contains("(:data :opaque :linear Obligation"),
        "{src_view}"
    );
    assert!(
        src_view.contains("(:struct :opaque :unique MutBuf"),
        "{src_view}"
    );
    assert!(src_view.contains("(:& "), "{src_view}");
    assert!(src_view.contains("(:borrow "), "{src_view}");
    assert!(src_view.contains("(:try-alt "), "{src_view}");

    let bundle_path = home.join("substruct.glambundle");
    run_glam(
        &home,
        &[
            "export",
            "substruct/head",
            "-o",
            bundle_path.to_str().unwrap(),
        ],
    );
    let home2 = temp_home("substruct_imp");
    run_glam(&home2, &["init"]);
    run_glam(&home2, &["import", bundle_path.to_str().unwrap()]);
    let spec_h = run_glam(&home, &["query", "spec-hash", "substruct/head"])
        .trim()
        .to_string();
    run_glam(&home2, &["project", "new", "imported"]);
    run_glam(
        &home2,
        &[
            "tx",
            "--into",
            "imported/head",
            "-e",
            &format!("(:add-parent @{spec_h})"),
        ],
    );
    assert!(
        run_glam(&home2, &["eval", "imported/head", "demo_mutbuf_workflow"]).contains("= 3149 ")
    );
    assert!(run_glam(&home2, &["eval", "imported/head", "demo_par_reduce_sum"]).contains("= 136 "));

    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&home2);
}
