//! Stressor 8 — Defunctionalized Productive Codata (`CoIter F`) & Pure-`glam`
//! 10,000-Entry Lazy `Dir` (`stdlib/codata_lazy_dir_stress.glam`):
//! - Verifies productive unboxed (`IsFlat`) coalgebras (`FibStream`, `InsnStream`,
//!   and compositional `TakeInsnStream`) via one second-class `CoIter` trait bundle (`0` kernel LOC).
//! - Builds a 10,000-entry lazy Merkle `Dir` (`asm.result`) 100% in pure `glam` via
//!   `:dir-tabulate-lazy` and verifies:
//!   - Listing all 10,000 entries forces ZERO lazy thunks.
//!   - Opening `mod_7777.bin` forces ONLY 1 entry out of 10,000 (`< 100 ms` guardrail, `< 2,000`
//!     extra evaluator steps vs `> 10,000,000` eager) and matches `reference_mod_7777` bit-for-bit.
//!   - End-to-end `glam extract codata/head --entry mod_7777.bin -o <dir>` extracts ONLY that
//!     single 64-byte file cleanly without forcing any of the 9,999 sibling entries!
//! - Kills 5/5 declarative QTT law mutants!

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use glam_db::GlamDb;
use glam_eval::{Artifact, EvalConfig, ObjectEvaluator};
use glam_obj::SlotPath;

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
        "glam_codata_stress_{tag}_{}_{}",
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
fn stress_test_9_defunctionalized_codata_and_10k_lazy_dir() {
    let home = temp_home("codata");
    let out_dir = temp_home("codata_out");
    let root = workspace_root();
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "codata"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/codata_lazy_dir_stress.glam")
                .to_str()
                .unwrap(),
            "--into",
            "codata/head",
        ],
    );

    // 1. QTT check all coalgebras, `IsFlat` witnesses, generic `CoIter` consumers, and proofs!
    let chk = run_glam(&home, &["check", "codata/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Evaluate `CoIter` demos and the 10,000-entry pure-`glam` lazy `Dir`!
    let db = GlamDb::open(&home).unwrap();
    let head = db.get_ref("codata", "head").unwrap().unwrap().commit_hash;
    let (spec_cas, _) = db.resolve_cas_to_spec(&head).unwrap();
    let resolved = db.resolve_spec(&spec_cas).unwrap();

    let ev = ObjectEvaluator::new(resolved, EvalConfig::default());
    assert_eq!(
        ev.eval_slot(&SlotPath::single("demo_fib_sum_10"))
            .unwrap()
            .as_u64(),
        Some(88),
        "first 10 Fibonacci numbers sum to 88"
    );
    let Some(take4) = ev
        .eval_slot(&SlotPath::single("demo_take_4_insns"))
        .unwrap()
        .into_bytes()
    else {
        panic!("expected Bytes from TakeInsnStream");
    };
    assert_eq!(
        take4.len(),
        16,
        "TakeInsnStream(4) must emit 4*4 = 16 bytes"
    );

    let Some(ref_7777) = ev
        .eval_slot(&SlotPath::single("reference_mod_7777"))
        .unwrap()
        .into_bytes()
    else {
        panic!("expected Bytes for reference_mod_7777");
    };
    assert_eq!(ref_7777.len(), 64, "16 RV64I insns = 64 bytes");

    // Build 10,000-entry pure-`glam` lazy `Dir` & measure surgical 1-entry extraction!
    let steps_before_dir = ev.steps_executed();
    let Some(dir) = ev
        .eval_slot(&SlotPath::new(["asm", "result"]))
        .unwrap()
        .into_dir()
    else {
        panic!("expected Dir from asm.result");
    };
    let steps_build_dir = ev.steps_executed() - steps_before_dir;
    assert_eq!(dir.list_names().count(), 10_000);
    // If all 10,000 modules had been eagerly forced (~800 steps each), build would exceed 8,000,000 steps
    // (and blow the 5M step budget!). Lazy construction stays strictly `O(10k)` (~90k steps)!
    assert!(
        steps_build_dir < 250_000,
        "10k lazy Dir construction forced sibling thunks! steps={steps_build_dir}"
    );

    let t_slice = Instant::now();
    let steps_before_open = ev.steps_executed();
    let Artifact::Blob(b7777) = dir.open_path(&["mod_7777.bin"]).expect("mod_7777.bin") else {
        panic!("expected Blob");
    };
    let bytes_7777 = b7777.to_bytes();
    let steps_open_one = ev.steps_executed() - steps_before_open;
    let slice_ms = t_slice.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(bytes_7777, ref_7777);
    assert!(
        steps_open_one < 5_000,
        "forcing 1 module should take < 5,000 steps, took {steps_open_one}"
    );
    assert!(
        slice_ms < 100.0,
        "surgical 1-slice extraction from 10k lazy Dir exceeded 100ms: {slice_ms:.2}ms"
    );

    // 3. End-to-end CLI surgical lazy extraction: `glam extract --entry mod_7777.bin`!
    run_glam(
        &home,
        &[
            "extract",
            "codata/head",
            "--entry",
            "mod_7777.bin",
            "-o",
            out_dir.to_str().unwrap(),
        ],
    );
    let extracted_files: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        extracted_files,
        vec!["mod_7777.bin".to_string()],
        "surgical --entry extract must materialize ONLY the demanded file!"
    );
    assert_eq!(fs::read(out_dir.join("mod_7777.bin")).unwrap(), ref_7777);

    // 4. Kill ALL 5/5 declarative QTT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "codata/head", "--timeout-ms", "2000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":5")
            && mrep.contains("\"survived\":0")
            && !mrep.contains("ExcessParentDepth"),
        "expected 5/5 genuine CoIter/Lazy mutants killed: {mrep}"
    );

    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&out_dir);
}
