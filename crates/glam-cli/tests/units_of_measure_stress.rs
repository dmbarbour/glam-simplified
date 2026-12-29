//! Units-of-Measure Multi-Function Arithmetic Stressor (`stdlib/units_stress.glam`):
//! - Verifies 4-dimensional QTT `0`-erased exponent arithmetic `(Bytes, Words, Cycles, Insns)`
//!   across 9 interacting functions (`words_to_bytes`, `frame_bytes`, `code_bytes`,
//!   `total_footprint`, `fetch_cycles`, `exec_cycles`, `total_cycles`, `effective_bw`,
//!   `code_share_pct`) + polymorphic `uom.{add,sub,mul,div,double,scale}`.
//! - Verifies 5/5 dimensional-safety & erasure-leak QTT mutants are killed cleanly.
//! - Verifies 1-slot downstream hardware override (`RV64I 8 B/word` -> `RV32I 4 B/word`)
//!   recomputes exact dimensional results and live docs automatically.
//! - Explicitly probes & documents the current symbolic-exponent boundary of `glam-kernel::whnf`
//!   (`0 + ~b == ~b` / `~b - ~b == 0` requires abelian exponent normalization in a future kernel pass).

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
        "glam_uom_stress_{tag}_{}_{}",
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
fn stress_test_4_units_of_measure_arithmetic() {
    let home = temp_home("units");
    let root = workspace_root();
    run_glam(&home, &["init"]);

    // 1. Load `stdlib/logic.glam` and inherit into `units` project
    run_glam(&home, &["project", "new", "std_logic"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/logic.glam").to_str().unwrap(),
            "--into",
            "std_logic/head",
        ],
    );
    let logic_spec = run_glam(&home, &["query", "spec-hash", "std_logic/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "units"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "units/head",
            "-e",
            &format!("(:add-parent @{logic_spec})"),
            "-m",
            "inherit std/logic",
        ],
    );
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/units_stress.glam").to_str().unwrap(),
            "--into",
            "units/head",
        ],
    );

    // 2. QTT typecheck & typed VC proof check!
    let chk = run_glam(&home, &["check", "units/head", "--json"]);
    assert!(chk.contains("\"unfulfilled_abstracts\":[]"), "{chk}");
    let ver = run_glam(&home, &["verify", "units/head", "--json"]);
    assert!(ver.contains("\"status\":\"verified\""), "{ver}");

    // 3. Evaluate exact runtime outputs — proving 0-erasure skips all 4 erased dimension args!
    // RV64I (8 B/word): 8*8 + 64 + 32*4 = 256 B; fetch 256/16=16 + exec 32*2=64 + pro 6*2=12 = 92 cyc
    assert!(
        run_glam(
            &home,
            &["eval", "units/head", "calc.sample_footprint_bytes"]
        )
        .contains("256")
    );
    assert!(run_glam(&home, &["eval", "units/head", "calc.sample_cycles"]).contains("92"));
    assert!(run_glam(&home, &["eval", "units/head", "calc.sample_bw"]).contains("2"));
    assert!(run_glam(&home, &["eval", "units/head", "calc.sample_code_pct"]).contains("50"));

    // Runtime `Qty` value holds ONLY the 1 bare U64 payload (all 4 dimension exponents erased!)
    let qty_val = run_glam(&home, &["eval", "units/head", "calc.sample_footprint_q"]);
    assert!(
        qty_val.contains("Qty#0(1 fields)"),
        "expected Qty with 1 runtime field (4 erased dims): {qty_val}"
    );

    // 4. Kill 5/5 dimensional-safety & 0-erasure QTT law mutants!
    let mrep = run_glam(
        &home,
        &["mutate", "units/head", "--timeout-ms", "2000", "--json"],
    );
    assert!(
        mrep.contains("\"killed\":5") && mrep.contains("\"survived\":0"),
        "expected 5/5 dimensional-safety mutants killed by QTT: {mrep}"
    );

    // 5. 1-slot downstream hardware override: RV64I (8 B/word) -> RV32I (4 B/word)!
    // 8*4 + 64 + 128 = 224 B; fetch 224/16=14 + exec 64 + pro 12 = 90 cyc; code_share = 12800/224 = 57%
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "units/head",
            "-e",
            "(:override hw.bytes_per_word = (uom.mk 1i32 -1i32 0i32 0i32 4))",
            "-m",
            "switch target word size from 8 B/word to 4 B/word (RV32I)",
        ],
    );
    run_glam(&home, &["verify", "units/head"]);
    assert!(
        run_glam(
            &home,
            &["eval", "units/head", "calc.sample_footprint_bytes"]
        )
        .contains("224")
    );
    assert!(run_glam(&home, &["eval", "units/head", "calc.sample_cycles"]).contains("90"));
    assert!(run_glam(&home, &["eval", "units/head", "calc.sample_code_pct"]).contains("57"));
    let doc = run_glam(&home, &["eval", "units/head", "META.doc.summary"]);
    assert!(
        doc.contains("footprint=224 B") && doc.contains("cycles=90"),
        "{doc}"
    );

    // 6. Probe symbolic-exponent abelian identity boundary (`~b - ~b == 0i32` in generic `ratio` via `uom.div`):
    //    `glam-kernel::whnf` currently folds concrete constants `(IntVal, IntVal)` in O(1),
    //    so symbolic `(:sub.i32 ~b ~b)` does NOT yet normalize to `0i32` — document this clearly!
    let symbolic_ratio = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args([
            "tx",
            "--into",
            "units/head",
            "-e",
            r#"(:introduce uom.sym_ratio :
                 (:pi (~b : :I32) (:pi (~w : :I32) (:pi (~c : :I32) (:pi (~k : :I32)
                   (:-> ($ (:Data Qty ~b ~w ~c ~k)) ($ (:Data Qty ~b ~w ~c ~k)) (:Data Qty 0i32 0i32 0i32 0i32)))))) =
                 (:lam ((~b : :I32) (~w : :I32) (~c : :I32) (~k : :I32)
                        ($x : (:Data Qty ~b ~w ~c ~k)) ($y : (:Data Qty ~b ~w ~c ~k)))
                   (uom.div ~b ~w ~c ~k ~b ~w ~c ~k $x $y)))"#,
        ])
        .output()
        .expect("probe symbolic ratio");
    assert!(
        !symbolic_ratio.status.success(),
        "expected symbolic `~b - ~b == 0` to expose missing abelian-group normalization in kernel whnf"
    );

    let _ = fs::remove_dir_all(&home);
}
