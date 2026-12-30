//! End-to-end CLI + SQLite CAS integration tests for the Unified Object Model:
//! 1. Open `:data` & `:struct` inheritance (`ExtExpr` inheriting `^Expr` + adding `Div` + removing
//!    `Mul` + re-introducing `Mul`; `TracedState` inheriting `^State` + polymorphic `:with`!).
//! 2. Downstream non-invasive extension of an inherited `:struct` (`State` extended with ghost
//!    field `taint`) automatically preserved by inherited polymorphic `:with` emitters.
//! 3. Non-monotonic `:remove` conflict lattice (symmetric `DiamondConflict` in both parent orders,
//!    idempotent sibling `remove+remove`, descendant resolution) persisted through SQLite CAS.
//! 4. Relative lexical `depth` (`^`, `^^`, `_` prior) + `EdgeMap` mounting + `glam view --src` +
//!    `glam-bundle-v1` export/import wire round-trip of all new `SlotBody`/`ClauseKind`/`ReadDep`.
//! 5. QTT local sigil shadowing enforcement (`!c` allowed & leak-checked, `$x`/`~t` rejected).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static UOM_SEQ: AtomicU64 = AtomicU64::new(0);

fn glam_bin() -> &'static str {
    env!("CARGO_BIN_EXE_glam")
}

fn temp_dir(label: &str) -> PathBuf {
    let n = UOM_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("glam_uom_{label}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    dir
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
        "glam {:?} failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args,
        out.status.code()
    );
    stdout
}

fn run_glam_expect_err(home: &Path, args: &[&str]) -> String {
    let out = Command::new(glam_bin())
        .arg("--home")
        .arg(home)
        .args(args)
        .output()
        .expect("spawn glam");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !out.status.success(),
        "expected glam {:?} to FAIL, but it succeeded:\nstdout:\n{stdout}",
        args
    );
    format!("{stdout}\n{stderr}")
}

#[test]
fn open_data_and_struct_inheritance_polymorphic_with_and_bundle_roundtrip() {
    let home = temp_dir("data_struct_inherit");
    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "schemas"]);

    let base_tx = r#"
        (:tx (:author "test") (:message "open data & struct inheritance with polymorphic :with")
          ; Base open variant `Expr` using `.` open self-recursion
          (:data Expr ()
            (Const ($ :U64))
            (Add ($ .) ($ .))
            (Mul ($ .) ($ .)))

          ; Inherit `Expr` into a brand-new type `ExtExpr` adding `Div` and removing `Mul`!
          (:extend ExtExpr
            (:add-parent ^Expr)
            (:introduce Div : (:ctor ($ .) ($ .)))
            (:remove Mul))

          ; Base open struct `State`
          (:struct State
            (open_frames : :U64)
            (sp : :U64))

          ; Inherit `State` into a brand-new struct `TracedState` adding ghost field `cycles`!
          (:extend TracedState
            (:add-parent ^State)
            (:introduce cycles : (:field :U64)))

          ; Generic emitter written ONLY against `State` via polymorphic `:with`!
          (:introduce init_state : State =
            (:record (open_frames 0) (sp 4096)))
          (:introduce push_frame : (:-> ($ State) State) =
            (:lam ($st : State)
              (:with State $st
                (sp (:u64.sub.wrap (:proj $st sp) 16))
                (open_frames (:u64.add.wrap (:proj $st open_frames) 1)))))

          ; Evaluate `ExtExpr` (rebound `Add` takes `ExtExpr`, `Div` works!)
          (:introduce ext_val : ExtExpr =
            (:ctor ExtExpr.Div
              (:ctor ExtExpr.Add (:ctor ExtExpr.Const 40) (:ctor ExtExpr.Const 20))
              (:ctor ExtExpr.Const 3)))
          (:introduce eval_ext_tag : :U64 =
            (:match ext_val ExtExpr :U64
              (:arm Add ($a $b) 1)
              (:arm Const ($n) $n)
              (:arm Div ($a $b)
                (:match $a ExtExpr :U64
                  (:arm Add ($x $y) 20)
                  (:arm Const ($k) $k)
                  (:arm Div ($x $y) 30)))))

          ; Evaluate `TracedState` updated via polymorphic `:with` preserving `cycles = 77`!
          (:introduce traced0 : TracedState =
            (:record (cycles 77) (open_frames 1) (sp 1024)))
          (:introduce traced1 : TracedState =
            (:with TracedState traced0 (open_frames 2)))
          (:introduce traced_cycles : :U64 = (:proj traced1 cycles))
          (:introduce traced_frames : :U64 = (:proj traced1 open_frames))
          (:introduce traced_sp     : :U64 = (:proj traced1 sp)))
    "#;
    run_glam(&home, &["tx", "--into", "schemas/head", "-e", base_tx]);

    // Verify QTT check + live evaluation of inherited data & struct types!
    let chk = run_glam(&home, &["check", "schemas/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");
    assert!(run_glam(&home, &["eval", "schemas/head", "eval_ext_tag"]).contains("20"));
    assert!(run_glam(&home, &["eval", "schemas/head", "traced_cycles"]).contains("77"));
    assert!(run_glam(&home, &["eval", "schemas/head", "traced_frames"]).contains("2"));
    assert!(run_glam(&home, &["eval", "schemas/head", "traced_sp"]).contains("1024"));

    // Attempting to construct removed `ExtExpr.Mul` MUST be rejected!
    let err_mul = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "schemas/head",
            "-e",
            "(:introduce bad : ExtExpr = (:ctor ExtExpr.Mul (:ctor ExtExpr.Const 1) (:ctor ExtExpr.Const 2)))",
        ],
    );
    assert!(
        err_mul.contains("Mul") || err_mul.contains("UnknownCtor"),
        "{err_mul}"
    );

    // Re-introducing `Mul` on `ExtExpr` after `:remove` MUST succeed cleanly!
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "schemas/head",
            "-e",
            r#"(:tx
                (:extend ExtExpr (:introduce Mul : (:ctor ($ .) ($ .))))
                (:introduce mul_ok : ExtExpr =
                  (:ctor ExtExpr.Mul (:ctor ExtExpr.Const 6) (:ctor ExtExpr.Const 7)))
                (:override eval_ext_tag =
                  (:match mul_ok ExtExpr :U64
                    (:arm Add ($a $b) 1)
                    (:arm Const ($n) $n)
                    (:arm Div ($a $b) 2)
                    (:arm Mul ($a $b) 42))))"#,
        ],
    );
    assert!(run_glam(&home, &["eval", "schemas/head", "eval_ext_tag"]).contains("42"));

    // Downstream non-invasive extension of `State` with a new ghost field `taint`:
    // the inherited `push_frame` emitter (written WITHOUT knowing `taint` existed!)
    // MUST automatically preserve `taint = 99` via polymorphic `:with`!
    let base_hash = run_glam(&home, &["query", "spec-hash", "schemas/head"])
        .trim()
        .to_string();
    run_glam(&home, &["project", "new", "tainted"]);
    let tainted_tx = format!(
        r#"(:tx
            (:add-parent @{base_hash})
            (:extend State (:introduce taint : (:field :U64)))
            (:override init_state = (:record (open_frames 0) (sp 4096) (taint 99)))
            (:override traced0 = (:record (cycles 77) (open_frames 1) (sp 1024) (taint 55)))
            (:introduce after_push : State = (push_frame init_state))
            (:introduce preserved_taint : :U64 = (:proj after_push taint))
            (:introduce updated_sp : :U64 = (:proj after_push sp))
            (:introduce traced_taint : :U64 = (:proj traced1 taint)))"#
    );
    run_glam(&home, &["tx", "--into", "tainted/head", "-e", &tainted_tx]);
    assert!(run_glam(&home, &["eval", "tainted/head", "preserved_taint"]).contains("99"));
    assert!(run_glam(&home, &["eval", "tainted/head", "updated_sp"]).contains("4080"));
    assert!(run_glam(&home, &["eval", "tainted/head", "traced_taint"]).contains("55"));

    // Verify `glam view --src` renders open `:data` and `:struct` cleanly!
    let src_view = run_glam(&home, &["view", "--src", "tainted/head"]);
    assert!(src_view.contains("(:data ExtExpr"), "{src_view}");
    assert!(src_view.contains("(:struct State"), "{src_view}");
    assert!(src_view.contains("(taint : :U64)"), "{src_view}");

    // Export `tainted/head` into a `glam-bundle-v1` archive and import into a fresh `$GLAM_HOME`
    // to prove full `CasEnvelope` wire codec round-trip of all new IR nodes!
    let bundle = home.join("tainted.bundle");
    run_glam(
        &home,
        &["export", "tainted/head", "-o", bundle.to_str().unwrap()],
    );
    let fresh = temp_dir("imported_uom");
    run_glam(&fresh, &["init"]);
    run_glam(
        &fresh,
        &["import", bundle.to_str().unwrap(), "--as", "reloaded/head"],
    );
    assert!(run_glam(&fresh, &["eval", "reloaded/head", "preserved_taint"]).contains("99"));
    assert!(run_glam(&fresh, &["eval", "reloaded/head", "eval_ext_tag"]).contains("42"));

    let _ = fs::remove_dir_all(&home);
    let _ = fs::remove_dir_all(&fresh);
}

#[test]
fn symmetric_remove_diamond_relative_depth_mounting_and_sigil_shadowing() {
    let home = temp_dir("diamond_depth_sigils");
    run_glam(&home, &["init"]);

    // 1. Symmetric `:remove` vs `:override` diamond + idempotent `remove+remove` + resolution
    run_glam(&home, &["project", "new", "base"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "base/head",
            "-e",
            "(:tx (:introduce a : :U64 = 1) (:introduce b : :U64 = 2) (:introduce c : :U64 = 3))",
        ],
    );
    let h_base = run_glam(&home, &["query", "spec-hash", "base/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "left"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "left/head",
            "-e",
            &format!("(:tx (:add-parent @{h_base}) (:override a = 10) (:remove b) (:remove c))"),
        ],
    );
    let h_left = run_glam(&home, &["query", "spec-hash", "left/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "right"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "right/head",
            "-e",
            &format!("(:tx (:add-parent @{h_base}) (:remove a) (:override b = 20) (:remove c))"),
        ],
    );
    let h_right = run_glam(&home, &["query", "spec-hash", "right/head"])
        .trim()
        .to_string();

    // Unresolved diamond MUST fail symmetrically in BOTH parent orders!
    run_glam(&home, &["project", "new", "bad_lr"]);
    let err_lr = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "bad_lr/head",
            "-e",
            &format!("(:tx (:add-parent @{h_left}) (:add-parent @{h_right}))"),
        ],
    );
    assert!(
        err_lr.contains("DiamondConflict") || err_lr.contains("conflict"),
        "{err_lr}"
    );

    run_glam(&home, &["project", "new", "bad_rl"]);
    let err_rl = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "bad_rl/head",
            "-e",
            &format!("(:tx (:add-parent @{h_right}) (:add-parent @{h_left}))"),
        ],
    );
    assert!(
        err_rl.contains("DiamondConflict") || err_rl.contains("conflict"),
        "{err_rl}"
    );

    // Resolved diamond in BOTH parent orders (`left+right` AND `right+left`):
    // descendant `(:remove a)` + `(:replace b : :U64 = 99)`; `c` idempotently removed!
    for (proj, p1, p2) in [
        ("resolved_lr", &h_left, &h_right),
        ("resolved_rl", &h_right, &h_left),
    ] {
        run_glam(&home, &["project", "new", proj]);
        let target = format!("{proj}/head");
        run_glam(
            &home,
            &[
                "tx",
                "--into",
                &target,
                "-e",
                &format!(
                    "(:tx (:add-parent @{p1}) (:add-parent @{p2}) (:remove a) (:replace b : :U64 = 99))"
                ),
            ],
        );
        assert!(run_glam(&home, &["eval", &target, "b"]).contains("99"));
        let slots = run_glam(&home, &["query", "slots", &target]);
        assert!(
            !slots.contains("\na "),
            "a must be removed in {proj}:\n{slots}"
        );
        assert!(
            !slots.contains("\nc "),
            "c must be idempotently removed in {proj}:\n{slots}"
        );
    }

    // 2. Relative lexical `depth` (`^`, `^^`, `_`) + `EdgeMap` mounting
    run_glam(&home, &["project", "new", "nested"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "nested/head",
            "-e",
            r#"(:tx
                (:introduce root_k : :U64 = 5)
                (:extend outer
                  (:introduce base_val : :U64 = 100)
                  (:extend inner
                    (:introduce computed : :U64 = (:u64.add.wrap (:u64.add.wrap ^base_val ^^root_k) 18))
                    (:override computed = (:u64.add.wrap _computed 7)))))"#,
        ],
    );
    assert!(run_glam(&home, &["eval", "nested/head", "outer.inner.computed"]).contains("130"));
    let h_nested = run_glam(&home, &["query", "spec-hash", "nested/head"])
        .trim()
        .to_string();

    run_glam(&home, &["project", "new", "mounted"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "mounted/head",
            "-e",
            &format!("(:tx (:add-parent @{h_nested} (:map (:rule * sub))))"),
        ],
    );
    assert!(run_glam(&home, &["eval", "mounted/head", "sub.outer.inner.computed"]).contains("130"));

    // Selective-lift PathMap (`* -> sub`, `root_k -> root_k`) + overriding `root_k = 50` -> 100 + 50 + 18 + 7 = 175!
    run_glam(&home, &["project", "new", "lifted"]);
    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "lifted/head",
            "-e",
            &format!(
                "(:tx (:add-parent @{h_nested} (:map (:rule * sub) (:rule root_k root_k))) (:override root_k = 50))"
            ),
        ],
    );
    assert!(run_glam(&home, &["eval", "lifted/head", "sub.outer.inner.computed"]).contains("175"));

    // 3. QTT sigil shadowing rules enforced at CLI boundary:
    //    `$x` and `~t` shadowing rejected; linear `!c` rebinding allowed & leak-checked!
    run_glam(&home, &["project", "new", "sigils"]);
    let err_omega = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "sigils/head",
            "-e",
            "(:introduce bad_shadow : (:-> ($ :U64) :U64) = (:lam ($x : :U64) (:let ($x : :U64) 1 $x)))",
        ],
    );
    assert!(err_omega.contains("shadow"), "{err_omega}");

    let err_erased = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "sigils/head",
            "-e",
            "(:introduce bad_erased : (:-> (~ (:Type 0)) :U64) = (:lam (~t : (:Type 0)) (:let (~t : (:Type 0)) :U64 0)))",
        ],
    );
    assert!(err_erased.contains("shadow"), "{err_erased}");

    let err_leak = run_glam_expect_err(
        &home,
        &[
            "tx",
            "--into",
            "sigils/head",
            "-e",
            "(:introduce bad_leak : (:-> (! :U64) :U64) = (:lam (!c : :U64) (:let (!c : :U64) 1 !c)))",
        ],
    );
    assert!(err_leak.contains("MultiplicityViolation"), "{err_leak}");

    run_glam(
        &home,
        &[
            "tx",
            "--into",
            "sigils/head",
            "-e",
            r#"(:tx
                (:introduce ok_rebind : (:-> (! :U64) :U64) =
                  (:lam (!c : :U64)
                    (:let (!c : :U64) (:u64.add.wrap !c 10)
                      (:u64.add.wrap !c 32))))
                (:introduce res : :U64 = (ok_rebind 0)))"#,
        ],
    );
    assert!(run_glam(&home, &["eval", "sigils/head", "res"]).contains("42"));

    let _ = fs::remove_dir_all(&home);
}

#[test]
fn total_arithmetic_overflow_disciplines_and_128bit_stdlib() {
    let home = temp_dir("total_arith");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    run_glam(&home, &["init"]);
    run_glam(&home, &["project", "new", "arith"]);
    run_glam(
        &home,
        &[
            "tx",
            root.join("stdlib/arith.glam").to_str().unwrap(),
            "--into",
            "arith/head",
        ],
    );

    // 1. QTT typecheck + symbolic theorems + IsFlat U128 witness all check cleanly!
    let chk = run_glam(&home, &["check", "arith/head", "--json"]);
    assert!(chk.contains("\"status\":\"ok\""), "{chk}");

    // 2. Verify all 128-bit `.add.carry`/`.sub.borrow`/`.mul.wide`, `.exact`, and `.opt` values!
    assert!(
        run_glam(&home, &["eval", "arith/head", "sample.sq_max_hi"])
            .contains("= 18446744073709551614 ")
    );
    assert!(run_glam(&home, &["eval", "arith/head", "sample.sq_max_lo"]).contains("= 1 "));
    assert!(run_glam(&home, &["eval", "arith/head", "sample.carry_rt_hi"]).contains("= 0 "));
    assert!(
        run_glam(&home, &["eval", "arith/head", "sample.carry_rt_lo"])
            .contains("= 18446744073709551615 ")
    );
    assert!(run_glam(&home, &["eval", "arith/head", "sample.exact_sum"]).contains("= 350 "));
    assert!(run_glam(&home, &["eval", "arith/head", "sample.exact_div"]).contains("= 125 "));
    assert!(run_glam(&home, &["eval", "arith/head", "sample.opt_div_zero"]).contains("= 999 "));
    assert!(run_glam(&home, &["eval", "arith/head", "sample.opt_ovf_add"]).contains("= 777 "));
    assert!(
        run_glam(&home, &["eval", "arith/head", "sample.opt_i8_min_div_neg1"]).contains("= 55 ")
    );
    assert!(run_glam(&home, &["eval", "arith/head", "sample.wide_i8_hi"]).contains("= 64 "));

    // 3. All 6 overflow/underflow/div-by-0/I8::MIN-div-(-1) QTT law mutants MUST be killed!
    let mut_out = run_glam(&home, &["mutate", "arith/head", "--json"]);
    assert!(
        mut_out.contains("\"killed\":6") && mut_out.contains("\"survived\":0"),
        "expected 6/6 overflow/partiality mutants killed: {mut_out}"
    );

    let _ = fs::remove_dir_all(&home);
}
