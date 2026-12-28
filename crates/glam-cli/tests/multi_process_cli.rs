//! True multi-process OS integration tests for the `glam` CLI binary:
//! - Concurrent independent `glam` OS processes opening drafts, editing disjoint slots,
//!   and landing via 3-tier OCC against one shared `$GLAM_HOME` (SQLite WAL).
//! - End-to-end export/import (`--with-proofs`, default eager verify vs `--lazy-proofs`),
//!   pure `extract`, `diff`, `cache stats`, `:smoke`, and interactive `glam shell` via stdin.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

static INT_SEQ: AtomicU64 = AtomicU64::new(0);

fn glam_bin() -> &'static str {
    env!("CARGO_BIN_EXE_glam")
}

fn temp_dir(label: &str) -> PathBuf {
    let n = INT_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "glam_multiproc_{label}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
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

#[test]
fn multi_process_wal_concurrent_agents_and_full_cli_workflow() {
    let home = temp_dir("workflow");
    run_glam(&home, &["seed-demo"]);

    // Spawn 5 real OS `glam` child processes simultaneously against the same `$GLAM_HOME`!
    let mut workers = Vec::new();
    for i in 0..5u64 {
        let h = home.clone();
        workers.push(thread::spawn(move || {
            let d = format!("proc-{i}");
            let wref = format!("wip/{d}");
            let slot = format!("os_proc_slot_{i}");
            let val = format!("{}", 100 + i);
            run_glam(&h, &["draft", "open", &d]);
            run_glam(&h, &["edit", &wref, "--set-u64", &slot, &val, "-m", &d]);
            run_glam(&h, &["land", &wref, "--into", "head"])
        }));
    }

    for w in workers {
        let out = w.join().expect("worker join");
        assert!(
            out.contains("[fast-forward]") || out.contains("[tier-1 commuted]"),
            "unexpected land output: {out}"
        );
    }

    // All 5 OS-process slots MUST exist on `main/head` with zero clobbers!
    let slots_out = run_glam(&home, &["query", "slots", "head"]);
    for i in 0..5u64 {
        assert!(
            slots_out.contains(&format!("os_proc_slot_{i}")),
            "missing os_proc_slot_{i} in:\n{slots_out}"
        );
    }

    // Live staged evaluation (`glam eval`) adapts automatically between `head` and `align-32`!
    let eval16 = run_glam(&home, &["eval", "head", "META.doc.summary"]);
    assert!(eval16.contains("stack_align=16"));
    let eval32 = run_glam(&home, &["eval", "align-32", "META.doc.summary"]);
    assert!(eval32.contains("stack_align=32"));
    let eval_bytes = run_glam(&home, &["eval", "head", "probe_code_bytes"]);
    assert!(eval_bytes.contains("Bytes(64 B)"));

    // Semantic diff between `head` and `align-32`, pure extract, bundle export/import, cache stats!
    let diff_out = run_glam(&home, &["diff", "head", "align-32"]);
    assert!(diff_out.contains("[impl-only         ] abi.stack_align"));

    let dist_dir = home.join("dist");
    let ext_out = run_glam(
        &home,
        &["extract", "head", "-o", dist_dir.to_str().unwrap()],
    );
    assert!(ext_out.contains("binary_blake3="));
    assert!(dist_dir.join("bin/fn_log_add").exists());
    assert!(dist_dir.join("bin/rv64_probe.bin").exists());
    assert!(dist_dir.join("proofs/fn_log_add.cert").exists());

    let bundle_path = home.join("release.glam");
    run_glam(
        &home,
        &[
            "export",
            "head",
            "--with-proofs",
            "-o",
            bundle_path.to_str().unwrap(),
        ],
    );

    let import_home = temp_dir("imported");
    let imp_out = run_glam(
        &import_home,
        &[
            "import",
            bundle_path.to_str().unwrap(),
            "--as",
            "imported/v1",
        ],
    );
    assert!(imp_out.contains("verified_locally="));
    assert!(!imp_out.contains("verified_locally=0"));

    // Interactive `glam shell` via piped stdin!
    let mut child = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .arg("shell")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn glam shell");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "cd abi").unwrap();
        writeln!(stdin, "ls").unwrap();
        writeln!(stdin, "cache stats").unwrap();
        writeln!(stdin, "quit").unwrap();
    }
    let sh_out = child.wait_with_output().expect("wait shell");
    assert!(sh_out.status.success());
    let sh_txt = String::from_utf8_lossy(&sh_out.stdout);
    assert!(sh_txt.contains("abi.stack_align"));
    assert!(sh_txt.contains("proof_certs (VerifiedLocally)"));

    // Phase 2: `glam tx` via stdin S-expr, `glam view --src`, and `--json` diagnostics!
    let mut tx_child = Command::new(glam_bin())
        .arg("--home")
        .arg(&home)
        .args(["tx", "-", "--into", "head", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn glam tx");
    {
        let stdin = tx_child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"(tx (author "ai-agent") (message "tx phase2 test")
                 (introduce tx_banner : Str = (str-concat "tx-align=" (str-from-u64 self.abi.stack_align))))"#
        )
        .unwrap();
    }
    let tx_out = tx_child.wait_with_output().expect("wait tx");
    assert!(
        tx_out.status.success(),
        "glam tx failed: {}",
        String::from_utf8_lossy(&tx_out.stderr)
    );
    let tx_json = String::from_utf8_lossy(&tx_out.stdout);
    assert!(tx_json.contains("\"status\":\"ok\""));
    assert!(tx_json.contains("\"clauses\":1"));

    let eval_tx = run_glam(&home, &["eval", "head", "tx_banner", "--json"]);
    assert!(eval_tx.contains("\"value\":\"tx-align=16\""));

    let view_src = run_glam(&home, &["view", "--src", "head", "tx_banner"]);
    assert!(view_src.contains("(introduce tx_banner : Str ="));
    assert!(view_src.contains("self.abi.stack_align"));

    let check_json = run_glam(&home, &["check", "head", "--json"]);
    assert!(check_json.contains("\"status\":\"ok\""));
    let verify_json = run_glam(&home, &["verify", "head", "--json"]);
    assert!(verify_json.contains("\"status\":\"verified\""));
    let diff_json = run_glam(&home, &["diff", "head", "align-32", "--json"]);
    assert!(diff_json.contains("\"kind\":\"impl-only\""));
    let query_json = run_glam(&home, &["query", "slots", "head", "--json"]);
    assert!(query_json.contains("\"path\":\"tx_banner\""));

    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&import_home);
}
