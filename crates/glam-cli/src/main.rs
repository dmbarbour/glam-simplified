//! `glam` — Thin CLI entrypoint for the AI-native content-addressed code database,
//! incremental verifier, pure extractor, interactive shell, and concurrent HTTP server.

mod commands;
mod http_client;
mod http_server;
mod json;
mod layers;

use std::path::PathBuf;
use std::process::ExitCode;

use glam_db::resolve_home_dir;

use crate::commands::{CliContext, dispatch};

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut home_override: Option<PathBuf> = None;
    let mut projects: Vec<String> = Vec::new();
    let mut users: Vec<String> = Vec::new();
    let mut pure = false;
    let mut rest = Vec::new();

    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--home" => {
                if let Some(v) = raw.get(i + 1) {
                    home_override = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                eprintln!("error: --home requires a directory path");
                return ExitCode::FAILURE;
            }
            "-p" | "--project" => {
                if let Some(v) = raw.get(i + 1) {
                    projects.push(v.clone());
                    i += 2;
                    continue;
                }
                eprintln!("error: --project requires an object specifier");
                return ExitCode::FAILURE;
            }
            "-u" | "--user" => {
                if let Some(v) = raw.get(i + 1) {
                    users.push(v.clone());
                    i += 2;
                    continue;
                }
                eprintln!("error: --user requires an object specifier");
                return ExitCode::FAILURE;
            }
            "--pure" | "--no-user" => {
                pure = true;
                i += 1;
                continue;
            }
            "--version" => {
                println!("glam {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            _ => {
                rest.extend_from_slice(&raw[i..]);
                break;
            }
        }
    }

    if projects.is_empty() {
        projects.push(
            std::env::var("GLAM_PROJECT")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "main".into()),
        );
    }
    if users.is_empty() {
        users.push(
            std::env::var("GLAM_USER")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "user".into()),
        );
    }

    let ctx = CliContext {
        home: resolve_home_dir(home_override.as_deref()),
        projects,
        users,
        pure,
        macro_stack: Vec::new(),
    };

    match dispatch(&ctx, &rest) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    use glam_db::{GlamDb, ProofImportMode, seed_demo_projects};

    use super::*;
    use crate::http_client::{RemoteRefStatus, fetch_remote_ref, pull_cas_wavefront};
    use crate::http_server::{HttpRequest, handle_connection, handle_request};

    static CLI_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = CLI_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "glam_cli_test_{label}_{}_{}",
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn http_v1_api_immutable_cas_etag_304_and_sandboxed_html_view() {
        let home = temp_dir("http_router");
        let db = GlamDb::open(&home).expect("open");
        let (c16, _) = seed_demo_projects(&db).expect("seed");
        let default_user = vec!["user".to_string()];

        // 1. `/v1/refs/main/head` returns JSON + ETag, and conditional `If-None-Match` returns 304!
        let r1 = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/v1/refs/main/head".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(r1.status, 200);
        let etag = r1
            .headers
            .iter()
            .find(|(k, _)| k == "ETag")
            .map(|(_, v)| v.clone())
            .expect("ETag present");
        let mut hdrs = BTreeMap::new();
        hdrs.insert("if-none-match".into(), etag);
        let r_304 = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/v1/refs/main/head".into(),
                headers: hdrs,
            },
            &default_user,
            false,
        );
        assert_eq!(r_304.status, 304);

        // 2. `/v1/cas/blake3-256/<hex>` returns immutable Cache-Control and decodable CasEnvelope!
        let cas_path = format!("/v1/cas/{}/{}", c16.alg.name(), c16.to_hex());
        let r_cas = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: cas_path,
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(r_cas.status, 200);
        assert!(
            r_cas
                .headers
                .iter()
                .any(|(k, v)| k == "Cache-Control" && v.contains("immutable"))
        );
        let decoded = glam_hash::CasEnvelope::decode_wire(&r_cas.body).expect("decode wire");
        assert_eq!(decoded.content_hash(), c16);

        // 3. `/p/main/head` & `/p/main/align-32` sandbox live-evaluated `META.view.html` in `<iframe sandbox="" ...>` + CSP!
        let r_html = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/p/main/head".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(r_html.status, 200);
        let html = String::from_utf8(r_html.body).unwrap();
        assert!(html.contains("<iframe sandbox=\"\" srcdoc="));
        assert!(html.contains("abi.stack_align = 16"));
        assert!(
            r_html
                .headers
                .iter()
                .any(|(k, v)| k == "Content-Security-Policy" && v.contains("default-src 'none'"))
        );

        let r_html32 = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/p/main/align-32".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(r_html32.status, 200);
        let html32 = String::from_utf8(r_html32.body).unwrap();
        assert!(html32.contains("abi.stack_align = 32"));
        assert!(html32.contains("stack_align=32"));

        // 4. `/cache` renders cache spend metrics (and `-u` overlay switches dark -> light theme!).
        let light_user = vec![
            "user".to_string(),
            "glam:(:override conf.view.theme = \"light\")".to_string(),
        ];
        let r_cache = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/cache".into(),
                headers: BTreeMap::new(),
            },
            &light_user,
            false,
        );
        assert_eq!(r_cache.status, 200);
        let cache_html = String::from_utf8(r_cache.body).unwrap();
        assert!(cache_html.contains("proof_certs (VerifiedLocally)"));
        assert!(
            cache_html.contains("background:#fff"),
            "composable -u theme override must apply to HTTP UI"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn cli_end_to_end_macro_pure_guard_bundle_and_live_http_wavefront_pull() {
        let src_home = temp_dir("e2e_src");
        let dst_home = temp_dir("e2e_dst");
        let ctx_src = CliContext {
            home: src_home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };

        // Seed, run user macro `:smoke` (check + verify + mutate), ensure `--pure` blocks `:smoke`!
        dispatch(&ctx_src, &["seed-demo".into()]).expect("seed-demo");
        dispatch(&ctx_src, &[":smoke".into()]).expect(":smoke user macro");
        // Verify custom `-u <profile>` initialization & macro execution!
        let alt_user_ctx = CliContext {
            users: vec!["alice".into()],
            ..ctx_src.clone()
        };
        dispatch(&alt_user_ctx, &["init".into()]).expect("init custom user profile");
        dispatch(&alt_user_ctx, &[":inspect".into()]).expect("custom user macro");
        let pure_ctx = CliContext {
            pure: true,
            ..ctx_src.clone()
        };
        assert!(
            dispatch(&pure_ctx, &[":smoke".into()]).is_err(),
            "--pure MUST disable user macros"
        );

        // Live loopback HTTP `glam serve` <-> `glam pull` BFS wavefront sync + ETag 304!
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server_home = src_home.clone();
        let server = thread::spawn(move || {
            let user_specs = vec!["user".to_string()];
            // Serve requests until test completes (accept 40 connections max or until shutdown).
            for stream in listener.incoming().flatten() {
                let h = server_home.clone();
                let _ = handle_connection(stream, &h, &user_specs, false);
            }
        });

        let base_url = format!("http://{addr}");
        let RemoteRefStatus::Updated {
            commit_hash, etag, ..
        } = fetch_remote_ref(&base_url, "main", "v0.1", None).expect("fetch ref")
        else {
            panic!("expected Updated");
        };
        assert_eq!(
            fetch_remote_ref(&base_url, "main", "v0.1", etag.as_deref()).expect("304 check"),
            RemoteRefStatus::NotModified
        );

        let dst_db = GlamDb::open(&dst_home).expect("open dst");
        let pull = pull_cas_wavefront(
            &dst_db,
            &base_url,
            &commit_hash,
            "main",
            &ProofImportMode::VerifyEager,
        )
        .expect("wavefront pull");
        assert!(pull.fetched_envelopes >= 5);
        assert!(pull.proofs_verified >= 8);
        assert!(pull.waves >= 2);

        // Re-pulling the exact same closure hits 100% local cache (0 HTTP CAS fetches)!
        let pull2 = pull_cas_wavefront(
            &dst_db,
            &base_url,
            &commit_hash,
            "main",
            &ProofImportMode::VerifyEager,
        )
        .expect("second pull");
        assert_eq!(pull2.fetched_envelopes, 0);
        assert_eq!(pull2.already_local, 1);

        // Hydrate & check the pulled commit on the destination node cleanly!
        let check_rep = dst_db
            .check_commit(&commit_hash, "main", Some("v0.1"))
            .expect("check pulled commit");
        assert!(check_rep.resolved.slots.len() >= 8);

        drop(server);
        let _ = std::fs::remove_dir_all(&src_home);
        let _ = std::fs::remove_dir_all(&dst_home);
    }

    #[test]
    fn audit_d1_cyclic_user_macro_and_shell_quoting() {
        let home = temp_dir("audit_d1_macro_cycle");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");

        // AUD-076b: Cyclic conf.cli macros (`:loop_a -> :loop_b -> :loop_a`) must error cleanly, never overflow stack.
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec![
                "user".into(),
                "glam:(:tx (:introduce conf.cli.loop_a : :Str = \":loop_b\") (:introduce conf.cli.loop_b : :Str = \":loop_a\"))".into(),
            ],
            pure: false,
            macro_stack: Vec::new(),
        };
        let err = dispatch(&ctx, &[":loop_a".into()])
            .expect_err("AUD-076b: cyclic user macro must return an error");
        assert!(
            err.contains("cyclic user macro"),
            "expected cyclic macro error, got: {err}"
        );

        // AUD-081e: split_shell_words preserves quoted strings with spaces and S-expressions.
        let words = crate::commands::split_shell_words(
            "tx -e '(:introduce x : U64 = 1)' -m \"hello world\"",
        )
        .expect("parse quoted shell words");
        assert_eq!(
            words,
            vec!["tx", "-e", "(:introduce x : U64 = 1)", "-m", "hello world"]
        );
        assert!(crate::commands::split_shell_words("tx -m \"unterminated").is_err());

        let _ = std::fs::remove_dir_all(&home);
    }
}
