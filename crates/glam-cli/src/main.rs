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

    let json_flag = raw.iter().any(|a| a == "--json");
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--home" => {
                if let Some(v) = raw.get(i + 1) {
                    home_override = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                let msg = "--home requires a directory path";
                if json_flag {
                    println!("{{\"status\":\"error\",\"error\":{}}}", json::escape(msg));
                }
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
            "-p" | "--project" => {
                if let Some(v) = raw.get(i + 1) {
                    projects.push(v.clone());
                    i += 2;
                    continue;
                }
                let msg = "--project requires an object specifier";
                if json_flag {
                    println!("{{\"status\":\"error\",\"error\":{}}}", json::escape(msg));
                }
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
            "-u" | "--user" => {
                if let Some(v) = raw.get(i + 1) {
                    users.push(v.clone());
                    i += 2;
                    continue;
                }
                let msg = "--user requires an object specifier";
                if json_flag {
                    println!("{{\"status\":\"error\",\"error\":{}}}", json::escape(msg));
                }
                eprintln!("error: {msg}");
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
            if json_flag && !commands::take_json_emitted() {
                println!("{{\"status\":\"error\",\"error\":{}}}", json::escape(&e));
            }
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
        assert_eq!(pull2.already_local, pull.fetched_envelopes);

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

    #[test]
    fn audit_d2_http_hardening_and_cli_flag_honesty() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let home = temp_dir("audit_d2_main");
        let db = GlamDb::open(&home).expect("open");
        let (c16, c32) = seed_demo_projects(&db).expect("seed");
        let default_user = vec!["user".to_string()];

        // AUD-079a: `user` profile MUST be hidden consistently across ALL 4 HTTP endpoints!
        let r_idx = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        let idx_html = String::from_utf8(r_idx.body).unwrap();
        assert!(
            !idx_html.contains("/p/user/"),
            "AUD-079a: `/` index must not expose hidden user profile"
        );
        let r_p_user = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/p/user/head".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(
            r_p_user.status, 404,
            "AUD-079a: `/p/user/head` must return 404"
        );
        let r_api_user = handle_request(
            &db,
            &HttpRequest {
                method: "GET".into(),
                path: "/v1/refs/user/head".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(
            r_api_user.status, 404,
            "AUD-079a: `/v1/refs/user/head` must return 404"
        );

        // AUD-079b: HEAD response MUST emit Content-Length > 0 and ZERO body bytes (RFC 9110)!
        let r_head = handle_request(
            &db,
            &HttpRequest {
                method: "HEAD".into(),
                path: "/v1/refs/main/head".into(),
                headers: BTreeMap::new(),
            },
            &default_user,
            false,
        );
        assert_eq!(r_head.status, 200);
        let mut wire_buf = Vec::new();
        r_head.write_to(&mut wire_buf).unwrap();
        let wire_str = String::from_utf8(wire_buf).unwrap();
        let (hdrs_part, body_part) = wire_str.split_once("\r\n\r\n").unwrap();
        assert!(hdrs_part.contains("Content-Length: "));
        assert!(
            body_part.is_empty(),
            "AUD-079b: HEAD response must not send body bytes, got {} bytes",
            body_part.len()
        );

        // AUD-072: Oversized request line (> 8 KiB) sent over TCP MUST fail cleanly with 414/431!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_home = home.clone();
        let srv = thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                let _ = handle_connection(stream, &srv_home, &[String::from("user")], false);
            }
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let huge_path = format!("/{}", "a".repeat(16 * 1024));
        let _ = write!(client, "GET {huge_path} HTTP/1.1\r\nHost: x\r\n\r\n");
        let _ = client.flush();
        let mut resp_bytes = Vec::new();
        let _ = client.read_to_end(&mut resp_bytes);
        let _ = srv.join();
        let resp_str = String::from_utf8_lossy(&resp_bytes);
        assert!(
            resp_str.starts_with("HTTP/1.1 414") || resp_str.starts_with("HTTP/1.1 431"),
            "AUD-072: oversized request line must return 414/431, got: {resp_str}"
        );

        // AUD-080a: CRLF injection in fetch_remote_ref MUST be rejected immediately, and IPv6 URLs parse cleanly!
        assert_eq!(
            crate::http_client::parse_http_url("http://[::1]:7420/v1").unwrap(),
            ("[::1]:7420".to_string(), "/v1".to_string())
        );
        assert_eq!(
            crate::http_client::parse_http_url("http://[::1]").unwrap(),
            ("[::1]:80".to_string(), String::new())
        );
        assert!(
            fetch_remote_ref("http://127.0.0.1:9", "main", "head\r\nX-Evil: 1", None).is_err(),
            "AUD-080a: CRLF in path must be rejected"
        );

        // AUD-080b: Chunked Transfer-Encoding + whitespace-padded JSON MUST decode cleanly!
        let mock_chunked = TcpListener::bind("127.0.0.1:0").unwrap();
        let chunk_addr = mock_chunked.local_addr().unwrap();
        let c16_uri = c16.to_uri_string();
        let c16_spec_uri = db.get_commit(&c16).unwrap().root_spec.to_uri_string();
        let mock_srv = thread::spawn(move || {
            if let Ok((mut s, _)) = mock_chunked.accept() {
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 256];
                while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    match s.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => req_buf.extend_from_slice(&tmp[..n]),
                    }
                }
                let json_body = format!(
                    "{{ \"commit\" : \"{c16_uri}\" , \"root_spec\" : \"{c16_spec_uri}\" }}"
                );
                let half = json_body.len() / 2;
                let part1 = &json_body[..half];
                let part2 = &json_body[half..];
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                    part1.len(),
                    part1,
                    part2.len(),
                    part2
                );
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
                let _ = s.shutdown(std::net::Shutdown::Write);
            }
        });
        let chunk_res = fetch_remote_ref(&format!("http://{chunk_addr}"), "main", "head", None)
            .expect("AUD-080b: chunked + whitespace JSON must succeed");
        let _ = mock_srv.join();
        assert!(matches!(
            chunk_res,
            RemoteRefStatus::Updated { commit_hash, .. } if commit_hash == c16
        ));

        // AUD-080c: Truncated Content-Length body MUST be rejected!
        let mock_trunc = TcpListener::bind("127.0.0.1:0").unwrap();
        let trunc_addr = mock_trunc.local_addr().unwrap();
        let trunc_srv = thread::spawn(move || {
            if let Ok((mut s, _)) = mock_trunc.accept() {
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 256];
                while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    match s.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => req_buf.extend_from_slice(&tmp[..n]),
                    }
                }
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{\"commit\":\"short\"}",
                );
                let _ = s.flush();
                let _ = s.shutdown(std::net::Shutdown::Write);
            }
        });
        assert!(
            fetch_remote_ref(&format!("http://{trunc_addr}"), "main", "head", None).is_err(),
            "AUD-080c: truncated Content-Length response must error"
        );
        let _ = trunc_srv.join();

        // AUD-077: `glam tx -e <sexpr> --into wip/d2_tx -m "d2 msg"` MUST honor trailing flags!
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };
        dispatch(&ctx, &["draft".into(), "open".into(), "d2_tx".into()]).unwrap();
        let head_before = db.get_ref("main", "head").unwrap().unwrap().commit_hash;
        dispatch(
            &ctx,
            &[
                "tx".into(),
                "-e".into(),
                "(:tx (:introduce d2_flag_ok : :U64 = 77))".into(),
                "--into".into(),
                "wip/d2_tx".into(),
                "-m".into(),
                "d2 trailing flag msg".into(),
            ],
        )
        .expect("AUD-077: tx -e with trailing --into and -m");
        assert_eq!(
            db.get_ref("main", "head").unwrap().unwrap().commit_hash,
            head_before,
            "AUD-077: tx -e --into wip/d2_tx must NOT modify main/head"
        );
        let draft_h = db
            .get_ref("main", "wip/d2_tx")
            .unwrap()
            .unwrap()
            .commit_hash;
        assert_eq!(
            db.get_commit(&draft_h).unwrap().message,
            "d2 trailing flag msg"
        );

        // AUD-078a: `cache clear --only` (missing arg) MUST error and NOT wipe caches!
        let stats_before = db.cache_stats().unwrap();
        assert!(stats_before.typecheck_facts.entries > 0);
        assert!(
            dispatch(&ctx, &["cache".into(), "clear".into(), "--only".into()]).is_err(),
            "AUD-078a: `cache clear --only` with missing category must error"
        );
        assert!(
            dispatch(
                &ctx,
                &[
                    "cache".into(),
                    "clear".into(),
                    "--only".into(),
                    "bogus".into()
                ]
            )
            .is_err(),
            "AUD-078a: `cache clear --only bogus` must reject unknown category"
        );
        assert_eq!(
            db.cache_stats().unwrap().typecheck_facts.entries,
            stats_before.typecheck_facts.entries,
            "AUD-078a: failed `cache clear --only` must NOT wipe existing caches"
        );

        // AUD-078c: flag-before-ref in `export` MUST export `align-32` (not `head`), and unknown flags MUST fail!
        let exp_path = home.join("align32.glam");
        dispatch(
            &ctx,
            &[
                "export".into(),
                "-o".into(),
                exp_path.to_string_lossy().into_owned(),
                "align-32".into(),
            ],
        )
        .expect("export -o <file> align-32");
        let exp_bytes = std::fs::read(&exp_path).unwrap();
        let home_imp = temp_dir("audit_d2_imp");
        let db_imp = GlamDb::open(&home_imp).unwrap();
        let imp_sum = db_imp
            .import_bundle(
                &exp_bytes,
                Some(("imp32", "head")),
                &ProofImportMode::VerifyEager,
            )
            .unwrap();
        assert_eq!(
            imp_sum.last_commit.as_ref(),
            Some(&c32),
            "AUD-078c: `export -o file align-32` must export align-32, not main/head"
        );
        assert!(
            dispatch(&ctx, &["check".into(), "--bogus-flag".into()]).is_err(),
            "AUD-078c: unknown flags must be rejected"
        );

        // AUD-078d: malformed `-u` inline S-expr MUST NOT be silently swallowed by `glam view`!
        let bad_u_ctx = CliContext {
            users: vec!["glam:((unterminated".into()],
            ..ctx.clone()
        };
        assert!(
            dispatch(&bad_u_ctx, &["view".into()]).is_err(),
            "AUD-078d: syntax error in -u specifier must surface cleanly"
        );

        // AUD-078b: `pull <url> <hash> --as pulled_hash/head` MUST bind local ref!
        let pull_srv_l = TcpListener::bind("127.0.0.1:0").unwrap();
        let pull_addr = pull_srv_l.local_addr().unwrap();
        let pull_srv_home = home.clone();
        let _pull_srv = thread::spawn(move || {
            for stream in pull_srv_l.incoming().flatten() {
                let h = pull_srv_home.clone();
                let _ = handle_connection(stream, &h, &[String::from("user")], false);
            }
        });
        let pull_dst_home = temp_dir("audit_d2_pull_hash");
        let pull_ctx = CliContext {
            home: pull_dst_home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };
        dispatch(
            &pull_ctx,
            &[
                "pull".into(),
                format!("http://{pull_addr}"),
                c16.to_uri_string(),
                "--as".into(),
                "pulled_hash/head".into(),
            ],
        )
        .expect("AUD-078b: pull by hash with --as");
        let pull_db = GlamDb::open(&pull_dst_home).unwrap();
        let bound = pull_db
            .get_ref("pulled_hash", "head")
            .unwrap()
            .expect("AUD-078b: `pull <url> <hash> --as pulled_hash/head` MUST create local ref");
        assert_eq!(bound.commit_hash, c16);

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&home_imp);
        let _ = std::fs::remove_dir_all(&pull_dst_home);
    }

    #[test]
    fn track6_http_router_and_parser_seeded_fuzzer() {
        let home = temp_dir("track6_http_fuzz");
        let db = GlamDb::open(&home).expect("open");
        db.init_defaults().expect("init");
        let default_user = vec!["user".to_string()];

        let mut seed = 0x4779_F00D_1234_9999u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let methods = ["GET", "HEAD", "POST", "DELETE", "OPTIONS", "", "TRACE"];
        let prefixes = [
            "/",
            "/p/",
            "/v1/refs/",
            "/v1/cas/",
            "/v1/bundle/",
            "/v1/projects",
            "/cache",
            "/../../etc/passwd",
        ];
        let alpha = b"abcdefghijklmnopqrstuvwxyz0123456789/.-_%\"'<>&\r\n ";

        for i in 0..500usize {
            let method = methods[(next() as usize) % methods.len()].to_string();
            let pfx = prefixes[(next() as usize) % prefixes.len()];
            let suffix_len = (next() as usize) % 64;
            let mut path = String::from(pfx);
            for _ in 0..suffix_len {
                path.push(alpha[(next() as usize) % alpha.len()] as char);
            }
            let t0 = std::time::Instant::now();
            let resp = handle_request(
                &db,
                &HttpRequest {
                    method,
                    path,
                    headers: BTreeMap::new(),
                },
                &default_user,
                false,
            );
            let mut buf = Vec::new();
            let _ = resp.write_to(&mut buf);
            assert!(
                t0.elapsed().as_millis() < 50,
                "Track 6.1 HTTP router fuzzer exceeded 50ms on case {i}"
            );
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r2_s5_wavefront_http_privacy_dos_shell_json_and_pull() {
        use glam_db::StorageBackend;
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let home = temp_dir("audit_r2_s5_cli");
        let db = GlamDb::open(&home).unwrap();
        let (c16, _) = seed_demo_projects(&db).unwrap();
        db.verify_commit_hoare(&c16, "main").unwrap();

        // Create custom user profile `alice/head` and special-char project `demo+1/head`!
        db.create_project("alice", None).unwrap();
        db.create_project("demo+1", None).unwrap();

        // ------------------------------------------------------------------
        // R2-S5-07: `-u alice/head` must hide `alice` everywhere (including `/cache`),
        // AND percent-encoded `/p/demo%2B1/head` must return 200 OK!
        // ------------------------------------------------------------------
        {
            let user_specs = vec!["alice/head".to_string()];
            let idx_resp = handle_request(
                &db,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/".into(),
                    headers: BTreeMap::new(),
                },
                &user_specs,
                false,
            );
            let idx_body = String::from_utf8_lossy(&idx_resp.body);
            assert!(
                !idx_body.contains("alice/"),
                "R2-S5-07a: `-u alice/head` must hide `alice` from `/`:\n{idx_body}"
            );
            let alice_resp = handle_request(
                &db,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/p/alice/head".into(),
                    headers: BTreeMap::new(),
                },
                &user_specs,
                false,
            );
            assert_eq!(
                alice_resp.status, 404,
                "R2-S5-07b: `-u alice/head` must return 404 on `/p/alice/head`"
            );
            let enc_resp = handle_request(
                &db,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/p/demo%2B1/head".into(),
                    headers: BTreeMap::new(),
                },
                &user_specs,
                false,
            );
            assert_eq!(
                enc_resp.status, 200,
                "R2-S5-07c: percent-encoded `/p/demo%2B1/head` must route to `demo+1/head` (200 OK)"
            );
            let cache_resp = handle_request(
                &db,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/cache".into(),
                    headers: BTreeMap::new(),
                },
                &user_specs,
                false,
            );
            let cache_body = String::from_utf8_lossy(&cache_resp.body);
            assert!(
                !cache_body.contains("<td>alice</td>"),
                "R2-S5-07d: `/cache` must hide `-u alice/head` project"
            );

            // R2-S5-13: `extract_json_str` ignores nested keys and decodes UTF-16 surrogates!
            assert_eq!(
                crate::http_client::extract_json_str(
                    r#"{"nested":{"commit":123},"commit":"blake3-256:abcd","emoji":"\uD83D\uDE00"}"#,
                    "commit"
                ),
                Some("blake3-256:abcd".into()),
                "R2-S5-13a: extract_json_str must ignore nested non-string keys"
            );
            assert_eq!(
                crate::http_client::extract_json_str(r#"{"emoji":"\uD83D\uDE00"}"#, "emoji"),
                Some("😀".into()),
                "R2-S5-13b: parse_json_string_at must decode UTF-16 surrogate pairs"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-08: HTTP duplicate headers > 64 -> 431; missing HTTP version -> 400!
        // ------------------------------------------------------------------
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv_home = home.clone();
            let _srv = thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let h = srv_home.clone();
                    let _ = handle_connection(stream, &h, &[String::from("user")], false);
                }
            });

            let send_raw = |raw: &str| -> String {
                let mut s = TcpStream::connect(addr).unwrap();
                s.write_all(raw.as_bytes()).unwrap();
                let _ = s.shutdown(std::net::Shutdown::Write);
                let mut out = String::new();
                let _ = s.read_to_string(&mut out);
                out
            };

            let mut dup_req = String::from("GET / HTTP/1.1\r\n");
            for _ in 0..70 {
                dup_req.push_str("X-Dup: a\r\n");
            }
            dup_req.push_str("\r\n");
            let r_dup = send_raw(&dup_req);
            assert!(
                r_dup.starts_with("HTTP/1.1 431"),
                "R2-S5-08a: 70 duplicate headers must return 431, got: {r_dup}"
            );

            let r_nover = send_raw("GET /\r\n\r\n");
            assert!(
                r_nover.starts_with("HTTP/1.1 400"),
                "R2-S5-08b: missing HTTP version must return 400, got: {r_nover}"
            );

            let r_unterm = send_raw("GET / HTTP/1.1\r\nHost: localhost\r\n");
            assert!(
                r_unterm.starts_with("HTTP/1.1 400"),
                "R2-S5-08c: EOF before blank line must return 400, got: {r_unterm}"
            );
        }

        // ------------------------------------------------------------------
        // R2-S5-05: `pull_cas_wavefront` must traverse children of local envelopes
        // AND re-verify local unverified witnesses under `VerifyEager`!
        // ------------------------------------------------------------------
        {
            let (bundle_no_proofs, _) = db.export_bundle("main", "head", &c16, false).unwrap();
            let dst_home = temp_dir("audit_r2_s5_wave");
            let dst_db = GlamDb::open(&dst_home).unwrap();
            dst_db
                .import_bundle(&bundle_no_proofs, None, &ProofImportMode::VerifyEager)
                .unwrap();

            // Attach a verified commit WITH witnesses on server side:
            let (root_spec, _) = db.resolve_cas_to_spec(&c16).unwrap();
            let (_, wits, _) = db.verify_spec_hoare(&root_spec, "main").unwrap();
            assert!(!wits.is_empty());
            let mut c_with_wits = db.get_commit(&c16).unwrap();
            c_with_wits.witnesses = wits.clone();
            let c_wit_h = db.put_commit(&c_with_wits).unwrap();
            // Import `c_wit_h` WITHOUT its witness envelopes into `dst_db`!
            let (b_no_wits, _) = db.export_bundle("main", "head", &c_wit_h, false).unwrap();
            dst_db
                .import_bundle(&b_no_wits, None, &ProofImportMode::VerifyEager)
                .unwrap();
            assert!(
                !dst_db.backend().has_envelope(&wits[0]).unwrap(),
                "sanity: witness absent locally before wavefront pull"
            );

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv_home = home.clone();
            let _srv = thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let h = srv_home.clone();
                    let _ = handle_connection(stream, &h, &[String::from("user")], false);
                }
            });

            let sum = pull_cas_wavefront(
                &dst_db,
                &format!("http://{addr}"),
                &c_wit_h,
                "main",
                &ProofImportMode::VerifyEager,
            )
            .expect("R2-S5-05a: wavefront pull must succeed");
            assert!(
                sum.fetched_envelopes > 0 && dst_db.backend().has_envelope(&wits[0]).unwrap(),
                "R2-S5-05a: wavefront pull must traverse env.refs of local commit and fetch missing witnesses: {sum:?}"
            );

            // R2-S5-05b: Pulling a forged witness via `--lazy-proofs`, then re-pulling in
            // default `VerifyEager` mode MUST reject the forged local witness!
            let forged_vc = glam_verify::VerificationCondition::new(
                "forged_r2_s5",
                vec![],
                glam_verify::Pred::eq(
                    glam_verify::SymExpr::Const(1),
                    glam_verify::SymExpr::Const(2),
                ),
            );
            let forged_wit_env = glam_db::pack_witness_envelope(
                &glam_db::WitnessPayload {
                    claimed_goal: forged_vc.goal_hash(),
                    backend: "forged".into(),
                    witness_trace: "bogus".into(),
                    vc: forged_vc,
                },
                glam_hash::HashAlg::Blake3_256,
            );
            let forged_wit_h = db.backend().put_envelope(&forged_wit_env).unwrap();
            let mut c_forged = db.get_commit(&c16).unwrap();
            c_forged.witnesses = vec![forged_wit_h];
            let c_forged_h = db.put_commit(&c_forged).unwrap();
            pull_cas_wavefront(
                &dst_db,
                &format!("http://{addr}"),
                &c_forged_h,
                "main",
                &ProofImportMode::Lazy,
            )
            .expect("lazy pull stores UnverifiedCandidate");
            assert!(
                pull_cas_wavefront(
                    &dst_db,
                    &format!("http://{addr}"),
                    &c_forged_h,
                    "main",
                    &ProofImportMode::VerifyEager,
                )
                .is_err(),
                "R2-S5-05b: VerifyEager re-pull over prior --lazy-proofs forged witness MUST fail!"
            );

            let _ = std::fs::remove_dir_all(&dst_home);
        }

        // ------------------------------------------------------------------
        // R2-S5-Low17: Conflicting flags & missing values must return Err!
        // ------------------------------------------------------------------
        {
            let ctx = CliContext {
                home: home.clone(),
                projects: vec!["main".into()],
                users: vec!["user".into()],
                pure: false,
                macro_stack: Vec::new(),
            };
            assert!(
                dispatch(
                    &ctx,
                    &[
                        "cache".into(),
                        "clear".into(),
                        "--only".into(),
                        "proofs".into(),
                        "--keep-proofs".into(),
                    ]
                )
                .is_err(),
                "R2-S5-Low17a: conflicting --only proofs --keep-proofs must error"
            );
            assert!(
                dispatch(
                    &ctx,
                    &["draft".into(), "open".into(), "d1".into(), "--from".into()]
                )
                .is_err(),
                "R2-S5-Low17b: missing --from value must error"
            );
            assert!(
                dispatch(&ctx, &["init".into(), "bogus_extra".into()]).is_err(),
                "R2-S5-Low17c: extra arg to `init` must error"
            );
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r3_s5_json_error_and_pull_commit_validation() {
        use glam_db::StorageBackend;
        use glam_hash::{CasEnvelope, HashAlg, NodeKind};

        let home = temp_dir("audit_r3_s5_cli");
        let db = GlamDb::open(&home).unwrap();
        let _ = seed_demo_projects(&db).unwrap();

        // ------------------------------------------------------------------
        // R3-S5-05: `cmd_check --json` and `cmd_eval --json` failure paths MUST
        //           call `mark_json_emitted()` so main.rs does NOT emit duplicate JSON!
        // ------------------------------------------------------------------
        {
            let bad_ctx = CliContext {
                home: home.clone(),
                projects: vec!["glam:(:introduce bad : :U64 = :true)".into()],
                users: vec!["user".into()],
                pure: true,
                macro_stack: Vec::new(),
            };
            let _ = commands::take_json_emitted();
            assert!(dispatch(&bad_ctx, &["check".into(), "--json".into()]).is_err());
            assert!(
                commands::take_json_emitted(),
                "R3-S5-05a: cmd_check --json failure must mark_json_emitted() to prevent duplicate JSON"
            );

            let ok_ctx = CliContext {
                home: home.clone(),
                projects: vec!["main".into()],
                users: vec!["user".into()],
                pure: true,
                macro_stack: Vec::new(),
            };
            let _ = commands::take_json_emitted();
            assert!(
                dispatch(
                    &ok_ctx,
                    &["eval".into(), "nonexistent_slot".into(), "--json".into()]
                )
                .is_err()
            );
            assert!(
                commands::take_json_emitted(),
                "R3-S5-05b: cmd_eval --json failure must mark_json_emitted() to prevent duplicate JSON"
            );
        }

        // ------------------------------------------------------------------
        // R3-S5-06: `pull_cas_wavefront` MUST reject corrupt `NodeKind::Commit`
        //           envelopes in Phase 1 BEFORE writing anything to `durable.sqlite`!
        // ------------------------------------------------------------------
        {
            let corrupt_commit = CasEnvelope::new(
                NodeKind::Commit,
                HashAlg::Blake3_256,
                vec![],
                b"corrupt".to_vec(),
            );
            let corrupt_h = db.backend().put_envelope(&corrupt_commit).unwrap();

            let srv_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let srv_addr = srv_l.local_addr().unwrap();
            let srv_home = home.clone();
            let _srv = thread::spawn(move || {
                for stream in srv_l.incoming().flatten() {
                    let h = srv_home.clone();
                    let _ = handle_connection(stream, &h, &[String::from("user")], false);
                }
            });

            let dst_home = temp_dir("audit_r3_s5_pull");
            let dst_db = GlamDb::open(&dst_home).unwrap();
            let res = pull_cas_wavefront(
                &dst_db,
                &format!("http://{srv_addr}"),
                &corrupt_h,
                "evil",
                &ProofImportMode::VerifyEager,
            );
            assert!(
                res.is_err(),
                "R3-S5-06: pull_cas_wavefront must reject corrupt Commit envelope in Phase 1"
            );
            assert!(
                !dst_db.backend().has_envelope(&corrupt_h).unwrap(),
                "R3-S5-06: corrupt Commit envelope must NOT be persisted in durable.sqlite"
            );
            let _ = std::fs::remove_dir_all(&dst_home);
        }

        // ------------------------------------------------------------------
        // R3-S5-Low5: `extract_user_project_prefix` must reject `file://` and `../`!
        // ------------------------------------------------------------------
        assert_eq!(layers::extract_user_project_prefix("file:///tmp/x"), None);
        assert_eq!(layers::extract_user_project_prefix("../user/head"), None);

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r4_s5_cli_percent_decode_and_readonly_parents() {
        let home = temp_dir("audit_r4_s5_cli");
        let db = GlamDb::open(&home).unwrap();
        let _ = seed_demo_projects(&db).unwrap();
        db.create_project("demo+1", None).unwrap();

        // ------------------------------------------------------------------
        // R4-S5-08a: Remote `/v1/refs/demo%2B1/head` URL must NOT double-encode `%2B`!
        // ------------------------------------------------------------------
        {
            let srv_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let srv_addr = srv_l.local_addr().unwrap();
            let srv_home = home.clone();
            let _srv = thread::spawn(move || {
                for stream in srv_l.incoming().flatten() {
                    let h = srv_home.clone();
                    let _ = handle_connection(stream, &h, &[String::from("user")], false);
                }
            });

            let dst_home = temp_dir("audit_r4_s5_cli_dst");
            let dst_db = GlamDb::open(&dst_home).unwrap();
            let url = format!("http://{srv_addr}/v1/refs/demo%2B1/head");
            let res = layers::resolve_cli_layers(&dst_db, &[url], None);
            assert!(
                res.is_ok(),
                "R4-S5-08a: percent-encoded /v1/refs/demo%2B1/head must decode before fetch_remote_ref: {res:?}"
            );
            let _ = std::fs::remove_dir_all(&dst_home);
        }

        // ------------------------------------------------------------------
        // R4-S5-08b: `resolve_user_config_readonly` must hydrate static parents
        //            referenced in inline `-u` delta (`:inherit @blake3-256:...`)!
        // ------------------------------------------------------------------
        {
            let user_ref = db.get_ref("user", "head").unwrap().unwrap();
            let (user_spec_cas, _) = db.resolve_cas_to_spec(&user_ref.commit_hash).unwrap();
            let inline_u = format!(
                "glam:(:tx (:add-parent @{user_spec_cas}) (:override conf.view.theme = \"light\"))"
            );
            let resolved = layers::resolve_user_config_readonly(&db, &[inline_u], false);
            assert!(
                resolved.is_ok() && resolved.as_ref().unwrap().is_some(),
                "R4-S5-08b: resolve_user_config_readonly must hydrate static parents from delta.add_parents: {resolved:?}"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-08c: `cmd_shell` must preserve `../` paths AND route explicit
        //            `<ref>` arguments on non-`head` shell refs to `cur_proj`!
        // ------------------------------------------------------------------
        {
            assert_eq!(
                commands::parse_shell_initial_target("../my_layer.glam"),
                ("../my_layer.glam".into(), "head".into()),
                "R4-S5-08c: parse_shell_initial_target must not split ../ paths"
            );
            assert_eq!(
                commands::parse_shell_initial_target("../my_layer"),
                ("../my_layer".into(), "head".into()),
                "R4-S5-08c: parse_shell_initial_target must not split ../ without .glam"
            );
            assert_eq!(
                commands::shell_target_spec(&db, "main", "wip/a", &["check".into()]),
                "main/wip/a",
                "R4-S5-08c: `check` without explicit ref uses active cur_proj/cur_ref"
            );
            assert_eq!(
                commands::shell_target_spec(&db, "main", "wip/a", &["check".into(), "head".into()]),
                "main",
                "R4-S5-08c: `check head` routes to cur_proj so `head` is resolved as ref"
            );
            assert_eq!(
                commands::shell_target_spec(&db, "main", "wip/a", &["view".into(), "head".into()]),
                "main",
                "R4-S5-08c: `view head` routes to cur_proj"
            );
            assert_eq!(
                commands::shell_target_spec(
                    &db,
                    "main",
                    "wip/a",
                    &["view".into(), "abi.stack_align".into()]
                ),
                "main/wip/a",
                "R4-S5-08c: `view <slot>` keeps active cur_proj/cur_ref"
            );
            assert_eq!(
                commands::shell_target_spec(
                    &db,
                    "main",
                    "wip/a",
                    &["eval".into(), "head".into(), "abi.stack_align".into()]
                ),
                "main",
                "R4-S5-08c: `eval head <slot>` routes to cur_proj"
            );
        }

        // ------------------------------------------------------------------
        // R4-S5-05: `pull_cas_wavefront_with_limit` MUST abort immediately after
        //           the 8-worker chunk that exceeds `max_pull_bytes` instead of
        //           fetching all remaining chunks of the BFS wave!
        // ------------------------------------------------------------------
        {
            use glam_db::StorageBackend;
            use glam_hash::{CasEnvelope, HashAlg, NodeKind};
            use std::sync::Arc;
            use std::sync::atomic::{AtomicUsize, Ordering};

            let src_home = temp_dir("audit_r4_s5_pull_src");
            let src_db = GlamDb::open(&src_home).unwrap();
            let mut child_hashes = Vec::new();
            for i in 0u8..24 {
                let mut payload = vec![i; 4096];
                payload[0] = i;
                let env =
                    CasEnvelope::new(NodeKind::Artifact, HashAlg::Blake3_256, vec![], payload);
                child_hashes.push(src_db.backend().put_envelope(&env).unwrap());
            }
            let root_env = CasEnvelope::new(
                NodeKind::Artifact,
                HashAlg::Blake3_256,
                child_hashes,
                b"wave-root".to_vec(),
            );
            let root_h = src_db.backend().put_envelope(&root_env).unwrap();

            let req_count = Arc::new(AtomicUsize::new(0));
            let srv_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let srv_addr = srv_l.local_addr().unwrap();
            let srv_home = src_home.clone();
            let rc_clone = Arc::clone(&req_count);
            let _srv = thread::spawn(move || {
                for stream in srv_l.incoming().flatten() {
                    rc_clone.fetch_add(1, Ordering::Relaxed);
                    let h = srv_home.clone();
                    let _ = handle_connection(stream, &h, &[String::from("user")], false);
                }
            });

            let dst_home = temp_dir("audit_r4_s5_pull_dst");
            let dst_db = GlamDb::open(&dst_home).unwrap();
            // Root (~825 B) + 1 chunk of 8 children (32 KiB) > 20 KiB cap -> MUST abort after chunk 1!
            let res = http_client::pull_cas_wavefront_with_limit(
                &dst_db,
                &format!("http://{srv_addr}"),
                &root_h,
                "huge",
                &ProofImportMode::VerifyEager,
                20_000,
            );
            assert!(
                res.is_err() && res.as_ref().unwrap_err().contains("cumulative safety cap"),
                "R4-S5-05: pull exceeding max_pull_bytes must fail with safety cap error: {res:?}"
            );
            let served = req_count.load(Ordering::Relaxed);
            assert!(
                served <= 9,
                "R4-S5-05: pull must abort right after chunk 1 (<= 9 HTTP GETs: 1 root + 8 children), NOT fetch all 25; served={served}"
            );
            assert!(
                !dst_db.backend().has_envelope(&root_h).unwrap(),
                "R4-S5-05: aborted pull must not persist any envelopes"
            );

            let _ = std::fs::remove_dir_all(&src_home);
            let _ = std::fs::remove_dir_all(&dst_home);
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r5_s5_shell_flags_http_deadline_and_pull_root_spec() {
        let home = temp_dir("audit_r5_s5_cli");
        let db = GlamDb::open(&home).unwrap();
        let _ = seed_demo_projects(&db).unwrap();

        // ------------------------------------------------------------------
        // R5-S5-05 (Medium): `shell_target_spec` MUST recognize `--out`, `-t`,
        // and `-e` as value-taking flags so `main/align-32` is NOT downgraded to `main`!
        // ------------------------------------------------------------------
        {
            for cmd in [
                vec!["extract".into(), "--out".into(), "/tmp/out32".into()],
                vec!["export".into(), "--out".into(), "/tmp/b32.glam".into()],
                vec![
                    "extract".into(),
                    "-t".into(),
                    "asm.result".into(),
                    "-o".into(),
                    "/tmp/out32".into(),
                ],
                vec![
                    "extract".into(),
                    "-e".into(),
                    "bin/rv64_probe.bin".into(),
                    "-o".into(),
                    "/tmp/out32".into(),
                ],
            ] {
                assert_eq!(
                    commands::shell_target_spec(&db, "main", "align-32", &cmd),
                    "main/align-32",
                    "R5-S5-05: {cmd:?} on main/align-32 must NOT route to main/head"
                );
            }
        }

        // ------------------------------------------------------------------
        // R5-S5-L4: `cmd_pull` MUST reject a remote `/v1/refs/` JSON whose
        // advertised `root_spec` does not match the pulled Commit's `root_spec`!
        // ------------------------------------------------------------------
        {
            use glam_db::StorageBackend;
            use std::io::{Read, Write};
            let src_home = temp_dir("audit_r5_s5_pull_mismatch_src");
            let src_db = GlamDb::open(&src_home).unwrap();
            let _ = seed_demo_projects(&src_db).unwrap();
            let head_h = src_db.get_ref("main", "head").unwrap().unwrap().commit_hash;
            let fake_root_spec =
                glam_hash::ContentHash::blake3(glam_hash::Digest::from_bytes([0x99u8; 32]));

            let srv_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let srv_addr = srv_l.local_addr().unwrap();
            let srv_home = src_home.clone();
            let head_clone = head_h.clone();
            let fake_clone = fake_root_spec.clone();
            let _srv = thread::spawn(move || {
                for mut stream in srv_l.incoming().flatten() {
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.starts_with("GET /v1/refs/main/head ") {
                        let body = format!(
                            "{{\"project\":\"main\",\"ref\":\"head\",\"commit\":\"{head_clone}\",\"root_spec\":\"{fake_clone}\"}}"
                        );
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                    } else if let Some(rest) = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|p| p.strip_prefix("/v1/cas/"))
                    {
                        let alg_hex = rest.replace('/', ":");
                        if let Ok(ch) = glam_hash::ContentHash::parse(&alg_hex)
                            && let Ok(sdb) = GlamDb::open(&srv_home)
                            && let Ok(Some(env)) = sdb.backend().get_envelope(&ch)
                        {
                            let wire = env.encode_wire();
                            let _ = write!(
                                stream,
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                wire.len()
                            );
                            let _ = stream.write_all(&wire);
                            continue;
                        }
                        let _ = write!(
                            stream,
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
                        );
                    }
                }
            });

            let dst_home = temp_dir("audit_r5_s5_pull_mismatch_dst");
            let ctx = CliContext {
                home: dst_home.clone(),
                projects: vec!["main".into()],
                users: vec![],
                pure: true,
                macro_stack: vec![],
            };
            let res = commands::dispatch(
                &ctx,
                &[
                    "pull".into(),
                    format!("http://{srv_addr}"),
                    "main/head".into(),
                ],
            );
            assert!(
                res.is_err(),
                "R5-S5-L4: pull with mismatched remote JSON root_spec vs commit.root_spec must fail: {res:?}"
            );
            let _ = std::fs::remove_dir_all(&src_home);
            let _ = std::fs::remove_dir_all(&dst_home);
        }

        // ------------------------------------------------------------------
        // R5-S5-07 (Medium): `http_get_with_timeout` MUST enforce total `Instant`
        // deadline against a slow-drip server sending 1 byte every 40ms!
        // ------------------------------------------------------------------
        {
            use std::io::Write;
            use std::time::Duration;
            let drip_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let drip_addr = drip_l.local_addr().unwrap();
            let _drip = thread::spawn(move || {
                if let Ok((mut stream, _)) = drip_l.accept() {
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10000\r\n\r\n");
                    for _ in 0..40 {
                        if stream.write_all(b"x").is_err() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(40));
                    }
                }
            });
            let t0 = std::time::Instant::now();
            let res = http_client::http_get_with_timeout(
                &format!("http://{drip_addr}"),
                "/slow",
                &[],
                Duration::from_secs(5),
                Duration::from_millis(250),
            );
            assert!(
                res.is_err(),
                "R5-S5-07: slow-drip response must abort at total deadline: {res:?}"
            );
            assert!(
                t0.elapsed() < Duration::from_secs(2),
                "R5-S5-07: slow-drip abort took {:?}, expected ~250ms",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R5-S5-L2: `apply_shell_cd` handles `../abi`, `a/b/../c`, and dotted paths!
        // ------------------------------------------------------------------
        {
            let mut cwd = vec!["foo".to_string(), "bar".to_string()];
            commands::apply_shell_cd(&mut cwd, "../abi");
            assert_eq!(cwd, vec!["foo", "abi"], "R5-S5-L2: cd ../abi");
            commands::apply_shell_cd(&mut cwd, "/a/b/../c.d");
            assert_eq!(cwd, vec!["a", "c", "d"], "R5-S5-L2: cd /a/b/../c.d");
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r6_s5_http_pull_closure_and_shell_trust_flag() {
        use std::io::Write;
        use std::net::TcpListener;
        use std::thread;

        let home = temp_dir("audit_r6_s5_cli");
        let db = GlamDb::open(&home).expect("open");

        // ------------------------------------------------------------------
        // R6-S5-L1: `shell_target_spec` MUST treat `--trust-proofs` as a boolean
        //           flag (NOT consuming the positional `<ref>` that follows it)!
        // ------------------------------------------------------------------
        {
            let tokens: Vec<String> = vec!["verify".into(), "--trust-proofs".into(), "v1".into()];
            let target = commands::shell_target_spec(&db, "main", "draft_a", &tokens);
            assert_eq!(
                target, "main",
                "R6-S5-L1: --trust-proofs is boolean so positional ref `v1` routes to `main`, not `main/draft_a`"
            );
        }

        // ------------------------------------------------------------------
        // R6-S5-03: HTTP pull MUST verify transitive `NodeKind::Spec` closure AND
        //           `expected_commit_root_spec` in Phase 1 BEFORE persisting ANY
        //           envelopes into `durable.sqlite`!
        // ------------------------------------------------------------------
        {
            // Build a poisoned Commit whose `root_spec` is a `NodeKind::Witness` (not `Spec`)!
            let bogus_spec = glam_hash::CasEnvelope {
                hash_alg: glam_hash::HashAlg::Blake3_256,
                kind: glam_hash::NodeKind::Witness,
                refs: vec![],
                body: b"not-a-spec".to_vec(),
            };
            let bogus_h = bogus_spec.content_hash();
            let bad_commit_h = db
                .put_commit(&glam_db::CommitNode {
                    parents: vec![],
                    root_spec: bogus_h.clone(),
                    delta: None,
                    read_set: glam_db::FootprintSummary::default(),
                    write_set: vec![],
                    witnesses: vec![],
                    change_id: None,
                    author: "evil".into(),
                    message: "poisoned root_spec".into(),
                    timestamp_s: 0,
                })
                .expect("put bad commit");
            let bad_commit_env = db.get_envelope(&bad_commit_h).unwrap().unwrap();
            let bad_commit_bytes = bad_commit_env.encode_wire();
            let bogus_bytes = bogus_spec.encode_wire();

            let srv = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = srv.local_addr().unwrap();
            let c_hex = bad_commit_h.to_hex();
            let b_hex = bogus_h.to_hex();
            let _t = thread::spawn(move || {
                for _ in 0..4 {
                    let Ok((mut stream, _)) = srv.accept() else {
                        break;
                    };
                    let mut buf = [0u8; 2048];
                    let n = std::io::Read::read(&mut stream, &mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.contains(&c_hex) {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                            bad_commit_bytes.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&bad_commit_bytes);
                    } else if req.contains(&b_hex) {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                            bogus_bytes.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&bogus_bytes);
                    } else {
                        let _ = stream
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                    }
                }
            });

            let dst_home = temp_dir("audit_r6_s5_pull_dst");
            let dst_db = GlamDb::open(&dst_home).expect("open dst");
            let res = http_client::pull_cas_wavefront(
                &dst_db,
                &format!("http://{addr}"),
                &bad_commit_h,
                "evil",
                &glam_db::ProofImportMode::Lazy,
            );
            assert!(
                res.is_err(),
                "R6-S5-03: HTTP pull of Commit with non-Spec root_spec must fail in Phase 1: {res:?}"
            );
            assert!(
                dst_db.get_envelope(&bad_commit_h).unwrap().is_none()
                    && dst_db.get_envelope(&bogus_h).unwrap().is_none(),
                "R6-S5-03: failed HTTP pull must persist ZERO poisoned envelopes into durable.sqlite!"
            );
            let _ = std::fs::remove_dir_all(&dst_home);
        }

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn cli_verify_export_lean_writes_complete_package_and_rejects_bad_flags() {
        let home = temp_dir("verify_export_lean_home");
        let out16 = temp_dir("verify_export_lean_16");
        let out32 = temp_dir("verify_export_lean_32");
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };

        dispatch(&ctx, &["seed-demo".into()]).expect("seed-demo");
        dispatch(
            &ctx,
            &[
                "verify".into(),
                "--export-lean".into(),
                out16.to_string_lossy().into_owned(),
            ],
        )
        .expect("verify --export-lean main/head");
        dispatch(
            &ctx,
            &[
                "verify".into(),
                "align-32".into(),
                "--export-lean".into(),
                out32.to_string_lossy().into_owned(),
                "--json".into(),
            ],
        )
        .expect("verify align-32 --export-lean --json");

        for dir in [&out16, &out32] {
            let tc = std::fs::read_to_string(dir.join("lean-toolchain")).expect("lean-toolchain");
            assert_eq!(tc.trim(), "leanprover/lean4:v4.37.1");
            let vcs = std::fs::read_to_string(dir.join("HoareVCs.lean")).expect("HoareVCs.lean");
            assert!(vcs.contains("import Std.Tactic.BVDecide"));
            assert!(vcs.contains("#print axioms GlamHoareExport."));
            assert!(!vcs.contains("sorry"));
            let obj =
                std::fs::read_to_string(dir.join("ObjectTerms.lean")).expect("ObjectTerms.lean");
            assert!(obj.contains("namespace GlamObjectExport"));
            assert!(!obj.contains("sorry"));
            let readme = std::fs::read_to_string(dir.join("README.md")).expect("README.md");
            assert!(readme.contains("lean HoareVCs.lean"));
        }

        // Flag validation: missing arg, flag-as-dir, duplicate flag all fail cleanly.
        assert!(dispatch(&ctx, &["verify".into(), "--export-lean".into()]).is_err());
        assert!(
            dispatch(
                &ctx,
                &["verify".into(), "--export-lean".into(), "--json".into()]
            )
            .is_err()
        );
        assert!(
            dispatch(
                &ctx,
                &[
                    "verify".into(),
                    "--export-lean".into(),
                    out16.to_string_lossy().into_owned(),
                    "--export-lean".into(),
                    out32.to_string_lossy().into_owned(),
                ]
            )
            .is_err()
        );

        // `glam shell` routes `verify align-32 --export-lean <dir>` cleanly without double-composing!
        let db = GlamDb::open(&home).unwrap();
        let proj_spec = crate::commands::shell_target_spec(
            &db,
            "main",
            "align-32",
            &[
                "verify".into(),
                "head".into(),
                "--export-lean".into(),
                "/tmp/x".into(),
            ],
        );
        assert_eq!(proj_spec, "main");

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&out16);
        let _ = std::fs::remove_dir_all(&out32);
    }

    #[cfg(unix)]
    #[test]
    fn audit_r15_s5_verify_export_lean_symlink_guards() {
        let home = temp_dir("r15_s5_02_home");
        let work = temp_dir("r15_s5_02_work");
        let victim_dir = work.join("victim_dir");
        let victim_file = work.join("victim_file.txt");
        std::fs::create_dir_all(&victim_dir).unwrap();
        std::fs::write(&victim_file, "ORIGINAL_CONTENT").unwrap();

        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };
        dispatch(&ctx, &["seed-demo".into()]).expect("seed-demo");

        // 1. Symlink `<dir>` (with and without trailing slash) must be rejected.
        let sym_dir = work.join("sym_lean_dir");
        std::os::unix::fs::symlink(&victim_dir, &sym_dir).unwrap();
        for suffix in ["", "/", "/."] {
            let arg = format!("{}{}", sym_dir.display(), suffix);
            let res = dispatch(
                &ctx,
                &["verify".into(), "--export-lean".into(), arg.clone()],
            );
            assert!(
                res.is_err(),
                "R15-S5-02: --export-lean must reject symlink dir '{arg}'"
            );
        }
        assert!(
            std::fs::read_dir(&victim_dir).unwrap().next().is_none(),
            "R15-S5-02: victim_dir must remain empty"
        );

        // 2. Real dir containing a symlinked output file (`HoareVCs.lean`) must be rejected
        //    without overwriting the target file or leaving partial siblings.
        let poisoned_dir = work.join("poisoned_dir");
        std::fs::create_dir_all(&poisoned_dir).unwrap();
        std::os::unix::fs::symlink(&victim_file, poisoned_dir.join("HoareVCs.lean")).unwrap();
        let res = dispatch(
            &ctx,
            &[
                "verify".into(),
                "--export-lean".into(),
                poisoned_dir.to_string_lossy().into_owned(),
            ],
        );
        assert!(
            res.is_err(),
            "R15-S5-02: --export-lean must reject symlinked destination file"
        );
        assert_eq!(
            std::fs::read_to_string(&victim_file).unwrap(),
            "ORIGINAL_CONTENT",
            "R15-S5-02: victim_file must not be overwritten"
        );
        assert!(
            !poisoned_dir.join("lean-toolchain").exists(),
            "R15-S5-02: preflight symlink check must fail before writing sibling files"
        );

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn audit_h1_h2_h4_cli_regressions() {
        let home = temp_dir("audit_h1_h2_h4_cli");
        let db = GlamDb::open(&home).expect("open db");
        seed_demo_projects(&db).expect("seed demo");
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };

        // 1. H1: single-source `CliCommand` registry + help text completeness + `shell_target_spec`.
        let help = crate::commands::format_help_text();
        for &cmd in crate::commands::CliCommand::ALL {
            assert_eq!(
                crate::commands::CliCommand::from_name(cmd.name()),
                Some(cmd),
                "command {} must round-trip via CliCommand::from_name",
                cmd.name()
            );
            assert!(
                help.contains(cmd.help_line()),
                "help output must include line for {}",
                cmd.name()
            );
        }
        for flag in [
            "--force",
            "--entry",
            "--only",
            "--as",
            "--lazy-proofs",
            "--trust-proofs",
            "-m <msg>",
            "--author",
        ] {
            assert!(
                help.contains(flag),
                "help text missing documented flag {flag}"
            );
        }
        for tokens in [
            vec!["seed-demo".into()],
            vec!["shell".into()],
            vec!["query".into(), "search".into(), "align".into()],
            vec![
                "extract".into(),
                "head".into(),
                "--entry".into(),
                "out.bin".into(),
            ],
        ] {
            assert_eq!(
                crate::commands::shell_target_spec(&db, "main", "align-32", &tokens),
                "main",
                "shell_target_spec({tokens:?}) should route to cur_proj"
            );
        }

        // 2. H4 / R3-S5-L5: `resolve_user_config_readonly` rejects remote HTTP(S) layers cleanly
        //    without network calls or mutating `durable.sqlite`.
        let before_nodes = db.cache_stats().unwrap().durable_nodes.entries;
        for url in [
            "http://127.0.0.1:1/v1/refs/user/head",
            "https://example.invalid/v1/cas/blake3-256/00",
        ] {
            let err = crate::layers::resolve_user_config_readonly(&db, &[url.into()], false)
                .expect_err("read-only user config must reject remote HTTP(S) URLs");
            assert!(
                err.contains("read-only"),
                "unexpected error for remote read-only layer '{url}': {err}"
            );
        }
        let after_nodes = db.cache_stats().unwrap().durable_nodes.entries;
        assert_eq!(before_nodes, after_nodes);

        // 3. H4 / R3-S5-L6: reject silent trailing extra positional args across all subcommands.
        let bad_invocations: &[&[&str]] = &[
            &["project", "list", "extra"],
            &["project", "refs", "main", "extra"],
            &["project", "refs", "--bogus"],
            &["draft", "list", "extra"],
            &["draft", "drop", "wip/a", "extra"],
            &["draft", "drop", "--bogus"],
            &["remote", "add", "r1", "http://127.0.0.1:1", "extra"],
            &["remote", "list", "extra"],
            &["remote", "status", "extra"],
            &["cache", "stats", "extra"],
            &["view", "head", "abi.stack_align", "extra"],
            &["query", "spec-hash", "head", "extra"],
            &["query", "slots", "head", "extra"],
            &["query", "mro", "head", "extra"],
            &["query", "footprint", "abi.stack_align", "head", "extra"],
            &["query", "blast", "abi.stack_align", "head", "extra"],
            &["query", "autopar", "abi.stack_align", "head", "extra"],
            &["query", "search", "align", "extra"],
            &["diff", "head", "align-32", "extra"],
        ];
        for argv in bad_invocations {
            let owned: Vec<String> = argv.iter().map(|s| (*s).to_string()).collect();
            assert!(
                dispatch(&ctx, &owned).is_err(),
                "R3-S5-L6: command {argv:?} must reject extra/unknown arguments"
            );
        }

        // Composite `-p` view also rejects > 1 positional arg cleanly.
        let comp_ctx = CliContext {
            home: home.clone(),
            projects: vec![
                "main".into(),
                "glam:(:override abi.stack_align = 32)".into(),
            ],
            users: vec!["user".into()],
            pure: true,
            macro_stack: Vec::new(),
        };
        assert!(
            dispatch(
                &comp_ctx,
                &["view".into(), "abi.stack_align".into(), "extra".into()]
            )
            .is_err(),
            "R3-S5-L6: composite view must reject second positional arg"
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[cfg(unix)]
    #[test]
    fn audit_r16_d_cli_export_symlink_refusal() {
        let home = temp_dir("audit_r16_d_export_sym");
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };
        dispatch(&ctx, &["init".into()]).unwrap();

        let victim_file = home.join("victim.txt");
        std::fs::write(&victim_file, b"DO_NOT_TOUCH").unwrap();
        let sym_file = home.join("export_sym.glam");
        std::os::unix::fs::symlink(&victim_file, &sym_file).unwrap();

        let err1 = dispatch(
            &ctx,
            &[
                "export".into(),
                "-o".into(),
                sym_file.to_string_lossy().into_owned(),
            ],
        )
        .expect_err("R16-D: glam export -o <symlink> must refuse to overwrite symlink");
        assert!(
            err1.contains("symlink"),
            "unexpected error for export -o symlink: {err1}"
        );
        assert_eq!(std::fs::read(&victim_file).unwrap(), b"DO_NOT_TOUCH");

        let victim_dir = home.join("victim_dir");
        std::fs::create_dir_all(&victim_dir).unwrap();
        let sym_dir = home.join("sym_dir");
        std::os::unix::fs::symlink(&victim_dir, &sym_dir).unwrap();
        let through_sym = sym_dir.join("out.glam");
        let err2 = dispatch(
            &ctx,
            &[
                "export".into(),
                "-o".into(),
                through_sym.to_string_lossy().into_owned(),
            ],
        )
        .expect_err(
            "R16-D: glam export -o <symlink_dir>/out.glam must refuse to traverse symlinked dir",
        );
        assert!(
            err2.contains("symlink"),
            "unexpected error for export through symlink dir: {err2}"
        );
        assert!(std::fs::read_dir(&victim_dir).unwrap().next().is_none());

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r3v_s5_03_cmd_init_validates_project_and_user_names() {
        let home = std::env::temp_dir().join(format!(
            "glam_r3v_s5_03_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&home);

        for (bad_p, bad_u) in [("..", "user"), ("bad space", "user"), ("main", "..")] {
            let ctx = CliContext {
                home: home.clone(),
                projects: vec![bad_p.into()],
                users: vec![bad_u.into()],
                pure: false,
                macro_stack: Vec::new(),
            };
            let err = dispatch(&ctx, &["init".into()])
                .expect_err("R3V-S5-03: cmd_init must reject invalid ref project/user names");
            assert!(
                err.to_lowercase().contains("invalid")
                    || err.contains("name")
                    || err.contains("ref"),
                "R3V-S5-03: unexpected error for ({bad_p}, {bad_u}): {err}"
            );
        }

        // Negative control: valid project & user names succeed cleanly.
        let ok_ctx = CliContext {
            home: home.clone(),
            projects: vec!["valid_proj".into()],
            users: vec!["valid_user".into()],
            pure: false,
            macro_stack: Vec::new(),
        };
        dispatch(&ok_ctx, &["init".into()]).expect("R3V-S5-03 negative control: valid init");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn audit_r3h_ha_02_cli_view_src_slot_and_root_dot() {
        let home = temp_dir("r3h_ha_02_cli");
        let ctx = CliContext {
            home: home.clone(),
            projects: vec!["main".into()],
            users: vec!["user".into()],
            pure: true,
            macro_stack: Vec::new(),
        };
        dispatch(&ctx, &["init".into()]).expect("init");
        let tx_file = home.join("root_and_opt.glam");
        std::fs::write(
            &tx_file,
            r#"(:tx
              (:data Opt () (None) (Some ($x : :U64)))
              (:introduce mk : Opt = (:ctor Opt.Some 10))
              (:introduce f : (:pi (($o : Opt)) :U64) =
                (:lam (($o : Opt))
                  (:match $o Opt :U64
                    (:arm None () 0)
                    (:arm Some ($x) $x))))
              (:data ATag () (X) (Y))
              (:data ZTag () (A) (B))
              (:introduce rec_val : (:Record (x :U64)) = (:record (x 7)))
              (:introduce z_val : ZTag = (:ctor ZTag.A))
              (:abstract abs_proj : (:Eq :U64 (:proj rec_val x) 7))
              (:abstract abs_match :
                (:Eq :U64 (:match z_val ZTag :U64 (:arm A () 1) (:arm B () 2)) 1))
              (:introduce . : :U64 = 42))"#,
        )
        .unwrap();
        dispatch(&ctx, &["tx".into(), tx_file.to_string_lossy().into_owned()]).expect("tx");

        // Verify `print_resolved_slot_in_object` on the DB-resolved object produces lossless output
        // for Term AND Abstract slots (`R3H-HA-02`, `R4T-T1-02`/`R4T-T2-03`).
        let db = GlamDb::open(&home).unwrap();
        let head = db.get_ref("main", "head").unwrap().unwrap();
        let commit = db.get_commit(&head.commit_hash).unwrap();
        let obj = db.resolve_spec(&commit.root_spec).unwrap();
        let f_src =
            glam_obj::print_resolved_slot_in_object(&obj, &glam_obj::SlotPath::from_dotted("f"))
                .expect("print f");
        assert!(
            f_src.contains("(:arm None")
                && f_src.contains("(:arm Some")
                && !f_src.contains("<Data>")
                && !f_src.contains("(:arm Arm"),
            "R3H-HA-02: CLI view --src f must print lossless arms/schema, got:\n{f_src}"
        );
        let ap_src = glam_obj::print_resolved_slot_in_object(
            &obj,
            &glam_obj::SlotPath::from_dotted("abs_proj"),
        )
        .expect("print abs_proj");
        assert!(
            ap_src.contains("(:proj rec_val x)") && !ap_src.contains("<Data>"),
            "R4T-T1-02: CLI view --src abs_proj must print lossless :proj, got:\n{ap_src}"
        );
        let am_src = glam_obj::print_resolved_slot_in_object(
            &obj,
            &glam_obj::SlotPath::from_dotted("abs_match"),
        )
        .expect("print abs_match");
        assert!(
            am_src.contains("ZTag") && am_src.contains("(:arm A") && !am_src.contains("ATag"),
            "R4T-T1-02: CLI view --src abs_match must disambiguate ZTag, got:\n{am_src}"
        );

        // Verify CLI commands accept both normal slots and root slot `.` cleanly!
        for argv in [
            vec!["view".into(), "--src".into(), "head".into(), "f".into()],
            vec![
                "view".into(),
                "--src".into(),
                "head".into(),
                "abs_proj".into(),
            ],
            vec![
                "view".into(),
                "--src".into(),
                "head".into(),
                "abs_match".into(),
            ],
            vec!["view".into(), "--src".into(), "head".into(), ".".into()],
            vec!["view".into(), "head".into(), ".".into()],
            vec!["eval".into(), ".".into()],
            vec!["query".into(), "footprint".into(), ".".into()],
            vec!["query".into(), "blast".into(), ".".into()],
            vec!["query".into(), "autopar".into(), ".".into()],
        ] {
            dispatch(&ctx, &argv)
                .unwrap_or_else(|e| panic!("R3H-HA-02: CLI {argv:?} must succeed, got: {e}"));
        }

        let _ = std::fs::remove_dir_all(&home);
    }
}
