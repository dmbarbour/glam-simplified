//! Zero-dependency stdlib HTTP/1.1 client for `glam pull` and `glam remote status`.
//!
//! Fetches remote refs via `GET /v1/refs/<project>/<ref>` (supporting `If-None-Match` -> `304`)
//! and synchronizes missing CAS envelopes via BFS wavefront parallel `GET /v1/cas/<alg>/<hex>`.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::thread;
use std::time::Duration;

use glam_db::{
    CHECKER_VERSION, GlamDb, ProofImportMode, StorageBackend, StoredProofCert, VerificationStatus,
    unpack_witness_envelope,
};
use glam_hash::{CasEnvelope, ContentHash, NodeKind};
use glam_verify::{VerifyOutcome, verify_witness_locally};

const HTTP_CLIENT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_CLIENT_TOTAL_DEADLINE: Duration = Duration::from_secs(30);
const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_PULL_ENVELOPES: usize = 100_000;
pub(crate) const MAX_PULL_BYTES: usize = 256 * 1024 * 1024;

/// Result of resolving a remote ref with optional `If-None-Match`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteRefStatus {
    NotModified,
    Updated {
        commit_hash: ContentHash,
        root_spec_hash: ContentHash,
        etag: Option<String>,
    },
}

/// Summary of an interactive BFS wavefront `glam pull`.
#[derive(Clone, Debug)]
pub struct PullSummary {
    pub root_hash: ContentHash,
    pub fetched_envelopes: usize,
    pub already_local: usize,
    pub waves: usize,
    pub proofs_verified: usize,
}

#[derive(Debug)]
pub(crate) struct RawHttpResp {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

pub(crate) fn parse_http_url(base_url: &str) -> Result<(String, String), String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.contains('\r') || trimmed.contains('\n') || trimmed.contains('\0') {
        return Err("invalid control character in HTTP URL".into());
    }
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        format!("only http:// URLs supported in stdlib client (got '{base_url}')")
    })?;
    let (host_port, base_path) = match rest.split_once('/') {
        Some((hp, p)) => (hp.to_string(), format!("/{}", p.trim_end_matches('/'))),
        None => (rest.to_string(), String::new()),
    };
    if host_port.is_empty() || host_port.chars().any(char::is_whitespace) {
        return Err(format!("invalid HTTP host in '{base_url}'"));
    }
    let addr = if let Some(after_bracket) = host_port.strip_prefix('[') {
        let Some((_, tail)) = after_bracket.split_once(']') else {
            return Err(format!("unclosed IPv6 bracket in '{base_url}'"));
        };
        if tail.is_empty() {
            format!("{host_port}:80")
        } else if tail.starts_with(':') {
            host_port
        } else {
            return Err(format!("invalid IPv6 host:port '{host_port}'"));
        }
    } else if host_port.contains(':') {
        host_port
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, base_path))
}

fn validate_http_token(label: &str, value: &str, forbid_whitespace: bool) -> Result<(), String> {
    if value.contains('\r')
        || value.contains('\n')
        || value.contains('\0')
        || (forbid_whitespace && value.chars().any(char::is_whitespace))
    {
        return Err(format!("invalid characters in HTTP {label}"));
    }
    Ok(())
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("truncated chunked transfer-encoding size line".into());
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .map_err(|_| "non-UTF8 chunk size line".to_string())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid hex chunk size '{hex_part}'"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            // Optional trailer headers terminated by CRLF (or immediate CRLF).
            if raw.len() >= pos + 2 && &raw[pos..pos + 2] == b"\r\n" {
                return Ok(out);
            }
            if raw[pos..].windows(4).any(|w| w == b"\r\n\r\n") {
                return Ok(out);
            }
            return Err("truncated chunked transfer-encoding terminator".into());
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_RESPONSE_BYTES {
            return Err("chunked HTTP response exceeds 64 MiB limit".into());
        }
        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "chunk size overflow".to_string())?;
        if end + 2 > raw.len() || &raw[end..end + 2] != b"\r\n" {
            return Err("truncated or malformed chunk data".into());
        }
        out.extend_from_slice(&raw[pos..end]);
        pos = end + 2;
    }
}

fn http_get(
    base_url: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
) -> Result<RawHttpResp, String> {
    http_get_with_timeout(
        base_url,
        path,
        extra_headers,
        HTTP_CLIENT_TIMEOUT,
        HTTP_CLIENT_TOTAL_DEADLINE,
    )
}

pub(crate) fn http_get_with_timeout(
    base_url: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    io_timeout: Duration,
    total_deadline: Duration,
) -> Result<RawHttpResp, String> {
    let deadline = std::time::Instant::now() + total_deadline;
    let (addr, base_path) = parse_http_url(base_url)?;
    validate_http_token("path", path, true)?;
    let full_path = format!("{base_path}{path}");
    validate_http_token("request path", &full_path, true)?;
    for (k, v) in extra_headers {
        validate_http_token("header name", k, true)?;
        validate_http_token("header value", v, false)?;
    }

    let sock_addrs: Vec<std::net::SocketAddr> = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr} failed: {e}"))?
        .collect();
    if sock_addrs.is_empty() {
        return Err(format!("no socket address resolved for {addr}"));
    }
    // Iterate ALL resolved addresses (e.g. IPv6 `[::1]` and IPv4 `127.0.0.1` for `localhost`, `R2-S5-13`).
    let mut last_err: Option<std::io::Error> = None;
    let mut connected: Option<TcpStream> = None;
    for sock_addr in sock_addrs {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(format!(
                "HTTP request to {base_url}{path} exceeded total deadline ({total_deadline:?})"
            ));
        }
        match TcpStream::connect_timeout(&sock_addr, rem.min(io_timeout)) {
            Ok(s) => {
                connected = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = connected.ok_or_else(|| {
        format!(
            "connect {addr} failed: {}",
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "no reachable address".into())
        )
    })?;
    let write_rem = deadline.saturating_duration_since(std::time::Instant::now());
    if write_rem.is_zero() {
        return Err(format!(
            "HTTP request to {base_url}{path} exceeded total deadline ({total_deadline:?})"
        ));
    }
    stream
        .set_write_timeout(Some(write_rem.min(io_timeout)))
        .map_err(|e| format!("set write timeout failed: {e}"))?;

    write!(
        stream,
        "GET {full_path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n"
    )
    .map_err(|e| e.to_string())?;
    for (k, v) in extra_headers {
        write!(stream, "{k}: {v}\r\n").map_err(|e| e.to_string())?;
    }
    stream.write_all(b"\r\n").map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    // Read response enforcing BOTH `MAX_HTTP_RESPONSE_BYTES` AND total `Instant` deadline
    // against slow-drip servers (`R5-S5-07`)!
    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    let limit = MAX_HTTP_RESPONSE_BYTES + 1;
    loop {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(format!(
                "HTTP response from {base_url}{path} exceeded total deadline ({total_deadline:?})"
            ));
        }
        stream
            .set_read_timeout(Some(rem.min(io_timeout)))
            .map_err(|e| format!("set read timeout failed: {e}"))?;
        let to_read = buf.len().min(limit.saturating_sub(raw.len()));
        if to_read == 0 {
            break;
        }
        match stream.read(&mut buf[..to_read]) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if raw.len() > MAX_HTTP_RESPONSE_BYTES {
                    return Err(format!(
                        "HTTP response exceeds {} byte safety cap",
                        MAX_HTTP_RESPONSE_BYTES
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read response failed: {e}")),
        }
    }

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header terminator)".to_string())?;
    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| "non-UTF8 HTTP response headers".to_string())?;
    let mut lines = header_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP response".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad HTTP status line: {status_line}"))?;

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let raw_body = &raw[header_end + 4..];
    let body = if headers
        .get("transfer-encoding")
        .is_some_and(|te| te.to_ascii_lowercase().contains("chunked"))
    {
        decode_chunked_body(raw_body)?
    } else if let Some(cl_str) = headers.get("content-length") {
        let expected: usize = cl_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid Content-Length header '{cl_str}'"))?;
        if status != 304 && raw_body.len() < expected {
            return Err(format!(
                "truncated HTTP response body: expected {expected} bytes, got {}",
                raw_body.len()
            ));
        }
        if status != 304 && raw_body.len() > expected {
            raw_body[..expected].to_vec()
        } else {
            raw_body.to_vec()
        }
    } else {
        raw_body.to_vec()
    };
    Ok(RawHttpResp {
        status,
        headers,
        body,
    })
}

fn percent_encode_path_segment(s: &str, allow_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let keep = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (allow_slash && b == b'/');
        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Resolve `/v1/refs/<project>/<ref>` with optional `If-None-Match` for cheap staleness checks.
pub fn fetch_remote_ref(
    base_url: &str,
    project: &str,
    ref_name: &str,
    if_none_match: Option<&str>,
) -> Result<RemoteRefStatus, String> {
    let mut hdrs = Vec::new();
    if let Some(etag) = if_none_match {
        hdrs.push(("If-None-Match", etag));
    }
    let enc_proj = percent_encode_path_segment(project, false);
    let enc_ref = percent_encode_path_segment(ref_name, true);
    let resp = http_get(base_url, &format!("/v1/refs/{enc_proj}/{enc_ref}"), &hdrs)?;
    if resp.status == 304 {
        return Ok(RemoteRefStatus::NotModified);
    }
    if resp.status != 200 {
        return Err(format!(
            "GET /v1/refs/{project}/{ref_name} failed with HTTP {}",
            resp.status
        ));
    }
    let text = String::from_utf8(resp.body).map_err(|_| "non-UTF8 JSON response".to_string())?;
    let commit_s = extract_json_str(&text, "commit")
        .ok_or_else(|| format!("missing 'commit' field in {text}"))?;
    let spec_s = extract_json_str(&text, "root_spec")
        .ok_or_else(|| format!("missing 'root_spec' field in {text}"))?;
    let commit_hash = ContentHash::parse(&commit_s).map_err(|e| e.to_string())?;
    let root_spec_hash = ContentHash::parse(&spec_s).map_err(|e| e.to_string())?;
    let etag = resp.headers.get("etag").cloned();
    Ok(RemoteRefStatus::Updated {
        commit_hash,
        root_spec_hash,
        etag,
    })
}

/// Fetch missing transitive CAS closure rooted at `root_hash` via BFS wavefront parallel
/// `GET /v1/cas/<alg>/<hex>` requests (verifying every envelope hash & proofs by default!).
pub fn pull_cas_wavefront(
    db: &GlamDb,
    base_url: &str,
    root_hash: &ContentHash,
    project_hint: &str,
    proof_mode: &ProofImportMode,
) -> Result<PullSummary, String> {
    pull_cas_wavefront_with_limit(
        db,
        base_url,
        root_hash,
        project_hint,
        proof_mode,
        MAX_PULL_BYTES,
    )
}

pub(crate) fn pull_cas_wavefront_with_limit(
    db: &GlamDb,
    base_url: &str,
    root_hash: &ContentHash,
    project_hint: &str,
    proof_mode: &ProofImportMode,
    max_pull_bytes: usize,
) -> Result<PullSummary, String> {
    pull_cas_wavefront_checked(
        db,
        base_url,
        root_hash,
        project_hint,
        proof_mode,
        None,
        max_pull_bytes,
    )
}

pub(crate) fn pull_cas_wavefront_checked(
    db: &GlamDb,
    base_url: &str,
    root_hash: &ContentHash,
    project_hint: &str,
    proof_mode: &ProofImportMode,
    expected_commit_root_spec: Option<&ContentHash>,
    max_pull_bytes: usize,
) -> Result<PullSummary, String> {
    let mut frontier: Vec<ContentHash> = vec![root_hash.clone()];
    let mut queued: HashSet<ContentHash> = HashSet::from([root_hash.clone()]);
    let mut seen: HashSet<ContentHash> = HashSet::new();
    let mut fetched_envelopes = 0usize;
    let mut total_fetched_bytes = 0usize;
    let mut already_local = 0usize;
    let mut waves = 0usize;
    let mut fetched_order: Vec<(ContentHash, CasEnvelope)> = Vec::new();
    let mut local_witnesses: Vec<CasEnvelope> = Vec::new();

    // Preload locally verified goals at `CHECKER_VERSION` so local `UnverifiedCandidate`
    // witnesses from prior `--lazy-proofs` pulls get verified & upgraded under `VerifyEager` (`R2-S5-05`).
    let locally_verified_goals: HashSet<glam_hash::GoalHash> =
        if matches!(proof_mode, ProofImportMode::VerifyEager) {
            db.backend()
                .load_verified_proof_certs()
                .map_err(|e| e.to_string())?
                .into_iter()
                .filter(|c| {
                    c.status == VerificationStatus::VerifiedLocally
                        && c.checker_ver == CHECKER_VERSION
                })
                .map(|c| c.goal_hash)
                .collect()
        } else {
            HashSet::new()
        };

    while !frontier.is_empty() {
        let mut missing = Vec::new();
        let current_wave = std::mem::take(&mut frontier);
        for h in current_wave {
            if !seen.insert(h.clone()) {
                continue;
            }
            if seen.len() > MAX_PULL_ENVELOPES {
                return Err(format!(
                    "remote CAS closure exceeds {MAX_PULL_ENVELOPES} envelope safety cap"
                ));
            }
            if let Some(local_env) = db.backend().get_envelope(&h).map_err(|e| e.to_string())? {
                already_local += 1;
                // ALWAYS traverse `local_env.refs` so missing children/witnesses are fetched (`R2-S5-05`)!
                for child in &local_env.refs {
                    if !seen.contains(child) && queued.insert(child.clone()) {
                        frontier.push(child.clone());
                    }
                }
                if local_env.kind == NodeKind::Witness
                    && matches!(proof_mode, ProofImportMode::VerifyEager)
                {
                    local_witnesses.push(local_env);
                }
            } else {
                missing.push(h);
            }
        }
        if missing.is_empty() {
            continue;
        }
        waves += 1;

        // Fetch wave concurrently across up to 8 parallel stdlib HTTP workers, enforcing
        // `max_pull_bytes` and short-circuiting errors immediately after each chunk (`R4-S5-05`)!
        for chunk in missing.chunks(8) {
            let chunk_results: Vec<Result<(ContentHash, CasEnvelope), String>> =
                thread::scope(|s| {
                    let mut handles = Vec::new();
                    for h in chunk {
                        let h_clone = h.clone();
                        let url = base_url.to_string();
                        handles.push(s.spawn(move || fetch_single_envelope(&url, &h_clone)));
                    }
                    let mut out = Vec::with_capacity(handles.len());
                    for hnd in handles {
                        out.push(
                            hnd.join()
                                .map_err(|_| "HTTP worker thread panicked".to_string())?,
                        );
                    }
                    Ok::<_, String>(out)
                })?;

            for res in chunk_results {
                let (expected_h, env) = res?;
                total_fetched_bytes = total_fetched_bytes
                    .saturating_add(env.body.len())
                    .saturating_add(env.refs.len().saturating_mul(34));
                if total_fetched_bytes > max_pull_bytes {
                    return Err(format!(
                        "remote CAS closure exceeds {max_pull_bytes} byte cumulative safety cap"
                    ));
                }
                for child in &env.refs {
                    if !seen.contains(child) && queued.insert(child.clone()) {
                        frontier.push(child.clone());
                    }
                }
                fetched_order.push((expected_h, env));
                fetched_envelopes += 1;
            }
        }
    }

    // Phase 1: Verify every fetched envelope hash, Commit body, transitive `NodeKind::Spec`
    // closure, optional expected `root_spec`, & Witness proof BEFORE persisting ANY bytes!
    // Prevents corrupt Commit nodes, non-Spec parent graphs, or forged witnesses from lingering
    // in `durable.sqlite` (AUD-073, R3-S5-06, R6-S5-03).
    let ordered: Vec<(ContentHash, CasEnvelope)> = fetched_order.into_iter().rev().collect();
    let mut staged_by_hash: std::collections::HashMap<ContentHash, usize> =
        std::collections::HashMap::with_capacity(ordered.len());
    let mut staged_commits: Vec<(ContentHash, glam_db::CommitNode)> = Vec::new();
    let mut staged_certs = Vec::new();
    let mut proofs_verified = 0usize;
    for (idx, (expected_h, env)) in ordered.iter().enumerate() {
        let actual_h = env.content_hash();
        if &actual_h != expected_h {
            return Err(format!(
                "pulled envelope hash mismatch: expected {expected_h}, got {actual_h}"
            ));
        }
        staged_by_hash.insert(actual_h.clone(), idx);
        if env.kind == NodeKind::Commit {
            let commit = glam_db::unpack_commit_envelope(env).map_err(|e| e.to_string())?;
            staged_commits.push((actual_h, commit));
        }
        if env.kind == NodeKind::Witness {
            let wit = unpack_witness_envelope(env).map_err(|e| e.to_string())?;
            let actual_goal = wit.vc.goal_hash();
            if actual_goal != wit.claimed_goal {
                return Err(format!("forged witness goal mismatch for {}", wit.vc.name));
            }
            match proof_mode {
                ProofImportMode::VerifyEager => {
                    match verify_witness_locally(&wit.vc, &wit.witness_trace) {
                        VerifyOutcome::Valid(cert) => {
                            staged_certs.push(StoredProofCert {
                                goal_hash: cert.goal_hash,
                                checker_ver: CHECKER_VERSION.into(),
                                status: VerificationStatus::VerifiedLocally,
                                trust_source: None,
                                backend: cert.backend,
                                witness_trace: cert.witness_trace,
                                project: project_hint.to_string(),
                            });
                            proofs_verified += 1;
                        }
                        VerifyOutcome::Refuted { vc_name, reason }
                        | VerifyOutcome::Inconclusive {
                            vc_name, reason, ..
                        } => {
                            return Err(format!("pulled witness {vc_name} refuted: {reason}"));
                        }
                    }
                }
                ProofImportMode::Lazy => {
                    staged_certs.push(StoredProofCert {
                        goal_hash: actual_goal,
                        checker_ver: CHECKER_VERSION.into(),
                        status: VerificationStatus::UnverifiedCandidate,
                        trust_source: None,
                        backend: wit.backend,
                        witness_trace: wit.witness_trace,
                        project: project_hint.to_string(),
                    });
                }
                ProofImportMode::TrustExternal(src) => {
                    staged_certs.push(StoredProofCert {
                        goal_hash: actual_goal,
                        checker_ver: CHECKER_VERSION.into(),
                        status: VerificationStatus::TrustedExternally,
                        trust_source: Some(src.clone()),
                        backend: wit.backend,
                        witness_trace: wit.witness_trace,
                        project: project_hint.to_string(),
                    });
                }
            }
        }
    }

    // Zero-parse transitive `NodeKind::Spec` closure verification BEFORE any DB writes (`R6-S5-03`).
    let check_spec_closure = |root_spec: &ContentHash, label: &str| -> Result<(), String> {
        let mut visited: HashSet<ContentHash> = HashSet::new();
        let mut work: Vec<ContentHash> = vec![root_spec.clone()];
        while let Some(sh) = work.pop() {
            if !visited.insert(sh.clone()) {
                continue;
            }
            if let Some(&idx) = staged_by_hash.get(&sh) {
                let env = &ordered[idx].1;
                if env.kind != NodeKind::Spec {
                    return Err(format!(
                        "pulled commit/spec '{label}' references {} envelope {sh} where Spec was required",
                        env.kind.name()
                    ));
                }
                for parent in &env.refs {
                    work.push(parent.clone());
                }
            } else if let Some(existing) =
                db.backend().get_envelope(&sh).map_err(|e| e.to_string())?
            {
                if existing.kind != NodeKind::Spec {
                    return Err(format!(
                        "pulled commit/spec '{label}' references {} envelope {sh} where Spec was required",
                        existing.kind.name()
                    ));
                }
                for parent in existing.refs {
                    work.push(parent);
                }
            } else {
                return Err(format!(
                    "pulled commit/spec '{label}' references missing Spec envelope {sh}"
                ));
            }
        }
        Ok(())
    };
    for (ch, commit) in &staged_commits {
        check_spec_closure(&commit.root_spec, &ch.to_string())?;
    }
    let root_env_ref: Option<CasEnvelope> = if let Some(&idx) = staged_by_hash.get(root_hash) {
        Some(ordered[idx].1.clone())
    } else {
        db.backend()
            .get_envelope(root_hash)
            .map_err(|e| e.to_string())?
    };
    if let Some(ref renv) = root_env_ref {
        if renv.kind == NodeKind::Spec {
            check_spec_closure(root_hash, &root_hash.to_string())?;
        } else if renv.kind == NodeKind::Commit {
            let c = glam_db::unpack_commit_envelope(renv).map_err(|e| e.to_string())?;
            check_spec_closure(&c.root_spec, &root_hash.to_string())?;
            if let Some(exp_sh) = expected_commit_root_spec
                && &c.root_spec != exp_sh
            {
                return Err(format!(
                    "remote ref advertised root_spec {exp_sh} != commit.root_spec {}",
                    c.root_spec
                ));
            }
        } else if expected_commit_root_spec.is_some() {
            return Err(format!(
                "remote ref returned {} envelope {root_hash}, expected commit",
                renv.kind.name()
            ));
        }
    } else {
        return Err(format!("pulled root hash {root_hash} missing after pull"));
    }

    // Also verify any already-local `Witness` envelopes not yet `VerifiedLocally` under `VerifyEager` (`R2-S5-05`).
    for env in &local_witnesses {
        let wit = unpack_witness_envelope(env).map_err(|e| e.to_string())?;
        let actual_goal = wit.vc.goal_hash();
        if actual_goal != wit.claimed_goal {
            return Err(format!("local witness goal mismatch for {}", wit.vc.name));
        }
        if locally_verified_goals.contains(&actual_goal) {
            continue;
        }
        match verify_witness_locally(&wit.vc, &wit.witness_trace) {
            VerifyOutcome::Valid(cert) => {
                staged_certs.push(StoredProofCert {
                    goal_hash: cert.goal_hash,
                    checker_ver: CHECKER_VERSION.into(),
                    status: VerificationStatus::VerifiedLocally,
                    trust_source: None,
                    backend: cert.backend,
                    witness_trace: cert.witness_trace,
                    project: project_hint.to_string(),
                });
                proofs_verified += 1;
            }
            VerifyOutcome::Refuted { vc_name, reason }
            | VerifyOutcome::Inconclusive {
                vc_name, reason, ..
            } => {
                return Err(format!("local witness {vc_name} refuted: {reason}"));
            }
        }
    }

    // Phase 2: All envelopes, Spec closures, expected root_spec, & proofs validated — persist atomically!
    let staged_envelopes: Vec<CasEnvelope> = ordered.into_iter().map(|(_, env)| env).collect();
    db.backend()
        .put_envelopes_and_refs_atomic(&staged_envelopes, &[])
        .map_err(|e| e.to_string())?;
    for cert in &staged_certs {
        db.backend()
            .put_proof_cert(cert)
            .map_err(|e| e.to_string())?;
    }

    Ok(PullSummary {
        root_hash: root_hash.clone(),
        fetched_envelopes,
        already_local,
        waves,
        proofs_verified,
    })
}

fn fetch_single_envelope(
    base_url: &str,
    hash: &ContentHash,
) -> Result<(ContentHash, CasEnvelope), String> {
    let path = format!("/v1/cas/{}/{}", hash.alg.name(), hash.to_hex());
    let resp = http_get(base_url, &path, &[])?;
    if resp.status != 200 {
        return Err(format!("GET {path} failed with HTTP {}", resp.status));
    }
    let env = CasEnvelope::decode_wire(&resp.body).map_err(|e| e.to_string())?;
    let actual = env.content_hash();
    if &actual != hash {
        return Err(format!(
            "corrupt CAS response for {hash}: actual hash {actual}"
        ));
    }
    Ok((hash.clone(), env))
}

fn parse_json_string_at(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some((out, i + 1)),
            b'\\' => {
                i += 1;
                let esc = *bytes.get(i)?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        let hex = std::str::from_utf8(bytes.get(i + 1..i + 5)?).ok()?;
                        let cp = u32::from_str_radix(hex, 16).ok()?;
                        i += 4;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            // High UTF-16 surrogate: decode paired low surrogate `\uXXXX` (`R2-S5-13`).
                            if bytes.get(i + 1) != Some(&b'\\') || bytes.get(i + 2) != Some(&b'u') {
                                return None;
                            }
                            let lo_hex = std::str::from_utf8(bytes.get(i + 3..i + 7)?).ok()?;
                            let lo = u32::from_str_radix(lo_hex, 16).ok()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return None;
                            }
                            let full = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            out.push(char::from_u32(full)?);
                            i += 6;
                        } else if (0xDC00..=0xDFFF).contains(&cp) {
                            return None;
                        } else {
                            out.push(char::from_u32(cp)?);
                        }
                    }
                    _ => return None,
                }
                i += 1;
            }
            _ => {
                let s = std::str::from_utf8(&bytes[i..]).ok()?;
                let ch = s.chars().next()?;
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    None
}

pub(crate) fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let (tok, next) = parse_json_string_at(bytes, i)?;
                let mut j = next;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    // Only match top-level object keys (`depth == 1`) with string values (`R2-S5-13`).
                    if depth == 1 && tok == key && j < bytes.len() && bytes[j] == b'"' {
                        let (val, _) = parse_json_string_at(bytes, j)?;
                        return Some(val);
                    }
                    i = j;
                    continue;
                }
                i = next;
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}
