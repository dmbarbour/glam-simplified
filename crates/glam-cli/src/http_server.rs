//! Zero-dependency stdlib HTTP server (`glam serve`) serving:
//! - Human Browser UI: `/` (projects), `/p/<project>/<ref>` (sandboxed iframe CSP for
//!   in-object `view.html` + slots/docs/MRO), `/cache` (cache spend dashboard).
//! - Versioned System API:
//!   - `GET /v1/projects`
//!   - `GET /v1/refs/<project>/<ref>` (`ETag` + `If-None-Match` -> `304 Not Modified`)
//!   - `GET /v1/cas/<alg>/<hex>` (`Cache-Control: public, max-age=31536000, immutable`)
//!   - `GET /v1/bundle/<alg>/<hex>` (cacheable streaming `glam-bundle-v1` closure)

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;

use glam_db::{GlamDb, format_term_brief};
use glam_hash::{ContentHash, HashAlg};
use glam_kernel::Term;
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub status_text: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn ok_html(html: String) -> Self {
        Self {
            status: 200,
            status_text: "OK",
            content_type: "text/html; charset=utf-8",
            headers: vec![(
                "Content-Security-Policy".into(),
                "default-src 'none'; style-src 'unsafe-inline'; frame-src 'self' data:; base-uri 'none'".into(),
            )],
            body: html.into_bytes(),
        }
    }

    fn ok_json(json: String) -> Self {
        Self {
            status: 200,
            status_text: "OK",
            content_type: "application/json; charset=utf-8",
            headers: vec![],
            body: json.into_bytes(),
        }
    }

    fn ok_immutable_bytes(bytes: Vec<u8>, etag: String) -> Self {
        Self {
            status: 200,
            status_text: "OK",
            content_type: "application/octet-stream",
            headers: vec![
                (
                    "Cache-Control".into(),
                    "public, max-age=31536000, immutable".into(),
                ),
                ("ETag".into(), format!("\"{etag}\"")),
            ],
            body: bytes,
        }
    }

    fn not_modified(etag: String) -> Self {
        Self {
            status: 304,
            status_text: "Not Modified",
            content_type: "application/json; charset=utf-8",
            headers: vec![("ETag".into(), format!("\"{etag}\""))],
            body: Vec::new(),
        }
    }

    fn err(status: u16, status_text: &'static str, msg: &str) -> Self {
        Self {
            status,
            status_text,
            content_type: "text/plain; charset=utf-8",
            headers: vec![],
            body: format!("{status} {status_text}: {msg}\n").into_bytes(),
        }
    }

    pub fn write_to(&self, mut stream: impl Write) -> std::io::Result<()> {
        write!(
            stream,
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.status_text,
            self.content_type,
            self.body.len()
        )?;
        for (k, v) in &self.headers {
            write!(stream, "{k}: {v}\r\n")?;
        }
        stream.write_all(b"\r\n")?;
        stream.write_all(&self.body)?;
        stream.flush()
    }
}

/// Start the concurrent WAL-backed HTTP server on `bind_addr`.
pub fn serve_forever(
    home: PathBuf,
    bind_addr: &str,
    user_profile: String,
    pure: bool,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr error: {e}"))?;
    eprintln!(
        "glam serve listening on http://{local} (home={}, user={user_profile})",
        home.display()
    );
    eprintln!("  UI:   http://{local}/   http://{local}/cache");
    eprintln!("  API:  http://{local}/v1/projects   /v1/refs/<proj>/<ref>   /v1/cas/<alg>/<hex>");

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let home_clone = home.clone();
        let user_clone = user_profile.clone();
        thread::spawn(move || {
            let _ = handle_connection(stream, &home_clone, &user_clone, pure);
        });
    }
    Ok(())
}

pub fn handle_connection(
    mut stream: TcpStream,
    home: &PathBuf,
    user_profile: &str,
    pure: bool,
) -> std::io::Result<()> {
    let Some(req) = parse_request(&stream)? else {
        return Ok(());
    };
    let resp = match GlamDb::open(home) {
        Ok(db) => handle_request(&db, &req, user_profile, pure),
        Err(e) => HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    resp.write_to(&mut stream)
}

fn parse_request(stream: &TcpStream) -> std::io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream);
    let mut first_line = String::new();
    let n = reader.read_line(&mut first_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = first_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_string();
    let raw_path = parts[1].split('?').next().unwrap_or("/").to_string();
    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok(Some(HttpRequest {
        method,
        path: raw_path,
        headers,
    }))
}

/// Pure, unit-testable HTTP request router.
pub fn handle_request(
    db: &GlamDb,
    req: &HttpRequest,
    user_profile: &str,
    pure: bool,
) -> HttpResponse {
    if req.method != "GET" && req.method != "HEAD" {
        return HttpResponse::err(405, "Method Not Allowed", "only GET/HEAD supported");
    }

    let path = req.path.as_str();
    if path == "/" {
        return render_index_html(db, user_profile, pure);
    }
    if path == "/cache" {
        return render_cache_html(db, user_profile, pure);
    }
    if let Some(rest) = path.strip_prefix("/p/") {
        if let Some((proj, ref_name)) = rest.split_once('/') {
            return render_project_html(db, proj, ref_name, user_profile, pure);
        }
        return render_project_html(db, rest, "head", user_profile, pure);
    }
    if path == "/v1/projects" {
        return api_v1_projects(db, user_profile);
    }
    if let Some(rest) = path.strip_prefix("/v1/refs/") {
        if let Some((proj, ref_name)) = rest.split_once('/') {
            return api_v1_ref(db, proj, ref_name, req);
        }
        return HttpResponse::err(400, "Bad Request", "expected /v1/refs/<project>/<ref>");
    }
    if let Some(rest) = path.strip_prefix("/v1/cas/") {
        if let Some((alg_s, hex_s)) = rest.split_once('/') {
            return api_v1_cas(db, alg_s, hex_s);
        }
        return HttpResponse::err(400, "Bad Request", "expected /v1/cas/<alg>/<hex>");
    }
    if let Some(rest) = path.strip_prefix("/v1/bundle/") {
        if let Some((alg_s, hex_s)) = rest.split_once('/') {
            return api_v1_bundle(db, alg_s, hex_s);
        }
        return HttpResponse::err(400, "Bad Request", "expected /v1/bundle/<alg>/<hex>");
    }
    HttpResponse::err(404, "Not Found", path)
}

fn user_theme_css(db: &GlamDb, user_profile: &str, pure: bool) -> &'static str {
    let dark = if pure {
        false
    } else {
        db.get_ref(user_profile, "head")
            .ok()
            .flatten()
            .and_then(|r| db.resolve_commit(&r.commit_hash).ok())
            .and_then(|obj| {
                obj.slots
                    .get(&SlotPath::new(["user", "view", "theme"]))
                    .and_then(ResolvedSlot::top_term)
                    .and_then(|t| match t {
                        Term::StrVal(s) => Some(s == "dark"),
                        _ => None,
                    })
            })
            .unwrap_or(false)
    };
    if dark {
        "body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#11161d;color:#e6edf3;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5}a{color:#58a6ff}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #30363d;padding:6px 10px;text-align:left}th{background:#161b22}code{background:#161b22;padding:2px 5px;border-radius:4px}iframe{width:100%;min-height:200px;border:1px solid #30363d;background:#fff;border-radius:6px}"
    } else {
        "body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#fff;color:#1f2328;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5}a{color:#0969da}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #d0d7de;padding:6px 10px;text-align:left}th{background:#f6f8fa}code{background:#f6f8fa;padding:2px 5px;border-radius:4px}iframe{width:100%;min-height:200px;border:1px solid #d0d7de;border-radius:6px}"
    }
}

fn render_index_html(db: &GlamDb, user_profile: &str, pure: bool) -> HttpResponse {
    let refs = match db.list_refs(None) {
        Ok(r) => r,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let css = user_theme_css(db, user_profile, pure);
    let mut rows = String::new();
    for r in &refs {
        rows.push_str(&format!(
            "<tr><td><a href=\"/p/{}/{}\">{}/{}</a></td><td>{}</td><td><code>{}</code></td><td><a href=\"/v1/refs/{}/{}\">JSON</a></td></tr>",
            html_escape(&r.project),
            html_escape(&r.ref_name),
            html_escape(&r.project),
            html_escape(&r.ref_name),
            r.kind.as_str(),
            r.commit_hash.short_hex(),
            html_escape(&r.project),
            html_escape(&r.ref_name),
        ));
    }
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>glam Code DB</title><style>{css}</style></head>\
         <body><h1>glam Code Database</h1>\
         <p><a href=\"/cache\">Cache Spend Dashboard</a> | <a href=\"/v1/projects\">/v1/projects</a></p>\
         <table><thead><tr><th>Project / Ref</th><th>Kind</th><th>Commit</th><th>API</th></tr></thead><tbody>{rows}</tbody></table>\
         </body></html>"
    );
    HttpResponse::ok_html(html)
}

fn render_project_html(
    db: &GlamDb,
    project: &str,
    ref_name: &str,
    user_profile: &str,
    pure: bool,
) -> HttpResponse {
    let Some(entry) = db.get_ref(project, ref_name).ok().flatten() else {
        return HttpResponse::err(404, "Not Found", &format!("{project}/{ref_name}"));
    };
    let commit = match db.get_commit(&entry.commit_hash) {
        Ok(c) => c,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let obj = match db.resolve_commit(&entry.commit_hash) {
        Ok(o) => o,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let css = user_theme_css(db, user_profile, pure);

    let summary = get_str(&obj, &["doc", "summary"]).unwrap_or_default();
    let tags = get_str(&obj, &["doc", "tags"]).unwrap_or_default();
    let custom_view_html = get_str(&obj, &["view", "html"]);

    // Strictly sandbox third-party object-defined HTML (`sandbox=""` disables scripts & same-origin!).
    let iframe_block = match custom_view_html {
        Some(raw) => format!(
            "<h2>Object-Defined View (<code>view.html</code> — sandboxed)</h2>\
             <iframe sandbox=\"\" srcdoc=\"{}\"></iframe>",
            html_attr_escape(&raw)
        ),
        None => String::new(),
    };

    let mut slot_rows = String::new();
    for (p, slot) in &obj.slots {
        let (kind, val_s) = match slot {
            ResolvedSlot::Abstract { contract, .. } => ("abstract", format_term_brief(contract)),
            ResolvedSlot::Term {
                contract, layers, ..
            } => {
                let b = layers
                    .last()
                    .map(|l| format_term_brief(&l.term))
                    .unwrap_or_default();
                ("term", format!("{b} : {}", format_term_brief(contract)))
            }
            ResolvedSlot::NestedObject { object, .. } => {
                ("object", format!("{} nested slots", object.slots.len()))
            }
        };
        let impl_s = slot
            .impl_hash()
            .map(|h| h.short_hex())
            .unwrap_or_else(|| "-".into());
        slot_rows.push_str(&format!(
            "<tr><td><code>{}</code></td><td>{kind}</td><td><code>{}</code></td><td><code>{}</code></td><td><code>{}</code></td></tr>",
            html_escape(&p.to_dotted()),
            html_escape(&val_s),
            slot.interface_hash().short_hex(),
            impl_s
        ));
    }

    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{}/{}</title><style>{css}</style></head>\
         <body><p><a href=\"/\">&larr; All Projects</a> | <a href=\"/cache\">Cache</a> | <a href=\"/v1/refs/{}/{}\">Ref JSON</a></p>\
         <h1>{}/{}</h1>\
         <p><strong>Commit:</strong> <code>{}</code> — {}<br><strong>Summary:</strong> {}<br><strong>Tags:</strong> <code>{}</code><br><strong>C3 MRO depth:</strong> {} | <strong>Unfulfilled abstracts:</strong> {}</p>\
         {iframe_block}\
         <h2>Resolved Slots ({})</h2>\
         <table><thead><tr><th>SlotPath</th><th>Kind</th><th>Value / Contract</th><th>InterfaceHash</th><th>ImplHash</th></tr></thead><tbody>{slot_rows}</tbody></table>\
         </body></html>",
        html_escape(project),
        html_escape(ref_name),
        html_escape(project),
        html_escape(ref_name),
        html_escape(project),
        html_escape(ref_name),
        entry.commit_hash.short_hex(),
        html_escape(&commit.message),
        html_escape(&summary),
        html_escape(&tags),
        obj.mro.len(),
        obj.unfulfilled_abstracts.len(),
        obj.slots.len()
    );
    HttpResponse::ok_html(html)
}

fn render_cache_html(db: &GlamDb, user_profile: &str, pure: bool) -> HttpResponse {
    let stats = match db.cache_stats() {
        Ok(s) => s,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let css = user_theme_css(db, user_profile, pure);
    let mut proj_rows = String::new();
    for p in &stats.by_project {
        proj_rows.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{} B</td></tr>",
            html_escape(&p.project),
            p.entries,
            p.bytes
        ));
    }
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>glam Cache Spend</title><style>{css}</style></head>\
         <body><p><a href=\"/\">&larr; All Projects</a></p>\
         <h1>Cache &amp; Storage Spend</h1>\
         <p><code>durable.sqlite</code>: {} B ({} CAS nodes, {} refs) | <code>cache.sqlite</code>: {} B (logical payload: {} B)</p>\
         <table><thead><tr><th>Category</th><th>Entries</th><th>Bytes</th><th>Hits</th></tr></thead><tbody>\
         <tr><td>typecheck_facts</td><td>{}</td><td>{}</td><td>{}</td></tr>\
         <tr><td>proof_certs (VerifiedLocally)</td><td>{}</td><td>{}</td><td>{}</td></tr>\
         <tr><td>proof_certs (UnverifiedCandidate)</td><td>{}</td><td>{}</td><td>{}</td></tr>\
         <tr><td>proof_certs (TrustedExternally)</td><td>{}</td><td>{}</td><td>{}</td></tr>\
         <tr><td>law_mutations</td><td>{}</td><td>{}</td><td>-</td></tr>\
         <tr><td>discovery_index</td><td>{}</td><td>{}</td><td>-</td></tr>\
         <tr><td>artifact_blobs (inline)</td><td>{}</td><td>{}</td><td>-</td></tr>\
         <tr><td>artifact_blobs (disk)</td><td>{}</td><td>{}</td><td>-</td></tr>\
         </tbody></table>\
         <h2>By Project</h2>\
         <table><thead><tr><th>Project</th><th>Entries</th><th>Bytes</th></tr></thead><tbody>{proj_rows}</tbody></table>\
         </body></html>",
        stats.durable_db_file_bytes,
        stats.durable_nodes.entries,
        stats.durable_refs,
        stats.cache_db_file_bytes,
        stats.total_cache_bytes(),
        stats.typecheck_facts.entries,
        stats.typecheck_facts.bytes,
        stats.typecheck_facts.hits,
        stats.proof_certs_verified.entries,
        stats.proof_certs_verified.bytes,
        stats.proof_certs_verified.hits,
        stats.proof_certs_unverified.entries,
        stats.proof_certs_unverified.bytes,
        stats.proof_certs_unverified.hits,
        stats.proof_certs_trusted.entries,
        stats.proof_certs_trusted.bytes,
        stats.proof_certs_trusted.hits,
        stats.law_mutations.entries,
        stats.law_mutations.bytes,
        stats.discovery_index.entries,
        stats.discovery_index.bytes,
        stats.artifact_blobs_inline.entries,
        stats.artifact_blobs_inline.bytes,
        stats.artifact_blobs_disk.entries,
        stats.artifact_blobs_disk.bytes,
    );
    HttpResponse::ok_html(html)
}

fn api_v1_projects(db: &GlamDb, user_profile: &str) -> HttpResponse {
    let refs = match db.list_refs(None) {
        Ok(r) => r,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let mut items = Vec::new();
    for r in refs {
        if r.project == "user" || r.project == user_profile {
            continue;
        }
        items.push(format!(
            "{{\"project\":\"{}\",\"ref\":\"{}\",\"kind\":\"{}\",\"commit\":\"{}\",\"updated_at\":{}}}",
            json_escape(&r.project),
            json_escape(&r.ref_name),
            r.kind.as_str(),
            r.commit_hash.to_uri_string(),
            r.updated_at
        ));
    }
    HttpResponse::ok_json(format!(
        "{{\"version\":\"v1\",\"refs\":[{}]}}",
        items.join(",")
    ))
}

fn api_v1_ref(db: &GlamDb, project: &str, ref_name: &str, req: &HttpRequest) -> HttpResponse {
    let Some(entry) = db.get_ref(project, ref_name).ok().flatten() else {
        return HttpResponse::err(404, "Not Found", &format!("{project}/{ref_name}"));
    };
    let etag = entry.commit_hash.to_uri_string();
    if let Some(inm) = req.headers.get("if-none-match") {
        let cleaned = inm.trim().trim_matches('"');
        if cleaned == etag {
            return HttpResponse::not_modified(etag);
        }
    }
    let commit = match db.get_commit(&entry.commit_hash) {
        Ok(c) => c,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let json = format!(
        "{{\"project\":\"{}\",\"ref\":\"{}\",\"kind\":\"{}\",\"commit\":\"{}\",\"root_spec\":\"{}\",\"updated_at\":{}}}",
        json_escape(&entry.project),
        json_escape(&entry.ref_name),
        entry.kind.as_str(),
        entry.commit_hash.to_uri_string(),
        commit.root_spec.to_uri_string(),
        entry.updated_at
    );
    let mut resp = HttpResponse::ok_json(json);
    resp.headers.push(("ETag".into(), format!("\"{etag}\"")));
    resp.headers
        .push(("Cache-Control".into(), "no-cache".into()));
    resp
}

fn api_v1_cas(db: &GlamDb, alg_s: &str, hex_s: &str) -> HttpResponse {
    let Ok(alg) = HashAlg::from_name(alg_s) else {
        return HttpResponse::err(400, "Bad Request", "unknown hash algorithm");
    };
    let Ok(bytes) = glam_hash::decode_hex_bytes(hex_s) else {
        return HttpResponse::err(400, "Bad Request", "invalid hex");
    };
    let Ok(hash) = ContentHash::new(alg, bytes) else {
        return HttpResponse::err(400, "Bad Request", "invalid digest length");
    };
    match db.get_envelope(&hash) {
        Ok(Some(env)) => HttpResponse::ok_immutable_bytes(env.encode_wire(), hash.to_uri_string()),
        Ok(None) => HttpResponse::err(404, "Not Found", "CAS envelope not found"),
        Err(e) => HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    }
}

fn api_v1_bundle(db: &GlamDb, alg_s: &str, hex_s: &str) -> HttpResponse {
    let Ok(alg) = HashAlg::from_name(alg_s) else {
        return HttpResponse::err(400, "Bad Request", "unknown hash algorithm");
    };
    let Ok(bytes) = glam_hash::decode_hex_bytes(hex_s) else {
        return HttpResponse::err(400, "Bad Request", "invalid hex");
    };
    let Ok(hash) = ContentHash::new(alg, bytes) else {
        return HttpResponse::err(400, "Bad Request", "invalid digest length");
    };
    match db.collect_closure_topo(std::slice::from_ref(&hash), true) {
        Ok(envelopes) => {
            let bundle = glam_db::encode_bundle(&envelopes, &[]);
            HttpResponse::ok_immutable_bytes(bundle, hash.to_uri_string())
        }
        Err(e) => HttpResponse::err(404, "Not Found", &e.to_string()),
    }
}

fn get_str(obj: &ResolvedObject, segs: &[&str]) -> Option<String> {
    let path = SlotPath::new(segs.iter().copied());
    if let Some(ResolvedSlot::Term { .. }) = obj.slots.get(&path)
        && let Some(Term::StrVal(s)) = obj.slots[&path].top_term()
    {
        return Some(s.clone());
    }
    None
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn html_attr_escape(s: &str) -> String {
    html_escape(s).replace('"', "&quot;")
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
