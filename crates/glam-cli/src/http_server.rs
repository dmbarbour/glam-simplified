//! Zero-dependency stdlib HTTP server (`glam serve`) serving:
//! - Human Browser UI: `/` (projects), `/p/<project>/<ref>` (sandboxed iframe CSP for
//!   in-object `META.view.html` + slots/docs/MRO), `/cache` (cache spend dashboard).
//! - Versioned System API:
//!   - `GET /v1/projects`
//!   - `GET /v1/refs/<project>/<ref>` (`ETag` + `If-None-Match` -> `304 Not Modified`)
//!   - `GET /v1/cas/<alg>/<hex>` (`Cache-Control: public, max-age=31536000, immutable`)
//!   - `GET /v1/bundle/<alg>/<hex>` (cacheable streaming `glam-bundle-v1` closure)

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use glam_db::{DbError, GlamDb, eval_str_slot, format_term_brief};
use glam_hash::{ContentHash, HashAlg};
use glam_obj::{ResolvedObject, ResolvedSlot, SlotPath};

use crate::json;

const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_COUNT: usize = 64;
const MAX_TOTAL_HEADER_BYTES: usize = 64 * 1024;
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_BUNDLE_ENVELOPES: usize = 10_000;
const MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;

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
    pub head_only: bool,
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
            head_only: false,
        }
    }

    fn ok_json(json: String) -> Self {
        Self {
            status: 200,
            status_text: "OK",
            content_type: "application/json; charset=utf-8",
            headers: vec![],
            body: json.into_bytes(),
            head_only: false,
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
            head_only: false,
        }
    }

    fn not_modified(etag: String) -> Self {
        Self {
            status: 304,
            status_text: "Not Modified",
            content_type: "application/json; charset=utf-8",
            headers: vec![("ETag".into(), format!("\"{etag}\""))],
            body: Vec::new(),
            head_only: false,
        }
    }

    fn err(status: u16, status_text: &'static str, msg: &str) -> Self {
        Self {
            status,
            status_text,
            content_type: "text/plain; charset=utf-8",
            headers: vec![],
            body: format!("{status} {status_text}: {msg}\n").into_bytes(),
            head_only: false,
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
        if !self.head_only && self.status != 304 {
            stream.write_all(&self.body)?;
        }
        stream.flush()
    }
}

struct ConnGuard(Arc<AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_conn(active_conns: &Arc<AtomicUsize>, limit: usize) -> Option<ConnGuard> {
    active_conns
        .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (cur < limit).then_some(cur + 1)
        })
        .ok()
        .map(|_| ConnGuard(Arc::clone(active_conns)))
}

/// Start the concurrent WAL-backed HTTP server on `bind_addr` (bounded connections + timeouts).
pub fn serve_forever(
    home: PathBuf,
    bind_addr: &str,
    user_specs: Vec<String>,
    pure: bool,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr error: {e}"))?;
    eprintln!(
        "glam serve listening on http://{local} (home={}, user={})",
        home.display(),
        user_specs.join(" + ")
    );
    eprintln!("  UI:   http://{local}/   http://{local}/cache");
    eprintln!("  API:  http://{local}/v1/projects   /v1/refs/<proj>/<ref>   /v1/cas/<alg>/<hex>");

    let active_conns = Arc::new(AtomicUsize::new(0));
    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else {
            continue;
        };
        let Some(guard) = try_acquire_conn(&active_conns, MAX_CONCURRENT_CONNS) else {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let _ = HttpResponse::err(
                503,
                "Service Unavailable",
                "too many concurrent connections",
            )
            .write_to(&mut stream);
            continue;
        };
        let home_clone = home.clone();
        let user_clone = user_specs.clone();
        thread::spawn(move || {
            let _guard = guard;
            let _ = handle_connection(stream, &home_clone, &user_clone, pure);
        });
    }
    Ok(())
}

enum ParseError {
    Io(std::io::Error),
    UriTooLong,
    HeadersTooLarge,
    BadRequest(&'static str),
}

fn read_bounded_line(
    stream: &TcpStream,
    reader: &mut BufReader<&TcpStream>,
    max_bytes: usize,
    deadline: Instant,
) -> Result<Option<(String, usize)>, ParseError> {
    let mut buf = Vec::new();
    loop {
        // Enforce a total request-parsing deadline to resist Slowloris (`R2-S5-08`).
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ParseError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "HTTP header deadline exceeded",
            )));
        }
        let _ = stream.set_read_timeout(Some(remaining));
        let avail = reader.fill_buf().map_err(ParseError::Io)?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_bytes {
                return Err(ParseError::HeadersTooLarge);
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        } else {
            let take = avail.len();
            if buf.len() + take > max_bytes {
                return Err(ParseError::HeadersTooLarge);
            }
            buf.extend_from_slice(avail);
            reader.consume(take);
        }
    }
    let byte_len = buf.len();
    let s = String::from_utf8(buf).map_err(|_| ParseError::BadRequest("non-UTF8 request"))?;
    Ok(Some((s, byte_len)))
}

pub fn handle_connection(
    mut stream: TcpStream,
    home: &PathBuf,
    user_specs: &[String],
    pure: bool,
) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(HTTP_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_IO_TIMEOUT));
    let req = match parse_request(&stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(ParseError::Io(e)) => return Err(e),
        Err(ParseError::UriTooLong) => {
            return HttpResponse::err(414, "URI Too Long", "request line exceeds 8 KiB")
                .write_to(&mut stream);
        }
        Err(ParseError::HeadersTooLarge) => {
            return HttpResponse::err(
                431,
                "Request Header Fields Too Large",
                "request headers exceed server limits",
            )
            .write_to(&mut stream);
        }
        Err(ParseError::BadRequest(msg)) => {
            return HttpResponse::err(400, "Bad Request", msg).write_to(&mut stream);
        }
    };
    let resp = match GlamDb::open(home) {
        Ok(db) => handle_request(&db, &req, user_specs, pure),
        Err(e) => HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    resp.write_to(&mut stream)
}

fn parse_request(stream: &TcpStream) -> Result<Option<HttpRequest>, ParseError> {
    let deadline = Instant::now() + HTTP_IO_TIMEOUT;
    let mut reader = BufReader::new(stream);
    let Some((first_line, _)) =
        read_bounded_line(stream, &mut reader, MAX_REQUEST_LINE_BYTES, deadline).map_err(|e| {
            match e {
                ParseError::HeadersTooLarge => ParseError::UriTooLong,
                other => other,
            }
        })?
    else {
        return Ok(None);
    };
    if !first_line.ends_with('\n') {
        return Err(ParseError::BadRequest("unterminated HTTP request line"));
    }
    let parts: Vec<&str> = first_line.split_whitespace().collect();
    // Require exact `METHOD TARGET HTTP/1.x` framing (`R2-S5-08`).
    if parts.len() != 3 || !matches!(parts[2], "HTTP/1.1" | "HTTP/1.0") {
        return Err(ParseError::BadRequest("malformed HTTP request line"));
    }
    let method = parts[0].to_string();
    let raw_path = parts[1].split('?').next().unwrap_or("/").to_string();
    let mut headers = BTreeMap::new();
    let mut total_hdr_bytes = 0usize;
    let mut header_lines = 0usize;
    let mut saw_blank_line = false;
    while let Some((line, n)) =
        read_bounded_line(stream, &mut reader, MAX_HEADER_LINE_BYTES, deadline)?
    {
        if line == "\r\n" || line == "\n" {
            saw_blank_line = true;
            break;
        }
        if !line.ends_with('\n') {
            return Err(ParseError::BadRequest("unterminated HTTP header line"));
        }
        header_lines += 1;
        total_hdr_bytes = total_hdr_bytes.saturating_add(n);
        if total_hdr_bytes > MAX_TOTAL_HEADER_BYTES || header_lines > MAX_HEADER_COUNT {
            return Err(ParseError::HeadersTooLarge);
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        } else {
            return Err(ParseError::BadRequest("malformed HTTP header line"));
        }
    }
    if !saw_blank_line {
        return Err(ParseError::BadRequest("unterminated HTTP headers"));
    }
    Ok(Some(HttpRequest {
        method,
        path: raw_path,
        headers,
    }))
}

pub(crate) fn percent_decode_path(s: &str) -> Result<String, &'static str> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let h1 = *bytes.get(i + 1).ok_or("truncated percent encoding")?;
            let h2 = *bytes.get(i + 2).ok_or("truncated percent encoding")?;
            let d1 = (h1 as char)
                .to_digit(16)
                .ok_or("invalid percent hex digit")?;
            let d2 = (h2 as char)
                .to_digit(16)
                .ok_or("invalid percent hex digit")?;
            out.push(((d1 << 4) | d2) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "invalid UTF-8 in percent-encoded path")
}

fn is_hidden_user_project(project: &str, user_specs: &[String]) -> bool {
    project == "user"
        || user_specs
            .iter()
            .any(|u| crate::layers::extract_user_project_prefix(u) == Some(project))
}

/// Pure, unit-testable HTTP request router.
pub fn handle_request(
    db: &GlamDb,
    req: &HttpRequest,
    user_specs: &[String],
    pure: bool,
) -> HttpResponse {
    if req.method != "GET" && req.method != "HEAD" {
        return HttpResponse::err(405, "Method Not Allowed", "only GET/HEAD supported");
    }
    let is_head = req.method == "HEAD";
    let mut resp = route_get_request(db, req, user_specs, pure);
    resp.head_only = is_head;
    resp
}

fn route_get_request(
    db: &GlamDb,
    req: &HttpRequest,
    user_specs: &[String],
    pure: bool,
) -> HttpResponse {
    let path = req.path.as_str();
    if path == "/" {
        return render_index_html(db, user_specs, pure);
    }
    if path == "/cache" {
        return render_cache_html(db, user_specs, pure);
    }
    if let Some(rest) = path.strip_prefix("/p/") {
        let (raw_proj, raw_ref) = match rest.split_once('/') {
            Some((p, r)) => (p, r),
            None => (rest, "head"),
        };
        let Ok(proj) = percent_decode_path(raw_proj) else {
            return HttpResponse::err(400, "Bad Request", "malformed percent-encoded project");
        };
        let Ok(ref_name) = percent_decode_path(raw_ref) else {
            return HttpResponse::err(400, "Bad Request", "malformed percent-encoded ref");
        };
        return render_project_html(db, &proj, &ref_name, user_specs, pure);
    }
    if path == "/v1/projects" {
        return api_v1_projects(db, user_specs);
    }
    if let Some(rest) = path.strip_prefix("/v1/refs/") {
        if let Some((raw_proj, raw_ref)) = rest.split_once('/') {
            let Ok(proj) = percent_decode_path(raw_proj) else {
                return HttpResponse::err(400, "Bad Request", "malformed percent-encoded project");
            };
            let Ok(ref_name) = percent_decode_path(raw_ref) else {
                return HttpResponse::err(400, "Bad Request", "malformed percent-encoded ref");
            };
            return api_v1_ref(db, &proj, &ref_name, req, user_specs);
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

fn user_theme_css(db: &GlamDb, user_specs: &[String], pure: bool) -> &'static str {
    let dark = crate::layers::resolve_user_config_readonly(db, user_specs, pure)
        .ok()
        .flatten()
        .and_then(|obj| eval_str_slot(&obj, &SlotPath::new(["conf", "view", "theme"])))
        .map(|s| s == "dark")
        .unwrap_or(false);
    if dark {
        "body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#11161d;color:#e6edf3;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5}a{color:#58a6ff}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #30363d;padding:6px 10px;text-align:left}th{background:#161b22}code{background:#161b22;padding:2px 5px;border-radius:4px}iframe{width:100%;min-height:200px;border:1px solid #30363d;background:#fff;border-radius:6px}"
    } else {
        "body{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#fff;color:#1f2328;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5}a{color:#0969da}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #d0d7de;padding:6px 10px;text-align:left}th{background:#f6f8fa}code{background:#f6f8fa;padding:2px 5px;border-radius:4px}iframe{width:100%;min-height:200px;border:1px solid #d0d7de;border-radius:6px}"
    }
}

fn render_index_html(db: &GlamDb, user_specs: &[String], pure: bool) -> HttpResponse {
    let refs = match db.list_refs(None) {
        Ok(r) => r,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let css = user_theme_css(db, user_specs, pure);
    let mut rows = String::new();
    for r in &refs {
        if is_hidden_user_project(&r.project, user_specs) {
            continue;
        }
        let proj_url = html_attr_escape(&url_path_encode(&r.project, false));
        let ref_url = html_attr_escape(&url_path_encode(&r.ref_name, true));
        rows.push_str(&format!(
            "<tr><td><a href=\"/p/{proj_url}/{ref_url}\">{}/{}</a></td><td>{}</td><td><code>{}</code></td><td><a href=\"/v1/refs/{proj_url}/{ref_url}\">JSON</a></td></tr>",
            html_escape(&r.project),
            html_escape(&r.ref_name),
            r.kind.as_str(),
            r.commit_hash.short_hex(),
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
    user_specs: &[String],
    pure: bool,
) -> HttpResponse {
    if is_hidden_user_project(project, user_specs) {
        return HttpResponse::err(404, "Not Found", &format!("{project}/{ref_name}"));
    }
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
    let css = user_theme_css(db, user_specs, pure);

    let summary = truncate_utf8(
        &get_str(&obj, &["META", "doc", "summary"]).unwrap_or_default(),
        MAX_VIEW_DOC_BYTES,
    )
    .to_string();
    let tags = truncate_utf8(
        &get_str(&obj, &["META", "doc", "tags"]).unwrap_or_default(),
        MAX_VIEW_DOC_BYTES,
    )
    .to_string();
    let custom_view_html = get_str(&obj, &["META", "view", "html"]);

    // Strictly sandbox third-party object-defined HTML (`sandbox=""` disables scripts & same-origin!)
    // and cap rendered payload bytes before single-pass escaping (`R2H-HC-06`).
    let iframe_block = match custom_view_html {
        Some(raw) => {
            let capped = truncate_utf8(&raw, MAX_VIEW_HTML_BYTES);
            format!(
                "<h2>Object-Defined View (<code>META.view.html</code> — sandboxed)</h2>\
                 <iframe sandbox=\"\" srcdoc=\"{}\"></iframe>",
                html_attr_escape(capped)
            )
        }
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
            ResolvedSlot::DataDecl { ctors, .. } => {
                ("data", format!("{} constructors", ctors.len()))
            }
            ResolvedSlot::StructDecl { fields, .. } => {
                ("struct", format!("{} fields", fields.len()))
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

    let proj_url = html_attr_escape(&url_path_encode(project, false));
    let ref_url = html_attr_escape(&url_path_encode(ref_name, true));
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{}/{}</title><style>{css}</style></head>\
         <body><p><a href=\"/\">&larr; All Projects</a> | <a href=\"/cache\">Cache</a> | <a href=\"/v1/refs/{proj_url}/{ref_url}\">Ref JSON</a></p>\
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

fn render_cache_html(db: &GlamDb, user_specs: &[String], pure: bool) -> HttpResponse {
    let stats = match db.cache_stats() {
        Ok(s) => s,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let css = user_theme_css(db, user_specs, pure);
    let mut proj_rows = String::new();
    for p in &stats.by_project {
        if is_hidden_user_project(&p.project, user_specs) {
            continue;
        }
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

fn api_v1_projects(db: &GlamDb, user_specs: &[String]) -> HttpResponse {
    let refs = match db.list_refs(None) {
        Ok(r) => r,
        Err(e) => return HttpResponse::err(500, "Internal Server Error", &e.to_string()),
    };
    let mut items = Vec::new();
    for r in refs {
        if is_hidden_user_project(&r.project, user_specs) {
            continue;
        }
        items.push(format!(
            "{{\"project\":{},\"ref\":{},\"kind\":{},\"commit\":{},\"updated_at\":{}}}",
            json::escape(&r.project),
            json::escape(&r.ref_name),
            json::escape(r.kind.as_str()),
            json::escape(&r.commit_hash.to_uri_string()),
            r.updated_at
        ));
    }
    HttpResponse::ok_json(format!(
        "{{\"version\":\"v1\",\"refs\":[{}]}}",
        items.join(",")
    ))
}

fn api_v1_ref(
    db: &GlamDb,
    project: &str,
    ref_name: &str,
    req: &HttpRequest,
    user_specs: &[String],
) -> HttpResponse {
    if is_hidden_user_project(project, user_specs) {
        return HttpResponse::err(404, "Not Found", &format!("{project}/{ref_name}"));
    }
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
    let body = format!(
        "{{\"project\":{},\"ref\":{},\"kind\":{},\"commit\":{},\"root_spec\":{},\"updated_at\":{}}}",
        json::escape(&entry.project),
        json::escape(&entry.ref_name),
        json::escape(entry.kind.as_str()),
        json::escape(&entry.commit_hash.to_uri_string()),
        json::escape(&commit.root_spec.to_uri_string()),
        entry.updated_at
    );
    let mut resp = HttpResponse::ok_json(body);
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
    match db.collect_closure_topo_bounded(
        std::slice::from_ref(&hash),
        true,
        MAX_BUNDLE_ENVELOPES,
        MAX_BUNDLE_BYTES,
    ) {
        Ok(envelopes) => {
            let bundle = glam_db::encode_bundle(&envelopes, &[]);
            if bundle.len() > MAX_BUNDLE_BYTES {
                return HttpResponse::err(
                    413,
                    "Payload Too Large",
                    "encoded bundle exceeds 64 MiB HTTP limit",
                );
            }
            HttpResponse::ok_immutable_bytes(bundle, hash.to_uri_string())
        }
        Err(DbError::LimitExceeded(_)) => HttpResponse::err(
            413,
            "Payload Too Large",
            "closure exceeds HTTP bundle limit; use /v1/cas wavefront pull",
        ),
        Err(e) => HttpResponse::err(404, "Not Found", &e.to_string()),
    }
}

/// Maximum byte size rendered for `META.doc.*` fields in HTTP views (`R2H-HC-06`).
const MAX_VIEW_DOC_BYTES: usize = 4 * 1024;
/// Maximum byte size rendered for `META.view.html` before attribute escaping (`R2H-HC-06`).
const MAX_VIEW_HTML_BYTES: usize = 256 * 1024;

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn get_str(obj: &ResolvedObject, segs: &[&str]) -> Option<String> {
    eval_str_slot(obj, &SlotPath::new(segs.iter().copied()))
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

fn html_attr_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

fn url_path_encode(s: &str, allow_slash: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (allow_slash && b == b'/');
        if safe {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

#[cfg(test)]
mod phase_c2_http_concurrency_tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn phase_c2_conn_guard_exact_cap_saturation_and_drop_restoration() {
        let cap = 8usize;
        let total = cap + 12;
        let active = Arc::new(AtomicUsize::new(0));
        let start_bar = Arc::new(Barrier::new(total));
        let attempted_bar = Arc::new(Barrier::new(total + 1));
        let release_bar = Arc::new(Barrier::new(cap + 1));
        let peak = Arc::new(AtomicUsize::new(0));
        let admitted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(total);
        for _ in 0..total {
            let a = Arc::clone(&active);
            let sb = Arc::clone(&start_bar);
            let ab = Arc::clone(&attempted_bar);
            let rb = Arc::clone(&release_bar);
            let pk = Arc::clone(&peak);
            let adm = Arc::clone(&admitted);
            let rej = Arc::clone(&rejected);
            handles.push(thread::spawn(move || {
                sb.wait();
                if let Some(_guard) = try_acquire_conn(&a, cap) {
                    let cur = a.load(Ordering::Acquire);
                    pk.fetch_max(cur, Ordering::AcqRel);
                    adm.fetch_add(1, Ordering::AcqRel);
                    // Wait until ALL `total` threads have finished their attempt before dropping `_guard`!
                    ab.wait();
                    rb.wait();
                } else {
                    rej.fetch_add(1, Ordering::AcqRel);
                    ab.wait();
                }
            }));
        }

        // All `total` workers have completed `try_acquire_conn`; exactly `cap` are holding guards!
        attempted_bar.wait();
        assert_eq!(active.load(Ordering::SeqCst), cap);
        assert!(
            try_acquire_conn(&active, cap).is_none(),
            "must deterministically reject at exact saturation"
        );
        // Release all `cap` held guards and verify restoration to 0.
        release_bar.wait();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(admitted.load(Ordering::SeqCst), cap);
        assert_eq!(rejected.load(Ordering::SeqCst), total - cap);
        assert!(
            peak.load(Ordering::SeqCst) <= cap,
            "try_update CAS cap MUST never overshoot {cap}, observed peak={}",
            peak.load(Ordering::SeqCst)
        );
        assert!(
            active.load(Ordering::SeqCst) == 0,
            "ConnGuard Drop must restore active_conns to 0"
        );
        // Immediately reusable after drop!
        let g = try_acquire_conn(&active, cap).expect("must admit after all guards dropped");
        assert_eq!(active.load(Ordering::SeqCst), 1);
        drop(g);
        assert_eq!(active.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn audit_r2h_3_http_view_single_pass_escape_and_utf8_cap() {
        assert_eq!(html_escape("a&<b>c"), "a&amp;&lt;b&gt;c");
        assert_eq!(html_attr_escape("a&<b>\"'c"), "a&amp;&lt;b&gt;&quot;&#39;c");
        // UTF-8 multi-byte char boundary safety:
        let multi = "é".repeat(3000); // 6,000 bytes (2 bytes per char)
        let capped = truncate_utf8(&multi, MAX_VIEW_DOC_BYTES);
        assert_eq!(capped.len(), MAX_VIEW_DOC_BYTES);
        assert_eq!(truncate_utf8("éa", 1), "");
        assert_eq!(truncate_utf8("éa", 2), "é");
        // Oversized `"` string capped to MAX_VIEW_HTML_BYTES before single-pass escaping:
        let huge_quotes = "\"".repeat(1_000_000);
        let esc = html_attr_escape(truncate_utf8(&huge_quotes, MAX_VIEW_HTML_BYTES));
        assert_eq!(esc.len(), MAX_VIEW_HTML_BYTES * 6);
    }
}
