//! Minimal zero-dependency deterministic JSON emitter for `--json` machine diagnostics.

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

pub fn str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| escape(s)).collect();
    format!("[{}]", parts.join(","))
}

pub fn opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => escape(v),
        None => "null".into(),
    }
}
