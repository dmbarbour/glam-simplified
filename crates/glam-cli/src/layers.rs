//! Uniform object specifier resolution & multi-layer C3 composition for `-p` and `-u`.
//!
//! Both `-p <spec>` (assembly layers) and `-u <spec>` (configuration layers) accept the exact
//! same specifier grammar:
//! 1. Local DB ref: `<project>` or `<project>/<ref>`
//! 2. Content hash: `@<alg>:<hex>` (e.g. `@blake3-256:<64-hex>`; Commit or Spec envelope)
//! 3. Remote URL: `http(s)://<host>/v1/refs/<proj>/<ref>` or `.../v1/cas/<alg>/<hex>`
//! 4. Local `.glam` file: `./path.glam`, `/abs/path.glam`, or `file:///...`
//! 5. Inline S-expression: `(...)` or `glam:(...)`
//!
//! Multiple layers compose left-to-right (rightmost layer wins via C3 precedence / sequential
//! parent layering) into an anonymous, cached `SpecNode` without mutating any named `refs`.

use std::fs;
use std::path::Path;

use glam_db::{GlamDb, ProofImportMode, collect_static_spec_refs};
use glam_hash::{ContentHash, SpecHash};
use glam_obj::{ParentEdge, ResolvedObject, SpecDelta, SpecNode, SpecStore, parse_tx_sexpr};

use crate::http_client::{RemoteRefStatus, fetch_remote_ref, pull_cas_wavefront};

/// Resolved target produced by one or more uniform `-p` / `-u` CLI specifiers.
#[derive(Clone, Debug)]
pub struct ResolvedCliTarget {
    /// Display/cache project label (e.g. `"main"`, `"composite"`).
    pub project_label: String,
    /// Display ref label (e.g. `"head"`, `"@blake3-256:..."`, `"<composite:...>"`).
    pub ref_label: String,
    /// Root `NodeKind::Spec` CAS hash persisted in `durable.sqlite`.
    pub root_spec_cas: ContentHash,
    /// Underlying `CommitNode` hash when resolved directly to a single DB commit.
    pub commit_hash: Option<ContentHash>,
    /// Populated when resolved directly to a single named `(project, ref)` in `durable.sqlite`.
    pub named_ref: Option<(String, String)>,
}

impl ResolvedCliTarget {
    /// Preferred hash for display/JSON output (commit hash if present, else root spec CAS hash).
    pub fn display_hash(&self) -> &ContentHash {
        self.commit_hash.as_ref().unwrap_or(&self.root_spec_cas)
    }
}

/// Returns true iff `spec` is a plain local project name (no `/`, no sigil/URL/path/S-expr prefix).
pub fn is_plain_project_name(spec: &str) -> bool {
    let s = spec.trim();
    !s.is_empty()
        && !s.starts_with('(')
        && !s.starts_with("glam:(")
        && !s.starts_with('@')
        && !s.starts_with("http://")
        && !s.starts_with("https://")
        && !s.starts_with("file://")
        && !s.starts_with("./")
        && !s.starts_with("../")
        && !s.starts_with('/')
        && !s.ends_with(".glam")
        && !s.contains('/')
}

enum ParsedLayer {
    Spec {
        root_spec_cas: ContentHash,
        commit_hash: Option<ContentHash>,
        project_hint: String,
        ref_label: String,
        named_ref: Option<(String, String)>,
    },
    Delta {
        delta: SpecDelta,
        label: String,
    },
}

fn parse_single_layer(
    db: &GlamDb,
    raw: &str,
    default_project: Option<&str>,
) -> Result<ParsedLayer, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty object specifier".into());
    }

    // 1. Inline S-expression: `(...)` or `glam:(...)`
    if trimmed.starts_with('(') || trimmed.starts_with("glam:(") {
        let src = trimmed.strip_prefix("glam:").unwrap_or(trimmed);
        let doc = parse_tx_sexpr(src).map_err(|e| format!("inline S-expr layer error: {e}"))?;
        return Ok(ParsedLayer::Delta {
            delta: doc.delta,
            label: "inline".into(),
        });
    }

    // 2. Crypto-agile content hash: `@<alg>:<hex>` (e.g. `@blake3-256:<64-hex>`)
    if let Some(hash_str) = trimmed.strip_prefix('@') {
        let h = ContentHash::parse(hash_str)
            .map_err(|e| format!("invalid hash specifier '{raw}': {e}"))?;
        let (root_spec_cas, commit_hash) = db.resolve_cas_to_spec(&h).map_err(|e| e.to_string())?;
        return Ok(ParsedLayer::Spec {
            root_spec_cas,
            commit_hash,
            project_hint: default_project.unwrap_or("cas").to_string(),
            ref_label: format!("@{}", h.short_hex()),
            named_ref: None,
        });
    }

    // 3. Remote HTTP(S) ref or CAS URL
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        if let Some((base_url, rest)) = trimmed.split_once("/v1/refs/") {
            let (raw_proj, raw_ref) = rest.split_once('/').ok_or_else(|| {
                format!("expected .../v1/refs/<project>/<ref> in remote specifier '{raw}'")
            })?;
            let rproj = crate::http_server::percent_decode_path(raw_proj)
                .map_err(|e| format!("invalid percent-encoded project in '{raw}': {e}"))?;
            let rref = crate::http_server::percent_decode_path(raw_ref)
                .map_err(|e| format!("invalid percent-encoded ref in '{raw}': {e}"))?;
            let RemoteRefStatus::Updated {
                commit_hash,
                root_spec_hash,
                ..
            } = fetch_remote_ref(base_url, &rproj, &rref, None)?
            else {
                return Err(format!("unexpected 304 fetching remote ref '{raw}'"));
            };
            crate::http_client::pull_cas_wavefront_checked(
                db,
                base_url,
                &commit_hash,
                &rproj,
                &ProofImportMode::VerifyEager,
                Some(&root_spec_hash),
                crate::http_client::MAX_PULL_BYTES,
            )?;
            let (root_spec_cas, commit_opt) = db
                .resolve_cas_to_spec(&commit_hash)
                .map_err(|e| e.to_string())?;
            return Ok(ParsedLayer::Spec {
                root_spec_cas,
                commit_hash: commit_opt,
                project_hint: rproj.clone(),
                ref_label: format!("remote:{rproj}/{rref}"),
                named_ref: None,
            });
        }
        if let Some((base_url, rest)) = trimmed.split_once("/v1/cas/") {
            let (alg_s, hex_s) = rest.split_once('/').ok_or_else(|| {
                format!("expected .../v1/cas/<alg>/<hex> in remote specifier '{raw}'")
            })?;
            let h = ContentHash::parse(&format!("{alg_s}:{hex_s}"))
                .map_err(|e| format!("invalid remote CAS URL '{raw}': {e}"))?;
            pull_cas_wavefront(db, base_url, &h, "remote", &ProofImportMode::VerifyEager)?;
            let (root_spec_cas, commit_opt) =
                db.resolve_cas_to_spec(&h).map_err(|e| e.to_string())?;
            return Ok(ParsedLayer::Spec {
                root_spec_cas,
                commit_hash: commit_opt,
                project_hint: "remote".into(),
                ref_label: format!("remote:@{}", h.short_hex()),
                named_ref: None,
            });
        }
        return Err(format!(
            "unsupported remote object URL '{raw}' (expected .../v1/refs/<proj>/<ref> or .../v1/cas/<alg>/<hex>)"
        ));
    }

    // 4. Local `.glam` file (`file:///...`, `*.glam`, or explicit `./`/`../`/`/` existing file)
    if let Some(file_path) = trimmed.strip_prefix("file://") {
        let src = fs::read_to_string(file_path)
            .map_err(|e| format!("failed reading layer file '{file_path}': {e}"))?;
        let doc = parse_tx_sexpr(&src)
            .map_err(|e| format!("layer file '{file_path}' parse error: {e}"))?;
        return Ok(ParsedLayer::Delta {
            delta: doc.delta,
            label: file_path.to_string(),
        });
    }
    if trimmed.ends_with(".glam")
        || ((trimmed.starts_with("./") || trimmed.starts_with("../") || trimmed.starts_with('/'))
            && Path::new(trimmed).is_file())
    {
        let src = fs::read_to_string(trimmed)
            .map_err(|e| format!("failed reading layer file '{trimmed}': {e}"))?;
        let doc =
            parse_tx_sexpr(&src).map_err(|e| format!("layer file '{trimmed}' parse error: {e}"))?;
        return Ok(ParsedLayer::Delta {
            delta: doc.delta,
            label: trimmed.to_string(),
        });
    }

    // 5. Local DB ref: `<project>/<ref>` or `<project>` (or `<ref>` under `default_project`)
    if let Some(def_proj) = default_project {
        let (proj, rname, ch) = db
            .resolve_target(def_proj, Some(trimmed))
            .map_err(|e| e.to_string())?;
        let (root_spec_cas, commit_opt) = db.resolve_cas_to_spec(&ch).map_err(|e| e.to_string())?;
        let named = (!rname.starts_with('@')).then(|| (proj.clone(), rname.clone()));
        return Ok(ParsedLayer::Spec {
            root_spec_cas,
            commit_hash: commit_opt,
            project_hint: proj,
            ref_label: rname,
            named_ref: named,
        });
    }

    let (proj, rname) = if let Some((p, r)) = trimmed.split_once('/') {
        (p.to_string(), r.to_string())
    } else {
        (trimmed.to_string(), "head".to_string())
    };
    let entry = db
        .get_ref(&proj, &rname)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("unknown ref: {proj}/{rname}"))?;
    let (root_spec_cas, commit_opt) = db
        .resolve_cas_to_spec(&entry.commit_hash)
        .map_err(|e| e.to_string())?;
    Ok(ParsedLayer::Spec {
        root_spec_cas,
        commit_hash: commit_opt,
        project_hint: proj.clone(),
        ref_label: rname.clone(),
        named_ref: Some((proj, rname)),
    })
}

/// Resolve a single specifier (with fallback `default_project` for bare ref names like `align-32`).
pub fn resolve_single_specifier(
    db: &GlamDb,
    default_project: &str,
    spec: &str,
) -> Result<ResolvedCliTarget, String> {
    let layer = parse_single_layer(db, spec, Some(default_project))?;
    compose_layers(db, vec![layer])
}

/// Resolve one or more `-p` or `-u` CLI layers plus an optional positional `<ref>` argument.
pub fn resolve_cli_layers(
    db: &GlamDb,
    specs: &[String],
    positional_ref: Option<&str>,
) -> Result<ResolvedCliTarget, String> {
    if specs.is_empty() {
        return Err("no project/profile specifier provided".into());
    }

    // Fast path: single plain project name (e.g. `-p main`) with optional positional `<ref>`
    // (`head`, `align-32`, `wip/agent-1`, `other/tag`, `@<hash>`, `(...)`, etc.).
    if specs.len() == 1 && is_plain_project_name(&specs[0]) {
        if let Some(pos) = positional_ref {
            return resolve_single_specifier(db, &specs[0], pos);
        }
        let layer = parse_single_layer(db, &specs[0], None)?;
        return compose_layers(db, vec![layer]);
    }

    let mut layers = Vec::with_capacity(specs.len() + usize::from(positional_ref.is_some()));
    for s in specs {
        layers.push(parse_single_layer(db, s, None)?);
    }
    if let Some(pos) = positional_ref {
        layers.push(parse_single_layer(db, pos, None)?);
    }
    compose_layers(db, layers)
}

fn compose_layers(db: &GlamDb, layers: Vec<ParsedLayer>) -> Result<ResolvedCliTarget, String> {
    if layers.is_empty() {
        return Err("cannot compose zero layers".into());
    }

    // Single pre-existing Spec/Commit layer: return directly without synthesizing a wrapper node!
    if layers.len() == 1
        && let ParsedLayer::Spec {
            root_spec_cas,
            commit_hash,
            project_hint,
            ref_label,
            named_ref,
        } = &layers[0]
    {
        return Ok(ResolvedCliTarget {
            project_label: project_hint.clone(),
            ref_label: ref_label.clone(),
            root_spec_cas: root_spec_cas.clone(),
            commit_hash: commit_hash.clone(),
            named_ref: named_ref.clone(),
        });
    }

    let mut store = SpecStore::new();
    let mut pending_parents: Vec<SpecHash> = Vec::new();
    let mut first_project: Option<String> = None;
    let mut labels: Vec<String> = Vec::new();

    for layer in layers {
        match layer {
            ParsedLayer::Spec {
                root_spec_cas,
                project_hint,
                ref_label,
                ..
            } => {
                if first_project.is_none() {
                    first_project = Some(project_hint);
                }
                labels.push(ref_label);
                let sh = db
                    .hydrate_spec_into(&root_spec_cas, &mut store)
                    .map_err(|e| e.to_string())?;
                pending_parents.push(sh);
            }
            ParsedLayer::Delta { delta, label } => {
                labels.push(label);
                let mut node = SpecNode::new();
                // Accumulated preceding layers become direct ancestors in right-to-left C3 order
                // so `:override` / `:remove` / `:extend` in this delta see them cleanly as ancestors.
                for p in pending_parents.drain(..).rev() {
                    node.parents.push(ParentEdge::static_parent(p));
                }
                apply_delta_parents(&mut node, delta);
                let sh = store.insert(node);
                pending_parents.push(sh);
            }
        }
    }

    let root_sh = if pending_parents.len() == 1 {
        pending_parents.into_iter().next().unwrap()
    } else {
        let mut comp = SpecNode::new();
        // Rightmost `-p`/`-u` layer takes highest C3 precedence (listed first in `parents`).
        for p in pending_parents.into_iter().rev() {
            comp.parents.push(ParentEdge::static_parent(p));
        }
        store.insert(comp)
    };

    // Persist anonymous composite SpecNode closure in `durable.sqlite` (NO named `refs` entry!).
    let root_spec_cas = db
        .put_spec_tree(&store, root_sh)
        .map_err(|e| e.to_string())?;

    let project_label = first_project.unwrap_or_else(|| "composite".into());
    let ref_label = format!("<composite:{}>", root_spec_cas.short_hex());
    Ok(ResolvedCliTarget {
        project_label,
        ref_label,
        root_spec_cas,
        commit_hash: None,
        named_ref: None,
    })
}

/// Extract the DB project prefix from a `-u` user specifier (e.g. `"alice"` or `"alice/head"`
/// -> `Some("alice")`; URLs, inline `glam:`/`(`, and `@alg:hex` hashes return `None`, `R2-S5-07`).
pub fn extract_user_project_prefix(spec: &str) -> Option<&str> {
    let s = spec.trim();
    if s.is_empty()
        || s.starts_with('(')
        || s.starts_with("glam:")
        || s.starts_with("http://")
        || s.starts_with("https://")
        || s.starts_with("file://")
        || s.starts_with('@')
        || s.starts_with("blake3-256:")
        || s.starts_with("sha256:")
        || s.ends_with(".glam")
        || s.starts_with("./")
        || s.starts_with("../")
        || s.starts_with('/')
    {
        return None;
    }
    let prefix = s.split_once('/').map(|(p, _)| p).unwrap_or(s);
    if is_plain_project_name(prefix) {
        Some(prefix)
    } else {
        None
    }
}

/// Read-only composition of `-u` user config layers purely in memory (ZERO writes to
/// `durable.sqlite`, safe for `GET`/`HEAD` requests in `http_server`, `R2-S5-Low18`).
pub fn resolve_user_config_readonly(
    db: &GlamDb,
    user_specs: &[String],
    pure: bool,
) -> Result<Option<ResolvedObject>, String> {
    if pure || user_specs.is_empty() {
        return Ok(None);
    }
    if user_specs.len() == 1
        && is_plain_project_name(&user_specs[0])
        && db
            .get_ref(&user_specs[0], "head")
            .map_err(|e| e.to_string())?
            .is_none()
    {
        return Ok(None);
    }
    let mut layers = Vec::with_capacity(user_specs.len());
    for s in user_specs {
        let trimmed = s.trim();
        // `R3-S5-L5`: read-only user config resolution (used by HTTP GET/HEAD handlers)
        // must never trigger remote HTTP pulls or persist envelopes into `durable.sqlite`.
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Err(format!(
                "remote HTTP(S) user config layer '{trimmed}' is forbidden in read-only mode (pull it locally first)"
            ));
        }
        layers.push(parse_single_layer(db, s, None)?);
    }
    let mut store = SpecStore::new();
    let mut pending_parents: Vec<SpecHash> = Vec::new();
    for layer in layers {
        match layer {
            ParsedLayer::Spec { root_spec_cas, .. } => {
                let sh = db
                    .hydrate_spec_into(&root_spec_cas, &mut store)
                    .map_err(|e| e.to_string())?;
                pending_parents.push(sh);
            }
            ParsedLayer::Delta { delta, .. } => {
                let mut node = SpecNode::new();
                for p in pending_parents.drain(..).rev() {
                    node.parents.push(ParentEdge::static_parent(p));
                }
                apply_delta_parents(&mut node, delta);
                hydrate_node_static_parents(db, &node, &mut store)?;
                let sh = store.insert(node);
                pending_parents.push(sh);
            }
        }
    }
    let root_sh = if pending_parents.len() == 1 {
        pending_parents.into_iter().next().unwrap()
    } else {
        let mut comp = SpecNode::new();
        for p in pending_parents.into_iter().rev() {
            comp.parents.push(ParentEdge::static_parent(p));
        }
        store.insert(comp)
    };
    let obj = glam_obj::resolve_object(&mut store, root_sh).map_err(|e| e.to_string())?;
    Ok(Some(obj))
}

/// Apply `replace_parents`, then `remove_parents`, then `add_parents` onto `node`
/// (matching `glam_db::vcs::apply_delta_to_spec`, `R19-S5-05`).
fn apply_delta_parents(node: &mut SpecNode, delta: SpecDelta) {
    if let Some(rp) = delta.replace_parents {
        node.parents = rp;
    }
    if !delta.remove_parents.is_empty() {
        node.parents.retain(|e| {
            !matches!(
                e,
                ParentEdge::Static { spec, .. } if delta.remove_parents.contains(spec)
            )
        });
    }
    node.parents.extend(delta.add_parents);
    node.clauses = delta.clauses;
}

fn hydrate_node_static_parents(
    db: &GlamDb,
    node: &SpecNode,
    store: &mut SpecStore,
) -> Result<(), String> {
    let mut refs = Vec::new();
    collect_static_spec_refs(node, &mut refs);
    for sh in refs {
        if store.get(&sh).is_none() {
            db.hydrate_spec_into(sh.as_content_hash(), store)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Resolve and compose `-u` user configuration layers (returning `Ok(None)` in `--pure` mode
/// or when a single default `user` profile has not been initialized yet).
pub fn resolve_user_config(
    db: &GlamDb,
    user_specs: &[String],
    pure: bool,
    require_present: bool,
) -> Result<Option<(String, ResolvedObject)>, String> {
    if pure || user_specs.is_empty() {
        return Ok(None);
    }
    // Only allow a missing single plain default user profile (e.g. `user/head` before `glam init`)
    // to return `Ok(None)`; propagate all DB, syntax, IO, and multi-layer errors loudly (AUD-078, R2-S5-Low18)!
    if !require_present
        && user_specs.len() == 1
        && is_plain_project_name(&user_specs[0])
        && db
            .get_ref(&user_specs[0], "head")
            .map_err(|e| e.to_string())?
            .is_none()
    {
        return Ok(None);
    }
    let target = resolve_cli_layers(db, user_specs, None)?;
    let obj = db
        .resolve_spec(&target.root_spec_cas)
        .map_err(|e| e.to_string())?;
    let label = if user_specs.len() == 1 && is_plain_project_name(&user_specs[0]) {
        format!("{}/head", user_specs[0])
    } else {
        format!("{}/{}", target.project_label, target.ref_label)
    };
    Ok(Some((label, obj)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam_hash::{ContentHash, Digest, SpecHash};
    use glam_obj::{EdgeMap, PathMap};

    #[test]
    fn audit_r19_s5_05_apply_delta_parents_order() {
        let p1 = SpecHash::from_content_hash(ContentHash::blake3(Digest::from_bytes([1; 32])));
        let p2 = SpecHash::from_content_hash(ContentHash::blake3(Digest::from_bytes([2; 32])));
        let fw = EdgeMap::unified(PathMap::identity().forbid_prefix(["secret"]));

        // 1. `remove_parents` BEFORE `add_parents` (re-adding `p1` with firewall edge map keeps it!)
        let mut node1 = SpecNode::new().with_parent(ParentEdge::static_parent(p1.clone()));
        apply_delta_parents(
            &mut node1,
            SpecDelta {
                remove_parents: vec![p1.clone()],
                add_parents: vec![ParentEdge::Static {
                    spec: p1.clone(),
                    edge_map: fw,
                }],
                ..SpecDelta::default()
            },
        );
        assert_eq!(
            node1.parents.len(),
            1,
            "R19-S5-05a: remove-parent + add-parent of same spec must keep newly added guarded edge"
        );

        // 2. `replace_parents` BEFORE `add_parents` (does not drop `add_parents`!)
        let mut node2 = SpecNode::new();
        apply_delta_parents(
            &mut node2,
            SpecDelta {
                replace_parents: Some(vec![ParentEdge::static_parent(p1)]),
                add_parents: vec![ParentEdge::static_parent(p2)],
                ..SpecDelta::default()
            },
        );
        assert_eq!(
            node2.parents.len(),
            2,
            "R19-S5-05b: replace-parents + add-parent must keep both P1 and P2"
        );
    }
}
