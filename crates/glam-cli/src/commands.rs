//! CLI command dispatcher shared by one-shot `glam` invocations, `META.user.cli.*` macros,
//! and the warm interactive `glam shell`.

use std::collections::BTreeSet;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use glam_db::{
    GlamDb, LandOutcome, LandPolicy, ProofImportMode, RefEntry, RefKind, RemoteRefEntry,
    eval_str_slot, format_term_brief, now_unix_s, seed_demo_projects,
};
use glam_eval::EvalConfig;
use glam_hash::ContentHash;
use glam_kernel::Term;
use glam_obj::{
    ClauseKind, ResolvedObject, ResolvedSlot, SlotBody, SlotClause, SlotPath, SpecDelta,
    blast_radius, parse_tx_sexpr, print_resolved_object, print_resolved_slot,
};

use crate::http_client::{RemoteRefStatus, fetch_remote_ref, pull_cas_wavefront};
use crate::http_server;
use crate::json;

#[derive(Clone, Debug)]
pub struct CliContext {
    pub home: PathBuf,
    pub project: String,
    pub user: String,
    pub pure: bool,
}

pub fn dispatch(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    // User-defined CLI macro syntax: `glam :<macro>` (explicitly disabled under `--pure`!).
    if let Some(macro_name) = cmd.strip_prefix(':') {
        return cmd_user_macro(ctx, macro_name);
    }

    match cmd {
        "init" => cmd_init(ctx),
        "seed-demo" => cmd_seed_demo(ctx),
        "project" => cmd_project(ctx, rest),
        "draft" => cmd_draft(ctx, rest),
        "edit" => cmd_edit(ctx, rest),
        "tx" => cmd_tx(ctx, rest),
        "land" => cmd_land(ctx, rest),
        "check" => cmd_check(ctx, rest),
        "eval" => cmd_eval(ctx, rest),
        "verify" => cmd_verify(ctx, rest),
        "mutate" => cmd_mutate(ctx, rest),
        "view" => cmd_view(ctx, rest),
        "query" => cmd_query(ctx, rest),
        "diff" => cmd_diff(ctx, rest),
        "extract" => cmd_extract(ctx, rest),
        "export" => cmd_export(ctx, rest),
        "import" => cmd_import(ctx, rest),
        "remote" => cmd_remote(ctx, rest),
        "pull" => cmd_pull(ctx, rest),
        "cache" => cmd_cache(ctx, rest),
        "shell" => cmd_shell(ctx),
        "serve" => cmd_serve(ctx, rest),
        other => Err(format!("unknown command '{other}' (run `glam help`)")),
    }
}

fn open_db(ctx: &CliContext) -> Result<GlamDb, String> {
    GlamDb::open(&ctx.home).map_err(|e| e.to_string())
}

fn cmd_init(ctx: &CliContext) -> Result<(), String> {
    let db = open_db(ctx)?;
    db.init_defaults_for(&ctx.project, &ctx.user)
        .map_err(|e| e.to_string())?;
    println!("Initialized glam store at {}", ctx.home.display());
    println!("  default project: {}/head", ctx.project);
    println!("  user profile:    {}/head", ctx.user);
    Ok(())
}

fn cmd_seed_demo(ctx: &CliContext) -> Result<(), String> {
    let db = open_db(ctx)?;
    let (c16, c32) = seed_demo_projects(&db).map_err(|e| e.to_string())?;
    println!("Seeded demo projects in {}", ctx.home.display());
    println!(
        "  main/head     -> {} (RV64I Scenario A+B, stack_align=16)",
        c16.short_hex()
    );
    println!(
        "  main/align-32 -> {} (deep override stack_align=32)",
        c32.short_hex()
    );
    println!("  user/head     -> starter CLI macros (`:smoke`, `:inspect`) & dark theme");
    Ok(())
}

fn cmd_project(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    match args.first().map(String::as_str) {
        None | Some("list") => {
            let projects = db.list_projects().map_err(|e| e.to_string())?;
            if projects.is_empty() {
                println!("(no projects — run `glam init` or `glam seed-demo`)");
            } else {
                for p in projects {
                    let refs = db.list_refs(Some(&p)).map_err(|e| e.to_string())?;
                    println!("{p:<16} ({} refs)", refs.len());
                }
            }
            Ok(())
        }
        Some("new") => {
            let name = args.get(1).ok_or_else(|| {
                "usage: glam project new <name> [--from <project/ref>]".to_string()
            })?;
            let from_commit = if let Some(idx) = args.iter().position(|a| a == "--from") {
                let src = args
                    .get(idx + 1)
                    .ok_or_else(|| "--from requires a ref".to_string())?;
                let (_, _, ch) = db
                    .resolve_target(&ctx.project, Some(src))
                    .map_err(|e| e.to_string())?;
                Some(ch)
            } else {
                None
            };
            let ch = db
                .create_project(name, from_commit)
                .map_err(|e| e.to_string())?;
            println!("Created project {name}/head -> {}", ch.short_hex());
            Ok(())
        }
        Some("refs") => {
            let proj = args.get(1).map(String::as_str);
            let refs = db.list_refs(proj).map_err(|e| e.to_string())?;
            for r in refs {
                let base_s = r
                    .base_commit
                    .as_ref()
                    .map(|b| format!(" base={}", b.short_hex()))
                    .unwrap_or_default();
                println!(
                    "{}/{:<18} {:<6} {}{}",
                    r.project,
                    r.ref_name,
                    r.kind.as_str(),
                    r.commit_hash.short_hex(),
                    base_s
                );
            }
            Ok(())
        }
        Some(other) => Err(format!("unknown project subcommand '{other}'")),
    }
}

fn cmd_draft(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    match args.first().map(String::as_str) {
        Some("open") => {
            let name = args
                .get(1)
                .ok_or_else(|| "usage: glam draft open <name> [--from <ref>]".to_string())?;
            let from_ref = args
                .iter()
                .position(|a| a == "--from")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str)
                .unwrap_or("head");
            let entry = db
                .open_draft(&ctx.project, name, from_ref)
                .map_err(|e| e.to_string())?;
            println!(
                "Opened draft {}/{} at {} (change_id={})",
                entry.project,
                entry.ref_name,
                entry.commit_hash.short_hex(),
                entry.change_id.as_deref().unwrap_or("-")
            );
            Ok(())
        }
        None | Some("list") => {
            let refs = db
                .list_refs(Some(&ctx.project))
                .map_err(|e| e.to_string())?;
            let mut found = 0;
            for r in refs.into_iter().filter(|r| r.kind == RefKind::Draft) {
                found += 1;
                println!(
                    "{}/{:<20} tip={} base={}",
                    r.project,
                    r.ref_name,
                    r.commit_hash.short_hex(),
                    r.base_commit
                        .as_ref()
                        .map(ContentHash::short_hex)
                        .unwrap_or_else(|| "-".into())
                );
            }
            if found == 0 {
                println!("(no active drafts in project '{}')", ctx.project);
            }
            Ok(())
        }
        Some("drop") => {
            let name = args
                .get(1)
                .ok_or_else(|| "usage: glam draft drop <name>".to_string())?;
            if db
                .drop_draft(&ctx.project, name)
                .map_err(|e| e.to_string())?
            {
                println!("Dropped draft {name} in project {}", ctx.project);
            } else {
                println!("Draft {name} not found in project {}", ctx.project);
            }
            Ok(())
        }
        Some(other) => Err(format!("unknown draft subcommand '{other}'")),
    }
}

fn cmd_edit(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let target = args
        .first()
        .ok_or_else(|| {
            "usage: glam edit <ref> --set-u64|--override-u64|--replace-u64|--set-str|--override-str <slot> <val> [-m <msg>]".to_string()
        })?;
    let (proj, ref_name, _) = db
        .resolve_target(&ctx.project, Some(target))
        .map_err(|e| e.to_string())?;

    let mut clauses = Vec::new();
    let mut message = String::from("structured edit");
    let mut author = String::from("cli");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--set-u64" => {
                let slot = parse_slot_arg(args.get(i + 1))?;
                let val: u64 = args
                    .get(i + 2)
                    .ok_or("missing u64 value")?
                    .parse()
                    .map_err(|_| "invalid u64 value")?;
                clauses.push(SlotClause::new(
                    slot,
                    ClauseKind::Introduce {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(Term::u64_val(val), vec![]),
                    },
                ));
                i += 3;
            }
            "--override-u64" => {
                let slot = parse_slot_arg(args.get(i + 1))?;
                let val: u64 = args
                    .get(i + 2)
                    .ok_or("missing u64 value")?
                    .parse()
                    .map_err(|_| "invalid u64 value")?;
                clauses.push(SlotClause::new(
                    slot,
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(Term::u64_val(val), vec![]),
                        uses_prior: false,
                    },
                ));
                i += 3;
            }
            "--replace-u64" => {
                let slot = parse_slot_arg(args.get(i + 1))?;
                let val: u64 = args
                    .get(i + 2)
                    .ok_or("missing u64 value")?
                    .parse()
                    .map_err(|_| "invalid u64 value")?;
                clauses.push(SlotClause::new(
                    slot,
                    ClauseKind::Replace {
                        contract: Term::u64_ty(),
                        body: SlotBody::term(Term::u64_val(val), vec![]),
                    },
                ));
                i += 3;
            }
            "--set-str" => {
                let slot = parse_slot_arg(args.get(i + 1))?;
                let val = args.get(i + 2).ok_or("missing string value")?.clone();
                clauses.push(SlotClause::new(
                    slot,
                    ClauseKind::Introduce {
                        contract: Term::StrTy,
                        body: SlotBody::term(Term::StrVal(val), vec![]),
                    },
                ));
                i += 3;
            }
            "--override-str" => {
                let slot = parse_slot_arg(args.get(i + 1))?;
                let val = args.get(i + 2).ok_or("missing string value")?.clone();
                clauses.push(SlotClause::new(
                    slot,
                    ClauseKind::Override {
                        contract: None,
                        body: SlotBody::term(Term::StrVal(val), vec![]),
                        uses_prior: false,
                    },
                ));
                i += 3;
            }
            "-m" | "--message" => {
                message = args.get(i + 1).ok_or("missing message")?.clone();
                i += 2;
            }
            "--author" => {
                author = args.get(i + 1).ok_or("missing author")?.clone();
                i += 2;
            }
            other => return Err(format!("unknown edit flag '{other}'")),
        }
    }
    if clauses.is_empty() {
        return Err("edit requires at least one slot mutation flag".into());
    }
    let delta = SpecDelta {
        clauses,
        ..Default::default()
    };
    let new_c = db
        .commit_delta_on_ref(&proj, &ref_name, delta, &author, &message)
        .map_err(|e| e.to_string())?;
    println!(
        "Committed {proj}/{ref_name} -> {} ({message})",
        new_c.short_hex()
    );
    Ok(())
}

fn cmd_tx(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let mut into_override: Option<String> = None;
    let mut expect_base_override: Option<String> = None;
    let mut msg_override: Option<String> = None;
    let mut author_override: Option<String> = None;
    let mut source_arg: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => i += 1,
            "--into" => {
                into_override = Some(args.get(i + 1).ok_or("--into requires a ref")?.clone());
                i += 2;
            }
            "--expect-base" => {
                expect_base_override = Some(
                    args.get(i + 1)
                        .ok_or("--expect-base requires a commit hash")?
                        .clone(),
                );
                i += 2;
            }
            "-m" | "--message" => {
                msg_override = Some(args.get(i + 1).ok_or("-m requires a message")?.clone());
                i += 2;
            }
            "--author" => {
                author_override = Some(args.get(i + 1).ok_or("--author requires a name")?.clone());
                i += 2;
            }
            "-e" | "--expr" => {
                let expr = args
                    .get(i + 1)
                    .ok_or("-e requires an S-expression")?
                    .clone();
                return exec_tx(
                    ctx,
                    &db,
                    &expr,
                    into_override,
                    expect_base_override,
                    msg_override,
                    author_override,
                    json_mode,
                );
            }
            other => {
                if source_arg.is_none() {
                    source_arg = Some(other.to_string());
                    i += 1;
                } else {
                    return Err(format!("unexpected tx argument '{other}'"));
                }
            }
        }
    }

    let raw_src = match source_arg.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| e.to_string())?;
            buf
        }
        Some(path) => fs::read_to_string(path).map_err(|e| format!("read '{path}': {e}"))?,
    };

    exec_tx(
        ctx,
        &db,
        &raw_src,
        into_override,
        expect_base_override,
        msg_override,
        author_override,
        json_mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_tx(
    ctx: &CliContext,
    db: &GlamDb,
    raw_src: &str,
    into_override: Option<String>,
    expect_base_override: Option<String>,
    msg_override: Option<String>,
    author_override: Option<String>,
    json_mode: bool,
) -> Result<(), String> {
    let doc = parse_tx_sexpr(raw_src).map_err(|e| format!("tx parse error: {e}"))?;
    let target = into_override
        .or(doc.into)
        .unwrap_or_else(|| "head".to_string());
    let (proj, ref_name, _) = db
        .resolve_target(&ctx.project, Some(&target))
        .map_err(|e| e.to_string())?;
    let expect_base = match expect_base_override.or(doc.expect_base) {
        Some(raw) => Some(ContentHash::parse(&raw).map_err(|e| e.to_string())?),
        None => None,
    };
    let author = author_override
        .or(doc.author)
        .unwrap_or_else(|| "tx".into());
    let message = msg_override
        .or(doc.message)
        .unwrap_or_else(|| "S-expr transaction".into());
    let clauses_count = doc.delta.clauses.len();
    let new_c = db
        .commit_delta_on_ref_expect_base(
            &proj,
            &ref_name,
            expect_base.as_ref(),
            doc.delta,
            &author,
            &message,
        )
        .map_err(|e| e.to_string())?;
    if json_mode {
        println!(
            "{{\"status\":\"ok\",\"project\":{},\"ref\":{},\"commit\":{},\"clauses\":{},\"message\":{}}}",
            json::escape(&proj),
            json::escape(&ref_name),
            json::escape(&new_c.to_uri_string()),
            clauses_count,
            json::escape(&message)
        );
    } else {
        println!(
            "Committed tx {proj}/{ref_name} -> {} ({clauses_count} clauses: {message})",
            new_c.short_hex()
        );
    }
    Ok(())
}

fn cmd_land(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let draft = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| {
            "usage: glam land <draft> [--into <target-ref>] [--policy auto-rebase|tier1|strict-cas] [--json]"
                .to_string()
        })?;
    let target = args
        .iter()
        .position(|a| a == "--into")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("head");
    let policy = match args
        .iter()
        .position(|a| a == "--policy")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
    {
        None | Some("auto-rebase") => LandPolicy::AutoRebase,
        Some("tier1") => LandPolicy::Tier1Only,
        Some("strict-cas") => LandPolicy::StrictCas,
        Some(other) => return Err(format!("unknown policy '{other}'")),
    };

    let outcome = db
        .land_draft(&ctx.project, draft, target, policy)
        .map_err(|e| e.to_string())?;
    match outcome {
        LandOutcome::FastForward { new_commit } => {
            if json_mode {
                println!(
                    "{{\"outcome\":\"fast_forward\",\"project\":{},\"target\":{},\"commit\":{}}}",
                    json::escape(&ctx.project),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string())
                );
            } else {
                println!(
                    "[fast-forward] {}/{target} -> {}",
                    ctx.project,
                    new_commit.short_hex()
                );
            }
            Ok(())
        }
        LandOutcome::Tier1Commuted {
            new_commit,
            rebased_onto,
            reused_proofs,
        } => {
            if json_mode {
                println!(
                    "{{\"outcome\":\"tier1_commuted\",\"project\":{},\"target\":{},\"commit\":{},\"rebased_onto\":{},\"reused_proofs\":{reused_proofs}}}",
                    json::escape(&ctx.project),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string()),
                    json::escape(&rebased_onto.to_uri_string())
                );
            } else {
                println!(
                    "[tier-1 commuted] {}/{target} -> {} (rebased onto {}, proofs_reused={reused_proofs})",
                    ctx.project,
                    new_commit.short_hex(),
                    rebased_onto.short_hex()
                );
            }
            Ok(())
        }
        LandOutcome::Tier2Reverified {
            new_commit,
            rebased_onto,
            changed_deps,
            rechecked_slots,
        } => {
            let deps: Vec<String> = changed_deps.iter().map(SlotPath::to_dotted).collect();
            if json_mode {
                println!(
                    "{{\"outcome\":\"tier2_reverified\",\"project\":{},\"target\":{},\"commit\":{},\"rebased_onto\":{},\"changed_deps\":{},\"rechecked_slots\":{rechecked_slots}}}",
                    json::escape(&ctx.project),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string()),
                    json::escape(&rebased_onto.to_uri_string()),
                    json::str_array(&deps)
                );
            } else {
                println!(
                    "[tier-2 re-verified] {}/{target} -> {} (onto {}, changed_deps=[{}], rechecked={rechecked_slots})",
                    ctx.project,
                    new_commit.short_hex(),
                    rebased_onto.short_hex(),
                    deps.join(", ")
                );
            }
            Ok(())
        }
        LandOutcome::Tier2VerificationFailed {
            target_head,
            changed_deps,
            error,
        } => {
            let deps: Vec<String> = changed_deps.iter().map(SlotPath::to_dotted).collect();
            if json_mode {
                println!(
                    "{{\"outcome\":\"tier2_failed\",\"target_head\":{},\"changed_deps\":{},\"error\":{}}}",
                    json::escape(&target_head.to_uri_string()),
                    json::str_array(&deps),
                    json::escape(&error)
                );
            }
            Err(format!(
                "[tier-2 REJECTED] target={} changed_deps=[{}]: {error}",
                target_head.short_hex(),
                deps.join(", ")
            ))
        }
        LandOutcome::Tier3WriteConflict {
            target_head,
            details,
            ..
        } => {
            if json_mode {
                let items: Vec<String> = details
                    .iter()
                    .map(|d| {
                        format!(
                            "{{\"path\":{},\"base\":{},\"ours\":{},\"theirs\":{}}}",
                            json::escape(&d.path.to_dotted()),
                            json::escape(&d.base_repr),
                            json::escape(&d.ours_repr),
                            json::escape(&d.theirs_repr)
                        )
                    })
                    .collect();
                println!(
                    "{{\"outcome\":\"tier3_conflict\",\"target_head\":{},\"conflicts\":[{}]}}",
                    json::escape(&target_head.to_uri_string()),
                    items.join(",")
                );
            }
            let mut msg = format!(
                "[tier-3 WRITE CONFLICT] against target {}:\n",
                target_head.short_hex()
            );
            for d in details {
                msg.push_str(&format!(
                    "  slot {}: base={} | ours={} | theirs={}\n",
                    d.path, d.base_repr, d.ours_repr, d.theirs_repr
                ));
            }
            Err(msg)
        }
        LandOutcome::StrictCasMismatch { expected, actual } => {
            if json_mode {
                println!(
                    "{{\"outcome\":\"strict_cas_mismatch\",\"expected\":{},\"actual\":{}}}",
                    json::escape(&expected.to_uri_string()),
                    json::escape(&actual.to_uri_string())
                );
            }
            Err(format!(
                "[strict-cas MISMATCH] expected {}, actual {}",
                expected.short_hex(),
                actual.short_hex()
            ))
        }
    }
}

fn cmd_check(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let target = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(String::as_str);
    let (proj, ref_name, commit_h) = db
        .resolve_target(&ctx.project, target)
        .map_err(|e| e.to_string())?;
    let rn = if ref_name.starts_with('@') {
        None
    } else {
        Some(ref_name.as_str())
    };
    let rep = match db.check_commit(&commit_h, &proj, rn) {
        Ok(r) => r,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"commit\":{},\"error\":{}}}",
                    json::escape(&proj),
                    json::escape(&ref_name),
                    json::escape(&commit_h.to_uri_string()),
                    json::escape(&e.to_string())
                );
            }
            return Err(e.to_string());
        }
    };
    if json_mode {
        let abs: Vec<String> = rep
            .resolved
            .unfulfilled_abstracts
            .iter()
            .map(SlotPath::to_dotted)
            .collect();
        println!(
            "{{\"status\":\"ok\",\"project\":{},\"ref\":{},\"commit\":{},\"checked_slots\":{},\"cached_slots\":{},\"total_slots\":{},\"unfulfilled_abstracts\":{}}}",
            json::escape(&proj),
            json::escape(&ref_name),
            json::escape(&commit_h.to_uri_string()),
            rep.checked_slots,
            rep.cached_slots,
            rep.resolved.slots.len(),
            json::str_array(&abs)
        );
    } else {
        println!(
            "OK {proj}/{ref_name} ({}): checked={}, cached={}, slots={}, unfulfilled_abstracts={}",
            commit_h.short_hex(),
            rep.checked_slots,
            rep.cached_slots,
            rep.resolved.slots.len(),
            rep.resolved.unfulfilled_abstracts.len()
        );
    }
    Ok(())
}

fn cmd_eval(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let threads = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok());
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--threads" {
            i += 2;
            continue;
        }
        if args[i] == "--json" {
            i += 1;
            continue;
        }
        pos.push(args[i].as_str());
        i += 1;
    }
    let (target_ref, slot_arg) = match pos.as_slice() {
        [slot] => (None, *slot),
        [r, slot] => (Some(*r), *slot),
        _ => return Err("usage: glam eval [<ref>] <slot> [--threads N] [--json]".into()),
    };
    let (proj, ref_name, commit_h) = db
        .resolve_target(&ctx.project, target_ref)
        .map_err(|e| e.to_string())?;
    let mut cfg = EvalConfig::default();
    if let Some(t) = threads {
        cfg.threads = t.max(1);
    }
    let sp = SlotPath::from_dotted(slot_arg);
    let val = db
        .eval_commit_slot(&commit_h, &sp, cfg)
        .map_err(|e| e.to_string())?;
    if json_mode {
        println!(
            "{{\"status\":\"ok\",\"project\":{},\"ref\":{},\"slot\":{},\"value\":{},\"value_hash\":{}}}",
            json::escape(&proj),
            json::escape(&ref_name),
            json::escape(&sp.to_dotted()),
            json::escape(&val.to_string()),
            json::escape(&val.content_hash().to_hex())
        );
    } else {
        println!(
            "{proj}/{ref_name} :: {} = {val}  (hash={})",
            sp.to_dotted(),
            val.content_hash().short_hex()
        );
    }
    Ok(())
}

fn cmd_verify(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let target = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(String::as_str);
    let (proj, ref_name, commit_h) = db
        .resolve_target(&ctx.project, target)
        .map_err(|e| e.to_string())?;
    let (rep, wits, align) = match db.verify_commit_hoare(&commit_h, &proj) {
        Ok(x) => x,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"error\":{}}}",
                    json::escape(&proj),
                    json::escape(&ref_name),
                    json::escape(&e.to_string())
                );
            }
            return Err(e.to_string());
        }
    };
    if json_mode {
        let certs: Vec<String> = rep
            .certificates
            .iter()
            .map(|c| {
                format!(
                    "{{\"goal\":{},\"backend\":{},\"trace\":{}}}",
                    json::escape(&c.goal_hash.to_string()),
                    json::escape(&c.backend),
                    json::escape(&c.witness_trace)
                )
            })
            .collect();
        println!(
            "{{\"status\":\"verified\",\"project\":{},\"ref\":{},\"stack_align\":{align},\"solved\":{},\"cached\":{},\"witnesses\":{},\"certificates\":[{}]}}",
            json::escape(&proj),
            json::escape(&ref_name),
            rep.solved_count,
            rep.cached_count,
            wits.len(),
            certs.join(",")
        );
    } else {
        println!(
            "VERIFIED {proj}/{ref_name} (stack_align={align}): solved={}, cached={}, total_certs={}, witnesses={}",
            rep.solved_count,
            rep.cached_count,
            rep.certificates.len(),
            wits.len()
        );
    }
    Ok(())
}

fn cmd_mutate(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let timeout_ms: u64 = args
        .iter()
        .position(|a| a == "--timeout-ms")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let target = args
        .first()
        .filter(|s| !s.starts_with("--"))
        .map(String::as_str);
    let (proj, ref_name, commit_h) = db
        .resolve_target(&ctx.project, target)
        .map_err(|e| e.to_string())?;
    let rep = db
        .mutate_commit_laws(&commit_h, &proj, Duration::from_millis(timeout_ms))
        .map_err(|e| e.to_string())?;
    if json_mode {
        let items: Vec<String> = rep
            .results
            .iter()
            .map(|(n, o)| {
                format!(
                    "{{\"name\":{},\"outcome\":{}}}",
                    json::escape(n),
                    json::escape(&format!("{o:?}"))
                )
            })
            .collect();
        println!(
            "{{\"status\":{},\"project\":{},\"ref\":{},\"killed\":{},\"timed_out\":{},\"survived\":{},\"cached\":{},\"elapsed_ms\":{:.2},\"results\":[{}]}}",
            json::escape(if rep.all_caught() { "ok" } else { "survived" }),
            json::escape(&proj),
            json::escape(&ref_name),
            rep.killed,
            rep.timed_out,
            rep.survived,
            rep.cached,
            rep.elapsed_ms,
            items.join(",")
        );
    } else {
        println!(
            "MUTATE {proj}/{ref_name}: killed={}, timed_out={}, survived={}, cached={} ({:.2} ms)",
            rep.killed, rep.timed_out, rep.survived, rep.cached, rep.elapsed_ms
        );
        for (name, outcome) in &rep.results {
            println!("  - {name:<24} {outcome:?}");
        }
    }
    if !rep.all_caught() {
        return Err(format!("{} mutant(s) survived!", rep.survived));
    }
    Ok(())
}

fn cmd_view(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let html_mode = args.iter().any(|a| a == "--html");
    let src_mode = args.iter().any(|a| a == "--src");
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (proj, ref_name, commit_h) = db
        .resolve_target(&ctx.project, pos.first().map(|s| s.as_str()))
        .map_err(|e| e.to_string())?;
    let commit = db.get_commit(&commit_h).map_err(|e| e.to_string())?;
    let obj = db.resolve_commit(&commit_h).map_err(|e| e.to_string())?;

    if src_mode {
        if let Some(slot_arg) = pos.get(1) {
            let sp = SlotPath::new(slot_arg.split('.'));
            let Some(slot) = obj.slots.get(&sp) else {
                return Err(format!("slot '{slot_arg}' not found in {proj}/{ref_name}"));
            };
            let known: BTreeSet<SlotPath> = obj.slots.keys().cloned().collect();
            println!("{}", print_resolved_slot(&sp, slot, &known));
        } else {
            println!("{}", print_resolved_object(&obj));
        }
        return Ok(());
    }

    // Interactive `<user>/head` composition for view styling (strictly skipped under `--pure`!).
    let user_style = if !ctx.pure {
        db.get_ref(&ctx.user, "head")
            .ok()
            .flatten()
            .and_then(|r| db.resolve_commit(&r.commit_hash).ok())
            .and_then(|u| get_str_slot(&u, &["META", "user", "view", "asm_regs"]))
    } else {
        None
    };

    if let Some(slot_arg) = pos.get(1) {
        let sp = SlotPath::new(slot_arg.split('.'));
        let Some(slot) = obj.slots.get(&sp) else {
            return Err(format!("slot '{slot_arg}' not found in {proj}/{ref_name}"));
        };
        print_slot_detail(&sp, slot);
        return Ok(());
    }

    if html_mode {
        if let Some(raw_html) = get_str_slot(&obj, &["META", "view", "html"]) {
            println!("{raw_html}");
        } else {
            println!("<!-- no META.view.html slot; fallback structural view -->");
            println!("<h1>{proj}/{ref_name}</h1>");
        }
        return Ok(());
    }

    println!("=== {proj}/{ref_name} ({}) ===", commit_h.short_hex());
    println!("Message: {}", commit.message);
    if let Some(s) = get_str_slot(&obj, &["META", "doc", "summary"]) {
        println!("Summary: {s}");
    }
    if let Some(t) = get_str_slot(&obj, &["META", "doc", "tags"]) {
        println!("Tags:    {t}");
    }
    if let Some(style) = user_style {
        println!("View:    {}/head active (asm_regs={style})", ctx.user);
    } else {
        println!("View:    pure mode ({}/head disabled)", ctx.user);
    }
    println!(
        "MRO:     {} ancestors | Slots: {} | Unfulfilled abstracts: {}",
        obj.mro.len(),
        obj.slots.len(),
        obj.unfulfilled_abstracts.len()
    );
    for (p, slot) in &obj.slots {
        println!(
            "  {:<24} iface={} impl={}  {}",
            p.to_dotted(),
            slot.interface_hash().short_hex(),
            slot.impl_hash()
                .map(|h| h.short_hex())
                .unwrap_or_else(|| "abstract    ".into()),
            summarize_slot(slot)
        );
    }
    Ok(())
}

fn cmd_query(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let pos: Vec<&str> = args
        .iter()
        .filter(|a| a.as_str() != "--json")
        .map(String::as_str)
        .collect();
    match pos.first().copied() {
        Some("spec-hash") => {
            let (proj, ref_name, ch) = db
                .resolve_target(&ctx.project, pos.get(1).copied())
                .map_err(|e| e.to_string())?;
            let obj = db.resolve_commit(&ch).map_err(|e| e.to_string())?;
            if json_mode {
                println!(
                    "{{\"project\":{},\"ref\":{},\"commit\":{},\"spec_hash\":{}}}",
                    json::escape(&proj),
                    json::escape(&ref_name),
                    json::escape(&ch.to_uri_string()),
                    json::escape(&obj.root_spec.to_string())
                );
            } else {
                println!("{}", obj.root_spec);
            }
            Ok(())
        }
        Some("slots") => {
            let (proj, ref_name, ch) = db
                .resolve_target(&ctx.project, pos.get(1).copied())
                .map_err(|e| e.to_string())?;
            let obj = db.resolve_commit(&ch).map_err(|e| e.to_string())?;
            if json_mode {
                let items: Vec<String> = obj
                    .slots
                    .iter()
                    .map(|(p, s)| {
                        format!(
                            "{{\"path\":{},\"interface_hash\":{},\"impl_hash\":{},\"summary\":{}}}",
                            json::escape(&p.to_dotted()),
                            json::escape(&s.interface_hash().to_string()),
                            json::opt_str(s.impl_hash().map(|h| h.to_string()).as_deref()),
                            json::escape(&summarize_slot(s))
                        )
                    })
                    .collect();
                println!(
                    "{{\"project\":{},\"ref\":{},\"commit\":{},\"slots\":[{}]}}",
                    json::escape(&proj),
                    json::escape(&ref_name),
                    json::escape(&ch.to_uri_string()),
                    items.join(",")
                );
            } else {
                println!("Slots in {proj}/{ref_name} ({}):", ch.short_hex());
                for (p, slot) in &obj.slots {
                    println!("  {:<24} {}", p.to_dotted(), summarize_slot(slot));
                }
            }
            Ok(())
        }
        Some("mro") => {
            let (proj, ref_name, ch) = db
                .resolve_target(&ctx.project, pos.get(1).copied())
                .map_err(|e| e.to_string())?;
            let obj = db.resolve_commit(&ch).map_err(|e| e.to_string())?;
            if json_mode {
                let items: Vec<String> = obj
                    .mro
                    .iter()
                    .map(|ms| {
                        format!(
                            "{{\"spec\":{},\"edge_map\":{}}}",
                            json::escape(&ms.spec.to_string()),
                            json::escape(&format!("{:?}", ms.edge_map))
                        )
                    })
                    .collect();
                println!(
                    "{{\"project\":{},\"ref\":{},\"mro\":[{}]}}",
                    json::escape(&proj),
                    json::escape(&ref_name),
                    items.join(",")
                );
            } else {
                println!("C3 MRO for {proj}/{ref_name}:");
                for (i, ms) in obj.mro.iter().enumerate() {
                    println!(
                        "  [{i}] spec={} edge_map={:?}",
                        ms.spec.short_hex(),
                        ms.edge_map
                    );
                }
            }
            Ok(())
        }
        Some("footprint") => {
            let slot_str = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query footprint <slot> [<ref>] [--json]")?;
            let (_, _, ch) = db
                .resolve_target(&ctx.project, pos.get(2).copied())
                .map_err(|e| e.to_string())?;
            let obj = db.resolve_commit(&ch).map_err(|e| e.to_string())?;
            let sp = SlotPath::new(slot_str.split('.'));
            let slot = obj
                .slots
                .get(&sp)
                .ok_or_else(|| format!("slot '{slot_str}' not found"))?;
            let deps: Vec<String> = slot.all_deps().iter().map(|d| format!("{d:?}")).collect();
            if json_mode {
                println!(
                    "{{\"slot\":{},\"interface_hash\":{},\"impl_hash\":{},\"deps\":{}}}",
                    json::escape(slot_str),
                    json::escape(&slot.interface_hash().to_string()),
                    json::opt_str(slot.impl_hash().map(|h| h.to_string()).as_deref()),
                    json::str_array(&deps)
                );
            } else {
                println!(
                    "Footprint of {slot_str} (iface={}, impl={}):",
                    slot.interface_hash().short_hex(),
                    slot.impl_hash()
                        .map(|h| h.short_hex())
                        .unwrap_or_else(|| "-".into())
                );
                for dep in &deps {
                    println!("  - {dep}");
                }
            }
            Ok(())
        }
        Some("blast") => {
            let slot_str = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query blast <slot> [<ref>] [--json]")?;
            let (_, _, ch) = db
                .resolve_target(&ctx.project, pos.get(2).copied())
                .map_err(|e| e.to_string())?;
            let obj = db.resolve_commit(&ch).map_err(|e| e.to_string())?;
            let sp = SlotPath::new(slot_str.split('.'));
            let (iface_deps, impl_deps) = blast_radius(&obj, &sp);
            let if_s: Vec<String> = iface_deps.iter().map(SlotPath::to_dotted).collect();
            let im_s: Vec<String> = impl_deps.iter().map(SlotPath::to_dotted).collect();
            if json_mode {
                println!(
                    "{{\"slot\":{},\"interface_dependents\":{},\"impl_dependents\":{}}}",
                    json::escape(slot_str),
                    json::str_array(&if_s),
                    json::str_array(&im_s)
                );
            } else {
                println!("Blast radius for '{slot_str}':");
                println!("  Interface dependents ({}): {:?}", if_s.len(), if_s);
                println!("  Impl dependents ({}):      {:?}", im_s.len(), im_s);
            }
            Ok(())
        }
        Some("search") => {
            let q = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query search <text> [--json]")?;
            let hits = db.search_discovery(q, None).map_err(|e| e.to_string())?;
            if json_mode {
                let items: Vec<String> = hits
                    .iter()
                    .map(|h| {
                        format!(
                            "{{\"project\":{},\"ref\":{},\"slot\":{},\"contract\":{},\"summary\":{}}}",
                            json::escape(&h.project),
                            json::escape(&h.ref_name),
                            json::escape(&h.slot_path),
                            json::escape(&h.contract_repr),
                            json::escape(&h.doc_summary)
                        )
                    })
                    .collect();
                println!(
                    "{{\"query\":{},\"hits\":[{}]}}",
                    json::escape(q),
                    items.join(",")
                );
            } else if hits.is_empty() {
                println!("(no matches for '{q}' — run `glam check` to index refs)");
            } else {
                for h in hits {
                    println!(
                        "{}/{} :: {:<22} [{}] {}",
                        h.project, h.ref_name, h.slot_path, h.contract_repr, h.doc_summary
                    );
                }
            }
            Ok(())
        }
        _ => Err("usage: glam query slots|mro|footprint|blast|search ... [--json]".into()),
    }
}

fn cmd_diff(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let json_mode = args.iter().any(|a| a == "--json");
    let pos: Vec<&str> = args
        .iter()
        .filter(|a| a.as_str() != "--json")
        .map(String::as_str)
        .collect();
    let a = pos
        .first()
        .copied()
        .ok_or("usage: glam diff <ref-a> <ref-b> [--json]")?;
    let b = pos
        .get(1)
        .copied()
        .ok_or("usage: glam diff <ref-a> <ref-b> [--json]")?;
    let (pa, ra, cha) = db
        .resolve_target(&ctx.project, Some(a))
        .map_err(|e| e.to_string())?;
    let (pb, rb, chb) = db
        .resolve_target(&ctx.project, Some(b))
        .map_err(|e| e.to_string())?;
    let diffs = db.semantic_diff(&cha, &chb).map_err(|e| e.to_string())?;
    if json_mode {
        let items: Vec<String> = diffs
            .iter()
            .map(|d| {
                format!(
                    "{{\"path\":{},\"kind\":{}}}",
                    json::escape(&d.path.to_dotted()),
                    json::escape(d.kind.label())
                )
            })
            .collect();
        println!(
            "{{\"from\":{},\"to\":{},\"changes\":[{}]}}",
            json::escape(&format!("{pa}/{ra}")),
            json::escape(&format!("{pb}/{rb}")),
            items.join(",")
        );
    } else {
        println!(
            "Semantic diff {pa}/{ra} ({}) -> {pb}/{rb} ({}): {} change(s)",
            cha.short_hex(),
            chb.short_hex(),
            diffs.len()
        );
        for d in diffs {
            println!("  [{:<18}] {}", d.kind.label(), d.path.to_dotted());
        }
    }
    Ok(())
}

fn cmd_extract(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let out_idx = args
        .iter()
        .position(|a| a == "-o" || a == "--out")
        .ok_or("usage: glam extract [<ref>] -o <out-dir>")?;
    let out_dir = PathBuf::from(args.get(out_idx + 1).ok_or("missing output directory")?);
    let target = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(String::as_str);
    let (proj, ref_name, ch) = db
        .resolve_target(&ctx.project, target)
        .map_err(|e| e.to_string())?;
    // Strictly pure extraction: never touches `user/head`!
    let (bin_hash, files) = db
        .extract_pure_artifacts(&ch, &proj, &out_dir)
        .map_err(|e| e.to_string())?;
    println!(
        "Extracted pure reproducible artifacts for {proj}/{ref_name} (binary_blake3={bin_hash}):"
    );
    for f in files {
        println!("  {}", f.display());
    }
    Ok(())
}

fn cmd_export(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let with_proofs = args.iter().any(|a| a == "--with-proofs");
    let out_idx = args
        .iter()
        .position(|a| a == "-o" || a == "--out")
        .ok_or("usage: glam export [<ref>] -o <file.glam> [--with-proofs]")?;
    let out_path = Path::new(args.get(out_idx + 1).ok_or("missing output file")?);
    let target = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(String::as_str);
    let (proj, ref_name, ch) = db
        .resolve_target(&ctx.project, target)
        .map_err(|e| e.to_string())?;
    let (bytes, sum) = db
        .export_bundle(&proj, &ref_name, &ch, with_proofs)
        .map_err(|e| e.to_string())?;
    fs::write(out_path, &bytes).map_err(|e| e.to_string())?;
    println!(
        "Exported glam-bundle-v1 -> {} ({} bytes, {} envelopes, {} witnesses, root={})",
        out_path.display(),
        sum.bytes,
        sum.envelopes,
        sum.witnesses,
        sum.root_hash.short_hex()
    );
    Ok(())
}

fn cmd_import(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let path = args.first().ok_or(
        "usage: glam import <file.glam> [--as <project/ref>] [--lazy-proofs | --trust-proofs]",
    )?;
    let lazy = args.iter().any(|a| a == "--lazy-proofs");
    let trust = args.iter().any(|a| a == "--trust-proofs");
    let mode = if trust {
        ProofImportMode::TrustExternal("cli:--trust-proofs".into())
    } else if lazy {
        ProofImportMode::Lazy
    } else {
        ProofImportMode::VerifyEager
    };
    let as_override = args
        .iter()
        .position(|a| a == "--as")
        .and_then(|i| args.get(i + 1))
        .map(|s| match s.split_once('/') {
            Some((p, r)) => (p, r),
            None => (s.as_str(), "head"),
        });
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let sum = db
        .import_bundle(&bytes, as_override, &mode)
        .map_err(|e| e.to_string())?;
    println!(
        "Imported {path}: envelopes={}, verified_locally={}, unverified_candidates={}, trusted_externally={}",
        sum.envelopes_imported,
        sum.proofs_verified_locally,
        sum.proofs_marked_unverified,
        sum.proofs_trusted_externally
    );
    Ok(())
}

fn cmd_remote(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    match args.first().map(String::as_str) {
        Some("add") => {
            let name = args.get(1).ok_or("usage: glam remote add <name> <url>")?;
            let url = args.get(2).ok_or("usage: glam remote add <name> <url>")?;
            db.upsert_remote(name, url).map_err(|e| e.to_string())?;
            println!("Configured remote '{name}' -> {url}");
            Ok(())
        }
        None | Some("list") => {
            let remotes = db.list_remotes().map_err(|e| e.to_string())?;
            if remotes.is_empty() {
                println!("(no configured remotes)");
            } else {
                for r in remotes {
                    println!("{:<16} {}", r.name, r.url);
                }
            }
            Ok(())
        }
        Some("status") => {
            let tracked = db.list_remote_refs(None).map_err(|e| e.to_string())?;
            if tracked.is_empty() {
                println!("(no tracked remote refs)");
                return Ok(());
            }
            for tr in tracked {
                let url = match db.get_remote(&tr.remote).map_err(|e| e.to_string())? {
                    Some(rem) => rem.url,
                    None => tr.remote.clone(),
                };
                match fetch_remote_ref(&url, &tr.project, &tr.ref_name, tr.etag.as_deref()) {
                    Ok(RemoteRefStatus::NotModified) => {
                        println!(
                            "[up-to-date] {}/{}/{} @ {}",
                            tr.remote,
                            tr.project,
                            tr.ref_name,
                            tr.commit_hash.short_hex()
                        );
                    }
                    Ok(RemoteRefStatus::Updated { commit_hash, .. }) => {
                        println!(
                            "[STALE]      {}/{}/{} local={} remote={}",
                            tr.remote,
                            tr.project,
                            tr.ref_name,
                            tr.commit_hash.short_hex(),
                            commit_hash.short_hex()
                        );
                    }
                    Err(e) => {
                        println!(
                            "[offline]    {}/{}/{}: {e}",
                            tr.remote, tr.project, tr.ref_name
                        );
                    }
                }
            }
            Ok(())
        }
        Some(other) => Err(format!("unknown remote subcommand '{other}'")),
    }
}

fn cmd_pull(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let remote_or_url = args
        .first()
        .ok_or("usage: glam pull <remote|url> <project/ref|hash> [--as <project/ref>]")?;
    let target = args
        .get(1)
        .ok_or("usage: glam pull <remote|url> <project/ref|hash> [--as <project/ref>]")?;

    let (remote_name, base_url) = if remote_or_url.starts_with("http://") {
        (remote_or_url.clone(), remote_or_url.clone())
    } else {
        let r = db
            .get_remote(remote_or_url)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("unknown remote '{remote_or_url}'"))?;
        (r.name, r.url)
    };

    let mode = if args.iter().any(|a| a == "--trust-proofs") {
        ProofImportMode::TrustExternal(format!("remote:{remote_name}"))
    } else if args.iter().any(|a| a == "--lazy-proofs") {
        ProofImportMode::Lazy
    } else {
        ProofImportMode::VerifyEager
    };

    let (root_hash, tracking_info) = if let Some((rproj, rref)) = target.split_once('/') {
        match fetch_remote_ref(&base_url, rproj, rref, None)? {
            RemoteRefStatus::Updated {
                commit_hash,
                root_spec_hash,
                etag,
            } => (
                commit_hash.clone(),
                Some((
                    rproj.to_string(),
                    rref.to_string(),
                    commit_hash,
                    root_spec_hash,
                    etag,
                )),
            ),
            RemoteRefStatus::NotModified => {
                return Err("unexpected 304 without If-None-Match".into());
            }
        }
    } else {
        let h = ContentHash::parse(target).map_err(|e| e.to_string())?;
        (h, None)
    };

    let as_target = args
        .iter()
        .position(|a| a == "--as")
        .and_then(|i| args.get(i + 1))
        .map(|s| match s.split_once('/') {
            Some((p, r)) => (p.to_string(), r.to_string()),
            None => (s.clone(), "head".to_string()),
        });

    let proj_hint = as_target
        .as_ref()
        .map(|(p, _)| p.as_str())
        .or_else(|| tracking_info.as_ref().map(|t| t.0.as_str()))
        .unwrap_or("pulled");

    let sum = pull_cas_wavefront(&db, &base_url, &root_hash, proj_hint, &mode)?;

    if let Some((rproj, rref, ch, sh, etag)) = tracking_info {
        db.upsert_remote_ref(&RemoteRefEntry {
            remote: remote_name.clone(),
            project: rproj.clone(),
            ref_name: rref.clone(),
            commit_hash: ch.clone(),
            root_spec_hash: sh,
            etag,
            checked_at: now_unix_s(),
        })
        .map_err(|e| e.to_string())?;
        let (local_proj, local_ref) = as_target.unwrap_or((rproj, rref));
        db.upsert_ref(&RefEntry {
            project: local_proj.clone(),
            ref_name: local_ref.clone(),
            kind: RefKind::RemoteTracking,
            commit_hash: ch,
            base_commit: None,
            change_id: None,
            updated_at: now_unix_s(),
        })
        .map_err(|e| e.to_string())?;
        println!(
            "Pulled {local_proj}/{local_ref} -> {} (fetched={}, already_local={}, waves={}, proofs_verified={})",
            sum.root_hash.short_hex(),
            sum.fetched_envelopes,
            sum.already_local,
            sum.waves,
            sum.proofs_verified
        );
    } else {
        println!(
            "Pulled CAS closure {} (fetched={}, already_local={}, waves={}, proofs_verified={})",
            sum.root_hash.short_hex(),
            sum.fetched_envelopes,
            sum.already_local,
            sum.waves,
            sum.proofs_verified
        );
    }
    Ok(())
}

fn cmd_cache(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    match args.first().map(String::as_str) {
        None | Some("stats") => {
            let s = db.cache_stats().map_err(|e| e.to_string())?;
            println!(
                "=== glam Storage & Cache Spend ({}) ===",
                ctx.home.display()
            );
            println!(
                "Durable tier:   {} B on disk ({} CAS nodes [{} B], {} refs)",
                s.durable_db_file_bytes,
                s.durable_nodes.entries,
                s.durable_nodes.bytes,
                s.durable_refs
            );
            println!(
                "Evictable tier: {} B on disk ({} B logical payload)",
                s.cache_db_file_bytes,
                s.total_cache_bytes()
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B  (hits={})",
                "typecheck_facts",
                s.typecheck_facts.entries,
                s.typecheck_facts.bytes,
                s.typecheck_facts.hits
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B  (hits={})",
                "proof_certs (VerifiedLocally)",
                s.proof_certs_verified.entries,
                s.proof_certs_verified.bytes,
                s.proof_certs_verified.hits
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "proof_certs (UnverifiedCandidate)",
                s.proof_certs_unverified.entries,
                s.proof_certs_unverified.bytes
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "proof_certs (TrustedExternally)",
                s.proof_certs_trusted.entries,
                s.proof_certs_trusted.bytes
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "law_mutations", s.law_mutations.entries, s.law_mutations.bytes
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "discovery_index", s.discovery_index.entries, s.discovery_index.bytes
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "artifact_blobs (inline <= 64 KB)",
                s.artifact_blobs_inline.entries,
                s.artifact_blobs_inline.bytes
            );
            println!(
                "  {:<34} {:>8} entries  {:>10} B",
                "artifact_blobs (loose blobs/)",
                s.artifact_blobs_disk.entries,
                s.artifact_blobs_disk.bytes
            );
            if !s.by_project.is_empty() {
                println!("By project:");
                for p in &s.by_project {
                    println!(
                        "  {:<20} {:>8} entries  {:>10} B",
                        p.project, p.entries, p.bytes
                    );
                }
            }
            Ok(())
        }
        Some("clear") | Some("gc") => {
            let keep_proofs = args.iter().any(|a| a == "--keep-proofs");
            let only = args
                .iter()
                .position(|a| a == "--only")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str);
            let n = db
                .clear_cache(only, keep_proofs)
                .map_err(|e| e.to_string())?;
            println!("Cleared {n} cache entries (keep_proofs={keep_proofs}, only={only:?})");
            Ok(())
        }
        Some(other) => Err(format!("unknown cache subcommand '{other}'")),
    }
}

fn cmd_user_macro(ctx: &CliContext, macro_name: &str) -> Result<(), String> {
    if ctx.pure {
        return Err(format!(
            "user macro ':{macro_name}' is disabled in --pure mode"
        ));
    }
    let db = open_db(ctx)?;
    let user_ref = db
        .get_ref(&ctx.user, "head")
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{}/head profile not found (run `glam init`)", ctx.user))?;
    let user_obj = db
        .resolve_commit(&user_ref.commit_hash)
        .map_err(|e| e.to_string())?;
    let pipeline =
        get_str_slot(&user_obj, &["META", "user", "cli", macro_name]).ok_or_else(|| {
            format!(
                "macro 'META.user.cli.{macro_name}' not defined in {}/head",
                ctx.user
            )
        })?;
    println!(
        "Running user macro ':{macro_name}' (from {}/head) -> [{pipeline}] on project '{}'",
        ctx.user, ctx.project
    );
    for step in pipeline.split(';') {
        let tokens: Vec<String> = step.split_whitespace().map(String::from).collect();
        if !tokens.is_empty() {
            dispatch(ctx, &tokens)?;
        }
    }
    Ok(())
}

fn cmd_shell(ctx: &CliContext) -> Result<(), String> {
    let db = open_db(ctx)?;
    let mut cur_proj = ctx.project.clone();
    let mut cur_ref = String::from("head");
    let mut cwd_prefix: Vec<String> = Vec::new();
    println!(
        "glam shell (home={}, project={cur_proj}/{cur_ref}). Type `help` or `quit`.",
        ctx.home.display()
    );
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        let pfx = if cwd_prefix.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", cwd_prefix.join("/"))
        };
        print!("glam:{cur_proj}/{cur_ref}:{pfx}> ");
        let _ = stdout.flush();
        let mut line = String::new();
        let n = stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let tokens: Vec<String> = line.split_whitespace().map(String::from).collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0].as_str() {
            "quit" | "exit" => break,
            "use" => {
                if let Some(arg) = tokens.get(1) {
                    if let Some((p, r)) = arg.split_once('/') {
                        cur_proj = p.to_string();
                        cur_ref = r.to_string();
                    } else {
                        cur_ref = arg.clone();
                    }
                    cwd_prefix.clear();
                }
            }
            "cd" => match tokens.get(1).map(String::as_str) {
                None | Some("/") => cwd_prefix.clear(),
                Some("..") => {
                    cwd_prefix.pop();
                }
                Some(seg) => {
                    for s in seg.trim_start_matches('/').split(['/', '.']) {
                        if !s.is_empty() {
                            cwd_prefix.push(s.to_string());
                        }
                    }
                }
            },
            "ls" => {
                if let Ok((_, _, ch)) = db.resolve_target(&cur_proj, Some(&cur_ref))
                    && let Ok(obj) = db.resolve_commit(&ch)
                {
                    for (p, slot) in &obj.slots {
                        if p.0.starts_with(&cwd_prefix) {
                            println!("  {:<24} {}", p.to_dotted(), summarize_slot(slot));
                        }
                    }
                }
            }
            "help" => {
                println!(
                    "Shell commands: use <proj/ref>, cd <path|..|/>, ls, view, check, verify, mutate, query ..., diff ..., cache ..., :<macro>, quit"
                );
            }
            _ => {
                let sub_ctx = CliContext {
                    home: ctx.home.clone(),
                    project: cur_proj.clone(),
                    user: ctx.user.clone(),
                    pure: ctx.pure,
                };
                if let Err(e) = dispatch(&sub_ctx, &tokens) {
                    eprintln!("error: {e}");
                }
            }
        }
    }
    Ok(())
}

fn cmd_serve(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let bind = args
        .iter()
        .position(|a| a == "--bind")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("127.0.0.1:7420");
    http_server::serve_forever(ctx.home.clone(), bind, ctx.user.clone(), ctx.pure)
}

fn parse_slot_arg(arg: Option<&String>) -> Result<SlotPath, String> {
    let s = arg.ok_or("missing slot path (e.g. abi.stack_align)")?;
    Ok(SlotPath::new(s.split('.')))
}

fn get_str_slot(obj: &ResolvedObject, segs: &[&str]) -> Option<String> {
    eval_str_slot(obj, &SlotPath::new(segs.iter().copied()))
}

fn summarize_slot(slot: &ResolvedSlot) -> String {
    match slot {
        ResolvedSlot::Abstract { contract, .. } => {
            format!("abstract : {}", format_term_brief(contract))
        }
        ResolvedSlot::Term {
            contract, layers, ..
        } => {
            let body = layers
                .last()
                .map(|l| format_term_brief(&l.term))
                .unwrap_or_default();
            format!(
                "{body} : {} ({} layer{})",
                format_term_brief(contract),
                layers.len(),
                if layers.len() == 1 { "" } else { "s" }
            )
        }
        ResolvedSlot::DataDecl { ctors, .. } => {
            format!("data ({} ctors)", ctors.len())
        }
        ResolvedSlot::StructDecl { fields, .. } => {
            format!("struct ({} fields)", fields.len())
        }
    }
}

fn print_slot_detail(path: &SlotPath, slot: &ResolvedSlot) {
    println!("Slot: {}", path.to_dotted());
    println!("  InterfaceHash: {}", slot.interface_hash());
    if let Some(ih) = slot.impl_hash() {
        println!("  ImplHash:      {ih}");
    }
    println!("  Summary:       {}", summarize_slot(slot));
    let deps = slot.all_deps();
    if !deps.is_empty() {
        println!("  ReadDeps:");
        for d in deps {
            println!("    - {d:?}");
        }
    }
}

fn print_help() {
    println!(
        "glam — General Language Assembly CLI & AI-Native Code Database\n\
         \n\
         Global options:\n\
           --home <PATH>         Override $GLAM_HOME (default: ~/.glam)\n\
           -p, --project <NAME>  Select active project (default: $GLAM_PROJECT or 'main')\n\
           -u, --user <NAME>     Select user profile object (default: $GLAM_USER or 'user')\n\
           --pure, --no-user     Disable <user>/head interactive composition\n\
         \n\
         Commands:\n\
           init                                   Initialize $GLAM_HOME (main/head + user/head)\n\
           seed-demo                              Seed RV64I Scenario A+B demo projects\n\
           project list|new|refs ...              Manage projects and refs\n\
           draft open|list|drop ...               Manage named multi-agent draft workspaces\n\
           edit <ref> --set-u64|--override-u64|--replace-u64|--set-str|--override-str <slot> <val>\n\
           tx [<file>|-|-e <sexpr>] [--into <ref>] [--expect-base <hash>] [--json]\n\
           land <draft> [--into <ref>] [--policy auto-rebase|tier1|strict-cas] [--json]\n\
           check [<ref>] [--json]                 Incremental QTT check (persistent cache.sqlite)\n\
           eval [<ref>] <slot> [--threads N] [--json]\n\
           verify [<ref>] [--json]                Verify *.META.proof.* + Hoare VCs\n\
           mutate [<ref>] [--timeout-ms N] [--json]\n\
           view [<ref>] [<slot>] [--html|--src]   Inspect docs/views/slots or canonical S-expr\n\
           query slots|mro|footprint|blast|search ... [--json]\n\
           diff <ref-a> <ref-b> [--json]          Semantic diff (doc/view vs impl vs interface)\n\
           extract [<ref>] -o <dir>               Pure reproducible PCC artifact extraction\n\
           export [<ref>] -o <file> [--with-proofs]\n\
           import <file> [--as <p/r>] [--lazy-proofs|--trust-proofs]\n\
           remote add|list|status                 Manage remote mirrors & staleness checks\n\
           pull <remote|url> <proj/ref|hash>      BFS wavefront GET /v1/cas pull\n\
           cache stats|clear|gc [--keep-proofs]   Inspect and prune evictable cache spend\n\
           :<macro>                               Execute META.user.cli.<macro> from user/head\n\
           shell                                  Warm interactive REPL\n\
           serve [--bind 127.0.0.1:7420]          Concurrent WAL web browser + /v1/... API"
    );
}
