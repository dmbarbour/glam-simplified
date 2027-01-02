//! CLI command dispatcher shared by one-shot `glam` invocations, `conf.cli.*` macros,
//! composable multi-layer `-p`/`-u` flavors, and the warm interactive `glam shell`.

use std::collections::BTreeSet;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use glam_db::{
    CacheCategory, GlamDb, LandOutcome, LandPolicy, ProofImportMode, RefEntry, RefKind,
    RemoteRefEntry, eval_str_slot, format_term_brief, now_unix_s, seed_demo_projects_with_force,
    validate_ref_target,
};
use glam_eval::EvalConfig;
use glam_hash::{ContentHash, NodeKind};
use glam_obj::{
    ClauseKind, ObjTerm, ResolvedObject, ResolvedSlot, SlotBody, SlotClause, SlotPath, SpecDelta,
    blast_radius, parse_tx_sexpr, print_resolved_object, print_resolved_slot,
};

use crate::http_client::{RemoteRefStatus, fetch_remote_ref};
use crate::http_server;
use crate::json;
use crate::layers::{
    is_plain_project_name, resolve_cli_layers, resolve_single_specifier, resolve_user_config,
};

#[derive(Clone, Debug)]
pub struct CliContext {
    pub home: PathBuf,
    pub projects: Vec<String>,
    pub users: Vec<String>,
    pub pure: bool,
    pub macro_stack: Vec<String>,
}

impl CliContext {
    fn primary_project(&self, cmd: &str) -> Result<&str, String> {
        if self.projects.len() != 1 || !is_plain_project_name(&self.projects[0]) {
            return Err(format!(
                "command '{cmd}' requires a single plain named project (-p <name>), got {:?}",
                self.projects
            ));
        }
        Ok(&self.projects[0])
    }

    fn primary_user(&self, cmd: &str) -> Result<&str, String> {
        if self.users.len() != 1 || !is_plain_project_name(&self.users[0]) {
            return Err(format!(
                "command '{cmd}' requires a single plain user profile (-u <name>), got {:?}",
                self.users
            ));
        }
        Ok(&self.users[0])
    }

    fn is_composite_project(&self) -> bool {
        self.projects.len() != 1 || !is_plain_project_name(&self.projects[0])
    }

    fn display_projects(&self) -> String {
        self.projects.join(" + ")
    }
}

use std::cell::Cell;

thread_local! {
    static JSON_ERROR_EMITTED: Cell<bool> = const { Cell::new(false) };
}

pub fn mark_json_emitted() {
    JSON_ERROR_EMITTED.with(|c| c.set(true));
}

pub fn take_json_emitted() -> bool {
    JSON_ERROR_EMITTED.with(|c| c.replace(false))
}

/// Single-source command registry (`H1`): drives `dispatch`, `shell_target_spec`, and
/// `print_help` from one table with a compile-time uniqueness invariant.
macro_rules! define_cli_commands {
    ($($variant:ident => ($name:literal, $project_scoped:literal, $help:literal)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum CliCommand {
            $($variant),+
        }

        impl CliCommand {
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }

            pub(crate) const fn is_shell_project_scoped(self) -> bool {
                match self {
                    $(Self::$variant => $project_scoped),+
                }
            }

            pub(crate) const fn help_line(self) -> &'static str {
                match self {
                    $(Self::$variant => $help),+
                }
            }

            pub(crate) const fn from_name(s: &str) -> Option<Self> {
                let sb = s.as_bytes();
                let mut i = 0;
                while i < Self::ALL.len() {
                    let cmd = Self::ALL[i];
                    let nb = cmd.name().as_bytes();
                    if nb.len() == sb.len() {
                        let mut k = 0;
                        let mut eq = true;
                        while k < nb.len() {
                            if nb[k] != sb[k] {
                                eq = false;
                                break;
                            }
                            k += 1;
                        }
                        if eq {
                            return Some(cmd);
                        }
                    }
                    i += 1;
                }
                None
            }
        }

        const _: () = {
            let mut i = 0;
            while i < CliCommand::ALL.len() {
                let a = CliCommand::ALL[i].name().as_bytes();
                assert!(!a.is_empty(), "empty CLI command name");
                assert!(!CliCommand::ALL[i].help_line().is_empty(), "empty CLI help line");
                let mut j = i + 1;
                while j < CliCommand::ALL.len() {
                    let b = CliCommand::ALL[j].name().as_bytes();
                    if a.len() == b.len() {
                        let mut k = 0;
                        let mut eq = true;
                        while k < a.len() {
                            if a[k] != b[k] {
                                eq = false;
                                break;
                            }
                            k += 1;
                        }
                        assert!(!eq, "duplicate CLI command name");
                    }
                    j += 1;
                }
                i += 1;
            }
        };
    };
}

define_cli_commands! {
    Init     => ("init",      true,  "  init                                   Initialize $GLAM_HOME (main/head + user/head)"),
    SeedDemo => ("seed-demo", true,  "  seed-demo [--force]                    Seed RV64I Scenario A+B demo projects"),
    Project  => ("project",   true,  "  project list|new|refs ...              Manage projects and refs"),
    Draft    => ("draft",     true,  "  draft open|list|drop ...               Manage named multi-agent draft workspaces"),
    Edit     => ("edit",      true,  "  edit <ref> --set-u64|--override-u64|--replace-u64|--set-str|--override-str <slot> <val> [-m <msg>] [--author <name>]"),
    Tx       => ("tx",        true,  "  tx [<file>|-|-e <sexpr>] [--into <ref>] [--expect-base <hash>] [-m <msg>] [--author <name>] [--json]"),
    Land     => ("land",      true,  "  land <draft> [--into <ref>] [--policy auto-rebase|tier1|strict-cas] [--json]"),
    Check    => ("check",     false, "  check [<ref>] [--json]                 Incremental QTT check (persistent cache.sqlite)"),
    Eval     => ("eval",      false, "  eval [<ref>] <slot> [--threads N] [--json]"),
    Verify   => ("verify",    false, "  verify [<ref>] [--export-lean <dir>] [--json]  Verify *.META.proof.* + Hoare VCs (optional Lean 4 export)"),
    Mutate   => ("mutate",    false, "  mutate [<ref>] [--timeout-ms N] [--json]"),
    View     => ("view",      false, "  view [<ref>] [<slot>] [--html|--src]   Inspect docs/views/slots or canonical S-expr"),
    Query    => ("query",     false, "  query spec-hash|slots|mro|footprint|blast|autopar|search ... [--json]"),
    Diff     => ("diff",      true,  "  diff <spec-a> <spec-b> [--json]        Semantic diff (doc/view vs impl vs interface)"),
    Extract  => ("extract",   false, "  extract [<ref>] [--target <slot>] [--entry <path>] -o <dir>  Pure reproducible extraction (default: asm.result)"),
    Export   => ("export",    false, "  export [<ref>] -o <file> [--with-proofs]"),
    Import   => ("import",    true,  "  import <file> [--as <p/r>] [--lazy-proofs|--trust-proofs]"),
    Remote   => ("remote",    true,  "  remote add|list|status                 Manage remote mirrors & staleness checks"),
    Pull     => ("pull",      true,  "  pull <remote|url> <proj/ref|hash> [--as <p/r>] [--lazy-proofs|--trust-proofs]  BFS wavefront GET /v1/cas pull"),
    Cache    => ("cache",     true,  "  cache stats|clear|gc [--only facts|proofs|mutations|index|blobs] [--keep-proofs]  Inspect and prune evictable cache spend"),
    Shell    => ("shell",     true,  "  shell                                  Warm interactive REPL"),
    Serve    => ("serve",     true,  "  serve [--bind 127.0.0.1:7420]          Concurrent WAL web browser + /v1/... API"),
}

pub fn dispatch(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    JSON_ERROR_EMITTED.with(|c| c.set(false));
    if args.is_empty() || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    // User-defined CLI macro syntax: `glam :<macro>` (explicitly disabled under `--pure`!).
    if let Some(macro_name) = cmd.strip_prefix(':') {
        if !rest.is_empty() {
            return Err(format!("unexpected macro argument '{}'", rest[0]));
        }
        return cmd_user_macro(ctx, macro_name);
    }

    let Some(parsed) = CliCommand::from_name(cmd) else {
        return Err(format!("unknown command '{cmd}' (run `glam help`)"));
    };
    match parsed {
        CliCommand::Init => cmd_init(ctx, rest),
        CliCommand::SeedDemo => cmd_seed_demo(ctx, rest),
        CliCommand::Project => cmd_project(ctx, rest),
        CliCommand::Draft => cmd_draft(ctx, rest),
        CliCommand::Edit => cmd_edit(ctx, rest),
        CliCommand::Tx => cmd_tx(ctx, rest),
        CliCommand::Land => cmd_land(ctx, rest),
        CliCommand::Check => cmd_check(ctx, rest),
        CliCommand::Eval => cmd_eval(ctx, rest),
        CliCommand::Verify => cmd_verify(ctx, rest),
        CliCommand::Mutate => cmd_mutate(ctx, rest),
        CliCommand::View => cmd_view(ctx, rest),
        CliCommand::Query => cmd_query(ctx, rest),
        CliCommand::Diff => cmd_diff(ctx, rest),
        CliCommand::Extract => cmd_extract(ctx, rest),
        CliCommand::Export => cmd_export(ctx, rest),
        CliCommand::Import => cmd_import(ctx, rest),
        CliCommand::Remote => cmd_remote(ctx, rest),
        CliCommand::Pull => cmd_pull(ctx, rest),
        CliCommand::Cache => cmd_cache(ctx, rest),
        CliCommand::Shell => cmd_shell(ctx, rest),
        CliCommand::Serve => cmd_serve(ctx, rest),
    }
}

fn open_db(ctx: &CliContext) -> Result<GlamDb, String> {
    GlamDb::open(&ctx.home).map_err(|e| e.to_string())
}

fn cmd_init(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    if let Some(extra) = args.first() {
        return Err(format!("unexpected init argument '{extra}'"));
    }
    let db = open_db(ctx)?;
    let proj = ctx.primary_project("init")?;
    let user = ctx.primary_user("init")?;
    validate_ref_target(proj, "head").map_err(|e| e.to_string())?;
    validate_ref_target(user, "head").map_err(|e| e.to_string())?;
    db.init_defaults_for(proj, user)
        .map_err(|e| e.to_string())?;
    println!("Initialized glam store at {}", ctx.home.display());
    println!("  default project: {proj}/head");
    println!("  user profile:    {user}/head");
    Ok(())
}

fn cmd_seed_demo(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let mut force = false;
    for a in args {
        match a.as_str() {
            "--force" => force = true,
            other => return Err(format!("unknown seed-demo argument '{other}'")),
        }
    }
    let db = open_db(ctx)?;
    let (c16, c32) = seed_demo_projects_with_force(&db, force).map_err(|e| e.to_string())?;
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
            if let Some(extra) = args.get(1) {
                return Err(format!("unexpected project list argument '{extra}'"));
            }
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
            let mut name: Option<&str> = None;
            let mut from_src: Option<&str> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--from" => {
                        let v = args
                            .get(i + 1)
                            .filter(|s| !s.starts_with('-'))
                            .ok_or_else(|| "--from requires a ref".to_string())?;
                        from_src = Some(v.as_str());
                        i += 2;
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown project new flag '{other}'"));
                    }
                    other if name.is_none() => {
                        name = Some(other);
                        i += 1;
                    }
                    other => return Err(format!("unexpected project new argument '{other}'")),
                }
            }
            let name = name.ok_or_else(|| {
                "usage: glam project new <name> [--from <project/ref>]".to_string()
            })?;
            validate_ref_target(name, "head").map_err(|e| e.to_string())?;
            let from_commit = if let Some(src) = from_src {
                let default_proj = ctx
                    .projects
                    .first()
                    .filter(|p| is_plain_project_name(p))
                    .map(String::as_str)
                    .unwrap_or("main");
                let (_, _, ch) = db
                    .resolve_target(default_proj, Some(src))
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
            if let Some(extra) = args.get(2) {
                return Err(format!("unexpected project refs argument '{extra}'"));
            }
            let proj = args.get(1).map(String::as_str);
            if let Some(p) = proj
                && p.starts_with('-')
            {
                return Err(format!("unknown project refs flag '{p}'"));
            }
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
    let proj = ctx.primary_project("draft")?;
    match args.first().map(String::as_str) {
        Some("open") => {
            let mut name: Option<&str> = None;
            let mut from_ref = "head";
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--from" => {
                        from_ref = args
                            .get(i + 1)
                            .filter(|s| !s.starts_with('-'))
                            .ok_or_else(|| "--from requires a ref".to_string())?
                            .as_str();
                        i += 2;
                    }
                    other if other.starts_with('-') => {
                        return Err(format!("unknown draft open flag '{other}'"));
                    }
                    other if name.is_none() => {
                        name = Some(other);
                        i += 1;
                    }
                    other => return Err(format!("unexpected draft open argument '{other}'")),
                }
            }
            let name =
                name.ok_or_else(|| "usage: glam draft open <name> [--from <ref>]".to_string())?;
            validate_ref_target(proj, name).map_err(|e| e.to_string())?;
            let entry = db
                .open_draft(proj, name, from_ref)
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
            if let Some(extra) = args.get(1) {
                return Err(format!("unexpected draft list argument '{extra}'"));
            }
            let refs = db.list_refs(Some(proj)).map_err(|e| e.to_string())?;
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
                println!("(no active drafts in project '{proj}')");
            }
            Ok(())
        }
        Some("drop") => {
            if let Some(extra) = args.get(2) {
                return Err(format!("unexpected draft drop argument '{extra}'"));
            }
            let name = args
                .get(1)
                .ok_or_else(|| "usage: glam draft drop <name>".to_string())?;
            if name.starts_with('-') {
                return Err(format!("unknown draft drop flag '{name}'"));
            }
            if db.drop_draft(proj, name).map_err(|e| e.to_string())? {
                println!("Dropped draft {name} in project {proj}");
            } else {
                println!("Draft {name} not found in project {proj}");
            }
            Ok(())
        }
        Some(other) => Err(format!("unknown draft subcommand '{other}'")),
    }
}

fn cmd_edit(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let default_proj = ctx.primary_project("edit")?;
    let target = args
        .first()
        .ok_or_else(|| {
            "usage: glam edit <ref> --set-u64|--override-u64|--replace-u64|--set-str|--override-str <slot> <val> [-m <msg>]".to_string()
        })?;
    let (proj, ref_name, _) = db
        .resolve_target(default_proj, Some(target))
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
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(val), vec![]),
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
                        body: SlotBody::term(ObjTerm::u64_val(val), vec![]),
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
                        contract: ObjTerm::u64_ty(),
                        body: SlotBody::term(ObjTerm::u64_val(val), vec![]),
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
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(ObjTerm::StrVal(val), vec![]),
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
                        body: SlotBody::term(ObjTerm::StrVal(val), vec![]),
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
    let mut json_mode = false;
    let mut into_override: Option<String> = None;
    let mut expect_base_override: Option<String> = None;
    let mut msg_override: Option<String> = None;
    let mut author_override: Option<String> = None;
    let mut expr_arg: Option<String> = None;
    let mut source_arg: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_mode = true;
                i += 1;
            }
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
                if expr_arg.is_some() {
                    return Err("duplicate -e/--expr flag".into());
                }
                expr_arg = Some(
                    args.get(i + 1)
                        .ok_or("-e requires an S-expression")?
                        .clone(),
                );
                i += 2;
            }
            other if other.starts_with('-') && other != "-" => {
                return Err(format!("unknown tx flag '{other}'"));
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

    if expr_arg.is_some() && source_arg.is_some() {
        return Err("cannot pass both -e/--expr and a positional source file to tx".into());
    }

    let raw_src = if let Some(expr) = expr_arg {
        expr
    } else {
        match source_arg.as_deref() {
            None | Some("-") => {
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| e.to_string())?;
                buf
            }
            Some(path) => fs::read_to_string(path).map_err(|e| format!("read '{path}': {e}"))?,
        }
    };

    let res = exec_tx(
        ctx,
        &db,
        &raw_src,
        into_override,
        expect_base_override,
        msg_override,
        author_override,
        json_mode,
    );
    if let Err(ref e) = res
        && json_mode
    {
        println!("{{\"status\":\"error\",\"error\":{}}}", json::escape(e));
        mark_json_emitted();
    }
    res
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
    let default_proj = ctx.primary_project("tx")?;
    let target = into_override
        .or(doc.into)
        .unwrap_or_else(|| "head".to_string());
    let (proj, ref_name, _) = db
        .resolve_target(default_proj, Some(&target))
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
    let proj = ctx.primary_project("land")?;
    let mut json_mode = false;
    let mut target = "head";
    let mut policy = LandPolicy::AutoRebase;
    let mut draft: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_mode = true;
                i += 1;
            }
            "--into" => {
                target = args
                    .get(i + 1)
                    .ok_or("--into requires a target ref")?
                    .as_str();
                i += 2;
            }
            "--policy" => {
                let p = args
                    .get(i + 1)
                    .ok_or("--policy requires auto-rebase|tier1|strict-cas")?
                    .as_str();
                policy = LandPolicy::parse(p).ok_or_else(|| format!("unknown policy '{p}'"))?;
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown land flag '{other}'"));
            }
            other if draft.is_none() => {
                draft = Some(other);
                i += 1;
            }
            other => return Err(format!("unexpected land argument '{other}'")),
        }
    }
    let draft = draft.ok_or_else(|| {
        "usage: glam land <draft> [--into <target-ref>] [--policy auto-rebase|tier1|strict-cas] [--json]"
            .to_string()
    })?;

    let outcome = db
        .land_draft(proj, draft, target, policy)
        .map_err(|e| e.to_string())?;
    match outcome {
        LandOutcome::FastForward { new_commit } => {
            if json_mode {
                println!(
                    "{{\"outcome\":\"fast_forward\",\"project\":{},\"target\":{},\"commit\":{}}}",
                    json::escape(proj),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string())
                );
            } else {
                println!(
                    "[fast-forward] {proj}/{target} -> {}",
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
                    json::escape(proj),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string()),
                    json::escape(&rebased_onto.to_uri_string())
                );
            } else {
                println!(
                    "[tier-1 commuted] {proj}/{target} -> {} (rebased onto {}, proofs_reused={reused_proofs})",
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
                    json::escape(proj),
                    json::escape(target),
                    json::escape(&new_commit.to_uri_string()),
                    json::escape(&rebased_onto.to_uri_string()),
                    json::str_array(&deps)
                );
            } else {
                println!(
                    "[tier-2 re-verified] {proj}/{target} -> {} (onto {}, changed_deps=[{}], rechecked={rechecked_slots})",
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
                mark_json_emitted();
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
                mark_json_emitted();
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
                mark_json_emitted();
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
    let mut json_mode = false;
    let mut target: Option<&str> = None;
    for a in args {
        match a.as_str() {
            "--json" => json_mode = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown check flag '{other}'"));
            }
            other if target.is_none() => target = Some(other),
            other => return Err(format!("unexpected check argument '{other}'")),
        }
    }
    let resolved = resolve_cli_layers(&db, &ctx.projects, target)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    let disp_h = resolved.display_hash();
    let rn = resolved.named_ref.as_ref().map(|(_, r)| r.as_str());
    let rep = match db.check_spec(&resolved.root_spec_cas, proj, rn) {
        Ok(r) => r,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"commit\":{},\"error\":{}}}",
                    json::escape(proj),
                    json::escape(ref_name),
                    json::escape(&disp_h.to_uri_string()),
                    json::escape(&e.to_string())
                );
                mark_json_emitted();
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
            json::escape(proj),
            json::escape(ref_name),
            json::escape(&disp_h.to_uri_string()),
            rep.checked_slots,
            rep.cached_slots,
            rep.resolved.slots.len(),
            json::str_array(&abs)
        );
    } else {
        println!(
            "OK {proj}/{ref_name} ({}): checked={}, cached={}, slots={}, unfulfilled_abstracts={}",
            disp_h.short_hex(),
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
    let mut json_mode = false;
    let mut threads: Option<usize> = None;
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                let raw = args
                    .get(i + 1)
                    .ok_or("--threads requires a positive integer")?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --threads value '{raw}'"))?;
                threads = Some(parsed);
                i += 2;
            }
            "--json" => {
                json_mode = true;
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown eval flag '{other}'"));
            }
            other => {
                pos.push(other);
                i += 1;
            }
        }
    }
    let (target_ref, slot_arg) = match pos.as_slice() {
        [slot] => (None, *slot),
        [r, slot] => (Some(*r), *slot),
        _ => return Err("usage: glam eval [<ref>] <slot> [--threads N] [--json]".into()),
    };
    let resolved = resolve_cli_layers(&db, &ctx.projects, target_ref)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    let mut cfg = EvalConfig::default();
    if let Some(t) = threads {
        cfg.threads = t.max(1);
    }
    let sp = SlotPath::from_dotted(slot_arg);
    let val = match db.eval_spec_slot_in_project(&resolved.root_spec_cas, proj, &sp, cfg) {
        Ok(v) => v,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"slot\":{},\"error\":{}}}",
                    json::escape(proj),
                    json::escape(ref_name),
                    json::escape(&sp.to_dotted()),
                    json::escape(&e.to_string())
                );
                mark_json_emitted();
            }
            return Err(e.to_string());
        }
    };
    if json_mode {
        println!(
            "{{\"status\":\"ok\",\"project\":{},\"ref\":{},\"slot\":{},\"value\":{},\"value_hash\":{}}}",
            json::escape(proj),
            json::escape(ref_name),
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
    let mut json_mode = false;
    let mut export_lean_dir: Option<PathBuf> = None;
    let mut target: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_mode = true;
                i += 1;
            }
            "--export-lean" => {
                if export_lean_dir.is_some() {
                    return Err("--export-lean specified more than once".into());
                }
                let raw = args
                    .get(i + 1)
                    .ok_or("--export-lean requires an output directory path")?;
                if raw.is_empty() || raw.starts_with('-') {
                    return Err(format!("invalid --export-lean directory '{raw}'"));
                }
                export_lean_dir = Some(PathBuf::from(raw));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown verify flag '{other}'"));
            }
            other if target.is_none() => {
                target = Some(other);
                i += 1;
            }
            other => return Err(format!("unexpected verify argument '{other}'")),
        }
    }
    let resolved = resolve_cli_layers(&db, &ctx.projects, target)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    let (rep, wits, align) = match db.verify_spec_hoare(&resolved.root_spec_cas, proj) {
        Ok(x) => x,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"error\":{}}}",
                    json::escape(proj),
                    json::escape(ref_name),
                    json::escape(&e.to_string())
                );
                mark_json_emitted();
            }
            return Err(e.to_string());
        }
    };

    let lean_summary = if let Some(dir) = export_lean_dir {
        let pkg = db
            .export_spec_lean_package(&resolved.root_spec_cas, proj, ref_name)
            .map_err(|e| e.to_string())?;
        let norm_dir = reject_symlink_path(&dir, "--export-lean directory")?;
        fs::create_dir_all(&norm_dir)
            .map_err(|e| format!("create lean export dir '{}': {e}", dir.display()))?;
        let canon_dir = fs::canonicalize(&norm_dir)
            .map_err(|e| format!("canonicalize lean export dir '{}': {e}", dir.display()))?;
        let files: [(&str, &str); 4] = [
            ("lean-toolchain", &pkg.toolchain),
            ("HoareVCs.lean", &pkg.hoare_vcs.lean_source),
            ("ObjectTerms.lean", &pkg.object_terms.lean_source),
            ("README.md", &pkg.readme),
        ];
        // Pre-validate every output file before writing any of them (fail-closed, zero partial writes).
        let mut dest_paths = Vec::with_capacity(files.len());
        for (name, _) in &files {
            let p = canon_dir.join(name);
            if p.symlink_metadata()
                .is_ok_and(|m| m.file_type().is_symlink())
            {
                return Err(format!(
                    "refusing to overwrite symlink at '{}'",
                    p.display()
                ));
            }
            if p.exists() {
                let resolved_p = fs::canonicalize(&p)
                    .map_err(|e| format!("canonicalize '{}': {e}", p.display()))?;
                if !resolved_p.starts_with(&canon_dir) {
                    return Err(format!(
                        "export path escapes output directory: '{}'",
                        p.display()
                    ));
                }
            }
            dest_paths.push(p);
        }
        for ((_, content), p) in files.iter().zip(dest_paths.iter()) {
            fs::write(p, content).map_err(|e| format!("write '{}': {e}", p.display()))?;
        }
        let vc_path = norm_dir.join("HoareVCs.lean");
        let obj_path = norm_dir.join("ObjectTerms.lean");
        let exported_slots = pkg.object_terms.exported_data.len()
            + pkg.object_terms.exported_structs.len()
            + pkg.object_terms.exported_abstracts.len()
            + pkg.object_terms.exported_terms.len();
        Some((
            norm_dir,
            vc_path,
            obj_path,
            pkg.hoare_vcs.theorems.len(),
            exported_slots,
            pkg.object_terms.skipped_slots.len(),
        ))
    } else {
        None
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
        let lean_field = match &lean_summary {
            Some((dir, vc_path, obj_path, vc_count, slot_count, skipped_count)) => format!(
                ",\"lean_export\":{{\"dir\":{},\"hoare_vcs_file\":{},\"object_terms_file\":{},\"vc_theorems\":{vc_count},\"exported_slots\":{slot_count},\"skipped_slots\":{skipped_count}}}",
                json::escape(&dir.to_string_lossy()),
                json::escape(&vc_path.to_string_lossy()),
                json::escape(&obj_path.to_string_lossy()),
            ),
            None => String::new(),
        };
        println!(
            "{{\"status\":\"verified\",\"project\":{},\"ref\":{},\"stack_align\":{align},\"solved\":{},\"cached\":{},\"witnesses\":{},\"certificates\":[{}]{lean_field}}}",
            json::escape(proj),
            json::escape(ref_name),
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
        if let Some((dir, vc_path, obj_path, vc_count, slot_count, skipped_count)) = &lean_summary {
            println!(
                "EXPORTED LEAN 4 -> {} (HoareVCs={}, ObjectTerms={} slots [{} skipped]):\n  {}\n  {}",
                dir.display(),
                vc_count,
                slot_count,
                skipped_count,
                vc_path.display(),
                obj_path.display(),
            );
        }
    }
    Ok(())
}

fn cmd_mutate(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let mut json_mode = false;
    let mut timeout_ms: u64 = 250;
    let mut target: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_mode = true;
                i += 1;
            }
            "--timeout-ms" => {
                let raw = args
                    .get(i + 1)
                    .ok_or("--timeout-ms requires a millisecond integer")?;
                timeout_ms = raw
                    .parse()
                    .map_err(|_| format!("invalid --timeout-ms value '{raw}'"))?;
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown mutate flag '{other}'"));
            }
            other if target.is_none() => {
                target = Some(other);
                i += 1;
            }
            other => return Err(format!("unexpected mutate argument '{other}'")),
        }
    }
    let resolved = resolve_cli_layers(&db, &ctx.projects, target)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    let rep = match db.mutate_spec_laws(
        &resolved.root_spec_cas,
        proj,
        Duration::from_millis(timeout_ms),
    ) {
        Ok(r) => r,
        Err(e) => {
            if json_mode {
                println!(
                    "{{\"status\":\"error\",\"project\":{},\"ref\":{},\"error\":{}}}",
                    json::escape(proj),
                    json::escape(ref_name),
                    json::escape(&e.to_string())
                );
                mark_json_emitted();
            }
            return Err(e.to_string());
        }
    };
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
            "{{\"status\":{},\"project\":{},\"ref\":{},\"killed\":{},\"timed_out\":{},\"survived\":{},\"panicked\":{},\"inconclusive\":{},\"cached\":{},\"elapsed_ms\":{:.2},\"results\":[{}]}}",
            json::escape(if rep.all_caught() {
                "ok"
            } else if rep.panicked > 0 {
                "panicked"
            } else if rep.survived > 0 {
                "survived"
            } else if rep.inconclusive > 0 {
                "inconclusive"
            } else {
                "timed_out"
            }),
            json::escape(proj),
            json::escape(ref_name),
            rep.killed,
            rep.timed_out,
            rep.survived,
            rep.panicked,
            rep.inconclusive,
            rep.cached,
            rep.elapsed_ms,
            items.join(",")
        );
    } else {
        println!(
            "MUTATE {proj}/{ref_name}: killed={}, timed_out={}, survived={}, panicked={}, inconclusive={}, cached={} ({:.2} ms)",
            rep.killed,
            rep.timed_out,
            rep.survived,
            rep.panicked,
            rep.inconclusive,
            rep.cached,
            rep.elapsed_ms
        );
        for (name, outcome) in &rep.results {
            println!("  - {name:<24} {outcome:?}");
        }
    }
    if !rep.all_caught() {
        if json_mode {
            mark_json_emitted();
        }
        return Err(format!(
            "{} mutant(s) survived, {} panicked, {} inconclusive, {} unexpected timeout(s)!",
            rep.survived, rep.panicked, rep.inconclusive, rep.unexpected_timed_out
        ));
    }
    Ok(())
}

fn cmd_view(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let mut html_mode = false;
    let mut src_mode = false;
    let mut pos: Vec<&String> = Vec::new();
    for a in args {
        match a.as_str() {
            "--html" => html_mode = true,
            "--src" => src_mode = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown view flag '{other}'"));
            }
            _ => pos.push(a),
        }
    }
    let (target_ref, slot_arg) = if ctx.is_composite_project() {
        if let Some(extra) = pos.get(1) {
            return Err(format!("unexpected view argument '{extra}'"));
        }
        (None, pos.first().map(|s| s.as_str()))
    } else {
        if let Some(extra) = pos.get(2) {
            return Err(format!("unexpected view argument '{extra}'"));
        }
        (
            pos.first().map(|s| s.as_str()),
            pos.get(1).map(|s| s.as_str()),
        )
    };
    let resolved = resolve_cli_layers(&db, &ctx.projects, target_ref)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    let disp_h = resolved.display_hash();
    let commit_msg = resolved
        .commit_hash
        .as_ref()
        .and_then(|ch| db.get_commit(ch).ok())
        .map(|c| c.message)
        .unwrap_or_else(|| format!("anonymous composite ({})", ctx.display_projects()));
    let obj = db
        .resolve_spec(&resolved.root_spec_cas)
        .map_err(|e| e.to_string())?;

    if src_mode {
        if let Some(slot_arg) = slot_arg {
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

    // Interactive composed `-u` profile for view styling (strictly skipped under `--pure`!).
    let user_style = resolve_user_config(&db, &ctx.users, ctx.pure, false)?
        .and_then(|(lbl, u)| get_str_slot(&u, &["conf", "view", "asm_regs"]).map(|s| (lbl, s)));

    if let Some(slot_arg) = slot_arg {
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

    println!("=== {proj}/{ref_name} ({}) ===", disp_h.short_hex());
    println!("Message: {commit_msg}");
    if let Some(s) = get_str_slot(&obj, &["META", "doc", "summary"]) {
        println!("Summary: {s}");
    }
    if let Some(t) = get_str_slot(&obj, &["META", "doc", "tags"]) {
        println!("Tags:    {t}");
    }
    if let Some((lbl, style)) = user_style {
        println!("View:    {lbl} active (asm_regs={style})");
    } else {
        println!("View:    pure mode ({} disabled)", ctx.users.join(" + "));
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
    let mut json_mode = false;
    let mut threshold: Option<u32> = None;
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_mode = true,
            "--threshold" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--threshold requires a non-negative integer value")?;
                threshold = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --threshold value '{v}'"))?,
                );
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown query flag '{other}'"));
            }
            other => pos.push(other),
        }
        i += 1;
    }
    if threshold.is_some() && pos.first().copied() != Some("autopar") {
        return Err("--threshold is only valid for 'glam query autopar'".into());
    }
    match pos.first().copied() {
        Some("spec-hash") => {
            if let Some(extra) = pos.get(2) {
                return Err(format!("unexpected query spec-hash argument '{extra}'"));
            }
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(1).copied())?;
            let proj = &resolved.project_label;
            let ref_name = &resolved.ref_label;
            let ch = resolved.display_hash();
            let obj = db
                .resolve_spec(&resolved.root_spec_cas)
                .map_err(|e| e.to_string())?;
            let spec_uri = obj.root_spec.to_uri_string();
            if json_mode {
                println!(
                    "{{\"project\":{},\"ref\":{},\"commit\":{},\"spec_hash\":{}}}",
                    json::escape(proj),
                    json::escape(ref_name),
                    json::escape(&ch.to_uri_string()),
                    json::escape(&spec_uri)
                );
            } else {
                println!("{spec_uri}");
            }
            Ok(())
        }
        Some("slots") => {
            if let Some(extra) = pos.get(2) {
                return Err(format!("unexpected query slots argument '{extra}'"));
            }
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(1).copied())?;
            let proj = &resolved.project_label;
            let ref_name = &resolved.ref_label;
            let ch = resolved.display_hash();
            let obj = db
                .resolve_spec(&resolved.root_spec_cas)
                .map_err(|e| e.to_string())?;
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
                    json::escape(proj),
                    json::escape(ref_name),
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
            if let Some(extra) = pos.get(2) {
                return Err(format!("unexpected query mro argument '{extra}'"));
            }
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(1).copied())?;
            let proj = &resolved.project_label;
            let ref_name = &resolved.ref_label;
            let obj = db
                .resolve_spec(&resolved.root_spec_cas)
                .map_err(|e| e.to_string())?;
            if json_mode {
                let items: Vec<String> = obj
                    .mro
                    .iter()
                    .map(|ms| {
                        format!(
                            "{{\"spec\":{},\"edge_map\":{}}}",
                            json::escape(&ms.spec.to_uri_string()),
                            json::escape(&format!("{:?}", ms.edge_map))
                        )
                    })
                    .collect();
                println!(
                    "{{\"project\":{},\"ref\":{},\"mro\":[{}]}}",
                    json::escape(proj),
                    json::escape(ref_name),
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
            if let Some(extra) = pos.get(3) {
                return Err(format!("unexpected query footprint argument '{extra}'"));
            }
            let slot_str = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query footprint <slot> [<ref>] [--json]")?;
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(2).copied())?;
            let obj = db
                .resolve_spec(&resolved.root_spec_cas)
                .map_err(|e| e.to_string())?;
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
            if let Some(extra) = pos.get(3) {
                return Err(format!("unexpected query blast argument '{extra}'"));
            }
            let slot_str = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query blast <slot> [<ref>] [--json]")?;
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(2).copied())?;
            let obj = db
                .resolve_spec(&resolved.root_spec_cas)
                .map_err(|e| e.to_string())?;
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
        Some("autopar") => {
            if let Some(extra) = pos.get(3) {
                return Err(format!("unexpected query autopar argument '{extra}'"));
            }
            let slot_str = pos
                .get(1)
                .copied()
                .ok_or("usage: glam query autopar <slot> [<ref>] [--threshold N] [--json]")?;
            let resolved = resolve_cli_layers(&db, &ctx.projects, pos.get(2).copied())?;
            // `R1V-S5-03`: run full cached QTT `check_spec` before AutoPar analysis!
            let obj = db
                .check_spec(&resolved.root_spec_cas, &resolved.project_label, None)
                .map_err(|e| e.to_string())?
                .resolved;
            let sp = SlotPath::new(slot_str.split('.'));
            let mut cfg = glam_obj::AutoParConfig::default();
            if let Some(t) = threshold {
                cfg.par_cost_threshold = t;
            }
            let prog =
                glam_obj::compile_and_autopar_slot(&obj, &glam_eval::std_eval_env(), &sp, cfg)
                    .map_err(|e| format!("autopar failed: {e}"))?;
            let st = &prog.stats;
            if json_mode {
                let conflicts: Vec<String> = st
                    .serialized_conflicts
                    .iter()
                    .map(|c| {
                        let path_s: Vec<String> = c.path.iter().map(usize::to_string).collect();
                        format!(
                            "{{\"step_a\":{},\"step_b\":{},\"path\":[{}],\"reason\":{}}}",
                            c.step_a,
                            c.step_b,
                            path_s.join(","),
                            json::escape(&c.reason)
                        )
                    })
                    .collect();
                println!(
                    "{{\"slot\":{},\"inferred_forks\":{},\"parallelized_branches\":{},\"confluent_joins\":{},\"array_disjoint_joins\":{},\"skipped_below_cost_threshold\":{},\"serialized_conflicts\":[{}]}}",
                    json::escape(slot_str),
                    st.inferred_forks,
                    st.parallelized_branches,
                    st.confluent_joins,
                    st.array_disjoint_joins,
                    st.skipped_below_cost_threshold,
                    conflicts.join(",")
                );
            } else {
                println!("AutoPar diagnostics for '{slot_str}':");
                println!("  inferred_forks:               {}", st.inferred_forks);
                println!(
                    "  parallelized_branches:        {}",
                    st.parallelized_branches
                );
                println!("  confluent_joins:              {}", st.confluent_joins);
                println!(
                    "  array_disjoint_joins:         {}",
                    st.array_disjoint_joins
                );
                println!(
                    "  skipped_below_cost_threshold: {}",
                    st.skipped_below_cost_threshold
                );
                if st.serialized_conflicts.is_empty() {
                    println!("  serialized_conflicts:         (none)");
                } else {
                    println!(
                        "  serialized_conflicts ({}):",
                        st.serialized_conflicts.len()
                    );
                    for c in &st.serialized_conflicts {
                        println!(
                            "    - step {} vs step {} at path {:?}: {}",
                            c.step_a, c.step_b, c.path, c.reason
                        );
                    }
                }
            }
            Ok(())
        }
        Some("search") => {
            if let Some(extra) = pos.get(2) {
                return Err(format!("unexpected query search argument '{extra}'"));
            }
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
        _ => Err(
            "usage: glam query spec-hash|slots|mro|footprint|blast|autopar|search ... [--json]"
                .into(),
        ),
    }
}

fn cmd_diff(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let mut json_mode = false;
    let mut pos: Vec<&str> = Vec::new();
    for a in args {
        match a.as_str() {
            "--json" => json_mode = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown diff flag '{other}'"));
            }
            other => pos.push(other),
        }
    }
    let a = pos
        .first()
        .copied()
        .ok_or("usage: glam diff <ref-a> <ref-b> [--json]")?;
    let b = pos
        .get(1)
        .copied()
        .ok_or("usage: glam diff <ref-a> <ref-b> [--json]")?;
    if let Some(extra) = pos.get(2) {
        return Err(format!("unexpected diff argument '{extra}'"));
    }
    let default_proj = ctx
        .projects
        .first()
        .filter(|p| is_plain_project_name(p))
        .map(String::as_str)
        .unwrap_or("main");
    let ra_t = resolve_single_specifier(&db, default_proj, a)?;
    let rb_t = resolve_single_specifier(&db, default_proj, b)?;
    let diffs = db
        .semantic_diff_specs(&ra_t.root_spec_cas, &rb_t.root_spec_cas)
        .map_err(|e| e.to_string())?;
    let pa = &ra_t.project_label;
    let ra = &ra_t.ref_label;
    let cha = ra_t.display_hash();
    let pb = &rb_t.project_label;
    let rb = &rb_t.ref_label;
    let chb = rb_t.display_hash();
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
    let mut out_dir: Option<PathBuf> = None;
    let mut target_slot: Option<SlotPath> = None;
    let mut entry_path: Option<String> = None;
    let mut target_ref: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                let d = args.get(i + 1).ok_or("missing output directory")?;
                out_dir = Some(PathBuf::from(d));
                i += 2;
            }
            "-t" | "--target" => {
                let s = args.get(i + 1).ok_or("--target requires a slot path")?;
                target_slot = Some(SlotPath::from_dotted(s));
                i += 2;
            }
            "-e" | "--entry" => {
                let e = args.get(i + 1).ok_or("--entry requires a relative path")?;
                entry_path = Some(e.clone());
                i += 2;
            }
            other if !other.starts_with('-') && target_ref.is_none() => {
                target_ref = Some(other);
                i += 1;
            }
            other => {
                return Err(format!(
                    "unexpected extract argument '{other}' (usage: glam extract [<ref>] [--target <slot>] [--entry <path>] -o <out-dir>)"
                ));
            }
        }
    }
    let out_dir = out_dir
        .ok_or("usage: glam extract [<ref>] [--target <slot>] [--entry <path>] -o <out-dir>")?;
    let resolved = resolve_cli_layers(&db, &ctx.projects, target_ref)?;
    let proj = &resolved.project_label;
    let ref_name = &resolved.ref_label;
    // Strictly pure extraction: never touches `<user>/head`!
    let (bin_hash, files) = db
        .extract_spec_artifacts_entry(
            &resolved.root_spec_cas,
            proj,
            &out_dir,
            target_slot.as_ref(),
            entry_path.as_deref(),
        )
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
    let mut with_proofs = false;
    let mut out_path: Option<PathBuf> = None;
    let mut target: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--with-proofs" => {
                with_proofs = true;
                i += 1;
            }
            "-o" | "--out" => {
                let p = args.get(i + 1).ok_or("missing output file")?;
                out_path = Some(PathBuf::from(p));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown export flag '{other}'"));
            }
            other if target.is_none() => {
                target = Some(other);
                i += 1;
            }
            other => return Err(format!("unexpected export argument '{other}'")),
        }
    }
    let out_path = out_path.ok_or("usage: glam export [<ref>] -o <file.glam> [--with-proofs]")?;
    let resolved = resolve_cli_layers(&db, &ctx.projects, target)?;
    let root_h = resolved.display_hash();
    let (bytes, sum) = db
        .export_bundle(
            &resolved.project_label,
            &resolved.ref_label,
            root_h,
            with_proofs,
        )
        .map_err(|e| e.to_string())?;
    let norm_out = reject_symlink_path(&out_path, "export output path")?;
    if let Some(parent) = norm_out.parent()
        && !parent.as_os_str().is_empty()
        && parent != Path::new("/")
        && parent != std::env::temp_dir()
    {
        let _ = reject_symlink_path(parent, "export output directory")?;
    }
    fs::write(&norm_out, &bytes).map_err(|e| e.to_string())?;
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

/// Normalize `path` via `components().collect()` before checking `lstat(2)` symlink metadata
/// so trailing `/` or `/.` cannot bypass symlink refusal (`R15-S5-02`, `R16-HB-L3`/`L4`).
fn reject_symlink_path(path: &Path, label: &str) -> Result<PathBuf, String> {
    let norm: PathBuf = path.components().collect();
    if norm.as_os_str().is_empty() {
        return Err(format!("invalid empty {label}"));
    }
    if norm
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_symlink())
    {
        return Err(format!(
            "refusing to traverse or overwrite symlink at '{}'",
            path.display()
        ));
    }
    Ok(norm)
}

fn cmd_import(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    let db = open_db(ctx)?;
    let mut path: Option<&str> = None;
    let mut lazy = false;
    let mut trust = false;
    let mut as_raw: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lazy-proofs" => {
                lazy = true;
                i += 1;
            }
            "--trust-proofs" => {
                trust = true;
                i += 1;
            }
            "--as" => {
                as_raw = Some(
                    args.get(i + 1)
                        .ok_or("--as requires <project/ref>")?
                        .as_str(),
                );
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown import flag '{other}'"));
            }
            other if path.is_none() => {
                path = Some(other);
                i += 1;
            }
            other => return Err(format!("unexpected import argument '{other}'")),
        }
    }
    if trust && lazy {
        return Err("cannot specify both --lazy-proofs and --trust-proofs".into());
    }
    let path = path.ok_or(
        "usage: glam import <file.glam> [--as <project/ref>] [--lazy-proofs | --trust-proofs]",
    )?;
    let mode = if trust {
        ProofImportMode::TrustExternal("cli:--trust-proofs".into())
    } else if lazy {
        ProofImportMode::Lazy
    } else {
        ProofImportMode::VerifyEager
    };
    let as_override = as_raw.map(|s| match s.split_once('/') {
        Some((p, r)) => (p, r),
        None => (s, "head"),
    });
    let mut protected_users: Vec<&str> = vec!["user"];
    for u in &ctx.users {
        if let Some(pfx) = crate::layers::extract_user_project_prefix(u)
            && !protected_users.contains(&pfx)
        {
            protected_users.push(pfx);
        }
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let sum = db
        .import_bundle_with_protected_users(&bytes, as_override, &protected_users, &mode)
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
            if let Some(extra) = args.get(3) {
                return Err(format!("unexpected remote add argument '{extra}'"));
            }
            let name = args.get(1).ok_or("usage: glam remote add <name> <url>")?;
            let url = args.get(2).ok_or("usage: glam remote add <name> <url>")?;
            if name.starts_with('-') || url.starts_with('-') {
                return Err("usage: glam remote add <name> <url>".into());
            }
            db.upsert_remote(name, url).map_err(|e| e.to_string())?;
            println!("Configured remote '{name}' -> {url}");
            Ok(())
        }
        None | Some("list") => {
            if let Some(extra) = args.get(1) {
                return Err(format!("unexpected remote list argument '{extra}'"));
            }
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
            if let Some(extra) = args.get(1) {
                return Err(format!("unexpected remote status argument '{extra}'"));
            }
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
    let mut trust_proofs = false;
    let mut lazy_proofs = false;
    let mut as_target: Option<(String, String)> = None;
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trust-proofs" => {
                trust_proofs = true;
                i += 1;
            }
            "--lazy-proofs" => {
                lazy_proofs = true;
                i += 1;
            }
            "--as" => {
                let s = args
                    .get(i + 1)
                    .ok_or("--as requires <project/ref>")?
                    .as_str();
                let pair = match s.split_once('/') {
                    Some((p, r)) => (p.to_string(), r.to_string()),
                    None => (s.to_string(), "head".to_string()),
                };
                validate_ref_target(&pair.0, &pair.1).map_err(|e| e.to_string())?;
                as_target = Some(pair);
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown pull flag '{other}'"));
            }
            other => {
                pos.push(other);
                i += 1;
            }
        }
    }
    if trust_proofs && lazy_proofs {
        return Err("cannot specify both --lazy-proofs and --trust-proofs".into());
    }
    let remote_or_url = *pos
        .first()
        .ok_or("usage: glam pull <remote|url> <project/ref|hash> [--as <project/ref>]")?;
    let target = *pos
        .get(1)
        .ok_or("usage: glam pull <remote|url> <project/ref|hash> [--as <project/ref>]")?;
    if pos.len() > 2 {
        return Err(format!("unexpected pull argument '{}'", pos[2]));
    }

    let (remote_name, base_url) = if remote_or_url.starts_with("http://") {
        (remote_or_url.to_string(), remote_or_url.to_string())
    } else {
        let r = db
            .get_remote(remote_or_url)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("unknown remote '{remote_or_url}'"))?;
        (r.name, r.url)
    };

    let mode = if trust_proofs {
        ProofImportMode::TrustExternal(format!("remote:{remote_name}"))
    } else if lazy_proofs {
        ProofImportMode::Lazy
    } else {
        ProofImportMode::VerifyEager
    };

    let (root_hash, tracking_info) = if let Some((rproj, rref)) = target.split_once('/') {
        if as_target.is_none() {
            validate_ref_target(rproj, rref).map_err(|e| e.to_string())?;
        }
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

    let proj_hint = as_target
        .as_ref()
        .map(|(p, _)| p.as_str())
        .or_else(|| tracking_info.as_ref().map(|t| t.0.as_str()))
        .unwrap_or("pulled");

    let expected_root_spec = tracking_info.as_ref().map(|t| &t.3);
    let sum = crate::http_client::pull_cas_wavefront_checked(
        &db,
        &base_url,
        &root_hash,
        proj_hint,
        &mode,
        expected_root_spec,
        crate::http_client::MAX_PULL_BYTES,
    )?;

    if let Some((rproj, rref, ch, sh, etag)) = tracking_info {
        let (local_proj, local_ref) = as_target.unwrap_or((rproj.clone(), rref.clone()));
        validate_ref_target(&local_proj, &local_ref).map_err(|e| e.to_string())?;
        let env = db
            .get_envelope(&ch)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("pulled hash {ch} missing from store"))?;
        if env.kind != NodeKind::Commit {
            return Err(format!(
                "remote ref '{rproj}/{rref}' returned {} envelope {ch}, expected commit",
                env.kind.name()
            ));
        }
        let commit = glam_db::unpack_commit_envelope(&env).map_err(|e| e.to_string())?;
        if commit.root_spec != sh {
            return Err(format!(
                "remote ref '{rproj}/{rref}' advertised root_spec {sh} != commit.root_spec {}",
                commit.root_spec
            ));
        }
        let spec_env = db
            .get_envelope(&commit.root_spec)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!(
                    "pulled commit root_spec {} missing from store",
                    commit.root_spec
                )
            })?;
        if spec_env.kind != NodeKind::Spec {
            return Err(format!(
                "pulled commit root_spec {} is {}, expected spec",
                commit.root_spec,
                spec_env.kind.name()
            ));
        }

        db.upsert_remote_ref(&RemoteRefEntry {
            remote: remote_name.clone(),
            project: rproj,
            ref_name: rref,
            commit_hash: ch.clone(),
            root_spec_hash: sh,
            etag,
            checked_at: now_unix_s(),
        })
        .map_err(|e| e.to_string())?;
        db.upsert_ref(&RefEntry {
            project: local_proj.clone(),
            ref_name: local_ref.clone(),
            kind: RefKind::RemoteTracking,
            commit_hash: ch.clone(),
            base_commit: None,
            change_id: None,
            updated_at: now_unix_s(),
        })
        .map_err(|e| e.to_string())?;
        db.refresh_discovery_for_ref(&local_proj, &local_ref, &ch)
            .map_err(|e| e.to_string())?;
        println!(
            "Pulled {local_proj}/{local_ref} -> {} (fetched={}, already_local={}, waves={}, proofs_verified={})",
            sum.root_hash.short_hex(),
            sum.fetched_envelopes,
            sum.already_local,
            sum.waves,
            sum.proofs_verified
        );
    } else if let Some((local_proj, local_ref)) = as_target {
        validate_ref_target(&local_proj, &local_ref).map_err(|e| e.to_string())?;
        let env = db
            .get_envelope(&root_hash)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("pulled hash {root_hash} missing from store"))?;
        if env.kind != NodeKind::Commit {
            return Err(format!(
                "cannot bind --as '{local_proj}/{local_ref}' to non-commit {} envelope {root_hash}",
                env.kind.name()
            ));
        }
        let commit = glam_db::unpack_commit_envelope(&env).map_err(|e| e.to_string())?;
        let spec_env = db
            .get_envelope(&commit.root_spec)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!(
                    "pulled commit root_spec {} missing from store",
                    commit.root_spec
                )
            })?;
        if spec_env.kind != NodeKind::Spec {
            return Err(format!(
                "pulled commit root_spec {} is {}, expected spec",
                commit.root_spec,
                spec_env.kind.name()
            ));
        }
        db.upsert_ref(&RefEntry {
            project: local_proj.clone(),
            ref_name: local_ref.clone(),
            kind: RefKind::RemoteTracking,
            commit_hash: root_hash.clone(),
            base_commit: None,
            change_id: None,
            updated_at: now_unix_s(),
        })
        .map_err(|e| e.to_string())?;
        db.refresh_discovery_for_ref(&local_proj, &local_ref, &root_hash)
            .map_err(|e| e.to_string())?;
        println!(
            "Pulled CAS closure -> {local_proj}/{local_ref} ({}, fetched={}, already_local={}, waves={}, proofs_verified={})",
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
            if let Some(extra) = args.get(1) {
                return Err(format!("unexpected cache stats argument '{extra}'"));
            }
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
            let mut keep_proofs = false;
            let mut only: Option<CacheCategory> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--keep-proofs" => {
                        keep_proofs = true;
                        i += 1;
                    }
                    "--only" => {
                        let cat = args
                            .get(i + 1)
                            .filter(|v| !v.starts_with('-'))
                            .ok_or(
                                "--only requires a category: facts|proofs|mutations|index|blobs",
                            )?
                            .as_str();
                        let parsed = CacheCategory::parse(cat).ok_or_else(|| {
                            format!(
                                "unknown cache category '{cat}' (expected: facts, proofs, mutations, index, blobs)"
                            )
                        })?;
                        only = Some(parsed);
                        i += 2;
                    }
                    other => return Err(format!("unknown cache clear argument '{other}'")),
                }
            }
            if only == Some(CacheCategory::Proofs) && keep_proofs {
                return Err(
                    "conflicting flags: --only proofs cannot be combined with --keep-proofs".into(),
                );
            }
            let only_str = only.map(CacheCategory::as_str);
            let n = db
                .clear_cache(only_str, keep_proofs)
                .map_err(|e| e.to_string())?;
            println!("Cleared {n} cache entries (keep_proofs={keep_proofs}, only={only_str:?})");
            Ok(())
        }
        Some(other) => Err(format!("unknown cache subcommand '{other}'")),
    }
}

const MAX_USER_MACRO_DEPTH: usize = 16;

fn cmd_user_macro(ctx: &CliContext, macro_name: &str) -> Result<(), String> {
    if ctx.pure {
        return Err(format!(
            "user macro ':{macro_name}' is disabled in --pure mode"
        ));
    }
    if ctx.macro_stack.iter().any(|m| m == macro_name) {
        let chain = ctx
            .macro_stack
            .iter()
            .map(|m| format!(":{m}"))
            .collect::<Vec<_>>()
            .join(" -> ");
        return Err(format!(
            "cyclic user macro expansion detected: {chain} -> :{macro_name}"
        ));
    }
    if ctx.macro_stack.len() >= MAX_USER_MACRO_DEPTH {
        return Err(format!(
            "user macro expansion depth exceeded (max {MAX_USER_MACRO_DEPTH})"
        ));
    }
    let db = open_db(ctx)?;
    let (user_label, user_obj) =
        resolve_user_config(&db, &ctx.users, false, true)?.ok_or_else(|| {
            format!(
                "user profile '{}' not found (run `glam init`)",
                ctx.users.join(" + ")
            )
        })?;
    let pipeline = get_str_slot(&user_obj, &["conf", "cli", macro_name])
        .ok_or_else(|| format!("macro 'conf.cli.{macro_name}' not defined in {user_label}"))?;
    println!(
        "Running user macro ':{macro_name}' (from {user_label}) -> [{pipeline}] on project '{}'",
        ctx.display_projects()
    );
    let mut next_ctx = ctx.clone();
    next_ctx.macro_stack.push(macro_name.to_string());
    for step in split_shell_pipeline(&pipeline)? {
        let tokens = split_shell_words(&step)?;
        if !tokens.is_empty() {
            dispatch(&next_ctx, &tokens)?;
        }
    }
    Ok(())
}

/// Split a shell line into argument tokens honoring `'...'`, `"..."`, and `\` escapes (AUD-081).
pub(crate) fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                } else {
                    cur.push(c);
                }
            }
            Some('"') => {
                if c == '"' {
                    quote = None;
                } else if c == '\\' {
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                    } else {
                        return Err("unterminated escape in double-quoted shell string".into());
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    in_token = true;
                }
                '\\' => {
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                        in_token = true;
                    } else {
                        return Err("trailing backslash in shell command".into());
                    }
                }
                c if c.is_whitespace() => {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                _ => {
                    cur.push(c);
                    in_token = true;
                }
            },
            _ => unreachable!(),
        }
    }
    if let Some(q) = quote {
        return Err(format!("unterminated {q} quote in shell command"));
    }
    if in_token {
        out.push(cur);
    }
    Ok(out)
}

fn split_shell_pipeline(input: &str) -> Result<Vec<String>, String> {
    let mut steps = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                }
                cur.push(c);
            }
            Some('"') => {
                if c == '"' {
                    quote = None;
                    cur.push(c);
                } else if c == '\\' {
                    cur.push(c);
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    cur.push(c);
                }
                '\\' => {
                    cur.push(c);
                    if let Some(esc) = chars.next() {
                        cur.push(esc);
                    }
                }
                ';' => {
                    steps.push(std::mem::take(&mut cur));
                }
                _ => cur.push(c),
            },
            _ => unreachable!(),
        }
    }
    if let Some(q) = quote {
        return Err(format!("unterminated {q} quote in macro pipeline"));
    }
    steps.push(cur);
    Ok(steps)
}

pub(crate) fn parse_shell_initial_target(raw: &str) -> (String, String) {
    let mut cur_proj = raw.to_string();
    let mut cur_ref = String::from("head");
    if !cur_proj.starts_with("http://")
        && !cur_proj.starts_with("https://")
        && !cur_proj.starts_with("file://")
        && !cur_proj.starts_with("glam:")
        && !cur_proj.starts_with('(')
        && !cur_proj.starts_with('@')
        && !cur_proj.starts_with("./")
        && !cur_proj.starts_with("../")
        && !cur_proj.starts_with('/')
        && !cur_proj.ends_with(".glam")
        && let Some((p, r)) = cur_proj.clone().split_once('/')
    {
        cur_proj = p.to_string();
        cur_ref = r.to_string();
    }
    (cur_proj, cur_ref)
}

pub(crate) fn shell_target_spec(
    db: &GlamDb,
    cur_proj: &str,
    cur_ref: &str,
    tokens: &[String],
) -> String {
    let sub_cmd = tokens.first().map(String::as_str).unwrap_or("");
    let parsed_cmd = CliCommand::from_name(sub_cmd);
    if parsed_cmd.is_some_and(CliCommand::is_shell_project_scoped) {
        return cur_proj.to_string();
    }
    // Collect positional (non-flag) arguments after `sub_cmd` so an explicit `<ref>`
    // argument routes to `cur_proj` instead of composing on top of `cur_proj/cur_ref` (`R4-S5-08`).
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if matches!(
            tok,
            "--timeout-ms"
                | "--threads"
                | "--threshold"
                | "-t"
                | "--target"
                | "-o"
                | "--out"
                | "-e"
                | "--entry"
                | "--export-lean"
        ) {
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        pos.push(tok);
        i += 1;
    }
    let has_explicit_ref = match parsed_cmd {
        Some(
            CliCommand::Check
            | CliCommand::Verify
            | CliCommand::Mutate
            | CliCommand::Extract
            | CliCommand::Export,
        ) => !pos.is_empty(),
        Some(CliCommand::Eval) => pos.len() >= 2,
        Some(CliCommand::View) => {
            pos.len() >= 2 || (pos.len() == 1 && db.resolve_target(cur_proj, Some(pos[0])).is_ok())
        }
        Some(CliCommand::Query) => match pos.first().copied() {
            Some("spec-hash" | "slots" | "mro") => pos.len() >= 2,
            Some("footprint" | "blast" | "autopar") => pos.len() >= 3,
            Some("search") => true,
            _ => false,
        },
        Some(
            CliCommand::Init
            | CliCommand::SeedDemo
            | CliCommand::Project
            | CliCommand::Draft
            | CliCommand::Edit
            | CliCommand::Tx
            | CliCommand::Land
            | CliCommand::Diff
            | CliCommand::Import
            | CliCommand::Remote
            | CliCommand::Pull
            | CliCommand::Cache
            | CliCommand::Shell
            | CliCommand::Serve,
        ) => true,
        None => false,
    };
    if has_explicit_ref || cur_ref == "head" || !crate::layers::is_plain_project_name(cur_proj) {
        cur_proj.to_string()
    } else if cur_ref.starts_with('@') {
        cur_ref.to_string()
    } else {
        format!("{cur_proj}/{cur_ref}")
    }
}

pub(crate) fn apply_shell_cd(cwd_prefix: &mut Vec<String>, seg: &str) {
    if seg.starts_with('/') {
        cwd_prefix.clear();
    }
    for part in seg.trim_start_matches('/').split('/') {
        match part {
            "" | "." => {}
            ".." => {
                cwd_prefix.pop();
            }
            dotted => {
                for s in dotted.split('.') {
                    if !s.is_empty() {
                        cwd_prefix.push(s.to_string());
                    }
                }
            }
        }
    }
}

fn cmd_shell(ctx: &CliContext, args: &[String]) -> Result<(), String> {
    if let Some(extra) = args.first() {
        return Err(format!("unexpected shell argument '{extra}'"));
    }
    let db = open_db(ctx)?;
    let (mut cur_proj, mut cur_ref) =
        parse_shell_initial_target(ctx.projects.first().map(String::as_str).unwrap_or("main"));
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
        let tokens = match split_shell_words(&line) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: {e}");
                continue;
            }
        };
        if tokens.is_empty() {
            continue;
        }
        match tokens[0].as_str() {
            "quit" | "exit" => break,
            "use" => {
                let Some(arg) = tokens.get(1) else {
                    eprintln!("usage: use <project/ref|ref>");
                    continue;
                };
                match db.resolve_target(&cur_proj, Some(arg)) {
                    Ok((resolved_proj, resolved_ref, _)) => {
                        cur_proj = resolved_proj;
                        cur_ref = resolved_ref;
                        cwd_prefix.clear();
                    }
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            "cd" => match tokens.get(1).map(String::as_str) {
                None | Some("/") => cwd_prefix.clear(),
                Some(seg) => apply_shell_cd(&mut cwd_prefix, seg),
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
                let target_spec = shell_target_spec(&db, &cur_proj, &cur_ref, &tokens);
                let sub_ctx = CliContext {
                    home: ctx.home.clone(),
                    projects: vec![target_spec],
                    users: ctx.users.clone(),
                    pure: ctx.pure,
                    macro_stack: Vec::new(),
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
    let mut bind = "127.0.0.1:7420";
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                bind = args
                    .get(i + 1)
                    .ok_or("--bind requires an address (e.g. 127.0.0.1:7420)")?
                    .as_str();
                i += 2;
            }
            other => return Err(format!("unknown serve argument '{other}'")),
        }
    }
    http_server::serve_forever(ctx.home.clone(), bind, ctx.users.clone(), ctx.pure)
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

pub(crate) fn format_help_text() -> String {
    let mut out = String::from(
        "glam — General Language Assembly CLI & AI-Native Code Database\n\
         \n\
         Global options:\n\
           --home <PATH>         Override $GLAM_HOME (default: ~/.glam)\n\
           -p, --project <SPEC>  Assembly layer (repeatable; ref, @<alg>:<hex>, URL, .glam, (...) / glam:(...))\n\
           -u, --user <SPEC>     Config layer (repeatable; same uniform specifier grammar; default: 'user')\n\
           --pure, --no-user     Disable user config composition\n\
         \n\
         Commands:\n",
    );
    for cmd in CliCommand::ALL {
        out.push_str(cmd.help_line());
        out.push('\n');
    }
    out.push_str("  :<macro>                               Execute conf.cli.<macro> from composed -u profile\n");
    out
}

fn print_help() {
    print!("{}", format_help_text());
}
