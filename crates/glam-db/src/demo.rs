//! Demo project seeder populating `$GLAM_HOME` with real Scenario A & B objects:
//! - `main/head`: RV64I ABI (`abi.stack_align = 16`), diamond `ModCycles` + `ModCryptoTaint`
//!   cooperative `base` chaining (`exec_add`), late-bound `OpProto`/`Op_ADD`/`Op_CZERO_EQZ`,
//!   `fn_report`, `fn_log_add`, plus typed in-object `doc.*` and `view.html` slots.
//! - `main/align-32`: Downstream deep override (`abi.stack_align = 32`) demonstrating
//!   incremental QTT & Hoare VC cache reuse.
//! - `user/head`: User CLI macros (`user.cli.smoke`, `user.cli.inspect`) & viewer settings.

use glam_hash::ContentHash;
use glam_kernel::{Term, Usage};
use glam_obj::{
    ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SlotPath, SpecDelta, SpecNode,
    SpecStore, base_ref,
};

use crate::backend::{StorageBackend, now_unix_s};
use crate::error::DbError;
use crate::types::{CommitNode, FootprintSummary, RefEntry, RefKind};
use crate::vcs::GlamDb;

/// Seed realistic verified Scenario A & B projects into `db`.
pub fn seed_demo_projects(db: &GlamDb) -> Result<(ContentHash, ContentHash), DbError> {
    db.init_defaults()?;

    let mut store = SpecStore::new();
    let u64_fn = Term::arrow(Usage::Many, Term::U64Ty, Term::U64Ty);
    let exec_add_path = SlotPath::single("exec_add");

    let comm_mixin = store.insert(SpecNode::new().with_clause(SlotClause::new(
        SlotPath::single("is_commutative"),
        ClauseKind::Introduce {
            contract: Term::BoolTy,
            body: SlotBody::term(Term::BoolVal(true), vec![]),
        },
    )));

    let op_proto = SpecNode::new().with_clause(SlotClause::new(
        SlotPath::single("encode"),
        ClauseKind::Abstract {
            contract: Term::U64Ty,
        },
    ));
    let op_add = SpecNode::new()
        .with_parent(ParentEdge::late_bound(SlotPath::single("OpProto")))
        .with_clause(SlotClause::new(
            SlotPath::single("encode"),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(Term::U64Val(0x33), vec![]),
                uses_base: false,
            },
        ));

    // Base RV64I specification with typed in-object `doc.*` and `view.html` slots!
    let rv64_base = store.insert(
        SpecNode::new()
            .with_clause(SlotClause::new(
                SlotPath::new(["doc", "summary"]),
                ClauseKind::Introduce {
                    contract: Term::StrTy,
                    body: SlotBody::term(
                        Term::StrVal("RV64I verified direct-style assembly system (Scenario A + B)".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["doc", "tags"]),
                ClauseKind::Introduce {
                    contract: Term::StrTy,
                    body: SlotBody::term(
                        Term::StrVal("rv64i,hoare,pcc,c3-diamond,direct-style".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["doc", "fn_log_add"]),
                ClauseKind::Introduce {
                    contract: Term::StrTy,
                    body: SlotBody::term(
                        Term::StrVal("Adds (a0, a1); logs 'zero!' via fn_report on zero sum; preserves sp/s0/ra.".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["view", "html"]),
                ClauseKind::Introduce {
                    contract: Term::StrTy,
                    body: SlotBody::term(
                        Term::StrVal(
                            "<section><h2>RV64I Verified Assembly</h2>\
                             <p>Composes <code>ModCycles</code> + <code>ModCryptoTaint</code> via cooperative <code>@base</code> chaining and proves <code>fn_log_add</code> under BV64 Hoare logic.</p>\
                             <ul><li><strong>ABI</strong>: configurable <code>abi.stack_align</code></li>\
                             <li><strong>Artifact</strong>: proof-erased <code>/bin/fn_log_add</code> + sidecar <code>/proofs/</code></li></ul></section>".into(),
                        ),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "stack_align"]),
                ClauseKind::Introduce {
                    contract: Term::U64Ty,
                    body: SlotBody::term(Term::U64Val(16), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_report"),
                ClauseKind::Introduce {
                    contract: u64_fn.clone(),
                    body: SlotBody::term(Term::lam(Usage::Many, Term::U64Ty, Term::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_log_add"),
                ClauseKind::Introduce {
                    contract: Term::U64Ty,
                    body: SlotBody::term(
                        Term::app(
                            Term::Global("fn_report".into()),
                            Term::Global("abi.stack_align".into()),
                        ),
                        vec![
                            ReadDep::Interface(SlotPath::single("fn_report")),
                            ReadDep::Impl(SlotPath::new(["abi", "stack_align"])),
                        ],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Introduce {
                    contract: u64_fn.clone(),
                    body: SlotBody::term(Term::lam(Usage::Many, Term::U64Ty, Term::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("OpProto"),
                ClauseKind::Introduce {
                    contract: Term::Type(0),
                    body: SlotBody::NestedSpec(op_proto),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_ADD"),
                ClauseKind::Introduce {
                    contract: Term::Type(0),
                    body: SlotBody::NestedSpec(op_add),
                },
            )),
    );

    // Diamond branch 1: `ModCycles` (cooperative `base` wrapper + `OpProto.cycle_cost`)
    let mod_cycles = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(rv64_base))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        Term::lam(
                            Usage::Many,
                            Term::U64Ty,
                            Term::app(
                                Term::Global("wrap_cycles".into()),
                                Term::app(base_ref(&exec_add_path), Term::Var(0)),
                            ),
                        ),
                        vec![ReadDep::BaseInterface(exec_add_path.clone())],
                    ),
                    uses_base: true,
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("OpProto"),
                ClauseKind::Extend(SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("cycle_cost"),
                        ClauseKind::Abstract {
                            contract: Term::U64Ty,
                        },
                    )],
                    ..Default::default()
                }),
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_ADD"),
                ClauseKind::Extend(SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("cycle_cost"),
                        ClauseKind::Override {
                            contract: None,
                            body: SlotBody::term(Term::U64Val(1), vec![]),
                            uses_base: false,
                        },
                    )],
                    ..Default::default()
                }),
            )),
    );

    // Diamond branch 2: `ModCryptoTaint` (cooperative `base` wrapper + `Op_CZERO_EQZ` + mixin)
    let op_czero = SpecNode::new()
        .with_parent(ParentEdge::late_bound(SlotPath::single("OpProto")))
        .with_clause(SlotClause::new(
            SlotPath::single("encode"),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(Term::U64Val(0x0E00_5033), vec![]),
                uses_base: false,
            },
        ))
        .with_clause(SlotClause::new(
            SlotPath::single("cycle_cost"),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(Term::U64Val(2), vec![]),
                uses_base: false,
            },
        ));

    let mod_taint = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(rv64_base))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        Term::lam(
                            Usage::Many,
                            Term::U64Ty,
                            Term::app(
                                Term::Global("wrap_taint".into()),
                                Term::app(base_ref(&exec_add_path), Term::Var(0)),
                            ),
                        ),
                        vec![ReadDep::BaseInterface(exec_add_path.clone())],
                    ),
                    uses_base: true,
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_CZERO_EQZ"),
                ClauseKind::Introduce {
                    contract: Term::Type(0),
                    body: SlotBody::NestedSpec(op_czero),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_ADD"),
                ClauseKind::Extend(SpecDelta {
                    add_parents: vec![ParentEdge::static_parent(comm_mixin)],
                    ..Default::default()
                }),
            )),
    );

    // Final diamond composition (`main/head`, stack_align = 16)
    let sys_16 = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(mod_taint))
            .with_parent(ParentEdge::static_parent(mod_cycles)),
    );
    let sys_16_cas = db.put_spec_tree(&store, sys_16)?;
    let commit_16 = db.put_commit(&CommitNode {
        parents: vec![],
        root_spec: sys_16_cas,
        delta: None,
        read_set: FootprintSummary::default(),
        write_set: vec![],
        witnesses: vec![],
        change_id: None,
        author: "demo".into(),
        message: "Seed RV64I Scenario A+B diamond (stack_align=16)".into(),
        timestamp_s: now_unix_s(),
    })?;
    db.backend().upsert_ref(&RefEntry {
        project: "main".into(),
        ref_name: "head".into(),
        kind: RefKind::Head,
        commit_hash: commit_16.clone(),
        base_commit: None,
        change_id: None,
        updated_at: now_unix_s(),
    })?;

    // Check + verify `main/head` so discovery index and verified proofs are populated!
    db.check_commit(&commit_16, "main", Some("head"))?;
    let (_, wit16, _) = db.verify_commit_hoare(&commit_16, "main")?;

    // Store a tagged release commit pinning verified witnesses too.
    let tagged_16 = db.put_commit(&CommitNode {
        parents: vec![commit_16.clone()],
        root_spec: db.get_commit(&commit_16)?.root_spec,
        delta: None,
        read_set: FootprintSummary::default(),
        write_set: vec![],
        witnesses: wit16,
        change_id: None,
        author: "demo".into(),
        message: "v0.1 verified release (stack_align=16)".into(),
        timestamp_s: now_unix_s(),
    })?;
    db.backend().upsert_ref(&RefEntry {
        project: "main".into(),
        ref_name: "v0.1".into(),
        kind: RefKind::Tag,
        commit_hash: tagged_16,
        base_commit: None,
        change_id: None,
        updated_at: now_unix_s(),
    })?;

    // Downstream deep override branch `main/align-32` (`abi.stack_align = 32`)
    let align32_delta = SpecDelta {
        clauses: vec![SlotClause::new(
            SlotPath::new(["abi", "stack_align"]),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(Term::U64Val(32), vec![]),
                uses_base: false,
            },
        )],
        ..Default::default()
    };
    let sys_32 = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(sys_16))
            .with_clause(align32_delta.clauses[0].clone()),
    );
    let sys_32_cas = db.put_spec_tree(&store, sys_32)?;
    let commit_32 = db.put_commit(&CommitNode {
        parents: vec![commit_16.clone()],
        root_spec: sys_32_cas,
        delta: Some(align32_delta),
        read_set: FootprintSummary::default(),
        write_set: vec![SlotPath::new(["abi", "stack_align"])],
        witnesses: vec![],
        change_id: None,
        author: "demo".into(),
        message: "Deep override abi.stack_align = 32 (ModTracing)".into(),
        timestamp_s: now_unix_s(),
    })?;
    db.backend().upsert_ref(&RefEntry {
        project: "main".into(),
        ref_name: "align-32".into(),
        kind: RefKind::Head,
        commit_hash: commit_32.clone(),
        base_commit: Some(commit_16.clone()),
        change_id: None,
        updated_at: now_unix_s(),
    })?;
    db.check_commit(&commit_32, "main", Some("align-32"))?;
    let _ = db.verify_commit_hoare(&commit_32, "main")?;

    Ok((commit_16, commit_32))
}
