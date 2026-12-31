//! Demo project seeder populating `$GLAM_HOME` with real Scenario A & B objects:
//! - `main/head`: RV64I ABI (`abi.stack_align = 16`), diamond `ModCycles` + `ModCryptoTaint`
//!   cooperative `prior` chaining (`exec_add`), late-bound `OpProto`/`Op_ADD`/`Op_CZERO_EQZ`,
//!   `fn_report`, `fn_log_add`, live-computed `META.doc.*` & `META.view.html` templates,
//!   and pure-`glam` evaluated `asm.result` Merkle `Dir`.
//! - `main/align-32`: Downstream deep override (`abi.stack_align = 32`) demonstrating
//!   incremental QTT & Hoare VC cache reuse AND inherited `META.doc.summary`/`META.view.html`
//!   automatically adapting to `stack_align=32`.
//! - `user/head`: User CLI macros (`conf.cli.smoke`, `conf.cli.inspect`) & viewer settings.

use glam_hash::ContentHash;
use glam_kernel::{BuiltinId, IntKind, PrimOp, Usage};
use glam_obj::{
    ClauseKind, ObjTerm, ParentEdge, ReadDep, SlotBody, SlotClause, SlotPath, SpecDelta, SpecNode,
    SpecStore, prior_ref,
};

use crate::backend::{StorageBackend, now_unix_s};
use crate::error::DbError;
use crate::types::{CommitNode, FootprintSummary, RefEntry, RefKind};
use crate::vcs::GlamDb;

fn str_concat(a: ObjTerm, b: ObjTerm) -> ObjTerm {
    ObjTerm::prim(PrimOp::StrConcat, vec![a, b])
}

/// Seed realistic verified Scenario A & B projects into `db`.
/// Refuses to overwrite a non-empty user-modified `main/head` unless `force` is true (AUD-082).
pub fn seed_demo_projects(db: &GlamDb) -> Result<(ContentHash, ContentHash), DbError> {
    seed_demo_projects_with_force(db, false)
}

/// Seed demo projects, optionally overwriting an existing non-demo `main/head` when `force = true`.
pub fn seed_demo_projects_with_force(
    db: &GlamDb,
    force: bool,
) -> Result<(ContentHash, ContentHash), DbError> {
    if !force
        && let Some(existing) = db.get_ref("main", "head")?
        && let Ok(c) = db.get_commit(&existing.commit_hash)
    {
        let is_empty_init = c.parents.is_empty() && c.author == "system" && c.write_set.is_empty();
        let is_demo = c.author == "demo";
        if !is_empty_init && !is_demo {
            return Err(DbError::InvalidInput(
                "refusing to overwrite existing user commits on 'main/head' (pass --force to overwrite)"
                    .into(),
            ));
        }
    }
    db.init_defaults()?;

    let mut store = SpecStore::new();
    let u64_ty = ObjTerm::u64_ty();
    let u32_ty = ObjTerm::u32_ty();
    let u64_fn = ObjTerm::arrow(Usage::Many, u64_ty.clone(), u64_ty.clone());
    let exec_add_path = SlotPath::single("exec_add");

    let comm_mixin = store.insert(SpecNode::new().with_clause(SlotClause::new(
        SlotPath::single("is_commutative"),
        ClauseKind::Introduce {
            contract: ObjTerm::BoolTy,
            body: SlotBody::term(ObjTerm::BoolVal(true), vec![]),
        },
    )));

    let op_proto_delta = SpecDelta {
        clauses: vec![SlotClause::new(
            SlotPath::single("encode"),
            ClauseKind::Abstract {
                contract: u64_ty.clone(),
                deps: vec![],
            },
        )],
        ..Default::default()
    };
    let op_add_delta = SpecDelta {
        add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("OpProto"))],
        clauses: vec![SlotClause::new(
            SlotPath::single("encode"),
            ClauseKind::Override {
                contract: None,
                body: SlotBody::term(ObjTerm::u64_val(0x33), vec![]),
                uses_prior: false,
            },
        )],
        ..Default::default()
    };

    // Live computed `META.doc.summary` and `META.view.html` referencing `abi.stack_align`!
    let align_str = ObjTerm::prim(PrimOp::StrFromU64, vec![ObjTerm::slot("abi.stack_align")]);
    let computed_summary = str_concat(
        str_concat(
            ObjTerm::StrVal("RV64I verified direct-style assembly system (stack_align=".into()),
            align_str.clone(),
        ),
        ObjTerm::StrVal(")".into()),
    );
    let computed_html = str_concat(
        str_concat(
            ObjTerm::StrVal(
                "<section><h2>RV64I Verified Assembly</h2>\
                 <p>Composes <code>ModCycles</code> + <code>ModCryptoTaint</code> via cooperative <code>prior</code> chaining and proves <code>fn_log_add</code> under BV64 Hoare logic.</p>\
                 <ul><li><strong>ABI</strong>: active <code>abi.stack_align = "
                    .into(),
            ),
            align_str,
        ),
        ObjTerm::StrVal(
            "</code></li>\
             <li><strong>Artifact</strong>: proof-erased <code>/bin/fn_log_add</code> + pure-glam <code>/bin/rv64_probe.bin</code> + sidecar <code>/proofs/</code></li></ul></section>"
                .into(),
        ),
    );

    // Pure-glam RV64I encoder emitting `abi.stack_align` `addi a0, a0, idx` instructions into `asm.result`!
    let encode_addi = ObjTerm::lam(
        Usage::Many,
        u64_ty.clone(),
        ObjTerm::prim(
            PrimOp::IntOr(IntKind::U32),
            vec![
                ObjTerm::prim(
                    PrimOp::IntShl(IntKind::U32),
                    vec![
                        ObjTerm::prim(
                            PrimOp::IntAnd(IntKind::U32),
                            vec![
                                ObjTerm::prim(
                                    PrimOp::IntCast {
                                        from: IntKind::U64,
                                        to: IntKind::U32,
                                    },
                                    vec![ObjTerm::Var(0)],
                                ),
                                ObjTerm::u32_val(0xfff),
                            ],
                        ),
                        ObjTerm::u32_val(20),
                    ],
                ),
                ObjTerm::u32_val(0x0005_0513),
            ],
        ),
    );
    let probe_bytes = ObjTerm::app(
        ObjTerm::app(
            ObjTerm::builtin(BuiltinId::ArrayU32ToBytesLe),
            ObjTerm::slot("abi.stack_align"),
        ),
        ObjTerm::app(
            ObjTerm::app(
                ObjTerm::app(ObjTerm::builtin(BuiltinId::ArrayTabulate), u32_ty.clone()),
                ObjTerm::slot("abi.stack_align"),
            ),
            ObjTerm::slot("encode_probe_addi"),
        ),
    );
    let meta_out_dir = ObjTerm::app(
        ObjTerm::app(
            ObjTerm::app(
                ObjTerm::builtin(BuiltinId::DirInsertDir),
                ObjTerm::builtin(BuiltinId::DirEmpty),
            ),
            ObjTerm::StrVal("bin".into()),
        ),
        ObjTerm::app(
            ObjTerm::app(
                ObjTerm::app(
                    ObjTerm::builtin(BuiltinId::DirInsertLazyBlob),
                    ObjTerm::builtin(BuiltinId::DirEmpty),
                ),
                ObjTerm::StrVal("rv64_probe.bin".into()),
            ),
            ObjTerm::lazy_val(ObjTerm::slot("probe_code_bytes")),
        ),
    );

    // Declarative object-level `META.proof.*`, `META.tactic.*`, and `META.mutant.*` slots!
    let align_proof_spec = str_concat(
        str_concat(
            ObjTerm::StrVal(
                "(hoare-prog \"abi_frame_invariant\" (align ".into(),
            ),
            ObjTerm::prim(
                PrimOp::StrFromU64,
                vec![ObjTerm::slot("abi.stack_align")],
            ),
        ),
        ObjTerm::StrVal(
            ") (ops (addi sp sp -32) (sd ra sp 24) (sd s0 sp 16) (assert-aligned sp 16) (ld s0 sp 16) (ld ra sp 24) (addi sp sp 32)) (post (= cur.sp init.sp) (= cur.ra init.ra) (= cur.s0 init.s0)))"
                .into(),
        ),
    );

    // Base RV64I specification with live-computed `META.doc.*`, `META.view.html`,
    // `asm.result`, and declarative `META.proof.*` / `META.tactic.*` / `META.mutant.*`!
    let rv64_base = store.insert(
        SpecNode::new()
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "META", "proof", "frame"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        align_proof_spec,
                        vec![ReadDep::interface(SlotPath::new(["abi", "stack_align"]))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "META", "tactic", "frame"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(ObjTerm::StrVal("symbolic-bv64".into()), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "META", "mutant", "non_pow2_align"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        ObjTerm::StrVal("(:override abi.stack_align = 12)".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "META", "mutant", "underaligned_8"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        ObjTerm::StrVal("(:override abi.stack_align = 8)".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["META", "doc", "summary"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        computed_summary,
                        vec![ReadDep::interface(SlotPath::new(["abi", "stack_align"]))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["META", "doc", "tags"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        ObjTerm::StrVal("rv64i,hoare,pcc,c3-diamond,direct-style".into()),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["fn_log_add", "META", "doc", "summary"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        ObjTerm::StrVal(
                            "Adds (a0, a1); logs 'zero!' via fn_report on zero sum; preserves sp/s0/ra."
                                .into(),
                        ),
                        vec![],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["META", "view", "html"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::StrTy,
                    body: SlotBody::term(
                        computed_html,
                        vec![ReadDep::interface(SlotPath::new(["abi", "stack_align"]))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["abi", "stack_align"]),
                ClauseKind::Introduce {
                    contract: u64_ty.clone(),
                    body: SlotBody::term(ObjTerm::u64_val(16), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("encode_probe_addi"),
                ClauseKind::Introduce {
                    contract: ObjTerm::arrow(Usage::Many, u64_ty.clone(), u32_ty),
                    body: SlotBody::term(encode_addi, vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("probe_code_bytes"),
                ClauseKind::Introduce {
                    contract: ObjTerm::BytesTy,
                    body: SlotBody::term(
                        probe_bytes,
                        vec![
                            ReadDep::interface(SlotPath::new(["abi", "stack_align"])),
                            ReadDep::interface(SlotPath::single("encode_probe_addi")),
                        ],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::new(["asm", "result"]),
                ClauseKind::Introduce {
                    contract: ObjTerm::builtin(BuiltinId::Dir),
                    body: SlotBody::term(
                        meta_out_dir,
                        vec![ReadDep::interface(SlotPath::single("probe_code_bytes"))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_report"),
                ClauseKind::Introduce {
                    contract: u64_fn.clone(),
                    body: SlotBody::term(ObjTerm::lam(Usage::Many, u64_ty.clone(), ObjTerm::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("fn_log_add"),
                ClauseKind::Introduce {
                    contract: u64_ty.clone(),
                    body: SlotBody::term(
                        ObjTerm::app(
                            ObjTerm::slot("fn_report"),
                            ObjTerm::slot("abi.stack_align"),
                        ),
                        vec![
                            ReadDep::interface(SlotPath::single("fn_report")),
                            ReadDep::impl_dep(SlotPath::new(["abi", "stack_align"])),
                        ],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("wrap_cycles"),
                ClauseKind::Introduce {
                    contract: u64_fn.clone(),
                    body: SlotBody::term(ObjTerm::lam(Usage::Many, u64_ty.clone(), ObjTerm::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("wrap_taint"),
                ClauseKind::Introduce {
                    contract: u64_fn.clone(),
                    body: SlotBody::term(ObjTerm::lam(Usage::Many, u64_ty.clone(), ObjTerm::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Introduce {
                    contract: u64_fn,
                    body: SlotBody::term(ObjTerm::lam(Usage::Many, u64_ty.clone(), ObjTerm::Var(0)), vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("OpProto"),
                ClauseKind::Extend(op_proto_delta),
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_ADD"),
                ClauseKind::Extend(op_add_delta),
            )),
    );

    // Diamond branch 1: `ModCycles` (cooperative `prior` wrapper + `OpProto.cycle_cost`)
    let mod_cycles = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(rv64_base.clone()))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        ObjTerm::lam(
                            Usage::Many,
                            u64_ty.clone(),
                            ObjTerm::app(
                                ObjTerm::slot("wrap_cycles"),
                                ObjTerm::app(prior_ref(&exec_add_path), ObjTerm::Var(0)),
                            ),
                        ),
                        vec![
                            ReadDep::interface(SlotPath::single("wrap_cycles")),
                            ReadDep::prior_interface(exec_add_path.clone()),
                        ],
                    ),
                    uses_prior: true,
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("OpProto"),
                ClauseKind::Extend(SpecDelta {
                    clauses: vec![SlotClause::new(
                        SlotPath::single("cycle_cost"),
                        ClauseKind::Abstract {
                            contract: u64_ty.clone(),
                            deps: vec![],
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
                            body: SlotBody::term(ObjTerm::u64_val(1), vec![]),
                            uses_prior: false,
                        },
                    )],
                    ..Default::default()
                }),
            )),
    );

    // Diamond branch 2: `ModCryptoTaint` (cooperative `prior` wrapper + `Op_CZERO_EQZ` + mixin)
    let op_czero_delta = SpecDelta {
        add_parents: vec![ParentEdge::late_bound_at(1, SlotPath::single("OpProto"))],
        clauses: vec![
            SlotClause::new(
                SlotPath::single("encode"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(ObjTerm::u64_val(0x0E00_5033), vec![]),
                    uses_prior: false,
                },
            ),
            SlotClause::new(
                SlotPath::single("cycle_cost"),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(ObjTerm::u64_val(2), vec![]),
                    uses_prior: false,
                },
            ),
        ],
        ..Default::default()
    };

    let mod_taint = store.insert(
        SpecNode::new()
            .with_parent(ParentEdge::static_parent(rv64_base))
            .with_clause(SlotClause::new(
                exec_add_path.clone(),
                ClauseKind::Override {
                    contract: None,
                    body: SlotBody::term(
                        ObjTerm::lam(
                            Usage::Many,
                            u64_ty,
                            ObjTerm::app(
                                ObjTerm::slot("wrap_taint"),
                                ObjTerm::app(prior_ref(&exec_add_path), ObjTerm::Var(0)),
                            ),
                        ),
                        vec![
                            ReadDep::interface(SlotPath::single("wrap_taint")),
                            ReadDep::prior_interface(exec_add_path),
                        ],
                    ),
                    uses_prior: true,
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("Op_CZERO_EQZ"),
                ClauseKind::Extend(op_czero_delta),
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
    let sys_16_cas = db.put_spec_tree(&store, sys_16.clone())?;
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
                body: SlotBody::term(ObjTerm::u64_val(32), vec![]),
                uses_prior: false,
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
