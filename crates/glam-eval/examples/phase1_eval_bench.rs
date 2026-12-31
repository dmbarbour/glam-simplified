//! Phase 1 benchmark: pure-`glam` erased staged evaluation of 10,000 RV64I instructions
//! and Blelloch parallel prefix scan (`array_scan`), comparing 1-thread vs 4-thread
//! bit-identical output and wall-clock speedup.

use std::time::Instant;

use glam_eval::{EvalConfig, ObjectEvaluator, Value, std_eval_env};
use glam_kernel::{BuiltinId, IntKind, PrimOp, Usage};
use glam_obj::{
    CheckCache, ClauseKind, ObjTerm, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
    check_object,
};

fn main() {
    let n_insns = 10_000u64;
    let u64_ty = ObjTerm::u64_ty();
    let u32_ty = ObjTerm::u32_ty();

    let enc_body = ObjTerm::lam(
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
    let add_u64 = ObjTerm::lam(
        Usage::Many,
        u64_ty.clone(),
        ObjTerm::lam(
            Usage::Many,
            u64_ty.clone(),
            ObjTerm::prim(
                PrimOp::IntAddWrap(IntKind::U64),
                vec![ObjTerm::Var(1), ObjTerm::Var(0)],
            ),
        ),
    );

    let mut store = SpecStore::new();
    let mut cache = CheckCache::new();
    let env = std_eval_env();
    let spec = store.insert(
        SpecNode::new()
            .with_clause(SlotClause::new(
                SlotPath::single("encode_addi"),
                ClauseKind::Introduce {
                    contract: ObjTerm::arrow(Usage::Many, u64_ty.clone(), u32_ty.clone()),
                    body: SlotBody::term(enc_body, vec![]),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("insns"),
                ClauseKind::Introduce {
                    contract: ObjTerm::array_ty(ObjTerm::u64_val(n_insns), u32_ty.clone()),
                    body: SlotBody::term(
                        ObjTerm::app(
                            ObjTerm::app(
                                ObjTerm::app(ObjTerm::builtin(BuiltinId::ArrayTabulate), u32_ty),
                                ObjTerm::u64_val(n_insns),
                            ),
                            ObjTerm::slot("encode_addi"),
                        ),
                        vec![ReadDep::interface(SlotPath::single("encode_addi"))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("code_bytes"),
                ClauseKind::Introduce {
                    contract: ObjTerm::BytesTy,
                    body: SlotBody::term(
                        ObjTerm::app(
                            ObjTerm::app(
                                ObjTerm::builtin(BuiltinId::ArrayU32ToBytesLe),
                                ObjTerm::u64_val(n_insns),
                            ),
                            ObjTerm::slot("insns"),
                        ),
                        vec![ReadDep::interface(SlotPath::single("insns"))],
                    ),
                },
            ))
            .with_clause(SlotClause::new(
                SlotPath::single("scan_offsets"),
                ClauseKind::Introduce {
                    contract: ObjTerm::sigma(
                        Usage::Many,
                        ObjTerm::array_ty(ObjTerm::u64_val(n_insns), u64_ty.clone()),
                        u64_ty.clone(),
                    ),
                    body: SlotBody::term(
                        ObjTerm::let_in(
                            Usage::One,
                            ObjTerm::array_ty(ObjTerm::u64_val(n_insns), u64_ty.clone()),
                            ObjTerm::app(
                                ObjTerm::app(
                                    ObjTerm::app(
                                        ObjTerm::builtin(BuiltinId::ArrayTabulate),
                                        u64_ty.clone(),
                                    ),
                                    ObjTerm::u64_val(n_insns),
                                ),
                                ObjTerm::lam(Usage::Many, u64_ty.clone(), ObjTerm::u64_val(4)),
                            ),
                            ObjTerm::app(
                                ObjTerm::app(
                                    ObjTerm::app(
                                        ObjTerm::app(
                                            ObjTerm::app(
                                                ObjTerm::builtin(BuiltinId::ArrayScan),
                                                u64_ty,
                                            ),
                                            ObjTerm::u64_val(n_insns),
                                        ),
                                        ObjTerm::u64_val(0),
                                    ),
                                    add_u64,
                                ),
                                ObjTerm::Var(0),
                            ),
                        ),
                        vec![],
                    ),
                },
            )),
    );

    let t_chk = Instant::now();
    let rep = check_object(&mut store, &mut cache, &env, spec).expect("typecheck");
    let chk_ms = t_chk.elapsed().as_secs_f64() * 1000.0;

    let run = |threads: usize| {
        let ev = ObjectEvaluator::new(
            rep.resolved.clone(),
            EvalConfig {
                threads,
                par_threshold: 512,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let bytes_val = ev
            .eval_slot(&SlotPath::single("code_bytes"))
            .expect("bytes");
        let scan_val = ev
            .eval_slot(&SlotPath::single("scan_offsets"))
            .expect("scan");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let len = match &bytes_val {
            Value::Bytes(b) => b.len(),
            _ => panic!("expected bytes"),
        };
        (ms, len, bytes_val.content_hash(), scan_val.content_hash())
    };

    let (ms1, len1, bh1, sh1) = run(1);
    let (ms4, len4, bh4, sh4) = run(4);
    assert_eq!(len1, (n_insns * 4) as usize);
    assert_eq!(len1, len4);
    assert_eq!(bh1, bh4, "1T and 4T code_bytes hash must be bit-identical!");
    assert_eq!(sh1, sh4, "1T and 4T array_scan hash must be bit-identical!");

    println!("Phase 1 staged evaluator benchmark ({n_insns} RV64I insns = {len1} B):");
    println!("  QTT check:   {chk_ms:.2} ms");
    println!(
        "  1-thread:    {ms1:.2} ms  (bytes={}, scan={})",
        bh1.short_hex(),
        sh1.short_hex()
    );
    println!(
        "  4-thread:    {ms4:.2} ms  (speedup={:.2}x, bit-identical=YES)",
        ms1 / ms4
    );
}
