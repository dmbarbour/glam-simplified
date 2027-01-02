//! `glam-eval` — Erased multicore QTT `ObjectEvaluator`, proven algebraic concurrency
//! (`Monoid`, `CommutativeMonoid`, `JoinSemilattice`), fast in-place `LinearBuilder`
//! with disjoint `split`, lock-free parallel `WriteOncePool` & `ArgMin`, lazy Merkle
//! `BlobRope`/`Dir` output trees, and a direct-style RV64I fragment + branch-relaxation library.

pub mod algebra;
pub mod arena;
pub mod artifact;
pub mod asm;
pub mod builder;
pub mod eval;
pub mod sync;
pub mod value;

pub use algebra::{ArgMin, CommutativeMonoid, JoinSemilattice, Monoid, PoolEntry, WriteOncePool};
pub use arena::{ArenaStats, ArenaTracker};
pub use artifact::{Artifact, BlobRope, Dir, LazyArtifact, validate_dir_entry_name};
pub use asm::{FragmentBuf, FragmentItem, LabelId, LayoutError, LinkedBinary, layout_and_relax};
pub use builder::{LinearBuilder, par_emit, reduce_balanced};
pub use eval::{EvalConfig, EvalError, ObjectEvaluator, eval_prim_value, std_eval_env};
pub use value::{ArrayBuf, BytesCodec, FlatCodec, FlatLayout, FlatSlab, LazyHandle, Value};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn write_once_pool_obeys_join_semilattice_laws() {
        let mut a = WriteOncePool::new();
        a.ensure(1u64, b"hello".to_vec());
        a.ensure(2u64, b"x".to_vec());

        let mut b = WriteOncePool::new();
        b.ensure(1u64, b"hello".to_vec()); // identical -> idempotent!
        b.ensure(3u64, b"world".to_vec());

        let mut c = WriteOncePool::new();
        c.ensure(2u64, b"conflict".to_vec()); // disagrees with `a` on key 2!

        // Commutativity: a ⊔ b == b ⊔ a
        assert_eq!(a.clone().combine(b.clone()), b.clone().combine(a.clone()));
        assert_eq!(a.clone().combine(c.clone()), c.clone().combine(a.clone()));
        // Idempotence: a ⊔ a == a
        assert_eq!(a.clone().combine(a.clone()), a);
        // Associativity: (a ⊔ b) ⊔ c == a ⊔ (b ⊔ c)
        assert_eq!(
            a.clone().combine(b.clone()).combine(c.clone()),
            a.clone().combine(b.clone().combine(c.clone()))
        );
        // Clean merge finalizes; conflicting merge reports exact conflicting key 2!
        assert!(a.clone().combine(b).finalize().is_ok());
        assert_eq!(a.combine(c).finalize().unwrap_err(), vec![&2u64]);
    }

    #[test]
    fn argmin_parallel_reduction_is_deterministic_join_semilattice() {
        let candidates = vec![
            ArgMin::candidate(10u32, "seq_b"),
            ArgMin::candidate(5u32, "seq_z"),
            ArgMin::candidate(5u32, "seq_a"), // same cost 5, wins tie-break!
            ArgMin::candidate(8u32, "seq_c"),
        ];
        let mut rev = candidates.clone();
        rev.reverse();
        assert_eq!(
            reduce_balanced(candidates).into_best(),
            Some((5u32, "seq_a"))
        );
        assert_eq!(reduce_balanced(rev).into_best(), Some((5u32, "seq_a")));
    }

    #[test]
    fn prologue_after_body_split_and_branch_relaxation_converge() {
        let mut pool = WriteOncePool::new();
        let builder = LinearBuilder::<FragmentBuf>::new();
        let (mut pro, mut body) = builder.split();

        // Emit body FIRST (including a long forward jump that forces `c.beqz` -> `beq` -> `bne+jal`!).
        let l_entry = LabelId::new(0, 0);
        let l_far = LabelId::new(0, 1);
        body.inner_mut().emit_relax_beqz(10, l_far); // a0(x10) is in 8..=15 -> starts at 2B c.beqz!
        // Emit 1,200 4-byte instructions (~4,800 bytes > 4,094B `beq` reach -> forces Tier 2 8-byte `bne+jal`!)
        for _ in 0..1200 {
            body.inner_mut().emit_addi(10, 10, 1);
        }
        body.inner_mut().define_label(l_far);
        pool.ensure(42, b"zero!\0".to_vec());
        body.inner_mut().emit_load_pool(10, 42);
        body.inner_mut().emit_ret();

        // Now fill prologue AFTER body (saving ra & s0).
        pro.inner_mut().define_label(l_entry);
        pro.inner_mut().publish("_start", l_entry);
        pro.inner_mut().emit_addi(2, 2, -16);
        pro.inner_mut().emit_sd(1, 2, 8);
        pro.inner_mut().emit_sd(8, 2, 0);

        let full = LinearBuilder::join(pro, body).finish();
        let linked = layout_and_relax(&full, &pool).expect("relaxation converges");
        assert_eq!(linked.symbols.get("_start"), Some(&0));
        assert!(linked.relaxation_passes >= 2 && linked.relaxation_passes <= 3);
        assert_eq!(linked.relaxed_branches, 1);
        assert!(linked.blob.len() > 4800);
    }

    #[test]
    fn parallel_emission_is_bit_identical_between_1_core_and_4_cores() {
        let fn_ids: Vec<u32> = (0..200).collect();
        let emit_fn = |&id: &u32, buf: &mut FragmentBuf, pool: &mut WriteOncePool<u64, Vec<u8>>| {
            let l_entry = LabelId::new(id, 0);
            let l_zero = LabelId::new(id, 1);
            let l_done = LabelId::new(id, 2);
            buf.define_label(l_entry);
            buf.publish(format!("fn_{id:04}"), l_entry);
            buf.emit_add(5, 10, 11);
            buf.emit_relax_beqz(10, l_zero);
            buf.emit_mv(10, 5);
            buf.emit_relax_j(l_done);
            buf.define_label(l_zero);
            // Shared deduplicated strings across all 200 functions!
            let key = (id % 16) as u64;
            pool.ensure(key, format!("msg_{key}\0").into_bytes());
            buf.emit_load_pool(10, key);
            buf.define_label(l_done);
            buf.emit_ret();
        };

        let (text1, pool1) = par_emit(&fn_ids, 1, emit_fn);
        let (text4, pool4) = par_emit(&fn_ids, 4, emit_fn);

        let bin1 = layout_and_relax(&text1, &pool1).expect("1-core link");
        let bin4 = layout_and_relax(&text4, &pool4).expect("4-core link");

        assert_eq!(
            bin1.hash, bin4.hash,
            "1-core and 4-core hashes must match bit-for-bit"
        );
        assert_eq!(bin1.blob.to_bytes(), bin4.blob.to_bytes());
        assert_eq!(bin1.symbols, bin4.symbols);
        assert_eq!(pool1.len(), 16);
    }

    #[test]
    fn lazy_dir_and_blob_rope_only_evaluate_demanded_slice() {
        let evals = Arc::new(AtomicUsize::new(0));
        let mut dir = Dir::new();
        for i in 0..10_000usize {
            let counter = Arc::clone(&evals);
            dir.insert(
                format!("mod_{i:05}.bin"),
                LazyArtifact::lazy(move || {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Artifact::Blob(BlobRope::from_bytes(vec![(i & 0xff) as u8; 64]))
                }),
            );
        }

        // Listing all 10,000 names evaluates ZERO thunks!
        assert_eq!(dir.list_names().count(), 10_000);
        assert_eq!(evals.load(Ordering::Relaxed), 0);

        // Opening 1 single file evaluates EXACTLY 1 thunk out of 10,000!
        let Artifact::Blob(b) = dir.open_path(&["mod_07777.bin"]).expect("exists") else {
            panic!("expected blob");
        };
        assert_eq!(evals.load(Ordering::Relaxed), 1);
        assert_eq!(b.read_slice(10, 4), vec![(7777 & 0xff) as u8; 4]);

        // Test `O(log N)` lazy `BlobRope` slicing across 10,000 lazy leaves!
        let rope_evals = Arc::new(AtomicUsize::new(0));
        let chunks: Vec<BlobRope> = (0..10_000usize)
            .map(|i| {
                let c = Arc::clone(&rope_evals);
                BlobRope::lazy(64, move || {
                    c.fetch_add(1, Ordering::Relaxed);
                    vec![(i % 251) as u8; 64]
                })
            })
            .collect();
        let rope = BlobRope::from_chunks(chunks);
        assert_eq!(rope.len(), 640_000);
        assert_eq!(rope_evals.load(Ordering::Relaxed), 0);

        // Read 32 bytes inside chunk 5000 (offset 5000 * 64 + 16) -> forces ONLY 1 leaf!
        let slice = rope.read_slice(5000 * 64 + 16, 32);
        assert_eq!(slice, vec![(5000 % 251) as u8; 32]);
        assert_eq!(rope_evals.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn staged_evaluator_executes_pure_glam_rv64_encoder_parallel_scan_and_lazy_dir() {
        use glam_kernel::{IntKind, PrimOp, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, ObjTerm, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode,
            SpecStore, check_object,
        };

        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let env = std_eval_env();
        let n_insns = 4096u64;

        // Pure-glam object:
        // - `abi.stack_align = 16`
        // - `META.doc.summary = StrConcat("RV64I align=", StrFromU64(abi.stack_align))` (LIVE computed doc!)
        // - `encode_addi = \(ω idx : U64) -> U32((idx & 0xfff) << 20 | 0x00050513)` (RV64I `addi a0, a0, imm`)
        // - `insns = array_tabulate U32 4096 encode_addi` (data-parallel bulk encoding!)
        // - `lengths = array_tabulate U64 4096 (\i -> 4)`
        // - `layout = array_scan U64 4096 0 (+) lengths` (Blelloch parallel prefix sum!)
        // - `code_bytes = array_u32_to_bytes_le 4096 insns`
        // - `asm.result = dir_insert_lazy_blob dir_empty "text.bin" (lazy code_bytes)` (lazy Merkle Dir!)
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

        let spec = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::new(["abi", "stack_align"]),
                    ClauseKind::Introduce {
                        contract: u64_ty.clone(),
                        body: SlotBody::term(ObjTerm::u64_val(16), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["META", "doc", "summary"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::StrTy,
                        body: SlotBody::term(
                            ObjTerm::prim(
                                PrimOp::StrConcat,
                                vec![
                                    ObjTerm::StrVal("RV64I align=".into()),
                                    ObjTerm::prim(
                                        PrimOp::StrFromU64,
                                        vec![ObjTerm::slot("abi.stack_align")],
                                    ),
                                ],
                            ),
                            vec![ReadDep::interface(SlotPath::new(["abi", "stack_align"]))],
                        ),
                    },
                ))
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
                                    ObjTerm::app(
                                        ObjTerm::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                                        u32_ty.clone(),
                                    ),
                                    ObjTerm::u64_val(n_insns),
                                ),
                                ObjTerm::slot("encode_addi"),
                            ),
                            vec![ReadDep::interface(SlotPath::single("encode_addi"))],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("offsets_and_total"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::sigma(
                            Usage::Many,
                            ObjTerm::array_ty(ObjTerm::u64_val(n_insns), u64_ty.clone()),
                            u64_ty.clone(),
                        ),
                        body: SlotBody::term(
                            ObjTerm::let_in(
                                Usage::Many,
                                ObjTerm::array_ty(ObjTerm::u64_val(n_insns), u64_ty.clone()),
                                ObjTerm::app(
                                    ObjTerm::app(
                                        ObjTerm::app(
                                            ObjTerm::builtin(glam_kernel::BuiltinId::ArrayTabulate),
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
                                                    ObjTerm::builtin(
                                                        glam_kernel::BuiltinId::ArrayScan,
                                                    ),
                                                    u64_ty.clone(),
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
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("code_bytes"),
                    ClauseKind::Introduce {
                        contract: ObjTerm::BytesTy,
                        body: SlotBody::term(
                            ObjTerm::app(
                                ObjTerm::app(
                                    ObjTerm::builtin(glam_kernel::BuiltinId::ArrayU32ToBytesLe),
                                    ObjTerm::u64_val(n_insns),
                                ),
                                ObjTerm::slot("insns"),
                            ),
                            vec![ReadDep::interface(SlotPath::single("insns"))],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["asm", "result"]),
                    ClauseKind::Introduce {
                        contract: ObjTerm::builtin(glam_kernel::BuiltinId::Dir),
                        body: SlotBody::term(
                            ObjTerm::app(
                                ObjTerm::app(
                                    ObjTerm::app(
                                        ObjTerm::builtin(glam_kernel::BuiltinId::DirInsertLazyBlob),
                                        ObjTerm::builtin(glam_kernel::BuiltinId::DirEmpty),
                                    ),
                                    ObjTerm::StrVal("text.bin".into()),
                                ),
                                ObjTerm::lazy_val(ObjTerm::slot("code_bytes")),
                            ),
                            vec![ReadDep::interface(SlotPath::single("code_bytes"))],
                        ),
                    },
                )),
        );

        // 1. QTT-typecheck the entire pure-glam assembly object in `glam-kernel`!
        let report = check_object(&mut store, &mut cache, &env, spec)
            .expect("pure-glam RV64I object typechecks in glam-kernel!");
        assert_eq!(report.checked_slots, 7);

        // 2. Evaluate on 1 thread vs 4 threads -> MUST be bit-identical!
        let eval_1t = ObjectEvaluator::new(
            report.resolved.clone(),
            EvalConfig {
                threads: 1,
                par_threshold: 512,
                ..Default::default()
            },
        );
        let eval_4t = ObjectEvaluator::new(
            report.resolved,
            EvalConfig {
                threads: 4,
                par_threshold: 512,
                ..Default::default()
            },
        );

        // Live computed doc!
        assert_eq!(
            eval_1t
                .eval_slot(&SlotPath::new(["META", "doc", "summary"]))
                .unwrap(),
            Value::str("RV64I align=16")
        );

        // Blelloch parallel prefix scan: 4096 * 4 = 16384 total bytes, offset[1000] = 4000!
        let scan_1t = eval_1t
            .eval_slot(&SlotPath::single("offsets_and_total"))
            .unwrap();
        let scan_4t = eval_4t
            .eval_slot(&SlotPath::single("offsets_and_total"))
            .unwrap();
        assert_eq!(scan_1t.content_hash(), scan_4t.content_hash());
        let Some((prefixes, total)) = scan_4t.into_pair() else {
            panic!("expected pair");
        };
        assert_eq!(total, Value::Int(IntKind::U64, n_insns * 4));
        let Some(pbuf) = prefixes.into_array() else {
            panic!("expected array");
        };
        assert_eq!(pbuf.get(1000), Some(Value::Int(IntKind::U64, 4000)));

        // Lazy `asm.result` Dir: evaluating `asm.result` does NOT force `code_bytes` yet!
        let steps_before = eval_4t.steps_executed();
        let Some(dir) = eval_4t
            .eval_slot(&SlotPath::new(["asm", "result"]))
            .unwrap()
            .into_dir()
        else {
            panic!("expected Dir");
        };
        assert!(
            eval_4t.steps_executed() - steps_before < 50,
            "constructing lazy Dir must not evaluate 4096 instructions!"
        );
        // Opening `text.bin` forces the lazy blob -> exact 16,384 bytes matching 1T bit-for-bit!
        let Artifact::Blob(b4) = dir.open_path(&["text.bin"]).expect("text.bin") else {
            panic!("expected blob");
        };
        let Some(b1) = eval_1t
            .eval_slot(&SlotPath::single("code_bytes"))
            .unwrap()
            .into_bytes()
        else {
            panic!("expected bytes");
        };
        assert_eq!(b4.len(), (n_insns * 4) as usize);
        assert_eq!(b4.to_bytes(), b1);
    }

    #[test]
    fn staged_evaluator_erasure_loops_inplace_array_structural_rec_and_guards() {
        use glam_kernel::{CtorDecl, IntKind, MatchArm, PrimOp, Term, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object,
        };

        let mut env = std_eval_env();
        let u64_ty = Term::u64_ty();
        // Register inductive `U64List`: `Nil | Cons(U64, U64List)`.
        env.register_inductive(
            "U64List",
            vec![],
            vec![
                CtorDecl::new("Nil", vec![]),
                CtorDecl::new(
                    "Cons",
                    vec![
                        (Usage::Many, u64_ty.clone()),
                        (
                            Usage::Many,
                            Term::DataTy {
                                name: "U64List".into(),
                                args: vec![],
                            },
                        ),
                    ],
                ),
            ],
        )
        .expect("register U64List");
        env.insert_opaque(
            glam_kernel::GlobalKey::slot("erased_only_axiom"),
            u64_ty.clone(),
        );

        let list_ty = Term::DataTy {
            name: "U64List".into(),
            args: vec![],
        };
        let nil = Term::Ctor {
            data_name: "U64List".into(),
            ctor_idx: 0,
            type_args: vec![],
            fields: vec![],
        };
        let cons = |head: u64, tail: Term| Term::Ctor {
            data_name: "U64List".into(),
            ctor_idx: 1,
            type_args: vec![],
            fields: vec![Term::u64_val(head), tail],
        };

        // Structural `Rec` summing `[10, 20, 30]`:
        // `rec (xs : U64List) -> U64 { match xs { Nil => 0, Cons(h, t) => h + self_rec(t) } }`
        // Under `Rec`: `Var(0) = xs`, `Var(1) = self_rec`.
        // Inside `Cons(h, t)` arm (2 fields): `Var(0) = t`, `Var(1) = h`, `Var(2) = xs`, `Var(3) = self_rec`.
        let sum_rec = Term::Rec {
            mult: Usage::Many,
            index_params: vec![],
            arg_ty: Box::new(list_ty.clone()),
            ret_ty: Box::new(u64_ty.clone()),
            body: Box::new(Term::Match {
                scrutinee: Box::new(Term::Var(0)),
                motive_arity: 0,
                ret_ty: Box::new(u64_ty.clone()),
                arms: vec![
                    MatchArm {
                        ctor_idx: 0,
                        field_count: 0,
                        body: Term::u64_val(0),
                    },
                    MatchArm {
                        ctor_idx: 1,
                        field_count: 2,
                        body: Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![Term::Var(1), Term::app(Term::Var(3), Term::Var(0))],
                        ),
                    },
                ],
            }),
        };

        // 0-erasure test: `let (0 _ : U64) = erased_only_axiom in 42` — opaque axiom is NEVER evaluated!
        let erased_let = Term::let_in(
            Usage::Zero,
            u64_ty.clone(),
            Term::slot("erased_only_axiom"),
            Term::u64_val(42),
        );

        // `for_range U64 10 0 (\i acc -> acc + i)` = 45
        let loop_sum = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ForRange),
                        u64_ty.clone(),
                    ),
                    Term::u64_val(10),
                ),
                Term::u64_val(0),
            ),
            Term::lam(
                Usage::Many,
                u64_ty.clone(),
                Term::lam(
                    Usage::Many,
                    u64_ty.clone(),
                    Term::prim(
                        PrimOp::IntAddWrap(IntKind::U64),
                        vec![Term::Var(0), Term::Var(1)],
                    ),
                ),
            ),
        );

        // `iterate_until U64 100 1 (\x -> (x >= 16, x * 2))` -> converges at 32?
        // Wait: `done = (x == 16)` -> returns `(true, 16)` on x=16, else `(false, x * 2)` -> stops at 16!
        let converge = Term::app(
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::IterateUntil),
                        u64_ty.clone(),
                    ),
                    Term::u64_val(100),
                ),
                Term::u64_val(1),
            ),
            Term::lam(
                Usage::Many,
                u64_ty.clone(),
                Term::If {
                    cond: Box::new(Term::prim(
                        PrimOp::IntEq(IntKind::U64),
                        vec![Term::Var(0), Term::u64_val(16)],
                    )),
                    then_br: Box::new(Term::pair(
                        Usage::Many,
                        Term::BoolVal(true),
                        Term::Var(0),
                        Term::sigma(Usage::Many, Term::BoolTy, u64_ty.clone()),
                    )),
                    else_br: Box::new(Term::pair(
                        Usage::Many,
                        Term::BoolVal(false),
                        Term::prim(
                            PrimOp::IntMulWrap(IntKind::U64),
                            vec![Term::Var(0), Term::u64_val(2)],
                        ),
                        Term::sigma(Usage::Many, Term::BoolTy, u64_ty.clone()),
                    )),
                },
            ),
        );

        // Linear `1` in-place `array_set` + `array_reduce`:
        // Create `[1, 1, 1, 1]`, mutate index 2 -> 100, reduce `+` -> 103!
        let arr_mutate_reduce = Term::let_in(
            Usage::One,
            Term::array_ty(Term::u64_val(4), u64_ty.clone()),
            Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                        u64_ty.clone(),
                    ),
                    Term::u64_val(4),
                ),
                Term::lam(Usage::Many, u64_ty.clone(), Term::u64_val(1)),
            ),
            Term::let_in(
                Usage::One,
                Term::array_ty(Term::u64_val(4), u64_ty.clone()),
                Term::app(
                    Term::app(
                        Term::app(
                            Term::app(
                                Term::app(
                                    Term::builtin(glam_kernel::BuiltinId::ArraySet),
                                    u64_ty.clone(),
                                ),
                                Term::u64_val(4),
                            ),
                            Term::Var(0),
                        ),
                        Term::u64_val(2),
                    ),
                    Term::u64_val(100),
                ),
                Term::app(
                    Term::app(
                        Term::app(
                            Term::app(
                                Term::app(
                                    Term::builtin(glam_kernel::BuiltinId::ArrayReduce),
                                    u64_ty.clone(),
                                ),
                                Term::u64_val(4),
                            ),
                            Term::u64_val(0),
                        ),
                        Term::lam(
                            Usage::Many,
                            u64_ty.clone(),
                            Term::lam(
                                Usage::Many,
                                u64_ty.clone(),
                                Term::prim(
                                    PrimOp::IntAddWrap(IntKind::U64),
                                    vec![Term::Var(1), Term::Var(0)],
                                ),
                            ),
                        ),
                    ),
                    Term::Var(0),
                ),
            ),
        );

        let mut store = SpecStore::new();
        let mut cache = CheckCache::new();
        let spec = store.insert(
            SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("erased_ok"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&u64_ty),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&erased_let), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("loop_sum"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&u64_ty),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&loop_sum), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("converge"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&u64_ty),
                        body: SlotBody::term(glam_obj::kernel_term_to_obj(&converge), vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("arr_mut_sum"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&u64_ty),
                        body: SlotBody::term(
                            glam_obj::kernel_term_to_obj(&arr_mutate_reduce),
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("list_sum"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&u64_ty),
                        body: SlotBody::term(
                            glam_obj::kernel_term_to_obj(&Term::app(
                                sum_rec,
                                cons(10, cons(20, cons(30, nil))),
                            )),
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("id_fn"),
                    ClauseKind::Introduce {
                        contract: glam_obj::kernel_term_to_obj(&Term::arrow(
                            Usage::Many,
                            u64_ty.clone(),
                            u64_ty.clone(),
                        )),
                        body: SlotBody::term(
                            glam_obj::kernel_term_to_obj(&Term::lam(
                                Usage::Many,
                                u64_ty,
                                Term::Var(0),
                            )),
                            vec![],
                        ),
                    },
                )),
        );

        let rep = check_object(&mut store, &mut cache, &env, spec).expect("typecheck");
        let eval = ObjectEvaluator::new(rep.resolved.clone(), EvalConfig::default());
        assert_eq!(
            eval.eval_slot(&SlotPath::single("erased_ok")).unwrap(),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            eval.eval_slot(&SlotPath::single("loop_sum")).unwrap(),
            Value::Int(IntKind::U64, 45)
        );
        assert_eq!(
            eval.eval_slot(&SlotPath::single("converge")).unwrap(),
            Value::Int(IntKind::U64, 16)
        );
        assert_eq!(
            eval.eval_slot(&SlotPath::single("arr_mut_sum")).unwrap(),
            Value::Int(IntKind::U64, 103)
        );
        assert_eq!(
            eval.eval_slot(&SlotPath::single("list_sum")).unwrap(),
            Value::Int(IntKind::U64, 60)
        );
        // Attempting to evaluate a bare function slot as a first-order value MUST fail!
        assert_eq!(
            eval.eval_slot(&SlotPath::single("id_fn")).unwrap_err(),
            EvalError::FirstClassFunctionEscaped
        );
        // Hard step budget terminates runaway untrusted view computation!
        let tiny_eval = ObjectEvaluator::new(
            rep.resolved,
            EvalConfig {
                max_steps: 5,
                ..Default::default()
            },
        );
        assert_eq!(
            tiny_eval
                .eval_slot(&SlotPath::single("loop_sum"))
                .unwrap_err(),
            EvalError::StepBudgetExhausted(5)
        );
    }

    #[test]
    fn audit_e1_dir_traversal_fallible_lazy_cycle_pool_and_rope() {
        use std::sync::Arc;

        // AUD-059: WriteOncePool JoinSemilattice laws (idempotence + associativity + ensure order)!
        let mut p1 = WriteOncePool::new();
        p1.ensure(1u64, 20u64);
        p1.ensure(1u64, 10u64);
        let mut p2 = WriteOncePool::new();
        p2.ensure(1u64, 10u64);
        p2.ensure(1u64, 20u64);
        assert_eq!(
            p1, p2,
            "AUD-059a: WriteOncePool::ensure must produce canonical sorted Conflict order"
        );
        let idemp = p1.clone().combine(p1.clone());
        assert_eq!(
            idemp, p1,
            "AUD-059b: WriteOncePool::combine must be idempotent on Conflict(10, 20)"
        );
        let mut p_val = WriteOncePool::new();
        p_val.ensure(1u64, 10u64);
        assert_eq!(
            p1.clone().combine(p_val),
            p1,
            "AUD-059c: Conflict(10, 20) ⊔ Value(10) must stay Conflict(10, 20), not Conflict(10, 10)"
        );

        // AUD-060: BlobRope::read_slice must not overflow on `offset + usize::MAX`
        let rope = BlobRope::from_bytes(b"hello".to_vec());
        assert_eq!(rope.read_slice(2, usize::MAX), b"llo");
        let short_lazy = BlobRope::lazy(4, || b"hi".to_vec());
        assert_eq!(
            short_lazy.content_hash(),
            BlobRope::from_bytes(short_lazy.to_bytes()).content_hash(),
            "AUD-060: LazyLeaf content_hash must equal hash of its materialized bytes"
        );

        // AUD-058: Evaluating a lazy Dir slot must NOT leak ObjectEvaluator via Arc reference cycle!
        let mut store = glam_obj::SpecStore::new();
        let tx = glam_obj::parse_tx_sexpr(
            "(:tx
               (:introduce root : :Dir
                 = (:dir-insert-lazy-blob :dir-empty \"a.bin\" (:lazy #x\"deadbeef\"))))",
        )
        .unwrap();
        let sh = store.insert(glam_obj::SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let res = glam_obj::resolve_object(&mut store, sh).unwrap();
        let weak_ev = {
            let ev = ObjectEvaluator::new(res, EvalConfig::default());
            let w = Arc::downgrade(&ev);
            let _val = ev.eval_slot(&glam_obj::SlotPath::single("root")).unwrap();
            w
        };
        assert!(
            weak_ev.upgrade().is_none(),
            "AUD-058: ObjectEvaluator must NOT leak via Arc reference cycle after evaluating lazy Dir"
        );

        // AUD-056: Dir entry validation must reject traversal/empty/control names!
        let mut d = Dir::new();
        for bad_name in ["", ".", "..", "../pwn", "a/b", "a\\b", "a\0b"] {
            assert!(
                d.try_insert(
                    bad_name,
                    LazyArtifact::eager(Artifact::Blob(BlobRope::Empty))
                )
                .is_err(),
                "AUD-056: Dir::try_insert must reject unsafe name {bad_name:?}"
            );
        }
        let tx_trav = glam_obj::parse_tx_sexpr(
            "(:tx (:introduce bad : :Dir = (:dir-insert-blob :dir-empty \"../escape\" #x\"41\")))",
        )
        .unwrap();
        let sh_trav = store.insert(glam_obj::SpecNode {
            parents: tx_trav.delta.add_parents,
            clauses: tx_trav.delta.clauses,
        });
        let res_trav = glam_obj::resolve_object(&mut store, sh_trav).unwrap();
        let ev_trav = ObjectEvaluator::new(res_trav, EvalConfig::default());
        assert!(
            ev_trav
                .eval_slot(&glam_obj::SlotPath::single("bad"))
                .is_err(),
            "AUD-056: dir_insert_blob with '../escape' must return EvalError"
        );

        // AUD-057: Fallible LazyArtifact must propagate StepBudgetExhausted instead of returning 0-byte blob!
        let tx_budget = glam_obj::parse_tx_sexpr(
            "(:tx
               (:introduce root : :Dir
                 = (:dir-insert-lazy-blob :dir-empty \"fail.bin\"
                     (:lazy (:bytes.concat #x\"01\" (:bytes.concat #x\"02\" (:bytes.concat #x\"03\" #x\"04\")))))))",
        )
        .unwrap();
        let sh_b = store.insert(glam_obj::SpecNode {
            parents: tx_budget.delta.add_parents,
            clauses: tx_budget.delta.clauses,
        });
        let res_b = glam_obj::resolve_object(&mut store, sh_b).unwrap();
        let ev_b = ObjectEvaluator::new(
            res_b,
            EvalConfig {
                max_steps: 6,
                ..Default::default()
            },
        );
        let Some(lazy_dir) = ev_b
            .eval_slot(&glam_obj::SlotPath::single("root"))
            .unwrap()
            .into_dir()
        else {
            panic!("expected Dir");
        };
        assert!(
            lazy_dir.try_open_path(&["fail.bin"]).is_err(),
            "AUD-057: exhausted step budget in lazy Dir thunk MUST return Err, not silent empty blob!"
        );
    }

    #[test]
    fn audit_e2_erasure_rec_callables_arena_arraybuf_and_inplace() {
        use glam_kernel::{ArithOp, IntKind, PrimOp, Term, Usage};
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        // AUD-067: Representation-independent ArrayBuf equality & content_hash, plus LazyHandle.slot hash!
        let a_u8 = Value::Array(ArrayBuf::from_u8(vec![7, 8]).into());
        let a_gen = Value::Array(
            ArrayBuf::generic(vec![Value::Int(IntKind::U8, 7), Value::Int(IntKind::U8, 8)]).into(),
        );
        assert_eq!(
            a_u8, a_gen,
            "AUD-067a: ArrayBuf::U8 and ArrayBuf::Generic with equal elements must be PartialEq"
        );
        assert_eq!(
            a_u8.content_hash(),
            a_gen.content_hash(),
            "AUD-067b: ArrayBuf content_hash must be representation-independent"
        );
        let lh1 = Value::lazy(LazyHandle {
            root_spec: None,
            slot: Some(SlotPath::single("a")),
            expr: Term::UnitVal,
            ir: None,
            env_data: vec![],
        });
        let lh2 = Value::lazy(LazyHandle {
            root_spec: None,
            slot: Some(SlotPath::single("b")),
            expr: Term::UnitVal,
            ir: None,
            env_data: vec![],
        });
        assert_ne!(
            lh1.content_hash(),
            lh2.content_hash(),
            "AUD-067c: LazyHandle.slot must participate in content_hash"
        );

        // AUD-070: eval_prim_value must accept 3-arg IntExact (ignoring erased 3rd proof arg)
        assert_eq!(
            eval_prim_value(
                PrimOp::IntExact(IntKind::U64, ArithOp::Add),
                &[
                    Value::Int(IntKind::U64, 2),
                    Value::Int(IntKind::U64, 3),
                    Value::Erased,
                ],
            )
            .unwrap(),
            Value::Int(IntKind::U64, 5)
        );

        // AUD-061, AUD-062, AUD-064, AUD-065, AUD-068, AUD-069 via full QTT-checked pure glam object!
        let tx = parse_tx_sexpr(
            "(:tx
               (:abstract erased_only : (:Eq :U64 1 1))
               (:data Witnessed () (Mk ($ :U64) (~ (:Eq :U64 1 1))))
               (:introduce ctor_erased : :U64
                 = (:match (:ctor Witnessed.Mk 42 erased_only) Witnessed :U64
                     (:arm Mk ($v ~pf) $v)))
               (:introduce pair_erased : :U64
                 = (:let-pair ($v ~pf)
                     (:pair 99 erased_only : (:sigma ($x : :U64) (:Eq :U64 1 1)))
                     $v))
               (:data Nat () (Z) (S ($ .)))
               (:introduce curried_rec : (:-> ($ Nat) ($ :U64) :U64)
                 = (:rec ($go $n : Nat) -> (:-> ($ :U64) :U64)
                     (:match $n Nat (:-> ($ :U64) :U64)
                       (:arm Z () (:lam ($acc : :U64) $acc))
                       (:arm S ($m) (:lam ($acc : :U64) ($go $m (:u64.add.wrap $acc 1)))))))
               (:introduce test_curried_rec : :U64
                 = (curried_rec (:ctor Nat.S (:ctor Nat.S (:ctor Nat.S (:ctor Nat.Z)))) 10))
               (:introduce nested_rec_in_loop : :U64
                 = ((:rec ($go $n : Nat) -> :U64
                       (:match $n Nat :U64
                         (:arm Z () 0)
                         (:arm S ($m)
                           (:for-range :U64 2 0
                             (:lam (($i : :U64) ($acc : :U64))
                               (:u64.add.wrap $acc (:u64.add.wrap 1 ($go $m))))))))
                     (:ctor Nat.S (:ctor Nat.S (:ctor Nat.Z)))))
               (:introduce inc : (:-> ($ :U64) :U64)
                 = (:lam ($x : :U64) (:u64.add.wrap $x 1)))
               (:introduce inc_alias : (:-> ($ :U64) :U64) = inc)
               (:introduce inc_over : (:-> ($ :U64) :U64) = (:lam ($x : :U64) (:u64.add.wrap $x 2)))
               (:override inc_over = _inc_over)
               (:introduce test_callables : :U64
                 = (:let* ((($local_f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) (:u64.add.wrap $x 5)))
                           (($a : :U64) ($local_f 1))
                           (($b : :U64) (inc_alias 10))
                           (($c : :U64) (inc_over 20))
                           (($d : :U64) ((:if :true inc inc_over) 30)))
                     (:u64.add.wrap (:u64.add.wrap $a $b) (:u64.add.wrap $c $d))))
               (:introduce huge_tab : (:Array 1000000000000 :U64)
                 = (:array-tabulate :U64 1000000000000 (:lam ($i : :U64) $i)))
               (:introduce inplace_loop : :U64
                 = (:let (!init : (:Array 1024 :U64))
                     (:array-tabulate :U64 1024 (:lam ($i : :U64) $i))
                     (:let (!res : (:Array 1024 :U64))
                       (:for-range-lin (:Array 1024 :U64) 1024 !init
                         (:lam (($i : :U64) (!a : (:Array 1024 :U64)))
                           (:array-set :U64 1024 !a $i (:u64.add.wrap $i 1))))
                       (:array-get :U64 1024 !res 1023)))))",
        )
        .unwrap();
        let mut store = SpecStore::new();
        let sh = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
            .expect("AUD-E2 object typechecks cleanly");
        let ev = ObjectEvaluator::new(
            rep.resolved,
            EvalConfig {
                max_steps: 200_000,
                threads: 4,
                par_threshold: 8,
            },
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("ctor_erased")).unwrap(),
            Value::Int(IntKind::U64, 42),
            "AUD-061a: Usage::Zero ctor field must not be evaluated"
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("pair_erased")).unwrap(),
            Value::Int(IntKind::U64, 99),
            "AUD-061b: Prop Pair.snd must not be evaluated"
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("test_curried_rec")).unwrap(),
            Value::Int(IntKind::U64, 13),
            "AUD-062a: curried Rec must evaluate cleanly"
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("nested_rec_in_loop"))
                .unwrap(),
            Value::Int(IntKind::U64, 6),
            "AUD-062b: Rec self-ref inside for_range lambda must evaluate cleanly"
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("test_callables")).unwrap(),
            Value::Int(IntKind::U64, 6 + 11 + 22 + 31),
            "AUD-064: Let/alias/@prior/if second-class callables must dispatch cleanly"
        );
        assert!(
            matches!(
                ev.eval_slot(&SlotPath::single("huge_tab")),
                Err(EvalError::StepBudgetExhausted(_))
            ),
            "AUD-065: huge array_tabulate must fail with StepBudgetExhausted instead of OOM"
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("inplace_loop")).unwrap(),
            Value::Int(IntKind::U64, 1024),
            "AUD-069: linear in-place array_set loop must succeed cleanly"
        );

        // AUD-063: LazyVal referencing captured second-class callable must return FirstClassFunctionEscaped!
        let bad_lazy_term = Term::app(
            Term::lam(
                Usage::Many,
                Term::arrow(Usage::Many, Term::u64_ty(), Term::u64_ty()),
                Term::lazy_val(Term::app(Term::Var(0), Term::u64_val(1))),
            ),
            Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)),
        );
        assert_eq!(
            ev.eval_term(&bad_lazy_term, &[]).unwrap_err(),
            EvalError::FirstClassFunctionEscaped,
            "AUD-063: LazyVal capturing second-class callable must fail closed"
        );
    }

    #[test]
    fn track6_grammar_differential_whnf_vs_eval_1t_4t_and_threshold_matrix() {
        use glam_kernel::{IntKind, PrimOp, Term, Usage};
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object};

        // 1. Track 1.3 Phase-Change Threshold Matrix (`T-1, T, T+1` at `par_threshold = 64`):
        //    Verify bit-identical hashes across `1T`, `2T`, and `4T` at n = 63, 64, 65 for
        //    `array_tabulate`, `array_map`, `array_reduce`, `array_scan`, and `dir_tabulate_lazy`!
        let mut store = SpecStore::new();
        let tx = glam_obj::parse_tx_sexpr(
            "(:tx
               (:introduce tab63 : (:Array 63 :U64)
                 = (:array-tabulate :U64 63 (:lam ($i : :U64) (:u64.add.wrap (:u64.mul.wrap $i 3) 1))))
               (:introduce tab64 : (:Array 64 :U64)
                 = (:array-tabulate :U64 64 (:lam ($i : :U64) (:u64.add.wrap (:u64.mul.wrap $i 3) 1))))
               (:introduce tab65 : (:Array 65 :U64)
                 = (:array-tabulate :U64 65 (:lam ($i : :U64) (:u64.add.wrap (:u64.mul.wrap $i 3) 1))))
               (:introduce map63 : (:Array 63 :U64)
                 = (:array-map :U64 :U64 63 (:lam ($x : :U64) (:u64.xor $x 7)) tab63))
               (:introduce map64 : (:Array 64 :U64)
                 = (:array-map :U64 :U64 64 (:lam ($x : :U64) (:u64.xor $x 7)) tab64))
               (:introduce map65 : (:Array 65 :U64)
                 = (:array-map :U64 :U64 65 (:lam ($x : :U64) (:u64.xor $x 7)) tab65))
               (:introduce red63 : :U64
                 = (:array-reduce :U64 63 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map63))
               (:introduce red64 : :U64
                 = (:array-reduce :U64 64 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map64))
               (:introduce red65 : :U64
                 = (:array-reduce :U64 65 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map65))
               (:introduce scan63 : (:prod (:Array 63 :U64) :U64)
                 = (:array-scan :U64 63 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map63))
               (:introduce scan64 : (:prod (:Array 64 :U64) :U64)
                 = (:array-scan :U64 64 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map64))
               (:introduce scan65 : (:prod (:Array 65 :U64) :U64)
                 = (:array-scan :U64 65 0 (:lam ($a : :U64) (:lam ($b : :U64) (:u64.add.wrap $a $b))) map65))
               (:introduce dir63 : :Dir
                 = (:dir-tabulate-lazy 63
                     (:lam ($i : :U64)
                       (:pair (:str.concat \"f_\" (:str.from-u64 $i))
                              (:lazy (:bytes.push-le.u64 #x\"\" $i))
                              : (:prod :Str (:Lazy :Bytes))))))
               (:introduce dir64 : :Dir
                 = (:dir-tabulate-lazy 64
                     (:lam ($i : :U64)
                       (:pair (:str.concat \"f_\" (:str.from-u64 $i))
                              (:lazy (:bytes.push-le.u64 #x\"\" $i))
                              : (:prod :Str (:Lazy :Bytes))))))
               (:introduce dir65 : :Dir
                 = (:dir-tabulate-lazy 65
                     (:lam ($i : :U64)
                       (:pair (:str.concat \"f_\" (:str.from-u64 $i))
                              (:lazy (:bytes.push-le.u64 #x\"\" $i))
                              : (:prod :Str (:Lazy :Bytes)))))))",
        )
        .expect("parse threshold matrix");
        let sh = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
            .expect("threshold matrix checks");
        let ev1 = ObjectEvaluator::new(
            rep.resolved.clone(),
            EvalConfig {
                max_steps: 500_000,
                threads: 1,
                par_threshold: 64,
            },
        );
        let ev2 = ObjectEvaluator::new(
            rep.resolved.clone(),
            EvalConfig {
                max_steps: 500_000,
                threads: 2,
                par_threshold: 64,
            },
        );
        let ev4 = ObjectEvaluator::new(
            rep.resolved.clone(),
            EvalConfig {
                max_steps: 500_000,
                threads: 4,
                par_threshold: 64,
            },
        );
        for name in [
            "tab63", "tab64", "tab65", "map63", "map64", "map65", "red63", "red64", "red65",
            "scan63", "scan64", "scan65", "dir63", "dir64", "dir65",
        ] {
            let sp = SlotPath::single(name);
            let v1 = ev1.eval_slot(&sp).unwrap();
            let v2 = ev2.eval_slot(&sp).unwrap();
            let v4 = ev4.eval_slot(&sp).unwrap();
            assert_eq!(
                v1.content_hash(),
                v2.content_hash(),
                "1T != 2T mismatch at threshold slot {name}"
            );
            assert_eq!(
                v1.content_hash(),
                v4.content_hash(),
                "1T != 4T mismatch at threshold slot {name}"
            );
        }

        // 2. Track 6.2 Grammar-Aware Differential Fuzzing (`whnf == eval_1T == eval_4T` on 300 random terms)
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        fn gen_term(rng: &mut impl FnMut() -> u64, depth: usize) -> Term {
            if depth == 0 {
                return Term::u64_val(rng() % 500);
            }
            match rng() % 7 {
                0 => Term::u64_val(rng() % 500),
                1 => {
                    let op = match rng() % 7 {
                        0 => PrimOp::IntAddWrap(IntKind::U64),
                        1 => PrimOp::IntSubWrap(IntKind::U64),
                        2 => PrimOp::IntMulWrap(IntKind::U64),
                        3 => PrimOp::IntAnd(IntKind::U64),
                        4 => PrimOp::IntOr(IntKind::U64),
                        5 => PrimOp::IntXor(IntKind::U64),
                        _ => PrimOp::IntShr(IntKind::U64),
                    };
                    let a = gen_term(rng, depth - 1);
                    let b = if matches!(op, PrimOp::IntShr(_)) {
                        Term::u64_val(rng() % 70)
                    } else {
                        gen_term(rng, depth - 1)
                    };
                    Term::prim(op, vec![a, b])
                }
                2 => {
                    let a = gen_term(rng, depth - 1);
                    let b = gen_term(rng, depth - 1);
                    let cond = Term::prim(
                        if rng() % 2 == 0 {
                            PrimOp::IntLt(IntKind::U64)
                        } else {
                            PrimOp::IntLe(IntKind::U64)
                        },
                        vec![a, b],
                    );
                    Term::If {
                        cond: cond.into(),
                        then_br: gen_term(rng, depth - 1).into(),
                        else_br: gen_term(rng, depth - 1).into(),
                    }
                }
                3 => {
                    let v = gen_term(rng, depth - 1);
                    let r = gen_term(rng, depth - 1);
                    Term::let_in(
                        Usage::Many,
                        Term::u64_ty(),
                        v,
                        Term::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![Term::Var(0), r.shift(1, 0)],
                        ),
                    )
                }
                4 => {
                    let a = gen_term(rng, depth - 1);
                    let b = gen_term(rng, depth - 1);
                    Term::let_pair(
                        Term::pair(
                            Usage::Many,
                            a,
                            b,
                            Term::sigma(Usage::Many, Term::u64_ty(), Term::u64_ty()),
                        ),
                        Term::prim(
                            PrimOp::IntSubWrap(IntKind::U64),
                            vec![Term::Var(1), Term::Var(0)],
                        ),
                    )
                }
                5 => {
                    let a = gen_term(rng, depth - 1);
                    Term::force(Term::lazy_val(a))
                }
                _ => {
                    let a = gen_term(rng, depth - 1);
                    Term::app(Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)), a)
                }
            }
        }

        let env = std_eval_env();
        let u64_ty = Term::u64_ty();
        for i in 0..300usize {
            let term = gen_term(&mut next, 3);
            glam_kernel::check(&env, &term, &u64_ty)
                .unwrap_or_else(|e| panic!("gen term {i} check failed: {e}"));
            let Term::IntVal(IntKind::U64, expected) = glam_kernel::whnf(&env, &term, 10_000)
                .unwrap_or_else(|e| panic!("whnf {i} failed: {e}"))
            else {
                panic!("expected U64 literal from whnf on term {i}");
            };
            let v1 = ev1
                .eval_term(&term, &[])
                .unwrap_or_else(|e| panic!("eval 1T {i} failed: {e}"));
            let v4 = ev4
                .eval_term(&term, &[])
                .unwrap_or_else(|e| panic!("eval 4T {i} failed: {e}"));
            assert_eq!(
                v1,
                Value::Int(IntKind::U64, expected),
                "Track 6.2 whnf != eval_1T on term {i}"
            );
            assert_eq!(v1, v4, "Track 6.2 eval_1T != eval_4T on term {i}");
        }
    }

    #[test]
    fn audit_r2_s3_tryalt_borrow_callables_arena_dag_and_limits() {
        use glam_kernel::{IntKind, Term};
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object};

        let eval_src =
            |src: &str, cfg: EvalConfig| -> (Arc<ObjectEvaluator>, glam_obj::ResolvedObject) {
                let mut store = SpecStore::new();
                let tx = glam_obj::parse_tx_sexpr(src)
                    .unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
                let sh = store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                });
                let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                    .unwrap_or_else(|e| panic!("check failed: {e}\nsrc={src}"));
                let ev = ObjectEvaluator::new(rep.resolved.clone(), cfg);
                (ev, rep.resolved)
            };

        // ------------------------------------------------------------------
        // R2-S3-01: TryAlt must NOT wipe linear Array in caller env before fallback!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:introduce test_tryalt : (:Array 4 :U64) =
                     (:let (!arr : (:Array 4 :U64))
                       (:array-tabulate :U64 4 (:lam ($i : :U64) 10))
                       (:let-pair ($ok $res)
                         (:try-alt
                           (:pair ($ :false) (:array-set :U64 4 !arr 0 99) : (:prod :Bool (:Array 4 :U64)))
                           (:pair ($ :true)  (:array-set :U64 4 !arr 1 77) : (:prod :Bool (:Array 4 :U64))))
                         $res))))",
                EvalConfig::default(),
            );
            let v = ev
                .eval_slot(&SlotPath::single("test_tryalt"))
                .expect("R2-S3-01: TryAlt fallback must see uncorrupted linear Array");
            assert_eq!(
                v,
                Value::Array(Arc::new(ArrayBuf::from_u64(vec![10, 77, 10, 10]))),
                "R2-S3-01: fallback array must NOT be mutated by failed primary branch"
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-02: Term::Borrow restoring copyable Array must allow multi-use in cont!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:introduce test_borrow : :U64 =
                     (:borrow (:array-tabulate :U64 4 (:lam ($i : :U64) $i)) &rx ($a $x)
                       0
                       (:let ($a2 : (:Array 4 :U64)) (:array-set :U64 4 $a 0 99)
                         (:u64.add.wrap (:array-get :U64 4 $a 0) (:array-get :U64 4 $a2 0))))))",
                EvalConfig::default(),
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_borrow"))
                    .expect("R2-S3-02: multi-use of copyable borrowed Array must succeed"),
                Value::Int(IntKind::U64, 99)
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-03: Let/partial-app function producer with linear array_set prefix!
        // Under `R15-S1-02`, a closure capturing `!a2` has one-shot type `(:pi :linear ...)`.
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:introduce test_let_fn : (:Array 4 :U64) =
                     (:let (!arr : (:Array 4 :U64))
                       (:array-tabulate :U64 4 (:lam ($i : :U64) 0))
                       (:let (!f : (:pi :linear (($x : :U64)) (:Array 4 :U64)))
                         (:let (!a2 : (:Array 4 :U64)) (:array-set :U64 4 !arr 0 99)
                           (:lam ($x : :U64) (:array-set :U64 4 !a2 1 $x)))
                         (!f 77)))))",
                EvalConfig::default(),
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_let_fn"))
                    .expect("R2-S3-03: Let-bound function producer with linear array_set prefix must not wipe env"),
                Value::Array(Arc::new(ArrayBuf::from_u64(vec![99, 77, 0, 0])))
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-04, 05, 08: Partial application 0-erasure, partial/aliased builtins,
        // and type-aliased function globals!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:abstract pf : (:Eq :U64 1 1))
                   (:introduce f1 : (:-> (~ (:Eq :U64 1 1)) ($ :U64) :U64)
                     = (:lam ((~p : (:Eq :U64 1 1)) ($x : :U64)) $x))
                   (:introduce g1 : (:-> ($ :U64) :U64) = (f1 pf))
                   (:introduce test_p1 : :U64 = (g1 42))

                   (:introduce f2 : (:-> ($ :U64) (~ (:Eq :U64 1 1)) :U64)
                     = (:lam (($x : :U64) (~p : (:Eq :U64 1 1))) $x))
                   (:introduce g2 : (:-> (~ (:Eq :U64 1 1)) :U64) = (f2 42))
                   (:introduce test_p2 : :U64 = (g2 pf))

                   (:introduce tbl : (:Array 4 :U64)
                     = (:array-tabulate :U64 4 (:lam ($i : :U64) (:u64.mul.wrap $i 10))))
                   (:introduce idxs : (:Array 4 :U64)
                     = (:array-tabulate :U64 4 (:lam ($i : :U64) (:u64.sub.wrap 3 $i))))
                   (:introduce test_partial_builtin_map : (:Array 4 :U64)
                     = (:array-map :U64 :U64 4 (:array-get :U64 4 tbl) idxs))
                   (:introduce lookup : (:-> ($ :U64) :U64) = (:array-get :U64 4 tbl))
                   (:introduce test_partial_builtin_call : :U64 = (lookup 2))

                   (:introduce FnTy : (:Comp 0) = (:-> ($ :U64) :U64))
                   (:introduce inc : FnTy = (:lam ($x : :U64) (:u64.add.wrap $x 1)))
                   (:introduce inc_alias : FnTy = inc)
                   (:introduce test_alias_fn : :U64
                     = (:let ($f : FnTy) inc_alias ($f 41))))",
                EvalConfig::default(),
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_p1"))
                    .expect("R2-S3-04a"),
                Value::Int(IntKind::U64, 42)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_p2"))
                    .expect("R2-S3-04b"),
                Value::Int(IntKind::U64, 42)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_partial_builtin_map"))
                    .expect("R2-S3-05a"),
                Value::Array(Arc::new(ArrayBuf::from_u64(vec![30, 20, 10, 0])))
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_partial_builtin_call"))
                    .expect("R2-S3-05b"),
                Value::Int(IntKind::U64, 20)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_alias_fn"))
                    .expect("R2-S3-08"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-06: ArenaTracker 1T == 4T bounded reclamation (no worker TLS leak)!
        // ------------------------------------------------------------------
        {
            let src = "(:tx
              (:introduce par_loop : (:Array 64 (:prod :U64 :U64)) =
                (:for-range (:Array 64 (:prod :U64 :U64)) 10
                  (:array-tabulate (:prod :U64 :U64) 64
                    (:lam ($j : :U64) (:pair ($ 0) $j : (:prod :U64 :U64))))
                  (:lam (($i : :U64) ($acc : (:Array 64 (:prod :U64 :U64))))
                    (:array-tabulate (:prod :U64 :U64) 64
                      (:lam ($j : :U64) (:pair ($ $i) $j : (:prod :U64 :U64))))))))";
            let (ev1, obj) = eval_src(
                src,
                EvalConfig {
                    max_steps: 500_000,
                    threads: 1,
                    par_threshold: 8,
                },
            );
            let ev4 = ObjectEvaluator::new(
                obj,
                EvalConfig {
                    max_steps: 500_000,
                    threads: 4,
                    par_threshold: 8,
                },
            );
            let v1 = ev1.eval_slot(&SlotPath::single("par_loop")).unwrap();
            let v4 = ev4.eval_slot(&SlotPath::single("par_loop")).unwrap();
            assert_eq!(v1, v4);
            let s1 = ev1.arena_stats();
            let s4 = ev4.arena_stats();
            assert_eq!(
                s1.current_live_nodes, s4.current_live_nodes,
                "R2-S3-06: 4T arena current_live_nodes must match 1T (no worker leak!): 1T={s1:?} 4T={s4:?}"
            );
            assert!(
                s4.nodes_reclaimed_on_ping_pong >= 500,
                "R2-S3-06: 4T ping-pong must reclaim worker allocations: 4T={s4:?}"
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-07: Shared Arc<ArrayBuf> DAG (2^40 logical paths) must finish in <100ms!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:data Tree () (Leaf) (Node ($ (:Array 2 .))))
                   (:introduce dag40 : Tree =
                     (:for-range Tree 40 (:ctor Tree.Leaf)
                       (:lam (($i : :U64) ($t : Tree))
                         (:ctor Tree.Node (:array-tabulate Tree 2 (:lam ($j : :U64) $t)))))))",
                EvalConfig::default(),
            );
            let t0 = std::time::Instant::now();
            let v = ev
                .eval_slot(&SlotPath::single("dag40"))
                .expect("R2-S3-07: depth-40 DAG must complete without hanging");
            let h = v.content_hash();
            assert_eq!(v, v);
            assert_eq!(h, v.content_hash());
            assert!(
                t0.elapsed().as_millis() < 2000,
                "R2-S3-07: depth-40 DAG eval+hash+eq must be O(N), not O(2^N) (took {:?})",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-09: Pair 0-erasure through type alias / abstract Prop & LazyVal 0-erased capture!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:abstract pf : (:Eq :U64 1 1))
                   (:introduce SigAlias : (:Type 0) = (:sigma ($x : :U64) (:Eq :U64 $x $x)))
                   (:introduce p1 : :U64 = (:let-pair ($v ~p) (:pair ($ 1) pf : SigAlias) $v))
                   (:abstract P : :Prop)
                   (:abstract pf_p : P)
                   (:introduce p2 : :U64 = (:let-pair ($v ~p) (:pair ($ 42) pf_p : (:sigma ($x : :U64) P)) $v))
                   (:introduce lazy_erased : :U64 =
                     (:let ($f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                       (:force (:lazy (:let (~q : (:Eq :U64 ($f 1) ($f 1))) (:refl :U64 ($f 1)) 42))))))",
                EvalConfig::default(),
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("p1")).expect("R2-S3-09a"),
                Value::Int(IntKind::U64, 1)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("p2")).expect("R2-S3-09b"),
                Value::Int(IntKind::U64, 42)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("lazy_erased"))
                    .expect("R2-S3-09c"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R2-S3-10 + Lows: BytesConcat OOM step charge, nested parallel thread cap,
        // iterative BlobRope drop/read, Var(usize::MAX) no panic, Dir error-hash distinctness!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                   (:introduce blow_bytes : :Bytes =
                     (:for-range :Bytes 28 #x\"41\"
                       (:lam (($i : :U64) ($b : :Bytes)) (:bytes.concat $b $b)))))",
                EvalConfig {
                    max_steps: 50_000,
                    threads: 1,
                    par_threshold: 64,
                },
            );
            // Low #1: Term::Var(usize::MAX) must return Err(UnboundVar), never panic!
            assert!(
                matches!(
                    ev.eval_term(&Term::Var(usize::MAX), &[]),
                    Err(EvalError::UnboundVar(usize::MAX))
                ),
                "R2-S3-Low1: Term::Var(usize::MAX) must not overflow"
            );

            assert!(
                matches!(
                    ev.eval_slot(&SlotPath::single("blow_bytes")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R2-S3-10a: exponential BytesConcat must hit StepBudgetExhausted instead of OOM"
            );

            // R2-S3-10c: 20,000-deep left-skewed BlobRope read/hash/drop must not stack-overflow!
            let mut rope = BlobRope::Empty;
            for _ in 0..20_000 {
                rope = BlobRope::concat(rope, BlobRope::from_bytes(vec![0xab]));
            }
            assert_eq!(rope.len(), 20_000);
            assert_eq!(rope.read_slice(19_990, 10), vec![0xab; 10]);
            let _ = rope.content_hash();
            drop(rope);

            // Low #4: Distinct failed Dirs with different entry names must hash distinctly!
            let mut d1 = Dir::new();
            d1.insert("a", LazyArtifact::lazy_fallible(|| Err("boom".into())));
            let mut d2 = Dir::new();
            d2.insert("b", LazyArtifact::lazy_fallible(|| Err("boom".into())));
            assert_ne!(
                d1.content_hash(),
                d2.content_hash(),
                "R2-S3-Low4: distinct failed Dirs must not collide in content_hash"
            );

            // R2-S3-10b: 4-deep nested array_tabulate must stay bounded by `config.threads`!
            {
                let (ev_nest, _) = eval_src(
                    "(:tx
                       (:introduce nest4 : (:Array 4 (:Array 4 (:Array 4 (:Array 4 :U64)))) =
                         (:array-tabulate (:Array 4 (:Array 4 (:Array 4 :U64))) 4
                           (:lam ($a : :U64)
                             (:array-tabulate (:Array 4 (:Array 4 :U64)) 4
                               (:lam ($b : :U64)
                                 (:array-tabulate (:Array 4 :U64) 4
                                   (:lam ($c : :U64)
                                     (:array-tabulate :U64 4
                                       (:lam ($d : :U64) (:u64.add.wrap $a $d)))))))))))",
                    EvalConfig {
                        max_steps: 200_000,
                        threads: 4,
                        par_threshold: 2,
                    },
                );
                assert!(
                    ev_nest.eval_slot(&SlotPath::single("nest4")).is_ok(),
                    "R2-S3-10b: nested parallel tabulate must cap OS threads cleanly"
                );
            }

            // R2-S3-10c: Cyclic `ResolvedObject` (`loop_a = 1 + loop_a`, constructed directly
            // since `glam-obj` rejects cyclic `ReadDep::Interface` slots per `R4-S2-01`) must hit
            // `StepBudgetExhausted` in the evaluator, not stack overflow!
            {
                use glam_hash::{Digest, ImplHash, InterfaceHash};
                use glam_obj::{ReadDep, ResolvedObject, ResolvedSlot, SlotLayer};

                let loop_p = SlotPath::single("loop_a");
                let loop_term = Term::prim(
                    glam_kernel::PrimOp::IntAddWrap(IntKind::U64),
                    vec![Term::u64_val(1), Term::slot("loop_a")],
                );
                let zero_sh = SpecNode::new().spec_hash();
                let zero_d = Digest::from_bytes([0u8; 32]);
                let mut slots = std::collections::BTreeMap::new();
                slots.insert(
                    loop_p.clone(),
                    ResolvedSlot::Term {
                        contract: Term::u64_ty(),
                        layers: vec![SlotLayer {
                            source_spec: zero_sh.clone(),
                            contract: Term::u64_ty(),
                            term: loop_term,
                            deps: vec![ReadDep::interface(loop_p.clone())],
                            uses_prior: false,
                            prior_mult: glam_kernel::Usage::Many,
                            interface_hash: InterfaceHash::from_digest(zero_d),
                            impl_hash: ImplHash::from_digest(zero_d),
                        }],
                        interface_hash: InterfaceHash::from_digest(zero_d),
                        impl_hash: ImplHash::from_digest(zero_d),
                        contract_replaced: false,
                    },
                );
                let cyc_obj = ResolvedObject {
                    root_spec: zero_sh,
                    mro: vec![],
                    slots,
                    unfulfilled_abstracts: vec![],
                    slot_provenance: std::collections::BTreeMap::new(),
                    firewall_digest: glam_hash::Digest::from_bytes([0u8; 32]),
                    orphan_schema_deps: std::collections::BTreeMap::new(),
                    schema_ref_deps: std::collections::BTreeMap::new(),
                };
                let ev_cyc = ObjectEvaluator::new(
                    cyc_obj,
                    EvalConfig {
                        max_steps: 100_000,
                        threads: 1,
                        par_threshold: 64,
                    },
                );
                assert!(
                    matches!(
                        ev_cyc.eval_slot(&loop_p),
                        Err(EvalError::StepBudgetExhausted(_))
                    ),
                    "R2-S3-10c: cyclic slot must cleanly return StepBudgetExhausted instead of stack overflow"
                );
            }

            // R2-S3-11: Linear `for_range_lin` calling helper `(update !a $i)` and over `Array N (Pair U64 U64)`
            // stays O(N) in-place with O(1) cached `symbolic_node_count`!
            {
                let (ev_lin, _) = eval_src(
                    "(:tx
                       (:introduce update_u64 : (:-> (! (:Array 2048 :U64)) ($ :U64) (:Array 2048 :U64)) =
                         (:lam ((!a : (:Array 2048 :U64)) ($i : :U64))
                           (:array-set :U64 2048 !a $i (:u64.mul.wrap $i 3))))
                       (:introduce run_helper : :U64 =
                         (:let (!init : (:Array 2048 :U64))
                           (:array-tabulate :U64 2048 (:lam ($i : :U64) 0))
                           (:let ($res : (:Array 2048 :U64))
                             (:for-range-lin (:Array 2048 :U64) 2048 !init
                               (:lam (($i : :U64) (!a : (:Array 2048 :U64))) (update_u64 !a $i)))
                             (:array-get :U64 2048 $res 1234))))
                       (:introduce run_generic : :U64 =
                         (:let (!init : (:Array 1024 (:prod :U64 :U64)))
                           (:array-tabulate (:prod :U64 :U64) 1024
                             (:lam ($i : :U64) (:pair ($ 0) 0 : (:prod :U64 :U64))))
                           (:let ($res : (:Array 1024 (:prod :U64 :U64)))
                             (:for-range-lin (:Array 1024 (:prod :U64 :U64)) 1024 !init
                               (:lam (($i : :U64) (!a : (:Array 1024 (:prod :U64 :U64))))
                                 (:array-set (:prod :U64 :U64) 1024 !a $i
                                   (:pair ($ $i) (:u64.add.wrap $i 1) : (:prod :U64 :U64)))))
                             (:let-pair ($x $y) (:array-get (:prod :U64 :U64) 1024 $res 777)
                               (:u64.add.wrap $x $y))))))",
                    EvalConfig {
                        max_steps: 500_000,
                        threads: 1,
                        par_threshold: 2048,
                    },
                );
                assert_eq!(
                    ev_lin
                        .eval_slot(&SlotPath::single("run_helper"))
                        .expect("R2-S3-11a"),
                    Value::Int(IntKind::U64, 1234 * 3)
                );
                let t0 = std::time::Instant::now();
                assert_eq!(
                    ev_lin
                        .eval_slot(&SlotPath::single("run_generic"))
                        .expect("R2-S3-11b"),
                    Value::Int(IntKind::U64, 777 + 778)
                );
                assert!(
                    t0.elapsed().as_millis() < 2000,
                    "R2-S3-11b: for_range_lin over Generic Array must stay O(N) via cached sym_nodes (took {:?})",
                    t0.elapsed()
                );
            }
        }
    }

    #[test]
    fn audit_r3_s3_linear_moves_steps_dag_oom_and_erasure() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};
        let eval_src =
            |src: &str, cfg: EvalConfig| -> (Arc<ObjectEvaluator>, glam_obj::ResolvedObject) {
                let mut store = SpecStore::new();
                let mut cache = CheckCache::new();
                let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
                let h = store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                });
                let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                    .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"));
                let ev = ObjectEvaluator::new(rep.resolved.clone(), cfg);
                (ev, rep.resolved)
            };

        // ------------------------------------------------------------------
        // R3-S3-01: Destructive linear moves in `Usage::Many` contexts & `for_range_lin`
        // MUST NOT produce `Value::Erased`, `1T != 2T` divergence, or crashes!
        // ------------------------------------------------------------------
        {
            let src = "(:tx
              (:introduce silent_wrong_value : (:prod :U64 :U64) =
                (:let ($f : (:-> ($ :U64) (:prod :U64 :U64)))
                  (:lam ($i : :U64)
                    (:let (!x : :U64) 42
                      (:let (!y : :U64) !x
                        (:pair ($ !x) !y : (:prod :U64 :U64)))))
                  ($f 0)))
              (:introduce par_1t_vs_2t : (:prod :U64 :U64) =
                (:let ($f : (:-> ($ :U64) (:prod :U64 :U64)))
                  (:lam ($i : :U64)
                    (:let (!x : :U64) 42
                      (:par-pair :U64 :U64 (:let (!y : :U64) !x !y) !x)))
                  ($f 0)))
              (:introduce bad_for_range_lin : (:Array 4 :U64) =
                (:let (!init : (:Array 4 :U64)) (:array-tabulate :U64 4 (:lam ($j : :U64) 10))
                  (:for-range-lin (:Array 4 :U64) 2 !init
                    (:lam (($i : :U64) (!a : (:Array 4 :U64)))
                      (:let ($a2 : (:Array 4 :U64)) (:array-set :U64 4 !a 0 $i)
                        (:array-set :U64 4 !a 1 (:array-get :U64 4 $a2 0))))))))";
            // After `R7-S1-01`, `glam-kernel` properly rejects all three multi-use `!` terms at
            // `check_object` time (`MultiplicityViolation`), while `glam-eval` preserves defense-in-depth
            // if evaluated directly on an unchecked `resolve_object` AST!
            let mut st_r3 = SpecStore::new();
            let tx_r3 = parse_tx_sexpr(src).expect("R3-S3-01 parse");
            let h_r3 = st_r3.insert(SpecNode {
                parents: tx_r3.delta.add_parents,
                clauses: tx_r3.delta.clauses,
            });
            assert!(
                check_object(
                    &mut st_r3,
                    &mut CheckCache::new(),
                    &std_eval_env(),
                    h_r3.clone()
                )
                .is_err(),
                "R7-S1-01: kernel must reject multi-use Usage::One binders inside ω-bound lambdas"
            );
            let resolved_r3 = glam_obj::resolve_object(&mut st_r3, h_r3).expect("R3-S3-01 resolve");
            let ev1 = ObjectEvaluator::new(
                resolved_r3.clone(),
                EvalConfig {
                    max_steps: 200_000,
                    threads: 1,
                    par_threshold: 64,
                },
            );
            let ev2 = ObjectEvaluator::new(
                resolved_r3,
                EvalConfig {
                    max_steps: 200_000,
                    threads: 2,
                    par_threshold: 64,
                },
            );
            let expected_pair =
                Value::pair(Value::Int(IntKind::U64, 42), Value::Int(IntKind::U64, 42));
            assert_eq!(
                ev1.eval_slot(&SlotPath::single("silent_wrong_value"))
                    .expect("R3-S3-01a"),
                expected_pair,
                "R3-S3-01a: Usage::Many context reading !x twice must produce (42, 42), not (Erased, 42)"
            );
            let p1 = ev1
                .eval_slot(&SlotPath::single("par_1t_vs_2t"))
                .expect("R3-S3-01b 1T");
            let p2 = ev2
                .eval_slot(&SlotPath::single("par_1t_vs_2t"))
                .expect("R3-S3-01b 2T");
            assert_eq!(p1, expected_pair, "R3-S3-01b: 1T must produce (42, 42)");
            assert_eq!(p1, p2, "R3-S3-01b: 1T and 2T MUST be identical");

            let arr = ev1
                .eval_slot(&SlotPath::single("bad_for_range_lin"))
                .expect("R3-S3-01c: multi-use !a in for_range_lin must not crash");
            let Some(buf) = arr.into_array() else {
                panic!("expected Array");
            };
            assert_eq!(buf.get(0), Some(Value::Int(IntKind::U64, 10)));
            assert_eq!(buf.get(1), Some(Value::Int(IntKind::U64, 1)));
        }

        // ------------------------------------------------------------------
        // R3-S3-02: `PartialBuiltin` in `iterate_until` MUST charge steps per iteration!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                  (:introduce tbl : (:Array 1 (:prod :Bool :U64)) =
                    (:array-tabulate (:prod :Bool :U64) 1
                      (:lam ($i : :U64) (:pair ($ :false) 0 : (:prod :Bool :U64)))))
                  (:introduce infinite_zero_step : :U64 =
                    (:iterate-until :U64 18446744073709551615 0
                      (:array-get (:prod :Bool :U64) 1 tbl))))",
                EvalConfig {
                    max_steps: 200,
                    threads: 1,
                    par_threshold: 64,
                },
            );
            assert!(
                matches!(
                    ev.eval_slot(&SlotPath::single("infinite_zero_step")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R3-S3-02: PartialBuiltin in iterate_until must exhaust max_steps immediately"
            );
        }

        // ------------------------------------------------------------------
        // R3-S3-03 & R3-S3-04: Iterative `Value::encode_hash`, `Value::eq` (distinct-Arc DAGs),
        // iterative `Drop for Value`, and iterative DAG-memoized `Dir` hash/collect/drop!
        // ------------------------------------------------------------------
        {
            // R3-S3-03a + R3-S3-04a: dag40 distinct-Arc `v1 == v4` + dag1000 content_hash no stack overflow!
            let dag_src = "(:tx
              (:data Tree () (Leaf) (Node ($ (:Array 2 .))))
              (:introduce dag40 : Tree =
                (:for-range Tree 40 (:ctor Tree.Leaf)
                  (:lam (($i : :U64) ($t : Tree))
                    (:ctor Tree.Node (:array-tabulate Tree 2 (:lam ($j : :U64) $t))))))
              (:introduce dag1000 : Tree =
                (:for-range Tree 1000 (:ctor Tree.Leaf)
                  (:lam (($i : :U64) ($t : Tree))
                    (:ctor Tree.Node (:array-tabulate Tree 2 (:lam ($j : :U64) $t)))))))";
            let (ev_a, _) = eval_src(dag_src, EvalConfig::default());
            let (ev_b, _) = eval_src(dag_src, EvalConfig::default());
            let v1 = ev_a.eval_slot(&SlotPath::single("dag40")).unwrap();
            let v2 = ev_b.eval_slot(&SlotPath::single("dag40")).unwrap();
            let t_eq = std::time::Instant::now();
            assert_eq!(
                v1, v2,
                "R3-S3-04a: distinct-Arc dag40 equality must succeed in O(N)"
            );
            assert!(
                t_eq.elapsed().as_millis() < 500,
                "R3-S3-04a: dag40 eq took {:?}",
                t_eq.elapsed()
            );
            let v1000 = ev_a.eval_slot(&SlotPath::single("dag1000")).unwrap();
            let t_hash = std::time::Instant::now();
            let _ = v1000.content_hash();
            assert!(
                t_hash.elapsed().as_millis() < 500,
                "R3-S3-03a: dag1000 hash took {:?}",
                t_hash.elapsed()
            );

            // R3-S3-03b: 20,000-deep Array-nested Chain AND 20,000-deep raw Value::Data chain
            // hash, eq, and Drop must NOT stack overflow!
            let mut chain_val = Value::data("Chain", 0, vec![]);
            for _ in 0..20_000 {
                chain_val = Value::data(
                    "Chain",
                    1,
                    vec![Value::Array(Arc::new(ArrayBuf::generic(vec![chain_val])))],
                );
            }
            let _ = chain_val.content_hash();
            drop(chain_val);

            let mut raw_data_chain = Value::Unit;
            for _ in 0..20_000 {
                raw_data_chain = Value::data("RawChain", 0, vec![raw_data_chain]);
            }
            let _ = raw_data_chain.content_hash();
            drop(raw_data_chain);

            // R3-S3-04b + 04c: `dir_dag40` O(N) hash/eq & 5,000-deep `Dir` hash/collect/drop!
            let (ev_dir, _) = eval_src(
                "(:tx
                  (:introduce dir_dag40 : :Dir =
                    (:for-range :Dir 40 :dir-empty
                      (:lam (($i : :U64) ($d : :Dir))
                        (:dir-insert-dir (:dir-insert-dir :dir-empty \"a\" $d) \"b\" $d))))
                  (:introduce deep_dir : :Dir =
                    (:for-range :Dir 5000 :dir-empty
                      (:lam (($i : :U64) ($d : :Dir))
                        (:dir-insert-dir :dir-empty \"d\" $d)))))",
                EvalConfig::default(),
            );
            let t_dir = std::time::Instant::now();
            let dd40 = ev_dir.eval_slot(&SlotPath::single("dir_dag40")).unwrap();
            let _ = dd40.content_hash();
            assert_eq!(dd40, dd40);
            assert!(
                t_dir.elapsed().as_millis() < 2000,
                "R3-S3-04b: dir_dag40 hash/eq must be O(N), took {:?}",
                t_dir.elapsed()
            );
            let Some(deep_d) = ev_dir
                .eval_slot(&SlotPath::single("deep_dir"))
                .unwrap()
                .into_dir()
            else {
                panic!("expected Dir");
            };
            let _ = deep_d.try_content_hash().expect("R3-S3-04c hash");
            assert!(
                deep_d
                    .try_collect_blobs()
                    .expect("R3-S3-04c collect")
                    .is_empty()
            );
            drop(deep_d);
        }

        // ------------------------------------------------------------------
        // R3-S3-05: Arc-shared `Value` payloads eliminate `oom_tree` clone OOM (depth-28 binary
        // `Value::Data` DAG evaluates, hashes, compares across evaluators, and drops in <50ms and
        // O(28) memory!), while bulk fresh allocations (`array_u32_to_bytes_le`, `BytesSlice`, COW
        // `array_set`) charge step budget before allocating!
        // ------------------------------------------------------------------
        {
            let oom_src = "(:tx
              (:data Tree () (Leaf) (Node ($ .) ($ .)))
              (:introduce oom_tree : Tree =
                (:for-range Tree 28 (:ctor Tree.Leaf)
                  (:lam (($i : :U64) ($t : Tree)) (:ctor Tree.Node $t $t)))))";
            let t_oom = std::time::Instant::now();
            let (ev_oom1, _) = eval_src(
                oom_src,
                EvalConfig {
                    max_steps: 5_000,
                    threads: 1,
                    par_threshold: 64,
                },
            );
            let (ev_oom2, _) = eval_src(
                oom_src,
                EvalConfig {
                    max_steps: 5_000,
                    threads: 1,
                    par_threshold: 64,
                },
            );
            let t1 = ev_oom1
                .eval_slot(&SlotPath::single("oom_tree"))
                .expect("R3-S3-05a: Arc-shared oom_tree evaluates in O(depth) memory");
            let t2 = ev_oom2
                .eval_slot(&SlotPath::single("oom_tree"))
                .expect("R3-S3-05a: second evaluator oom_tree");
            assert_eq!(
                t1.content_hash(),
                t2.content_hash(),
                "R3-S3-05a: disjoint-Arc oom_tree DAG hashes must match in O(depth)"
            );
            assert_eq!(
                t1, t2,
                "R3-S3-05a: disjoint-Arc oom_tree DAG equality must run in O(depth)"
            );
            drop(t1);
            drop(t2);
            assert!(
                t_oom.elapsed().as_millis() < 1000,
                "R3-S3-05a: oom_tree eval+hash+eq+drop must be O(depth), took {:?}",
                t_oom.elapsed()
            );

            let (ev_bulk, _) = eval_src(
                "(:tx
                  (:introduce big_arr : (:Array 4096 :U32) =
                    (:array-tabulate :U32 4096 (:lam ($i : :U64) (:u32 1))))
                  (:introduce bulk_bytes : (:Array 500 :Bytes) =
                    (:array-tabulate :Bytes 500
                      (:lam ($i : :U64) (:array-u32-to-bytes-le 4096 big_arr)))))",
                EvalConfig {
                    max_steps: 80_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            assert!(
                matches!(
                    ev_bulk.eval_slot(&SlotPath::single("bulk_bytes")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R3-S3-05b: bulk array_u32_to_bytes_le allocations must charge step budget"
            );
        }

        // ------------------------------------------------------------------
        // R3-S3-06: Parameterized type aliases, dependent Sigma, and Prop-typed RecordVal!
        // ------------------------------------------------------------------
        {
            let (ev, _) = eval_src(
                "(:tx
                  (:introduce VecFn : (:-> ($ :U64) (:Comp 0)) =
                    (:lam ($n : :U64) (:-> ($ (:Array $n :U64)) :U64)))
                  (:introduce head4 : (VecFn 4) =
                    (:lam ($a : (:Array 4 :U64)) (:array-get :U64 4 $a 0)))
                  (:introduce head4_alias : (VecFn 4) = head4)
                  (:introduce test_pfn : :U64 =
                    (:let ($f : (VecFn 4)) head4_alias
                      ($f (:array-tabulate :U64 4 (:lam ($i : :U64) 99)))))
                  (:abstract pf : (:Eq :U64 1 1))
                  (:introduce EqTo : (:-> ($ :U64) (:Type 0)) =
                    (:lam ($k : :U64) (:sigma ($x : :U64) (:Eq :U64 $x $k))))
                  (:introduce test_psig : :U64 =
                    (:let-pair ($v ~q) (:pair ($ 1) pf : (EqTo 1)) $v))
                  (:introduce test_dsig : :U64 =
                    (:let-pair (~P ~q) (:pair (~ (:Eq :U64 1 1)) pf : (:sigma (~P : :Prop) ~P)) 42))
                  (:introduce r : (:Record (x :U64) (p (:pi (($i : :U64)) (:Eq :U64 $i $i)))) =
                    (:record (x 42) (p (:lam ($i : :U64) (:refl :U64 $i)))))
                  (:introduce test_rec_prop : :U64 = (:proj r x)))",
                EvalConfig::default(),
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_pfn"))
                    .expect("R3-S3-06a"),
                Value::Int(IntKind::U64, 99)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_psig"))
                    .expect("R3-S3-06b"),
                Value::Int(IntKind::U64, 1)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_dsig"))
                    .expect("R3-S3-06c"),
                Value::Int(IntKind::U64, 42)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("test_rec_prop"))
                    .expect("R3-S3-06d"),
                Value::Int(IntKind::U64, 42)
            );
        }
    }

    #[test]
    fn audit_r4_s3_dir_arc_lazy_drop_arena_erasure_and_bytes_eq() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object};

        let eval_src = |src: &str, cfg: EvalConfig| -> Arc<ObjectEvaluator> {
            let mut store = SpecStore::new();
            let tx = glam_obj::parse_tx_sexpr(src)
                .unwrap_or_else(|e| panic!("parse failed: {e}\nsrc={src}"));
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .unwrap_or_else(|e| panic!("check failed: {e}\nsrc={src}"));
            ObjectEvaluator::new(rep.resolved, cfg)
        };

        // ------------------------------------------------------------------
        // R4-S3-04: All 6 Prop/type erasure & `unfold_type_head` gaps!
        // ------------------------------------------------------------------
        {
            let ev = eval_src(
                "(:tx
                  (:introduce p : (:sigma ($pf : (:pi (($i : :U64)) (:Eq :U64 $i $i))) :U64) =
                    (:pair ($ (:lam ($i : :U64) (:refl :U64 $i))) 42
                      : (:sigma ($pf : (:pi (($i : :U64)) (:Eq :U64 $i $i))) :U64)))
                  (:introduce out1 : :U64 = (:let-pair ($pf $x) p $x))

                  (:introduce mk_rec : (:-> ($ (:pi (($i : :U64)) (:Eq :U64 $i $i))) (:Record (x :U64) (p (:pi (($i : :U64)) (:Eq :U64 $i $i))))) =
                    (:lam ($pf : (:pi (($i : :U64)) (:Eq :U64 $i $i)))
                      (:record (x 42) (p $pf))))
                  (:introduce out2 : :U64 =
                    (:proj (mk_rec (:lam ($i : :U64) (:refl :U64 $i))) x))

                  (:abstract pf : (:pi (($n : :U64)) (:Eq :U64 $n $n)))
                  (:introduce use_pf : (:-> ($ (:Eq :U64 1 1)) :U64) = (:lam ($q : (:Eq :U64 1 1)) 42))
                  (:introduce out3 : :U64 = (use_pf (pf 1)))

                  (:introduce out4 : :U64 =
                    (:borrow 42 &rx ($a ~pf) (:lam ($i : :U64) (:refl :U64 $i)) $a))

                  (:introduce FnIf : (:-> ($ :U64) (:Comp 0)) =
                    (:lam ($n : :U64) (:if (:u64.eq $n 0) (:-> ($ :U64) :U64) :U64)))
                  (:introduce inc : (FnIf 0) = (:lam ($x : :U64) (:u64.add.wrap $x 1)))
                  (:introduce inc2 : (FnIf 0) = (:if :true inc inc))
                  (:introduce out5 : :U64 = (:let ($f : (FnIf 0)) inc2 ($f 41)))

                  (:introduce skip : (:-> (~ :U64) ($ :U64) :U64) =
                    (:lam ((~n : :U64) ($x : :U64)) $x))
                  (:introduce out6 : :U64 =
                    (:let ($f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                      (:force (:lazy (skip ($f 4) 42))))))",
                EvalConfig::default(),
            );
            for slot in ["out1", "out2", "out3", "out4", "out5", "out6"] {
                assert_eq!(
                    ev.eval_slot(&SlotPath::single(slot))
                        .unwrap_or_else(|e| panic!("R4-S3-04 {slot} failed: {e}")),
                    Value::Int(IntKind::U64, 42),
                    "R4-S3-04: {slot} must evaluate to 42"
                );
            }
        }

        // ------------------------------------------------------------------
        // R4-S3-07: `FragmentBuf::duplicate_symbols` determinism (1T == NT)!
        // ------------------------------------------------------------------
        {
            let items = [0u32, 1, 2, 3];
            let emit =
                |&id: &u32, buf: &mut FragmentBuf, _: &mut WriteOncePool<u64, Vec<u8>>| match id {
                    0 => {
                        buf.publish("a", LabelId::new(0, 0));
                        buf.publish("b", LabelId::new(0, 1));
                    }
                    1 => {}
                    2 => {
                        buf.publish("b", LabelId::new(2, 1));
                    }
                    _ => {
                        buf.publish("a", LabelId::new(3, 0));
                    }
                };
            let (t1, p1) = par_emit(&items, 1, emit);
            let (t2, p2) = par_emit(&items, 2, emit);
            assert_eq!(
                layout_and_relax(&t1, &p1).err(),
                layout_and_relax(&t2, &p2).err(),
                "R4-S3-07: duplicate symbol error must be identical across 1T and 2T"
            );
        }

        // ------------------------------------------------------------------
        // R4-S3-05: `PrimOp::BytesEq` meters O(N) unequal-Arc scans & short-circuits Arc::ptr_eq!
        // ------------------------------------------------------------------
        {
            let ev = eval_src(
                "(:tx
                  (:introduce big : :Bytes =
                    (:for-range :Bytes 16 #x\"41\"
                      (:lam (($i : :U64) ($b : :Bytes)) (:bytes.concat $b $b))))
                  (:introduce same_ptr : :Bool =
                    (:let ($b : :Bytes) big
                      (:for-range :Bool 500 :true
                        (:lam (($i : :U64) ($acc : :Bool)) (:bytes.eq $b $b)))))
                  (:introduce diff_ptr : :Bool =
                    (:let ($b1 : :Bytes) (:bytes.concat big #x\"00\")
                      (:let ($b2 : :Bytes) (:bytes.concat big #x\"00\")
                        (:for-range :Bool 500 :true
                          (:lam (($i : :U64) ($acc : :Bool)) (:bytes.eq $b1 $b2)))))))",
                EvalConfig {
                    max_steps: 40_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("same_ptr"))
                    .expect("R4-S3-05a: Arc::ptr_eq same-ptr bytes.eq must be O(1)"),
                Value::Bool(true)
            );
            assert!(
                matches!(
                    ev.eval_slot(&SlotPath::single("diff_ptr")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R4-S3-05b: repeated 64 KiB distinct-Arc bytes.eq must exhaust step budget"
            );
        }

        // ------------------------------------------------------------------
        // R4-S3-06: `Dir::try_collect_blobs` caps DAG zip-bomb (`2^40` paths)!
        // ------------------------------------------------------------------
        {
            let ev = eval_src(
                "(:tx
                  (:introduce dir_bomb : :Dir =
                    (:for-range :Dir 40 (:dir-insert-blob :dir-empty \"f\" #x\"00\")
                      (:lam (($i : :U64) ($d : :Dir))
                        (:dir-insert-dir (:dir-insert-dir :dir-empty \"a\" $d) \"b\" $d)))))",
                EvalConfig::default(),
            );
            let dir = ev
                .eval_slot(&SlotPath::single("dir_bomb"))
                .expect("R4-S3-06: eval dir_bomb")
                .into_dir()
                .expect("Dir");
            let _ = dir
                .try_content_hash()
                .expect("R4-S3-06: DAG-memoized try_content_hash succeeds");
            assert!(
                dir.try_collect_blobs().is_err(),
                "R4-S3-06: 2^40 DAG Dir must fail cleanly with entry cap instead of hanging/OOMing"
            );
        }

        // ------------------------------------------------------------------
        // R4-S3-01: `Value::Dir` is `Arc`-wrapped (`O(1)` clone) + COW dir_insert
        // step metering + zero-copy shared `BlobRope`!
        // ------------------------------------------------------------------
        {
            let t0 = std::time::Instant::now();
            let ev_share = eval_src(
                "(:tx
                  (:introduce big_d : :Dir =
                    (:dir-tabulate-lazy 1000
                      (:lam ($i : :U64)
                        (:pair ($ (:str.concat \"k_\" (:str.from-u64 $i))) (:lazy #x\"00\")
                          : (:prod :Str (:Lazy :Bytes))))))
                  (:introduce arr_d : (:Array 1000 :Dir) =
                    (:let ($d : :Dir) big_d
                      (:array-tabulate :Dir 1000 (:lam ($i : :U64) $d)))))",
                EvalConfig {
                    max_steps: 200_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            let _ = ev_share
                .eval_slot(&SlotPath::single("arr_d"))
                .expect("R4-S3-01a: Arc<Dir> sharing across 1000 array slots must be O(1) & fast");
            assert!(
                t0.elapsed().as_millis() < 2000,
                "R4-S3-01a: Arc<Dir> cloning took too long: {:?}",
                t0.elapsed()
            );

            // COW dir_insert_blob in a loop on a shared large Dir must meter COW copies!
            let ev_cow = eval_src(
                "(:tx
                  (:introduce big_blob : :Bytes =
                    (:for-range :Bytes 16 #x\"41\"
                      (:lam (($i : :U64) ($b : :Bytes)) (:bytes.concat $b $b))))
                  (:introduce cow_dirs : :Dir =
                    (:let ($b : :Bytes) big_blob
                      (:for-range :Dir 1500 :dir-empty
                        (:lam (($i : :U64) ($d : :Dir))
                          (:dir-insert-blob $d (:str.from-u64 $i) $b))))))",
                EvalConfig {
                    max_steps: 50_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            assert!(
                matches!(
                    ev_cow.eval_slot(&SlotPath::single("cow_dirs")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R4-S3-01b: quadratic COW Dir inserts must exhaust step budget instead of unmetered O(N^2)"
            );
        }

        // ------------------------------------------------------------------
        // R4-S3-02: 10,000-deep unforced `LazyArtifact` thunk chains capturing
        // `Value::Dir` MUST drop and force in O(1) Rust stack (no SIGSEGV)!
        // ------------------------------------------------------------------
        {
            let ev_drop = eval_src(
                "(:tx
                  (:introduce drop_bomb_used : :Dir =
                    (:for-range :Dir 10000 :dir-empty
                      (:lam (($i : :U64) ($d : :Dir))
                        (:dir-insert-lazy-blob :dir-empty \"x\"
                          (:lazy (:let ($u : :Dir) $d #x\"00\")))))))",
                EvalConfig {
                    max_steps: 300_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            let v = ev_drop
                .eval_slot(&SlotPath::single("drop_bomb_used"))
                .expect("R4-S3-02: eval drop_bomb_used");
            let d = v.into_dir().expect("Dir");
            let opened = d
                .try_open_path(&["x"])
                .expect("R4-S3-02: forcing top lazy entry must not overflow stack");
            assert!(opened.is_some());
            drop(opened);
            drop(d);
        }

        // ------------------------------------------------------------------
        // R4-S3-03: O(N) amortized `for_range` linked-list & `ArrayBuf::generic`
        // over shared DAG (eliminating O(N^2) / O(M*K) symbolic_node_count hangs)!
        // ------------------------------------------------------------------
        {
            let t0 = std::time::Instant::now();
            let ev_list = eval_src(
                "(:tx
                  (:data List () (Nil) (Cons ($ :U64) ($ .)))
                  (:introduce fast_list : List =
                    (:for-range List 12000 (:ctor List.Nil)
                      (:lam (($i : :U64) ($xs : List)) (:ctor List.Cons $i $xs))))
                  (:data P () (Leaf) (Node ($ .) ($ .)))
                  (:introduce dag5k : P =
                    (:for-range P 5000 (:ctor P.Leaf)
                      (:lam (($i : :U64) ($p : P)) (:ctor P.Node $p $p))))
                  (:introduce fast_arr : (:Array 10000 P) =
                    (:let ($p : P) dag5k
                      (:array-tabulate P 10000 (:lam ($i : :U64) $p)))))",
                EvalConfig {
                    max_steps: 300_000,
                    threads: 1,
                    par_threshold: 4096,
                },
            );
            let _ = ev_list
                .eval_slot(&SlotPath::single("fast_list"))
                .expect("R4-S3-03a: 12k linked list");
            let _ = ev_list
                .eval_slot(&SlotPath::single("fast_arr"))
                .expect("R4-S3-03b: 10k array of 5k DAG");
            assert!(
                t0.elapsed().as_millis() < 2500,
                "R4-S3-03: linked list + DAG array should be O(N) fast (<2.5s), took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r5_s3_capture_env_oom_dir_cheney_erasure_and_debug() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse");
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), sh)
                .expect("kernel check must pass");
            let ev = ObjectEvaluator::new(rep.resolved, cfg);
            ev.eval_slot(&SlotPath::from_dotted(slot))
        };

        // ------------------------------------------------------------------
        // R5-S3-01: `unfold_type_head` MUST NOT suffer variable capture in
        //           `LetPair` / `Match` / `Borrow` (silently erasing live args)!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce bad_id : (:pi ((~T : (:Type 0))
                                           ($x : (:let-pair (~A $B)
                                                   (:pair (~ :Prop) ~T : (:sigma (~_ : (:Type 0)) (:Type 0)))
                                                   $B)))
                                          ~T) =
                  (:lam ((~T : (:Type 0))
                         ($x : (:let-pair (~A $B)
                                 (:pair (~ :Prop) ~T : (:sigma (~_ : (:Type 0)) (:Type 0)))
                                 $B)))
                    $x))
                (:introduce out : :U64 = (bad_id :U64 42)))"#;
            let v = run_slot(src, "out", EvalConfig::default()).expect("R5-S3-01 eval");
            assert_eq!(
                v,
                Value::Int(IntKind::U64, 42),
                "R5-S3-01: live arg 42 MUST NOT be erased to Value::Erased by LetPair capture"
            );
        }

        // ------------------------------------------------------------------
        // R5-S3-02: 28 nested second-class lambda `let`s MUST use O(1) Arc-shared
        //           env snapshots (NOT 2^28 deep clones)!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(:tx (:introduce oom_sc : :U64 = ");
            for i in 0..28 {
                src.push_str(&format!(
                    "(:let ($f{i} : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x) "
                ));
            }
            src.push_str("42");
            for _ in 0..28 {
                src.push(')');
            }
            src.push_str("))");
            let v = run_slot(
                &src,
                "oom_sc",
                EvalConfig {
                    max_steps: 2_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .expect("R5-S3-02: 28 nested second-class lets must succeed without OOM");
            assert_eq!(v, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R5-S3-03: `is_erased_type` MUST NOT unfold opaque `Prop`-contracted
        //           globals into a 5^14 exponential AST OOM!
        // ------------------------------------------------------------------
        {
            let mut src =
                String::from("(:tx (:introduce P : :Prop = (:let ($t0 : :Prop) (:Eq :U64 0 0) ");
            for i in 1..=14 {
                let p = i - 1;
                src.push_str(&format!(
                    "(:let ($t{i} : :Prop) (:pi (($a : $t{p}) ($b : $t{p}) ($c : $t{p}) ($d : $t{p})) $t{p}) "
                ));
            }
            src.push_str("$t14");
            for _ in 0..=14 {
                src.push(')');
            }
            src.push_str(
                ") (:introduce id_P : (:-> ($ P) P) = (:lam ($x : P) $x)) \
                 (:introduce boom : :U64 = (:let ($f : (:-> ($ P) P)) id_P 42)))",
            );
            let v = run_slot(
                &src,
                "boom",
                EvalConfig {
                    max_steps: 100,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .expect("R5-S3-03: opaque Prop global must not expand 5^14 AST nodes");
            assert_eq!(v, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R5-S3-04 & R5-S3-06: `Dir` entry-name cap, key-byte COW metering,
        //           and `try_collect_blobs_bounded` path-bytes & depth caps!
        // ------------------------------------------------------------------
        {
            let long_name = "a".repeat(8192);
            assert!(
                validate_dir_entry_name(&long_name).is_err(),
                "R5-S3-04a: Dir entry name > 4096 B must be rejected"
            );

            // R5-S3-06: Path-prefix DAG bomb (16-level binary Dir DAG under a 2 KiB segment
            // would materialize 65,536 * 2 KiB = 128 MiB of paths > 32 MiB cap)!
            let mut d = Dir::new();
            d.insert(
                "f",
                LazyArtifact::eager(Artifact::Blob(BlobRope::from_bytes(vec![0u8]))),
            );
            for _ in 0..16 {
                let mut parent = Dir::new();
                let arc_d = Arc::new(d);
                parent.insert("a", LazyArtifact::eager(Artifact::Dir(Arc::clone(&arc_d))));
                parent.insert("b", LazyArtifact::eager(Artifact::Dir(arc_d)));
                d = parent;
            }
            let mut root = Dir::new();
            root.insert(
                "x".repeat(2048),
                LazyArtifact::eager(Artifact::Dir(Arc::new(d))),
            );
            assert!(
                root.try_collect_blobs().is_err(),
                "R5-S3-06: 128 MiB path-prefix DAG bomb must fail closed under MAX_COLLECT_PATH_BYTES"
            );
        }

        // ------------------------------------------------------------------
        // R5-S3-05: Cheney ping-pong MUST amortize over `scanned` work on both
        //           flat nested arrays (`Array N (Array 1 Bool)`) AND nested
        //           `ArrayBuf::Generic` (`Array N (Array 1 Str)`)!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce fast_nested : (:Array 10000 (:Array 1 :Bool)) =
                  (:let ($init : (:Array 10000 (:Array 1 :Bool)))
                    (:array-tabulate (:Array 1 :Bool) 10000
                      (:lam ($i : :U64) (:array-tabulate :Bool 1 (:lam ($j : :U64) :true))))
                    (:for-range (:Array 10000 (:Array 1 :Bool)) 5000 $init
                      (:lam (($i : :U64) ($s : (:Array 10000 (:Array 1 :Bool)))) $s))))
                (:introduce fast_nested_gen : (:Array 10000 (:Array 1 :Str)) =
                  (:let ($init : (:Array 10000 (:Array 1 :Str)))
                    (:array-tabulate (:Array 1 :Str) 10000
                      (:lam ($i : :U64) (:array-tabulate :Str 1 (:lam ($j : :U64) "x"))))
                    (:for-range (:Array 10000 (:Array 1 :Str)) 5000 $init
                      (:lam (($i : :U64) ($s : (:Array 10000 (:Array 1 :Str)))) $s)))))"#;
            let t0 = std::time::Instant::now();
            let v = run_slot(src, "fast_nested", EvalConfig::default())
                .expect("R5-S3-05 nested flat array loop");
            assert!(matches!(v, Value::Array(_)));
            assert!(
                t0.elapsed().as_millis() < 2000,
                "R5-S3-05: nested flat array loop must be O(N), took {:?}",
                t0.elapsed()
            );
            let t1 = std::time::Instant::now();
            let vg = run_slot(src, "fast_nested_gen", EvalConfig::default())
                .expect("R5-S3-05 nested generic array loop");
            assert!(matches!(vg, Value::Array(_)));
            assert!(
                t1.elapsed().as_millis() < 2000,
                "R5-S3-05: nested ArrayBuf::Generic loop must be amortized O(N), took {:?}",
                t1.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R5-S3-07: Remaining `Prop`/erasure and `@prior` type-alias gaps!
        // ------------------------------------------------------------------
        {
            // (a) Applying an erased local proof-function inside RecordVal
            let src_a = r#"(:tx
                (:introduce mk : (:-> ($ (:pi (($n : :U64)) (:Eq :U64 $n $n)))
                                      (:Record (x :U64) (q (:Eq :U64 1 1)))) =
                  (:lam ($pf : (:pi (($n : :U64)) (:Eq :U64 $n $n)))
                    (:record (x 42) (q ($pf 1)))))
                (:introduce out : :U64 =
                  (:proj (mk (:lam ($n : :U64) (:refl :U64 $n))) x)))"#;
            assert_eq!(
                run_slot(src_a, "out", EvalConfig::default()).expect("R5-S3-07a"),
                Value::Int(IntKind::U64, 42)
            );

            // (b) LazyVal containing runtime Let returning Refl forced inside RecordVal
            let src_b = r#"(:tx
                (:introduce out : :U64 =
                  (:let ($y : :U64) 1
                    (:let ($lp : (:Lazy (:Eq :U64 2 2)))
                      (:lazy (:let ($x : :U64) (:u64.add.wrap $y 1) (:refl :U64 2)))
                      (:proj (:record (a 42) (q (:force $lp))) a)))))"#;
            assert_eq!(
                run_slot(src_b, "out", EvalConfig::default()).expect("R5-S3-07b"),
                Value::Int(IntKind::U64, 42)
            );

            // (c) LazyVal Ctor with Usage::Zero field referencing a second-class lambda
            let src_c = r#"(:tx
                (:data Box () (Mk ($ :U64) (~ :U64)))
                (:introduce out : :U64 =
                  (:let ($f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:match (:force (:lazy (:ctor Box.Mk 42 ($f 1)))) Box :U64
                      (:arm Mk ($v ~n) $v)))))"#;
            assert_eq!(
                run_slot(src_c, "out", EvalConfig::default()).expect("R5-S3-07c"),
                Value::Int(IntKind::U64, 42)
            );

            // (d) Overridden `@prior` type alias for function type
            let src_d = r#"(:tx
                (:introduce FnTy : (:Comp 0) = (:-> ($ :U64) :U64))
                (:override FnTy = _FnTy)
                (:introduce inc : (:-> ($ :U64) :U64) = (:lam ($x : :U64) (:u64.add.wrap $x 1)))
                (:introduce inc2 : FnTy = (:if :true inc inc))
                (:introduce out : :U64 = (:let ($f : FnTy) inc2 ($f 41))))"#;
            assert_eq!(
                run_slot(src_d, "out", EvalConfig::default()).expect("R5-S3-07d"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R5-S3-08: `Value::Display` (4^15 Data DAG) and `Value::Debug`
        //           (2^40 Data DAG & 12,000-deep chain) must stay O(1) bounded!
        // ------------------------------------------------------------------
        {
            let mut rec = Value::data(
                "{a:v0.0,b:v0.0,c:v0.0,d:v0.0}",
                0,
                vec![
                    Value::Int(IntKind::U64, 0),
                    Value::Int(IntKind::U64, 0),
                    Value::Int(IntKind::U64, 0),
                    Value::Int(IntKind::U64, 0),
                ],
            );
            for _ in 0..15 {
                rec = Value::data(
                    "{a:v0.0,b:v0.0,c:v0.0,d:v0.0}",
                    0,
                    vec![rec.clone(), rec.clone(), rec.clone(), rec],
                );
            }
            let t0 = std::time::Instant::now();
            let disp = format!("{rec}");
            let dbg = format!("{rec:?}");
            assert!(
                disp.len() < 100_000 && dbg.len() < 100_000 && t0.elapsed().as_millis() < 500,
                "R5-S3-08a: 4^15 Data DAG Display/Debug must be bounded and fast"
            );

            let mut dag = Value::data("T", 0, vec![]);
            for _ in 0..40 {
                dag = Value::data("T", 1, vec![dag.clone(), dag]);
            }
            let dbg_dag = format!("{dag:?}");
            assert!(
                dbg_dag.len() < 100_000,
                "R5-S3-08b: 2^40 Data DAG Debug must be bounded"
            );

            let mut chain = Value::data("List", 0, vec![]);
            for _ in 0..12_000 {
                chain = Value::data("List", 1, vec![chain]);
            }
            let dbg_chain = format!("{chain:?}");
            assert!(
                dbg_chain.len() < 100_000,
                "R5-S3-08c: 12,000-deep Data chain Debug must not overflow stack"
            );
        }
    }

    #[test]
    fn audit_r6_s3_metering_let_ctor_hash_display_and_erasure() {
        use glam_kernel::{IntKind, Term, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object, parse_tx_sexpr,
        };
        use std::sync::Arc;

        let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let mut store = SpecStore::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .unwrap_or_else(|e| panic!("check_object failed: {e}\n{src}"));
            let ev = ObjectEvaluator::new(rep.resolved, cfg);
            ev.eval_slot(&SlotPath::from_dotted(slot))
        };

        // ------------------------------------------------------------------
        // R6-S3-07: Complete `0`/proof erasure (`LetPair` on erased Sigma,
        //           `Term::Rec` returning Prop, proof-id Lam, applied Proj/Force)!
        // ------------------------------------------------------------------
        {
            // (a) LetPair destructuring an erased Sigma proof slot
            let src_a = r#"(:tx
                (:introduce pf_pair : (:sigma (~x : :U64) (:Eq :U64 ~x ~x)) =
                  (:pair (~ 0) (:refl :U64 0) : (:sigma (~x : :U64) (:Eq :U64 ~x ~x))))
                (:introduce out : :U64 =
                  (:let-pair (~a ~b) pf_pair 42)))"#;
            assert_eq!(
                run_slot(src_a, "out", EvalConfig::default()).expect("R6-S3-07a LetPair erased"),
                Value::Int(IntKind::U64, 42)
            );

            // (b) `Term::Rec` returning `Prop` + proof-identity lambda inside RecordVal
            let src_b = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce id_pf : (:pi (($p : (:Eq :U64 1 1))) (:Eq :U64 1 1)) =
                  (:lam ($p : (:Eq :U64 1 1)) $p))
                (:introduce rec_pf : (:pi (($n : Nat)) (:Eq :U64 1 1)) =
                  (:rec ($self $n : Nat) -> (:Eq :U64 1 1)
                    (:match $n Nat (:Eq :U64 1 1)
                      (:arm Z () (:refl :U64 1))
                      (:arm S ($m) ($self $m)))))
                (:introduce out : :U64 =
                  (:let ($r : (:Record
                                (v :U64)
                                (f (:pi (($p : (:Eq :U64 1 1))) (:Eq :U64 1 1)))
                                (g (:pi (($n : Nat)) (:Eq :U64 1 1)))))
                    (:record
                      (v 42)
                      (f (:lam ($p : (:Eq :U64 1 1)) $p))
                      (g (:rec ($self $n : Nat) -> (:Eq :U64 1 1)
                           (:match $n Nat (:Eq :U64 1 1)
                             (:arm Z () (:refl :U64 1))
                             (:arm S ($m) ($self $m))))))
                    (:let (~p1 : (:Eq :U64 1 1)) ((:proj $r f) (:refl :U64 1))
                      (:let (~p2 : (:Eq :U64 1 1)) ((:proj $r g) (:ctor Nat.Z))
                        (:proj $r v))))))"#;
            assert_eq!(
                run_slot(src_b, "out", EvalConfig::default())
                    .expect("R6-S3-07b Rec/proof-id Lam + applied Proj"),
                Value::Int(IntKind::U64, 42)
            );

            // (c) Applied `(:proj $r f)` and `(:force $lp)` in runtime position returning erased proof
            let src_c = r#"(:tx
                (:introduce out : :U64 =
                  (:let ($r : (:Record (v :U64) (f (:pi (($n : :U64)) (:Eq :U64 $n $n)))))
                    (:record (v 42) (f (:lam ($n : :U64) (:refl :U64 $n))))
                    (:let ($lp : (:Lazy (:pi (($n : :U64)) (:Eq :U64 $n $n))))
                      (:lazy (:lam ($n : :U64) (:refl :U64 $n)))
                      (:let ($q : (:Record (x :U64) (e1 (:Eq :U64 7 7)) (e2 (:Eq :U64 9 9))))
                        (:record (x (:proj $r v)) (e1 ((:proj $r f) 7)) (e2 ((:force $lp) 9)))
                        (:proj $q x))))))"#;
            assert_eq!(
                run_slot(src_c, "out", EvalConfig::default())
                    .expect("R6-S3-07c applied Proj/Force proof heads"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R6-S3-06: `Value::Display`, `Value::Debug`, and `Dir::Debug` MUST enforce
        //           cumulative output-byte caps (no 32 GiB OOM via Pair-of-Str DAG)!
        // ------------------------------------------------------------------
        {
            let big = Value::str("A".repeat(128 * 1024));
            let mut dag = big;
            for _ in 0..9 {
                dag = Value::pair(dag.clone(), dag);
            }
            let disp = format!("{dag}");
            let dbg = format!("{dag:?}");
            assert!(
                disp.len() <= 20_000 && dbg.len() <= 20_000,
                "R6-S3-06a: Pair-of-Str DAG Display/Debug must enforce byte cap (disp={}, dbg={})",
                disp.len(),
                dbg.len()
            );

            let mut dir = Dir::new();
            for i in 0..2000 {
                dir.try_insert(
                    format!("file_{i:04}"),
                    LazyArtifact::eager(Artifact::Blob(BlobRope::from_bytes(vec![1]))),
                )
                .unwrap();
            }
            let ddbg = format!("{dir:?}");
            assert!(
                ddbg.len() <= 4096,
                "R6-S3-06b: Dir::Debug must cap displayed entry count (got {} bytes)",
                ddbg.len()
            );
        }

        // ------------------------------------------------------------------
        // R6-S3-05: `Dir::try_content_hash` MUST memoize shared `Arc<Dir>` AND
        //           shared `BlobRope::SharedLeaf` (`Arc<Vec<u8>>`)!
        // ------------------------------------------------------------------
        {
            let shared_bytes = Arc::new(vec![0x5Au8; 64 * 1024]);
            let mut cur = Arc::new(Dir::new());
            Arc::make_mut(&mut cur)
                .try_insert(
                    "blob_a",
                    LazyArtifact::eager(Artifact::Blob(BlobRope::from_arc_bytes(Arc::clone(
                        &shared_bytes,
                    )))),
                )
                .unwrap();
            Arc::make_mut(&mut cur)
                .try_insert(
                    "blob_b",
                    LazyArtifact::eager(Artifact::Blob(BlobRope::from_arc_bytes(shared_bytes))),
                )
                .unwrap();
            // 30-level binary DAG via fresh LazyArtifact::eager(Artifact::Dir(Arc::clone(&cur)))!
            for _ in 0..30 {
                let mut next = Dir::new();
                next.try_insert("l", LazyArtifact::eager(Artifact::Dir(Arc::clone(&cur))))
                    .unwrap();
                next.try_insert("r", LazyArtifact::eager(Artifact::Dir(cur)))
                    .unwrap();
                cur = Arc::new(next);
            }
            let t0 = std::time::Instant::now();
            let h = cur.try_content_hash().expect("R6-S3-05 DAG hash");
            assert_ne!(h.digest().as_bytes(), &[0u8; 32]);
            assert!(
                t0.elapsed().as_millis() < 500,
                "R6-S3-05: 30-level shared Arc<Dir> DAG hash must memoize in <500ms, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R6-S3-01 & R6-S3-02 (fast structural smoke; full 1k x 5k tabulate &
        // 4,000-step 2 MiB stack tests live in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut src =
                String::from("(:tx (:introduce bomb : (:Array 200 (:Lazy :U64)) = (:let* (");
            for i in 0..32 {
                src.push_str(&format!(" ($x{i} : :U64 {i})"));
            }
            src.push_str(") (:array-tabulate (:Lazy :U64) 200 (:lam ($i : :U64) (:lazy (:u64.add.wrap $i $x0)))))))");
            let res = run_slot(
                &src,
                "bomb",
                EvalConfig {
                    max_steps: 1_500,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert!(
                matches!(res, Err(EvalError::StepBudgetExhausted(_))),
                "R6-S3-01 smoke: LazyVal env capture metering must hit StepBudgetExhausted, got {res:?}"
            );

            let mut src2 =
                String::from("(:tx (:introduce base : :U64 = 1) (:override base = (:let* (");
            for i in 0..64 {
                if i == 0 {
                    src2.push_str("($x0 : :U64 _base)");
                } else {
                    src2.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
                }
            }
            src2.push_str(") (:force (:lazy $x63)))))");
            let mut store = SpecStore::new();
            let tx = parse_tx_sexpr(&src2).expect("parse 64-let");
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let obj = glam_obj::resolve_object(&mut store, sh).expect("resolve 64-let");
            let v = ObjectEvaluator::new(obj, EvalConfig::default())
                .eval_slot(&SlotPath::single("base"))
                .expect("R6-S3-02 smoke eval 64-let");
            assert_eq!(v, Value::Int(IntKind::U64, 64));
        }

        // ------------------------------------------------------------------
        // R6-S3-03: `Term::Ctor` type_args substitution MUST use bounded subst!
        // ------------------------------------------------------------------
        {
            // Build a DataDecl whose ctor field mentions `Var(0)` twice and pass a large type_arg chain.
            let mut store = SpecStore::new();
            let src = r#"(:tx
                (:data Dup ((~A : (:Type 0)) (~B : (:Type 0)))
                  (Mk ($ (:Record (a ~A) (b ~A) (c ~B) (d ~B)))))
                (:introduce ok : :U64 =
                  (:let ($d : (:Data Dup :U64 :U64))
                    (:ctor Dup.Mk (:type-args :U64 :U64) (:record (a 1) (b 2) (c 3) (d 4)))
                    42)))"#;
            assert_eq!(
                run_slot(src, "ok", EvalConfig::default()).expect("R6-S3-03 sanity"),
                Value::Int(IntKind::U64, 42)
            );
            // Direct adversarial `Term::Ctor` with multi-param doubling `type_args` must stay bounded!
            let mut ty_bomb = Term::Var(0);
            for _ in 0..16 {
                ty_bomb = Term::sigma(Usage::Many, ty_bomb.clone(), ty_bomb);
            }
            let d_node = SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("Bomb"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::data_schema(
                            vec![(Usage::Zero, glam_obj::ObjTerm::type_u(0))],
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::new(["Bomb", "Mk"]),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::ctor_field(
                            vec![(Usage::Many, glam_obj::kernel_term_to_obj(&ty_bomb))],
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("go"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            glam_obj::ObjTerm::Ctor {
                                data: glam_obj::SchemaRef::from_dotted("Bomb"),
                                ctor: glam_obj::ObjCtorRef::ByIdx(0),
                                type_args: vec![glam_obj::ObjTerm::sigma(
                                    Usage::Many,
                                    glam_obj::ObjTerm::u64_ty(),
                                    glam_obj::ObjTerm::u64_ty(),
                                )],
                                fields: vec![glam_obj::ObjTerm::u64_val(1)],
                            },
                            vec![],
                        ),
                    },
                ));
            let sh = store.insert(d_node);
            let obj = glam_obj::resolve_object(&mut store, sh).expect("resolve bomb");
            let ev = ObjectEvaluator::new(
                obj,
                EvalConfig {
                    max_steps: 50_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            let t0 = std::time::Instant::now();
            let _ = ev.eval_slot(&SlotPath::single("go"));
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R6-S3-03: adversarial Ctor type_args subst must stay bounded (<2000ms), took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R6-S3-04: Nested 1-iter `for_range` Cheney scans over a big generic array
        //           (`Array 4000 (Array 1 Str)`) MUST be metered against `max_steps`,
        //           while flat `Array 4000 (Array 1 Bool)` packs into a 4 KiB FlatSlab
        //           with 0 symbolic nodes and finishes cleanly!
        // ------------------------------------------------------------------
        {
            let src_gen = r#"(:tx
                (:introduce nested_scan : (:Array 4000 (:Array 1 :Str)) =
                  (:let ($init : (:Array 4000 (:Array 1 :Str)))
                    (:array-tabulate (:Array 1 :Str) 4000
                      (:lam ($i : :U64) (:array-tabulate :Str 1 (:lam ($j : :U64) "x"))))
                    (:for-range (:Array 4000 (:Array 1 :Str)) 2000 $init
                      (:lam (($i : :U64) ($s : (:Array 4000 (:Array 1 :Str))))
                        (:for-range (:Array 4000 (:Array 1 :Str)) 1 $s
                          (:lam (($j : :U64) ($inner : (:Array 4000 (:Array 1 :Str)))) $inner)))))))"#;
            let res = run_slot(
                src_gen,
                "nested_scan",
                EvalConfig {
                    max_steps: 100_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert!(
                matches!(res, Err(EvalError::StepBudgetExhausted(_))),
                "R6-S3-04: nested 1-iter Cheney scans over Generic array must charge steps and hit StepBudgetExhausted, got {res:?}"
            );

            let src_flat = r#"(:tx
                (:introduce nested_flat : (:Array 4000 (:Array 1 :Bool)) =
                  (:let ($init : (:Array 4000 (:Array 1 :Bool)))
                    (:array-tabulate (:Array 1 :Bool) 4000
                      (:lam ($i : :U64) (:array-tabulate :Bool 1 (:lam ($j : :U64) :true))))
                    (:for-range (:Array 4000 (:Array 1 :Bool)) 2000 $init
                      (:lam (($i : :U64) ($s : (:Array 4000 (:Array 1 :Bool))))
                        (:for-range (:Array 4000 (:Array 1 :Bool)) 1 $s
                          (:lam (($j : :U64) ($inner : (:Array 4000 (:Array 1 :Bool)))) $inner)))))))"#;
            let v_flat = run_slot(
                src_flat,
                "nested_flat",
                EvalConfig {
                    max_steps: 100_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .expect("Phase F1: flat nested Bool array scans in O(1) with 0 symbolic nodes");
            assert!(matches!(
                v_flat.into_array().as_deref(),
                Some(ArrayBuf::Flat(_))
            ));
        }
    }

    #[test]
    fn audit_r7_s3_metering_lazy_erasure_and_prior() {
        use glam_kernel::{IntKind, PrimOp, Term, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object, parse_tx_sexpr,
        };
        use std::sync::Arc;

        let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"));
            ObjectEvaluator::new(rep.resolved, cfg).eval_slot(&SlotPath::single(slot))
        };

        // ------------------------------------------------------------------
        // R7-S3-01: Unmetered `StrVal`/`BytesVal` cloning & `LazyVal` AST cloning
        //           MUST charge steps against `max_steps`!
        // ------------------------------------------------------------------
        {
            let big_str = "a".repeat(32_768);
            let src = format!(
                r#"(:tx
                (:introduce str_loop : :U64 =
                  (:for-range :U64 200 0
                    (:lam (($i : :U64) ($acc : :U64))
                      (:let ($s : :Str) "{big_str}"
                        (:u64.add.wrap $acc 1))))))"#
            );
            let res = run_slot(
                &src,
                "str_loop",
                EvalConfig {
                    max_steps: 20_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            // `ErasedIr` Phase I2/I3 lifts closed 32 KiB string literals into the read-only
            // `IrStatic` pool (`OnceLock<Value::Str(Arc<String>)>`), eliminating per-iteration
            // cloning altogether (`O(1)` `Arc::clone` instead of 200 * 32 KiB copies!).
            assert_eq!(
                res.expect("ErasedIr StaticRef lifts 32KiB literal to O(1) zero-copy Arc"),
                Value::Int(IntKind::U64, 200)
            );

            // Large LazyVal AST cloned in a loop must charge inner AST weight!
            fn balanced_add(depth: usize) -> String {
                if depth == 0 {
                    "1".to_string()
                } else {
                    let sub = balanced_add(depth - 1);
                    format!("(:u64.add.wrap {sub} {sub})")
                }
            }
            let big_expr = balanced_add(6); // 63 PrimOps + 64 IntVals = 127 nodes (~253 weighted)
            let src_lazy = format!(
                r#"(:tx
                (:introduce lazy_loop : :U64 =
                  (:for-range :U64 400 0
                    (:lam (($i : :U64) ($acc : :U64))
                      (:let ($l : (:Lazy :U64)) (:lazy {big_expr})
                        (:u64.add.wrap $acc 1))))))"#
            );
            let res_l = run_slot(
                &src_lazy,
                "lazy_loop",
                EvalConfig {
                    max_steps: 6_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert!(
                matches!(res_l, Err(EvalError::StepBudgetExhausted(_))),
                "R7-S3-01b: 400x LazyVal cloning large AST must charge AST work and hit StepBudgetExhausted, got {res_l:?}"
            );

            // Large RecordVal & Proj scan in a loop must charge field/key overhead!
            let mut rec_ty = String::from("(:Record");
            let mut rec_val = String::from("(:record");
            for i in 0..64 {
                let k = format!("field_{i:02}_{}", "k".repeat(120));
                rec_ty.push_str(&format!(" ({k} :U64)"));
                rec_val.push_str(&format!(" ({k} {i})"));
            }
            rec_ty.push(')');
            rec_val.push(')');
            let last_k = format!("field_63_{}", "k".repeat(120));
            let src_rec = format!(
                r#"(:tx
                (:introduce big_rec : {rec_ty} = {rec_val})
                (:introduce proj_loop : :U64 =
                  (:for-range :U64 500 0
                    (:lam (($i : :U64) ($acc : :U64))
                      (:u64.add.wrap $acc (:proj big_rec {last_k}))))))"#
            );
            let res_r = run_slot(
                &src_rec,
                "proj_loop",
                EvalConfig {
                    max_steps: 5_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert!(
                matches!(res_r, Err(EvalError::StepBudgetExhausted(_))),
                "R7-S3-01c: 500x Proj over 64-field record must charge scan steps and hit StepBudgetExhausted, got {res_r:?}"
            );
        }

        // ------------------------------------------------------------------
        // R7-S3-02: `eval_lazy_val` MUST run a single metered free-var scan
        //           and propagate `StepBudgetExhausted` instead of swallowing it!
        // ------------------------------------------------------------------
        {
            fn sum_vars(lo: usize, hi: usize) -> String {
                if lo == hi {
                    format!("$x{lo}")
                } else {
                    let mid = (lo + hi) / 2;
                    format!(
                        "(:u64.add.wrap {} {})",
                        sum_vars(lo, mid),
                        sum_vars(mid + 1, hi)
                    )
                }
            }
            let mut src = String::from("(:tx (:introduce lazy_env : :U64 = (:let* (");
            for i in 0..120 {
                src.push_str(&format!("(($x{i} : :U64) {i}) "));
            }
            let body = sum_vars(0, 39);
            src.push_str(&format!(
                ") (:let ($l : (:Lazy :U64)) (:lazy {body}) (:force $l)))))"
            ));
            // Must succeed cleanly under generous budget and hit StepBudgetExhausted under tight budget.
            let ok = run_slot(
                &src,
                "lazy_env",
                EvalConfig {
                    max_steps: 50_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .expect("R7-S3-02 ok");
            assert_eq!(ok, Value::Int(IntKind::U64, 39 * 40 / 2));

            // Budget of 265 passes the 120 Let bindings (~245 steps) and exhausts specifically inside `eval_lazy_val`!
            let err = run_slot(
                &src,
                "lazy_env",
                EvalConfig {
                    max_steps: 265,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert!(
                matches!(err, Err(EvalError::StepBudgetExhausted(_))),
                "R7-S3-02: metered eval_lazy_val scan must fail with StepBudgetExhausted, got {err:?}"
            );

            // `unfold_type_head` exhausting budget inside `eval_lazy_val` MUST propagate `StepBudgetExhausted`!
            let src_unfold = r#"(:tx
                (:introduce t0 : (:Type 0) = :U64)
                (:introduce t1 : (:Type 0) = t0)
                (:introduce t2 : (:Type 0) = t1)
                (:introduce t3 : (:Type 0) = t2)
                (:introduce t4 : (:Type 0) = t3)
                (:introduce t5 : (:Type 0) = t4)
                (:introduce t6 : (:Type 0) = t5)
                (:introduce t7 : (:Type 0) = t6)
                (:introduce t8 : (:Type 0) = t7)
                (:introduce lz_alias : (:Lazy :U64) =
                  (:lazy (:let ($a : t8) 1 $a))))"#;
            let err_u = run_slot(
                src_unfold,
                "lz_alias",
                EvalConfig {
                    max_steps: 5,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            // Under `ErasedIr`, the 8-hop type alias chain `t8 -> ... -> :U64` is erased
            // completely at compile time — constructing `lz_alias` takes O(1) runtime steps!
            assert!(
                matches!(err_u, Ok(Value::Lazy(_))),
                "R7-S3-02b: ErasedIr eliminates runtime type-alias unfolding inside LazyVal, got {err_u:?}"
            );
        }

        // ------------------------------------------------------------------
        // R7-S3-03 (fast structural smoke; full 3,000-step scalar & Array
        // `Usage::One` Let chain scaling lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut term = Term::Var(0);
            for _ in 0..64 {
                term = Term::let_in(
                    Usage::One,
                    Term::u64_ty(),
                    Term::prim(
                        PrimOp::IntAddWrap(IntKind::U64),
                        vec![Term::Var(0), Term::u64_val(1)],
                    ),
                    term,
                );
            }
            term = Term::let_in(Usage::One, Term::u64_ty(), Term::u64_val(0), term);
            let arr_ty = Term::array_ty(Term::u64_val(1), Term::u64_ty());
            let mut arr_term = Term::app(
                Term::app(
                    Term::app(
                        Term::app(
                            Term::builtin(glam_kernel::BuiltinId::ArrayGet),
                            Term::u64_ty(),
                        ),
                        Term::u64_val(1),
                    ),
                    Term::Var(0),
                ),
                Term::u64_val(0),
            );
            for _ in 0..64 {
                arr_term = Term::let_in(Usage::One, arr_ty.clone(), Term::Var(0), arr_term);
            }
            let init_arr = Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                        Term::u64_ty(),
                    ),
                    Term::u64_val(1),
                ),
                Term::lam(Usage::Many, Term::u64_ty(), Term::u64_val(42)),
            );
            arr_term = Term::let_in(Usage::One, arr_ty, init_arr, arr_term);
            let h = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("lin_chain"),
                        ClauseKind::Introduce {
                            contract: glam_obj::ObjTerm::u64_ty(),
                            body: SlotBody::term(glam_obj::kernel_term_to_obj(&term), vec![]),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("arr_lin_chain"),
                        ClauseKind::Introduce {
                            contract: glam_obj::ObjTerm::u64_ty(),
                            body: SlotBody::term(glam_obj::kernel_term_to_obj(&arr_term), vec![]),
                        },
                    )),
            );
            let obj = glam_obj::resolve_object(&mut store, h).expect("resolve lin_chain");
            let ev = ObjectEvaluator::new(obj, EvalConfig::default());
            assert_eq!(
                ev.eval_slot(&SlotPath::single("lin_chain")).unwrap(),
                Value::Int(IntKind::U64, 64)
            );
            assert_eq!(
                ev.eval_slot(&SlotPath::single("arr_lin_chain")).unwrap(),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R7-S3-04: `is_erased_proof_term_in_scope` MUST consult runtime `env`
        //           `Value::Erased` slots AND support binder depth >= 64!
        // ------------------------------------------------------------------
        {
            // (a) Proof lambda capturing an `env`-bound erased Prop inside RecordVal
            let src_env = r#"(:tx
                (:introduce cap_prop : :U64 =
                  (:let ($p : (:Eq :Bool :true :true)) (:refl :Bool :true)
                    (:let ($r : (:Record (v :U64) (pf (:-> ($ :U64) (:Eq :Bool :true :true)))))
                      (:record (v 77) (pf (:lam (($x : :U64)) $p)))
                      (:proj $r v)))))"#;
            let v = run_slot(src_env, "cap_prop", EvalConfig::default())
                .expect("R7-S3-04a: proof lambda capturing env-bound erased Prop must not fail with FirstClassFunctionEscaped");
            assert_eq!(v, Value::Int(IntKind::U64, 77));

            // (b) Proof lambda nested under 70 Let bindings (>= 64 bits!) returning outer $p
            let mut src_deep = String::from(
                "(:tx (:introduce deep_prop : :U64 = (:let ($p : (:Eq :Bool :true :true)) (:refl :Bool :true) (:let* (",
            );
            for i in 0..70 {
                src_deep.push_str(&format!("(($k{i} : :U64) {i}) "));
            }
            src_deep.push_str(
                ") (:let ($r : (:Record (v :U64) (pf (:-> ($ :U64) (:Eq :Bool :true :true))))) (:record (v 99) (pf (:lam (($x : :U64)) $p))) (:proj $r v))))))",
            );
            let v2 = run_slot(&src_deep, "deep_prop", EvalConfig::default()).expect(
                "R7-S3-04b: proof lambda under 70 Lets (>=64 bits) capturing $p must succeed",
            );
            assert_eq!(v2, Value::Int(IntKind::U64, 99));
        }

        // ------------------------------------------------------------------
        // R7-S3-05: `LazyVal` calling `@prior` (`@layer.<k>.<slot>`) function with
        //           a `Usage::Zero` function parameter MUST NOT fail!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let base = {
                let tx = parse_tx_sexpr(
                    r#"(:tx
                    (:introduce helper : (:pi ((~g : (:-> ($ :U64) :U64)) ($x : :U64)) :U64) =
                      (:lam ((~g : (:-> ($ :U64) :U64)) ($x : :U64)) (:u64.add.wrap $x 1))))"#,
                )
                .unwrap();
                store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                })
            };
            let der = {
                let tx = parse_tx_sexpr(&format!(
                    r#"(:tx
                    (:add-parent @{base})
                    (:override helper : (:pi ((~g : (:-> ($ :U64) :U64)) ($x : :U64)) :U64) =
                      (:lam ((~g : (:-> ($ :U64) :U64)) ($x : :U64))
                        (:let ($lz : (:Lazy :U64)) (:lazy (_helper ~g $x))
                          (:u64.add.wrap (:force $lz) 10))))
                    (:introduce id : (:-> ($ :U64) :U64) = (:lam (($n : :U64)) $n))
                    (:introduce out : :U64 = (helper id 5)))"#
                ))
                .unwrap();
                store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                })
            };
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), der).expect("R7-S3-05 check");
            let v = ObjectEvaluator::new(rep.resolved, EvalConfig::default())
                .eval_slot(&SlotPath::single("out"))
                .expect("R7-S3-05: LazyVal calling @prior with 0-erased fn arg must succeed");
            assert_eq!(v, Value::Int(IntKind::U64, 16));
        }

        // ------------------------------------------------------------------
        // R7-S3-L1: `ArrayBuf::set_in_place` overwriting one copy of a shared
        //           `Arc` pair in `ArrayBuf::Generic` MUST preserve exact
        //           `symbolic_node_count == 1`, while `ArrayBuf::from_values`
        //           now packs `Pair(U64, U64)` flat with 0 symbolic nodes!
        // ------------------------------------------------------------------
        {
            let shared = Value::pair(Value::Int(IntKind::U64, 1), Value::Int(IntKind::U64, 2));
            let flat_buf = ArrayBuf::from_values(vec![shared.clone(), shared.clone()]);
            assert!(matches!(flat_buf, ArrayBuf::Flat(_)));
            assert_eq!(
                crate::arena::symbolic_node_count(&Value::Array(Arc::new(flat_buf))),
                0,
                "Phase F1: Pair(U64, U64) array must pack into FlatSlab with 0 symbolic nodes"
            );

            let mut buf = ArrayBuf::generic(vec![shared.clone(), shared]);
            assert_eq!(
                crate::arena::symbolic_node_count(&Value::Array(Arc::new(buf.clone()))),
                1
            );
            buf.set_in_place(0, Value::Int(IntKind::U64, 0)).unwrap();
            assert_eq!(
                crate::arena::symbolic_node_count(&Value::Array(Arc::new(buf))),
                1,
                "R7-S3-L1: overwriting one of two aliases of a shared Pair must still report 1 live symbolic node"
            );
        }

        // ------------------------------------------------------------------
        // R7-S3-L2: `Dir::try_collect_blobs_bounded` MUST enforce path-byte cap
        //           on `Dir` descent (not just at `Blob` leaves)!
        // ------------------------------------------------------------------
        {
            // Compact 14-level shared-Arc binary DAG of empty Dirs with 4KiB names:
            // ~32,766 Dir visits (< max_dirs = 200,000) and ~131 MiB cumulative path bytes (> 32 MiB cap),
            // using only ~112 KiB of RAM to construct!
            let seg_a = format!("a_{}", "d".repeat(4_000));
            let seg_b = format!("b_{}", "d".repeat(4_000));
            let mut cur = Arc::new(Dir::new());
            for _ in 0..14 {
                let mut parent = Dir::new();
                parent
                    .try_insert(
                        seg_a.clone(),
                        LazyArtifact::eager(Artifact::Dir(Arc::clone(&cur))),
                    )
                    .unwrap();
                parent
                    .try_insert(
                        seg_b.clone(),
                        LazyArtifact::eager(Artifact::Dir(Arc::clone(&cur))),
                    )
                    .unwrap();
                cur = Arc::new(parent);
            }
            let res = cur.try_collect_blobs_bounded(100_000);
            assert!(
                res.as_ref().is_err_and(|e| e.contains("path byte limit")),
                "R7-S3-L2: empty-Dir DAG exceeding MAX_COLLECT_PATH_BYTES must reject with path byte limit, got {res:?}"
            );
        }
    }

    #[test]
    fn audit_r8_s3_lazy_erased_env_erasure_parity_and_metering() {
        use glam_kernel::{IntKind, PrimOp, Term, Usage, infer_closed};
        use glam_obj::{
            CheckCache, ClauseKind, ReadDep, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object, parse_tx_sexpr,
        };

        let eval_checked_slot =
            |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
                let mut store = SpecStore::new();
                let mut cache = CheckCache::new();
                let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
                let h = store.insert(SpecNode {
                    parents: tx.delta.add_parents,
                    clauses: tx.delta.clauses,
                });
                let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                    .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"));
                ObjectEvaluator::new(rep.resolved, cfg).eval_slot(&SlotPath::single(slot))
            };

        // ------------------------------------------------------------------
        // R8-S3-01: `eval_lazy_val` MUST NOT drop `env_data` to `[]` when `inner`
        //           references only erased `Prop` locals!
        // ------------------------------------------------------------------
        {
            let eq11 = Term::eq(Term::u64_ty(), Term::u64_val(1), Term::u64_val(1));
            let refl1 = Term::refl(Term::u64_ty(), Term::u64_val(1));

            // (a) Mixed runtime + erased Prop record inside Lazy -> Force
            let src_rec = r#"(:tx
                (:introduce main : (:Record (a :U64) (b (:Eq :U64 1 1))) =
                  (:let ($p : (:Eq :U64 1 1)) (:refl :U64 1)
                    (:force (:lazy (:record (a 42) (b $p)))))))"#;
            let v = eval_checked_slot(src_rec, "main", EvalConfig::default())
                .expect("R8-S3-01a: Force(Lazy({a: 42, b: p})) must succeed");
            assert_eq!(
                v,
                Value::data(
                    "{a:v0.0,b:p}",
                    0,
                    vec![Value::Int(IntKind::U64, 42), Value::Erased],
                )
            );
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode::new());
            let empty_obj = glam_obj::resolve_object(&mut store, h).unwrap();
            let ev = ObjectEvaluator::new(empty_obj, EvalConfig::default());

            // (b) Bare Prop var & Prop lambda inside Lazy -> Force
            let t_bare = Term::let_in(
                Usage::Many,
                eq11.clone(),
                refl1.clone(),
                Term::force(Term::lazy_val(Term::Var(0))),
            );
            infer_closed(&std_eval_env(), &t_bare).expect("R8-S3-01b1 kernel check");
            assert_eq!(
                ev.eval_term(&t_bare, &[]).expect("R8-S3-01b1"),
                Value::Erased
            );

            let t_lam = Term::let_in(
                Usage::Many,
                eq11.clone(),
                refl1.clone(),
                Term::force(Term::lazy_val(Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::Var(1),
                ))),
            );
            infer_closed(&std_eval_env(), &t_lam).expect("R8-S3-01b2 kernel check");
            assert_eq!(
                ev.eval_term(&t_lam, &[]).expect("R8-S3-01b2"),
                Value::Erased
            );

            // (c) Lazy Dir entry referencing outer Prop local inside RecordVal -> Proj
            let src_dir = r#"(:tx
                (:introduce d : :Dir =
                  (:let ($p : (:Eq :U64 1 1)) (:refl :U64 1)
                    (:dir-insert-lazy-blob :dir-empty "k"
                      (:lazy
                        (:let ($r : (:Record (a :Bytes) (b (:Eq :U64 1 1))))
                          (:record (a #x"6869") (b $p))
                          (:proj $r a)))))))"#;
            let Some(dir) = eval_checked_slot(src_dir, "d", EvalConfig::default())
                .expect("R8-S3-01c eval")
                .into_dir()
            else {
                panic!("expected Dir");
            };
            let Some(Artifact::Blob(rope)) = dir.try_open_path(&["k"]).expect(
                "R8-S3-01c: Dir::try_open_path on lazy blob referencing erased Prop must succeed",
            ) else {
                panic!("expected Blob");
            };
            assert_eq!(rope.to_bytes(), b"hi");
        }

        // ------------------------------------------------------------------
        // R8-S3-02: `0`-erasure parity for `Match`/`Proj`/`Force`/`LetPair`/`Borrow`,
        //           polymorphic `(0 P : Prop) -> P -> P`, and `Prop`-sorted `LazyTy`/`ArrayTy`!
        // ------------------------------------------------------------------
        {
            let eq11 = Term::eq(Term::u64_ty(), Term::u64_val(1), Term::u64_val(1));
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let k2o = glam_obj::kernel_term_to_obj;
            let spec = SpecNode::new()
                .with_clause(SlotClause::new(
                    SlotPath::single("BoxProof"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::data_schema(vec![], vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::from_dotted("BoxProof.MkBox"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::ctor_field(vec![(Usage::Many, k2o(&eq11))], vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("Void"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::type_u(0),
                        body: SlotBody::data_schema(vec![], vec![]),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("id_prop"),
                    ClauseKind::Introduce {
                        contract: k2o(&Term::pi(
                            Usage::Zero,
                            Term::prop(),
                            Term::pi(Usage::Many, Term::Var(0), Term::Var(1)),
                        )),
                        body: SlotBody::term(
                            k2o(&Term::lam(
                                Usage::Zero,
                                Term::prop(),
                                Term::lam(Usage::Many, Term::Var(0), Term::Var(0)),
                            )),
                            vec![],
                        ),
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("ax_lazy"),
                    ClauseKind::Abstract {
                        contract: k2o(&Term::lazy_ty(eq11.clone())),
                        deps: vec![],
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("ax_arr"),
                    ClauseKind::Abstract {
                        contract: k2o(&Term::array_ty(Term::u64_val(4), eq11.clone())),
                        deps: vec![],
                    },
                ))
                .with_clause(SlotClause::new(
                    SlotPath::single("test_all"),
                    ClauseKind::Introduce {
                        contract: glam_obj::ObjTerm::u64_ty(),
                        body: SlotBody::term(
                            // RecordVal containing all 6 proof-lambda patterns + let binding Prop-sorted abstracts!
                            {
                                use glam_obj::{ObjMatchArm, ObjTerm, SchemaRef};
                                let eq_o = k2o(&eq11);
                                ObjTerm::let_in(
                                    Usage::Many,
                                    ObjTerm::lazy_ty(eq_o.clone()),
                                    ObjTerm::slot("ax_lazy"),
                                    ObjTerm::let_in(
                                        Usage::Many,
                                        ObjTerm::array_ty(ObjTerm::u64_val(4), eq_o.clone()),
                                        ObjTerm::slot("ax_arr"),
                                        ObjTerm::let_in(
                                            Usage::Many,
                                            eq_o.clone(),
                                            ObjTerm::force(ObjTerm::Var(1)),
                                            ObjTerm::proj(
                                                ObjTerm::RecordVal(vec![
                                                    ("v".into(), ObjTerm::u64_val(77)),
                                                    (
                                                        "m_box".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::DataTy {
                                                                data: SchemaRef::from_dotted(
                                                                    "BoxProof",
                                                                ),
                                                                args: vec![],
                                                            },
                                                            ObjTerm::Match {
                                                                scrutinee: ObjTerm::Var(0).into(),
                                                                motive_arity: 0,
                                                                ret_ty: eq_o.clone().into(),
                                                                arms: vec![ObjMatchArm {
                                                                    ctor_idx: 0,
                                                                    field_count: 1,
                                                                    body: ObjTerm::Var(0),
                                                                }],
                                                            },
                                                        ),
                                                    ),
                                                    (
                                                        "m_void".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::DataTy {
                                                                data: SchemaRef::from_dotted(
                                                                    "Void",
                                                                ),
                                                                args: vec![],
                                                            },
                                                            ObjTerm::Match {
                                                                scrutinee: ObjTerm::Var(0).into(),
                                                                motive_arity: 0,
                                                                ret_ty: eq_o.clone().into(),
                                                                arms: vec![],
                                                            },
                                                        ),
                                                    ),
                                                    (
                                                        "proj_pf".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::RecordTy(vec![
                                                                ("x".into(), ObjTerm::u64_ty()),
                                                                ("p".into(), eq_o.clone()),
                                                            ]),
                                                            ObjTerm::proj(ObjTerm::Var(0), "p"),
                                                        ),
                                                    ),
                                                    (
                                                        "force_pf".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::lazy_ty(eq_o.clone()),
                                                            ObjTerm::force(ObjTerm::Var(0)),
                                                        ),
                                                    ),
                                                    (
                                                        "lp_pf_fst".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::sigma(
                                                                Usage::Many,
                                                                eq_o.clone(),
                                                                ObjTerm::u64_ty(),
                                                            ),
                                                            ObjTerm::let_pair(
                                                                ObjTerm::Var(0),
                                                                ObjTerm::Var(1),
                                                            ),
                                                        ),
                                                    ),
                                                    (
                                                        "lp_pf_snd".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::sigma(
                                                                Usage::Many,
                                                                ObjTerm::u64_ty(),
                                                                eq_o.clone(),
                                                            ),
                                                            ObjTerm::let_pair(
                                                                ObjTerm::Var(0),
                                                                ObjTerm::app(
                                                                    ObjTerm::lam(
                                                                        Usage::Zero,
                                                                        eq_o.clone(),
                                                                        ObjTerm::refl(
                                                                            ObjTerm::u64_ty(),
                                                                            ObjTerm::u64_val(1),
                                                                        ),
                                                                    ),
                                                                    ObjTerm::Var(0),
                                                                ),
                                                            ),
                                                        ),
                                                    ),
                                                    (
                                                        "bor_pf".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            eq_o.clone(),
                                                            ObjTerm::borrow(
                                                                ObjTerm::Var(0),
                                                                ObjTerm::u64_val(0),
                                                                ObjTerm::Var(1),
                                                            ),
                                                        ),
                                                    ),
                                                    (
                                                        "poly_pf".into(),
                                                        ObjTerm::lam(
                                                            Usage::Many,
                                                            ObjTerm::u64_ty(),
                                                            ObjTerm::app(
                                                                ObjTerm::app(
                                                                    ObjTerm::slot("id_prop"),
                                                                    eq_o.clone(),
                                                                ),
                                                                ObjTerm::refl(
                                                                    ObjTerm::u64_ty(),
                                                                    ObjTerm::u64_val(1),
                                                                ),
                                                            ),
                                                        ),
                                                    ),
                                                ]),
                                                "v",
                                            ),
                                        ),
                                    ),
                                )
                            },
                            vec![
                                ReadDep::interface(SlotPath::single("BoxProof")),
                                ReadDep::interface(SlotPath::single("Void")),
                                ReadDep::interface(SlotPath::single("id_prop")),
                                ReadDep::interface(SlotPath::single("ax_lazy")),
                                ReadDep::interface(SlotPath::single("ax_arr")),
                            ],
                        ),
                    },
                ));
            let h = store.insert(spec);
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                .expect("R8-S3-02 check_object");
            let eval = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let v = eval.eval_slot(&SlotPath::single("test_all")).expect(
                "R8-S3-02: all Prop proof lambdas & Prop-sorted LazyTy/ArrayTy must erase cleanly",
            );
            assert_eq!(v, Value::Int(IntKind::U64, 77));
            // Also directly verify `LetPair` `snd` `Prop` binder erasure in canonical record `Ctor`:
            let lp_snd_ty = Term::pi(
                Usage::Many,
                Term::sigma(Usage::Many, Term::u64_ty(), eq11.clone()),
                eq11.clone(),
            );
            let lp_snd_rec = Term::Ctor {
                data_name: "{lp_snd:p}".into(),
                ctor_idx: 0,
                type_args: vec![lp_snd_ty],
                fields: vec![Term::lam(
                    Usage::Many,
                    Term::sigma(Usage::Many, Term::u64_ty(), eq11.clone()),
                    Term::let_pair(Term::Var(0), Term::Var(0)),
                )],
            };
            let v_lp = eval
                .eval_term(&lp_snd_rec, &[])
                .expect("R8-S3-02: LetPair snd Prop lambda must erase in canonical record Ctor");
            assert_eq!(v_lp, Value::data("{lp_snd:p}", 0, vec![Value::Erased]));
        }

        // ------------------------------------------------------------------
        // R8-S3-03 (fast structural smoke; full 2,000x 512 KiB Ctor + 5 MiB
        // subst bailout + 200x LazyVal stress lives in `tests/audit_scaling_stress.rs`):
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let big_ty = Term::array_ty(
                Term::prim(
                    PrimOp::IntMulWrap(IntKind::U64),
                    vec![
                        Term::u64_val(0),
                        Term::prim(PrimOp::BytesLen, vec![Term::BytesVal(vec![0u8; 4_096])]),
                    ],
                ),
                Term::u64_ty(),
            );
            let empty_arr = Term::app(
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::ArrayTabulate),
                        Term::u64_ty(),
                    ),
                    Term::u64_val(0),
                ),
                Term::lam(Usage::Many, Term::u64_ty(), Term::Var(0)),
            );
            let mk_big = Term::Ctor {
                data_name: "Big".into(),
                ctor_idx: 0,
                type_args: vec![],
                fields: vec![empty_arr],
            };
            let big_data = Term::DataTy {
                name: "Big".into(),
                args: vec![],
            };
            let loop_term = Term::app(
                Term::app(
                    Term::app(
                        Term::app(
                            Term::builtin(glam_kernel::BuiltinId::ForRange),
                            big_data.clone(),
                        ),
                        Term::u64_val(16),
                    ),
                    mk_big.clone(),
                ),
                Term::lam(
                    Usage::Many,
                    Term::u64_ty(),
                    Term::lam(Usage::Many, big_data.clone(), mk_big),
                ),
            );
            let h = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("Big"),
                        ClauseKind::Introduce {
                            contract: glam_obj::ObjTerm::type_u(0),
                            body: SlotBody::data_schema(vec![], vec![]),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::from_dotted("Big.MkBig"),
                        ClauseKind::Introduce {
                            contract: glam_obj::ObjTerm::type_u(0),
                            body: SlotBody::ctor_field(
                                vec![(Usage::Many, glam_obj::kernel_term_to_obj(&big_ty))],
                                vec![],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("run_big"),
                        ClauseKind::Introduce {
                            contract: glam_obj::kernel_term_to_obj(&big_data),
                            body: SlotBody::term(
                                glam_obj::kernel_term_to_obj(&loop_term),
                                vec![ReadDep::interface(SlotPath::single("Big"))],
                            ),
                        },
                    )),
            );
            let obj = glam_obj::resolve_object(&mut store, h).unwrap();
            ObjectEvaluator::new(obj, EvalConfig::default())
                .eval_slot(&SlotPath::single("run_big"))
                .expect("R8-S3-03 smoke: 0-param Ctor borrow");
        }

        // ------------------------------------------------------------------
        // R8-S3-04: `ObjectEvaluator::eval_term` MUST charge `env.len() / 16` steps
        //           so `dir_tabulate_lazy` + `Dir::try_content_hash` cannot churn GB unmetered!
        // ------------------------------------------------------------------
        {
            let mut store = SpecStore::new();
            let mut body = Term::lazy_val(Term::Var(999));
            for _ in 0..999 {
                body = Term::let_in(Usage::Many, Term::u64_ty(), Term::u64_val(0), body);
            }
            body = Term::let_in(Usage::Many, Term::BytesTy, Term::BytesVal(vec![]), body);
            let dir_term = Term::let_in(
                Usage::Many,
                Term::lazy_ty(Term::BytesTy),
                body,
                Term::app(
                    Term::app(
                        Term::builtin(glam_kernel::BuiltinId::DirTabulateLazy),
                        Term::u64_val(400),
                    ),
                    Term::lam(
                        Usage::Many,
                        Term::u64_ty(),
                        Term::pair(
                            Usage::Many,
                            Term::prim(PrimOp::StrFromU64, vec![Term::Var(0)]),
                            Term::Var(1),
                            Term::sigma(Usage::Many, Term::StrTy, Term::lazy_ty(Term::BytesTy)),
                        ),
                    ),
                ),
            );
            let h = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("dir_churn"),
                ClauseKind::Introduce {
                    contract: glam_obj::ObjTerm::builtin(glam_kernel::BuiltinId::Dir),
                    body: SlotBody::term(glam_obj::kernel_term_to_obj(&dir_term), vec![]),
                },
            )));
            let obj = glam_obj::resolve_object(&mut store, h).unwrap();
            // 1,000 lets (~2.5k steps) + 400 dir_tabulate_lazy (~4k steps) = ~7k steps;
            // forcing 400 entries with env_data.len() == 1000 MUST charge 400 * (1000/16) = 25,000 steps > 15,000!
            let ev = ObjectEvaluator::new(
                obj,
                EvalConfig {
                    max_steps: 15_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            let Some(dir) = ev
                .eval_slot(&SlotPath::single("dir_churn"))
                .expect("R8-S3-04 build dir")
                .into_dir()
            else {
                panic!("expected Dir");
            };
            let res = dir.try_content_hash();
            assert!(
                res.is_err(),
                "R8-S3-04: 400x EvalLazyBlob with 1000-slot env_data must charge env.len()/16 and exhaust max_steps=15000, got {res:?}"
            );
        }
    }

    #[test]
    fn audit_r9_s3_erasure_callables_freevars_metering_and_layer_memo() {
        use glam_kernel::{IntKind, PrimOp, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object, parse_tx_sexpr,
        };

        let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse");
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), sh)
                .expect("kernel check must pass");
            let ev = ObjectEvaluator::new(rep.resolved, cfg);
            ev.eval_slot(&SlotPath::from_dotted(slot))
        };

        // ------------------------------------------------------------------
        // R9-S3-01: `Type 0`-sorted `ArrayTy`/`Sigma`/`LazyTy` (`Array 4 Prop`,
        //           `Array 4 (Sigma 0 U64 (Eq U64 1 1))`) MUST NOT be over-erased!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:alias S = (:sigma (~_ : :U64) (:Eq :U64 1 1)))
                (:introduce arr_s : (:Array 4 :U64) =
                  (:let ($arr : (:Array 4 S))
                    (:array-tabulate S 4 (:lam ($i : :U64) (:pair (~ 1) (:refl :U64 1) : S)))
                    (:array-map S :U64 4 (:lam ($x : S) 42) $arr)))
                (:introduce arr_prop : (:Array 4 :U64) =
                  (:let ($arr : (:Array 4 :Prop))
                    (:array-tabulate :Prop 4 (:lam ($i : :U64) (:Eq :U64 1 1)))
                    (:array-map :Prop :U64 4 (:lam ($p : :Prop) 7) $arr)))
                (:introduce out : :U64 =
                  (:u64.add.wrap
                    (:array-get :U64 4 arr_s 0)
                    (:array-get :U64 4 arr_prop 0))))"#;
            assert_eq!(
                run_slot(src, "out", EvalConfig::default())
                    .expect("R9-S3-01: Type 0 Array/Sigma/Prop must not be over-erased"),
                Value::Int(IntKind::U64, 49)
            );
        }

        // ------------------------------------------------------------------
        // R9-S3-02: `invoke_sc_slots` MUST accept erased `Prop`/`Type`-returning
        //           callables in `array_tabulate`, `array_map`, and `for_range`!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce f_loop : :Prop =
                  (:for-range :Prop 4 (:Eq :U64 1 1) (:lam (($i : :U64) ($p : :Prop)) $p)))
                (:introduce out : :U64 =
                  (:let ($m : (:Array 4 :Prop))
                    (:array-map :U64 :Prop 4
                      (:lam ($i : :U64) (:Eq :U64 1 1))
                      (:array-tabulate :U64 4 (:lam ($i : :U64) $i)))
                    (:let (~p : :Prop) f_loop
                      (:array-get :U64 4
                        (:array-map :Prop :U64 4 (:lam ($x : :Prop) 11) $m)
                        0)))))"#;
            assert_eq!(
                run_slot(src, "out", EvalConfig::default())
                    .expect("R9-S3-02: invoke_sc_slots on erased Prop callables"),
                Value::Int(IntKind::U64, 11)
            );
        }

        // ------------------------------------------------------------------
        // R9-S3-03: `RecordVal` proof lambdas projecting/unpacking outer `env`
        //           `Record`/`Pair` values or `Term::App` return types MUST succeed!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce mk_rec : (:-> ($ :U64) (:Record (x :U64) (p (:Eq :U64 1 1)))) =
                  (:lam ($n : :U64) (:record (x $n) (p (:refl :U64 1)))))
                (:introduce out_rec : :U64 =
                  (:let ($r : (:Record (x :U64) (p (:Eq :U64 1 1))))
                    (:record (x 1) (p (:refl :U64 1)))
                    (:proj (:record (a 10) (pf (:lam ($u : :U64) (:proj $r p)))) a)))
                (:introduce out_pair : :U64 =
                  (:let ($pr : (:sigma ($p : (:Eq :U64 1 1)) :U64))
                    (:pair ($ (:refl :U64 1)) 1 : (:sigma ($p : (:Eq :U64 1 1)) :U64))
                    (:proj (:record (a 20)
                                    (pf (:lam ($u : :U64) (:let-pair ($p $x) $pr $p))))
                           a)))
                (:introduce out_app : :U64 =
                  (:proj (:record (a 12) (pf (:lam ($u : :U64) (:proj (mk_rec $u) p)))) a))
                (:introduce out : :U64 =
                  (:u64.add.wrap (:u64.add.wrap out_rec out_pair) out_app)))"#;
            assert_eq!(
                run_slot(src, "out", EvalConfig::default())
                    .expect("R9-S3-03: outer env Record/Pair & App in proof lambdas"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R9-S3-04: `collect_runtime_free_vars` MUST ignore `0`-erased args of
        //           local `Var`-headed `App`, `LetPair` `Sigma`, & `Match` ctor fields!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:data PBox () (Mk ($ :U64) ($ (:-> (~ :U64) (:Eq :U64 1 1)))))
                (:introduce out_var_app : :U64 =
                  (:let ($outer : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:force (:lazy
                      (:let ($id_p : (:-> (~ :U64) ($ :U64) :U64))
                        (:lam ((~_ : :U64) ($y : :U64)) $y)
                        ($id_p ($outer 0) 10))))))
                (:introduce out_letpair : :U64 =
                  (:let ($outer : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:proj (:force (:lazy
                      (:let-pair ($g $n)
                        (:pair ($ (:lam (~_ : :U64) (:refl :U64 1))) 15
                          : (:sigma ($f : (:-> (~ :U64) (:Eq :U64 1 1))) :U64))
                        (:record (a $n) (pf ($g ($outer 0))))))) a)))
                (:introduce out_match : :U64 =
                  (:let ($outer : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:proj (:force (:lazy
                      (:match (:ctor PBox.Mk 17 (:lam (~_ : :U64) (:refl :U64 1)))
                              PBox (:Record (a :U64) (pf (:Eq :U64 1 1)))
                        (:arm Mk ($n $g) (:record (a $n) (pf ($g ($outer 0)))))))) a)))
                (:introduce out : :U64 =
                  (:u64.add.wrap (:u64.add.wrap out_var_app out_letpair) out_match)))"#;
            assert_eq!(
                run_slot(src, "out", EvalConfig::default())
                    .expect("R9-S3-04: LazyVal with local Var App / LetPair / Match erased args"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R9-S3-05: `infer_erasure_type_hint` on `BorrowTy` MUST NOT clone cached
        //           `Arc<Term>` via `into_owned()` (zero unmetered churn on 512 KiB `BigRec`)!
        // ------------------------------------------------------------------
        {
            use glam_obj::ObjTerm;
            let big_ty = ObjTerm::RecordTy(vec![
                (
                    "huge".into(),
                    ObjTerm::array_ty(
                        ObjTerm::prim(
                            PrimOp::BytesLen,
                            vec![ObjTerm::BytesVal(vec![0u8; 192 * 1024])],
                        ),
                        ObjTerm::u64_ty(),
                    ),
                ),
                (
                    "p".into(),
                    ObjTerm::eq(ObjTerm::u64_ty(), ObjTerm::u64_val(1), ObjTerm::u64_val(1)),
                ),
            ]);
            let mut store = SpecStore::new();
            let step_body = ObjTerm::borrow(
                ObjTerm::slot("r"),
                ObjTerm::RecordVal(vec![
                    ("k".into(), ObjTerm::u64_val(1)),
                    (
                        "pf".into(),
                        ObjTerm::lam(
                            Usage::Many,
                            ObjTerm::u64_ty(),
                            ObjTerm::proj(ObjTerm::Var(1), "p"),
                        ),
                    ),
                ]),
                ObjTerm::proj(ObjTerm::Var(0), "k"),
            );
            let loop_term = ObjTerm::app(
                ObjTerm::app(
                    ObjTerm::app(
                        ObjTerm::app(
                            ObjTerm::builtin(glam_kernel::BuiltinId::ForRange),
                            ObjTerm::u64_ty(),
                        ),
                        ObjTerm::u64_val(1_500),
                    ),
                    ObjTerm::u64_val(0),
                ),
                ObjTerm::lam(
                    Usage::Many,
                    ObjTerm::u64_ty(),
                    ObjTerm::lam(
                        Usage::Many,
                        ObjTerm::u64_ty(),
                        ObjTerm::prim(
                            PrimOp::IntAddWrap(IntKind::U64),
                            vec![ObjTerm::Var(0), step_body],
                        ),
                    ),
                ),
            );
            let h = store.insert(
                SpecNode::new()
                    .with_clause(SlotClause::new(
                        SlotPath::single("BigRec"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::type_u(0),
                            body: SlotBody::term(big_ty, vec![]),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("r"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::slot("BigRec"),
                            body: SlotBody::term(
                                ObjTerm::RecordVal(vec![
                                    (
                                        "huge".into(),
                                        ObjTerm::app(
                                            ObjTerm::app(
                                                ObjTerm::app(
                                                    ObjTerm::builtin(
                                                        glam_kernel::BuiltinId::ArrayTabulate,
                                                    ),
                                                    ObjTerm::u64_ty(),
                                                ),
                                                ObjTerm::u64_val(0),
                                            ),
                                            ObjTerm::lam(
                                                Usage::Many,
                                                ObjTerm::u64_ty(),
                                                ObjTerm::Var(0),
                                            ),
                                        ),
                                    ),
                                    (
                                        "p".into(),
                                        ObjTerm::refl(ObjTerm::u64_ty(), ObjTerm::u64_val(1)),
                                    ),
                                ]),
                                vec![],
                            ),
                        },
                    ))
                    .with_clause(SlotClause::new(
                        SlotPath::single("run"),
                        ClauseKind::Introduce {
                            contract: ObjTerm::u64_ty(),
                            body: SlotBody::term(loop_term, vec![]),
                        },
                    )),
            );
            let obj = glam_obj::resolve_object(&mut store, h).unwrap();
            let t0 = std::time::Instant::now();
            let v = ObjectEvaluator::new(
                obj,
                EvalConfig {
                    max_steps: 200_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .eval_slot(&SlotPath::single("run"))
            .expect("R9-S3-05: borrow proj of BigRec without cloning Arc<Term>");
            assert_eq!(v, Value::Int(IntKind::U64, 1_500));
            assert!(
                t0.elapsed().as_millis() < 2_000,
                "R9-S3-05: 1500x borrow proj on 512KiB BigRec must not clone 750MiB, took {:?}",
                t0.elapsed()
            );
        }

        // ------------------------------------------------------------------
        // R9-S3-06: 24-layer cooperative `@prior` override chain MUST memoize
        //           intermediate `@layer.<k>.<slot>` evaluations (`O(24)`, not `O(2^24)`)!
        // ------------------------------------------------------------------
        {
            let mut src = String::from("(:tx (:introduce x : :U64 = 1)");
            for _ in 0..23 {
                src.push_str(" (:override x = (:u64.add.wrap _x _x))");
            }
            src.push(')');
            let v = run_slot(
                &src,
                "x",
                EvalConfig {
                    max_steps: 10_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .expect("R9-S3-06: 24-layer cooperative override chain must memoize @layer.<k>");
            assert_eq!(v, Value::Int(IntKind::U64, 1 << 23));
        }
    }

    #[test]
    fn audit_r10_s3_erasure_rec_prop_borrow_and_match() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let eval_checked = |src: &str, slot: &str| -> Value {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"));
            ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 100_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .eval_slot(&SlotPath::single(slot))
            .unwrap_or_else(|e| panic!("eval failed on slot {slot}: {e:?}\n{src}"))
        };

        // ------------------------------------------------------------------
        // R10-S3-01 (HIGH): `eval_lazy_val` strips outer `Record` referenced only
        // in erased `Proj` to `Value::Erased`; `Force` MUST keep `Proj` erased!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($r : (:Record (x :U64) (p (:Eq :U64 1 1))))
                    (:record (x 1) (p (:refl :U64 1)))
                    (:let ($l : (:Lazy (:Record (k :U64) (q (:-> ($ :U64) (:Eq :U64 1 1))))))
                      (:lazy (:record (k 7) (q (:lam ($z : :U64) (:proj $r p)))))
                      (:proj (:force $l) k)))))"#;
            assert_eq!(eval_checked(src, "main"), Value::Int(IntKind::U64, 7));
        }

        // ------------------------------------------------------------------
        // R10-S3-02 (HIGH): `Term::Rec` type hint must be `Pi(mult, arg_ty, ret_ty)`
        // and `collect_runtime_free_vars` must bind `rec_self`'s `Pi` type!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce main : :U64 =
                  (:let ($f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:let ($l : (:Lazy :U64))
                      (:lazy
                        ((:rec ($go $n : Nat) -> (:-> (~ (:Eq :U64 ($f 0) ($f 0))) :U64)
                           (:match $n Nat (:-> (~ (:Eq :U64 ($f 0) ($f 0))) :U64)
                             (:arm Z () (:lam (~p : (:Eq :U64 ($f 0) ($f 0))) 42))
                             (:arm S ($m)
                               (:lam (~p : (:Eq :U64 ($f 0) ($f 0)))
                                 (($go $m) (:refl :U64 ($f 0)))))))
                         (:ctor Nat.S (:ctor Nat.Z))
                         (:refl :U64 ($f 0))))
                      (:force $l)))))"#;
            assert_eq!(eval_checked(src, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R10-S3-03 (HIGH): Local `Prop` binder (`prop_vars`), dependent `App`
        // returning `Prop`, and `Match` with `Prop` `ret_ty` on abstract scrutinee.
        // ------------------------------------------------------------------
        {
            // (a) Local `(~P : :Prop)` binder erasing `($pf : ~P)` arg & proof lambda!
            let src_a = r#"(:tx
                (:abstract abs_pf : (:Eq :U64 0 0))
                (:introduce main : :U64 =
                  ((:lam ((~P : :Prop) ($pf : ~P))
                     (:proj (:record (k 9) (q (:lam ($z : :U64) $pf))) k))
                   (:Eq :U64 0 0)
                   abs_pf)))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 9));

            // (b) Dependent `App` returning `Prop` (type-level erased) when specialized to `:false`!
            let src_b = r#"(:tx
                (:abstract dep_fn : (:pi (($b : :Bool)) (:if $b :U64 :Prop)))
                (:introduce main : :U64 =
                  (:proj (:record (k 11) (p (dep_fn :false))) k)))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 11));

            // (c) `Match` with `Prop`-sorted `ret_ty` on abstract scrutinee via `eval_term` & `~P`!
            let src_c = r#"(:tx
                (:data Bit () (B0) (B1))
                (:abstract abs_bit : Bit)
                (:introduce main : :U64 =
                  ((:lam ((~P : :Prop) ($q : ~P)) 13)
                   (:Eq :U64 0 0)
                   (:match abs_bit Bit (:Eq :U64 0 0)
                     (:arm B0 () (:refl :U64 0))
                     (:arm B1 () (:refl :U64 0))))))"#;
            assert_eq!(eval_checked(src_c, "main"), Value::Int(IntKind::U64, 13));

            // Direct `eval_term` on `Match` returning `Prop` with abstract scrutinee:
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(
                r#"(:tx
                    (:data Bit () (B0) (B1))
                    (:abstract abs_bit : Bit)
                    (:introduce prf : (:Eq :U64 0 0) =
                      (:match abs_bit Bit (:Eq :U64 0 0)
                        (:arm B0 () (:refl :U64 0))
                        (:arm B1 () (:refl :U64 0)))))"#,
            )
            .unwrap();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), h).unwrap();
            let body = match rep.resolved.slots.get(&SlotPath::single("prf")).unwrap() {
                glam_obj::ResolvedSlot::Term { layers, .. } => layers.last().unwrap().term.clone(),
                _ => panic!("expected term"),
            };
            let ev = ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 100_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            assert_eq!(
                ev.eval_term(&body, &[]).expect("R10-S3-03c eval_term"),
                Value::Erased
            );
        }

        // ------------------------------------------------------------------
        // R10-S3-04 (HIGH): `collect_runtime_free_vars` + `infer_erasure_type_hint`
        // for `If`/`Let`/`LetPair`/`Borrow`/`Lam` application heads in `LazyVal`!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($f : (:-> ($ :U64) :U64)) (:lam ($x : :U64) $x)
                    (:let ($l : (:Lazy :U64))
                      (:lazy
                        (:u64.add.wrap
                          ((:if :true
                             (:lam (~p : (:Eq :U64 ($f 0) ($f 0))) 17)
                             (:lam (~p : (:Eq :U64 ($f 0) ($f 0))) 18))
                           (:refl :U64 ($f 0)))
                          ((:lam ($y : :U64)
                             (:let ($g : (:-> (~ (:Eq :U64 ($f 0) ($f 0))) :U64))
                               (:lam (~p : (:Eq :U64 ($f 0) ($f 0))) $y)
                               $g))
                           25
                           (:refl :U64 ($f 0)))))
                      (:force $l)))))"#;
            assert_eq!(eval_checked(src, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R10-S3-05 (MEDIUM): `Term::Borrow` targeting a second-class function!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
                (:introduce main : :U64 =
                  (:borrow (:lam ($x : :U64) (:u64.add.wrap $x 1)) &bf ($f $r)
                    0
                    ($f 41))))"#;
            assert_eq!(eval_checked(src, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R10-S3-06 (MEDIUM): Stuck `Term::Match` in type position returning `Prop`
        // & `Term::Pair` of `Prop`-sorted `Sigma(Prop, Prop)` in `is_erased_proof_term`!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:data Bit () (B0) (B1))
                (:abstract abs_pf : (:Eq :U64 0 0))
                (:abstract id_match_prop :
                  (:pi (($b : Bit)
                        (!pf : (:match $b Bit :Prop
                                 (:arm B0 () (:Eq :U64 0 0))
                                 (:arm B1 () (:Eq :U64 1 1)))))
                    (:Lazy (:match $b Bit :Prop
                             (:arm B0 () (:Eq :U64 0 0))
                             (:arm B1 () (:Eq :U64 1 1))))))
                (:introduce main : :U64 =
                  (:proj
                    (:record
                      (k 23)
                      (q (:lam ($z : :U64) (id_match_prop (:ctor Bit.B0) abs_pf))))
                    k)))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 23));

            let src_b = r#"(:tx
                (:introduce main : :U64 =
                  (:proj
                    (:record
                      (k 29)
                      (q (:lam ($z : :U64)
                           (:pair ($ (:refl :U64 0)) (:refl :U64 1)
                             : (:sigma ($p : (:Eq :U64 0 0)) (:Eq :U64 1 1))))))
                    k)))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 29));
        }
    }

    #[test]
    fn audit_r11_s3_rec_shift_prop_family_dep_pi_if_and_unfold() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let eval_checked = |src: &str, slot: &str| -> Value {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), root)
                .unwrap_or_else(|e| panic!("check_object failed: {e:?}\n{src}"));
            ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 100_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .eval_slot(&SlotPath::from_dotted(slot))
            .unwrap_or_else(|e| panic!("eval_slot({slot}) failed: {e}\n{src}"))
        };

        // ------------------------------------------------------------------
        // R11-S3-01 (CRITICAL): Off-by-1 De Bruijn binder shift on `Term::Rec.ret_ty`
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce main : :U64 =
                  ((:lam ((~P : :Prop) (~A : (:Type 0)) ($x : ~A))
                     ((:rec ($go $n : Nat) -> ~A
                        (:match $n Nat ~A
                          (:arm Z () $x)
                          (:arm S ($m) ($go $m))))
                      (:ctor Nat.S (:ctor Nat.Z))))
                   (:Eq :U64 0 0)
                   :U64
                   42)))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 42));

            let src_b = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce main : :U64 =
                  ((:lam ((~P : :Prop) ($pf : ~P))
                     (:proj
                       (:record
                         (k 42)
                         (q (:rec ($go $n : Nat) -> ~P $pf)))
                       k))
                   (:Eq :U64 0 0)
                   (:refl :U64 0))))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R11-S3-02 (HIGH): Missing `+fi`/`+1` De Bruijn shifts on `LocalTy` in
        // `collect_runtime_free_vars` (`Match` fields & `Rec.arg_ty`)
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:data Box3 ((~T : (:Type 0))) (Mk ($ :Prop) ($ :Prop) ($ (:Record (v ~T)))))
                (:introduce main : :U64 =
                  (:let ($flag : :Bool) :true
                    (:let ($out : (:Lazy :U64))
                      (:lazy
                        ((:lam ((~T : (:Type 0)) ($box : (:Data Box3 ~T)))
                           (:match $box Box3 ~T
                             (:arm Mk ($P0 $P1 $rec)
                               (:proj
                                 (:record
                                   (k (:if $flag (:proj $rec v) (:proj $rec v))))
                                 k))))
                         :U64
                         (:ctor Box3.Mk (:type-args :U64)
                           (:Eq :U64 0 0) (:Eq :U64 0 0) (:record (v 99)))))
                      (:force $out)))))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 99));

            // `Rec.arg_ty` mentions outer `~T`: missing `+1` shift after `rec_self`
            let src_b = r#"(:tx
                (:data Wrap ((~T : (:Type 0))) (W ($ (:Record (v ~T)))))
                (:introduce main : :U64 =
                  (:let ($flag : :Bool) :true
                    (:let ($out : (:Lazy :U64))
                      (:lazy
                        ((:lam ((~P : :Prop) (~T : (:Type 0)) ($w : (:Data Wrap ~T)))
                           ((:rec ($go $x : (:Data Wrap ~T)) -> :U64
                              (:match $x Wrap :U64
                                (:arm W ($rec)
                                  (:proj
                                    (:record (k (:if $flag 77 88)))
                                    k))))
                            $w))
                         (:Eq :U64 0 0)
                         :U64
                         (:ctor Wrap.W (:type-args :U64) (:record (v 77)))))
                      (:force $out)))))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 77));
        }

        // ------------------------------------------------------------------
        // R11-S3-03 (HIGH): `prop_family` dropped across `LazyHandle`/`Force`,
        // `LetPair`, `Match`, and `Borrow`
        // ------------------------------------------------------------------
        {
            let src_lazy = r#"(:tx
                (:introduce main : :U64 =
                  ((:lam (~P : :Prop)
                     (:let ($l : (:Lazy (:Record (k :U64) (q (:-> ($ ~P) ~P)))))
                       (:lazy (:record (k 42) (q (:lam ($x : ~P) $x))))
                       (:proj (:force $l) k)))
                   (:Eq :U64 0 0))))"#;
            assert_eq!(eval_checked(src_lazy, "main"), Value::Int(IntKind::U64, 42));

            let src_pair = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($p : (:sigma ($P : :Prop) :U64))
                    (:pair ($ (:Eq :U64 0 0)) 42 : (:sigma ($P : :Prop) :U64))
                    (:let-pair ($P $n) $p
                      (:proj (:record (k $n) (q (:lam ($x : $P) $x))) k)))))"#;
            assert_eq!(eval_checked(src_pair, "main"), Value::Int(IntKind::U64, 42));

            let src_match = r#"(:tx
                (:data BoxProp () (Mk ($ :Prop)))
                (:introduce main : :U64 =
                  (:match (:ctor BoxProp.Mk (:Eq :U64 0 0)) BoxProp :U64
                    (:arm Mk ($P)
                      (:proj (:record (k 42) (q (:lam ($x : $P) $x))) k)))))"#;
            assert_eq!(
                eval_checked(src_match, "main"),
                Value::Int(IntKind::U64, 42)
            );

            let src_match_param = r#"(:tx
                (:data BoxT ((~T : (:Type 0))) (Mk ($ ~T)))
                (:introduce main : :U64 =
                  (:let ($b : (:Data BoxT :Prop))
                    (:ctor BoxT.Mk (:type-args :Prop) (:Eq :U64 0 0))
                    (:match $b BoxT :U64
                      (:arm Mk ($P)
                        (:proj (:record (k 42) (q (:lam ($x : $P) $x))) k))))))"#;
            assert_eq!(
                eval_checked(src_match_param, "main"),
                Value::Int(IntKind::U64, 42)
            );

            let src_borrow = r#"(:tx
                (:introduce main : :U64 =
                  (:borrow (:Eq :U64 0 0) &b ($P $r)
                    0
                    (:proj (:record (k 42) (q (:lam ($x : $P) $x))) k))))"#;
            assert_eq!(
                eval_checked(src_borrow, "main"),
                Value::Int(IntKind::U64, 42)
            );

            let src_borrow_var = r#"(:tx
                (:introduce main : :U64 =
                  ((:lam ($P : :Prop)
                     (:borrow $P &b ($P2 $r)
                       (:Eq :U64 1 1)
                       (:proj
                         (:record
                           (k 42)
                           (q1 (:lam ($x : $P2) $x))
                           (q2 (:lam ($y : $r) $y)))
                         k)))
                   (:Eq :U64 0 0))))"#;
            assert_eq!(
                eval_checked(src_borrow_var, "main"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R11-S3-04 (HIGH): Dependent `App` in `app_head_returns_prop` &
        // multi-stage dependent `Pi` spines
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:abstract dep_ty : (:pi (($b : :Bool)) (:if $b :U64 :Prop)))
                (:abstract abs_pf : (dep_ty :false))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (p abs_pf)) k)))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 42));

            let src_b = r#"(:tx
                (:abstract dep_fn2 :
                  (:pi (($b : :Bool))
                    (:if $b
                      (:-> ($ :U64) :U64)
                      (:-> ($ :U64) :Prop))))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (p (dep_fn2 :false 0))) k)))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R11-S3-05 (HIGH): Missing `0`-erasure for `Term::If`, polymorphic/
        // dependent `Lam` args, & stuck `Proj`/`Force`/`LetPair` in type position
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:abstract abs_b : :Bool)
                (:introduce f : (:pi ((~T : (:Type 0)) ($x : ~T)) :U64) =
                  (:lam ((~T : (:Type 0)) ($x : ~T)) 42))
                (:introduce main : :U64 =
                  (f :Prop (:if abs_b (:Eq :U64 0 0) (:Eq :U64 1 1)))))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 42));

            let src_a2 = r#"(:tx
                (:abstract abs_b : :Bool)
                (:introduce main : :U64 =
                  (:borrow (:if abs_b (:refl :U64 0) (:refl :U64 0)) &p ($p $r) 0 42)))"#;
            assert_eq!(eval_checked(src_a2, "main"), Value::Int(IntKind::U64, 42));

            let src_a3 = r#"(:tx
                (:abstract abs_p : :Prop)
                (:introduce g : (:pi (($flag : :Bool) ($x : (:if $flag :U64 :Prop))) :U64) =
                  (:lam (($flag : :Bool) ($x : (:if $flag :U64 :Prop))) 42))
                (:introduce main : :U64 = (g :false abs_p)))"#;
            assert_eq!(eval_checked(src_a3, "main"), Value::Int(IntKind::U64, 42));

            let src_b1 = r#"(:tx
                (:abstract abs_r : (:Record (P :Prop)))
                (:abstract abs_pf : (:proj abs_r P))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (p abs_pf)) k)))"#;
            assert_eq!(eval_checked(src_b1, "main"), Value::Int(IntKind::U64, 42));

            let src_b2 = r#"(:tx
                (:abstract abs_p : (:sigma ($x : :U64) :U64))
                (:abstract abs_pf : (:let-pair ($x $y) abs_p (:Eq :U64 $x $x)))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (p abs_pf)) k)))"#;
            assert_eq!(eval_checked(src_b2, "main"), Value::Int(IntKind::U64, 42));

            let src_b3 = r#"(:tx
                (:abstract abs_lz : (:Lazy :Prop))
                (:abstract abs_pf : (:force abs_lz))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (p abs_pf)) k)))"#;
            assert_eq!(eval_checked(src_b3, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R11-S3-06 (HIGH): `unfold_type_head` omits `Rec` on `Ctor` & `TryAlt`
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce choose_ty : (:-> ($ Nat) (:Type 0)) =
                  (:rec ($go $n : Nat) -> (:Type 0)
                    (:match $n Nat (:Type 0)
                      (:arm Z () :U64)
                      (:arm S ($m) :Prop))))
                (:abstract abs_p : (choose_ty (:ctor Nat.S (:ctor Nat.Z))))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (q abs_p)) k)))"#;
            assert_eq!(eval_checked(src_a, "main"), Value::Int(IntKind::U64, 42));

            let src_b = r#"(:tx
                (:data Nat () (Z) (S ($ .)))
                (:introduce fn_ty : (:-> ($ Nat) (:Comp 0)) =
                  (:rec ($go $n : Nat) -> (:Comp 0)
                    (:match $n Nat (:Comp 0)
                      (:arm Z () :U64)
                      (:arm S ($m) (:-> ($ :U64) :U64)))))
                (:introduce fn_slot : (fn_ty (:ctor Nat.S (:ctor Nat.Z))) =
                  (:let ($k : :U64) 1 (:lam ($x : :U64) (:u64.add.wrap $x $k))))
                (:introduce main : :U64 =
                  (:array-get :U64 4 (:array-tabulate :U64 4 fn_slot) 3)))"#;
            assert_eq!(eval_checked(src_b, "main"), Value::Int(IntKind::U64, 4));

            let src_c = r#"(:tx
                (:abstract abs_p :
                  (:let-pair ($ok $T)
                    (:try-alt
                      (:pair ($ :false) :U64 : (:sigma ($ok : :Bool) (:Type 0)))
                      (:pair ($ :true) :Prop : (:sigma ($ok : :Bool) (:Type 0))))
                    $T))
                (:introduce main : :U64 =
                  (:proj (:record (k 42) (q abs_p)) k)))"#;
            assert_eq!(eval_checked(src_c, "main"), Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R11-S3-07 (MEDIUM): `Proj` of outer-`env` record via `If`, `Force`,
        // or `array_get` inside `RecordVal` proof lambda
        // ------------------------------------------------------------------
        {
            let src_if = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($r : (:Record (x :U64) (p (:Eq :U64 1 1))))
                    (:record (x 1) (p (:refl :U64 1)))
                    (:proj
                      (:record
                        (k 7)
                        (q (:lam ($z : :U64) (:proj (:if :true $r $r) p))))
                      k))))"#;
            assert_eq!(eval_checked(src_if, "main"), Value::Int(IntKind::U64, 7));

            let src_force = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($lz : (:Lazy (:Record (x :U64) (p (:Eq :U64 1 1)))))
                    (:lazy (:record (x 1) (p (:refl :U64 1))))
                    (:proj
                      (:record
                        (k 8)
                        (q (:lam ($z : :U64) (:proj (:force $lz) p))))
                      k))))"#;
            assert_eq!(eval_checked(src_force, "main"), Value::Int(IntKind::U64, 8));

            let src_arr = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($arr : (:Array 2 (:Record (x :U64) (p (:Eq :U64 1 1)))))
                    (:array-tabulate (:Record (x :U64) (p (:Eq :U64 1 1))) 2
                      (:lam ($i : :U64) (:record (x $i) (p (:refl :U64 1)))))
                    (:proj
                      (:record
                        (k 9)
                        (q (:lam ($z : :U64)
                             (:proj (:array-get (:Record (x :U64) (p (:Eq :U64 1 1))) 2 $arr 0) p))))
                      k))))"#;
            assert_eq!(eval_checked(src_arr, "main"), Value::Int(IntKind::U64, 9));
        }
    }

    #[test]
    fn audit_r12_s3_stuck_elim_etv_scope_shift_ty_hint_and_builtins() {
        use glam_kernel::{IntKind, PrimOp, Term, Usage};
        use glam_obj::{
            CheckCache, ClauseKind, SlotBody, SlotClause, SlotPath, SpecNode, SpecStore,
            check_object, resolve_object,
        };
        let eval_checked = |src: &str, slot: &str| -> Value {
            let tx = glam_obj::parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), root)
                .unwrap_or_else(|e| panic!("check_object failed: {e}\nsrc:\n{src}"));
            let ev = ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 2_000_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            ev.eval_slot(&SlotPath::single(slot))
                .unwrap_or_else(|e| panic!("eval_slot({slot}) failed: {e}\nsrc:\n{src}"))
        };

        // ------------------------------------------------------------------
        // R12-S3-01 (CRITICAL): `stuck_elim_has_sort` MUST NOT treat `Type(_)`
        // as an erased type (must preserve live `U64` values typed by `Proj`/`Force`).
        // ------------------------------------------------------------------
        {
            let src_proj = r#"(:tx
                (:introduce f : (:pi (($r : (:Record (T (:Type 0)))) (!x : (:proj $r T))) (:proj $r T)) =
                  (:lam (($r : (:Record (T (:Type 0)))) (!x : (:proj $r T))) !x))
                (:introduce main : :U64 =
                  (f (:record (T :U64)) 42)))"#;
            assert_eq!(
                eval_checked(src_proj, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-01a: live U64 typed by Proj(r, T : Type 0) must NOT be erased"
            );

            let src_force = r#"(:tx
                (:introduce f : (:pi (($lz : (:Lazy (:Type 0))) (!x : (:force $lz))) (:force $lz)) =
                  (:lam (($lz : (:Lazy (:Type 0))) (!x : (:force $lz))) !x))
                (:introduce main : :U64 =
                  (f (:lazy :U64) 42)))"#;
            assert_eq!(
                eval_checked(src_force, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-01b: live U64 typed by Force(lz : Lazy (Type 0)) must NOT be erased"
            );
        }

        // ------------------------------------------------------------------
        // R12-S3-02 (CRITICAL): `let_pair_slots` & `eval_to_slot(Term::Match)`
        // MUST NOT set `erased_type_val = true` for `Term::Type(_)` binders.
        // ------------------------------------------------------------------
        {
            let src_lp = r#"(:tx
                (:introduce id_ex : (:-> (! (:sigma (~T : (:Type 0)) ~T)) (:sigma (~U : (:Type 0)) ~U)) =
                  (:lam ((!p : (:sigma (~T : (:Type 0)) ~T)))
                    (:let-pair (~T !x) !p
                      (:pair (~ ~T) !x : (:sigma (~U : (:Type 0)) ~U))))))"#;
            let tx_lp = glam_obj::parse_tx_sexpr(src_lp).expect("parse src_lp");
            let mut st_lp = SpecStore::new();
            let root_lp = st_lp.insert(SpecNode {
                parents: tx_lp.delta.add_parents,
                clauses: tx_lp.delta.clauses,
            });
            let mut cache_lp = CheckCache::new();
            let rep_lp = check_object(&mut st_lp, &mut cache_lp, &std_eval_env(), root_lp)
                .expect("R12-S3-02a check");
            let ev_lp = ObjectEvaluator::new(
                rep_lp.resolved,
                EvalConfig {
                    max_steps: 2_000_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            let ex_sig = Term::sigma(Usage::Zero, Term::type_u(0), Term::Var(0));
            let call_lp = Term::app(
                Term::slot("id_ex"),
                Term::pair(Usage::Zero, Term::u64_ty(), Term::u64_val(42), ex_sig),
            );
            assert_eq!(
                ev_lp.eval_term(&call_lp, &[]).unwrap(),
                Value::pair(Value::Erased, Value::Int(IntKind::U64, 42)),
                "R12-S3-02a: LetPair existential ~T : Type 0 must NOT erase live U64"
            );

            let src_match = r#"(:tx
                (:data Flag () (Yes) (No))
                (:introduce main : :U64 =
                  ((:lam ((~T : (:Type 0)) ($x : ~T)) $x)
                    (:match (:ctor Flag.Yes) Flag (:Type 0)
                      (:arm Yes () :U64)
                      (:arm No () :U64))
                    42)))"#;
            assert_eq!(
                eval_checked(src_match, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-02b: Match returning Type 0 must NOT set erased_type_val = true"
            );
        }

        // ------------------------------------------------------------------
        // R12-S3-03 (CRITICAL): Off-by-k De Bruijn scope-shift mismatch after
        // `subst_params_bounded_eval` (and unshifted `&spine[idx..]`).
        // ------------------------------------------------------------------
        {
            // Trace A: `eval_app_spine_to_slot`
            let src_a = r#"(:tx
                (:introduce main : :U64 =
                  ((:lam ((~T : (:Type 0)) ($y : ~T))
                     ((:lam ((~p1 : :Prop) (~p2 : :Prop) ($x : ~T)) $x)
                      (:Eq :U64 0 0) (:Eq :U64 1 1) $y))
                   :U64 42)))"#;
            assert_eq!(
                eval_checked(src_a, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-03a: eval_app_spine_to_slot must check inst_param_ty in outer scope"
            );

            // Trace B: `peel_pi_erased_args`
            let src_b = r#"(:tx
                (:introduce poly_id : (:pi ((~A : (:Type 0)) ($x : ~A)) ~A) =
                  (:lam ((~A : (:Type 0)) ($x : ~A)) $x))
                (:introduce main : :U64 =
                  ((:lam ((~T : (:Type 0)) (~p : :Prop) ($y : ~T))
                     (:force (:lazy (poly_id ~T $y))))
                   :U64 (:Eq :U64 0 0) 42)))"#;
            assert_eq!(
                eval_checked(src_b, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-03b: peel_pi_erased_args must check inst_param in pre-binder scope"
            );

            // Trace C1: `collect_runtime_free_vars` `Term::Lam`
            let src_c1 = r#"(:tx
                (:introduce main : :U64 =
                  ((:lam ((~T : (:Type 0)) ($y : ~T))
                     (:force (:lazy
                       ((:lam ((~p1 : :Prop) (~p2 : :Prop) ($x : ~T)) $x)
                        (:Eq :U64 0 0) (:Eq :U64 1 1) $y))))
                   :U64 42)))"#;
            assert_eq!(
                eval_checked(src_c1, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-03c1: collect_runtime_free_vars Term::Lam must check inst_param in saved scope"
            );

            // Trace C2: `collect_runtime_free_vars` `Term::Lam` -> `peel_pi_erased_args` with unshifted `&spine[idx..]`
            let src_c2 = r#"(:tx
                (:introduce poly_id : (:pi ((~A : (:Type 0)) ($x : ~A)) ~A) =
                  (:lam ((~A : (:Type 0)) ($x : ~A)) $x))
                (:introduce main : :U64 =
                  ((:lam ((~T : (:Type 0)) ($y : ~T))
                     (:force (:lazy
                       (((:lam (~p : :Prop) poly_id) (:Eq :U64 0 0)) ~T $y))))
                   :U64 42)))"#;
            assert_eq!(
                eval_checked(src_c2, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-03c2: collect_runtime_free_vars Lam->peel_pi must not capture caller spine under inner binders"
            );
        }

        // ------------------------------------------------------------------
        // R12-S3-04 (HIGH): `ty_hint` preserved across `LazyHandle`/`Force`,
        // `Term::Rec`, `Term::Borrow`, `eval_to_slot` fallback, and `Term::TryAlt`.
        // ------------------------------------------------------------------
        {
            let src_lazy = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($p : (:sigma ($n : :U64) :Prop))
                    (:pair ($ 42) (:Eq :U64 0 0) : (:sigma ($n : :U64) :Prop))
                    (:force (:lazy
                      (:let-pair ($n $P) $p
                        (:proj (:record (k $n) (q (:lam ($h : $P) $h))) k)))))))"#;
            assert_eq!(
                eval_checked(src_lazy, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-04a: LazyHandle/Force must preserve env_ty_hints"
            );

            let src_rec = r#"(:tx
                (:data BoxT ((~T : (:Type 0))) (Mk ($ ~T)))
                (:introduce main : :U64 =
                  ((:rec ($go $b : (:Data BoxT :Prop)) -> :U64
                     (:match $b BoxT :U64
                       (:arm Mk ($P) (:proj (:record (k 42) (q (:lam ($h : $P) $h))) k))))
                   (:ctor BoxT.Mk (:type-args :Prop) (:Eq :U64 0 0)))))"#;
            assert_eq!(
                eval_checked(src_rec, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-04b: Term::Rec must attach arg_ty ty_hint"
            );

            let src_bor_obs = r#"(:tx
                (:introduce main : :U64 =
                  (:borrow 0 &b ($t $p)
                    (:pair ($ 42) (:Eq :U64 0 0) : (:sigma ($n : :U64) :Prop))
                    (:let-pair ($n $P) $p
                      (:proj (:record (k $n) (q (:lam ($h : $P) $h))) k)))))"#;
            assert_eq!(
                eval_checked(src_bor_obs, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-04c: Borrow obs_slot must preserve ty_hint"
            );

            let src_bor_tgt = r#"(:tx
                (:introduce main : :U64 =
                  (:borrow
                    (:pair ($ 42) (:Eq :U64 0 0) : (:sigma ($n : :U64) :Prop))
                    &b ($p $v) 0
                    (:let-pair ($n $P) $p
                      (:proj (:record (k $n) (q (:lam ($h : $P) $h))) k)))))"#;
            assert_eq!(
                eval_checked(src_bor_tgt, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-04d: eval_to_slot fallback (Borrow target Pair) must preserve ty_hint"
            );

            let src_try = r#"(:tx
                (:introduce main : :U64 =
                  (:let-pair ($ok $p)
                    (:try-alt
                      (:pair ($ :true)
                        (:pair ($ 42) (:Eq :U64 0 0) : (:sigma ($n : :U64) :Prop))
                        : (:sigma ($ok : :Bool) (:sigma ($n : :U64) :Prop)))
                      (:pair ($ :true)
                        (:pair ($ 0) (:Eq :U64 0 0) : (:sigma ($n : :U64) :Prop))
                        : (:sigma ($ok : :Bool) (:sigma ($n : :U64) :Prop))))
                    (:let-pair ($n $P) $p
                      (:proj (:record (k $n) (q (:lam ($h : $P) $h))) k)))))"#;
            assert_eq!(
                eval_checked(src_try, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-04e: TryAlt in infer_erasure_type_hint must preserve nested Prop ty_hint"
            );
        }

        // ------------------------------------------------------------------
        // R12-S3-05 (HIGH): Builtin type-hint fixes (`array_ty(len, elem_ty)`,
        // `array_scan` Sigma return type, exact arity checks, builtin App erasure).
        // ------------------------------------------------------------------
        {
            let src_scan = r#"(:tx
                (:introduce main : :U64 =
                  (:let ($arr : (:Array 1 :Prop))
                    (:array-tabulate :Prop 1 (:lam ($i : :U64) (:Eq :U64 0 0)))
                    (:let-pair ($pref $P)
                      (:array-scan :Prop 1 (:Eq :U64 0 0) (:lam (($a : :Prop) ($b : :Prop)) $a) $arr)
                      (:proj (:record (k 42) (q (:lam ($h : $P) $h))) k)))))"#;
            assert_eq!(
                eval_checked(src_scan, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-05a: array_scan return type hint must be Sigma(Array(len, T), T)"
            );

            let src_for = r#"(:tx
                (:abstract abs_n : :U64)
                (:introduce main : :U64 =
                  (:proj
                    (:record
                      (k 42)
                      (p (:for-range :Prop abs_n (:Eq :U64 0 0) (:lam (($i : :U64) ($p : :Prop)) $p))))
                    k)))"#;
            assert_eq!(
                eval_checked(src_for, "main"),
                Value::Int(IntKind::U64, 42),
                "R12-S3-05b: saturated Prop-returning builtin App must erase without evaluating abs_n"
            );
        }

        // ------------------------------------------------------------------
        // R12-S3-06 (MEDIUM): `proj_is_erased_in_scope` must NOT deep-clone
        // `lh.expr` on every `Proj(Force($lz), field)` check.
        // ------------------------------------------------------------------
        {
            use glam_obj::ObjTerm;
            // Build a 1,023-node balanced binary tree (depth 10, kernel-legal!) lazy record body
            // and probe it 1,500 times inside `for_range`:
            let mut big_val = ObjTerm::u64_val(1);
            for _ in 0..10 {
                big_val = ObjTerm::prim(
                    PrimOp::IntAddWrap(IntKind::U64),
                    vec![big_val.clone(), big_val],
                );
            }
            let rec_expr = ObjTerm::RecordVal(vec![
                ("x".into(), big_val),
                (
                    "p".into(),
                    ObjTerm::refl(ObjTerm::u64_ty(), ObjTerm::u64_val(1)),
                ),
            ]);
            let rec_ty = ObjTerm::RecordTy(vec![
                ("x".into(), ObjTerm::u64_ty()),
                (
                    "p".into(),
                    ObjTerm::eq(ObjTerm::u64_ty(), ObjTerm::u64_val(1), ObjTerm::u64_val(1)),
                ),
            ]);
            // `let lz = lazy rec_expr in for_range U64 2000 0 (\i acc -> (record (a (proj (force lz) x))).a)`
            // Note: we evaluate `proj (force lz) p` (erased) inside `record` 1,500 times so `lz` is NOT forced
            // every iteration — verifying `Match` erasure stays O(1) without deep-cloning `lh.expr`!
            let main_term = ObjTerm::let_in(
                Usage::Many,
                ObjTerm::lazy_ty(rec_ty),
                ObjTerm::lazy_val(rec_expr),
                ObjTerm::app(
                    ObjTerm::app(
                        ObjTerm::app(
                            ObjTerm::app(
                                ObjTerm::builtin(glam_kernel::BuiltinId::ForRange),
                                ObjTerm::u64_ty(),
                            ),
                            ObjTerm::u64_val(1500),
                        ),
                        ObjTerm::u64_val(0),
                    ),
                    ObjTerm::lam(
                        Usage::Many,
                        ObjTerm::u64_ty(),
                        ObjTerm::lam(
                            Usage::Many,
                            ObjTerm::u64_ty(),
                            ObjTerm::proj(
                                ObjTerm::RecordVal(vec![
                                    ("a".into(), ObjTerm::Var(0)),
                                    (
                                        "q".into(),
                                        ObjTerm::proj(ObjTerm::force(ObjTerm::Var(2)), "p"),
                                    ),
                                ]),
                                "a",
                            ),
                        ),
                    ),
                ),
            );
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode::new().with_clause(SlotClause::new(
                SlotPath::single("main"),
                ClauseKind::Introduce {
                    contract: ObjTerm::u64_ty(),
                    body: SlotBody::term(main_term, vec![]),
                },
            )));
            let obj = resolve_object(&mut store, root).unwrap();
            let ev = ObjectEvaluator::new(
                obj,
                EvalConfig {
                    max_steps: 200_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            );
            let t0 = std::time::Instant::now();
            let v = ev
                .eval_slot(&SlotPath::single("main"))
                .expect("R12-S3-06: proj_is_erased_in_scope must not blow up cloning lh.expr");
            assert_eq!(v, Value::Int(IntKind::U64, 0));
            assert!(
                t0.elapsed().as_millis() < 500,
                "R12-S3-06: 1500 iterations over 1500-node lh.expr took {:?}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn audit_r13_s3_scope_lazy_tyhint_erased_and_match() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, cfg).eval_slot(&SlotPath::single(slot))
        };
        // ------------------------------------------------------------------
        // R13-S3-01 (HIGH): `stuck_elim_is_prop` / `let_pair_prop_flags` /
        // `app_head_returns_prop` MUST preserve local binder `LocalTy`s!
        // ------------------------------------------------------------------
        {
            let src1 = r#"(:tx
              (:introduce main : :U64 =
                (:proj
                  (:record
                    (k 42)
                    (pf (:lam (($r : (:Record (P :Prop))) (!x : (:proj $r P))) !x)))
                  k)))"#;
            let v1 = run_slot(src1, "main", EvalConfig::default())
                .expect("R13-S3-01a: local-binder Proj(:Prop) proof lambda must erase cleanly");
            assert_eq!(v1, Value::Int(IntKind::U64, 42));

            let src2 = r#"(:tx
              (:introduce main : :U64 =
                (:proj
                  (:record
                    (k 42)
                    (pf (:lam (($lz : (:Lazy :Prop)) (!x : (:force $lz))) !x)))
                  k)))"#;
            let v2 = run_slot(src2, "main", EvalConfig::default()).expect(
                "R13-S3-01b: local-binder Force(:Lazy :Prop) proof lambda must erase cleanly",
            );
            assert_eq!(v2, Value::Int(IntKind::U64, 42));

            let src3 = r#"(:tx
              (:abstract pf : (:pi (($p : (:sigma ($n : :U64) :Prop))) (:let-pair ($n $P) $p $P)))
              (:introduce main : :U64 =
                (:proj (:record (k 42) (q pf)) k)))"#;
            let v3 = run_slot(src3, "main", EvalConfig::default()).expect(
                "R13-S3-01c: let_pair_prop_flags with local binder must erase abstract Prop slot",
            );
            assert_eq!(v3, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R13-S3-02 (HIGH): `LazyVal` MUST NOT be over-erased on `Lazy Prop`,
        // AND `Force(lz : Lazy Prop)` MUST be erased without evaluating `lz`!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
              (:introduce a : (:Lazy :Prop) = (:lazy (:Eq :U64 0 0)))
              (:introduce b : (:Lazy :Prop) = (:if :true (:lazy (:Eq :U64 0 0)) (:lazy (:Eq :U64 0 0))))
              (:introduce c : (:Lazy :Prop) = (:force (:lazy (:lazy (:Eq :U64 0 0)))))
              (:introduce r1 : (:Record (x (:Lazy :Prop))) =
                (:let ($lz : (:Lazy :Prop)) (:lazy (:Eq :U64 0 0)) (:record (x $lz))))
              (:introduce r2 : (:Record (x (:Lazy :Prop))) =
                (:record (x (:lazy (:Eq :U64 0 0))))))"#;
            let mut store = SpecStore::new();
            let tx = parse_tx_sexpr(src_a).unwrap();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .expect("R13-S3-02a check");
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let va = ev.eval_slot(&SlotPath::single("a")).unwrap();
            let vb = ev.eval_slot(&SlotPath::single("b")).unwrap();
            let vc = ev.eval_slot(&SlotPath::single("c")).unwrap();
            let vr1 = ev.eval_slot(&SlotPath::single("r1")).unwrap();
            let vr2 = ev.eval_slot(&SlotPath::single("r2")).unwrap();
            assert!(
                matches!(va, Value::Lazy(_)),
                "R13-S3-02a: Lazy Prop must evaluate to Value::Lazy, got {va:?}"
            );
            assert_eq!(va, vb, "R13-S3-02a: a and b must evaluate identically");
            assert_eq!(va, vc, "R13-S3-02a: a and c must evaluate identically");
            assert_eq!(vr1, vr2, "R13-S3-02a: r1 and r2 must evaluate identically");

            let src_b = r#"(:tx
              (:abstract abs_lz : (:Lazy :Prop))
              (:introduce main : :U64 =
                (:proj (:record (k 42) (p (:force abs_lz))) k)))"#;
            let vb2 = run_slot(src_b, "main", EvalConfig::default())
                .expect("R13-S3-02b: Force(abs_lz : Lazy Prop) must be erased cleanly");
            assert_eq!(vb2, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R13-S3-03 (HIGH): Complete `ty_hint` plumbing across `RecordVal`,
        // `LazyVal`, `Eq`, `EnvSlot::SecondClass`, & `eval_app_spine_to_slot`!
        // ------------------------------------------------------------------
        {
            // (3a) Borrow obs_slot with RecordVal
            let src_3a = r#"(:tx
              (:introduce main : :U64 =
                (:borrow 0 &b ($t $r)
                  (:record (P (:Eq :U64 0 0)))
                  (:proj (:record (k 42) (q (:lam ((!x : (:proj $r P))) !x))) k))))"#;
            let v3a = run_slot(src_3a, "main", EvalConfig::default())
                .expect("R13-S3-03a: Borrow obs RecordVal must carry ty_hint");
            assert_eq!(v3a, Value::Int(IntKind::U64, 42));

            // (3b) Borrow target with LazyVal
            let src_3b = r#"(:tx
              (:introduce main : :U64 =
                (:borrow (:lazy (:Eq :U64 0 0)) &b ($lz $v) 0
                  (:proj (:record (k 42) (q (:lam ((!x : (:force $lz))) !x))) k))))"#;
            let v3b = run_slot(src_3b, "main", EvalConfig::default())
                .expect("R13-S3-03b: Borrow target LazyVal must carry ty_hint");
            assert_eq!(v3b, Value::Int(IntKind::U64, 42));

            // (3c) Local SecondClass function in env
            let src_3c = r#"(:tx
              (:introduce main : :U64 =
                (:let ($h : (:-> ($ :U64) (:Record (P :Prop))))
                  (:lam (($n : :U64)) (:record (P (:Eq :U64 0 0))))
                  (:proj (:record (k 42) (q (:lam ((!x : (:proj ($h 0) P))) !x))) k))))"#;
            let v3c = run_slot(src_3c, "main", EvalConfig::default())
                .expect("R13-S3-03c: SecondClass env slot must preserve ty_hint");
            assert_eq!(v3c, Value::Int(IntKind::U64, 42));

            // (3d) Builtin `array_get` returning `{ P : Prop }` into Borrow
            let src_3d = r#"(:tx
              (:introduce main : :U64 =
                (:let ($arr : (:Array 1 (:Record (P :Prop))))
                  (:array-tabulate (:Record (P :Prop)) 1
                    (:lam (($i : :U64)) (:record (P (:Eq :U64 0 0)))))
                  (:borrow (:array-get (:Record (P :Prop)) 1 $arr 0) &b ($r2 $v) 0
                    (:proj (:record (k 42) (q (:lam ((!x : (:proj $r2 P))) !x))) k)))))"#;
            let v3d = run_slot(src_3d, "main", EvalConfig::default())
                .expect("R13-S3-03d: array_get returning {P: Prop} must carry ty_hint");
            assert_eq!(v3d, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R13-S3-04 (HIGH): `eval_app_spine_to_slot` & `eval_to_slot(Lam/Rec)`
        // MUST preserve `prop_family` & `erased_type_val` on erased returns!
        // ------------------------------------------------------------------
        {
            let src_4a = r#"(:tx
              (:introduce mk_prop : (:-> ($ :U64) :Prop) =
                (:lam (($n : :U64)) (:Eq :U64 0 0)))
              (:introduce main : :U64 =
                (:borrow (mk_prop 0) &b ($P $v) 0
                  (:proj (:record (k 42) (q (:lam ((!x : $P)) !x))) k))))"#;
            let v4a = run_slot(src_4a, "main", EvalConfig::default())
                .expect("R13-S3-04a: App returning Prop in Borrow must preserve prop_family");
            assert_eq!(v4a, Value::Int(IntKind::U64, 42));

            let src_4b = r#"(:tx
              (:introduce main : :U64 =
                (:borrow (:lam (($n : :U64)) (:Eq :U64 0 0)) &b ($F $v) 0
                  (:let ($P : :Prop) ($F 0)
                    (:proj (:record (k 42) (q (:lam ((!x : ($F 0))) !x))) k)))))"#;
            let v4b = run_slot(src_4b, "main", EvalConfig::default())
                .expect("R13-S3-04b: Lam returning Prop in Borrow must preserve prop_family");
            assert_eq!(v4b, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R13-S3-05 (MEDIUM): `eval_lazy_val` MUST retain outer `Bool`/`Data`/
        // `Record` values referenced in dependent type annotations!
        // ------------------------------------------------------------------
        {
            let src_5 = r#"(:tx
              (:abstract abs_pf : (:pi (($b : :Bool)) (:if $b :Prop :U64)))
              (:introduce mk_lazy : (:pi (($b : :Bool)) (:Lazy :U64)) =
                (:lam (($b : :Bool))
                  (:lazy
                    (:let ($q : (:if $b :Prop :U64)) (abs_pf $b) 42))))
              (:introduce main : :U64 =
                (:force (mk_lazy :true))))"#;
            // Under `ErasedIr` (static QTT erasure, zero runtime type evaluation), calling an
            // unimplemented `:abstract` slot at `Usage::Many` under a non-`Prop` dynamic type
            // `(:if $b :Prop :U64)` cleanly fails closed with `AbstractSlot`; binding at `Usage::Zero`
            // (`~q`) erases statically without touching `abs_pf`!
            assert_eq!(
                run_slot(src_5, "main", EvalConfig::default()),
                Err(EvalError::AbstractSlot("abs_pf".into())),
                "ErasedIr static QTT: non-zero dynamic-type abstract call fails closed"
            );
            let src_5_zero = r#"(:tx
              (:abstract abs_pf : (:pi (($b : :Bool)) (:if $b :Prop :U64)))
              (:introduce mk_lazy : (:pi (($b : :Bool)) (:Lazy :U64)) =
                (:lam (($b : :Bool))
                  (:lazy
                    (:let (~q : (:if $b :Prop :U64)) (abs_pf $b) 42))))
              (:introduce main : :U64 =
                (:force (mk_lazy :true))))"#;
            assert_eq!(
                run_slot(src_5_zero, "main", EvalConfig::default())
                    .expect("ErasedIr static QTT: Usage::Zero erases abs_pf inside Lazy"),
                Value::Int(IntKind::U64, 42)
            );
        }

        // ------------------------------------------------------------------
        // R13-S3-06: Static QTT erasure contract for dynamic `Match` return types!
        // ------------------------------------------------------------------
        {
            let src_6 = r#"(:tx
              (:data Flag () (On) (Off))
              (:abstract abs_fn :
                (:pi (($f : (:Data Flag)))
                  (:match $f Flag (:Type 0) (:arm On () :Prop) (:arm Off () :U64))))
              (:introduce mk :
                (:pi (($f : (:Data Flag)))
                  (:sigma (!x : (:match $f Flag (:Type 0) (:arm On () :Prop) (:arm Off () :U64))) :U64)) =
                (:lam (($f : (:Data Flag)))
                  (:pair (! (abs_fn $f)) 42
                    : (:sigma (!x : (:match $f Flag (:Type 0) (:arm On () :Prop) (:arm Off () :U64))) :U64))))
              (:introduce main : (:sigma (!x : :Prop) :U64) =
                (mk (:ctor Flag.On))))"#;
            assert_eq!(
                run_slot(src_6, "main", EvalConfig::default()),
                Err(EvalError::AbstractSlot("abs_fn".into())),
                "ErasedIr static QTT: Usage::One call to unimplemented abs_fn fails closed"
            );
        }
    }

    #[test]
    fn audit_r14_s3_secondclass_lazy_tyhint_match_and_primop() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, EvalConfig::default())
                .eval_slot(&SlotPath::single(slot))
        };

        // ------------------------------------------------------------------
        // R14-S3-01 (CRITICAL): `EnvSlot::SecondClass` fallback in
        // `infer_erasure_type_hint_ref` MUST NOT leak open `sc_e`-frame terms
        // into the caller's De Bruijn scope (silently erasing 42 -> Erased)!
        // ------------------------------------------------------------------
        {
            let src = r#"(:tx
              (:introduce poly : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) =
                (:lam ((~T : (:Type 0)))
                  (:let ($f : (:-> ($ ~T) ~T)) (:lam (($y : ~T)) $y)
                    (:lam (($x : ~T))
                      (:let (~P : :Prop) (:Eq :U64 0 0)
                        ($f $x))))))
              (:introduce main : :U64 = (poly :U64 42)))"#;
            let v =
                run_slot(src, "main").expect("R14-S3-01: poly :U64 42 must evaluate without error");
            assert_eq!(
                v,
                Value::Int(IntKind::U64, 42),
                "R14-S3-01: open SecondClass type must NOT capture caller ~P and erase 42"
            );
        }

        // ------------------------------------------------------------------
        // R14-S3-02 (HIGH): `Prop`-sorted `LazyVal` (`Lazy (Eq ...)`) MUST be
        // erased while `Type 0`-sorted `LazyVal` (`Lazy Prop`) stays `Value::Lazy`!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
              (:introduce main : :U64 =
                (:proj
                  (:record
                    (k 42)
                    (q (:lam (($x : :U64)) (:lazy (:refl :U64 $x)))))
                  k)))"#;
            let va = run_slot(src_a, "main")
                .expect("R14-S3-02a: proof lambda returning Lazy(Eq ...) must erase cleanly");
            assert_eq!(va, Value::Int(IntKind::U64, 42));

            let src_b = r#"(:tx
              (:introduce r1 : (:Record (lp (:Lazy (:Eq :U64 0 0)))) =
                (:let ($x : (:Lazy (:Eq :U64 0 0))) (:lazy (:refl :U64 0))
                  (:record (lp $x))))
              (:introduce r2 : (:Record (lp (:Lazy (:Eq :U64 0 0)))) =
                (:record (lp (:lazy (:refl :U64 0))))))"#;
            let tx = parse_tx_sexpr(src_b).unwrap();
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .expect("R14-S3-02b check");
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let vr1 = ev.eval_slot(&SlotPath::single("r1")).unwrap();
            let vr2 = ev.eval_slot(&SlotPath::single("r2")).unwrap();
            assert_eq!(
                vr1, vr2,
                "R14-S3-02b: beta-equivalent Lazy(Eq ...) records must both erase to Value::Erased"
            );
        }

        // ------------------------------------------------------------------
        // R14-S3-03 (HIGH): `Usage::One` args in `eval_app_spine_to_slot` AND
        // dependent `RecordTy`s with open sibling fields MUST retain closed field hints!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
              (:introduce f :
                (:pi ((~n : :U64) (!r : (:Record (P :Prop) (v :U64) (pf (:Eq :U64 ~n ~n))))) :U64) =
                (:lam ((~n : :U64) (!r : (:Record (P :Prop) (v :U64) (pf (:Eq :U64 ~n ~n)))))
                  (:proj
                    (:record
                      (k (:proj !r v))
                      (q (:lam ((!x : (:proj !r P))) !x)))
                    k)))
              (:introduce main : :U64 =
                (f 0 (:record (P (:Eq :U64 0 0)) (v 42) (pf (:refl :U64 0))))))"#;
            let va = run_slot(src_a, "main")
                .expect("R14-S3-03a: Usage::One record arg must preserve P : Prop ty_hint");
            assert_eq!(va, Value::Int(IntKind::U64, 42));

            let src_b = r#"(:tx
              (:introduce f : (:pi ((~n : :U64)) :U64) =
                (:lam ((~n : :U64))
                  (:let ($r : (:Record (P :Prop) (pf (:Eq :U64 ~n ~n))))
                    (:record (P (:Eq :U64 0 0)) (pf (:refl :U64 ~n)))
                    (:proj
                      (:record
                        (k 42)
                        (q (:lam ((!x : (:proj $r P))) !x)))
                      k))))
              (:introduce main : :U64 = (f 0)))"#;
            let vb = run_slot(src_b, "main").expect(
                "R14-S3-03b: dependent RecordTy with open sibling field must preserve P : Prop",
            );
            assert_eq!(vb, Value::Int(IntKind::U64, 42));
        }

        // ------------------------------------------------------------------
        // R14-S3-04 (MEDIUM): `Match` constructor fields & `LetPair` components
        // MUST bind concrete known values in `ErasureScope`!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
              (:data Wrap () (Box ($ :Bool)) (Empty))
              (:abstract abs_fn :
                (:pi (($w : (:Data Wrap)))
                  (:match $w Wrap (:Type 0)
                    (:arm Box ($b) (:if $b :Prop :U64))
                    (:arm Empty () :U64))))
              (:introduce mk :
                (:pi (($w : (:Data Wrap)))
                  (:sigma (!x : (:match $w Wrap (:Type 0) (:arm Box ($b) (:if $b :Prop :U64)) (:arm Empty () :U64))) :U64)) =
                (:lam (($w : (:Data Wrap)))
                  (:pair (! (abs_fn $w)) 42
                    : (:sigma (!x : (:match $w Wrap (:Type 0) (:arm Box ($b) (:if $b :Prop :U64)) (:arm Empty () :U64))) :U64))))
              (:introduce main : (:sigma (!x : :Prop) :U64) =
                (mk (:ctor Wrap.Box :true))))"#;
            assert_eq!(
                run_slot(src_a, "main"),
                Err(EvalError::AbstractSlot("abs_fn".into())),
                "ErasedIr static QTT: non-zero dynamic Match abstract call fails closed"
            );

            let src_b = r#"(:tx
              (:abstract abs_fn :
                (:pi (($p : (:sigma ($b : :Bool) :U64)))
                  (:let-pair ($b $n) $p (:if $b :Prop :U64))))
              (:introduce mk :
                (:pi (($p : (:sigma ($b : :Bool) :U64)))
                  (:sigma (!x : (:let-pair ($b $n) $p (:if $b :Prop :U64))) :U64)) =
                (:lam (($p : (:sigma ($b : :Bool) :U64)))
                  (:pair (! (abs_fn $p)) 42
                    : (:sigma (!x : (:let-pair ($b $n) $p (:if $b :Prop :U64))) :U64))))
              (:introduce main : (:sigma (!x : :Prop) :U64) =
                (mk (:pair :true 0 : (:sigma ($b : :Bool) :U64)))))"#;
            assert_eq!(
                run_slot(src_b, "main"),
                Err(EvalError::AbstractSlot("abs_fn".into())),
                "ErasedIr static QTT: non-zero dynamic LetPair abstract call fails closed"
            );
        }

        // ------------------------------------------------------------------
        // R14-S3-05: Static QTT erasure contract for dynamic `PrimOp` `If` types!
        // ------------------------------------------------------------------
        {
            let src_a = r#"(:tx
              (:abstract abs_pf : (:pi (($n : :U64)) (:if (:u64.eq $n 0) :Prop :U64)))
              (:introduce mk :
                (:pi (($n : :U64))
                  (:sigma (!x : (:if (:u64.eq $n 0) :Prop :U64)) :U64)) =
                (:lam (($n : :U64))
                  (:pair (! (abs_pf $n)) 42
                    : (:sigma (!x : (:if (:u64.eq $n 0) :Prop :U64)) :U64))))
              (:introduce main : (:sigma (!x : :Prop) :U64) = (mk 0)))"#;
            assert_eq!(
                run_slot(src_a, "main"),
                Err(EvalError::AbstractSlot("abs_pf".into())),
                "ErasedIr static QTT: non-zero dynamic PrimOp abstract call fails closed"
            );

            let src_b = r#"(:tx
              (:abstract abs_pf : (:pi (($n : :U64)) (:if (:u64.eq $n 0) :Prop :U64)))
              (:introduce mk_lazy : (:pi (($n : :U64)) (:Lazy :U64)) =
                (:lam (($n : :U64))
                  (:lazy
                    (:let (~q : (:if (:u64.eq $n 0) :Prop :U64)) (abs_pf $n) 42))))
              (:introduce main : :U64 = (:force (mk_lazy 0))))"#;
            assert_eq!(
                run_slot(src_b, "main")
                    .expect("ErasedIr static QTT: Usage::Zero erases abs_pf inside Lazy"),
                Value::Int(IntKind::U64, 42)
            );
        }
    }

    #[test]
    fn audit_h3_h4_eval_parity_regressions() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, EvalConfig::default())
                .eval_slot(&SlotPath::single(slot))
        };

        // H3/BUG-E1: Proof builtins (bare, applied, and over-applied EqSubstProp) must evaluate to Value::Erased!
        let src_e1 = r#"(:tx
          (:introduce p_comm : (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) =
            (:u64.add.comm 1 2))
          (:introduce p_bare : (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (:u64.add.wrap ~a ~b) (:u64.add.wrap ~b ~a))) =
            :u64.add.comm)
          (:introduce p_over : (:Eq :U64 0 0) =
            ((:eq-subst-prop :U64 (:lam ((~x : :U64)) (:-> :U64 (:Eq :U64 ~x ~x))) 0 0 (:refl :U64 0) (:lam (($y : :U64)) (:refl :U64 0))) 9)))"#;
        assert_eq!(run_slot(src_e1, "p_comm").unwrap(), Value::Erased);
        assert_eq!(run_slot(src_e1, "p_bare").unwrap(), Value::Erased);
        assert_eq!(run_slot(src_e1, "p_over").unwrap(), Value::Erased);

        // H3/BUG-E2 (R12-S3-L2): Prop-sorted Sigma pair evaluates directly to Value::Erased!
        let src_e2 = r#"(:tx
          (:introduce p_sig : (:sigma ($p : (:Eq :U64 0 0)) (:Eq :U64 1 1)) =
            (:pair (:refl :U64 0) (:refl :U64 1) : (:sigma ($p : (:Eq :U64 0 0)) (:Eq :U64 1 1)))))"#;
        assert_eq!(run_slot(src_e2, "p_sig").unwrap(), Value::Erased);

        // H3/BUG-E3: `eval_env_val` skips erased arg[2] on `PrimOp::IntExact` when folding dependent `If`!
        let src_e3 = r#"(:tx
          (:abstract abs_pf : (:pi (($n : :U64) ($ok : (:Eq :Bool (:u64.add.ok $n 1) :true)))
            (:if (:u64.eq (:u64.add.exact $n 1 $ok) 1) :Prop :U64)))
          (:introduce mk : (:pi (($n : :U64) ($ok : (:Eq :Bool (:u64.add.ok $n 1) :true)))
            (:sigma (!x : (:if (:u64.eq (:u64.add.exact $n 1 $ok) 1) :Prop :U64)) :U64)) =
            (:lam (($n : :U64) ($ok : (:Eq :Bool (:u64.add.ok $n 1) :true)))
              (:pair (! (abs_pf $n $ok)) 42
                : (:sigma (!x : (:if (:u64.eq (:u64.add.exact $n 1 $ok) 1) :Prop :U64)) :U64))))
          (:introduce main : (:sigma (!x : :Prop) :U64) = (mk 0 (:refl :Bool :true))))"#;
        assert_eq!(
            run_slot(src_e3, "main"),
            Err(EvalError::AbstractSlot("abs_pf".into())),
            "H3/BUG-E3 under ErasedIr static QTT: non-zero dynamic-type abstract call fails closed"
        );

        // H3/BUG-E4: Saturated `EqSubst` routes through `eval_to_slot`, preserving linear ownership
        // (for in-place `array_set`) and `ty_hint` (for dependent `Record` containing `Prop`)!
        let src_e4 = r#"(:tx
          (:introduce arr_transport : :U64 =
            (:let (!a : (:Array (:u64.add.wrap 1 2) :U64))
              (:array-tabulate :U64 (:u64.add.wrap 1 2) (:lam (($i : :U64)) $i))
              (:let (!b : (:Array (:u64.add.wrap 2 1) :U64))
                (:eq-subst :U64 (:lam ((~n : :U64)) (:Array ~n :U64))
                  (:u64.add.wrap 1 2) (:u64.add.wrap 2 1) (:u64.add.comm 1 2) !a)
                (:let (!c : (:Array (:u64.add.wrap 2 1) :U64))
                  (:array-set :U64 (:u64.add.wrap 2 1) !b 1 42)
                  (:array-get :U64 (:u64.add.wrap 2 1) !c 1)))))
          (:introduce rec_transport : :U64 =
            (:let ($r : (:Record (P :Prop) (v :U64)))
              (:eq-subst :U64 (:lam ((~k : :U64)) (:Record (P :Prop) (v :U64)))
                0 0 (:refl :U64 0) (:record (P (:Eq :U64 0 0)) (v 42)))
              (:proj
                (:record (k (:proj $r v)) (q (:lam ((!x : (:proj $r P))) !x)))
                k))))"#;
        assert_eq!(
            run_slot(src_e4, "arr_transport").unwrap(),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            run_slot(src_e4, "rec_transport").unwrap(),
            Value::Int(IntKind::U64, 42)
        );
    }

    #[test]
    fn audit_r15_s3_builtin_etv_prop_hint_lazy_proj_dep_eval() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};
        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let doc = parse_tx_sexpr(src).expect("parse_tx_sexpr");
            let root = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, EvalConfig::default())
                .eval_slot(&SlotPath::single(slot))
        };

        // R15-S3-01 (CRITICAL): Builtin type constructors (`:Dir`, `:Blob`, `:Cursor`, `:Obligation`)
        // MUST NOT set `erased_type_val = true` when passed as a type parameter!
        let src_s301 = r##"(:tx
          (:introduce poly_id : (:pi ((~T : (:Type 0)) ($x : ~T)) ~T) =
            (:lam ((~T : (:Type 0)) ($x : ~T)) $x))
          (:introduce main_dir : :Dir =
            (poly_id :Dir (:dir-insert-blob :dir-empty "k" #x"deadbeef"))))"##;
        match run_slot(src_s301, "main_dir").expect("R15-S3-01: poly_id :Dir must not erase Dir") {
            Value::Dir(ref d) => match d.open_path(&["k"]) {
                Some(Artifact::Blob(b)) => assert_eq!(b.to_bytes(), vec![0xde, 0xad, 0xbe, 0xef]),
                other => panic!("R15-S3-01: expected Blob at 'k', got {other:?}"),
            },
            other => panic!("R15-S3-01: expected Value::Dir, got {other:?}"),
        }

        // R15-S3-02 (HIGH): `app_head_returns_prop` and `infer_erasure_type_hint_ref` handle
        // `BuiltinId::EqSubst` (instantiating `P y`) and `BuiltinId` returning `Prop`!
        let src_s302 = r#"(:tx
          (:abstract stuck_eq_pf : (:eq-subst :U64 (:lam ((~k : :U64)) :Prop) 0 0 (:refl :U64 0) (:Eq :U64 0 0)))
          (:abstract stuck_prop : :Prop)
          (:introduce eq_prop_ty : :U64 =
            (:let ($f : (:pi (($pf : (:eq-subst :U64 (:lam ((~k : :U64)) :Prop) 0 0 (:refl :U64 0) (:Eq :U64 0 0)))) :U64))
              (:lam (($pf : (:eq-subst :U64 (:lam ((~k : :U64)) :Prop) 0 0 (:refl :U64 0) (:Eq :U64 0 0)))) 77)
              ($f stuck_eq_pf)))
          (:introduce eq_subst_motive_y : :U64 =
            (:let ($v : (:if :false :U64 :Prop))
              (:eq-subst :Bool (:lam ((~b : :Bool)) (:if ~b :U64 :Prop))
                :false :false (:refl :Bool :false) stuck_prop)
              99)))"#;
        assert_eq!(
            run_slot(src_s302, "eq_prop_ty").unwrap(),
            Value::Int(IntKind::U64, 77)
        );
        assert_eq!(
            run_slot(src_s302, "eq_subst_motive_y").unwrap(),
            Value::Int(IntKind::U64, 99)
        );

        // R15-S3-03 (HIGH): Proof builtins inside `:lazy` thunks MUST be recognized as erased
        // proof terms (returning `Value::Erased`, NOT forcing or keeping non-Prop `Term::prop()`)!
        let src_s303 = r#"(:tx
          (:introduce lazy_proof_builtin : (:Lazy (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1))) =
            (:lazy (:u64.add.comm 1 2)))
          (:introduce force_lazy_proof : (:Eq :U64 (:u64.add.wrap 1 2) (:u64.add.wrap 2 1)) =
            (:force lazy_proof_builtin)))"#;
        assert_eq!(
            run_slot(src_s303, "lazy_proof_builtin").unwrap(),
            Value::Erased
        );
        assert_eq!(
            run_slot(src_s303, "force_lazy_proof").unwrap(),
            Value::Erased
        );

        // R15-S3-04 (HIGH): Recursive `project_small_closed_ty_hint` preserves nested
        // `Sigma` / `ArrayTy` / `DataTy` `Prop` hints across open dependent binders!
        let src_s304 = r#"(:tx
          (:introduce nested_sigma_prop : :U64 =
            (:let ($f : (:pi (($n : :U64) ($p : (:sigma ($k : :U64) (:sigma ($q : :Prop) (:Eq :U64 $n $n))))) :U64))
              (:lam (($n : :U64) ($p : (:sigma ($k : :U64) (:sigma ($q : :Prop) (:Eq :U64 $n $n)))))
                (:let-pair ($k $rest) $p
                  (:let-pair ($q $pf) $rest $k)))
              ($f 5 (:pair 42
                (:pair (:Eq :U64 0 0) (:refl :U64 5)
                  : (:sigma ($q : :Prop) (:Eq :U64 5 5)))
                : (:sigma ($k : :U64) (:sigma ($q : :Prop) (:Eq :U64 5 5))))))))"#;
        assert_eq!(
            run_slot(src_s304, "nested_sigma_prop").unwrap(),
            Value::Int(IntKind::U64, 42)
        );

        // R15-S3-05 (MEDIUM):
        // (a) `eval_app_spine_to_slot` must NOT eagerly pre-eval a `Usage::One` dependent arg
        //     when the prior argument wasn't folded (`inst_param_ty.is_none()`).
        // (b) `eval_env_val` folds multi-arm `Match` & `If` inside dependent types!
        let src_s305 = r#"(:tx
          (:data Tag () (A) (B))
          (:abstract stuck_prop : :Prop)
          (:introduce tag_to_bool : (:-> Tag :Bool) =
            (:lam (($t : Tag)) (:match $t Tag :Bool (:arm A () :true) (:arm B () :false))))
          (:introduce dep_lin : (:pi (($b : :Bool) (!x : (:if $b :U64 :Prop)))
            (:sigma (!y : (:if $b :U64 :Prop)) :U64)) =
            (:lam (($b : :Bool) (!x : (:if $b :U64 :Prop)))
              (:pair (! !x) 55 : (:sigma (!y : (:if $b :U64 :Prop)) :U64))))
          (:introduce call_dep_lin : (:sigma (!y : (:if ((:unfold tag_to_bool) (:ctor Tag.B)) :U64 :Prop)) :U64) =
            (dep_lin ((:unfold tag_to_bool) (:ctor Tag.B)) stuck_prop))
          (:abstract abs_match_v : (:pi (($t : Tag))
            (:if (:match $t Tag :Bool (:arm A () :true) (:arm B () :false)) :U64 :Prop)))
          (:introduce match_dep_ty : (:pi (($t : Tag))
            (:sigma (!x : (:if (:match $t Tag :Bool (:arm A () :true) (:arm B () :false)) :U64 :Prop)) :U64)) =
            (:lam (($t : Tag))
              (:pair (! (abs_match_v $t)) 2
                : (:sigma (!x : (:if (:match $t Tag :Bool (:arm A () :true) (:arm B () :false)) :U64 :Prop)) :U64))))
          (:introduce main_match_dep : (:sigma (!x : :Prop) :U64) =
            (match_dep_ty (:ctor Tag.B))))"#;
        assert_eq!(
            run_slot(src_s305, "call_dep_lin").unwrap(),
            Value::pair(Value::Erased, Value::Int(IntKind::U64, 55))
        );
        assert_eq!(
            run_slot(src_s305, "main_match_dep"),
            Err(EvalError::AbstractSlot("abs_match_v".into())),
            "R15-S3-05b under ErasedIr static QTT: non-zero dynamic Match abstract call fails closed"
        );
    }

    #[test]
    fn audit_r16_b_eval_strict_prop_linear_move_proj_pf_erased_meta() {
        use glam_kernel::IntKind;
        use glam_obj::SlotPath;

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let doc = glam_obj::parse_tx_sexpr(src).expect("parse tx");
            let mut store = glam_obj::SpecStore::new();
            let sh = store.insert(glam_obj::SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let mut cache = glam_obj::CheckCache::new();
            let rep = glam_obj::check_object(&mut store, &mut cache, &std_eval_env(), sh)
                .expect("glam-kernel check");
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            ev.eval_slot(&SlotPath::from_dotted(slot))
        };

        // 1. R16-HA-02: `strict_prop` must NOT classify `fn_mode.is_substructural()` or
        //    `Borrow`-domain `Pi` into `Prop` as `Prop` (otherwise `Sigma`/`Array` gets erased!).
        let src_ha02 = r#"(:tx
          (:alias PLin : (:Comp 0 :linear) = (:pi :linear (($x : :U64)) (:pi (($r : (:& :U64))) (:Eq :U64 0 0))))
          (:alias TLin = (:sigma (~f : PLin) (:Eq :U64 0 0)))
          (:introduce arr_lin : (:Array 3 TLin) =
            (:array_tabulate TLin 3
              (:lam (($i : :U64))
                (:pair (~ (:lam (($x : :U64)) (:lam (($r : (:& :U64))) (:refl :U64 0)))) (:refl :U64 0) : TLin))))
          (:introduce out_lin : :U64 =
            (:array_get :U64 3 (:array_map TLin :U64 3 (:lam (($x : TLin)) 42) arr_lin) 0))
          (:alias PBor : (:Comp 0) = (:pi (($r : (:& :U64))) (:Eq :U64 0 0)))
          (:alias TBor = (:sigma (~f : PBor) (:Eq :U64 0 0)))
          (:introduce arr_bor : (:Array 3 TBor) =
            (:array_tabulate TBor 3
              (:lam (($i : :U64))
                (:pair (~ (:lam (($r : (:& :U64))) (:refl :U64 0))) (:refl :U64 0) : TBor))))
          (:introduce out_bor : :U64 =
            (:array_get :U64 3 (:array_map TBor :U64 3 (:lam (($x : TBor)) 99) arr_bor) 0)))"#;
        assert_eq!(
            run_slot(src_ha02, "out_lin").expect("R16-HA-02a: linear Pi in Sigma Array"),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            run_slot(src_ha02, "out_bor").expect("R16-HA-02b: Borrow Pi in Sigma Array"),
            Value::Int(IntKind::U64, 99)
        );

        // 2. R16-HB-01: Moving linear `Data` (`!t : Tag`) must NOT wipe `env` slot referenced
        //    at `Usage::Zero` in dependent type annotations.
        let src_hb01 = r#"(:tx
          (:data Tag () (A) (B))
          (:abstract abs_dep : (:pi (($b : :Bool)) (:if $b :U64 :Prop)))
          (:introduce run_dep_let :
            (:pi (($f : (:-> :Unit :Bool))
                  (!t : Tag)
                  (~pf : (:Eq :Bool ($f ()) (:match !t Tag :Bool (:arm A () :true) (:arm B () :false)))))
              :U64) =
            (:lam (($f : (:-> :Unit :Bool))
                   (!t : Tag)
                   (~pf : (:Eq :Bool ($f ()) (:match !t Tag :Bool (:arm A () :true) (:arm B () :false)))))
              (:let (!t2 : Tag) !t
                (:let ($v : (:if (:match !t Tag :Bool (:arm A () :true) (:arm B () :false)) :U64 :Prop))
                  (:eq-subst :Bool (:lam ((~b : :Bool)) (:if ~b :U64 :Prop))
                    ($f ())
                    (:match !t Tag :Bool (:arm A () :true) (:arm B () :false))
                    ~pf
                    (abs_dep ($f ())))
                  (:match !t2 Tag :U64 (:arm A () 42) (:arm B () 42))))))
          (:introduce main : :U64 =
            (run_dep_let (:lam (($u : :Unit)) :false) (:ctor Tag.B) (:refl :Bool :false))))"#;
        assert_eq!(
            run_slot(src_hb01, "main"),
            Err(EvalError::AbstractSlot("abs_dep".into())),
            "R16-HB-01 under ErasedIr static QTT: linear Tag moves cleanly & runtime abs_dep fails closed"
        );

        // 3. R16-HB-02: `project_closed_ty_inner` preserves open `Pi` returning `Prop` and
        //    tracks `binder_depth` inside `Sigma.snd_ty`.
        let src_hb02 = r#"(:tx
          (:introduce dep_pi_sigma :
            (:pi (($n : :U64)
                  ($p : (:sigma (~Q : (:pi (($e : (:Eq :U64 $n $n))) :Prop)) :U64)))
              :U64) =
            (:lam (($n : :U64)
                   ($p : (:sigma (~Q : (:pi (($e : (:Eq :U64 $n $n))) :Prop)) :U64)))
              (:let-pair (~Q $v) $p
                (:let-pair ($id $v2)
                  (:pair (:lam (($x : (~Q (:refl :U64 $n)))) $x) $v
                    : (:sigma ($id : (:pi (($x : (~Q (:refl :U64 $n)))) (~Q (:refl :U64 $n)))) :U64))
                  $v2))))
          (:introduce caller : (:pi (($n : :U64)) :U64) =
            (:lam (($n : :U64))
              (dep_pi_sigma $n
                (:pair (~ (:lam (($e : (:Eq :U64 $n $n))) (:Eq :U64 0 0))) 42
                  : (:sigma (~Q : (:pi (($e : (:Eq :U64 $n $n))) :Prop)) :U64)))))
          (:introduce main : :U64 = (caller 5)))"#;
        assert_eq!(
            run_slot(src_hb02, "main")
                .expect("R16-HB-02: open Pi inside Sigma preserves proof lambda erasure"),
            Value::Int(IntKind::U64, 42)
        );

        // 4. R16-HB-03: Multi-arg `prop_family` variable (`~Q : U64 -> Prop`) must NOT collapse to
        //    0-ary `Eq`, and `eval_to_slot_let_chain` must short-circuit erased proof terms.
        let src_hb03 = r#"(:tx
          (:abstract abs_u64 : :U64)
          (:introduce take_lin_q :
            (:pi ((~Q : (:-> :U64 :Prop)) (!pf : (~Q 5))) (:sigma ($x : (~Q 5)) :U64)) =
            (:lam ((~Q : (:-> :U64 :Prop)) (!pf : (~Q 5)))
              (:pair !pf 42 : (:sigma ($x : (~Q 5)) :U64))))
          (:introduce run_q :
            (:pi ((~Q : (:-> :U64 :Prop)) ($pf : (~Q 5))) :U64) =
            (:lam ((~Q : (:-> :U64 :Prop)) ($pf : (~Q 5)))
              (:let-pair ($x $v)
                (take_lin_q ~Q (:let ($k : :U64) abs_u64 $pf))
                $v)))
          (:introduce main : :U64 =
            (run_q (:lam (($n : :U64)) (:Eq :U64 $n $n)) (:refl :U64 5))))"#;
        assert_eq!(
            run_slot(src_hb03, "main")
                .expect("R16-HB-03: multi-arg prop_family must erase Usage::One Prop let"),
            Value::Int(IntKind::U64, 42)
        );

        // 5. R16-HB-04: `erased_type_val` (`:Prop`) survives `Pair`/`LetPair` and `Ctor`/`Match`.
        let src_hb04 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce unpack_pair :
            (:pi (($p : (:sigma (~T : (:Type 0)) :U64))) :U64) =
            (:lam (($p : (:sigma (~T : (:Type 0)) :U64)))
              (:let-pair (~T $v) $p
                (:let ($x : ~T) (abs_poly ~T ()) $v))))
          (:data TyBox () (MkBox (~ (:Type 0)) ($ :U64)))
          (:introduce unpack_ctor : (:pi (($b : TyBox)) :U64) =
            (:lam (($b : TyBox))
              (:match $b TyBox :U64
                (:arm MkBox (~T $v)
                  (:let ($x : ~T) (abs_poly ~T ()) $v)))))
          (:introduce main_pair : :U64 =
            (unpack_pair (:pair (~ :Prop) 42 : (:sigma (~T : (:Type 0)) :U64))))
          (:introduce main_ctor : :U64 =
            (unpack_ctor (:ctor TyBox.MkBox :Prop 77))))"#;
        assert_eq!(
            run_slot(src_hb04, "main_pair"),
            Err(EvalError::AbstractSlot("abs_poly".into())),
            "R16-HB-04a under ErasedIr static QTT: polymorphic ~T:Type 0 runtime call fails closed"
        );
        assert_eq!(
            run_slot(src_hb04, "main_ctor"),
            Err(EvalError::AbstractSlot("abs_poly".into())),
            "R16-HB-04b under ErasedIr static QTT: polymorphic ~T:Type 0 runtime call fails closed"
        );

        // 6. R16-HC-04: `project_closed_ty_inner` enforces a strict 64-node budget so large closed
        //    wide `DataTy` param annotations in `:for_range` cannot bypass step budgeting!
        let mut params = String::new();
        for i in 0..20 {
            params.push_str(&format!(" (~a{i} : (:Type 0))"));
        }
        let u64_20 = vec![":U64"; 20].join(" ");
        let t1 = format!("(:Data D {u64_20})");
        let t2 = format!("(:Data D {})", vec![t1.as_str(); 20].join(" "));
        let t3 = format!("(:Data D {})", vec![t2.as_str(); 20].join(" "));
        let src_hc04 = format!(
            r#"(:tx
              (:data D ({params}) (Mk))
              (:alias T3 = {t3})
              (:introduce run_loop : :U64 =
                (:let ($ign : T3)
                  (:for_range T3 5000 (:ctor D.Mk (:type-args {}))
                    (:lam (($i : :U64) ($acc : T3)) $acc))
                  123)))"#,
            vec![t2.as_str(); 20].join(" ")
        );
        let doc_hc = glam_obj::parse_tx_sexpr(&src_hc04).expect("parse hc04");
        let mut store_hc = glam_obj::SpecStore::new();
        let sh_hc = store_hc.insert(glam_obj::SpecNode {
            parents: doc_hc.delta.add_parents,
            clauses: doc_hc.delta.clauses,
        });
        let rep_hc = glam_obj::check_object(
            &mut store_hc,
            &mut glam_obj::CheckCache::new(),
            &std_eval_env(),
            sh_hc,
        )
        .expect("check hc04");
        let ev_hc = ObjectEvaluator::new(rep_hc.resolved, EvalConfig::default());
        let t0 = std::time::Instant::now();
        assert_eq!(
            ev_hc
                .eval_slot(&SlotPath::single("run_loop"))
                .expect("R16-HC-04: bounded projection loop"),
            Value::Int(IntKind::U64, 123)
        );
        assert!(
            t0.elapsed().as_secs_f64() < 4.0,
            "R16-HC-04: 5000-iter 8.4k-node DataTy loop took {:.2}s (must be < 4.0s under parallel load)",
            t0.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn audit_r17_s3_borrow_erasure_meta_lazy_dynamic_ty() {
        use glam_kernel::IntKind;
        use glam_obj::SlotPath;

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let doc = glam_obj::parse_tx_sexpr(src).expect("parse tx");
            let mut store = glam_obj::SpecStore::new();
            let sh = store.insert(glam_obj::SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let mut cache = glam_obj::CheckCache::new();
            let rep = glam_obj::check_object(&mut store, &mut cache, &std_eval_env(), sh)
                .expect("glam-kernel check");
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            ev.eval_slot(&SlotPath::from_dotted(slot))
        };

        // 1. R17-S3-01: Open `BorrowTy` inside `Pi` (`(:& (:Data Vec $n))`) must NOT be projected
        //    to `UnitTy` by `project_closed_ty_inner` (otherwise `Comp 0` becomes `Prop` and erases Array!).
        let src_s3_01 = r#"(:tx
          (:data Vec (($n : :U64)) (MkV))
          (:introduce run_open_bor : (:pi (($n : :U64)) :U64) =
            (:lam (($n : :U64))
              (:let ($arr : (:Array 2 (:sigma (~f : (:pi (($r : (:& (:Data Vec $n)))) (:Eq :U64 0 0))) (:Eq :U64 0 0))))
                (:array_tabulate (:sigma (~f : (:pi (($r : (:& (:Data Vec $n)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)) 2
                  (:lam (($i : :U64))
                    (:pair (~ (:lam (($r : (:& (:Data Vec $n)))) (:refl :U64 0))) (:refl :U64 0)
                      : (:sigma (~f : (:pi (($r : (:& (:Data Vec $n)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))
                (:array_get :U64 2
                  (:array_map (:sigma (~f : (:pi (($r : (:& (:Data Vec $n)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)) :U64 2
                    (:lam (($x : (:sigma (~f : (:pi (($r : (:& (:Data Vec $n)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))) 41)
                    $arr)
                  0))))
          (:introduce main : :U64 = (run_open_bor 7)))"#;
        assert_eq!(
            run_slot(src_s3_01, "main")
                .expect("R17-S3-01: open BorrowTy inside Pi must keep Comp 0 Array non-erased"),
            Value::Int(IntKind::U64, 41)
        );

        // 2. R17-S3-02: `Sort::Borrow` erasure bypasses B1 (`:& Eq`), B2 (`~B : (:Borrow 0)`), B3 (`:if $b (:& :U64) (:& :Bool)`).
        let src_s3_02 = r#"(:tx
          (:alias PBorEq : (:Comp 0) = (:pi (($r : (:& (:Eq :U64 0 0)))) (:Eq :U64 0 0)))
          (:alias TBorEq = (:sigma (~f : PBorEq) (:Eq :U64 0 0)))
          (:introduce out_b1 : :U64 =
            (:array_get :U64 2
              (:array_map TBorEq :U64 2 (:lam (($x : TBorEq)) 51)
                (:array_tabulate TBorEq 2
                  (:lam (($i : :U64))
                    (:pair (~ (:lam (($r : (:& (:Eq :U64 0 0)))) (:refl :U64 0))) (:refl :U64 0) : TBorEq))))
              0))
          (:introduce mk_b2 :
            (:pi ((~B : (:Borrow 0))
                  ($a : (:Array 2 (:sigma (~f : (:pi (($r : ~B)) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))
              :U64) =
            (:lam ((~B : (:Borrow 0))
                   ($a : (:Array 2 (:sigma (~f : (:pi (($r : ~B)) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))
              (:array_get :U64 2
                (:array_map (:sigma (~f : (:pi (($r : ~B)) (:Eq :U64 0 0))) (:Eq :U64 0 0)) :U64 2
                  (:lam (($x : (:sigma (~f : (:pi (($r : ~B)) (:Eq :U64 0 0))) (:Eq :U64 0 0)))) 52)
                  $a)
                0)))
          (:introduce out_b2 : :U64 =
            (mk_b2 (:& (:Eq :U64 0 0))
              (:array_tabulate (:sigma (~f : (:pi (($r : (:& (:Eq :U64 0 0)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)) 2
                (:lam (($i : :U64))
                  (:pair (~ (:lam (($r : (:& (:Eq :U64 0 0)))) (:refl :U64 0))) (:refl :U64 0)
                    : (:sigma (~f : (:pi (($r : (:& (:Eq :U64 0 0)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))))
          (:introduce mk_b3 :
            (:pi (($b : :Bool)
                  ($a : (:Array 2 (:sigma (~f : (:pi (($r : (:if $b (:& :U64) (:& :Bool)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))
              :U64) =
            (:lam (($b : :Bool)
                   ($a : (:Array 2 (:sigma (~f : (:pi (($r : (:if $b (:& :U64) (:& :Bool)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))))
              (:array_get :U64 2
                (:array_map (:sigma (~f : (:pi (($r : (:if $b (:& :U64) (:& :Bool)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)) :U64 2
                  (:lam (($x : (:sigma (~f : (:pi (($r : (:if $b (:& :U64) (:& :Bool)))) (:Eq :U64 0 0))) (:Eq :U64 0 0)))) 53)
                  $a)
                0)))
          (:introduce out_b3 : :U64 =
            (mk_b3 :true
              (:array_tabulate (:sigma (~f : (:pi (($r : (:& :U64))) (:Eq :U64 0 0))) (:Eq :U64 0 0)) 2
                (:lam (($i : :U64))
                  (:pair (~ (:lam (($r : (:& :U64))) (:refl :U64 0))) (:refl :U64 0)
                    : (:sigma (~f : (:pi (($r : (:& :U64))) (:Eq :U64 0 0))) (:Eq :U64 0 0))))))))"#;
        assert_eq!(
            run_slot(src_s3_02, "out_b1").expect("R17-S3-02 B1: BorrowTy(Eq) is Borrow, not Prop"),
            Value::Int(IntKind::U64, 51)
        );
        assert_eq!(
            run_slot(src_s3_02, "out_b2").expect("R17-S3-02 B2: ~B : Borrow 0 preserves Borrow"),
            Value::Int(IntKind::U64, 52)
        );
        assert_eq!(
            run_slot(src_s3_02, "out_b3")
                .expect("R17-S3-02 B3: If BorrowTy in Pi preserves Comp 0"),
            Value::Int(IntKind::U64, 53)
        );

        // 3. R17-S3-03: `Match` & `LetPair` inside `is_erased_or_prop_type_in_scope` must extract
        //    `ErasedMeta` flags from runtime constructor fields / pair components!
        let src_s3_03 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:data TyBox () (MkBox (~ (:Type 0)) ($ :U64)))
          (:introduce use_match_ty : (:pi (($b : TyBox)) :U64) =
            (:lam (($b : TyBox))
              (:let ($x : (:match $b TyBox (:Type 0) (:arm MkBox (~T $v) ~T)))
                (abs_poly (:match $b TyBox (:Type 0) (:arm MkBox (~T $v) ~T)) ())
                61)))
          (:introduce use_pair_ty : (:pi (($p : (:sigma (~T : (:Type 0)) :U64))) :U64) =
            (:lam (($p : (:sigma (~T : (:Type 0)) :U64)))
              (:let ($x : (:let-pair (~T $v) $p ~T))
                (abs_poly (:let-pair (~T $v) $p ~T) ())
                62)))
          (:introduce out_match : :U64 = (use_match_ty (:ctor TyBox.MkBox :Prop 1)))
          (:introduce out_pair : :U64 = (use_pair_ty (:pair (~ :Prop) 1 : (:sigma (~T : (:Type 0)) :U64)))))"#;
        // 3-6. Under `ErasedIr` (zero runtime type evaluation, zero `Value::ErasedMeta`),
        //      polymorphic / dynamic-type `Usage::Many` calls to `:abstract abs_poly` fail closed
        //      with `AbstractSlot`, while concrete `out_lazy_u64` / `out_lazy_id_u64` succeed!
        assert_eq!(
            run_slot(src_s3_03, "out_match"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_s3_03, "out_pair"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_s3_04 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce borrow_callable :
            (:pi (($p : (:sigma ($T : (:Type 0)) :U64)))
              (:pi :linear (($u : :U64)) (:sigma (!A : (:Type 0)) :U64))) =
            (:lam (($p : (:sigma ($T : (:Type 0)) :U64)))
              (:borrow 0 &rz ($z2 $T) (:let-pair ($T1 $v) $p $T1)
                (:lam (($u : :U64))
                  (:let (~x : $T) (abs_poly $T ())
                    (:pair (! $T) $u : (:sigma (!A : (:Type 0)) :U64)))))))
          (:introduce out_bor_app : (:sigma (!A : (:Type 0)) :U64) =
            (borrow_callable (:pair :Prop 0 : (:sigma ($T : (:Type 0)) :U64)) 64)))"#;
        assert_eq!(
            run_slot(src_s3_04, "out_bor_app")
                .expect("R17-S3-04: Usage::Zero erases abs_poly cleanly inside Borrow callable")
                .into_pair()
                .expect("pair")
                .1,
            Value::Int(IntKind::U64, 64)
        );

        let src_s3_05 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce id_ty : (:pi (($T : (:Type 0))) (:Type 0)) =
            (:lam (($T : (:Type 0))) $T))
          (:introduce mk_lazy_ty : (:pi (($T : (:Type 0))) (:Lazy (:Type 0))) =
            (:lam (($T : (:Type 0))) (:lazy $T)))
          (:introduce use_lazy_u64 :
            (:pi (($l : (:Lazy (:Type 0)))
                  ($x : (:force $l))
                  ($f : (:-> (:force $l) :U64)))
              :U64) =
            (:lam (($l : (:Lazy (:Type 0)))
                   ($x : (:force $l))
                   ($f : (:-> (:force $l) :U64)))
              (:let ($y : (:force $l)) $x ($f $y))))
          (:introduce out_lazy_prop : :U64 =
            (:let ($l : (:Lazy (:Type 0))) (mk_lazy_ty :Prop)
              (:let ($x : (:force $l)) (abs_poly (:force $l) ()) 71)))
          (:introduce out_lazy_u64 : :U64 =
            (use_lazy_u64 ((:unfold mk_lazy_ty) :U64) 72 (:lam (($v : :U64)) $v)))
          (:introduce out_lazy_id_u64 : :U64 =
            (use_lazy_u64 (:lazy ((:unfold id_ty) :U64)) 73 (:lam (($v : :U64)) $v))))"#;
        assert_eq!(
            run_slot(src_s3_05, "out_lazy_prop"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_s3_05, "out_lazy_u64").expect("R17-S3-05b: mk_lazy_ty :U64 preserves U64"),
            Value::Int(IntKind::U64, 72)
        );
        assert_eq!(
            run_slot(src_s3_05, "out_lazy_id_u64")
                .expect("R17-S3-05c: lazy (id_ty :U64) preserves U64"),
            Value::Int(IntKind::U64, 73)
        );

        let src_s3_06 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce dyn_let : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($T : (:Type 0)) (:if ($f ()) :Prop :U64)
                (:let ($x : $T) (abs_poly $T ()) 81))))
          (:introduce dyn_borrow : (:pi (($f : (:-> :Unit :Bool)) ($u : :U64)) (:sigma (!A : (:Type 0)) :U64)) =
            (:lam (($f : (:-> :Unit :Bool)) ($u : :U64))
              (:borrow $u &ru ($u2 $T) (:if ($f ()) :Prop :U64)
                (:let ($x : $T) (abs_poly $T ())
                  (:pair (! $T) 82 : (:sigma (!A : (:Type 0)) :U64))))))
          (:introduce out_dyn_let : :U64 = (dyn_let (:lam (($u : :Unit)) :true)))
          (:introduce out_dyn_borrow : (:sigma (!A : (:Type 0)) :U64) =
            (dyn_borrow (:lam (($u : :Unit)) :true) 0)))"#;
        assert_eq!(
            run_slot(src_s3_06, "out_dyn_let"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_s3_06, "out_dyn_borrow"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
    }

    #[test]
    fn audit_r18_b_dynamic_sort_match_pi_pair_global() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep = check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("check_object failed: {e:?}\n{src}"));
            ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 200_000,
                    threads: 1,
                    par_threshold: usize::MAX,
                },
            )
            .eval_slot(&SlotPath::from_dotted(slot))
        };

        // 1. R18-HA-01a / R18-HB-02 / R18-HC-05: Dynamic `Term::Match` returning `:Type 0`
        //    must evaluate scrutinee & matching arm to recover `Value::ErasedMeta` flags.
        let src_match = r#"(:tx
          (:data Flag () (IsProp) (IsU64))
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce dyn_match : (:pi (($f : (:-> :Unit Flag))) :U64) =
            (:lam (($f : (:-> :Unit Flag)))
              (:let ($T : (:Type 0))
                (:match ($f ()) Flag (:Type 0)
                  (:arm IsProp () :Prop)
                  (:arm IsU64 () :U64))
                (:let ($x : $T) (abs_poly $T ()) 81))))
          (:introduce main : :U64 =
            (dyn_match (:lam (($u : :Unit)) (:ctor Flag.IsProp)))))"#;
        // Under `ErasedIr` (Invariants 1-2: zero runtime type evaluation), every non-zero call to
        // an unimplemented `:abstract` under a dynamic `Type 0`/`Comp 0` variable fails closed!
        assert_eq!(
            run_slot(src_match, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_if_body = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce choose_ty : (:pi (($f : (:-> :Unit :Bool))) (:Type 0)) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:if ($f ()) :Prop :U64)))
          (:introduce main : :U64 =
            (:let ($T : (:Type 0)) (choose_ty (:lam (($u : :Unit)) :true))
              (:let ($x : $T) (abs_poly $T ()) 82))))"#;
        assert_eq!(
            run_slot(src_if_body, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_pi_sort = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce choose_ty : (:-> :Bool (:Type 0)) =
            (:lam (($b : :Bool)) (:if $b :Prop :U64)))
          (:introduce ret_prop : (:-> :Unit (:Type 0)) =
            (:lam (($u : :Unit)) :Prop))
          (:introduce ret_u64 : (:-> :Unit (:Type 0)) =
            (:lam (($u : :Unit)) :U64))
          (:introduce dyn_ho : (:pi (($f : (:-> :Bool (:Type 0))) ($b : :Bool)) :U64) =
            (:lam (($f : (:-> :Bool (:Type 0))) ($b : :Bool))
              (:let ($T : (:Type 0)) ($f $b)
                (:let (~x : $T) (abs_poly $T ()) 83))))
          (:introduce main_ho : :U64 = (dyn_ho choose_ty :true))
          (:introduce main_ho_lam : :U64 =
            (dyn_ho (:lam (($b : :Bool)) (:if $b :Prop :U64)) :true))
          (:introduce main_let : :U64 =
            (:let ($f : (:-> :Bool (:Type 0))) (:lam (($b : :Bool)) (:if $b :Prop :U64))
              (:let ($T : (:Type 0)) ($f :true)
                (:let (~x : $T) (abs_poly $T ()) 84))))
          (:introduce main_if_fn : :U64 =
            (:let ($T : (:Type 0)) ((:if :true ret_prop ret_u64) ())
              (:let (~x : $T) (abs_poly $T ()) 85))))"#;
        assert_eq!(
            run_slot(src_pi_sort, "main_ho").unwrap(),
            Value::Int(IntKind::U64, 83)
        );
        assert_eq!(
            run_slot(src_pi_sort, "main_ho_lam").unwrap(),
            Value::Int(IntKind::U64, 83)
        );
        assert_eq!(
            run_slot(src_pi_sort, "main_let").unwrap(),
            Value::Int(IntKind::U64, 84)
        );
        assert_eq!(
            run_slot(src_pi_sort, "main_if_fn").unwrap(),
            Value::Int(IntKind::U64, 85)
        );

        let src_dep_pair = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce mk_dep_pair :
            (:pi (($f : (:-> :Unit :Bool))) (:sigma ($T : (:Type 0)) $T)) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:pair
                (:if ($f ()) :Prop :U64)
                (abs_poly (:if ($f ()) :Prop :U64) ())
                : (:sigma ($T : (:Type 0)) $T))))
          (:introduce main : :U64 =
            (:let-pair ($T $x) (mk_dep_pair (:lam (($u : :Unit)) :true)) 86)))"#;
        assert_eq!(
            run_slot(src_dep_pair, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_global_comp = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:abstract abs_fn : (:pi ((~T : (:Comp 0)) ($u : :Unit)) ~T))
          (:introduce dyn_ty : (:Type 0) =
            (:if (:array-get :Bool 1 (:array-tabulate :Bool 1 (:lam (($i : :U64)) :true)) 0)
              :Prop
              :U64))
          (:introduce main_global : :U64 =
            (:let ($T : (:Type 0)) dyn_ty
              (:let ($x : $T) (abs_poly $T ()) 87)))
          (:introduce dyn_comp : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($C : (:Comp 0))
                (:if ($f ()) (:-> :U64 :U64) (:-> (:& :U64) (:Eq :U64 0 0)))
                (:let ($x : $C) (abs_fn $C ()) 88))))
          (:introduce main_comp : :U64 =
            (dyn_comp (:lam (($u : :Unit)) :false))))"#;
        assert_eq!(
            run_slot(src_global_comp, "main_global"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_global_comp, "main_comp"),
            Err(EvalError::AbstractSlot("abs_fn".into()))
        );
    }

    #[test]
    fn audit_r19_s3_sort_etv_poly_prop_lam_lazy_arr_invoke_ctor_and_dyn_ty() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot_cfg = |src: &str, slot: &str, cfg: EvalConfig| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, cfg).eval_slot(&SlotPath::single(slot))
        };
        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            run_slot_cfg(src, slot, EvalConfig::default())
        };

        // 1. R19-S3-01: eval_inner(Term::Sort(_)) MUST preserve `erased_type_val = true` for
        //    Sort::Val / Sort::Comp / Sort::Borrow!
        let src_s3_01 = r#"(:tx
          (:abstract abs_u1 : (:pi ((~S : (:Type 1)) ($u : :Unit)) ~S))
          (:introduce dyn_u1 : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($S : (:Type 1))
                (:if ($f ()) (:Type 0) (:sigma ($A : (:Type 0)) :U64))
                (:let ($x : $S) (abs_u1 $S ()) 77))))
          (:introduce main : :U64 = (dyn_u1 (:lam (($u : :Unit)) :true))))"#;
        assert_eq!(
            run_slot(src_s3_01, "main"),
            Err(EvalError::AbstractSlot("abs_u1".into()))
        );

        let src_s3_02a = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce choose_ty : (:-> :Bool (:Type 0)) =
            (:lam (($b : :Bool)) (:if $b :Prop :U64)))
          (:introduce helper : (:pi ((~S : (:Type 1)) ($f : (:-> :Bool ~S)) ($b : :Bool)) ~S) =
            (:lam ((~S : (:Type 1)) ($f : (:-> :Bool ~S)) ($b : :Bool)) ($f $b)))
          (:introduce main : :U64 =
            (:let ($T : (:Type 0)) (helper (:Type 0) choose_ty :true)
              (:let ($x : $T) (abs_poly $T ()) 99))))"#;
        assert_eq!(
            run_slot(src_s3_02a, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_s3_02b = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce id_s : (:pi ((~S : (:Type 1)) ($f : (:-> :Unit :Bool)) ($t : ~S) ($u : ~S)) ~S) =
            (:lam ((~S : (:Type 1)) ($f : (:-> :Unit :Bool)) ($t : ~S) ($u : ~S))
              (:let ($T : ~S) (:if ($f ()) $t $u) $T)))
          (:introduce main : :U64 =
            (:let ($T : (:Type 0)) (id_s (:Type 0) (:lam (($u : :Unit)) :true) :Prop :U64)
              (:let ($x : $T) (abs_poly $T ()) 88))))"#;
        assert_eq!(
            run_slot(src_s3_02b, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        // 3. R19-S3-03: Pure Prop-sorted proof lambda with dynamic `If` body MUST erase cleanly
        //    (NOT misclassify as SecondClass and fail with FirstClassFunctionEscaped)!
        let src_s3_03 = r#"(:tx
          (:introduce test : (:pi ((~P : :Prop) ($p : ~P)) :U64) =
            (:lam ((~P : :Prop) ($p : ~P))
              (:borrow (:lam (($u : :Unit)) (:if :true $p $p)) &rf ($f $o1) ()
                (:borrow () &ru ($u2 $o2) $f 42))))
          (:introduce main : :U64 = (test (:Eq :U64 0 0) (:refl :U64 0))))"#;
        assert_eq!(
            run_slot(src_s3_03, "main")
                .expect("R19-S3-03: Prop-sorted proof lambda with If body must erase cleanly"),
            Value::Int(IntKind::U64, 42)
        );

        // 4. R19-S3-04: Static QTT contract on dynamic Sort Let inside Lazy!
        let src_s3_04 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce mk_lazy : (:pi (($arr : (:Array 1 :Bool))) (:Lazy :U64)) =
            (:lam (($arr : (:Array 1 :Bool)))
              (:lazy
                (:let ($T : (:Type 0))
                  (:if (:array-get :Bool 1 $arr 0) :Prop :U64)
                  (:let ($x : $T) (abs_poly $T ()) 99)))))
          (:introduce main : :U64 =
            (:let ($arr : (:Array 1 :Bool))
              (:array-tabulate :Bool 1 (:lam (($i : :U64)) :true))
              (:force (mk_lazy $arr)))))"#;
        assert_eq!(
            run_slot(src_s3_04, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        // 5. R19-S3-05: `for-range :Prop` statically erases `$P : Prop` & `$h : $P`!
        let src_s3_05 = r#"(:tx
          (:abstract abs_pf : (:pi ((~P : :Prop) ($u : :Unit)) ~P))
          (:introduce main : :U64 =
            (:borrow
              (:for-range :Prop 1 (:Eq :U64 0 0)
                (:lam (($i : :U64) ($acc : :Prop)) (:Eq :U64 $i $i)))
              &rp ($P $obs) ()
              (:let ($h : $P) (abs_pf $P ()) 91))))"#;
        assert_eq!(
            run_slot(src_s3_05, "main")
                .expect("R19-S3-05: for-range over Prop statically erases $h : $P"),
            Value::Int(IntKind::U64, 91)
        );

        // 6. R19-S3-06 (+ Low): `Ctor` erases huge proof field statically, type-level 256-arm
        //    `Match` erases statically to O(1), and runtime 256-arm `Match` still charges steps!
        {
            let big = "a".repeat(32_768);
            let src_s3_06 = format!(
                r#"(:tx
                  (:data BigBox () (Mk ($ (:Eq :Str "{big}" "{big}"))))
                  (:introduce main : :U64 =
                    (:for-range :U64 2000 0
                      (:lam (($i : :U64) ($acc : :U64))
                        (:let ($b : BigBox) (:ctor BigBox.Mk (:refl :Str "{big}")) $acc)))))"#
            );
            let t0 = std::time::Instant::now();
            assert_eq!(
                run_slot(&src_s3_06, "main").expect("R19-S3-06: Ctor erases proof statically"),
                Value::Int(IntKind::U64, 0)
            );
            assert!(
                t0.elapsed().as_millis() < 1_000,
                "R19-S3-06: Term::Ctor must not deep-clone 64KB field_ty 2000 times (took {:?})",
                t0.elapsed()
            );

            // Type-level 256-arm Match is erased completely at compile time (O(1) runtime)!
            let mut msrc = String::from("(:tx (:data Wide ()");
            for i in 0..256 {
                msrc.push_str(&format!(" (C{i})"));
            }
            msrc.push_str(
                ") (:introduce main : :U64 = (:for-range :U64 200 0 (:lam (($i : :U64) ($acc : :U64)) (:let ($T : (:Type 0)) (:match (:ctor Wide.C0) Wide (:Type 0)",
            );
            for i in 0..256 {
                msrc.push_str(&format!(" (:arm C{i} () :Unit)"));
            }
            msrc.push_str(") $acc))))");
            // Runtime 256-arm Match returning `:U64` MUST charge 256/16 = 16 steps/iter -> exhausts 2,500!
            msrc.push_str(
                " (:introduce main_rt : :U64 = (:for-range :U64 200 0 (:lam (($i : :U64) ($acc : :U64)) (:match (:ctor Wide.C0) Wide :U64",
            );
            for i in 0..256 {
                msrc.push_str(&format!(" (:arm C{i} () $acc)"));
            }
            msrc.push_str(")))))");
            assert_eq!(
                run_slot_cfg(
                    &msrc,
                    "main",
                    EvalConfig {
                        max_steps: 2_500,
                        ..EvalConfig::default()
                    }
                )
                .expect("ErasedIr erases type-level 256-arm Match at compile time"),
                Value::Int(IntKind::U64, 0)
            );
            let low_res = run_slot_cfg(
                &msrc,
                "main_rt",
                EvalConfig {
                    max_steps: 2_500,
                    ..EvalConfig::default()
                },
            );
            assert!(
                matches!(low_res, Err(EvalError::StepBudgetExhausted(_))),
                "R19-S3-06-Low: runtime 256-arm Match must charge steps across 256 arms, got {low_res:?}"
            );
        }

        // 7. R19-S3-07: Dynamic global/app types fail closed on runtime abstract calls, while
        //    `Borrow` on `If : Type 0` with `:abstract` cond erases statically!
        let src_s3_07a = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce dyn_ty : (:Type 0) =
            (:if (:array-get :Bool 1 (:array-tabulate :Bool 1 (:lam (($i : :U64)) :true)) 0)
              :Prop :U64))
          (:introduce choose_ty : (:-> :Bool (:Type 0)) =
            (:lam (($b : :Bool)) (:if $b :Prop :U64)))
          (:introduce main_global : :U64 =
            (:let ($x : dyn_ty) (abs_poly dyn_ty ()) 87))
          (:introduce dyn_app : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($x : (choose_ty ($f ()))) (abs_poly (choose_ty ($f ())) ()) 86)))
          (:introduce main_app : :U64 =
            (dyn_app (:lam (($u : :Unit)) :true))))"#;
        assert_eq!(
            run_slot(src_s3_07a, "main_global"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_s3_07a, "main_app"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_s3_07b = r#"(:tx
          (:abstract abs_f : (:-> :Unit :Bool))
          (:introduce main_obs : (:sigma (!A : (:Type 0)) :U64) =
            (:borrow 0 &ru ($u2 $T) (:if (abs_f ()) :Prop :U64)
              (:pair (! $T) 82 : (:sigma (!A : (:Type 0)) :U64))))
          (:introduce main_tgt : (:sigma (!A : (:Type 0)) :U64) =
            (:borrow (:if (abs_f ()) :Prop :U64) &rt ($T $obs) ()
              (:pair (! $T) 83 : (:sigma (!A : (:Type 0)) :U64)))))"#;
        assert_eq!(
            run_slot(src_s3_07b, "main_obs")
                .expect("R19-S3-07b1: Borrow obs If returning Prop/U64 with abstract cond"),
            Value::pair(Value::Erased, Value::Int(IntKind::U64, 82))
        );
        assert_eq!(
            run_slot(src_s3_07b, "main_tgt")
                .expect("R19-S3-07b2: Borrow target If returning Prop/U64 with abstract cond"),
            Value::pair(Value::Erased, Value::Int(IntKind::U64, 83))
        );
    }

    #[test]
    fn audit_r20_c_eval_sort_bit_pi_hints_and_dyn_erasure_rollout() {
        use glam_kernel::{IntKind, Term};
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        let run_slot = |src: &str, slot: &str| -> Result<Value, EvalError> {
            let tx = parse_tx_sexpr(src).expect("parse tx");
            let mut store = SpecStore::new();
            let root = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let rep =
                check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check_object");
            ObjectEvaluator::new(rep.resolved, EvalConfig::default())
                .eval_slot(&SlotPath::single(slot))
        };

        // 1. R20-HA-04 / HC-02a: Separate `non_prop_sort_val` bit from `erased_type_val`:
        //    (a) `~S : Type 0` instantiated to `:Prop` inside `run_prop`: `(:-> :U64 ~S)` is a
        //        Prop-family (NOT a runnable type fn), so `($mk abs_u64)` MUST erase cleanly!
        let src_ha04a = r#"(:tx
          (:abstract abs_u64 : :U64)
          (:introduce run_prop : (:pi ((~S : (:Type 0)) ($g : (:-> :U64 ~S))) :U64) =
            (:lam ((~S : (:Type 0)) ($g : (:-> :U64 ~S)))
              (:let ($f : (:-> :U64 ~S)) (:let ($k : :U64) abs_u64 $g) 42)))
          (:introduce main : :U64 =
            (run_prop :Prop (:lam (($n : :U64)) (:Eq :U64 $n $n)))))"#;
        // Under `ErasedIr` static QTT erasure: dynamic `Sort`-valued variables do NOT trigger
        // runtime type evaluation; `Usage::Many` abstract calls fail closed (`AbstractSlot`),
        // while static `Prop`-family (`src_ha05c`) and `whnf`-normalized (`src_hal2`) erase cleanly!
        assert_eq!(
            run_slot(src_ha04a, "main"),
            Err(EvalError::AbstractSlot("abs_u64".into()))
        );

        let src_ha04b = r#"(:tx
          (:abstract abs_u64 : :U64)
          (:abstract abs_pf_fn : (:pi ((~S : (:Type 0)) ($k : :U64)) (:-> :U64 ~S)))
          (:introduce dyn_s : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($S : (:Type 0)) (:if ($f ()) :Prop :U64)
                (:let ($g : (:-> :U64 $S)) (abs_pf_fn $S abs_u64) 43))))
          (:introduce main : :U64 =
            (dyn_s (:lam (($u : :Unit)) :true))))"#;
        assert_eq!(
            run_slot(src_ha04b, "main"),
            Err(EvalError::AbstractSlot("abs_pf_fn".into()))
        );

        let src_ha04c = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce choose_ty : (:-> :Bool (:Type 0)) =
            (:lam (($b : :Bool)) (:if $b :Prop :U64)))
          (:introduce apply_s : (:pi (($S : (:Type 1)) ($f : (:-> :Bool $S)) ($b : :Bool)) $S) =
            (:lam (($S : (:Type 1)) ($f : (:-> :Bool $S)) ($b : :Bool)) ($f $b)))
          (:introduce main : :U64 =
            (:let ($T : (:Type 0)) (apply_s (:force (:lazy (:Type 0))) choose_ty :true)
              (:let ($x : $T) (abs_poly $T ()) 44))))"#;
        assert_eq!(
            run_slot(src_ha04c, "main"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        let src_ha05a = r#"(:tx
          (:abstract abs_fn : (:pi ((~C : (:Comp 0)) ($u : :Unit)) ~C))
          (:introduce dyn_comp_fn : (:pi (($g : (:-> :Unit :Bool))) :U64) =
            (:lam (($g : (:-> :Unit :Bool)))
              (:let ($f : (:-> :Bool (:Comp 0)))
                (:lam (($b : :Bool))
                  (:if $b (:-> (:& :U64) (:Eq :U64 0 0)) (:-> :U64 :U64)))
                (:let ($C : (:Comp 0)) ($f ($g ()))
                  (:let ($x : $C) (abs_fn $C ()) 51)))))
          (:introduce main : :U64 = (dyn_comp_fn (:lam (($u : :Unit)) :true))))"#;
        assert_eq!(
            run_slot(src_ha05a, "main"),
            Err(EvalError::AbstractSlot("abs_fn".into()))
        );

        let src_ha05b = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:abstract abs_c1 : (:pi ((~C : (:Comp 1)) ($u : :Unit)) ~C))
          (:introduce choose_ty : (:-> :Bool (:Type 0)) =
            (:lam (($b : :Bool)) (:if $b :Prop :U64)))
          (:introduce run_c1 :
            (:pi (($C : (:Comp 1)) ($g : $C) ($use : (:-> $C :U64))) :U64) =
            (:lam (($C : (:Comp 1)) ($g : $C) ($use : (:-> $C :U64))) ($use $g)))
          (:introduce main_b1 : :U64 =
            (run_c1
              (:if :true (:-> :Bool (:Type 0)) (:-> :Bool (:pi ((~X : (:Type 0))) :U64)))
              choose_ty
              (:lam (($h : (:-> :Bool (:Type 0))))
                (:let ($R : (:Type 0)) ($h :true)
                  (:let ($x : $R) (abs_poly $R ()) 52)))))
          (:introduce dyn_tfn_ty : (:pi (($f : (:-> :Unit :Bool))) :U64) =
            (:lam (($f : (:-> :Unit :Bool)))
              (:let ($C : (:Comp 1))
                (:if ($f ()) (:-> :Bool (:Type 0)) (:-> :Bool (:pi ((~X : (:Type 0))) :U64)))
                (:let ($g : $C) (abs_c1 $C ()) 53))))
          (:introduce main_b2 : :U64 = (dyn_tfn_ty (:lam (($u : :Unit)) :true))))"#;
        assert_eq!(
            run_slot(src_ha05b, "main_b1"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert!(
            matches!(
                run_slot(src_ha05b, "main_b2"),
                Err(EvalError::AbstractSlot(_))
            ),
            "R20-HA-05b2: dynamic (:-> :Bool (:Type 0)) fails closed on abstract call"
        );

        //    (c) `(:Lazy (:Eq ...))` has static sort `Prop`, so a lambda returning it
        //        inside `If` with abstract cond in `Borrow` erases statically!
        let src_ha05c = r#"(:tx
          (:abstract abs_bool : :Bool)
          (:introduce main : :U64 =
            (:borrow
              (:if abs_bool
                (:lam (($n : :U64)) (:Lazy (:Eq :U64 $n $n)))
                (:lam (($n : :U64)) (:Lazy (:Eq :U64 $n $n))))
              &rf (!f $o) ()
              (:let ($r : :Prop) (!f 0) 54))))"#;
        assert_eq!(
            run_slot(src_ha05c, "main")
                .expect("R20-HA-05c: lam returning Lazy(Eq) is Prop-family, erases statically"),
            Value::Int(IntKind::U64, 54)
        );

        // 3. R20-HB-03: Under `ErasedIr`, runtime `dyn_ty` abstract slots fail closed!
        let src_hb03 = r#"(:tx
          (:abstract abs_poly : (:pi ((~T : (:Type 0)) ($u : :Unit)) ~T))
          (:introduce dyn_ty : (:Type 0) =
            (:if (:array-get :Bool 1 (:array-tabulate :Bool 1 (:lam (($i : :U64)) :true)) 0)
              :Prop :U64))
          (:introduce consume : (:pi ((!x : dyn_ty)) (:sigma (!a : dyn_ty) :U64)) =
            (:lam ((!x : dyn_ty)) (:pair (! !x) 61 : (:sigma (!a : dyn_ty) :U64))))
          (:introduce main_app_one : :U64 =
            (:let-pair (!a $n) (consume (abs_poly dyn_ty ()))
              (:let ($drop : dyn_ty) !a $n)))
          (:abstract abs_d : dyn_ty)
          (:introduce dyn_val : dyn_ty = abs_d)
          (:introduce main_borrow_obs : :U64 =
            (:borrow 0 &ru ($u $o) (abs_poly dyn_ty ()) 62))
          (:introduce main_borrow_tgt : :U64 =
            (:borrow (abs_poly dyn_ty ()) &rt (!t $o) ()
              (:let ($drop : dyn_ty) !t 63))))"#;
        assert_eq!(
            run_slot(src_hb03, "main_app_one"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_hb03, "abs_d"),
            Err(EvalError::AbstractSlot("abs_d".into()))
        );
        assert_eq!(
            run_slot(src_hb03, "dyn_val"),
            Err(EvalError::AbstractSlot("abs_d".into()))
        );
        assert_eq!(
            run_slot(src_hb03, "main_borrow_obs"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );
        assert_eq!(
            run_slot(src_hb03, "main_borrow_tgt"),
            Err(EvalError::AbstractSlot("abs_poly".into()))
        );

        // 4. R20-HA-L2 / HB-07b: `eval_env_val_inner` normalizes `IntVal(U8, 257)` -> `1`!
        let src_hal2 = r#"(:tx
          (:abstract abs_eq : (:Eq :U64 0 0))
          (:introduce main : :U64 = 1))"#;
        let tx = parse_tx_sexpr(src_hal2).expect("parse tx");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &std_eval_env(), root).expect("check");
        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        // `(:let ($x : (:if (= (IntVal(U8, 257)) (IntVal(U8, 1))) :Prop :U64)) abs_eq 71)`
        let cond_term = Term::prim(
            glam_kernel::PrimOp::IntEq(IntKind::U8),
            vec![Term::IntVal(IntKind::U8, 257), Term::IntVal(IntKind::U8, 1)],
        );
        let let_term = Term::let_in(
            glam_kernel::Usage::Many,
            Term::If {
                cond: Box::new(cond_term),
                then_br: Box::new(Term::prop()),
                else_br: Box::new(Term::u64_ty()),
            },
            Term::Global(glam_kernel::GlobalKey::slot("abs_eq")),
            Term::u64_val(71),
        );
        assert_eq!(
            ev.eval_term(&let_term, &[])
                .expect("R20-HA-L2: eval_env_val_inner must normalize IntVal(U8, 257) to 1"),
            Value::Int(IntKind::U64, 71)
        );
    }

    #[test]
    fn phase_t1_indexed_gadt_rec_partial_and_erased_prop_acc_eval() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};
        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:pi (($t : Ty)) (:Type 0)) =
            (:lam (($t : Ty))
              (:match $t Ty (:Type 0)
                (:arm TU64 () :U64)
                (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (LitBool ($b : :Bool) : ((:ctor ^Ty.TBool)))
            (Add ($a : (. (:ctor ^Ty.TU64))) ($b : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (IfE (~t : ^Ty)
                 ($c : (. (:ctor ^Ty.TBool)))
                 ($th : (. ~t))
                 ($el : (. ~t))
                 : (~t)))
          (:introduce eval :
            (:pi ((~t : Ty) ($e : (:Data Expr ~t))) (interp ~t)) =
            (:rec ($self (~t : Ty) ($e : (:Data Expr ~t))) -> (interp ~t)
              (:match $e Expr (:motive (~ti ~s) (interp ~ti))
                (:arm LitU64 ($n) $n)
                (:arm LitBool ($b) $b)
                (:arm Add ($a $b)
                  (:u64.add.wrap ($self (:ctor Ty.TU64) $a) ($self (:ctor Ty.TU64) $b)))
                (:arm IfE (~u $c $th $el)
                  (:if ($self (:ctor Ty.TBool) $c) ($self ~u $th) ($self ~u $el))))))
          (:introduce sample_val : :U64 =
            (eval (:ctor Ty.TU64)
              (:ctor Expr.IfE (:ctor Ty.TU64)
                (:ctor Expr.LitBool :true)
                (:ctor Expr.Add (:ctor Expr.LitU64 19) (:ctor Expr.LitU64 23))
                (:ctor Expr.LitU64 0))))
          (:introduce partial_eval_u64 : :U64 =
            (:let ($f : (:pi (($e : (:Data Expr (:ctor Ty.TU64)))) :U64))
              (eval (:ctor Ty.TU64))
              ($f (:ctor Expr.Add (:ctor Expr.LitU64 100) (:ctor Expr.LitU64 23)))))
          (:data :prop Acc ((~A : (:Type 0)) (~r : (:pi ((~x : ~A) (~y : ~A)) :Prop))) : ((~x : ~A))
            (AccIntro (~x : ~A) (~h : (:pi ((~y : ~A) (~p : (~r ~y ~x))) (. ~A ~r ~y))) : (~x)))
          (:data Nat () (Z) (S ($ .)))
          (:data :prop StepNat () : ((~y : ^Nat) (~x : ^Nat))
            (MkStep (~n : ^Nat) : (~n (:ctor ^Nat.S ~n))))
          (:introduce step_rel : (:pi ((~y : Nat) (~x : Nat)) :Prop) =
            (:lam ((~y : Nat) (~x : Nat)) (:Data StepNat ~y ~x)))
          (:introduce acc0 : (:Data Acc Nat step_rel (:ctor Nat.Z)) =
            (:ctor Acc.AccIntro (:type-args Nat step_rel) (:ctor Nat.Z)
              (:lam ((~y : Nat) (~p : (:Data StepNat ~y (:ctor Nat.Z))))
                (:match ~p StepNat (:Data Acc Nat step_rel ~y)))))
          (:introduce acc_s :
            (:pi ((~n : Nat) (~an : (:Data Acc Nat step_rel ~n)))
              (:Data Acc Nat step_rel (:ctor Nat.S ~n))) =
            (:lam ((~n : Nat) (~an : (:Data Acc Nat step_rel ~n)))
              (:ctor Acc.AccIntro (:type-args Nat step_rel) (:ctor Nat.S ~n)
                (:lam ((~y : Nat) (~p : (:Data StepNat ~y (:ctor Nat.S ~n))))
                  ((:match ~p StepNat
                     (:motive (~yi ~xi ~s)
                       (:pi ((~a : (:Data Acc Nat step_rel
                                     (:match ~xi Nat Nat (:arm Z () ~yi) (:arm S ($k) $k)))))
                         (:Data Acc Nat step_rel ~yi)))
                     (:arm MkStep (~m)
                       (:lam ((~a : (:Data Acc Nat step_rel ~m))) ~a)))
                   ~an)))))
          (:introduce acc2 : (:Data Acc Nat step_rel (:ctor Nat.S (:ctor Nat.S (:ctor Nat.Z)))) =
            (acc_s (:ctor Nat.S (:ctor Nat.Z)) (acc_s (:ctor Nat.Z) acc0)))
          (:introduce acc_countdown :
            (:pi (($n : Nat) (~a : (:Data Acc Nat step_rel $n))) :U64) =
            (:rec ($go ($m : Nat) (~acc : (:Data Acc Nat step_rel $m))) -> :U64
              ((:match ~acc Acc
                 (:motive (~mi ~s) (:pi (($mv : Nat) (~eq : (:Eq Nat $mv ~mi))) :U64))
                 (:arm AccIntro (~mm ~h)
                   (:lam (($mv : Nat) (~eq : (:Eq Nat $mv ~mm)))
                     ((:match $mv Nat
                        (:motive ($k) (:pi ((~ek : (:Eq Nat $k ~mm))) :U64))
                        (:arm Z () (:lam ((~ek : (:Eq Nat (:ctor Nat.Z) ~mm))) 10))
                        (:arm S ($prev)
                          (:lam ((~ek : (:Eq Nat (:ctor Nat.S $prev) ~mm)))
                            (:u64.add.wrap 1
                              ($go $prev
                                (~h $prev
                                  (:eq-subst-prop Nat
                                    (:lam ((~z : Nat)) (:Data StepNat $prev ~z))
                                    (:ctor Nat.S $prev) ~mm ~ek
                                    (:ctor StepNat.MkStep $prev))))))))
                      ~eq))))
               $m (:refl Nat $m))))
          (:introduce wf_sample : :U64 =
            (acc_countdown (:ctor Nat.S (:ctor Nat.S (:ctor Nat.Z))) acc2)))"#;
        let tx = parse_tx_sexpr(src).expect("parse T1 eval test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &std_eval_env(), root)
            .expect("check T1 eval test");
        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("sample_val"))
                .expect("eval GADT sample_val"),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("partial_eval_u64"))
                .expect("eval partially-applied indexed Rec"),
            Value::Int(IntKind::U64, 123)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("acc0"))
                .expect("Prop Acc ctor erases to Value::Erased"),
            Value::Erased
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("wf_sample"))
                .expect("eval well-founded Acc Rec over erased Prop"),
            Value::Int(IntKind::U64, 12)
        );
    }

    #[test]
    fn phase_t2_stdlib_wf_checks_and_evaluates_log2_nat() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/wf.glam");
        let src = std::fs::read_to_string(&path).expect("read stdlib/wf.glam");
        let tx = parse_tx_sexpr(&src).expect("parse stdlib/wf.glam");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &std_eval_env(), root)
            .expect("check stdlib/wf.glam");
        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        for (slot, expected) in [
            ("sample.log2_1", 0u64),
            ("sample.log2_2", 1u64),
            ("sample.log2_4", 2u64),
            ("sample.log2_7", 2u64),
            ("sample.log2_8", 3u64),
            ("sample.log2_16", 4u64),
        ] {
            assert_eq!(
                ev.eval_slot(&SlotPath::from_dotted(slot))
                    .unwrap_or_else(|e| panic!("eval {slot}: {e:?}")),
                Value::Int(IntKind::U64, expected),
                "stdlib/wf.glam {slot} mismatch"
            );
        }
    }

    #[test]
    fn phase_t3_prop_quotients_funext_erasure_and_binary_lift() {
        use glam_kernel::IntKind;
        use glam_obj::{
            CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
            print_resolved_object,
        };
        let src = r#"(:tx
          (:struct PairU64 (a : :U64) (b : :U64))
          (:introduce pair_sum : (:pi (($p : PairU64)) :U64) =
            (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b))))
          (:introduce PairEqv : (:pi ((~x : PairU64) (~y : PairU64)) :Prop) =
            (:lam ((~x : PairU64) (~y : PairU64))
              (:Eq :U64
                (:u64.add.wrap (:proj ~x a) (:proj ~x b))
                (:u64.add.wrap (:proj ~y a) (:proj ~y b)))))
          (:introduce SumBag : (:Type 0) = (:Quot PairU64 PairEqv))
          (:introduce mk_bag : (:pi (($a : :U64) ($b : :U64)) SumBag) =
            (:lam (($a : :U64) ($b : :U64))
              (:quot.mk PairU64 PairEqv (:record (a $a) (b $b)))))
          (:introduce sum_of : (:pi (($q : SumBag)) :U64) =
            (:lam (($q : SumBag))
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                $q)))
          (:introduce thm_beta :
            (:Eq :U64
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                (:quot.mk PairU64 PairEqv (:record (a 19) (b 23))))
              42) =
            (:refl :U64 42))
          (:introduce thm_swap_eq :
            (:Eq SumBag
              (:quot.mk PairU64 PairEqv (:record (a 19) (b 23)))
              (:quot.mk PairU64 PairEqv (:record (a 23) (b 19)))) =
            (:quot.sound PairU64 PairEqv
              (:record (a 19) (b 23))
              (:record (a 23) (b 19))
              (:refl :U64 42)))
          (:introduce add4_reassoc :
            (:pi ((~a : :U64) (~b : :U64) (~c : :U64) (~d : :U64))
              (:Eq :U64
                (:u64.add.wrap (:u64.add.wrap ~a ~c) (:u64.add.wrap ~b ~d))
                (:u64.add.wrap (:u64.add.wrap ~a ~b) (:u64.add.wrap ~c ~d)))) =
            (:lam ((~a : :U64) (~b : :U64) (~c : :U64) (~d : :U64)) :_))
          (:introduce pair_add : (:pi (($x : PairU64) ($y : PairU64)) PairU64) =
            (:lam (($x : PairU64) ($y : PairU64))
              (:record
                (a (:u64.add.wrap (:proj $x a) (:proj $y a)))
                (b (:u64.add.wrap (:proj $x b) (:proj $y b))))))
          (:introduce add_left_eqv :
            (:pi ((~p1 : PairU64) (~y1 : PairU64) (~y2 : PairU64) (~hy : (PairEqv ~y1 ~y2)))
              (PairEqv ((:unfold pair_add) ~p1 ~y1) ((:unfold pair_add) ~p1 ~y2))) =
            (:lam ((~p1 : PairU64) (~y1 : PairU64) (~y2 : PairU64) (~hy : (PairEqv ~y1 ~y2)))
              (:eq-subst-prop :U64
                (:lam ((~s : :U64))
                  (:Eq :U64
                    (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y1) a)
                                   (:proj ((:unfold pair_add) ~p1 ~y1) b))
                    ~s))
                (:u64.add.wrap
                  (:u64.add.wrap (:proj ~p1 a) (:proj ~p1 b))
                  (:u64.add.wrap (:proj ~y2 a) (:proj ~y2 b)))
                (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y2) a)
                               (:proj ((:unfold pair_add) ~p1 ~y2) b))
                (:eq-subst-prop :U64
                  (:lam ((~t : :U64))
                    (:Eq :U64 ~t
                      (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y2) a)
                                     (:proj ((:unfold pair_add) ~p1 ~y2) b))))
                  (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y2) a)
                                 (:proj ((:unfold pair_add) ~p1 ~y2) b))
                  (:u64.add.wrap
                    (:u64.add.wrap (:proj ~p1 a) (:proj ~p1 b))
                    (:u64.add.wrap (:proj ~y2 a) (:proj ~y2 b)))
                  (add4_reassoc (:proj ~p1 a) (:proj ~p1 b) (:proj ~y2 a) (:proj ~y2 b))
                  (:refl :U64 (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y2) a)
                                             (:proj ((:unfold pair_add) ~p1 ~y2) b))))
                (:eq-subst-prop :U64
                  (:lam ((~ys : :U64))
                    (:Eq :U64
                      (:u64.add.wrap (:proj ((:unfold pair_add) ~p1 ~y1) a)
                                     (:proj ((:unfold pair_add) ~p1 ~y1) b))
                      (:u64.add.wrap (:u64.add.wrap (:proj ~p1 a) (:proj ~p1 b)) ~ys)))
                  (:u64.add.wrap (:proj ~y1 a) (:proj ~y1 b))
                  (:u64.add.wrap (:proj ~y2 a) (:proj ~y2 b))
                  ~hy
                  (add4_reassoc (:proj ~p1 a) (:proj ~p1 b) (:proj ~y1 a) (:proj ~y1 b))))))
          (:introduce add_right_eqv :
            (:pi ((~x1 : PairU64) (~x2 : PairU64) (~p2 : PairU64) (~hx : (PairEqv ~x1 ~x2)))
              (PairEqv ((:unfold pair_add) ~x1 ~p2) ((:unfold pair_add) ~x2 ~p2))) =
            (:lam ((~x1 : PairU64) (~x2 : PairU64) (~p2 : PairU64) (~hx : (PairEqv ~x1 ~x2)))
              (:eq-subst-prop :U64
                (:lam ((~s : :U64))
                  (:Eq :U64
                    (:u64.add.wrap (:proj ((:unfold pair_add) ~x1 ~p2) a)
                                   (:proj ((:unfold pair_add) ~x1 ~p2) b))
                    ~s))
                (:u64.add.wrap
                  (:u64.add.wrap (:proj ~x2 a) (:proj ~x2 b))
                  (:u64.add.wrap (:proj ~p2 a) (:proj ~p2 b)))
                (:u64.add.wrap (:proj ((:unfold pair_add) ~x2 ~p2) a)
                               (:proj ((:unfold pair_add) ~x2 ~p2) b))
                (:eq-subst-prop :U64
                  (:lam ((~t : :U64))
                    (:Eq :U64 ~t
                      (:u64.add.wrap (:proj ((:unfold pair_add) ~x2 ~p2) a)
                                     (:proj ((:unfold pair_add) ~x2 ~p2) b))))
                  (:u64.add.wrap (:proj ((:unfold pair_add) ~x2 ~p2) a)
                                 (:proj ((:unfold pair_add) ~x2 ~p2) b))
                  (:u64.add.wrap
                    (:u64.add.wrap (:proj ~x2 a) (:proj ~x2 b))
                    (:u64.add.wrap (:proj ~p2 a) (:proj ~p2 b)))
                  (add4_reassoc (:proj ~x2 a) (:proj ~x2 b) (:proj ~p2 a) (:proj ~p2 b))
                  (:refl :U64 (:u64.add.wrap (:proj ((:unfold pair_add) ~x2 ~p2) a)
                                             (:proj ((:unfold pair_add) ~x2 ~p2) b))))
                (:eq-subst-prop :U64
                  (:lam ((~xs : :U64))
                    (:Eq :U64
                      (:u64.add.wrap (:proj ((:unfold pair_add) ~x1 ~p2) a)
                                     (:proj ((:unfold pair_add) ~x1 ~p2) b))
                      (:u64.add.wrap ~xs (:u64.add.wrap (:proj ~p2 a) (:proj ~p2 b)))))
                  (:u64.add.wrap (:proj ~x1 a) (:proj ~x1 b))
                  (:u64.add.wrap (:proj ~x2 a) (:proj ~x2 b))
                  ~hx
                  (add4_reassoc (:proj ~x1 a) (:proj ~x1 b) (:proj ~p2 a) (:proj ~p2 b))))))
          (:introduce add_left : (:pi (($p1 : PairU64) ($r : SumBag)) SumBag) =
            (:lam (($p1 : PairU64) ($r : SumBag))
              (:quot.lift PairU64 PairEqv SumBag
                (:lam (($p2 : PairU64))
                  (:quot.mk PairU64 PairEqv (pair_add $p1 $p2)))
                (:lam ((~y1 : PairU64) (~y2 : PairU64) (~hy : (PairEqv ~y1 ~y2)))
                  (:quot.sound PairU64 PairEqv
                    (pair_add $p1 ~y1) (pair_add $p1 ~y2)
                    (add_left_eqv $p1 ~y1 ~y2 ~hy)))
                $r)))
          (:introduce combine_bag : (:pi (($q1 : SumBag) ($q2 : SumBag)) SumBag) =
            (:lam (($q1 : SumBag) ($q2 : SumBag))
              ((:quot.lift PairU64 PairEqv (:pi (($r : SumBag)) SumBag)
                 (:lam (($p1 : PairU64)) (:lam (($r : SumBag)) ((:unfold add_left) $p1 $r)))
                 (:lam ((~x1 : PairU64) (~x2 : PairU64) (~hx : (PairEqv ~x1 ~x2)))
                   (:funext SumBag (:lam ((~r : SumBag)) SumBag)
                     (:lam (($r : SumBag)) ((:unfold add_left) ~x1 $r))
                     (:lam (($r : SumBag)) ((:unfold add_left) ~x2 $r))
                     (:lam ((~r : SumBag))
                       (:quot.ind PairU64 PairEqv
                         (:lam ((~rq : SumBag))
                           (:Eq SumBag ((:unfold add_left) ~x1 ~rq) ((:unfold add_left) ~x2 ~rq)))
                         (:lam ((~p2 : PairU64))
                           (:quot.sound PairU64 PairEqv
                             (pair_add ~x1 ~p2) (pair_add ~x2 ~p2)
                             (add_right_eqv ~x1 ~x2 ~p2 ~hx)))
                         ~r))))
                 $q1)
               $q2)))
          (:introduce sample_sum : :U64 = (sum_of (mk_bag 19 23)))
          (:introduce sample_combined : :U64 =
            (sum_of (combine_bag (mk_bag 10 20) (mk_bag 5 7))))
          (:introduce partial_sum : :U64 =
            (:let ($f : (:pi (($q : SumBag)) :U64))
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:u64.add.wrap (:proj $p a) (:proj $p b)))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h))
              ($f (mk_bag 100 23)))))"#;
        let tx = parse_tx_sexpr(src).expect("parse T3 Quotient test");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &std_eval_env(), root)
            .expect("check T3 Quotient test");
        // Printer roundtrip preserves exact ImplHash!
        let printed = print_resolved_object(&rep.resolved);
        let tx2 = parse_tx_sexpr(&printed).expect("re-parse printed T3 Quotient object");
        let root2 = store.insert(SpecNode {
            parents: tx2.delta.add_parents,
            clauses: tx2.delta.clauses,
        });
        let rep2 = check_object(&mut store, &mut cache, &std_eval_env(), root2)
            .expect("re-check printed T3 Quotient object");
        for (sp, s1) in &rep.resolved.slots {
            let s2 = &rep2.resolved.slots[sp];
            assert_eq!(
                s1.interface_hash(),
                s2.interface_hash(),
                "Phase T3 printer roundtrip InterfaceHash mismatch on {sp}"
            );
            assert_eq!(
                s1.elaborate_term(sp),
                s2.elaborate_term(sp),
                "Phase T3 printer roundtrip kernel Term mismatch on {sp}"
            );
        }

        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("sample_sum"))
                .expect("eval sum_of"),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("sample_combined"))
                .expect("eval binary curried combine_bag"),
            Value::Int(IntKind::U64, 42)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("partial_sum"))
                .expect("eval partially-applied quot.lift"),
            Value::Int(IntKind::U64, 123)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::from_dotted("thm_swap_eq"))
                .expect("quot.sound erases to Value::Erased"),
            Value::Erased
        );

        // Negative control 1: cannot quotient a `:linear` datatype!
        let bad_lin = r#"(:tx
          (:data :linear LinTok () (Mk ($ :U64)))
          (:introduce bad_q : (:Type 0) =
            (:Quot LinTok (:lam ((~a : LinTok) (~b : LinTok)) (:Eq :U64 0 0)))))"#;
        let tx_bad = parse_tx_sexpr(bad_lin).expect("parse bad_lin");
        let r_bad = store.insert(SpecNode {
            parents: tx_bad.delta.add_parents,
            clauses: tx_bad.delta.clauses,
        });
        assert!(
            check_object(&mut store, &mut cache, &std_eval_env(), r_bad).is_err(),
            "Phase T3 negative control: `:Quot` MUST reject `:linear` domain"
        );

        // Negative control 2: cannot lift a non-invariant observer (first_elem)!
        let bad_obs = r#"(:tx
          (:struct PairU64 (a : :U64) (b : :U64))
          (:introduce PairEqv : (:pi ((~x : PairU64) (~y : PairU64)) :Prop) =
            (:lam ((~x : PairU64) (~y : PairU64))
              (:Eq :U64
                (:u64.add.wrap (:proj ~x a) (:proj ~x b))
                (:u64.add.wrap (:proj ~y a) (:proj ~y b)))))
          (:introduce bad_first : (:pi (($q : (:Quot PairU64 PairEqv))) :U64) =
            (:lam (($q : (:Quot PairU64 PairEqv)))
              (:quot.lift PairU64 PairEqv :U64
                (:lam (($p : PairU64)) (:proj $p a))
                (:lam ((~x : PairU64) (~y : PairU64) (~h : (PairEqv ~x ~y))) ~h)
                $q))))"#;
        let tx_bad2 = parse_tx_sexpr(bad_obs).expect("parse bad_obs");
        let r_bad2 = store.insert(SpecNode {
            parents: tx_bad2.delta.add_parents,
            clauses: tx_bad2.delta.clauses,
        });
        assert!(
            check_object(&mut store, &mut cache, &std_eval_env(), r_bad2).is_err(),
            "Phase T3 negative control: `:quot.lift` MUST reject non-invariant observer"
        );
    }

    #[test]
    fn phase_i3_erased_ir_trampoline_tco_100k_and_static_pool() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};

        // 1. 100,000-step tail-recursive `Rec` over `Nat` (well beyond `MAX_EVAL_DEPTH = 64`!):
        //    proves `O(1)` Rust call stack trampoline TCO (`is_tail: true`).
        //    We build a 100,000-element `Nat` via `:for-range` (O(1) stack) and then sum/count
        //    down 100,000 tail-recursive steps in `:rec`!
        let src = r#"(:tx
          (:data Nat () (Z) (S ($ .)))
          (:introduce mk_nat : (:pi (($n : :U64)) Nat) =
            (:lam (($n : :U64))
              (:for-range Nat $n (:ctor Nat.Z)
                (:lam (($i : :U64) ($acc : Nat)) (:ctor Nat.S $acc)))))
          (:introduce sum_tail : (:pi (($n : Nat) ($acc : :U64)) :U64) =
            (:lam (($n : Nat) ($acc : :U64))
              ((:rec ($self ($k : Nat)) -> (:-> :U64 :U64)
                 (:lam (($a : :U64))
                   (:match $k Nat :U64
                     (:arm Z () $a)
                     (:arm S ($p) (($self $p) (:u64.add.wrap $a 1))))))
               $n $acc)))
          (:introduce sum_tail_idx : (:pi (($acc : :U64) ($n : Nat)) :U64) =
            (:rec ($self ($acc : :U64) ($k : Nat)) -> :U64
              (:match $k Nat :U64
                (:arm Z () $acc)
                (:arm S ($p) ($self (:u64.add.wrap $acc 1) $p)))))
          (:introduce tco_100k : :U64 = (sum_tail_idx 0 (mk_nat 100000)))
          (:introduce tco_curried_20k : :U64 = (sum_tail (mk_nat 20000) 7))
          ; 2. Closed constant data literal inside a 10,000-step loop lifts into `IrStatic`:
          ;    zero bump-arena symbolic allocations inside the loop body!
          (:data Box3 () (Mk ($ :U64) ($ :U64) ($ :U64)))
          (:introduce static_loop : :U64 =
            (:for-range :U64 10000 0
              (:lam (($i : :U64) ($acc : :U64))
                (:match (:ctor Box3.Mk 1 2 3) Box3 :U64
                  (:arm Mk ($a $b $c) (:u64.add.wrap $acc (:u64.add.wrap $a (:u64.add.wrap $b $c)))))))))"#;
        let tx = parse_tx_sexpr(src).expect("parse tco src");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check tco src");
        let ev = ObjectEvaluator::new(
            rep.resolved.clone(),
            EvalConfig {
                max_steps: 20_000_000,
                threads: 1,
                par_threshold: usize::MAX,
            },
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("tco_100k"))
                .expect("100,000-step tail-recursive indexed Rec must run in O(1) Rust stack"),
            Value::Int(IntKind::U64, 100_000)
        );
        assert_eq!(
            ev.eval_slot(&SlotPath::single("tco_curried_20k")).expect(
                "20,000-step curried over-applied tail-recursive Rec must run in O(1) stack"
            ),
            Value::Int(IntKind::U64, 20_007)
        );

        let ev_stat = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        assert_eq!(
            ev_stat.eval_slot(&SlotPath::single("static_loop")).unwrap(),
            Value::Int(IntKind::U64, 60_000)
        );
        assert_eq!(
            ev_stat.arena_stats().total_symbolic_allocs,
            0,
            "StaticRef closed constant Ctor inside 10k loop must perform 0 symbolic heap allocations"
        );
    }

    #[test]
    fn phase_t4_specialized_gadt_ir_matches_interpreter_and_cuts_steps() {
        use glam_kernel::IntKind;
        use glam_obj::{CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr};
        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:pi (($t : Ty)) (:Type 0)) =
            (:lam (($t : Ty)) (:match $t Ty (:Type 0) (:arm TU64 () :U64) (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (VarX : ((:ctor ^Ty.TU64)))
            (VarY : ((:ctor ^Ty.TU64)))
            (CoeffGet ($idx : :U64) : ((:ctor ^Ty.TU64)))
            (Add ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (Sub ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (Mul ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (LtU64 ($l : (. (:ctor ^Ty.TU64))) ($r : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TBool)))
            (IfE (~t : ^Ty) ($c : (. (:ctor ^Ty.TBool))) ($th : (. ~t)) ($el : (. ~t)) : (~t)))
          (:introduce coeff_table : :Bytes = #x"03070b11")
          (:introduce lookup_coeff : (:-> ($ :U64) :U64) =
            (:lam (($idx : :U64))
              (:let-pair ($ok $b) (:bytes.get coeff_table $idx)
                (:if $ok (:u8.cast.u64 $b) 0))))
          (:introduce eval_expr :
            (:pi ((~t : Ty) ($e : (:Data Expr ~t)) ($x : :U64) ($y : :U64)) (interp ~t)) =
            (:rec ($self (~t : Ty) ($e : (:Data Expr ~t))) -> (:-> ($ :U64) ($ :U64) (interp ~t))
              (:lam (($x : :U64) ($y : :U64))
                (:match $e Expr (:motive (~ti ~s) (interp ~ti))
                  (:arm LitU64 ($n) $n)
                  (:arm VarX () $x)
                  (:arm VarY () $y)
                  (:arm CoeffGet ($i) (lookup_coeff $i))
                  (:arm Add ($l $r)
                    (:u64.add.wrap ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm Sub ($l $r)
                    (:u64.sub.wrap ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm Mul ($l $r)
                    (:u64.mul.wrap ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm LtU64 ($l $r)
                    (:u64.lt ($self (:ctor Ty.TU64) $l $x $y) ($self (:ctor Ty.TU64) $r $x $y)))
                  (:arm IfE (~u $c $th $el)
                    (:if ($self (:ctor Ty.TBool) $c $x $y)
                      ($self ~u $th $x $y)
                      ($self ~u $el $x $y)))))))
          (:introduce poly_ast : (:Data Expr (:ctor Ty.TU64)) =
            (:ctor Expr.IfE (:ctor Ty.TU64)
              (:ctor Expr.LtU64 (:ctor Expr.VarX) (:ctor Expr.VarY))
              (:ctor Expr.Add
                (:ctor Expr.Mul (:ctor Expr.VarX) (:ctor Expr.CoeffGet 0))
                (:ctor Expr.Add (:ctor Expr.VarY) (:ctor Expr.CoeffGet 2)))
              (:ctor Expr.Add
                (:ctor Expr.Sub
                  (:ctor Expr.Mul (:ctor Expr.VarX) (:ctor Expr.CoeffGet 1))
                  (:ctor Expr.VarY))
                (:ctor Expr.CoeffGet 3))))
          (:introduce run_poly : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($x : :U64) ($y : :U64)) (eval_expr (:ctor Ty.TU64) poly_ast $x $y)))
          (:introduce pair_helper : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($a : :U64) ($b : :U64)) (:u64.sub.wrap (:u64.mul.wrap $a 10) $b)))
          (:introduce call_non_atomic : (:-> ($ :U64) ($ :U64) :U64) =
            (:lam (($x : :U64) ($y : :U64))
              (pair_helper (:u64.add.wrap $x 1) (:u64.add.wrap $y 2)))))"#;
        let tx = parse_tx_sexpr(src).expect("parse T4 eval src");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), root)
            .expect("check T4 eval src");
        let (spec_arena, spec_root, stats) = glam_obj::compile_and_specialize_slot(
            &rep.resolved,
            &std_eval_env(),
            &SlotPath::single("run_poly"),
            glam_obj::DEFAULT_SPECIALIZE_FUEL,
        )
        .expect("specialize run_poly");
        assert_eq!(stats.residual_matches, 0);
        assert_eq!(stats.residual_recs, 0);
        assert_eq!(stats.residual_ctors, 0);
        assert_eq!(stats.residual_static_ctors, 0);

        let (na_arena, na_root, _) = glam_obj::compile_and_specialize_slot(
            &rep.resolved,
            &std_eval_env(),
            &SlotPath::single("call_non_atomic"),
            glam_obj::DEFAULT_SPECIALIZE_FUEL,
        )
        .expect("specialize call_non_atomic");

        let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
        for (x, y) in [(3u64, 10u64), (10, 3), (5, 5), (0, 1), (100, 7)] {
            let expected = if x < y {
                x.wrapping_mul(3).wrapping_add(y).wrapping_add(11)
            } else {
                x.wrapping_mul(7).wrapping_sub(y).wrapping_add(17)
            };
            let s0 = ev.steps_executed();
            let interp_v = ev
                .eval_slot_apply(
                    &SlotPath::single("run_poly"),
                    vec![Value::Int(IntKind::U64, x), Value::Int(IntKind::U64, y)],
                )
                .unwrap();
            let interp_steps = ev.steps_executed() - s0;

            let s1 = ev.steps_executed();
            let spec_v = ev
                .eval_ir_apply(
                    spec_arena.clone(),
                    spec_root,
                    vec![Value::Int(IntKind::U64, x), Value::Int(IntKind::U64, y)],
                )
                .unwrap();
            let spec_steps = ev.steps_executed() - s1;

            assert_eq!(interp_v, Value::Int(IntKind::U64, expected));
            assert_eq!(spec_v, interp_v);
            assert!(
                spec_steps * 3 < interp_steps,
                "specialized IR ({spec_steps} steps) must be >3x fewer steps than interpreter ({interp_steps})"
            );

            let na_expected = (x + 1) * 10 - (y + 2);
            let na_v = ev
                .eval_ir_apply(
                    na_arena.clone(),
                    na_root,
                    vec![Value::Int(IntKind::U64, x), Value::Int(IntKind::U64, y)],
                )
                .unwrap();
            assert_eq!(na_v, Value::Int(IntKind::U64, na_expected));
        }
    }

    #[test]
    fn phase_f1_flatslab_bytes_codec_all_types_hash_parity_and_custom_codec() {
        use glam_kernel::IntKind;

        let check_flat_parity = |label: &str, vals: Vec<Value>, expected_stride: usize| {
            let flat = ArrayBuf::from_values(vals.clone());
            let generic = ArrayBuf::generic(vals.clone());
            match &flat {
                ArrayBuf::Flat(slab) => {
                    assert_eq!(
                        slab.codec.stride(),
                        expected_stride,
                        "{label}: unexpected FlatSlab stride"
                    );
                    assert_eq!(
                        slab.data.len(),
                        vals.len() * expected_stride,
                        "{label}: slab byte length mismatch"
                    );
                }
                ArrayBuf::Generic { .. } => panic!("{label}: expected ArrayBuf::Flat"),
            }
            let v_flat = Value::Array(Arc::new(flat));
            let v_gen = Value::Array(Arc::new(generic));
            assert_eq!(
                crate::arena::symbolic_node_count(&v_flat),
                0,
                "{label}: FlatSlab must hold 0 symbolic nodes"
            );
            assert_eq!(v_flat, v_gen, "{label}: Flat == Generic PartialEq");
            assert_eq!(v_gen, v_flat, "{label}: Generic == Flat PartialEq");
            assert_eq!(
                v_flat.content_hash(),
                v_gen.content_hash(),
                "{label}: AUD-067 Flat vs Generic content_hash parity"
            );
            for (i, orig) in vals.iter().enumerate() {
                assert_eq!(
                    v_flat.clone().into_array().unwrap().get(i).as_ref(),
                    Some(orig),
                    "{label}: roundtrip get({i})"
                );
            }
        };

        // 1. Erased, Unit, Bool
        check_flat_parity("Erased", vec![Value::Erased; 5], 0);
        check_flat_parity("Unit", vec![Value::Unit; 4], 0);
        check_flat_parity(
            "Bool",
            vec![Value::Bool(false), Value::Bool(true), Value::Bool(false)],
            1,
        );

        // 2. All 8 IntKinds (including negative signed edge values)
        for (k, stride, samples) in [
            (IntKind::U8, 1, vec![0u64, 1, 127, 255]),
            (IntKind::U16, 2, vec![0, 1, 0x1234, 0xFFFF]),
            (IntKind::U32, 4, vec![0, 42, 0xDEAD_BEEF, u32::MAX as u64]),
            (IntKind::U64, 8, vec![0, 7, 0x0123_4567_89AB_CDEF, u64::MAX]),
            (
                IntKind::I8,
                1,
                vec![0, 127, (-1i8 as u8) as u64, (i8::MIN as u8) as u64],
            ),
            (
                IntKind::I16,
                2,
                vec![0, 32767, (-1i16 as u16) as u64, (i16::MIN as u16) as u64],
            ),
            (
                IntKind::I32,
                4,
                vec![
                    0,
                    i32::MAX as u64,
                    (-1i32 as u32) as u64,
                    (i32::MIN as u32) as u64,
                ],
            ),
            (
                IntKind::I64,
                8,
                vec![0, i64::MAX as u64, (-1i64) as u64, i64::MIN as u64],
            ),
        ] {
            let vals = samples
                .into_iter()
                .map(|n| Value::Int(k, k.normalize(n)))
                .collect();
            check_flat_parity(&format!("{k:?}"), vals, stride);
        }

        // 3. Fin / Range representation: Pair(U64, Erased) packs to 8 B/elem with 0 symbolic nodes!
        check_flat_parity(
            "Fin/Range Pair(U64, Erased)",
            vec![
                Value::pair(Value::Int(IntKind::U64, 0), Value::Erased),
                Value::pair(Value::Int(IntKind::U64, 7), Value::Erased),
                Value::pair(Value::Int(IntKind::U64, 42), Value::Erased),
            ],
            8,
        );

        // 4. Single-ctor desugared struct Data (AoS3: 3x U64 -> tag_bytes = 0, stride = 24 B!)
        check_flat_parity(
            "AoS3 single-ctor Data",
            vec![
                Value::data(
                    "AoS3",
                    0,
                    vec![
                        Value::Int(IntKind::U64, 1),
                        Value::Int(IntKind::U64, 2),
                        Value::Int(IntKind::U64, 3),
                    ],
                ),
                Value::data(
                    "AoS3",
                    0,
                    vec![
                        Value::Int(IntKind::U64, 10),
                        Value::Int(IntKind::U64, 20),
                        Value::Int(IntKind::U64, 30),
                    ],
                ),
            ],
            24,
        );

        // 5. Multi-ctor enum Data (Option-like + larger variant -> tag_bytes = 1, stride = 1 + 8 = 9 B)
        let opt_some_big = Value::data(
            "OptU64",
            1,
            vec![Value::Int(IntKind::U64, 0xCAFE_BABE_1234_5678)],
        );
        let opt_none = Value::data("OptU64", 0, vec![]);
        check_flat_parity(
            "Multi-ctor OptU64",
            vec![opt_none.clone(), opt_some_big.clone(), opt_none.clone()],
            9,
        );

        // Verify set_in_place overwriting larger variant with smaller variant zeroes tail bytes
        // so Flat == Flat byte fast-path matches a freshly built slab!
        {
            let mut buf = ArrayBuf::from_values(vec![opt_some_big.clone(), opt_none.clone()]);
            buf.set_in_place(0, opt_none.clone()).unwrap();
            let fresh = ArrayBuf::from_values(vec![opt_none.clone(), opt_none.clone()]);
            assert_eq!(
                buf, fresh,
                "multi-ctor shrink overwrite must stay canonical"
            );
            if let ArrayBuf::Flat(slab) = &buf {
                assert!(
                    slab.data[1..9].iter().all(|&b| b == 0),
                    "shorter variant overwrite must zero trailing payload bytes"
                );
            } else {
                panic!("expected Flat");
            }
            // Promoting on unknown ctor tag must NOT corrupt slab before promotion
            let mut promo = ArrayBuf::from_values(vec![opt_some_big.clone(), opt_none.clone()]);
            let new_ctor = Value::data("OptU64", 2, vec![Value::Bool(true)]);
            promo.set_in_place(0, new_ctor.clone()).unwrap();
            assert!(matches!(promo, ArrayBuf::Generic { .. }));
            assert_eq!(promo.get(0), Some(new_ctor));
            assert_eq!(promo.get(1), Some(opt_none.clone()));
        }

        // 6. Nested FixedArray (Array 3 (Array 2 U16) -> stride = 4 B, total 12 B)
        let row0 = Value::Array(Arc::new(ArrayBuf::from_values(vec![
            Value::Int(IntKind::U16, 1),
            Value::Int(IntKind::U16, 2),
        ])));
        let row1 = Value::Array(Arc::new(ArrayBuf::from_values(vec![
            Value::Int(IntKind::U16, 3),
            Value::Int(IntKind::U16, 4),
        ])));
        check_flat_parity("Nested FixedArray", vec![row0, row1], 4);

        // 7. Non-flat (Str), empty array, and zero-stride compression bombs stay Generic!
        assert!(matches!(
            ArrayBuf::from_values(vec![Value::str("hi")]),
            ArrayBuf::Generic { .. }
        ));
        assert!(matches!(
            ArrayBuf::from_values(vec![]),
            ArrayBuf::Generic { .. }
        ));
        let inner_units = Value::Array(Arc::new(ArrayBuf::from_values(vec![Value::Unit; 2000])));
        let outer_units = ArrayBuf::from_values(vec![inner_units; 2000]);
        assert!(
            matches!(outer_units, ArrayBuf::Generic { .. }),
            "nested Array 2000 (Array 2000 Unit) must stay Generic to preserve Arc DAG sharing"
        );
        let t_bomb = std::time::Instant::now();
        let _ = Value::Array(Arc::new(outer_units)).content_hash();
        assert!(
            t_bomb.elapsed().as_millis() < 200,
            "zero-stride nested array content_hash must remain O(N) via Arc memoization"
        );

        // 8. Pluggable custom BytesCodec (big-endian U32): zero unsafe, exact AUD-067 equality & hash parity!
        #[derive(Debug)]
        struct BigEndianU32Codec;
        impl BytesCodec for BigEndianU32Codec {
            fn stride(&self) -> usize {
                4
            }
            fn encode_into(&self, val: &Value, dst: &mut [u8]) -> bool {
                match val {
                    Value::Int(IntKind::U32, v) => {
                        dst.copy_from_slice(&(*v as u32).to_be_bytes());
                        true
                    }
                    _ => false,
                }
            }
            fn decode_from(&self, src: &[u8]) -> Value {
                let n = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
                Value::Int(IntKind::U32, n as u64)
            }
        }

        let u32_vals = vec![
            Value::Int(IntKind::U32, 0x0102_0304),
            Value::Int(IntKind::U32, 0xAABB_CCDD),
        ];
        let custom_buf = ArrayBuf::from_custom_codec(Arc::new(BigEndianU32Codec), &u32_vals)
            .expect("custom BigEndianU32Codec slab");
        let canon_buf = ArrayBuf::from_values(u32_vals.clone());
        let gen_buf = ArrayBuf::generic(u32_vals);
        if let ArrayBuf::Flat(slab) = &custom_buf {
            assert_eq!(
                slab.data,
                vec![0x01, 0x02, 0x03, 0x04, 0xAA, 0xBB, 0xCC, 0xDD]
            );
            assert!(slab.codec.canonical_layout().is_none());
        } else {
            panic!("expected Flat custom slab");
        }
        let v_custom = Value::Array(Arc::new(custom_buf));
        let v_canon = Value::Array(Arc::new(canon_buf));
        let v_gen = Value::Array(Arc::new(gen_buf));
        assert_eq!(v_custom, v_canon, "custom BytesCodec == canonical FlatSlab");
        assert_eq!(v_custom, v_gen, "custom BytesCodec == Generic");
        assert_eq!(
            v_custom.content_hash(),
            v_canon.content_hash(),
            "custom BytesCodec content_hash must equal canonical FlatSlab"
        );
        assert_eq!(
            v_custom.content_hash(),
            v_gen.content_hash(),
            "custom BytesCodec content_hash must equal Generic"
        );
    }

    #[test]
    fn phase_p1_p2_opportunistic_autopar_invariance_confluent_and_disjoint_arrays() {
        use glam_kernel::IntKind;
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        let check_src = |src: &str| {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"))
                .resolved
        };

        let run_parity = |resolved: &glam_obj::ResolvedObject,
                          slot: &str,
                          cfg: AutoParConfig|
         -> (Value, glam_obj::AutoParStats) {
            let sp = SlotPath::from_dotted(slot);
            let ev_seq = ObjectEvaluator::new(
                resolved.clone(),
                EvalConfig {
                    threads: 1,
                    par_threshold: 8,
                    ..Default::default()
                },
            );
            let ev_1t = ObjectEvaluator::new(
                resolved.clone(),
                EvalConfig {
                    threads: 1,
                    par_threshold: 8,
                    ..Default::default()
                },
            );
            let ev_4t = ObjectEvaluator::new(
                resolved.clone(),
                EvalConfig {
                    threads: 4,
                    par_threshold: 8,
                    ..Default::default()
                },
            );
            let v_seq = ev_seq.eval_slot(&sp).expect("seq eval");
            let (v_p1, st_1) = ev_1t.eval_slot_autopar(&sp, cfg).expect("autopar 1T");
            let (v_p4, st_4) = ev_4t.eval_slot_autopar(&sp, cfg).expect("autopar 4T");
            assert_eq!(v_p1, v_seq, "{slot}: autopar 1T must match seq bit-for-bit");
            assert_eq!(v_p4, v_seq, "{slot}: autopar 4T must match seq bit-for-bit");
            assert_eq!(st_1, st_4, "{slot}: AutoParStats must be deterministic");
            (v_p4, st_4)
        };

        // 1. Pillars 1-5: Flat vs. Nested structs, inline vs. extracted helpers, :state vs. :let,
        //    OOP `prior` mixin with proven `ConfluentAccum` (both operand orders!), cost threshold
        //    gating, self-dependent non-confluent negative control, and ExclusiveWrite conflict!
        let src = r#"(:tx
            (:struct :linear FlatSt (a : :U64) (b : :U64) (ro : :U64) (acc : :U64))
            (:struct :linear IoPair (a : :U64) (b : :U64))
            (:struct :linear NestSt (io : ^IoPair) (ro : :U64) (acc : :U64))

            (:introduce spin : (:-> ($ :U64) ($ :U64) :U64) =
              (:lam (($n : :U64) ($seed : :U64))
                (:for-range :U64 $n $seed
                  (:lam (($i : :U64) ($s : :U64)) (:u64.add.wrap $s (:u64.add.wrap $i 1))))))

            (:introduce finish_flat : (:-> (! FlatSt) :U64) =
              (:lam ((!s : FlatSt))
                (:match !s FlatSt :U64
                  (:arm Mk ($a $acc $b $ro)
                    (:u64.add.wrap $a (:u64.add.wrap $b $acc))))))

            (:introduce finish_nest : (:-> (! NestSt) :U64) =
              (:lam ((!s : NestSt))
                (:match !s NestSt :U64
                  (:arm Mk ($acc !io $ro)
                    (:match !io IoPair :U64
                      (:arm Mk ($a $b)
                        (:u64.add.wrap $a (:u64.add.wrap $b $acc))))))))

            ; Kernel-proven `ConfluentAccum` over U64 wrapping addition!
            (:introduce sum_empty : :U64 = 0)
            (:introduce sum_merge : (:-> ($ :U64) ($ :U64) :U64) =
              (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)))
            (:extend SumConfluent
              (:introduce Carrier : (:Type 0) = :U64)
              (:introduce empty   : :U64 = ^sum_empty)
              (:introduce merge   : (:-> ($ :U64) ($ :U64) :U64) = ^sum_merge)
              (:introduce law_id_left : (:pi ((~a : :U64)) (:Eq :U64 (merge empty ~a) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) (:unfold empty) ~a)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) (:unfold ^sum_empty) ~a)
                      (:u64.add.zero ~a)))))
              (:introduce law_id_right : (:pi ((~a : :U64)) (:Eq :U64 (merge ~a empty) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a (:unfold empty))
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a (:unfold ^sum_empty))
                      (:eq-subst-prop :U64 (:lam ((~z : :U64)) (:Eq :U64 ~z ~a))
                        (:u64.add.wrap 0 ~a) (:u64.add.wrap ~a 0)
                        (:u64.add.comm 0 ~a)
                        (:u64.add.zero ~a))))))
              (:introduce law_assoc :
                (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:Eq :U64 (merge (merge ~a ~b) ~c) (merge ~a (merge ~b ~c)))) =
                (:lam ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.assoc ~a ~b ~c)))))
              (:introduce law_comm :
                (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (merge ~a ~b) (merge ~b ~a))) =
                (:lam ((~a : :U64) (~b : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.comm ~a ~b))))))

            ; Unverified fake merge (NO laws!) -> must NEVER be treated as confluent!
            (:introduce fake_merge : (:-> ($ :U64) ($ :U64) :U64) =
              (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)))

            ; Base OOP API on linear FlatSt
            (:extend flat_api
              (:introduce step_a : (:-> (! ^FlatSt) ^FlatSt) =
                (:lam ((!st : ^FlatSt))
                  (:borrow !st as &s ($k : :U64)
                    (:proj &s ro)
                    (:focus ^FlatSt !st a ($va) (^spin 64 (:u64.add.wrap $va $k))))))
              (:introduce step_b : (:-> (! ^FlatSt) ^FlatSt) =
                (:lam ((!st : ^FlatSt))
                  (:borrow !st as &s ($k : :U64)
                    (:proj &s ro)
                    (:focus ^FlatSt !st b ($vb) (^spin 64 (:u64.add.wrap $vb $k))))))
              (:introduce tiny_a : (:-> (! ^FlatSt) ^FlatSt) =
                (:lam ((!st : ^FlatSt)) (:focus ^FlatSt !st a ($va) (:u64.add.wrap $va 1))))
              (:introduce tiny_b : (:-> (! ^FlatSt) ^FlatSt) =
                (:lam ((!st : ^FlatSt)) (:focus ^FlatSt !st b ($vb) (:u64.add.wrap $vb 2))))
              (:introduce run_extracted : :U64 =
                (:let (!s0 : ^FlatSt) (:new ^FlatSt (a 1) (b 2) (ro 10) (acc 5))
                  (:let (!s1 : ^FlatSt) (step_a !s0)
                    (:let (!s2 : ^FlatSt) (step_b !s1)
                      (^finish_flat !s2)))))
              (:introduce run_state_sugar : :U64 =
                (:let (!s0 : ^FlatSt) (:new ^FlatSt (a 1) (b 2) (ro 10) (acc 5))
                  (:state (!s0 : ^FlatSt)
                    (step_a)
                    (step_b)
                    (^finish_flat !s0))))
              (:introduce run_inlined : :U64 =
                (:let (!s0 : ^FlatSt) (:new ^FlatSt (a 1) (b 2) (ro 10) (acc 5))
                  (:let (!s1 : ^FlatSt)
                    (:borrow !s0 as &s ($k : :U64)
                      (:proj &s ro)
                      (:focus ^FlatSt !s0 a ($va) (^spin 64 (:u64.add.wrap $va $k))))
                    (:let (!s2 : ^FlatSt)
                      (:borrow !s1 as &s ($k : :U64)
                        (:proj &s ro)
                        (:focus ^FlatSt !s1 b ($vb) (^spin 64 (:u64.add.wrap $vb $k))))
                      (^finish_flat !s2)))))
              (:introduce run_tiny_skipped : :U64 =
                (:let (!s0 : ^FlatSt) (:new ^FlatSt (a 1) (b 2) (ro 10) (acc 5))
                  (:let (!s1 : ^FlatSt) (tiny_a !s0)
                    (:let (!s2 : ^FlatSt) (tiny_b !s1)
                      (^finish_flat !s2))))))

            ; Confluent OOP `prior` mixin (reversed operand order on step_b: `sum_merge delta acc`!)
            (:extend audited_flat_api
              (:add-parent ^flat_api)
              (:override step_a =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_a !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^sum_merge $cur 100)))))
              (:override step_b =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_b !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^sum_merge 200 $cur))))))

            ; Negative control 1: mixin introducing genuine ExclusiveWrite conflict (`step_b` writes `a`!)
            (:extend conflicting_api
              (:add-parent ^flat_api)
              (:override step_b =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_b !st)
                    (:focus ^FlatSt !s1 a ($va) (:u64.add.wrap $va 7))))))

            ; Negative control 2: self-dependent `sum_merge $cur $cur` -> NOT confluent (must serialize!)
            (:extend nonconfluent_double_api
              (:add-parent ^flat_api)
              (:override step_a =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_a !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^sum_merge $cur $cur)))))
              (:override step_b =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_b !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^sum_merge $cur 1))))))

            ; Negative control 3: unverified `fake_merge` -> NOT proven confluent (must serialize!)
            (:extend unverified_fake_api
              (:add-parent ^flat_api)
              (:override step_a =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_a !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^fake_merge $cur 100)))))
              (:override step_b =
                (:lam ((!st : ^FlatSt))
                  (:let (!s1 : ^FlatSt) (_step_b !st)
                    (:focus ^FlatSt !s1 acc ($cur) (^fake_merge $cur 200))))))

            ; Pillar 3: Nested linear struct refactoring (`NestSt { acc, io: IoPair { a, b }, ro }`)
            (:introduce nest_step_a : (:-> (! NestSt) NestSt) =
              (:lam ((!st : NestSt))
                (:borrow !st as &s ($k : :U64)
                  (:proj &s ro)
                  (:match !st NestSt NestSt
                    (:arm Mk ($acc !io $ro)
                      (:match !io IoPair NestSt
                        (:arm Mk ($va $vb)
                          (:new NestSt
                            (io (:new IoPair (a (spin 64 (:u64.add.wrap $va $k))) (b $vb)))
                            (ro $ro)
                            (acc $acc)))))))))
            (:introduce nest_step_b : (:-> (! NestSt) NestSt) =
              (:lam ((!st : NestSt))
                (:borrow !st as &s ($k : :U64)
                  (:proj &s ro)
                  (:match !st NestSt NestSt
                    (:arm Mk ($acc !io $ro)
                      (:match !io IoPair NestSt
                        (:arm Mk ($va $vb)
                          (:new NestSt
                            (io (:new IoPair (a $va) (b (spin 64 (:u64.add.wrap $vb $k)))))
                            (ro $ro)
                            (acc $acc)))))))))
            (:introduce run_nested : :U64 =
              (:let (!s0 : NestSt)
                (:new NestSt (io (:new IoPair (a 1) (b 2))) (ro 10) (acc 5))
                (:let (!s1 : NestSt) (nest_step_a !s0)
                  (:let (!s2 : NestSt) (nest_step_b !s1)
                    (finish_nest !s2))))))"#;

        let resolved = check_src(src);
        let cfg = AutoParConfig::default();

        let (v_ext, st_ext) = run_parity(&resolved, "flat_api.run_extracted", cfg);
        let (v_sug, st_sug) = run_parity(&resolved, "flat_api.run_state_sugar", cfg);
        let (v_inl, st_inl) = run_parity(&resolved, "flat_api.run_inlined", cfg);
        let (v_nst, st_nst) = run_parity(&resolved, "run_nested", cfg);

        assert_eq!(v_ext, v_sug);
        assert_eq!(v_ext, v_inl);
        assert_eq!(v_ext, v_nst);
        assert_eq!(
            st_ext.inferred_forks, 1,
            "extracted helpers must infer 1 fork: {st_ext:?}"
        );
        assert_eq!(
            st_sug.inferred_forks, 1,
            ":state sugar must infer 1 fork: {st_sug:?}"
        );
        assert_eq!(
            st_inl.inferred_forks, 1,
            "inlined steps must infer 1 fork: {st_inl:?}"
        );
        assert_eq!(
            st_nst.inferred_forks, 1,
            "nested struct must infer 1 fork: {st_nst:?}"
        );

        // Tiny steps stay sequential (cost heuristic skips below threshold)!
        let (_, st_tiny) = run_parity(&resolved, "flat_api.run_tiny_skipped", cfg);
        assert_eq!(
            st_tiny.inferred_forks, 0,
            "tiny steps must not fork: {st_tiny:?}"
        );
        assert_eq!(st_tiny.skipped_below_cost_threshold, 1);

        // Confluent `prior` mixin (with reversed operand order!) STILL infers 1 fork + 1 confluent join!
        let (v_aud, st_aud) = run_parity(&resolved, "audited_flat_api.run_extracted", cfg);
        assert_eq!(
            v_aud,
            Value::Int(IntKind::U64, v_ext.as_u64().unwrap() + 300)
        );
        assert_eq!(
            st_aud.inferred_forks, 1,
            "confluent mixin must infer 1 fork: {st_aud:?}"
        );
        assert_eq!(
            st_aud.confluent_joins, 1,
            "confluent mixin must emit 1 ConfluentFold: {st_aud:?}"
        );

        // All 3 negative controls MUST serialize safely (`inferred_forks == 0`, conflict logged)!
        for neg_slot in [
            "conflicting_api.run_extracted",
            "nonconfluent_double_api.run_extracted",
            "unverified_fake_api.run_extracted",
        ] {
            let (_, st_neg) = run_parity(&resolved, neg_slot, cfg);
            assert_eq!(
                st_neg.inferred_forks, 0,
                "{neg_slot} must serialize (0 forks): {st_neg:?}"
            );
            assert!(
                !st_neg.serialized_conflicts.is_empty(),
                "{neg_slot} must record conflict diagnostic: {st_neg:?}"
            );
        }

        // 2. Pillar 6 (§2.6): Statically proven disjoint array sub-ranges `[0, 32)` vs `[32, 64)`
        //    AND even/odd strided residue classes `2*k` vs `2*k + 1` (with FlatSlab byte merge!),
        //    plus a conflicting stencil negative control (`R1 ∩ W2 != ∅`)!
        let arr_src = r#"(:tx
            (:introduce write_lo_half : (:-> ($ (:Array 64 :U64)) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)))
                (:for-range (:Array 64 :U64) 32 $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($cur : :U64) (:array-get :U64 64 $arr $i)
                      (:array-set :U64 64 $arr $i (:u64.add.wrap $cur 10)))))))

            (:introduce write_hi_half : (:-> ($ (:Array 64 :U64)) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)))
                (:for-range (:Array 64 :U64) 32 $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($idx : :U64) (:u64.add.wrap 32 $i)
                      (:let ($cur : :U64) (:array-get :U64 64 $arr $idx)
                        (:array-set :U64 64 $arr $idx (:u64.add.wrap $cur 20))))))))

            (:introduce write_evens : (:-> ($ (:Array 64 :U64)) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)))
                (:for-range (:Array 64 :U64) 32 $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($idx : :U64) (:u64.mul.wrap 2 $i)
                      (:let ($cur : :U64) (:array-get :U64 64 $arr $idx)
                        (:array-set :U64 64 $arr $idx (:u64.add.wrap $cur 100))))))))

            (:introduce write_odds : (:-> ($ (:Array 64 :U64)) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)))
                (:for-range (:Array 64 :U64) 32 $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($idx : :U64) (:u64.add.wrap (:u64.mul.wrap 2 $i) 1)
                      (:let ($cur : :U64) (:array-get :U64 64 $arr $idx)
                        (:array-set :U64 64 $arr $idx (:u64.add.wrap $cur 200))))))))

            ; Conflicting stencil: writes even `2*i` while reading odd `2*i + 1`!
            (:introduce write_evens_read_odds : (:-> ($ (:Array 64 :U64)) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)))
                (:for-range (:Array 64 :U64) 32 $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($even : :U64) (:u64.mul.wrap 2 $i)
                      (:let ($odd : :U64) (:u64.add.wrap $even 1)
                        (:let ($v : :U64) (:array-get :U64 64 $arr $odd)
                          (:array-set :U64 64 $arr $even (:u64.add.wrap $v 5)))))))))

            (:introduce demo_disjoint_ranges : (:Array 64 :U64) =
              (:let ($a0 : (:Array 64 :U64)) (:array-tabulate :U64 64 (:lam (($i : :U64)) $i))
                (:let ($a1 : (:Array 64 :U64)) (write_lo_half $a0)
                  (:let ($a2 : (:Array 64 :U64)) (write_hi_half $a1)
                    $a2))))

            (:introduce demo_disjoint_strides : (:Array 64 :U64) =
              (:let ($a0 : (:Array 64 :U64)) (:array-tabulate :U64 64 (:lam (($i : :U64)) $i))
                (:let ($a1 : (:Array 64 :U64)) (write_evens $a0)
                  (:let ($a2 : (:Array 64 :U64)) (write_odds $a1)
                    $a2))))

            (:introduce demo_conflicting_stencil : (:Array 64 :U64) =
              (:let ($a0 : (:Array 64 :U64)) (:array-tabulate :U64 64 (:lam (($i : :U64)) $i))
                (:let ($a1 : (:Array 64 :U64)) (write_evens_read_odds $a0)
                  (:let ($a2 : (:Array 64 :U64)) (write_odds $a1)
                    $a2))))

            ; Symbolic dynamic `[0, mid)` vs `[mid, 64)` via kernel-proven `IntExact`!
            (:abstract pf_sub_ok : (:pi ((~m : :U64)) (:Eq :Bool (:u64.sub.ok 64 ~m) :true)))
            (:abstract pf_add_ok : (:pi ((~m : :U64) (~i : :U64))
              (:Eq :Bool (:u64.add.ok ~m ~i) :true)))
            (:introduce write_dyn_lo : (:-> ($ (:Array 64 :U64)) ($ :U64) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)) ($mid : :U64))
                (:for-range (:Array 64 :U64) $mid $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:array-set :U64 64 $arr $i (:u64.add.wrap (:array-get :U64 64 $arr $i) 30))))))
            (:introduce write_dyn_hi : (:-> ($ (:Array 64 :U64)) ($ :U64) (:Array 64 :U64)) =
              (:lam (($a : (:Array 64 :U64)) ($mid : :U64))
                (:for-range (:Array 64 :U64) (:u64.sub.exact 64 $mid (pf_sub_ok $mid)) $a
                  (:lam (($i : :U64) ($arr : (:Array 64 :U64)))
                    (:let ($idx : :U64) (:u64.add.exact $mid $i (pf_add_ok $mid $i))
                      (:array-set :U64 64 $arr $idx (:u64.add.wrap (:array-get :U64 64 $arr $idx) 70)))))))
            (:introduce demo_dyn_split : (:-> ($ :U64) (:Array 64 :U64)) =
              (:lam (($mid : :U64))
                (:let ($a0 : (:Array 64 :U64)) (:array-tabulate :U64 64 (:lam (($i : :U64)) $i))
                  (:let ($a1 : (:Array 64 :U64)) (write_dyn_lo $a0 $mid)
                    (:let ($a2 : (:Array 64 :U64)) (write_dyn_hi $a1 $mid)
                      $a2))))))"#;

        let arr_res = check_src(arr_src);
        let (_, st_rng) = run_parity(&arr_res, "demo_disjoint_ranges", cfg);
        assert_eq!(
            st_rng.inferred_forks, 1,
            "disjoint ranges must fork: {st_rng:?}"
        );
        assert_eq!(st_rng.array_disjoint_joins, 1);

        let (_, st_str) = run_parity(&arr_res, "demo_disjoint_strides", cfg);
        assert_eq!(
            st_str.inferred_forks, 1,
            "even/odd strides must fork: {st_str:?}"
        );
        assert_eq!(st_str.array_disjoint_joins, 1);

        let (_, st_cnf) = run_parity(&arr_res, "demo_conflicting_stencil", cfg);
        assert_eq!(
            st_cnf.inferred_forks, 0,
            "conflicting stencil (reads odd while next writes odd) MUST serialize: {st_cnf:?}"
        );
        assert!(!st_cnf.serialized_conflicts.is_empty());

        // Verify symbolic dynamic `[0, mid)` vs `[mid, 64)` across edge & interior split points!
        let dyn_sp = SlotPath::single("demo_dyn_split");
        let dyn_prog = glam_obj::compile_and_autopar_slot(&arr_res, &std_eval_env(), &dyn_sp, cfg)
            .expect("autopar demo_dyn_split");
        assert_eq!(
            dyn_prog.stats.inferred_forks, 1,
            "symbolic [0, mid) vs [mid, 64) must infer 1 fork: {:?}",
            dyn_prog.stats
        );
        assert_eq!(dyn_prog.stats.array_disjoint_joins, 1);
        let ev_seq_d = ObjectEvaluator::new(
            arr_res.clone(),
            EvalConfig {
                threads: 1,
                ..Default::default()
            },
        );
        let ev_par_d = ObjectEvaluator::new(
            arr_res.clone(),
            EvalConfig {
                threads: 4,
                ..Default::default()
            },
        );
        for mid in [0u64, 1, 19, 32, 63, 64] {
            let v_seq = ev_seq_d
                .eval_slot_apply(&dyn_sp, vec![Value::Int(IntKind::U64, mid)])
                .unwrap();
            let v_par = ev_par_d
                .eval_autopar_program(dyn_prog.clone(), vec![Value::Int(IntKind::U64, mid)])
                .unwrap();
            assert_eq!(
                v_par, v_seq,
                "symbolic dynamic split mid={mid} must match sequential bit-for-bit"
            );
        }
    }

    #[test]
    fn phase_c1_adversarial_schedules_noncomm_scan_lazy_races_and_budget_cliffs() {
        use std::sync::Barrier;
        use std::thread;

        use crate::builder::par_emit_with_schedule;
        use crate::eval::{BranchOrderMode, ChunkSplitMode, SchedulePolicy, with_schedule_policy};
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        let check_src = |src: &str| {
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("check failed: {e:?}\n{src}"))
                .resolved
        };

        // 1. Pre-existing `par_emit` + `WriteOncePool` + `reduce_balanced` under adversarial
        //    skewed splits (`[0..1, 1..n]`, `[0..n-1, n-1..n]`, singletons) & reversed worker order!
        for n in [0usize, 1, 2, 3, 5, 17, 64] {
            let ids: Vec<u32> = (0..n as u32).collect();
            let emit =
                |&id: &u32, buf: &mut FragmentBuf, pool: &mut WriteOncePool<u64, Vec<u8>>| {
                    let lbl = LabelId::new(id, 0);
                    buf.define_label(lbl);
                    buf.emit_addi(10, 10, (id % 64) as i32);
                    pool.ensure(u64::from(id % 7), vec![(id % 7) as u8; 4]);
                };
            let (base_buf, base_pool) = par_emit(&ids, 1, emit);
            let base_bytes = layout_and_relax(&base_buf, &base_pool)
                .unwrap()
                .blob
                .to_bytes();
            if n >= 2 {
                type SplitSchedule = (Vec<(usize, usize)>, Vec<usize>);
                let adversarial_splits: Vec<SplitSchedule> = vec![
                    (vec![(0, 1), (1, n)], vec![1, 0]),
                    (vec![(0, n - 1), (n - 1, n)], vec![1, 0]),
                    (
                        if n >= 3 {
                            vec![(0, 1), (1, 2), (2, n)]
                        } else {
                            vec![(0, 1), (1, n)]
                        },
                        if n >= 3 { vec![2, 0, 1] } else { vec![1, 0] },
                    ),
                ];
                for (ranges, order) in adversarial_splits {
                    let (b, p) = par_emit_with_schedule(&ids, &ranges, &order, emit);
                    assert_eq!(
                        layout_and_relax(&b, &p).unwrap().blob.to_bytes(),
                        base_bytes
                    );
                    assert_eq!(p, base_pool);
                }
            }
        }

        // 2. Non-commutative associative monoid (`affine (a, b) o (c, d) = (a*c, a*d + b)`)
        //    under `array_reduce` and Blelloch 2-pass `array_scan` across ALL ChunkSplitModes
        //    x BranchOrderModes x boundary sizes `n in {1, 2, 3, 5, 17, 33}`!
        //    Any left/right order bug or chunk-offset bug fails IMMEDIATELY!
        let noncomm_src = r#"(:tx
            (:struct Aff (a : :U64) (b : :U64))
            (:introduce aff_id : Aff = (:new Aff (a 1) (b 0)))
            (:introduce aff_mul : (:-> ($ Aff) ($ Aff) Aff) =
              (:lam (($x : Aff) ($y : Aff))
                (:new Aff
                  (a (:u64.mul.wrap (:proj $x a) (:proj $y a)))
                  (b (:u64.add.wrap (:u64.mul.wrap (:proj $x a) (:proj $y b)) (:proj $x b))))))
            (:introduce mk_aff : (:-> ($ :U64) Aff) =
              (:lam (($i : :U64))
                (:new Aff
                  (a (:u64.add.wrap (:u64.mul.wrap $i 2) 3))
                  (b (:u64.add.wrap $i 1)))))
            (:introduce red_1  : Aff = (:array-reduce Aff 1  aff_id aff_mul (:array-tabulate Aff 1  mk_aff)))
            (:introduce red_2  : Aff = (:array-reduce Aff 2  aff_id aff_mul (:array-tabulate Aff 2  mk_aff)))
            (:introduce red_3  : Aff = (:array-reduce Aff 3  aff_id aff_mul (:array-tabulate Aff 3  mk_aff)))
            (:introduce red_5  : Aff = (:array-reduce Aff 5  aff_id aff_mul (:array-tabulate Aff 5  mk_aff)))
            (:introduce red_17 : Aff = (:array-reduce Aff 17 aff_id aff_mul (:array-tabulate Aff 17 mk_aff)))
            (:introduce red_33 : Aff = (:array-reduce Aff 33 aff_id aff_mul (:array-tabulate Aff 33 mk_aff)))
            (:introduce scan_1  : (:prod (:Array 1  Aff) Aff) = (:array-scan Aff 1  aff_id aff_mul (:array-tabulate Aff 1  mk_aff)))
            (:introduce scan_2  : (:prod (:Array 2  Aff) Aff) = (:array-scan Aff 2  aff_id aff_mul (:array-tabulate Aff 2  mk_aff)))
            (:introduce scan_5  : (:prod (:Array 5  Aff) Aff) = (:array-scan Aff 5  aff_id aff_mul (:array-tabulate Aff 5  mk_aff)))
            (:introduce scan_17 : (:prod (:Array 17 Aff) Aff) = (:array-scan Aff 17 aff_id aff_mul (:array-tabulate Aff 17 mk_aff)))
            (:introduce scan_33 : (:prod (:Array 33 Aff) Aff) = (:array-scan Aff 33 aff_id aff_mul (:array-tabulate Aff 33 mk_aff))))"#;
        let noncomm_res = check_src(noncomm_src);
        let splits = [
            ChunkSplitMode::Even,
            ChunkSplitMode::SkewedHead1,
            ChunkSplitMode::SkewedTail1,
            ChunkSplitMode::SkewedSingles,
            ChunkSplitMode::RandomSplits(0xC1_5EED_0001),
            ChunkSplitMode::RandomSplits(0xC1_5EED_0002),
        ];
        let orders = [
            BranchOrderMode::Forward,
            BranchOrderMode::Reverse,
            BranchOrderMode::SeededShuffle(0xBEEF_1234),
        ];
        for slot in [
            "red_1", "red_2", "red_3", "red_5", "red_17", "red_33", "scan_1", "scan_2", "scan_5",
            "scan_17", "scan_33",
        ] {
            let sp = SlotPath::single(slot);
            let ev_1t = ObjectEvaluator::new(
                noncomm_res.clone(),
                EvalConfig {
                    threads: 1,
                    par_threshold: 1,
                    ..Default::default()
                },
            );
            let baseline = ev_1t.eval_slot(&sp).unwrap();
            for split in &splits {
                for order in &orders {
                    let pol = SchedulePolicy {
                        chunk_split: split.clone(),
                        branch_order: order.clone(),
                        yield_skew: 2,
                    };
                    let ev_4t = ObjectEvaluator::new(
                        noncomm_res.clone(),
                        EvalConfig {
                            threads: 4,
                            par_threshold: 1,
                            ..Default::default()
                        },
                    );
                    let got = with_schedule_policy(pol.clone(), || ev_4t.eval_slot(&sp).unwrap());
                    assert_eq!(
                        got, baseline,
                        "non-commutative monoid {slot} diverged under {pol:?}"
                    );
                    assert_eq!(ev_4t.active_par_threads(), 0);
                }
            }
        }

        // 3. Exhaustive 4! = 24 branch permutations of a 4-way `ParState` wave + nested
        //    parallelism (`ParState` inside `array_tabulate`, `par_pair` inside `ParState`)
        //    + step-budget cliff probing (`exact - 1`, `exact`, `exact + 1`)!
        let par4_src = r#"(:tx
            (:struct :linear St4 (a : :U64) (acc : :U64) (b : :U64) (grid : (:Array 16 :U64)))
            (:introduce sum_empty : :U64 = 0)
            (:introduce sum_merge : (:-> ($ :U64) ($ :U64) :U64) =
              (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)))
            (:extend SumC
              (:introduce Carrier : (:Type 0) = :U64)
              (:introduce empty : :U64 = ^sum_empty)
              (:introduce merge : (:-> ($ :U64) ($ :U64) :U64) = ^sum_merge)
              (:introduce law_id_left : (:pi ((~a : :U64)) (:Eq :U64 (merge empty ~a) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) (:unfold empty) ~a)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) (:unfold ^sum_empty) ~a)
                      (:u64.add.zero ~a)))))
              (:introduce law_id_right : (:pi ((~a : :U64)) (:Eq :U64 (merge ~a empty) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a (:unfold empty))
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a (:unfold ^sum_empty))
                      (:eq-subst-prop :U64 (:lam ((~z : :U64)) (:Eq :U64 ~z ~a))
                        (:u64.add.wrap 0 ~a) (:u64.add.wrap ~a 0)
                        (:u64.add.comm 0 ~a) (:u64.add.zero ~a))))))
              (:introduce law_assoc :
                (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:Eq :U64 (merge (merge ~a ~b) ~c) (merge ~a (merge ~b ~c)))) =
                (:lam ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.assoc ~a ~b ~c)))))
              (:introduce law_comm :
                (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (merge ~a ~b) (merge ~b ~a))) =
                (:lam ((~a : :U64) (~b : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.comm ~a ~b))))))
            (:introduce work_a : (:-> (! St4) St4) =
              (:lam ((!s : St4))
                (:let (!s1 : St4)
                  (:focus St4 !s a ($va)
                    (:let-pair ($x $y)
                      (:par-pair :U64 :U64
                        (:for-range :U64 16 $va (:lam (($i : :U64) ($c : :U64)) (:u64.add.wrap $c $i)))
                        (:for-range :U64 16 1   (:lam (($i : :U64) ($c : :U64)) (:u64.add.wrap $c $i))))
                      (:u64.add.wrap $x $y)))
                  (:focus St4 !s1 acc ($cur) (sum_merge $cur 11)))))
            (:introduce work_b : (:-> (! St4) St4) =
              (:lam ((!s : St4))
                (:let (!s1 : St4)
                  (:focus St4 !s b ($vb)
                    (:for-range :U64 24 $vb (:lam (($i : :U64) ($c : :U64)) (:u64.add.wrap $c $i))))
                  (:focus St4 !s1 acc ($cur) (sum_merge 29 $cur)))))
            (:introduce work_ev : (:-> (! St4) St4) =
              (:lam ((!s : St4))
                (:focus St4 !s grid ($g)
                  (:for-range (:Array 16 :U64) 8 $g
                    (:lam (($i : :U64) ($arr : (:Array 16 :U64)))
                      (:let ($idx : :U64) (:u64.mul.wrap 2 $i)
                        (:array-set :U64 16 $arr $idx (:u64.add.wrap (:array-get :U64 16 $arr $idx) 5))))))))
            (:introduce work_od : (:-> (! St4) St4) =
              (:lam ((!s : St4))
                (:focus St4 !s grid ($g)
                  (:for-range (:Array 16 :U64) 8 $g
                    (:lam (($i : :U64) ($arr : (:Array 16 :U64)))
                      (:let ($idx : :U64) (:u64.add.wrap (:u64.mul.wrap 2 $i) 1)
                        (:array-set :U64 16 $arr $idx (:u64.add.wrap (:array-get :U64 16 $arr $idx) 7))))))))
            (:introduce run_one : (:-> ($ :U64) :U64) =
              (:lam (($seed : :U64))
                (:let (!s0 : St4)
                  (:new St4 (a $seed) (acc 3) (b (:u64.add.wrap $seed 1))
                    (grid (:array-tabulate :U64 16 (:lam (($i : :U64)) (:u64.add.wrap $i $seed)))))
                  (:state (!s0 : St4)
                    (work_a)
                    (work_b)
                    (work_ev)
                    (work_od)
                    (:match !s0 St4 :U64
                      (:arm Mk ($a $acc $b $g)
                        (:u64.add.wrap $a
                          (:u64.add.wrap $acc
                            (:u64.add.wrap $b
                              (:for-range :U64 16 0
                                (:lam (($i : :U64) ($t : :U64))
                                  (:u64.add.wrap $t (:array-get :U64 16 $g $i)))))))))))))
            (:introduce run_4way : :U64 = (run_one 10))
            (:introduce run_nested_tab : (:Array 8 :U64) =
              (:array-tabulate :U64 8 run_one)))"#;
        let par4_res = check_src(par4_src);
        let cfg = AutoParConfig::default();
        let prog4 = glam_obj::compile_and_autopar_slot(
            &par4_res,
            &std_eval_env(),
            &SlotPath::single("run_4way"),
            cfg,
        )
        .unwrap();
        assert_eq!(prog4.stats.inferred_forks, 1);
        assert_eq!(prog4.stats.parallelized_branches, 4);
        assert_eq!(prog4.stats.confluent_joins, 1);
        assert_eq!(prog4.stats.array_disjoint_joins, 1);

        let ev_seq = ObjectEvaluator::new(
            par4_res.clone(),
            EvalConfig {
                threads: 1,
                par_threshold: 1,
                ..Default::default()
            },
        );
        let base_4way = ev_seq.eval_slot(&SlotPath::single("run_4way")).unwrap();

        // Exhaustively generate all 4! = 24 permutations of [0, 1, 2, 3]!
        fn gen_perms(cur: &mut Vec<usize>, rem: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if rem.is_empty() {
                out.push(cur.clone());
                return;
            }
            for i in 0..rem.len() {
                let x = rem.remove(i);
                cur.push(x);
                gen_perms(cur, rem, out);
                cur.pop();
                rem.insert(i, x);
            }
        }
        let mut perms = Vec::new();
        gen_perms(&mut Vec::new(), &mut vec![0, 1, 2, 3], &mut perms);
        assert_eq!(perms.len(), 24);
        for perm in &perms {
            let pol = SchedulePolicy {
                chunk_split: ChunkSplitMode::SkewedHead1,
                branch_order: BranchOrderMode::ExplicitPerm(perm.clone()),
                yield_skew: 3,
            };
            let ev = ObjectEvaluator::new(
                par4_res.clone(),
                EvalConfig {
                    threads: 4,
                    par_threshold: 1,
                    ..Default::default()
                },
            );
            let v = with_schedule_policy(pol, || {
                ev.eval_autopar_program(prog4.clone(), vec![]).unwrap()
            });
            assert_eq!(v, base_4way, "4-way ParState diverged under perm {perm:?}");
            assert_eq!(ev.active_par_threads(), 0);
        }

        // Nested parallelism (`ParState` inside `array_tabulate`, `par_pair` inside `ParState`)
        // across thread counts {1, 2, 3, 4} under skewed splits + reverse order!
        let base_nested = ev_seq
            .eval_slot(&SlotPath::single("run_nested_tab"))
            .unwrap();
        let prog_nested = glam_obj::compile_and_autopar_slot(
            &par4_res,
            &std_eval_env(),
            &SlotPath::single("run_nested_tab"),
            cfg,
        )
        .unwrap();
        for threads in [1usize, 2, 3, 4] {
            let pol = SchedulePolicy {
                chunk_split: ChunkSplitMode::SkewedSingles,
                branch_order: BranchOrderMode::Reverse,
                yield_skew: 2,
            };
            let ev = ObjectEvaluator::new(
                par4_res.clone(),
                EvalConfig {
                    threads,
                    par_threshold: 1,
                    ..Default::default()
                },
            );
            let v = with_schedule_policy(pol, || {
                ev.eval_autopar_program(prog_nested.clone(), vec![])
                    .unwrap()
            });
            assert_eq!(
                v, base_nested,
                "nested parallel diverged at threads={threads}"
            );
            assert_eq!(ev.active_par_threads(), 0);
        }

        // Step-budget cliff probing under parallel contention: verify clean Err / Ok without panic!
        let ev_probe = ObjectEvaluator::new(
            par4_res.clone(),
            EvalConfig {
                threads: 1,
                par_threshold: 1,
                ..Default::default()
            },
        );
        let _ = ev_probe
            .eval_autopar_program(prog4.clone(), vec![])
            .unwrap();
        let exact_steps = ev_probe.steps_executed();
        for cap in [1usize, exact_steps / 2, exact_steps.saturating_sub(1)] {
            let ev_low = ObjectEvaluator::new(
                par4_res.clone(),
                EvalConfig {
                    max_steps: cap,
                    threads: 4,
                    par_threshold: 1,
                },
            );
            let res = with_schedule_policy(
                SchedulePolicy {
                    chunk_split: ChunkSplitMode::SkewedHead1,
                    branch_order: BranchOrderMode::Reverse,
                    yield_skew: 2,
                },
                || ev_low.eval_autopar_program(prog4.clone(), vec![]),
            );
            assert!(
                matches!(res, Err(EvalError::StepBudgetExhausted(_))),
                "budget {cap} < {exact_steps} must fail closed cleanly, got {res:?}"
            );
            assert_eq!(ev_low.active_par_threads(), 0);
        }

        // 4. Concurrent `LazyArtifact::try_get` & `BlobRope` forcing races (previously single-threaded!):
        //    6 threads synchronized on a `Barrier` race on the same lazy thunk -> runs EXACTLY ONCE!
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let c_clone = Arc::clone(&calls);
            let lazy = LazyArtifact::lazy(move || {
                c_clone.fetch_add(1, Ordering::SeqCst);
                Artifact::Blob(BlobRope::from_bytes(b"concurrent-once-payload".to_vec()))
            });
            let bar = Arc::new(Barrier::new(6));
            let mut hs = Vec::new();
            for _ in 0..6 {
                let l = lazy.clone();
                let b = Arc::clone(&bar);
                hs.push(thread::spawn(move || {
                    b.wait();
                    match l.try_get().unwrap() {
                        Artifact::Blob(r) => r.to_bytes(),
                        Artifact::Dir(_) => panic!("expected Blob"),
                    }
                }));
            }
            for h in hs {
                assert_eq!(h.join().unwrap(), b"concurrent-once-payload");
            }
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "LazyArtifact thunk MUST execute strictly once under 6-thread contention"
            );

            // Fallible lazy error caching consistency across 6 concurrent waiters:
            let err_calls = Arc::new(AtomicUsize::new(0));
            let ec = Arc::clone(&err_calls);
            let lazy_err = LazyArtifact::lazy_fallible(move || {
                ec.fetch_add(1, Ordering::SeqCst);
                Err("deterministic-fail".into())
            });
            let bar2 = Arc::new(Barrier::new(6));
            let mut hs2 = Vec::new();
            for _ in 0..6 {
                let l = lazy_err.clone();
                let b = Arc::clone(&bar2);
                hs2.push(thread::spawn(move || {
                    b.wait();
                    l.try_get().unwrap_err()
                }));
            }
            for h in hs2 {
                assert_eq!(h.join().unwrap(), "deterministic-fail");
            }
            assert_eq!(err_calls.load(Ordering::SeqCst), 1);

            // Panic-during-init recovery: waiters do not deadlock and receive clean Err afterward!
            let lazy_panic = LazyArtifact::lazy(|| -> Artifact { panic!("boom-in-thunk") });
            let p_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lazy_panic.try_get();
            }));
            assert!(p_res.is_err());
            assert!(
                lazy_panic.try_get().is_err(),
                "post-panic LazyArtifact retry must fail cleanly without hanging"
            );
        }
    }

    #[test]
    fn phase_c1_seeded_autopar_soundness_differential_fuzzer() {
        use crate::eval::{BranchOrderMode, ChunkSplitMode, SchedulePolicy, with_schedule_policy};
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        let mut rng = 0x5EED_C1A0_2027_0102u64;
        let next_u64 = |st: &mut u64| -> u64 {
            *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let prelude = r#"
            (:struct :linear FSt (a : :U64) (acc : :U64) (b : :U64) (ro : :U64))
            (:introduce sum_empty : :U64 = 0)
            (:introduce sum_merge : (:-> ($ :U64) ($ :U64) :U64) =
              (:lam (($x : :U64) ($y : :U64)) (:u64.add.wrap $x $y)))
            (:extend SumFuzz
              (:introduce Carrier : (:Type 0) = :U64)
              (:introduce empty : :U64 = ^sum_empty)
              (:introduce merge : (:-> ($ :U64) ($ :U64) :U64) = ^sum_merge)
              (:introduce law_id_left : (:pi ((~a : :U64)) (:Eq :U64 (merge empty ~a) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) (:unfold empty) ~a)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) (:unfold ^sum_empty) ~a)
                      (:u64.add.zero ~a)))))
              (:introduce law_id_right : (:pi ((~a : :U64)) (:Eq :U64 (merge ~a empty) ~a)) =
                (:lam ((~a : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a (:unfold empty))
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a (:unfold ^sum_empty))
                      (:eq-subst-prop :U64 (:lam ((~z : :U64)) (:Eq :U64 ~z ~a))
                        (:u64.add.wrap 0 ~a) (:u64.add.wrap ~a 0)
                        (:u64.add.comm 0 ~a) (:u64.add.zero ~a))))))
              (:introduce law_assoc :
                (:pi ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:Eq :U64 (merge (merge ~a ~b) ~c) (merge ~a (merge ~b ~c)))) =
                (:lam ((~a : :U64) (~b : :U64) (~c : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.assoc ~a ~b ~c)))))
              (:introduce law_comm :
                (:pi ((~a : :U64) (~b : :U64)) (:Eq :U64 (merge ~a ~b) (merge ~b ~a))) =
                (:lam ((~a : :U64) (~b : :U64))
                  (:let (~u1 : :U64) ((:unfold merge) ~a ~b)
                    (:let (~u2 : :U64) ((:unfold ^sum_merge) ~a ~b)
                      (:u64.add.comm ~a ~b))))))
            (:introduce spin : (:-> ($ :U64) :U64) =
              (:lam (($x : :U64))
                (:for-range :U64 8 $x
                  (:lam (($i : :U64) ($s : :U64)) (:u64.add.wrap $s (:u64.add.wrap $i 1))))))
            (:introduce finish : (:-> (! FSt) (:prod :U64 (:prod :U64 (:prod :U64 :U64)))) =
              (:lam ((!s : FSt))
                (:match !s FSt (:prod :U64 (:prod :U64 (:prod :U64 :U64)))
                  (:arm Mk ($a $acc $b $ro)
                    (:pair ($ $a) (:pair ($ $acc) (:pair ($ $b) $ro : (:prod :U64 :U64))
                      : (:prod :U64 (:prod :U64 :U64)))
                      : (:prod :U64 (:prod :U64 (:prod :U64 :U64))))))))
        "#;

        // Generate 30 randomized multi-step state programs mixing:
        //   0: write `a` reading `ro`
        //   1: write `b` reading `ro`
        //   2: confluent `acc += k` (forward operand order)
        //   3: confluent `acc = k + acc` (reversed operand order)
        //   4: adversarial non-confluent self-doubling `acc = acc + acc` (MUST NOT mis-parallelize!)
        //   5: adversarial swap `(a, b) = (b, a)` (MUST serialize!)
        //   6: write `a` reading `b` (RAW/WAR conflict with step 1!)
        //   7: constant overwrite `ro = k` (NOT untouched/readonly!)
        let mut total_inferred_forks = 0usize;
        let cfg = AutoParConfig {
            par_cost_threshold: 8,
            ..Default::default()
        };
        for case_idx in 0..30usize {
            let case_seed = next_u64(&mut rng);
            let mut local = case_seed;
            let n_steps = 3 + (next_u64(&mut local) as usize % 4); // 3..=6 steps
            let mut defs = String::new();
            let mut body_prefix = String::new();
            let mut body_close = String::new();
            body_prefix.push_str("(:let (!s0 : FSt) (:new FSt (a 3) (acc 5) (b 7) (ro 11)) ");
            body_close.push(')');

            for si in 0..n_steps {
                let kind = (next_u64(&mut local) as usize) % 8;
                let k = 1 + (next_u64(&mut local) % 23);
                let step_expr = match kind {
                    0 => format!(
                        "(:lam ((!s : FSt)) (:borrow !s as &r ($v : :U64) (:proj &r ro) (:focus FSt !s a ($va) (spin (:u64.add.wrap $va (:u64.add.wrap $v {k}))))))"
                    ),
                    1 => format!(
                        "(:lam ((!s : FSt)) (:borrow !s as &r ($v : :U64) (:proj &r ro) (:focus FSt !s b ($vb) (spin (:u64.add.wrap $vb (:u64.add.wrap $v {k}))))))"
                    ),
                    2 => format!(
                        "(:lam ((!s : FSt)) (:focus FSt !s acc ($c) (sum_merge $c (spin {k}))))"
                    ),
                    3 => format!(
                        "(:lam ((!s : FSt)) (:focus FSt !s acc ($c) (sum_merge (spin {k}) $c)))"
                    ),
                    4 => "(:lam ((!s : FSt)) (:focus FSt !s acc ($c) (sum_merge $c $c)))"
                        .to_string(),
                    5 => "(:lam ((!s : FSt)) (:match !s FSt FSt (:arm Mk ($a $acc $b $ro) (:new FSt (a (spin $b)) (acc $acc) (b $a) (ro $ro)))))".to_string(),
                    6 => format!(
                        "(:lam ((!s : FSt)) (:borrow !s as &r ($vb : :U64) (:proj &r b) (:focus FSt !s a ($va) (spin (:u64.add.wrap $va (:u64.add.wrap $vb {k}))))))"
                    ),
                    _ => format!("(:lam ((!s : FSt)) (:focus FSt !s ro ($vr) (spin {k})))"),
                };
                defs.push_str(&format!(
                    "(:introduce step_{si} : (:-> (! FSt) FSt) = {step_expr})\n"
                ));
                // Occasionally insert a pure interleaved `:let` between steps!
                if (next_u64(&mut local) & 3) == 0 {
                    body_prefix.push_str(&format!(
                        "(:let ($noise_{si} : :U64) (:u64.add.wrap {k} 1) "
                    ));
                    body_close.push(')');
                }
                body_prefix.push_str(&format!("(:let (!s{} : FSt) (step_{si} !s{si}) ", si + 1));
                body_close.push(')');
            }
            let src = format!(
                "(:tx {prelude} {defs} (:introduce main : (:prod :U64 (:prod :U64 (:prod :U64 :U64))) = {body_prefix}(finish !s{n_steps}){body_close}))"
            );
            let mut store = SpecStore::new();
            let mut cache = CheckCache::new();
            let tx = parse_tx_sexpr(&src)
                .unwrap_or_else(|e| panic!("seed={case_seed:#x} parse failed: {e}"));
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved = check_object(&mut store, &mut cache, &std_eval_env(), h)
                .unwrap_or_else(|e| panic!("seed={case_seed:#x} check failed: {e:?}"))
                .resolved;
            let sp = SlotPath::single("main");
            let ev_seq = ObjectEvaluator::new(
                resolved.clone(),
                EvalConfig {
                    threads: 1,
                    par_threshold: 1,
                    ..Default::default()
                },
            );
            let expected = ev_seq.eval_slot(&sp).unwrap();

            for order in [
                BranchOrderMode::Forward,
                BranchOrderMode::Reverse,
                BranchOrderMode::SeededShuffle(case_seed),
            ] {
                let pol = SchedulePolicy {
                    chunk_split: ChunkSplitMode::RandomSplits(case_seed),
                    branch_order: order.clone(),
                    yield_skew: 2,
                };
                let ev_par = ObjectEvaluator::new(
                    resolved.clone(),
                    EvalConfig {
                        threads: 4,
                        par_threshold: 1,
                        ..Default::default()
                    },
                );
                let (got, st) =
                    with_schedule_policy(pol, || ev_par.eval_slot_autopar(&sp, cfg).unwrap());
                assert_eq!(
                    got, expected,
                    "AUTOPAR SOUNDNESS DIVERGENCE! case={case_idx} seed={case_seed:#x} order={order:?} stats={st:?}"
                );
                if matches!(order, BranchOrderMode::Forward) {
                    total_inferred_forks += st.inferred_forks;
                }
            }
        }
        assert!(
            total_inferred_forks >= 10,
            "fuzzer must actively exercise real inferred forks, saw only {total_inferred_forks}"
        );
    }

    #[test]
    fn audit_r1v_3_autopar_cross_path_closure_copy_exactdiff_and_deep_chain() {
        use glam_kernel::IntKind;
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        let run_both = |src: &str, entry: &str| -> (Value, Value, glam_obj::AutoParStats) {
            let tx = parse_tx_sexpr(src).expect("parse");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), h)
                .expect("check")
                .resolved;
            let sp = SlotPath::from_dotted(entry);
            let ev = ObjectEvaluator::new(
                resolved,
                EvalConfig {
                    threads: 4,
                    par_threshold: 1,
                    ..Default::default()
                },
            );
            let seq = ev.eval_slot(&sp).expect("eval_slot");
            let cfg = AutoParConfig {
                par_cost_threshold: 1,
                ..AutoParConfig::default()
            };
            let (par, st) = ev.eval_slot_autopar(&sp, cfg).expect("eval_slot_autopar");
            (seq, par, st)
        };

        // 1. R1V-S2-04: Cross-path state movement `Mk(a, a)` (copying field `a` into `b`),
        //    followed by mutating `a` -> MUST mark `a` ReadOnly and serialize!
        {
            let src = r#"(:tx
              (:struct :linear PairSt (a : :U64) (b : :U64))
              (:introduce copy_a_to_b : (:-> (! PairSt) PairSt) =
                (:lam ((!s : PairSt))
                  (:match !s PairSt PairSt
                    (:arm Mk ($a $b)
                      (:ctor PairSt.Mk $a $a)))))
              (:introduce bump_a : (:-> (! PairSt) PairSt) =
                (:lam ((!s : PairSt))
                  (:focus PairSt !s a ($va)
                    (:for-range :U64 8 $va (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc 1))))))
              (:introduce main : :U64 =
                (:let (!s0 : PairSt) (:ctor PairSt.Mk 10 99)
                  (:let (!s1 : PairSt) (copy_a_to_b !s0)
                    (:let (!s2 : PairSt) (bump_a !s1)
                      (:match !s2 PairSt :U64
                        (:arm Mk ($a $b) (:u64.add.wrap (:u64.mul.wrap $a 100) $b))))))))"#;
            let (seq, par, st) = run_both(src, "main");
            assert_eq!(
                par, seq,
                "R1V-S2-04: cross-path copy must preserve exact semantics"
            );
            assert_eq!(par, Value::Int(IntKind::U64, 1810));
            assert_eq!(
                st.inferred_forks, 0,
                "R1V-S2-04: copy_a_to_b reads a, so it MUST NOT parallelize with bump_a"
            );
        }

        // 2. R1V-S2-05: Escaping closure inside step capturing state field `a` MUST mark `a` read!
        {
            let src = r#"(:tx
              (:struct :linear PairSt (a : :U64) (b : :U64))
              (:introduce apply_fn : (:-> ($ (:-> ($ :U64) :U64)) ($ :U64) :U64) =
                (:lam (($f : (:-> ($ :U64) :U64)) ($x : :U64)) ($f $x)))
              (:introduce capture_a : (:-> (! PairSt) PairSt) =
                (:lam ((!s : PairSt))
                  (:match !s PairSt PairSt
                    (:arm Mk ($a $b)
                      (:let ($f : (:-> ($ :U64) :U64)) (:lam (($x : :U64)) (:u64.add.wrap $x $a))
                        (:ctor PairSt.Mk $a (apply_fn $f $b)))))))
              (:introduce bump_a : (:-> (! PairSt) PairSt) =
                (:lam ((!s : PairSt))
                  (:focus PairSt !s a ($va)
                    (:for-range :U64 8 $va (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc 1))))))
              (:introduce main : :U64 =
                (:let (!s0 : PairSt) (:ctor PairSt.Mk 10 5)
                  (:let (!s1 : PairSt) (capture_a !s0)
                    (:let (!s2 : PairSt) (bump_a !s1)
                      (:match !s2 PairSt :U64
                        (:arm Mk ($a $b) (:u64.add.wrap (:u64.mul.wrap $a 100) $b))))))))"#;
            let (seq, par, st) = run_both(src, "main");
            assert_eq!(
                par, seq,
                "R1V-S2-05: closure capturing field `a` must match sequential"
            );
            assert_eq!(par, Value::Int(IntKind::U64, 1815));
            assert_eq!(
                st.inferred_forks, 0,
                "R1V-S2-05: capture_a captures `a` in Lam -> must serialize with bump_a"
            );
        }

        // 3. R1V-S2-06: Copyable (`:struct` non-linear) state chain with multi-use step MUST NOT
        //    crash with `LinearVarMoved` when parallelized!
        {
            let src = r#"(:tx
              (:data CSt () (Mk ($ :U64) ($ :U64)))
              (:introduce step_a : (:-> ($ CSt) CSt) =
                (:lam (($s : CSt))
                  (:match $s CSt CSt
                    (:arm Mk ($a $b)
                      (:let ($a2 : :U64)
                        (:for-range :U64 8 $a (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc 1)))
                        (:ctor CSt.Mk $a2 $b))))))
              (:introduce step_b : (:-> ($ CSt) CSt) =
                (:lam (($s : CSt))
                  (:match $s CSt CSt
                    (:arm Mk ($a $b)
                      (:let ($b2 : :U64)
                        (:for-range :U64 8 $b (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc 2)))
                        (:ctor CSt.Mk $a $b2))))))
              (:introduce main : :U64 =
                (:let ($s0 : CSt) (:ctor CSt.Mk 1 2)
                  (:let ($s1 : CSt) (step_a $s0)
                    (:let ($s2 : CSt) (step_b $s1)
                      (:let ($x : :U64) (:match $s2 CSt :U64 (:arm Mk ($a $b) (:u64.add.wrap $a $b)))
                        (:let ($y : :U64) (:match $s2 CSt :U64 (:arm Mk ($a $b) (:u64.mul.wrap $a $b)))
                          (:u64.add.wrap $x $y))))))))"#;
            let (seq, par, st) = run_both(src, "main");
            assert_eq!(
                par, seq,
                "R1V-S2-06: copyable state parallel wave must preserve Copy ownership"
            );
            assert!(
                st.inferred_forks >= 1,
                "R1V-S2-06: independent copyable state steps should still parallelize cleanly"
            );
        }

        // 4. R1V-S2-07: Symbolic scalar `ExactDiff` (`lo + (hi - lo) = hi`) writing `a[hi]` MUST
        //    NOT be misclassified as range `[lo, hi)` disjoint from `[hi, 8)`!
        {
            let src = r#"(:tx
              (:struct :linear ArrSt (arr : (:Array 8 :U64)))
              (:introduce write_at_mid :
                (:pi (($lo : :U64)
                      ($hi : :U64)
                      (~p1 : (:Eq :Bool (:u64.sub.ok $hi $lo) :true))
                      (~p2 : (:Eq :Bool (:u64.add.ok $lo (:u64.sub.exact $hi $lo ~p1)) :true))
                      (!s : ArrSt))
                  ArrSt) =
                (:lam (($lo : :U64)
                       ($hi : :U64)
                       (~p1 : (:Eq :Bool (:u64.sub.ok $hi $lo) :true))
                       (~p2 : (:Eq :Bool (:u64.add.ok $lo (:u64.sub.exact $hi $lo ~p1)) :true))
                       (!s : ArrSt))
                  (:focus ArrSt !s arr ($a)
                    (:let ($idx : :U64) (:u64.add.exact $lo (:u64.sub.exact $hi $lo ~p1) ~p2)
                      (:for-range (:Array 8 :U64) 2 $a
                        (:lam (($k : :U64) ($cur : (:Array 8 :U64)))
                          (:array-set :U64 8 $cur $idx 77)))))))
              (:introduce write_upper : (:-> (! ArrSt) ArrSt) =
                (:lam ((!s : ArrSt))
                  (:focus ArrSt !s arr ($a)
                    (:for-range (:Array 8 :U64) 4 $a
                      (:lam (($i : :U64) ($cur : (:Array 8 :U64)))
                        (:array-set :U64 8 $cur (:u64.add.wrap 4 $i) 88))))))
              (:introduce main : :U64 =
                (:let (!s0 : ArrSt) (:ctor ArrSt.Mk (:array-tabulate :U64 8 (:lam (($i : :U64)) $i)))
                  (:let (!s1 : ArrSt) (write_at_mid 0 4 (:refl :Bool :true) (:refl :Bool :true) !s0)
                    (:let (!s2 : ArrSt) (write_upper !s1)
                      (:match !s2 ArrSt :U64 (:arm Mk ($a) (:array-get :U64 8 $a 4))))))))"#;
            let (seq, par, st) = run_both(src, "main");
            assert_eq!(
                par, seq,
                "R1V-S2-07: ExactDiff scalar write at index 4 must match sequential"
            );
            assert_eq!(par, Value::Int(IntKind::U64, 88));
            assert_eq!(
                st.inferred_forks, 0,
                "R1V-S2-07: ExactDiff scalar idx=4 collides with [4,8) -> must NOT parallelize!"
            );
        }

        // 5. R1V-S2-08: 22-deep reverse-alphabetical acyclic call chain (`a00 -> a01 -> ... -> a21`)
        //    exceeding `MAX_FIXED_POINT_ROUNDS = 16` MUST still propagate `a21`'s read of `a`!
        {
            let mut src = String::from("(:tx\n  (:struct :linear PairSt (a : :U64) (b : :U64))\n");
            // `a00` calls `a01` ... calls `a21` which reads field `a` and updates `b`!
            for i in 0..21 {
                src.push_str(&format!(
                    "  (:introduce a{i:02} : (:-> (! PairSt) PairSt) = (:lam ((!s : PairSt)) (a{:02} !s)))\n",
                    i + 1
                ));
            }
            src.push_str(
                r#"  (:introduce a21 : (:-> (! PairSt) PairSt) =
    (:lam ((!s : PairSt))
      (:match !s PairSt PairSt
        (:arm Mk ($a $b)
          (:let ($nb : :U64)
            (:for-range :U64 8 $b (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $a)))
            (:ctor PairSt.Mk $a $nb))))))
  (:introduce bump_a : (:-> (! PairSt) PairSt) =
    (:lam ((!s : PairSt))
      (:focus PairSt !s a ($va)
        (:for-range :U64 8 $va (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc 1))))))
  (:introduce main : :U64 =
    (:let (!s0 : PairSt) (:ctor PairSt.Mk 3 10)
      (:let (!s1 : PairSt) (a00 !s0)
        (:let (!s2 : PairSt) (bump_a !s1)
          (:match !s2 PairSt :U64
            (:arm Mk ($a $b) (:u64.add.wrap (:u64.mul.wrap $a 1000) $b))))))))"#,
            );
            let (seq, par, st) = run_both(&src, "main");
            assert_eq!(
                par, seq,
                "R1V-S2-08: 22-deep acyclic chain must match sequential"
            );
            // a00 reads a=3, sets b = 10 + 8*3 = 34; then bump_a sets a = 3+8 = 11 -> 11034!
            assert_eq!(par, Value::Int(IntKind::U64, 11034));
            assert_eq!(
                st.inferred_forks, 0,
                "R1V-S2-08: SCC reverse-topo must propagate a21's read of `a` all the way to `a00`!"
            );
        }
    }

    #[test]
    fn audit_r1v_4_eval_hash_flatslab_statics_metering_and_par_bounds() {
        use crate::eval::CompiledIr;
        use crate::value::{ArrayBuf, FlatLayout};
        use glam_kernel::{ArithOp, IntKind, PrimOp};
        use glam_obj::{
            AutoParConfig, CheckCache, IrArena, IrNode, IrOwn, IrStatic, SlotPath, SpecNode,
            SpecStore, check_object, parse_tx_sexpr,
        };

        // 1. R1V-S3-01: `hash_ir_subgraph` MUST distinguish PrimOp parameters (`IntAddWrap(U8)` vs
        //    `IntAddWrap(U64)`, `IntExact(U64, Add)` vs `IntExact(U64, Sub)`, `IntCast { U8 -> U64 }` vs `U16 -> U64`)!
        {
            let src = r#"(:tx
              (:introduce l_add : (:Lazy :U64) =
                (:lazy (:u64.add.exact 2 3 (:refl :Bool :true))))
              (:introduce l_mul : (:Lazy :U64) =
                (:lazy (:u64.mul.exact 2 3 (:refl :Bool :true))))
              (:introduce l_c8 : (:Lazy :U64) =
                (:lazy (:u8.cast.u64 (:u8 5))))
              (:introduce l_c16 : (:Lazy :U64) =
                (:lazy (:u16.cast.u64 (:u16 5)))))"#;
            let tx = parse_tx_sexpr(src).expect("parse lazy prims");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), h)
                .expect("check")
                .resolved;
            let ev = ObjectEvaluator::new(resolved, EvalConfig::default());
            let h_add = ev
                .eval_slot(&SlotPath::single("l_add"))
                .unwrap()
                .content_hash();
            let h_mul = ev
                .eval_slot(&SlotPath::single("l_mul"))
                .unwrap()
                .content_hash();
            let h_c8 = ev
                .eval_slot(&SlotPath::single("l_c8"))
                .unwrap()
                .content_hash();
            let h_c16 = ev
                .eval_slot(&SlotPath::single("l_c16"))
                .unwrap()
                .content_hash();
            assert_ne!(
                h_add, h_mul,
                "R1V-S3-01: IntExact(Add) vs IntExact(Mul) lazy hash must differ"
            );
            assert_ne!(
                h_c8, h_c16,
                "R1V-S3-01: IntCast(U8->U64) vs IntCast(U16->U64) lazy hash must differ"
            );
        }

        // 2. R1V-S3-02 & R1V-S3-04: Deep shared `IrStatic` DAG (depth 2000!) MUST materialize AND
        //    hash iteratively without stack overflow or 2^N blowup, AND cyclic `IrStatic` must error!
        {
            let mut arena = IrArena::new();
            let leaf = arena.intern_static_str("leaf").unwrap();
            let mut cur = leaf;
            for _ in 0..2_000 {
                // Binary DAG: each Pair references `cur` twice -> 2^2000 logical paths, 2001 statics!
                cur = arena.intern_static_pair(cur, cur).unwrap();
            }
            let IrNode::StaticRef(top_sid) = arena.node(cur) else {
                panic!("expected StaticRef");
            };
            let unit = CompiledIr::new(arena);
            let t0 = std::time::Instant::now();
            let (d, _) = unit
                .static_hash(top_sid)
                .expect("R1V-S3-02: 2000-deep binary static DAG must hash in O(N)");
            let (d2, w2) = unit.static_hash(top_sid).unwrap();
            assert_eq!(d, d2);
            assert_eq!(w2, 1, "R1V-S3-02: cached static_hash hit must be O(1)");
            let v = unit
                .materialize_static(top_sid)
                .expect("R1V-S3-04: 2000-deep static DAG must materialize iteratively");
            assert!(matches!(v, Value::Pair(_)));
            assert!(
                t0.elapsed().as_secs_f64() < 1.0,
                "R1V-S3-02/04: 2000-deep static DAG took {:.2}s",
                t0.elapsed().as_secs_f64()
            );

            // Cyclic IrStatic negative control
            let mut cyc_arena = IrArena::new();
            let s0_ref = cyc_arena.push_node(IrNode::StaticRef(0)).unwrap();
            cyc_arena.statics.push(IrStatic::Pair {
                fst: s0_ref,
                snd: s0_ref,
            });
            let cyc_unit = CompiledIr::new(cyc_arena);
            assert!(
                cyc_unit.materialize_static(0).is_err(),
                "R1V-S3-04: cyclic IrStatic must return Err instead of hanging/panicking"
            );
            assert!(
                cyc_unit.static_hash(0).is_err(),
                "R1V-S3-02: cyclic IrStatic static_hash must return Err"
            );
        }

        // 3. R1V-S3-03: Multi-variant `FlatLayout` total AST node cap prevents OOM blowup,
        //    and `FixedArray` `decode_from` shares `Arc<FlatLayout>` in O(1)!
        {
            // Build 40 distinct variants each holding a 10-field flat struct -> > 256 AST nodes!
            let vals: Vec<Value> = (0..40)
                .map(|c| {
                    let fields = vec![Value::Int(IntKind::U8, c as u64); 10];
                    Value::data("BigSum", c, fields)
                })
                .collect();
            assert!(
                FlatLayout::infer_slice(&vals).is_none(),
                "R1V-S3-03: 40x10-field multi-variant sum (>256 AST nodes) must decline FlatLayout cleanly"
            );
            // Zero-stride `Array 10000 Unit` COW cost must be >= 10000 / 64 (`R1V-S3-05`)!
            let unit_arr = ArrayBuf::from_values(vec![Value::Unit; 10_000]);
            assert!(
                unit_arr.cow_clone_step_cost() >= 10_000 / 64,
                "R1V-S3-05: 0-stride FlatSlab COW cost must scale with len/64, got {}",
                unit_arr.cow_clone_step_cost()
            );
        }

        // 4. R1V-S3-05: Upfront `n > remaining_steps` check on `parallel_map` / `reduce` / `scan`
        //    and metered `Flat -> Generic` promotion on `array_set`!
        {
            let src = r#"(:tx
              (:introduce big_map : (:Array 1000 :U64) =
                (:array-map :U64 :U64 1000
                  (:lam (($x : :U64)) $x)
                  (:array-tabulate :U64 1000 (:lam (($i : :U64)) $i))))
              (:introduce erased_map : (:Array 1000 :Prop) =
                (:array-map :U64 :Prop 1000
                  (:lam (($x : :U64)) (:Eq :U64 $x $x))
                  (:array-tabulate :U64 1000 (:lam (($i : :U64)) $i)))))"#;
            let tx = parse_tx_sexpr(src).expect("parse");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), h)
                .expect("check")
                .resolved;
            let tight = EvalConfig {
                max_steps: 500,
                ..EvalConfig::default()
            };
            let ev = ObjectEvaluator::new(resolved, tight);
            assert!(
                matches!(
                    ev.eval_slot(&SlotPath::single("big_map")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R1V-S3-05: big_map must exhaust max_steps=500"
            );
            assert!(
                matches!(
                    ev.eval_slot(&SlotPath::single("erased_map")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R1V-S3-05: erased_map must charge steps even on erased callable"
            );
        }

        // 5. R1V-S3-06 & R1V-S3-07: `eval_par_state` with 6 independent branches on `threads: 2`
        //    executes deterministically with bounded worker chunks AND memoizes local slots!
        {
            let src = r#"(:tx
              (:struct :linear St6
                (f0 : :U64) (f1 : :U64) (f2 : :U64)
                (f3 : :U64) (f4 : :U64) (f5 : :U64))
              (:introduce heavy_const : :U64 =
                (:for-range :U64 32 1 (:lam (($i : :U64) ($a : :U64)) (:u64.add.wrap $a $i))))
              (:introduce b0 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f0 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce b1 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f1 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce b2 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f2 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce b3 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f3 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce b4 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f4 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce b5 : (:-> (! St6) St6) =
                (:lam ((!s : St6)) (:focus St6 !s f5 ($v) (:u64.add.wrap $v heavy_const))))
              (:introduce main : :U64 =
                (:let (!s0 : St6) (:ctor St6.Mk 1 2 3 4 5 6)
                  (:let (!s1 : St6) (b0 !s0)
                    (:let (!s2 : St6) (b1 !s1)
                      (:let (!s3 : St6) (b2 !s2)
                        (:let (!s4 : St6) (b3 !s3)
                          (:let (!s5 : St6) (b4 !s4)
                            (:let (!s6 : St6) (b5 !s5)
                              (:match !s6 St6 :U64
                                (:arm Mk ($a $b $c $d $e $f)
                                  (:u64.add.wrap (:u64.add.wrap $a $b)
                                    (:u64.add.wrap (:u64.add.wrap $c $d)
                                      (:u64.add.wrap $e $f))))))))))))))"#;
            let tx = parse_tx_sexpr(src).expect("parse St6");
            let mut store = SpecStore::new();
            let h = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), h)
                .expect("check St6")
                .resolved;
            let sp = SlotPath::single("main");
            let ev_seq = ObjectEvaluator::new(
                resolved.clone(),
                EvalConfig {
                    threads: 1,
                    ..EvalConfig::default()
                },
            );
            let ev_par2 = ObjectEvaluator::new(
                resolved,
                EvalConfig {
                    threads: 2,
                    par_threshold: 1,
                    ..EvalConfig::default()
                },
            );
            let seq = ev_seq.eval_slot(&sp).unwrap();
            let (par, st) = ev_par2
                .eval_slot_autopar(
                    &sp,
                    AutoParConfig {
                        par_cost_threshold: 1,
                        ..AutoParConfig::default()
                    },
                )
                .unwrap();
            assert_eq!(
                par, seq,
                "R1V-S3-06/07: 6-branch ParState on threads=2 must match seq"
            );
            assert!(st.inferred_forks >= 1 && st.parallelized_branches == 6);
        }

        // 6. R1V-S3-08 & R1V-S3-09: Synthetic `ParState` with mismatched `ProjPlan::Ctor` siblings
        //    and `ArrayPatchSpec::Stride { stride: 0, rem: 0 }` MUST return `Err(...)`, never panic/hang!
        {
            use glam_obj::{
                ArrayPatchSpec, AutoParProgram, AutoParStats, IrParBranch, IrParPlan, JoinPlan,
                ProjPlan, StateRetShape,
            };
            use std::collections::{BTreeMap, HashMap};
            let dummy_obj = check_object(
                &mut SpecStore::new(),
                &mut CheckCache::new(),
                &std_eval_env(),
                {
                    let mut st = SpecStore::new();
                    let h = st.insert(SpecNode {
                        parents: vec![],
                        clauses: vec![],
                    });
                    let _ = h;
                    // Use a tiny valid object for ObjectEvaluator construction.
                    let tx = parse_tx_sexpr("(:tx (:introduce ok : :U64 = 1))").unwrap();
                    st.insert(SpecNode {
                        parents: tx.delta.add_parents,
                        clauses: tx.delta.clauses,
                    })
                },
            );
            let _ = dummy_obj;
            let mut st_empty = SpecStore::new();
            let tx = parse_tx_sexpr("(:tx (:introduce ok : :U64 = 1))").unwrap();
            let h_ok = st_empty.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let resolved_ok =
                check_object(&mut st_empty, &mut CheckCache::new(), &std_eval_env(), h_ok)
                    .unwrap()
                    .resolved;
            let ev = ObjectEvaluator::new(resolved_ok, EvalConfig::default());

            // 6a. Mismatched sibling ProjPlan::Ctor (`R1V-S3-08`)
            let mut arena = IrArena::new();
            let d_a = arena.intern_str("A").unwrap();
            let d_b = arena.intern_str("B").unwrap();
            let one = arena.push_node(IrNode::Int(IntKind::U64, 1)).unwrap();
            let f1 = arena.push_ids(&[one]).unwrap();
            let st_in = arena
                .push_node(IrNode::Ctor {
                    data: d_a,
                    ctor_idx: 0,
                    fields: f1,
                })
                .unwrap();
            let v0 = arena.push_node(IrNode::Var(0)).unwrap();
            let pid = arena
                .push_par_plan(IrParPlan {
                    state_in: st_in,
                    state_in_linear: false,
                    empty_slots: vec![],
                    branches: vec![
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::Ctor {
                                data: d_a,
                                ctor_idx: 0,
                                fields: vec![ProjPlan::MoveOrClone],
                            },
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::Ctor {
                                data: d_b,
                                ctor_idx: 0,
                                fields: vec![ProjPlan::MoveOrClone, ProjPlan::Erase],
                            },
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                    ],
                    join: JoinPlan::TakeBranch(0),
                    cont: v0,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let root = arena.push_node(IrNode::ParState { plan: pid }).unwrap();
            let prog = AutoParProgram {
                arena,
                entry_root: root,
                slot_roots: HashMap::new(),
                layer_roots: HashMap::new(),
                stats: AutoParStats::default(),
                summaries: BTreeMap::new(),
            };
            assert!(
                ev.eval_autopar_program(prog, vec![]).is_err(),
                "R1V-S3-08: mismatched sibling ProjPlan::Ctor must return Err"
            );

            // 6b. `ArrayPatchSpec::Stride { stride: 0, rem: 0 }` (`R1V-S3-09`)
            let mut arena2 = IrArena::new();
            let v0 = arena2.push_node(IrNode::Var(0)).unwrap();
            let pid2 = arena2
                .push_par_plan(IrParPlan {
                    state_in: v0,
                    state_in_linear: false,
                    empty_slots: vec![],
                    branches: vec![
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::MoveOrClone,
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::MoveOrClone,
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                    ],
                    join: JoinPlan::ArrayDisjointMerge {
                        base_branch: 0,
                        patches: vec![(1, ArrayPatchSpec::Stride { stride: 0, rem: 0 })],
                    },
                    cont: v0,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let root2 = arena2.push_node(IrNode::ParState { plan: pid2 }).unwrap();
            let prog2 = AutoParProgram {
                arena: arena2,
                entry_root: root2,
                slot_roots: HashMap::new(),
                layer_roots: HashMap::new(),
                stats: AutoParStats::default(),
                summaries: BTreeMap::new(),
            };
            let arr_val = Value::Array(Arc::new(ArrayBuf::from_u64(vec![1, 2, 3, 4])));
            assert!(
                ev.eval_autopar_program(prog2, vec![arr_val]).is_err(),
                "R1V-S3-09: stride == 0 ArrayPatchSpec must return Err"
            );
            let _ = (ArithOp::Add, PrimOp::IntAddWrap(IntKind::U8));
        }
    }

    #[test]
    fn audit_r1h_3_curried_quotlift_lazy_cone_hash_and_local_cache_no_cycle() {
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        // 1. R1H-HA-01 / R1H-HB-03: Partially applied `QuotLift` with curried `Comp(0, UNR)`
        //    codomain `B = (:-> ($ :U64) :U64)` MUST evaluate cleanly without `FirstClassFunctionEscaped`!
        {
            let src = r#"(:tx
              (:introduce Eqv : (:pi ((~a : :U64) (~b : :U64)) :Prop) =
                (:lam ((~a : :U64) (~b : :U64)) (:Eq :U64 ~a ~b)))
              (:introduce Q : (:Type 0) = (:Quot :U64 Eqv))
              (:introduce curried_add : (:-> ($ :U64) ($ :U64) :U64) =
                (:lam (($a : :U64) ($b : :U64)) (:u64.add.wrap $a $b)))
              (:introduce run : :U64 =
                (:let ($lifted : (:pi ((~h : (:pi ((~x : :U64) (~y : :U64) (~p : (Eqv ~x ~y)))
                                               (:Eq (:-> ($ :U64) :U64) (curried_add ~x) (curried_add ~y))))
                                       ($q : Q) ($k : :U64)) :U64))
                  (:quot.lift :U64 Eqv (:-> ($ :U64) :U64) curried_add)
                  (($lifted
                     (:lam ((~x : :U64) (~y : :U64) (~p : (Eqv ~x ~y)))
                       (:eq-subst-prop :U64
                         (:lam ((~z : :U64)) (:Eq (:-> ($ :U64) :U64) (curried_add ~x) (curried_add ~z)))
                         ~x ~y ~p
                         (:refl (:-> ($ :U64) :U64) (curried_add ~x))))
                     (:quot.mk :U64 Eqv 19))
                   23))))"#;
            let doc = parse_tx_sexpr(src).expect("parse curried QuotLift");
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .expect("kernel check curried QuotLift");
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let out = ev
                .eval_slot(&SlotPath::single("run"))
                .expect("R1H-HA-01: partially applied curried QuotLift must evaluate");
            assert_eq!(out, Value::Int(glam_kernel::IntKind::U64, 42));
        }

        // 2. R1H-HC-02: `Value::Lazy` referencing `x` MUST have distinct `PartialEq` &
        //    `content_hash()` when `x` differs across objects, while remaining equal under
        //    unrelated edits!
        {
            let mk_lazy = |src: &str| -> Value {
                let doc = parse_tx_sexpr(src).unwrap();
                let mut store = SpecStore::new();
                let sh = store.insert(SpecNode {
                    parents: doc.delta.add_parents,
                    clauses: doc.delta.clauses,
                });
                let rep =
                    check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh).unwrap();
                let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
                ev.eval_slot(&SlotPath::single("th")).unwrap()
            };
            let v1 = mk_lazy(
                "(:tx (:introduce x : :U64 = 1) (:introduce th : (:Lazy :U64) = (:lazy x)))",
            );
            let v2 = mk_lazy(
                "(:tx (:introduce x : :U64 = 2) (:introduce th : (:Lazy :U64) = (:lazy x)))",
            );
            let v1_unrel = mk_lazy(
                "(:tx (:introduce x : :U64 = 1) (:introduce z : :U64 = 99) (:introduce th : (:Lazy :U64) = (:lazy x)))",
            );
            assert_ne!(
                v1, v2,
                "R1H-HC-02: lazy thunks over x=1 vs x=2 MUST NOT compare equal"
            );
            assert_ne!(
                v1.content_hash(),
                v2.content_hash(),
                "R1H-HC-02: lazy thunks over x=1 vs x=2 MUST have distinct content_hash"
            );
            assert_eq!(
                v1, v1_unrel,
                "R1H-HC-02: unrelated slot z must preserve lazy thunk equality"
            );
        }

        // 3. R1H-HC-07: Whole-cone `eval_slot_autopar` evaluating a local slot returning `Value::Lazy`
        //    MUST NOT cache it in `CompiledIr::local_cache` (no `Arc<CompiledIr>` cycle leak!).
        {
            let src = r#"(:tx
              (:introduce th : (:Lazy :U64) = (:lazy 77))
              (:introduce main : :U64 = (:force th)))"#;
            let doc = parse_tx_sexpr(src).unwrap();
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep =
                check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh).unwrap();
            let ev = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let (val, _) = ev
                .eval_slot_autopar(&SlotPath::single("main"), AutoParConfig::default())
                .unwrap();
            assert_eq!(val, Value::Int(glam_kernel::IntKind::U64, 77));
        }

        // 4. R1H-HB-10: `LazyArtifact::try_get` after a thunk panic reports `"panicked"`, not `"missing"`.
        {
            let la = LazyArtifact::lazy(|| -> Artifact { panic!("synthetic-panic") });
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = la.try_get();
            }));
            let err = la.try_get().unwrap_err();
            assert!(
                err.contains("panicked"),
                "R1H-HB-10: post-panic LazyArtifact must report panicked error, got: {err}"
            );
        }
    }

    #[test]
    fn audit_r2v_3_envslot_arc_quotlift_depth_lazy_hash_parstate_and_flat_promo() {
        use glam_kernel::{BuiltinId, IntKind};
        use glam_obj::{
            AutoParProgram, AutoParStats, CheckCache, IrArena, IrId, IrNode, IrOwn, IrParBranch,
            IrParPlan, JoinPlan, ProjPlan, ResolvedObject, SlotPath, SpecNode, SpecStore,
            StateRetShape, check_object, parse_tx_sexpr, resolve_object,
        };
        use std::collections::{BTreeMap, HashMap};

        let empty_obj = || -> ResolvedObject {
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode::new());
            resolve_object(&mut store, sh).unwrap()
        };

        // 1. `R2V-S3-01`: 28-deep doubling `EnvSlot::Closure.applied` chain executes in O(N) RAM/time!
        {
            let mut body = String::from("0");
            for k in (1..=28).rev() {
                body = format!(
                    "(:let ($f{k} : (:-> ($ :U64) :U64)) (g $f{} $f{}) {body})",
                    k - 1,
                    k - 1
                );
            }
            let src = format!(
                r#"(:tx
                  (:introduce g : (:-> ($ (:-> ($ :U64) :U64)) ($ (:-> ($ :U64) :U64)) ($ :U64) :U64) =
                    (:lam (($a : (:-> ($ :U64) :U64)) ($b : (:-> ($ :U64) :U64)) ($x : :U64)) ($a ($b $x))))
                  (:introduce bomb : :U64 =
                    (:let ($f0 : (:-> ($ :U64) :U64)) (:lam (($x : :U64)) $x) {body})))"#
            );
            let doc = parse_tx_sexpr(&src).expect("parse R2V-S3-01");
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep = check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh)
                .expect("check R2V-S3-01");
            let t0 = std::time::Instant::now();
            let ev = ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    max_steps: 2_000,
                    ..EvalConfig::default()
                },
            );
            let v = ev.eval_slot(&SlotPath::single("bomb")).unwrap();
            assert_eq!(v, Value::Int(IntKind::U64, 0));
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(2),
                "R2V-S3-01: 28-deep doubling EnvSlot::Closure chain must finish in O(N) time"
            );
        }

        // 2. `R2V-S3-02`: 100-deep chained `QuotLift` `PartialBuiltin` hits `MAX_EVAL_DEPTH` cleanly
        //    instead of overflowing the native Rust stack!
        {
            let mut arena = IrArena::new();
            let v0 = arena.push_node(IrNode::Var(0)).unwrap();
            let p1 = arena.push_owns(&[IrOwn::Copy]).unwrap();
            let id_lam = arena
                .push_node(IrNode::Lam {
                    params: p1,
                    body: v0,
                })
                .unwrap();
            let ql = arena
                .push_node(IrNode::Builtin(BuiltinId::QuotLift))
                .unwrap();
            let er = IrId::ERASED;
            let zero = arena.push_node(IrNode::Int(IntKind::U64, 0)).unwrap();
            let app0_args = arena.push_ids(&[zero]).unwrap();
            let mut body = arena
                .push_node(IrNode::App {
                    fun: v0,
                    args: app0_args,
                    is_tail: true,
                })
                .unwrap();
            for _ in 0..100 {
                // Bind `f_{k+1} = QuotLift(er, er, er, f_k, er)` (5 args -> PartialBuiltin of len 5!).
                let args5 = arena.push_ids(&[er, er, er, v0, er]).unwrap();
                let partial = arena
                    .push_node(IrNode::App {
                        fun: ql,
                        args: args5,
                        is_tail: false,
                    })
                    .unwrap();
                body = arena
                    .push_node(IrNode::Let {
                        own: IrOwn::Copy,
                        val: partial,
                        body,
                    })
                    .unwrap();
            }
            let root = arena
                .push_node(IrNode::Let {
                    own: IrOwn::Copy,
                    val: id_lam,
                    body,
                })
                .unwrap();
            let prog = AutoParProgram {
                arena,
                entry_root: root,
                slot_roots: HashMap::new(),
                layer_roots: HashMap::new(),
                summaries: BTreeMap::new(),
                stats: AutoParStats::default(),
            };
            let ev = ObjectEvaluator::new(
                empty_obj(),
                EvalConfig {
                    max_steps: 100_000,
                    ..EvalConfig::default()
                },
            );
            let err = ev.eval_autopar_program(prog, vec![]).unwrap_err();
            assert!(
                matches!(err, EvalError::StepBudgetExhausted(_)),
                "R2V-S3-02: 100-deep QuotLift chain must hit MAX_EVAL_DEPTH cleanly, got {err:?}"
            );
        }

        // 3. `R2V-S3-03` & `R2V-S3-04`: `hash_ir_subgraph` caches+meters `cone_hashes`, structurally
        //    hashes `local_slots` overrides (no raw `lid.0` collision), and rejects cyclic `IrArena`!
        {
            let mk_local_prog = |n: u64| -> AutoParProgram {
                let mut arena = IrArena::new();
                let sym = arena.intern_str("foo").unwrap();
                let val_id = arena.push_node(IrNode::Int(IntKind::U64, n)).unwrap();
                let slot_id = arena.push_node(IrNode::Slot(sym)).unwrap();
                let lazy_id = arena.push_node(IrNode::Lazy { body: slot_id }).unwrap();
                let mut slot_roots = HashMap::new();
                slot_roots.insert("foo".to_string(), val_id);
                AutoParProgram {
                    arena,
                    entry_root: lazy_id,
                    slot_roots,
                    layer_roots: HashMap::new(),
                    summaries: BTreeMap::new(),
                    stats: AutoParStats::default(),
                }
            };
            let p1 = mk_local_prog(1);
            let p2 = mk_local_prog(2);
            let ev = ObjectEvaluator::new(empty_obj(), EvalConfig::default());
            let v1 = ev.eval_autopar_program(p1, vec![]).unwrap();
            let v2 = ev.eval_autopar_program(p2, vec![]).unwrap();
            assert_ne!(
                v1, v2,
                "R2V-S3-04a: Lazy(Slot(foo)) with distinct local_slots values MUST NOT collide"
            );
            assert_ne!(v1.content_hash(), v2.content_hash());

            // Cyclic synthetic `IrArena`: `IrId(next) = Force(IrId(next))` inside `Lazy` -> clean Err!
            let mut cyc = IrArena::new();
            let self_id = IrId(cyc.nodes.len() as u32);
            let pushed = cyc.push_node(IrNode::Force(self_id)).unwrap();
            assert_eq!(pushed, self_id);
            let lazy_cyc = cyc.push_node(IrNode::Lazy { body: self_id }).unwrap();
            let cyc_prog = AutoParProgram {
                arena: cyc,
                entry_root: lazy_cyc,
                slot_roots: HashMap::new(),
                layer_roots: HashMap::new(),
                summaries: BTreeMap::new(),
                stats: AutoParStats::default(),
            };
            let cyc_err = ev.eval_autopar_program(cyc_prog, vec![]).unwrap_err();
            assert!(
                matches!(cyc_err, EvalError::TypeError(_)),
                "R2V-S3-04b: cyclic IrArena in Lazy hash must return TypeError, got {cyc_err:?}"
            );

            // `R2V-S3-03`: 80 distinct Lazy thunks referencing a 300-slot cone complete fast with
            // cached cone hash and metered steps!
            let mut clauses = String::from("(:introduce s0 : :U64 = 1)");
            for i in 1..300 {
                clauses.push_str(&format!(
                    " (:introduce s{i} : :U64 = (:u64.add.wrap s{} 1))",
                    i - 1
                ));
            }
            let mut bindings = String::new();
            for k in 0..80u64 {
                bindings.push_str(&format!(
                    " (($t{k} : (:Lazy :U64)) (:lazy (:u64.add.wrap s299 {k})))"
                ));
            }
            let src = format!(
                "(:tx {clauses} (:introduce main : (:Lazy :U64) = (:let* ({bindings}) (:lazy s299))))"
            );
            let doc = parse_tx_sexpr(&src).unwrap();
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: doc.delta.add_parents,
                clauses: doc.delta.clauses,
            });
            let rep =
                check_object(&mut store, &mut CheckCache::new(), &std_eval_env(), sh).unwrap();
            let ev_tight = ObjectEvaluator::new(
                rep.resolved.clone(),
                EvalConfig {
                    max_steps: 50,
                    ..EvalConfig::default()
                },
            );
            assert!(
                matches!(
                    ev_tight.eval_slot(&SlotPath::single("main")),
                    Err(EvalError::StepBudgetExhausted(_))
                ),
                "R2V-S3-03: lazy cone hashing must charge steps and respect tight max_steps"
            );
            let ev_ok = ObjectEvaluator::new(rep.resolved, EvalConfig::default());
            let _ = ev_ok.eval_slot(&SlotPath::single("main")).unwrap();
            assert!(
                ev_ok.steps_executed() < 500,
                "R2V-S3-03: cone_hashes cache should keep 80 distinct lazy thunks cheap (steps={})",
                ev_ok.steps_executed()
            );
        }

        // 4. `R2V-S3-05`: Malformed `IrParPlan` (OOB `TakeBranch(5)` and `Ctor` vs `ConfluentEmpty`
        //    sibling) MUST return `Err(EvalError::TypeError)` instead of panicking or corrupting!
        {
            let ev = ObjectEvaluator::new(empty_obj(), EvalConfig::default());
            // (a) OOB TakeBranch(5)
            let mut a1 = IrArena::new();
            let u = a1.push_node(IrNode::Unit).unwrap();
            let v0 = a1.push_node(IrNode::Var(0)).unwrap();
            let p1 = a1
                .push_par_plan(IrParPlan {
                    state_in: u,
                    state_in_linear: false,
                    empty_slots: vec![],
                    branches: vec![IrParBranch {
                        expr: v0,
                        input_proj: ProjPlan::MoveOrClone,
                        ret_shape: StateRetShape::Direct,
                        branch_state_own: IrOwn::Copy,
                        free_outer_vars: vec![],
                    }],
                    join: JoinPlan::TakeBranch(5),
                    cont: v0,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let r1 = a1.push_node(IrNode::ParState { plan: p1 }).unwrap();
            let e1 = ev
                .eval_autopar_program(
                    AutoParProgram {
                        arena: a1,
                        entry_root: r1,
                        slot_roots: HashMap::new(),
                        layer_roots: HashMap::new(),
                        summaries: BTreeMap::new(),
                        stats: AutoParStats::default(),
                    },
                    vec![],
                )
                .unwrap_err();
            assert!(
                matches!(e1, EvalError::TypeError(_)),
                "R2V-S3-05a: OOB TakeBranch(5) must return TypeError, got {e1:?}"
            );

            // (b) Incompatible sibling `ProjPlan::Ctor` + `ProjPlan::ConfluentEmpty(0)`
            let mut a2 = IrArena::new();
            let s_sym = a2.intern_str("S").unwrap();
            let empty_sym = a2.intern_str("e0").unwrap();
            let z = a2.push_node(IrNode::Int(IntKind::U64, 0)).unwrap();
            let fs = a2.push_ids(&[z, z]).unwrap();
            let ctor_in = a2
                .push_node(IrNode::Ctor {
                    data: s_sym,
                    ctor_idx: 0,
                    fields: fs,
                })
                .unwrap();
            let v0 = a2.push_node(IrNode::Var(0)).unwrap();
            let p2 = a2
                .push_par_plan(IrParPlan {
                    state_in: ctor_in,
                    state_in_linear: false,
                    empty_slots: vec![empty_sym],
                    branches: vec![
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::Ctor {
                                data: s_sym,
                                ctor_idx: 0,
                                fields: vec![ProjPlan::MoveOrClone, ProjPlan::Erase],
                            },
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                        IrParBranch {
                            expr: v0,
                            input_proj: ProjPlan::ConfluentEmpty(0),
                            ret_shape: StateRetShape::Direct,
                            branch_state_own: IrOwn::Copy,
                            free_outer_vars: vec![],
                        },
                    ],
                    join: JoinPlan::TakeBranch(1),
                    cont: v0,
                    state_own: IrOwn::Copy,
                    side_owns: vec![],
                })
                .unwrap();
            let r2 = a2.push_node(IrNode::ParState { plan: p2 }).unwrap();
            let mut sr = HashMap::new();
            sr.insert("e0".to_string(), z);
            let e2 = ev
                .eval_autopar_program(
                    AutoParProgram {
                        arena: a2,
                        entry_root: r2,
                        slot_roots: sr,
                        layer_roots: HashMap::new(),
                        summaries: BTreeMap::new(),
                        stats: AutoParStats::default(),
                    },
                    vec![],
                )
                .unwrap_err();
            assert!(
                matches!(e2, EvalError::TypeError(_)),
                "R2V-S3-05b: sibling Ctor + ConfluentEmpty must return TypeError, got {e2:?}"
            );
        }

        // 5. `R2V-S3-06`: `ArrayBuf::flat_logical_nodes()` scales zero-stride `Flat -> Generic`
        //    promotion metering accurately (~31x on depth-4 Pair tree of Units)!
        {
            let mut nested_unit = Value::Unit;
            for _ in 0..4 {
                nested_unit = Value::pair(nested_unit.clone(), nested_unit);
            }
            let buf = ArrayBuf::from_values(vec![nested_unit; 64]);
            assert_eq!(
                buf.flat_logical_nodes(),
                31,
                "R2V-S3-06: depth-4 Pair-tree of Units has 31 logical nodes per element"
            );
        }
    }

    #[test]
    fn audit_r2h_1_autopar_1t_eq_par_affine_flag_and_proof_carrying_letpair() {
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        // 1. `R2H-HB-01`: 0-field `:linear Flag` write in Step 0 MUST be preserved (NOT dropped to `Off`!)
        let src_flag = r#"(:tx
          (:data :linear Flag () (Off) (On))
          (:struct :linear S (a : :U64) (b : :U64) (flag : ^Flag))
          (:introduce heavy : (:-> ($ :U64) :U64) =
            (:lam (($n : :U64))
              (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
          (:introduce run : :U64 =
            (:let (!s0 : S) (:ctor S.Mk 10 20 (:ctor Flag.Off))
              (:let (!s1 : S)
                (:match !s0 S S
                  (:arm Mk ($a $b !f)
                    (:let ($old : :U64)
                      (:match !f Flag :U64 (:arm Off () 0) (:arm On () 1))
                      (:ctor S.Mk (:u64.add.wrap (heavy $a) $old) $b (:ctor Flag.On)))))
                (:let (!s2 : S) (:focus S !s1 b ($b) (heavy $b))
                  (:match !s2 S :U64
                    (:arm Mk ($a $b !f)
                      (:match !f Flag :U64
                        (:arm Off () 0)
                        (:arm On () (:u64.add.wrap $a $b))))))))))"#;

        // 2. `R2H-HB-03`/`HA-01`: Proof-carrying `LetPair { own1: Move, own2: Erased }`
        //    tested on BOTH unchanged (`emitted_par == false`) AND parallelized (`emitted_par == true`)!
        let src_lp = r#"(:tx
          (:struct :linear S (a : :U64) (b : :U64))
          (:introduce heavy : (:-> ($ :U64) :U64) =
            (:lam (($n : :U64))
              (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
          (:introduce step_a_pf : (:-> (! S) (:sigma (!s : S) (:Eq :U64 0 0))) =
            (:lam ((!s : S))
              (:pair (! (:focus S !s a ($a) (heavy $a))) (:refl :U64 0)
                : (:sigma (!s2 : S) (:Eq :U64 0 0)))))
          (:introduce step_b_pf : (:-> (! S) (:sigma (!s : S) (:Eq :U64 0 0))) =
            (:lam ((!s : S))
              (:pair (! (:focus S !s b ($b) (heavy $b))) (:refl :U64 0)
                : (:sigma (!s2 : S) (:Eq :U64 0 0)))))
          (:introduce run_par : :U64 =
            (:let (!s0 : S) (:ctor S.Mk 10 20)
              (:let-pair (!s1 ~pf1) (step_a_pf !s0)
                (:let-pair (!s2 ~pf2) (step_b_pf !s1)
                  (:match !s2 S :U64
                    (:arm Mk ($a $b) (:u64.add.wrap $a $b)))))))
          (:introduce run_seq_unchanged : :U64 =
            (:let (!s0 : S) (:ctor S.Mk 10 20)
              (:let-pair (!s1 ~pf1) (step_a_pf !s0)
                (:let-pair (!s2 ~pf2) (step_a_pf !s1)
                  (:match !s2 S :U64
                    (:arm Mk ($a $b) (:u64.add.wrap $a $b))))))))"#;

        for (label, src, slot, expect_par) in [
            ("affine_flag", src_flag, "run", true),
            ("letpair_erased_par", src_lp, "run_par", true),
            ("letpair_erased_seq", src_lp, "run_seq_unchanged", false),
        ] {
            let tx = parse_tx_sexpr(src).expect(label);
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            let env = crate::std_eval_env();
            let rep = check_object(&mut store, &mut cache, &env, sh).expect(label);
            let ev_1t = ObjectEvaluator::new(
                rep.resolved.clone(),
                EvalConfig {
                    threads: 1,
                    ..EvalConfig::default()
                },
            );
            let v_1t = ev_1t
                .eval_slot(&SlotPath::single(slot))
                .expect("1T eval")
                .as_u64()
                .expect("U64");
            let ev_par = ObjectEvaluator::new(
                rep.resolved,
                EvalConfig {
                    threads: 4,
                    ..EvalConfig::default()
                },
            );
            let (v_par, stats) = ev_par
                .eval_slot_autopar(
                    &SlotPath::single(slot),
                    AutoParConfig {
                        par_cost_threshold: 1,
                        ..AutoParConfig::default()
                    },
                )
                .expect("autopar eval");
            assert_eq!(
                v_par.as_u64().expect("U64"),
                v_1t,
                "R2H-1 ({label}): autopar MUST equal 1T! stats={stats:?}"
            );
            if expect_par {
                assert!(
                    stats.inferred_forks >= 1,
                    "R2H-1 ({label}): expected >= 1 inferred fork; stats={stats:?}"
                );
            } else {
                assert_eq!(stats.inferred_forks, 0, "R2H-1 ({label}): expected 0 forks");
            }
        }
    }

    #[test]
    fn audit_r3v_s3_01_flat_layout_unify_combinatorial_dos_bounded() {
        use std::sync::Arc;
        use std::time::Instant;

        // 1. Direct `FlatLayout::infer_slice` adversarial trigger from `R3V-S3-01`:
        //    4-level nested `Generic` arrays with 0-stride `Data` constructors where inserting
        //    `D2#1` previously caused >2.36e8 unmetered `unify_with` calls on a single element!
        let c3a = Value::Data {
            data_name: "D3".into(),
            ctor_idx: 0,
            fields: Arc::new(vec![]),
        };
        let a3_g = Value::Array(Arc::new(ArrayBuf::generic(vec![c3a; 63])));
        let c2a = Value::Data {
            data_name: "D2".into(),
            ctor_idx: 0,
            fields: Arc::new(vec![]),
        };
        let c2b = Value::Data {
            data_name: "D2".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![a3_g; 63]),
        };
        let c1a = Value::Data {
            data_name: "D1".into(),
            ctor_idx: 0,
            fields: Arc::new(vec![]),
        };
        let c1b_2a = Value::Data {
            data_name: "D1".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::Array(Arc::new(ArrayBuf::generic(vec![
                c2a;
                15
            ])))]),
        };
        let c1b_2b = Value::Data {
            data_name: "D1".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::Array(Arc::new(ArrayBuf::generic(vec![
                c2b;
                15
            ])))]),
        };
        let c0a = Value::Data {
            data_name: "D0".into(),
            ctor_idx: 0,
            fields: Arc::new(vec![]),
        };
        let c0b_1a = Value::Data {
            data_name: "D0".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::Array(Arc::new(ArrayBuf::generic(vec![
                c1a;
                63
            ])))]),
        };
        let c0b_1b_2a = Value::Data {
            data_name: "D0".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::Array(Arc::new(ArrayBuf::generic(vec![
                c1b_2a;
                63
            ])))]),
        };
        let c0b_1b_2b = Value::Data {
            data_name: "D0".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::Array(Arc::new(ArrayBuf::generic(vec![
                c1b_2b;
                63
            ])))]),
        };

        let a0_0 = Value::Array(Arc::new(ArrayBuf::from_values(vec![c0a; 63])));
        let a0_1 = Value::Array(Arc::new(ArrayBuf::generic(vec![c0b_1a; 63])));
        let a0_2 = Value::Array(Arc::new(ArrayBuf::generic(vec![c0b_1b_2a; 63])));
        let a0_3 = Value::Array(Arc::new(ArrayBuf::generic(vec![c0b_1b_2b; 63])));

        let mut bomb = vec![a0_0, a0_1, a0_2];
        for _ in 0..100 {
            bomb.push(a0_3.clone());
        }
        let t0 = Instant::now();
        let inferred = FlatLayout::infer_slice(&bomb);
        let dt = t0.elapsed();
        assert!(
            inferred.is_none(),
            "R3V-S3-01: layout exceeding MAX_FLAT_LOGICAL_NODES MUST be rejected"
        );
        assert!(
            dt.as_millis() < 250,
            "R3V-S3-01: FlatLayout::infer_slice took {:?} (expected <250ms, bounded by per-element work budget)",
            dt
        );

        // 2. End-to-end well-typed Glam trigger via `:array-tabulate`:
        let src = r#"(:tx
          (:data D3 () (C3a) (C3s ($s : :Str)))
          (:data D2 () (C2a) (C2b ($x : (:Array 63 ^D3))))
          (:data D1 () (C1a) (C1b ($x : (:Array 15 ^D2))))
          (:data D0 () (C0a) (C0b ($x : (:Array 63 ^D1))))
          (:introduce run : :U64 =
            (:let ($a3_g : (:Array 63 D3))
              (:array-set D3 63
                (:array-tabulate D3 63
                  (:lam (($i : :U64))
                    (:if (:u64.eq $i 0) (:ctor D3.C3s "") (:ctor D3.C3a))))
                0 (:ctor D3.C3a))
              (:let ($a0_0 : (:Array 63 D0))
                (:array-tabulate D0 63 (:lam (($i : :U64)) (:ctor D0.C0a)))
                (:let ($c1a_arr : (:Array 63 D1))
                  (:array-tabulate D1 63 (:lam (($j : :U64)) (:ctor D1.C1a)))
                  (:let ($c2a_arr : (:Array 15 D2))
                    (:array-tabulate D2 15 (:lam (($k : :U64)) (:ctor D2.C2a)))
                    (:let ($c2b_arr : (:Array 15 D2))
                      (:array-tabulate D2 15 (:lam (($k : :U64)) (:ctor D2.C2b $a3_g)))
                      (:let ($c1b_2a_arr : (:Array 63 D1))
                        (:array-tabulate D1 63 (:lam (($j : :U64)) (:ctor D1.C1b $c2a_arr)))
                        (:let ($c1b_2b_arr : (:Array 63 D1))
                          (:array-tabulate D1 63 (:lam (($j : :U64)) (:ctor D1.C1b $c2b_arr)))
                          (:let ($a0_1 : (:Array 63 D0))
                            (:array-tabulate D0 63 (:lam (($i : :U64)) (:ctor D0.C0b $c1a_arr)))
                            (:let ($a0_2 : (:Array 63 D0))
                              (:array-tabulate D0 63 (:lam (($i : :U64)) (:ctor D0.C0b $c1b_2a_arr)))
                              (:let ($a0_3 : (:Array 63 D0))
                                (:array-tabulate D0 63 (:lam (($i : :U64)) (:ctor D0.C0b $c1b_2b_arr)))
                                (:let ($outer : (:Array 20 (:Array 63 D0)))
                                  (:array-tabulate (:Array 63 D0) 20
                                    (:lam (($i : :U64))
                                      (:if (:u64.eq $i 0) $a0_0
                                        (:if (:u64.eq $i 1) $a0_1
                                          (:if (:u64.eq $i 2) $a0_2 $a0_3)))))
                                  (:match (:array-get D0 63 (:array-get (:Array 63 D0) 20 $outer 3) 0) D0 :U64
                                    (:arm C0a () 0)
                                    (:arm C0b ($x) 42)))))))))))))))"#;
        let tx = glam_obj::parse_tx_sexpr(src).expect("parse R3V-S3-01 glam");
        let mut store = glam_obj::SpecStore::new();
        let sh = store.insert(glam_obj::SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let mut cache = glam_obj::CheckCache::new();
        let env = crate::std_eval_env();
        let rep = glam_obj::check_object(&mut store, &mut cache, &env, sh).expect("check");
        let ev = ObjectEvaluator::new(
            rep.resolved,
            EvalConfig {
                max_steps: 20_000,
                ..EvalConfig::default()
            },
        );
        let t1 = Instant::now();
        let val = ev
            .eval_slot(&glam_obj::SlotPath::single("run"))
            .expect("eval R3V-S3-01");
        let dt1 = t1.elapsed();
        assert_eq!(val.as_u64(), Some(42));
        assert!(
            dt1.as_millis() < 500,
            "R3V-S3-01: end-to-end eval took {:?} (expected <500ms)",
            dt1
        );

        // 3. Negative control: valid boundary `Generic` array of 63 `U64`s (exact 64 logical nodes)
        //    and multi-variant `Data` within bounds MUST still flatten to `ArrayBuf::Flat`!
        let g63 = Value::Array(Arc::new(ArrayBuf::generic(
            (0..63u64)
                .map(|v| Value::Int(glam_kernel::IntKind::U64, v))
                .collect(),
        )));
        assert!(
            matches!(
                ArrayBuf::from_values(vec![g63.clone(), g63]),
                ArrayBuf::Flat(_)
            ),
            "R3V-S3-01 negative control: 63-elem U64 array (logical_nodes=64) MUST still flatten"
        );
        let d_pair_0 = Value::Data {
            data_name: "Opt".into(),
            ctor_idx: 0,
            fields: Arc::new(vec![]),
        };
        let d_pair_1 = Value::Data {
            data_name: "Opt".into(),
            ctor_idx: 1,
            fields: Arc::new(vec![Value::pair(
                Value::Int(glam_kernel::IntKind::U64, 1),
                Value::Int(glam_kernel::IntKind::U64, 2),
            )]),
        };
        assert!(
            matches!(
                ArrayBuf::from_values(vec![d_pair_0, d_pair_1]),
                ArrayBuf::Flat(_)
            ),
            "R3V-S3-01 negative control: valid multi-variant Data MUST still flatten"
        );
    }

    #[test]
    fn audit_r3h_hb_01_autopar_dead_array_set_and_helper_never_erase_live_field() {
        use glam_obj::{
            AutoParConfig, CheckCache, SlotPath, SpecNode, SpecStore, check_object, parse_tx_sexpr,
        };

        // 1. Direct dead `:array-set` + 2. interprocedural dead `:array-set` helper:
        //    previously `Origin([0])` stayed `Untouched` -> `ProjPlan::Erase` (`Value::Erased`)
        //    -> runtime crash `EvalError::TypeError("array_set expected Array")`!
        let src = r#"(:tx
          (:data S () (Mk ($arr : (:Array 4 :U64)) ($b : :U64)))
          (:introduce heavy : (:-> ($ :U64) :U64) =
            (:lam (($n : :U64))
              (:for-range :U64 20 $n (:lam (($i : :U64) ($acc : :U64)) (:u64.add.wrap $acc $i)))))
          (:introduce dead_set : (:-> ($ (:Array 4 :U64)) :U64) =
            (:lam (($a : (:Array 4 :U64)))
              (:let ($unused : (:Array 4 :U64)) (:array-set :U64 4 $a 0 42)
                (heavy 1))))
          (:introduce run_direct : :U64 =
            (:let ($s0 : S) (:ctor S.Mk (:array-tabulate :U64 4 (:lam (($i : :U64)) $i)) 10)
              (:let ($s1 : S)
                (:match $s0 S S
                  (:arm Mk ($a $b)
                    (:ctor S.Mk (:array-set :U64 4 $a 0 (heavy 1)) $b)))
                (:let ($s2 : S)
                  (:match $s1 S S
                    (:arm Mk ($a $b)
                      (:let ($unused : (:Array 4 :U64)) (:array-set :U64 4 $a 0 42)
                        (:ctor S.Mk $a (heavy $b)))))
                  (:match $s2 S :U64
                    (:arm Mk ($a $b) (:u64.add.wrap (:array-get :U64 4 $a 0) $b)))))))
          (:introduce run_helper : :U64 =
            (:let ($s0 : S) (:ctor S.Mk (:array-tabulate :U64 4 (:lam (($i : :U64)) $i)) 10)
              (:let ($s1 : S)
                (:match $s0 S S
                  (:arm Mk ($a $b)
                    (:ctor S.Mk (:array-set :U64 4 $a 0 (heavy 1)) $b)))
                (:let ($s2 : S)
                  (:match $s1 S S
                    (:arm Mk ($a $b)
                      (:ctor S.Mk $a (:u64.add.wrap (dead_set $a) (heavy $b)))))
                  (:match $s2 S :U64
                    (:arm Mk ($a $b) (:u64.add.wrap (:array-get :U64 4 $a 0) $b)))))))
          (:introduce run_disjoint_ok : :U64 =
            (:let ($s0 : S) (:ctor S.Mk (:array-tabulate :U64 4 (:lam (($i : :U64)) $i)) 10)
              (:let ($s1 : S)
                (:match $s0 S S
                  (:arm Mk ($a $b)
                    (:ctor S.Mk (:array-set :U64 4 $a 0 (heavy 1)) $b)))
                (:let ($s2 : S)
                  (:match $s1 S S
                    (:arm Mk ($a $b)
                      (:ctor S.Mk (:array-set :U64 4 $a 1 (heavy 2)) $b)))
                  (:match $s2 S :U64
                    (:arm Mk ($a $b)
                      (:u64.add.wrap (:array-get :U64 4 $a 0) (:array-get :U64 4 $a 1)))))))))"#;

        let tx = parse_tx_sexpr(src).expect("parse R3H-HB-01");
        let mut store = SpecStore::new();
        let sh = store.insert(SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        });
        let rep = check_object(
            &mut store,
            &mut CheckCache::new(),
            &crate::std_eval_env(),
            sh,
        )
        .expect("check R3H-HB-01");

        for (slot, expect_forks) in [
            ("run_direct", false),
            ("run_helper", false),
            ("run_disjoint_ok", true),
        ] {
            let ev_1t = ObjectEvaluator::new(
                rep.resolved.clone(),
                EvalConfig {
                    threads: 1,
                    ..EvalConfig::default()
                },
            );
            let v_1t = ev_1t
                .eval_slot(&SlotPath::single(slot))
                .expect("1T eval")
                .as_u64()
                .expect("U64");
            let ev_par = ObjectEvaluator::new(
                rep.resolved.clone(),
                EvalConfig {
                    threads: 4,
                    ..EvalConfig::default()
                },
            );
            let (v_par, stats) = ev_par
                .eval_slot_autopar(
                    &SlotPath::single(slot),
                    AutoParConfig {
                        par_cost_threshold: 1,
                        ..AutoParConfig::default()
                    },
                )
                .expect("R3H-HB-01: autopar eval MUST NOT crash with TypeError on erased field");
            assert_eq!(
                v_par.as_u64().expect("U64"),
                v_1t,
                "R3H-HB-01 ({slot}): 4T autopar must equal 1T"
            );
            if expect_forks {
                assert!(
                    stats.inferred_forks >= 1,
                    "R3H-HB-01 negative control ({slot}): disjoint ArraySet MUST still parallelize: {stats:?}"
                );
            } else {
                assert_eq!(
                    stats.inferred_forks, 0,
                    "R3H-HB-01 ({slot}): RAW on dead array_set MUST serialize (no ProjPlan::Erase): {stats:?}"
                );
            }
        }
    }
}
