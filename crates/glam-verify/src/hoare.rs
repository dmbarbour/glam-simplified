//! Verified direct-style RV64I assembly slice implementing Scenario A (`fn_log_add`):
//! - Erased symbolic machine state (`SymState`)
//! - Linear-split typed labels (`TypedLabelRef` + move-only `TypedLabelDef`)
//! - Out-of-order prologue-after-body `concat_verified` Hoare splice (parameterized by `Param("frame_sz")`)
//! - Sidecar proof-carrying `Dir` artifact (`/bin/fn_log_add`, `/proofs/fn_log_add.cert`, `/proofs/fn_log_add.smt2`)

use std::collections::{BTreeMap, BTreeSet};

use glam_eval::{
    Artifact, BlobRope, Dir, FragmentBuf, LabelId, LazyArtifact, Monoid, WriteOncePool,
    layout_and_relax,
};

use crate::vc::{Pred, ProofCertificate, SymExpr, SymMem, VCSet, VerificationCondition};

/// Standard RV64I register numbers used in Scenario A.
pub mod reg {
    pub const ZERO: u8 = 0;
    pub const RA: u8 = 1;
    pub const SP: u8 = 2;
    pub const T0: u8 = 5;
    pub const S0: u8 = 8;
    pub const A0: u8 = 10;
    pub const A1: u8 = 11;
}

/// Erased (`0`) symbolic machine state tracked alongside direct-style emission.
#[derive(Clone, Debug)]
pub struct SymState {
    pub regs: [SymExpr; 32],
    /// McCarthy functional symbolic stack memory (`Store`/`Select`) for sound aliasing.
    pub stack_mem: SymMem,
    /// Active path assumptions (entry preconditions, branch conditions, alignment facts).
    pub assumptions: Vec<Pred>,
    /// Callee-saved registers touched inside this fragment.
    pub used_callee_saved: BTreeSet<u8>,
}

impl SymState {
    /// Initial symbolic state where every register `r` starts at `InitReg(r)` (`x0 == 0`).
    pub fn entry(pre_assumptions: Vec<Pred>) -> Self {
        let regs = core::array::from_fn(|r| {
            if r == 0 {
                SymExpr::Const(0)
            } else {
                SymExpr::InitReg(r as u8)
            }
        });
        Self {
            regs,
            stack_mem: SymMem::Init("stack".into()),
            assumptions: pre_assumptions,
            used_callee_saved: BTreeSet::new(),
        }
    }

    pub fn reg(&self, r: u8) -> SymExpr {
        self.regs[r as usize].clone()
    }

    pub fn set_reg(&mut self, r: u8, expr: SymExpr) {
        if r == 0 {
            return;
        }
        if matches!(r, reg::RA | reg::S0) {
            self.used_callee_saved.insert(r);
        }
        self.regs[r as usize] = expr.simplify();
    }

    pub fn store_stack(&mut self, addr: SymExpr, val: SymExpr) {
        self.stack_mem = SymMem::store(self.stack_mem.clone(), addr.simplify(), val.simplify());
    }

    pub fn load_stack(&self, addr: &SymExpr) -> SymExpr {
        SymExpr::select(self.stack_mem.clone(), addr.simplify()).simplify()
    }

    /// Instantiate symbolic parameters (e.g. `frame_sz := 16`) across the entire symbolic state.
    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> SymState {
        let regs = core::array::from_fn(|r| self.regs[r].instantiate(bindings));
        let stack_mem = self.stack_mem.instantiate(bindings);
        let assumptions = self
            .assumptions
            .iter()
            .map(|p| p.instantiate(bindings))
            .collect();
        SymState {
            regs,
            stack_mem,
            assumptions,
            used_callee_saved: self.used_callee_saved.clone(),
        }
    }
}

/// Copyable (`ω`) jump reference to a typed label carrying its required precondition.
#[derive(Clone, Debug)]
pub struct TypedLabelRef {
    pub id: LabelId,
    pub expected_a0: Option<SymExpr>,
    pub extra_pre: Vec<Pred>,
}

/// Move-only linear (`1`) label definition token — must be consumed by `define_label` once.
#[derive(Debug)]
pub struct TypedLabelDef {
    pub id: LabelId,
    pub post_merge_assumptions: Vec<Pred>,
    pub merged_a0: Option<SymExpr>,
}

/// Allocate a linear-split typed label `(ω ref, 1 def)` carrying its Hoare precondition.
pub fn split_typed_label(
    id: LabelId,
    expected_a0: Option<SymExpr>,
    extra_pre: Vec<Pred>,
) -> (TypedLabelRef, TypedLabelDef) {
    (
        TypedLabelRef {
            id,
            expected_a0: expected_a0.clone(),
            extra_pre: extra_pre.clone(),
        },
        TypedLabelDef {
            id,
            post_merge_assumptions: extra_pre,
            merged_a0: expected_a0,
        },
    )
}

/// Verified symbolic assembly fragment carrying both its RV64I `FragmentBuf` and
/// its pre/post symbolic Hoare state + accumulated `VCSet`.
#[derive(Clone, Debug)]
pub struct VerifiedFrag {
    pub buf: FragmentBuf,
    pub pre_assumptions: Vec<Pred>,
    pub pre_required_sp: Option<SymExpr>,
    pub pre_required_stack: BTreeMap<SymExpr, SymExpr>,
    pub post_state: SymState,
    pub vcs: VCSet,
}

/// Direct-style verified RV64I builder threading `FragmentBuf`, erased `SymState`, and `VCSet`.
pub struct VerifiedFragBuilder {
    buf: FragmentBuf,
    pre_assumptions: Vec<Pred>,
    pre_required_sp: Option<SymExpr>,
    pre_required_stack: BTreeMap<SymExpr, SymExpr>,
    state: SymState,
    vcs: VCSet,
    /// `false` immediately after an unconditional jump until the next label is placed.
    reachable: bool,
}

impl VerifiedFragBuilder {
    pub fn new(entry_state: SymState) -> Self {
        let pre_assumptions = entry_state.assumptions.clone();
        Self {
            buf: FragmentBuf::new(),
            pre_assumptions,
            pre_required_sp: None,
            pre_required_stack: BTreeMap::new(),
            state: entry_state,
            vcs: VCSet::new(),
            reachable: true,
        }
    }

    /// Declare parametric entry expectations (used when building `body` BEFORE `prologue`!).
    pub fn require_entry_sp(&mut self, sp_expr: SymExpr) {
        self.state.set_reg(reg::SP, sp_expr.clone());
        self.pre_required_sp = Some(sp_expr.simplify());
    }

    pub fn require_entry_stack_slot(&mut self, addr: SymExpr, val: SymExpr) {
        self.state.store_stack(addr.clone(), val.clone());
        self.pre_required_stack
            .insert(addr.simplify(), val.simplify());
    }

    pub fn state(&self) -> &SymState {
        &self.state
    }

    pub fn add_vc(&mut self, name: impl Into<String>, goal: Pred) {
        if self.reachable {
            self.vcs.push(VerificationCondition::new(
                name,
                self.state.assumptions.clone(),
                goal,
            ));
        }
    }

    pub fn emit_add(&mut self, rd: u8, rs1: u8, rs2: u8) {
        self.buf.emit_add(rd, rs1, rs2);
        let val = SymExpr::bv_add(self.state.reg(rs1), self.state.reg(rs2));
        self.state.set_reg(rd, val);
    }

    pub fn emit_addi(&mut self, rd: u8, rs1: u8, imm12: i32) {
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I addi immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.buf.emit_addi(rd, rs1, imm12);
        let val = SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64));
        self.state.set_reg(rd, val);
    }

    pub fn emit_mv(&mut self, rd: u8, rs1: u8) {
        self.buf.emit_mv(rd, rs1);
        let val = self.state.reg(rs1);
        self.state.set_reg(rd, val);
    }

    pub fn emit_li(&mut self, rd: u8, imm12: i32) {
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I li immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.buf.emit_li(rd, imm12);
        self.state.set_reg(rd, SymExpr::Const(imm12 as i64 as u64));
    }

    pub fn emit_sd(&mut self, rs2: u8, rs1: u8, imm12: i32) {
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I sd immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.buf.emit_sd(rs2, rs1, imm12);
        let addr = SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64));
        let val = self.state.reg(rs2);
        self.state.store_stack(addr, val);
    }

    pub fn emit_ld(&mut self, rd: u8, rs1: u8, imm12: i32) {
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I ld immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.buf.emit_ld(rd, rs1, imm12);
        let addr = SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64));
        let val = self.state.load_stack(&addr);
        self.state.set_reg(rd, val);
    }

    pub fn emit_load_pool(&mut self, rd: u8, pool_key: u64) {
        self.buf.emit_load_pool(rd, pool_key);
        self.state.set_reg(rd, SymExpr::PoolAddr(pool_key));
    }

    /// Model an ABI-compliant opaque call (`fn_report`):
    /// - Spawns stack-alignment VC at call site (`sp % stack_align == 0`).
    /// - Clobbers `ra` (written by `jal ra, 0`) and caller-saved regs (`a0`, `t0`) while preserving `s0`, `sp`.
    pub fn emit_opaque_call(&mut self, callee_name: &str, stack_align: u64) {
        self.add_vc(
            format!("call_{callee_name}_sp_aligned"),
            Pred::aligned(self.state.reg(reg::SP), stack_align),
        );
        // Emit a 4-byte placeholder `jal ra, 0` (symbolic external call in this slice).
        self.buf.emit_insn32(0x0000_00ef);
        self.state
            .set_reg(reg::RA, SymExpr::Param(format!("{callee_name}_clobber_ra")));
        self.state
            .set_reg(reg::A0, SymExpr::Param(format!("{callee_name}_ret")));
        self.state
            .set_reg(reg::T0, SymExpr::Param(format!("{callee_name}_clobber_t0")));
    }

    pub fn emit_ret(&mut self) {
        self.buf.emit_ret();
    }

    /// Conditional branch `beqz rs1, target`:
    /// - Spawns VC for taken branch `(assumptions ∧ reg(rs1) == 0) ==> target.pre`.
    /// - Narrows fall-through assumptions with `reg(rs1) != 0`.
    pub fn emit_relax_beqz(&mut self, rs1: u8, target: &TypedLabelRef) {
        if !self.reachable {
            return;
        }
        self.buf.emit_relax_beqz(rs1, target.id);
        let cond_val = self.state.reg(rs1);
        let mut taken_assumps = self.state.assumptions.clone();
        taken_assumps.push(Pred::eq(cond_val.clone(), SymExpr::Const(0)));
        for (i, pre) in target.extra_pre.iter().enumerate() {
            self.vcs.push(VerificationCondition::new(
                format!("beqz_to_{:?}_pre_{i}", target.id),
                taken_assumps.clone(),
                pre.clone(),
            ));
        }
        if let Some(exp_a0) = &target.expected_a0 {
            self.vcs.push(VerificationCondition::new(
                format!("beqz_to_{:?}_a0", target.id),
                taken_assumps,
                Pred::eq(self.state.reg(reg::A0), exp_a0.clone()),
            ));
        }
        self.state
            .assumptions
            .push(Pred::ne(cond_val, SymExpr::Const(0)));
    }

    /// Unconditional jump `j target`: checks `target`'s precondition and marks fall-through unreachable.
    pub fn emit_relax_j(&mut self, target: &TypedLabelRef) {
        self.buf.emit_relax_j(target.id);
        if self.reachable {
            for (i, pre) in target.extra_pre.iter().enumerate() {
                self.vcs.push(VerificationCondition::new(
                    format!("j_to_{:?}_pre_{i}", target.id),
                    self.state.assumptions.clone(),
                    pre.clone(),
                ));
            }
            if let Some(exp_a0) = &target.expected_a0 {
                self.vcs.push(VerificationCondition::new(
                    format!("j_to_{:?}_a0", target.id),
                    self.state.assumptions.clone(),
                    Pred::eq(self.state.reg(reg::A0), exp_a0.clone()),
                ));
            }
        }
        self.reachable = false;
    }

    /// Consume the linear `TypedLabelDef` token, placing the label and restoring label assumptions.
    pub fn define_label(&mut self, def: TypedLabelDef) {
        if self.reachable {
            for (i, pre) in def.post_merge_assumptions.iter().enumerate() {
                self.vcs.push(VerificationCondition::new(
                    format!("fallthrough_to_{:?}_pre_{i}", def.id),
                    self.state.assumptions.clone(),
                    pre.clone(),
                ));
            }
            if let Some(exp_a0) = &def.merged_a0 {
                self.vcs.push(VerificationCondition::new(
                    format!("fallthrough_to_{:?}_a0", def.id),
                    self.state.assumptions.clone(),
                    Pred::eq(self.state.reg(reg::A0), exp_a0.clone()),
                ));
            }
        }
        self.buf.define_label(def.id);
        self.reachable = true;
        // Reset path-specific branch assumptions to the label's declared join invariant.
        self.state.assumptions = self.pre_assumptions.clone();
        self.state.assumptions.extend(def.post_merge_assumptions);
        if let Some(a0) = def.merged_a0 {
            self.state.set_reg(reg::A0, a0);
        }
    }

    pub fn define_raw_label_and_publish(&mut self, id: LabelId, sym: &str) {
        self.buf.define_label(id);
        self.buf.publish(sym, id);
    }

    pub fn finish(self) -> VerifiedFrag {
        VerifiedFrag {
            buf: self.buf,
            pre_assumptions: self.pre_assumptions,
            pre_required_sp: self.pre_required_sp,
            pre_required_stack: self.pre_required_stack,
            post_state: self.state,
            vcs: self.vcs,
        }
    }
}

/// Propositional Hoare splice (`concat_verified`):
/// Instantiates `body`'s symbolic parameters (e.g., `frame_sz := 16`), spawns VCs proving
/// `Post(pro) ==> Pre(body)`, and merges both fragments + `VCSet`s!
pub fn concat_verified(
    pro: VerifiedFrag,
    body: VerifiedFrag,
    bindings: &BTreeMap<String, SymExpr>,
) -> VerifiedFrag {
    let mut vcs = pro.vcs.combine(instantiate_vcset(&body.vcs, bindings));

    // 1. Check `pro`'s exit SP satisfies `body`'s instantiated entry SP requirement.
    if let Some(req_sp) = &body.pre_required_sp {
        let inst_sp = req_sp.instantiate(bindings);
        vcs.push(VerificationCondition::new(
            "hoare_splice_sp",
            pro.post_state.assumptions.clone(),
            Pred::eq(pro.post_state.reg(reg::SP), inst_sp),
        ));
    }

    // 2. Check `pro`'s exit assumptions satisfy `body`'s instantiated entry assumptions.
    for (i, req) in body.pre_assumptions.iter().enumerate() {
        let inst_req = req.instantiate(bindings);
        vcs.push(VerificationCondition::new(
            format!("hoare_splice_pre_{i}"),
            pro.post_state.assumptions.clone(),
            inst_req,
        ));
    }

    // 3. Check `pro`'s saved stack slots satisfy `body`'s required saved-register slots!
    for (i, (addr, val)) in body.pre_required_stack.iter().enumerate() {
        let inst_addr = addr.instantiate(bindings);
        let inst_val = val.instantiate(bindings);
        let actual = pro.post_state.load_stack(&inst_addr);
        vcs.push(VerificationCondition::new(
            format!("hoare_splice_saved_slot_{i}"),
            pro.post_state.assumptions.clone(),
            Pred::eq(actual, inst_val),
        ));
    }

    let combined_buf = pro.buf.combine(body.buf);
    let inst_post = body.post_state.instantiate(bindings);

    VerifiedFrag {
        buf: combined_buf,
        pre_assumptions: pro.pre_assumptions,
        pre_required_sp: pro.pre_required_sp,
        pre_required_stack: pro.pre_required_stack,
        post_state: inst_post,
        vcs,
    }
}

fn instantiate_vcset(vcs: &VCSet, bindings: &BTreeMap<String, SymExpr>) -> VCSet {
    let mut out = VCSet::new();
    for (_, vc) in vcs.iter() {
        let assumps = vc
            .assumptions
            .iter()
            .map(|p| p.instantiate(bindings))
            .collect();
        let goal = vc.goal.instantiate(bindings);
        out.push(VerificationCondition::new(vc.name.clone(), assumps, goal));
    }
    out
}

/// Intentional bug injection modes used to test our built-in law mutation checker!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnLogAddBug {
    None,
    /// Epilogue forgets to restore `s0` (must be killed by callee-saved preservation VC!).
    ForgetRestoreS0,
    /// Prologue allocates a misaligned 12-byte stack frame (must be killed by alignment VC!).
    MisalignedFrame,
    /// Non-zero path returns `a0 + a1 + 1` (must be killed by functional postcondition VC!).
    OffByOneReturn,
}

/// Build Scenario A's verified `fn_log_add(a0, a1) -> a0` with configurable `stack_align` (16 or 32)
/// and optional bug injection for law mutation testing!
pub fn build_fn_log_add(
    stack_align: u64,
    bug: FnLogAddBug,
) -> (VerifiedFrag, WriteOncePool<u64, Vec<u8>>) {
    let mut pool = WriteOncePool::new();
    let frame_param = SymExpr::Param("frame_sz".into());
    let sp_after_pro = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), frame_param.clone());
    let expected_sum = SymExpr::bv_add(SymExpr::InitReg(reg::A0), SymExpr::InitReg(reg::A1));

    // --- Step 1: Build BODY FIRST against symbolic `Param("frame_sz")` ---
    let body_entry = SymState::entry(vec![
        Pred::aligned(SymExpr::InitReg(reg::SP), stack_align),
        Pred::aligned(sp_after_pro.clone(), stack_align),
    ]);
    let mut body = VerifiedFragBuilder::new(body_entry);
    body.require_entry_sp(sp_after_pro.clone());
    body.require_entry_stack_slot(
        SymExpr::bv_add(sp_after_pro.clone(), SymExpr::Const(8)),
        SymExpr::InitReg(reg::RA),
    );
    body.require_entry_stack_slot(sp_after_pro.clone(), SymExpr::InitReg(reg::S0));

    let (ref_zero, def_zero) = split_typed_label(
        LabelId::new(1, 1),
        None,
        vec![Pred::eq(expected_sum.clone(), SymExpr::Const(0))],
    );
    let (ref_done, def_done) =
        split_typed_label(LabelId::new(1, 2), Some(expected_sum.clone()), vec![]);

    body.emit_add(reg::T0, reg::A0, reg::A1);
    body.emit_relax_beqz(reg::T0, &ref_zero);
    body.emit_mv(reg::A0, reg::T0);
    if bug == FnLogAddBug::OffByOneReturn {
        body.emit_addi(reg::A0, reg::A0, 1);
    }
    body.emit_relax_j(&ref_done);

    // Zero path: save something in s0 (exercising callee-saved), load pooled `"zero!\0"`, call fn_report.
    body.define_label(def_zero);
    body.emit_li(reg::S0, 1);
    pool.ensure(100, b"zero!\0".to_vec());
    body.emit_load_pool(reg::A0, 100);
    body.emit_opaque_call("fn_report", stack_align);
    body.emit_li(reg::A0, 0);

    // Done join point: restores callee-saved regs and stack frame, emits `ret`.
    body.define_label(def_done);
    if bug != FnLogAddBug::ForgetRestoreS0 {
        body.emit_ld(reg::S0, reg::SP, 0);
    }
    body.emit_ld(reg::RA, reg::SP, 8);
    // Restore SP by `+frame_sz` (matching the concrete prologue frame size below!).
    let concrete_frame_sz = if bug == FnLogAddBug::MisalignedFrame {
        12
    } else {
        align_up(stack_align, 16)
    };
    assert!(
        concrete_frame_sz <= 2047,
        "stack_align {stack_align} exceeds 12-bit RV64I frame immediate"
    );
    body.buf
        .emit_addi(reg::SP, reg::SP, concrete_frame_sz as i32);
    body.state.set_reg(
        reg::SP,
        SymExpr::bv_add(body.state.reg(reg::SP), frame_param),
    );
    body.emit_ret();

    // Postcondition VCs for `fn_log_add`:
    body.add_vc(
        "post_a0_equals_sum",
        Pred::eq(body.state().reg(reg::A0), expected_sum),
    );
    body.add_vc(
        "post_sp_preserved",
        Pred::eq(body.state().reg(reg::SP), SymExpr::InitReg(reg::SP)),
    );
    body.add_vc(
        "post_s0_preserved",
        Pred::eq(body.state().reg(reg::S0), SymExpr::InitReg(reg::S0)),
    );
    body.add_vc(
        "post_ra_preserved",
        Pred::eq(body.state().reg(reg::RA), SymExpr::InitReg(reg::RA)),
    );
    let body_frag = body.finish();

    // --- Step 2: Build PROLOGUE AFTER BODY using discovered callee-saved set ---
    let raw_bytes = (body_frag.post_state.used_callee_saved.len() as u64).max(2) * 8;
    let frame_sz = if bug == FnLogAddBug::MisalignedFrame {
        12 // Intentionally misaligned!
    } else {
        align_up(stack_align, raw_bytes)
    };

    let pro_entry = SymState::entry(vec![Pred::aligned(SymExpr::InitReg(reg::SP), stack_align)]);
    let mut pro = VerifiedFragBuilder::new(pro_entry);
    pro.define_raw_label_and_publish(LabelId::new(1, 0), "fn_log_add");
    pro.emit_addi(reg::SP, reg::SP, -(frame_sz as i32));
    pro.emit_sd(reg::RA, reg::SP, 8);
    pro.emit_sd(reg::S0, reg::SP, 0);
    let pro_frag = pro.finish();

    // --- Step 3: Propositional Hoare Splice (instantiating `frame_sz`) ---
    let mut bindings = BTreeMap::new();
    bindings.insert("frame_sz".into(), SymExpr::Const(frame_sz));
    let spliced = concat_verified(pro_frag, body_frag, &bindings);
    (spliced, pool)
}

/// Package a verified binary + sidecar proof certificates + SMT-LIB2 export into a lazy `Dir`.
///
/// Crucially, `/bin/fn_log_add` contains ONLY the deterministic machine-code bytes (proof-erased!),
/// while `/proofs/fn_log_add.cert` binds the certificates to `hash(/bin/fn_log_add)`.
pub fn package_pcc_dir(
    frag: &VerifiedFrag,
    pool: &WriteOncePool<u64, Vec<u8>>,
    certs: &[ProofCertificate],
) -> Result<(Dir, glam_hash::ArtifactHash), glam_eval::LayoutError> {
    let linked = layout_and_relax(&frag.buf, pool)?;
    let bin_hash = linked.hash;

    // Serialize sidecar certificate file bound to `bin_hash`.
    let mut cert_text = format!(
        "glam-pcc-v1\nbinary_blake3={bin_hash}\ncert_count={}\n",
        certs.len()
    );
    for c in certs {
        let escaped_trace = c
            .witness_trace
            .replace('\\', "\\\\")
            .replace('\n', "\\n")
            .replace('\r', "\\r");
        let escaped_backend = c.backend.replace(['\n', '\r'], " ");
        cert_text.push_str(&format!(
            "goal={} backend={} trace={}\n",
            c.goal_hash, escaped_backend, escaped_trace
        ));
    }

    let mut smt_text = String::new();
    for (_, vc) in frag.vcs.iter() {
        let safe_name = vc.name.replace(['\n', '\r'], " ");
        smt_text.push_str(&format!("; VC: {safe_name}\n{}\n", vc.to_smt2_query()));
    }

    let mut bin_dir = Dir::new();
    bin_dir.insert(
        "fn_log_add",
        LazyArtifact::eager(Artifact::Blob(linked.blob)),
    );

    let mut proofs_dir = Dir::new();
    proofs_dir.insert(
        "fn_log_add.cert",
        LazyArtifact::eager(Artifact::Blob(BlobRope::from_bytes(cert_text.into_bytes()))),
    );
    proofs_dir.insert(
        "fn_log_add.smt2",
        LazyArtifact::eager(Artifact::Blob(BlobRope::from_bytes(smt_text.into_bytes()))),
    );

    let mut root = Dir::new();
    root.insert("bin", LazyArtifact::eager(Artifact::Dir(bin_dir)));
    root.insert("proofs", LazyArtifact::eager(Artifact::Dir(proofs_dir)));
    Ok((root, bin_hash))
}

fn align_up(align: u64, n: u64) -> u64 {
    if align <= 1 {
        return n;
    }
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}
