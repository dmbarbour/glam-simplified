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
        assert!(r < 32, "RV64I register index {r} out of range 0..32");
        if r == 0 {
            return SymExpr::Const(0);
        }
        self.regs[r as usize].clone()
    }

    pub fn set_reg(&mut self, r: u8, expr: SymExpr) {
        assert!(r < 32, "RV64I register index {r} out of range 0..32");
        if r == 0 {
            return;
        }
        // Track all RV64I ABI callee-saved registers (`ra=x1`, `s0/fp=x8`, `s1=x9`, `s2..=s11=x18..=x27`).
        if matches!(r, reg::RA | 8 | 9 | 18..=27) {
            self.used_callee_saved.insert(r);
        }
        self.regs[r as usize] = expr.simplify();
    }

    pub fn store_stack(&mut self, addr: SymExpr, val: SymExpr) {
        self.stack_mem =
            SymMem::store_presimplified(self.stack_mem.clone(), addr.simplify(), val.simplify());
    }

    pub fn load_stack(&self, addr: &SymExpr) -> SymExpr {
        SymExpr::select(self.stack_mem.clone(), addr.simplify())
    }

    /// Instantiate symbolic parameters (e.g. `frame_sz := 16`) across the entire symbolic state.
    pub fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> SymState {
        let regs = core::array::from_fn(|r| {
            if r == 0 {
                SymExpr::Const(0)
            } else {
                self.regs[r].instantiate(bindings)
            }
        });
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

/// Explicit join-state contract attached to a linear-split typed label (`R2-S4-01`).
///
/// Every incoming jump (`emit_relax_beqz`, `emit_relax_j`) and reachable fallthrough edge
/// is verified against `expected_regs`, `expected_stack`, and `extra_pre`. At `define_label`,
/// ALL unspecified registers and stack memory are havoced to fresh symbolic parameters so
/// neither conflicting branches nor dead paths can ever leak into post-join states!
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LabelContract {
    /// Required exact symbolic values for specified registers on entry to this label.
    pub expected_regs: BTreeMap<u8, SymExpr>,
    /// Required stack-slot invariants `(addr, val)` checked on entry and re-established on join.
    pub expected_stack: BTreeMap<SymExpr, SymExpr>,
    /// Extra path predicates required on every incoming edge and assumed at `define_label`.
    pub extra_pre: Vec<Pred>,
}

impl LabelContract {
    fn instantiate(&self, bindings: &BTreeMap<String, SymExpr>) -> Self {
        let expected_regs = self
            .expected_regs
            .iter()
            .map(|(&r, e)| (r, e.instantiate(bindings)))
            .collect();
        let expected_stack = self
            .expected_stack
            .iter()
            .map(|(a, v)| (a.instantiate(bindings), v.instantiate(bindings)))
            .collect();
        let extra_pre = self
            .extra_pre
            .iter()
            .map(|p| p.instantiate(bindings))
            .collect();
        Self {
            expected_regs,
            expected_stack,
            extra_pre,
        }
    }
}

/// Copyable (`ω`) jump reference to a typed label carrying its explicit join contract.
/// Fields are private so callers cannot mutate contracts after splitting (`R4-S4-06`).
#[derive(Clone, Debug)]
pub struct TypedLabelRef {
    id: LabelId,
    contract: LabelContract,
}

impl TypedLabelRef {
    #[inline]
    pub fn id(&self) -> LabelId {
        self.id
    }

    #[inline]
    pub fn contract(&self) -> &LabelContract {
        &self.contract
    }
}

/// Move-only linear (`1`) label definition token — must be consumed by `define_label` once.
/// Fields are private so callers cannot mutate contracts after splitting (`R4-S4-06`).
#[derive(Debug)]
pub struct TypedLabelDef {
    id: LabelId,
    contract: LabelContract,
}

impl TypedLabelDef {
    #[inline]
    pub fn id(&self) -> LabelId {
        self.id
    }

    #[inline]
    pub fn contract(&self) -> &LabelContract {
        &self.contract
    }
}

/// Allocate a linear-split typed label `(ω ref, 1 def)` with an explicit `LabelContract`.
pub fn split_typed_label_with_contract(
    id: LabelId,
    contract: LabelContract,
) -> (TypedLabelRef, TypedLabelDef) {
    (
        TypedLabelRef {
            id,
            contract: contract.clone(),
        },
        TypedLabelDef { id, contract },
    )
}

/// Convenience helper allocating a typed label requiring optional `A0` and `extra_pre`.
/// All other registers and stack memory are havoced at `define_label` (`R2-S4-01`).
pub fn split_typed_label(
    id: LabelId,
    expected_a0: Option<SymExpr>,
    extra_pre: Vec<Pred>,
) -> (TypedLabelRef, TypedLabelDef) {
    let mut expected_regs = BTreeMap::new();
    if let Some(a0) = expected_a0 {
        expected_regs.insert(reg::A0, a0);
    }
    split_typed_label_with_contract(
        id,
        LabelContract {
            expected_regs,
            expected_stack: BTreeMap::new(),
            extra_pre,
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
    /// Exact entry symbolic registers (updated by `require_entry_sp`, `R4-S4-04`).
    pub pre_entry_regs: [SymExpr; 32],
    /// Exact entry symbolic memory (`SymMem::Init("stack")` overlaid with `require_entry_stack_slot`
    /// calls in declaration order) used by `concat_verified` for extensional memory splice checks (`R3-S4-01`).
    pub pre_entry_mem: SymMem,
    pub post_state: SymState,
    pub vcs: VCSet,
    /// Raw offset-0 published entry labels that cannot be targeted by typed jumps (`R4-S4-02`).
    published_entry_ids: BTreeSet<LabelId>,
    /// Every `LabelId -> LabelContract` observed on jumps or `define_label`s (`R4-S4-06`).
    label_contracts: BTreeMap<LabelId, LabelContract>,
    /// Fresh `Param` names minted by `emit_opaque_call` / `define_label` (`R4-S4-05`).
    builder_params: BTreeSet<String>,
    /// Fresh `SymMem::Init` names minted by `emit_opaque_call` / `define_label` (`R4-S4-05`).
    builder_mems: BTreeSet<String>,
    /// Sticky flag: `true` if `InitReg(SP)` escaped or was aliased/correlated anywhere (`R5-S4-02`).
    frame_escaped: bool,
    /// Sticky flag: `true` if any `emit_opaque_call*` retained caller-frame spill slots (`R5-S4-02`).
    retained_call_spill: bool,
    /// `Param` names appearing in `InitReg(SP)` offsets or safe SP-alignment predicates (`R8-S4-01`).
    sp_offset_params: BTreeSet<String>,
    /// `Param` names appearing in non-SP assumptions, non-SP registers, or stored memory values (`R8-S4-01`).
    non_sp_params: BTreeSet<String>,
    /// `true` iff control flow can fall through past the end of this fragment (`R7-S4-01`).
    fallthrough_reachable: bool,
}

impl VerifiedFrag {
    pub fn fallthrough_reachable(&self) -> bool {
        self.fallthrough_reachable
    }
}

/// RV64I ABI caller-saved registers clobbered by any opaque call (`R2-S4-03`).
const RV64I_CALLER_SAVED: &[u8] = &[
    1, // ra
    5, 6, 7, // t0..=t2
    10, 11, 12, 13, 14, 15, 16, 17, // a0..=a7
    28, 29, 30, 31, // t3..=t6
];

/// Direct-style verified RV64I builder threading `FragmentBuf`, erased `SymState`, and `VCSet`.
pub struct VerifiedFragBuilder {
    buf: FragmentBuf,
    pre_assumptions: Vec<Pred>,
    pre_required_sp: Option<SymExpr>,
    pre_required_stack: BTreeMap<SymExpr, SymExpr>,
    pre_entry_regs: [SymExpr; 32],
    pre_entry_mem: SymMem,
    state: SymState,
    vcs: VCSet,
    /// `false` immediately after an unconditional jump until the next label is placed.
    reachable: bool,
    /// `true` once any instruction or label has been emitted (guards `define_raw_label_and_publish`, `R3-S4-04`).
    emitted: bool,
    /// Monotonic counter minting fresh `Param` names on every `emit_opaque_call` (`R2-S4-03`).
    call_seq: u64,
    /// Monotonic counter minting fresh havoc `Param`/stack names on every `define_label` (`R2-S4-01`).
    label_seq: u64,
    published_entry_ids: BTreeSet<LabelId>,
    label_contracts: BTreeMap<LabelId, LabelContract>,
    used_params: BTreeSet<String>,
    used_mems: BTreeSet<String>,
    builder_params: BTreeSet<String>,
    builder_mems: BTreeSet<String>,
    /// Sticky flag: `true` once `InitReg(SP)` escapes into another register, memory, or non-alignment assumption (`R5-S4-02`).
    frame_escaped: bool,
    /// Sticky flag: `true` once any opaque call retains caller-frame spill slots (`R5-S4-02`).
    retained_call_spill: bool,
    /// `Param` names appearing in `InitReg(SP)` offsets or safe SP-alignment predicates (`R8-S4-01`).
    sp_offset_params: BTreeSet<String>,
    /// `Param` names appearing in non-SP assumptions, non-SP registers, or stored memory values (`R8-S4-01`).
    non_sp_params: BTreeSet<String>,
}

impl VerifiedFragBuilder {
    pub fn new(mut entry_state: SymState) -> Self {
        let mut vcs = VCSet::new();
        // Enforce RV64I hardwired `x0 == 0` on custom entry states (`R6-S4-03`).
        if entry_state.regs[0] != SymExpr::Const(0) {
            vcs.push(VerificationCondition::new(
                "entry_x0_must_be_zero",
                Vec::new(),
                Pred::False,
            ));
            entry_state.regs[0] = SymExpr::Const(0);
        }
        let pre_assumptions = entry_state.assumptions.clone();
        let pre_entry_regs = entry_state.regs.clone();
        let pre_entry_mem = entry_state.stack_mem.clone();
        let mut used_params = BTreeSet::new();
        let mut used_mems = BTreeSet::new();
        let mut sp_offset_params = BTreeSet::new();
        let mut non_sp_params = BTreeSet::new();
        let mut frame_escaped = false;
        for p in &pre_assumptions {
            collect_free_params_pred(p, &mut used_params);
            collect_free_mems_pred(p, &mut used_mems);
            if pred_leaks_init_sp(p) {
                frame_escaped = true;
            }
            collect_sp_and_other_pred_params(p, &mut sp_offset_params, &mut non_sp_params);
        }
        for (idx, r) in pre_entry_regs.iter().enumerate().skip(1) {
            collect_free_params_expr(r, &mut used_params);
            collect_free_mems_expr(r, &mut used_mems);
            if idx == reg::SP as usize {
                if !(expr_mentions_init_sp(r) && expr_is_pure_sp_offset(r)) {
                    frame_escaped = true;
                } else {
                    collect_free_params_expr(r, &mut sp_offset_params);
                }
            } else {
                if expr_mentions_init_sp(r) {
                    frame_escaped = true;
                }
                collect_free_params_expr(r, &mut non_sp_params);
            }
        }
        collect_free_params_mem(&pre_entry_mem, &mut used_params);
        collect_free_mems_mem(&pre_entry_mem, &mut used_mems);
        collect_mem_value_params(&pre_entry_mem, &mut non_sp_params);
        if mem_values_mention_init_sp(&pre_entry_mem)
            || !sp_offset_params.is_disjoint(&non_sp_params)
        {
            frame_escaped = true;
        }
        Self {
            buf: FragmentBuf::new(),
            pre_assumptions,
            pre_required_sp: None,
            pre_required_stack: BTreeMap::new(),
            pre_entry_regs,
            pre_entry_mem,
            state: entry_state,
            vcs,
            reachable: true,
            emitted: false,
            call_seq: 0,
            label_seq: 0,
            published_entry_ids: BTreeSet::new(),
            label_contracts: BTreeMap::new(),
            used_params,
            used_mems,
            builder_params: BTreeSet::new(),
            builder_mems: BTreeSet::new(),
            frame_escaped,
            retained_call_spill: false,
            sp_offset_params,
            non_sp_params,
        }
    }

    fn observe_reg_write(&mut self, rd: u8, val: &SymExpr) {
        if rd == reg::ZERO {
            return;
        }
        if rd == reg::SP {
            if !(expr_mentions_init_sp(val) && expr_is_pure_sp_offset(val)) {
                self.frame_escaped = true;
            } else {
                collect_free_params_expr(val, &mut self.sp_offset_params);
            }
        } else {
            if expr_mentions_init_sp(val) {
                self.frame_escaped = true;
            }
            collect_free_params_expr(val, &mut self.non_sp_params);
        }
        if !self.sp_offset_params.is_disjoint(&self.non_sp_params) {
            self.frame_escaped = true;
        }
    }

    /// Declare parametric entry expectations (used when building `body` BEFORE `prologue`!).
    /// Must be called before any instruction or label emission (`R4-S4-04`).
    pub fn require_entry_sp(&mut self, sp_expr: SymExpr) {
        assert!(
            !self.emitted,
            "require_entry_sp must be called at fragment entry before any emission or label"
        );
        let sp = sp_expr.simplify();
        collect_free_params_expr(&sp, &mut self.used_params);
        collect_free_mems_expr(&sp, &mut self.used_mems);
        if !(expr_mentions_init_sp(&sp) && expr_is_pure_sp_offset(&sp)) {
            self.frame_escaped = true;
        } else {
            collect_free_params_expr(&sp, &mut self.sp_offset_params);
            if !self.sp_offset_params.is_disjoint(&self.non_sp_params) {
                self.frame_escaped = true;
            }
        }
        self.state.set_reg(reg::SP, sp.clone());
        self.pre_entry_regs[reg::SP as usize] = sp.clone();
        self.pre_required_sp = Some(sp);
    }

    pub fn require_entry_stack_slot(&mut self, addr: SymExpr, val: SymExpr) {
        assert!(
            !self.emitted,
            "require_entry_stack_slot must be called at fragment entry before any emission or label"
        );
        let sa = addr.simplify();
        let sv = val.simplify();
        collect_free_params_expr(&sa, &mut self.used_params);
        collect_free_mems_expr(&sa, &mut self.used_mems);
        collect_free_params_expr(&sv, &mut self.used_params);
        collect_free_mems_expr(&sv, &mut self.used_mems);
        collect_free_params_expr(&sv, &mut self.non_sp_params);
        if expr_mentions_init_sp(&sv) || !self.sp_offset_params.is_disjoint(&self.non_sp_params) {
            self.frame_escaped = true;
        }
        self.state.store_stack(sa.clone(), sv.clone());
        self.pre_entry_mem = SymMem::store(self.pre_entry_mem.clone(), sa.clone(), sv.clone());
        self.pre_required_stack.insert(sa, sv);
    }

    pub fn state(&self) -> &SymState {
        &self.state
    }

    pub fn add_vc(&mut self, name: impl Into<String>, goal: Pred) {
        let name = name.into();
        collect_free_params_pred(&goal, &mut self.used_params);
        collect_free_mems_pred(&goal, &mut self.used_mems);
        if self.reachable {
            self.vcs.push(VerificationCondition::new(
                name,
                self.state.assumptions.clone(),
                goal,
            ));
        } else {
            // Unreachable `add_vc` (e.g. postconditions placed after `emit_ret`/`emit_relax_j`)
            // MUST NOT be silently dropped (`R7-S4-01`).
            self.vcs.push(VerificationCondition::new(
                format!("hoare_unreachable_vc_{name}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }

    #[inline]
    fn assert_reg(r: u8) {
        assert!(r < 32, "RV64I register index {r} out of range 0..32");
    }

    pub fn emit_add(&mut self, rd: u8, rs1: u8, rs2: u8) {
        Self::assert_reg(rd);
        Self::assert_reg(rs1);
        Self::assert_reg(rs2);
        self.emitted = true;
        self.buf.emit_add(rd, rs1, rs2);
        if !self.reachable {
            return;
        }
        let val = SymExpr::bv_add(self.state.reg(rs1), self.state.reg(rs2)).simplify();
        self.observe_reg_write(rd, &val);
        self.state.set_reg(rd, val);
    }

    pub fn emit_addi(&mut self, rd: u8, rs1: u8, imm12: i32) {
        Self::assert_reg(rd);
        Self::assert_reg(rs1);
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I addi immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.emitted = true;
        self.buf.emit_addi(rd, rs1, imm12);
        if !self.reachable {
            return;
        }
        let val =
            SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64)).simplify();
        self.observe_reg_write(rd, &val);
        self.state.set_reg(rd, val);
    }

    pub fn emit_mv(&mut self, rd: u8, rs1: u8) {
        Self::assert_reg(rd);
        Self::assert_reg(rs1);
        self.emitted = true;
        self.buf.emit_mv(rd, rs1);
        if !self.reachable {
            return;
        }
        let val = self.state.reg(rs1).simplify();
        self.observe_reg_write(rd, &val);
        self.state.set_reg(rd, val);
    }

    pub fn emit_li(&mut self, rd: u8, imm12: i32) {
        Self::assert_reg(rd);
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I li immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.emitted = true;
        self.buf.emit_li(rd, imm12);
        if !self.reachable {
            return;
        }
        let val = SymExpr::Const(imm12 as i64 as u64);
        self.observe_reg_write(rd, &val);
        self.state.set_reg(rd, val);
    }

    pub fn emit_sd(&mut self, rs2: u8, rs1: u8, imm12: i32) {
        Self::assert_reg(rs2);
        Self::assert_reg(rs1);
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I sd immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.emitted = true;
        self.buf.emit_sd(rs2, rs1, imm12);
        if !self.reachable {
            return;
        }
        let addr = SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64));
        // Word-indexed SymMem soundness requires 8-byte alignment for every 64-bit store (`R2-S4-04`).
        self.add_vc(
            format!("sd_align8_x{rs1}_{imm12}"),
            Pred::aligned(addr.clone(), 8),
        );
        let val = self.state.reg(rs2);
        collect_free_params_expr(&val, &mut self.non_sp_params);
        if expr_mentions_init_sp(&val) || !self.sp_offset_params.is_disjoint(&self.non_sp_params) {
            self.frame_escaped = true;
        }
        self.state.store_stack(addr, val);
    }

    pub fn emit_ld(&mut self, rd: u8, rs1: u8, imm12: i32) {
        Self::assert_reg(rd);
        Self::assert_reg(rs1);
        assert!(
            (-2048..=2047).contains(&imm12),
            "RV64I ld immediate {imm12} outside signed 12-bit range [-2048, 2047]"
        );
        self.emitted = true;
        self.buf.emit_ld(rd, rs1, imm12);
        if !self.reachable {
            return;
        }
        let addr = SymExpr::bv_add(self.state.reg(rs1), SymExpr::Const(imm12 as i64 as u64));
        // Word-indexed SymMem soundness requires 8-byte alignment for every 64-bit load (`R2-S4-04`).
        self.add_vc(
            format!("ld_align8_x{rs1}_{imm12}"),
            Pred::aligned(addr.clone(), 8),
        );
        let raw_val = self.state.load_stack(&addr);
        // Bind unresolved `Select(Store(..), ..)` and pointer-chasing `Select(Init(..), ..)`
        // to a fresh symbolic `Param` + exact equality assumption so loads stay `O(N)` (`R10-S4-02`, `R11-S4-03`)!
        if rd != reg::ZERO && crate::vc::needs_load_binding(&raw_val) {
            self.observe_reg_write(rd, &raw_val);
            let pexpr = self.bind_fresh_load_param("__ld", raw_val);
            self.observe_reg_write(rd, &pexpr);
            self.state.set_reg(rd, pexpr);
        } else {
            self.observe_reg_write(rd, &raw_val);
            self.state.set_reg(rd, raw_val);
        }
    }

    fn bind_fresh_load_param(&mut self, prefix: &str, raw_val: SymExpr) -> SymExpr {
        // Propagate `InitReg(SP)` and `sp_offset_params` taint before hiding `raw_val` behind
        // a fresh symbolic `Param` in `self.state.assumptions` (`R12-S4-01`)!
        collect_free_params_expr(&raw_val, &mut self.non_sp_params);
        if expr_mentions_init_sp(&raw_val)
            || !self.sp_offset_params.is_disjoint(&self.non_sp_params)
        {
            self.frame_escaped = true;
        }
        let pname = loop {
            self.call_seq += 1;
            let cand = format!("{prefix}#{}", self.call_seq);
            if !self.used_params.contains(&cand) {
                break cand;
            }
        };
        self.used_params.insert(pname.clone());
        self.builder_params.insert(pname.clone());
        self.non_sp_params.insert(pname.clone());
        let pexpr = SymExpr::Param(pname);
        self.state
            .assumptions
            .push(Pred::Eq(pexpr.clone(), raw_val));
        pexpr
    }

    pub fn emit_load_pool(&mut self, rd: u8, pool_key: u64) {
        Self::assert_reg(rd);
        self.emitted = true;
        self.buf.emit_load_pool(rd, pool_key);
        if !self.reachable {
            return;
        }
        let val = SymExpr::PoolAddr(pool_key);
        self.observe_reg_write(rd, &val);
        self.state.set_reg(rd, val);
    }

    /// Model an ABI-compliant opaque call assuming up to all 8 RV64I argument registers (`a0..=a7`).
    pub fn emit_opaque_call(&mut self, callee_name: &str, stack_align: u64) {
        self.emit_opaque_call_arity(callee_name, stack_align, 8);
    }

    /// Model an ABI-compliant opaque call taking `arg_count` (`0..=8`) RV64I argument registers (`a0..`):
    /// - Spawns stack-alignment VC at call site (`sp % stack_align == 0`).
    /// - Clobbers ALL RV64I caller-saved registers (`x1`, `x5..=x7`, `x10..=x17`, `x28..=x31`)
    ///   with unique per-call `Param` names via monotonic `call_seq`, while preserving callee-saved
    ///   registers (`sp`, `s0..=s11`) (`R2-S4-03`).
    /// - Havocs `stack_mem` to a fresh symbolic memory base `{callee_name}#{seq}_mem`, retaining
    ///   caller-private spill slots in `[cur_sp, InitReg(SP))` ONLY when `!self.frame_escaped`
    ///   (sticky across all instructions, calls, labels, and splices) AND every active argument
    ///   register `a0..a{arg_count}` is provably non-aliasing (`SymExpr::PoolAddr(_)`, `R5-S4-02`).
    pub fn emit_opaque_call_arity(&mut self, callee_name: &str, stack_align: u64, arg_count: u8) {
        self.emitted = true;
        // Emit a 4-byte placeholder `jal ra, 0` (symbolic external call in this slice).
        self.buf.emit_insn32(0x0000_00ef);
        if !self.reachable {
            return;
        }
        let cur_sp = self.state.reg(reg::SP).simplify();
        self.add_vc(
            format!("call_{callee_name}_sp_aligned"),
            Pred::aligned(cur_sp.clone(), stack_align),
        );
        // Check active argument registers for provable non-aliasing (`PoolAddr(_)`) BEFORE clobbering (`R5-S4-02`).
        // Calls with `arg_count > 8` pass arguments on the stack (`R6-S4-02`), and ANY call with
        // `!args_non_aliasing` may stash a caller-aliasing pointer, so poison sticky `frame_escaped` (`R6-S4-01`)!
        let args_non_aliasing = arg_count <= 8
            && (0..arg_count).all(|i| matches!(self.state.reg(reg::A0 + i), SymExpr::PoolAddr(_)));
        if !args_non_aliasing {
            self.frame_escaped = true;
        }
        // Mint strictly fresh per-call `Param` and `SymMem` names disjoint from all in-scope names (`R4-S4-05`).
        let seq = loop {
            self.call_seq += 1;
            let cand = self.call_seq;
            let mem_cand = format!("{callee_name}#{cand}_mem");
            let fresh_mem = !self.used_mems.contains(&mem_cand);
            let fresh_params = RV64I_CALLER_SAVED.iter().all(|&r| {
                let pname = if r == reg::A0 {
                    format!("{callee_name}#{cand}_ret")
                } else {
                    format!("{callee_name}#{cand}_clobber_x{r}")
                };
                !self.used_params.contains(&pname)
            });
            if fresh_mem && fresh_params {
                break cand;
            }
        };
        for &r in RV64I_CALLER_SAVED {
            let pname = if r == reg::A0 {
                format!("{callee_name}#{seq}_ret")
            } else {
                format!("{callee_name}#{seq}_clobber_x{r}")
            };
            self.used_params.insert(pname.clone());
            self.builder_params.insert(pname.clone());
            self.non_sp_params.insert(pname.clone());
            self.state.set_reg(r, SymExpr::Param(pname));
        }

        // Havoc memory, preserving ONLY non-escaping caller-private spill slots in `[cur_sp, InitReg(SP))`!
        let frame_sz = SymExpr::bv_sub(SymExpr::InitReg(reg::SP), cur_sp.clone()).simplify();
        let mut retained: Vec<(SymExpr, SymExpr)> = Vec::new();
        if !self.frame_escaped && args_non_aliasing {
            let mut store_addrs: Vec<SymExpr> = Vec::new();
            let mut cur_m = &self.state.stack_mem;
            while let SymMem::Store(inner, addr, _) = cur_m {
                store_addrs.push(addr.as_ref().clone());
                cur_m = inner;
            }
            // Preserve oldest-to-newest deduplicated addresses, capturing exact pre-call `load_stack`
            // (which retains any pre-call aliasing with non-frame stores!).
            store_addrs.reverse();
            let mut seen_addrs: BTreeSet<SymExpr> = BTreeSet::new();
            let mut emitted_frame_bound = false;
            for (slot_idx, addr) in store_addrs.into_iter().enumerate() {
                let sa = addr.simplify();
                if !seen_addrs.insert(sa.clone()) {
                    continue;
                }
                let diff = SymExpr::bv_sub(sa.clone(), cur_sp.clone()).simplify();
                let SymExpr::Const(off) = diff else {
                    continue;
                };
                if off > 2040 {
                    continue;
                }
                match &frame_sz {
                    SymExpr::Const(f) => {
                        if *f <= 65536 && off.checked_add(8).is_some_and(|end| end <= *f) {
                            let pre_val = self.state.load_stack(&sa);
                            let bound = if crate::vc::needs_load_binding(&pre_val) {
                                self.bind_fresh_load_param("__spill", pre_val)
                            } else {
                                pre_val
                            };
                            retained.push((sa, bound));
                        }
                    }
                    SymExpr::Param(_) => {
                        if !emitted_frame_bound {
                            self.add_vc(
                                format!("call_{callee_name}#{seq}_frame_no_wrap"),
                                Pred::ULe(frame_sz.clone(), SymExpr::Const(65536)),
                            );
                            emitted_frame_bound = true;
                        }
                        self.add_vc(
                            format!("call_{callee_name}#{seq}_spill_{slot_idx}_in_frame"),
                            Pred::ULe(SymExpr::Const(off + 8), frame_sz.clone()),
                        );
                        let pre_val = self.state.load_stack(&sa);
                        let bound = if crate::vc::needs_load_binding(&pre_val) {
                            self.bind_fresh_load_param("__spill", pre_val)
                        } else {
                            pre_val
                        };
                        retained.push((sa, bound));
                    }
                    _ => {}
                }
            }
        }
        if !retained.is_empty() {
            self.retained_call_spill = true;
        }
        let mem_name = format!("{callee_name}#{seq}_mem");
        self.used_mems.insert(mem_name.clone());
        self.builder_mems.insert(mem_name.clone());
        self.state.stack_mem = SymMem::Init(mem_name);
        for (sa, val) in retained {
            self.state.store_stack(sa, val);
        }
    }

    /// Unconditional return `ret` (`jalr x0, ra, 0`): marks fall-through unreachable (`R7-S4-01`).
    pub fn emit_ret(&mut self) {
        self.emitted = true;
        self.buf.emit_ret();
        self.reachable = false;
    }

    /// Check all obligations of `contract` along an edge whose active assumptions are `edge_assumps`.
    fn check_label_contract(
        &mut self,
        edge_kind: &str,
        id: LabelId,
        contract: &LabelContract,
        edge_assumps: &[Pred],
    ) {
        for (i, pre) in contract.extra_pre.iter().enumerate() {
            self.vcs.push(VerificationCondition::new(
                format!("{edge_kind}_to_{id:?}_pre_{i}"),
                edge_assumps.to_vec(),
                pre.clone(),
            ));
        }
        for (&r, exp) in &contract.expected_regs {
            self.vcs.push(VerificationCondition::new(
                format!("{edge_kind}_to_{id:?}_reg_x{r}"),
                edge_assumps.to_vec(),
                Pred::eq(self.state.reg(r), exp.clone()),
            ));
        }
        for (i, (addr, exp_val)) in contract.expected_stack.iter().enumerate() {
            self.vcs.push(VerificationCondition::new(
                format!("{edge_kind}_to_{id:?}_stack_{i}"),
                edge_assumps.to_vec(),
                Pred::eq(self.state.load_stack(addr), exp_val.clone()),
            ));
        }
    }

    /// Record `(id, contract)` and reject duplicate-ID contract spoofing or jumps to raw
    /// published entry labels unconditionally (`R4-S4-02`, `R4-S4-06`).
    fn register_label_contract(&mut self, id: LabelId, contract: &LabelContract) {
        collect_contract_symbols(contract, &mut self.used_params, &mut self.used_mems);
        if self.published_entry_ids.contains(&id) {
            self.vcs.push(VerificationCondition::new(
                format!("hoare_forbidden_jump_to_raw_entry_{id:?}"),
                Vec::new(),
                Pred::False,
            ));
        }
        if let Some(prev) = self.label_contracts.get(&id) {
            if prev != contract {
                self.vcs.push(VerificationCondition::new(
                    format!("hoare_label_contract_mismatch_{id:?}"),
                    Vec::new(),
                    Pred::False,
                ));
            }
        } else {
            self.label_contracts.insert(id, contract.clone());
        }
    }

    /// Conditional branch `beqz rs1, target`:
    /// - Spawns VCs for taken branch `(assumptions ∧ reg(rs1) == 0) ==> target.contract`.
    /// - Narrows fall-through assumptions with `reg(rs1) != 0`.
    pub fn emit_relax_beqz(&mut self, rs1: u8, target: &TypedLabelRef) {
        Self::assert_reg(rs1);
        self.register_label_contract(target.id, &target.contract);
        self.emitted = true;
        self.buf.emit_relax_beqz(rs1, target.id);
        if !self.reachable {
            return;
        }
        let cond_val = self.state.reg(rs1);
        // Branching on any expression mentioning `InitReg(SP)` (e.g. `beqz sp, target`)
        // dynamically pins/correlates `InitReg(SP)` on both taken and fallthrough paths (`R9-S4-01`).
        collect_free_params_expr(&cond_val, &mut self.non_sp_params);
        if expr_mentions_init_sp(&cond_val)
            || !self.sp_offset_params.is_disjoint(&self.non_sp_params)
        {
            self.frame_escaped = true;
        }
        let mut taken_assumps = self.state.assumptions.clone();
        taken_assumps.push(Pred::eq(cond_val.clone(), SymExpr::Const(0)));
        self.check_label_contract("beqz", target.id, &target.contract, &taken_assumps);
        self.state
            .assumptions
            .push(Pred::ne(cond_val, SymExpr::Const(0)));
    }

    /// Unconditional jump `j target`: checks `target`'s contract and marks fall-through unreachable.
    pub fn emit_relax_j(&mut self, target: &TypedLabelRef) {
        self.register_label_contract(target.id, &target.contract);
        self.emitted = true;
        self.buf.emit_relax_j(target.id);
        if self.reachable {
            let assumps = self.state.assumptions.clone();
            self.check_label_contract("j", target.id, &target.contract, &assumps);
        }
        self.reachable = false;
    }

    /// Consume the linear `TypedLabelDef` token, placing the label and resetting `SymState`
    /// strictly from `def.contract` (havocing all unspecified registers, stack memory, and
    /// fragment-local entry assumptions so cross-fragment jumps are 100% sound, `R2-S4-01`, `R3-S4-02`).
    pub fn define_label(&mut self, def: TypedLabelDef) {
        self.register_label_contract(def.id, &def.contract);
        if self.reachable {
            let assumps = self.state.assumptions.clone();
            self.check_label_contract("fallthrough", def.id, &def.contract, &assumps);
        }
        self.emitted = true;
        self.buf.define_label(def.id);
        self.reachable = true;
        let lseq = loop {
            self.label_seq += 1;
            let cand = self.label_seq;
            let mem_cand = format!("label#{cand}_stack");
            let fresh_mem = !self.used_mems.contains(&mem_cand);
            let fresh_params = (1..32u8).all(|r| {
                def.contract.expected_regs.contains_key(&r)
                    || !self
                        .used_params
                        .contains(&format!("label#{cand}_havoc_x{r}"))
            });
            if fresh_mem && fresh_params {
                break cand;
            }
        };

        // Reset registers strictly from `def.contract.expected_regs`; havoc all others (`x0` stays 0).
        // `self.frame_escaped` is sticky across `define_label` AND observes any SP leak in `def.contract` (`R5-S4-02`).
        for r in 1..32u8 {
            if let Some(expr) = def.contract.expected_regs.get(&r) {
                let norm = expr.clone().simplify();
                self.observe_reg_write(r, &norm);
                self.state.regs[r as usize] = norm;
            } else {
                let pname = format!("label#{lseq}_havoc_x{r}");
                self.used_params.insert(pname.clone());
                self.builder_params.insert(pname.clone());
                let havoc_expr = SymExpr::Param(pname);
                // Route havoced writes through `observe_reg_write` so havoced `reg::SP`
                // poisons `frame_escaped` and non-SP havoc params enter `non_sp_params` (`R9-S4-01`).
                self.observe_reg_write(r, &havoc_expr);
                self.state.regs[r as usize] = havoc_expr;
            }
        }
        self.state.regs[0] = SymExpr::Const(0);

        // Reset stack memory to a fresh symbolic base plus only the contract's proven slots.
        let mem_name = format!("label#{lseq}_stack");
        self.used_mems.insert(mem_name.clone());
        self.builder_mems.insert(mem_name.clone());
        self.state.stack_mem = SymMem::Init(mem_name);
        for (addr, val) in &def.contract.expected_stack {
            collect_free_params_expr(val, &mut self.non_sp_params);
            if expr_mentions_init_sp(val) {
                self.frame_escaped = true;
            }
            self.state.store_stack(addr.clone(), val.clone());
        }

        // `LabelContract` is strictly self-contained: do NOT inject `self.pre_assumptions`, which
        // may not hold along cross-fragment jump edges in `concat_verified` (`R3-S4-02`).
        for p in &def.contract.extra_pre {
            if pred_leaks_init_sp(p) {
                self.frame_escaped = true;
            }
            collect_sp_and_other_pred_params(
                p,
                &mut self.sp_offset_params,
                &mut self.non_sp_params,
            );
        }
        if !self.sp_offset_params.is_disjoint(&self.non_sp_params) {
            self.frame_escaped = true;
        }
        self.state.assumptions = def.contract.extra_pre;
    }

    /// Define and publish an external entry symbol at offset 0 of this fragment.
    ///
    /// Rejects mid-fragment calls (`R3-S4-04`) and marks `id` as a raw published entry
    /// so any backward or cross-fragment typed jump targeting `id` fails verification (`R4-S4-02`).
    pub fn define_raw_label_and_publish(&mut self, id: LabelId, sym: &str) {
        assert!(
            !self.emitted,
            "define_raw_label_and_publish('{sym}') may only be called at fragment entry before any emission or label"
        );
        self.emitted = true;
        self.published_entry_ids.insert(id);
        self.buf.define_label(id);
        self.buf.publish(sym, id);
    }

    pub fn finish(mut self) -> VerifiedFrag {
        // Whole-fragment soundness guard (`R5-S4-02`): if `InitReg(SP)` escaped anywhere in this
        // fragment (even after an opaque call along a loop back-edge) AND any call retained spills,
        // reject unconditionally.
        if self.frame_escaped && self.retained_call_spill {
            self.vcs.push(VerificationCondition::new(
                "hoare_escaped_frame_spill_retention",
                Vec::new(),
                Pred::False,
            ));
        }
        VerifiedFrag {
            buf: self.buf,
            pre_assumptions: self.pre_assumptions,
            pre_required_sp: self.pre_required_sp,
            pre_required_stack: self.pre_required_stack,
            pre_entry_regs: self.pre_entry_regs,
            pre_entry_mem: self.pre_entry_mem,
            post_state: self.state,
            vcs: self.vcs,
            published_entry_ids: self.published_entry_ids,
            label_contracts: self.label_contracts,
            builder_params: self.builder_params,
            builder_mems: self.builder_mems,
            frame_escaped: self.frame_escaped,
            retained_call_spill: self.retained_call_spill,
            sp_offset_params: self.sp_offset_params,
            non_sp_params: self.non_sp_params,
            fallthrough_reachable: self.reachable,
        }
    }
}

fn expr_mentions_init_sp(e: &SymExpr) -> bool {
    if matches!(e, SymExpr::InitReg(r) if *r == reg::SP) {
        return true;
    }
    e.try_visit_children(&mut |child| {
        let hit = match child {
            crate::vc::SymChild::Expr(sub) => expr_mentions_init_sp(sub),
            crate::vc::SymChild::Mem(mem) => mem_mentions_init_sp(mem),
        };
        if hit { Err(()) } else { Ok(()) }
    })
    .is_err()
}

fn mem_mentions_init_sp(m: &SymMem) -> bool {
    match m {
        SymMem::Init(_) => false,
        SymMem::Store(inner, a, v) => {
            mem_mentions_init_sp(inner) || expr_mentions_init_sp(a) || expr_mentions_init_sp(v)
        }
    }
}

/// Maximum power-of-two hardware stack alignment permitted without poisoning `frame_escaped` (`R8-S4-01`).
/// Larger moduli (e.g. `1 << 63`) or non-powers-of-two (e.g. `3`) can pin concrete high address bits of `InitReg(SP)`.
const MAX_SAFE_SP_ALIGN: u64 = 4096;

fn mem_values_mention_init_sp(m: &SymMem) -> bool {
    match m {
        SymMem::Init(_) => false,
        SymMem::Store(inner, _, v) => expr_mentions_init_sp(v) || mem_values_mention_init_sp(inner),
    }
}

fn collect_mem_value_params(m: &SymMem, out: &mut BTreeSet<String>) {
    match m {
        SymMem::Init(_) => {}
        SymMem::Store(inner, _, v) => {
            collect_mem_value_params(inner, out);
            collect_free_params_expr(v, out);
        }
    }
}

/// Returns `true` iff `e` is composed solely of `Const`, `Param`, `Add`, and `Sub`.
fn expr_is_pure_const_or_param(e: &SymExpr) -> bool {
    match e {
        SymExpr::Const(_) | SymExpr::Param(_) => true,
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            expr_is_pure_const_or_param(a) && expr_is_pure_const_or_param(b)
        }
        SymExpr::InitReg(_)
        | SymExpr::PoolAddr(_)
        | SymExpr::Sym(_)
        | SymExpr::And(_, _)
        | SymExpr::Or(_, _)
        | SymExpr::Xor(_, _)
        | SymExpr::Shl(_, _)
        | SymExpr::LShr(_, _)
        | SymExpr::AShr(_, _)
        | SymExpr::Mul(_, _)
        | SymExpr::Select(_, _) => false,
    }
}

/// Returns `true` iff `e` is composed solely of `InitReg(SP)`, `Const`, `Param`, `Add`, and `Sub`.
fn expr_is_pure_sp_offset(e: &SymExpr) -> bool {
    match e {
        SymExpr::InitReg(r) => *r == reg::SP,
        SymExpr::Const(_) | SymExpr::Param(_) => true,
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            expr_is_pure_sp_offset(a) && expr_is_pure_sp_offset(b)
        }
        SymExpr::PoolAddr(_)
        | SymExpr::Sym(_)
        | SymExpr::And(_, _)
        | SymExpr::Or(_, _)
        | SymExpr::Xor(_, _)
        | SymExpr::Shl(_, _)
        | SymExpr::LShr(_, _)
        | SymExpr::AShr(_, _)
        | SymExpr::Mul(_, _)
        | SymExpr::Select(_, _) => false,
    }
}

#[inline]
fn is_safe_sp_alignment(a: &SymExpr, align: u64) -> bool {
    (1..=MAX_SAFE_SP_ALIGN).contains(&align) && align.is_power_of_two() && expr_is_pure_sp_offset(a)
}

fn pred_mentions_init_sp(p: &Pred) -> bool {
    match p {
        Pred::True | Pred::False => false,
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => expr_mentions_init_sp(a) || expr_mentions_init_sp(b),
        Pred::Aligned(a, _) => expr_mentions_init_sp(a),
        Pred::Not(sub) => pred_mentions_init_sp(sub),
        Pred::Implies(a, b) => pred_mentions_init_sp(a) || pred_mentions_init_sp(b),
        Pred::And(ps) | Pred::Or(ps) => ps.iter().any(pred_mentions_init_sp),
    }
}

/// Returns `true` iff `p` mentions `InitReg(SP)` in any way other than a positive
/// `Pred::Aligned(pure_sp_offset, align)` with power-of-two `1 <= align <= MAX_SAFE_SP_ALIGN`
/// (preventing semantic aliasing or bit-pinning assumptions such as `Aligned(SP - c, 1<<63)` or
/// `InitReg(A0) == InitReg(SP) - 16` from slipping past spill retention, `R5-S4-02`, `R8-S4-01`).
fn pred_leaks_init_sp(p: &Pred) -> bool {
    match p {
        Pred::True | Pred::False => false,
        Pred::Aligned(a, align) => expr_mentions_init_sp(a) && !is_safe_sp_alignment(a, *align),
        Pred::And(ps) => ps.iter().any(pred_leaks_init_sp),
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => expr_mentions_init_sp(a) || expr_mentions_init_sp(b),
        Pred::Not(sub) => pred_mentions_init_sp(sub),
        Pred::Implies(a, b) => pred_mentions_init_sp(a) || pred_mentions_init_sp(b),
        Pred::Or(ps) => ps.iter().any(pred_mentions_init_sp),
    }
}

/// Partition `Param` names in `p` into those appearing inside safe SP-alignment predicates
/// (`sp_params`) vs those appearing in any other predicate (`other_params`). Any overlap lets
/// another assumption correlate `InitReg(SP)` with an aliasable address (`R8-S4-01`).
fn collect_sp_and_other_pred_params(
    p: &Pred,
    sp_params: &mut BTreeSet<String>,
    other_params: &mut BTreeSet<String>,
) {
    match p {
        Pred::True | Pred::False => {}
        Pred::And(ps) => {
            for sub in ps {
                collect_sp_and_other_pred_params(sub, sp_params, other_params);
            }
        }
        Pred::Aligned(a, align) if expr_mentions_init_sp(a) && is_safe_sp_alignment(a, *align) => {
            collect_free_params_expr(a, sp_params);
        }
        other => collect_free_params_pred(other, other_params),
    }
}

fn collect_free_mems_expr(e: &SymExpr, out: &mut BTreeSet<String>) {
    let _ = e.try_visit_children(&mut |child| {
        match child {
            crate::vc::SymChild::Expr(sub) => collect_free_mems_expr(sub, out),
            crate::vc::SymChild::Mem(mem) => collect_free_mems_mem(mem, out),
        }
        Ok::<(), ()>(())
    });
}

fn collect_free_mems_mem(m: &SymMem, out: &mut BTreeSet<String>) {
    match m {
        SymMem::Init(name) => {
            out.insert(name.clone());
        }
        SymMem::Store(inner, a, v) => {
            collect_free_mems_mem(inner, out);
            collect_free_mems_expr(a, out);
            collect_free_mems_expr(v, out);
        }
    }
}

fn collect_free_mems_pred(p: &Pred, out: &mut BTreeSet<String>) {
    match p {
        Pred::True | Pred::False => {}
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => {
            collect_free_mems_expr(a, out);
            collect_free_mems_expr(b, out);
        }
        Pred::Aligned(a, _) => collect_free_mems_expr(a, out),
        Pred::Not(sub) => collect_free_mems_pred(sub, out),
        Pred::Implies(a, b) => {
            collect_free_mems_pred(a, out);
            collect_free_mems_pred(b, out);
        }
        Pred::And(ps) | Pred::Or(ps) => {
            for sub in ps {
                collect_free_mems_pred(sub, out);
            }
        }
    }
}

fn collect_contract_symbols(
    c: &LabelContract,
    params: &mut BTreeSet<String>,
    mems: &mut BTreeSet<String>,
) {
    for e in c.expected_regs.values() {
        collect_free_params_expr(e, params);
        collect_free_mems_expr(e, mems);
    }
    for (a, v) in &c.expected_stack {
        collect_free_params_expr(a, params);
        collect_free_mems_expr(a, mems);
        collect_free_params_expr(v, params);
        collect_free_mems_expr(v, mems);
    }
    for p in &c.extra_pre {
        collect_free_params_pred(p, params);
        collect_free_mems_pred(p, mems);
    }
}

fn collect_free_params_expr(e: &SymExpr, out: &mut BTreeSet<String>) {
    if let SymExpr::Param(p) = e {
        out.insert(p.clone());
        return;
    }
    let _ = e.try_visit_children(&mut |child| {
        match child {
            crate::vc::SymChild::Expr(sub) => collect_free_params_expr(sub, out),
            crate::vc::SymChild::Mem(mem) => collect_free_params_mem(mem, out),
        }
        Ok::<(), ()>(())
    });
}

fn collect_free_params_mem(m: &SymMem, out: &mut BTreeSet<String>) {
    if let SymMem::Store(inner, a, v) = m {
        collect_free_params_mem(inner, out);
        collect_free_params_expr(a, out);
        collect_free_params_expr(v, out);
    }
}

fn collect_free_params_pred(p: &Pred, out: &mut BTreeSet<String>) {
    match p {
        Pred::True | Pred::False => {}
        Pred::Eq(a, b)
        | Pred::Ne(a, b)
        | Pred::ULt(a, b)
        | Pred::ULe(a, b)
        | Pred::SLt(a, b)
        | Pred::SLe(a, b) => {
            collect_free_params_expr(a, out);
            collect_free_params_expr(b, out);
        }
        Pred::Aligned(a, _) => collect_free_params_expr(a, out),
        Pred::Not(sub) => collect_free_params_pred(sub, out),
        Pred::Implies(a, b) => {
            collect_free_params_pred(a, out);
            collect_free_params_pred(b, out);
        }
        Pred::And(ps) | Pred::Or(ps) => {
            for sub in ps {
                collect_free_params_pred(sub, out);
            }
        }
    }
}

/// Propositional Hoare splice (`concat_verified`):
/// Instantiates `body`'s symbolic parameters (e.g., `frame_sz := 16`), spawns VCs proving
/// `Post(pro) ==> Pre(body)` across ALL registers `x1..=x31`, assumptions, and extensional
/// stack memory (`pro.post_state.stack_mem == body.pre_entry_mem`), verifies label contract
/// coherence and builder-symbol freshness, and merges both fragments!
pub fn concat_verified(
    pro: VerifiedFrag,
    body: VerifiedFrag,
    bindings: &BTreeMap<String, SymExpr>,
) -> VerifiedFrag {
    // 0. Whole-fragment hygiene checks — ALWAYS unconditional (`assumptions = vec![]`),
    //    never contingent on dead-fallthrough reachability (`R4-S4-01`, `02`, `05`, `06`)!
    let mut unconditional_vcs = Vec::new();

    let mut pro_params = pro.builder_params.clone();
    let mut pro_mems = pro.builder_mems.clone();
    for p in &pro.pre_assumptions {
        collect_free_params_pred(p, &mut pro_params);
        collect_free_mems_pred(p, &mut pro_mems);
    }
    if let Some(sp) = &pro.pre_required_sp {
        collect_free_params_expr(sp, &mut pro_params);
        collect_free_mems_expr(sp, &mut pro_mems);
    }
    for (a, v) in &pro.pre_required_stack {
        collect_free_params_expr(a, &mut pro_params);
        collect_free_mems_expr(a, &mut pro_mems);
        collect_free_params_expr(v, &mut pro_params);
        collect_free_mems_expr(v, &mut pro_mems);
    }
    for reg_expr in pro.pre_entry_regs.iter().skip(1) {
        collect_free_params_expr(reg_expr, &mut pro_params);
        collect_free_mems_expr(reg_expr, &mut pro_mems);
    }
    collect_free_params_mem(&pro.pre_entry_mem, &mut pro_params);
    collect_free_mems_mem(&pro.pre_entry_mem, &mut pro_mems);
    for reg_expr in pro.post_state.regs.iter().skip(1) {
        collect_free_params_expr(reg_expr, &mut pro_params);
        collect_free_mems_expr(reg_expr, &mut pro_mems);
    }
    collect_free_params_mem(&pro.post_state.stack_mem, &mut pro_params);
    collect_free_mems_mem(&pro.post_state.stack_mem, &mut pro_mems);
    for p in &pro.post_state.assumptions {
        collect_free_params_pred(p, &mut pro_params);
        collect_free_mems_pred(p, &mut pro_mems);
    }
    for c in pro.label_contracts.values() {
        collect_contract_symbols(c, &mut pro_params, &mut pro_mems);
    }
    for (_, vc) in pro.vcs.iter() {
        for p in &vc.assumptions {
            collect_free_params_pred(p, &mut pro_params);
            collect_free_mems_pred(p, &mut pro_mems);
        }
        collect_free_params_pred(&vc.goal, &mut pro_params);
        collect_free_mems_pred(&vc.goal, &mut pro_mems);
    }

    // 0a. Forbid `bindings` from capturing `pro` params OR instantiating/capturing `body`'s
    //     builder-minted fresh call/label params or memory bases (`R4-S4-01`, `R5-S4-01`).
    let mut bind_val_params = BTreeSet::new();
    let mut bind_val_mems = BTreeSet::new();
    for (k, v) in bindings {
        if pro_params.contains(k) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_param_capture_{k}"),
                Vec::new(),
                Pred::False,
            ));
        }
        if body.builder_params.contains(k) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_builder_param_bind_{k}"),
                Vec::new(),
                Pred::False,
            ));
        }
        collect_free_params_expr(v, &mut bind_val_params);
        collect_free_mems_expr(v, &mut bind_val_mems);
    }
    for p in &bind_val_params {
        if body.builder_params.contains(p) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_binding_val_captures_body_param_{p}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }
    for m in &bind_val_mems {
        if body.builder_mems.contains(m) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_binding_val_captures_body_mem_{m}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }

    // 0b. Check builder-minted fresh `Param` and `SymMem` disjointness across `pro` and `body` (`R4-S4-05`).
    for bp in &body.builder_params {
        if pro_params.contains(bp) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_param_collision_{bp}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }
    for bm in &body.builder_mems {
        if pro_mems.contains(bm) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_mem_collision_{bm}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }

    // 0c. Verify label contract agreement, forbid published entries in trailing `body` (`R5-S4-03`),
    //     and forbid cross-fragment jumps to raw published entries (`R4-S4-02`, `R4-S4-06`).
    for &lid in &body.published_entry_ids {
        unconditional_vcs.push(VerificationCondition::new(
            format!("hoare_splice_body_published_entry_{lid:?}"),
            Vec::new(),
            Pred::False,
        ));
    }
    let mut merged_published = pro.published_entry_ids.clone();
    merged_published.extend(body.published_entry_ids.iter().copied());
    let mut merged_contracts = pro.label_contracts.clone();
    for (&lid, b_contract) in &body.label_contracts {
        let inst_c = b_contract.instantiate(bindings);
        if merged_published.contains(&lid) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_forbidden_jump_to_raw_entry_{lid:?}"),
                Vec::new(),
                Pred::False,
            ));
        }
        if let Some(p_contract) = merged_contracts.get(&lid) {
            if p_contract != &inst_c {
                unconditional_vcs.push(VerificationCondition::new(
                    format!("hoare_splice_label_contract_mismatch_{lid:?}"),
                    Vec::new(),
                    Pred::False,
                ));
            }
        } else {
            merged_contracts.insert(lid, inst_c);
        }
    }
    for &lid in pro.label_contracts.keys() {
        if body.published_entry_ids.contains(&lid) {
            unconditional_vcs.push(VerificationCondition::new(
                format!("hoare_splice_forbidden_jump_to_raw_entry_{lid:?}"),
                Vec::new(),
                Pred::False,
            ));
        }
    }

    // 0d. Cross-fragment SP-escape vs caller-spill-retention coherence (`R5-S4-02`, `R8-S4-01`).
    let mut combined_sp_params = pro.sp_offset_params.clone();
    let mut combined_non_sp_params = pro.non_sp_params.clone();
    let mut bindings_escape = bindings.values().any(expr_mentions_init_sp);
    for p in &body.sp_offset_params {
        if let Some(bound) = bindings.get(p) {
            if !expr_is_pure_const_or_param(bound) {
                bindings_escape = true;
            }
            collect_free_params_expr(bound, &mut combined_sp_params);
        } else {
            combined_sp_params.insert(p.clone());
        }
    }
    for p in &body.non_sp_params {
        if let Some(bound) = bindings.get(p) {
            collect_free_params_expr(bound, &mut combined_non_sp_params);
        } else {
            combined_non_sp_params.insert(p.clone());
        }
    }
    for p in &body.pre_assumptions {
        let inst_p = p.instantiate(bindings);
        if pred_leaks_init_sp(&inst_p) {
            bindings_escape = true;
        }
        collect_sp_and_other_pred_params(
            &inst_p,
            &mut combined_sp_params,
            &mut combined_non_sp_params,
        );
    }
    for (idx, r) in body.pre_entry_regs.iter().enumerate().skip(1) {
        let inst_r = r.instantiate(bindings);
        if idx == reg::SP as usize {
            if !(expr_mentions_init_sp(&inst_r) && expr_is_pure_sp_offset(&inst_r)) {
                bindings_escape = true;
            } else {
                collect_free_params_expr(&inst_r, &mut combined_sp_params);
            }
        } else {
            if expr_mentions_init_sp(&inst_r) {
                bindings_escape = true;
            }
            collect_free_params_expr(&inst_r, &mut combined_non_sp_params);
        }
    }
    let inst_body_mem = body.pre_entry_mem.instantiate(bindings);
    collect_mem_value_params(&inst_body_mem, &mut combined_non_sp_params);
    if mem_values_mention_init_sp(&inst_body_mem) {
        bindings_escape = true;
    }
    for c in body.label_contracts.values() {
        let inst_c = c.instantiate(bindings);
        for p in &inst_c.extra_pre {
            if pred_leaks_init_sp(p) {
                bindings_escape = true;
            }
            collect_sp_and_other_pred_params(
                p,
                &mut combined_sp_params,
                &mut combined_non_sp_params,
            );
        }
        for (&r, expr) in &inst_c.expected_regs {
            if r == reg::ZERO {
                continue;
            }
            if r == reg::SP {
                if !(expr_mentions_init_sp(expr) && expr_is_pure_sp_offset(expr)) {
                    bindings_escape = true;
                } else {
                    collect_free_params_expr(expr, &mut combined_sp_params);
                }
            } else {
                if expr_mentions_init_sp(expr) {
                    bindings_escape = true;
                }
                collect_free_params_expr(expr, &mut combined_non_sp_params);
            }
        }
        for val in inst_c.expected_stack.values() {
            if expr_mentions_init_sp(val) {
                bindings_escape = true;
            }
            collect_free_params_expr(val, &mut combined_non_sp_params);
        }
    }
    if !combined_sp_params.is_disjoint(&combined_non_sp_params) {
        bindings_escape = true;
    }
    let combined_escaped = pro.frame_escaped || body.frame_escaped || bindings_escape;
    let combined_retained = pro.retained_call_spill || body.retained_call_spill;
    if combined_escaped && combined_retained {
        unconditional_vcs.push(VerificationCondition::new(
            "hoare_splice_escaped_frame_spill_retention",
            Vec::new(),
            Pred::False,
        ));
    }

    // 0e. Enforce RV64I hardwired `x0 == 0` on spliced fragment states (`R6-S4-03`, `R7-S4-02`).
    if pro.pre_entry_regs[0] != SymExpr::Const(0)
        || body.pre_entry_regs[0] != SymExpr::Const(0)
        || pro.post_state.regs[0] != SymExpr::Const(0)
        || body.post_state.regs[0] != SymExpr::Const(0)
    {
        unconditional_vcs.push(VerificationCondition::new(
            "hoare_splice_x0_must_be_zero",
            Vec::new(),
            Pred::False,
        ));
    }

    // 0f. Sequential Hoare splicing requires `pro` to fall through into `body` (`R7-S4-01`).
    if !pro.fallthrough_reachable {
        unconditional_vcs.push(VerificationCondition::new(
            "hoare_splice_pro_unreachable_fallthrough",
            Vec::new(),
            Pred::False,
        ));
    }

    let mut vcs = pro.vcs.combine(instantiate_vcset(&body.vcs, bindings));
    for vc in unconditional_vcs {
        vcs.push(vc);
    }

    // 1. Check `pro`'s exit registers satisfy `body`'s exact entry register expectations across ALL 31
    //    writable registers (`x1..=x31`, honoring custom `body.pre_entry_regs`, `R2-S4-02`, `R4-S4-04`).
    for r in 1..32u8 {
        let expected = body.pre_entry_regs[r as usize].instantiate(bindings);
        let actual = pro.post_state.reg(r);
        if r == reg::SP && body.pre_required_sp.is_some() {
            vcs.push(VerificationCondition::new(
                "hoare_splice_sp",
                pro.post_state.assumptions.clone(),
                Pred::eq(actual, expected),
            ));
        } else if actual != expected {
            vcs.push(VerificationCondition::new(
                format!("hoare_splice_reg_x{r}"),
                pro.post_state.assumptions.clone(),
                Pred::eq(actual, expected),
            ));
        }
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

    // 3. Check `pro`'s saved stack slots satisfy `body`'s required saved-register slots.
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

    // 4. Enforce exact extensional memory equality `pro.post_state.stack_mem == body.pre_entry_mem`
    //    across the UNION of store addresses in BOTH `pro` AND `body` (`R3-S4-01`, `R4-S4-04`)!
    let body_entry_mem = body.pre_entry_mem.instantiate(bindings);
    let mut store_addrs: Vec<SymExpr> = Vec::new();
    let mut cur_mem = &pro.post_state.stack_mem;
    let pro_base = loop {
        match cur_mem {
            SymMem::Init(name) => break name.as_str(),
            SymMem::Store(inner, addr, _) => {
                store_addrs.push(addr.as_ref().clone());
                cur_mem = inner;
            }
        }
    };
    let mut body_cur = &body_entry_mem;
    let body_base = loop {
        match body_cur {
            SymMem::Init(name) => break name.as_str(),
            SymMem::Store(inner, addr, _) => {
                store_addrs.push(addr.as_ref().clone());
                body_cur = inner;
            }
        }
    };
    if pro_base != body_base {
        vcs.push(VerificationCondition::new(
            "hoare_splice_mem_base",
            pro.post_state.assumptions.clone(),
            Pred::False,
        ));
    }
    let mut checked_addrs = BTreeSet::new();
    for (i, sa) in store_addrs.iter().enumerate() {
        let norm_sa = sa.simplify();
        if !checked_addrs.insert(norm_sa.clone()) {
            continue;
        }
        let actual = pro.post_state.load_stack(&norm_sa);
        let expected = SymExpr::select(body_entry_mem.clone(), norm_sa).simplify();
        vcs.push(VerificationCondition::new(
            format!("hoare_splice_mem_store_{i}"),
            pro.post_state.assumptions.clone(),
            Pred::eq(actual, expected),
        ));
    }

    let combined_buf = pro.buf.combine(body.buf);
    let mut inst_post = body.post_state.instantiate(bindings);
    inst_post
        .used_callee_saved
        .extend(pro.post_state.used_callee_saved);
    let mut merged_bparams = pro.builder_params;
    merged_bparams.extend(body.builder_params);
    let mut merged_bmems = pro.builder_mems;
    merged_bmems.extend(body.builder_mems);

    VerifiedFrag {
        buf: combined_buf,
        pre_assumptions: pro.pre_assumptions,
        pre_required_sp: pro.pre_required_sp,
        pre_required_stack: pro.pre_required_stack,
        pre_entry_regs: pro.pre_entry_regs,
        pre_entry_mem: pro.pre_entry_mem,
        post_state: inst_post,
        vcs,
        published_entry_ids: merged_published,
        label_contracts: merged_contracts,
        builder_params: merged_bparams,
        builder_mems: merged_bmems,
        frame_escaped: combined_escaped,
        retained_call_spill: combined_retained,
        sp_offset_params: combined_sp_params,
        non_sp_params: combined_non_sp_params,
        fallthrough_reachable: body.fallthrough_reachable,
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
    assert!(
        stack_align >= 16 && stack_align.is_power_of_two(),
        "build_fn_log_add requires power-of-two stack_align >= 16, got {stack_align}"
    );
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

    let mut shared_stack = BTreeMap::new();
    shared_stack.insert(
        SymExpr::bv_add(sp_after_pro.clone(), SymExpr::Const(8)).simplify(),
        SymExpr::InitReg(reg::RA),
    );
    shared_stack.insert(sp_after_pro.clone().simplify(), SymExpr::InitReg(reg::S0));

    let mut zero_regs = BTreeMap::new();
    zero_regs.insert(reg::SP, sp_after_pro.clone());
    let (ref_zero, def_zero) = split_typed_label_with_contract(
        LabelId::new(1, 1),
        LabelContract {
            expected_regs: zero_regs,
            expected_stack: shared_stack.clone(),
            extra_pre: vec![
                Pred::aligned(sp_after_pro.clone(), stack_align),
                Pred::eq(expected_sum.clone(), SymExpr::Const(0)),
            ],
        },
    );

    let mut done_regs = BTreeMap::new();
    done_regs.insert(reg::SP, sp_after_pro.clone());
    done_regs.insert(reg::A0, expected_sum.clone());
    let (ref_done, def_done) = split_typed_label_with_contract(
        LabelId::new(1, 2),
        LabelContract {
            expected_regs: done_regs,
            expected_stack: shared_stack,
            extra_pre: vec![Pred::aligned(sp_after_pro.clone(), stack_align)],
        },
    );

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
    body.emit_opaque_call_arity("fn_report", stack_align, 1);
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
    // Postcondition VCs for `fn_log_add` (checked immediately before `ret`, while reachable):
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
    body.emit_ret();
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
        let escaped_backend = c
            .backend
            .replace('\\', "\\\\")
            .replace(' ', "\\s")
            .replace('\t', "\\t")
            .replace('\n', "\\n")
            .replace('\r', "\\r");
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
    root.insert("bin", LazyArtifact::eager(Artifact::dir(bin_dir)));
    root.insert("proofs", LazyArtifact::eager(Artifact::dir(proofs_dir)));
    Ok((root, bin_hash))
}

fn align_up(align: u64, n: u64) -> u64 {
    if align <= 1 {
        return n;
    }
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}
