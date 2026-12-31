//! Deterministic, zero-dependency `QF_ABV` (Quantifier-Free Arrays + 64-bit BitVectors)
//! Ackermannizer & Tseitin bit-blaster, plus pluggable LRAT-verified SAT solver integration.
//!
//! Lowering guarantees exact SMT-LIB2 `(_ BitVec 64)` & `(Array (_ BitVec 64) (_ BitVec 64))`
//! semantics (including overshift-to-zero / overshift-to-sign-bit, two's-complement wraparound,
//! and McCarthy functional array congruence).
//!
//! Every `UNSAT` claim from an untrusted [`SatDiscoveryBackend`] is checked locally by
//! [`verify_lrat`] before returning [`VerifyOutcome::Valid`]. Every `SAT` model is decoded into
//! concrete 64-bit symbol assignments and evaluated directly against the VC to confirm it is a
//! genuine counterexample!

use std::collections::BTreeMap;
use std::time::Duration;

use glam_hash::GoalHash;

use crate::lrat::{CnfFormula, LratProof, verify_lrat};
use crate::vc::{
    BuiltInSymbolicSolver, Pred, ProofCertificate, SolverBackend, SymExpr, SymMem,
    VerificationCondition, VerifyOutcome,
};

/// Fixed literal representing boolean `true` (asserted as clause #1 `[1]`).
const TRUE_LIT: i32 = 1;
const FALSE_LIT: i32 = -1;

/// Limits guarding bit-blasting against pathological nonlinear/giant-array blowups
/// (when exceeded, Tier 3 external SMT escalation can take over cleanly).
#[derive(Clone, Debug)]
pub struct BitBlastLimits {
    pub max_clauses: usize,
    pub max_ack_reads_per_mem: usize,
    pub allow_symbolic_mul: bool,
}

impl Default for BitBlastLimits {
    fn default() -> Self {
        Self {
            max_clauses: 250_000,
            max_ack_reads_per_mem: 48,
            allow_symbolic_mul: true,
        }
    }
}

/// Reason a VC could not be bit-blasted within configured limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitBlastError {
    ClauseLimitExceeded {
        limit: usize,
    },
    VarLimitExceeded {
        limit: usize,
    },
    ArrayReadLimitExceeded {
        mem: String,
        count: usize,
        limit: usize,
    },
    SymbolicMulDisabled,
    UnsupportedAlignment(u64),
}

impl std::fmt::Display for BitBlastError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BitBlastError::ClauseLimitExceeded { limit } => {
                write!(f, "bit-blast clause limit exceeded ({limit})")
            }
            BitBlastError::VarLimitExceeded { limit } => {
                write!(f, "bit-blast variable limit exceeded ({limit})")
            }
            BitBlastError::ArrayReadLimitExceeded { mem, count, limit } => {
                write!(
                    f,
                    "bit-blast array read limit exceeded on '{mem}' ({count} > {limit})"
                )
            }
            BitBlastError::SymbolicMulDisabled => {
                write!(f, "symbolic 64x64 multiplication disabled in bit-blaster")
            }
            BitBlastError::UnsupportedAlignment(align) => {
                write!(
                    f,
                    "non-power-of-two alignment {align} requires external SMT escalation"
                )
            }
        }
    }
}

/// 64 LSB-first CNF literals representing a 64-bit bitvector.
pub type Bv64 = [i32; 64];
/// Ackermannized initial-memory read sites `(addr_bits, value_bits)` grouped by array name.
pub type MemReadMap = BTreeMap<String, Vec<(Bv64, Bv64)>>;

/// Canonical bit-blasted CNF encoding of `assumptions /\ !goal`, together with
/// variable mappings for exact 64-bit counterexample extraction.
#[derive(Clone, Debug)]
pub struct BitBlastedVc {
    pub cnf: CnfFormula,
    /// Map from canonical symbol name (`"sym:x"`, `"reg:r2"`, `"param:n"`, `"pool:0"`)
    /// to its 64 LSB-first CNF literals.
    pub sym_bits: BTreeMap<String, Bv64>,
    /// Bit-blasted initial-memory read sites for counterexample reporting.
    pub mem_reads: MemReadMap,
}

impl BitBlastedVc {
    /// Decode a 1-indexed SAT assignment into concrete `u64` values for every symbol.
    pub fn decode_counterexample(&self, model: &[bool]) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for (name, bits) in &self.sym_bits {
            out.insert(name.clone(), decode_bv64(bits, model));
        }
        out
    }

    /// Decode a 1-indexed SAT assignment into `(sym_env, mem_env)` for concrete evaluation.
    pub fn decode_full_model(
        &self,
        model: &[bool],
    ) -> (BTreeMap<String, u64>, BTreeMap<(String, u64), u64>) {
        let mut sym_env = BTreeMap::new();
        for (name, bits) in &self.sym_bits {
            let val = decode_bv64(bits, model);
            sym_env.insert(name.clone(), val);
        }
        let mut mem_env = BTreeMap::new();
        for (mname, reads) in &self.mem_reads {
            for (addr_bits, val_bits) in reads {
                let addr = decode_bv64(addr_bits, model);
                let val = decode_bv64(val_bits, model);
                mem_env.insert((mname.clone(), addr), val);
            }
        }
        (sym_env, mem_env)
    }

    /// Independently confirm that a SAT model genuinely refutes `vc`
    /// (`all assumptions true` AND `goal false` under exact 64-bit semantics).
    pub fn verify_counterexample(
        &self,
        vc: &VerificationCondition,
        model: &[bool],
    ) -> Result<(), String> {
        let (sym_env, mem_env) = self.decode_full_model(model);
        for (idx, a) in vc.relevant_assumptions().iter().enumerate() {
            if !eval_pred_concrete(a, &sym_env, &mem_env) {
                return Err(format!(
                    "decoded model violates assumption #{idx} ({})",
                    a.to_smt2()
                ));
            }
        }
        if eval_pred_concrete(&vc.goal, &sym_env, &mem_env) {
            return Err(format!(
                "decoded model satisfies goal ({}) instead of refuting it",
                vc.goal.to_smt2()
            ));
        }
        Ok(())
    }

    /// Format a decoded counterexample compactly for diagnostics.
    pub fn format_counterexample(&self, model: &[bool]) -> String {
        let vals = self.decode_counterexample(model);
        if vals.is_empty() {
            return "counterexample (no free symbols)".into();
        }
        let parts: Vec<String> = vals
            .iter()
            .map(|(k, v)| {
                let short = k.strip_prefix("sym:").unwrap_or(k);
                format!("{short}=0x{v:x} ({v})")
            })
            .collect();
        format!("counterexample: {}", parts.join(", "))
    }
}

fn decode_bv64(bits: &[i32; 64], model: &[bool]) -> u64 {
    let mut acc = 0u64;
    for (i, &lit) in bits.iter().enumerate() {
        let val = if lit == TRUE_LIT {
            true
        } else if lit == FALSE_LIT {
            false
        } else {
            let v = lit.unsigned_abs() as usize;
            let raw = model.get(v).copied().unwrap_or(false);
            if lit > 0 { raw } else { !raw }
        };
        if val {
            acc |= 1u64 << i;
        }
    }
    acc
}

/// Canonical, deterministic `QF_ABV` -> CNF bit-blaster.
struct BitBlaster {
    cnf: CnfFormula,
    limits: BitBlastLimits,
    sym_bits: BTreeMap<String, Bv64>,
    mem_reads: MemReadMap,
}

impl BitBlaster {
    fn new(limits: BitBlastLimits) -> Self {
        let mut cnf = CnfFormula::new();
        let t = cnf.new_var();
        debug_assert_eq!(t, TRUE_LIT);
        cnf.add_clause(vec![TRUE_LIT]);
        Self {
            cnf,
            limits,
            sym_bits: BTreeMap::new(),
            mem_reads: BTreeMap::new(),
        }
    }

    fn check_limit(&self) -> Result<(), BitBlastError> {
        if self.cnf.clauses.len() > self.limits.max_clauses {
            Err(BitBlastError::ClauseLimitExceeded {
                limit: self.limits.max_clauses,
            })
        } else if (self.cnf.num_vars as usize) > crate::lrat::MAX_LRAT_VAR {
            Err(BitBlastError::VarLimitExceeded {
                limit: crate::lrat::MAX_LRAT_VAR,
            })
        } else {
            Ok(())
        }
    }

    fn add_clause(&mut self, cl: Vec<i32>) -> Result<(), BitBlastError> {
        if cl.contains(&TRUE_LIT) {
            return Ok(());
        }
        let mut filtered: Vec<i32> = cl.into_iter().filter(|&l| l != FALSE_LIT).collect();
        filtered.sort_unstable();
        filtered.dedup();
        // Drop tautological clauses (`l` and `-l` both present).
        for &l in &filtered {
            if filtered.binary_search(&(-l)).is_ok() {
                return Ok(());
            }
        }
        self.cnf.add_clause(filtered);
        self.check_limit()
    }

    fn fresh_bv64(&mut self) -> Result<[i32; 64], BitBlastError> {
        let mut bits = [0i32; 64];
        for b in &mut bits {
            *b = self.cnf.new_var();
        }
        self.check_limit()?;
        Ok(bits)
    }

    fn const_bv64(c: u64) -> [i32; 64] {
        let mut bits = [FALSE_LIT; 64];
        for (i, b) in bits.iter_mut().enumerate() {
            if (c >> i) & 1 != 0 {
                *b = TRUE_LIT;
            }
        }
        bits
    }

    fn try_as_const(bits: &[i32; 64]) -> Option<u64> {
        let mut acc = 0u64;
        for (i, &b) in bits.iter().enumerate() {
            if b == TRUE_LIT {
                acc |= 1u64 << i;
            } else if b != FALSE_LIT {
                return None;
            }
        }
        Some(acc)
    }

    fn mk_and(&mut self, a: i32, b: i32) -> Result<i32, BitBlastError> {
        if a == FALSE_LIT || b == FALSE_LIT || a == -b {
            return Ok(FALSE_LIT);
        }
        if a == TRUE_LIT {
            return Ok(b);
        }
        if b == TRUE_LIT || a == b {
            return Ok(a);
        }
        let o = self.cnf.new_var();
        self.add_clause(vec![-o, a])?;
        self.add_clause(vec![-o, b])?;
        self.add_clause(vec![o, -a, -b])?;
        Ok(o)
    }

    fn mk_or(&mut self, a: i32, b: i32) -> Result<i32, BitBlastError> {
        Ok(-self.mk_and(-a, -b)?)
    }

    fn mk_xor(&mut self, a: i32, b: i32) -> Result<i32, BitBlastError> {
        if a == FALSE_LIT {
            return Ok(b);
        }
        if b == FALSE_LIT {
            return Ok(a);
        }
        if a == TRUE_LIT {
            return Ok(-b);
        }
        if b == TRUE_LIT {
            return Ok(-a);
        }
        if a == b {
            return Ok(FALSE_LIT);
        }
        if a == -b {
            return Ok(TRUE_LIT);
        }
        let o = self.cnf.new_var();
        self.add_clause(vec![-a, -b, -o])?;
        self.add_clause(vec![a, b, -o])?;
        self.add_clause(vec![a, -b, o])?;
        self.add_clause(vec![-a, b, o])?;
        Ok(o)
    }

    fn mk_xnor(&mut self, a: i32, b: i32) -> Result<i32, BitBlastError> {
        Ok(-self.mk_xor(a, b)?)
    }

    fn mk_ite(&mut self, c: i32, t: i32, e: i32) -> Result<i32, BitBlastError> {
        if c == TRUE_LIT {
            return Ok(t);
        }
        if c == FALSE_LIT {
            return Ok(e);
        }
        if t == e {
            return Ok(t);
        }
        if t == TRUE_LIT {
            return self.mk_or(c, e);
        }
        if t == FALSE_LIT {
            return self.mk_and(-c, e);
        }
        if e == TRUE_LIT {
            return self.mk_or(-c, t);
        }
        if e == FALSE_LIT {
            return self.mk_and(c, t);
        }
        let o = self.cnf.new_var();
        self.add_clause(vec![-c, -t, o])?;
        self.add_clause(vec![-c, t, -o])?;
        self.add_clause(vec![c, -e, o])?;
        self.add_clause(vec![c, e, -o])?;
        Ok(o)
    }

    fn mk_and_all(&mut self, lits: &[i32]) -> Result<i32, BitBlastError> {
        let mut cur = TRUE_LIT;
        for &l in lits {
            cur = self.mk_and(cur, l)?;
            if cur == FALSE_LIT {
                return Ok(FALSE_LIT);
            }
        }
        Ok(cur)
    }

    fn mk_or_all(&mut self, lits: &[i32]) -> Result<i32, BitBlastError> {
        let mut cur = FALSE_LIT;
        for &l in lits {
            cur = self.mk_or(cur, l)?;
            if cur == TRUE_LIT {
                return Ok(TRUE_LIT);
            }
        }
        Ok(cur)
    }

    fn mk_bv_ite(
        &mut self,
        c: i32,
        t: &[i32; 64],
        e: &[i32; 64],
    ) -> Result<[i32; 64], BitBlastError> {
        if c == TRUE_LIT {
            return Ok(*t);
        }
        if c == FALSE_LIT {
            return Ok(*e);
        }
        let mut out = [FALSE_LIT; 64];
        for i in 0..64 {
            out[i] = self.mk_ite(c, t[i], e[i])?;
        }
        Ok(out)
    }

    fn mk_bv_eq(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<i32, BitBlastError> {
        let mut eqs = [FALSE_LIT; 64];
        for i in 0..64 {
            eqs[i] = self.mk_xnor(a[i], b[i])?;
        }
        self.mk_and_all(&eqs)
    }

    /// 64-bit ripple-carry adder with carry-in; returns `(sum, carry_out)`.
    fn mk_adder(
        &mut self,
        a: &[i32; 64],
        b: &[i32; 64],
        mut carry: i32,
    ) -> Result<([i32; 64], i32), BitBlastError> {
        let mut sum = [FALSE_LIT; 64];
        for i in 0..64 {
            let axb = self.mk_xor(a[i], b[i])?;
            sum[i] = self.mk_xor(axb, carry)?;
            let ab = self.mk_and(a[i], b[i])?;
            let c_axb = self.mk_and(carry, axb)?;
            carry = self.mk_or(ab, c_axb)?;
        }
        Ok((sum, carry))
    }

    fn mk_bv_add(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let (Some(x), Some(y)) = (Self::try_as_const(a), Self::try_as_const(b)) {
            return Ok(Self::const_bv64(x.wrapping_add(y)));
        }
        Ok(self.mk_adder(a, b, FALSE_LIT)?.0)
    }

    fn mk_bv_sub(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let (Some(x), Some(y)) = (Self::try_as_const(a), Self::try_as_const(b)) {
            return Ok(Self::const_bv64(x.wrapping_sub(y)));
        }
        let nb = b.map(|l| -l);
        Ok(self.mk_adder(a, &nb, TRUE_LIT)?.0)
    }

    /// Unsigned `<` (`bvult`): `a <u b` iff carry-out of `a + (~b) + 1` is `0`.
    fn mk_bv_ult(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<i32, BitBlastError> {
        if let (Some(x), Some(y)) = (Self::try_as_const(a), Self::try_as_const(b)) {
            return Ok(if x < y { TRUE_LIT } else { FALSE_LIT });
        }
        let nb = b.map(|l| -l);
        let (_, cout) = self.mk_adder(a, &nb, TRUE_LIT)?;
        Ok(-cout)
    }

    /// Signed `<` (`bvslt`): flip bit 63 of both operands and compare unsigned.
    fn mk_bv_slt(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<i32, BitBlastError> {
        if let (Some(x), Some(y)) = (Self::try_as_const(a), Self::try_as_const(b)) {
            return Ok(if (x as i64) < (y as i64) {
                TRUE_LIT
            } else {
                FALSE_LIT
            });
        }
        let mut fa = *a;
        let mut fb = *b;
        fa[63] = -fa[63];
        fb[63] = -fb[63];
        self.mk_bv_ult(&fa, &fb)
    }

    fn shift_left_const(a: &[i32; 64], shift: u64) -> [i32; 64] {
        if shift >= 64 {
            return [FALSE_LIT; 64];
        }
        let s = shift as usize;
        let mut out = [FALSE_LIT; 64];
        out[s..64].copy_from_slice(&a[0..(64 - s)]);
        out
    }

    fn shift_lshr_const(a: &[i32; 64], shift: u64) -> [i32; 64] {
        if shift >= 64 {
            return [FALSE_LIT; 64];
        }
        let s = shift as usize;
        let mut out = [FALSE_LIT; 64];
        out[0..(64 - s)].copy_from_slice(&a[s..64]);
        out
    }

    fn shift_ashr_const(a: &[i32; 64], shift: u64) -> [i32; 64] {
        let sign = a[63];
        if shift >= 64 {
            return [sign; 64];
        }
        let s = shift as usize;
        let mut out = [sign; 64];
        out[0..(64 - s)].copy_from_slice(&a[s..64]);
        out
    }

    fn mk_bv_shl(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let Some(k) = Self::try_as_const(b) {
            return Ok(Self::shift_left_const(a, k));
        }
        let mut cur = *a;
        for (stage, &bit_lit) in b.iter().enumerate().take(6) {
            let amt = 1usize << stage;
            let shifted = Self::shift_left_const(&cur, amt as u64);
            cur = self.mk_bv_ite(bit_lit, &shifted, &cur)?;
        }
        let overshift = self.mk_or_all(&b[6..64])?;
        let zeros = [FALSE_LIT; 64];
        self.mk_bv_ite(overshift, &zeros, &cur)
    }

    fn mk_bv_lshr(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let Some(k) = Self::try_as_const(b) {
            return Ok(Self::shift_lshr_const(a, k));
        }
        let mut cur = *a;
        for (stage, &bit_lit) in b.iter().enumerate().take(6) {
            let amt = 1usize << stage;
            let shifted = Self::shift_lshr_const(&cur, amt as u64);
            cur = self.mk_bv_ite(bit_lit, &shifted, &cur)?;
        }
        let overshift = self.mk_or_all(&b[6..64])?;
        let zeros = [FALSE_LIT; 64];
        self.mk_bv_ite(overshift, &zeros, &cur)
    }

    fn mk_bv_ashr(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let Some(k) = Self::try_as_const(b) {
            return Ok(Self::shift_ashr_const(a, k));
        }
        let mut cur = *a;
        for (stage, &bit_lit) in b.iter().enumerate().take(6) {
            let amt = 1usize << stage;
            let shifted = Self::shift_ashr_const(&cur, amt as u64);
            cur = self.mk_bv_ite(bit_lit, &shifted, &cur)?;
        }
        let overshift = self.mk_or_all(&b[6..64])?;
        let signs = [a[63]; 64];
        self.mk_bv_ite(overshift, &signs, &cur)
    }

    fn mk_bv_mul_const(&mut self, a: &[i32; 64], c: u64) -> Result<[i32; 64], BitBlastError> {
        let mut acc = [FALSE_LIT; 64];
        let mut has_acc = false;
        for bit in 0..64 {
            if (c >> bit) & 1 != 0 {
                let shifted = Self::shift_left_const(a, bit as u64);
                if !has_acc {
                    acc = shifted;
                    has_acc = true;
                } else {
                    acc = self.mk_bv_add(&acc, &shifted)?;
                }
            }
        }
        Ok(acc)
    }

    fn mk_bv_mul(&mut self, a: &[i32; 64], b: &[i32; 64]) -> Result<[i32; 64], BitBlastError> {
        if let Some(c) = Self::try_as_const(b) {
            return self.mk_bv_mul_const(a, c);
        }
        if let Some(c) = Self::try_as_const(a) {
            return self.mk_bv_mul_const(b, c);
        }
        if !self.limits.allow_symbolic_mul {
            return Err(BitBlastError::SymbolicMulDisabled);
        }
        let mut acc = [FALSE_LIT; 64];
        let zeros = [FALSE_LIT; 64];
        for (bit, &bit_lit) in b.iter().enumerate() {
            if bit_lit == FALSE_LIT {
                continue;
            }
            let shifted = Self::shift_left_const(a, bit as u64);
            let partial = self.mk_bv_ite(bit_lit, &shifted, &zeros)?;
            acc = self.mk_bv_add(&acc, &partial)?;
        }
        Ok(acc)
    }

    fn get_or_alloc_sym(&mut self, key: String) -> Result<[i32; 64], BitBlastError> {
        if let Some(&bits) = self.sym_bits.get(&key) {
            return Ok(bits);
        }
        let bits = self.fresh_bv64()?;
        self.sym_bits.insert(key, bits);
        Ok(bits)
    }

    fn encode_select(
        &mut self,
        mem: &SymMem,
        addr: &[i32; 64],
    ) -> Result<[i32; 64], BitBlastError> {
        match mem {
            SymMem::Store(inner, store_addr, store_val) => {
                let sa = self.encode_expr_presimplified(store_addr)?;
                let sv = self.encode_expr_presimplified(store_val)?;
                let eq = self.mk_bv_eq(&sa, addr)?;
                if eq == TRUE_LIT {
                    return Ok(sv);
                }
                let fallback = self.encode_select(inner, addr)?;
                if eq == FALSE_LIT {
                    return Ok(fallback);
                }
                self.mk_bv_ite(eq, &sv, &fallback)
            }
            SymMem::Init(name) => {
                let val = self.fresh_bv64()?;
                let entry = self.mem_reads.entry(name.clone()).or_default();
                entry.push((*addr, val));
                if entry.len() > self.limits.max_ack_reads_per_mem {
                    return Err(BitBlastError::ArrayReadLimitExceeded {
                        mem: name.clone(),
                        count: entry.len(),
                        limit: self.limits.max_ack_reads_per_mem,
                    });
                }
                Ok(val)
            }
        }
    }

    fn encode_expr(&mut self, expr: &SymExpr) -> Result<[i32; 64], BitBlastError> {
        let simp = expr.simplify();
        self.encode_expr_presimplified(&simp)
    }

    fn encode_expr_presimplified(&mut self, simp: &SymExpr) -> Result<[i32; 64], BitBlastError> {
        match simp {
            SymExpr::Const(c) => Ok(Self::const_bv64(*c)),
            SymExpr::Sym(s) => self.get_or_alloc_sym(format!("sym:{s}")),
            SymExpr::InitReg(r) => self.get_or_alloc_sym(format!("reg:r{r}")),
            SymExpr::Param(p) => self.get_or_alloc_sym(format!("param:{p}")),
            SymExpr::PoolAddr(id) => self.get_or_alloc_sym(format!("pool:{id}")),
            SymExpr::Add(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_add(&ba, &bb)
            }
            SymExpr::Sub(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_sub(&ba, &bb)
            }
            SymExpr::And(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                let mut out = [FALSE_LIT; 64];
                for i in 0..64 {
                    out[i] = self.mk_and(ba[i], bb[i])?;
                }
                Ok(out)
            }
            SymExpr::Or(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                let mut out = [FALSE_LIT; 64];
                for i in 0..64 {
                    out[i] = self.mk_or(ba[i], bb[i])?;
                }
                Ok(out)
            }
            SymExpr::Xor(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                let mut out = [FALSE_LIT; 64];
                for i in 0..64 {
                    out[i] = self.mk_xor(ba[i], bb[i])?;
                }
                Ok(out)
            }
            SymExpr::Shl(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_shl(&ba, &bb)
            }
            SymExpr::LShr(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_lshr(&ba, &bb)
            }
            SymExpr::AShr(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_ashr(&ba, &bb)
            }
            SymExpr::Mul(a, b) => {
                let ba = self.encode_expr_presimplified(a)?;
                let bb = self.encode_expr_presimplified(b)?;
                self.mk_bv_mul(&ba, &bb)
            }
            SymExpr::Select(mem, addr) => {
                let ba = self.encode_expr_presimplified(addr)?;
                self.encode_select(mem, &ba)
            }
        }
    }

    fn encode_pred(&mut self, pred: &Pred) -> Result<i32, BitBlastError> {
        match pred {
            Pred::True => Ok(TRUE_LIT),
            Pred::False => Ok(FALSE_LIT),
            Pred::Eq(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                self.mk_bv_eq(&ba, &bb)
            }
            Pred::Ne(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                Ok(-self.mk_bv_eq(&ba, &bb)?)
            }
            Pred::ULt(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                self.mk_bv_ult(&ba, &bb)
            }
            Pred::ULe(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                Ok(-self.mk_bv_ult(&bb, &ba)?)
            }
            Pred::SLt(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                self.mk_bv_slt(&ba, &bb)
            }
            Pred::SLe(a, b) => {
                let ba = self.encode_expr(a)?;
                let bb = self.encode_expr(b)?;
                Ok(-self.mk_bv_slt(&bb, &ba)?)
            }
            Pred::Aligned(expr, align) => {
                if *align == 0 {
                    return Ok(FALSE_LIT);
                }
                if *align == 1 {
                    return Ok(TRUE_LIT);
                }
                if !align.is_power_of_two() {
                    return Err(BitBlastError::UnsupportedAlignment(*align));
                }
                let ba = self.encode_expr(expr)?;
                let tz = align.trailing_zeros() as usize;
                let low_zeros: Vec<i32> = (0..tz.min(64)).map(|i| -ba[i]).collect();
                self.mk_and_all(&low_zeros)
            }
            Pred::Not(p) => Ok(-self.encode_pred(p)?),
            Pred::And(ps) => {
                let mut lits = Vec::with_capacity(ps.len());
                for p in ps {
                    lits.push(self.encode_pred(p)?);
                }
                self.mk_and_all(&lits)
            }
            Pred::Or(ps) => {
                let mut lits = Vec::with_capacity(ps.len());
                for p in ps {
                    lits.push(self.encode_pred(p)?);
                }
                self.mk_or_all(&lits)
            }
            Pred::Implies(a, b) => {
                let pa = self.encode_pred(a)?;
                let pb = self.encode_pred(b)?;
                self.mk_or(-pa, pb)
            }
        }
    }

    fn assert_ackermann_congruence(&mut self) -> Result<(), BitBlastError> {
        let all_reads: Vec<Vec<([i32; 64], [i32; 64])>> =
            self.mem_reads.values().cloned().collect();
        for reads in all_reads {
            for i in 0..reads.len() {
                for j in (i + 1)..reads.len() {
                    let (addr_i, val_i) = &reads[i];
                    let (addr_j, val_j) = &reads[j];
                    let eq_addr = self.mk_bv_eq(addr_i, addr_j)?;
                    if eq_addr == FALSE_LIT {
                        continue;
                    }
                    let eq_val = self.mk_bv_eq(val_i, val_j)?;
                    self.add_clause(vec![-eq_addr, eq_val])?;
                }
            }
        }
        Ok(())
    }
}

/// Bit-blast the negated VC (`assumptions /\ !goal`) into a canonical CNF formula.
///
/// The VC is **valid** iff the returned `cnf` is **UNSAT**.
pub fn bitblast_vc(
    vc: &VerificationCondition,
    limits: &BitBlastLimits,
) -> Result<BitBlastedVc, BitBlastError> {
    let mut bb = BitBlaster::new(limits.clone());
    for a in &vc.relevant_assumptions() {
        let lit = bb.encode_pred(a)?;
        bb.add_clause(vec![lit])?;
    }
    let goal_lit = bb.encode_pred(&vc.goal)?;
    bb.add_clause(vec![-goal_lit])?;
    bb.assert_ackermann_congruence()?;
    bb.check_limit()?;
    Ok(BitBlastedVc {
        cnf: bb.cnf,
        sym_bits: bb.sym_bits,
        mem_reads: bb.mem_reads,
    })
}

/// Re-verify a serialized LRAT certificate (`witness_trace` prefixed with `lrat-v1:\n`)
/// directly against a `VerificationCondition` — **zero SAT/SMT solver required!**
///
/// Used by `glam import` and offline PCC checkers to upgrade imported witnesses to
/// `VerifiedLocally` with a ~650-LOC zero-dependency TCB.
pub fn verify_vc_lrat_witness(
    vc: &VerificationCondition,
    witness_trace: &str,
) -> Result<usize, String> {
    let Some(lrat_body) = witness_trace.strip_prefix("lrat-v1:\n") else {
        return Err("witness trace is not an lrat-v1 certificate".into());
    };
    let bb = bitblast_vc(vc, &BitBlastLimits::default())
        .map_err(|e| format!("bit-blast failed during LRAT re-check: {e}"))?;
    let proof = LratProof::parse_ascii(lrat_body)?;
    let stats = verify_lrat(&bb.cnf, &proof)?;
    Ok(stats.steps_checked)
}

/// Offline, zero-solver local verification of a bundled `NodeKind::Witness`.
///
/// - If `witness_trace` carries an `lrat-v1:\n` certificate, independently checks it via
///   [`verify_vc_lrat_witness`] (`O(proof size)`, zero SAT/SMT solver invoked).
/// - Otherwise checks via Tier 1 [`BuiltInSymbolicSolver`].
pub fn verify_witness_locally(vc: &VerificationCondition, witness_trace: &str) -> VerifyOutcome {
    if witness_trace.starts_with("lrat-v1:\n") {
        return match verify_vc_lrat_witness(vc, witness_trace) {
            Ok(steps) => VerifyOutcome::Valid(ProofCertificate {
                goal_hash: vc.goal_hash(),
                backend: format!("glam-lrat-v1 (offline-rechecked, steps:{steps})"),
                witness_trace: witness_trace.to_string(),
            }),
            Err(reason) => VerifyOutcome::Refuted {
                vc_name: vc.name.clone(),
                reason: format!("invalid bundled LRAT certificate: {reason}"),
            },
        };
    }
    BuiltInSymbolicSolver.solve(vc)
}

/// Result returned by an untrusted SAT solver during Tier 2 discovery.
#[derive(Clone, Debug)]
pub enum SatDiscoveryResult {
    /// Satisfying assignment (1-indexed CNF variable assignment) -> counterexample to VC!
    Sat { model: Vec<bool> },
    /// Claimed UNSAT with an LRAT refutation proof to be checked locally by `verify_lrat`.
    Unsat { lrat: LratProof },
    /// Timed out or hit a resource bound.
    Unknown { reason: String },
}

/// Pluggable untrusted SAT discovery backend (implemented by e.g. `glam-solver`'s CaDiCaL).
pub trait SatDiscoveryBackend: Send + Sync {
    fn name(&self) -> &str;
    fn solve_with_lrat(&self, cnf: &CnfFormula, timeout: Duration) -> SatDiscoveryResult;
}

/// Optional Tier 3 external SMT escalation backend (e.g. `z3` / `cvc5`).
///
/// Results without a locally checked certificate are labeled with a distinct
/// `external:<solver>` backend prefix so callers can tag them `TrustedExternally`
/// rather than `VerifiedLocally`.
pub trait ExternalSmtEscalation: Send + Sync {
    fn name(&self) -> &str;
    fn solve_smt(&self, vc: &VerificationCondition, timeout: Duration) -> VerifyOutcome;
}

/// 3-Tier `QF_ABV` solver:
/// 1. Fast algebraic/McCarthy simplifier (`BuiltInSymbolicSolver`, `< 0.1 ms`, `VerifiedLocally`).
/// 2. Canonical `QF_ABV` bit-blaster + untrusted SAT discovery + local `verify_lrat` (`VerifiedLocally`).
/// 3. Optional external SMT escalation (`TrustedExternally`) for VCs beyond bit-blasting limits.
pub struct TieredSolver<S: SatDiscoveryBackend> {
    pub sat: S,
    pub limits: BitBlastLimits,
    pub per_vc_timeout: Duration,
    pub external_smt: Option<Box<dyn ExternalSmtEscalation>>,
}

impl<S: SatDiscoveryBackend> TieredSolver<S> {
    pub fn new(sat: S, per_vc_timeout: Duration) -> Self {
        Self {
            sat,
            limits: BitBlastLimits::default(),
            per_vc_timeout,
            external_smt: None,
        }
    }

    pub fn with_external_smt(mut self, ext: Box<dyn ExternalSmtEscalation>) -> Self {
        self.external_smt = Some(ext);
        self
    }

    fn call_external(
        ext: &dyn ExternalSmtEscalation,
        vc: &VerificationCondition,
        timeout: Duration,
    ) -> VerifyOutcome {
        let expected_gh = vc.goal_hash();
        match ext.solve_smt(vc, timeout) {
            VerifyOutcome::Valid(mut cert) => {
                if cert.goal_hash != expected_gh {
                    return VerifyOutcome::Inconclusive {
                        vc_name: vc.name.clone(),
                        reason: format!(
                            "SECURITY: external SMT '{}' returned mismatched GoalHash",
                            ext.name()
                        ),
                        timed_out: false,
                    };
                }
                if !cert.backend.starts_with("external:") {
                    cert.backend = format!("external:{}", cert.backend);
                }
                VerifyOutcome::Valid(cert)
            }
            other => other,
        }
    }

    /// Solve a VC directly via Tier 2 (bit-blaster + SAT + LRAT), skipping Tier 1.
    /// Useful for differential testing and certifying proofs with portable LRAT witnesses.
    pub fn solve_via_lrat(&self, vc: &VerificationCondition) -> VerifyOutcome {
        let gh: GoalHash = vc.goal_hash();
        let bb = match bitblast_vc(vc, &self.limits) {
            Ok(bb) => bb,
            Err(e) => {
                if let Some(ext) = &self.external_smt {
                    return Self::call_external(ext.as_ref(), vc, self.per_vc_timeout);
                }
                return VerifyOutcome::Inconclusive {
                    vc_name: vc.name.clone(),
                    reason: format!("bit-blast skipped: {e}"),
                    timed_out: false,
                };
            }
        };

        if bb.cnf.clauses.iter().any(|c| c.is_empty()) {
            let empty_lrat = LratProof::default();
            if verify_lrat(&bb.cnf, &empty_lrat).is_ok() {
                return VerifyOutcome::Valid(ProofCertificate {
                    goal_hash: gh,
                    backend: "glam-lrat-v1 (bitblast-const-unsat)".into(),
                    witness_trace: "lrat-v1:\n".into(),
                });
            }
        }

        match self.sat.solve_with_lrat(&bb.cnf, self.per_vc_timeout) {
            SatDiscoveryResult::Sat { model } => {
                if let Err(err) = bb.verify_counterexample(vc, &model) {
                    return VerifyOutcome::Inconclusive {
                        vc_name: vc.name.clone(),
                        reason: format!(
                            "SECURITY: SAT backend '{}' returned bogus counterexample: {err}",
                            self.sat.name()
                        ),
                        timed_out: false,
                    };
                }
                let cex = bb.format_counterexample(&model);
                VerifyOutcome::Refuted {
                    vc_name: vc.name.clone(),
                    reason: cex,
                }
            }
            SatDiscoveryResult::Unsat { lrat } => match verify_lrat(&bb.cnf, &lrat) {
                Ok(stats) => VerifyOutcome::Valid(ProofCertificate {
                    goal_hash: gh,
                    backend: format!(
                        "glam-lrat-v1 (discovered-by:{}, steps:{})",
                        self.sat.name(),
                        stats.steps_checked
                    ),
                    witness_trace: format!("lrat-v1:\n{}", lrat.to_ascii()),
                }),
                Err(err) => VerifyOutcome::Inconclusive {
                    vc_name: vc.name.clone(),
                    reason: format!(
                        "SECURITY: untrusted SAT backend '{}' produced invalid LRAT proof: {err}",
                        self.sat.name()
                    ),
                    timed_out: false,
                },
            },
            SatDiscoveryResult::Unknown { reason } => {
                if let Some(ext) = &self.external_smt {
                    return Self::call_external(ext.as_ref(), vc, self.per_vc_timeout);
                }
                VerifyOutcome::Inconclusive {
                    vc_name: vc.name.clone(),
                    timed_out: reason.contains("timed out"),
                    reason: format!("SAT discovery inconclusive ({}): {reason}", self.sat.name()),
                }
            }
        }
    }
}

impl<S: SatDiscoveryBackend> SolverBackend for TieredSolver<S> {
    fn name(&self) -> &'static str {
        "glam-tiered-qfabv-v1"
    }

    fn solve(&self, vc: &VerificationCondition) -> VerifyOutcome {
        // Tier 1: fast algebraic/McCarthy simplifier (`< 0.1 ms`).
        if let VerifyOutcome::Valid(cert) = BuiltInSymbolicSolver.solve(vc) {
            return VerifyOutcome::Valid(cert);
        }
        // Tier 2 (+ Tier 3 fallback): Bit-blast + SAT + independent LRAT checker.
        self.solve_via_lrat(vc)
    }
}

/// Evaluate a concrete 64-bit model on a `SymExpr` (used for CEGIS fast-filtering and
/// sanity-checking bit-blaster counterexamples).
pub fn eval_expr_concrete(
    expr: &SymExpr,
    env: &BTreeMap<String, u64>,
    mem_env: &BTreeMap<(String, u64), u64>,
) -> u64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Sym(s) => env.get(&format!("sym:{s}")).copied().unwrap_or(0),
        SymExpr::InitReg(r) => env.get(&format!("reg:r{r}")).copied().unwrap_or(0),
        SymExpr::Param(p) => env.get(&format!("param:{p}")).copied().unwrap_or(0),
        SymExpr::PoolAddr(id) => env.get(&format!("pool:{id}")).copied().unwrap_or(0),
        SymExpr::Add(a, b) => {
            eval_expr_concrete(a, env, mem_env).wrapping_add(eval_expr_concrete(b, env, mem_env))
        }
        SymExpr::Sub(a, b) => {
            eval_expr_concrete(a, env, mem_env).wrapping_sub(eval_expr_concrete(b, env, mem_env))
        }
        SymExpr::And(a, b) => {
            eval_expr_concrete(a, env, mem_env) & eval_expr_concrete(b, env, mem_env)
        }
        SymExpr::Or(a, b) => {
            eval_expr_concrete(a, env, mem_env) | eval_expr_concrete(b, env, mem_env)
        }
        SymExpr::Xor(a, b) => {
            eval_expr_concrete(a, env, mem_env) ^ eval_expr_concrete(b, env, mem_env)
        }
        SymExpr::Shl(a, b) => {
            let va = eval_expr_concrete(a, env, mem_env);
            let vb = eval_expr_concrete(b, env, mem_env);
            if vb >= 64 { 0 } else { va << vb }
        }
        SymExpr::LShr(a, b) => {
            let va = eval_expr_concrete(a, env, mem_env);
            let vb = eval_expr_concrete(b, env, mem_env);
            if vb >= 64 { 0 } else { va >> vb }
        }
        SymExpr::AShr(a, b) => {
            let va = eval_expr_concrete(a, env, mem_env) as i64;
            let vb = eval_expr_concrete(b, env, mem_env);
            if vb >= 64 {
                if va < 0 { u64::MAX } else { 0 }
            } else {
                (va >> vb) as u64
            }
        }
        SymExpr::Mul(a, b) => {
            eval_expr_concrete(a, env, mem_env).wrapping_mul(eval_expr_concrete(b, env, mem_env))
        }
        SymExpr::Select(m, a) => {
            let addr = eval_expr_concrete(a, env, mem_env);
            eval_mem_concrete(m, addr, env, mem_env)
        }
    }
}

fn eval_mem_concrete(
    mem: &SymMem,
    addr: u64,
    env: &BTreeMap<String, u64>,
    mem_env: &BTreeMap<(String, u64), u64>,
) -> u64 {
    match mem {
        SymMem::Init(name) => mem_env.get(&(name.clone(), addr)).copied().unwrap_or(0),
        SymMem::Store(inner, sa, sv) => {
            if eval_expr_concrete(sa, env, mem_env) == addr {
                eval_expr_concrete(sv, env, mem_env)
            } else {
                eval_mem_concrete(inner, addr, env, mem_env)
            }
        }
    }
}

/// Evaluate a concrete 64-bit model on a `Pred`.
pub fn eval_pred_concrete(
    pred: &Pred,
    env: &BTreeMap<String, u64>,
    mem_env: &BTreeMap<(String, u64), u64>,
) -> bool {
    match pred {
        Pred::True => true,
        Pred::False => false,
        Pred::Eq(a, b) => {
            eval_expr_concrete(a, env, mem_env) == eval_expr_concrete(b, env, mem_env)
        }
        Pred::Ne(a, b) => {
            eval_expr_concrete(a, env, mem_env) != eval_expr_concrete(b, env, mem_env)
        }
        Pred::ULt(a, b) => {
            eval_expr_concrete(a, env, mem_env) < eval_expr_concrete(b, env, mem_env)
        }
        Pred::ULe(a, b) => {
            eval_expr_concrete(a, env, mem_env) <= eval_expr_concrete(b, env, mem_env)
        }
        Pred::SLt(a, b) => {
            (eval_expr_concrete(a, env, mem_env) as i64)
                < (eval_expr_concrete(b, env, mem_env) as i64)
        }
        Pred::SLe(a, b) => {
            (eval_expr_concrete(a, env, mem_env) as i64)
                <= (eval_expr_concrete(b, env, mem_env) as i64)
        }
        Pred::Aligned(e, align) => {
            if *align == 0 {
                false
            } else if *align == 1 {
                true
            } else if align.is_power_of_two() {
                eval_expr_concrete(e, env, mem_env) & (*align - 1) == 0
            } else {
                eval_expr_concrete(e, env, mem_env).is_multiple_of(*align)
            }
        }
        Pred::Not(p) => !eval_pred_concrete(p, env, mem_env),
        Pred::And(ps) => ps.iter().all(|p| eval_pred_concrete(p, env, mem_env)),
        Pred::Or(ps) => ps.iter().any(|p| eval_pred_concrete(p, env, mem_env)),
        Pred::Implies(a, b) => {
            !eval_pred_concrete(a, env, mem_env) || eval_pred_concrete(b, env, mem_env)
        }
    }
}
