//! Tiny QTT dependent type, stratified-sort, linearity, layout (`IsFlat`),
//! second-class function/borrow, and structural-recursion checker (`glam-kernel` TCB).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use crate::prim::{IntKind, PrimOp};
use crate::term::{BuiltinId, GlobalKey, Term, push_children};
use crate::usage::{ResourceMode, Sort, Usage, UsageVec};

/// Reduction fuel cap to guarantee decidable, bounded kernel checking.
pub const DEFAULT_WHNF_FUEL: usize = 4096;
const DEFAULT_FUEL: usize = DEFAULT_WHNF_FUEL;
pub const MAX_SUBST_NODES: usize = 65_536;
const MAX_SUBST_DEPTH: usize = 128;
const MAX_WHNF_DEPTH: usize = 96;
pub const MAX_WHNF_CONCAT_BYTES: usize = 1_048_576;
const MAX_INFER_DEPTH: usize = 64;
const MAX_INFER_STEPS: usize = 250_000;

/// Global declaration visible to the kernel.
#[derive(Clone, Debug)]
pub struct Decl {
    pub ty: Term,
    /// `None` for axioms and opaque (`InterfaceHash`-only) definitions;
    /// `Some(body)` for transparent definitions that may unfold during conversion.
    pub body: Option<Term>,
}

/// One constructor of a user-defined inductive `data` type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorDecl {
    pub name: String,
    /// Dependent telescope of `(multiplicity, field_type)` in scope
    /// `[params..., fields[0..fi]...]` (`Var(0)` = `field_{fi-1}`, `Var(fi + p - 1 - i)` = `param_i`).
    pub fields: Vec<(Usage, Term)>,
    /// Return index terms (length == `decl.indices.len()`) in scope `[params..., fields...]`.
    pub ret_indices: Vec<Term>,
}

impl CtorDecl {
    pub fn new(name: impl Into<String>, fields: Vec<(Usage, Term)>) -> Self {
        Self {
            name: name.into(),
            fields,
            ret_indices: Vec::new(),
        }
    }

    pub fn indexed(
        name: impl Into<String>,
        fields: Vec<(Usage, Term)>,
        ret_indices: Vec<Term>,
    ) -> Self {
        Self {
            name: name.into(),
            fields,
            ret_indices,
        }
    }
}

/// Specification for registering one inductive datatype inside a mutual group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveSpec {
    pub name: String,
    pub params: Vec<(Usage, Term)>,
    pub indices: Vec<(Usage, Term)>,
    pub ctors: Vec<CtorDecl>,
    pub mode: ResourceMode,
    pub is_prop: bool,
}

impl InductiveSpec {
    pub fn new(
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
        mode: ResourceMode,
    ) -> Self {
        Self {
            name: name.into(),
            params,
            indices: Vec::new(),
            ctors,
            mode,
            is_prop: false,
        }
    }

    pub fn with_indices(mut self, indices: Vec<(Usage, Term)>) -> Self {
        self.indices = indices;
        self
    }

    pub fn with_prop(mut self, is_prop: bool) -> Self {
        self.is_prop = is_prop;
        self
    }
}

impl From<(String, Vec<(Usage, Term)>, Vec<CtorDecl>, ResourceMode)> for InductiveSpec {
    fn from(
        (name, params, ctors, mode): (String, Vec<(Usage, Term)>, Vec<CtorDecl>, ResourceMode),
    ) -> Self {
        Self::new(name, params, ctors, mode)
    }
}

/// User-defined inductive datatype family registered in `Env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveDecl {
    pub name: String,
    /// Uniform type parameters `(mult, param_ty)` (e.g., `[(Zero, Val(0, UNRESTRICTED))]` for `List A`).
    pub params: Vec<(Usage, Term)>,
    /// Varying index telescope `(Zero, index_ty)` in scope `[params..., indices[0..j]...]`.
    pub indices: Vec<(Usage, Term)>,
    pub ctors: Vec<CtorDecl>,
    /// `true` iff any constructor field recursively references `self.name`.
    pub is_recursive: bool,
    /// `true` iff this inductive family targets `Sort::Prop` (e.g., `Acc`, `Empty`, `EqF`).
    pub is_prop: bool,
    /// Substructural resource discipline (`UNRESTRICTED`, `LINEAR`, `UNIQUE`, or both).
    pub mode: ResourceMode,
    /// Universe level `u` such that `DataTy(name, args) : Val(u, mode)` (0 when `is_prop`).
    pub level: u32,
    /// For each uniform parameter `i`, `true` iff every constructor uses param `i` strictly positively.
    pub param_strictly_positive: Vec<bool>,
    /// Precomputed CIC subsingleton large-elimination permission frozen at registration (`R1H-HC-01`).
    pub allows_large_elim: bool,
}

fn non_pos_err(name: &str, msg: &str) -> (String, KernelError) {
    (
        name.to_string(),
        KernelError::NonPositiveInductive(name.to_string(), msg.into()),
    )
}

fn large_elim_ok(env: &Env, d: &InductiveDecl) -> bool {
    let [ctor] = d.ctors.as_slice() else {
        return !d.is_prop || d.ctors.is_empty();
    };
    if !d.is_prop {
        return true;
    }
    let k = ctor.fields.len();
    let mut ctx: Vec<_> = d
        .params
        .iter()
        .map(|(mult, ty)| LocalEntry {
            mult: *mult,
            ty: ty.clone(),
        })
        .collect();
    for (fi, (fm, fty)) in ctor.fields.iter().enumerate() {
        if !ctor.ret_indices.iter().any(|r| *r == Term::Var(k - 1 - fi))
            && !is_prop(env, &mut ctx, fty).unwrap_or(false)
        {
            return false;
        }
        ctx.push(LocalEntry {
            mult: *fm,
            ty: fty.clone(),
        });
    }
    true
}

/// Global typing environment (declarations + registered inductive datatypes).
#[derive(Clone, Debug, Default)]
pub struct Env {
    decls: BTreeMap<GlobalKey, Arc<Decl>>,
    inductives: Arc<BTreeMap<String, Arc<InductiveDecl>>>,
}

impl Env {
    pub fn new() -> Self {
        Self::default()
    }
    fn inds_mut(&mut self) -> &mut BTreeMap<String, Arc<InductiveDecl>> {
        Arc::make_mut(&mut self.inductives)
    }
    pub fn insert_opaque(&mut self, key: impl Into<GlobalKey>, ty: Term) {
        self.insert_decl_arc(key, Arc::new(Decl { ty, body: None }));
    }
    pub fn insert_transparent(&mut self, key: impl Into<GlobalKey>, ty: Term, body: Term) {
        self.insert_decl_arc(
            key,
            Arc::new(Decl {
                ty,
                body: Some(body),
            }),
        );
    }
    pub fn insert_decl_arc(
        &mut self,
        key: impl Into<GlobalKey>,
        decl: Arc<Decl>,
    ) -> Option<Arc<Decl>> {
        self.decls.insert(key.into(), decl)
    }
    pub fn get(&self, key: &GlobalKey) -> Option<&Decl> {
        self.decls.get(key).map(Arc::as_ref)
    }
    pub fn remove(&mut self, key: &GlobalKey) -> Option<Arc<Decl>> {
        self.decls.remove(key)
    }
    pub fn get_inductive(&self, name: &str) -> Option<&InductiveDecl> {
        self.inductives.get(name).map(Arc::as_ref)
    }
    pub fn iter_decls(&self) -> impl Iterator<Item = (&GlobalKey, &Decl)> {
        self.decls.iter().map(|(k, v)| (k, v.as_ref()))
    }
    pub fn iter_inductives(&self) -> impl Iterator<Item = (&str, &InductiveDecl)> {
        self.inductives
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_ref()))
    }
    pub fn register_inductive(
        &mut self,
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
    ) -> Result<(), KernelError> {
        self.register_inductive_with_mode(name, params, ctors, ResourceMode::UNRESTRICTED)
    }
    /// Monotonically merge inductives from `other` into `self` (`R1H-HB-04`, `R2V-S1-03`).
    pub fn merge_inductives_from(&mut self, other: &Env) -> Result<(), (String, KernelError)> {
        let mut to_add = Vec::new();
        for (k, v) in other.inductives.as_ref() {
            match self.inductives.get(k) {
                Some(e) if e == v => {}
                Some(_) => return Err(non_pos_err(k, "conflicting inductive merge")),
                None => to_add.push((k, v)),
            }
        }
        if to_add.is_empty() {
            return Ok(());
        }
        if !self.decls.iter().all(|(g, sd)| {
            other
                .decls
                .get(g)
                .is_some_and(|od| sd.ty == od.ty && (sd.body.is_none() || sd.body == od.body))
        }) {
            return Err(non_pos_err(to_add[0].0, "incompatible decl env in merge"));
        }
        self.inds_mut()
            .extend(to_add.into_iter().map(|(k, v)| (k.clone(), v.clone())));
        Ok(())
    }

    /// Atomically replace an already-registered inductive SCC (`R16-HC-05`); rejects if any
    /// outside inductive or existing declaration syntactically references a member of `group`
    /// (`R17-S1-01`, `R18-HB-01`, `R18-HA-04`, `R20-HB-06`) and rolls back on error.
    pub fn replace_inductive_group<S: Into<InductiveSpec>>(
        &mut self,
        group: Vec<S>,
    ) -> Result<(), (String, KernelError)> {
        let group: Vec<InductiveSpec> = group.into_iter().map(Into::into).collect();
        if group.is_empty() {
            return Ok(());
        }
        let gnames: BTreeSet<&str> = group.iter().map(|s| s.name.as_str()).collect();
        let mentions = |t: &Term| {
            term_any(
                t,
                0,
                &mut |_, x| matches!(x, Term::DataTy { name, .. } | Term::Ctor { data_name: name, .. } if gnames.contains(name.as_str())),
            )
        };
        for (k, dl) in &self.decls {
            if mentions(&dl.ty) || dl.body.as_ref().is_some_and(mentions) {
                return Err(non_pos_err(
                    &format!("{k:?}"),
                    "inductive has existing declaration dependents",
                ));
            }
        }
        for (other, d) in self.inductives.as_ref() {
            if gnames.contains(other.as_str()) {
                continue;
            }
            let terms = d
                .params
                .iter()
                .map(|(_, p)| p)
                .chain(d.indices.iter().map(|(_, p)| p))
                .chain(
                    d.ctors
                        .iter()
                        .flat_map(|c| c.fields.iter().map(|(_, f)| f).chain(&c.ret_indices)),
                );
            if terms.into_iter().any(mentions) {
                return Err(non_pos_err(other, "inductive has existing dependents"));
            }
        }
        let saved: Vec<_> = group
            .iter()
            .filter_map(|s| self.inds_mut().remove(&s.name).map(|d| (s.name.clone(), d)))
            .collect();
        if let Err(e) = self.register_inductive_group(group) {
            self.inds_mut().extend(saved);
            return Err(e);
        }
        Ok(())
    }

    /// Register an inductive datatype with explicit `ResourceMode` (`UNRESTRICTED`/`LINEAR`/`UNIQUE`),
    /// enforcing stratified-sort first-order/borrow rules, strict positivity, and substructurality.
    pub fn register_inductive_with_mode(
        &mut self,
        name: impl Into<String>,
        params: Vec<(Usage, Term)>,
        ctors: Vec<CtorDecl>,
        mode: ResourceMode,
    ) -> Result<(), KernelError> {
        self.register_inductive_group(vec![InductiveSpec::new(name, params, ctors, mode)])
            .map_err(|(_, e)| e)
    }

    /// Register a single (possibly indexed and/or `Prop`-sorted) inductive family.
    pub fn register_indexed_inductive(&mut self, spec: InductiveSpec) -> Result<(), KernelError> {
        self.register_inductive_group(vec![spec])
            .map_err(|(_, e)| e)
    }

    /// Atomically register a group of (possibly mutually recursive, indexed, and/or `Prop`-sorted)
    /// inductive datatypes, computing exact universe levels, `ResourceMode` propagation,
    /// parameter strict positivity, and checking strict positivity across every mutual-recursion SCC.
    pub fn register_inductive_group<S: Into<InductiveSpec>>(
        &mut self,
        group: Vec<S>,
    ) -> Result<(), (String, KernelError)> {
        let group: Vec<InductiveSpec> = group.into_iter().map(Into::into).collect();
        if group.is_empty() {
            return Ok(());
        }
        let mut seen = BTreeSet::new();
        for s in &group {
            if !seen.insert(s.name.as_str()) || self.inductives.contains_key(&s.name) {
                return Err(non_pos_err(&s.name, "duplicate inductive name"));
            }
            if s.is_prop && s.mode.is_substructural() {
                return Err(non_pos_err(
                    &s.name,
                    "Prop inductive cannot be substructural",
                ));
            }
        }
        for s in &group {
            self.inds_mut().insert(
                s.name.clone(),
                Arc::new(InductiveDecl {
                    name: s.name.clone(),
                    params: s.params.clone(),
                    indices: s.indices.clone(),
                    ctors: Vec::new(),
                    is_recursive: false,
                    is_prop: s.is_prop,
                    mode: s.mode,
                    level: 0,
                    param_strictly_positive: vec![true; s.params.len()],
                    allows_large_elim: !s.is_prop,
                }),
            );
        }
        let res = (|| -> Result<(), (String, KernelError)> {
            let _guard = DepthGuard::enter().map_err(|e| (group[0].name.clone(), e))?;
            // Compute mutual reachability and initialize `is_recursive` BEFORE `check_header` and
            // the fixpoint loop so recursive inductives can never satisfy `IsFlat` or struct-eta
            // during registration (`R19-S1-01`).
            let g_len = group.len();
            let mut reach = vec![vec![false; g_len]; g_len];
            for (i, s) in group.iter().enumerate() {
                for (j, other) in group.iter().enumerate() {
                    let mut found = false;
                    for f in s
                        .ctors
                        .iter()
                        .flat_map(|c| c.fields.iter().map(|(_, ty)| ty))
                    {
                        if mentions_target(self, PosTarget::Data(&other.name), f, 32)
                            .map_err(|e| (s.name.clone(), e))?
                        {
                            found = true;
                            break;
                        }
                    }
                    reach[i][j] = found;
                    charge_infer_step().map_err(|e| (s.name.clone(), e))?;
                }
            }
            for k in 0..g_len {
                for i in 0..g_len {
                    charge_infer_steps((g_len / 64).max(1))
                        .map_err(|e| (group[i].name.clone(), e))?;
                    if reach[i][k] {
                        for j in 0..g_len {
                            reach[i][j] |= reach[k][j];
                        }
                    }
                }
            }
            for (i, s) in group.iter().enumerate() {
                if let Some(d) = self.inds_mut().get_mut(&s.name) {
                    Arc::make_mut(d).is_recursive = reach[i][i];
                }
            }
            let check_header = |env: &Env,
                                s: &InductiveSpec|
             -> Result<Vec<LocalEntry>, (String, KernelError)> {
                let mut ctx = Vec::with_capacity(s.params.len() + s.indices.len());
                for (pmult, pty) in &s.params {
                    charge_infer_steps((ctx.len() / 16).max(1)).map_err(|e| (s.name.clone(), e))?;
                    let ps = ensure_sort(env, &mut ctx, pty).map_err(|e| (s.name.clone(), e))?;
                    ensure_no_borrow(ps, &s.name, pty).map_err(|e| (s.name.clone(), e))?;
                    ensure_binding_mult(*pmult, pty, ps).map_err(|e| (s.name.clone(), e))?;
                    ctx.push(LocalEntry {
                        mult: *pmult,
                        ty: pty.clone(),
                    });
                }
                for (imult, ity) in &s.indices {
                    charge_infer_steps((ctx.len() / 16).max(1)).map_err(|e| (s.name.clone(), e))?;
                    if *imult != Usage::Zero {
                        return Err(non_pos_err(
                            &s.name,
                            "inductive indices must have Usage::Zero",
                        ));
                    }
                    let is = ensure_sort(env, &mut ctx, ity).map_err(|e| (s.name.clone(), e))?;
                    ensure_no_borrow(is, &s.name, ity).map_err(|e| (s.name.clone(), e))?;
                    ctx.push(LocalEntry {
                        mult: Usage::Zero,
                        ty: ity.clone(),
                    });
                }
                ctx.truncate(s.params.len());
                Ok(ctx)
            };
            let mut ctxs: Vec<_> = group
                .iter()
                .map(|s| check_header(self, s))
                .collect::<Result<_, _>>()?;
            let total_params: usize = group.iter().map(|s| s.params.len()).sum();
            let max_iters = 4 + 3 * g_len + total_params;
            let mut converged = false;
            for iter in 0..max_iters {
                let mut changed = false;
                for (idx, s) in group.iter().enumerate() {
                    let (eff_mode, lvl) = (|| -> Result<(ResourceMode, u32), KernelError> {
                        let d = &self.inductives[&s.name];
                        let (mut eff_mode, mut lvl) = (d.mode, d.level);
                        let p_len = s.params.len();
                        for ctor in &s.ctors {
                            let lbl = format!("inductive {}::{}", s.name, ctor.name);
                            check_arity(&lbl, s.indices.len(), ctor.ret_indices.len())?;
                            let ctor_res = (|| -> Result<(), KernelError> {
                                for (mult, fty) in &ctor.fields {
                                    charge_infer_steps((ctxs[idx].len() / 16).max(1))?;
                                    let fs = ensure_sort(self, &mut ctxs[idx], fty)?;
                                    if !s.is_prop && !fs.is_prop() {
                                        lvl = lvl.max(fs.level());
                                    }
                                    if s.is_prop {
                                        ensure_no_borrow(fs, &lbl, fty)?;
                                        if fs.mode().is_substructural() {
                                            return Err(
                                                KernelError::SubstructuralRequiresLinearUsage(
                                                    fty.clone().into(),
                                                ),
                                            );
                                        }
                                        if *mult != Usage::Zero && !fs.is_prop() {
                                            ensure_first_order(fs, &lbl, fty)?;
                                        }
                                    } else if *mult == Usage::Zero {
                                        ensure_no_borrow(fs, &lbl, fty)?;
                                    } else {
                                        ensure_first_order(fs, &lbl, fty)?;
                                        let fm = fs.mode();
                                        if fm.is_substructural()
                                            && (*mult == Usage::Many || !s.mode.is_substructural())
                                        {
                                            return Err(
                                                KernelError::SubstructuralRequiresLinearUsage(
                                                    fty.clone().into(),
                                                ),
                                            );
                                        }
                                        eff_mode = eff_mode.join(fm);
                                    }
                                    ctxs[idx].push(LocalEntry {
                                        mult: *mult,
                                        ty: fty.clone(),
                                    });
                                }
                                let k = ctor.fields.len();
                                let k_s =
                                    isize::try_from(k).map_err(|_| KernelError::UnboundVar(0))?;
                                let mut fuel = DEFAULT_FUEL;
                                for (j, (ridx, (_, ity))) in
                                    ctor.ret_indices.iter().zip(&s.indices).enumerate()
                                {
                                    let shifted_ity = shift_bounded(ity, k_s, j)?;
                                    let exp_ity = subst_params_bounded(
                                        &shifted_ity,
                                        &ctor.ret_indices[..j],
                                        &mut fuel,
                                    )?;
                                    let _ = check_expr(
                                        self,
                                        &mut ctxs[idx],
                                        ridx,
                                        &exp_ity,
                                        Usage::Zero,
                                    )?;
                                }
                                Ok(())
                            })();
                            ctxs[idx].truncate(p_len);
                            ctor_res?;
                        }
                        Ok((eff_mode, lvl))
                    })()
                    .map_err(|e| (s.name.clone(), e))?;
                    let pc = PosCheck::new(self, &s.name, s.params.len(), s.indices.len());
                    let mut new_psp = Vec::with_capacity(s.params.len());
                    for i in 0..s.params.len() {
                        let base_t = PosTarget::Param(s.params.len() - 1 - i);
                        let mut ok = true;
                        'param_chk: for c in &s.ctors {
                            for (fi, (_, fty)) in c.fields.iter().enumerate() {
                                let Some(t) = base_t.shift(fi) else {
                                    ok = false;
                                    break 'param_chk;
                                };
                                if !pc
                                    .strictly_pos(t, fty, fi, 32)
                                    .map_err(|e| (s.name.clone(), e))?
                                {
                                    ok = false;
                                    break 'param_chk;
                                }
                            }
                        }
                        new_psp.push(ok);
                    }
                    let d = Arc::make_mut(self.inds_mut().get_mut(&s.name).unwrap());
                    if eff_mode != d.mode || lvl != d.level || new_psp != d.param_strictly_positive
                    {
                        (d.mode, d.level, d.param_strictly_positive, changed) =
                            (eff_mode, lvl, new_psp, true);
                    }
                    if iter == 0 {
                        d.ctors = s.ctors.clone();
                    }
                }
                if iter > 0 && !changed {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err((group[0].name.clone(), KernelError::ReductionFuelExhausted));
            }
            // Re-validate every inductive's header telescope against converged levels/modes (`R3-S1-06`).
            for s in &group {
                let _ = check_header(self, s)?;
            }
            for (i, s) in group.iter().enumerate() {
                let pc = PosCheck::new(self, &s.name, s.params.len(), s.indices.len());
                for (j, other) in group.iter().enumerate() {
                    for (_, ity) in &s.indices {
                        if mentions_target(self, PosTarget::Data(&other.name), ity, 32)
                            .map_err(|e| (s.name.clone(), e))?
                        {
                            return Err(non_pos_err(
                                &s.name,
                                "index type cannot mention inductive in same mutual group",
                            ));
                        }
                    }
                    for ctor in &s.ctors {
                        for ridx in &ctor.ret_indices {
                            if mentions_target(self, PosTarget::Data(&other.name), ridx, 32)
                                .map_err(|e| (s.name.clone(), e))?
                            {
                                return Err((
                                    s.name.clone(),
                                    KernelError::NonPositiveInductive(
                                        s.name.clone(),
                                        ctor.name.clone(),
                                    ),
                                ));
                            }
                        }
                    }
                    if i == j || (reach[i][j] && reach[j][i]) {
                        for ctor in &s.ctors {
                            for (fi, (_, f)) in ctor.fields.iter().enumerate() {
                                if !pc
                                    .strictly_pos(PosTarget::Data(&other.name), f, fi, 32)
                                    .map_err(|e| (s.name.clone(), e))?
                                {
                                    return Err((
                                        s.name.clone(),
                                        KernelError::NonPositiveInductive(
                                            s.name.clone(),
                                            ctor.name.clone(),
                                        ),
                                    ));
                                }
                            }
                            charge_infer_step().map_err(|e| (s.name.clone(), e))?;
                        }
                    }
                }
            }
            for s in &group {
                let ok = large_elim_ok(self, &self.inductives[&s.name]);
                Arc::make_mut(self.inds_mut().get_mut(&s.name).unwrap()).allows_large_elim = ok;
            }
            Ok(())
        })();
        if let Err(e) = res {
            for s in &group {
                self.inds_mut().remove(&s.name);
            }
            return Err(e);
        }
        Ok(())
    }
}

/// Local context entry (type + declared multiplicity).
#[derive(Clone, Debug)]
pub struct LocalEntry {
    pub mult: Usage,
    pub ty: Term,
}

/// Kernel typechecking, linearity, layout, second-class, and totality errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelError {
    UnboundVar(usize),
    UnknownGlobal(GlobalKey),
    UnknownInductive(String),
    UnknownCtor(String, usize),
    ExpectedType(Box<Term>),
    ExpectedPi(Box<Term>),
    ExpectedSigma(Box<Term>),
    ExpectedLazy(Box<Term>),
    ExpectedInductive(Box<Term>),
    ArityMismatch(String, usize, usize),
    TypeMismatch {
        expected: Box<Term>,
        found: Box<Term>,
    },
    MultiplicityViolation {
        binder_depth: usize,
        declared: Usage,
        consumed: Usage,
    },
    BranchMultiplicityMismatch {
        then_usage: Vec<Usage>,
        else_usage: Vec<Usage>,
    },
    PairMultiplicityMismatch(Usage, Usage),
    FirstClassFunctionForbidden(String, Box<Term>),
    SecondClassBorrowEscaped(String, Box<Term>),
    SubstructuralRequiresLinearUsage(Box<Term>),
    UniqueCapturedInSpeculation(usize),
    NonPositiveInductive(String, String),
    NonExhaustiveMatch(String, usize),
    NotFlatType(Box<Term>),
    NonStructuralRecursion,
    ReductionFuelExhausted,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

fn check_ty_ok(ok: bool, found: &Term, expected: &Term) -> Result<(), KernelError> {
    ok.then_some(()).ok_or_else(|| KernelError::TypeMismatch {
        expected: Box::new(expected.clone()),
        found: Box::new(found.clone()),
    })
}

fn expect_eq(env: &Env, ctx: &mut Vec<LocalEntry>, f: &Term, e: &Term) -> Result<(), KernelError> {
    check_ty_ok(def_eq(env, ctx, f, e, DEFAULT_FUEL)?, f, e)
}

fn expect_sub(env: &Env, ctx: &mut Vec<LocalEntry>, f: &Term, e: &Term) -> Result<(), KernelError> {
    let mut fuel = DEFAULT_FUEL;
    check_ty_ok(
        sub_ty_inner(env, ctx, f, e, &mut fuel, MAX_WHNF_DEPTH)?,
        f,
        e,
    )
}

fn expect_sigma(env: &Env, ty: &Term) -> Result<(Usage, Box<Term>, Box<Term>), KernelError> {
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Ok((*fst_mult, fst_ty.clone(), snd_ty.clone())),
        _ => Err(KernelError::ExpectedSigma(Box::new(w))),
    }
}

fn check_mult(binder_depth: usize, declared: Usage, consumed: Usage) -> Result<(), KernelError> {
    if !declared.allows_consumption(consumed) {
        return Err(KernelError::MultiplicityViolation {
            binder_depth,
            declared,
            consumed,
        });
    }
    Ok(())
}

fn check_mult_absurd(
    binder_depth: usize,
    declared: Usage,
    consumed: Usage,
    absurd: bool,
) -> Result<(), KernelError> {
    if absurd && declared == Usage::One && consumed == Usage::Zero {
        return Ok(());
    }
    check_mult(binder_depth, declared, consumed)
}

pub fn check(env: &Env, term: &Term, expected_ty: &Term) -> Result<(), KernelError> {
    let _guard = DepthGuard::enter()?;
    let mut ctx = Vec::new();
    let mode = if ensure_sort(env, &mut ctx, expected_ty)?.is_prop() {
        Usage::Zero
    } else {
        Usage::One
    };
    let (inferred, _) = infer(env, &mut ctx, term, mode)?;
    expect_sub(env, &mut ctx, &inferred, expected_ty)
}

/// Check `term : expected_ty` and return authoritative per-subterm `KernelSortTable` (ephemeral).
pub fn check_with_sorts(
    env: &Env,
    term: &Term,
    expected_ty: &Term,
) -> Result<KernelSortTable, KernelError> {
    let mut rec = SortRecorderGuard::enter(&[term, expected_ty]);
    check(env, term, expected_ty)?;
    Ok(rec.take())
}

/// Infer `term` under `locals` at `mode` and return `(ty, KernelSortTable)`.
pub fn infer_with_sorts(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
    mode: Usage,
) -> Result<(Term, KernelSortTable), KernelError> {
    let mut rec = SortRecorderGuard::enter(&[term]);
    let _guard = DepthGuard::enter()?;
    let (ty, _) = infer(env, &mut locals_ctx(locals), term, mode)?;
    Ok((ty, rec.take()))
}

pub fn infer_closed(env: &Env, term: &Term) -> Result<Term, KernelError> {
    Ok(infer(env, &mut Vec::new(), term, Usage::One)?.0)
}

fn locals_ctx(locals: &[(Usage, Term)]) -> Vec<LocalEntry> {
    locals
        .iter()
        .map(|(m, t)| LocalEntry {
            mult: *m,
            ty: t.clone(),
        })
        .collect()
}

pub fn infer_with_ctx(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
) -> Result<Term, KernelError> {
    with_ctx_rollback(ctx, |c| Ok(infer(env, c, term, Usage::Zero)?.0))
}

pub fn infer_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    term: &Term,
) -> Result<Term, KernelError> {
    infer_with_ctx(env, &mut locals_ctx(locals), term)
}

pub fn def_eq_with_locals(
    env: &Env,
    locals: &[(Usage, Term)],
    a: &Term,
    b: &Term,
) -> Result<bool, KernelError> {
    def_eq(env, &mut locals_ctx(locals), a, b, DEFAULT_FUEL)
}

pub fn type_resource_mode(env: &Env, ty: &Term) -> ResourceMode {
    ensure_sort(env, &mut Vec::new(), ty).map_or(ResourceMode::LINEAR_UNIQUE, Sort::mode)
}

/// Returns `true` iff `ty` is concretely copyable under `ctx` (zero-clone rollback).
pub fn is_copyable_type_with_ctx(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> bool {
    with_ctx_rollback(ctx, |c| {
        ensure_sort(env, c, ty).and_then(|s| copy_status(env, c, ty, s))
    })
    .is_ok_and(CopyStatus::is_copyable)
}

/// Returns `true` iff `ty` is concretely copyable under `locals` (matches `Borrow`/`Match`).
pub fn is_copyable_type_with_locals(env: &Env, locals: &[(Usage, Term)], ty: &Term) -> bool {
    is_copyable_type_with_ctx(env, &mut locals_ctx(locals), ty)
}

pub fn is_copyable_type(env: &Env, ty: &Term) -> bool {
    is_copyable_type_with_ctx(env, &mut Vec::new(), ty)
}

pub fn is_flat_type(env: &Env, ty: &Term) -> bool {
    let Ok(_guard) = DepthGuard::enter() else {
        return false;
    };
    let mut budget = DEFAULT_FUEL;
    let mut seen = BTreeMap::new();
    is_flat_in_ctx(env, ty, 32, &mut budget, &mut seen)
}

fn is_whnf_redex(t: &Term) -> bool {
    use Term::*;
    matches!(
        t,
        Global(_)
            | App { .. }
            | Let { .. }
            | LetPair { .. }
            | If { .. }
            | PrimOp { .. }
            | Force(_)
            | Match { .. }
            | TryAlt { .. }
    )
}

fn whnf_if_redex<'a>(env: &'a Env, t: &'a Term) -> Result<Cow<'a, Term>, KernelError> {
    if is_whnf_redex(t) {
        whnf(env, t, DEFAULT_FUEL).map(Cow::Owned)
    } else {
        Ok(Cow::Borrowed(t))
    }
}

fn is_flat_in_ctx(
    env: &Env,
    ty: &Term,
    depth: usize,
    budget: &mut usize,
    seen: &mut BTreeMap<String, bool>,
) -> bool {
    if depth == 0 || *budget == 0 || charge_infer_step().is_err() {
        return false;
    }
    *budget -= 1;
    let Ok(w) = whnf_if_redex(env, ty) else {
        return false;
    };
    match &*w {
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::Eq { .. } | Term::IsFlat(_) => true,
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            (*fst_mult == Usage::Zero || is_flat_in_ctx(env, fst_ty, depth - 1, budget, seen))
                && is_flat_in_ctx(env, snd_ty, depth - 1, budget, seen)
        }
        Term::ArrayTy { elem_ty, .. } => is_flat_in_ctx(env, elem_ty, depth - 1, budget, seen),
        Term::DataTy { name, args } => {
            if args.is_empty()
                && let Some(&cached) = seen.get(name)
            {
                return cached;
            }
            let res = env.get_inductive(name).is_some_and(|decl| {
                if decl.is_prop {
                    return true;
                }
                if args.len() != decl.params.len() + decl.indices.len() {
                    return false;
                }
                let type_args = &args[..decl.params.len()];
                let mut f = DEFAULT_FUEL;
                !decl.is_recursive
                    && decl.ctors.iter().all(|c| {
                        c.fields.iter().enumerate().all(|(fi, (m, fty))| {
                            *m == Usage::Zero
                                || subst_params_under_binders(fty, type_args, fi, &mut f).is_ok_and(
                                    |inst| is_flat_in_ctx(env, &inst, depth - 1, budget, seen),
                                )
                        })
                    })
            });
            if args.is_empty() {
                seen.insert(name.clone(), res);
            }
            res
        }
        _ => false,
    }
}

fn is_base_closed(t: &Term) -> bool {
    matches!(
        t,
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy | Term::Sort(_)
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyStatus {
    Copyable,
    NonCopyable,
    Unknown,
}

impl CopyStatus {
    const fn is_copyable(self) -> bool {
        matches!(self, Self::Copyable)
    }
}

/// Subject-reduction-preserving copyability classification derived directly from stratified `Sort`:
/// - `Prop`, `Borrow(_)`, and level-0 unrestricted `Val(0, UNRESTRICTED)` are ALWAYS `Copyable`
///   (they sit at the bottom of the `Val(0, _)` lattice, so no substitution/reduction can ever
///   make them non-copyable).
/// - `Comp(_)` and universe-bearing `Val(u >= 1, UNRESTRICTED)` are `NonCopyable`.
/// - Substructural `Val(_, m)` is `NonCopyable` iff `ty` has a rigid substructural head
///   (preventing neutral type variables `A : Val(0, LINEAR)` from flipping under substitution
///   in `borrow_field_ty`, preserving Subject Reduction `R12-S1-01`).
fn copy_status(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    s: Sort,
) -> Result<CopyStatus, KernelError> {
    match s {
        Sort::Prop | Sort::Borrow(_) => Ok(CopyStatus::Copyable),
        Sort::Comp(_, _) => Ok(CopyStatus::NonCopyable),
        Sort::Val(0, m) if !m.is_substructural() => Ok(CopyStatus::Copyable),
        Sort::Val(_, m) if !m.is_substructural() => Ok(CopyStatus::NonCopyable),
        Sort::Val(_, _) => rigid_substructural_status(env, ctx, ty, 32),
    }
}

fn rigid_substructural_status(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    depth: usize,
) -> Result<CopyStatus, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Ok(CopyStatus::Unknown);
    }
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::DataTy { name, .. } => Ok(
            if env
                .get_inductive(name)
                .is_some_and(|d| d.mode.is_substructural() || d.level >= 1)
            {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            },
        ),
        Term::Global(g) => Ok(
            if let Some(d) = env.get(g)
                && d.body.is_none()
                && let Ok(Term::Sort(s)) = whnf(env, &d.ty, DEFAULT_FUEL)
                && (s.is_comp() || matches!(s, Sort::Val(u, m) if u >= 1 || m.is_substructural()))
            {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            },
        ),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            if *fst_mult != Usage::Zero {
                let s1 = ensure_sort(env, ctx, fst_ty)?;
                if copy_status(env, ctx, fst_ty, s1)? == CopyStatus::NonCopyable {
                    return Ok(CopyStatus::NonCopyable);
                }
            }
            let snd_non_copy = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                Ok(copy_status(env, ctx, snd_ty, s2)? == CopyStatus::NonCopyable)
            })?;
            Ok(if snd_non_copy {
                CopyStatus::NonCopyable
            } else {
                CopyStatus::Unknown
            })
        }
        Term::ArrayTy { elem_ty, .. } | Term::LazyTy(elem_ty) => {
            rigid_substructural_status(env, ctx, elem_ty, depth - 1)
        }
        Term::If {
            then_br, else_br, ..
        } => {
            let c1 = rigid_substructural_status(env, ctx, then_br, depth - 1)?;
            let c2 = rigid_substructural_status(env, ctx, else_br, depth - 1)?;
            Ok(
                if c1 == CopyStatus::NonCopyable && c2 == CopyStatus::NonCopyable {
                    CopyStatus::NonCopyable
                } else {
                    CopyStatus::Unknown
                },
            )
        }
        _ => Ok(CopyStatus::Unknown),
    }
}

fn borrow_field_ty(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    is_borrowed: bool,
    ty: Term,
) -> Result<Term, KernelError> {
    if !is_borrowed {
        return Ok(ty);
    }
    let s = ensure_sort(env, ctx, &ty)?;
    match copy_status(env, ctx, &ty, s)? {
        CopyStatus::Copyable => Ok(ty),
        CopyStatus::NonCopyable => Ok(Term::borrow_ty(ty)),
        CopyStatus::Unknown => Err(KernelError::SecondClassBorrowEscaped(
            "borrowed field has polymorphic/unknown copyability".into(),
            ty.into(),
        )),
    }
}

fn with_ctx_rollback<R>(ctx: &mut Vec<LocalEntry>, f: impl FnOnce(&mut Vec<LocalEntry>) -> R) -> R {
    let n0 = ctx.len();
    let r = f(ctx);
    ctx.truncate(n0);
    r
}

fn with_local<R>(
    ctx: &mut Vec<LocalEntry>,
    mult: Usage,
    ty: Term,
    f: impl FnOnce(&mut Vec<LocalEntry>) -> R,
) -> R {
    ctx.push(LocalEntry { mult, ty });
    let r = f(ctx);
    ctx.pop();
    r
}

fn with_two_locals<R>(
    ctx: &mut Vec<LocalEntry>,
    a: (Usage, Term),
    b: (Usage, Term),
    f: impl FnOnce(&mut Vec<LocalEntry>) -> R,
) -> R {
    with_ctx_rollback(ctx, |ctx| {
        ctx.push(LocalEntry { mult: a.0, ty: a.1 });
        ctx.push(LocalEntry { mult: b.0, ty: b.1 });
        f(ctx)
    })
}

fn build_rec_fn_ty(
    index_params: &[(Usage, Term)],
    mult: Usage,
    arg_ty: &Term,
    ret_ty: &Term,
) -> Term {
    let mut acc = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
    for (im, ity) in index_params.iter().rev() {
        acc = Term::pi(*im, ity.clone(), acc);
    }
    acc
}

fn with_rec_locals<R>(
    ctx: &mut Vec<LocalEntry>,
    index_params: &[(Usage, Term)],
    mult: Usage,
    mode: Usage,
    arg_ty: &Term,
    ret_ty: &Term,
    f: impl FnOnce(&mut Vec<LocalEntry>) -> Result<R, KernelError>,
) -> Result<R, KernelError> {
    let fn_ty = build_rec_fn_ty(index_params, mult, arg_ty, ret_ty);
    with_ctx_rollback(ctx, |ctx| {
        ctx.push(LocalEntry {
            mult: Usage::Many,
            ty: fn_ty,
        });
        for (j, (im, ity)) in index_params.iter().enumerate() {
            ctx.push(LocalEntry {
                mult: mode * *im,
                ty: shift_bounded(ity, 1, j)?,
            });
        }
        ctx.push(LocalEntry {
            mult: mode * mult,
            ty: shift_bounded(arg_ty, 1, index_params.len())?,
        });
        f(ctx)
    })
}

fn check_expr(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    expected: &Term,
    mode: Usage,
) -> Result<UsageVec, KernelError> {
    let (ty, u) = infer(env, ctx, term, mode)?;
    if let Err(err) = expect_sub(env, ctx, &ty, expected) {
        if matches!(err, KernelError::TypeMismatch { .. })
            && is_whnf_redex(term)
            && let Term::Sort(s_exp) = &*whnf_if_redex(env, expected)?
            && ensure_sort(env, ctx, term)?.is_subsort_of(*s_exp)
        {
            return Ok(u);
        }
        return Err(err);
    }
    Ok(u)
}

fn ind<'a>(env: &'a Env, n: &str) -> Result<&'a InductiveDecl, KernelError> {
    env.get_inductive(n)
        .ok_or_else(|| KernelError::UnknownInductive(n.into()))
}

fn ctor(d: &InductiveDecl, i: usize) -> Result<&CtorDecl, KernelError> {
    d.ctors
        .get(i)
        .ok_or_else(|| KernelError::UnknownCtor(d.name.clone(), i))
}

fn check_arity(ctx: impl Into<String>, exp: usize, found: usize) -> Result<(), KernelError> {
    (found == exp)
        .then_some(())
        .ok_or_else(|| KernelError::ArityMismatch(ctx.into(), exp, found))
}

fn borrow_wrap(wt: Term) -> Term {
    if matches!(wt, Term::BorrowTy(_)) {
        wt
    } else {
        Term::borrow_ty(wt)
    }
}

fn unwrap_borrow(env: &Env, ty: &Term) -> Result<(bool, Term), KernelError> {
    let w = whnf(env, ty, DEFAULT_FUEL)?;
    match &w {
        Term::BorrowTy(b) => Ok((true, whnf(env, b, DEFAULT_FUEL)?)),
        _ => Ok((false, w)),
    }
}

fn ensure_first_order(s: Sort, label: &str, ty: &Term) -> Result<(), KernelError> {
    match s {
        Sort::Prop | Sort::Val(_, _) => Ok(()),
        Sort::Comp(_, _) => Err(KernelError::FirstClassFunctionForbidden(
            label.into(),
            ty.clone().into(),
        )),
        Sort::Borrow(_) => Err(KernelError::SecondClassBorrowEscaped(
            label.into(),
            ty.clone().into(),
        )),
    }
}

fn ensure_no_borrow(s: Sort, label: &str, ty: &Term) -> Result<(), KernelError> {
    if s.is_borrow() {
        Err(KernelError::SecondClassBorrowEscaped(
            label.into(),
            ty.clone().into(),
        ))
    } else {
        Ok(())
    }
}

fn ensure_binding_mult(mult: Usage, ty: &Term, s: Sort) -> Result<(), KernelError> {
    if mult == Usage::Many && s.mode().is_substructural() {
        return Err(KernelError::SubstructuralRequiresLinearUsage(
            ty.clone().into(),
        ));
    }
    Ok(())
}

/// Check `term : expected` at CBV binder multiplicity `mult` under ambient `mode ∈ {Zero, One}`,
/// keeping internal `infer` strictly in `{Zero, One}` and scaling outer captures (`R7-S1-01`).
fn check_expr_cbv(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    expected: &Term,
    mode: Usage,
    mult: Usage,
    prop_lbl: &str,
) -> Result<UsageVec, KernelError> {
    if mode == Usage::Zero || mult == Usage::Zero {
        let _ = check_expr(env, ctx, term, expected, Usage::Zero)?;
        return Ok(UsageVec::zeros(ctx.len()));
    }
    let exp_s = ensure_sort(env, ctx, expected)?;
    let sc = if mult == Usage::Many && !copy_status(env, ctx, expected, exp_s)?.is_copyable() {
        Usage::Many
    } else {
        Usage::One
    };
    let u = check_expr(env, ctx, term, expected, Usage::One)?;
    forbid_prop_runtime_capture(env, ctx, Usage::One, expected, exp_s, &u, prop_lbl)?;
    Ok(u.scale(sc))
}

fn try_infer_zero(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
) -> Result<Option<Term>, KernelError> {
    with_ctx_rollback(ctx, |ctx| match infer(env, ctx, term, Usage::Zero) {
        Ok((ty, _)) => Ok(Some(ty)),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        Err(_) => Ok(None),
    })
}

fn ok_or_fuel<T>(r: Result<T, KernelError>) -> Result<Option<T>, KernelError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        Err(_) => Ok(None),
    }
}

/// Substitute uniform `type_args` (living in outer `ctx`) into `ty` (living in
/// `[params[0..p], extra[0..extra_binders]]`), yielding a term in `[ctx..., extra[0..extra_binders]]`.
fn subst_params_under_binders(
    ty: &Term,
    type_args: &[Term],
    extra_binders: usize,
    fuel: &mut usize,
) -> Result<Term, KernelError> {
    if type_args.is_empty() || is_base_closed(ty) || matches!(ty, Term::Global(_)) {
        charge_term_work(ty, fuel)?;
        return Ok(ty.clone());
    }
    if extra_binders == 0 {
        return subst_params_bounded(ty, type_args, fuel);
    }
    let k_s = isize::try_from(extra_binders).map_err(|_| KernelError::UnboundVar(0))?;
    let mut vals = Vec::with_capacity(type_args.len() + extra_binders);
    for a in type_args {
        vals.push(shift_bounded(a, k_s, 0)?);
    }
    for j in (0..extra_binders).rev() {
        vals.push(Term::Var(j));
    }
    subst_params_bounded(ty, &vals, fuel)
}

fn push_match_arm_fields(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ctor: &CtorDecl,
    type_args: &[Term],
    is_borrowed: bool,
    mode: Usage,
) -> Result<Vec<Usage>, KernelError> {
    let base_n = ctx.len();
    let mut uses = Vec::with_capacity(ctor.fields.len());
    let mut fuel = DEFAULT_FUEL;
    let res = (|| -> Result<(), KernelError> {
        for (fi, (fm, ft)) in ctor.fields.iter().enumerate() {
            let inst = subst_params_under_binders(ft, type_args, fi, &mut fuel)?;
            let (u, bt) = if !is_borrowed {
                (mode * *fm, inst)
            } else if *fm != Usage::Zero {
                (mode * Usage::Many, borrow_field_ty(env, ctx, true, inst)?)
            } else {
                ensure_sort(env, ctx, &inst)?;
                (Usage::Zero, inst)
            };
            uses.push(u);
            ctx.push(LocalEntry { mult: u, ty: bt });
        }
        Ok(())
    })();
    if let Err(e) = res {
        ctx.truncate(base_n);
        return Err(e);
    }
    Ok(uses)
}

/// Push `[idx_0..idx_{q-1}, scrut]` motive binders (`Usage::Zero`) for dependent `Match`.
fn push_motive_binders(
    ctx: &mut Vec<LocalEntry>,
    decl: &InductiveDecl,
    type_args: &[Term],
    is_borrowed: bool,
    fuel: &mut usize,
) -> Result<(), KernelError> {
    let base_n = ctx.len();
    let q = decl.indices.len();
    let res = (|| -> Result<(), KernelError> {
        for (j, (_, ity)) in decl.indices.iter().enumerate() {
            let inst = subst_params_under_binders(ity, type_args, j, fuel)?;
            ctx.push(LocalEntry {
                mult: Usage::Zero,
                ty: inst,
            });
        }
        let q_s = isize::try_from(q).map_err(|_| KernelError::UnboundVar(0))?;
        let mut all_args = Vec::with_capacity(type_args.len() + q);
        for a in type_args {
            all_args.push(shift_bounded(a, q_s, 0)?);
        }
        for j in (0..q).rev() {
            all_args.push(Term::Var(j));
        }
        let data_ty = Term::DataTy {
            name: decl.name.clone(),
            args: all_args,
        };
        let scrut_ty = if is_borrowed {
            Term::borrow_ty(data_ty)
        } else {
            data_ty
        };
        ctx.push(LocalEntry {
            mult: Usage::Zero,
            ty: scrut_ty,
        });
        Ok(())
    })();
    if let Err(e) = res {
        ctx.truncate(base_n);
        return Err(e);
    }
    Ok(())
}

/// Sound constructor/literal disjointness check for GADT absurd-branch refutation:
/// returns `Ok(true)` ONLY when `a` and `b` have provably disjoint canonical heads
/// under ANY substitution for outer vars and pattern vars `Var(0..field_count)`.
fn indices_disjoint(
    env: &Env,
    a: &Term,
    b: &Term,
    field_count: usize,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    charge_infer_step()?;
    if depth == 0 {
        return Ok(false);
    }
    let wa = whnf_cow(env, a, fuel, depth)?;
    let wb = whnf_cow(env, b, fuel, depth)?;
    match (&*wa, &*wb) {
        (Term::Var(v), _) | (_, Term::Var(v)) if *v < field_count => Ok(false),
        (
            Term::Ctor {
                data_name: d1,
                ctor_idx: c1,
                fields: f1,
                ..
            },
            Term::Ctor {
                data_name: d2,
                ctor_idx: c2,
                fields: f2,
                ..
            },
        ) if d1 == d2 && env.get_inductive(d1).is_some_and(|d| !d.is_prop) => {
            if c1 != c2 {
                return Ok(true);
            }
            if f1.len() == f2.len() {
                for (x, y) in f1.iter().zip(f2) {
                    if indices_disjoint(env, x, y, field_count, fuel, depth - 1)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        (Term::BoolVal(x), Term::BoolVal(y)) => Ok(x != y),
        (Term::IntVal(k1, x), Term::IntVal(k2, y)) if k1 == k2 => {
            Ok(k1.normalize(*x) != k2.normalize(*y))
        }
        (Term::StrVal(x), Term::StrVal(y)) => Ok(x != y),
        (Term::BytesVal(x), Term::BytesVal(y)) => Ok(x != y),
        (
            Term::Pair {
                fst: a1, snd: b1, ..
            },
            Term::Pair {
                fst: a2, snd: b2, ..
            },
        ) => Ok(indices_disjoint(env, a1, a2, field_count, fuel, depth - 1)?
            || indices_disjoint(env, b1, b2, field_count, fuel, depth - 1)?),
        _ => Ok(false),
    }
}

fn term_any(term: &Term, depth: usize, pred: &mut impl FnMut(usize, &Term) -> bool) -> bool {
    let mut stack = vec![(term, depth)];
    while let Some((cur, d)) = stack.pop() {
        if pred(d, cur) {
            return true;
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta)));
            Ok::<(), ()>(())
        });
    }
    false
}

fn mentions_var(target: usize, term: &Term) -> bool {
    term_any(
        term,
        0,
        &mut |d, t| matches!(t, Term::Var(i) if *i == target.saturating_add(d)),
    )
}

fn for_used_ctx_entries(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mut pred: impl FnMut(usize) -> bool,
    mut f: impl FnMut(usize, &LocalEntry, Sort) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    for i in 0..ctx.len() {
        if pred(i) {
            let tail = ctx.split_off(i);
            let res = (|| {
                let es = ensure_sort(env, ctx, &tail[0].ty)?;
                f(i, &tail[0], es)
            })();
            ctx.extend(tail);
            res?;
        }
    }
    Ok(())
}

fn check_captured_ctx_entries(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    u: &UsageVec,
    forbid_sub: bool,
    label: &str,
) -> Result<(), KernelError> {
    for_used_ctx_entries(
        env,
        ctx,
        |i| u.uses[i] != Usage::Zero,
        |i, e, es| {
            ensure_first_order(es, label, &e.ty)?;
            if forbid_sub {
                if !es.is_prop() && (e.mult == Usage::One || es.mode().is_substructural()) {
                    return check_mult(i, Usage::One, Usage::Zero);
                }
            } else {
                check_mult(i, e.mult, Usage::Many)?;
            }
            Ok(())
        },
    )
}

/// `R17-S1-02`/`R18-HB-05`: `Prop`-sorted functions are erased and cannot declare `Usage::One` non-Prop params.
fn ensure_pi_prop_mult(
    n: usize,
    mult: Usage,
    fn_mode: ResourceMode,
    s1: Sort,
    s2: Sort,
) -> Result<Sort, KernelError> {
    let ps = pi_sort(fn_mode, s1, s2);
    if ps.is_prop() && mult == Usage::One && !s1.is_prop() {
        return Err(KernelError::MultiplicityViolation {
            binder_depth: n,
            declared: Usage::One,
            consumed: Usage::Zero,
        });
    }
    Ok(ps)
}

fn forbid_prop_runtime_capture(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    ty: &Term,
    sort: Sort,
    u: &UsageVec,
    label: &str,
) -> Result<(), KernelError> {
    if mode == Usage::Zero {
        return Ok(());
    }
    if sort.is_prop() {
        return check_captured_ctx_entries(env, ctx, u, true, label);
    }
    if !is_erased_ty(env, ty, sort)? {
        return Ok(());
    }
    // `R1V-S1-01`: non-`Prop` erased expressions (`Type u`, `... -> Type u`) lower to
    // `IrId::ERASED` and are never evaluated at runtime, so they must not consume
    // non-erased linear/unique locals (while allowing unrestricted second-class calls).
    for_used_ctx_entries(
        env,
        ctx,
        |i| u.uses[i] != Usage::Zero,
        |i, e, es| {
            if !is_erased_ty(env, &e.ty, es)?
                && (e.mult == Usage::One || es.mode().is_substructural())
            {
                return check_mult(i, Usage::One, Usage::Zero);
            }
            Ok(())
        },
    )
}

fn shift_bounded(term: &Term, delta: isize, cutoff: usize) -> Result<Term, KernelError> {
    if is_base_closed(term) {
        return Ok(term.clone());
    }
    let (tn, _, _, _) = term_nodes_and_var(term, None, MAX_SUBST_NODES)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    charge_infer_steps((tn / 8).max(1))?;
    Ok(term.shift(delta, cutoff))
}

fn pop_type(ty: &Term, k: usize) -> Result<Term, KernelError> {
    if k == 0 {
        return Ok(ty.clone());
    }
    if term_any(
        ty,
        0,
        &mut |d, t| matches!(t, Term::Var(i) if i.checked_sub(d).is_some_and(|r| r < k)),
    ) {
        return Err(KernelError::UnboundVar(0));
    }
    let dk = isize::try_from(k).map_err(|_| KernelError::UnboundVar(0))?;
    shift_bounded(ty, -dk, 0)
}

#[derive(Clone, Copy)]
enum PosTarget<'a> {
    Data(&'a str),
    Param(usize),
}

impl<'a> PosTarget<'a> {
    fn shift(self, d: usize) -> Option<Self> {
        match self {
            PosTarget::Data(n) => Some(PosTarget::Data(n)),
            PosTarget::Param(p) => p.checked_add(d).map(PosTarget::Param),
        }
    }
}

fn mentions_target(
    env: &Env,
    target: PosTarget<'_>,
    term: &Term,
    depth: usize,
) -> Result<bool, KernelError> {
    charge_infer_step()?;
    if depth == 0 {
        return Ok(true);
    }
    let w = match whnf_if_redex(env, term) {
        Ok(w) => w,
        Err(e @ KernelError::ReductionFuelExhausted) => return Err(e),
        Err(_) => return Ok(true),
    };
    match (&*w, target) {
        (
            Term::DataTy { name, .. }
            | Term::Ctor {
                data_name: name, ..
            },
            PosTarget::Data(t),
        ) if name == t => Ok(true),
        (Term::Var(i), PosTarget::Param(p)) if *i == p => Ok(true),
        _ => {
            enum Hit {
                Found,
                Err(KernelError),
            }
            match w.try_visit_children(&mut |d, c| {
                let Some(st) = target.shift(d) else {
                    return Err(Hit::Found);
                };
                if mentions_target(env, st, c, depth - 1).map_err(Hit::Err)? {
                    Err(Hit::Found)
                } else {
                    Ok(())
                }
            }) {
                Ok(()) => Ok(false),
                Err(Hit::Found) => Ok(true),
                Err(Hit::Err(e)) => Err(e),
            }
        }
    }
}

struct PosCheck<'a> {
    env: &'a Env,
    self_name: &'a str,
    self_params: usize,
    self_indices: usize,
}

impl<'a> PosCheck<'a> {
    fn new(env: &'a Env, self_name: &'a str, self_params: usize, self_indices: usize) -> Self {
        Self {
            env,
            self_name,
            self_params,
            self_indices,
        }
    }

    fn under_binder(
        &self,
        target: PosTarget<'_>,
        bdepth: usize,
        body: &Term,
        depth: usize,
    ) -> Result<bool, KernelError> {
        let Some((st, nb)) = target.shift(1).zip(bdepth.checked_add(1)) else {
            return Ok(false);
        };
        self.strictly_pos(st, body, nb, depth)
    }

    fn strictly_pos(
        &self,
        target: PosTarget<'_>,
        term: &Term,
        bdepth: usize,
        depth: usize,
    ) -> Result<bool, KernelError> {
        charge_infer_step()?;
        if depth == 0 {
            return Ok(false);
        }
        let w = match whnf_if_redex(self.env, term) {
            Ok(w) => w,
            Err(e @ KernelError::ReductionFuelExhausted) => return Err(e),
            Err(_) => return Ok(false),
        };
        match &*w {
            Term::DataTy { name, args } if name == self.self_name => {
                if args.len() != self.self_params + self.self_indices {
                    return Ok(false);
                }
                let (pargs, iargs) = args.split_at(self.self_params);
                for ia in iargs {
                    if mentions_target(self.env, target, ia, depth - 1)? {
                        return Ok(false);
                    }
                }
                let uniform = matches!(target, PosTarget::Param(_))
                    && pargs.iter().enumerate().all(|(i, a)| {
                        self.self_params
                            .checked_sub(1 + i)
                            .and_then(|base| base.checked_add(bdepth))
                            .is_some_and(|exp| matches!(a, Term::Var(v) if *v == exp))
                    });
                if uniform {
                    return Ok(true);
                }
                for a in pargs {
                    if mentions_target(self.env, target, a, depth - 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Term::DataTy { name, args } => {
                let Some(decl) = self.env.get_inductive(name) else {
                    return Ok(false);
                };
                if args.len() != decl.param_strictly_positive.len() + decl.indices.len() {
                    return Ok(false);
                }
                let (pargs, iargs) = args.split_at(decl.param_strictly_positive.len());
                for (a, &sp) in pargs.iter().zip(&decl.param_strictly_positive) {
                    let ok = if sp {
                        self.strictly_pos(target, a, bdepth, depth - 1)?
                    } else {
                        !mentions_target(self.env, target, a, depth - 1)?
                    };
                    if !ok {
                        return Ok(false);
                    }
                }
                for ia in iargs {
                    if mentions_target(self.env, target, ia, depth - 1)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Term::Pi {
                param_ty, body_ty, ..
            } => Ok(!mentions_target(self.env, target, param_ty, depth - 1)?
                && self.under_binder(target, bdepth, body_ty, depth - 1)?),
            Term::App { fun, arg } => Ok(!mentions_target(self.env, target, arg, depth - 1)?
                && self.strictly_pos(target, fun, bdepth, depth - 1)?),
            // Explicit whitelist of strictly-positive type formers (`R3-S1-02`).
            w if w.is_leaf() => Ok(true),
            Term::Sigma { fst_ty, snd_ty, .. } => {
                Ok(self.strictly_pos(target, fst_ty, bdepth, depth - 1)?
                    && self.under_binder(target, bdepth, snd_ty, depth - 1)?)
            }
            Term::ArrayTy { len, elem_ty } => {
                Ok(!mentions_target(self.env, target, len, depth - 1)?
                    && self.strictly_pos(target, elem_ty, bdepth, depth - 1)?)
            }
            Term::LazyTy(inner) | Term::BorrowTy(inner) | Term::IsFlat(inner) => {
                self.strictly_pos(target, inner, bdepth, depth - 1)
            }
            Term::If {
                cond,
                then_br,
                else_br,
            } => Ok(!mentions_target(self.env, target, cond, depth - 1)?
                && self.strictly_pos(target, then_br, bdepth, depth - 1)?
                && self.strictly_pos(target, else_br, bdepth, depth - 1)?),
            other => Ok(!mentions_target(self.env, target, other, depth - 1)?),
        }
    }
}

fn term_nodes_and_var(
    term: &Term,
    target: Option<usize>,
    limit: usize,
) -> Option<(usize, usize, usize, bool)> {
    let mut stack = vec![(term, 0usize, 0usize)];
    let (mut nodes, mut hits, mut max_hit_or_ast_d, mut has_free) = (0usize, 0usize, 0usize, false);
    while let Some((cur, d, ast_d)) = stack.pop() {
        let weight = match cur {
            Term::StrVal(s) => 1 + s.len() / 64,
            Term::BytesVal(b) => 1 + b.len() / 64,
            _ => 1,
        };
        nodes = nodes.saturating_add(weight);
        if nodes > limit || ast_d > MAX_SUBST_DEPTH {
            return None;
        }
        if target.is_none() {
            max_hit_or_ast_d = max_hit_or_ast_d.max(ast_d);
        } else if let (Some(t), Term::Var(v)) = (target, cur) {
            if *v >= d {
                has_free = true;
            }
            if *v == t.saturating_add(d) {
                hits += 1;
                max_hit_or_ast_d = max_hit_or_ast_d.max(ast_d);
            }
        }
        let _ = cur.try_visit_children(&mut |delta, c| {
            stack.push((c, d.saturating_add(delta), ast_d + 1));
            Ok::<(), ()>(())
        });
    }
    Some((nodes, hits, max_hit_or_ast_d, has_free))
}

fn subst_top_bounded_with_fuel(
    body: &Term,
    val: &Term,
    val_shift: isize,
    fuel: Option<&mut usize>,
) -> Result<(Term, bool), KernelError> {
    let (bn, hits, max_hit_d, has_free) = term_nodes_and_var(body, Some(0), MAX_SUBST_NODES)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    let out_nodes = if hits > 0 {
        let (vn, _, val_d, _) = term_nodes_and_var(val, None, MAX_SUBST_NODES)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        if max_hit_d.saturating_add(val_d) > MAX_SUBST_DEPTH {
            return Err(KernelError::ReductionFuelExhausted);
        }
        bn.saturating_add(hits.saturating_mul(vn))
    } else {
        bn
    };
    if out_nodes > MAX_SUBST_NODES {
        return Err(KernelError::ReductionFuelExhausted);
    }
    if let Some(f) = fuel {
        *f = f
            .checked_sub(out_nodes / 64)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        charge_infer_steps((out_nodes / 64).max(1))?;
    } else {
        charge_infer_steps((out_nodes / 16).max(1))?;
    }
    if hits == 0 {
        return Ok(if has_free {
            (body.shift(-1, 0), false)
        } else {
            (body.clone(), true)
        });
    }
    let res = if val_shift == 0 {
        body.subst_top(val)
    } else {
        body.subst_top(&val.shift(val_shift, 0))
    };
    Ok((res, false))
}

fn subst_top_bounded(body: &Term, val: &Term) -> Result<Term, KernelError> {
    Ok(subst_top_bounded_with_fuel(body, val, 0, None)?.0)
}

fn subst_params_bounded(ty: &Term, args: &[Term], fuel: &mut usize) -> Result<Term, KernelError> {
    if args.is_empty() || is_base_closed(ty) || matches!(ty, Term::Global(_)) {
        charge_term_work(ty, fuel)?;
        return Ok(ty.clone());
    }
    let k = args.len();
    *fuel = fuel
        .checked_sub(k / 8)
        .ok_or(KernelError::ReductionFuelExhausted)?;
    args.iter()
        .rev()
        .enumerate()
        .try_fold(ty.clone(), |cur, (i, arg)| {
            Ok(subst_top_bounded_with_fuel(&cur, arg, (k - 1 - i) as isize, Some(fuel))?.0)
        })
}

fn is_prop(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<bool, KernelError> {
    with_ctx_rollback(ctx, |ctx| match ensure_sort(env, ctx, ty) {
        Ok(Sort::Prop) => Ok(true),
        Err(KernelError::ReductionFuelExhausted) => Err(KernelError::ReductionFuelExhausted),
        _ => Ok(false),
    })
}

fn ensure_sort(env: &Env, ctx: &mut Vec<LocalEntry>, ty: &Term) -> Result<Sort, KernelError> {
    let (sort, _) = infer(env, ctx, ty, Usage::Zero)?;
    let s = match whnf(env, &sort, DEFAULT_FUEL)? {
        Term::Sort(s) => s,
        other => return Err(KernelError::ExpectedType(Box::new(other))),
    };
    // If `ty` is a WHNF redex whose syntactic sort is not already bottom (`Prop` / `Val(0, UNR)`),
    // refine its sort via `whnf(ty)` so `ensure_sort` is invariant under WHNF reduction (e.g.
    // dependent `If false UniqBuf UnitTy ~> UnitTy`, transparent aliases, `R7-S1-03b`).
    if is_whnf_redex(ty) && !matches!(s, Sort::Prop | Sort::Val(0, ResourceMode::UNRESTRICTED)) {
        let mut fuel = DEFAULT_FUEL;
        let w = whnf(env, ty, DEFAULT_FUEL)?;
        if !term_eq_metered(&w, ty, &mut fuel)? {
            let (ws, _) = infer(env, ctx, &w, Usage::Zero)?;
            if let Term::Sort(s2) = whnf(env, &ws, DEFAULT_FUEL)? {
                return Ok(s2);
            }
        }
    }
    Ok(s)
}

fn pi_sort(fn_mode: ResourceMode, s1: Sort, s2: Sort) -> Sort {
    if s2.is_prop() && !s1.is_borrow() && !fn_mode.is_substructural() {
        Sort::Prop
    } else {
        Sort::Comp(s1.level().max(s2.level()), fn_mode)
    }
}

fn sigma_sort(fst_mult: Usage, s1: Sort, s2: Sort) -> Sort {
    if s1.is_prop() && s2.is_prop() {
        Sort::Prop
    } else {
        let m1 = if fst_mult == Usage::Zero {
            ResourceMode::UNRESTRICTED
        } else {
            s1.mode()
        };
        Sort::Val(s1.level().max(s2.level()), m1.join(s2.mode()))
    }
}

fn shift_rec_state(
    rec_var: usize,
    arg_var: usize,
    subterms: &BTreeSet<usize>,
    k: usize,
) -> Result<(usize, usize, BTreeSet<usize>), KernelError> {
    let nr = rec_var
        .checked_add(k)
        .ok_or(KernelError::NonStructuralRecursion)?;
    let na = arg_var
        .checked_add(k)
        .ok_or(KernelError::NonStructuralRecursion)?;
    let subs = subterms
        .iter()
        .map(|&s| s.checked_add(k).ok_or(KernelError::NonStructuralRecursion))
        .collect::<Result<BTreeSet<_>, _>>()?;
    Ok((nr, na, subs))
}

fn peel_app_spine(mut t: &Term) -> (&Term, Vec<&Term>) {
    let mut rev_args = Vec::new();
    while let Term::App { fun, arg } = t {
        rev_args.push(&**arg);
        t = fun;
    }
    rev_args.reverse();
    (t, rev_args)
}

/// Returns `true` iff uninstantiated `CtorDecl` field type `ty` peels `Pi` binders to a
/// direct recursive occurrence of `rec_ind_name` (preventing impredicative `Prop` parameter
/// instantiation like `PBox (∀ X, PBox X -> PBox X)` from forging a structural subterm).
fn is_recursive_field_ty(env: &Env, ty: &Term, rec_ind_name: &str, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let Ok(w) = whnf_if_redex(env, ty) else {
        return false;
    };
    match &*w {
        Term::DataTy { name, .. } => name == rec_ind_name,
        Term::Pi { body_ty, .. } => is_recursive_field_ty(env, body_ty, rec_ind_name, depth - 1),
        _ => false,
    }
}

struct RecGuard<'a> {
    env: &'a Env,
    ind_name: &'a str,
    index_arity: usize,
}

impl<'a> RecGuard<'a> {
    fn check(
        &self,
        term: &Term,
        rec_var: usize,
        arg_var: usize,
        subterms: &BTreeSet<usize>,
        depth: usize,
    ) -> Result<(), KernelError> {
        if depth == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        match term {
            Term::Var(i) if *i == rec_var => Err(KernelError::NonStructuralRecursion),
            Term::App { .. } => {
                let (head, args) = peel_app_spine(term);
                if matches!(head, Term::Var(f) if *f == rec_var) {
                    if args.len() <= self.index_arity {
                        return Err(KernelError::NonStructuralRecursion);
                    }
                    for a in &args[..self.index_arity] {
                        self.check(a, rec_var, arg_var, subterms, depth - 1)?;
                    }
                    let (dec_head, dec_args) = peel_app_spine(args[self.index_arity]);
                    if !matches!(dec_head, Term::Var(a) if subterms.contains(a)) {
                        return Err(KernelError::NonStructuralRecursion);
                    }
                    for a in dec_args
                        .into_iter()
                        .chain(args[self.index_arity + 1..].iter().copied())
                    {
                        self.check(a, rec_var, arg_var, subterms, depth - 1)?;
                    }
                    Ok(())
                } else {
                    self.check(head, rec_var, arg_var, subterms, depth - 1)?;
                    for a in args {
                        self.check(a, rec_var, arg_var, subterms, depth - 1)?;
                    }
                    Ok(())
                }
            }
            Term::Match {
                scrutinee,
                motive_arity,
                ret_ty,
                arms,
            } => {
                self.check(scrutinee, rec_var, arg_var, subterms, depth - 1)?;
                if *motive_arity == 0 {
                    self.check(ret_ty, rec_var, arg_var, subterms, depth - 1)?;
                } else {
                    let (nr, na, subs) =
                        shift_rec_state(rec_var, arg_var, subterms, *motive_arity)?;
                    self.check(ret_ty, nr, na, &subs, depth - 1)?;
                }
                let (shead, _) = peel_app_spine(scrutinee);
                let dec = matches!(shead, Term::Var(v) if *v == arg_var || subterms.contains(v));
                let rec_decl = dec.then(|| self.env.get_inductive(self.ind_name)).flatten();
                for arm in arms {
                    if arm.field_count > MAX_SUBST_NODES {
                        return Err(KernelError::ReductionFuelExhausted);
                    }
                    let (nr, na, mut subs) =
                        shift_rec_state(rec_var, arg_var, subterms, arm.field_count)?;
                    if let Some(ctor) = rec_decl.and_then(|d| d.ctors.get(arm.ctor_idx))
                        && ctor.fields.len() == arm.field_count
                    {
                        for (fi, (_, fty)) in ctor.fields.iter().enumerate() {
                            if is_recursive_field_ty(self.env, fty, self.ind_name, 32) {
                                subs.insert(arm.field_count - 1 - fi);
                            }
                        }
                    }
                    self.check(&arm.body, nr, na, &subs, depth - 1)?;
                }
                Ok(())
            }
            _ => term.try_visit_children(&mut |d, c| {
                if d == 0 {
                    self.check(c, rec_var, arg_var, subterms, depth - 1)
                } else {
                    let (nr, na, subs) = shift_rec_state(rec_var, arg_var, subterms, d)?;
                    self.check(c, nr, na, &subs, depth - 1)
                }
            }),
        }
    }
}

/// Per-node flags in `NodeSortInfo.flags` for zero-re-inference `ErasedIr` lowering.
pub const NODE_FLAG_ARG_ZERO: u8 = 1 << 0;
pub const NODE_FLAG_ARG_LINEAR: u8 = 1 << 1;
pub const NODE_FLAG_LP_FST_ZERO: u8 = 1 << 2;
pub const NODE_FLAG_LP_SND_PROP: u8 = 1 << 3;
pub const NODE_FLAG_MATCH_PROP: u8 = 1 << 4;
pub const NODE_FLAG_BORROWED: u8 = 1 << 5;
pub const NODE_FLAG_BORROW_TGT_LIN: u8 = 1 << 6;
pub const NODE_FLAG_BORROW_OBS_LIN: u8 = 1 << 7;

/// Authoritative kernel-computed metadata for one checked AST subterm (`&Term` pointer identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeSortInfo {
    pub sort: Sort,
    pub is_type: bool,
    pub erased_value: bool,
    pub mode: Usage,
    pub flags: u8,
}

/// Ephemeral pointer-keyed side-table produced by `check_with_sorts` / `infer_with_sorts`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelSortTable {
    pub nodes: BTreeMap<usize, NodeSortInfo>,
    pub match_data: BTreeMap<usize, String>,
}

impl KernelSortTable {
    #[inline]
    pub fn get(&self, term: &Term) -> Option<&NodeSortInfo> {
        self.nodes.get(&(std::ptr::from_ref(term) as usize))
    }
    #[inline]
    pub fn match_data_name(&self, term: &Term) -> Option<&str> {
        self.match_data
            .get(&(std::ptr::from_ref(term) as usize))
            .map(String::as_str)
    }
}

struct SortRecorder {
    tbl: KernelSortTable,
    live: BTreeSet<usize>,
}

thread_local! {
    static INFER_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INFER_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SORT_TABLE_TLS: std::cell::RefCell<Option<SortRecorder>> = const {
        std::cell::RefCell::new(None)
    };
}

struct SortRecorderGuard(Option<SortRecorder>);
impl SortRecorderGuard {
    fn enter(roots: &[&Term]) -> Self {
        let mut live = BTreeSet::new();
        let mut stack: Vec<&Term> = roots.to_vec();
        while let Some(t) = stack.pop() {
            if live.insert(std::ptr::from_ref(t) as usize) {
                let _ = t.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
        let rec = SortRecorder {
            tbl: KernelSortTable::default(),
            live,
        };
        Self(SORT_TABLE_TLS.with(|m| m.borrow_mut().replace(rec)))
    }
    fn take(&mut self) -> KernelSortTable {
        SORT_TABLE_TLS.with(|m| m.borrow_mut().take().map(|r| r.tbl).unwrap_or_default())
    }
}
impl Drop for SortRecorderGuard {
    fn drop(&mut self) {
        SORT_TABLE_TLS.with(|m| *m.borrow_mut() = self.0.take());
    }
}

#[inline]
fn fbit(cond: bool, bit: u8) -> u8 {
    if cond { bit } else { 0 }
}

impl NodeSortInfo {
    const EMPTY: Self = Self {
        sort: Sort::TYPE0,
        is_type: false,
        erased_value: false,
        mode: Usage::Zero,
        flags: 0,
    };
}

fn add_flags_to(tbl: &mut KernelSortTable, key: usize, flags: u8) {
    if flags != 0 {
        tbl.nodes
            .entry(key)
            .and_modify(|e| e.flags |= flags)
            .or_insert(NodeSortInfo {
                flags,
                ..NodeSortInfo::EMPTY
            });
    }
}

fn record_flags(term: &Term, flags: u8) {
    if flags == 0 {
        return;
    }
    let key = std::ptr::from_ref(term) as usize;
    SORT_TABLE_TLS.with(|m| {
        if let Some(rec) = m.borrow_mut().as_mut()
            && rec.live.contains(&key)
        {
            add_flags_to(&mut rec.tbl, key, flags);
        }
    });
}

#[inline]
fn record_arg_flags(term: &Term, zero: bool, lin: bool, sort: Sort) {
    let is_lin = !sort.is_borrow() && (lin || sort.mode().is_substructural());
    record_flags(
        term,
        fbit(zero, NODE_FLAG_ARG_ZERO) | fbit(is_lin, NODE_FLAG_ARG_LINEAR),
    );
}

fn record_match(term: &Term, data_name: &str, is_prop: bool, is_borrowed: bool) {
    let key = std::ptr::from_ref(term) as usize;
    SORT_TABLE_TLS.with(|m| {
        if let Some(rec) = m.borrow_mut().as_mut()
            && rec.live.contains(&key)
        {
            add_flags_to(
                &mut rec.tbl,
                key,
                fbit(is_prop, NODE_FLAG_MATCH_PROP) | fbit(is_borrowed, NODE_FLAG_BORROWED),
            );
            rec.tbl.match_data.insert(key, data_name.to_string());
        }
    });
}

fn type_has_sort_codomain(env: &Env, ty: &Term, depth: usize) -> Result<bool, KernelError> {
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    match whnf(env, ty, DEFAULT_FUEL)? {
        Term::Sort(_) => Ok(true),
        Term::Pi { ref body_ty, .. } => type_has_sort_codomain(env, body_ty, depth - 1),
        Term::BorrowTy(ref i) => type_has_sort_codomain(env, i, depth - 1),
        _ => Ok(false),
    }
}

fn is_erased_ty(env: &Env, ty: &Term, sort: Sort) -> Result<bool, KernelError> {
    if sort.is_prop() || matches!(whnf(env, ty, DEFAULT_FUEL)?, Term::Sort(_)) {
        return Ok(true);
    }
    Ok((sort.is_comp() || sort.is_borrow()) && type_has_sort_codomain(env, ty, 32)?)
}

fn classify_and_record_node(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    ty: &Term,
    mode: Usage,
) -> Result<(), KernelError> {
    let key = std::ptr::from_ref(term) as usize;
    let Some(mut rec) = SORT_TABLE_TLS.with(|m| {
        let mut b = m.borrow_mut();
        if b.as_ref().is_some_and(|r| r.live.contains(&key)) {
            b.take()
        } else {
            None
        }
    }) else {
        return Ok(());
    };
    let info_res = (|| -> Result<NodeSortInfo, KernelError> {
        match whnf(env, ty, DEFAULT_FUEL)? {
            Term::Sort(sort) => Ok(NodeSortInfo {
                sort,
                is_type: true,
                erased_value: true,
                mode,
                flags: 0,
            }),
            _ => {
                let sort = ensure_sort(env, ctx, ty)?;
                let erased_value = is_erased_ty(env, ty, sort)?;
                Ok(NodeSortInfo {
                    sort,
                    is_type: false,
                    erased_value,
                    mode,
                    flags: 0,
                })
            }
        }
    })();
    if let Ok(info) = info_res {
        rec.tbl
            .nodes
            .entry(key)
            .and_modify(|e| {
                *e = NodeSortInfo {
                    flags: e.flags,
                    ..info
                }
            })
            .or_insert(info);
    }
    SORT_TABLE_TLS.with(|m| *m.borrow_mut() = Some(rec));
    info_res.map(|_| ())
}

fn charge_infer_steps(delta: usize) -> Result<(), KernelError> {
    INFER_STEPS.with(|s| {
        let next = s.get().saturating_add(delta);
        if next > MAX_INFER_STEPS {
            return Err(KernelError::ReductionFuelExhausted);
        }
        s.set(next);
        Ok(())
    })
}

fn charge_infer_step() -> Result<(), KernelError> {
    charge_infer_steps(1)
}

struct DepthGuard;
impl DepthGuard {
    fn enter() -> Result<Self, KernelError> {
        let depth = INFER_DEPTH.with(|d| {
            let next = d.get() + 1;
            d.set(next);
            if next == 1 {
                INFER_STEPS.with(|s| s.set(0));
            }
            next
        });
        if depth > MAX_INFER_DEPTH {
            INFER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            return Err(KernelError::ReductionFuelExhausted);
        }
        Ok(DepthGuard)
    }
}
impl Drop for DepthGuard {
    fn drop(&mut self) {
        INFER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn check_erased_node_capture(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    ty: &Term,
    u: &UsageVec,
    label: &str,
) -> Result<(), KernelError> {
    if mode == Usage::Zero || !u.uses.iter().any(|&x| x != Usage::Zero) {
        return Ok(());
    }
    let s = match whnf(env, ty, DEFAULT_FUEL)? {
        Term::Sort(_) => Sort::TYPE0,
        _ => ensure_sort(env, ctx, ty)?,
    };
    forbid_prop_runtime_capture(env, ctx, mode, ty, s, u, label)
}

/// Core bidirectional/synthesis QTT judgment with stratified sorts:
/// `Γ ⊢ term : ty` consuming `UsageVec` when evaluated at ambient usage `mode`.
fn infer(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let res = infer_dispatch(env, ctx, term, mode)?;
    // `R2V-S1-01`: centrally reject runtime linear/unique/second-class captures on EVERY
    // erased (`Prop`/`Type u`/`... -> Type u`) node before `classify_and_record_node`.
    check_erased_node_capture(env, ctx, mode, &res.0, &res.1, "Erased")?;
    classify_and_record_node(env, ctx, term, &res.0, mode)?;
    Ok(res)
}

fn infer_dispatch(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    debug_assert!(mode != Usage::Many);
    let _guard = DepthGuard::enter()?;
    charge_infer_step()?;

    // Iterate nested `Term::Let` chains on the heap so long `:seq` blocks never blow the Rust stack.
    if matches!(term, Term::Let { .. }) {
        return infer_let_chain(env, ctx, term, mode);
    }

    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
        Term::Sort(s) => Ok((
            Term::Sort(
                s.sort_of_sort()
                    .ok_or(KernelError::ReductionFuelExhausted)?,
            ),
            z(),
        )),
        Term::UnitTy | Term::BoolTy | Term::IntTy(_) | Term::StrTy | Term::BytesTy => {
            Ok((Term::Sort(Sort::TYPE0), z()))
        }
        Term::UnitVal => Ok((Term::UnitTy, z())),
        Term::BoolVal(_) => Ok((Term::BoolTy, z())),
        Term::IntVal(k, _) => Ok((Term::IntTy(*k), z())),
        Term::StrVal(_) => Ok((Term::StrTy, z())),
        Term::BytesVal(_) => Ok((Term::BytesTy, z())),

        Term::Var(idx) => {
            let shift = idx.checked_add(1).ok_or(KernelError::UnboundVar(*idx))?;
            let pos = n.checked_sub(shift).ok_or(KernelError::UnboundVar(*idx))?;
            let sd = isize::try_from(shift).map_err(|_| KernelError::UnboundVar(*idx))?;
            let mut u = z();
            u.uses[pos] = mode;
            Ok((shift_bounded(&ctx[pos].ty, sd, 0)?, u))
        }

        Term::Global(name) => {
            let d = env
                .get(name)
                .ok_or_else(|| KernelError::UnknownGlobal(name.clone()))?;
            let mut fuel = DEFAULT_FUEL;
            Ok((clone_metered(&d.ty, &mut fuel)?, z()))
        }

        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s1)?;
            let s2 = with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, body_ty)?;
                ensure_no_borrow(s2, "Pi.return", body_ty)?;
                Ok(s2)
            })?;
            // `R17-S1-03`: forbid uninhabitable substructural `fn_mode` on `Prop`-codomain `Pi`
            // (makes `pi_sort` strictly sort-preserving under `SubTy`).
            if s2.is_prop() && fn_mode.is_substructural() {
                return Err(KernelError::SubstructuralRequiresLinearUsage(
                    body_ty.clone(),
                ));
            }
            let ps = ensure_pi_prop_mult(n, *mult, *fn_mode, s1, s2)?;
            Ok((Term::Sort(ps), z()))
        }

        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            let s1 = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s1)?;
            let exp = mode * *mult;
            let (body_ty, s2, mut body_u) = with_local(ctx, exp, (**param_ty).clone(), |ctx| {
                let (bt, bu) = infer(env, ctx, body, mode)?;
                let s2 = ensure_sort(env, ctx, &bt)?;
                ensure_no_borrow(s2, "Lam.return", &bt)?;
                Ok((bt, s2, bu))
            })?;
            let param_used = body_u.pop_last();
            check_mult_absurd(n, exp, param_used, body_u.absurd)?;
            body_u.absurd = false;
            // `R15-S1-02`: encode one-shot/unique closure capture discipline in `Pi.fn_mode`.
            let mut cap_mode = ResourceMode::UNRESTRICTED;
            if mode != Usage::Zero {
                for_used_ctx_entries(
                    env,
                    ctx,
                    |i| body_u.uses[i] != Usage::Zero,
                    |_, e, es| {
                        if !es.is_prop() && (e.mult == Usage::One || es.mode().is_substructural()) {
                            cap_mode = cap_mode.join(ResourceMode::LINEAR.join(es.mode()));
                        }
                        Ok(())
                    },
                )?;
            }
            ensure_pi_prop_mult(n, *mult, cap_mode, s1, s2)?;
            record_arg_flags(term, *mult == Usage::Zero, *mult == Usage::One, s1);
            let fn_ty = Term::pi_mode(*mult, cap_mode, (**param_ty).clone(), body_ty);
            Ok((fn_ty, body_u))
        }

        Term::App { fun, arg } => {
            let (fun_ty, fun_u) = infer(env, ctx, fun, mode)?;
            let w = whnf(env, &fun_ty, DEFAULT_FUEL)?;
            let Term::Pi {
                mult,
                fn_mode,
                param_ty,
                body_ty,
            } = &w
            else {
                return Err(KernelError::ExpectedPi(Box::new(w)));
            };
            let s_param = ensure_sort(env, ctx, param_ty)?;
            ensure_binding_mult(*mult, param_ty, s_param)?;
            // `R17-S1-02`: defense-in-depth against unchecked `Prop`-sorted `Pi(One, non-Prop, Prop)` globals.
            if *mult == Usage::One && !s_param.is_prop() {
                let s_body = with_local(ctx, *mult, (**param_ty).clone(), |ctx| {
                    ensure_sort(env, ctx, body_ty)
                })?;
                ensure_pi_prop_mult(n, *mult, *fn_mode, s_param, s_body)?;
            }
            let arg_u = check_expr_cbv(env, ctx, arg, param_ty, mode, *mult, "App.Prop")?;
            record_arg_flags(term, *mult == Usage::Zero, *mult == Usage::One, s_param);
            Ok((subst_top_bounded(body_ty, arg)?, fun_u.add(&arg_u)))
        }

        Term::Let { .. } => unreachable!("handled iteratively above"),

        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let s1 = ensure_sort(env, ctx, fst_ty)?;
            ensure_binding_mult(*fst_mult, fst_ty, s1)?;
            if *fst_mult != Usage::Zero {
                ensure_first_order(s1, "Sigma.fst", fst_ty)?;
            } else {
                ensure_no_borrow(s1, "Sigma.fst", fst_ty)?;
            }
            let s2 = with_local(ctx, *fst_mult, (**fst_ty).clone(), |ctx| {
                let s2 = ensure_sort(env, ctx, snd_ty)?;
                ensure_first_order(s2, "Sigma.snd", snd_ty)?;
                Ok(s2)
            })?;
            Ok((Term::Sort(sigma_sort(*fst_mult, s1, s2)), z()))
        }

        Term::Eq { ty, lhs, rhs } => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "Eq.ty", ty)?;
            check_expr(env, ctx, lhs, ty, Usage::Zero)?;
            check_expr(env, ctx, rhs, ty, Usage::Zero)?;
            Ok((Term::Sort(Sort::Prop), z()))
        }

        Term::Refl { ty, val } => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "Refl.ty", ty)?;
            check_expr(env, ctx, val, ty, Usage::Zero)?;
            Ok((
                Term::eq((**ty).clone(), (**val).clone(), (**val).clone()),
                z(),
            ))
        }

        Term::BorrowTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            Ok((Term::Sort(Sort::Borrow(s.level())), z()))
        }

        Term::ArrayTy { len, elem_ty } => {
            let _ = check_expr(env, ctx, len, &Term::u64_ty(), Usage::Zero)?;
            let s = ensure_sort(env, ctx, elem_ty)?;
            ensure_first_order(s, "ArrayTy.elem", elem_ty)?;
            Ok((Term::Sort(s), z()))
        }
        Term::LazyTy(inner) => {
            let s = ensure_sort(env, ctx, inner)?;
            ensure_first_order(s, "LazyTy", inner)?;
            Ok((Term::Sort(s), z()))
        }
        Term::Force(expr) => {
            let (ty, u) = infer(env, ctx, expr, mode)?;
            let w = whnf(env, &ty, DEFAULT_FUEL)?;
            match &w {
                Term::LazyTy(inner) => Ok(((**inner).clone(), u)),
                _ => Err(KernelError::ExpectedLazy(Box::new(w))),
            }
        }
        Term::IsFlat(ty) => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "IsFlat", ty)?;
            Ok((Term::Sort(Sort::Prop), z()))
        }
        Term::FlatProof(ty) => {
            let s = ensure_sort(env, ctx, ty)?;
            ensure_no_borrow(s, "FlatProof", ty)?;
            let mut flat_fuel = DEFAULT_FUEL;
            if !is_flat_in_ctx(env, ty, 32, &mut flat_fuel, &mut BTreeMap::new()) {
                return Err(KernelError::NotFlatType(ty.clone()));
            }
            Ok((Term::is_flat((**ty).clone()), z()))
        }

        Term::DataTy { .. }
        | Term::Ctor { .. }
        | Term::Match { .. }
        | Term::Rec { .. }
        | Term::Borrow { .. }
        | Term::TryAlt { .. } => infer_data_and_effects(env, ctx, term, mode),

        Term::Pair { .. }
        | Term::LetPair { .. }
        | Term::If { .. }
        | Term::PrimOp { .. }
        | Term::LazyVal(_) => infer_complex(env, ctx, term, mode),
    }
}

#[inline(never)]
fn infer_let_chain(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let base_n = ctx.len();
    let mut frames: Vec<(usize, Usage, &Term, &Term)> = Vec::new();
    let mut acc_u = UsageVec::zeros(base_n);
    let mut cur = term;
    let res = (|| -> Result<(Term, UsageVec), KernelError> {
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            charge_infer_steps((ctx.len() / 128).max(1))?;
            let s = ensure_sort(env, ctx, ty)?;
            ensure_binding_mult(*mult, ty, s)?;
            let bind_mode = mode * *mult;
            let val_u = check_expr_cbv(env, ctx, val, ty, mode, *mult, "Let.Prop")?;
            record_arg_flags(cur, *mult == Usage::Zero, bind_mode == Usage::One, s);
            for (a, v) in acc_u.uses.iter_mut().zip(val_u.uses.iter()) {
                *a = *a + *v;
            }
            acc_u.absurd |= val_u.absurd;
            frames.push((ctx.len(), bind_mode, val, cur));
            acc_u.uses.push(Usage::Zero);
            ctx.push(LocalEntry {
                mult: bind_mode,
                ty: (**ty).clone(),
            });
            cur = body;
        }
        let (mut body_ty, body_u) = infer(env, ctx, cur, mode)?;
        for (a, b) in acc_u.uses.iter_mut().zip(body_u.uses.iter()) {
            *a = *a + *b;
        }
        acc_u.absurd |= body_u.absurd;
        let mut body_ty_closed = is_base_closed(&body_ty);
        while let Some((n_idx, bind_mode, val, let_node)) = frames.pop() {
            ctx.pop();
            check_mult_absurd(n_idx, bind_mode, acc_u.pop_last(), acc_u.absurd)?;
            if !body_ty_closed {
                let (next_ty, closed) = subst_top_bounded_with_fuel(&body_ty, val, 0, None)?;
                body_ty = next_ty;
                body_ty_closed = closed || is_base_closed(&body_ty);
            }
            check_erased_node_capture(env, ctx, mode, &body_ty, &acc_u, "Erased.Let")?;
            classify_and_record_node(env, ctx, let_node, &body_ty, mode)?;
        }
        Ok((body_ty, acc_u))
    })();
    ctx.truncate(base_n);
    res
}

#[inline(never)]
fn infer_complex(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => {
            let _ = ensure_sort(env, ctx, sigma_ty)?;
            let (sig_mult, fst_ty, snd_ty) = expect_sigma(env, sigma_ty)?;
            if *fst_mult != sig_mult {
                return Err(KernelError::PairMultiplicityMismatch(sig_mult, *fst_mult));
            }
            let s1 = ensure_sort(env, ctx, &fst_ty)?;
            ensure_binding_mult(sig_mult, &fst_ty, s1)?;
            if sig_mult != Usage::Zero {
                ensure_first_order(s1, "Pair.fst", &fst_ty)?;
            } else {
                ensure_no_borrow(s1, "Pair.fst", &fst_ty)?;
            }
            let u1 = check_expr_cbv(env, ctx, fst, &fst_ty, mode, *fst_mult, "Pair.fst")?;
            let exp_snd = subst_top_bounded(&snd_ty, fst)?;
            let s2 = ensure_sort(env, ctx, &exp_snd)?;
            ensure_first_order(s2, "Pair.snd", &exp_snd)?;
            let sm = sigma_snd_usage(env, ctx, Usage::One, *fst_mult, &exp_snd, s2)?;
            let u2 = check_expr_cbv(env, ctx, snd, &exp_snd, mode, sm, "Pair.snd")?;
            record_flags(
                term,
                fbit(*fst_mult == Usage::Zero, NODE_FLAG_LP_FST_ZERO)
                    | fbit(s2.is_prop(), NODE_FLAG_LP_SND_PROP),
            );
            Ok(((**sigma_ty).clone(), u1.add(&u2)))
        }

        Term::LetPair { pair, body } => {
            let (pair_ty, pair_u) = infer(env, ctx, pair, mode)?;
            let pair_s = ensure_sort(env, ctx, &pair_ty)?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &pair_ty)?;
            let s1 = ensure_sort(env, ctx, &fst_ty)?;
            ensure_binding_mult(fst_mult, &fst_ty, s1)?;
            let fst_use = mode * fst_mult;
            let (body_ty, mut body_u, snd_use, snd_is_prop) =
                with_local(ctx, fst_use, *fst_ty, |ctx| {
                    let s2 = ensure_sort(env, ctx, &snd_ty)?;
                    let su = sigma_snd_usage(env, ctx, mode, fst_mult, &snd_ty, s2)?;
                    with_local(ctx, su, *snd_ty, |ctx| infer(env, ctx, body, mode))
                        .map(|(bt, bu)| (bt, bu, su, s2.is_prop()))
                })?;
            check_mult_absurd(n + 1, snd_use, body_u.pop_last(), body_u.absurd)?;
            check_mult_absurd(n, fst_use, body_u.pop_last(), body_u.absurd)?;
            let res_ty = pop_type(&body_ty, 2)?;
            // Forbid eliminating a `Prop`-sorted `Sigma` into non-`Prop` (`R14-S1-02`).
            if pair_s.is_prop() && !ensure_sort(env, ctx, &res_ty)?.is_prop() {
                return Err(KernelError::TypeMismatch {
                    expected: Box::new(Term::prop()),
                    found: Box::new(res_ty),
                });
            }
            record_flags(
                term,
                fbit(fst_mult == Usage::Zero, NODE_FLAG_LP_FST_ZERO)
                    | fbit(snd_is_prop, NODE_FLAG_LP_SND_PROP)
                    | fbit(
                        !s1.is_borrow() && (fst_use == Usage::One || s1.mode().is_substructural()),
                        NODE_FLAG_ARG_LINEAR,
                    )
                    | fbit(snd_use == Usage::One, NODE_FLAG_BORROW_OBS_LIN),
            );
            Ok((res_ty, pair_u.add(&body_u)))
        }

        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let cond_u = check_expr(env, ctx, cond, &Term::BoolTy, mode)?;
            let (then_ty, then_u) = infer(env, ctx, then_br, mode)?;
            let (else_ty, else_u) = infer(env, ctx, else_br, mode)?;
            let mut fuel = DEFAULT_FUEL;
            let res_ty = join_types(env, ctx, &then_ty, &else_ty, &mut fuel, MAX_WHNF_DEPTH)?;
            let joined = join_branch_usages(ctx, &then_u, &else_u)?;
            Ok((res_ty, cond_u.add(&joined)))
        }

        Term::PrimOp {
            op: PrimOp::IntExact(k, aop),
            args,
        } => {
            check_arity(format!("PrimOp::IntExact({k}, {aop:?})"), 3, args.len())?;
            let u0 = check_expr(env, ctx, &args[0], &Term::IntTy(*k), mode)?;
            let u1 = check_expr(env, ctx, &args[1], &Term::IntTy(*k), mode)?;
            let ok = Term::prim(
                PrimOp::IntArithOk(*k, *aop),
                vec![args[0].clone(), args[1].clone()],
            );
            let _ = check_expr(
                env,
                ctx,
                &args[2],
                &Term::eq(Term::BoolTy, ok, Term::BoolVal(true)),
                Usage::Zero,
            )?;
            Ok((Term::IntTy(*k), u0.add(&u1)))
        }

        Term::PrimOp { op, args } => {
            let (arg_tys, ret_ty) = op.signature();
            check_arity(format!("PrimOp::{op:?}"), arg_tys.len(), args.len())?;
            let total_u = args.iter().zip(&arg_tys).try_fold(z(), |acc, (a, ty)| {
                Ok(acc.add(&check_expr(env, ctx, a, ty, mode)?))
            })?;
            Ok((ret_ty, total_u))
        }

        Term::LazyVal(expr) => {
            let (ty, mut u) = infer(env, ctx, expr, mode)?;
            let s = ensure_sort(env, ctx, &ty)?;
            ensure_first_order(s, "LazyVal", &ty)?;
            check_captured_ctx_entries(env, ctx, &u, false, "LazyVal.capture")?;
            u.absurd = false;
            Ok((Term::lazy_ty(ty), u))
        }

        _ => unreachable!(),
    }
}

#[inline(never)]
fn infer_data_and_effects(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    term: &Term,
    mode: Usage,
) -> Result<(Term, UsageVec), KernelError> {
    let n = ctx.len();
    let z = || UsageVec::zeros(n);
    match term {
        Term::DataTy { name, args } => {
            let decl = ind(env, name)?;
            check_arity(
                format!("DataTy::{name}"),
                decl.params.len() + decl.indices.len(),
                args.len(),
            )?;
            let mut fuel = DEFAULT_FUEL;
            for (i, (arg, (_, pty))) in args
                .iter()
                .zip(decl.params.iter().chain(decl.indices.iter()))
                .enumerate()
            {
                let exp_pty = subst_params_bounded(pty, &args[..i], &mut fuel)?;
                let _ = check_expr(env, ctx, arg, &exp_pty, Usage::Zero)?;
            }
            let s = if decl.is_prop {
                Sort::Prop
            } else {
                Sort::Val(decl.level, decl.mode)
            };
            Ok((Term::Sort(s), z()))
        }

        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            let decl = ind(env, data_name)?;
            let ctor = ctor(decl, *ctor_idx)?;
            let lbl = format!("Ctor::{data_name}::{}", ctor.name);
            check_arity(&lbl, decl.params.len(), type_args.len())?;
            check_arity(&lbl, ctor.fields.len(), fields.len())?;
            let mut fuel = DEFAULT_FUEL;
            for (i, (arg, (_, pty))) in type_args.iter().zip(decl.params.iter()).enumerate() {
                let exp_pty = subst_params_bounded(pty, &type_args[..i], &mut fuel)?;
                let _ = check_expr(env, ctx, arg, &exp_pty, Usage::Zero)?;
            }
            let mut total_u = z();
            let mut env_vals = Vec::with_capacity(type_args.len() + fields.len());
            env_vals.extend_from_slice(type_args);
            for (fv, (fm, ft)) in fields.iter().zip(&ctor.fields) {
                let exp = subst_params_bounded(ft, &env_vals, &mut fuel)?;
                let fu = check_expr_cbv(env, ctx, fv, &exp, mode, *fm, "Ctor.Prop")?;
                total_u = total_u.add(&fu);
                env_vals.push(fv.clone());
            }
            let mut all_args = Vec::with_capacity(type_args.len() + ctor.ret_indices.len());
            all_args.extend_from_slice(type_args);
            for ridx in &ctor.ret_indices {
                all_args.push(subst_params_bounded(ridx, &env_vals, &mut fuel)?);
            }
            let res_ty = Term::DataTy {
                name: data_name.clone(),
                args: all_args,
            };
            let _ = ensure_sort(env, ctx, &res_ty)?;
            Ok((res_ty, total_u))
        }

        Term::Match {
            scrutinee,
            motive_arity,
            ret_ty,
            arms,
        } => {
            // Allow matching on `Usage::Zero` `Prop`-sorted inductives (e.g. `~acc : Acc`, `~e : Empty`).
            let (scrut_ty, mut scrut_u) = match infer(env, ctx, scrutinee, mode) {
                Ok(pair) => pair,
                Err(
                    orig_err @ KernelError::MultiplicityViolation {
                        declared: Usage::Zero,
                        ..
                    },
                ) if mode != Usage::Zero => {
                    let (zt, _) = infer(env, ctx, scrutinee, Usage::Zero)?;
                    let (_, inner_z) = unwrap_borrow(env, &zt)?;
                    if let Term::DataTy { name, .. } = &inner_z
                        && env.get_inductive(name).is_some_and(|d| d.is_prop)
                    {
                        (zt, z())
                    } else {
                        return Err(orig_err);
                    }
                }
                Err(e) => return Err(e),
            };
            let (is_borrowed, inner) = unwrap_borrow(env, &scrut_ty)?;
            let Term::DataTy {
                name: data_name,
                args: all_args,
            } = &inner
            else {
                return Err(KernelError::ExpectedInductive(Box::new(inner)));
            };
            let decl = ind(env, data_name)?;
            let p = decl.params.len();
            let q = decl.indices.len();
            check_arity(format!("DataTy::{data_name}"), p + q, all_args.len())?;
            if decl.is_prop {
                // `R1H-HB-09`: reject runtime capture/duplication in erased `Prop` scrutinees.
                forbid_prop_runtime_capture(
                    env,
                    ctx,
                    mode,
                    &scrut_ty,
                    Sort::Prop,
                    &scrut_u,
                    "Match.Prop",
                )?;
                // `Prop`-sorted scrutinees are completely erased at runtime (`Usage::Zero`).
                scrut_u = z();
            }
            let (type_args, scrut_indices) = all_args.split_at(p);
            if *motive_arity != 0 && *motive_arity != q + 1 {
                return Err(KernelError::ArityMismatch(
                    format!("Match::{data_name}::motive"),
                    q + 1,
                    *motive_arity,
                ));
            }
            let mut fuel = DEFAULT_FUEL;
            let (motive_s, result_ty) = if *motive_arity == 0 {
                (ensure_sort(env, ctx, ret_ty)?, (**ret_ty).clone())
            } else {
                if is_borrowed && mentions_var(0, ret_ty) {
                    return Err(KernelError::SecondClassBorrowEscaped(
                        "Match.motive".into(),
                        ret_ty.clone(),
                    ));
                }
                let ms = with_ctx_rollback(ctx, |ctx| {
                    push_motive_binders(ctx, decl, type_args, is_borrowed, &mut fuel)?;
                    ensure_sort(env, ctx, ret_ty)
                })?;
                let mut mvals = Vec::with_capacity(q + 1);
                mvals.extend_from_slice(scrut_indices);
                mvals.push((**scrutinee).clone());
                let res = subst_params_bounded(ret_ty, &mvals, &mut fuel)?;
                let _ = ensure_sort(env, ctx, &res)?;
                (ms, res)
            };
            if decl.is_prop && !motive_s.is_prop() && !decl.allows_large_elim {
                return Err(KernelError::TypeMismatch {
                    expected: Box::new(Term::prop()),
                    found: Box::new(result_ty),
                });
            }
            let arm_field_mode = if decl.is_prop && !motive_s.is_prop() {
                Usage::Zero
            } else {
                mode
            };
            let mut covered = vec![false; decl.ctors.len()];
            let mut joined_arms: Option<UsageVec> = None;

            for arm in arms {
                let ctor = ctor(decl, arm.ctor_idx)?;
                if covered[arm.ctor_idx] {
                    return Err(KernelError::UnknownCtor(data_name.clone(), arm.ctor_idx));
                }
                check_arity(
                    format!("Match::{data_name}::{}", ctor.name),
                    ctor.fields.len(),
                    arm.field_count,
                )?;
                covered[arm.ctor_idx] = true;
                let (field_uses, mut arm_u) = with_ctx_rollback(ctx, |ctx| {
                    let field_uses = push_match_arm_fields(
                        env,
                        ctx,
                        ctor,
                        type_args,
                        is_borrowed,
                        arm_field_mode,
                    )?;
                    let (arm_ty, arm_u) = infer(env, ctx, &arm.body, mode)?;
                    let fk =
                        isize::try_from(arm.field_count).map_err(|_| KernelError::UnboundVar(0))?;
                    let exp_arm_ty = if *motive_arity == 0 {
                        shift_bounded(ret_ty, fk, 0)?
                    } else {
                        let mut afuel = DEFAULT_FUEL;
                        let mut mvals = Vec::with_capacity(q + 1);
                        for ridx in &ctor.ret_indices {
                            mvals.push(subst_params_under_binders(
                                ridx,
                                type_args,
                                arm.field_count,
                                &mut afuel,
                            )?);
                        }
                        let targs_k = type_args
                            .iter()
                            .map(|a| shift_bounded(a, fk, 0))
                            .collect::<Result<Vec<_>, _>>()?;
                        mvals.push(Term::Ctor {
                            data_name: data_name.clone(),
                            ctor_idx: arm.ctor_idx,
                            type_args: targs_k,
                            fields: (0..arm.field_count).rev().map(Term::Var).collect(),
                        });
                        let ret_shifted = shift_bounded(ret_ty, fk, q + 1)?;
                        let exp = subst_params_bounded(&ret_shifted, &mvals, &mut afuel)?;
                        if is_borrowed {
                            ensure_sort(env, ctx, &exp)?;
                        }
                        exp
                    };
                    expect_sub(env, ctx, &arm_ty, &exp_arm_ty)?;
                    Ok((field_uses, arm_u))
                })?;
                for &exp in field_uses.iter().rev() {
                    check_mult_absurd(n, exp, arm_u.pop_last(), arm_u.absurd)?;
                }
                joined_arms = Some(match joined_arms {
                    None => arm_u,
                    Some(prev) => join_branch_usages(ctx, &prev, &arm_u)?,
                });
            }
            for (ci, is_cov) in covered.iter().enumerate() {
                if *is_cov {
                    continue;
                }
                let mut refuted = false;
                if q > 0 {
                    let c = &decl.ctors[ci];
                    let k = c.fields.len();
                    let fk = isize::try_from(k).map_err(|_| KernelError::UnboundVar(0))?;
                    for (s_idx, c_ridx) in scrut_indices.iter().zip(&c.ret_indices) {
                        let s_sh = shift_bounded(s_idx, fk, 0)?;
                        let c_inst = subst_params_under_binders(c_ridx, type_args, k, &mut fuel)?;
                        if indices_disjoint(env, &s_sh, &c_inst, k, &mut fuel, MAX_WHNF_DEPTH)? {
                            refuted = true;
                            break;
                        }
                    }
                }
                if !refuted {
                    return Err(KernelError::NonExhaustiveMatch(data_name.clone(), ci));
                }
            }
            let arms_u = match joined_arms {
                Some(u) => u,
                None if mode == Usage::Zero => z(),
                // Provably unreachable 0-arm match (e.g. `Empty` / refuted GADT): polymorphic
                // absurd usage (`R1V-S1-04`) joins cleanly with live sibling branches and
                // supports linear scrutinees without fabricating duplicate `One` uses.
                None => UsageVec::absurd_zeros(n),
            };
            record_match(term, data_name, decl.is_prop, is_borrowed);
            Ok((result_ty, scrut_u.add(&arms_u)))
        }

        Term::Rec {
            mult,
            index_params,
            arg_ty,
            ret_ty,
            body,
        } => {
            let q = index_params.len();
            let fn_ty = build_rec_fn_ty(index_params, *mult, arg_ty, ret_ty);
            let _ = ensure_sort(env, ctx, &fn_ty)?;
            let (rec_ind_name, arg_s) = with_ctx_rollback(ctx, |ctx| {
                for (im, ity) in index_params {
                    ctx.push(LocalEntry {
                        mult: *im,
                        ty: ity.clone(),
                    });
                }
                let a_s = ensure_sort(env, ctx, arg_ty)?;
                let arg_whnf = whnf(env, arg_ty, DEFAULT_FUEL)?;
                let Term::DataTy { ref name, .. } = arg_whnf else {
                    return Err(KernelError::ExpectedInductive(Box::new(arg_whnf)));
                };
                Ok((name.clone(), a_s))
            })?;
            let mut body_u =
                with_rec_locals(ctx, index_params, *mult, mode, arg_ty, ret_ty, |ctx| {
                    let (body_ty, mut body_u) = infer(env, ctx, body, mode)?;
                    check_mult_absurd(n + 1 + q, mode * *mult, body_u.pop_last(), body_u.absurd)?;
                    for (j, (im, _)) in index_params.iter().enumerate().rev() {
                        check_mult_absurd(n + 1 + j, mode * *im, body_u.pop_last(), body_u.absurd)?;
                    }
                    let _ = body_u.pop_last();
                    expect_sub(env, ctx, &body_ty, &shift_bounded(ret_ty, 1, q + 1)?)?;
                    Ok(body_u)
                })?;
            body_u.absurd = false;
            RecGuard {
                env,
                ind_name: &rec_ind_name,
                index_arity: q,
            }
            .check(body, q + 1, 0, &BTreeSet::new(), MAX_WHNF_DEPTH)?;
            for (i, e) in ctx.iter().enumerate() {
                if body_u.uses[i] != Usage::Zero {
                    check_mult(i, e.mult, Usage::Many)?;
                }
            }
            record_arg_flags(term, *mult == Usage::Zero, *mult == Usage::One, arg_s);
            Ok((fn_ty, body_u))
        }

        Term::Borrow { target, obs, cont } => {
            let (target_ty, target_u) = infer(env, ctx, target, mode)?;
            let target_s = ensure_sort(env, ctx, &target_ty)?;
            let borrow_ty = borrow_wrap(whnf(env, &target_ty, DEFAULT_FUEL)?);
            let (obs_ty, mut obs_u) = with_local(ctx, mode * Usage::Many, borrow_ty, |ctx| {
                infer(env, ctx, obs, mode)
            })?;
            let _ = obs_u.pop_last();
            if mentions_var(0, &obs_ty) {
                return Err(KernelError::SecondClassBorrowEscaped(
                    "Borrow.obs".into(),
                    obs_ty.into(),
                ));
            }
            let obs_ty_outer = shift_bounded(&obs_ty, -1, 0)?;
            let obs_s = ensure_sort(env, ctx, &obs_ty_outer)?;
            ensure_first_order(obs_s, "Borrow.obs", &obs_ty_outer)?;
            let target_use = if copy_status(env, ctx, &target_ty, target_s)?.is_copyable() {
                mode * Usage::Many
            } else {
                mode
            };
            let res_use = if obs_s.is_prop() {
                Usage::Zero
            } else if copy_status(env, ctx, &obs_ty_outer, obs_s)?.is_copyable() {
                mode * Usage::Many
            } else {
                mode
            };
            record_flags(
                term,
                fbit(target_use == Usage::One, NODE_FLAG_BORROW_TGT_LIN)
                    | fbit(res_use == Usage::One, NODE_FLAG_BORROW_OBS_LIN)
                    | fbit(obs_s.is_prop(), NODE_FLAG_LP_SND_PROP),
            );
            let (cont_ty, mut cont_u) = with_two_locals(
                ctx,
                (target_use, target_ty),
                (res_use, shift_bounded(&obs_ty_outer, 1, 0)?),
                |ctx| infer(env, ctx, cont, mode),
            )?;
            check_mult_absurd(n + 1, res_use, cont_u.pop_last(), cont_u.absurd)?;
            check_mult_absurd(n, target_use, cont_u.pop_last(), cont_u.absurd)?;
            Ok((pop_type(&cont_ty, 2)?, target_u.add(&obs_u).add(&cont_u)))
        }

        Term::TryAlt { primary, fallback } => {
            let (t1, u1) = infer(env, ctx, primary, mode)?;
            let (fst_mult, fst_ty, snd_ty) = expect_sigma(env, &t1)?;
            if fst_mult != Usage::Many {
                return Err(KernelError::ExpectedSigma(Box::new(t1)));
            }
            expect_eq(env, ctx, &fst_ty, &Term::BoolTy)?;
            if mode != Usage::Zero {
                let fail_snd = subst_top_bounded(&snd_ty, &Term::BoolVal(false))?;
                let fail_s = ensure_sort(env, ctx, &fail_snd)?;
                if !fail_s.is_prop() && !copy_status(env, ctx, &fail_snd, fail_s)?.is_copyable() {
                    return Err(KernelError::SubstructuralRequiresLinearUsage(
                        fail_snd.into(),
                    ));
                }
            }
            let u2 = check_expr(env, ctx, fallback, &t1, mode)?;
            for_used_ctx_entries(
                env,
                ctx,
                |i| u1.uses[i] != Usage::Zero || u2.uses[i] != Usage::Zero,
                |i, e, es| {
                    if es.mode().is_unique() || (e.mult == Usage::One && es.is_comp()) {
                        Err(KernelError::UniqueCapturedInSpeculation(i))
                    } else {
                        Ok(())
                    }
                },
            )?;
            Ok((t1, join_branch_usages(ctx, &u1, &u2)?))
        }

        _ => unreachable!(),
    }
}

fn sigma_snd_usage(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mode: Usage,
    fst_mult: Usage,
    snd_ty: &Term,
    s2: Sort,
) -> Result<Usage, KernelError> {
    if s2.is_prop() {
        Ok(Usage::Zero)
    } else if fst_mult == Usage::Many && copy_status(env, ctx, snd_ty, s2)?.is_copyable() {
        Ok(mode * Usage::Many)
    } else {
        Ok(mode)
    }
}

fn join_branch_usages(
    ctx: &[LocalEntry],
    u1: &UsageVec,
    u2: &UsageVec,
) -> Result<UsageVec, KernelError> {
    let uses = match (u1.absurd, u2.absurd) {
        (true, true) => u1
            .uses
            .iter()
            .zip(&u2.uses)
            .map(|(&a, &b)| a.max(b))
            .collect(),
        (a1, a2) => {
            let mismatch = || KernelError::BranchMultiplicityMismatch {
                then_usage: u1.uses.clone(),
                else_usage: u2.uses.clone(),
            };
            ctx.iter()
                .enumerate()
                .map(|(i, e)| {
                    let (a, b) = (u1.uses[i], u2.uses[i]);
                    if !a1 && !a2 {
                        if e.mult == Usage::One && a != b {
                            return Err(mismatch());
                        }
                    } else {
                        let (ua, ul) = if a1 { (a, b) } else { (b, a) };
                        if e.mult == Usage::Zero && ua != Usage::Zero {
                            check_mult(i, Usage::Zero, ua)?;
                        } else if e.mult == Usage::One && ua == Usage::Many {
                            check_mult(i, Usage::One, Usage::Many)?;
                        } else if e.mult == Usage::One && ul == Usage::Zero && ua != Usage::Zero {
                            return Err(mismatch());
                        }
                    }
                    Ok(a.max(b))
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok(UsageVec {
        uses,
        absurd: u1.absurd && u2.absurd,
    })
}

fn charge_fuel_and_step(fuel: &mut usize, cost: usize) -> Result<(), KernelError> {
    if cost > 0 {
        *fuel = fuel
            .checked_sub(cost)
            .ok_or(KernelError::ReductionFuelExhausted)?;
        charge_infer_steps(cost)?;
    }
    Ok(())
}

fn charge_term_work(t: &Term, fuel: &mut usize) -> Result<(), KernelError> {
    let mut stack = vec![t];
    let (mut nodes, mut bytes) = (0usize, 0usize);
    while let Some(cur) = stack.pop() {
        nodes += 1;
        match cur {
            Term::StrVal(s) => bytes = bytes.saturating_add(s.len()),
            Term::BytesVal(b) => bytes = bytes.saturating_add(b.len()),
            _ => {
                let _ = cur.try_visit_children(&mut |_, c| {
                    stack.push(c);
                    Ok::<(), ()>(())
                });
            }
        }
        if nodes >= 16 || bytes >= 64 {
            let cost = nodes / 16 + bytes / 64;
            nodes %= 16;
            bytes %= 64;
            charge_fuel_and_step(fuel, cost)?;
        }
    }
    Ok(())
}

fn term_eq_metered(a: &Term, b: &Term, fuel: &mut usize) -> Result<bool, KernelError> {
    if core::ptr::eq(a, b) {
        return Ok(true);
    }
    let mut stack = vec![(a, b)];
    let (mut nodes, mut ca, mut cb) = (0usize, Vec::new(), Vec::new());
    while let Some((x, y)) = stack.pop() {
        if core::ptr::eq(x, y) {
            continue;
        }
        nodes += 1;
        if nodes.is_multiple_of(16) {
            charge_fuel_and_step(fuel, 1)?;
        }
        match (x, y) {
            (Term::StrVal(s1), Term::StrVal(s2)) => {
                if s1.len() == s2.len() {
                    charge_fuel_and_step(fuel, s1.len() / 64)?;
                }
                if s1 != s2 {
                    return Ok(false);
                }
            }
            (Term::BytesVal(b1), Term::BytesVal(b2)) => {
                if b1.len() == b2.len() {
                    charge_fuel_and_step(fuel, b1.len() / 64)?;
                }
                if b1 != b2 {
                    return Ok(false);
                }
            }
            _ => {
                if !x.same_shallow(y) {
                    return Ok(false);
                }
                if !x.is_leaf() {
                    push_children(x, &mut ca);
                    push_children(y, &mut cb);
                    while let (Some(c1), Some(c2)) = (ca.pop(), cb.pop()) {
                        stack.push((c1, c2));
                    }
                }
            }
        }
    }
    Ok(true)
}

fn cow_into_owned_metered(c: Cow<'_, Term>, fuel: &mut usize) -> Result<Term, KernelError> {
    match c {
        Cow::Owned(t) => Ok(t),
        Cow::Borrowed(t) => {
            charge_term_work(t, fuel)?;
            Ok(t.clone())
        }
    }
}

fn clone_metered(t: &Term, fuel: &mut usize) -> Result<Term, KernelError> {
    charge_term_work(t, fuel)?;
    Ok(t.clone())
}

/// Fuel-bounded weak head normal form reduction (never unfolds opaque globals;
/// shares a single mutable fuel budget across all sub-branches, `R3-S1-05`, and
/// charges `INFER_STEPS` so repeated `whnf` calls cannot churn memory, `R7-S1-08`, `R9-S1-04`).
pub fn whnf(env: &Env, term: &Term, mut fuel: usize) -> Result<Term, KernelError> {
    let _guard = DepthGuard::enter()?;
    let res = whnf_cow(env, term, &mut fuel, MAX_WHNF_DEPTH)?;
    cow_into_owned_metered(res, &mut fuel)
}

#[inline(never)]
fn whnf_primop(
    env: &Env,
    op: PrimOp,
    args: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<Term, KernelError> {
    let mut red = Vec::with_capacity(args.len());
    for (i, a) in args.iter().enumerate() {
        if matches!(op, PrimOp::IntExact(_, _)) && i == 2 {
            red.push(clone_metered(a, fuel)?);
        } else {
            let wa = whnf_cow(env, a, fuel, depth - 1)?;
            red.push(cow_into_owned_metered(wa, fuel)?);
        }
    }
    let out_b = if op.is_fixed_work() {
        0
    } else {
        match (op, red.as_slice()) {
            (PrimOp::StrConcat, [Term::StrVal(x), Term::StrVal(y)]) => {
                x.len().saturating_add(y.len())
            }
            (PrimOp::BytesConcat, [Term::BytesVal(x), Term::BytesVal(y)]) => {
                x.len().saturating_add(y.len())
            }
            (PrimOp::BytesPushLe(k), [Term::BytesVal(b), _]) => {
                b.len().saturating_add(k.byte_len())
            }
            (
                PrimOp::BytesSlice,
                [
                    Term::BytesVal(b),
                    Term::IntVal(IntKind::U64, s),
                    Term::IntVal(IntKind::U64, l),
                ],
            ) => {
                let st = usize::try_from(*s).unwrap_or(b.len()).min(b.len());
                usize::try_from(*l)
                    .unwrap_or(b.len())
                    .min(b.len().saturating_sub(st))
            }
            (PrimOp::BytesEq, [Term::BytesVal(x), Term::BytesVal(y)]) if x.len() == y.len() => {
                x.len()
            }
            _ => 0,
        }
    };
    if out_b > MAX_WHNF_CONCAT_BYTES {
        return Err(KernelError::ReductionFuelExhausted);
    }
    charge_fuel_and_step(fuel, out_b / 64)?;
    Ok(op.eval_const(&red).unwrap_or_else(|| Term::prim(op, red)))
}

enum WhnfStep {
    Continue(Term),
    Done(Term),
}

#[inline(never)]
fn whnf_app(
    env: &Env,
    fun: &Term,
    arg: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    let wf = whnf_cow(env, fun, fuel, depth - 1)?;
    match &*wf {
        Term::Lam { body, .. } => Ok(WhnfStep::Continue(
            subst_top_bounded_with_fuel(body, arg, 0, Some(fuel))?.0,
        )),
        Term::Rec {
            index_params, body, ..
        } if index_params.is_empty() => {
            let wa = whnf_cow(env, arg, fuel, depth - 1)?;
            if matches!(&*wa, Term::Ctor { .. }) {
                let r_clone = clone_metered(&wf, fuel)?;
                let a_own = cow_into_owned_metered(wa, fuel)?;
                Ok(WhnfStep::Continue(subst_params_bounded(
                    body,
                    &[r_clone, a_own],
                    fuel,
                )?))
            } else {
                Ok(WhnfStep::Done(Term::app(
                    cow_into_owned_metered(wf, fuel)?,
                    cow_into_owned_metered(wa, fuel)?,
                )))
            }
        }
        _ => {
            // Indexed `Term::Rec` saturated spine `App(...App(Rec, i_0)..., i_{q-1}, Ctor(...))`:
            let (head, prev_args) = peel_app_spine(&wf);
            if let Term::Rec {
                index_params, body, ..
            } = head
                && !index_params.is_empty()
                && prev_args.len() == index_params.len()
            {
                let wa = whnf_cow(env, arg, fuel, depth - 1)?;
                if matches!(&*wa, Term::Ctor { .. }) {
                    let mut vals = Vec::with_capacity(index_params.len() + 2);
                    vals.push(clone_metered(head, fuel)?);
                    for a in prev_args {
                        vals.push(clone_metered(a, fuel)?);
                    }
                    vals.push(cow_into_owned_metered(wa, fuel)?);
                    return Ok(WhnfStep::Continue(subst_params_bounded(body, &vals, fuel)?));
                }
                return Ok(WhnfStep::Done(Term::app(
                    cow_into_owned_metered(wf, fuel)?,
                    cow_into_owned_metered(wa, fuel)?,
                )));
            }
            // Lean-style `Prop` Quotient O(1) head reduction:
            // `QuotLift A r B f h (QuotMk A' r' a) ~> f a`.
            if matches!(head, Term::Global(GlobalKey::Builtin(BuiltinId::QuotLift)))
                && prev_args.len() == 5
            {
                let wa = whnf_cow(env, arg, fuel, depth - 1)?;
                let (qhead, qargs) = peel_app_spine(&wa);
                if matches!(qhead, Term::Global(GlobalKey::Builtin(BuiltinId::QuotMk)))
                    && qargs.len() == 3
                {
                    let f_own = clone_metered(prev_args[3], fuel)?;
                    let a_own = clone_metered(qargs[2], fuel)?;
                    return Ok(WhnfStep::Continue(Term::app(f_own, a_own)));
                }
                return Ok(WhnfStep::Done(Term::app(
                    cow_into_owned_metered(wf, fuel)?,
                    cow_into_owned_metered(wa, fuel)?,
                )));
            }
            Ok(WhnfStep::Done(Term::app(
                cow_into_owned_metered(wf, fuel)?,
                clone_metered(arg, fuel)?,
            )))
        }
    }
}

#[inline(never)]
fn whnf_if_letpair(
    env: &Env,
    cur: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    match cur {
        Term::LetPair { pair, body } => {
            let wp = whnf_cow(env, pair, fuel, depth - 1)?;
            if let Term::Pair { fst, snd, .. } = &*wp {
                let f = clone_metered(fst, fuel)?;
                let s = clone_metered(snd, fuel)?;
                Ok(WhnfStep::Continue(subst_params_bounded(
                    body,
                    &[f, s],
                    fuel,
                )?))
            } else {
                Ok(WhnfStep::Done(Term::let_pair(
                    cow_into_owned_metered(wp, fuel)?,
                    clone_metered(body, fuel)?,
                )))
            }
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            let wc = whnf_cow(env, cond, fuel, depth - 1)?;
            match &*wc {
                Term::BoolVal(true) => Ok(WhnfStep::Continue(clone_metered(then_br, fuel)?)),
                Term::BoolVal(false) => Ok(WhnfStep::Continue(clone_metered(else_br, fuel)?)),
                _ => Ok(WhnfStep::Done(Term::If {
                    cond: cow_into_owned_metered(wc, fuel)?.into(),
                    then_br: clone_metered(then_br, fuel)?.into(),
                    else_br: clone_metered(else_br, fuel)?.into(),
                })),
            }
        }
        _ => unreachable!(),
    }
}

#[inline(never)]
fn whnf_match_try(
    env: &Env,
    cur: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<WhnfStep, KernelError> {
    match cur {
        Term::Match {
            scrutinee,
            motive_arity,
            ret_ty,
            arms,
        } => {
            let ws = whnf_cow(env, scrutinee, fuel, depth - 1)?;
            if let Term::Ctor {
                ctor_idx, fields, ..
            } = &*ws
                && let Some(arm) = arms.iter().find(|a| a.ctor_idx == *ctor_idx)
            {
                Ok(WhnfStep::Continue(subst_params_bounded(
                    &arm.body, fields, fuel,
                )?))
            } else {
                let s_own = cow_into_owned_metered(ws, fuel)?;
                let r_own = clone_metered(ret_ty, fuel)?;
                for arm in arms {
                    charge_term_work(&arm.body, fuel)?;
                }
                Ok(WhnfStep::Done(Term::Match {
                    scrutinee: s_own.into(),
                    motive_arity: *motive_arity,
                    ret_ty: r_own.into(),
                    arms: arms.clone(),
                }))
            }
        }
        Term::TryAlt { primary, fallback } => {
            let wp = whnf_cow(env, primary, fuel, depth - 1)?;
            if let Term::Pair { fst, .. } = &*wp {
                match &*whnf_cow(env, fst, fuel, depth - 1)? {
                    Term::BoolVal(true) => {
                        return Ok(WhnfStep::Done(cow_into_owned_metered(wp, fuel)?));
                    }
                    Term::BoolVal(false) => {
                        return Ok(WhnfStep::Continue(clone_metered(fallback, fuel)?));
                    }
                    _ => {}
                }
            }
            Ok(WhnfStep::Done(Term::try_alt(
                cow_into_owned_metered(wp, fuel)?,
                clone_metered(fallback, fuel)?,
            )))
        }
        _ => unreachable!(),
    }
}

fn whnf_cow<'a>(
    env: &'a Env,
    term: &'a Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<Cow<'a, Term>, KernelError> {
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let mut cur = Cow::Borrowed(term);
    loop {
        if *fuel == 0 {
            return Err(KernelError::ReductionFuelExhausted);
        }
        *fuel -= 1;
        charge_infer_step()?;
        let step = match &*cur {
            Term::Global(name) => match env.get(name).and_then(|d| d.body.as_ref()) {
                Some(body) => {
                    cur = Cow::Borrowed(body);
                    continue;
                }
                None => return Ok(cur),
            },
            Term::Let { val, body, .. } => {
                WhnfStep::Continue(subst_top_bounded_with_fuel(body, val, 0, Some(fuel))?.0)
            }
            Term::App { fun, arg } => whnf_app(env, fun, arg, fuel, depth)?,
            Term::LetPair { .. } | Term::If { .. } => whnf_if_letpair(env, &cur, fuel, depth)?,
            Term::PrimOp { op, args } => {
                return Ok(Cow::Owned(whnf_primop(env, *op, args, fuel, depth)?));
            }
            Term::Force(expr) => {
                let wf = whnf_cow(env, expr, fuel, depth - 1)?;
                if let Term::LazyVal(inner) = &*wf {
                    WhnfStep::Continue(clone_metered(inner, fuel)?)
                } else {
                    return Ok(Cow::Owned(Term::force(cow_into_owned_metered(wf, fuel)?)));
                }
            }
            Term::Match { .. } | Term::TryAlt { .. } => whnf_match_try(env, &cur, fuel, depth)?,
            _ => return Ok(cur),
        };
        match step {
            WhnfStep::Continue(next) => cur = Cow::Owned(next),
            WhnfStep::Done(done) => return Ok(Cow::Owned(done)),
        }
    }
}

fn eq_slice(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &[Term],
    b: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !def_eq_inner(env, ctx, x, y, fuel, depth)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn as_binder(t: &Term) -> Option<(u8, Usage, &Term, &Term)> {
    match t {
        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => Some((10 + fn_mode.tag(), *mult, param_ty, body_ty)),
        Term::Lam {
            mult,
            param_ty,
            body,
        } => Some((1, *mult, param_ty, body)),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => Some((2, *fst_mult, fst_ty, snd_ty)),
        _ => None,
    }
}

fn as_subterms(t: &Term) -> Option<(u8, usize, [&Term; 3])> {
    const D: &Term = &Term::UnitTy;
    match t {
        Term::LazyTy(x) => Some((0, 1, [x, D, D])),
        Term::LazyVal(x) => Some((1, 1, [x, D, D])),
        Term::Force(x) => Some((2, 1, [x, D, D])),
        Term::IsFlat(x) => Some((3, 1, [x, D, D])),
        Term::BorrowTy(x) => Some((4, 1, [x, D, D])),
        Term::ArrayTy { len: a, elem_ty: b } => Some((6, 2, [a, b, D])),
        Term::TryAlt {
            primary: a,
            fallback: b,
        } => Some((7, 2, [a, b, D])),
        Term::If {
            cond: a,
            then_br: b,
            else_br: c,
        } => Some((9, 3, [a, b, c])),
        _ => None,
    }
}

/// Stratified subtyping preorder `a <: b` extending `def_eq` with sort subsorting
/// (`Val(u, m1) <: Val(u, m2)`, `Val(u, m1) <: Comp(u, m2)`, `Comp(u, m1) <: Comp(u, m2)` for `m1 ⊆ m2`)
/// and contravariant/covariant `Pi`.
fn sub_ty_inner(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    if term_eq_metered(&wa, &wb, fuel)? {
        return Ok(true);
    }
    match (&*wa, &*wb) {
        (Term::Sort(s1), Term::Sort(s2)) => Ok(s1.is_subsort_of(*s2)),
        (
            Term::Pi {
                mult: m1,
                fn_mode: fm1,
                param_ty: p1,
                body_ty: b1,
            },
            Term::Pi {
                mult: m2,
                fn_mode: fm2,
                param_ty: p2,
                body_ty: b2,
            },
        ) => Ok(fm1.is_subset_of(*fm2)
            && m1 == m2
            && (fm1.is_substructural()
                || !fm2.is_substructural()
                || matches!(try_infer_zero(env, ctx, &wa)?, Some(Term::Sort(s)) if !s.is_prop()))
            && sub_ty_inner(env, ctx, p2, p1, fuel, depth - 1)?
            && with_local(ctx, *m2, clone_metered(p2, fuel)?, |ctx| {
                sub_ty_inner(env, ctx, b1, b2, fuel, depth - 1)
            })?),
        _ => def_eq_after_whnf(env, ctx, &wa, &wb, fuel, depth - 1),
    }
}

/// Least upper bound of two branch types in `Term::If` under stratified subsorting.
fn join_types(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<Term, KernelError> {
    if sub_ty_inner(env, ctx, b, a, fuel, depth)? {
        return Ok(a.clone());
    }
    if sub_ty_inner(env, ctx, a, b, fuel, depth)? {
        return Ok(b.clone());
    }
    let _guard = DepthGuard::enter()?;
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    match (&*wa, &*wb) {
        (Term::Sort(s1), Term::Sort(s2)) if s1.join(*s2).is_some() => {
            Ok(Term::Sort(s1.join(*s2).unwrap()))
        }
        (
            Term::Pi {
                mult: m1,
                fn_mode: fm1,
                param_ty: p1,
                body_ty: b1,
            },
            Term::Pi {
                mult: m2,
                fn_mode: fm2,
                param_ty: p2,
                body_ty: b2,
            },
        ) if m1 == m2
            && (fm1.is_substructural() == fm2.is_substructural()
                || matches!(
                    try_infer_zero(env, ctx, if fm1.is_substructural() { &wb } else { &wa })?,
                    Some(Term::Sort(s)) if !s.is_prop()
                ))
            && def_eq_inner(env, ctx, p1, p2, fuel, depth - 1)? =>
        {
            let p1_c = clone_metered(p1, fuel)?;
            let jb = with_local(ctx, *m1, p1_c.clone(), |ctx| {
                join_types(env, ctx, b1, b2, fuel, depth - 1)
            })?;
            Ok(Term::pi_mode(*m1, fm1.join(*fm2), p1_c, jb))
        }
        _ => Err(KernelError::TypeMismatch {
            expected: Box::new(a.clone()),
            found: Box::new(b.clone()),
        }),
    }
}

/// Definitional equality with shared mutable fuel budget, WHNF reduction, lambda-eta, and `Prop` irrelevance.
fn def_eq(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    mut fuel: usize,
) -> Result<bool, KernelError> {
    def_eq_inner(env, ctx, a, b, &mut fuel, MAX_WHNF_DEPTH)
}

fn def_eq_inner(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let (wa, wb) = (
        whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
        whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
    );
    if term_eq_metered(&wa, &wb, fuel)? {
        return Ok(true);
    }
    def_eq_after_whnf(env, ctx, &wa, &wb, fuel, depth - 1)
}

fn def_eq_eta_by_type(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wt: &Term,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    match wt {
        Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } => def_eq_pi_eta(env, ctx, *mult, param_ty, body_ty, wa, wb, fuel, depth),
        Term::DataTy { name, args } => def_eq_struct_eta(env, ctx, wa, wb, name, args, fuel, depth),
        _ => Ok(false),
    }
}

/// Type-directed definitional equality `a ≡ b : ty` (`R15-S1-03`, `R15-S1-04`),
/// invariant under stratified `Pi` subtyping (`Prop` irrelevance, `Pi` eta, subsingleton & struct eta).
fn def_eq_at(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    a: &Term,
    b: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if term_eq_metered(a, b, fuel)? {
        return Ok(true);
    }
    if *fuel == 0 || depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let wt = whnf_cow(env, ty, fuel, MAX_WHNF_DEPTH)?;
    if is_prop(env, ctx, &wt)?
        || (matches!(&*wt, Term::DataTy { .. })
            && is_def_subsingleton(env, ctx, &wt, fuel, depth - 1)?)
    {
        return Ok(true);
    }
    match &*wt {
        Term::Pi { .. } | Term::DataTy { .. } => {
            let (wa, wb) = (
                whnf_cow(env, a, fuel, MAX_WHNF_DEPTH)?,
                whnf_cow(env, b, fuel, MAX_WHNF_DEPTH)?,
            );
            if term_eq_metered(&wa, &wb, fuel)?
                || (matches!(&*wt, Term::DataTy { .. })
                    && def_eq_structural(env, ctx, &wa, &wb, fuel, depth - 1)?)
            {
                return Ok(true);
            }
            def_eq_eta_by_type(env, ctx, &wt, &wa, &wb, fuel, depth - 1)
        }
        _ => def_eq_inner(env, ctx, a, b, fuel, depth - 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn def_eq_pi_eta(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    mult: Usage,
    param_ty: &Term,
    body_ty: &Term,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let p_owned = clone_metered(param_ty, fuel)?;
    with_local(ctx, mult, p_owned, |ctx| {
        let apply_v0 = |t: &Term, fuel: &mut usize| -> Result<Term, KernelError> {
            match t {
                Term::Lam { body, .. } => clone_metered(body, fuel),
                other => Ok(Term::app(shift_bounded(other, 1, 0)?, Term::Var(0))),
            }
        };
        let fa = apply_v0(wa, fuel)?;
        let fb = apply_v0(wb, fuel)?;
        def_eq_at(env, ctx, body_ty, &fa, &fb, fuel, depth)
    })
}

fn def_eq_after_whnf(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if def_eq_structural(env, ctx, wa, wb, fuel, depth)? {
        return Ok(true);
    }
    // Two `Sort`s (or a `Sort` vs. non-`Sort`) can never become equal via `Prop` irrelevance or
    // `Pi`/struct eta, and comparing their higher sorts would climb universes until fuel exhaustion.
    if matches!(wa, Term::Sort(_)) || matches!(wb, Term::Sort(_)) {
        return Ok(false);
    }
    // Fall back to type-directed `Prop` irrelevance, `Pi` eta, or Lean-style structure eta
    // whenever `wa` and `wb` share a common supertype via `join_types` (`R15-S1-03`, `R15-S1-04`).
    if let Some(ta) = try_infer_zero(env, ctx, wa)?
        && let Some(tb) = try_infer_zero(env, ctx, wb)?
    {
        let ty_lub = if def_eq_inner(env, ctx, &ta, &tb, fuel, depth)? {
            Some(ta)
        } else {
            match join_types(env, ctx, &ta, &tb, fuel, depth) {
                Ok(t) => Some(t),
                Err(KernelError::ReductionFuelExhausted) => {
                    return Err(KernelError::ReductionFuelExhausted);
                }
                Err(_) => None,
            }
        };
        if let Some(ty) = ty_lub {
            let wt = whnf_cow(env, &ty, fuel, MAX_WHNF_DEPTH)?;
            if is_prop(env, ctx, &wt)?
                || (matches!(&*wt, Term::DataTy { .. })
                    && is_def_subsingleton(env, ctx, &wt, fuel, depth)?)
            {
                return Ok(true);
            }
            return def_eq_eta_by_type(env, ctx, &wt, wa, wb, fuel, depth);
        }
    }
    Ok(false)
}

/// Returns `true` iff every two well-typed inhabitants of `ty` are definitionally equal
/// (`Prop`, non-recursive 1-ctor inductive whose fields are all definitional subsingletons,
/// or `Pi` into a definitional subsingleton; closes `R15-S1-03` transitivity).
fn is_def_subsingleton(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    ty: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 || *fuel == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    *fuel -= 1;
    charge_infer_step()?;
    let wt = whnf_cow(env, ty, fuel, MAX_WHNF_DEPTH)?;
    if is_prop(env, ctx, &wt)? {
        return Ok(true);
    }
    match &*wt {
        Term::DataTy { name, args } => {
            let Some(decl) = env.get_inductive(name) else {
                return Ok(false);
            };
            if decl.is_recursive
                || !decl.indices.is_empty()
                || decl.ctors.len() != 1
                || args.len() != decl.params.len()
            {
                return Ok(false);
            }
            with_ctx_rollback(ctx, |ctx| {
                for (fi, (fm, fty)) in decl.ctors[0].fields.iter().enumerate() {
                    let inst = subst_params_under_binders(fty, args, fi, fuel)?;
                    if !is_def_subsingleton(env, ctx, &inst, fuel, depth - 1)? {
                        return Ok(false);
                    }
                    ctx.push(LocalEntry {
                        mult: *fm,
                        ty: inst,
                    });
                }
                Ok(true)
            })
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
            ..
        } => with_local(ctx, *mult, clone_metered(param_ty, fuel)?, |ctx| {
            is_def_subsingleton(env, ctx, body_ty, fuel, depth - 1)
        }),
        _ => Ok(false),
    }
}

/// Lean 4-style eta-equality for non-recursive single-constructor inductives (`!is_recursive && ctors.len() == 1`),
/// covering definitional subsingletons, `Ctor(f_0, ..., f_{k-1}) ≡ x`, and `Pi` into structures.
#[allow(clippy::too_many_arguments)]
fn def_eq_struct_eta(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    name: &str,
    args: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    let _guard = DepthGuard::enter()?;
    if depth == 0 {
        return Err(KernelError::ReductionFuelExhausted);
    }
    let Some(decl) = env.get_inductive(name) else {
        return Ok(false);
    };
    if decl.is_recursive
        || decl.is_prop
        || !decl.indices.is_empty()
        || decl.ctors.len() != 1
        || args.len() != decl.params.len()
    {
        return Ok(false);
    }
    let ctor = &decl.ctors[0];
    // Only apply simple projection eta when constructor fields do not depend on earlier fields.
    if ctor.fields.iter().enumerate().any(|(fi, (_, fty))| {
        fi > 0
            && term_any(
                fty,
                0,
                &mut |d, t| matches!(t, Term::Var(v) if v.checked_sub(d).is_some_and(|r| r < fi)),
            )
    }) {
        return Ok(false);
    }
    let k = ctor.fields.len();
    let (fields, other) = match (wa, wb) {
        (
            Term::Ctor {
                data_name,
                ctor_idx: 0,
                fields,
                ..
            },
            other,
        )
        | (
            other,
            Term::Ctor {
                data_name,
                ctor_idx: 0,
                fields,
                ..
            },
        ) if data_name == name && fields.len() == k => (fields, other),
        _ => return Ok(false),
    };
    let mut env_vals = args.to_vec();
    for (i, (fval, (_, fty))) in fields.iter().zip(&ctor.fields).enumerate() {
        let ret_ty = subst_params_bounded(fty, &env_vals, fuel)?;
        let proj = Term::Match {
            scrutinee: clone_metered(other, fuel)?.into(),
            motive_arity: 0,
            ret_ty: ret_ty.clone().into(),
            arms: vec![crate::term::MatchArm {
                ctor_idx: 0,
                field_count: k,
                body: Term::Var(k - 1 - i),
            }],
        };
        if !def_eq_at(env, ctx, &ret_ty, fval, &proj, fuel, depth - 1)? {
            return Ok(false);
        }
        env_vals.push(fval.clone());
    }
    Ok(true)
}

fn eq_slice_typed(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    params: &[(Usage, Term)],
    a: &[Term],
    b: &[Term],
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if a.len() != b.len() {
        return Ok(false);
    }
    if a.len() != params.len() {
        return eq_slice(env, ctx, a, b, fuel, depth);
    }
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let pty = subst_params_bounded(&params[i].1, &a[..i], fuel)?;
        if !def_eq_at(env, ctx, &pty, x, y, fuel, depth)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn def_eq_structural(
    env: &Env,
    ctx: &mut Vec<LocalEntry>,
    wa: &Term,
    wb: &Term,
    fuel: &mut usize,
    depth: usize,
) -> Result<bool, KernelError> {
    if let (Some((k1, m1, p1, b1)), Some((k2, m2, p2, b2))) = (as_binder(wa), as_binder(wb)) {
        return Ok(k1 == k2
            && m1 == m2
            && def_eq_inner(env, ctx, p1, p2, fuel, depth)?
            && with_local(ctx, m1, p1.clone(), |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })?);
    }
    if let (Some((k1, n1, x1)), Some((k2, n2, x2))) = (as_subterms(wa), as_subterms(wb)) {
        if k1 != k2 || n1 != n2 {
            return Ok(false);
        }
        for (a, b) in x1[..n1].iter().zip(&x2[..n2]) {
            if !def_eq_inner(env, ctx, a, b, fuel, depth)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    match (wa, wb) {
        (Term::IntVal(k1, v1), Term::IntVal(k2, v2)) => {
            Ok(k1 == k2 && k1.normalize(*v1) == k2.normalize(*v2))
        }
        (
            Term::Eq {
                ty: t1,
                lhs: l1,
                rhs: r1,
            },
            Term::Eq {
                ty: t2,
                lhs: l2,
                rhs: r2,
            },
        ) => Ok(def_eq_inner(env, ctx, t1, t2, fuel, depth)?
            && def_eq_at(env, ctx, t1, l1, l2, fuel, depth)?
            && def_eq_at(env, ctx, t1, r1, r2, fuel, depth)?),
        (Term::App { fun: f1, arg: a1 }, Term::App { fun: f2, arg: a2 }) => {
            if !def_eq_inner(env, ctx, f1, f2, fuel, depth)? {
                return Ok(false);
            }
            if let Some(fty) = try_infer_zero(env, ctx, f1)?
                && let Term::Pi { param_ty, .. } = &*whnf_cow(env, &fty, fuel, MAX_WHNF_DEPTH)?
            {
                return def_eq_at(env, ctx, param_ty, a1, a2, fuel, depth);
            }
            def_eq_inner(env, ctx, a1, a2, fuel, depth)
        }
        (
            Term::Pair {
                fst_mult: m1,
                fst: a1,
                snd: b1,
                sigma_ty: t1,
            },
            Term::Pair {
                fst_mult: m2,
                fst: a2,
                snd: b2,
                sigma_ty: t2,
            },
        ) => {
            if m1 != m2 || !def_eq_inner(env, ctx, t1, t2, fuel, depth)? {
                return Ok(false);
            }
            if let Some((_, ft, st)) = ok_or_fuel(expect_sigma(env, t1))? {
                if !def_eq_at(env, ctx, &ft, a1, a2, fuel, depth)? {
                    return Ok(false);
                }
                let st_inst = subst_top_bounded(&st, a1)?;
                return def_eq_at(env, ctx, &st_inst, b1, b2, fuel, depth);
            }
            Ok(def_eq_inner(env, ctx, a1, a2, fuel, depth)?
                && def_eq_inner(env, ctx, b1, b2, fuel, depth)?)
        }
        (Term::LetPair { pair: p1, body: b1 }, Term::LetPair { pair: p2, body: b2 }) => {
            if !def_eq_inner(env, ctx, p1, p2, fuel, depth)? {
                return Ok(false);
            }
            let (fm, ft, st) = if let Some(pt) = try_infer_zero(env, ctx, p1)?
                && let Some(sig) = ok_or_fuel(expect_sigma(env, &pt))?
            {
                sig
            } else {
                (Usage::Many, Term::UnitTy.into(), Term::UnitTy.into())
            };
            with_two_locals(ctx, (fm, *ft), (Usage::Many, *st), |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })
        }
        (
            Term::Borrow {
                target: t1,
                obs: o1,
                cont: c1,
            },
            Term::Borrow {
                target: t2,
                obs: o2,
                cont: c2,
            },
        ) => {
            if !def_eq_inner(env, ctx, t1, t2, fuel, depth)? {
                return Ok(false);
            }
            let Some(tty) = try_infer_zero(env, ctx, t1)? else {
                return Ok(false);
            };
            let bty = borrow_wrap(cow_into_owned_metered(
                whnf_cow(env, &tty, fuel, MAX_WHNF_DEPTH)?,
                fuel,
            )?);
            let (ok, oty) = with_local(ctx, Usage::Many, bty, |ctx| {
                let eq = def_eq_inner(env, ctx, o1, o2, fuel, depth)?;
                Ok((
                    eq,
                    if eq {
                        try_infer_zero(env, ctx, o1)?
                    } else {
                        None
                    },
                ))
            })?;
            if !ok {
                return Ok(false);
            }
            let Some(oty_raw) = oty else {
                return Ok(false);
            };
            let Some(oty) = ok_or_fuel(pop_type(&oty_raw, 1))? else {
                return Ok(false);
            };
            with_two_locals(
                ctx,
                (Usage::Many, tty),
                (Usage::Many, shift_bounded(&oty, 1, 0)?),
                |ctx| def_eq_inner(env, ctx, c1, c2, fuel, depth),
            )
        }
        (
            Term::Match {
                scrutinee: s1,
                motive_arity: m1,
                ret_ty: r1,
                arms: a1,
            },
            Term::Match {
                scrutinee: s2,
                motive_arity: m2,
                ret_ty: r2,
                arms: a2,
            },
        ) => {
            if m1 != m2 || a1.len() != a2.len() || !def_eq_inner(env, ctx, s1, s2, fuel, depth)? {
                return Ok(false);
            }
            let Some(s_ty) = try_infer_zero(env, ctx, s1)? else {
                return Ok(false);
            };
            let Some((is_b, inner)) = ok_or_fuel(unwrap_borrow(env, &s_ty))? else {
                return Ok(false);
            };
            let Term::DataTy { name, args } = &inner else {
                return Ok(false);
            };
            let Some(decl) = env.get_inductive(name) else {
                return Ok(false);
            };
            let p = decl.params.len();
            if args.len() != p + decl.indices.len() {
                return Ok(false);
            }
            let type_args = &args[..p];
            let ret_ok = if *m1 == 0 {
                def_eq_inner(env, ctx, r1, r2, fuel, depth)?
            } else {
                if *m1 != decl.indices.len() + 1 {
                    return Ok(false);
                }
                with_ctx_rollback(ctx, |ctx| {
                    push_motive_binders(ctx, decl, type_args, is_b, fuel)?;
                    def_eq_inner(env, ctx, r1, r2, fuel, depth)
                })?
            };
            if !ret_ok {
                return Ok(false);
            }
            for (x, y) in a1.iter().zip(a2) {
                let Some(c) = decl.ctors.get(x.ctor_idx) else {
                    return Ok(false);
                };
                if x.ctor_idx != y.ctor_idx
                    || x.field_count != y.field_count
                    || x.field_count != c.fields.len()
                {
                    return Ok(false);
                }
                let eq = with_ctx_rollback(ctx, |ctx| {
                    let _ = push_match_arm_fields(env, ctx, c, type_args, is_b, Usage::One)?;
                    def_eq_inner(env, ctx, &x.body, &y.body, fuel, depth)
                })?;
                if !eq {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (
            Term::Rec {
                mult: m1,
                index_params: ip1,
                arg_ty: a1,
                ret_ty: r1,
                body: b1,
            },
            Term::Rec {
                mult: m2,
                index_params: ip2,
                arg_ty: a2,
                ret_ty: r2,
                body: b2,
            },
        ) => {
            if m1 != m2 || ip1.len() != ip2.len() {
                return Ok(false);
            }
            let header_ok = with_ctx_rollback(ctx, |ctx| {
                for ((u1, t1), (u2, t2)) in ip1.iter().zip(ip2) {
                    if u1 != u2 || !def_eq_inner(env, ctx, t1, t2, fuel, depth)? {
                        return Ok(false);
                    }
                    ctx.push(LocalEntry {
                        mult: *u1,
                        ty: t1.clone(),
                    });
                }
                if !def_eq_inner(env, ctx, a1, a2, fuel, depth)? {
                    return Ok(false);
                }
                with_local(ctx, *m1, (**a1).clone(), |ctx| {
                    def_eq_inner(env, ctx, r1, r2, fuel, depth)
                })
            })?;
            if !header_ok {
                return Ok(false);
            }
            with_rec_locals(ctx, ip1, *m1, Usage::Many, a1, r1, |ctx| {
                def_eq_inner(env, ctx, b1, b2, fuel, depth)
            })
        }
        (Term::DataTy { name: n1, args: a1 }, Term::DataTy { name: n2, args: a2 }) => {
            if n1 != n2 {
                return Ok(false);
            }
            if let Some(decl) = env.get_inductive(n1) {
                let mut all_p = decl.params.clone();
                all_p.extend(decl.indices.iter().cloned());
                eq_slice_typed(env, ctx, &all_p, a1, a2, fuel, depth)
            } else {
                eq_slice(env, ctx, a1, a2, fuel, depth)
            }
        }
        (
            Term::Ctor {
                data_name: n1,
                ctor_idx: c1,
                type_args: t1,
                fields: f1,
            },
            Term::Ctor {
                data_name: n2,
                ctor_idx: c2,
                type_args: t2,
                fields: f2,
            },
        ) => {
            if n1 != n2 || c1 != c2 {
                return Ok(false);
            }
            if let Some(decl) = env.get_inductive(n1) {
                if !eq_slice_typed(env, ctx, &decl.params, t1, t2, fuel, depth)? {
                    return Ok(false);
                }
                if let Some(ctor) = decl.ctors.get(*c1)
                    && f1.len() == f2.len()
                    && f1.len() == ctor.fields.len()
                {
                    let mut env_vals = t1.clone();
                    for ((x, y), (_, fty)) in f1.iter().zip(f2).zip(&ctor.fields) {
                        let inst = subst_params_bounded(fty, &env_vals, fuel)?;
                        if !def_eq_at(env, ctx, &inst, x, y, fuel, depth)? {
                            return Ok(false);
                        }
                        env_vals.push(x.clone());
                    }
                    return Ok(true);
                }
            }
            Ok(
                eq_slice(env, ctx, t1, t2, fuel, depth)?
                    && eq_slice(env, ctx, f1, f2, fuel, depth)?,
            )
        }
        (Term::PrimOp { op: o1, args: a1 }, Term::PrimOp { op: o2, args: a2 }) => {
            Ok(o1 == o2 && eq_slice(env, ctx, a1, a2, fuel, depth)?)
        }
        _ => Ok(false),
    }
}
