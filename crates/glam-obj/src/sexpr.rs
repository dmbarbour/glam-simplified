//! Canonical zero-dependency S-expression authoring parser, elaborator, and lossless printer
//! (`docs/AuthoringAndSpecs.md`).
//!
//! Features:
//! - Named local binders elaborated deterministically to alpha-invariant de Bruijn indices.
//! - Automatic `ReadDep::Interface` / `ReadDep::BaseInterface` inference from `self.<p>` and
//!   `@base.<p>`, plus explicit `(unfold self.<p>)` / `(unfold @base.<p>)` for `ReadDep::Impl`.
//! - Minimal explicit linear-threading sugar: `(seq (&c : Ty) (op1 a) (op2 b))`.
//! - Full 6-form object clauses (`abstract`, `default`, `introduce`, `override`, `replace`,
//!   `extend`), nested `(object ...)`, `PathMap`/`EdgeMap` parent edges, and `(tx ...)` envelopes.
//! - Lossless canonical printer (`print_term`, `print_resolved_slot`, `print_resolved_object`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use glam_hash::{Digest, SpecHash};
use glam_kernel::{CtorDecl, IntKind, MatchArm, PrimOp, Term, Usage};

use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::resolve::{ResolvedObject, ResolvedSlot};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta, SpecNode};

/// Structured parse/elaboration error with line/column coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SexprError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl SexprError {
    fn new(msg: impl Into<String>, line: usize, col: usize) -> Self {
        Self {
            message: msg.into(),
            line,
            col,
        }
    }

    fn elab(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            line: 0,
            col: 0,
        }
    }
}

impl fmt::Display for SexprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "{}:{}: {}", self.line, self.col, self.message)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl std::error::Error for SexprError {}

/// Raw parsed S-expression node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sexpr {
    Atom(String),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Sexpr>),
}

/// Parsed `(tx ...)` transaction document for `glam tx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxDocument {
    pub into: Option<String>,
    pub expect_base: Option<String>,
    pub author: Option<String>,
    pub message: Option<String>,
    pub delta: SpecDelta,
}

/// Target expectation for a declarative `*.META.mutant.*` law-mutation test.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutantExpect {
    /// Implicitly scoped via `eval_cone` pruning (only affected `*.META.proof.*` slots + QTT).
    AutoScoped,
    /// Expects QTT kernel check / object resolution itself to reject the mutant.
    QttError,
    /// Expects verification of at least one listed `*.META.proof.*` slot to fail (rejects accidental QTT kills).
    ProofSlots(Vec<SlotPath>),
    /// Expects a specific proof slot AND a specific VC name to fail (zero accidental kills!).
    SpecificVc {
        proof_slot: SlotPath,
        vc_name: String,
    },
}

/// Parsed declarative law mutant (`(mutant [(expect-...)] <delta-items>...)` or bare delta).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutantSpec {
    pub expect: MutantExpect,
    pub delta: SpecDelta,
}

// ============================================================================
// Tokenizer & Raw S-Expression Parser
// ============================================================================

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.bump();
            } else if b == b';' {
                while let Some(c) = self.bump() {
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_all(&mut self) -> Result<Vec<Sexpr>, SexprError> {
        let mut out = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek().is_none() {
                break;
            }
            out.push(self.parse_one()?);
        }
        Ok(out)
    }

    fn parse_one(&mut self) -> Result<Sexpr, SexprError> {
        self.skip_ws_and_comments();
        let (line, col) = (self.line, self.col);
        let Some(b) = self.peek() else {
            return Err(SexprError::new("unexpected EOF", line, col));
        };
        match b {
            b'(' => {
                self.bump();
                let mut items = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b')') => {
                            self.bump();
                            return Ok(Sexpr::List(items));
                        }
                        None => {
                            return Err(SexprError::new("unterminated '('", line, col));
                        }
                        _ => items.push(self.parse_one()?),
                    }
                }
            }
            b')' => Err(SexprError::new("unexpected ')'", line, col)),
            b'"' => Ok(Sexpr::Str(self.parse_string()?)),
            b'#' if self.bytes.get(self.pos + 1) == Some(&b'x')
                && self.bytes.get(self.pos + 2) == Some(&b'"') =>
            {
                self.bump();
                self.bump();
                let hex = self.parse_string()?;
                let clean: String = hex
                    .chars()
                    .filter(|c| !c.is_whitespace() && *c != '_')
                    .collect();
                let bytes = glam_hash::decode_hex_bytes(&clean).map_err(|_| {
                    SexprError::new(format!("invalid hex bytes '{hex}'"), line, col)
                })?;
                Ok(Sexpr::Bytes(bytes))
            }
            _ => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_ascii_whitespace() || c == b'(' || c == b')' || c == b';' || c == b'"' {
                        break;
                    }
                    self.bump();
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| SexprError::new("invalid UTF-8 atom", line, col))?;
                Ok(Sexpr::Atom(s.to_string()))
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, SexprError> {
        let (line, col) = (self.line, self.col);
        self.bump(); // opening '"'
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(esc) = self.bump() else {
                        return Err(SexprError::new("unterminated string escape", line, col));
                    };
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'0' => out.push('\0'),
                        b'x' => {
                            let h1 = self
                                .bump()
                                .ok_or_else(|| SexprError::new("short \\x escape", line, col))?;
                            let h2 = self
                                .bump()
                                .ok_or_else(|| SexprError::new("short \\x escape", line, col))?;
                            let hex = [h1, h2];
                            let s = std::str::from_utf8(&hex)
                                .map_err(|_| SexprError::new("invalid \\x escape", line, col))?;
                            let val = u8::from_str_radix(s, 16).map_err(|_| {
                                SexprError::new("invalid hex in \\x escape", line, col)
                            })?;
                            out.push(val as char);
                        }
                        other => {
                            return Err(SexprError::new(
                                format!("unknown string escape '\\{}'", other as char),
                                line,
                                col,
                            ));
                        }
                    }
                }
                other => {
                    // Preserve UTF-8 multi-byte sequences cleanly by decoding slices!
                    if other < 0x80 {
                        out.push(other as char);
                    } else {
                        let start = self.pos - 1;
                        let width = if other & 0xe0 == 0xc0 {
                            2
                        } else if other & 0xf0 == 0xe0 {
                            3
                        } else if other & 0xf8 == 0xf0 {
                            4
                        } else {
                            return Err(SexprError::new("invalid UTF-8 lead byte", line, col));
                        };
                        for _ in 1..width {
                            self.bump().ok_or_else(|| {
                                SexprError::new("truncated UTF-8 char", line, col)
                            })?;
                        }
                        let ch = std::str::from_utf8(&self.bytes[start..self.pos])
                            .map_err(|_| SexprError::new("invalid UTF-8 string", line, col))?;
                        out.push_str(ch);
                    }
                }
            }
        }
        Err(SexprError::new("unterminated string literal", line, col))
    }
}

/// Parse one or more raw S-expressions from `src`.
pub fn parse_sexprs(src: &str) -> Result<Vec<Sexpr>, SexprError> {
    Lexer::new(src).parse_all()
}

// ============================================================================
// Term Elaboration (Named Binders -> De Bruijn, Auto ReadDeps, `(seq ...)`)
// ============================================================================

#[derive(Default)]
struct ElabCtx {
    locals: Vec<String>,
    /// `(is_base, path) -> is_impl` (upgradable from `false` Interface to `true` Impl).
    deps: BTreeMap<(bool, SlotPath), bool>,
}

impl ElabCtx {
    fn record_dep(&mut self, is_base: bool, path: SlotPath, is_impl: bool) {
        let entry = self.deps.entry((is_base, path)).or_insert(false);
        if is_impl {
            *entry = true;
        }
    }

    fn into_read_deps(self) -> Vec<ReadDep> {
        self.deps
            .into_iter()
            .map(|((is_base, path), is_impl)| match (is_base, is_impl) {
                (false, false) => ReadDep::Interface(path),
                (false, true) => ReadDep::Impl(path),
                (true, false) => ReadDep::BaseInterface(path),
                (true, true) => ReadDep::BaseImpl(path),
            })
            .collect()
    }

    fn lookup_local(&self, name: &str) -> Option<usize> {
        self.locals.iter().rev().position(|n| n == name)
    }

    fn elab_term(&mut self, s: &Sexpr) -> Result<Term, SexprError> {
        match s {
            Sexpr::Str(v) => Ok(Term::StrVal(v.clone())),
            Sexpr::Bytes(b) => Ok(Term::BytesVal(b.clone())),
            Sexpr::Atom(a) => self.elab_atom(a),
            Sexpr::List(items) => self.elab_list(items),
        }
    }

    fn elab_atom(&mut self, a: &str) -> Result<Term, SexprError> {
        if let Some(idx) = self.lookup_local(a) {
            return Ok(Term::Var(idx));
        }
        match a {
            "Prop" => return Ok(Term::Prop),
            "Unit" => return Ok(Term::UnitTy),
            "Bool" => return Ok(Term::BoolTy),
            "true" => return Ok(Term::BoolVal(true)),
            "false" => return Ok(Term::BoolVal(false)),
            "Str" => return Ok(Term::StrTy),
            "Bytes" => return Ok(Term::BytesTy),
            "U8" => return Ok(Term::IntTy(IntKind::U8)),
            "U16" => return Ok(Term::IntTy(IntKind::U16)),
            "U32" => return Ok(Term::IntTy(IntKind::U32)),
            "U64" => return Ok(Term::IntTy(IntKind::U64)),
            "I8" => return Ok(Term::IntTy(IntKind::I8)),
            "I16" => return Ok(Term::IntTy(IntKind::I16)),
            "I32" => return Ok(Term::IntTy(IntKind::I32)),
            "I64" => return Ok(Term::IntTy(IntKind::I64)),
            _ => {}
        }
        if let Some(int_term) = try_parse_int_atom(a) {
            return Ok(int_term);
        }
        if let Some(rest) = a.strip_prefix("self.") {
            let sp = SlotPath::from_dotted(rest);
            self.record_dep(false, sp, false);
            return Ok(Term::Global(rest.to_string()));
        }
        if let Some(rest) = a.strip_prefix("@base.") {
            let sp = SlotPath::from_dotted(rest);
            self.record_dep(true, sp, false);
            return Ok(Term::Global(a.to_string()));
        }
        Ok(Term::Global(a.to_string()))
    }

    fn elab_list(&mut self, items: &[Sexpr]) -> Result<Term, SexprError> {
        if items.is_empty() {
            return Ok(Term::UnitVal);
        }
        if let Sexpr::Atom(head) = &items[0] {
            match head.as_str() {
                "Type" => {
                    expect_len("Type", items, 2)?;
                    let u = parse_u64_expr(&items[1])? as u32;
                    return Ok(Term::Type(u));
                }
                "unfold" => {
                    expect_len("unfold", items, 2)?;
                    let target = expect_atom(&items[1], "unfold target")?;
                    if let Some(rest) = target.strip_prefix("self.") {
                        self.record_dep(false, SlotPath::from_dotted(rest), true);
                        return Ok(Term::Global(rest.to_string()));
                    }
                    if let Some(rest) = target.strip_prefix("@base.") {
                        self.record_dep(true, SlotPath::from_dotted(rest), true);
                        return Ok(Term::Global(target.to_string()));
                    }
                    return Err(SexprError::elab(format!(
                        "unfold requires `self.<path>` or `@base.<path>`, got `{target}`"
                    )));
                }
                "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64" => {
                    expect_len(head, items, 2)?;
                    let k = parse_int_kind_lower(head).unwrap();
                    let raw = parse_signed_or_unsigned(&items[1], k)?;
                    return Ok(Term::IntVal(k, k.normalize(raw)));
                }
                "bytes" => {
                    let mut out = Vec::with_capacity(items.len() - 1);
                    for item in &items[1..] {
                        let v = parse_u64_expr(item)?;
                        if v > 255 {
                            return Err(SexprError::elab(format!("byte literal {v} > 255")));
                        }
                        out.push(v as u8);
                    }
                    return Ok(Term::BytesVal(out));
                }
                "pi" => {
                    expect_len("pi", items, 3)?;
                    let (mult, name, param_ty) = self.parse_typed_binder(&items[1])?;
                    self.locals.push(name);
                    let body_ty = self.elab_term(&items[2])?;
                    self.locals.pop();
                    return Ok(Term::pi(mult, param_ty, body_ty));
                }
                "->" => {
                    if items.len() < 3 {
                        return Err(SexprError::elab("`->` requires at least 2 arguments"));
                    }
                    // Right-associated arrows: `(-> A B C)` or `(-> (1 A) (0 B) C)`
                    let mut acc = self.elab_term(items.last().unwrap())?;
                    for param in items[1..items.len() - 1].iter().rev() {
                        let (mult, pty) = match param {
                            Sexpr::List(pair) if pair.len() == 2 => {
                                if let Ok(m) = parse_usage_sexpr(&pair[0]) {
                                    (m, self.elab_term(&pair[1])?)
                                } else {
                                    (Usage::Many, self.elab_term(param)?)
                                }
                            }
                            _ => (Usage::Many, self.elab_term(param)?),
                        };
                        acc = Term::arrow(mult, pty, acc);
                    }
                    return Ok(acc);
                }
                "lam" => {
                    expect_len("lam", items, 3)?;
                    // Single binder `(lam (ω x : T) body)` or multi-binder `(lam ((ω x : T) (1 y : U)) body)`.
                    let binders = self.parse_binder_list(&items[1])?;
                    for (_, name, _) in &binders {
                        self.locals.push(name.clone());
                    }
                    let mut body = self.elab_term(&items[2])?;
                    for (mult, _, param_ty) in binders.into_iter().rev() {
                        self.locals.pop();
                        body = Term::lam(mult, param_ty, body);
                    }
                    return Ok(body);
                }
                "let" => {
                    expect_len("let", items, 4)?;
                    let (mult, name, ty) = self.parse_typed_binder(&items[1])?;
                    let val = self.elab_term(&items[2])?;
                    self.locals.push(name);
                    let body = self.elab_term(&items[3])?;
                    self.locals.pop();
                    return Ok(Term::let_in(mult, ty, val, body));
                }
                "let*" => {
                    expect_len("let*", items, 3)?;
                    let Sexpr::List(bindings) = &items[1] else {
                        return Err(SexprError::elab("`let*` expects a list of bindings"));
                    };
                    let mut parsed = Vec::with_capacity(bindings.len());
                    for b in bindings {
                        let Sexpr::List(parts) = b else {
                            return Err(SexprError::elab("`let*` binding must be a list"));
                        };
                        // Accept `((m x : Ty) val)` or `(m x : Ty val)`
                        let (mult, name, ty, val) = if parts.len() == 2 {
                            let (m, n, t) = self.parse_typed_binder(&parts[0])?;
                            let v = self.elab_term(&parts[1])?;
                            (m, n, t, v)
                        } else if parts.len() == 5
                            && matches!(&parts[2], Sexpr::Atom(s) if s == ":")
                        {
                            let m = parse_usage_sexpr(&parts[0])?;
                            let n = expect_atom(&parts[1], "binder name")?.to_string();
                            let t = self.elab_term(&parts[3])?;
                            let v = self.elab_term(&parts[4])?;
                            (m, n, t, v)
                        } else {
                            return Err(SexprError::elab(
                                "`let*` binding must be `((m x : Ty) val)` or `(m x : Ty val)`",
                            ));
                        };
                        self.locals.push(name);
                        parsed.push((mult, ty, val));
                    }
                    let mut body = self.elab_term(&items[2])?;
                    for (mult, ty, val) in parsed.into_iter().rev() {
                        self.locals.pop();
                        body = Term::let_in(mult, ty, val, body);
                    }
                    return Ok(body);
                }
                "seq" => {
                    // Explicit linear-threading sugar: `(seq (&c : Ty) (op1 a) (op2 b))`
                    // expands 1-to-1 into `(let (1 c : Ty) (op1 c a) (let (1 c : Ty) (op2 c b) c))`.
                    if items.len() < 3 {
                        return Err(SexprError::elab(
                            "`seq` requires `(&var : Ty)` and at least one step",
                        ));
                    }
                    let Sexpr::List(hdr) = &items[1] else {
                        return Err(SexprError::elab("`seq` header must be `(&var : Ty)`"));
                    };
                    if hdr.len() != 3 || !matches!(&hdr[1], Sexpr::Atom(s) if s == ":") {
                        return Err(SexprError::elab("`seq` header must be `(&var : Ty)`"));
                    }
                    let raw_var = expect_atom(&hdr[0], "seq linear var")?;
                    let var_name = raw_var
                        .strip_prefix('&')
                        .ok_or_else(|| {
                            SexprError::elab("`seq` linear var must start with `&`, e.g. `&c`")
                        })?
                        .to_string();
                    let var_ty = self.elab_term(&hdr[2])?;

                    let mut step_vals = Vec::with_capacity(items.len() - 2);
                    for step in &items[2..] {
                        let expanded = match step {
                            Sexpr::List(parts)
                                if parts.len() == 2
                                    && matches!(&parts[0], Sexpr::Atom(s) if s == "=") =>
                            {
                                self.elab_term(&parts[1])?
                            }
                            Sexpr::List(parts) if !parts.is_empty() => {
                                let mut injected = Vec::with_capacity(parts.len() + 1);
                                injected.push(parts[0].clone());
                                injected.push(Sexpr::Atom(var_name.clone()));
                                injected.extend_from_slice(&parts[1..]);
                                self.elab_term(&Sexpr::List(injected))?
                            }
                            other => self.elab_term(other)?,
                        };
                        self.locals.push(var_name.clone());
                        step_vals.push(expanded);
                    }
                    let mut body = Term::Var(0); // final linear `c`!
                    for val in step_vals.into_iter().rev() {
                        self.locals.pop();
                        body = Term::let_in(Usage::One, var_ty.clone(), val, body);
                    }
                    return Ok(body);
                }
                "sigma" => {
                    expect_len("sigma", items, 3)?;
                    let (mult, name, fst_ty) = self.parse_typed_binder(&items[1])?;
                    self.locals.push(name);
                    let snd_ty = self.elab_term(&items[2])?;
                    self.locals.pop();
                    return Ok(Term::sigma(mult, fst_ty, snd_ty));
                }
                "prod" => {
                    expect_len("prod", items, 3)?;
                    let fst_ty = self.elab_term(&items[1])?;
                    let snd_ty = self.elab_term(&items[2])?.shift(1, 0);
                    return Ok(Term::sigma(Usage::Many, fst_ty, snd_ty));
                }
                "pair" => {
                    // `(pair (m fst) snd : SigmaTy)` or `(pair fst snd : SigmaTy)`
                    if items.len() != 5 || !matches!(&items[3], Sexpr::Atom(s) if s == ":") {
                        return Err(SexprError::elab(
                            "`pair` syntax is `(pair (m fst) snd : SigmaTy)` or `(pair fst snd : SigmaTy)`",
                        ));
                    }
                    let (fst_mult, fst) = match &items[1] {
                        Sexpr::List(p) if p.len() == 2 => {
                            if let Ok(m) = parse_usage_sexpr(&p[0]) {
                                (m, self.elab_term(&p[1])?)
                            } else {
                                (Usage::Many, self.elab_term(&items[1])?)
                            }
                        }
                        _ => (Usage::Many, self.elab_term(&items[1])?),
                    };
                    let snd = self.elab_term(&items[2])?;
                    let sigma_ty = self.elab_term(&items[4])?;
                    return Ok(Term::pair(fst_mult, fst, snd, sigma_ty));
                }
                "let-pair" => {
                    expect_len("let-pair", items, 4)?;
                    let Sexpr::List(names) = &items[1] else {
                        return Err(SexprError::elab("`let-pair` expects `(a b)` binder pair"));
                    };
                    if names.len() != 2 {
                        return Err(SexprError::elab(
                            "`let-pair` expects exactly 2 binder names",
                        ));
                    }
                    let a = expect_atom(&names[0], "fst binder")?.to_string();
                    let b = expect_atom(&names[1], "snd binder")?.to_string();
                    let pair = self.elab_term(&items[2])?;
                    self.locals.push(a);
                    self.locals.push(b);
                    let body = self.elab_term(&items[3])?;
                    self.locals.pop();
                    self.locals.pop();
                    return Ok(Term::let_pair(pair, body));
                }
                "if" => {
                    expect_len("if", items, 4)?;
                    return Ok(Term::If {
                        cond: Box::new(self.elab_term(&items[1])?),
                        then_br: Box::new(self.elab_term(&items[2])?),
                        else_br: Box::new(self.elab_term(&items[3])?),
                    });
                }
                "Record" => {
                    let mut fields = Vec::with_capacity(items.len() - 1);
                    for f in &items[1..] {
                        let Sexpr::List(kv) = f else {
                            return Err(SexprError::elab("`Record` fields must be `(name Ty)`"));
                        };
                        if kv.len() != 2 {
                            return Err(SexprError::elab("`Record` fields must be `(name Ty)`"));
                        }
                        let k = expect_atom(&kv[0], "field name")?.to_string();
                        let v = self.elab_term(&kv[1])?;
                        fields.push((k, v));
                    }
                    return Ok(Term::RecordTy(fields));
                }
                "record" => {
                    let mut fields = Vec::with_capacity(items.len() - 1);
                    for f in &items[1..] {
                        let Sexpr::List(kv) = f else {
                            return Err(SexprError::elab("`record` fields must be `(name expr)`"));
                        };
                        if kv.len() != 2 {
                            return Err(SexprError::elab("`record` fields must be `(name expr)`"));
                        }
                        let k = expect_atom(&kv[0], "field name")?.to_string();
                        let v = self.elab_term(&kv[1])?;
                        fields.push((k, v));
                    }
                    return Ok(Term::RecordVal(fields));
                }
                "proj" => {
                    expect_len("proj", items, 3)?;
                    let expr = self.elab_term(&items[1])?;
                    let field = expect_atom(&items[2], "proj field")?.to_string();
                    return Ok(Term::proj(expr, field));
                }
                "Array" => {
                    expect_len("Array", items, 3)?;
                    return Ok(Term::array_ty(
                        self.elab_term(&items[1])?,
                        self.elab_term(&items[2])?,
                    ));
                }
                "Lazy" => {
                    expect_len("Lazy", items, 2)?;
                    return Ok(Term::lazy_ty(self.elab_term(&items[1])?));
                }
                "lazy" => {
                    expect_len("lazy", items, 2)?;
                    return Ok(Term::lazy_val(self.elab_term(&items[1])?));
                }
                "force" => {
                    expect_len("force", items, 2)?;
                    return Ok(Term::force(self.elab_term(&items[1])?));
                }
                "IsFlat" => {
                    expect_len("IsFlat", items, 2)?;
                    return Ok(Term::is_flat(self.elab_term(&items[1])?));
                }
                "flat-proof" => {
                    expect_len("flat-proof", items, 2)?;
                    return Ok(Term::flat_proof(self.elab_term(&items[1])?));
                }
                "Eq" => {
                    expect_len("Eq", items, 4)?;
                    return Ok(Term::eq(
                        self.elab_term(&items[1])?,
                        self.elab_term(&items[2])?,
                        self.elab_term(&items[3])?,
                    ));
                }
                "refl" => {
                    expect_len("refl", items, 3)?;
                    return Ok(Term::refl(
                        self.elab_term(&items[1])?,
                        self.elab_term(&items[2])?,
                    ));
                }
                "Data" => {
                    if items.len() < 2 {
                        return Err(SexprError::elab("`Data` requires a type name"));
                    }
                    let name = expect_atom(&items[1], "Data name")?.to_string();
                    let mut args = Vec::with_capacity(items.len() - 2);
                    for a in &items[2..] {
                        args.push(self.elab_term(a)?);
                    }
                    return Ok(Term::DataTy { name, args });
                }
                "ctor" => {
                    // `(ctor DataName ctor_idx (type_args...) field1 field2 ...)`
                    if items.len() < 4 {
                        return Err(SexprError::elab(
                            "`ctor` syntax is `(ctor Name idx (type-args...) fields...)`",
                        ));
                    }
                    let data_name = expect_atom(&items[1], "ctor data name")?.to_string();
                    let ctor_idx = parse_u64_expr(&items[2])? as usize;
                    let Sexpr::List(targs) = &items[3] else {
                        return Err(SexprError::elab("`ctor` type-args must be a list"));
                    };
                    let mut type_args = Vec::with_capacity(targs.len());
                    for ta in targs {
                        type_args.push(self.elab_term(ta)?);
                    }
                    let mut fields = Vec::with_capacity(items.len() - 4);
                    for f in &items[4..] {
                        fields.push(self.elab_term(f)?);
                    }
                    return Ok(Term::Ctor {
                        data_name,
                        ctor_idx,
                        type_args,
                        fields,
                    });
                }
                "match" => {
                    // `(match scrutinee ret_ty (arm ctor_idx (v0 v1 ...) body) ...)`
                    if items.len() < 3 {
                        return Err(SexprError::elab(
                            "`match` syntax is `(match scrut ret-ty (arm idx (vars...) body)...)`",
                        ));
                    }
                    let scrutinee = Box::new(self.elab_term(&items[1])?);
                    let ret_ty = Box::new(self.elab_term(&items[2])?);
                    let mut arms = Vec::with_capacity(items.len() - 3);
                    for a in &items[3..] {
                        let Sexpr::List(ap) = a else {
                            return Err(SexprError::elab(
                                "`match` arm must be `(arm idx (vars...) body)`",
                            ));
                        };
                        if ap.len() != 4 || !matches!(&ap[0], Sexpr::Atom(s) if s == "arm") {
                            return Err(SexprError::elab(
                                "`match` arm must be `(arm idx (vars...) body)`",
                            ));
                        }
                        let ctor_idx = parse_u64_expr(&ap[1])? as usize;
                        let Sexpr::List(vlist) = &ap[2] else {
                            return Err(SexprError::elab("`arm` vars must be a list"));
                        };
                        for v in vlist {
                            self.locals
                                .push(expect_atom(v, "match field var")?.to_string());
                        }
                        let body = self.elab_term(&ap[3])?;
                        for _ in 0..vlist.len() {
                            self.locals.pop();
                        }
                        arms.push(MatchArm {
                            ctor_idx,
                            field_count: vlist.len(),
                            body,
                        });
                    }
                    return Ok(Term::Match {
                        scrutinee,
                        ret_ty,
                        arms,
                    });
                }
                "rec" => {
                    // `(rec (m self x : ArgTy) -> RetTy body)`
                    if items.len() != 5 || !matches!(&items[2], Sexpr::Atom(s) if s == "->") {
                        return Err(SexprError::elab(
                            "`rec` syntax is `(rec (m self x : ArgTy) -> RetTy body)`",
                        ));
                    }
                    let Sexpr::List(hdr) = &items[1] else {
                        return Err(SexprError::elab(
                            "`rec` binder must be `(m self x : ArgTy)`",
                        ));
                    };
                    if hdr.len() != 5 || !matches!(&hdr[3], Sexpr::Atom(s) if s == ":") {
                        return Err(SexprError::elab(
                            "`rec` binder must be `(m self x : ArgTy)`",
                        ));
                    }
                    let mult = parse_usage_sexpr(&hdr[0])?;
                    let self_name = expect_atom(&hdr[1], "rec self name")?.to_string();
                    let arg_name = expect_atom(&hdr[2], "rec arg name")?.to_string();
                    let arg_ty = self.elab_term(&hdr[4])?;
                    self.locals.push(arg_name.clone());
                    let ret_ty = self.elab_term(&items[3])?;
                    self.locals.pop();
                    // Inside `Rec::body`, `Var(1) = self_rec` and `Var(0) = x`!
                    self.locals.push(self_name);
                    self.locals.push(arg_name);
                    let body = self.elab_term(&items[4])?;
                    self.locals.pop();
                    self.locals.pop();
                    return Ok(Term::Rec {
                        mult,
                        arg_ty: Box::new(arg_ty),
                        ret_ty: Box::new(ret_ty),
                        body: Box::new(body),
                    });
                }
                "str-concat" => {
                    if items.len() < 3 {
                        return Err(SexprError::elab("`str-concat` requires >= 2 args"));
                    }
                    let mut acc = self.elab_term(&items[1])?;
                    for next in &items[2..] {
                        let rhs = self.elab_term(next)?;
                        acc = Term::prim(PrimOp::StrConcat, vec![acc, rhs]);
                    }
                    return Ok(acc);
                }
                "bytes-concat" => {
                    if items.len() < 3 {
                        return Err(SexprError::elab("`bytes-concat` requires >= 2 args"));
                    }
                    let mut acc = self.elab_term(&items[1])?;
                    for next in &items[2..] {
                        let rhs = self.elab_term(next)?;
                        acc = Term::prim(PrimOp::BytesConcat, vec![acc, rhs]);
                    }
                    return Ok(acc);
                }
                _ => {
                    if let Some(op) = try_parse_prim_op(head) {
                        let mut args = Vec::with_capacity(items.len() - 1);
                        for a in &items[1..] {
                            args.push(self.elab_term(a)?);
                        }
                        return Ok(Term::prim(op, args));
                    }
                }
            }
        }

        // General curried application `(f a1 a2 ...)`
        let mut fun = self.elab_term(&items[0])?;
        for arg in &items[1..] {
            let a = self.elab_term(arg)?;
            fun = Term::app(fun, a);
        }
        Ok(fun)
    }

    fn parse_typed_binder(&mut self, s: &Sexpr) -> Result<(Usage, String, Term), SexprError> {
        let Sexpr::List(parts) = s else {
            return Err(SexprError::elab(
                "binder must be `(m x : Ty)` or `(x : Ty)`",
            ));
        };
        if parts.len() == 4 && matches!(&parts[2], Sexpr::Atom(a) if a == ":") {
            let mult = parse_usage_sexpr(&parts[0])?;
            let name = expect_atom(&parts[1], "binder name")?.to_string();
            let ty = self.elab_term(&parts[3])?;
            Ok((mult, name, ty))
        } else if parts.len() == 3 && matches!(&parts[1], Sexpr::Atom(a) if a == ":") {
            let name = expect_atom(&parts[0], "binder name")?.to_string();
            let ty = self.elab_term(&parts[2])?;
            Ok((Usage::Many, name, ty))
        } else {
            Err(SexprError::elab(
                "binder must be `(m x : Ty)` or `(x : Ty)`",
            ))
        }
    }

    fn parse_binder_list(&mut self, s: &Sexpr) -> Result<Vec<(Usage, String, Term)>, SexprError> {
        let Sexpr::List(parts) = s else {
            return Err(SexprError::elab(
                "`lam` binder must be `(m x : Ty)` or `((m1 x1 : T1) ...)`",
            ));
        };
        if parts.first().is_some_and(|p| matches!(p, Sexpr::List(_))) {
            let mut out = Vec::with_capacity(parts.len());
            for b in parts {
                out.push(self.parse_typed_binder(b)?);
            }
            Ok(out)
        } else {
            Ok(vec![self.parse_typed_binder(s)?])
        }
    }
}

/// Parse a standalone S-expression `Term` and return `(term, inferred_read_deps)`.
pub fn parse_term_sexpr(src: &str) -> Result<(Term, Vec<ReadDep>), SexprError> {
    let sexprs = parse_sexprs(src)?;
    if sexprs.len() != 1 {
        return Err(SexprError::elab(format!(
            "expected 1 term S-expression, found {}",
            sexprs.len()
        )));
    }
    let mut ctx = ElabCtx::default();
    let term = ctx.elab_term(&sexprs[0])?;
    Ok((term, ctx.into_read_deps()))
}

// ============================================================================
// Clause, SpecDelta, ParentEdge & `(tx ...)` Parsing
// ============================================================================

/// Parse a full `(tx ...)` document (or bare list of clauses/parent edits) into `TxDocument`.
pub fn parse_tx_sexpr(src: &str) -> Result<TxDocument, SexprError> {
    let sexprs = parse_sexprs(src)?;
    if sexprs.is_empty() {
        return Err(SexprError::elab("empty transaction document"));
    }
    if sexprs.len() == 1
        && let Sexpr::List(items) = &sexprs[0]
        && matches!(items.first(), Some(Sexpr::Atom(a)) if a == "tx")
    {
        let mut doc = TxDocument {
            into: None,
            expect_base: None,
            author: None,
            message: None,
            delta: SpecDelta::default(),
        };
        for item in &items[1..] {
            if let Sexpr::List(sub) = item
                && let Some(Sexpr::Atom(tag)) = sub.first()
            {
                match tag.as_str() {
                    "into" => {
                        expect_len("into", sub, 2)?;
                        doc.into = Some(atom_or_str(&sub[1], "into target")?);
                        continue;
                    }
                    "expect-base" => {
                        expect_len("expect-base", sub, 2)?;
                        doc.expect_base = Some(atom_or_str(&sub[1], "expect-base hash")?);
                        continue;
                    }
                    "author" => {
                        expect_len("author", sub, 2)?;
                        doc.author = Some(atom_or_str(&sub[1], "author")?);
                        continue;
                    }
                    "message" => {
                        expect_len("message", sub, 2)?;
                        doc.message = Some(atom_or_str(&sub[1], "message")?);
                        continue;
                    }
                    _ => {}
                }
            }
            apply_delta_item(&mut doc.delta, item)?;
        }
        return Ok(doc);
    }

    // Bare list of clauses/delta items!
    let mut delta = SpecDelta::default();
    for item in &sexprs {
        apply_delta_item(&mut delta, item)?;
    }
    Ok(TxDocument {
        into: None,
        expect_base: None,
        author: None,
        message: None,
        delta,
    })
}

/// Parse a `SpecDelta` from S-expression items.
pub fn parse_delta_sexpr(src: &str) -> Result<SpecDelta, SexprError> {
    Ok(parse_tx_sexpr(src)?.delta)
}

/// Parse a declarative `*.META.mutant.*` specification:
/// - `(mutant (expect-qtt) <delta-items>...)`
/// - `(mutant (expect-proof <slot> ...) <delta-items>...)`
/// - `(mutant (expect-vc <proof-slot> "<vc-name>") <delta-items>...)`
/// - `(mutant <delta-items>...)` or bare `<delta-items>...` (`MutantExpect::AutoScoped`).
pub fn parse_mutant_sexpr(src: &str) -> Result<MutantSpec, SexprError> {
    let sexprs = parse_sexprs(src)?;
    if sexprs.is_empty() {
        return Err(SexprError::elab("empty mutant spec"));
    }
    if sexprs.len() == 1
        && let Sexpr::List(items) = &sexprs[0]
        && matches!(items.first(), Some(Sexpr::Atom(a)) if a == "mutant")
    {
        let mut expect = MutantExpect::AutoScoped;
        let mut delta = SpecDelta::default();
        for item in &items[1..] {
            if let Sexpr::List(sub) = item
                && let Some(Sexpr::Atom(tag)) = sub.first()
            {
                match tag.as_str() {
                    "expect-qtt" => {
                        expect_len("expect-qtt", sub, 1)?;
                        expect = MutantExpect::QttError;
                        continue;
                    }
                    "expect-proof" => {
                        if sub.len() < 2 {
                            return Err(SexprError::elab(
                                "`expect-proof` requires at least 1 proof slot path",
                            ));
                        }
                        let mut slots = Vec::with_capacity(sub.len() - 1);
                        for s in &sub[1..] {
                            slots.push(SlotPath::from_dotted(&atom_or_str(s, "proof slot")?));
                        }
                        expect = MutantExpect::ProofSlots(slots);
                        continue;
                    }
                    "expect-vc" => {
                        expect_len("expect-vc", sub, 3)?;
                        let proof_slot =
                            SlotPath::from_dotted(&atom_or_str(&sub[1], "proof slot")?);
                        let vc_name = atom_or_str(&sub[2], "vc name")?;
                        expect = MutantExpect::SpecificVc {
                            proof_slot,
                            vc_name,
                        };
                        continue;
                    }
                    _ => {}
                }
            }
            apply_delta_item(&mut delta, item)?;
        }
        return Ok(MutantSpec { expect, delta });
    }
    let mut delta = SpecDelta::default();
    for item in &sexprs {
        apply_delta_item(&mut delta, item)?;
    }
    Ok(MutantSpec {
        expect: MutantExpect::AutoScoped,
        delta,
    })
}

fn apply_delta_item(delta: &mut SpecDelta, item: &Sexpr) -> Result<(), SexprError> {
    let Sexpr::List(parts) = item else {
        return Err(SexprError::elab("delta item must be a list"));
    };
    let head = parts
        .first()
        .and_then(|s| match s {
            Sexpr::Atom(a) => Some(a.as_str()),
            _ => None,
        })
        .ok_or_else(|| SexprError::elab("delta item must start with a verb"))?;

    match head {
        "add-parent" => {
            delta.add_parents.push(parse_parent_edge(&parts[1..])?);
            Ok(())
        }
        "remove-parent" => {
            expect_len("remove-parent", parts, 2)?;
            delta.remove_parents.push(parse_spec_hash_atom(&parts[1])?);
            Ok(())
        }
        "replace-parents" => {
            let mut edges = Vec::new();
            for p in &parts[1..] {
                let Sexpr::List(ep) = p else {
                    return Err(SexprError::elab("`replace-parents` entries must be lists"));
                };
                edges.push(parse_parent_edge(ep)?);
            }
            delta.replace_parents = Some(edges);
            Ok(())
        }
        _ => {
            delta.clauses.push(parse_slot_clause(parts)?);
            Ok(())
        }
    }
}

fn parse_parent_edge(parts: &[Sexpr]) -> Result<ParentEdge, SexprError> {
    if parts.is_empty() {
        return Err(SexprError::elab("parent edge requires a target"));
    }
    let target = expect_atom(&parts[0], "parent target")?;
    let edge_map = if parts.len() == 1 {
        EdgeMap::identity()
    } else if parts.len() == 2 {
        parse_edge_map(&parts[1])?
    } else {
        return Err(SexprError::elab("parent edge takes at most one EdgeMap"));
    };
    if let Some(hex) = target.strip_prefix('@') {
        let d = Digest::from_hex(hex)
            .map_err(|_| SexprError::elab(format!("invalid SpecHash hex '{hex}'")))?;
        Ok(ParentEdge::Static {
            spec: SpecHash::from_digest(d),
            edge_map,
        })
    } else {
        let slot = target.strip_prefix("self.").unwrap_or(target);
        Ok(ParentEdge::LateBound {
            target_slot: SlotPath::from_dotted(slot),
            edge_map,
        })
    }
}

fn parse_edge_map(s: &Sexpr) -> Result<EdgeMap, SexprError> {
    let Sexpr::List(parts) = s else {
        return Err(SexprError::elab(
            "EdgeMap must be `(map ...)` or `(split (defs ...) (refs ...))`",
        ));
    };
    let head = expect_atom(
        parts
            .first()
            .ok_or_else(|| SexprError::elab("empty EdgeMap"))?,
        "EdgeMap tag",
    )?;
    match head {
        "map" => Ok(EdgeMap::unified(parse_path_map(&parts[1..])?)),
        "split" => {
            if parts.len() != 3 {
                return Err(SexprError::elab(
                    "`split` requires `(defs ...)` and `(refs ...)`",
                ));
            }
            let Sexpr::List(dp) = &parts[1] else {
                return Err(SexprError::elab("`split` expects `(defs ...)`"));
            };
            let Sexpr::List(rp) = &parts[2] else {
                return Err(SexprError::elab("`split` expects `(refs ...)`"));
            };
            if expect_atom(
                dp.first().ok_or_else(|| SexprError::elab("empty defs"))?,
                "defs",
            )? != "defs"
                || expect_atom(
                    rp.first().ok_or_else(|| SexprError::elab("empty refs"))?,
                    "refs",
                )? != "refs"
            {
                return Err(SexprError::elab(
                    "`split` requires `(defs ...)` and `(refs ...)`",
                ));
            }
            Ok(EdgeMap::split(
                parse_path_map(&dp[1..])?,
                parse_path_map(&rp[1..])?,
            ))
        }
        other => Err(SexprError::elab(format!("unknown EdgeMap '{other}'"))),
    }
}

fn parse_path_map(rules_src: &[Sexpr]) -> Result<PathMap, SexprError> {
    let mut rules = BTreeMap::new();
    for r in rules_src {
        let Sexpr::List(parts) = r else {
            return Err(SexprError::elab("PathMap rule must be `(rule lhs rhs)`"));
        };
        if parts.len() != 3 || expect_atom(&parts[0], "rule")? != "rule" {
            return Err(SexprError::elab("PathMap rule must be `(rule lhs rhs)`"));
        }
        let lhs = parse_prefix_pattern(&parts[1])?;
        let rhs = match &parts[2] {
            Sexpr::Atom(a) if a == "forbid" || a == "none" => None,
            other => Some(parse_prefix_pattern(other)?),
        };
        rules.insert(lhs, rhs);
    }
    PathMap::from_rules(rules).map_err(SexprError::elab)
}

fn parse_prefix_pattern(s: &Sexpr) -> Result<Vec<String>, SexprError> {
    let raw = atom_or_str(s, "prefix pattern")?;
    if raw.is_empty() || raw == "*" {
        return Ok(vec![]);
    }
    if let Some(stem) = raw.strip_suffix('.') {
        let mut segs: Vec<String> = if stem.is_empty() {
            vec![]
        } else {
            stem.split('.').map(String::from).collect()
        };
        segs.push(String::new()); // exact leaf marker `""`!
        Ok(segs)
    } else {
        Ok(raw.split('.').map(String::from).collect())
    }
}

fn parse_slot_clause(parts: &[Sexpr]) -> Result<SlotClause, SexprError> {
    if parts.len() < 3 {
        return Err(SexprError::elab("slot clause too short"));
    }
    let verb = expect_atom(&parts[0], "clause verb")?;
    let path = SlotPath::from_dotted(expect_atom(&parts[1], "slot path")?);
    let rest = &parts[2..];

    let kind = match verb {
        "abstract" => {
            if rest.len() != 2 || !matches!(&rest[0], Sexpr::Atom(a) if a == ":") {
                return Err(SexprError::elab(
                    "`abstract` syntax: `(abstract path : Contract)`",
                ));
            }
            let mut ctx = ElabCtx::default();
            let contract = ctx.elab_term(&rest[1])?;
            ClauseKind::Abstract { contract }
        }
        "introduce" => {
            let (contract, body, _) = parse_contract_and_body(rest, true)?;
            ClauseKind::Introduce {
                contract: contract.unwrap(),
                body,
            }
        }
        "replace" => {
            let (contract, body, _) = parse_contract_and_body(rest, true)?;
            ClauseKind::Replace {
                contract: contract.unwrap(),
                body,
            }
        }
        "default" => {
            let (contract, body, _) = parse_contract_and_body(rest, false)?;
            ClauseKind::Default { contract, body }
        }
        "override" => {
            let (contract, body, uses_base) = parse_contract_and_body(rest, false)?;
            ClauseKind::Override {
                contract,
                body,
                uses_base,
            }
        }
        "extend" => {
            let mut sub = SpecDelta::default();
            for item in rest {
                apply_delta_item(&mut sub, item)?;
            }
            ClauseKind::Extend(sub)
        }
        "data" => {
            // `(data Name ((m p : T) ...) (Ctor0 FieldTy0 ...) (Ctor1 ...))`
            let Sexpr::List(param_items) = rest
                .first()
                .ok_or_else(|| SexprError::elab("`data` expects parameter list `(...)`"))?
            else {
                return Err(SexprError::elab("`data` parameters must be a list"));
            };
            let mut ctx = ElabCtx::default();
            let mut params = Vec::with_capacity(param_items.len());
            for p in param_items {
                let (m, pname, pty) = ctx.parse_typed_binder(p)?;
                ctx.locals.push(pname);
                params.push((m, pty));
            }
            let mut ctors = Vec::with_capacity(rest.len().saturating_sub(1));
            for c_sexpr in &rest[1..] {
                let Sexpr::List(cparts) = c_sexpr else {
                    return Err(SexprError::elab(
                        "`data` constructor must be `(CtorName FieldTy...)`",
                    ));
                };
                let cname = expect_atom(
                    cparts
                        .first()
                        .ok_or_else(|| SexprError::elab("empty constructor"))?,
                    "constructor name",
                )?
                .to_string();
                let mut fields = Vec::with_capacity(cparts.len() - 1);
                for f in &cparts[1..] {
                    let (fm, fty) = match f {
                        Sexpr::List(pair) if pair.len() == 2 => {
                            if let Ok(m) = parse_usage_sexpr(&pair[0]) {
                                (m, ctx.elab_term(&pair[1])?)
                            } else {
                                (Usage::Many, ctx.elab_term(f)?)
                            }
                        }
                        _ => (Usage::Many, ctx.elab_term(f)?),
                    };
                    fields.push((fm, fty));
                }
                ctors.push(CtorDecl {
                    name: cname,
                    fields,
                });
            }
            ClauseKind::Introduce {
                contract: Term::Type(0),
                body: SlotBody::data_decl(params, ctors),
            }
        }
        other => return Err(SexprError::elab(format!("unknown clause verb '{other}'"))),
    };
    Ok(SlotClause::new(path, kind))
}

fn parse_contract_and_body(
    rest: &[Sexpr],
    require_contract: bool,
) -> Result<(Option<Term>, SlotBody, bool), SexprError> {
    let (contract_sexpr, body_sexpr) = match rest {
        [Sexpr::Atom(c), cty, Sexpr::Atom(eq), body] if c == ":" && eq == "=" => (Some(cty), body),
        [Sexpr::Atom(eq), body] if eq == "=" && !require_contract => (None, body),
        _ => {
            return Err(SexprError::elab(if require_contract {
                "expected `: <Contract> = <Body>`"
            } else {
                "expected `[: <Contract>] = <Body>`"
            }));
        }
    };

    let mut ctx = ElabCtx::default();
    let contract = match contract_sexpr {
        Some(cs) => Some(ctx.elab_term(cs)?),
        None => None,
    };

    // Check for nested `(object ...)` body!
    if let Sexpr::List(items) = body_sexpr
        && matches!(items.first(), Some(Sexpr::Atom(a)) if a == "object")
    {
        let mut node = SpecNode::new();
        for item in &items[1..] {
            let Sexpr::List(sub) = item else {
                return Err(SexprError::elab("`object` entry must be a list"));
            };
            let tag = expect_atom(
                sub.first()
                    .ok_or_else(|| SexprError::elab("empty object entry"))?,
                "object entry",
            )?;
            if tag == "parent" || tag == "add-parent" {
                node.parents.push(parse_parent_edge(&sub[1..])?);
            } else {
                node.clauses.push(parse_slot_clause(sub)?);
            }
        }
        return Ok((contract, SlotBody::NestedSpec(node), false));
    }

    let term = ctx.elab_term(body_sexpr)?;
    let deps = ctx.into_read_deps();
    let uses_base = deps
        .iter()
        .any(|d| matches!(d, ReadDep::BaseInterface(_) | ReadDep::BaseImpl(_)));
    Ok((contract, SlotBody::Term { term, deps }, uses_base))
}

// ============================================================================
// Lossless Canonical S-Expression Printer
// ============================================================================

/// Print any `Term` back to lossless canonical S-expression source.
///
/// `known_slots` disambiguates object slots (`self.<p>`) from builtin globals (`array_tabulate`).
pub fn print_term(
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
    base_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
) -> String {
    let mut locals = Vec::new();
    let mut out = String::new();
    fmt_term(
        term,
        &mut locals,
        impl_deps,
        base_impl_deps,
        known_slots,
        &mut out,
    );
    out
}

fn fmt_term(
    term: &Term,
    locals: &mut Vec<String>,
    impl_deps: &BTreeSet<SlotPath>,
    base_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    out: &mut String,
) {
    match term {
        Term::Type(u) => out.push_str(&format!("(Type {u})")),
        Term::Prop => out.push_str("Prop"),
        Term::UnitTy => out.push_str("Unit"),
        Term::UnitVal => out.push_str("()"),
        Term::BoolTy => out.push_str("Bool"),
        Term::BoolVal(b) => out.push_str(if *b { "true" } else { "false" }),
        Term::IntTy(k) => out.push_str(k.name()),
        Term::IntVal(k, v) => {
            if *k == IntKind::U64 {
                out.push_str(&format!("{v}"));
            } else if k.is_signed() {
                out.push_str(&format!(
                    "({} {})",
                    k.name().to_ascii_lowercase(),
                    k.as_i64(*v)
                ));
            } else {
                out.push_str(&format!(
                    "({} {})",
                    k.name().to_ascii_lowercase(),
                    k.normalize(*v)
                ));
            }
        }
        Term::StrTy => out.push_str("Str"),
        Term::StrVal(s) => out.push_str(&escape_str(s)),
        Term::BytesTy => out.push_str("Bytes"),
        Term::BytesVal(b) => {
            out.push_str("#x\"");
            for byte in b {
                out.push_str(&format!("{byte:02x}"));
            }
            out.push('"');
        }
        Term::Var(idx) => {
            if let Some(pos) = locals.len().checked_sub(1 + *idx) {
                out.push_str(&locals[pos]);
            } else {
                out.push_str(&format!("#{idx}"));
            }
        }
        Term::Global(name) => {
            if let Some(rest) = name.strip_prefix("@base.") {
                let sp = SlotPath::from_dotted(rest);
                if base_impl_deps.contains(&sp) {
                    out.push_str(&format!("(unfold {name})"));
                } else {
                    out.push_str(name);
                }
            } else {
                let sp = SlotPath::from_dotted(name);
                if impl_deps.contains(&sp) {
                    out.push_str(&format!("(unfold self.{name})"));
                } else if known_slots.contains(&sp) {
                    out.push_str(&format!("self.{name}"));
                } else {
                    out.push_str(name);
                }
            }
        }
        Term::Pi {
            mult,
            param_ty,
            body_ty,
        } => {
            let name = format!("x{}", locals.len());
            out.push_str(&format!("(pi ({} {name} : ", fmt_usage(*mult)));
            fmt_term(
                param_ty,
                locals,
                impl_deps,
                base_impl_deps,
                known_slots,
                out,
            );
            out.push_str(") ");
            locals.push(name);
            fmt_term(body_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            out.push(')');
        }
        Term::Lam {
            mult,
            param_ty,
            body,
        } => {
            let name = format!("x{}", locals.len());
            out.push_str(&format!("(lam ({} {name} : ", fmt_usage(*mult)));
            fmt_term(
                param_ty,
                locals,
                impl_deps,
                base_impl_deps,
                known_slots,
                out,
            );
            out.push_str(") ");
            locals.push(name);
            fmt_term(body, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            out.push(')');
        }
        Term::App { .. } => {
            let mut spine = Vec::new();
            let mut head = term;
            while let Term::App { fun, arg } = head {
                spine.push(arg);
                head = fun;
            }
            spine.reverse();
            out.push('(');
            fmt_term(head, locals, impl_deps, base_impl_deps, known_slots, out);
            for a in spine {
                out.push(' ');
                fmt_term(a, locals, impl_deps, base_impl_deps, known_slots, out);
            }
            out.push(')');
        }
        Term::Let {
            mult,
            ty,
            val,
            body,
        } => {
            let name = format!("x{}", locals.len());
            out.push_str(&format!("(let ({} {name} : ", fmt_usage(*mult)));
            fmt_term(ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(") ");
            fmt_term(val, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            locals.push(name);
            fmt_term(body, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            out.push(')');
        }
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => {
            let name = format!("x{}", locals.len());
            out.push_str(&format!("(sigma ({} {name} : ", fmt_usage(*fst_mult)));
            fmt_term(fst_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(") ");
            locals.push(name);
            fmt_term(snd_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            out.push(')');
        }
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => {
            out.push_str(&format!("(pair ({} ", fmt_usage(*fst_mult)));
            fmt_term(fst, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(") ");
            fmt_term(snd, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(" : ");
            fmt_term(
                sigma_ty,
                locals,
                impl_deps,
                base_impl_deps,
                known_slots,
                out,
            );
            out.push(')');
        }
        Term::LetPair { pair, body } => {
            let a = format!("x{}", locals.len());
            let b = format!("x{}", locals.len() + 1);
            out.push_str(&format!("(let-pair ({a} {b}) "));
            fmt_term(pair, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            locals.push(a);
            locals.push(b);
            fmt_term(body, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            locals.pop();
            out.push(')');
        }
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            out.push_str("(if ");
            fmt_term(cond, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(then_br, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(else_br, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::PrimOp { op, args } => {
            out.push('(');
            out.push_str(&fmt_prim_op(*op));
            for a in args {
                out.push(' ');
                fmt_term(a, locals, impl_deps, base_impl_deps, known_slots, out);
            }
            out.push(')');
        }
        Term::RecordTy(fields) => {
            out.push_str("(Record");
            for (k, v) in fields {
                out.push_str(&format!(" ({k} "));
                fmt_term(v, locals, impl_deps, base_impl_deps, known_slots, out);
                out.push(')');
            }
            out.push(')');
        }
        Term::RecordVal(fields) => {
            out.push_str("(record");
            for (k, v) in fields {
                out.push_str(&format!(" ({k} "));
                fmt_term(v, locals, impl_deps, base_impl_deps, known_slots, out);
                out.push(')');
            }
            out.push(')');
        }
        Term::Proj { expr, field } => {
            out.push_str("(proj ");
            fmt_term(expr, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(&format!(" {field})"));
        }
        Term::ArrayTy { len, elem_ty } => {
            out.push_str("(Array ");
            fmt_term(len, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(elem_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::LazyTy(inner) => {
            out.push_str("(Lazy ");
            fmt_term(inner, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::LazyVal(inner) => {
            out.push_str("(lazy ");
            fmt_term(inner, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::Force(expr) => {
            out.push_str("(force ");
            fmt_term(expr, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::IsFlat(ty) => {
            out.push_str("(IsFlat ");
            fmt_term(ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::FlatProof(ty) => {
            out.push_str("(flat-proof ");
            fmt_term(ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::DataTy { name, args } => {
            out.push_str(&format!("(Data {name}"));
            for a in args {
                out.push(' ');
                fmt_term(a, locals, impl_deps, base_impl_deps, known_slots, out);
            }
            out.push(')');
        }
        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            out.push_str(&format!("(ctor {data_name} {ctor_idx} ("));
            for (i, ta) in type_args.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                fmt_term(ta, locals, impl_deps, base_impl_deps, known_slots, out);
            }
            out.push(')');
            for f in fields {
                out.push(' ');
                fmt_term(f, locals, impl_deps, base_impl_deps, known_slots, out);
            }
            out.push(')');
        }
        Term::Match {
            scrutinee,
            ret_ty,
            arms,
        } => {
            out.push_str("(match ");
            fmt_term(
                scrutinee,
                locals,
                impl_deps,
                base_impl_deps,
                known_slots,
                out,
            );
            out.push(' ');
            fmt_term(ret_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            for arm in arms {
                out.push_str(&format!(" (arm {} (", arm.ctor_idx));
                let base_n = locals.len();
                for i in 0..arm.field_count {
                    if i > 0 {
                        out.push(' ');
                    }
                    let vn = format!("x{}", base_n + i);
                    out.push_str(&vn);
                    locals.push(vn);
                }
                out.push_str(") ");
                fmt_term(
                    &arm.body,
                    locals,
                    impl_deps,
                    base_impl_deps,
                    known_slots,
                    out,
                );
                for _ in 0..arm.field_count {
                    locals.pop();
                }
                out.push(')');
            }
            out.push(')');
        }
        Term::Rec {
            mult,
            arg_ty,
            ret_ty,
            body,
        } => {
            let self_n = format!("r{}", locals.len());
            let arg_n = format!("x{}", locals.len() + 1);
            out.push_str(&format!("(rec ({} {self_n} {arg_n} : ", fmt_usage(*mult)));
            fmt_term(arg_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push_str(") -> ");
            locals.push(arg_n.clone());
            fmt_term(ret_ty, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            out.push(' ');
            locals.push(self_n);
            locals.push(arg_n);
            fmt_term(body, locals, impl_deps, base_impl_deps, known_slots, out);
            locals.pop();
            locals.pop();
            out.push(')');
        }
        Term::Eq { ty, lhs, rhs } => {
            out.push_str("(Eq ");
            fmt_term(ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(lhs, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(rhs, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
        Term::Refl { ty, val } => {
            out.push_str("(refl ");
            fmt_term(ty, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(' ');
            fmt_term(val, locals, impl_deps, base_impl_deps, known_slots, out);
            out.push(')');
        }
    }
}

/// Render one resolved slot into canonical S-expression source (`glam view --src <ref> <slot>`).
pub fn print_resolved_slot(
    path: &SlotPath,
    slot: &ResolvedSlot,
    known_slots: &BTreeSet<SlotPath>,
) -> String {
    let empty = BTreeSet::new();
    match slot {
        ResolvedSlot::Abstract { contract, .. } => format!(
            "(abstract {} : {})",
            path.to_dotted(),
            print_term(contract, &empty, &empty, known_slots)
        ),
        ResolvedSlot::Term {
            contract, layers, ..
        } => {
            let mut out = String::new();
            for (i, layer) in layers.iter().enumerate() {
                let mut impl_deps = BTreeSet::new();
                let mut base_impl_deps = BTreeSet::new();
                for d in &layer.deps {
                    match d {
                        ReadDep::Impl(p) => {
                            impl_deps.insert(p.clone());
                        }
                        ReadDep::BaseImpl(p) => {
                            base_impl_deps.insert(p.clone());
                        }
                        _ => {}
                    }
                }
                let contract_s = print_term(contract, &impl_deps, &base_impl_deps, known_slots);
                let body_s = print_term(&layer.term, &impl_deps, &base_impl_deps, known_slots);
                if i > 0 {
                    out.push('\n');
                }
                if i == 0 {
                    out.push_str(&format!(
                        "(introduce {} : {} = {})",
                        path.to_dotted(),
                        contract_s,
                        body_s
                    ));
                } else {
                    out.push_str(&format!("(override {} = {})", path.to_dotted(), body_s));
                }
            }
            out
        }
        ResolvedSlot::NestedObject { object, .. } => {
            let nested = print_resolved_object(object);
            let indented: String = nested.lines().map(|l| format!("  {l}\n")).collect();
            format!(
                "(introduce {} : (Type 0) = (object\n{}))",
                path.to_dotted(),
                indented.trim_end()
            )
        }
        ResolvedSlot::DataDecl { params, ctors, .. } => {
            let mut locals = Vec::new();
            let mut out = format!("(data {} (", path.to_dotted());
            for (i, (u, ty)) in params.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                let pname = format!("p{i}");
                out.push_str(&format!("({} {pname} : ", fmt_usage(*u)));
                fmt_term(ty, &mut locals, &empty, &empty, known_slots, &mut out);
                out.push(')');
                locals.push(pname);
            }
            out.push(')');
            for c in ctors {
                out.push_str(&format!(" ({}", c.name));
                for (u, fty) in &c.fields {
                    out.push(' ');
                    if *u == Usage::Many {
                        fmt_term(fty, &mut locals, &empty, &empty, known_slots, &mut out);
                    } else {
                        out.push_str(&format!("({} ", fmt_usage(*u)));
                        fmt_term(fty, &mut locals, &empty, &empty, known_slots, &mut out);
                        out.push(')');
                    }
                }
                out.push(')');
            }
            out.push(')');
            out
        }
    }
}

/// Render an entire `ResolvedObject` into canonical S-expression source (`glam view --src`).
pub fn print_resolved_object(obj: &ResolvedObject) -> String {
    let known: BTreeSet<SlotPath> = obj.slots.keys().cloned().collect();
    let mut lines = Vec::new();
    for (p, slot) in &obj.slots {
        lines.push(print_resolved_slot(p, slot, &known));
    }
    lines.join("\n")
}

// ============================================================================
// Helpers
// ============================================================================

fn expect_len(name: &str, items: &[Sexpr], n: usize) -> Result<(), SexprError> {
    if items.len() != n {
        return Err(SexprError::elab(format!(
            "`{name}` expects {} arguments, got {}",
            n - 1,
            items.len() - 1
        )));
    }
    Ok(())
}

fn expect_atom<'a>(s: &'a Sexpr, what: &str) -> Result<&'a str, SexprError> {
    match s {
        Sexpr::Atom(a) => Ok(a.as_str()),
        _ => Err(SexprError::elab(format!("expected symbol for {what}"))),
    }
}

fn atom_or_str(s: &Sexpr, what: &str) -> Result<String, SexprError> {
    match s {
        Sexpr::Atom(a) | Sexpr::Str(a) => Ok(a.clone()),
        _ => Err(SexprError::elab(format!(
            "expected symbol or string for {what}"
        ))),
    }
}

fn parse_usage_sexpr(s: &Sexpr) -> Result<Usage, SexprError> {
    let a = expect_atom(s, "multiplicity")?;
    match a {
        "0" | "zero" => Ok(Usage::Zero),
        "1" | "one" => Ok(Usage::One),
        "ω" | "w" | "many" | "*" => Ok(Usage::Many),
        other => Err(SexprError::elab(format!(
            "invalid multiplicity '{other}' (expected 0, 1, or ω/w)"
        ))),
    }
}

fn fmt_usage(u: Usage) -> &'static str {
    match u {
        Usage::Zero => "0",
        Usage::One => "1",
        Usage::Many => "w",
    }
}

fn parse_spec_hash_atom(s: &Sexpr) -> Result<SpecHash, SexprError> {
    let a = expect_atom(s, "SpecHash")?;
    let hex = a.strip_prefix('@').unwrap_or(a);
    let d =
        Digest::from_hex(hex).map_err(|_| SexprError::elab(format!("invalid SpecHash '{a}'")))?;
    Ok(SpecHash::from_digest(d))
}

fn parse_int_kind_lower(s: &str) -> Option<IntKind> {
    match s {
        "u8" => Some(IntKind::U8),
        "u16" => Some(IntKind::U16),
        "u32" => Some(IntKind::U32),
        "u64" => Some(IntKind::U64),
        "i8" => Some(IntKind::I8),
        "i16" => Some(IntKind::I16),
        "i32" => Some(IntKind::I32),
        "i64" => Some(IntKind::I64),
        _ => None,
    }
}

fn parse_u64_str(s: &str) -> Result<u64, SexprError> {
    let clean: String = s.chars().filter(|&c| c != '_').collect();
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else if let Some(bin) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        u64::from_str_radix(bin, 2)
    } else {
        clean.parse::<u64>()
    }
    .map_err(|_| SexprError::elab(format!("invalid unsigned integer '{s}'")))
}

fn parse_u64_expr(s: &Sexpr) -> Result<u64, SexprError> {
    parse_u64_str(expect_atom(s, "integer")?)
}

fn parse_signed_or_unsigned(s: &Sexpr, k: IntKind) -> Result<u64, SexprError> {
    let a = expect_atom(s, "integer literal")?;
    if let Some(rest) = a.strip_prefix('-') {
        let mag = parse_u64_str(rest)?;
        let neg = (mag as i128).wrapping_neg() as u64;
        Ok(k.normalize(neg))
    } else {
        Ok(k.normalize(parse_u64_str(a)?))
    }
}

fn try_parse_int_atom(a: &str) -> Option<Term> {
    // Check explicit type suffixes like `0x33u32`, `16u64`, `-16i32`, `0x7fu8`.
    for (suffix, kind) in [
        ("u64", IntKind::U64),
        ("u32", IntKind::U32),
        ("u16", IntKind::U16),
        ("u8", IntKind::U8),
        ("i64", IntKind::I64),
        ("i32", IntKind::I32),
        ("i16", IntKind::I16),
        ("i8", IntKind::I8),
    ] {
        if let Some(stem) = a.strip_suffix(suffix)
            && !stem.is_empty()
            && let Ok(v) = parse_signed_or_unsigned(&Sexpr::Atom(stem.to_string()), kind)
        {
            return Some(Term::IntVal(kind, v));
        }
    }
    // Bare decimal/hex/bin unsigned literal -> `U64`.
    if a.starts_with(|c: char| c.is_ascii_digit())
        && let Ok(v) = parse_u64_str(a)
    {
        return Some(Term::u64_val(v));
    }
    None
}

fn try_parse_prim_op(name: &str) -> Option<PrimOp> {
    match name {
        "not" | "bool-not" => return Some(PrimOp::BoolNot),
        "and" | "bool-and" => return Some(PrimOp::BoolAnd),
        "or" | "bool-or" => return Some(PrimOp::BoolOr),
        "str-from-u64" => return Some(PrimOp::StrFromU64),
        "bytes-len" => return Some(PrimOp::BytesLen),
        _ => {}
    }
    if let Some(rest) = name
        .strip_prefix("bytes-push-")
        .or_else(|| name.strip_prefix("bytes-push-le."))
        && let Some(k) = parse_int_kind_lower(rest)
    {
        return Some(PrimOp::BytesPushLe(k));
    }
    if let Some(rest) = name.strip_prefix("cast.")
        && let Some((f, t)) = rest.split_once('.')
        && let (Some(from), Some(to)) = (parse_int_kind_lower(f), parse_int_kind_lower(t))
    {
        return Some(PrimOp::IntCast { from, to });
    }
    let (op_name, kind_s) = name.split_once('.')?;
    let k = parse_int_kind_lower(kind_s)?;
    match op_name {
        "add" => Some(PrimOp::IntAdd(k)),
        "sub" => Some(PrimOp::IntSub(k)),
        "mul" => Some(PrimOp::IntMul(k)),
        "div" => Some(PrimOp::IntDiv(k)),
        "rem" => Some(PrimOp::IntRem(k)),
        "and" => Some(PrimOp::IntAnd(k)),
        "or" => Some(PrimOp::IntOr(k)),
        "xor" => Some(PrimOp::IntXor(k)),
        "shl" => Some(PrimOp::IntShl(k)),
        "shr" => Some(PrimOp::IntShr(k)),
        "eq" => Some(PrimOp::IntEq(k)),
        "ne" => Some(PrimOp::IntNe(k)),
        "lt" => Some(PrimOp::IntLt(k)),
        "le" => Some(PrimOp::IntLe(k)),
        _ => None,
    }
}

fn fmt_prim_op(op: PrimOp) -> String {
    let k = |ik: IntKind| ik.name().to_ascii_lowercase();
    match op {
        PrimOp::IntAdd(ik) => format!("add.{}", k(ik)),
        PrimOp::IntSub(ik) => format!("sub.{}", k(ik)),
        PrimOp::IntMul(ik) => format!("mul.{}", k(ik)),
        PrimOp::IntDiv(ik) => format!("div.{}", k(ik)),
        PrimOp::IntRem(ik) => format!("rem.{}", k(ik)),
        PrimOp::IntAnd(ik) => format!("and.{}", k(ik)),
        PrimOp::IntOr(ik) => format!("or.{}", k(ik)),
        PrimOp::IntXor(ik) => format!("xor.{}", k(ik)),
        PrimOp::IntShl(ik) => format!("shl.{}", k(ik)),
        PrimOp::IntShr(ik) => format!("shr.{}", k(ik)),
        PrimOp::IntEq(ik) => format!("eq.{}", k(ik)),
        PrimOp::IntNe(ik) => format!("ne.{}", k(ik)),
        PrimOp::IntLt(ik) => format!("lt.{}", k(ik)),
        PrimOp::IntLe(ik) => format!("le.{}", k(ik)),
        PrimOp::IntCast { from, to } => format!("cast.{}.{}", k(from), k(to)),
        PrimOp::BoolNot => "not".into(),
        PrimOp::BoolAnd => "and".into(),
        PrimOp::BoolOr => "or".into(),
        PrimOp::StrConcat => "str-concat".into(),
        PrimOp::StrFromU64 => "str-from-u64".into(),
        PrimOp::BytesLen => "bytes-len".into(),
        PrimOp::BytesConcat => "bytes-concat".into(),
        PrimOp::BytesPushLe(ik) => format!("bytes-push-{}", k(ik)),
    }
}

fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CheckCache, SpecStore, check_object};
    use glam_kernel::Env;

    #[test]
    fn sexpr_auto_read_deps_unfold_linear_seq_and_lossless_roundtrip() {
        let tx_src = r#"
            ; Canonical glam transaction with named binders, auto ReadDeps, unfold, and linear seq!
            (tx (into main/wip/test)
                (expect-base blake3-256:0000)
                (author "agent-1")
                (message "add verified helper")
              (introduce abi.stack_align : U64 = 16)
              (introduce step_add : (-> (1 U64) (w U64) U64) =
                (lam ((1 c : U64) (w d : U64)) (add.u64 c d)))
              (introduce linear_pipe : (-> (1 U64) U64) =
                (lam (1 c : U64)
                  (seq (&c : U64)
                    (self.step_add (unfold self.abi.stack_align))
                    (self.step_add 4))))
              (introduce META.doc.summary : Str =
                (str-concat "align=" (str-from-u64 self.abi.stack_align)))
              (introduce magic : Bytes = #x"7f454c46"))
        "#;

        let doc = parse_tx_sexpr(tx_src).expect("parse tx");
        assert_eq!(doc.into.as_deref(), Some("main/wip/test"));
        assert_eq!(doc.expect_base.as_deref(), Some("blake3-256:0000"));
        assert_eq!(doc.author.as_deref(), Some("agent-1"));
        assert_eq!(doc.message.as_deref(), Some("add verified helper"));
        assert_eq!(doc.delta.clauses.len(), 5);

        // Verify auto-inferred `ReadDep`s on `linear_pipe`:
        // `self.step_add` -> `Interface`, `(unfold self.abi.stack_align)` -> `Impl`!
        let ClauseKind::Introduce {
            body: SlotBody::Term { deps, .. },
            ..
        } = &doc.delta.clauses[2].kind
        else {
            panic!("expected linear_pipe term");
        };
        assert!(deps.contains(&ReadDep::Interface(SlotPath::single("step_add"))));
        assert!(deps.contains(&ReadDep::Impl(SlotPath::new(["abi", "stack_align"]))));

        // Typecheck the entire parsed object in `glam-kernel` (including QTT linear `seq`!)
        let mut store = SpecStore::new();
        let mut spec = SpecNode::new();
        spec.clauses = doc.delta.clauses;
        let root = store.insert(spec);
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), root)
            .expect("S-expr elaborated object QTT-checks cleanly!");
        assert_eq!(rep.checked_slots, 5);

        // Lossless print -> re-parse roundtrip MUST yield identical `Term`s and `ReadDep`s!
        let printed = print_resolved_object(&rep.resolved);
        let reparsed = parse_delta_sexpr(&printed).expect("reparse printed object");
        assert_eq!(reparsed.clauses.len(), 5);

        let mut store2 = SpecStore::new();
        let mut spec2 = SpecNode::new();
        spec2.clauses = reparsed.clauses;
        let root2 = store2.insert(spec2);
        let mut cache2 = CheckCache::new();
        let rep2 = check_object(&mut store2, &mut cache2, &Env::new(), root2)
            .expect("reparsed printed object QTT-checks cleanly!");
        for (p, s1) in &rep.resolved.slots {
            let s2 = &rep2.resolved.slots[p];
            assert_eq!(
                s1.interface_hash(),
                s2.interface_hash(),
                "interface hash drift on {p}"
            );
            assert_eq!(s1.impl_hash(), s2.impl_hash(), "impl hash drift on {p}");
        }
    }

    #[test]
    fn sexpr_user_data_decl_and_lossless_roundtrip() {
        let src = r#"
            (tx (author "test") (message "user-declared inductive data")
              (data Expr ()
                (Const U64)
                (Add (Data Expr) (Data Expr)))
              (introduce e : (Data Expr) =
                (ctor Expr 1 () (ctor Expr 0 () 19) (ctor Expr 0 () 23))))
        "#;
        let doc = parse_tx_sexpr(src).expect("parse data tx");
        let mut store = SpecStore::new();
        let mut spec = SpecNode::new();
        spec.clauses = doc.delta.clauses;
        let root = store.insert(spec);
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), root)
            .expect("user-declared (data ...) QTT-checks cleanly");
        assert_eq!(rep.checked_slots, 1);

        let printed = print_resolved_object(&rep.resolved);
        assert!(printed.contains("(data Expr () (Const U64) (Add (Data Expr) (Data Expr)))"));
        let reparsed = parse_delta_sexpr(&printed).expect("reparse printed data decl");
        let mut store2 = SpecStore::new();
        let mut spec2 = SpecNode::new();
        spec2.clauses = reparsed.clauses;
        let root2 = store2.insert(spec2);
        let mut cache2 = CheckCache::new();
        let rep2 = check_object(&mut store2, &mut cache2, &Env::new(), root2)
            .expect("reparsed (data ...) QTT-checks cleanly");
        assert_eq!(
            rep.resolved.slots[&SlotPath::single("Expr")].interface_hash(),
            rep2.resolved.slots[&SlotPath::single("Expr")].interface_hash()
        );
    }
}
