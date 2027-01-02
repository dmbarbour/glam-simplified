//! Canonical zero-dependency S-expression authoring parser, QTT-sigil elaborator,
//! and lossless canonical printer (`docs/AuthoringAndSpecs.md`).
//!
//! Context-free sigil grammar:
//! - `:name`       — reserved builtin keyword, core type, or `PrimOp` (`:lam`, `:let`, `:U64`, `:u64.add.wrap`, `:with`, ...)
//! - `$name`       — local variable, unrestricted `ω` (`Usage::Many`), **shadowing forbidden**
//! - `!name`       — local variable, linear `1` (`Usage::One`), **shadowing allowed** (cursor rebinding!)
//! - `~name`       — local variable, erased `0` (`Usage::Zero`), **shadowing forbidden**
//! - `.`           — current prefix-object itself (`final`, `depth = 0`, `path = []`)
//! - `foo`, `a.b`  — `final` slot at current prefix (`depth = 0`)
//! - `_foo`, `_a`  — `prior` layer of slot at current prefix (`depth = 0`)
//! - `^foo`, `^^a` — `final` slot `1, 2, ...` prefix levels up (`depth = 1, 2, ...`)
//! - `^_foo`       — `prior` layer `1, ...` prefix levels up
//! - `@<alg>:<hex>` — crypto-agile content-addressed `SpecHash` (e.g. `@blake3-256:<64-hex>`)

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use glam_hash::SpecHash;
use glam_kernel::{
    ArithOp, BuiltinId, CtorDecl, GlobalKey, IntKind, PrimOp, ResourceMode, Sort, Term, Usage,
};

use crate::ast::{ObjCtorRef, ObjNamedMatchArm, ObjTerm, SchemaRef, SlotRef};
use crate::path::{EdgeMap, PathMap, SlotPath};
use crate::resolve::{ResolvedObject, ResolvedSlot};
use crate::spec::{ClauseKind, ParentEdge, ReadDep, SlotBody, SlotClause, SpecDelta};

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

/// Raw parsed S-expression node (with iterative `Drop` so 4000-deep trees never overflow the stack).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sexpr {
    Atom(String),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Sexpr>),
}

impl Drop for Sexpr {
    fn drop(&mut self) {
        let Sexpr::List(children) = self else {
            return;
        };
        if children.is_empty() {
            return;
        }
        let mut stack: Vec<Sexpr> = std::mem::take(children);
        while let Some(mut node) = stack.pop() {
            if let Sexpr::List(ref mut sub) = node {
                stack.append(sub);
            }
        }
    }
}

/// Parsed `(:tx ...)` transaction document for `glam tx`.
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

/// Parsed declarative law mutant (`(:mutant [(:expect-...)] <delta-items>...)` or bare delta).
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
        let stripped = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self {
            bytes: stripped.as_bytes(),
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
        let mut stack: Vec<(Vec<Sexpr>, usize, usize)> = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let (line, col) = (self.line, self.col);
            let Some(b) = self.peek() else {
                return match stack.pop() {
                    Some((_, open_line, open_col)) => {
                        Err(SexprError::new("unterminated '('", open_line, open_col))
                    }
                    None => Err(SexprError::new("unexpected EOF", line, col)),
                };
            };
            let node = match b {
                b'(' => {
                    self.bump();
                    stack.push((Vec::new(), line, col));
                    continue;
                }
                b')' => {
                    self.bump();
                    let Some((items, _, _)) = stack.pop() else {
                        return Err(SexprError::new("unexpected ')'", line, col));
                    };
                    Sexpr::List(items)
                }
                b'"' => Sexpr::Str(self.parse_string()?),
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
                    Sexpr::Bytes(bytes)
                }
                _ => {
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_whitespace()
                            || c == b'('
                            || c == b')'
                            || c == b';'
                            || c == b'"'
                        {
                            break;
                        }
                        if c < 0x20 || c == 0x7f {
                            return Err(SexprError::new(
                                format!("unexpected control byte 0x{c:02x} in atom"),
                                self.line,
                                self.col,
                            ));
                        }
                        self.bump();
                    }
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| SexprError::new("invalid UTF-8 atom", line, col))?;
                    Sexpr::Atom(s.to_string())
                }
            };
            if let Some((parent, _, _)) = stack.last_mut() {
                parent.push(node);
            } else {
                return Ok(node);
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
// Local Variable Sigils & Slot Reference Parsing
// ============================================================================

/// Parse a local variable atom carrying its QTT multiplicity sigil:
/// - `$name` -> `(Usage::Many, "$name")` (unrestricted `ω`, no shadowing)
/// - `!name` -> `(Usage::One, "!name")`  (linear `1`, shadowing allowed)
/// - `~name` -> `(Usage::Zero, "~name")` (erased `0`, no shadowing)
/// - `&name` -> `(Usage::Many, "&name")` (scoped read-only borrow `ω`, no shadowing)
fn parse_local_sigil(atom: &str) -> Result<(Usage, String), SexprError> {
    if let Some(rest) = atom.strip_prefix('$') {
        if rest.is_empty() || rest.contains('.') {
            return Err(SexprError::elab(format!(
                "invalid `$` local binder name '{atom}' (must be non-empty and contain no '.')"
            )));
        }
        Ok((Usage::Many, atom.to_string()))
    } else if let Some(rest) = atom.strip_prefix('&') {
        if rest.is_empty() || rest.starts_with('!') || rest.contains('.') {
            return Err(SexprError::elab(format!(
                "invalid borrow binder name '{atom}' (expected `&name` without '.')"
            )));
        }
        Ok((Usage::Many, atom.to_string()))
    } else if let Some(rest) = atom.strip_prefix('!') {
        if rest.is_empty() || rest.contains('.') {
            return Err(SexprError::elab(format!(
                "invalid `!` linear binder name '{atom}' (must be non-empty and contain no '.')"
            )));
        }
        Ok((Usage::One, atom.to_string()))
    } else if let Some(rest) = atom.strip_prefix('~') {
        if rest.is_empty() || rest.contains('.') {
            return Err(SexprError::elab(format!(
                "invalid `~` erased binder name '{atom}' (must be non-empty and contain no '.')"
            )));
        }
        Ok((Usage::Zero, atom.to_string()))
    } else {
        Err(SexprError::elab(format!(
            "local variable '{atom}' must start with a QTT sigil: `$` (ω), `!` (1), `~` (0), or `&` (read-only borrow)"
        )))
    }
}

fn is_local_sigil_atom(atom: &str) -> bool {
    atom.starts_with('$') || atom.starts_with('!') || atom.starts_with('~') || atom.starts_with('&')
}

/// Parse a surface slot reference atom (`foo`, `a.b`, `.`, `_foo`, `^foo`, `^^_a.b`, `^.`).
fn parse_surface_slot_ref(
    atom: &str,
) -> Result<(bool /*is_prior*/, usize /*depth*/, SlotPath), SexprError> {
    if atom.is_empty()
        || atom.starts_with(':')
        || atom.starts_with('@')
        || is_local_sigil_atom(atom)
    {
        return Err(SexprError::elab(format!(
            "expected slot reference, got '{atom}'"
        )));
    }
    let depth = atom.bytes().take_while(|&b| b == b'^').count();
    let rest = &atom[depth..];
    if rest == "." {
        return Ok((false, depth, SlotPath(Vec::new())));
    }
    if rest == "_" {
        return Ok((true, depth, SlotPath(Vec::new())));
    }
    if let Some(after_u) = rest.strip_prefix('_') {
        if after_u.is_empty() {
            return Ok((true, depth, SlotPath(Vec::new())));
        }
        if after_u.starts_with('.') || after_u.ends_with('.') || after_u.contains("..") {
            return Err(SexprError::elab(format!(
                "malformed prior slot path '{atom}'"
            )));
        }
        let sp = SlotPath::from_dotted(after_u);
        if sp
            .0
            .iter()
            .any(|seg| !crate::path::is_valid_slot_segment(seg))
        {
            return Err(SexprError::elab(format!(
                "invalid segment in prior slot path '{atom}'"
            )));
        }
        return Ok((true, depth, sp));
    }
    if rest.is_empty() || rest.starts_with('.') || rest.ends_with('.') || rest.contains("..") {
        return Err(SexprError::elab(format!("malformed slot path '{atom}'")));
    }
    let sp = SlotPath::from_dotted(rest);
    if sp
        .0
        .iter()
        .any(|seg| !crate::path::is_valid_slot_segment(seg))
    {
        return Err(SexprError::elab(format!(
            "invalid segment in slot path '{atom}'"
        )));
    }
    Ok((false, depth, sp))
}

fn parse_usage_marker(s: &Sexpr) -> Result<Usage, SexprError> {
    let a = expect_atom(s, "multiplicity sigil")?;
    match a {
        "~" | "0" => Ok(Usage::Zero),
        "!" | "1" => Ok(Usage::One),
        "$" | "ω" => Ok(Usage::Many),
        other => Err(SexprError::elab(format!(
            "invalid multiplicity '{other}' (expected `~`, `!`, or `$`)"
        ))),
    }
}

fn validate_decl_slot_path(raw: &str, allow_dot: bool) -> Result<SlotPath, SexprError> {
    if raw == "." {
        return if allow_dot {
            Ok(SlotPath(Vec::new()))
        } else {
            Err(SexprError::elab("slot declaration path cannot be '.'"))
        };
    }
    if raw.is_empty()
        || raw.starts_with('.')
        || raw.ends_with('.')
        || raw.contains("..")
        || raw.starts_with('_')
        || raw.starts_with('^')
        || raw.starts_with('@')
        || raw.starts_with(':')
        || is_local_sigil_atom(raw)
    {
        return Err(SexprError::elab(format!(
            "invalid declared slot path '{raw}'"
        )));
    }
    let sp = SlotPath::from_dotted(raw);
    if sp
        .0
        .iter()
        .any(|seg| !crate::path::is_valid_slot_segment(seg))
    {
        return Err(SexprError::elab(format!(
            "invalid declared slot path '{raw}'"
        )));
    }
    Ok(sp)
}

fn map_builtin_global(kw: &str) -> Option<BuiltinId> {
    if let Some((prefix, rest)) = kw.split_once('.')
        && let Some(k) = IntKind::from_lower_name(prefix)
    {
        return match rest {
            "add.comm" => Some(BuiltinId::IntAddComm(k)),
            "add.assoc" => Some(BuiltinId::IntAddAssoc(k)),
            "add.zero" => Some(BuiltinId::IntAddZero(k)),
            "sub.def" => Some(BuiltinId::IntSubEqAddNeg(k)),
            "add.neg-cancel" | "add.neg_cancel" => Some(BuiltinId::IntAddNegCancel(k)),
            "add.exact-eq-wrap" | "add.exact_eq_wrap" => {
                Some(BuiltinId::IntExactEqWrap(k, glam_kernel::WrapArithOp::Add))
            }
            "sub.exact-eq-wrap" | "sub.exact_eq_wrap" => {
                Some(BuiltinId::IntExactEqWrap(k, glam_kernel::WrapArithOp::Sub))
            }
            "mul.exact-eq-wrap" | "mul.exact_eq_wrap" => {
                Some(BuiltinId::IntExactEqWrap(k, glam_kernel::WrapArithOp::Mul))
            }
            _ => None,
        };
    }
    match kw {
        "Dir" => Some(BuiltinId::Dir),
        "Blob" => Some(BuiltinId::Blob),
        "Cursor" => Some(BuiltinId::Cursor),
        "Obligation" => Some(BuiltinId::Obligation),
        "dir-empty" | "dir_empty" => Some(BuiltinId::DirEmpty),
        "dir-insert-blob" | "dir_insert_blob" => Some(BuiltinId::DirInsertBlob),
        "dir-insert-dir" | "dir_insert_dir" => Some(BuiltinId::DirInsertDir),
        "dir-insert-lazy-blob" | "dir_insert_lazy_blob" => Some(BuiltinId::DirInsertLazyBlob),
        "dir-tabulate-lazy" | "dir_tabulate_lazy" => Some(BuiltinId::DirTabulateLazy),
        "array-tabulate" | "array_tabulate" => Some(BuiltinId::ArrayTabulate),
        "array-map" | "array_map" => Some(BuiltinId::ArrayMap),
        "array-reduce" | "array_reduce" => Some(BuiltinId::ArrayReduce),
        "array-scan" | "array_scan" => Some(BuiltinId::ArrayScan),
        "array-u32-to-bytes-le" | "array_u32_to_bytes_le" => Some(BuiltinId::ArrayU32ToBytesLe),
        "array-get" | "array_get" => Some(BuiltinId::ArrayGet),
        "array-set" | "array_set" => Some(BuiltinId::ArraySet),
        "for-range" | "for_range" => Some(BuiltinId::ForRange),
        "for-range-lin" | "for_range_lin" => Some(BuiltinId::ForRangeLin),
        "iterate-until" | "iterate_until" => Some(BuiltinId::IterateUntil),
        "par-pair" | "par_pair" => Some(BuiltinId::ParPair),
        "par-pair-lin" | "par_pair_lin" => Some(BuiltinId::ParPairLin),
        "eq-subst" | "eq_subst" => Some(BuiltinId::EqSubst),
        "eq-subst-prop" | "eq_subst_prop" => Some(BuiltinId::EqSubstProp),
        "Quot" => Some(BuiltinId::Quot),
        "quot.mk" | "quot-mk" | "quot_mk" => Some(BuiltinId::QuotMk),
        "quot.lift" | "quot-lift" | "quot_lift" => Some(BuiltinId::QuotLift),
        "quot.ind" | "quot-ind" | "quot_ind" => Some(BuiltinId::QuotInd),
        "quot.sound" | "quot-sound" | "quot_sound" => Some(BuiltinId::QuotSound),
        "funext" => Some(BuiltinId::FunExt),
        "funext.erased" | "funext-erased" | "funext_erased" => Some(BuiltinId::FunExtZero),
        _ => None,
    }
}

fn format_builtin_id(b: BuiltinId) -> std::borrow::Cow<'static, str> {
    use std::borrow::Cow;
    match b {
        BuiltinId::Dir => Cow::Borrowed(":Dir"),
        BuiltinId::Blob => Cow::Borrowed(":Blob"),
        BuiltinId::Cursor => Cow::Borrowed(":Cursor"),
        BuiltinId::Obligation => Cow::Borrowed(":Obligation"),
        BuiltinId::DirEmpty => Cow::Borrowed(":dir_empty"),
        BuiltinId::DirInsertBlob => Cow::Borrowed(":dir_insert_blob"),
        BuiltinId::DirInsertDir => Cow::Borrowed(":dir_insert_dir"),
        BuiltinId::DirInsertLazyBlob => Cow::Borrowed(":dir_insert_lazy_blob"),
        BuiltinId::DirTabulateLazy => Cow::Borrowed(":dir_tabulate_lazy"),
        BuiltinId::ArrayTabulate => Cow::Borrowed(":array_tabulate"),
        BuiltinId::ArrayMap => Cow::Borrowed(":array_map"),
        BuiltinId::ArrayGet => Cow::Borrowed(":array_get"),
        BuiltinId::ArraySet => Cow::Borrowed(":array_set"),
        BuiltinId::ArrayReduce => Cow::Borrowed(":array_reduce"),
        BuiltinId::ArrayScan => Cow::Borrowed(":array_scan"),
        BuiltinId::ArrayU32ToBytesLe => Cow::Borrowed(":array_u32_to_bytes_le"),
        BuiltinId::ForRange => Cow::Borrowed(":for_range"),
        BuiltinId::ForRangeLin => Cow::Borrowed(":for_range_lin"),
        BuiltinId::IterateUntil => Cow::Borrowed(":iterate_until"),
        BuiltinId::ParPair => Cow::Borrowed(":par_pair"),
        BuiltinId::ParPairLin => Cow::Borrowed(":par_pair_lin"),
        BuiltinId::EqSubst => Cow::Borrowed(":eq-subst"),
        BuiltinId::EqSubstProp => Cow::Borrowed(":eq-subst-prop"),
        BuiltinId::Quot => Cow::Borrowed(":Quot"),
        BuiltinId::QuotMk => Cow::Borrowed(":quot.mk"),
        BuiltinId::QuotLift => Cow::Borrowed(":quot.lift"),
        BuiltinId::QuotInd => Cow::Borrowed(":quot.ind"),
        BuiltinId::QuotSound => Cow::Borrowed(":quot.sound"),
        BuiltinId::FunExt => Cow::Borrowed(":funext"),
        BuiltinId::FunExtZero => Cow::Borrowed(":funext.erased"),
        BuiltinId::IntAddComm(k) => Cow::Owned(format!(":{}.add.comm", k.lower_name())),
        BuiltinId::IntAddAssoc(k) => Cow::Owned(format!(":{}.add.assoc", k.lower_name())),
        BuiltinId::IntAddZero(k) => Cow::Owned(format!(":{}.add.zero", k.lower_name())),
        BuiltinId::IntSubEqAddNeg(k) => Cow::Owned(format!(":{}.sub.def", k.lower_name())),
        BuiltinId::IntAddNegCancel(k) => Cow::Owned(format!(":{}.add.neg-cancel", k.lower_name())),
        BuiltinId::IntExactEqWrap(k, op) => {
            Cow::Owned(format!(":{}.{}.exact-eq-wrap", k.lower_name(), op.name()))
        }
    }
}

// ============================================================================
// Term Elaboration (QTT-Sigil Binders -> De Bruijn, No-Shadow on `$`/`~`, Auto ReadDeps)
// ============================================================================

#[derive(Default)]
struct ElabCtx {
    /// Stack of `(usage, full_sigil_name, prev_stack_pos_for_same_name)` local binders.
    locals: Vec<(Usage, String, Option<usize>)>,
    /// `O(1)` lookup from full sigil name (e.g. `"$x"`, `"!c"`) to its innermost stack position.
    by_name: HashMap<String, usize>,
    /// `O(1)` active count per bare stem (e.g. `"x"`) to reject cross-sigil shadowing.
    stem_counts: HashMap<String, usize>,
    /// `(is_prior, depth, path) -> is_impl` (upgradable from `false` Interface to `true` Impl).
    deps: BTreeMap<(bool, usize, SlotPath), bool>,
    /// Current recursion depth inside `elab_term` (guarded against deep stack overflow, AUD-055b).
    elab_depth: usize,
    /// Current non-`Let` core `Term` AST depth (tracks flat binder/app spines separately from
    /// S-expr nesting depth so 64+ flat binders round-trip cleanly within `MAX_ELAB_DEPTH = 64`, `R13-S2-09`).
    ast_depth: usize,
    /// Cumulative elaborated `ObjTerm` node counter (prevents exponential `:seq` AST duplication OOM, `R16-HC-02`).
    elab_nodes: usize,
}

const MAX_NON_LET_DEPTH: usize = 128;
const MAX_ELAB_NODES: usize = 500_000;

fn count_obj_nodes_capped(root: &ObjTerm, cap: usize) -> usize {
    let mut stack: Vec<&ObjTerm> = vec![root];
    let mut count = 0usize;
    while let Some(cur) = stack.pop() {
        count = count.saturating_add(cur.node_weight());
        if count >= cap {
            return cap;
        }
        let _ = cur.try_visit_children(&mut |_, c| -> Result<(), ()> {
            stack.push(c);
            Ok(())
        });
    }
    count
}

impl ElabCtx {
    fn charge_nodes(&mut self, n: usize) -> Result<(), SexprError> {
        self.elab_nodes = self.elab_nodes.saturating_add(n);
        if self.elab_nodes > MAX_ELAB_NODES {
            return Err(SexprError::elab(format!(
                "elaborated term exceeds maximum node budget ({MAX_ELAB_NODES})"
            )));
        }
        Ok(())
    }
    fn push_local(&mut self, mult: Usage, name: String) -> Result<(), SexprError> {
        self.push_local_inner(mult, name, false)
    }

    /// Re-bind the restored borrow target inside `Borrow.cont` (allows `$x`/`&x` targets, AUD-054a).
    fn push_borrow_restored(&mut self, mult: Usage, name: String) -> Result<(), SexprError> {
        self.push_local_inner(mult, name, true)
    }

    fn push_local_inner(
        &mut self,
        mult: Usage,
        name: String,
        allow_rebind_same: bool,
    ) -> Result<(), SexprError> {
        // Reject shadowing for non-linear (`ω` / `0`) local variables; allow shadowing ONLY for `!` (`1`)
        // or exact borrow-target restoration!
        let stem = &name[1..];
        if mult != Usage::One && !allow_rebind_same {
            if self.by_name.contains_key(&name) {
                return Err(SexprError::elab(format!(
                    "local variable '{name}' shadows an existing binding; only linear `!` variables may shadow"
                )));
            }
            // Also disallow shadowing an active binding with the same bare stem under a different sigil
            // (e.g. binding `$x` when `!x` is in scope) unless both are linear `!`.
            if self.stem_counts.get(stem).copied().unwrap_or(0) > 0 {
                return Err(SexprError::elab(format!(
                    "local variable '{name}' collides with outer local stem '{stem}'"
                )));
            }
        }
        let pos = self.locals.len();
        let prev = self.by_name.insert(name.clone(), pos);
        if let Some(cnt) = self.stem_counts.get_mut(stem) {
            *cnt += 1;
        } else {
            self.stem_counts.insert(stem.to_string(), 1);
        }
        self.locals.push((mult, name, prev));
        Ok(())
    }

    fn pop_local(&mut self) {
        if let Some((_, name, prev)) = self.locals.pop()
            && !name.is_empty()
        {
            if let Some(prev_pos) = prev {
                self.by_name.insert(name.clone(), prev_pos);
            } else {
                self.by_name.remove(&name);
            }
            let stem = &name[1..];
            if let Some(cnt) = self.stem_counts.get_mut(stem) {
                *cnt -= 1;
                if *cnt == 0 {
                    self.stem_counts.remove(stem);
                }
            }
        }
    }

    fn push_anon(&mut self, mult: Usage) {
        self.locals.push((mult, String::new(), None));
    }

    fn record_dep(&mut self, is_prior: bool, depth: usize, path: SlotPath, is_impl: bool) {
        let entry = self.deps.entry((is_prior, depth, path)).or_insert(false);
        if is_impl {
            *entry = true;
        }
    }

    fn into_read_deps(self) -> Vec<ReadDep> {
        self.deps
            .into_iter()
            .map(
                |((is_prior, depth, path), is_impl)| match (is_prior, is_impl) {
                    (false, false) => ReadDep::Interface { depth, path },
                    (false, true) => ReadDep::Impl { depth, path },
                    (true, false) => ReadDep::PriorInterface { depth, path },
                    (true, true) => ReadDep::PriorImpl { depth, path },
                },
            )
            .collect()
    }

    fn lookup_local(&self, name: &str) -> Option<usize> {
        let pos = *self.by_name.get(name)?;
        Some(self.locals.len() - 1 - pos)
    }

    fn check_flat_chain(&self, kind: &str, added: usize) -> Result<(), SexprError> {
        if self.ast_depth.saturating_add(added.saturating_sub(1)) > MAX_NON_LET_DEPTH {
            return Err(SexprError::elab(format!(
                "`{kind}` chain depth ({} + {added}) exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})",
                self.ast_depth
            )));
        }
        Ok(())
    }

    fn elab_term(&mut self, s: &Sexpr) -> Result<ObjTerm, SexprError> {
        const MAX_ELAB_DEPTH: usize = 64;
        if self.elab_depth == 0 {
            // Iterative O(1)-stack pre-check so hostilely deep S-exprs never enter recursive elaboration.
            let mut stack: Vec<(&Sexpr, usize)> = vec![(s, 0)];
            while let Some((node, d)) = stack.pop() {
                if d >= MAX_ELAB_DEPTH {
                    return Err(SexprError::elab(format!(
                        "term nesting exceeds max elaboration depth ({MAX_ELAB_DEPTH})"
                    )));
                }
                if let Sexpr::List(items) = node {
                    for child in items {
                        stack.push((child, d + 1));
                    }
                }
            }
        }
        if self.elab_depth >= MAX_ELAB_DEPTH {
            return Err(SexprError::elab(format!(
                "term nesting exceeds max elaboration depth ({MAX_ELAB_DEPTH})"
            )));
        }
        if self.ast_depth >= MAX_NON_LET_DEPTH {
            return Err(SexprError::elab(format!(
                "term AST depth exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})"
            )));
        }
        self.charge_nodes(1)?;
        self.elab_depth += 1;
        self.ast_depth += 1;
        let res = match s {
            Sexpr::Str(v) => {
                self.charge_nodes(v.len() / 64)?;
                Ok(ObjTerm::StrVal(v.clone()))
            }
            Sexpr::Bytes(b) => {
                self.charge_nodes(b.len() / 64)?;
                Ok(ObjTerm::BytesVal(b.clone()))
            }
            Sexpr::Atom(a) => self.elab_atom(a),
            Sexpr::List(items) => self.elab_list(items),
        };
        self.elab_depth -= 1;
        self.ast_depth -= 1;
        res
    }

    fn elab_atom(&mut self, a: &str) -> Result<ObjTerm, SexprError> {
        // 1a. Dotted projection / trait-bundle member access on a local (`$m.op`, `$rec.len`)
        if a.starts_with('$')
            && let Some((base, field)) = a.split_once('.')
        {
            if !crate::path::is_valid_slot_segment(field) {
                return Err(SexprError::elab(format!(
                    "malformed local member access '{a}' (expected `$var.<valid_segment>`)"
                )));
            }
            let Some(idx) = self.lookup_local(base) else {
                return Err(SexprError::elab(format!("unbound local variable '{base}'")));
            };
            return Ok(ObjTerm::proj(ObjTerm::Var(idx), field.to_string()));
        }

        // 1b. Local variable sigil (`$x`, `!c`, `~p`, `&rb`)
        if is_local_sigil_atom(a) {
            if a.starts_with("&!") {
                return Err(SexprError::elab(format!(
                    "inline borrow '{a}' is only allowed as a direct argument inside `(:let ...)` / `(:let* ...)` or use explicit `(:borrow ...)`"
                )));
            }
            let Some(idx) = self.lookup_local(a) else {
                return Err(SexprError::elab(format!("unbound local variable '{a}'")));
            };
            return Ok(ObjTerm::Var(idx));
        }

        // 2. Builtin keyword / core type / runtime builtin (`:name`)
        if let Some(kw) = a.strip_prefix(':') {
            match kw {
                "_" => return Ok(ObjTerm::Infer),
                "Prop" => return Ok(ObjTerm::prop()),
                "Unit" => return Ok(ObjTerm::UnitTy),
                "Bool" => return Ok(ObjTerm::BoolTy),
                "true" => return Ok(ObjTerm::BoolVal(true)),
                "false" => return Ok(ObjTerm::BoolVal(false)),
                "Str" => return Ok(ObjTerm::StrTy),
                "Bytes" => return Ok(ObjTerm::BytesTy),
                "U8" => return Ok(ObjTerm::IntTy(IntKind::U8)),
                "U16" => return Ok(ObjTerm::IntTy(IntKind::U16)),
                "U32" => return Ok(ObjTerm::IntTy(IntKind::U32)),
                "U64" => return Ok(ObjTerm::IntTy(IntKind::U64)),
                "I8" => return Ok(ObjTerm::IntTy(IntKind::I8)),
                "I16" => return Ok(ObjTerm::IntTy(IntKind::I16)),
                "I32" => return Ok(ObjTerm::IntTy(IntKind::I32)),
                "I64" => return Ok(ObjTerm::IntTy(IntKind::I64)),
                _ => {
                    if let Some(builtin) = map_builtin_global(kw) {
                        return Ok(ObjTerm::builtin(builtin));
                    }
                    return Err(SexprError::elab(format!("unknown builtin atom ':{kw}'")));
                }
            }
        }

        // 3. Numeric literal (`42`, `0x13u32`, `-16i32`, ...) — never fall through on overflow (AUD-048)!
        if let Some(int_term) = try_parse_int_atom(a)? {
            return Ok(int_term);
        }

        // 4. Object slot reference (`foo`, `a.b`, `.`, `_foo`, `^foo`, `^^_a.b`)!
        let (is_prior, depth, path) = parse_surface_slot_ref(a)?;
        self.record_dep(is_prior, depth, path.clone(), false);
        Ok(ObjTerm::Slot(if is_prior {
            SlotRef::Prior { depth, path }
        } else {
            SlotRef::Final { depth, path }
        }))
    }

    fn elab_list(&mut self, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        if items.is_empty() {
            return Ok(ObjTerm::UnitVal);
        }
        // Dispatch keyword groups into `#[inline(never)]` helpers so debug stack frames stay
        // `< 2.5 KiB/level` (avoiding 53 KiB monolithic frames on 2 MiB threads, `R8-S2-04`)!
        if let Sexpr::Atom(head) = &items[0]
            && let Some(kw) = head.strip_prefix(':')
        {
            match kw {
                "Type" | "Comp" | "Borrow" | "auto" | "unfold" | "u8" | "u16" | "u32" | "u64"
                | "i8" | "i16" | "i32" | "i64" | "bytes" => {
                    return self.elab_kw_literals(head, kw, items);
                }
                "pi" | "->" | "lam" | "let" | "let*" | "seq" | "sigma" | "prod" | "pair"
                | "let-pair" | "rec" => return self.elab_kw_binders(kw, items),
                "&" | "try-alt" | "borrow" | "speculate" | "bundle" | "if" | "Record"
                | "record" | "new" | "with" | "proj" | "Array" | "Lazy" | "lazy" | "force"
                | "IsFlat" | "flat-proof" | "Eq" | "refl" => {
                    return self.elab_kw_exprs(kw, items);
                }
                "Data" | "ctor" | "match" => return self.elab_kw_data_match(kw, items),
                "focus" | "zoom" | "zoom-pair" | "split-state" | "state" => {
                    return self.elab_kw_state_lenses(kw, items);
                }
                "str.concat" | "bytes.concat" => return self.elab_kw_concat(kw, items),
                _ => {
                    if let Some(op) = try_parse_prim_op(kw) {
                        return self.elab_kw_prim(op, items);
                    }
                }
            }
        }
        self.elab_curried_app(items)
    }

    #[inline(never)]
    fn elab_kw_literals(
        &mut self,
        head: &str,
        kw: &str,
        items: &[Sexpr],
    ) -> Result<ObjTerm, SexprError> {
        match kw {
            "Type" | "Comp" | "Borrow" => elab_sort_kw(kw, items),
            "auto" => {
                if items.len() < 2 {
                    return Err(SexprError::elab(
                        "`:auto` requires a callee: `(:auto fn arg1 ...)`",
                    ));
                }
                let added = items.len() - 1;
                self.check_flat_chain(":auto", added)?;
                let extra = added.saturating_sub(1);
                self.ast_depth += extra;
                let res = (|| {
                    let callee = Box::new(self.elab_term(&items[1])?);
                    let mut args = Vec::with_capacity(items.len() - 2);
                    for a in &items[2..] {
                        args.push(self.elab_term(a)?);
                    }
                    Ok(ObjTerm::Auto { callee, args })
                })();
                self.ast_depth -= extra;
                res
            }
            "unfold" => {
                expect_len(":unfold", items, 2)?;
                let target = expect_atom(&items[1], ":unfold target")?;
                let (is_prior, depth, path) = parse_surface_slot_ref(target)?;
                self.record_dep(is_prior, depth, path.clone(), true);
                Ok(ObjTerm::Slot(if is_prior {
                    SlotRef::Prior { depth, path }
                } else {
                    SlotRef::Final { depth, path }
                }))
            }
            "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64" => {
                expect_len(head, items, 2)?;
                let k = IntKind::from_lower_name(kw).unwrap();
                let raw = parse_signed_or_unsigned(&items[1], k)?;
                Ok(ObjTerm::IntVal(k, k.normalize(raw)))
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
                Ok(ObjTerm::BytesVal(out))
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn elab_kw_binders(&mut self, kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        match kw {
            "pi" => {
                if items.len() < 3 {
                    return Err(SexprError::elab(
                        "`:pi` syntax: `(:pi [:linear] [:unique] (binders) body)`",
                    ));
                }
                let mut outer_fn_mode = ResourceMode::UNRESTRICTED;
                let mut idx = 1usize;
                while idx + 2 < items.len() {
                    let a = expect_atom(&items[idx], ":pi mode modifier")?;
                    match a {
                        ":linear" if !outer_fn_mode.is_linear() => {
                            outer_fn_mode = outer_fn_mode.join(ResourceMode::LINEAR);
                        }
                        ":unique" if !outer_fn_mode.is_unique() => {
                            outer_fn_mode = outer_fn_mode.join(ResourceMode::UNIQUE);
                        }
                        _ => {
                            return Err(SexprError::elab(format!(
                                "invalid or duplicate `:pi` modifier '{a}' (expected `:linear` / `:unique`)"
                            )));
                        }
                    }
                    idx += 1;
                }
                if items.len() - idx != 2 {
                    return Err(SexprError::elab(
                        "`:pi` syntax: `(:pi [:linear] [:unique] (binders) body)`",
                    ));
                }
                let binders = self.push_binder_telescope(&items[idx])?;
                let added = binders.len();
                if let Err(e) = self.check_flat_chain(":pi", added) {
                    for _ in 0..added {
                        self.pop_local();
                    }
                    return Err(e);
                }
                let extra = added.saturating_sub(1);
                self.ast_depth += extra;
                let body_res = self.elab_term(&items[idx + 1]);
                self.ast_depth -= extra;
                let mut body_ty = match body_res {
                    Ok(b) => b,
                    Err(e) => {
                        for _ in 0..added {
                            self.pop_local();
                        }
                        return Err(e);
                    }
                };
                // Multi-binder curried `(:pi ((!c : Cursor) ($x : U64)) R)` marks inner `Pi`s
                // after any `Usage::One` binder as one-shot `LINEAR_UNIQUE` (`R15-S1-02`).
                let mut modes = Vec::with_capacity(binders.len());
                let mut seen_one = false;
                for b in &binders {
                    modes.push(if seen_one {
                        outer_fn_mode.join(ResourceMode::LINEAR_UNIQUE)
                    } else {
                        outer_fn_mode
                    });
                    if matches!(b, BinderSpec::Typed(Usage::One, _)) {
                        seen_one = true;
                    }
                }
                for (bspec, fn_mode) in binders.into_iter().zip(modes).rev() {
                    self.pop_local();
                    body_ty = match bspec {
                        BinderSpec::Typed(mult, param_ty) => {
                            ObjTerm::pi_mode(mult, fn_mode, param_ty, body_ty)
                        }
                        BinderSpec::Using(trait_ref) => ObjTerm::UsingPi {
                            trait_ref,
                            fn_mode,
                            body_ty: Box::new(body_ty),
                            guard_id: None,
                        },
                    };
                }
                Ok(body_ty)
            }
            "->" => {
                if items.len() < 3 {
                    return Err(SexprError::elab("`:->` requires at least 2 arguments"));
                }
                let added = items.len() - 2;
                self.check_flat_chain(":->", added)?;
                let extra = added.saturating_sub(1);
                self.ast_depth += extra;
                let res = (|| {
                    let mut params = Vec::with_capacity(added);
                    for param in &items[1..items.len() - 1] {
                        let (mult, pty) = match param {
                            Sexpr::List(pair) if pair.len() == 2 => {
                                if let Ok(m) = parse_usage_marker(&pair[0]) {
                                    (m, self.elab_term(&pair[1])?)
                                } else {
                                    (Usage::Many, self.elab_term(param)?)
                                }
                            }
                            _ => (Usage::Many, self.elab_term(param)?),
                        };
                        params.push((mult, pty));
                    }
                    let mut seen_one = false;
                    let mut modes = Vec::with_capacity(params.len());
                    for (m, _) in &params {
                        modes.push(if seen_one {
                            ResourceMode::LINEAR_UNIQUE
                        } else {
                            ResourceMode::UNRESTRICTED
                        });
                        if *m == Usage::One {
                            seen_one = true;
                        }
                    }
                    let mut acc = self.elab_term(items.last().unwrap())?;
                    for ((mult, pty), fn_mode) in params.into_iter().zip(modes).rev() {
                        acc = ObjTerm::arrow_mode(mult, fn_mode, pty, acc);
                    }
                    Ok(acc)
                })();
                self.ast_depth -= extra;
                res
            }
            "lam" => {
                expect_len(":lam", items, 3)?;
                let binders = self.push_binder_telescope(&items[1])?;
                let added = binders.len();
                if let Err(e) = self.check_flat_chain(":lam", added) {
                    for _ in 0..added {
                        self.pop_local();
                    }
                    return Err(e);
                }
                let extra = added.saturating_sub(1);
                self.ast_depth += extra;
                let body_res = self.elab_term(&items[2]);
                self.ast_depth -= extra;
                let mut body = match body_res {
                    Ok(b) => b,
                    Err(e) => {
                        for _ in 0..added {
                            self.pop_local();
                        }
                        return Err(e);
                    }
                };
                for bspec in binders.into_iter().rev() {
                    self.pop_local();
                    body = match bspec {
                        BinderSpec::Typed(mult, param_ty) => ObjTerm::lam(mult, param_ty, body),
                        BinderSpec::Using(trait_ref) => ObjTerm::UsingLam {
                            trait_ref,
                            body: Box::new(body),
                            guard_id: None,
                        },
                    };
                }
                Ok(body)
            }
            "let" => {
                expect_len(":let", items, 4)?;
                let (mult, name, ty) = self.parse_value_binder(&items[1])?;
                self.elab_let_binding(mult, name, ty, &items[2], &items[3])
            }
            "let*" => {
                expect_len(":let*", items, 3)?;
                let Sexpr::List(bindings) = &items[1] else {
                    return Err(SexprError::elab("`:let*` expects a list of bindings"));
                };
                self.elab_let_star(bindings, &items[2])
            }
            "seq" => {
                if items.len() < 3 {
                    return Err(SexprError::elab(
                        "`:seq` requires `(!var : Ty)` and at least one step",
                    ));
                }
                if items.len() - 2 > crate::envelope::MAX_LET_CHAIN {
                    return Err(SexprError::elab(format!(
                        "`:seq` exceeds maximum chain length ({})",
                        crate::envelope::MAX_LET_CHAIN
                    )));
                }
                let (mult, var_name, var_ty) = self.parse_value_binder(&items[1])?;
                if mult != Usage::One {
                    return Err(SexprError::elab(
                        "`:seq` cursor variable must carry linear `!` sigil, e.g. `(!c : Ty)`",
                    ));
                }
                let mut step_vals = Vec::with_capacity(items.len() - 2);
                for step in &items[2..] {
                    let expanded = match step {
                        Sexpr::List(parts)
                            if parts.len() == 2
                                && matches!(&parts[0], Sexpr::Atom(s) if s == "=") =>
                        {
                            self.elab_term(&parts[1])?
                        }
                        Sexpr::List(parts)
                            if parts.len() >= 2
                                && matches!(&parts[0], Sexpr::Atom(s) if s == ":auto") =>
                        {
                            let mut injected = Vec::with_capacity(parts.len() + 1);
                            injected.push(parts[0].clone());
                            injected.push(parts[1].clone());
                            injected.push(Sexpr::Atom(var_name.clone()));
                            injected.extend_from_slice(&parts[2..]);
                            self.elab_term(&Sexpr::List(injected))?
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
                    self.push_local(Usage::One, var_name.clone())?;
                    step_vals.push(expanded);
                }
                let ty_nodes = count_obj_nodes_capped(&var_ty, MAX_ELAB_NODES + 1);
                self.charge_nodes(ty_nodes.saturating_mul(step_vals.len()))?;
                let mut body = ObjTerm::Var(0);
                for (step_idx, val) in step_vals.into_iter().enumerate().rev() {
                    self.pop_local();
                    let shifted_ty = var_ty.shift(step_idx as isize, 0);
                    body = ObjTerm::let_in(Usage::One, shifted_ty, val, body);
                }
                Ok(body)
            }
            "sigma" => {
                expect_len(":sigma", items, 3)?;
                let (mult, name, fst_ty) = self.parse_value_binder(&items[1])?;
                self.push_local(mult, name)?;
                let snd_ty = self.elab_term(&items[2])?;
                self.pop_local();
                Ok(ObjTerm::sigma(mult, fst_ty, snd_ty))
            }
            "prod" => {
                expect_len(":prod", items, 3)?;
                let fst_ty = self.elab_term(&items[1])?;
                let snd_ty = self.elab_term(&items[2])?.shift(1, 0);
                Ok(ObjTerm::sigma(Usage::Many, fst_ty, snd_ty))
            }
            "pair" => {
                if items.len() != 5 || !matches!(&items[3], Sexpr::Atom(s) if s == ":") {
                    return Err(SexprError::elab(
                        "`:pair` syntax is `(:pair (! fst) snd : SigmaTy)` or `(:pair fst snd : SigmaTy)`",
                    ));
                }
                let (fst_mult, fst) = match &items[1] {
                    Sexpr::List(p) if p.len() == 2 => {
                        if let Ok(m) = parse_usage_marker(&p[0]) {
                            (m, self.elab_term(&p[1])?)
                        } else {
                            (Usage::Many, self.elab_term(&items[1])?)
                        }
                    }
                    _ => (Usage::Many, self.elab_term(&items[1])?),
                };
                let snd = self.elab_term(&items[2])?;
                let sigma_ty = self.elab_term(&items[4])?;
                Ok(ObjTerm::pair(fst_mult, fst, snd, sigma_ty))
            }
            "let-pair" => {
                expect_len(":let-pair", items, 4)?;
                let Sexpr::List(names) = &items[1] else {
                    return Err(SexprError::elab(
                        "`:let-pair` expects `($a $b)` binder pair",
                    ));
                };
                if names.len() != 2 {
                    return Err(SexprError::elab(
                        "`:let-pair` expects exactly 2 binder names",
                    ));
                }
                let (ma, a) = parse_local_sigil(expect_atom(&names[0], "fst binder")?)?;
                let (mb, b) = parse_local_sigil(expect_atom(&names[1], "snd binder")?)?;
                let pair = self.elab_term(&items[2])?;
                self.push_local(ma, a)?;
                self.push_local(mb, b)?;
                let body = self.elab_term(&items[3])?;
                self.pop_local();
                self.pop_local();
                Ok(ObjTerm::let_pair(pair, body))
            }
            "rec" => {
                if items.len() != 5 || !matches!(&items[2], Sexpr::Atom(s) if s == "->") {
                    return Err(SexprError::elab(
                        "`:rec` syntax is `(:rec ($self $x : ArgTy) -> RetTy body)` or `(:rec ($self (~i : I)... ($x : ArgTy)) -> RetTy body)`",
                    ));
                }
                let Sexpr::List(hdr) = &items[1] else {
                    return Err(SexprError::elab(
                        "`:rec` binder must be `($self $x : ArgTy)` or `($self (~i : I)... ($x : ArgTy))`",
                    ));
                };
                if hdr.len() == 4 && matches!(&hdr[2], Sexpr::Atom(s) if s == ":") {
                    let (self_mult, self_name) =
                        parse_local_sigil(expect_atom(&hdr[0], "rec self name")?)?;
                    let (arg_mult, arg_name) =
                        parse_local_sigil(expect_atom(&hdr[1], "rec arg name")?)?;
                    let arg_ty = self.elab_term(&hdr[3])?;
                    self.push_local(arg_mult, arg_name.clone())?;
                    let ret_ty = self.elab_term(&items[3])?;
                    self.pop_local();
                    self.push_local(self_mult, self_name)?;
                    self.push_local(arg_mult, arg_name)?;
                    let body = self.elab_term(&items[4])?;
                    self.pop_local();
                    self.pop_local();
                    Ok(ObjTerm::Rec {
                        mult: arg_mult,
                        index_params: Vec::new(),
                        arg_ty: Box::new(arg_ty),
                        ret_ty: Box::new(ret_ty),
                        body: Box::new(body),
                    })
                } else if hdr.len() >= 2 && matches!(&hdr[1], Sexpr::List(_)) {
                    let (self_mult, self_name) =
                        parse_local_sigil(expect_atom(&hdr[0], "rec self name")?)?;
                    let binder_count = hdr.len() - 1;
                    self.check_flat_chain(":rec", binder_count)?;
                    let mut parsed_binders = Vec::with_capacity(binder_count);
                    for b in &hdr[1..] {
                        let (bm, bn, bty) = match self.parse_value_binder(b) {
                            Ok(v) => v,
                            Err(e) => {
                                for _ in 0..parsed_binders.len() {
                                    self.pop_local();
                                }
                                return Err(e);
                            }
                        };
                        if let Err(e) = self.push_local(bm, bn.clone()) {
                            for _ in 0..parsed_binders.len() {
                                self.pop_local();
                            }
                            return Err(e);
                        }
                        parsed_binders.push((bm, bn, bty));
                    }
                    let ret_res = self.elab_term(&items[3]);
                    for _ in 0..parsed_binders.len() {
                        self.pop_local();
                    }
                    let ret_ty = ret_res?;
                    let (arg_mult, arg_name, arg_ty) = parsed_binders.pop().unwrap();
                    let mut index_params = Vec::with_capacity(parsed_binders.len());
                    self.push_local(self_mult, self_name)?;
                    let mut pushed = 1usize;
                    for (im, iname, ity) in parsed_binders {
                        if let Err(e) = self.push_local(im, iname) {
                            for _ in 0..pushed {
                                self.pop_local();
                            }
                            return Err(e);
                        }
                        pushed += 1;
                        index_params.push((im, ity));
                    }
                    if let Err(e) = self.push_local(arg_mult, arg_name) {
                        for _ in 0..pushed {
                            self.pop_local();
                        }
                        return Err(e);
                    }
                    pushed += 1;
                    let body_res = self.elab_term(&items[4]);
                    for _ in 0..pushed {
                        self.pop_local();
                    }
                    Ok(ObjTerm::Rec {
                        mult: arg_mult,
                        index_params,
                        arg_ty: Box::new(arg_ty),
                        ret_ty: Box::new(ret_ty),
                        body: Box::new(body_res?),
                    })
                } else {
                    Err(SexprError::elab(
                        "`:rec` binder must be `($self $x : ArgTy)` or `($self (~i : I)... ($x : ArgTy))`",
                    ))
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn elab_kw_exprs(&mut self, kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        match kw {
            "&" => {
                expect_len(":&", items, 2)?;
                Ok(ObjTerm::borrow_ty(self.elab_term(&items[1])?))
            }
            "try-alt" => {
                expect_len(":try-alt", items, 3)?;
                Ok(ObjTerm::try_alt(
                    self.elab_term(&items[1])?,
                    self.elab_term(&items[2])?,
                ))
            }
            "borrow" => self.elab_borrow_expr(&items[1..]),
            "speculate" => self.elab_speculate_expr(&items[1..]),
            "bundle" => {
                expect_len(":bundle", items, 3)?;
                let raw_trait = expect_atom(&items[1], ":bundle trait path")?;
                let (t_prior, t_depth, t_path) = parse_surface_slot_ref(raw_trait)?;
                if t_prior {
                    return Err(SexprError::elab("`:bundle` trait cannot be a `prior` ref"));
                }
                let trait_ref = SchemaRef::Final {
                    depth: t_depth,
                    path: t_path,
                };
                let raw_inst = expect_atom(&items[2], ":bundle instance")?;
                if raw_inst.starts_with('$') {
                    let Some(idx) = self.lookup_local(raw_inst) else {
                        return Err(SexprError::elab(format!(
                            "unbound trait bundle variable '{raw_inst}'"
                        )));
                    };
                    return Ok(ObjTerm::BundleVar {
                        trait_ref,
                        var_idx: idx,
                        guard_id: None,
                    });
                }
                let (i_prior, i_depth, i_path) = parse_surface_slot_ref(raw_inst)?;
                if i_prior {
                    return Err(SexprError::elab(
                        "`:bundle` instance cannot be a `prior` ref",
                    ));
                }
                Ok(ObjTerm::Bundle {
                    trait_ref,
                    inst_ref: SchemaRef::Final {
                        depth: i_depth,
                        path: i_path,
                    },
                    guard_id: None,
                    trait_guard_id: None,
                })
            }
            "if" => {
                expect_len(":if", items, 4)?;
                Ok(ObjTerm::If {
                    cond: Box::new(self.elab_term(&items[1])?),
                    then_br: Box::new(self.elab_term(&items[2])?),
                    else_br: Box::new(self.elab_term(&items[3])?),
                })
            }
            "Record" => {
                let mut fields = Vec::with_capacity(items.len() - 1);
                for f in &items[1..] {
                    let Sexpr::List(kv) = f else {
                        return Err(SexprError::elab("`:Record` fields must be `(name Ty)`"));
                    };
                    if kv.len() != 2 {
                        return Err(SexprError::elab("`:Record` fields must be `(name Ty)`"));
                    }
                    let k = expect_atom(&kv[0], "field name")?.to_string();
                    if !crate::path::is_valid_slot_segment(&k) {
                        return Err(SexprError::elab(format!(
                            "invalid `:Record` field name `{k}`"
                        )));
                    }
                    let v = self.elab_term(&kv[1])?;
                    fields.push((k, v));
                }
                Ok(ObjTerm::RecordTy(fields))
            }
            "record" => {
                let mut fields = Vec::with_capacity(items.len() - 1);
                for f in &items[1..] {
                    let Sexpr::List(kv) = f else {
                        return Err(SexprError::elab("`:record` fields must be `(name expr)`"));
                    };
                    if kv.len() != 2 {
                        return Err(SexprError::elab("`:record` fields must be `(name expr)`"));
                    }
                    let k = expect_atom(&kv[0], "field name")?.to_string();
                    if !crate::path::is_valid_slot_segment(&k) {
                        return Err(SexprError::elab(format!(
                            "invalid `:record` field name `{k}`"
                        )));
                    }
                    let v = self.elab_term(&kv[1])?;
                    fields.push((k, v));
                }
                Ok(ObjTerm::RecordVal(fields))
            }
            "new" => {
                if items.len() < 2 {
                    return Err(SexprError::elab(
                        "`:new` syntax is `(:new StructPath (field expr)...)`",
                    ));
                }
                let (depth, spath, is_unfold) = parse_type_target(&items[1], ":new struct schema")?;
                self.record_dep(false, depth, spath.clone(), is_unfold);
                let mut fields = Vec::with_capacity(items.len() - 2);
                for f in &items[2..] {
                    let Sexpr::List(kv) = f else {
                        return Err(SexprError::elab("`:new` field must be `(field expr)`"));
                    };
                    if kv.len() != 2 {
                        return Err(SexprError::elab("`:new` field must be `(field expr)`"));
                    }
                    let fname = expect_atom(&kv[0], "struct field")?.to_string();
                    if !crate::path::is_valid_slot_segment(&fname) {
                        return Err(SexprError::elab(format!(
                            "invalid `:new` field name `{fname}`"
                        )));
                    }
                    let fval = self.elab_term(&kv[1])?;
                    fields.push((fname, fval));
                }
                Ok(ObjTerm::NewStruct {
                    schema: SchemaRef::Final { depth, path: spath },
                    fields,
                })
            }
            "with" => {
                if items.len() < 3 {
                    return Err(SexprError::elab(
                        "`:with` syntax is `(:with StructPath scrutinee (field expr)...)`",
                    ));
                }
                let (depth, spath, is_unfold) =
                    parse_type_target(&items[1], ":with struct schema")?;
                self.record_dep(false, depth, spath.clone(), is_unfold);
                let base = Box::new(self.elab_term(&items[2])?);
                let mut updates = Vec::with_capacity(items.len() - 3);
                for u in &items[3..] {
                    let Sexpr::List(kv) = u else {
                        return Err(SexprError::elab("`:with` update must be `(field expr)`"));
                    };
                    if kv.len() != 2 {
                        return Err(SexprError::elab("`:with` update must be `(field expr)`"));
                    }
                    let fname = expect_atom(&kv[0], "update field")?.to_string();
                    if !crate::path::is_valid_slot_segment(&fname) {
                        return Err(SexprError::elab(format!(
                            "invalid `:with` field name `{fname}`"
                        )));
                    }
                    let fval = self.elab_term(&kv[1])?;
                    updates.push((fname, fval));
                }
                Ok(ObjTerm::WithStruct {
                    schema: SchemaRef::Final { depth, path: spath },
                    base,
                    updates,
                })
            }
            "proj" => {
                expect_len(":proj", items, 3)?;
                let expr = self.elab_term(&items[1])?;
                let field = expect_atom(&items[2], ":proj field")?.to_string();
                if !crate::path::is_valid_slot_segment(&field) {
                    return Err(SexprError::elab(format!(
                        "invalid `:proj` field name `{field}`"
                    )));
                }
                Ok(ObjTerm::proj(expr, field))
            }
            "Array" => {
                expect_len(":Array", items, 3)?;
                Ok(ObjTerm::array_ty(
                    self.elab_term(&items[1])?,
                    self.elab_term(&items[2])?,
                ))
            }
            "Lazy" => {
                expect_len(":Lazy", items, 2)?;
                Ok(ObjTerm::lazy_ty(self.elab_term(&items[1])?))
            }
            "lazy" => {
                expect_len(":lazy", items, 2)?;
                Ok(ObjTerm::lazy_val(self.elab_term(&items[1])?))
            }
            "force" => {
                expect_len(":force", items, 2)?;
                Ok(ObjTerm::force(self.elab_term(&items[1])?))
            }
            "IsFlat" => {
                expect_len(":IsFlat", items, 2)?;
                Ok(ObjTerm::is_flat(self.elab_term(&items[1])?))
            }
            "flat-proof" => {
                expect_len(":flat-proof", items, 2)?;
                Ok(ObjTerm::flat_proof(self.elab_term(&items[1])?))
            }
            "Eq" => {
                expect_len(":Eq", items, 4)?;
                Ok(ObjTerm::eq(
                    self.elab_term(&items[1])?,
                    self.elab_term(&items[2])?,
                    self.elab_term(&items[3])?,
                ))
            }
            "refl" => {
                expect_len(":refl", items, 3)?;
                Ok(ObjTerm::refl(
                    self.elab_term(&items[1])?,
                    self.elab_term(&items[2])?,
                ))
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn elab_kw_data_match(&mut self, kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        match kw {
            "Data" => {
                if items.len() < 2 {
                    return Err(SexprError::elab("`:Data` requires a type name"));
                }
                let (depth, dpath, is_unfold) = parse_type_target(&items[1], ":Data name")?;
                self.record_dep(false, depth, dpath.clone(), is_unfold);
                let mut args = Vec::with_capacity(items.len() - 2);
                for a in &items[2..] {
                    args.push(self.elab_term(a)?);
                }
                Ok(ObjTerm::DataTy {
                    data: SchemaRef::Final { depth, path: dpath },
                    args,
                })
            }
            "ctor" => {
                if items.len() < 2 {
                    return Err(SexprError::elab(
                        "`:ctor` syntax is `(:ctor DataPath.CtorName [(:type-args ...)] fields...)`",
                    ));
                }
                let (raw_target, is_unfold) = match &items[1] {
                    Sexpr::List(sub)
                        if sub.len() == 2
                            && matches!(&sub[0], Sexpr::Atom(a) if a == ":unfold") =>
                    {
                        (expect_atom(&sub[1], ":ctor :unfold target")?, true)
                    }
                    other => (expect_atom(other, ":ctor target")?, false),
                };
                let up_depth = raw_target.bytes().take_while(|&b| b == b'^').count();
                let target_rest = &raw_target[up_depth..];
                let (depth, dpath, cname) = if let Some(after_dot) = target_rest.strip_prefix('.') {
                    if !crate::path::is_valid_slot_segment(after_dot) {
                        return Err(SexprError::elab(format!(
                            "`:ctor` self-target must be `[`^`*].<CtorName>` with a valid segment, got '{raw_target}'"
                        )));
                    }
                    (up_depth, SlotPath(Vec::new()), after_dot.to_string())
                } else {
                    let (is_prior, depth, full_p) = parse_surface_slot_ref(raw_target)?;
                    if is_prior || full_p.0.len() < 2 {
                        return Err(SexprError::elab(format!(
                            "`:ctor` target must be `<DataPath>.<CtorName>` or `.<CtorName>`, got '{raw_target}'"
                        )));
                    }
                    let cname = full_p.leaf_name().unwrap().to_string();
                    let dpath = full_p.parent().unwrap();
                    (depth, dpath, cname)
                };
                self.record_dep(false, depth, dpath.clone(), is_unfold);

                let mut arg_start = 2;
                let mut type_args = Vec::new();
                if let Some(Sexpr::List(ta_items)) = items.get(2)
                    && matches!(ta_items.first(), Some(Sexpr::Atom(a)) if a == ":type-args")
                {
                    for ta in &ta_items[1..] {
                        type_args.push(self.elab_term(ta)?);
                    }
                    arg_start = 3;
                }
                let mut fields = Vec::with_capacity(items.len() - arg_start);
                for f in &items[arg_start..] {
                    fields.push(self.elab_term(f)?);
                }
                Ok(ObjTerm::Ctor {
                    data: SchemaRef::Final { depth, path: dpath },
                    ctor: ObjCtorRef::ByName(cname),
                    type_args,
                    fields,
                })
            }
            "match" => {
                if items.len() < 4 {
                    return Err(SexprError::elab(
                        "`:match` syntax is `(:match scrut DataPath ret-ty (:arm Ctor (vars...) body)...)`",
                    ));
                }
                let scrut = Box::new(self.elab_term(&items[1])?);
                let (depth, dpath, is_unfold) = parse_type_target(&items[2], ":match data type")?;
                self.record_dep(false, depth, dpath.clone(), is_unfold);
                let (motive_arity, ret_ty) = match &items[3] {
                    Sexpr::List(mp)
                        if mp.len() == 3 && matches!(&mp[0], Sexpr::Atom(s) if s == ":motive") =>
                    {
                        let Sexpr::List(mvars) = &mp[1] else {
                            return Err(SexprError::elab(
                                "`:motive` binders must be a list `(:motive (~i0 ... ~s) RetTy)`",
                            ));
                        };
                        if mvars.is_empty() {
                            return Err(SexprError::elab(
                                "`:motive` requires at least one binder (scrutinee)",
                            ));
                        }
                        self.check_flat_chain(":motive", mvars.len())?;
                        let mut pushed = 0usize;
                        for mv in mvars {
                            let (mm, mn) = parse_local_sigil(expect_atom(mv, "motive var")?)?;
                            if let Err(e) = self.push_local(mm, mn) {
                                for _ in 0..pushed {
                                    self.pop_local();
                                }
                                return Err(e);
                            }
                            pushed += 1;
                        }
                        let r = self.elab_term(&mp[2]);
                        for _ in 0..pushed {
                            self.pop_local();
                        }
                        (pushed, Box::new(r?))
                    }
                    other => (0, Box::new(self.elab_term(other)?)),
                };

                let mut arms = Vec::with_capacity(items.len() - 4);
                for a in &items[4..] {
                    let Sexpr::List(ap) = a else {
                        return Err(SexprError::elab(
                            "`:match` arm must be `(:arm CtorName (vars...) body)`",
                        ));
                    };
                    if ap.len() != 4 || !matches!(&ap[0], Sexpr::Atom(s) if s == ":arm") {
                        return Err(SexprError::elab(
                            "`:match` arm must be `(:arm CtorName (vars...) body)`",
                        ));
                    }
                    let cname = expect_atom(&ap[1], "arm constructor name")?.to_string();
                    if !crate::path::is_valid_slot_segment(&cname) {
                        return Err(SexprError::elab(format!(
                            "invalid `:arm` constructor name `{cname}`"
                        )));
                    }
                    let Sexpr::List(vlist) = &ap[2] else {
                        return Err(SexprError::elab("`:arm` vars must be a list"));
                    };
                    let added = vlist.len();
                    self.check_flat_chain(":arm", added)?;
                    let mut arm_binders = Vec::with_capacity(added);
                    for v in vlist {
                        let (vm, vn) = parse_local_sigil(expect_atom(v, "match field var")?)?;
                        self.push_local(vm, vn.clone())?;
                        arm_binders.push(vm);
                    }
                    let extra = added.saturating_sub(1);
                    self.ast_depth += extra;
                    let body_res = self.elab_term(&ap[3]);
                    self.ast_depth -= extra;
                    let body = match body_res {
                        Ok(b) => b,
                        Err(e) => {
                            for _ in 0..added {
                                self.pop_local();
                            }
                            return Err(e);
                        }
                    };
                    for _ in 0..added {
                        self.pop_local();
                    }
                    arms.push(ObjNamedMatchArm {
                        ctor_name: cname,
                        binders: arm_binders,
                        body,
                    });
                }
                Ok(ObjTerm::MatchData {
                    data: SchemaRef::Final { depth, path: dpath },
                    scrutinee: scrut,
                    motive_arity,
                    ret_ty,
                    arms,
                })
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn elab_kw_concat(&mut self, kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        let (lbl, op) = if kw == "str.concat" {
            (":str.concat", PrimOp::StrConcat)
        } else {
            (":bytes.concat", PrimOp::BytesConcat)
        };
        if items.len() < 3 {
            return Err(SexprError::elab(format!("`{lbl}` requires >= 2 args")));
        }
        let added = items.len() - 2;
        self.check_flat_chain(lbl, added)?;
        let extra = added.saturating_sub(1);
        self.ast_depth += extra;
        let res = (|| {
            let mut acc = self.elab_term(&items[1])?;
            for next in &items[2..] {
                let rhs = self.elab_term(next)?;
                acc = ObjTerm::prim(op, vec![acc, rhs]);
            }
            Ok(acc)
        })();
        self.ast_depth -= extra;
        res
    }

    #[inline(never)]
    fn elab_kw_prim(&mut self, op: PrimOp, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        let mut args = Vec::with_capacity(items.len() - 1);
        for a in &items[1..] {
            args.push(self.elab_term(a)?);
        }
        Ok(ObjTerm::prim(op, args))
    }

    #[inline(never)]
    fn elab_curried_app(&mut self, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        let added = items.len().saturating_sub(1);
        self.check_flat_chain("app", added)?;
        let extra = added.saturating_sub(1);
        self.ast_depth += extra;
        let res = (|| {
            let mut fun = self.elab_term(&items[0])?;
            for arg in &items[1..] {
                let a = self.elab_term(arg)?;
                fun = ObjTerm::app(fun, a);
            }
            Ok(fun)
        })();
        self.ast_depth -= extra;
        res
    }

    fn elab_let_binding(
        &mut self,
        mult: Usage,
        name: String,
        ty: ObjTerm,
        val_sexpr: &Sexpr,
        body_sexpr: &Sexpr,
    ) -> Result<ObjTerm, SexprError> {
        // 1. Ergonomic borrow in `:let` RHS: `(:let ($r : Ty) (:borrow !x as &rx in obs) cont)`
        if let Sexpr::List(vp) = val_sexpr
            && matches!(vp.first(), Some(Sexpr::Atom(a)) if a == ":borrow")
            && vp.len() == 6
            && matches!(&vp[2], Sexpr::Atom(a) if a == "as" || a == ":as")
            && matches!(&vp[4], Sexpr::Atom(a) if a == "in" || a == ":in")
        {
            let target_atom = expect_atom(&vp[1], ":borrow target")?;
            let (tm, tname) = parse_local_sigil(target_atom)?;
            let target_term = self.elab_term(&vp[1])?;
            let (bm, bname) = parse_local_sigil(expect_atom(&vp[3], ":borrow alias")?)?;
            self.push_local(bm, bname)?;
            let obs = self.elab_term(&vp[5])?;
            self.pop_local();
            self.push_borrow_restored(tm, tname)?;
            self.push_anon(Usage::Many);
            self.push_local(mult, name)?;
            let cont_body = self.elab_term(body_sexpr)?;
            self.pop_local();
            self.pop_local();
            self.pop_local();
            let wrapped_cont = ObjTerm::let_in(mult, ty.shift(2, 0), ObjTerm::Var(0), cont_body);
            return Ok(ObjTerm::borrow(target_term, obs, wrapped_cont));
        }

        // 2. Single-call inline borrow sugar: `(:let ($r : Ty) (fn a1 &!x a2) cont)`
        if let Some((borrows, rewritten_obs)) = extract_inline_borrows(val_sexpr, self.locals.len())
        {
            return self.elab_inline_borrow_chain(
                &borrows,
                &rewritten_obs,
                mult,
                name,
                ty,
                body_sexpr,
            );
        }

        // 3. Standard `:let`
        let val = self.elab_term(val_sexpr)?;
        self.push_local(mult, name)?;
        let body = self.elab_term(body_sexpr)?;
        self.pop_local();
        Ok(ObjTerm::let_in(mult, ty, val, body))
    }

    fn elab_inline_borrow_chain(
        &mut self,
        borrows: &[(String, String)],
        rewritten_obs: &Sexpr,
        res_mult: Usage,
        res_name: String,
        res_ty: ObjTerm,
        body_sexpr: &Sexpr,
    ) -> Result<ObjTerm, SexprError> {
        if borrows.len() > 1 {
            return Err(SexprError::elab(
                "single-call `&!var` sugar supports borrowing one linear variable per call (it may appear multiple times); nest explicit `(:borrow ...)` to borrow multiple distinct variables",
            ));
        }
        let (tname, bname) = &borrows[0];
        let target_term = self.elab_atom(tname)?;
        self.push_local(Usage::Many, bname.clone())?;
        let obs = self.elab_term(rewritten_obs)?;
        self.pop_local();
        self.push_local(Usage::One, tname.clone())?;
        self.push_anon(Usage::Many);
        self.push_local(res_mult, res_name)?;
        let cont_body = self.elab_term(body_sexpr)?;
        self.pop_local();
        self.pop_local();
        self.pop_local();
        let wrapped = ObjTerm::let_in(res_mult, res_ty.shift(2, 0), ObjTerm::Var(0), cont_body);
        Ok(ObjTerm::borrow(target_term, obs, wrapped))
    }

    fn elab_let_star(
        &mut self,
        bindings: &[Sexpr],
        body_sexpr: &Sexpr,
    ) -> Result<ObjTerm, SexprError> {
        enum LetStarStep {
            Let {
                mult: Usage,
                ty: ObjTerm,
                val: ObjTerm,
            },
            Borrow {
                target: ObjTerm,
                obs: ObjTerm,
                mult: Usage,
                ty: ObjTerm,
            },
        }
        if bindings.len() > crate::envelope::MAX_LET_CHAIN {
            return Err(SexprError::elab(format!(
                "`:let*` exceeds maximum chain length ({})",
                crate::envelope::MAX_LET_CHAIN
            )));
        }
        let mut steps = Vec::with_capacity(bindings.len());
        let mut borrow_steps = 0usize;
        let max_borrow_steps = crate::envelope::MAX_WIRE_DEPTH / 2;
        let saved_ast = self.ast_depth;
        let mut pushed_locals = 0usize;
        let inner_res: Result<ObjTerm, SexprError> = (|| {
            for b in bindings {
                let Sexpr::List(parts) = b else {
                    return Err(SexprError::elab("`:let*` binding must be a list"));
                };
                let (mult, name, ty, val_sexpr) = if parts.len() == 2 {
                    let (m, n, t) = self.parse_value_binder(&parts[0])?;
                    (m, n, t, &parts[1])
                } else if parts.len() == 4 && matches!(&parts[1], Sexpr::Atom(s) if s == ":") {
                    let raw_n = expect_atom(&parts[0], "binder name")?;
                    let (m, n) = parse_local_sigil(raw_n)?;
                    let t = self.elab_term(&parts[2])?;
                    (m, n, t, &parts[3])
                } else {
                    return Err(SexprError::elab(
                        "`:let*` binding must be `(($x : Ty) val)` or `($x : Ty val)`",
                    ));
                };

                if let Sexpr::List(vp) = val_sexpr
                    && matches!(vp.first(), Some(Sexpr::Atom(a)) if a == ":borrow")
                    && vp.len() == 6
                    && matches!(&vp[2], Sexpr::Atom(a) if a == "as" || a == ":as")
                    && matches!(&vp[4], Sexpr::Atom(a) if a == "in" || a == ":in")
                {
                    borrow_steps += 1;
                    if borrow_steps > max_borrow_steps {
                        return Err(SexprError::elab(format!(
                            "`:let*` exceeds maximum nested `:borrow` steps ({max_borrow_steps})"
                        )));
                    }
                    if self.ast_depth >= MAX_NON_LET_DEPTH {
                        return Err(SexprError::elab(format!(
                            "`:let*` `:borrow` chain depth ({}) exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})",
                            self.ast_depth
                        )));
                    }
                    let (tm, tname) = parse_local_sigil(expect_atom(&vp[1], ":borrow target")?)?;
                    let target = self.elab_term(&vp[1])?;
                    let (bm, bname) = parse_local_sigil(expect_atom(&vp[3], ":borrow alias")?)?;
                    self.push_local(bm, bname)?;
                    let obs_res = self.elab_term(&vp[5]);
                    self.pop_local();
                    let obs = obs_res?;
                    self.ast_depth += 1;
                    self.push_borrow_restored(tm, tname)?;
                    pushed_locals += 1;
                    self.push_anon(Usage::Many);
                    pushed_locals += 1;
                    self.push_local(mult, name)?;
                    pushed_locals += 1;
                    steps.push(LetStarStep::Borrow {
                        target,
                        obs,
                        mult,
                        ty,
                    });
                } else if let Some((borrows, rewritten_obs)) =
                    extract_inline_borrows(val_sexpr, self.locals.len())
                {
                    borrow_steps += 1;
                    if borrow_steps > max_borrow_steps {
                        return Err(SexprError::elab(format!(
                            "`:let*` exceeds maximum nested `:borrow` steps ({max_borrow_steps})"
                        )));
                    }
                    if self.ast_depth >= MAX_NON_LET_DEPTH {
                        return Err(SexprError::elab(format!(
                            "`:let*` `:borrow` chain depth ({}) exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})",
                            self.ast_depth
                        )));
                    }
                    if borrows.len() > 1 {
                        return Err(SexprError::elab(
                            "single-call `&!var` sugar supports borrowing one linear variable per call (it may appear multiple times); nest explicit `(:borrow ...)` to borrow multiple distinct variables",
                        ));
                    }
                    let (tname, bname) = &borrows[0];
                    let target = self.elab_atom(tname)?;
                    self.push_local(Usage::Many, bname.clone())?;
                    let obs_res = self.elab_term(&rewritten_obs);
                    self.pop_local();
                    let obs = obs_res?;
                    self.ast_depth += 1;
                    self.push_local(Usage::One, tname.clone())?;
                    pushed_locals += 1;
                    self.push_anon(Usage::Many);
                    pushed_locals += 1;
                    self.push_local(mult, name)?;
                    pushed_locals += 1;
                    steps.push(LetStarStep::Borrow {
                        target,
                        obs,
                        mult,
                        ty,
                    });
                } else {
                    let val = self.elab_term(val_sexpr)?;
                    self.push_local(mult, name)?;
                    pushed_locals += 1;
                    steps.push(LetStarStep::Let { mult, ty, val });
                }
            }
            self.elab_term(body_sexpr)
        })();
        self.ast_depth = saved_ast;
        let mut body = match inner_res {
            Ok(b) => b,
            Err(e) => {
                for _ in 0..pushed_locals {
                    self.pop_local();
                }
                return Err(e);
            }
        };
        for step in steps.into_iter().rev() {
            match step {
                LetStarStep::Let { mult, ty, val } => {
                    self.pop_local();
                    body = ObjTerm::let_in(mult, ty, val, body);
                }
                LetStarStep::Borrow {
                    target,
                    obs,
                    mult,
                    ty,
                } => {
                    self.pop_local();
                    self.pop_local();
                    self.pop_local();
                    body = ObjTerm::borrow(
                        target,
                        obs,
                        ObjTerm::let_in(mult, ty.shift(2, 0), ObjTerm::Var(0), body),
                    );
                }
            }
        }
        Ok(body)
    }

    fn elab_borrow_expr(&mut self, args: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        if args.len() == 5
            && let Sexpr::List(pair) = &args[2]
            && pair.len() == 2
        {
            let target = self.elab_term(&args[0])?;
            let (bm, bname) = parse_local_sigil(expect_atom(&args[1], ":borrow alias")?)?;
            let (tm, tname) = parse_local_sigil(expect_atom(&pair[0], ":borrow restored binder")?)?;
            let (rm, rname) = parse_local_sigil(expect_atom(&pair[1], ":borrow result binder")?)?;
            self.push_local(bm, bname)?;
            let obs = self.elab_term(&args[3])?;
            self.pop_local();
            self.push_borrow_restored(tm, tname)?;
            self.push_local(rm, rname)?;
            let cont = self.elab_term(&args[4])?;
            self.pop_local();
            self.pop_local();
            return Ok(ObjTerm::borrow(target, obs, cont));
        }

        if args.len() == 6 && matches!(&args[1], Sexpr::Atom(a) if a == "as" || a == ":as") {
            let target_atom = expect_atom(&args[0], ":borrow target")?;
            let (tm, tname) = parse_local_sigil(target_atom)?;
            let target = self.elab_term(&args[0])?;
            let (bm, bname) = parse_local_sigil(expect_atom(&args[2], ":borrow alias")?)?;
            self.push_local(bm, bname)?;
            let obs = self.elab_term(&args[4])?;
            self.pop_local();
            if let Sexpr::List(rb) = &args[3]
                && rb.len() == 1
            {
                let (rm, rname) = parse_local_sigil(expect_atom(&rb[0], ":borrow result")?)?;
                self.push_borrow_restored(tm, tname)?;
                self.push_local(rm, rname)?;
                let cont = self.elab_term(&args[5])?;
                self.pop_local();
                self.pop_local();
                return Ok(ObjTerm::borrow(target, obs, cont));
            }
            let (rm, rname, rty) = self.parse_value_binder(&args[3])?;
            self.push_borrow_restored(tm, tname)?;
            self.push_anon(Usage::Many);
            self.push_local(rm, rname)?;
            let cont_body = self.elab_term(&args[5])?;
            self.pop_local();
            self.pop_local();
            self.pop_local();
            let wrapped = ObjTerm::let_in(rm, rty.shift(2, 0), ObjTerm::Var(0), cont_body);
            return Ok(ObjTerm::borrow(target, obs, wrapped));
        }

        Err(SexprError::elab(
            "`:borrow` syntax: `(:borrow !x as &rx ($r : Ty) obs cont)` or `(:borrow target &rx (!t $r) obs cont)`",
        ))
    }

    fn elab_speculate_expr(&mut self, args: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        if args.len() != 10
            || !matches!(&args[1], Sexpr::Atom(a) if a == "as" || a == ":as")
            || !matches!(&args[3], Sexpr::Atom(a) if a == "with" || a == ":with")
        {
            return Err(SexprError::elab(
                "`:speculate` syntax: `(:speculate !target as &rt with (!d : DeltaTy) init_delta primary fallback ($ok !win) commit_body)`",
            ));
        }
        let (tm, tname) = parse_local_sigil(expect_atom(&args[0], ":speculate target")?)?;
        let target = self.elab_term(&args[0])?;
        let (bm, bname) = parse_local_sigil(expect_atom(&args[2], ":speculate borrow alias")?)?;

        let Sexpr::List(res_pair) = &args[8] else {
            return Err(SexprError::elab(
                "`:speculate` commit binders must be `($ok !win)`",
            ));
        };
        if res_pair.len() != 2 {
            return Err(SexprError::elab(
                "`:speculate` commit binders must be `($ok !win)`",
            ));
        }
        let (ok_m, ok_name) = parse_local_sigil(expect_atom(&res_pair[0], ":speculate ok var")?)?;
        let (win_m, win_name) =
            parse_local_sigil(expect_atom(&res_pair[1], ":speculate win var")?)?;

        self.push_local(bm, bname)?;
        let mut elab_branch = |branch_sexpr: &Sexpr| -> Result<ObjTerm, SexprError> {
            let (dm, dname, dty) = self.parse_value_binder(&args[4])?;
            let init_t = self.elab_term(&args[5])?;
            self.push_local(dm, dname)?;
            let body_t = self.elab_term(branch_sexpr)?;
            self.pop_local();
            Ok(ObjTerm::let_in(dm, dty, init_t, body_t))
        };
        let primary = elab_branch(&args[6])?;
        let fallback = elab_branch(&args[7])?;
        self.pop_local();
        let obs = ObjTerm::try_alt(primary, fallback);

        self.push_borrow_restored(tm, tname)?;
        self.push_anon(Usage::Many);
        self.push_local(ok_m, ok_name)?;
        self.push_local(win_m, win_name)?;
        let commit_body = self.elab_term(&args[9])?;
        self.pop_local();
        self.pop_local();
        self.pop_local();
        self.pop_local();
        let cont = ObjTerm::let_pair(ObjTerm::Var(0), commit_body);
        Ok(ObjTerm::borrow(target, obs, cont))
    }

    #[inline(never)]
    fn elab_kw_state_lenses(&mut self, kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        let parse_untyped_binder = |s: &Sexpr, role: &str| -> Result<(Usage, String), SexprError> {
            match s {
                Sexpr::Atom(a) => parse_local_sigil(a),
                Sexpr::List(ps) if ps.len() == 1 => parse_local_sigil(expect_atom(&ps[0], role)?),
                _ => Err(SexprError::elab(format!(
                    "{role} must be `(!x)` / `($x)` or a local sigil atom"
                ))),
            }
        };
        match kw {
            "focus" => {
                // `(:focus StructPath base field (!x) body)`
                expect_len(":focus", items, 6)?;
                let (depth, spath, is_unfold) =
                    parse_type_target(&items[1], ":focus struct schema")?;
                self.record_dep(false, depth, spath.clone(), is_unfold);
                let base = Box::new(self.elab_term(&items[2])?);
                let field = expect_atom(&items[3], ":focus field name")?.to_string();
                if !crate::path::is_valid_slot_segment(&field) {
                    return Err(SexprError::elab(format!(
                        "invalid `:focus` field `{field}`"
                    )));
                }
                let (bm, bname) = parse_untyped_binder(&items[4], ":focus binder")?;
                self.push_local(bm, bname)?;
                let body = self.elab_term(&items[5]);
                self.pop_local();
                Ok(ObjTerm::FocusField {
                    schema: SchemaRef::Final { depth, path: spath },
                    base,
                    field,
                    body: Box::new(body?),
                })
            }
            "zoom" => {
                // `(:zoom OuterStruct base SubStruct (!sub) body)`
                expect_len(":zoom", items, 6)?;
                let (od, opath, o_unf) = parse_type_target(&items[1], ":zoom outer schema")?;
                self.record_dep(false, od, opath.clone(), o_unf);
                let base = Box::new(self.elab_term(&items[2])?);
                let (sd, spath, s_unf) = parse_type_target(&items[3], ":zoom sub schema")?;
                self.record_dep(false, sd, spath.clone(), s_unf);
                let (bm, bname) = parse_untyped_binder(&items[4], ":zoom binder")?;
                self.push_local(bm, bname)?;
                let body = self.elab_term(&items[5]);
                self.pop_local();
                Ok(ObjTerm::ZoomStruct {
                    outer: SchemaRef::Final {
                        depth: od,
                        path: opath,
                    },
                    sub: SchemaRef::Final {
                        depth: sd,
                        path: spath,
                    },
                    base,
                    body: Box::new(body?),
                    result_ty: None,
                })
            }
            "zoom-pair" => {
                // `(:zoom-pair OuterStruct base SubStruct (!sub) ResTy body)`
                expect_len(":zoom-pair", items, 7)?;
                let (od, opath, o_unf) = parse_type_target(&items[1], ":zoom-pair outer schema")?;
                self.record_dep(false, od, opath.clone(), o_unf);
                let base = Box::new(self.elab_term(&items[2])?);
                let (sd, spath, s_unf) = parse_type_target(&items[3], ":zoom-pair sub schema")?;
                self.record_dep(false, sd, spath.clone(), s_unf);
                let (bm, bname) = parse_untyped_binder(&items[4], ":zoom-pair binder")?;
                let result_ty = Box::new(self.elab_term(&items[5])?);
                self.push_local(bm, bname)?;
                let body = self.elab_term(&items[6]);
                self.pop_local();
                Ok(ObjTerm::ZoomStruct {
                    outer: SchemaRef::Final {
                        depth: od,
                        path: opath,
                    },
                    sub: SchemaRef::Final {
                        depth: sd,
                        path: spath,
                    },
                    base,
                    body: Box::new(body?),
                    result_ty: Some(result_ty),
                })
            }
            "split-state" => {
                // `(:split-state Outer base Left Right ((!l) (!r)) [:borrow field &rf] body)`
                if items.len() != 7 && items.len() != 10 {
                    return Err(SexprError::elab(
                        "`:split-state` syntax: `(:split-state Outer base Left Right ((!l) (!r)) [:borrow field &rf] body)`",
                    ));
                }
                let (od, opath, o_unf) = parse_type_target(&items[1], ":split-state outer schema")?;
                self.record_dep(false, od, opath.clone(), o_unf);
                let base = Box::new(self.elab_term(&items[2])?);
                let (ld, lpath, l_unf) = parse_type_target(&items[3], ":split-state left schema")?;
                self.record_dep(false, ld, lpath.clone(), l_unf);
                let (rd, rpath, r_unf) = parse_type_target(&items[4], ":split-state right schema")?;
                self.record_dep(false, rd, rpath.clone(), r_unf);
                let Sexpr::List(lr) = &items[5] else {
                    return Err(SexprError::elab(
                        "`:split-state` binders must be `((!l) (!r))` or `(!l !r)`",
                    ));
                };
                if lr.len() != 2 {
                    return Err(SexprError::elab(
                        "`:split-state` requires exactly 2 sub-row binders `(!l !r)`",
                    ));
                }
                let (lm, lname) = parse_untyped_binder(&lr[0], ":split-state left binder")?;
                let (rm, rname) = parse_untyped_binder(&lr[1], ":split-state right binder")?;

                let (borrow_field, body_sexpr, borrow_binder) = if items.len() == 10 {
                    if !matches!(&items[6], Sexpr::Atom(a) if a == ":borrow" || a == "borrow") {
                        return Err(SexprError::elab(
                            "`:split-state` optional borrow clause must be `:borrow field &rf`",
                        ));
                    }
                    let bf = expect_atom(&items[7], ":split-state borrow field")?.to_string();
                    if !crate::path::is_valid_slot_segment(&bf) {
                        return Err(SexprError::elab(format!(
                            "invalid `:split-state` borrow field `{bf}`"
                        )));
                    }
                    let (bm, bname) = parse_untyped_binder(&items[8], ":split-state borrow alias")?;
                    (Some(bf), &items[9], Some((bm, bname)))
                } else {
                    (None, &items[6], None)
                };

                if let Some((bm, bname)) = borrow_binder {
                    self.push_local(bm, bname)?;
                }
                self.push_local(lm, lname)?;
                self.push_local(rm, rname)?;
                let body = self.elab_term(body_sexpr);
                self.pop_local();
                self.pop_local();
                if borrow_field.is_some() {
                    self.pop_local();
                }
                Ok(ObjTerm::SplitState {
                    outer: SchemaRef::Final {
                        depth: od,
                        path: opath,
                    },
                    left: SchemaRef::Final {
                        depth: ld,
                        path: lpath,
                    },
                    right: SchemaRef::Final {
                        depth: rd,
                        path: rpath,
                    },
                    base,
                    borrow_field,
                    body: Box::new(body?),
                })
            }
            "state" => self.elab_state_block(&items[1..]),
            _ => unreachable!(),
        }
    }

    fn elab_state_block(&mut self, args: &[Sexpr]) -> Result<ObjTerm, SexprError> {
        // `(:state (!st : StateTy) step1 step2 ... final_expr)`
        // `R2V-S2-06`: elaborate `StateTy` once, meter upfront against `MAX_ELAB_NODES`, and
        // elaborate all steps iteratively in `O(1)` recursion depth (supporting up to `MAX_LET_CHAIN`
        // steps without cloning raw `Sexpr` ASTs or hitting `MAX_ELAB_DEPTH`).
        if args.len() < 2 {
            return Err(SexprError::elab(
                "`:state` syntax: `(:state (!st : StateTy) step... final_expr)`",
            ));
        }
        let step_count = args.len() - 2;
        if step_count > crate::envelope::MAX_LET_CHAIN {
            return Err(SexprError::elab(format!(
                "`:state` exceeds maximum chain length ({})",
                crate::envelope::MAX_LET_CHAIN
            )));
        }
        let Sexpr::List(hdr) = &args[0] else {
            return Err(SexprError::elab(
                "`:state` header must be `(!st : StateTy)`",
            ));
        };
        if hdr.len() != 3 || !matches!(&hdr[1], Sexpr::Atom(a) if a == ":") {
            return Err(SexprError::elab(
                "`:state` header must be `(!st : StateTy)`",
            ));
        }
        let var_atom = expect_atom(&hdr[0], ":state var")?.to_string();
        let (st_mult, var_name, state_ty) = self.parse_value_binder(&args[0])?;
        if st_mult != Usage::One {
            return Err(SexprError::elab(
                "`:state` active state variable must carry linear `!` sigil (e.g. `(!st : StateTy)`)",
            ));
        }
        let ty_sexpr = &hdr[2];
        let ty_nodes = count_obj_nodes_capped(&state_ty, MAX_ELAB_NODES + 1);
        let inject_state = |call: &Sexpr| -> Sexpr {
            match call {
                Sexpr::List(parts)
                    if parts.len() == 2 && matches!(&parts[0], Sexpr::Atom(a) if a == "=") =>
                {
                    parts[1].clone()
                }
                Sexpr::List(parts)
                    if parts.len() >= 2 && matches!(&parts[0], Sexpr::Atom(a) if a == ":auto") =>
                {
                    let mut out = Vec::with_capacity(parts.len() + 1);
                    out.push(parts[0].clone());
                    out.push(parts[1].clone());
                    out.push(Sexpr::Atom(var_atom.clone()));
                    out.extend_from_slice(&parts[2..]);
                    Sexpr::List(out)
                }
                Sexpr::List(parts) if !parts.is_empty() => {
                    let mut out = Vec::with_capacity(parts.len() + 1);
                    out.push(parts[0].clone());
                    out.push(Sexpr::Atom(var_atom.clone()));
                    out.extend_from_slice(&parts[1..]);
                    Sexpr::List(out)
                }
                other => other.clone(),
            }
        };

        enum StateFrame {
            Let {
                mult: Usage,
                ty: ObjTerm,
                val: ObjTerm,
            },
            LetPair {
                pair: ObjTerm,
                wrap_let: Option<(Usage, ObjTerm)>,
            },
            Borrow {
                target: ObjTerm,
                obs: ObjTerm,
                wrap_let: Option<(Usage, ObjTerm)>,
            },
        }

        const MAX_ELAB_DEPTH: usize = 64;
        let parse_untyped_binder = |s: &Sexpr, role: &str| -> Result<(Usage, String), SexprError> {
            match s {
                Sexpr::Atom(a) => parse_local_sigil(a),
                Sexpr::List(ps) if ps.len() == 1 => parse_local_sigil(expect_atom(&ps[0], role)?),
                _ => Err(SexprError::elab(format!(
                    "{role} must be `(!x)` / `($x)` or a local sigil atom"
                ))),
            }
        };
        let saved_locals = self.locals.len();
        let saved_ast_depth = self.ast_depth;
        let res = (|| -> Result<ObjTerm, SexprError> {
            let mut frames: Vec<StateFrame> = Vec::with_capacity(step_count);
            let mut locals_added: usize = 0;
            let mut non_let_depth: usize = 0;
            let state_atom = Sexpr::Atom(var_atom.clone());

            for step in &args[1..args.len() - 1] {
                self.charge_nodes(1)?;
                match step {
                    // `(:let ($x : Ty) val)`
                    Sexpr::List(p)
                        if p.len() == 3 && matches!(&p[0], Sexpr::Atom(a) if a == ":let") =>
                    {
                        let (mult, name, ty) = self.parse_value_binder(&p[1])?;
                        let val = self.elab_term(&p[2])?;
                        self.push_local(mult, name)?;
                        locals_added += 1;
                        frames.push(StateFrame::Let { mult, ty, val });
                    }
                    // `(:peek ($x : Ty) (&s) obs)`
                    Sexpr::List(p)
                        if p.len() == 4 && matches!(&p[0], Sexpr::Atom(a) if a == ":peek") =>
                    {
                        non_let_depth += 1;
                        if self.elab_depth + non_let_depth > MAX_ELAB_DEPTH {
                            return Err(SexprError::elab(format!(
                                "S-expression exceeds maximum nesting depth ({MAX_ELAB_DEPTH})"
                            )));
                        }
                        if self.ast_depth >= MAX_NON_LET_DEPTH {
                            return Err(SexprError::elab(format!(
                                "`:state` `:peek` chain exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})"
                            )));
                        }
                        self.ast_depth += 1;
                        let alias_sexpr = match &p[2] {
                            Sexpr::Atom(_) => &p[2],
                            Sexpr::List(al) if al.len() == 1 => &al[0],
                            _ => {
                                return Err(SexprError::elab(
                                    "`:state` `:peek` borrow alias must be `(&s)` or `&s`",
                                ));
                            }
                        };
                        let target = self.elab_term(&state_atom)?;
                        let (bm, bname) =
                            parse_local_sigil(expect_atom(alias_sexpr, ":borrow alias")?)?;
                        self.push_local(bm, bname)?;
                        let obs = self.elab_term(&p[3])?;
                        self.pop_local();
                        if let Sexpr::List(rb) = &p[1]
                            && rb.len() == 1
                        {
                            let (rm, rname) =
                                parse_local_sigil(expect_atom(&rb[0], ":borrow result")?)?;
                            self.push_borrow_restored(Usage::One, var_name.clone())?;
                            self.push_local(rm, rname)?;
                            locals_added += 2;
                            frames.push(StateFrame::Borrow {
                                target,
                                obs,
                                wrap_let: None,
                            });
                        } else {
                            let (rm, rname, rty) = self.parse_value_binder(&p[1])?;
                            self.push_borrow_restored(Usage::One, var_name.clone())?;
                            self.push_anon(Usage::Many);
                            self.push_local(rm, rname)?;
                            locals_added += 3;
                            frames.push(StateFrame::Borrow {
                                target,
                                obs,
                                wrap_let: Some((rm, rty.shift(2, 0))),
                            });
                        }
                    }
                    // `(:focus field (!x) body)`
                    Sexpr::List(p)
                        if p.len() == 4 && matches!(&p[0], Sexpr::Atom(a) if a == ":focus") =>
                    {
                        self.charge_nodes(ty_nodes)?;
                        let (od, opath, o_unf) =
                            parse_type_target(ty_sexpr, ":focus struct schema")?;
                        self.record_dep(false, od, opath.clone(), o_unf);
                        let base = Box::new(self.elab_term(&state_atom)?);
                        let field = expect_atom(&p[1], ":focus field name")?.to_string();
                        if !crate::path::is_valid_slot_segment(&field) {
                            return Err(SexprError::elab(format!(
                                "invalid `:focus` field `{field}`"
                            )));
                        }
                        let (bm, bname) = parse_untyped_binder(&p[2], ":focus binder")?;
                        self.push_local(bm, bname)?;
                        let body = self.elab_term(&p[3])?;
                        self.pop_local();
                        let rhs = ObjTerm::FocusField {
                            schema: SchemaRef::Final {
                                depth: od,
                                path: opath,
                            },
                            base,
                            field,
                            body: Box::new(body),
                        };
                        let ty = state_ty.shift(locals_added as isize, 0);
                        self.push_local(Usage::One, var_name.clone())?;
                        locals_added += 1;
                        frames.push(StateFrame::Let {
                            mult: Usage::One,
                            ty,
                            val: rhs,
                        });
                    }
                    // `(:zoom Sub (!sub) body)`
                    Sexpr::List(p)
                        if p.len() == 4 && matches!(&p[0], Sexpr::Atom(a) if a == ":zoom") =>
                    {
                        self.charge_nodes(ty_nodes)?;
                        let (od, opath, o_unf) = parse_type_target(ty_sexpr, ":zoom outer schema")?;
                        self.record_dep(false, od, opath.clone(), o_unf);
                        let base = Box::new(self.elab_term(&state_atom)?);
                        let (sd, spath, s_unf) = parse_type_target(&p[1], ":zoom sub schema")?;
                        self.record_dep(false, sd, spath.clone(), s_unf);
                        let (bm, bname) = parse_untyped_binder(&p[2], ":zoom binder")?;
                        self.push_local(bm, bname)?;
                        let body = self.elab_term(&p[3])?;
                        self.pop_local();
                        let rhs = ObjTerm::ZoomStruct {
                            outer: SchemaRef::Final {
                                depth: od,
                                path: opath,
                            },
                            sub: SchemaRef::Final {
                                depth: sd,
                                path: spath,
                            },
                            base,
                            body: Box::new(body),
                            result_ty: None,
                        };
                        let ty = state_ty.shift(locals_added as isize, 0);
                        self.push_local(Usage::One, var_name.clone())?;
                        locals_added += 1;
                        frames.push(StateFrame::Let {
                            mult: Usage::One,
                            ty,
                            val: rhs,
                        });
                    }
                    // `(:split Left Right ((!l) (!r)) [:borrow f &rf] body)`
                    Sexpr::List(p)
                        if (p.len() == 5 || p.len() == 8)
                            && matches!(&p[0], Sexpr::Atom(a) if a == ":split") =>
                    {
                        self.charge_nodes(ty_nodes)?;
                        let (od, opath, o_unf) =
                            parse_type_target(ty_sexpr, ":split-state outer schema")?;
                        self.record_dep(false, od, opath.clone(), o_unf);
                        let base = Box::new(self.elab_term(&state_atom)?);
                        let (ld, lpath, l_unf) =
                            parse_type_target(&p[1], ":split-state left schema")?;
                        self.record_dep(false, ld, lpath.clone(), l_unf);
                        let (rd, rpath, r_unf) =
                            parse_type_target(&p[2], ":split-state right schema")?;
                        self.record_dep(false, rd, rpath.clone(), r_unf);
                        let Sexpr::List(lr) = &p[3] else {
                            return Err(SexprError::elab(
                                "`:split-state` binders must be `((!l) (!r))` or `(!l !r)`",
                            ));
                        };
                        if lr.len() != 2 {
                            return Err(SexprError::elab(
                                "`:split-state` requires exactly 2 sub-row binders `(!l !r)`",
                            ));
                        }
                        let (lm, lname) = parse_untyped_binder(&lr[0], ":split-state left binder")?;
                        let (rm, rname) =
                            parse_untyped_binder(&lr[1], ":split-state right binder")?;
                        let (borrow_field, body_sexpr, borrow_binder) = if p.len() == 8 {
                            if !matches!(&p[4], Sexpr::Atom(a) if a == ":borrow" || a == "borrow") {
                                return Err(SexprError::elab(
                                    "`:split-state` optional borrow clause must be `:borrow field &rf`",
                                ));
                            }
                            let bf = expect_atom(&p[5], ":split-state borrow field")?.to_string();
                            if !crate::path::is_valid_slot_segment(&bf) {
                                return Err(SexprError::elab(format!(
                                    "invalid `:split-state` borrow field `{bf}`"
                                )));
                            }
                            let (bm, bname) =
                                parse_untyped_binder(&p[6], ":split-state borrow alias")?;
                            (Some(bf), &p[7], Some((bm, bname)))
                        } else {
                            (None, &p[4], None)
                        };
                        if let Some((bm, bname)) = borrow_binder {
                            self.push_local(bm, bname)?;
                        }
                        self.push_local(lm, lname)?;
                        self.push_local(rm, rname)?;
                        let body = self.elab_term(body_sexpr)?;
                        self.pop_local();
                        self.pop_local();
                        if borrow_field.is_some() {
                            self.pop_local();
                        }
                        let rhs = ObjTerm::SplitState {
                            outer: SchemaRef::Final {
                                depth: od,
                                path: opath,
                            },
                            left: SchemaRef::Final {
                                depth: ld,
                                path: lpath,
                            },
                            right: SchemaRef::Final {
                                depth: rd,
                                path: rpath,
                            },
                            base,
                            borrow_field,
                            body: Box::new(body),
                        };
                        let ty = state_ty.shift(locals_added as isize, 0);
                        self.push_local(Usage::One, var_name.clone())?;
                        locals_added += 1;
                        frames.push(StateFrame::Let {
                            mult: Usage::One,
                            ty,
                            val: rhs,
                        });
                    }
                    // `(($r : ResTy) <- rhs)` or `($r <- rhs)`
                    Sexpr::List(p)
                        if p.len() == 3 && matches!(&p[1], Sexpr::Atom(a) if a == "<-") =>
                    {
                        non_let_depth += 1;
                        if self.elab_depth + non_let_depth > MAX_ELAB_DEPTH {
                            return Err(SexprError::elab(format!(
                                "S-expression exceeds maximum nesting depth ({MAX_ELAB_DEPTH})"
                            )));
                        }
                        if self.ast_depth >= MAX_NON_LET_DEPTH {
                            return Err(SexprError::elab(format!(
                                "`:state` `<-` chain exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})"
                            )));
                        }
                        self.ast_depth += 1;
                        let rhs = match &p[2] {
                            Sexpr::List(zp)
                                if zp.len() == 5
                                    && matches!(&zp[0], Sexpr::Atom(a) if a == ":zoom-pair") =>
                            {
                                let (od, opath, o_unf) =
                                    parse_type_target(ty_sexpr, ":zoom-pair outer schema")?;
                                self.record_dep(false, od, opath.clone(), o_unf);
                                let base = Box::new(self.elab_term(&state_atom)?);
                                let (sd, spath, s_unf) =
                                    parse_type_target(&zp[1], ":zoom-pair sub schema")?;
                                self.record_dep(false, sd, spath.clone(), s_unf);
                                let (bm, bname) =
                                    parse_untyped_binder(&zp[2], ":zoom-pair binder")?;
                                let result_ty = Box::new(self.elab_term(&zp[3])?);
                                self.push_local(bm, bname)?;
                                let body = self.elab_term(&zp[4])?;
                                self.pop_local();
                                ObjTerm::ZoomStruct {
                                    outer: SchemaRef::Final {
                                        depth: od,
                                        path: opath,
                                    },
                                    sub: SchemaRef::Final {
                                        depth: sd,
                                        path: spath,
                                    },
                                    base,
                                    body: Box::new(body),
                                    result_ty: Some(result_ty),
                                }
                            }
                            other => {
                                let injected = inject_state(other);
                                self.elab_term(&injected)?
                            }
                        };
                        match &p[0] {
                            Sexpr::Atom(ra) => {
                                let (rm, rname) = parse_local_sigil(ra)?;
                                self.push_local(Usage::One, var_name.clone())?;
                                self.push_local(rm, rname)?;
                                locals_added += 2;
                                frames.push(StateFrame::LetPair {
                                    pair: rhs,
                                    wrap_let: None,
                                });
                            }
                            Sexpr::List(tb)
                                if tb.len() == 3
                                    && matches!(&tb[1], Sexpr::Atom(a) if a == ":") =>
                            {
                                let raw = expect_atom(&tb[0], ":state <- binder")?;
                                let (rm, rname) = parse_local_sigil(raw)?;
                                self.push_local(Usage::One, var_name.clone())?;
                                self.push_anon(rm);
                                let rty = self.elab_term(&tb[2])?;
                                self.push_local(rm, rname)?;
                                locals_added += 3;
                                frames.push(StateFrame::LetPair {
                                    pair: rhs,
                                    wrap_let: Some((rm, rty)),
                                });
                            }
                            _ => {
                                return Err(SexprError::elab(
                                    "`:state` `<-` LHS must be `$r` / `!r` or `($r : Ty)` / `(!r : Ty)`",
                                ));
                            }
                        }
                    }
                    // Default: state-only step `(op args...)` -> `(:let (!st : StateTy) (op !st args...) acc)`
                    other => {
                        self.charge_nodes(ty_nodes)?;
                        let injected = inject_state(other);
                        let val = self.elab_term(&injected)?;
                        let ty = state_ty.shift(locals_added as isize, 0);
                        self.push_local(Usage::One, var_name.clone())?;
                        locals_added += 1;
                        frames.push(StateFrame::Let {
                            mult: Usage::One,
                            ty,
                            val,
                        });
                    }
                }
            }

            let mut acc = self.elab_term(&args[args.len() - 1])?;
            for frame in frames.into_iter().rev() {
                acc = match frame {
                    StateFrame::Let { mult, ty, val } => ObjTerm::let_in(mult, ty, val, acc),
                    StateFrame::LetPair { pair, wrap_let } => {
                        let body = if let Some((rm, rty)) = wrap_let {
                            ObjTerm::let_in(rm, rty, ObjTerm::Var(0), acc)
                        } else {
                            acc
                        };
                        ObjTerm::let_pair(pair, body)
                    }
                    StateFrame::Borrow {
                        target,
                        obs,
                        wrap_let,
                    } => {
                        let cont = if let Some((rm, rty_shifted)) = wrap_let {
                            ObjTerm::let_in(rm, rty_shifted, ObjTerm::Var(0), acc)
                        } else {
                            acc
                        };
                        ObjTerm::borrow(target, obs, cont)
                    }
                };
            }
            Ok(acc)
        })();
        self.locals.truncate(saved_locals);
        self.ast_depth = saved_ast_depth;
        res
    }

    fn parse_value_binder(&mut self, s: &Sexpr) -> Result<(Usage, String, ObjTerm), SexprError> {
        let (mult, name, spec) = self.parse_typed_binder(s)?;
        match spec {
            BinderSpec::Typed(_, ty) => Ok((mult, name, ty)),
            BinderSpec::Using(_) => Err(SexprError::elab(
                "`:using` trait bundle binder is only allowed in `:pi` / `:lam`",
            )),
        }
    }

    fn parse_typed_binder(&mut self, s: &Sexpr) -> Result<(Usage, String, BinderSpec), SexprError> {
        let Sexpr::List(parts) = s else {
            return Err(SexprError::elab(
                "binder must be `($x : Ty)`, `(!c : Ty)`, `(~p : Ty)`, `(&r : Ty)`, or `(:using $m : Trait)`",
            ));
        };
        if parts.len() == 4
            && matches!(&parts[0], Sexpr::Atom(a) if a == ":using")
            && matches!(&parts[2], Sexpr::Atom(a) if a == ":")
        {
            let raw = expect_atom(&parts[1], ":using bundle var")?;
            let (mult, name) = parse_local_sigil(raw)?;
            if !name.starts_with('$') {
                return Err(SexprError::elab(
                    "`:using` trait bundle variable must carry `$` sigil (e.g. `(:using $m : Monoid)`)",
                ));
            }
            let raw_trait = expect_atom(&parts[3], ":using trait path")?;
            let (is_prior, depth, tpath) = parse_surface_slot_ref(raw_trait)?;
            if is_prior {
                return Err(SexprError::elab("`:using` trait cannot be a `prior` ref"));
            }
            return Ok((
                mult,
                name,
                BinderSpec::Using(SchemaRef::Final { depth, path: tpath }),
            ));
        }
        if parts.len() == 3 && matches!(&parts[1], Sexpr::Atom(a) if a == ":") {
            let raw = expect_atom(&parts[0], "binder name")?;
            let (mult, name) = parse_local_sigil(raw)?;
            let ty = self.elab_term(&parts[2])?;
            Ok((mult, name, BinderSpec::Typed(mult, ty)))
        } else {
            Err(SexprError::elab(
                "binder must be `($x : Ty)`, `(!c : Ty)`, `(~p : Ty)`, `(&r : Ty)`, or `(:using $m : Trait)`",
            ))
        }
    }

    fn push_binder_telescope(&mut self, s: &Sexpr) -> Result<Vec<BinderSpec>, SexprError> {
        let Sexpr::List(parts) = s else {
            return Err(SexprError::elab(
                "binder must be `($x : Ty)` or `(($x1 : T1) (!x2 : T2))`",
            ));
        };
        if parts.first().is_some_and(|p| matches!(p, Sexpr::List(_))) {
            let mut out = Vec::with_capacity(parts.len());
            let saved_ast = self.ast_depth;
            let res: Result<(), SexprError> = (|| {
                for (i, b) in parts.iter().enumerate() {
                    if i > 0 {
                        if self.ast_depth >= MAX_NON_LET_DEPTH {
                            return Err(SexprError::elab(format!(
                                "binder telescope depth ({}) exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})",
                                self.ast_depth
                            )));
                        }
                        self.ast_depth += 1;
                    }
                    let (m, n, spec) = self.parse_typed_binder(b)?;
                    self.push_local(m, n)?;
                    out.push(spec);
                }
                Ok(())
            })();
            self.ast_depth = saved_ast;
            if let Err(e) = res {
                for _ in 0..out.len() {
                    self.pop_local();
                }
                return Err(e);
            }
            Ok(out)
        } else {
            let (m, n, spec) = self.parse_typed_binder(s)?;
            self.push_local(m, n)?;
            Ok(vec![spec])
        }
    }
}

enum BinderSpec {
    Typed(Usage, ObjTerm),
    Using(SchemaRef),
}

/// Parse a standalone S-expression `ObjTerm` and return `(term, inferred_read_deps)`.
pub fn parse_term_sexpr(src: &str) -> Result<(ObjTerm, Vec<ReadDep>), SexprError> {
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
// Clause, SpecDelta, ParentEdge & `(:tx ...)` Parsing
// ============================================================================

/// Parse a full `(:tx ...)` document (or bare list of clauses/parent edits) into `TxDocument`.
pub fn parse_tx_sexpr(src: &str) -> Result<TxDocument, SexprError> {
    let sexprs = parse_sexprs(src)?;
    if sexprs.is_empty() {
        return Err(SexprError::elab("empty transaction document"));
    }
    if sexprs.len() == 1
        && let Sexpr::List(items) = &sexprs[0]
        && matches!(items.first(), Some(Sexpr::Atom(a)) if a == ":tx")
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
                    ":into" => {
                        expect_len(":into", sub, 2)?;
                        doc.into = Some(atom_or_str(&sub[1], ":into target")?);
                        continue;
                    }
                    ":expect-base" => {
                        expect_len(":expect-base", sub, 2)?;
                        doc.expect_base = Some(atom_or_str(&sub[1], ":expect-base hash")?);
                        continue;
                    }
                    ":author" => {
                        expect_len(":author", sub, 2)?;
                        doc.author = Some(atom_or_str(&sub[1], ":author")?);
                        continue;
                    }
                    ":message" => {
                        expect_len(":message", sub, 2)?;
                        doc.message = Some(atom_or_str(&sub[1], ":message")?);
                        continue;
                    }
                    _ => {}
                }
            }
            apply_delta_item(&mut doc.delta, item, 0)?;
        }
        return Ok(doc);
    }

    if sexprs.len() == 1
        && let Sexpr::List(items) = &sexprs[0]
        && matches!(items.first(), Some(Sexpr::List(_)))
    {
        let mut delta = SpecDelta::default();
        for item in items {
            apply_delta_item(&mut delta, item, 0)?;
        }
        return Ok(TxDocument {
            into: None,
            expect_base: None,
            author: None,
            message: None,
            delta,
        });
    }

    let mut delta = SpecDelta::default();
    for item in &sexprs {
        apply_delta_item(&mut delta, item, 0)?;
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
/// - `(:mutant [(:expect-qtt) | (:expect-proof <slot>...) | (:expect-vc <slot> "<vc>")] <delta>...)`
pub fn parse_mutant_sexpr(src: &str) -> Result<MutantSpec, SexprError> {
    let sexprs = parse_sexprs(src)?;
    if sexprs.is_empty() {
        return Err(SexprError::elab("empty mutant spec"));
    }
    if sexprs.len() == 1
        && let Sexpr::List(items) = &sexprs[0]
        && matches!(items.first(), Some(Sexpr::Atom(a)) if a == ":mutant")
    {
        let mut expect = MutantExpect::AutoScoped;
        let mut delta = SpecDelta::default();
        for item in &items[1..] {
            if let Sexpr::List(sub) = item
                && let Some(Sexpr::Atom(tag)) = sub.first()
            {
                match tag.as_str() {
                    ":expect-qtt" => {
                        expect_len(":expect-qtt", sub, 1)?;
                        expect = MutantExpect::QttError;
                        continue;
                    }
                    ":expect-proof" => {
                        if sub.len() < 2 {
                            return Err(SexprError::elab(
                                "`:expect-proof` requires at least 1 proof slot path",
                            ));
                        }
                        let mut slots = Vec::with_capacity(sub.len() - 1);
                        for s in &sub[1..] {
                            slots.push(SlotPath::from_dotted(&atom_or_str(s, "proof slot")?));
                        }
                        expect = MutantExpect::ProofSlots(slots);
                        continue;
                    }
                    ":expect-vc" => {
                        expect_len(":expect-vc", sub, 3)?;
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
            apply_delta_item(&mut delta, item, 0)?;
        }
        return Ok(MutantSpec { expect, delta });
    }
    let mut delta = SpecDelta::default();
    for item in &sexprs {
        apply_delta_item(&mut delta, item, 0)?;
    }
    Ok(MutantSpec {
        expect: MutantExpect::AutoScoped,
        delta,
    })
}

fn apply_delta_item(delta: &mut SpecDelta, item: &Sexpr, depth: usize) -> Result<(), SexprError> {
    if depth >= crate::envelope::MAX_DELTA_DEPTH {
        return Err(SexprError::elab(format!(
            "`:extend` nesting exceeds max depth {}",
            crate::envelope::MAX_DELTA_DEPTH
        )));
    }
    let Sexpr::List(parts) = item else {
        return Err(SexprError::elab("delta item must be a list"));
    };
    let head = parts
        .first()
        .and_then(|s| match s {
            Sexpr::Atom(a) => Some(a.as_str()),
            _ => None,
        })
        .ok_or_else(|| SexprError::elab("delta item must start with a `:verb`"))?;

    match head {
        ":add-parent" => {
            delta.add_parents.push(parse_parent_edge(&parts[1..])?);
            Ok(())
        }
        ":remove-parent" => {
            expect_len(":remove-parent", parts, 2)?;
            delta.remove_parents.push(parse_spec_hash_atom(&parts[1])?);
            Ok(())
        }
        ":replace-parents" => {
            let mut edges = Vec::new();
            for p in &parts[1..] {
                let Sexpr::List(ep) = p else {
                    return Err(SexprError::elab("`:replace-parents` entries must be lists"));
                };
                edges.push(parse_parent_edge(ep)?);
            }
            delta.replace_parents = Some(edges);
            Ok(())
        }
        ":data-header" => {
            // Inside `(:extend DataName (:data-header [:prop] [:opaque] [:linear|:unique] (params...) [: (indices...)]))`
            let (is_prop, is_opaque, mode, consumed) = parse_data_modifiers(&parts[1..])?;
            let rem = &parts[1 + consumed..];
            let (params, indices, deps) = match rem {
                [p_sexpr] => {
                    let (p, _, d) = parse_data_params_with_binders(p_sexpr)?;
                    (p, Vec::new(), d)
                }
                [p_sexpr, Sexpr::Atom(colon), idx_sexpr] if colon == ":" => {
                    let (p, pbinders, mut d) = parse_data_params_with_binders(p_sexpr)?;
                    let (idxs, ideps) = parse_data_indices_in_scope(idx_sexpr, &pbinders)?;
                    for dep in ideps {
                        if !d.contains(&dep) {
                            d.push(dep);
                        }
                    }
                    (p, idxs, d)
                }
                _ => {
                    return Err(SexprError::elab(
                        "`:data-header` syntax: `(:data-header [:prop] [:opaque] [:linear|:unique] (params...) [: (indices...)])`",
                    ));
                }
            };
            delta.clauses.push(SlotClause::new(
                SlotPath(Vec::new()),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::data_schema_indexed(
                        params, indices, is_prop, is_opaque, mode, deps,
                    ),
                },
            ));
            Ok(())
        }
        ":struct-header" => {
            let (is_opaque, mode, consumed) = parse_schema_modifiers(&parts[1..])?;
            if 1 + consumed != parts.len() {
                return Err(SexprError::elab(
                    "`:struct-header` syntax: `(:struct-header [:opaque] [:linear|:unique])`",
                ));
            }
            delta.clauses.push(SlotClause::new(
                SlotPath(Vec::new()),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::struct_schema_with(is_opaque, mode),
                },
            ));
            Ok(())
        }
        _ => {
            delta.clauses.push(parse_slot_clause(parts, depth)?);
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
    if target.starts_with('@') {
        Ok(ParentEdge::Static {
            spec: parse_spec_hash_str(target)?,
            edge_map,
        })
    } else {
        let (is_prior, depth, target_slot) = parse_surface_slot_ref(target)?;
        if is_prior {
            return Err(SexprError::elab("parent target cannot be a `prior` ref"));
        }
        Ok(ParentEdge::LateBound {
            depth,
            target_slot,
            edge_map,
        })
    }
}

fn parse_edge_map(s: &Sexpr) -> Result<EdgeMap, SexprError> {
    let Sexpr::List(parts) = s else {
        return Err(SexprError::elab(
            "EdgeMap must be `(:map ...)` or `(:split (:defs ...) (:refs ...))`",
        ));
    };
    let head = expect_atom(
        parts
            .first()
            .ok_or_else(|| SexprError::elab("empty EdgeMap"))?,
        "EdgeMap tag",
    )?;
    match head {
        ":map" => Ok(EdgeMap::unified(parse_path_map(&parts[1..])?)),
        ":split" => {
            if parts.len() != 3 {
                return Err(SexprError::elab(
                    "`:split` requires `(:defs ...)` and `(:refs ...)`",
                ));
            }
            let Sexpr::List(dp) = &parts[1] else {
                return Err(SexprError::elab("`:split` expects `(:defs ...)`"));
            };
            let Sexpr::List(rp) = &parts[2] else {
                return Err(SexprError::elab("`:split` expects `(:refs ...)`"));
            };
            if expect_atom(
                dp.first().ok_or_else(|| SexprError::elab("empty defs"))?,
                ":defs",
            )? != ":defs"
                || expect_atom(
                    rp.first().ok_or_else(|| SexprError::elab("empty refs"))?,
                    ":refs",
                )? != ":refs"
            {
                return Err(SexprError::elab(
                    "`:split` requires `(:defs ...)` and `(:refs ...)`",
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
            return Err(SexprError::elab("PathMap rule must be `(:rule lhs rhs)`"));
        };
        if parts.len() != 3 || expect_atom(&parts[0], ":rule")? != ":rule" {
            return Err(SexprError::elab("PathMap rule must be `(:rule lhs rhs)`"));
        }
        let lhs = parse_prefix_pattern(&parts[1])?;
        let rhs = match &parts[2] {
            Sexpr::Atom(a) if a == ":forbid" || a == ":none" => None,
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
    let segs: Vec<String> = if let Some(stem) = raw.strip_suffix('.') {
        let mut v: Vec<String> = if stem.is_empty() {
            vec![]
        } else {
            stem.split('.').map(String::from).collect()
        };
        v.push(String::new());
        v
    } else {
        raw.split('.').map(String::from).collect()
    };
    if crate::path::has_reserved_segment(&segs) {
        return Err(SexprError::elab(format!(
            "reserved '@'-prefixed segment forbidden in prefix pattern '{raw}'"
        )));
    }
    Ok(segs)
}

type TypedFieldsWithDeps = (Vec<(Usage, ObjTerm)>, Vec<ReadDep>);

type DataParamsWithBinders = (Vec<(Usage, ObjTerm)>, Vec<(Usage, String)>, Vec<ReadDep>);

fn parse_data_params_with_binders(s: &Sexpr) -> Result<DataParamsWithBinders, SexprError> {
    let Sexpr::List(param_items) = s else {
        return Err(SexprError::elab("`:data` parameters must be a list"));
    };
    let mut ctx = ElabCtx::default();
    let mut params = Vec::with_capacity(param_items.len());
    let mut binders = Vec::with_capacity(param_items.len());
    for p in param_items {
        let (m, pname, pty) = ctx.parse_value_binder(p)?;
        ctx.push_local(m, pname.clone())?;
        params.push((m, pty));
        binders.push((m, pname));
    }
    Ok((params, binders, ctx.into_read_deps()))
}

type CtorFieldsWithRetIndices = (Vec<(Usage, ObjTerm)>, Vec<ObjTerm>, Vec<ReadDep>);

fn parse_data_indices_in_scope(
    s: &Sexpr,
    param_binders: &[(Usage, String)],
) -> Result<TypedFieldsWithDeps, SexprError> {
    let Sexpr::List(idx_items) = s else {
        return Err(SexprError::elab("`:data` indices must be a list"));
    };
    let mut ctx = ElabCtx::default();
    for (m, pname) in param_binders {
        ctx.push_local(*m, pname.clone())?;
    }
    let mut indices = Vec::with_capacity(idx_items.len());
    for item in idx_items {
        let (m, iname, ity) = ctx.parse_value_binder(item)?;
        ctx.push_local(m, iname)?;
        indices.push((m, ity));
    }
    Ok((indices, ctx.into_read_deps()))
}

fn parse_ctor_field_list_in_scope(
    items: &[Sexpr],
    param_binders: &[(Usage, String)],
) -> Result<CtorFieldsWithRetIndices, SexprError> {
    let (field_items, ret_idx_items) =
        if items.len() >= 2 && matches!(&items[items.len() - 2], Sexpr::Atom(a) if a == ":") {
            let Sexpr::List(ridxs) = &items[items.len() - 1] else {
                return Err(SexprError::elab(
                    "constructor return indices after `:` must be a list `(idx0 ...)`",
                ));
            };
            (&items[..items.len() - 2], ridxs.as_slice())
        } else {
            (items, &[][..])
        };
    let mut ctx = ElabCtx::default();
    for (m, pname) in param_binders {
        ctx.push_local(*m, pname.clone())?;
    }
    let mut fields = Vec::with_capacity(field_items.len());
    for (fi, f) in field_items.iter().enumerate() {
        let (fm, fname, fty) = match f {
            Sexpr::List(triple)
                if triple.len() == 3 && matches!(&triple[1], Sexpr::Atom(a) if a == ":") =>
            {
                let (m, n, t) = ctx.parse_value_binder(f)?;
                (m, n, t)
            }
            Sexpr::List(pair) if pair.len() == 2 => {
                if let Ok(m) = parse_usage_marker(&pair[0]) {
                    (m, format!("__ctor_f{fi}"), ctx.elab_term(&pair[1])?)
                } else {
                    (Usage::Many, format!("__ctor_f{fi}"), ctx.elab_term(f)?)
                }
            }
            _ => (Usage::Many, format!("__ctor_f{fi}"), ctx.elab_term(f)?),
        };
        ctx.push_local(fm, fname)?;
        fields.push((fm, fty));
    }
    let mut ret_indices = Vec::with_capacity(ret_idx_items.len());
    for r in ret_idx_items {
        ret_indices.push(ctx.elab_term(r)?);
    }
    Ok((fields, ret_indices, ctx.into_read_deps()))
}

fn parse_ctor_field_list(items: &[Sexpr]) -> Result<CtorFieldsWithRetIndices, SexprError> {
    parse_ctor_field_list_in_scope(items, &[])
}

fn parse_slot_clause(parts: &[Sexpr], depth: usize) -> Result<SlotClause, SexprError> {
    if parts.len() < 2 {
        return Err(SexprError::elab("slot clause too short"));
    }
    let verb = expect_atom(&parts[0], "clause verb")?;

    // Transparent type alias sugar:
    // - `(:alias Name [: Sort] = TypeExpr)`
    // - `(:alias (Name (~p1 : Ty1) ...) [: Sort] = TypeExpr)`
    if verb == ":alias" {
        let (sort_sexpr, body_sexpr) = if parts.len() == 4
            && matches!(&parts[2], Sexpr::Atom(a) if a == "=")
        {
            (None, &parts[3])
        } else if parts.len() == 6
            && matches!(&parts[2], Sexpr::Atom(a) if a == ":")
            && matches!(&parts[4], Sexpr::Atom(a) if a == "=")
        {
            (Some(&parts[3]), &parts[5])
        } else {
            return Err(SexprError::elab(
                "`:alias` syntax: `(:alias Name [: Sort] = TypeExpr)` or `(:alias (Name (~p : Ty) ...) [: Sort] = TypeExpr)`",
            ));
        };
        let mut ctx = ElabCtx::default();
        match &parts[1] {
            Sexpr::Atom(raw_path) => {
                let path = validate_decl_slot_path(raw_path, true)?;
                let contract = match sort_sexpr {
                    Some(s) => ctx.elab_term(s)?,
                    None => ObjTerm::type_u(0),
                };
                let body_ty = ctx.elab_term(body_sexpr)?;
                return Ok(SlotClause::new(
                    path,
                    ClauseKind::Introduce {
                        contract,
                        body: SlotBody::term(body_ty, ctx.into_read_deps()),
                    },
                ));
            }
            Sexpr::List(sig) if sig.len() >= 2 => {
                let raw_path = expect_atom(&sig[0], "alias name")?;
                let path = validate_decl_slot_path(raw_path, true)?;
                ctx.check_flat_chain(":alias", sig.len() - 1)?;
                let saved_ast = ctx.ast_depth;
                let mut binders = Vec::with_capacity(sig.len() - 1);
                for (i, b) in sig[1..].iter().enumerate() {
                    if i > 0 {
                        if ctx.ast_depth >= MAX_NON_LET_DEPTH {
                            ctx.ast_depth = saved_ast;
                            return Err(SexprError::elab(format!(
                                "`:alias` binder telescope depth ({}) exceeds max non-Let AST depth ({MAX_NON_LET_DEPTH})",
                                ctx.ast_depth
                            )));
                        }
                        ctx.ast_depth += 1;
                    }
                    let (mult, name, pty) = match ctx.parse_value_binder(b) {
                        Ok(v) => v,
                        Err(e) => {
                            ctx.ast_depth = saved_ast;
                            return Err(e);
                        }
                    };
                    if let Err(e) = ctx.push_local(mult, name) {
                        ctx.ast_depth = saved_ast;
                        return Err(e);
                    }
                    binders.push((mult, pty));
                }
                ctx.ast_depth = saved_ast;
                let extra = binders.len().saturating_sub(1);
                ctx.ast_depth += extra;
                let ret_sort_res = match sort_sexpr {
                    Some(s) => ctx.elab_term(s),
                    None => Ok(ObjTerm::type_u(0)),
                };
                let body_res = ret_sort_res.and_then(|rs| Ok((rs, ctx.elab_term(body_sexpr)?)));
                ctx.ast_depth -= extra;
                let (mut contract, mut body) = body_res?;
                let mut modes = Vec::with_capacity(binders.len());
                let mut seen_one = false;
                for (mult, _) in &binders {
                    modes.push(if seen_one {
                        ResourceMode::LINEAR_UNIQUE
                    } else {
                        ResourceMode::UNRESTRICTED
                    });
                    if *mult == Usage::One {
                        seen_one = true;
                    }
                }
                for ((mult, pty), fn_mode) in binders.into_iter().zip(modes).rev() {
                    ctx.pop_local();
                    contract = ObjTerm::pi_mode(mult, fn_mode, pty.clone(), contract);
                    body = ObjTerm::lam(mult, pty, body);
                }
                return Ok(SlotClause::new(
                    path,
                    ClauseKind::Introduce {
                        contract,
                        body: SlotBody::term(body, ctx.into_read_deps()),
                    },
                ));
            }
            _ => {
                return Err(SexprError::elab(
                    "`:alias` head must be `Name` or `(Name (~p : Ty) ...)`",
                ));
            }
        }
    }

    if verb == ":data" {
        // Open variant data object sugar:
        // `(:data [:prop] [:opaque] [:linear|:unique] Name (params...) [: (indices...)] (Ctor0 Field... [: (ret_idx...)]) ...)`
        let (is_prop, is_opaque, mode, consumed) = parse_data_modifiers(&parts[1..])?;
        let after_mods = &parts[1 + consumed..];
        let raw_path = expect_atom(
            after_mods
                .first()
                .ok_or_else(|| SexprError::elab("`:data` expects a type name"))?,
            "data type name",
        )?;
        let path = validate_decl_slot_path(raw_path, true)?;
        let rest = &after_mods[1..];
        let param_sexpr = rest
            .first()
            .ok_or_else(|| SexprError::elab("`:data` expects parameter list `(...)`"))?;
        let (params, param_binders, mut pdeps) = parse_data_params_with_binders(param_sexpr)?;
        let (indices, ctor_slice) =
            if rest.len() >= 3 && matches!(&rest[1], Sexpr::Atom(a) if a == ":") {
                let (idxs, ideps) = parse_data_indices_in_scope(&rest[2], &param_binders)?;
                for d in ideps {
                    if !pdeps.contains(&d) {
                        pdeps.push(d);
                    }
                }
                (idxs, &rest[3..])
            } else {
                (Vec::new(), &rest[1..])
            };
        let mut sub = SpecDelta::default();
        sub.clauses.push(SlotClause::new(
            SlotPath(Vec::new()),
            ClauseKind::Introduce {
                contract: ObjTerm::type_u(0),
                body: SlotBody::data_schema_indexed(
                    params, indices, is_prop, is_opaque, mode, pdeps,
                ),
            },
        ));
        for c_sexpr in ctor_slice {
            let Sexpr::List(cparts) = c_sexpr else {
                return Err(SexprError::elab(
                    "`:data` constructor must be `(CtorName FieldTy... [: (ret_idx...)])`",
                ));
            };
            let cname = expect_atom(
                cparts
                    .first()
                    .ok_or_else(|| SexprError::elab("empty constructor"))?,
                "constructor name",
            )?;
            if !crate::path::is_valid_slot_segment(cname) {
                return Err(SexprError::elab(format!(
                    "invalid `:data` constructor name '{cname}'"
                )));
            }
            let (fields, ret_indices, fdeps) =
                parse_ctor_field_list_in_scope(&cparts[1..], &param_binders)?;
            sub.clauses.push(SlotClause::new(
                SlotPath::single(cname),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::ctor_field_indexed(fields, ret_indices, fdeps),
                },
            ));
        }
        return Ok(SlotClause::new(path, ClauseKind::Extend(sub)));
    }

    if verb == ":struct" {
        // Open extensible record / nominal substructural struct schema sugar:
        // `(:struct [:opaque] [:linear|:unique] Name (field1 : Ty1) (field2 : Ty2) ...)`
        let (is_opaque, mode, consumed) = parse_schema_modifiers(&parts[1..])?;
        let after_mods = &parts[1 + consumed..];
        let raw_path = expect_atom(
            after_mods
                .first()
                .ok_or_else(|| SexprError::elab("`:struct` expects a type name"))?,
            "struct type name",
        )?;
        let path = validate_decl_slot_path(raw_path, true)?;
        let mut sub = SpecDelta::default();
        sub.clauses.push(SlotClause::new(
            SlotPath(Vec::new()),
            ClauseKind::Introduce {
                contract: ObjTerm::type_u(0),
                body: SlotBody::struct_schema_with(is_opaque, mode),
            },
        ));
        for f_sexpr in &after_mods[1..] {
            let Sexpr::List(fparts) = f_sexpr else {
                return Err(SexprError::elab("`:struct` field must be `(name : Ty)`"));
            };
            if fparts.len() != 3 || !matches!(&fparts[1], Sexpr::Atom(a) if a == ":") {
                return Err(SexprError::elab("`:struct` field must be `(name : Ty)`"));
            }
            let fname = expect_atom(&fparts[0], "struct field name")?;
            if !crate::path::is_valid_slot_segment(fname) {
                return Err(SexprError::elab(format!(
                    "invalid `:struct` field name '{fname}'"
                )));
            }
            let mut ctx = ElabCtx::default();
            let fty = ctx.elab_term(&fparts[2])?;
            sub.clauses.push(SlotClause::new(
                SlotPath::single(fname),
                ClauseKind::Introduce {
                    contract: ObjTerm::type_u(0),
                    body: SlotBody::struct_field(fty, ctx.into_read_deps()),
                },
            ));
        }
        return Ok(SlotClause::new(path, ClauseKind::Extend(sub)));
    }

    let raw_path = expect_atom(&parts[1], "slot path")?;
    let path = validate_decl_slot_path(raw_path, true)?;
    let rest = &parts[2..];

    let kind = match verb {
        ":remove" => {
            if !rest.is_empty() {
                return Err(SexprError::elab("`:remove` syntax: `(:remove path)`"));
            }
            ClauseKind::Remove
        }
        ":remove-tree" => {
            if !rest.is_empty() {
                return Err(SexprError::elab(
                    "`:remove-tree` syntax: `(:remove-tree path)`",
                ));
            }
            ClauseKind::RemoveTree
        }
        ":abstract" => {
            if rest.len() != 2 || !matches!(&rest[0], Sexpr::Atom(a) if a == ":") {
                return Err(SexprError::elab(
                    "`:abstract` syntax: `(:abstract path : Contract)`",
                ));
            }
            let mut ctx = ElabCtx::default();
            let contract = ctx.elab_term(&rest[1])?;
            ClauseKind::Abstract {
                contract,
                deps: ctx.into_read_deps(),
            }
        }
        ":introduce" => {
            let (contract, body, _) = parse_contract_and_body(rest, true)?;
            ClauseKind::Introduce {
                contract: contract.unwrap(),
                body,
            }
        }
        ":replace" => {
            let (contract, body, _) = parse_contract_and_body(rest, true)?;
            ClauseKind::Replace {
                contract: contract.unwrap(),
                body,
            }
        }
        ":default" => {
            let (contract, body, _) = parse_contract_and_body(rest, false)?;
            ClauseKind::Default { contract, body }
        }
        ":override" => {
            let (contract, body, uses_prior) = parse_contract_and_body(rest, false)?;
            ClauseKind::Override {
                contract,
                body,
                uses_prior,
            }
        }
        ":extend" => {
            let mut sub = SpecDelta::default();
            for item in rest {
                apply_delta_item(&mut sub, item, depth + 1)?;
            }
            ClauseKind::Extend(sub)
        }
        other => return Err(SexprError::elab(format!("unknown clause verb '{other}'"))),
    };
    Ok(SlotClause::new(path, kind))
}

fn parse_contract_and_body(
    rest: &[Sexpr],
    require_contract: bool,
) -> Result<(Option<ObjTerm>, SlotBody, bool), SexprError> {
    // Support schema-field shorthand:
    // - `(:introduce Div : (:ctor ($ .) ($ .)))`
    // - `(:introduce cycles : (:field ^Expr))`
    if rest.len() == 2
        && matches!(&rest[0], Sexpr::Atom(c) if c == ":")
        && let Sexpr::List(items) = &rest[1]
        && let Some(Sexpr::Atom(tag)) = items.first()
    {
        if tag == ":ctor" {
            let (fields, ret_indices, deps) = parse_ctor_field_list(&items[1..])?;
            return Ok((
                Some(ObjTerm::type_u(0)),
                SlotBody::ctor_field_indexed(fields, ret_indices, deps),
                false,
            ));
        }
        if tag == ":field" {
            expect_len(":field", items, 2)?;
            let mut ctx = ElabCtx::default();
            let fty = ctx.elab_term(&items[1])?;
            return Ok((
                Some(ObjTerm::type_u(0)),
                SlotBody::struct_field(fty, ctx.into_read_deps()),
                false,
            ));
        }
    }

    let (contract_sexpr, body_sexpr) = match rest {
        [Sexpr::Atom(c), cty, Sexpr::Atom(eq), body] if c == ":" && eq == "=" => (Some(cty), body),
        [Sexpr::Atom(eq), body] if eq == "=" && !require_contract => (None, body),
        _ => {
            return Err(SexprError::elab(if require_contract {
                "expected `: <Contract> = <Body>` (or `: (:ctor ...)` / `: (:field ...)`)"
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

    let term = ctx.elab_term(body_sexpr)?;
    let deps = ctx.into_read_deps();
    let uses_prior = deps.iter().any(ReadDep::is_prior);
    Ok((contract, SlotBody::Term { term, deps }, uses_prior))
}

// ============================================================================
// Lossless Canonical S-Expression Printer
// ============================================================================

/// Print any `Term` back to lossless canonical `:kw` / `$`/`!`/`~` S-expression source.
pub fn print_term(
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
) -> String {
    let empty_data = BTreeMap::new();
    print_term_with_data(term, impl_deps, prior_impl_deps, known_slots, &empty_data)
}

struct PrintLookup<'a> {
    data: &'a BTreeMap<String, Vec<CtorDecl>>,
    env: Option<&'a glam_kernel::Env>,
    own_schema: Option<&'a str>,
    shift_carets: Option<&'a str>,
}

fn format_schema_name(
    name: &str,
    _known_slots: &BTreeSet<SlotPath>,
    lookup: &PrintLookup<'_>,
) -> String {
    if let Some(own) = lookup.own_schema
        && name == own
    {
        return ".".to_string();
    }
    if let Some(carets) = lookup.shift_carets
        && !name.starts_with('^')
        && !name.starts_with('@')
        && !name.starts_with(':')
    {
        return format!("{carets}{name}");
    }
    name.to_string()
}

fn usage_from_local_name(name: &str) -> Usage {
    match name.as_bytes().first() {
        Some(b'~') => Usage::Zero,
        Some(b'!') => Usage::One,
        _ => Usage::Many,
    }
}

fn infer_term_type_in_locals(
    term: &Term,
    locals: &[(String, Option<Term>)],
    lookup: &PrintLookup<'_>,
) -> Option<Term> {
    let env = lookup.env?;
    let k_locals: Vec<(Usage, Term)> = locals
        .iter()
        .map(|(n, ty)| (usage_from_local_name(n), ty.clone().unwrap_or(Term::UnitTy)))
        .collect();
    glam_kernel::infer_with_locals(env, &k_locals, term).ok()
}

fn infer_match_scrut_data(
    scrutinee: &Term,
    locals: &[(String, Option<Term>)],
    lookup: &PrintLookup<'_>,
) -> Option<(String, Vec<Term>, bool)> {
    let env = lookup.env?;
    let mut sty = infer_term_type_in_locals(scrutinee, locals, lookup)?;
    let mut is_borrowed = false;
    for _ in 0..16 {
        sty = glam_kernel::whnf(env, &sty, 4096).unwrap_or(sty);
        match &sty {
            Term::BorrowTy(inner) => {
                is_borrowed = true;
                sty = (**inner).clone();
            }
            Term::DataTy { name, args } => {
                let key = if name == "." {
                    lookup.own_schema.unwrap_or(".")
                } else {
                    name.trim_start_matches('^')
                };
                if key.starts_with('{') || lookup.data.contains_key(key) {
                    return Some((key.to_string(), args.clone(), is_borrowed));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn build_print_env_and_data(
    obj: &ResolvedObject,
) -> (glam_kernel::Env, BTreeMap<String, Vec<CtorDecl>>) {
    let mut env = crate::infer::builtin_synth_env();
    for (p, slot) in &obj.slots {
        match slot {
            ResolvedSlot::Abstract { contract, .. } => {
                crate::infer::register_used_synthetic_records(&mut env, contract);
                crate::abelian::insert_used_proof_builtins(&mut env, contract);
                env.insert_opaque(GlobalKey::slot(p.env_symbol()), contract.clone());
            }
            ResolvedSlot::Term {
                contract, layers, ..
            } => {
                crate::infer::register_used_synthetic_records(&mut env, contract);
                crate::abelian::insert_used_proof_builtins(&mut env, contract);
                for l in layers {
                    crate::infer::register_used_synthetic_records(&mut env, &l.contract);
                    crate::infer::register_used_synthetic_records(&mut env, &l.term);
                    crate::abelian::insert_used_proof_builtins(&mut env, &l.contract);
                    crate::abelian::insert_used_proof_builtins(&mut env, &l.term);
                }
                if crate::infer::is_type_alias_contract(contract) {
                    let body = crate::resolve::elaborate_layers(p, layers);
                    env.insert_transparent(
                        GlobalKey::slot(p.env_symbol()),
                        contract.clone(),
                        body.clone(),
                    );
                    // Register `@prior.<slot>` fallback; per-layer printing overrides with exact prefix (`R8-S2-10`, `R15-S2-08`)!
                    if layers.len() > 1 {
                        env.insert_transparent(
                            GlobalKey::Prior(p.env_symbol()),
                            contract.clone(),
                            body,
                        );
                    }
                } else {
                    env.insert_opaque(GlobalKey::slot(p.env_symbol()), contract.clone());
                    if layers.len() > 1 {
                        env.insert_opaque(GlobalKey::Prior(p.env_symbol()), contract.clone());
                    }
                }
            }
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                ..
            } => {
                for (_, pty) in params.iter().chain(indices.iter()) {
                    crate::infer::register_used_synthetic_records(&mut env, pty);
                    crate::abelian::insert_used_proof_builtins(&mut env, pty);
                }
                for c in ctors {
                    for (_, fty) in &c.fields {
                        crate::infer::register_used_synthetic_records(&mut env, fty);
                        crate::abelian::insert_used_proof_builtins(&mut env, fty);
                    }
                    for r in &c.ret_indices {
                        crate::infer::register_used_synthetic_records(&mut env, r);
                        crate::abelian::insert_used_proof_builtins(&mut env, r);
                    }
                }
            }
            ResolvedSlot::StructDecl { fields, .. } => {
                for (_, fty) in fields {
                    crate::infer::register_used_synthetic_records(&mut env, fty);
                    crate::abelian::insert_used_proof_builtins(&mut env, fty);
                }
            }
        }
    }
    let has_nominal_struct = obj.slots.values().any(|s| {
        matches!(
            s,
            ResolvedSlot::StructDecl {
                is_opaque, mode, ..
            } if *is_opaque || mode.is_substructural()
        )
    });
    let pre_mode_env = if has_nominal_struct {
        let mut data_items = Vec::new();
        let mut nom_structs = Vec::new();
        for (p, slot) in &obj.slots {
            match slot {
                ResolvedSlot::DataDecl {
                    params,
                    indices,
                    ctors,
                    is_prop,
                    mode,
                    ..
                } => {
                    data_items.push(
                        glam_kernel::InductiveSpec::new(
                            p.env_symbol(),
                            params.clone(),
                            ctors.clone(),
                            *mode,
                        )
                        .with_indices(indices.clone())
                        .with_prop(*is_prop),
                    );
                }
                ResolvedSlot::StructDecl {
                    is_opaque, mode, ..
                } if *is_opaque || mode.is_substructural() => {
                    nom_structs.push((p.env_symbol(), *mode));
                }
                _ => {}
            }
        }
        Some(crate::infer::build_pre_mode_env(
            &env,
            &data_items,
            &nom_structs,
        ))
    } else {
        None
    };

    let mut ind_group = Vec::new();
    let mut known_data: BTreeMap<String, Vec<CtorDecl>> = BTreeMap::new();
    for (p, slot) in &obj.slots {
        match slot {
            ResolvedSlot::DataDecl {
                params,
                indices,
                ctors,
                is_prop,
                mode,
                ..
            } => {
                known_data.insert(p.env_symbol(), ctors.clone());
                ind_group.push(
                    glam_kernel::InductiveSpec::new(
                        p.env_symbol(),
                        params.clone(),
                        ctors.clone(),
                        *mode,
                    )
                    .with_indices(indices.clone())
                    .with_prop(*is_prop),
                );
            }
            ResolvedSlot::StructDecl {
                fields,
                is_opaque,
                mode,
                ..
            } if *is_opaque || mode.is_substructural() => {
                let pe = pre_mode_env.as_ref().expect("has_nominal_struct");
                let cfields: Vec<(Usage, Term)> = fields
                    .iter()
                    .map(|(_, ty)| {
                        let u = if glam_kernel::type_resource_mode(pe, ty).is_substructural() {
                            Usage::One
                        } else {
                            Usage::Many
                        };
                        (u, ty.clone())
                    })
                    .collect();
                let ctors = vec![CtorDecl::new("Mk", cfields)];
                known_data.insert(p.env_symbol(), ctors.clone());
                ind_group.push(glam_kernel::InductiveSpec::new(
                    p.env_symbol(),
                    Vec::new(),
                    ctors,
                    *mode,
                ));
            }
            _ => {}
        }
    }
    for scc in crate::infer::partition_inductives_by_scc(&ind_group, &env) {
        let group: Vec<_> = scc.into_iter().map(|i| ind_group[i].clone()).collect();
        let _ = env.register_inductive_group(group);
    }
    (env, known_data)
}

fn print_term_with_lookup(
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
) -> String {
    let mut locals = Vec::new();
    let mut out = String::new();
    fmt_term(
        term,
        &mut locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        &mut out,
    );
    out
}

fn print_term_with_data(
    term: &Term,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &BTreeMap<String, Vec<CtorDecl>>,
) -> String {
    let lookup = PrintLookup {
        data: known_data,
        env: None,
        own_schema: None,
        shift_carets: None,
    };
    print_term_with_lookup(term, impl_deps, prior_impl_deps, known_slots, &lookup)
}

fn sigil_for_usage(u: Usage) -> char {
    match u {
        Usage::Zero => '~',
        Usage::One => '!',
        Usage::Many => '$',
    }
}

#[inline(never)]
fn elab_sort_kw(kw: &str, items: &[Sexpr]) -> Result<ObjTerm, SexprError> {
    match kw {
        "Type" => {
            if items.len() < 2 {
                return Err(SexprError::elab(
                    "`:Type` syntax: `(:Type u [:linear] [:unique])`",
                ));
            }
            let raw = parse_u64_expr(&items[1])?;
            let u = u32::try_from(raw)
                .map_err(|_| SexprError::elab(format!("universe level {raw} exceeds u32::MAX")))?;
            let mut mode = ResourceMode::UNRESTRICTED;
            for m_item in &items[2..] {
                let a = expect_atom(m_item, ":Type mode modifier")?;
                match a {
                    ":linear" if !mode.is_linear() => mode = mode.join(ResourceMode::LINEAR),
                    ":unique" if !mode.is_unique() => mode = mode.join(ResourceMode::UNIQUE),
                    _ => {
                        return Err(SexprError::elab(format!(
                            "invalid or duplicate `:Type` modifier '{a}' (expected `:linear` / `:unique`)"
                        )));
                    }
                }
            }
            Ok(ObjTerm::val_sort(u, mode))
        }
        "Comp" => {
            if items.len() < 2 {
                return Err(SexprError::elab(
                    "`:Comp` syntax: `(:Comp u [:linear] [:unique])`",
                ));
            }
            let raw = parse_u64_expr(&items[1])?;
            let u = u32::try_from(raw)
                .map_err(|_| SexprError::elab(format!("universe level {raw} exceeds u32::MAX")))?;
            let mut mode = ResourceMode::UNRESTRICTED;
            for m_item in &items[2..] {
                let a = expect_atom(m_item, ":Comp mode modifier")?;
                match a {
                    ":linear" if !mode.is_linear() => mode = mode.join(ResourceMode::LINEAR),
                    ":unique" if !mode.is_unique() => mode = mode.join(ResourceMode::UNIQUE),
                    _ => {
                        return Err(SexprError::elab(format!(
                            "invalid or duplicate `:Comp` modifier '{a}' (expected `:linear` / `:unique`)"
                        )));
                    }
                }
            }
            Ok(ObjTerm::comp_sort_mode(u, mode))
        }
        "Borrow" => {
            expect_len(":Borrow", items, 2)?;
            let raw = parse_u64_expr(&items[1])?;
            let u = u32::try_from(raw)
                .map_err(|_| SexprError::elab(format!("universe level {raw} exceeds u32::MAX")))?;
            Ok(ObjTerm::borrow_sort(u))
        }
        _ => unreachable!(),
    }
}

#[inline(never)]
fn fmt_sort(s: Sort, out: &mut String) {
    match s {
        Sort::Prop => out.push_str(":Prop"),
        Sort::Val(u, m) => {
            out.push_str(&format!("(:Type {u}"));
            if m.is_linear() {
                out.push_str(" :linear");
            }
            if m.is_unique() {
                out.push_str(" :unique");
            }
            out.push(')');
        }
        Sort::Comp(u, m) => {
            out.push_str(&format!("(:Comp {u}"));
            if m.is_linear() {
                out.push_str(" :linear");
            }
            if m.is_unique() {
                out.push_str(" :unique");
            }
            out.push(')');
        }
        Sort::Borrow(u) => out.push_str(&format!("(:Borrow {u})")),
    }
}

fn fmt_term(
    term: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    match term {
        Term::Sort(s) => fmt_sort(*s, out),
        Term::UnitTy => out.push_str(":Unit"),
        Term::UnitVal => out.push_str("()"),
        Term::BoolTy => out.push_str(":Bool"),
        Term::BoolVal(b) => out.push_str(if *b { ":true" } else { ":false" }),
        Term::IntTy(k) => out.push_str(&format!(":{}", k.name())),
        Term::IntVal(k, v) => {
            if *k == IntKind::U64 {
                out.push_str(&format!("{v}"));
            } else if k.is_signed() {
                out.push_str(&format!(
                    "(:{} {})",
                    k.name().to_ascii_lowercase(),
                    k.as_i64(*v)
                ));
            } else {
                out.push_str(&format!(
                    "(:{} {})",
                    k.name().to_ascii_lowercase(),
                    k.normalize(*v)
                ));
            }
        }
        Term::StrTy => out.push_str(":Str"),
        Term::StrVal(s) => out.push_str(&escape_str(s)),
        Term::BytesTy => out.push_str(":Bytes"),
        Term::BytesVal(b) => {
            out.push_str("#x\"");
            for byte in b {
                out.push_str(&format!("{byte:02x}"));
            }
            out.push('"');
        }
        Term::Var(idx) => {
            if let Some(pos) = locals.len().checked_sub(1 + *idx) {
                out.push_str(&locals[pos].0);
            } else {
                out.push_str(&format!("#{idx}"));
            }
        }
        Term::Global(key) => match key {
            GlobalKey::Builtin(b) => out.push_str(&format_builtin_id(*b)),
            GlobalKey::Layer { idx, slot } => out.push_str(&format!("<layer#{idx}:{slot}>")),
            GlobalKey::Meta(id) => out.push_str(&format!("?{id}")),
            GlobalKey::Prior(rest) => {
                if rest == "." {
                    let sp = SlotPath(Vec::new());
                    if prior_impl_deps.contains(&sp) {
                        out.push_str("(:unfold _)");
                    } else {
                        out.push('_');
                    }
                } else {
                    let sp = SlotPath::from_dotted(rest);
                    if prior_impl_deps.contains(&sp) {
                        out.push_str(&format!("(:unfold _{rest})"));
                    } else {
                        out.push_str(&format!("_{rest}"));
                    }
                }
            }
            GlobalKey::Slot(name) => {
                let sp = SlotPath::from_dotted(name);
                let disp = format_schema_name(name, known_slots, known_data);
                if impl_deps.contains(&sp) {
                    out.push_str(&format!("(:unfold {disp})"));
                } else {
                    let _ = known_slots;
                    out.push_str(&disp);
                }
            }
        },
        Term::Pi {
            mult,
            fn_mode,
            param_ty,
            body_ty,
        } => fmt_binder(
            "pi",
            *mult,
            *fn_mode,
            param_ty,
            body_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::Lam {
            mult,
            param_ty,
            body,
        } => fmt_binder(
            "lam",
            *mult,
            ResourceMode::UNRESTRICTED,
            param_ty,
            body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::App { .. } => fmt_app_spine(
            term,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::Let { .. } => fmt_let_spine(
            term,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::Sigma {
            fst_mult,
            fst_ty,
            snd_ty,
        } => fmt_binder(
            "sigma",
            *fst_mult,
            ResourceMode::UNRESTRICTED,
            fst_ty,
            snd_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::Pair {
            fst_mult,
            fst,
            snd,
            sigma_ty,
        } => fmt_pair(
            *fst_mult,
            fst,
            snd,
            sigma_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::LetPair { pair, body } => fmt_let_pair(
            pair,
            body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        ),
        Term::If {
            cond,
            then_br,
            else_br,
        } => {
            out.push_str("(:if ");
            fmt_term(
                cond,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                then_br,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                else_br,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        Term::PrimOp { op, args } => {
            out.push_str("(:");
            out.push_str(&fmt_prim_op(*op));
            for a in args {
                out.push(' ');
                fmt_term(
                    a,
                    locals,
                    impl_deps,
                    prior_impl_deps,
                    known_slots,
                    known_data,
                    out,
                );
            }
            out.push(')');
        }
        Term::ArrayTy { len, elem_ty } => {
            out.push_str("(:Array ");
            fmt_term(
                len,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                elem_ty,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        Term::LazyTy(_)
        | Term::LazyVal(_)
        | Term::Force(_)
        | Term::IsFlat(_)
        | Term::FlatProof(_)
        | Term::BorrowTy(_) => {
            // Peel unary wrapper chains iteratively (`O(1)` stack for 256-deep `LazyVal`, `R8-S2-04`)!
            let mut close_count = 0usize;
            let mut cur = term;
            loop {
                match cur {
                    Term::LazyTy(i) => {
                        out.push_str("(:Lazy ");
                        cur = i;
                        close_count += 1;
                    }
                    Term::LazyVal(i) => {
                        out.push_str("(:lazy ");
                        cur = i;
                        close_count += 1;
                    }
                    Term::Force(i) => {
                        out.push_str("(:force ");
                        cur = i;
                        close_count += 1;
                    }
                    Term::IsFlat(i) => {
                        out.push_str("(:IsFlat ");
                        cur = i;
                        close_count += 1;
                    }
                    Term::FlatProof(i) => {
                        out.push_str("(:flat-proof ");
                        cur = i;
                        close_count += 1;
                    }
                    Term::BorrowTy(i) => {
                        out.push_str("(:& ");
                        cur = i;
                        close_count += 1;
                    }
                    _ => break,
                }
            }
            fmt_term(
                cur,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            for _ in 0..close_count {
                out.push(')');
            }
        }
        Term::DataTy { name, args } => {
            fmt_data_ty(
                name,
                args,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        Term::Ctor {
            data_name,
            ctor_idx,
            type_args,
            fields,
        } => {
            fmt_ctor(
                data_name,
                *ctor_idx,
                type_args,
                fields,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        Term::Match {
            scrutinee,
            motive_arity,
            ret_ty,
            arms,
        } => {
            fmt_match(
                scrutinee,
                *motive_arity,
                ret_ty,
                arms,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        Term::Rec {
            mult,
            index_params,
            arg_ty,
            ret_ty,
            body,
        } => {
            fmt_rec(
                *mult,
                index_params,
                arg_ty,
                ret_ty,
                body,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        Term::Eq { ty, lhs, rhs } => {
            out.push_str("(:Eq ");
            fmt_term(
                ty,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                lhs,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                rhs,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        Term::Refl { ty, val } => {
            out.push_str("(:refl ");
            fmt_term(
                ty,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                val,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        Term::Borrow { target, obs, cont } => {
            fmt_borrow(
                target,
                obs,
                cont,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        Term::TryAlt { primary, fallback } => {
            out.push_str("(:try-alt ");
            fmt_term(
                primary,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                fallback,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_binder(
    kw: &str,
    mult: Usage,
    fn_mode: ResourceMode,
    param_ty: &Term,
    body: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    // Group consecutive `:lam` / `:pi` binders into a flat multi-binder telescope (`(:lam ((...) (...)) body)`)
    // so wide >=65-binder spines stay `O(1)` S-expr depth and round-trip cleanly within `MAX_ELAB_DEPTH = 64` (`R9-S2-08`).
    let mut binders: Vec<(Usage, &Term)> = vec![(mult, param_ty)];
    let mut tail = body;
    let mut seen_one = mult == Usage::One;
    while binders.len() < 64 {
        match (kw, tail) {
            (
                "lam",
                Term::Lam {
                    mult: m,
                    param_ty: pt,
                    body: b,
                },
            ) => {
                binders.push((*m, pt));
                tail = b;
            }
            (
                "pi",
                Term::Pi {
                    mult: m,
                    fn_mode: fm,
                    param_ty: pt,
                    body_ty: b,
                },
            ) if *fm
                == if seen_one {
                    fn_mode.join(ResourceMode::LINEAR_UNIQUE)
                } else {
                    fn_mode
                } =>
            {
                binders.push((*m, pt));
                if *m == Usage::One {
                    seen_one = true;
                }
                tail = b;
            }
            _ => break,
        }
    }
    let saved_len = locals.len();
    let mode_prefix = if kw == "pi" && fn_mode.is_substructural() {
        let mut s = String::new();
        if fn_mode.is_linear() {
            s.push_str(" :linear");
        }
        if fn_mode.is_unique() {
            s.push_str(" :unique");
        }
        s
    } else {
        String::new()
    };
    if binders.len() == 1 {
        let name = format!("{}x{}", sigil_for_usage(mult), locals.len());
        out.push_str(&format!("(:{kw}{mode_prefix} ({name} : "));
        fmt_term(
            param_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push_str(") ");
        locals.push((name, Some(param_ty.clone())));
    } else {
        out.push_str(&format!("(:{kw}{mode_prefix} ("));
        for (i, (m, pt)) in binders.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let name = format!("{}x{}", sigil_for_usage(*m), locals.len());
            out.push_str(&format!("({name} : "));
            fmt_term(
                pt,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
            locals.push((name, Some((*pt).clone())));
        }
        out.push_str(") ");
    }
    fmt_term(
        tail,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    locals.truncate(saved_len);
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_app_spine(
    term: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let mut spine = Vec::new();
    let mut head = term;
    while let Term::App { fun, arg } = head {
        spine.push(arg);
        head = fun;
    }
    spine.reverse();
    out.push('(');
    fmt_term(
        head,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    for a in spine {
        out.push(' ');
        fmt_term(
            a,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
    }
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_let_spine(
    term: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let Term::Let {
        mult,
        ty,
        val,
        body,
    } = term
    else {
        unreachable!()
    };
    if matches!(&**body, Term::Let { .. }) {
        out.push_str("(:let* (");
        let base_n = locals.len();
        let mut cur = term;
        let mut first = true;
        while let Term::Let {
            mult,
            ty,
            val,
            body,
        } = cur
        {
            if !first {
                out.push(' ');
            }
            first = false;
            let name = format!("{}x{}", sigil_for_usage(*mult), locals.len());
            out.push_str(&format!("({name} : "));
            fmt_term(
                ty,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(' ');
            fmt_term(
                val,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
            locals.push((name, Some((**ty).clone())));
            cur = body;
        }
        out.push_str(") ");
        fmt_term(
            cur,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.truncate(base_n);
        out.push(')');
    } else {
        let name = format!("{}x{}", sigil_for_usage(*mult), locals.len());
        out.push_str(&format!("(:let ({name} : "));
        fmt_term(
            ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push_str(") ");
        fmt_term(
            val,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push(' ');
        locals.push((name, Some((**ty).clone())));
        fmt_term(
            body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.pop();
        out.push(')');
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_pair(
    fst_mult: Usage,
    fst: &Term,
    snd: &Term,
    sigma_ty: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    out.push_str(&format!("(:pair ({} ", sigil_for_usage(fst_mult)));
    fmt_term(
        fst,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    out.push_str(") ");
    fmt_term(
        snd,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    out.push_str(" : ");
    fmt_term(
        sigma_ty,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_let_pair(
    pair: &Term,
    body: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let (fst_ty_opt, snd_ty_opt) = if let Some(env) = known_data.env {
        let k_locals: Vec<(Usage, Term)> = locals
            .iter()
            .map(|(n, ty)| (usage_from_local_name(n), ty.clone().unwrap_or(Term::UnitTy)))
            .collect();
        glam_kernel::infer_with_locals(env, &k_locals, pair)
            .ok()
            .and_then(|pt| glam_kernel::whnf(env, &pt, 4096).ok())
            .and_then(|w| match &w {
                Term::Sigma { fst_ty, snd_ty, .. } => {
                    Some((Some((**fst_ty).clone()), Some((**snd_ty).clone())))
                }
                _ => None,
            })
            .unwrap_or((None, None))
    } else {
        (None, None)
    };
    let a = format!("$x{}", locals.len());
    let b = format!("$x{}", locals.len() + 1);
    out.push_str(&format!("(:let-pair ({a} {b}) "));
    fmt_term(
        pair,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    out.push(' ');
    locals.push((a, fst_ty_opt));
    locals.push((b, snd_ty_opt));
    fmt_term(
        body,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    locals.pop();
    locals.pop();
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_data_ty(
    name: &str,
    args: &[Term],
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    if let Some(parsed) = crate::infer::parse_canonical_record_data_name(name)
        && parsed.len() == args.len()
    {
        out.push_str("(:Record");
        for ((k, _), a) in parsed.iter().zip(args.iter()) {
            out.push_str(&format!(" ({k} "));
            fmt_term(
                a,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        out.push(')');
        return;
    }
    let sp = SlotPath::from_dotted(name);
    let disp = format_schema_name(name, known_slots, known_data);
    let unfold = impl_deps.contains(&sp);
    if args.is_empty() && unfold {
        out.push_str(&format!("(:unfold {disp})"));
    } else if args.is_empty() {
        out.push_str(&format!("(:Data {disp})"));
    } else {
        if unfold {
            out.push_str(&format!("(:Data (:unfold {disp})"));
        } else {
            out.push_str(&format!("(:Data {disp}"));
        }
        for a in args {
            out.push(' ');
            fmt_term(
                a,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        out.push(')');
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_ctor(
    data_name: &str,
    ctor_idx: usize,
    type_args: &[Term],
    fields: &[Term],
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    if ctor_idx == 0
        && let Some(parsed) = crate::infer::parse_canonical_record_data_name(data_name)
        && parsed.len() == fields.len()
    {
        out.push_str("(:record");
        for ((k, _), f) in parsed.iter().zip(fields.iter()) {
            out.push_str(&format!(" ({k} "));
            fmt_term(
                f,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
        }
        out.push(')');
        return;
    }
    let lookup_key = if data_name == "." {
        known_data.own_schema.unwrap_or(".")
    } else {
        data_name.trim_start_matches('^')
    };
    let cname = known_data
        .data
        .get(lookup_key)
        .and_then(|cs| cs.get(ctor_idx))
        .map(|c| c.name.as_str())
        .unwrap_or("Ctor");
    let disp_dn = format_schema_name(data_name, known_slots, known_data);
    let ctor_head = if disp_dn.ends_with('.') {
        format!("{disp_dn}{cname}")
    } else {
        format!("{disp_dn}.{cname}")
    };
    let sp = SlotPath::from_dotted(lookup_key);
    if impl_deps.contains(&sp) {
        out.push_str(&format!("(:ctor (:unfold {ctor_head})"));
    } else {
        out.push_str(&format!("(:ctor {ctor_head}"));
    }
    if !type_args.is_empty() {
        out.push_str(" (:type-args");
        for ta in type_args {
            out.push(' ');
            fmt_term(
                ta,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
        }
        out.push(')');
    }
    for f in fields {
        out.push(' ');
        fmt_term(
            f,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
    }
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_match(
    scrutinee: &Term,
    motive_arity: usize,
    ret_ty: &Term,
    arms: &[glam_kernel::MatchArm],
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let inferred_full = infer_match_scrut_data(scrutinee, locals, known_data);
    let scrut_data_hint: Option<String> = inferred_full
        .as_ref()
        .map(|(n, _, _)| n.clone())
        .or_else(|| match scrutinee {
            Term::Ctor { data_name, .. } => {
                let key = if data_name == "." {
                    known_data.own_schema.unwrap_or(".")
                } else {
                    data_name.trim_start_matches('^')
                };
                (key.starts_with('{') || known_data.data.contains_key(key)).then(|| key.to_string())
            }
            Term::Var(idx) => locals
                .len()
                .checked_sub(1 + *idx)
                .and_then(|pos| locals[pos].1.as_ref())
                .map(|mut ty| {
                    while let Term::BorrowTy(inner) = ty {
                        ty = inner.as_ref();
                    }
                    ty
                })
                .and_then(|ty| match ty {
                    Term::DataTy { name, .. } | Term::Global(GlobalKey::Slot(name)) => {
                        let key = if name == "." {
                            known_data.own_schema.unwrap_or(".")
                        } else {
                            name.trim_start_matches('^')
                        };
                        (key.starts_with('{') || known_data.data.contains_key(key))
                            .then(|| key.to_string())
                    }
                    _ => None,
                }),
            _ => None,
        });
    if let Some(ref rec_name) = scrut_data_hint
        && let Some(parsed) = crate::infer::parse_canonical_record_data_name(rec_name)
        && arms.len() == 1
        && arms[0].ctor_idx == 0
        && arms[0].field_count == parsed.len()
        && let Term::Var(v) = arms[0].body
        && v < arms[0].field_count
    {
        let idx = arms[0].field_count - 1 - v;
        out.push_str("(:proj ");
        fmt_term(
            scrutinee,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push_str(&format!(" {})", parsed[idx].0));
        return;
    }
    let inferred_data: String = scrut_data_hint
        .or_else(|| {
            known_data
                .data
                .iter()
                .find(|(_, cs)| {
                    cs.len() == arms.len()
                        && arms.iter().all(|a| {
                            cs.get(a.ctor_idx)
                                .is_some_and(|c| c.fields.len() == a.field_count)
                        })
                })
                .map(|(n, _)| n.clone())
        })
        .or_else(|| {
            known_data
                .data
                .iter()
                .find(|(_, cs)| cs.len() == arms.len())
                .map(|(n, _)| n.clone())
        })
        .unwrap_or_else(|| "<Data>".to_string());
    let ctors_opt = known_data.data.get(inferred_data.as_str());
    let disp_inferred = format_schema_name(&inferred_data, known_slots, known_data);
    out.push_str("(:match ");
    fmt_term(
        scrutinee,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    let inf_sp = SlotPath::from_dotted(&inferred_data);
    if impl_deps.contains(&inf_sp) {
        out.push_str(&format!(" (:unfold {disp_inferred}) "));
    } else {
        out.push_str(&format!(" {disp_inferred} "));
    }
    let all_args = inferred_full
        .as_ref()
        .map(|(_, a, _)| a.as_slice())
        .unwrap_or(&[]);
    let ind_decl = known_data.env.and_then(|e| e.get_inductive(&inferred_data));
    let param_len = ind_decl.map_or(all_args.len(), |d| d.params.len().min(all_args.len()));
    let targs = &all_args[..param_len];
    let is_b = inferred_full.as_ref().is_some_and(|(_, _, b)| *b);
    if motive_arity == 0 {
        fmt_term(
            ret_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
    } else {
        let base_m = locals.len();
        out.push_str("(:motive (");
        let capped_m = motive_arity.min(256);
        let mut mbudget = glam_kernel::MAX_SUBST_NODES;
        for j in 0..capped_m {
            if j > 0 {
                out.push(' ');
            }
            let mn = format!("~m{}", base_m + j);
            out.push_str(&mn);
            let mty = ind_decl.and_then(|d| {
                if j < d.indices.len() {
                    crate::infer::try_subst_params_under_binders(
                        &d.indices[j].1,
                        targs,
                        j,
                        &mut mbudget,
                    )
                    .ok()
                } else {
                    let q = d.indices.len();
                    let mut margs: Vec<Term> =
                        targs.iter().map(|a| a.shift(q as isize, 0)).collect();
                    for k in (0..q).rev() {
                        margs.push(Term::Var(k));
                    }
                    let dt = Term::DataTy {
                        name: d.name.clone(),
                        args: margs,
                    };
                    Some(if is_b { Term::borrow_ty(dt) } else { dt })
                }
            });
            locals.push((mn, mty));
        }
        out.push_str(") ");
        fmt_term(
            ret_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        for _ in 0..capped_m {
            locals.pop();
        }
        out.push(')');
    }
    for arm in arms {
        let cname = ctors_opt
            .and_then(|cs| cs.get(arm.ctor_idx))
            .map(|c| c.name.as_str())
            .unwrap_or("Arm");
        out.push_str(&format!(" (:arm {cname} ("));
        let base_n = locals.len();
        let capped_fields = arm.field_count.min(256);
        let mut subst_budget = glam_kernel::MAX_SUBST_NODES;
        for i in 0..capped_fields {
            if i > 0 {
                out.push(' ');
            }
            let field_info = ctors_opt
                .and_then(|cs| cs.get(arm.ctor_idx))
                .and_then(|c| c.fields.get(i));
            let u = field_info.map(|(u, _)| *u).unwrap_or(Usage::Many);
            let fty = field_info.and_then(|(_, ty)| {
                let inst =
                    crate::infer::try_subst_params_under_binders(ty, targs, i, &mut subst_budget)
                        .ok()?;
                Some(if is_b && u != Usage::Zero {
                    let loc_ctx: Vec<(Usage, Term)> = locals
                        .iter()
                        .map(|(_, lt)| (Usage::Many, lt.clone().unwrap_or_else(|| Term::type_u(0))))
                        .collect();
                    if let Some(env) = known_data.env
                        && !glam_kernel::is_copyable_type_with_locals(env, &loc_ctx, &inst)
                    {
                        Term::borrow_ty(inst)
                    } else {
                        inst
                    }
                } else {
                    inst
                })
            });
            let eff_u = if is_b && u != Usage::Zero {
                Usage::Many
            } else {
                u
            };
            let vn = format!("{}x{}", sigil_for_usage(eff_u), base_n + i);
            out.push_str(&vn);
            locals.push((vn, fty));
        }
        out.push_str(") ");
        fmt_term(
            &arm.body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        for _ in 0..capped_fields {
            locals.pop();
        }
        out.push(')');
    }
    out.push(')');
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_rec(
    mult: Usage,
    index_params: &[(Usage, Term)],
    arg_ty: &Term,
    ret_ty: &Term,
    body: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let base_k = locals.len();
    let self_n = format!("$r{base_k}");
    if index_params.is_empty() {
        let arg_n = format!("{}x{base_k}", sigil_for_usage(mult));
        out.push_str(&format!("(:rec ({self_n} {arg_n} : "));
        fmt_term(
            arg_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push_str(") -> ");
        locals.push((arg_n.clone(), Some(arg_ty.clone())));
        fmt_term(
            ret_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.pop();
        out.push(' ');
        let fn_ty = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
        locals.push((self_n, Some(fn_ty)));
        locals.push((arg_n, Some(arg_ty.shift(1, 0))));
        fmt_term(
            body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.pop();
        locals.pop();
        out.push(')');
    } else {
        let q = index_params.len();
        out.push_str(&format!("(:rec ({self_n}"));
        let mut idx_names = Vec::with_capacity(q);
        for (j, (im, ity)) in index_params.iter().enumerate() {
            let iname = format!("{}i{}_{j}", sigil_for_usage(*im), base_k);
            out.push_str(&format!(" ({iname} : "));
            fmt_term(
                ity,
                locals,
                impl_deps,
                prior_impl_deps,
                known_slots,
                known_data,
                out,
            );
            out.push(')');
            locals.push((iname.clone(), Some(ity.clone())));
            idx_names.push(iname);
        }
        let arg_n = format!("{}x{base_k}", sigil_for_usage(mult));
        out.push_str(&format!(" ({arg_n} : "));
        fmt_term(
            arg_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        out.push_str(")) -> ");
        locals.push((arg_n.clone(), Some(arg_ty.clone())));
        fmt_term(
            ret_ty,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.truncate(base_k);
        out.push(' ');
        let mut fn_ty = Term::pi(mult, arg_ty.clone(), ret_ty.clone());
        for (im, ity) in index_params.iter().rev() {
            fn_ty = Term::pi(*im, ity.clone(), fn_ty);
        }
        locals.push((self_n, Some(fn_ty)));
        for (j, (iname, (_, ity))) in idx_names.into_iter().zip(index_params).enumerate() {
            locals.push((iname, Some(ity.shift(1, j))));
        }
        locals.push((arg_n, Some(arg_ty.shift(1, q))));
        fmt_term(
            body,
            locals,
            impl_deps,
            prior_impl_deps,
            known_slots,
            known_data,
            out,
        );
        locals.truncate(base_k);
        out.push(')');
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fmt_borrow(
    target: &Term,
    obs: &Term,
    cont: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    out: &mut String,
) {
    let k = locals.len();
    let b_name = format!("&b{k}");
    let t_name = format!("!t{k}");
    let r_name = format!("$v{k}");
    out.push_str("(:borrow ");
    fmt_term(
        target,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    out.push_str(&format!(" {b_name} ({t_name} {r_name}) "));
    let target_ty_hint = match target {
        Term::Var(idx) => locals.len().checked_sub(1 + *idx).and_then(|pos| {
            locals[pos]
                .1
                .as_ref()
                .map(|ty| ty.shift((*idx + 1) as isize, 0))
        }),
        _ => infer_term_type_in_locals(target, locals, known_data),
    };
    let borrow_ty_hint = target_ty_hint.clone().map(|ty| {
        if matches!(ty, Term::BorrowTy(_)) {
            ty
        } else {
            Term::borrow_ty(ty)
        }
    });
    locals.push((b_name, borrow_ty_hint));
    let obs_ty_hint =
        infer_term_type_in_locals(obs, locals, known_data).map(|ty| ty.shift(-1, 0).shift(1, 0));
    fmt_term(
        obs,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    locals.pop();
    out.push(' ');
    locals.push((t_name, target_ty_hint));
    locals.push((r_name, obs_ty_hint));
    fmt_term(
        cont,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        known_data,
        out,
    );
    locals.pop();
    locals.pop();
    out.push(')');
}

/// Render one resolved slot into lossless canonical S-expression source (`glam view --src`).
pub fn print_resolved_slot(
    path: &SlotPath,
    slot: &ResolvedSlot,
    known_slots: &BTreeSet<SlotPath>,
) -> String {
    let empty_data = BTreeMap::new();
    let lookup = PrintLookup {
        data: &empty_data,
        env: None,
        own_schema: None,
        shift_carets: None,
    };
    let mut decl_cache = crate::cache::SlotDeclCache::default();
    print_resolved_slot_with_data(
        path,
        slot,
        known_slots,
        &lookup,
        None,
        None,
        &mut decl_cache,
    )
}

fn print_resolved_slot_with_data(
    path: &SlotPath,
    slot: &ResolvedSlot,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    mut print_env_mut: Option<&mut glam_kernel::Env>,
    obj_opt: Option<&ResolvedObject>,
    decl_cache: &mut crate::cache::SlotDeclCache,
) -> String {
    let empty = BTreeSet::new();
    match slot {
        ResolvedSlot::Abstract {
            contract,
            impl_deps,
            ..
        } => {
            let slot_lookup = PrintLookup {
                data: known_data.data,
                env: print_env_mut.as_deref().or(known_data.env),
                own_schema: known_data.own_schema,
                shift_carets: known_data.shift_carets,
            };
            format!(
                "(:abstract {} : {})",
                if path.is_empty() {
                    ".".to_string()
                } else {
                    path.to_dotted()
                },
                print_term_with_lookup(contract, impl_deps, &empty, known_slots, &slot_lookup)
            )
        }
        ResolvedSlot::Term {
            contract, layers, ..
        } => {
            let disp_path = if path.is_empty() {
                ".".to_string()
            } else {
                path.to_dotted()
            };
            let mut out = String::new();
            let mut prefix_cost = 0usize;
            let mut prior_elab_nodes = 0usize;
            let mut cum_prior_impls: BTreeSet<SlotPath> = BTreeSet::new();
            let mut cum_seeded_up_to: usize = 0;
            for (i, layer) in layers.iter().enumerate() {
                let mut impl_deps = BTreeSet::new();
                let mut prior_impl_deps = BTreeSet::new();
                for d in &layer.deps {
                    match d {
                        ReadDep::Impl { path: p, .. } => {
                            impl_deps.insert(p.clone());
                        }
                        ReadDep::PriorImpl { path: p, .. } => {
                            prior_impl_deps.insert(p.clone());
                        }
                        _ => {}
                    }
                }
                let print_with_env = |env_opt: Option<&glam_kernel::Env>| {
                    let layer_lookup = PrintLookup {
                        data: known_data.data,
                        env: env_opt,
                        own_schema: known_data.own_schema,
                        shift_carets: known_data.shift_carets,
                    };
                    let contract_s = print_term_with_lookup(
                        contract,
                        &impl_deps,
                        &prior_impl_deps,
                        known_slots,
                        &layer_lookup,
                    );
                    let body_s = print_term_with_lookup(
                        &layer.term,
                        &impl_deps,
                        &prior_impl_deps,
                        known_slots,
                        &layer_lookup,
                    );
                    (contract_s, body_s)
                };
                // Per-layer `@prior.<path>` binding: for `i > 0`, bind `GlobalKey::Prior` to the
                // exact prefix `layers[..i]` (transparent whenever layer `i` unfolds `_self` via
                // `ReadDep::PriorImpl` or is a multi-layer type alias) plus lower layers' transitive
                // `ReadDep::Impl`s (`R15-S2-08`, `R3V-S2-02`, `R3H-HC-02`, `R3H-HC-03`:
                // `EnvOverlayGuard` + incremental `cum_prior_impls` + pre-walk `prior_elab_nodes` cap)!
                let (contract_s, body_s) = if i > 0 && layer.uses_prior {
                    let prev = &layers[i - 1];
                    let transparent_prior = prior_impl_deps.contains(path)
                        || crate::infer::is_type_alias_contract(&prev.contract);
                    if let Some(env_ref) = print_env_mut.as_deref_mut() {
                        let mut guard = crate::cache::EnvOverlayGuard::new(env_ref);
                        let allow_transparent = if transparent_prior {
                            prior_elab_nodes = prior_elab_nodes.saturating_add(prefix_cost);
                            prior_elab_nodes <= crate::resolve::MAX_PRIOR_ELAB_NODES / 4
                        } else {
                            false
                        };
                        if allow_transparent {
                            if let Some(obj) = obj_opt {
                                while cum_seeded_up_to < i {
                                    for d in &layers[cum_seeded_up_to].deps {
                                        if let ReadDep::Impl { path: dp, .. } = d {
                                            cum_prior_impls.insert(dp.clone());
                                        }
                                    }
                                    cum_seeded_up_to += 1;
                                }
                                let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
                                let mut stack: Vec<SlotPath> =
                                    cum_prior_impls.iter().cloned().collect();
                                while let Some(dp) = stack.pop() {
                                    if !visited.insert(dp.clone()) {
                                        continue;
                                    }
                                    if let Some(ResolvedSlot::Term {
                                        contract: dct,
                                        layers: dlayers,
                                        ..
                                    }) = obj.slots.get(&dp)
                                    {
                                        for dl in dlayers {
                                            for d in &dl.deps {
                                                if let ReadDep::Impl { path: sub, .. } = d
                                                    && !visited.contains(sub)
                                                {
                                                    stack.push(sub.clone());
                                                }
                                            }
                                        }
                                        decl_cache
                                            .insert_transparent(&mut guard, &dp, dct, dlayers);
                                    }
                                }
                            }
                            let prev_body = crate::resolve::elaborate_layers(path, &layers[..i]);
                            crate::abelian::insert_used_proof_builtins(
                                guard.env_mut(),
                                &prev.contract,
                            );
                            crate::abelian::insert_used_proof_builtins(guard.env_mut(), &prev_body);
                            guard.insert_transparent(
                                GlobalKey::Prior(path.env_symbol()),
                                prev.contract.clone(),
                                prev_body,
                            );
                        } else {
                            crate::abelian::insert_used_proof_builtins(
                                guard.env_mut(),
                                &prev.contract,
                            );
                            guard.insert_opaque(
                                GlobalKey::Prior(path.env_symbol()),
                                prev.contract.clone(),
                            );
                        }
                        print_with_env(Some(guard.env()))
                    } else if let Some(base_env) = known_data.env {
                        let mut env = base_env.clone();
                        let allow_transparent = if transparent_prior {
                            prior_elab_nodes = prior_elab_nodes.saturating_add(prefix_cost);
                            prior_elab_nodes <= crate::resolve::MAX_PRIOR_ELAB_NODES / 4
                        } else {
                            false
                        };
                        if allow_transparent {
                            if let Some(obj) = obj_opt {
                                while cum_seeded_up_to < i {
                                    for d in &layers[cum_seeded_up_to].deps {
                                        if let ReadDep::Impl { path: dp, .. } = d {
                                            cum_prior_impls.insert(dp.clone());
                                        }
                                    }
                                    cum_seeded_up_to += 1;
                                }
                                let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
                                let mut stack: Vec<SlotPath> =
                                    cum_prior_impls.iter().cloned().collect();
                                while let Some(dp) = stack.pop() {
                                    if !visited.insert(dp.clone()) {
                                        continue;
                                    }
                                    if let Some(ResolvedSlot::Term {
                                        contract: dct,
                                        layers: dlayers,
                                        ..
                                    }) = obj.slots.get(&dp)
                                    {
                                        for dl in dlayers {
                                            for d in &dl.deps {
                                                if let ReadDep::Impl { path: sub, .. } = d
                                                    && !visited.contains(sub)
                                                {
                                                    stack.push(sub.clone());
                                                }
                                            }
                                        }
                                        decl_cache.insert_transparent(&mut env, &dp, dct, dlayers);
                                    }
                                }
                            }
                            let prev_body = crate::resolve::elaborate_layers(path, &layers[..i]);
                            crate::abelian::insert_used_proof_builtins(&mut env, &prev.contract);
                            crate::abelian::insert_used_proof_builtins(&mut env, &prev_body);
                            env.insert_transparent(
                                GlobalKey::Prior(path.env_symbol()),
                                prev.contract.clone(),
                                prev_body,
                            );
                        } else {
                            crate::abelian::insert_used_proof_builtins(&mut env, &prev.contract);
                            env.insert_opaque(
                                GlobalKey::Prior(path.env_symbol()),
                                prev.contract.clone(),
                            );
                        }
                        print_with_env(Some(&env))
                    } else {
                        print_with_env(None)
                    }
                } else {
                    print_with_env(print_env_mut.as_deref().or(known_data.env))
                };
                prefix_cost = prefix_cost
                    .saturating_add(crate::resolve::count_term_nodes_capped(
                        &layer.term,
                        crate::resolve::MAX_PRIOR_ELAB_NODES,
                    ))
                    .saturating_add(layer.deps.len());
                if i > 0 {
                    out.push('\n');
                }
                if i == 0 {
                    out.push_str(&format!(
                        "(:introduce {disp_path} : {contract_s} = {body_s})"
                    ));
                } else {
                    out.push_str(&format!("(:override {disp_path} = {body_s})"));
                }
            }
            out
        }
        ResolvedSlot::DataDecl {
            params,
            indices,
            ctors,
            is_prop,
            is_opaque,
            mode,
            impl_deps,
            ..
        } => {
            let slot_lookup = PrintLookup {
                data: known_data.data,
                env: print_env_mut.as_deref().or(known_data.env),
                own_schema: known_data.own_schema,
                shift_carets: known_data.shift_carets,
            };
            let depth_carets = "^".repeat(path.0.len());
            let mut locals = Vec::new();
            let mods = fmt_data_modifiers(*is_prop, *is_opaque, *mode);
            let disp_path = if path.is_empty() {
                ".".to_string()
            } else {
                path.to_dotted()
            };
            let mut out = format!("(:data{mods} {disp_path} (");
            for (i, (u, ty)) in params.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                let pname = format!("{}p{i}", sigil_for_usage(*u));
                out.push_str(&format!("({pname} : "));
                fmt_term_shifted(
                    ty,
                    &mut locals,
                    impl_deps,
                    &empty,
                    known_slots,
                    &slot_lookup,
                    path,
                    &depth_carets,
                    &mut out,
                );
                out.push(')');
                locals.push((pname, Some(ty.clone())));
            }
            out.push(')');
            let p_len = locals.len();
            if !indices.is_empty() {
                out.push_str(" : (");
                for (j, (u, ty)) in indices.iter().enumerate() {
                    if j > 0 {
                        out.push(' ');
                    }
                    let iname = format!("{}i{j}", sigil_for_usage(*u));
                    out.push_str(&format!("({iname} : "));
                    fmt_term_shifted(
                        ty,
                        &mut locals,
                        impl_deps,
                        &empty,
                        known_slots,
                        &slot_lookup,
                        path,
                        &depth_carets,
                        &mut out,
                    );
                    out.push(')');
                    locals.push((iname, Some(ty.clone())));
                }
                out.push(')');
                locals.truncate(p_len);
            }
            for c in ctors {
                out.push_str(&format!(" ({}", c.name));
                for (fi, (u, fty)) in c.fields.iter().enumerate() {
                    let fname = format!("{}f{fi}", sigil_for_usage(*u));
                    out.push_str(&format!(" ({fname} : "));
                    fmt_term_shifted(
                        fty,
                        &mut locals,
                        impl_deps,
                        &empty,
                        known_slots,
                        &slot_lookup,
                        path,
                        &depth_carets,
                        &mut out,
                    );
                    out.push(')');
                    locals.push((fname, Some(fty.clone())));
                }
                if !c.ret_indices.is_empty() {
                    out.push_str(" : (");
                    for (j, ridx) in c.ret_indices.iter().enumerate() {
                        if j > 0 {
                            out.push(' ');
                        }
                        fmt_term_shifted(
                            ridx,
                            &mut locals,
                            impl_deps,
                            &empty,
                            known_slots,
                            &slot_lookup,
                            path,
                            &depth_carets,
                            &mut out,
                        );
                    }
                    out.push(')');
                }
                locals.truncate(p_len);
                out.push(')');
            }
            out.push(')');
            out
        }
        ResolvedSlot::StructDecl {
            fields,
            is_opaque,
            mode,
            impl_deps,
            ..
        } => {
            let slot_lookup = PrintLookup {
                data: known_data.data,
                env: print_env_mut.as_deref().or(known_data.env),
                own_schema: known_data.own_schema,
                shift_carets: known_data.shift_carets,
            };
            let depth_carets = "^".repeat(path.0.len());
            let mut locals = Vec::new();
            let mods = fmt_schema_modifiers(*is_opaque, *mode);
            let disp_path = if path.is_empty() {
                ".".to_string()
            } else {
                path.to_dotted()
            };
            let mut out = format!("(:struct{mods} {disp_path}");
            for (fname, fty) in fields {
                out.push_str(&format!(" ({fname} : "));
                fmt_term_shifted(
                    fty,
                    &mut locals,
                    impl_deps,
                    &empty,
                    known_slots,
                    &slot_lookup,
                    path,
                    &depth_carets,
                    &mut out,
                );
                out.push(')');
            }
            out.push(')');
            out
        }
    }
}

/// Format a type inside a `:data`/`:struct` block where references to `own_path` print as `.`
/// and references to enclosing root slots print with `depth_carets` (`^`) for exact round-trip,
/// while keeping the underlying `Term` unshifted for `infer_match_scrut_data` (`R4-S2-07`)!
#[allow(clippy::too_many_arguments)]
fn fmt_term_shifted(
    term: &Term,
    locals: &mut Vec<(String, Option<Term>)>,
    impl_deps: &BTreeSet<SlotPath>,
    prior_impl_deps: &BTreeSet<SlotPath>,
    known_slots: &BTreeSet<SlotPath>,
    known_data: &PrintLookup<'_>,
    own_path: &SlotPath,
    depth_carets: &str,
    out: &mut String,
) {
    let own_dotted = own_path.env_symbol();
    let shifted_lookup = PrintLookup {
        data: known_data.data,
        env: known_data.env,
        own_schema: Some(own_dotted.as_str()),
        shift_carets: Some(depth_carets),
    };
    fmt_term(
        term,
        locals,
        impl_deps,
        prior_impl_deps,
        known_slots,
        &shifted_lookup,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn print_single_slot_in_env(
    obj: &ResolvedObject,
    p: &SlotPath,
    slot: &ResolvedSlot,
    known: &BTreeSet<SlotPath>,
    known_data: &BTreeMap<String, Vec<CtorDecl>>,
    print_env: &mut glam_kernel::Env,
    decl_cache: &mut crate::cache::SlotDeclCache,
) -> String {
    // Collect any non-alias `ReadDep::Impl`s unfolded by this slot so `Term::Match` scrutinee
    // inference unfolds `(:unfold tag)` cleanly when printing (`R9-S2-08`, `R3H-HA-02`).
    let mut slot_impls: BTreeSet<SlotPath> = BTreeSet::new();
    match slot {
        ResolvedSlot::Abstract { impl_deps, .. }
        | ResolvedSlot::DataDecl { impl_deps, .. }
        | ResolvedSlot::StructDecl { impl_deps, .. } => {
            slot_impls.extend(impl_deps.iter().cloned());
        }
        ResolvedSlot::Term { layers, .. } => {
            for l in layers {
                for d in &l.deps {
                    if let ReadDep::Impl { path: dp, .. } = d {
                        slot_impls.insert(dp.clone());
                    }
                }
            }
        }
    }
    let needs_unfold_env = slot_impls.iter().any(|dp| {
        matches!(
            obj.slots.get(dp),
            Some(ResolvedSlot::Term { contract, .. })
                if !crate::infer::is_type_alias_contract(contract)
        )
    });
    let mut slot_guard;
    let slot_env_mut: &mut glam_kernel::Env = if needs_unfold_env {
        let mut guard = crate::cache::EnvOverlayGuard::new(print_env);
        let mut visited: BTreeSet<SlotPath> = BTreeSet::new();
        let mut stack: Vec<SlotPath> = slot_impls.into_iter().collect();
        while let Some(dp) = stack.pop() {
            if !visited.insert(dp.clone()) {
                continue;
            }
            if let Some(ResolvedSlot::Term {
                contract, layers, ..
            }) = obj.slots.get(&dp)
            {
                for l in layers {
                    for d in &l.deps {
                        if let ReadDep::Impl { path: sub, .. } = d
                            && !visited.contains(sub)
                        {
                            stack.push(sub.clone());
                        }
                    }
                }
                decl_cache.insert_transparent(&mut guard, &dp, contract, layers);
            }
        }
        slot_guard = guard;
        slot_guard.env_mut()
    } else {
        print_env
    };
    let lookup = PrintLookup {
        data: known_data,
        env: None,
        own_schema: None,
        shift_carets: None,
    };
    print_resolved_slot_with_data(
        p,
        slot,
        known,
        &lookup,
        Some(slot_env_mut),
        Some(obj),
        decl_cache,
    )
}

/// Render a single slot from `obj` into lossless canonical S-expression source with full schema,
/// environment, and multi-layer `@prior` context (`glam view --src <slot>`, `R3H-HA-02`).
pub fn print_resolved_slot_in_object(obj: &ResolvedObject, path: &SlotPath) -> Option<String> {
    let slot = obj.slots.get(path)?;
    let known: BTreeSet<SlotPath> = obj.slots.keys().cloned().collect();
    let (mut print_env, known_data) = build_print_env_and_data(obj);
    let mut decl_cache = crate::cache::SlotDeclCache::default();
    Some(print_single_slot_in_env(
        obj,
        path,
        slot,
        &known,
        &known_data,
        &mut print_env,
        &mut decl_cache,
    ))
}

/// Render an entire `ResolvedObject` into lossless canonical S-expression source (`glam view --src`).
pub fn print_resolved_object(obj: &ResolvedObject) -> String {
    let known: BTreeSet<SlotPath> = obj.slots.keys().cloned().collect();
    let (mut print_env, known_data) = build_print_env_and_data(obj);
    let mut decl_cache = crate::cache::SlotDeclCache::default();
    let mut lines = Vec::new();
    for (p, slot) in &obj.slots {
        lines.push(print_single_slot_in_env(
            obj,
            p,
            slot,
            &known,
            &known_data,
            &mut print_env,
            &mut decl_cache,
        ));
    }
    lines.join("\n")
}

// ============================================================================
// Helpers
// ============================================================================

fn parse_data_modifiers(items: &[Sexpr]) -> Result<(bool, bool, ResourceMode, usize), SexprError> {
    let mut is_prop = false;
    let mut is_opaque = false;
    let mut mode = ResourceMode::UNRESTRICTED;
    let mut idx = 0;
    while let Some(Sexpr::Atom(a)) = items.get(idx) {
        match a.as_str() {
            ":prop" => is_prop = true,
            ":opaque" => is_opaque = true,
            ":linear" => mode = mode.join(ResourceMode::LINEAR),
            ":unique" => mode = mode.join(ResourceMode::UNIQUE),
            _ => break,
        }
        idx += 1;
    }
    Ok((is_prop, is_opaque, mode, idx))
}

fn fmt_data_modifiers(is_prop: bool, is_opaque: bool, mode: ResourceMode) -> String {
    let mut s = String::new();
    if is_prop {
        s.push_str(" :prop");
    }
    s.push_str(&fmt_schema_modifiers(is_opaque, mode));
    s
}

fn parse_schema_modifiers(items: &[Sexpr]) -> Result<(bool, ResourceMode, usize), SexprError> {
    let mut is_opaque = false;
    let mut mode = ResourceMode::UNRESTRICTED;
    let mut idx = 0;
    while let Some(Sexpr::Atom(a)) = items.get(idx) {
        match a.as_str() {
            ":opaque" => is_opaque = true,
            ":linear" => mode = mode.join(ResourceMode::LINEAR),
            ":unique" => mode = mode.join(ResourceMode::UNIQUE),
            _ => break,
        }
        idx += 1;
    }
    Ok((is_opaque, mode, idx))
}

fn fmt_schema_modifiers(is_opaque: bool, mode: ResourceMode) -> String {
    let mut s = String::new();
    if is_opaque {
        s.push_str(" :opaque");
    }
    if mode.is_linear() {
        s.push_str(" :linear");
    }
    if mode.is_unique() {
        s.push_str(" :unique");
    }
    s
}

fn parse_type_target(s: &Sexpr, what: &str) -> Result<(usize, SlotPath, bool), SexprError> {
    let (raw, is_unfold) = match s {
        Sexpr::List(sub)
            if sub.len() == 2 && matches!(&sub[0], Sexpr::Atom(a) if a == ":unfold") =>
        {
            (expect_atom(&sub[1], what)?, true)
        }
        other => (expect_atom(other, what)?, false),
    };
    let (is_prior, depth, path) = parse_surface_slot_ref(raw)?;
    if is_prior {
        return Err(SexprError::elab(format!("{what} cannot be a `prior` ref")));
    }
    Ok((depth, path, is_unfold))
}

/// Extract single-call inline borrow sugar (`&!var`) from a direct call/primop RHS inside `:let`/`:let*`.
fn extract_inline_borrows(expr: &Sexpr, seed: usize) -> Option<(Vec<(String, String)>, Sexpr)> {
    let Sexpr::List(items) = expr else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    if let Sexpr::Atom(h) = &items[0]
        && matches!(
            h.as_str(),
            ":borrow"
                | ":lam"
                | ":pi"
                | ":let"
                | ":let*"
                | ":let-pair"
                | ":match"
                | ":if"
                | ":rec"
                | ":try-alt"
                | ":seq"
                | ":state"
                | ":focus"
                | ":zoom"
                | ":zoom-pair"
                | ":split-state"
                | ":sigma"
        )
    {
        return None;
    }
    if !items
        .iter()
        .any(|it| matches!(it, Sexpr::Atom(a) if a.starts_with("&!") && a.len() > 2))
    {
        return None;
    }
    let mut borrows: Vec<(String, String)> = Vec::new();
    let mut rewritten = Vec::with_capacity(items.len());
    for item in items {
        if let Sexpr::Atom(a) = item
            && let Some(lin_name) = a.strip_prefix('&')
            && lin_name.starts_with('!')
            && lin_name.len() > 1
        {
            let b_alias = if let Some((_, existing)) = borrows.iter().find(|(t, _)| t == lin_name) {
                existing.clone()
            } else {
                let alias = format!("&__b{}_{}", seed, borrows.len());
                borrows.push((lin_name.to_string(), alias.clone()));
                alias
            };
            rewritten.push(Sexpr::Atom(b_alias));
        } else {
            rewritten.push(item.clone());
        }
    }
    if borrows.is_empty() {
        None
    } else {
        Some((borrows, Sexpr::List(rewritten)))
    }
}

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

fn parse_spec_hash_str(raw: &str) -> Result<SpecHash, SexprError> {
    let stripped = raw.strip_prefix('@').unwrap_or(raw);
    SpecHash::parse(stripped)
        .map_err(|e| SexprError::elab(format!("invalid SpecHash '{raw}': {e}")))
}

fn parse_spec_hash_atom(s: &Sexpr) -> Result<SpecHash, SexprError> {
    let a = expect_atom(s, "SpecHash")?;
    parse_spec_hash_str(a)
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
    let bits = k.bits();
    if let Some(rest) = a.strip_prefix('-') {
        if !k.is_signed() {
            return Err(SexprError::elab(format!(
                "negative literal '{a}' is out of range for unsigned {}",
                k.name()
            )));
        }
        let mag = parse_u64_str(rest)?;
        let max_neg_mag: u64 = 1u64 << (bits - 1);
        if mag > max_neg_mag {
            return Err(SexprError::elab(format!(
                "signed literal '{a}' out of range for {}",
                k.name()
            )));
        }
        let neg = (mag as i128).wrapping_neg() as u64;
        Ok(k.normalize(neg))
    } else {
        let val = parse_u64_str(a)?;
        let max_pos: u64 = if k.is_signed() {
            (1u64 << (bits - 1)) - 1
        } else if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if val > max_pos {
            return Err(SexprError::elab(format!(
                "integer literal '{a}' out of range for {} (max {max_pos})",
                k.name()
            )));
        }
        Ok(k.normalize(val))
    }
}

fn try_parse_int_atom(a: &str) -> Result<Option<ObjTerm>, SexprError> {
    let looks_numeric = a.starts_with(|c: char| c.is_ascii_digit())
        || (a.starts_with('-') && a.as_bytes().get(1).is_some_and(u8::is_ascii_digit));
    if !looks_numeric {
        return Ok(None);
    }
    for kind in IntKind::ALL.into_iter().rev() {
        if let Some(stem) = a.strip_suffix(kind.lower_name())
            && !stem.is_empty()
        {
            let v = parse_signed_or_unsigned(&Sexpr::Atom(stem.to_string()), kind)?;
            return Ok(Some(ObjTerm::IntVal(kind, v)));
        }
    }
    let v = parse_u64_str(a)?;
    Ok(Some(ObjTerm::u64_val(v)))
}

fn try_parse_prim_op(name: &str) -> Option<PrimOp> {
    match name {
        "bool.not" => return Some(PrimOp::BoolNot),
        "bool.and" => return Some(PrimOp::BoolAnd),
        "bool.or" => return Some(PrimOp::BoolOr),
        "str.from-u64" => return Some(PrimOp::StrFromU64),
        "bytes.len" => return Some(PrimOp::BytesLen),
        "bytes.slice" => return Some(PrimOp::BytesSlice),
        "bytes.get" => return Some(PrimOp::BytesGet),
        "bytes.eq" => return Some(PrimOp::BytesEq),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("bytes.push-le.")
        && let Some(k) = IntKind::from_lower_name(rest)
    {
        return Some(PrimOp::BytesPushLe(k));
    }
    let (head, rest) = name.split_once('.')?;
    let k = IntKind::from_lower_name(head)?;
    if let Some((op_s, mode_s)) = rest.split_once('.') {
        if op_s == "cast" {
            let to = IntKind::from_lower_name(mode_s)?;
            return Some(PrimOp::IntCast { from: k, to });
        }
        return match (op_s, mode_s) {
            ("add", "wrap") => Some(PrimOp::IntAddWrap(k)),
            ("sub", "wrap") => Some(PrimOp::IntSubWrap(k)),
            ("mul", "wrap") => Some(PrimOp::IntMulWrap(k)),
            ("add", "carry") => Some(PrimOp::IntAddCarry(k)),
            ("sub", "borrow") => Some(PrimOp::IntSubBorrow(k)),
            ("mul", "wide") => Some(PrimOp::IntMulWide(k)),
            (a, "ok") => Some(PrimOp::IntArithOk(k, ArithOp::from_name(a)?)),
            (a, "exact") => Some(PrimOp::IntExact(k, ArithOp::from_name(a)?)),
            (a, "opt") => Some(PrimOp::IntOpt(k, ArithOp::from_name(a)?)),
            _ => None,
        };
    }
    match rest {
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
        PrimOp::IntAddWrap(ik) => format!("{}.add.wrap", k(ik)),
        PrimOp::IntSubWrap(ik) => format!("{}.sub.wrap", k(ik)),
        PrimOp::IntMulWrap(ik) => format!("{}.mul.wrap", k(ik)),
        PrimOp::IntArithOk(ik, aop) => format!("{}.{}.ok", k(ik), aop.name()),
        PrimOp::IntExact(ik, aop) => format!("{}.{}.exact", k(ik), aop.name()),
        PrimOp::IntOpt(ik, aop) => format!("{}.{}.opt", k(ik), aop.name()),
        PrimOp::IntAddCarry(ik) => format!("{}.add.carry", k(ik)),
        PrimOp::IntSubBorrow(ik) => format!("{}.sub.borrow", k(ik)),
        PrimOp::IntMulWide(ik) => format!("{}.mul.wide", k(ik)),
        PrimOp::IntAnd(ik) => format!("{}.and", k(ik)),
        PrimOp::IntOr(ik) => format!("{}.or", k(ik)),
        PrimOp::IntXor(ik) => format!("{}.xor", k(ik)),
        PrimOp::IntShl(ik) => format!("{}.shl", k(ik)),
        PrimOp::IntShr(ik) => format!("{}.shr", k(ik)),
        PrimOp::IntEq(ik) => format!("{}.eq", k(ik)),
        PrimOp::IntNe(ik) => format!("{}.ne", k(ik)),
        PrimOp::IntLt(ik) => format!("{}.lt", k(ik)),
        PrimOp::IntLe(ik) => format!("{}.le", k(ik)),
        PrimOp::IntCast { from, to } => format!("{}.cast.{}", k(from), k(to)),
        PrimOp::BoolNot => "bool.not".into(),
        PrimOp::BoolAnd => "bool.and".into(),
        PrimOp::BoolOr => "bool.or".into(),
        PrimOp::StrConcat => "str.concat".into(),
        PrimOp::StrFromU64 => "str.from-u64".into(),
        PrimOp::BytesLen => "bytes.len".into(),
        PrimOp::BytesConcat => "bytes.concat".into(),
        PrimOp::BytesPushLe(ik) => format!("bytes.push-le.{}", k(ik)),
        PrimOp::BytesSlice => "bytes.slice".into(),
        PrimOp::BytesGet => "bytes.get".into(),
        PrimOp::BytesEq => "bytes.eq".into(),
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
    use crate::{CheckCache, SpecNode, SpecStore, check_object};
    use glam_kernel::Env;

    #[test]
    fn sexpr_sigils_shadowing_rules_auto_deps_and_lossless_roundtrip() {
        let tx_src = r#"
            (:tx (:into main/wip/test)
                 (:expect-base blake3-256:0000)
                 (:author "agent-1")
                 (:message "add verified helper")
              (:introduce abi.stack_align : :U64 = 16)
              (:introduce step_add : (:-> (! :U64) ($ :U64) :U64) =
                (:lam ((!c : :U64) ($d : :U64)) (:u64.add.wrap !c $d)))
              (:introduce linear_pipe : (:-> (! :U64) :U64) =
                (:lam (!c : :U64)
                  (:seq (!c : :U64)
                    (step_add (:unfold abi.stack_align))
                    (step_add 4))))
              (:introduce META.doc.summary : :Str =
                (:str.concat "align=" (:str.from-u64 abi.stack_align)))
              (:introduce magic : :Bytes = #x"7f454c46"))
        "#;

        let doc = parse_tx_sexpr(tx_src).expect("parse tx");
        assert_eq!(doc.into.as_deref(), Some("main/wip/test"));
        assert_eq!(doc.delta.clauses.len(), 5);

        let ClauseKind::Introduce {
            body: SlotBody::Term { deps, .. },
            ..
        } = &doc.delta.clauses[2].kind
        else {
            panic!("expected linear_pipe term");
        };
        assert!(deps.contains(&ReadDep::interface(SlotPath::single("step_add"))));
        assert!(deps.contains(&ReadDep::impl_dep(SlotPath::new(["abi", "stack_align"]))));

        let mut store = SpecStore::new();
        let mut spec = SpecNode::new();
        spec.clauses = doc.delta.clauses;
        let root = store.insert(spec);
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), root.clone())
            .expect("S-expr elaborated object QTT-checks cleanly!");
        assert_eq!(rep.checked_slots, 5);

        // Lossless print -> re-parse roundtrip MUST yield identical hashes!
        let printed = print_resolved_object(&rep.resolved);
        let reparsed = parse_delta_sexpr(&printed).expect("reparse printed object");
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
                "iface drift on {p}"
            );
            assert_eq!(s1.impl_hash(), s2.impl_hash(), "impl drift on {p}");
        }

        // Shadowing rules: `$x` and `~t` shadowing MUST be rejected; `!c` linear rebinding MUST be accepted!
        assert!(
            parse_term_sexpr("(:lam ($x : :U64) (:let ($x : :U64) 1 $x))").is_err(),
            "shadowing unrestricted `$x` MUST be rejected"
        );
        assert!(
            parse_term_sexpr("(:lam (~t : (:Type 0)) (:let (~t : (:Type 0)) :U64 0))").is_err(),
            "shadowing erased `~t` MUST be rejected"
        );
        assert!(
            parse_term_sexpr("(:lam (!c : :U64) (:let (!c : :U64) (:u64.add.wrap !c 1) !c))")
                .is_ok(),
            "linear `!c` shadowing/rebinding MUST be accepted"
        );
    }

    #[test]
    fn sexpr_open_data_struct_inheritance_remove_and_with_roundtrip() {
        let src = r#"
            (:tx (:author "test") (:message "open data & struct inheritance + remove + with")
              ; Base open variant `Expr` using `.` open self-recursion
              (:data Expr ()
                (Const ($ :U64))
                (Add ($ .) ($ .))
                (Mul ($ .) ($ .)))

              ; Inherit `Expr` into a NEW data type `ExtExpr` adding `Div` and removing `Mul`!
              (:extend ExtExpr
                (:add-parent ^Expr)
                (:introduce Div : (:ctor ($ .) ($ .)))
                (:remove Mul))

              ; Base open struct `State`
              (:struct State
                (sp : ^Expr)
                (open_frames : :U64))

              ; Inherit `State` into `TracedState` adding ghost field `cycles`!
              (:extend TracedState
                (:add-parent ^State)
                (:introduce cycles : (:field :U64)))

              ; Construct & match on `ExtExpr` (rebound `Add` takes `ExtExpr`, `Div` works!)
              (:introduce e : ExtExpr =
                (:ctor ExtExpr.Div
                  (:ctor ExtExpr.Add (:ctor ExtExpr.Const 10) (:ctor ExtExpr.Const 20))
                  (:ctor ExtExpr.Const 3)))

              (:introduce is_div : :Bool =
                (:match e ExtExpr :Bool
                  (:arm Add ($a $b) :false)
                  (:arm Const ($n) :false)
                  (:arm Div ($a $b) :true)))

              ; Polymorphic `:with` on `TracedState` preserves untouched `cycles` & `open_frames`!
              (:introduce bump_sp : (:-> ($ TracedState) TracedState) =
                (:lam ($st : TracedState)
                  (:with TracedState $st (sp (:ctor Expr.Const 99))))))
        "#;

        let doc = parse_tx_sexpr(src).expect("parse open data/struct tx");
        let mut store = SpecStore::new();
        let mut spec = SpecNode::new();
        spec.clauses = doc.delta.clauses;
        let root = store.insert(spec);
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), root.clone())
            .expect("open data & struct inheritance + remove + with QTT-checks cleanly!");

        // Verify `Expr` still has `{Add, Const, Mul}` while `ExtExpr` has `{Add, Const, Div}`!
        let ResolvedSlot::DataDecl {
            ctors: base_ctors, ..
        } = &rep.resolved.slots[&SlotPath::single("Expr")]
        else {
            panic!("expected Expr DataDecl");
        };
        let base_names: Vec<&str> = base_ctors.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(base_names, vec!["Add", "Const", "Mul"]);

        let ResolvedSlot::DataDecl {
            ctors: ext_ctors, ..
        } = &rep.resolved.slots[&SlotPath::single("ExtExpr")]
        else {
            panic!("expected ExtExpr DataDecl");
        };
        let ext_names: Vec<&str> = ext_ctors.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(ext_names, vec!["Add", "Const", "Div"]);

        // Verify `State` has `{open_frames, sp}` while `TracedState` has `{cycles, open_frames, sp}`!
        let ResolvedSlot::StructDecl { fields: tf, .. } =
            &rep.resolved.slots[&SlotPath::single("TracedState")]
        else {
            panic!("expected TracedState StructDecl");
        };
        let tfield_names: Vec<&str> = tf.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(tfield_names, vec!["cycles", "open_frames", "sp"]);

        // Verify constructing removed `ExtExpr.Mul` is REJECTED cleanly!
        let bad_tx = parse_delta_sexpr(
            "(:introduce bad : ExtExpr = (:ctor ExtExpr.Mul (:ctor ExtExpr.Const 1) (:ctor ExtExpr.Const 2)))",
        )
        .expect("parse bad");
        let mut bad_spec = SpecNode::new().with_parent(ParentEdge::static_parent(root.clone()));
        bad_spec.clauses = bad_tx.clauses;
        let bad_root = store.insert(bad_spec);
        assert!(
            matches!(
                check_object(&mut store, &mut cache, &Env::new(), bad_root),
                Err(crate::ObjError::UnknownCtor { ref ctor, .. }) if ctor == "Mul"
            ),
            "constructing removed variant ExtExpr.Mul MUST fail with UnknownCtor"
        );
    }

    #[test]
    fn crypto_agile_spec_hash_surface_forms_and_grouped_clauses_parse() {
        let hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let expected = SpecHash::parse(&format!("blake3-256:{hex}")).expect("valid SpecHash");
        let src = format!("((:add-parent @blake3-256:{hex}) (:remove-parent @blake3-256:{hex}))");
        let doc = parse_tx_sexpr(&src).expect("parse canonical algorithm-tagged hash");
        assert_eq!(
            doc.delta.add_parents,
            vec![ParentEdge::static_parent(expected.clone())]
        );
        assert_eq!(doc.delta.remove_parents, vec![expected]);

        // Bare hex, shorthand aliases, and unknown algorithms MUST all be rejected!
        assert!(parse_tx_sexpr(&format!("(:add-parent @{hex})")).is_err());
        assert!(parse_tx_sexpr(&format!("(:add-parent @b3:{hex})")).is_err());
        assert!(parse_tx_sexpr(&format!("(:add-parent @blake3:{hex})")).is_err());
        assert!(parse_tx_sexpr(&format!("(:add-parent @sha999:{hex})")).is_err());
    }

    #[test]
    fn type_first_total_arithmetic_syntax_and_auto_exact_proof_synthesis() {
        // Bare silent-wrap names (`:u64.add`, `:add.u64`, `:div.u64`) MUST be rejected!
        assert!(parse_term_sexpr("(:u64.add 1 2)").is_err());
        assert!(parse_term_sexpr("(:add.u64 1 2)").is_err());
        assert!(parse_term_sexpr("(:div.u64 10 2)").is_err());

        let tx_src = r#"
            (:tx
              (:introduce wrap_ok : :U64 = (:u64.add.wrap 18446744073709551615 1))
              (:introduce exact_ok : :U64 = (:u64.add.exact 10 20 :_))
              (:introduce div_ok : :U64 = (:u64.div.exact 100 4 :_))
              (:introduce opt_div0 : (:prod :Bool :U64) = (:u64.div.opt 100 0))
              (:introduce carry_sum : (:prod :Bool :U64) = (:u64.add.carry 18446744073709551615 5))
              (:introduce borrow_diff : (:prod :Bool :U64) = (:u64.sub.borrow 3 5))
              (:introduce wide_u64 : (:prod :U64 :U64) = (:u64.mul.wide 18446744073709551615 18446744073709551615))
              (:introduce wide_i8 : (:prod :I8 :U8) = (:i8.mul.wide -1i8 1i8))
              (:introduce cast_val : :U32 = (:u64.cast.u32 42))
              (:introduce bytes_val : :Bytes = (:bytes.push-le.u32 (:bytes.concat #x"01" #x"02") 0x11223344u32)))
        "#;
        let doc = parse_tx_sexpr(tx_src).expect("parse type-first total arithmetic");
        let mut store = SpecStore::new();
        let root = store.insert(SpecNode {
            parents: vec![],
            clauses: doc.delta.clauses,
        });
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), root)
            .expect("all type-first total arithmetic ops QTT-check cleanly!");

        // Lossless print -> re-parse roundtrip!
        let printed = print_resolved_object(&rep.resolved);
        let reparsed = parse_delta_sexpr(&printed).expect("reparse printed arithmetic");
        let root2 = store.insert(SpecNode {
            parents: vec![],
            clauses: reparsed.clauses,
        });
        check_object(&mut store, &mut cache, &Env::new(), root2).expect("roundtrip checks");

        // Overflowing `:u64.add.exact` MUST be rejected at implicit synthesis / QTT check!
        let bad_ovf = parse_delta_sexpr(
            "(:introduce bad : :U64 = (:u64.add.exact 18446744073709551615 1 :_))",
        )
        .unwrap();
        let bad_root = store.insert(SpecNode {
            parents: vec![],
            clauses: bad_ovf.clauses,
        });
        assert!(check_object(&mut store, &mut cache, &Env::new(), bad_root).is_err());

        // Division by zero `:u64.div.exact` and signed `I8::MIN / -1` MUST be rejected!
        for bad_src in [
            "(:introduce bad : :U64 = (:u64.div.exact 10 0 :_))",
            "(:introduce bad : :I8 = (:i8.div.exact -128i8 -1i8 :_))",
            "(:introduce bad : :I8 = (:i8.rem.exact -128i8 -1i8 :_))",
        ] {
            let d = parse_delta_sexpr(bad_src).unwrap();
            let r = store.insert(SpecNode {
                parents: vec![],
                clauses: d.clauses,
            });
            assert!(
                check_object(&mut store, &mut cache, &Env::new(), r).is_err(),
                "expected QTT rejection for {bad_src}"
            );
        }
    }

    #[test]
    fn parser_scales_linearly_on_wide_tx_and_deep_let_chains() {
        use std::time::Instant;

        fn build_deep_let_star(n: usize) -> String {
            let mut s = String::with_capacity(n * 42 + 64);
            s.push_str("(:introduce deep : :U64 = (:let* (");
            s.push_str("($x0 : :U64 0)");
            for i in 1..n {
                s.push_str(&format!(" ($x{i} : :U64 (:u64.add.wrap $x{} 1))", i - 1));
            }
            s.push_str(&format!(") $x{}))", n - 1));
            s
        }

        fn build_wide_tx(n: usize) -> String {
            let mut s = String::with_capacity(n * 48 + 32);
            s.push_str("(:tx");
            for i in 0..n {
                s.push_str(&format!(
                    " (:introduce s_{i} : :U64 = (:u64.add.wrap {i} 1))"
                ));
            }
            s.push(')');
            s
        }

        // Deeply nested raw S-expression (4,000 levels) must parse iteratively without stack overflow!
        let depth = 4_000;
        let mut deep_sexpr = String::with_capacity(depth * 2 + 4);
        for _ in 0..depth {
            deep_sexpr.push('(');
        }
        deep_sexpr.push('1');
        for _ in 0..depth {
            deep_sexpr.push(')');
        }
        parse_sexprs(&deep_sexpr)
            .expect("4000-deep iterative S-expr parses without stack overflow");

        // Verify linear scaling on deep `:let*` chains (previously O(N^2) in ElabCtx!) using
        // interleaved pairs so parallel workspace CPU bursts cannot skew 1k vs 2k independently.
        let d_small = build_deep_let_star(1_000);
        let d_large = build_deep_let_star(2_000);
        let mut deep_ratio = f64::INFINITY;
        let mut dt_s = 0.0;
        let mut dt_l = 0.0;
        for _ in 0..5 {
            let t0 = Instant::now();
            let d1 = parse_tx_sexpr(&d_small).expect("parse ok");
            let s_dt = t0.elapsed().as_secs_f64();
            assert_eq!(d1.delta.clauses.len(), 1);
            let t1 = Instant::now();
            let d2 = parse_tx_sexpr(&d_large).expect("parse ok");
            let l_dt = t1.elapsed().as_secs_f64();
            assert_eq!(d2.delta.clauses.len(), 1);
            let r = l_dt / s_dt.max(1e-6);
            if r < deep_ratio {
                deep_ratio = r;
                dt_s = s_dt;
                dt_l = l_dt;
            }
        }
        assert!(
            deep_ratio < 3.4,
            "deep :let* elaboration appears superlinear: 1k={dt_s:.4}s 2k={dt_l:.4}s ratio={deep_ratio:.2}x"
        );

        // Verify linear scaling on wide transactions (2k -> 4k clauses) using interleaved pairs
        // so parallel workspace CPU bursts do not skew `small` vs `large` independently.
        let w_small = build_wide_tx(2_000);
        let w_large = build_wide_tx(4_000);
        let mut wide_ratio = f64::INFINITY;
        let mut wt_s = 0.0;
        let mut wt_l = 0.0;
        for _ in 0..3 {
            let t0 = Instant::now();
            let d1 = parse_tx_sexpr(&w_small).expect("parse ok");
            let s_dt = t0.elapsed().as_secs_f64();
            assert_eq!(d1.delta.clauses.len(), 2_000);
            let t1 = Instant::now();
            let d2 = parse_tx_sexpr(&w_large).expect("parse ok");
            let l_dt = t1.elapsed().as_secs_f64();
            assert_eq!(d2.delta.clauses.len(), 4_000);
            let r = l_dt / s_dt.max(1e-6);
            if r < wide_ratio {
                wide_ratio = r;
                wt_s = s_dt;
                wt_l = l_dt;
            }
        }
        assert!(
            wide_ratio < 3.4,
            "wide tx parsing appears superlinear: 2k={wt_s:.4}s 4k={wt_l:.4}s ratio={wide_ratio:.2}x"
        );

        // Verify linear tokenizer scaling on large hex byte blobs `#x"..."` and escaped strings `"..."`
        let mk_hex_tx = |n_bytes: usize| {
            let mut s = String::with_capacity(n_bytes * 2 + 64);
            s.push_str("(:introduce blob : :Bytes = #x\"");
            for i in 0..n_bytes {
                s.push_str(&format!("{:02x}", (i & 0xff)));
            }
            s.push_str("\")");
            s
        };
        let mk_str_tx = |n_chars: usize| {
            let mut s = String::with_capacity(n_chars * 2 + 64);
            s.push_str("(:introduce text : :Str = \"");
            for i in 0..n_chars {
                match i % 16 {
                    0 => s.push_str("\\n"),
                    1 => s.push_str("\\\""),
                    2 => s.push_str("\\\\"),
                    _ => s.push((b'a' + (i % 26) as u8) as char),
                }
            }
            s.push_str("\")");
            s
        };
        let min_interleaved_ratio = |small: &str, large: &str| -> (f64, f64, f64) {
            let mut best_r = f64::INFINITY;
            let mut best_s = 0.0;
            let mut best_l = 0.0;
            for _ in 0..5 {
                let t0 = Instant::now();
                let d1 = parse_tx_sexpr(small).expect("parse ok");
                let s_dt = t0.elapsed().as_secs_f64();
                assert_eq!(d1.delta.clauses.len(), 1);
                let t1 = Instant::now();
                let d2 = parse_tx_sexpr(large).expect("parse ok");
                let l_dt = t1.elapsed().as_secs_f64();
                assert_eq!(d2.delta.clauses.len(), 1);
                let r = l_dt / s_dt.max(1e-6);
                if r < best_r {
                    best_r = r;
                    best_s = s_dt;
                    best_l = l_dt;
                }
            }
            (best_s, best_l, best_r)
        };

        let h1 = mk_hex_tx(100_000);
        let h2 = mk_hex_tx(200_000);
        let (dh1, dh2, hex_ratio) = min_interleaved_ratio(&h1, &h2);
        assert!(
            hex_ratio < 3.4,
            "tokenizer hex blob scaling appears superlinear: 100KB={dh1:.4}s 200KB={dh2:.4}s ratio={hex_ratio:.2}x"
        );

        let s1 = mk_str_tx(100_000);
        let s2 = mk_str_tx(200_000);
        let (ds1, ds2, str_ratio) = min_interleaved_ratio(&s1, &s2);
        assert!(
            str_ratio < 3.4,
            "tokenizer string literal scaling appears superlinear: 100KB={ds1:.4}s 200KB={ds2:.4}s ratio={str_ratio:.2}x"
        );
    }

    #[test]
    fn phase_t1_surface_gadt_prop_acc_wire_and_printer_roundtrip() {
        use crate::cache::{CheckCache, check_object};
        use crate::envelope::{pack_spec_envelope, unpack_spec_envelope};
        use crate::spec::{SpecNode, SpecStore};
        use glam_hash::HashAlg;
        use glam_kernel::Env;

        let src = r#"(:tx
          (:data Ty () (TU64) (TBool))
          (:introduce interp : (:-> Ty (:Type 0)) =
            (:lam ($t : Ty)
              (:match $t Ty (:Type 0)
                (:arm TU64 () :U64)
                (:arm TBool () :Bool))))
          (:data Expr () : ((~t : ^Ty))
            (LitU64 ($n : :U64) : ((:ctor ^Ty.TU64)))
            (LitBool ($b : :Bool) : ((:ctor ^Ty.TBool)))
            (Add ($a : (. (:ctor ^Ty.TU64))) ($b : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TU64)))
            (EqU64 ($a : (. (:ctor ^Ty.TU64))) ($b : (. (:ctor ^Ty.TU64))) : ((:ctor ^Ty.TBool)))
            (If (~t : ^Ty) ($c : (. (:ctor ^Ty.TBool))) ($a : (. ~t)) ($b : (. ~t)) : (~t)))
          (:introduce eval : (:pi ((~t : Ty) ($e : (Expr ~t))) (interp ~t)) =
            (:rec ($self (~t : Ty) ($e : (Expr ~t))) -> (interp ~t)
              (:match $e Expr (:motive (~mt ~me) (interp ~mt))
                (:arm LitU64 ($n) $n)
                (:arm LitBool ($b) $b)
                (:arm Add ($a $b)
                  (:u64.add.wrap ($self (:ctor Ty.TU64) $a) ($self (:ctor Ty.TU64) $b)))
                (:arm EqU64 ($a $b)
                  (:u64.eq ($self (:ctor Ty.TU64) $a) ($self (:ctor Ty.TU64) $b)))
                (:arm If (~it $c $a $b)
                  (:if ($self (:ctor Ty.TBool) $c) ($self ~it $a) ($self ~it $b))))))
          (:introduce unwrap_u64 : (:-> (Expr (:ctor Ty.TU64)) :U64) =
            (:lam ($e : (Expr (:ctor Ty.TU64)))
              (:match $e Expr :U64
                (:arm LitU64 ($n) $n)
                (:arm Add ($a $b) 1)
                (:arm If (~it $c $a $b) 2))))
          (:data :prop EqF ((~A : (:Type 0)) (~x : ~A)) : ((~y : ~A))
            (ReflF : (~x)))
          (:introduce absurd_u64 : (:pi ((~p : (EqF :U64 0 1))) :U64) =
            (:lam (~p : (EqF :U64 0 1))
              (:match ~p EqF :U64)))
          (:data :prop Acc ((~A : (:Type 0)) (~r : (:pi ((~x : ~A) (~y : ~A)) :Prop))) : ((~x : ~A))
            (AccIntro (~x : ~A) (~h : (:pi ((~y : ~A) (~p : (~r ~y ~x))) (. ~A ~r ~y))) : (~x)))
          (:introduce sample : :U64 =
            (eval (:ctor Ty.TU64)
              (:ctor Expr.If (:ctor Ty.TU64)
                (:ctor Expr.EqU64 (:ctor Expr.LitU64 3) (:ctor Expr.LitU64 3))
                (:ctor Expr.Add (:ctor Expr.LitU64 10) (:ctor Expr.LitU64 32))
                (:ctor Expr.LitU64 0)))))"#;

        let tx = parse_tx_sexpr(src).expect("parse GADT + Prop Acc tx");
        let spec = SpecNode {
            parents: tx.delta.add_parents,
            clauses: tx.delta.clauses,
        };
        // 1. Canonical CasEnvelope wire roundtrip!
        let env_wire = pack_spec_envelope(&spec, HashAlg::Blake3_256);
        let unpacked = unpack_spec_envelope(&env_wire).expect("unpack GADT SpecNode");
        assert_eq!(
            unpacked, spec,
            "wire roundtrip must preserve indexed DataSchema/CtorField/MatchData/Rec"
        );

        // 2. Full resolution + kernel typechecking!
        let mut store = SpecStore::new();
        let sh = store.insert(unpacked);
        let mut cache = CheckCache::new();
        let rep = check_object(&mut store, &mut cache, &Env::new(), sh)
            .expect("GADT + absurd_u64 + Prop Acc must check cleanly");

        // 3. Lossless printer -> re-parse -> re-check roundtrip!
        let printed = print_resolved_object(&rep.resolved);
        let tx2 = parse_tx_sexpr(&printed)
            .unwrap_or_else(|e| panic!("re-parse printed GADT failed: {e}\n{printed}"));
        let sh2 = store.insert(SpecNode {
            parents: tx2.delta.add_parents,
            clauses: tx2.delta.clauses,
        });
        let rep2 = check_object(&mut store, &mut cache, &Env::new(), sh2)
            .unwrap_or_else(|e| panic!("re-check printed GADT failed: {e:?}\n{printed}"));
        assert_eq!(
            rep2.resolved.slots[&SlotPath::single("sample")].impl_hash(),
            rep.resolved.slots[&SlotPath::single("sample")].impl_hash(),
            "printed GADT roundtrip must preserve canonical ImplHash"
        );
    }

    #[test]
    fn audit_r2v_2_state_block_iterative_and_with_struct_shift_metering() {
        // 1. `R2V-S2-06a`: 100-step `:state` block (> MAX_ELAB_DEPTH = 64) MUST elaborate cleanly!
        {
            let mut steps = String::new();
            for _ in 0..100 {
                steps.push_str(" (:focus a ($x) (:u64.add.wrap $x 1))");
            }
            let src = format!(
                r#"(:tx
                  (:struct :linear S (a : :U64) (b : :U64))
                  (:introduce run : (:-> (! S) S) =
                    (:lam ((!s : S)) (:state (!s : S){steps} !s))))"#
            );
            let tx = parse_tx_sexpr(&src)
                .expect("R2V-S2-06a: 100-step :state block must elaborate iteratively without hitting MAX_ELAB_DEPTH");
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let mut cache = CheckCache::new();
            check_object(&mut store, &mut cache, &Env::new(), sh)
                .expect("R2V-S2-06a: 100-step :state block must QTT-check cleanly");
        }

        // 2. `R2V-S2-06b`: `:state` block amplifying a flat large `StateTy` across thousands of steps
        //    MUST fail fast on `MAX_ELAB_NODES` inside `elab_state_block` (not pre-elaboration OOM)!
        {
            let mut big_ty = String::from("(:Record");
            for i in 0..400 {
                big_ty.push_str(&format!(" (f{i} :U64)"));
            }
            big_ty.push(')');
            let mut steps = String::new();
            for _ in 0..2_000 {
                steps.push_str(" (= !s)");
            }
            let src = format!(
                "(:tx (:introduce bomb : (:-> (! {big_ty}) {big_ty}) = (:lam ((!s : {big_ty})) (:state (!s : {big_ty}){steps} !s))))"
            );
            let t0 = std::time::Instant::now();
            let err = parse_tx_sexpr(&src).unwrap_err();
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(5),
                "R2V-S2-06b: amplified :state block must reject promptly"
            );
            assert!(
                err.to_string().contains("maximum node budget"),
                "R2V-S2-06b: expected MAX_ELAB_NODES error, got {err}"
            );
        }

        // 3. `R2V-S2-07`: Deeply nested `WithStruct` shifting a large update subtree MUST hit
        //    `MAX_LOWERED_NODES` (`ResourceLimitExceeded`) cleanly!
        {
            let mut big_val = ObjTerm::u64_val(1);
            for _ in 0..2_000 {
                big_val =
                    ObjTerm::let_in(Usage::Many, ObjTerm::u64_ty(), ObjTerm::u64_val(1), big_val);
            }
            let mut nested = big_val;
            for _ in 0..150 {
                nested = ObjTerm::WithStruct {
                    schema: SchemaRef::final_at(0, SlotPath::single("S")),
                    base: Box::new(ObjTerm::Var(0)),
                    updates: vec![("a".into(), nested)],
                };
            }
            let mut tx = parse_tx_sexpr("(:tx (:struct S (a : :U64) (b : :U64)))").unwrap();
            tx.delta.clauses.push(SlotClause::new(
                SlotPath::single("bomb"),
                ClauseKind::Introduce {
                    contract: ObjTerm::pi(
                        Usage::Many,
                        ObjTerm::DataTy {
                            data: SchemaRef::final_at(0, SlotPath::single("S")),
                            args: vec![],
                        },
                        ObjTerm::DataTy {
                            data: SchemaRef::final_at(0, SlotPath::single("S")),
                            args: vec![],
                        },
                    ),
                    body: SlotBody::term(
                        ObjTerm::lam(
                            Usage::Many,
                            ObjTerm::DataTy {
                                data: SchemaRef::final_at(0, SlotPath::single("S")),
                                args: vec![],
                            },
                            nested,
                        ),
                        vec![],
                    ),
                },
            ));
            let mut store = SpecStore::new();
            let sh = store.insert(SpecNode {
                parents: tx.delta.add_parents,
                clauses: tx.delta.clauses,
            });
            let err = crate::resolve_object(&mut store, sh).unwrap_err();
            assert!(
                matches!(err, crate::ObjError::ResourceLimitExceeded(_)),
                "R2V-S2-07: nested WithStruct shifting large subtree must trip MAX_LOWERED_NODES: {err:?}"
            );
        }
    }
}
