//! Deterministic structured slot paths (`List Segment`), greedy longest-prefix
//! `PathMap` (`Prefix -> Option<Prefix>`) with implicit terminal `""` leaf suffix,
//! and split `EdgeMap` (`Unified` vs. `Split { defs, refs }`).

use std::collections::BTreeMap;
use std::fmt;

use glam_hash::CanonicalHasher;

/// Deterministic, edit-stable canonical slot key (zero minted UUIDs).
///
/// Ordinary path segments are non-empty; the empty string `""` is reserved exclusively
/// as the implicit terminal leaf marker during `PathMap` matching so directory-style
/// prefix rewrites move `foo` together with `foo.doc.*` while leaf-exact rules
/// (`["foo", ""]`) target only the definition `foo`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotPath(pub Vec<String>);

impl SlotPath {
    pub fn new(segments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self(segments.into_iter().map(Into::into).collect())
    }

    pub fn single(name: impl Into<String>) -> Self {
        Self(vec![name.into()])
    }

    pub fn from_dotted(dotted: &str) -> Self {
        if dotted.is_empty() || dotted == "." {
            Self(Vec::new())
        } else {
            Self(dotted.split('.').map(String::from).collect())
        }
    }

    pub fn join(&self, suffix: &SlotPath) -> SlotPath {
        let mut out = Vec::with_capacity(self.0.len() + suffix.0.len());
        out.extend(self.0.iter().cloned());
        out.extend(suffix.0.iter().cloned());
        SlotPath(out)
    }

    pub fn with_prefix(&self, prefix: &[String]) -> SlotPath {
        let mut out = Vec::with_capacity(prefix.len() + self.0.len());
        out.extend(prefix.iter().cloned());
        out.extend(self.0.iter().cloned());
        SlotPath(out)
    }

    /// Expand this concrete slot path to its implicit terminal-`""` leaf key for `PathMap` matching.
    pub fn to_leaf_key(&self) -> Vec<String> {
        let mut key = Vec::with_capacity(self.0.len() + 1);
        key.extend(self.0.iter().cloned());
        key.push(String::new());
        key
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn starts_with(&self, prefix: &SlotPath) -> bool {
        self.0.len() >= prefix.0.len() && self.0[..prefix.0.len()] == prefix.0[..]
    }

    pub fn strip_prefix(&self, prefix: &SlotPath) -> Option<SlotPath> {
        if self.starts_with(prefix) {
            Some(SlotPath(self.0[prefix.0.len()..].to_vec()))
        } else {
            None
        }
    }

    pub fn parent(&self) -> Option<SlotPath> {
        if self.0.is_empty() {
            None
        } else {
            Some(SlotPath(self.0[..self.0.len() - 1].to_vec()))
        }
    }

    pub fn leaf_name(&self) -> Option<&str> {
        self.0.last().map(String::as_str)
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_path(&self.0);
    }

    /// Canonical kernel symbol name for an elaborated slot path (e.g., `Op.ADD.encode`).
    pub fn to_dotted(&self) -> String {
        self.0.join(".")
    }

    /// Canonical kernel `Env` global/inductive symbol for this slot path:
    /// `"."` for the top-level empty path `SlotPath([])`, `to_dotted()` otherwise (`R9-S2-08`).
    pub fn env_symbol(&self) -> String {
        if self.0.is_empty() {
            ".".to_string()
        } else {
            self.to_dotted()
        }
    }

    /// Canonical symbol for referencing the `final` slot at relative lexical `depth`.
    ///
    /// - `depth == 0`, non-empty path: `"a.b"`
    /// - `depth == 0`, empty path (current prefix-object itself): `"."`
    /// - `depth >= 1`, non-empty path: `"^a.b"`, `"^^a.b"`, ...
    /// - `depth >= 1`, empty path: `"^."`, `"^^."`, ...
    pub fn final_symbol(&self, depth: usize) -> String {
        let carets = "^".repeat(depth);
        if self.0.is_empty() {
            format!("{carets}.")
        } else {
            format!("{carets}{}", self.to_dotted())
        }
    }

    /// Canonical symbol for referencing the `prior` C3/sequential layer of this slot at `depth`.
    pub fn prior_symbol(&self, depth: usize) -> String {
        let carets = "^".repeat(depth);
        if self.0.is_empty() {
            format!("{carets}@prior")
        } else {
            format!("{carets}@prior.{}", self.to_dotted())
        }
    }

    /// Resolve a relative reference `(depth, rel_path)` from `current_prefix`.
    ///
    /// - If `depth <= current_prefix.len()`: resolves internally inside this `SpecNode`
    ///   (`Ok(resolved_abs_path)`).
    /// - If `depth > current_prefix.len()`: escapes this `SpecNode` with remaining
    ///   `excess_depth = depth - current_prefix.len()` (`Err((excess_depth, rel_path))`).
    pub fn resolve_relative(
        current_prefix: &SlotPath,
        depth: usize,
        rel_path: &SlotPath,
    ) -> Result<SlotPath, (usize, SlotPath)> {
        if depth <= current_prefix.0.len() {
            let keep = current_prefix.0.len() - depth;
            let mut segs = Vec::with_capacity(keep + rel_path.0.len());
            segs.extend_from_slice(&current_prefix.0[..keep]);
            segs.extend(rel_path.0.iter().cloned());
            Ok(SlotPath(segs))
        } else {
            Err((depth - current_prefix.0.len(), rel_path.clone()))
        }
    }
}

/// Parsed canonical slot reference stored inside a `Term::Global` prior to final lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalSlotRef {
    Final { depth: usize, path: SlotPath },
    Prior { depth: usize, path: SlotPath },
}

fn parse_validated_dotted_path(s: &str) -> Option<SlotPath> {
    if s.is_empty() {
        return None;
    }
    let mut segs = Vec::new();
    for seg in s.split('.') {
        if segs.len() >= MAX_PATH_SEGMENTS || !is_valid_slot_segment(seg) {
            return None;
        }
        segs.push(seg.to_string());
    }
    Some(SlotPath(segs))
}

/// Parse a canonical `Term::Global` slot symbol (`a.b`, `.`, `^a.b`, `@prior.a.b`, `^@prior.a.b`).
///
/// Validates every segment with `is_valid_slot_segment` and enforces `MAX_PATH_SEGMENTS` on both
/// path segments and `^` escape depth (`R13-S2-03`). Returns `None` for lowering sentinels
/// (`@ctor:...`, `@match:...`, `@with:...`, `@root...`) and malformed/empty-segment paths.
pub fn parse_slot_symbol(name: &str) -> Option<GlobalSlotRef> {
    let depth = name.bytes().take_while(|&b| b == b'^').count();
    if depth > MAX_PATH_SEGMENTS {
        return None;
    }
    let rest = &name[depth..];
    if rest == "@prior" {
        return Some(GlobalSlotRef::Prior {
            depth,
            path: SlotPath(Vec::new()),
        });
    }
    if let Some(p) = rest.strip_prefix("@prior.") {
        let path = parse_validated_dotted_path(p)?;
        return Some(GlobalSlotRef::Prior { depth, path });
    }
    if rest == "." {
        return Some(GlobalSlotRef::Final {
            depth,
            path: SlotPath(Vec::new()),
        });
    }
    if rest.is_empty() || rest.starts_with('@') {
        return None;
    }
    let path = parse_validated_dotted_path(rest)?;
    Some(GlobalSlotRef::Final { depth, path })
}

impl fmt::Display for SlotPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_dotted())
    }
}

/// Error returned when a path matches a `None` (hard-forbid) rule in a `PathMap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForbiddenPath {
    pub path: SlotPath,
    pub matched_prefix: Vec<String>,
}

/// Maximum number of explicit rules in any canonical or composed `PathMap` (`R6-S2-04`).
pub const MAX_PATHMAP_RULES: usize = 2_048;
/// Maximum number of path segments in a `PathMap` rule key/target (`R6-S2-04`).
pub const MAX_PATH_SEGMENTS: usize = 256;

/// Maximum work units permitted in a single standalone `PathMap::try_compose` (`R13-S2-02`).
pub const MAX_SINGLE_COMPOSE_WORK: usize = 65_536;

/// Canonical greedy longest-prefix rewrite table: `Prefix -> Option<Prefix>`.
///
/// - Unmatched keys fall back to the implicit identity rule `[] -> Some([])`.
/// - Keys without a trailing `""` are **directory prefixes** matching both the slot
///   itself (`foo` = `["foo", ""]`) and any sub-attributes (`foo.doc.*`).
/// - Keys with a single trailing `""` are **leaf-exact rules** matching only that
///   concrete slot definition (`["foo", ""]`).
/// - Well-formedness invariant: `""` may appear only as the final element, and
///   a rule's LHS ends in `""` iff its `Some(rhs)` ends in `""`.
/// - `None` on the RHS shunts the matching prefix into an invalid space (hard error
///   to define or reference).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PathMap {
    /// Canonical pruned rule table (`[] -> Some([])` omitted as implicit default).
    pub rules: BTreeMap<Vec<String>, Option<Vec<String>>>,
}

impl PathMap {
    pub fn identity() -> Self {
        Self::default()
    }

    /// Mount an entire namespace under `prefix`: `{ [] -> Some(prefix) }`.
    pub fn mount(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let p: Vec<String> = prefix.into_iter().map(Into::into).collect();
        Self::identity().with_prefix_rule(Vec::<String>::new(), Some(p))
    }

    /// Strip a leading prefix (unmount): `{ prefix -> Some([]) }`.
    pub fn strip_prefix(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let p: Vec<String> = prefix.into_iter().map(Into::into).collect();
        Self::identity().with_prefix_rule(p, Some(Vec::<String>::new()))
    }

    /// Directory-style subtree remaps (`foo` moves both `foo` and `foo.doc.*`).
    pub fn remap(entries: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        let mut pm = Self::identity();
        for (from, to) in entries {
            pm = pm.with_prefix_rule(from.0, Some(to.0));
        }
        pm
    }

    /// Leaf-exact slot remaps (`foo` moves ONLY `["foo", ""]`, leaving `foo.doc.*` untouched).
    pub fn remap_leaf(entries: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        let mut pm = Self::identity();
        for (from, to) in entries {
            pm = pm.with_leaf_rule(&from, Some(&to));
        }
        pm
    }

    /// Build from raw rules, validating the terminal-`""` well-formedness invariant,
    /// forbidding invalid/reserved segments (`R4-S2-02`, `R5-S2-02`), and pruning.
    pub fn from_rules(
        rules: BTreeMap<Vec<String>, Option<Vec<String>>>,
    ) -> Result<Self, &'static str> {
        if rules.len() > MAX_PATHMAP_RULES {
            return Err("PathMap exceeds maximum rule limit");
        }
        for (lhs, rhs) in &rules {
            if lhs.len() > MAX_PATH_SEGMENTS {
                return Err("PathMap LHS exceeds maximum segment depth");
            }
            if !is_valid_key(lhs) {
                return Err("PathMap LHS may contain empty segment only as terminal leaf marker");
            }
            if has_reserved_segment(lhs) {
                return Err("PathMap LHS contains invalid or reserved segment");
            }
            if let Some(target) = rhs {
                if target.len() > MAX_PATH_SEGMENTS {
                    return Err("PathMap RHS exceeds maximum segment depth");
                }
                if !is_valid_key(target) {
                    return Err(
                        "PathMap RHS may contain empty segment only as terminal leaf marker",
                    );
                }
                if has_reserved_segment(target) {
                    return Err("PathMap RHS contains invalid or reserved segment");
                }
                if is_leaf_key(lhs) != is_leaf_key(target) {
                    return Err(
                        "PathMap rule must map directory-prefix to directory-prefix or leaf-exact to leaf-exact",
                    );
                }
            }
        }
        Ok(prune_rules(rules))
    }

    /// Add/update a directory-prefix rule (`lhs -> rhs`), returning the canonical pruned `PathMap`.
    pub fn with_prefix_rule(
        mut self,
        lhs: impl IntoIterator<Item = impl Into<String>>,
        rhs: Option<impl IntoIterator<Item = impl Into<String>>>,
    ) -> Self {
        let l: Vec<String> = lhs.into_iter().map(Into::into).collect();
        debug_assert!(is_valid_key(&l) && !is_leaf_key(&l) && !has_reserved_segment(&l));
        let r = rhs.map(|it| {
            let v: Vec<String> = it.into_iter().map(Into::into).collect();
            debug_assert!(is_valid_key(&v) && !is_leaf_key(&v) && !has_reserved_segment(&v));
            v
        });
        self.rules.insert(l, r);
        prune_rules(self.rules)
    }

    /// Add/update a leaf-exact rule (`lhs + [""] -> rhs + [""]` or `None`).
    pub fn with_leaf_rule(mut self, lhs: &SlotPath, rhs: Option<&SlotPath>) -> Self {
        let l = lhs.to_leaf_key();
        let r = rhs.map(SlotPath::to_leaf_key);
        debug_assert!(!has_reserved_segment(&l));
        if let Some(rv) = &r {
            debug_assert!(!has_reserved_segment(rv));
        }
        self.rules.insert(l, r);
        prune_rules(self.rules)
    }

    /// Hard-forbid a directory prefix (`prefix -> None`).
    pub fn forbid_prefix(self, prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.with_prefix_rule(prefix, Option::<Vec<String>>::None)
    }

    /// Hard-forbid an exact concrete leaf slot (`slot + [""] -> None`).
    pub fn forbid_leaf(self, slot: &SlotPath) -> Self {
        self.with_leaf_rule(slot, None)
    }

    pub fn is_identity(&self) -> bool {
        self.rules.is_empty()
    }

    /// Apply this `PathMap` to a directory prefix (e.g. a sub-object `extend` prefix).
    pub fn apply_dir_prefix(&self, prefix: &SlotPath) -> Result<SlotPath, ForbiddenPath> {
        match self.apply_key_raw(&prefix.0) {
            Ok(mapped) => Ok(SlotPath(mapped)),
            Err(matched_prefix) => Err(ForbiddenPath {
                path: prefix.clone(),
                matched_prefix,
            }),
        }
    }

    /// Apply this `PathMap` to a concrete leaf slot (`path + [""]`).
    ///
    /// Returns `Err(ForbiddenPath)` if the longest matching rule maps to `None`.
    pub fn apply_leaf(&self, path: &SlotPath) -> Result<SlotPath, ForbiddenPath> {
        let key = path.to_leaf_key();
        match self.apply_key_raw(&key) {
            Ok(mut mapped) => {
                debug_assert!(mapped.last().is_some_and(String::is_empty));
                mapped.pop();
                Ok(SlotPath(mapped))
            }
            Err(matched_prefix) => Err(ForbiddenPath {
                path: path.clone(),
                matched_prefix,
            }),
        }
    }

    /// Check if `path` matches an explicit non-root `None` rule (used to catch undeclared
    /// forbidden global references without blocking ambient kernel builtins under `[] -> None`).
    pub fn explicit_forbid_match(&self, path: &SlotPath) -> Option<Vec<String>> {
        let key = path.to_leaf_key();
        for len in (1..=key.len()).rev() {
            if let Some(rhs) = self.rules.get(&key[..len]) {
                return if rhs.is_none() {
                    Some(key[..len].to_vec())
                } else {
                    None
                };
            }
        }
        None
    }

    /// Returns `true` iff this `PathMap` contains at least one `None` (forbid) rule.
    pub fn has_forbids(&self) -> bool {
        self.rules.values().any(Option::is_none)
    }

    /// Project any descendant `None` (forbid) or virtualization/remap rules strictly under `prefix`
    /// into a canonically pruned relative overlay `PathMap` (`R7-S2-02`, `R8-S2-03`).
    ///
    /// Any descendant rule `prefix + rel -> Some(target)` whose `target != mapped_prefix + rel`
    /// redirects references away from the real slot under `mapped_prefix`, so it projects to
    /// `rel -> None` to block `LateBound` subtree mounts from leaking the real shadowed host slot.
    pub fn restrict_overlay_under(&self, prefix: &SlotPath, mapped_prefix: &SlotPath) -> PathMap {
        let mut rules: BTreeMap<Vec<String>, Option<Vec<String>>> = BTreeMap::new();
        let plen = prefix.0.len();
        let is_restricted_rule = |k: &[String], v: &Option<Vec<String>>| -> bool {
            match v {
                None => true,
                Some(target) => {
                    let rel = &k[plen..];
                    target.len() != mapped_prefix.0.len() + rel.len()
                        || target[..mapped_prefix.0.len()] != mapped_prefix.0[..]
                        || target[mapped_prefix.0.len()..] != rel[..]
                }
            }
        };
        for (k, v) in &self.rules {
            if k.len() > plen && k[..plen] == prefix.0[..] {
                let rel = k[plen..].to_vec();
                if is_restricted_rule(k, v) {
                    rules.insert(rel, None);
                } else if (plen + 1..k.len()).any(|i| {
                    self.rules
                        .get(&k[..i])
                        .is_some_and(|anc_v| is_restricted_rule(&k[..i], anc_v))
                }) {
                    rules.insert(rel.clone(), Some(rel));
                }
            }
        }
        prune_rules(rules)
    }

    /// Shorthand for `restrict_overlay_under(prefix, prefix)` returning a canonically pruned overlay.
    pub fn forbid_overlay_under(&self, prefix: &SlotPath) -> PathMap {
        self.restrict_overlay_under(prefix, prefix)
    }

    fn apply_key_raw(&self, key: &[String]) -> Result<Vec<String>, Vec<String>> {
        for len in (0..=key.len()).rev() {
            let prefix = &key[..len];
            if let Some(rhs) = self.rules.get(prefix) {
                return match rhs {
                    None => Err(prefix.to_vec()),
                    Some(target) => {
                        let rem = &key[len..];
                        let mut out = Vec::with_capacity(target.len() + rem.len());
                        out.extend(target.iter().cloned());
                        out.extend(rem.iter().cloned());
                        Ok(out)
                    }
                };
            }
        }
        // Implicit default `[] -> Some([])`.
        Ok(key.to_vec())
    }

    fn clone_work_cost(&self) -> usize {
        self.rules
            .iter()
            .map(|(k, v)| k.len() + v.as_ref().map_or(0, Vec::len) + 1)
            .sum::<usize>()
            .max(1)
    }

    /// Exact associative composition with bounded rule/depth AND cumulative work limits (`R6-S2-04`, `R13-S2-02`, `R14-S2-03`).
    pub fn try_compose_metered(
        &self,
        inner: &PathMap,
        work_budget: &mut usize,
    ) -> Result<PathMap, &'static str> {
        let mut charge = |cost: usize| -> Result<(), &'static str> {
            let c = cost.max(1);
            if c > *work_budget {
                return Err("PathMap composition exceeded cumulative work limit");
            }
            *work_budget -= c;
            Ok(())
        };

        if self.is_identity() {
            charge(inner.clone_work_cost())?;
            return Ok(inner.clone());
        }
        if inner.is_identity() {
            charge(self.clone_work_cost())?;
            return Ok(self.clone());
        }

        // Materialize implicit `[] -> Some([])` in effective copies.
        charge(
            self.clone_work_cost()
                .saturating_add(inner.clone_work_cost())
                .saturating_add(2),
        )?;
        let mut inner_eff = inner.rules.clone();
        inner_eff
            .entry(Vec::new())
            .or_insert_with(|| Some(Vec::new()));
        let mut outer_eff = self.rules.clone();
        outer_eff
            .entry(Vec::new())
            .or_insert_with(|| Some(Vec::new()));

        let mut result: BTreeMap<Vec<String>, Option<Vec<String>>> = BTreeMap::new();

        for (p1, rhs1) in &inner_eff {
            charge(p1.len() + 1)?;
            let Some(q1) = rhs1 else {
                result.insert(p1.clone(), None);
                if result.len() > MAX_PATHMAP_RULES {
                    return Err("PathMap composition exceeded rule limit");
                }
                continue;
            };

            // Base mapping of `p1` itself through `outer`.
            charge(q1.len() + 1)?;
            let base_img = self.apply_key_raw(q1).ok();
            if base_img
                .as_ref()
                .is_some_and(|v| v.len() > MAX_PATH_SEGMENTS)
            {
                return Err("PathMap composition exceeded segment depth limit");
            }
            result.insert(p1.clone(), base_img);
            if result.len() > MAX_PATHMAP_RULES {
                return Err("PathMap composition exceeded rule limit");
            }

            // Leaf-exact rules own only `p1` itself; no strictly longer extensions exist.
            if is_leaf_key(p1) {
                continue;
            }

            // Prefix-range scan: all keys `p2` starting with `q1` are contiguous in `BTreeMap`
            // starting at `q1`, dropping disjoint composition from `O(R^2)` to `O(R log R)` (`R13-S2-02`)!
            for (p2, rhs2) in outer_eff.range(q1.clone()..) {
                if !p2.starts_with(q1) {
                    break;
                }
                if p2.len() == q1.len() {
                    continue;
                }
                let suffix = &p2[q1.len()..];
                charge(p1.len() + suffix.len() + 1)?;
                if p1.len() + suffix.len() > MAX_PATH_SEGMENTS {
                    return Err("PathMap composition exceeded segment depth limit");
                }
                let mut cand = Vec::with_capacity(p1.len() + suffix.len());
                cand.extend(p1.iter().cloned());
                cand.extend(suffix.iter().cloned());

                // Skip if a strictly longer rule in `inner_eff` shadows `cand` (it owns that region!).
                let shadowed =
                    (p1.len() + 1..=cand.len()).any(|len| inner_eff.contains_key(&cand[..len]));
                if !shadowed {
                    result.insert(cand, rhs2.clone());
                    if result.len() > MAX_PATHMAP_RULES {
                        return Err("PathMap composition exceeded rule limit");
                    }
                }
            }
        }

        Ok(prune_rules(result))
    }

    /// Exact associative composition with bounded rule/depth/work limits (`R6-S2-04`, `R13-S2-02`).
    pub fn try_compose(&self, inner: &PathMap) -> Result<PathMap, &'static str> {
        let mut budget = MAX_SINGLE_COMPOSE_WORK;
        self.try_compose_metered(inner, &mut budget)
    }

    /// Exact associative composition:
    /// `outer.compose(inner).apply_leaf(p) == inner.apply_leaf(p).and_then(|q| outer.apply_leaf(&q))`
    /// for every concrete `SlotPath` `p`, returning a canonical pruned `PathMap`.
    pub fn compose(&self, inner: &PathMap) -> PathMap {
        self.try_compose(inner).expect(
            "PathMap::compose exceeded resource limit; use try_compose for untrusted inputs",
        )
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_usize(self.rules.len());
        for (lhs, rhs) in &self.rules {
            h.write_path(lhs);
            match rhs {
                None => {
                    h.write_u8(0);
                }
                Some(target) => {
                    h.write_u8(1).write_path(target);
                }
            }
        }
    }
}

fn is_leaf_key(key: &[String]) -> bool {
    key.last().is_some_and(String::is_empty)
}

fn is_valid_key(key: &[String]) -> bool {
    if key.is_empty() {
        return true;
    }
    key[..key.len() - 1].iter().all(|s| !s.is_empty())
}

/// Validates a single non-empty `SlotPath` segment so `to_dotted()` <-> `from_dotted()`
/// and wire <-> S-expression round-trips stay a strict bijection with zero syntax injection (`R5-S2-02`, `R6-S2-06`).
pub fn is_valid_slot_segment(seg: &str) -> bool {
    let Some(&first) = seg.as_bytes().first() else {
        return false;
    };
    if matches!(
        first,
        b'@' | b'_' | b'$' | b'!' | b'~' | b'&' | b'#' | b'-' | b'+' | b'0'..=b'9'
    ) {
        return false;
    }
    !seg.bytes().any(|b| {
        matches!(
            b,
            b'.' | b'^' | b':' | b'|' | b'#' | b'(' | b')' | b'"' | b';' | b'\\'
        ) || b.is_ascii_whitespace()
            || b < 0x20
            || b == 0x7f
    }) && !seg.chars().any(char::is_whitespace)
}

pub(crate) fn has_reserved_segment(key: &[String]) -> bool {
    key.iter()
        .enumerate()
        .any(|(i, s)| !(s.is_empty() && i + 1 == key.len()) && !is_valid_slot_segment(s))
}

/// Prune redundant rules (shortest-to-longest) so equivalent `PathMap`s hash identically!
fn prune_rules(rules: BTreeMap<Vec<String>, Option<Vec<String>>>) -> PathMap {
    let mut ordered: Vec<(Vec<String>, Option<Vec<String>>)> = rules.into_iter().collect();
    ordered.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));

    let mut pruned = PathMap::identity();
    for (lhs, rhs) in ordered {
        if lhs.is_empty() && rhs.as_deref() == Some(&[][..]) {
            continue;
        }
        // Compute what strictly shorter already-kept rules would map `lhs` to.
        let inherited = pruned.apply_key_raw(&lhs).ok();
        if rhs != inherited {
            pruned.rules.insert(lhs, rhs);
        }
    }
    pruned
}

/// Inheritance-edge namespace mapping supporting both the common unified case
/// (`defs == refs`) and split `(defs, refs)` mappings (`glas`-style non-cyclic wrapping
/// and asymmetric read/write namespace firewalls).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeMap {
    /// Common shorthand: same `PathMap` governs both definitions (`@base`, clauses)
    /// and references (`self`, `ReadDep`, `LateBound`).
    Unified(PathMap),
    /// Asymmetric mapping: `defs` maps clause targets & `@base`, while `refs` maps
    /// `self` references, `ReadDep`s, and `LateBound` parent lookups.
    Split { defs: PathMap, refs: PathMap },
}

impl Default for EdgeMap {
    fn default() -> Self {
        EdgeMap::Unified(PathMap::identity())
    }
}

impl EdgeMap {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn unified(pm: PathMap) -> Self {
        EdgeMap::Unified(pm)
    }

    /// Construct a split edge map, automatically canonicalizing to `Unified` when `defs == refs`
    /// so C3 diamond identity deduplicates cleanly.
    pub fn split(defs: PathMap, refs: PathMap) -> Self {
        if defs == refs {
            EdgeMap::Unified(defs)
        } else {
            EdgeMap::Split { defs, refs }
        }
    }

    pub fn mount(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        EdgeMap::Unified(PathMap::mount(prefix))
    }

    pub fn remap(entries: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        EdgeMap::Unified(PathMap::remap(entries))
    }

    pub fn defs(&self) -> &PathMap {
        match self {
            EdgeMap::Unified(pm) => pm,
            EdgeMap::Split { defs, .. } => defs,
        }
    }

    pub fn refs(&self) -> &PathMap {
        match self {
            EdgeMap::Unified(pm) => pm,
            EdgeMap::Split { refs, .. } => refs,
        }
    }

    pub fn is_identity(&self) -> bool {
        match self {
            EdgeMap::Unified(pm) => pm.is_identity(),
            EdgeMap::Split { defs, refs } => defs.is_identity() && refs.is_identity(),
        }
    }

    /// Total rewrite rules across `defs` and `refs` (used for C3 and ancestor closure budgets).
    pub fn rule_count(&self) -> usize {
        self.defs().rules.len() + self.refs().rules.len()
    }

    /// Exact pairwise associative composition with bounded limits & shared work budget (`R13-S2-02`).
    pub fn try_compose_metered(
        &self,
        inner: &EdgeMap,
        work_budget: &mut usize,
    ) -> Result<EdgeMap, &'static str> {
        match (self, inner) {
            (EdgeMap::Unified(outer), EdgeMap::Unified(inn)) => Ok(EdgeMap::Unified(
                outer.try_compose_metered(inn, work_budget)?,
            )),
            _ => Ok(EdgeMap::split(
                self.defs().try_compose_metered(inner.defs(), work_budget)?,
                self.refs().try_compose_metered(inner.refs(), work_budget)?,
            )),
        }
    }

    /// Exact pairwise associative composition with bounded limits (`R6-S2-04`, `R13-S2-02`).
    pub fn try_compose(&self, inner: &EdgeMap) -> Result<EdgeMap, &'static str> {
        let mut budget = MAX_SINGLE_COMPOSE_WORK * 2;
        self.try_compose_metered(inner, &mut budget)
    }

    /// Exact pairwise associative composition: `(d2, r2) ∘ (d1, r1) = (d2 ∘ d1, r2 ∘ r1)`.
    pub fn compose(&self, inner: &EdgeMap) -> EdgeMap {
        self.try_compose(inner).expect(
            "EdgeMap::compose exceeded resource limit; use try_compose for untrusted inputs",
        )
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        match self {
            EdgeMap::Unified(pm) => {
                h.write_u8(0);
                pm.encode(h);
            }
            EdgeMap::Split { defs, refs } => {
                h.write_u8(1);
                defs.encode(h);
                refs.encode(h);
            }
        }
    }
}
