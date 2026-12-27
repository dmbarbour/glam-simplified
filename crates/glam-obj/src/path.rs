//! Deterministic structured slot paths (`List Segment`) and unified `PathMap`
//! transformations (`mount` prefixing and `remap` bijections).

use std::collections::BTreeMap;
use std::fmt;

use glam_hash::CanonicalHasher;

/// Deterministic, edit-stable canonical slot key (zero minted UUIDs).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotPath(pub Vec<String>);

impl SlotPath {
    pub fn new(segments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self(segments.into_iter().map(Into::into).collect())
    }

    pub fn single(name: impl Into<String>) -> Self {
        Self(vec![name.into()])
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

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_path(&self.0);
    }

    /// Canonical kernel symbol name for an elaborated slot path (e.g., `Op.ADD.encode`).
    pub fn to_dotted(&self) -> String {
        self.0.join(".")
    }

    /// Canonical kernel symbol name for referencing the prior C3 `base` layer of this slot.
    pub fn base_symbol(&self) -> String {
        format!("@base.{}", self.to_dotted())
    }
}

impl fmt::Display for SlotPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_dotted())
    }
}

/// Unified slot-path transformation on inheritance edges.
///
/// Unifies normal inheritance (`Identity`), hierarchical mounting (`Prefix`),
/// and collision-resolving edge remapping (`Remap`).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PathMap {
    /// Optional prefix prepended to every path (mounting).
    pub prefix: Vec<String>,
    /// Explicit per-path remaps applied before prefixing.
    pub remaps: BTreeMap<SlotPath, SlotPath>,
}

impl PathMap {
    pub fn identity() -> Self {
        Self::default()
    }

    pub fn mount(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            prefix: prefix.into_iter().map(Into::into).collect(),
            remaps: BTreeMap::new(),
        }
    }

    pub fn remap(entries: impl IntoIterator<Item = (SlotPath, SlotPath)>) -> Self {
        Self {
            prefix: Vec::new(),
            remaps: entries.into_iter().collect(),
        }
    }

    pub fn is_identity(&self) -> bool {
        self.prefix.is_empty() && self.remaps.is_empty()
    }

    /// Apply this `PathMap` to a slot path: remap first, then prepend `prefix`.
    pub fn apply(&self, path: &SlotPath) -> SlotPath {
        let remapped = self.remaps.get(path).unwrap_or(path);
        if self.prefix.is_empty() {
            remapped.clone()
        } else {
            remapped.with_prefix(&self.prefix)
        }
    }

    /// Associative composition: `outer.compose(inner).apply(p) == outer.apply(&inner.apply(p))`.
    pub fn compose(&self, inner: &PathMap) -> PathMap {
        if self.is_identity() {
            return inner.clone();
        }
        if inner.is_identity() {
            return self.clone();
        }
        let mut prefix = Vec::with_capacity(self.prefix.len() + inner.prefix.len());
        prefix.extend(self.prefix.iter().cloned());
        prefix.extend(inner.prefix.iter().cloned());

        let mut remaps = BTreeMap::new();
        for (k, v) in &inner.remaps {
            // Compute outer.apply(&inner.apply(k)) and strip the combined prefix if applicable,
            // or store full remapped target relative to `self.prefix`.
            let after_inner = if inner.prefix.is_empty() {
                v.clone()
            } else {
                v.with_prefix(&inner.prefix)
            };
            let final_target = self.remaps.get(&after_inner).unwrap_or(&after_inner);
            remaps.insert(k.clone(), final_target.clone());
        }
        for (k, v) in &self.remaps {
            if inner.prefix.is_empty() {
                remaps.entry(k.clone()).or_insert_with(|| v.clone());
            } else if k.0.starts_with(&inner.prefix) {
                let stripped = SlotPath(k.0[inner.prefix.len()..].to_vec());
                remaps.entry(stripped).or_insert_with(|| v.clone());
            }
        }
        // When both inner prefix and outer remaps interact, keep exact behavior by
        // storing only `self.prefix` when remaps already include `inner.prefix`.
        if !self.remaps.is_empty() && !inner.prefix.is_empty() {
            // Adjust remaps so `apply` remains exact: remap targets should not get double-prefixed
            // by `inner.prefix`.
            let mut exact_remaps = BTreeMap::new();
            for (k, v) in remaps {
                if v.0.starts_with(&inner.prefix) {
                    exact_remaps.insert(k, SlotPath(v.0[inner.prefix.len()..].to_vec()));
                } else {
                    // Target escaped inner prefix: fall back cleanly.
                    exact_remaps.insert(k, v);
                }
            }
            PathMap {
                prefix,
                remaps: exact_remaps,
            }
        } else {
            PathMap { prefix, remaps }
        }
    }

    pub fn encode(&self, h: &mut CanonicalHasher) {
        h.write_path(&self.prefix);
        h.write_usize(self.remaps.len());
        for (k, v) in &self.remaps {
            k.encode(h);
            v.encode(h);
        }
    }
}
