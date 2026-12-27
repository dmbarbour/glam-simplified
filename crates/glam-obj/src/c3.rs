//! Content-addressed C3 linearization over `(SpecHash, PathMap)` nodes.
//!
//! Uses exact cryptographic `SpecHash` identity for diamond deduplication and
//! tracks composed `PathMap`s along inheritance edges so mounted/remapped lineages
//! stay isolated while matching `(SpecHash, PathMap)` pairs merge cleanly.

use std::collections::{HashMap, HashSet, VecDeque};

use glam_hash::SpecHash;

use crate::ObjError;
use crate::path::PathMap;
use crate::spec::{ParentEdge, SpecStore};

/// One node in a linearized inheritance chain: an immutable spec together with
/// the composed `PathMap` mapping its local slot paths into the target namespace.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MappedSpec {
    pub spec: SpecHash,
    pub path_map: PathMap,
}

impl MappedSpec {
    pub fn root(spec: SpecHash) -> Self {
        Self {
            spec,
            path_map: PathMap::identity(),
        }
    }
}

/// Linearize `root` (with `PathMap::identity()`) via C3 using static parent edges.
///
/// Any `LateBound` edges present on `root` must have been resolved into concrete
/// `Static` edges first (see `resolve::resolve_object`).
pub fn linearize(store: &SpecStore, root: SpecHash) -> Result<Vec<MappedSpec>, ObjError> {
    let mut memo: HashMap<MappedSpec, Vec<MappedSpec>> = HashMap::new();
    let mut visiting: HashSet<MappedSpec> = HashSet::new();
    linearize_node(store, MappedSpec::root(root), &mut memo, &mut visiting)
}

fn linearize_node(
    store: &SpecStore,
    node: MappedSpec,
    memo: &mut HashMap<MappedSpec, Vec<MappedSpec>>,
    visiting: &mut HashSet<MappedSpec>,
) -> Result<Vec<MappedSpec>, ObjError> {
    if let Some(cached) = memo.get(&node) {
        return Ok(cached.clone());
    }
    if !visiting.insert(node.clone()) {
        return Err(ObjError::InheritanceCycle(node.spec));
    }

    let spec_node = store
        .get(&node.spec)
        .ok_or(ObjError::UnknownSpec(node.spec))?;

    let mut direct_parents = Vec::with_capacity(spec_node.parents.len());
    for edge in &spec_node.parents {
        match edge {
            ParentEdge::Static { spec, path_map } => {
                direct_parents.push(MappedSpec {
                    spec: *spec,
                    path_map: node.path_map.compose(path_map),
                });
            }
            ParentEdge::LateBound { target_slot, .. } => {
                visiting.remove(&node);
                return Err(ObjError::UnresolvedLateBoundParent(target_slot.clone()));
            }
        }
    }

    let mro = if direct_parents.is_empty() {
        vec![node.clone()]
    } else {
        let mut seqs: Vec<VecDeque<MappedSpec>> = Vec::with_capacity(direct_parents.len() + 1);
        for parent in &direct_parents {
            let pmro = linearize_node(store, parent.clone(), memo, visiting)?;
            seqs.push(VecDeque::from(pmro));
        }
        seqs.push(VecDeque::from(direct_parents));

        let merged = c3_merge(seqs, node.spec)?;
        let mut full = Vec::with_capacity(1 + merged.len());
        full.push(node.clone());
        full.extend(merged);
        full
    };

    visiting.remove(&node);
    memo.insert(node, mro.clone());
    Ok(mro)
}

/// Standard C3 merge using `O(1)` tail-occurrence reference counts so total
/// complexity stays linear in total sequence length rather than `O(N^2)`.
fn c3_merge(
    mut seqs: Vec<VecDeque<MappedSpec>>,
    subject: SpecHash,
) -> Result<Vec<MappedSpec>, ObjError> {
    seqs.retain(|q| !q.is_empty());

    // Maintain exact count of how many times each `MappedSpec` appears in any tail (index >= 1).
    let mut tail_counts: HashMap<MappedSpec, usize> = HashMap::new();
    for q in &seqs {
        for item in q.iter().skip(1) {
            *tail_counts.entry(item.clone()).or_insert(0) += 1;
        }
    }

    let mut out = Vec::new();
    while !seqs.is_empty() {
        // Pick first head whose tail count is 0.
        let chosen = seqs
            .iter()
            .filter_map(|q| q.front())
            .find(|head| tail_counts.get(*head).copied().unwrap_or(0) == 0)
            .cloned()
            .ok_or(ObjError::InconsistentMro(subject))?;

        out.push(chosen.clone());

        // Remove `chosen` from the front of every sequence containing it as head,
        // updating tail_counts when the next element moves from tail (index 1) to head (index 0).
        for q in &mut seqs {
            if q.front() == Some(&chosen) {
                q.pop_front();
                if let Some(new_head) = q.front()
                    && let Some(cnt) = tail_counts.get_mut(new_head)
                {
                    *cnt -= 1;
                }
            }
        }
        seqs.retain(|q| !q.is_empty());
    }
    Ok(out)
}
