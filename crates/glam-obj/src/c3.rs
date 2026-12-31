//! Content-addressed C3 linearization over `(SpecHash, EdgeMap)` nodes.
//!
//! Uses exact cryptographic `SpecHash` identity for diamond deduplication and
//! tracks composed `EdgeMap`s (`(d2 ∘ d1, r2 ∘ r1)`) along inheritance edges so
//! mounted/remapped/split lineages stay isolated while matching `(SpecHash, EdgeMap)`
//! pairs merge cleanly.

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use glam_hash::SpecHash;

use crate::ObjError;
use crate::path::EdgeMap;
use crate::spec::{ParentEdge, SpecStore};

/// Persistent linked MRO node over interned `u32` `MappedSpec` IDs enabling strict `O(1)`
/// time & space single-parent inheritance chains without quadratic `Vec` or `EdgeMap` cloning (`R9-S2-04`, `R11-S2-04`).
struct MroCons {
    head: u32,
    tail: Option<Rc<MroCons>>,
    len: usize,
}

impl MroCons {
    fn to_id_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len);
        let mut cur = Some(self);
        while let Some(node) = cur {
            out.push(node.head);
            cur = node.tail.as_deref();
        }
        out
    }

    fn from_head_and_slice(head: u32, rest: Vec<u32>) -> Rc<Self> {
        let mut tail: Option<Rc<Self>> = None;
        let mut len = 0usize;
        for item in rest.into_iter().rev() {
            len += 1;
            tail = Some(Rc::new(Self {
                head: item,
                tail,
                len,
            }));
        }
        Rc::new(Self {
            head,
            tail,
            len: len + 1,
        })
    }
}

impl Drop for MroCons {
    fn drop(&mut self) {
        let mut cur = self.tail.take();
        while let Some(rc) = cur {
            if let Ok(mut inner) = Rc::try_unwrap(rc) {
                cur = inner.tail.take();
            } else {
                break;
            }
        }
    }
}

/// One node in a linearized inheritance chain: an immutable spec together with
/// the composed `EdgeMap` mapping its local slot definitions and references into
/// the target namespace.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MappedSpec {
    pub spec: SpecHash,
    pub edge_map: EdgeMap,
}

impl MappedSpec {
    pub fn root(spec: SpecHash) -> Self {
        Self {
            spec,
            edge_map: EdgeMap::identity(),
        }
    }
}

/// Maximum distinct `MappedSpec` nodes / recursive visits allowed during one C3 linearization (`R6-S2-04`).
pub const MAX_C3_NODES: usize = 8_192;
/// Maximum MRO length allowed for any single linearized node (`R6-S2-04`).
pub const MAX_C3_MRO_LEN: usize = 4_096;
/// Maximum cumulative `PathMap` rules across all distinct `MappedSpec`s in one C3 linearization (`R11-S2-04`).
pub const MAX_C3_TOTAL_RULES: usize = 262_144;
/// Maximum cumulative `c3_merge` sequence cells across one C3 linearization (`R11-S2-04`).
pub const MAX_C3_MERGE_CELLS: usize = 262_144;
/// Maximum cumulative `PathMap::try_compose_metered` work units per C3 linearization (`R13-S2-02`).
pub const MAX_C3_COMPOSE_WORK: usize = 524_288;

/// Linearize `root` (with `EdgeMap::identity()`) via iterative C3 using static parent edges
/// (`O(1)` Rust call stack even for `MAX_C3_MRO_LEN = 4_096` linear parent chains, `R8-S2-04`)
/// and interned `u32` IDs eliminating multiplicative `EdgeMap` deep cloning (`R11-S2-04`).
///
/// Any `LateBound` edges present on `root` must have been resolved into concrete
/// `Static` edges first (see `resolve::resolve_object`).
pub fn linearize(store: &SpecStore, root: SpecHash) -> Result<Vec<MappedSpec>, ObjError> {
    enum Frame {
        Enter(u32),
        Exit {
            node_id: u32,
            direct_parents: Vec<u32>,
        },
    }

    let mut intern: Vec<MappedSpec> = Vec::new();
    let mut intern_map: HashMap<MappedSpec, u32> = HashMap::new();
    let mut total_rules: usize = 0;

    fn intern_ms(
        intern: &mut Vec<MappedSpec>,
        intern_map: &mut HashMap<MappedSpec, u32>,
        total_rules: &mut usize,
        ms: MappedSpec,
    ) -> Result<u32, ObjError> {
        if let Some(&id) = intern_map.get(&ms) {
            return Ok(id);
        }
        if intern.len() >= MAX_C3_NODES {
            return Err(ObjError::ResourceLimitExceeded(format!(
                "C3 linearization exceeded maximum node limit ({MAX_C3_NODES})"
            )));
        }
        let edge_rules = ms.edge_map.rule_count();
        *total_rules = total_rules.saturating_add(edge_rules);
        if *total_rules > MAX_C3_TOTAL_RULES {
            return Err(ObjError::ResourceLimitExceeded(format!(
                "C3 linearization exceeded cumulative PathMap rule limit ({MAX_C3_TOTAL_RULES})"
            )));
        }
        let id = intern.len() as u32;
        intern_map.insert(ms.clone(), id);
        intern.push(ms);
        Ok(id)
    }

    let root_id = intern_ms(
        &mut intern,
        &mut intern_map,
        &mut total_rules,
        MappedSpec::root(root),
    )?;
    let mut memo: HashMap<u32, Rc<MroCons>> = HashMap::new();
    let mut visiting: HashSet<SpecHash> = HashSet::new();
    let mut visited_budget: usize = 0;
    let mut merge_cells_budget: usize = 0;
    let mut compose_work_budget: usize = MAX_C3_COMPOSE_WORK;
    let mut stack: Vec<Frame> = vec![Frame::Enter(root_id)];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(node_id) => {
                if memo.contains_key(&node_id) {
                    continue;
                }
                visited_budget += 1;
                if visited_budget > MAX_C3_NODES || memo.len() >= MAX_C3_NODES {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "C3 linearization exceeded maximum node limit ({MAX_C3_NODES})"
                    )));
                }
                let node_spec = intern[node_id as usize].spec.clone();
                if !visiting.insert(node_spec.clone()) {
                    return Err(ObjError::InheritanceCycle(node_spec));
                }
                let spec_node = store
                    .get(&node_spec)
                    .ok_or_else(|| ObjError::UnknownSpec(node_spec.clone()))?;

                let mut direct_parents = Vec::with_capacity(spec_node.parents.len());
                let mut seen_direct = HashSet::with_capacity(spec_node.parents.len());
                for edge in &spec_node.parents {
                    match edge {
                        ParentEdge::Static { spec, edge_map } => {
                            let composed_em = intern[node_id as usize]
                                .edge_map
                                .try_compose_metered(edge_map, &mut compose_work_budget)
                                .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                            let ms = MappedSpec {
                                spec: spec.clone(),
                                edge_map: composed_em,
                            };
                            let pid =
                                intern_ms(&mut intern, &mut intern_map, &mut total_rules, ms)?;
                            if seen_direct.insert(pid) {
                                direct_parents.push(pid);
                            }
                        }
                        ParentEdge::LateBound {
                            depth, target_slot, ..
                        } => {
                            if *depth > 0 {
                                return Err(ObjError::ExcessParentDepth {
                                    prefix: crate::path::SlotPath(Vec::new()),
                                    depth: *depth,
                                    target: target_slot.clone(),
                                });
                            }
                            return Err(ObjError::UnresolvedLateBoundParent(target_slot.clone()));
                        }
                    }
                }

                if direct_parents.is_empty() {
                    visiting.remove(&node_spec);
                    memo.insert(
                        node_id,
                        Rc::new(MroCons {
                            head: node_id,
                            tail: None,
                            len: 1,
                        }),
                    );
                } else {
                    let parents_to_push = direct_parents.clone();
                    stack.push(Frame::Exit {
                        node_id,
                        direct_parents,
                    });
                    for pid in parents_to_push.into_iter().rev() {
                        if !memo.contains_key(&pid) {
                            stack.push(Frame::Enter(pid));
                        }
                    }
                }
            }
            Frame::Exit {
                node_id,
                direct_parents,
            } => {
                let node_spec = intern[node_id as usize].spec.clone();
                visiting.remove(&node_spec);
                if direct_parents.len() == 1 {
                    let pmro = Rc::clone(
                        memo.get(&direct_parents[0])
                            .expect("child parent MRO populated before Exit"),
                    );
                    let new_len = 1 + pmro.len;
                    if new_len > MAX_C3_MRO_LEN {
                        return Err(ObjError::ResourceLimitExceeded(format!(
                            "C3 MRO exceeded maximum length ({MAX_C3_MRO_LEN})"
                        )));
                    }
                    memo.insert(
                        node_id,
                        Rc::new(MroCons {
                            head: node_id,
                            tail: Some(pmro),
                            len: new_len,
                        }),
                    );
                    continue;
                }
                let mut cells_here = direct_parents.len();
                for &pid in &direct_parents {
                    cells_here = cells_here.saturating_add(
                        memo.get(&pid)
                            .expect("child parent MRO populated before Exit")
                            .len,
                    );
                }
                merge_cells_budget = merge_cells_budget.saturating_add(cells_here);
                if merge_cells_budget > MAX_C3_MERGE_CELLS {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "C3 linearization exceeded merge work limit ({MAX_C3_MERGE_CELLS})"
                    )));
                }
                let mut seqs: Vec<VecDeque<u32>> = Vec::with_capacity(direct_parents.len() + 1);
                for &pid in &direct_parents {
                    let pmro = memo
                        .get(&pid)
                        .expect("child parent MRO populated before Exit")
                        .to_id_vec();
                    seqs.push(VecDeque::from(pmro));
                }
                seqs.push(VecDeque::from(direct_parents));

                let merged = c3_merge(seqs, node_spec)?;
                if 1 + merged.len() > MAX_C3_MRO_LEN {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "C3 MRO exceeded maximum length ({MAX_C3_MRO_LEN})"
                    )));
                }
                let full = MroCons::from_head_and_slice(node_id, merged);
                memo.insert(node_id, full);
            }
        }
    }

    let ids = memo
        .remove(&root_id)
        .map_or_else(|| vec![root_id], |m| m.to_id_vec());
    Ok(ids
        .into_iter()
        .map(|id| intern[id as usize].clone())
        .collect())
}

/// Standard C3 merge over interned `u32` IDs using `O(1)` tail-occurrence reference counts
/// so total complexity stays linear in total sequence length with ZERO `EdgeMap` cloning (`R11-S2-04`).
fn c3_merge(mut seqs: Vec<VecDeque<u32>>, subject: SpecHash) -> Result<Vec<u32>, ObjError> {
    seqs.retain(|q| !q.is_empty());

    let mut tail_counts: HashMap<u32, usize> = HashMap::new();
    for q in &seqs {
        for &item in q.iter().skip(1) {
            *tail_counts.entry(item).or_insert(0) += 1;
        }
    }

    let mut out = Vec::new();
    while !seqs.is_empty() {
        let chosen = seqs
            .iter()
            .filter_map(|q| q.front().copied())
            .find(|head| tail_counts.get(head).copied().unwrap_or(0) == 0)
            .ok_or_else(|| ObjError::InconsistentMro(subject.clone()))?;

        out.push(chosen);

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
