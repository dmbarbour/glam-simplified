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

/// Persistent linked MRO node enabling strict `O(1)` time & space single-parent inheritance
/// chains without quadratic `Vec` cloning (`R9-S2-04`).
struct MroCons {
    head: MappedSpec,
    tail: Option<Rc<MroCons>>,
    len: usize,
}

impl MroCons {
    fn to_vec(&self) -> Vec<MappedSpec> {
        let mut out = Vec::with_capacity(self.len);
        let mut cur = Some(self);
        while let Some(node) = cur {
            out.push(node.head.clone());
            cur = node.tail.as_deref();
        }
        out
    }

    fn from_head_and_slice(head: MappedSpec, rest: Vec<MappedSpec>) -> Rc<Self> {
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

/// Linearize `root` (with `EdgeMap::identity()`) via iterative C3 using static parent edges
/// (`O(1)` Rust call stack even for `MAX_C3_MRO_LEN = 4_096` linear parent chains, `R8-S2-04`).
///
/// Any `LateBound` edges present on `root` must have been resolved into concrete
/// `Static` edges first (see `resolve::resolve_object`).
pub fn linearize(store: &SpecStore, root: SpecHash) -> Result<Vec<MappedSpec>, ObjError> {
    enum Frame {
        Enter(MappedSpec),
        Exit {
            node: MappedSpec,
            direct_parents: Vec<MappedSpec>,
        },
    }

    let root_ms = MappedSpec::root(root);
    let mut memo: HashMap<MappedSpec, Rc<MroCons>> = HashMap::new();
    let mut visiting: HashSet<SpecHash> = HashSet::new();
    let mut visited_budget: usize = 0;
    let mut stack: Vec<Frame> = vec![Frame::Enter(root_ms.clone())];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(node) => {
                if memo.contains_key(&node) {
                    continue;
                }
                visited_budget += 1;
                if visited_budget > MAX_C3_NODES || memo.len() >= MAX_C3_NODES {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "C3 linearization exceeded maximum node limit ({MAX_C3_NODES})"
                    )));
                }
                if !visiting.insert(node.spec.clone()) {
                    return Err(ObjError::InheritanceCycle(node.spec));
                }
                let spec_node = store
                    .get(&node.spec)
                    .ok_or_else(|| ObjError::UnknownSpec(node.spec.clone()))?;

                let mut direct_parents = Vec::with_capacity(spec_node.parents.len());
                let mut seen_direct = HashSet::with_capacity(spec_node.parents.len());
                for edge in &spec_node.parents {
                    match edge {
                        ParentEdge::Static { spec, edge_map } => {
                            let composed_em = node
                                .edge_map
                                .try_compose(edge_map)
                                .map_err(|m| ObjError::ResourceLimitExceeded(m.to_string()))?;
                            let ms = MappedSpec {
                                spec: spec.clone(),
                                edge_map: composed_em,
                            };
                            if seen_direct.insert(ms.clone()) {
                                direct_parents.push(ms);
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
                    visiting.remove(&node.spec);
                    memo.insert(
                        node.clone(),
                        Rc::new(MroCons {
                            head: node,
                            tail: None,
                            len: 1,
                        }),
                    );
                } else {
                    let parents_to_push = direct_parents.clone();
                    stack.push(Frame::Exit {
                        node,
                        direct_parents,
                    });
                    for p in parents_to_push.into_iter().rev() {
                        if !memo.contains_key(&p) {
                            stack.push(Frame::Enter(p));
                        }
                    }
                }
            }
            Frame::Exit {
                node,
                direct_parents,
            } => {
                visiting.remove(&node.spec);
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
                        node.clone(),
                        Rc::new(MroCons {
                            head: node,
                            tail: Some(pmro),
                            len: new_len,
                        }),
                    );
                    continue;
                }
                let mut seqs: Vec<VecDeque<MappedSpec>> =
                    Vec::with_capacity(direct_parents.len() + 1);
                for parent in &direct_parents {
                    let pmro = memo
                        .get(parent)
                        .expect("child parent MRO populated before Exit")
                        .to_vec();
                    seqs.push(VecDeque::from(pmro));
                }
                seqs.push(VecDeque::from(direct_parents));

                let merged = c3_merge(seqs, node.spec.clone())?;
                if 1 + merged.len() > MAX_C3_MRO_LEN {
                    return Err(ObjError::ResourceLimitExceeded(format!(
                        "C3 MRO exceeded maximum length ({MAX_C3_MRO_LEN})"
                    )));
                }
                let full = MroCons::from_head_and_slice(node.clone(), merged);
                memo.insert(node, full);
            }
        }
    }

    Ok(memo
        .remove(&root_ms)
        .map_or_else(|| vec![root_ms], |m| m.to_vec()))
}

/// Standard C3 merge using `O(1)` tail-occurrence reference counts so total
/// complexity stays linear in total sequence length rather than `O(N^2)`.
fn c3_merge(
    mut seqs: Vec<VecDeque<MappedSpec>>,
    subject: SpecHash,
) -> Result<Vec<MappedSpec>, ObjError> {
    seqs.retain(|q| !q.is_empty());

    let mut tail_counts: HashMap<MappedSpec, usize> = HashMap::new();
    for q in &seqs {
        for item in q.iter().skip(1) {
            *tail_counts.entry(item.clone()).or_insert(0) += 1;
        }
    }

    let mut out = Vec::new();
    while !seqs.is_empty() {
        let chosen = seqs
            .iter()
            .filter_map(|q| q.front())
            .find(|head| tail_counts.get(*head).copied().unwrap_or(0) == 0)
            .cloned()
            .ok_or_else(|| ObjError::InconsistentMro(subject.clone()))?;

        out.push(chosen.clone());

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
