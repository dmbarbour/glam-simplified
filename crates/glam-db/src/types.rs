//! Domain types for `glam-db` (commits, unified refs, remote tracking,
//! verification status, cache spend metrics, and semantic diffs).

use std::collections::BTreeMap;

use glam_hash::{ArtifactHash, ContentHash, GoalHash, ImplHash, InterfaceHash};
use glam_obj::{SlotPath, SpecDelta};

macro_rules! define_str_enum {
    ($(#[$meta:meta])* $vis:vis enum $ty:ident { $($(#[$vm:meta])* $v:ident => $s:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis enum $ty { $($(#[$vm])* $v),+ }
        impl $ty {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$v => $s),+ }
            }
            pub fn parse(s: &str) -> Option<Self> {
                match s { $($s => Some(Self::$v),)+ _ => None }
            }
        }
        const _: () = {
            let mut i = 0;
            while i < $ty::ALL.len() {
                let a = $ty::ALL[i].as_str().as_bytes();
                let mut j = i + 1;
                while j < $ty::ALL.len() {
                    let b = $ty::ALL[j].as_str().as_bytes();
                    if a.len() == b.len() {
                        let mut k = 0;
                        let mut eq = true;
                        while k < a.len() {
                            if a[k] != b[k] { eq = false; break; }
                            k += 1;
                        }
                        assert!(!eq, "duplicate string tag in define_str_enum!");
                    }
                    j += 1;
                }
                i += 1;
            }
        };
    };
}

define_str_enum! {
    /// Unified ref category inside `durable.sqlite`.
    pub enum RefKind {
        Head => "head",
        Tag => "tag",
        Draft => "draft",
        RemoteTracking => "remote",
    }
}

define_str_enum! {
    /// Evictable cache category accepted by `glam cache clear --only <cat>` and `StorageBackend::clear_cache`.
    pub enum CacheCategory {
        Facts => "facts",
        Proofs => "proofs",
        Mutations => "mutations",
        Index => "index",
        Blobs => "blobs",
    }
}

/// Mutable symbolic pointer to an immutable `CommitNode` in `durable.sqlite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefEntry {
    pub project: String,
    pub ref_name: String,
    pub kind: RefKind,
    pub commit_hash: ContentHash,
    pub base_commit: Option<ContentHash>,
    pub change_id: Option<String>,
    pub updated_at: u64,
}

/// Configured remote HTTP CAS/ref server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteEntry {
    pub name: String,
    pub url: String,
    pub created_at: u64,
}

/// Last-observed state of a remote project ref (supports cheap `ETag` staleness checks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRefEntry {
    pub remote: String,
    pub project: String,
    pub ref_name: String,
    pub commit_hash: ContentHash,
    pub root_spec_hash: ContentHash,
    pub etag: Option<String>,
    pub checked_at: u64,
}

/// Exact static read footprint recorded on a `CommitNode` for semantic OCC validation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FootprintSummary {
    /// Target slots whose public contract (`InterfaceHash`) this commit relied on.
    pub interfaces: BTreeMap<SlotPath, InterfaceHash>,
    /// Target slots whose concrete body (`ImplHash`) this commit relied on.
    pub impls: BTreeMap<SlotPath, ImplHash>,
    /// Optional global artifact invariant guard (forces Tier 2 re-check on any root change).
    pub artifact_guard: Option<ArtifactHash>,
}

/// Immutable first-class VCS commit node stored as a `NodeKind::Commit` `CasEnvelope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitNode {
    pub parents: Vec<ContentHash>,
    pub root_spec: ContentHash,
    pub delta: Option<SpecDelta>,
    pub read_set: FootprintSummary,
    pub write_set: Vec<SlotPath>,
    pub witnesses: Vec<ContentHash>,
    pub change_id: Option<String>,
    pub author: String,
    pub message: String,
    pub timestamp_s: u64,
}

define_str_enum! {
    /// Explicit trust/verification provenance tracked for every proof certificate in `cache.sqlite`.
    pub enum VerificationStatus {
        /// Verified locally by this node's checker at `checker_ver`.
        VerifiedLocally => "verified_locally",
        /// Imported with `--lazy-proofs`; NEVER treated as proven until checked on demand!
        UnverifiedCandidate => "unverified_candidate",
        /// Imported with `--trust-proofs` (or future PKI-signed CA trust policy).
        TrustedExternally => "trusted_externally",
    }
}

/// Proof certificate row in `cache.sqlite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredProofCert {
    pub goal_hash: GoalHash,
    pub checker_ver: String,
    pub status: VerificationStatus,
    pub trust_source: Option<String>,
    pub backend: String,
    pub witness_trace: String,
    pub project: String,
}

/// Derived discovery index entry extracted from in-object `doc.*` slots and contracts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryRecord {
    pub project: String,
    pub ref_name: String,
    pub slot_path: String,
    pub doc_summary: String,
    pub doc_tags: String,
    pub contract_repr: String,
    pub impl_hash: Option<ImplHash>,
}

/// Disk & entry breakdown for one cache or durable category.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CategoryStats {
    pub entries: u64,
    pub bytes: u64,
    pub hits: u64,
}

/// Per-project cache attribution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectCacheStats {
    pub project: String,
    pub entries: u64,
    pub bytes: u64,
}

/// Complete store & cache spend summary (`glam cache stats` and `GET /cache`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub durable_nodes: CategoryStats,
    pub durable_refs: u64,
    pub typecheck_facts: CategoryStats,
    pub proof_certs_verified: CategoryStats,
    pub proof_certs_unverified: CategoryStats,
    pub proof_certs_trusted: CategoryStats,
    pub law_mutations: CategoryStats,
    pub resolved_cache: CategoryStats,
    pub discovery_index: CategoryStats,
    pub artifact_blobs_inline: CategoryStats,
    pub artifact_blobs_disk: CategoryStats,
    pub durable_db_file_bytes: u64,
    pub cache_db_file_bytes: u64,
    pub by_project: Vec<ProjectCacheStats>,
}

impl CacheStats {
    pub fn total_cache_bytes(&self) -> u64 {
        self.typecheck_facts.bytes
            + self.proof_certs_verified.bytes
            + self.proof_certs_unverified.bytes
            + self.proof_certs_trusted.bytes
            + self.law_mutations.bytes
            + self.resolved_cache.bytes
            + self.discovery_index.bytes
            + self.artifact_blobs_inline.bytes
            + self.artifact_blobs_disk.bytes
    }
}

/// Semantic classification of a change between two object snapshots (`glam diff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SemanticChangeKind {
    DocOrViewOnly,
    ImplementationOnly,
    InterfaceOrContractChanged,
    Added,
    Removed,
    AbstractFulfilled,
}

impl SemanticChangeKind {
    pub const fn label(self) -> &'static str {
        match self {
            SemanticChangeKind::DocOrViewOnly => "doc/view-only",
            SemanticChangeKind::ImplementationOnly => "impl-only",
            SemanticChangeKind::InterfaceOrContractChanged => "interface/contract",
            SemanticChangeKind::Added => "added",
            SemanticChangeKind::Removed => "removed",
            SemanticChangeKind::AbstractFulfilled => "abstract-fulfilled",
        }
    }
}

/// One slot-level semantic diff entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticDiffEntry {
    pub path: SlotPath,
    pub kind: SemanticChangeKind,
    pub old_iface: Option<InterfaceHash>,
    pub new_iface: Option<InterfaceHash>,
    pub old_impl: Option<ImplHash>,
    pub new_impl: Option<ImplHash>,
}
