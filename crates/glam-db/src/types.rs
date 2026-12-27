//! Domain types for `glam-db` (commits, unified refs, remote tracking,
//! verification status, cache spend metrics, and semantic diffs).

use std::collections::BTreeMap;

use glam_hash::{ArtifactHash, ContentHash, GoalHash, ImplHash, InterfaceHash};
use glam_obj::{SlotPath, SpecDelta};

/// Unified ref category inside `durable.sqlite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefKind {
    Head,
    Tag,
    Draft,
    RemoteTracking,
}

impl RefKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            RefKind::Head => "head",
            RefKind::Tag => "tag",
            RefKind::Draft => "draft",
            RefKind::RemoteTracking => "remote",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "head" => Some(RefKind::Head),
            "tag" => Some(RefKind::Tag),
            "draft" => Some(RefKind::Draft),
            "remote" => Some(RefKind::RemoteTracking),
            _ => None,
        }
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

/// Explicit trust/verification provenance tracked for every proof certificate in `cache.sqlite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerificationStatus {
    /// Verified locally by this node's checker at `checker_ver`.
    VerifiedLocally,
    /// Imported with `--lazy-proofs`; NEVER treated as proven until checked on demand!
    UnverifiedCandidate,
    /// Imported with `--trust-proofs` (or future PKI-signed CA trust policy).
    TrustedExternally,
}

impl VerificationStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            VerificationStatus::VerifiedLocally => "verified_locally",
            VerificationStatus::UnverifiedCandidate => "unverified_candidate",
            VerificationStatus::TrustedExternally => "trusted_externally",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "verified_locally" => Some(VerificationStatus::VerifiedLocally),
            "unverified_candidate" => Some(VerificationStatus::UnverifiedCandidate),
            "trusted_externally" => Some(VerificationStatus::TrustedExternally),
            _ => None,
        }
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
