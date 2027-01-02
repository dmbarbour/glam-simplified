//! Implementation-specific storage abstraction (`StorageBackend`) and the primary
//! two-file SQLite WAL + lock-free loose-blob backend (`SqliteBackend`).
//!
//! - `$GLAM_HOME/durable.sqlite` (WAL): immutable `CasEnvelope`s (with unified
//!   `SpecHash == CasEnvelope::content_hash()`), unified `refs`
//!   (`Head`/`Tag`/`Draft`/`RemoteTracking`), `remotes`, and `remote_refs`.
//! - `$GLAM_HOME/cache.sqlite` (WAL) + `$GLAM_HOME/blobs/<aa>/<hex>`: evictable derived
//!   caches (`typecheck_facts`, `proof_certs`, `law_mutations`, `resolved_cache`,
//!   `discovery_index`, and `artifact_index`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use glam_hash::{
    ArtifactHash, CasEnvelope, ContentHash, Digest, FactHash, GoalHash, HashAlg, ImplHash,
    NodeKind, WireReader, WireWriter,
};
use glam_verify::{MutantOutcome, ProofCertificate};
use rusqlite::{Connection, OptionalExtension, params};

use crate::error::DbError;
use crate::types::{
    CacheCategory, CacheStats, CategoryStats, DiscoveryRecord, ProjectCacheStats, RefEntry,
    RefKind, RemoteEntry, RemoteRefEntry, StoredProofCert, VerificationStatus,
};

/// Inline threshold for artifact chunks stored in `cache.sqlite` vs. loose `blobs/` files.
pub const BLOB_INLINE_LIMIT: usize = 64 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Test-only deterministic rendezvous hook fired right between CAS blob tmpfile write and rename (`Phase C2`).
#[cfg(test)]
type BlobRenameHook = Box<dyn Fn(&str)>;

#[cfg(test)]
thread_local! {
    static TEST_BLOB_RENAME_HOOK: std::cell::RefCell<Option<BlobRenameHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
pub(crate) fn with_blob_rename_hook<R>(hook: impl Fn(&str) + 'static, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<BlobRenameHook>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_BLOB_RENAME_HOOK.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = TEST_BLOB_RENAME_HOOK.with(|c| c.borrow_mut().replace(Box::new(hook)));
    let _g = Reset(prev);
    f()
}

#[cfg(test)]
fn fire_blob_rename_hook(hex: &str) {
    TEST_BLOB_RENAME_HOOK.with(|c| {
        if let Some(ref h) = *c.borrow() {
            h(hex);
        }
    });
}

pub fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Outcome of an atomic Compare-And-Swap on a ref inside `BEGIN IMMEDIATE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CasSwapOutcome {
    Swapped,
    Mismatch { actual: Option<ContentHash> },
}

/// Storage abstraction decoupling VCS/bundle/query logic from the underlying persistence engine.
pub trait StorageBackend {
    // --- Durable Plane ---
    fn put_envelope(&self, env: &CasEnvelope) -> Result<ContentHash, DbError>;
    fn get_envelope(&self, hash: &ContentHash) -> Result<Option<CasEnvelope>, DbError>;
    fn has_envelope(&self, hash: &ContentHash) -> Result<bool, DbError>;

    /// Persist a batch of CAS envelopes and ref updates atomically in one durable transaction (`R5-S5-L5`).
    fn put_envelopes_and_refs_atomic(
        &self,
        envelopes: &[CasEnvelope],
        refs: &[RefEntry],
    ) -> Result<(), DbError> {
        for env in envelopes {
            self.put_envelope(env)?;
        }
        for r in refs {
            self.upsert_ref(r)?;
        }
        Ok(())
    }

    fn get_ref(&self, project: &str, ref_name: &str) -> Result<Option<RefEntry>, DbError>;
    fn list_refs(&self, project: Option<&str>) -> Result<Vec<RefEntry>, DbError>;
    fn list_projects(&self) -> Result<Vec<String>, DbError>;
    fn upsert_ref(&self, entry: &RefEntry) -> Result<(), DbError>;
    fn delete_ref(&self, project: &str, ref_name: &str) -> Result<bool, DbError>;
    fn cas_swap_ref(
        &self,
        expected_old: Option<&ContentHash>,
        next: &RefEntry,
    ) -> Result<CasSwapOutcome, DbError> {
        self.cas_put_envelopes_and_swap_ref(&[], expected_old, next)
    }

    /// Atomically check `expected_old` on `(next.project, next.ref_name)`, and ONLY if it matches
    /// persist `envelopes` and update the ref in ONE `BEGIN IMMEDIATE` SQLite transaction
    /// (`R1V-S5-08`: zero orphan CAS envelopes on CAS conflict).
    fn cas_put_envelopes_and_swap_ref(
        &self,
        envelopes: &[CasEnvelope],
        expected_old: Option<&ContentHash>,
        next: &RefEntry,
    ) -> Result<CasSwapOutcome, DbError>;

    // --- Remotes ---
    fn upsert_remote(&self, name: &str, url: &str) -> Result<(), DbError>;
    fn list_remotes(&self) -> Result<Vec<RemoteEntry>, DbError>;
    fn get_remote(&self, name: &str) -> Result<Option<RemoteEntry>, DbError>;
    fn upsert_remote_ref(&self, entry: &RemoteRefEntry) -> Result<(), DbError>;
    fn list_remote_refs(&self, remote: Option<&str>) -> Result<Vec<RemoteRefEntry>, DbError>;

    // --- Evictable Cache Plane ---
    fn load_typecheck_facts(&self) -> Result<Vec<FactHash>, DbError>;
    fn put_typecheck_fact(&self, fact: FactHash, project: &str) -> Result<(), DbError>;
    fn record_typecheck_hit(&self, fact: FactHash) -> Result<(), DbError>;
    fn record_typecheck_hits(&self, facts: &[FactHash]) -> Result<(), DbError>;

    fn load_verified_proof_certs(&self) -> Result<Vec<StoredProofCert>, DbError>;
    fn get_proof_cert(&self, goal: GoalHash) -> Result<Option<StoredProofCert>, DbError>;
    fn put_proof_cert(&self, cert: &StoredProofCert) -> Result<(), DbError>;
    fn put_proof_certs_atomic(&self, certs: &[StoredProofCert]) -> Result<(), DbError> {
        for cert in certs {
            self.put_proof_cert(cert)?;
        }
        Ok(())
    }
    fn record_proof_cert_hit(&self, goal: GoalHash) -> Result<(), DbError>;
    fn list_all_proof_certs(&self) -> Result<Vec<StoredProofCert>, DbError>;

    fn load_law_mutations(&self) -> Result<Vec<(FactHash, MutantOutcome)>, DbError>;
    fn put_law_mutation(
        &self,
        mutant_hash: FactHash,
        law_hash: GoalHash,
        outcome: &MutantOutcome,
        project: &str,
    ) -> Result<(), DbError>;

    fn replace_discovery_records(
        &self,
        project: &str,
        ref_name: &str,
        records: &[DiscoveryRecord],
    ) -> Result<(), DbError>;
    /// Batch-replace discovery index rows for multiple `(project, ref_name)` targets in ONE
    /// atomic SQLite transaction (prevents `O(R)` fsync amplification on multi-RefHint bundle
    /// imports, `R19-S5-04`, and shares record slices across refs without cloning, `R20-HC-01`).
    fn replace_discovery_records_batch(
        &self,
        batches: &[(&str, &str, &[DiscoveryRecord])],
    ) -> Result<(), DbError> {
        for (project, ref_name, records) in batches {
            self.replace_discovery_records(project, ref_name, records)?;
        }
        Ok(())
    }
    fn search_discovery(
        &self,
        query: &str,
        project: Option<&str>,
    ) -> Result<Vec<DiscoveryRecord>, DbError>;

    fn put_artifact_blob(
        &self,
        hash: ArtifactHash,
        project: &str,
        bytes: &[u8],
    ) -> Result<(), DbError>;
    fn get_artifact_blob(&self, hash: ArtifactHash) -> Result<Option<Vec<u8>>, DbError>;

    fn cache_stats(&self) -> Result<CacheStats, DbError>;
    fn clear_cache(&self, category: Option<&str>, keep_proofs: bool) -> Result<u64, DbError>;
}

/// Primary local backend: two WAL-mode SQLite databases + lock-free atomic `blobs/` store.
pub struct SqliteBackend {
    home: PathBuf,
    durable: Connection,
    cache: Connection,
    blobs_dir: PathBuf,
}

impl SqliteBackend {
    pub fn open(home: impl AsRef<Path>) -> Result<Self, DbError> {
        let home = home.as_ref().to_path_buf();
        let blobs_dir = home.join("blobs");
        fs::create_dir_all(&blobs_dir)?;

        let durable_path = home.join("durable.sqlite");
        let cache_path = home.join("cache.sqlite");

        let durable = open_wal_connection(&durable_path)?;
        let cache = open_wal_connection(&cache_path)?;

        init_durable_schema(&durable)?;
        init_cache_schema(&cache)?;

        Ok(Self {
            home,
            durable,
            cache,
            blobs_dir,
        })
    }

    pub fn home_dir(&self) -> &Path {
        &self.home
    }
}

fn open_wal_connection(path: &Path) -> Result<Connection, DbError> {
    let conn = Connection::open(path)?;
    // Set busy_timeout BEFORE enabling WAL so concurrent multi-process opens never race!
    conn.execute_batch(
        "PRAGMA busy_timeout = 5000;
         PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;",
    )?;
    Ok(conn)
}

fn init_durable_schema(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS cas_nodes (
            hash       BLOB PRIMARY KEY,
            alg        INTEGER NOT NULL,
            kind       INTEGER NOT NULL,
            refs_blob  BLOB NOT NULL,
            body_blob  BLOB NOT NULL,
            byte_len   INTEGER NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS refs (
            project     TEXT NOT NULL,
            ref_name    TEXT NOT NULL,
            kind        TEXT NOT NULL,
            commit_hash BLOB NOT NULL,
            base_commit BLOB,
            change_id   TEXT,
            updated_at  INTEGER NOT NULL,
            PRIMARY KEY (project, ref_name)
        );
        CREATE TABLE IF NOT EXISTS remotes (
            name       TEXT PRIMARY KEY,
            url        TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS remote_refs (
            remote         TEXT NOT NULL,
            project        TEXT NOT NULL,
            ref_name       TEXT NOT NULL,
            commit_hash    BLOB NOT NULL,
            root_spec_hash BLOB NOT NULL,
            etag           TEXT,
            checked_at     INTEGER NOT NULL,
            PRIMARY KEY (remote, project, ref_name)
        );",
    )?;
    Ok(())
}

fn init_cache_schema(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS typecheck_facts (
            fact_hash  BLOB PRIMARY KEY,
            project    TEXT NOT NULL,
            byte_len   INTEGER NOT NULL,
            created_at INTEGER NOT NULL,
            hits       INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS proof_certs (
            goal_hash     BLOB PRIMARY KEY,
            checker_ver   TEXT NOT NULL,
            status        TEXT NOT NULL,
            trust_source  TEXT,
            backend       TEXT NOT NULL,
            witness_trace TEXT NOT NULL,
            project       TEXT NOT NULL,
            byte_len      INTEGER NOT NULL,
            created_at    INTEGER NOT NULL,
            hits          INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS law_mutations (
            mutant_hash BLOB PRIMARY KEY,
            law_hash    BLOB NOT NULL,
            outcome_tag TEXT NOT NULL,
            reason      TEXT NOT NULL,
            project     TEXT NOT NULL,
            byte_len    INTEGER NOT NULL,
            created_at  INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS resolved_cache (
            spec_hash  BLOB PRIMARY KEY,
            payload    BLOB NOT NULL,
            project    TEXT NOT NULL,
            byte_len   INTEGER NOT NULL,
            created_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS discovery_index (
            project       TEXT NOT NULL,
            ref_name      TEXT NOT NULL,
            slot_path     TEXT NOT NULL,
            doc_summary   TEXT NOT NULL,
            doc_tags      TEXT NOT NULL,
            contract_repr TEXT NOT NULL,
            impl_hash     BLOB,
            byte_len      INTEGER NOT NULL,
            updated_at    INTEGER NOT NULL,
            PRIMARY KEY (project, ref_name, slot_path)
        );
        CREATE TABLE IF NOT EXISTS artifact_index (
            artifact_hash BLOB PRIMARY KEY,
            project       TEXT NOT NULL,
            storage       TEXT NOT NULL,
            inline_blob   BLOB,
            blob_path     TEXT,
            byte_len      INTEGER NOT NULL,
            created_at    INTEGER NOT NULL
        );",
    )?;
    Ok(())
}

fn encode_refs_blob(refs: &[ContentHash]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(4 + refs.len() * 34);
    w.write_u32(refs.len() as u32);
    for r in refs {
        r.encode_wire(&mut w);
    }
    w.into_bytes()
}

fn decode_refs_blob(bytes: &[u8]) -> Result<Vec<ContentHash>, DbError> {
    let mut r = WireReader::new(bytes);
    let len = r.read_u32()? as usize;
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        out.push(ContentHash::decode_wire(&mut r)?);
    }
    Ok(out)
}

fn bytes_to_digest(bytes: &[u8]) -> Result<Digest, DbError> {
    if bytes.len() != 32 {
        return Err(glam_hash::HashError::InvalidDigestLength {
            expected: 32,
            found: bytes.len(),
        }
        .into());
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(bytes);
    Ok(Digest::from_bytes(arr))
}

impl StorageBackend for SqliteBackend {
    fn put_envelope(&self, env: &CasEnvelope) -> Result<ContentHash, DbError> {
        let hash = env.content_hash();
        let key = hash.to_storage_key();
        let refs_blob = encode_refs_blob(&env.refs);
        let byte_len = (refs_blob.len() + env.body.len()) as i64;
        self.durable.execute(
            "INSERT OR IGNORE INTO cas_nodes(hash, alg, kind, refs_blob, body_blob, byte_len, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                key,
                env.hash_alg.id() as i64,
                env.kind.id() as i64,
                refs_blob,
                &env.body,
                byte_len,
                now_unix_s() as i64,
            ],
        )?;
        Ok(hash)
    }

    fn put_envelopes_and_refs_atomic(
        &self,
        envelopes: &[CasEnvelope],
        refs: &[RefEntry],
    ) -> Result<(), DbError> {
        self.durable.execute_batch("BEGIN IMMEDIATE")?;
        let res = (|| -> Result<(), DbError> {
            let now = now_unix_s() as i64;
            if !envelopes.is_empty() {
                let mut env_stmt = self.durable.prepare(
                    "INSERT OR IGNORE INTO cas_nodes(hash, alg, kind, refs_blob, body_blob, byte_len, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                )?;
                for env in envelopes {
                    let hash = env.content_hash();
                    let key = hash.to_storage_key();
                    let refs_blob = encode_refs_blob(&env.refs);
                    let byte_len = (refs_blob.len() + env.body.len()) as i64;
                    env_stmt.execute(params![
                        key,
                        env.hash_alg.id() as i64,
                        env.kind.id() as i64,
                        refs_blob,
                        &env.body,
                        byte_len,
                        now,
                    ])?;
                }
            }
            if !refs.is_empty() {
                let mut ref_stmt = self.durable.prepare(
                    "INSERT INTO refs(project, ref_name, kind, commit_hash, base_commit, change_id, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                     ON CONFLICT(project, ref_name) DO UPDATE SET
                        kind = excluded.kind,
                        commit_hash = excluded.commit_hash,
                        base_commit = excluded.base_commit,
                        change_id = excluded.change_id,
                        updated_at = excluded.updated_at",
                )?;
                for entry in refs {
                    ref_stmt.execute(params![
                        &entry.project,
                        &entry.ref_name,
                        entry.kind.as_str(),
                        entry.commit_hash.to_storage_key(),
                        entry.base_commit.as_ref().map(ContentHash::to_storage_key),
                        &entry.change_id,
                        entry.updated_at as i64,
                    ])?;
                }
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.durable.execute_batch("COMMIT")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.durable.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    fn get_envelope(&self, hash: &ContentHash) -> Result<Option<CasEnvelope>, DbError> {
        let key = hash.to_storage_key();
        let row: Option<(i64, i64, Vec<u8>, Vec<u8>)> = self
            .durable
            .query_row(
                "SELECT alg, kind, refs_blob, body_blob FROM cas_nodes WHERE hash = ?1",
                params![key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((alg_id, kind_id, refs_blob, body)) = row else {
            return Ok(None);
        };
        let hash_alg = HashAlg::from_id(alg_id as u8)?;
        let kind = NodeKind::from_id(kind_id as u8)?;
        let refs = decode_refs_blob(&refs_blob)?;
        Ok(Some(CasEnvelope::new(kind, hash_alg, refs, body)))
    }

    fn has_envelope(&self, hash: &ContentHash) -> Result<bool, DbError> {
        let key = hash.to_storage_key();
        let found: Option<i64> = self
            .durable
            .query_row(
                "SELECT 1 FROM cas_nodes WHERE hash = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    fn get_ref(&self, project: &str, ref_name: &str) -> Result<Option<RefEntry>, DbError> {
        let row: Option<GetRefRow> = self
            .durable
            .query_row(
                "SELECT kind, commit_hash, base_commit, change_id, updated_at
                 FROM refs WHERE project = ?1 AND ref_name = ?2",
                params![project, ref_name],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((kind_s, ch, base, change_id, updated_at)) = row else {
            return Ok(None);
        };
        let kind = RefKind::parse(&kind_s)
            .ok_or_else(|| DbError::InvalidInput(format!("unknown ref kind: {kind_s}")))?;
        let commit_hash = ContentHash::from_storage_key(&ch)?;
        let base_commit = match base {
            None => None,
            Some(b) => Some(ContentHash::from_storage_key(&b)?),
        };
        Ok(Some(RefEntry {
            project: project.to_string(),
            ref_name: ref_name.to_string(),
            kind,
            commit_hash,
            base_commit,
            change_id,
            updated_at: updated_at as u64,
        }))
    }

    fn list_refs(&self, project: Option<&str>) -> Result<Vec<RefEntry>, DbError> {
        let mut out = Vec::new();
        let mut stmt = if project.is_some() {
            self.durable.prepare(
                "SELECT project, ref_name, kind, commit_hash, base_commit, change_id, updated_at
                 FROM refs WHERE project = ?1 ORDER BY project, ref_name",
            )?
        } else {
            self.durable.prepare(
                "SELECT project, ref_name, kind, commit_hash, base_commit, change_id, updated_at
                 FROM refs ORDER BY project, ref_name",
            )?
        };
        let rows = if let Some(p) = project {
            stmt.query_map(params![p], map_ref_row)?
        } else {
            stmt.query_map([], map_ref_row)?
        };
        for r in rows {
            let (proj, name, kind_s, ch, base, change_id, updated_at) = r?;
            let kind = RefKind::parse(&kind_s).unwrap_or(RefKind::Head);
            let commit_hash = ContentHash::from_storage_key(&ch)?;
            let base_commit = match base {
                None => None,
                Some(b) => Some(ContentHash::from_storage_key(&b)?),
            };
            out.push(RefEntry {
                project: proj,
                ref_name: name,
                kind,
                commit_hash,
                base_commit,
                change_id,
                updated_at: updated_at as u64,
            });
        }
        Ok(out)
    }

    fn list_projects(&self) -> Result<Vec<String>, DbError> {
        let mut stmt = self
            .durable
            .prepare("SELECT DISTINCT project FROM refs ORDER BY project")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for p in rows {
            out.push(p?);
        }
        Ok(out)
    }

    fn upsert_ref(&self, entry: &RefEntry) -> Result<(), DbError> {
        self.durable.execute(
            "INSERT INTO refs(project, ref_name, kind, commit_hash, base_commit, change_id, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(project, ref_name) DO UPDATE SET
               kind=excluded.kind,
               commit_hash=excluded.commit_hash,
               base_commit=excluded.base_commit,
               change_id=excluded.change_id,
               updated_at=excluded.updated_at",
            params![
                &entry.project,
                &entry.ref_name,
                entry.kind.as_str(),
                entry.commit_hash.to_storage_key(),
                entry.base_commit.as_ref().map(ContentHash::to_storage_key),
                entry.change_id.as_deref(),
                entry.updated_at as i64,
            ],
        )?;
        Ok(())
    }

    fn delete_ref(&self, project: &str, ref_name: &str) -> Result<bool, DbError> {
        let n = self.durable.execute(
            "DELETE FROM refs WHERE project = ?1 AND ref_name = ?2",
            params![project, ref_name],
        )?;
        Ok(n > 0)
    }

    fn cas_put_envelopes_and_swap_ref(
        &self,
        envelopes: &[CasEnvelope],
        expected_old: Option<&ContentHash>,
        next: &RefEntry,
    ) -> Result<CasSwapOutcome, DbError> {
        // Strict microsecond atomic Compare-And-Swap (+ envelope persistence) inside SQLite
        // `BEGIN IMMEDIATE` (`R1V-S5-08`: zero orphan envelopes written on CAS mismatch).
        self.durable.execute_batch("BEGIN IMMEDIATE;")?;
        let res = (|| -> Result<CasSwapOutcome, DbError> {
            let current: Option<Vec<u8>> = self
                .durable
                .query_row(
                    "SELECT commit_hash FROM refs WHERE project = ?1 AND ref_name = ?2",
                    params![&next.project, &next.ref_name],
                    |r| r.get(0),
                )
                .optional()?;
            let current_hash = match current {
                None => None,
                Some(b) => Some(ContentHash::from_storage_key(&b)?),
            };
            let matches = match (&current_hash, expected_old) {
                (Some(cur), Some(exp)) => cur == exp,
                (None, None) => true,
                _ => false,
            };
            if !matches {
                return Ok(CasSwapOutcome::Mismatch {
                    actual: current_hash,
                });
            }
            let now = now_unix_s() as i64;
            if !envelopes.is_empty() {
                let mut env_stmt = self.durable.prepare(
                    "INSERT OR IGNORE INTO cas_nodes(hash, alg, kind, refs_blob, body_blob, byte_len, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                )?;
                for env in envelopes {
                    let hash = env.content_hash();
                    let key = hash.to_storage_key();
                    let refs_blob = encode_refs_blob(&env.refs);
                    let byte_len = (refs_blob.len() + env.body.len()) as i64;
                    env_stmt.execute(params![
                        key,
                        env.hash_alg.id() as i64,
                        env.kind.id() as i64,
                        refs_blob,
                        &env.body,
                        byte_len,
                        now,
                    ])?;
                }
            }
            self.durable.execute(
                "INSERT INTO refs(project, ref_name, kind, commit_hash, base_commit, change_id, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(project, ref_name) DO UPDATE SET
                   kind=excluded.kind,
                   commit_hash=excluded.commit_hash,
                   base_commit=excluded.base_commit,
                   change_id=excluded.change_id,
                   updated_at=excluded.updated_at",
                params![
                    &next.project,
                    &next.ref_name,
                    next.kind.as_str(),
                    next.commit_hash.to_storage_key(),
                    next.base_commit.as_ref().map(ContentHash::to_storage_key),
                    next.change_id.as_deref(),
                    now,
                ],
            )?;
            Ok(CasSwapOutcome::Swapped)
        })();

        match res {
            Ok(CasSwapOutcome::Swapped) => {
                self.durable.execute_batch("COMMIT;")?;
                Ok(CasSwapOutcome::Swapped)
            }
            Ok(mismatch) => {
                let _ = self.durable.execute_batch("ROLLBACK;");
                Ok(mismatch)
            }
            Err(e) => {
                let _ = self.durable.execute_batch("ROLLBACK;");
                Err(e)
            }
        }
    }

    fn upsert_remote(&self, name: &str, url: &str) -> Result<(), DbError> {
        self.durable.execute(
            "INSERT INTO remotes(name, url, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET url=excluded.url",
            params![name, url.trim_end_matches('/'), now_unix_s() as i64],
        )?;
        Ok(())
    }

    fn list_remotes(&self) -> Result<Vec<RemoteEntry>, DbError> {
        let mut stmt = self
            .durable
            .prepare("SELECT name, url, created_at FROM remotes ORDER BY name")?;
        let rows = stmt.query_map([], |r| {
            Ok(RemoteEntry {
                name: r.get(0)?,
                url: r.get(1)?,
                created_at: r.get::<_, i64>(2)? as u64,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    fn get_remote(&self, name: &str) -> Result<Option<RemoteEntry>, DbError> {
        let row = self
            .durable
            .query_row(
                "SELECT name, url, created_at FROM remotes WHERE name = ?1",
                params![name],
                |r| {
                    Ok(RemoteEntry {
                        name: r.get(0)?,
                        url: r.get(1)?,
                        created_at: r.get::<_, i64>(2)? as u64,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    fn upsert_remote_ref(&self, entry: &RemoteRefEntry) -> Result<(), DbError> {
        self.durable.execute(
            "INSERT INTO remote_refs(remote, project, ref_name, commit_hash, root_spec_hash, etag, checked_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(remote, project, ref_name) DO UPDATE SET
               commit_hash=excluded.commit_hash,
               root_spec_hash=excluded.root_spec_hash,
               etag=excluded.etag,
               checked_at=excluded.checked_at",
            params![
                &entry.remote,
                &entry.project,
                &entry.ref_name,
                entry.commit_hash.to_storage_key(),
                entry.root_spec_hash.to_storage_key(),
                entry.etag.as_deref(),
                entry.checked_at as i64,
            ],
        )?;
        Ok(())
    }

    fn list_remote_refs(&self, remote: Option<&str>) -> Result<Vec<RemoteRefEntry>, DbError> {
        let mut stmt = if remote.is_some() {
            self.durable.prepare(
                "SELECT remote, project, ref_name, commit_hash, root_spec_hash, etag, checked_at
                 FROM remote_refs WHERE remote = ?1 ORDER BY remote, project, ref_name",
            )?
        } else {
            self.durable.prepare(
                "SELECT remote, project, ref_name, commit_hash, root_spec_hash, etag, checked_at
                 FROM remote_refs ORDER BY remote, project, ref_name",
            )?
        };
        let rows = if let Some(rm) = remote {
            stmt.query_map(params![rm], map_remote_ref_row)?
        } else {
            stmt.query_map([], map_remote_ref_row)?
        };
        let mut out = Vec::new();
        for r in rows {
            let (rm, proj, name, ch, sh, etag, checked_at) = r?;
            out.push(RemoteRefEntry {
                remote: rm,
                project: proj,
                ref_name: name,
                commit_hash: ContentHash::from_storage_key(&ch)?,
                root_spec_hash: ContentHash::from_storage_key(&sh)?,
                etag,
                checked_at: checked_at as u64,
            });
        }
        Ok(out)
    }

    fn load_typecheck_facts(&self) -> Result<Vec<FactHash>, DbError> {
        let mut stmt = self
            .cache
            .prepare("SELECT fact_hash FROM typecheck_facts")?;
        let rows = stmt.query_map([], |r| r.get::<_, Vec<u8>>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(FactHash::from_digest(bytes_to_digest(&r?)?));
        }
        Ok(out)
    }

    fn put_typecheck_fact(&self, fact: FactHash, project: &str) -> Result<(), DbError> {
        self.cache.execute(
            "INSERT OR IGNORE INTO typecheck_facts(fact_hash, project, byte_len, created_at, hits)
             VALUES (?1, ?2, 32, ?3, 0)",
            params![fact.as_bytes().as_slice(), project, now_unix_s() as i64],
        )?;
        Ok(())
    }

    fn record_typecheck_hit(&self, fact: FactHash) -> Result<(), DbError> {
        self.cache.execute(
            "UPDATE typecheck_facts SET hits = hits + 1 WHERE fact_hash = ?1",
            params![fact.as_bytes().as_slice()],
        )?;
        Ok(())
    }

    fn record_typecheck_hits(&self, facts: &[FactHash]) -> Result<(), DbError> {
        if facts.is_empty() {
            return Ok(());
        }
        self.cache.execute_batch("BEGIN IMMEDIATE;")?;
        let res = (|| -> Result<(), DbError> {
            let mut stmt = self
                .cache
                .prepare("UPDATE typecheck_facts SET hits = hits + 1 WHERE fact_hash = ?1")?;
            for fact in facts {
                stmt.execute(params![fact.as_bytes().as_slice()])?;
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.cache.execute_batch("COMMIT;")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.cache.execute_batch("ROLLBACK;");
                Err(e)
            }
        }
    }

    fn load_verified_proof_certs(&self) -> Result<Vec<StoredProofCert>, DbError> {
        let mut stmt = self.cache.prepare(
            "SELECT goal_hash, checker_ver, status, trust_source, backend, witness_trace, project
             FROM proof_certs
             WHERE status IN (?1, ?2)
               AND checker_ver = ?3",
        )?;
        let rows = stmt.query_map(
            params![
                VerificationStatus::VerifiedLocally.as_str(),
                VerificationStatus::TrustedExternally.as_str(),
                crate::CHECKER_VERSION,
            ],
            map_proof_row,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(build_proof_cert(r?)?);
        }
        Ok(out)
    }

    fn get_proof_cert(&self, goal: GoalHash) -> Result<Option<StoredProofCert>, DbError> {
        let row = self
            .cache
            .query_row(
                "SELECT goal_hash, checker_ver, status, trust_source, backend, witness_trace, project
                 FROM proof_certs WHERE goal_hash = ?1",
                params![goal.as_bytes().as_slice()],
                map_proof_row,
            )
            .optional()?;
        match row {
            None => Ok(None),
            Some(r) => Ok(Some(build_proof_cert(r)?)),
        }
    }

    fn put_proof_cert(&self, cert: &StoredProofCert) -> Result<(), DbError> {
        let byte_len = (32
            + cert.checker_ver.len()
            + cert.backend.len()
            + cert.witness_trace.len()
            + cert.trust_source.as_deref().map_or(0, str::len)) as i64;
        self.cache.execute(
            "INSERT INTO proof_certs(goal_hash, checker_ver, status, trust_source, backend, witness_trace, project, byte_len, created_at, hits)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0)
             ON CONFLICT(goal_hash) DO UPDATE SET
               checker_ver=excluded.checker_ver,
               status=excluded.status,
               trust_source=excluded.trust_source,
               backend=excluded.backend,
               witness_trace=excluded.witness_trace,
               byte_len=excluded.byte_len
             WHERE proof_certs.status != ?10
                OR excluded.status = ?10",
            params![
                cert.goal_hash.as_bytes().as_slice(),
                &cert.checker_ver,
                cert.status.as_str(),
                cert.trust_source.as_deref(),
                &cert.backend,
                &cert.witness_trace,
                &cert.project,
                byte_len,
                now_unix_s() as i64,
                VerificationStatus::VerifiedLocally.as_str(),
            ],
        )?;
        Ok(())
    }

    fn put_proof_certs_atomic(&self, certs: &[StoredProofCert]) -> Result<(), DbError> {
        if certs.is_empty() {
            return Ok(());
        }
        let ts = now_unix_s() as i64;
        let verified_str = VerificationStatus::VerifiedLocally.as_str();
        self.cache.execute_batch("BEGIN IMMEDIATE")?;
        let res: Result<(), DbError> = (|| {
            let mut stmt = self.cache.prepare(
                "INSERT INTO proof_certs(goal_hash, checker_ver, status, trust_source, backend, witness_trace, project, byte_len, created_at, hits)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0)
                 ON CONFLICT(goal_hash) DO UPDATE SET
                   checker_ver=excluded.checker_ver,
                   status=excluded.status,
                   trust_source=excluded.trust_source,
                   backend=excluded.backend,
                   witness_trace=excluded.witness_trace,
                   byte_len=excluded.byte_len
                 WHERE proof_certs.status != ?10
                    OR excluded.status = ?10",
            )?;
            for cert in certs {
                let byte_len = (32
                    + cert.checker_ver.len()
                    + cert.backend.len()
                    + cert.witness_trace.len()
                    + cert.trust_source.as_deref().map_or(0, str::len))
                    as i64;
                stmt.execute(params![
                    cert.goal_hash.as_bytes().as_slice(),
                    &cert.checker_ver,
                    cert.status.as_str(),
                    cert.trust_source.as_deref(),
                    &cert.backend,
                    &cert.witness_trace,
                    &cert.project,
                    byte_len,
                    ts,
                    verified_str,
                ])?;
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.cache.execute_batch("COMMIT")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.cache.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    fn record_proof_cert_hit(&self, goal: GoalHash) -> Result<(), DbError> {
        self.cache.execute(
            "UPDATE proof_certs SET hits = hits + 1 WHERE goal_hash = ?1",
            params![goal.as_bytes().as_slice()],
        )?;
        Ok(())
    }

    fn list_all_proof_certs(&self) -> Result<Vec<StoredProofCert>, DbError> {
        let mut stmt = self.cache.prepare(
            "SELECT goal_hash, checker_ver, status, trust_source, backend, witness_trace, project
             FROM proof_certs ORDER BY goal_hash",
        )?;
        let rows = stmt.query_map([], map_proof_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(build_proof_cert(r?)?);
        }
        Ok(out)
    }

    fn load_law_mutations(&self) -> Result<Vec<(FactHash, MutantOutcome)>, DbError> {
        let mut stmt = self
            .cache
            .prepare("SELECT mutant_hash, outcome_tag, reason FROM law_mutations")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, Vec<u8>>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (mh, tag, reason) = r?;
            let hash = FactHash::from_digest(bytes_to_digest(&mh)?);
            let outcome = match tag.as_str() {
                "killed" => MutantOutcome::Killed { reason },
                "survived" => MutantOutcome::Survived,
                _ => continue,
            };
            out.push((hash, outcome));
        }
        Ok(out)
    }

    fn put_law_mutation(
        &self,
        mutant_hash: FactHash,
        law_hash: GoalHash,
        outcome: &MutantOutcome,
        project: &str,
    ) -> Result<(), DbError> {
        let (tag, reason) = match outcome {
            MutantOutcome::Killed { reason } => ("killed", reason.as_str()),
            MutantOutcome::Survived => ("survived", ""),
            MutantOutcome::TimedOut { .. }
            | MutantOutcome::Panicked { .. }
            | MutantOutcome::Inconclusive { .. } => return Ok(()),
        };
        let byte_len = (64 + tag.len() + reason.len()) as i64;
        self.cache.execute(
            "INSERT OR REPLACE INTO law_mutations(mutant_hash, law_hash, outcome_tag, reason, project, byte_len, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                mutant_hash.as_bytes().as_slice(),
                law_hash.as_bytes().as_slice(),
                tag,
                reason,
                project,
                byte_len,
                now_unix_s() as i64,
            ],
        )?;
        Ok(())
    }

    fn replace_discovery_records(
        &self,
        project: &str,
        ref_name: &str,
        records: &[DiscoveryRecord],
    ) -> Result<(), DbError> {
        self.replace_discovery_records_batch(&[(project, ref_name, records)])
    }

    fn replace_discovery_records_batch(
        &self,
        batches: &[(&str, &str, &[DiscoveryRecord])],
    ) -> Result<(), DbError> {
        if batches.is_empty() {
            return Ok(());
        }
        self.cache.execute_batch("BEGIN IMMEDIATE;")?;
        let res = (|| -> Result<(), DbError> {
            let ts = now_unix_s() as i64;
            let mut del_stmt = self
                .cache
                .prepare("DELETE FROM discovery_index WHERE project = ?1 AND ref_name = ?2")?;
            let mut ins_stmt = self.cache.prepare(
                "INSERT OR REPLACE INTO discovery_index(project, ref_name, slot_path, doc_summary, doc_tags, contract_repr, impl_hash, byte_len, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )?;
            for (project, ref_name, records) in batches {
                del_stmt.execute(params![project, ref_name])?;
                for rec in *records {
                    let byte_len = (rec.slot_path.len()
                        + rec.doc_summary.len()
                        + rec.doc_tags.len()
                        + rec.contract_repr.len()
                        + 32) as i64;
                    ins_stmt.execute(params![
                        project,
                        ref_name,
                        &rec.slot_path,
                        &rec.doc_summary,
                        &rec.doc_tags,
                        &rec.contract_repr,
                        rec.impl_hash.map(|h| h.as_bytes().to_vec()),
                        byte_len,
                        ts,
                    ])?;
                }
            }
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.cache.execute_batch("COMMIT;")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.cache.execute_batch("ROLLBACK;");
                Err(e)
            }
        }
    }

    fn search_discovery(
        &self,
        query: &str,
        project: Option<&str>,
    ) -> Result<Vec<DiscoveryRecord>, DbError> {
        // Escape SQLite LIKE wildcards (`\`, `%`, `_`) so literal identifiers match cleanly (`R2-S5-Low19`).
        let mut escaped = String::with_capacity(query.len());
        for ch in query.to_lowercase().chars() {
            if matches!(ch, '\\' | '%' | '_') {
                escaped.push('\\');
            }
            escaped.push(ch);
        }
        let pattern = format!("%{escaped}%");
        let mut stmt = if project.is_some() {
            self.cache.prepare(
                "SELECT project, ref_name, slot_path, doc_summary, doc_tags, contract_repr, impl_hash
                 FROM discovery_index
                 WHERE project = ?2
                   AND (LOWER(slot_path) LIKE ?1 ESCAPE '\\' OR LOWER(doc_summary) LIKE ?1 ESCAPE '\\'
                        OR LOWER(doc_tags) LIKE ?1 ESCAPE '\\' OR LOWER(contract_repr) LIKE ?1 ESCAPE '\\')
                 ORDER BY project, ref_name, slot_path",
            )?
        } else {
            self.cache.prepare(
                "SELECT project, ref_name, slot_path, doc_summary, doc_tags, contract_repr, impl_hash
                 FROM discovery_index
                 WHERE LOWER(slot_path) LIKE ?1 ESCAPE '\\' OR LOWER(doc_summary) LIKE ?1 ESCAPE '\\'
                    OR LOWER(doc_tags) LIKE ?1 ESCAPE '\\' OR LOWER(contract_repr) LIKE ?1 ESCAPE '\\'
                 ORDER BY project, ref_name, slot_path",
            )?
        };
        let rows = if let Some(p) = project {
            stmt.query_map(params![pattern, p], map_discovery_row)?
        } else {
            stmt.query_map(params![pattern], map_discovery_row)?
        };
        let mut out = Vec::new();
        for r in rows {
            let (proj, ref_name, slot_path, doc_summary, doc_tags, contract_repr, ih) = r?;
            let impl_hash = match ih {
                None => None,
                Some(b) => Some(ImplHash::from_digest(bytes_to_digest(&b)?)),
            };
            out.push(DiscoveryRecord {
                project: proj,
                ref_name,
                slot_path,
                doc_summary,
                doc_tags,
                contract_repr,
                impl_hash,
            });
        }
        Ok(out)
    }

    fn put_artifact_blob(
        &self,
        hash: ArtifactHash,
        project: &str,
        bytes: &[u8],
    ) -> Result<(), DbError> {
        let ts = now_unix_s() as i64;
        if bytes.len() <= BLOB_INLINE_LIMIT {
            self.cache.execute(
                "INSERT OR IGNORE INTO artifact_index(artifact_hash, project, storage, inline_blob, blob_path, byte_len, created_at)
                 VALUES (?1, ?2, 'inline', ?3, NULL, ?4, ?5)",
                params![
                    hash.as_bytes().as_slice(),
                    project,
                    bytes,
                    bytes.len() as i64,
                    ts,
                ],
            )?;
        } else {
            let hex = hash.digest().to_hex();
            let shard = &hex[..2];
            let shard_dir = self.blobs_dir.join(shard);
            fs::create_dir_all(&shard_dir)?;
            let final_path = shard_dir.join(&hex);
            if !final_path.exists() {
                let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp_path = shard_dir.join(format!(".tmp.{}.{seq}", std::process::id()));
                if let Err(e) = fs::write(&tmp_path, bytes) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(DbError::Io(e));
                }
                #[cfg(test)]
                fire_blob_rename_hook(&hex);
                // Atomic rename on POSIX; tolerate concurrent writer creating identical CAS blob,
                // but propagate genuine I/O errors if `final_path` still does not exist (AUD-081).
                if let Err(e) = fs::rename(&tmp_path, &final_path) {
                    let _ = fs::remove_file(&tmp_path);
                    if !final_path.exists() {
                        return Err(DbError::Io(e));
                    }
                }
            }
            let rel = format!("{shard}/{hex}");
            self.cache.execute(
                "INSERT OR IGNORE INTO artifact_index(artifact_hash, project, storage, inline_blob, blob_path, byte_len, created_at)
                 VALUES (?1, ?2, 'disk', NULL, ?3, ?4, ?5)",
                params![
                    hash.as_bytes().as_slice(),
                    project,
                    rel,
                    bytes.len() as i64,
                    ts,
                ],
            )?;
        }
        Ok(())
    }

    fn get_artifact_blob(&self, hash: ArtifactHash) -> Result<Option<Vec<u8>>, DbError> {
        let row: Option<(String, Option<Vec<u8>>, Option<String>)> = self
            .cache
            .query_row(
                "SELECT storage, inline_blob, blob_path FROM artifact_index WHERE artifact_hash = ?1",
                params![hash.as_bytes().as_slice()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((storage, inline, blob_path)) = row else {
            return Ok(None);
        };
        if storage == "inline" {
            Ok(inline)
        } else if let Some(rel) = blob_path {
            let full = self.blobs_dir.join(rel);
            match fs::read(&full) {
                Ok(b) => Ok(Some(b)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(DbError::Io(e)),
            }
        } else {
            Ok(None)
        }
    }

    fn cache_stats(&self) -> Result<CacheStats, DbError> {
        let durable_nodes = query_cat(
            &self.durable,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM cas_nodes",
        )?;
        let durable_refs: i64 = self
            .durable
            .query_row("SELECT COUNT(*) FROM refs", [], |r| r.get(0))?;

        let typecheck_facts = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), COALESCE(SUM(hits),0) FROM typecheck_facts",
        )?;
        let proof_certs_verified =
            query_proof_status_cat(&self.cache, VerificationStatus::VerifiedLocally)?;
        let proof_certs_unverified =
            query_proof_status_cat(&self.cache, VerificationStatus::UnverifiedCandidate)?;
        let proof_certs_trusted =
            query_proof_status_cat(&self.cache, VerificationStatus::TrustedExternally)?;
        let law_mutations = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM law_mutations",
        )?;
        let resolved_cache = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM resolved_cache",
        )?;
        let discovery_index = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM discovery_index",
        )?;
        let artifact_blobs_inline = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM artifact_index WHERE storage = 'inline'",
        )?;
        let artifact_blobs_disk = query_cat(
            &self.cache,
            "SELECT COUNT(*), COALESCE(SUM(byte_len),0), 0 FROM artifact_index WHERE storage = 'disk'",
        )?;

        let mut per_proj: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for sql in [
            "SELECT project, COUNT(*), COALESCE(SUM(byte_len),0) FROM typecheck_facts GROUP BY project",
            "SELECT project, COUNT(*), COALESCE(SUM(byte_len),0) FROM proof_certs GROUP BY project",
            "SELECT project, COUNT(*), COALESCE(SUM(byte_len),0) FROM law_mutations GROUP BY project",
            "SELECT project, COUNT(*), COALESCE(SUM(byte_len),0) FROM discovery_index GROUP BY project",
            "SELECT project, COUNT(*), COALESCE(SUM(byte_len),0) FROM artifact_index GROUP BY project",
        ] {
            let mut stmt = self.cache.prepare(sql)?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)? as u64,
                    r.get::<_, i64>(2)? as u64,
                ))
            })?;
            for r in rows {
                let (p, cnt, bytes) = r?;
                let e = per_proj.entry(p).or_default();
                e.0 += cnt;
                e.1 += bytes;
            }
        }
        let by_project = per_proj
            .into_iter()
            .map(|(project, (entries, bytes))| ProjectCacheStats {
                project,
                entries,
                bytes,
            })
            .collect();

        let durable_db_file_bytes = fs::metadata(self.home.join("durable.sqlite"))
            .map(|m| m.len())
            .unwrap_or(0);
        let cache_db_file_bytes = fs::metadata(self.home.join("cache.sqlite"))
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(CacheStats {
            durable_nodes,
            durable_refs: durable_refs as u64,
            typecheck_facts,
            proof_certs_verified,
            proof_certs_unverified,
            proof_certs_trusted,
            law_mutations,
            resolved_cache,
            discovery_index,
            artifact_blobs_inline,
            artifact_blobs_disk,
            durable_db_file_bytes,
            cache_db_file_bytes,
            by_project,
        })
    }

    fn clear_cache(&self, category: Option<&str>, keep_proofs: bool) -> Result<u64, DbError> {
        let parsed = match category {
            None => None,
            Some(s) => Some(CacheCategory::parse(s).ok_or_else(|| {
                let valid = CacheCategory::ALL
                    .iter()
                    .map(|c| c.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                DbError::InvalidInput(format!("unknown cache category '{s}' (expected: {valid})"))
            })?),
        };
        let mut deleted = 0u64;
        let cats: &[CacheCategory] = match parsed {
            Some(ref c) => std::slice::from_ref(c),
            None => CacheCategory::ALL,
        };
        for &cat in cats {
            match cat {
                CacheCategory::Facts => {
                    deleted += self.cache.execute("DELETE FROM typecheck_facts", [])? as u64;
                    deleted += self.cache.execute("DELETE FROM resolved_cache", [])? as u64;
                }
                CacheCategory::Proofs => {
                    if parsed.is_some() || !keep_proofs {
                        deleted += self.cache.execute("DELETE FROM proof_certs", [])? as u64;
                    }
                }
                CacheCategory::Mutations => {
                    deleted += self.cache.execute("DELETE FROM law_mutations", [])? as u64;
                }
                CacheCategory::Index => {
                    deleted += self.cache.execute("DELETE FROM discovery_index", [])? as u64;
                }
                CacheCategory::Blobs => {
                    let mut stmt = self.cache.prepare(
                        "SELECT blob_path FROM artifact_index WHERE blob_path IS NOT NULL",
                    )?;
                    let paths = stmt.query_map([], |r| r.get::<_, String>(0))?;
                    for p in paths {
                        let rel = p?;
                        let _ = fs::remove_file(self.blobs_dir.join(rel));
                    }
                    deleted += self.cache.execute("DELETE FROM artifact_index", [])? as u64;
                }
            }
        }
        Ok(deleted)
    }
}

fn query_proof_status_cat(
    conn: &Connection,
    status: VerificationStatus,
) -> Result<CategoryStats, DbError> {
    let (entries, bytes, hits): (i64, i64, i64) = conn.query_row(
        "SELECT COUNT(*), COALESCE(SUM(byte_len),0), COALESCE(SUM(hits),0) FROM proof_certs WHERE status = ?1",
        params![status.as_str()],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    Ok(CategoryStats {
        entries: entries as u64,
        bytes: bytes as u64,
        hits: hits as u64,
    })
}

fn query_cat(conn: &Connection, sql: &str) -> Result<CategoryStats, DbError> {
    let (entries, bytes, hits): (i64, i64, i64) =
        conn.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    Ok(CategoryStats {
        entries: entries as u64,
        bytes: bytes as u64,
        hits: hits as u64,
    })
}

type GetRefRow = (String, Vec<u8>, Option<Vec<u8>>, Option<String>, i64);

type RefRow = (
    String,
    String,
    String,
    Vec<u8>,
    Option<Vec<u8>>,
    Option<String>,
    i64,
);

fn map_ref_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RefRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
    ))
}

type RemoteRefRow = (
    String,
    String,
    String,
    Vec<u8>,
    Vec<u8>,
    Option<String>,
    i64,
);

fn map_remote_ref_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RemoteRefRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
    ))
}

type ProofRow = (
    Vec<u8>,
    String,
    String,
    Option<String>,
    String,
    String,
    String,
);

fn map_proof_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ProofRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
    ))
}

fn build_proof_cert(row: ProofRow) -> Result<StoredProofCert, DbError> {
    let (gh, checker_ver, status_s, trust_source, backend, witness_trace, project) = row;
    let status = VerificationStatus::parse(&status_s)
        .ok_or_else(|| DbError::InvalidInput(format!("unknown verification status: {status_s}")))?;
    Ok(StoredProofCert {
        goal_hash: GoalHash::from_digest(bytes_to_digest(&gh)?),
        checker_ver,
        status,
        trust_source,
        backend,
        witness_trace,
        project,
    })
}

type DiscoveryRow = (
    String,
    String,
    String,
    String,
    String,
    String,
    Option<Vec<u8>>,
);

fn map_discovery_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<DiscoveryRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
    ))
}

/// Convert a `StoredProofCert` to a `glam_verify::ProofCertificate`.
pub fn to_verify_cert(c: &StoredProofCert) -> ProofCertificate {
    ProofCertificate {
        goal_hash: c.goal_hash,
        backend: c.backend.clone(),
        witness_trace: c.witness_trace.clone(),
    }
}
