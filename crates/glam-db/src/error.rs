//! Error types for `glam-db`.

use std::fmt;

use glam_hash::{ContentHash, HashError, SpecHash};
use glam_obj::ObjError;

#[derive(Debug)]
pub enum DbError {
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    Hash(HashError),
    Obj(ObjError),
    UnknownCasNode(ContentHash),
    UnknownSpecHash(SpecHash),
    UnknownRef {
        project: String,
        ref_name: String,
    },
    UnknownRemote(String),
    CorruptEnvelope {
        expected: ContentHash,
        actual: ContentHash,
    },
    UnexpectedNodeKind {
        expected: &'static str,
        found: &'static str,
    },
    InvalidBundle(String),
    ProofVerificationFailed {
        goal: String,
        reason: String,
    },
    CasConflict {
        project: String,
        ref_name: String,
    },
    InvalidInput(String),
    LimitExceeded(String),
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DbError::Io(e) => write!(f, "I/O error: {e}"),
            DbError::Sqlite(e) => write!(f, "SQLite error: {e}"),
            DbError::Hash(e) => write!(f, "hash/wire error: {e}"),
            DbError::Obj(e) => write!(f, "object resolution/check error: {e}"),
            DbError::UnknownCasNode(h) => write!(f, "unknown CAS node: {h}"),
            DbError::UnknownSpecHash(h) => write!(f, "unknown spec hash: {h}"),
            DbError::UnknownRef { project, ref_name } => {
                write!(f, "unknown ref: {project}/{ref_name}")
            }
            DbError::UnknownRemote(name) => write!(f, "unknown remote: {name}"),
            DbError::CorruptEnvelope { expected, actual } => {
                write!(f, "corrupt CAS envelope: expected {expected}, got {actual}")
            }
            DbError::UnexpectedNodeKind { expected, found } => {
                write!(
                    f,
                    "unexpected CAS node kind: expected {expected}, got {found}"
                )
            }
            DbError::InvalidBundle(msg) => write!(f, "invalid bundle: {msg}"),
            DbError::ProofVerificationFailed { goal, reason } => {
                write!(f, "proof verification failed for {goal}: {reason}")
            }
            DbError::CasConflict { project, ref_name } => {
                write!(f, "CAS ref conflict on {project}/{ref_name}")
            }
            DbError::InvalidInput(msg) => write!(f, "{msg}"),
            DbError::LimitExceeded(msg) => write!(f, "limit exceeded: {msg}"),
        }
    }
}

impl std::error::Error for DbError {}

impl From<std::io::Error> for DbError {
    fn from(e: std::io::Error) -> Self {
        DbError::Io(e)
    }
}

impl From<rusqlite::Error> for DbError {
    fn from(e: rusqlite::Error) -> Self {
        DbError::Sqlite(e)
    }
}

impl From<HashError> for DbError {
    fn from(e: HashError) -> Self {
        DbError::Hash(e)
    }
}

impl From<ObjError> for DbError {
    fn from(e: ObjError) -> Self {
        DbError::Obj(e)
    }
}
