//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/error.rs`
//! (Apache-2.0; see `NOTICE`), with the errors that the kept constructors and checks return.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CcsError {
    #[error("length mismatch in {context}: expected {expected}, got {got}")]
    Len {
        context: &'static str,
        expected: usize,
        got: usize,
    },

    #[error("relation failed at row {row}: residual is nonzero")]
    RowFail { row: usize },

    #[error("relation error: {0}")]
    Relation(#[from] RelationError),
}

#[derive(Debug, Error)]
pub enum RelationError {
    #[error("invalid structure: matrices are empty or have inconsistent shapes")]
    InvalidStructure,

    #[error("polynomial arity mismatch: poly arity {poly_arity} vs t={t}")]
    PolyArity { poly_arity: usize, t: usize },

    #[error("{0}")]
    Message(String),
}
