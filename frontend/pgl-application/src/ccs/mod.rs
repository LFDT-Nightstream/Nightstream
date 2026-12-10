//! The sparse R1CS and CCS relations of the application circuits, their row check and the
//! Poseidon2 permutations, from SuperNeo-deprecated's `neo-ccs` at commit `730c07e9`
//! (`crates/neo-ccs/src/lib.rs`; Apache-2.0, see `NOTICE`).

pub mod crypto;
pub mod error;
pub mod poly;
pub mod r1cs;
pub mod relations;
pub mod sparse;

pub use error::{CcsError, RelationError};
pub use poly::{SparsePoly, Term};
pub use r1cs::sparse_r1cs_to_ccs;
pub use relations::{check_ccs_rowwise_zero, CcsStructure};
pub use sparse::{CcsMatrix, CscMat};
