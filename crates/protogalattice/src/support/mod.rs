//! # What every protocol module shares

#[cfg(feature = "prover")]
pub mod backend;
pub(crate) mod commitment;
pub(crate) mod par;
#[cfg(feature = "prover")]
pub(crate) mod prover;
pub(crate) mod sumcheck;
pub(crate) mod wire;
