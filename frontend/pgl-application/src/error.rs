//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/circuit.rs`
//! (Apache-2.0; see `NOTICE`), with the variant that `nebula` returns. The others belonged to the
//! old prover.

/// Why an application's rows or its `live::circuit` cannot be built.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid compiled circuit: {0}")]
    Circuit(&'static str),
}
