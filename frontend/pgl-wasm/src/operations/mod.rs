//! WASM operation relations: the R1CS for the opcodes that the base relation
//! does not handle (bitwise, compare, shift, mul, counts, div/rem).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/operations/mod.rs`
//! (Apache-2.0; see `NOTICE`).
pub mod r1cs;

pub const OPERATIONS_REGION: &str = "operations";
