//! # Applications shipped with the library
//!
//! `poseidon2` is DR-009's: DR-008's permutation as a CCS over F_q, the golden vector's
//! application. `chain` is DR-018's reference application, a Poseidon2 hash chain on the 4
//! elements of the IVC's state, the block that `vectors/lane_package/` assembles with `F'`.
//! `counter` and `inverse` are two more applications on that state, one without private inputs and
//! one with them, which the tests and the transaction example run beside `chain`.

pub mod chain;
pub mod counter;
pub mod inverse;
pub mod poseidon2;
