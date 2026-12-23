//! # ProtogaLattice v1 arithmetic: F_q, E, R_q, C, the codec and the generic ring
//!
//! Mirrors `formal/ProtogaLattice/Foundations/Ring/Rq/Native.lean`, `Foundations/Ring/Rq/Basic.lean`,
//! `Foundations/Field/Fq2/Basic.lean` and `Implementation/Transcript/Encoding/Bytes.lean`.
//!
//! Every type here is plain data with no secrecy attached. Every arithmetic routine is branchless
//! on values and branches only on indices, so one routine serves the verifier's public data and the
//! prover's kernels on secret data. There is never a "fast" and a "constant-time" copy of the same
//! operation. Functions that are variable time by nature (decoding, `is_challenge`, `==`) are
//! documented as public-input-only. The secret boundary is drawn one layer up, by
//! `protogalattice::Secret`, which implements [`Ring`] by delegating to these types.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod codec;
pub mod e;
pub mod fq;
pub mod ring;
pub mod rq;
pub mod wire;

pub use e::E;
pub use fq::{Fq, Q};
pub use ring::Ring;
pub use rq::{B_C, Challenge, D, DRAW, LOG_SLOTS, Pieces, Products, Rq, U320, spectral};
pub use wire::Wire;
