//! # The compressed final proof of a transaction's runs on the lane cube (DR-028, sections 1 and 7,
//! amended by DR-033's item 6; DR-030; `Implementation/IVC/Verifier/Final.lean`'s `CompressSetup.game`)
//!
//! A transaction makes several runs, each its own IVC on the lane cube. One compressed final proof
//! covers them, with no last fold, as SuperNeo's compression has none
//! (`crates/nightstream/src/lifecycle/bounded_depth/compression.rs` at `2e4818e`): for each run its
//! `U_n` and its last fresh instance `u_n` (Lean's `RunProof`), and one argument
//! (`crate::compress`) that proves `U_n`'s final check and, by a fresh sum-check on `u_n` after the
//! prover commits `W`, `u_n`'s relation. A client takes each run before its last fold to
//! [`compress_lane_ivc`], then [`CompressedFinalProof::to_bytes`]. A node takes each run's
//! statement ([`RunStatement`]) and the bytes to [`verify_lane_ivc_compressed`], which follows
//! Lean's game: each run's `Pre`, then the argument, whose verifier checks each fresh sum-check
//! and each claim's named values (`Checks`).

mod codec;
#[cfg(feature = "prover")]
mod prove;
mod verify;

use alloc::vec::Vec;

use pgl_arith::{Fq, Rq};

use super::{IvcReject, LaneIvcKey};
use crate::folding::transcript::bundle::Commitment;
use crate::compress::{CompressError, Proof, Run};
use crate::folding::LaneAccumulator;
use crate::support::wire::FormatError;

#[cfg(feature = "prover")]
pub use prove::compress_lane_ivc;
pub use verify::verify_lane_ivc_compressed;

impl<'a> Run<'a> {
    /// The run of `key`'s circuit after `steps` steps: `running` is its `U_n`, whose fold index is
    /// `n − 1`, and `commitment` and `state` its last fresh instance's.
    pub fn new(key: &'a LaneIvcKey, steps: u32, running: &'a LaneAccumulator, commitment: &'a [Rq], state: &'a [Fq]) -> Result<Run<'a>, CompressError> {
        if !running.belongs_to(key.lane_key()) || running.index() + 1 != steps {
            return Err(CompressError::Statement("the accumulator is not the run's U_n"));
        }
        Run::of_setup(key.setup(), steps, running.instance(), commitment, state)
    }
}

/// One run's statement, as a node holds it: the run's key, its steps `n`, and its start and final
/// states. A compressed run has `1 ≤ n ≤ L`: a run of no steps has no final proof.
#[derive(Clone, Copy, Debug)]
pub struct RunStatement<'a> {
    pub key: &'a LaneIvcKey,
    pub steps: u32,
    pub z0: &'a [Fq],
    pub zn: &'a [Fq],
}

/// Why the compressed final verifier rejected: the first of these that applies, in this order.
/// Public data only.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressedReject {
    /// Run `run`'s statement fails `Pre` before the decoding: `StateWidth`, or `Steps` (no steps,
    /// or more than `L`).
    Run { run: usize, reject: IvcReject },
    /// The bytes do not decode exactly under the runs' keys and steps.
    Encoding(FormatError),
    /// The argument refuses the runs or rejects (`compress::verify`): a fresh sum-check or a run's
    /// named values fail their checks, a run or the key is not v1's, or a check of the argument
    /// fails.
    Argument(CompressError),
}

/// A run's part of the compressed final proof (Lean's `RunProof` without the statement): `U_n`,
/// `u_n`'s commitment (omitted in the direct encodings) and input state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RunPart {
    pub(crate) running: LaneAccumulator,
    pub(crate) fresh: Option<Commitment>,
    pub(crate) input_state: Vec<Fq>,
}

/// The runs' parts and one argument for them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedFinalProof {
    pub(crate) runs: Vec<RunPart>,
    pub(crate) argument: Proof,
}
