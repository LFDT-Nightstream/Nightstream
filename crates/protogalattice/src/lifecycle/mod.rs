//! # v1's IVC: recursion over DR-030's step on the lane cube in one slot (DR-030, unit H4;
//! DR-027, "Dropping the refresh"; DR-018, items 1, 5 and 6; `Spec/IVC/Scheme/V1.lean`'s `LaneIVC`)
//!
//! v1 has no refresh, so the IVC has one slot, and the running instance is the lane accumulator
//! itself, in generator form (`crate::folding`). Each step proves a [`LaneAssembly`](crate::LaneAssembly), Lean's `F'` on
//! the lane cube (`vectors/lane_package/`), which checks the previous lane fold, with the
//! application's block attached, on DR-030's span layout (`LaneAssembly::new`). Rust builds no part
//! of `F'`: the prover runs the application,
//! fills `F'`'s input slot (`laneInputVals`, `laneInSlot`), runs Lean's witness program
//! (`crate::circuit::fprime::package`) and proves the assembled CCS with the step prover on the lane cube, which
//! lays each column's digits on its lanes (`encodeLaneC`).
//!
//! **The cap.** An accumulator takes at most `L` folds, and a run of `n` steps takes `n`, the last
//! in the final proof, so a run has at most `L` steps, 64 at v1. The prover refuses step `L + 1`
//! (`IvcError::Full`). The verifier needs no check of its own: the last fold's index is `n − 1`,
//! which the step verifier refuses from `L` on (`Reject::IndexAtCap`), so with it the final check
//! is Lean's `finalCheck`, `n ≤ L` and `laneDecide`.
//!
//! **The compressed final proof** (`compressed`, the `compress` feature; DR-028, amended by
//! DR-033's item 6) has no last fold: it keeps each run's `U_n` and its last fresh instance `u_n`,
//! and one argument proves both of every run (`compress_lane_ivc`, `verify_lane_ivc_compressed`,
//! wire kind 15).

#[cfg(feature = "compress")]
mod compressed;
mod final_proof;
#[cfg(feature = "prover")]
mod run;
mod setup;

#[cfg(all(test, feature = "compress"))]
pub(crate) use compressed::RunPart;
#[cfg(feature = "compress")]
pub use compressed::{CompressedFinalProof, CompressedReject, RunStatement, verify_lane_ivc_compressed, verify_lane_ivc_compressed_key28};
#[cfg(all(feature = "compress", feature = "prover"))]
pub use compressed::{compress_finished_runs, compress_lane_ivc};
#[cfg(feature = "prover")]
use final_proof::LaneLastFold;
pub use final_proof::{IvcReject, LaneFinalProof, verify_lane_ivc};
#[cfg(all(test, feature = "prover"))]
pub(crate) use run::slot_width;
#[cfg(feature = "prover")]
pub use run::{IvcError, LaneIvc};
pub use setup::LaneIvcKey;
pub(crate) use setup::slot_head;
#[cfg(any(test, feature = "prover"))]
pub(crate) use setup::state_hash;
