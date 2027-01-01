//! # What every step prover shares (`Implementation/CCS/Computation/Field.lean`'s `pubOf`)
//!
//! [`ProveError`], the assignment padded to the shape with its public state, the fresh commitment
//! made public, and a run's witness written out, with which `prover::step` opens and keeps a step. The crossings here are `Reason::PublicState`, the
//! assignment's columns `1..=2w`, `Reason::Commitment`, `A·w₁`, and `Reason::Export` twice, the
//! run's witness for storage and for an IVC's final proof (`tests/ct_boundary.rs`).

#[cfg(feature = "compress")]
pub(crate) mod direct;
pub(crate) mod rounds;
mod step;

#[cfg(feature = "compress")]
pub(crate) use step::{LaneFresh, PreparedFold};
#[cfg(test)]
pub(crate) use step::prove_on;
pub use step::{LaneRunState, decide_lane, prove_lane};

use alloc::boxed::Box;
use alloc::vec::Vec;

use pgl_arith::{Fq, Rq, codec};

use crate::backend::{Assignment, BackendError, Reason, ResidentWitness, Secret, SecretVec};
use crate::folding::transcript::bundle::{Commitment, Reject};
use crate::folding::LaneKey;
use crate::ccs::shape::StepShape;
use crate::support::wire::Writer;

/// Why the prover produced no proof. Never about the witness's values.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProveError {
    /// The accumulator has taken `L` folds, the most it takes (DR-027, "Dropping the refresh").
    AccumulatorFull,
    /// The assignment does not have `LaneSetup::assignment_len` values.
    AssignmentLength { expected: usize, found: usize },
    /// The sum-check's round sum is off in its first round: the assignment does not satisfy the
    /// application, the fresh witness is out of range, or the accumulator's witness does not
    /// satisfy its claim rows.
    RoundSum,
    /// The accumulator or witness given to `resume` does not belong to this setup.
    ForeignState,
    /// The backend refused (too large, a foreign witness) or returned something malformed.
    Backend(BackendError),
    /// The finished proof fails the verifier: a prover or backend bug, never an input error.
    SelfCheck(Reject),
}

impl From<BackendError> for ProveError {
    fn from(e: BackendError) -> ProveError {
        ProveError::Backend(e)
    }
}

/// The assignment padded to the CCS's `2^ℓz` columns, after checking its length against
/// `assignment_len`, and its public state.
pub(crate) fn padded(assignment_len: usize, shape: &StepShape, z: Assignment) -> Result<(Assignment, Vec<Fq>), ProveError> {
    padded_to(assignment_len, shape, z, 1 << shape.ellz())
}

pub(crate) fn padded_to(assignment_len: usize, shape: &StepShape, z: Assignment, columns: usize) -> Result<(Assignment, Vec<Fq>), ProveError> {
    if z.len() != assignment_len {
        return Err(ProveError::AssignmentLength { expected: assignment_len, found: z.len() });
    }
    let z = z.padded(columns);
    let public = public_columns(&z, 2 * shape.state_width());
    Ok((z, public))
}

/// The fresh commitment `A·w₁`, made public for the statement, under the step's key.
pub(crate) fn commitment(key: &LaneKey, cm: SecretVec<Rq>) -> Result<Commitment, ProveError> {
    let cm = cm.declassify(Reason::Commitment);
    Commitment::new(key, cm).map_err(|_| BackendError::WrongLength { what: "commitment" }.into())
}

/// A run's resident witness as bytes (`encodeVec`), for storage: a download from the backend, an
/// entry at a time. This is the prover's secret in plain bytes; store it as such
/// (`Witness::from_bytes` reads it back). If the backend fails partway, the bytes already written
/// are wiped.
pub(crate) fn export_witness(w: &dyn ResidentWitness) -> Result<Vec<u8>, ProveError> {
    let mut out = Writer::raw();
    out.reserve(codec::RQ_BYTES * w.len());
    let read = w.read(&mut |entries| {
        for x in entries {
            out.rings(&[x.declassify(Reason::Export)]);
        }
    });
    if read.is_err() {
        out.wipe();
    }
    read?;
    Ok(out.finish())
}

/// A run's witness, moved out of the backend for an IVC's final proof, which v1 reveals (DR-002).
/// The run ends here and gives up its witness, so a host backend's buffer becomes the proof's
/// (`ResidentWitness::into_host`, then `SecretVec::declassify` in place). A copy would hold the
/// witness twice.
pub(crate) fn into_rings(w: Box<dyn ResidentWitness>) -> Result<Vec<Rq>, ProveError> {
    Ok(w.into_host()?.declassify(Reason::Export))
}

/// The assignment's columns `1..=count`, its public state (`pubOf`), with the zeros that padding
/// puts past its end. Public by definition (DR-014).
fn public_columns(z: &[Secret<Fq>], count: usize) -> Vec<Fq> {
    (1..=count).map(|c| z.get(c).copied().unwrap_or_default().declassify(Reason::PublicState)).collect()
}
