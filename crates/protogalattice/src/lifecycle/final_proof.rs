//! # The final proof on the lane cube
//!
//! **The final proof** ([`LaneFinalProof`]) after `n ≥ 1` steps is `U_n`, the last fresh instance's
//! input state, the last fold's bundle (output state, commitment, proof on the lane cube), and the
//! witness of `U_{n+1}`, which v1 reveals (DR-002), up to the elements an assignment's columns reach
//! on the layout ([`LaneSetup::live_elements`](crate::LaneSetup::live_elements)), past which every honest witness is zero. On v1's
//! layout column `c` is on element `c`, so those are as many elements as an assembly fills columns.
//! Bytes: `PGL`, kind 14, version 1, then `U_n`'s words in the digest's order, the input state
//! (`w` words), the bundle's body, and the witness (`encodeVec`). `n` is not stored: the verifier
//! is given it, and `U_n`'s fold index is `n − 1`.

use alloc::vec::Vec;

use pgl_arith::{Fq, Rq, codec};

use super::LaneIvcKey;
use crate::folding::transcript::bundle::Reject;
use crate::folding::{LaneAccumulator, LaneBundle, lane_decide, verify_lane};
use crate::support::wire::{FormatError, Kind, Reader, Writer};

/// Why the IVC verifier rejected (Lean's `StackIVC.IVCReject`, which `LaneIVC.verify` returns):
/// the first of these that applies, in this order. Public data only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IvcReject {
    /// A statement's endpoint widths are invalid for this verifier.
    StateWidth,
    /// A proof with `n = 0`, none with `n ≥ 1`, or `n = 0` with `zn ≠ z0`.
    Steps,
    /// The final proof does not decode exactly under the key.
    Encoding,
    /// The last fresh instance's output state is not `stateHash ⟨key, n, z0, zn, U_n⟩`.
    OutputHash,
    /// The last fold fails the step verifier. Above `L` steps `U_n`'s fold index is `L` or more,
    /// so this is `Reject::IndexAtCap`.
    Step(Reject),
    /// `laneDecide` rejects `U_{n+1}` with the proof's witness at the bound `n · T · (b − 1)`.
    FinalCheck,
}

/// A run's last fold on the lane cube, the part of a final proof before its final check: `U_n`,
/// the last fresh instance's input state and the fold's bundle. [`LaneFinalProof`] adds
/// `U_{n+1}`'s witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LaneLastFold {
    pub(super) running: LaneAccumulator,
    pub(super) input_state: Vec<Fq>,
    pub(super) bundle: LaneBundle,
}

impl LaneLastFold {
    /// `U_n`'s words without the index, the input state, then the bundle's body.
    pub(crate) fn write(&self, w: &mut Writer) {
        w.words(&self.running.words()).words(&self.input_state);
        self.bundle.write(w);
    }

    /// The parts of a run of `n ≥ 1` steps under `key`, whose `U_n` is at fold index `n − 1`.
    pub(crate) fn read(key: &LaneIvcKey, n: u32, r: &mut Reader<'_>) -> Result<LaneLastFold, FormatError> {
        let (k, shape) = (key.lane_key(), key.lane_key().shape());
        let index = n.checked_sub(1).ok_or(FormatError::Invalid)?;
        let instance = k.protocol().read(shape, r)?;
        let running = LaneAccumulator::new(k, index, instance).map_err(|_| FormatError::Invalid)?;
        let input_state = r.words(shape.state_width())?;
        let bundle = LaneBundle::read(k, r)?;
        Ok(LaneLastFold { running, input_state, bundle })
    }

    /// `LaneIVC.verify`'s checks before the final check: the output hash, then the lane step
    /// verifier (`laneFsCheck`) on `(pp, n − 1, U_n, u_n)`. Returns the fold's output, `U_{n+1}`.
    pub(crate) fn verify(&self, key: &LaneIvcKey, n: u32, z0: &[Fq], zn: &[Fq]) -> Result<LaneAccumulator, IvcReject> {
        if self.bundle.output_state() != key.state_hash(n, z0, zn, &self.running) {
            return Err(IvcReject::OutputHash);
        }
        verify_lane(key.lane_key(), &self.running, &self.input_state, &self.bundle).map_err(IvcReject::Step)
    }
}

/// The final proof on the lane cube after `n ≥ 1` steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneFinalProof {
    pub(crate) fold: LaneLastFold,
    pub(super) witness: Vec<Rq>,
}

impl LaneFinalProof {
    /// `U_n`, the accumulator the last fold starts from.
    pub fn running(&self) -> &LaneAccumulator {
        &self.fold.running
    }

    /// The last fresh instance's input state, the state the last fold starts from.
    pub fn input_state(&self) -> &[Fq] {
        &self.fold.input_state
    }

    /// The last fold's bundle.
    pub fn bundle(&self) -> &LaneBundle {
        &self.fold.bundle
    }

    /// `U_{n+1}`'s witness, up to the elements the assembly's columns reach
    /// ([`LaneSetup::live_elements`](crate::LaneSetup::live_elements)).
    pub fn witness(&self) -> &[Rq] {
        &self.witness
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::versioned(Kind::LaneFinalProof, self.fold.running.protocol().version());
        self.fold.write(&mut w);
        // The witness is nearly all of it: room for exactly it, or the bytes double their way
        // there and leave the blocks they outgrew.
        w.reserve(codec::RQ_BYTES * self.witness.len()).rings(&self.witness);
        w.finish()
    }

    /// The inverse of [`LaneFinalProof::to_bytes`], for a run of `n ≥ 1` steps under `key`. The
    /// witness has the elements the assembly's columns reach, which the key's setup records.
    pub fn from_bytes(key: &LaneIvcKey, n: u32, bytes: &[u8]) -> Result<LaneFinalProof, FormatError> {
        let mut r = Reader::versioned(bytes, Kind::LaneFinalProof, key.lane_key().protocol().version())?;
        let fold = LaneLastFold::read(key, n, &mut r)?;
        let witness = r.rings(key.setup.live_elements())?;
        r.end()?;
        Ok(LaneFinalProof { fold, witness })
    }
}

/// Does `proof` show `n` steps of the application from `z0` to `zn` under `key`
/// (`LaneIVC.verify`)? `proof` is `None` exactly when `n = 0`. Lean proves that it accepts exactly
/// what the scheme accepts with `finalCheck` (`verifyAccepts`), every honest run of at most `L`
/// steps (`v1Lane_complete`), and that the scheme is knowledge sound under DR-018's assumptions for
/// every block that fits (`v1Lane_knowledgeSound`), on a key whose assembly is v1's layout
/// ([`LaneAssembly::new`](crate::LaneAssembly::new)). Builds without `prover`, for wasm32.
///
/// `key` is the key of the assembly that the verifier builds from Lean's package and its own copy
/// of the application ([`LaneIvcKey::new`]). Both endpoint states must have the application's
/// width, including when `n = 0`.
///
/// After the output hash it runs the lane step verifier on `(pp, n − 1, U_n, u_n)` and the proof,
/// then `laneDecide` on its output with the proof's witness at `n · T · (b − 1)`.
pub fn verify_lane_ivc(key: &LaneIvcKey, n: u32, z0: &[Fq], zn: &[Fq], proof: Option<&[u8]>) -> Result<(), IvcReject> {
    let width = key.lane_key().shape().state_width();
    if z0.len() != width || zn.len() != width {
        return Err(IvcReject::StateWidth);
    }
    let bytes = match (n, proof) {
        (0, None) if z0 == zn => return Ok(()),
        (1.., Some(bytes)) => bytes,
        _ => return Err(IvcReject::Steps),
    };
    let p = LaneFinalProof::from_bytes(key, n, bytes).map_err(|_| IvcReject::Encoding)?;
    let next = p.fold.verify(key, n, z0, zn)?;
    if !lane_decide(&key.setup, next.instance(), &p.witness, key.lane_key().shape().norm_bound(n)) {
        return Err(IvcReject::FinalCheck);
    }
    Ok(())
}
