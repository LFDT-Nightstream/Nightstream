//! # The compressed final proof's verifier

use alloc::vec::Vec;

use pgl_arith::Fq;

use super::{CompressedFinalProof, CompressedReject, RunPart, RunStatement};
use crate::folding::transcript::bundle::Commitment;
use crate::compress::{self, Run, VerificationKey};
use crate::lifecycle::{IvcReject, LaneIvcKey};

impl RunPart {
    /// `u_n`'s public state for the statement `(n, z_0, z_n)` under `key`: the input state, then
    /// `stateHash ⟨key, n, z_0, z_n, U_n⟩`, as `Pre` has it.
    fn state(&self, key: &LaneIvcKey, n: u32, z0: &[Fq], zn: &[Fq]) -> Vec<Fq> {
        let mut state = self.input_state.clone();
        state.extend(key.state_hash(n, z0, zn, &self.running));
        state
    }
}

/// Do the bytes `proof` show each run's statement, under v1's verification key (Lean
/// `CompressSetup.game` in `Implementation/IVC/Verifier/Final.lean`)? For each run, its states' widths and its
/// steps, `1 ≤ n ≤ L`. Then the decoding under the runs' keys and steps, which gives each run's
/// `U_n` and `u_n` with `Pre`'s checks. Then the argument over them. Lean proves this game sound
/// with ideal openings (`LaneFinalSound`), with Akita's under `AkitaKnowledge`
/// (`LaneFinalRealSound`), and complete (`LaneFinalComplete`), and at v1 each run's knowledge for
/// up to 64 runs (`V1LaneFinalKnowledge`). The pinned Akita rows hold up to 32 runs if all have
/// one step. If any run has two or more steps, the rows hold up to 31 claims in total, with at
/// most 8 such runs (`compress::akita`).
pub fn verify_lane_ivc_compressed(key: &VerificationKey, runs: &[RunStatement<'_>], proof: &[u8]) -> Result<(), CompressedReject> {
    let failed = |run, reject| CompressedReject::Run { run, reject };
    for (run, statement) in runs.iter().enumerate() {
        let width = statement.key.lane_key().shape().state_width();
        if statement.z0.len() != width || statement.zn.len() != width {
            return Err(failed(run, IvcReject::StateWidth));
        }
        if statement.steps == 0 || statement.steps > statement.key.lane_key().shape().max_folds() {
            return Err(failed(run, IvcReject::Steps));
        }
    }
    let proof = CompressedFinalProof::from_bytes(runs, proof).map_err(CompressedReject::Encoding)?;
    let states: Vec<Vec<Fq>> = runs.iter().zip(&proof.runs).map(|(statement, part)| part.state(statement.key, statement.steps, statement.z0, statement.zn)).collect();
    let claims = runs
        .iter()
        .zip(&proof.runs)
        .zip(&states)
        .map(|((statement, part), state)| {
            let cm = part.fresh.as_ref().map_or(&[][..], Commitment::elements);
            Run::new(statement.key, statement.steps, &part.running, cm, state)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(CompressedReject::Argument)?;
    compress::verify(key, &claims, &proof.argument).map_err(CompressedReject::Argument)
}
