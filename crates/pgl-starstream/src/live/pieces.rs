use super::*;
use protogalattice::RunStatement;

use crate::transaction::check_transaction;

/// Linked create format version 2 (Lean's `RunWire.linkedStatements`). The joint argument covers
/// eight IVC statements: the coordinator's two step pieces and its close, the UTXO's two step
/// pieces and its close, then the interleaving's step run and its close. The public claims cover
/// the three whole runs.
#[derive(Clone, Debug)]
pub struct PiecewiseProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub midpoints: Vec<[Fq; 4]>,
    pub timings: ProveTimings,
}

impl PiecewiseProof {
    pub const VERSION: u8 = 2;
}

fn check_roles<T>(wasm: &[(Coroutine, T)]) -> Result<(), LiveError> {
    match wasm {
        [(a @ Coroutine::Coord(_), _), (b @ Coroutine::Utxo(_), _)] if a.packed().is_some() && b.packed().is_some() => Ok(()),
        _ => Err(LiveError::Input("linked create requires a coordinator followed by a UTXO")),
    }
}

impl CreateContext {
    /// Prove a linked create under the loaded application circuits: eight IVC statements, each WASM
    /// run's two step pieces and its close, then the interleaving's step run and its close.
    pub fn prove_pieces(&self, wasm: &[(Coroutine, Run)], interleaving: &Run) -> Result<PiecewiseProof, LiveError> {
        check_roles(wasm)?;
        let (proof, midpoints) = self.prove_format(wasm, interleaving, CreateFormat::Linked)?;
        Ok(PiecewiseProof { joint: proof.joint, runs: proof.runs, midpoints, timings: proof.timings })
    }
}

impl CreateVerifier {
    /// Check the ledger statement, the three whole-run claims and the eight ordered IVC statements
    /// (Lean's `RunWire.linkedStatements`): the WASM step runs of two IVC steps, each split at its
    /// midpoint, and the interleaving's of one.
    pub fn verify_pieces(
        &self, statement: &TransactionStatement, wasm: &[(Coroutine, RunStart)], interleaving: &RunStart, proof: &PiecewiseProof,
    ) -> Result<(), LiveError> {
        check_roles(wasm)?;
        if proof.midpoints.len() != 2 {
            return Err(LiveError::Input("linked create requires two WASM midpoints"));
        }
        let runs = self.transaction_runs(wasm, interleaving, &proof.runs)?;
        check_steps(runs.wasm.iter().map(|(_, r)| r.run.steps).chain([runs.interleaving.run.steps]))?;
        check_transaction(statement, &runs).map_err(LiveError::Transaction)?;
        let mut statements = Vec::with_capacity(8);
        for ((_, run), midpoint) in runs.wasm.iter().zip(&proof.midpoints) {
            let [_, close] = run.statements();
            statements.push(RunStatement { key: run.key, steps: 1, z0: &run.run.z0, zn: midpoint });
            statements.push(RunStatement { key: run.key, steps: 1, z0: midpoint, zn: &run.run.zn });
            statements.push(close);
        }
        statements.extend(runs.interleaving.statements());
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint)
            .map_err(|reason| LiveError::Transaction(TransactionReject::Proof(reason)))
    }
}

/// The linked create's step runs: two IVC steps for each WASM run and one for the interleaving
/// (Lean's `Create.LinkedChecked`).
fn check_steps(steps: impl Iterator<Item = u32>) -> Result<(), LiveError> {
    if steps.collect::<Vec<_>>() != [2, 2, 1] {
        return Err(LiveError::Input("linked create has the wrong logical step count"));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/linked_create.rs"]
mod tests;
