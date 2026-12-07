use super::*;
use crate::transaction::check_transaction;

/// Linked create format version 1. The joint argument covers two coordinator pieces, two UTXO
/// pieces and the interleaving, in that order. The public claims cover the three complete runs.
#[derive(Clone, Debug)]
pub struct PiecewiseProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub midpoints: Vec<[Fq; 4]>,
    pub timings: ProveTimings,
}

impl PiecewiseProof {
    pub const VERSION: u8 = 1;
}

fn check_roles<T>(wasm: &[(Coroutine, T)]) -> Result<(), LiveError> {
    match wasm {
        [(a @ Coroutine::Coord(_), _), (b @ Coroutine::Utxo(_), _)] if a.packed().is_some() && b.packed().is_some() => Ok(()),
        _ => Err(LiveError::Input("linked create requires a coordinator followed by a UTXO")),
    }
}

pub(super) fn check_shape(segments: u64, geometry: &MemoryGeometry, n: usize, steps: u32) -> Result<(), LiveError> {
    let valid = match steps {
        2 => n == 1 && geometry.n == 2,
        1 => n > 0 && n == geometry.n,
        _ => false,
    };
    if segments != 1 || !valid {
        return Err(LiveError::Input("linked create requires two two-step WASM segments and one single-block interleaving segment"));
    }
    Ok(())
}

impl CreateContext {
    /// Prove a linked create under the loaded application circuits using five one-step IVC statements.
    pub fn prove_pieces(&self, wasm: &[(Coroutine, Vec<Segment>)], interleaving: &[Segment]) -> Result<PiecewiseProof, LiveError> {
        check_roles(wasm)?;
        let il = &self.verifier.interleaving;
        check_shape(interleaving.len() as u64, &il.geometry, il.n, 1)?;
        let (proof, midpoints) = self.prove_format(wasm, interleaving, CreateFormat::Linked)?;
        Ok(PiecewiseProof { joint: proof.joint, runs: proof.runs, midpoints, timings: proof.timings })
    }
}

impl CreateVerifier {
    /// Check the ledger statement, the three full-run claims and the five ordered IVC statements.
    pub fn verify_pieces(
        &self, statement: &TransactionStatement, wasm: &[(Coroutine, RunStart)], interleaving: &RunStart, proof: &PiecewiseProof,
    ) -> Result<(), LiveError> {
        check_roles(wasm)?;
        if proof.midpoints.len() != 2 {
            return Err(LiveError::Input("linked create requires two WASM midpoints"));
        }
        let runs = self.transaction_runs(wasm, interleaving, &proof.runs)?;
        for (run, steps) in runs.wasm.iter().map(|(_, r)| (r, 2)).chain([(&runs.interleaving, 1)]) {
            if run.steps != steps {
                return Err(LiveError::Input("linked create has the wrong logical step count"));
            }
            check_shape(run.claim.segments, run.plan.geometry(), run.n, steps)?;
        }
        check_transaction(statement, &runs).map_err(LiveError::Transaction)?;
        let mut statements = Vec::with_capacity(5);
        for ((_, run), midpoint) in runs.wasm.iter().zip(&proof.midpoints) {
            statements.push(RunStatement { key: run.key, steps: 1, z0: run.z0, zn: midpoint });
            statements.push(RunStatement { key: run.key, steps: 1, z0: midpoint, zn: run.zn });
        }
        let il = &runs.interleaving;
        statements.push(RunStatement { key: il.key, steps: 1, z0: il.z0, zn: il.zn });
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint)
            .map_err(|reason| LiveError::Transaction(TransactionReject::Proof(reason)))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/linked_create.rs"]
mod tests;
