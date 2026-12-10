use super::*;

/// Linked create format version 1. The joint argument covers two pieces of each of two WASM runs,
/// in run order, and then the interleaving. The public claims cover the three complete runs.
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
    /// Prove a linked create of two WASM runs and the interleaving under the loaded application
    /// circuits using five one-step IVC statements.
    pub fn prove_pieces(&self, wasm: &[Vec<Segment>], interleaving: &[Segment]) -> Result<PiecewiseProof, LiveError> {
        if wasm.len() != 2 {
            return Err(LiveError::Input("linked create requires two WASM runs"));
        }
        let il = &self.verifier.interleaving;
        check_shape(interleaving.len() as u64, &il.geometry, il.n, 1)?;
        let (proof, midpoints) = self.prove_format(wasm, interleaving, CreateFormat::Linked)?;
        Ok(PiecewiseProof { joint: proof.joint, runs: proof.runs, midpoints, timings: proof.timings })
    }
}

impl CreateVerifier {
    /// Check the three full-run claims against their trusted starts and the five ordered IVC
    /// statements, and return the verified claims, as [`CreateVerifier::verify`] does.
    pub fn verify_pieces<'a>(&'a self, wasm: &'a [RunStart], interleaving: &'a RunStart, proof: &'a PiecewiseProof) -> Result<VerifiedRuns<'a>, LiveError> {
        let time = Instant::now();
        if wasm.len() != 2 {
            return Err(LiveError::Input("linked create requires two WASM runs"));
        }
        if proof.midpoints.len() != 2 {
            return Err(LiveError::Input("linked create requires two WASM midpoints"));
        }
        let runs = self.runs(wasm, interleaving, &proof.runs)?;
        for (run, steps) in runs.iter().zip([2, 2, 1]) {
            if run.claim.steps != steps {
                return Err(LiveError::Input("linked create has the wrong logical step count"));
            }
            check_shape(run.claim.segments, run.start.plan.geometry(), run.circuit.n, steps)?;
        }
        check_claims(&runs)?;
        let mut statements = Vec::with_capacity(5);
        for (run, midpoint) in runs[..2].iter().zip(&proof.midpoints) {
            let key = &run.circuit.key;
            statements.push(RunStatement { key, steps: 1, z0: &run.claim.z0, zn: midpoint });
            statements.push(RunStatement { key, steps: 1, z0: midpoint, zn: &run.claim.zn });
        }
        statements.push(runs[2].statement());
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint).map_err(LiveError::Proof)?;
        Ok(VerifiedRuns::new(runs, VerifyTimings { joint: time.elapsed(), standalone: Vec::new() }))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/linked_create.rs"]
mod tests;
