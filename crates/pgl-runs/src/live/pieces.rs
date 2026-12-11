use super::*;

/// Linked create format version 1. The joint argument covers two pieces of each WASM run,
/// in run order, and then the interleaving. The public claims cover all complete runs.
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
        return Err(LiveError::Input("linked create requires one two-step segment per WASM run and one single-block interleaving segment"));
    }
    Ok(())
}

impl CreateContext {
    /// Prove two linked pieces per WASM run, in order, followed by the interleaving.
    pub fn prove_pieces(&self, wasm: &[Vec<Segment>], interleaving: &[Segment]) -> Result<PiecewiseProof, LiveError> {
        let il = &self.verifier.interleaving;
        check_shape(interleaving.len() as u64, &il.geometry, il.n, 1)?;
        let (proof, midpoints) = self.prove_format(wasm, interleaving, CreateFormat::Linked)?;
        Ok(PiecewiseProof { joint: proof.joint, runs: proof.runs, midpoints, timings: proof.timings })
    }
}

impl CreateVerifier {
    /// Verify every full-run claim against its trusted start and the ordered piece statements.
    pub fn verify_pieces<'a>(&'a self, wasm: &'a [RunStart], interleaving: &'a RunStart, proof: &'a PiecewiseProof) -> Result<VerifiedRuns<'a>, LiveError> {
        let time = Instant::now();
        if proof.midpoints.len() != wasm.len() {
            return Err(LiveError::Input("expected one midpoint per WASM run"));
        }
        let runs = self.runs(wasm, interleaving, &proof.runs)?;
        for (run, steps) in runs.iter().zip(std::iter::repeat_n(2, wasm.len()).chain([1])) {
            if run.claim.steps != steps {
                return Err(LiveError::Input("linked create has the wrong logical step count"));
            }
            check_shape(run.claim.segments, run.start.plan.geometry(), run.circuit.n, steps)?;
        }
        check_claims(&runs)?;
        let mut statements = Vec::with_capacity(2 * wasm.len() + 1);
        for (run, midpoint) in runs[..wasm.len()].iter().zip(&proof.midpoints) {
            let key = &run.circuit.key;
            statements.push(RunStatement { key, steps: 1, z0: &run.claim.z0, zn: midpoint });
            statements.push(RunStatement { key, steps: 1, z0: midpoint, zn: &run.claim.zn });
        }
        statements.push(runs[wasm.len()].statement());
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint).map_err(LiveError::Proof)?;
        Ok(VerifiedRuns::new(runs, VerifyTimings { joint: time.elapsed(), standalone: Vec::new() }))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/linked_create.rs"]
mod tests;
