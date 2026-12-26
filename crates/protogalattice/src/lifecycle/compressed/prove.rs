//! # The compressed final proof's prover

use alloc::vec::Vec;

use super::{CompressedFinalProof, RunPart};
use crate::compress::{self, CompressError, ProverKey, Run};
use crate::compress::layout::Layout;
use crate::compress::prover::PreparedRun;
use crate::folding::LaneFresh;
use crate::lifecycle::run::CompressRun;
use crate::lifecycle::{LaneIvc, LaneIvcKey};

impl ProverKey {
    /// Check whether the planned lane keys and step counts can share a compression row.
    /// Supply a nonempty batch in the same order as [`compress_lane_ivc`]. Incompatible
    /// protocols or step counts give `Statement`. An empty batch or insufficient capacity
    /// gives `Layout`.
    pub fn check_lane_layout(&self, runs: &[(&LaneIvcKey, u32)]) -> Result<(), CompressError> {
        self.lane_layout(runs).map(drop)
    }

    fn lane_layout(&self, runs: &[(&LaneIvcKey, u32)]) -> Result<Layout, CompressError> {
        if let Some((first, _)) = runs.first()
            && runs.iter().any(|(ivc, _)| ivc.lane_key().protocol() != first.lane_key().protocol())
        {
            return Err(CompressError::Statement("all runs must use the same lane protocol"));
        }
        for &(ivc, steps) in runs {
            if steps == 0 {
                return Err(CompressError::Statement("a run of no steps has no final proof"));
            }
            if steps > ivc.lane_key().shape().max_folds() {
                return Err(CompressError::Statement("a run exceeds the fold limit"));
            }
        }
        let blocks = self.verification_key().blocks();
        if !runs.is_empty() && runs.iter().all(|(ivc, steps)| *steps == 1 && ivc.setup().is_direct_fresh()) {
            let direct_cols: Vec<_> = runs.iter().map(|(ivc, _)| ivc.setup().direct_cols()).collect();
            return compress::place_direct_fresh_runs(&direct_cols, blocks);
        }
        let cells: Vec<_> = runs.iter().map(|&(ivc, steps)| {
            (blocks, (steps >= 2).then(|| ivc.lane_key().shape().norm_bound(steps - 1)))
        }).collect();
        compress::place_runs(&cells, blocks)
    }
}

/// The compressed final proof of `runs`, each its key and the run before its last fold, under
/// `key`. The runs share one argument (DR-028, section 1), which commits each run's `U_n`'s witness
/// as its backend holds it and its last assignment's `w₁`, runs each fresh sum-check after `W`'s
/// commitment, and names the running claims' values from the claims each run carried. The runs are
/// as they were: each can go on, `finish`, or be compressed again. At v1 a key and every run have
/// `2^19` blocks, and the error is at most `2^−120` for up to 64 runs (`v1_error_128`). Direct
/// one-step batches must fit a pinned row after packing. The general layout holds 32 fresh
/// claims alone or 31 claims including up to 8 running claims. Use [`ProverKey::check_lane_layout`]
/// to check capacity before generating any witnesses.
pub fn compress_lane_ivc(key: &ProverKey, runs: &[(&LaneIvcKey, &LaneIvc<'_>)]) -> Result<CompressedFinalProof, CompressError> {
    let mut runs: Vec<_> = runs.iter().map(|&(k, run)| (k, CompressRun::borrowed(run))).collect();
    compress_final(key, &mut runs)
}

pub fn compress_finished_runs(key: &ProverKey, runs: Vec<(&LaneIvcKey, LaneIvc<'_>)>) -> Result<CompressedFinalProof, CompressError> {
    let mut runs: Vec<_> = runs.into_iter().map(|(k, run)| (k, CompressRun::owned(run))).collect();
    compress_final(key, &mut runs)
}

fn compress_final(
    key: &ProverKey,
    runs: &mut [(&LaneIvcKey, CompressRun<'_, '_>)],
) -> Result<CompressedFinalProof, CompressError> {
    let counts: Vec<_> = runs.iter().map(|(ivc, run)| (*ivc, run.steps())).collect();
    let layout = key.lane_layout(&counts)?;
    if layout.chunk_vars > 0 {
        let failed = |_| CompressError::Statement("the backend failed on a run's last fresh instance");
        let mut prepared_inputs = Vec::with_capacity(runs.len());
        let mut states = Vec::with_capacity(runs.len());
        for (ivc, run) in runs.iter_mut() {
            let (setup, _) = run.fresh_context();
            let z = run.take_assignment().ok_or(CompressError::Statement("a run of no steps has no final proof"))?;
            if setup.verifier_key().pp() != ivc.lane_key().pp() {
                return Err(CompressError::Statement("a run is not of its key's assembly"));
            }
            prepared_inputs.push((setup, z));
            states.push((setup, run.accumulator().clone()));
        }
        let instances: Vec<_> = crate::compress::akita::on_large_stacks(|| {
            use rayon::prelude::*;
            prepared_inputs
                .into_par_iter()
                .map(|(setup, z)| crate::folding::sumcheck::direct::DirectFresh::new(setup, z).map_err(failed))
                .collect::<Result<Vec<_>, CompressError>>()
        })?;
        let (parts, publics): (Vec<_>, Vec<_>) = states
            .into_iter()
            .zip(&instances)
            .map(|((setup, running), instance)| {
                let public = instance.public().to_vec();
                let input_state = public[..setup.verifier_key().shape().state_width()].to_vec();
                (RunPart { running, fresh: None, input_state }, public)
            })
            .unzip();
        let statements = runs
            .iter()
            .zip(&parts)
            .zip(&publics)
            .map(|(((ivc, run), part), public)| Run::new(ivc, run.steps(), &part.running, &[], public))
            .collect::<Result<Vec<_>, _>>()?;
        let sources: Vec<_> = instances.iter().map(|instance| compress::prover::Source::Field(instance.z_priv())).collect();
        let argument = compress::prover::commit(key, layout, &sources)?.prove_fresh_only(&statements, instances)?;
        return Ok(CompressedFinalProof { runs: parts, argument });
    }
    let mut held = Vec::with_capacity(runs.len());
    let mut offset = 0;
    while offset < runs.len() {
        let (setup, backend) = runs[offset].1.fresh_context();
        let cpu = backend.reference_cpu();
        let width = runs[offset..].iter().take(crate::support::backend::MAX_COMMIT_BATCH).take_while(|(_, run)| {
            let (other, other_backend) = run.fresh_context();
            cpu.zip(other_backend.reference_cpu()).is_some_and(|(a, b)| core::ptr::eq(a, b)) && setup.key().shares_prepared_columns(other.key())
        }).count().max(1);
        let group = &mut runs[offset..offset + width];
        offset += width;
        let mut batch = Vec::new();
        for (ivc, run) in group.iter_mut() {
            let (setup, backend) = run.fresh_context();
            let z = run.take_assignment().ok_or(CompressError::Statement("a run of no steps has no final proof"))?;
            if setup.verifier_key().pp() != ivc.lane_key().pp() {
                return Err(CompressError::Statement("a run is not of its key's assembly"));
            }
            let failed = |_| CompressError::Statement("the backend failed on a run's last fresh instance");
            if width == 1 {
                let (instance, fresh) = LaneFresh::new(setup, backend, z).map_err(failed)?;
                let input_state = instance.public()[..setup.verifier_key().shape().state_width()].to_vec();
                held.push((RunPart { running: run.accumulator().clone(), fresh: Some(fresh), input_state }, instance));
            } else {
                let (instance, ()) = LaneFresh::prepare(setup, backend, z, |_| Ok(())).map_err(failed)?;
                batch.push((setup, run.accumulator().clone(), instance));
            }
        }
        if !batch.is_empty() {
            let witnesses: Vec<_> = batch.iter().map(|(_, _, instance)| instance.witness()).collect();
            let rows = crate::support::backend::with_dit(|| cpu.expect("only the CPU batches prepared commitments").commit_batch(setup.key(), &witnesses));
            for ((setup, running, instance), rows) in batch.into_iter().zip(rows) {
                let fresh = crate::support::prover::commitment(setup.verifier_key(), rows).map_err(|_| CompressError::Statement("the backend failed on a run's last fresh instance"))?;
                let input_state = instance.public()[..setup.verifier_key().shape().state_width()].to_vec();
                held.push((RunPart { running, fresh: Some(fresh), input_state }, instance));
            }
        }
    }
    let (parts, instances): (Vec<_>, Vec<_>) = held
        .into_iter()
        .map(|(part, instance)| {
            let public = instance.public().to_vec();
            ((part, public), instance)
        })
        .unzip();
    let statements = runs
        .iter()
        .zip(&parts)
        .map(|((ivc, run), (part, public))| Run::new(ivc, run.steps(), &part.running, part.fresh.as_ref().expect("prepared fresh commitment").elements(), public))
        .collect::<Result<Vec<_>, _>>()?;
    let layout = compress::layout(&statements, key.verification_key().blocks())?;
    let committed = {
        let running = statements.iter().enumerate().filter_map(|(i, run)| {
            run.running()?;
            Some(compress::prover::Source::Resident(runs[i].1.resident_witness(), run.setup().live_elements()))
        });
        let sources: Vec<compress::prover::Source<'_>> = running
            .chain(instances.iter().map(|instance| compress::prover::Source::Host(instance.witness())))
            .collect();
        compress::prover::commit(key, layout, &sources)?
    };
    for (_, run) in runs.iter_mut() {
        run.drop_resident_witness();
    }
    let witnesses = runs
        .iter()
        .zip(instances)
        .map(|((_, run), instance)| PreparedRun { carried: (run.steps() >= 2).then(|| run.claims()), instance })
        .collect();
    let argument = committed.prove_prepared(&statements, witnesses)?;
    Ok(CompressedFinalProof { runs: parts.into_iter().map(|(part, _)| part).collect(), argument })
}
