//! # The compressed final proof's prover

use alloc::vec::Vec;

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
use pgl_arith::D;

use super::{CompressedFinalProof, RunPart};
use crate::compress::{self, CompressError, Phases, ProverKey, Run};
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
        let schedules = self.verification_key().schedules();
        let blocks = self.verification_key().blocks();
        if !runs.is_empty() && runs.iter().all(|(ivc, steps)| *steps == 1 && ivc.setup().is_direct_fresh()) {
            let direct_cols: Vec<_> = runs.iter().map(|(ivc, _)| ivc.setup().direct_cols()).collect();
            return compress::place_direct_fresh_runs_for(&direct_cols, schedules);
        }
        let cells: Vec<_> = runs.iter().map(|&(ivc, steps)| {
            (blocks, (steps >= 2).then(|| ivc.lane_key().shape().norm_bound(steps - 1)))
        }).collect();
        compress::place_runs_for(&cells, schedules)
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
    let mut phases = Phases::start("prover");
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
        phases.end("the last fresh instances");
        let sources: Vec<_> = instances.iter().map(|instance| compress::prover::Source::Field(instance.z_priv())).collect();
        let argument = compress::prover::commit(key, layout, &sources)?.prove_fresh_only(&statements, instances)?;
        return Ok(CompressedFinalProof { runs: parts, argument });
    }
    let mut groups = Vec::new();
    let mut offset = 0;
    while offset < runs.len() {
        let (setup, backend) = runs[offset].1.fresh_context();
        let cpu = backend.reference_cpu();
        // Bound the number of simultaneous masked accumulators even in a large batch.
        let width = runs[offset..].iter().take(crate::support::backend::MAX_COMMIT_BATCH).take_while(|(_, run)| {
            let (other, other_backend) = run.fresh_context();
            cpu.zip(other_backend.reference_cpu()).is_some_and(|(a, b)| core::ptr::eq(a, b)) && setup.key().shares_prepared_columns(other.key())
        }).count().max(1);
        groups.push(offset..offset + width);
        offset += width;
    }
    let prefix_batch = (2..=crate::support::backend::MAX_COMMIT_BATCH).contains(&runs.len())
        && runs[..runs.len() - 1].iter().all(|(_, run)| runs[0].1.fresh_context().0.key().shares_prepared_columns(run.fresh_context().0.key()));
    if std::env::var_os("PGL_OVERLAP_W").is_some()
        && prefix_batch
        && runs.iter().all(|(_, run)| run.steps() == 1 && run.fresh_context().1.reference_cpu().is_some())
    {
        let mut jobs = Vec::with_capacity(runs.len());
        let mut states = Vec::new();
        for (ivc, run) in runs.iter_mut() {
            let (setup, backend) = run.fresh_context();
            let z = run.take_assignment().ok_or(CompressError::Statement("a run of no steps has no final proof"))?;
            if setup.verifier_key().pp() != ivc.lane_key().pp() {
                return Err(CompressError::Statement("a run is not of its key's assembly"));
            }
            states.push(run.accumulator().clone());
            jobs.push((setup, backend, z));
        }
        let last_index = runs.len() - 1;
        let (prefix_setup, prefix_backend) = runs[0].1.fresh_context();
        let (last_setup, last_backend) = runs[last_index].1.fresh_context();
        let failed = |_| CompressError::Statement("the backend failed on a run's last fresh instance");
        let (setup, backend, z) = jobs.pop().expect("nonempty create batch");
        let compact = !key.requires_metal()
            && cfg!(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))
            && std::env::var_os("PGL_COMPACT_INPUTS").is_some()
            && std::env::var_os("PGL_OVERLAP_CLAIMS").is_some()
            && prefix_setup.key().shares_prepared_columns(last_setup.key())
            && layout.tables().next().is_none();
        let mut packed = compact.then(|| alloc::vec![0i8;layout.witness_len]);
        let mut extents = Vec::with_capacity(runs.len());
        let direct = std::env::var_os("PGL_DIRECT_INPUTS").is_some()
            && packed.is_some()
            && runs.iter().all(|(_, r)| r.fresh_context().0.layout().packed_offsets().is_some());
        let instances = if direct {
            let mut instances = Vec::new();
            let digits = packed.as_mut().expect("compact source");
            for ((setup, backend, z), cells) in jobs.into_iter().chain(core::iter::once((setup, backend, z))).zip(&layout.cells) {
                let (instance, len) = LaneFresh::prepare_signed(setup, backend, z, &mut digits[cells.witness.range()]).map_err(failed)?;
                extents.push(len);
                instances.push(instance);
            }
            instances
        } else {
            std::thread::scope(|scope| {
                let last = scope.spawn(move || LaneFresh::prepare(setup, backend, z, |_| Ok(())).map(|(instance, ())| instance));
                let mut result = Vec::new();
                for (setup, backend, z) in jobs {
                    let mut instance = LaneFresh::prepare(setup, backend, z, |_| Ok(())).map_err(failed)?.0;
                    if let Some(block) = packed.as_mut() {
                        extents.push(instance.move_ternary_digits(&mut block[layout.cells[result.len()].witness.range()])?);
                    }
                    result.push(instance);
                }
                let mut last = last.join().expect("worker panicked").map_err(failed)?;
                if let Some(block) = packed.as_mut() {
                    extents.push(last.move_ternary_digits(&mut block[layout.cells[result.len()].witness.range()])?);
                }
                result.push(last);
                Ok::<_, CompressError>(result)
            })?
        };
        phases.end("fresh assignments encoded");
        let encoded: Vec<_> = instances.iter().map(|ins| ins.witness()).collect();
        let early_rows = Vec::new();
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        let mut early_rows = early_rows;
        let (committed, rows) = if let Some(packed) = packed {
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            {
                let packed = alloc::sync::Arc::new(packed);
                let slices: Vec<_> = layout.cells.iter().zip(&extents).map(|(c, &n)| &packed[c.witness.offset..c.witness.offset + n * D]).collect();
                let fixed = runs.iter().map(|(_, run)| run.fixed_tiles()).collect::<Option<Vec<_>>>();
                let (rows, committed) = std::thread::scope(|scope| {
                    let handle = scope.spawn(|| {
                        crate::support::backend::with_dit(|| {
                            prefix_backend.reference_cpu().unwrap().commit_digit_batch(prefix_setup.key(), &slices, fixed.as_deref())
                        })
                    });
                    let committed = compress::prover::commit_compact(key, layout, alloc::sync::Arc::clone(&packed), extents);
                    if committed.is_ok()
                        && let Some(count) = std::env::var("PGL_EARLY_FRESH_ROWS").ok().and_then(|s| s.parse::<usize>().ok())
                    {
                        let clock = std::time::Instant::now();
                        early_rows = instances.iter().take(count).map(|instance| instance.prepare_rows(10)).collect();
                        std::eprintln!("EARLY_FRESH_ROWS count={} us={}", early_rows.iter().flatten().count(), clock.elapsed().as_micros());
                    }
                    (handle.join().expect("masked commitment worker panicked"), committed)
                });
                (committed?, rows)
            }
            #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
            {
                let _ = packed;
                unreachable!()
            }
        } else {
            std::thread::scope(|scope| {
                let split = std::env::var_os("PGL_COMMIT_POOLS").is_some();
                let mut single_cpu = last_backend.reference_cpu().unwrap().for_compression(key.requires_metal());
                if split {
                    single_cpu = single_cpu.limited_threads(8);
                }
                let together = std::env::var_os("PGL_FIVE_GPU").is_some() && prefix_setup.key().shares_prepared_columns(last_setup.key());
                let prefix = if together { encoded.as_slice() } else { &encoded[..last_index] };
                let batch = scope
                    .spawn(move || crate::support::backend::with_dit(|| prefix_backend.reference_cpu().unwrap().for_compression(key.requires_metal()).commit_batch(prefix_setup.key(), prefix)));
                let last = &encoded[last_index..];
                let single = (!together).then(|| scope.spawn(move || crate::support::backend::with_dit(|| single_cpu.commit_batch(last_setup.key(), last))));
                let make_w = || {
                    let sources: Vec<_> = encoded.iter().map(|w| compress::prover::Source::Host(w)).collect();
                    compress::prover::commit(key, layout, &sources)
                };
                let committed = if split {
                    static W_POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
                    W_POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(6).build().expect("W commitment pool")).install(make_w)?
                } else {
                    make_w()?
                };
                let mut rows = batch.join().expect("WASM commitment worker panicked");
                if let Some(single) = single {
                    rows.extend(single.join().expect("interleaving commitment worker panicked"));
                }
                Ok::<_, CompressError>((committed, rows))
            })?
        };
        let mut parts = Vec::new();
        let mut public = Vec::new();
        for ((((ivc, _), acc), instance), rows) in runs.iter().zip(states).zip(&instances).zip(rows) {
            let fresh = crate::support::prover::commitment(ivc.lane_key(), rows).map_err(failed)?;
            let input_state = instance.public()[..ivc.lane_key().shape().state_width()].to_vec();
            parts.push(RunPart { running: acc, fresh: Some(fresh), input_state });
            public.push(instance.public().to_vec());
        }
        let statements = runs
            .iter()
            .zip(&parts)
            .zip(&public)
            .map(|(((ivc, run), part), state)| Run::new(ivc, run.steps(), &part.running, part.fresh.as_ref().expect("prepared fresh commitment").elements(), state))
            .collect::<Result<Vec<_>, _>>()?;
        let witnesses = instances.into_iter().map(|instance| PreparedRun { carried: None, instance }).collect();
        phases.end("every Ajtai commitment and W ready");
        let argument = committed.prove_prepared(&statements, witnesses, early_rows)?;
        return Ok(CompressedFinalProof { runs: parts, argument });
    }
    macro_rules! prepare {
        ($group:expr) => {{
        let group: &mut [(&LaneIvcKey, CompressRun<'_, '_>)] = $group;
        (|| {
        let width = group.len();
        let (setup, backend) = group[0].1.fresh_context();
        let cpu = backend.reference_cpu();
        let mut held = Vec::with_capacity(width);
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
            let rows = crate::support::backend::with_dit(|| cpu.expect("only the CPU batches prepared commitments").for_compression(key.requires_metal()).commit_batch(setup.key(), &witnesses));
            for ((setup, running, instance), rows) in batch.into_iter().zip(rows) {
                let fresh = crate::support::prover::commitment(setup.verifier_key(), rows).map_err(|_| CompressError::Statement("the backend failed on a run's last fresh instance"))?;
                let input_state = instance.public()[..setup.verifier_key().shape().state_width()].to_vec();
                held.push((RunPart { running, fresh: Some(fresh), input_state }, instance));
            }
        }
        Ok::<_, CompressError>(held)
        })()
        }};
    }
    let mut held = Vec::with_capacity(runs.len());
    if std::env::var_os("PGL_OVERLAP_GROUPS").is_some() && groups.len() == 2 && groups[0].len() > 1 && groups[1].len() == 1 {
        let (first_slice, second_slice) = runs.split_at_mut(groups[1].start);
        let (ivc, last) = &mut second_slice[0];
        let (setup, backend) = last.fresh_context();
        let z = last.take_assignment().ok_or(CompressError::Statement("a run of no steps has no final proof"))?;
        if setup.verifier_key().pp() != ivc.lane_key().pp() {
            return Err(CompressError::Statement("a run is not of its key's assembly"));
        }
        let running = last.accumulator().clone();
        std::thread::scope(|scope| {
            let other = scope.spawn(move || LaneFresh::new(setup, backend, z));
            held.extend(prepare!(first_slice)?);
            let (instance, fresh) = other
                .join()
                .expect("fresh preparation worker panicked")
                .map_err(|_| CompressError::Statement("the backend failed on a run's last fresh instance"))?;
            let input_state = instance.public()[..setup.verifier_key().shape().state_width()].to_vec();
            held.push((RunPart { running, fresh: Some(fresh), input_state }, instance));
            Ok::<_, CompressError>(())
        })?;
    } else {
        for group in groups {
            held.extend(prepare!(&mut runs[group])?);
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
    phases.end("the last fresh instances");
    let layout = compress::layout_for(&statements, key.verification_key())?;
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
    let argument = committed.prove_prepared(&statements, witnesses, Vec::new())?;
    Ok(CompressedFinalProof { runs: parts.into_iter().map(|(part, _)| part).collect(), argument })
}
