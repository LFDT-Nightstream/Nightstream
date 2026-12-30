//! The base phase: round 0's tables over `Fq`, bound into the extension phase.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{E, Fq};

use super::extension::{ChunkedExtRun, ExtChunk, ExtPhase, ExtStorage, eval_ext_chunk_sparse};
use super::{RoundShape, finish_round_sums};
use crate::backend::direct::{EXT_CHUNK, LaneMask};
use crate::backend::{Secret, SecretVec};
use crate::backend::merged::{Power, kept};
use crate::support::sumcheck::eq_prefix;

#[inline]
fn ranges_overlap(ranges: &[(usize, usize)], lo: usize, hi: usize) -> bool {
    ranges.iter().any(|&(a, b)| a < hi && b > lo)
}

pub(super) struct BaseChunk {
    pub(super) all_bool: bool,
    pub(super) has_s: bool,
    pub(super) has_s_rows: Option<Vec<bool>>,
    pub(super) mats: Vec<Option<SecretVec<Fq>>>,
}

pub(super) struct BaseRun<'a> {
    pub(super) setup_idx: usize,
    pub(super) f: Vec<Power>,
    pub(super) rows_len: usize,
    pub(super) s_count: usize,
    pub(super) z_priv: &'a [Secret<Fq>],
    pub(super) lane_ranges: &'a [(usize, usize)],
    pub(super) chunks: Vec<BaseChunk>,
}

pub(super) struct BasePhase<'a> {
    pub(super) runs: Vec<BaseRun<'a>>,
    pub(super) setup_lane_ranges: Vec<(&'a [(usize, usize)], usize)>,
    pub(super) betas: Vec<E>,
    pub(super) use_power_rows: bool,
    pub(super) has_lanes: bool,
    pub(super) gamma: E,
    pub(super) alpha: Vec<E>,
    pub(super) rounds: usize,
    pub(super) points: usize,
    pub(super) round0_evals: Option<SecretVec<E>>,
}

impl BasePhase<'_> {
    pub(super) fn bind_to_ext(mut self, r: E) -> ExtPhase {
        use rayon::prelude::*;
        let next_positions = 1usize << (self.rounds - 1);
        let has_lanes = self.has_lanes;
        let use_power_rows = self.use_power_rows;
        let points = self.points;
        let a0 = self.alpha[0];
        let scale = r * a0 + (E::ONE - r) * (E::ONE - a0);
        let need_next_eval = self.rounds > 1;
        let (range3_pts, range4_pts) = if has_lanes { (4.min(points), 5.min(points)) } else { (0, 0) };
        let (gate_pts, low_pts) = if use_power_rows { (8.min(points), 3.min(points)) } else { (points, 0) };
        let stride = range3_pts + range4_pts + gate_pts + low_pts;

        let lane_masks: Vec<(usize, Vec<Option<LaneMask>>)> = self
            .setup_lane_ranges
            .iter()
            .map(|&(ranges, base_z_len)| {
                if !has_lanes || ranges.is_empty() {
                    return (0, Vec::new());
                }
                let half = base_z_len / 2;
                let z_keep = kept(half, next_positions);
                let num_chunks = z_keep.div_ceil(EXT_CHUNK);
                let chunks = (0..num_chunks)
                    .into_par_iter()
                    .with_min_len(4)
                    .map(|ci| {
                        let first = ci * EXT_CHUNK;
                        let clen = (z_keep - first).min(EXT_CHUNK);
                        let live = half.saturating_sub(first).min(clen);
                        if !ranges_overlap(ranges, 2 * first, 2 * (first + live)) {
                            return None;
                        }
                        if live == EXT_CHUNK && ranges.iter().any(|&(a, b)| a <= 2 * first && b >= 2 * (first + live)) {
                            return Some(LaneMask::Full);
                        }
                        let mut mask = vec![E::ZERO; clen];
                        for &(start, end) in ranges {
                            let lo = start.max(2 * first);
                            let hi = end.min(2 * (first + live));
                            if lo >= hi {
                                continue;
                            }
                            if lo % 2 != 0 {
                                mask[lo / 2 - first] = r;
                            }
                            mask[lo.div_ceil(2) - first..hi / 2 - first].fill(E::ONE);
                            if hi % 2 != 0 {
                                mask[hi / 2 - first] = E::ONE - r;
                            }
                        }
                        Some(LaneMask::Dense(mask))
                    })
                    .collect();
                (z_keep, chunks)
            })
            .collect();

        let mut runs_in = core::mem::take(&mut self.runs);
        let f_per_run: Vec<Vec<Power>> = runs_in.iter_mut().map(|run| core::mem::take(&mut run.f)).collect();
        let run_meta: Vec<_> = runs_in
            .iter()
            .map(|run| {
                let rows_half = run.rows_len / 2;
                let rows_keep = kept(rows_half, next_positions);
                let z_keep = lane_masks[run.setup_idx].0;
                (run.setup_idx, run.s_count, rows_keep, z_keep, run.z_priv, run.lane_ranges)
            })
            .collect();

        let eq_tail_next = if need_next_eval {
            let max_pairs = run_meta
                .iter()
                .map(|m| (m.2 / 2).max(m.3 / 2))
                .max()
                .unwrap_or(0);
            eq_prefix(&self.alpha[2..], max_pairs, crate::support::par::threads())
        } else {
            Vec::new()
        };

        let mut chunk_tasks: Vec<(usize, usize, usize, usize, BaseChunk)> = Vec::new();
        for (run_idx, run) in runs_in.into_iter().enumerate() {
            let rows_keep = run_meta[run_idx].2;
            let rows_half = run.rows_len / 2;
            for (ci, chunk) in run.chunks.into_iter().enumerate() {
                let first = ci * EXT_CHUNK;
                let out_len = (rows_keep - first).min(EXT_CHUNK);
                let live = rows_half.saturating_sub(first).min(out_len);
                chunk_tasks.push((run_idx, ci, out_len, live, chunk));
            }
        }

        let betas = &self.betas;
        let mat_results: Vec<(usize, usize, ExtChunk, SecretVec<E>)> = crate::support::par::on_large_stacks(|| {
            chunk_tasks
                .into_par_iter()
                .map(|(run_idx, ci, out_len, live, src)| {
                    crate::backend::with_dit(|| {
                        let out_all_bool = src.all_bool && live == out_len;
                        let out_has_s = src.has_s;
                        let s_count = src.mats.len();
                        let mut dst_mats: Vec<Option<SecretVec<E>>> = Vec::with_capacity(s_count);
                        for (l, src_mat) in src.mats.iter().enumerate() {
                            let needed = if l == 0 {
                                true
                            } else if l <= 2 {
                                !out_all_bool
                            } else if l == 3 && use_power_rows {
                                out_has_s
                            } else {
                                true
                            };
                            if !needed {
                                dst_mats.push(None);
                                continue;
                            }
                            let mut dst = SecretVec::<E>::zeros(out_len);
                            if let Some(buf) = src_mat {
                                Secret::bind_base_pairs(&buf[..2 * live], r, &mut dst[..live]);
                            } else if src.all_bool && l == 1 {
                                let m0 = src.mats[0].as_ref().expect("m0");
                                let one_fq = Secret::new(Fq::ONE);
                                for y in 0..live {
                                    dst[y] = Secret::<E>::lerp_base(m0[2 * y] - one_fq, m0[2 * y + 1] - one_fq, r);
                                }
                            }
                            dst_mats.push(Some(dst));
                        }
                        let has_s_rows = src.has_s_rows.as_ref().map(|flags| {
                            let mut out = vec![false; out_len];
                            for y in 0..live {
                                out[y] = flags[2 * y] || flags[2 * y + 1];
                            }
                            out
                        });
                        drop(src);

                        let ext_chunk = ExtChunk { len: out_len, all_bool: out_all_bool, has_s: out_has_s, has_s_rows, mats: dst_mats };
                        let mut local = SecretVec::<E>::zeros(stride);
                        if need_next_eval {
                            let (_, rest) = local.split_at_mut(range3_pts + range4_pts);
                            let (out_f, out_low) = rest.split_at_mut(gate_pts);
                            eval_ext_chunk_sparse(
                                use_power_rows,
                                &f_per_run[run_idx],
                                &ext_chunk,
                                &eq_tail_next,
                                (ci * EXT_CHUNK) / 2,
                                out_f,
                                out_low,
                            );
                            let beta = betas[run_idx];
                            for d in rest.iter_mut() {
                                *d = *d * beta;
                            }
                        }
                        (run_idx, ci, ext_chunk, local)
                    })
                })
                .collect()
        });

        let mut total_sums = SecretVec::<E>::zeros(stride);
        let mut ext_runs: Vec<ChunkedExtRun> = run_meta
            .iter()
            .zip(f_per_run)
            .map(|(&(setup_idx, s_count, rows_keep, z_keep, _, _), f)| ChunkedExtRun {
                setup_idx,
                f,
                s_count,
                rows_len: rows_keep,
                chunks: Vec::with_capacity(rows_keep.div_ceil(EXT_CHUNK)),
                z_len: z_keep,
                z_chunks: (0..z_keep.div_ceil(EXT_CHUNK)).map(|_| None).collect(),
            })
            .collect();
        let mut slots: Vec<Vec<Option<ExtChunk>>> = run_meta
            .iter()
            .map(|m| (0..m.2.div_ceil(EXT_CHUNK)).map(|_| None).collect())
            .collect();
        for (run_idx, ci, chunk, local) in mat_results {
            slots[run_idx][ci] = Some(chunk);
            for (dst, &v) in total_sums.iter_mut().zip(local.iter()) {
                *dst = *dst + v;
            }
        }
        for (run, row_slots) in ext_runs.iter_mut().zip(slots) {
            run.chunks = row_slots.into_iter().map(|c| c.expect("chunk built")).collect();
        }

        if has_lanes {
            let mut z_tasks: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
            for (run_idx, meta) in run_meta.iter().enumerate() {
                let (setup_idx, z_keep) = (meta.0, meta.3);
                if z_keep == 0 {
                    continue;
                }
                let base_z_len = self.setup_lane_ranges[setup_idx].1;
                let z_half = base_z_len / 2;
                let masks = &lane_masks[setup_idx].1;
                for (ci, mask_opt) in masks.iter().enumerate() {
                    if mask_opt.is_none() {
                        continue;
                    }
                    let first = ci * EXT_CHUNK;
                    let out_len = (z_keep - first).min(EXT_CHUNK);
                    let live = z_half.saturating_sub(first).min(out_len);
                    z_tasks.push((run_idx, setup_idx, ci, out_len, live));
                }
            }
            let z_results: Vec<(usize, usize, SecretVec<E>, SecretVec<E>)> = crate::support::par::on_large_stacks(|| {
                z_tasks
                    .into_par_iter()
                    .map(|(run_idx, setup_idx, ci, out_len, live)| {
                        crate::backend::with_dit(|| {
                            let first = ci * EXT_CHUNK;
                            let z_priv = run_meta[run_idx].4;
                            let ranges = run_meta[run_idx].5;
                            let mut dst = SecretVec::<E>::zeros(out_len);
                            let mask = lane_masks[setup_idx].1[ci].as_ref().expect("active mask");
                            if matches!(mask, LaneMask::Full) {
                                Secret::bind_base_pairs(&z_priv[2 * first..2 * (first + live)], r, &mut dst);
                            } else {
                                let zero = Secret::new(Fq::ZERO);
                                for &(start, end) in ranges {
                                    let lo = start.max(2 * first);
                                    let hi = end.min(2 * (first + live));
                                    if lo >= hi {
                                        continue;
                                    }
                                    for y in (lo / 2)..hi.div_ceil(2) {
                                        let i = 2 * y;
                                        let j = i + 1;
                                        let w0 = if i >= lo && i < hi { z_priv.get(i).copied().unwrap_or(zero) } else { zero };
                                        let w1 = if j >= lo && j < hi { z_priv.get(j).copied().unwrap_or(zero) } else { zero };
                                        dst[y - first] = Secret::<E>::lerp_base(w0, w1, r);
                                    }
                                }
                            }
                            let mut local = SecretVec::<E>::zeros(range3_pts + range4_pts);
                            if need_next_eval {
                                let (r3, r4) = local.split_at_mut(range3_pts);
                                mask.eval(&dst, &eq_tail_next, first / 2, r3, r4);
                                let beta = betas[run_idx];
                                for d in local.iter_mut() {
                                    *d = *d * beta;
                                }
                            }
                            (run_idx, ci, dst, local)
                        })
                    })
                    .collect()
            });
            for (run_idx, ci, z_chunk, local) in z_results {
                ext_runs[run_idx].z_chunks[ci] = Some(z_chunk);
                for (d, &v) in total_sums[..range3_pts + range4_pts].iter_mut().zip(local.iter()) {
                    *d = *d + v;
                }
            }
        }

        let cached_evals = need_next_eval.then(|| {
            finish_round_sums(
                &total_sums,
                RoundShape { range3_pts, range4_pts, gate_pts, low_pts, points, power_moments: use_power_rows },
                scale,
                self.gamma,
            )
        });

        ExtPhase {
            storage: ExtStorage::Chunked { runs: ext_runs, lane_masks },
            betas: core::mem::take(&mut self.betas),
            use_power_rows,
            has_lanes,
            gamma: self.gamma,
            alpha: core::mem::take(&mut self.alpha),
            bound: 1,
            scale,
            rounds: self.rounds,
            points,
            cached_evals,
        }
    }
}
