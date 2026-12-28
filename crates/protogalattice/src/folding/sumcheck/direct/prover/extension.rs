//! The extension phase: the tables over `E` from round 1 on, chunked and then flat.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::E;

use super::{EXT_CHUNK, RoundShape, eval_lane_chunk, finish_round_sums};
use crate::support::backend::{RangeProduct, Secret, SecretVec};
use crate::folding::claims::merged::prover::{Power, f_at, kept};
use crate::support::sumcheck::{eq_prefix, fold_table};

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
use pgl_arm64::bind_pairs;

#[cfg(not(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")))]
fn bind_pairs(input: &[E], challenge: E, out: &mut [E]) {
    for (pair, dst) in input.as_chunks::<2>().0.iter().zip(out) {
        *dst = pair[0].fused_lerp(pair[1], challenge);
    }
}

pub(super) struct ExtChunk {
    pub(super) len: usize,
    pub(super) all_bool: bool,
    pub(super) has_s: bool,
    pub(super) has_s_rows: Option<Vec<bool>>,
    pub(super) mats: Vec<Option<SecretVec<E>>>,
}

pub(super) struct ChunkedExtRun {
    pub(super) setup_idx: usize,
    pub(super) f: Vec<Power>,
    pub(super) s_count: usize,
    pub(super) rows_len: usize,
    pub(super) chunks: Vec<ExtChunk>,
    pub(super) z_len: usize,
    pub(super) z_chunks: Vec<Option<SecretVec<E>>>,
}

pub(super) struct FlatExtRun {
    setup_idx: usize,
    f: Vec<Power>,
    has_s: Option<Vec<bool>>,
    pub(super) z: SecretVec<E>,
    pub(super) mats: Vec<SecretVec<E>>,
}

pub(super) enum ExtStorage {
    Chunked { runs: Vec<ChunkedExtRun>, lane_masks: Vec<(usize, Vec<Option<Vec<E>>>)> },
    Flat { runs: Vec<FlatExtRun>, lane_masks: Vec<Vec<E>> },
}

pub(super) struct ExtPhase {
    pub(super) storage: ExtStorage,
    pub(super) betas: Vec<E>,
    pub(super) use_power_rows: bool,
    pub(super) has_lanes: bool,
    pub(super) gamma: E,
    pub(super) alpha: Vec<E>,
    pub(super) bound: usize,
    pub(super) scale: E,
    pub(super) rounds: usize,
    pub(super) points: usize,
    pub(super) cached_evals: Option<SecretVec<E>>,
}

#[inline(always)]
fn accumulate_seventh_moments(a: Secret<E>, b: Secret<E>, hw: [u64; 3], pow_acc: &mut [RangeProduct; 8]) {
    let a2 = a.square();
    let b2 = b.square();
    let a3 = a2 * a;
    let a2b = a2 * b;
    let ab2 = a * b2;
    let b3 = b2 * b;
    let a4 = a2.square();
    let b4 = b2.square();
    pow_acc[0].accumulate(a4 * a3, hw);
    pow_acc[1].accumulate(a4 * a2b, hw);
    pow_acc[2].accumulate(a4 * ab2, hw);
    pow_acc[3].accumulate(a4 * b3, hw);
    pow_acc[4].accumulate(b4 * a3, hw);
    pow_acc[5].accumulate(b4 * a2b, hw);
    pow_acc[6].accumulate(b4 * ab2, hw);
    pow_acc[7].accumulate(b4 * b3, hw);
}

pub(super) fn eval_ext_chunk_sparse(
    use_power_rows: bool,
    f_powers: &[Power],
    chunk: &ExtChunk,
    eq_tail: &[E],
    pair_base: usize,
    f_sum: &mut [Secret<E>],
    low_sum: &mut [Secret<E>],
) {
    let pairs = chunk.len / 2;
    if pairs == 0 {
        return;
    }
    let one = Secret::new(E::ONE);
    if chunk.all_bool {
        let m0 = chunk.mats[0].as_ref().expect("m0 present");
        let mut acc = [RangeProduct::default(); 3];
        for py in 0..pairs {
            let i = 2 * py;
            let j = i + 1;
            let hw = RangeProduct::weight(eq_tail[pair_base + py]);
            let a0 = m0[i];
            let a1 = m0[j];
            let a2 = a1 + (a1 - a0);
            acc[0].accumulate(a0 * (a0 - one), hw);
            acc[1].accumulate(a1 * (a1 - one), hw);
            acc[2].accumulate(a2 * (a2 - one), hw);
        }
        for (o, a) in low_sum.iter_mut().zip(acc) {
            *o = *o + a.value();
        }
        return;
    }
    if use_power_rows && !chunk.has_s {
        let m0 = chunk.mats[0].as_ref().expect("m0");
        let m1 = chunk.mats[1].as_ref().expect("m1");
        let m2 = chunk.mats[2].as_ref().expect("m2");
        let mut acc = [RangeProduct::default(); 3];
        for py in 0..pairs {
            let i = 2 * py;
            let j = i + 1;
            let hw = RangeProduct::weight(eq_tail[pair_base + py]);
            let a0 = m0[i];
            let a1 = m0[j];
            let b0 = m1[i];
            let b1 = m1[j];
            let c0 = m2[i];
            let c1 = m2[j];
            let a2 = a1 + (a1 - a0);
            let b2 = b1 + (b1 - b0);
            let c2 = c1 + (c1 - c0);
            acc[0].accumulate(a0 * b0 - c0, hw);
            acc[1].accumulate(a1 * b1 - c1, hw);
            acc[2].accumulate(a2 * b2 - c2, hw);
        }
        for (o, a) in low_sum.iter_mut().zip(acc) {
            *o = *o + a.value();
        }
        return;
    }
    if use_power_rows {
        let m0 = chunk.mats[0].as_ref().expect("m0");
        let m1 = chunk.mats[1].as_ref().expect("m1");
        let m2 = chunk.mats[2].as_ref().expect("m2");
        let m3 = chunk.mats[3].as_ref().expect("m3");
        let has_s_rows = chunk.has_s_rows.as_deref();
        let mut low_acc = [RangeProduct::default(); 3];
        let mut pow_acc = [RangeProduct::default(); 8];
        let f_len = f_sum.len();
        for py in 0..pairs {
            let i = 2 * py;
            let j = i + 1;
            let hw = RangeProduct::weight(eq_tail[pair_base + py]);
            let a0 = m0[i];
            let a1 = m0[j];
            let b0 = m1[i];
            let b1 = m1[j];
            let c0 = m2[i];
            let c1 = m2[j];
            let a2 = a1 + (a1 - a0);
            let b2 = b1 + (b1 - b0);
            let c2 = c1 + (c1 - c0);
            low_acc[0].accumulate(a0 * b0 - c0, hw);
            low_acc[1].accumulate(a1 * b1 - c1, hw);
            low_acc[2].accumulate(a2 * b2 - c2, hw);
            if has_s_rows.is_some_and(|flags| flags[i] || flags[j]) {
                accumulate_seventh_moments(m3[i], m3[j], hw, &mut pow_acc);
            }
        }
        for (o, a) in low_sum.iter_mut().zip(low_acc) {
            *o = *o + a.value();
        }
        for (o, a) in f_sum.iter_mut().zip(&pow_acc[..f_len]) {
            *o = *o + a.value();
        }
        return;
    }
    let s_count = chunk.mats.len();
    let mut lines = SecretVec::<E>::zeros(2 * s_count);
    let zero = Secret::new(E::ZERO);
    let mut f_acc = SecretVec::<RangeProduct>::zeros(f_sum.len());
    for py in 0..pairs {
        let i = 2 * py;
        let j = i + 1;
        let hw = RangeProduct::weight(eq_tail[pair_base + py]);
        let (vals, d) = lines.split_at_mut(s_count);
        for ((x, d), m) in vals.iter_mut().zip(d.iter_mut()).zip(&chunk.mats) {
            let (vi, vj) = match m {
                Some(buf) => (buf[i], buf[j]),
                None => (zero, zero),
            };
            (*x, *d) = (vi, vj - vi);
        }
        for acc in f_acc.iter_mut() {
            acc.accumulate(f_at(f_powers, vals), hw);
            vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
        }
    }
    for (o, &a) in f_sum.iter_mut().zip(f_acc.iter()) {
        *o = *o + a.value();
    }
}

fn eval_ext_flat(
    use_power_rows: bool,
    f_powers: &[Power],
    has_s: Option<&[bool]>,
    mats: &[SecretVec<E>],
    eq_tail: &[E],
    gate_pts: usize,
    low_pts: usize,
) -> (SecretVec<E>, SecretVec<E>) {
    let s_count = mats.len();
    let pairs = mats.first().map_or(0, |m| m.len() / 2);
    let mut f_sum = SecretVec::<E>::zeros(gate_pts);
    let mut low_sum = SecretVec::<E>::zeros(low_pts);
    if use_power_rows {
        let mut low_acc = [RangeProduct::default(); 3];
        let mut pow_acc = [RangeProduct::default(); 8];
        for (py, &h) in eq_tail.iter().enumerate().take(pairs) {
            let i = 2 * py;
            let j = i + 1;
            let hw = RangeProduct::weight(h);
            let a0 = mats[0][i];
            let a1 = mats[0][j];
            let b0 = mats[1][i];
            let b1 = mats[1][j];
            let c0 = mats[2][i];
            let c1 = mats[2][j];
            let a2 = a1 + (a1 - a0);
            let b2 = b1 + (b1 - b0);
            let c2 = c1 + (c1 - c0);
            low_acc[0].accumulate(a0 * b0 - c0, hw);
            low_acc[1].accumulate(a1 * b1 - c1, hw);
            low_acc[2].accumulate(a2 * b2 - c2, hw);
            if has_s.is_some_and(|flags| flags[i] || flags[j]) {
                accumulate_seventh_moments(mats[3][i], mats[3][j], hw, &mut pow_acc);
            }
        }
        for (o, a) in low_sum.iter_mut().zip(low_acc) {
            *o = a.value();
        }
        for (o, a) in f_sum.iter_mut().zip(&pow_acc[..gate_pts]) {
            *o = a.value();
        }
        return (f_sum, low_sum);
    }
    let mut lines = SecretVec::<E>::zeros(2 * s_count);
    let mut f_acc = SecretVec::<RangeProduct>::zeros(gate_pts);
    for (py, &h) in eq_tail.iter().enumerate().take(pairs) {
        let i = 2 * py;
        let j = i + 1;
        let hw = RangeProduct::weight(h);
        let (vals, d) = lines.split_at_mut(s_count);
        for ((x, d), t) in vals.iter_mut().zip(d.iter_mut()).zip(mats) {
            (*x, *d) = (t[i], t[j] - t[i]);
        }
        for acc in f_acc.iter_mut() {
            acc.accumulate(f_at(f_powers, vals), hw);
            vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
        }
    }
    for (o, &a) in f_sum.iter_mut().zip(f_acc.iter()) {
        *o = a.value();
    }
    (f_sum, low_sum)
}

fn flatten_storage(runs: Vec<ChunkedExtRun>, lane_masks: Vec<(usize, Vec<Option<Vec<E>>>)>, use_power_rows: bool) -> ExtStorage {
    let one = Secret::new(E::ONE);
    let flat_masks: Vec<Vec<E>> = lane_masks
        .into_iter()
        .map(|(z_len, chunks)| {
            if z_len == 0 {
                return Vec::new();
            }
            let mut out = vec![E::ZERO; z_len];
            for (ci, ch) in chunks.into_iter().enumerate() {
                if let Some(m) = ch {
                    let first = ci * EXT_CHUNK;
                    out[first..first + m.len()].copy_from_slice(&m);
                }
            }
            out
        })
        .collect();
    let flat_runs: Vec<FlatExtRun> = runs
        .into_iter()
        .map(|mut run| {
            let mut z = SecretVec::<E>::zeros(run.z_len);
            for (ci, ch) in run.z_chunks.iter_mut().enumerate() {
                if let Some(buf) = ch.take() {
                    let first = ci * EXT_CHUNK;
                    z[first..first + buf.len()].copy_from_slice(&buf);
                }
            }
            let mut mats: Vec<SecretVec<E>> = (0..run.s_count).map(|_| SecretVec::<E>::zeros(run.rows_len)).collect();
            let mut has_s = use_power_rows.then(|| vec![false; run.rows_len]);
            let chunks = core::mem::take(&mut run.chunks);
            for (ci, ch) in chunks.into_iter().enumerate() {
                let first = ci * EXT_CHUNK;
                let clen = ch.len;
                for l in 0..run.s_count {
                    if let Some(buf) = &ch.mats[l] {
                        mats[l][first..first + clen].copy_from_slice(buf);
                    } else if ch.all_bool && l == 1 {
                        let m0 = ch.mats[0].as_ref().expect("m0");
                        for (dst, &v) in mats[1][first..first + clen].iter_mut().zip(m0.iter()) {
                            *dst = v - one;
                        }
                    }
                }
                if let (Some(dst_hs), Some(src_hs)) = (has_s.as_mut(), &ch.has_s_rows) {
                    dst_hs[first..first + clen].copy_from_slice(src_hs);
                }
            }
            FlatExtRun { setup_idx: run.setup_idx, f: core::mem::take(&mut run.f), has_s, z, mats }
        })
        .collect();
    ExtStorage::Flat { runs: flat_runs, lane_masks: flat_masks }
}

impl ExtPhase {
    pub(super) fn evals(&mut self) -> SecretVec<E> {
        self.cached_evals.take().expect("cached evals prepared by previous bind")
    }

    pub(super) fn bind(&mut self, r: E) {
        use rayon::prelude::*;
        let positions = 1usize << (self.rounds - self.bound - 1);
        let a = self.alpha[self.bound];
        self.scale *= r * a + (E::ONE - r) * (E::ONE - a);
        self.bound += 1;

        let need_next_eval = self.bound < self.rounds;
        let (range3_pts, range4_pts) = if self.has_lanes { (4.min(self.points), 5.min(self.points)) } else { (0, 0) };
        let (gate_pts, low_pts) = if self.use_power_rows { (8.min(self.points), 3.min(self.points)) } else { (self.points, 0) };
        let stride = range3_pts + range4_pts + gate_pts + low_pts;
        let sr = Secret::new(r);

        let should_flatten = match &self.storage {
            ExtStorage::Chunked { runs, .. } => {
                let total_entries: usize = runs.iter().map(|run| run.z_len + run.rows_len * run.s_count).sum();
                total_entries <= 32768 || positions <= EXT_CHUNK
            }
            ExtStorage::Flat { .. } => false,
        };
        if should_flatten {
            let old = core::mem::replace(&mut self.storage, ExtStorage::Flat { runs: Vec::new(), lane_masks: Vec::new() });
            if let ExtStorage::Chunked { runs, lane_masks } = old {
                self.storage = flatten_storage(runs, lane_masks, self.use_power_rows);
            }
        }

        if let ExtStorage::Flat { runs, lane_masks } = &mut self.storage {
            for mask in lane_masks.iter_mut() {
                if mask.is_empty() {
                    continue;
                }
                let half = mask.len() / 2;
                let keep = kept(half, positions);
                for y in 0..half {
                    mask[y] = mask[2 * y].fused_lerp(mask[2 * y + 1], r);
                }
                if keep > half {
                    mask[half] = E::ZERO;
                }
                mask.truncate(keep);
            }
            for run in runs.iter_mut() {
                if let Some(flags) = &mut run.has_s {
                    let half = flags.len() / 2;
                    let keep = kept(half, positions);
                    for y in 0..half {
                        flags[y] = flags[2 * y] || flags[2 * y + 1];
                    }
                    if keep > half {
                        flags[half] = false;
                    }
                    flags.truncate(keep);
                }
            }
            let eq_tail_next = if need_next_eval {
                let max_pairs = runs
                    .iter()
                    .map(|run| {
                        let z_next = kept(run.z.len() / 2, positions) / 2;
                        let m_next = run.mats.first().map_or(0, |m| kept(m.len() / 2, positions) / 2);
                        z_next.max(m_next)
                    })
                    .max()
                    .unwrap_or(0);
                eq_prefix(&self.alpha[self.bound + 1..], max_pairs, 1)
            } else {
                Vec::new()
            };
            let mut sums = SecretVec::<E>::zeros(stride);
            for (run_idx, run) in runs.iter_mut().enumerate() {
                let fold_one = |t: &mut SecretVec<E>| {
                    if t.is_empty() {
                        return;
                    }
                    let live = fold_table(t, &sr);
                    let keep = kept(live, positions);
                    if keep > live {
                        t[live] = Secret::new(E::ZERO);
                    }
                    t.truncate(keep);
                };
                fold_one(&mut run.z);
                for m in &mut run.mats {
                    fold_one(m);
                }
                if need_next_eval {
                    let beta = self.betas[run_idx];
                    if self.has_lanes && !run.z.is_empty() {
                        let mask = &lane_masks[run.setup_idx];
                        let mut local = SecretVec::<E>::zeros(range3_pts + range4_pts);
                        let (r3, r4) = local.split_at_mut(range3_pts);
                        eval_lane_chunk(&run.z, mask, &eq_tail_next, 0, r3, r4);
                        for (d, &v) in sums[..range3_pts + range4_pts].iter_mut().zip(local.iter()) {
                            *d = *d + v * beta;
                        }
                    }
                    if !run.mats.is_empty() && run.mats[0].len() >= 2 {
                        let (f_sum, low_sum) = eval_ext_flat(self.use_power_rows, &run.f, run.has_s.as_deref(), &run.mats, &eq_tail_next, gate_pts, low_pts);
                        let (_, rest) = sums.split_at_mut(range3_pts + range4_pts);
                        let (out_f, out_low) = rest.split_at_mut(gate_pts);
                        for (d, &v) in out_f.iter_mut().zip(f_sum.iter()) {
                            *d = *d + v * beta;
                        }
                        for (d, &v) in out_low.iter_mut().zip(low_sum.iter()) {
                            *d = *d + v * beta;
                        }
                    }
                }
            }
            self.cached_evals = need_next_eval.then(|| {
                finish_round_sums(
                    &sums,
                    RoundShape { range3_pts, range4_pts, gate_pts, low_pts, points: self.points, power_moments: self.use_power_rows },
                    self.scale,
                    self.gamma,
                )
            });
            return;
        }

        let ExtStorage::Chunked { runs, lane_masks } = core::mem::replace(&mut self.storage, ExtStorage::Flat { runs: Vec::new(), lane_masks: Vec::new() }) else {
            unreachable!("handled Flat above");
        };

        let next_lane_masks: Vec<(usize, Vec<Option<Vec<E>>>)> = lane_masks
            .into_iter()
            .map(|(old_z_len, old_chunks)| {
                if old_z_len == 0 {
                    return (0, Vec::new());
                }
                let half = old_z_len / 2;
                let z_keep = kept(half, positions);
                let num_out = z_keep.div_ceil(EXT_CHUNK);
                let mut out_chunks = Vec::with_capacity(num_out);
                let mut iter = old_chunks.into_iter();
                for ci in 0..num_out {
                    let left = iter.next().flatten();
                    let right = iter.next().flatten();
                    if left.is_none() && right.is_none() {
                        out_chunks.push(None);
                        continue;
                    }
                    let first = ci * EXT_CHUNK;
                    let out_len = (z_keep - first).min(EXT_CHUNK);
                    let mut dst = vec![E::ZERO; out_len];
                    if let Some(l) = left {
                        bind_pairs(&l, r, &mut dst[..l.len() / 2]);
                    }
                    if let Some(ri) = right {
                        let off = EXT_CHUNK / 2;
                        bind_pairs(&ri, r, &mut dst[off..off + ri.len() / 2]);
                    }
                    out_chunks.push(Some(dst));
                }
                (z_keep, out_chunks)
            })
            .collect();

        let eq_tail_next = if need_next_eval {
            let max_pairs = runs
                .iter()
                .map(|run| {
                    let r_next = kept(run.rows_len / 2, positions) / 2;
                    let z_next = kept(run.z_len / 2, positions) / 2;
                    r_next.max(z_next)
                })
                .max()
                .unwrap_or(0);
            eq_prefix(&self.alpha[self.bound + 1..], max_pairs, crate::support::par::threads())
        } else {
            Vec::new()
        };

        let use_power_rows = self.use_power_rows;
        let has_lanes = self.has_lanes;
        let betas = &self.betas;
        let one = Secret::new(E::ONE);

        let mut next_runs: Vec<ChunkedExtRun> = Vec::with_capacity(runs.len());
        let mut mat_tasks = Vec::new();
        let mut z_tasks = Vec::new();

        for (run_idx, mut run) in runs.into_iter().enumerate() {
            let rows_half = run.rows_len / 2;
            let rows_keep = kept(rows_half, positions);
            let num_row_out = rows_keep.div_ceil(EXT_CHUNK);
            let mut r_iter = core::mem::take(&mut run.chunks).into_iter();
            for ci in 0..num_row_out {
                let left = r_iter.next().expect("left chunk");
                let right = r_iter.next();
                let first = ci * EXT_CHUNK;
                let out_len = (rows_keep - first).min(EXT_CHUNK);
                let live = rows_half.saturating_sub(first).min(out_len);
                mat_tasks.push((run_idx, ci, out_len, live, left, right));
            }
            let z_keep = next_lane_masks[run.setup_idx].0;
            let num_z_out = z_keep.div_ceil(EXT_CHUNK);
            let mut z_iter = core::mem::take(&mut run.z_chunks).into_iter();
            for ci in 0..num_z_out {
                let left = z_iter.next().flatten();
                let right = z_iter.next().flatten();
                if left.is_some() || right.is_some() {
                    let first = ci * EXT_CHUNK;
                    let out_len = (z_keep - first).min(EXT_CHUNK);
                    z_tasks.push((run_idx, run.setup_idx, ci, out_len, left, right));
                }
            }
            next_runs.push(ChunkedExtRun {
                setup_idx: run.setup_idx,
                f: core::mem::take(&mut run.f),
                s_count: run.s_count,
                rows_len: rows_keep,
                chunks: Vec::with_capacity(num_row_out),
                z_len: z_keep,
                z_chunks: (0..num_z_out).map(|_| None).collect(),
            });
        }

        let mat_results: Vec<(usize, usize, ExtChunk, SecretVec<E>)> = crate::support::par::on_large_stacks(|| {
            mat_tasks
                .into_par_iter()
                .map(|(run_idx, ci, out_len, live, left, right)| {
                    crate::support::backend::with_dit(|| {
                        let out_all_bool = live == out_len && left.all_bool && right.as_ref().is_none_or(|ri| ri.all_bool);
                        let out_has_s = left.has_s || right.as_ref().is_some_and(|ri| ri.has_s);
                        let s_count = left.mats.len();
                        let left_half = left.len / 2;
                        let mut dst_mats: Vec<Option<SecretVec<E>>> = Vec::with_capacity(s_count);

                        for l in 0..s_count {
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
                            if let Some(buf) = &left.mats[l] {
                                for y in 0..left_half {
                                    let lo = buf[2 * y];
                                    let hi = buf[2 * y + 1];
                                    dst[y] = lo.fused_lerp(hi, r);
                                }
                            } else if left.all_bool && l == 1 {
                                let m0 = dst_mats[0].as_ref().expect("m0 computed first");
                                for y in 0..left_half {
                                    dst[y] = m0[y] - one;
                                }
                            }
                            if let Some(ri) = &right {
                                let right_half = ri.len / 2;
                                if let Some(buf) = &ri.mats[l] {
                                    for y in 0..right_half {
                                        let lo = buf[2 * y];
                                        let hi = buf[2 * y + 1];
                                        dst[left_half + y] = lo.fused_lerp(hi, r);
                                    }
                                } else if ri.all_bool && l == 1 {
                                    let m0 = dst_mats[0].as_ref().expect("m0 computed first");
                                    for y in 0..right_half {
                                        dst[left_half + y] = m0[left_half + y] - one;
                                    }
                                }
                            }
                            dst_mats.push(Some(dst));
                        }

                        let has_s_rows = (use_power_rows && out_has_s).then(|| {
                            let mut flags = vec![false; out_len];
                            if let Some(lf) = &left.has_s_rows {
                                for y in 0..left_half {
                                    flags[y] = lf[2 * y] || lf[2 * y + 1];
                                }
                            }
                            if let Some(ri) = &right
                                && let Some(rf) = &ri.has_s_rows
                            {
                                for y in 0..ri.len / 2 {
                                    flags[left_half + y] = rf[2 * y] || rf[2 * y + 1];
                                }
                            }
                            flags
                        });

                        drop(left);
                        drop(right);

                        let ext_chunk = ExtChunk { len: out_len, all_bool: out_all_bool, has_s: out_has_s, has_s_rows, mats: dst_mats };
                        let mut local = SecretVec::<E>::zeros(stride);
                        if need_next_eval {
                            let (_, rest) = local.split_at_mut(range3_pts + range4_pts);
                            let (out_f, out_low) = rest.split_at_mut(gate_pts);
                            eval_ext_chunk_sparse(
                                use_power_rows,
                                &next_runs[run_idx].f,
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

        let mut sums = SecretVec::<E>::zeros(stride);
        let mut slots: Vec<Vec<Option<ExtChunk>>> = next_runs
            .iter()
            .map(|r| (0..r.rows_len.div_ceil(EXT_CHUNK)).map(|_| None).collect())
            .collect();
        for (run_idx, ci, ch, local) in mat_results {
            slots[run_idx][ci] = Some(ch);
            for (d, &v) in sums.iter_mut().zip(local.iter()) {
                *d = *d + v;
            }
        }
        for (run, row_slots) in next_runs.iter_mut().zip(slots) {
            run.chunks = row_slots.into_iter().map(|c| c.expect("chunk built")).collect();
        }

        if has_lanes && !z_tasks.is_empty() {
            let z_results: Vec<(usize, usize, SecretVec<E>, SecretVec<E>)> = crate::support::par::on_large_stacks(|| {
                z_tasks
                    .into_par_iter()
                    .map(|(run_idx, setup_idx, ci, out_len, mut left, mut right)| {
                        crate::support::backend::with_dit(|| {
                            let mut dst = SecretVec::<E>::zeros(out_len);
                            if let Some(l) = left.take() {
                                for y in 0..l.len() / 2 {
                                    let lo = l[2 * y];
                                    let hi = l[2 * y + 1];
                                    dst[y] = lo.fused_lerp(hi, r);
                                }
                            }
                            if let Some(ri) = right.take() {
                                let off = EXT_CHUNK / 2;
                                for y in 0..ri.len() / 2 {
                                    let lo = ri[2 * y];
                                    let hi = ri[2 * y + 1];
                                    dst[off + y] = lo.fused_lerp(hi, r);
                                }
                            }
                            let mut local = SecretVec::<E>::zeros(range3_pts + range4_pts);
                            if need_next_eval
                                && let Some(mask) = &next_lane_masks[setup_idx].1[ci]
                            {
                                let (r3, r4) = local.split_at_mut(range3_pts);
                                eval_lane_chunk(&dst, mask, &eq_tail_next, (ci * EXT_CHUNK) / 2, r3, r4);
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
                next_runs[run_idx].z_chunks[ci] = Some(z_chunk);
                for (d, &v) in sums[..range3_pts + range4_pts].iter_mut().zip(local.iter()) {
                    *d = *d + v;
                }
            }
        }

        self.storage = ExtStorage::Chunked { runs: next_runs, lane_masks: next_lane_masks };
        self.cached_evals = need_next_eval.then(|| {
            finish_round_sums(
                &sums,
                RoundShape { range3_pts, range4_pts, gate_pts, low_pts, points: self.points, power_moments: self.use_power_rows },
                self.scale,
                self.gamma,
            )
        });
    }
}
