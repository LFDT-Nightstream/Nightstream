//! The direct-assignment fresh sum-check's prover: the instances, the round oracle and what both phases share.

mod base;
mod extension;

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, E, Fq};

use base::{BaseChunk, BasePhase, BaseRun};
use extension::{ExtPhase, ExtStorage};
use crate::folding::LaneSetup;
use crate::support::backend::{Assignment, BackendError, BaseProduct, RangeProduct, Reason, Secret, SecretVec};
use crate::folding::claims::merged::prover::{Power, add, extend, f_at, kept};
use crate::support::prover::{ProveError, padded};
use crate::support::sumcheck::{Interp, eq_prefix, eval};

const BASE_CHUNK: usize = 2048;
const EXT_CHUNK: usize = BASE_CHUNK / 2;

pub(crate) struct DirectFresh<'s> {
    setup: &'s LaneSetup,
    z: Assignment,
    z_priv: SecretVec<Fq>,
    public: Vec<Fq>,
}

impl Drop for DirectFresh<'_> {
    fn drop(&mut self) {
        self.z_priv.wipe_parallel();
        self.z.wipe_parallel();
    }
}

impl<'s> DirectFresh<'s> {
    pub(crate) fn new(setup: &'s LaneSetup, z: Assignment) -> Result<Self, ProveError> {
        crate::support::backend::with_dit(|| {
            let shape = setup.verifier_key().shape();
            let (z, public) = padded(setup.assignment_len(), shape, z)?;
            let pub_end = 2 * shape.state_width();
            let direct_cols = setup.direct_cols();
            let layout = setup.layout();
            let mut z_priv = SecretVec::<Fq>::zeros(direct_cols);
            crate::support::backend::chunks(crate::support::par::threads(), &mut z_priv, |first, piece| {
                for (dst, c) in piece.iter_mut().zip(first..) {
                    if c > pub_end && layout.width(c) > 0 {
                        *dst = z[c];
                    }
                }
            });
            Ok(Self { setup, z, z_priv, public })
        })
    }

    pub(crate) fn z_priv(&self) -> &[Secret<Fq>] {
        &self.z_priv
    }

    pub(crate) fn public(&self) -> &[Fq] {
        &self.public
    }

    /// One batched direct-assignment fresh sum-check over `instances` sharing `(rounds, degree)`,
    /// combined by powers of `beta`. Returns `(rho_fresh, values)` where each run's `values` is
    /// `[z_lane~(rho_fresh), (M_0 z)~(rho_fresh), ..., (M_{s-1} z)~(rho_fresh)]` (with `0` at
    /// index `0` when the run has no uncovered lane-span columns).
    pub(crate) fn batched_sumcheck(
        instances: &[&DirectFresh<'_>],
        alpha: &[E],
        gamma: E,
        beta: E,
        round: &mut (dyn FnMut(&[E], &[E]) -> E + Send),
    ) -> Result<(Vec<E>, Vec<SecretVec<E>>), ProveError> {
        let first = instances.first().ok_or(ProveError::Backend(BackendError::WrongLength { what: "direct fresh batch" }))?;
        let rounds_n = first.setup.direct_fresh_rounds();
        let degree = first.setup.direct_fresh_degree();
        if alpha.len() != rounds_n
            || instances.iter().any(|inst| {
                inst.setup.direct_fresh_rounds() != rounds_n || inst.setup.direct_fresh_degree() != degree
            })
        {
            return Err(ProveError::Backend(BackendError::WrongLength { what: "direct fresh batch shape" }));
        }
        let betas: Vec<E> = core::iter::successors(Some(E::ONE), |&p| Some(p * beta)).take(instances.len()).collect();
        crate::support::backend::with_dit(|| {
            let mut tables = DirectFreshTables::new(instances, alpha, gamma, &betas, rounds_n, degree);
            let interpolation = Interp::new(degree - 1);
            let mut rho = Vec::with_capacity(rounds_n);
            let mut claim = E::ZERO;
            for &coordinate in alpha {
                let evaluations = tables.quotient_evaluations().declassify(Reason::RoundMessage);
                if evaluations[0].fused_lerp(evaluations[1], coordinate) != claim {
                    return Err(ProveError::RoundSum);
                }
                let quotient = interpolation.coeffs(&evaluations);
                let full = crate::compress::factored::full_round(coordinate, quotient[0], &quotient[1..]);
                let challenge = round(&full, &quotient[1..]);
                claim = eval(&full, challenge);
                tables.bind(challenge);
                rho.push(challenge);
            }
            let values = tables
                .final_values()
                .ok_or(ProveError::Backend(BackendError::WrongLength { what: "direct fresh final values" }))?;
            Ok((rho, values))
        })
    }
}

#[inline]
fn range_fq(w: Secret<Fq>) -> Secret<Fq> {
    let one = Secret::new(Fq::ONE);
    w * (w * w - one)
}

#[derive(Clone, Copy)]
struct RoundShape {
    range3_pts: usize,
    range4_pts: usize,
    gate_pts: usize,
    low_pts: usize,
    points: usize,
    power_moments: bool,
}

fn seventh_endpoint_samples(moments: &[Secret<E>]) -> [Secret<E>; 8] {
    const _: () = assert!(pgl_hash::poseidon2::ALPHA == 7);
    const BINOM: [u64; 8] = [1, 7, 21, 35, 35, 21, 7, 1];
    let coeffs: [Secret<E>; 8] = core::array::from_fn(|k| moments[k].scale(Fq::reduce(BINOM[k])));
    core::array::from_fn(|t| match t {
        0 => moments[0],
        1 => moments[7],
        _ => {
            let u = Fq::from_i64(1 - t as i64);
            let v = Fq::reduce(t as u64);
            let mut u_pow = [Fq::ONE; 8];
            for k in 1..8 {
                u_pow[k] = u_pow[k - 1] * u;
            }
            let mut v_pow = Fq::ONE;
            let mut sum = Secret::new(E::ZERO);
            for k in 0..8 {
                sum = sum + coeffs[k].scale(u_pow[7 - k] * v_pow);
                v_pow *= v;
            }
            sum
        }
    })
}

fn finish_round_sums(sums: &SecretVec<E>, shape: RoundShape, scale: E, gamma: E) -> SecretVec<E> {
    let RoundShape { range3_pts, range4_pts, gate_pts, low_pts, points, power_moments } = shape;
    let (r3, rest) = sums.split_at(range3_pts);
    let (r4, rest) = rest.split_at(range4_pts);
    let (f_sum, low_sum) = rest.split_at(gate_pts);
    let mut range_ext = SecretVec::<E>::zeros(points);
    if range3_pts > 0 {
        range_ext[..range3_pts].copy_from_slice(r3);
        extend(&mut range_ext, range3_pts);
    }
    if range4_pts > 0 {
        let mut r4_ext = SecretVec::<E>::zeros(points);
        r4_ext[..range4_pts].copy_from_slice(r4);
        extend(&mut r4_ext, range4_pts);
        for (dst, &v) in range_ext.iter_mut().zip(r4_ext.iter()) {
            *dst = *dst + v;
        }
    }
    let mut f_ext = SecretVec::<E>::zeros(points);
    if power_moments {
        let samples = seventh_endpoint_samples(f_sum);
        f_ext[..gate_pts].copy_from_slice(&samples[..gate_pts]);
    } else {
        f_ext[..gate_pts].copy_from_slice(f_sum);
    }
    extend(&mut f_ext, gate_pts);
    if low_pts > 0 {
        let mut low_ext = SecretVec::<E>::zeros(points);
        low_ext[..low_pts].copy_from_slice(low_sum);
        extend(&mut low_ext, low_pts);
        for (dst, &v) in f_ext.iter_mut().zip(low_ext.iter()) {
            *dst = *dst + v;
        }
    }
    (0..points).map(|x| (range_ext[x] + f_ext[x] * gamma) * scale).collect()
}

enum DirectPhase<'a> {
    Base(BasePhase<'a>),
    Ext(ExtPhase),
    Moving,
}

struct DirectFreshTables<'a> {
    phase: DirectPhase<'a>,
}

fn eval_lane_chunk(
    z: &[Secret<E>],
    mask: &[E],
    eq_tail: &[E],
    pair_base: usize,
    r3: &mut [Secret<E>],
    r4: &mut [Secret<E>],
) {
    let pairs = (z.len() / 2).min(mask.len() / 2);
    let mut r3_acc = [RangeProduct::default(); 4];
    let mut r4_acc = [RangeProduct::default(); 5];
    let r3_len = r3.len();
    let r4_len = r4.len();
    for py in 0..pairs {
        let i = 2 * py;
        let j = i + 1;
        let l0 = mask[i];
        let l1 = mask[j];
        if l0 == E::ZERO && l1 == E::ZERO {
            continue;
        }
        let h = eq_tail[pair_base + py];
        let (mut w, dw) = (z[i], z[j] - z[i]);
        if l0 == l1 {
            let hw = RangeProduct::weight(h * l0);
            for acc in &mut r3_acc[..r3_len] {
                acc.accumulate(w.ternary_range(), hw);
                w = w + dw;
            }
        } else {
            let mut lv = l0;
            let dl = l1 - l0;
            for acc in &mut r4_acc[..r4_len] {
                acc.accumulate(w.ternary_range(), RangeProduct::weight(h * lv));
                w = w + dw;
                lv += dl;
            }
        }
    }
    for (o, acc) in r3.iter_mut().zip(&r3_acc[..r3_len]) {
        *o = *o + acc.value();
    }
    for (o, acc) in r4.iter_mut().zip(&r4_acc[..r4_len]) {
        *o = *o + acc.value();
    }
}

impl<'a> DirectFreshTables<'a> {
    fn new(instances: &[&'a DirectFresh<'a>], alpha: &[E], gamma: E, betas: &[E], rounds: usize, points: usize) -> Self {
        use rayon::prelude::*;
        let use_power_rows = instances.iter().all(|inst| inst.setup.power_rows().is_some());
        let has_lanes = instances.iter().any(|inst| !inst.setup.lane_ranges().is_empty());

        let mut unique_setups: Vec<*const LaneSetup> = Vec::new();
        let mut setup_lane_ranges: Vec<(&'a [(usize, usize)], usize)> = Vec::new();
        let mut setup_of: Vec<usize> = Vec::with_capacity(instances.len());
        for inst in instances {
            let ptr = inst.setup as *const LaneSetup;
            let idx = match unique_setups.iter().position(|&p| p == ptr) {
                Some(i) => i,
                None => {
                    unique_setups.push(ptr);
                    setup_lane_ranges.push((inst.setup.lane_ranges(), kept(inst.setup.direct_cols(), 1usize << rounds)));
                    unique_setups.len() - 1
                }
            };
            setup_of.push(idx);
        }

        let mut public_by_setup: Vec<Vec<Vec<(u32, u32, Fq)>>> = Vec::with_capacity(unique_setups.len());
        for &ptr in &unique_setups {
            let setup = find_setup(instances, ptr);
            let pub_cells = setup.verifier_key().summary().public_cells();
            let mut by_mat = Vec::with_capacity(pub_cells.len());
            for cells in pub_cells {
                let mut sorted: Vec<(u32, u32, Fq)> = cells.iter().map(|c| (c.row, c.col, c.val)).collect();
                sorted.sort_unstable_by_key(|&(row, _, _)| row);
                by_mat.push(sorted);
            }
            public_by_setup.push(by_mat);
        }

        let (range3_pts, range4_pts) = if has_lanes { (4.min(points), 5.min(points)) } else { (0, 0) };
        let (gate_pts, low_pts) = if use_power_rows { (8.min(points), 3.min(points)) } else { (points, 0) };
        let stride = range3_pts + range4_pts + gate_pts + low_pts;
        let max_pairs = instances
            .iter()
            .map(|inst| {
                let f_pairs = kept(inst.setup.direct_used_rows(), 1usize << rounds) / 2;
                let z_pairs = if has_lanes && !inst.setup.lane_ranges().is_empty() {
                    kept(inst.setup.direct_cols(), 1usize << rounds) / 2
                } else {
                    0
                };
                f_pairs.max(z_pairs)
            })
            .max()
            .unwrap_or(0);
        let eq_tail = eq_prefix(&alpha[1..], max_pairs, crate::support::par::threads());

        let f_powers: Vec<Vec<Power>> = instances
            .iter()
            .map(|inst| inst.setup.verifier_key().summary().terms().iter().map(Power::new).collect())
            .collect();

        let rows_lens: Vec<usize> = instances
            .iter()
            .map(|inst| kept(inst.setup.direct_used_rows(), 1usize << rounds))
            .collect();

        let mut chunk_tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (run_idx, &rlen) in rows_lens.iter().enumerate() {
            let num_chunks = rlen.div_ceil(BASE_CHUNK);
            for ci in 0..num_chunks {
                let first = ci * BASE_CHUNK;
                let clen = (rlen - first).min(BASE_CHUNK);
                chunk_tasks.push((run_idx, ci, first, clen));
            }
        }

        let results: Vec<(usize, usize, BaseChunk, SecretVec<E>)> = crate::support::par::on_large_stacks(|| {
            chunk_tasks
                .into_par_iter()
                .map(|(run_idx, ci, first, clen)| {
                    crate::support::backend::with_dit(|| {
                        let inst = instances[run_idx];
                        let rows = inst.setup.rows();
                        let private = inst.setup.private_matrices();
                        let z = &inst.z;
                        let used_rows = inst.setup.direct_used_rows();
                        let pr = inst.setup.power_rows();
                        let s_count = inst.setup.verifier_key().shape().s();
                        let pub_by_mat = &public_by_setup[setup_of[run_idx]];
                        let beta = betas[run_idx];
                        let end = (first + clen).min(used_rows);
                        let one = Secret::new(Fq::ONE);
                        let neg_one = -Fq::ONE;

                        let all_bool = use_power_rows
                            && end == first + clen
                            && clen.is_multiple_of(D)
                            && (first / D..end / D).all(|b| rows.boolean_columns.get(b).copied().flatten().is_some());
                        let chunk_has_s = !use_power_rows
                            || (!all_bool
                                && pr.is_none_or(|blocks| (first / D..end.div_ceil(D)).any(|b| blocks.get(b).copied().unwrap_or(false))));

                        let mut mats: Vec<Option<SecretVec<Fq>>> = Vec::with_capacity(s_count);
                        for l in 0..s_count {
                            let needed = if l == 0 {
                                true
                            } else if l <= 2 {
                                !all_bool
                            } else if l == 3 && use_power_rows {
                                chunk_has_s
                            } else {
                                true
                            };
                            mats.push(needed.then(|| SecretVec::<Fq>::zeros(clen)));
                        }

                        if all_bool {
                            let m0 = mats[0].as_mut().expect("m0");
                            for b in first / D..end / D {
                                let base = rows.boolean_columns[b].expect("checked") as usize;
                                let off = b * D - first;
                                m0[off..off + D].copy_from_slice(&z[base..base + D]);
                            }
                        } else {
                            for (l, mat) in mats.iter_mut().enumerate() {
                                let Some(buf) = mat.as_mut() else { continue };
                                rows.visit_range(private, l, first, end, |c| {
                                    let off = c.row as usize - first;
                                    let v = if c.col == 0 { one } else { z[c.col as usize] };
                                    if c.val == Fq::ONE {
                                        buf[off] = buf[off] + v;
                                    } else if c.val == neg_one {
                                        buf[off] = buf[off] - v;
                                    } else {
                                        buf[off] = buf[off] + v * c.val;
                                    }
                                });
                                let pub_cells = &pub_by_mat[l];
                                if !pub_cells.is_empty() {
                                    let lo = pub_cells.partition_point(|&(row, _, _)| (row as usize) < first);
                                    for &(row, col, val) in &pub_cells[lo..] {
                                        let r = row as usize;
                                        if r >= end {
                                            break;
                                        }
                                        buf[r - first] = buf[r - first] + z[col as usize] * val;
                                    }
                                }
                            }
                        }

                        let has_s_rows = (use_power_rows && chunk_has_s).then(|| {
                            let pr = pr.expect("checked");
                            let mut flags = vec![false; clen];
                            for b in first / D..end.div_ceil(D) {
                                if pr.get(b).copied().unwrap_or(false) {
                                    let s = (b * D).saturating_sub(first);
                                    let e = ((b + 1) * D).min(end).saturating_sub(first);
                                    if s < e {
                                        flags[s..e].fill(true);
                                    }
                                }
                            }
                            flags
                        });

                        let mut local = SecretVec::<E>::zeros(stride);
                        let (_, rest) = local.split_at_mut(range3_pts + range4_pts);
                        let (f_sum, low_sum) = rest.split_at_mut(gate_pts);
                        let pairs = clen / 2;
                        if all_bool {
                            let m0 = mats[0].as_ref().expect("m0");
                            let mut acc = [BaseProduct::default(); 3];
                            for py in 0..pairs {
                                let i = 2 * py;
                                let j = i + 1;
                                let h = eq_tail[(first / 2) + py];
                                let a0 = m0[i];
                                let a1 = m0[j];
                                let a2 = a1 + (a1 - a0);
                                acc[0].accumulate(a0 * (a0 - one), h);
                                acc[1].accumulate(a1 * (a1 - one), h);
                                acc[2].accumulate(a2 * (a2 - one), h);
                            }
                            for (o, a) in low_sum.iter_mut().zip(acc) {
                                *o = a.value();
                            }
                        } else if use_power_rows && !chunk_has_s {
                            let m0 = mats[0].as_ref().expect("m0");
                            let m1 = mats[1].as_ref().expect("m1");
                            let m2 = mats[2].as_ref().expect("m2");
                            let mut acc = [BaseProduct::default(); 3];
                            for py in 0..pairs {
                                let i = 2 * py;
                                let j = i + 1;
                                let h = eq_tail[(first / 2) + py];
                                let a0 = m0[i];
                                let a1 = m0[j];
                                let b0 = m1[i];
                                let b1 = m1[j];
                                let c0 = m2[i];
                                let c1 = m2[j];
                                let a2 = a1 + (a1 - a0);
                                let b2 = b1 + (b1 - b0);
                                let c2 = c1 + (c1 - c0);
                                acc[0].accumulate(a0 * b0 - c0, h);
                                acc[1].accumulate(a1 * b1 - c1, h);
                                acc[2].accumulate(a2 * b2 - c2, h);
                            }
                            for (o, a) in low_sum.iter_mut().zip(acc) {
                                *o = a.value();
                            }
                        } else if use_power_rows {
                            let m0 = mats[0].as_ref().expect("m0");
                            let m1 = mats[1].as_ref().expect("m1");
                            let m2 = mats[2].as_ref().expect("m2");
                            let m3 = mats[3].as_ref().expect("m3");
                            let hs = has_s_rows.as_deref();
                            let mut low_acc = [BaseProduct::default(); 3];
                            let mut pow_acc = [BaseProduct::default(); 8];
                            let f_len = f_sum.len();
                            for py in 0..pairs {
                                let i = 2 * py;
                                let j = i + 1;
                                let h = eq_tail[(first / 2) + py];
                                let a0 = m0[i];
                                let a1 = m0[j];
                                let b0 = m1[i];
                                let b1 = m1[j];
                                let c0 = m2[i];
                                let c1 = m2[j];
                                let a2 = a1 + (a1 - a0);
                                let b2 = b1 + (b1 - b0);
                                let c2 = c1 + (c1 - c0);
                                low_acc[0].accumulate(a0 * b0 - c0, h);
                                low_acc[1].accumulate(a1 * b1 - c1, h);
                                low_acc[2].accumulate(a2 * b2 - c2, h);
                                if hs.is_some_and(|flags| flags[i] || flags[j]) {
                                    let a = m3[i];
                                    let b = m3[j];
                                    let a2 = a * a;
                                    let b2 = b * b;
                                    let a3 = a2 * a;
                                    let a2b = a2 * b;
                                    let ab2 = a * b2;
                                    let b3 = b2 * b;
                                    let a4 = a2 * a2;
                                    let b4 = b2 * b2;
                                    pow_acc[0].accumulate(a4 * a3, h);
                                    pow_acc[1].accumulate(a4 * a2b, h);
                                    pow_acc[2].accumulate(a4 * ab2, h);
                                    pow_acc[3].accumulate(a4 * b3, h);
                                    pow_acc[4].accumulate(b4 * a3, h);
                                    pow_acc[5].accumulate(b4 * a2b, h);
                                    pow_acc[6].accumulate(b4 * ab2, h);
                                    pow_acc[7].accumulate(b4 * b3, h);
                                }
                            }
                            for (o, a) in low_sum.iter_mut().zip(low_acc) {
                                *o = a.value();
                            }
                            for (o, a) in f_sum.iter_mut().zip(&pow_acc[..f_len]) {
                                *o = a.value();
                            }
                        } else {
                            let mut lines = SecretVec::<Fq>::zeros(2 * s_count);
                            let zero_fq = Secret::new(Fq::ZERO);
                            let mut f_acc = SecretVec::<BaseProduct>::zeros(f_sum.len());
                            for py in 0..pairs {
                                let i = 2 * py;
                                let j = i + 1;
                                let h = eq_tail[(first / 2) + py];
                                let (vals, d) = lines.split_at_mut(s_count);
                                for ((x, d), m) in vals.iter_mut().zip(d.iter_mut()).zip(&mats) {
                                    let (vi, vj) = match m {
                                        Some(buf) => (buf[i], buf[j]),
                                        None => (zero_fq, zero_fq),
                                    };
                                    (*x, *d) = (vi, vj - vi);
                                }
                                for acc in f_acc.iter_mut() {
                                    acc.accumulate(f_at(&f_powers[run_idx], vals), h);
                                    vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
                                }
                            }
                            for (o, &a) in f_sum.iter_mut().zip(f_acc.iter()) {
                                *o = a.value();
                            }
                        }
                        for v in local.iter_mut() {
                            *v = *v * beta;
                        }
                        (run_idx, ci, BaseChunk { all_bool, has_s: chunk_has_s, has_s_rows, mats }, local)
                    })
                })
                .collect()
        });

        let mut total_sums = SecretVec::<E>::zeros(stride);
        let mut run_chunks: Vec<Vec<Option<BaseChunk>>> = rows_lens
            .iter()
            .map(|&rlen| (0..rlen.div_ceil(BASE_CHUNK)).map(|_| None).collect())
            .collect();
        for (run_idx, ci, chunk, local) in results {
            run_chunks[run_idx][ci] = Some(chunk);
            for (dst, &v) in total_sums.iter_mut().zip(local.iter()) {
                *dst = *dst + v;
            }
        }

        if has_lanes {
            const LANE_PAIR_CHUNK: usize = 2048;
            let mut lane_work: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
            for (run_idx, inst) in instances.iter().enumerate() {
                let z_len = kept(inst.setup.direct_cols(), 1usize << rounds);
                for &(start, end) in inst.setup.lane_ranges() {
                    let end = end.min(z_len);
                    if start >= end {
                        continue;
                    }
                    let pair_lo = start / 2;
                    let pair_hi = end.div_ceil(2);
                    let mut p = pair_lo;
                    while p < pair_hi {
                        let p_end = (p + LANE_PAIR_CHUNK).min(pair_hi);
                        lane_work.push((run_idx, start, end, p, p_end));
                        p = p_end;
                    }
                }
            }
            let lane_sums = crate::support::par::on_large_stacks(|| {
                lane_work
                    .into_par_iter()
                    .fold(
                        || SecretVec::<E>::zeros(stride),
                        |mut out, (run_idx, range_start, range_end, p_start, p_end)| {
                            crate::support::backend::with_dit(|| {
                                let z_priv = &instances[run_idx].z_priv;
                                let beta = betas[run_idx];
                                let mut r3_acc = [BaseProduct::default(); 4];
                                let mut r4_acc = [BaseProduct::default(); 5];
                                let zero_fq = Secret::new(Fq::ZERO);
                                for (y, &h) in eq_tail.iter().enumerate().take(p_end).skip(p_start) {
                                    let i = 2 * y;
                                    let j = i + 1;
                                    let l0 = i >= range_start && i < range_end;
                                    let l1 = j >= range_start && j < range_end;
                                    let w0 = if l0 { z_priv.get(i).copied().unwrap_or(zero_fq) } else { zero_fq };
                                    let w1 = if l1 { z_priv.get(j).copied().unwrap_or(zero_fq) } else { zero_fq };
                                    let dw = w1 - w0;
                                    if l0 && l1 {
                                        let mut w = w0;
                                        for acc in &mut r3_acc[..range3_pts] {
                                            acc.accumulate(range_fq(w), h);
                                            w = w + dw;
                                        }
                                    } else {
                                        let mut w = w0;
                                        let mut l_val = if l0 { Fq::ONE } else { Fq::ZERO };
                                        let dl = if l1 { Fq::ONE } else { Fq::ZERO } - l_val;
                                        for acc in &mut r4_acc[..range4_pts] {
                                            acc.accumulate(range_fq(w) * l_val, h);
                                            w = w + dw;
                                            l_val += dl;
                                        }
                                    }
                                }
                                for (dst, acc) in out[..range3_pts].iter_mut().zip(&r3_acc[..range3_pts]) {
                                    *dst = *dst + acc.value() * beta;
                                }
                                for (dst, acc) in out[range3_pts..range3_pts + range4_pts].iter_mut().zip(&r4_acc[..range4_pts]) {
                                    *dst = *dst + acc.value() * beta;
                                }
                            });
                            out
                        },
                    )
                    .reduce(|| SecretVec::<E>::zeros(stride), add)
            });
            for (dst, &v) in total_sums.iter_mut().zip(lane_sums.iter()) {
                *dst = *dst + v;
            }
        }

        let round0_evals = finish_round_sums(
            &total_sums,
            RoundShape { range3_pts, range4_pts, gate_pts, low_pts, points, power_moments: use_power_rows },
            E::ONE,
            gamma,
        );

        let runs = instances
            .iter()
            .zip(setup_of)
            .zip(f_powers)
            .zip(rows_lens)
            .zip(run_chunks)
            .map(|((((inst, setup_idx), f), rows_len), chunks)| BaseRun {
                setup_idx,
                f,
                rows_len,
                s_count: inst.setup.verifier_key().shape().s(),
                z_priv: &inst.z_priv,
                lane_ranges: inst.setup.lane_ranges(),
                chunks: chunks.into_iter().map(|c| c.expect("chunk built")).collect(),
            })
            .collect();

        Self {
            phase: DirectPhase::Base(BasePhase {
                runs,
                setup_lane_ranges,
                betas: betas.to_vec(),
                use_power_rows,
                has_lanes,
                gamma,
                alpha: alpha.to_vec(),
                rounds,
                points,
                round0_evals: Some(round0_evals),
            }),
        }
    }

    fn final_values(&self) -> Option<Vec<SecretVec<E>>> {
        match &self.phase {
            DirectPhase::Ext(ext) if ext.bound == ext.rounds => {
                let zero = Secret::new(E::ZERO);
                let one = Secret::new(E::ONE);
                match &ext.storage {
                    ExtStorage::Flat { runs, .. } => Some(
                        runs.iter()
                            .map(|run| {
                                let mut out = Vec::with_capacity(1 + run.mats.len());
                                out.push(run.z.first().copied().unwrap_or(zero));
                                for m in &run.mats {
                                    out.push(m.first().copied().unwrap_or(zero));
                                }
                                SecretVec::from_secrets(out)
                            })
                            .collect(),
                    ),
                    ExtStorage::Chunked { runs, .. } => Some(
                        runs.iter()
                            .map(|run| {
                                let mut out = Vec::with_capacity(1 + run.s_count);
                                let zv = run
                                    .z_chunks
                                    .first()
                                    .and_then(|o| o.as_ref())
                                    .and_then(|v| v.first().copied())
                                    .unwrap_or(zero);
                                out.push(zv);
                                match run.chunks.first() {
                                    None => {
                                        for _ in 0..run.s_count {
                                            out.push(zero);
                                        }
                                    }
                                    Some(ch) => {
                                        for l in 0..run.s_count {
                                            let v = if let Some(m) = &ch.mats[l] {
                                                m.first().copied().unwrap_or(zero)
                                            } else if ch.all_bool && l == 1 {
                                                ch.mats[0].as_ref().expect("m0")[0] - one
                                            } else {
                                                zero
                                            };
                                            out.push(v);
                                        }
                                    }
                                }
                                SecretVec::from_secrets(out)
                            })
                            .collect(),
                    ),
                }
            }
            _ => None,
        }
    }
}

fn find_setup<'a>(instances: &[&'a DirectFresh<'a>], ptr: *const LaneSetup) -> &'a LaneSetup {
    instances
        .iter()
        .find(|inst| core::ptr::eq(inst.setup, ptr))
        .expect("unique setup came from instances")
        .setup
}

impl DirectFreshTables<'_> {
    fn quotient_evaluations(&mut self) -> SecretVec<E> {
        match &mut self.phase {
            DirectPhase::Base(base) => base.round0_evals.take().expect("round 0 evals"),
            DirectPhase::Ext(ext) => ext.evals(),
            DirectPhase::Moving => unreachable!("the phases move inside bind"),
        }
    }

    fn bind(&mut self, r: E) {
        match &mut self.phase {
            DirectPhase::Base(_) => {
                let DirectPhase::Base(base) = core::mem::replace(&mut self.phase, DirectPhase::Moving) else {
                    unreachable!("matched above");
                };
                self.phase = DirectPhase::Ext(base.bind_to_ext(r));
            }
            DirectPhase::Ext(ext) => ext.bind(r),
            DirectPhase::Moving => unreachable!("the phases move inside bind"),
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/direct_split.rs"]
mod direct_split;
