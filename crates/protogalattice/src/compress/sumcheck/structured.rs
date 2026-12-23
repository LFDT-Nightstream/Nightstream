//! Structured main sum-check prover for lookup-bearing compression witnesses.
//!
//! Exploits the structure of the four lookup tables `(check, sum, inv, scaled)` to avoid
//! materializing all four at full length:
//! - `check(x) * scaled(x)` is tracked in a square-root split table ([`ScaledTracker`]),
//! - `check(x) = xi * eq(beta, x)` is factored analytically in L1 tiles ([`eq_tiles_for_round`]),
//! - `sum(x) * inv(x)` is accumulated inline with constant `sum = lambda`,
//! - only the single bound inverse column `inv` is stored across rounds (4x smaller than `[E; 4]`).

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{E, Fq};
use rayon::prelude::*;

use super::super::layout::Slice;
use super::super::lookup;
use super::super::transcript::Rounds;
use super::super::weights;
use super::{BaseProductSum, Block, First, LookupTail, PAIRS_PER_TASK, ProductSum, Round, UnreducedSum, WEIGHT_CHUNK, WitnessCell, add, coefficients, prove};
use crate::support::sumcheck::{eq_table, eval};

pub(crate) struct LookupSlice<'a> {
    pub(crate) slice: Slice,
    pub(crate) beta: &'a [E],
    pub(crate) xi: E,
    pub(crate) lambda: E,
    pub(crate) inverse: Vec<E>,
    pub(crate) scaled: Vec<E>,
}

pub(crate) struct StructuredLookup<'a> {
    pub(crate) codes: &'a [u16],
    pub(crate) slices: Vec<LookupSlice<'a>>,
}

struct ScaledTracker {
    vars: usize,
    split: usize,
    block_vars: usize,
    factor: E,
    active: Vec<E>,
    deferred_chunks: Vec<Option<E>>,
}

impl ScaledTracker {
    fn new(slice: &LookupSlice<'_>, codes: &[u16], block_vars: usize, deferred_chunks: Vec<Option<E>>) -> Self {
        let vars = slice.slice.vars;
        let split = (vars / 2).min(block_vars - 1);
        let lo_len = 1usize << split;
        let hi_len = 1usize << (vars - split);
        let eq_hi = eq_table(&slice.beta[split..vars], 1);
        let scaled = &slice.scaled;
        const H_CHUNK: usize = 256;
        const U_TILE: usize = 256;
        let fill_chunk = |rows: &[u16], h_base: usize| -> Vec<E> {
            let mut out = vec![E::ZERO; lo_len];
            let chunk_rows = rows.len() / lo_len;
            for u_start in (0..lo_len).step_by(U_TILE) {
                let u_len = U_TILE.min(lo_len - u_start);
                let mut acc = [ProductSum::default(); U_TILE];
                for local_h in 0..chunk_rows {
                    let eq_h = eq_hi[h_base + local_h];
                    let row = &rows[local_h * lo_len + u_start..local_h * lo_len + u_start + u_len];
                    for (sum, &code) in acc[..u_len].iter_mut().zip(row) {
                        if let Some(&val) = scaled.get(usize::from(code)) {
                            sum.add(val, eq_h);
                        }
                    }
                }
                for (dst, sum) in out[u_start..u_start + u_len].iter_mut().zip(&acc[..u_len]) {
                    *dst = sum.value();
                }
            }
            out
        };
        let lo_table = if !deferred_chunks.is_empty() {
            let block_len = 1usize << block_vars;
            let rows_per_chunk = 1usize << (block_vars - split);
            let mut deferred_const = E::ZERO;
            let mut active_indices = Vec::new();
            for (chunk_idx, &val) in deferred_chunks.iter().enumerate() {
                if let Some(zero_scaled) = val {
                    let h0 = chunk_idx * rows_per_chunk;
                    let eq_sum = eq_hi[h0..h0 + rows_per_chunk].iter().copied().fold(E::ZERO, |a, b| a + b);
                    deferred_const += zero_scaled * eq_sum;
                } else {
                    active_indices.push(chunk_idx);
                }
            }
            let mut out = active_indices
                .into_par_iter()
                .map(|chunk_idx| fill_chunk(&codes[chunk_idx * block_len..(chunk_idx + 1) * block_len], chunk_idx * rows_per_chunk))
                .reduce(
                    || vec![E::ZERO; lo_len],
                    |mut left, right| {
                        for (a, b) in left.iter_mut().zip(right) {
                            *a += b;
                        }
                        left
                    },
                );
            if deferred_const != E::ZERO {
                for v in &mut out {
                    *v += deferred_const;
                }
            }
            out
        } else if hi_len <= H_CHUNK {
            fill_chunk(codes, 0)
        } else {
            codes
                .par_chunks_exact(H_CHUNK * lo_len)
                .enumerate()
                .map(|(chunk_idx, rows)| fill_chunk(rows, chunk_idx * H_CHUNK))
                .reduce(
                    || vec![E::ZERO; lo_len],
                    |mut left, right| {
                        for (a, b) in left.iter_mut().zip(right) {
                            *a += b;
                        }
                        left
                    },
                )
        };
        Self { vars, split, block_vars, factor: slice.xi, active: lo_table, deferred_chunks }
    }

    fn eval_round(&self, r: usize, beta: &[E]) -> [E; 2] {
        let end = if r < self.split { self.split } else { self.vars };
        let eq_rest = eq_table(&beta[r + 1..end], 1);
        let (mut s0, mut s1) = (ProductSum::default(), ProductSum::default());
        for (&[lo, hi], &eq) in self.active.as_chunks::<2>().0.iter().zip(&eq_rest) {
            s0.add(lo, eq);
            s1.add(hi, eq);
        }
        let (q0, q1) = (s0.value(), s1.value());
        let q2 = q1 + q1 - q0;
        let b = beta[r];
        [self.factor * (E::ONE - b) * q0, self.factor * (b + b + b - E::ONE) * q2]
    }

    fn bind(&mut self, r: usize, challenge: E, beta: &[E], point: &[E], codes: &[u16], scaled: &[E]) {
        self.factor *= (E::ONE - beta[r]).fused_lerp(beta[r], challenge);
        if r + 1 == self.split {
            let lo_len = 1usize << self.split;
            let rows_shift = self.block_vars - self.split;
            let eq_r_lo = eq_table(&point[..self.split], 1);
            let deferred = &self.deferred_chunks;
            let hi_table: Vec<E> = if scaled.len() <= 2048 && lo_len >= 64 {
                codes
                    .par_chunks_exact(lo_len)
                    .enumerate()
                    .map_init(
                        || vec![[0u128; 2]; scaled.len()],
                        |bins, (h, row)| {
                            if let Some(Some(zero_scaled)) = deferred.get(h >> rows_shift) {
                                return *zero_scaled;
                            }
                            for (&code, &w) in row.iter().zip(&eq_r_lo) {
                                let idx = usize::from(code);
                                if idx < bins.len() {
                                    bins[idx][0] += u128::from(w.re.get());
                                    bins[idx][1] += u128::from(w.im.get());
                                }
                            }
                            let mut sum = ProductSum::default();
                            for (bin, &s) in bins.iter_mut().zip(scaled) {
                                if bin[0] != 0 || bin[1] != 0 {
                                    let w = E { re: Fq::from_u160(bin[0], 0), im: Fq::from_u160(bin[1], 0) };
                                    sum.add(w, s);
                                    *bin = [0; 2];
                                }
                            }
                            sum.value()
                        },
                    )
                    .collect()
            } else {
                codes
                    .par_chunks_exact(lo_len)
                    .enumerate()
                    .map(|(h, row)| {
                        if let Some(Some(zero_scaled)) = deferred.get(h >> rows_shift) {
                            return *zero_scaled;
                        }
                        let mut sum = ProductSum::default();
                        for (&code, &w) in row.iter().zip(&eq_r_lo) {
                            if let Some(&s) = scaled.get(usize::from(code)) {
                                sum.add(w, s);
                            }
                        }
                        sum.value()
                    })
                    .collect()
            };
            self.active = hi_table;
        } else {
            let ch_im2 = challenge.im + challenge.im;
            let half = self.active.len() / 2;
            for i in 0..half {
                self.active[i] = self.active[2 * i].fused_lerp_pre(self.active[2 * i + 1], challenge, ch_im2);
            }
            self.active.truncate(half);
        }
    }
}

struct StructuredBlock<'a> {
    entries: &'a mut [[E; 2]],
    len: usize,
    inv: Vec<E>,
    slice_chunk: Option<(usize, usize)>,
    deferred_inv: Option<E>,
}

type BlockRoundAccum = ([E; 2], Option<(usize, [E; 3], [E; 2])>);

fn eq_tiles_for_round(beta: &[E], r: usize, block_vars: usize) -> (Vec<(E, Fq)>, Vec<E>) {
    let local_bits = block_vars - 1 - r;
    let tile_bits = local_bits.min(8);
    let eq_lo = eq_table(&beta[r + 1..r + 1 + tile_bits], 1).into_iter().map(|e| (e, e.im + e.im)).collect();
    let eq_hi = eq_table(&beta[r + 1 + tile_bits..block_vars], 1);
    (eq_lo, eq_hi)
}

fn combine_structured_round(
    r: usize,
    wg: [E; 2],
    wci_by_slice: &[[E; 3]],
    inv_by_slice: &[[E; 2]],
    slices: &[LookupSlice<'_>],
    trackers: &[ScaledTracker],
) -> [E; 3] {
    let mut zero = wg[0];
    let mut two = wg[1];
    let mut cubic = E::ZERO;
    for (si, (slice, tracker)) in slices.iter().zip(trackers).enumerate() {
        let b = slice.beta[r];
        let [cs0, cs2] = tracker.eval_round(r, slice.beta);
        let [inv0, inv1] = inv_by_slice[si];
        let [u0, u2, uq] = wci_by_slice[si];
        zero += cs0 + slice.lambda * inv0 - tracker.factor * (E::ONE - b) * u0;
        two += cs2 + slice.lambda * (inv1 + inv1 - inv0) - tracker.factor * (b + b + b - E::ONE) * u2;
        cubic -= tracker.factor * (b + b - E::ONE) * uq;
    }
    [zero, two, cubic]
}

fn fold_block_accums(accums: Vec<BlockRoundAccum>, num_slices: usize) -> ([E; 2], Vec<[E; 3]>, Vec<[E; 2]>) {
    let mut wg = [E::ZERO; 2];
    let mut wci = vec![[E::ZERO; 3]; num_slices];
    let mut inv = vec![[E::ZERO; 2]; num_slices];
    for (bwg, lu) in accums {
        wg[0] += bwg[0];
        wg[1] += bwg[1];
        if let Some((si, u, s)) = lu {
            wci[si] = add(wci[si], u);
            inv[si] = add(inv[si], s);
        }
    }
    (wg, wci, inv)
}

#[inline(always)]
fn add_base_wg_pair(wg0: &mut BaseProductSum, wg2: &mut BaseProductSum, w0: Fq, w1: Fq, g0: E, g1: E) {
    wg0.add(w0, g0);
    wg2.add(w1 + (w1 - w0), g1 + (g1 - g0));
}

#[inline(always)]
fn add_ext_wg_pair<const LOOKUP: bool>(wg0: &mut ProductSum, wg2: &mut ProductSum, [wl, gl]: [E; 2], [wh, gh]: [E; 2]) {
    wg0.add(wl, gl);
    let dw = wh - wl;
    let dg = gh - gl;
    if LOOKUP {
        wg2.add(wh + dw, gh + dg);
    } else {
        wg2.add(dw, dg);
    }
}

#[inline(always)]
fn bind_base_quad(ep: &mut [[E; 2]; 2], [w00, w01, w10, w11]: [Fq; 4], ch0: (E, Fq), s0: &mut ProductSum, s2: &mut ProductSum) {
    let [g00, g01] = ep[0];
    let [g10, g11] = ep[1];
    let low = [E::fused_lerp_base(w00, w01, ch0.0), g00.fused_lerp_pre(g01, ch0.0, ch0.1)];
    let high = [E::fused_lerp_base(w10, w11, ch0.0), g10.fused_lerp_pre(g11, ch0.0, ch0.1)];
    ep[0] = low;
    ep[1] = high;
    add_ext_wg_pair::<true>(s0, s2, low, high);
}

#[derive(Default)]
struct WciTileAcc {
    u0: ProductSum,
    u1: ProductSum,
    uq: ProductSum,
}

impl WciTileAcc {
    #[inline(always)]
    fn add_bound(&mut self, [wl, wh]: [E; 2], [il, ih]: [E; 2], (eq, eq_im2): (E, Fq)) {
        let ai0 = il.mul_pre(eq, eq_im2);
        let ai1 = ih.mul_pre(eq, eq_im2);
        self.u0.add(wl, ai0);
        self.u1.add(wh, ai1);
        self.uq.add(wh - wl, ai1 - ai0);
    }

    #[inline(always)]
    fn finish(self, wci_total: &mut [E; 3], eq_h: E) {
        let v0 = self.u0.value();
        let v1 = self.u1.value();
        let vq = self.uq.value();
        let v2 = (v1 + v1) - v0 + (vq + vq);
        wci_total[0] += v0 * eq_h;
        wci_total[1] += v2 * eq_h;
        wci_total[2] += vq * eq_h;
    }
}

#[derive(Default)]
struct LookupBlockAcc {
    wg0: ProductSum,
    wg2: ProductSum,
    inv0: UnreducedSum,
    inv1: UnreducedSum,
    wci: [E; 3],
}

impl LookupBlockAcc {
    #[inline(always)]
    fn add_bound_pair(&mut self, tile: &mut WciTileAcc, low: [E; 2], high: [E; 2], invs: [E; 2], eq: (E, Fq)) {
        add_ext_wg_pair::<true>(&mut self.wg0, &mut self.wg2, low, high);
        self.inv0.add(invs[0]);
        self.inv1.add(invs[1]);
        tile.add_bound([low[0], high[0]], invs, eq);
    }

    #[inline(always)]
    fn finish(self, si: usize, eq_c: E) -> BlockRoundAccum {
        let wci = self.wci.map(|v| v * eq_c);
        ([self.wg0.value(), self.wg2.value()], Some((si, wci, [self.inv0.value(), self.inv1.value()])))
    }
}

pub(super) fn bind_entries_pair<const LOOKUP: bool>(entries: &mut [[E; 2]], len: usize, challenge: E, ch_im2: Fq) -> ([E; 2], usize) {
    let pairs = len.div_ceil(2);
    let mut wg = [E::ZERO; 2];
    let full_quads = len / 4;
    for start_q in (0..full_quads).step_by(PAIRS_PER_TASK) {
        let end_q = (start_q + PAIRS_PER_TASK).min(full_quads);
        let mut s0 = ProductSum::default();
        let mut s1 = ProductSum::default();
        for q in start_q..end_q {
            let src = 4 * q;
            let dst = 2 * q;
            let [w0, g0] = entries[src];
            let [w1, g1] = entries[src + 1];
            let [w2, g2] = entries[src + 2];
            let [w3, g3] = entries[src + 3];
            let low = [w0.fused_lerp_pre(w1, challenge, ch_im2), g0.fused_lerp_pre(g1, challenge, ch_im2)];
            let high = [w2.fused_lerp_pre(w3, challenge, ch_im2), g2.fused_lerp_pre(g3, challenge, ch_im2)];
            entries[dst] = low;
            entries[dst + 1] = high;
            add_ext_wg_pair::<LOOKUP>(&mut s0, &mut s1, low, high);
        }
        wg[0] += s0.value();
        wg[1] += s1.value();
    }
    if 2 * full_quads < pairs {
        let at = |entries: &[[E; 2]], i: usize| if i < len { entries[i] } else { [E::ZERO; 2] };
        let mut s0 = ProductSum::default();
        let mut s1 = ProductSum::default();
        for pair in (2 * full_quads..pairs).step_by(2) {
            let a0 = at(entries, 2 * pair);
            let a1 = at(entries, 2 * pair + 1);
            let low = [a0[0].fused_lerp_pre(a1[0], challenge, ch_im2), a0[1].fused_lerp_pre(a1[1], challenge, ch_im2)];
            entries[pair] = low;
            let high = if pair + 1 < pairs {
                let b0 = at(entries, 2 * (pair + 1));
                let b1 = at(entries, 2 * (pair + 1) + 1);
                let h = [b0[0].fused_lerp_pre(b1[0], challenge, ch_im2), b0[1].fused_lerp_pre(b1[1], challenge, ch_im2)];
                entries[pair + 1] = h;
                h
            } else {
                [E::ZERO; 2]
            };
            add_ext_wg_pair::<LOOKUP>(&mut s0, &mut s1, low, high);
        }
        wg[0] += s0.value();
        wg[1] += s1.value();
    }
    (wg, pairs)
}

const MIN_BLOCK_VARS: usize = 6;

/// Checks the structural invariants guaranteed by the production prover (`prover.rs`):
/// non-empty, non-overlapping, power-of-two aligned lookup slices of at least 64 cells,
/// `weights` in canonical `WEIGHT_CHUNK` chunks covering `witness` and every lookup slice
/// with a multiple-of-4 cell count, and `codes` covering `0..span_end`.
pub(crate) fn fast_path_block_vars<W: WitnessCell>(witness: &[W], weights: &[Vec<E>], lookup: &StructuredLookup<'_>, rounds: usize, deferred: bool) -> Option<usize> {
    const CHUNK_VARS: usize = WEIGHT_CHUNK.trailing_zeros() as usize;
    if lookup.slices.is_empty() || rounds < 2 {
        return None;
    }
    let min_slice_vars = lookup.slices.iter().map(|s| s.slice.vars).min()?;
    if min_slice_vars < MIN_BLOCK_VARS {
        return None;
    }
    let block_vars = CHUNK_VARS.min(min_slice_vars);
    if deferred && block_vars != CHUNK_VARS {
        return None;
    }
    let block_len = 1usize << block_vars;
    let total_cells = witness.len();
    if total_cells == 0 || !total_cells.is_multiple_of(4) {
        return None;
    }
    if 1usize.checked_shl(rounds as u32).is_none_or(|cap| total_cells > cap) {
        return None;
    }
    if deferred {
        let expected_chunks = total_cells.div_ceil(WEIGHT_CHUNK);
        if weights.len() != expected_chunks {
            return None;
        }
        for (i, chunk) in weights.iter().enumerate() {
            let expected_len = (total_cells - i * WEIGHT_CHUNK).min(WEIGHT_CHUNK);
            if chunk.len() != expected_len && !(chunk.is_empty() && expected_len == WEIGHT_CHUNK) {
                return None;
            }
        }
    } else {
        let total_weights: usize = weights.iter().map(Vec::len).sum();
        if total_cells != total_weights {
            return None;
        }
        if let Some((last, init)) = weights.split_last()
            && (last.is_empty() || last.len() > WEIGHT_CHUNK || init.iter().any(|c| c.len() != WEIGHT_CHUNK))
        {
            return None;
        }
    }
    let mut span_end = 0usize;
    for (i, s) in lookup.slices.iter().enumerate() {
        if s.beta.len() < s.slice.vars || !s.slice.offset.is_multiple_of(block_len) {
            return None;
        }
        let r = s.slice.range();
        span_end = span_end.max(r.end);
        if lookup.slices[i + 1..].iter().any(|other| {
            let o = other.slice.range();
            r.start < o.end && o.start < r.end
        }) {
            return None;
        }
    }
    if lookup.codes.len() < span_end || total_cells < span_end {
        return None;
    }
    Some(block_vars)
}

#[allow(clippy::too_many_arguments)]
fn prove_fallback<W: WitnessCell>(
    transcript: &mut impl Rounds<4>,
    witness: &[W],
    weights: Vec<Vec<E>>,
    lookup: StructuredLookup<'_>,
    claim: E,
    rounds: usize,
    deferred: bool,
    restore: impl FnOnce(&[E], &mut [[E; 2]]),
    lookup_tails: &[LookupTail],
) -> (Vec<Round>, Vec<E>, E) {
    let eqs: Vec<_> = lookup.slices.iter().map(|s| weights::Equality::new(s.beta).scaled(s.xi)).collect();
    let span = lookup.slices.iter().map(|s| s.slice.range().end).max().unwrap_or(0);
    let lookup_fn = |cell: usize| -> [E; 4] {
        for (s, eq) in lookup.slices.iter().zip(&eqs) {
            if s.slice.range().contains(&cell) {
                let code = lookup.codes.get(cell).copied().unwrap_or(lookup::OUTSIDE);
                let inv = s.inverse.get(usize::from(code)).copied().unwrap_or(E::ZERO);
                let sc = s.scaled.get(usize::from(code)).copied().unwrap_or(E::ZERO);
                return [eq.at(cell - s.slice.offset), s.lambda, inv, sc];
            }
        }
        [E::ZERO; 4]
    };
    prove(transcript, First { witness, weights, initial: None, span, lookup: lookup_fn, lookup_tails }, claim, rounds, deferred, restore)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_structured<W: WitnessCell>(
    transcript: &mut impl Rounds<4>,
    witness: &[W],
    mut weights: Vec<Vec<E>>,
    lookup: StructuredLookup<'_>,
    mut claim: E,
    rounds: usize,
    deferred: bool,
    restore: impl FnOnce(&[E], &mut [[E; 2]]),
    lookup_tails: &[LookupTail],
) -> (Vec<Round>, Vec<E>, E) {
    let Some(block_vars) = fast_path_block_vars(witness, &weights, &lookup, rounds, deferred) else {
        return prove_fallback(transcript, witness, weights, lookup, claim, rounds, deferred, restore, lookup_tails);
    };
    const CHUNK_VARS: usize = WEIGHT_CHUNK.trailing_zeros() as usize;
    let block_len = 1usize << block_vars;
    let span_end = lookup.slices.iter().map(|s| s.slice.range().end).max().unwrap_or(0);
    let codes = lookup.codes;

    if block_vars < CHUNK_VARS {
        let mut flat = Vec::with_capacity(witness.len());
        for chunk in weights {
            flat.extend_from_slice(&chunk);
        }
        weights = flat.chunks(block_len).map(<[E]>::to_vec).collect();
    }

    let num_blocks = weights.len();
    let num_slices = lookup.slices.len();
    let mut chunk_map: Vec<Option<(usize, usize)>> = vec![None; num_blocks];
    for (si, s) in lookup.slices.iter().enumerate() {
        let base = s.slice.offset >> block_vars;
        let count = 1usize << (s.slice.vars - block_vars);
        for k in 0..count {
            chunk_map[base + k] = Some((si, k));
        }
    }

    let eq_chunks: Vec<Vec<E>> = lookup.slices.iter().map(|s| eq_table(&s.beta[block_vars..s.slice.vars], 1)).collect();
    let mut trackers: Vec<ScaledTracker> = lookup
        .slices
        .iter()
        .map(|s| {
            let deferred_chunks = if deferred {
                let base = s.slice.offset >> block_vars;
                let count = 1usize << (s.slice.vars - block_vars);
                let mut map = Vec::with_capacity(count);
                let mut any = false;
                for k in 0..count {
                    if weights[base + k].is_empty() {
                        let code = codes[s.slice.offset + k * block_len];
                        let val = s.scaled.get(usize::from(code)).copied().unwrap_or(E::ZERO);
                        map.push(Some(val));
                        any = true;
                    } else {
                        map.push(None);
                    }
                }
                if any { map } else { Vec::new() }
            } else {
                Vec::new()
            };
            ScaledTracker::new(s, &codes[s.slice.range()], block_vars, deferred_chunks)
        })
        .collect();

    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut push_round = |[zero, two, cubic]: [E; 3], point: &mut Vec<E>| {
        let coeffs = coefficients(zero, claim - zero, two, cubic);
        let ch = transcript.round(&coeffs);
        claim = eval(&coeffs, ch);
        messages.push(coeffs);
        point.push(ch);
        ch
    };

    let eq_tiles_r0: Vec<_> = lookup.slices.iter().map(|s| eq_tiles_for_round(s.beta, 0, block_vars)).collect();
    let r0_accums: Vec<BlockRoundAccum> = weights
        .par_iter()
        .enumerate()
        .map(|(task, weight_chunk)| {
            let cell_start = task * block_len;
            if deferred && weight_chunk.is_empty() {
                return match chunk_map[task] {
                    None => ([E::ZERO; 2], None),
                    Some((si, _)) => {
                        let zero_inv = lookup.slices[si].inverse.get(usize::from(codes[cell_start])).copied().unwrap_or(E::ZERO);
                        let half = zero_inv.scale(Fq::reduce((block_len / 2) as u64));
                        ([E::ZERO; 2], Some((si, [E::ZERO; 3], [half, half])))
                    }
                };
            }
            let w_chunk = &witness[cell_start..cell_start + weight_chunk.len()];
            match chunk_map[task] {
                None => {
                    let mut wg0 = BaseProductSum::default();
                    let mut wg2 = BaseProductSum::default();
                    for (&[g0, g1], &[w0, w1]) in weight_chunk.as_chunks::<2>().0.iter().zip(w_chunk.as_chunks::<2>().0) {
                        add_base_wg_pair(&mut wg0, &mut wg2, w0.field(), w1.field(), g0, g1);
                    }
                    ([wg0.value(), wg2.value()], None)
                }
                Some((si, k)) => {
                    let inv_dict = &lookup.slices[si].inverse;
                    let (eq_lo, eq_hi) = &eq_tiles_r0[si];
                    let tile_len = eq_lo.len();
                    let g_pairs = weight_chunk.as_chunks::<2>().0;
                    let w_pairs = w_chunk.as_chunks::<2>().0;
                    let c_pairs = codes[cell_start..cell_start + block_len].as_chunks::<2>().0;
                    let mut wg0 = BaseProductSum::default();
                    let mut wg2 = BaseProductSum::default();
                    let mut inv0_sum = UnreducedSum::default();
                    let mut inv1_sum = UnreducedSum::default();
                    let mut wci_total = [E::ZERO; 3];
                    for (tile_idx, &eq_h) in eq_hi.iter().enumerate() {
                        let base_p = tile_idx * tile_len;
                        let mut tile = WciTileAcc::default();
                        for (((&(eq, _), &[g0, g1]), &[w0, w1]), &[c0, c1]) in eq_lo
                            .iter()
                            .zip(&g_pairs[base_p..base_p + tile_len])
                            .zip(&w_pairs[base_p..base_p + tile_len])
                            .zip(&c_pairs[base_p..base_p + tile_len])
                        {
                            let (w0, w1) = (w0.field(), w1.field());
                            add_base_wg_pair(&mut wg0, &mut wg2, w0, w1, g0, g1);
                            let inv0 = inv_dict.get(usize::from(c0)).copied().unwrap_or(E::ZERO);
                            let inv1 = inv_dict.get(usize::from(c1)).copied().unwrap_or(E::ZERO);
                            inv0_sum.add(inv0);
                            inv1_sum.add(inv1);
                            let ew0 = eq.scale(w0);
                            let ew1 = eq.scale(w1);
                            tile.u0.add(ew0, inv0);
                            tile.u1.add(ew1, inv1);
                            tile.uq.add(ew1 - ew0, inv1 - inv0);
                        }
                        tile.finish(&mut wci_total, eq_h);
                    }
                    let eq_c = eq_chunks[si][k];
                    wci_total = wci_total.map(|v| v * eq_c);
                    ([wg0.value(), wg2.value()], Some((si, wci_total, [inv0_sum.value(), inv1_sum.value()])))
                }
            }
        })
        .collect();
    let (wg0, wci0, inv0) = fold_block_accums(r0_accums, num_slices);
    let r0_sums = combine_structured_round(0, wg0, &wci0, &inv0, &lookup.slices, &trackers);
    let ch0 = push_round(r0_sums, &mut point);
    for (s, tracker) in lookup.slices.iter().zip(&mut trackers) {
        tracker.bind(0, ch0, s.beta, &point, &codes[s.slice.range()], &s.scaled);
    }

    let ch0_pair = (ch0, ch0.im + ch0.im);
    let eq_tiles_r1: Vec<_> = lookup.slices.iter().map(|s| eq_tiles_for_round(s.beta, 1, block_vars)).collect();
    let (mut blocks, r1_accums): (Vec<StructuredBlock<'_>>, Vec<BlockRoundAccum>) = weights
        .par_iter_mut()
        .enumerate()
        .map(|(task, weight_chunk)| {
            let cell_start = task * block_len;
            if deferred && weight_chunk.is_empty() {
                let entries = weight_chunk.as_chunks_mut::<2>().0;
                return match chunk_map[task] {
                    None => (StructuredBlock { entries, len: 0, inv: Vec::new(), slice_chunk: None, deferred_inv: None }, ([E::ZERO; 2], None)),
                    Some((si, k)) => {
                        let zero_inv = lookup.slices[si].inverse.get(usize::from(codes[cell_start])).copied().unwrap_or(E::ZERO);
                        let half = zero_inv.scale(Fq::reduce((block_len / 4) as u64));
                        (
                            StructuredBlock { entries, len: 0, inv: Vec::new(), slice_chunk: Some((si, k)), deferred_inv: Some(zero_inv) },
                            ([E::ZERO; 2], Some((si, [E::ZERO; 3], [half, half]))),
                        )
                    }
                };
            }
            let w_chunk = &witness[cell_start..cell_start + weight_chunk.len()];
            let entries = weight_chunk.as_chunks_mut::<2>().0;
            let len = entries.len();
            match chunk_map[task] {
                None => {
                    let mut s0 = ProductSum::default();
                    let mut s2 = ProductSum::default();
                    for (ep, &wq) in entries.as_chunks_mut::<2>().0.iter_mut().zip(w_chunk.as_chunks::<4>().0) {
                        bind_base_quad(ep, wq.map(WitnessCell::field), ch0_pair, &mut s0, &mut s2);
                    }
                    (StructuredBlock { entries, len, inv: Vec::new(), slice_chunk: None, deferred_inv: None }, ([s0.value(), s2.value()], None))
                }
                Some((si, k)) => {
                    let inv_dict = &lookup.slices[si].inverse;
                    let (eq_lo, eq_hi) = &eq_tiles_r1[si];
                    let tile_len = eq_lo.len();
                    let w_quads = w_chunk.as_chunks::<4>().0;
                    let c_quads = codes[cell_start..cell_start + block_len].as_chunks::<4>().0;
                    let mut inv = Vec::with_capacity(len);
                    let mut acc = LookupBlockAcc::default();
                    for (tile_idx, &eq_h) in eq_hi.iter().enumerate() {
                        let base_q = tile_idx * tile_len;
                        let e_tile = entries[2 * base_q..2 * (base_q + tile_len)].as_chunks_mut::<2>().0;
                        let mut tile = WciTileAcc::default();
                        for (((&eq, ep), &[w00, w01, w10, w11]), &[c00, c01, c10, c11]) in eq_lo
                            .iter()
                            .zip(e_tile)
                            .zip(&w_quads[base_q..base_q + tile_len])
                            .zip(&c_quads[base_q..base_q + tile_len])
                        {
                            let [g00, g01] = ep[0];
                            let [g10, g11] = ep[1];
                            let low = [E::fused_lerp_base(w00.field(), w01.field(), ch0_pair.0), g00.fused_lerp_pre(g01, ch0_pair.0, ch0_pair.1)];
                            let high = [E::fused_lerp_base(w10.field(), w11.field(), ch0_pair.0), g10.fused_lerp_pre(g11, ch0_pair.0, ch0_pair.1)];
                            ep[0] = low;
                            ep[1] = high;
                            let i00 = inv_dict.get(usize::from(c00)).copied().unwrap_or(E::ZERO);
                            let i01 = inv_dict.get(usize::from(c01)).copied().unwrap_or(E::ZERO);
                            let i10 = inv_dict.get(usize::from(c10)).copied().unwrap_or(E::ZERO);
                            let i11 = inv_dict.get(usize::from(c11)).copied().unwrap_or(E::ZERO);
                            let il = i00.fused_lerp_pre(i01, ch0_pair.0, ch0_pair.1);
                            let ih = i10.fused_lerp_pre(i11, ch0_pair.0, ch0_pair.1);
                            inv.push(il);
                            inv.push(ih);
                            acc.add_bound_pair(&mut tile, low, high, [il, ih], eq);
                        }
                        tile.finish(&mut acc.wci, eq_h);
                    }
                    let accum = acc.finish(si, eq_chunks[si][k]);
                    (StructuredBlock { entries, len, inv, slice_chunk: Some((si, k)), deferred_inv: None }, accum)
                }
            }
        })
        .unzip();
    let (wg1, wci1, inv1) = fold_block_accums(r1_accums, num_slices);
    let mut sums = combine_structured_round(1, wg1, &wci1, &inv1, &lookup.slices, &trackers);

    let mut remaining = rounds - 2;
    let mut width = block_len / 2;
    while remaining != 0 && width > 2 {
        let r_prev = point.len();
        let ch = push_round(sums, &mut point);
        let ch_im2 = ch.im + ch.im;
        let r_next = point.len();
        for (s, tracker) in lookup.slices.iter().zip(&mut trackers) {
            tracker.bind(r_prev, ch, s.beta, &point, &codes[s.slice.range()], &s.scaled);
        }
        let eq_tiles: Vec<_> = lookup.slices.iter().map(|s| eq_tiles_for_round(s.beta, r_next, block_vars)).collect();
        width = width.div_ceil(2);
        let deferred_half_count = Fq::reduce((width / 2) as u64);
        let step_block = |block: &mut StructuredBlock<'_>| {
            if deferred && block.len == 0 {
                return match (block.slice_chunk, block.deferred_inv) {
                    (Some((si, _)), Some(zero_inv)) => {
                        let half = zero_inv.scale(deferred_half_count);
                        ([E::ZERO; 2], Some((si, [E::ZERO; 3], [half, half])))
                    }
                    _ => ([E::ZERO; 2], None),
                };
            }
            match block.slice_chunk {
                None => {
                    let (wg, new_len) = bind_entries_pair::<true>(block.entries, block.len, ch, ch_im2);
                    block.len = new_len;
                    (wg, None)
                }
                Some((si, k)) => {
                    let (eq_lo, eq_hi) = &eq_tiles[si];
                    let tile_len = eq_lo.len();
                    let new_len = block.len / 2;
                    let total_quads = eq_hi.len() * tile_len;
                    assert!(block.entries.len() >= 4 * total_quads && block.inv.len() >= 4 * total_quads);
                    let mut acc = LookupBlockAcc::default();
                    for (tile_idx, &eq_h) in eq_hi.iter().enumerate() {
                        let base_q = tile_idx * tile_len;
                        let mut tile = WciTileAcc::default();
                        for (t, &eq) in eq_lo.iter().enumerate() {
                            let q = base_q + t;
                            let src = 4 * q;
                            let dst = 2 * q;
                            let [w0, g0] = block.entries[src];
                            let [w1, g1] = block.entries[src + 1];
                            let [w2, g2] = block.entries[src + 2];
                            let [w3, g3] = block.entries[src + 3];
                            let low = [w0.fused_lerp_pre(w1, ch, ch_im2), g0.fused_lerp_pre(g1, ch, ch_im2)];
                            let high = [w2.fused_lerp_pre(w3, ch, ch_im2), g2.fused_lerp_pre(g3, ch, ch_im2)];
                            block.entries[dst] = low;
                            block.entries[dst + 1] = high;
                            let il = block.inv[src].fused_lerp_pre(block.inv[src + 1], ch, ch_im2);
                            let ih = block.inv[src + 2].fused_lerp_pre(block.inv[src + 3], ch, ch_im2);
                            block.inv[dst] = il;
                            block.inv[dst + 1] = ih;
                            acc.add_bound_pair(&mut tile, low, high, [il, ih], eq);
                        }
                        tile.finish(&mut acc.wci, eq_h);
                    }
                    block.len = new_len;
                    block.inv.truncate(new_len);
                    acc.finish(si, eq_chunks[si][k])
                }
            }
        };
        let accums: Vec<BlockRoundAccum> = if width * num_blocks <= 32768 {
            blocks.iter_mut().map(step_block).collect()
        } else {
            blocks.par_iter_mut().map(step_block).collect()
        };
        let (wg, wci, inv) = fold_block_accums(accums, num_slices);
        sums = combine_structured_round(r_next, wg, &wci, &inv, &lookup.slices, &trackers);
        remaining -= 1;
    }

    let mut entries = Vec::with_capacity(blocks.iter().map(|b| if deferred && b.len == 0 { 2 } else { b.len }).sum());
    for block in &blocks {
        if deferred && block.len == 0 {
            entries.extend([[E::ZERO; 2]; 2]);
        } else {
            entries.extend_from_slice(&block.entries[..block.len]);
        }
    }
    if deferred {
        restore(&point, &mut entries);
    }
    if remaining == 0 {
        let ch = push_round(sums, &mut point);
        let w0 = entries.first().map_or(E::ZERO, |e| e[0]);
        let w1 = entries.get(1).map_or(E::ZERO, |e| e[0]);
        return (messages, point, w0.fused_lerp(w1, ch));
    }

    let r_join = point.len();
    let mut joined_lookup = vec![[E::ZERO; 4]; span_end >> r_join];
    for (s, tracker) in lookup.slices.iter().zip(&trackers) {
        let eq_rem = eq_table(&s.beta[r_join..s.slice.vars], 1);
        let base_block = s.slice.offset >> block_vars;
        let num_slice_blocks = 1usize << (s.slice.vars - block_vars);
        let out_base = s.slice.offset >> r_join;
        for k in 0..num_slice_blocks {
            let block = &blocks[base_block + k];
            if let Some(zero_inv) = block.deferred_inv {
                for j in 0..2 {
                    let idx = 2 * k + j;
                    joined_lookup[out_base + idx] = [tracker.factor * eq_rem[idx], s.lambda, zero_inv, tracker.active[idx]];
                }
            } else {
                for (j, &inv_val) in block.inv[..block.len].iter().enumerate() {
                    let idx = 2 * k + j;
                    joined_lookup[out_base + idx] = [tracker.factor * eq_rem[idx], s.lambda, inv_val, tracker.active[idx]];
                }
            }
        }
    }
    drop(blocks);

    let mut joined = Block { len: entries.len(), entries: &mut entries, lookup: joined_lookup };
    for _ in 0..remaining {
        let ch = push_round(sums, &mut point);
        sums = joined.bind_and_round::<true>(ch);
    }
    let ch = push_round(sums, &mut point);
    let witness = joined.at(0)[0].fused_lerp(joined.at(1)[0], ch);
    (messages, point, witness)
}

#[cfg(test)]
mod tests {
    use super::super::super::ring::halve;
    use super::*;

    struct SplitMix(u64);
    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn fq(&mut self) -> Fq {
            Fq::reduce(self.next())
        }
        fn e(&mut self) -> E {
            E { re: self.fq(), im: self.fq() }
        }
    }

    struct Tape<const N: usize>(Vec<E>, usize);
    impl<const N: usize> Rounds<N> for Tape<N> {
        fn round(&mut self, _: &[E; N]) -> E {
            let r = self.0[self.1];
            self.1 += 1;
            r
        }
    }

    fn dense_main_reference(
        witness: &[Fq],
        weights: &[E],
        lookup: &StructuredLookup<'_>,
        challenges: &[E],
    ) -> (Vec<Round>, E, E) {
        let size = 1usize << challenges.len();
        let eqs: Vec<_> = lookup.slices.iter().map(|s| eq_table(s.beta, 1)).collect();
        let mut table: Vec<[E; 6]> = (0..size)
            .map(|i| {
                let w = E::from_base(witness.get(i).copied().unwrap_or(Fq::ZERO));
                let g = weights.get(i).copied().unwrap_or(E::ZERO);
                let mut lu = [E::ZERO; 4];
                for (s, eq) in lookup.slices.iter().zip(&eqs) {
                    if s.slice.range().contains(&i) {
                        let code = usize::from(lookup.codes[i]);
                        let inv = s.inverse.get(code).copied().unwrap_or(E::ZERO);
                        let sc = s.scaled.get(code).copied().unwrap_or(E::ZERO);
                        lu = [s.xi * eq[i - s.slice.offset], s.lambda, inv, sc];
                        break;
                    }
                }
                [w, g, lu[0], lu[1], lu[2], lu[3]]
            })
            .collect();
        let combine = |[w, g, c, s, a, b]: [E; 6]| w * (g - c * a) + c * b + s * a;
        let claim = table.iter().copied().map(combine).fold(E::ZERO, |a, b| a + b);
        let mut msgs = Vec::with_capacity(challenges.len());
        let mut cur_claim = claim;
        for &ch in challenges {
            let mut evals = [E::ZERO; 4];
            for pair in table.as_chunks::<2>().0 {
                for (xi, ev) in evals.iter_mut().enumerate() {
                    let x = E::from_base(Fq::reduce(xi as u64));
                    let row: [E; 6] = core::array::from_fn(|k| pair[0][k] + (pair[1][k] - pair[0][k]) * x);
                    *ev += combine(row);
                }
            }
            let cubic = halve(evals[3] - evals[2] - evals[2] - evals[2] + evals[1] + evals[1] + evals[1] - evals[0]) * E::from_base(Fq::reduce(3).inv());
            let round = coefficients(evals[0], evals[1], evals[2], cubic);
            assert_eq!(evals[0] + evals[1], cur_claim);
            cur_claim = eval(&round, ch);
            msgs.push(round);
            table = table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| core::array::from_fn(|k| pair[0][k] + (pair[1][k] - pair[0][k]) * ch))
                .collect();
        }
        (msgs, claim, table[0][0])
    }

    #[test]
    fn prove_structured_matches_dense_across_sizes_slices_and_outside_codes() {
        let mut rng = SplitMix(0x5eed_cafe_1234);
        type SliceSpec = (usize, usize, u64);
        type StructuredCase<'a> = (&'a [SliceSpec], usize, usize, usize, bool);
        let cases: &[StructuredCase<'_>] = &[
            (&[(0, 1, 3)], 4, 4, 2, true),
            (&[(0, 2, 5)], 8, 7, 3, true),
            (&[(0, 4, 7)], 25, 21, 5, true),
            (&[(0, 4, 7)], 25, 21, 5, false),
            (&[(0, 6, 4), (64, 5, 6)], 150, 141, 8, true),
            (&[(0, 6, 4), (128, 6, 3)], 260, 257, 9, true),
            (&[(0, 6, 4), (128, 6, 3)], 260, 257, 9, false),
            // Production-shaped fast-path cases (vars >= 6, aligned, w_len == g_len multiple of 4)
            (&[(0, 6, 4), (128, 6, 3)], 260, 260, 9, true),
            (&[(0, 6, 4), (128, 6, 3)], 260, 260, 9, false),
            (&[(0, 7, 5), (128, 6, 4)], 256, 256, 8, false),
            (&[(0, 10, 8)], 1200, 1200, 11, true),
            (&[(0, 10, 8)], 1200, 1100, 11, true),
        ];
        for &(slice_specs, w_len, g_len, rounds, match_codes) in cases {
            let max_end = slice_specs.iter().map(|&(off, v, _)| off + (1usize << v)).max().unwrap_or(0);
            let mut witness: Vec<Fq> = (0..w_len).map(|_| rng.fq()).collect();
            let weights: Vec<E> = (0..g_len).map(|_| rng.e()).collect();
            let mut codes = vec![lookup::OUTSIDE; max_end];
            let beta: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let mut slices = Vec::new();
            for &(offset, vars, bound) in slice_specs {
                let slice = Slice { offset, vars };
                let dict_len = (2 * bound + 1) as usize;
                let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                for i in 0..slice.len() {
                    let cell = offset + i;
                    if i % 19 == 0 {
                        codes[cell] = lookup::OUTSIDE;
                    } else {
                        let c = (rng.next() % dict_len as u64) as u16;
                        codes[cell] = c;
                        if match_codes && cell < witness.len() {
                            witness[cell] = Fq::from_i64(i64::from(c) - bound as i64);
                        }
                    }
                }
                slices.push(LookupSlice {
                    slice,
                    beta: &beta[..vars],
                    xi: rng.e(),
                    lambda: rng.e(),
                    inverse,
                    scaled,
                });
            }
            let lookup = StructuredLookup { codes: &codes, slices };
            let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let (expected_msgs, claim, expected_w) = dense_main_reference(&witness, &weights, &lookup, &challenges);
            let weight_chunks: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
            let (got_msgs, got_pt, got_w) = prove_structured(&mut Tape(challenges.clone(), 0), &witness, weight_chunks, lookup, claim, rounds, false, |_, _| {}, &[]);
            assert_eq!(got_pt, challenges);
            assert_eq!(got_msgs, expected_msgs, "slices={slice_specs:?} match_codes={match_codes}");
            assert_eq!(got_w, expected_w, "slices={slice_specs:?} match_codes={match_codes}");
        }
    }

    #[test]
    fn prove_structured_matches_generic_across_weight_chunk_boundary() {
        let mut rng = SplitMix(0x9a5c_7711);
        for (slice_vars, w_len, g_len, rounds, expect_fast) in [
            // Production-shaped fast-path across WEIGHT_CHUNK with partial trailing count chunk
            (17usize, (1 << 17) + 136, (1 << 17) + 136, 18usize, true),
            // Fallback cases across WEIGHT_CHUNK (odd / mismatched lengths, short witness)
            (17usize, (1 << 17) + 137, (1 << 17) + 99, 18usize, false),
            (16usize, 1025, 2 * WEIGHT_CHUNK + 5, 18usize, false),
        ] {
            let slice = Slice { offset: 0, vars: slice_vars };
            let bound = 16u64;
            let dict_len = (2 * bound + 1) as usize;
            let mut witness = vec![Fq::ZERO; w_len];
            let mut codes = vec![lookup::OUTSIDE; slice.len()];
            for i in 0..slice.len() {
                if i % 97 == 0 {
                    if i < witness.len() {
                        witness[i] = rng.fq();
                    }
                } else {
                    let c = (rng.next() % dict_len as u64) as u16;
                    codes[i] = c;
                    if i < witness.len() {
                        witness[i] = Fq::from_i64(i64::from(c) - bound as i64);
                    }
                }
            }
            if w_len > slice.len() {
                for slot in &mut witness[slice.len()..] {
                    *slot = rng.fq();
                }
            }
            let weights: Vec<E> = (0..g_len).map(|_| rng.e()).collect();
            let beta: Vec<E> = (0..slice.vars).map(|_| rng.e()).collect();
            let xi = rng.e();
            let lambda = rng.e();
            let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
            let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
            let eq = weights::Equality::new(&beta).scaled(xi);
            let lookup_fn = |cell: usize| -> [E; 4] {
                let code = usize::from(codes[cell]);
                [eq.at(cell), lambda, inverse.get(code).copied().unwrap_or(E::ZERO), scaled.get(code).copied().unwrap_or(E::ZERO)]
            };
            let mut claim = E::ZERO;
            for i in 0..w_len.max(g_len).max(slice.len()) {
                let w = E::from_base(witness.get(i).copied().unwrap_or(Fq::ZERO));
                let g = weights.get(i).copied().unwrap_or(E::ZERO);
                let [c, s, a, b] = if i < slice.len() { lookup_fn(i) } else { [E::ZERO; 4] };
                claim += w * (g - c * a) + c * b + s * a;
            }
            let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let chunks_generic: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
            let chunks_struct: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
            let ref_out = prove(
                &mut Tape(challenges.clone(), 0),
                First { witness: &witness, weights: chunks_generic, initial: None, span: slice.len(), lookup: lookup_fn, lookup_tails: &[] },
                claim,
                rounds,
                false,
                |_, _| {},
            );
            let lookup = StructuredLookup {
                codes: &codes,
                slices: vec![LookupSlice { slice, beta: &beta, xi, lambda, inverse, scaled }],
            };
            assert_eq!(fast_path_block_vars(&witness, &chunks_struct, &lookup, rounds, false).is_some(), expect_fast);
            let struct_out = prove_structured(&mut Tape(challenges, 0), &witness, chunks_struct, lookup, claim, rounds, false, |_, _| {}, &[]);
            assert_eq!(struct_out, ref_out, "slice_vars={slice_vars} w_len={w_len} g_len={g_len}");
        }
    }

    #[test]
    fn prove_structured_handles_short_witness_and_mismatched_codes() {
        let mut rng = SplitMix(0x7331_babe);
        type Case<'a> = (&'a [(usize, usize, u64)], usize, usize, usize, bool);
        let cases: &[Case<'_>] = &[
            // Fallback span bug regressions: lookup slice extends past witness.len() and weights.len()
            (&[(2, 1, 3)], 1, 1, 2, false),
            (&[(2, 1, 3)], 0, 0, 2, false),
            (&[(4, 2, 5)], 2, 1, 3, false),
            (&[(0, 6, 4), (128, 6, 3)], 10, 8, 8, false),
            // Overlapping slices safely use fallback
            (&[(0, 6, 4), (32, 6, 3)], 128, 128, 7, false),
            // Exact regression: witness.len() = 1025, weights.len() = 4097
            (&[], 1025, 4097, 13, false),
            (&[(0, 10, 8)], 1025, 4097, 13, false),
            (&[(0, 10, 8)], 1025, 4097, 13, true),
            // Lookup slice spans past witness.len()
            (&[(0, 11, 8)], 1025, 4097, 13, false),
            // Lookup slice lies completely past witness.len()
            (&[(2048, 10, 6)], 1025, 4097, 13, false),
            // Lookup slice extends past both witness.len() and weights.len()
            (&[(0, 6, 4)], 17, 19, 7, false),
            // Tampered codes on a full witness (exercises fast path directly)
            (&[(0, 10, 8)], 2048, 2048, 11, true),
        ];
        for &(slice_specs, w_len, g_len, rounds, tamper_codes) in cases {
            let max_end = slice_specs.iter().map(|&(off, v, _)| off + (1usize << v)).max().unwrap_or(0);
            let mut witness: Vec<Fq> = (0..w_len).map(|_| rng.fq()).collect();
            let weights: Vec<E> = (0..g_len).map(|_| rng.e()).collect();
            let mut codes = vec![lookup::OUTSIDE; max_end];
            let beta: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let mut slices = Vec::new();
            for &(offset, vars, bound) in slice_specs {
                let slice = Slice { offset, vars };
                let dict_len = (2 * bound + 1) as usize;
                let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                for i in 0..slice.len() {
                    let cell = offset + i;
                    let c = (rng.next() % dict_len as u64) as u16;
                    codes[cell] = c;
                    if cell < witness.len() {
                        witness[cell] = Fq::from_i64(i64::from(c) - bound as i64);
                    }
                }
                if tamper_codes && slice.len() >= 2 {
                    let a = offset;
                    let b = (offset + 1..offset + slice.len()).find(|&j| codes[j] != codes[a]).unwrap_or(offset + 1);
                    codes.swap(a, b);
                }
                slices.push(LookupSlice {
                    slice,
                    beta: &beta[..vars],
                    xi: rng.e(),
                    lambda: rng.e(),
                    inverse,
                    scaled,
                });
            }
            let lookup = StructuredLookup { codes: &codes, slices };
            let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let (expected_msgs, claim, expected_w) = dense_main_reference(&witness, &weights, &lookup, &challenges);
            let weight_chunks: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
            let (got_msgs, got_pt, got_w) = prove_structured(&mut Tape(challenges.clone(), 0), &witness, weight_chunks, lookup, claim, rounds, false, |_, _| {}, &[]);
            assert_eq!(got_pt, challenges);
            assert_eq!(got_msgs, expected_msgs, "slices={slice_specs:?} w={w_len} g={g_len} tamper={tamper_codes}");
            assert_eq!(got_w, expected_w, "slices={slice_specs:?} w={w_len} g={g_len} tamper={tamper_codes}");
        }
    }

    #[test]
    fn prove_structured_matches_dense_at_scaled_tracker_dict_threshold() {
        let mut rng = SplitMix(0x2048_d1c7_5eed);
        // vars = 12 => split = 6 => lo_len = 64, exercising both the binned (<= 2048)
        // and direct (> 2048) branches of ScaledTracker::bind.
        type DictCase<'a> = (&'a [(usize, usize, usize)], usize, usize);
        let cases: &[DictCase<'_>] = &[
            (&[(0, 12, 2047)], 4096, 12),
            (&[(0, 12, 2048)], 4096, 12),
            (&[(0, 12, 2049)], 4096, 12),
            (&[(0, 12, 2048), (4096, 12, 2049)], 8192, 13),
        ];
        for &(slice_specs, total_len, rounds) in cases {
            let witness: Vec<Fq> = (0..total_len).map(|_| rng.fq()).collect();
            let weights: Vec<E> = (0..total_len).map(|_| rng.e()).collect();
            let mut codes = vec![lookup::OUTSIDE; total_len];
            let beta: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let mut slices = Vec::new();
            for &(offset, vars, dict_len) in slice_specs {
                let slice = Slice { offset, vars };
                let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
                for i in 0..slice.len() {
                    codes[offset + i] = if i % 31 == 0 {
                        lookup::OUTSIDE
                    } else if i < dict_len {
                        i as u16
                    } else {
                        (rng.next() % dict_len as u64) as u16
                    };
                }
                slices.push(LookupSlice {
                    slice,
                    beta: &beta[..vars],
                    xi: rng.e(),
                    lambda: rng.e(),
                    inverse,
                    scaled,
                });
            }
            let lookup = StructuredLookup { codes: &codes, slices };
            let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
            let (expected_msgs, claim, expected_w) = dense_main_reference(&witness, &weights, &lookup, &challenges);
            let weight_chunks: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
            assert!(fast_path_block_vars(&witness, &weight_chunks, &lookup, rounds, false).is_some(), "expected fast path for {slice_specs:?}");
            let (got_msgs, got_pt, got_w) = prove_structured(&mut Tape(challenges.clone(), 0), &witness, weight_chunks, lookup, claim, rounds, false, |_, _| {}, &[]);
            assert_eq!(got_pt, challenges);
            assert_eq!(got_msgs, expected_msgs, "dict threshold case {slice_specs:?}");
            assert_eq!(got_w, expected_w, "dict threshold case {slice_specs:?}");
        }
    }

    #[test]
    fn prove_structured_with_deferred_zero_tails_matches_generic() {
        let mut rng = SplitMix(0xdefe_1234_5678);
        // 4 WEIGHT_CHUNK chunks in slice (2^18) + 2 WEIGHT_CHUNK non-lookup chunks + partial tail
        let slice_vars = WEIGHT_CHUNK.trailing_zeros() as usize + 2;
        let slice = Slice { offset: 0, vars: slice_vars };
        let non_lookup_chunks = 2usize;
        let tail_cells = 136usize;
        let total_len = slice.len() + non_lookup_chunks * WEIGHT_CHUNK + tail_cells;
        let rounds = slice_vars + 1;
        let bound = 12u64;
        let dict_len = (2 * bound + 1) as usize;
        let zero_code = lookup::code(Fq::ZERO, bound);

        let mut witness = vec![Fq::ZERO; total_len];
        let mut codes = vec![zero_code; slice.len()];
        // Active chunk 0 of slice; chunks 1, 2, 3 of slice are deferred zero-tail.
        for i in 0..WEIGHT_CHUNK {
            let c = (rng.next() % dict_len as u64) as u16;
            codes[i] = c;
            witness[i] = Fq::from_i64(i64::from(c) - bound as i64);
        }
        // Active chunk 4 (non-lookup), deferred chunk 5 (non-lookup), active partial chunk 6.
        for i in 0..WEIGHT_CHUNK {
            witness[slice.len() + i] = rng.fq();
        }
        for i in 0..tail_cells {
            witness[slice.len() + non_lookup_chunks * WEIGHT_CHUNK + i] = rng.fq();
        }
        let weights: Vec<E> = (0..total_len).map(|_| rng.e()).collect();
        let beta: Vec<E> = (0..slice.vars).map(|_| rng.e()).collect();
        let xi = rng.e();
        let lambda = rng.e();
        let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
        let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
        let eq = weights::Equality::new(&beta).scaled(xi);
        let lookup_fn = |cell: usize| -> [E; 4] {
            let code = usize::from(codes[cell]);
            [eq.at(cell), lambda, inverse[code], scaled[code]]
        };
        let mut claim = E::ZERO;
        for i in 0..total_len {
            let w = E::from_base(witness[i]);
            let g = weights[i];
            let [c, s, a, b] = if i < slice.len() { lookup_fn(i) } else { [E::ZERO; 4] };
            claim += w * (g - c * a) + c * b + s * a;
        }
        let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
        let full_chunks: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
        let ref_out = prove(
            &mut Tape(challenges.clone(), 0),
            First { witness: &witness, weights: full_chunks.clone(), initial: None, span: slice.len(), lookup: lookup_fn, lookup_tails: &[] },
            claim,
            rounds,
            false,
            |_, _| {},
        );

        let deferred_tasks = [1usize, 2, 3, 5];
        let mut opt_chunks = full_chunks.clone();
        for &task in &deferred_tasks {
            opt_chunks[task] = Vec::new();
        }
        let restore = |point: &[E], entries: &mut [[E; 2]]| {
            let half = WEIGHT_CHUNK / 2;
            let eq_half = eq_table(point, 1);
            assert_eq!(eq_half.len(), half);
            for &task in &deferred_tasks {
                for j in 0..2 {
                    let g_val = full_chunks[task][j * half..(j + 1) * half]
                        .iter()
                        .zip(&eq_half)
                        .fold(E::ZERO, |acc, (&g, &e)| acc + g * e);
                    entries[2 * task + j] = [E::ZERO, g_val];
                }
            }
        };
        let witness_u64: Vec<u64> = witness.iter().map(|v| v.get()).collect();
        let lookup = StructuredLookup {
            codes: &codes,
            slices: vec![LookupSlice { slice, beta: &beta, xi, lambda, inverse, scaled }],
        };
        assert_eq!(fast_path_block_vars(&witness_u64, &opt_chunks, &lookup, rounds, true), Some(WEIGHT_CHUNK.trailing_zeros() as usize));
        let opt_out = prove_structured(&mut Tape(challenges, 0), &witness_u64, opt_chunks, lookup, claim, rounds, true, restore, &[]);
        assert_eq!(opt_out, ref_out);
    }

    #[test]
    fn prove_structured_short_witness_deferred_fallback_matches_generic() {
        let mut rng = SplitMix(0x5047_beef_1234);
        let chunk_vars = WEIGHT_CHUNK.trailing_zeros() as usize;
        let slice_vars = chunk_vars + 1;
        let slice = Slice { offset: 0, vars: slice_vars };
        let total_len = slice.len();
        let rounds = slice_vars;
        let bound = 8u64;
        let dict_len = (2 * bound + 1) as usize;
        let zero_code = lookup::code(Fq::ZERO, bound);

        let codes = vec![zero_code; total_len];
        let weights: Vec<E> = (0..total_len).map(|_| rng.e()).collect();
        let beta: Vec<E> = (0..slice.vars).map(|_| rng.e()).collect();
        let xi = rng.e();
        let lambda = rng.e();
        let inverse: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
        let scaled: Vec<E> = (0..dict_len).map(|_| rng.e()).collect();
        let eq = weights::Equality::new(&beta).scaled(xi);
        let lookup_fn = |cell: usize| -> [E; 4] {
            let code = usize::from(codes[cell]);
            [eq.at(cell), lambda, inverse[code], scaled[code]]
        };
        let mut claim = E::ZERO;
        for i in 0..total_len {
            let [c, s, a, b] = lookup_fn(i);
            claim += c * b + s * a;
        }
        let challenges: Vec<E> = (0..rounds).map(|_| rng.e()).collect();
        let full_chunks: Vec<Vec<E>> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
        let zero_witness = vec![0u64; total_len];
        let ref_out = prove(
            &mut Tape(challenges.clone(), 0),
            First { witness: &zero_witness, weights: full_chunks.clone(), initial: None, span: total_len, lookup: lookup_fn, lookup_tails: &[] },
            claim,
            rounds,
            false,
            |_, _| {},
        );

        let opt_chunks = vec![Vec::new(), Vec::new()];
        let beta_low: [E; super::super::WEIGHT_CHUNK_VARS] = beta[..super::super::WEIGHT_CHUNK_VARS].try_into().unwrap();
        let beta_hi = &beta[super::super::WEIGHT_CHUNK_VARS..];
        let chunk_check: Vec<E> = (0..2).map(|t| xi * crate::support::sumcheck::eq_at(beta_hi, t)).collect();
        let check_sum = chunk_check.iter().copied().fold(E::ZERO, |a, b| a + b);
        let tail = LookupTail {
            offset: 0,
            beta_low,
            chunk_check,
            check_sum,
            lambda,
            inverse: inverse[usize::from(zero_code)],
            scaled: scaled[usize::from(zero_code)],
        };
        let restore = |point: &[E], entries: &mut [[E; 2]]| {
            let half = WEIGHT_CHUNK / 2;
            let eq_half = eq_table(point, 1);
            for task in 0..2 {
                for j in 0..2 {
                    let g_val = full_chunks[task][j * half..(j + 1) * half]
                        .iter()
                        .zip(&eq_half)
                        .fold(E::ZERO, |acc, (&g, &e)| acc + g * e);
                    entries[2 * task + j] = [E::ZERO, g_val];
                }
            }
        };
        let short_witness: &[u64] = &[];
        let lookup = StructuredLookup {
            codes: &codes,
            slices: vec![LookupSlice { slice, beta: &beta, xi, lambda, inverse, scaled }],
        };
        assert_eq!(fast_path_block_vars(short_witness, &opt_chunks, &lookup, rounds, true), None);
        let opt_out = prove_structured(&mut Tape(challenges, 0), short_witness, opt_chunks, lookup, claim, rounds, true, restore, &[tail]);
        assert_eq!(opt_out, ref_out);
    }
}

#[cfg(test)]
#[path = "../../tests/lookup_kernels.rs"]
mod lookup_kernels;
