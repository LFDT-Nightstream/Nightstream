//! # The public weights `G` of `W` and the sum that `Σ_x W(x) G(x)` must have, for the runs'
//! claims on the lane cube (`Implementation/Folding/Lane/Computation/Compress.lean`'s `params`; the model's `claimWeights`,
//! `claimedSum`, `closedPart` and `matrixTrue`)
//!
//! Rewritten for this project's claims from SuperNeo at commit `b4e170d`,
//! `crates/ns-compress/src/weights.rs` (Apache-2.0; see `NOTICE`). `equality`, `prefix_equality`,
//! `Evaluation`, [`Uses`], [`key_part`], [`closed_part`] and the counts' weights are ported, without
//! public cells. The matrix terms are `laneForm`, the `Matrices.form` of SuperNeo's factored
//! rows, each run's private CCS on the lane cube written on cells through its layout, slots of
//! width 1 (`runRows`, `laneRows`).
//!
//! Claim `c` is a witness of its run's circuit at its point `r = r_lo ‖ r_hi`, `U_n`'s or its fresh
//! sum-check's end point, with `E = κ + 1 + s` ring equations batched by the powers of `ω`. The key
//! element of block `j` in equation `e` is (`Params.form`):
//!
//! * `e < κ`: key element `(e, j)`, so `Σ_e ω^e A_e` is the folded key (`key::fold`);
//! * `e = κ`, `Eval_K`: `eq(r_hi, j) · conjugate(eq(r_lo, ·))` (`form_evalK`);
//! * `e = κ + 1 + m`, `Eval_A` of matrix `m`: `laneForm`, at `r` the ring block
//!   `B_{m,j} = Σ μ_m(c) 3^i X^{−t}` over block `j`'s lanes `(t, c, i)`, digit `i` of column `c ≠ 0`,
//!   with `μ_m(c) = Σ_y eq(r, y) M_m(y, c)` over the lane cube's rows (`laneForm_point`). Column 0
//!   reads `u`, and the verifier adds its term to the named value.
//!
//! The weight of cell `64 j + h` is `μ^c` times lane `h` of `Σ_e ω^e P_{e,j}` at `δ`
//! (`claimWeight` with no public cells). The verifier computes the matrix part of `G(ρ)` itself, one
//! pass over the cells and lanes for each shared circuit and block domain ([`matrix_part`],
//! the model's `matrixTrue`).

#[cfg(feature = "prover")]
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, E, Fq};
use rayon::prelude::*;

use super::layout::{LOOKUPS, Layout};
use super::lookup::Inverses;
use super::ring::{Point, conjugate, dot};
use super::{Claim, CompressError, Named};
use crate::compress::key::{KAPPA, LANE_VARS};
use crate::folding::LaneSetup;
use crate::support::sumcheck::eq_table;

/// The draw after `V`'s commitment, and `τ` before it (the model's `Challenges`, without `γ`: no
/// run has public cells, so nothing reads it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Challenges {
    pub(crate) taus: [Fq; LOOKUPS],
    pub(crate) omega: E,
    pub(crate) delta: E,
    pub(crate) mu: E,
    pub(crate) psi: [E; LOOKUPS],
    pub(crate) xi: Vec<E>,
    pub(crate) lambda: Vec<E>,
    pub(crate) beta: Vec<E>,
}

pub(crate) fn powers(base: E, count: usize) -> Vec<E> {
    core::iter::successors(Some(E::ONE), |&power| Some(power * base)).take(count).collect()
}

/// `eq(point, i)` for `i < count`, the point's coordinates past `⌈log₂ count⌉` read as 0.
pub(crate) fn equality(point: &[E], count: usize) -> Vec<E> {
    let vars = count.next_power_of_two().trailing_zeros() as usize;
    let (low, high) = point.split_at(vars);
    let mut table = vec![high.iter().fold(E::ONE, |product, &coordinate| product * (E::ONE - coordinate))];
    for &coordinate in low {
        let width = table.len();
        table.resize(2 * width, E::ZERO);
        let (zeros, ones) = table.split_at_mut(width);
        for (zero, one) in zeros.iter_mut().zip(ones) {
            *one = *zero * coordinate;
            *zero -= *one;
        }
    }
    table.truncate(count);
    table
}

/// `eq(point, i)` for each `i < 2^point.len()`, from the tables of the point's two halves.
pub(crate) struct Equality {
    low: Vec<E>,
    high: Vec<E>,
    bits: usize,
}

impl Equality {
    pub(crate) fn new(point: &[E]) -> Self {
        let (low, high) = point.split_at(point.len() / 2);
        Self { low: eq_table(low, 1), high: eq_table(high, 1), bits: low.len() }
    }

    #[cfg(feature = "prover")]
    pub(crate) fn scaled(mut self, scale: E) -> Self {
        self.high.iter_mut().for_each(|value| *value *= scale);
        self
    }

    #[cfg(any(test, feature = "prover"))]
    pub(crate) fn at(&self, index: usize) -> E {
        self.low[index & ((1 << self.bits) - 1)] * self.high[index >> self.bits]
    }
}

/// `Σ_{i < count} eq(point, i) · eq(at, i)`, the coordinates of `at` past `point`'s read against 0
/// (the model's `prefixEquality`).
pub(crate) fn prefix_equality(point: &[E], count: usize, at: &[E]) -> E {
    let (low, high) = at.split_at(point.len());
    let high = high.iter().fold(E::ONE, |product, &coordinate| product * (E::ONE - coordinate));
    let terms: Vec<[E; 2]> = point.iter().zip(low).map(|(&point, &at)| [(E::ONE - point) * (E::ONE - at), point * at]).collect();
    let mut below = vec![E::ONE; terms.len() + 1];
    for (bit, [zero, one]) in terms.iter().enumerate() {
        below[bit + 1] = below[bit] * (*zero + *one);
    }
    if count >> terms.len() != 0 {
        return below[terms.len()] * high;
    }
    let (mut sum, mut equal) = (E::ZERO, E::ONE);
    for (bit, [zero, one]) in terms.iter().enumerate().rev() {
        if count >> bit & 1 == 1 {
            sum += equal * *zero * below[bit];
            equal *= *one;
        } else {
            equal *= *zero;
        }
    }
    sum * high
}

/// `1, ω, …, ω^{κ + s}`: one power for each ring equation of a claim with `s` matrices.
fn omega_powers(claim: &Claim<'_>, omega: E) -> Vec<E> {
    powers(omega, KAPPA + 1 + claim.matrices())
}

/// The `Eval_K` row's lanes, `ω^κ · conjugate(eq(r_lo, ·))` at the point `r`.
struct Evaluation {
    lanes: [E; D],
}

impl Evaluation {
    fn new(claim: &Claim<'_>, omega: &[E]) -> Self {
        let low: [E; D] = equality(&claim.point[..LANE_VARS], D).try_into().expect("D lane weights");
        Self { lanes: conjugate(&low).map(|weight| weight * omega[KAPPA]) }
    }
}

/// `Σ_e ω^e Y_e(δ)` of one claim (`claimTarget` with no public cells): its commitment's rows, then
/// `Eval_K`, then each `Eval_A`, as named.
fn target(claim: &Claim<'_>, named: &Named, omega: &[E], point: &Point) -> E {
    let commitment = claim.commitment.iter().map(|row| point.value_base(row.coeffs()));
    let evaluations = core::iter::once(&named.eval_k).chain(&named.eval_a).map(|family| point.value(family));
    dot(omega, &commitment.chain(evaluations).collect::<Vec<_>>())
}

pub(crate) fn targets(claims: &[Claim<'_>], named: &[Named], challenges: &Challenges) -> E {
    let point = Point::new(challenges.delta);
    claims
        .iter()
        .zip(named)
        .zip(powers(challenges.mu, claims.len()))
        .fold(E::ZERO, |sum, ((claim, named), mu)| sum + mu * target(claim, named, &omega_powers(claim, challenges.omega), &point))
}

/// `3^i` for `i < n`.
fn threes(n: usize) -> Vec<Fq> {
    let three = Fq::reduce(3);
    core::iter::successors(Some(Fq::ONE), |&power| Some(power * three)).take(n).collect()
}

/// `eq(r, y)` on the lane cube's rows from the tables of `r_lo` and `r_hi`: no table spans the
/// `2^(ℓ₀+ℓ₁)` rows.
pub(crate) struct Rows {
    low: Vec<E>,
    high: Vec<E>,
}

impl Rows {
    fn new(point: &[E], used: usize) -> Self {
        let (low, high) = point.split_at(LANE_VARS);
        let high = crate::support::sumcheck::eq_prefix(high, used.div_ceil(D), crate::support::par::threads());
        let low = eq_table(low, 1);
        Self { low, high }
    }

    pub(crate) fn at(&self, row: u32) -> E {
        self.low[row as usize % D] * self.high[row as usize / D]
    }
}

/// `Σ_m ω^{κ+1+m} μ_m(c)` for each column `c`, `μ_m(c) = Σ_y eq(r, y) M_m(y, c)` over the lane
/// cube's rows, and 0 at column 0, whose value is `u`. Column by column from the setup's index of
/// the cells by column, the columns split over the threads, as `folding::decide::claims` reads them.
#[cfg(feature = "prover")]
fn column_weights(claim: &Claim<'_>, omega: &[E]) -> Vec<E> {
    let setup = claim.setup;
    let used = setup.rows().used();
    let columns = setup.layout().columns();
    let powers = &omega[KAPPA + 1..];
    let matrices = setup.private_matrices();
    // Build at most two row weights per output column, and at most one per cell read.
    if used.div_ceil(2) <= columns && used <= matrices.iter().map(Vec::len).sum::<usize>() {
        let rows = crate::support::sumcheck::eq_prefix(&claim.point, used, crate::support::par::threads());
        return weighted_columns(setup, powers, |row| rows[row as usize]);
    }
    let rows = Rows::new(&claim.point, used);
    weighted_columns(setup, powers, |row| rows.at(row))
}

#[cfg(feature = "prover")]
fn weighted_columns(setup: &LaneSetup, powers: &[E], weight: impl Fn(u32) -> E + Sync) -> Vec<E> {
    (0..setup.layout().columns()).into_par_iter().map(|column| {
        if column == 0 { return E::ZERO }
        setup.columns().column(setup.private_matrices(), column).fold(E::ZERO, |sum, (matrix, cells)| {
            let subtotal = cells.fold(E::ZERO, |acc, cell| acc + weight(cell.row).scale(cell.val));
            sum + powers[matrix] * subtotal
        })
    }).collect()
}

#[cfg(feature = "prover")]
fn direct_matrix_columns(
    cols: &crate::ccs::Columns,
    private: &[Vec<crate::ccs::Cell>],
    mat_powers: &[E],
    point: &[E],
    eq_all: &[E],
    out: &mut [E],
) {
    use crate::ccs::{ColumnPatterns, column_sum};

    let Some(groups) = cols.groups(private) else {
        out.par_iter_mut().enumerate().for_each(|(column, dst)| {
            *dst = if column == 0 {
                E::ZERO
            } else {
                cols.column(private, column).fold(E::ZERO, |sum, (matrix, cells)| {
                    let [re, im] = column_sum(cells, eq_all);
                    sum + mat_powers[matrix] * E { re, im }
                })
            };
        });
        return;
    };
    let plan = cols.patterns(groups, private);
    let (lo, hi) = point.split_at(point.len().min(LANE_VARS));
    let values = plan.weights(&eq_table(lo, 1));
    let high = crate::support::sumcheck::eq_prefix(hi, eq_all.len().div_ceil(D), 1);
    let read = |code| plan.read(code, eq_all, &high, &values);
    out.par_chunks_mut(512).enumerate().for_each(|(tile, out)| {
        let first = tile * 512;
        for ((column, dst), &occupied) in (first..).zip(out).zip(&groups.masks[first..]) {
            if column == 0 || occupied == 0 {
                *dst = E::ZERO;
                continue;
            }
            let start = groups.offsets[column] as usize;
            let end = groups.offsets[column + 1] as usize;
            let codes = &plan.codes[start..end];
            let mut mask = occupied;
            let mut acc = super::sumcheck::ProductSum::default();
            let mut add = |[re, im]: [Fq; 2]| {
                let matrix = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                acc.add(E { re, im }, mat_powers[matrix]);
            };
            if codes.contains(&ColumnPatterns::RAW) {
                for (&code, cells) in codes.iter().zip(cols.occupied(private, column, occupied)) {
                    add(read(code).unwrap_or_else(|| column_sum(cells, eq_all)));
                }
            } else {
                for &code in codes {
                    add(read(code).expect("compiled column"));
                }
            }
            *dst = acc.value();
        }
    });
}

#[cfg(all(feature = "prover", target_arch = "x86_64"))]
#[derive(Debug, Default)]
pub(crate) struct FreshWeights(std::sync::Mutex<Option<PreparedWeights>>);

#[cfg(all(feature = "prover", target_arch = "x86_64"))]
#[derive(Debug)]
struct PreparedWeights {
    point: Vec<E>,
    omega: E,
    columns: Arc<Vec<E>>,
}

#[cfg(all(feature = "prover", target_arch = "x86_64"))]
impl FreshWeights {
    fn take_buffer(&self) -> Option<Vec<E>> {
        let previous = self.0.try_lock().ok()?.take()?;
        Arc::into_inner(previous.columns)
    }

    fn store(&self, point: &[E], omega: E, columns: &Arc<Vec<E>>) {
        if columns.capacity() <= 1 << 20 && let Ok(mut slot) = self.0.try_lock() {
            *slot = Some(PreparedWeights { point: point.to_vec(), omega, columns: Arc::clone(columns) });
        }
    }

    fn evaluate(&self, point: &[E], omega: E, width: usize, low: &[E], high: &[E]) -> Option<E> {
        let columns = {
            let slot = self.0.try_lock().ok()?;
            let weights = slot.as_ref()?;
            if weights.point != point || weights.omega != omega {
                return None;
            }
            Arc::clone(&weights.columns)
        };
        let chunk = low.len();
        let tile = chunk.min(2048);
        Some(columns[..width].par_chunks(tile).enumerate().map(|(index, values)| {
            let first = index * tile;
            let start = first % chunk;
            pgl_x86::dot(values, &low[start..start + values.len()]) * high[first / chunk]
        }).reduce(|| E::ZERO, |a, b| a + b))
    }
}

/// Direct-assignment scalar weight vector over one circuit's `num_chunks << chunk_vars` packed
/// witness cells, reusing `buf`. When `!setup.lane_ranges().is_empty()`, includes `eq(rho_fresh, c)`
/// on `c ∈ lane_ranges` and weights matrix `m` by `ω^{m+1}`; otherwise omits `eq(rho_fresh, c)`
/// and weights matrix `m` by `ω^m`.
#[cfg(feature = "prover")]
pub(crate) fn fresh_group_weights(
    setup: &LaneSetup,
    rho_fresh: &[E],
    omega: E,
    num_chunks: usize,
    chunk_vars: usize,
    mut buf: Vec<E>,
    row_weights: &mut Vec<E>,
) -> Arc<Vec<E>> {
    crate::support::par::on_large_stacks(|| {
        let lane_ranges = setup.lane_ranges();
        let has_lane = !lane_ranges.is_empty();
        let matrices = setup.private_matrices().len();
        let omega_powers = powers(omega, matrices + usize::from(has_lane));
        let mat_powers = if has_lane { &omega_powers[1..] } else { &omega_powers[..] };
        let used = setup.rows().used();
        let direct_cols = setup.direct_cols();
        let padded_len = num_chunks << chunk_vars;
        let max_lane_end = lane_ranges.iter().map(|&(_, end)| end.min(direct_cols)).max().unwrap_or(0);
        let count = used.max(max_lane_end);
        if row_weights.len() < count {
            row_weights.resize(count, E::ZERO);
        }
        let eq_all = &mut row_weights[..count];
        crate::support::sumcheck::fill_eq_prefix(rho_fresh, eq_all, crate::support::par::threads());
        #[cfg(target_arch = "x86_64")]
        if buf.capacity() == 0 && let Some(previous) = setup.fresh_weights().take_buffer() {
            buf = previous;
        }
        buf.resize(padded_len, E::ZERO);
        direct_matrix_columns(setup.columns(), setup.private_matrices(), mat_powers, rho_fresh, eq_all, &mut buf[..direct_cols]);
        buf[direct_cols..padded_len].fill(E::ZERO);
        for &(start, end) in lane_ranges {
            let end = end.min(direct_cols);
            if start < end {
                buf[start..end].par_iter_mut().zip(&eq_all[start..end]).for_each(|(dst, &w)| {
                    *dst += w;
                });
            }
        }
        let buf = Arc::new(buf);
        #[cfg(target_arch = "x86_64")]
        setup.fresh_weights().store(rho_fresh, omega, &buf);
        buf
    })
}

pub(crate) fn fresh_only_claimed_sum(named: &[Vec<E>], omega: E, mu: E) -> E {
    let max_len = named.iter().map(Vec::len).max().unwrap_or(0);
    let omega_powers = powers(omega, max_len);
    named
        .iter()
        .zip(powers(mu, named.len()))
        .fold(E::ZERO, |sum, (values, mu_c)| sum + mu_c * dot(&omega_powers[..values.len()], values))
}

const DIRECT_MATRIX_CHUNK: usize = 1 << 14;

#[inline(always)]
fn direct_row(mut cells: impl ExactSizeIterator<Item = (u32, Fq)>, cols: &[E]) -> E {
    if cells.len() == 1 {
        let (col, val) = cells.next().expect("one cell");
        if col == 0 {
            return E::ZERO;
        }
        let x = cols[col as usize];
        return if val == Fq::ONE { x } else if val == -Fq::ONE { -x } else { x.scale(val) };
    }
    let mut sum = [0u128; 2];
    let mut carries = [0u32; 2];
    for (col, val) in cells {
        if col == 0 {
            continue;
        }
        let x = cols[col as usize];
        for (i, word) in [x.re, x.im].into_iter().enumerate() {
            let term = u128::from(word.get()) * u128::from(val.get());
            let (next, carry) = sum[i].overflowing_add(term);
            sum[i] = next;
            carries[i] += u32::from(carry);
        }
    }
    E { re: Fq::from_u160(sum[0], carries[0]), im: Fq::from_u160(sum[1], carries[1]) }
}

fn direct_matrix_evaluation(cells: &[crate::ccs::Cell], col_weights: &[E], eq_row: &Equality) -> E {
    assert!(cells.len() <= DIRECT_MATRIX_CHUNK);
    let Some(first) = cells.first() else { return E::ZERO };
    let mut sum = super::sumcheck::ProductSum::default();
    let mut low_sum = super::sumcheck::ProductSum::default();
    let low_mask = eq_row.low.len() - 1;
    let mut high = first.row as usize >> eq_row.bits;
    for row in cells.chunk_by(|a, b| a.row == b.row) {
        let index = row[0].row as usize;
        let block = index >> eq_row.bits;
        if block != high {
            sum.add(low_sum.value(), eq_row.high[high]);
            low_sum = super::sumcheck::ProductSum::default();
            high = block;
        }
        low_sum.add(direct_row(row.iter().map(|c| (c.col, c.val)), col_weights), eq_row.low[index & low_mask]);
    }
    sum.add(low_sum.value(), eq_row.high[high]);
    sum.value()
}

pub(crate) fn fresh_only_g_at_rho(
    runs: &[super::Run<'_>],
    batch_of: &[usize],
    rho_fresh: &[Vec<E>],
    layout: &Layout,
    omega: E,
    mu: E,
    rho_main: &[E],
) -> E {
    crate::support::par::on_large_stacks(|| {
        let chunk_vars = layout.chunk_vars;
        let chunk_len = 1usize << chunk_vars;
        let chunk_mask = chunk_len - 1;
        let eq_lo = eq_table(&rho_main[..chunk_vars], 1);
        let eq_hi = eq_table(&rho_main[chunk_vars..], 1);
        struct Group<'a> {
            setup: &'a LaneSetup,
            batch: usize,
            num_chunks: usize,
            group_eq_hi: Vec<E>,
        }
        let mu_powers = powers(mu, runs.len());
        let mut groups: Vec<Group<'_>> = Vec::new();
        for ((run, &batch), (cells, mu_c)) in runs.iter().zip(batch_of).zip(layout.cells.iter().zip(mu_powers)) {
            let chunk_offset = cells.witness.offset >> chunk_vars;
            let num_chunks = cells.blocks;
            let group = match groups.iter_mut().find(|g| core::ptr::eq(g.setup, run.setup()) && g.batch == batch && g.num_chunks == num_chunks) {
                Some(g) => g,
                None => {
                    groups.push(Group { setup: run.setup(), batch, num_chunks, group_eq_hi: vec![E::ZERO; num_chunks] });
                    groups.last_mut().expect("just pushed")
                }
            };
            for (dst, &hi) in group.group_eq_hi.iter_mut().zip(&eq_hi[chunk_offset..chunk_offset + num_chunks]) {
                *dst += mu_c * hi;
            }
        }
        groups.into_iter().fold(E::ZERO, |total, group| {
            let rho_f = &rho_fresh[group.batch];
            #[cfg(all(feature = "prover", target_arch = "x86_64"))]
            if let Some(value) = group.setup.fresh_weights().evaluate(rho_f, omega, group.setup.direct_cols(), &eq_lo, &group.group_eq_hi) {
                return total + value;
            }
            let lane_ranges = group.setup.lane_ranges();
            let has_lane = !lane_ranges.is_empty();
            let direct_cols = group.setup.direct_cols();
            let eq_part = if has_lane {
                let eq_lo_dot = crate::support::sumcheck::eq_val(&rho_f[..chunk_vars], &rho_main[..chunk_vars]);
                let mut sum = E::ZERO;
                for &(start, end) in lane_ranges {
                    let end = end.min(direct_cols);
                    if start >= end {
                        continue;
                    }
                    let first_k = start >> chunk_vars;
                    let last_k = (end - 1) >> chunk_vars;
                    for k in first_k..=last_k {
                        let lo_start = if k == first_k { start & chunk_mask } else { 0 };
                        let lo_end = if k == last_k { ((end - 1) & chunk_mask) + 1 } else { chunk_len };
                        let inner = if lo_start == 0 && lo_end == chunk_len {
                            eq_lo_dot
                        } else {
                            prefix_equality(&rho_f[..chunk_vars], lo_end, &rho_main[..chunk_vars])
                                - prefix_equality(&rho_f[..chunk_vars], lo_start, &rho_main[..chunk_vars])
                        };
                        sum += inner * group.group_eq_hi[k] * crate::support::sumcheck::eq_at(&rho_f[chunk_vars..], k);
                    }
                }
                sum
            } else {
                E::ZERO
            };
            let matrices = group.setup.private_matrices();
            let omega_powers = powers(omega, matrices.len() + usize::from(has_lane));
            let mat_powers = if has_lane { &omega_powers[1..] } else { &omega_powers[..] };
            #[cfg(all(feature = "prover", target_arch = "x86_64"))]
            let col_weights = {
                let mut weights = vec![E::ZERO; direct_cols];
                let tile = chunk_len.min(2048);
                weights.par_chunks_mut(tile).enumerate().for_each(|(i, out)| {
                    let first = i * tile;
                    let start = first & chunk_mask;
                    pgl_x86::scale(&eq_lo[start..start + out.len()], group.group_eq_hi[first >> chunk_vars], out);
                });
                weights
            };
            #[cfg(not(all(feature = "prover", target_arch = "x86_64")))]
            let col_weights: Vec<E> = (0..direct_cols)
                .into_par_iter()
                .map(|c| eq_lo[c & chunk_mask] * group.group_eq_hi[c >> chunk_vars])
                .collect();
            let eq_row = Equality::new(rho_f);
            enum DirectTask<'a> {
                Cells(&'a [crate::ccs::Cell]),
                #[cfg(feature = "prover")]
                Block(usize, usize),
            }
            let mut tasks = Vec::new();
            for (l, matrix) in matrices.iter().enumerate() {
                let power = mat_powers[l];
                #[cfg(feature = "prover")]
                if eq_row.low.len() <= DIRECT_MATRIX_CHUNK && group.setup.rows().has_row_patterns(l) {
                    let blocks = group.setup.private_rows().div_ceil(eq_row.low.len());
                    tasks.extend((0..blocks).map(|block| (power, DirectTask::Block(l, block))));
                    continue;
                }
                tasks.extend(matrix.chunks(DIRECT_MATRIX_CHUNK).map(|chunk| (power, DirectTask::Cells(chunk))));
            }
            let mat_part = tasks
                .into_par_iter()
                .map(|(power, task)| match task {
                    DirectTask::Cells(chunk) => power * direct_matrix_evaluation(chunk, &col_weights, &eq_row),
                    #[cfg(feature = "prover")]
                    DirectTask::Block(l, block) => {
                        let first = block * eq_row.low.len();
                        let rows = group.setup.rows().patterned_rows(matrices, l, first, first + eq_row.low.len())
                            .expect("cached coefficient rows");
                        let mut subtotal = super::sumcheck::ProductSum::default();
                        for ((columns, factors), &low) in rows.zip(&eq_row.low) {
                            if !columns.is_empty() {
                                let terms = columns.iter().copied().zip(factors.iter().copied());
                                subtotal.add(direct_row(terms, &col_weights), low);
                            }
                        }
                        power * eq_row.high[block] * subtotal.value()
                    }
                })
                .reduce(|| E::ZERO, |a, b| a + b);
            total + eq_part + mat_part
        })
    })
}

/// `−λ_c · Σ_k ψ_k / (τ_k − value)` for each value of a table (`countWeights`).
fn count_weights(bound: u64, lambda: E, challenges: &Challenges) -> Result<Vec<E>, CompressError> {
    let inverses = Inverses::new(bound, &challenges.taus)?;
    Ok(inverses.combine(&challenges.psi).into_iter().map(|weight| -(lambda * weight)).collect())
}

/// A chunk outside both the stored witness and the column layout contributes zero until it
/// merges with a nonzero witness chunk. Its key and equality terms remain needed at that merge.
#[cfg(feature = "prover")]
pub(crate) struct WeightTail {
    claim: usize,
    // First global and local chunk indices and number of complete deferred chunks.
    offset: usize,
    first: usize,
    count: usize,
    mu: E,
    evaluation: [E; D],
    blocks: Equality,
}

#[cfg(feature = "prover")]
impl WeightTail {
    pub(crate) fn claim(&self) -> usize {
        self.claim
    }

    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn first(&self) -> usize {
        self.first
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }
}

#[cfg(feature = "prover")]
pub(crate) fn restore_tails(tails: &[WeightTail], delta: E, folded: &[[u64; 2]], point: &[E], entries: &mut [[E; 2]]) {
    use super::sumcheck::WEIGHT_CHUNK;
    let Some(first) = tails.iter().map(|tail| tail.first * 2).min() else { return };
    let end = tails.iter().map(|tail| (tail.first + tail.count) * 2).max().unwrap();
    let half = WEIGHT_CHUNK / 2;
    debug_assert_eq!(1 << point.len(), half);
    let (lane_point, block_point) = point.split_at(LANE_VARS);
    let lanes: [E; D] = equality(lane_point, D).try_into().expect("lane cube");
    let form = Point::new(delta).lanes(&lanes);
    let blocks = equality(block_point, half / D);
    // The key part at a given half-chunk is the same for all claims.
    let key: Vec<_> = folded[first * half..end * half].par_chunks_exact(half).map(|chunk| {
        chunk.as_chunks::<D>().0.iter().zip(&blocks).fold(E::ZERO, |sum, (key, &weight)| sum + dot(&form, &key.map(super::key::extension)) * weight)
    }).collect();
    for tail in tails {
        let eval = dot(&lanes, &tail.evaluation);
        entries[2 * tail.offset..2 * (tail.offset + tail.count)].par_iter_mut().enumerate().for_each(|(i, entry)| {
            let h = 2 * tail.first + i;
            let b = h * blocks.len();
            let eq = blocks.iter().enumerate().fold(E::ZERO, |sum, (j, &w)| sum + tail.blocks.at(b + j) * w);
            *entry = [E::ZERO, key[h - first] * tail.mu + eval * eq];
        });
    }
}

#[cfg(feature = "prover")]
pub(crate) const BLOCKS_PER_TASK: usize = super::sumcheck::WEIGHT_CHUNK / D;
#[cfg(feature = "prover")]
struct Projection<'a> {
        setup: &'a LaneSetup,
        offset: usize,
        columns: Vec<E>,
        threes: Vec<Fq>,
        evaluation: [E; D],
        powers: [E; D],
        block_count: usize,
        deferred: core::ops::Range<usize>,
        blocks: Equality,
        mu: E,
    }
#[cfg(feature = "prover")]
pub(crate) struct Prepared<'a> {
    projections: Vec<Projection<'a>>,
    tails: Vec<WeightTail>,
}
#[cfg(feature = "prover")]
pub(crate) fn prepare<'a>(
    claims: &[Claim<'a>],
    layout: &Layout,
    challenges: &Challenges,
    fresh_weights: &mut [Option<crate::backend::SparseColumnWeights<'_>>],
    live: &[usize],
) -> Prepared<'a> {
    use super::sumcheck::WEIGHT_CHUNK;
    let point = Point::new(challenges.delta);
    let transform = super::ring::LaneTransform::new(&point);
    let mut by_offset: Vec<_> = (0..claims.len()).collect();
    by_offset.sort_unstable_by_key(|&c| layout.cells[c].witness.offset);
    let mut projections = Vec::with_capacity(claims.len());
    let mu = powers(challenges.mu, claims.len());
    let mut tails = Vec::new();
    for c in by_offset {
        let (claim, cells, mu) = (&claims[c], layout.cells[c], mu[c]);
        let omega = omega_powers(claim, challenges.omega);
        // Claim order is all running claims followed by all fresh ones. Release each packed
        // table as soon as its projection has consumed it, even when offsets reorder the claims.
        let cached = c.checked_sub(claims.len() - fresh_weights.len()).and_then(|index| fresh_weights[index].take());
        let columns = match cached {
            Some(weights) => {
                let powers = &omega[KAPPA + 1..];
                let layout = claim.setup.layout();
                let count = layout.spans().map_or(layout.columns(), |(head, spans)| head.saturating_add(spans.len()).min(layout.columns()));
                (0..count)
                    .into_par_iter()
                    .map(|c| {
                        if c == 0 {
                            return E::ZERO;
                        }
                        weights.column(c).fold(E::ZERO, |sum, (matrix, &[re, im])| sum + powers[matrix] * E { re, im })
                    })
                    .collect()
            }
            None => column_weights(claim, &omega),
        };
        let threes = threes(claim.setup.layout().digits());
        let powers = transform.scaled_powers(mu);
        let evaluation = transform.lanes_scaled(&Evaluation::new(claim, &omega).lanes, &powers);
        let blocks = Equality::new(claim.r_hi());
        let layout = claim.setup.layout();
        let mut deferred = 0..0;
        if let Some(live) = live.get(c)
            && cells.witness.offset.is_multiple_of(WEIGHT_CHUNK) && layout.spans().is_some() {
            let first = (*live).max(layout.elements_of(layout.columns())).div_ceil(BLOCKS_PER_TASK);
            let end = cells.blocks / BLOCKS_PER_TASK;
            if first < end {
                deferred = first..end;
                tails.push(WeightTail { claim: c, offset: cells.witness.offset / WEIGHT_CHUNK + first, first, count: end - first,
                    mu, evaluation, blocks: Equality::new(claim.r_hi()) });
            }
        }
        projections.push(Projection { setup: claim.setup, offset: cells.witness.offset, columns, threes, evaluation, powers, block_count: cells.blocks, deferred, blocks, mu });
    }
    Prepared { projections, tails }
}
#[cfg(all(feature = "prover", test))]
pub(crate) fn table(
    claims: &[Claim<'_>],
    layout: &Layout,
    challenges: &Challenges,
    folded: &[[u64; 2]],
    fresh_weights: &mut [Option<crate::backend::SparseColumnWeights<'_>>],
    live: &[usize],
) -> Result<(Vec<Vec<E>>, Vec<WeightTail>), CompressError> {
    assemble(layout, challenges, folded, prepare(claims, layout, challenges, fresh_weights, live), None).map(|(table, tails, _)| (table, tails))
}
#[cfg(feature = "prover")]
type AssembledWeights = (Vec<Vec<E>>, Vec<WeightTail>, Option<[E; 3]>);

#[cfg(feature = "prover")]
pub(crate) fn assemble(
    layout: &Layout,
    challenges: &Challenges,
    folded: &[[u64; 2]],
    prepared: Prepared<'_>,
    signed: Option<&[i8]>,
) -> Result<AssembledWeights, CompressError> {
    use super::sumcheck::WEIGHT_CHUNK;
    let Prepared { projections, tails } = prepared;
    let signed = signed.filter(|_| layout.cells.iter().all(|c| c.table.is_none()) && projections.iter().all(|p| p.offset.is_multiple_of(2)));
    let point = Point::new(challenges.delta);
    let transform = super::ring::LaneTransform::new(&point);
    let key = folded.as_chunks::<D>().0;
    let blocks = layout.cells.iter().map(|cells| cells.blocks).max().unwrap_or(0);
    let key = &key[..blocks];
    let batches: Vec<Vec<_>> = key
        .par_chunks(BLOCKS_PER_TASK)
        .enumerate()
        .map(|(task, key)| {
        let first = task * BLOCKS_PER_TASK;
        let mut outputs: Vec<_> = projections.iter().filter(|p| first < p.block_count && !p.deferred.contains(&task)).map(|p| {
            (p, Vec::with_capacity((p.block_count - first).min(key.len()) * D), super::sumcheck::SignedPairSums::default())
        }).collect();
        if outputs.is_empty() {
            return Vec::new();
        }
        for (offset, key) in key.iter().enumerate() {
            let block = first + offset;
            let key = key.map(super::key::extension);
            let mut projected = None;
            for (projection, output, sums) in &mut outputs {
                if block >= projection.block_count { continue; }
                let weight = projection.blocks.at(block);
                let owners = projection.setup.owners().of(block);
                let lanes: [E; D] = if owners.len() == 0 {
                    let key = projected.get_or_insert_with(|| transform.lanes(&key));
                    core::array::from_fn(|i| key[i] * projection.mu + projection.evaluation[i] * weight)
                } else {
                    let mut coefficients = key;
                    let layout = projection.setup.owners();
                    if let Some(range) = layout.single_digit_columns(block) {
                        let start = range.start;
                        coefficients[0] += projection.columns[start];
                        for (coefficient, column) in coefficients[1..].iter_mut().rev().zip(start + 1..range.end) {
                            *coefficient -= projection.columns[column];
                        }
                    } else {
                        layout.visit_columns(block, |c, digit, lanes| {
                            let weight = projection.columns[c];
                            for (lane, &scale) in lanes.zip(&projection.threes[digit..]) {
                                let term = weight.scale(scale);
                                if lane == 0 { coefficients[0] += term; } else { coefficients[D - lane] -= term; }
                            }
                        });
                    }
                    let lanes = transform.lanes_scaled(&coefficients, &projection.powers);
                    core::array::from_fn(|i| lanes[i] + projection.evaluation[i] * weight)
                };
                if let Some(digits) = signed {
                    let start = projection.offset + block * D;
                    sums.accumulate::<false>(&lanes, digits.get(start..).unwrap_or_default());
                }
                output.extend_from_slice(&lanes);
            }
        }
            outputs
                .into_iter()
                .map(|(p, values, sums)| (p.offset + first * D, values, signed.map(|_| sums.values())))
                .collect()
    })
        .collect();

    // An aligned projection transfers its allocation directly to the first sum-check round.
    // Mixed layouts may place a short count table between projections or leave a zero gap.
    let mut table = vec![Vec::new(); layout.witness_len.div_ceil(WEIGHT_CHUNK)];
    let chunk_len = |i: usize| (layout.witness_len - i * WEIGHT_CHUNK).min(WEIGHT_CHUNK);
    let mut store = |mut offset: usize, values: Vec<E>| {
        let i = offset / WEIGHT_CHUNK;
        if !values.is_empty() && offset.is_multiple_of(WEIGHT_CHUNK) && values.len() == chunk_len(i) {
            table[i] = values;
            return;
        }
        let mut cells = values.as_slice();
        while !cells.is_empty() {
            let i = offset / WEIGHT_CHUNK;
            let start = offset % WEIGHT_CHUNK;
            let count = cells.len().min(chunk_len(i) - start);
            let output = &mut table[i];
            output.resize(chunk_len(i), E::ZERO);
            output[start..start + count].copy_from_slice(&cells[..count]);
            cells = &cells[count..];
            offset += count;
        }
    };
    let mut initial = signed.map(|_| [E::ZERO; 3]);
    for (offset, values, partial) in batches.into_iter().flatten() {
        if let (Some(total), Some(part)) = (&mut initial, partial) {
            for (acc, v) in total.iter_mut().zip(part) {
                *acc += v;
            }
        }
        store(offset, values);
    }
    for (cells, lambda) in layout.cells.iter().zip(&challenges.lambda) {
        if let Some((bound, counts)) = cells.table {
            let weights = count_weights(bound, *lambda, challenges)?;
            store(counts.offset, weights);
        }
    }
    for (i, chunk) in table.iter_mut().enumerate() {
        if chunk.is_empty() && tails.iter().any(|t| (t.offset..t.offset + t.count).contains(&i)) { continue; }
        chunk.resize(chunk_len(i), E::ZERO);
    }
    Ok((table, tails, initial))
}

/// The lane weights of `eq(ρ_lo, ·)` at `δ`, and each run's coefficient `μ^c · selector`, point
/// `β = ρ[6..vars]` and blocks (the model's `laneForm` and `uses`).
pub(crate) struct Uses<'a> {
    pub(crate) form: [E; D],
    pub(crate) claims: Vec<Use<'a>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Use<'a> {
    pub(crate) coefficient: E,
    pub(crate) point: &'a [E],
    pub(crate) blocks: usize,
}

impl Use<'_> {
    fn same_domain(&self, other: &Self) -> bool {
        self.blocks == other.blocks && self.point == other.point
    }
}

impl<'a> Uses<'a> {
    pub(crate) fn new(layout: &Layout, challenges: &Challenges, rho: &'a [E]) -> Self {
        let lanes: [E; D] = equality(&rho[..LANE_VARS], D).try_into().expect("D lane weights");
        let claims = layout
            .cells
            .iter()
            .zip(powers(challenges.mu, layout.cells.len()))
            .map(|(cells, mu)| Use { coefficient: mu * cells.witness.selector(rho), point: &rho[LANE_VARS..cells.witness.vars], blocks: cells.blocks })
            .collect();
        Self { form: Point::new(challenges.delta).lanes(&lanes), claims }
    }

    #[cfg(feature = "prover")]
    pub(crate) fn key_groups(&self) -> Vec<Use<'a>> {
        let mut groups: Vec<Use<'a>> = Vec::new();
        for claim in &self.claims {
            match groups.iter_mut().find(|group| group.same_domain(claim)) {
                Some(group) => group.coefficient += claim.coefficient,
                None => groups.push(*claim),
            }
        }
        groups
    }
}

/// The key's part of `G(ρ)` on the folded key (`keyPart`), which the key sum-check proves.
#[cfg(all(feature = "prover", test))]
pub(crate) fn key_part(uses: &Uses<'_>, folded: &[E]) -> E {
    uses.key_groups().into_iter().fold(E::ZERO, |sum, claim| {
        let blocks = folded.par_chunks(D).zip(equality(claim.point, claim.blocks)).map(|(key, weight)| weight * dot(&uses.form, key)).reduce(|| E::ZERO, |a, b| a + b);
        sum + claim.coefficient * blocks
    })
}

/// In a packed layout, the digits of a field column occupy consecutive lanes. Their
/// weighted sum has at most two distinct block factors when the width is at most D.
/// The two lane sums depend only on the starting lane, so all such columns share them.
fn verifier_digits(layout: &crate::folding::Layout, blocks: &[E], form: &[E; D]) -> Vec<E> {
    let three = threes(layout.digits());
    let packed: Option<[(E, E); D]> = (layout.spans().is_some() && three.len() <= D).then(|| {
        core::array::from_fn(|start| {
            let mut parts = [E::ZERO; 2];
            for (i, &power) in three.iter().enumerate() {
                parts[(start + i) / D] += form[(start + i) % D].scale(power);
            }
            (parts[0], parts[1])
        })
    });
    (0..layout.columns()).into_par_iter().map(|column| {
        let mut span = layout.span(column);
        if let Some(sums) = &packed {
            let width = span.len();
            let Some((k, lane)) = span.next() else { return E::ZERO };
            if width == 1 { return blocks[k] * form[lane]; }
            let (lo, hi) = sums[lane];
            let first = blocks[k] * lo;
            return if lane + width <= D { first } else { first + blocks[k + 1] * hi };
        }
        span.zip(&three).fold(E::ZERO, |sum, ((k, lane), &power)| sum + (blocks[k] * form[lane]).scale(power))
    }).collect()
}

/// The matrices' part of `G(ρ)` (`matrixTrue`, `laneVerifier`'s `matrixPass` with one group a
/// run): `Σ_c coefficient_c · Σ_m ω^{κ+1+m} Σ v · eq(r, y) · d(col)` over run `c`'s private cells
/// `(y, col, v)` outside column 0, with each column's digit weight
/// `d(col) = Σ_i 3^i eq(β_c, k_i) conjugate(form)(t_i)` over its digits' lanes `(k_i, t_i)`. So
/// claims with the same setup and block domain can share `d`. Their row weight is
/// `Σ_c coefficient_c · eq(r_c, y)`.
pub(crate) fn matrix_part(claims: &[Claim<'_>], challenges: &Challenges, uses: &Uses<'_>) -> E {
    struct Group<'setup, 'domain, 'rows> {
        setup: &'setup LaneSetup,
        domain: Use<'domain>,
        row_points: Vec<(&'rows [E], E)>,
    }

    let mut groups: Vec<Group<'_, '_, '_>> = Vec::new();
    for (run, claim) in claims.iter().zip(&uses.claims) {
        let row = (run.point.as_slice(), claim.coefficient);
        match groups.iter_mut().find(|group| core::ptr::eq(group.setup, run.setup) && group.domain.same_domain(claim)) {
            Some(group) => group.row_points.push(row),
            None => groups.push(Group { setup: run.setup, domain: *claim, row_points: vec![row] }),
        }
    }

    let form = conjugate(&uses.form);
    groups.into_iter().fold(E::ZERO, |total, group| {
        let matrices = group.setup.private_matrices();
        let layout = group.setup.layout();
        let omega = powers(challenges.omega, KAPPA + 1 + matrices.len());
        let blocks = equality(group.domain.point, group.domain.blocks);
        let digits = verifier_digits(layout, &blocks, &form);
        let used = group.setup.private_rows();
        let rows: Vec<_> = group.row_points.into_iter().map(|(point, coefficient)| {
            let mut rows = Rows::new(point, used);
            rows.high.iter_mut().for_each(|high| *high *= coefficient);
            rows
        }).collect();
        // The matrices share this projection. Materialize a dense prefix when cells use
        // it repeatedly, capped to 32 MiB for one claim or 128 MiB when multiple claims share
        // the setup and domain; sparse relations keep their factored tables.
        let max_rows = if rows.len() > 1 { 128 << 20 } else { 32 << 20 };
        let max_rows=max_rows/size_of::<E>();
        let cells = matrices.iter().map(Vec::len).sum::<usize>();
        let projection = (used <= max_rows && used <= cells / 2).then(|| {
            let mut values = vec![E::ZERO; used];
            values.par_chunks_mut(D).enumerate().for_each(|(block, out)| {
                for row in &rows {
                    let high = row.high[block];
                    for (cell, &low) in out.iter_mut().zip(&row.low) {
                        *cell += low * high;
                    }
                }
            });
            values
        });
        let row_weight = |row: u32| match &projection {
            Some(values) => values[row as usize],
            None => rows.iter().fold(E::ZERO, |sum, eq| sum + eq.at(row)),
        };
        let tasks: Vec<(E, &[crate::ccs::Cell])> = matrices
            .iter()
            .zip(&omega[KAPPA + 1..])
            .flat_map(|(cells, &power)| cells.chunks(4096).map(move |chunk| (power, chunk)))
            .collect();
        let group_sum = tasks
            .into_par_iter()
            .map(|(power, chunk)| {
                let (mut re_lo, mut im_lo) = (0u128, 0u128);
                let (mut re_w, mut im_w) = (0u32, 0u32);
                for row in chunk.chunk_by(|a, b| a.row == b.row) {
                    let mut subtotal = E::ZERO;
                    for cell in row {
                        if cell.col == 0 {
                            continue;
                        }
                        let digit = digits[cell.col as usize];
                        if cell.val == Fq::ONE {
                            subtotal += digit;
                        } else if cell.val == -Fq::ONE {
                            subtotal -= digit;
                        } else {
                            subtotal += digit.scale(cell.val);
                        }
                    }
                    let rw = row_weight(row[0].row);
                    let bd = u128::from(subtotal.im.get()) * u128::from(rw.im.get());
                    for term in [u128::from(subtotal.re.get()) * u128::from(rw.re.get()), bd, bd] {
                        let (s, c) = re_lo.overflowing_add(term);
                        re_lo = s;
                        re_w += u32::from(c);
                    }
                    for term in [
                        u128::from(subtotal.re.get()) * u128::from(rw.im.get()),
                        u128::from(subtotal.im.get()) * u128::from(rw.re.get()),
                    ] {
                        let (s, c) = im_lo.overflowing_add(term);
                        im_lo = s;
                        im_w += u32::from(c);
                    }
                }
                power * E { re: Fq::from_u160(re_lo, re_w), im: Fq::from_u160(im_lo, im_w) }
            })
            .reduce(|| E::ZERO, |a, b| a + b);
        total + group_sum
    })
}

/// The rest of `G(ρ)` in closed form (`closedPart`): `Eval_K`'s rows, and the counts of each table.
pub(crate) fn closed_part(claims: &[Claim<'_>], layout: &Layout, challenges: &Challenges, uses: &Uses<'_>, rho: &[E]) -> Result<E, CompressError> {
    let mut total = E::ZERO;
    for (((run, cells), claim), lambda) in claims.iter().zip(&layout.cells).zip(&uses.claims).zip(&challenges.lambda) {
        let evaluation = Evaluation::new(run, &omega_powers(run, challenges.omega));
        total += claim.coefficient * dot(&uses.form, &evaluation.lanes) * prefix_equality(claim.point, claim.blocks, run.r_hi());
        if let Some((bound, counts)) = cells.table {
            let weights = count_weights(bound, *lambda, challenges)?;
            total += counts.selector(rho) * dot(&equality(&rho[..counts.vars], weights.len()), &weights);
        }
    }
    Ok(total)
}

#[cfg(test)]
#[path = "../tests/verifier_digits.rs"]
mod verifier_digit_tests;

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::ccs::{Cell, Columns};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prepared_fresh_weights_require_the_exact_point_and_power() {
        let table = FreshWeights::default();
        let point = [E::ONE, E::ZERO, E { re: Fq::reduce(23), im: -Fq::ONE }];
        let omega = E { re: -Fq::ONE, im: Fq::reduce(17) };
        let n = 5069;
        let mut values: Vec<_> = (0..n).map(|i| E { re: -Fq::reduce(i + 1), im: Fq::reduce(i * 137) }).collect();
        let width = values.len();
        values.resize(8192, E::ONE);
        let values = Arc::new(values);
        let other = FreshWeights::default();
        for bits in [4, 11, 12, 14] {
            let low = eq_table(&[omega; 14][..bits], 1);
            let high = eq_table(&[point[2]; 10][..14 - bits], 1);
            let evaluate = |weights: &FreshWeights, p: &[E], w| weights.evaluate(p, w, width, &low, &high);
            table.store(&point, omega, &values);
            assert_eq!(evaluate(&other, &point, omega), None);
            assert_eq!(evaluate(&table, &point[..2], omega), None);
            assert_eq!(evaluate(&table, &[E::ZERO, E::ONE, point[2]], omega), None);
            assert_eq!(evaluate(&table, &point, omega + E::ONE), None);
            let expected = values[..width].iter().enumerate().fold(E::ZERO, |sum, (i, &v)| sum + v * low[i % low.len()] * high[i / low.len()]);
            assert_eq!(evaluate(&table, &point, omega), Some(expected));
            let held = table.0.lock().unwrap();
            assert_eq!(evaluate(&table, &point, omega), None);
            drop(held);
            assert!(table.take_buffer().is_none());
            assert_eq!(evaluate(&table, &point, omega), None);
        }
        table.store(&point, omega, &values);
        drop(values);
        assert_eq!(table.take_buffer().unwrap().len(), 8192);
    }

    #[test]
    fn direct_matrix_verifier_matches_unsorted_cells_across_chunks() {
        let x = Fq::reduce;
        let cols = [E::ONE, E { re: x(31), im: x(5) }, E { re: x(29), im: x(7) }];
        let point: Vec<_> = (0..8).map(|n| E { re: x(n + 3), im: x(n + 11) }).collect();
        let row_weights = eq_table(&point, 1);
        let factored = Equality::new(&point);
        let cells: Vec<_> = (0..DIRECT_MATRIX_CHUNK + 64).map(|i| {
            let row = if i.abs_diff(DIRECT_MATRIX_CHUNK) < 11 { 77 } else { (i / 3 * 57) % 256 };
            Cell {
                row: row as u32,
                col: (i % cols.len()) as u32,
                val: [Fq::ONE, -Fq::ONE, x(9), x(13)][i % 4],
            }
        }).collect();
        for prefix in [0, DIRECT_MATRIX_CHUNK - 1, DIRECT_MATRIX_CHUNK, cells.len()] {
            let reference = cells[..prefix].iter().filter(|c| c.col != 0).fold(E::ZERO, |sum, cell| {
                sum + row_weights[cell.row as usize] * cols[cell.col as usize].scale(cell.val)
            });
            let projected = cells[..prefix].chunks(DIRECT_MATRIX_CHUNK).fold(E::ZERO, |sum, chunk| {
                sum + direct_matrix_evaluation(chunk, &cols, &factored)
            });
            assert_eq!(projected, reference);
        }
    }

    #[test]
    fn direct_rows_skip_column_zero_and_preserve_carries_across_split_rows() {
        let cols = [E::ONE, E { re: -Fq::ONE, im: -Fq::reduce(2) }, E { re: -Fq::reduce(5), im: -Fq::ONE }];
        let point = [E { re: Fq::reduce(19), im: Fq::reduce(37) }; 12];
        let row_weights = eq_table(&point, 1);
        let split = Equality::new(&point);
        let mut cells = Vec::new();
        for (row, n) in [(63, 1), (64, 401), (191, 33), (0, DIRECT_MATRIX_CHUNK + 11), (4095, 17)] {
            for i in 0..n {
                cells.push(Cell { row, col: (i % 3) as u32, val: -Fq::reduce((i + 1) as u64) });
            }
        }
        let expected = cells.iter().filter(|c| c.col != 0).fold(E::ZERO, |total, c| {
            total + row_weights[c.row as usize] * cols[c.col as usize].scale(c.val)
        });
        let actual = cells.chunks(DIRECT_MATRIX_CHUNK).fold(E::ZERO, |total, chunk| {
            total + direct_matrix_evaluation(chunk, &cols, &split)
        });
        assert_eq!(actual, expected);
    }

    #[test]
    fn cached_row_weights_match_the_cell_scan_at_each_point() {
        use crate::ccs::Rows;

        let mut cells = Vec::new();
        for row in 0..1031u32 {
            if row % 7 != 0 {
                for i in 0..[1, 17, 32, 401][row as usize % 4] {
                    cells.push(Cell { row, col: (row + i) % 11, val: -Fq::reduce(u64::from(i) + 1) });
                }
            }
        }
        let matrices = [cells];
        let index = Rows::new(&matrices, 1031);
        assert!(!index.has_row_patterns(0));
        assert_eq!(index.patterned_rows(&matrices, 0, 0, 1031).unwrap().count(), 1031);
        assert!(index.has_row_patterns(0));
        for seed in [3, 81] {
            let cols: [E; 11] = core::array::from_fn(|i| E { re: -Fq::reduce(i as u64 + seed), im: -Fq::ONE });
            let point = [E { re: Fq::reduce(seed), im: Fq::reduce(17) }; 11];
            let eq = Equality::new(&point);
            let expected = matrices[0].chunks(DIRECT_MATRIX_CHUNK).fold(E::ZERO, |acc, chunk| {
                acc + direct_matrix_evaluation(chunk, &cols, &eq)
            });
            let mut actual = E::ZERO;
            for (block, first) in (0..1031).step_by(eq.low.len()).enumerate() {
                let mut subtotal = super::super::sumcheck::ProductSum::default();
                let rows = index.patterned_rows(&matrices, 0, first, first + eq.low.len()).unwrap();
                for ((columns, factors), &low) in rows.zip(&eq.low) {
                    let terms = columns.iter().copied().zip(factors.iter().copied());
                    subtotal.add(direct_row(terms, &cols), low);
                }
                actual += eq.high[block] * subtotal.value();
            }
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn direct_projection_matches_the_matrix_cells_across_tiles() {
        let cell = |row, col, val| Cell { row, col, val };
        let point = [E { re: Fq::reduce(2), im: Fq::reduce(5) }; 8];
        let rows = eq_table(&point, 1);
        let powers = powers(E { re: Fq::reduce(3), im: Fq::reduce(7) }, 9);
        for shift in [E::ONE, E { re: Fq::reduce(11), im: Fq::reduce(13) }] {
            let shifted_powers: Vec<E> = powers.iter().map(|&p| p * shift).collect();
            for count in [0, 1, 4, 8, 9] {
                let matrices: Vec<_> = (0..count).map(|m| vec![
                    cell(0, 0, Fq::ONE),
                    cell(1, 1, -Fq::ONE),
                    cell(2, 37, Fq::reduce(14)),
                    cell(3, 37, -Fq::ONE),
                    cell(4, 511, Fq::ONE),
                    cell(5, 512, -Fq::ONE),
                    cell(130, 512, Fq::reduce(17)),
                    cell(137, 513, Fq::reduce(17)),
                    cell(143, 513, Fq::ONE),
                    cell(143, 513, -Fq::ONE),
                    cell(6, 519 + m as u32, Fq::reduce(5)),
                ]).collect();
                let columns = Columns::new(&matrices, 530);
                for len in [0, 1, 511, 512, 513, 530] {
                    let mut expect = vec![E::ZERO; len];
                    for (matrix, &power) in matrices.iter().zip(&shifted_powers) {
                        for cell in matrix.iter().filter(|c| c.col != 0 && (c.col as usize) < len) {
                            expect[cell.col as usize] += power * rows[cell.row as usize].scale(cell.val);
                        }
                    }
                    let mut actual = vec![E::ONE; len];
                    direct_matrix_columns(&columns, &matrices, &shifted_powers[..count], &point, &rows, &mut actual);
                    assert_eq!(actual, expect, "shift={shift:?}, matrices={count}, columns={len}");
                }
            }
        }
    }
}
