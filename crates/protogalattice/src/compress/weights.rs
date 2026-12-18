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
#[cfg(any(feature = "prover", test))]
pub(crate) struct Equality {
    low: Vec<E>,
    high: Vec<E>,
    bits: usize,
}

#[cfg(any(feature = "prover", test))]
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

    #[cfg(feature = "prover")]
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
    cols: &crate::circuit::ccs::Columns,
    private: &[Vec<crate::circuit::ccs::Cell>],
    mat_powers: &[E],
    eq_all: &[E],
    out: &mut [E],
) {
    let neg_one = -Fq::ONE;
    let column_weight = |column| {
        cols.column(private, column).fold(E::ZERO, |sum, (matrix, cells)| {
            let subtotal = cells.fold(E::ZERO, |acc, cell| {
                let w = eq_all[cell.row as usize];
                if cell.val == Fq::ONE {
                    acc + w
                } else if cell.val == neg_one {
                    acc - w
                } else {
                    acc + w.scale(cell.val)
                }
            });
            sum + mat_powers[matrix] * subtotal
        })
    };
    if let Some(groups) = cols.groups(private) {
        let plan = cols.weight_plan(groups, private);
        let first_is_one = mat_powers.first().copied() == Some(E::ONE);
        out.par_chunks_mut(512).enumerate().for_each(|(tile, out)| {
            let first = tile * 512;
            let mut start = groups.offsets[first] as usize;
            for ((column, dst), &occupied) in (first..).zip(out).zip(&groups.masks[first..]) {
                let end = start + occupied.count_ones() as usize;
                let codes = &plan[start..end];
                if column == 0 || occupied == 0 {
                    *dst = E::ZERO;
                } else {
                    let mut mask = occupied;
                    let mut acc = super::sumcheck::ProductSum::default();
                    let mut has_acc = false;
                    let mut direct = E::ZERO;
                    let mut fallback = false;
                    for &code in codes {
                        if code == u32::MAX {
                            fallback = true;
                            break;
                        }
                        let matrix = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let e = eq_all[(code >> 1) as usize];
                        let signed = if code & 1 == 0 { e } else { -e };
                        if matrix == 0 && first_is_one {
                            direct += signed;
                        } else {
                            acc.add(signed, mat_powers[matrix]);
                            has_acc = true;
                        }
                    }
                    *dst = if fallback {
                        column_weight(column)
                    } else if has_acc {
                        direct + acc.value()
                    } else {
                        direct
                    };
                }
                start = end;
            }
        });
    } else {
        out.par_iter_mut().enumerate().for_each(|(column, dst)| {
            *dst = if column == 0 { E::ZERO } else { column_weight(column) };
        });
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
) -> Vec<E> {
    super::akita::on_large_stacks(|| {
        let lane_ranges = setup.lane_ranges();
        let has_lane = !lane_ranges.is_empty();
        let matrices = setup.private_matrices().len();
        let omega_powers = powers(omega, matrices + usize::from(has_lane));
        let mat_powers = if has_lane { &omega_powers[1..] } else { &omega_powers[..] };
        let used = setup.rows().used();
        let direct_cols = setup.direct_cols();
        let padded_len = num_chunks << chunk_vars;
        let max_lane_end = lane_ranges.iter().map(|&(_, end)| end.min(direct_cols)).max().unwrap_or(0);
        let eq_all = crate::support::sumcheck::eq_prefix(rho_fresh, used.max(max_lane_end), crate::support::par::threads());
        buf.resize(padded_len, E::ZERO);
        direct_matrix_columns(setup.columns(), setup.private_matrices(), mat_powers, &eq_all, &mut buf[..direct_cols]);
        buf[direct_cols..padded_len].fill(E::ZERO);
        for &(start, end) in lane_ranges {
            let end = end.min(direct_cols);
            if start < end {
                buf[start..end].par_iter_mut().zip(&eq_all[start..end]).for_each(|(dst, &w)| {
                    *dst += w;
                });
            }
        }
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

#[cfg(test)]
const DIRECT_MATRIX_CHUNK: usize = 1 << 14;

#[cfg(test)]
fn direct_matrix_evaluation(cells: &[crate::circuit::ccs::Cell], col_weights: &[E], eq_row: &Equality) -> E {
    let neg_one = -Fq::ONE;
    let mut sum = super::sumcheck::ProductSum::default();
    let low_mask = eq_row.low.len() - 1;
    for block in cells.chunk_by(|a, b| (a.row as usize >> eq_row.bits) == (b.row as usize >> eq_row.bits)) {
        let mut low_sum = super::sumcheck::ProductSum::default();
        for row in block.chunk_by(|a, b| a.row == b.row) {
            let mut subtotal = E::ZERO;
            for cell in row {
                if cell.col == 0 {
                    continue;
                }
                let cw = col_weights[cell.col as usize];
                if cell.val == Fq::ONE {
                    subtotal += cw;
                } else if cell.val == neg_one {
                    subtotal -= cw;
                } else {
                    subtotal += cw.scale(cell.val);
                }
            }
            if subtotal != E::ZERO {
                low_sum.add(subtotal, eq_row.low[row[0].row as usize & low_mask]);
            }
        }
        sum.add(low_sum.value(), eq_row.high[block[0].row as usize >> eq_row.bits]);
    }
    sum.value()
}

#[cfg(test)]
pub(crate) fn eval_direct_matrix_reference(cells: &[crate::circuit::ccs::Cell], col_weights: &[E], rho_f: &[E]) -> E {
    let mut sorted = cells.to_vec();
    sorted.sort_unstable_by_key(|c| (c.row, c.col));
    let eq_row = Equality::new(rho_f);
    direct_matrix_evaluation(&sorted, col_weights, &eq_row)
}

fn eval_direct_lane_ranges(
    setup: &LaneSetup,
    rho_f: &[E],
    rho_main: &[E],
    chunk_vars: usize,
    group_eq_hi: &[E],
) -> E {
    let lane_ranges = setup.lane_ranges();
    if lane_ranges.is_empty() {
        return E::ZERO;
    }
    let chunk_len = 1usize << chunk_vars;
    let chunk_mask = chunk_len - 1;
    let direct_cols = setup.direct_cols();
    let eq_lo_dot = crate::support::sumcheck::eq_val(&rho_f[..chunk_vars], &rho_main[..chunk_vars]);
    let mut sum = E::ZERO;
    for &(start, end) in lane_ranges {
        let end = end.min(direct_cols);
        if start >= end {
            continue;
        }
        let first_k = start >> chunk_vars;
        let last_k = (end - 1) >> chunk_vars;
        for (k, &hi) in group_eq_hi.iter().enumerate().take(last_k + 1).skip(first_k) {
            let lo_start = if k == first_k { start & chunk_mask } else { 0 };
            let lo_end = if k == last_k { ((end - 1) & chunk_mask) + 1 } else { chunk_len };
            let inner = if lo_start == 0 && lo_end == chunk_len {
                eq_lo_dot
            } else {
                prefix_equality(&rho_f[..chunk_vars], lo_end, &rho_main[..chunk_vars])
                    - prefix_equality(&rho_f[..chunk_vars], lo_start, &rho_main[..chunk_vars])
            };
            sum += inner * hi * crate::support::sumcheck::eq_at(&rho_f[chunk_vars..], k);
        }
    }
    sum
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
    super::akita::on_large_stacks(|| {
        let chunk_vars = layout.chunk_vars;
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

        let rho_main_lo = &rho_main[..chunk_vars];

        struct PreparedGroup {
            eq_part: E,
            plan: alloc::sync::Arc<super::dag::DirectDagPlan>,
            mat_powers: Vec<E>,
            y_hi_w: Vec<E>,
        }
        let prepared: Vec<PreparedGroup> = groups
            .iter()
            .map(|group| {
                let rho_f = &rho_fresh[group.batch];
                let has_lane = !group.setup.lane_ranges().is_empty();
                let eq_part = eval_direct_lane_ranges(group.setup, rho_f, rho_main, chunk_vars, &group.group_eq_hi);
                let plan = group.setup.direct_dag(chunk_vars);
                let n_mats = plan.matrices().len();
                let omega_powers = powers(omega, n_mats + usize::from(has_lane));
                let mat_powers = if has_lane { omega_powers[1..].to_vec() } else { omega_powers };
                let y_hi_w = if chunk_vars < rho_f.len() {
                    eq_table(&rho_f[chunk_vars..], 1)
                } else {
                    vec![E::ONE]
                };
                PreparedGroup { eq_part, plan, mat_powers, y_hi_w }
            })
            .collect();

        let eq_sum = prepared.iter().fold(E::ZERO, |acc, p| acc + p.eq_part);
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for (gi, prep) in prepared.iter().enumerate() {
            for mi in 0..prep.plan.matrices().len() {
                jobs.push((gi, mi));
            }
        }
        let mat_sum = jobs
            .into_par_iter()
            .map(|(gi, mi)| {
                let group = &groups[gi];
                let prep = &prepared[gi];
                let rho_f = &rho_fresh[group.batch];
                prep.mat_powers[mi] * prep.plan.matrices()[mi].eval(rho_f, rho_main_lo, &prep.y_hi_w, &group.group_eq_hi)
            })
            .reduce(|| E::ZERO, |a, b| a + b);
        eq_sum + mat_sum
    })
}

#[cfg(test)]
pub(crate) fn fresh_only_g_at_rho_reference(
    runs: &[super::Run<'_>],
    batch_of: &[usize],
    rho_fresh: &[Vec<E>],
    layout: &Layout,
    omega: E,
    mu: E,
    rho_main: &[E],
) -> E {
    super::akita::on_large_stacks(|| {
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
        groups.iter().fold(E::ZERO, |total, group| {
            let rho_f = &rho_fresh[group.batch];
            let has_lane = !group.setup.lane_ranges().is_empty();
            let direct_cols = group.setup.direct_cols();
            let eq_part = eval_direct_lane_ranges(group.setup, rho_f, rho_main, chunk_vars, &group.group_eq_hi);
            let matrices = group.setup.private_matrices();
            let omega_powers = powers(omega, matrices.len() + usize::from(has_lane));
            let mat_powers = if has_lane { &omega_powers[1..] } else { &omega_powers[..] };
            let col_weights: Vec<E> = (0..direct_cols)
                .into_par_iter()
                .map(|c| eq_lo[c & chunk_mask] * group.group_eq_hi[c >> chunk_vars])
                .collect();
            let eq_row = Equality::new(rho_f);
            let tasks: Vec<(E, &[crate::circuit::ccs::Cell])> = matrices
                .iter()
                .zip(mat_powers)
                .flat_map(|(matrix, &power)| matrix.chunks(DIRECT_MATRIX_CHUNK).map(move |chunk| (power, chunk)))
                .collect();
            let mat_part = tasks
                .into_par_iter()
                .map(|(power, chunk)| power * direct_matrix_evaluation(chunk, &col_weights, &eq_row))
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
    // First global and local chunk indices and number of complete deferred chunks.
    offset: usize,
    first: usize,
    count: usize,
    mu: E,
    evaluation: [E; D],
    blocks: Equality,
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
const BLOCKS_PER_TASK: usize = super::sumcheck::WEIGHT_CHUNK / D;
#[cfg(feature = "prover")]
enum ProjectionColumns<'s> {
    Dense(Vec<E>),
    Sparse { weights: crate::folding::SparseColumnWeights<'s>, powers: Vec<E> },
}
#[cfg(feature = "prover")]
impl ProjectionColumns<'_> {
    #[inline]
    fn at(&self, column: usize) -> E {
        match self {
            Self::Dense(values) => values[column],
            Self::Sparse { weights, powers } => {
                if column == 0 {
                    return E::ZERO;
                }
                weights.column(column).fold(E::ZERO, |sum, (matrix, &[re, im])| sum + powers[matrix] * E { re, im })
            }
        }
    }
}

#[cfg(feature = "prover")]
struct Projection<'a, 's> {
        setup: &'a LaneSetup,
        offset: usize,
        columns: ProjectionColumns<'s>,
        threes: Vec<Fq>,
        evaluation: [E; D],
        powers: [E; D],
        block_count: usize,
        deferred: core::ops::Range<usize>,
        blocks: Equality,
        mu: E,
    }
#[cfg(feature = "prover")]
pub(crate) struct Prepared<'a, 's> {
    projections: Vec<Projection<'a, 's>>,
    tails: Vec<WeightTail>,
}
#[cfg(feature = "prover")]
pub(crate) fn prepare<'a, 's>(
    claims: &[Claim<'a>],
    layout: &Layout,
    challenges: &Challenges,
    fresh_weights: &mut [Option<crate::folding::SparseColumnWeights<'s>>],
    live: &[usize],
) -> Prepared<'a, 's> {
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
            Some(weights) if std::env::var_os("PGL_STREAM_COLUMNS").is_some() => ProjectionColumns::Sparse { weights, powers: omega[KAPPA + 1..].to_vec() },
            Some(weights) => {
            let powers = &omega[KAPPA + 1..];
            let layout = claim.setup.layout();
            let count = layout.spans().map_or(layout.columns(), |(head, spans)| head.saturating_add(spans.len()).min(layout.columns()));
            let combined=powers.len()==4 && std::env::var_os("PGL_COLUMN_PRODUCT_SUM").is_some();
            let templates=combined.then(||core::array::from_fn::<_,16,_>(|mask|{
                let mut active=[E::ZERO;4];
                let mut total=E::ZERO;
                for (n,v) in powers.iter().enumerate().filter(|(i,_)|mask&(1<<i)!=0).map(|(_,v)|v).enumerate(){
                    active[n] = *v; total += *v;
                }
                (total,active)
            }));
            ProjectionColumns::Dense((0..count).into_par_iter().map(|c| {
                if c == 0 { return E::ZERO }
                if let Some(templates)=&templates && let Some((entries,mask))=weights.projection_entries(c) {
                    let (total,terms)=&templates[mask as usize];
                    let Some((first,others))=entries.split_first() else {return E::ZERO;};
                    if others.iter().all(|w|w==first) {
                        return *total * E{re:first[0],im:first[1]};
                    }
                    let mut sum=super::sumcheck::ProductSum::default();
                    for (&v,&[re,im]) in terms.iter().zip(entries){sum.add(v,E{re,im});}
                    return sum.value();
                }
                weights.column(c).fold(E::ZERO, |sum, (matrix, &[re, im])| sum + powers[matrix] * E { re, im })
            }).collect())
            }
            None => ProjectionColumns::Dense(column_weights(claim, &omega)),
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
                tails.push(WeightTail { offset: cells.witness.offset / WEIGHT_CHUNK + first, first, count: end - first,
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
    fresh_weights: &mut [Option<crate::folding::SparseColumnWeights<'_>>],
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
    prepared: Prepared<'_, '_>,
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
                        coefficients[0] += projection.columns.at(start);
                        for (coefficient, column) in coefficients[1..].iter_mut().rev().zip(start + 1..range.end) {
                            *coefficient -= projection.columns.at(column);
                        }
                    } else {
                        layout.visit_columns(block, |c, digit, lanes| {
                            let weight = projection.columns.at(c);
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
        // it repeatedly, capped to 32 MiB; sparse relations keep their factored tables.
        let max_rows = if std::env::var_os("PGL_VERIFIER_PROJECTION").is_some() && rows.len()>1 {128 << 20} else {32 << 20};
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
        let tasks: Vec<(E, &[crate::circuit::ccs::Cell])> = matrices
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

#[cfg(test)]
mod direct_dag_tests {
    use super::*;
    use crate::circuit::ccs::shape::Profile;
    use crate::circuit::ccs::{Ccs, Cell, row};
    use crate::compress::akita::SCHEDULES;
    use crate::compress::key::SEED;
    use crate::compress::{self, Run};
    use crate::folding::{LaneAccInstance, LaneSetup, Layout as LaneLayout, Span};
    use crate::support::commitment::KeySpec;
    use pgl_arith::Rq;

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }

        fn fq(&mut self) -> Fq {
            Fq::reduce(self.next_u64())
        }

        fn e(&mut self) -> E {
            E { re: self.fq(), im: self.fq() }
        }

        fn es(&mut self, n: usize) -> Vec<E> {
            (0..n).map(|_| self.e()).collect()
        }
    }

    fn build_direct_setup(span_cols: usize, rows: u32, with_lanes: bool, seed_val: u64) -> LaneSetup {
        let mut rng = Lcg(seed_val);
        let spans: Vec<Span> = (0..span_cols - 9)
            .map(|i| if with_lanes && i % 3 == 0 { Span::Lane } else { Span::Field })
            .collect();
        let layout = LaneLayout::from_spans(span_cols, span_cols, 41, 9, &spans).expect("span layout");
        let mut mats = vec![Vec::new(); 4];
        for r in 0..rows {
            let a_col = 9 + ((r as usize) % (span_cols - 9));
            let b_col = 9 + (((r as usize) * 3 + 1) % (span_cols - 9));
            let c_col = 9 + (((r as usize) * 5 + 2) % (span_cols - 9));
            mats[0].push(Cell { row: r, col: a_col as u32, val: Fq::ONE });
            mats[0].push(Cell { row: r, col: b_col as u32, val: rng.fq() });
            mats[1].push(Cell { row: r, col: b_col as u32, val: -Fq::ONE });
            mats[2].push(Cell { row: r, col: 0, val: rng.fq() });
            mats[2].push(Cell { row: r, col: c_col as u32, val: rng.fq() });
            if r % 2 == 0 {
                mats[3].push(Cell { row: r, col: c_col as u32, val: Fq::ONE });
            }
        }
        let ccs = Ccs::new((rows as usize).next_power_of_two(), span_cols, mats, row::terms().to_vec(), 4).expect("ccs");
        LaneSetup::new(ccs, layout, Profile::V1, KeySpec::Seed(SEED)).expect("setup")
    }

    #[test]
    fn fresh_only_g_at_rho_matches_reference_across_groups_lanes_and_cuts() {
        let setup_small = build_direct_setup(32, 24, true, 0x1111_2222);
        let setup_large = build_direct_setup(128, 70, false, 0x3333_4444);
        assert!(setup_small.is_direct_fresh() && !setup_small.lane_ranges().is_empty());
        assert!(setup_large.is_direct_fresh() && setup_large.lane_ranges().is_empty());

        let acc_small = LaneAccInstance::zero(setup_small.verifier_key().shape());
        let acc_large = LaneAccInstance::zero(setup_large.verifier_key().shape());
        let cm_small = vec![Rq::ZERO; setup_small.verifier_key().shape().kappa()];
        let cm_large = vec![Rq::ZERO; setup_large.verifier_key().shape().kappa()];
        let state = vec![Fq::ZERO; 8];
        let run_small = Run::of_setup(&setup_small, 1, &acc_small, &cm_small, &state).expect("run small");
        let run_large = Run::of_setup(&setup_large, 1, &acc_large, &cm_large, &state).expect("run large");

        let blocks = SCHEDULES[0].blocks();
        let mut rng = Lcg(0xabcd_ef01_2345_6789);

        // Single-setup (both with and without lane_ranges) and mixed-setup multi-batch
        // (which forces `chunk_vars < default_cut` dynamic DAG rebuild on `setup_large`).
        let cases: &[&[Run<'_>]] = &[
            &[run_small],
            &[run_large],
            &[run_small, run_small],
            &[run_large, run_small, run_large],
        ];
        for &runs in cases {
            let layout = compress::layout_fresh(runs, blocks).expect("direct fresh layout");
            let (batches, batch_of) = compress::fresh_batches(runs);
            for _ in 0..4 {
                let rho_fresh: Vec<Vec<E>> = batches.iter().map(|(counts, _)| rng.es(counts.rounds)).collect();
                let rho_main = rng.es(layout.witness_vars);
                let omega = rng.e();
                let mu = rng.e();
                let got = fresh_only_g_at_rho(runs, &batch_of, &rho_fresh, &layout, omega, mu, &rho_main);
                let expected = fresh_only_g_at_rho_reference(runs, &batch_of, &rho_fresh, &layout, omega, mu, &rho_main);
                assert_eq!(got, expected, "runs={} chunk_vars={}", runs.len(), layout.chunk_vars);
            }
        }
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::circuit::ccs::{Cell, Columns};

    #[test]
    fn fresh_only_g_at_rho_matches_prover_weight_vector() {
        use crate::circuit::ccs::shape::Profile;
        use crate::circuit::ccs::{Ccs, row};
        use crate::compress::akita::SCHEDULES;
        use crate::compress::key::SEED;
        use crate::compress::{self, Run};
        use crate::folding::{LaneAccInstance, LaneSetup, Layout as LaneLayout, Span};
        use crate::support::commitment::KeySpec;
        use pgl_arith::Rq;

        let span_cols = 64usize;
        let spans: Vec<Span> = (0..span_cols - 9)
            .map(|i| if i % 2 == 0 { Span::Lane } else { Span::Field })
            .collect();
        let lane_layout = LaneLayout::from_spans(span_cols, span_cols, 41, 9, &spans).expect("span layout");
        let mut mats = vec![Vec::new(); 4];
        for r in 0..40u32 {
            let a = 9 + ((r as usize) % (span_cols - 9));
            let b = 9 + (((r as usize) * 7 + 3) % (span_cols - 9));
            mats[0].push(Cell { row: r, col: a as u32, val: Fq::ONE });
            mats[1].push(Cell { row: r, col: b as u32, val: -Fq::ONE });
            mats[2].push(Cell { row: r, col: a as u32, val: Fq::reduce(11 + u64::from(r)) });
            mats[2].push(Cell { row: r, col: 0, val: Fq::reduce(99) });
            mats[3].push(Cell { row: r, col: b as u32, val: Fq::reduce(5) });
        }
        let ccs = Ccs::new(64, span_cols, mats, row::terms().to_vec(), 4).expect("ccs");
        let setup = LaneSetup::new(ccs, lane_layout, Profile::V1, KeySpec::Seed(SEED)).expect("setup");
        let acc = LaneAccInstance::zero(setup.verifier_key().shape());
        let cm = vec![Rq::ZERO; setup.verifier_key().shape().kappa()];
        let state = vec![Fq::ZERO; 8];
        let run = Run::of_setup(&setup, 1, &acc, &cm, &state).expect("run");
        let runs = [run, run];
        let layout = compress::layout_fresh(&runs, SCHEDULES[0].blocks()).expect("layout");
        let (batches, batch_of) = compress::fresh_batches(&runs);
        let rho_fresh: Vec<Vec<E>> = batches
            .iter()
            .map(|(counts, _)| (0..counts.rounds).map(|i| E { re: Fq::reduce(17 + i as u64 * 3), im: Fq::reduce(29 + i as u64 * 5) }).collect())
            .collect();
        let rho_main: Vec<E> = (0..layout.witness_vars)
            .map(|i| E { re: Fq::reduce(41 + i as u64 * 7), im: Fq::reduce(53 + i as u64 * 11) })
            .collect();
        let omega = E { re: Fq::reduce(7), im: Fq::reduce(13) };
        let mu = E { re: Fq::reduce(19), im: Fq::reduce(23) };

        let eq_main = eq_table(&rho_main, 1);
        let mu_powers = powers(mu, runs.len());
        let mut prover_eval = E::ZERO;
        for ((r, &b), (cells, mu_c)) in runs.iter().zip(&batch_of).zip(layout.cells.iter().zip(mu_powers)) {
            let weights = fresh_group_weights(r.setup(), &rho_fresh[b], omega, cells.blocks, layout.chunk_vars, Vec::new());
            let offset = cells.witness.offset;
            let dot_val = weights.iter().zip(&eq_main[offset..offset + weights.len()]).fold(E::ZERO, |acc, (&w, &e)| acc + w * e);
            prover_eval += mu_c * dot_val;
        }
        let dag_eval = fresh_only_g_at_rho(&runs, &batch_of, &rho_fresh, &layout, omega, mu, &rho_main);
        let ref_eval = fresh_only_g_at_rho_reference(&runs, &batch_of, &rho_fresh, &layout, omega, mu, &rho_main);
        assert_eq!(dag_eval, prover_eval);
        assert_eq!(dag_eval, ref_eval);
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
    fn direct_projection_matches_the_matrix_cells_across_tiles() {
        let cell = |row, col, val| Cell { row, col, val };
        let point = [E { re: Fq::reduce(2), im: Fq::reduce(5) }; 4];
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
                    direct_matrix_columns(&columns, &matrices, &shifted_powers[..count], &rows, &mut actual);
                    assert_eq!(actual, expect, "shift={shift:?}, matrices={count}, columns={len}");
                }
            }
        }
    }
}
