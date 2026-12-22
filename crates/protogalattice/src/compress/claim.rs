//! # Each run's claims (`Implementation/Folding/Lane/Computation/Compress.lean`'s `honestValues`, `namedClaims`, `namedMult` and
//! `ClaimCheck`; `Implementation/Folding/Lane/Computation/Fresh.lean`'s `FreshCheck`)
//!
//! Ours. A claim is a witness of a run's circuit at a point `r = r_lo ‖ r_hi` of the lane cube: the
//! run's `U_n` at its point, with its table (the running claim), or its last fresh instance at the
//! end point of its fresh sum-check, without one (the fresh claim). The prover names its `Eval_K`
//! and `Eval_A` at `r`, the argument proves them of the claim's slice of `W`, and the verifier
//! checks them. `Eval_K` is `conjugate(eq(r_lo, ·))` times the witness claim
//! `X_0 = Σ_j eq(r_hi, j) w_j` in `E^64`, and `Eval_A` of matrix `m` with column 0's term
//! `u · μ_m(0)` added is the claim `X_{m+1}` of the lane cube's rows, `u = 1` for a fresh claim.
//!
//! **A running claim** ([`check`]): `U_n`'s witness multiplier is `G_0 = g · ê(r_lo)` with the
//! scalar `g` (`Run::scale`), so `G_0 · X_0 = g · Eval_K` (`mulCoord_witness`). Coordinate `a` of
//! each lane of claim `l` is the named claim `X̂_{2l+a}` (`namedClaims`), and the stacked equation
//! `Σ_a pow_a(β) row_a = e` must hold on them with the multipliers `g` on `Eval_K` and `G_{m+1}` on
//! `Eval_A` (`namedMult`, `ClaimCheck`).
//!
//! **A fresh claim** ([`fresh_value`]): its fresh sum-check's final value must be
//! `eq(α, ρ) (NC(v_0) + γ Σ_j c_j ∏_{l ∈ S_j} (v_{l+1} + P_l(ρ)))` with `v_0` lane `0` of `Eval_K`,
//! which is `w̃(ρ)`, and `v_{l+1}` lane `0` of `Eval_A` plus `μ_l(0)`, which is `(M_l z)~(ρ)`
//! (`mle_witnessCell`, `mle_freshRow`).
//!
//! The named commitment and point are the claim's own, so the checks' other two clauses hold by
//! construction. The prover names the values from the witness's claims with column 0 read as 0,
//! `X_l(0, w)`: a run carries its claims `X_l(u, w)` at `U_n`'s point (`LaneRunState`), and the
//! fresh sum-check's kernels give `X_l(1, w₁)` at its end point ([`at_zero`]).

use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};
use rayon::prelude::*;

#[cfg(feature = "prover")]
use super::key::LANE_VARS;
#[cfg(feature = "prover")]
use super::ring::{conjugate, multiply};
#[cfg(feature = "prover")]
use super::weights::equality;
use crate::support::par::on_large_stacks;
use super::{Named, Run};
#[cfg(feature = "prover")]
use crate::support::backend::{Reason, Secret, SecretVec};
use crate::circuit::ccs::{Cell, combine, public_term};
use crate::folding::{LaneAccInstance, LaneSetup, Multiplier, equation_of};
use crate::folding::claims::range::range_poly;
use crate::support::sumcheck::{eq_at, eq_table, eq_val};

/// Lean's `scaleRead g`: the constant `g` on lane 0, 0 elsewhere.
fn scale_read(g: E) -> [E; D] {
    core::array::from_fn(|lane| if lane == 0 { g } else { E::ZERO })
}

/// `X_l(0, w)` from claims `X_l(u, w)` at `point`: claim `m + 1` without column 0's term
/// `u · μ_m(0)`, coordinate by coordinate, and claim 0, which reads no column, as it is. They become
/// public here, as the named values (`Reason::Claims`).
#[cfg(feature = "prover")]
pub(crate) fn at_zero(constant: &[E], u: &Rq, claims: &[Secret<Rq>]) -> Vec<Rq> {
    let mut at_zero = SecretVec::zeros(claims.len());
    for (i, (out, &claim)) in at_zero.iter_mut().zip(claims).enumerate() {
        let weight = (i / 2).checked_sub(1).and_then(|matrix| constant.get(matrix)).copied().unwrap_or(E::ZERO);
        *out = claim - u.scale(weight.coord(i % 2));
    }
    at_zero.declassify(Reason::Claims)
}

/// Scalar named values `[w̃(ρ), (M_0^{priv} z)~(ρ), …, (M_{s−1}^{priv} z)~(ρ)]` from the fresh
/// sum-check's final folded evaluations `raw`, using `at_zero` as the single claims crossing.
#[cfg(feature = "prover")]
pub(crate) fn fresh_scalars_at_zero(
    setup: &LaneSetup,
    state: &[Fq],
    rho: &[E],
    constant: &[E],
    raw: &[Secret<E>],
) -> Vec<E> {
    let make_rq = |c0: Secret<Fq>| {
        let mut coeffs = [Secret::new(Fq::ZERO); D];
        coeffs[0] = c0;
        Secret::<Rq>::from_coeffs(coeffs)
    };
    let mut rqs = SecretVec::zeros(2 * raw.len());
    for (pair, &value) in rqs.as_chunks_mut::<2>().0.iter_mut().zip(raw) {
        pair[0] = make_rq(value.re());
        pair[1] = make_rq(value.im());
    }
    let zeroed = at_zero(constant, &Rq::ONE, &rqs);
    let has_lane = !setup.lane_ranges().is_empty();
    let public_cells = setup.verifier_key().summary().public_cells();
    let mut out = Vec::with_capacity(if has_lane { raw.len() } else { raw.len().saturating_sub(1) });
    for l in 0..raw.len() {
        if l == 0 && !has_lane {
            continue;
        }
        let mut val = E { re: zeroed[2 * l].coeff(0), im: zeroed[2 * l + 1].coeff(0) };
        if let Some(matrix) = l.checked_sub(1) {
            val -= public_term(&public_cells[matrix], rho, state);
        }
        out.push(val);
    }
    out
}

/// Batched fresh sum-check final value:
/// `eq(α, ρ) · Σ_c β^c (is_lane(ρ) · NC(v_{c,0}) + γ Σ_j c_j ∏_{l ∈ S_j} (v_{c,l} + μ_{c,l}(0) + P_{c,l}(ρ)))`.
pub(crate) fn batched_fresh_value(
    runs: &[&Run<'_>],
    alpha: &[E],
    gamma: E,
    beta: E,
    rho: &[E],
    named: &[&[E]],
) -> E {
    let mut constants: Vec<(*const LaneSetup, Vec<E>)> = Vec::new();
    let mut sum = E::ZERO;
    let mut weight = E::ONE;
    for (run, values) in runs.iter().zip(named) {
        let setup = run.setup();
        let ptr = setup as *const LaneSetup;
        let constant = match constants.iter().position(|(p, _)| *p == ptr) {
            Some(idx) => &constants[idx].1,
            None => {
                constants.push((ptr, constant_column(setup, rho)));
                &constants.last().expect("just pushed").1
            }
        };
        let key = setup.verifier_key();
        let has_lane = !setup.lane_ranges().is_empty();
        let (lane_term, mat_values) = if has_lane {
            let lane_weight = crate::folding::sumcheck::direct::is_lane_mle(setup.lane_ranges(), rho);
            (lane_weight * range_poly(values[0], 2), &values[1..])
        } else {
            (E::ZERO, *values)
        };
        let d: Vec<E> = mat_values
            .iter()
            .zip(constant)
            .zip(key.summary().public_cells())
            .map(|((&v, &c), cells)| v + c + public_term(cells, rho, run.state()))
            .collect();
        let term = lane_term + gamma * combine(key.summary().terms(), &d);
        sum += weight * term;
        weight *= beta;
    }
    eq_val(alpha, rho) * sum
}

/// A fresh-only run's words in the transcript's statement: `pgl/pp`, steps (`1`), blocks, matrices,
/// and public state (without a redundant Ajtai commitment).
pub(crate) fn fresh_run_words(run: &Run<'_>) -> Vec<Fq> {
    let mut words = run.setup().verifier_key().pp().words().to_vec();
    words.extend([u64::from(run.steps()), run.blocks() as u64, run.matrices() as u64].map(Fq::reduce));
    words.extend_from_slice(run.state());
    words
}

pub(crate) fn scalar_named_words(named: &[E]) -> Vec<Fq> {
    named.iter().flat_map(|value| [value.re, value.im]).collect()
}

/// The values the honest prover names for a witness `w` at `point` with the claims
/// `x = X_l(0, w)` (`honestValues`): lane by lane, `Eval_K = conjugate(eq(r_lo, ·)) · X_0` with
/// `X_0 = Σ_j eq(r_hi, j) w_j`, a negacyclic product in `E^64`, and `Eval_A` of matrix `m`,
/// `X_{m+1}(0, w) = Σ_k B_{m,k} · w_k`, the block `B_{m,k} = Σ μ_m(c) 3^i X^{−t}` over element
/// `k`'s lanes `(t, c, i)` with `c ≠ 0`.
#[cfg(feature = "prover")]
pub(crate) fn named(point: &[E], matrices: usize, x: &[Rq]) -> Named {
    let lanes = |l: usize| -> [E; D] { core::array::from_fn(|h| E { re: x[2 * l].coeff(h), im: x[2 * l + 1].coeff(h) }) };
    let low: [E; D] = equality(&point[..LANE_VARS], D).try_into().expect("D lane weights");
    Named { eval_k: multiply(&conjugate(&low), &lanes(0)), eval_a: (1..=matrices).map(lanes).collect() }
}

/// Aligned blocks of equal coefficients in a matrix's constant column. For a block of
/// `2^k` rows the sum of the low `k` equality weights is one, for every challenge point.
#[derive(Debug)]
pub(crate) struct ConstantColumn {
    by_free_bits: Vec<Vec<(u32, Fq)>>,
}

impl ConstantColumn {
    pub(crate) fn new(matrix: &[Cell]) -> Self {
        let mut by_free_bits: Vec<Vec<(u32, Fq)>> = Vec::new();
        let mut cells = matrix.iter().filter(|cell| cell.col == 0).peekable();
        while let Some(cell) = cells.next() {
            let mut start = u64::from(cell.row);
            let mut end = start + 1;
            while cells.next_if(|next| u64::from(next.row) == end && next.val == cell.val).is_some() {
                end += 1;
            }
            while start < end {
                let bits = start.trailing_zeros().min((end - start).ilog2());
                let index = bits as usize;
                if by_free_bits.len() <= index {
                    by_free_bits.resize_with(index + 1, Vec::new);
                }
                by_free_bits[index].push(((start >> bits) as u32, cell.val));
                start += 1u64 << bits;
            }
        }
        Self { by_free_bits }
    }

    pub(crate) fn at(&self, point: &[E]) -> E {
        self.by_free_bits.iter().enumerate().map(|(bits, blocks)| {
            let point = &point[bits..];
            if blocks.len() <= 16 {
                return blocks.iter().map(|&(row, value)| eq_at(point, row as usize).scale(value)).fold(E::ZERO, |a, b| a + b);
            }
            let (lo, hi) = point.split_at(point.len() / 2);
            let (lo, hi) = (eq_table(lo, 1), eq_table(hi, 1));
            on_large_stacks(|| blocks.par_iter().with_min_len(512).map(|&(row, value)| {
                let row = row as usize;
                (lo[row % lo.len()] * hi[row / lo.len()]).scale(value)
            }).reduce(|| E::ZERO, |a, b| a + b))
        }).fold(E::ZERO, |a, b| a + b)
    }
}

/// `μ_m(0) = Σ_y eq(r, y) M_m(y, 0)` of each matrix, over the setup's constant-column blocks.
pub(crate) fn constant_column(setup: &LaneSetup, point: &[E]) -> Vec<E> {
    setup.constant_columns().iter().map(|column| column.at(point)).collect()
}

/// `ClaimCheck` of a running claim whose named values have the run's shape: the claims `X̂_{2l+a}`
/// (`namedClaims`) satisfy `U_n`'s stacked equation under the multipliers `g` on `Eval_K` and
/// `U_n`'s `G_{m+1}` on `Eval_A` of matrix `m` (`namedMult`).
pub(crate) fn check(setup: &LaneSetup, accumulator: &LaneAccInstance, scale: E, named: &Named) -> bool {
    let matrices = setup.verifier_key().shape().s();
    let constant = constant_column(setup, accumulator.r());
    let u = accumulator.u();
    let mut x = Vec::with_capacity(2 * (matrices + 1));
    for l in 0..=matrices {
        let lanes: [E; D] = core::array::from_fn(|h| if l == 0 { named.eval_k[h] } else { named.eval_a[l - 1][h] + constant[l - 1].scale(u.coeff(h)) });
        for a in 0..2 {
            x.push(Rq::from_coeffs(core::array::from_fn(|h| lanes[h].coord(a))));
        }
    }
    let mut multipliers = accumulator.multipliers();
    multipliers[0] = Multiplier::of(&scale_read(scale));
    equation_of(&multipliers, accumulator.y(), accumulator.beta(), &x) == *accumulator.e()
}

/// `FreshCheck`'s final value: `eq(α, ρ) (NC(v_0) + γ Σ_j c_j ∏_{l ∈ S_j} (v_{l+1} + P_l(ρ)))` on
/// the fresh claim's named values at the end point `rho`, with the run's public state `state`.
pub(crate) fn fresh_value(setup: &LaneSetup, state: &[Fq], alpha: &[E], gamma: E, rho: &[E], named: &Named) -> E {
    let key = setup.verifier_key();
    let constant = constant_column(setup, rho);
    let public = key.summary().public_cells();
    let total = public.iter().map(Vec::len).sum::<usize>();
    let split = rho.len() / 2;
    let scale = 1usize << (rho.len() - split);
    let cached = (total.saturating_mul(rho.len()) >= 2 * scale && scale <= 1 << 17)
        .then(|| (eq_table(&rho[..split], 1), eq_table(&rho[split..], 1)));
    let term = |cells: &[Cell]| match &cached {
        None => public_term(cells, rho, state),
        Some((lo, hi)) => cells.iter().fold(E::ZERO, |sum, c| {
            let row = c.row as usize;
            sum + (lo[row & (lo.len() - 1)] * hi[row >> split]).scale(c.val * state[c.col as usize - 1])
        }),
    };
    let d: Vec<E> = named.eval_a.iter().zip(&constant).zip(public).map(|((family, &weight), cells)| family[0] + weight + term(cells)).collect();
    eq_val(alpha, rho) * (range_poly(named.eval_k[0], key.shape().b()) + gamma * combine(key.summary().terms(), &d))
}

/// A run's words in the transcript's statement: its key's `pgl/pp`, which binds its circuit and
/// seed, its steps, blocks and matrices, `U_n`'s words in the digest's order (`laneAccBytes`)
/// after two steps or more, then its last fresh instance's commitment and its public state.
pub(crate) fn run_words(run: &Run<'_>) -> Vec<Fq> {
    let mut words = run.setup().verifier_key().pp().words().to_vec();
    words.extend([u64::from(run.steps()), run.blocks() as u64, run.matrices() as u64].map(Fq::reduce));
    if let Some(running) = run.running() {
        words.extend(running.words());
    }
    words.extend(pgl_arith::codec::to_words(run.commitment()));
    words.extend_from_slice(run.state());
    words
}

/// A claim's named values as words, each lane as its two coordinates.
pub(crate) fn named_words(named: &Named) -> Vec<Fq> {
    core::iter::once(&named.eval_k).chain(&named.eval_a).flat_map(|family| family.iter().flat_map(|value| [value.re, value.im])).collect()
}

/// The claims `X_l(0, w)` at `point` of a witness, from the witness itself (`folding::decide::claims`
/// at `u = 0`), `2(s + 1)` ring elements, coordinate `a` of claim `l` at `2l + a`. `w(j)` gives the
/// witness's element `j`. The tests check [`at_zero`] against it.
#[cfg(test)]
pub(crate) fn claims(setup: &LaneSetup, point: &[E], witness: impl Fn(usize) -> Rq + Sync) -> Vec<Rq> {
    crate::folding::claims(setup, &Rq::ZERO, witness, point, crate::support::par::threads())
}
