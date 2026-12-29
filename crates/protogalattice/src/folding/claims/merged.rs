//! # DR-015's merged sum-check on an accumulator's linear equation (Lean `AccLin`;
//! `Implementation/Folding/Merged/Computation/Verifier.lean`'s `eTildeC` and `eqLoEltC`, `Implementation/Folding/Merged/Computation/Prover.lean`'s
//! `mergedHonestLC`)
//!
//! The merged sum-check reads its input accumulator through one linear equation
//! `Σ_i ω_i X_i = c_0` over the accumulator's claims `X_i` at its carried point `r` (DR-027,
//! section 5), in its term
//!
//! `γ² · Σ_{l,a} K̃_{2l+a}(X_lo) · ẽ_a(X_hi) · L̃_l(X)`,
//!
//! with `K_i` the coefficient vector of `p ↦ ct(ê(β_lo) · ω_i · p)`, `e_a(j) = coord_a(eq(r, j))`
//! and `L_l(u₀, w₀)` the accumulator's linear values. The step's accumulator gives the weights
//! (`folding::claims::reads::linear`). Here are what it reads: the weights `pow_i(β)` and their sums, `ẽ_a`
//! and `a(x)` at a point. The prover builds the corresponding tables in `backend::merged`.
//!
//! **The live positions.** The prover's secret tables are zero from a public position on, and `Q`
//! is zero wherever they are, since `NC(0) = 0` and every term of `F` is a product of at least one
//! row. The prover sums over the live positions alone and keeps its secret tables only that long
//! (`backend::merged::kept`). The messages are the ones the sum over the whole cube gives.

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Ring, Rq};

use crate::support::sumcheck::{eq_table, eq_val};

/// `pow_i(β) = ∏_{l : bit l of i} β_l`, for every claim row `i < n`. The bit test reads a public
/// index.
pub(crate) fn row_powers(beta: &[Rq], n: usize) -> Vec<Rq> {
    (0..n).map(|i| beta.iter().enumerate().filter(|(l, _)| i >> l & 1 == 1).fold(Rq::ONE, |p, (_, b)| p * *b)).collect()
}

/// `Σ_i weights[i] · values[i]`, with public weights: the relation's `Σ_a pow_a(β)·row_a` on a
/// secret witness (`T = Secret<Rq>`) or the IVC verifier's public one (`T = Rq`), and `c_0`'s
/// `Σ_a pow_a(β)·Ŷ_a`.
pub(crate) fn weighted_sum<T: Ring + From<Rq>>(values: &[T], weights: &[Rq]) -> T {
    weights.iter().zip(values).fold(T::zero(), |acc, (w, v)| acc + T::from(*w) * v.clone())
}

/// `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u)` (`eTildeC`), with
/// the conjugate `r̄`. Conjugation fixes F_q, so on the cube `conj(eq(r, j)) = eq(r̄, j)` and these
/// are the multilinear extensions of `e_a(j) = coord_a(eq(r, j))`. `(2u)⁻¹ = u/4`, since `u² = 2`.
pub(crate) fn e_tilde(r: &[E], x: &[E]) -> [E; 2] {
    let conj: Vec<E> = r.iter().map(|c| c.conj()).collect();
    let (at, at_conj) = (eq_val(r, x), eq_val(&conj, x));
    let half = Fq::reduce(2).inv();
    let inv_2u = E { re: Fq::ZERO, im: Fq::reduce(4).inv() };
    [(at + at_conj).scale(half), (at - at_conj) * inv_2u]
}

/// `a_0(x)`, `a_1(x)` (`eqLoEltC`): the ring elements whose coefficient `k` is
/// `coord_c(eq(bits(k), x))`, so that `Σ_k eq(bits(k), x) X^k = a_0(x) + a_1(x) u`.
pub(crate) fn eq_lo_elements(x: &[E]) -> [Rq; 2] {
    let eq = eq_table(x, 1);
    [0, 1].map(|c| Rq::from_coeffs(core::array::from_fn(|k| eq[k].coord(c))))
}
