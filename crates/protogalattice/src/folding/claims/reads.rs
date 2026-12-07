//! # The readings, the accumulator's equation and the output's multipliers on the lane cube
//! (DR-030, section 3, on DR-027's sections 1, 2 and 5; `Implementation/Folding/Lane/Computation/Verifier.lean`,
//! `Implementation/Folding/Stack/Computation/Reads.lean`, `Implementation/Folding/Stack/Computation/Acc.lean`)
//!
//! A reading of an instance's claims `X_0, …, X_s` (claim `l` at `2l` and `2l + 1`, its
//! coordinates in E's basis) is `Σ_l Σ_{t<N} C_{l,t} (X_{2l,t} + X_{2l+1,t} u)` for vectors
//! `C_l ∈ E^N` (`readCfC`). A row's value has no coefficient axis, so a matrix claim is read
//! through its constant term `ct`, the vector `e_0`. The `J = s + 2` readings ([`Readings`],
//! `laneCfOfC`) at `(r_lo, μ_0, K)` are:
//!
//! - reading `0`, `ê(r_lo)` on claim 0, Π_NC's;
//! - reading `k = 1, …, s`, `e_0` on claim `k`, `ct(X_k)`, Π_CCS's for matrix `k − 1`;
//! - reading `s + 1`, the accumulator's: `μ_0 ê(r_lo)` on claim 0 and the dense `K_l ∈ E^N` on
//!   claim `l + 1`;
//!
//! with `ê(x)_t = eq(bits(t), x)`. Placing reading `k` at `bits(k) ∈ {0,1}^{ℓ₂}`, little-endian,
//! gives the multipliers `G_l = Σ_k eq(λ⃗, bits(k)) C_{k,l}` (DR-027's `stackCfC`), which act
//! through the twist (`super::twist`), and the stacked claim `Ŷ = Σ_l G_l · X_l` ([`stack`],
//! `stackClaimC`) has `ct(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k` (`ctR_stackClaim`). The output's
//! generators are the input equation's weights at `(β_lo, ρ)`: [`weight0`] (`laneWt0C`) and
//! [`weights_k`] (`laneWtKC`).

use alloc::vec::Vec;

#[cfg(feature = "prover")]
use pgl_arith::Fq;
use pgl_arith::{D, E, LOG_SLOTS, Ring, Rq};

use crate::folding::LaneAccInstance;
use crate::folding::transcript::schedule::ROWS;
use super::twist::{Multiplier, twist};
#[cfg(feature = "prover")]
use crate::support::backend::{Secret, SecretVec};
use crate::folding::claims::merged::{e_tilde, eq_lo_elements, row_powers, weighted_sum};
use crate::folding::claims::range::derived_claim;
use crate::support::sumcheck::{eq_at, eq_table};

/// `u`, E's second basis element.
#[cfg(feature = "prover")]
const U: E = E { re: Fq::ZERO, im: Fq::ONE };

/// `e_0`: the constant term's reading of a claim, `ct(X) = Σ_t e_{0,t} X_t`.
#[cfg(any(feature = "prover", test))]
const E0: [E; D] = {
    let mut v = [E::ZERO; D];
    v[0] = E::ONE;
    v
};

/// DR-030's readings at `(r_lo, μ_0, K)` (`laneCfOfC`), each vector `C_{k,l}` a scalar times
/// `ê(r_lo)`, `e_0` or `K_l`. Public.
pub(crate) struct Readings<'a> {
    e_hat: Vec<E>,
    mu0: E,
    k: &'a [[E; D]],
}

impl Readings<'_> {
    /// The family at `r_lo ∈ E^{ℓ₀}`, `μ_0 ∈ E` and `K ∈ (E^N)^s`.
    pub(crate) fn new<'a>(rlo: &[E], mu0: E, k: &'a [[E; D]]) -> Readings<'a> {
        debug_assert_eq!(rlo.len(), LOG_SLOTS);
        Readings { e_hat: eq_table(rlo, 1), mu0, k }
    }

    /// `J = s + 2`.
    pub(crate) fn count(&self) -> usize {
        self.k.len() + 2
    }

    /// `C_{k,l}` as a scalar and a vector, or `None` where it is 0: `ê` for `(0, 0)`, `e_0` for
    /// `(k, k)` with `1 ≤ k ≤ s`, and for `k = s + 1` `μ_0 ê` on claim 0 and `K_{l−1}` on claim
    /// `l ≥ 1`.
    #[cfg(any(feature = "prover", test))]
    fn vector(&self, k: usize, l: usize) -> Option<(E, &[E])> {
        if k == self.k.len() + 1 {
            Some(if l == 0 { (self.mu0, &self.e_hat[..]) } else { (E::ONE, &self.k[l - 1][..]) })
        } else if k != l {
            None
        } else if k == 0 {
            Some((E::ONE, &self.e_hat))
        } else {
            Some((E::ONE, &E0))
        }
    }

    /// `laneMultiplier_coeff`: `G_l = Σ_k eq(λ⃗, bits(k)) C_{k,l}` for `l = 0, …, s`, as multipliers.
    pub(crate) fn multipliers(&self, lam: &[E]) -> Vec<Multiplier> {
        let last = eq_at(lam, self.count() - 1);
        let leading = eq_at(lam, 0) + last * self.mu0;
        let witness: [E; D] = core::array::from_fn(|t| leading * self.e_hat[t]);
        let matrices = self.k.iter().enumerate().map(|(l, row)| {
            let mut weighted = row.map(|value| last * value);
            weighted[0] += eq_at(lam, l + 1);
            Multiplier::of(&weighted)
        });
        core::iter::once(Multiplier::of(&witness)).chain(matrices).collect()
    }

    /// `readCfC` of each reading `k < J` on one instance's secret claims `x`, `2(s + 1)` ring
    /// elements: `v_k = Σ_l Σ_t C_{k,l,t} (x_{2l,t} + x_{2l+1,t} u)`, the prover's values. Secret
    /// arithmetic only.
    #[cfg(feature = "prover")]
    pub(crate) fn read_secret(&self, x: &[Secret<Rq>]) -> SecretVec<E> {
        (0..self.count())
            .map(|k| {
                (0..=self.k.len()).fold(Secret::new(E::ZERO), |sum, l| match self.vector(k, l) {
                    Some((scale, v)) => sum + inner(scale, v, &x[2 * l], &x[2 * l + 1]),
                    None => sum,
                })
            })
            .collect()
    }

    /// [`Readings::read_secret`] on public claims: the tests read the honest values with it.
    #[cfg(test)]
    pub(crate) fn read(&self, x: &[Rq]) -> Vec<E> {
        (0..self.count())
            .map(|k| {
                (0..=self.k.len()).fold(E::ZERO, |sum, l| match self.vector(k, l) {
                    Some((scale, v)) => v.iter().enumerate().fold(sum, |sum, (t, &vt)| sum + scale * vt * E { re: x[2 * l].coeff(t), im: x[2 * l + 1].coeff(t) }),
                    None => sum,
                })
            })
            .collect()
    }
}

/// `laneToLinC`: the equation `Σ_i ω_i X_i = c_0` of `acc`, its multipliers `G` rebuilt from its
/// generators: `ω_{2l+b} = Σ_a pow_a(β) · mulCoordCoeff(G_l, b, a)` and `c_0 = e + Σ_a pow_a(β) Ŷ_a`.
/// It holds at a witness exactly when `Σ_a pow_a(β) row_a = e` over the stacked rows
/// (`stackAccEq_iff_lin`).
pub(crate) fn linear(acc: &LaneAccInstance) -> Linear {
    let powers = row_powers(acc.beta(), ROWS);
    let powers = &powers;
    let weights = acc.multipliers().iter().flat_map(|g| (0..ROWS).map(move |b| (0..ROWS).fold(Rq::ZERO, |sum, a| sum + powers[a] * g.coeff(b, a)))).collect();
    Linear { weights, c0: *acc.e() + weighted_sum(acc.y(), powers) }
}

/// `laneWt0C`: the output's weight on the witness claim,
/// `μ_0' = Σ_a K̃(ω_a)(ρ_lo) · ẽ_a(r_hi; ρ_hi)`, with `K̃(ω)(x) = ct(ê(β_lo) · ω · a(x))` and `ẽ_a`
/// at the input's carried point's last ℓ₁ coordinates.
pub(crate) fn weight0(weights: &[Rq], r: &[E], beta_lo: &[E], rho: &[E]) -> E {
    let (rho_lo, rho_hi) = rho.split_at(LOG_SLOTS);
    let [a0, a1] = eq_lo_elements(rho_lo);
    let e = e_tilde(&r[LOG_SLOTS..], rho_hi);
    (0..ROWS).fold(E::ZERO, |sum, a| sum + derived_claim(beta_lo, &[weights[a] * a0, weights[a] * a1]) * e[a])
}

/// `laneWtKC`: the output's vectors on the matrix claims,
/// `K'_{l,t} = Σ_a ẽ_a(r; ρ) · ct(ê(β_lo) · ω_{2(l+1)+a} · X^t)`, with `ẽ_a` at the whole carried
/// point. Each `ct(ê(β_lo) · ω · X^t)` is coefficient `t` of `tw(tw(ê_b(β_lo)) · ω)` in each
/// coordinate `b` (`kCoeffLC_eq_twRead`), so a weight takes two ring products, not 64 readings.
pub(crate) fn weights_k(weights: &[Rq], r: &[E], beta_lo: &[E], rho: &[E]) -> Vec<[E; D]> {
    let e = e_tilde(r, rho);
    let tw = Multiplier::of(&eq_table(beta_lo, 1));
    weights.as_chunks::<ROWS>().0[1..]
        .iter()
        .map(|w| {
            let mut out = [E::ZERO; D];
            for (a, omega) in w.iter().enumerate() {
                let [k0, k1] = tw.coords().map(|g| {
                    let h = g * *omega;
                    twist(|i| h.coeff(i))
                });
                for (t, o) in out.iter_mut().enumerate() {
                    *o += e[a] * E { re: k0.coeff(t), im: k1.coeff(t) };
                }
            }
            out
        })
        .collect()
}

/// `Σ_t s·v_t (x_{0,t} + x_{1,t} u)` on a secret claim `x_0 + x_1 u`.
#[cfg(feature = "prover")]
fn inner(scale: E, v: &[E], x0: &Secret<Rq>, x1: &Secret<Rq>) -> Secret<E> {
    v.iter().enumerate().fold(Secret::new(E::ZERO), |sum, (t, &vt)| {
        let c = scale * vt;
        sum + c * Secret::<E>::from_base(x0.coeff(t)) + (c * U) * Secret::<E>::from_base(x1.coeff(t))
    })
}

/// `stackClaimC`: `Ŷ = Σ_l G_l · X_l` of one instance's claims `x` (claim `l` at `2l` and
/// `2l + 1`), by its two coordinates, on secret claims (the prover's, the final check's at the
/// carried point) or public ones (the final check's on a public witness).
pub(crate) fn stack<T: Ring + From<Rq>>(g: &[Multiplier], x: &[T]) -> [T; 2] {
    g.iter().zip(x.as_chunks::<2>().0).fold([T::zero(), T::zero()], |[s0, s1], (g, y)| {
        let [a0, a1] = g.act(y);
        [s0 + a0, s1 + a1]
    })
}

/// An accumulator's one linear equation `Σ_i ω_i X_i = c_0` over its claims at its carried point
/// (DR-027, section 5, `toLinC`), which DR-015's sum-check reads in place of `(Y, β)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Linear {
    /// `ω_{2l+b} = Σ_a pow_a(β) · mulCoordCoeff(G_l, b, a)`, one per claim row.
    pub(crate) weights: Vec<Rq>,
    /// `c_0 = e + Σ_a pow_a(β) Ŷ_a`.
    pub(crate) c0: Rq,
}

/// `γ²`'s coefficient of the claimed sum, `v_acc = ct(ê(β_lo) · c_0)` (`vAccC` on `laneToLinC`).
pub(crate) fn v_acc(c0: &Rq, beta_lo: &[E]) -> E {
    eq_table(beta_lo, 1).iter().zip(c0.coeffs()).fold(E::ZERO, |sum, (weight, &coeff)| sum + weight.scale(coeff))
}
