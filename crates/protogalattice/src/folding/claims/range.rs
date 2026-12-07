//! # Π_NC's pieces, as DR-015's merged sum-check reads them (DR-003; `Implementation/Folding/Range/Computation/NC.lean`,
//! `Implementation/Folding/Range/Computation/Rq.lean`)
//!
//! The cube's bits 0–5 pick a coefficient and bits 6 and up a position, so point `x` names
//! coefficient `t = Σ_{i<6} x_i 2^i` of `w_p` with `p = Σ_s x_{6+s} 2^s` (`idx = binEquiv 6`).
//! Π_NC no longer runs alone: its polynomial `NC` is one term of the merged sum-check, and its
//! constant-term reading of a claim (`derived_claim`, DR-003's twist) gives every claim the merged
//! final check reads (`merged`).
//!
//! **Shape-free.** Every function here takes its own sizes (the witness length, `b`), never a
//! `StepShape`.

use pgl_arith::{D, E, Fq, LOG_SLOTS, Rq};

use crate::support::sumcheck::eq_table;

/// `derivedClaim`: `y′ = Σ_{t<64} eq(bits(t), x) · ((y_0)_t + (y_1)_t u)` for a point `x` of the
/// six coefficient bits, `ct(ê(x) · (y_0 + y_1 u))`.
pub(crate) fn derived_claim(x: &[E], y: &[Rq]) -> E {
    debug_assert_eq!(x.len(), LOG_SLOTS);
    let eq = eq_table(x, 1);
    (0..D).fold(E::ZERO, |acc, t| acc + eq[t] * E { re: y[0].coeff(t), im: y[1].coeff(t) })
}

/// `NC(y) = ∏_{a=−b+1}^{b−1} (y − a)`.
pub(crate) fn range_poly(y: E, b: usize) -> E {
    let b = b as i64;
    (-b + 1..b).fold(E::ONE, |acc, a| acc * (y - E::from_base(Fq::from_i64(a))))
}
