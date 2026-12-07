//! # The ring twist and a multiplier's action (DR-027, section 3, which DR-030 keeps;
//! `Implementation/Folding/Stack/Computation/Twist.lean`, `Implementation/Folding/Stack/Computation/Acc.lean`)
//!
//! A vector `C ∈ E^N` acts on `R_q ⊗ E` as the multiplier `g_0 + g_1 u`, `g_a = tw(coord_a ∘ C)`,
//! where `tw` is DR-003's twist for `X^64 + 1`: `tw(c)_0 = c_0` and `tw(c)_i = −c_{64−i}`, so that
//! `ct(tw(c) · p) = Σ_t c_t p_t` for every `p ∈ R_q` (`negaRingTwist`, `cf_negaTwR_mul`). With
//! `u² = 2`, `(g_0 + g_1 u)(y_0 + y_1 u) = (g_0 y_0 + 2 g_1 y_1) + (g_0 y_1 + g_1 y_0) u`, whose
//! constant term is `Σ_t C_t (y_{0,t} + y_{1,t} u)` (`ctR_mulCoord`). Public data only: a
//! multiplier comes from the challenges and the accumulator's generators.

use pgl_arith::{D, E, Fq, Ring, Rq};

/// `negaTwRC`: the twist of `c ∈ F_q^N`, `c(t)` its entry `t`. On a ring element's coefficients
/// it is DR-030's twisted read, coefficient `t` of `tw(y)` being `ct(y · X^t)` (`twReadC`).
pub(crate) fn twist(c: impl Fn(usize) -> Fq) -> Rq {
    Rq::from_coeffs(core::array::from_fn(|i| if i == 0 { c(0) } else { -c(D - i) }))
}

/// A vector `C ∈ E^N` as a multiplier of `R_q ⊗ E`, by its two coordinates `g_a = tw(coord_a ∘ C)`
/// (`twRC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Multiplier {
    g: [Rq; 2],
}

impl Multiplier {
    /// The multiplier of `c`, `N` entries.
    pub(crate) fn of(c: &[E]) -> Multiplier {
        debug_assert_eq!(c.len(), D);
        Multiplier { g: [0, 1].map(|a| twist(|t| c[t].coord(a))) }
    }

    /// `g_0` and `g_1`, the twists of `C`'s two coordinates.
    pub(crate) fn coords(&self) -> &[Rq; 2] {
        &self.g
    }

    /// `mulCoordCoeffC`: the coefficient of `y_b` in coordinate `a` of `G · y`: `g_0` for `a = b`,
    /// `2 g_1` for `(b, a) = (1, 0)`, since `u² = 2`, and `g_1` for `(b, a) = (0, 1)`.
    pub(crate) fn coeff(&self, b: usize, a: usize) -> Rq {
        match (b, a) {
            _ if a == b => self.g[0],
            (1, 0) => self.g[1] + self.g[1],
            _ => self.g[1],
        }
    }

    /// `mulCoordC`: `G · (y_0 + y_1 u)` by its two coordinates, `Σ_b coeff(b, a) · y_b`, on a secret
    /// claim (the prover's stack, the final check's rows) or a public one: 4 ring products.
    pub(crate) fn act<T: Ring + From<Rq>>(&self, y: &[T]) -> [T; 2] {
        [0, 1].map(|a| (0..2).fold(T::zero(), |sum, b| sum + T::from(self.coeff(b, a)) * y[b].clone()))
    }
}
