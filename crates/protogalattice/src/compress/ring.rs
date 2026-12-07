//! # Ring equations of `F_q[X]/(X^64 + 1)` over E as inner products (`Proofs/Compression/Algebra/Ring.lean`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/ring.rs` (Apache-2.0; see
//! `NOTICE`). Only the names of our types differ, and [`inverse`] and [`multiply`] are ours: E has
//! no inverse of its own, since the folding scheme never divides (DR-007).
//!
//! [`Point::value`] is Lean's `value D δ`, a ring element at `δ`, and [`Point::lanes`] is Lean's
//! `lanes D δ P`, lane `h` of which is `(X^h · P)(δ)` in the negacyclic ring.

use pgl_arith::{D, E, Fq};

pub(crate) struct Point {
    powers: [E; D],
}

impl Point {
    pub(crate) fn new(delta: E) -> Self {
        let mut powers = [E::ONE; D];
        for lane in 1..D {
            powers[lane] = powers[lane - 1] * delta;
        }
        Self { powers }
    }

    pub(crate) fn value(&self, element: &[E]) -> E {
        element.iter().zip(&self.powers).fold(E::ZERO, |sum, (&coefficient, &power)| sum + coefficient * power)
    }

    pub(crate) fn value_base(&self, element: &[Fq]) -> E {
        element.iter().zip(&self.powers).fold(E::ZERO, |sum, (&coefficient, &power)| sum + power.scale(coefficient))
    }

    pub(crate) fn lanes(&self, element: &[E; D]) -> [E; D] {
        let delta = self.powers[1];
        let mut low = [E::ZERO; D + 1];
        let mut high = [E::ZERO; D + 1];
        for lane in 0..D {
            low[lane + 1] = low[lane] + element[lane] * self.powers[lane];
            high[D - 1 - lane] = element[D - 1 - lane] + delta * high[D - lane];
        }
        core::array::from_fn(|lane| self.powers[lane] * low[D - lane] - high[D - lane])
    }
}

/// Dense lane evaluation with one shared normalization (SuperNeo `0e4366351`).
#[cfg(feature = "prover")]
pub(crate) struct LaneTransform<'a> {
    point: &'a Point,
    scaled: Option<([E; D], E)>,
    striped: bool,
}

#[cfg(feature = "prover")]
impl<'a> LaneTransform<'a> {
    pub(crate) fn new(point: &'a Point) -> Self {
        let delta_to_d = point.powers[D - 1] * point.powers[1];
        let scaled = inverse(delta_to_d).and_then(|reciprocal| {
            let factor = E::ONE + reciprocal;
            Some((point.powers.map(|power| power * factor), inverse(factor)?))
        });
        Self { point, scaled, striped: std::env::var_os("PGL_STRIPED_TRANSFORM").is_some() }
    }

    pub(crate) fn lanes(&self, element: &[E; D]) -> [E; D] {
        self.lanes_scaled(element, &self.point.powers)
    }

    pub(crate) fn scaled_powers(&self, scale: E) -> [E; D] {
        self.point.powers.map(|power| power * scale)
    }

    pub(crate) fn lanes_scaled(&self, element: &[E; D], powers: &[E; D]) -> [E; D] {
        let Some((scaled, reciprocal)) = &self.scaled else {
            return self.point.lanes(element).map(|lane| lane * powers[0]);
        };
        if self.striped {
            const STRIPES: usize = 8;
            const LANES: usize = D / STRIPES;
            let mut terms = [E::ZERO; D];
            let mut sums = [E::ZERO; STRIPES];
            for i in 0..LANES {
                for (stripe, sum) in sums.iter_mut().enumerate() {
                    let lane = stripe * LANES + i;
                    let term = element[D - 1 - lane] * scaled[D - 1 - lane];
                    terms[lane] = term;
                    *sum += term;
                }
            }
            let mut start = sums.iter().copied().fold(E::ZERO, |a, b| a + b) * *reciprocal;
            let mut current = sums.map(|v| {
                let before = start;
                start -= v;
                before
            });
            let mut result = [E::ZERO; D];
            for i in 0..LANES {
                for (stripe, s) in current.iter_mut().enumerate() {
                    let lane = stripe * LANES + i;
                    result[lane] = *s * powers[lane];
                    *s -= terms[lane];
                }
            }
            return result;
        }
        let mut terms = [E::ZERO; D];
        let mut sum = E::ZERO;
        for lane in 0..D {
            let term = element[lane] * scaled[lane];
            terms[D - 1 - lane] = term;
            sum += term;
        }
        let mut remaining = sum * *reciprocal;
        let mut result = [remaining * powers[0]; D];
        for lane in 1..D {
            remaining -= terms[lane - 1];
            result[lane] = remaining * powers[lane];
        }
        result
    }
}

/// Lean's `conjugate D`: lane 0 kept, lane `l > 0` the negated lane `D − l`.
pub(crate) fn conjugate(element: &[E; D]) -> [E; D] {
    core::array::from_fn(|lane| if lane == 0 { element[0] } else { -element[D - lane] })
}

/// Lean's `mul D`, the product of `E[X]/(X^64 + 1)`: lane `l` is `Σ_{i + j = l} a_i b_j −
/// Σ_{i + j = l + 64} a_i b_j`. Ours: the lane cube's `Eval_K` is a product (`claim::named`).
#[cfg(feature = "prover")]
pub(crate) fn multiply(a: &[E; D], b: &[E; D]) -> [E; D] {
    let mut out = [E::ZERO; D];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            if i + j < D {
                out[i + j] += x * y;
            } else {
                out[i + j - D] -= x * y;
            }
        }
    }
    out
}

pub(crate) fn dot(left: &[E], right: &[E]) -> E {
    left.iter().zip(right).fold(E::ZERO, |sum, (&left, &right)| sum + left * right)
}

/// `x⁻¹`, or `None` at 0: `(a + bu)⁻¹ = (a − bu) / (a² − 2b²)`, and the norm `a² − 2b²` is zero only
/// at 0, since 2 is not a square mod q (DR-022).
pub(crate) fn inverse(x: E) -> Option<E> {
    let norm = x.re * x.re - (x.im * x.im + x.im * x.im);
    (norm != Fq::ZERO).then(|| {
        let inverse = norm.inv();
        E { re: x.re * inverse, im: -(x.im * inverse) }
    })
}

/// `x / 2`.
#[cfg(feature = "prover")]
pub(crate) fn halve(x: E) -> E {
    const HALF: Fq = Fq::from_canonical(pgl_arith::Q.div_ceil(2)).expect("(q + 1) / 2 is canonical");
    x.scale(HALF)
}
