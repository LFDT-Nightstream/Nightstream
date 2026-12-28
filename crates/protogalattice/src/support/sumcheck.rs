//! # Sum-check over E, both sides (`Foundations/Sumcheck/Computation/SumCheck.lean`, `Foundations/Sumcheck/Computation/SumCheckTab.lean`, and `roundPoly`,
//! `roundClaim` and `compress` from `Implementation/Folding/Merged/Computation/Verifier.lean`)
//!
//! The cube's variable 0 is the low bit (`binEquiv`), so rounds bind low bits first. A round
//! polynomial is a coefficient list over E, constant first, with no trailing-zero stripping, so
//! lengths are structural. Rounds may differ in degree (DR-015's coefficient and position rounds),
//! and the claimed sum need not be 0 (DR-015's starts at `γ² v_acc`).
//!
//! The driver half of a prover round (`ProverRounds`) lives here and not in a backend. A backend
//! returns a round's *evaluations* at `X = 0..=k`, for the `k` the schedule names. The driver
//! declassifies them (they are the message), checks `g(0) + g(1)` against the running claim,
//! interpolates and compresses. Every backend thus shares one interpolation, and a wrong
//! evaluation from a GPU is caught in the round it occurs (SuperNeo's policy: the driver checks
//! each returned round message).

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::E;
#[cfg(feature = "prover")]
use pgl_arith::Ring;

use crate::support::par;

/// `eqVec point`: entry `x` is `∏_j (point_j if bit j of x, else 1 − point_j)` (`cubeGet_eqVec`),
/// `2^n` entries. The product splits at the point's middle variable `k`: entry `x` is entry
/// `x mod 2^k` of the low variables' table times entry `⌊x / 2^k⌋` of the high ones', each table
/// built a variable at a time ([`eq_steps`]).
pub(crate) fn eq_table(point: &[E], threads: usize) -> Vec<E> {
    eq_prefix(point, 1 << point.len(), threads)
}

/// The first `n ≤ 2^{point.len()}` entries of `eq_table(point)`, in the time and memory of `n`: an
/// entry `x < n` is 0 in its bits from `b = ⌈log₂ n⌉` on, so it is entry `x` of the first `b`
/// variables' table times `∏_{j ≥ b} (1 − point_j)`, a factor the high half's table takes. The
/// lane cube's prover reads the tables over the `2^19` positions on the live ones alone. Public.
pub(crate) fn eq_prefix(point: &[E], n: usize, threads: usize) -> Vec<E> {
    debug_assert!(n <= 1 << point.len());
    let b = (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize;
    let (point, rest) = point.split_at(b.min(point.len()));
    let outside = rest.iter().fold(E::ONE, |acc, &p| acc * (E::ONE - p));
    let (low, high) = point.split_at(point.len() / 2);
    let (bits, low) = (low.len(), eq_steps(low));
    let high: Vec<E> = eq_steps(high).into_iter().map(|h| h * outside).collect();
    let mut t = vec![E::ZERO; n];
    let fill = |mut first: usize, mut piece: &mut [E]| {
        while !piece.is_empty() {
            let offset = first & (low.len() - 1);
            let count = piece.len().min(low.len() - offset);
            let (row, rest) = piece.split_at_mut(count);
            scale_row(&low[offset..offset + count], high[first >> bits], row);
            first += count;
            piece = rest;
        }
    };
    let workers = par::threads_for(threads, n, 1 << 12);
    #[cfg(all(feature = "prover", feature = "compress"))]
    if workers > 1 && rayon::current_thread_index().is_some() {
        use rayon::prelude::*;
        let chunk = n.div_ceil(workers);
        t.par_chunks_mut(chunk).enumerate().for_each(|(i, piece)| fill(i * chunk, piece));
        return t;
    }
    par::chunks(workers, &mut t, fill);
    t
}

#[cfg(all(feature = "prover", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
use pgl_arm64::scale as scale_row;

#[cfg(not(all(feature = "prover", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")))]
fn scale_row(input: &[E], factor: E, out: &mut [E]) {
    for (&v, dst) in input.iter().zip(out) {
        *dst = v * factor;
    }
}

/// `eqVec point` a variable at a time, low bit first.
fn eq_steps(point: &[E]) -> Vec<E> {
    let mut t = vec![E::ONE];
    for &p in point {
        let mut next = Vec::with_capacity(2 * t.len());
        next.extend(t.iter().map(|&v| v * (E::ONE - p)));
        next.extend(t.iter().map(|&v| v * p));
        // Variable j lands on bit j of the index (the earlier half has it 0), so entry
        // x = Σ_j x_j 2^j, as `binEquiv` and `fold_table` expect.
        t = next;
    }
    t
}

/// `eqVal (cube i) point`: entry `i` of `eq_table(point)`, without the table.
pub(crate) fn eq_at(point: &[E], i: usize) -> E {
    point.iter().enumerate().fold(E::ONE, |acc, (j, &p)| acc * if (i >> j) & 1 == 1 { p } else { E::ONE - p })
}

/// `eqVal a b = ∏_i (a_i b_i + (1 − a_i)(1 − b_i))`.
pub(crate) fn eq_val(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::ONE, |acc, (&x, &y)| acc * (x * y + (E::ONE - x) * (E::ONE - y)))
}

/// `foldVec r`: entry `j` becomes `(1 − r) v_{2j} + r v_{2j+1}`, in place; returns the new length
/// (half). Generic over [`Ring`], so one bind step serves public `eq`
/// tables and the prover's secret tables (`r` is classified at the call site, which is free).
#[cfg(feature = "prover")]
pub(crate) fn fold_table<T: Ring>(t: &mut [T], r: &T) -> usize {
    let half = t.len() / 2;
    for j in 0..half {
        let (lo, hi) = (t[2 * j].clone(), t[2 * j + 1].clone());
        t[j] = lo.clone() + (hi - lo) * r.clone();
    }
    half
}

/// A polynomial's value at `x`, by Horner.
pub(crate) fn eval(coeffs: &[E], x: E) -> E {
    coeffs.iter().rev().fold(E::ZERO, |acc, &c| acc * x + c)
}

/// `roundPoly`: the full coefficients from a compressed message `(c_0, c_2, …, c_k)` and the
/// round's claim, with `c_1 = claim − 2c_0 − Σ_{j≥2} c_j`, so `g(0) + g(1) = claim` by construction.
pub(crate) fn round_poly(msg: &[E], claim: E) -> Vec<E> {
    let Some((&c0, rest)) = msg.split_first() else { return Vec::new() };
    let tail = rest.iter().fold(E::ZERO, |a, &c| a + c);
    let mut p = Vec::with_capacity(rest.len() + 2);
    p.push(c0);
    p.push(claim - (c0 + c0) - tail);
    p.extend_from_slice(rest);
    p
}

/// `compress k`: drop the linear coefficient, keeping `(c_0, c_2, …, c_k)`.
#[cfg(feature = "prover")]
pub(crate) fn compress(coeffs: &[E]) -> Vec<E> {
    core::iter::once(coeffs[0]).chain(coeffs[2..].iter().copied()).collect()
}

/// The verifier's replay of compressed rounds (`roundClaim`): start at the claimed sum, recover
/// each round's polynomial, and evaluate it at its challenge. Returns `g_last(r_last)`, the value
/// the final check compares. For compressed messages the round-sum checks hold by construction
/// (`roundChecksAt_roundPolys`), so the final check is the only one that can reject.
pub(crate) fn replay(msgs: &[Vec<E>], chals: &[E], sum: E) -> E {
    msgs.iter().zip(chals).fold(sum, |claim, (m, &r)| eval(&round_poly(m, claim), r))
}

#[cfg(feature = "prover")]
pub(crate) use prover_side::ProverRounds;
#[cfg(all(feature = "compress", feature = "prover"))]
pub(crate) use prover_side::Interp;

#[cfg(feature = "prover")]
mod prover_side {
    use super::*;
    use crate::support::backend::{BackendError, Reason, RoundOracle};
    use crate::support::prover::ProveError;
    use alloc::boxed::Box;
    use pgl_arith::Fq;

    /// Evaluations at `0..=k` to coefficients: the inverse Vandermonde matrix over F_q, from public
    /// constants. Built when the degree changes, at `(k + 1)^2` products and `k + 1` inversions.
    /// Negligible next to one round.
    pub(crate) struct Interp {
        k: usize,
        /// Row-major `(k+1) × (k+1)`: `coeff_i = Σ_j inv[i][j] · eval_j`.
        inv: Vec<Fq>,
    }

    impl Interp {
        pub(crate) fn new(k: usize) -> Interp {
            let n = k + 1;
            let mut inv = vec![Fq::ZERO; n * n];
            for j in 0..n {
                // L_j(X) = ∏_{m≠j} (X − m) / ∏_{m≠j} (j − m), expanded low coefficient first.
                let (mut num, mut den) = (vec![Fq::ONE], Fq::ONE);
                for m in (0..n).filter(|&m| m != j) {
                    let node = Fq::reduce(m as u64);
                    let mut next = vec![Fq::ZERO; num.len() + 1];
                    for (i, &c) in num.iter().enumerate() {
                        next[i + 1] += c;
                        next[i] -= c * node;
                    }
                    num = next;
                    den *= Fq::from_i64(j as i64 - m as i64);
                }
                let den = den.inv();
                for (i, &c) in num.iter().enumerate() {
                    inv[i * n + j] = c * den;
                }
            }
            Interp { k, inv }
        }
        pub(crate) fn coeffs(&self, evals: &[E]) -> Vec<E> {
            debug_assert_eq!(evals.len(), self.k + 1);
            self.inv.chunks_exact(self.k + 1).map(|row| row.iter().zip(evals).fold(E::ZERO, |a, (&m, &e)| a + e.scale(m))).collect()
        }
    }

    /// The running state of one prover-side sum-check: the backend's oracle, the interpolation, the
    /// claim, and the last round's coefficients (to move the claim to the next challenge).
    pub(crate) struct ProverRounds<'a> {
        oracle: Box<dyn RoundOracle + 'a>,
        interp: Interp,
        claim: E,
        last: Vec<E>,
    }

    impl<'a> ProverRounds<'a> {
        /// Start a sum-check whose claimed sum is `sum` (DR-015's `γ² v_acc`, public).
        pub(crate) fn new(oracle: Box<dyn RoundOracle + 'a>, sum: E) -> ProverRounds<'a> {
            ProverRounds { oracle, interp: Interp::new(0), claim: sum, last: Vec::new() }
        }

        /// One round of degree `degree`, given the previous round's challenge, if any: bind it, ask
        /// the oracle for this round's evaluations, declassify them (they are the message), check
        /// the round sum, interpolate, and return the compressed message.
        ///
        /// A failed sum in round 0 means a witness does not satisfy its relation (the fresh one the
        /// application or the range, the accumulator's its claim rows); in a later round, that the
        /// backend is wrong. Either way no proof is produced.
        pub(crate) fn round(&mut self, prev: Option<E>, degree: usize) -> Result<Vec<E>, ProveError> {
            self.coefficients(prev, degree).map(|coefficients| compress(&coefficients))
        }

        pub(crate) fn coefficients(&mut self, prev: Option<E>, degree: usize) -> Result<Vec<E>, ProveError> {
            if let Some(r) = prev {
                self.oracle.bind(r);
                self.claim = eval(&self.last, r);
            }
            if self.interp.k != degree {
                self.interp = Interp::new(degree);
            }
            let evals = self.oracle.evals(degree).declassify(Reason::RoundMessage);
            if evals.len() != degree + 1 {
                return Err(ProveError::Backend(BackendError::WrongLength { what: "round evaluations" }));
            }
            if evals[0] + evals[1] != self.claim {
                return Err(ProveError::RoundSum);
            }
            self.last = self.interp.coeffs(&evals);
            Ok(self.last.clone())
        }
    }
}
