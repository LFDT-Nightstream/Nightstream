//! # Sum-check over E, both sides (`Foundations/Sumcheck/Computation/SumCheck.lean`, `Foundations/Sumcheck/Computation/SumCheckTab.lean`, and `roundPoly`,
//! `roundClaim` and `compress` from `Implementation/Folding/Merged/Computation/Verifier.lean`)
//!
//! The cube's variable 0 is the low bit (`binEquiv`), so rounds bind low bits first. A round
//! polynomial is a coefficient list over E, constant first, with no trailing-zero stripping, so
//! lengths are structural. Rounds may differ in degree (DR-015's coefficient and position rounds),
//! and the claimed sum need not be 0 (DR-015's starts at `γ² v_acc`).

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::E;
#[cfg(feature = "prover")]
use pgl_arith::Ring;

use crate::support::par;

/// `eqVec point`: entry `x` is `∏_j (point_j if bit j of x, else 1 − point_j)` (`cubeGet_eqVec`),
/// `2^n` entries.
pub(crate) fn eq_table(point: &[E], threads: usize) -> Vec<E> {
    eq_prefix(point, 1 << point.len(), threads)
}

/// The first `n ≤ 2^{point.len()}` entries of `eq_table(point)`, in the time and memory of `n`: an
/// entry `x < n` is 0 in its bits from `b = ⌈log₂ n⌉` on, so it is entry `x` of the first `b`
/// variables' table times `∏_{j ≥ b} (1 − point_j)`, a factor the high half's table takes. The
/// lane cube's prover reads the tables over the `2^19` positions on the live ones alone. Public.
pub(crate) fn eq_prefix(point: &[E], n: usize, threads: usize) -> Vec<E> {
    let mut out = vec![E::ZERO; n];
    fill_eq_prefix(point, &mut out, threads);
    out
}

pub(crate) fn fill_eq_prefix(point: &[E], t: &mut [E], threads: usize) {
    let n = t.len();
    debug_assert!(n <= 1 << point.len());
    let b = (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize;
    let (point, rest) = point.split_at(b.min(point.len()));
    let outside = rest.iter().fold(E::ONE, |acc, &p| acc * (E::ONE - p));
    let (low, high) = point.split_at(point.len() / 2);
    let (bits, low) = (low.len(), eq_steps(low));
    let high: Vec<E> = eq_steps(high).into_iter().map(|h| h * outside).collect();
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
        return;
    }
    par::chunks(workers, t, fill);
}

#[cfg(all(feature = "prover", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
use pgl_arm64::scale as scale_row;
#[cfg(all(feature = "prover", target_arch = "x86_64"))]
use pgl_x86::scale as scale_row;

#[cfg(not(all(feature = "prover", any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")
))))]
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

#[cfg(feature = "compress")]
pub(crate) fn full_round(alpha: E, constant: E, tail: &[E]) -> Vec<E> {
    let intercept = E::ONE - alpha;
    let slope = alpha - intercept;
    let mut full = Vec::with_capacity(tail.len() + 2);
    full.push(intercept * constant);
    let mut previous = constant;
    for &next in tail {
        full.push(slope * previous + intercept * next);
        previous = next;
    }
    full.push(slope * previous);
    full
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
