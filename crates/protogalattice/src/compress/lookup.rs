//! # The lookup that bounds a run's witness by `[−bound, bound]` (`Proofs/Compression/Lib/LogUp.lean`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/lookup.rs` (Apache-2.0; see
//! `NOTICE`). Only the names of our types and the error differ, and the batch inverse is written
//! out here.
//!
//! A cell's code is its index in the table: `value + bound` for the values `−bound..=bound`, and
//! [`OUTSIDE`] for any other. Lean's `tableValue bound v` is `v − bound`.

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Q};

use super::CompressError;
use super::layout::LOOKUPS;

pub(crate) const OUTSIDE: u16 = u16::MAX;

pub(crate) fn code(value: Fq, bound: u64) -> u16 {
    let value = value.get();
    if value <= bound {
        (value + bound) as u16
    } else if value >= Q - bound {
        (value - (Q - bound)) as u16
    } else {
        OUTSIDE
    }
}

/// `1 / (τ_k − value)` for each lookup challenge `k` and each value of the table.
pub(crate) struct Inverses([Vec<Fq>; LOOKUPS]);

impl Inverses {
    /// A challenge `τ_k` in the table has no inverses, and the argument no proof: Lean's
    /// `Accepts` requires `τ_k ≠ tableValue bound v` for every `v`.
    pub(crate) fn new(bound: u64, taus: &[Fq; LOOKUPS]) -> Result<Self, CompressError> {
        if taus.iter().any(|&tau| code(tau, bound) != OUTSIDE) {
            return Err(CompressError::Challenge);
        }
        Ok(Self(taus.map(|tau| {
            let differences: Vec<Fq> = (0..=2 * bound).map(|index| tau + Fq::reduce(bound) - Fq::reduce(index)).collect();
            batch_inverse(&differences)
        })))
    }

    pub(crate) fn len(&self) -> usize {
        self.0[0].len()
    }

    #[cfg(feature = "prover")]
    pub(crate) fn at(&self, k: usize, code: u16) -> Fq {
        self.0[k].get(usize::from(code)).copied().unwrap_or(Fq::ZERO)
    }

    pub(crate) fn combine(&self, weights: &[E; LOOKUPS]) -> Vec<E> {
        (0..self.len()).map(|index| (0..LOOKUPS).fold(E::ZERO, |sum, k| sum + weights[k].scale(self.0[k][index]))).collect()
    }
}

/// The inverse of each value, none of which is 0, with one inversion (Montgomery's trick).
fn batch_inverse(values: &[Fq]) -> Vec<Fq> {
    let mut prefixes = Vec::with_capacity(values.len());
    let mut product = Fq::ONE;
    for &value in values {
        prefixes.push(product);
        product *= value;
    }
    let mut inverse = product.inv();
    let mut inverses = alloc::vec![Fq::ZERO; values.len()];
    for (index, &value) in values.iter().enumerate().rev() {
        inverses[index] = inverse * prefixes[index];
        inverse *= value;
    }
    inverses
}
