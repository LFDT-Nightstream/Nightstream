//! # The one trait the generic algorithms need
//!
//! The sum-check table fold, the Ajtai commitment, the claims at a point and the Poseidon2
//! permutation are written once over `Ring`. They run over `Fq`, `E`, `Rq` and over the prover's
//! `protogalattice::Secret<_>` of each (that crate implements `Ring` for its own wrapper, which the
//! orphan rules allow). So public and secret data share every algorithm.
//!
//! The trait is minimal: the protocol never divides by a value it does not fix (DR-007), so there
//! is no inverse. The operators take values.

use core::ops::{Add, Mul, Neg, Sub};

use crate::{E, Fq, Rq};

/// A commutative ring that `F_q` embeds in.
pub trait Ring:
    Clone + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// The additive identity.
    fn zero() -> Self;
    /// The multiplicative identity.
    fn one() -> Self;
    /// The image of a public field element (a constant ring element, a constant polynomial).
    fn from_fq(c: Fq) -> Self;
    /// `k · self` for a public integer `k`, reduced mod q (a digit base, a cell's value). For
    /// `R_q` this is 64 field products, not a ring product.
    fn times(&self, k: u64) -> Self;
}

/// `x^e` for a public exponent, by square-and-multiply. Every exponent in v1 is public
/// (`u^(d−1)`, `δ^(2^l)`, `α_F^(i+1)`, Poseidon2's `x^7`), so branching on its bits is fine.
pub fn pow<R: Ring>(x: &R, e: u64) -> R {
    let (mut acc, mut base, mut e) = (R::one(), x.clone(), e);
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base.clone();
        }
        e >>= 1;
        if e > 0 {
            base = base.clone() * base;
        }
    }
    acc
}

impl Ring for Fq {
    fn zero() -> Fq {
        Fq::ZERO
    }
    fn one() -> Fq {
        Fq::ONE
    }
    fn from_fq(c: Fq) -> Fq {
        c
    }
    fn times(&self, k: u64) -> Fq {
        *self * Fq::reduce(k)
    }
}

impl Ring for E {
    fn zero() -> E {
        E::ZERO
    }
    fn one() -> E {
        E::ONE
    }
    fn from_fq(c: Fq) -> E {
        E::from_base(c)
    }
    fn times(&self, k: u64) -> E {
        self.scale(Fq::reduce(k))
    }
}

impl Ring for Rq {
    fn zero() -> Rq {
        Rq::ZERO
    }
    fn one() -> Rq {
        Rq::ONE
    }
    fn from_fq(c: Fq) -> Rq {
        Rq::constant(c)
    }
    fn times(&self, k: u64) -> Rq {
        self.scale(Fq::reduce(k))
    }
}
