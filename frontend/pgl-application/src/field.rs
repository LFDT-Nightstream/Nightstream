//! The Plonky3 field vocabulary that the ported code calls on `F_q`.
//!
//! SuperNeo-deprecated's `neo_math::Fq` implemented Plonky3's `PrimeCharacteristicRing`,
//! `PrimeField64` and `Field` (`crates/neo-math/src/field.rs` at commit `730c07e9`). This trait
//! gives `pgl_arith::Fq`, the same field `q = 2^64 − 59`, the methods of those traits that the
//! ported code and its callers use, with the same results.

use pgl_arith::{Fq, Q};

/// Plonky3's names for the constants, conversions and inverses of `F_q`.
pub trait FieldOps: Sized {
    /// `q − 1`.
    const NEG_ONE: Self;
    const TWO: Self;
    /// The modulus `q`.
    const ORDER_U64: u64;

    /// `value mod q`.
    fn new(value: u64) -> Self;
    /// `value mod q`.
    fn from_u64(value: u64) -> Self;
    fn from_u32(value: u32) -> Self;
    fn from_u8(value: u8) -> Self;
    /// `value mod q`.
    fn from_usize(value: usize) -> Self;
    /// `value mod q`, negative values to `q − |value|`.
    fn from_i32(value: i32) -> Self;
    /// `0` or `1`.
    fn from_bool(value: bool) -> Self;
    /// The canonical representative, below `q`.
    fn as_canonical_u64(&self) -> u64;
    fn exp_u64(&self, exponent: u64) -> Self;
    /// The inverse, or `None` for zero.
    fn try_inverse(&self) -> Option<Self>;
    /// The inverse. Panics on zero.
    fn inverse(&self) -> Self;
}

impl FieldOps for Fq {
    const NEG_ONE: Self = match Fq::from_canonical(Q - 1) {
        Some(value) => value,
        None => unreachable!(),
    };
    const TWO: Self = match Fq::from_canonical(2) {
        Some(value) => value,
        None => unreachable!(),
    };
    const ORDER_U64: u64 = Q;

    fn new(value: u64) -> Self {
        Fq::reduce(value)
    }

    fn from_u64(value: u64) -> Self {
        Fq::reduce(value)
    }

    fn from_u32(value: u32) -> Self {
        Fq::reduce(u64::from(value))
    }

    fn from_u8(value: u8) -> Self {
        Fq::reduce(u64::from(value))
    }

    fn from_usize(value: usize) -> Self {
        Fq::reduce(value as u64)
    }

    fn from_i32(value: i32) -> Self {
        Fq::from_i64(i64::from(value))
    }

    fn from_bool(value: bool) -> Self {
        Fq::reduce(u64::from(value))
    }

    fn as_canonical_u64(&self) -> u64 {
        self.get()
    }

    fn exp_u64(&self, exponent: u64) -> Self {
        self.pow(exponent)
    }

    fn try_inverse(&self) -> Option<Self> {
        (*self != Fq::ZERO).then(|| self.inv())
    }

    fn inverse(&self) -> Self {
        self.try_inverse().expect("Tried to invert zero")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_reduce_modulo_q() {
        assert_eq!(Fq::new(Q).as_canonical_u64(), 0);
        assert_eq!(Fq::from_u64(u64::MAX).as_canonical_u64(), u64::MAX - Q);
        assert_eq!(Fq::from_usize(usize::MAX).as_canonical_u64(), (usize::MAX as u64) % Q);
        assert_eq!(Fq::from_i32(-1), Fq::NEG_ONE);
        assert_eq!(Fq::from_bool(true), Fq::ONE);
        assert_eq!(Fq::TWO, Fq::ONE + Fq::ONE);
    }

    #[test]
    fn inverses_invert_and_zero_has_none() {
        let x = Fq::from_u64(12_345);
        assert_eq!(x * x.inverse(), Fq::ONE);
        assert_eq!(Fq::ZERO.try_inverse(), None);
        assert_eq!(Fq::TWO.exp_u64(64), Fq::from_u64(59));
    }
}
