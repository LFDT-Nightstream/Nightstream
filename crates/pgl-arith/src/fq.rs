//! # F_q, q = 2^64 − 59 (`Foundations/Ring/Rq/Native.lean`)
//!
//! The canonical word operations implement Lean’s `mulmod`, `addmod` and `submod` in
//! `ProtogaLattice/Foundations/Ring/Rq/Native.lean`.

use core::hint::select_unpredictable;
use core::iter::Sum;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// The modulus, the prime `q = 2^64 − 59 = 18446744073709551557` (DR-022).
pub const Q: u64 = 18_446_744_073_709_551_557;

/// `ε = 2^64 mod q = 59`.
const EPS: u64 = 59;

/// An element of `F_q`, stored as its canonical residue in `[0, q)`.
///
/// Invariant: the word is below `q`. Every constructor reduces or checks, so the invariant holds
/// for every value of the type. That is why `[Fq; 64]` can be a ring element and `&[Fq]` a run of
/// proof words without a second check.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fq(u64);

/// `v − q` if `v ≥ q`, else `v`, for any `v < 2^64` (all such `v` are below `2q`).
#[inline(always)]
fn reduce_once(v: u64) -> u64 {
    let (t, below) = v.overflowing_sub(Q);
    select_unpredictable(below, v, t)
}

/// `addmod`, branchless. It suffices that `b < q` and the integer sum is below `2q`.
#[inline(always)]
fn add_words(a: u64, b: u64) -> u64 {
    // b + ε fits since b < q.  The carry from a + b + ε is exactly a + b ≥ q;
    // on that branch the wrapped result is already a + b − q.
    let (biased, carry) = a.overflowing_add(b.wrapping_add(EPS));
    select_unpredictable(carry, biased, biased.wrapping_sub(EPS))
}

/// `submod`, branchless. Both inputs are canonical.
#[inline(always)]
fn sub_words(a: u64, b: u64) -> u64 {
    let (d, borrow) = a.overflowing_sub(b);
    // On a borrow d = a − b + 2^64, and adding q (mod 2^64) gives a − b + q.
    select_unpredictable(borrow, d.wrapping_sub(EPS), d)
}

/// Multiply a word below `2^57` by `2^64 − q`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn mul_eps_small(x: u64) -> u64 {
    (x << 6).wrapping_sub(x << 2).wrapping_sub(x)
}

/// Reduce `lo + hi · 2^128` for `hi ≤ 2^52`. Since `2^64 ≡ 59`, the first fold adds
/// `59² · hi`, which fits in one word, to the folded limbs of `lo`. The sum is below `61 · 2^64`.
#[inline(always)]
fn fold_wide(lo: u128, hi: u64) -> u64 {
    let lo0 = lo as u64;
    let lo1 = (lo >> 64) as u64;
    let t = u128::from(lo1) * u128::from(EPS) + u128::from(lo0) + u128::from(hi.wrapping_mul(EPS * EPS));
    let top = (t >> 64) as u64;
    #[cfg(target_arch = "aarch64")]
    let add = mul_eps_small(top + 1);
    #[cfg(not(target_arch = "aarch64"))]
    let add = (top + 1).wrapping_mul(EPS);
    let (biased, carry) = (t as u64).overflowing_add(add);
    select_unpredictable(carry, biased, biased.wrapping_sub(EPS))
}

/// Reduces a single 128-bit product modulo `q`.
#[inline(always)]
fn fold_one(lo: u128) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let lo1_128 = u128::from((lo >> 64) as u64);
        let t = (lo1_128 << 6).wrapping_sub((lo1_128 << 2).wrapping_add(lo1_128)) + u128::from(lo as u64);
        let top = (t >> 64) as u64;
        let (biased, ov) = (t as u64).overflowing_add(mul_eps_small(top + 1));
        select_unpredictable(ov, biased, biased.wrapping_sub(EPS))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let lo1 = (lo >> 64) as u64;
        let t = u128::from(lo1) * u128::from(EPS) + u128::from(lo as u64);
        let top = (t >> 64) as u64;
        let (biased, ov) = (t as u64).overflowing_add((top + 1).wrapping_mul(EPS));
        select_unpredictable(ov, biased, biased.wrapping_sub(EPS))
    }
}

/// Reduces two products and an optional canonical addend. Their sum is at most
/// `2(q − 1)^2 + (q − 1) < 2·2^128 − 238·2^64`, so adding 59 to the high word on carry fits.
#[inline(always)]
fn fold_two(lo: u128, carry: bool) -> u64 {
    let lo1 = ((lo >> 64) as u64).wrapping_add(select_unpredictable(carry, EPS, 0));
    #[cfg(target_arch = "aarch64")]
    {
        let lo1_128 = u128::from(lo1);
        let t = (lo1_128 << 6).wrapping_sub((lo1_128 << 2).wrapping_add(lo1_128)) + u128::from(lo as u64);
        let top = (t >> 64) as u64;
        let (biased, ov) = (t as u64).overflowing_add(mul_eps_small(top + 1));
        select_unpredictable(ov, biased, biased.wrapping_sub(EPS))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let t = u128::from(lo1) * u128::from(EPS) + u128::from(lo as u64);
        let top = (t >> 64) as u64;
        let (biased, ov) = (t as u64).overflowing_add((top + 1).wrapping_mul(EPS));
        select_unpredictable(ov, biased, biased.wrapping_sub(EPS))
    }
}

/// `mulmod`, branchless: the 128-bit product, folded (`mulmod_toNat` holds for all u64 inputs).
///
/// On wasm32 the `u128` product lowers to compiler-builtins' `__multi3` (straight-line limb code).
/// Lean's `mulWide` builds the same product from four 32-bit limbs.
#[inline(always)]
fn mul_words(a: u64, b: u64) -> u64 {
    fold_one((a as u128) * (b as u128))
}

impl Fq {
    pub const ZERO: Fq = Fq(0);
    pub const ONE: Fq = Fq(1);

    /// `v` if it is canonical (`decodeCoeff`). Variable time; for public input only.
    pub const fn from_canonical(v: u64) -> Option<Fq> {
        if v < Q { Some(Fq(v)) } else { None }
    }

    /// `v mod q`, branchless. This is what the sponge does to an absorbed word (`Fin.ofNat`), and
    /// it is how small constants are built.
    pub fn reduce(v: u64) -> Fq {
        Fq(reduce_once(v))
    }

    /// `ofInt`: `z mod q`, branchless.
    pub fn from_i64(z: i64) -> Fq {
        // A negative z is 2^64 − |z| as a word; q − |z| is that minus ε.
        let w = z as u64;
        Fq(select_unpredictable(z < 0, w.wrapping_sub(EPS), w))
    }

    /// Reduce an accumulated product with at most `2^52` high-word carries.
    #[inline(always)]
    pub(crate) fn reduce_wide(lo: u128, hi: u64) -> Fq {
        Fq(fold_wide(lo, hi))
    }

    /// Reduce the sum of at most two canonical `F_q` products (`lo + carry · 2^128`).
    #[inline(always)]
    pub(crate) fn reduce_two_products(lo: u128, carry: bool) -> Fq {
        Fq(fold_two(lo, carry))
    }

    /// Reduce the unsigned integer `low + high · 2^128` to its canonical field element.
    #[inline]
    pub fn from_u160(low: u128, high: u32) -> Fq {
        Fq::reduce_wide(low, u64::from(high))
    }

    /// The canonical word.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// `centre`: the representative in `(−q/2, q/2]` (`ZMod.valMinAbs`), branchless.
    pub fn centre(self) -> i64 {
        select_unpredictable(self.0 > (Q - 1) / 2, self.0.wrapping_sub(Q), self.0) as i64
    }

    /// `|centre(self)|`, branchless.
    pub fn abs_centre(self) -> u64 {
        let c = self.centre();
        let m = c >> 63;
        ((c ^ m) - m) as u64
    }

    /// `self^e`. The exponent is public (square-and-multiply branches on its bits).
    pub fn pow(self, e: u64) -> Fq {
        let (mut acc, mut base, mut e) = (Fq::ONE, self, e);
        while e > 0 {
            if e & 1 == 1 {
                acc *= base;
            }
            base *= base;
            e >>= 1;
        }
        acc
    }

    /// The inverse by Fermat, `self^(q−2)`. Only for public constants (the prover's interpolation
    /// nodes). The protocol never divides (DR-007).
    pub fn inv(self) -> Fq {
        self.pow(Q - 2)
    }
}

impl Add for Fq {
    type Output = Fq;
    #[inline(always)]
    fn add(self, rhs: Fq) -> Fq {
        Fq(add_words(self.0, rhs.0))
    }
}
impl Sub for Fq {
    type Output = Fq;
    #[inline(always)]
    fn sub(self, rhs: Fq) -> Fq {
        Fq(sub_words(self.0, rhs.0))
    }
}
impl Mul for Fq {
    type Output = Fq;
    #[inline(always)]
    fn mul(self, rhs: Fq) -> Fq {
        Fq(mul_words(self.0, rhs.0))
    }
}
impl Neg for Fq {
    type Output = Fq;
    #[inline(always)]
    fn neg(self) -> Fq {
        Fq(sub_words(0, self.0))
    }
}
impl AddAssign for Fq {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Fq) {
        *self = *self + rhs;
    }
}
impl SubAssign for Fq {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Fq) {
        *self = *self - rhs;
    }
}
impl MulAssign for Fq {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Fq) {
        *self = *self * rhs;
    }
}
impl Sum for Fq {
    fn sum<I: Iterator<Item = Fq>>(iter: I) -> Fq {
        iter.fold(Fq::ZERO, Add::add)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_reduction_matches_modulo_at_carry_boundaries() {
        let q = u128::from(Q);
        for hi in [0, 1, 2, 7, 63, 1 << 49, 1 << 52] {
            for lo in [0, 1, q - 1, q, q + 1, u128::from(u64::MAX), 1 << 127, u128::MAX - 1, u128::MAX] {
                let expected = (lo % q + u128::from(hi) * 3481) % q;
                assert_eq!(u128::from(Fq::reduce_wide(lo, hi).get()), expected);
            }
        }
    }

    #[test]
    fn fold_one_fold_two_and_select_edge_cases() {
        let q = u128::from(Q);
        for v in [0u64, 1, 58, 59, (Q - 1) / 2, Q.div_ceil(2), Q - 1, Q, Q + 1, u64::MAX - 1, u64::MAX] {
            assert_eq!(Fq::reduce(v).get(), v % Q);
        }
        for z in [i64::MIN, i64::MIN + 1, -59, -1, 0, 1, 59, i64::MAX - 1, i64::MAX] {
            let expected = if z < 0 { Q - z.unsigned_abs() } else { z as u64 };
            assert_eq!(Fq::from_i64(z).get(), expected);
        }
        for lo in [
            0u128,
            1,
            q - 1,
            q,
            q + 1,
            u128::from(u64::MAX),
            (q - 1) * (q - 1),
            1u128 << 127,
            u128::MAX - 59,
            u128::MAX - 1,
            u128::MAX,
        ] {
            let got = fold_one(lo);
            assert!(got < Q);
            assert_eq!(u128::from(got), lo % q);
        }
        let sq = (q - 1) * (q - 1);
        let (sum2, c1) = sq.overflowing_add(sq);
        let (max_two_lo, c2) = sum2.overflowing_add(q - 1);
        assert!(c1 && !c2);
        for (lo, carry) in [
            (0u128, false),
            (q - 1, false),
            (u128::MAX, false),
            (0u128, true),
            (1u128, true),
            (max_two_lo, true),
        ] {
            let got = fold_two(lo, carry);
            assert!(got < Q);
            let expected = (lo % q + if carry { 3481 } else { 0 }) % q;
            assert_eq!(u128::from(got), expected);
        }
    }
}
