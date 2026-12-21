//! # E = F_q[u]/(u^2 − 2) (`Foundations/Field/Fq2/Basic.lean`)
//!
//! Sum-check challenges and tables live here. 2 is not a square mod q, since `q ≡ 5 (mod 8)`
//! (DR-022), so E is a field. No code divides by a value it does not fix (DR-007): the merged
//! step's `ẽ_a` divide by the constants `2` and `2u` (DR-015, section 2), as products with `2⁻¹`
//! and `(2u)⁻¹ = u/4`.

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::Fq;

/// `re + im·u`. Stored as two canonical words, constant coordinate first: the order of the wire
/// format and of the sponge's E samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct E {
    pub re: Fq,
    pub im: Fq,
}

impl E {
    /// Evaluates `self + (other - self) * r`, taking precomputed `r_im2 = r.im + r.im`.
    #[inline(always)]
    pub fn fused_lerp_pre(self, other: E, r: E, r_im2: Fq) -> E {
        let d = other - self;
        let real = u128::from(self.re.get()) + u128::from(d.re.get()) * u128::from(r.re.get());
        let (real, carry_re) = real.overflowing_add(u128::from(d.im.get()) * u128::from(r_im2.get()));
        let imag = u128::from(self.im.get()) + u128::from(d.re.get()) * u128::from(r.im.get());
        let (imag, carry_im) = imag.overflowing_add(u128::from(d.im.get()) * u128::from(r.re.get()));
        E { re: Fq::reduce_two_products(real, carry_re), im: Fq::reduce_two_products(imag, carry_im) }
    }

    /// Evaluates `self + (other - self) * r`.
    #[inline(always)]
    pub fn fused_lerp(self, other: E, r: E) -> E {
        self.fused_lerp_pre(other, r, r.im + r.im)
    }

    /// Evaluates `self * rhs`, taking precomputed `rhs_im2 = rhs.im + rhs.im`.
    #[inline(always)]
    pub fn mul_pre(self, rhs: E, rhs_im2: Fq) -> E {
        let product = |a: Fq, b: Fq| u128::from(a.get()) * u128::from(b.get());
        let (real, real_carry) = product(self.re, rhs.re).overflowing_add(product(self.im, rhs_im2));
        let (imaginary, imaginary_carry) = product(self.re, rhs.im).overflowing_add(product(self.im, rhs.re));
        E {
            re: Fq::reduce_two_products(real, real_carry),
            im: Fq::reduce_two_products(imaginary, imaginary_carry),
        }
    }

    /// Evaluates `E::from_base(low) + (E::from_base(high) - E::from_base(low)) * r`.
    #[inline(always)]
    pub fn fused_lerp_base(low: Fq, high: Fq, r: E) -> E {
        let d = high - low;
        let real = u128::from(low.get()) + u128::from(d.get()) * u128::from(r.re.get());
        let imag = u128::from(d.get()) * u128::from(r.im.get());
        E { re: Fq::reduce_two_products(real, false), im: Fq::reduce_two_products(imag, false) }
    }

    pub const ZERO: E = E { re: Fq::ZERO, im: Fq::ZERO };
    pub const ONE: E = E { re: Fq::ONE, im: Fq::ZERO };

    /// `ofBase`: the base-field element `x` as `x + 0·u`.
    pub const fn from_base(x: Fq) -> E {
        E { re: x, im: Fq::ZERO }
    }

    /// The coordinate of `u^a`, `a ∈ {0, 1}` (`coord_a`). Panics on any other `a`, which is an index
    /// bug, never a data-dependent condition.
    pub fn coord(self, a: usize) -> Fq {
        [self.re, self.im][a]
    }

    /// `self · x` for a base-field `x`: two multiplications.
    #[inline(always)]
    pub fn scale(self, x: Fq) -> E {
        E { re: self.re * x, im: self.im * x }
    }

    /// Sum of extension-field weights times base-field words, reduced once per coordinate.
    #[inline]
    pub fn weighted_words<const N: usize>(weights: &[E; N], word: impl Fn(usize) -> u64) -> E {
        const { assert!((N as u64) <= 1 << 52) }
        let (mut re, mut im) = (0u128, 0u128);
        let (mut re_wraps, mut im_wraps) = (0u64, 0u64);
        for (i, weight) in weights.iter().enumerate() {
            let x = u128::from(word(i));
            let (r, rc) = re.overflowing_add(x * u128::from(weight.re.get()));
            let (s, ic) = im.overflowing_add(x * u128::from(weight.im.get()));
            re = r;
            im = s;
            re_wraps += u64::from(rc);
            im_wraps += u64::from(ic);
        }
        E { re: Fq::reduce_wide(re, re_wraps), im: Fq::reduce_wide(im, im_wraps) }
    }

    /// The conjugate `re − im·u`, the field automorphism that fixes `F_q` (`Fq2.conj`).
    pub fn conj(self) -> E {
        E { re: self.re, im: -self.im }
    }

    /// `(a + bu)² = (a² + 2b²) + (2ab)u`, three base-field products.
    #[inline(always)]
    pub fn square(self) -> E {
        let double_im = self.im + self.im;
        let (real, real_carry) = (u128::from(self.re.get()) * u128::from(self.re.get()))
            .overflowing_add(u128::from(self.im.get()) * u128::from(double_im.get()));
        E { re: Fq::reduce_two_products(real, real_carry), im: self.re * double_im }
    }
}

impl Add for E {
    type Output = E;
    #[inline(always)]
    fn add(self, rhs: E) -> E {
        E { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}
impl Sub for E {
    type Output = E;
    #[inline(always)]
    fn sub(self, rhs: E) -> E {
        E { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}
impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E { re: -self.re, im: -self.im }
    }
}
impl Mul for E {
    type Output = E;
    /// `(a + bu)(c + du) = (ac + 2bd) + (ad + bc)u`.
    #[expect(clippy::suspicious_arithmetic_impl, reason = "u² = 2 doubles the imaginary-coordinate product")]
    #[inline(always)]
    fn mul(self, rhs: E) -> E {
        let product = |a: Fq, b: Fq| u128::from(a.get()) * u128::from(b.get());
        let double_im = rhs.im + rhs.im;
        let (real, real_carry) = product(self.re, rhs.re).overflowing_add(product(self.im, double_im));
        let (imaginary, imaginary_carry) = product(self.re, rhs.im).overflowing_add(product(self.im, rhs.re));
        E {
            re: Fq::reduce_two_products(real, real_carry),
            im: Fq::reduce_two_products(imaginary, imaginary_carry),
        }
    }
}
impl AddAssign for E {
    fn add_assign(&mut self, rhs: E) {
        *self = *self + rhs;
    }
}
impl SubAssign for E {
    fn sub_assign(&mut self, rhs: E) {
        *self = *self - rhs;
    }
}
impl MulAssign for E {
    fn mul_assign(&mut self, rhs: E) {
        *self = *self * rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Q;

    #[test]
    fn products_match_reference_at_carries() {
        let q = u128::from(Q);
        let coords = [0, 1, 2, 58, 59, Q / 2, Q / 2 + 1, Q - 2, Q - 1, 0x1234_5678_9abc_def0 % Q, 0xfedc_ba98_7654_3210 % Q];
        for &a in &coords {
            for &b in &coords {
                let x = E { re: Fq::reduce(a), im: Fq::reduce(b) };
                for &c in &[0, 1, 59, Q / 2 + 1, Q - 1] {
                    for &d in &[0, 1, 59, Q / 2 + 1, Q - 1] {
                        let y = E { re: Fq::reduce(c), im: Fq::reduce(d) };
                        let expected_re = ((u128::from(a) * u128::from(c)) % q + (2 * ((u128::from(b) * u128::from(d)) % q)) % q) % q;
                        let expected_im = ((u128::from(a) * u128::from(d)) % q + (u128::from(b) * u128::from(c)) % q) % q;
                        let expected = E { re: Fq::reduce(expected_re as u64), im: Fq::reduce(expected_im as u64) };
                        assert_eq!(x * y, expected);
                        assert_eq!(x.mul_pre(y, y.im + y.im), expected);
                        assert_eq!(x.fused_lerp(y, y), x + (y - x) * y);
                        assert_eq!(x.square(), x * x);
                        assert_eq!(x.fused_lerp_pre(y, y, y.im + y.im), x + (y - x) * y);
                        assert_eq!(E::fused_lerp_base(x.re, x.im, y), E::from_base(x.re) + y.scale(x.im - x.re));
                    }
                }
            }
        }
    }
}
