//! Toom-8 for long ring dot products. Each degree-31 CRT residue is written in eight
//! four-coefficient blocks at powers of X⁴. The product has fifteen blocks before overlap.
//! Evaluate at fifteen public points, accumulate the short convolutions, and interpolate once
//! per sum. This takes 480 word products per pair across the two CRT residues.

use super::{Fq, H, Q, Rq, add_piece, mul_mod, pow_mod};

const BLOCK: usize = 4;
const POINTS: [(i64, i64); 15] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (2, 1),
    (-2, 1),
    (3, 1),
    (-3, 1),
    (4, 1),
    (-4, 1),
    (1, 2),
    (1, -2),
    (1, 3),
    (1, -3),
    (1, 4),
];
const N: usize = POINTS.len();
const SLOTS: usize = 2 * BLOCK - 1;

/// The values of an operand's eight-block polynomial at the interpolation points.
#[derive(Clone, Copy)]
pub struct Toom8Pieces([[[u64; BLOCK]; N]; 2]);

impl Toom8Pieces {
    pub const ZERO: Self = Self([[[0; BLOCK]; N]; 2]);

    pub fn prepare(&mut self, a: &Rq) {
        for (half, samples) in a.crt_halves().iter().zip(&mut self.0) {
            for k in 0..BLOCK {
                let x: [u128; 8] = core::array::from_fn(|j| half[j * BLOCK + k].get() as u128);
                let mut rev = x;
                rev.reverse();
                let [p1, m1] = pair::<1>(&x);
                let [p2, m2] = pair::<2>(&x);
                let [p3, m3] = pair::<3>(&x);
                let [p4, m4] = pair::<4>(&x);
                let [r2, s2] = pair::<2>(&rev);
                let [r3, s3] = pair::<3>(&rev);
                let [r4, _] = pair::<4>(&rev);
                let values = [
                    x[0] as u64,
                    x[7] as u64,
                    p1,
                    m1,
                    p2,
                    m2,
                    p3,
                    m3,
                    p4,
                    m4,
                    r2,
                    s2,
                    r3,
                    s3,
                    r4,
                ];
                for (sample, value) in samples.iter_mut().zip(values) {
                    sample[k] = value;
                }
            }
        }
    }
}

/// A word congruent to a value below 2^119. Its high word times 59 fits below 2^61,
/// so one carry's 59 fits even when the low word wraps.
#[inline(always)]
fn residue_word(value: u128) -> u64 {
    let high = (value >> 64) as u64 * 59;
    let (sum, carry) = (value as u64).overflowing_add(high);
    sum.wrapping_add(59 * u64::from(carry))
}

/// Evaluation at ±P. Reversing the words evaluates the homogeneous form at (1, ±P).
/// The multiple of q covers the largest odd part, and both sums fit in 80 bits for P ≤ 4.
#[inline(always)]
fn pair<const P: u128>(x: &[u128; 8]) -> [u64; 2] {
    let p2 = P * P;
    let even = x[0] + p2 * (x[2] + p2 * (x[4] + p2 * x[6]));
    let odd = P * (x[1] + p2 * (x[3] + p2 * (x[5] + p2 * x[7])));
    let bias = Q as u128 * P * (1 + p2 + p2 * p2 + p2 * p2 * p2);
    [
        residue_word(even + odd),
        residue_word(even + bias - odd),
    ]
}

/// A masked commitment's sum of up to 2⁴⁹ products. Each slot receives at most four
/// word products per pair, so its wrap count stays below 2⁵¹.
#[derive(Clone, Copy, Default)]
pub struct Toom8Products {
    lo: [[[u128; SLOTS]; N]; 2],
    hi: [[[u64; SLOTS]; N]; 2],
}

impl Toom8Products {
    #[inline(always)]
    pub fn add(&mut self, a: &Toom8Pieces, b: &Toom8Pieces) {
        for h in 0..2 {
            for i in 0..N {
                add_piece(
                    &mut self.lo[h][i],
                    &mut self.hi[h][i],
                    &a.0[h][i],
                    &b.0[h][i],
                );
            }
        }
    }

    pub fn value(&self) -> Rq {
        Rq::from_crt_products(|h| {
            let mut poly = [Fq::ZERO; 2 * H - 1];
            for t in 0..SLOTS {
                let samples: [u64; N] = core::array::from_fn(|i| {
                    Fq::reduce_wide(self.lo[h][i][t], self.hi[h][i][t]).get()
                });
                for (j, row) in INTERPOLATE.iter().enumerate() {
                    let (mut lo, mut hi) = (0u128, 0u64);
                    for (&weight, &sample) in row.iter().zip(&samples) {
                        let (sum, carry) = lo.overflowing_add(weight as u128 * sample as u128);
                        lo = sum;
                        hi += carry as u64;
                    }
                    poly[j * BLOCK + t] += Fq::reduce_wide(lo, hi);
                }
            }
            poly
        })
    }
}

const fn residue(v: i64) -> u64 {
    if v < 0 { Q - (-v) as u64 } else { v as u64 }
}

/// Column i is the homogeneous Lagrange polynomial for (uᵢ,vᵢ).
/// Multiply the fourteen linear factors vⱼ U − uⱼ V, then normalize at (uᵢ,vᵢ).
const INTERPOLATE: [[u64; N]; N] = {
    let mut inverse = [[0; N]; N];
    let mut i = 0;
    while i < N {
        let (u, v) = POINTS[i];
        let mut coeff = [0; N];
        coeff[0] = 1;
        let mut denom = 1;
        let mut degree = 0;
        let mut j = 0;
        while j < N {
            if i != j {
                let (a, b) = POINTS[j];
                denom = mul_mod(denom, residue(b * u - a * v));
                degree += 1;
                let mut k = degree;
                while k > 0 {
                    let prev = mul_mod(residue(b), coeff[k - 1]);
                    let cur = mul_mod(residue(-a), coeff[k]);
                    coeff[k] = ((prev as u128 + cur as u128) % Q as u128) as u64;
                    k -= 1;
                }
                coeff[0] = mul_mod(residue(-a), coeff[0]);
            }
            j += 1;
        }
        assert!(denom != 0);
        let normalizer = pow_mod(denom, Q - 2);
        let mut k = 0;
        while k < N {
            inverse[k][i] = mul_mod(coeff[k], normalizer);
            k += 1;
        }
        i += 1;
    }
    inverse
};

#[cfg(test)]
mod tests {
    use super::{Q, residue_word};

    #[test]
    fn prepared_words_cover_the_carry_and_noncanonical_interval() {
        for hi in [0, 1, (1u128 << 16) - 1, (1u128 << 55) - 1] {
            // Last value before the low-word addition carries, the carry, and the top word.
            let edge = u64::MAX - (hi as u64) * 59;
            for lo in [0, Q - 1, Q, u64::MAX, edge, edge.wrapping_add(1)] {
                let v = (hi << 64) + lo as u128;
                assert_eq!(residue_word(v) % Q, (v % Q as u128) as u64);
            }
        }
    }
}
