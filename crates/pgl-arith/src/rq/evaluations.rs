//! Optional evaluation form for an Ajtai commitment with a prepared public key.
//! Each CRT half product has degree at most 62, so its 63 values determine the convolution.
//! Interpolation once per sum of columns gives the same negacyclic dot product.

use super::{D, Fq, H, HALF, HALF_OVER_R, Q, R, Rq, fq, mul_mod, pow_mod};

impl Rq {
    /// At each base x, sum coefficients by exponent modulo four. Multiplying x by R,
    /// with R² = −1, applies one of four sign patterns to those same partial sums.
    pub fn evaluations(&self, out: &mut Evaluations) {
        let r = fq(R);
        let t: [Fq; H] = core::array::from_fn(|i| r * self.0[i + H]);
        let halves: [[Fq; H]; 2] = [core::array::from_fn(|i| self.0[i] + t[i]), core::array::from_fn(|i| self.0[i] - t[i])];
        for (h, half) in halves.iter().enumerate() {
            let coeffs = half.map(Fq::get);
            // Specialize the fixed public weights so powers of two compile to shifts.
            macro_rules! groups {
                ($($i:literal),*) => { $(evaluate_group::<$i>(&coeffs, &mut out.0[h]);)* };
            }
            groups!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        }
    }
}

#[inline(always)]
fn evaluate_group<const G: usize>(coeffs: &[u64; H], out: &mut [u64; N]) {
    let powers = &POWERS[G];
    let r = fq(R);
    let mut sums = [0u128; 4];
    for (c, p) in coeffs.as_chunks::<4>().0.iter().zip(powers.as_chunks::<4>().0) {
        for j in 0..4 {
            sums[j] += u128::from(c[j]) * u128::from(p[j]);
        }
    }
    let [s0, s1, s2, s3] = sums.map(|sum| Fq::reduce_wide(sum, 0));
    let (even, opposite) = (s0 + s2, s0 - s2);
    let (odd, quarter) = (s1 + s3, r * (s1 - s3));
    let values = [even + odd, opposite + quarter, even - odd, opposite - quarter];
    let first = 4 * G;
    for (out, value) in out[first..].iter_mut().zip(values) {
        *out = value.get();
    }
}

const N: usize = 2 * H - 1;

const GROUPS: usize = N.div_ceil(4);

// Each pair (k, s) denotes the node x = 2^k and the nonzero scale 2^s.
// Choose s so the eight canonical weights in each residue class sum to at most
// u64::MAX. Thus the dot product with u64 coefficients fits exactly in u128.
// Reversing the weights for degree 31 gives the reciprocal-base group as well.
const BASES: [(i16, i16); GROUPS] = [
    (0, 0), (1, 0), (-1, 31), (2, 0), (-2, 62), (3, 1), (-3, 94), (4, -4),
    (-4, 120), (5, 0), (-5, 155), (6, -11), (-6, 175), (7, 2), (-7, 219), (9, 8),
];

const fn pow2(exponent: i16) -> u64 {
    if exponent >= 0 {
        pow_mod(2, exponent as u64)
    } else {
        pow_mod(Q / 2 + 1, (-exponent) as u64)
    }
}
/// Canonical field weights used to evaluate both halves of a ring element.
pub const POWERS: [[u64; H]; GROUPS] = {
    let mut matrix = [[1; H]; GROUPS];
    let mut j = 0;
    while j < GROUPS {
        let (k, offset) = BASES[j];
        let mut i = 0;
        let mut bounds = [0u128; 4];
        while i < H {
            let weight = pow2(k * i as i16 + offset);
            matrix[j][i] = weight;
            bounds[i % 4] += weight as u128;
            i += 1;
        }
        let mut r = 0;
        while r < 4 {
            assert!(bounds[r] <= u64::MAX as u128);
            r += 1;
        }
        j += 1;
    }
    matrix
};

const fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { Q - (b - a) }
}

const fn node(i: usize) -> u64 {
    let x = pow2(BASES[i / 4].0);
    match i % 4 {
        0 => x,
        1 => mul_mod(x, R),
        2 => Q - x,
        _ => Q - mul_mod(x, R),
    }
}

// Column j is the coefficient vector of the Lagrange basis polynomial at node j:
// P(X) / ((X − node(j)) · P′(node(j))), where P vanishes at all 63 nodes.
static INTERPOLATION: [[u64; N]; N] = {
    let mut p = [0u64; N + 1];
    p[0] = 1;
    let mut i = 0;
    while i < N {
        let mut k = i + 1;
        while k > 0 {
            p[k] = sub_mod(p[k - 1], mul_mod(node(i), p[k]));
            k -= 1;
        }
        p[0] = sub_mod(0, mul_mod(node(i), p[0]));
        i += 1;
    }
    let mut m = [[0; N]; N];
    let mut col = 0;
    while col < N {
        let x = node(col);
        let mut den = 1;
        let mut j = 0;
        while j < N {
            if j != col {
                den = mul_mod(den, sub_mod(x, node(j)));
            }
            j += 1;
        }
        // Two scaled samples multiply to 2^(2s) times the ordinary product at this node.
        assert!(den != 0, "distinct interpolation nodes");
        let inv = pow_mod(mul_mod(den, pow2(2 * BASES[col / 4].1)), Q - 2);
        let mut prev = 0;
        let mut k = N;
        while k > 0 {
            let v = ((p[k] as u128 + mul_mod(x, prev) as u128) % Q as u128) as u64;
            m[k - 1][col] = mul_mod(v, inv);
            prev = v;
            k -= 1;
        }
        col += 1;
    }
    m
};

/// Scaled values of each 32-coefficient CRT half at the 63 points in `node` order.
#[derive(Clone, Copy)]
pub struct Evaluations([[u64; N]; 2]);
impl Evaluations {
    pub fn slots(&self) -> &[u64] { self.0.as_flattened() }
    pub const ZERO: Self = Self([[0; N]; 2]);
}

/// Sums of up to `2^49` pointwise products, the commitment kernel's column limit.
/// Each slot adds one 128-bit product per column, so its carry count fits `Fq::reduce_wide`.
#[derive(Clone, Copy)]
pub struct EvaluationProducts {
    lo: [[u128; N]; 2],
    hi: [[u64; N]; 2],
}
impl Default for EvaluationProducts {
    fn default() -> Self {
        Self::ZERO
    }
}
#[inline(always)]
fn append(s: &mut (u128, u64), a: u64, b: u64) {
    let (n, c) = s.0.overflowing_add(a as u128 * b as u128);
    s.0 = n;
    s.1 += c as u64;
}
impl EvaluationProducts {
    pub const ZERO: Self = Self { lo: [[0; N]; 2], hi: [[0; N]; 2] };
    /// Accumulate one public key element times one operand.
    #[inline(always)]
    pub fn add(&mut self, a: &Evaluations, b: &Evaluations) {
        self.add_columns([a], [b]);
    }

    /// Add a fixed-size batch of columns, writing each point's accumulator once.
    #[inline(always)]
    pub fn add_columns<const C: usize>(&mut self, a: [&Evaluations; C], b: [&Evaluations; C]) {
        for h in 0..2 {
            for k in 0..N {
                let mut chunk = (0, 0);
                for j in 0..C {
                    append(&mut chunk, a[j].0[h][k], b[j].0[h][k]);
                }
                let (value, carry) = self.lo[h][k].overflowing_add(chunk.0);
                self.lo[h][k] = value;
                self.hi[h][k] += chunk.1 + u64::from(carry);
            }
        }
    }
    /// Accumulate both masked products against the same public key columns.
    #[inline(always)]
    pub fn add_pair<const C: usize>(&mut self, mask: &mut Self, key: [&Evaluations; C], masked_words: [&Evaluations; C], mask_words: [&Evaluations; C]) {
        for half in 0..2 {
            for point in 0..N {
                let (mut left, mut right) = ((0, 0), (0, 0));
                for col in 0..C {
                    let weight = key[col].0[half][point];
                    append(&mut left, weight, masked_words[col].0[half][point]);
                    append(&mut right, weight, mask_words[col].0[half][point]);
                }
                for (acc, sum) in [(&mut *self, left), (&mut *mask, right)] {
                    let (value, carry) = acc.lo[half][point].overflowing_add(sum.0);
                    acc.lo[half][point] = value;
                    acc.hi[half][point] += sum.1 + u64::from(carry);
                }
            }
        }
    }
    /// Per row, accumulate the masked-word dot product first and the mask-word dot product
    /// second, both against the same key columns. Each total may cover at most 2^49 columns.
    #[inline]
    pub fn add_batch<const C: usize, const W: usize>(
        mut rows: [(&mut Self, &mut Self); W],
        key: [&Evaluations; C],
        operands: [([&Evaluations; C], [&Evaluations; C]); W],
    ) {
        for half in 0..2 {
            for point in 0..N {
                let mut sums = [[(0u128, 0u64); 2]; W];
                for (col, a) in key.iter().enumerate() {
                    let weight = a.0[half][point];
                    for (sum, (masked, mask)) in sums.iter_mut().zip(&operands) {
                        append(&mut sum[0], weight, masked[col].0[half][point]);
                        append(&mut sum[1], weight, mask[col].0[half][point]);
                    }
                }
                for ((masked, mask), sum) in rows.iter_mut().zip(sums) {
                    for (dst, (lo, hi)) in [&mut **masked, &mut **mask].into_iter().zip(sum) {
                        let (low, carry) = dst.lo[half][point].overflowing_add(lo);
                        dst.lo[half][point] = low;
                        dst.hi[half][point] += hi + u64::from(carry);
                    }
                }
            }
        }
    }

    /// Merge disjoint sets of columns before interpolation. The same bound of 2^49
    /// columns applies to the combined sum, so the carry words still fit.
    pub fn merge(&mut self, rhs: &Self) {
        for half in 0..2 {
            for point in 0..N {
                let (lo, carry) = self.lo[half][point].overflowing_add(rhs.lo[half][point]);
                self.lo[half][point] = lo;
                self.hi[half][point] += rhs.hi[half][point] + u64::from(carry);
            }
        }
    }

    /// Interpolate each half product, reduce modulo the two CRT factors and recombine.
    pub fn value(&self) -> Rq {
        let r = fq(R);
        let half = |h: usize, s: Fq| -> [Fq; H] {
            let slots: [u64; N] = core::array::from_fn(|i| Fq::reduce_wide(self.lo[h][i], self.hi[h][i]).get());
            let coeffs: [Fq; N] = core::array::from_fn(|k| {
                let mut sum = (0, 0);
                for i in 0..N {
                    append(&mut sum, slots[i], INTERPOLATION[k][i]);
                }
                Fq::reduce_wide(sum.0, sum.1)
            });
            core::array::from_fn(|k| if k + H < N { coeffs[k] + s * coeffs[k + H] } else { coeffs[k] })
        };
        let (u, v) = (half(0, r), half(1, -r));
        let mut c = [Fq::ZERO; D];
        for k in 0..H {
            c[k] = (u[k] + v[k]) * HALF;
            c[k + H] = (u[k] - v[k]) * HALF_OVER_R;
        }
        Rq(c)
    }
}

impl EvaluationProducts {
    pub fn from_reduced_slots(words: &[u64]) -> Self {
        assert_eq!(words.len(), 2 * N);
        Self { lo: core::array::from_fn(|i|core::array::from_fn(|j|u128::from(words[i*N+j]))), ..Self::ZERO }
    }
}
