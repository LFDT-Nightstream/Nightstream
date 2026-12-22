//! Two-dimensional Toom-8 × Toom-4 for long ring dot products. Each degree-31 CRT residue
//! is written as eight four-coefficient blocks at powers of X⁴, evaluated at fifteen pure
//! power-of-2 points, and each four-coefficient block is evaluated at seven pure power-of-2
//! points. This yields 105 pointwise products per half (210 per ring product), with zero
//! multiplications in the Toom forward transform and one interpolation per accumulated sum.

use core::hint::select_unpredictable;

use super::{Fq, H, Q, R, Rq, mul_mod, pow_mod};

const BLOCK: usize = 4;
const POINTS_8: [(i64, i64); 15] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (2, 1),
    (-2, 1),
    (4, 1),
    (-4, 1),
    (8, 1),
    (-8, 1),
    (1, 2),
    (1, -2),
    (1, 4),
    (1, -4),
    (1, 8),
];
const POINTS_4: [(i64, i64); 7] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (2, 1),
    (-2, 1),
    (1, 2),
];
const N8: usize = POINTS_8.len();
const N4: usize = POINTS_4.len();
const SLOTS: usize = N4;
const TOTAL: usize = N8 * N4;
const FLAT: usize = 2 * TOTAL;

/// The 105 evaluation points per CRT half of an operand under Toom-8 × Toom-4.
#[derive(Clone, Copy)]
pub struct Toom8Pieces([u64; FLAT]);

impl Toom8Pieces {
    /// The 210 prepared `u64` words (105 for the `+r` CRT half, 105 for the `-r` CRT half),
    /// matching Lean's `preparePieces`.
    #[inline]
    pub fn raw_words(&self) -> &[u64; FLAT] {
        &self.0
    }
}

impl Toom8Pieces {
    pub const ZERO: Self = Self([0; FLAT]);

    pub fn prepare(&mut self, a: &Rq) {
        let mut h0 = [0u64; H];
        let mut h1 = [0u64; H];
        for i in 0..H {
            let lo = u128::from(a.0[i].get());
            let p = u128::from(R) * u128::from(a.0[i + H].get());
            let t_fold = u128::from((p >> 64) as u64) * 59 + u128::from(p as u64);
            h0[i] = residue_word(lo + t_fold);
            h1[i] = residue_word(lo + 9 * u128::from(Q) - t_fold);
        }
        let (out0, out1) = self.0.split_at_mut(TOTAL);
        prepare_half(&h0, out0.try_into().expect("half length"));
        prepare_half(&h1, out1.try_into().expect("half length"));
    }
}

#[inline(never)]
fn prepare_half(half: &[u64; H], out: &mut [u64; TOTAL]) {
    let cols: [[u64; N8]; BLOCK] = core::array::from_fn(|k| {
        let x: [u64; 8] = core::array::from_fn(|j| half[j * BLOCK + k]);
        let [p1, m1] = pair_shift_0(&x);
        let [p2, m2] = pair_shift::<1>(&x);
        let [p4, m4] = pair_shift::<2>(&x);
        let [p8, m8] = pair_shift::<3>(&x);
        let rev: [u64; 8] = [x[7], x[6], x[5], x[4], x[3], x[2], x[1], x[0]];
        let [r2, s2] = pair_shift::<1>(&rev);
        let [r4, s4] = pair_shift::<2>(&rev);
        let r8 = pos_shift::<3>(&rev);
        [x[0], x[7], p1, m1, p2, m2, p4, m4, p8, m8, r2, s2, r4, s4, r8]
    });
    for i in 0..N8 {
        eval_toom4(
            [cols[0][i], cols[1][i], cols[2][i], cols[3][i]],
            (&mut out[i * N4..(i + 1) * N4]).try_into().expect("toom4 slice"),
        );
    }
}

/// A word congruent to a value below 2^121. Its high word times 59 fits below 2^63,
/// so one carry's 59 fits even when the low word wraps.
#[inline(always)]
fn residue_word(value: u128) -> u64 {
    let high = ((value >> 64) as u64).wrapping_mul(59);
    let (sum, carry) = (value as u64).overflowing_add(high);
    select_unpredictable(carry, sum.wrapping_add(59), sum)
}

#[inline(always)]
fn pair_shift_0(x: &[u64; 8]) -> [u64; 2] {
    let even = (u128::from(x[0]) + u128::from(x[2])) + (u128::from(x[4]) + u128::from(x[6]));
    let odd = (u128::from(x[1]) + u128::from(x[3])) + (u128::from(x[5]) + u128::from(x[7]));
    [residue_word(even + odd), residue_word(even + 5 * u128::from(Q) - odd)]
}

/// Evaluation at ±2^S using pure shifts and adds. Both sums fit in 87 bits for S ≤ 3.
#[inline(always)]
fn pair_shift<const S: u32>(x: &[u64; 8]) -> [u64; 2] {
    let s2 = 2 * S;
    let s4 = 4 * S;
    let even = (u128::from(x[0]) + (u128::from(x[2]) << s2))
        + ((u128::from(x[4]) + (u128::from(x[6]) << s2)) << s4);
    let odd = ((u128::from(x[1]) + (u128::from(x[3]) << s2))
        + ((u128::from(x[5]) + (u128::from(x[7]) << s2)) << s4))
        << S;
    let odd_coeff = (1u128 << S) + (1u128 << (3 * S)) + (1u128 << (5 * S)) + (1u128 << (7 * S));
    let bias = u128::from(Q) * (odd_coeff + 1);
    [residue_word(even + odd), residue_word(even + bias - odd)]
}

#[inline(always)]
fn pos_shift<const S: u32>(x: &[u64; 8]) -> u64 {
    let s2 = 2 * S;
    let s4 = 4 * S;
    let even = (u128::from(x[0]) + (u128::from(x[2]) << s2))
        + ((u128::from(x[4]) + (u128::from(x[6]) << s2)) << s4);
    let odd = ((u128::from(x[1]) + (u128::from(x[3]) << s2))
        + ((u128::from(x[5]) + (u128::from(x[7]) << s2)) << s4))
        << S;
    residue_word(even + odd)
}

#[inline(always)]
fn eval_toom4(c: [u64; BLOCK], out: &mut [u64; N4]) {
    let [c0, c1, c2, c3] = c.map(u128::from);
    out[0] = c[0];
    out[1] = c[3];
    let e1 = c0 + c2;
    let o1 = c1 + c3;
    out[2] = residue_word(e1 + o1);
    out[3] = residue_word(e1 + 3 * u128::from(Q) - o1);
    let e2 = c0 + (c2 << 2);
    let o2 = (c1 + (c3 << 2)) << 1;
    out[4] = residue_word(e2 + o2);
    out[5] = residue_word(e2 + 11 * u128::from(Q) - o2);
    let r2 = ((((c0 << 1) + c1) << 1) + c2) << 1;
    out[6] = residue_word(r2 + c3);
}

#[inline(always)]
fn append(s: &mut (u128, u64), a: u64, b: u64) {
    let (n, c) = s.0.overflowing_add(u128::from(a) * u128::from(b));
    s.0 = n;
    s.1 += u64::from(c);
}

/// A masked commitment's sum of up to 2⁴⁹ products. Each slot receives one
/// word product per pair, so its wrap count stays below 2⁴⁹.
#[derive(Clone, Copy)]
pub struct Toom8Products {
    lo: [u128; FLAT],
    hi: [u64; FLAT],
}

impl Default for Toom8Products {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Toom8Products {
    pub const ZERO: Self = Self { lo: [0; FLAT], hi: [0; FLAT] };

    /// Exact capacity certified by Lean's `toom8MaxProducts = foldWideMaxHi + 1`: up to
    /// `5_299_265_749_413_833` (`> 2^52`) ring products per accumulator without any `u64` wrap.
    pub const MAX_PRODUCTS: u64 = 5_299_265_749_413_833;

    #[inline(always)]
    pub fn add(&mut self, a: &Toom8Pieces, b: &Toom8Pieces) {
        for k in 0..FLAT {
            let (s, carry) = self.lo[k].overflowing_add(u128::from(a.0[k]) * u128::from(b.0[k]));
            self.lo[k] = s;
            self.hi[k] += u64::from(carry);
        }
    }

    #[inline]
    pub fn add_contiguous<const C: usize>(&mut self, key: &[Toom8Pieces; C], words: &[Toom8Pieces; C]) {
        for k in 0..FLAT {
            let mut sum = (0u128, 0u64);
            for col in 0..C {
                append(&mut sum, key[col].0[k], words[col].0[k]);
            }
            let (v, c) = self.lo[k].overflowing_add(sum.0);
            self.lo[k] = v;
            self.hi[k] += sum.1 + u64::from(c);
        }
    }

    #[inline]
    pub fn add_pair_contiguous<const C: usize>(
        &mut self,
        mask: &mut Self,
        key: &[Toom8Pieces; C],
        masked_words: &[Toom8Pieces; C],
        mask_words: &[Toom8Pieces; C],
    ) {
        for k in 0..FLAT {
            let (mut left, mut right) = ((0u128, 0u64), (0u128, 0u64));
            for col in 0..C {
                let weight = key[col].0[k];
                append(&mut left, weight, masked_words[col].0[k]);
                append(&mut right, weight, mask_words[col].0[k]);
            }
            let (v_l, c_l) = self.lo[k].overflowing_add(left.0);
            self.lo[k] = v_l;
            self.hi[k] += left.1 + u64::from(c_l);
            let (v_r, c_r) = mask.lo[k].overflowing_add(right.0);
            mask.lo[k] = v_r;
            mask.hi[k] += right.1 + u64::from(c_r);
        }
    }

    pub fn merge(&mut self, rhs: &Self) {
        for k in 0..FLAT {
            let (lo, carry) = self.lo[k].overflowing_add(rhs.lo[k]);
            self.lo[k] = lo;
            self.hi[k] += rhs.hi[k] + u64::from(carry);
        }
    }

    pub fn value(&self) -> Rq {
        for &hi in &self.hi {
            assert!(hi < Self::MAX_PRODUCTS, "Toom8Products wrap count exceeds toom8MaxProducts");
        }
        Rq::from_crt_products(|h| {
            let base = h * TOTAL;
            let mut blocks = [[0u64; SLOTS]; N8];
            for (i, block) in blocks.iter_mut().enumerate() {
                let pts: [u64; N4] = core::array::from_fn(|p| {
                    Fq::reduce_wide(self.lo[base + i * N4 + p], self.hi[base + i * N4 + p]).get()
                });
                for (t, row) in INTERPOLATE_4.iter().enumerate() {
                    let mut sum = (0u128, 0u64);
                    for (&weight, &sample) in row.iter().zip(&pts) {
                        append(&mut sum, weight, sample);
                    }
                    block[t] = Fq::reduce_wide(sum.0, sum.1).get();
                }
            }
            let mut poly = [Fq::ZERO; 2 * H - 1];
            for t in 0..SLOTS {
                for (j, row) in INTERPOLATE_8.iter().enumerate() {
                    let mut sum = (0u128, 0u64);
                    for (i, &weight) in row.iter().enumerate() {
                        append(&mut sum, weight, blocks[i][t]);
                    }
                    poly[j * BLOCK + t] += Fq::reduce_wide(sum.0, sum.1);
                }
            }
            poly
        })
    }
}

const fn residue(v: i64) -> u64 {
    if v < 0 { Q - (-v) as u64 } else { v as u64 }
}

const fn build_inverse<const M: usize>(points: [(i64, i64); M]) -> [[u64; M]; M] {
    let mut inverse = [[0; M]; M];
    let mut i = 0;
    while i < M {
        let (u, v) = points[i];
        let mut coeff = [0; M];
        coeff[0] = 1;
        let mut denom = 1;
        let mut degree = 0;
        let mut j = 0;
        while j < M {
            if i != j {
                let (a, b) = points[j];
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
        while k < M {
            inverse[k][i] = mul_mod(coeff[k], normalizer);
            k += 1;
        }
        i += 1;
    }
    inverse
}

const INTERPOLATE_8: [[u64; N8]; N8] = build_inverse(POINTS_8);
const INTERPOLATE_4: [[u64; N4]; N4] = build_inverse(POINTS_4);

#[cfg(test)]
mod tests {
    use super::{Q, Rq, Toom8Pieces, Toom8Products, residue_word};
    use crate::{D, Fq};

    #[test]
    fn prepared_words_cover_the_carry_and_noncanonical_interval() {
        for hi in [0, 1, (1u128 << 16) - 1, (1u128 << 55) - 1, (1u128 << 57) - 1] {
            let edge = u64::MAX - (hi as u64) * 59;
            for lo in [0, Q - 1, Q, u64::MAX, edge, edge.wrapping_add(1)] {
                let v = (hi << 64) + lo as u128;
                assert_eq!(residue_word(v) % Q, (v % Q as u128) as u64);
            }
        }
    }

    #[test]
    fn maximal_coefficients_accumulate_without_overflow_up_to_2_to_49() {
        let qm1 = Fq::from_canonical(Q - 1).unwrap();
        let all_max = Rq::from_coeffs([qm1; D]);
        let alternating = Rq::from_coeffs(core::array::from_fn(|i| if i % 2 == 0 { qm1 } else { Fq::ZERO }));
        let high_half = Rq::from_coeffs(core::array::from_fn(|i| if i >= D / 2 { qm1 } else { Fq::ZERO }));
        let low_half = Rq::from_coeffs(core::array::from_fn(|i| if i < D / 2 { qm1 } else { Fq::ZERO }));

        for (a, b) in [
            (all_max, all_max),
            (all_max, alternating),
            (high_half, high_half),
            (low_half, high_half),
        ] {
            let single = a * b;
            let (mut pa, mut pb) = (Toom8Pieces::ZERO, Toom8Pieces::ZERO);
            pa.prepare(&a);
            pb.prepare(&b);

            let mut acc = Toom8Products::ZERO;
            acc.add(&pa, &pb);
            assert_eq!(acc.value(), single);

            for pow in 1..=49u32 {
                let copy = acc;
                acc.merge(&copy);
                if pow <= 4 || pow == 20 || pow == 49 {
                    let scale = Fq::reduce(1u64 << pow);
                    let expected = Rq::from_coeffs(single.coeffs().map(|c| c * scale));
                    assert_eq!(acc.value(), expected, "mismatch at 2^{pow} copies");
                }
            }
        }
    }

    #[test]
    fn contiguous_and_pair_accumulation_match_schoolbook_across_remainders() {
        let qm1 = Fq::from_canonical(Q - 1).unwrap();
        let make_rq = |seed: u64| -> Rq {
            Rq::from_coeffs(core::array::from_fn(|i| {
                let x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add((i as u64).wrapping_mul(Q - 3));
                if (seed + i as u64).is_multiple_of(7) {
                    qm1
                } else {
                    Fq::reduce(x)
                }
            }))
        };

        const MAX_COLS: usize = 33;
        let keys: [Rq; MAX_COLS] = core::array::from_fn(|j| make_rq(j as u64 + 1));
        let ws: [Rq; MAX_COLS] = core::array::from_fn(|j| make_rq(j as u64 + 1001));
        let rs: [Rq; MAX_COLS] = core::array::from_fn(|j| make_rq(j as u64 + 2001));

        for cols in [0usize, 1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 33] {
            let mut exp_w = Rq::ZERO;
            let mut exp_r = Rq::ZERO;
            for j in 0..cols {
                exp_w += keys[j] * ws[j];
                exp_r += keys[j] * rs[j];
            }

            let mut acc_single = Toom8Products::ZERO;
            let mut acc_w = Toom8Products::ZERO;
            let mut acc_r = Toom8Products::ZERO;
            let mut j = 0;
            while j + 4 <= cols {
                let mut pk = [Toom8Pieces::ZERO; 4];
                let mut pw = [Toom8Pieces::ZERO; 4];
                let mut pr = [Toom8Pieces::ZERO; 4];
                for c in 0..4 {
                    pk[c].prepare(&keys[j + c]);
                    pw[c].prepare(&ws[j + c]);
                    pr[c].prepare(&rs[j + c]);
                }
                acc_single.add_contiguous(&pk, &pw);
                acc_w.add_pair_contiguous(&mut acc_r, &pk, &pw, &pr);
                j += 4;
            }
            while j < cols {
                let (mut pk, mut pw, mut pr) = (Toom8Pieces::ZERO, Toom8Pieces::ZERO, Toom8Pieces::ZERO);
                pk.prepare(&keys[j]);
                pw.prepare(&ws[j]);
                pr.prepare(&rs[j]);
                acc_single.add(&pk, &pw);
                acc_w.add_pair_contiguous(&mut acc_r, &[pk], &[pw], &[pr]);
                j += 1;
            }
            assert_eq!(acc_single.value(), exp_w, "add_contiguous cols={cols}");
            assert_eq!(acc_w.value(), exp_w, "add_pair_contiguous masked cols={cols}");
            assert_eq!(acc_r.value(), exp_r, "add_pair_contiguous mask cols={cols}");
        }
    }
}
