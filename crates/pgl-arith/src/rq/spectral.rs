//! Fixed-point Q15 spectral norm evaluator (`Implementation/Circuits/Gadgets/SpectralQ15.lean`).
//!
//! Evaluates a public challenge `c ∈ [-2, 2]^64` at the 32 upper half-plane odd 128th roots of
//! unity using exact `Q1.15` trigonometric tables (`cosQ15`, `sinQ15`) and checks
//! `Re_k^2 + Im_k^2 <= (32768 * T - 91)^2` (`q15ThresholdSq`). Public inputs only.

use super::{Challenge, D};

/// Number of upper half-plane odd 128th roots checked (`Fin 32`).
pub const SPECTRAL_ROOTS: usize = 32;

/// Number of base-3 slack digits per root in the Q15 spectral CCS gadget (`3^25 > B_q15(27)`).
pub const Q15_SLACK_DIGITS: usize = 25;

/// Total degree-7 CCS rows of `spectral32Rows`: `32 * (2 + 25) = 864`.
pub const Q15_SPECTRAL_ROWS: usize = SPECTRAL_ROOTS * (2 + Q15_SLACK_DIGITS);

/// `3^25`, the strict upper bound on `q15_threshold_sq` representable in 25 ternary slack digits.
pub const Q15_MAX_SLACK_BOUND: u64 = 847_288_609_443;

/// Exact `round(2^15 * cos(pi * m / 64))` table (`SpectralQ15.cosQ15`).
pub const COS_Q15: [i64; 128] = [
     32768,  32729,  32610,  32413,  32138,  31786,  31357,  30853,
     30274,  29622,  28899,  28106,  27246,  26320,  25330,  24279,
     23170,  22006,  20788,  19520,  18205,  16846,  15447,  14010,
     12540,  11039,   9512,   7962,   6393,   4808,   3212,   1608,
         0,  -1608,  -3212,  -4808,  -6393,  -7962,  -9512, -11039,
    -12540, -14010, -15447, -16846, -18205, -19520, -20788, -22006,
    -23170, -24279, -25330, -26320, -27246, -28106, -28899, -29622,
    -30274, -30853, -31357, -31786, -32138, -32413, -32610, -32729,
    -32768, -32729, -32610, -32413, -32138, -31786, -31357, -30853,
    -30274, -29622, -28899, -28106, -27246, -26320, -25330, -24279,
    -23170, -22006, -20788, -19520, -18205, -16846, -15447, -14010,
    -12540, -11039,  -9512,  -7962,  -6393,  -4808,  -3212,  -1608,
         0,   1608,   3212,   4808,   6393,   7962,   9512,  11039,
     12540,  14010,  15447,  16846,  18205,  19520,  20788,  22006,
     23170,  24279,  25330,  26320,  27246,  28106,  28899,  29622,
     30274,  30853,  31357,  31786,  32138,  32413,  32610,  32729,
];

/// Exact `round(2^15 * sin(pi * m / 64))` (`SpectralQ15.sinQ15`).
#[inline]
pub const fn sin_q15(m: usize) -> i64 {
    COS_Q15[(m + 96) & 127]
}

/// Phase index `((2 * k + 1) * j) mod 128` (`Math.spectral_phase`).
#[inline]
pub const fn spectral_phase(k: usize, j: usize) -> usize {
    ((2 * k + 1) * j) & 127
}

/// Maximum supported operator-norm threshold `T` (`max_{c ∈ [-2, 2]^64} ‖c‖_1 = 128`).
pub const Q15_MAX_T: u64 = 128;

/// Certified integer Q2.30 squared threshold `(32768 * T - 91)^2` (`SpectralQ15.q15ThresholdSq`).
/// Panics if `t == 0` or `t > Q15_MAX_T`.
#[inline]
pub const fn q15_threshold_sq(t: u64) -> u64 {
    assert!(t >= 1 && t <= Q15_MAX_T, "spectral threshold T must be in 1..=128");
    let v = t * (1u64 << 15) - 91;
    v * v
}

/// Exact integer Q1.15 real part at root `k` (`SpectralQ15.eval32ReQ15`).
pub fn eval32_re_q15(coeffs: &[i8; D], k: usize) -> i64 {
    debug_assert!(k < SPECTRAL_ROOTS);
    let mut acc = 0i64;
    for (j, &c) in coeffs.iter().enumerate() {
        acc += i64::from(c) * COS_Q15[spectral_phase(k, j)];
    }
    acc
}

/// Exact integer Q1.15 imaginary part at root `k` (`SpectralQ15.eval32ImQ15`).
pub fn eval32_im_q15(coeffs: &[i8; D], k: usize) -> i64 {
    debug_assert!(k < SPECTRAL_ROOTS);
    let mut acc = 0i64;
    for (j, &c) in coeffs.iter().enumerate() {
        acc += i64::from(c) * sin_q15(spectral_phase(k, j));
    }
    acc
}

/// Exact integer Q2.30 squared spectral magnitude `Re_k^2 + Im_k^2` (`SpectralQ15.eval32SqQ15`).
pub fn eval32_sq_q15(coeffs: &[i8; D], k: usize) -> u64 {
    let re = eval32_re_q15(coeffs, k) as i128;
    let im = eval32_im_q15(coeffs, k) as i128;
    (re * re + im * im) as u64
}

/// Evaluate all 32 upper half-plane roots, returning `(re, im, sq)`.
pub fn eval32_q15(coeffs: &[i8; D]) -> ([i64; SPECTRAL_ROOTS], [i64; SPECTRAL_ROOTS], [u64; SPECTRAL_ROOTS]) {
    let mut re = [0i64; SPECTRAL_ROOTS];
    let mut im = [0i64; SPECTRAL_ROOTS];
    let mut sq = [0u64; SPECTRAL_ROOTS];
    for k in 0..SPECTRAL_ROOTS {
        let r = eval32_re_q15(coeffs, k);
        let i = eval32_im_q15(coeffs, k);
        re[k] = r;
        im[k] = i;
        sq[k] = ((r as i128) * (r as i128) + (i as i128) * (i as i128)) as u64;
    }
    (re, im, sq)
}

/// First root `k` where `eval32_sq_q15(coeffs, k) > bound`, if any.
pub fn first_q15_violation(coeffs: &[i8; D], bound: u64) -> Option<(usize, u64)> {
    for k in 0..SPECTRAL_ROOTS {
        let sq = eval32_sq_q15(coeffs, k);
        if sq > bound {
            return Some((k, sq));
        }
    }
    None
}

/// Whether `challenge` passes the integer Q15 check at threshold `t` (`boxQ15Accept`).
pub fn passes_q15(challenge: &Challenge, t: u64) -> bool {
    first_q15_violation(&challenge.centred_coeffs(), q15_threshold_sq(t)).is_none()
}

/// Base-3 slack digits of `bound - eval_sq` (`SpectralQ15.spectralAuxFill`), or `None` when
/// `eval_sq > bound` or `bound >= 3^25`.
pub fn q15_slack_digits(eval_sq: u64, bound: u64) -> Option<[u8; Q15_SLACK_DIGITS]> {
    if eval_sq > bound || bound >= Q15_MAX_SLACK_BOUND {
        return None;
    }
    let mut rem = bound - eval_sq;
    let mut digits = [0u8; Q15_SLACK_DIGITS];
    for d in &mut digits {
        *d = (rem % 3) as u8;
        rem /= 3;
    }
    debug_assert_eq!(rem, 0);
    Some(digits)
}
