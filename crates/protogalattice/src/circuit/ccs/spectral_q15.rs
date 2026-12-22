//! In-circuit 864-row Q15 spectral-norm verifier CCS gadget (`Implementation/Circuits/Gadgets/SpectralQ15.lean`).
//!
//! Built over Nightstream's exact degree-7 row format `a * b - c + s^7 = 0` (`super::row`):
//! for each of the 32 upper half-plane odd 128th roots `k`:
//! - row `27 * k`: `Re_k^2 - u_k = 0`
//! - row `27 * k + 1`: `Im_k^2 - (B_q15 - u_k - sum_{i < 25} 3^i d_{k,i}) = 0`
//! - rows `27 * k + 2 + i` (`i < 25`): `(d_{k,i} - 1)^7 - (d_{k,i} - 1) = 0` (ternary check `{0, 1, 2}`)

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::spectral::{
    COS_Q15, Q15_MAX_SLACK_BOUND, Q15_SLACK_DIGITS, Q15_SPECTRAL_ROWS, SPECTRAL_ROOTS,
    eval32_q15, q15_slack_digits, q15_threshold_sq, sin_q15, spectral_phase,
};
use pgl_arith::{Challenge, D, Fq};

#[cfg(test)]
use super::combine;
use super::{Ccs, Cell, row};

/// Column layout for a standalone `spectral32` CCS gadget.
/// Column `0` is constant `1`, columns `1..=64` hold `c_0..c_63`, and each root `k` uses
/// 26 auxiliary columns (`u_k` followed by 25 ternary slack digits `d_{k,0}..d_{k,24}`).
pub(crate) const COEFF_START: usize = 1;
pub(crate) const AUX_START: usize = COEFF_START + D;
pub(crate) const AUX_PER_ROOT: usize = 1 + Q15_SLACK_DIGITS;
pub(crate) const TOTAL_USED_COLS: usize = AUX_START + SPECTRAL_ROOTS * AUX_PER_ROOT;

#[inline]
pub(crate) const fn u_col(root: usize) -> usize {
    AUX_START + root * AUX_PER_ROOT
}

#[inline]
pub(crate) const fn slack_digit_col(root: usize, digit: usize) -> usize {
    u_col(root) + 1 + digit
}

/// Build the 864-row degree-7 CCS (`1024 x 1024` padded) for `spectral32Rows` at threshold `t`.
pub(crate) fn spectral32_ccs(threshold_t: u64) -> Ccs {
    let bound = q15_threshold_sq(threshold_t);
    assert!(bound < Q15_MAX_SLACK_BOUND, "threshold bound exceeds 25 ternary digits");
    let bound_fq = Fq::from_canonical(bound).expect("bound < 3^25 < q");
    let mut mats: [Vec<Cell>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    let mut pow3 = [Fq::ONE; Q15_SLACK_DIGITS];
    let three = Fq::from_canonical(3).expect("3 < q");
    for i in 1..Q15_SLACK_DIGITS {
        pow3[i] = pow3[i - 1] * three;
    }

    for k in 0..SPECTRAL_ROOTS {
        let r_re = (k * (2 + Q15_SLACK_DIGITS)) as u32;
        let r_im = r_re + 1;
        let uk = u_col(k) as u32;

        // Row 27*k: Re_k * Re_k - u_k = 0
        for j in 0..D {
            let coeff = COS_Q15[spectral_phase(k, j)];
            if coeff != 0 {
                let v = Fq::from_i64(coeff);
                let col = (COEFF_START + j) as u32;
                mats[row::A as usize].push(Cell { row: r_re, col, val: v });
                mats[row::B as usize].push(Cell { row: r_re, col, val: v });
            }
        }
        mats[row::C as usize].push(Cell { row: r_re, col: uk, val: Fq::ONE });

        // Row 27*k + 1: Im_k * Im_k - (B - u_k - sum 3^i d_{k,i}) = 0
        for j in 0..D {
            let coeff = sin_q15(spectral_phase(k, j));
            if coeff != 0 {
                let v = Fq::from_i64(coeff);
                let col = (COEFF_START + j) as u32;
                mats[row::A as usize].push(Cell { row: r_im, col, val: v });
                mats[row::B as usize].push(Cell { row: r_im, col, val: v });
            }
        }
        mats[row::C as usize].push(Cell { row: r_im, col: 0, val: bound_fq });
        mats[row::C as usize].push(Cell { row: r_im, col: uk, val: -Fq::ONE });
        for (i, &p3) in pow3.iter().enumerate() {
            mats[row::C as usize].push(Cell {
                row: r_im,
                col: slack_digit_col(k, i) as u32,
                val: -p3,
            });
        }

        // Rows 27*k + 2 + i: (d_{k,i} - 1)^7 - (d_{k,i} - 1) = 0
        for i in 0..Q15_SLACK_DIGITS {
            let r_d = r_re + 2 + i as u32;
            let dcol = slack_digit_col(k, i) as u32;
            mats[row::C as usize].push(Cell { row: r_d, col: dcol, val: Fq::ONE });
            mats[row::C as usize].push(Cell { row: r_d, col: 0, val: -Fq::ONE });
            mats[row::S as usize].push(Cell { row: r_d, col: dcol, val: Fq::ONE });
            mats[row::S as usize].push(Cell { row: r_d, col: 0, val: -Fq::ONE });
        }
    }

    let size = Q15_SPECTRAL_ROWS.max(TOTAL_USED_COLS).next_power_of_two();
    Ccs::new(size, size, mats.to_vec(), row::terms(), 0).expect("valid spectral32 CCS")
}

/// Construct the honest assignment vector for `spectral32_ccs(threshold_t)` (`SpectralQ15.spectralAuxFill`),
/// returning `None` if `challenge` fails the Q15 check at `threshold_t`.
pub(crate) fn spectral32_assignment(challenge: &Challenge, threshold_t: u64) -> Option<Vec<Fq>> {
    let bound = q15_threshold_sq(threshold_t);
    let coeffs = challenge.centred_coeffs();
    let (re, _im, sq) = eval32_q15(&coeffs);
    let size = Q15_SPECTRAL_ROWS.max(TOTAL_USED_COLS).next_power_of_two();
    let mut z = vec![Fq::ZERO; size];
    z[0] = Fq::ONE;
    for (j, &c) in coeffs.iter().enumerate() {
        z[COEFF_START + j] = Fq::from_i64(i64::from(c));
    }
    for k in 0..SPECTRAL_ROOTS {
        let digits = q15_slack_digits(sq[k], bound)?;
        let re_fq = Fq::from_i64(re[k]);
        z[u_col(k)] = re_fq * re_fq;
        for (i, &d) in digits.iter().enumerate() {
            z[slack_digit_col(k, i)] = Fq::from_canonical(u64::from(d)).expect("digit < 3");
        }
    }
    Some(z)
}

/// Evaluate all 864 rows of `ccs` on assignment `z` and return the sorted list of failing row indices.
#[cfg(test)]
pub(crate) fn failing_spectral_rows(ccs: &Ccs, z: &[Fq]) -> Vec<usize> {
    let n_rows = 1usize << ccs.summary().log_rows();
    let mut evals: Vec<Vec<Fq>> = ccs
        .matrices()
        .iter()
        .map(|cells| {
            let mut v = vec![Fq::ZERO; n_rows];
            for cell in cells {
                v[cell.row as usize] += cell.val * z[cell.col as usize];
            }
            v
        })
        .collect();
    let terms = ccs.summary().terms();
    let mut failing = Vec::new();
    let mut y = [Fq::ZERO; 4];
    for r in 0..Q15_SPECTRAL_ROWS {
        for (m, col) in evals.iter_mut().enumerate() {
            y[m] = col[r];
        }
        if combine(terms, &y) != Fq::ZERO {
            failing.push(r);
        }
    }
    failing
}
