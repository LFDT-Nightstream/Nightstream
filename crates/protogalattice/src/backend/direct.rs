use alloc::vec::Vec;
use pgl_arith::{E, Fq};

use super::{RangeProduct, Secret, SecretVec};

pub(crate) const BASE_CHUNK: usize = 2048;
pub(crate) const EXT_CHUNK: usize = BASE_CHUNK / 2;

pub(crate) fn fill_patterned_rows<'a>(
    z: &[Secret<Fq>],
    patterns: impl Iterator<Item = (&'a [u32], &'a [Fq])>,
    out: &mut [Secret<Fq>],
    #[cfg(target_arch = "x86_64")] repeated: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let mut cache = repeated.then(|| zeroize::Zeroizing::new(super::secret::Gathered::default()));
    #[cfg(target_arch = "x86_64")]
    let mut last = &[][..];
    for (dst, (cols, factors)) in out.iter_mut().zip(patterns) {
        if cols.is_empty() {
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(values) = &mut cache && (core::ptr::eq(cols, last) || values.load(cols, z)) {
            last = cols;
            *dst = values.dot(factors);
            continue;
        }
        *dst = Secret::matrix_row(z, cols.iter().copied().zip(factors.iter().copied()));
    }
}

pub(crate) enum LaneMask {
    Full,
    Dense(Vec<E>),
}

impl LaneMask {
    pub(crate) fn eval(&self, z: &[Secret<E>], eq_tail: &[E], pair_base: usize, r3: &mut [Secret<E>], r4: &mut [Secret<E>]) {
        if let Self::Dense(mask) = self {
            return eval_lane_chunk(z, mask, eq_tail, pair_base, r3, r4);
        }
        let weights = &eq_tail[pair_base..pair_base + z.len() / 2];
        #[cfg(target_arch = "x86_64")]
        if z.len().is_multiple_of(256) && r3.len() == 4 && std::is_x86_feature_detected!("avx512ifma") {
            for (values, h) in z.as_chunks::<256>().0.iter().zip(weights.as_chunks::<128>().0) {
                for (out, sum) in r3.iter_mut().zip(Secret::lane_block(values, h)) {
                    *out = *out + sum;
                }
            }
            return;
        }
        let mut sums = [RangeProduct::default(); 4];
        for (&[a, b], &h) in z.as_chunks::<2>().0.iter().zip(weights) {
            let weight = RangeProduct::weight(h);
            let delta = b - a;
            let c = b + delta;
            for (sum, value) in sums.iter_mut().zip([a, b, c, c + delta]) {
                sum.accumulate(value.ternary_range(), weight);
            }
        }
        for (out, sum) in r3.iter_mut().zip(sums) {
            *out = *out + sum.value();
        }
    }
}

pub(crate) fn eval_lane_chunk(
    z: &[Secret<E>],
    mask: &[E],
    eq_tail: &[E],
    pair_base: usize,
    r3: &mut [Secret<E>],
    r4: &mut [Secret<E>],
) {
    let pairs = (z.len() / 2).min(mask.len() / 2);
    let mut r3_acc = [RangeProduct::default(); 4];
    let mut r4_acc = [RangeProduct::default(); 5];
    let r3_len = r3.len();
    let r4_len = r4.len();
    for py in 0..pairs {
        let i = 2 * py;
        let j = i + 1;
        let l0 = mask[i];
        let l1 = mask[j];
        if l0 == E::ZERO && l1 == E::ZERO {
            continue;
        }
        let h = eq_tail[pair_base + py];
        let (mut w, dw) = (z[i], z[j] - z[i]);
        if l0 == l1 {
            let hw = RangeProduct::weight(if l0 == E::ONE { h } else { h * l0 });
            for acc in &mut r3_acc[..r3_len] {
                acc.accumulate(w.ternary_range(), hw);
                w = w + dw;
            }
        } else {
            let mut lv = l0;
            let dl = l1 - l0;
            for acc in &mut r4_acc[..r4_len] {
                acc.accumulate(w.ternary_range(), RangeProduct::weight(h * lv));
                w = w + dw;
                lv += dl;
            }
        }
    }
    for (o, acc) in r3.iter_mut().zip(&r3_acc[..r3_len]) {
        *o = *o + acc.value();
    }
    for (o, acc) in r4.iter_mut().zip(&r4_acc[..r4_len]) {
        *o = *o + acc.value();
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
use pgl_arm64::bind_pairs;

#[cfg(target_arch = "x86_64")]
use pgl_x86::bind_pairs;

#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))))]
fn bind_pairs(input: &[E], challenge: E, out: &mut [E]) {
    for (pair, dst) in input.as_chunks::<2>().0.iter().zip(out) {
        *dst = pair[0].fused_lerp(pair[1], challenge);
    }
}

impl LaneMask {
    pub(crate) fn fold_into(&self, r: E, out: &mut [E]) {
        match self {
            Self::Full => out[..EXT_CHUNK / 2].fill(E::ONE),
            Self::Dense(values) => bind_pairs(values, r, &mut out[..values.len() / 2]),
        }
    }
}

pub(crate) fn bind_left(mut input: SecretVec<E>, r: E, len: usize) -> SecretVec<E> {
    let pairs = input.len() / 2;
    assert!((pairs..=input.len()).contains(&len));
    #[cfg(target_arch = "x86_64")]
    let start = if std::is_x86_feature_detected!("avx512ifma") {
        for i in 0..pairs / 64 {
            let block = input.as_chunks::<128>().0[i];
            Secret::bind_extension_pairs(&block, r, &mut input[i * 64..][..64]);
        }
        pairs / 64 * 64
    } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    for y in start..pairs {
        input[y] = input[2 * y].fused_lerp(input[2 * y + 1], r);
    }
    input.truncate(len);
    input[pairs..].fill(Secret::new(E::ZERO));
    input
}

#[cfg(test)]
#[path = "tests/direct.rs"]
mod tests;
