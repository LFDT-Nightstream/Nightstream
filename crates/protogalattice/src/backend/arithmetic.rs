use pgl_arith::{E, Fq};

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
pub(crate) use pgl_arm64::scale as scale_row;
#[cfg(target_arch = "x86_64")]
pub(crate) use pgl_x86::scale as scale_row;

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")
)))]
pub(crate) fn scale_row(input: &[E], factor: E, out: &mut [E]) {
    for (&v, dst) in input.iter().zip(out) {
        *dst = v * factor;
    }
}

#[inline]
pub(crate) fn sum_products(terms: impl Iterator<Item = (E, Fq)>) -> [Fq; 2] {
    let mut sums = [0u128; 2];
    let mut carries = [0u32; 2];
    for (weight, factor) in terms {
        for (i, coordinate) in [weight.re, weight.im].into_iter().enumerate() {
            let term = u128::from(coordinate.get()) * u128::from(factor.get());
            let (sum, carry) = sums[i].overflowing_add(term);
            sums[i] = sum;
            carries[i] += u32::from(carry);
        }
    }
    core::array::from_fn(|i| Fq::from_u160(sums[i], carries[i]))
}

#[cfg(all(feature = "compress", target_arch = "x86_64"))]
#[inline]
pub(crate) fn weighted_sum(rows: &[E], factors: &[Fq]) -> [Fq; 2] {
    if factors.len() < 32 {
        return sum_products(rows.iter().copied().zip(factors.iter().copied()));
    }
    let value = pgl_x86::weighted_sum(rows, factors);
    [value.re, value.im]
}

#[cfg(all(feature = "compress", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
pub(crate) use pgl_arm64::bind_and_sum;

#[cfg(all(feature = "compress", not(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))))]
pub(crate) use bind_and_sum_rust as bind_and_sum;

#[cfg(all(feature = "compress", any(test, not(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")))))]
pub(crate) fn bind_and_sum_rust(entries: &mut [[E; 2]], challenge: E) -> [E; 2] {
    use crate::compress::sumcheck::ProductSum;

    let mut acc = [ProductSum::default(); 2];
    for q in 0..entries.len() / 4 {
        let [w00, g00] = entries[4 * q];
        let [w01, g01] = entries[4 * q + 1];
        let [w10, g10] = entries[4 * q + 2];
        let [w11, g11] = entries[4 * q + 3];
        let wl = w00 + (w01 - w00) * challenge;
        let gl = g00 + (g01 - g00) * challenge;
        let wh = w10 + (w11 - w10) * challenge;
        let gh = g10 + (g11 - g10) * challenge;
        entries[2 * q] = [wl, gl];
        entries[2 * q + 1] = [wh, gh];
        acc[0].add(wl, gl);
        acc[1].add(wh - wl, gh - gl);
    }
    acc.map(ProductSum::value)
}

#[cfg(all(test, feature = "compress", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
#[test]
fn arm64_matches_rust_on_in_place_folds_and_both_round_coefficients() {
    use alloc::vec::Vec;
    use pgl_arith::Q;
    let edges = [0, 1, 2, 58, 59, 60, Q / 2, Q / 2 + 1, Q - 60, Q - 2, Q - 1];
    let mut seed = 0xa8d7_f72d_381b_8e43u64;
    let mut field = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        Fq::reduce(seed)
    };
    let mut element = || E { re: field(), im: field() };
    let compare = |mut rows: Vec<[E; 2]>, challenge: E| {
        let mut rust = rows.clone();
        assert_eq!(bind_and_sum(&mut rows, challenge), bind_and_sum_rust(&mut rust, challenge));
        assert_eq!(rows, rust);
    };
    for re in edges {
        for im in edges {
            let challenge = E { re: Fq::reduce(re), im: Fq::reduce(im) };
            let rows = (0..256).map(|i| {
                let value = |j: usize| Fq::reduce(edges[j % edges.len()]);
                [E { re: value(i), im: value(i / 11) }, E { re: value(3 * i), im: value(7 * i) }]
            }).collect();
            compare(rows, challenge);
        }
    }
    let max = E { re: Fq::reduce(Q - 1), im: Fq::reduce(Q - 1) };
    compare(alloc::vec![[max; 2]; 1 << 14], max);
    for n in [0, 4, 8, 12, 28, 1024, 16380, 16384] {
        compare((0..n).map(|_| [element(), element()]).collect(), element());
    }
}
