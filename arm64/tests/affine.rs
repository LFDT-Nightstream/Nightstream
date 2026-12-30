#![cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_feature = "neon"
))]

use pgl_arith::{E, Fq, Q};
use pgl_arm64::{bind_pairs, scale};

#[test]
fn matches_rust_at_carries_and_partial_tiles() {
    let mut seed = 0x743a1cebd61df123u64;
    let mut word = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        Fq::reduce(seed)
    };
    let edges =
        [0, 1, 58, 59, Q / 2, Q / 2 + 1, Q - 2, Q - 1].map(|x| Fq::from_canonical(x).unwrap());
    let mut values: Vec<_> = edges
        .into_iter()
        .flat_map(|re| edges.map(|im| E { re, im }))
        .collect();
    values.extend((0..4096).map(|_| E {
        re: word(),
        im: word(),
    }));
    for &r in &values[..97] {
        for n in [0, 1, 2, 3, 15, 16, 17, 63, 512, 1023, 2048] {
            let input = &values[1..1 + 2 * n];
            let mut out = vec![E::ONE; n + 2];
            scale(&input[..n], r, &mut out[1..=n]);
            for (&v, &actual) in input.iter().zip(&out[1..=n]) {
                assert_eq!(actual, v * r);
            }
            bind_pairs(input, r, &mut out[1..=n]);
            for (pair, &actual) in input.as_chunks::<2>().0.iter().zip(&out[1..=n]) {
                assert_eq!(actual, pair[0] + (pair[1] - pair[0]) * r);
            }
            assert_eq!((out[0], out[n + 1]), (E::ONE, E::ONE));
        }
    }
}

#[test]
#[should_panic]
fn scale_requires_equal_lengths() {
    scale(&[E::ONE], E::ONE, &mut []);
}

#[test]
#[should_panic]
fn bind_rejects_a_partial_pair() {
    bind_pairs(&[E::ZERO; 3], E::ZERO, &mut [E::ZERO]);
}

#[test]
#[should_panic]
fn bind_requires_space_for_every_result() {
    bind_pairs(&[E::ZERO; 4], E::ZERO, &mut [E::ZERO]);
}
