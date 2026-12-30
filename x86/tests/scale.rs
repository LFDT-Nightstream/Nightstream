#![cfg(target_arch = "x86_64")]

use pgl_arith::{E, Fq, Q};
use pgl_x86::scale;

#[test]
fn full_width_factors_match_scalar_with_unaligned_tails() {
    let edges = [
        0,
        1,
        2,
        (1 << 32) - 1,
        1 << 32,
        (1 << 52) - 1,
        1 << 52,
        1 << 63,
        Q - 2,
        Q - 1,
    ]
    .map(Fq::reduce);
    let mut input: Vec<_> = edges
        .iter()
        .flat_map(|&re| edges.iter().map(move |&im| E { re, im }))
        .collect();
    let mut seed = 84u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Fq::reduce(seed)
    };
    input.extend((0..32768).map(|_| E {
        re: next(),
        im: next(),
    }));
    let mut out = vec![E::ONE; input.len()];
    for &factor in &input[..128] {
        for len in [
            0, 1, 4, 15, 16, 17, 18, 19, 32, 63, 64, 65, 127, 401, 2048, 32768,
        ] {
            let source = &input[1..][..len];
            out[len + 1] = E::ONE;
            scale(source, factor, &mut out[1..][..len]);
            assert_eq!(out[0], E::ONE);
            assert_eq!(out[len + 1], E::ONE);
            for (&x, &y) in source.iter().zip(&out[1..]) {
                assert_eq!(y, x * factor);
            }
        }
    }
}

#[test]
#[should_panic]
fn unequal_lengths_are_rejected() {
    scale(&[E::ZERO; 32], E::ONE, &mut [E::ZERO; 31]);
}
