#![cfg(target_arch = "x86_64")]

use pgl_arith::{E, Fq, Q};
use pgl_x86::{bind_base_pairs, bind_pairs};

#[test]
fn adjacent_pairs_match_scalar_for_carries_and_partial_vectors() {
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
    let mut seed = 1903u64;
    let mut word = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Fq::reduce(seed)
    };
    let mut inputs: Vec<_> = edges
        .iter()
        .flat_map(|&re| edges.iter().map(move |&im| E { re, im }))
        .collect();
    inputs.extend((0..2048).map(|_| E {
        re: word(),
        im: word(),
    }));
    let base: Vec<_> = inputs.iter().flat_map(|x| [x.re, x.im]).collect();
    let mut out = vec![E::ONE; 1026];
    for &challenge in &inputs[..128] {
        for n in [
            0, 1, 4, 15, 16, 17, 18, 19, 31, 63, 64, 65, 127, 128, 401, 512, 1023, 1024,
        ] {
            let a = &inputs[1..][..2 * n];
            let b = &base[1..][..2 * n];
            out[n + 1] = E::ONE;
            bind_pairs(a, challenge, &mut out[1..][..n]);
            for (&[lo, hi], &actual) in a.as_chunks::<2>().0.iter().zip(&out[1..]) {
                assert_eq!(actual, lo + (hi - lo) * challenge);
            }
            assert_eq!(out[0], E::ONE);
            assert_eq!(out[n + 1], E::ONE);
            bind_base_pairs(b, challenge, &mut out[1..][..n]);
            for (&[lo, hi], &actual) in b.as_chunks::<2>().0.iter().zip(&out[1..]) {
                assert_eq!(actual, E::from_base(lo) + challenge.scale(hi - lo));
            }
            assert_eq!(out[0], E::ONE);
            assert_eq!(out[n + 1], E::ONE);
        }
    }
}

#[test]
#[should_panic]
fn reject_odd_extension_input() {
    bind_pairs(&[E::ONE; 33], E::ONE, &mut [E::ZERO; 16]);
}

#[test]
#[should_panic]
fn reject_short_base_output() {
    bind_base_pairs(&[Fq::ONE; 34], E::ONE, &mut [E::ZERO; 16]);
}
