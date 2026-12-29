#![cfg(target_arch = "x86_64")]

use pgl_arith::{E, Fq, Q};
use pgl_x86::lane_sums;

fn reference(values: &[E], weights: &[E]) -> [E; 4] {
    core::array::from_fn(|i| {
        let t = Fq::reduce(i as u64);
        values
            .as_chunks::<2>()
            .0
            .iter()
            .zip(weights)
            .fold(E::ZERO, |acc, (&[a, b], &h)| {
                let w = a + (b - a).scale(t);
                acc + h * (w * w * w - w)
            })
    })
}

#[test]
fn lane_products_match_all_four_points_across_blocks() {
    let edge = [
        0,
        1,
        2,
        3,
        (1 << 32) - 1,
        1 << 32,
        (1 << 52) - 1,
        1 << 52,
        1 << 63,
        Q - 3,
        Q - 2,
        Q - 1,
    ]
    .map(Fq::reduce);
    let mut seed = 31239u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Fq::reduce(seed)
    };
    let mut z: Vec<E> = edge
        .iter()
        .flat_map(|&re| edge.iter().map(move |&im| E { re, im }))
        .collect();
    z.extend((0..8192).map(|_| E {
        re: next(),
        im: next(),
    }));
    for len in [
        0, 1, 3, 4, 7, 15, 16, 17, 18, 19, 31, 32, 63, 64, 127, 128, 255, 256, 257, 511, 512, 513,
        1024, 2049,
    ] {
        for k in 0..32 {
            let input = &z[k..][..2 * len];
            let weights = &z[k * 5 + 1..][..len];
            assert_eq!(lane_sums(input, weights), reference(input, weights));
        }
    }
    for &v in &z[..144] {
        let values = [v; 1024];
        let weights = [E {
            re: -Fq::ONE,
            im: -Fq::ONE,
        }; 512];
        assert_eq!(lane_sums(&values, &weights), reference(&values, &weights));
    }
}

#[test]
#[should_panic]
fn reject_missing_value() {
    lane_sums(&[E::ONE; 255], &[E::ONE; 128]);
}

#[test]
#[should_panic]
fn reject_extra_weight() {
    lane_sums(&[E::ONE; 256], &[E::ONE; 129]);
}
