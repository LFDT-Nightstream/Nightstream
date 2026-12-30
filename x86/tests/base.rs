#![cfg(target_arch = "x86_64")]

use pgl_arith::{Fq, Q};
use pgl_x86::base_dot;

#[test]
fn full_width_products_preserve_carries_and_remainders() {
    let mut seed = 901u64;
    let words: Vec<_> = (0..8193)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            Fq::reduce(seed)
        })
        .collect();
    let max = [Fq::reduce(Q - 1); 4096];
    for n in [
        0, 1, 7, 8, 31, 32, 33, 63, 64, 127, 128, 401, 1023, 1024, 1025, 2049, 4096,
    ] {
        let (a, b) = (&words[1..=n], &words[4097..][..n]);
        assert_eq!(
            base_dot(a, b),
            a.iter().zip(b).fold(Fq::ZERO, |s, (&x, &y)| s + x * y)
        );
        assert_eq!(base_dot(&max[..n], &max[..n]), Fq::reduce(n as u64));
    }
}

#[test]
#[should_panic]
fn unequal_lengths_are_rejected() {
    base_dot(&[Fq::ZERO; 32], &[Fq::ZERO; 31]);
}
