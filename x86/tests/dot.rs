#![cfg(target_arch = "x86_64")]

use pgl_arith::{E, Fq};
use pgl_x86::{dot, weighted_sum};

#[test]
fn dot_preserves_high_carries_and_tails() {
    let mut seed = 893u64;
    let mut word = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Fq::reduce(seed)
    };
    let mut point = || E {
        re: word(),
        im: word(),
    };
    let values: Vec<_> = (0..131_082).map(|_| point()).collect();
    let max = E {
        re: -Fq::ONE,
        im: -Fq::ONE,
    };
    let full = vec![max; 131_081];
    let weights: Vec<_> = values.iter().map(|v| v.im).collect();
    let high = vec![-Fq::ONE; 131_081];
    for n in [
        0, 1, 2, 7, 8, 16, 17, 31, 32, 33, 34, 35, 63, 126, 1023, 1024, 1025, 2047, 2048, 65535,
        65536, 65537, 131081,
    ] {
        let (a, b) = (&values[1..=n], &values[..n]);
        assert_eq!(
            weighted_sum(a, &weights[1..=n]),
            a.iter().fold(E::ZERO, |sum, &x| sum + x.scale(x.im))
        );
        assert_eq!(
            weighted_sum(&full[..n], &high[..n]),
            (-max).scale(Fq::reduce(n as u64))
        );
        assert_eq!(
            dot(a, b),
            a.iter().zip(b).fold(E::ZERO, |sum, (&x, &y)| sum + x * y)
        );
        assert_eq!(
            dot(&full[..n], &full[..n]),
            (max * max).scale(Fq::reduce(n as u64))
        );
    }
}

#[test]
#[should_panic]
fn unequal_lengths_are_rejected() {
    dot(&[E::ONE; 4], &[E::ONE; 5]);
}

#[test]
#[should_panic]
fn unequal_weight_counts_are_rejected() {
    weighted_sum(&[E::ONE; 4], &[Fq::ONE; 3]);
}
