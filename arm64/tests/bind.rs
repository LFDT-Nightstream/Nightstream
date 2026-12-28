#![cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_feature = "neon"
))]

use pgl_arith::{E, Fq, Q};
use pgl_arm64::bind_and_sum;

#[test]
#[should_panic]
fn incomplete_group_is_rejected() {
    bind_and_sum(&mut [[E::ONE; 2]; 6], E::ONE);
}

#[test]
#[should_panic]
fn oversized_chunk_is_rejected() {
    bind_and_sum(&mut vec![[E::ZERO; 2]; (1 << 14) + 4], E::ZERO);
}

#[test]
fn maximal_products_and_differences_preserve_the_inactive_rows() {
    let negative_one = Fq::from_canonical(Q - 1).unwrap();
    let max = E {
        re: negative_one,
        im: negative_one,
    };
    let mut entries = vec![[E::ONE; 2]; (1 << 14) + 2];
    for quad in entries[1..=1 << 14].as_chunks_mut::<4>().0 {
        *quad = [[max; 2], [max; 2], [E::ZERO; 2], [E::ZERO; 2]];
    }
    let mut expected = entries.clone();
    for pair in expected[1..=1 << 13].as_chunks_mut::<2>().0 {
        *pair = [[max; 2], [E::ZERO; 2]];
    }
    let product_sum = (max * max).scale(Fq::reduce(4096));
    let sums = bind_and_sum(&mut entries[1..=1 << 14], max);
    assert_eq!(sums, [product_sum; 2]);
    assert_eq!(entries, expected);
}
