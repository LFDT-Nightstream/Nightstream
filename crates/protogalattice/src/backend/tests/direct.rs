use alloc::vec::Vec;
use super::{E, SecretVec, bind_left};
use crate::backend::Reason;
use pgl_arith::Fq;

#[test]
fn left_fold_preserves_unread_pairs_and_zeros_the_absent_right_chunk() {
    let challenge = E { re: -Fq::ONE, im: Fq::reduce(7) };
    for pairs in [1, 2, 63, 64, 65, 127, 128, 277, 512] {
        let input: Vec<_> = (0..2 * pairs).map(|i| {
            E { re: -Fq::reduce(i as u64 + 1), im: Fq::reduce(i as u64 * 13) }
        }).collect();
        for len in [pairs, pairs + 1, 2 * pairs] {
            let table = SecretVec::new(input.clone());
            let address = table.as_ptr();
            let bound = bind_left(table, challenge, len);
            assert_eq!(bound.len(), len);
            assert_eq!(bound.as_ptr(), address);
            let mut expected: Vec<_> = input.as_chunks::<2>().0.iter()
                .map(|&[a, b]| a + (b - a) * challenge).collect();
            expected.resize(len, E::ZERO);
            assert_eq!(bound.declassify(Reason::Export), expected);
        }
    }
}
