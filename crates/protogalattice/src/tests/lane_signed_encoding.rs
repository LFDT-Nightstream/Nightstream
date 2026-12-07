use super::*;
use crate::support::backend::Reason;

#[test]
fn signed_encoding_matches_ring_encoding_across_tiles_and_overflows() {
    let mut offsets = vec![0u32];
    let z: Vec<_> = (0..6200)
        .map(|c| {
            let width = if c == 0 || c % 31 == 0 {
                0
            } else if c % 19 == 0 {
                41
            } else {
                1
            };
            offsets.push(*offsets.last().unwrap() + width);
            Secret::new(Fq::from_i64(if c % 7 == 0 { -2 } else { c as i64 % 3 - 1 }))
        })
        .collect();
    for n in [0, 1, 63, 64, 65, (*offsets.last().unwrap() as usize).div_ceil(D)] {
        let (rings, expected) = encode_packed(&offsets, &z, n, 3);
        let mut got = vec![0i8; n * D];
        let count = encode_signed(&offsets, &z, &mut got, 3);
        assert_eq!(count.declassify(Reason::Export), expected.declassify(Reason::Export));
        for (bytes, ring) in got.as_chunks::<D>().0.iter().zip(rings.iter()) {
            let re = ring.declassify(Reason::Export);
            for (digit, f) in bytes.iter().zip(re.coeffs()) {
                assert_eq!(i64::from(*digit), f.centre());
            }
        }
    }
}
