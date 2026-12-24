use super::*;
use crate::support::backend::Reason;

#[test]
fn signed_encoding_matches_ring_encoding_across_tiles_and_overflows() {
    for (radix, field_width) in [(3u32, 41u32), (7u32, 23u32)] {
        let mut offsets = vec![0u32];
        let half = (radix / 2) as i64;
        let z: Vec<_> = (0..6200)
            .map(|c| {
                let width = if c == 0 || c % 31 == 0 {
                    0
                } else if c % 19 == 0 {
                    field_width
                } else {
                    1
                };
                offsets.push(*offsets.last().unwrap() + width);
                let val = if c % 7 == 0 { -(half + 1) } else { c as i64 % radix as i64 - half };
                Secret::new(Fq::from_i64(val))
            })
            .collect();
        for n in [0, 1, 63, 64, 65, (*offsets.last().unwrap() as usize).div_ceil(D)] {
            let (rings, expected) = encode_packed(&offsets, radix, &z, n, 3);
            let mut got = vec![0i8; n * D];
            let count = encode_signed(&offsets, radix, &z, &mut got, 3);
            assert_eq!(count.declassify(Reason::Export), expected.declassify(Reason::Export));
            for (bytes, ring) in got.as_chunks::<D>().0.iter().zip(rings.iter()) {
                let re = ring.declassify(Reason::Export);
                for (digit, f) in bytes.iter().zip(re.coeffs()) {
                    assert_eq!(i64::from(*digit), f.centre());
                }
            }
        }
    }
}
