use jolt_field::{CanonicalBytes, CanonicalEncoding, Ext2, Prime64Offset59};
use jolt_transcript::ChallengeCodec;

#[inline(always)]
pub fn width(n: usize) -> usize {
    Ext2::<Prime64Offset59>::challenge_bytes(n).unwrap_or(usize::MAX)
}

macro_rules! fixed_widths {
    ($(($symbol:ident, $count:literal)),*) => {$(
        #[unsafe(no_mangle)]
        pub extern "C" fn $symbol() -> usize {
            width($count)
        }
    )*};
}

fixed_widths!(
    (w24_0, 0), (w24_1, 1), (w24_2, 2), (w24_3, 3), (w24_4, 4),
    (w24_5, 5), (w24_6, 6), (w24_7, 7), (w24_8, 8), (w24_9, 9),
    (w24_10, 10), (w24_11, 11), (w24_12, 12), (w24_13, 13), (w24_14, 14),
    (w24_15, 15), (w24_16, 16), (w24_17, 17), (w24_18, 18), (w24_19, 19),
    (w24_20, 20), (w24_21, 21), (w24_22, 22), (w24_23, 23), (w24_24, 24)
);

#[unsafe(no_mangle)]
pub extern "C" fn w24_candidate(word: u64) -> u64 {
    if let Some(value) = Prime64Offset59::from_bytes_le_checked(&word.to_le_bytes()) {
        let mut out = [0; 8];
        value.to_bytes_le(&mut out);
        u64::from_le_bytes(out)
    } else {
        u64::MAX
    }
}
