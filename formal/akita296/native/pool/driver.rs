use jolt_field::{Ext2, Prime64Offset59};
use jolt_transcript::ChallengeCodec;
#[unsafe(no_mangle)]
pub fn decode(bytes: &[u8], count: usize) -> Option<Vec<Ext2<Prime64Offset59>>> {
    Ext2::<Prime64Offset59>::decode_challenges(bytes, count)
}
