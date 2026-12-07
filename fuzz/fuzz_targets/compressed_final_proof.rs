#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{CompressedFinalProof, RunStatement, verify_lane_ivc_compressed};

fuzz_target!(init: { pgl_fuzz::compression_key(); }, |data: &[u8]| {
    let fx = pgl_fuzz::ivc_fixture();
    let Some((&count, rest)) = data.split_first() else { return };
    let Some((n, proof)) = rest.split_first_chunk::<4>() else { return };
    let run = RunStatement { key: &fx.key, steps: u32::from_le_bytes(*n), z0: &fx.z0, zn: &fx.zn };
    let runs = vec![run; count.into()];
    if let Ok(p) = CompressedFinalProof::from_bytes(&runs, proof) {
        assert_eq!(p.to_bytes(), proof, "a decoded compressed final proof re-encodes to its bytes");
    }
    let _ = verify_lane_ivc_compressed(pgl_fuzz::compression_key(), &runs, proof);
});
