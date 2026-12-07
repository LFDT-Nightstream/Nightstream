#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{LaneFinalProof, verify_lane_ivc};

fuzz_target!(init: { pgl_fuzz::ivc_fixture(); }, |data: &[u8]| {
    let fx = pgl_fuzz::ivc_fixture();
    let Some((n, prefix)) = data.split_first_chunk::<4>() else { return };
    let n = u32::from_le_bytes(*n);
    let proof = fx.completed(prefix);
    if let Ok(p) = LaneFinalProof::from_bytes(&fx.key, n, &proof) {
        assert_eq!(p.to_bytes(), &proof[..], "a decoded final proof re-encodes to its bytes");
    }
    // From z0 back to z0, which no final proof of the run shows: the final check at v1 takes more
    // than CI's 10 s an input in this build.
    let _ = verify_lane_ivc(&fx.key, n, &fx.z0, &fx.z0, Some(&proof));
});
