#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{LaneBundle, verify_lane};

fuzz_target!(|data: &[u8]| {
    let fx = pgl_fuzz::fixture();
    let Ok(bundle) = LaneBundle::from_bytes(&fx.key, data) else { return };
    assert_eq!(bundle.to_bytes(), data, "a decoded bundle re-encodes to its bytes");
    let first = &fx.steps[0];
    let _ = verify_lane(&fx.key, &first.acc, &first.input_state, &bundle);
});
