#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::Commitment;

fuzz_target!(|data: &[u8]| {
    let fx = pgl_fuzz::fixture();
    let Ok(cm) = Commitment::from_bytes(&fx.key, data) else { return };
    assert_eq!(cm.to_bytes(), data, "a decoded commitment re-encodes to its bytes");
});
