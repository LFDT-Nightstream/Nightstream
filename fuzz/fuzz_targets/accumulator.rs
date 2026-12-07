#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{LaneAccumulator, verify_lane};

fuzz_target!(|data: &[u8]| {
    let fx = pgl_fuzz::fixture();
    let Ok(acc) = LaneAccumulator::from_bytes(&fx.key, data) else { return };
    assert_eq!(acc.to_bytes(), data, "a decoded accumulator re-encodes to its bytes");
    let step = &fx.steps[acc.index() as usize % fx.steps.len()];
    let _ = verify_lane(&fx.key, &acc, &step.input_state, &step.bundle);
});
