#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{Commitment, Fq, LaneAccumulator, LaneBundle, LaneKey, Rq, verify_lane};

const MAX_STATE_WIDTH: usize = 1 << 16;
const MAX_PROOF_BYTES: usize = 16 << 20;

fuzz_target!(|data: &[u8]| {
    let Ok(key) = LaneKey::from_bytes(data) else { return };
    assert_eq!(key.to_bytes(), data, "a decoded verifier key re-encodes to its bytes");
    let acc = LaneAccumulator::initial(&key);
    let w = key.shape().state_width();
    if w > MAX_STATE_WIDTH || key.proof_len() > MAX_PROOF_BYTES {
        return;
    }
    let fresh = Commitment::new(&key, vec![Rq::ZERO; key.shape().kappa()]).expect("κ ring elements");
    let bundle = LaneBundle::new(vec![Fq::ZERO; w], fresh, vec![0; key.proof_len()]);
    let _ = verify_lane(&key, &acc, &vec![Fq::ZERO; w], &bundle);
});
