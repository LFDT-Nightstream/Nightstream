//! Both Poseidon2 instances against SuperNeo-deprecated's known answers
//! (`scripts/poseidon2/vectors.json` at commit `730c07e9`, copied to
//! `tests/fixtures/poseidon2-vectors.json`), which its `neo-ccs` test
//! `permutations_match_every_known_answer` checks its implementation against.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/tests/poseidon2_lean_vectors.rs`
//! (Apache-2.0; see `NOTICE`).

use pgl_application::ccs::crypto::poseidon2 as p2;
use pgl_application::{FieldOps, Fq};

fn state<const T: usize>(vector: &serde_json::Value, key: &str) -> [Fq; T] {
    let words = vector[key].as_array().expect("state");
    assert_eq!(words.len(), T);
    core::array::from_fn(|lane| {
        let word: u64 = words[lane].as_str().expect("decimal").parse().expect("u64");
        Fq::from_canonical(word).expect("canonical")
    })
}

#[test]
fn permutations_match_every_known_answer() {
    let vectors: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/poseidon2-vectors.json")).expect("vectors.json");
    assert_eq!(vectors["q"], Fq::ORDER_U64.to_string());
    let mut checked = [0, 0];
    for vector in vectors["vectors"].as_array().expect("vectors") {
        let name = &vector["name"];
        match vector["t"].as_u64() {
            Some(16) => {
                assert_eq!(
                    p2::permute_state(state(vector, "input")),
                    state(vector, "output"),
                    "{name}"
                );
                checked[0] += 1;
            }
            Some(12) => {
                assert_eq!(
                    p2::INSTANCE_12.permute(state::<12>(vector, "input")),
                    state(vector, "output"),
                    "{name}"
                );
                checked[1] += 1;
            }
            width => panic!("unexpected width {width:?}"),
        }
    }
    assert_eq!(checked, [5, 5]);
}
