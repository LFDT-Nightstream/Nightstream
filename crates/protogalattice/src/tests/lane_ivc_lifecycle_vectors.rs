//! Lean's lifecycle boundary of the one-slot lane IVC against the production lifecycle:
//! `vectors/lane_ivc_lifecycle/lifecycle.json`, which
//! `formal/scripts/lane_ivc_lifecycle_vectors.lean` writes from
//! `formal/ProtogaLattice/Proofs/IVC/LifecycleBoundary.lean` (`LaneIvcLifecycleBoundary`).
//!
//! - `state_hash_cases`: `LaneIVC.stateHashOfDigest` under v1's and the rank-16 parameter words
//!   against `state_hash`.
//! - `ivc_v1_chain_check`: the reference chain's 64 steps against the chain application.
//! - `boundary_cases`: the zero-step and step-cap cases against `verify_lane_ivc` and
//!   `LaneIvc::step` on a run of 64 steps of the counter on the small circuit.

use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Case, load_json};

use super::lane_ivc::{chain_step, get, offsets, tiny};
use super::{fq, fqs};
use crate::circuit::apps::counter;
use crate::circuit::ccs::shape::{Profile, StepShape};
use crate::circuit::ccs::{CcsSummary, row};
use crate::folding::LaneKey;
use crate::folding::transcript::bundle::Reject;
use crate::lifecycle::{IvcError, IvcReject, LaneIvc, LaneIvcKey, state_hash, verify_lane_ivc};
use crate::support::backend::Cpu;
use crate::support::commitment::PpDigest;

fn fixture() -> Case {
    let file = Case(load_json("lane_ivc_lifecycle/lifecycle.json"));
    assert_eq!(file.str("schema"), "pgl-vectors/lane_ivc_lifecycle/v1");
    file
}

/// A profile of the fixture and the summary of an empty CCS on its lane cube.
fn profile_of(entry: &Case) -> (Profile, CcsSummary) {
    let (profile, log_m) = match entry.str("name") {
        "v1" => (Profile::V1, 19),
        "key28" => (Profile::V2_RADIX7_KEY28, Profile::KEY28_LOG_ELEMENTS as usize),
        other => panic!("no profile named {other}"),
    };
    let summary = CcsSummary::unpadded(1 << (6 + log_m), 1 << 4, vec![Vec::new(); row::MATRICES], row::terms(), 4).expect("an empty CCS on the lane cube");
    let shape = StepShape::new(&summary, &profile).expect("the profile's shape");
    assert_eq!(shape.param_words().as_slice(), entry.words("params").as_slice(), "{}: parameter words", entry.str("name"));
    (profile, summary)
}

fn four(case: &Case, key: &str) -> [Fq; 4] {
    let words = case.words(key);
    assert_eq!(words.len(), 4, "{key}");
    core::array::from_fn(|i| fq(words[i]))
}

#[test]
fn lane_ivc_lifecycle_state_hashes_are_leans() {
    let file = fixture();
    let profiles: Vec<(Case, (Profile, CcsSummary))> = file.list("profiles").into_iter().map(|entry| { let built = profile_of(&entry); (entry, built) }).collect();
    let cases = file.list("state_hash_cases");
    assert_eq!(cases.len(), 22);
    for case in &cases {
        let name = case.str("name");
        let (_, (profile, summary)) = profiles.iter().find(|(entry, _)| entry.str("name") == case.str("profile")).expect("the case's profile");
        let key = LaneKey::new(summary.clone(), profile, PpDigest::from_words(four(case, "pp"))).expect("a key on the lane cube");
        let n = u32::try_from(case.u64("n")).expect("a step count");
        let hash = state_hash(&key, n, &fqs(case, "z0"), &fqs(case, "zn"), &four(case, "acc_digest"));
        assert_eq!(get(&hash), case.words("hash"), "{name}");
        if case.has("base") {
            let base = cases.iter().find(|c| c.str("name") == case.str("base")).expect("the base case");
            assert_ne!(case.words("hash"), base.words("hash"), "{name}: {} changed", case.str("changed"));
        }
    }
}

#[test]
fn lane_ivc_lifecycle_chain_is_leans() {
    let chain = fixture().sub("ivc_v1_chain_check");
    assert!(chain.bool("chain"));
    let mut z = fqs(&chain, "first");
    for _ in 0..chain.u64("steps") {
        z = chain_step(&z);
    }
    assert_eq!(get(&z), chain.words("last"), "the reference chain's last state");
}

/// The fixture's boundary cases on a run of `L` steps of the counter from zeros. The small
/// circuit's states are the counter's, so a case's `zn` is `z0` where the fixture's is, another
/// state after no step, and the counter's otherwise. A `checks` case, which the boundary leaves to
/// the fold and the decider, takes the honest proof and verifies.
#[test]
fn lane_ivc_lifecycle_boundary_is_leans() {
    let file = fixture();
    let cap = u32::try_from(file.u64("cap")).expect("a step count");
    let (assembly, setup) = tiny(counter::circuit());
    let key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    assert_eq!(key.lane_key().shape().max_folds(), cap, "the cap is the profile's");
    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for i in 0..cap {
        ivc.step(&[]).unwrap_or_else(|e| panic!("step {i}: {e:?}"));
    }
    assert_eq!(ivc.step(&[]), Err(IvcError::Full), "a step past the cap");
    assert_eq!(ivc.steps(), cap, "and the run is as it was");
    let proof = ivc.finish().expect("the last fold").expect("a proof");
    let honest = proof.to_bytes();
    let output = offsets(&key).output;

    let cases = file.list("boundary_cases");
    assert_eq!(cases.len(), 6);
    for case in &cases {
        let name = case.str("name");
        let n = u32::try_from(case.u64("n")).expect("a step count");
        let zn = if case.words("zn") == case.words("z0") {
            z0
        } else if n == 0 {
            [Fq::ONE, Fq::ZERO, Fq::ZERO, Fq::ZERO]
        } else {
            [Fq::reduce(n.min(cap).into()); 4]
        };
        let bytes = match (case.str("proof"), case.has("output_state")) {
            ("none", false) => None,
            ("some", false) => Some(honest.clone()),
            ("some", true) => {
                assert_eq!(case.str("output_state"), "rehashed", "{name}");
                let x = key.state_hash(n, &z0, &zn, proof.running());
                let mut bytes = honest.clone();
                bytes[output..output + 8 * x.len()].copy_from_slice(&x.iter().flat_map(|w| w.get().to_le_bytes()).collect::<Vec<_>>());
                Some(bytes)
            }
            other => panic!("{name}: no proof for {other:?}"),
        };
        let reason = case.has("reason").then(|| case.str("reason"));
        let want = match (case.str("result"), reason) {
            ("accept" | "checks", None) => Ok(()),
            ("reject", Some("steps")) => Err(IvcReject::Steps),
            ("reject", Some("step/index_at_cap")) => Err(IvcReject::Step(Reject::IndexAtCap)),
            other => panic!("{name}: no verdict for {other:?}"),
        };
        assert_eq!(verify_lane_ivc(&key, n, &z0, &zn, bytes.as_deref()), want, "{name}");
    }
}
