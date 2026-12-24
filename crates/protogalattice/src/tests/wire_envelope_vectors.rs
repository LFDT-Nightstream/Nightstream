//! Byte-exact conformance of `Commitment::{to_bytes, from_bytes}` (wire kind 3) and
//! `LaneBundle::{to_bytes, from_bytes}` (wire kind 13) against Lean's
//! `vectors/wire_envelope/envelopes.json` (`Proofs/IVC/WireEnvelope.lean`:
//! `parseCommitment_eq_ok_iff`, `parseLaneBundle_eq_ok_iff`).

use std::collections::BTreeSet;
use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Case, load_json};

use super::{fqs, rqs};
use crate::circuit::ccs::shape::Profile;
use crate::circuit::ccs::{Ccs, row};
use crate::folding::transcript::bundle::Commitment;
use crate::folding::{LaneBundle, LaneKey, LaneProtocol};
use crate::support::commitment::PpDigest;
use crate::support::wire::FormatError;

const PATH: &str = "wire_envelope/envelopes.json";

fn lane_key(profile: &str) -> LaneKey {
    let (profile, protocol) = match profile {
        "v1" => (Profile::V1, LaneProtocol::V1),
        "key28" => (Profile::V2_RADIX7_KEY28, LaneProtocol::CompactV2),
        other => panic!("unknown profile {other}"),
    };
    let ccs = Ccs::unpadded(1 << 8, 1 << 4, vec![Vec::new(); row::MATRICES], row::terms(), 4).expect("the lane CCS");
    LaneKey::new_for_protocol(ccs.summary().clone(), &profile, PpDigest::from_words([Fq::ZERO; 4]), protocol).expect("the lane key")
}

fn key_of(case: &Case) -> LaneKey {
    let key = lane_key(case.str("profile"));
    assert_eq!(key.shape().kappa() as u64, case.u64("kappa"));
    if case.has("proof_len") {
        assert_eq!(u64::from(key.protocol().version()), case.u64("version"));
        assert_eq!(key.shape().state_width() as u64, case.u64("state_width"));
        assert_eq!(key.proof_len() as u64, case.u64("proof_len"));
    }
    key
}

fn expected(case: &Case) -> (u8, FormatError) {
    match case.str("error") {
        "Header" => (0, FormatError::Header),
        "Version" => (1, FormatError::Version(u8::try_from(case.u64("found")).expect("a version byte"))),
        "Length" => (2, FormatError::Length),
        "NonCanonical" => (3, FormatError::NonCanonical),
        other => panic!("unknown error {other}"),
    }
}

#[test]
fn commitments_match_lean() {
    let root = Case(load_json(PATH));
    assert_eq!(root.str("schema"), "pgl-vectors/wire_envelope/v1");
    let cases = root.list("commitment_cases");
    let mut ranks = BTreeSet::new();
    for case in &cases {
        let name = case.str("name");
        let key = key_of(case);
        let bytes = case.hex("bytes");
        let commitment = Commitment::new(&key, rqs(case, "elements")).expect("a commitment of the key's rank");
        assert_eq!(commitment.to_bytes(), bytes, "{name}: to_bytes");
        assert_eq!(Commitment::from_bytes(&key, &bytes), Ok(commitment), "{name}: from_bytes");
        ranks.insert(key.shape().kappa());
    }
    assert_eq!(ranks.into_iter().collect::<Vec<_>>(), [16, 17]);
}

#[test]
fn bundles_match_lean() {
    let root = Case(load_json(PATH));
    let mut versions = BTreeSet::new();
    for case in &root.list("bundle_cases") {
        let name = case.str("name");
        let key = key_of(case);
        let bytes = case.hex("bytes");
        let fresh = Commitment::new(&key, rqs(case, "commitment")).expect("a commitment of the key's rank");
        let bundle = LaneBundle::for_protocol(key.protocol(), fqs(case, "output_state"), fresh, case.hex("proof"));
        assert_eq!(bundle.to_bytes(), bytes, "{name}: to_bytes");
        assert_eq!(LaneBundle::from_bytes(&key, &bytes), Ok(bundle), "{name}: from_bytes");
        versions.insert(key.protocol().version());
    }
    assert_eq!(versions.into_iter().collect::<Vec<_>>(), [1, 2]);
}

#[test]
fn rejections_match_lean() {
    let root = Case(load_json(PATH));
    let mut seen = BTreeSet::new();
    for case in &root.list("reject_cases") {
        let name = case.str("name");
        let key = key_of(case);
        let bytes = case.hex("bytes");
        let (class, error) = expected(case);
        let bundle = match case.str("decoder") {
            "commitment" => false,
            "bundle" => true,
            other => panic!("{name}: unknown decoder {other}"),
        };
        let decoded = if bundle { LaneBundle::from_bytes(&key, &bytes).map(|_| ()) } else { Commitment::from_bytes(&key, &bytes).map(|_| ()) };
        assert_eq!(decoded, Err(error), "{name}");
        seen.insert((bundle, class));
    }
    assert_eq!(seen.len(), 8, "each decoder returns Header, Version, Length and NonCanonical");
}
