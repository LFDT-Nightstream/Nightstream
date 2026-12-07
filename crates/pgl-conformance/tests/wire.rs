//! A verifier from public data only, and the canonical bytes (not covered by any DR yet): the key
//! a light client builds from a `CcsSummary` (the public cells, no other cell) with its rows on
//! the lanes, the profile and pp equals the setup's; `LaneKey`, `LaneAccumulator`, `Commitment`
//! and `LaneBundle` round-trip; and verifying decoded bytes under a decoded key gives the prover's
//! next accumulator. On the run family's first run, proved here, and on the golden run's first
//! step, at state width 16, from the vector.

use pgl_testvec::{Case, LANE_GOLDEN, LANE_RUN, load_in};
use protogalattice::{
    Assignment, CcsSummary, Commitment, Cpu, FormatError, Fq, LaneAccumulator, LaneBundle, LaneKey, LaneRunState, LaneSetup, Profile, Rq, ShapeError, prove_lane, verify_lane,
};

fn fqs(case: &Case, key: &str) -> Vec<Fq> {
    case.words(key).into_iter().map(|v| Fq::from_canonical(v).unwrap()).collect()
}

fn rqs(case: &Case, key: &str) -> Vec<Rq> {
    case.rings(key).into_iter().map(|w| Rq::from_coeffs(w.map(|v| Fq::from_canonical(v).unwrap()))).collect()
}

/// The setup's key equals the one a light client builds from public data, and the one decoded
/// from its bytes; returns the decoded one.
fn light_client_key(case: &Case, setup: &LaneSetup) -> LaneKey {
    let key = setup.verifier_key();
    let s = pgl_conformance::lane_ccs_of(case).summary().clone();
    let summary = CcsSummary::unpadded(1 << s.log_rows(), 1 << s.log_cols(), s.public_cells().to_vec(), s.terms().to_vec(), s.state_width() as usize).unwrap();
    assert_eq!(&LaneKey::new(summary, &pgl_conformance::profile_of(case), key.pp()).unwrap(), key);
    let key2 = LaneKey::from_bytes(&key.to_bytes()).unwrap();
    assert_eq!(&key2, key);
    key2
}

#[test]
fn light_client_key_and_canonical_bytes() {
    let case = &load_in(LANE_RUN, "run.json").cases[0];
    let setup = pgl_conformance::lane_setup_of(case);
    let key2 = light_client_key(case, &setup);

    let cpu = Cpu::default();
    let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
    let before = state.accumulator().clone();
    let bundle = prove_lane(&setup, &cpu, &mut state, Assignment::new(fqs(&case.list("steps")[0], "fresh_z"))).unwrap();

    let bundle2 = LaneBundle::from_bytes(&key2, &bundle.to_bytes()).unwrap();
    assert_eq!(bundle2, bundle);
    assert_eq!(Commitment::from_bytes(&key2, &bundle.fresh().to_bytes()).unwrap(), *bundle.fresh());
    let acc2 = LaneAccumulator::from_bytes(&key2, &before.to_bytes()).unwrap();
    assert_eq!(acc2, before);
    let step = &case.list("steps")[0];
    let input = if step.has("inputs") { fqs(step, "inputs") } else { Vec::new() };
    assert_eq!(&verify_lane(&key2, &acc2, &input, &bundle2).unwrap(), state.accumulator());
    assert_eq!(LaneAccumulator::from_bytes(&key2, &state.accumulator().to_bytes()).unwrap(), *state.accumulator());
}

/// The formats are exact: on the run family's first step, each encoding decodes, and every strict
/// prefix of it and the encoding with one more byte are refused.
#[test]
fn every_other_length_of_an_encoding_is_refused() {
    let case = &load_in(LANE_RUN, "run.json").cases[0];
    let setup = pgl_conformance::lane_setup_of(case);
    let key = setup.verifier_key();
    let cpu = Cpu::default();
    let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
    let acc = state.accumulator().clone();
    let bundle = prove_lane(&setup, &cpu, &mut state, Assignment::new(fqs(&case.list("steps")[0], "fresh_z"))).unwrap();
    let exact = |bytes: Vec<u8>, decodes: &dyn Fn(&[u8]) -> bool| {
        assert!(decodes(&bytes));
        for n in 0..bytes.len() {
            assert!(!decodes(&bytes[..n]), "a prefix of {n} of {} bytes", bytes.len());
        }
        assert!(!decodes(&[&bytes[..], &[0]].concat()), "{} bytes and one more", bytes.len());
    };
    exact(key.to_bytes(), &|b| LaneKey::from_bytes(b).is_ok());
    exact(acc.to_bytes(), &|b| LaneAccumulator::from_bytes(key, b).is_ok());
    exact(bundle.fresh().to_bytes(), &|b| Commitment::from_bytes(key, b).is_ok());
    exact(bundle.to_bytes(), &|b| LaneBundle::from_bytes(key, b).is_ok());
}

/// The key's bytes carry the state width and the public cells, and a bundle's bytes its output
/// state: golden's first step verifies from its input state under the decoded key and decoded
/// bundle.
#[test]
fn golden_key_and_bundle_bytes_carry_the_state() {
    let case = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let setup = pgl_conformance::lane_setup_of(case);
    let key2 = light_client_key(case, &setup);
    assert_eq!(key2.shape().state_width(), 16);

    let step = &case.list("steps")[0];
    let bundle = LaneBundle::new(fqs(step, "outputs"), Commitment::new(&key2, rqs(step, "fresh_cm")).unwrap(), step.hex("proof"));
    let bundle2 = LaneBundle::from_bytes(&key2, &bundle.to_bytes()).unwrap();
    assert_eq!(bundle2, bundle);

    let next = pgl_conformance::lane_instance(&step.sub("next_acc"));
    assert_eq!(verify_lane(&key2, &LaneAccumulator::initial(&key2), &fqs(step, "inputs"), &bundle2).unwrap().instance(), &next);
}

/// Golden's key is at v1's κ = 17 and b = 2: its bytes with a larger κ or `b` are refused, and so
/// is a key under a profile with one.
#[test]
fn a_key_beyond_v1s_kappa_or_b_is_refused() {
    let case = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let key = pgl_conformance::lane_setup_of(case).verifier_key().clone();
    assert_eq!((key.shape().kappa(), key.shape().b()), (17, 2));
    const KAPPA_AT: usize = 5;
    const B_AT: usize = KAPPA_AT + 4;
    let with_word = |at: usize, word: u32| {
        let mut bytes = key.to_bytes();
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        LaneKey::from_bytes(&bytes)
    };
    assert_eq!(with_word(KAPPA_AT, 17), Ok(key.clone()));
    for kappa in [18, 1 << 21] {
        assert_eq!(with_word(KAPPA_AT, kappa), Err(FormatError::Invalid), "κ = {kappa}");
    }
    for b in [3, 1 << 20] {
        assert_eq!(with_word(B_AT, b), Err(FormatError::Invalid), "b = {b}");
    }

    let summary = key.summary().clone();
    assert_eq!(LaneKey::new(summary.clone(), &Profile::V1.with_kappa(18), key.pp()), Err(ShapeError::Kappa(18)));
    assert_eq!(LaneKey::new(summary, &Profile::V1.with_nc_b(3), key.pp()), Err(ShapeError::Range(3)));
}
