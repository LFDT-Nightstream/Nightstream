//! The golden circuit (`golden/poseidon2/circuit.json`) and the golden family's `setup.json`: the
//! pieces of the golden vector that need internals. Its run, `lane_golden/poseidon2/`, and its
//! decide rejects go through `tests::lane` and the public API in `pgl-conformance`.

use std::vec::Vec;

use pgl_arith::{D, Fq, Q, Rq};
use pgl_hash::Tag;
use pgl_testvec::{Case, GOLDEN, GOLDEN_CIRCUIT, LANE_GOLDEN, load, load_in};

use super::{ccs_of, fq, fqs, profile_of, rq};
use crate::support::backend::Reason;
use crate::circuit::ccs::Ccs;
use crate::circuit::apps::poseidon2;
use crate::folding::lane_shape;
use crate::support::commitment::{PpDigest, keep_words, key_element, pp_digest, pp_tag};
use crate::circuit::ccs::shape::StepShape;

/// Golden's circuit at its own sizes, whose words the pp digest reads, and the lane shape of the
/// golden run on its `m` elements.
fn golden_shape(run: &Case) -> (Ccs, StepShape) {
    let ccs = ccs_of(&load(GOLDEN_CIRCUIT).cases[0]);
    let (_, shape) = lane_shape(&ccs, run.u64("m") as usize, &profile_of(run)).expect("golden's rows fit its lanes");
    (ccs, shape)
}

/// The circuit, built through the step builder, has `circuit.json`'s CCS cell for cell and in
/// order, with `w = 16`, and its `ccs_words` (10684). `execute` on `example_inputs`, the run's
/// start, gives step 0's `fresh_z`, with `example_outputs` at the output state's columns 17–32.
#[test]
fn circuit_json() {
    let case = &load(GOLDEN_CIRCUIT).cases[0];
    let circuit = poseidon2::circuit();
    assert_eq!(circuit.ccs(), &ccs_of(case));
    assert_eq!(circuit.ccs().words().count() as u64, case.u64("ccs_words"));
    let z = words(circuit.execute(&fqs(case, "example_inputs"), &[]).unwrap().declassify(Reason::Export));
    assert_eq!(z, load_in(LANE_GOLDEN, "run.json").cases[0].list("steps")[0].words("fresh_z"));
    assert_eq!(z[17..=32], case.words("example_outputs"));
}

/// Key elements (0,0), (0,1), (1,0), (0,511), (53,0), (53,511) and (17,300) for seed `00…1f`
/// (DR-011, SHAKE128): the key-element function, so most lie outside golden's 17 × 256 key. And
/// the pp tag, recorded from the pp schedule under DR-015's parameter words at the golden run's
/// lane shape, the setup's `pp_params`, over golden's `ccsWords` at its own sizes, which end with
/// `w` and number `circuit.json`'s `ccs_words`.
#[test]
fn setup_json() {
    let run = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let (ccs, shape) = golden_shape(run);
    assert_eq!(ccs.word_count() as u64, load(GOLDEN_CIRCUIT).cases[0].u64("ccs_words"));
    assert_eq!(ccs.words().count(), ccs.word_count());
    for case in &load_in(GOLDEN, "setup.json").cases {
        let seed: [u8; 32] = case.hex("seed").try_into().unwrap();
        let (i, j) = (case.u64("i") as u32, case.u64("j"));
        assert_eq!(key_element(&seed, i, j), rq(case.ring("element")), "element ({i}, {j})");
        let t = case.words("pp_tag");
        let layout = super::lane::golden_layout(shape.m()).words();
        assert_eq!(case.words("pp_layout"), layout.iter().map(|&w| u64::from(w)).collect::<Vec<_>>(), "the golden run's layout words");
        assert_eq!(pp_tag(&shape, &ccs, &layout), Tag([fq(t[0]), fq(t[1])]));
        assert_eq!(shape.param_words().to_vec(), case.words("pp_params"));
    }
}

/// The key's rejection (`count_reject`) on a stream with 28 of its 84 words below q: coefficient
/// `t` is the `t`-th of them and 0 from 28 on, written over an element that held 7 everywhere.
/// Every golden element keeps 64 words, so only this case reaches the zeros.
#[test]
fn rejection_keeps_the_words_below_q_and_zeros_after() {
    let words: Vec<u64> = (0..84).map(|t| if t % 3 == 0 { t } else { Q + t % 59 }).collect();
    let mut element = Rq::from_coeffs([fq(7); D]);
    keep_words(&words, &mut element);
    let want: Vec<Fq> = (0..D as u64).map(|t| if t < 28 { fq(3 * t) } else { Fq::ZERO }).collect();
    assert_eq!(element.coeffs()[..], want[..]);
}

/// The pp digest: the pp schedule under `Hash` over golden's `ccsWords`, the golden run's `pp`
/// (`pp_laneFprimeIVC`'s digest).
#[test]
fn setup_json_pp_digest() {
    let run = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let (ccs, shape) = golden_shape(run);
    for case in &load_in(GOLDEN, "setup.json").cases {
        let seed: [u8; 32] = case.hex("seed").try_into().unwrap();
        let pp = case.words("pp");
        let layout = super::lane::golden_layout(shape.m()).words();
        assert_eq!(pp_digest(&shape, &seed, &ccs, &layout), PpDigest::from_words([fq(pp[0]), fq(pp[1]), fq(pp[2]), fq(pp[3])]));
        assert_eq!(pp, run.words("pp"));
    }
}

/// The circuit's `execute` from each golden step's input state is that step's `fresh_z`, with the
/// step's output state at columns 17–32.
#[test]
fn execute_gives_each_golden_fresh_z() {
    let circuit = poseidon2::circuit();
    for step in load_in(LANE_GOLDEN, "run.json").cases[0].list("steps") {
        let z = words(circuit.execute(&fqs(&step, "inputs"), &[]).unwrap().declassify(Reason::Export));
        assert_eq!(z, step.words("fresh_z"));
        assert_eq!(z[17..=32], step.words("outputs"));
    }
}

fn words(z: Vec<Fq>) -> Vec<u64> {
    z.iter().map(|x| x.get()).collect()
}

#[test]
fn rejection_preserves_order_across_the_first_ring_boundary() {
    let mut words: Vec<u64> = (0..D as u64 + 2).collect();
    for rejected in [0, D / 2, D - 1, D, D + 1] {
        words[rejected] = Q;
        let mut ring = Rq::ZERO;
        keep_words(&words, &mut ring);
        let expected: Vec<_> = words.iter().filter_map(|&w| Fq::from_canonical(w)).take(D).collect();
        assert_eq!(ring.coeffs().as_slice(), expected);
        words[rejected] = rejected as u64;
    }
}
