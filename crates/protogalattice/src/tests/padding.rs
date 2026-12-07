//! The witness's padding: the elements past those the assignment's columns reach, where an honest
//! witness is zero, and the rows past them. The prover's kernels pass over the elements when the
//! way a witness was made says they are zero, and the verifier passes over the entries that are
//! zero. These tests put a value there. The prover must fold it and open it, and the verifier must
//! open it or refuse it as the commitment says, so neither takes the padding for zero on trust.

use std::vec;
use std::vec::Vec;

use pgl_arith::{Fq, Rq, codec};

use super::lane_ivc::{TINY, tiny};
use super::r1cs_terms;
use crate::support::backend::{Assignment, Cpu, Reason, SecretVec, Witness};
use crate::circuit::ccs::{Ccs, Cell};
use crate::circuit::apps::counter;
use crate::folding::{LaneAccInstance, LaneAccumulator, LaneRunState, LaneSetup, Layout, claims, decide_lane, lane_decide, prove_lane, stack};
use crate::lifecycle::{IvcReject, LaneFinalProof, LaneIvc, LaneIvcKey, verify_lane_ivc};
use crate::support::prover::ProveError;
use crate::support::commitment::{KeySpec, commit};

/// `ccs` on v1's layout of its columns, 41 lanes each in column order, on `m` elements under κ = 2.
fn setup(ccs: Ccs, m: usize) -> LaneSetup {
    let cols = 1 << ccs.summary().log_cols();
    let layout = Layout::from_spans(cols, m, 41, cols, &[]).expect("41 lanes a column");
    LaneSetup::new(ccs, layout, TINY, KeySpec::Seed([1; 32])).expect("a setup")
}

/// `z_1 · z_2 = z_3` on an assignment of 5 values, of 8 columns on 8 elements, so the assignment's
/// 164 lanes reach elements 0 to 2 and elements 3 to 7 are padding.
fn product() -> LaneSetup {
    let cell = |col| vec![Cell { row: 0, col, val: Fq::ONE }];
    setup(Ccs::from_r1cs(cell(1), cell(2), cell(3), 1, 5, 0).expect("an R1CS"), 8)
}

fn assignment() -> Assignment {
    SecretVec::new([1, 3, 5, 15, 7].map(Fq::reduce).to_vec())
}

fn witness(state: &LaneRunState, m: usize) -> Vec<Rq> {
    Witness::from_bytes(&state.export_witness().expect("exports"), m).expect("reads back").declassify(Reason::Export)
}

/// A caller cannot fill the padding, and an honest run leaves it zero. A witness uploaded with a
/// value there, under the accumulator that commits to it, is opened by both final checks and
/// folded whole by the next step, whose proof passes the step verifier inside `prove_lane`. A
/// prover that took an uploaded witness's padding for zero would fail its first round's sum.
#[test]
fn the_prover_folds_an_uploaded_witness_past_the_assignment() {
    let setup = product();
    let (key, cpu) = (setup.verifier_key(), Cpu::default());
    let shape = key.shape();
    let (m, live) = (shape.m(), setup.live_elements());
    assert_eq!((m, setup.assignment_len(), live), (8, 5, 3), "five elements of padding");

    let mut state = LaneRunState::initial(&setup, &cpu).expect("the run starts");
    let filled = prove_lane(&setup, &cpu, &mut state, SecretVec::new(vec![Fq::ONE; m]));
    assert_eq!(filled.err(), Some(ProveError::AssignmentLength { expected: 5, found: m }), "an assignment that reaches into the padding");
    for _ in 0..2 {
        prove_lane(&setup, &cpu, &mut state, assignment()).expect("an honest step");
    }
    let mut w = witness(&state, m);
    assert!(w[live..].iter().all(|x| *x == Rq::ZERO), "an honest run's witness is zero past the assignment's elements");
    assert_eq!(decide_lane(&setup, &cpu, &state, shape.norm_bound(2)), Ok(true), "the honest run's final check");

    // The same accumulator for the witness with one more entry, in the padding: `cm` and `Ŷ`, the
    // stack of its claims at `r` under the accumulator's multipliers, move.
    w[m - 1] = Rq::ONE;
    let honest = state.accumulator();
    let i = honest.instance();
    let x = claims(&setup, i.u(), |j| w[j], i.r(), 1);
    let y = stack(&i.multipliers(), &x).to_vec();
    let moved = LaneAccInstance::new(commit(setup.key(), |j| w[j]), i.r().to_vec(), i.generators().clone(), y, i.beta().to_vec(), *i.e(), *i.u());
    assert!(lane_decide(&setup, &moved, &w, shape.norm_bound(2)), "the verifier opens a witness that is nonzero in the padding");
    assert!(!lane_decide(&setup, i, &w, shape.norm_bound(2)), "and refuses it under the commitment without that entry");

    let moved = LaneAccumulator::new(key, honest.index(), moved).expect("an accumulator");
    let mut resumed = LaneRunState::resume(&setup, &cpu, moved, Witness::new(w)).expect("the state resumes");
    assert_eq!(decide_lane(&setup, &cpu, &resumed, shape.norm_bound(2)), Ok(true), "the prover's final check opens it");
    prove_lane(&setup, &cpu, &mut resumed, assignment()).expect("the step folds every entry of an uploaded witness");
    let next = witness(&resumed, m);
    assert_eq!(next[m - 1], Rq::ONE, "the fold keeps the entry");
    assert_eq!(decide_lane(&setup, &cpu, &resumed, shape.norm_bound(3)), Ok(true), "the prover's final check after the fold");
    assert!(lane_decide(&setup, resumed.accumulator().instance(), &next, shape.norm_bound(3)), "and the verifier's");
}

/// Six rows `z_1 · 1 = z_1` on an assignment of 3 values, of 4 columns on 4 elements. The
/// assignment's 82 lanes reach elements 0 and 1, and rows 128, 192, 250 and 255, in elements 2 and
/// 3's lanes, hold cells,
/// so `M_l z` and the accumulator's matrix claims are not zero there. Each step's proof passes the
/// step verifier inside `prove_lane`, and the run passes its final check. A sum-check that stopped
/// at the assignment's elements would fail its round sums.
#[test]
fn the_sum_check_reads_the_rows_past_the_assignment() {
    let rows = |col| [0, 64, 128, 192, 250, 255].map(|row| Cell { row, col, val: Fq::ONE }).to_vec();
    let ccs = Ccs::unpadded(256, 4, vec![rows(1), rows(0), rows(1)], r1cs_terms(), 0).expect("a CCS").with_assignment_len(3);
    let setup = setup(ccs, 4);
    let (shape, cpu) = (setup.verifier_key().shape(), Cpu::default());
    assert_eq!((shape.m(), setup.live_elements(), setup.used_rows()), (4, 2, 256), "rows past the assignment's elements");

    let mut state = LaneRunState::initial(&setup, &cpu).expect("the run starts");
    for k in 0..3 {
        prove_lane(&setup, &cpu, &mut state, SecretVec::new([1, 3 + k, 9].map(Fq::reduce).to_vec())).expect("an honest step");
    }
    assert_eq!(decide_lane(&setup, &cpu, &state, shape.norm_bound(3)), Ok(true), "the run's final check");
}

/// An assembly's assignment is the columns it fills, and an honest final proof's witness is zero
/// past the elements they reach, so the proof carries the witness up to them and no further. A
/// proof one entry longer does not decode.
#[test]
fn the_final_proof_carries_no_padding() {
    let (assembly, setup) = tiny(counter::circuit());
    let (m, live) = (setup.verifier_key().shape().m(), setup.live_elements());
    assert_eq!(setup.assignment_len(), assembly.to_ccs().assignment_len(), "an assignment fills the assembly's columns");
    assert!(live < m, "and leaves padding");

    let cpu = Cpu::default();
    let (z0, z2) = ([Fq::ZERO; 4], [Fq::reduce(2); 4]);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    ivc.step(&[]).expect("step 0");
    ivc.step(&[]).expect("step 1");
    let proof = ivc.finish().expect("the final fold").expect("a proof");
    let bytes = proof.to_bytes();
    let key = LaneIvcKey::new(assembly, [1; 32]);
    assert_eq!(verify_lane_ivc(&key, 2, &z0, &z2, Some(&bytes)), Ok(()), "two honest steps");
    assert_eq!(proof.witness().len(), live, "the witness's entries are the elements the assignment reaches");
    assert_eq!(LaneFinalProof::from_bytes(&key, 2, &bytes).map(|p| p.to_bytes().len()), Ok(bytes.len()));
    let longer = [&bytes[..], &[0; codec::RQ_BYTES]].concat();
    assert_eq!(verify_lane_ivc(&key, 2, &z0, &z2, Some(&longer)), Err(IvcReject::Encoding), "one entry of padding");
}

#[test]
fn an_implicit_zero_witness_exports_its_full_length() {
    use crate::support::backend::Backend;
    let cpu = Cpu::default();
    for length in [0, 1, 16, 33] {
        let zeros = cpu.zero_witness(length).unwrap();
        let expected = vec![Rq::ZERO; length];
        let mut read = Vec::new();
        zeros.read(&mut |chunk| read.extend(chunk.iter().map(|x| x.declassify(Reason::Export)))).unwrap();
        assert_eq!(read, expected);
        assert_eq!(zeros.download().unwrap().declassify(Reason::Export), expected);
        assert_eq!(zeros.into_host().unwrap().declassify(Reason::Export), expected);
    }
}
