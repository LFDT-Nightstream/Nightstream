//! DR-014's public state: which CCSs exist, what a step with a state rejects, and that `w = 0` is
//! the step before it.

use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_hash::PatternOp;
use pgl_testvec::{LANE_GOLDEN, load_in};

use super::{fq, fqs, lane_acc_of, lane_ccs_of, pp_of, profile_of, r1cs_terms, rqs, shape_of};
use crate::folding::transcript::bundle::{Commitment, Reject};
use crate::circuit::ccs::{Ccs, CcsError, CcsSummary, Cell};
use crate::folding::{LaneAccumulator, LaneBundle, LaneKey, pattern_of, record_step, verify_lane};

/// Every state coordinate needs a column, `2w < cols` (Lean's `DeciderKey.two_w_lt`), so no
/// constructor builds a CCS or a summary with `2w ≥ cols`.
#[test]
fn two_w_at_least_cols_is_refused() {
    let none = || vec![Vec::new(); 3];
    assert!(Ccs::new(4, 4, none(), r1cs_terms(), 1).is_ok());
    assert_eq!(Ccs::new(4, 4, none(), r1cs_terms(), 2), Err(CcsError::StateWidth { w: 2, cols: 4 }));
    assert_eq!(CcsSummary::new(4, 4, none(), r1cs_terms(), 2), Err(CcsError::StateWidth { w: 2, cols: 4 }));
    assert_eq!(CcsSummary::new(4, 4, none(), r1cs_terms(), usize::MAX), Err(CcsError::StateWidth { w: usize::MAX, cols: 4 }));
    // An R1CS's state must fit its own columns, not the padding: five columns pad to eight, and a
    // state of width 3 would put output coordinates at columns 5 and 6, which the caller cannot
    // assign and no cell reads.
    assert_eq!(Ccs::from_r1cs(Vec::new(), Vec::new(), Vec::new(), 3, 3, 2), Err(CcsError::StateWidth { w: 2, cols: 3 }));
    assert_eq!(Ccs::from_r1cs(Vec::new(), Vec::new(), Vec::new(), 3, 5, 3), Err(CcsError::StateWidth { w: 3, cols: 5 }));
    assert!(Ccs::from_r1cs(Vec::new(), Vec::new(), Vec::new(), 3, 5, 2).is_ok());
}

/// DR-015's sum-check reads a row and a witness entry at one position, so a CCS of `n ≠ m` is
/// padded to the larger with zero rows or columns (the port's decision 8): its summary, its
/// `ccsWords` and its witness are square, and the caller still supplies its own `cols` values.
#[test]
fn a_non_square_ccs_is_padded_to_a_square() {
    let cell = |row, col| Cell { row, col, val: Fq::ONE };
    let wide = Ccs::new(2, 8, vec![vec![cell(1, 7)], Vec::new(), Vec::new()], r1cs_terms(), 0).unwrap();
    let tall = Ccs::new(8, 2, vec![vec![cell(7, 1)], Vec::new(), Vec::new()], r1cs_terms(), 0).unwrap();
    for (ccs, cols) in [(&wide, 8), (&tall, 2)] {
        assert_eq!(ccs.summary().log_size(), 3);
        assert_eq!(ccs.words().take(2).collect::<Vec<_>>(), [fq(8), fq(8)]);
        assert_eq!(ccs.assignment_len(), cols);
    }
    let r1cs = Ccs::from_r1cs(vec![cell(2, 4)], Vec::new(), Vec::new(), 3, 5, 0).unwrap();
    assert_eq!((r1cs.summary().log_size(), r1cs.assignment_len()), (3, 5));
}

/// The summary keeps each matrix's cells in columns `1..=2w`, in order, and a light client's
/// summary may hold no other cell.
#[test]
fn the_summary_holds_the_public_cells() {
    let cell = |row, col| Cell { row, col, val: Fq::ONE };
    let a = vec![cell(0, 0), cell(1, 2), cell(0, 3), cell(1, 1)];
    let ccs = Ccs::new(4, 4, vec![a, Vec::new(), vec![cell(2, 1)]], r1cs_terms(), 1).unwrap();
    assert_eq!(ccs.summary().public_cells(), &[vec![cell(1, 2), cell(1, 1)], Vec::new(), vec![cell(2, 1)]]);
    for col in [0, 3] {
        let public = vec![vec![cell(0, col)], Vec::new(), Vec::new()];
        assert_eq!(CcsSummary::new(4, 4, public, r1cs_terms(), 1), Err(CcsError::CellOutOfRange { matrix: 0, cell: 0 }));
    }
}

/// Golden's step at fold index 1 verifies from step 0's output state, and fails the final check,
/// the one check that can fail, when either half of its state changes, since the state enters the
/// statement before α. A state of another length is a shape error.
#[test]
fn golden_step_one_rejects_a_changed_state_at_the_final_check() {
    let run = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let key = LaneKey::new(lane_ccs_of(run).summary().clone(), &profile_of(run), pp_of(run)).unwrap();
    let step = &run.list("steps")[1];
    let acc = LaneAccumulator::new(&key, step.u64("index") as u32, lane_acc_of(&step.sub("acc"))).unwrap();
    let fresh = Commitment::new(&key, rqs(step, "fresh_cm")).unwrap();
    let bundle = |output: Vec<Fq>| LaneBundle::new(output, fresh.clone(), step.hex("proof"));
    let (input, output) = (fqs(step, "inputs"), fqs(step, "outputs"));
    assert_eq!(input, fqs(&run.list("steps")[0], "outputs"));

    let next = verify_lane(&key, &acc, &input, &bundle(output.clone())).expect("golden's step verifies");
    assert_eq!(next.instance(), &lane_acc_of(&step.sub("next_acc")));

    let bumped = |s: &[Fq]| {
        let mut s = s.to_vec();
        s[0] += Fq::ONE;
        s
    };
    assert_eq!(verify_lane(&key, &acc, &bumped(&input), &bundle(output.clone())), Err(Reject::FinalCheck));
    assert_eq!(verify_lane(&key, &acc, &input, &bundle(bumped(&output))), Err(Reject::FinalCheck));
    assert_eq!(verify_lane(&key, &acc, &input[1..], &bundle(output.clone())), Err(Reject::StateShape));
    assert_eq!(verify_lane(&key, &acc, &input, &bundle([&output[..], &[Fq::ZERO]].concat())), Err(Reject::StateShape));
}

/// `w = 0` is the step before DR-014: golden's CCS at width 0 has golden's words without the
/// trailing `w`, and golden's step pattern without the `pgl/state` absorb of `2w` elements.
#[test]
fn zero_width_keeps_the_old_words_and_pattern() {
    let run = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let ccs = lane_ccs_of(run);
    let s = ccs.summary();
    let flat = Ccs::unpadded(1 << s.log_rows(), 1 << s.log_cols(), ccs.matrices().to_vec(), s.terms().to_vec(), 0).unwrap();
    assert_eq!(ccs.words().collect::<Vec<_>>(), flat.words().chain([fq(16)]).collect::<Vec<_>>());

    let mut pattern = pattern_of(&record_step(&shape_of(run, s)));
    assert_eq!(pattern.remove(4), PatternOp::Absorb { label: b"pgl/state", elems: 32 });
    assert_eq!(pattern_of(&record_step(&shape_of(run, flat.summary()))), pattern);
}
