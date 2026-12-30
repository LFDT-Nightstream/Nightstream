//! The step builder as a caller sees it, through the public API: steps of a circuit of rows
//! `a·b + s^7 = c` built with it prove on the vector's states and pass the step verifier and the
//! final check, and `finish` and `execute` refuse what they must.

use pgl_testvec::{Case, LANE_RUN, load_in};
use protogalattice::{
    BuildError, CcsSummary, Cpu, ExecuteError, Fq, KeySpec, LaneAccumulator, LaneKey, LaneRunState, LaneSetup, Layout, Pow7, PpDigest, Profile, Row, Secret, StepBuilder,
    StepCircuit, decide_lane, prove_lane, verify_lane,
};

fn fqs(case: &Case, key: &str) -> Vec<Fq> {
    case.words(key).into_iter().map(|v| Fq::from_canonical(v).expect("canonical")).collect()
}

/// `f x = x⁴ + x³ + x` on a state of width 1: `t = x·x`, `u = t·(x + t)`, output `u + x`.
fn quartic() -> StepCircuit {
    let mut b = StepBuilder::new(Row, 1, 0);
    let x = b.input_state()[0];
    let t = b.square(x);
    let u = b.mul(t, x + t);
    b.finish(&[u + x]).expect("a well-formed step")
}

/// The whole caller path on `state_three_steps`' states. That case runs `f` on its own
/// hand-written CCS. The builder's CCS for `f` has its own columns, one for the square and one for
/// the product: 3 rows and 5 columns, padded to a square of 8, not that CCS's 4 columns. The chain
/// is the same: each step, `execute` on the current state and `prove_lane` on v1's layout of the 8
/// columns on 8 elements give the vector's output state, the bundle passes the step verifier under
/// a key a light client builds from the CCS's summary with its rows on the 512 lanes, the profile
/// and the pp digest it derives from a seed, and the last accumulator passes the final check.
#[test]
fn row_steps_prove_and_verify_from_the_vector_states() {
    let case = load_in(LANE_RUN, "run.json").cases.into_iter().find(|c| c.str("label") == "state_three_steps").expect("the case");
    let circuit = quartic();
    let (seed, m) = ([7; 32], 8);
    let profile = Profile::V1.with_kappa(2);
    let s = circuit.ccs().summary();
    let layout = Layout::from_spans(1 << s.log_cols(), m, 41, 1 << s.log_cols(), &[]).unwrap();
    let lanes = CcsSummary::unpadded(64 * m, 1 << s.log_cols(), s.public_cells().to_vec(), s.terms().to_vec(), s.state_width() as usize).unwrap();
    let key = LaneKey::new(lanes, &profile, PpDigest::derive_lane(circuit.ccs(), &layout, &profile, &seed).unwrap()).unwrap();
    let setup = LaneSetup::new(circuit.ccs().clone(), layout, profile, KeySpec::Seed(seed)).unwrap();
    assert_eq!(&key, setup.verifier_key(), "the light client's key is the setup's");
    let cpu = Cpu::default();
    let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
    let mut acc = LaneAccumulator::initial(&key);
    for step in case.list("steps") {
        let input = fqs(&step, "inputs");
        let bundle = prove_lane(&setup, &cpu, &mut state, circuit.execute(&input, &[]).unwrap()).unwrap();
        assert_eq!(bundle.output_state(), fqs(&step, "outputs"));
        acc = verify_lane(&key, &acc, &input, &bundle).unwrap();
        assert_eq!(&acc, state.accumulator());
    }
    let bound = key.shape().norm_bound(acc.index());
    assert!(decide_lane(&setup, &cpu, &state, bound).unwrap());
}

/// `pow7` and `mul` in one step: `y = (x + 1)^7`, then `x·y`, each in one row. The step asserts
/// the value at `x = 3`, so `execute` passes there and nowhere else.
#[test]
fn pow7_gives_the_seventh_power() {
    let mut b = StepBuilder::new(Row, 1, 0);
    let x = b.input_state()[0];
    let y = b.pow7(x + Fq::ONE);
    let v = b.mul(x, y);
    b.assert_eq(v, Fq::reduce(3) * Fq::reduce(4u64.pow(7)));
    let circuit = b.finish(&[v.into()]).expect("a well-formed step");
    assert_eq!(circuit.ccs().summary().degree(), 7);
    assert!(circuit.execute(&[Fq::reduce(3)], &[]).is_ok());
    assert_eq!(circuit.execute(&[Fq::reduce(2)], &[]).unwrap_err(), ExecuteError::Unsatisfied);
}

/// An output column is read by its own row unless the output's form cancels it, which needs a form
/// that reads the output column. No builder hands one out, so a column from elsewhere is refused.
#[test]
fn finish_refuses_an_output_that_would_cancel_its_column() {
    let output_column = StepBuilder::new(Row, 2, 0).input_state()[1];
    let mut b = StepBuilder::new(Row, 1, 0);
    let x = b.input_state()[0];
    let y = b.square(x);
    assert_eq!(b.finish(&[y - output_column]).unwrap_err(), BuildError::ForeignColumn { col: 2 });
}

#[test]
fn finish_refuses_a_wrong_number_of_outputs() {
    let b = StepBuilder::new(Pow7, 1, 0);
    let x = b.input_state()[0];
    assert_eq!(b.finish(&[x.into(), x.into()]).unwrap_err(), BuildError::OutputCount { expected: 1, found: 2 });
}

#[test]
fn execute_refuses_wrong_lengths() {
    let circuit = quartic();
    assert_eq!(circuit.execute(&[], &[]).unwrap_err(), ExecuteError::InputStateLength { expected: 1, found: 0 });
    assert_eq!(
        circuit.execute(&[Fq::ONE], &[Secret::new(Fq::ONE)]).unwrap_err(),
        ExecuteError::PrivateInputsLength { expected: 0, found: 1 }
    );
}

/// A row no assignment satisfies, and an assertion that one private input breaks.
#[test]
fn execute_fails_on_a_row_its_assignment_misses() {
    let mut b = StepBuilder::new(Pow7, 1, 0);
    let x = b.input_state()[0];
    b.assert_eq(Fq::ONE, Fq::ZERO);
    let contradiction = b.finish(&[x.into()]).unwrap();
    assert_eq!(contradiction.execute(&[Fq::ONE], &[]).unwrap_err(), ExecuteError::Unsatisfied);

    let mut b = StepBuilder::new(Row, 1, 1);
    let (x, bit) = (b.input_state()[0], b.private_inputs()[0]);
    let square = b.square(bit);
    b.assert_eq(square, bit);
    let step = b.finish(&[x + bit]).unwrap();
    assert!(step.execute(&[Fq::ONE], &[Secret::new(Fq::ONE)]).is_ok());
    assert_eq!(step.execute(&[Fq::ONE], &[Secret::new(Fq::reduce(2))]).unwrap_err(), ExecuteError::Unsatisfied);
}

/// The R1CS importer must preserve each equation in the native recursive row shape,
/// including zero products where either factor can be zero.
#[test]
fn product_assertions_preserve_r1cs_acceptance() {
    let mut builder = StepBuilder::new(Row, 1, 3);
    let [a, b, c]: [_; 3] = builder.private_inputs().try_into().unwrap();
    builder.assert_mul(a, b, c);
    let state = builder.input_state()[0];
    let circuit = builder.finish(&[state.into()]).unwrap();
    for a in [0, 1, 4] {
        for b in [0, 1, 7] {
            for c in [0, 1, 4, 7, 28, 29] {
                let witness = [a, b, c].map(|w| Secret::new(Fq::reduce(w)));
                assert_eq!(circuit.execute(&[Fq::ONE], &witness).is_ok(), a * b == c);
            }
        }
    }
}

#[test]
fn product_assertions_handle_constants_squares_and_zero() {
    // Indices in [0, 2, a, b, c] select both the linear forms and their assigned values.
    for [left, right, out] in [[2, 3, 0], [2, 2, 4], [1, 3, 4], [2, 1, 4]] {
        let mut builder = StepBuilder::new(Row, 1, 3);
        let [a, b, c]: [_; 3] = builder.private_inputs().try_into().unwrap();
        let forms: [protogalattice::Affine; 5] = [Fq::ZERO.into(), Fq::reduce(2).into(), a.into(), b.into(), c.into()];
        builder.assert_mul(forms[left].clone(), forms[right].clone(), forms[out].clone());
        let state = builder.input_state()[0];
        let circuit = builder.finish(&[state.into()]).unwrap();
        for a in [0, 1, 2] {
            for b in [0, 1, 2] {
                for c in [0, 1, 2, 4] {
                    let values = [0, 2, a, b, c];
                    let inputs = [a, b, c].map(|x| Secret::new(Fq::reduce(x)));
                    assert_eq!(circuit.execute(&[Fq::ONE], &inputs).is_ok(), values[left] * values[right] == values[out]);
                }
            }
        }
    }
}

#[test]
fn seventh_power_assertion_checks_the_supplied_output() {
    let mut builder = StepBuilder::new(Row, 1, 1);
    let x = builder.input_state()[0];
    let y = builder.private_inputs()[0];
    builder.assert_pow7(x + Fq::ONE, y);
    let circuit = builder.finish(&[x.into()]).unwrap();
    assert!(circuit.execute(&[Fq::ONE], &[Secret::new(Fq::reduce(128))]).is_ok());
    assert_eq!(circuit.execute(&[Fq::ONE], &[Secret::new(Fq::reduce(127))]).unwrap_err(), ExecuteError::Unsatisfied);
}

#[test]
fn gates_after_assertions_use_their_own_cells_and_all_assertions_are_checked() {
    for gap in [1, 63, 64, 65, 1024] {
        let mut b = StepBuilder::new(Row, 1, 1);
        let x = b.input_state()[0];
        let claimed = b.private_inputs()[0];
        let square = b.square(x);
        for _ in 0..gap {
            b.assert_mul(x, x, claimed);
        }
        let cube = b.mul(square, x);
        b.assert_eq(cube, Fq::reduce(27));
        let circuit = b.finish(&[cube.into()]).unwrap();
        let run = |value| circuit.execute(&[Fq::reduce(3)], &[Secret::new(Fq::reduce(value))]);
        assert!(run(9).is_ok());
        assert_eq!(run(8).unwrap_err(), ExecuteError::Unsatisfied);
    }
}
