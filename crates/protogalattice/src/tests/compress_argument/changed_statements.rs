//! A changed accumulator, fresh instance, step count, key or order of the runs is refused.

use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq, Rq};

use super::{Rng, accepts, assignment, fixture, honest, pinned, prove_runs, resident, satisfied, toy_setup, witness_within};
use crate::tests::compress::small_key;
use crate::backend::{Cpu, Secret};
use crate::compress::akita::SCHEDULES;
use crate::compress::key::LANE_VARS;
use crate::compress::{self, CompressError, ProverKey, Run, RunWitness, VerificationKey};
use crate::folding::{LaneAccInstance, LaneGenerators, claims};
use crate::prover::LaneFresh;

/// Run 0's accumulator changed by `change`: its commitment, its point, its generators, `e` or `u`.
fn with_accumulator(change: impl Fn(&mut [Rq], &mut Vec<E>, &mut Vec<E>, &mut E, &mut Rq, &mut Rq)) -> LaneAccInstance {
    let a = &fixture().toys[0].running;
    let g = a.generators();
    let (mut cm, mut r, mut lam, mut mu0, mut e, mut u) = (a.cm().to_vec(), a.r().to_vec(), g.lam().to_vec(), g.mu0(), *a.e(), *a.u());
    change(&mut cm, &mut r, &mut lam, &mut mu0, &mut e, &mut u);
    LaneAccInstance::new(cm, r, LaneGenerators::new(lam, mu0, g.k().to_vec()), a.y().to_vec(), a.beta().to_vec(), e, u)
}

#[test]
fn another_accumulator_fresh_instance_steps_or_order_of_the_runs_is_refused() {
    let f = fixture();
    let toy = &f.toys[0];
    let one = Rq::constant(Fq::ONE);
    let accumulators = [
        ("the commitment", with_accumulator(|cm, _, _, _, _, _| cm[3] += one)),
        ("the point's r_lo", with_accumulator(|_, r, _, _, _, _| r[2] += E::ONE)),
        ("the point's r_hi", with_accumulator(|_, r, _, _, _, _| r[LANE_VARS + 2] += E::ONE)),
        ("λ⃗", with_accumulator(|_, _, lam, _, _, _| lam[0] += E::ONE)),
        ("μ_0", with_accumulator(|_, _, _, mu0, _, _| *mu0 += E::ONE)),
        ("the relaxation's e", with_accumulator(|_, _, _, _, e, _| *e += one)),
        ("the slack u", with_accumulator(|_, _, _, _, _, u| *u += one)),
    ];
    for (name, accumulator) in &accumulators {
        let runs = [Run::of_setup(&f.setups[0], toy.steps, accumulator, &toy.fresh, &toy.state).expect("a run"), f.run(1)];
        assert!(accepts(&runs, honest()).is_err(), "{name} changed");
    }
    let mut fresh = toy.fresh.clone();
    fresh[5] += one;
    let mut state = toy.state.clone();
    state[3] += Fq::ONE;
    for (name, fresh, state) in [("u_n's commitment", &fresh, &toy.state), ("u_n's public state", &toy.fresh, &state)] {
        let runs = [Run::of_setup(&f.setups[0], toy.steps, &toy.running, fresh, state).expect("a run"), f.run(1)];
        assert!(accepts(&runs, honest()).is_err(), "{name} changed");
    }
    for steps in [3, 4] {
        let runs = [Run::of_setup(&f.setups[0], steps, &toy.running, &toy.fresh, &toy.state).expect("a run"), f.run(1)];
        assert!(accepts(&runs, honest()).is_err(), "{steps} steps");
    }
    assert!(accepts(&f.runs(&[1, 0]), honest()).is_err(), "the runs swapped");
    let mut swapped = honest().clone();
    swapped.named.swap(0, 1);
    assert!(accepts(&f.runs(&[0, 1]), &swapped).is_err(), "the running claims' named values swapped");
    assert!(accepts(&f.runs(&[0]), honest()).is_err(), "one run fewer");
    assert!(accepts(&f.runs(&[0, 1, 2]), honest()).is_err(), "one run more");
}

#[test]
fn a_witness_above_its_bound_gives_no_accepted_argument() {
    let f = fixture();
    let setup = &f.setups[0];
    let toy = &f.toys[0];
    let bound = setup.verifier_key().shape().norm_bound(1);
    let mut rng = Rng(9);
    let mut witness = witness_within(bound, &mut rng);
    witness[5] = Rq::constant(Fq::reduce(bound + 1));
    let running = satisfied(setup, &witness, &mut rng);
    let carried: Vec<Secret<Rq>> = claims(setup, running.u(), |j| witness.get(j).copied().unwrap_or(Rq::ZERO), running.r(), 1).into_iter().map(Secret::new).collect();
    let cpu = Cpu::default();
    let held = resident(&witness);
    let proof_of = |steps: u32| {
        let runs = [Run::of_setup(setup, steps, &running, &toy.fresh, &toy.state).expect("a run")];
        let witnesses = vec![RunWitness { running: Some((&*held, &carried[..])), instance: f.fresh(0, &cpu) }];
        let proof = compress::prove(small_key(), &runs, witnesses).expect("the prover does not check the bound");
        accepts(&runs, &proof)
    };
    assert!(proof_of(2).is_err(), "a cell at bound + 1");
    proof_of(3).expect("the same witness within the bound of 2 folds");
}

/// A last fresh instance outside its relation gives no argument: the fresh sum-check's first round
/// does not sum to 0, on a row that fails or on a column that does not fit its span.
#[test]
fn a_fresh_instance_outside_its_relation_gives_no_argument() {
    let f = fixture();
    let toy = &f.toys[3];
    let setup = &f.setups[toy.setup];
    let cpu = Cpu::default();
    for (name, column, value) in [("a value that breaks a row", 9, toy.z[9] + Fq::ONE), ("a value beyond its span", 9, Fq::reduce(1 << 40))] {
        let mut z = toy.z.clone();
        z[column] = value;
        let (instance, fresh) = LaneFresh::new(setup, &cpu, assignment(&z)).expect("the commitment does not check the relation");
        let public = instance.public().to_vec();
        let mut runs = f.runs(&[3]);
        runs.push(Run::of_setup(setup, 1, &toy.running, fresh.elements(), &public).expect("a run"));
        let witnesses = vec![RunWitness { running: None, instance: f.fresh(3, &cpu) }, RunWitness { running: None, instance }];
        assert_eq!(compress::prove(small_key(), &runs, witnesses), Err(CompressError::Statement("a run's last fresh instance is not in its relation")), "{name}");
    }
}

#[test]
fn another_key_is_refused() {
    let f = fixture();
    let runs = f.runs(&[0, 1]);
    let v1 = VerificationKey::from_bytes(SCHEDULES[1].key).expect("v1's pinned key");
    assert!(compress::verifier::verify(&v1, &runs, honest()).is_err(), "v1's key");
    assert_eq!(compress::verify(pinned(), &runs, honest()), Err(CompressError::Key("the key does not have v1's 2^19 blocks")), "the API refuses the tests' pin");
    let seed = [7; 32];
    let other = ProverKey::new(&seed, SCHEDULES[0].blocks()).expect("a key of another seed");
    assert_eq!(prove_runs(&other, &runs, &[0, 1]), Err(CompressError::Statement("a run's key is not of the prover key's seed")));
    let (setup, z) = toy_setup(1, seed);
    let cpu = Cpu::default();
    let (instance, fresh) = LaneFresh::new(&setup, &cpu, assignment(&z)).expect("the last fresh instance");
    let zero = LaneAccInstance::zero(setup.verifier_key().shape());
    let public = instance.public().to_vec();
    let runs = [Run::of_setup(&setup, 1, &zero, fresh.elements(), &public).expect("a run")];
    let proof = compress::prove(&other, &runs, vec![RunWitness { running: None, instance }]).expect("a proof under the other seed's key");
    assert_eq!(accepts(&runs, &proof), Err(CompressError::Statement("a run's key is not of the pinned key's seed")));
}
