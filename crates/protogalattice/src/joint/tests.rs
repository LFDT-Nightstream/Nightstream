use alloc::vec;
use alloc::vec::Vec;

use super::prove::{Execution, Prover, Step, Trace};
use super::{
    Circuit, Claim, Error, Fq, JointMemoryShape, MemoryGeometry, Package, Setup, Start, Verifier,
};
use crate::MemoryOperation;
use crate::compress::{CompressError, key::SEED};

pub(super) fn setup() -> Setup {
    let meta = pgl_testvec::lane_package_meta();
    let (ccs, witness, inputs) = pgl_testvec::circuit_files(&meta);
    Setup::new(Package::from_bytes(&ccs, &witness, inputs).unwrap(), SEED)
}

const GEOMETRY: MemoryGeometry = MemoryGeometry {
    r: 0,
    mu: 0,
    w_ts: 8,
    b_ops: 1,
    b_scan: 1,
    n: 1,
    s_max: 64,
};

fn shape() -> JointMemoryShape {
    JointMemoryShape::new(&[10], 1, 1, 1, 1).unwrap()
}

pub(super) fn circuit(increment: u64) -> Circuit {
    Circuit::new(shape(), GEOMETRY, 1, |builder, state, input, ports| {
        builder.assert_eq(ports[0].active, input[0]);
        vec![state[0].clone() + ports[0].read.clone() + Fq::reduce(increment)]
    })
    .unwrap()
}

fn start(ram: u32, state: u64) -> Start {
    Start {
        ram: vec![ram],
        initial: vec![Fq::reduce(state)],
    }
}

pub(super) fn trace(ram: u32, state: u64, writes: &[(Option<u32>, u64)]) -> Trace {
    Trace {
        start: start(ram, state),
        steps: writes
            .iter()
            .map(|&(write, output)| Step {
                inputs: vec![Fq::reduce(u64::from(write.is_some()))],
                operations: vec![write.map_or(MemoryOperation::Pad, |value| {
                    MemoryOperation::Store { address: 1, value }
                })],
                final_state: vec![Fq::reduce(output)],
            })
            .collect(),
    }
}

fn claim(steps: u32, ram: u32, state: u64) -> Claim {
    Claim {
        steps,
        final_state: vec![Fq::reduce(state)],
        ram_commitment: shape().ram_commitment(&[ram]).unwrap(),
    }
}

#[test]
fn ordered_capture_and_registration_checks() {
    assert!(Execution::new(&[]).is_err());
    assert!(Execution::new(&[trace(3, 0, &[])]).is_err());
    for geometry in [
        MemoryGeometry {
            r: usize::MAX,
            ..GEOMETRY
        },
        MemoryGeometry { mu: 1, ..GEOMETRY },
        MemoryGeometry {
            b_ops: 2,
            ..GEOMETRY
        },
        MemoryGeometry { n: 0, ..GEOMETRY },
        MemoryGeometry {
            s_max: 0,
            ..GEOMETRY
        },
        MemoryGeometry {
            n: 2,
            s_max: usize::MAX,
            ..GEOMETRY
        },
    ] {
        assert!(Circuit::new(shape(), geometry, 1, |_, _, _, _| unreachable!()).is_err());
    }
    assert!(Circuit::new(shape(), GEOMETRY, 2, |_, _, _, _| unreachable!()).is_err());
}

#[test]
#[ignore = "release lane setup and direct compression"]
fn ordered_direct_and_preflight() {
    let setup = setup();
    let order = [0, 1];
    let circuits = vec![circuit(1), circuit(2)];
    assert!(Verifier::load(&setup, vec![]).is_err());
    let prover = Prover::load(&setup, circuits).unwrap();
    let verifier = Verifier::load(&setup, vec![circuit(1), circuit(2)]).unwrap();
    let traces = [trace(3, 10, &[(Some(4), 14)]), trace(8, 20, &[(None, 22)])];
    let execution = Execution::new(&traces).unwrap();
    assert!(prover.start(&[]).is_err());
    assert!(prover.start(&[0; 65]).is_err());
    assert!(prover.start(&[2]).is_err());
    let mut run = prover.start(&order).unwrap();
    assert!(run.compress().is_err());
    assert!(run.checkpoint().is_err());
    assert!(run.push(&Execution::new(&traces[..1]).unwrap()).is_err());
    let mut bad = traces.clone();
    bad[1].steps[0].operations[0] = MemoryOperation::Store {
        address: 0,
        value: 0,
    };
    assert!(run.push(&Execution::new(&bad).unwrap()).is_err());
    let stale = execution.segments(&run).unwrap().next().unwrap();
    run.push(&execution).unwrap();
    assert!(run.push(&stale).is_err());
    let mut too_long = traces.clone();
    too_long[0].steps = vec![too_long[0].steps[0].clone(); 64];
    assert!(run.push(&Execution::new(&too_long).unwrap()).is_err());
    let mut checkpoint = run.checkpoint().unwrap();
    checkpoint.lanes[0].1[4] ^= 1;
    assert!(matches!(
        prover.resume(&checkpoint),
        Err(Error::Ivc(crate::IvcError::Checkpoint))
    ));
    checkpoint.lanes[0].1[4] ^= 1;
    checkpoint.frames[1][0][0][0] += Fq::ONE;
    assert!(prover.resume(&checkpoint).is_err());
    checkpoint.frames[1][0][0][0] -= Fq::ONE;
    checkpoint.claims[0][1].steps = 2;
    assert!(prover.resume(&checkpoint).is_err());
    checkpoint.claims[0][1].steps = 1;
    let resumed = prover.resume(&checkpoint).unwrap();
    let proof = run.compress().unwrap();
    assert_eq!(proof.compressed[3], 17);
    assert_eq!(resumed.order(), order);
    assert_eq!(resumed.histories().unwrap(), run.histories().unwrap());
    assert_eq!(proof, resumed.compress().unwrap());
    let starts = [start(3, 10), start(8, 20)];
    verifier.verify(&order, &[&starts], &proof).unwrap();
    assert!(verifier.verify(&[1, 0], &[&starts], &proof).is_err());
    assert!(verifier.verify(&[0, 2], &[&starts], &proof).is_err());
    let claims = &proof.claims;
    assert_eq!(claims.as_slice(), [vec![claim(1, 4, 14), claim(1, 8, 22)]]);
    assert!(
        verifier
            .verify(&order, &[&starts, &starts], &proof)
            .is_err()
    );
    let mut changed = starts.clone();
    changed[0].ram[0] += 1;
    assert!(verifier.verify(&order, &[&changed], &proof).is_err());
    let mut altered = proof.clone();
    altered.claims[0][1].final_state[0] += Fq::ONE;
    assert!(verifier.verify(&order, &[&starts], &altered).is_err());
    let mut altered = proof.clone();
    altered.claims[0][0] = claim(1, 9, 14);
    assert!(verifier.verify(&order, &[&starts], &altered).is_err());
    let mut run = prover.start(&order).unwrap();
    let mut bad = traces.clone();
    bad[1].steps[0].final_state[0] += Fq::ONE;
    assert!(run.push(&Execution::new(&bad).unwrap()).is_err());
    assert_eq!(run.push(&execution), Err(Error::Failed));
    assert_eq!(run.compress(), Err(Error::Failed));
    assert!(matches!(run.checkpoint(), Err(Error::Failed)));
}

#[test]
#[ignore = "release compression layout"]
fn ordered_ninth_running_lane() {
    let setup = setup();
    let order = [0; 9];
    let prover = Prover::load(&setup, vec![circuit(1)]).unwrap();
    let traces = vec![trace(3, 0, &[(None, 1), (None, 2)]); 9];
    let execution = Execution::new(&traces).unwrap();
    let mut run = prover.start(&order).unwrap();
    assert!(matches!(
        run.push(&execution),
        Err(Error::Compression(CompressError::Layout(_)))
    ));
    assert!(execution.segments(&run).is_err());
    let one = vec![trace(3, 0, &[(None, 1)]); 9];
    run.push(&Execution::new(&one).unwrap()).unwrap();
    assert!(matches!(
        run.push(&Execution::new(&one).unwrap()),
        Err(Error::Compression(CompressError::Layout(_)))
    ));
}

#[test]
#[ignore = "release recursive folds and general compression"]
fn ordered_unequal_lengths_and_recovery() {
    let setup = setup();
    let order = [0, 0];
    let prover = Prover::load(&setup, vec![circuit(1)]).unwrap();
    let verifier = Verifier::load(&setup, vec![circuit(1)]).unwrap();
    let a = [
        trace(
            3,
            10,
            &[(Some(4), 14), (None, 15), (Some(6), 20), (Some(7), 27)],
        ),
        trace(8, 20, &[(None, 21), (Some(9), 30)]),
    ];
    let b = [
        trace(7, 27, &[(Some(5), 35)]),
        trace(1, 3, &[(Some(6), 5), (Some(2), 12)]),
    ];
    let starts_a = [start(3, 10), start(8, 20)];
    let starts_b = [start(7, 27), start(1, 3)];
    let expected = [
        vec![claim(4, 7, 27), claim(2, 9, 30)],
        vec![claim(1, 5, 35), claim(2, 2, 12)],
    ];
    let first = Execution::new(&a).unwrap();
    let second = Execution::new(&b).unwrap();
    let mut segmented = prover.start(&order).unwrap();
    let views = first.segments(&segmented).unwrap().collect::<Vec<_>>();
    assert_eq!(views.len(), 4);
    assert!(segmented.push(&views[1]).is_err());
    assert!(views[0].segments(&segmented).is_err());
    segmented.push(&views[0]).unwrap();
    assert!(segmented.push(&views[0]).is_err());
    assert!(segmented.push(&first).is_err());
    assert!(segmented.compress().is_err());
    let mut different = a.clone();
    different[1].start.ram[0] += 1;
    assert!(
        Execution::new(&different)
            .unwrap()
            .segments(&segmented)
            .is_err()
    );
    let mut shorter = a.clone();
    shorter[0].steps.pop();
    assert!(
        Execution::new(&shorter)
            .unwrap()
            .segments(&segmented)
            .is_err()
    );
    segmented = prover.resume(&segmented.checkpoint().unwrap()).unwrap();
    for segment in first.segments(&segmented).unwrap() {
        segmented.push(&segment).unwrap();
        segmented = prover.resume(&segmented.checkpoint().unwrap()).unwrap();
    }
    assert!(segmented.push(&views[0]).is_err());
    let prefix = segmented.compress().unwrap();
    verifier.verify(&order, &[&starts_a], &prefix).unwrap();
    assert_eq!(prefix.claims, expected[..1]);
    assert!(
        verifier
            .verify(&order, &[&starts_a, &starts_b], &prefix)
            .is_err()
    );
    for segment in second.segments(&segmented).unwrap() {
        segmented.push(&segment).unwrap();
        segmented = prover.resume(&segmented.checkpoint().unwrap()).unwrap();
    }
    let recovered = segmented.compress().unwrap();
    drop(segmented);
    assert_eq!(recovered.compressed[3], 15);
    verifier
        .verify(&order, &[&starts_a, &starts_b], &recovered)
        .unwrap();
    assert_eq!(recovered.claims, expected);
    assert!(
        verifier
            .verify(&order, &[&starts_b, &starts_a], &recovered)
            .is_err()
    );
    assert!(verifier.verify(&order, &[&starts_a], &recovered).is_err());
    let mut repartitioned = recovered.clone();
    repartitioned.claims[0][0].steps = 3;
    repartitioned.claims[1][0].steps = 2;
    assert!(
        verifier
            .verify(&order, &[&starts_a, &starts_b], &repartitioned)
            .is_err()
    );
    let mut reordered = recovered.clone();
    reordered.claims.swap(0, 1);
    assert!(
        verifier
            .verify(&order, &[&starts_b, &starts_a], &reordered)
            .is_err()
    );
    let mut whole = prover.start(&order).unwrap();
    whole.push(&first).unwrap();
    whole.push(&second).unwrap();
    assert_eq!(whole.compress().unwrap(), recovered);
}

#[test]
#[ignore = "release single lane and repeated identical execution"]
fn ordered_identical_executions() {
    let setup = setup();
    let order = [0];
    let prover = Prover::load(&setup, vec![circuit(0)]).unwrap();
    let verifier = Verifier::load(&setup, vec![circuit(0)]).unwrap();
    let capture = [trace(9, 5, &[(None, 5)])];
    let execution = Execution::new(&capture).unwrap();
    let mut run = prover.start(&order).unwrap();
    let stale = execution.segments(&run).unwrap().next().unwrap();
    run.push(&execution).unwrap();
    let checkpoint = run.checkpoint().unwrap();
    let prefix = run.compress().unwrap();
    let starts = [start(9, 5)];
    let expected = vec![claim(1, 9, 5)];
    verifier.verify(&order, &[&starts], &prefix).unwrap();
    assert_eq!(prefix.claims, core::slice::from_ref(&expected));
    assert!(
        verifier
            .verify(&order, &[&starts, &starts], &prefix)
            .is_err()
    );
    run.push(&execution).unwrap();
    let proof = run.compress().unwrap();
    verifier
        .verify(&order, &[&starts, &starts], &proof)
        .unwrap();
    assert_eq!(proof.claims, [expected.clone(), expected]);
    drop(run);
    let mut resumed = prover.resume(&checkpoint).unwrap();
    assert!(resumed.push(&stale).is_err());
    for segment in execution.segments(&resumed).unwrap() {
        resumed.push(&segment).unwrap();
    }
    assert_eq!(resumed.compress().unwrap(), proof);
}

#[test]
#[ignore = "release direct and folded compression for three positions"]
fn ordered_three_executions_keep_shared_positions_distinct() {
    let setup = setup();
    let order = [0, 0, 1];
    let mut prover = Prover::load(&setup, vec![circuit(1), circuit(2)]).unwrap();
    let verifier = Verifier::load(&setup, vec![circuit(1), circuit(2)]).unwrap();
    let starts = [start(3, 10), start(8, 20), start(5, 1)];
    let traces = [
        trace(3, 10, &[(Some(4), 14)]),
        trace(8, 20, &[(Some(9), 29)]),
        trace(5, 1, &[(None, 3)]),
    ];
    let expected = vec![claim(1, 4, 14), claim(1, 9, 29), claim(1, 5, 3)];
    let input = Execution::new(&traces).unwrap();
    let mut run = prover.start(&order).unwrap();
    run.push(&input).unwrap();
    let prefix = run.compress().unwrap();
    assert_eq!(prefix.compressed[3], 17);
    verifier.verify(&order, &[&starts], &prefix).unwrap();
    assert_eq!(prefix.claims, core::slice::from_ref(&expected));
    run.push(&input).unwrap();
    run.push(&input).unwrap();
    let mut proof = run.compress().unwrap();
    assert_eq!(proof.compressed[3], 15);
    verifier
        .verify(&order, &[&starts, &starts, &starts], &proof)
        .unwrap();
    assert_eq!(proof.claims, vec![expected; 3]);
    let batched = run.checkpoint().unwrap();
    drop(run);
    prover.set_thread_limit(1);
    let mut serial = prover.start(&order).unwrap();
    for _ in 0..3 {
        serial.push(&input).unwrap();
    }
    assert!(serial.checkpoint().unwrap().lanes == batched.lanes);

    let mut swapped = starts.clone();
    swapped.swap(0, 1);
    proof.claims[1].swap(0, 1);
    assert!(
        verifier
            .verify(&order, &[&starts, &swapped, &starts], &proof)
            .is_err()
    );
}
