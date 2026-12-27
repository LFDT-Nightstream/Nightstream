use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::{
    Affine, Cpu, ExecuteError, Fq, IvcError, JointMemoryShape, JointTransition, LaneAssembly,
    LaneIvc, LaneIvcKey, MemoryOperation, MemoryPort, MemoryWitness, Row, RunStatement, Secret,
    Span, StepBuilder, StepCircuit, Var, compress, compress_lane_ivc, verify_lane_ivc_compressed,
};

const ROM: [u32; 2] = [1, 0];
const INITIAL: [u32; 2] = [10, 20];

fn counters(shape: &JointMemoryShape, transition: JointTransition) -> StepCircuit {
    shape
        .circuit_with_transition(transition, counter_step)
        .unwrap()
}

fn counter_step(
    b: &mut StepBuilder<Row>,
    state: &[Affine],
    _: &[Var],
    ports: &[MemoryPort],
) -> Vec<Affine> {
    let [lookup, inc, pad, current, other] = ports else {
        unreachable!()
    };
    for port in [lookup, inc, current, other] {
        b.assert_eq(port.active, Fq::ONE);
    }
    b.assert_eq(pad.active, Fq::ZERO);
    b.assert_eq(lookup.is_ram, Fq::ZERO);
    b.assert_eq(lookup.local_address.clone(), state[0].clone());
    b.assert_eq(inc.store, Fq::ONE);
    b.assert_eq(inc.local_address.clone(), lookup.read.clone());
    b.assert_eq(inc.write.clone(), inc.read.clone() + Fq::ONE);
    for load in [current, other] {
        b.assert_eq(load.is_ram, Fq::ONE);
        b.assert_eq(load.store, Fq::ZERO);
    }
    b.assert_eq(current.local_address.clone(), lookup.read.clone());
    b.assert_eq(other.local_address.clone() + lookup.read.clone(), Fq::ONE);
    vec![
        Affine::from(Fq::ONE) - state[0].clone(),
        state[1].clone() + current.read.clone() + other.read.clone(),
    ]
}

fn app(n: u32) -> [Fq; 2] {
    [n % 2, 30 * n + n * (n + 1) / 2].map(|x| Fq::reduce(u64::from(x)))
}

fn witness(shape: &JointMemoryShape, n: u32, ram: &[u32]) -> MemoryWitness {
    let base = shape.rom().len();
    let selector = (n % 2) as usize;
    let i = shape.rom()[selector] as usize;
    let operations = [
        MemoryOperation::Read { address: selector },
        MemoryOperation::Store {
            address: base + i,
            value: ram[i] + 1,
        },
        MemoryOperation::Pad,
        MemoryOperation::Read { address: base + i },
        MemoryOperation::Read {
            address: base + 1 - i,
        },
    ];
    shape
        .public_witness(ram, &app(n), &[], &operations)
        .unwrap()
}

fn reference(file: &str) -> Vec<[Fq; 4]> {
    let data = pgl_testvec::load_json(file);
    let roots = data.as_array().unwrap();
    assert_eq!(roots.len(), 65);
    roots
        .iter()
        .map(|values| {
            assert_eq!(values.as_array().unwrap().len(), 4);
            core::array::from_fn(|i| Fq::from_canonical(values[i].as_u64().unwrap()).unwrap())
        })
        .collect()
}

#[test]
fn all_boundaries_match_lean() {
    check_boundaries(
        JointTransition::Boundary,
        "joint_memory.json",
        |s, ram, app| s.root(ram, app).unwrap(),
    );
    check_boundaries(
        JointTransition::CommittedBoundary,
        "joint_committed.json",
        |s, ram, app| s.committed_root(ram, app).unwrap(),
    );
}

#[test]
fn ordered_boundaries_match_lean() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let circuit = shape.ordered_circuit(counter_step).unwrap();
    let initial = shape.committed_root(&INITIAL, &app(0)).unwrap();
    let histories = pgl_testvec::load_json("joint_ordered.json");
    for history in histories.as_array().unwrap() {
        let lengths = history[0].as_array().unwrap();
        let links = history[1].as_array().unwrap();
        assert_eq!(lengths.len(), links.len());
        let mut state = [Fq::ZERO; 4];
        for (length, expected) in lengths.iter().zip(links) {
            let prior = state;
            let mut ram = INITIAL.to_vec();
            let steps = u32::try_from(length.as_u64().unwrap()).unwrap();
            for n in 0..steps {
                let mut w = witness(&shape, n, &ram);
                w.private_inputs
                    .extend(prior.into_iter().chain(initial).map(Secret::new));
                w.private_inputs
                    .extend((0..6).map(|j| Secret::new(Fq::reduce(u64::from((n >> j) & 1)))));
                let assignment = circuit.execute(&state, &w.private_inputs).unwrap();
                state = assignment.declassify(super::Reason::Export)[5..9]
                    .try_into()
                    .unwrap();
                ram = w.ram;
            }
            let terminal = shape.committed_root(&ram, &app(steps)).unwrap();
            assert_eq!(
                state,
                JointMemoryShape::ordered_link(prior, initial, steps, terminal)
            );
            assert_eq!(
                state.map(Fq::get),
                core::array::from_fn(|i| expected[i].as_u64().unwrap())
            );
        }
    }
}

fn check_boundaries(
    transition: JointTransition,
    file: &str,
    root: impl Fn(&JointMemoryShape, &[u32], &[Fq]) -> [Fq; 4],
) {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let circuit = counters(&shape, transition);
    let roots = reference(file);
    let mut ram = INITIAL.to_vec();
    assert_eq!(root(&shape, &ram, &app(0)), roots[0]);
    for (n, pair) in roots.windows(2).enumerate() {
        let w = witness(&shape, n as u32, &ram);
        let assignment = circuit.execute(&pair[0], &w.private_inputs).unwrap();
        let words = assignment.declassify(super::Reason::Export);
        assert_eq!(words[5..9], pair[1]);
        ram = w.ram;
        assert_eq!(root(&shape, &ram, &app(n as u32 + 1)), pair[1]);
    }
}

#[test]
#[ignore = "export the public counter fixture to formal/scripts/check_joint_witness.lean"]
fn public_counter_witnesses() {
    export_counter(&ROM, "JOINT_COUNTER");
    export_counter(&[1, 0, 0, 0, 0, 0, 0, 0], "JOINT_PRUNED");
}

fn export_counter(rom: &[u32], marker: &str) {
    let shape = JointMemoryShape::new(rom, 2, 5, 2, 0).unwrap();
    let circuit = counters(&shape, JointTransition::Boundary);
    let mut ram = INITIAL.to_vec();
    let mut state = shape.root(&ram, &app(0)).unwrap();
    for n in 0..64 {
        let w = witness(&shape, n, &ram);
        let assignment = circuit.execute(&state, &w.private_inputs).unwrap();
        let words = assignment.declassify(super::Reason::Export);
        let next: [Fq; 4] = words[5..9].try_into().unwrap();
        let inputs = w
            .private_inputs
            .iter()
            .map(|x| x.declassify(super::Reason::Export));
        let row: Vec<_> = state
            .into_iter()
            .chain(next)
            .chain(inputs)
            .map(Fq::get)
            .collect();
        std::println!("{marker} {row:?}");
        state = next;
        ram = w.ram;
    }
}

#[test]
#[ignore = "compress and verify a v1 proof after every fold in release"]
fn every_prefix_on_one_lane() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let block = counters(&shape, JointTransition::Boundary);
    let mut spans = block.fields();
    spans[..shape.bit_inputs()].fill(Span::Lane);
    let assembly = LaneAssembly::new(super::lane_v1().clone(), block, &spans).unwrap();
    let seed = core::array::from_fn(|i| i as u8);
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let (pk, shared) = compress::ProverKey::new_with_shared_key(&seed, 1 << 19).unwrap();
    let mut setup = key.prover_setup();
    assert!(setup.share_commitment_key(&shared));
    let cpu = Cpu::default();
    let vk = compress::VerificationKey::new(&seed, 1 << 19).unwrap();
    let roots = reference("joint_memory.json");
    let mut ram = INITIAL.to_vec();
    let start = shape.root(&ram, &app(0)).unwrap();
    let wrong_start = shape.root(&[10, 21], &app(0)).unwrap();
    let other = JointMemoryShape::new(&[0, 1], 2, 5, 2, 0).unwrap();
    let mut other_ram = INITIAL.to_vec();
    let other_start = other.root(&other_ram, &app(0)).unwrap();
    assert_eq!(start, roots[0]);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &start).unwrap();
    for n in 0..64 {
        let mut alternate = ram.clone();
        alternate[shape.rom()[(n % 2) as usize] as usize] += 1;
        let stale = witness(&shape, n, &alternate);
        assert_eq!(
            ivc.step(&stale.private_inputs),
            Err(IvcError::Execute(ExecuteError::Unsatisfied))
        );
        assert_eq!(ivc.steps(), n);
        let begin = Instant::now();
        let w = witness(&shape, n, &ram);
        ivc.step(&w.private_inputs).unwrap();
        let fold_ns = begin.elapsed().as_nanos();
        ram = w.ram;
        let end = shape.root(&ram, &app(n + 1)).unwrap();
        assert_eq!(end, roots[n as usize + 1]);
        assert_eq!(ivc.state(), &end);
        let begin = Instant::now();
        let proof = compress_lane_ivc(&pk, &[(&key, &ivc)]).unwrap().to_bytes();
        let compress_ns = begin.elapsed().as_nanos();
        let verify = |steps, z0: &[Fq], zn: &[Fq]| {
            verify_lane_ivc_compressed(
                &vk,
                &[RunStatement {
                    key: &key,
                    steps,
                    z0,
                    zn,
                }],
                &proof,
            )
        };
        let begin = Instant::now();
        verify(n + 1, &start, &end).unwrap();
        let verify_ns = begin.elapsed().as_nanos();
        std::println!(
            "joint prefix={} fold_ns={fold_ns} compress_ns={compress_ns} verify_ns={verify_ns} bytes={}",
            n + 1,
            proof.len()
        );
        let wrong_end = shape.root(&stale.ram, &app(n + 1)).unwrap();
        assert_ne!(wrong_end, end);
        assert!(verify(n + 1, &start, &wrong_end).is_err());
        assert!(verify(n + 1, &wrong_start, &end).is_err());
        other_ram = witness(&other, n, &other_ram).ram;
        let other_end = other.root(&other_ram, &app(n + 1)).unwrap();
        assert!(verify(n + 1, &other_start, &other_end).is_err());
        assert!(verify(if n == 0 { 2 } else { n }, &start, &end).is_err());
    }
    let next = witness(&shape, 64, &ram);
    assert_eq!(ivc.step(&next.private_inputs), Err(IvcError::Full));
    assert_eq!((ivc.steps(), ivc.state()), (64, &roots[64][..]));
}
