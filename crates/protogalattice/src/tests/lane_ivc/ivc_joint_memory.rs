#[path = "../../../tests/joint_memory/counter.rs"]
mod counter;

use std::vec::Vec;

use crate::{Affine, Fq, JointMemoryShape, MemoryOperation, MemoryPort, MemoryWitness, Row, Secret, StepBuilder, Var};
use counter::{INITIAL, ROM, app, counter_step, reference, step_inputs};

#[test]
fn ordered_boundaries_match_lean() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let circuit = shape.circuit(counter_step).unwrap();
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
                let w = step_inputs(&shape, n, &ram, prior, initial);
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

#[test]
fn all_boundaries_match_lean() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let circuit = shape.circuit(counter_step).unwrap();
    let roots = reference("joint_committed.json");
    let mut ram = INITIAL.to_vec();
    let zero = [Fq::ZERO; 4];
    let mut state = zero;
    assert_eq!(shape.committed_root(&ram, &app(0)).unwrap(), roots[0]);
    for n in 0..64 {
        let w = step_inputs(&shape, n, &ram, zero, roots[0]);
        let assignment = circuit.execute(&state, &w.private_inputs).unwrap();
        let words = assignment.declassify(super::Reason::Export);
        ram = w.ram;
        let end = shape.committed_root(&ram, &app(n + 1)).unwrap();
        assert_eq!(end, roots[n as usize + 1]);
        state = JointMemoryShape::ordered_link(zero, roots[0], n + 1, end);
        assert_eq!(words[5..9], state);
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
    let circuit = shape.circuit(counter_step).unwrap();
    let mut ram = INITIAL.to_vec();
    let initial = shape.committed_root(&ram, &app(0)).unwrap();
    let mut state = [Fq::ZERO; 4];
    for n in 0..64 {
        let w = step_inputs(&shape, n, &ram, [Fq::ZERO; 4], initial);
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
