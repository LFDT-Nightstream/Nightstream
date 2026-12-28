use alloc::vec;

use super::*;
use crate::{ExecuteError, Secret};

const ZERO: [Fq; 4] = [Fq::ZERO; 4];

fn inputs(values: &[Secret<Fq>], prior: [Fq; 4], initial: [Fq; 4], index: u32) -> Vec<Secret<Fq>> {
    let mut out = values.to_vec();
    out.extend(prior.into_iter().chain(initial).map(Secret::new));
    out.extend((0..6).map(|i| Secret::new(word((index >> i) & 1))));
    out
}

#[test]
fn joint_step_specializes_rom_words_and_roots_without_private_rom_bits() {
    let mut image = [0, u32::MAX];
    let shape = JointMemoryShape::new(&image, 1, 1, 0, 0).unwrap();
    image[1] ^= 1 << 31;
    let other = JointMemoryShape::new(&image, 1, 1, 0, 0).unwrap();
    assert_eq!(shape.rom(), &[0, u32::MAX]);

    let circuit = shape.circuit(|_, _, _, _| Vec::new()).unwrap();
    let other_circuit = other.circuit(|_, _, _, _| Vec::new()).unwrap();
    assert_ne!(circuit.ccs(), other_circuit.ccs());
    let ram_bits = 2 * WORD_BITS;
    let operation_bits = 3 + 1 + 2 * WORD_BITS + 2;
    let stamp_bits = 1;
    assert_eq!(shape.bit_inputs(), ram_bits + operation_bits + stamp_bits);
    let switches = 5;
    assert_eq!(shape.private_inputs(), shape.bit_inputs() + switches);
    let digest_gates = 2 * (1 + 2 + 2) * poseidon2::CONSTANT_COUNT;
    let link_columns = 14 + 5;
    let wires = 4;
    assert_eq!(
        circuit.columns(),
        1 + 2 * ROOT_WIDTH + shape.private_inputs() + wires + digest_gates + link_columns
    );

    let ram = [7];
    let trace = [MemoryOperation::Read { address: 1 }];
    let start = shape.committed_root(&ram, &[]).unwrap();
    let other_start = other.committed_root(&ram, &[]).unwrap();
    assert_ne!(start, other_start);
    let witness = shape.public_witness(&ram, &[], &[], &trace).unwrap();
    let alternate = other.public_witness(&ram, &[], &[], &trace).unwrap();
    assert!(
        circuit
            .execute(&ZERO, &inputs(&witness.private_inputs, ZERO, start, 0))
            .is_ok()
    );
    assert!(
        other_circuit
            .execute(
                &ZERO,
                &inputs(&alternate.private_inputs, ZERO, other_start, 0)
            )
            .is_ok()
    );
    for root in [start, other_start] {
        assert_eq!(
            circuit
                .execute(&ZERO, &inputs(&alternate.private_inputs, ZERO, root, 0))
                .err(),
            Some(ExecuteError::Unsatisfied)
        );
    }
}

#[test]
fn joint_step_binds_shared_ports_and_both_boundaries() {
    let shape = JointMemoryShape::new(&[13, 17], 4, 6, 1, 1).unwrap();
    let circuit = shape
        .circuit(|builder, state, input, ports| {
            builder.assert_eq(ports[0].address.clone(), input[0]);
            builder.assert_eq(ports[0].is_ram, Fq::ZERO);
            builder.assert_eq(ports[1].active, Fq::ZERO);
            builder.assert_eq(ports[2].store, Fq::ONE);
            builder.assert_eq(
                ports[2].write.clone(),
                ports[0].read.clone() + state[0].clone(),
            );
            builder.assert_eq(ports[3].address.clone(), ports[2].address.clone());
            vec![state[0].clone() + ports[3].read.clone() + ports[5].read.clone()]
        })
        .unwrap();
    let initial_ram = [9, 0, 11, u32::MAX];
    let state = [Fq::reduce(20)];
    let input = [Fq::ONE];
    let operations = [
        MemoryOperation::Read { address: 1 },
        MemoryOperation::Pad,
        MemoryOperation::Store {
            address: 4,
            value: 37,
        },
        MemoryOperation::Read { address: 4 },
        MemoryOperation::Pad,
        MemoryOperation::Read { address: 5 },
    ];
    let start = shape.committed_root(&initial_ram, &state).unwrap();
    let witness = shape
        .public_witness(&initial_ram, &state, &input, &operations)
        .unwrap();
    assert_eq!(witness.private_inputs.len(), shape.private_inputs());
    assert_eq!(witness.ram, [9, 0, 37, u32::MAX]);
    let end = shape
        .committed_root(
            &[9, 0, 37, u32::MAX],
            &[Fq::reduce(57 + u64::from(u32::MAX))],
        )
        .unwrap();
    let assignment = circuit
        .execute(&ZERO, &inputs(&witness.private_inputs, ZERO, start, 0))
        .unwrap();
    for (actual, expected) in assignment[1 + ROOT_WIDTH..1 + 2 * ROOT_WIDTH]
        .iter()
        .zip(JointMemoryShape::ordered_link(ZERO, start, 1, end))
    {
        assert!(actual.ct_eq(expected).verdict());
    }

    for forged_start in [
        JointMemoryShape::new(&[14, 17], 4, 6, 1, 1)
            .unwrap()
            .committed_root(&initial_ram, &state)
            .unwrap(),
        shape.committed_root(&[9, 1, 11, u32::MAX], &state).unwrap(),
        shape.committed_root(&initial_ram, &[Fq::ZERO]).unwrap(),
        JointMemoryShape::new(shape.rom(), 4, 7, 1, 1)
            .unwrap()
            .committed_root(&initial_ram, &state)
            .unwrap(),
    ] {
        assert_eq!(
            circuit
                .execute(
                    &ZERO,
                    &inputs(&witness.private_inputs, ZERO, forged_start, 0)
                )
                .err(),
            Some(ExecuteError::Unsatisfied)
        );
    }
    let mut wrong_store = operations;
    wrong_store[2] = MemoryOperation::Store {
        address: 4,
        value: 36,
    };
    let wrong = shape
        .public_witness(&initial_ram, &state, &input, &wrong_store)
        .unwrap();
    assert_eq!(
        circuit
            .execute(&ZERO, &inputs(&wrong.private_inputs, ZERO, start, 0))
            .err(),
        Some(ExecuteError::Unsatisfied)
    );

    let layout = shape.ram_words * WORD_BITS;
    let slot_width = SLOT_FLAGS + shape.local_bits() + 2 * WORD_BITS + 2 * shape.stamp_bits;
    for (index, replacement) in [
        (0, Fq::reduce(2)),
        (layout + slot_width + 2, Fq::ONE),
        (layout + slot_width + SLOT_FLAGS, Fq::ONE),
        (shape.private_inputs() - 1, Fq::reduce(Q - 1)),
    ] {
        let mut malformed = witness.private_inputs.clone();
        malformed[index] = Secret::new(replacement);
        assert_eq!(
            circuit
                .execute(&ZERO, &inputs(&malformed, ZERO, start, 0))
                .err(),
            Some(ExecuteError::Unsatisfied)
        );
    }
}

#[test]
fn joint_step_rejects_a_recomputed_permutation_that_uses_a_future_version() {
    let shape = JointMemoryShape::new(&[2; 4], 1, 2, 0, 0).unwrap();
    let circuit = shape.circuit(|_, _, _, _| Vec::new()).unwrap();
    let start = shape.committed_root(&[11], &[]).unwrap();
    let mut witness = shape
        .public_witness(
            &[11],
            &[],
            &[],
            &[
                MemoryOperation::Store {
                    address: 4,
                    value: 99,
                },
                MemoryOperation::Read { address: 4 },
            ],
        )
        .unwrap()
        .private_inputs;
    assert!(
        circuit
            .execute(&ZERO, &inputs(&witness, ZERO, start, 0))
            .is_ok()
    );

    let first = WORD_BITS;
    let header = SLOT_FLAGS + shape.local_bits();
    let second = first + header + 2 * WORD_BITS + 2 * shape.stamp_bits;
    let final_ram = second + header + 2 * WORD_BITS + 2 * shape.stamp_bits;
    let mut set_bits = |start: usize, width: usize, value: u64| {
        for (i, bit) in witness[start..start + width].iter_mut().enumerate() {
            *bit = Secret::new(Fq::reduce((value >> i) & 1));
        }
    };
    set_bits(first + header + 2 * WORD_BITS, 2 * shape.stamp_bits, 2);
    set_bits(second + header, WORD_BITS, 11);
    set_bits(second + header + WORD_BITS, WORD_BITS, 11);
    set_bits(second + header + 2 * WORD_BITS, shape.stamp_bits, 0);
    set_bits(
        second + header + 2 * WORD_BITS + shape.stamp_bits,
        shape.stamp_bits,
        1,
    );
    set_bits(final_ram + WORD_BITS, shape.stamp_bits, 3);
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| i * shape.address_stride + 2);
    let ram = 4 * shape.address_stride;
    let initial = ram + 11;
    let store = ram + 3 * WORD_STRIDE + 99;
    let future = ram + 2 * WORD_STRIDE + 11;
    witness.truncate(shape.bit_inputs());
    shape.route_words(
        &[a, b, c, d, initial, store, future],
        &[future, initial, a, b, c, d, store],
        &mut witness,
    );
    assert_eq!(
        circuit
            .execute(&ZERO, &inputs(&witness, ZERO, start, 0))
            .err(),
        Some(ExecuteError::Unsatisfied)
    );
}

#[test]
fn joint_step_checks_geometry_and_accepts_all_padding() {
    for (rom, ram, slots, app, input) in [
        (0, 1, 1, 0, 0),
        (1, 0, 1, 0, 0),
        (3, 1, 1, 0, 0),
        (1, 1, 0, 0, 0),
        (1, 1, 1, 0, usize::MAX),
        (1, 1 << 20, 1 << 20, 0, 0),
        (1, 1, 1, 1 << MAX_LOG_SIZE, 0),
    ] {
        assert_eq!(
            JointMemoryShape::new(&vec![0; rom], ram, slots, app, input),
            Err(JointMemoryError::InvalidGeometry)
        );
    }
    let shape = JointMemoryShape::new(&[2], 1, 3, 0, 0).unwrap();
    assert_eq!(
        shape.circuit(|_, _, _, _| vec![Fq::ONE.into()]).err(),
        Some(JointMemoryError::AppOutputLength {
            expected: 0,
            found: 1
        })
    );
    assert_eq!(
        shape.committed_root(&[], &[]).err(),
        Some(JointMemoryError::InputLength {
            input: "RAM",
            expected: 1,
            found: 0
        })
    );
    for operation in [
        MemoryOperation::Store {
            address: 0,
            value: 1,
        },
        MemoryOperation::Read { address: 2 },
    ] {
        assert_eq!(
            shape
                .public_witness(
                    &[7],
                    &[],
                    &[],
                    &[MemoryOperation::Pad, operation, MemoryOperation::Pad]
                )
                .err(),
            Some(JointMemoryError::InvalidOperation { slot: 1 })
        );
    }
    let trace = [MemoryOperation::Pad; 3];
    let start = shape.committed_root(&[7], &[]).unwrap();
    let circuit = shape.circuit(|_, _, _, _| Vec::new()).unwrap();
    let witness = shape.public_witness(&[7], &[], &[], &trace).unwrap();
    let assignment = circuit
        .execute(&ZERO, &inputs(&witness.private_inputs, ZERO, start, 0))
        .unwrap();
    assert_eq!(witness.ram, [7]);
    for (actual, expected) in assignment[1 + ROOT_WIDTH..1 + 2 * ROOT_WIDTH]
        .iter()
        .zip(JointMemoryShape::ordered_link(ZERO, start, 1, start))
    {
        assert!(actual.ct_eq(expected).verdict());
    }
}

#[test]
fn joint_step_routes_zero_address_and_value_with_equal_padding_words() {
    let shape = JointMemoryShape::new(&[0], 1, 4, 0, 0).unwrap();
    let circuit = shape
        .circuit(|builder, _, _, ports| {
            for index in [0, 2, 3] {
                builder.assert_eq(ports[index].active, Fq::ZERO);
            }
            builder.assert_eq(ports[1].active, Fq::ONE);
            builder.assert_eq(ports[1].address.clone(), Fq::ZERO);
            builder.assert_eq(ports[1].read.clone(), Fq::ZERO);
            Vec::new()
        })
        .unwrap();
    let trace = [
        MemoryOperation::Pad,
        MemoryOperation::Read { address: 0 },
        MemoryOperation::Pad,
        MemoryOperation::Pad,
    ];
    let start = shape.committed_root(&[0], &[]).unwrap();
    let witness = shape.public_witness(&[0], &[], &[], &trace).unwrap();
    let assignment = circuit
        .execute(&ZERO, &inputs(&witness.private_inputs, ZERO, start, 0))
        .unwrap();
    for (actual, expected) in assignment[1 + ROOT_WIDTH..1 + 2 * ROOT_WIDTH]
        .iter()
        .zip(JointMemoryShape::ordered_link(ZERO, start, 1, start))
    {
        assert!(actual.ct_eq(expected).verdict());
    }
}

#[test]
fn pruned_switch_counts_match_lean() {
    for (slots, rom, ram, count) in [
        (5, 2, 2, 21),
        (1632, 4096, 128, 47457),
        (4096, 8192, 1024, 121857),
    ] {
        let shape = JointMemoryShape::new(&vec![1; rom], ram, slots, 0, 0).unwrap();
        assert_eq!(shape.switches, count);
    }
}

#[test]
fn routing_preserves_all_required_outputs_through_seven_wires() {
    fn check(destination: &mut [usize], start: usize) {
        if start < destination.len() {
            for i in start..destination.len() {
                destination.swap(start, i);
                check(destination, start + 1);
                destination.swap(start, i);
            }
            return;
        }
        let n = destination.len();
        for slots in 1..n - 1 {
            for rom in 1..n - slots {
                let outputs = waksman::OutputMask::new(slots, rom, n - slots - rom);
                let mut controls = Vec::new();
                waksman::controls(destination, outputs, &mut controls);
                assert_eq!(controls.len() as u64, outputs.switch_count());
                let mut controls = controls.into_iter();
                let routed = waksman::network(destination, outputs, &mut |a, b, right_live| {
                    let side = controls.next().unwrap();
                    let pair = [a, b];
                    (
                        pair[side],
                        if right_live {
                            pair[1 - side]
                        } else {
                            usize::MAX
                        },
                    )
                });
                assert!(controls.next().is_none());
                assert!(
                    outputs
                        .retain(&routed)
                        .copied()
                        .eq((0..slots).chain(slots + rom..n))
                );
            }
        }
    }
    for wires in 3..=7 {
        check(&mut (0..wires).collect::<Vec<_>>(), 0);
    }
}

#[test]
fn repeated_zero_rom_reads_cannot_hide_a_forged_read_or_terminal_ram() {
    use MemoryOperation::{Pad, Read, Store};
    let shape = JointMemoryShape::new(&[0; 16], 1, 6, 0, 0).unwrap();
    let circuit = shape.circuit(|_, _, _, _| Vec::new()).unwrap();
    let operations = [
        Pad,
        Read { address: 0 },
        Store {
            address: 16,
            value: 2,
        },
        Read { address: 0 },
        Pad,
        Read { address: 16 },
    ];
    let start = shape.committed_root(&[1], &[]).unwrap();
    let witness = shape.public_witness(&[1], &[], &[], &operations).unwrap();
    assert!(
        circuit
            .execute(&ZERO, &inputs(&witness.private_inputs, ZERO, start, 0))
            .is_ok()
    );
    let slot = SLOT_FLAGS + shape.local_bits() + 2 * WORD_BITS + 2 * shape.stamp_bits;
    let read = WORD_BITS + 3 * slot + SLOT_FLAGS + shape.local_bits();
    let final_ram = WORD_BITS + operations.len() * slot;
    let mut forged_read = witness.private_inputs.clone();
    forged_read[read] = Secret::new(Fq::ONE);
    forged_read[read + WORD_BITS] = Secret::new(Fq::ONE);
    assert_eq!(
        circuit
            .execute(&ZERO, &inputs(&forged_read, ZERO, start, 0))
            .err(),
        Some(ExecuteError::Unsatisfied)
    );
    for bit in [final_ram, final_ram + WORD_BITS] {
        let mut altered = witness.private_inputs.clone();
        altered[bit] = Secret::new(Fq::ONE);
        assert_eq!(
            circuit
                .execute(&ZERO, &inputs(&altered, ZERO, start, 0))
                .err(),
            Some(ExecuteError::Unsatisfied)
        );
    }
}

#[test]
fn ordered_history_folds_independent_memory_images_and_checks_the_application() {
    let shape = JointMemoryShape::new(&[17], 1, 1, 1, 0).unwrap();
    let circuit = shape
        .circuit(|b, state, _, ports| {
            b.assert_eq(ports[0].store, Fq::ONE);
            b.assert_eq(
                ports[0].write.clone(),
                state[0].clone() + ports[0].read.clone(),
            );
            vec![ports[0].write.clone()]
        })
        .unwrap();
    let mut prior = [Fq::ZERO; 4];
    for n in 1..=3 {
        let ram = [n * 10];
        let state = [word(n)];
        let value = ram[0] + n;
        let initial = shape.committed_root(&ram, &state).unwrap();
        let terminal = shape.committed_root(&[value], &[word(value)]).unwrap();
        let expected = JointMemoryShape::ordered_link(prior, initial, 1, terminal);
        let execute = |value| {
            let op = MemoryOperation::Store { address: 1, value };
            let w = shape.public_witness(&ram, &state, &[], &[op]).unwrap();
            circuit.execute(&prior, &inputs(&w.private_inputs, prior, initial, 0))
        };
        assert_eq!(execute(value + 1).err(), Some(ExecuteError::Unsatisfied));
        let assignment = execute(value).unwrap();
        for (actual, expected) in assignment[5..9].iter().zip(expected) {
            assert!(actual.ct_eq(expected).verdict());
        }
        prior = expected;
    }
}

#[test]
fn committed_boundary_binds_ram_and_application_across_steps() {
    let shape = JointMemoryShape::new(&[17], 1, 1, 1, 0).unwrap();
    let circuit = shape
        .circuit(|_, state, _, ports| vec![state[0].clone() + ports[0].read.clone()])
        .unwrap();
    let mut ram = [9];
    let mut app = [word(5)];
    let initial = shape.committed_root(&ram, &app).unwrap();
    let mut start = ZERO;
    for (index, value) in [(0, 7), (1, 11)] {
        let trace = [MemoryOperation::Store { address: 1, value }];
        let witness = shape.public_witness(&ram, &app, &[], &trace).unwrap();
        let step = inputs(&witness.private_inputs, ZERO, initial, index);
        let assignment = circuit.execute(&start, &step).unwrap();
        let prior = shape.ram_commitment(&ram).unwrap();
        let old_app = app;
        app[0] += word(ram[0]);
        ram = [value];
        let commitment = shape.ram_commitment(&ram).unwrap();
        let end = shape.root_from_commitment(commitment, &app).unwrap();
        assert_eq!(end, shape.committed_root(&ram, &app).unwrap());
        assert_ne!(end, shape.root_from_commitment(prior, &app).unwrap());
        assert_ne!(
            end,
            shape.root_from_commitment(commitment, &old_app).unwrap()
        );
        let next = JointMemoryShape::ordered_link(ZERO, initial, index + 1, end);
        for (actual, expected) in assignment[1 + ROOT_WIDTH..1 + 2 * ROOT_WIDTH]
            .iter()
            .zip(next)
        {
            assert!(actual.ct_eq(expected).verdict());
        }
        assert!(circuit.execute(&next, &step).is_err());
        start = next;
    }
}

#[test]
fn ordered_steps_bind_the_local_count_and_both_committed_boundaries() {
    let shape = JointMemoryShape::new(&[17], 1, 1, 1, 0).unwrap();
    let app = |_: &mut StepBuilder<Row>, state: &[Affine], _: &[Var], ports: &[MemoryPort]| {
        vec![state[0].clone() + ports[0].read.clone()]
    };
    let circuit = shape.circuit(app).unwrap();
    let prior = [1, 2, 3, 4].map(word);
    let initial = shape.committed_root(&[9], &[word(5)]).unwrap();
    let link = |count: u32, terminal: [Fq; 4]| {
        let mut words = prior.to_vec();
        words.extend(initial);
        words.push(word(count));
        words.extend(terminal);
        let expected = digest(0x50474c52414d07, &words, poseidon2::permute);
        assert_eq!(
            JointMemoryShape::ordered_link(prior, initial, count, terminal),
            expected
        );
        expected
    };
    for index in [0, 1, 2, 32, 63] {
        let ram = [9 + index];
        let state = [word(5 + index)];
        let op = MemoryOperation::Store {
            address: 1,
            value: 42,
        };
        let mut witness = shape
            .public_witness(&ram, &state, &[], &[op])
            .unwrap()
            .private_inputs;
        witness.extend(prior.into_iter().chain(initial).map(Secret::new));
        witness.extend((0..6).map(|bit| Secret::new(word((index >> bit) & 1))));
        let before = shape.committed_root(&ram, &state).unwrap();
        let after = shape
            .committed_root(&[42], &[state[0] + word(ram[0])])
            .unwrap();
        let input = if index == 0 {
            prior
        } else {
            link(index, before)
        };
        let assignment = circuit.execute(&input, &witness).unwrap();
        for (actual, expected) in assignment[5..9].iter().zip(link(index + 1, after)) {
            assert!(actual.ct_eq(expected).verdict());
        }
        let wrong = if index == 0 {
            link(index, before)
        } else {
            prior
        };
        assert_eq!(
            circuit.execute(&wrong, &witness).err(),
            Some(ExecuteError::Unsatisfied)
        );
        if index == 1 {
            let mut nonbinary = witness.clone();
            nonbinary[shape.private_inputs() + 9] = Secret::new(word(2));
            assert_eq!(
                circuit.execute(&link(5, before), &nonbinary).err(),
                Some(ExecuteError::Unsatisfied)
            );
        }
        for offset in [0, 4, 8, 13] {
            let mut forged = witness.clone();
            forged[shape.private_inputs() + offset] = Secret::new(word(2));
            assert_eq!(
                circuit.execute(&input, &forged).err(),
                Some(ExecuteError::Unsatisfied)
            );
        }
    }
}
