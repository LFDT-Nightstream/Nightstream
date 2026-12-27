use protogalattice::{
    Affine, Fq, JointMemoryError, JointMemoryShape, JointTransition, MemoryOperation, MemoryPort,
    Row, Secret, StepBuilder, Var,
};

#[test]
fn downstream_application() {
    let mut rom = [0, u32::MAX, 9, 7];
    let shape = JointMemoryShape::new(&rom, 2, 3, 1, 1).unwrap();
    rom[1] = 0;
    assert_ne!(shape.rom(), rom);
    let state = [Fq::reduce(2)];
    let ram = [7, 0];
    let operations = [
        MemoryOperation::Read { address: 2 },
        MemoryOperation::Pad,
        MemoryOperation::Store {
            address: 4,
            value: 18,
        },
    ];
    let build =
        |b: &mut StepBuilder<Row>, state: &[Affine], input: &[Var], ports: &[MemoryPort]| {
            b.assert_eq(ports[0].active, Fq::ONE);
            b.assert_eq(ports[0].address.clone(), input[0]);
            b.assert_eq(ports[1].active, Fq::ZERO);
            b.assert_eq(ports[2].store, Fq::ONE);
            b.assert_eq(ports[2].local_address.clone(), Fq::ZERO);
            let product = b.mul(state[0].clone(), ports[0].read.clone());
            b.assert_eq(ports[2].write.clone(), product);
            vec![state[0].clone() + product]
        };
    let plain = shape.circuit(build).unwrap();
    for mode in [
        JointTransition::Boundary,
        JointTransition::CommittedBoundary,
        JointTransition::History,
    ] {
        let mut calls = 0;
        let token = String::from("consume once");
        let circuit = shape
            .circuit_with_transition(mode, |b, s, i, ports| {
                drop(token);
                calls += 1;
                build(b, s, i, ports)
            })
            .unwrap();
        assert_eq!(calls, 1);
        if mode == JointTransition::Boundary {
            assert_eq!(plain.ccs(), circuit.ccs());
        }
        let mut w = shape
            .public_witness(&ram, &state, &state, &operations)
            .unwrap();
        assert_eq!(w.ram, [18, 0]);
        assert_eq!(shape.private_inputs(), w.private_inputs.len());
        let start = if mode == JointTransition::History {
            w.private_inputs.extend([Secret::new(Fq::ONE); 8]);
            [Fq::ZERO; 4]
        } else if mode == JointTransition::CommittedBoundary {
            shape.committed_root(&ram, &state).unwrap()
        } else {
            shape.root(&ram, &state).unwrap()
        };
        let z = circuit.execute(&start, &w.private_inputs).unwrap();
        assert!(matches!(
            shape.circuit_with_transition(mode, |_, _, _, _| vec![]),
            Err(JointMemoryError::AppOutputLength {
                expected: 1,
                found: 0
            })
        ));
        println!(
            "{mode:?}: {} inputs, {} padded columns",
            w.private_inputs.len(),
            z.len()
        );
    }
}
