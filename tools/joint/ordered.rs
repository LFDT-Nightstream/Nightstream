#[test]
fn compare_ordered_registration() {
    use crate::{JointMemoryShape, MemoryOperation, Secret};

    let data = std::fs::read(std::env::var_os("PGL_ORDERED_REFERENCE").unwrap()).unwrap();
    assert_eq!(data.len() % 8, 0);
    let mut words = data
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    let shape = JointMemoryShape::new(&[0], 1, 1, 1, 1).unwrap();
    let circuit = shape
        .ordered_circuit(|_, state, input, _| vec![state[0].clone() + input[0]])
        .unwrap();
    assert_eq!(words.next(), Some(circuit.private_inputs as u64));
    assert_eq!(words.next(), Some(circuit.columns() as u64));
    assert_eq!(words.next(), Some(circuit.rows() as u64));
    for col in &circuit.defines {
        assert_eq!(words.next(), Some(col.map_or(0, |j| u64::from(j) + 1)));
    }
    for matrix in circuit.ccs().matrices() {
        assert_eq!(words.next(), Some(matrix.len() as u64));
        for cell in matrix {
            assert_eq!(words.next(), Some(u64::from(cell.row)));
            assert_eq!(words.next(), Some(u64::from(cell.col)));
            assert_eq!(words.next(), Some(cell.val.get()));
        }
    }
    let prior = [1, 2, 3, 4].map(Fq::reduce);
    let boundary = |state| shape.committed_root(&[0], &[Fq::reduce(state)]).unwrap();
    for index in [0u32, 1, 63] {
        let initial = boundary(if index == 0 { 7 } else { 6 });
        let input = if index == 0 {
            prior
        } else {
            JointMemoryShape::ordered_link(prior, initial, index, boundary(7))
        };
        let mut witness = shape
            .public_witness(&[0], &[Fq::reduce(7)], &[Fq::ONE], &[MemoryOperation::Pad])
            .unwrap()
            .private_inputs;
        witness.extend(prior.into_iter().chain(initial).map(Secret::new));
        witness.extend((0..6).map(|i| Secret::new(Fq::reduce(u64::from((index >> i) & 1)))));
        let z = circuit.execute(&input, &witness).unwrap();
        for (i, value) in z.iter().enumerate() {
            let expected = if i < circuit.columns() {
                Fq::from_canonical(words.next().unwrap()).unwrap()
            } else {
                Fq::ZERO
            };
            assert!(
                value.ct_eq(expected).verdict(),
                "step {} column {i}",
                index + 1
            );
        }
    }
    assert_eq!(words.next(), None);
}
