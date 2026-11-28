use super::*;

#[test]
fn ring_dimensions_reject_wrapped_columns_and_lane_counts() {
    assert!(ring_dimensions(2, 320, 448, 320));
    assert!(!ring_dimensions(2, usize::MAX - 127, 448, 320));
    assert!(!ring_dimensions(2, 320, usize::MAX - 127, 320));
    assert!(!ring_dimensions(usize::MAX / RING_DEGREE + 1, 0, 0, RING_DEGREE));
    assert!(!ring_dimensions(2, 320, 448, 319));
}

#[test]
fn source_residual_matches_all_ports_when_zero_factors_and_powers_mix() {
    let rows = PlanRows {
        ordinary: 3,
        shared_ports: None,
        piece_ranges: Vec::new(),
        rings: Vec::new(),
        offsets: vec![0, 0, 0, 1, 2, 4, 4, 5, 5, 5, 7, 8, 8, 9, 10, 11, 12],
        columns: vec![1, 2, 0, 2, 1, 0, 1, 2, 0, 1, 2, 3],
        coefficients: vec![
            Fq::ONE,
            Fq::NEG_ONE,
            Fq::NEG_ONE,
            Fq::TWO,
            Fq::ONE,
            Fq::TWO,
            Fq::ONE,
            Fq::ONE,
            Fq::ONE,
            Fq::ONE,
            Fq::NEG_ONE,
            Fq::ONE,
        ],
    };
    for columns in [
        [Fq::ONE, Fq::TWO, Fq::from_u64(3), Fq::NEG_ONE],
        [Fq::NEG_ONE, Fq::ZERO, Fq::new(Fq::ORDER_U64 / 2), Fq::TWO],
    ] {
        for row in 0..rows.row_count() {
            let [a, b, c, s] = [0, 1, 2, 3].map(|port| rows.evaluate(row, port, &columns));
            assert_eq!(rows.residual(row, &columns), a * b - c + s.exp_u64(SBOX_DEGREE));
        }
    }
}

#[test]
fn sharing_equal_forms_preserves_each_ports_columns_and_coefficients() {
    let offsets = vec![0, 0, 1, 5, 9, 9, 13, 14, 18];
    let coefficients = [1, 1, 2, 3, 4, 4, 3, 2, 1, 1, 2, 3, 4, 1, 4, 3, 2, 1].map(Fq::from_u64);
    let mut rows = PlanRows {
        ordinary: 2,
        piece_ranges: Vec::new(),
        rings: Vec::new(),
        columns: vec![9, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 9, 4, 5, 6, 7],
        offsets: offsets.clone(),
        coefficients: coefficients.to_vec(),
        shared_ports: None,
    };
    let columns = rows.columns.clone();
    rows.shrink_to_fit();
    assert_eq!(rows.coefficients.len(), 9);
    assert_eq!(rows.columns.len(), 10);
    assert_eq!(rows.entry_count(), columns.len());
    let entries = rows.entries();
    for (port, bounds) in offsets.windows(2).enumerate() {
        assert_eq!(
            entries.port(port),
            (&columns[bounds[0]..bounds[1]], &coefficients[bounds[0]..bounds[1]])
        );
    }
}

#[test]
fn sharing_checks_the_last_port_and_its_coefficients() {
    let rows = PlanRows {
        ordinary: 1,
        piece_ranges: Vec::new(),
        rings: Vec::new(),
        offsets: vec![0, 0, 1, 2, 4],
        columns: vec![1, 1, 1, 3],
        coefficients: vec![Fq::TWO, Fq::ONE, Fq::ONE, Fq::NEG_ONE],
        shared_ports: None,
    };
    let port = |slot_start, coefficient_start, len| SharedPort {
        slot_start,
        coefficient_start,
        len,
    };
    let mut candidate = SharedRows {
        ports: vec![port(0, 0, 0), port(0, 0, 1), port(0, 1, 1), port(0, 1, 2)].into_boxed_slice(),
        columns: vec![1, 3],
        coefficients: vec![Fq::TWO, Fq::ONE, Fq::NEG_ONE],
    };
    assert!(same_ports(4, &rows, &candidate));
    candidate.coefficients[2] = Fq::ONE;
    assert!(!same_ports(4, &rows, &candidate));
    candidate.coefficients[2] = Fq::NEG_ONE;
    candidate.columns[1] = 2;
    assert!(!same_ports(4, &rows, &candidate));
    candidate.columns[1] = 3;
    candidate.ports[3].len = 1;
    assert!(!same_ports(4, &rows, &candidate));
}
