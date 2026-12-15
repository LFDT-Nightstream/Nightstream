//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/tests/matrix_behavior.rs`,
//! with the products of the sparse and identity matrices. Its dense matrix is built from
//! triplets here.

use pgl_application::ccs::{CcsMatrix, CscMat};
use pgl_application::{FieldOps, F};

#[test]
fn csc_round_trip_mul() {
    let dense = [[2, 0, 1], [0, 3, 0], [4, 0, 5]].map(|row| row.map(F::from_u64));
    let triplets = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j, dense[i][j])))
        .collect();
    let csc = CscMat::from_triplets(triplets, 3, 3);

    let x = vec![F::from_u64(1), F::from_u64(2), F::from_u64(3)];

    let mut y = vec![F::ZERO; 3];
    csc.add_mul_into(&x, &mut y, 3);

    assert_eq!(y[0], F::from_u64(5), "M*x[0] should be 5");
    assert_eq!(y[1], F::from_u64(6), "M*x[1] should be 6");
    assert_eq!(y[2], F::from_u64(19), "M*x[2] should be 19");

    let y_dense: Vec<F> = dense
        .iter()
        .map(|row| row.iter().zip(&x).map(|(&a, &b)| a * b).sum())
        .collect();
    assert_eq!(y, y_dense, "CSC mul should match dense mul");
}

#[test]
fn csc_from_triplets_dedup() {
    let triplets = vec![(0, 0, F::from_u64(3)), (0, 0, F::from_u64(7)), (1, 1, F::from_u64(5))];

    let csc = CscMat::from_triplets(triplets, 2, 2);

    let x = vec![F::ONE, F::ONE];
    let mut y = vec![F::ZERO; 2];
    csc.add_mul_into(&x, &mut y, 2);

    assert_eq!(y[0], F::from_u64(10), "duplicate entries should be summed");
    assert_eq!(y[1], F::from_u64(5));
}

#[test]
fn ccs_matrix_identity_mul() {
    let n = 4;
    let id = CcsMatrix::<F>::Identity { n };

    let x: Vec<F> = (1..=4).map(F::from_u64).collect();

    let mut y = vec![F::ZERO; n];
    id.add_mul_into(&x, &mut y, n);
    assert_eq!(y, x, "Identity mul should return x");
}
