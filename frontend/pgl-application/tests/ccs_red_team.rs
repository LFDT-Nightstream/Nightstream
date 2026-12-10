//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/tests/red_team.rs`, with
//! the row checks of the zero relation. Its dense matrices are built sparse here.

use pgl_application::ccs::{check_ccs_rowwise_zero, CcsMatrix, CcsStructure, CscMat, SparsePoly, Term};
use pgl_application::{FieldOps, F};

fn dense(rows: usize, cols: usize, values: Vec<F>) -> CcsMatrix<F> {
    assert_eq!(values.len(), rows * cols);
    let triplets = values
        .into_iter()
        .enumerate()
        .map(|(at, value)| (at / cols, at % cols, value))
        .collect();
    CcsMatrix::Csc(CscMat::from_triplets(triplets, rows, cols))
}

#[test]
fn ccs_rowwise_zero_rejects_bad_row() {
    let f = SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::ONE,
                exps: vec![1, 0],
            },
            Term {
                coeff: -F::ONE,
                exps: vec![0, 1],
            },
        ],
    );
    let a = dense(1, 2, vec![F::ONE, F::ZERO]);
    let b = dense(1, 2, vec![F::ONE, F::ONE]);
    let s = CcsStructure::new_sparse(vec![a, b], f).unwrap();

    let x = vec![];
    let w = vec![F::from_u64(7), F::ONE];
    assert!(check_ccs_rowwise_zero(&s, &x, &w).is_err());
}

#[test]
fn ccs_structure_validation_edge_cases() {
    let f = SparsePoly::new(
        1,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1],
        }],
    );
    let empty_matrices = vec![];
    assert!(CcsStructure::new_sparse(empty_matrices, f.clone()).is_err());

    let m1 = dense(2, 2, vec![F::ONE, F::ZERO, F::ZERO, F::ONE]);
    let m2 = dense(3, 2, vec![F::ONE; 6]);
    assert!(CcsStructure::new_sparse(vec![m1, m2], f.clone()).is_err());

    let f2 = SparsePoly::new(
        3,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1, 0, 0],
        }],
    );
    let m = dense(2, 2, vec![F::ONE, F::ZERO, F::ZERO, F::ONE]);
    assert!(CcsStructure::new_sparse(vec![m.clone(), m], f2).is_err());
}

#[test]
fn polynomial_evaluation_tampering_detection() {
    let f = SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::ONE,
                exps: vec![2, 0],
            },
            Term {
                coeff: F::ONE,
                exps: vec![0, 2],
            },
            Term {
                coeff: -F::from_u64(5),
                exps: vec![0, 0],
            },
        ],
    );

    let m1 = dense(1, 2, vec![F::from_u64(2), F::ZERO]);
    let m2 = dense(1, 2, vec![F::ZERO, F::ONE]);
    let s = CcsStructure::new_sparse(vec![m1, m2], f).unwrap();

    let x = vec![];
    let w = vec![F::ONE, F::ONE];
    assert!(check_ccs_rowwise_zero(&s, &x, &w).is_ok());

    let w_bad = vec![F::ONE, F::from_u64(2)];
    assert!(check_ccs_rowwise_zero(&s, &x, &w_bad).is_err());
}

#[test]
fn witness_length_validation() {
    let f = SparsePoly::new(
        1,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1],
        }],
    );
    let m = dense(2, 3, vec![F::ONE, F::ZERO, F::ZERO, F::ZERO, F::ONE, F::ZERO]);
    let s = CcsStructure::new_sparse(vec![m], f).unwrap();

    let x = vec![];
    let w = vec![F::ZERO, F::ZERO, F::ZERO];
    assert!(check_ccs_rowwise_zero(&s, &x, &w).is_ok());

    let w_short = vec![F::ZERO];
    assert!(check_ccs_rowwise_zero(&s, &x, &w_short).is_err());

    let w_long = vec![F::ZERO, F::ZERO, F::ZERO, F::ZERO];
    assert!(check_ccs_rowwise_zero(&s, &x, &w_long).is_err());
}

#[test]
fn matrix_polynomial_consistency_attack() {
    let f_single = SparsePoly::new(
        1,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1],
        }],
    );
    let f_double = SparsePoly::new(
        2,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1, 1],
        }],
    );

    let m1 = dense(1, 2, vec![F::ONE, F::ZERO]);
    let m2 = dense(1, 2, vec![F::ZERO, F::ONE]);

    assert!(CcsStructure::new_sparse(vec![m1.clone(), m2.clone()], f_double.clone()).is_ok());

    assert!(CcsStructure::new_sparse(vec![m1.clone(), m2.clone()], f_single.clone()).is_err());

    assert!(CcsStructure::new_sparse(vec![m1], f_double).is_err());
}

#[test]
fn zero_dimension_matrix_rejection() {
    let f = SparsePoly::new(
        1,
        vec![Term {
            coeff: F::ONE,
            exps: vec![1],
        }],
    );

    let m_zero_rows = dense(0, 5, vec![]);
    assert!(CcsStructure::new_sparse(vec![m_zero_rows], f.clone()).is_err());

    let m_zero_cols = dense(5, 0, vec![]);
    assert!(CcsStructure::new_sparse(vec![m_zero_cols], f.clone()).is_err());
}

#[test]
fn large_polynomial_degree_handling() {
    let f = SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::ONE,
                exps: vec![10, 0],
            },
            Term {
                coeff: F::ONE,
                exps: vec![0, 10],
            },
            Term {
                coeff: -F::from_u64(2),
                exps: vec![5, 5],
            },
        ],
    );

    let m1 = dense(1, 2, vec![F::from_u64(2), F::ZERO]);
    let m2 = dense(1, 2, vec![F::ZERO, F::ONE]);
    let s = CcsStructure::new_sparse(vec![m1, m2], f).unwrap();

    let x = vec![];
    let w = vec![F::ONE, F::ONE];

    assert!(check_ccs_rowwise_zero(&s, &x, &w).is_err());
}
