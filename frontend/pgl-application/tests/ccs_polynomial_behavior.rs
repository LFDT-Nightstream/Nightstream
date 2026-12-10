//! Ported from SuperNeo-deprecated at commit `730c07e9`,
//! `crates/neo-ccs/tests/polynomial_behavior.rs`, with the evaluation tests.

use pgl_application::ccs::{SparsePoly, Term};
use pgl_application::{FieldOps, F};

fn build_test_poly() -> SparsePoly<F> {
    SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::from_u64(2),
                exps: vec![2, 0],
            },
            Term {
                coeff: F::from_u64(3),
                exps: vec![0, 1],
            },
        ],
    )
}

#[test]
fn eval_known_values() {
    let f = build_test_poly();

    assert_eq!(f.eval(&[F::ZERO, F::ZERO]), F::ZERO);

    assert_eq!(f.eval(&[F::ONE, F::ZERO]), F::from_u64(2));

    assert_eq!(f.eval(&[F::ZERO, F::ONE]), F::from_u64(3));

    assert_eq!(f.eval(&[F::ONE, F::ONE]), F::from_u64(5));

    assert_eq!(f.eval(&[F::from_u64(3), F::from_u64(5)]), F::from_u64(33));

    assert_eq!(f.eval(&[F::from_u64(10), F::from_u64(7)]), F::from_u64(221));
}

#[test]
#[should_panic]
fn eval_wrong_arity_panics() {
    let f = build_test_poly();
    let _ = f.eval(&[F::ONE, F::ONE, F::ONE]);
}
