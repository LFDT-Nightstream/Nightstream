//! The weight table and its parts against the verifier's sums and the scalar weights.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq};

use super::{ELEMENTS, Rng, fixture, pinned, toy_setup};
use crate::compress::key::{KAPPA, SEED, weight_table};
use crate::compress::ring::conjugate;
use crate::compress::weights::{self, Challenges, Use, Uses, equality};
use crate::compress::{self, claim, layout as layout_of};
use crate::support::sumcheck::eq_at;

#[test]
fn projected_table_agrees_with_the_verifier_at_extension_points() {
    let runs = fixture().runs(&[0, 1]);
    let layout = layout_of(&runs, pinned().blocks()).unwrap();
    let mut rng = Rng(137);
    let points: Vec<_> = runs.iter().map(|run| rng.es(run.fresh_counts().rounds)).collect();
    let claims = compress::claims(&runs, &points);
    let blocks = layout.cells.iter().map(|cells| cells.blocks).max().unwrap();
    let folded = rng.es(blocks * D);
    let words: Vec<_> = folded.iter().copied().map(crate::compress::key::coordinates).collect();
    for delta in [E::ZERO, -E::ONE, rng.e()] {
        let challenges = Challenges {
            delta, omega: rng.e(), mu: rng.e(), taus: [Fq::reduce(2177); 4],
            psi: core::array::from_fn(|_| rng.e()), xi: rng.es(claims.len()), lambda: rng.es(claims.len()),
            beta: rng.es(layout.table_witness_vars),
        };
        for (run, point) in runs.iter().zip(&points) {
            assert!(crate::support::backend::SparseColumnWeights::new(run.setup(), point, 1, 1).is_none());
        }
        let mut packed: Vec<_> = runs.iter().zip(&points).map(|(run, point)| {
            crate::support::backend::SparseColumnWeights::new(run.setup(), point, usize::MAX, 1)
        }).collect();
        for ((table, run), point) in packed.iter().zip(&runs).zip(&points) {
            let table = table.as_ref().expect("the occupied columns fit");
            let expected = claim::constant_column(run.setup(), point);
            let mut actual = vec![E::ZERO; expected.len()];
            for (matrix, &[re, im]) in table.column(0) {
                actual[matrix] = E { re, im };
            }
            assert_eq!(actual, expected);
        }
        let table = weights::table(&claims, &layout, &challenges, &words, &mut packed, &[]).unwrap().0;
        assert_eq!(table, weights::table(&claims, &layout, &challenges, &words, &mut [], &[]).unwrap().0);
        let table: Vec<_> = table.into_iter().flatten().collect();
        let rho = rng.es(layout.witness_vars);
        let uses = Uses::new(&layout, &challenges, &rho);
        let expected = weights::key_part(&uses, &folded) + weights::matrix_part(&claims, &challenges, &uses)
            + weights::closed_part(&claims, &layout, &challenges, &uses, &rho).unwrap();
        assert_eq!(crate::compress::ring::dot(&table, &equality(&rho, table.len())), expected);
    }
}

#[test]
fn repeated_point_grouping_matches_scalar_weights() {
    let (first, _) = toy_setup(11, SEED);
    let (second, _) = toy_setup(12, SEED);
    assert!(first.private_matrices().iter().flatten().any(|cell| cell.col == 0));
    assert!(first.private_matrices().iter().any(|cells| cells.windows(2).any(|pair| pair[1].row > pair[0].row + 1)));
    let mut rng = Rng(73);
    let beta = rng.es(ELEMENTS.ilog2() as usize + 1);
    let same_beta = beta.clone();
    let other_beta = rng.es(beta.len());
    let first_row = rng.es(first.verifier_key().shape().ell());
    let other_row = rng.es(first_row.len());
    let specs = [
        (&first, &first_row, &beta, ELEMENTS),
        (&first, &other_row, &same_beta, ELEMENTS),
        (&second, &first_row, &beta, ELEMENTS),
        (&first, &first_row, &other_beta, ELEMENTS),
        (&first, &other_row, &beta, ELEMENTS + 1),
        (&first, &first_row, &beta, ELEMENTS),
    ];
    let claims: Vec<_> = specs.iter().map(|&(setup, point, _, _)| compress::Claim {
        setup, point: point.clone(), commitment: &[], table: None,
    }).collect();
    let uses = Uses {
        form: core::array::from_fn(|_| rng.e()),
        claims: specs.iter().map(|&(_, _, point, blocks)| Use { coefficient: rng.e(), point, blocks }).collect(),
    };
    let challenges = Challenges {
        omega: rng.e(), delta: E::ZERO, mu: E::ZERO, taus: [Fq::ZERO; 4], psi: [E::ZERO; 4],
        xi: Vec::new(), lambda: Vec::new(), beta: Vec::new(),
    };

    let form = conjugate(&uses.form);
    let matrix: E = claims.iter().zip(&uses.claims).fold(E::ZERO, |total, (run, claim)| {
        let layout = run.setup.layout();
        let digits: Vec<_> = (0..layout.columns()).map(|column| {
            layout.span(column).enumerate().fold(E::ZERO, |sum, (i, (block, lane))| {
                sum + (eq_at(claim.point, block) * form[lane]).scale(Fq::reduce(3).pow(i as u64))
            })
        }).collect();
        let powers = weights::powers(challenges.omega, KAPPA + 1 + run.matrices());
        let subtotal = run.setup.private_matrices().iter().zip(&powers[KAPPA + 1..]).fold(E::ZERO, |sum, (cells, &power)| {
            let value = cells.iter().filter(|cell| cell.col != 0).fold(E::ZERO, |sum, cell| {
                sum + (eq_at(&run.point, cell.row as usize) * digits[cell.col as usize]).scale(cell.val)
            });
            sum + power * value
        });
        total + claim.coefficient * subtotal
    });
    assert_eq!(weights::matrix_part(&claims, &challenges, &uses), matrix);

    let folded = rng.es((ELEMENTS + 1) * D);
    let key_weights: Vec<_> = (0..folded.len()).map(|i| {
        let block = i / D;
        let coefficient = uses.claims.iter().filter(|use_| block < use_.blocks).fold(E::ZERO, |sum, use_| {
            sum + use_.coefficient * eq_at(use_.point, block)
        });
        uses.form[i % D] * coefficient
    }).collect();
    assert_eq!(weight_table(&uses), key_weights);
    assert_eq!(weights::key_part(&uses, &folded), key_weights.into_iter().zip(folded).fold(E::ZERO, |sum, (weight, cell)| sum + weight * cell));
}
