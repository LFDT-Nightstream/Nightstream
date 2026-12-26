use super::*;
use crate::support::backend::Reason;
use crate::support::sumcheck::eq_table;

fn word(i: usize) -> E {
    E { re: Fq::from_i64((7 * i + 3) as i64), im: Fq::from_i64(-((5 * i + 1) as i64)) }
}

#[test]
fn extended_round_evaluations_match_the_polynomial_at_each_point() {
    for known in 0..=16 {
        let coefficients: Vec<_> = (0..known).map(word).collect();
        let expected: Vec<_> = (0..17).map(|x| {
            coefficients.iter().rev().fold(E::ZERO, |value, &c| value.scale(Fq::reduce(x)) + c)
        }).collect();
        let mut values: SecretVec<E> = expected.iter().enumerate().map(|(i, &v)| {
            Secret::new(if i < known { v } else { E::ONE })
        }).collect();
        extend(&mut values, known);
        for (value, expected) in values.iter().zip(expected) {
            assert_eq!(value.declassify(Reason::RoundMessage), expected);
        }
    }
}

#[test]
fn boolean_gate_polynomial_matches_four_matrices_on_nonbinary_assignments() {
    let a = Secret::new(Rq::from_coeffs(core::array::from_fn(|i| Fq::from_i64(i as i64 - 37))));
    let b = a - Rq::from_coeffs([Fq::ONE; D]);
    let rows = [a, b, Secret::new(Rq::ZERO), Secret::new(Rq::ZERO)];
    let point: Vec<_> = (0..LOG_SLOTS).map(word).collect();
    for bound in 0..LOG_SLOTS {
        let pairs = D >> (1 + bound);
        let eq = eq_table(&point[..bound], 1);
        let weights: Vec<_> = (0..pairs).map(word).collect();
        let alpha = word(73);
        let eq_bit = |x: Fq| (E::ONE - alpha).scale(Fq::ONE - x) + alpha.scale(x);
        let full_weights: Vec<_> = (0..4).flat_map(|x| weights.iter().map(move |&w| w * eq_bit(Fq::reduce(x)))).collect();
        for boolean in [true, false] {
            let mut general = SecretVec::zeros(4);
            let values = if bound == 0 {
                gate_front(false, pairs, &full_weights, &mut general, |l, i| rows[l].coeff(i), Secret::<E>::from_base);
                low_gate(&weights, boolean, |l, i| rows[l].coeff(i), Secret::<E>::from_base)
            } else {
                gate_front(false, pairs, &full_weights, &mut general, |l, i| entry(&rows[l], i, &eq), |x| x);
                low_gate(&weights, boolean, |l, i| entry(&rows[l], i, &eq), |x| x)
            };
            for (i, expected) in general.iter().enumerate() {
                let x = Fq::reduce(i as u64);
                let f = values[0].scale(Fq::ONE - x) + values[1].scale(x) + values[2].scale(x * (x - Fq::ONE));
                assert_eq!((f * eq_bit(x)).declassify(Reason::RoundMessage), expected.declassify(Reason::RoundMessage));
            }
        }
    }
}

#[test]
fn seventh_power_support_folds_with_mixed_and_padded_rows() {
    let support = [false, false, true, false, false];
    let tables = |sparse: bool| {
        let mut ccs: Vec<SecretVec<E>> = (0..4).map(|l| SecretVec::new((0..6).map(|i| word(8*l + i)).collect())).collect();
        for matrix in &mut ccs { matrix[5] = Secret::new(E::ZERO); }
        for (i, x) in ccs[3].iter_mut().enumerate() {
            if !support.get(i).copied().unwrap_or(false) { *x = Secret::new(E::ZERO); }
        }
        Positions {
            power_rows: sparse.then(|| support.to_vec()),
            f: crate::circuit::ccs::row::terms().iter().map(Power::new).collect(), b: 2, gamma: word(9), threads: 1,
            points: core::array::from_fn(|j| (0..3).map(|i| word(3*j + i)).collect()), bound: 0,
            scale: [word(11), E::ONE, E::ONE], cube: vec![SecretVec::new((0..6).map(word).collect())], ccs,
        }
    };
    let (mut sparse, mut dense) = (tables(true), tables(false));
    for round in 0..3 {
        assert_eq!(sparse.evals(9).declassify(Reason::RoundMessage), dense.evals(9).declassify(Reason::RoundMessage));
        sparse.bind(word(51 + round));
        dense.bind(word(51 + round));
    }
}

#[test]
fn packed_matrix_binds_match_the_original_coefficient_evaluations() {
    let row = Secret::new(Rq::from_coeffs(core::array::from_fn(|i| Fq::from_i64((i * i) as i64 - 1937))));
    let mut packed = row;
    let point: Vec<_> = (0..LOG_SLOTS).map(word).collect();
    for (i, &r) in point.iter().enumerate() {
        let remaining = D >> (i + 1);
        packed.bind_matrix_entries(remaining, r);
        let weights = eq_table(&point[..=i], 1);
        for j in 0..remaining {
            assert_eq!(
                packed.bound_matrix_entry(j).declassify(Reason::RoundMessage),
                entry(&row, j, &weights).declassify(Reason::RoundMessage)
            );
        }
    }
}
