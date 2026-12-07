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

#[test]
fn split_seventh_matches_dense_gate_after_every_coefficient_bind() {
    let point: Vec<_> = (0..LOG_SLOTS).map(word).collect();
    for mask in [0u64, 1, 1 << 63, 0x8208_0401_8090_2180, u64::MAX] {
        let rows: [Secret<Rq>; 4] = core::array::from_fn(|matrix| {
            Secret::new(Rq::from_coeffs(core::array::from_fn(|i| {
                if matrix == 3 && mask & (1 << i) == 0 { Fq::ZERO } else { Fq::from_i64((matrix as i64 - 2) * 67 + i as i64 - 38) }
            })))
        });
        for bound in 0..LOG_SLOTS {
            let pairs = D >> (1 + bound);
            let lo = eq_table(&point[..bound], 1);
            let entry = |l: usize, i| super::entry(&rows[l], i, &lo);
            let weights: Vec<_> = (0..pairs).map(word).collect();
            let alpha = word(77);
            let bit_weight = |x: Fq| (E::ONE - alpha).scale(Fq::ONE - x) + alpha.scale(x);
            let full: Vec<_> = (0..9).flat_map(|x| weights.iter().map(move |&w| w * bit_weight(Fq::reduce(x)))).collect();
            let mut expected = SecretVec::zeros(9);
            gate_front(true, pairs, &full, &mut expected, entry, |x| x);
            let low = low_gate(&weights, false, entry, |x| x);
            let mut high = SecretVec::zeros(9);
            seventh_front(false, mask, bound + 1, &weights, &mut high[..8], |i| entry(3, i), |x| x);
            let mut moments = SecretVec::zeros(8);
            seventh_front(true, mask, bound + 1, &weights, &mut moments, |i| entry(3, i), |x| x);
            for (sample, direct) in seventh_samples(&moments).iter().zip(&high[..8]) {
                assert_eq!(sample.declassify(Reason::RoundMessage), direct.declassify(Reason::RoundMessage));
            }
            extend(&mut high, 8);
            for i in 0..9 {
                let x = Fq::reduce(i as u64);
                let quad = low[0].scale(Fq::ONE - x) + low[1].scale(x) + low[2].scale(x * (x - Fq::ONE));
                assert_eq!(((quad + high[i]) * bit_weight(x)).declassify(Reason::RoundMessage), expected[i].declassify(Reason::RoundMessage));
            }
        }
    }
}

#[test]
fn compact_digit_binds_preserve_rows_across_short_last_stripes() {
    let weights = [[3, 7], [13, 2], [-29, 5], [11, -9]];
    for count in [0, 1, 63, 64, 65, 129] {
        let digits: Vec<[i8; D]> = (0..count).map(|p| core::array::from_fn(|j| ((p * 11 + j * 7 + p * j) % 3) as i8 - 1)).collect();
        let mut packed = CompactDigits::new(&[], &digits, &weights, 2);
        let mut rows: Vec<_> = digits.iter().map(|d| Secret::<Rq>::bind_signed_four(&d.map(i64::from), &weights)).collect();
        for i in 0..=4 {
            for (p, row) in rows.iter().enumerate() {
                let expected = &row[..((D / 4) >> i)];
                let got = packed.get(p).unwrap();
                assert_eq!(expected.len(), got.len());
                for (a, b) in expected.iter().zip(got) {
                    assert_eq!(a.declassify(Reason::RoundMessage), b.declassify(Reason::RoundMessage));
                }
            }
            assert!(packed.get(count).is_none());
            if i < 4 {
                let challenge = word(i + 17);
                packed.bind(challenge, 2);
                for row in &mut rows {
                    fold_table(&mut row[..((D / 4) >> i)], &Secret::new(challenge));
                }
            }
        }
    }
}

#[test]
fn retained_range_endpoints_match_direct_cubics_after_each_bind() {
    let mut rows: Vec<Vec<_>> = (0..35).map(|p| (0..16).map(|y| Secret::new(word(41 * p + 7 * y))).collect()).collect();
    let hi: Vec<_> = (0..rows.len()).map(|p| word(p + 5)).collect();
    let mut low: Vec<_> = (0..16).map(|p| word(p + 77)).collect();
    let mut old = None;
    let mut challenge = E::ZERO;
    for lanes in [16, 8, 4, 2] {
        let (polys, sums) = range_polynomials(rows.len(), lanes, &hi, &low, |p| &rows[p][..lanes], old.as_deref(), challenge, 2);
        for (t, sum) in sums.iter().enumerate() {
            let mut expected = Secret::new(E::ZERO);
            for (p, row) in rows.iter().enumerate() {
                for (i, pair) in row[..lanes].as_chunks::<2>().0.iter().enumerate() {
                    let v = pair[0] + (pair[1] - pair[0]).scale(Fq::reduce(t as u64));
                    expected = expected + v.ternary_range() * hi[p] * (low[2 * i] + low[2 * i + 1]);
                }
            }
            assert_eq!(sum.declassify(Reason::RoundMessage), expected.declassify(Reason::RoundMessage));
        }
        challenge = word(23 + lanes);
        for row in &mut rows {
            fold_table(&mut row[..lanes], &Secret::new(challenge));
        }
        halve(&mut low, challenge);
        old = Some(polys);
    }
}

#[test]
fn ternary_range_contributions_match_both_first_challenge_rounds() {
    let digits: Vec<[i8; D]> = (0..39).map(|p| core::array::from_fn(|i| ((i * (p + 1) + p) % 3) as i8 - 1)).collect();
    let rings: Vec<_> = digits.iter().map(Secret::<Rq>::from_signed).collect();
    let hi: Vec<_> = (0..digits.len()).map(|p| word(3 * p)).collect();
    let r = word(19);
    for bound in [false, true] {
        let width = if bound { 4 } else { 1 };
        let words = Secret::<Rq>::early_range_terms(&rings, &[], &hi, bound, 3);
        let signed = Secret::<Rq>::early_range_terms(&[], &digits, &hi, bound, 3);
        for (j, (poly, other)) in words.chunks_exact(width).zip(signed.chunks_exact(width)).enumerate() {
            let x = Fq::reduce((2 + j % 2) as u64);
            let pair = j / 2;
            let at = |row: &[i8; D], slot: usize| {
                let value = |i: usize| E::from_base(Fq::from_i64(row[i].into()));
                if bound { value(2 * slot) + (value(2 * slot + 1) - value(2 * slot)) * r } else { value(slot) }
            };
            let expected = digits.iter().zip(&hi).fold(E::ZERO, |a, (d, w)| {
                let v = at(d, 2 * pair) + (at(d, 2 * pair + 1) - at(d, 2 * pair)).scale(x);
                a + (v * v * v - v) * *w
            });
            for terms in [poly, other] {
                let value = terms.iter().rev().fold(Secret::new(E::ZERO), |a, c| a * r + *c);
                assert_eq!(value.declassify(Reason::RoundMessage), expected);
            }
        }
    }
}

#[test]
fn quadratic_gate_endpoints_match_full_matrix_scan_after_each_bind() {
    let n = 9;
    let bools: Vec<_> = (0..n).map(|p| (p % 3 == 1).then_some(1u32)).collect();
    let mut rows: [Vec<Vec<Secret<E>>>; 3] = core::array::from_fn(|l| {
        (0..n)
            .map(|p| {
                (0..D)
                    .map(|i| {
                        let a = word(i + 13 * p);
                        Secret::new(match (l, bools[p]) {
                            (0, _) => a,
                            (1, Some(_)) => a - E::ONE,
                            (2, Some(_)) => E::ZERO,
                            _ => word(17 * l + i * i + p * i),
                        })
                    })
                    .collect()
            })
            .collect()
    });
    let hi: Vec<_> = (0..n).map(|i| word(i + 61)).collect();
    let mut low: Vec<_> = (0..D).map(word).collect();
    let mut old = None;
    let mut r = E::ZERO;
    for bits in (1..=LOG_SLOTS).rev() {
        let lanes = 1 << bits;
        let (polys, weighted) = low_polynomials(lanes, n, &hi, &low, &bools, old.as_deref(), r, 2, |l, p, i| rows[l][p][i], |x| x);
        let weights: Vec<_> = low.as_chunks::<2>().0.iter().map(|p| p[0] + p[1]).collect();
        let mut expected = [Secret::new(E::ZERO); 3];
        for p in 0..n {
            let samples = low_gate(&weights, false, |l, i| rows[l][p][i], |x| x);
            for (e, v) in expected.iter_mut().zip(samples) {
                *e = *e + v * hi[p];
            }
        }
        for (got, want) in weighted.into_iter().zip(expected) {
            assert_eq!(got.declassify(Reason::RoundMessage), want.declassify(Reason::RoundMessage));
        }
        r = word(bits * 29);
        for row in rows.iter_mut().flatten() {
            fold_table(&mut row[..lanes], &Secret::new(r));
        }
        halve(&mut low, r);
        old = Some(polys);
    }
}

#[test]
fn streamed_stripes_preserve_every_range_sample() {
    let weights = [[3, 7], [13, 2], [-29, 5], [11, -9]];
    for count in [0, 1, 64, 129, 1051] {
        let digits: Vec<[i8; D]> = (0..count).map(|p| core::array::from_fn(|j| ((p * 11 + j * 7 + p * j) % 3) as i8 - 1)).collect();
        let rings: Vec<_> = digits.iter().map(Secret::<Rq>::from_signed).collect();
        for (w1, signed) in [(&rings[..], &[][..]), (&[][..], &digits[..])] {
            let hi: Vec<_> = (0..count).map(|p| word(p + 5)).collect();
            let mut low: Vec<_> = (0..16).map(|p| word(p + 77)).collect();
            let mut separate = CompactDigits::new(w1, signed, &weights, 2);
            let mut streamed = CompactDigits { rows: count, lanes: 16, values: SecretVec::zeros(count * 16) };
            let mut previous = None;
            for lanes in [16, 8, 4, 2] {
                let challenge = word(12 + lanes);
                if lanes != 16 {
                    separate.bind(challenge, 2);
                    halve(&mut low, challenge);
                }
                let raw = streamed.update_with_range(lanes, w1, signed, &weights, challenge, &hi, 2, previous.is_some());
                let (got, _) = finish_range_polynomials(raw, &low, previous.as_deref(), challenge);
                let (expected, _) = range_polynomials(count, lanes, &hi, &low, |p| separate.get(p).unwrap(), previous.as_deref(), challenge, 2);
                for (a, b) in got.iter().zip(&*expected) {
                    assert_eq!(a.declassify(Reason::RoundMessage), b.declassify(Reason::RoundMessage));
                }
                previous = Some(expected);
            }
        }
    }
}

#[test]
fn word_split_matches_scalar_ternary_range_messages() {
    use crate::folding::claims::merged::prover::{range_front, range_lines};
    let mut seed = 879128193u64;
    let mut draw = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut field = || E { re: Fq::reduce(draw()), im: Fq::reduce(draw()) };
    let eq: Vec<_> = (0..D).map(|_| field()).collect();
    let r = field();
    let first = range_lines(&eq, &[E::ONE], LOG_SLOTS, 4, 2);
    let second = range_lines(&eq[..D / 2], &[E::ONE - r, r], LOG_SLOTS - 1, 5, 2);
    for (original, n) in [(first, 4), (second, 5)] {
        let packed = crate::support::backend::DigitLines::prepare(&original).unwrap();
        for i in 0..64 {
            let digits = core::array::from_fn(|j| match i {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => {
                    if j % 2 == 0 {
                        1
                    } else {
                        -1
                    }
                }
                _ => ((draw() % 3) as i8) - 1,
            });
            let mut actual = [Secret::new(E::ZERO); 5];
            packed.evaluate(&digits, &mut actual);
            let mut expected = actual;
            range_front(&Secret::<Rq>::from_signed(&digits), 2, &original, &mut expected[..n]);
            assert_eq!(actual.map(|x| x.declassify(Reason::RoundMessage)), expected.map(|x| x.declassify(Reason::RoundMessage)));
        }
    }
}
