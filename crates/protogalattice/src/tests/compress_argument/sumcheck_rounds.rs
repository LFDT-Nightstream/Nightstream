//! The sum-checks' main, key, compact fresh and signed first rounds against dense tables.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq};

use super::{Rng, assignment, toy_setup};
use crate::support::backend::{Cpu, Reason};
use crate::compress::key::SEED;
use crate::compress::weights::equality;
use crate::folding::LaneFresh;

/// Compare each polynomial sent by the blocked prover against the six dense multilinear tables.
#[test]
fn main_rounds_match_dense_cube_across_block_boundary() {
    use crate::compress::{sumcheck, transcript::Rounds};
    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    fn combine([w, g, check, sum, inverse, scaled]: [E; 6]) -> E {
        w * (g - check * inverse) + check * scaled + sum * inverse
    }

    let mut rng = Rng(475);
    let chunk = sumcheck::WEIGHT_CHUNK;
    for (cells, weights, span) in [
        (1_usize, 1_usize, 0_usize),
        (4, 7, 3),
        (chunk + 7, chunk + 3, 0),
        (chunk + 7, chunk + 3, chunk + 1),
        (2 * chunk + 1, 2 * chunk + 1, 0),
    ] {
        let size = cells.max(weights).next_power_of_two().max(2);
        let deferred = cells == 2 * chunk + 1;
        let mut witness = (0..cells).map(|_| rng.fq()).collect::<Vec<_>>();
        if deferred { witness[..sumcheck::WEIGHT_CHUNK].fill(Fq::ZERO); }
        let weights = rng.es(weights);
        let lookup = (0..span)
            .map(|_| core::array::from_fn(|_| rng.e()))
            .collect::<Vec<[E; 4]>>();
        let mut table = (0..size)
            .map(|i| {
                let [c, s, a, b] = lookup.get(i).copied().unwrap_or([E::ZERO; 4]);
                [
                    E::from_base(witness.get(i).copied().unwrap_or(Fq::ZERO)),
                    weights.get(i).copied().unwrap_or(E::ZERO),
                    c,
                    s,
                    a,
                    b,
                ]
            })
            .collect::<Vec<_>>();
        let point = rng.es(size.ilog2() as usize);
        let claim = table
            .iter()
            .copied()
            .map(combine)
            .fold(E::ZERO, |a, b| a + b);
        let mut chunks: Vec<_> = weights.chunks(sumcheck::WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
        if deferred { chunks[0].clear(); }
        let first = sumcheck::First {
            initial:None,
            witness: &witness,
            weights: chunks,
            span,
            lookup: |i: usize| lookup[i],
            lookup_tails: &[],
        };
        let restore = |prefix: &[E], entries: &mut [[E; 2]]| {
            let half = sumcheck::WEIGHT_CHUNK / 2;
            let equality = equality(prefix, half);
            for (i, entry) in entries[..2].iter_mut().enumerate() {
                entry[1] = crate::compress::ring::dot(&weights[i * half..(i + 1) * half], &equality);
            }
        };
        let (messages, challenges, final_witness) =
            sumcheck::prove(&mut Tape(point.iter()), first, claim, point.len(), deferred, restore);
        assert_eq!(challenges, point);
        for (message, challenge) in messages.iter().zip(point) {
            let bind = |pair: &[[E; 6]], x| {
                core::array::from_fn(|i| pair[0][i] + x * (pair[1][i] - pair[0][i]))
            };
            for x in [0, 1, 2, 3].map(|x| E::from_base(Fq::reduce(x))) {
                let expected = table
                    .as_chunks::<2>().0.iter()
                    .map(|pair| combine(bind(pair, x)))
                    .fold(E::ZERO, |a, b| a + b);
                assert_eq!(crate::support::sumcheck::eval(message, x), expected);
            }
            table = table
                .as_chunks::<2>().0.iter()
                .map(|pair| bind(pair, challenge))
                .collect();
        }
        assert_eq!(final_witness, table[0][0]);
    }
}

#[test]
fn separable_key_weights_match_every_dense_round_and_the_full_opening() {
    use crate::compress::sumcheck::{prove_key_product, prove_product, weighted_lanes};
    use crate::compress::transcript::Rounds;

    struct Fixed<'a>(&'a [E]);
    impl Rounds<3> for Fixed<'_> {
        fn round(&mut self, _: &[E; 3]) -> E {
            let (challenge, rest) = self.0.split_first().unwrap();
            self.0 = rest;
            *challenge
        }
    }
    let mut rng = Rng(753);
    let form = core::array::from_fn(|_| rng.e());
    let folded = rng.es(D * 16);
    let rounds = folded.len().ilog2() as usize;
    let challenges = rng.es(rounds);
    for len in [1, 3, 16] {
        let blocks = rng.es(len);
        let weights = blocks.iter().flat_map(|&block| form.map(|x| x * block)).collect::<Vec<_>>();
        let claim = crate::compress::ring::dot(&weights, &folded);
        let words: Vec<_> = folded.iter().copied().map(crate::compress::key::coordinates).collect();
        let lanes = weighted_lanes(&words, &blocks);
        assert_eq!(crate::compress::ring::dot(&lanes, &form), claim);
        let expected = prove_product(&mut Fixed(&challenges), folded.clone(), weights, claim, rounds);
        let mut transcript = Fixed(&challenges);
        let product = |v, w, claim, rounds| prove_product(&mut transcript, v, w, claim, rounds);
        assert_eq!(prove_key_product(product, words, &lanes, &form, blocks, claim, rounds), expected);
    }
}

#[test]
fn compact_fresh_rounds_and_claims_match_the_field_witness() {
    let (setup, original) = toy_setup(19, SEED);
    let cpu = Cpu::default().with_threads(2);
    let rounds = setup.verifier_key().shape().ell();
    let mut rng = Rng(111);
    let alpha = rng.es(rounds);
    let gamma = rng.e();
    let challenges = rng.es(rounds);
    for invalid in [false, true] {
        let mut z = original.clone();
        if invalid {
            z[9] = Fq::reduce(1 << 40);
        }
        let (field, _) = LaneFresh::new(&setup, &cpu, assignment(&z)).unwrap();
        let (mut small, _) = LaneFresh::new(&setup, &cpu, assignment(&z)).unwrap();
        let mut digits = vec![0; field.witness().len() * D];
        assert_eq!(small.move_ternary_digits(&mut []), None);
        assert_eq!(small.move_ternary_digits(&mut digits), Some(field.witness().len()));
        let execute = |instance: &LaneFresh<'_>, bytes: &[i8]| {
            let mut coefficients = Vec::new();
            let value = instance.fresh_rounds(bytes, 20, &alpha, gamma, &mut |round| {
                coefficients.push(round.to_vec());
                challenges[coefficients.len() - 1]
            });
            (value, coefficients)
        };
        let reference = execute(&field, &[]);
        assert_eq!(execute(&small, &digits), reference);
        assert_eq!(reference.0.is_err(), invalid);
        if !invalid {
            let point = reference.0.unwrap();
            let a = cpu.fresh_claim_values(&setup, field.witness(), &[], &point, 1 << 20, 12).0;
            let b = cpu.fresh_claim_values(&setup, small.witness(), &digits, &point, 1 << 20, 12).0;
            assert_eq!(a.declassify(Reason::Claims), b.declassify(Reason::Claims));
        }
    }
}

#[test]
fn signed_first_round_matches_dense_products_at_both_i8_limits() {
    let digits = [-128i8, 127, 127, -128, -2, 2, 2, 0, 0, 0];
    let mut rng = Rng(431);
    let weights = rng.es(digits.len());
    let mut expected = [E::ZERO; 2];
    for (&[a, b], &[low, high]) in digits.as_chunks::<2>().0.iter().zip(weights.as_chunks::<2>().0) {
        let (a, b) = (Fq::from_i64(i64::from(a)), Fq::from_i64(i64::from(b)));
        expected[0] += low.scale(a);
        expected[1] += (high - low).scale(b - a);
    }
    assert_eq!(&crate::compress::sumcheck::signed_pair_sums::<false>(&weights, &digits)[..2], &expected);
}

#[test]
fn deferred_lookup_tails_match_dense_cube() {
    use crate::compress::sumcheck::{self, LookupTail, WEIGHT_CHUNK, WEIGHT_CHUNK_VARS};
    use crate::compress::transcript::Rounds;
    use crate::support::sumcheck::eq_at;

    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    let mut rng = Rng(911);
    let total_chunks = 6usize;
    let span_chunks = 4usize;
    let span = span_chunks * WEIGHT_CHUNK;
    let tail_counts = 13usize;
    let total_cells = total_chunks * WEIGHT_CHUNK + tail_counts;
    let size = total_cells.next_power_of_two();
    let rounds = size.ilog2() as usize;

    let mut witness = vec![Fq::ZERO; total_cells];
    for chunk_idx in [0usize, 2, 4] {
        let base = chunk_idx * WEIGHT_CHUNK;
        for i in 0..512 {
            witness[base + i] = rng.fq();
        }
    }
    for i in 0..tail_counts {
        witness[total_chunks * WEIGHT_CHUNK + i] = rng.fq();
    }
    let weights = rng.es(total_cells);

    let beta = rng.es(WEIGHT_CHUNK_VARS + 1);
    let xi = [rng.e(), rng.e()];
    let lambda = [rng.e(), rng.e()];
    let inv_zero = [rng.e(), rng.e()];
    let scaled_zero = [rng.e(), rng.e()];
    let inv_live = [rng.e(), rng.e()];
    let scaled_live = [rng.e(), rng.e()];

    let lookup_fn = |cell: usize| -> [E; 4] {
        if cell >= span {
            return [E::ZERO; 4];
        }
        let claim = cell / (2 * WEIGHT_CHUNK);
        let local = cell - claim * 2 * WEIGHT_CHUNK;
        let check = xi[claim] * eq_at(&beta, local);
        if witness[cell] == Fq::ZERO {
            [check, lambda[claim], inv_zero[claim], scaled_zero[claim]]
        } else {
            [check, lambda[claim], inv_live[claim], scaled_live[claim]]
        }
    };

    let claim = (0..total_cells).fold(E::ZERO, |acc, i| {
        let w = E::from_base(witness[i]);
        let g = weights[i];
        let [check, sum, inv, scaled] = lookup_fn(i);
        acc + w * (g - check * inv) + check * scaled + sum * inv
    });

    let point = rng.es(rounds);
    let dense_chunks: Vec<_> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
    let (dense_msgs, dense_pt, dense_w) = sumcheck::prove(
        &mut Tape(point.iter()),
        sumcheck::First { witness: &witness, weights: dense_chunks.clone(), initial: None, span, lookup: lookup_fn, lookup_tails: &[] },
        claim,
        rounds,
        false,
        |_, _| {},
    );

    let mut deferred_chunks = dense_chunks;
    for chunk_idx in [1usize, 3, 5] {
        deferred_chunks[chunk_idx].clear();
    }
    let beta_low: [E; WEIGHT_CHUNK_VARS] = beta[..WEIGHT_CHUNK_VARS].try_into().unwrap();
    let lookup_tails = [0usize, 1]
        .map(|c| {
            let chunk_check = vec![xi[c] * eq_at(&beta[WEIGHT_CHUNK_VARS..], 1)];
            LookupTail {
                offset: 2 * c + 1,
                beta_low,
                check_sum: chunk_check[0],
                chunk_check,
                lambda: lambda[c],
                inverse: inv_zero[c],
                scaled: scaled_zero[c],
            }
        });
    let restore = |prefix: &[E], entries: &mut [[E; 2]]| {
        let half = WEIGHT_CHUNK / 2;
        let eq = equality(prefix, half);
        for chunk_idx in [1usize, 3, 5] {
            for h in 0..2 {
                let start = chunk_idx * WEIGHT_CHUNK + h * half;
                entries[2 * chunk_idx + h][1] = crate::compress::ring::dot(&weights[start..start + half], &eq);
            }
        }
    };
    let (fast_msgs, fast_pt, fast_w) = sumcheck::prove(
        &mut Tape(point.iter()),
        sumcheck::First { witness: &witness, weights: deferred_chunks, initial: None, span, lookup: lookup_fn, lookup_tails: &lookup_tails },
        claim,
        rounds,
        true,
        restore,
    );

    assert_eq!(fast_msgs, dense_msgs);
    assert_eq!(fast_pt, dense_pt);
    assert_eq!(fast_w, dense_w);
}

#[test]
fn deferred_sumcheck_preserves_trailing_empty_chunks_on_empty_or_short_witness() {
    use crate::compress::sumcheck::{self, LookupTail, WEIGHT_CHUNK, WEIGHT_CHUNK_VARS};
    use crate::compress::transcript::Rounds;
    use crate::support::sumcheck::eq_at;

    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    let mut rng = Rng(1913);
    for (chunks_total, active_prefix_len, has_lookup) in [
        (2usize, 0usize, false),
        (2, 0, true),
        (2, WEIGHT_CHUNK / 2, false),
        (3, WEIGHT_CHUNK / 2, true),
    ] {
        let total_cells = chunks_total * WEIGHT_CHUNK;
        let rounds = total_cells.next_power_of_two().ilog2() as usize;
        let span = if has_lookup { total_cells } else { 0 };
        let witness = (0..active_prefix_len).map(|_| rng.fq()).collect::<Vec<_>>();
        let weights = rng.es(total_cells);
        let beta = rng.es(rounds);
        let xi = rng.e();
        let lambda = rng.e();
        let inv_zero = rng.e();
        let scaled_zero = rng.e();
        let inv_live = rng.e();
        let scaled_live = rng.e();

        let lookup_fn = |cell: usize| -> [E; 4] {
            if !has_lookup || cell >= span {
                return [E::ZERO; 4];
            }
            let check = xi * eq_at(&beta, cell);
            if witness.get(cell).copied().unwrap_or(Fq::ZERO) == Fq::ZERO {
                [check, lambda, inv_zero, scaled_zero]
            } else {
                [check, lambda, inv_live, scaled_live]
            }
        };

        let claim = (0..total_cells).fold(E::ZERO, |acc, i| {
            let w = E::from_base(witness.get(i).copied().unwrap_or(Fq::ZERO));
            let g = weights[i];
            let [check, sum, inv, scaled] = lookup_fn(i);
            acc + w * (g - check * inv) + check * scaled + sum * inv
        });

        let point = rng.es(rounds);
        let dense_chunks: Vec<_> = weights.chunks(WEIGHT_CHUNK).map(<[E]>::to_vec).collect();
        let (dense_msgs, dense_pt, dense_w) = sumcheck::prove(
            &mut Tape(point.iter()),
            sumcheck::First {
                witness: &witness,
                weights: dense_chunks.clone(),
                initial: None,
                span,
                lookup: lookup_fn,
                lookup_tails: &[],
            },
            claim,
            rounds,
            false,
            |_, _| {},
        );

        let first_deferred = if active_prefix_len == 0 { 0 } else { 1 };
        let mut deferred_chunks = dense_chunks;
        for chunk in &mut deferred_chunks[first_deferred..] {
            chunk.clear();
        }
        let beta_low: [E; WEIGHT_CHUNK_VARS] = beta[..WEIGHT_CHUNK_VARS].try_into().unwrap();
        let beta_hi = &beta[WEIGHT_CHUNK_VARS..];
        let lookup_tails: Vec<LookupTail> = if has_lookup {
            let chunk_check: Vec<E> = (first_deferred..chunks_total).map(|t| xi * eq_at(beta_hi, t)).collect();
            let check_sum = chunk_check.iter().copied().fold(E::ZERO, |a, b| a + b);
            vec![LookupTail {
                offset: first_deferred,
                beta_low,
                chunk_check,
                check_sum,
                lambda,
                inverse: inv_zero,
                scaled: scaled_zero,
            }]
        } else {
            Vec::new()
        };
        let restore = |prefix: &[E], entries: &mut [[E; 2]]| {
            let half = WEIGHT_CHUNK / 2;
            let eq = equality(prefix, half);
            for chunk_idx in first_deferred..chunks_total {
                for h in 0..2 {
                    let start = chunk_idx * WEIGHT_CHUNK + h * half;
                    entries[2 * chunk_idx + h][1] = crate::compress::ring::dot(&weights[start..start + half], &eq);
                }
            }
        };
        let (fast_msgs, fast_pt, fast_w) = sumcheck::prove(
            &mut Tape(point.iter()),
            sumcheck::First {
                witness: &witness,
                weights: deferred_chunks,
                initial: None,
                span,
                lookup: lookup_fn,
                lookup_tails: &lookup_tails,
            },
            claim,
            rounds,
            true,
            restore,
        );
        assert_eq!(fast_msgs, dense_msgs, "chunks={chunks_total} active={active_prefix_len} lookup={has_lookup}");
        assert_eq!(fast_pt, dense_pt);
        assert_eq!(fast_w, dense_w);
    }
}
