//! The weight table and its parts against the verifier's sums and the scalar weights.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq};

use super::{ELEMENTS, Rng, fixture, pinned, toy_setup};
use crate::compress::key::{KAPPA, SEED, weight_table};
use crate::compress::ring::conjugate;
use crate::compress::weights::{self, Challenges, Use, Uses, equality};
use crate::compress::{self, claim, layout_for as layout_of};
use crate::support::sumcheck::eq_at;

#[test]
fn projected_table_agrees_with_the_verifier_at_extension_points() {
    let runs = fixture().runs(&[0, 1]);
    let layout = layout_of(&runs, pinned()).unwrap();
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

#[test]
fn field_zero_tail_deferral_matches_full_dense_for_honest_and_cheating_witnesses() {
    use crate::circuit::ccs::shape::Profile;
    use crate::circuit::ccs::{Ccs, Cell, row};
    use crate::compress::key::coordinates;
    use crate::compress::layout::{LOOKUPS, Layout};
    use crate::compress::lookup::{OUTSIDE, code};
    use crate::compress::prover::{WitnessCells, lookup_tails, table_inverses, verified_live};
    use crate::compress::sumcheck::{self, WEIGHT_CHUNK};
    use crate::compress::transcript::Rounds;
    use crate::folding::{LaneSetup, Layout as LaneLayout};
    use crate::support::commitment::KeySpec;

    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    let blocks = 2 * weights::BLOCKS_PER_TASK;
    let cols = 256usize;
    let lane_layout = LaneLayout::from_spans(cols, blocks, 41, cols, &[]).unwrap();
    let live_blocks = lane_layout.elements_of(cols);
    assert!(live_blocks < weights::BLOCKS_PER_TASK);

    let mut rng = Rng(2026);
    let matrices: Vec<Vec<Cell>> = (0..row::MATRICES)
        .map(|m| {
            (0..64)
                .map(|r| Cell { row: (r * 17 + m) as u32, col: (1 + (r + m) % (cols - 1)) as u32, val: rng.fq() })
                .collect()
        })
        .collect();
    let ccs = Ccs::unpadded(blocks * D, cols, matrices, row::terms(), 2).unwrap();
    let setup = LaneSetup::new(ccs, lane_layout, Profile::V1, KeySpec::Seed(SEED)).unwrap();

    let mut layout = Layout::new_for(&[(blocks, Some(128)), (blocks, Some(256)), (blocks, None), (blocks, None)], &crate::compress::akita::SCHEDULES[1]).unwrap();
    layout.witness_vars = layout.witness_len.next_power_of_two().trailing_zeros() as usize;

    let points: Vec<Vec<E>> = (0..4).map(|_| rng.es(setup.verifier_key().shape().ell())).collect();
    let claims: Vec<compress::Claim<'_>> = (0..4)
        .map(|c| compress::Claim { setup: &setup, point: points[c].clone(), commitment: &[], table: layout.cells[c].table.map(|(b, _)| b) })
        .collect();
    let folded: Vec<[u64; 2]> = (0..blocks * D).map(|_| coordinates(rng.e())).collect();
    let taus = [Fq::reduce(2003), Fq::reduce(2011), Fq::reduce(2017), Fq::reduce(2027)];
    let challenges = Challenges {
        taus,
        omega: rng.e(),
        delta: rng.e(),
        mu: rng.e(),
        psi: core::array::from_fn(|_| rng.e()),
        xi: rng.es(claims.len()),
        lambda: rng.es(claims.len()),
        beta: rng.es(layout.table_witness_vars),
    };
    let tables = table_inverses(&layout, &taus).unwrap();
    let scaled_psi: [E; LOOKUPS] = core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k]));
    let lookup_runs: Vec<_> = tables
        .iter()
        .map(|(claim, slice, inverses)| {
            (*slice, weights::Equality::new(&challenges.beta[..slice.vars]).scaled(challenges.xi[*claim]), challenges.lambda[*claim], inverses.combine(&challenges.psi), inverses.combine(&scaled_psi))
        })
        .collect();

    let mut base_witness = vec![Fq::ZERO; layout.witness_len];
    for (c, cells) in layout.cells.iter().enumerate() {
        let bound = cells.table.map_or(1000, |(b, _)| b);
        for block in 0..live_blocks.min(32) {
            for lane in 0..4 {
                base_witness[cells.witness.offset + block * D + lane] = rng.small(bound);
            }
        }
        if let Some((_, counts)) = cells.table {
            base_witness[counts.offset + c] = Fq::reduce(17 + c as u64);
        }
    }
    let mut base_codes = vec![OUTSIDE; layout.table_witness_len];
    for (_, slice, bound, _) in layout.tables() {
        for (dst, &cell) in base_codes[slice.range()].iter_mut().zip(&base_witness[slice.range()]) {
            *dst = code(cell, bound);
        }
    }

    let challenge_tape = rng.es(layout.witness_vars);
    let run_both = |witness: Vec<Fq>, codes: Vec<u16>, expected_tails: usize, expected_lookup_tails: usize| {
        let make_lookup = |cell: usize| -> [E; 4] {
            for (slice, equality, lambda, inverse, scaled) in &lookup_runs {
                if slice.range().contains(&cell) {
                    let entry = usize::from(codes[cell]);
                    let at = |combined: &Vec<E>| combined.get(entry).copied().unwrap_or(E::ZERO);
                    return [equality.at(cell - slice.offset), *lambda, at(inverse), at(scaled)];
                }
            }
            [E::ZERO; 4]
        };
        let (dense_weights, dense_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &[]).unwrap();
        assert!(dense_tails.is_empty());
        let claim_sum = dense_weights.iter().enumerate().fold(E::ZERO, |acc, (chunk_idx, chunk)| {
            let base = chunk_idx * WEIGHT_CHUNK;
            chunk.iter().enumerate().fold(acc, |acc, (i, &g)| {
                let idx = base + i;
                let w = E::from_base(witness.get(idx).copied().unwrap_or(Fq::ZERO));
                let [check, sum, inv, scaled] = if idx < codes.len() { make_lookup(idx) } else { [E::ZERO; 4] };
                acc + w * (g - check * inv) + check * scaled + sum * inv
            })
        });
        let dense = sumcheck::prove(
            &mut Tape(challenge_tape.iter()),
            sumcheck::First { witness: &witness, weights: dense_weights, initial: None, span: codes.len(), lookup: make_lookup, lookup_tails: &[] },
            claim_sum,
            layout.witness_vars,
            false,
            |_, _| {},
        );

        let wc = WitnessCells::Field(alloc::sync::Arc::new(witness.into_iter().map(Fq::get).collect()));
        let live = verified_live(&layout, &wc, &codes, &claims);
        let (opt_weights, opt_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &live).unwrap();
        assert_eq!(opt_tails.len(), expected_tails);
        for tail in &opt_tails {
            for chunk in &opt_weights[tail.offset()..tail.offset() + tail.count()] {
                assert!(chunk.is_empty());
            }
        }
        let l_tails = lookup_tails(&layout, &tables, &challenges, &opt_tails);
        assert_eq!(l_tails.len(), expected_lookup_tails);
        let deferred = !opt_tails.is_empty();
        let restore = |point: &[E], entries: &mut [[E; 2]]| weights::restore_tails(&opt_tails, challenges.delta, &folded, point, entries);
        let WitnessCells::Field(witness) = wc else { unreachable!() };
        let opt = sumcheck::prove(
            &mut Tape(challenge_tape.iter()),
            sumcheck::First { witness: &witness, weights: opt_weights, initial: None, span: codes.len(), lookup: make_lookup, lookup_tails: &l_tails },
            claim_sum,
            layout.witness_vars,
            deferred,
            restore,
        );
        assert_eq!(opt, dense);
    };

    // 1. Honest zero tail on all four claims (2 running with lookup tables + 2 fresh).
    run_both(base_witness.clone(), base_codes.clone(), 4, 2);

    // 2. Dishonest non-zero cell in a running claim's tail (both with updated and stale code).
    let mut cheat_running = base_witness.clone();
    let bad_running_idx = layout.cells[0].witness.offset + WEIGHT_CHUNK + 777;
    cheat_running[bad_running_idx] = Fq::reduce(5);
    run_both(cheat_running.clone(), base_codes.clone(), 3, 1);
    let mut cheat_running_codes = base_codes.clone();
    cheat_running_codes[bad_running_idx] = code(Fq::reduce(5), 128);
    run_both(cheat_running, cheat_running_codes, 3, 1);

    // 3. Dishonest non-zero cell in a fresh claim's tail (at the very last cell of claim 2).
    let mut cheat_fresh = base_witness.clone();
    let bad_fresh_idx = layout.cells[2].witness.range().end - 1;
    cheat_fresh[bad_fresh_idx] = Fq::reduce(99);
    run_both(cheat_fresh, base_codes.clone(), 3, 2);

    // 4. Dishonest mutated code in a running claim's zero-witness tail.
    let mut cheat_code_only = base_codes.clone();
    let bad_code_idx = layout.cells[1].witness.offset + WEIGHT_CHUNK + 42;
    cheat_code_only[bad_code_idx] = code(Fq::reduce(7), 256);
    run_both(base_witness.clone(), cheat_code_only, 3, 1);

    // 5. Dishonest mutated code at the VERY LAST index of a deferred chunk.
    let mut cheat_last_code = base_codes.clone();
    let last_code_idx = layout.cells[0].witness.range().end - 1;
    cheat_last_code[last_code_idx] = code(Fq::reduce(1), 128);
    run_both(base_witness.clone(), cheat_last_code, 3, 1);

    // 6. Single non-zero witness element at the VERY FIRST index of the tail (chunk boundary).
    let mut boundary_first = base_witness.clone();
    let first_tail_idx = layout.cells[0].witness.offset + WEIGHT_CHUNK;
    boundary_first[first_tail_idx] = Fq::reduce(3);
    let mut boundary_first_codes = base_codes.clone();
    boundary_first_codes[first_tail_idx] = code(Fq::reduce(3), 128);
    run_both(boundary_first, boundary_first_codes, 3, 1);

    // 7. All claims fully active (zero tail empty: nothing deferred).
    let mut full_witness = base_witness.clone();
    let mut full_codes = base_codes.clone();
    for cells in &layout.cells {
        let last_idx = cells.witness.range().end - 1;
        full_witness[last_idx] = Fq::reduce(1);
        if let Some((bound, _)) = cells.table {
            full_codes[last_idx] = code(Fq::reduce(1), bound);
        }
    }
    run_both(full_witness, full_codes, 0, 0);

    // 8. All-zero witness across all slices (live = minimum chunk boundary; exercises all-deferred tail tasks).
    let zero_witness = vec![Fq::ZERO; layout.witness_len];
    let mut zero_codes = vec![OUTSIDE; layout.table_witness_len];
    for (_, slice, bound, _) in layout.tables() {
        zero_codes[slice.range()].fill(code(Fq::ZERO, bound));
    }
    run_both(zero_witness, zero_codes, 4, 2);
}

#[test]
fn g_zero_tail_handles_heterogeneous_unaligned_slices_and_non_pow2_table_span() {
    use crate::circuit::ccs::{Ccs, Cell};
    use crate::compress::{
        self,
        key::coordinates,
        layout::{LOOKUPS, Layout},
        lookup::{OUTSIDE, code},
        prover::{WitnessCells, lookup_tails, table_inverses, verified_live},
        sumcheck::{self, WEIGHT_CHUNK},
        transcript::Rounds,
        weights::{self, BLOCKS_PER_TASK, Challenges},
    };
    use crate::folding::LaneSetup;
    use super::LaneLayout;
    use crate::{KeySpec, Profile};
    use crate::tests::row;

    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    let make_setup = |blocks: usize, cols: usize, seed_offset: u64| {
        let lane_layout = LaneLayout::from_spans(cols, blocks, 41, cols, &[]).unwrap();
        let mut rng = Rng(3000 + seed_offset);
        let matrices: Vec<Vec<Cell>> = (0..row::MATRICES)
            .map(|m| {
                (0..32)
                    .map(|r| Cell { row: (r * 13 + m) as u32, col: (1 + (r + m) % (cols - 1)) as u32, val: rng.fq() })
                    .collect()
            })
            .collect();
        let ccs = Ccs::unpadded(blocks * D, cols, matrices, row::terms(), 2).unwrap();
        LaneSetup::new(ccs, lane_layout, Profile::V1, KeySpec::Seed(SEED)).unwrap()
    };

    // Claim 0: 4 * BLOCKS_PER_TASK blocks with table (4 chunks).
    // Claim 1: 512 blocks with table (half a chunk -> table_witness_len = 4.5 * WEIGHT_CHUNK, non-pow2 and unaligned!).
    // Claim 2: 2 * BLOCKS_PER_TASK blocks without table (aligned after zero gap!).
    // Claim 3: 4 * BLOCKS_PER_TASK blocks without table (fully active).
    let b0 = 4 * BLOCKS_PER_TASK;
    let b1 = BLOCKS_PER_TASK / 2;
    let b2 = 2 * BLOCKS_PER_TASK;
    let b3 = 4 * BLOCKS_PER_TASK;
    let setup0 = make_setup(b0, 256, 0);
    let setup1 = make_setup(b1, 128, 1);
    let setup2 = make_setup(b2, 256, 2);
    let setup3 = make_setup(b3, 256, 3);

    let mut layout = Layout::new_for(&[(b0, Some(64)), (b1, Some(32)), (b2, None), (b3, None)], &crate::compress::akita::SCHEDULES[1]).unwrap();
    assert!(!layout.table_witness_len.is_power_of_two());
    assert!(!layout.table_witness_len.is_multiple_of(WEIGHT_CHUNK));
    layout.witness_vars = layout.witness_len.next_power_of_two().trailing_zeros() as usize;

    let mut rng = Rng(4040);
    let setups = [&setup0, &setup1, &setup2, &setup3];
    let points: Vec<Vec<E>> = setups.iter().map(|s| rng.es(s.verifier_key().shape().ell())).collect();
    let claims: Vec<compress::Claim<'_>> = setups
        .iter()
        .enumerate()
        .map(|(c, &setup)| compress::Claim {
            setup,
            point: points[c].clone(),
            commitment: &[],
            table: layout.cells[c].table.map(|(b, _)| b),
        })
        .collect();
    let max_blocks = layout.cells.iter().map(|c| c.blocks).max().unwrap();
    let folded: Vec<[u64; 2]> = (0..max_blocks * D).map(|_| coordinates(rng.e())).collect();
    let taus = [Fq::reduce(2003), Fq::reduce(2011), Fq::reduce(2017), Fq::reduce(2027)];
    let challenges = Challenges {
        taus,
        omega: rng.e(),
        delta: rng.e(),
        mu: rng.e(),
        psi: core::array::from_fn(|_| rng.e()),
        xi: rng.es(claims.len()),
        lambda: rng.es(claims.len()),
        beta: rng.es(layout.table_witness_vars),
    };
    let tables = table_inverses(&layout, &taus).unwrap();
    let scaled_psi: [E; LOOKUPS] = core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k]));
    let lookup_runs: Vec<_> = tables
        .iter()
        .map(|(claim, slice, inverses)| {
            (
                *slice,
                weights::Equality::new(&challenges.beta[..slice.vars]).scaled(challenges.xi[*claim]),
                challenges.lambda[*claim],
                inverses.combine(&challenges.psi),
                inverses.combine(&scaled_psi),
            )
        })
        .collect();

    // Heterogeneous live patterns:
    // - Claim 0 (3 chunks): non-zero in chunk 1 (unaligned cell WEIGHT_CHUNK + 37), chunk 2 deferred.
    // - Claim 1 (0.5 chunk): active, cannot defer.
    // - Claim 2 (2 chunks): all-zero (chunk 1 deferred).
    // - Claim 3 (3 chunks): non-zero at last cell of chunk 2 (fully active, nothing deferred).
    let mut witness = vec![Fq::ZERO; layout.witness_len];
    witness[layout.cells[0].witness.offset + WEIGHT_CHUNK + 37] = Fq::reduce(11);
    witness[layout.cells[1].witness.offset + 5] = Fq::reduce(7);
    witness[layout.cells[3].witness.offset + b3 * D - 1] = Fq::reduce(19);
    for (c, cells) in layout.cells.iter().enumerate() {
        if let Some((_, counts)) = cells.table {
            witness[counts.offset + c] = Fq::reduce(3 + c as u64);
        }
    }
    let mut codes = vec![OUTSIDE; layout.table_witness_len];
    for (_, slice, bound, _) in layout.tables() {
        for (dst, &cell) in codes[slice.range()].iter_mut().zip(&witness[slice.range()]) {
            *dst = code(cell, bound);
        }
    }

    let make_lookup = |cell: usize| -> [E; 4] {
        for (slice, equality, lambda, inverse, scaled) in &lookup_runs {
            if slice.range().contains(&cell) {
                let entry = usize::from(codes[cell]);
                let at = |combined: &Vec<E>| combined.get(entry).copied().unwrap_or(E::ZERO);
                return [equality.at(cell - slice.offset), *lambda, at(inverse), at(scaled)];
            }
        }
        [E::ZERO; 4]
    };

    let (dense_weights, dense_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &[]).unwrap();
    assert!(dense_tails.is_empty());
    let claim_sum = dense_weights.iter().enumerate().fold(E::ZERO, |acc, (chunk_idx, chunk)| {
        let base = chunk_idx * WEIGHT_CHUNK;
        chunk.iter().enumerate().fold(acc, |acc, (i, &g)| {
            let idx = base + i;
            let w = E::from_base(witness.get(idx).copied().unwrap_or(Fq::ZERO));
            let [check, sum, inv, scaled] = if idx < codes.len() { make_lookup(idx) } else { [E::ZERO; 4] };
            acc + w * (g - check * inv) + check * scaled + sum * inv
        })
    });

    let challenge_tape = rng.es(layout.witness_vars);
    let dense = sumcheck::prove(
        &mut Tape(challenge_tape.iter()),
        sumcheck::First { witness: &witness, weights: dense_weights, initial: None, span: codes.len(), lookup: make_lookup, lookup_tails: &[] },
        claim_sum,
        layout.witness_vars,
        false,
        |_, _| {},
    );

    let wc = WitnessCells::Field(alloc::sync::Arc::new(witness.into_iter().map(Fq::get).collect()));
    let live = verified_live(&layout, &wc, &codes, &claims);
    let (opt_weights, opt_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &live).unwrap();
    // Claim 0 defers chunks 2..4 (2 chunks), Claim 2 defers chunk 1 (1 chunk); Claims 1 and 3 defer nothing.
    assert_eq!(opt_tails.len(), 2);
    let l_tails = lookup_tails(&layout, &tables, &challenges, &opt_tails);
    assert_eq!(l_tails.len(), 1);
    assert_eq!(l_tails[0].chunk_check.len(), 2);
    let restore = |point: &[E], entries: &mut [[E; 2]]| weights::restore_tails(&opt_tails, challenges.delta, &folded, point, entries);
    let WitnessCells::Field(witness) = wc else { unreachable!() };
    let opt = sumcheck::prove(
        &mut Tape(challenge_tape.iter()),
        sumcheck::First { witness: &witness, weights: opt_weights, initial: None, span: codes.len(), lookup: make_lookup, lookup_tails: &l_tails },
        claim_sum,
        layout.witness_vars,
        true,
        restore,
    );
    assert_eq!(opt, dense);
}

#[test]
fn deferred_lookup_padding_chunk_matches_dense_on_fallback_and_fast_paths() {
    use crate::circuit::ccs::shape::Profile;
    use crate::circuit::ccs::{Ccs, Cell, row};
    use crate::compress::key::coordinates;
    use crate::compress::layout::{LOOKUPS, Layout};
    use crate::compress::lookup::{OUTSIDE, code};
    use crate::compress::prover::{WitnessCells, lookup_tails, table_inverses, verified_live};
    use crate::compress::sumcheck::{self, LookupSlice, StructuredLookup, WEIGHT_CHUNK};
    use crate::compress::transcript::Rounds;
    use crate::compress::weights::BLOCKS_PER_TASK;
    use crate::folding::{LaneSetup, Layout as LaneLayout};
    use crate::support::commitment::KeySpec;

    struct Tape<'a>(std::slice::Iter<'a, E>);
    impl Rounds<4> for Tape<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    fn lane_setup(blocks: usize, cols: usize, seed: u64) -> LaneSetup {
        let lane_layout = LaneLayout::from_spans(cols, blocks, 41, cols, &[]).unwrap();
        let mut rng = Rng(seed);
        let matrices = (0..row::MATRICES)
            .map(|m| (0..32).map(|r| Cell { row: (r * 13 + m) as u32, col: (1 + (r + m) % (cols - 1)) as u32, val: rng.fq() }).collect())
            .collect();
        let ccs = Ccs::unpadded(blocks * D, cols, matrices, row::terms(), 2).unwrap();
        LaneSetup::new(ccs, lane_layout, Profile::V1, KeySpec::Seed(SEED)).unwrap()
    }

    fn check(specs: &[(&LaneSetup, usize, Option<u64>)], fast: bool) {
        let shape: Vec<_> = specs.iter().map(|&(_, blocks, bound)| (blocks, bound)).collect();
        let mut layout = Layout::new_for(&shape, &crate::compress::akita::SCHEDULES[1]).unwrap();
        layout.witness_vars = layout.witness_len.next_power_of_two().trailing_zeros() as usize;
        let padded = layout.cells[0];
        assert_eq!((padded.blocks, padded.witness.len()), (3 * BLOCKS_PER_TASK, 4 * WEIGHT_CHUNK));
        let first_chunk = padded.witness.offset / WEIGHT_CHUNK;

        let mut rng = Rng(5150);
        let claims: Vec<compress::Claim<'_>> = specs
            .iter()
            .zip(&layout.cells)
            .map(|(&(setup, _, _), cells)| compress::Claim {
                setup,
                point: rng.es(setup.verifier_key().shape().ell()),
                commitment: &[],
                table: cells.table.map(|(bound, _)| bound),
            })
            .collect();
        let blocks = layout.cells.iter().map(|cells| cells.blocks).max().unwrap();
        let folded: Vec<[u64; 2]> = (0..blocks * D).map(|_| coordinates(rng.e())).collect();
        let taus = [Fq::reduce(2003), Fq::reduce(2011), Fq::reduce(2017), Fq::reduce(2027)];
        let challenges = Challenges {
            taus,
            omega: rng.e(),
            delta: rng.e(),
            mu: rng.e(),
            psi: core::array::from_fn(|_| rng.e()),
            xi: rng.es(claims.len()),
            lambda: rng.es(claims.len()),
            beta: rng.es(layout.table_witness_vars),
        };
        let tables = table_inverses(&layout, &taus).unwrap();

        let mut witness = vec![Fq::ZERO; layout.witness_len];
        for (c, cells) in layout.cells.iter().enumerate() {
            let bound = cells.table.map_or(1000, |(bound, _)| bound);
            for cell in &mut witness[cells.witness.offset..][..D] {
                *cell = rng.small(bound);
            }
            if let Some((_, counts)) = cells.table {
                witness[counts.offset + c] = Fq::reduce(3 + c as u64);
            }
        }
        let mut codes = vec![OUTSIDE; layout.table_witness_len];
        for (_, slice, bound, _) in layout.tables() {
            for (dst, &cell) in codes[slice.range()].iter_mut().zip(&witness[slice.range()]) {
                *dst = code(cell, bound);
            }
        }

        let scaled_psi: [E; LOOKUPS] = core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k]));
        let slices: Vec<LookupSlice<'_>> = tables
            .iter()
            .map(|(claim, slice, inverses)| LookupSlice {
                slice: *slice,
                beta: &challenges.beta[..slice.vars],
                xi: challenges.xi[*claim],
                lambda: challenges.lambda[*claim],
                inverse: inverses.combine(&challenges.psi),
                scaled: inverses.combine(&scaled_psi),
            })
            .collect();
        let equalities: Vec<_> = slices.iter().map(|s| weights::Equality::new(s.beta).scaled(s.xi)).collect();
        let dense_lookup = |cell: usize| -> [E; 4] {
            slices.iter().zip(&equalities).find(|(s, _)| s.slice.range().contains(&cell)).map_or([E::ZERO; 4], |(s, equality)| {
                let entry = usize::from(codes[cell]);
                [equality.at(cell - s.slice.offset), s.lambda, s.inverse[entry], s.scaled[entry]]
            })
        };

        let (dense_weights, dense_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &[]).unwrap();
        assert!(dense_tails.is_empty());
        let claim_sum = dense_weights.iter().flatten().enumerate().fold(E::ZERO, |sum, (cell, &g)| {
            let w = E::from_base(witness[cell]);
            let [check, total, inverse, scaled] = dense_lookup(cell);
            sum + w * (g - check * inverse) + check * scaled + total * inverse
        });
        let tape = rng.es(layout.witness_vars);
        let dense = sumcheck::prove(
            &mut Tape(tape.iter()),
            sumcheck::First { witness: &witness, weights: dense_weights, initial: None, span: codes.len(), lookup: dense_lookup, lookup_tails: &[] },
            claim_sum,
            layout.witness_vars,
            false,
            |_, _| {},
        );

        let stored = WitnessCells::Field(alloc::sync::Arc::new(witness.iter().map(|value| value.get()).collect()));
        let live = verified_live(&layout, &stored, &codes, &claims);
        let (opt_weights, opt_tails) = weights::table(&claims, &layout, &challenges, &folded, &mut [], &live).unwrap();
        let padded_tail = opt_tails.iter().find(|tail| tail.claim() == 0).expect("the padded claim defers its zero chunks");
        assert_eq!((padded_tail.offset(), padded_tail.count()), (first_chunk + 1, 2));
        assert_eq!(opt_weights[first_chunk + 3], vec![E::ZERO; WEIGHT_CHUNK]);
        let l_tails = lookup_tails(&layout, &tables, &challenges, &opt_tails);
        assert_eq!(l_tails.iter().map(|tail| (tail.offset, tail.chunk_check.len())).collect::<Vec<_>>(), [(first_chunk + 1, 2)]);
        let restore = |point: &[E], entries: &mut [[E; 2]]| weights::restore_tails(&opt_tails, challenges.delta, &folded, point, entries);
        let WitnessCells::Field(stored) = stored else { unreachable!() };
        let lookup = StructuredLookup { codes: &codes, slices };
        assert_eq!(sumcheck::fast_path_block_vars(&stored[..layout.witness_len], &opt_weights, &lookup, layout.witness_vars, true).is_some(), fast);
        let opt = sumcheck::prove_structured(&mut Tape(tape.iter()), &stored[..layout.witness_len], opt_weights, lookup, claim_sum, layout.witness_vars, true, restore, &l_tails);
        assert_eq!(opt, dense);
    }

    let padded = lane_setup(4 * BLOCKS_PER_TASK, 256, 6000);
    let small = lane_setup(BLOCKS_PER_TASK / 2, 128, 6001);
    let plain = lane_setup(2 * BLOCKS_PER_TASK, 256, 6002);
    check(&[(&padded, 3 * BLOCKS_PER_TASK, Some(64)), (&small, BLOCKS_PER_TASK / 2, Some(32)), (&plain, 2 * BLOCKS_PER_TASK, None)], false);
    check(&[(&padded, 3 * BLOCKS_PER_TASK, Some(64)), (&plain, 2 * BLOCKS_PER_TASK, None)], true);
}
