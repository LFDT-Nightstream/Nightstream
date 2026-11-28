//! Lean `Spec.Nebula.WasmSize`, `WasmSize.segmentBits_eq`, `WasmSize.segmentBits_succ_lt`,
//! `WasmSize.steps_le_light`.

use neo_wasm::nebula::WasmSize;
use nightstream::nebula::Geometry;
use serde_json::Value;

#[test]
fn each_wasm_size_has_the_lean_geometry_and_rows() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json"
    );
    let lean: Value =
        serde_json::from_slice(&std::fs::read(path).expect("Lean memory gate file")).expect("Lean memory gate JSON");
    assert_eq!(lean[0].as_u64(), Some(1), "Lean memory gate schema");
    let sizes = lean[3].as_array().expect("sizes");
    assert_eq!(sizes.len(), WasmSize::ALL.len());
    for (size, row) in WasmSize::ALL.into_iter().zip(sizes) {
        let row: Vec<usize> = row
            .as_array()
            .expect("numbers")
            .iter()
            .map(|number| usize::try_from(number.as_u64().expect("a natural number")).expect("usize"))
            .collect();
        let geometry = Geometry {
            r: row[0],
            mu: row[1],
            w_ts: row[2],
            b_ops: row[3],
            b_scan: row[4],
            n: row[5],
            s_max: row[6],
        };
        assert_eq!(size.geometry(), geometry, "{size:?}");
        assert_eq!(size.rows().get(), row[9], "{size:?}");
        assert_eq!(row[10], 1, "{size:?}: Lean S_max · N ≤ cap + 1");
    }
}

#[test]
fn independent_base_and_extension_fingerprints_have_the_candidate_memory_budget() {
    use neo_math::F;
    use p3_field::{Field, PrimeCharacteristicRing, PrimeField};

    let denominator = F::order().pow(3);
    let draws = (F::ONE.as_canonical_biguint() << 128usize) + 1u64;
    for (size, bits) in [
        (WasmSize::Micro, 158),
        (WasmSize::Small, 158),
        (WasmSize::Medium, 157),
        (WasmSize::Large, 156),
    ] {
        let geometry = size.geometry();
        let charge = (geometry.s_max as u64) * (2 * geometry.max_tuples() as u64).pow(2);
        let reciprocal = &denominator / charge;
        assert_eq!(reciprocal.bits() - 1, bits, "{size:?}");
        let full_work_budget = &draws * charge;
        assert!((full_work_budget << 28usize) < denominator, "{size:?}");
        let allowed_draws = &reciprocal >> 128usize;
        assert!(allowed_draws >= 441_421_356u64.into(), "{size:?}");
        if size == WasmSize::Large {
            assert_eq!(allowed_draws, 441_421_356u64.into());
        }
        assert_eq!(geometry.segments_security_bits(), 109, "{size:?}");
    }
}

#[test]
fn two_quadratic_points_check_the_same_encoded_memory_records() {
    use neo_math::{F, K};
    use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField, PrimeField64};

    let point = |timestamp: u32, index: u64, value: u32| {
        assert!(timestamp < 1 << 31);
        assert!(index < F::ORDER_U64);
        let packed = (u64::from(timestamp) << 32) + u64::from(value);
        K::from_basis_coefficients_slice(&[F::from_u64(index), F::from_u64(packed)]).unwrap()
    };
    let common = point(0, F::ORDER_U64 - 1, 0);
    let end = point((1 << 31) - 1, 0, u32::MAX);
    let coordinates: &[F] = end.as_basis_coefficients_slice();
    assert_eq!(coordinates, &[F::ZERO, F::from_u64((1 << 63) - 1)]);
    let altered = point((1 << 31) - 1, 0, u32::MAX - 1);
    let product = |x: K, records: [K; 2]| records.into_iter().map(|record| x - record).product::<K>();
    for x in [common, end] {
        assert_eq!(product(x, [common, end]), product(x, [end, common]));
    }
    assert_eq!(product(common, [common, end]), product(common, [common, altered]));
    assert_ne!(product(end, [common, end]), product(end, [common, altered]));

    let denominator = K::order().pow(2);
    assert_eq!(denominator, F::order().pow(4));
    let draws = (F::ONE.as_canonical_biguint() << 128usize) + 1u64;
    for (size, bits) in [
        (WasmSize::Micro, 224),
        (WasmSize::Small, 224),
        (WasmSize::Medium, 223),
        (WasmSize::Large, 222),
    ] {
        let geometry = size.geometry();
        let charge = (geometry.s_max as u64) * (geometry.max_tuples() as u64).pow(2);
        assert_eq!((&denominator / charge).bits() - 1, bits, "{size:?}");
        assert!(((&draws * charge) << 94usize) < denominator, "{size:?}");
    }
}

#[test]
fn three_base_points_check_the_packed_memory_records_at_each_wasm_size() {
    use neo_math::F;
    use p3_field::{Field, PrimeCharacteristicRing, PrimeField, PrimeField64};

    let q = F::order();
    let calls = (F::ONE.as_canonical_biguint() << 128usize) + (1u128 << 64) + 1u64;
    for (size, three_bits, mixed_bits) in [
        (WasmSize::Micro, 147, 160),
        (WasmSize::Small, 147, 160),
        (WasmSize::Medium, 145, 159),
        (WasmSize::Large, 143, 158),
    ] {
        let geometry = size.geometry();
        let stamps = 1u64 << geometry.w_ts;
        let cells = geometry.cells() as u64;
        let capacity = (u128::from(cells) * u128::from(stamps)) << 32;
        assert!(capacity <= u128::from(F::ORDER_U64));
        let encode = |stamp: u64, index: u64, value: u32| {
            assert!(stamp < stamps && index < cells);
            let packed = ((index * stamps + stamp) << 32) + u64::from(value);
            F::from_u64(packed)
        };
        assert_eq!(
            u128::from(encode(stamps - 1, cells - 1, u32::MAX).as_canonical_u64()),
            capacity - 1
        );
        let first = encode(0, 0, 0);
        let second = encode(0, cells - 1, 0);
        let write = encode(1, cells - 1, 4);
        let changed = encode(1, cells - 1, 5);
        let points = [first, second, write];
        let evaluate = |records: &[F]| points.map(|x| records.iter().map(|&v| x - v).product::<F>());
        let left = evaluate(&[first, second, write]);
        assert_eq!(left, evaluate(&[second, write, first]));
        let other = evaluate(&[first, second, changed]);
        assert_eq!(left[..2], other[..2]);
        assert_ne!(left[2], other[2]);

        let segments = geometry.s_max as u64;
        let tuples = geometry.max_tuples() as u64;
        let denominator = q.pow(3);
        let three = segments * tuples.pow(3);
        let mixed = segments * tuples.pow(2);
        assert_eq!((&denominator / three).bits() - 1, three_bits, "{size:?}");
        assert_eq!((&denominator / mixed).bits() - 1, mixed_bits, "{size:?}");
        assert!(((&calls * three) << 15usize) < denominator, "{size:?}");
        assert!(((&calls * mixed) << 30usize) < denominator, "{size:?}");
        assert!(q.pow(2) < &calls * segments * tuples, "{size:?}");
        assert!(q.pow(2) < &calls * segments * tuples.pow(2), "{size:?}");

        let one = F::ONE.as_canonical_biguint();
        let attempts = (&one << 256usize) + (1u128 << 64) + 1u64;
        let five_words = q.pow(5);
        assert_eq!((&five_words / three).bits() - 1, three_bits + 128, "{size:?}");
        assert!(((&attempts * three) << 15usize) < five_words, "{size:?}");
        assert!(((&one << 265usize) * three * 64u64) < five_words, "{size:?}");
        assert!(q.pow(4) < &attempts * segments * tuples, "{size:?}");
        assert!(
            five_words < &attempts * segments * tuples.pow(3) * tuples.pow(2),
            "{size:?}"
        );
        if size == WasmSize::Large {
            assert!(five_words < ((&one << 266usize) * three * 64u64));
        }
    }
}

// Lean Lifecycle.Nebula.EtaRound.retryCollision_le_twoRun.
#[test]
fn a_memory_retry_changes_only_the_first_bad_points_answer() {
    const ANSWERS: usize = 64;
    let hit = |oracle: [usize; 2]| oracle.into_iter().enumerate().find(|(_, a)| *a < 2);
    let mut pair_wins = 0usize;
    let mut line_disagreements = 0usize;
    for a in 0..ANSWERS {
        for b in 0..ANSWERS {
            let oracle = [a, b];
            if let Some((point, records)) = hit(oracle) {
                for fresh in 0..ANSWERS {
                    let mut changed = oracle;
                    changed[point] = fresh;
                    if let Some((same_point, other_records)) = hit(changed) {
                        pair_wins += usize::from(point == same_point && records != other_records);
                    }
                }
            }
            for point in 0..2 {
                let successes: Vec<_> = (0..ANSWERS)
                    .filter_map(|fresh| {
                        let mut changed = oracle;
                        changed[point] = fresh;
                        hit(changed).filter(|&(found, _)| found == point)
                    })
                    .collect();
                if successes.is_empty() {
                    continue;
                }
                assert_eq!(successes.len(), 2);
                for lhs in &successes {
                    for rhs in &successes {
                        line_disagreements += usize::from(lhs != rhs);
                    }
                }
            }
        }
    }
    assert_eq!(pair_wins, 2 * (2 * ANSWERS - 2));
    assert_eq!(line_disagreements, pair_wins * ANSWERS);
    let retry_numerator = line_disagreements / 2;
    assert_eq!(retry_numerator, pair_wins * (ANSWERS / 2));
    assert!(retry_numerator.pow(2) <= 2 * pair_wins * ANSWERS.pow(3));
}

// Lean EtaRound.twoRun_distinctPoints.
#[test]
fn memory_reprogramming_counts_addresses_and_the_replacement_separately() {
    use std::collections::BTreeSet;

    let run = |oracle: &[usize; 4], select_another: bool, fixed_checkpoint: Option<usize>| {
        let first = oracle[0];
        let second_point = 1 + first;
        let second = oracle[second_point];
        let checkpoint = fixed_checkpoint.unwrap_or(if select_another { second } else { 0 });
        (BTreeSet::from([0, second_point, checkpoint]), checkpoint)
    };
    let oracle = [0, 0, 3, 0];
    for (select_another, fixed_checkpoint, expected) in [(false, None, 3), (true, None, 4), (false, Some(3), 3)] {
        let (primary, pivot) = run(&oracle, select_another, fixed_checkpoint);
        let mut retry = oracle;
        retry[pivot] = 1;
        let (repeated, _) = run(&retry, select_another, fixed_checkpoint);
        assert_eq!(primary.union(&repeated).count(), expected);
    }
}

// EtaRound.twoRunChance.
#[test]
fn two_run_disagreement_counts_distinct_records_on_the_same_line() {
    const ANSWERS: usize = 3;
    let mut wins = 0;
    let mut ordered_pairs = 0;
    for coin in 0..2 {
        let play = |o: [usize; 2]| {
            let point = usize::from(o[0] == 2);
            let answer = o[point];
            (answer != 2).then_some((point, answer * coin))
        };
        for first in 0..ANSWERS {
            for second in 0..ANSWERS {
                let original = [first, second];
                if let Some((point, record)) = play(original) {
                    for fresh in 0..ANSWERS {
                        let mut retry = original;
                        retry[point] = fresh;
                        if play(retry).is_some_and(|(p, r)| p == point && r != record) {
                            wins += 1;
                        }
                    }
                }
                for point in 0..2 {
                    let mut fibers = [0; 2];
                    for answer in 0..ANSWERS {
                        let mut retry = original;
                        retry[point] = answer;
                        if let Some((selected, record)) = play(retry) {
                            if selected == point {
                                fibers[record] += 1;
                            }
                        }
                    }
                    let pairs = 2 * fibers[0] * fibers[1];
                    let records = fibers.iter().filter(|&&n| n > 0).count();
                    let largest = *fibers.iter().max().unwrap();
                    assert!(pairs <= records * records.saturating_sub(1) * largest * largest);
                    ordered_pairs += pairs;
                }
            }
        }
        if coin == 0 {
            assert_eq!((wins, ordered_pairs), (0, 0));
        }
    }
    assert_eq!(wins, 8);
    assert_eq!(ordered_pairs, ANSWERS * wins);
}

// Lean LightReverseProgram.expected_node_weighted_lines.
#[test]
fn accepted_fold_retries_charge_the_joint_moment_of_reads_and_exposure() {
    let tables = [[false, false], [true, false], [false, true], [true, true]];
    let run = |table: [bool; 2]| {
        let point = table.iter().position(|bit| *bit);
        (point, point.map_or(table.len(), |index| index + 1))
    };
    let mut actual = 0;
    let mut weighted = 0;
    let mut total_cost = 0;
    let mut total_exposure = 0;
    for table in tables {
        let (selected, reads) = run(table);
        let replace = |point: usize, bit: bool| {
            let mut changed = table;
            changed[point] = bit;
            run(changed)
        };
        if let Some(point) = selected {
            for tape in tables {
                for bit in tape {
                    let (retry, rereads) = replace(point, bit);
                    actual += 1 + rereads;
                    if retry == Some(point) {
                        break;
                    }
                }
            }
        }
        let mut exposure = 0;
        for point in 0..table.len() {
            let misses = [false, true]
                .into_iter()
                .filter(|bit| replace(point, *bit).0 != Some(point))
                .count();
            exposure += tables.len() - misses.pow(2);
        }
        weighted += (1 + reads) * exposure;
        total_cost += 1 + reads;
        total_exposure += exposure;
    }
    assert_eq!(actual, 48);
    assert_eq!(weighted, actual);
    assert_eq!((weighted * tables.len(), total_cost * total_exposure), (192, 180));
}

// Lean PublicMemoryWork.expected_pair_reads and PublicMemoryWork.expected_fresh_reads.
#[test]
fn adaptive_memory_retry_prices_the_second_run_on_its_actual_table() {
    use std::collections::BTreeSet;

    let tables = [[false, false], [true, false], [false, true], [true, true]];
    let checked_run = |table: [bool; 2], remaining: &mut usize| {
        let mut reads = Vec::new();
        let mut checkpoint = 0;
        for (point, bit) in table.into_iter().enumerate() {
            *remaining = remaining.checked_sub(1)?;
            reads.push(point);
            if bit {
                checkpoint = point;
                break;
            }
        }
        *remaining = remaining.checked_sub(1)?;
        reads.push(checkpoint);
        Some((checkpoint, reads))
    };
    let run = |table| checked_run(table, &mut 3).unwrap();
    let mut timeouts = [0; 8];
    let mut raw = 0;
    let mut distinct = 0;
    let mut overlap = 0;
    let mut weighted_raw = 0;
    let mut weighted_distinct = 0;
    let mut unweighted_raw = 0;
    for table in tables {
        let (checkpoint, first) = run(table);
        let first_set: BTreeSet<_> = first.iter().copied().collect();
        for fresh in [false, true] {
            let mut retry = table;
            retry[checkpoint] = fresh;
            let (_, second) = run(retry);
            let second_set: BTreeSet<_> = second.iter().copied().collect();
            let cost = first.len() + second.len() + 1;
            raw += cost;
            for (cap, aborts) in timeouts.iter_mut().enumerate() {
                let limited = || {
                    let mut left = cap.checked_sub(1)?;
                    let (chosen, _) = checked_run(table, &mut left)?;
                    let mut rerun = table;
                    rerun[chosen] = fresh;
                    checked_run(rerun, &mut left)
                };
                let timed_out = limited().is_none();
                assert_eq!(timed_out, cost > cap);
                *aborts += usize::from(timed_out);
            }
            distinct += first_set.union(&second_set).count() + 1;
            overlap += first_set.intersection(&second_set).count();
        }
        let mut weight = 0;
        for point in 0..table.len() {
            for answer in [false, true] {
                let mut alternative = table;
                alternative[point] = answer;
                weight += usize::from(run(alternative).0 == point);
            }
        }
        weighted_raw += (2 + weight) * first.len() + 2;
        weighted_distinct += (2 + weight) * first_set.len() + 2;
        unweighted_raw += 4 * first.len() + 2;
    }
    assert_eq!((raw, weighted_raw, unweighted_raw), (49, 49, 48));
    assert_eq!(distinct + overlap, weighted_distinct);
    assert_eq!((timeouts[0], timeouts[7]), (8, 0));
    assert_eq!(timeouts.iter().sum::<usize>(), raw);
    for (cap, aborts) in timeouts.into_iter().enumerate() {
        assert!((cap + 1) * aborts <= weighted_raw);
    }
}
