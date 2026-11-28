use akita_types::CommittedGroup;
use neo_math::{from_complex, F, K};
use p3_field::PrimeCharacteristicRing;
use sha2::{Digest, Sha256};

use super::prover::Prover;
use super::verifier::schedule::{catalog, profile, row, Config};
use super::verifier::{bytes_of, commitment, Opening, Verifier};
use super::{base, Polynomial, Schedules, Shape, SCHEDULES};
use crate::Error;

const DIGESTS: [&str; 2] = [
    "61391eb5aa8bf9dceab60f80a407041f57b44b5664b407eece247cadfe474aac",
    "f579fc8af51af2ef397f0e5904e7de1263ac492f1e43d5a391e4ff650b501879",
];
const SESSION: &[u8] = b"ns-compress/tests/akita";
const ORDER: [Polynomial; 3] = [Polynomial::Key, Polynomial::Witness, Polynomial::Inverse];

const SMALL: &Schedules = &SCHEDULES[0];
const LARGE: &Schedules = &SCHEDULES[1];

fn small() -> Shape {
    SMALL.first()
}

fn vars(shape: Shape) -> [usize; 3] {
    [shape.key, shape.witness, shape.inverse]
}

fn cells(index: usize) -> Vec<F> {
    (1..=5)
        .map(|cell| F::from_u64(10 * index as u64 + cell))
        .collect()
}

fn point(index: usize, vars: usize) -> Vec<K> {
    (0..vars as u64)
        .map(|variable| {
            from_complex(
                F::from_u64(3 + variable + 50 * index as u64),
                F::from_u64(100 + 7 * variable),
            )
        })
        .collect()
}

fn value(cells: &[F], point: &[K], bit: impl Fn(usize) -> usize) -> K {
    cells
        .iter()
        .enumerate()
        .map(|(index, &cell)| {
            let weight: K = point
                .iter()
                .enumerate()
                .map(|(variable, &coordinate)| {
                    if index >> bit(variable) & 1 == 1 {
                        coordinate
                    } else {
                        K::ONE - coordinate
                    }
                })
                .product();
            weight * cell
        })
        .sum()
}

struct Polynomials {
    schedules: &'static Schedules,
    shape: Shape,
    points: [Vec<K>; 3],
    values: [K; 3],
}

impl Polynomials {
    fn new(schedules: &'static Schedules) -> Self {
        let shape = schedules.first();
        let points: [Vec<K>; 3] = std::array::from_fn(|index| point(index, vars(shape)[index]));
        let values = std::array::from_fn(|index| value(&cells(index), &points[index], |variable| variable));
        Self {
            schedules,
            shape,
            points,
            values,
        }
    }

    fn opened(&self, values: [K; 3]) -> Result<([Vec<u8>; 3], Vec<u8>, Vec<u8>), Error> {
        let prover = Prover::new(self.schedules)?;
        let committed: [_; 3] = std::array::from_fn(|index| {
            prover
                .commit(self.shape, ORDER[index], cells(index).into_iter().map(base).collect())
                .expect("commitment")
        });
        let commitments = std::array::from_fn(|index| committed[index].bytes.clone());
        let [key, witness, inverse] = committed;
        let proof = prover.open(
            [
                (key, &self.points[0], values[0]),
                (witness, &self.points[1], values[1]),
                (inverse, &self.points[2], values[2]),
            ],
            SESSION,
            false,
        )?;
        Ok((commitments, prover.setup_prefixes()?, proof))
    }

    fn verify(&self, prefixes: &[u8], commitments: [&[u8]; 3], values: [K; 3], proof: &[u8]) -> Result<(), Error> {
        let openings = std::array::from_fn(|index| Opening {
            commitment: commitments[index],
            point: &self.points[index],
            value: values[index],
        });
        Verifier::new(self.shape, prefixes)?.verify(openings, proof, SESSION)
    }
}

fn each(commitments: &[Vec<u8>; 3]) -> [&[u8]; 3] {
    std::array::from_fn(|index| &commitments[index][..])
}

#[test]
fn each_schedule_file_has_its_pinned_digest_and_its_rows() {
    for (schedules, pinned) in SCHEDULES.iter().zip(DIGESTS) {
        let digest: String = Sha256::digest(schedules.bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(digest, pinned, "key of {} variables", schedules.key_vars);
        let catalog = catalog(schedules).expect("catalog");
        assert_eq!(catalog.rows().count(), schedules.rows.len());
        assert!(schedules.rows.is_sorted());
        let key = *profile(row(&catalog, schedules.first()).expect("row"), Polynomial::Key);
        for &(witness, inverse) in schedules.rows {
            let shape = Shape {
                key: schedules.key_vars,
                witness,
                inverse,
            };
            let row = row(&catalog, shape).expect("row");
            assert_eq!(*profile(row, Polynomial::Key), key, "{shape:?}");
        }
    }
}

#[test]
fn each_key30_row_has_the_recorded_root_and_nonce_budget() {
    use akita_params::{GrindingQueryKind, GrindingSite};

    let catalog = catalog(LARGE).expect("key30 catalog");
    for row in catalog.rows() {
        let layout = row.profiles().opening_layout().expect("opening layout");
        let plan = akita_config::derive_transcript_grinding_plan::<Config>(row.schedule(), &layout, None)
            .expect("transcript grinding plan");
        let hardest = plan
            .runs()
            .iter()
            .map(|run| (run.grind_bits(), run.nonce_bits()))
            .max();
        assert_eq!(hardest, Some((0, 12)));
        assert_eq!(plan.nominal_capacity_bits(), 256);
        let root = plan
            .runs()
            .iter()
            .find(|run| run.site() == GrindingSite::FoldChallengeWork { level: 0 })
            .expect("root fold");
        assert_eq!((root.loss_factor(), root.challenge_set_bits()), (1408, 144));

        let work = plan.runs().iter().filter(|run| {
            matches!(
                run.kind(),
                GrindingQueryKind::ProofOfWork | GrindingQueryKind::FoldChallengeWork
            ) && run.grind_bits() > 0
        });
        let sites: u64 = work.clone().map(|run| run.multiplicity()).sum();
        let probes: u64 = work
            .map(|run| run.multiplicity() * (1u64 << run.nonce_bits()))
            .sum();
        assert_eq!((sites, probes), (0, 0));
        let fold_probes: u64 = plan
            .runs()
            .iter()
            .filter(|run| run.kind() == GrindingQueryKind::FoldChallengeWork && run.grind_bits() > 0)
            .map(|run| run.multiplicity() * (1u64 << run.nonce_bits()))
            .sum();
        let retry_probes = probes + (u64::from(akita_params::FOLD_RESPONSE_ATTEMPTS) - 1) * fold_probes;
        assert_eq!((fold_probes, retry_probes), (0, 0));
        assert!(plan
            .runs()
            .iter()
            .any(|run| run.site() == GrindingSite::EvaluationBatch { level: 0 }));
        let coordinates: Vec<_> = plan
            .runs()
            .iter()
            .filter(|run| matches!(run.site(), GrindingSite::FoldChallengeWork { .. }))
            .map(|run| run.loss_factor())
            .collect();
        let witness_vars = row.profiles().precommitteds[1].group.num_vars();
        let (second, third, tree_size) = match witness_vars {
            26 => (212, 45, 561_086_066_257_920),
            27 => (218, 46, 589_432_422_942_720),
            _ => panic!("unexpected key30 witness dimension"),
        };
        assert_eq!(coordinates, [1408, second, third, 20, 13, 8, 9, 5]);
        let tree = (1u64 << coordinates.len()) * coordinates.iter().map(|&count| count + 1).product::<u64>();
        assert_eq!(tree, tree_size);
        let direct: u64 = coordinates[..6].iter().sum();
        let filtered: u64 = coordinates[6..].iter().sum();
        let scaled_fold_charge = direct + 16 * filtered;
        assert!(64 * scaled_fold_charge > (1 << 16));
        assert!(32 * scaled_fold_charge < (1 << 16));
    }
}

#[test]
fn the_key30_adaptive_budget_charges_each_matrix_and_replayed_query() {
    use akita_params::GrindingQueryKind;
    use num_bigint::BigUint;

    let catalog = catalog(LARGE).expect("key30 catalog");
    let budget = BigUint::from(1u32) << 128usize;
    let mut total_occurrences = 0;
    let mut largest_tree = 0;
    for row in catalog.rows() {
        let layout = row.profiles().opening_layout().expect("opening layout");
        let plan = akita_config::derive_transcript_grinding_plan::<Config>(row.schedule(), &layout, None)
            .expect("transcript grinding plan");
        let root_claims = row
            .schedule()
            .root
            .params
            .groups()
            .iter()
            .map(|g| g.profile.group.num_polynomials())
            .sum::<usize>();
        let folds: Vec<_> = plan
            .runs()
            .iter()
            .filter(|run| run.kind() == GrindingQueryKind::FoldChallengeWork)
            .map(|run| run.loss_factor())
            .collect();
        let checkpoints = folds.len() - 1 + usize::from(root_claims > 1);
        let tree = folds
            .iter()
            .fold(1u64 << checkpoints, |nodes, n| nodes * (1 + n));
        let count = row
            .schedule()
            .sis_occurrences()
            .expect("matrix occurrences")
            .len();
        assert_eq!(count, 58);
        total_occurrences += count;
        largest_tree = largest_tree.max(tree);
    }
    assert_eq!((total_occurrences, largest_tree), (116, 589_432_422_942_720));
    for (overhead, bits) in [(BigUint::from(0u32), 316usize), (budget.clone(), 317)] {
        let solver_work = (&budget + 2u32) * largest_tree * (&budget + &overhead) + overhead;
        let required = 16u32 * solver_work * total_occurrences;
        assert!(required > BigUint::from(1u32) << (bits - 1));
        assert!(required <= BigUint::from(1u32) << bits);
    }
}

#[test]
fn the_admitted_root_and_terminal_use_the_checked_challenge_shells() {
    let catalog = catalog(LARGE).expect("key30 catalog");
    for row in catalog.rows() {
        let root = row.schedule().root.params.own_group();
        assert_eq!(root.opening.fold_challenge_config.count_pm1, 37);
        assert_eq!(root.opening.fold_challenge_config.count_pm2, 0);
        let family = root.fold_challenge_family().expect("direct root shell");
        assert!(family.rejection().is_none());
        assert_eq!(family.set_bits(), 144);

        let mut terminal = row.schedule().terminal.clone();
        assert_eq!(terminal.fold_challenge_config.count_pm1, 26);
        assert_eq!(terminal.fold_challenge_config.count_pm2, 26);
        let family = terminal.fold_challenge_family().expect("admitted terminal");
        assert_eq!(family.set_bits(), 140);
        assert_eq!(family.rejection().expect("norm filter").threshold, 26);
        terminal.fold_challenge_config.count_pm1 = 25;
        let error = terminal
            .fold_challenge_family()
            .expect_err("uncalibrated terminal policy");
        assert!(error
            .to_string()
            .contains("unsupported terminal L2 challenge policy"));
    }
}

#[test]
fn coordinate_b_of_a_point_binds_bit_b_of_the_cell_index() {
    let polynomials = Polynomials::new(SMALL);
    let low_first = polynomials.values;
    let (commitments, prefixes, proof) = polynomials.opened(low_first).expect("opening");
    polynomials
        .verify(&prefixes, each(&commitments), low_first, &proof)
        .expect("the values with bit 0 first verify");
    for index in 0..3 {
        let count = polynomials.points[index].len();
        let mut high_first = low_first;
        high_first[index] = value(&cells(index), &polynomials.points[index], |variable| {
            count - 1 - variable
        });
        assert_ne!(high_first[index], low_first[index]);
        assert!(
            polynomials
                .verify(&prefixes, each(&commitments), high_first, &proof)
                .is_err(),
            "polynomial {index}"
        );
        let other_order = polynomials
            .opened(high_first)
            .and_then(|(_, _, proof)| polynomials.verify(&prefixes, each(&commitments), high_first, &proof));
        assert!(
            other_order.is_err(),
            "polynomial {index}: the value with bit 0 last has no opening"
        );
    }
}

#[test]
fn the_proof_is_bound_to_each_commitment_and_to_their_order() {
    let polynomials = Polynomials::new(SMALL);
    let values = polynomials.values;
    let (commitments, prefixes, proof) = polynomials.opened(values).expect("opening");
    let prover = Prover::new(SMALL).expect("prover");
    let other_key = prover
        .commit(small(), Polynomial::Key, cells(7).into_iter().map(base).collect())
        .expect("commitment")
        .bytes;
    assert_ne!(other_key, commitments[0]);
    let result = polynomials.verify(
        &prefixes,
        [&other_key, &commitments[1], &commitments[2]],
        values,
        &proof,
    );
    assert!(matches!(result, Err(Error::Rejected(_))), "{result:?}");

    assert_eq!(small().witness, small().inverse);
    let swapped = Polynomials {
        schedules: SMALL,
        shape: small(),
        points: [
            polynomials.points[0].clone(),
            polynomials.points[2].clone(),
            polynomials.points[1].clone(),
        ],
        values: [values[0], values[2], values[1]],
    };
    let result = swapped.verify(
        &prefixes,
        [&commitments[0], &commitments[2], &commitments[1]],
        swapped.values,
        &proof,
    );
    assert!(matches!(result, Err(Error::Rejected(_))), "{result:?}");
}

#[test]
fn a_commitment_under_another_profile_does_not_verify() {
    let polynomials = Polynomials::new(SMALL);
    let values = polynomials.values;
    let (commitments, prefixes, proof) = polynomials.opened(values).expect("opening");

    let larger = Prover::new(LARGE)
        .expect("prover")
        .commit(
            LARGE.first(),
            Polynomial::Witness,
            cells(1).into_iter().map(base).collect(),
        )
        .expect("commitment")
        .bytes;
    let catalog = catalog(SMALL).expect("catalog");
    let profile = *profile(row(&catalog, small()).expect("row"), Polynomial::Witness);
    let rows = commitment(&larger)
        .expect("commitment")
        .commitment()
        .clone();
    let mut others = vec![larger];
    if let Ok(relabeled) = CommittedGroup::new(profile, rows) {
        others.push(bytes_of(&relabeled).expect("bytes"));
    }
    for other in others {
        let result = polynomials.verify(&prefixes, [&commitments[0], &other, &commitments[2]], values, &proof);
        assert!(matches!(result, Err(Error::Rejected(_))), "{result:?}");
    }
}

#[test]
fn a_proof_does_not_verify_with_other_setup_prefixes() {
    let polynomials = Polynomials::new(LARGE);
    let values = polynomials.values;
    let (commitments, prefixes, proof) = polynomials.opened(values).expect("opening");
    assert!(prefixes.len() > 500, "{} bytes hold no commitment", prefixes.len());
    polynomials
        .verify(&prefixes, each(&commitments), values, &proof)
        .expect("the proof verifies with the prefixes of the prover");
    for at in [0, 40, prefixes.len() / 2, prefixes.len() - 1] {
        let mut changed = prefixes.clone();
        changed[at] ^= 1;
        let result = polynomials.verify(&changed, each(&commitments), values, &proof);
        assert!(result.is_err(), "byte {at}");
    }
    let mut longer = prefixes.clone();
    longer.push(0);
    assert!(matches!(
        polynomials.verify(&longer, each(&commitments), values, &proof),
        Err(Error::Rejected(_))
    ));
    let none = Prover::new(SMALL)
        .expect("prover")
        .setup_prefixes()
        .expect("prefixes");
    assert!(polynomials
        .verify(&none, each(&commitments), values, &proof)
        .is_err());
}

#[test]
fn the_terminal_digest_bound_charges_both_oracles_on_one_clock() {
    use num_bigint::BigUint;

    let b = BigUint::from(1u32) << 128usize;
    let d = 2u32 * &b / 3u32;
    let fs = &b - &d;
    let pairs = &d * (&d - 1u32) / 2u32;
    assert_eq!(&fs + &d, b);
    for positions in [2u32, 3] {
        let numerator = &pairs + positions * &fs * &d;
        assert!(2u32 * &numerator > &b * &b);
    }
    let counted = b + (BigUint::from(1u32) << 64usize);
    let max_numerator = 9000u32 * &counted * &counted;
    assert!(max_numerator < BigUint::from(4510u32) << 257usize);
    let conservative = 7u32 * &counted * &counted;
    assert!(16u32 * conservative < BigUint::from(2u32) << 264usize);
}
