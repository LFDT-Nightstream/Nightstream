//! The transcript order of `verify` against the Lean schedule (`Spec.Compression.Rust.schedule`,
//! `Spec.Compression.Rust.game_follows`).

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use neo_math::{KExtensions, F, K};
use neo_transcript::{domain_chunk_v1_2, Poseidon2Transcript};
use p3_field::{Field, PrimeCharacteristicRing};
use serde_json::Value;

use super::commit;
use crate::akita::requests::Word;
use crate::akita::verifier::Opening;
use crate::key::{weight_at, ROW_VARS};
use crate::layout::{Layout, LOOKUPS};
use crate::support::{instances, key, layout, statements};
use crate::transcript::{byte_words, challenges};
use crate::weights::{self, Challenges, Uses};
use crate::{claim_words, claimed_sum, verify, Norm, Proof, Statement, DOMAIN, SESSION};

fn lean_schedule() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-compression-parity-v1.json");
    let lean: Value = serde_json::from_slice(&fs::read(path).expect("Lean compression parity file")).expect("JSON");
    lean["transcript"].clone()
}

fn number(value: &Value) -> usize {
    value.as_u64().expect("a natural number") as usize
}

fn words(values: &[K]) -> Vec<F> {
    values.iter().flat_map(|value| value.as_coeffs()).collect()
}

fn messages(statements: &[Statement<'_>], proof: &Proof) -> HashMap<&'static str, Vec<Vec<F>>> {
    let mut statement = vec![
        domain_chunk_v1_2(DOMAIN).to_vec(),
        byte_words(&key().verification_key().to_bytes()),
    ];
    statement.extend(statements.iter().map(claim_words));
    HashMap::from([
        ("statement", statement),
        ("witness", vec![byte_words(&proof.witness_commitment)]),
        ("inverse", vec![byte_words(&proof.inverse_commitment)]),
        ("round", proof.rounds.iter().map(|round| words(round)).collect()),
        (
            "values",
            vec![
                words(&[proof.witness_value]),
                words(&[proof.shared_inverse]),
                words(&[proof.key_part]),
            ],
        ),
        ("key_round", proof.key_rounds.iter().map(|round| words(round)).collect()),
        ("key_value", vec![words(&[proof.key_polynomial_value])]),
    ])
}

fn replay(steps: &[Value], mut messages: HashMap<&'static str, Vec<Vec<F>>>) -> (Poseidon2Transcript, Draws) {
    for queue in messages.values_mut() {
        queue.reverse();
    }
    let mut transcript = Poseidon2Transcript::new_v1_2();
    let mut draws = Draws::default();
    for step in steps {
        let label = step["label"].as_str().expect("label");
        for call in step["calls"].as_array().expect("calls") {
            let mut message = || {
                messages
                    .get_mut(label)
                    .and_then(Vec::pop)
                    .unwrap_or_else(|| panic!("a message for {label}"))
            };
            match call[0].as_str().expect("operation") {
                "absorb" => {
                    let message = message();
                    assert_eq!(message.len(), number(&call[1]), "the words of {label}");
                    transcript.absorb_v1_2(&message);
                }
                "bytes" => transcript.absorb_v1_2(&message()),
                "draw" => draws
                    .0
                    .entry(label.to_owned())
                    .or_default()
                    .extend(challenges(&mut transcript, number(&call[1]))),
                other => panic!("operation {other}"),
            }
        }
    }
    assert!(messages.values().all(Vec::is_empty), "each message is absorbed");
    (transcript, draws)
}

#[derive(Default)]
struct Draws(HashMap<String, Vec<K>>);

impl Draws {
    fn of(&self, label: &str) -> &[K] {
        &self.0[label]
    }

    fn challenges(&self, layout: &Layout) -> Challenges {
        let coordinates: Vec<F> = self
            .of("tau")
            .iter()
            .flat_map(|coin| coin.as_coeffs())
            .collect();
        let mut drawn = self.of("challenges").iter().copied();
        let mut next = |count: usize| -> Vec<K> { drawn.by_ref().take(count).collect() };
        let tables = layout.tables().count();
        Challenges {
            taus: std::array::from_fn(|k| coordinates[k]),
            omega: next(1)[0],
            delta: next(1)[0],
            gamma: next(1)[0],
            mu: next(1)[0],
            psi: next(LOOKUPS).try_into().expect("one per lookup"),
            xi: next(tables),
            lambda: next(tables),
            beta: next(layout.table_witness_vars),
        }
    }
}

fn at(coefficients: &[K], x: K) -> K {
    coefficients
        .iter()
        .rev()
        .fold(K::ZERO, |sum, &coefficient| sum * x + coefficient)
}

fn extension(cells: &[F], point: &[K]) -> K {
    let mut table: Vec<K> = cells.iter().map(|&cell| K::from(cell)).collect();
    table.resize(1 << point.len(), K::ZERO);
    for &coordinate in point {
        table = table
            .chunks(2)
            .map(|pair| pair[0] + coordinate * (pair[1] - pair[0]))
            .collect();
    }
    table[0]
}

fn row_from_powers(omega: K) -> Option<([K; ROW_VARS], K)> {
    let powers: Vec<_> = omega.powers().take(1 << ROW_VARS).collect();
    let scale: K = powers.iter().copied().sum();
    let normalize = scale.try_inverse()?;
    let point = std::array::from_fn(|bit| {
        let weight: K = powers
            .iter()
            .enumerate()
            .filter(|(row, _)| (row >> bit) & 1 == 1)
            .map(|(_, &weight)| weight)
            .sum();
        weight * normalize
    });
    Some((point, scale))
}

fn word(value: K) -> Word {
    let (c0, c1) = value.to_limbs_u64();
    Word { c0, c1 }
}

fn verifies_with(
    statements: &[Statement<'_>],
    layout: &Layout,
    witness: &[F],
    proof: &Proof,
    draws: &Draws,
    session: &[u8],
) -> bool {
    let challenges = draws.challenges(layout);
    let rho = draws.of("rho");
    let mut claim = claimed_sum(statements, &challenges);
    for (round, &coordinate) in proof.rounds.iter().zip(rho) {
        if at(round, K::ZERO) + at(round, K::ONE) != claim {
            return false;
        }
        claim = at(round, coordinate);
    }
    if extension(witness, rho) != proof.witness_value {
        return false;
    }
    let zeta = draws.of("zeta");
    let mut key_claim = proof.key_part;
    for (round, &coordinate) in proof.key_rounds.iter().zip(zeta) {
        if at(round, K::ZERO) + at(round, K::ONE) != key_claim {
            return false;
        }
        key_claim = at(round, coordinate);
    }
    let Some((row, scale)) = row_from_powers(challenges.omega) else {
        return false;
    };
    let uses = Uses::new(layout, &challenges, rho);
    if key_claim != scale * proof.key_polynomial_value * weight_at(&uses, zeta) {
        return false;
    }
    let low: K = rho[layout.table_witness_vars..]
        .iter()
        .map(|&coordinate| K::ONE - coordinate)
        .product();
    let factors = challenges
        .taus
        .map(|tau| K::from(tau) - proof.witness_value);
    let denominator: K = factors.iter().copied().product();
    let numerator: K = challenges
        .psi
        .iter()
        .enumerate()
        .map(|(k, weight)| {
            *weight
                * factors
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != k)
                    .map(|(_, factor)| *factor)
                    .product::<K>()
        })
        .sum();
    let (mut check, mut sum) = (K::ZERO, K::ZERO);
    for (table, (_, slice, _, _)) in layout.tables().enumerate() {
        let selector = slice.selector(rho);
        let equality: K = challenges.beta[..slice.vars]
            .iter()
            .zip(rho)
            .map(|(&beta, &rho)| beta * rho + (K::ONE - beta) * (K::ONE - rho))
            .product();
        check += challenges.xi[table] * equality * selector;
        sum += challenges.lambda[table] * selector;
    }
    let closed = weights::closed_part(statements, layout, &challenges, &uses, rho).expect("closed part");
    let matrices = weights::matrix_part(statements, &challenges, &uses).expect("matrix part");
    let weights = proof.key_part + matrices + closed;
    if claim != proof.witness_value * weights + low * proof.shared_inverse * (check * denominator + sum * numerator) {
        return false;
    }
    let mut key_point = zeta.to_vec();
    key_point.extend(row);
    let inverse_point = rho[..layout.table_witness_vars]
        .iter()
        .copied()
        .chain(std::iter::repeat(K::ZERO))
        .take(layout.inverse_vars)
        .map(word)
        .collect();
    let verification = key().verification_key();
    verification
        .akita(layout.shape())
        .and_then(|akita| {
            akita.verify(
                [
                    Opening {
                        commitment: verification.commitment(),
                        point: key_point.iter().copied().map(word).collect(),
                        value: word(proof.key_polynomial_value),
                    },
                    Opening {
                        commitment: &proof.witness_commitment,
                        point: rho.iter().copied().map(word).collect(),
                        value: word(proof.witness_value),
                    },
                    Opening {
                        commitment: &proof.inverse_commitment,
                        point: inverse_point,
                        value: word(proof.shared_inverse),
                    },
                ],
                &proof.opening,
                session,
            )
        })
        .is_ok()
}

#[test]
fn a_replay_in_the_lean_order_draws_the_challenges_of_verify() {
    let lean = lean_schedule();
    let instances = instances();
    let statements = statements(&instances);
    let shape: Vec<(usize, Option<u64>, usize, usize, usize)> = statements
        .iter()
        .map(|statement| {
            let bound = match statement.norm {
                Norm::Table { bound } => Some(bound),
                Norm::BoundByCaller => None,
            };
            let claim = statement.claim;
            (statement.blocks(), bound, claim.m_in, claim.r.len(), claim.eval_a.len())
        })
        .collect();
    let lean_shape: Vec<(usize, Option<u64>, usize, usize, usize)> = lean["claims"]
        .as_array()
        .expect("claims")
        .iter()
        .map(|claim| {
            let bound = claim[1].as_u64();
            (
                number(&claim[0]),
                bound,
                number(&claim[2]),
                number(&claim[3]),
                number(&claim[4]),
            )
        })
        .collect();
    assert_eq!(shape, lean_shape, "the Lean schedule is for the claims of this proof");
    assert_eq!(number(&lean["key_blocks"]), key().verification_key().blocks());

    let layout = layout(&instances);
    let witnesses: Vec<_> = instances.iter().map(|instance| &instance.witness).collect();
    let committed = commit(key(), layout.clone(), &witnesses).expect("commitment");
    let witness = committed.witness.clone();
    let (proof, _) = committed
        .prove(&mut Poseidon2Transcript::new_v1_2(), &statements)
        .expect("proof");
    let mut verifier = Poseidon2Transcript::new_v1_2();
    verify(&mut verifier, key().verification_key(), &statements, &proof).expect("the proof verifies");

    let steps = lean["steps"].as_array().expect("steps");
    let (transcript, draws) = replay(steps, messages(&statements, &proof));
    assert_eq!(
        transcript.state_prefix_v1_2(),
        verifier.state_prefix_v1_2(),
        "the replay ends in the verifier's sponge state"
    );
    let session = [SESSION, &transcript.state_prefix_v1_2()].concat();
    assert!(
        verifies_with(&statements, &layout, &witness, &proof, &draws, &session),
        "each replayed challenge is the verifier's"
    );

    let mut moved = steps.clone();
    let tau = moved
        .iter()
        .position(|step| step["label"] == "tau")
        .expect("tau");
    moved.swap(tau, tau + 1);
    let (transcript, draws) = replay(&moved, messages(&statements, &proof));
    assert_eq!(transcript.state_prefix_v1_2(), verifier.state_prefix_v1_2());
    assert!(
        !verifies_with(&statements, &layout, &witness, &proof, &draws, &session),
        "a draw in another place gives other challenges"
    );
}
