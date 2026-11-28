use std::time::{Duration, Instant};

use crate::akita::requests::Word;
use neo_math::K;
use neo_transcript::Poseidon2Transcript;

use crate::akita::verifier::opening_requests;
use crate::key::{self, VerificationKey, ROW_VARS};
use crate::layout::{CellSlice, Cells, LANE_VARS, LOOKUPS};
use crate::transcript::{absorb_bytes, absorb_extension, session};
use crate::weights::{self, Challenges, Uses};
use crate::Layout;
use crate::{
    absorb_statements, challenges, claimed_sum, layout, lookup_challenges, sumcheck, Error, Proof, Statement, SESSION,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct VerifierTimes {
    pub matrices: Duration,
    pub rest: Duration,
    pub akita_setup: Duration,
    pub akita: Duration,
}

struct Evaluations {
    challenges: Challenges,
    row_point: [K; ROW_VARS],
    scale: K,
    rho: Vec<K>,
    value: K,
    key_point: Vec<K>,
    key_claim: K,
}

fn read_evaluations(
    sponge: &mut Poseidon2Transcript,
    vk: &VerificationKey,
    statements: &[Statement<'_>],
    proof: &Proof,
    shape: &Layout,
) -> Result<Evaluations, Error> {
    if proof.rounds.len() != shape.witness_vars || proof.key_rounds.len() != LANE_VARS + shape.key_block_vars() {
        return Err(Error::Rejected("a sum-check has another number of rounds"));
    }
    absorb_statements(sponge, vk, statements);
    absorb_bytes(sponge, &proof.witness_commitment);
    let taus = lookup_challenges(sponge);
    absorb_bytes(sponge, &proof.inverse_commitment);
    let challenges = challenges(sponge, statements, shape, taus);
    let (row_point, scale) = key::row_point(challenges.omega)?;
    let (rho, value) = sumcheck::verify(sponge, &proof.rounds, claimed_sum(statements, &challenges))?;
    absorb_extension(sponge, &[proof.witness_value]);
    absorb_extension(sponge, &[proof.shared_inverse]);
    absorb_extension(sponge, &[proof.key_part]);
    let (key_point, key_claim) = sumcheck::verify(sponge, &proof.key_rounds, proof.key_part)?;
    absorb_extension(sponge, &[proof.key_polynomial_value]);
    Ok(Evaluations {
        challenges,
        row_point,
        scale,
        rho,
        value,
        key_point,
        key_claim,
    })
}

fn key_agrees(claim: K, scale: K, polynomial: K, weight: K) -> bool {
    Word::from_coordinate(scale)
        .mul(Word::from_coordinate(polynomial))
        .mul(Word::from_coordinate(weight))
        .agrees(Word::from_coordinate(claim))
}

fn lookup_weights(challenges: &Challenges, witness: K) -> (Word, Word) {
    let witness = Word::from_coordinate(witness);
    let mut denominator = Word::ONE;
    let mut numerator = Word::ZERO;
    let mut k = 0;
    while k < LOOKUPS {
        let tau = Word::from_coordinate(K::new([challenges.taus[k], neo_math::F::new(0)]));
        let factor = tau.sub(witness);
        numerator = numerator
            .mul(factor)
            .add(Word::from_coordinate(challenges.psi[k]).mul(denominator));
        denominator = denominator.mul(factor);
        k += 1;
    }
    (denominator, numerator)
}

fn equality_at(beta: &[K], point: &[K]) -> Word {
    let mut equality = Word::ONE;
    let mut i = 0;
    while i < beta.len() && i < point.len() {
        let b = Word::from_coordinate(beta[i]);
        let x = Word::from_coordinate(point[i]);
        equality = equality.mul(b.mul(x).add(b.one_minus().mul(x.one_minus())));
        i += 1;
    }
    equality
}

fn add_table(
    cells: Cells,
    challenges: &Challenges,
    rho: &[K],
    table: usize,
    check: Word,
    sum: Word,
) -> (usize, Word, Word) {
    if cells.table.is_none() {
        return (table, check, sum);
    }
    let slice = cells.witness;
    let selector = Word::from_coordinate(slice.selector(rho));
    let equality = equality_at(&challenges.beta[..slice.vars], rho);
    let xi = Word::from_coordinate(challenges.xi[table]);
    let lambda = Word::from_coordinate(challenges.lambda[table]);
    (
        table + 1,
        check.add(xi.mul(equality).mul(selector)),
        sum.add(lambda.mul(selector)),
    )
}

fn table_weights(layout: &Layout, challenges: &Challenges, rho: &[K]) -> (Word, Word) {
    let (mut check, mut sum) = (Word::ZERO, Word::ZERO);
    let (mut i, mut table) = (0, 0);
    while i < layout.cells.len() {
        (table, check, sum) = add_table(layout.cells[i], challenges, rho, table, check, sum);
        i += 1;
    }
    (check, sum)
}

fn main_agrees(
    claim: K,
    proof: &Proof,
    matrices: K,
    closed: K,
    low: K,
    denominator: Word,
    numerator: Word,
    check: Word,
    sum: Word,
) -> bool {
    let weights = Word::from_coordinate(proof.key_part)
        .add(Word::from_coordinate(matrices))
        .add(Word::from_coordinate(closed));
    let inverse = Word::from_coordinate(low).mul(Word::from_coordinate(proof.shared_inverse));
    Word::from_coordinate(proof.witness_value)
        .mul(weights)
        .add(inverse.mul(check.mul(denominator).add(sum.mul(numerator))))
        .agrees(Word::from_coordinate(claim))
}

impl Evaluations {
    fn check(
        &self,
        start: Instant,
        layout: &Layout,
        statements: &[Statement<'_>],
        proof: &Proof,
    ) -> Result<(Duration, Duration), Error> {
        let challenges = &self.challenges;
        let rho = &self.rho;
        let key_point = &self.key_point;
        let (value, scale, key_claim) = (self.value, self.scale, self.key_claim);
        let uses = Uses::new(layout, challenges, rho);
        if !key_agrees(
            key_claim,
            scale,
            proof.key_polynomial_value,
            key::weight_at(&uses, key_point),
        ) {
            return Err(Error::Rejected("the key sum-check ends in another value"));
        }

        let low = CellSlice { offset: 0, vars: 0 }.selector(&rho[layout.table_witness_vars..]);
        let (denominator, numerator) = lookup_weights(challenges, proof.witness_value);
        let (check, sum) = table_weights(layout, challenges, rho);
        let closed = weights::closed_part(statements, layout, challenges, &uses, rho)?;
        let rest = start.elapsed();

        let start = Instant::now();
        let matrices = weights::matrix_part(statements, challenges, &uses)?;
        if !main_agrees(value, proof, matrices, closed, low, denominator, numerator, check, sum) {
            return Err(Error::Rejected("the sum-check ends in another value"));
        }
        let matrices = start.elapsed();

        Ok((rest, matrices))
    }
}

pub fn verify(
    sponge: &mut Poseidon2Transcript,
    vk: &VerificationKey,
    statements: &[Statement<'_>],
    proof: &Proof,
) -> Result<VerifierTimes, Error> {
    let start = Instant::now();
    let shape = layout(statements, vk.blocks())?;
    let evaluation = read_evaluations(sponge, vk, statements, proof, &shape)?;
    let session_bytes = session(sponge, SESSION);
    let (rest, matrices) = evaluation.check(start, &shape, statements, proof)?;
    let start = Instant::now();
    let akita = vk.akita(shape.shape())?;
    let akita_setup = start.elapsed();
    let start = Instant::now();
    let openings = opening_requests(
        vk,
        proof,
        evaluation.key_point,
        &evaluation.row_point,
        evaluation.rho,
        &shape,
    );
    akita.verify(openings, &proof.opening, &session_bytes)?;
    Ok(VerifierTimes {
        matrices,
        rest,
        akita_setup,
        akita: start.elapsed(),
    })
}
