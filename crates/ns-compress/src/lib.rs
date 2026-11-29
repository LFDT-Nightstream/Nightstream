//! An argument of knowledge for CE claims (SuperNeo v1.2 Definition 21) over
//! the Akita commitment scheme, ePrint 2026/1983 (SPEC.md section 6).

#[cfg(test)]
extern crate self as ns_compress;
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

mod akita;
mod column_runs;
mod key;
mod lane_prefix;
mod layout;
mod lookup;
mod prover;
pub mod ring;
mod sumcheck;
mod transcript;
mod verifier;
mod weights;

use akita::requests::Word;
use neo_ajtai::Commitment;
use neo_math::{D, F, K};
use neo_reductions::superneo_eval::{FactoredRows, MatrixRows, MatrixShape};
use neo_transcript::{domain_chunk_v1_2, Poseidon2Transcript};
use p3_field::PrimeCharacteristicRing;

pub use akita::{in_cpu_prover_pool, CpuProverPool};
pub use key::{key_blocks, ProverKey, VerificationKey};
pub use layout::Layout;
pub use prover::{commit, Committed, ProverTimes};
pub use sumcheck::{KeyRound, Round};
pub use transcript::byte_words;
pub use verifier::{verify, VerifierTimes};

pub type CeClaim = neo_ccs::CeClaim<Commitment, F, K>;

const DOMAIN: &[u8] = b"Nightstream/compress/akita/shared-denominator/v1";
const SESSION: &[u8] = b"Nightstream/compress/akita/shared-denominator/v1/opening";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("compression layout: {0}")]
    Layout(&'static str),
    #[error("compression statement: {0}")]
    Statement(&'static str),
    #[error("compression proof: {0}")]
    Rejected(&'static str),
    #[error("compression key: {0}")]
    Key(&'static str),
    #[error("compression: a challenge has no proof")]
    Challenge,
    #[error("Akita: {0}")]
    Akita(String),
    #[error(transparent)]
    Rows(#[from] neo_reductions::PiCcsError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    Table { bound: u64 },
    BoundByCaller,
}

#[derive(Clone, Copy)]
pub struct PhysicalRows<'a>(pub &'a dyn MatrixRows);

impl<'a> PhysicalRows<'a> {
    fn dynamic_shape(self) -> MatrixShape {
        self.0.shape()
    }

    fn factored(self) -> Result<FactoredRows<'a>, Error> {
        self.0
            .factored()?
            .ok_or(Error::Statement("the matrix rows have no factored form"))
    }
}

#[derive(Clone, Copy)]
pub struct StatementRows<'a> {
    pub physical: PhysicalRows<'a>,
    pub index: usize,
    pub factored: Option<FactoredRows<'a>>,
}

impl<'a> StatementRows<'a> {
    pub fn single(rows: &'a dyn MatrixRows) -> Self {
        Self {
            physical: PhysicalRows(rows),
            index: 0,
            factored: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Statement<'a> {
    pub claim: &'a CeClaim,
    pub rows: StatementRows<'a>,
    pub norm: Norm,
}

impl Statement<'_> {
    fn shape(&self) -> MatrixShape {
        match self.rows.factored {
            Some(FactoredRows { shape, .. }) => shape,
            None => self.rows.physical.dynamic_shape(),
        }
    }

    fn blocks(&self) -> usize {
        self.shape().columns / D
    }

    fn claim(&self) -> &CeClaim {
        self.claim
    }

    fn norm(&self) -> Norm {
        self.norm
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub witness_commitment: Vec<u8>,
    pub inverse_commitment: Vec<u8>,
    pub rounds: Vec<Round>,
    pub witness_value: K,
    pub shared_inverse: K,
    pub key_part: K,
    pub key_rounds: Vec<KeyRound>,
    pub key_polynomial_value: K,
    pub opening: Vec<u8>,
}

fn fits_relation(claim: &CeClaim, shape: MatrixShape, blocks: usize) -> bool {
    let variables = claim.r.len();
    let evaluations = |family: &Vec<K>| family.len() >= D && family[D..].iter().all(|&lane| lane == K::ZERO);
    shape.columns == blocks * D
        && claim.eval_a.len() == shape.matrices
        && evaluations(&claim.eval_k)
        && claim.eval_a.iter().all(evaluations)
        && variables >= layout::LANE_VARS
        && blocks <= 1 << (variables - layout::LANE_VARS)
}

trait CheckClaim {
    fn placement(&self) -> (usize, Norm);
    fn has_table(&self) -> bool;
    fn has_valid_shape(&self) -> bool;
}

impl CheckClaim for Statement<'_> {
    fn placement(&self) -> (usize, Norm) {
        (self.blocks(), self.norm)
    }

    fn has_table(&self) -> bool {
        matches!(self.norm(), Norm::Table { .. })
    }

    fn has_valid_shape(&self) -> bool {
        let (claim, shape) = (self.claim(), self.shape());
        let blocks = self.blocks();
        claim.c.kappa() == weights::KAPPA
            && claim.c.d() == D
            && claim.adv.is_none()
            && claim.X.rows() == D
            && claim.X.cols() * D == claim.m_in
            && claim.r.len() < usize::BITS as usize
            && claim.m_in <= shape.columns
            && fits_relation(claim, shape, blocks)
            && shape.rows <= 1 << (claim.r.len() as u32)
    }
}

fn valid_shapes<T: CheckClaim>(statements: &[T]) -> bool {
    let mut index = 0;
    while index < statements.len() {
        if !statements[index].has_valid_shape() {
            return false;
        }
        index += 1;
    }
    true
}

fn layout(statements: &[Statement<'_>], key_blocks: usize) -> Result<Layout, Error> {
    if !valid_shapes(statements) {
        return Err(Error::Statement("claim shape"));
    }
    place_statements(statements, key_blocks)
}

fn place_statements<T: CheckClaim>(statements: &[T], key_blocks: usize) -> Result<Layout, Error> {
    let mut claims = Vec::with_capacity(statements.len());
    while claims.len() < statements.len() {
        claims.push(statements[claims.len()].placement());
    }
    Layout::new(&claims, key_blocks)
}

fn norm_word(norm: Norm) -> u64 {
    match norm {
        Norm::Table { bound } => bound + 1,
        Norm::BoundByCaller => 0,
    }
}

/// SPEC.md section 5.4, row 6; Lean `Export.BoundedDepth.CompressionSponge.Claim.words`.
fn claim_words(statement: &Statement<'_>) -> Vec<F> {
    let bound = norm_word(statement.norm());
    let claim = statement.claim();
    let mut words = Vec::new();
    words.extend_from_slice(&[
        F::new(statement.blocks() as u64),
        F::new(bound),
        F::new(claim.m_in as u64),
        F::new(claim.r.len() as u64),
        F::new(claim.eval_a.len() as u64),
    ]);
    words.extend_from_slice(claim.c.data());
    words.extend_from_slice(&claim.X.to_dense_vec());
    append_coordinates(&mut words, &claim.r);
    append_coordinates(&mut words, &claim.eval_k[..D]);
    append_families(&mut words, &claim.eval_a);
    words
}

fn append_families(words: &mut Vec<F>, families: &[Vec<K>]) {
    let mut family = 0;
    while family < families.len() {
        append_coordinates(words, &families[family][..D]);
        family += 1;
    }
}

fn append_coordinates(words: &mut Vec<F>, coordinates: &[K]) {
    let mut index = 0;
    while index < coordinates.len() {
        words.extend_from_slice(&neo_math::field::coefficients(coordinates[index]));
        index += 1;
    }
}

trait EncodeClaim {
    fn words(&self) -> Vec<F>;
}

impl EncodeClaim for Statement<'_> {
    fn words(&self) -> Vec<F> {
        claim_words(self)
    }
}

fn ordered_messages<T: EncodeClaim>(statements: &[T]) -> Vec<Vec<F>> {
    let mut messages = Vec::with_capacity(statements.len());
    let mut index = 0;
    while index < statements.len() {
        messages.push(statements[index].words());
        index += 1;
    }
    messages
}

fn claim_messages(statements: &[Statement<'_>]) -> Vec<Vec<F>> {
    ordered_messages(statements)
}

fn absorb_statements(transcript: &mut Poseidon2Transcript, key: &VerificationKey, statements: &[Statement<'_>]) {
    let domain = const { domain_chunk_v1_2(DOMAIN) };
    transcript.absorb_v1_2(&domain);
    transcript::absorb_bytes(transcript, &key.to_bytes());
    absorb_claim_messages(transcript, &claim_messages(statements));
}

fn absorb_claim_messages(transcript: &mut Poseidon2Transcript, messages: &[Vec<F>]) {
    let mut index = 0;
    while index < messages.len() {
        transcript.absorb_v1_2(&messages[index]);
        index += 1;
    }
}

fn lookup_challenges(sponge: &mut Poseidon2Transcript) -> [F; layout::LOOKUPS] {
    let [a, b] = sponge.read_coin_v1_2().value;
    let [c, d] = sponge.read_coin_v1_2().value;
    [a, b, c, d]
}

fn statement_tables<T: CheckClaim>(statements: &[T]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < statements.len() {
        if statements[i].has_table() {
            count += 1;
        }
        i += 1;
    }
    count
}

fn challenges(
    sponge: &mut Poseidon2Transcript,
    statements: &[Statement<'_>],
    shape: &Layout,
    taus: [F; layout::LOOKUPS],
) -> weights::Challenges {
    use transcript::{challenge, challenges};
    let tables = statement_tables(statements);
    weights::Challenges {
        taus,
        omega: challenge(sponge),
        delta: challenge(sponge),
        gamma: challenge(sponge),
        mu: challenge(sponge),
        psi: [
            challenge(sponge),
            challenge(sponge),
            challenge(sponge),
            challenge(sponge),
        ],
        xi: challenges(sponge, tables),
        lambda: challenges(sponge, tables),
        beta: challenges(sponge, shape.table_witness_vars),
    }
}

fn sum_coordinates(values: &[K]) -> Word {
    let mut sum = Word { c0: 0, c1: 0 };
    let mut i = 0;
    while i < values.len() {
        sum = sum.add(Word::from_coordinate(values[i]));
        i += 1;
    }
    sum
}

trait ClaimTarget {
    fn target(&self, omega: Word, delta: Word, gamma: Word) -> Word;
}

impl ClaimTarget for Statement<'_> {
    fn target(&self, omega: Word, delta: Word, gamma: Word) -> Word {
        weights::target::claim(self, omega, delta, gamma)
    }
}

fn target_sum<T: ClaimTarget>(statements: &[T], omega: Word, delta: Word, gamma: Word, mu: Word) -> Word {
    let mut targets = Word { c0: 0, c1: 0 };
    let mut i = statements.len();
    while i > 0 {
        i -= 1;
        let target = statements[i].target(omega, delta, gamma);
        targets = targets.mul(mu).add(target);
    }
    targets
}

fn claimed_sum(statements: &[Statement<'_>], challenges: &weights::Challenges) -> K {
    let targets = target_sum(
        statements,
        Word::from_coordinate(challenges.omega),
        Word::from_coordinate(challenges.delta),
        Word::from_coordinate(challenges.gamma),
        Word::from_coordinate(challenges.mu),
    );
    let lookup = sum_coordinates(&challenges.xi);
    targets.add(lookup).coordinate()
}

fn inverse_point(layout: &Layout, rho: &[K]) -> Vec<K> {
    let mut point = rho[..layout.table_witness_vars].to_vec();
    point.resize(layout.inverse_vars, K::ZERO);
    point
}

fn table_poles_fit(witness: layout::CellSlice, bound: u64) -> bool {
    let poles = witness.len() as u128 + 2 * u128::from(bound) + 1;
    poles
        .checked_mul(poles)
        .is_some_and(|square| square <= u128::from(neo_math::field::Q))
}

fn error_terms(layout: &Layout, matrices: usize) -> Option<usize> {
    const { assert!(layout::LOOKUPS >= 4) };
    let mut tables = 0;
    let mut i = 0;
    while i < layout.cells.len() {
        let cell = layout.cells[i];
        if let Some((bound, _)) = cell.table {
            if !table_poles_fit(cell.witness, bound) {
                return None;
            }
            tables += 1;
        }
        i += 1;
    }
    let batch = weights::KAPPA + matrices + layout.cells.len();
    let key = 2 * (layout::LANE_VARS + layout.key_block_vars());
    Some(tables + batch + 2 + layout.witness_vars + 6 * layout.witness_vars + key)
}

/// SPEC.md section 3, `Spec.Compression.Rust.runBits`.
pub fn error_bits(layout: &Layout, public_cells: usize, matrices: usize) -> u32 {
    let Some(terms) = error_terms(layout, matrices) else {
        return 0;
    };
    let public_degree = 63.max(public_cells.saturating_sub(1));
    let count = terms as u128 + public_degree as u128;
    let q = u128::from(neo_math::field::Q);
    let quotient = (q * q) / count;
    127u32.saturating_sub(quotient.leading_zeros())
}
