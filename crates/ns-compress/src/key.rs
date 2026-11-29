//! The Ajtai key as a committed polynomial (ePrint 2026/1983 section 9; SPEC.md section 6).

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use akita_pcs::DensePoly;
use neo_ajtai::nightstream_fprime_setup::ExpandedKey;
use neo_math::field::CompactProductSum;
use neo_math::{KExtensions, D, F, K};
use neo_reductions::superneo_eval::EqualityWeights;
use p3_field::PrimeCharacteristicRing;
use rayon::prelude::*;

use crate::akita::prover::{Committed, Prover};
use crate::akita::requests::{self, Word};
use crate::akita::verifier::Verifier;
use crate::akita::{blocks_for_key_vars, Schedules, Shape, KEY_VARS, SCHEDULES};
use crate::layout::LANE_VARS;
use crate::weights::{powers, prefix_equality, Use, Uses, KAPPA};
use crate::Error;

pub(crate) const ROW_VARS: usize = 5;
const _: () = assert!(KAPPA <= 1 << ROW_VARS);

const MAGIC: &[u8; 16] = b"NS-COMPRESS-VK-1";

#[derive(Clone)]
pub struct VerificationKey {
    schedules: &'static Schedules,
    commitment: Vec<u8>,
    setup_prefixes: Vec<u8>,
    akita: Arc<[OnceLock<Verifier>]>,
}

impl VerificationKey {
    pub fn new(blocks: usize) -> Result<Self, Error> {
        Ok(Self::pinned(schedules_for(blocks)?))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        SCHEDULES
            .iter()
            .find(|schedules| schedules.key == bytes)
            .map(Self::pinned)
            .ok_or(Error::Key("the bytes are not a pinned key"))
    }

    fn pinned(schedules: &'static Schedules) -> Self {
        let mut input = &schedules.key[MAGIC.len() + 8..];
        let mut part = || {
            let (length, rest) = input.split_at(8);
            let (part, rest) = rest.split_at(u64::from_le_bytes(length.try_into().expect("a length")) as usize);
            input = rest;
            part.to_vec()
        };
        Self::of_parts(schedules, part(), part())
    }

    fn of_parts(schedules: &'static Schedules, commitment: Vec<u8>, setup_prefixes: Vec<u8>) -> Self {
        Self {
            schedules,
            commitment,
            setup_prefixes,
            akita: schedules.rows.iter().map(|_| OnceLock::new()).collect(),
        }
    }

    pub fn blocks(&self) -> usize {
        self.schedules.blocks()
    }

    pub(crate) fn commitment(&self) -> &[u8] {
        &self.commitment
    }

    pub(crate) fn akita(&self, shape: Shape) -> Result<&Verifier, Error> {
        let row = self
            .schedules
            .rows
            .iter()
            .position(|&row| shape.key == self.schedules.key_vars && row == (shape.witness, shape.inverse))
            .ok_or(Error::Layout("no Akita schedule row has these polynomials"))?;
        if let Some(verifier) = self.akita[row].get() {
            return Ok(verifier);
        }
        let verifier = Verifier::new(shape, &self.setup_prefixes)?;
        Ok(self.akita[row].get_or_init(|| verifier))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(self.blocks() as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.commitment.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.commitment);
        bytes.extend_from_slice(&(self.setup_prefixes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.setup_prefixes);
        bytes
    }
}

impl PartialEq for VerificationKey {
    fn eq(&self, other: &Self) -> bool {
        (self.blocks(), &self.commitment, &self.setup_prefixes)
            == (other.blocks(), &other.commitment, &other.setup_prefixes)
    }
}

impl Eq for VerificationKey {}

impl fmt::Debug for VerificationKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerificationKey")
            .field("blocks", &self.blocks())
            .finish_non_exhaustive()
    }
}

pub struct ProverKey {
    pub(crate) akita: Prover,
    pub(crate) committed: Committed,
    key: Arc<ExpandedKey>,
    source: Option<DensePoly<crate::akita::Base>>,
    verification: VerificationKey,
}

impl ProverKey {
    pub fn new(blocks: usize) -> Result<Self, Error> {
        let schedules = schedules_for(blocks)?;
        Self::of_key(schedules, ExpandedKey::production(schedules.blocks() as u64))
    }

    pub fn shared(blocks: usize) -> Result<Arc<Self>, Error> {
        static KEYS: [Mutex<Weak<ProverKey>>; SCHEDULES.len()] = [const { Mutex::new(Weak::new()) }; SCHEDULES.len()];
        let index = schedule_index(blocks)?;
        let mut slot = KEYS[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(key) = slot.upgrade() {
            return Ok(key);
        }
        // Rayon install can run another setup on the calling worker while it waits.
        let pool = crate::akita::large_stack_pool().ok_or(Error::Key("could not start the key setup workers"))?;
        let key = std::thread::Builder::new()
            .spawn(move || pool.install(|| Self::new(blocks)))
            .map_err(crate::akita::failed)?
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        let key = Arc::new(key);
        *slot = Arc::downgrade(&key);
        Ok(key)
    }

    fn of_key(schedules: &'static Schedules, key: Arc<ExpandedKey>) -> Result<Self, Error> {
        let akita = Prover::new(schedules)?;
        let (committed, source) = akita.commit_key_words(schedules.first(), key.shared_words())?;
        let verification = VerificationKey::of_parts(schedules, committed.bytes.clone(), akita.setup_prefixes()?);
        Ok(Self {
            akita,
            committed,
            source,
            key,
            verification,
        })
    }

    pub fn verification_key(&self) -> &VerificationKey {
        &self.verification
    }

    pub(crate) fn fold(&self, omega: K, active_blocks: usize, metal: bool) -> Vec<K> {
        if let (true, Some(source)) = (metal, &self.source) {
            let weights: Vec<_> = powers(omega, KAPPA)
                .into_iter()
                .map(|p| {
                    let (a, b) = p.to_limbs_u64();
                    [a, b]
                })
                .collect();
            if let Some(values) = source.metal_weighted_rows(&weights) {
                const {
                    assert!(size_of::<K>() == size_of::<[u64; 2]>());
                    assert!(align_of::<K>() == align_of::<[u64; 2]>());
                }
                let (ptr, len, cap) = values.into_raw_parts();
                // SAFETY: Akita returns canonical coordinate pairs. K is transparent over
                // [F; 2] and F is transparent over u64, with the same allocation layout.
                return unsafe { Vec::from_raw_parts(ptr.cast::<K>(), len, cap) };
            }
        }
        fold(&self.key, omega, active_blocks)
    }

    pub(crate) fn fold_remaining_blocks(&self, omega: K, lanes: &[K], folded: &mut Vec<K>) {
        fold_remaining_blocks(&self.key, omega, lanes, folded);
    }
}

// SPEC.md section 6.
fn fold(key: &ExpandedKey, omega: K, blocks: usize) -> Vec<K> {
    const TASK_CELLS: usize = 4096;
    const STRIPE_CELLS: usize = 1024;
    let powers = powers(omega, KAPPA);
    let cells = key.blocks() as usize * D;
    let mut folded = vec![K::ZERO; blocks * D];
    folded.par_chunks_mut(TASK_CELLS).enumerate().for_each_init(
        || vec![CompactProductSum::default(); STRIPE_CELLS],
        |scratch, (task, chunk)| {
            for (stripe, output) in chunk.chunks_mut(STRIPE_CELLS).enumerate() {
                let start = task * TASK_CELLS + stripe * STRIPE_CELLS;
                let sums = &mut scratch[..output.len()];
                sums.fill(CompactProductSum::default());
                let mut rows = key.words().chunks_exact(cells);
                let first_row = rows.next().expect("a key row");
                for (&power, row) in powers.iter().skip(1).zip(rows) {
                    for (sum, &word) in sums.iter_mut().zip(&row[start..]) {
                        *sum = sum.add_scaled_word(word, power);
                    }
                }
                for ((output, sum), &first) in output.iter_mut().zip(sums).zip(&first_row[start..]) {
                    let [real, imaginary] = sum.value().as_coeffs();
                    *output = K::from_coeffs([F::new(first) + real, imaginary]);
                }
            }
        },
    );
    folded
}

fn fold_remaining_blocks(key: &ExpandedKey, omega: K, lanes: &[K], folded: &mut Vec<K>) {
    const BLOCKS_PER_TASK: usize = 64;
    let first = folded.len();
    let blocks = key.blocks() as usize;
    if first == blocks {
        return;
    }
    let weights: Vec<[K; D]> = powers(omega, KAPPA)
        .into_iter()
        .map(|row| std::array::from_fn(|lane| row * lanes[lane]))
        .collect();
    folded.resize(blocks, K::ZERO);
    folded[first..]
        .par_chunks_mut(BLOCKS_PER_TASK)
        .enumerate()
        .for_each(|(task, output)| {
            let start = (first + task * BLOCKS_PER_TASK) * D;
            let mut sums = [[CompactProductSum::default(); 2]; BLOCKS_PER_TASK];
            for (row, weights) in key.words().chunks_exact(blocks * D).zip(&weights) {
                for (sum, element) in sums[..output.len()]
                    .iter_mut()
                    .zip(row[start..].chunks_exact(D))
                {
                    *sum = element
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(weights.as_chunks::<2>().0)
                        .fold(*sum, |[even, odd], (&[x, y], &[a, b])| {
                            [even.add_scaled_word(x, a), odd.add_scaled_word(y, b)]
                        });
                }
            }
            for (value, [even, odd]) in output.iter_mut().zip(sums) {
                *value = even.value() + odd.value();
            }
        });
}

pub fn key_blocks(blocks: usize) -> Result<usize, Error> {
    Ok(blocks_for_key_vars(KEY_VARS[schedule_index(blocks)?]))
}

fn schedules_for(blocks: usize) -> Result<&'static Schedules, Error> {
    Ok(&SCHEDULES[schedule_index(blocks)?])
}

fn schedule_index(blocks: usize) -> Result<usize, Error> {
    let mut i = 0;
    while i < KEY_VARS.len() {
        if blocks <= blocks_for_key_vars(KEY_VARS[i]) {
            return Ok(i);
        }
        i += 1;
    }
    Err(Error::Layout("no Akita schedule row has a key for this many blocks"))
}

impl Word {
    pub(crate) fn coordinate(self) -> K {
        K::new([F::new(self.c0), F::new(self.c1)])
    }
}

pub(crate) fn row_point(omega: K) -> Result<([K; ROW_VARS], K), Error> {
    let (words, scale) = requests::row_point(Word::from_coordinate(omega)).ok_or(Error::Challenge)?;
    let mut point = [K::new([F::new(0); 2]); ROW_VARS];
    let mut i = 0;
    while i < ROW_VARS {
        point[i] = words[i].coordinate();
        i += 1;
    }
    Ok((point, scale.coordinate()))
}

/// SPEC.md Algorithm 9, step 10.
pub(crate) fn block_weights(uses: &Uses) -> Vec<K> {
    let blocks = uses
        .claims
        .iter()
        .map(|claim| claim.blocks)
        .max()
        .unwrap_or(0);
    let points: Vec<EqualityWeights> = uses
        .claims
        .iter()
        .map(|claim| EqualityWeights::new(&claim.point))
        .collect();
    (0..blocks)
        .into_par_iter()
        .map(|block| {
            uses.claims
                .iter()
                .zip(&points)
                .filter(|(claim, _)| block < claim.blocks)
                .map(|(claim, point)| claim.coefficient * point.at(block))
                .sum()
        })
        .collect()
}

fn block_weight(claims: &[Use], blocks: &[K]) -> Word {
    let mut sum = Word::ZERO;
    let mut i = 0;
    while i < claims.len() {
        let claim = &claims[i];
        let prefix = Word::from_coordinate(prefix_equality(&claim.point, claim.blocks, blocks));
        sum = sum.add(Word::from_coordinate(claim.coefficient).mul(prefix));
        i += 1;
    }
    sum
}

fn lane_weight(form: &[K; D], point: &[K]) -> Word {
    let mut sum = Word::ZERO;
    let mut lane = 0;
    while lane < D {
        let equality = crate::weights::prefix::equality_at(point, 0, lane);
        sum = sum.add(equality.mul(Word::from_coordinate(form[lane])));
        lane += 1;
    }
    sum
}

pub(crate) fn weight_at(uses: &Uses, point: &[K]) -> K {
    let lanes = &point[..LANE_VARS];
    let blocks = &point[LANE_VARS..];
    let by_block = block_weight(&uses.claims, blocks);
    lane_weight(&uses.form, lanes).mul(by_block).coordinate()
}

#[cfg(test)]
#[path = "../tests/unit/key.rs"]
mod tests;
