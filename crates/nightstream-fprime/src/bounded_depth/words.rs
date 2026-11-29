//! Lean `LightAssembler.interface`, `LightAssemblerSource.env`, `Lifecycle/BoundedDepth/State`.

use crate::package::{PackageError, COMMITMENT_WORDS, EVALUATIONS, PUBLIC_WORDS};
use neo_math::Fq;
use neo_transcript::{domain_chunk_v1_2, Poseidon2Transcript};
use p3_field::{Field, PrimeCharacteristicRing};

pub type KWords = [Fq; 2];

const POINT_COORDINATES: usize = crate::package::PI_CCS_V1_2_ROUND_COUNT;
const ROUND_COEFFICIENTS: usize = crate::package::PI_CCS_V1_2_ROUND_COEFFICIENT_COUNT;
const CHILDREN: usize = crate::DECOMPOSITION_K_RHO as usize;

fn hash_words(mut input: Vec<Fq>) -> [Fq; 4] {
    input.push(Fq::new(1));
    let mut sponge = Poseidon2Transcript::new_v1_2();
    sponge.absorb_v1_2(&input);
    let state = sponge.state();
    [state[0], state[1], state[2], state[3]]
}

fn append_pairs(words: &mut Vec<Fq>, pairs: &[KWords]) {
    let mut i = 0;
    while i < pairs.len() {
        words.extend_from_slice(&pairs[i]);
        i += 1;
    }
}

/// Lean `State.SlotData`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub commitment: Vec<Fq>,
    pub evaluations: Vec<KWords>,
    pub point: Vec<KWords>,
    pub public_input: Vec<Fq>,
    pub depth: u64,
}

impl Slot {
    /// HyperNova Definition 12, Lean `Step.defaultSlot`.
    pub fn default_slot() -> Self {
        Self {
            commitment: vec![Fq::new(0); COMMITMENT_WORDS],
            evaluations: vec![[Fq::new(0); 2]; EVALUATIONS],
            point: vec![[Fq::new(0); 2]; POINT_COORDINATES],
            public_input: vec![Fq::new(0); PUBLIC_WORDS],
            depth: 0,
        }
    }

    /// `State.serializeSlot`, in the order of `SlotExpr.words`.
    pub fn words(&self) -> Vec<Fq> {
        let mut words = self.commitment.clone();
        append_pairs(&mut words, &self.evaluations);
        append_pairs(&mut words, &self.point);
        words.extend_from_slice(&self.public_input);
        words.push(Fq::new(self.depth));
        words
    }

    /// `State.slotDigest`.
    pub fn digest(&self) -> [Fq; 4] {
        let mut input = const { domain_chunk_v1_2(b"HyperNova/NIVC/slot/v3") }.to_vec();
        input.extend_from_slice(&self.words());
        hash_words(input)
    }
}

/// Lean `State.State`.
#[derive(Clone, Debug)]
pub struct State {
    pub keys: [[Fq; 4]; 2],
    pub iteration: u64,
    pub z0: [Fq; 4],
    pub current: [Fq; 4],
    pub pc: u64,
    pub slots: [Slot; 2],
}

impl State {
    /// `State.stateHash`.
    pub fn hash(&self) -> [Fq; 4] {
        let mut input = const { domain_chunk_v1_2(b"HyperNova/NIVC/state/v3") }.to_vec();
        input.extend_from_slice(&self.keys[0]);
        input.extend_from_slice(&self.keys[1]);
        input.push(Fq::new(self.iteration));
        input.extend_from_slice(&self.z0);
        input.extend_from_slice(&self.current);
        input.push(Fq::new(self.pc));
        input.extend_from_slice(&self.slots[0].digest());
        input.extend_from_slice(&self.slots[1].digest());
        hash_words(input)
    }
}

/// Lean `encHash`.
pub fn encode_digest(digest: [Fq; 4]) -> Vec<Fq> {
    let mut words = Vec::with_capacity(PUBLIC_WORDS);
    words.push(Fq::new(1));
    while words.len() < PUBLIC_WORDS {
        let i = words.len() - 1;
        let cell = if i < 4 * 64 {
            let value = digest[i / 64].canonical_word();
            (value >> ((i % 64) as u32)) & 1
        } else {
            0
        };
        words.push(Fq::new(cell));
    }
    words
}

/// Lean `Refresh.Split`, `publicInputSplit`.
#[derive(Clone, Debug)]
pub struct Child {
    pub commitment: Vec<Fq>,
    pub evaluations: Vec<KWords>,
    pub digits: Vec<Fq>,
}

#[derive(Clone, Debug)]
pub enum FoldWords {
    Light {
        outputs: [Vec<KWords>; 2],
    },
    Refresh {
        children: Vec<Child>,
        outputs: Vec<Vec<KWords>>,
    },
}

/// Lean `LightAssemblerSource.Values`, `RefreshAssemblerSource.Values`.
#[derive(Clone, Debug)]
pub struct StepWords {
    pub iteration: u64,
    pub prior_pc: u64,
    pub selected: u64,
    pub keys: [[Fq; 4]; 2],
    pub states: [[Fq; 4]; 3],
    pub witness: Vec<Fq>,
    pub slots: [Slot; 7],
    pub digests: [[Fq; 4]; 5],
    pub fresh_commitment: Vec<Fq>,
    pub fresh_public_input: Vec<Fq>,
    pub rounds: Vec<[KWords; ROUND_COEFFICIENTS]>,
    pub fold: FoldWords,
}

impl StepWords {
    /// Lean `sharedEnd`.
    pub fn columns(&self) -> Result<Vec<Fq>, PackageError> {
        let slots_fit = self.slots.iter().all(|slot| {
            slot.commitment.len() == COMMITMENT_WORDS
                && slot.evaluations.len() == EVALUATIONS
                && slot.point.len() == POINT_COORDINATES
                && slot.public_input.len() == PUBLIC_WORDS
        });
        let outputs_fit = |outputs: &[Vec<KWords>], count| {
            outputs.len() == count && outputs.iter().all(|output| output.len() == EVALUATIONS)
        };
        let fold_fits = match &self.fold {
            FoldWords::Light { outputs } => outputs_fit(outputs, 2),
            FoldWords::Refresh { children, outputs } => {
                outputs_fit(outputs, 1 + CHILDREN)
                    && children.len() == CHILDREN
                    && children.iter().all(|child| {
                        child.commitment.len() == COMMITMENT_WORDS
                            && child.evaluations.len() == EVALUATIONS
                            && child.digits.len() == PUBLIC_WORDS
                    })
            }
        };
        if !slots_fit
            || !fold_fits
            || self.selected > 1
            || self.fresh_commitment.len() != COMMITMENT_WORDS
            || self.fresh_public_input.len() != PUBLIC_WORDS
            || self.rounds.len() != POINT_COORDINATES
        {
            return Err(PackageError::Input("step word shapes"));
        }
        let iteration = Fq::from_u64(self.iteration);
        let mut columns = encode_digest(self.digests[4]);
        columns.extend([
            iteration,
            iteration.try_inverse().unwrap_or(Fq::ZERO),
            Fq::from_bool(self.iteration != 0),
            Fq::from_u64(self.prior_pc),
            Fq::from_u64(self.selected),
        ]);
        columns.extend(self.keys.iter().flatten());
        columns.extend(self.states.iter().flatten());
        columns.extend(&self.witness);
        for slot in &self.slots {
            columns.extend(slot.words());
        }
        columns.extend(self.digests.iter().flatten());
        columns.extend(&self.fresh_commitment);
        columns.extend(&self.fresh_public_input);
        let outputs = match &self.fold {
            FoldWords::Light { outputs } => outputs.as_slice(),
            FoldWords::Refresh { children, outputs } => {
                columns.extend(children.iter().flat_map(|child| child.commitment.iter()));
                columns.extend(
                    children
                        .iter()
                        .flat_map(|child| child.evaluations.iter().flatten()),
                );
                columns.extend(children.iter().flat_map(|child| child.digits.iter()));
                outputs.as_slice()
            }
        };
        columns.extend(self.rounds.iter().flatten().flatten());
        for output in outputs {
            columns.extend(output.iter().flatten());
        }
        columns.extend(self.slots[3 + self.selected as usize].digest());
        columns.extend(self.slots[3].digest());
        columns.extend(self.slots[4].digest());
        columns.extend(self.slots[2].digest());
        Ok(columns)
    }
}
