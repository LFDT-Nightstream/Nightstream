//! # The compressed final proof's bytes
//!
//! Every run in a batch uses the same lane protocol. Its wire version is 1 for full accumulators
//! and 2 for compact accumulators (DR-035). DR-034 direct proofs use `PGL` kinds 16 and 17. They carry one input state per run, the
//! batched sum-checks, named values and the single-group witness opening.
//!
//! **General proof bytes.** `PGL`, kind 15, the wire version, then each run's part, each run's fresh sum-check, and the
//! argument. An element of `E` is its two words, and a count or a length is one word. Kind 10 was
//! the compressed final proof of the stacked runs, and no decoder reads it.
//!
//! | Part | Content |
//! |---|---|
//! | each run | `U_n`'s words without the index after two steps or more, `u_n`'s commitment (κ ring elements) and its input state (`w` words) |
//! | each run's fresh sum-check | `ℓ₀ + ℓ₁` rounds of `kh + 1` elements of `E` |
//! | each claim's named values | `Eval_K`, then each matrix's `Eval_A`, 64 elements of `E` each: each run's running claim after two steps or more, then each run's fresh claim |
//! | `W`'s commitment, `V`'s | each its length, then Akita's bytes |
//! | the sum-check | its round count, then each round's 4 coefficients |
//! | values | `W`'s at `ρ`, `V`'s 4 columns', the key's part |
//! | the key sum-check | its round count, then each round's 3 coefficients |
//! | the key's value | one element |
//! | the opening | its length, then Akita's bytes |
//!
//! `Pre`'s checks hold by the decoding: the verifier computes `u_n`'s output state,
//! `stateHash ⟨key, n, z_0, z_n, U_n⟩`, rather than read it, and after one step `U_1` is `u_⊥`
//! (`LaneAccumulator::initial`), not in the bytes either. The runs' count, their steps, their
//! matrices and their fresh sum-checks' shapes come from their statements, never from the bytes.
//! The argument's round counts and the Akita lengths are in the bytes, since the decoder has no
//! verification key: the layout and Akita's row fix them, and the verifier refuses any other count
//! before its transcript. Each commitment must be Akita's canonical encoding (`akita::commitment`),
//! and the opening's bytes are Akita's verifier's to read.

use alloc::vec::Vec;

use pgl_arith::{D, E, Fq};

use super::{CompressedFinalProof, RunPart, RunStatement};
use crate::folding::transcript::bundle::Commitment;
use crate::compress::sumcheck::{KeyRound, Round};
use crate::compress::{self, FreshMainRounds, Named, Proof, akita};
use crate::folding::LaneAccumulator;
use crate::lifecycle::LaneIvcKey;
use crate::support::wire::{FormatError, Kind, Reader, Writer};

impl RunPart {
    /// `U_n`'s words without the index after two steps or more, `u_n`'s commitment when present,
    /// then its input state.
    fn write(&self, w: &mut Writer) {
        if self.running.index() >= 1 {
            w.words(&self.running.words());
        }
        if let Some(fresh) = &self.fresh {
            w.rings(fresh.elements());
        }
        w.words(&self.input_state);
    }

    /// The part of a run of `n ≥ 1` steps under `key`, whose `U_n` is at fold index `n − 1`, and
    /// `u_⊥` after one step.
    fn read(key: &LaneIvcKey, n: u32, with_commitment: bool, r: &mut Reader<'_>) -> Result<RunPart, FormatError> {
        let (k, shape) = (key.lane_key(), key.lane_key().shape());
        let running = match n {
            0 => return Err(FormatError::Invalid),
            1 => LaneAccumulator::initial(k),
            _ => LaneAccumulator::new(k, n - 1, k.protocol().read(shape, r)?).map_err(|_| FormatError::Invalid)?,
        };
        let fresh = if with_commitment {
            Some(Commitment::new(k, r.rings(shape.kappa())?).map_err(|_| FormatError::Invalid)?)
        } else {
            None
        };
        let input_state = r.words(shape.state_width())?;
        Ok(RunPart { running, fresh, input_state })
    }
}

impl CompressedFinalProof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let kind = match self.argument.fresh_only.as_ref().map(|proof| &proof.rounds) {
            Some(FreshMainRounds::Full(_)) => Kind::DirectFreshProof,
            Some(FreshMainRounds::Factored(_)) => Kind::FactoredFreshProof,
            None => Kind::CompressedFinalProof,
        };
        let version = self.runs.first().map_or(1, |part| part.running.protocol().version());
        let mut w = Writer::versioned(kind, version);
        for part in &self.runs {
            part.write(&mut w);
        }
        if let Some(a) = &self.argument.fresh_only {
            for rounds in &a.fresh {
                for round in rounds {
                    write_es(&mut w, round);
                }
            }
            for named in &a.named {
                write_es(&mut w, named);
            }
            write_bytes(&mut w, &a.witness_commitment);
            match &a.rounds {
                FreshMainRounds::Full(rounds) => write_rounds(&mut w, rounds),
                FreshMainRounds::Factored(rounds) => write_rounds(&mut w, rounds),
            }
            write_es(&mut w, &[a.witness_value]);
            write_bytes(&mut w, &a.opening);
            return w.finish();
        }
        let a = &self.argument;
        for rounds in &a.fresh {
            for round in rounds {
                write_es(&mut w, round);
            }
        }
        for named in &a.named {
            write_es(&mut w, &named.eval_k);
            for family in &named.eval_a {
                write_es(&mut w, family);
            }
        }
        write_bytes(&mut w, &a.witness_commitment);
        write_bytes(&mut w, &a.inverse_commitment);
        write_rounds(&mut w, &a.rounds);
        write_es(&mut w, &[a.witness_value]);
        write_es(&mut w, &a.inverse_values);
        write_es(&mut w, &[a.key_part]);
        write_rounds(&mut w, &a.key_rounds);
        write_es(&mut w, &[a.key_value]);
        write_bytes(&mut w, &a.opening);
        w.finish()
    }

    /// The inverse of [`CompressedFinalProof::to_bytes`] for these runs, in their order, each of
    /// `n ≥ 1` steps under its key: exactly the header, each run's part, each run's fresh
    /// sum-check, each claim's named values for its matrices, and the argument, with every word
    /// below `q` and each commitment Akita's canonical encoding. Acceptance still needs
    /// [`verify_lane_ivc_compressed`](crate::verify_lane_ivc_compressed).
    pub fn from_bytes(runs: &[RunStatement<'_>], bytes: &[u8]) -> Result<CompressedFinalProof, FormatError> {
        let kind = match bytes.get(3).copied() {
            Some(kind) if kind == Kind::DirectFreshProof as u8 => Kind::DirectFreshProof,
            Some(kind) if kind == Kind::FactoredFreshProof as u8 => Kind::FactoredFreshProof,
            _ => Kind::CompressedFinalProof,
        };
        let direct = kind != Kind::CompressedFinalProof;
        let version = runs.first().map_or(1, |run| run.key.lane_key().protocol().version());
        if runs.iter().any(|run| run.key.lane_key().protocol().version() != version) {
            return Err(FormatError::Invalid);
        }
        let mut r = Reader::versioned(bytes, kind, version)?;
        let all_direct_fresh = !runs.is_empty() && runs.iter().all(|run| run.steps == 1 && run.key.setup().is_direct_fresh());
        if direct && !all_direct_fresh { return Err(FormatError::Invalid); }
        let parts = runs.iter().map(|run| RunPart::read(run.key, run.steps, !direct, &mut r)).collect::<Result<Vec<_>, _>>()?;
        if direct {
            let mut batch_shapes: Vec<(usize, usize)> = Vec::new();
            for run in runs {
                let setup = run.key.setup();
                let coefficients = setup.direct_fresh_degree() + 1;
                let width = if kind == Kind::FactoredFreshProof {
                    coefficients.checked_sub(2).ok_or(FormatError::Invalid)?
                } else {
                    coefficients
                };
                let key = (setup.direct_fresh_rounds(), width);
                if !batch_shapes.contains(&key) {
                    batch_shapes.push(key);
                }
            }
            let fresh = batch_shapes
                .into_iter()
                .map(|(rounds, coeffs)| (0..rounds).map(|_| (0..coeffs).map(|_| read_e(&mut r)).collect()).collect::<Result<Vec<Vec<E>>, _>>())
                .collect::<Result<Vec<_>, FormatError>>()?;
            let named = runs
                .iter()
                .map(|run| {
                    let count = run.key.setup().direct_named_len();
                    (0..count).map(|_| read_e(&mut r)).collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, FormatError>>()?;
            let witness_commitment = read_commitment(&mut r)?;
            let rounds = if kind == Kind::FactoredFreshProof {
                FreshMainRounds::Factored(read_rounds(&mut r)?)
            } else {
                FreshMainRounds::Full(read_rounds(&mut r)?)
            };
            let witness_value = read_e(&mut r)?;
            let opening = read_bytes(&mut r)?.to_vec();
            r.end()?;
            let argument = Proof::from_fresh_only(compress::FreshOnlyProof { witness_commitment, fresh, named, rounds, witness_value, opening });
            return Ok(CompressedFinalProof { runs: parts, argument });
        }
        let fresh = runs
            .iter()
            .map(|run| {
                let shape = run.key.lane_key().shape();
                (0..shape.ell()).map(|_| (0..=shape.kh()).map(|_| read_e(&mut r)).collect()).collect::<Result<Vec<Vec<E>>, _>>()
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        let running = runs.iter().filter(|run| run.steps >= 2);
        let named = running
            .chain(runs)
            .map(|run| {
                let eval_k = read_lanes(&mut r)?;
                let eval_a = (0..run.key.lane_key().shape().s()).map(|_| read_lanes(&mut r)).collect::<Result<Vec<_>, _>>()?;
                Ok(Named { eval_k, eval_a })
            })
            .collect::<Result<Vec<_>, FormatError>>()?;
        let witness_commitment = read_commitment(&mut r)?;
        let inverse_commitment = read_commitment(&mut r)?;
        let rounds: Vec<Round> = read_rounds(&mut r)?;
        let witness_value = read_e(&mut r)?;
        let inverse_values = read_array(&mut r)?;
        let key_part = read_e(&mut r)?;
        let key_rounds: Vec<KeyRound> = read_rounds(&mut r)?;
        let key_value = read_e(&mut r)?;
        let opening = read_bytes(&mut r)?.to_vec();
        r.end()?;
        let argument = Proof { witness_commitment, fresh, named, inverse_commitment, rounds, witness_value, inverse_values, key_part, key_rounds, key_value, opening, fresh_only: None };
        Ok(CompressedFinalProof { runs: parts, argument })
    }
}

fn write_es(w: &mut Writer, values: &[E]) {
    let words: Vec<Fq> = values.iter().flat_map(|value| [value.re, value.im]).collect();
    w.words(&words);
}

fn write_rounds<const N: usize>(w: &mut Writer, rounds: &[[E; N]]) {
    write_count(w, rounds.len());
    for round in rounds {
        write_es(w, round);
    }
}

fn write_count(w: &mut Writer, count: usize) {
    w.words(&[Fq::reduce(count as u64)]);
}

fn write_bytes(w: &mut Writer, bytes: &[u8]) {
    write_count(w, bytes.len());
    w.bytes(bytes);
}

fn read_e(r: &mut Reader<'_>) -> Result<E, FormatError> {
    Ok(E { re: r.word()?, im: r.word()? })
}

fn read_array<const N: usize>(r: &mut Reader<'_>) -> Result<[E; N], FormatError> {
    let mut values = [E::ZERO; N];
    for value in &mut values {
        *value = read_e(r)?;
    }
    Ok(values)
}

fn read_lanes(r: &mut Reader<'_>) -> Result<[E; D], FormatError> {
    read_array(r)
}

/// A count of rounds of `N` elements, then the rounds.
fn read_rounds<const N: usize>(r: &mut Reader<'_>) -> Result<Vec<[E; N]>, FormatError> {
    let count = r.count(2 * N)?;
    (0..count).map(|_| read_array(r)).collect()
}

/// A length, then that many bytes.
fn read_bytes<'b>(r: &mut Reader<'b>) -> Result<&'b [u8], FormatError> {
    let length = usize::try_from(r.word()?.get()).map_err(|_| FormatError::Length)?;
    r.take(length)
}

/// A length, then a commitment in Akita's canonical encoding.
fn read_commitment(r: &mut Reader<'_>) -> Result<Vec<u8>, FormatError> {
    let bytes = read_bytes(r)?;
    akita::commitment(bytes).map_err(|_| FormatError::NonCanonical)?;
    Ok(bytes.to_vec())
}
