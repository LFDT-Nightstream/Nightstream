//! # What a step sends and why a verifier refuses it
//!
//! A step's bundle is one body (DR-014, decision 6; `encodeBundle`): the output state, the fresh
//! [`Commitment`] and the proof's bytes. Here are the body and its codec, the proof's canonical
//! words (`decodeProof`) and the reasons a verifier gives ([`Reject`]), which the step
//! (`crate::folding`) reads.

use alloc::vec::Vec;

use pgl_arith::{Fq, Rq, codec};

use crate::folding::LaneKey;
use crate::circuit::ccs::shape::StepShape;
use crate::support::wire::{FormatError, Kind, Reader, Writer};

/// A fresh commitment `A·w₁`: κ ring elements, κ the key's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment(Vec<Rq>);

impl Commitment {
    pub fn new(key: &LaneKey, cm: Vec<Rq>) -> Result<Commitment, Reject> {
        if cm.len() != key.shape().kappa() {
            return Err(Reject::CommitmentShape);
        }
        Ok(Commitment(cm))
    }
    pub fn elements(&self) -> &[Rq] {
        &self.0
    }
    /// Versioned canonical bytes: `encodeVec cm` after the header.
    pub fn to_bytes(&self) -> Vec<u8> {
        Writer::new(Kind::Commitment).rings(&self.0).finish()
    }
    pub fn from_bytes(key: &LaneKey, bytes: &[u8]) -> Result<Commitment, FormatError> {
        let mut r = Reader::new(bytes, Kind::Commitment)?;
        let cm = r.rings(key.shape().kappa())?;
        r.end()?;
        Ok(Commitment(cm))
    }
}

/// What a step of any kind sends (DR-014, decision 6): its output state `s_out` (`w` elements),
/// the fresh commitment and the proof's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Body {
    pub(crate) state: Vec<Fq>,
    pub(crate) fresh: Commitment,
    pub(crate) proof: Vec<u8>,
}

impl Body {
    /// DR-014's bundle (`encodeBundle`): `s_out` as `w` canonical words, the fresh commitment
    /// (`encodeVec`), then the proof's bytes.
    pub(crate) fn write(&self, w: &mut Writer) {
        w.words(&self.state).rings(&self.fresh.0).bytes(&self.proof);
    }
    /// `decodeBundle`: the body's `w` canonical words, κ ring elements and `proof_len` bytes, the
    /// proof left undecoded.
    pub(crate) fn read(shape: &StepShape, proof_len: usize, r: &mut Reader<'_>) -> Result<Body, FormatError> {
        let state = r.words(shape.state_width())?;
        let fresh = Commitment(r.rings(shape.kappa())?);
        let proof = r.take(proof_len)?.to_vec();
        Ok(Body { state, fresh, proof })
    }
    /// The bytes of `kind`: the header, then the body.
    pub(crate) fn to_bytes(&self, kind: Kind, version: u8) -> Vec<u8> {
        let mut w = Writer::versioned(kind, version);
        self.write(&mut w);
        w.finish()
    }
    /// The inverse of `to_bytes`, under `shape`. The proof's words are the verifier's to check.
    pub(crate) fn from_bytes(shape: &StepShape, kind: Kind, version: u8, proof_len: usize, bytes: &[u8]) -> Result<Body, FormatError> {
        let mut r = Reader::versioned(bytes, kind, version)?;
        let body = Body::read(shape, proof_len, &mut r)?;
        r.end()?;
        Ok(body)
    }
}

/// Why a verifier rejected. Every reason concerns public data, so it is safe to report. Lean's
/// reasons are DR-027's `RejectReason`, `IndexAtCap`, `ProofLength`, `NonCanonicalWord` and
/// `FinalCheck` in that order, which the step on the lane cube keeps. The others are this API's
/// size and key checks, which the verifier makes first, before decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reject {
    /// The fold index is `L` or more. Checked before anything else (`laneFsCheck`'s first line).
    IndexAtCap,
    /// The proof is not exactly the proof length.
    ProofLength,
    /// A proof word is `≥ q`.
    NonCanonicalWord { word: usize },
    /// An accumulator or commitment does not have this shape's sizes.
    AccumulatorShape,
    CommitmentShape,
    /// The input state or the bundle's output state does not have `w` elements.
    StateShape,
    /// The accumulator's digest was taken under another verifier key's tag.
    ForeignAccumulator,
    /// A check of `laneHolds` failed: the final check on the values, or the check of `λ⃗` on
    /// either instance's claim.
    FinalCheck,
}

/// The proof's canonical words, exactly `words` of them (`decodeStackProof`). The canonical check
/// must happen before hashing: the sponge reduces silently.
pub(crate) fn decode(proof: &[u8], words: usize) -> Result<Vec<Fq>, Reject> {
    codec::decode_words(proof, words).map_err(|e| match e {
        codec::DecodeError::NonCanonical { word } => Reject::NonCanonicalWord { word },
        _ => Reject::ProofLength,
    })
}
