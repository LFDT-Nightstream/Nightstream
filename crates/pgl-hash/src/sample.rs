//! # What a squeeze returns (`sampleElems`, `sampleE`, `sampleChallenge`; `Spec/Transcript/FiatShamir/Transcript.lean`)
//!
//! A sample's kind is derived from the Rust type the schedule asks for, so a schedule cannot name
//! one kind in the pattern and read another from the sponge.

use pgl_arith::{Challenge, E, Fq};

use crate::pattern::SampleKind;

/// A value one squeeze request yields per sample.
pub trait Sample: Clone + Default {
    /// Its DR-007 kind, recorded in the pattern.
    const KIND: SampleKind;
    /// From `KIND.elems()` squeezed elements.
    fn from_elems(elems: &[Fq]) -> Self;
}

/// Kind F: one element (digests).
impl Sample for Fq {
    const KIND: SampleKind = SampleKind::F;
    fn from_elems(elems: &[Fq]) -> Fq {
        elems[0]
    }
}

/// Kind E: two elements, the constant coordinate first (`sampleE`).
impl Sample for E {
    const KIND: SampleKind = SampleKind::E;
    fn from_elems(elems: &[Fq]) -> E {
        E { re: elems[0], im: elems[1] }
    }
}

/// Kind C: 5 elements, then `challengeOfDraw` (`sampleChallenge`). A challenge's law is within
/// `2^−173` of the uniform law on `C` (DR-023).
impl Sample for Challenge {
    const KIND: SampleKind = SampleKind::C;
    fn from_elems(elems: &[Fq]) -> Challenge {
        Challenge::from_draw(elems.try_into().expect("a kind-C sample is 5 elements"))
    }
}
