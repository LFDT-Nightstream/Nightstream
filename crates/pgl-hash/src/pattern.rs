//! # DR-007 frames, DR-008 I/O patterns and tags (`Spec/Transcript/FiatShamir/Transcript.lean`, `Duplex.tag`)
//!
//! A tag is a constant of a parameter set. It binds the domain, the 12 parameter words and every
//! label and count of the pattern, and it is the only way labels reach the sponge. The sponge
//! itself absorbs only elements and counts. Protocol code never writes a pattern by hand: the
//! `Record` role records it from the schedule that hashes (`crate::role`).

use alloc::vec::Vec;

use pgl_arith::{DRAW, Fq};

use crate::shake::shake256;

/// DR-007's sample kinds and the elements one sample reads (`sampleElems`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum SampleKind {
    /// A challenge of `C = [−2, 2]^64`: 5 elements, decoded together (DR-023).
    C = 1,
    /// An element of E: 2 elements, the constant coordinate first.
    E = 2,
    /// An element of F_q: 1 element (digests).
    F = 3,
}

impl SampleKind {
    pub const fn elems(self) -> usize {
        match self {
            SampleKind::F => 1,
            SampleKind::E => 2,
            SampleKind::C => DRAW,
        }
    }
}

/// One operation of an I/O pattern. An absorb's payload in the frame is its element count
/// (LE8); a squeeze's is its kind byte then its sample count (LE4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PatternOp<'a> {
    Absorb { label: &'a [u8], elems: u64 },
    Squeeze { label: &'a [u8], kind: SampleKind, count: u32 },
}

/// A domain tag: two field elements, placed in lanes 12 and 13 of the initial sponge state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tag(pub [Fq; 2]);

const ABSORB: u8 = 1;
const SQUEEZE: u8 = 2;

/// `Op.frame`: `kind(1) ‖ len(label)(1) ‖ label ‖ LE8(len(payload)) ‖ payload`.
fn frame(out: &mut Vec<u8>, kind: u8, label: &[u8], payload: &[u8]) {
    let label_len = u8::try_from(label.len()).expect("labels are at most 255 bytes");
    out.push(kind);
    out.push(label_len);
    out.extend_from_slice(label);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
}

/// The bytes `Duplex.tag` hashes: the frames of `pgl/domain`, `pgl/params` and the pattern.
/// The test vectors pin these bytes (the step family's `tags.json`, key `input`).
pub fn frames(domain: &str, params: &[u64], pattern: &[PatternOp<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    frame(&mut out, ABSORB, b"pgl/domain", domain.as_bytes());
    let words: Vec<u8> = params.iter().flat_map(|w| w.to_le_bytes()).collect();
    frame(&mut out, ABSORB, b"pgl/params", &words);
    for op in pattern {
        match *op {
            PatternOp::Absorb { label, elems } => frame(&mut out, ABSORB, label, &elems.to_le_bytes()),
            PatternOp::Squeeze { label, kind, count } => {
                let mut payload = [0u8; 5];
                payload[0] = kind as u8;
                payload[1..].copy_from_slice(&count.to_le_bytes());
                frame(&mut out, SQUEEZE, label, &payload);
            }
        }
    }
    out
}

/// `Duplex.tag`: the first 16 bytes of SHAKE256 of the frames, as two LE words reduced mod q.
pub fn tag(domain: &str, params: &[u64], pattern: &[PatternOp<'_>]) -> Tag {
    let mut h = [0u8; 16];
    shake256(&frames(domain, params, pattern), &mut h);
    let (words, _) = h.as_chunks::<8>();
    Tag([Fq::reduce(u64::from_le_bytes(words[0])), Fq::reduce(u64::from_le_bytes(words[1]))])
}
