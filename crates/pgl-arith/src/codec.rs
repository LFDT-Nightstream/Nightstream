//! # The byte codec (`Implementation/Transcript/Encoding/Bytes.lean`)
//!
//! Every format is a run of 8-byte little-endian canonical words. `encode_words` holds the one
//! encoding loop and `word` the one decoding step; the E, R_q and vector codecs are those at fixed
//! lengths. Decoders are exact: a wrong length or a word `≥ q` is an error, never a reduction, and
//! trailing bytes are rejected. Decoding is variable time. Ring elements decode a word at a time
//! straight into their coefficients, with no vector of words and no element-sized copy in
//! between, so the prover decodes its witness into a buffer it wipes
//! ([`decode_rq_vec_into`]).
//! (`challengeOfDraw` is [`Challenge::from_draw`](crate::Challenge::from_draw).)

use alloc::vec::Vec;

use crate::wire::Wire;
use crate::{D, E, Fq, Rq};

pub const WORD_BYTES: usize = 8;
pub const E_BYTES: usize = 16;
pub const RQ_BYTES: usize = WORD_BYTES * D;

/// Why bytes did not decode. Every failure of a Lean decoder collapses to `none`; here the reason
/// is kept, because it describes public bytes only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    Length { expected: usize, found: usize },
    NonCanonical { word: usize },
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecodeError::Length { expected, found } => write!(f, "expected {expected} bytes, found {found}"),
            DecodeError::NonCanonical { word } => write!(f, "word {word} is not below q"),
        }
    }
}
impl core::error::Error for DecodeError {}

/// `LE8` of each word, concatenated.
pub fn encode_words(words: &[Fq]) -> Vec<u8> {
    let mut out = Vec::with_capacity(WORD_BYTES * words.len());
    for w in words {
        out.extend_from_slice(&w.get().to_le_bytes());
    }
    out
}

/// That `bytes` is `n` items of `size` bytes. A length past `usize::MAX` is reported as
/// `usize::MAX`.
pub fn check_length(bytes: &[u8], n: usize, size: usize) -> Result<(), DecodeError> {
    if n.checked_mul(size) == Some(bytes.len()) {
        Ok(())
    } else {
        Err(DecodeError::Length { expected: n.saturating_mul(size), found: bytes.len() })
    }
}

/// `decodeCoeff`: the word at index `index` of the input.
fn word(b: &[u8; WORD_BYTES], index: usize) -> Result<Fq, DecodeError> {
    Fq::from_canonical(u64::from_le_bytes(*b)).ok_or(DecodeError::NonCanonical { word: index })
}

/// Exactly `n` canonical words from `bytes`.
pub fn decode_words(bytes: &[u8], n: usize) -> Result<Vec<Fq>, DecodeError> {
    check_length(bytes, n, WORD_BYTES)?;
    let (chunks, _) = bytes.as_chunks::<WORD_BYTES>();
    chunks.iter().enumerate().map(|(i, b)| word(b, i)).collect()
}

/// The words of a run of values, in order.
pub fn to_words<X: Wire>(values: &[X]) -> Vec<Fq> {
    let mut out = alloc::vec![Fq::ZERO; X::WORDS * values.len()];
    for (v, o) in values.iter().zip(out.chunks_exact_mut(X::WORDS)) {
        v.write_words(o);
    }
    out
}

/// Values from a run of words whose length is a multiple of `X::WORDS`.
pub fn from_words<X: Wire>(words: &[Fq]) -> Vec<X> {
    debug_assert_eq!(words.len() % X::WORDS, 0);
    words.chunks_exact(X::WORDS).map(X::read_words).collect()
}

/// `encodeFq2`: `LE8(re) ‖ LE8(im)`.
pub fn encode_e(x: &E) -> Vec<u8> {
    encode_words(&[x.re, x.im])
}

/// `decodeFq2`.
pub fn decode_e(bytes: &[u8]) -> Result<E, DecodeError> {
    let w = decode_words(bytes, 2)?;
    Ok(E::read_words(&w))
}

/// `RqC.encode`: 64 words, 512 bytes.
pub fn encode_rq(a: &Rq) -> Vec<u8> {
    encode_words(a.coeffs())
}

/// `RqC.decode`: exactly 512 bytes, all words below q.
pub fn decode_rq(bytes: &[u8]) -> Result<Rq, DecodeError> {
    let mut x = Rq::ZERO;
    decode_rq_vec_into(bytes, core::iter::once(&mut x))?;
    Ok(x)
}

/// `RqC.encodeVec`: the concatenation. The empty vector is the empty string.
pub fn encode_rq_vec(v: &[Rq]) -> Vec<u8> {
    encode_words(&to_words(v))
}

/// `RqC.decodeVec m`: exactly `512 m` bytes. The length is checked before anything is allocated,
/// and a word `≥ q` is reported by its index in the whole input.
pub fn decode_rq_vec(bytes: &[u8], m: usize) -> Result<Vec<Rq>, DecodeError> {
    check_length(bytes, m, RQ_BYTES)?;
    let mut out = alloc::vec![Rq::ZERO; m];
    decode_rq_vec_into(bytes, out.iter_mut())?;
    Ok(out)
}

/// `RqC.decodeVec m` into the `m` elements of `out`: exactly `512 m` bytes, checked before
/// anything is written. Each word goes straight into its coefficient. On an error, the words
/// before the bad one are already written, so a caller that decodes a secret wipes `out` either
/// way.
pub fn decode_rq_vec_into<'a>(bytes: &[u8], out: impl ExactSizeIterator<Item = &'a mut Rq>) -> Result<(), DecodeError> {
    check_length(bytes, out.len(), RQ_BYTES)?;
    let (words, _) = bytes.as_chunks::<WORD_BYTES>();
    for (i, (b, c)) in words.iter().zip(out.flat_map(Rq::coeffs_mut)).enumerate() {
        *c = word(b, i)?;
    }
    Ok(())
}
