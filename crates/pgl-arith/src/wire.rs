//! # Values as runs of canonical words
//!
//! The transcript absorbs field elements, and the proof is the run of words the prover sends.
//! `Wire` says how many words a value is and in which order (an E element is `re, im`; a ring
//! element is its 64 coefficients, `X^0` first). The transcript roles in `pgl-hash` use it to count
//! (the I/O pattern), to write (the prover's tape) and to read (the verifier's tape).

use crate::{D, E, Fq, Rq};

/// A value that is a fixed number of canonical words.
pub trait Wire: Copy + Default {
    /// The number of words.
    const WORDS: usize;
    /// Write the words into `out` (`out.len() == WORDS`).
    fn write_words(&self, out: &mut [Fq]);
    /// Read from `words` (`words.len() == WORDS`). The words are canonical by their type.
    fn read_words(words: &[Fq]) -> Self;
}

impl Wire for Fq {
    const WORDS: usize = 1;
    fn write_words(&self, out: &mut [Fq]) {
        out[0] = *self;
    }
    fn read_words(words: &[Fq]) -> Fq {
        words[0]
    }
}

impl Wire for E {
    const WORDS: usize = 2;
    fn write_words(&self, out: &mut [Fq]) {
        out[0] = self.re;
        out[1] = self.im;
    }
    fn read_words(words: &[Fq]) -> E {
        E { re: words[0], im: words[1] }
    }
}

impl Wire for Rq {
    const WORDS: usize = D;
    fn write_words(&self, out: &mut [Fq]) {
        out.copy_from_slice(self.coeffs());
    }
    fn read_words(words: &[Fq]) -> Rq {
        Rq::from_coeffs(core::array::from_fn(|i| words[i]))
    }
}
