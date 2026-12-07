//! The byte codec's properties over generated values, beside `rq_vectors.rs`'s fixed cases: every
//! encoding decodes back, every other length is a length error before anything is written, and
//! a word not below q is reported by the index of the first one. The generator has a fixed seed,
//! so a failure replays.

mod common;

use common::Gen;
use pgl_arith::codec::{self, DecodeError, RQ_BYTES, WORD_BYTES};
use pgl_arith::{D, E, Fq, Rq};

const CASES: usize = 2000;

fn words_of(v: &[Rq]) -> Vec<Fq> {
    v.iter().flat_map(|x| *x.coeffs()).collect()
}

#[test]
fn every_encoding_decodes_back() {
    let mut g = Gen(1);
    for _ in 0..CASES {
        let w: Vec<Fq> = (0..g.below(100)).map(|_| g.fq()).collect();
        assert_eq!(codec::decode_words(&codec::encode_words(&w), w.len()), Ok(w));
        let e = E { re: g.fq(), im: g.fq() };
        assert_eq!(codec::decode_e(&codec::encode_e(&e)), Ok(e));
        let x = g.rq();
        assert_eq!(codec::decode_rq(&codec::encode_rq(&x)), Ok(x));
        let m = g.below(5) as usize;
        let v = g.rqs(m);
        let bytes = codec::encode_rq_vec(&v);
        assert_eq!(codec::decode_rq_vec(&bytes, m), Ok(v.clone()));
        let mut out = vec![Rq::ONE; m];
        assert_eq!(codec::decode_rq_vec_into(&bytes, out.iter_mut()), Ok(()));
        assert_eq!(out, v);
    }
}

/// Shorter or longer by 1 to 512 bytes, so never `512 m`.
#[test]
fn every_other_length_is_refused_before_anything_is_written() {
    let mut g = Gen(2);
    for _ in 0..CASES {
        let m = g.below(4) as usize;
        let mut bytes = codec::encode_rq_vec(&g.rqs(m));
        let delta = 1 + g.below(RQ_BYTES as u64) as usize;
        if g.below(2) == 0 && delta <= bytes.len() {
            bytes.truncate(bytes.len() - delta);
        } else {
            bytes.extend((0..delta).map(|_| g.next() as u8));
        }
        let length = |n: usize, size: usize| DecodeError::Length { expected: n * size, found: bytes.len() };
        assert_eq!(codec::decode_rq_vec(&bytes, m), Err(length(m, RQ_BYTES)));
        let mut out = vec![Rq::ONE; m];
        assert_eq!(codec::decode_rq_vec_into(&bytes, out.iter_mut()), Err(length(m, RQ_BYTES)));
        assert_eq!(out, vec![Rq::ONE; m], "nothing is written");
        if bytes.len() != RQ_BYTES {
            assert_eq!(codec::decode_rq(&bytes), Err(length(1, RQ_BYTES)));
        }
        if bytes.len() != 2 * WORD_BYTES {
            assert_eq!(codec::decode_e(&bytes), Err(length(2, WORD_BYTES)));
        }
        assert_eq!(codec::decode_words(&bytes, D * m), Err(length(D * m, WORD_BYTES)));
    }
}

/// One to three words not below q, at any positions: the error names the first, and the words
/// before it are already in `decode_rq_vec_into`'s elements.
#[test]
fn the_first_word_not_below_q_is_reported() {
    let mut g = Gen(3);
    for _ in 0..CASES {
        let m = 1 + g.below(4) as usize;
        let v = g.rqs(m);
        let mut bytes = codec::encode_rq_vec(&v);
        let n = D * m;
        let first = g.below(n as u64) as usize;
        let later: Vec<usize> = (0..g.below(3)).map(|_| first + g.below((n - first) as u64) as usize).collect();
        for &j in [first].iter().chain(&later) {
            bytes[WORD_BYTES * j..WORD_BYTES * (j + 1)].copy_from_slice(&g.not_canonical().to_le_bytes());
        }
        let bad = Err(DecodeError::NonCanonical { word: first });
        assert_eq!(codec::decode_words(&bytes, n).map(|_| ()), bad);
        assert_eq!(codec::decode_rq_vec(&bytes, m).map(|_| ()), bad);
        let mut out = vec![Rq::ONE; m];
        assert_eq!(codec::decode_rq_vec_into(&bytes, out.iter_mut()), bad);
        assert_eq!(words_of(&out)[..first], words_of(&v)[..first], "the words before the bad one are written");
        if m == 1 {
            assert_eq!(codec::decode_rq(&bytes).map(|_| ()), bad);
        }
    }
}
