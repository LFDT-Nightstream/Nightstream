//! `vectors/rq/`: ring arithmetic, norms, the codec and challenges, through `pgl-arith`'s public
//! API. `rq/ajtai.json` is in `protogalattice` (`setup::commit`, on secret witnesses).

use pgl_arith::codec::{self, DecodeError};
use pgl_arith::{Challenge, D, DRAW, Fq, Q, Rq};
use pgl_testvec::load;

fn ring(w: [u64; D]) -> Rq {
    Rq::from_coeffs(w.map(|v| Fq::from_canonical(v).expect("vector inputs are canonical")))
}

#[test]
fn ring_json() {
    for case in &load("rq/ring.json").cases {
        let (a, b) = (ring(case.ring("a")), ring(case.ring("b")));
        assert_eq!(a + b, ring(case.ring("add")));
        assert_eq!(a - b, ring(case.ring("sub")));
        assert_eq!(-a, ring(case.ring("neg_a")));
        assert_eq!(a * b, ring(case.ring("mul")));
    }
}

#[test]
fn norms_json() {
    for case in &load("rq/norms.json").cases {
        let x = ring(case.ring("x"));
        assert_eq!(x.centred(), case.challenge("centred"));
        assert_eq!(x.inf_norm(), case.u64("inf_norm"));
        assert_eq!(x.one_norm().to_string(), case.str("one_norm"));
        assert_eq!(x.is_challenge(), case.bool("is_challenge"));
    }
}

#[test]
fn encode_json() {
    for case in &load("rq/encode.json").cases {
        let x = ring(case.ring("x"));
        assert_eq!(codec::encode_rq(&x), case.hex("bytes"));
        assert_eq!(codec::decode_rq(&case.hex("bytes")), Ok(x));
    }
}

#[test]
fn encode_vec_json() {
    for case in &load("rq/encode_vec.json").cases {
        let v: Vec<Rq> = case.rings("v").into_iter().map(ring).collect();
        assert_eq!(codec::encode_rq_vec(&v), case.hex("bytes"));
        assert_eq!(codec::decode_rq_vec(&case.hex("bytes"), case.u64("m") as usize), Ok(v));
    }
}

/// Raw words, so the cases with words `q` and `2^64 − 1` reach the decoder intact. The reason is
/// the length, or else the first word not below q, by its index in the whole input.
#[test]
fn decode_reject_json() {
    for case in &load("rq/decode_reject.json").cases {
        let bytes = case.hex("bytes");
        let (m, got) = match case.str("target") {
            "ring" => (1, codec::decode_rq(&bytes).err()),
            "vec" => {
                let m = case.u64("m") as usize;
                (m, codec::decode_rq_vec(&bytes, m).err())
            }
            t => panic!("unknown target {t}"),
        };
        let expected = if bytes.len() == codec::RQ_BYTES * m {
            let (words, _) = bytes.as_chunks::<8>();
            let word = words.iter().position(|w| u64::from_le_bytes(*w) >= Q).expect("a word not below q");
            DecodeError::NonCanonical { word }
        } else {
            DecodeError::Length { expected: codec::RQ_BYTES * m, found: bytes.len() }
        };
        assert_eq!(got, Some(expected), "{}", case.str("label"));
    }
}

/// A length no input can have is a length error, not an overflow.
#[test]
fn decode_rq_vec_huge_m() {
    assert_eq!(
        codec::decode_rq_vec(&[0; 8], usize::MAX),
        Err(DecodeError::Length { expected: usize::MAX, found: 8 })
    );
}

#[test]
fn challenge_json() {
    for case in &load("rq/challenge.json").cases {
        let draw: [u64; DRAW] = case.words("elements").try_into().expect("a draw is 5 elements");
        let c = Challenge::from_draw(&draw.map(|v| Fq::from_canonical(v).expect("vector inputs are canonical")));
        assert_eq!(*c.ring(), ring(case.ring("challenge")));
        assert_eq!(c.ring().centred(), case.challenge("centred"));
        assert_eq!(c.ring().is_challenge(), case.bool("is_challenge"));
    }
}
