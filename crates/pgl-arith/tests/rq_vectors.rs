//! `vectors/rq/`: ring arithmetic, norms, the codec and challenges, through `pgl-arith`'s public
//! API. `rq/ajtai.json` is in `protogalattice` (`setup::commit`, on secret witnesses).

use pgl_arith::codec::{self, DecodeError};
use pgl_arith::rq::{Toom8Pieces, Toom8Products};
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

fn prepare_vec(xs: &[Rq]) -> Vec<Toom8Pieces> {
    xs.iter()
        .map(|x| {
            let mut p = Toom8Pieces::ZERO;
            p.prepare(x);
            p
        })
        .collect()
}

fn add_contiguous_block(acc: &mut Toom8Products, a: &[Toom8Pieces], b: &[Toom8Pieces]) {
    macro_rules! dispatch {
        ($($n:literal),+) => {
            match a.len() {
                $(
                    $n => acc.add_contiguous::<$n>(
                        a.try_into().expect("a block length"),
                        b.try_into().expect("b block length"),
                    ),
                )+
                _ => {
                    for (pa, pb) in a.iter().zip(b) {
                        acc.add(pa, pb);
                    }
                }
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 16);
}

fn add_pair_contiguous_block(
    acc: &mut Toom8Products,
    mask_acc: &mut Toom8Products,
    a: &[Toom8Pieces],
    b: &[Toom8Pieces],
    mask: &[Toom8Pieces],
) {
    macro_rules! dispatch {
        ($($n:literal),+) => {
            match a.len() {
                $(
                    $n => acc.add_pair_contiguous::<$n>(
                        mask_acc,
                        a.try_into().expect("a block length"),
                        b.try_into().expect("b block length"),
                        mask.try_into().expect("mask block length"),
                    ),
                )+
                _ => {
                    for ((pa, pb), pm) in a.iter().zip(b).zip(mask) {
                        acc.add_pair_contiguous::<1>(mask_acc, &[*pa], &[*pb], &[*pm]);
                    }
                }
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 16);
}

#[test]
fn toom8x4_json() {
    let file = load("rq/toom8x4.json");
    assert_eq!(file.cases.len(), 22);
    let prepare_cases = pgl_testvec::Case(pgl_testvec::load_json("rq/toom8x4.json")).list("prepare_cases");
    assert_eq!(prepare_cases.len(), 4);
    for case in &prepare_cases {
        let label = case.str("label");
        let operand = ring(case.ring("operand"));
        let mut prepared = Toom8Pieces::ZERO;
        prepared.prepare(&operand);
        assert_eq!(
            prepared.raw_words().as_slice(),
            case.words("raw_words").as_slice(),
            "{label}: Toom8Pieces::prepare raw words must match Lean preparePieces"
        );
    }
    for case in &file.cases {
        let label = case.str("label");
        let a: Vec<Rq> = case.rings("a").into_iter().map(ring).collect();
        let b: Vec<Rq> = case.rings("b").into_iter().map(ring).collect();
        let expected = ring(case.ring("dot"));
        assert_eq!(a.len(), b.len(), "{label}");

        let schoolbook = a.iter().zip(&b).fold(Rq::ZERO, |s, (&x, &y)| s + x * y);
        assert_eq!(schoolbook, expected, "{label}: schoolbook");

        let pa = prepare_vec(&a);
        let pb = prepare_vec(&b);
        let sched = case.sub("schedule");
        let mut acc = Toom8Products::ZERO;
        match sched.str("kind") {
            "flat" => {
                for (x, y) in pa.iter().zip(&pb) {
                    acc.add(x, y);
                }
            }
            "contiguous" => {
                let mut offset = 0usize;
                for size in sched.words("blocks") {
                    let size = size as usize;
                    add_contiguous_block(&mut acc, &pa[offset..offset + size], &pb[offset..offset + size]);
                    offset += size;
                }
                assert_eq!(offset, a.len(), "{label}: contiguous partition");
            }
            "pair_contiguous" => {
                let mask: Vec<Rq> = sched.rings("mask").into_iter().map(ring).collect();
                let expected_mask = ring(sched.ring("mask_dot"));
                let pm = prepare_vec(&mask);
                let mut mask_acc = Toom8Products::ZERO;
                let mut offset = 0usize;
                for size in sched.words("blocks") {
                    let size = size as usize;
                    add_pair_contiguous_block(
                        &mut acc,
                        &mut mask_acc,
                        &pa[offset..offset + size],
                        &pb[offset..offset + size],
                        &pm[offset..offset + size],
                    );
                    offset += size;
                }
                assert_eq!(offset, a.len(), "{label}: pair_contiguous partition");
                assert_eq!(mask_acc.value(), expected_mask, "{label}: mask_dot");
            }
            "merged" => {
                let mut offset = 0usize;
                for size in sched.words("parts") {
                    let size = size as usize;
                    let mut part = Toom8Products::ZERO;
                    for (x, y) in pa[offset..offset + size].iter().zip(&pb[offset..offset + size]) {
                        part.add(x, y);
                    }
                    acc.merge(&part);
                    offset += size;
                }
                assert_eq!(offset, a.len(), "{label}: merged partition");
            }
            other => panic!("{label}: unknown schedule kind {other}"),
        }
        assert_eq!(acc.value(), expected, "{label}: toom8x4 dot");

        if a[0] != Rq::ZERO {
            let mut tampered = *b[0].coeffs();
            tampered[0] += Fq::ONE;
            let mut pb_tampered = pb.clone();
            pb_tampered[0].prepare(&Rq::from_coeffs(tampered));
            let mut bad = Toom8Products::ZERO;
            for (x, y) in pa.iter().zip(&pb_tampered) {
                bad.add(x, y);
            }
            assert_ne!(bad.value(), expected, "{label}: tamper must change dot");
        }
    }
}
