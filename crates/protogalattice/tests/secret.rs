//! The prover's secret buffers through the public API: a witness read back from bytes is refused
//! as the codec refuses, and classifying a vector keeps it in the caller's buffer.

use pgl_arith::codec::{self, DecodeError};
use pgl_testvec::load;
use protogalattice::{Assignment, Fq, Rq, Witness};

/// `rq/decode_reject.json`'s vectors give the codec's reason, the length or the first word not
/// below q. A length no input can have is a length error, checked before the buffer is allocated.
#[test]
fn witness_bytes_are_refused_as_the_codec_refuses() {
    for case in load("rq/decode_reject.json").cases.iter().filter(|c| c.str("target") == "vec") {
        let (bytes, m) = (case.hex("bytes"), case.u64("m") as usize);
        let want = codec::decode_rq_vec(&bytes, m).err();
        assert!(want.is_some(), "{}", case.str("label"));
        assert_eq!(Witness::from_bytes(&bytes, m).err(), want, "{}", case.str("label"));
    }
    assert_eq!(Witness::from_bytes(&[0; 8], usize::MAX).err(), Some(DecodeError::Length { expected: usize::MAX, found: 8 }));
}

/// `Assignment::new` and `Witness::new` classify the caller's vector in its own buffer, so no
/// unwiped copy is left behind. Rust reuses the buffer but does not promise to, so this fails if a
/// toolchain stops.
#[test]
fn classifying_keeps_the_callers_buffer() {
    let z: Vec<Fq> = (0..1000).map(Fq::reduce).collect();
    let at = z.as_ptr() as usize;
    assert_eq!(Assignment::new(z).as_ptr() as usize, at);
    let w = vec![Rq::ONE; 100];
    let at = w.as_ptr() as usize;
    assert_eq!(Witness::new(w).as_ptr() as usize, at);
}
