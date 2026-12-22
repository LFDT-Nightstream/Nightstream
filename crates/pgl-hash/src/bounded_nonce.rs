//! Bounded-nonce uniform `[-2, 2]^64` Q15 challenge sampler
//! (`Spec/Transcript/BoundedNonce.lean`, `Proofs/FPrime/ChallengeBind.lean`, DR-041).
//!
//! For each ring challenge, five canonical seed words from the transcript are combined with a
//! prover-supplied nonce `nonce < 2^b` in a DR-008 Poseidon2 duplex sponge under
//! `ProtogaLattice/v2/sampler/bounded_nonce`, squeezed to five field elements, decoded via DR-023's
//! `Challenge::from_draw`, and checked against `spectral::q15_threshold_sq(T)` at all 32 upper
//! half-plane odd 128th roots.

use pgl_arith::spectral::{self, first_q15_violation, q15_threshold_sq};
use pgl_arith::{Challenge, DRAW, Fq};

use crate::duplex;
use crate::pattern::{PatternOp, SampleKind, Tag, tag};

/// DR-041 domain label for the bounded-nonce rehash sponge.
pub const BOUNDED_NONCE_DOMAIN: &str = "ProtogaLattice/v2/sampler/bounded_nonce";

/// DR-041 parameter word (`[2]`).
pub const BOUNDED_NONCE_PARAMS: [u64; 1] = [2];

/// Bounded-nonce sampler profile `(T, b)`: certified operator-norm ceiling `T` and nonce width
/// `b` bits (`nonce ∈ [0, 2^b)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedNonceProfile {
    pub threshold_t: u64,
    pub nonce_bits: u32,
}

impl BoundedNonceProfile {
    /// Default rank-16 profile (`T = 27, b = 8`): honest failure `< 2^-128` for uniform
    /// independent draws (`uniform_t27_nonce8_honest_failure_lt`) and random-oracle grinding
    /// bound `<= 2^-140`.
    pub const V2_T27_B8: Self = Self { threshold_t: 27, nonce_bits: 8 };

    /// Narrower-threshold profile (`T = 21, b = 9`, `v2SamplerT21B9`).
    pub const V2_T21_B9: Self = Self { threshold_t: 21, nonce_bits: 9 };

    /// Strict upper bound `2^b` on valid nonces.
    #[inline]
    pub const fn nonce_limit(self) -> u64 {
        assert!(self.nonce_bits < 63, "nonce width must fit u64");
        1u64 << self.nonce_bits
    }

    /// Integer Q2.30 squared spectral threshold `(32768 * T - 91)^2`.
    #[inline]
    pub const fn threshold_sq(self) -> u64 {
        q15_threshold_sq(self.threshold_t)
    }
}

/// Why a bounded-nonce challenge draw failed verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundedNonceReject {
    /// `nonce >= 2^b`.
    NonceOutOfRange { nonce: u64, limit: u64 },
    /// Root `root` exceeded `q15_threshold_sq(T)`.
    SpectralNormExceeded { root: usize, eval_sq: u64, bound: u64 },
}

/// DR-008 domain tag for `boundedNonceDraw` (`(13763274471182895413, 3355443435112844970)`).
pub fn bounded_nonce_tag() -> Tag {
    tag(
        BOUNDED_NONCE_DOMAIN,
        &BOUNDED_NONCE_PARAMS,
        &[
            PatternOp::Absorb { label: b"", elems: (DRAW + 1) as u64 },
            PatternOp::Squeeze { label: b"", kind: SampleKind::F, count: DRAW as u32 },
        ],
    )
}

/// Squeeze five field words using a precomputed DR-041 tag.
#[inline]
fn draw_words_with_tag(tag: Tag, seed: [Fq; DRAW], nonce: Fq) -> [Fq; DRAW] {
    let input = [seed[0], seed[1], seed[2], seed[3], seed[4], nonce];
    let mut out = [Fq::ZERO; DRAW];
    duplex::hash(tag, &input, &mut out);
    out
}

/// Squeeze five field words from `Duplex.hash Duplex.v1 boundedNonceTag (seed ++ [nonce]) 5`.
pub fn draw_words(seed: [Fq; DRAW], nonce: Fq) -> [Fq; DRAW] {
    draw_words_with_tag(bounded_nonce_tag(), seed, nonce)
}

/// Compute the five squeezed words and decoded challenge for `(seed, nonce)`.
pub fn draw(seed: [Fq; DRAW], nonce: Fq) -> ([Fq; DRAW], Challenge) {
    let words = draw_words(seed, nonce);
    let challenge = Challenge::from_draw(&words);
    (words, challenge)
}

/// Verify that `nonce < 2^b` and that the derived challenge passes the integer Q15 check at `T`.
pub fn verify(
    profile: BoundedNonceProfile,
    seed: [Fq; DRAW],
    nonce: u64,
) -> Result<([Fq; DRAW], Challenge), BoundedNonceReject> {
    let limit = profile.nonce_limit();
    if nonce >= limit {
        return Err(BoundedNonceReject::NonceOutOfRange { nonce, limit });
    }
    let nonce_fq = Fq::from_canonical(nonce).expect("nonce < 2^63 < q");
    let (words, challenge) = draw(seed, nonce_fq);
    let bound = profile.threshold_sq();
    if let Some((root, eval_sq)) = first_q15_violation(&challenge.centred_coeffs(), bound) {
        return Err(BoundedNonceReject::SpectralNormExceeded { root, eval_sq, bound });
    }
    Ok((words, challenge))
}

/// Prover nonce search: returns the smallest `nonce ∈ [0, 2^b)` whose derived challenge passes
/// the Q15 check at `T`, along with its squeezed words and decoded challenge.
pub fn search(
    profile: BoundedNonceProfile,
    seed: [Fq; DRAW],
) -> Option<(u64, [Fq; DRAW], Challenge)> {
    let bound = profile.threshold_sq();
    let tag = bounded_nonce_tag();
    for nonce in 0..profile.nonce_limit() {
        let nonce_fq = Fq::from_canonical(nonce).expect("nonce < 2^63 < q");
        let words = draw_words_with_tag(tag, seed, nonce_fq);
        let challenge = Challenge::from_draw(&words);
        if spectral::first_q15_violation(&challenge.centred_coeffs(), bound).is_none() {
            return Some((nonce, words, challenge));
        }
    }
    None
}
