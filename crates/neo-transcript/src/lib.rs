#![forbid(unsafe_code)]

mod poseidon2;

use neo_math::F;

pub use poseidon2::{domain_chunk_v1_2, fold_domain_chunk_v1_2, FoldCoin, Poseidon2Transcript};

fn prior_word(input: &[F], start: usize) -> F {
    let mut value = F::new(0);
    let mut bit = 0;
    while bit < 64 {
        let index = start + bit;
        value = if index < input.len() {
            value + F::new(1u64 << (bit as u32)) * input[index]
        } else {
            value
        };
        bit += 1;
    }
    value
}

/// Lean `ProductionKey.priorDigest` (`decisions/piccs-prior-state-digest.md`).
pub fn prior_digest_v1_2(public_input: &[F]) -> [F; 4] {
    [
        prior_word(public_input, 1),
        prior_word(public_input, 65),
        prior_word(public_input, 129),
        prior_word(public_input, 193),
    ]
}
