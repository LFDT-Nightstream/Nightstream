use neo_math::{field::coefficients, F, K};
use neo_transcript::Poseidon2Transcript;

pub(crate) fn challenge(sponge: &mut Poseidon2Transcript) -> K {
    K::new(sponge.read_coin_v1_2().value)
}

pub(crate) fn challenges(sponge: &mut Poseidon2Transcript, count: usize) -> Vec<K> {
    let mut point = Vec::with_capacity(count);
    while point.len() < count {
        point.push(challenge(sponge));
    }
    point
}

pub(crate) fn absorb_extension(sponge: &mut Poseidon2Transcript, values: &[K]) {
    let mut words = Vec::with_capacity(2 * values.len());
    let mut index = 0;
    while index < values.len() {
        let [real, imag] = coefficients(values[index]);
        words.push(real);
        words.push(imag);
        index += 1;
    }
    sponge.absorb_v1_2(&words);
}

fn pack_word(bytes: &[u8]) -> F {
    let mut remaining = bytes.len();
    let mut word = 0_u64;
    while remaining > 0 {
        remaining -= 1;
        word = word * 256 + u64::from(bytes[remaining]);
    }
    F::new(word)
}

pub fn byte_words(bytes: &[u8]) -> Vec<F> {
    let mut words = Vec::new();
    words.push(F::new(bytes.len() as u64));
    let mut remaining = bytes;
    while !remaining.is_empty() {
        let (chunk, rest) = remaining.split_at(remaining.len().min(7));
        words.push(pack_word(chunk));
        remaining = rest;
    }
    words
}

pub(crate) fn absorb_bytes(sponge: &mut Poseidon2Transcript, bytes: &[u8]) {
    sponge.absorb_v1_2(&byte_words(bytes));
}

pub(crate) fn session(transcript: &Poseidon2Transcript, label: &[u8]) -> Vec<u8> {
    [label, &transcript.state_prefix_v1_2()].concat()
}

#[cfg(test)]
#[path = "../tests/unit/transcript.rs"]
mod tests;
