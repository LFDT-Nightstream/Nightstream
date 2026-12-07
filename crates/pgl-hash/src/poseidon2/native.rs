//! Native width-16 permutation. Within one call the lanes hold Montgomery residues
//! (x·2^64 mod q) in u64 words. The final conversion restores canonical field elements.

use super::{CONSTANT_COUNT, DIAGONAL, FULL_ROUNDS, PARTIAL_ROUNDS, ROUND_CONSTANTS, WIDTH};
use pgl_arith::{Fq, Q};

const RADIX_MOD_Q: u64 = Q.wrapping_neg();
const _: () = assert!(RADIX_MOD_Q == 59);
const INVERSE: u64 = {
    // Newton lifting doubles the number of correct low bits in each iteration.
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(RADIX_MOD_Q.wrapping_mul(inv)));
        i += 1;
    }
    assert!(RADIX_MOD_Q.wrapping_mul(inv) == 1);
    inv
};

const CONSTANTS: [u64; CONSTANT_COUNT] = {
    let mut words = [0; CONSTANT_COUNT];
    let mut i = 0;
    while i < CONSTANT_COUNT {
        words[i] = (ROUND_CONSTANTS[i] as u128 * RADIX_MOD_Q as u128 % Q as u128) as u64;
        i += 1;
    }
    words
};

const SIGNED_DIAGONAL: [i128; WIDTH] = {
    let mut words = [0; WIDTH];
    let mut i = 0;
    while i < WIDTH {
        let d = DIAGONAL[i] as i128;
        words[i] = if d > Q as i128 / 2 { d - Q as i128 } else { d };
        assert!(words[i] >= -9 && words[i] <= 9);
        i += 1;
    }
    words
};

/// Inputs to this reduction are below 60·2^64. Folding the high word gives
/// at most one carry, whose residue 59 then fits in the low word.
#[inline(always)]
fn reduce_small(x: u128) -> u64 {
    let (word, carry) = (x as u64).overflowing_add((x >> 64) as u64 * RADIX_MOD_Q);
    word + u64::from(carry) * RADIX_MOD_Q
}

/// For p = a·b, choose m so p + m·q has zero low word. Its high word is
/// hi(p) + m − hi(59m). Fold the single carry using 2^64 ≡ 59 (mod q).
#[inline(always)]
fn mul(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    let m = (p as u64).wrapping_mul(INVERSE);
    let correction = ((u128::from(m) * u128::from(RADIX_MOD_Q)) >> 64) as u64;
    let (word, carry) = ((p >> 64) as u64).overflowing_add(m - correction);
    word + u64::from(carry) * RADIX_MOD_Q
}

#[inline(always)]
fn sbox(x: u64) -> u64 {
    let square = mul(x, x);
    mul(mul(square, x), mul(square, square))
}

fn external(state: &mut [u64; WIDTH]) {
    let mut blocks = [0u128; WIDTH];
    for (input, out) in state.as_chunks::<4>().0.iter().zip(blocks.as_chunks_mut::<4>().0) {
        let [a, b, c, d] = input.map(u128::from);
        let sum = a + b + c + d;
        *out = [sum + a + 2 * b, sum + b + 2 * c, sum + c + 2 * d, sum + d + 2 * a];
    }
    let sums: [u128; 4] = core::array::from_fn(|i| blocks[i] + blocks[i + 4] + blocks[i + 8] + blocks[i + 12]);
    for (i, word) in state.iter_mut().enumerate() {
        *word = reduce_small(blocks[i] + sums[i % 4]);
    }
}

fn full_rounds(state: &mut [u64; WIDTH], constants: &[[u64; WIDTH]]) {
    for row in constants {
        for (word, &constant) in state.iter_mut().zip(row) {
            *word = sbox(reduce_small(u128::from(*word) + u128::from(constant)));
        }
        external(state);
    }
}

pub(super) fn permute(state: &mut [Fq; WIDTH]) {
    let mut words = state.map(|x| reduce_small(u128::from(x.get()) * u128::from(RADIX_MOD_Q)));
    external(&mut words);
    let (first, rest) = CONSTANTS.split_at(FULL_ROUNDS / 2 * WIDTH);
    let (partial, last) = rest.split_at(PARTIAL_ROUNDS);
    full_rounds(&mut words, first.as_chunks().0);
    for &constant in partial {
        words[0] = sbox(reduce_small(u128::from(words[0]) + u128::from(constant)));
        // The bias covers a −9 coefficient even for a noncanonical input word.
        let sum = words.iter().copied().map(i128::from).sum::<i128>() + 10 * i128::from(Q);
        for (word, diagonal) in words.iter_mut().zip(SIGNED_DIAGONAL) {
            *word = reduce_small((sum + diagonal * i128::from(*word)) as u128);
        }
    }
    full_rounds(&mut words, last.as_chunks().0);
    *state = words.map(|word| Fq::reduce(mul(word, 1)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn montgomery_product_accepts_noncanonical_words() {
        let cases = [0, 1, 58, 59, Q / 2, Q - 1, Q, Q + 1, u64::MAX - 1, u64::MAX];
        for a in cases {
            for b in cases {
                let actual = Fq::reduce(mul(a, b)) * Fq::reduce(RADIX_MOD_Q);
                assert_eq!(actual, Fq::reduce(a) * Fq::reduce(b));
            }
        }
    }
}
