//! # SHAKE128 and SHAKE256 (FIPS 202; `Implementation/Transcript/Hash/Keccak.lean`)
//!
//! SHAKE128 serves only DR-011's key and the prover's blinding mask, which DR-011's layout derives
//! from a secret seed. SHAKE256 serves only the domain tags. The sponge is Lean's `Keccak.shake`:
//! the input, then `0x1F`, zeros and a last `0x80` to a whole number of blocks, each block XORed
//! into the state and permuted, then the output read a block at a time with a permutation between
//! blocks. The permutation is RustCrypto's `keccak`. It runs on the ARMv8 SHA3 instructions when
//! the CPU has them and in software otherwise. Both are data-independent: XORs, rotations and
//! bit-clears on the lanes, with no branch and no memory address that depends on them. The mask's
//! seed goes through it under DIT, as every kernel on a secret does.
//!
//! The ARMv8 instructions hold a lane of two states in each register, so they permute two states
//! in one pass. So [`shake128`] takes `N` inputs and runs them two at a time there, as SuperNeo
//! derives its key (`neo-ajtai`). The software permutation takes one state at a time. The squeeze
//! writes bytes, or whole lanes as words ([`Output`]), which the key reads with no byte copy.

use keccak::{Backend, BackendClosure, Keccak, ParState1600};

/// SHAKE128's rate in bytes (`Keccak.shake128Rate`).
const SHAKE128_RATE: usize = 168;
/// SHAKE256's rate in bytes (`Keccak.shake256Rate`).
const SHAKE256_RATE: usize = 136;

/// The first `outs[k].len()` bytes or words of SHAKE128(`inputs[k]`) into `outs[k]`, for each `k`
/// ([`Output`]). The inputs have one length, and so do the outputs.
pub fn shake128<T: Output, const N: usize>(inputs: [&[u8]; N], outs: [&mut [T]; N]) {
    Keccak::new().with_backend(Shake { rate: SHAKE128_RATE, inputs, outs });
}

/// The first `out.len()` bytes of SHAKE256(`input`).
pub fn shake256(input: &[u8], out: &mut [u8]) {
    Keccak::new().with_backend(Shake { rate: SHAKE256_RATE, inputs: [input], outs: [out] });
}

/// What the squeeze writes: bytes, or 8-byte words. A word is a whole lane, which is its 8 bytes
/// read little-endian, so the words are the bytes read 8 at a time (`keyStream`'s words).
pub trait Output: Sized {
    /// The bytes in one, which divide the rate.
    const BYTES: usize;
    /// The state's first `out.len()` bytes or words, at most a block.
    fn squeeze(out: &mut [Self], lanes: &[u64; 25]);
}

impl Output for u8 {
    const BYTES: usize = 1;
    fn squeeze(out: &mut [u8], lanes: &[u64; 25]) {
        for (bytes, lane) in out.chunks_mut(8).zip(lanes) {
            bytes.copy_from_slice(&lane.to_le_bytes()[..bytes.len()]);
        }
    }
}

impl Output for u64 {
    const BYTES: usize = 8;
    fn squeeze(out: &mut [u64], lanes: &[u64; 25]) {
        out.copy_from_slice(&lanes[..out.len()]);
    }
}

/// `Keccak.shake` at `rate` on each input, as many at once as the backend permutes.
struct Shake<'a, T, const N: usize> {
    rate: usize,
    inputs: [&'a [u8]; N],
    outs: [&'a mut [T]; N],
}

impl<T: Output, const N: usize> BackendClosure for Shake<'_, T, N> {
    fn call_once<B: Backend>(self) {
        let Shake { rate, inputs, mut outs } = self;
        let permute = B::get_par_f1600();
        let width = ParState1600::<B>::default().len();
        for (inputs, outs) in inputs.chunks(width).zip(outs.chunks_mut(width)) {
            let (len, out_len) = (inputs[0].len(), outs[0].len());
            assert!(
                inputs.iter().all(|x| x.len() == len) && outs.iter().all(|o| o.len() == out_len),
                "the inputs have one length, and so do the outputs"
            );
            let mut states = ParState1600::<B>::default();
            // The last block holds the input's last `len % rate` bytes and the padding.
            let blocks = len / rate + 1;
            for b in 0..blocks {
                let range = b * rate..len.min((b + 1) * rate);
                for (state, input) in states.iter_mut().zip(inputs) {
                    xor_bytes(state, &input[range.clone()]);
                    if b + 1 == blocks {
                        let end = len % rate;
                        state[end / 8] ^= 0x1f << (8 * (end % 8));
                        state[rate / 8 - 1] ^= 0x80 << 56;
                    }
                }
                permute(&mut states);
            }
            let block = rate / T::BYTES;
            for (b, start) in (0..out_len).step_by(block).enumerate() {
                if b > 0 {
                    permute(&mut states);
                }
                let range = start..out_len.min(start + block);
                for (state, out) in states.iter().zip(outs.iter_mut()) {
                    T::squeeze(&mut out[range.clone()], state);
                }
            }
        }
    }
}

/// XOR `bytes`, at most a block, into the state's first lanes, 8 bytes to a lane, little-endian
/// (`loadLane`). The bytes after the last whole lane go into the next one, zero bytes when there
/// are none.
fn xor_bytes(state: &mut [u64; 25], bytes: &[u8]) {
    let (whole, rest) = bytes.as_chunks::<8>();
    for (lane, chunk) in state.iter_mut().zip(whole) {
        *lane ^= u64::from_le_bytes(*chunk);
    }
    let mut word = [0u8; 8];
    word[..rest.len()].copy_from_slice(rest);
    state[whole.len()] ^= u64::from_le_bytes(word);
}
