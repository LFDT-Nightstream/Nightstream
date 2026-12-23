//! The sponge against Lean's: every case of `vectors/shake/shake.json`, which
//! `formal/scripts/shake_vectors.lean` writes from Lean's `shake128` and `shake256`. The cases are
//! those `formal/tests/Exec/ExecHash.lean` guards and inputs and outputs of lengths around each
//! rate. `vectors/shake_check.py` checks the file against Python's `hashlib`. SHAKE128 must give
//! each answer alone, beside one other input and beside seven, in every lane, in bytes and in
//! words, whose little-endian bytes are the answer. Then SHAKE128 of two and of eight inputs at
//! once against each alone, at input lengths across three blocks.

use std::collections::HashMap;

use pgl_hash::shake::{Output, shake128, shake256};
use pgl_testvec::{Case, load};

/// The `rate` of a SHAKE128 case (`Keccak.shake128Rate`).
const SHAKE128: u64 = 168;
/// The `rate` of a SHAKE256 case (`Keccak.shake256Rate`).
const SHAKE256: u64 = 136;

/// `testBytes n`: the bytes `i % 251` for `i < n`.
fn test_bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i % 251) as u8).collect()
}

/// The first `len` bytes or words of SHAKE128(`input`) from lane `lane` of `N`, whose other lanes
/// hold other inputs of its length.
fn shake128_in_lane<T: Output + Clone + Default, const N: usize>(input: &[u8], lane: usize, len: usize) -> Vec<T> {
    let inputs: [Vec<u8>; N] =
        core::array::from_fn(|k| if k == lane { input.to_vec() } else { input.iter().map(|b| b ^ ((k as u8).wrapping_mul(29) ^ 0x5a)).collect() });
    let mut outs: [Vec<T>; N] = core::array::from_fn(|_| vec![T::default(); len]);
    shake128(inputs.each_ref().map(Vec::as_slice), outs.each_mut().map(Vec::as_mut_slice));
    core::mem::take(&mut outs[lane])
}

/// SHAKE128(`input`) is `answer` from every lane of `N`, in bytes and in words.
fn shake128_answers<const N: usize>(input: &[u8], answer: &[u8]) {
    for lane in 0..N {
        let bytes: Vec<u8> = shake128_in_lane::<u8, N>(input, lane, answer.len());
        assert_eq!(bytes, answer, "SHAKE128 of {} bytes, {} out, lane {lane} of {N}", input.len(), answer.len());
        let words: Vec<u64> = shake128_in_lane::<u64, N>(input, lane, answer.len().div_ceil(8));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(answer.len()).collect();
        assert_eq!(bytes, answer, "SHAKE128 of {} bytes, {} words out, lane {lane} of {N}", input.len(), words.len());
    }
}

#[test]
fn lean_vectors() {
    let file = load("shake/shake.json");
    assert_eq!(file.header["schema"], "pgl-vectors/shake/v1");
    assert_eq!(file.header["count"], file.cases.len(), "cases read");
    let mut answers = HashMap::new();
    for case in &file.cases {
        let (rate, input, answer) = (case.u64("rate"), case.hex("input_hex"), case.hex("output_hex"));
        assert_eq!(answer.len() as u64, case.u64("out_len"), "SHAKE at rate {rate} of {} bytes", input.len());
        match rate {
            SHAKE128 => {
                shake128_answers::<1>(&input, &answer);
                shake128_answers::<2>(&input, &answer);
                shake128_answers::<8>(&input, &answer);
            }
            SHAKE256 => {
                let mut out = vec![0u8; answer.len()];
                shake256(&input, &mut out);
                assert_eq!(out, answer, "SHAKE256 of {} bytes, {} out", input.len(), answer.len());
            }
            _ => panic!("a case at rate {rate}"),
        }
        assert!(answers.insert((rate, input, answer.len()), answer).is_none(), "a case twice");
    }
    for rate in [SHAKE128, SHAKE256] {
        let block = rate as usize;
        for len in [0, 1, block - 1, block, block + 1, 2 * block + 1] {
            assert!(answers.keys().any(|(r, _, n)| (*r, *n) == (rate, len)), "no case at rate {rate} with {len} bytes out");
        }
    }
    let pairs = Case(file.header).list("prefix_pairs");
    for rate in [SHAKE128, SHAKE256] {
        assert!(pairs.iter().any(|p| (p.u64("rate"), p.u64("short_len"), p.u64("long_len")) == (rate, rate, rate + 1)), "no pair past a block at rate {rate}");
    }
    for pair in pairs {
        let (rate, input) = (pair.u64("rate"), pair.hex("input_hex"));
        let (short, long) = (pair.u64("short_len") as usize, pair.u64("long_len") as usize);
        let long_answer = &answers[&(rate, input.clone(), long)];
        assert_eq!(long_answer[..short], answers[&(rate, input, short)][..], "rate {rate}: {short} bytes are not the first of {long}");
    }
}

/// Two inputs at once give each one's output alone, at every input length up to three blocks
/// and output lengths around the rate, in bytes and in words, so each of a pair's states is padded
/// and squeezed alone.
#[test]
fn two_at_once_is_each_alone() {
    for len in 0..=3 * 168 + 1 {
        let x = test_bytes(len);
        let y: Vec<u8> = x.iter().map(|b| b ^ 0xa5).collect();
        for out_len in [0, 1, 167, 168, 169, 672] {
            let (mut a, mut b) = (vec![0u8; out_len], vec![0u8; out_len]);
            shake128([&x[..], &y[..]], [&mut a[..], &mut b[..]]);
            let (mut a1, mut b1) = (vec![0u8; out_len], vec![0u8; out_len]);
            shake128([&x[..]], [&mut a1[..]]);
            shake128([&y[..]], [&mut b1[..]]);
            assert_eq!((a, b), (a1, b1), "{len} bytes in, {out_len} out");
        }
        for words in [0, 1, 20, 21, 22, 84] {
            let (mut a, mut b) = (vec![0u64; words], vec![0u64; words]);
            shake128([&x[..], &y[..]], [&mut a[..], &mut b[..]]);
            let (mut a1, mut b1) = (vec![0u64; words], vec![0u64; words]);
            shake128([&x[..]], [&mut a1[..]]);
            shake128([&y[..]], [&mut b1[..]]);
            assert_eq!((a, b), (a1, b1), "{len} bytes in, {words} words out");
        }
    }
}

#[test]
fn eight_at_once_is_each_alone() {
    for len in [0, 1, 7, 8, 85, 167, 168, 169, 336, 505] {
        let inputs: [Vec<u8>; 8] =
            core::array::from_fn(|k| test_bytes(len).into_iter().map(|b| b ^ ((k as u8).wrapping_mul(29) ^ 0x5a)).collect());
        for out_len in [0, 1, 167, 168, 169, 672] {
            let mut batch: [Vec<u8>; 8] = core::array::from_fn(|_| vec![0u8; out_len]);
            shake128(inputs.each_ref().map(Vec::as_slice), batch.each_mut().map(Vec::as_mut_slice));
            for k in 0..8 {
                let mut single = vec![0u8; out_len];
                shake128([inputs[k].as_slice()], [single.as_mut_slice()]);
                assert_eq!(batch[k], single, "u8 lane {k}, {len} in, {out_len} out");
            }
        }
        for words in [0, 1, 20, 21, 22, 84] {
            let mut batch: [Vec<u64>; 8] = core::array::from_fn(|_| vec![0u64; words]);
            shake128(inputs.each_ref().map(Vec::as_slice), batch.each_mut().map(Vec::as_mut_slice));
            for k in 0..8 {
                let mut single = vec![0u64; words];
                shake128([inputs[k].as_slice()], [single.as_mut_slice()]);
                assert_eq!(batch[k], single, "u64 lane {k}, {len} in, {words} words out");
            }
        }
    }
}
