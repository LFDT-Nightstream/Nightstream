//! The sponge against Lean's: every known answer that `formal/tests/Exec/ExecHash.lean` guards on
//! `shake128` and `shake256`, read from that file, so the two are checked on one list. Python's
//! `hashlib` wrote the answers, at lengths around each rate. SHAKE128 squeezed into words must give
//! the same answers, its words' little-endian bytes. Then SHAKE128 of two inputs at once against
//! each alone, at every input length across three blocks.

use pgl_hash::shake::{shake128, shake256};

/// `testBytes n`: the bytes `i % 251` for `i < n`.
fn test_bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i % 251) as u8).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Each `#guard toHex (shakeN input len) ==` and the hex string on the next line.
fn known_answers() -> Vec<(u32, Vec<u8>, usize, String)> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../formal/tests/Exec/ExecHash.lean");
    let text = std::fs::read_to_string(path).expect("Lean's SHAKE tests");
    let lines: Vec<&str> = text.lines().collect();
    let mut cases = Vec::new();
    for (k, line) in lines.iter().enumerate() {
        let Some(call) = line.strip_prefix("#guard toHex (shake").and_then(|l| l.strip_suffix(") ==")) else { continue };
        let (rate, rest) = call.split_once(' ').expect("shakeN and its arguments");
        let (input, len) = rest.rsplit_once(' ').expect("an input and a length");
        let input = match input {
            "abc" => b"abc".to_vec(),
            _ => test_bytes(input.strip_prefix("(testBytes ").and_then(|n| n.strip_suffix(')')).expect("testBytes n").parse().expect("a length")),
        };
        let answer = lines[k + 1].trim().trim_matches('"').to_string();
        cases.push((rate.parse().expect("128 or 256"), input, len.parse().expect("a length"), answer));
    }
    cases
}

#[test]
fn lean_known_answers() {
    let cases = known_answers();
    assert_eq!(cases.iter().filter(|c| c.0 == 128).count(), 9, "SHAKE128 cases read");
    assert_eq!(cases.iter().filter(|c| c.0 == 256).count(), 16, "SHAKE256 cases read");
    for (rate, input, len, answer) in cases {
        let mut out = vec![0u8; len];
        match rate {
            128 => shake128([&input[..]], [&mut out[..]]),
            _ => shake256(&input, &mut out),
        }
        assert_eq!(hex(&out), answer, "SHAKE{rate} of {} bytes, {len} out", input.len());
        if rate == 128 {
            let mut words = vec![0u64; len.div_ceil(8)];
            shake128([&input[..]], [&mut words[..]]);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len).collect();
            assert_eq!(hex(&bytes), answer, "SHAKE128 of {} bytes, {} words out", input.len(), words.len());
        }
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
