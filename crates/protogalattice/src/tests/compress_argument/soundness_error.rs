//! The error is `Implementation/Folding/Lane/Computation/CompressError.lean`'s.

use std::vec;
use std::vec::Vec;

use super::{fixture, pinned};
use crate::compress::key::{KAPPA, V1_BLOCKS};
use crate::compress::layout::{TARGET_BITS, error_bits_for, place};
use crate::compress::{CompressError, layout_for};

/// `error_bits_for` for these claims at v1's shapes on the lane cube, `2^19` blocks a claim and
/// `s = 4`: each running claim with the bound `8064` of 63 folds, then the fresh claims.
fn v1_bits(running: usize, fresh: usize) -> f64 {
    let claims: Vec<(usize, Option<u64>)> = (0..running).map(|_| (V1_BLOCKS, Some(8064))).chain((0..fresh).map(|_| (V1_BLOCKS, None))).collect();
    let (cells, _, span) = place(&claims).expect("a placement");
    error_bits_for(&cells, span.next_power_of_two().trailing_zeros() as usize, 4, KAPPA)
}

/// `Implementation/Folding/Lane/Computation/CompressError.lean`'s figures at κ = 17 and `2^25` cells a claim: 121.45 bits for a
/// run of one step, its fresh claim alone, 121.09 for a run of several steps, above `2^−121` up to
/// 4 claims (`v1_error_4`), at least 120 up to 64 runs of several steps, 128 claims
/// (`v1_error_128`), 120.006 at 65 and 119.994 at 66 (computed; Lean's `error_gt_v1` from 131
/// claims). The layout refuses a 65th run whatever its steps, Lean's `k ≤ 64`. A fresh sum-check's
/// draws are at most `33 / q²`, 122.96 bits.
#[test]
fn the_error_is_leans() {
    assert!((v1_bits(0, 1) - 121.45).abs() < 0.005, "a run of one step: {}", v1_bits(0, 1));
    assert!((v1_bits(1, 1) - 121.09).abs() < 0.005, "a run of several steps: {}", v1_bits(1, 1));
    assert!((1..=2).all(|runs| v1_bits(runs, runs) > 121.0), "up to 4 claims");
    assert!((1..=64).all(|runs| v1_bits(runs, runs) >= TARGET_BITS), "up to 64 runs");
    assert!(v1_bits(64, 64) < 120.03, "64 runs are at the target: {}", v1_bits(64, 64));
    assert!(v1_bits(65, 65) >= TARGET_BITS && v1_bits(66, 66) < TARGET_BITS, "65 and 66 runs of several steps: {} and {}", v1_bits(65, 65), v1_bits(66, 66));
    let one_step = fixture().run(3);
    assert_eq!(layout_for(&vec![one_step; 65], pinned()).err(), Some(CompressError::Layout("more than 64 runs")), "65 runs");
    let fresh = crate::compress::layout::fresh_bits(25, 8);
    assert!((fresh - 122.96).abs() < 0.005, "a fresh sum-check at v1: {fresh}");
}
