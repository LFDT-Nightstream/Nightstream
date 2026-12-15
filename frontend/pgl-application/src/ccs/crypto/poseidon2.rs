//! Poseidon2 over `F_q`, `q = 2^64 − 59` (`decisions/poseidon2-p64-instance.md`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/crypto/poseidon2.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.
//!
//! The linear layers replace `p3-poseidon2` 0.5.3's `mds_light_permutation` with `MDSMat4` and
//! its `matmul_internal`, which the old file called. `tests/ccs_poseidon2_vectors.rs` checks
//! both instances against the old implementation's known answers.

use crate::Fq;

pub use super::poseidon2_constants::{INSTANCE_12, INSTANCE_16};

/// The width of `permute_state` (`crates/neo-params/src/poseidon2.rs`).
pub const WIDTH: usize = 16;
/// The words a sponge absorbs per permutation (`crates/neo-params/src/poseidon2.rs`).
pub const RATE: usize = 12;

pub const HALF_FULL_ROUNDS: usize = 4;
pub const PARTIAL_ROUNDS: usize = 22;

pub struct Instance<const T: usize> {
    pub initial: [[Fq; T]; HALF_FULL_ROUNDS],
    pub terminal: [[Fq; T]; HALF_FULL_ROUNDS],
    pub internal: [Fq; PARTIAL_ROUNDS],
    /// The internal linear layer is `J + diag(diagonal)`.
    pub diagonal: [Fq; T],
}

fn sbox(x: Fq) -> Fq {
    x.pow(7)
}

impl<const T: usize> Instance<T> {
    pub fn permute(&self, mut state: [Fq; T]) -> [Fq; T] {
        let full_round = |state: &mut [Fq; T], constants: &[Fq; T]| {
            for (lane, &constant) in state.iter_mut().zip(constants) {
                *lane = sbox(*lane + constant);
            }
            mds_light_permutation(state);
        };
        mds_light_permutation(&mut state);
        for constants in &self.initial {
            full_round(&mut state, constants);
        }
        for &constant in &self.internal {
            state[0] = sbox(state[0] + constant);
            matmul_internal(&mut state, self.diagonal);
        }
        for constants in &self.terminal {
            full_round(&mut state, constants);
        }
        state
    }
}

#[inline]
pub fn permute_state(state: [Fq; WIDTH]) -> [Fq; WIDTH] {
    INSTANCE_16.permute(state)
}

/// The external linear layer: `M_4 = circ(2, 3, 1, 1)` on each block of four lanes, then each
/// lane adds the sum over the blocks of the lanes at its place in the block. `T` is a multiple
/// of four.
pub fn mds_light_permutation<const T: usize>(state: &mut [Fq; T]) {
    const M4: [[u64; 4]; 4] = [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]];
    const { assert!(T.is_multiple_of(4)) }
    for block in state.as_chunks_mut::<4>().0 {
        let x = *block;
        for (out, row) in block.iter_mut().zip(M4) {
            *out = x.iter().zip(row).map(|(&xi, m)| xi * Fq::reduce(m)).sum();
        }
    }
    let sums: [Fq; 4] = core::array::from_fn(|i| state.iter().skip(i).step_by(4).copied().sum());
    for (k, x) in state.iter_mut().enumerate() {
        *x += sums[k % 4];
    }
}

/// The internal linear layer `J + diag(diagonal)`: each lane becomes its product with its
/// diagonal entry plus the sum of all lanes.
pub fn matmul_internal<const T: usize>(state: &mut [Fq; T], diagonal: [Fq; T]) {
    let sum: Fq = state.iter().copied().sum();
    for (x, d) in state.iter_mut().zip(diagonal) {
        *x = *x * d + sum;
    }
}
