//! # DR-009's Poseidon2 circuit, a step on a public state (`Implementation/CCS/Computation/Poseidon2.lean`,
//! `Poseidon2.circuit`; DR-014, decision 9)
//!
//! DR-008's permutation, run once by the step builder on affine forms with [`Pow7`]'s rows. State
//! width `w = 16`: column 0 is the constant 1, columns 1–16 the input state, 17–32 the output
//! state, and 33–182 the 150 S-box outputs in round order (lane order within a full round), 256
//! columns after padding. Terms `(1, [1])` and `(−1, [0; 7])`, so row `r` reads
//! `(M₁ z)_r − (M₀ z)_r^7`:
//!
//! * row `j < 150` is `z_{33+j} − L_j(z)^7`. Matrix 0 holds `L_j`, the S-box input as an affine
//!   form with the round constant on column 0, and matrix 1 holds column `33 + j`;
//! * row `150 + i`, for `i < 16`, is `z_{17+i} − O_i(z)`. Matrix 0 has no cell there (`0^7 = 0`),
//!   and matrix 1 holds `z_{17+i} − O_i`, output `i`'s affine form subtracted from its column.
//!
//! 166 rows, 256 after padding. The cells come out in Lean's order, which the pp digest hashes
//! (`ccsWords`, 10684 words with the trailing `w`). The forms come from
//! `pgl_hash::poseidon2::permute_with`, the transcript's own permutation, with the builder's power
//! gate as its S-box.

use pgl_hash::poseidon2::{WIDTH, permute_with};

use crate::circuit::ccs::builder::{Affine, Pow7, StepBuilder, StepCircuit};

/// The circuit of every step of the chain. A light client builds its `CcsSummary` from its CCS;
/// the prover's `execute(input, &[])` gives the assignment, with the output state at columns
/// 17–32.
pub fn circuit() -> StepCircuit {
    let mut b = StepBuilder::new(Pow7, WIDTH, 0);
    let input = b.input_state();
    let mut state: [Affine; WIDTH] = core::array::from_fn(|i| input[i].into());
    permute_with(&mut state, &mut |x| b.pow7(x).into());
    b.finish(&state).expect("a well-formed step")
}
