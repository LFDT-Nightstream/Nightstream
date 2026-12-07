//! # DR-018's reference application, a Poseidon2 hash chain (`Proofs/Circuits/Assembly/ChainApp.lean`,
//! `chainF` and `chainApp`)
//!
//! `z_{i+1}` is the first 4 elements of DR-008's Poseidon2 on `z_i` followed by 12 zeros, built
//! with `StepBuilder<Row>` as any application is. Each S-box is one `pow7` gate, `x^7 = y`,
//! with `x` the S-box input as an affine form and the round constant on column 0 (Lean's
//! `sboxRow`), in round order and lane order within a full round. So column 0 is the constant, 1
//! to 4 hold `z_i`, 5 to 8 `z_{i+1}`, and 9 to 158 the 150 S-boxes. Rows 0 to 149 are the
//! S-boxes', and 150 to 153 set `z_{i+1}`. Both pad to 256. Lean's block is
//! `vectors/lane_package/app.bin`, and its bytes are this circuit's CCS.
//!
//! The forms come from `pgl_hash::poseidon2::permute_with`, the transcript's own permutation,
//! with the gate as its S-box. Nothing in the prover path needs this circuit. It is the golden
//! vectors' application and the examples' (DR-018, decision 6).

use pgl_arith::Fq;
use pgl_hash::poseidon2::{WIDTH, permute_with};

use crate::circuit::ccs::builder::{Affine, Row, StepBuilder, StepCircuit};

/// The state's width.
pub const STATE_WIDTH: usize = 4;

/// The chain's step. Its `execute(z_i, &[])` gives `z_{i+1}` at columns 5 to 8.
pub fn circuit() -> StepCircuit {
    let mut b = StepBuilder::new(Row, STATE_WIDTH, 0);
    let z = b.input_state();
    let mut state: [Affine; WIDTH] = core::array::from_fn(|i| z.get(i).map_or_else(|| Fq::ZERO.into(), |&v| v.into()));
    permute_with(&mut state, &mut |x| b.pow7(x).into());
    b.finish(&state[..STATE_WIDTH]).expect("a well-formed step")
}
