//! # A counter: `z_{i+1} = z_i + 1` on each of the state's 4 elements
//! (`Proofs/Circuits/Assembly/ReferenceApps.lean`, `counterF` and `counterBlock`)
//!
//! The smallest application, built with `StepBuilder<Row>` as any application is, with no private
//! input and no gate. It holds on every state. The tests attach it to small packages. Lean's block
//! is in `vectors/reference_apps/apps.json`, and its CCS is this circuit's.

use alloc::vec::Vec;

use pgl_arith::Fq;

use crate::circuit::ccs::builder::{Affine, Row, StepBuilder, StepCircuit};

/// The counter's step.
pub fn circuit() -> StepCircuit {
    let b = StepBuilder::new(Row, 4, 0);
    let next: Vec<Affine> = b.input_state().into_iter().map(|z| z + Fq::ONE).collect();
    b.finish(&next).expect("a well-formed step")
}
