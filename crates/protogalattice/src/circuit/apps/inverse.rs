//! # An application with private inputs: a nonzero `a` and its inverse
//! (`Proofs/Circuits/Assembly/ReferenceApps.lean`, `inverseF` and `inverseBlock`)
//!
//! Two private inputs `a` and `b` with `a · b = 1`, so `a` is nonzero and `b` is its inverse, and
//! `z_{i+1} = (z_0 + a, z_1 · a, z_2 + z_3, z_3 + 1)`. It is built with `StepBuilder<Row>` and has
//! one product asserted equal to 1 and one product with the state. A step's private inputs are `a`
//! and `a⁻¹`, and any other pair is unsatisfied. The tests run it as an application other than the
//! reference one. Lean's block is in `vectors/reference_apps/apps.json`, and its CCS is this
//! circuit's.

use pgl_arith::Fq;

use crate::circuit::ccs::builder::{Row, StepBuilder, StepCircuit};

/// The step, with its 2 private inputs `a` and `b`.
pub fn circuit() -> StepCircuit {
    let mut b = StepBuilder::new(Row, 4, 2);
    let (z, p) = (b.input_state(), b.private_inputs());
    let one = b.mul(p[0], p[1]);
    b.assert_eq(one, Fq::ONE);
    let za = b.mul(z[1], p[0]);
    b.finish(&[z[0] + p[0], za.into(), z[2] + z[3], z[3] + Fq::ONE]).expect("a well-formed step")
}
