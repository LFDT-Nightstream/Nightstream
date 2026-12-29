pub(super) mod secret;

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Rq};

use secret::{Secret, Witness};
use crate::ccs::{Cell, Columns, Rows, Term};
use crate::ccs::shape::StepShape;
use crate::folding::{LaneSetup, Layout, Owners};
use crate::folding::commitment::CommitKey;

/// A host witness on its way into a backend. Only this crate makes one.
pub struct Upload {
    pub(super) witness: Witness,
    pub(super) live: usize,
}

impl Upload {
    /// For a host backend: keep the buffer (still secret, wiped on drop).
    pub fn into_witness(self) -> Witness {
        self.witness
    }
    /// For a device backend: each ring element, raw, in order, to be copied into device memory.
    /// The copy is the backend's to protect.
    pub fn stage(&self, sink: &mut dyn FnMut(usize, &Rq)) {
        for (i, w) in self.witness.iter().enumerate() {
            sink(i, w.expose());
        }
    }
}

/// DR-030's step on the lane cube's read-only inputs, as a backend sees them: the application on
/// the lane cube's `2^(ℓ₀+ℓ₁)` rows, its layout, the commitment key of `κ × 2^ℓ₁` elements, the
/// assignment, and the input accumulator read through its linear equation over its claims at its
/// whole carried point. [`StepKernels::sumcheck`](crate::backend::StepKernels::sumcheck) runs DR-030's `Q` (`laneTExpr`): `NC` on the
/// fresh witness `w₁ = encodeLaneC z`'s lanes, `F` on the rows `M_l z` of the lane cube with each
/// column of width 0 read as 0 (`pubZC`), and the accumulator's term from the job's [`weights`],
/// [`point`], [`slack`] and [`claims`], its witness claim's `K̃_{0,a} ẽ^hi_a w̃₀` and its matrix
/// claims' `ẽ_a Ṽ_{l,a}`. A column whose value does not fit its span must make round 0's sum fail.
/// `Copy`: kernels keep it for the session.
///
/// [`weights`]: LaneInputs::weights
/// [`point`]: LaneInputs::point
/// [`slack`]: LaneInputs::slack
/// [`claims`]: LaneInputs::claims
#[derive(Clone, Copy)]
pub struct LaneInputs<'a> {
    pub(super) setup: &'a LaneSetup,
    pub(super) point: &'a [E],
    pub(super) slack: &'a Rq,
    pub(super) weights: &'a [Rq],
    pub(super) claims: &'a [Secret<Rq>],
    pub(super) z: &'a [Secret<Fq>],
}

impl<'a> LaneInputs<'a> {
    #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    pub(crate) fn setup(&self) -> &'a LaneSetup {
        self.setup
    }
    pub fn shape(&self) -> &'a StepShape {
        self.setup.verifier_key().shape()
    }
    /// The application's terms (public).
    pub fn terms(&self) -> &'a [Term] {
        self.setup.verifier_key().summary().terms()
    }
    /// Each matrix without its cells in the public columns (`privCCS`, public), on the lane cube's
    /// rows.
    pub fn private_matrices(&self) -> &'a [Vec<Cell>] {
        self.setup.private_matrices()
    }
    /// Each matrix's cells in the public columns `1..=2w` (public).
    pub fn public_cells(&self) -> &'a [Vec<Cell>] {
        self.setup.verifier_key().summary().public_cells()
    }
    /// The application's layout: each column's span of lanes (public).
    pub fn layout(&self) -> &'a Layout {
        self.setup.layout()
    }
    /// The commitment key (public; derived on demand when seeded).
    pub fn key(&self) -> &'a CommitKey {
        self.setup.key()
    }
    /// The input accumulator's whole carried point `r ∈ E^{ℓ₀+ℓ₁}` (public).
    pub fn point(&self) -> &'a [E] {
        self.point
    }
    /// The input accumulator's slack `u₀` (public).
    pub fn slack(&self) -> &'a Rq {
        self.slack
    }
    /// The weights `ω_i` of the input accumulator's equation, `2(s + 1)` (public).
    pub fn weights(&self) -> &'a [Rq] {
        self.weights
    }
    /// Secret: the input accumulator's claims at `r`, `2(s + 1)` ring elements, which the run
    /// carries.
    pub fn claims(&self) -> &'a [Secret<Rq>] {
        self.claims
    }
    /// Secret: the assignment `z`, `2^ℓz` values. `z_0` is not read: `F` reads the constant 1.
    pub fn assignment(&self) -> &'a [Secret<Fq>] {
        self.z
    }
    /// For a device backend: the assignment's raw values, in order, to be copied into device
    /// memory. `words` has one for each column. The copy is the backend's to protect.
    pub fn stage_assignment(&self, words: &mut [u64]) {
        assert_eq!(words.len(), self.z.len());
        for (word, v) in words.iter_mut().zip(self.z) {
            *word = v.expose().get();
        }
    }
    /// The private matrices' cells by column, for the CPU's claims and twisted reads.
    pub(crate) fn columns(&self) -> &'a Columns {
        self.setup.columns()
    }
    /// The private matrices' cells by row, for the CPU's tables.
    pub(crate) fn rows(&self) -> &'a Rows {
        self.setup.rows()
    }
    /// The layout's lanes by element, for the CPU's encoding and claims.
    pub(crate) fn owners(&self) -> &'a Owners {
        self.setup.owners()
    }
    /// One past the last row with a cell: every `M_l z` is zero from here on (public).
    pub(crate) fn used_rows(&self) -> usize {
        self.setup.used_rows()
    }
    /// The elements the assignment's columns reach (`LaneSetup::live_elements`, public): the
    /// assignment is zero from `LaneSetup::assignment_len` on, as the prover pads it, so
    /// `w₁ = encodeLaneC z` is zero from here on.
    pub fn live_elements(&self) -> usize {
        self.setup.live_elements()
    }
}
