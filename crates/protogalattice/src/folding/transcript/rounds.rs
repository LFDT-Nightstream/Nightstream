//! # The statement and the merged sum-check's rounds: the front of the step's transcript
//! (`Implementation/Transcript/FiatShamir/Rounds.lean`; `StackStatement` and `stackStatementAbsorbs` of `Implementation/Folding/Stack/Computation/Step.lean`)
//!
//! DR-008's statement on DR-007's duplex, then α, β_lo and γ, then DR-015's ℓ rounds. The step's
//! schedule (`folding::transcript::schedule`, DR-027's at `kl = kh`) begins with [`start`] and goes on from ρ with
//! its own phases. The domains are DR-008's, which DR-027 and DR-030 keep: the pattern tells the
//! tags apart from DR-015's.
//!
//! | Op | Label | Count (field elements) | Phase |
//! |---|---|---|---|
//! | absorb | `pgl/pp`, `pgl/index`, `acc/digest`, `fresh/cm` | 4, 1, 4, 64κ | [`statement`] |
//! | absorb, only when `w > 0` | `pgl/state` | 2w | [`statement`] |
//! | squeeze E | `sum/alpha`, `sum/beta`, `sum/gamma` | ℓ, ℓ₀, 1 | [`start`] |
//! | ℓ × (send, squeeze E) | `sum/round`, `sum/r` | 2kh; 1 | [`Rounds::rounds`] |
//!
//! (`acc/digest` also names the digest's own squeeze in each accumulator's digest schedule, as
//! DR-008 has it.)

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Rq};
use pgl_hash::Role;

use crate::circuit::ccs::shape::StepShape;

/// The step transcript's domain (DR-008), every step kind's.
pub(crate) const STEP_DOMAIN: &str = "ProtogaLattice/v1/step/poseidon2";
/// The accumulator digest's domain (DR-008), every accumulator's.
pub(crate) const ACC_DOMAIN: &str = "ProtogaLattice/v1/acc/poseidon2";

/// The statement's public values (`Statement`), borrowed for one walk.
pub(crate) struct StatementInput<'a> {
    pub(crate) pp: &'a [Fq; 4],
    pub(crate) index: u32,
    pub(crate) acc_digest: &'a [Fq; 4],
    pub(crate) fresh: &'a [Rq],
    /// DR-014's `x = (s_in, s_out)`: `2w` elements, the input state first.
    pub(crate) state: &'a [Fq],
}

impl StatementInput<'_> {
    /// What `Record` walks with: it reads only the counts the schedule names.
    pub(crate) const RECORD: StatementInput<'static> = StatementInput { pp: &[Fq::ZERO; 4], index: 0, acc_digest: &[Fq::ZERO; 4], fresh: &[], state: &[] };
}

/// The statement's absorbs (`statementAbsorbs`), accepting an explicit field word for `pgl/index`.
/// The public state is absorbed only when `w > 0`, so a CCS of state width 0 keeps DR-008's
/// pattern, and it comes before α, since `P_l` is affine in it (DR-014, decision 4).
pub(crate) fn statement_with_index_word<R: Role>(
    r: &mut R,
    shape: &StepShape,
    pp: &[Fq; 4],
    index_word: Fq,
    acc_digest: &[Fq; 4],
    fresh: &[Rq],
    state: &[Fq],
) {
    let index = [index_word];
    r.absorb::<Fq>("pgl/pp", 4, &[&pp[..]]);
    r.absorb::<Fq>("pgl/index", 1, &[&index[..]]);
    r.absorb::<Fq>("acc/digest", 4, &[&acc_digest[..]]);
    r.absorb::<Rq>("fresh/cm", shape.kappa(), &[fresh]);
    if shape.state_width() > 0 {
        r.absorb::<Fq>("pgl/state", 2 * shape.state_width(), &[state]);
    }
}

/// The statement, then α, β_lo and γ, using an explicit `pgl/index` field word.
pub(crate) fn start_with_index_word<'r, R: Role>(
    r: &'r mut R,
    shape: &'r StepShape,
    pp: &[Fq; 4],
    index_word: Fq,
    acc_digest: &[Fq; 4],
    fresh: &[Rq],
    state: &[Fq],
) -> ((Vec<E>, Vec<E>, E), Rounds<'r, R>) {
    statement_with_index_word(r, shape, pp, index_word, acc_digest, fresh, state);
    let alpha = r.squeeze::<E>("sum/alpha", shape.ell());
    let beta_lo = r.squeeze::<E>("sum/beta", shape.ell0());
    let gamma = r.squeeze_one::<E>("sum/gamma");
    ((alpha.clone(), beta_lo.clone(), gamma), Rounds::new(r, shape, alpha, beta_lo, gamma))
}

/// The statement, then α, β_lo and γ. Returns those three and the rounds phase. β_lo comes before
/// γ, because γ²'s coefficient depends on it (DR-015, section 2).
pub(crate) fn start<'r, R: Role>(r: &'r mut R, shape: &'r StepShape, stmt: &StatementInput<'_>) -> ((Vec<E>, Vec<E>, E), Rounds<'r, R>) {
    start_with_index_word(r, shape, stmt.pp, Fq::reduce(u64::from(stmt.index)), stmt.acc_digest, stmt.fresh, stmt.state)
}

/// The transcript every step kind shares up to ρ: α, β_lo, γ, then each round's message and its
/// challenge. Each kind's trace begins with it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RoundsTrace {
    pub(crate) alpha: Vec<E>,
    pub(crate) beta_lo: Vec<E>,
    pub(crate) gamma: E,
    pub(crate) rounds: Vec<Vec<E>>,
    pub(crate) rho: Vec<E>,
}

/// The merged sum-check's ℓ rounds.
pub(crate) struct Rounds<'r, R: Role> {
    r: &'r mut R,
    shape: &'r StepShape,
    tr: RoundsTrace,
}

impl<'r, R: Role> Rounds<'r, R> {
    /// The rounds after α, β_lo and γ, as [`start`] draws them.
    pub(crate) fn new(r: &'r mut R, shape: &'r StepShape, alpha: Vec<E>, beta_lo: Vec<E>, gamma: E) -> Rounds<'r, R> {
        Rounds { r, shape, tr: RoundsTrace { alpha, beta_lo, gamma, ..RoundsTrace::default() } }
    }

    /// For each round `i`: send `msg(i, ρ_{i−1})` (the round's degree `kh` in elements of E, the
    /// linear coefficient dropped), squeeze `ρ_i`.
    /// Returns the role, the shape and the transcript up to ρ, for the kind's next phase.
    pub(crate) fn rounds<Er>(mut self, mut msg: impl FnMut(usize, Option<E>) -> Result<R::Msg<E>, Er>) -> Result<(&'r mut R, &'r StepShape, RoundsTrace), Er> {
        let mut prev = None;
        for i in 0..self.shape.ell() {
            let m = self.r.send::<E>("sum/round", self.shape.kh(), msg(i, prev)?);
            self.tr.rounds.push(m);
            let ri = self.r.squeeze_one::<E>("sum/r");
            self.tr.rho.push(ri);
            prev = Some(ri);
        }
        Ok((self.r, self.shape, self.tr))
    }
}
