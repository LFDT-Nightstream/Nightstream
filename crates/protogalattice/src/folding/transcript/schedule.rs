//! # The step's schedule: the single source of its transcript, I/O pattern and proof layout
//! (DR-027, section 7, which DR-030 keeps at `kl = kh`; `stackChallengesS`, `stackStepPattern`,
//! `encodeStackProof`, `decodeStackProof`, `laneChallenges`)
//!
//! DR-015's light chain through the rounds (`crate::folding::transcript::rounds`: the statement, α, β_lo, γ and the
//! rounds), then DR-027's stacked phases, each consuming the one before it:
//!
//! ```text
//! start ─────────► Rounds ─► Values ─► Claims ─► FoldF ─► StackTrace
//!   α, β_lo, γ        ρ         λ⃗        σ, δ     α_F, c
//! ```
//!
//! | Op | Label | Count (field elements) | Phase |
//! |---|---|---|---|
//! | the light step's, through the last `sum/r` | | | [`start`], [`Rounds::rounds`] |
//! | send, squeeze E | `sum/values`; `sum/lambda` | `4J`, `v_1` then `v_0`; `ℓ₂` | [`Values::values`] |
//! | send, squeeze C ×2 | `sum/claims`; `fold/sigma`, `fold/delta` | `128ν`, `Ŷ_1` then `Ŷ_0`; 1, 1 | [`Claims::claims`] |
//! | send, squeeze C, squeeze C | `fold/F`; `fold/alpha`; `fold/c` | `64t`; 1; 1 | [`FoldF::fold_f`] |
//!
//! The values come after `ρ` and before `λ⃗`, which weighs them, and the claims before `σ` (DR-027's
//! review, risk 1): the order is the phases', so no walk can change it. The prover (under `Hash`),
//! the verifier (under `Check`) and the tag (under `Record`) walk this chain. Under `Record` at v1's
//! shape, `2^19` elements and no public state, it yields `lane_fs/tags.json`'s 65-op
//! `v1_lane_step` (computed: 4 absorbs, 3 squeezes, 25 rounds of 2 ops, then 8).

use alloc::vec::Vec;
use core::convert::Infallible;

use pgl_arith::{Challenge, DRAW, E, Fq, Rq};
use pgl_hash::pattern::tag;
use pgl_hash::{ChallengeSeed, Check, Record, Replay, Role, Tag, bounded_nonce};

use crate::folding::transcript::bundle::{Reject, decode};
use crate::folding::transcript::rounds::{self, ACC_DOMAIN, RoundsTrace, STEP_DOMAIN, StatementInput};
use crate::circuit::ccs::shape::StepShape;
use crate::folding::LaneProtocol;

/// `ν = [E : F_q] = 2`: the coordinates of a stacked claim, so the rows the fold folds (DR-027,
/// section 4).
pub(crate) const ROWS: usize = 2;

/// The fold's `t = ⌈log₂ ν⌉ = 1`: the length of `β` and of `F` (Lean `stackT`).
pub(crate) const T: usize = ROWS.next_power_of_two().trailing_zeros() as usize;

/// `J = s + 2`: the readings each instance sends (Lean `stackReads`), 6 at v1.
pub(crate) fn reading_count(shape: &StepShape) -> usize {
    shape.s() + 2
}

/// `ℓ₂ = ⌈log₂ J⌉`: the coordinates of `λ⃗` (Lean `stackLam`), 3 at v1 and in the vectors.
pub(crate) fn ell2(shape: &StepShape) -> usize {
    reading_count(shape).next_power_of_two().trailing_zeros() as usize
}

/// `stackStepPattern` at the shape, recorded from the schedule (`tests::lane` pins it to
/// `lane_fs/tags.json`).
pub(crate) fn record_step(shape: &StepShape) -> Record {
    let mut rec = Record::new();
    let _ = replay(&mut rec, shape, &StatementInput::RECORD);
    rec
}

/// The I/O pattern of a recording, for tests that compare frames.
#[cfg(test)]
pub(crate) fn pattern_of(rec: &Record) -> Vec<pgl_hash::PatternOp<'static>> {
    rec.pattern().to_vec()
}

/// The step's tag, its proof's length and the accumulator's tag (`laneHash`), recorded from the
/// schedules under `Record`, with DR-008's domains and DR-015's parameter words: DR-027's step
/// pattern at the shape and the lane accumulator's digest pattern (`laneAccPattern`). DR-027 keeps
/// the words, and only the patterns tell the tags apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StackTags {
    step: Tag,
    proof_words: usize,
    acc: Tag,
}

impl StackTags {
    pub(crate) fn record(shape: &StepShape, protocol: LaneProtocol) -> StackTags {
        let words = shape.param_words();
        let step = record_step(shape);
        let acc = match protocol {
            LaneProtocol::V1 => tag(ACC_DOMAIN, &words, crate::folding::record_acc(shape).pattern()),
            LaneProtocol::CompactV2 => LaneProtocol::compact_tag(shape),
        };
        StackTags { step: tag(STEP_DOMAIN, &words, step.pattern()), proof_words: step.tape_words(), acc }
    }
    pub(crate) fn step(&self) -> Tag {
        self.step
    }
    /// The proof's length in words (`stackProofLen / 8`).
    pub(crate) fn proof_words(&self) -> usize {
        self.proof_words
    }
    pub(crate) fn acc(&self) -> Tag {
        self.acc
    }
}

/// `decodeStackProof` (plus 4 trailing nonce words for bounded-nonce profiles), then the
/// transcript of `stmt` and the proof under `Check` (`laneChallenges` / `v2Key28FsCheck`): every
/// challenge and message. On bounded-nonce profiles, the first three nonces are absorbed into the
/// main sponge immediately after squeezing `σ`, `δ`, and `α_F` (`fold/sigma_nonce`,
/// `fold/delta_nonce`, `fold/alpha_nonce`) so every subsequent challenge commits to prior nonces.
/// A proof of another length is `ProofLength`, a word `≥ q` is `NonCanonicalWord`, and a
/// bounded-nonce range or Q15 spectral violation is `FinalCheck`.
pub(crate) fn replay_proof(shape: &StepShape, tags: &StackTags, stmt: &StatementInput<'_>, proof: &[u8]) -> Result<StackTrace, Reject> {
    let total_words = tags.proof_words() + shape.bounded_nonce_words();
    let tape: Vec<Fq> = decode(proof, total_words)?;
    let (step_tape, nonce_words) = tape.split_at(tags.proof_words());
    let mut role = Check::new(tags.step(), step_tape);
    let mut tr = if let Some(bn) = shape.bounded_nonce_profile() {
        let mut idx = 0usize;
        let (_front, ph) = start(&mut role, shape, stmt);
        let Ok((_rho, ph)) = ph.rounds(|_, _| Ok::<_, Infallible>(()));
        let (_lambda, ph) = ph.values(());
        let ph = ph
            .claims_with_nonces((), |seed| {
                let n = nonce_words[idx];
                idx += 1;
                let (_, ch) = bounded_nonce::verify(bn, seed, n.get()).map_err(|_| Reject::FinalCheck)?;
                Ok((n, ch))
            })?;
        ph.fold_f_with_nonces((), |seed| {
            let n = nonce_words[idx];
            idx += 1;
            let (_, ch) = bounded_nonce::verify(bn, seed, n.get()).map_err(|_| Reject::FinalCheck)?;
            Ok((n, ch))
        })?
    } else {
        replay(&mut role, shape, stmt)
    };
    if !role.finish() {
        return Err(Reject::ProofLength);
    }
    let _ = &mut tr;
    Ok(tr)
}

/// Compute the four base-step (`i = 0`) nonces for `F'` on a bounded-nonce profile: `F'` runs the
/// causal fold transcript with `index = 0 - 1 = q - 1`, `acc_digest`, zero fresh commitment/state,
/// and zero proof words (`Key28.inputStatement`), absorbing each passing nonce before the next
/// squeeze.
#[cfg(feature = "prover")]
pub(crate) fn zero_proof_nonces(
    key: &crate::folding::LaneKey,
    acc_digest: &[Fq; 4],
) -> Result<[Fq; 4], crate::support::prover::ProveError> {
    let shape = key.shape();
    let Some(bn) = shape.bounded_nonce_profile() else {
        return Ok([Fq::ZERO; 4]);
    };
    let fresh = alloc::vec![Rq::ZERO; shape.kappa()];
    let state = alloc::vec![Fq::ZERO; 2 * shape.state_width()];
    let tape = alloc::vec![Fq::ZERO; key.tags().proof_words()];
    let mut role = Check::new(key.tags().step(), &tape);
    let (_front, ph) = rounds::start_with_index_word(
        &mut role,
        shape,
        key.pp().words(),
        Fq::ZERO - Fq::ONE,
        acc_digest,
        &fresh,
        &state,
    );
    let Ok((_rho, ph)) = Rounds(ph).rounds(|_, _| Ok::<_, Infallible>(()));
    let (_lambda, ph) = ph.values(());
    let ph = ph.claims_with_nonces((), |seed| {
        let (nonce, _, ch) = bounded_nonce::search(bn, seed).ok_or(crate::support::prover::ProveError::NonceSearch)?;
        Ok::<_, crate::support::prover::ProveError>((Fq::reduce(nonce), ch))
    })?;
    let tr = ph.fold_f_with_nonces((), |seed| {
        let (nonce, _, ch) = bounded_nonce::search(bn, seed).ok_or(crate::support::prover::ProveError::NonceSearch)?;
        Ok::<_, crate::support::prover::ProveError>((Fq::reduce(nonce), ch))
    })?;
    if !role.finish() {
        return Err(crate::support::prover::ProveError::SelfCheck(Reject::ProofLength));
    }
    Ok(tr.challenge_nonces)
}

/// Every challenge and message from α on, in the order the schedule produced them (Lean's
/// `StackChallenges` and the decoded `StackProof`). Only the last phase hands one out, complete.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StackTrace {
    pub(crate) alpha: Vec<E>,
    pub(crate) beta_lo: Vec<E>,
    pub(crate) gamma: E,
    pub(crate) rounds: Vec<Vec<E>>,
    pub(crate) rho: Vec<E>,
    /// `v_1` then `v_0`, `J` each: the fresh input's readings, then the accumulator's.
    pub(crate) values: Vec<E>,
    pub(crate) lambda: Vec<E>,
    /// `Ŷ_1` then `Ŷ_0`, `ν` ring elements each.
    pub(crate) claims: Vec<Rq>,
    pub(crate) sigma: Challenge,
    pub(crate) delta: Challenge,
    pub(crate) f: Vec<Rq>,
    pub(crate) alpha_f: Challenge,
    pub(crate) c: Challenge,
    /// Raw 5-word squeezes for `(σ, δ, α_F, c)` before decoding / DR-041 bounded-nonce rehash.
    pub(crate) challenge_seeds: [[Fq; DRAW]; 4],
    /// DR-041 nonces `(n_σ, n_δ, n_αF, n_c)` on bounded-nonce profiles (zero on v1).
    pub(crate) challenge_nonces: [Fq; 4],
}

impl StackTrace {
    /// The light step's transcript through the rounds.
    fn after_rounds(tr: RoundsTrace) -> StackTrace {
        let RoundsTrace { alpha, beta_lo, gamma, rounds, rho } = tr;
        StackTrace { alpha, beta_lo, gamma, rounds, rho, ..StackTrace::default() }
    }
    /// `v_1`.
    pub(crate) fn fresh_values(&self) -> &[E] {
        &self.values[..self.values.len() / 2]
    }
    /// `v_0`.
    pub(crate) fn acc_values(&self) -> &[E] {
        &self.values[self.values.len() / 2..]
    }
    /// `Ŷ_1`.
    pub(crate) fn fresh_claim(&self) -> &[Rq] {
        &self.claims[..ROWS]
    }
    /// `Ŷ_0`.
    pub(crate) fn acc_claim(&self) -> &[Rq] {
        &self.claims[ROWS..]
    }
}

/// The light step's statement, then α, β_lo and γ (`rounds::start`). Returns those three and the
/// rounds phase.
pub(crate) fn start<'r, R: Role>(r: &'r mut R, shape: &'r StepShape, stmt: &StatementInput<'_>) -> ((Vec<E>, Vec<E>, E), Rounds<'r, R>) {
    let (front, rounds) = rounds::start(r, shape, stmt);
    (front, Rounds(rounds))
}

/// The merged sum-check's ℓ rounds, the light step's.
pub(crate) struct Rounds<'r, R: Role>(rounds::Rounds<'r, R>);

impl<'r, R: Role> Rounds<'r, R> {
    /// The light step's rounds (`rounds::Rounds::rounds`). Returns ρ.
    pub(crate) fn rounds<Er>(self, msg: impl FnMut(usize, Option<E>) -> Result<R::Msg<E>, Er>) -> Result<(Vec<E>, Values<'r, R>), Er> {
        let (r, shape, tr) = self.0.rounds(msg)?;
        Ok((tr.rho.clone(), Values { r, shape, tr: StackTrace::after_rounds(tr) }))
    }
}

/// The readings' values at ρ, then λ⃗.
pub(crate) struct Values<'r, R: Role> {
    r: &'r mut R,
    shape: &'r StepShape,
    tr: StackTrace,
}

impl<'r, R: Role> Values<'r, R> {
    /// Send `v_1` then `v_0`, `J` elements of E each; squeeze λ⃗ ∈ E^{ℓ₂}. Returns λ⃗.
    pub(crate) fn values(mut self, v: R::Msg<E>) -> (Vec<E>, Claims<'r, R>) {
        self.tr.values = self.r.send::<E>("sum/values", 2 * reading_count(self.shape), v);
        self.tr.lambda = self.r.squeeze::<E>("sum/lambda", ell2(self.shape));
        (self.tr.lambda.clone(), Claims { r: self.r, shape: self.shape, tr: self.tr })
    }
}

/// The stacked claims, then the fold's σ and δ.
pub(crate) struct Claims<'r, R: Role> {
    r: &'r mut R,
    shape: &'r StepShape,
    tr: StackTrace,
}

impl<'r, R: Role> Claims<'r, R> {
    /// Send `Ŷ_1` then `Ŷ_0`, `ν` ring elements each, the coordinates of each in E's basis;
    /// squeeze σ ∈ C, then δ ∈ C. On bounded-nonce profiles, absorb `fold/sigma_nonce` and
    /// `fold/delta_nonce` immediately after each squeeze via `nonce_for`.
    pub(crate) fn claims_with_nonces<Er>(
        mut self,
        y: R::Msg<Rq>,
        mut nonce_for: impl FnMut([Fq; DRAW]) -> Result<(Fq, Challenge), Er>,
    ) -> Result<FoldF<'r, R>, Er> {
        let bounded = self.shape.bounded_nonce_profile().is_some();
        self.tr.claims = self.r.send::<Rq>("sum/claims", 2 * ROWS, y);
        let s0 = self.r.squeeze_one::<ChallengeSeed>("fold/sigma").0;
        self.tr.challenge_seeds[0] = s0;
        if bounded {
            let (n0, c0) = nonce_for(s0)?;
            self.r.absorb_words("fold/sigma_nonce", 1, core::iter::once(n0));
            self.tr.challenge_nonces[0] = n0;
            self.tr.sigma = c0;
        } else {
            self.tr.sigma = Challenge::from_draw(&s0);
        }
        let s1 = self.r.squeeze_one::<ChallengeSeed>("fold/delta").0;
        self.tr.challenge_seeds[1] = s1;
        if bounded {
            let (n1, c1) = nonce_for(s1)?;
            self.r.absorb_words("fold/delta_nonce", 1, core::iter::once(n1));
            self.tr.challenge_nonces[1] = n1;
            self.tr.delta = c1;
        } else {
            self.tr.delta = Challenge::from_draw(&s1);
        }
        Ok(FoldF { r: self.r, shape: self.shape, tr: self.tr })
    }

    /// Send `Ŷ_1` then `Ŷ_0`, using zero nonces for recording / v1 replay.
    pub(crate) fn claims(self, y: R::Msg<Rq>) -> FoldF<'r, R> {
        let Ok(next) = self.claims_with_nonces(y, |s| Ok::<_, Infallible>((Fq::ZERO, Challenge::from_draw(&s))));
        next
    }
}

/// The fold's F, then α_F and c.
pub(crate) struct FoldF<'r, R: Role> {
    r: &'r mut R,
    shape: &'r StepShape,
    tr: StackTrace,
}

impl<R: Role> FoldF<'_, R> {
    /// Send `F_1, …, F_t`, `t = 1`; squeeze α_F ∈ C, then c ∈ C. On bounded-nonce profiles,
    /// absorb `fold/alpha_nonce` after squeezing α_F and resolve both challenges via `nonce_for`.
    pub(crate) fn fold_f_with_nonces<Er>(
        mut self,
        f: R::Msg<Rq>,
        mut nonce_for: impl FnMut([Fq; DRAW]) -> Result<(Fq, Challenge), Er>,
    ) -> Result<StackTrace, Er> {
        let bounded = self.shape.bounded_nonce_profile().is_some();
        self.tr.f = self.r.send::<Rq>("fold/F", T, f);
        let s2 = self.r.squeeze_one::<ChallengeSeed>("fold/alpha").0;
        self.tr.challenge_seeds[2] = s2;
        if bounded {
            let (n2, c2) = nonce_for(s2)?;
            self.r.absorb_words("fold/alpha_nonce", 1, core::iter::once(n2));
            self.tr.challenge_nonces[2] = n2;
            self.tr.alpha_f = c2;
        } else {
            self.tr.alpha_f = Challenge::from_draw(&s2);
        }
        let s3 = self.r.squeeze_one::<ChallengeSeed>("fold/c").0;
        self.tr.challenge_seeds[3] = s3;
        if bounded {
            let (n3, c3) = nonce_for(s3)?;
            self.tr.challenge_nonces[3] = n3;
            self.tr.c = c3;
        } else {
            self.tr.c = Challenge::from_draw(&s3);
        }
        Ok(self.tr)
    }

    /// Send `F_1, …, F_t`, using zero nonces for recording / v1 replay.
    pub(crate) fn fold_f(self, f: R::Msg<Rq>) -> StackTrace {
        let Ok(tr) = self.fold_f_with_nonces(f, |s| Ok::<_, Infallible>((Fq::ZERO, Challenge::from_draw(&s))));
        tr
    }
}

/// The chain with no messages supplied: the verifier (under `Check`) and the pattern recorder
/// (under `Record`). Lean's `stackChallenges`.
pub(crate) fn replay<R: Replay>(r: &mut R, shape: &StepShape, stmt: &StatementInput<'_>) -> StackTrace {
    let (_front, ph) = start(r, shape, stmt);
    let Ok((_rho, ph)) = ph.rounds(|_, _| Ok::<_, Infallible>(R::no_msg()));
    let (_lambda, ph) = ph.values(R::no_msg());
    ph.claims(R::no_msg()).fold_f(R::no_msg())
}
