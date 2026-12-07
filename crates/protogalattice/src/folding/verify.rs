//! # The verifier on the lane cube (`laneFsCheck`, `laneFsVerify`, `laneHolds`, `laneFinalVC`,
//! `laneOut`; DR-030, section 3, on DR-027's section 7)
//!
//! It gives the first applicable reason, in Lean's order, or accepts:
//!
//! 1. `IndexAtCap`: the fold index is `L` or more;
//! 2. `ProofLength`: the proof is not `stackProofLen` bytes at `kl = kh`;
//! 3. `NonCanonicalWord`: a word of the proof is not below `q`;
//! 4. `FinalCheck`: one of `laneHolds`' three checks fails: the final check on the values, with
//!    DR-014's public term at the whole point `ρ`, and the check of `λ⃗` on each instance's claim.
//!
//! The API's size and key checks come before decoding. The transcript is DR-027's at the lane
//! shape (`laneChallenges`, `super::transcript::schedule`). Beyond the transcript and the output, it reads `Ŷ`
//! only through its constant terms, `F` not at all, and the values `v_{0,0}, …, v_{0,s}` and
//! `v_{1,s+1}` only in the checks of `λ⃗`. It rebuilds the input's multipliers from its generators
//! and computes the output's, `(ρ, λ⃗, μ_0', K')`, itself.

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Rq};

use crate::folding::claims::reads::{Linear, linear, v_acc, weight0, weights_k};
use crate::folding::transcript::schedule::{StackTrace, T, replay_proof};
use super::{LaneAccInstance, LaneAccumulator, LaneBundle, LaneGenerators, LaneKey};
use crate::folding::transcript::bundle::Reject;
use crate::circuit::ccs::{CcsSummary, combine, public_term};
use crate::folding::claims::range::range_poly;
use crate::folding::transcript::rounds::StatementInput;
use crate::circuit::ccs::shape::StepShape;
use crate::support::sumcheck::{eq_at, eq_val, replay};

/// `laneFsVerify`: check one step's proof on the lane cube against the verifier's accumulator and
/// the step's input state, and return the folded accumulator at `index + 1`. `input_state` is the
/// previous bundle's output state, or the run's start; the statement's state is `input_state` then
/// the bundle's output state.
///
/// It never checks the commitment or F against a witness: `lane_fs/`'s `F_changed` and
/// `Y_coefficient_changed` are accepted with another output, which fails its equation at the next
/// step or the final check.
pub fn verify_lane(key: &LaneKey, acc: &LaneAccumulator, input_state: &[Fq], bundle: &LaneBundle) -> Result<LaneAccumulator, Reject> {
    verify_traced(key, acc, input_state, bundle).map(|(next, _)| next)
}

/// `verify_lane`, also returning the transcript.
pub(crate) fn verify_traced(key: &LaneKey, acc: &LaneAccumulator, input_state: &[Fq], bundle: &LaneBundle) -> Result<(LaneAccumulator, StackTrace), Reject> {
    if acc.index >= key.shape().max_folds() {
        return Err(Reject::IndexAtCap);
    }
    check_and_fold(key, acc, input_state, bundle)
}

/// Everything `laneFsCheck` checks after the fold index, then `laneOut`.
pub(crate) fn check_and_fold(key: &LaneKey, acc: &LaneAccumulator, input_state: &[Fq], bundle: &LaneBundle) -> Result<(LaneAccumulator, StackTrace), Reject> {
    let (state, tr) = transcript(key, acc, input_state, bundle)?;
    let lin = linear(&acc.instance);
    if !checks(key.summary(), key.shape(), &lin, &state, &tr).all() {
        return Err(Reject::FinalCheck);
    }
    let out = output(&acc.instance, &lin, bundle.fresh().elements(), &tr);
    let next = LaneAccumulator::new(key, acc.index + 1, out).expect("laneOut keeps the shape's sizes");
    Ok((next, tr))
}

/// The API's checks, the proof's decoding and the transcript under `Check` (`laneChallenges`): the
/// statement's public state `(s_in, s_out)` and every challenge and message.
pub(crate) fn transcript(key: &LaneKey, acc: &LaneAccumulator, input_state: &[Fq], bundle: &LaneBundle) -> Result<(Vec<Fq>, StackTrace), Reject> {
    if !acc.instance.fits(key.shape()) {
        return Err(Reject::AccumulatorShape);
    }
    check_sizes(key.shape(), bundle.fresh().elements(), input_state, bundle.output_state())?;
    if acc.tag != key.tags().acc() || bundle.1 != key.protocol() {
        return Err(Reject::ForeignAccumulator);
    }
    let state = [input_state, bundle.output_state()].concat();
    let pp = key.pp();
    let stmt = StatementInput { pp: pp.words(), index: acc.index, acc_digest: &acc.digest, fresh: bundle.fresh().elements(), state: &state };
    let tr = replay_proof(key.shape(), key.tags(), &stmt, bundle.proof())?;
    Ok((state, tr))
}

/// The commitment's and both states' sizes, checked before decoding after the accumulator's, and
/// before its tag.
fn check_sizes(shape: &StepShape, fresh: &[Rq], input_state: &[Fq], output_state: &[Fq]) -> Result<(), Reject> {
    if fresh.len() != shape.kappa() {
        return Err(Reject::CommitmentShape);
    }
    if input_state.len() != shape.state_width() || output_state.len() != shape.state_width() {
        return Err(Reject::StateShape);
    }
    Ok(())
}

/// `laneHolds`' three checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Checks {
    /// The final check on the values ([`final_check`]).
    pub(crate) final_check: bool,
    /// `ct(Ŷ_1) = Σ_k eq(λ⃗, bits(k)) v_{1,k}`.
    pub(crate) fresh_claim: bool,
    /// `ct(Ŷ_0) = Σ_k eq(λ⃗, bits(k)) v_{0,k}`.
    pub(crate) acc_claim: bool,
}

impl Checks {
    pub(crate) fn all(&self) -> bool {
        self.final_check && self.fresh_claim && self.acc_claim
    }
}

/// `laneHolds` (DR-030, on DR-027's `stackHolds`), each check on its own: the final check on the
/// values against the input accumulator's equation `lin`, under the application's terms and public
/// cells, and the check of `λ⃗` on both instances.
pub(crate) fn checks(summary: &CcsSummary, shape: &StepShape, lin: &Linear, state: &[Fq], tr: &StackTrace) -> Checks {
    Checks {
        final_check: final_check(summary, shape, &lin.c0, state, tr),
        fresh_claim: claim_check(&tr.lambda, tr.fresh_claim(), tr.fresh_values()),
        acc_claim: claim_check(&tr.lambda, tr.acc_claim(), tr.acc_values()),
    }
}

/// The running claim, from `γ² v_acc` with `v_acc = ct(ê(β_lo) · c_0)`, ends at `laneFinalVC`:
/// `eq(α, ρ) · (NC(v_{1,0}) + γ · Σ_j c_j Π_{l∈S_j} (v_{1,l+1} + P_l(ρ))) + γ² · v_{0,s+1}`,
/// matrix `l` reading value `l + 1` and `P_l` DR-014's public term at the whole point `ρ`, the
/// rows being the lanes.
fn final_check(summary: &CcsSummary, shape: &StepShape, c0: &Rq, state: &[Fq], tr: &StackTrace) -> bool {
    let (v1, v0) = (tr.fresh_values(), tr.acc_values());
    let d: Vec<E> = v1[1..].iter().zip(summary.public_cells()).map(|(&v, cells)| v + public_term(cells, &tr.rho, state)).collect();
    let gamma2 = tr.gamma * tr.gamma;
    let value = eq_val(&tr.alpha, &tr.rho) * (range_poly(v1[0], shape.b()) + tr.gamma * combine(summary.terms(), &d)) + gamma2 * v0[v0.len() - 1];
    replay(&tr.rounds, &tr.rho, gamma2 * v_acc(c0, &tr.beta_lo)) == value
}

/// The check of `λ⃗` on one instance: `ct(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k`, with
/// `ct(Ŷ) = ct(Ŷ_0) + ct(Ŷ_1) u`.
fn claim_check(lambda: &[E], y: &[Rq], v: &[E]) -> bool {
    let sum = v.iter().enumerate().fold(E::ZERO, |sum, (k, &vk)| sum + eq_at(lambda, k) * vk);
    E { re: y[0].coeff(0), im: y[1].coeff(0) } == sum
}

/// The folded parts of an output accumulator.
struct Folded {
    cm: Vec<Rq>,
    y: Vec<Rq>,
    beta: Vec<Rq>,
    e: Rq,
    u: Rq,
}

/// DR-001's fold at `d = 1` and `t = 1` on `(cm, Ŷ_0, σ, 0, u)` and `(fresh, Ŷ_1, 1)` at the
/// transcript's challenges: `(cm + c·fresh, Ŷ_0 + c·Ŷ_1, σ + α_F δ, α_F F_1, u + c)`.
fn fold(cm: &[Rq], u: &Rq, fresh: &[Rq], tr: &StackTrace) -> Folded {
    let c = *tr.c.ring();
    let mut cm = cm.to_vec();
    for (o, x) in cm.iter_mut().zip(fresh) {
        o.mul_acc(&c, x);
    }
    let mut y = tr.acc_claim().to_vec();
    for (o, x) in y.iter_mut().zip(tr.fresh_claim()) {
        o.mul_acc(&c, x);
    }
    let (alpha_f, mut sigma, mut delta) = (*tr.alpha_f.ring(), *tr.sigma.ring(), *tr.delta.ring());
    let beta = (0..T)
        .map(|_| {
            let out = sigma + alpha_f * delta;
            (sigma, delta) = (sigma * sigma, delta * delta);
            out
        })
        .collect();
    let (mut e, mut pow) = (Rq::ZERO, alpha_f);
    for fi in &tr.f {
        e.mul_acc(fi, &pow);
        pow = pow * alpha_f;
    }
    Folded { cm, y, beta, e, u: *u + c }
}

/// `laneOut`: DR-001's fold at `d = 1` and `t = 1` ([`fold`]), the carried point `ρ` whole,
/// and the generators `λ⃗`, `μ_0' = laneWt0C` and `K' = laneWtKC` of the input's equation at
/// `(β_lo, ρ)`.
fn output(acc: &LaneAccInstance, lin: &Linear, fresh: &[Rq], tr: &StackTrace) -> LaneAccInstance {
    let Folded { cm, y, beta, e, u } = fold(&acc.cm, &acc.u, fresh, tr);
    let mu0 = weight0(&lin.weights, &acc.r, &tr.beta_lo, &tr.rho);
    let k = weights_k(&lin.weights, &acc.r, &tr.beta_lo, &tr.rho);
    let generators = LaneGenerators { lam: tr.lambda.clone(), mu0, k };
    LaneAccInstance { cm, r: tr.rho.clone(), generators, y, beta, e, u }
}
