//! # DR-030's honest prover on the lane cube and its run (`laneFsProof`, `laneFsProve`,
//! `laneHonestClaimsC`, `laneHonestStep`; DR-030, section 3)
//!
//! [`prove_on`] is DR-027's prover body (`stackFsProof`) on the lane cube: it walks the schedule
//! under `Hash` at the lane shape, every round of `kh` elements of E, calling the kernels opened on
//! the lane job (`Backend::open_lane_step`) between phases: DR-015's sum-check on the input
//! accumulator's linear equation, then the claims of the fresh input and of the accumulator at the
//! whole point `ρ`, tabulated once by the backend and kept secret. From them it computes, with
//! secret arithmetic, DR-030's readings at the output's generators `(ρ_lo, μ_0', K')`, which it
//! computes from the input's equation as the verifier does (`laneWt0C`, `laneWtKC`) and sends
//! before `λ⃗`, and their stacks under `G(ρ_lo, μ_0', K', λ⃗)`, which it sends after. Those are the
//! step's two crossings, both `Reason::Claims`, and the fresh commitment and the public state are
//! `crate::support::prover`'s. The fold's `F` is a parameter: the honest prover's is zero (`laneHonestC`),
//! and `tests::lane` passes the one each `lane_fs/` case sends. Product code has no test variant.
//!
//! [`prove_lane`] is `laneHonestStep`: the assignment padded to the CCS's columns, the fresh
//! witness `encodeLaneC z` made by the backend from it and the layout, its commitment, the proof,
//! the verifier's output and the next witness `w₀ + c·w₁`. It is deterministic (v1 draws no
//! randomness), so a retry gives identical bytes, and transactional: the state advances only after
//! the finished proof has passed [`verify_lane`](super::verify_lane), and on any error it is
//! unchanged.
//!
//! **The carried claims.** The sum-check's coefficient rounds read the accumulator's witness claim
//! at its point, and its claims are linear in the slack and the witness, so the run carries them:
//! the next accumulator is `(u₀ + c, w₀ + c·w₁)` at `ρ`, whose claims are `x₀ + c·x₁` of the step's
//! claims at `ρ`. The starting state's are zero, and a resumed state's are computed from its
//! witness by the final check's kernels.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use pgl_arith::{E, Fq, LOG_SLOTS, Rq, codec};
use pgl_hash::Hash;

use crate::folding::claims::reads::{Linear, Readings, linear, stack, v_acc, weight0, weights_k};
use crate::folding::transcript::schedule::{self, T};
use crate::folding::verify::verify_traced;
use super::{LaneAccInstance, LaneAccumulator, LaneBundle, LaneKey, LaneSetup};
use crate::support::backend::{self, Assignment, Backend, BackendError, Reason, ResidentWitness, SecretVec, StepKernels, Witness};
#[cfg(feature = "compress")]
use crate::folding::transcript::bundle::Commitment;
use crate::support::prover::{ProveError, commitment, export_witness, into_rings, padded};
use crate::folding::transcript::rounds::StatementInput;
use crate::support::sumcheck::ProverRounds;

/// `laneFsProof` for a given statement, its input accumulator `acc` with its equation `lin`, and
/// the fold's `f`: the proof as the `Hash` role's tape (canonical words), and the claims at `ρ`,
/// the fresh input's then the accumulator's, still secret. The statement is taken as given; its
/// `fresh` need not be `A·w₁`, and nothing here commits. Deterministic.
pub(crate) fn prove_on<'a>(key: &LaneKey, stmt: &StatementInput<'_>, acc: &LaneAccInstance, lin: &Linear, kernels: &mut (dyn StepKernels<'a> + 'a), f: Vec<Rq>) -> Result<(Vec<Fq>, SecretVec<Rq>), ProveError> {
    let shape = key.shape();
    let mut role = Hash::new(key.tags().step());

    let ((alpha, beta_lo, gamma), ph) = schedule::start(&mut role, shape, stmt);
    let (rho, ph) = {
        let mut rounds = ProverRounds::new(kernels.sumcheck(&alpha, &beta_lo, gamma), gamma * gamma * v_acc(&lin.c0, &beta_lo));
        ph.rounds(|_, prev| rounds.round(prev, shape.kh()))?
    };
    // The true claims at ρ, the fresh input's then the accumulator's, `2(s + 1)` ring elements
    // each: tabulated once, never sent.
    let claims = kernels.claims(&rho);
    let n = shape.claim_rows();
    if claims.len() != 2 * n {
        return Err(ProveError::Backend(BackendError::WrongLength { what: "claims" }));
    }
    let (x1, x0) = claims.split_at(n);
    let (mu0, k) = (weight0(&lin.weights, acc.r(), &beta_lo, &rho), weights_k(&lin.weights, acc.r(), &beta_lo, &rho));
    let readings = Readings::new(&rho[..LOG_SLOTS], mu0, &k);
    let values: SecretVec<E> = readings.read_secret(x1).iter().chain(readings.read_secret(x0).iter()).copied().collect();
    let (lambda, ph) = ph.values(values.declassify(Reason::Claims));
    let g = readings.multipliers(&lambda);
    let stacked: SecretVec<Rq> = stack(&g, x1).into_iter().chain(stack(&g, x0)).collect();
    let stacked = stacked.declassify(Reason::Claims);
    let trace = if let Some(bn) = shape.bounded_nonce_profile() {
        let ph = ph.claims_with_nonces(stacked, |seed| {
            let (nonce, _, ch) = pgl_hash::bounded_nonce::search(bn, seed).ok_or(ProveError::NonceSearch)?;
            Ok::<_, ProveError>((Fq::reduce(nonce), ch))
        })?;
        ph.fold_f_with_nonces(f, |seed| {
            let (nonce, _, ch) = pgl_hash::bounded_nonce::search(bn, seed).ok_or(ProveError::NonceSearch)?;
            Ok::<_, ProveError>((Fq::reduce(nonce), ch))
        })?
    } else {
        ph.claims(stacked).fold_f(f)
    };

    let mut tape = role.finish().map_err(|_| ProveError::Backend(BackendError::WrongLength { what: "a proof part" }))?;
    if shape.bounded_nonce_profile().is_some() {
        tape.extend_from_slice(&trace.challenge_nonces);
    }
    Ok((tape, claims))
}

/// The prover's state between steps on the lane cube (`LaneRunState`): the accumulator in
/// generator form, with its fold index, its secret witness, resident in the backend that made it,
/// and the secret claims of the witness at the accumulator's whole carried point `r` (`laneValC`).
pub struct LaneRunState {
    acc: LaneAccumulator,
    w: Box<dyn ResidentWitness>,
    /// `X_i(u, w)` at `r` on the private matrices, `2(s + 1)` ring elements, claim `l` at `2l + a`.
    claims: SecretVec<Rq>,
}

impl LaneRunState {
    /// `laneInitState`: `laneInitAcc` with witness 0 at fold index 0, resident in `backend`. Its
    /// claims are 0, since its slack and witness are.
    pub fn initial(setup: &LaneSetup, backend: &dyn Backend) -> Result<LaneRunState, ProveError> {
        let key = setup.verifier_key();
        let shape = key.shape();
        Ok(LaneRunState { acc: LaneAccumulator::initial(key), w: backend.zero_witness(shape.m())?, claims: SecretVec::zeros(shape.claim_rows()) })
    }

    /// A state from an accumulator and its witness, uploaded to `backend`. The claims at its point
    /// are the final check's (`DecideKernels::claims`), read from the witness once.
    pub fn resume(setup: &LaneSetup, backend: &dyn Backend, acc: LaneAccumulator, w: Witness) -> Result<LaneRunState, ProveError> {
        let key = setup.verifier_key();
        if w.len() != key.shape().m() || !acc.belongs_to(key) {
            return Err(ProveError::ForeignState);
        }
        let w = backend::upload(backend, w)?;
        let inst = acc.instance();
        let claims = backend::with_dit(|| backend::open_lane_decide(backend, setup, inst.r(), inst.u(), &*w).map(|mut k| k.claims()))?;
        if claims.len() != key.shape().claim_rows() {
            return Err(ProveError::Backend(BackendError::WrongLength { what: "claim rows" }));
        }
        Ok(LaneRunState { acc, w, claims })
    }

    pub fn accumulator(&self) -> &LaneAccumulator {
        &self.acc
    }

    pub(crate) fn witness(&self) -> &(dyn ResidentWitness + 'static) {
        &*self.w
    }

    /// The witness's claims at the accumulator's point, `X_i(u, w)`, still secret.
    #[cfg(feature = "compress")]
    pub(crate) fn claims(&self) -> &SecretVec<Rq> {
        &self.claims
    }

    #[cfg(feature = "compress")]
    pub(crate) fn into_parts(self) -> (LaneAccumulator, Box<dyn ResidentWitness>, SecretVec<Rq>) {
        (self.acc, self.w, self.claims)
    }

    /// The witness as bytes (`encodeVec`), for storage (`support::prover::export_witness`). This is the
    /// prover's secret in plain bytes; store it as such (`Witness::from_bytes` reads it back).
    pub fn export_witness(&self) -> Result<Vec<u8>, ProveError> {
        export_witness(&*self.w)
    }

    /// The witness, moved out of the backend for the lane IVC's final proof
    /// (`support::prover::into_rings`).
    pub(crate) fn into_rings(self) -> Result<Vec<Rq>, ProveError> {
        into_rings(self.w)
    }
}

impl fmt::Debug for LaneRunState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LaneRunState").field("acc", &self.acc).field("w", &format_args!("resident({})", self.w.len())).finish()
    }
}

/// One honest step on the lane cube on the assignment `z`, which is consumed (and wiped): the
/// bundle to send, with the output state `z` holds at columns `w+1..=2w`. The backend makes the
/// fresh witness `encodeLaneC z` on the setup's layout, and an assignment with a column that does
/// not fit its span fails the first round's sum (`ProveError::RoundSum`). The state advances to
/// the verifier's output, the witness `w₀ + c·w₁` and the claims `x₀ + c·x₁` only after the
/// finished proof has passed [`verify_lane`](super::verify_lane); on any error it is unchanged.
/// `F = 0`.
pub fn prove_lane(setup: &LaneSetup, backend: &dyn Backend, state: &mut LaneRunState, z: Assignment) -> Result<LaneBundle, ProveError> {
    backend::with_dit(|| prove_step(setup, backend, state, z))
}

fn prove_step(setup: &LaneSetup, backend: &dyn Backend, state: &mut LaneRunState, z: Assignment) -> Result<LaneBundle, ProveError> {
    let key = setup.verifier_key();
    let shape = key.shape();
    if state.acc.index() >= shape.max_folds() {
        return Err(ProveError::AccumulatorFull);
    }
    let (z, public) = padded(setup.assignment_len(), shape, z)?;
    let LaneRunState { acc, w, claims } = state;
    let (inst, lin) = (acc.instance(), linear(acc.instance()));
    let mut kernels = backend::open_lane_step(backend, setup, inst, &lin.weights, claims, &mut **w, &z)?;

    let fresh = commitment(key, kernels.commit())?;
    let pp = key.pp();
    let stmt = StatementInput { pp: pp.words(), index: acc.index(), acc_digest: acc.digest(), fresh: fresh.elements(), state: &public };
    let (tape, at_rho) = prove_on(key, &stmt, inst, &lin, &mut *kernels, vec![Rq::ZERO; T])?;

    let (input_state, output_state) = public.split_at(shape.state_width());
    let bundle = LaneBundle::for_protocol(key.protocol(), output_state.to_vec(), fresh, codec::encode_words(&tape));
    let (next, trace) = verify_traced(key, acc, input_state, &bundle).map_err(ProveError::SelfCheck)?;
    // The next accumulator's claims at its point `ρ`, `x₀ + c·x₁`.
    let (x1, x0) = at_rho.split_at(shape.claim_rows());
    let carried: SecretVec<Rq> = x0.iter().zip(x1).map(|(a, b)| *a + *trace.c.ring() * *b).collect();
    kernels.next_witness(&trace.c)?;
    *acc = next;
    *claims = carried;
    Ok(bundle)
}

/// The step's kernels on the assignment `z`, padded, from the starting state `u_⊥`, whose witness
/// and claims are zero: the fresh instance's alone, for `f`.
#[cfg(feature = "compress")]
#[allow(clippy::too_many_arguments)]
fn on_fresh<R>(
    setup: &LaneSetup,
    backend: &dyn Backend,
    z: &Assignment,
    projected: bool,
    encoding: Option<(&Witness, backend::Secret<Fq>)>,
    signed: &[i8],
    prepared_rows: Option<Vec<super::MatrixRows>>,
    f: impl FnOnce(Box<dyn StepKernels<'_> + '_>) -> Result<R, ProveError>,
) -> Result<R, ProveError> {
    let mut zero = LaneRunState::initial(setup, backend)?;
    let LaneRunState { acc, w, claims } = &mut zero;
    let lin = linear(acc.instance());
    let mut job = backend::lane_job(setup, acc.instance(), &lin.weights, claims, &mut **w, z)?;
    job.encoding = encoding;
    job.prepared_rows = prepared_rows;
    job.projected = projected;
    job.signed = signed;
    f(backend.open_lane_step(job)?)
}

/// A run's last fresh instance `u_n`, which its compressed final proof does not fold
/// (`Implementation/Folding/Lane/Computation/Fresh.lean`; DR-033, item 6): the assignment, padded, and its public state. The
/// step's kernels open on it from `u_⊥`, whose witness and claims are zero, so the merged
/// sum-check's accumulator term is zero and so is its claimed sum `γ² v_acc`: `Q` is
/// `eq(X, α) (NC(w̃₁) + γ F)`, the fresh sum-check of `freshGame`, and the claims at its end point
/// are the fresh input's, `X_l(1, w₁)`. The CPU reuses the encoding committed into `W` and its original span-fit count.
#[cfg(feature = "compress")]
pub(crate) struct LaneFresh<'s> {
    setup: &'s LaneSetup,
    backend: &'s dyn Backend,
    z: Assignment,
    projected: bool,
    pub(crate) deferred: bool,
    public: Vec<Fq>,
    witness: Witness,
    outside: Option<backend::Secret<Fq>>,
}

#[cfg(feature = "compress")]
impl<'s> LaneFresh<'s> {
    /// The last fresh instance of the assignment `z`, with its commitment `A·w₁` and its witness
    /// `w₁`, still secret, which the kernels give up.
    pub(crate) fn new(setup: &'s LaneSetup, backend: &'s dyn Backend, z: Assignment) -> Result<(LaneFresh<'s>, Commitment), ProveError> {
        Self::prepare(setup, backend, z, |kernels| commitment(setup.verifier_key(), kernels.commit()))
    }

    pub(crate) fn prepare<C>(
        setup: &'s LaneSetup,
        backend: &'s dyn Backend,
        z: Assignment,
        finish: impl FnOnce(&mut dyn StepKernels<'_>) -> Result<C, ProveError>,
    ) -> Result<(Self, C), ProveError> {
        backend::with_dit(|| {
            let key = setup.verifier_key();
            let (mut z, public) = padded(setup.assignment_len(), key.shape(), z)?;
            let (fresh, (witness, outside)) = on_fresh(setup, backend, &z, false, None, &[], None, |mut kernels| Ok((finish(&mut *kernels)?, kernels.fresh_encoding())))?;
            let projected = if std::env::var_os("PGL_BORROW_PROJECTION").is_some() && outside.is_some() && backend.reference_cpu().is_some()
                && let Some((head, spans)) = setup.layout().spans()
                && head > 1 && z.len() > 1 && setup.layout().width(1) > 0 {
                z[0] = backend::Secret::new(Fq::ONE);
                let end = (head.saturating_add(spans.len())).max(1 + 2 * key.shape().state_width()).min(setup.assignment_len());
                z[end..setup.assignment_len()].fill(backend::Secret::new(Fq::ZERO));
                true
            } else {false};
            Ok((LaneFresh { setup, backend, z, projected, deferred:false, public, witness, outside }, fresh))
        })
    }

    pub(crate) fn witness(&self) -> &Witness {
        &self.witness
    }

    #[cfg(test)]
    pub(crate) fn into_assignment(mut self) -> Assignment {
        core::mem::replace(&mut self.z, SecretVec::zeros(0))
    }

    /// The public state `x = (s_in, s_out)`.
    pub(crate) fn public(&self) -> &[Fq] {
        &self.public
    }

    pub(crate) fn prepare_signed(setup: &'s LaneSetup, backend: &'s dyn Backend, z: Assignment, out: &mut [i8]) -> Result<(Self, usize), ProveError> {
        backend::with_dit(|| {
            let key = setup.verifier_key();
            let (mut z, public) = padded(setup.assignment_len(), key.shape(), z)?;
            let n = setup.live_elements();
            let (Some(offsets), Some(cpu)) = (setup.layout().packed_offsets(), backend.reference_cpu()) else { return Err(ProveError::ForeignState) };
            let dest = out.get_mut(..n * pgl_arith::D).ok_or(ProveError::ForeignState)?;
            let outside = crate::folding::claims::prover::encode_signed(offsets, setup.layout().radix(), &z, dest, cpu.threads());
            let projected = if let Some((head, spans)) = setup.layout().spans()
                && head > 1
                && z.len() > 1
                && setup.layout().width(1) > 0
            {
                z[0] = backend::Secret::new(Fq::ONE);
                let end = (head.saturating_add(spans.len())).max(1 + 2 * key.shape().state_width()).min(setup.assignment_len());
                z[end..setup.assignment_len()].fill(backend::Secret::new(Fq::ZERO));
                true
            } else {
                false
            };
            Ok((Self { setup, backend, z, public, projected, deferred: true, witness: Default::default(), outside: Some(outside) }, n))
        })
    }

    pub(crate) fn move_signed_digits(&mut self, out: &mut [i8]) -> Result<usize, crate::compress::CompressError> {
        use rayon::prelude::*;
        let n = self.witness.len();
        if n > out.len() / pgl_arith::D {
            return Err(crate::compress::CompressError::Statement("witness shape"));
        }
        out[..n * pgl_arith::D].par_chunks_exact_mut(pgl_arith::D).zip(self.witness.par_iter()).for_each(|(dst, ring)| {
            for (to, coef) in dst.iter_mut().zip(ring.declassify(Reason::Export).coeffs()) {
                *to = coef.centre() as i8;
            }
        });
        self.release_encoding();
        Ok(n)
    }

    pub(crate) fn release_encoding(&mut self) {
        if std::env::var_os("PGL_PAR_ROW_WIPE").is_some() {
            self.witness.wipe_parallel();
        }
        drop(core::mem::take(&mut self.witness));
        self.deferred = true;
    }

    pub(crate) fn restore_encoding(&mut self, digits: &[i8]) {
        self.witness = Self::expand_digits(digits);
        self.deferred = false;
    }
    pub(crate) fn expand_digits(digits: &[i8]) -> Witness {
        use rayon::prelude::*;
        let entries = digits
            .par_chunks_exact(pgl_arith::D)
            .map(|ring| backend::Secret::new(Rq::from_coeffs(core::array::from_fn(|j| Fq::from_i64(i64::from(ring[j]))))))
            .collect();
        backend::SecretVec::from_secrets(entries)
    }

    pub(crate) fn fresh_workers(&self) -> Option<[usize; 2]> {
        self.outside.and(self.backend.reference_cpu().map(backend::Cpu::fresh_workers))
    }

    pub(crate) fn prepare_rows(&self, threads: usize) -> Option<Vec<super::MatrixRows>> {
        if !self.projected || self.backend.reference_cpu().is_none() {
            return None;
        }
        let setup = self.setup;
        Some(backend::with_dit(|| {
            crate::folding::sumcheck::tables::rows_by_element(
                setup.private_matrices(),
                setup.verifier_key().summary().public_cells(),
                setup.rows(),
                &self.z,
                setup.used_rows().div_ceil(pgl_arith::D),
                threads,
            )
        }))
    }

    pub(crate) fn fresh_rounds(
        &self,
        signed: &[i8],
        workers: usize,
        prepared_rows: Option<Vec<super::MatrixRows>>,
        alpha: &[E],
        gamma: E,
        round: &mut dyn FnMut(&[E]) -> E,
    ) -> Result<Vec<E>, ProveError> {
        let shape = self.setup.verifier_key().shape();
        crate::support::par::with_fresh_pool(|| {
            backend::with_dit(|| {
                let encoding = self.outside.map(|count| (&self.witness, count));
                let limit = self.backend.reference_cpu().map(|cpu| cpu.limited_threads(workers));
                let backend = limit.as_ref().map_or(self.backend, |cpu| cpu as &dyn Backend);
                on_fresh(self.setup, backend, &self.z, self.projected, encoding, signed, prepared_rows, |mut kernels| {
                    let profile = std::env::var_os("PGL_ROUND_TIMINGS").is_some();
                    let mut start = std::time::Instant::now();
                    let mut times = Vec::new();
                    let mut rounds = ProverRounds::new(kernels.sumcheck(alpha, &[E::ZERO; LOG_SLOTS], gamma), E::ZERO);
                    let mut point = Vec::with_capacity(shape.ell());
                    if profile {
                        times.push(start.elapsed().as_micros());
                        start = std::time::Instant::now();
                    }
                    for _ in 0..shape.ell() {
                        let coefficients = rounds.coefficients(point.last().copied(), shape.kh())?;
                        point.push(round(&coefficients));
                        if profile {
                            times.push(start.elapsed().as_micros());
                            start = std::time::Instant::now();
                        }
                    }
                    if profile {
                        std::eprintln!("FRESH_ROUNDS workers={workers} us={times:?}");
                    }
                    Ok(point)
                })
            })
        })
    }

    pub(crate) fn fresh_claims(self, signed: &[i8], workers: usize, point: Vec<E>, budget: usize) -> Result<FreshCheck<'s>, ProveError> {
        crate::support::par::with_fresh_pool(|| {
            backend::with_dit(|| {
                if let Some(cpu) = self.backend.reference_cpu() {
                    drop(self.z);
                    let (claims, columns) = cpu.fresh_claim_values(self.setup, &self.witness, signed, &point, budget, workers);
                    if claims.len() != self.setup.verifier_key().shape().claim_rows() {
                        return Err(ProveError::Backend(BackendError::WrongLength { what: "claims" }));
                    }
                    return Ok(FreshCheck { point, claims, columns });
                }
                let encoding = self.outside.map(|count| (&self.witness, count));
                on_fresh(self.setup, self.backend, &self.z, self.projected, encoding, &[], None, |mut kernels| {
                    let (mut claims, columns) = kernels.claims_retaining_column_weights(&point, self.setup, budget);
                    let count = self.setup.verifier_key().shape().claim_rows();
                    if claims.len() != 2 * count {
                        return Err(ProveError::Backend(BackendError::WrongLength { what: "claims" }));
                    }
                    claims.truncate(count);
                    Ok(FreshCheck { point, claims, columns })
                })
            })
        })
    }

    /// The fresh sum-check at `(α, γ)` from the claimed sum 0, every round of degree `kh` as its
    /// `kh + 1` coefficients to `round`, which returns its challenge: the end point `ρ` and the
    /// fresh input's claims there, `2(s + 1)` ring elements, still secret. If `z` breaks a row or
    /// has a column that does not fit its span, round 0's sum fails (`ProveError::RoundSum`).
    pub(crate) fn sumcheck(
        &self,
        alpha: &[E],
        gamma: E,
        column_budget: usize,
        round: &mut dyn FnMut(&[E]) -> E,
    ) -> Result<FreshCheck<'s>, ProveError> {
        let shape = self.setup.verifier_key().shape();
        crate::support::par::with_fresh_pool(|| {
            backend::with_dit(|| {
            let encoding = self.outside.map(|count| (&self.witness, count));
                on_fresh(self.setup, self.backend, &self.z, self.projected, encoding, &[], None, |mut kernels| {
                    let profile = std::env::var_os("PGL_FRESH_PROFILE").is_some();
                    let clock = std::time::Instant::now();
                    let mut measurements = Vec::new();
                    let mut rho = Vec::with_capacity(shape.ell());
                    {
                        let mut rounds = ProverRounds::new(kernels.sumcheck(alpha, &[E::ZERO; LOG_SLOTS], gamma), E::ZERO);
                        if profile {
                            measurements.push(clock.elapsed().as_micros());
                        }
                        for _ in 0..shape.ell() {
                            let coefficients = rounds.coefficients(rho.last().copied(), shape.kh())?;
                            rho.push(round(&coefficients));
                            if profile {
                                measurements.push(clock.elapsed().as_micros());
                            }
                        }
                    }
                    if profile {
                        measurements.push(clock.elapsed().as_micros());
                    }
                let (mut claims, columns) = kernels.claims_retaining_column_weights(&rho, self.setup, column_budget);
                    if profile {
                        measurements.push(clock.elapsed().as_micros());
                        for n in (1..measurements.len()).rev() {
                            measurements[n] -= measurements[n - 1];
                        }
                        std::eprintln!("fresh-measure setup, rounds, release, claims (us) {measurements:?}");
                    }
                if claims.len() != 2 * shape.claim_rows() {
                    return Err(ProveError::Backend(BackendError::WrongLength { what: "claims" }));
                }
                claims.truncate(shape.claim_rows());
                Ok(FreshCheck { point: rho, claims, columns })
                })
            })
        })
    }
}

#[cfg(feature = "compress")]
pub(crate) struct FreshCheck<'s> {
    pub(crate) point: Vec<E>,
    pub(crate) claims: SecretVec<Rq>,
    pub(crate) columns: Option<super::SparseColumnWeights<'s>>,
}

/// `laneDecide` on the backend that holds the run's witness: the opening, the equation over the
/// two stacked rows at the carried point, with the claims there the backend's, and the norm,
/// combined without short-circuit, so only the verdict is declassified. The bound after `k` honest
/// folds is `shape.norm_bound(k)`, `128 k`.
pub fn decide_lane(setup: &LaneSetup, backend: &dyn Backend, state: &LaneRunState, bound: u64) -> Result<bool, BackendError> {
    backend::with_dit(|| {
        let acc = state.accumulator().instance();
        let mut k = backend::open_lane_decide(backend, setup, acc.r(), acc.u(), state.witness())?;
        let opening = k.opening().ct_eq(acc.cm());
        let claims = k.claims();
        if claims.len() != setup.verifier_key().shape().claim_rows() {
            return Err(BackendError::WrongLength { what: "claim rows" });
        }
        let equation = super::decide::equation(acc, &claims).ct_eq(acc.e());
        let norm = k.norm_within(bound);
        Ok((opening & equation & norm).verdict())
    })
}
