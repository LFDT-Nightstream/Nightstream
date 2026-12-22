//! # DR-028's compression of the final proof on the lane cube, with DR-033's claims
//! (`Implementation/Folding/Lane/Computation/Compress.lean`, `Implementation/Folding/Lane/Computation/Fresh.lean`, `Implementation/Folding/Lane/Computation/CompressError.lean`;
//! `Implementation/IVC/Verifier/Final.lean`'s `CompressSetup.game`; the model of `Proofs/Compression/Verifier/`)
//!
//! `n` runs of the IVC on the lane cube (`crate::lifecycle`) share one argument. A run's compressed
//! final proof has no last fold: the argument proves its `U_n` and its last fresh instance `u_n`
//! separately, as SuperNeo's compression proves its slots and its fresh instance
//! (`crates/nightstream/src/lifecycle/bounded_depth/compression.rs` at `2e4818e`). Each run has two
//! claims (`Implementation/Folding/Lane/Computation/Compress.lean`'s `params`), one after one step:
//!
//! * its running claim, `U_n`'s final check `laneDecide` at the bound `128 (n − 1)` of its `n − 1`
//!   folds, with its table, the claim at `U_n`'s whole point `r = r_lo ‖ r_hi` that the verifier
//!   checks against `U_n` (`ClaimCheck`, with the witness multiplier's scalar `laneScale`). After
//!   one step `U_1` is `u_⊥`, whose witness is zero, and there is no running claim;
//! * its fresh claim, `u_n`'s witness at the end point `ρ` of its fresh sum-check, without a table.
//!   After the prover commits `W`, the verifier runs the lane cube's merged sum-check on `u_n` alone,
//!   Π_CCS with the norm check `NC` on its digits and no accumulator's term (`Implementation/Folding/Lane/Computation/Fresh.lean`),
//!   and checks its final value against the fresh claim's named values (`FreshCheck`). `W` is fixed
//!   before the fresh sum-check draws, so `NC` bounds the fresh witness, and the claim needs no
//!   table.
//!
//! With ideal openings each run's verifier in the clear accepts its witnesses (`CompressSetup.Clear`)
//! except with the error of `error_params`, each draw's density at most `2^−120` for up to 64 runs,
//! 128 claims (`v1_error_128`, [`MAX_RUNS`]), 121.45 bits for one run of one step
//! ([`layout::error_bits`]), and a fresh sum-check's draws at most `33 / q²`
//! ([`layout::fresh_bits`]). Lean's `V1LaneFinalKnowledge` takes the same 64 runs. Direct
//! assignments for one-step runs must fit a pinned row after packing. The general layout
//! holds 32 fresh claims alone or 31 claims including up to eight running claims. Each run
//! has one fresh claim, and a run of two or more steps also has a running claim.
//!
//! ```text
//! prover: commit W ─► each run's fresh sum-check ─► named values ─► τ ─► commit V ─► challenges ─► sum-check ─► key sum-check ─► Akita opening
//! verifier: the same transcript, each fresh check, each ClaimCheck, the checks of `G(ρ)`, Akita's verifier
//! ```
//!
//! | module | what | from |
//! |---|---|---|
//! | `akita` | the boundary to Akita, its pinned schedules | ported (unit C7a) |
//! | `key` | the committed key, its fold and the key sum-check's weights | ported, with our key |
//! | `layout` | the claims' slices of `W` and `V`, and the error | ported; [`layout::error_bits`] ours |
//! | `lookup`, `ring`, `sumcheck` | the table's lookup, ring equations at `δ`, the two sum-checks | ported |
//! | `weights` | `G` and the claimed sum for our claims, and the verifier's matrix pass | rewritten |
//! | `claim` | the named values, `ClaimCheck`, `FreshCheck`, a run's statement | ours |
//! | `transcript` | the schedule on DR-008's sponge | rewritten |
//! | `prover`, `verifier` | the argument | ported structure |
//!
//! SuperNeo at commit `b4e170d`, `crates/ns-compress/` (Apache-2.0; see `NOTICE`), is the
//! source of every ported file, which names it. It builds only with the `compress` feature. Akita
//! runs on std and rayon's threads, so the wasm verifier (`--no-default-features`) builds none of
//! this.

pub(crate) mod akita;
pub(crate) mod claim;
pub(crate) mod factored;
pub(crate) mod key;
#[cfg(feature = "prover")]
pub(crate) use key::key_words_for_kappa;
#[cfg(all(test, feature = "prover"))]
pub(crate) use key::key_words;

pub(crate) mod layout;
pub(crate) mod lookup;
#[cfg(feature = "prover")]
pub(crate) mod prover;
pub(crate) mod ring;
pub(crate) mod sumcheck;
pub(crate) mod transcript;
pub(crate) mod verifier;
pub(crate) mod weights;

pub use akita::AkitaSetupMode;
pub use key::VerificationKey;
#[cfg(feature = "prover")]
pub use key::ProverKey;

use alloc::string::String;
use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use crate::folding::{LaneAccInstance, LaneAccumulator, LaneSetup};
use crate::lifecycle::LaneIvcKey;
use crate::support::commitment::KeySource;
use crate::support::sumcheck::eq_at;
use crate::support::wire::Kind;
use key::{KAPPA, LANE_VARS, V1_BLOCKS};
use layout::{LOOKUPS, Layout};
use sumcheck::{KeyRound, Round};
use weights::Challenges;

/// The prover's and the verifier's phase timers (DR-030's unit H10). With `PGL_COMPRESS_PHASES`
/// set, each phase prints its seconds and the Unix time at its end to stderr, so that a sampler of
/// the process's memory reads against them. Unset, a phase costs one branch.
pub(crate) struct Phases {
    side: &'static str,
    last: Option<std::time::Instant>,
}

impl Phases {
    pub(crate) fn start(side: &'static str) -> Self {
        Self { side, last: std::env::var_os("PGL_COMPRESS_PHASES").map(|_| std::time::Instant::now()) }
    }

    /// The phase that ends now.
    pub(crate) fn end(&mut self, phase: &str) {
        if let Some(last) = &mut self.last {
            let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64());
            std::eprintln!("compress {} phase {phase}: {:.3} s (measured), ends at {unix:.3}", self.side, last.elapsed().as_secs_f64());
            *last = std::time::Instant::now();
        }
    }
}

/// Why the compression refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressError {
    /// No pinned schedule or key has this size or these polynomials, or the claims do not fit one.
    Layout(&'static str),
    /// The bytes are not a pinned verification key, or the key is not v1's.
    Key(&'static str),
    /// A run is not one the argument takes: its key, its steps, its `U_n`, its fresh instance or its
    /// witnesses.
    Statement(&'static str),
    /// A proof, a commitment, the setup's commitments or an opening fails.
    Rejected(&'static str),
    /// A challenge has no proof: a lookup challenge in a table, or `1 + ω^{2^k} = 0`.
    Challenge,
    /// Akita refused, with its message.
    Akita(String),
    /// Required Metal compression could not run, with the backend’s reason.
    Metal(String),
}

/// One run's public data: its circuit on the lane cube, its steps `n`, its `U_n` after `n − 1`
/// folds, none after one step, where it is `u_⊥`, and its last fresh instance `u_n`: its commitment
/// and its public state, the input state then the output state.
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    setup: &'a LaneSetup,
    seed: &'a [u8; 32],
    steps: u32,
    running: Option<&'a LaneAccInstance>,
    commitment: &'a [Rq],
    state: &'a [Fq],
}

impl<'a> Run<'a> {
    /// The run of `key`'s circuit after `steps` steps: `running` is its `U_n`, whose fold index is
    /// `n − 1`, and `commitment` and `state` its last fresh instance's.
    pub fn new(key: &'a LaneIvcKey, steps: u32, running: &'a LaneAccumulator, commitment: &'a [Rq], state: &'a [Fq]) -> Result<Run<'a>, CompressError> {
        if !running.belongs_to(key.lane_key()) || running.index() + 1 != steps {
            return Err(CompressError::Statement("the accumulator is not the run's U_n"));
        }
        Run::of_setup(key.setup(), steps, running.instance(), commitment, state)
    }

    /// The run of `setup`'s circuit after `steps` steps with this `U_n` and fresh instance. Its key
    /// must be seeded, with κ = 17 rows: the compression's key is a seed's (`key::SEED`). After one
    /// step `U_1` must be `u_⊥`, and the run has no running claim.
    pub(crate) fn of_setup(setup: &'a LaneSetup, steps: u32, running: &'a LaneAccInstance, commitment: &'a [Rq], state: &'a [Fq]) -> Result<Run<'a>, CompressError> {
        let shape = setup.verifier_key().shape();
        let KeySource::Seed(seed) = setup.key().source() else {
            return Err(CompressError::Statement("the run's key is not a seed's"));
        };
        let kappa_key28 = crate::circuit::ccs::shape::Profile::V2_RADIX7_KEY28.kappa as usize;
        if shape.kappa() != KAPPA && shape.kappa() != kappa_key28 {
            return Err(CompressError::Statement("the run's key does not have 17 rows"));
        }
        if steps == 0 || steps > shape.max_folds() {
            return Err(CompressError::Statement("a run takes between 1 and L steps"));
        }
        if !running.fits(shape) {
            return Err(CompressError::Statement("the accumulator does not fit the run's shape"));
        }
        if steps == 1 && *running != LaneAccInstance::zero(shape) {
            return Err(CompressError::Statement("after one step U_1 is the starting accumulator"));
        }
        let valid_commitment = commitment.len() == shape.kappa() || (steps == 1 && setup.is_direct_fresh() && commitment.is_empty());
        if !valid_commitment || state.len() != 2 * shape.state_width() {
            return Err(CompressError::Statement("the fresh instance does not fit the run's shape"));
        }
        Ok(Run { setup, seed, steps, running: (steps >= 2).then_some(running), commitment, state })
    }

    pub(crate) fn setup(&self) -> &'a LaneSetup {
        self.setup
    }

    /// The seed of the run's Ajtai key, which must be the compression key's.
    pub(crate) fn seed(&self) -> &'a [u8; 32] {
        self.seed
    }

    pub(crate) fn steps(&self) -> u32 {
        self.steps
    }

    /// `U_n` after two steps or more.
    pub(crate) fn running(&self) -> Option<&'a LaneAccInstance> {
        self.running
    }

    /// The last fresh instance's commitment.
    pub(crate) fn commitment(&self) -> &'a [Rq] {
        self.commitment
    }

    /// The last fresh instance's public state, the input state then the output state.
    pub(crate) fn state(&self) -> &'a [Fq] {
        self.state
    }

    /// `2^ℓ₁`, the run's blocks of 64 lanes.
    pub(crate) fn blocks(&self) -> usize {
        self.setup.verifier_key().shape().m()
    }

    pub(crate) fn kappa(&self) -> usize {
        self.setup.verifier_key().shape().kappa()
    }

    /// `s`, the run's matrices.
    pub(crate) fn matrices(&self) -> usize {
        self.setup.verifier_key().shape().s()
    }

    /// The fresh sum-check's point's coordinates, `ℓ₀ + ℓ₁`, and its rounds' coefficients,
    /// `kh + 1` for the degree `kh = max(2b, deg + 1)`.
    pub(crate) fn fresh_counts(&self) -> transcript::FreshCounts {
        let shape = self.setup.verifier_key().shape();
        transcript::FreshCounts { rounds: shape.ell(), coefficients: shape.kh() + 1 }
    }

    /// The running claim's table, `[−(n − 1) T (b − 1), (n − 1) T (b − 1)]` (`runBound`).
    pub(crate) fn bound(&self) -> u64 {
        self.setup.verifier_key().shape().norm_bound(self.steps - 1)
    }

    /// `g = eq(λ⃗, bits(0)) + eq(λ⃗, bits(s + 1)) μ_0`, the scalar of `U_n`'s witness multiplier
    /// `G_0 = g · ê(r_lo)` (`laneScale`, `toLaneAcc_G_zero`).
    pub(crate) fn scale(&self, running: &LaneAccInstance) -> E {
        let generators = running.generators();
        eq_at(generators.lam(), 0) + eq_at(generators.lam(), self.matrices() + 1) * generators.mu0()
    }
}

/// A claim of the argument: its run's circuit, its point, its commitment rows and, with a table,
/// its bound.
#[derive(Clone, Debug)]
pub(crate) struct Claim<'a> {
    pub(crate) setup: &'a LaneSetup,
    pub(crate) point: Vec<E>,
    pub(crate) commitment: &'a [Rq],
    pub(crate) table: Option<u64>,
}

impl Claim<'_> {
    pub(crate) fn kappa(&self) -> usize {
        self.setup.verifier_key().shape().kappa()
    }

    pub(crate) fn matrices(&self) -> usize {
        self.setup.verifier_key().shape().s()
    }

    /// `r_hi`, the point's last ℓ₁ coordinates, on the blocks.
    pub(crate) fn r_hi(&self) -> &[E] {
        &self.point[LANE_VARS..]
    }
}

/// The claims of `runs` (`claimList`): each run of two steps or more with its running claim, in
/// the runs' order, then every run with its fresh claim at its fresh sum-check's end point `rho`.
pub(crate) fn claims<'a>(runs: &[Run<'a>], rho: &[Vec<E>]) -> Vec<Claim<'a>> {
    let running = runs.iter().filter_map(|run| run.running().map(|u| Claim { setup: run.setup(), point: u.r().to_vec(), commitment: u.cm(), table: Some(run.bound()) }));
    let fresh = runs.iter().zip(rho).map(|(run, rho)| Claim { setup: run.setup(), point: rho.clone(), commitment: run.commitment(), table: None });
    running.chain(fresh).collect()
}

/// The values that the prover names for one claim (Lean's `ClaimValues` without the commitment and
/// the point, which are the claim's): `Eval_K = conjugate(eq(r_lo, ·)) · X_0`, and each matrix's
/// `Eval_A` without column 0's term, lane by lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Named {
    pub(crate) eval_k: [E; D],
    pub(crate) eval_a: Vec<[E; D]>,
}

/// One argument for the runs. Its bytes are the compressed final proof's, wire kind 15
/// (`lifecycle::compressed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub(crate) witness_commitment: Vec<u8>,
    /// Each run's fresh sum-check: its rounds' coefficients, `kh + 1` each.
    pub(crate) fresh: Vec<Vec<Vec<E>>>,
    /// Each claim's named values, in the claims' order (empty in fresh-only mode).
    pub(crate) named: Vec<Named>,
    pub(crate) inverse_commitment: Vec<u8>,
    pub(crate) rounds: Vec<Round>,
    pub(crate) witness_value: E,
    pub(crate) inverse_values: [E; LOOKUPS],
    pub(crate) key_part: E,
    pub(crate) key_rounds: Vec<KeyRound>,
    pub(crate) key_value: E,
    pub(crate) opening: Vec<u8>,
    /// The DR-034 proof for one-step runs that all satisfy the direct-assignment profile.
    pub(crate) fresh_only: Option<FreshOnlyProof>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FreshOnlyProof {
    pub(crate) witness_commitment: Vec<u8>,
    pub(crate) fresh: Vec<Vec<Vec<E>>>,
    pub(crate) named: Vec<Vec<E>>,
    pub(crate) rounds: FreshMainRounds,
    pub(crate) witness_value: E,
    pub(crate) opening: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FreshMainRounds {
    Full(Vec<KeyRound>),
    Factored(Vec<[E; 2]>),
}

impl FreshMainRounds {
    fn len(&self) -> usize {
        match self {
            Self::Full(rounds) => rounds.len(),
            Self::Factored(rounds) => rounds.len(),
        }
    }

    pub(crate) fn wire_kind(&self) -> Kind {
        match self {
            Self::Full(_) => Kind::DirectFreshProof,
            Self::Factored(_) => Kind::FactoredFreshProof,
        }
    }
}

/// Under a non-v1 key, fresh-only transcripts absorb the wire kind (`16` or `17`) after the
/// statement (`DirectFile.freshOnlyStart`). v1 keys preserve their pinned transcript (`None`).
pub(crate) fn fresh_only_wire_kind(key: &VerificationKey, kind: Kind) -> Option<Kind> {
    (!key.schedules().is_v1()).then_some(kind)
}

/// Check that every run's commitment row count matches `key_kappa` (`CompressionKey.checkKappa`).
pub(crate) fn check_kappa(key_kappa: usize, run_kappas: impl IntoIterator<Item = usize>) -> Result<(), CompressError> {
    if run_kappas.into_iter().any(|k| k != key_kappa) {
        return Err(CompressError::Statement(if key_kappa == KAPPA {
            "the run's key does not have 17 rows"
        } else {
            "the run's key does not match the compression key's row count"
        }));
    }
    Ok(())
}

impl Proof {
    pub(crate) fn from_fresh_only(proof: FreshOnlyProof) -> Self {
        Self {
            witness_commitment: Vec::new(),
            fresh: Vec::new(),
            named: Vec::new(),
            inverse_commitment: Vec::new(),
            rounds: Vec::new(),
            witness_value: E::ZERO,
            inverse_values: [E::ZERO; LOOKUPS],
            key_part: E::ZERO,
            key_rounds: Vec::new(),
            key_value: E::ZERO,
            opening: Vec::new(),
            fresh_only: Some(proof),
        }
    }
}

pub(crate) fn all_fresh(runs: &[Run<'_>]) -> bool {
    !runs.is_empty() && runs.iter().all(|run| run.steps() == 1 && run.setup().is_direct_fresh())
}

/// Group runs with identical direct-assignment fresh sum-check shape into batches, preserving
/// first-seen order.
pub(crate) fn fresh_batches(runs: &[Run<'_>]) -> (Vec<(transcript::FreshCounts, Vec<usize>)>, Vec<usize>) {
    let mut batches: Vec<(transcript::FreshCounts, Vec<usize>)> = Vec::new();
    let mut batch_of = Vec::with_capacity(runs.len());
    for (idx, run) in runs.iter().enumerate() {
        let setup = run.setup();
        let counts = transcript::FreshCounts { rounds: setup.direct_fresh_rounds(), coefficients: setup.direct_fresh_degree() + 1 };
        match batches.iter_mut().position(|(c, _)| *c == counts) {
            Some(b) => {
                batches[b].1.push(idx);
                batch_of.push(b);
            }
            None => {
                let b = batches.len();
                batches.push((counts, alloc::vec![idx]));
                batch_of.push(b);
            }
        }
    }
    (batches, batch_of)
}

pub(crate) fn fresh_only_counts(
    runs: &[Run<'_>],
    batches: &[(transcript::FreshCounts, Vec<usize>)],
    layout: &Layout,
    witness_commitment: usize,
    wire_kind: Option<Kind>,
) -> transcript::fresh_only::Counts {
    transcript::fresh_only::Counts {
        wire_kind,
        witness_commitment,
        fresh: batches.iter().map(|(counts, _)| *counts).collect(),
        named: runs.iter().map(|run| 2 * run.setup().direct_named_len()).collect(),
        rounds: layout.witness_vars,
    }
}

pub(crate) fn layout_fresh(runs: &[Run<'_>], key: &VerificationKey) -> Result<Layout, CompressError> {
    if runs.len() > MAX_RUNS {
        return Err(CompressError::Layout("more than 64 runs"));
    }
    let matrices = runs.first().map_or(0, Run::matrices);
    if runs.iter().any(|run| run.matrices() != matrices) {
        return Err(CompressError::Statement("the runs have different numbers of matrices"));
    }
    check_kappa(key.kappa(), runs.iter().map(Run::kappa))?;
    let direct_cols: Vec<usize> = runs.iter().map(|run| run.setup().direct_cols()).collect();
    let layout = Layout::new_direct_fresh_for(&direct_cols, key.schedules())?;
    if layout::fresh_only_error_bits(runs.len(), matrices) < layout::TARGET_BITS {
        return Err(CompressError::Layout("the claims' error is above 2^-120"));
    }
    let (batches, _) = fresh_batches(runs);
    if batches.iter().any(|(counts, members)| {
        layout::batched_fresh_bits(counts.rounds, counts.coefficients - 1, members.len()) < layout::TARGET_BITS
    }) {
        return Err(CompressError::Layout("a fresh sum-check's error is above 2^-120"));
    }
    Ok(layout)
}

#[cfg(all(test, feature = "prover"))]
pub(crate) fn place_direct_fresh_runs(direct_cols: &[usize], key_blocks: usize) -> Result<Layout, CompressError> {
    let schedules = akita::Schedules::of_blocks(key_blocks).ok_or(CompressError::Layout("no Akita schedule row has a key of this size"))?;
    place_direct_fresh_runs_for(direct_cols, schedules)
}

#[cfg(feature = "prover")]
pub(crate) fn place_direct_fresh_runs_for(direct_cols: &[usize], schedules: &akita::Schedules) -> Result<Layout, CompressError> {
    if direct_cols.len() > MAX_RUNS {
        return Err(CompressError::Layout("more than 64 runs"));
    }
    Layout::new_direct_fresh_for(direct_cols, schedules)
}

/// What the prover holds of one run, still secret: `U_n`'s witness, resident in its run's backend,
/// and its claims `X_l(u, w)` at `U_n`'s point, after two steps or more, and the last fresh
/// instance's witness `w₁` and its sum-check's prover.
#[cfg(all(test, feature = "prover"))]
pub(crate) struct RunWitness<'a> {
    pub(crate) running: Option<(&'a dyn crate::support::backend::ResidentWitness, &'a [crate::support::backend::Secret<Rq>])>,
    pub(crate) instance: crate::folding::LaneFresh<'a>,
}

/// The argument for `runs` with the prover's witnesses of each.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn prove(key: &ProverKey, runs: &[Run<'_>], witnesses: Vec<RunWitness<'_>>) -> Result<Proof, CompressError> {
    if witnesses.len() != runs.len() || runs.iter().zip(witnesses.iter()).any(|(run, w)| w.running.is_some() != run.running().is_some()) {
        return Err(CompressError::Statement("the witnesses do not have the runs' shape"));
    }
    if all_fresh(runs) {
        let layout = layout_fresh(runs, key.verification_key())?;
        let instances: Vec<crate::folding::sumcheck::direct::DirectFresh<'_>> = runs
            .iter()
            .zip(witnesses)
            .map(|(run, w)| crate::folding::sumcheck::direct::DirectFresh::new(run.setup(), w.instance.into_assignment()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CompressError::Statement("the backend failed on a run's last fresh instance"))?;
        let sources: Vec<prover::Source<'_>> = instances.iter().map(|i| prover::Source::Field(i.z_priv())).collect();
        return prover::commit(key, layout, &sources)?.prove_fresh_only(runs, instances);
    }
    let layout = layout_for(runs, key.verification_key())?;
    let running = runs.iter().zip(&witnesses).filter_map(|(run, w)| w.running.map(|(witness, _)| prover::Source::Resident(witness, run.setup().live_elements())));
    let sources: Vec<prover::Source<'_>> = running.chain(witnesses.iter().map(|w| prover::Source::Host(w.instance.witness()))).collect();
    prover::commit(key, layout, &sources)?.prove(runs, witnesses)
}

/// Does `proof` show each run's `U_n` and last fresh instance, under v1's verification key
/// (`2^19` blocks at `κ = 17`, recursive schedule)? Test-sized keys, direct-mode keys, and
/// `key28` keys are refused here; callers that explicitly opt into `key28` must use
/// [`verify_key28`].
pub fn verify(key: &VerificationKey, runs: &[Run<'_>], proof: &Proof) -> Result<(), CompressError> {
    use crate::circuit::ccs::shape::Profile;
    if key.setup_mode() != AkitaSetupMode::Recursive {
        return Err(CompressError::Key("the key does not use v1's recursive schedule"));
    }
    if key.blocks() != V1_BLOCKS || key.kappa() != KAPPA {
        return Err(CompressError::Key("the key does not have v1's 2^19 blocks"));
    }
    if runs.iter().any(|run| run.blocks() != V1_BLOCKS) {
        return Err(CompressError::Statement("a run does not have v1's 2^19 blocks"));
    }
    if runs.iter().any(|run| run.setup().verifier_key().shape().profile() != Profile::V1) {
        return Err(CompressError::Statement("a run does not match v1's profile"));
    }
    verifier::verify(key, runs, proof)
}

/// Opt-in compressed argument verifier for the `key28` balanced radix-7 recursive profile
/// (`2^18` blocks at `κ = 16`, recursive schedule matching `key28.vk`). Refuses v1, direct-mode,
/// test-sized, and non-`key28` keys or runs. Note that `key28`'s Akita schedules are numerically
/// estimated and its compressed soundness obligations remain open (see `TRUST.md`).
pub fn verify_key28(key: &VerificationKey, runs: &[Run<'_>], proof: &Proof) -> Result<(), CompressError> {
    use crate::circuit::ccs::shape::Profile;
    let key28_blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let key28_kappa = Profile::V2_RADIX7_KEY28.kappa as usize;
    if key.setup_mode() != AkitaSetupMode::Recursive {
        return Err(CompressError::Key("the key does not use key28's recursive schedule"));
    }
    if key.blocks() != key28_blocks || key.kappa() != key28_kappa {
        return Err(CompressError::Key("the key does not match the recursive key28 profile"));
    }
    if runs.iter().any(|run| run.blocks() != key28_blocks) {
        return Err(CompressError::Statement("a run does not match key28's 2^18 blocks"));
    }
    if runs.iter().any(|run| run.setup().verifier_key().shape().profile() != Profile::V2_RADIX7_KEY28) {
        return Err(CompressError::Statement("a run does not match the key28 radix-7 profile"));
    }
    verifier::verify(key, runs, proof)
}

/// The layout of the runs' claims under the v1 key of `key_blocks` blocks ([`place_runs`]), if
/// each draw's density is within DR-028's target, and a fresh sum-check's too.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn layout(runs: &[Run<'_>], key_blocks: usize) -> Result<Layout, CompressError> {
    let schedules = akita::Schedules::of_blocks(key_blocks).ok_or(CompressError::Layout("no Akita schedule row has a key of this size"))?;
    layout_for_schedules(runs, schedules)
}

pub(crate) fn layout_for(runs: &[Run<'_>], key: &VerificationKey) -> Result<Layout, CompressError> {
    layout_for_schedules(runs, key.schedules())
}

fn layout_for_schedules(runs: &[Run<'_>], schedules: &akita::Schedules) -> Result<Layout, CompressError> {
    let matrices = runs.first().map_or(0, Run::matrices);
    if runs.iter().any(|run| run.matrices() != matrices) {
        return Err(CompressError::Statement("the runs have different numbers of matrices"));
    }
    check_kappa(schedules.kappa, runs.iter().map(Run::kappa))?;
    let cells: Vec<(usize, Option<u64>)> = runs.iter().map(|run| (run.blocks(), run.running().map(|_| run.bound()))).collect();
    let layout = place_runs_for(&cells, schedules)?;
    if layout::error_bits_for(&layout.cells, layout.table_witness_vars, matrices, schedules.kappa) < layout::TARGET_BITS {
        return Err(CompressError::Layout("the claims' error is above 2^-120"));
    }
    if runs.iter().any(|run| {
        let counts = run.fresh_counts();
        layout::fresh_bits(counts.rounds, counts.coefficients - 1) < layout::TARGET_BITS
    }) {
        return Err(CompressError::Layout("a fresh sum-check's error is above 2^-120"));
    }
    Ok(layout)
}

/// The layout of runs of `(blocks, bound)` under the v1 key of `key_blocks` blocks (`claimList`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn place_runs(runs: &[(usize, Option<u64>)], key_blocks: usize) -> Result<Layout, CompressError> {
    let schedules = akita::Schedules::of_blocks(key_blocks).ok_or(CompressError::Layout("no Akita schedule row has a key of this size"))?;
    place_runs_for(runs, schedules)
}

pub(crate) fn place_runs_for(runs: &[(usize, Option<u64>)], schedules: &akita::Schedules) -> Result<Layout, CompressError> {
    if runs.len() > MAX_RUNS {
        return Err(CompressError::Layout("more than 64 runs"));
    }
    let running = runs.iter().filter(|(_, bound)| bound.is_some()).copied();
    let claims: Vec<(usize, Option<u64>)> = running.chain(runs.iter().map(|&(blocks, _)| (blocks, None))).collect();
    Layout::new_for(&claims, schedules)
}

/// The most runs one argument takes, Lean's `k ≤ 64` in `CompressSetup.premises_v1`: 128 claims,
/// whose error is at most `2^−120` (`v1_error_128`).
pub(crate) const MAX_RUNS: usize = 64;

/// The transcript's counts for `runs` on `layout` with these commitments' lengths: each fresh
/// sum-check's, each claim's named values', the span's and the two sum-checks' rounds.
pub(crate) fn counts(runs: &[Run<'_>], layout: &Layout, commitments: [usize; 2]) -> transcript::Counts {
    let named_words = |run: &Run<'_>| 2 * D * (1 + run.matrices());
    let running = runs.iter().filter(|run| run.running().is_some()).map(named_words);
    let named = running.chain(runs.iter().map(named_words)).collect();
    transcript::Counts {
        commitments,
        fresh: runs.iter().map(Run::fresh_counts).collect(),
        named,
        span: layout.table_witness_vars,
        rounds: layout.witness_vars,
        key_rounds: LANE_VARS + layout.key_block_vars(),
    }
}

/// The sum that the first sum-check proves (`claimedSum`): each claim's target batched by `μ`, and
/// `Σ_k ψ_k · Σ_c ξ_c` over the claims with a table.
pub(crate) fn claimed_sum(claims: &[Claim<'_>], named: &[Named], challenges: &Challenges) -> E {
    let sum = |values: &mut dyn Iterator<Item = E>| values.fold(E::ZERO, |sum, value| sum + value);
    weights::targets(claims, named, challenges) + sum(&mut challenges.psi.iter().copied()) * sum(&mut claims.iter().zip(&challenges.xi).filter(|(claim, _)| claim.table.is_some()).map(|(_, &xi)| xi))
}

/// `V`'s opening point: `ρ` on the span, the column point, then zeros.
pub(crate) fn inverse_point(layout: &Layout, rho: &[E], column: &[E]) -> Vec<E> {
    let mut point = rho[..layout.table_witness_vars].to_vec();
    point.extend_from_slice(column);
    point.resize(layout.inverse_vars, E::ZERO);
    point
}
