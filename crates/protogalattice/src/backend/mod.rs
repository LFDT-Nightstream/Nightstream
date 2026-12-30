//! # Compute backends: where the prover's heavy loops run (a versioned public SPI)
//!
//! The protocol owns the transcript, the order of operations, every check and every
//! declassification. A backend owns the arithmetic on the step's secret data: the Ajtai
//! commitment, the merged sum-check's tables, the claims and the next witness. A kernel that fails
//! returns [`BackendError`], which ends the step. This is SuperNeo's seam (`PaperJointRoundOracle`,
//! `neo-reductions/src/engines/pi_ccs_joint_protocol.rs:28`) with its accelerator policy: no silent
//! CPU fallback, and the host re-checks every returned round message (`prover::rounds::ProverRounds`) and
//! runs the verifier on every finished proof (`prover::prove_lane`).
//!
//! **Stability.** [`SPI_VERSION`] identifies the backend traits, job accessors and [`BackendError`].
//! While all backends live in this crate, the SPI stays at 1 even when signatures change.
//! Once a backend lives outside this crate, breaking changes increment both `SPI_VERSION`
//! and the crate's major version. Additive changes such as a new job accessor or a new
//! `BackendError` variant leave both unchanged. Check a backend with `pgl_conformance::all`.
//!
//! **The sessions.** The step on the lane cube opens [`StepKernels`] on a [`LaneJob`]
//! ([`Backend::open_lane_step`]): the step's inputs, with the layout and the accumulator read
//! through its linear equation and its claims at its whole point, which the run carries, and the
//! run's witness. The final check opens [`DecideKernels`] on a [`LaneDecideJob`]
//! ([`Backend::open_lane_decide`]), which reads the accumulator's carried point and slack alone:
//! the claims there are the kernels', and the protocol combines them with the accumulator's
//! equation. v1 has no refresh (DR-027, "Dropping the refresh"), so no session splits a witness.
//! DR-030 unit H6e removed the two sessions for DR-027's stacked step on the position cube.
//!
//! **Dynamic dispatch, coarse grain.** `prove_lane` takes `&dyn Backend`. One step makes about
//! `2ℓ + 5` virtual calls (an `evals` and a `bind` per sum-check round); each processes a whole
//! table inside one monomorphic loop, so the vtable is never inside a loop over entries.
//!
//! **Residency.** A run's witness lives in the backend between steps, behind an opaque
//! [`ResidentWitness`] that `LaneRunState` holds. `open_lane_step` lends it to the step's kernels,
//! and `next_witness` updates it in place to `w₀ + c·w₁`, so a GPU never downloads it. Only
//! `LaneRunState::export_witness` reads it, and `LaneIvc::finish` takes it for the final proof
//! (`ResidentWitness::into_host`). The assignment `z`, the one per-step upload, holds one value a
//! column, where `w₁` holds a column's 41 digits on v1's layout.
//!
//! **The secret boundary.** Kernels receive secrets typed (`&[Secret<Fq>]`, resident buffers) and
//! return them typed (`SecretVec`, `Secret<Choice>`); they never declassify. A host backend (the
//! CPU reference) computes with `Secret` arithmetic and never sees a raw word. A device backend
//! copies raw words to its memory through the staging calls, [`LaneInputs::stage_assignment`] and
//! [`Upload::stage`], the only places `Secret::expose` is called. Kernels must be constant-time
//! in their secret inputs: no branch, index or early exit may depend on a secret value.

pub(crate) mod arithmetic;
pub(crate) mod claims;
mod cpu;
#[cfg(feature = "compress")]
pub(crate) mod direct;
mod inputs;
pub(crate) mod merged;
mod tables;
#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod cuda;
#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub(crate) use cuda::{CudaBackend, CudaWitness};
#[cfg(feature = "compress")]
mod masked;
#[cfg(feature = "compress")]
pub(crate) use masked::MaskedCommitter;
#[cfg(all(test, feature = "compress"))]
pub(crate) use masked::TILE_RINGS;
#[cfg(test)]
pub(crate) use cpu::commit_blinded;
pub(crate) use cpu::CpuWitness;
use inputs::secret;
#[cfg(all(feature = "prover", feature = "compress"))]
pub(crate) use secret::BaseProduct;
#[cfg(feature = "prover")]
pub(crate) use secret::RangeProduct;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::any::Any;
use core::ops::Range;

use pgl_arith::{Challenge, E, Fq, Rq};
use subtle::Choice;

pub use cpu::Cpu;
#[cfg(all(feature = "prover", feature = "compress"))]
pub(crate) use cpu::MAX_COMMIT_BATCH;
pub use claims::SparseColumnWeights;
pub use inputs::{LaneInputs, Upload};
pub(crate) use secret::{ChallengeRows, ClaimScale, Reason, Scaled, TernaryScaled, with_dit};
pub use secret::{Assignment, Secret, SecretVec, Witness};
pub use crate::folding::commitment::{CommitKey, KeySource};

use crate::ccs::{Cell, Columns};
use crate::folding::{LaneAccInstance, LaneSetup, Layout, Owners};
use crate::ccs::shape::StepShape;
use crate::support::par;

/// The version of the contract in this module.
pub const SPI_VERSION: u32 = 1;

/// Why a backend could not run a step or a final check. Public data only.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendError {
    /// The job needs more memory than the backend is configured for. The CPU reference refuses
    /// here rather than running out of memory (at v1's size, `2^19` elements, one witness is
    /// 256 MiB, computed).
    TooLarge { what: &'static str, bytes: u64, limit: u64 },
    /// The resident witness belongs to another backend.
    ForeignWitness,
    /// A kernel returned, or was given, the wrong number of elements.
    WrongLength { what: &'static str },
    /// The device failed, with its driver's account of why.
    Device(String),
}

/// A compute backend. `Cpu` is the reference; every backend must reproduce its bytes, which
/// `pgl-conformance` checks against the vectors.
pub trait Backend: Send + Sync {
    /// A short name for diagnostics.
    fn name(&self) -> &'static str;
    /// CPU reference kernels, when this backend supports host commitment batching. Its sessions then
    /// return [`FreshWitness::Host`].
    #[cfg(feature = "compress")]
    fn reference_cpu(&self) -> Option<&Cpu> {
        None
    }
    /// The zero witness of `m` ring elements (`initState`), resident here.
    fn zero_witness(&self, m: usize) -> Result<Box<dyn ResidentWitness>, BackendError>;
    /// A host witness made resident here (resuming a run from `export_witness`, a vector's `w`).
    fn upload_witness(&self, w: Upload) -> Result<Box<dyn ResidentWitness>, BackendError>;
    /// Load one step on the lane cube (DR-030) and return its kernels ([`LaneInputs`]): the fresh
    /// witness is `encodeLaneC z` on the job's layout, the claims are at the whole point `ρ`, and
    /// the sum-check runs over the lane cube.
    fn open_lane_step<'a>(&'a self, job: LaneJob<'a>) -> Result<Box<dyn StepKernels<'a> + 'a>, BackendError>;
    /// Load a final check on the lane cube: its claims are `laneValC` at the whole carried point.
    fn open_lane_decide<'a>(&'a self, job: LaneDecideJob<'a>) -> Result<Box<dyn DecideKernels + 'a>, BackendError>;
}

/// A run's accumulator witness `w ∈ R_q^m`, owned by the backend that made it. Opaque to the
/// protocol: it knows the length and can read it, still secret, nothing else.
pub trait ResidentWitness: Any + Send {
    /// `m` (public).
    fn len(&self) -> usize;
    /// `m == 0` (never, for a run's witness).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// A whole host copy, still secret: what the default `read` passes on. A step never calls it.
    fn download(&self) -> Result<Witness, BackendError>;
    /// The witness in order, as consecutive runs of entries, still secret: how
    /// `LaneRunState::export_witness` reads it, without a whole copy where the backend can avoid
    /// one. By default, one run, the download.
    fn read(&self, f: &mut dyn FnMut(&[Secret<Rq>])) -> Result<(), BackendError> {
        f(&self.download()?);
        Ok(())
    }
    /// The witness itself, given up to the host, still secret: how `LaneIvc::finish` moves it into
    /// the final proof. A host backend hands over its buffer, so the run never holds the witness
    /// twice.
    /// By default, the download.
    fn into_host(self: Box<Self>) -> Result<Witness, BackendError> {
        self.download()
    }
}

impl dyn ResidentWitness {
    /// The concrete witness type of the backend that made it, or `ForeignWitness`.
    pub fn downcast_mut<W: ResidentWitness>(&mut self) -> Result<&mut W, BackendError> {
        let any: &mut dyn Any = self;
        any.downcast_mut::<W>().ok_or(BackendError::ForeignWitness)
    }
    /// As `downcast_mut`, shared.
    pub fn downcast_ref<W: ResidentWitness>(&self) -> Result<&W, BackendError> {
        let any: &dyn Any = self;
        any.downcast_ref::<W>().ok_or(BackendError::ForeignWitness)
    }
}

/// The witness `w₁` of a run's last fresh instance, on the elements the assignment's columns reach.
#[cfg(feature = "compress")]
pub enum FreshWitness {
    Host(Witness),
    /// In the memory of the backend that encoded it. A CPU's is never here.
    Resident(Box<dyn ResidentWitness>),
}

#[cfg(feature = "compress")]
impl FreshWitness {
    pub(crate) fn host(&self) -> &Witness {
        match self {
            Self::Host(witness) => witness,
            Self::Resident(_) => unreachable!("a CPU's encoding is on the host"),
        }
    }
}

/// A step's kernels over its resident data. The protocol calls them in transcript order:
/// `commit`, `sumcheck` and its rounds, `claims`, `next_witness`. Every result except the last is
/// a value the protocol may send, so it returns secret for the protocol to declassify, and the
/// protocol checks each length against the shape. The fold's `F` is zero for an honest prover, so
/// no kernel computes it. After an `Err` the protocol drops the session.
pub trait StepKernels<'a> {
    /// `A·w₁`, κ ring elements. The key is public; at v1's size, `2^19` elements and κ = 17, it
    /// would be 4.25 GiB (computed), so a seeded key is derived as it is read.
    fn commit(&mut self) -> Result<SecretVec<Rq>, BackendError>;
    /// The merged sum-check's oracle at `(α, β_lo, γ)` (DR-015, section 2, on the lane cube): the
    /// tables of `Q` over the cube of `ℓ₀ + ℓ₁` variables ([`LaneInputs`], `backend::tables::LaneTables`).
    /// Its claimed sum is `γ² v_acc`, which the protocol computes.
    /// The oracle may borrow the step, so that it reads the witnesses in place; the protocol drops
    /// it after the last round, before `claims`.
    fn sumcheck(&mut self, alpha: &[E], beta_lo: &[E], gamma: E) -> Result<Box<dyn RoundOracle + '_>, BackendError>;
    /// The claims at the next carried point, the whole `ρ`, on the private matrices (`laneValC`):
    /// the fresh input's (`u = 1`, `w₁`), then the accumulator's (`u₀`, `w₀`), `2(s + 1)` ring
    /// elements each, claim `l` at `2l + a`. They stay secret: the protocol sends their readings
    /// and stacks.
    fn claims(&mut self, point: &[E]) -> Result<SecretVec<Rq>, BackendError>;

    /// Evaluate the claims and optionally retain public matrix weights at this point. The
    /// supplied setup is the session's setup. A backend can always evaluate its usual claims.
    #[cfg(feature = "compress")]
    fn claims_retaining_column_weights<'s>(&mut self, point: &[E], _setup: &'s LaneSetup, _budget: usize) -> Result<(SecretVec<Rq>, Option<SparseColumnWeights<'s>>), BackendError> {
        Ok((self.claims(point)?, None))
    }
    /// `w₀ ← w₀ + c·w₁`, in place in the resident witness; ends the session. `c` is a public
    /// challenge with coefficients in `[−4, 4]`. Must be atomic: on `Err`, `w₀` is unchanged.
    fn next_witness(self: Box<Self>, c: &Challenge) -> Result<(), BackendError>;
    /// `w₁` itself, on the elements the assignment's columns reach, still secret; ends the session
    /// without a fold. The compression commits a run's last fresh instance's witness in its `W`
    /// (`crate::compress`, DR-033's item 6).
    fn fresh_witness(self: Box<Self>) -> Result<SecretVec<Rq>, BackendError>;
    /// Return `w₁` and an optional span-fit count. A reopened session can reuse the count
    /// with [`FreshWitness::Host`]. The prover ignores the count for [`FreshWitness::Resident`].
    #[cfg(feature = "compress")]
    fn fresh_encoding(self: Box<Self>) -> Result<(FreshWitness, Option<Secret<Fq>>), BackendError> {
        Ok((FreshWitness::Host(self.fresh_witness()?), None))
    }
}

/// One step on the lane cube's job: its inputs and the run's resident witness `w₀`, lent for the
/// step.
pub struct LaneJob<'a> {
    pub(crate) projected: bool,
    pub(crate) encoding: Option<(&'a Witness, Secret<Fq>)>,
    inputs: LaneInputs<'a>,
    w0: &'a mut (dyn ResidentWitness + 'static),
}

impl<'a> LaneJob<'a> {
    pub fn inputs(&self) -> LaneInputs<'a> {
        self.inputs
    }
    /// The inputs and `w₀` as this backend's own witness type, or `ForeignWitness`.
    pub fn into_parts<W: ResidentWitness>(self) -> Result<(LaneInputs<'a>, &'a mut W), BackendError> {
        let LaneJob { inputs, w0, .. } = self;
        Ok((inputs, w0.downcast_mut::<W>()?))
    }
}

/// A final check on the lane cube's read-only inputs: of the accumulator, only its whole carried
/// point and its slack, where the claims are taken (`laneValC`).
#[derive(Clone, Copy)]
pub struct LaneDecideInputs<'a> {
    setup: &'a LaneSetup,
    point: &'a [E],
    slack: &'a Rq,
}

impl<'a> LaneDecideInputs<'a> {
    #[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    pub(crate) fn setup(&self) -> &'a LaneSetup {
        self.setup
    }
    pub fn shape(&self) -> &'a StepShape {
        self.setup.verifier_key().shape()
    }
    /// Each matrix without its public cells, which the claims read (`privCCS`).
    pub fn private_matrices(&self) -> &'a [Vec<Cell>] {
        self.setup.private_matrices()
    }
    pub fn layout(&self) -> &'a Layout {
        self.setup.layout()
    }
    pub fn key(&self) -> &'a CommitKey {
        self.setup.key()
    }
    /// The accumulator's carried point `r ∈ E^{ℓ₀+ℓ₁}` (public).
    pub fn point(&self) -> &'a [E] {
        self.point
    }
    /// The accumulator's slack `u` (public).
    pub fn slack(&self) -> &'a Rq {
        self.slack
    }
    pub(crate) fn columns(&self) -> &'a Columns {
        self.setup.columns()
    }
    pub(crate) fn owners(&self) -> &'a Owners {
        self.setup.owners()
    }
    /// One past the last row with a cell (public).
    pub(crate) fn used_rows(&self) -> usize {
        self.setup.used_rows()
    }
}

/// A final check on the lane cube's job: its inputs and the resident witness to open.
pub struct LaneDecideJob<'a> {
    inputs: LaneDecideInputs<'a>,
    w: &'a (dyn ResidentWitness + 'static),
}

impl<'a> LaneDecideJob<'a> {
    pub fn inputs(&self) -> LaneDecideInputs<'a> {
        self.inputs
    }
    /// The inputs and the witness as this backend's own type, or `ForeignWitness`.
    pub fn into_parts<W: ResidentWitness>(self) -> Result<(LaneDecideInputs<'a>, &'a W), BackendError> {
        Ok((self.inputs, self.w.downcast_ref::<W>()?))
    }
}

/// A sum-check's prover tables, held by the backend between rounds. The protocol asks for one
/// round's evaluations at the degree its schedule names, then binds the challenge it squeezed. A
/// backend may fuse the bind into the next `evals`.
pub trait RoundOracle {
    /// The current round polynomial at `X = 0, 1, …, degree`: `degree + 1` values.
    fn evals(&mut self, degree: usize) -> Result<SecretVec<E>, BackendError>;
    /// Fix the current variable to `r`, halving the tables that read it. A failure of the bind is
    /// the next `evals`'s error.
    fn bind(&mut self, r: E);
}

/// The final check's heavy parts. `decide_lane` combines them in constant time and declassifies
/// only the verdict, so where a check fails stays secret.
pub trait DecideKernels {
    /// `A·w`, κ ring elements.
    fn opening(&mut self) -> Result<SecretVec<Rq>, BackendError>;
    /// The claims of `(u, w)` at the carried point on the private matrices (`laneValC`), `u` the
    /// job's slack: `n = 2(s + 1)` ring elements, claim `l` at `2l + a`.
    fn claims(&mut self) -> Result<SecretVec<Rq>, BackendError>;
    /// Every centred coefficient of every `w_j` has absolute value at most `bound`, with no early
    /// exit (Lean's `List.all` stops at the first failure).
    fn norm_within(&mut self, bound: u64) -> Result<Secret<Choice>, BackendError>;
}

/// [`par::split`] with DIT set around each piece of work, since the bit is per thread and the
/// kernels read secrets.
pub(crate) fn split<R: Send>(
    threads: usize,
    n: usize,
    zero: impl Fn() -> R + Sync,
    work: impl Fn(&mut R, Range<usize>) + Sync,
    add: impl Fn(R, R) -> R,
) -> R {
    par::split(threads, n, zero, |r, range| with_dit(|| work(r, range)), add)
}

/// [`par::chunks`] with DIT set around each piece of work.
pub(crate) fn chunks<T: Send>(threads: usize, out: &mut [T], work: impl Fn(usize, &mut [T]) + Sync) {
    par::chunks(threads, out, |first, piece| with_dit(|| work(first, piece)));
}

pub(crate) fn upload(backend: &dyn Backend, w: Witness) -> Result<Box<dyn ResidentWitness>, BackendError> {
    let m = w.len();
    upload_padded(backend, w, m)
}

pub(crate) fn upload_padded(backend: &dyn Backend, w: Witness, m: usize) -> Result<Box<dyn ResidentWitness>, BackendError> {
    let live = w.len();
    backend.upload_witness(Upload { witness: w.padded(m), live })
}

/// Load one step on the lane cube into `backend` (DR-030): the input accumulator's whole carried
/// point and slack, its equation's weights and its claims at its point, the run's witness and the
/// assignment of the CCS's `2^ℓz` columns.
pub(crate) fn open_lane_step<'a>(
    backend: &'a dyn Backend,
    setup: &'a LaneSetup,
    acc: &'a LaneAccInstance,
    weights: &'a [Rq],
    claims: &'a [Secret<Rq>],
    w0: &'a mut (dyn ResidentWitness + 'static),
    z: &'a Assignment,
) -> Result<Box<dyn StepKernels<'a> + 'a>, BackendError> {
    backend.open_lane_step(lane_job(setup, acc, weights, claims, w0, z)?)
}

pub(crate) fn lane_job<'a>(
    setup: &'a LaneSetup,
    acc: &'a LaneAccInstance,
    weights: &'a [Rq],
    claims: &'a [Secret<Rq>],
    w0: &'a mut (dyn ResidentWitness + 'static),
    z: &'a Assignment,
) -> Result<LaneJob<'a>, BackendError> {
    let shape = setup.verifier_key().shape();
    let (point, slack) = (acc.r(), acc.u());
    if w0.len() != shape.m() || z.len() != 1 << shape.ellz() {
        return Err(BackendError::WrongLength { what: "step witness or assignment" });
    }
    if point.len() != shape.ell() || weights.len() != shape.claim_rows() || claims.len() != shape.claim_rows() {
        return Err(BackendError::WrongLength { what: "the accumulator's equation" });
    }
    let inputs = LaneInputs { setup, point, slack, weights, claims, z };
    Ok(LaneJob { inputs, w0, projected: false, encoding: None })
}

/// Load a final check on the lane cube into `backend`: the accumulator's whole carried point and
/// slack, and its witness.
pub(crate) fn open_lane_decide<'a>(
    backend: &'a dyn Backend,
    setup: &'a LaneSetup,
    point: &'a [E],
    slack: &'a Rq,
    w: &'a (dyn ResidentWitness + 'static),
) -> Result<Box<dyn DecideKernels + 'a>, BackendError> {
    let shape = setup.verifier_key().shape();
    if w.len() != shape.m() {
        return Err(BackendError::WrongLength { what: "witness" });
    }
    if point.len() != shape.ell() {
        return Err(BackendError::WrongLength { what: "the carried point" });
    }
    let inputs = LaneDecideInputs { setup, point, slack };
    backend.open_lane_decide(LaneDecideJob { inputs, w })
}

pub(crate) use secret::ResidualBits;
