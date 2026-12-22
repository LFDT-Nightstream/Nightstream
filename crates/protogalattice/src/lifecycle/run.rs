//! # The IVC prover (`LaneIVC.proveStep`, `LaneIVC.prove`)
//!
//! A run proves a [`LaneAssembly`]: Lean's `F'` on the lane cube with the application's block
//! attached, on its layout. Step `i` runs the block's `execute` on `z_i` and the step's private
//! inputs, which gives `z_{i+1}` and the block's own columns ([`run_block`]). It then fills `F'`'s
//! input slot (`laneInputVals`, `laneInSlot`, [`input_slot`]): the state hashes `h_in` and `x`,
//! the key, `i`, `z0`, `z_i`, `z_{i+1}`, the running accumulator `U_i` in `laneAccSlot`'s order,
//! the fresh instance `u_i` (its commitment and public state) and the proof of the fold of `u_i`
//! into `U_i`. Step 0 has no fold: `U_1 = U_0 = u_⊥`, the zero accumulator, and the fresh instance
//! and stack-proof words are zeros (`zeroProof`), since `F'` turns its verifier off at `i = 0`
//! (while bounded-nonce profiles append the four passing DR-041 nonces for that zero-proof base
//! transcript, e.g. `[0, 0, 0, 0]` at `key28`). From step
//! 1 on, the fold is [`prove_lane`] on the previous step's assignment `w_i` at fold index `i − 1`,
//! which lays the assignment's columns on their lanes (`encodeLaneC`). Lean's witness program then
//! gives `F'`'s columns of `w_{i+1}` and checks every row of `F'` on them, and the block's own
//! columns follow, which `execute` checked against every row of the block. The assembled CCS's
//! rows are those two sets, so `w_{i+1}` satisfies it. `finish` folds the last assignment at index
//! `n − 1`, so a run takes at most `L` steps, and the step after them is refused before anything
//! runs.
//!
//! **Secrets.** The private inputs and the block's own columns are `Secret` from the caller to the
//! step prover, `z_{i+1}` is the run's public state (`Reason::NextState`, in [`run_block`]), `F'`'s
//! columns are public, and the final proof carries `U_{n+1}`'s witness, a fold of the assignments,
//! in the clear (DR-002, `support::prover::into_rings`). The compression takes the run before its last
//! fold (`last`), commits `U_n`'s witness as its backend holds it, and names `U_n`'s values from
//! the claims the run carried (`Reason::Claims`).

#[cfg(feature = "compress")]
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use pgl_arith::{D, Fq, codec};

use super::{LaneFinalProof, LaneLastFold, slot_head, state_hash};
use crate::circuit::fprime::assembly::{Application, LaneAssembly};
#[cfg(feature = "compress")]
use crate::folding::LaneAccumulator;
#[cfg(feature = "compress")]
use crate::support::backend::ResidentWitness;
use crate::support::backend::{Assignment, Backend, Cpu, CpuWitness, Reason, Secret, SecretVec};
use crate::circuit::ccs::builder::ExecuteError;
use crate::folding::transcript::bundle::Commitment;
use crate::folding::{LaneKey, LaneRunState, LaneSetup, prove_lane};
use crate::circuit::fprime::package::PackageError;
use crate::support::prover::ProveError;
use crate::circuit::ccs::shape::{Profile, StepShape};

/// Why the IVC prover stopped ([`LaneIvc`]). Never about a secret value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IvcError {
    /// The setup's profile is not the package's ([`Package::profile`](crate::Package::profile)),
    /// the one Lean emitted `F'` for. `F'` checks folds of that profile alone, and Lean's theorems
    /// cover no other.
    Profile { expected: Profile, found: Profile },
    /// The setup's CCS is not the assembly's ([`LaneAssembly::to_ccs`]), or its layout not the
    /// assembly's. On `F'` alone, whose `z_{i+1}` is free, a run would prove state chains that
    /// follow no application.
    ForeignSetup,
    /// `z0` does not have the application's width.
    StateWidth { expected: usize, found: usize },
    /// The package's input slot is not as wide as `F'`'s fields under this setup.
    Slot { expected: usize, found: usize },
    /// The run has taken `L` steps, the most the accumulator's `L` folds allow. A run of `n` steps
    /// folds `n` times, the last in `finish`. The run is as it was, and `finish` proves it.
    Full,
    /// The application rejected the step: the private inputs are not as many as it declares, or
    /// break one of its rows, such as an assertion.
    Execute(ExecuteError),
    /// The step prover failed on the previous assignment.
    Prove(ProveError),
    /// `F'`'s witness program gave values that `F'`'s rows reject. Lean's package never does: the
    /// package is broken, and the run cannot go on.
    Package(PackageError),
}

impl From<ExecuteError> for IvcError {
    fn from(e: ExecuteError) -> IvcError {
        IvcError::Execute(e)
    }
}

impl From<ProveError> for IvcError {
    fn from(e: ProveError) -> IvcError {
        IvcError::Prove(e)
    }
}

impl From<PackageError> for IvcError {
    fn from(e: PackageError) -> IvcError {
        IvcError::Package(e)
    }
}

/// The last step's assignment `w_i`, which the next step or `finish` folds: `F'`'s columns,
/// public, then the block's own, secret.
struct Pending {
    fprime: Vec<Fq>,
    own: Assignment,
    own_range: core::ops::Range<usize>,
}

impl Pending {
    /// `w_i`, the columns an assembly fills, in a buffer with room for the CCS's `2^ℓz` columns
    /// under `shape`, so that the step prover pads it in place (`SecretVec::padded`).
    fn assignment(&self, shape: &StepShape) -> Assignment {
        let own = &self.own[self.own_range.clone()];
        let mut z = Vec::with_capacity((1 << shape.ellz()).max(self.fprime.len() + own.len()));
        z.extend(self.fprime.iter().map(|&v| Secret::new(v)));
        z.extend_from_slice(own);
        SecretVec::from_secrets(z)
    }

    /// The last fresh instance's input state, `F'`'s public columns `1..=w`.
    fn input_state(&self, w: usize) -> Vec<Fq> {
        self.fprime[1..=w].to_vec()
    }
}

/// One step of the application's `block` on `z_i` with the step's private inputs: `z_{i+1}`, the
/// run's public state, and the block's own columns, still secret.
fn run_block(block: &Application, zi: &[Fq], private_inputs: &[Secret<Fq>]) -> Result<(Vec<Fq>, Assignment, core::ops::Range<usize>), ExecuteError> {
    let local = block.execute(zi, private_inputs)?;
    let zw = zi.len();
    let next = local[1 + zw..=2 * zw].iter().map(|x| x.declassify(Reason::NextState)).collect();
    let range = 1 + 2 * zw..block.columns();
    Ok((next, local, range))
}

/// `F'`'s input slot (`laneInputVals`) at step `i` under `key`, on the states `z0`, `z_i` and
/// `z_{i+1}`: `h_in = stateHash(key, i, z0, z_i, U_i)` and
/// `x = stateHash(key, i + 1, z0, z_{i+1}, U_{i+1})` from the two accumulators' digests, the key's 4
/// words, `i`, the three states, `acc`, `U_i`'s words, then the fresh instance and the proof's
/// `proof_words` words. At step 0, which folds nothing, `fold` is `None` and the fresh instance,
/// public state, and stack-proof words are zeros, since `F'` turns its verifier off there
/// (`zeroProof`), while bounded-nonce profiles append the four passing DR-041 nonces for the
/// zero-proof base transcript (e.g., `[0, 0, 0, 0]` at `key28`); after step 0 they are `fold`'s
/// commitment, the folded assignment's public state, and the fold's proof.
fn input_slot(key: &LaneKey, i: u32, [z0, zi, next]: [&[Fq]; 3], [running, folded]: [&[Fq; 4]; 2], acc: &[Fq], fold: Option<(&Commitment, &[Fq], &[u8])>, proof_words: usize) -> Result<Vec<Fq>, ProveError> {
    let shape = key.shape();
    let (w, fresh) = (shape.state_width(), shape.kappa() * D);
    let mut slot = Vec::with_capacity(slot_head(w) + 3 * z0.len() + acc.len() + fresh + 2 * w + proof_words);
    slot.extend(state_hash(key, i, z0, zi, running));
    slot.extend(state_hash(key, i + 1, z0, next, folded));
    slot.extend(key.pp().words());
    slot.push(Fq::reduce(i.into()));
    for part in [z0, zi, next, acc] {
        slot.extend_from_slice(part);
    }
    match fold {
        None => {
            let step_words = key.tags().proof_words();
            slot.resize(slot.len() + fresh + 2 * w + step_words, Fq::ZERO);
            if shape.bounded_nonce_profile().is_some() {
                slot.extend_from_slice(&crate::folding::zero_proof_nonces(key, running)?);
            }
        }
        Some((cm, public, proof)) => {
            slot.extend(codec::to_words(cm.elements()));
            slot.extend_from_slice(public);
            slot.extend(codec::decode_words(proof, proof_words).expect("the step prover's own proof is canonical"));
        }
    }
    Ok(slot)
}

/// An IVC run in progress over an assembly: `i` steps from `z0`, the accumulator
/// `U_i` with its witness, and the last step's assignment `w_i` (none before the first step).
pub struct LaneIvc<'a> {
    assembly: &'a LaneAssembly,
    setup: &'a LaneSetup,
    backend: &'a dyn Backend,
    z0: Vec<Fq>,
    zi: Vec<Fq>,
    i: u32,
    run: LaneRunState,
    last: Option<Pending>,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fixed_program: bool,
}

impl fmt::Debug for LaneIvc<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LaneIvc").field("i", &self.i).field("zi", &self.zi).field("run", &self.run).finish_non_exhaustive()
    }
}

impl<'a> LaneIvc<'a> {
    /// A run of no steps from `z0`. `setup` must be the assembly's, from [`LaneAssembly::to_ccs`]
    /// on [`LaneAssembly::layout`] under the package's profile, as
    /// [`LaneIvcKey::prover_setup`](crate::LaneIvcKey::prover_setup) gives it. This checks the
    /// profile first, then the shared assembly identity or the full layout and CCS, then the input
    /// slot's width and `z0`'s.
    pub fn start(assembly: &'a LaneAssembly, setup: &'a LaneSetup, backend: &'a dyn Backend, z0: &[Fq]) -> Result<LaneIvc<'a>, IvcError> {
        let (expected, found) = (assembly.profile(), setup.verifier_key().shape().profile());
        if found != expected {
            return Err(IvcError::Profile { expected, found });
        }
        if assembly.package().protocol() != setup.verifier_key().protocol() || !assembly.is_set_up_by(setup) {
            return Err(IvcError::ForeignSetup);
        }
        let zw = assembly.state_width();
        let (expected, found) = (slot_width(setup.verifier_key(), zw), assembly.package().inputs());
        if expected != found {
            return Err(IvcError::Slot { expected, found });
        }
        if z0.len() != zw {
            return Err(IvcError::StateWidth { expected: zw, found: z0.len() });
        }
        let run = LaneRunState::initial(setup, backend)?;
        Ok(LaneIvc {
            assembly,
            setup,
            backend,
            z0: z0.to_vec(),
            zi: z0.to_vec(),
            i: 0,
            run,
            last: None,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            fixed_program: false,
        })
    }

    /// Set the CPU for subsequent steps and compression, if the witness is CPU resident.
    pub fn use_cpu(&mut self, cpu: &'a Cpu) -> Result<(), IvcError> {
        self.run.witness().downcast_ref::<CpuWitness>().map_err(|e| IvcError::Prove(ProveError::Backend(e)))?;
        self.backend = cpu;
        Ok(())
    }

    /// The steps taken.
    pub fn steps(&self) -> u32 {
        self.i
    }

    /// `z_i`, the application's state after the steps taken.
    pub fn state(&self) -> &[Fq] {
        &self.zi
    }

    /// `w_i`, the last step's assignment without the padding, for the tests to compare with
    /// Lean's.
    #[cfg(test)]
    pub(crate) fn last_assignment(&self) -> Option<Assignment> {
        let shape = self.setup.verifier_key().shape();
        self.last.as_ref().map(|p| p.assignment(shape))
    }

    /// One step of the application on `z_i`, with its private inputs. A run takes at most `L`
    /// steps, and the step after them is refused first ([`IvcError::Full`]). The
    /// application's own errors come next, before any proving. On an error the run is as it was,
    /// so the caller may try other inputs or `finish`, except after [`IvcError::Package`].
    pub fn step(&mut self, private_inputs: &[Secret<Fq>]) -> Result<(), IvcError> {
        let setup: &'a LaneSetup = self.setup;
        let key = setup.verifier_key();
        let shape = key.shape();
        if self.i >= shape.max_folds() {
            return Err(IvcError::Full);
        }
        let (next, own, own_range) = run_block(self.assembly.block(), &self.zi, private_inputs)?;
        let running = self.run.accumulator().clone();
        let bundle = match &self.last {
            None => None,
            Some(p) => Some(prove_lane(setup, self.backend, &mut self.run, p.assignment(shape))?),
        };
        let fold = self.last.as_ref().zip(bundle.as_ref()).map(|(p, b)| (b.fresh(), &p.fprime[1..=2 * shape.state_width()], b.proof()));
        let states = [&self.z0[..], &self.zi, &next];
        let slot = input_slot(key, self.i, states, [running.digest(), self.run.accumulator().digest()], &running.words(), fold, key.proof_words())?;
        let package = self.assembly.package();
        let fprime = if self.i == 0 && std::env::var_os("PGL_INITIAL_PROGRAM").is_some() {
            let head = slot_head(shape.state_width());
            package.initial_assignment(&self.assembly.initial_program, &slot, head, head + 3 * self.z0.len())?
        } else {
            package.assignment(&slot)?
        };
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        {
            let head = slot_head(shape.state_width());
            self.fixed_program = self.i == 0
                && std::env::var_os("PGL_FIXED_COMMIT_TILES").is_some()
                && self
                    .assembly
                    .initial_program
                    .get()
                    .is_some_and(|plan| plan.covers_slot(&slot, 2 * shape.state_width(), head, head + 3 * self.z0.len()));
        }
        self.last = Some(Pending { fprime, own, own_range });
        self.zi = next;
        self.i += 1;
        Ok(())
    }

    /// The final proof of the steps taken, `None` after none (`LaneIVC.prove`): the last
    /// assignment's fold into `U_n`, then `U_n`, that assignment's input state, the fold's bundle
    /// and `U_{n+1}`'s witness up to the elements the assembly's columns reach.
    pub fn finish(mut self) -> Result<Option<LaneFinalProof>, IvcError> {
        let Some(p) = self.last.take() else { return Ok(None) };
        let setup = self.setup;
        let shape = setup.verifier_key().shape();
        let input_state = p.input_state(shape.state_width());
        let running = self.run.accumulator().clone();
        let bundle = prove_lane(setup, self.backend, &mut self.run, p.assignment(shape))?;
        let mut witness = self.run.into_rings()?;
        // The `m` rings' capacity would stay with the proof until it is dropped.
        witness.truncate(setup.live_elements());
        witness.shrink_to_fit();
        Ok(Some(LaneFinalProof { fold: LaneLastFold { running, input_state, bundle }, witness }))
    }

    /// The run as its compressed final proof takes it, `None` after no steps (DR-033, item 6): its
    /// setup and backend, its state at `U_n` with `U_n`'s witness and claims, and a copy of the last
    /// assignment `w_n`, which the compression does not fold: it is the last fresh instance.
    #[cfg(all(test, feature = "compress"))]
    pub(crate) fn last(&self) -> Option<(&'a LaneSetup, &'a dyn Backend, &LaneRunState, Assignment)> {
        let p = self.last.as_ref()?;
        Some((self.setup, self.backend, &self.run, p.assignment(self.setup.verifier_key().shape())))
    }
}

#[cfg(feature = "compress")]
pub(super) struct CompressRun<'r, 'a> {
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    assembly: &'a LaneAssembly,
    setup: &'a LaneSetup,
    backend: &'a dyn Backend,
    steps: u32,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fixed_program: bool,
    state: CompressState<'r>,
}

#[cfg(feature = "compress")]
enum CompressState<'r> {
    Borrowed {
        run: &'r LaneRunState,
        last: Option<&'r Pending>,
    },
    Owned {
        acc: Box<LaneAccumulator>,
        claims: SecretVec<pgl_arith::Rq>,
        witness: Option<Box<dyn ResidentWitness>>,
        last: Option<Assignment>,
    },
}

#[cfg(feature = "compress")]
impl<'r, 'a> CompressRun<'r, 'a> {
    pub(super) fn borrowed(ivc: &'r LaneIvc<'a>) -> Self {
        Self {
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            assembly: ivc.assembly,
            setup: ivc.setup,
            backend: ivc.backend,
            steps: ivc.i,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            fixed_program: ivc.fixed_program,
            state: CompressState::Borrowed { run: &ivc.run, last: ivc.last.as_ref() },
        }
    }

    pub(super) fn owned(ivc: LaneIvc<'a>) -> Self {
        let shape = ivc.setup.verifier_key().shape();
        let last = ivc.last.map(|pending| pending.assignment(shape));
        let (acc, witness, claims) = ivc.run.into_parts();
        Self {
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            assembly: ivc.assembly,
            setup: ivc.setup,
            backend: ivc.backend,
            steps: ivc.i,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            fixed_program: ivc.fixed_program,
            state: CompressState::Owned { acc: Box::new(acc), claims, witness: Some(witness), last },
        }
    }

    pub(super) fn steps(&self) -> u32 {
        self.steps
    }

    pub(super) fn fresh_context(&self) -> (&'a LaneSetup, &'a dyn Backend) {
        (self.setup, self.backend)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn fixed_tiles(&self) -> Option<&crate::folding::FixedTileSum> {
        if self.steps != 1 || !self.fixed_program {
            return None;
        }
        self.assembly.initial_program.get()?.fixed_tiles(self.setup)
    }

    pub(super) fn accumulator(&self) -> &LaneAccumulator {
        match &self.state {
            CompressState::Borrowed { run, .. } => run.accumulator(),
            CompressState::Owned { acc, .. } => acc,
        }
    }

    pub(super) fn claims(&self) -> &[Secret<pgl_arith::Rq>] {
        match &self.state {
            CompressState::Borrowed { run, .. } => run.claims(),
            CompressState::Owned { claims, .. } => claims,
        }
    }

    pub(super) fn take_assignment(&mut self) -> Option<Assignment> {
        match &mut self.state {
            CompressState::Borrowed { last, .. } => {
                let p = (*last)?;
                Some(p.assignment(self.setup.verifier_key().shape()))
            }
            CompressState::Owned { last, .. } => last.take(),
        }
    }

    pub(super) fn resident_witness(&self) -> &dyn ResidentWitness {
        match &self.state {
            CompressState::Borrowed { run, .. } => run.witness(),
            CompressState::Owned { witness, .. } => witness.as_deref().expect("resident witness not yet released"),
        }
    }

    pub(super) fn drop_resident_witness(&mut self) {
        if let CompressState::Owned { witness, .. } = &mut self.state {
            drop(witness.take());
        }
    }
}

/// `F'`'s input slot under `key`, for states of `zw` (`laneInSlot`): its head (two state hashes,
/// the key and `i`), `z0`, `z_i` and `z_{i+1}`, the running accumulator's words, the fresh
/// instance and the proof's words: 3,879 columns at v1 (read, `fprime_v1.json`, and Lean's
/// `laneInSlot_width_v1`).
pub(crate) fn slot_width(key: &LaneKey, zw: usize) -> usize {
    let s = key.shape();
    slot_head(s.state_width()) + 3 * zw + key.protocol().word_count(s) + s.kappa() * D + 2 * s.state_width() + key.proof_words()
}
