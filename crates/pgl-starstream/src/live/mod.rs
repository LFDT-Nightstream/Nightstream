//! Prove live Starstream transactions from public traces and verify their public boundaries.
//! Each application step constrains the memory ports on the same lane.
//! [`RunProof`] opens the final application state and a RAM commitment.
//! [`LiveProof`] and change openings disclose final RAM.

pub mod application;
mod change;
mod packages;
mod prove;
mod single;

pub use single::{RunFold, RunProof, RunProver, RunVerifier};

pub use change::{
    ChainProof, ChainTransaction, ChangeProver, ChangeStatement, ChangeVerifier, change_histories,
    change_openings, prove_change_chain,
};

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
pub use protogalattice::compress::{Engine, ProverOptions};
use protogalattice::backend::Backend;
use protogalattice::{
    AssemblyError, CompressedReject, Cpu, IvcError, JointMemoryError, JointMemoryShape,
    JointTransition, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, MemoryOperation, PackageError,
    RunStatement, verify_lane_ivc_compressed,
};

pub use protogalattice::{Fq, MemoryGeometry, OpSlot};

use crate::convert::joint::JointBlock;
use crate::transaction::{Boundaries, check_boundaries};
use crate::{ConvertError, Coroutine, Run, TransactionReject, TransactionStatement};

const SEED: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

#[derive(Debug)]
pub enum LiveError {
    PackageFile(PathBuf, String),
    Metadata(&'static str),
    Package(PackageError),
    Convert(ConvertError),
    Assembly(AssemblyError),
    Input(&'static str),
    Joint(JointMemoryError),
    Ivc(IvcError),
    Compression(CompressError),
    Transaction(TransactionReject),
    Standalone {
        run: usize,
        reason: CompressedReject,
    },
}

impl std::fmt::Display for LiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PackageFile(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Metadata(field) => write!(f, "invalid package field {field}"),
            Self::Input(reason) => f.write_str(reason),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for LiveError {}

/// The verifier supplies this independently for each program, in transaction order.
#[derive(Clone, Debug)]
pub struct RunStart {
    pub geometry: MemoryGeometry,
    pub rom: Vec<u32>,
    pub ram: Vec<u32>,
    pub initial: Vec<Fq>,
}

/// Public opening of the run's last state. The verifier supplies both initial memory
/// images and the initial application state, and uses the same ROM at the end.
#[derive(Clone, Debug)]
pub struct RunClaim {
    pub steps: u32,
    pub final_state: Vec<Fq>,
    pub final_ram: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct RunTimings {
    pub witness: Duration,
    pub ivc: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct SetupTimings {
    pub packages: Duration,
    pub wasm: Duration,
    pub interleaving: Duration,
    pub compression_key: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct ProveTimings {
    pub runs: Vec<RunTimings>,
    pub joint: Duration,
    pub standalone: Vec<Duration>,
}

#[derive(Clone, Debug, Default)]
pub struct VerifyTimings {
    pub joint: Duration,
    pub standalone: Vec<Duration>,
}

/// One claim per WASM instance, followed by the interleaving. If present, standalone
/// proofs are per-lane diagnostics in the same order.
#[derive(Clone, Debug)]
pub struct LiveProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub standalone: Vec<Vec<u8>>,
    pub timings: ProveTimings,
}

struct VerifierCircuit {
    key: LaneIvcKey,
    shape: JointMemoryShape,
    geometry: MemoryGeometry,
    names: Vec<String>,
}

struct ProverCircuit {
    inputs: Vec<u32>,
    assembly: LaneAssembly,
    setup: LaneSetup,
    variables: usize,
    app_in: Range<u32>,
    app_out: Range<u32>,
}

/// Verifier keys for the trusted WASM and interleaving applications.
pub struct CreateVerifier {
    wasm: Vec<VerifierCircuit>,
    interleaving: VerifierCircuit,
    pinned: VerificationKey,
}

/// Prover and verifier setups shared across creates using the same applications.
pub struct CreateContext {
    verifier: CreateVerifier,
    wasm: Vec<ProverCircuit>,
    interleaving: ProverCircuit,
    prover: ProverKey,
    commitment_key: protogalattice::SharedCommitmentKey,
    timings: SetupTimings,
    cpu: Cpu,
    /// Folds a run's steps, on the prover's engine.
    folding: Box<dyn Backend>,
    create_cpus: Option<[Cpu; 3]>,
}

struct Circuits<T> {
    wasm: Vec<T>,
    interleaving: T,
    timings: SetupTimings,
}

impl<T> Circuits<T> {
    fn load(
        fprime_dir: &Path,
        wasm: &[&Run],
        il_template: &Run,
        transition: JointTransition,
        finish: impl Fn(LaneAssembly, JointMemoryShape, Vec<u32>, &Run) -> T,
    ) -> Result<Self, LiveError> {
        let start = Instant::now();
        let package = packages::fprime(fprime_dir)?;
        let mut packages = start.elapsed();
        let mut apps = Vec::with_capacity(wasm.len() + 1);
        let mut data = Vec::with_capacity(wasm.len() + 1);
        let mut wasm_time = Duration::ZERO;
        let mut il_time = Duration::ZERO;
        for (index, template) in wasm.iter().copied().chain([il_template]).enumerate() {
            let start = Instant::now();
            if index < wasm.len()
                && wasm[..index]
                    .iter()
                    .any(|prior| prior.geometry == template.geometry && prior.rom == template.rom)
            {
                return Err(LiveError::Input(
                    "duplicate WASM program image and geometry",
                ));
            }
            let block = JointBlock::new(template, transition)?;
            apps.push((block.application, block.spans));
            data.push((block.shape, block.inputs, template));
            if index == wasm.len() {
                il_time = start.elapsed();
            } else {
                wasm_time += start.elapsed();
            }
        }
        let start = Instant::now();
        let assemblies = LaneAssembly::batch(package, apps).map_err(LiveError::Assembly)?;
        packages += start.elapsed();
        let mut entries = assemblies.into_iter().zip(data);
        let start = Instant::now();
        let (il, (shape, inputs, template)) = entries
            .next_back()
            .expect("the batch ends with the interleaving");
        let interleaving = finish(il, shape, inputs, template);
        il_time += start.elapsed();
        let start = Instant::now();
        let circuits = entries
            .map(|(assembly, (shape, inputs, template))| finish(assembly, shape, inputs, template))
            .collect();
        wasm_time += start.elapsed();
        let timings = SetupTimings {
            packages,
            wasm: wasm_time,
            interleaving: il_time,
            compression_key: Duration::ZERO,
        };
        Ok(Self {
            wasm: circuits,
            interleaving,
            timings,
        })
    }
}

/// Verified circuit relations and execution data ready for a shared commitment key.
/// Their source templates can be released before the public key is expanded.
pub struct CreateCircuits(Circuits<(VerifierCircuit, ProverCircuit)>);

impl CreateCircuits {
    /// Compile one circuit per distinct WASM geometry and ROM and one for interleaving.
    /// Each template must include its full padded ROM from the trusted program.
    /// Supply each WASM geometry and padded ROM pair exactly once. Duplicates return an error.
    pub fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        Self::load_with_transition(fprime_dir, wasm, il_template, JointTransition::Boundary)
    }

    fn load_with_transition(
        fprime_dir: &Path,
        wasm: &[&Run],
        il_template: &Run,
        transition: JointTransition,
    ) -> Result<Self, LiveError> {
        Circuits::load(
            fprime_dir,
            wasm,
            il_template,
            transition,
            ProverCircuit::build,
        )
        .map(Self)
    }

    /// [`Self::into_prover_with`] with the default [`ProverOptions`], and the same errors.
    pub fn into_prover(self) -> Result<CreateContext, LiveError> {
        self.into_prover_with(ProverOptions::default())
    }

    /// Set up the compression key for these circuits. Returns an error if the host cannot meet
    /// `options`, or if a circuit or the setup differs from the pinned key.
    pub fn into_prover_with(self, options: ProverOptions) -> Result<CreateContext, LiveError> {
        let Circuits {
            wasm,
            interleaving: (il_key, mut interleaving),
            mut timings,
        } = self.0;
        let (keys, mut wasm): (Vec<_>, Vec<_>) = wasm.into_iter().unzip();
        let verifier = CreateVerifier::from_keys(keys, il_key)?;
        let start = Instant::now();
        let (prover, key) = ProverKey::deferred_pinned(&SEED, verifier.pinned.blocks(), options)
            .map_err(LiveError::Compression)?;
        for circuit in wasm.iter_mut().chain(std::iter::once(&mut interleaving)) {
            if !circuit.setup.share_commitment_key(&key) {
                return Err(LiveError::Input(
                    "the WASM setup differs from the compression commitment key",
                ));
            }
        }
        if prover.verification_key() != &verifier.pinned {
            return Err(LiveError::Input(
                "the compression setup differs from the pinned verification key",
            ));
        }
        let folding = prover
            .engine()
            .folding_backend(Cpu::default())
            .map_err(LiveError::Compression)?;
        timings.compression_key = start.elapsed();
        Ok(CreateContext {
            verifier,
            wasm,
            interleaving,
            prover,
            commitment_key: key,
            timings,
            cpu: Cpu::default(),
            folding,
            create_cpus: {
                let threads = std::thread::available_parallelism().map_or(1, usize::from);
                (threads >= 3).then(|| {
                    let interleaving = threads.div_ceil(6);
                    let wasm = threads - interleaving;
                    [wasm.div_ceil(2), wasm / 2, interleaving]
                        .map(|n| Cpu::default().with_threads(n))
                })
            },
        })
    }
}

impl CreateContext {
    /// Load the lane F′ package and build joint circuits from the trusted application templates.
    /// Each template supplies its application's static relation, layout, names and padded ROM.
    /// Supply each WASM geometry and padded ROM pair exactly once. Duplicates return an error.
    pub fn load_sizes(
        fprime_dir: &Path,
        wasm: &[&Run],
        il_template: &Run,
    ) -> Result<Self, LiveError> {
        CreateCircuits::load(fprime_dir, wasm, il_template)?.into_prover()
    }

    /// Prepare the canonical CPU commitment key within one total byte budget. All WASM
    /// geometries and interleaving share the prefix, up to their largest live column count.
    /// Returns the retained payload bytes. Pass zero to release the prefix.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        self.commitment_key
            .prepare_evaluations(self.live_elements(), byte_budget)
    }

    /// Reserve the budget for the first operation that needs the shared NTT evaluation prefix.
    pub fn defer_commitment_key(&mut self, byte_budget: usize) {
        self.commitment_key
            .defer_evaluations(self.live_elements(), byte_budget);
    }

    fn live_elements(&self) -> usize {
        self.wasm
            .iter()
            .chain([&self.interleaving])
            .map(|c| c.setup.live_elements())
            .max()
            .unwrap_or(0)
    }

    /// Currently retained NTT-evaluation payload bytes, shared by all attached geometries.
    pub fn prepared_commitment_key_bytes(&self) -> usize {
        self.commitment_key.prepared_evaluation_bytes()
    }

    /// One entry for each WASM circuit that uses the shared public polynomial, in load order.
    pub fn shared_wasm_key_coverage(&self) -> Vec<protogalattice::SharedKeyCoverage> {
        self.wasm
            .iter()
            .filter_map(|c| c.setup.shared_key_coverage())
            .collect()
    }

    /// The interleaving geometry's coverage of the same public key.
    pub fn shared_interleaving_key_coverage(&self) -> Option<protogalattice::SharedKeyCoverage> {
        self.interleaving.setup.shared_key_coverage()
    }

    pub fn setup_timings(&self) -> &SetupTimings {
        &self.timings
    }

    pub fn verifier(&self) -> &CreateVerifier {
        &self.verifier
    }

    pub fn verify(
        &self,
        statement: &TransactionStatement,
        wasm: &[(Coroutine, RunStart)],
        interleaving: &RunStart,
        proof: &LiveProof,
    ) -> Result<VerifyTimings, LiveError> {
        self.verifier.verify(statement, wasm, interleaving, proof)
    }
}

fn operation(g: MemoryGeometry, slot: &OpSlot) -> Result<MemoryOperation, LiveError> {
    if slot.pad {
        return Ok(MemoryOperation::Pad);
    }
    let local =
        usize::try_from(slot.addr).map_err(|_| LiveError::Input("invalid memory address"))?;
    let limit = if slot.is_ram { g.mu } else { g.r };
    if local >= 1 << limit {
        return Err(LiveError::Input("operation address exceeds its bank"));
    }
    let address = if slot.is_ram {
        (1 << g.r) + local
    } else {
        local
    };
    if slot.is_write {
        if !slot.is_ram {
            return Err(LiveError::Input("store to ROM"));
        }
        let value =
            u32::try_from(slot.vw).map_err(|_| LiveError::Input("store exceeds 32 bits"))?;
        Ok(MemoryOperation::Store { address, value })
    } else {
        Ok(MemoryOperation::Read { address })
    }
}

impl ProverCircuit {
    fn build(
        assembly: LaneAssembly,
        shape: JointMemoryShape,
        inputs: Vec<u32>,
        template: &Run,
    ) -> (VerifierCircuit, Self) {
        let execution = assembly.clone();
        let verifier = VerifierCircuit::new(assembly, shape, template);
        let setup = verifier.key.prover_setup();
        let prover = ProverCircuit {
            inputs,
            assembly: execution,
            setup,
            variables: template.variables,
            app_in: template.app_in.clone(),
            app_out: template.app_out.clone(),
        };
        (verifier, prover)
    }

    fn check_export_layout(&self, verifier: &VerifierCircuit, run: &Run) -> Result<(), LiveError> {
        if run.rom != verifier.shape.rom()
            || run.geometry != verifier.geometry
            || run.app_in != self.app_in
            || run.app_out != self.app_out
            || run.variables != self.variables
        {
            return Err(LiveError::Input(
                "the live witness layout differs from the trusted application",
            ));
        }
        if run.statement.steps != run.steps.len() as u64 || run.ops.len() != run.steps.len() {
            return Err(LiveError::Input("a run has a different step count"));
        }
        Ok(())
    }
}

struct Registered<'a> {
    boundaries: Boundaries<'a>,
    key: &'a LaneIvcKey,
    steps: u32,
    initial: [Fq; 4],
    terminal: [Fq; 4],
}

impl Registered<'_> {
    fn statement(&self) -> RunStatement<'_> {
        RunStatement {
            key: self.key,
            steps: self.steps,
            z0: &self.initial,
            zn: &self.terminal,
        }
    }
}

impl VerifierCircuit {
    fn new(assembly: LaneAssembly, shape: JointMemoryShape, template: &Run) -> Self {
        Self {
            key: LaneIvcKey::new(assembly, SEED),
            shape,
            geometry: template.geometry,
            names: template.state.clone(),
        }
    }

    fn check_count(&self, steps: usize) -> Result<u32, LiveError> {
        check_batch_count(self.geometry, steps)?;
        if steps > self.key.lane_key().shape().max_folds() as usize {
            return Err(LiveError::Input("invalid joint run length"));
        }
        Ok(steps as u32)
    }

    fn check_program(&self, start: &RunStart) -> Result<(), LiveError> {
        if start.geometry != self.geometry {
            return Err(LiveError::Input(
                "program geometry differs from trusted circuit",
            ));
        }
        if start.rom != self.shape.rom() {
            return Err(LiveError::Input("program ROM differs from trusted circuit"));
        }
        Ok(())
    }

    fn register<'a>(
        &'a self,
        start: &'a RunStart,
        claim: &'a RunClaim,
    ) -> Result<Registered<'a>, LiveError> {
        self.check_count(claim.steps as usize)?;
        self.check_program(start)?;
        Ok(Registered {
            boundaries: Boundaries {
                names: &self.names,
                initial: &start.initial,
                terminal: &claim.final_state,
            },
            key: &self.key,
            steps: claim.steps,
            initial: self
                .shape
                .root(&start.ram, &start.initial)
                .map_err(LiveError::Joint)?,
            terminal: self
                .shape
                .root(&claim.final_ram, &claim.final_state)
                .map_err(LiveError::Joint)?,
        })
    }
}

fn check_batch_count(geometry: MemoryGeometry, steps: usize) -> Result<(), LiveError> {
    if !(1..=geometry.n.saturating_mul(geometry.s_max)).contains(&steps)
        || !steps.is_multiple_of(geometry.n)
    {
        return Err(LiveError::Input("invalid joint run length"));
    }
    Ok(())
}

/// Reject a joint proof header inconsistent with the ledger's registered step counts.
pub fn check_joint_kind(steps: impl Iterator<Item = u32>, bytes: &[u8]) -> Result<(), LiveError> {
    let mut non_empty = false;
    let mut all_one = true;
    for n in steps {
        if n == 0 {
            return Err(LiveError::Input("invalid joint run length"));
        }
        non_empty = true;
        if n != 1 {
            all_one = false;
        }
    }
    if !non_empty {
        return Err(LiveError::Input("invalid joint run length"));
    }
    let kind = if all_one { 17u8 } else { 15u8 };
    let valid = matches!(bytes.get(..5), Some([b'P', b'G', b'L', k, 1 | 2]) if *k == kind);
    if !valid {
        return Err(LiveError::Input(
            "compression kind differs from the joint step counts",
        ));
    }
    Ok(())
}

impl CreateVerifier {
    fn from_keys(
        wasm: Vec<VerifierCircuit>,
        interleaving: VerifierCircuit,
    ) -> Result<Self, LiveError> {
        let blocks = interleaving.key.lane_key().shape().m();
        if wasm
            .iter()
            .chain([&interleaving])
            .any(|c| c.key.lane_key().shape().m() != blocks)
        {
            return Err(LiveError::Input("the circuits have different key sizes"));
        }
        let pinned = VerificationKey::new(&SEED, blocks).map_err(LiveError::Compression)?;
        Ok(Self {
            wasm,
            interleaving,
            pinned,
        })
    }

    fn wasm_index(&self, geometry: &MemoryGeometry, rom: &[u32]) -> Result<usize, LiveError> {
        self.wasm
            .iter()
            .position(|c| c.geometry == *geometry && c.shape.rom() == rom)
            .ok_or(LiveError::Input(
                "the WASM program image and geometry have no trusted circuit",
            ))
    }

    /// Build verifier keys from trusted templates and their exact padded ROM images.
    /// This does not commit an Akita prover key.
    /// Supply each WASM geometry and padded ROM pair exactly once. Duplicates return an error.
    pub fn load_sizes(
        fprime_dir: &Path,
        wasm: &[&Run],
        il_template: &Run,
    ) -> Result<Self, LiveError> {
        Self::load_with_transition(fprime_dir, wasm, il_template, JointTransition::Boundary)
    }

    fn load_with_transition(
        fprime_dir: &Path,
        wasm: &[&Run],
        il_template: &Run,
        transition: JointTransition,
    ) -> Result<Self, LiveError> {
        let circuits = Circuits::load(
            fprime_dir,
            wasm,
            il_template,
            transition,
            |assembly, shape, _, template| VerifierCircuit::new(assembly, shape, template),
        )?;
        Self::from_keys(circuits.wasm, circuits.interleaving)
    }

    fn register_runs<'a>(
        &'a self,
        wasm: impl ExactSizeIterator<Item = &'a RunStart>,
        interleaving: &'a RunStart,
        claims: &'a [RunClaim],
    ) -> Result<Vec<Registered<'a>>, LiveError> {
        let Some((last, claims)) = claims.split_last() else {
            return Err(LiveError::Input("missing interleaving claim"));
        };
        if claims.len() != wasm.len() {
            return Err(LiveError::Input(
                "the claim count differs from the number of runs",
            ));
        }
        let mut runs = Vec::with_capacity(wasm.len() + 1);
        for (start, claim) in wasm.zip(claims) {
            let i = self.wasm_index(&start.geometry, &start.rom)?;
            runs.push(self.wasm[i].register(start, claim)?);
        }
        runs.push(self.interleaving.register(interleaving, last)?);
        Ok(runs)
    }

    fn verify_joint(&self, runs: &[Registered<'_>], joint: &[u8]) -> Result<(), LiveError> {
        check_joint_kind(runs.iter().map(|run| run.steps), joint)?;
        let statements = runs.iter().map(Registered::statement).collect::<Vec<_>>();
        verify_lane_ivc_compressed(&self.pinned, &statements, joint)
            .map_err(|reject| LiveError::Transaction(TransactionReject::Proof(reject)))
    }

    /// Check the joint proof, including the transaction commitment and terminal states. If
    /// standalone proofs are present, verify one for each IVC run against the same public claim.
    pub fn verify(
        &self,
        statement: &TransactionStatement,
        wasm: &[(Coroutine, RunStart)],
        interleaving: &RunStart,
        proof: &LiveProof,
    ) -> Result<VerifyTimings, LiveError> {
        let time = Instant::now();
        if !proof.standalone.is_empty() && proof.standalone.len() != proof.runs.len() {
            return Err(LiveError::Input(
                "the proof count differs from the transaction's runs",
            ));
        }
        let runs = self.register_runs(
            wasm.iter().map(|(_, start)| start),
            interleaving,
            &proof.runs,
        )?;
        check_boundaries(
            statement,
            wasm.iter()
                .zip(&runs)
                .map(|((id, _), run)| (*id, run.boundaries)),
            runs[wasm.len()].boundaries,
        )
        .map_err(LiveError::Transaction)?;
        self.verify_joint(&runs, &proof.joint)?;
        let mut timings = VerifyTimings {
            joint: time.elapsed(),
            standalone: Vec::new(),
        };
        for (i, (run, bytes)) in runs.iter().zip(&proof.standalone).enumerate() {
            let time = Instant::now();
            let statement = run.statement();
            check_joint_kind(std::iter::once(statement.steps), bytes)?;
            verify_lane_ivc_compressed(&self.pinned, &[statement], bytes)
                .map_err(|reason| LiveError::Standalone { run: i, reason })?;
            timings.standalone.push(time.elapsed());
        }
        Ok(timings)
    }
}

#[cfg(test)]
mod tests {
    use super::check_joint_kind;

    #[test]
    fn only_one_encoding_matches_the_registered_lengths() {
        for lengths in [[1, 1, 1], [2, 1, 1], [1, 64, 1], [1, 1, 2]] {
            let expected = if lengths == [1, 1, 1] { 17 } else { 15 };
            for version in [0u8, 1, 2, 3] {
                for kind in [15u8, 16, 17] {
                    let header = [b'P', b'G', b'L', kind, version];
                    assert_eq!(
                        check_joint_kind(lengths.into_iter(), &header).is_ok(),
                        kind == expected && matches!(version, 1 | 2),
                        "lengths={lengths:?} kind={kind} version={version}"
                    );
                }
            }
        }
        assert!(check_joint_kind(std::iter::empty(), b"PGL\x11\x01").is_err());
        assert!(check_joint_kind(std::iter::empty(), b"PGL\x0f\x02").is_err());
        assert!(check_joint_kind([0].into_iter(), b"PGL\x0f\x01").is_err());
        assert!(check_joint_kind([1, 0].into_iter(), b"PGL\x0f\x02").is_err());
        for trunc in 0..5 {
            assert!(check_joint_kind([1].into_iter(), &b"PGL\x11\x01"[..trunc]).is_err());
        }
    }
}
