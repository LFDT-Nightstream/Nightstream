//! Prove and verify ordered executions with DR-041. Each execution supplies its own
//! initial memory and application state and commits to its terminal RAM.

pub mod application;
mod packages;
mod prove;
mod verify;

pub use prove::{CapturedTransaction, Transaction, TransactionRun};
pub use verify::Statement;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{
    AssemblyError, Cpu, IvcError, JointMemoryError, JointMemoryShape, LaneAssembly, LaneIvc,
    LaneIvcKey, LaneSetup, MemoryOperation, PackageError, RunStatement, verify_lane_ivc_compressed,
};

pub use protogalattice::{Fq, MemoryGeometry, OpSlot};

use crate::convert::joint::{INDEX_BITS, JointBlock};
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

/// Terminal application state and RAM commitment for one lane of one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunClaim {
    pub steps: u32,
    pub final_state: Vec<Fq>,
    pub memory: [Fq; 4],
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
}

#[derive(Clone, Debug, Default)]
pub struct VerifyTimings {
    pub joint: Duration,
}

/// One joint argument and its claims in transaction order, WASM runs before interleaving.
#[derive(Clone, Debug)]
pub struct TransactionProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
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
    app_aux: Range<u32>,
    op_slots: Range<u32>,
}

/// Verifier keys for the trusted WASM and interleaving applications.
pub struct TransactionVerifier {
    wasm: Vec<VerifierCircuit>,
    interleaving: VerifierCircuit,
    pinned: VerificationKey,
}

/// Prover and verifier setups shared across transactions using the same applications.
pub struct TransactionProver {
    verifier: TransactionVerifier,
    wasm: Vec<ProverCircuit>,
    interleaving: ProverCircuit,
    compression_key: ProverKey,
    commitment_key: protogalattice::SharedCommitmentKey,
    timings: SetupTimings,
    cpu: Cpu,
    cpus_by_thread_count: Vec<Cpu>,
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
            let block = JointBlock::new(template)?;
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

impl TransactionProver {
    /// Load DR-041 prover and verifier keys from trusted WASM and interleaving templates.
    /// Supply the application's relation, layout, names and padded ROM. Register each
    /// WASM geometry and padded ROM pair once. Invalid templates, duplicates or
    /// incompatible keys return an error.
    ///
    /// Each push supplies one complete execution in the same lane order and programs.
    /// Claims are grouped by execution, with interleaving last.
    pub fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        let Circuits {
            wasm,
            interleaving: (il_key, mut interleaving),
            mut timings,
        } = Circuits::load(fprime_dir, wasm, il_template, ProverCircuit::build)?;
        let (keys, mut wasm): (Vec<_>, Vec<_>) = wasm.into_iter().unzip();
        let verifier = TransactionVerifier::from_keys(keys, il_key)?;
        let start = Instant::now();
        let (compression_key, key) = ProverKey::deferred_pinned(&SEED, verifier.pinned.blocks())
            .map_err(LiveError::Compression)?;
        for circuit in wasm.iter_mut().chain(std::iter::once(&mut interleaving)) {
            if !circuit.setup.share_commitment_key(&key) {
                return Err(LiveError::Input(
                    "the WASM setup differs from the compression commitment key",
                ));
            }
        }
        if compression_key.verification_key() != &verifier.pinned {
            return Err(LiveError::Input(
                "the compression setup differs from the pinned verification key",
            ));
        }
        timings.compression_key = start.elapsed();
        Ok(TransactionProver {
            verifier,
            wasm,
            interleaving,
            compression_key,
            commitment_key: key,
            timings,
            cpu: Cpu::default(),
            cpus_by_thread_count: (1..=std::thread::available_parallelism().map_or(1, usize::from))
                .map(|threads| Cpu::default().with_threads(threads))
                .collect(),
        })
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

    pub fn verifier(&self) -> &TransactionVerifier {
        &self.verifier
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
            app_aux: template.app_aux.clone(),
            op_slots: template.op_slots.clone(),
        };
        (verifier, prover)
    }

    fn check_export_layout(&self, verifier: &VerifierCircuit, run: &Run) -> Result<(), LiveError> {
        if run.rom != verifier.shape.rom()
            || run.geometry != verifier.geometry
            || run.app_in != self.app_in
            || run.app_out != self.app_out
            || run.app_aux != self.app_aux
            || run.op_slots != self.op_slots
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

impl VerifierCircuit {
    fn new(assembly: LaneAssembly, shape: JointMemoryShape, template: &Run) -> Self {
        Self {
            key: LaneIvcKey::new(assembly, SEED),
            shape,
            geometry: template.geometry,
            names: template.state.clone(),
        }
    }

    fn next_count(&self, previous: u32, steps: usize) -> Result<u32, LiveError> {
        let n = self.geometry.n;
        let limit = self.key.lane_key().shape().max_folds().min(1 << INDEX_BITS);
        if n == 0
            || steps == 0
            || !steps.is_multiple_of(n)
            || steps > n.saturating_mul(self.geometry.s_max)
            || steps > limit.saturating_sub(previous) as usize
        {
            return Err(LiveError::Input("invalid joint run length"));
        }
        Ok(previous + steps as u32)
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

    fn initial(&self, ram: &[u32], state: &[Fq]) -> Result<Root, LiveError> {
        self.shape
            .committed_root(ram, state)
            .map_err(LiveError::Joint)
    }

    fn terminal(&self, claim: &RunClaim) -> Result<Root, LiveError> {
        self.shape
            .root_from_commitment(claim.memory, &claim.final_state)
            .map_err(LiveError::Joint)
    }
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

impl TransactionVerifier {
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

    /// Load DR-041 verifier keys from trusted WASM and interleaving templates.
    /// Register each WASM geometry and padded ROM pair once. Invalid templates,
    /// duplicates or incompatible keys return an error.
    pub fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        let circuits = Circuits::load(
            fprime_dir,
            wasm,
            il_template,
            |assembly, shape, _, template| VerifierCircuit::new(assembly, shape, template),
        )?;
        Self::from_keys(circuits.wasm, circuits.interleaving)
    }

    fn circuit(&self, program: usize) -> Result<&VerifierCircuit, LiveError> {
        if program == self.wasm.len() {
            Ok(&self.interleaving)
        } else {
            self.wasm
                .get(program)
                .ok_or(LiveError::Input("unregistered program"))
        }
    }
}

type Root = [Fq; 4];
const ZERO: Root = [Fq::ZERO; 4];

#[cfg(test)]
#[path = "../../tests/unit/create_history.rs"]
mod create_history;

#[cfg(test)]
mod tests {
    use super::check_joint_kind;
    use super::prove::{lane_threads, new_folds};

    #[test]
    fn only_the_first_step_of_an_empty_lane_skips_folding() {
        assert_eq!(new_folds(0, 1), 0);
        assert_eq!(new_folds(0, 8), 7);
        assert_eq!(new_folds(1, 1), 1);
        assert_eq!(new_folds(8, 8), 8);
    }

    #[test]
    fn extra_threads_follow_pending_folds() {
        assert_eq!(lane_threads(30, &[15]), [30]);
        assert_eq!(lane_threads(30, &[3; 5]), [6; 5]);
        assert_eq!(lane_threads(18, &[1, 7]), [3, 15]);
        assert_eq!(lane_threads(18, &[7, 1]), [15, 3]);
    }

    #[test]
    fn each_parallel_batch_uses_the_available_threads_once() {
        for threads in 1..=64 {
            for lanes in 1..=threads {
                let mut uneven = vec![1; lanes];
                uneven[lanes - 1] = 64;
                let counts = lane_threads(threads, &uneven);
                assert_eq!(counts.len(), lanes);
                assert!(counts.iter().all(|&n| n > 0));
                assert_eq!(counts.iter().sum::<usize>(), threads);
            }
        }
    }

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
