//! Prove a live WASM transaction and verify it against the ledger's statement and programs.
//! Load the geometry packages and circuit templates from trusted local sources before accepting
//! a proof. The templates need only the static circuit and state layout of a [`Run`]. Each run is
//! DR-037's whole memory run, two IVC runs: its step run and its one-step close (Lean's
//! `RunWire.statements`).

mod packages;
mod pieces;
pub use pieces::PiecewiseProof;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{
    AssemblyError, CompressedReject, Cpu, IvcError, IvcRun, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, MemoryError, Package, PackageError, Secret,
    WholeRunClaim, claim_digest, compress_lane_ivc, verify_lane_ivc_compressed,
};

pub use protogalattice::{Fq, MemoryGeometry, MemoryPlan, OpSlot, ScanSlot};

use crate::{Block, ConvertError, Coroutine, Run, TransactionReject, TransactionRun, TransactionRuns, TransactionStatement, prove_transaction, verify_transaction};

const SEED: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];

#[derive(Debug)]
pub enum LiveError {
    PackageFile(PathBuf, String),
    Metadata(&'static str),
    Package(PackageError),
    Convert(ConvertError),
    Assembly(AssemblyError),
    Input(&'static str),
    Memory(MemoryError),
    Ivc(IvcError),
    Compression(CompressError),
    Transaction(TransactionReject),
    Standalone { run: usize, reason: CompressedReject },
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
    pub plan: MemoryPlan,
    pub initial: Vec<Fq>,
}

/// A run's public claim (Lean's `RunWire.Claim`): its step run's steps and endpoints, and its final
/// state, timestamp and memory root. The close's statement is the verifier's: one step from `zn` to
/// the claim digest of the final state, timestamp, root and the plan's `D_init`.
#[derive(Clone, Debug)]
pub struct RunClaim {
    pub steps: u32,
    pub z0: [Fq; 4],
    pub zn: [Fq; 4],
    pub final_state: Vec<Fq>,
    pub final_ts: Fq,
    pub final_root: [Fq; 4],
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

/// Public claims and proof bytes, WASM runs first and the interleaving last. A standalone proof
/// is one an IVC run, each run's step run then its close. Timings are local.
#[derive(Clone, Debug)]
pub struct LiveProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub standalone: Vec<Vec<u8>>,
    pub timings: ProveTimings,
}

struct VerifierCircuit {
    key: LaneIvcKey,
    close_key: LaneIvcKey,
    n: usize,
    geometry: MemoryGeometry,
    names: Vec<String>,
}

struct ProverCircuit {
    inputs: crate::convert::InputColumns,
    assembly: LaneAssembly,
    setup: LaneSetup,
    close: LaneAssembly,
    close_setup: LaneSetup,
    variables: usize,
    app_in: Range<u32>,
    app_out: Range<u32>,
}

/// A run's assemblies on `F'`: the step block joined to the application's cells, and the close.
struct Assemblies {
    step: LaneAssembly,
    close: LaneAssembly,
}

fn circuit(fprime: Package, memory: packages::MemoryPackage, template: &Run) -> Result<(Block, Assemblies), LiveError> {
    if template.geometry != memory.geometry
        || template.state.len() != memory.width
        || template.app_in.len() != memory.width
        || template.app_out.len() != memory.width
    {
        return Err(LiveError::Input("the trusted application state or geometry differs from the memory package"));
    }
    let variables = template.variables;
    let valid = |r: &Range<u32>| r.start <= r.end && r.end as usize <= variables;
    if u32::try_from(variables).is_err()
        || template.declared_boolean.len() != variables
        || ![&template.app_in, &template.app_out, &template.app_aux, &template.op_slots]
            .into_iter()
            .all(valid)
        || Some(template.op_slots.len()) != template.geometry.b_ops.checked_mul(template.op_words)
        || template
            .rows
            .iter()
            .flat_map(|row| [&row.a, &row.b, &row.c])
            .flat_map(|form| &form.terms)
            .any(|&(v, _)| v as usize >= variables)
    {
        return Err(LiveError::Input("the circuit contains an invalid variable index or range"));
    }
    let block = Block::new(template).map_err(LiveError::Convert)?;
    let joined = block.join(memory.step, memory.n).map_err(LiveError::Convert)?;
    let spans = joined.spans(block.spans());
    let close_spans = memory.close.spans().to_vec();
    let close = LaneAssembly::new(fprime.clone(), memory.close, &close_spans).map_err(LiveError::Assembly)?;
    let step = LaneAssembly::new(fprime, joined, &spans).map_err(LiveError::Assembly)?;
    Ok((block, Assemblies { step, close }))
}

/// A trusted WASM relation and its matching Lean memory packages. `pgl-memory-run` writes the step
/// block to `dir/step/step_<name>.json` with its steps an IVC step and the close block to
/// `dir/close/close_<name>.json`.
pub struct WasmPackage<'a> {
    pub name: &'a str,
    pub dir: &'a Path,
    pub template: &'a Run,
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
        wasm: &[WasmPackage<'_>],
        interleaving_dir: &Path,
        il_template: &Run,
        finish: impl Fn(Block, Assemblies, &Run, usize) -> T,
    ) -> Result<Self, LiveError> {
        let start = Instant::now();
        let package = packages::fprime(fprime_dir)?;
        let mut packages = start.elapsed();
        let mut build = |dir: &Path, name: &str, template: &Run| -> Result<(T, Duration), LiveError> {
            let start = Instant::now();
            let memory = packages::memory(dir, name)?;
            packages += start.elapsed();
            let start = Instant::now();
            let n = memory.n;
            let (block, assemblies) = circuit(package.clone(), memory, template)?;
            let result = finish(block, assemblies, template, n);
            Ok((result, start.elapsed()))
        };
        let mut circuits = Vec::with_capacity(wasm.len());
        let mut wasm_time = Duration::ZERO;
        for (i, spec) in wasm.iter().enumerate() {
            if wasm[..i].iter().any(|prior| prior.template.geometry == spec.template.geometry) {
                return Err(LiveError::Input("two WASM circuit templates have the same geometry"));
            }
            let (circuit, time) = build(spec.dir, spec.name, spec.template)?;
            circuits.push(circuit);
            wasm_time += time;
        }
        let (interleaving, il_time) = build(interleaving_dir, "interleaving", il_template)?;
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
    pub fn load(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Run) -> Result<Self, LiveError> {
        let build = |block: Block, assemblies: Assemblies, template: &Run, n| {
            let mut execution = assemblies.step.clone_for_execution();
            let mut close = assemblies.close.clone_for_execution();
            let verifier = VerifierCircuit::new(assemblies, template, n);
            let (setup, close_setup) = (verifier.key.prover_setup(), verifier.close_key.prover_setup());
            execution.share_execution_rows(&setup);
            close.share_execution_rows(&close_setup);
            let prover = ProverCircuit {
                inputs: block.into_input_columns(),
                assembly: execution,
                setup,
                close,
                close_setup,
                variables: template.variables,
                app_in: template.app_in.clone(),
                app_out: template.app_out.clone(),
            };
            (verifier, prover)
        };
        Circuits::load(fprime_dir, wasm, interleaving_dir, il_template, build).map(Self)
    }

    pub fn into_prover(self) -> Result<CreateContext, LiveError> {
        let Circuits {
            wasm,
            interleaving: (il_key, mut interleaving),
            mut timings,
        } = self.0;
        let (keys, mut wasm): (Vec<_>, Vec<_>) = wasm.into_iter().unzip();
        let verifier = CreateVerifier::from_keys(keys, il_key)?;
        let start = Instant::now();
        let (prover, key) = ProverKey::deferred_pinned(&SEED, verifier.pinned.blocks()).map_err(LiveError::Compression)?;
        for circuit in wasm.iter_mut().chain(std::iter::once(&mut interleaving)) {
            if !circuit.setup.share_commitment_key(&key) || !circuit.close_setup.share_commitment_key(&key) {
                return Err(LiveError::Input("the WASM setup differs from the compression commitment key"));
            }
        }
        if prover.verification_key() != &verifier.pinned {
            return Err(LiveError::Input("the compression setup differs from the pinned verification key"));
        }
        timings.compression_key = start.elapsed();
        Ok(CreateContext {
            verifier,
            wasm,
            interleaving,
            prover,
            commitment_key: key,
            timings,
            cpu: Cpu::default(),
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
    /// Load the lane F′ package and the selected memory packages from their emitter directories.
    /// Each template supplies its application's static relation, variable layout, and column names.
    pub fn load_sizes(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Run) -> Result<Self, LiveError> {
        CreateCircuits::load(fprime_dir, wasm, interleaving_dir, il_template)?.into_prover()
    }

    /// Load the trusted circuits with the shared public key, as in [`Self::load_sizes`].
    pub fn load_sizes_with_shared_wasm_key(
        fprime_dir: &Path,
        wasm: &[WasmPackage<'_>],
        interleaving_dir: &Path,
        il_template: &Run,
    ) -> Result<Self, LiveError> {
        Self::load_sizes(fprime_dir, wasm, interleaving_dir, il_template)
    }

    /// Prepare the canonical CPU commitment key within one total byte budget. All WASM
    /// geometries and interleaving share the prefix, up to their largest live column count.
    /// Returns the retained payload bytes. Pass zero to release the prefix.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        self.commitment_key.prepare_evaluations(self.live_elements(), byte_budget)
    }

    /// Reserve the budget for the first operation that needs the shared NTT evaluation prefix.
    pub fn defer_commitment_key(&mut self, byte_budget: usize) {
        self.commitment_key.defer_evaluations(self.live_elements(), byte_budget);
    }

    /// The most live elements of any setup, a step's or a close's.
    fn live_elements(&self) -> usize {
        self.wasm.iter().chain([&self.interleaving]).map(|c| c.setup.live_elements().max(c.close_setup.live_elements())).max().unwrap_or(0)
    }

    /// Currently retained NTT-evaluation payload bytes, shared by all attached geometries.
    pub fn prepared_commitment_key_bytes(&self) -> usize {
        self.commitment_key.prepared_evaluation_bytes()
    }

    /// One entry for each WASM geometry that uses the shared public polynomial, in load order.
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

    /// Prove all WASM runs in order and then the interleaving in one argument, each run's step run
    /// then its close. The live runs supply witnesses, program images, state boundaries and memory
    /// operations. Set `standalone` to measure a separate compression of each of the same IVC runs.
    pub fn prove(&self, wasm: &[(Coroutine, Run)], interleaving: &Run, standalone: bool) -> Result<LiveProof, LiveError> {
        self.prove_format(wasm, interleaving, CreateFormat::Whole { standalone }).map(|(proof, _)| proof)
    }

    fn prove_format(&self, wasm: &[(Coroutine, Run)], interleaving: &Run, format: CreateFormat) -> Result<(LiveProof, Vec<[Fq; 4]>), LiveError> {
        let linked = matches!(format, CreateFormat::Linked);
        let mut midpoints = Vec::with_capacity(if linked { 2 } else { 0 });
        let mut timings = ProveTimings::default();
        let mut runs = Vec::with_capacity(2 * wasm.len() + 2 + midpoints.capacity());
        let mut claims = Vec::with_capacity(wasm.len() + 1);
        let inputs = wasm
            .iter()
            .map(|(_, run)| {
                let i = self.verifier.wasm_index(&run.geometry)?;
                Ok((&self.wasm[i], &self.verifier.wasm[i], run, linked))
            })
            .chain([Ok((
                &self.interleaving,
                &self.verifier.interleaving,
                interleaving,
                false,
            ))])
            .collect::<Result<Vec<_>, LiveError>>()?;
        let completed = if let (Some(cpus), [_, _, _]) = (&self.create_cpus, inputs.as_slice()) {
            std::thread::scope(|scope| {
                let handles: Vec<_> = inputs
                    .iter()
                    .zip(cpus)
                    .map(|(&(circuit, verifier, run, split), cpu)| {
                        scope.spawn(move || {
                            let (mut first, mut ivc, mut close, claim, phases) = circuit.prove(verifier, cpu, run, split)?;
                            if let Some(piece) = &mut first {
                                piece.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            }
                            ivc.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            close.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            Ok((verifier, first, ivc, close, claim, phases))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|worker| worker.join().expect("live proving thread panicked"))
                    .collect::<Result<Vec<_>, LiveError>>()
            })?
        } else {
            inputs
                .into_iter()
                .map(|(circuit, verifier, run, split)| {
                    let (first, ivc, close, claim, phases) = circuit.prove(verifier, &self.cpu, run, split)?;
                    Ok((verifier, first, ivc, close, claim, phases))
                })
                .collect::<Result<_, LiveError>>()?
        };
        for (verifier, first, ivc, close, claim, phases) in completed {
            if let Some(first) = first {
                midpoints.push(first.state().try_into().map_err(|_| LiveError::Input("the IVC state has the wrong width"))?);
                runs.push((&verifier.key, first));
            }
            runs.push((&verifier.key, ivc));
            runs.push((&verifier.close_key, close));
            claims.push(claim);
            timings.runs.push(phases);
        }
        if std::env::var_os("PGL_LIVE_INPUT_PROFILE").is_some() {
            for (i, run) in timings.runs.iter().enumerate() {
                eprintln!("LIVE_INPUT run={i} memory_and_inputs_us={} ivc_us={}", run.witness.as_micros(), run.ivc.as_micros());
            }
        }
        if !matches!(format, CreateFormat::Whole { standalone: true }) && std::env::var_os("PGL_CONSUME_RUNS").is_some() {
            let start = Instant::now();
            let joint = protogalattice::compress_finished_runs(&self.prover, runs).map_err(LiveError::Compression)?.to_bytes();
            timings.joint = start.elapsed();
            return Ok((LiveProof { joint, runs: claims, standalone: Vec::new(), timings }, midpoints));
        }
        let pairs: Vec<_> = runs.iter().map(|(key, ivc)| (*key, ivc)).collect();
        let start = Instant::now();
        let joint = prove_transaction(&self.prover, &pairs).map_err(LiveError::Compression)?;
        timings.joint = start.elapsed();
        let mut proofs = Vec::new();
        if matches!(format, CreateFormat::Whole { standalone: true }) {
            for run in &pairs {
                let start = Instant::now();
                proofs.push(
                    compress_lane_ivc(&self.prover, std::slice::from_ref(run))
                        .map_err(LiveError::Compression)?
                        .to_bytes(),
                );
                timings.standalone.push(start.elapsed());
            }
        }
        Ok((LiveProof {
            joint,
            runs: claims,
            standalone: proofs,
            timings,
        }, midpoints))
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

enum CreateFormat {
    Whole { standalone: bool },
    Linked,
}

type ProvenRun<'a> = (Option<LaneIvc<'a>>, LaneIvc<'a>, LaneIvc<'a>, RunClaim, RunTimings);

impl ProverCircuit {
    /// Prove `run`: its step run, a step block of the verifier's `n` steps an IVC step, from the
    /// digest of its initial state and the start carry, then its close, one IVC step from the step
    /// run's last state. With `split`, a run of two IVC steps proves them as two runs of one step
    /// from the honest midpoint, the first returned apart.
    fn prove<'a>(&'a self, verifier: &VerifierCircuit, cpu: &'a Cpu, run: &Run, split: bool) -> Result<ProvenRun<'a>, LiveError> {
        let start = Instant::now();
        if run.geometry != verifier.geometry || run.app_in != self.app_in || run.app_out != self.app_out || run.variables != self.variables {
            return Err(LiveError::Input("the live witness layout differs from the trusted application"));
        }
        if run.steps.is_empty() || run.ops.len() != run.steps.len() || run.steps.iter().any(|z| z.len() != self.variables) {
            return Err(LiveError::Input("a run has no steps, or a step has the wrong witness words"));
        }
        let n = verifier.n;
        let plan = run.plan().map_err(LiveError::Memory)?;
        let witness = run.witness::<Secret<Fq>>(&plan, n).map_err(LiveError::Memory)?;
        let public = witness.public();
        let blocks = witness.blocks.len();
        if split && blocks != 2 {
            return Err(LiveError::Input("a linked create's WASM run has two IVC steps"));
        }
        let inputs: Vec<_> = witness.blocks.iter().enumerate().map(|(b, words)| self.inputs.collect(run, b * n..(b + 1) * n, words)).collect();
        let mut phases = RunTimings { witness: start.elapsed(), ivc: Duration::ZERO };
        let start = Instant::now();
        let mut first_piece = None;
        let mut ivc = LaneIvc::start(&self.assembly, &self.setup, cpu, &public.states[0]).map_err(LiveError::Ivc)?;
        if split {
            let mut second = LaneIvc::start(&self.assembly, &self.setup, cpu, &public.states[1]).map_err(LiveError::Ivc)?;
            if std::thread::available_parallelism().is_ok_and(|threads| threads.get() >= 4) {
                std::thread::scope(|scope| {
                    let first = scope.spawn(|| ivc.step(&inputs[0]));
                    let result = second.step(&inputs[1]);
                    first.join().expect("WASM piece worker panicked")?;
                    result
                })
                .map_err(LiveError::Ivc)?;
            } else {
                ivc.step(&inputs[0]).map_err(LiveError::Ivc)?;
                second.step(&inputs[1]).map_err(LiveError::Ivc)?;
            }
            if ivc.state() != public.states[1] {
                return Err(LiveError::Input("the first WASM piece ended at a different state"));
            }
            first_piece = Some(std::mem::replace(&mut ivc, second));
        } else {
            for words in &inputs {
                ivc.step(words).map_err(LiveError::Ivc)?;
            }
        }
        let zn = public.states[blocks];
        let mut close = LaneIvc::start(&self.close, &self.close_setup, cpu, &zn).map_err(LiveError::Ivc)?;
        close.step(&witness.close).map_err(LiveError::Ivc)?;
        phases.ivc += start.elapsed();
        if ivc.state() != zn || close.state() != public.claim_state {
            return Err(LiveError::Input("the IVC ended at a different state than the honest run"));
        }
        if run.statement.steps != run.steps.len() as u64 || Fq::reduce(run.statement.final_ts) != public.final_ts {
            return Err(LiveError::Input("the live run's steps or final timestamp differ from its statement"));
        }
        let output = self.app_out.start as usize..self.app_out.end as usize;
        let claim = RunClaim {
            steps: ivc.steps() + first_piece.as_ref().map_or(0, LaneIvc::steps),
            z0: public.states[0],
            zn,
            final_state: run.steps[run.steps.len() - 1][output].to_vec(),
            final_ts: public.final_ts,
            final_root: public.final_root,
        };
        Ok((first_piece, ivc, close, claim, phases))
    }
}

impl VerifierCircuit {
    fn new(assemblies: Assemblies, template: &Run, n: usize) -> Self {
        Self {
            key: LaneIvcKey::new(assemblies.step, SEED),
            close_key: LaneIvcKey::new(assemblies.close, SEED),
            n,
            geometry: template.geometry,
            names: template.state.clone(),
        }
    }

    fn statement<'a>(&'a self, start: &'a RunStart, public: &'a RunClaim) -> Result<TransactionRun<'a>, LiveError> {
        if start.plan.geometry() != &self.geometry || start.initial.len() != self.names.len() || public.final_state.len() != self.names.len() {
            return Err(LiveError::Input("the program geometry or state width differs from the trusted circuit"));
        }
        let claim = WholeRunClaim { initial: &start.initial, final_state: &public.final_state, final_ts: public.final_ts, final_root: public.final_root };
        let close = claim_digest(claim.final_state, claim.final_ts, &claim.final_root, &start.plan.d_init());
        Ok(TransactionRun {
            key: &self.key,
            close_key: &self.close_key,
            n: self.n,
            plan: &start.plan,
            names: &self.names,
            run: IvcRun { steps: public.steps, z0: public.z0, zn: public.zn },
            close: IvcRun { steps: 1, z0: public.zn, zn: close },
            claim,
        })
    }
}

impl CreateVerifier {
    fn from_keys(wasm: Vec<VerifierCircuit>, interleaving: VerifierCircuit) -> Result<Self, LiveError> {
        let blocks = interleaving.key.lane_key().shape().m();
        if wasm.iter().chain([&interleaving]).flat_map(|c| [&c.key, &c.close_key]).any(|key| key.lane_key().shape().m() != blocks) {
            return Err(LiveError::Input("the circuits have different key sizes"));
        }
        let pinned = VerificationKey::new(&SEED, blocks).map_err(LiveError::Compression)?;
        Ok(Self { wasm, interleaving, pinned })
    }

    fn wasm_index(&self, geometry: &MemoryGeometry) -> Result<usize, LiveError> {
        self.wasm
            .iter()
            .position(|c| c.geometry == *geometry)
            .ok_or(LiveError::Input("the WASM program geometry has no trusted circuit"))
    }

    /// Build verifier keys from trusted local circuits without committing an Akita prover key.
    pub fn load_sizes(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Run) -> Result<Self, LiveError> {
        let circuits = Circuits::load(fprime_dir, wasm, interleaving_dir, il_template, |_, assemblies, template, n| {
            VerifierCircuit::new(assemblies, template, n)
        })?;
        Self::from_keys(circuits.wasm, circuits.interleaving)
    }

    fn transaction_runs<'a>(
        &'a self, wasm: &'a [(Coroutine, RunStart)], interleaving: &'a RunStart, public: &'a [RunClaim],
    ) -> Result<TransactionRuns<'a>, LiveError> {
        let (last, wasm_claims) = public.split_last().ok_or(LiveError::Input("the proof has no interleaving run"))?;
        if wasm.len() != wasm_claims.len() {
            return Err(LiveError::Input("the proof count differs from the transaction's runs"));
        }
        let wasm = wasm
            .iter()
            .zip(wasm_claims)
            .map(|((co, start), claim)| {
                let i = self.wasm_index(start.plan.geometry())?;
                Ok((*co, self.wasm[i].statement(start, claim)?))
            })
            .collect::<Result<Vec<_>, LiveError>>()?;
        Ok(TransactionRuns {
            wasm,
            interleaving: self.interleaving.statement(interleaving, last)?,
        })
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
        if !proof.standalone.is_empty() && proof.standalone.len() != 2 * proof.runs.len() {
            return Err(LiveError::Input("the proof count differs from the transaction's runs"));
        }
        let runs = self.transaction_runs(wasm, interleaving, &proof.runs)?;
        verify_transaction(&self.pinned, statement, &runs, &proof.joint).map_err(LiveError::Transaction)?;
        let mut timings = VerifyTimings {
            joint: time.elapsed(),
            standalone: Vec::new(),
        };
        let statements = runs.wasm.iter().map(|(_, run)| run).chain([&runs.interleaving]).flat_map(TransactionRun::statements);
        for (i, (statement, bytes)) in statements.zip(&proof.standalone).enumerate() {
            let time = Instant::now();
            verify_lane_ivc_compressed(&self.pinned, &[statement], bytes).map_err(|reason| LiveError::Standalone { run: i, reason })?;
            timings.standalone.push(time.elapsed());
        }
        Ok(timings)
    }
}
