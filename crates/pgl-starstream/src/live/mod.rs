//! Prove a live WASM transaction and verify it against the ledger's statement and programs.
//! Load the geometry packages and circuit templates from trusted local sources before accepting
//! a proof. The templates need only the static circuit and state layout of a `Segment`.

mod packages;
mod pieces;
pub use pieces::PiecewiseProof;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{
    AssemblyError, CompressedReject, Cpu, HonestRun, IvcError, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, MemoryClaim, MemoryError, Package, PackageError,
    RunStatement, Secret, compress_lane_ivc, verify_lane_ivc_compressed,
};

pub use protogalattice::{Fq, MemoryGeometry, MemoryPlan, OpSlot, ScanSlot};

use crate::{
    Block, ConvertError, Coroutine, ReadError, Segment, TransactionReject, TransactionRun, TransactionRuns, TransactionStatement, prove_transaction,
    verify_transaction,
};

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
    Segment(ReadError),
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
            Self::Segment(error) => error.fmt(f),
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

#[derive(Clone, Debug)]
pub struct RunClaim {
    pub steps: u32,
    pub segments: u64,
    pub z0: [Fq; 4],
    pub zn: [Fq; 4],
    pub final_state: Vec<Fq>,
    pub final_words: [Fq; 42],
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

/// Public claims and proof bytes, WASM runs first and the interleaving last. Timings are local.
#[derive(Clone, Debug)]
pub struct LiveProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub standalone: Vec<Vec<u8>>,
    pub timings: ProveTimings,
}

struct VerifierCircuit {
    key: LaneIvcKey,
    n: usize,
    geometry: MemoryGeometry,
    names: Vec<String>,
}

struct ProverCircuit {
    inputs: crate::convert::InputColumns,
    assembly: LaneAssembly,
    setup: LaneSetup,
    variables: usize,
    app_in: Range<u32>,
    app_out: Range<u32>,
}

fn circuit(fprime: Package, memory: packages::MemoryPackage, template: &Segment) -> Result<(Block, LaneAssembly), LiveError> {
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
    let joined = block.join(memory.block, memory.n).map_err(LiveError::Convert)?;
    let spans = joined.spans(block.spans());
    let assembly = LaneAssembly::new(fprime, joined, &spans).map_err(LiveError::Assembly)?;
    Ok((block, assembly))
}

/// A trusted WASM relation and its matching Lean memory package. The emitter names its metadata
/// `memory_<name>.json` in `dir` and records the number of Nebula steps in each IVC step.
pub struct WasmPackage<'a> {
    pub name: &'a str,
    pub dir: &'a Path,
    pub template: &'a Segment,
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
        il_template: &Segment,
        finish: impl Fn(Block, LaneAssembly, &Segment, usize) -> T,
    ) -> Result<Self, LiveError> {
        let start = Instant::now();
        let package = packages::fprime(fprime_dir)?;
        let mut packages = start.elapsed();
        let mut build = |dir: &Path, name: &str, template: &Segment| -> Result<(T, Duration), LiveError> {
            let start = Instant::now();
            let memory = packages::memory(dir, name)?;
            packages += start.elapsed();
            let start = Instant::now();
            let n = memory.n;
            let (block, assembly) = circuit(package.clone(), memory, template)?;
            let result = finish(block, assembly, template, n);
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
    pub fn load(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Segment) -> Result<Self, LiveError> {
        let build = |block: Block, assembly: LaneAssembly, template: &Segment, n| {
            let mut execution = assembly.clone_for_execution();
            let verifier = VerifierCircuit::new(assembly, template, n);
            let setup = verifier.key.prover_setup();
            execution.share_execution_rows(&setup);
            let prover = ProverCircuit {
                inputs: block.into_input_columns(),
                assembly: execution,
                setup,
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
            if !circuit.setup.share_commitment_key(&key) {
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
    pub fn load_sizes(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Segment) -> Result<Self, LiveError> {
        CreateCircuits::load(fprime_dir, wasm, interleaving_dir, il_template)?.into_prover()
    }

    /// Load the trusted circuits with the shared public key, as in [`Self::load_sizes`].
    pub fn load_sizes_with_shared_wasm_key(
        fprime_dir: &Path,
        wasm: &[WasmPackage<'_>],
        interleaving_dir: &Path,
        il_template: &Segment,
    ) -> Result<Self, LiveError> {
        Self::load_sizes(fprime_dir, wasm, interleaving_dir, il_template)
    }

    /// Prepare the canonical CPU commitment key within one total byte budget. All WASM
    /// geometries and interleaving share the prefix, up to their largest live column count.
    /// Returns the retained payload bytes. Pass zero to release the prefix.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        let live = self.wasm.iter().fold(self.interleaving.setup.live_elements(), |live, c| live.max(c.setup.live_elements()));
        self.commitment_key.prepare_evaluations(live, byte_budget)
    }

    /// Reserve the budget for the first operation that needs the shared NTT evaluation prefix.
    pub fn defer_commitment_key(&mut self, byte_budget: usize) {
        let live = self.wasm.iter().fold(self.interleaving.setup.live_elements(), |live, c| live.max(c.setup.live_elements()));
        self.commitment_key.defer_evaluations(live, byte_budget);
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

    /// Prove all WASM runs in order and then the interleaving in one argument.
    /// The live segments supply witnesses, program images, state boundaries and memory records.
    /// Set `standalone` to measure a separate compression of each of the same runs.
    pub fn prove(&self, wasm: &[(Coroutine, Vec<Segment>)], interleaving: &[Segment], standalone: bool) -> Result<LiveProof, LiveError> {
        self.prove_format(wasm, interleaving, CreateFormat::Whole { standalone }).map(|(proof, _)| proof)
    }

    fn prove_format(
        &self, wasm: &[(Coroutine, Vec<Segment>)], interleaving: &[Segment], format: CreateFormat,
    ) -> Result<(LiveProof, Vec<[Fq; 4]>), LiveError> {
        let linked = matches!(format, CreateFormat::Linked);
        let mut midpoints = Vec::with_capacity(if linked { 2 } else { 0 });
        let mut timings = ProveTimings::default();
        let mut runs = Vec::with_capacity(if linked { 5 } else { wasm.len() + 1 });
        let mut claims = Vec::with_capacity(wasm.len() + 1);
        let inputs = wasm
            .iter()
            .map(|(_, segments)| {
                let first = segments
                    .first()
                    .ok_or(LiveError::Input("a WASM run has no segments"))?;
                let i = self.verifier.wasm_index(&first.geometry)?;
                if linked {
                    pieces::check_shape(segments.len() as u64, &first.geometry, self.verifier.wasm[i].n, 2)?;
                }
                Ok((&self.wasm[i], &self.verifier.wasm[i], segments.as_slice(), linked))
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
                    .map(|(&(circuit, verifier, segments, split), cpu)| {
                        scope.spawn(move || {
                            let (mut first, mut ivc, claim, phases) = circuit.prove(verifier, cpu, segments, split)?;
                            if let Some(piece) = &mut first {
                                piece.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            }
                            ivc.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            Ok((&verifier.key, first, ivc, claim, phases))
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
                .map(|(circuit, verifier, segments, split)| {
                    let (first, ivc, claim, phases) = circuit.prove(verifier, &self.cpu, segments, split)?;
                    Ok((&verifier.key, first, ivc, claim, phases))
                })
                .collect::<Result<_, LiveError>>()?
        };
        for (key, first, ivc, claim, phases) in completed {
            if let Some(first) = first {
                midpoints.push(first.state().try_into().map_err(|_| LiveError::Input("the IVC state has the wrong width"))?);
                runs.push((key, first));
            }
            runs.push((key, ivc));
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
        let (last, wasm_runs) = pairs.split_last().expect("the interleaving run is last");
        let start = Instant::now();
        let joint = prove_transaction(&self.prover, wasm_runs, *last).map_err(LiveError::Compression)?;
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

type ProvenRun<'a> = (Option<LaneIvc<'a>>, LaneIvc<'a>, RunClaim, RunTimings);

impl ProverCircuit {
    fn prove<'a>(&'a self, verifier: &VerifierCircuit, cpu: &'a Cpu, segments: &[Segment], split: bool) -> Result<ProvenRun<'a>, LiveError> {
        let start = Instant::now();
        let first = segments.first().ok_or(LiveError::Input("a run has no segments"))?;
        for (index, segment) in segments.iter().enumerate() {
            if segment.index != index || segment.segments != segments.len() {
                return Err(LiveError::Input("the run must contain all segments in order"));
            }
            if segment.geometry != verifier.geometry || segment.app_in != self.app_in || segment.app_out != self.app_out || segment.variables != self.variables
            {
                return Err(LiveError::Input("the live witness layout differs from the trusted application"));
            }
            if segment.steps.len() != verifier.geometry.n
                || segment.trace.len() != verifier.geometry.n
                || segment.steps.iter().any(|z| z.len() != self.variables)
            {
                return Err(LiveError::Input("a segment has the wrong number of steps or witness words"));
            }
            if index > 0 {
                segment.follows(&segments[index - 1]).map_err(LiveError::Segment)?;
            }
        }
        let input = self.app_in.start as usize..self.app_in.end as usize;
        let output = self.app_out.start as usize..self.app_out.end as usize;
        let initial = &first.steps[0][input];
        let plan = first.plan().map_err(LiveError::Memory)?;
        let (mut honest, z0) = HonestRun::<Secret<Fq>>::start_with_state(&plan, initial);
        let mut phases = RunTimings {
            witness: start.elapsed(),
            ivc: Duration::ZERO,
        };
        let start = Instant::now();
        let mut first_piece = None;
        let mut ivc = LaneIvc::start(&self.assembly, &self.setup, cpu, &z0).map_err(LiveError::Ivc)?;
        phases.ivc += start.elapsed();
        for segment in segments {
            let start = Instant::now();
            if split && std::thread::available_parallelism().is_ok_and(|threads| threads.get() >= 4) {
                let (blocks, midpoint) = segment.linked_memory_words(&mut honest).map_err(LiveError::Memory)?;
                let first_inputs = self.inputs.collect(segment, 0..1, &blocks[0]);
                let second_inputs = self.inputs.collect(segment, 1..2, &blocks[1]);
                phases.witness += start.elapsed();
                let start = Instant::now();
                let mut second = LaneIvc::start(&self.assembly, &self.setup, cpu, &midpoint).map_err(LiveError::Ivc)?;
                std::thread::scope(|scope| {
                    let first = scope.spawn(|| ivc.step(&first_inputs));
                    let result = second.step(&second_inputs);
                    first.join().expect("WASM piece worker panicked")?;
                    result
                }).map_err(LiveError::Ivc)?;
                if ivc.state() != midpoint {
                    return Err(LiveError::Input("the first WASM piece ended at a different state"));
                }
                first_piece = Some(std::mem::replace(&mut ivc, second));
                phases.ivc += start.elapsed();
                continue;
            }
            let blocks = segment.memory_words(&mut honest, verifier.n).map_err(LiveError::Memory)?;
            phases.witness += start.elapsed();
            for (i, words) in blocks.iter().enumerate() {
                let start = Instant::now();
                let inputs = self.inputs.collect(segment, i * verifier.n..(i + 1) * verifier.n, words);
                phases.witness += start.elapsed();
                let start = Instant::now();
                if split && i == 1 {
                    let next = LaneIvc::start(&self.assembly, &self.setup, cpu, ivc.state()).map_err(LiveError::Ivc)?;
                    first_piece = Some(std::mem::replace(&mut ivc, next));
                }
                ivc.step(&inputs).map_err(LiveError::Ivc)?;
                phases.ivc += start.elapsed();
            }
        }
        let last = segments.last().expect("checked nonempty");
        let final_words = honest.final_words();
        let count = segments.len() as u64;
        if last.statement.segments != count || last.statement.steps != count * verifier.geometry.n as u64 || last.statement.final_ts != final_words[2].get() {
            return Err(LiveError::Input("the live run's counts or final timestamp differ from its statement"));
        }
        let zn = ivc.state().try_into().map_err(|_| LiveError::Input("the IVC state has the wrong width"))?;
        let final_state = last.steps.last().expect("a full segment")[output].to_vec();
        let claim = RunClaim {
            steps: ivc.steps() + first_piece.as_ref().map_or(0, LaneIvc::steps),
            segments: count,
            z0,
            zn,
            final_state,
            final_words,
        };
        Ok((first_piece, ivc, claim, phases))
    }
}

impl VerifierCircuit {
    fn new(assembly: LaneAssembly, template: &Segment, n: usize) -> Self {
        Self {
            key: LaneIvcKey::new(assembly, SEED),
            n,
            geometry: template.geometry,
            names: template.state.clone(),
        }
    }

    fn statement<'a>(&'a self, start: &'a RunStart, public: &'a RunClaim) -> Result<TransactionRun<'a>, LiveError> {
        if start.plan.geometry() != &self.geometry || start.initial.len() != self.names.len() || public.final_state.len() != self.names.len() {
            return Err(LiveError::Input("the program geometry or state width differs from the trusted circuit"));
        }
        let w = &public.final_words;
        let claim = MemoryClaim {
            initial: &start.initial,
            final_state: &public.final_state,
            final_words: w,
            segments: public.segments,
            final_ts: w[2].get(),
            final_root: [w[38], w[39], w[40], w[41]],
        };
        Ok(TransactionRun {
            key: &self.key,
            n: self.n,
            plan: &start.plan,
            names: &self.names,
            steps: public.steps,
            z0: &public.z0,
            zn: &public.zn,
            claim,
        })
    }
}

impl CreateVerifier {
    fn from_keys(wasm: Vec<VerifierCircuit>, interleaving: VerifierCircuit) -> Result<Self, LiveError> {
        let blocks = interleaving.key.lane_key().shape().m();
        if wasm.iter().any(|c| c.key.lane_key().shape().m() != blocks) {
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
    pub fn load_sizes(fprime_dir: &Path, wasm: &[WasmPackage<'_>], interleaving_dir: &Path, il_template: &Segment) -> Result<Self, LiveError> {
        let circuits = Circuits::load(fprime_dir, wasm, interleaving_dir, il_template, |_, assembly, template, n| {
            VerifierCircuit::new(assembly, template, n)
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
    /// standalone proofs are present, verify one for each run against the same public claim.
    pub fn verify(
        &self,
        statement: &TransactionStatement,
        wasm: &[(Coroutine, RunStart)],
        interleaving: &RunStart,
        proof: &LiveProof,
    ) -> Result<VerifyTimings, LiveError> {
        let time = Instant::now();
        if !proof.standalone.is_empty() && proof.standalone.len() != proof.runs.len() {
            return Err(LiveError::Input("the proof count differs from the transaction's runs"));
        }
        let runs = self.transaction_runs(wasm, interleaving, &proof.runs)?;
        verify_transaction(&self.pinned, statement, &runs, &proof.joint).map_err(LiveError::Transaction)?;
        let mut timings = VerifyTimings {
            joint: time.elapsed(),
            standalone: Vec::new(),
        };
        for (i, (run, bytes)) in runs
            .wasm
            .iter()
            .map(|(_, run)| run)
            .chain([&runs.interleaving])
            .zip(&proof.standalone)
            .enumerate()
        {
            let time = Instant::now();
            let statement = RunStatement {
                key: run.key,
                steps: run.steps,
                z0: run.z0,
                zn: run.zn,
            };
            verify_lane_ivc_compressed(&self.pinned, &[statement], bytes).map_err(|reason| LiveError::Standalone { run: i, reason })?;
            timings.standalone.push(time.elapsed());
        }
        Ok(timings)
    }
}
