mod checkpoint;

use alloc::vec;
use alloc::vec::Vec;
pub use checkpoint::Checkpoint;
use core::ops::Range;
use std::time::{Duration, Instant};

use crate::backend::Backend;
#[cfg(all(
    feature = "cuda",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
use crate::backend::CudaBackend;
use crate::compress::akita::prover::Gpu;
use crate::compress::{CompressError, ProverKey};
use crate::{
    Cpu, Engine, Fq, JointMemoryError, JointMemoryShape, LaneAssembly, LaneIvc, LaneSetup,
    MemoryOperation, Secret, SharedCommitmentKey, SharedKeyCoverage, compress_lane_ivc,
};

use super::{
    Circuit, Claim, Error, INDEX_BITS, Proof, Registration, Root, Setup, Start, Verifier, ZERO,
};

/// Application inputs, ordered memory operations and expected output state of one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub inputs: Vec<Fq>,
    pub operations: Vec<MemoryOperation>,
    pub final_state: Vec<Fq>,
}

/// One lane of an execution, starting from independent RAM and state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    pub start: Start,
    pub steps: Vec<Step>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Position {
    execution: usize,
    round: usize,
}

/// Borrowed traces in lane order, or one round of those traces.
pub struct Execution<'a> {
    traces: &'a [Trace],
    segment: Option<Position>,
}

impl<'a> Execution<'a> {
    /// Construct an execution. Every lane must supply at least one step.
    pub fn new(traces: &'a [Trace]) -> Result<Self, Error> {
        if traces.is_empty() || traces.iter().any(|trace| trace.steps.is_empty()) {
            return Err(Error::Input(
                "an execution needs at least one step in every lane",
            ));
        }
        Ok(Self {
            traces,
            segment: None,
        })
    }

    /// Yield the remaining rounds in order, skipping lanes that finish early.
    /// Supply the same immutable capture when resuming. The saved prefix is
    /// authoritative. This checks starts and lengths and skips accepted steps
    /// without comparing their contents. A segment cannot be split again.
    pub fn segments(
        &self,
        run: &Run<'_>,
    ) -> Result<impl Iterator<Item = Execution<'a>> + use<'a>, Error> {
        if self.segment.is_some() {
            return Err(Error::Input("a segment cannot be split again"));
        }
        let traces = self.traces;
        let execution = run.claims.len();
        Ok(run.remaining(traces)?.map(move |round| Execution {
            traces,
            segment: Some(Position { execution, round }),
        }))
    }
}

struct ProvingLane {
    assembly: LaneAssembly,
    setup: LaneSetup,
}

#[derive(Default)]
struct Folding {
    cpu: Cpu,
    #[cfg(all(
        feature = "cuda",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    cuda: Option<CudaBackend>,
}

#[derive(Default)]
struct ExecutionPlan {
    folding: Folding,
    compression: Option<Gpu>,
}

impl ExecutionPlan {
    const NATIVE_GPU: Option<Engine> = if cfg!(all(
        feature = "metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        Some(Engine::Metal)
    } else if cfg!(all(
        feature = "cuda",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )) {
        Some(Engine::Cuda)
    } else {
        None
    };

    fn resolve(
        engine: Engine,
        open_gpu: impl FnOnce() -> Result<Option<Self>, CompressError>,
    ) -> Result<Self, CompressError> {
        match engine {
            Engine::Cpu => Ok(Self::default()),
            Engine::Auto => Ok(open_gpu().ok().flatten().unwrap_or_default()),
            requested if Some(requested) == Self::NATIVE_GPU => open_gpu()?.ok_or_else(|| {
                CompressError::Gpu(
                    "no eligible GPU (CUDA requires at least 10 GiB on the first NVIDIA device)"
                        .into(),
                )
            }),
            _ => Err(CompressError::Gpu(
                "the requested GPU engine is unavailable in this build".into(),
            )),
        }
    }

    fn open_gpu() -> Result<Option<Self>, CompressError> {
        let Some(gpu) = Gpu::open_if_eligible()? else {
            return Ok(None);
        };
        let cpu = Cpu::default();
        Ok(Some(Self {
            folding: Folding {
                cpu,
                #[cfg(all(
                    feature = "cuda",
                    target_os = "linux",
                    target_arch = "x86_64",
                    target_env = "gnu"
                ))]
                cuda: Some(CudaBackend::open(cpu).map_err(CompressError::Gpu)?),
            },
            compression: Some(gpu),
        }))
    }
}

/// Reusable setup for all registered circuits.
pub struct Prover {
    commitment_key: SharedCommitmentKey,
    compression_key_time: Duration,
    cpus_by_thread_count: Vec<Cpu>,
    verifier: Verifier,
    lanes: Vec<ProvingLane>,
    compression: ProverKey,
    folding: Folding,
}

impl Prover {
    /// Register the circuits in order and share their commitment key using [Engine::Auto].
    /// Rejects incompatible circuits, keys or an empty registry.
    pub fn load(setup: &Setup, circuits: Vec<Circuit>) -> Result<Self, Error> {
        Self::load_with_engine(setup, circuits, Engine::Auto)
    }

    /// Register the circuits in order and share their commitment key on the selected engine.
    /// Rejects incompatible circuits, keys or an empty registry. An explicit GPU request
    /// returns an error if the build or device cannot provide the requested engine.
    /// Once loaded, the prover propagates device failures during proving.
    pub fn load_with_engine(
        setup: &Setup,
        circuits: Vec<Circuit>,
        engine: Engine,
    ) -> Result<Self, Error> {
        let (verifier, assemblies) = Verifier::register(setup, circuits, LaneAssembly::clone)?;
        let start = Instant::now();
        let plan =
            ExecutionPlan::resolve(engine, ExecutionPlan::open_gpu).map_err(Error::Compression)?;
        let (compression, commitment) =
            ProverKey::deferred_pinned_with_gpu(&setup.seed, verifier.pinned.blocks(), || {
                plan.compression
            })
            .map_err(Error::Compression)?;
        if compression.verification_key() != &verifier.pinned {
            return Err(Error::Input("compression key differs from the pinned key"));
        }
        let mut lanes = Vec::with_capacity(assemblies.len());
        for (assembly, registration) in assemblies.into_iter().zip(verifier.lanes.iter()) {
            let mut setup = registration.key.prover_setup();
            if !setup.share_commitment_key(&commitment) {
                return Err(Error::Input("lane and compression commitment keys differ"));
            }
            lanes.push(ProvingLane { assembly, setup });
        }
        Ok(Self {
            folding: plan.folding,
            verifier,
            lanes,
            compression,
            commitment_key: commitment,
            compression_key_time: start.elapsed(),
            cpus_by_thread_count: Self::cpus(usize::MAX),
        })
    }

    fn folding_backend(&self) -> &dyn Backend {
        #[cfg(all(
            feature = "cuda",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        if let Some(cuda) = &self.folding.cuda {
            return cuda;
        }
        &self.folding.cpu
    }

    fn cpus(limit: usize) -> Vec<Cpu> {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        (1..=limit.clamp(1, available))
            .map(|threads| Cpu::default().with_threads(threads))
            .collect()
    }

    /// Bound the worker count for lane advancement to one through the available parallelism.
    pub fn set_thread_limit(&mut self, threads: usize) {
        self.cpus_by_thread_count = Self::cpus(threads);
        self.folding.cpu = Cpu::default().with_threads(self.cpus_by_thread_count.len());
        #[cfg(all(
            feature = "cuda",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        if let Some(cuda) = &mut self.folding.cuda {
            cuda.set_cpu(self.folding.cpu);
        }
    }

    pub fn verifier(&self) -> &Verifier {
        &self.verifier
    }

    pub fn compression_key_time(&self) -> Duration {
        self.compression_key_time
    }

    fn live_elements(&self) -> usize {
        self.lanes
            .iter()
            .map(|lane| lane.setup.live_elements())
            .max()
            .unwrap_or(0)
    }

    /// Prepare the shared key prefix and return its retained bytes. Zero releases it.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        self.commitment_key
            .prepare_evaluations(self.live_elements(), byte_budget)
    }

    /// Apply this shared cache budget when evaluations are first needed.
    pub fn defer_commitment_key(&mut self, byte_budget: usize) {
        self.commitment_key
            .defer_evaluations(self.live_elements(), byte_budget);
    }

    pub fn prepared_commitment_key_bytes(&self) -> usize {
        self.commitment_key.prepared_evaluation_bytes()
    }

    /// Return coverage for the registration, if it uses the shared key.
    pub fn shared_key_coverage(&self, index: usize) -> Option<SharedKeyCoverage> {
        self.lanes.get(index)?.setup.shared_key_coverage()
    }

    /// Bind one to 64 lane positions to registered circuit indices. Repeated
    /// indices share setup. Empty, oversized or unknown orders are rejected.
    pub fn start(&self, order: &[usize]) -> Result<Run<'_>, Error> {
        self.verifier.check_order(order)?;
        Ok(Run {
            prover: self,
            order: order.to_vec(),
            lanes: Vec::new(),
            phase: Phase::Ready,
            frames: vec![Vec::new(); order.len()],
            timings: vec![LaneTimings::default(); order.len()],
            claims: Vec::new(),
        })
    }
}

/// Time spent preparing witnesses and advancing the IVC since start or resume.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaneTimings {
    pub witness: Duration,
    pub ivc: Duration,
}

enum Phase {
    Ready,
    Active(Vec<Progress>),
    Failed,
}

#[derive(Clone)]
struct Progress {
    start: Start,
    length: u32,
    accepted: u32,
    prior: Root,
    initial: Root,
    ram: Vec<u32>,
    commitment: Root,
    state: Vec<Fq>,
}

impl Progress {
    fn advance(
        &mut self,
        shape: &JointMemoryShape,
        ivc: &mut LaneIvc<'_>,
        step: &Step,
        timing: &mut LaneTimings,
    ) -> Result<(), Error> {
        let start = Instant::now();
        let mut witness =
            shape.public_witness(&self.ram, &self.state, &step.inputs, &step.operations)?;
        witness.private_inputs.extend(self.prior.map(Secret::new));
        witness.private_inputs.extend(self.initial.map(Secret::new));
        witness.private_inputs.extend(
            (0..INDEX_BITS)
                .map(|bit| Secret::new(Fq::reduce(u64::from((self.accepted >> bit) & 1)))),
        );
        self.commitment = shape.ram_commitment(&witness.ram)?;
        let terminal = shape.root_from_commitment(self.commitment, &step.final_state)?;
        timing.witness += start.elapsed();
        let start = Instant::now();
        ivc.step(&witness.private_inputs).map_err(Error::Ivc)?;
        self.accepted += 1;
        timing.ivc += start.elapsed();
        let expected =
            JointMemoryShape::ordered_link(self.prior, self.initial, self.accepted, terminal);
        if ivc.state() != expected {
            return Err(Error::Input(
                "step output differs from the circuit's history",
            ));
        }
        self.ram = witness.ram;
        self.state.clone_from(&step.final_state);
        Ok(())
    }
}

impl Registration {
    fn check_trace(&self, trace: &Trace) -> Result<(), Error> {
        let (ram_words, slots, state_width) = self.shape.dimensions();
        if trace.start.ram.len() != ram_words || trace.start.initial.len() != state_width {
            return Err(Error::Input(
                "initial RAM or application state has the wrong width",
            ));
        }
        let rom_words = self.shape.rom().len();
        for step in &trace.steps {
            if step.inputs.len() != self.shape.application_input_width()
                || step.final_state.len() != state_width
                || step.operations.len() != slots
            {
                return Err(Error::Input(
                    "step inputs differ from the registered layout",
                ));
            }
            if step.inputs[..self.lane_inputs]
                .iter()
                .any(|&x| x != Fq::ZERO && x != Fq::ONE && x != -Fq::ONE)
            {
                return Err(Error::Input("application input exceeds its single lane"));
            }
            for (slot, operation) in step.operations.iter().enumerate() {
                let valid = match *operation {
                    MemoryOperation::Read { address } => address < rom_words + ram_words,
                    MemoryOperation::Store { address, .. } => {
                        (rom_words..rom_words + ram_words).contains(&address)
                    }
                    MemoryOperation::Pad => true,
                };
                if !valid {
                    return Err(JointMemoryError::InvalidOperation { slot }.into());
                }
            }
        }
        Ok(())
    }
}

struct Job<'a, 'p> {
    ivc: &'a mut LaneIvc<'p>,
    progress: &'a mut Progress,
    timing: &'a mut LaneTimings,
    shape: &'a JointMemoryShape,
    steps: &'a [Step],
    folds: usize,
}

impl Job<'_, '_> {
    fn advance(&mut self) -> Result<(), Error> {
        for step in self.steps {
            self.progress
                .advance(self.shape, self.ivc, step, self.timing)?;
        }
        Ok(())
    }
}

fn new_folds(previous_steps: u32, added_steps: usize) -> usize {
    added_steps - usize::from(previous_steps == 0)
}

fn fold_width(threads: usize, lanes: usize) -> usize {
    if lanes < threads && lanes > threads / 2 && threads.is_multiple_of(2) {
        threads / 2
    } else {
        lanes
    }
}

fn lane_threads(threads: usize, folds: &[usize]) -> Vec<usize> {
    let lanes = folds.len();
    debug_assert!((1..=threads).contains(&lanes));
    debug_assert!(folds.iter().all(|&count| count > 0));
    let total: usize = folds.iter().sum();
    let mut cumulative = 0;
    let mut assigned = 0;
    folds
        .iter()
        .map(|&count| {
            cumulative += count;
            let extra = (threads - lanes) * cumulative / total;
            let share = 1 + extra - assigned;
            assigned = extra;
            share
        })
        .collect()
}

/// Independent lane histories over one fixed registration order.
pub struct Run<'a> {
    prover: &'a Prover,
    order: Vec<usize>,
    lanes: Vec<LaneIvc<'a>>,
    phase: Phase,
    frames: Vec<Vec<[Root; 3]>>,
    timings: Vec<LaneTimings>,
    claims: Vec<Vec<Claim>>,
}

impl Run<'_> {
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    pub fn timings(&self) -> &[LaneTimings] {
        &self.timings
    }

    /// A failure after advancement starts makes the run unusable.
    pub fn is_failed(&self) -> bool {
        matches!(self.phase, Phase::Failed)
    }

    /// Return each lane's completed initial, terminal and accumulated roots
    /// in execution order. A failed run has no usable history.
    pub fn histories(&self) -> Result<&[Vec<[Root; 3]>], Error> {
        match self.phase {
            Phase::Failed => Err(Error::Failed),
            _ => Ok(&self.frames),
        }
    }

    /// Preflight the full lengths of the next execution against geometry,
    /// cumulative steps and the compression layout without advancing the run.
    pub fn check_lengths(&self, lengths: &[usize]) -> Result<(), Error> {
        let active = match &self.phase {
            Phase::Ready => None,
            Phase::Active(progress) => Some(progress),
            Phase::Failed => return Err(Error::Failed),
        };
        if lengths.len() != self.order.len() {
            return Err(Error::Input("lane count differs from the registration"));
        }
        let mut layout = Vec::with_capacity(lengths.len());
        for (i, &index) in self.order.iter().enumerate() {
            let lane = &self.prover.verifier.lanes[index];
            let length =
                u32::try_from(lengths[i]).map_err(|_| Error::Input("invalid joint run length"))?;
            let accepted = if let Some(progress) = active {
                if progress[i].length != length {
                    return Err(Error::Input("capture lengths changed"));
                }
                progress[i].accepted
            } else {
                0
            };
            let prior = self.lanes.get(i).map_or(0, LaneIvc::steps) - accepted;
            layout.push((&lane.key, lane.total(prior, length)?));
        }
        self.prover
            .compression
            .check_lane_layout(&layout)
            .map_err(Error::Compression)
    }

    fn remaining(&self, traces: &[Trace]) -> Result<Range<usize>, Error> {
        let lengths: Vec<_> = traces.iter().map(|t| t.steps.len()).collect();
        self.check_lengths(&lengths)?;
        let mut first = 0;
        for (i, trace) in traces.iter().enumerate() {
            if let Phase::Active(progress) = &self.phase {
                if progress[i].start != trace.start {
                    return Err(Error::Input("capture starts changed"));
                }
                first = first.max(progress[i].accepted as usize);
            }
            self.prover.verifier.lanes[self.order[i]].check_trace(trace)?;
        }
        Ok(first..lengths.into_iter().max().unwrap_or(0))
    }

    fn advance(
        &mut self,
        progress: &mut [Progress],
        traces: &[Trace],
        end: usize,
    ) -> Result<(), Error> {
        let cpus = &self.prover.cpus_by_thread_count;
        let (mut fresh, mut folding): (Vec<_>, Vec<_>) = self
            .lanes
            .iter_mut()
            .zip(progress)
            .zip(&mut self.timings)
            .enumerate()
            .filter_map(|(i, ((ivc, progress), timing))| {
                let trace = &traces[i];
                let steps = &trace.steps[progress.accepted as usize..end.min(trace.steps.len())];
                if steps.is_empty() {
                    return None;
                }
                let folds = new_folds(ivc.steps(), steps.len());
                let shape = &self.prover.verifier.lanes[self.order[i]].shape;
                Some(Job {
                    ivc,
                    progress,
                    timing,
                    shape,
                    steps,
                    folds,
                })
            })
            .partition(|job| job.folds == 0);
        for batch in fresh
            .chunks_mut(cpus.len())
            .chain(folding.chunks_mut(cpus.len()))
        {
            if let [job] = batch {
                job.advance()?;
                continue;
            }
            let split_cpu =
                batch[0].folds > 0 && self.prover.folding_backend().reference_cpu().is_some();
            if split_cpu {
                let start = Instant::now();
                let mut lanes: Vec<_> = batch.iter_mut().map(|job| &mut *job.ivc).collect();
                LaneIvc::prepare_folds(&self.prover.folding.cpu, &mut lanes).map_err(Error::Ivc)?;
                let elapsed = start.elapsed();
                for job in batch.iter_mut() {
                    job.timing.ivc += elapsed;
                }
            }
            let width = if split_cpu && batch.iter().all(|j| j.folds == batch[0].folds) {
                fold_width(cpus.len(), batch.len())
            } else {
                batch.len()
            };
            for group in batch.chunks_mut(width) {
                if let [job] = group {
                    job.advance()?;
                    continue;
                }
                if split_cpu {
                    let folds: Vec<_> = group.iter().map(|job| job.folds).collect();
                    for (job, count) in group.iter_mut().zip(lane_threads(cpus.len(), &folds)) {
                        job.ivc.use_cpu(&cpus[count - 1]).map_err(Error::Ivc)?;
                    }
                }
                std::thread::scope(|scope| {
                    let handles: Vec<_> = group
                        .iter_mut()
                        .map(|job| scope.spawn(move || job.advance()))
                        .collect();
                    for handle in handles {
                        handle.join().expect("lane worker panicked")?;
                    }
                    Ok::<_, Error>(())
                })?;
                if split_cpu {
                    for job in group {
                        job.ivc
                            .use_cpu(&self.prover.folding.cpu)
                            .map_err(Error::Ivc)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Append a whole execution or its next segment. Preflight errors preserve
    /// progress. If any lane fails during advancement, discard the run or
    /// resume from an earlier checkpoint.
    pub fn push(&mut self, execution: &Execution<'_>) -> Result<(), Error> {
        let mut rounds = self.remaining(execution.traces)?;
        match execution.segment {
            Some(position)
                if position
                    != (Position {
                        execution: self.claims.len(),
                        round: rounds.start,
                    }) =>
            {
                return Err(Error::Input("segment is out of order"));
            }
            Some(_) => rounds.end = rounds.start + 1,
            None if rounds.start != 0 => return Err(Error::Input("expected the next segment")),
            None => {}
        }
        let registrations = &self.prover.verifier.lanes;
        let mut progress = match core::mem::replace(&mut self.phase, Phase::Failed) {
            Phase::Ready => {
                if self.lanes.is_empty() {
                    for (i, &index) in self.order.iter().enumerate() {
                        let lane = &self.prover.lanes[index];
                        let start = Instant::now();
                        self.lanes.push(
                            LaneIvc::start(
                                &lane.assembly,
                                &lane.setup,
                                self.prover.folding_backend(),
                                &ZERO,
                            )
                            .map_err(Error::Ivc)?,
                        );
                        self.timings[i].ivc += start.elapsed();
                    }
                }
                let mut progress = Vec::with_capacity(self.order.len());
                for (i, (ivc, trace)) in self.lanes.iter().zip(execution.traces).enumerate() {
                    let lane = &registrations[self.order[i]];
                    progress.push(Progress {
                        start: trace.start.clone(),
                        length: trace.steps.len() as u32,
                        accepted: 0,
                        prior: ivc
                            .state()
                            .try_into()
                            .expect("joint history has four coordinates"),
                        initial: trace.start.boundary(&lane.shape)?,
                        ram: trace.start.ram.clone(),
                        commitment: ZERO,
                        state: trace.start.initial.clone(),
                    });
                }
                progress
            }
            Phase::Active(progress) => progress,
            Phase::Failed => return Err(Error::Failed),
        };
        self.advance(&mut progress, execution.traces, rounds.end)?;
        if progress.iter().all(|lane| lane.accepted == lane.length) {
            let mut claims = Vec::with_capacity(progress.len());
            for (i, lane) in progress.into_iter().enumerate() {
                let shape = &self.prover.verifier.lanes[self.order[i]].shape;
                let terminal = shape.root_from_commitment(lane.commitment, &lane.state)?;
                let root = self.lanes[i]
                    .state()
                    .try_into()
                    .expect("joint history has four coordinates");
                self.frames[i].push([lane.initial, terminal, root]);
                claims.push(Claim {
                    steps: lane.length,
                    final_state: lane.state,
                    ram_commitment: lane.commitment,
                });
            }
            self.claims.push(claims);
            self.phase = Phase::Ready;
        } else {
            self.phase = Phase::Active(progress);
        }
        Ok(())
    }

    fn complete(&self) -> Result<(), Error> {
        match self.phase {
            Phase::Failed => return Err(Error::Failed),
            Phase::Active(_) => return Err(Error::Input("execution is incomplete")),
            Phase::Ready if self.claims.is_empty() => return Err(Error::Input("run is empty")),
            Phase::Ready => {}
        }
        Ok(())
    }

    /// Compress the completed prefix without consuming it. Empty, incomplete and
    /// failed runs cannot be compressed.
    pub fn compress(&self) -> Result<Proof, Error> {
        self.complete()?;
        let runs = self
            .order
            .iter()
            .zip(&self.lanes)
            .map(|(&index, lane)| (&self.prover.verifier.lanes[index].key, lane))
            .collect::<Vec<_>>();
        let proof =
            compress_lane_ivc(&self.prover.compression, &runs).map_err(Error::Compression)?;
        Ok(Proof {
            claims: self.claims.clone(),
            compressed: proof.to_bytes(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{fold_width, lane_threads, new_folds};

    #[test]
    fn split_equal_folds_when_some_lanes_would_get_only_one_worker() {
        assert_eq!(fold_width(4, 3), 2);
        assert_eq!(fold_width(4, 4), 4);
        assert_eq!(fold_width(12, 3), 3);
        assert_eq!(fold_width(1, 1), 1);
    }
    use alloc::vec;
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
}

#[cfg(test)]
mod engine_tests {
    use super::{CompressError, Engine, ExecutionPlan};

    #[test]
    fn cpu_skips_gpu_initialization_and_auto_recovers_from_failure() {
        let cpu = ExecutionPlan::resolve(Engine::Cpu, || panic!("opened a GPU for a CPU prover"));
        assert!(cpu.unwrap().compression.is_none());

        assert_eq!(Engine::default(), Engine::Auto);
        let auto = ExecutionPlan::resolve(Engine::Auto, || {
            Err(CompressError::Gpu("folding initialization failed".into()))
        });
        assert!(auto.unwrap().compression.is_none());
        let ineligible = ExecutionPlan::resolve(Engine::Auto, || Ok(None));
        assert!(ineligible.unwrap().compression.is_none());
    }

    #[test]
    fn explicit_gpu_rejects_an_unsupported_build_or_failed_initialization() {
        let metal = cfg!(all(
            feature = "metal",
            target_os = "macos",
            target_arch = "aarch64"
        ));
        let cuda = cfg!(all(
            feature = "cuda",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ));
        for (engine, supported) in [(Engine::Cuda, cuda), (Engine::Metal, metal)] {
            let mut attempted = false;
            let failure = CompressError::Gpu("folding initialization failed".into());
            let result = ExecutionPlan::resolve(engine, || {
                attempted = true;
                Err(failure.clone())
            });
            assert_eq!(attempted, supported);
            if supported {
                assert_eq!(result.err(), Some(failure));
                assert!(matches!(
                    ExecutionPlan::resolve(engine, || Ok(None)),
                    Err(CompressError::Gpu(_))
                ));
            } else {
                assert!(matches!(result, Err(CompressError::Gpu(_))));
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "release compression on an Apple Silicon Metal device"]
    fn metal_and_cpu_share_checkpoints_and_report_device_loss() {
        use super::{Error, Execution, Prover, Verifier};
        use crate::joint::tests::{circuit, setup, trace};
        use alloc::vec;

        let setup = setup();
        let load = |engine| Prover::load_with_engine(&setup, vec![circuit(0)], engine).unwrap();
        let metal = load(Engine::Metal);
        let cpu = load(Engine::Cpu);
        assert!(cpu.compression.masked_committer().is_none());
        let device = metal.compression.masked_committer().unwrap();
        let order = [0; 4];
        let traces = [5, 7, 8, 9].map(|state| trace(9, state, &[(None, state), (None, state)]));
        let starts = traces.each_ref().map(|trace| trace.start.clone());
        let mut run = metal.start(&order).unwrap();
        run.push(&Execution::new(&traces).unwrap()).unwrap();
        let proof = run.compress().unwrap();
        let verifier = Verifier::load(&setup, vec![circuit(0)]).unwrap();
        verifier.verify(&order, &[&starts], &proof).unwrap();

        let resumed = cpu.resume(&run.checkpoint().unwrap()).unwrap();
        device.lose_devices();
        assert!(matches!(
            run.compress(),
            Err(Error::Compression(CompressError::Gpu(_)))
        ));
        assert_eq!(resumed.compress().unwrap(), proof);
    }
}
