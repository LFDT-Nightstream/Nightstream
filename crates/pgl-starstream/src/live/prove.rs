use std::time::{Duration, Instant};

use pgl_application::nebula::live::Step;
use protogalattice::{JointMemoryShape, Secret, compress_lane_ivc};

use super::{
    Coroutine, Fq, INDEX_BITS, LaneIvc, LiveError, MemoryGeometry, MemoryOperation, OpSlot,
    ProveTimings, ProverCircuit, Root, Run, RunClaim, RunTimings, TransactionProof,
    TransactionProver, TransactionReject, TransactionStatement, VerifierCircuit, ZERO,
    application::{Execution, op_slot},
    operation,
};

#[derive(Clone, Copy)]
enum Trace<'a> {
    Export(&'a Run),
    Application(&'a Execution),
}

impl Trace<'_> {
    fn program(&self) -> (MemoryGeometry, &[u32]) {
        match self {
            Self::Export(run) => (run.geometry, &run.rom),
            Self::Application(run) => (run.start.geometry, &run.start.rom),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Export(run) => run.steps.len(),
            Self::Application(run) => run.steps.len(),
        }
    }
}

pub(super) struct PreparedStep<'a> {
    row: &'a [Fq],
    operations: Vec<MemoryOperation>,
}

impl ProverCircuit {
    fn prepare_step<'a>(
        &self,
        geometry: MemoryGeometry,
        row: &'a [Fq],
        slots: impl ExactSizeIterator<Item = Result<OpSlot, LiveError>>,
    ) -> Result<PreparedStep<'a>, LiveError> {
        if row.len() != self.variables {
            return Err(LiveError::Input("a step has a different witness width"));
        }
        if slots.len() != geometry.b_ops {
            return Err(LiveError::Input("a step has a different operation count"));
        }
        let operations = slots
            .map(|slot| operation(geometry, &slot?))
            .collect::<Result<_, _>>()?;
        Ok(PreparedStep { row, operations })
    }

    pub(super) fn prepare_exported_step<'a>(
        &self,
        geometry: MemoryGeometry,
        row: &'a [Fq],
        ops: &[OpSlot],
    ) -> Result<PreparedStep<'a>, LiveError> {
        self.prepare_step(geometry, row, ops.iter().copied().map(Ok))
    }

    pub(super) fn prepare_application_step<'a>(
        &self,
        geometry: MemoryGeometry,
        step: &'a Step,
    ) -> Result<PreparedStep<'a>, LiveError> {
        self.prepare_step(
            geometry,
            &step.values,
            step.ops.iter().copied().map(op_slot),
        )
    }

    pub(super) fn witness(
        &self,
        verifier: &VerifierCircuit,
        ram: &[u32],
        step: &PreparedStep<'_>,
    ) -> Result<protogalattice::MemoryWitness, LiveError> {
        let inputs = self
            .inputs
            .iter()
            .map(|&v| step.row[v as usize])
            .collect::<Vec<_>>();
        let input = self.app_in.start as usize..self.app_in.end as usize;
        verifier
            .shape
            .public_witness(ram, &step.row[input], &inputs, &step.operations)
            .map_err(LiveError::Joint)
    }
}

struct PreparedLane<'a, 's> {
    program: usize,
    role: Option<u32>,
    run: PreparedRun<'a, 's>,
    initial: Root,
}

struct PreparedRun<'a, 's> {
    circuit: &'a ProverCircuit,
    verifier: &'a VerifierCircuit,
    ram: &'s [u32],
    steps: Vec<PreparedStep<'s>>,
    preparation: Duration,
}

impl<'a, 's> PreparedRun<'a, 's> {
    fn new(
        circuit: &'a ProverCircuit,
        verifier: &'a VerifierCircuit,
        trace: Trace<'s>,
    ) -> Result<Self, LiveError> {
        let start = Instant::now();
        let geometry = verifier.geometry;
        let (ram, steps) = match trace {
            Trace::Export(run) => {
                circuit.check_export_layout(verifier, run)?;
                let steps = run
                    .steps
                    .iter()
                    .zip(&run.ops)
                    .map(|(row, ops)| circuit.prepare_exported_step(geometry, row, ops))
                    .collect::<Result<Vec<_>, _>>()?;
                (&run.ram, steps)
            }
            Trace::Application(run) => {
                verifier.check_program(&run.start)?;
                let app_in = circuit.app_in.start as usize..circuit.app_in.end as usize;
                if run.steps[0].values.get(app_in) != Some(run.start.initial.as_slice()) {
                    return Err(LiveError::Input(
                        "the first step differs from the run's initial state",
                    ));
                }
                let steps = run
                    .steps
                    .iter()
                    .map(|step| circuit.prepare_application_step(geometry, step))
                    .collect::<Result<Vec<_>, _>>()?;
                (&run.start.ram, steps)
            }
        };
        if ram.len() != 1 << geometry.mu {
            return Err(LiveError::Input("a run has a different RAM size"));
        }
        Ok(Self {
            circuit,
            verifier,
            ram,
            steps,
            preparation: start.elapsed(),
        })
    }

    fn advance(&self, lane: &mut Lane<'a>, initial: Root) -> Result<(), LiveError> {
        let mut ram = self.ram.to_vec();
        let prior = lane.frames.last().map_or(ZERO, |frame| frame[2]);
        lane.timings.witness += self.preparation;
        for (index, step) in self.steps.iter().enumerate() {
            let start = Instant::now();
            let mut witness = self.circuit.witness(self.verifier, &ram, step)?;
            witness.private_inputs.extend(prior.map(Secret::new));
            witness.private_inputs.extend(initial.map(Secret::new));
            witness.private_inputs.extend(
                (0..INDEX_BITS).map(|bit| Secret::new(Fq::reduce(((index >> bit) & 1) as u64))),
            );
            lane.timings.witness += start.elapsed();
            let start = Instant::now();
            lane.ivc
                .step(&witness.private_inputs)
                .map_err(LiveError::Ivc)?;
            ram = witness.ram;
            lane.timings.ivc += start.elapsed();
        }
        let shape = &self.verifier.shape;
        let claim = RunClaim {
            steps: self.steps.len() as u32,
            final_state: self.steps[self.steps.len() - 1].row
                [self.circuit.app_out.start as usize..self.circuit.app_out.end as usize]
                .to_vec(),
            memory: shape.ram_commitment(&ram).map_err(LiveError::Joint)?,
        };
        let terminal = self.verifier.terminal(&claim)?;
        let expected = JointMemoryShape::ordered_link(prior, initial, claim.steps, terminal);
        if lane.ivc.state() != expected {
            return Err(LiveError::Input(
                "the joint lane ended at a different boundary",
            ));
        }
        lane.frames.push([initial, terminal, expected]);
        lane.claims.push(claim);
        Ok(())
    }
}

/// A public capture for ledger replay. The digest is ledger metadata, excluded from
/// the DR-041 circuit. The ledger must authenticate it independently.
#[derive(Clone, Debug)]
pub struct CapturedTransaction {
    pub digest: [u8; 32],
    pub statement: TransactionStatement,
    pub wasm: Vec<(Coroutine, Run)>,
    pub interleaving: Run,
}

/// One complete execution per lane, with interleaving last.
pub struct Transaction<'a> {
    wasm: Vec<(Option<u32>, Trace<'a>)>,
    interleaving: Trace<'a>,
}

impl<'a> Transaction<'a> {
    /// Native executions in Starstream coroutine order. Each start supplies fresh memory and application state.
    pub fn new(wasm: &'a [(u32, Execution)], interleaving: &'a Execution) -> Self {
        Self {
            wasm: wasm
                .iter()
                .map(|(id, run)| (Some(*id), Trace::Application(run)))
                .collect(),
            interleaving: Trace::Application(interleaving),
        }
    }

    /// Exported traces in Starstream coroutine order. Each run supplies its own initial memory.
    pub fn public(wasm: &'a [(Coroutine, Run)], interleaving: &'a Run) -> Self {
        Self {
            wasm: wasm
                .iter()
                .map(|(id, run)| (id.packed(), Trace::Export(run)))
                .collect(),
            interleaving: Trace::Export(interleaving),
        }
    }
}

pub(super) struct Lane<'a> {
    pub(super) program: usize,
    pub(super) role: Option<u32>,
    pub(super) ivc: LaneIvc<'a>,
    pub(super) claims: Vec<RunClaim>,
    pub(super) frames: Vec<[Root; 3]>,
    pub(super) timings: RunTimings,
}

/// In-memory proving state. Dropping it discards all progress.
pub struct TransactionRun<'a> {
    pub(super) prover: &'a TransactionProver,
    pub(super) lanes: Option<Vec<Lane<'a>>>,
}

impl TransactionProver {
    /// Start an empty run. The first push establishes the order and programs of the lanes.
    pub fn start(&self) -> TransactionRun<'_> {
        TransactionRun {
            prover: self,
            lanes: Some(Vec::new()),
        }
    }

    fn advance_lanes<'a>(
        &'a self,
        lanes: &mut [Lane<'a>],
        prepared: &[PreparedLane<'a, '_>],
    ) -> Result<(), LiveError> {
        let cpus = &self.cpus_by_thread_count;
        let (mut fresh, mut folding): (Vec<_>, Vec<_>) = lanes
            .iter_mut()
            .zip(prepared)
            .map(|(lane, input)| {
                let folds = new_folds(lane.ivc.steps(), input.run.steps.len());
                (lane, input, folds)
            })
            .partition(|&(_, _, folds)| folds == 0);
        for batch in fresh
            .chunks_mut(cpus.len())
            .chain(folding.chunks_mut(cpus.len()))
        {
            if let [(lane, input, _)] = batch {
                input.run.advance(lane, input.initial)?;
                continue;
            }
            let has_folds = batch[0].2 > 0;
            if has_folds {
                let folds: Vec<_> = batch.iter().map(|job| job.2).collect();
                for ((lane, _, _), count) in batch.iter_mut().zip(lane_threads(cpus.len(), &folds))
                {
                    lane.ivc.use_cpu(&cpus[count - 1]).map_err(LiveError::Ivc)?;
                }
            }
            std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter_mut()
                    .map(|(lane, input, _)| {
                        scope.spawn(move || input.run.advance(lane, input.initial))
                    })
                    .collect();
                for handle in handles {
                    handle.join().expect("live proving thread panicked")?;
                }
                Ok::<_, LiveError>(())
            })?;
            if has_folds {
                for (lane, _, _) in batch {
                    lane.ivc.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn circuit(
        &self,
        program: usize,
    ) -> Result<(&ProverCircuit, &VerifierCircuit), LiveError> {
        let v = self.verifier.circuit(program)?;
        Ok((self.wasm.get(program).unwrap_or(&self.interleaving), v))
    }
}

pub(super) fn new_folds(previous_steps: u32, added_steps: usize) -> usize {
    added_steps - usize::from(previous_steps == 0)
}

pub(super) fn lane_threads(threads: usize, folds: &[usize]) -> Vec<usize> {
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

impl<'a> TransactionRun<'a> {
    pub(super) fn active(&self) -> Result<&[Lane<'a>], LiveError> {
        self.lanes
            .as_deref()
            .ok_or(LiveError::Input("a previous fold failed"))
    }

    /// Append one independent execution, keeping each lane's program and role fixed.
    /// Validate every lane before folding. A preflight error leaves progress intact.
    /// An error during folding invalidates this run. Start a new run in that case.
    pub fn push(&mut self, tx: &Transaction<'_>) -> Result<(), LiveError> {
        let prepared = self.prepare(tx)?;
        let mut lanes = self.lanes.take().expect("validated active run");
        if lanes.is_empty() {
            for lane in &prepared {
                let start = Instant::now();
                let ivc = LaneIvc::start(
                    &lane.run.circuit.assembly,
                    &lane.run.circuit.setup,
                    &self.prover.cpu,
                    &ZERO,
                )
                .map_err(LiveError::Ivc)?;
                lanes.push(Lane {
                    program: lane.program,
                    role: lane.role,
                    ivc,
                    claims: Vec::new(),
                    frames: Vec::new(),
                    timings: RunTimings {
                        ivc: start.elapsed(),
                        ..Default::default()
                    },
                });
            }
        }
        self.prover.advance_lanes(&mut lanes, &prepared)?;
        self.lanes = Some(lanes);
        Ok(())
    }

    fn prepare<'s>(&self, tx: &Transaction<'s>) -> Result<Vec<PreparedLane<'a, 's>>, LiveError> {
        let previous = self.active()?;
        let verifier = &self.prover.verifier;
        if !previous.is_empty() && previous.len() != tx.wasm.len() + 1 {
            return Err(LiveError::Input("the number of lanes changed"));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut inputs = Vec::new();
        let mut counts = Vec::new();
        for (index, (role, trace)) in tx
            .wasm
            .iter()
            .copied()
            .chain([(None, tx.interleaving)])
            .enumerate()
        {
            let program = if index == tx.wasm.len() {
                verifier.wasm.len()
            } else {
                if !role.is_some_and(|id| seen.insert(id)) {
                    return Err(LiveError::Transaction(TransactionReject::Coroutine {
                        run: index,
                    }));
                }
                let (geometry, rom) = trace.program();
                verifier.wasm_index(&geometry, rom)?
            };
            let (circuit, key) = self.prover.circuit(program)?;
            let prior = previous.get(index);
            if prior.is_some_and(|l| l.role != role || l.program != program) {
                return Err(LiveError::Input("a lane changed program or role"));
            }
            let total = key.next_count(prior.map_or(0, |lane| lane.ivc.steps()), trace.len())?;
            counts.push((&key.key, total));
            inputs.push((program, role, circuit, key, trace));
        }
        self.prover
            .compression_key
            .check_lane_layout(&counts)
            .map_err(LiveError::Compression)?;
        let mut prepared = Vec::with_capacity(inputs.len());
        for (program, role, circuit, key, trace) in inputs {
            let run = PreparedRun::new(circuit, key, trace)?;
            let initial = key.initial(
                run.ram,
                &run.steps[0].row[circuit.app_in.start as usize..circuit.app_in.end as usize],
            )?;
            prepared.push(PreparedLane {
                program,
                role,
                run,
                initial,
            });
        }
        Ok(prepared)
    }

    /// Compress a complete prefix without consuming it or writing any data to storage.
    pub fn compress(&self) -> Result<TransactionProof, LiveError> {
        let lanes = self.active()?;
        let mut pairs = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let verifier = self.prover.verifier.circuit(lane.program)?;
            pairs.push((&verifier.key, &lane.ivc));
        }
        let start = Instant::now();
        let joint = compress_lane_ivc(&self.prover.compression_key, &pairs)
            .map_err(LiveError::Compression)?
            .to_bytes();
        let timings = ProveTimings {
            joint: start.elapsed(),
            runs: lanes.iter().map(|l| l.timings.clone()).collect(),
        };
        let runs = (0..lanes.first().map_or(0, |lane| lane.claims.len()))
            .flat_map(|i| lanes.iter().map(move |lane| lane.claims[i].clone()))
            .collect();
        Ok(TransactionProof {
            joint,
            runs,
            timings,
        })
    }

    /// Public history frames in lane order. Each frame contains the start, end and cumulative history.
    pub fn histories(&self) -> Result<Vec<Vec<[[u64; 4]; 3]>>, LiveError> {
        Ok(self
            .active()?
            .iter()
            .map(|lane| {
                lane.frames
                    .iter()
                    .map(|f| f.map(|v| v.map(Fq::get)))
                    .collect()
            })
            .collect())
    }
}
