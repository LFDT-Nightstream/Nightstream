use std::time::{Duration, Instant};

use protogalattice::joint;

use super::{
    CompressError, Coroutine, Fq, LiveError, MemoryGeometry, OpSlot, ProveTimings, Run, RunClaim,
    RunTimings, TransactionProof, TransactionProver, TransactionStatement, TransactionVerifier,
    WitnessLayout,
    application::{Execution, op_slot},
    operation,
};

#[derive(Clone, Copy)]
enum Source<'a> {
    Export(&'a Run),
    Application(&'a Execution),
}

impl Source<'_> {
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
    wasm: Vec<(Option<u32>, Source<'a>)>,
    interleaving: Source<'a>,
}

impl<'a> Transaction<'a> {
    /// Native executions in Starstream coroutine order. Each start supplies fresh memory and application state.
    pub fn new(wasm: &'a [(u32, Execution)], interleaving: &'a Execution) -> Self {
        Self {
            wasm: wasm
                .iter()
                .map(|(id, run)| (Some(*id), Source::Application(run)))
                .collect(),
            interleaving: Source::Application(interleaving),
        }
    }

    /// Exported traces in Starstream coroutine order. Each run supplies its own initial memory.
    pub fn public(wasm: &'a [(Coroutine, Run)], interleaving: &'a Run) -> Self {
        Self {
            wasm: wasm
                .iter()
                .map(|(id, run)| (id.packed(), Source::Export(run)))
                .collect(),
            interleaving: Source::Export(interleaving),
        }
    }
}

impl WitnessLayout {
    fn step(
        &self,
        geometry: MemoryGeometry,
        row: &[Fq],
        slots: impl ExactSizeIterator<Item = Result<OpSlot, LiveError>>,
        previous: Option<&joint::Step>,
    ) -> Result<joint::Step, LiveError> {
        if row.len() != self.variables {
            return Err(LiveError::Input("a step has a different witness width"));
        }
        if slots.len() != geometry.b_ops {
            return Err(LiveError::Input("a step has a different operation count"));
        }
        if let Some(previous) = previous
            && previous.final_state != row[self.app_in.start as usize..self.app_in.end as usize]
        {
            return Err(LiveError::Input(
                "a step differs from the previous step's output state",
            ));
        }
        Ok(joint::Step {
            inputs: self.inputs.iter().map(|&v| row[v as usize]).collect(),
            operations: slots
                .map(|slot| operation(geometry, &slot?))
                .collect::<Result<_, _>>()?,
            final_state: row[self.app_out.start as usize..self.app_out.end as usize].to_vec(),
        })
    }

    fn translate(
        &self,
        trace: Source<'_>,
        verifier: &TransactionVerifier,
        program: usize,
    ) -> Result<joint::Trace, LiveError> {
        let geometry = verifier.programs[program].geometry;
        let app_in = self.app_in.start as usize..self.app_in.end as usize;
        let mut steps = Vec::with_capacity(trace.len());
        let (ram, initial) = match trace {
            Source::Export(run) => {
                if run.rom != verifier.shape(program).rom()
                    || run.geometry != geometry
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
                if run.statement.steps != run.steps.len() as u64 || run.ops.len() != run.steps.len()
                {
                    return Err(LiveError::Input("a run has a different step count"));
                }
                for (row, ops) in run.steps.iter().zip(&run.ops) {
                    steps.push(self.step(
                        geometry,
                        row,
                        ops.iter().copied().map(Ok),
                        steps.last(),
                    )?);
                }
                (&run.ram, &run.steps[0][app_in])
            }
            Source::Application(run) => {
                verifier.check_program(program, &run.start)?;
                if run.steps[0].values.get(app_in) != Some(run.start.initial.as_slice()) {
                    return Err(LiveError::Input(
                        "the first step differs from the run's initial state",
                    ));
                }
                for step in &run.steps {
                    steps.push(self.step(
                        geometry,
                        &step.values,
                        step.ops.iter().copied().map(op_slot),
                        steps.last(),
                    )?);
                }
                (&run.start.ram, run.start.initial.as_slice())
            }
        };
        if ram.len() != 1 << geometry.mu {
            return Err(LiveError::Input("a run has a different RAM size"));
        }
        Ok(joint::Trace {
            start: joint::Start {
                ram: ram.clone(),
                initial: initial.to_vec(),
            },
            steps,
        })
    }
}

/// In-memory proving state. Dropping it discards all progress.
pub struct TransactionRun<'a> {
    pub(super) prover: &'a TransactionProver,
    pub(super) inner: Option<joint::Run<'a>>,
    roles: Vec<u32>,
    preparation: Vec<Duration>,
}

impl TransactionProver {
    /// Start an empty run. The first push establishes the order and programs of the lanes.
    pub fn start(&self) -> TransactionRun<'_> {
        TransactionRun {
            prover: self,
            inner: None,
            roles: Vec::new(),
            preparation: Vec::new(),
        }
    }
}

impl TransactionRun<'_> {
    /// Append one independent execution, keeping each lane's program and role fixed.
    /// Validate every lane before folding. A preflight error leaves progress intact.
    /// An error during folding invalidates this run. Start a new run in that case.
    pub fn push(&mut self, tx: &Transaction<'_>) -> Result<(), LiveError> {
        let verifier = self.prover.verifier();
        let order = verifier.order(tx.wasm.iter().map(|(role, source)| {
            let (geometry, rom) = source.program();
            (*role, geometry, rom)
        }))?;
        let mut first = None;
        let run = match &mut self.inner {
            Some(run) => {
                if run.order().len() != order.programs.len() {
                    return Err(LiveError::Input("the number of lanes changed"));
                }
                if run.order() != order.programs || self.roles != order.roles {
                    return Err(LiveError::Input("a lane changed program or role"));
                }
                run
            }
            None => first.insert(
                self.prover
                    .inner
                    .start(&order.programs)
                    .map_err(LiveError::joint)?,
            ),
        };
        let sources = tx
            .wasm
            .iter()
            .map(|(_, source)| *source)
            .chain([tx.interleaving]);
        let lengths: Vec<_> = sources.clone().map(|s| s.len()).collect();
        run.check_lengths(&lengths).map_err(LiveError::joint)?;
        let mut traces = Vec::with_capacity(lengths.len());
        let mut preparation = Vec::with_capacity(lengths.len());
        for (program, source) in order.programs.into_iter().zip(sources) {
            let start = Instant::now();
            traces.push(self.prover.layouts[program].translate(source, verifier, program)?);
            preparation.push(start.elapsed());
        }
        let execution = joint::Execution::new(&traces).map_err(LiveError::joint)?;
        let result = run.push(&execution).map_err(LiveError::joint);
        if result.is_err() && !run.is_failed() {
            return result;
        }
        if let Some(first) = first {
            self.inner = Some(first);
            self.roles = order.roles;
            self.preparation = preparation;
        } else if result.is_ok() {
            for (total, elapsed) in self.preparation.iter_mut().zip(preparation) {
                *total += elapsed;
            }
        }
        result
    }

    /// Compress a complete prefix without consuming it or writing any data to storage.
    pub fn compress(&self) -> Result<TransactionProof, LiveError> {
        let run = self
            .inner
            .as_ref()
            .ok_or(LiveError::Compression(CompressError::Layout("no claim")))?;
        let start = Instant::now();
        let proof = run.compress().map_err(LiveError::joint)?;
        let timings = ProveTimings {
            joint: start.elapsed(),
            runs: run
                .timings()
                .iter()
                .zip(&self.preparation)
                .map(|(lane, &elapsed)| RunTimings {
                    witness: lane.witness + elapsed,
                    ivc: lane.ivc,
                })
                .collect(),
        };
        let runs = proof
            .claims
            .into_iter()
            .flatten()
            .map(|claim| RunClaim {
                steps: claim.steps,
                final_state: claim.final_state,
                memory: claim.ram_commitment,
            })
            .collect();
        Ok(TransactionProof {
            joint: proof.compressed,
            runs,
            timings,
        })
    }

    /// Public history frames in lane order. Each frame contains the start, end and cumulative history.
    pub fn histories(&self) -> Result<Vec<Vec<[[u64; 4]; 3]>>, LiveError> {
        let Some(run) = &self.inner else {
            return Ok(Vec::new());
        };
        Ok(run
            .histories()
            .map_err(LiveError::joint)?
            .iter()
            .map(|frames| frames.iter().map(|f| f.map(|v| v.map(Fq::get))).collect())
            .collect())
    }
}
