use std::time::{Duration, Instant};

use protogalattice::joint;

use super::{
    CompressError, Fq, LiveError, ProveTimings, RunClaim, RunTimings, TransactionProof,
    TransactionProver, WitnessLayout,
    application::{Execution, op_slot},
    operation,
};

/// One complete native execution per lane, with interleaving last.
pub struct Transaction<'a> {
    wasm: &'a [(u32, Execution)],
    interleaving: &'a Execution,
}

impl<'a> Transaction<'a> {
    /// Supply captures in coroutine order, each with fresh memory and application state.
    pub fn new(wasm: &'a [(u32, Execution)], interleaving: &'a Execution) -> Self {
        Self { wasm, interleaving }
    }
}

impl WitnessLayout {
    fn translate(&self, run: &Execution) -> Result<joint::Trace, LiveError> {
        let start = &run.start;
        if start.ram.len() != 1 << start.geometry.mu {
            return Err(LiveError::Input("a run has a different RAM size"));
        }
        let mut steps = Vec::with_capacity(run.steps.len());
        let mut state = start.initial.as_slice();
        let app_in = self.app_in.start as usize..self.app_in.end as usize;
        let app_out = self.app_out.start as usize..self.app_out.end as usize;
        for step in &run.steps {
            if step.values.len() != self.variables {
                return Err(LiveError::Input("a step has a different witness width"));
            }
            if step.ops.len() != start.geometry.b_ops {
                return Err(LiveError::Input("a step has a different operation count"));
            }
            if step.values[app_in.clone()] != *state {
                return Err(LiveError::Input(if steps.is_empty() {
                    "the first step differs from the run's initial state"
                } else {
                    "a step differs from the previous step's output state"
                }));
            }
            state = &step.values[app_out.clone()];
            steps.push(joint::Step {
                inputs: self
                    .inputs
                    .iter()
                    .map(|&v| step.values[v as usize])
                    .collect(),
                operations: step
                    .ops
                    .iter()
                    .map(|&slot| operation(start.geometry, &op_slot(slot)?))
                    .collect::<Result<_, _>>()?,
                final_state: state.to_vec(),
            });
        }
        Ok(joint::Trace {
            start: joint::Start {
                ram: start.ram.clone(),
                initial: start.initial.clone(),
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
        let order = verifier.order(
            tx.wasm
                .iter()
                .map(|(role, execution)| (*role, &execution.start)),
        )?;
        verifier.check_program(verifier.interleaving(), &tx.interleaving.start)?;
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
            .map(|(_, source)| source)
            .chain([tx.interleaving]);
        let lengths: Vec<_> = sources.clone().map(|s| s.steps.len()).collect();
        run.check_lengths(&lengths).map_err(LiveError::joint)?;
        let mut traces = Vec::with_capacity(lengths.len());
        let mut preparation = Vec::with_capacity(lengths.len());
        for (program, source) in order.programs.into_iter().zip(sources) {
            let start = Instant::now();
            traces.push(self.prover.layouts[program].translate(source)?);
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
