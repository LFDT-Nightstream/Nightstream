use std::time::{Duration, Instant};

use pgl_application::nebula::live::Step;
use protogalattice::backend::Backend;
use protogalattice::compress_lane_ivc;

use super::{
    Coroutine, CreateContext, Engine, Fq, LaneIvc, LiveError, LiveProof, MemoryGeometry,
    MemoryOperation, OpSlot, ProveTimings, ProverCircuit, Run, RunClaim, RunTimings,
    VerifierCircuit,
    application::{Execution, op_slot},
    operation,
};
use crate::prove_transaction;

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

struct PreparedRun<'a> {
    circuit: &'a ProverCircuit,
    verifier: &'a VerifierCircuit,
    ram: &'a [u32],
    steps: Vec<PreparedStep<'a>>,
    preparation: Duration,
}

impl<'a> PreparedRun<'a> {
    fn new(
        circuit: &'a ProverCircuit,
        verifier: &'a VerifierCircuit,
        trace: Trace<'a>,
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

    fn prove(&self, backend: &'a dyn Backend) -> Result<(LaneIvc<'a>, RunClaim, RunTimings), LiveError> {
        let start = Instant::now();
        let circuit = self.circuit;
        let verifier = self.verifier;
        let shape = &verifier.shape;
        let input = circuit.app_in.start as usize..circuit.app_in.end as usize;
        let output = circuit.app_out.start as usize..circuit.app_out.end as usize;
        let mut ram = self.ram.to_vec();
        let z0 = shape
            .root(&ram, &self.steps[0].row[input])
            .map_err(LiveError::Joint)?;
        let mut phases = RunTimings {
            witness: self.preparation + start.elapsed(),
            ivc: Duration::ZERO,
        };
        let start = Instant::now();
        let mut ivc =
            LaneIvc::start(&circuit.assembly, &circuit.setup, backend, &z0).map_err(LiveError::Ivc)?;
        phases.ivc += start.elapsed();
        for step in &self.steps {
            let start = Instant::now();
            let witness = circuit.witness(verifier, &ram, step)?;
            phases.witness += start.elapsed();
            let start = Instant::now();
            ivc.step(&witness.private_inputs).map_err(LiveError::Ivc)?;
            ram = witness.ram;
            phases.ivc += start.elapsed();
        }
        let final_state = self.steps[self.steps.len() - 1].row[output].to_vec();
        let zn = shape.root(&ram, &final_state).map_err(LiveError::Joint)?;
        if ivc.state() != zn {
            return Err(LiveError::Input(
                "the joint lane ended at a different boundary",
            ));
        }
        let claim = RunClaim {
            steps: ivc.steps(),
            final_state,
            final_ram: ram,
        };
        Ok((ivc, claim, phases))
    }
}

impl CreateContext {
    /// Prove the WASM instances and the interleaving in one compressed argument.
    /// All traces, application inputs and memory images must be public. Witness generation
    /// uses data-dependent addresses and sorting. Each claim exposes the final RAM.
    pub fn prove_public(
        &self,
        wasm: &[(Coroutine, Run)],
        interleaving: &Run,
        standalone: bool,
    ) -> Result<LiveProof, LiveError> {
        let wasm = wasm.iter().map(|(_, run)| Trace::Export(run));
        self.prove_runs(wasm, Trace::Export(interleaving), standalone)
    }

    /// Prove `wasm`, in the given order, and then `interleaving` in one compressed argument.
    /// All executions must be public. Memory accesses depend on the data, and each claim opens
    /// the final RAM. Returns an error before folding if a program has no loaded circuit, a layout
    /// differs from its circuit or the runs exceed one argument's capacity.
    pub fn prove_executions(
        &self,
        wasm: Vec<Execution>,
        interleaving: Execution,
    ) -> Result<LiveProof, LiveError> {
        self.prove_runs(
            wasm.iter().map(Trace::Application),
            Trace::Application(&interleaving),
            false,
        )
    }

    fn prove_runs<'a>(
        &'a self,
        wasm: impl Iterator<Item = Trace<'a>>,
        interleaving: Trace<'a>,
        standalone: bool,
    ) -> Result<LiveProof, LiveError> {
        let prepared = self.prepare_runs(wasm, interleaving)?;
        let folds = prepared.iter().any(|run| run.steps.len() > 1);
        let completed = if folds && self.prover.engine() == Engine::Cuda {
            prepared
                .iter()
                .map(|run| run.prove(&*self.folding))
                .collect::<Result<_, _>>()?
        } else if let (Some(cpus), [_, _, _]) = (&self.create_cpus, prepared.as_slice()) {
            std::thread::scope(|scope| {
                let handles: Vec<_> = prepared
                    .iter()
                    .zip(cpus)
                    .map(|(run, cpu)| {
                        scope.spawn(move || {
                            let (mut ivc, claim, phases) = run.prove(cpu)?;
                            ivc.use_cpu(&self.cpu).map_err(LiveError::Ivc)?;
                            Ok((ivc, claim, phases))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|worker| worker.join().expect("live proving thread panicked"))
                    .collect::<Result<Vec<_>, LiveError>>()
            })?
        } else {
            prepared
                .iter()
                .map(|run| run.prove(&self.cpu))
                .collect::<Result<_, _>>()?
        };
        let mut timings = ProveTimings::default();
        let mut runs = Vec::with_capacity(completed.len());
        let mut claims = Vec::with_capacity(completed.len());
        for (run, (ivc, claim, phases)) in prepared.into_iter().zip(completed) {
            runs.push((&run.verifier.key, ivc));
            claims.push(claim);
            timings.runs.push(phases);
        }
        self.compress_runs(runs, claims, timings, standalone)
    }

    fn prepare_runs<'a>(
        &'a self,
        wasm: impl Iterator<Item = Trace<'a>>,
        interleaving: Trace<'a>,
    ) -> Result<Vec<PreparedRun<'a>>, LiveError> {
        let inputs = wasm
            .map(|trace| {
                let (geometry, rom) = trace.program();
                let index = self.verifier.wasm_index(&geometry, rom)?;
                Ok((&self.wasm[index], &self.verifier.wasm[index], trace))
            })
            .chain([Ok((
                &self.interleaving,
                &self.verifier.interleaving,
                interleaving,
            ))])
            .collect::<Result<Vec<_>, LiveError>>()?;
        let lanes = inputs
            .iter()
            .map(|(_, verifier, trace)| Ok((&verifier.key, verifier.check_count(trace.len())?)))
            .collect::<Result<Vec<_>, LiveError>>()?;
        self.prover
            .check_lane_layout(&lanes)
            .map_err(LiveError::Compression)?;
        inputs
            .into_iter()
            .map(|(circuit, verifier, trace)| PreparedRun::new(circuit, verifier, trace))
            .collect()
    }

    fn compress_runs(
        &self,
        runs: Vec<(&protogalattice::LaneIvcKey, LaneIvc<'_>)>,
        claims: Vec<RunClaim>,
        mut timings: ProveTimings,
        standalone: bool,
    ) -> Result<LiveProof, LiveError> {
        if !standalone {
            let start = Instant::now();
            let joint = protogalattice::compress_finished_runs(&self.prover, runs)
                .map_err(LiveError::Compression)?
                .to_bytes();
            timings.joint = start.elapsed();
            return Ok(LiveProof {
                joint,
                runs: claims,
                standalone: Vec::new(),
                timings,
            });
        }
        let pairs: Vec<_> = runs.iter().map(|(key, ivc)| (*key, ivc)).collect();
        let start = Instant::now();
        let joint = prove_transaction(&self.prover, &pairs).map_err(LiveError::Compression)?;
        timings.joint = start.elapsed();
        let mut proofs = Vec::with_capacity(pairs.len());
        for run in &pairs {
            let start = Instant::now();
            proofs.push(
                compress_lane_ivc(&self.prover, std::slice::from_ref(run))
                    .map_err(LiveError::Compression)?
                    .to_bytes(),
            );
            timings.standalone.push(start.elapsed());
        }
        Ok(LiveProof {
            joint,
            runs: claims,
            standalone: proofs,
            timings,
        })
    }
}
