mod checkpoint;

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use crate::compress::ProverKey;
use crate::{
    Cpu, Fq, JointMemoryError, JointMemoryShape, LaneAssembly, LaneIvc, LaneSetup, MemoryOperation,
    Secret, compress_lane_ivc,
};

use super::{
    Circuit, Claim, Error, INDEX_BITS, Proof, Registration, Root, Setup, Start, Verifier, ZERO,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub(super) inputs: Vec<Fq>,
    pub(super) operations: Vec<MemoryOperation>,
    pub(super) final_state: Vec<Fq>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Trace {
    pub(super) start: Start,
    pub(super) steps: Vec<Step>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Position {
    execution: usize,
    round: usize,
}

pub(super) struct Execution<'a> {
    traces: &'a [Trace],
    segment: Option<Position>,
}

impl<'a> Execution<'a> {
    pub(super) fn new(traces: &'a [Trace]) -> Result<Self, Error> {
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

    pub(super) fn segments(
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
    assembly: Arc<LaneAssembly>,
    setup: LaneSetup,
}

pub(super) struct Prover {
    verifier: Verifier,
    lanes: Vec<ProvingLane>,
    compression: ProverKey,
    cpu: Cpu,
}

impl Prover {
    pub(super) fn load(setup: &Setup, circuits: &[Circuit]) -> Result<Self, Error> {
        let (verifier, assemblies) =
            Verifier::register(setup, circuits, |assembly| Arc::new(assembly.clone()))?;
        let (compression, commitment) =
            ProverKey::deferred_pinned(&setup.seed, verifier.pinned.blocks())
                .map_err(Error::Compression)?;
        let mut lanes = Vec::with_capacity(assemblies.len());
        for (assembly, registration) in assemblies.into_iter().zip(&verifier.lanes) {
            let mut setup = registration.key.prover_setup();
            if !setup.share_commitment_key(&commitment) {
                return Err(Error::Input("lane and compression commitment keys differ"));
            }
            lanes.push(ProvingLane { assembly, setup });
        }
        Ok(Self {
            verifier,
            lanes,
            compression,
            cpu: Cpu::default(),
        })
    }

    pub(super) fn start(&self) -> Run<'_> {
        Run {
            prover: self,
            lanes: Vec::new(),
            phase: Phase::Ready,
            starts: Vec::new(),
            claims: Vec::new(),
        }
    }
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
    state: Vec<Fq>,
}

impl Progress {
    fn advance(
        &mut self,
        shape: &JointMemoryShape,
        ivc: &mut LaneIvc<'_>,
        step: &Step,
    ) -> Result<(), Error> {
        let mut witness =
            shape.public_witness(&self.ram, &self.state, &step.inputs, &step.operations)?;
        witness.private_inputs.extend(self.prior.map(Secret::new));
        witness.private_inputs.extend(self.initial.map(Secret::new));
        witness.private_inputs.extend(
            (0..INDEX_BITS)
                .map(|bit| Secret::new(Fq::reduce(u64::from((self.accepted >> bit) & 1)))),
        );
        ivc.step(&witness.private_inputs).map_err(Error::Ivc)?;
        self.accepted += 1;
        let terminal = shape.committed_root(&witness.ram, &step.final_state)?;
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

pub(super) struct Run<'a> {
    prover: &'a Prover,
    lanes: Vec<LaneIvc<'a>>,
    phase: Phase,
    starts: Vec<Vec<Start>>,
    claims: Vec<Vec<Claim>>,
}

impl Run<'_> {
    fn remaining(&self, traces: &[Trace]) -> Result<Range<usize>, Error> {
        let active = match &self.phase {
            Phase::Ready => None,
            Phase::Active(progress) => Some(progress),
            Phase::Failed => return Err(Error::Failed),
        };
        let registrations = &self.prover.verifier.lanes;
        if traces.len() != registrations.len() {
            return Err(Error::Input("lane count differs from the registration"));
        }
        let mut first = 0;
        let mut end = 0;
        let mut layout = Vec::with_capacity(traces.len());
        for (i, (trace, lane)) in traces.iter().zip(registrations).enumerate() {
            let length =
                u32::try_from(trace.steps.len()).map_err(|_| Error::Input("lane is too long"))?;
            let accepted = if let Some(progress) = active {
                if progress[i].start != trace.start || progress[i].length != length {
                    return Err(Error::Input("capture starts or lengths changed"));
                }
                progress[i].accepted
            } else {
                0
            };
            first = first.max(accepted as usize);
            end = end.max(trace.steps.len());
            let prior = self.lanes.get(i).map_or(0, LaneIvc::steps) - accepted;
            layout.push((&lane.key, lane.total(prior, length)?));
            lane.check_trace(trace)?;
        }
        self.prover
            .compression
            .check_lane_layout(&layout)
            .map_err(Error::Compression)?;
        Ok(first..end)
    }

    pub(super) fn push(&mut self, execution: &Execution<'_>) -> Result<(), Error> {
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
                    for lane in &self.prover.lanes {
                        self.lanes.push(
                            LaneIvc::start(&lane.assembly, &lane.setup, &self.prover.cpu, &ZERO)
                                .map_err(Error::Ivc)?,
                        );
                    }
                }
                let mut progress = Vec::with_capacity(registrations.len());
                for ((ivc, lane), trace) in
                    self.lanes.iter().zip(registrations).zip(execution.traces)
                {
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
                        state: trace.start.initial.clone(),
                    });
                }
                progress
            }
            Phase::Active(progress) => progress,
            Phase::Failed => return Err(Error::Failed),
        };
        for round in rounds {
            for (i, trace) in execution.traces.iter().enumerate() {
                if let Some(step) = trace.steps.get(round) {
                    progress[i].advance(&registrations[i].shape, &mut self.lanes[i], step)?;
                }
            }
        }
        if progress.iter().all(|lane| lane.accepted == lane.length) {
            let mut starts = Vec::with_capacity(progress.len());
            let mut claims = Vec::with_capacity(progress.len());
            for (lane, registration) in progress.into_iter().zip(registrations) {
                starts.push(lane.start);
                claims.push(Claim {
                    steps: lane.length,
                    final_state: lane.state,
                    ram_commitment: registration.shape.ram_commitment(&lane.ram)?,
                });
            }
            self.starts.push(starts);
            self.claims.push(claims);
            self.phase = Phase::Ready;
        } else {
            self.phase = Phase::Active(progress);
        }
        Ok(())
    }

    pub(super) fn compress(&self) -> Result<Proof, Error> {
        match self.phase {
            Phase::Failed => return Err(Error::Failed),
            Phase::Active(_) => return Err(Error::Input("execution is incomplete")),
            Phase::Ready if self.claims.is_empty() => return Err(Error::Input("run is empty")),
            Phase::Ready => {}
        }
        let runs = self
            .prover
            .verifier
            .lanes
            .iter()
            .zip(&self.lanes)
            .map(|(registration, lane)| (&registration.key, lane))
            .collect::<Vec<_>>();
        let proof =
            compress_lane_ivc(&self.prover.compression, &runs).map_err(Error::Compression)?;
        Ok(Proof {
            claims: self.claims.clone(),
            compressed: proof.to_bytes(),
        })
    }
}
