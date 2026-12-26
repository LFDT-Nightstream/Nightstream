use std::{path::Path, sync::Arc};

use pgl_application::nebula::live::Step;
use protogalattice::{SharedCommitmentKey, compress_finished_runs};

use super::{
    Cpu, Fq, JointBlock, JointMemoryShape, JointTransition, LaneAssembly, LaneIvc, LiveError,
    ProverCircuit, ProverKey, Run, RunStart, RunStatement, SEED, VerificationKey,
    VerifierCircuit, check_joint_kind, packages, prove::PreparedStep, verify_lane_ivc_compressed,
};

/// A single DR-038 lane. The caller checks transaction rules across verified runs.
#[derive(Clone, Debug)]
pub struct RunProof {
    pub steps: u32,
    pub final_state: Vec<Fq>,
    pub ram_commitment: [Fq; 4],
    pub bytes: Vec<u8>,
}

pub struct RunVerifier {
    circuit: VerifierCircuit,
    pinned: VerificationKey,
}

struct Compression {
    prover: ProverKey,
    commitment: SharedCommitmentKey,
}

pub struct RunProver {
    verifier: RunVerifier,
    circuit: ProverCircuit,
    compression: Arc<Compression>,
}

pub struct RunFold<'a> {
    prover: &'a RunProver,
    ivc: LaneIvc<'a>,
    ram: Vec<u32>,
}

fn assemble(
    dir: &Path,
    template: &Run,
) -> Result<(LaneAssembly, JointMemoryShape, Vec<u32>), LiveError> {
    let block = JointBlock::new(template, JointTransition::CommittedBoundary)?;
    let assembly = LaneAssembly::new(packages::fprime(dir)?, block.application, &block.spans)
        .map_err(LiveError::Assembly)?;
    Ok((assembly, block.shape, block.inputs))
}

impl RunVerifier {
    /// Supply the trusted lane package, application relation, layout and full padded ROM.
    /// Returns an error if the application does not fit the package or the key is unpinned.
    pub fn load(fprime_dir: &Path, template: &Run) -> Result<Self, LiveError> {
        let (assembly, shape, _) = assemble(fprime_dir, template)?;
        Self::new(VerifierCircuit::new(assembly, shape, template))
    }

    fn new(circuit: VerifierCircuit) -> Result<Self, LiveError> {
        let pinned = VerificationKey::new(&SEED, circuit.key.lane_key().shape().m())
            .map_err(LiveError::Compression)?;
        Ok(Self { circuit, pinned })
    }

    fn initial(&self, start: &RunStart) -> Result<[Fq; 4], LiveError> {
        self.circuit.check_program(start)?;
        self.circuit
            .shape
            .committed_root(&start.ram, &start.initial)
            .map_err(LiveError::Joint)
    }

    /// Check one proof against the independently authenticated start. Rejects mismatched
    /// programs, invalid lengths and proofs that do not bind both terminal fields.
    pub fn verify(&self, start: &RunStart, proof: &RunProof) -> Result<(), LiveError> {
        self.circuit.check_count(proof.steps as usize)?;
        check_joint_kind(std::iter::once(proof.steps), &proof.bytes)?;
        let initial = self.initial(start)?;
        let terminal = self
            .circuit
            .shape
            .root_from_commitment(proof.ram_commitment, &proof.final_state)
            .map_err(LiveError::Joint)?;
        let statement = RunStatement {
            key: &self.circuit.key,
            steps: proof.steps,
            z0: &initial,
            zn: &terminal,
        };
        verify_lane_ivc_compressed(&self.pinned, &[statement], &proof.bytes)
            .map_err(|reason| LiveError::Standalone { run: 0, reason })
    }
}

impl RunProver {
    /// Supply the same trusted inputs as [`RunVerifier::load`]. A shared prover may use
    /// another ROM but must have the same pinned key. A key mismatch returns an error.
    pub fn load(
        fprime_dir: &Path,
        template: &Run,
        shared: Option<&Self>,
    ) -> Result<Self, LiveError> {
        let (assembly, shape, inputs) = assemble(fprime_dir, template)?;
        let (key, mut circuit) = ProverCircuit::build(assembly, shape, inputs, template);
        let verifier = RunVerifier::new(key)?;
        let compression = if let Some(other) = shared {
            Arc::clone(&other.compression)
        } else {
            let (prover, commitment) =
                ProverKey::deferred_pinned(&SEED, verifier.pinned.blocks())
                    .map_err(LiveError::Compression)?;
            Arc::new(Compression {
                prover,
                commitment,
            })
        };
        if compression.prover.verification_key() != &verifier.pinned
            || !circuit.setup.share_commitment_key(&compression.commitment)
        {
            return Err(LiveError::Input(
                "compression key differs from the registered lane",
            ));
        }
        Ok(Self {
            verifier,
            circuit,
            compression,
        })
    }

    pub fn verifier(&self) -> &RunVerifier {
        &self.verifier
    }

    /// Start a fresh lane. The geometry and padded ROM must match the template.
    pub fn start<'a>(&'a self, cpu: &'a Cpu, start: &RunStart) -> Result<RunFold<'a>, LiveError> {
        let initial = self.verifier.initial(start)?;
        let ivc = LaneIvc::start(&self.circuit.assembly, &self.circuit.setup, cpu, &initial)
            .map_err(LiveError::Ivc)?;
        Ok(RunFold {
            prover: self,
            ivc,
            ram: start.ram.clone(),
        })
    }
}

impl RunFold<'_> {
    /// Append steps and operations in order. Memory continues from the previous step.
    /// Returns an error before folding if the run would exceed its step limit or if the
    /// layout or a memory operation is invalid. If folding fails, discard the fold because
    /// earlier steps may have succeeded.
    pub fn push(&mut self, part: &Run) -> Result<(), LiveError> {
        let circuit = &self.prover.circuit;
        let verifier = &self.prover.verifier.circuit;
        circuit.check_export_layout(verifier, part)?;
        let steps = part.steps.iter().zip(&part.ops);
        self.fold(
            steps.map(|(row, ops)| circuit.prepare_exported_step(verifier.geometry, row, ops)),
        )
    }

    /// Append the next steps that [`pgl_application::nebula::Run::steps`] returned for this
    /// circuit's application and program, in order. Returns an error before folding if the run
    /// would exceed its step limit or if a step's layout or memory operation is invalid.
    /// If folding fails, including when a step breaks the relation, discard the fold because
    /// earlier steps may have succeeded.
    pub fn push_steps(&mut self, steps: &[Step]) -> Result<(), LiveError> {
        let circuit = &self.prover.circuit;
        let geometry = self.prover.verifier.circuit.geometry;
        self.fold(
            steps
                .iter()
                .map(|step| circuit.prepare_application_step(geometry, step)),
        )
    }

    fn fold<'s>(
        &mut self,
        steps: impl ExactSizeIterator<Item = Result<PreparedStep<'s>, LiveError>>,
    ) -> Result<(), LiveError> {
        let RunProver {
            verifier, circuit, ..
        } = self.prover;
        if (self.ivc.steps() as usize)
            .checked_add(steps.len())
            .is_none_or(|total| total > verifier.circuit.max_steps())
        {
            return Err(LiveError::Input("invalid joint run length"));
        }
        for step in steps.collect::<Result<Vec<_>, _>>()? {
            let witness = circuit.witness(&verifier.circuit, &self.ram, &step)?;
            self.ivc
                .step(&witness.private_inputs)
                .map_err(LiveError::Ivc)?;
            self.ram = witness.ram;
        }
        Ok(())
    }

    /// Finish a complete run. Reject incomplete batches or a different final application state.
    pub fn compress(self, final_state: &[Fq]) -> Result<RunProof, LiveError> {
        let circuit = &self.prover.verifier.circuit;
        let steps = circuit.check_count(self.ivc.steps() as usize)?;
        let ram_commitment = circuit
            .shape
            .ram_commitment(&self.ram)
            .map_err(LiveError::Joint)?;
        let terminal = circuit
            .shape
            .root_from_commitment(ram_commitment, final_state)
            .map_err(LiveError::Joint)?;
        if self.ivc.state() != terminal {
            return Err(LiveError::Input(
                "the joint lane ended at a different boundary",
            ));
        }
        let bytes = compress_finished_runs(
            &self.prover.compression.prover,
            vec![(&circuit.key, self.ivc)],
        )
        .map_err(LiveError::Compression)?
        .to_bytes();
        Ok(RunProof {
            steps,
            final_state: final_state.to_vec(),
            ram_commitment,
            bytes,
        })
    }
}
