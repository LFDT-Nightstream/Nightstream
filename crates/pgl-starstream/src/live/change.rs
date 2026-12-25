use std::path::Path;
use std::time::{Duration, Instant};

use protogalattice::{JointTransition, Secret, compress_finished_runs};

use super::{
    Boundaries, Coroutine, CreateCircuits, CreateContext, CreateVerifier, Fq, JointMemoryShape, LaneIvc,
    LiveError, MemoryOperation, Run, RunClaim, RunStart, RunStatement, TransactionReject,
    TransactionStatement, check_boundaries, check_joint_kind, operation,
    verify_lane_ivc_compressed,
};
use crate::convert::joint::JointLayout;

/// One public prover capture. Supply the canonical ledger digest and statement,
/// the same ordered WASM roles in each spend, and full one-step application templates.
/// The ledger is responsible for checking the spent outpoints and amounts.
#[derive(Clone, Debug)]
pub struct ChainTransaction {
    pub digest: [u8; 32],
    pub statement: TransactionStatement,
    pub wasm: Vec<(Coroutine, Run)>,
    pub interleaving: Run,
}

/// The ledger supplies the canonical digest, statement and initial images independently
/// of the proof. WASM starts are ordered Coord(1), Utxo(0), Utxo(1).
#[derive(Clone, Debug)]
pub struct ChangeStatement {
    pub digest: [u8; 32],
    pub statement: TransactionStatement,
    pub wasm: [RunStart; 3],
    pub interleaving: RunStart,
}

const WASM_ROLES: [Coroutine; 3] = [Coroutine::Coord(1), Coroutine::Utxo(0), Coroutine::Utxo(1)];

type Root = [Fq; 4];
const ZERO: Root = [Fq::ZERO; 4];
const STEPS: u32 = 3;

struct Lane<'a> {
    program: usize,
    runs: [&'a Run; 3],
}

struct Chain<'a> {
    wasm: Vec<&'a Run>,
    interleaving: &'a Run,
    lanes: Vec<Lane<'a>>,
    ids: [[Fq; 8]; 3],
}

fn same_template(a: &Run, b: &Run) -> bool {
    a.geometry == b.geometry
        && a.rom == b.rom
        && a.variables == b.variables
        && a.app_in == b.app_in
        && a.app_out == b.app_out
        && a.app_aux == b.app_aux
        && a.state == b.state
        && a.declared_boolean == b.declared_boolean
        && a.op_slots == b.op_slots
        && a.op_fields == b.op_fields
        && a.op_words == b.op_words
        && a.rows == b.rows
}

fn boundaries(run: &Run) -> Result<Boundaries<'_>, LiveError> {
    if run.statement.steps != 1
        || run.steps.len() != 1
        || run.steps[0].len() != run.variables
        || run.ops.len() != 1
        || run.ops[0].len() != run.geometry.b_ops
        || run.rows.is_empty()
    {
        return Err(LiveError::Input(
            "expected a complete one-step public capture",
        ));
    }
    let state = |range: &std::ops::Range<u32>| {
        run.steps[0]
            .get(range.start as usize..range.end as usize)
            .ok_or(LiveError::Input("invalid application state range"))
    };
    Ok(Boundaries {
        names: &run.state,
        initial: state(&run.app_in)?,
        terminal: state(&run.app_out)?,
    })
}

fn digest_words(digest: &[u8; 32]) -> [Fq; 8] {
    let (words, _) = digest.as_chunks::<4>();
    std::array::from_fn(|i| Fq::reduce(u32::from_le_bytes(words[i]).into()))
}

impl<'a> Chain<'a> {
    fn check_change(txs: &'a [ChainTransaction; 3]) -> Result<Self, LiveError> {
        if !txs[0].wasm.iter().map(|r| r.0).eq(WASM_ROLES) {
            return Err(LiveError::Input("unexpected change WASM roles"));
        }
        let chain = Self::check(txs)?;
        if chain.wasm.len() != 1 {
            return Err(LiveError::Input("expected one shared change WASM program"));
        }
        Ok(chain)
    }

    fn check(txs: &'a [ChainTransaction; 3]) -> Result<Self, LiveError> {
        let first = &txs[0];
        if first.wasm.is_empty() {
            return Err(LiveError::Input("missing WASM roles"));
        }
        for tx in txs {
            super::check_batch_count(tx.interleaving.geometry, 1)?;
            for (_, run) in &tx.wasm {
                super::check_batch_count(run.geometry, 1)?;
            }
            if !tx
                .wasm
                .iter()
                .map(|r| r.0)
                .eq(first.wasm.iter().map(|r| r.0))
            {
                return Err(LiveError::Input("WASM roles changed across spends"));
            }
            let wasm = tx
                .wasm
                .iter()
                .map(|(role, run)| Ok((*role, boundaries(run)?)))
                .collect::<Result<Vec<_>, LiveError>>()?;
            check_boundaries(
                &tx.statement,
                wasm.into_iter(),
                boundaries(&tx.interleaving)?,
            )
            .map_err(LiveError::Transaction)?;
        }

        let mut wasm: Vec<&Run> = Vec::new();
        let mut lanes = Vec::new();
        for (index, (_, run)) in first.wasm.iter().enumerate() {
            let program = wasm
                .iter()
                .position(|prior| prior.geometry == run.geometry && prior.rom == run.rom)
                .unwrap_or_else(|| {
                    wasm.push(run);
                    wasm.len() - 1
                });
            lanes.push(Lane {
                program,
                runs: txs.each_ref().map(|tx| &tx.wasm[index].1),
            });
        }
        lanes.push(Lane {
            program: wasm.len(),
            runs: txs.each_ref().map(|tx| &tx.interleaving),
        });
        for lane in &lanes {
            let template = wasm
                .get(lane.program)
                .copied()
                .unwrap_or(&first.interleaving);
            if !lane.runs.iter().all(|run| same_template(template, run)) {
                return Err(LiveError::Input(
                    "a role changed program or application layout",
                ));
            }
        }
        Ok(Self {
            wasm,
            interleaving: &first.interleaving,
            lanes,
            ids: txs.each_ref().map(|tx| digest_words(&tx.digest)),
        })
    }
}

fn opening(run: &Run, state: Boundaries<'_>) -> Result<RunClaim, LiveError> {
    if run.geometry.r > 30
        || run.geometry.mu > 30
        || run.rom.len() != 1 << run.geometry.r
        || run.ram.len() != 1 << run.geometry.mu
    {
        return Err(LiveError::Input("invalid change memory images"));
    }
    let mut ram = run.ram.clone();
    for slot in &run.ops[0] {
        if let MemoryOperation::Store { address, value } = operation(run.geometry, slot)? {
            ram[address - run.rom.len()] = value;
        }
    }
    Ok(RunClaim {
        steps: 1,
        final_state: state.terminal.to_vec(),
        final_ram: ram,
    })
}

/// Exposes final state and RAM for each spend in Coord(1), Utxo(0), Utxo(1),
/// interleaving order. Rejects inconsistent captures, roles or transaction boundaries.
pub fn change_openings(txs: &[ChainTransaction; 3]) -> Result<[[RunClaim; 4]; 3], LiveError> {
    Chain::check_change(txs)?;
    let claims = |tx: &ChainTransaction| {
        let claim = |run: &Run| opening(run, boundaries(run)?);
        Ok([
            claim(&tx.wasm[0].1)?,
            claim(&tx.wasm[1].1)?,
            claim(&tx.wasm[2].1)?,
            claim(&tx.interleaving)?,
        ])
    };
    Ok([claims(&txs[0])?, claims(&txs[1])?, claims(&txs[2])?])
}

impl Lane<'_> {
    fn history(
        &self,
        shape: &JointMemoryShape,
        ids: &[[Fq; 8]; 3],
    ) -> Result<[[Root; 3]; 3], LiveError> {
        let mut history = ZERO;
        let mut frames = [[ZERO; 3]; 3];
        for ((frame, run), &id) in frames.iter_mut().zip(self.runs).zip(ids) {
            let state = boundaries(run)?;
            let initial = shape
                .root(&run.ram, state.initial)
                .map_err(LiveError::Joint)?;
            let claim = opening(run, state)?;
            let terminal = shape
                .root(&claim.final_ram, &claim.final_state)
                .map_err(LiveError::Joint)?;
            history = JointMemoryShape::advance_history(history, id, initial, terminal);
            *frame = [initial, terminal, history];
        }
        Ok(frames)
    }
}

/// Returns each WASM lane followed by interleaving. Each spend gives the initial root,
/// terminal root and resulting history. Rejects invalid captures or transaction boundaries.
pub fn change_histories(txs: &[ChainTransaction; 3]) -> Result<Vec<Vec<[[u64; 4]; 3]>>, LiveError> {
    let chain = Chain::check(txs)?;
    let shapes = chain
        .wasm
        .iter()
        .copied()
        .chain([chain.interleaving])
        .map(|run| JointLayout::new(run).map(|layout| layout.shape))
        .collect::<Result<Vec<_>, _>>()?;
    chain
        .lanes
        .iter()
        .map(|lane| {
            let frames = lane.history(&shapes[lane.program], &chain.ids)?;
            Ok(frames
                .into_iter()
                .map(|frame| frame.map(|root| root.map(Fq::get)))
                .collect())
        })
        .collect()
}

/// An argument for three change spends and the time that each part took.
pub struct ChainProof {
    pub bytes: Vec<u8>,
    /// Folding each spend into the four lanes.
    pub folds: [Duration; 3],
    /// Compressing the four lanes.
    pub compression: Duration,
}

/// Circuits and a prover key that change chains of one program share.
pub struct ChangeProver(CreateContext);

impl ChangeProver {
    /// Build the circuits of `txs` and their prover key. Returns an error for inconsistent
    /// captures or unsupported layouts.
    pub fn load(fprime_dir: &Path, txs: &[ChainTransaction; 3]) -> Result<Self, LiveError> {
        let chain = Chain::check_change(txs)?;
        CreateCircuits::load_with_transition(
            fprime_dir,
            &chain.wasm,
            chain.interleaving,
            JointTransition::History,
        )?
        .into_prover()
        .map(Self)
    }

    /// [`CreateContext::prepare_commitment_key`] for the chain's circuits.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        self.0.prepare_commitment_key(byte_budget)
    }

    /// Advance the four lanes in [`change_openings`] order once per spend, then compress them
    /// together. Returns an error for inconsistent captures, for a program without a loaded
    /// circuit or if proving fails.
    pub fn prove(&self, txs: &[ChainTransaction; 3]) -> Result<ChainProof, LiveError> {
        let chain = Chain::check_change(txs)?;
        let context = &self.0;
        let mut circuits = chain
            .wasm
            .iter()
            .map(|run| {
                let index = context.verifier.wasm_index(&run.geometry, &run.rom)?;
                Ok((&context.wasm[index], &context.verifier.wasm[index]))
            })
            .collect::<Result<Vec<_>, LiveError>>()?;
        circuits.push((&context.interleaving, &context.verifier.interleaving));
        for lane in &chain.lanes {
            let (circuit, verifier) = circuits[lane.program];
            circuit.check_export_layout(verifier, lane.runs[0])?;
        }
        let counts = chain
            .lanes
            .iter()
            .map(|lane| (&circuits[lane.program].1.key, STEPS))
            .collect::<Vec<_>>();
        context
            .prover
            .check_lane_layout(&counts)
            .map_err(LiveError::Compression)?;
        let mut runs = Vec::with_capacity(chain.lanes.len());
        let mut histories = Vec::with_capacity(chain.lanes.len());
        for lane in &chain.lanes {
            let (circuit, verifier) = circuits[lane.program];
            let ivc = LaneIvc::start(&circuit.assembly, &circuit.setup, &*context.folding, &ZERO)
                .map_err(LiveError::Ivc)?;
            runs.push((&verifier.key, ivc));
            histories.push(lane.history(&verifier.shape, &chain.ids)?);
        }
        let mut folds = [Duration::ZERO; 3];
        for (step, (id, elapsed)) in chain.ids.into_iter().zip(&mut folds).enumerate() {
            let start = Instant::now();
            std::thread::scope(|scope| {
                let lanes: Vec<_> = chain
                    .lanes
                    .iter()
                    .zip(&mut runs)
                    .zip(&histories)
                    .map(|((lane, (_, ivc)), frames)| {
                        let (circuit, verifier) = circuits[lane.program];
                        let run = lane.runs[step];
                        scope.spawn(move || {
                            let input = circuit.prepare_exported_step(
                                verifier.geometry,
                                &run.steps[0],
                                &run.ops[0],
                            )?;
                            let mut witness = circuit.witness(verifier, &run.ram, &input)?;
                            witness.private_inputs.extend(id.map(Secret::new));
                            ivc.step(&witness.private_inputs).map_err(LiveError::Ivc)?;
                            if ivc.state() != frames[step][2] {
                                return Err(LiveError::Input(
                                    "joint step disagrees with the public history",
                                ));
                            }
                            Ok(())
                        })
                    })
                    .collect();
                lanes
                    .into_iter()
                    .try_for_each(|lane| lane.join().expect("a lane's thread panicked"))
            })?;
            *elapsed = start.elapsed();
        }
        let start = Instant::now();
        let bytes = compress_finished_runs(&context.prover, runs)
            .map_err(LiveError::Compression)?
            .to_bytes();
        let compression = start.elapsed();
        check_joint_kind([STEPS].into_iter(), &bytes)?;
        Ok(ChainProof {
            bytes,
            folds,
            compression,
        })
    }
}

/// [`ChangeProver::load`] and one [`ChangeProver::prove`], with the errors of both.
pub fn prove_change_chain(
    fprime_dir: &Path,
    txs: &[ChainTransaction; 3],
) -> Result<Vec<u8>, LiveError> {
    let proof = ChangeProver::load(fprime_dir, txs)?.prove(txs)?;
    Ok(proof.bytes)
}

/// Verification keys for three change spends sharing one WASM program.
pub struct ChangeVerifier(CreateVerifier);

impl ChangeVerifier {
    /// Build history keys from the trusted lane package and static application templates
    /// with padded ROM. Rejects trace data and invalid packages or layouts.
    pub fn load(fprime_dir: &Path, wasm: &Run, interleaving: &Run) -> Result<Self, LiveError> {
        for template in [wasm, interleaving] {
            super::check_batch_count(template.geometry, 1)?;
            if template.rows.is_empty()
                || !template.steps.is_empty()
                || !template.ops.is_empty()
                || template.statement.steps != 0
            {
                return Err(LiveError::Input("expected a static change template"));
            }
        }
        CreateVerifier::load_with_transition(
            fprime_dir,
            &[wasm],
            interleaving,
            JointTransition::History,
        )
        .map(Self)
    }

    /// The registered slot count, application input width and ROM for the WASM and
    /// interleaving layouts, in that order, for independent DR-039 boundary checks.
    pub fn layouts(&self) -> [(usize, usize, &[u32]); 2] {
        [&self.0.wasm[0], &self.0.interleaving].map(|c| {
            (
                c.geometry.b_ops,
                c.shape.application_input_width(),
                c.shape.rom(),
            )
        })
    }

    /// Check a kind-15 proof against ledger-authenticated spends and untrusted openings
    /// in [`change_openings`] order. The ledger checks outpoints and amounts.
    /// Rejects invalid boundaries, openings or proofs. Returns parameter digests in lane order.
    pub fn verify(
        &self,
        txs: &[ChangeStatement; 3],
        openings: &[[RunClaim; 4]; 3],
        proof: &[u8],
    ) -> Result<Vec<[u64; 4]>, LiveError> {
        check_joint_kind([STEPS].into_iter(), proof)?;
        let wasm = &self.0.wasm[0];
        let il = &self.0.interleaving;
        let circuits = [wasm, wasm, wasm, il];
        let mut histories = [ZERO; 4];
        for (tx, claims) in txs.iter().zip(openings) {
            let id = digest_words(&tx.digest);
            if claims.iter().any(|claim| claim.steps != 1) {
                return Err(LiveError::Input("expected a one-step change opening"));
            }
            let runs = self
                .0
                .register_runs(tx.wasm.iter(), &tx.interleaving, claims)?;
            for (history, run) in histories.iter_mut().zip(&runs) {
                *history =
                    JointMemoryShape::advance_history(*history, id, run.initial, run.terminal);
            }
            check_boundaries(
                &tx.statement,
                WASM_ROLES
                    .into_iter()
                    .zip(&runs)
                    .map(|(role, run)| (role, run.boundaries)),
                runs[3].boundaries,
            )
            .map_err(LiveError::Transaction)?;
        }
        let statements: [_; 4] = std::array::from_fn(|i| RunStatement {
            key: &circuits[i].key,
            steps: STEPS,
            z0: &ZERO,
            zn: &histories[i],
        });
        verify_lane_ivc_compressed(&self.0.pinned, &statements, proof)
            .map_err(|reject| LiveError::Transaction(TransactionReject::Proof(reject)))?;
        Ok(circuits
            .iter()
            .map(|lane| lane.key.lane_key().pp().words().map(Fq::get))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::digest_words;

    #[test]
    fn transaction_digest_uses_little_endian_words_in_ledger_order() {
        let bytes = std::array::from_fn(|i| i as u8);
        let words = digest_words(&bytes);
        assert_eq!(words[0].get(), 0x03020100);
        assert_eq!(words[7].get(), 0x1f1e1d1c);
    }
}
