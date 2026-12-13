use std::path::Path;

use protogalattice::{JointTransition, Secret, compress_finished_runs};

use super::{
    Boundaries, Coroutine, CreateCircuits, CreateVerifier, Fq, JointMemoryShape, LaneIvc,
    LiveError, MemoryOperation, Registered, Run, TransactionReject, TransactionStatement,
    check_boundaries, check_joint_kind, operation, verify_lane_ivc_compressed,
};
use crate::convert::joint::JointLayout;

/// One trusted public recapture. Supply the canonical ledger digest and statement,
/// the same ordered WASM roles in each spend, and full one-step application templates.
/// The ledger is responsible for checking the spent outpoints and amounts.
#[derive(Clone, Debug)]
pub struct ChainTransaction {
    pub digest: [u8; 32],
    pub statement: TransactionStatement,
    pub wasm: Vec<(Coroutine, Run)>,
    pub interleaving: Run,
}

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
    fn check(txs: &'a [ChainTransaction; 3]) -> Result<Self, LiveError> {
        let first = &txs[0];
        if first.wasm.is_empty() {
            return Err(LiveError::Input("missing WASM roles"));
        }
        for tx in txs {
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
            let mut ram = run.ram.clone();
            for slot in &run.ops[0] {
                if let MemoryOperation::Store { address, value } = operation(run.geometry, slot)? {
                    let index = address
                        .checked_sub(run.rom.len())
                        .ok_or(LiveError::Input("store to ROM"))?;
                    ram[index] = value;
                }
            }
            let terminal = shape.root(&ram, state.terminal).map_err(LiveError::Joint)?;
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

/// Advances every lane once per spend, then compresses all lanes together.
/// Returns an error for inconsistent captures, unsupported layouts or proving failures.
pub fn prove_change_chain(
    fprime_dir: &Path,
    txs: &[ChainTransaction; 3],
) -> Result<Vec<u8>, LiveError> {
    let chain = Chain::check(txs)?;
    let context = CreateCircuits::load_with_transition(
        fprime_dir,
        &chain.wasm,
        chain.interleaving,
        JointTransition::History,
    )?
    .into_prover()?;
    let circuits: Vec<_> = context
        .wasm
        .iter()
        .chain([&context.interleaving])
        .zip(
            context
                .verifier
                .wasm
                .iter()
                .chain([&context.verifier.interleaving]),
        )
        .collect();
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
        let ivc = LaneIvc::start(&circuit.assembly, &circuit.setup, &context.cpu, &ZERO)
            .map_err(LiveError::Ivc)?;
        runs.push((&verifier.key, ivc));
        histories.push(lane.history(&verifier.shape, &chain.ids)?);
    }
    for (step, id) in chain.ids.into_iter().enumerate() {
        for ((lane, (_, ivc)), frames) in chain.lanes.iter().zip(&mut runs).zip(&histories) {
            let (circuit, verifier) = circuits[lane.program];
            let run = lane.runs[step];
            let mut witness = circuit.witness(verifier, &run.ram, &run.steps[0], &run.ops[0])?;
            witness.private_inputs.extend(id.map(Secret::new));
            ivc.step(&witness.private_inputs).map_err(LiveError::Ivc)?;
            if ivc.state() != frames[step][2] {
                return Err(LiveError::Input(
                    "joint step disagrees with the public history",
                ));
            }
        }
    }
    let proof = compress_finished_runs(&context.prover, runs)
        .map_err(LiveError::Compression)?
        .to_bytes();
    check_joint_kind([STEPS].into_iter(), &proof)?;
    Ok(proof)
}

/// Checks one kind-15 proof against three independently recaptured public transactions.
/// Supply authenticated transaction IDs, statements, programs and traces. Rejects any
/// inconsistent capture, invalid transaction boundary or failed compressed proof.
/// Returns the registered parameter digests in lane order for transcript replay.
pub fn verify_change_chain(
    fprime_dir: &Path,
    txs: &[ChainTransaction; 3],
    proof: &[u8],
) -> Result<Vec<[u64; 4]>, LiveError> {
    check_joint_kind([STEPS].into_iter(), proof)?;
    let chain = Chain::check(txs)?;
    let verifier = CreateVerifier::load_with_transition(
        fprime_dir,
        &chain.wasm,
        chain.interleaving,
        JointTransition::History,
    )?;
    let circuits = verifier
        .wasm
        .iter()
        .chain([&verifier.interleaving])
        .collect::<Vec<_>>();
    let mut registered = Vec::new();
    for lane in &chain.lanes {
        let circuit = circuits[lane.program];
        let frames = lane.history(&circuit.shape, &chain.ids)?;
        registered.push(Registered {
            key: &circuit.key,
            steps: STEPS,
            initial: ZERO,
            terminal: frames[2][2],
        });
    }
    let statements = registered
        .iter()
        .map(Registered::statement)
        .collect::<Vec<_>>();
    verify_lane_ivc_compressed(&verifier.pinned, &statements, proof)
        .map_err(|reject| LiveError::Transaction(TransactionReject::Proof(reject)))?;
    Ok(registered
        .iter()
        .map(|lane| lane.key.lane_key().pp().words().map(Fq::get))
        .collect())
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
