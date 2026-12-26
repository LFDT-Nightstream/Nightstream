use std::{collections::BTreeMap, path::Path};

use pgl_starstream::{
    Coroutine, EntryCall, Fq, Run, TransactionReject, TransactionStatement,
    live::{LiveError, RunProver, RunStart, TransactionProver, TransactionVerifier},
    transaction_commitment,
};
use synthetic::{INTERLEAVING_STATE, run};

mod synthetic;

const WASM_STATE: [&str; 12] = [
    "COL_ACTIVATION_FINISHED",
    "COL_HOST_FRAME_DEPTH",
    "COL_HOST_AWAITING",
    "COL_HOST_SUSPEND_PENDING",
    "COL_OBJECT_ACTIVE",
    "COL_HOST_EVENTS_REMAINING",
    "COL_HOST_EVENT_SLOT_CURSOR",
    "COL_TRAPPED",
    "COL_COMM_CHAIN[0]",
    "COL_COMM_CHAIN[1]",
    "COL_COMM_CHAIN[2]",
    "COL_COMM_CHAIN[3]",
];

fn create() -> (TransactionStatement, Vec<(Coroutine, Run)>, Run) {
    let word = |x: u64| Fq::reduce(x);
    let statement = TransactionStatement {
        entry: EntryCall { script: [5; 8], arguments: [1, 2, 3, 4] },
        inputs: vec![],
        outputs: vec![],
    };
    let roots = [(Coroutine::Coord(1), [11, 12, 13, 14]), (Coroutine::Utxo(0), [21, 22, 23, 24])]
        .map(|(id, root)| (id, root.map(word)));
    let by_id: BTreeMap<_, _> = roots.iter().map(|(id, root)| (id.packed().unwrap(), *root)).collect();
    let io = transaction_commitment(&statement, &by_id).unwrap();
    let wasm = roots
        .iter()
        .zip([[5, 6], [8, 9]])
        .map(|(&(id, root), ram)| {
            let mut finished = vec![Fq::ZERO; WASM_STATE.len()];
            finished[0] = Fq::ONE;
            finished[8..].copy_from_slice(&root);
            (id, run(&WASM_STATE, &[vec![Fq::ZERO; WASM_STATE.len()], finished], ram))
        })
        .collect();
    let begun = vec![Fq::ZERO; INTERLEAVING_STATE.len()];
    let mut running = begun.clone();
    running[3] = Fq::ONE;
    let mut finished = begun.clone();
    finished[3] = word(2);
    finished[4..].copy_from_slice(&io);
    (statement, wasm, run(&INTERLEAVING_STATE, &[begun, running, finished], [3, 4]))
}

fn start(run: &Run) -> RunStart {
    let columns = run.app_in.start as usize..run.app_in.end as usize;
    RunStart {
        geometry: run.geometry,
        rom: run.rom.clone(),
        ram: run.ram.clone(),
        initial: run.steps[0][columns].to_vec(),
    }
}

#[test]
#[ignore = "proves a create against the v1 lane package"]
fn native_create_proves_and_verifies_the_joint_and_standalone_proofs() {
    let (statement, wasm, interleaving) = create();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let templates = [&wasm[0].1];
    let prover = TransactionProver::load_sizes(&fprime, &templates, &interleaving).unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&interleaving);

    let proof = prover.prove_public(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3, "a claim a run");
    assert!(proof.joint.starts_with(b"PGL\x0f\x01"));
    assert_eq!(proof.standalone.len(), 3, "one joint lane per run");
    assert_eq!(
        prover
            .verify(&statement, &starts, &il_start, &proof)
            .unwrap()
            .standalone
            .len(),
        3
    );
    let joint = prover.prove_public(&wasm, &interleaving, false).unwrap();
    assert_eq!(proof.joint, joint.joint);
    assert!(joint.standalone.is_empty());
    let mut rom_store = interleaving.clone();
    rom_store.ops[1][0].is_ram = false;
    assert!(matches!(
        prover.prove_public(&wasm, &rom_store, false),
        Err(LiveError::Input("store to ROM"))
    ));
    assert!(
        prover
            .verify(&statement, &starts, &il_start, &joint)
            .unwrap()
            .standalone
            .is_empty()
    );
    drop(prover);
    let verifier = TransactionVerifier::load_sizes(&fprime, &templates, &interleaving).unwrap();
    verifier
        .verify(&statement, &starts, &il_start, &proof)
        .unwrap();

    let mut other_transaction = statement.clone();
    other_transaction.entry.arguments[0] ^= 1;
    assert!(matches!(
        verifier.verify(&other_transaction, &starts, &il_start, &proof),
        Err(LiveError::Transaction(TransactionReject::Commitment))
    ));
    let mut invalid_diagnostic = proof.clone();
    invalid_diagnostic.standalone[0].pop();
    assert!(matches!(
        verifier.verify(&statement, &starts, &il_start, &invalid_diagnostic),
        Err(LiveError::Standalone { run: 0, .. })
    ));
    let mut duplicate = starts.clone();
    duplicate[1].0 = duplicate[0].0;
    assert!(matches!(
        verifier.verify(&statement, &duplicate, &il_start, &proof),
        Err(LiveError::Transaction(TransactionReject::Coroutine {
            run: 1
        }))
    ));

    let refused = |starts: &[_], proof: &_| {
        assert!(matches!(
            verifier.verify(&statement, starts, &il_start, proof),
            Err(LiveError::Transaction(TransactionReject::Proof(_)))
        ));
    };
    let mut truncated = proof.clone();
    truncated.runs[2].steps -= 1;
    assert!(matches!(
        verifier.verify(&statement, &starts, &il_start, &truncated),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let mut changed = starts.clone();
    changed[0].1.initial[0] += Fq::ONE;
    refused(&changed, &proof);
    let mut changed = starts.clone();
    changed[0].1.rom[0] ^= 1;
    assert!(matches!(
        verifier.verify(&statement, &changed, &il_start, &proof),
        Err(LiveError::Input(
            "the WASM program image and geometry have no trusted circuit"
        ))
    ));
    let mut changed = starts.clone();
    changed[0].1.ram[0] ^= 1;
    refused(&changed, &proof);
    let mut altered_il = il_start.clone();
    *altered_il.rom.last_mut().unwrap() ^= 1;
    assert!(matches!(
        verifier.verify(&statement, &starts, &altered_il, &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    for index in 0..proof.runs.len() {
        let mut altered = proof.clone();
        altered.runs[index].final_ram[0] ^= 1;
        refused(&starts, &altered);
    }
}

#[test]
#[ignore = "loads the v1 lane package for joint and incremental proving"]
fn exported_runs_must_use_the_registered_auxiliary_and_operation_columns() {
    const LAYOUT_ERROR: &str = "the live witness layout differs from the trusted application";
    let (_, _, mut template) = create();
    let end = template.op_slots.end;
    template.app_aux = end + 1..end + 2;
    template.variables += 2;
    template.declared_boolean.extend([false; 2]);
    for row in &mut template.steps {
        row.extend([Fq::ZERO; 2]);
    }

    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let joint = TransactionProver::load_sizes(&fprime, &[], &template).unwrap();
    let prover = RunProver::load(&fprime, &template, None).unwrap();
    let cpu = protogalattice::Cpu::default();
    let start = start(&template);
    let mut fold = prover.start(&cpu, &start).unwrap();

    let mut moved_aux = template.clone();
    moved_aux.app_aux = end..end + 1;
    let mut moved_ops = template.clone();
    moved_ops.op_slots = template.op_slots.start + 1..end + 1;
    for run in [moved_aux, moved_ops] {
        assert!(matches!(
            joint.prove_public(&[], &run, false),
            Err(LiveError::Input(LAYOUT_ERROR))
        ));
        assert!(matches!(
            fold.push(&run),
            Err(LiveError::Input(LAYOUT_ERROR))
        ));
    }
    fold.push(&template).unwrap();
    let last = &template.steps[1][template.app_out.start as usize..template.app_out.end as usize];
    let proof = fold.compress(last).unwrap();
    prover.verifier().verify(&start, &proof).unwrap();
}

#[test]
#[ignore = "proves a run against the v1 lane package"]
fn a_fold_stays_usable_after_it_refuses_a_part_with_an_invalid_later_step() {
    let (_, _, good) = create();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = RunProver::load(&fprime, &good, None).unwrap();
    let cpu = protogalattice::Cpu::default();
    let start = start(&good);
    let mut fold = prover.start(&cpu, &start).unwrap();

    let mut narrow = good.clone();
    narrow.steps[1].pop();
    assert!(matches!(
        fold.push(&narrow),
        Err(LiveError::Input("a step has a different witness width"))
    ));
    let mut rom_store = good.clone();
    rom_store.ops[1][0].is_ram = false;
    assert!(matches!(fold.push(&rom_store), Err(LiveError::Input("store to ROM"))));

    fold.push(&good).unwrap();
    assert!(matches!(
        fold.push(&good),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let last = &good.steps[1][good.app_out.start as usize..good.app_out.end as usize];
    let proof = fold.compress(last).unwrap();
    prover.verifier().verify(&start, &proof).unwrap();
}
