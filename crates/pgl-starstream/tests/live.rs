use std::{collections::BTreeMap, path::Path};

use pgl_starstream::{
    Coroutine, EntryCall, Fq, Run, TransactionReject, TransactionStatement,
    live::{
        CapturedTransaction, LiveError, MemoryOpening, RunStart, Statement, Transaction,
        TransactionCircuits, TransactionVerifier,
    },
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
        entry: EntryCall {
            script: [5; 8],
            arguments: [1, 2, 3, 4],
        },
        inputs: vec![],
        outputs: vec![],
    };
    let roots = [
        (Coroutine::Coord(1), [11, 12, 13, 14]),
        (Coroutine::Utxo(0), [21, 22, 23, 24]),
    ]
    .map(|(id, root)| (id, root.map(word)));
    let by_id: BTreeMap<_, _> = roots
        .iter()
        .map(|(id, root)| (id.packed().unwrap(), *root))
        .collect();
    let io = transaction_commitment(&statement, &by_id).unwrap();
    let wasm = roots
        .iter()
        .zip([[5, 6], [8, 9]])
        .map(|(&(id, root), ram)| {
            let mut finished = vec![Fq::ZERO; WASM_STATE.len()];
            finished[0] = Fq::ONE;
            finished[8..].copy_from_slice(&root);
            (
                id,
                run(
                    &WASM_STATE,
                    &[vec![Fq::ZERO; WASM_STATE.len()], finished],
                    ram,
                ),
            )
        })
        .collect();
    let begun = vec![Fq::ZERO; INTERLEAVING_STATE.len()];
    let mut running = begun.clone();
    running[3] = Fq::ONE;
    let mut finished = begun.clone();
    finished[3] = word(2);
    finished[4..].copy_from_slice(&io);
    (
        statement,
        wasm,
        run(&INTERLEAVING_STATE, &[begun, running, finished], [3, 4]),
    )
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
fn public_create_proves_and_verifies_one_joint_proof() {
    let (statement, wasm, interleaving) = create();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let templates = [&wasm[0].1];
    let prover = TransactionCircuits::load_public(&fprime, &templates, &interleaving)
        .unwrap()
        .into_prover()
        .unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&interleaving);

    let mut session = prover.start();
    let mut rom_store = interleaving.clone();
    rom_store.ops[1][0].is_ram = false;
    assert!(matches!(
        session.push(&Transaction::public(&wasm, &rom_store)),
        Err(LiveError::Input("store to ROM"))
    ));
    session
        .push(&Transaction::public(&wasm, &interleaving))
        .unwrap();
    let proof = session.compress().unwrap();
    assert_eq!(proof.runs.len(), 3);
    assert!(proof.joint.starts_with(b"PGL\x0f\x01"));
    let checkpoint = session.checkpoint().unwrap();
    let restored = prover.resume(&checkpoint).unwrap();
    assert_eq!(proof.joint, restored.compress().unwrap().joint);
    drop(restored);
    drop(session);
    drop(prover);
    let verifier = TransactionVerifier::load_public(&fprime, &templates, &interleaving).unwrap();
    let verify = |tx: &TransactionStatement, wasm: &[_], il: &RunStart, proof: &_| {
        verifier.verify(&[Statement::public(tx, wasm, il)], proof)
    };
    verify(&statement, &starts, &il_start, &proof).unwrap();

    let mut other_transaction = statement.clone();
    other_transaction.entry.arguments[0] ^= 1;
    assert!(matches!(
        verify(&other_transaction, &starts, &il_start, &proof),
        Err(LiveError::Transaction(TransactionReject::Commitment))
    ));
    let mut duplicate = starts.clone();
    duplicate[1].0 = duplicate[0].0;
    assert!(matches!(
        verify(&statement, &duplicate, &il_start, &proof),
        Err(LiveError::Transaction(TransactionReject::Coroutine {
            run: 1
        }))
    ));

    let refused = |starts: &[_], proof: &_| {
        assert!(matches!(
            verify(&statement, starts, &il_start, proof),
            Err(LiveError::Transaction(TransactionReject::Proof(_)))
        ));
    };
    let mut truncated = proof.clone();
    truncated.runs[2].steps -= 1;
    assert!(matches!(
        verify(&statement, &starts, &il_start, &truncated),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let mut changed = starts.clone();
    changed[0].1.initial[0] += Fq::ONE;
    refused(&changed, &proof);
    let mut changed = starts.clone();
    changed[0].1.rom[0] ^= 1;
    assert!(matches!(
        verify(&statement, &changed, &il_start, &proof),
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
        verify(&statement, &starts, &altered_il, &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    for index in 0..proof.runs.len() {
        let mut altered = proof.clone();
        let MemoryOpening::Ram(ram) = &mut altered.runs[index].memory else {
            panic!()
        };
        ram[0] ^= 1;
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
    let prover = TransactionCircuits::load_public(&fprime, &[], &template)
        .unwrap()
        .into_prover()
        .unwrap();
    let mut fold = prover.start();
    let mut moved_aux = template.clone();
    moved_aux.app_aux = end..end + 1;
    let mut moved_ops = template.clone();
    moved_ops.op_slots = template.op_slots.start + 1..end + 1;
    for run in [moved_aux, moved_ops] {
        assert!(matches!(
            fold.push(&Transaction::public(&[], &run)),
            Err(LiveError::Input(LAYOUT_ERROR))
        ));
    }
    fold.push(&Transaction::public(&[], &template)).unwrap();
    fold.compress().unwrap();
}

#[test]
#[ignore = "proves a run against the v1 lane package"]
fn a_fold_stays_usable_after_it_refuses_a_part_with_an_invalid_later_step() {
    let (_, _, good) = create();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionCircuits::load_public(&fprime, &[], &good)
        .unwrap()
        .into_prover()
        .unwrap();
    let mut fold = prover.start();
    let mut narrow = good.clone();
    narrow.steps[1].pop();
    assert!(matches!(
        fold.push(&Transaction::public(&[], &narrow)),
        Err(LiveError::Input("a step has a different witness width"))
    ));
    let mut rom_store = good.clone();
    rom_store.ops[1][0].is_ram = false;
    assert!(matches!(
        fold.push(&Transaction::public(&[], &rom_store)),
        Err(LiveError::Input("store to ROM"))
    ));

    fold.push(&Transaction::public(&[], &good)).unwrap();
    assert!(matches!(
        fold.push(&Transaction::public(&[], &good)),
        Err(LiveError::Input("invalid joint run length"))
    ));
    fold.compress().unwrap();
}

#[test]
#[ignore = "proves independent transactions with distinct IDs and initial images"]
fn histories_bind_order_ids_and_both_memory_images() {
    let (statement, wasm, il) = create();
    let mut il = run(
        &INTERLEAVING_STATE,
        &[
            start(&il).initial,
            il.steps[1][il.app_out.start as usize..il.app_out.end as usize].to_vec(),
        ],
        [3, 4],
    );
    il.geometry.n = 1;
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionCircuits::load_history(&fprime, &[&wasm[0].1], &il)
        .unwrap()
        .into_prover()
        .unwrap();
    let captures = [1u8, 2, 3].map(|i| {
        let mut wasm = wasm.clone();
        wasm[0].1.ram[0] = u32::from(i);
        let mut interleaving = il.clone();
        interleaving.ops[0][0].vw = u64::from(i);
        CapturedTransaction {
            digest: [i; 32],
            statement: statement.clone(),
            wasm,
            interleaving,
        }
    });
    let mut session = prover.start();
    session.push(&Transaction::history(&captures[0])).unwrap();
    let mut wrong = captures[1].clone();
    wrong.wasm.swap(0, 1);
    assert!(session.push(&Transaction::history(&wrong)).is_err());
    let mut wrong = captures[1].clone();
    wrong.statement.entry.arguments[0] ^= 1;
    assert!(session.push(&Transaction::history(&wrong)).is_err());
    let mut wrong = captures[1].clone();
    wrong.wasm[0].1.rom[0] ^= 1;
    assert!(session.push(&Transaction::history(&wrong)).is_err());
    session.push(&Transaction::history(&captures[1])).unwrap();
    let checkpoint = session.checkpoint().unwrap();
    let prefix = session.compress().unwrap();
    session.push(&Transaction::history(&captures[2])).unwrap();
    let proof = session.compress().unwrap();
    let mut resumed = prover.resume(&checkpoint).unwrap();
    resumed.push(&Transaction::history(&captures[2])).unwrap();
    assert_eq!(proof.joint, resumed.compress().unwrap().joint);
    let frames = session.histories().unwrap();
    assert_eq!(frames, resumed.histories().unwrap());
    assert_ne!(frames[0][0][0], frames[0][1][0]);
    assert_eq!(frames[0][0][1], frames[0][1][1]);
    assert_ne!(frames[2][0][1], frames[2][1][1]);
    let wasm_starts = captures.each_ref().map(|tx| {
        tx.wasm
            .iter()
            .map(|(id, run)| (*id, start(run)))
            .collect::<Vec<_>>()
    });
    let il_start = start(&il);
    let statements = |starts: &[Vec<_>; 3], digests: &[[u8; 32]; 3], proof: &_| {
        let inputs = (0..digests.len())
            .map(|i| Statement::history(&digests[i], &statement, &starts[i], &il_start))
            .collect::<Vec<_>>();
        prover.verifier().verify(&inputs, proof)
    };
    let digests = captures.each_ref().map(|tx| tx.digest);
    let first_two =
        [0, 1].map(|i| Statement::history(&digests[i], &statement, &wasm_starts[i], &il_start));
    prover.verifier().verify(&first_two, &prefix).unwrap();
    statements(&wasm_starts, &digests, &proof).unwrap();
    let reordered = [1, 0, 2].map(|i| {
        Statement::history(
            &digests[i],
            &captures[i].statement,
            &wasm_starts[i],
            &il_start,
        )
    });
    assert!(prover.verifier().verify(&reordered, &proof).is_err());
    let mut wrong = digests;
    wrong[1][31] ^= 1;
    assert!(statements(&wasm_starts, &wrong, &proof).is_err());
    let mut altered = wasm_starts.clone();
    altered[1][0].1.ram[0] ^= 1;
    assert!(statements(&altered, &digests, &proof).is_err());
    let mut altered = proof.clone();
    let MemoryOpening::Ram(ram) = &mut altered.runs[5].memory else {
        panic!()
    };
    ram[0] ^= 1;
    assert!(statements(&wasm_starts, &digests, &altered).is_err());
}
