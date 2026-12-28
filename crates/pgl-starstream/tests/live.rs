use std::path::Path;

use pgl_starstream::{
    Fq, Run, TransactionReject,
    live::{
        LiveError, RunStart, Statement, Transaction, TransactionProver, TransactionVerifier,
        application::Execution,
    },
};
use synthetic::{execution, template};

mod synthetic;

fn wasm_runs(template: &Run, initial_word: u32) -> [(u32, Execution); 2] {
    [
        (4, execution(template, [initial_word, 6], 7)),
        (9, execution(template, [8, 9], 7)),
    ]
}

#[test]
#[ignore = "proves three native executions against the v1 lane package"]
fn one_joint_proof_binds_the_wasm_and_interleaving_runs() {
    let wasm_template = template(1);
    let il_template = template(2);
    let wasm = wasm_runs(&wasm_template, 5);
    let interleaving = execution(&il_template, [3, 4], 7);
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let templates = [&wasm_template];
    let prover = TransactionProver::load(&fprime, &templates, &il_template).unwrap();
    let starts = wasm.each_ref().map(|(id, run)| (*id, run.start.clone()));
    let il_start = &interleaving.start;

    let mut session = prover.start();
    let mut duplicate = wasm_runs(&wasm_template, 5);
    duplicate[1].0 = duplicate[0].0;
    assert!(matches!(
        session.push(&Transaction::new(&duplicate, &interleaving)),
        Err(LiveError::Transaction(TransactionReject::Coroutine {
            run: 1
        }))
    ));
    session
        .push(&Transaction::new(&wasm, &interleaving))
        .unwrap();
    let proof = session.compress().unwrap();
    assert_eq!(proof.runs.len(), 3);
    assert!(proof.joint.starts_with(b"PGL\x0f\x01"));
    drop(session);
    drop(prover);
    let verifier = TransactionVerifier::load(&fprime, &templates, &il_template).unwrap();
    let verify =
        |wasm: &[_], il: &RunStart, proof: &_| verifier.verify(&[Statement::new(wasm, il)], proof);
    verify(&starts, il_start, &proof).unwrap();

    let mut duplicate = starts.clone();
    duplicate[1].0 = duplicate[0].0;
    assert!(matches!(
        verify(&duplicate, il_start, &proof),
        Err(LiveError::Transaction(TransactionReject::Coroutine {
            run: 1
        }))
    ));

    let refused = |starts: &[_], proof: &_| {
        assert!(matches!(
            verify(starts, il_start, proof),
            Err(LiveError::Transaction(TransactionReject::Proof(_)))
        ));
    };
    let mut truncated = proof.clone();
    truncated.runs[2].steps -= 1;
    assert!(matches!(
        verify(&starts, il_start, &truncated),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let mut changed = starts.clone();
    changed[0].1.initial[0] += Fq::ONE;
    refused(&changed, &proof);
    let mut changed = starts.clone();
    changed[0].1.rom[0] ^= 1;
    assert!(matches!(
        verify(&changed, il_start, &proof),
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
        verify(&starts, &altered_il, &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    for index in 0..proof.runs.len() {
        let mut altered = proof.clone();
        altered.runs[index].memory[0] += Fq::ONE;
        refused(&starts, &altered);
    }
}

#[test]
#[ignore = "proves a run against the v1 lane package"]
fn a_fold_stays_usable_after_it_refuses_a_part_with_an_invalid_later_step() {
    let template = template(2);
    let capture = || execution(&template, [3, 4], 7);
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionProver::load(&fprime, &[], &template).unwrap();
    let mut fold = prover.start();
    let good = capture();
    fold.push(&Transaction::new(&[], &good)).unwrap();
    let mut narrow = capture();
    narrow.steps[1].values.pop();
    assert!(matches!(
        fold.push(&Transaction::new(&[], &narrow)),
        Err(LiveError::Input("a step has a different witness width"))
    ));
    const IS_RAM: usize = 2;
    let mut rom_store = capture();
    rom_store.steps[1].ops[0][IS_RAM] = 0;
    assert!(matches!(
        fold.push(&Transaction::new(&[], &rom_store)),
        Err(LiveError::Input("store to ROM"))
    ));

    fold.push(&Transaction::new(&[], &good)).unwrap();
    let proof = fold.compress().unwrap();
    let statements = [(); 2].map(|_| Statement::new(&[], &good.start));
    prover.verifier().verify(&statements, &proof).unwrap();
}

#[test]
#[ignore = "proves independent executions with distinct initial images"]
fn histories_bind_order_and_both_memory_images() {
    let template = template(1);
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionProver::load(&fprime, &[&template], &template).unwrap();
    let captures = [1, 2, 3].map(|i| (wasm_runs(&template, i), execution(&template, [3, 4], i)));
    let tx = |i: usize| Transaction::new(&captures[i].0, &captures[i].1);
    let mut session = prover.start();
    session.push(&tx(0)).unwrap();
    let mut wrong = wasm_runs(&template, 2);
    wrong.swap(0, 1);
    assert!(matches!(
        session.push(&Transaction::new(&wrong, &captures[1].1)),
        Err(LiveError::Input("a lane changed program or role"))
    ));
    let mut wrong = wasm_runs(&template, 2);
    wrong[0].1.start.rom[0] ^= 1;
    assert!(
        session
            .push(&Transaction::new(&wrong, &captures[1].1))
            .is_err()
    );
    session.push(&tx(1)).unwrap();
    let prefix = session.compress().unwrap();
    session.push(&tx(2)).unwrap();
    let proof = session.compress().unwrap();
    let frames = session.histories().unwrap();
    assert_ne!(frames[0][0][0], frames[0][1][0]);
    assert_eq!(frames[0][0][1], frames[0][1][1]);
    assert_ne!(frames[2][0][1], frames[2][1][1]);
    let starts = captures
        .each_ref()
        .map(|(wasm, _)| wasm.each_ref().map(|(id, run)| (*id, run.start.clone())));
    let il_start = &captures[0].1.start;
    let statements = starts.each_ref().map(|s| Statement::new(s, il_start));
    let verifier = prover.verifier();
    verifier.verify(&statements[..2], &prefix).unwrap();
    verifier.verify(&statements, &proof).unwrap();
    assert!(verifier.verify(&statements[..2], &proof).is_err());
    let reordered = [1, 0, 2].map(|i| Statement::new(&starts[i], il_start));
    assert!(verifier.verify(&reordered, &proof).is_err());
    let mut changed_roles = starts.clone();
    changed_roles[1][0].0 += 1;
    let altered = changed_roles
        .each_ref()
        .map(|s| Statement::new(s, il_start));
    assert!(matches!(
        verifier.verify(&altered, &proof),
        Err(LiveError::Input("a lane changed program or role"))
    ));
    let mut altered_starts = starts.clone();
    altered_starts[1][0].1.ram[0] ^= 1;
    let altered = altered_starts
        .each_ref()
        .map(|s| Statement::new(s, il_start));
    assert!(verifier.verify(&altered, &proof).is_err());
    let mut altered = proof;
    altered.runs[5].memory[0] += Fq::ONE;
    assert!(verifier.verify(&statements, &altered).is_err());
}
