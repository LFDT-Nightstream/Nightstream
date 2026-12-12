use std::{
    env,
    path::{Path, PathBuf},
};

use pgl_starstream::{
    Fq, MemoryPlan, Run, Transaction, TransactionReject,
    live::{CreateContext, CreateVerifier, LiveError, RunStart},
};

fn fixture(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must name the fixture directory"))
}

fn start(run: &Run) -> RunStart {
    let columns = run.app_in.start as usize..run.app_in.end as usize;
    RunStart {
        plan: run.plan().unwrap(),
        initial: run.steps[0][columns].to_vec(),
    }
}

#[test]
#[ignore = "needs the create transaction fixture"]
fn native_create_proves_and_verifies_the_joint_and_standalone_proofs() {
    let root = fixture("PGL_STARSTREAM_EXPORT").join("create");
    let tx = Transaction::read(&root.join("transaction.json")).unwrap();
    let wasm: Vec<_> = tx
        .runs
        .iter()
        .filter_map(|r| {
            r.coroutine
                .map(|id| (id, Run::read(&root.join(&r.name)).unwrap()))
        })
        .collect();
    let il = tx.runs.iter().find(|r| r.coroutine.is_none()).unwrap();
    let interleaving = Run::read(&root.join(&il.name)).unwrap();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let mut templates: Vec<&Run> = Vec::new();
    for (_, run) in &wasm {
        if !templates
            .iter()
            .any(|prior| prior.geometry == run.geometry && prior.rom == run.rom)
        {
            templates.push(run);
        }
    }
    let context = CreateContext::load_sizes(&fprime, &templates, &interleaving).unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&interleaving);

    let proof = context.prove_public(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3, "a claim a run");
    assert!(proof.joint.starts_with(b"PGL\x0f\x01"));
    assert_eq!(proof.standalone.len(), 3, "one joint lane per run");
    assert_eq!(
        context
            .verify(&tx.statement, &starts, &il_start, &proof)
            .unwrap()
            .standalone
            .len(),
        3
    );
    let joint = context.prove_public(&wasm, &interleaving, false).unwrap();
    assert_eq!(proof.joint, joint.joint);
    assert!(joint.standalone.is_empty());
    assert!(
        context
            .verify(&tx.statement, &starts, &il_start, &joint)
            .unwrap()
            .standalone
            .is_empty()
    );
    drop(context);
    let verifier = CreateVerifier::load_sizes(&fprime, &templates, &interleaving).unwrap();
    verifier
        .verify(&tx.statement, &starts, &il_start, &proof)
        .unwrap();

    let refused = |starts: &[_], proof: &_| {
        assert!(matches!(
            verifier.verify(&tx.statement, starts, &il_start, proof),
            Err(LiveError::Transaction(TransactionReject::Proof(_)))
        ));
    };
    let mut truncated = proof.clone();
    truncated.runs[2].steps -= 1;
    assert!(matches!(
        verifier.verify(&tx.statement, &starts, &il_start, &truncated),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let mut changed = starts.clone();
    changed[0].1.initial[0] += Fq::ONE;
    refused(&changed, &proof);
    let original = &starts[0].1.plan;
    for rom_changed in [true, false] {
        let (rom, ram) = original.images();
        let (mut rom, mut ram) = (rom.to_vec(), ram.to_vec());
        if rom_changed {
            rom[0] ^= 1
        } else {
            ram[0] ^= 1
        }
        let mut changed = starts.clone();
        changed[0].1.plan = MemoryPlan::new(*original.geometry(), rom, ram).unwrap();
        if rom_changed {
            assert!(matches!(
                verifier.verify(&tx.statement, &changed, &il_start, &proof),
                Err(LiveError::Input(
                    "the WASM program image and geometry have no trusted circuit"
                ))
            ));
        } else {
            refused(&changed, &proof);
        }
    }
    let mut altered_il = il_start.clone();
    let (rom, ram) = il_start.plan.images();
    let mut altered_rom = rom.to_vec();
    altered_rom[rom.len() - 1] ^= 1;
    altered_il.plan =
        MemoryPlan::new(*il_start.plan.geometry(), altered_rom, ram.to_vec()).unwrap();
    assert!(matches!(
        verifier.verify(&tx.statement, &starts, &altered_il, &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    for index in 0..proof.runs.len() {
        let mut altered = proof.clone();
        altered.runs[index].final_ram[0] ^= 1;
        refused(&starts, &altered);
    }
}
