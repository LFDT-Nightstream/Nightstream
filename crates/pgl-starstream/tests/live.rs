use std::{
    env,
    path::{Path, PathBuf},
};

use pgl_starstream::{
    Run, Transaction,
    live::{CreateContext, CreateVerifier, RunStart},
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
        .filter_map(|r| r.coroutine.map(|id| (id, Run::read(&root.join(&r.name)).unwrap())))
        .collect();
    let il = tx.runs.iter().find(|r| r.coroutine.is_none()).unwrap();
    let interleaving = Run::read(&root.join(&il.name)).unwrap();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package_v2");
    let templates = [&wasm[0].1];
    let context = CreateContext::load_sizes(&fprime, &templates, &interleaving).unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&interleaving);

    let proof = context.prove_public(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3, "a claim a run");
    assert_eq!(proof.standalone.len(), 3, "one joint lane per run");
    assert_eq!(context.verify(&tx.statement, &starts, &il_start, &proof).unwrap().standalone.len(), 3);
    let joint = context.prove_public(&wasm, &interleaving, false).unwrap();
    assert_eq!(proof.joint, joint.joint);
    assert!(joint.standalone.is_empty());
    assert!(context.verify(&tx.statement, &starts, &il_start, &joint).unwrap().standalone.is_empty());
    drop(context);
    let verifier = CreateVerifier::load_sizes(&fprime, &templates, &interleaving).unwrap();
    verifier.verify(&tx.statement, &starts, &il_start, &proof).unwrap();
}
