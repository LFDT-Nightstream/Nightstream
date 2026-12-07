use std::{
    env,
    path::{Path, PathBuf},
};

use pgl_starstream::{
    Segment, Transaction,
    live::{CreateContext, CreateVerifier, RunStart, WasmPackage},
    run_segments,
};

fn fixture(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must name the fixture directory"))
}

fn segments(path: &Path) -> Vec<Segment> {
    run_segments(path).unwrap().iter().map(|p| Segment::read(p).unwrap()).collect()
}

fn start(segment: &Segment) -> RunStart {
    let columns = segment.app_in.start as usize..segment.app_in.end as usize;
    RunStart {
        plan: segment.plan().unwrap(),
        initial: segment.steps[0][columns].to_vec(),
    }
}

#[test]
#[ignore = "needs the create transaction fixture and the Small and interleaving Lean packages"]
fn native_create_proves_and_verifies_the_joint_and_standalone_proofs() {
    let root = fixture("PGL_STARSTREAM_EXPORT").join("create");
    let tx = Transaction::read(&root.join("transaction.json")).unwrap();
    let wasm: Vec<_> = tx
        .runs
        .iter()
        .filter_map(|r| r.coroutine.map(|id| (id, segments(&root.join(&r.name)))))
        .collect();
    let il = tx.runs.iter().find(|r| r.coroutine.is_none()).unwrap();
    let interleaving = segments(&root.join(&il.name));
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package_v2");
    let small = fixture("PGL_MEMORY_SMALL");
    let il = fixture("PGL_MEMORY_INTERLEAVING");
    let packages = [WasmPackage {
        name: "small",
        dir: &small,
        template: &wasm[0].1[0],
    }];
    let context = CreateContext::load_sizes(&fprime, &packages, &il, &interleaving[0]).unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, segments)| (*id, start(&segments[0]))).collect();
    let il_start = start(&interleaving[0]);

    let proof = context.prove(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3);
    assert_eq!(proof.standalone.len(), 3);
    assert_eq!(context.verify(&tx.statement, &starts, &il_start, &proof).unwrap().standalone.len(), 3);
    let joint = context.prove(&wasm, &interleaving, false).unwrap();
    assert_eq!(proof.joint, joint.joint);
    assert!(joint.standalone.is_empty());
    assert!(context.verify(&tx.statement, &starts, &il_start, &joint).unwrap().standalone.is_empty());
    drop(context);
    let verifier = CreateVerifier::load_sizes(&fprime, &packages, &il, &interleaving[0]).unwrap();
    verifier.verify(&tx.statement, &starts, &il_start, &proof).unwrap();
}
