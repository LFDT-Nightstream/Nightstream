use std::{
    env,
    path::{Path, PathBuf},
};

use pgl_runs::{
    Segment,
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

/// The export's runs of one transaction in directory order, the WASM runs and then the
/// interleaving, whose segments the export names `interleaving`.
fn runs(root: &Path) -> (Vec<Vec<Segment>>, Vec<Segment>) {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|dir| dir.join("segment0/meta.json").is_file())
        .collect();
    dirs.sort();
    let (interleaving, wasm): (Vec<_>, Vec<_>) = dirs.iter().map(|dir| segments(dir)).partition(|run| run[0].name == "interleaving");
    let [interleaving] = <[_; 1]>::try_from(interleaving).expect("one interleaving run");
    (wasm, interleaving)
}

#[test]
#[ignore = "needs the create transaction fixture and the Small and interleaving Lean packages"]
fn native_create_proves_and_verifies_the_joint_and_standalone_proofs() {
    let (wasm, interleaving) = runs(&fixture("PGL_STARSTREAM_EXPORT").join("create"));
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package_v2");
    let small = fixture("PGL_MEMORY_SMALL");
    let il = fixture("PGL_MEMORY_INTERLEAVING");
    let packages = [WasmPackage {
        name: "small",
        dir: &small,
        template: &wasm[0][0],
    }];
    let context = CreateContext::load_sizes(&fprime, &packages, &il, &interleaving[0]).unwrap();
    let starts: Vec<_> = wasm.iter().map(|segments| start(&segments[0])).collect();
    let il_start = start(&interleaving[0]);

    let proof = context.prove(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3);
    assert_eq!(proof.standalone.len(), 3);
    let verified = context.verify(&starts, &il_start, &proof).unwrap();
    assert_eq!(verified.timings().standalone.len(), 3);
    let runs = verified.wasm().iter().chain([verified.interleaving()]);
    let templates = wasm.iter().chain([&interleaving]).map(|run| &run[0]);
    for (((run, claim), start), template) in runs.zip(&proof.runs).zip(starts.iter().chain([&il_start])).zip(templates) {
        assert_eq!((run.claim().zn, &run.claim().final_state), (claim.zn, &claim.final_state), "the proof's claims, in order");
        assert_eq!((run.initial(), run.names()), (&start.initial[..], &template.state[..]), "each run's trusted start and state names");
    }
    let joint = context.prove(&wasm, &interleaving, false).unwrap();
    assert_eq!(proof.joint, joint.joint);
    assert!(joint.standalone.is_empty());
    assert!(context.verify(&starts, &il_start, &joint).unwrap().timings().standalone.is_empty());
    drop(context);
    let verifier = CreateVerifier::load_sizes(&fprime, &packages, &il, &interleaving[0]).unwrap();
    verifier.verify(&starts, &il_start, &proof).unwrap();
}
