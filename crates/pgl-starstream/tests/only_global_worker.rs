use std::{
    path::Path,
    sync::mpsc::{RecvTimeoutError, channel},
    time::Duration,
};

use pgl_starstream::live::{Transaction, TransactionProver};
use synthetic::{execution, template};

mod synthetic;

fn prove(wasm_runs: u32, wasm_steps: usize, interleaving_steps: usize) {
    let wasm_template = template(wasm_steps);
    let il_template = template(interleaving_steps);
    let wasm: Vec<_> = (0..wasm_runs)
        .map(|id| (id, execution(&wasm_template, [5, id], 7)))
        .collect();
    let interleaving = execution(&il_template, [3, 4], 7);
    let templates = (wasm_runs > 0).then_some(&wasm_template);
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionProver::load(&fprime, templates.as_slice(), &il_template).unwrap();
    let joint = || {
        let mut run = prover.start();
        run.push(&Transaction::new(&wasm, &interleaving)).unwrap();
        run.compress().unwrap().joint
    };
    let on_the_worker = || {
        assert_eq!(rayon::current_thread_index(), Some(0));
        joint()
    };
    let (first, second) = rayon::join(on_the_worker, on_the_worker);
    assert_eq!(first, second);
    assert_eq!(first, joint());
}

#[test]
#[ignore = "proves against the v1 lane package"]
fn the_only_global_rayon_worker_can_prove_twice_at_once() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    for (wasm_runs, wasm_steps) in [(0, 1), (2, 1), (2, 2), (4, 1), (5, 1)] {
        for interleaving_steps in [1, 2] {
            let (done, finished) = channel();
            let proof = std::thread::spawn(move || {
                prove(wasm_runs, wasm_steps, interleaving_steps);
                let _ = done.send(());
            });
            let outcome = finished.recv_timeout(Duration::from_secs(300));
            assert_ne!(
                outcome,
                Err(RecvTimeoutError::Timeout),
                "{wasm_runs} WASM runs of {wasm_steps} steps, {interleaving_steps} interleaving steps"
            );
            proof.join().unwrap();
        }
    }
}
