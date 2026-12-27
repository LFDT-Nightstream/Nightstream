use std::{
    path::Path,
    sync::mpsc::{RecvTimeoutError, channel},
    time::Duration,
};

use pgl_starstream::{
    Coroutine, Fq,
    live::{Transaction, TransactionCircuits},
};
use synthetic::{INTERLEAVING_STATE, run};

mod synthetic;

fn prove(wasm_runs: u32, interleaving_steps: usize) {
    let states = |steps| -> Vec<_> {
        (0..=steps)
            .map(|i| vec![Fq::reduce(u64::from(i > 0)); INTERLEAVING_STATE.len()])
            .collect()
    };
    let wasm: Vec<_> = (0..wasm_runs)
        .map(|i| {
            (
                Coroutine::Utxo(i),
                run(&INTERLEAVING_STATE, &states(1), [5, i]),
            )
        })
        .collect();
    let interleaving = run(&INTERLEAVING_STATE, &states(interleaving_steps), [3, 4]);
    let templates: Vec<_> = wasm.iter().take(1).map(|(_, run)| run).collect();
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let prover = TransactionCircuits::load_public(&fprime, &templates, &interleaving)
        .unwrap()
        .into_prover()
        .unwrap();
    let joint = || {
        let mut run = prover.start();
        run.push(&Transaction::public(&wasm, &interleaving))
            .unwrap();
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
    for wasm_runs in [0, 2, 4, 5] {
        for interleaving_steps in [1, 2] {
            let (done, finished) = channel();
            let proof = std::thread::spawn(move || {
                prove(wasm_runs, interleaving_steps);
                let _ = done.send(());
            });
            let outcome = finished.recv_timeout(Duration::from_secs(300));
            assert_ne!(
                outcome,
                Err(RecvTimeoutError::Timeout),
                "{wasm_runs} WASM runs, {interleaving_steps} interleaving steps"
            );
            proof.join().unwrap();
        }
    }
}
