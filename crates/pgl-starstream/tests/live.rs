use std::{collections::BTreeMap, path::Path};

use pgl_starstream::{
    Coroutine, EntryCall, Form, Fq, MemoryGeometry, OpSlot, R1csRow, Run, Statement,
    TransactionReject, TransactionStatement,
    live::{CreateContext, CreateVerifier, LiveError, RunStart},
    transaction_commitment,
};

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

const INTERLEAVING_STATE: [&str; 8] = [
    "COL_CURR",
    "COL_CALL_SP",
    "COL_INSTANCE_DEPTH",
    "COL_TX_PHASE",
    "COL_IO[0]",
    "COL_IO[1]",
    "COL_IO[2]",
    "COL_IO[3]",
];

/// A run through `states`, whose one application row makes the first state word a bit. Step `i`
/// stores `i + 7` at RAM address 0.
fn run(names: &[&str], states: &[Vec<Fq>], ram: [u32; 2]) -> Run {
    let steps = states.len() - 1;
    let geometry = MemoryGeometry { r: 1, mu: 1, w_ts: 2, b_ops: 1, b_scan: 1, n: steps, s_max: 1 };
    let width = names.len() as u32;
    let op_words = geometry.op_words();
    let variables = 2 * names.len() + op_words;
    let read = 3 + geometry.addr_width();
    let first_out = Form::var(width);
    Run {
        name: "synthetic".into(),
        circuit_rows: 1,
        variables,
        rows: vec![R1csRow { a: first_out.clone(), b: first_out.clone(), c: first_out }],
        app_in: 0..width,
        app_out: width..2 * width,
        app_aux: 2 * width..2 * width,
        op_slots: 2 * width..variables as u32,
        state: names.iter().map(|name| name.to_string()).collect(),
        declared_boolean: vec![false; variables],
        steps: states
            .windows(2)
            .map(|pair| {
                let mut z = pair.concat();
                z.resize(variables, Fq::ZERO);
                z
            })
            .collect(),
        geometry,
        op_words,
        op_fields: [0, 1, 2, 3, read, read + 32, read + 64, geometry.op_width()],
        ops: (0..steps as u64)
            .map(|i| vec![OpSlot { is_write: true, is_ram: true, vw: i + 7, ..OpSlot::default() }])
            .collect(),
        rom: vec![1, 3],
        ram: ram.to_vec(),
        statement: Statement { steps: steps as u64, final_ts: steps as u64, final_root: [Fq::ZERO; 4] },
    }
}

/// A create with a coordinator and a UTXO run of one step each on one program, and an
/// interleaving run of two steps.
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
    let context = CreateContext::load_sizes(&fprime, &templates, &interleaving).unwrap();
    let starts: Vec<_> = wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&interleaving);

    let proof = context.prove_public(&wasm, &interleaving, true).unwrap();
    assert_eq!(proof.runs.len(), 3, "a claim a run");
    assert!(proof.joint.starts_with(b"PGL\x0f\x01"));
    assert_eq!(proof.standalone.len(), 3, "one joint lane per run");
    assert_eq!(
        context
            .verify(&statement, &starts, &il_start, &proof)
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
            .verify(&statement, &starts, &il_start, &joint)
            .unwrap()
            .standalone
            .is_empty()
    );
    drop(context);
    let verifier = CreateVerifier::load_sizes(&fprime, &templates, &interleaving).unwrap();
    verifier
        .verify(&statement, &starts, &il_start, &proof)
        .unwrap();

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
