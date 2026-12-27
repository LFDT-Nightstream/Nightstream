#[path = "../support/create.rs"]
mod create;
use super::*;
use create::{capture, prover, start, vector};
use protogalattice::{LaneAccumulator, verify_lane};
use serde_json::{Value, from_slice, json};
use sha2::{Digest, Sha256};
const ORDERED: &str = "ordered_create";
const STEPS: u32 = 3;
const HEADER_BYTES: usize = 5;
const INDEX_BYTES: usize = 4;
const COMMITMENT_BYTES: usize = 17 * 64 * 8;

fn words(values: &[Fq]) -> Vec<u64> {
    values.iter().map(|v| v.get()).collect()
}

fn decode_words(bytes: &[u8]) -> Vec<u64> {
    let (words, rest) = bytes.as_chunks();
    assert!(rest.is_empty());
    words.iter().copied().map(u64::from_le_bytes).collect()
}

fn push_two_more(session: &mut TransactionRun<'_>, input: &Transaction<'_>) -> [Vec<Vec<u8>>; 2] {
    [(); 2].map(|_| {
        let checkpoints = session
            .active()
            .unwrap()
            .iter()
            .map(|lane| lane.ivc.checkpoint().unwrap())
            .collect();
        session.push(input).unwrap();
        checkpoints
    })
}

#[test]
#[ignore = "proves three live create transactions in release mode"]
fn create_history_matches_lean() {
    let tx = capture();
    let prover = prover(&tx);
    let mut session = prover.start();
    let input = Transaction::history(&tx);
    session.push(&input).unwrap();
    let prefixes = push_two_more(&mut session, &input);
    let proof = session.compress().unwrap();
    let starts: Vec<_> = tx.wasm.iter().map(|(id, run)| (*id, start(run))).collect();
    let il_start = start(&tx.interleaving);
    let statements =
        [(); 3].map(|_| Statement::history(&tx.digest, &tx.statement, &starts, &il_start));
    prover.verifier().verify(&statements, &proof).unwrap();
    let mut changed = tx.digest;
    changed[31] ^= 1;
    let mut wrong = statements;
    wrong[1] = Statement::history(&changed, &tx.statement, &starts, &il_start);
    assert!(prover.verifier().verify(&wrong, &proof).is_err());
    check_folds("create_history", &tx, &session, prefixes, &proof);
}

fn check_folds(
    group: &str,
    tx: &CapturedTransaction,
    session: &TransactionRun<'_>,
    prefixes: [Vec<Vec<u8>>; 2],
    proof: &TransactionProof,
) {
    let prover = session.prover;
    let read = |name| vector(group, name);
    let expected_history: Value = from_slice(&read("history.json.xz")).unwrap();
    let lanes = session.active().unwrap();
    assert_eq!(lanes.len(), 3);
    assert_eq!(proof.runs.len(), 3 * lanes.len());
    let mut pp = Vec::new();
    let mut aux = Vec::new();
    let mut history = Vec::new();
    let mut folds = Vec::new();
    let mut witnesses = Vec::new();
    let mut fresh = Vec::new();

    let mut endpoints = Vec::new();
    let inputs = tx.wasm.iter().map(|(_, run)| run).chain([&tx.interleaving]);
    for (index, (lane, run)) in lanes.iter().zip(inputs).enumerate() {
        let (circuit, verifier) = prover.circuit(lane.program).unwrap();
        let key = &verifier.key;
        pp.push(key.lane_key().pp().words().map(Fq::get));
        aux.push(verifier.shape.application_input_width());
        let frames = &lane.frames;
        let golden = &expected_history["lanes"][index];
        let ram: Vec<u32> = serde_json::from_value(golden["ram"].clone()).unwrap();
        let opening = if prover.verifier.transition == Transition::Ordered {
            MemoryOpening::Commitment(verifier.shape.ram_commitment(&ram).unwrap())
        } else {
            MemoryOpening::Ram(ram)
        };
        for claims in proof.runs.chunks_exact(lanes.len()) {
            let claim = &claims[index];
            assert_eq!(claim.steps, 1);
            assert_eq!(claim.memory, opening);
            assert_eq!(json!(words(&claim.final_state)), golden["app"]);
        }
        let ops: Vec<_> = run.ops[0]
            .iter()
            .map(|s| {
                [
                    s.pad as u64,
                    s.is_write as u64,
                    s.is_ram as u64,
                    s.addr,
                    s.vr,
                    s.vw,
                    s.rt,
                ]
            })
            .collect();
        history.push(json!({
            "initial": words(&frames[0][0]),
            "terminal": words(&frames[0][1]),
            "history": frames.iter().map(|frame| frame[2].map(Fq::get)).collect::<Vec<_>>(),
            "ops": ops,
        }));

        let prefix = |len: usize| {
            let ivc = LaneIvc::resume(
                &circuit.assembly,
                &circuit.setup,
                &prover.cpu,
                &prefixes[len - 1][index],
            )
            .unwrap();
            assert_eq!(ivc.state(), frames[len - 1][2]);
            ivc
        };
        let mut fold_messages = Vec::new();
        let mut acc = LaneAccumulator::initial(key.lane_key());
        let mut state = key.state_hash(0, &ZERO, &ZERO, &acc);
        folds.push([1, 2].map(|len| {
            let proof = prefix(len).finish().unwrap().unwrap();
            assert!(
                proof.running() == &acc,
                "{} prefix {len} accumulator",
                run.name
            );
            assert_eq!(
                proof.input_state(),
                state,
                "{} prefix {len} input",
                run.name
            );
            let mut hash = Sha256::new();
            for ring in proof.witness() {
                for coefficient in ring.coeffs() {
                    hash.update(coefficient.get().to_le_bytes());
                }
            }
            witnesses.push(format!("{:x}", hash.finalize()));
            let bundle = proof.bundle();
            fold_messages.extend_from_slice(&bundle.fresh().to_bytes()[HEADER_BYTES..]);
            fold_messages.extend_from_slice(bundle.proof());
            acc = verify_lane(key.lane_key(), &acc, &state, bundle).unwrap();
            state = bundle.output_state().to_vec();
            json!({
                "input": words(proof.input_state()),
                "output": words(&state),
                "digest": words(acc.digest()),
                "accumulator": decode_words(&acc.to_bytes()[HEADER_BYTES + INDEX_BYTES..]),
            })
        }));
        let end = frames[2][2];
        fresh.push(words(&key.state_hash(STEPS, &ZERO, &end, &acc)));
        endpoints.push((key, end, acc, state, fold_messages));
    }
    let mut parts = proof.joint.strip_prefix(b"PGL\x0f\x01").unwrap();
    let mut statements = Vec::new();
    let mut messages = Vec::new();
    for (lane, (key, end, acc, state, fold_messages)) in endpoints.iter().enumerate() {
        let bytes = acc.to_bytes();
        parts = parts
            .strip_prefix(&bytes[HEADER_BYTES + INDEX_BYTES..])
            .unwrap_or_else(|| panic!("lane {lane} compressed running accumulator"));
        let (fresh, rest) = parts.split_at(COMMITMENT_BYTES);
        messages.extend_from_slice(fold_messages);
        messages.extend_from_slice(fresh);
        let (input, rest) = rest.split_at(state.len() * 8);
        assert_eq!(decode_words(input), words(state), "lane {lane} fresh input");
        parts = rest;
        statements.push(RunStatement {
            key,
            steps: STEPS,
            z0: &ZERO,
            zn: end,
        });
    }
    verify_lane_ivc_compressed(&prover.verifier.pinned, &statements, &proof.joint).unwrap();
    let expected_folds: Value = from_slice(&read("folds.json.xz")).unwrap();
    let parameters: Value = from_slice(&read("parameters.json")).unwrap();
    let expected: Vec<String> = from_slice(&read("witnesses.json")).unwrap();
    assert_eq!(witnesses, expected, "running witnesses");
    check_words("history.lanes", &json!(history), &expected_history["lanes"]);
    check_words("folds.lanes", &json!(folds), &expected_folds["lanes"]);
    check_words("fresh", &json!(fresh), &expected_folds["fresh"]);
    check_words("parameters", &json!({ "pp": pp, "aux": aux }), &parameters);
    check_bytes(group, "messages.bin", &messages);
    check_bytes(group, "joint.bin", &proof.joint);
}

fn check_bytes(group: &str, name: &str, rust: &[u8]) {
    let expected = vector(group, name);
    assert_eq!(rust.len(), expected.len(), "{name} length");
    for (i, &byte) in rust.iter().enumerate() {
        assert_eq!(byte, expected[i], "{name}[{i}]");
    }
}

fn check_words(path: &str, rust: &Value, expected: &Value) {
    match rust {
        Value::Object(fields) => {
            for (name, field) in fields {
                check_words(&format!("{path}.{name}"), field, &expected[name]);
            }
        }
        Value::Array(values) => {
            let expected = expected
                .as_array()
                .unwrap_or_else(|| panic!("missing array at {path}"));
            assert_eq!(values.len(), expected.len(), "{path} length");
            for (i, value) in values.iter().enumerate() {
                if *value != expected[i] {
                    check_words(&format!("{path}[{i}]"), value, &expected[i]);
                }
            }
        }
        _ => assert_eq!(
            rust.as_u64().unwrap(),
            expected
                .as_u64()
                .unwrap_or_else(|| panic!("missing word at {path}")),
            "{path}"
        ),
    }
}

fn verify_ordered(
    verifier: &TransactionVerifier,
    statements: &[Statement<'_>],
    proof: &TransactionProof,
) {
    verifier.verify(statements, proof).unwrap();
    let mut altered = proof.clone();
    *altered.joint.last_mut().unwrap() ^= 1;
    assert!(matches!(
        verifier.verify(statements, &altered),
        Err(LiveError::Transaction(TransactionReject::Proof(_)))
    ));
}

#[test]
#[ignore = "proves one and three recorded creates with the ordered circuit in release mode"]
fn ordered_create_matches_lean_direct_and_folded_proofs() {
    fn execution(run: &Run) -> application::Execution {
        let ops = run.ops[0]
            .iter()
            .map(|s| {
                [
                    s.pad as u64,
                    s.is_write as u64,
                    s.is_ram as u64,
                    s.addr,
                    s.vr,
                    s.vw,
                    s.rt,
                    0,
                ]
            })
            .collect();
        application::Execution {
            start: start(run),
            steps: vec![pgl_application::nebula::live::Step {
                values: run.steps[0].clone(),
                ops,
            }],
        }
    }

    let tx = capture();
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let mut prover =
        TransactionProver::load_ordered(&package, &[&tx.wasm[0].1], &tx.interleaving).unwrap();
    prover.defer_commitment_key(896 << 20);
    let wasm = tx
        .wasm
        .iter()
        .map(|(role, run)| (role.packed().unwrap(), execution(run)))
        .collect::<Vec<_>>();
    let il = execution(&tx.interleaving);
    let starts = tx
        .wasm
        .iter()
        .map(|(role, run)| (role.packed().unwrap(), start(run)))
        .collect::<Vec<_>>();
    let il_start = start(&tx.interleaving);
    let statements = [(); 3].map(|_| Statement::new(&starts, &il_start));
    let verifier = prover.verifier();
    let mut session = prover.start();
    let input = Transaction::new(&wasm, &il);
    session.push(&input).unwrap();
    let direct = session.compress().unwrap();
    assert!(direct.joint.starts_with(b"PGL\x11\x01"));
    verify_ordered(verifier, &statements[..1], &direct);
    check_bytes(ORDERED, "direct.bin", &direct.joint);

    let prefixes = push_two_more(&mut session, &input);
    let folded = session.compress().unwrap();
    verify_ordered(verifier, &statements, &folded);
    assert_eq!(direct.runs, folded.runs[..3]);
    check_folds(ORDERED, &tx, &session, prefixes, &folded);
}
