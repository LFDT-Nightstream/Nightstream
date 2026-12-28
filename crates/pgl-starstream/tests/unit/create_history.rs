#[path = "../support/create.rs"]
mod create;
use super::{
    CapturedTransaction, Fq, LiveError, SEED, Statement, Transaction, TransactionProof,
    TransactionRun, TransactionVerifier, application,
};
use crate::{Run, TransactionReject};
use create::{capture, fixture, prover, start, vector};
use protogalattice::compress::VerificationKey;
use protogalattice::{
    LaneAccumulator, RunStatement, joint, verify_lane, verify_lane_ivc_compressed,
};
use serde_json::{Value, from_slice, json};
use sha2::{Digest, Sha256};

const ZERO: [Fq; 4] = [Fq::ZERO; 4];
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

fn push_two_more(
    session: &mut TransactionRun<'_>,
    input: &Transaction<'_>,
) -> [joint::Checkpoint; 2] {
    [(); 2].map(|_| {
        let checkpoint = session.inner.as_ref().unwrap().checkpoint().unwrap();
        session.push(input).unwrap();
        checkpoint
    })
}

fn check_folds(
    tx: &CapturedTransaction,
    session: &TransactionRun<'_>,
    prefixes: [joint::Checkpoint; 2],
    proof: &TransactionProof,
) {
    let prover = &session.prover.inner;
    let verifier = prover.verifier();
    let read = |name| vector(ORDERED, name);
    let expected_history: Value = from_slice(&read("history.json.xz")).unwrap();
    let active = session.inner.as_ref().unwrap();
    let histories = active.histories().unwrap();
    assert_eq!(histories.len(), 3);
    assert_eq!(active.order().len(), histories.len());
    assert_eq!(proof.runs.len(), 3 * histories.len());
    let [first, second] = prefixes;
    let prefixes = [(1, first), (2, second)].map(|(len, checkpoint)| {
        let resumed = prover.resume(&checkpoint).unwrap();
        drop(checkpoint);
        assert_eq!(resumed.order(), active.order());
        let restored = resumed.histories().unwrap();
        assert_eq!(restored.len(), histories.len());
        for (prefix, frames) in restored.iter().zip(histories) {
            assert_eq!(prefix, &frames[..len]);
        }
        let proofs = resumed.finish().unwrap();
        assert_eq!(proofs.len(), histories.len());
        proofs
    });
    let mut pp = Vec::new();
    let mut aux = Vec::new();
    let mut history = Vec::new();
    let mut folds = Vec::new();
    let mut witnesses = Vec::new();
    let mut fresh = Vec::new();

    let mut endpoints = Vec::new();
    let inputs = tx.wasm.iter().map(|(_, run)| run).chain([&tx.interleaving]);
    for (index, (frames, run)) in histories.iter().zip(inputs).enumerate() {
        let program = active.order()[index];
        let key = verifier.key(program).unwrap();
        let shape = verifier.shape(program).unwrap();
        pp.push(key.lane_key().pp().words().map(Fq::get));
        aux.push(shape.application_input_width());
        let golden = &expected_history["lanes"][index];
        let ram: Vec<u32> = serde_json::from_value(golden["ram"].clone()).unwrap();
        let opening = shape.ram_commitment(&ram).unwrap();
        for claims in proof.runs.chunks_exact(histories.len()) {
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

        let mut fold_messages = Vec::new();
        let mut acc = LaneAccumulator::initial(key.lane_key());
        let mut state = key.state_hash(0, &ZERO, &ZERO, &acc);
        folds.push([1, 2].map(|len| {
            let proof = &prefixes[len - 1][index];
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
            assert_eq!(
                bundle.output_state(),
                key.state_hash(len as u32, &ZERO, &frames[len - 1][2], &acc),
                "{} prefix {len} output",
                run.name
            );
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
    drop(prefixes);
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
    let blocks = statements[0].key.lane_key().shape().m();
    let pinned = VerificationKey::new(&SEED, blocks).unwrap();
    verify_lane_ivc_compressed(&pinned, &statements, &proof.joint).unwrap();
    let expected_folds: Value = from_slice(&read("folds.json.xz")).unwrap();
    let parameters: Value = from_slice(&read("parameters.json")).unwrap();
    let expected: Vec<String> = from_slice(&read("witnesses.json")).unwrap();
    assert_eq!(witnesses, expected, "running witnesses");
    check_words("history.lanes", &json!(history), &expected_history["lanes"]);
    check_words("folds.lanes", &json!(folds), &expected_folds["lanes"]);
    check_words("fresh", &json!(fresh), &expected_folds["fresh"]);
    check_words("parameters", &json!({ "pp": pp, "aux": aux }), &parameters);
    check_bytes("messages.bin", &messages);
    check_bytes("joint.bin", &proof.joint);
}

fn check_bytes(name: &str, rust: &[u8]) {
    let expected = vector(ORDERED, name);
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
    let prover = prover(&tx);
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
    check_bytes("direct.bin", &direct.joint);

    let prefixes = push_two_more(&mut session, &input);
    let folded = session.compress().unwrap();
    verify_ordered(verifier, &statements, &folded);
    assert_eq!(direct.runs, folded.runs[..3]);
    check_folds(&tx, &session, prefixes, &folded);
    let mut historical = folded;
    historical.joint = fixture("joint.bin");
    assert!(verifier.verify(&statements, &historical).is_err());
}
