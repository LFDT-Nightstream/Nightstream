#[path = "../support/create.rs"]
mod create;
use super::{
    Fq, LiveError, SEED, Statement, Transaction, TransactionProof, TransactionRun,
    TransactionVerifier,
};
use create::{RecordedCreate, capture, vector};
use protogalattice::compress::VerificationKey;
use protogalattice::{
    Cpu, LaneAccumulator, LaneAssembly, LaneIvc, RunStatement, Secret, joint, verify_lane,
    verify_lane_ivc_compressed,
};
use serde_json::{Value, from_slice, json};
use sha2::{Digest, Sha256};

const ZERO: [Fq; 4] = [Fq::ZERO; 4];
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
    tx: &RecordedCreate,
    session: TransactionRun<'_>,
    prefixes: [joint::Checkpoint; 2],
    proof: &TransactionProof,
) {
    let layouts = &session.prover.layouts;
    let prover = &session.prover.inner;
    let verifier = prover.verifier();
    let expected_history: Value = from_slice(&vector("history.json.xz")).unwrap();
    let active = session.inner.as_ref().unwrap();
    let histories = active.histories().unwrap().to_vec();
    let order = active.order().to_vec();
    drop(session);
    assert_eq!(histories.len(), 3);
    assert_eq!(order.len(), histories.len());
    assert_eq!(proof.runs.len(), 3 * histories.len());
    let [first, second] = prefixes;
    for (len, checkpoint) in [(1, first), (2, second)] {
        let resumed = prover.resume(&checkpoint).unwrap();
        drop(checkpoint);
        assert_eq!(resumed.order(), order);
        let restored = resumed.histories().unwrap();
        assert_eq!(restored.len(), histories.len());
        for (prefix, frames) in restored.iter().zip(&histories) {
            assert_eq!(prefix, &frames[..len]);
        }
        let compressed = resumed.compress().unwrap();
        if len == 1 {
            check_bytes("direct.bin", &compressed.compressed);
        }
        let starts = tx
            .lanes()
            .map(|(_, run)| joint::Start {
                ram: run.start.ram.clone(),
                initial: run.start.initial.clone(),
            })
            .collect::<Vec<_>>();
        verifier
            .verify(&order, &vec![&starts[..]; len], &compressed)
            .unwrap();
    }
    let blocks = [&tx.templates[0], &tx.templates[2]].map(|template| {
        let circuit = super::JointBlock::new(template).unwrap().circuit;
        (circuit.step().clone(), circuit.spans().to_vec())
    });
    let package =
        super::packages::fprime(&std::path::Path::new(create::VECTORS).join("lane_package"))
            .unwrap();
    let assemblies = LaneAssembly::batch(package, blocks.into()).unwrap();
    let cpu = Cpu::default();
    let mut pp = Vec::new();
    let mut aux = Vec::new();
    let mut history = Vec::new();
    let mut folds = Vec::new();
    let mut witnesses = Vec::new();
    let mut fresh = Vec::new();

    let mut endpoints = Vec::new();
    for (index, (frames, (template, run))) in histories.iter().zip(tx.lanes()).enumerate() {
        let program = order[index];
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
        let ops: Vec<_> = run.steps[0].ops.iter().map(|op| &op[..7]).collect();
        history.push(json!({
            "initial": words(&frames[0][0]),
            "terminal": words(&frames[0][1]),
            "history": frames.iter().map(|frame| frame[2].map(Fq::get)).collect::<Vec<_>>(),
            "ops": ops,
        }));

        let trace = layouts[program].translate(run).unwrap();
        let [step] = trace.steps.as_slice() else {
            panic!("expected one step")
        };
        let mut inputs = shape
            .public_witness(
                &trace.start.ram,
                &trace.start.initial,
                &step.inputs,
                &step.operations,
            )
            .unwrap()
            .private_inputs;
        let prior = inputs.len();
        inputs.extend(ZERO.map(Secret::new));
        inputs.extend(frames[0][0].map(Secret::new));
        inputs.extend((0..6).map(|_| Secret::new(Fq::ZERO)));
        let setup = key.prover_setup();
        let mut lane = LaneIvc::start(&assemblies[program], &setup, &cpu, &ZERO).unwrap();
        let mut fold_messages = Vec::new();
        let mut acc = LaneAccumulator::initial(key.lane_key());
        let mut state = key.state_hash(0, &ZERO, &ZERO, &acc);
        folds.push([1, 2].map(|len| {
            lane.step(&inputs).unwrap();
            assert_eq!(lane.state(), frames[len - 1][2]);
            let checkpoint = lane.checkpoint().unwrap();
            let restored =
                LaneIvc::resume(&assemblies[program], &setup, &cpu, &checkpoint).unwrap();
            let proof = restored.finish().unwrap().unwrap();
            for (word, value) in inputs[prior..].iter_mut().zip(frames[len - 1][2]) {
                *word = Secret::new(value);
            }
            assert!(
                proof.running() == &acc,
                "{} prefix {len} accumulator",
                template.name
            );
            assert_eq!(
                proof.input_state(),
                state,
                "{} prefix {len} input",
                template.name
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
                template.name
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
    let expected_folds: Value = from_slice(&vector("folds.json.xz")).unwrap();
    let parameters: Value = from_slice(&vector("parameters.json")).unwrap();
    let expected: Vec<String> = from_slice(&vector("witnesses.json")).unwrap();
    assert_eq!(witnesses, expected, "running witnesses");
    check_words("history.lanes", &json!(history), &expected_history["lanes"]);
    check_words("folds.lanes", &json!(folds), &expected_folds["lanes"]);
    check_words("fresh", &json!(fresh), &expected_folds["fresh"]);
    check_words("parameters", &json!({ "pp": pp, "aux": aux }), &parameters);
    check_bytes("messages.bin", &messages);
    check_bytes("joint.bin", &proof.joint);
}

fn check_bytes(name: &str, rust: &[u8]) {
    let expected = vector(name);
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
        Err(LiveError::Verification(_))
    ));
}

#[test]
#[ignore = "proves one and three recorded creates with the ordered circuit in release mode"]
fn ordered_create_matches_lean_direct_and_folded_proofs() {
    let tx = capture();
    let prover = tx.prover();
    let starts = tx
        .wasm
        .each_ref()
        .map(|(role, run)| (*role, run.start.clone()));
    let statements = [(); 3].map(|_| Statement::new(&starts, &tx.interleaving.start));
    let verifier = prover.verifier();
    let mut session = prover.start();
    let input = Transaction::new(&tx.wasm, &tx.interleaving);
    session.push(&input).unwrap();
    let direct = session.compress().unwrap();
    assert!(direct.joint.starts_with(b"PGL\x11\x01"));
    verify_ordered(verifier, &statements[..1], &direct);
    check_bytes("direct.bin", &direct.joint);

    let prefixes = push_two_more(&mut session, &input);
    let folded = session.compress().unwrap();
    verify_ordered(verifier, &statements, &folded);
    assert_eq!(direct.runs, folded.runs[..3]);
    check_folds(&tx, session, prefixes, &folded);
    let mut reordered = folded;
    let second = &mut reordered.runs[3..6];
    assert_ne!(second[0], second[1]);
    second.swap(0, 1);
    assert!(matches!(
        verifier.verify(&statements, &reordered),
        Err(LiveError::Verification(_))
    ));
}

#[test]
#[ignore = "times warm proofs of the recorded Starstream create in release mode"]
fn warm_create_proofs() {
    use std::time::Instant;

    let tx = capture();
    let prover = tx.prover();
    drop(tx.templates);
    let input = Transaction::new(&tx.wasm, &tx.interleaving);
    let starts = tx
        .wasm
        .each_ref()
        .map(|(role, run)| (*role, run.start.clone()));
    let statements = [(); 3].map(|_| Statement::new(&starts, &tx.interleaving.start));
    let verifier = prover.verifier();
    let direct = vector("direct.bin");
    let folded = vector("joint.bin");
    let measure = |count, expected: &[u8]| {
        let start = Instant::now();
        let mut run = prover.start();
        for _ in 0..count {
            run.push(&input).unwrap();
        }
        let pushed = Instant::now();
        let proof = run.compress().unwrap();
        let compressed = Instant::now();
        verifier.verify(&statements[..count], &proof).unwrap();
        let verified = Instant::now();
        assert!(proof.joint == expected);
        let sample = json!({
            "push_ns": (pushed - start).as_nanos(),
            "compress_ns": (compressed - pushed).as_nanos(),
            "verify_ns": (verified - compressed).as_nanos(),
            "bytes": proof.joint.len(),
        });
        (sample, proof.runs)
    };
    let (_, claims) = measure(1, &direct);
    let expected = [claims.as_slice(); 3].concat();
    assert_eq!(measure(3, &folded).1, expected);

    let separate = || {
        [(); 3].map(|_| {
            let (sample, runs) = measure(1, &direct);
            assert_eq!(runs, claims);
            sample
        })
    };
    let together = || {
        let (sample, runs) = measure(3, &folded);
        assert_eq!(runs, expected);
        sample
    };
    let mut pairs = Vec::new();
    for round in 0..3 {
        let (direct, folded) = if round % 2 == 0 {
            (separate(), together())
        } else {
            let sample = together();
            (separate(), sample)
        };
        pairs.push(json!({"direct": direct, "folded": folded}));
    }
    let data = json!(pairs);
    if let Some(path) = std::env::var_os("PGL_PROOF_TIMINGS") {
        std::fs::write(path, data.to_string()).unwrap();
    }
    println!("{data}");
}
