use std::fs;

use protogalattice::{LaneAccumulator, verify_lane};
use serde_json::{Value, from_slice, from_value, json};
use sha2::{Digest, Sha256};

use super::*;
use crate::{EntryCall, Form, MemoryGeometry, OpSlot, OutputUtxo, R1csRow, Statement};

const VECTORS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors");
const HEADER_BYTES: usize = 5;
const INDEX_BYTES: usize = 4;
const COMMITMENT_BYTES: usize = 17 * 64 * 8;

fn fixture(name: &str) -> Vec<u8> {
    let path = Path::new(VECTORS)
        .join("starstream/create_history")
        .join(name);
    fs::read(&path).unwrap_or_else(|error| panic!("{} failed to load ({error})", path.display()))
}

fn unpack(name: &str) -> Vec<u8> {
    let data = fixture(name);
    let mut bytes = Vec::new();
    lzma_rs::xz_decompress(&mut data.as_slice(), &mut bytes)
        .unwrap_or_else(|error| panic!("invalid {name} ({error})"));
    bytes
}

type AffineForm = (u64, Vec<(u32, u64)>);

fn field(word: u64) -> Fq {
    Fq::from_canonical(word).unwrap()
}

fn form((constant, terms): AffineForm) -> Form {
    Form {
        constant: field(constant),
        terms: terms.into_iter().map(|(v, c)| (v, field(c))).collect(),
    }
}

fn slot([pad, write, ram, addr, vr, vw, rt]: [u64; 7]) -> OpSlot {
    assert!(pad <= 1 && write <= 1 && ram <= 1);
    OpSlot {
        pad: pad == 1,
        is_write: write == 1,
        is_ram: ram == 1,
        addr,
        vr,
        vw,
        rt,
    }
}

fn capture_run(mut data: Value, rows: Vec<R1csRow>) -> Run {
    let [r, mu, w_ts, b_ops, b_scan, n, s_max] = from_value(data["geometry"].take()).unwrap();
    let values: Vec<u64> = from_value(data["values"].take()).unwrap();
    let ops: Vec<[u64; 7]> = from_value(data["ops"].take()).unwrap();
    let range = |value| {
        let [start, end] = from_value(value).unwrap();
        start..end
    };
    Run {
        name: from_value(data["name"].take()).unwrap(),
        circuit_rows: from_value(data["circuit_rows"].take()).unwrap(),
        variables: values.len(),
        rows,
        app_in: range(data["app_in"].take()),
        app_out: range(data["app_out"].take()),
        app_aux: range(data["app_aux"].take()),
        op_slots: range(data["op_slots"].take()),
        state: from_value(data["state"].take()).unwrap(),
        declared_boolean: from_value(data["declared_boolean"].take()).unwrap(),
        steps: vec![values.into_iter().map(field).collect()],
        geometry: MemoryGeometry {
            r,
            mu,
            w_ts,
            b_ops,
            b_scan,
            n,
            s_max,
        },
        op_words: from_value(data["op_words"].take()).unwrap(),
        op_fields: from_value(data["op_fields"].take()).unwrap(),
        ops: vec![ops.into_iter().map(slot).collect()],
        rom: from_value(data["rom"].take()).unwrap(),
        ram: from_value(data["ram"].take()).unwrap(),
        statement: Statement {
            steps: 1,
            final_ts: from_value(data["final_ts"].take()).unwrap(),
            final_root: from_value::<[u64; 4]>(data["final_root"].take())
                .unwrap()
                .map(field),
        },
    }
}

fn capture() -> ChainTransaction {
    let mut input: Value = from_slice(&unpack("input.json.xz")).unwrap();
    let digest: [u8; 32] = from_value(input["digest"].take()).unwrap();
    assert_eq!(
        digest,
        <[u8; 32]>::from(Sha256::digest(fixture("create.cbor")))
    );
    let rows: [Vec<[AffineForm; 3]>; 2] = from_slice(&unpack("rows.json.xz")).unwrap();
    let [wasm, interleaving_rows] = rows.map(|rows| {
        rows.into_iter()
            .map(|row| {
                let [a, b, c] = row.map(form);
                R1csRow { a, b, c }
            })
            .collect::<Vec<_>>()
    });
    let [coord, utxo, interleaving] = from_value(input["lanes"].take()).unwrap();
    let coord = capture_run(coord, wasm.clone());
    let utxo = capture_run(utxo, wasm);
    let interleaving = capture_run(interleaving, interleaving_rows);
    assert_eq!(coord.name, "Coord(1)");
    assert_eq!(utxo.name, "Utxo(0)");
    assert_eq!(interleaving.name, "interleaving");
    let (script, arguments) = from_value(input["entry"].take()).unwrap();
    let outputs: Vec<_> = from_value(input["outputs"].take()).unwrap();
    ChainTransaction {
        digest,
        statement: TransactionStatement {
            entry: EntryCall { script, arguments },
            inputs: vec![],
            outputs: outputs
                .into_iter()
                .map(|(utxo, storage, methods)| OutputUtxo {
                    utxo,
                    storage,
                    methods,
                })
                .collect(),
        },
        wasm: vec![(Coroutine::Coord(1), coord), (Coroutine::Utxo(0), utxo)],
        interleaving,
    }
}

fn words(values: &[Fq]) -> Vec<u64> {
    values.iter().map(|v| v.get()).collect()
}

fn decode_words(bytes: &[u8]) -> Vec<u64> {
    let (words, rest) = bytes.as_chunks();
    assert!(rest.is_empty());
    words.iter().copied().map(u64::from_le_bytes).collect()
}

struct Trace {
    parameters: Value,
    messages: Vec<u8>,
    joint: Vec<u8>,
    history: Vec<Value>,
    folds: Vec<[Value; 2]>,
    witnesses: Vec<String>,
    fresh: Vec<Vec<u64>>,
}

fn prove_create_history() -> Trace {
    let tx = capture();
    let txs = [tx.clone(), tx.clone(), tx];
    let chain = Chain::check(&txs).unwrap();
    let mut prover = TransactionCircuits::load_with_transition(
        &Path::new(VECTORS).join("lane_package"),
        &chain.wasm,
        chain.interleaving,
        JointTransition::History,
    )
    .unwrap()
    .into_prover()
    .unwrap();
    prover.defer_commitment_key(896 << 20);
    let circuits: Vec<_> = prover
        .wasm
        .iter()
        .chain([&prover.interleaving])
        .zip(
            prover
                .verifier
                .wasm
                .iter()
                .chain([&prover.verifier.interleaving]),
        )
        .collect();
    let mut pp = Vec::new();
    let mut aux = Vec::new();
    let mut history = Vec::new();
    let mut folds = Vec::new();
    let mut witnesses = Vec::new();
    let mut fresh = Vec::new();
    let mut runs = Vec::new();
    let mut endpoints = Vec::new();
    for lane in &chain.lanes {
        let (circuit, verifier) = circuits[lane.program];
        let key = &verifier.key;
        pp.push(key.lane_key().pp().words().map(Fq::get));
        aux.push(verifier.shape.application_input_width());
        let run = lane.runs[0];
        let frames = lane.history(&verifier.shape, &chain.ids).unwrap();
        let input = circuit
            .prepare_exported_step(verifier.geometry, &run.steps[0], &run.ops[0])
            .unwrap();
        let mut witness = circuit.witness(verifier, &run.ram, &input).unwrap();
        witness.private_inputs.extend(chain.ids[0].map(Secret::new));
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
            "history": frames.map(|frame| frame[2].map(Fq::get)),
            "app": words(boundaries(run).unwrap().terminal),
            "ram": witness.ram,
            "ops": ops,
        }));

        let prefix = |len: usize| {
            let mut ivc =
                LaneIvc::start(&circuit.assembly, &circuit.setup, &prover.cpu, &ZERO).unwrap();
            for frame in &frames[..len] {
                ivc.step(&witness.private_inputs).unwrap();
                assert_eq!(ivc.state(), frame[2], "{} step {}", run.name, ivc.steps());
            }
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
        runs.push((key, prefix(STEPS as usize)));
    }

    let joint = compress_finished_runs(&prover.compression_key, runs)
        .unwrap()
        .to_bytes();
    let mut parts = joint.strip_prefix(b"PGL\x0f\x01").unwrap();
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
    verify_lane_ivc_compressed(&prover.verifier.pinned, &statements, &joint).unwrap();
    Trace {
        parameters: json!({ "pp": pp, "aux": aux }),
        messages,
        joint,
        history,
        folds,
        witnesses,
        fresh,
    }
}

#[test]
#[ignore = "proves three live create transactions in release mode"]
fn create_history_matches_lean() {
    let history: Value = from_slice(&unpack("history.json.xz")).unwrap();
    let folds: Value = from_slice(&unpack("folds.json.xz")).unwrap();
    let parameters: Value = from_slice(&fixture("parameters.json")).unwrap();
    let messages = fixture("messages.bin");
    let joint = fixture("joint.bin");
    let expected: Vec<String> = from_slice(&fixture("witnesses.json")).unwrap();
    let actual = prove_create_history();
    assert_eq!(actual.witnesses, expected, "running witnesses");
    check_words("history.lanes", &json!(actual.history), &history["lanes"]);
    check_words("folds.lanes", &json!(actual.folds), &folds["lanes"]);
    check_words("fresh", &json!(actual.fresh), &folds["fresh"]);
    check_words("parameters", &actual.parameters, &parameters);
    for (name, rust, expected) in [
        ("messages.bin", actual.messages, messages),
        ("joint.bin", actual.joint, joint),
    ] {
        assert_eq!(rust.len(), expected.len(), "{name} length");
        for (i, byte) in rust.into_iter().enumerate() {
            assert_eq!(byte, expected[i], "{name}[{i}]");
        }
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
