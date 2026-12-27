use std::fs;

use serde_json::{Value, from_slice, from_value};
use sha2::{Digest, Sha256};
use std::path::Path;

use pgl_starstream::{
    Coroutine, Fq, Run, TransactionStatement,
    live::{CapturedTransaction, RunStart, TransactionCircuits, TransactionProver},
};
use pgl_starstream::{EntryCall, Form, MemoryGeometry, OpSlot, OutputUtxo, R1csRow, Statement};

const VECTORS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors");
pub(super) fn fixture(name: &str) -> Vec<u8> {
    vector("create_history", name)
}

pub(super) fn vector(group: &str, name: &str) -> Vec<u8> {
    let path = Path::new(VECTORS).join("starstream").join(group).join(name);
    let data = fs::read(&path)
        .unwrap_or_else(|error| panic!("{} failed to load ({error})", path.display()));
    if !name.ends_with(".xz") {
        return data;
    }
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

pub(super) fn capture() -> CapturedTransaction {
    let mut input: Value = from_slice(&fixture("input.json.xz")).unwrap();
    let digest: [u8; 32] = from_value(input["digest"].take()).unwrap();
    assert_eq!(
        digest,
        <[u8; 32]>::from(Sha256::digest(fixture("create.cbor")))
    );
    let rows: [Vec<[AffineForm; 3]>; 2] = from_slice(&fixture("rows.json.xz")).unwrap();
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
    CapturedTransaction {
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

pub(super) fn prover(tx: &CapturedTransaction) -> TransactionProver {
    let mut prover = TransactionCircuits::load_history(
        &Path::new(VECTORS).join("lane_package"),
        &[&tx.wasm[0].1],
        &tx.interleaving,
    )
    .unwrap()
    .into_prover()
    .unwrap();
    prover.defer_commitment_key(896 << 20);
    prover
}

pub(super) fn start(run: &Run) -> RunStart {
    RunStart {
        geometry: run.geometry,
        rom: run.rom.clone(),
        ram: run.ram.clone(),
        initial: run.steps[0][run.app_in.start as usize..run.app_in.end as usize].to_vec(),
    }
}
