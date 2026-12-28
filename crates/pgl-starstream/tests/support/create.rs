use std::{fs, path::Path};

use crate::{
    Form, Fq, MemoryGeometry, R1csRow, Run,
    live::{RunStart, TransactionProver, application::Execution},
};
use pgl_application::nebula::live::Step;
use serde_json::{Value, from_slice, from_value};
use sha2::{Digest, Sha256};

const VECTORS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors");
const COORD_1: u32 = 2;
const UTXO_0: u32 = 1;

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

fn lane(mut data: Value, rows: Vec<R1csRow>) -> (Run, Execution) {
    let [r, mu, w_ts, b_ops, b_scan, n, s_max] = from_value(data["geometry"].take()).unwrap();
    let values = from_value::<Vec<u64>>(data["values"].take()).unwrap();
    let values: Vec<_> = values.into_iter().map(field).collect();
    let ops: Vec<[u64; 7]> = from_value(data["ops"].take()).unwrap();
    let range = |value| {
        let [start, end] = from_value(value).unwrap();
        start..end
    };
    let template = Run {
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
        rom: from_value(data["rom"].take()).unwrap(),
    };
    let start = RunStart {
        geometry: template.geometry,
        rom: template.rom.clone(),
        ram: from_value(data["ram"].take()).unwrap(),
        initial: values[template.app_in.start as usize..template.app_in.end as usize].to_vec(),
    };
    let ops = ops
        .into_iter()
        .map(|[pad, write, ram, addr, vr, vw, rt]| [pad, write, ram, addr, vr, vw, rt, 0])
        .collect();
    let steps = vec![Step { values, ops }];
    (template, Execution { start, steps })
}

pub(super) struct RecordedCreate {
    templates: [Run; 3],
    pub(super) wasm: [(u32, Execution); 2],
    pub(super) interleaving: Execution,
}

pub(super) fn capture() -> RecordedCreate {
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
    let (coord_template, coord) = lane(coord, wasm.clone());
    let (utxo_template, utxo) = lane(utxo, wasm);
    let (il_template, interleaving) = lane(interleaving, interleaving_rows);
    assert_eq!(coord_template.name, "Coord(1)");
    assert_eq!(utxo_template.name, "Utxo(0)");
    assert_eq!(il_template.name, "interleaving");
    RecordedCreate {
        templates: [coord_template, utxo_template, il_template],
        wasm: [(COORD_1, coord), (UTXO_0, utxo)],
        interleaving,
    }
}

impl RecordedCreate {
    pub(super) fn lanes(&self) -> impl Iterator<Item = (&Run, &Execution)> {
        self.templates.iter().zip(
            self.wasm
                .iter()
                .map(|(_, run)| run)
                .chain([&self.interleaving]),
        )
    }

    pub(super) fn prover(&self) -> TransactionProver {
        let [wasm, _, interleaving] = &self.templates;
        TransactionProver::load(
            &Path::new(VECTORS).join("lane_package"),
            &[wasm],
            interleaving,
        )
        .unwrap()
    }
}
