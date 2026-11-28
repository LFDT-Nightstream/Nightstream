//! `Layout::new` and `error_bits` against Lean `layoutNew` and `runBits`
//! (`Spec.Compression.Rust`, `Spec.Compression.Rust.layoutNew_production`,
//! `Spec.Compression.Rust.runError_le_runBits`).

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

use super::{CellSlice, Cells, Layout, LANE_VARS};
use crate::akita::SCHEDULES;
use crate::key::ROW_VARS;
use crate::{error_bits, Error, Norm};

const PUBLIC_CELLS: usize = 320;
const MATRICES: usize = 4;

fn lean() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-compression-parity-v1.json");
    serde_json::from_slice(&fs::read(path).expect("Lean compression parity file")).expect("JSON")
}

fn number(value: &Value) -> usize {
    value.as_u64().expect("a natural number") as usize
}

fn slice(value: &Value) -> CellSlice {
    CellSlice {
        offset: number(&value[0]),
        vars: number(&value[1]),
    }
}

fn layout(value: &Value) -> Layout {
    let cells = value["cells"]
        .as_array()
        .expect("cells")
        .iter()
        .map(|cells| Cells {
            witness: slice(&cells["witness"]),
            blocks: number(&cells["blocks"]),
            table: match &cells["table"] {
                Value::Null => None,
                table => Some((table[0].as_u64().expect("bound"), slice(&table[1]))),
            },
        })
        .collect();
    Layout {
        cells,
        key_vars: number(&value["key_vars"]),
        witness_vars: number(&value["witness_vars"]),
        witness_len: number(&value["witness_len"]),
        table_witness_vars: number(&value["span_vars"]),
        table_witness_len: number(&value["span_len"]),
        inverse_vars: number(&value["inverse_vars"]),
    }
}

fn claim(blocks: &Value, table: &Value) -> (usize, Norm) {
    let norm = match table {
        Value::Null => Norm::BoundByCaller,
        bound => Norm::Table {
            bound: bound.as_u64().expect("bound"),
        },
    };
    (number(blocks), norm)
}

fn claim_sets(lean: &Value) -> Vec<(Vec<(usize, Norm)>, usize, &Value)> {
    let production = lean["production"]
        .as_array()
        .expect("production")
        .iter()
        .map(|entry| {
            let claims = entry["layout"]["cells"]
                .as_array()
                .expect("cells")
                .iter()
                .map(|cells| claim(&cells["blocks"], &cells["table"][0]))
                .collect();
            (claims, number(&lean["key_blocks"]), entry)
        });
    let generated = lean["generated"]
        .as_array()
        .expect("generated")
        .iter()
        .map(|entry| {
            let claims = entry["claims"]
                .as_array()
                .expect("claims")
                .iter()
                .map(|pair| claim(&pair[0], &pair[1]))
                .collect();
            (claims, number(&entry["key_blocks"]), entry)
        });
    production.chain(generated).collect()
}

fn rejection(error: &Error) -> &'static str {
    match error {
        Error::Layout("no Akita schedule row has a key of this size") => "no_key",
        Error::Layout("a claim has no block") => "empty_claim",
        Error::Layout("a claim has more blocks than the key") => "claim_above_key",
        Error::Layout("no claim has a table") => "no_table",
        Error::Layout("a table exceeds the code width") => "table_wide",
        Error::Layout("no Akita schedule row holds the cells") => "no_row",
        other => panic!("not a rejection of Layout::new: {other}"),
    }
}

#[test]
fn each_claim_header_must_match_its_public_matrix() {
    use crate::support::{instances, key, statements};

    let mut claims = instances();
    let blocks = key().verification_key().blocks();
    crate::layout(&statements(&claims), blocks).expect("valid claims");
    for index in 0..claims.len() {
        let width = claims[index].claim.m_in;
        for wrong in [width - 1, width + 1] {
            claims[index].claim.m_in = wrong;
            assert!(matches!(
                crate::layout(&statements(&claims), blocks),
                Err(Error::Statement("claim shape"))
            ));
        }
        claims[index].claim.m_in = width;
    }
}

#[test]
fn physical_rows_fit_the_claim_point() {
    use crate::support::{instances, key, statements};
    use neo_reductions::superneo_eval::MatrixRows;

    let claims = instances();
    let mut statements = statements(&claims);
    let mut factored = claims[0]
        .rows
        .factored()
        .expect("valid rows")
        .expect("factored rows");
    let capacity = 1 << statements[0].claim.r.len();
    let blocks = key().verification_key().blocks();
    factored.shape.rows = capacity;
    statements[0].rows.factored = Some(factored);
    crate::layout(&statements, blocks).expect("last row fits");
    factored.shape.rows += 1;
    statements[0].rows.factored = Some(factored);
    assert!(matches!(
        crate::layout(&statements, blocks),
        Err(Error::Statement("claim shape"))
    ));
}

#[test]
fn schedules_and_variables_are_lean_constants() {
    let lean = lean();
    let schedules: Vec<(usize, Vec<(usize, usize)>)> = lean["schedules"]
        .as_array()
        .expect("schedules")
        .iter()
        .map(|schedule| {
            let rows = schedule["rows"]
                .as_array()
                .expect("rows")
                .iter()
                .map(|row| (number(&row[0]), number(&row[1])))
                .collect();
            (number(&schedule["key_vars"]), rows)
        })
        .collect();
    let rust: Vec<(usize, Vec<(usize, usize)>)> = SCHEDULES
        .iter()
        .map(|schedule| (schedule.key_vars, schedule.rows.to_vec()))
        .collect();
    assert_eq!(rust, schedules, "Lean schedules is Rust SCHEDULES");
    assert_eq!(
        [LANE_VARS, ROW_VARS],
        [&lean["lane_vars"], &lean["row_vars"]].map(number)
    );
}

#[test]
fn layout_new_is_lean_layout_new_on_each_claim_set() {
    let lean = lean();
    let sets = claim_sets(&lean);
    assert_eq!(sets.len(), 8450 + 3001, "the production and the generated claim sets");
    for (claims, key_blocks, entry) in sets {
        let context = format!("claims {claims:?} under {key_blocks} key blocks");
        match (Layout::new(&claims, key_blocks), &entry["rejected"]) {
            (Ok(rust), Value::Null) => {
                assert_eq!(rust, layout(&entry["layout"]), "{context}");
                assert_eq!(rust.key_block_vars(), rust.key_vars - LANE_VARS - ROW_VARS, "{context}");
            }
            (Err(error), Value::String(name)) => assert_eq!(rejection(&error), name, "{context}"),
            (rust, lean) => panic!("{context}: Rust {rust:?}, Lean {lean}"),
        }
    }
}

#[test]
fn error_bits_is_lean_run_bits_on_each_layout() {
    let lean = lean();
    let mut layouts = 0;
    for (claims, key_blocks, entry) in claim_sets(&lean) {
        let Ok(layout) = Layout::new(&claims, key_blocks) else {
            continue;
        };
        assert_eq!(
            error_bits(&layout, PUBLIC_CELLS, MATRICES) as usize,
            number(&entry["error"]["bits"]),
            "{claims:?}"
        );
        layouts += 1;
    }
    assert_eq!(layouts, 8450 + 684, "the claim sets with a layout");
}

#[test]
fn error_bits_is_118_where_the_error_sum_is_just_above_2_to_the_minus_119() {
    let mut claims = vec![(1, Norm::BoundByCaller); 25];
    claims[0].1 = Norm::Table { bound: 0 };
    let bits = |claims: &[(usize, Norm)]| {
        let layout = Layout::new(claims, 1 << 9).expect("layout");
        error_bits(&layout, PUBLIC_CELLS, MATRICES)
    };
    assert_eq!(bits(&claims), 119);
    claims.push((1, Norm::BoundByCaller));
    assert_eq!(bits(&claims), 118);
}

#[test]
fn error_bits_is_zero_when_a_lookup_term_can_exceed_one_over_k() {
    let mut layout = Layout::new(&[(1, Norm::Table { bound: 0 }), (1, Norm::BoundByCaller)], 512).expect("layout");
    let witness = layout.cells[0].witness.len() as u64;
    let mut bits = |poles: u64| {
        let table = layout.cells[0].table.as_mut().expect("table");
        table.0 = (poles - witness - 1) / 2;
        error_bits(&layout, PUBLIC_CELLS, MATRICES)
    };
    assert!(bits((1 << 32) - 1) > 100);
    assert_eq!(bits((1 << 32) + 1), 0);
}
