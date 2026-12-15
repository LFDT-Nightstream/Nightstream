//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/tests/nebula/memory_gate.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use serde_json::Value;

use super::Geometry;

/// The old repository's `formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json`.
fn lean() -> Vec<Value> {
    let file: Value =
        serde_json::from_str(include_str!("../fixtures/nebula-gate-parity-v1.json")).expect("Lean memory gate JSON");
    let values = file.as_array().expect("schema-1 array").clone();
    assert_eq!(values[0].as_u64(), Some(1), "Lean memory gate schema");
    values
}

fn numbers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("numbers")
        .iter()
        .map(|number| usize::try_from(number.as_u64().expect("a natural number")).expect("usize"))
        .collect()
}

fn rows(value: &Value) -> Vec<Vec<usize>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(numbers)
        .collect()
}

fn geometry(row: &[usize]) -> Geometry {
    Geometry {
        r: row[0],
        mu: row[1],
        w_ts: row[2],
        b_ops: row[3],
        b_scan: row[4],
        n: row[5],
        s_max: row[6],
    }
}

/// Lean `Geometry.Valid`.
#[test]
fn geometry_validity_matches_lean() {
    let cases = rows(&lean()[4]);
    assert!(!cases.is_empty());
    for row in cases {
        assert_eq!(geometry(&row).is_valid(), row[7] == 1, "{row:?}");
    }
}
