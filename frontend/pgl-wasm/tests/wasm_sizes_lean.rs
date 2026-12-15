//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_sizes_lean.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

use pgl_application::nebula::Geometry;
use pgl_wasm::nebula::WasmSize;
use serde_json::Value;

#[test]
fn each_wasm_profile_preserves_the_original_memory_sizes_and_trace_capacity() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../pgl-application/tests/fixtures/nebula-gate-parity-v1.json"
    );
    let lean: Value =
        serde_json::from_slice(&std::fs::read(path).expect("Lean memory gate file")).expect("Lean memory gate JSON");
    assert_eq!(lean[0].as_u64(), Some(1), "Lean memory gate schema");
    let sizes = lean[3].as_array().expect("sizes");
    assert_eq!(sizes.len(), WasmSize::ALL.len());
    for (size, row) in WasmSize::ALL.into_iter().zip(sizes) {
        let row: Vec<usize> = row
            .as_array()
            .expect("numbers")
            .iter()
            .map(|number| usize::try_from(number.as_u64().expect("a natural number")).expect("usize"))
            .collect();
        let geometry = Geometry {
            r: row[0],
            mu: row[1],
            w_ts: row[2],
            b_ops: row[3],
            b_scan: row[4],
            n: row[5],
            s_max: row[6],
        };
        let capture = size.geometry();
        assert_eq!((capture.r, capture.mu), (geometry.r, geometry.mu), "{size:?}");
        assert_eq!(size.max_rows(), row[9] * geometry.n * geometry.s_max, "{size:?}");
        if matches!(size, WasmSize::Micro | WasmSize::Small) {
            assert_eq!(capture, geometry, "{size:?}");
            assert_eq!(size.rows().get(), row[9], "{size:?}");
        }
    }
}
