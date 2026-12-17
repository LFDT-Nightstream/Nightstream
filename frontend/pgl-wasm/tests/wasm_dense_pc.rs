//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_dense_pc.rs`
//! (Apache-2.0; see `NOTICE`).

mod common;

use pgl_wasm::host_event_bindings::HostEventBindings;
use pgl_wasm::{
    collect_wasmtime_steps, extract_wasm_program_artifacts, preload_from_program_artifacts, traces_from_wasmtime_steps,
};

const PROGRAM: &str = r#"(module
    (func $unused nop)
    (func (export "main") (result i32)
        block
            i32.const 1000
            drop
        end
        call $answer)
    (func $answer (result i32) i32.const 7))"#;

#[test]
fn dense_pcs_cover_unexecuted_functions_and_structural_operators() {
    let checked = common::checked_main(PROGRAM);
    let tables = &checked.artifacts.tables;
    assert_eq!(
        tables
            .program_decode
            .iter()
            .map(|entry| entry.pc)
            .collect::<Vec<_>>(),
        (0..10).collect::<Vec<_>>()
    );
}

#[test]
fn shifting_byte_offsets_preserves_program_tables_and_trace() {
    let wasm = wat::parse_str(PROGRAM).unwrap();
    let mut shifted = wasm[..8].to_vec();
    shifted.extend_from_slice(&[0, 123, 2, b'p', b'c']);
    shifted.extend_from_slice(&[0; 120]);
    shifted.extend_from_slice(&wasm[8..]);
    let artifacts = extract_wasm_program_artifacts(&wasm).unwrap();
    let shifted_artifacts = extract_wasm_program_artifacts(&shifted).unwrap();
    assert_eq!(
        preload_from_program_artifacts(&artifacts).entries(),
        preload_from_program_artifacts(&shifted_artifacts).entries(),
        "byte layout must not affect any proof-bound memory table"
    );

    let run = collect_wasmtime_steps(&wasm, &HostEventBindings::default(), "main", &[]).unwrap();
    let shifted_run = collect_wasmtime_steps(&shifted, &HostEventBindings::default(), "main", &[]).unwrap();
    assert_eq!(run.results, shifted_run.results);
    assert_eq!(run.steps, shifted_run.steps);
    let trace = traces_from_wasmtime_steps(&shifted_run.steps).unwrap();
    common::sanity_check_trace(&trace, &artifacts);
    common::ccs_check_trace(&trace);
}
