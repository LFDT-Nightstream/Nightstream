mod common;

use neo_math::F;
use neo_wasm::host_event_bindings::{EventBlock, ExportTemplate, HostEventBindings, ImportTemplate, Limb, SlotBinding};
use neo_wasm::layout::{COL_STACK_WRITE0_VALUE_HI, COL_WIDE_VALUES_ENABLED};
use neo_wasm::WasmHostEventSlotKind;
use p3_field::PrimeCharacteristicRing;

fn result_bindings(is_i64: bool) -> HostEventBindings {
    let mut block = [SlotBinding::Const(0); 8];
    block[0] = SlotBinding::ResultElem { limb: Limb::Lo };
    if is_i64 {
        block[1] = SlotBinding::ResultElem { limb: Limb::Hi };
    }
    let mut bindings = HostEventBindings::default();
    bindings.imports.insert(
        1,
        ImportTemplate {
            events: vec![EventBlock::advice(block)],
            return_events: None,
            input_count: 0,
        },
    );
    bindings.exports.insert(2, ExportTemplate::default());
    bindings
}

fn result_high_row(trace: &[neo_wasm::WasmVmStep]) -> usize {
    trace
        .iter()
        .position(|row| {
            row.host_event_rom_slot
                .is_some_and(|slot| slot.kind == WasmHostEventSlotKind::Result && slot.variant.is_high_limb())
        })
        .expect("result high-limb gather row")
}

fn component(core_type: &str, component_type: &str) -> Vec<u8> {
    wat::parse_str(format!(
        r#"(component
          (type $host-get (func (result {component_type})))
          (type $run-type (func (result {component_type})))
          (import "host-get" (func $host-get (type $host-get)))
          (core module $m
            (import "" "0" (func $get (result {core_type})))
            (func (export "run") (result {core_type}) call $get))
          (core func $lowered (canon lower (func $host-get)))
          (core instance $lowered-host (export "0" (func $lowered)))
          (core instance $i (instantiate $m (with "" (instance $lowered-host))))
          (alias core export $i "run" (core func $run))
          (func (export "run") (type $run-type) (canon lift (core func $run))))"#
    ))
    .expect("component wat")
}

#[test]
fn result_limbs_must_match_the_core_result_type() {
    for (core_type, component_type, is_i64) in [("i32", "s32", false), ("i64", "s64", true)] {
        let artifacts = neo_wasm::extract_first_component_core_program_artifacts(&component(core_type, component_type))
            .expect("artifacts");
        result_bindings(is_i64)
            .validate_against_program(&artifacts.tables)
            .expect("matching limbs");
        let error = result_bindings(!is_i64)
            .validate_against_program(&artifacts.tables)
            .expect_err("limbs of the other width")
            .to_string();
        assert!(
            error.contains("result limbs do not match its core type"),
            "unexpected error: {error}"
        );
    }
}

#[test]
fn i32_host_result_cannot_forge_a_nonzero_high_limb() {
    let component = component("i32", "s32");
    let bindings = result_bindings(false);
    let run = neo_wasm::collect_wasmtime_component_run_with_linker(&component, &bindings, "run", |linker| {
        linker
            .root()
            .func_wrap("host-get", |_store, (): ()| Ok((7i32,)))
            .map_err(|error| neo_wasm::WasmBuildError::Trace(error.to_string()))
    })
    .expect("component run");
    let trace = neo_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
        .expect("normalized trace");
    let artifacts = neo_wasm::extract_first_component_core_program_artifacts(&component).expect("artifacts");
    common::sanity_check_trace_with_bindings(&trace, &artifacts, &bindings);
    common::ccs_check_trace(&trace);
    assert!(trace.iter().all(|row| {
        row.host_event_rom_slot
            .is_none_or(|slot| slot.kind != WasmHostEventSlotKind::Result || slot.variant.is_low_limb())
    }));

    let low = trace
        .iter()
        .position(|row| {
            row.host_event_rom_slot
                .is_some_and(|slot| slot.kind == WasmHostEventSlotKind::Result)
        })
        .expect("result gather row");
    let witness = neo_wasm::witness_builder::build_witness_vector(&trace[low]).expect("witness");
    for wide in [F::ZERO, F::ONE] {
        let mut forged = witness.clone();
        forged[COL_WIDE_VALUES_ENABLED] = wide;
        forged[COL_STACK_WRITE0_VALUE_HI] = F::ONE;
        common::assert_rejected(&forged, "the low result row writes a zero high limb");
    }
}

#[test]
fn i64_host_result_keeps_wide_mode_when_the_high_limb_is_zero() {
    let component = component("i64", "s64");
    let bindings = result_bindings(true);
    let run = neo_wasm::collect_wasmtime_component_run_with_linker(&component, &bindings, "run", |linker| {
        linker
            .root()
            .func_wrap("host-get", |_store, (): ()| Ok((7i64,)))
            .map_err(|error| neo_wasm::WasmBuildError::Trace(error.to_string()))
    })
    .expect("component run");
    let trace = neo_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
        .expect("normalized trace");
    let artifacts = neo_wasm::extract_first_component_core_program_artifacts(&component).expect("artifacts");
    let high = result_high_row(&trace);
    assert!(trace[high].wide_values_enabled);
    assert_eq!(
        trace[high]
            .stack_write0
            .expect("result high-limb write")
            .value_hi,
        Some(0)
    );
    common::sanity_check_trace_with_bindings(&trace, &artifacts, &bindings);
    common::ccs_check_trace(&trace);
    let mut forged = neo_wasm::witness_builder::build_witness_vector(&trace[high]).expect("witness");
    forged[COL_WIDE_VALUES_ENABLED] = F::ZERO;
    common::assert_rejected(&forged, "the high result row is wide");
}
