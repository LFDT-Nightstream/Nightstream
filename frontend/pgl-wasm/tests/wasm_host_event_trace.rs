//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_host_event_trace.rs`
//! (Apache-2.0; see `NOTICE`).

mod common;

use pgl_application::FieldOps;
use pgl_wasm::comm_chain::COMM_CHAIN_EVENT_ARGS;
use pgl_wasm::host_event_bindings::{EventBlock, HostEventBindings, ImportTemplate, Limb, SlotBinding};
use pgl_wasm::witness_builder::build_witness_vector;
use pgl_wasm::{WasmHostEventSlotKind, WasmMemoryId, WasmVmStep};

const ZERO: SlotBinding = SlotBinding::Const(0);
const MUL_ARGS_TAG: u32 = 1;
const MUL_RESULT_TAG: u32 = 2;
const SINK_TAG: u32 = 3;

fn slots(entries: &[(usize, SlotBinding)]) -> [SlotBinding; COMM_CHAIN_EVENT_ARGS] {
    let mut out = [ZERO; COMM_CHAIN_EVENT_ARGS];
    for &(idx, source) in entries {
        out[idx] = source;
    }
    out
}

fn test_bindings(mul_fref: u32, sink_fref: u32) -> HostEventBindings {
    let arg = |arg, limb| SlotBinding::ArgElem { arg, limb };
    let mut bindings = HostEventBindings::default();
    bindings.imports.insert(
        mul_fref,
        ImportTemplate {
            return_events: None,
            events: vec![
                EventBlock::op(MUL_ARGS_TAG, slots(&[(0, arg(0, Limb::Lo)), (1, arg(1, Limb::Lo))])),
                EventBlock::op(
                    MUL_RESULT_TAG,
                    slots(&[
                        (0, SlotBinding::ResultElem { limb: Limb::Lo }),
                        (1, SlotBinding::ResultElem { limb: Limb::Hi }),
                    ]),
                ),
            ],
            input_count: 0,
        },
    );
    bindings.imports.insert(
        sink_fref,
        ImportTemplate {
            return_events: None,
            events: vec![EventBlock::op(SINK_TAG, slots(&[(0, arg(0, Limb::Lo))]))],
            input_count: 0,
        },
    );
    bindings
}

fn mul_sink_component_wat() -> &'static str {
    r#"
    (component
      (type $host-mul (func (param "x" s32) (param "y" s32) (result s32)))
      (type $host-sink (func (param "x" s32)))
      (type $run-type (func (result s32)))
      (import "host-mul" (func $host-mul (type $host-mul)))
      (import "host-sink" (func $host-sink (type $host-sink)))
      (core module $m
        (import "" "0" (func $mul (param i32 i32) (result i32)))
        (import "" "1" (func $sink (param i32)))
        (func (export "run") (result i32)
          (local i32)
          i32.const 7
          i32.const 6
          call $mul
          local.tee 0
          call $sink
          local.get 0))
      (core func $lowered-mul (canon lower (func $host-mul)))
      (core func $lowered-sink (canon lower (func $host-sink)))
      (core instance $lowered-host
        (export "0" (func $lowered-mul))
        (export "1" (func $lowered-sink)))
      (core instance $i
        (instantiate $m
          (with "" (instance $lowered-host))))
      (alias core export $i "run" (core func $run))
      (func (export "run") (type $run-type)
        (canon lift (core func $run))))
    "#
}

fn run_component_with_bindings(bindings: HostEventBindings) -> pgl_wasm::WasmtimeTraceRun {
    let component_bytes = wat::parse_str(mul_sink_component_wat()).expect("component wat");
    pgl_wasm::collect_wasmtime_component_run_with_linker(&component_bytes, &bindings, "run", |linker| {
        linker
            .root()
            .func_wrap("host-mul", |_store, (x, y): (i32, i32)| Ok((x * y,)))
            .map_err(|err| pgl_wasm::WasmBuildError::Trace(format!("failed to define host-mul: {err}")))?;
        linker
            .root()
            .func_wrap("host-sink", |_store, (_x,): (i32,)| Ok(()))
            .map_err(|err| pgl_wasm::WasmBuildError::Trace(format!("failed to define host-sink: {err}")))
    })
    .expect("component trace run")
}

fn run_component() -> pgl_wasm::WasmtimeTraceRun {
    run_component_with_bindings(HostEventBindings::default())
}

fn run_frefs(run: &pgl_wasm::WasmtimeTraceRun) -> (Vec<u32>, u32) {
    let imports = run
        .steps
        .iter()
        .filter(|row| matches!(row.opcode_decoded, Some(pgl_wasm::WasmOpcode::Call)) && !row.target_function_is_guest)
        .filter_map(|row| row.function_ref)
        .collect();
    let export = run
        .steps
        .iter()
        .find_map(|row| row.current_function_ref)
        .expect("export function ref");
    (imports, export)
}

fn host_event_trace() -> Vec<WasmVmStep> {
    host_event_trace_from(Default::default())
}

fn host_event_trace_from(initial_comm_chain: pgl_wasm::CommChainState) -> Vec<WasmVmStep> {
    let (frefs, export_fref) = ([1, 2], 3);
    assert_eq!(frefs.len(), 2);
    let mut bindings = test_bindings(frefs[0], frefs[1]);
    bindings
        .exports
        .insert(export_fref, pgl_wasm::host_event_bindings::ExportTemplate::default());
    let run = run_component_with_bindings(bindings.clone());
    let trace = pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), initial_comm_chain)
        .expect("bindings trace");
    common::check_native_event_hashes(&trace).expect("native event hashes");
    common::ccs_check_trace(&trace);

    let component_bytes = wat::parse_str(mul_sink_component_wat()).expect("component wat");
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(&component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    let witness_rows: Vec<Vec<pgl_application::F>> = trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &witness_rows, &preload)
        .expect("bindings ROM contents match");
    trace
}

#[test]
fn host_import_requires_host_event_bindings() {
    let run = run_component();
    let error = pgl_wasm::traces_from_wasmtime_steps(&run.steps)
        .expect_err("host imports must not use an implicit event encoding");
    assert!(error
        .to_string()
        .contains("no host-event template for host import"));
}

#[test]
fn i64_result_lane_writes() {
    let component_bytes = wat::parse_str(
        r#"
        (component
          (type $host-add64 (func (param "x" s64) (param "y" s64) (result s64)))
          (type $run-type (func (result s64)))
          (import "host-add64" (func $host-add64 (type $host-add64)))
          (core module $m
            (type $host-ty (func (param i64 i64) (result i64)))
            (import "" "0" (func $host-add64-core (type $host-ty)))
            (func (export "run") (result i64)
              i64.const 4294967296
              i64.const 8589934592
              call $host-add64-core))
          (core func $lowered (canon lower (func $host-add64)))
          (core instance $lowered-host
            (export "0" (func $lowered)))
          (core instance $i
            (instantiate $m
              (with "" (instance $lowered-host))))
          (alias core export $i "run" (core func $run))
          (func (export "run") (type $run-type)
            (canon lift (core func $run))))
        "#,
    )
    .expect("component wat");
    let (frefs, export_fref) = ([1], 2);
    assert_eq!(frefs.len(), 1);
    let arg = |arg, limb| SlotBinding::ArgElem { arg, limb };
    let mut bindings = HostEventBindings::default();
    bindings.imports.insert(
        frefs[0],
        ImportTemplate {
            return_events: None,
            events: vec![
                EventBlock::op(
                    3,
                    slots(&[
                        (0, arg(0, Limb::Lo)),
                        (1, arg(0, Limb::Hi)),
                        (2, arg(1, Limb::Lo)),
                        (3, arg(1, Limb::Hi)),
                    ]),
                ),
                EventBlock::op(
                    4,
                    slots(&[
                        (0, SlotBinding::ResultElem { limb: Limb::Lo }),
                        (1, SlotBinding::ResultElem { limb: Limb::Hi }),
                    ]),
                ),
            ],
            input_count: 0,
        },
    );
    bindings
        .exports
        .insert(export_fref, pgl_wasm::host_event_bindings::ExportTemplate::default());
    let run = pgl_wasm::collect_wasmtime_component_run_with_linker(&component_bytes, &bindings, "run", |linker| {
        linker
            .root()
            .func_wrap("host-add64", |_store, (x, y): (i64, i64)| Ok((x + y,)))
            .map_err(|err| pgl_wasm::WasmBuildError::Trace(format!("failed to define host-add64: {err}")))
    })
    .expect("component run");
    let trace = pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
        .expect("bindings trace");
    common::check_native_event_hashes(&trace).expect("native event hashes");
    common::ccs_check_trace(&trace);
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(&component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    let witness_rows: Vec<Vec<pgl_application::F>> = trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &witness_rows, &preload)
        .expect("bindings ROM contents match");

    let lo_row = trace
        .iter()
        .find(|row| {
            row.row_kind.is_host_event_gather()
                && row
                    .host_event_rom_slot
                    .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Result && rom.variant.is_low_limb())
        })
        .expect("result lo slot row");
    let write = lo_row.stack_write0.expect("result push");
    assert_eq!((write.value_lo, write.value_hi), (0, Some(0)));
    assert_eq!(lo_row.state_after.sp, lo_row.state_before.sp + 1, "the lo slot pushes");

    let witness = build_witness_vector(lo_row).unwrap();
    common::assert_satisfied(&witness, "untampered result-lo gather row");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITE0_ADDR_LO] += pgl_application::F::from_u64(2);
    forged[pgl_wasm::layout::COL_STACK_WRITE0_ADDR_HI] += pgl_application::F::from_u64(2);
    common::assert_rejected(&forged, "result push redirected to a different stack slot");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITE0_VALUE_LO] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "pushed value diverging from the absorbed word");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITES] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_STACK_WRITE0_ACTIVE] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_STACK_WRITE0_HI_ACTIVE] = pgl_application::F::ZERO;
    common::assert_rejected(&forged, "result-lo row suppressing the push");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_WIDE_VALUES_ENABLED] = pgl_application::F::ONE;
    forged[pgl_wasm::layout::COL_STACK_WRITE0_VALUE_HI] = pgl_application::F::from_u64(0xdead);
    common::assert_rejected(&forged, "result-lo row smuggling advice into the hi lane");

    let hi_row = trace
        .iter()
        .find(|row| {
            row.row_kind.is_host_event_gather()
                && row
                    .host_event_rom_slot
                    .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Result && rom.variant.is_high_limb())
        })
        .expect("result hi slot row");
    assert_eq!(
        hi_row.state_after.sp, hi_row.state_before.sp,
        "the hi slot writes without pushing"
    );
    let hi_write = hi_row.stack_write0.expect("hi lane write");
    assert_eq!(hi_write.value_hi, Some(3));
    let witness = build_witness_vector(hi_row).unwrap();
    common::assert_satisfied(&witness, "untampered result-hi gather row");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITE0_ADDR_LO] += pgl_application::F::from_u64(2);
    forged[pgl_wasm::layout::COL_STACK_WRITE0_ADDR_HI] += pgl_application::F::from_u64(2);
    common::assert_rejected(&forged, "hi-lane write redirected to a different stack slot");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITE0_VALUE_HI] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "hi-lane value diverging from the absorbed word");
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_STACK_WRITE0_HI_ACTIVE] = pgl_application::F::ZERO;
    common::assert_rejected(&forged, "result-hi row suppressing its lane write");
}

#[test]
fn advice_import_pushes_without_absorbing() {
    let (frefs, export_fref) = ([1, 2], 3);
    let arg = |arg, limb| SlotBinding::ArgElem { arg, limb };
    let mut bindings = HostEventBindings::default();
    let mut advice_block = [SlotBinding::Const(0); 8];
    advice_block[0] = SlotBinding::ResultElem { limb: Limb::Lo };
    advice_block[1] = SlotBinding::ResultElem { limb: Limb::Hi };
    bindings.imports.insert(
        frefs[0],
        ImportTemplate {
            return_events: None,
            events: vec![EventBlock::advice(advice_block)],
            input_count: 0,
        },
    );
    bindings.imports.insert(
        frefs[1],
        ImportTemplate {
            return_events: None,
            events: vec![EventBlock::op(SINK_TAG, slots(&[(0, arg(0, Limb::Lo))]))],
            input_count: 0,
        },
    );
    bindings
        .exports
        .insert(export_fref, pgl_wasm::host_event_bindings::ExportTemplate::default());
    let run = run_component_with_bindings(bindings.clone());
    let trace = pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
        .expect("bindings trace");
    common::check_native_event_hashes(&trace).expect("native event hashes");
    common::ccs_check_trace(&trace);

    let component_bytes = wat::parse_str(mul_sink_component_wat()).expect("component wat");
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(&component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    let witness_rows: Vec<Vec<pgl_application::F>> = trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &witness_rows, &preload)
        .expect("bindings ROM contents match");

    let f = pgl_application::F::from_u64;
    let expected = pgl_wasm::comm_chain::commit_event(
        [pgl_application::F::ZERO; 4],
        f(SINK_TAG.into()),
        core::array::from_fn(|i| if i == 0 { f(42) } else { f(0) }),
    );
    assert_eq!(
        trace.last().expect("rows").state_after.comm_chain,
        expected.map(|limb| pgl_application::FieldOps::as_canonical_u64(&limb))
    );

    let events = pgl_wasm::comm_chain::absorbed_event_blocks(&trace);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].words, [SINK_TAG, 42, 0, 0, 0, 0, 0, 0].map(u64::from));
    assert_eq!(events[0].metadata.attributed_fref, frefs[1]);

    let advice_rows: Vec<&pgl_wasm::WasmVmStep> = trace
        .iter()
        .filter(|row| row.row_kind.is_host_event_gather() && row.host_event_rom_slot.is_some_and(|rom| rom.advice))
        .collect();
    assert_eq!(advice_rows.len(), 8, "one advice event = 8 gather rows");
    assert!(
        advice_rows
            .iter()
            .all(|row| row.state_after.comm_chain == row.state_before.comm_chain),
        "advice rows never absorb"
    );
    let lo_row = advice_rows
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Result && rom.variant.is_low_limb())
        })
        .expect("advice result-lo row");
    assert_eq!(lo_row.stack_write0.expect("push").value_lo, 42);
    assert_eq!(lo_row.state_after.sp, lo_row.state_before.sp + 1);

    let word7 = advice_rows.last().expect("word 7");
    let witness = build_witness_vector(word7).unwrap();
    common::assert_satisfied(&witness, "untampered advice word-7 row");
    let mut absorbing = (*word7).clone();
    absorbing.state_after.comm_chain =
        pgl_wasm::comm_chain::absorb_block(word7.state_before.comm_chain, word7.state_after.event_absorb.evbuf);
    absorbing.state_after.event_absorb.evbuf = [0; 8];
    common::assert_rejected(
        &build_witness_vector(&absorbing).unwrap(),
        "advice row absorbing its block",
    );
    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_HOST_EVENT_SLOT_KIND] -=
        pgl_application::F::from_u64(WasmHostEventSlotKind::COUNT as u64);
    common::assert_rejected(&forged, "advice row shedding the advice flag");
}

#[test]
fn host_event_trace_folds_expanded_blocks() {
    let trace = host_event_trace();
    let staged: Vec<[u64; 8]> = common::absorbed_blocks(&trace);
    assert_eq!(
        staged,
        vec![
            [MUL_ARGS_TAG, 7, 6, 0, 0, 0, 0, 0].map(u64::from),
            [MUL_RESULT_TAG, 42, 0, 0, 0, 0, 0, 0].map(u64::from),
            [SINK_TAG, 42, 0, 0, 0, 0, 0, 0].map(u64::from),
        ],
    );

    let f = pgl_application::F::from_u64;
    let mut chain = [pgl_application::F::ZERO; 4];
    for block in &staged {
        chain = pgl_wasm::comm_chain::commit_event(chain, f(block[0]), core::array::from_fn(|i| f(block[1 + i])));
    }
    let final_chain = trace.last().expect("rows").state_after.comm_chain;
    assert_eq!(
        final_chain,
        chain.map(|limb| pgl_application::FieldOps::as_canonical_u64(&limb))
    );
}

#[test]
fn host_event_trace_folds_from_explicit_initial_state() {
    let f = pgl_application::F::from_u64;
    let initial = pgl_wasm::CommChainState::new([f(11), f(22), f(33), f(44)]);
    let trace = host_event_trace_from(initial);
    let staged: Vec<[pgl_application::F; 8]> = common::absorbed_blocks(&trace)
        .into_iter()
        .map(|block| block.map(f))
        .collect();

    assert_eq!(trace[0].state_before.comm_chain, initial.canonical_u64());
    assert_eq!(
        trace.last().expect("rows").state_after.comm_chain,
        pgl_wasm::comm_chain::fold_event_blocks(initial, &staged).canonical_u64()
    );
}

#[test]
fn missing_template_is_rejected() {
    let run = run_component();
    assert!(
        pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default()).is_err()
    );
}

#[test]
fn ccs_rejects_forged_gather_word() {
    let trace = host_event_trace();
    let disc_row = trace
        .iter()
        .find(|row| {
            row.row_kind.is_host_event_gather()
                && row
                    .host_event_rom_slot
                    .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Const)
                && row.state_before.host_events.slot_cursor == 0
        })
        .expect("discriminant slot row");
    let mut witness = build_witness_vector(disc_row).unwrap();
    common::assert_satisfied(&witness, "untampered discriminant slot row");
    witness[pgl_wasm::layout::COL_EVBUF_AFTER[0]] += pgl_application::F::ONE;
    common::assert_rejected(&witness, "gather row staging a forged discriminant");
}

#[test]
fn ccs_rejects_redirected_gather_read() {
    let trace = host_event_trace();
    let arg_slot_row = trace
        .iter()
        .find(|row| {
            row.row_kind.is_host_event_gather()
                && row
                    .host_event_rom_slot
                    .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Arg)
        })
        .expect("arg slot row");
    let mut witness = build_witness_vector(arg_slot_row).unwrap();
    common::assert_satisfied(&witness, "untampered arg slot row");
    witness[pgl_wasm::layout::COL_STACK_READ_ADDR_LO[0]] += pgl_application::F::from_u64(2);
    common::assert_rejected(&witness, "arg slot row reading a different stack slot");
}

#[test]
fn memory_rows_reject_forged_rom_claim() {
    let (frefs, export_fref) = ([1, 2], 3);
    let mut bindings = test_bindings(frefs[0], frefs[1]);
    bindings
        .exports
        .insert(export_fref, pgl_wasm::host_event_bindings::ExportTemplate::default());
    let run = run_component_with_bindings(bindings.clone());
    let mut trace =
        pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
            .expect("bindings trace");

    let idx = trace
        .iter()
        .position(|row| {
            row.row_kind.is_host_event_gather()
                && row
                    .host_event_rom_slot
                    .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::Const)
        })
        .expect("const slot row");
    if let Some(rom) = &mut trace[idx].host_event_rom_slot {
        rom.payload ^= 1;
    }

    let component_bytes = wat::parse_str(mul_sink_component_wat()).expect("component wat");
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(&component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    let witness_rows: Vec<Vec<pgl_application::F>> = trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    assert!(
        pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &witness_rows, &preload).is_err(),
        "a forged host-event ROM claim must fail the content check"
    );
}

#[test]
fn ccs_rejects_broken_event_schedule() {
    let trace = host_event_trace();

    let program_row = trace
        .iter()
        .find(|row| row.row_kind.is_program())
        .expect("program row");
    let mut witness = build_witness_vector(program_row).unwrap();
    common::assert_satisfied(&witness, "untampered program row");
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE] = pgl_application::F::ONE;
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE_IS_ZERO] = pgl_application::F::ZERO;
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE_INV] = pgl_application::F::ONE;
    common::assert_rejected(&witness, "program row with bindings events still owed");

    let gather_row = trace
        .iter()
        .find(|row| row.row_kind.is_host_event_gather())
        .expect("gather row");
    let mut witness = build_witness_vector(gather_row).unwrap();
    common::assert_satisfied(&witness, "untampered gather row");
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE] = pgl_application::F::ZERO;
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE_IS_ZERO] = pgl_application::F::ONE;
    witness[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_BEFORE_INV] = pgl_application::F::ZERO;
    common::assert_rejected(&witness, "gather row with no host events owed");
}

#[test]
fn ccs_forces_untemplated_import_into_poisoned_schedule() {
    let trace = host_event_trace();
    let call_row = trace
        .iter()
        .find(|row| {
            row.row_kind.is_program()
                && matches!(row.opcode, pgl_wasm::WasmOpcode::Call)
                && !row.target_function_is_guest
        })
        .expect("host-call row");
    let witness = build_witness_vector(call_row).unwrap();
    common::assert_satisfied(&witness, "untampered host-call row");

    let mut forged = witness.clone();
    forged[pgl_wasm::layout::COL_HOST_EVENT_INITIAL_SCHEDULE_COUNT] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_HOST_INITIAL_COUNT] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_HOST_IMPORT_SCHEDULE_COUNTS] = pgl_application::F::ZERO;
    common::assert_rejected(&forged, "untemplated import call claiming a normal schedule");

    let mut poisoned = forged.clone();
    poisoned[pgl_wasm::layout::COL_HOST_EVENTS_REMAINING_AFTER] = -pgl_application::F::ONE;
    common::assert_satisfied(&poisoned, "untemplated import call loads the poisoned schedule");
}

#[test]
fn count_families_are_split_and_biased() {
    let run = run_component();
    let (frefs, export_fref) = run_frefs(&run);
    let mut bindings = test_bindings(frefs[0], frefs[1]);
    bindings
        .exports
        .insert(export_fref, pgl_wasm::host_event_bindings::ExportTemplate::default());

    let mut preload = pgl_wasm::memory_semantics::WasmMemoryPreload::default();
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, run.artifacts());
    let cell = |family: WasmMemoryId, fref: u32| {
        preload
            .entries()
            .into_iter()
            .find(|(memory, address, _)| *memory == family && address == &[fref])
            .map(|(_, _, value)| value)
    };
    for (&fref, template) in &bindings.imports {
        assert_eq!(
            cell(WasmMemoryId::HostEventImportScheduleCount, fref),
            Some(template.events.len() as u32 + 1),
            "import cells live in the import family, biased"
        );
        assert_eq!(
            cell(WasmMemoryId::HostEventExportScheduleCount, fref),
            None,
            "imports must have no export entry-count cell"
        );
    }
    assert_eq!(
        cell(WasmMemoryId::HostEventExportScheduleCount, export_fref),
        Some(1),
        "the export's zero-event entry template is the biased 1, distinct from the zero-filled 0"
    );
    assert_eq!(
        cell(WasmMemoryId::HostEventImportScheduleCount, export_fref),
        None,
        "exports must have no import-schedule count cell"
    );
}

#[test]
fn packed_slot_descriptor_binds_each_decoded_field() {
    use pgl_application::F;
    use pgl_wasm::layout::*;
    let setup = common::host_event_fixture::host_event_lifecycle_setup();
    let row = setup
        .trace
        .iter()
        .find(|row| row.host_event_rom_slot.is_some())
        .unwrap();
    let witness = build_witness_vector(row).unwrap();
    common::assert_satisfied(&witness, "packed slot descriptor");
    for column in [
        COL_HOST_EVENT_SLOT_KIND,
        COL_HOST_EVENT_SLOT_ARG,
        COL_HOST_EVENT_SLOT_VARIANT,
        COL_HOST_EVENT_SLOT_DESCRIPTOR,
        COL_HOST_EVENT_SLOT_TYPE_OR_INPUT,
    ] {
        let mut forged = witness.clone();
        forged[column] += F::ONE;
        common::assert_rejected(&forged, "decoded slot field must match its ROM descriptor");
    }
    for (low, high, radix) in [
        (COL_HOST_EVENT_SLOT_KIND, COL_HOST_EVENT_SLOT_ARG, 32),
        (COL_HOST_EVENT_SLOT_ARG, COL_HOST_EVENT_SLOT_VARIANT, 256),
        (COL_HOST_EVENT_SLOT_VARIANT, COL_HOST_EVENT_SLOT_TYPE_OR_INPUT, 16),
    ] {
        let mut forged = witness.clone();
        forged[low] += F::from_u64(radix);
        forged[high] -= F::ONE;
        common::assert_rejected(&forged, "slot fields cannot carry into an adjacent field");
    }
}
