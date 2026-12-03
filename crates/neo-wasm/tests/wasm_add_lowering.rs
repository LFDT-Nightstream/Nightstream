mod common;

use neo_wasm::{
    collect_wasmtime_steps, host_event_bindings::HostEventBindings, traces_from_wasmtime_steps,
    traces_from_wasmtime_steps_with_host_events, WasmOpcode, WasmProgramArtifacts, WasmVmStep,
};

fn capture(source: &str) -> neo_wasm::WasmtimeTraceRun {
    let wasm = wat::parse_str(source).unwrap();
    collect_wasmtime_steps(&wasm, &HostEventBindings::default(), "main", &[]).unwrap()
}

fn lowered(run: &neo_wasm::WasmtimeTraceRun) -> WasmProgramArtifacts {
    let mut artifacts = run.artifacts().lower_explicit_binaries().unwrap();
    let fref = run
        .steps
        .iter()
        .find_map(|row| row.current_function_ref)
        .unwrap();
    artifacts.host_event_bindings = HostEventBindings::import_free(fref);
    artifacts
}

fn check(source: &str, static_merges: usize, dynamic_merges: usize, removed: usize) -> Vec<WasmVmStep> {
    let run = capture(source);
    let original = traces_from_wasmtime_steps(&run.steps).unwrap();
    let artifacts = lowered(&run);
    assert_eq!(
        artifacts
            .tables
            .program_decode
            .iter()
            .filter(|e| e.binary_operands.is_some())
            .count(),
        static_merges
    );
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default()).unwrap();
    assert_eq!(
        trace.iter().filter(|r| r.binary_operands.is_some()).count(),
        dynamic_merges
    );
    assert_eq!(original.len() - trace.len(), removed);
    assert_eq!(
        original.last().unwrap().state_after.output,
        trace.last().unwrap().state_after.output
    );
    common::sanity_check_trace(&trace, &artifacts);
    common::ccs_check_trace(&trace);
    assert!(artifacts.lower_explicit_binaries().is_err());
    trace
}

#[test]
fn adjacent_locals_write_to_stack_or_local() {
    for store in [false, true] {
        let end = if store { "local.set 0 local.get 0" } else { "" };
        let trace = check(
            &format!(
                "(module (func (export \"main\") (result i32) (local i32 i32)
            i32.const 7 local.set 0 i32.const 9 local.set 1
            local.get 0 local.get 1 i32.add {end}))"
            ),
            1,
            1,
            if store { 3 } else { 2 },
        );
        let add = trace.iter().find(|r| r.binary_operands.is_some()).unwrap();
        assert_eq!(add.binary_operands.unwrap().stack_delta, if store { 0 } else { 1 });
        assert_eq!(add.stack_write0.unwrap().value_lo, 16);
    }
}

#[test]
fn signed_immediate_limits_and_fallback() {
    for value in [-2049, -2048, -1, 0, 2047, 2048] {
        let eligible = usize::from((-2048..=2047).contains(&value));
        check(
            &format!(
                "(module (func (export \"main\") (result i32) (local i32)
            local.get 0 i32.const {value} i32.add))"
            ),
            1,
            1,
            1 + eligible,
        );
    }
}

#[test]
fn loop_reuses_the_plan_and_remaps_branch_targets() {
    check(
        "(module (func (export \"main\") (result i32) (local i32)
        loop $again
            local.get 0 i32.const 1 i32.add local.set 0
            local.get 0 i32.const 3 i32.lt_u br_if $again
        end local.get 0))",
        1,
        3,
        9,
    );
}

#[test]
fn guest_calls_remap_entries_returns_and_frame_offsets() {
    let trace = check(
        "(module
        (func $sum (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
        (func (export \"main\") (result i32) (local i32)
            local.get 0 i32.const 2 i32.add
            i32.const 3 call $sum
            local.get 0 i32.const 4 i32.add i32.add))",
        3,
        3,
        6,
    );
    assert!(trace
        .iter()
        .any(|r| r.binary_operands.is_some() && r.state_before.locals_fbp > 0));
}

#[test]
fn nonadjacent_sources_lower_but_cross_block_sources_stay_on_stack() {
    check(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 nop local.get 0 i32.add))",
        1,
        1,
        2,
    );
    check(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 block (result i32) local.get 0 end i32.add))",
        0,
        0,
        0,
    );
}

#[test]
fn trace_plan_rejects_missing_reordered_or_changed_instructions() {
    let run = capture(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 i32.const 1 i32.add))",
    );
    let artifacts = lowered(&run);
    let start = run
        .steps
        .iter()
        .position(|r| r.opcode_decoded == Some(WasmOpcode::LocalGet))
        .unwrap();
    for mode in 0..3 {
        let mut steps = run.steps.clone();
        match mode {
            0 => {
                steps.remove(start);
            }
            1 => steps.swap(start + 1, start + 2),
            _ => steps[start + 1].immediate_i32 = Some(2),
        }
        assert!(traces_from_wasmtime_steps_with_host_events(&steps, &artifacts, Default::default()).is_err());
    }
}

#[test]
fn branch_tables_and_indirect_calls_keep_reserved_pc_slots() {
    check(
        "(module
        (type $binary (func (param i32 i32) (result i32)))
        (table 1 funcref) (elem (i32.const 0) $sum)
        (func $sum (type $binary) local.get 0 local.get 1 i32.add)
        (func (export \"main\") (result i32) (local i32)
            block $outer block $inner
                local.get 0 i32.const 2 i32.add local.set 0
                i32.const 0 br_table $inner $outer
            end
                local.get 0 i32.const 3 i32.add local.set 0
            end
            local.get 0 i32.const 7 i32.const 0 call_indirect (type $binary)))",
        3,
        3,
        8,
    );
}

#[test]
fn unreachable_and_out_of_range_operands_stay_unfused() {
    check(
        "(module (func (export \"main\") (result i32) (local i32)
        i32.const 5 return local.get 0 local.get 0 i32.add))",
        0,
        0,
        0,
    );
    let locals = "i32 ".repeat(1025);
    check(
        &format!(
            "(module (func (export \"main\") (result i32) (local {locals})
        local.get 1024 local.get 1024 i32.add local.set 0 local.get 0))"
        ),
        0,
        0,
        0,
    );
}

#[test]
fn program_lowering_is_independent_of_capture() {
    let source = "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 i32.const 1 i32.add))";
    let wasm = wat::parse_str(source).unwrap();
    let parsed = neo_wasm::extract_wasm_program_artifacts(&wasm)
        .unwrap()
        .lower_explicit_binaries()
        .unwrap();
    let captured = lowered(&capture(source));
    assert_eq!(parsed.tables.program_decode, captured.tables.program_decode);
    assert_eq!(parsed.tables.pc_rom, captured.tables.pc_rom);
    assert_eq!(parsed.tables.function_entries, captured.tables.function_entries);
}

#[test]
fn mixed_sources_work_in_both_orders() {
    for operands in [
        "local.get 1 local.get 1 i32.mul local.get 0",
        "local.get 0 local.get 1 local.get 1 i32.mul",
    ] {
        for store in [false, true] {
            let tail = if store { "local.set 0 local.get 0" } else { "" };
            let trace = check(
                &format!(
                    "(module (func (export \"main\") (result i32) (local i32 i32)
                i32.const 7 local.set 0 i32.const 3 local.set 1
                {operands} i32.add {tail}))"
                ),
                1,
                1,
                1 + usize::from(store),
            );
            let add = trace.iter().find(|r| r.binary_operands.is_some()).unwrap();
            assert_eq!(add.binary_operands.unwrap().stack_delta, if store { -1 } else { 0 });
            assert_eq!(add.stack_write0.unwrap().value_lo, 16);
        }
    }
}

#[test]
fn local_writes_invalidate_delayed_reads_but_other_locals_do_not() {
    for (middle, removed) in [
        ("i32.const 9 local.set 0 local.get 1 local.get 1 i32.mul", 0),
        ("i32.const 9 local.tee 0 i32.const 3 i32.mul", 0),
        ("i32.const 9 local.set 1 local.get 1 local.get 1 i32.mul", 1),
    ] {
        check(
            &format!(
                "(module (func (export \"main\") (result i32) (local i32 i32)
            i32.const 7 local.set 0 i32.const 3 local.set 1
            local.get 0 {middle} i32.add))"
            ),
            removed,
            removed,
            removed,
        );
    }
}

#[test]
fn final_offsets_account_for_outer_source_removal() {
    let trace = check(
        "(module (func (export \"main\") (result i32) (local i32 i32)
        i32.const 7 local.set 0 i32.const 3 local.set 1
        local.get 0 local.get 1 i32.const 2 i32.add i32.add))",
        2,
        2,
        3,
    );
    let adds: Vec<_> = trace
        .iter()
        .filter(|r| r.binary_operands.is_some())
        .collect();
    for add in &adds {
        assert_eq!(add.stack_write0.unwrap().addr_lo, 2 * add.state_before.stack_frame_base);
        assert_eq!(add.binary_operands.unwrap().destination, 2);
    }
    assert_eq!(adds[0].binary_operands.unwrap().stack_delta, 1);
    assert_eq!(adds[1].binary_operands.unwrap().stack_delta, 0);
    assert_eq!(adds[1].stack_write0.unwrap().value_lo, 12);
}

#[test]
fn constants_swap_into_source_b_and_two_constants_keep_one_stack_slot() {
    for operands in ["i32.const 5 local.get 0", "local.get 0 i32.const 5"] {
        let trace = check(
            &format!(
                "(module (func (export \"main\") (result i32) (local i32)
            {operands} i32.add))"
            ),
            1,
            1,
            2,
        );
        assert!(
            trace
                .iter()
                .find_map(|r| r.binary_operands)
                .unwrap()
                .immediate
        );
    }
    check(
        "(module (func (export \"main\") (result i32) i32.const 2 i32.const 3 i32.add))",
        1,
        1,
        1,
    );
}

#[test]
fn destination_only_fusion_pops_both_computed_values() {
    let trace = check(
        "(module (func (export \"main\") (result i32) (local i32)
        i32.const 2 i32.const 3 i32.mul i32.const 4 i32.const 5 i32.mul
        i32.add local.set 0 local.get 0))",
        1,
        1,
        1,
    );
    assert_eq!(
        trace
            .iter()
            .find_map(|r| r.binary_operands)
            .unwrap()
            .stack_delta,
        -2
    );
}

#[test]
fn removed_slots_preserve_wide_intermediate_values() {
    check(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 i64.const 0x100000001 i64.const 0x100000003 i64.xor i32.wrap_i64 i32.add))",
        1,
        1,
        1,
    );
}

#[test]
fn trap_and_call_boundaries_stop_delayed_source_analysis() {
    check(
        "(module (memory 1) (func (export \"main\") (result i32) (local i32)
        local.get 0 i32.const 0 i32.load i32.add))",
        0,
        0,
        0,
    );
    check(
        "(module (func $value (result i32) i32.const 2)
        (func (export \"main\") (result i32) (local i32) local.get 0 call $value i32.add))",
        0,
        0,
        0,
    );
}

#[test]
fn fused_store_invalidates_an_earlier_local_read() {
    let trace = check(
        "(module (func (export \"main\") (result i32) (local i32)
        i32.const 7 local.set 0
        local.get 0 local.get 0 i32.const 1 i32.add local.set 0
        local.get 0 local.get 0 i32.mul i32.add))",
        1,
        1,
        3,
    );
    assert_eq!(trace.last().unwrap().state_after.output.value_lo, 71);
}

#[test]
fn source_order_uses_the_wider_second_offset_field() {
    let locals = "i32 ".repeat(1025);
    let trace = check(
        &format!(
            "(module (func (export \"main\") (result i32) (local {locals})
        local.get 1024 local.get 0 i32.add local.set 0 local.get 0))"
        ),
        1,
        1,
        3,
    );
    let descriptor = trace.iter().find_map(|r| r.binary_operands).unwrap();
    assert_eq!((descriptor.source_a, descriptor.source_b), (0, 1024));
}

#[test]
fn final_stack_destination_fits_at_the_encoding_boundary() {
    let locals = "i32 ".repeat(1023);
    let trace = check(
        &format!(
            "(module (func (export \"main\") (result i32) (local {locals})
        local.get 0 local.get 0 i32.add))"
        ),
        1,
        1,
        2,
    );
    assert_eq!(
        trace
            .iter()
            .find_map(|r| r.binary_operands)
            .unwrap()
            .destination,
        1023
    );
}

#[test]
fn trace_plan_checks_instructions_between_removed_sources_and_add() {
    let run = capture(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 nop local.get 0 i32.add))",
    );
    let artifacts = lowered(&run);
    let position = run
        .steps
        .iter()
        .position(|row| row.opcode_decoded == Some(WasmOpcode::Nop))
        .unwrap();
    for change_opcode in [false, true] {
        let mut steps = run.steps.clone();
        if change_opcode {
            steps[position].opcode_decoded = Some(WasmOpcode::Drop);
        } else {
            steps.remove(position);
        }
        assert!(traces_from_wasmtime_steps_with_host_events(&steps, &artifacts, Default::default()).is_err());
    }
}

#[test]
fn bitwise_lowering_tracks_sources_versions_and_destinations() {
    for op in ["i32.and", "i32.or", "i32.xor"] {
        for (body, removed) in [
            (format!("local.get 0 local.get 1 {op} local.set 0 local.get 0"), 3),
            (format!("i32.const -1 local.get 0 {op}"), 2),
            (format!("local.get 0 i32.const 2048 {op}"), 1),
            (format!("local.get 0 nop i32.const -2048 {op}"), 2),
            (format!("local.get 0 i32.const 9 local.set 0 i32.const 7 {op}"), 1),
        ] {
            check(
                &format!(
                    "(module (func (export \"main\") (result i32) (local i32 i32)
                i32.const 12345 local.set 0 i32.const 6789 local.set 1 {body}))"
                ),
                1,
                1,
                removed,
            );
        }
    }
}

#[test]
fn mixed_bitwise_chain_uses_final_stack_offsets() {
    check(
        "(module (func (export \"main\") (result i32) (local i32 i32)
        i32.const 12345 local.set 0 i32.const 6789 local.set 1
        local.get 0 i32.const 1 i32.xor local.get 1 i32.and i32.const 2 i32.or
        local.set 0 local.get 0))",
        3,
        3,
        5,
    );
}

#[test]
fn local_copy_preserves_self_alias_and_keeps_wide_values() {
    for (ty, value, copies) in [("i32", "-15", 2), ("i64", "4294967297", 0)] {
        let run = capture(&format!(
            "(module (func (export \"main\") (result {ty}) (local {ty} {ty})
            {ty}.const {value} local.set 0 local.get 0 local.set 0 local.get 0 local.set 1 local.get 1))"
        ));
        let mut artifacts = run
            .artifacts()
            .lower_with_rewrites(neo_wasm::WasmRewrites {
                binary_operands: false,
                local_copies: true,
            })
            .unwrap();
        artifacts.host_event_bindings = HostEventBindings::import_free(1);
        let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default()).unwrap();
        let original = traces_from_wasmtime_steps(&run.steps).unwrap();
        assert_eq!(original.len() - trace.len(), copies);
        assert_eq!(
            original.last().unwrap().state_after.output,
            trace.last().unwrap().state_after.output
        );
        common::sanity_check_trace(&trace, &artifacts);
        common::ccs_check_trace(&trace);
    }
}
