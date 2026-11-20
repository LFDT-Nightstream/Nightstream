use neo_wasm::{
    collect_wasmtime_steps, host_event_bindings::HostEventBindings, trace_report::FusionReport,
    traces_from_wasmtime_steps_with_host_events,
};

fn report(body: &str, lower: bool) -> FusionReport {
    let wasm = wat::parse_str(format!("(module (func (export \"main\") (local i32 i32) {body}))")).unwrap();
    let bindings = HostEventBindings::import_free(1);
    let run = collect_wasmtime_steps(&wasm, &bindings, "main", &[]).unwrap();
    let artifacts = if lower {
        run.artifacts().lower_explicit_binaries().unwrap()
    } else {
        run.artifacts().clone()
    };
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default()).unwrap();
    FusionReport::collect(&trace)
}

#[test]
fn operands_and_result_stores_are_grouped_by_consumer() {
    let r = report(
        "local.get 0 i32.const 7 i32.xor local.tee 1
        i32.const 3 i32.shr_u local.set 0",
        false,
    );
    let xor = &r.operands["i32_xor"];
    assert_eq!(
        (
            xor.adjacent_locals,
            xor.adjacent_constants,
            xor.signed_12_constants,
            xor.adjacent_tees
        ),
        (1, 1, 1, 1)
    );
    let shift = &r.operands["i32_shr_u"];
    assert_eq!((shift.adjacent_constants, shift.adjacent_sets), (1, 1));
}

#[test]
fn delayed_local_reads_distinguish_local_writes() {
    for (middle, stable, changed) in [("nop", 1, 0), ("i32.const 9 local.set 0", 0, 1)] {
        let r = report(&format!("local.get 0 {middle} i32.const 1 i32.xor drop"), false);
        let xor = &r.operands["i32_xor"];
        assert_eq!((xor.nonadjacent_locals, xor.changed_locals), (stable, changed));
    }
    let r = report(
        "local.get 0 local.get 0 i32.const 1 i32.add local.set 0 i32.const 3 i32.xor drop",
        true,
    );
    assert_eq!(r.operands["i32_xor [explicit]"].changed_locals, 1);
}

#[test]
fn dependency_edges_use_producers_and_separate_adjacency() {
    let r = report(
        "i32.const 1 i32.const 2 i32.xor i32.const 3 i32.const 4 i32.and i32.or drop",
        false,
    );
    assert_eq!(r.computation_edges["i32_xor → i32_or"], 1);
    assert_eq!(r.computation_edges["i32_and → i32_or"], 1);
    assert!(!r
        .adjacent_computation_edges
        .contains_key("i32_xor → i32_or"));
    assert_eq!(r.adjacent_computation_edges["i32_and → i32_or"], 1);
    assert_eq!(r.sequences["i32_and → i32_or"], 1);
}

#[test]
fn loops_count_dynamic_uses_without_crossing_control_boundaries() {
    let r = report(
        "i32.const 3 local.set 1 loop $again
        local.get 0 i32.const 1 i32.xor local.set 0
        local.get 1 i32.const 1 i32.sub local.tee 1 br_if $again end",
        false,
    );
    let xor = &r.operands["i32_xor"];
    assert_eq!(
        (
            xor.executions,
            xor.adjacent_locals,
            xor.adjacent_constants,
            xor.adjacent_sets
        ),
        (3, 3, 3, 3)
    );
    assert!(r.sequences.keys().all(|pattern| !pattern.contains("br_if")));
    let r = report("block (result i32) local.get 0 end i32.const 1 i32.xor drop", false);
    assert_eq!(
        r.operands["i32_xor"].adjacent_locals + r.operands["i32_xor"].nonadjacent_locals,
        0
    );
}

#[test]
fn immediate_width_counts_do_not_assume_a_future_encoding() {
    let r = report("local.get 0 i32.const 2048 i32.xor drop", false);
    assert_eq!(r.operands["i32_xor"].adjacent_constants, 1);
    assert_eq!(r.operands["i32_xor"].signed_12_constants, 0);
}
