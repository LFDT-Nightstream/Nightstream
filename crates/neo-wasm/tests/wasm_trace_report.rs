use neo_wasm::host_event_bindings::{EventBlock, ExportTemplate, HostEventBindings, SlotBinding};
use neo_wasm::trace_report::TraceReport;
use neo_wasm::{collect_wasmtime_steps, traces_from_wasmtime_steps_with_host_events};

#[test]
fn trace_report_counts_executed_loop_and_auxiliary_rows() {
    let wasm = wat::parse_str(
        r#"(module
        (func (export "main") (result i32) (local i32)
            i32.const 3 local.set 0
            loop
                local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
            end
            local.get 0))"#,
    )
    .unwrap();
    let mut bindings = HostEventBindings::default();
    bindings.exports.insert(
        1,
        ExportTemplate {
            entry: vec![EventBlock {
                block: [SlotBinding::Const(0); 8],
                absorb: true,
            }],
            ..Default::default()
        },
    );
    let run = collect_wasmtime_steps(&wasm, &bindings, "main", &[]).unwrap();
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default()).unwrap();
    let report = TraceReport::collect(&trace, 7);
    assert_eq!(report.operations["i32_sub"].rows, 3);
    assert_eq!(report.operations["i32_sub"].stack_reads, 6);
    assert_eq!(report.operations["i32_sub"].stack_writes, 3);
    assert_eq!(report.operations["i32_const"].rows, 4);
    assert_eq!(report.operations["local_get"].rows, 4);
    let sub_pcs: Vec<_> = report
        .program_counters
        .iter()
        .filter(|((_, _, name), _)| name == "i32_sub")
        .collect();
    assert_eq!(sub_pcs.len(), 1);
    assert_eq!(sub_pcs[0].1.rows, 3);
    assert!(report
        .operations
        .keys()
        .any(|name| name.starts_with("aux.")));
    assert_eq!(report.operations.values().map(|c| c.rows).sum::<usize>(), trace.len());
    assert_eq!(
        report
            .bins
            .iter()
            .map(|b| b.values().sum::<usize>())
            .sum::<usize>(),
        trace.len()
    );
    assert!(report.bins.iter().all(|b| b.values().sum::<usize>() <= 7));
    assert_eq!(
        report
            .bins
            .iter()
            .map(|bin| bin.get("Constants").copied().unwrap_or(0))
            .sum::<usize>(),
        4
    );
    let html = report.html("<loop & test>");
    assert!(html.contains("&lt;loop &amp; test&gt;"));
    assert!(!html.contains("NaN"));
}

#[test]
fn empty_trace_report_is_valid() {
    let report = TraceReport::collect(&[], 0);
    assert_eq!(report.total.rows, 0);
    assert!(report.bins.is_empty());
    let html = report.html("Empty");
    assert!(!html.contains("NaN"));
    assert!(!html.contains("inf%"));
}

fn add_report(body: &str) -> neo_wasm::trace_report::AddReport {
    let wasm = wat::parse_str(format!("(module (func (export \"main\") (local i32 i32) {body}))")).unwrap();
    let mut bindings = HostEventBindings::default();
    bindings.exports.insert(
        1,
        ExportTemplate {
            entry: vec![EventBlock {
                block: [SlotBinding::Const(0); 8],
                absorb: true,
            }],
            ..Default::default()
        },
    );
    let run = collect_wasmtime_steps(&wasm, &bindings, "main", &[]).unwrap();
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default()).unwrap();
    neo_wasm::trace_report::AddReport::collect(&trace)
}

#[test]
fn add_report_adjacent_sources_and_local_destinations() {
    let report = add_report(
        "local.get 0 local.get 1 i32.add local.set 0
        local.get 0 i32.const 4 i32.add local.tee 1 drop",
    );
    assert_eq!(report.adds, 2);
    assert_eq!(report.adjacent_adds, 2);
    assert_eq!(report.adjacent_source_rows, 4);
    assert_eq!(report.adjacent_set_rows, 1);
    assert_eq!(report.forms["local + local -> adjacent local_set"], 1);
    assert_eq!(report.forms["constant + local -> adjacent local_tee"], 1);
    assert_eq!(report.adjacent_signed_widths[&4], 1);
    assert_eq!(report.adjacent_unsigned_widths[&3], 1);
}

#[test]
fn add_report_non_adjacent_sources_do_not_match_equal_values() {
    let report = add_report(
        "i32.const 0 nop i32.const 0 nop i32.add nop local.set 0
        local.get 0 i32.const 9 local.set 0 i32.const 3 i32.add drop",
    );
    assert_eq!(report.adds, 2);
    assert_eq!(report.non_adjacent_adds, 1);
    assert_eq!(report.adjacent_adds, 1);
    assert_eq!(report.sources["constant (needs analysis)"], 2);
    assert_eq!(report.sources["local (needs analysis)"], 1);
    assert_eq!(report.sources["constant (adjacent)"], 1);
    assert_eq!(report.destinations["non-adjacent local_set"], 1);
    assert_eq!(report.forms["constant + stack -> stack"], 1);
    assert_eq!(report.adjacent_source_rows, 1);
}

#[test]
fn add_report_block_results_and_computed_values_stay_on_stack() {
    let report = add_report(
        "block (result i32) local.get 0 end i32.const 1 i32.add drop
        i32.const 2 i32.const 3 i32.mul i32.const 4 i32.add drop",
    );
    assert_eq!(report.adds, 2);
    assert_eq!(report.sources["unresolved / boundary (needs analysis)"], 1);
    assert_eq!(report.sources["computed stack value (needs analysis)"], 1);
    assert_eq!(report.sources["constant (adjacent)"], 2);
    assert_eq!(report.adjacent_source_rows, 2);
    assert_eq!(report.forms["constant + stack -> stack"], 2);
}

#[test]
fn add_report_immediate_signed_and_unsigned_boundaries() {
    for (value, signed_bits, unsigned_bits) in [
        (0, 1, 1),
        (-1, 1, 32),
        (127, 8, 7),
        (128, 9, 8),
        (-128, 8, 32),
        (-129, 9, 32),
        (i32::MIN, 32, 32),
        (i32::MAX, 32, 31),
    ] {
        let report = add_report(&format!("local.get 0 i32.const {value} i32.add drop"));
        assert_eq!(report.constants[&value], 1);
        assert_eq!(report.signed_widths[&signed_bits], 1, "{value}");
        assert_eq!(report.unsigned_widths[&unsigned_bits], 1, "{value}");
        assert_eq!(report.adjacent_signed_widths, report.signed_widths);
        assert_eq!(report.adjacent_unsigned_widths, report.unsigned_widths);
    }
}

#[test]
fn add_report_loop_counts_executions_and_not_only_sites() {
    let report = add_report(
        "i32.const 3 local.set 0 loop
        local.get 1 i32.const 4 i32.add local.set 1
        local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0 end",
    );
    assert_eq!(report.adds, 3);
    assert_eq!(report.forms["constant + local -> adjacent local_set"], 3);
    assert_eq!(report.constants[&4], 3);
    assert_eq!(report.adjacent_source_rows, 6);
    assert_eq!(report.adjacent_set_rows, 3);
}

#[test]
fn remaining_add_reasons_separate_mixed_nonadjacent_and_encoding_cases() {
    let cases = [
        (
            "local.get 0 local.get 1 i32.xor local.get 0 i32.add drop",
            "Mixed adjacent direct source + computed stack value",
        ),
        (
            "local.get 0 nop local.get 1 i32.add drop",
            "Non-adjacent local/constant source: needs analysis",
        ),
        (
            "local.get 0 i32.const 2048 i32.add drop",
            "Adjacent pair: constant exceeds signed 12 bits",
        ),
        (
            "i32.const 1 local.get 0 i32.add drop",
            "Adjacent pair: constant in source A",
        ),
        (
            "local.get 0 local.get 1 i32.add drop",
            "Adjacent pair: no operand limitation observed",
        ),
        (
            "local.get 0 local.get 1 i32.xor local.get 0 local.get 1 i32.xor i32.add drop",
            "Two computed stack values",
        ),
    ];
    for (body, reason) in cases {
        let report = add_report(body);
        assert_eq!(
            report.remaining_reasons.get(reason),
            Some(&1),
            "{body}: {:?}",
            report.remaining_reasons
        );
        assert_eq!(report.remaining_reasons.values().sum::<usize>(), report.adds);
        assert_eq!(report.remaining_sites[reason], 1);
    }
}

#[test]
fn remaining_add_reasons_count_loop_executions_separately_from_sites() {
    let report = add_report(
        "i32.const 3 local.set 1 loop $again
        local.get 0 local.get 0 i32.xor local.get 0 i32.add drop
        local.get 1 i32.const 1 i32.sub local.tee 1 br_if $again end",
    );
    let reason = "Mixed adjacent direct source + computed stack value";
    assert_eq!(report.remaining_reasons[reason], 3);
    assert_eq!(report.remaining_sites[reason], 1);
}

#[test]
fn remaining_add_report_recognizes_lowered_stack_results() {
    let wasm = wat::parse_str(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 i32.const 1 i32.add local.get 0 local.get 0 i32.mul i32.add))",
    )
    .unwrap();
    let bindings = HostEventBindings::import_free(1);
    let run = collect_wasmtime_steps(&wasm, &bindings, "main", &[]).unwrap();
    let artifacts = run.artifacts().lower_explicit_binaries().unwrap();
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default()).unwrap();
    let report = neo_wasm::trace_report::AddReport::collect(&trace);
    assert_eq!(report.explicit_adds, 1);
    assert_eq!(report.adds, 1);
    assert_eq!(report.remaining_reasons["Two computed stack values"], 1);
}

#[test]
fn remaining_add_report_preserves_sources_across_lowered_adds() {
    let wasm = wat::parse_str(
        "(module (func (export \"main\") (result i32) (local i32)
        local.get 0 local.get 0 i32.const 1 i32.add local.set 0
        i32.const 2 i32.const 3 i32.mul i32.add))",
    )
    .unwrap();
    let bindings = HostEventBindings::import_free(1);
    let run = collect_wasmtime_steps(&wasm, &bindings, "main", &[]).unwrap();
    let artifacts = run.artifacts().lower_explicit_binaries().unwrap();
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default()).unwrap();
    let report = neo_wasm::trace_report::AddReport::collect(&trace);
    assert_eq!(report.explicit_adds, 1);
    assert_eq!(
        report.remaining_reasons["Non-adjacent local/constant source: needs analysis"],
        1
    );
}
