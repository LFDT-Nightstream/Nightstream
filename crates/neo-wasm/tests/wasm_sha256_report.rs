#[path = "common/sha256_corpus.rs"]
mod sha256_corpus;

const COMPACT_WASM: &str = "sha256-compact";

#[test]
#[ignore = "Requires local corpus generation: python3 crates/neo-wasm/corpus/regenerate.py"]
fn sha256_compact_trace_report() {
    let (_, trace) = sha256_corpus::capture(
        COMPACT_WASM,
        [0; 32],
        "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
    );
    let report = neo_wasm::trace_report::TraceReport::collect(&trace, 256);
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/wasm-trace-report");
    std::fs::create_dir_all(&directory).unwrap();
    let output = directory.join("sha256-compact.html");
    std::fs::write(&output, report.html("SHA-256 compact · 32 zero input bytes")).unwrap();
    println!("Trace report: {}", output.display());
}

#[test]
#[ignore = "Requires local corpus generation: python3 crates/neo-wasm/corpus/regenerate.py"]
fn sha256_compact_lowered_binary_trace_report() {
    let expected = "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925";
    let (_, original) = sha256_corpus::capture(COMPACT_WASM, [0; 32], expected);
    let (preload, trace) = sha256_corpus::capture_with_lowering(
        COMPACT_WASM,
        [0; 32],
        expected,
        neo_wasm::WasmRewrites {
            binary_operands: true,
            local_copies: false,
        },
    );
    assert!(trace.len() < original.len());
    let fused = trace
        .iter()
        .filter(|row| row.binary_operands.is_some())
        .count();
    println!(
        "SHA binary lowering: {} -> {} trace rows, {fused} explicit binary operations",
        original.len(),
        trace.len()
    );
    let mut reductions = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    for row in &trace {
        if let Some(d) = row.binary_operands {
            let store = row.stack_write0.unwrap().addr_lo / 2 < row.state_after.stack_frame_base;
            let counts = reductions.entry(row.info.name).or_default();
            counts.0 += 1;
            counts.1 += (i32::from(d.stack_delta) + 1 + 2 * i32::from(store)) as usize;
        }
    }
    assert_eq!(
        reductions.values().map(|v| v.1).sum::<usize>(),
        original.len() - trace.len()
    );
    for (opcode, (explicit, removed)) in reductions {
        println!("{opcode}: {explicit} explicit rows, {removed} removed rows");
    }
    check_trace(&preload, &trace);
    let report = neo_wasm::trace_report::TraceReport::collect(&trace, 256);
    assert_eq!(
        report.adds.explicit_adds,
        trace
            .iter()
            .filter(|row| row.opcode == neo_wasm::WasmOpcode::I32Add && row.binary_operands.is_some())
            .count()
    );
    assert_eq!(report.adds.remaining_reasons.values().sum::<usize>(), report.adds.adds);
    println!("Remaining adds: {}", report.adds.adds);
    for (reason, count) in &report.adds.remaining_reasons {
        println!(
            "{reason}: {count} executions, {} sites",
            report.adds.remaining_sites[reason]
        );
    }
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/wasm-trace-report");
    std::fs::create_dir_all(&directory).unwrap();
    let output = directory.join("sha256-compact-lowered-binaries.html");
    std::fs::write(&output, report.html("SHA-256 compact · explicit binary operations")).unwrap();
    println!("Trace report: {}", output.display());
}

#[test]
#[ignore = "Requires local SHA-256 corpus generation"]
fn sha256_local_copy_comparison() {
    for binary_operands in [false, true] {
        for local_copies in [false, true] {
            let options = neo_wasm::WasmRewrites {
                binary_operands,
                local_copies,
            };
            let (preload, trace) = sha256_corpus::capture_with_lowering(
                COMPACT_WASM,
                [0; 32],
                "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
                options,
            );
            println!("{options:?}: {} rows", trace.len());
            if local_copies {
                check_trace(&preload, &trace);
            }
        }
    }
}

fn check_trace(preload: &neo_wasm::WasmMemoryPreload, trace: &[neo_wasm::WasmVmStep]) {
    let layout = neo_wasm::build_wasm_relation_layout();
    let relation = neo_wasm::build_wasm_relation().unwrap();
    let witnesses: Vec<_> = trace
        .iter()
        .map(|row| {
            let witness = neo_wasm::build_witness_vector(row).unwrap();
            relation.r1cs().check_rows(&witness).unwrap();
            neo_wasm::audit_operation_witness(&witness).unwrap();
            witness
        })
        .collect();
    neo_application::check_continuity_rows(&layout.auxiliary.continuity, &witnesses).unwrap();
    neo_wasm::sanity_check_memory_rows(layout, &witnesses, preload).unwrap();
}
