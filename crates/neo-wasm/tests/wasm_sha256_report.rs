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
fn sha256_compact_lowered_add_trace_report() {
    let expected = "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925";
    let (_, original) = sha256_corpus::capture(COMPACT_WASM, [0; 32], expected);
    let (preload, trace) = sha256_corpus::capture_with_lowering(COMPACT_WASM, [0; 32], expected, true);
    assert!(trace.len() < original.len());
    let fused = trace
        .iter()
        .filter(|row| row.binary_operands.is_some())
        .count();
    println!(
        "SHA add lowering: {} -> {} trace rows, {fused} explicit adds",
        original.len(),
        trace.len()
    );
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
    neo_wasm::sanity_check_memory_rows(layout, &witnesses, &preload).unwrap();
    let report = neo_wasm::trace_report::TraceReport::collect(&trace, 256);
    assert_eq!(report.adds.explicit_adds, fused);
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
    let output = directory.join("sha256-compact-lowered-adds.html");
    std::fs::write(&output, report.html("SHA-256 compact · explicit adds")).unwrap();
    println!("Trace report: {}", output.display());
}
