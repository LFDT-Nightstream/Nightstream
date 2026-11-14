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
