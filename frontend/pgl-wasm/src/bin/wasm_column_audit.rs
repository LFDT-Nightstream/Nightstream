//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/bin/wasm_column_audit.rs`
//! (Apache-2.0; see `NOTICE`).

use std::{fs, path::Path};

use pgl_application::render_column_audit_html;
use pgl_wasm::operations::{r1cs::operation_circuit, OPERATIONS_REGION};
use pgl_wasm::{build_wasm_relation_layout, RANGE_BITS_REGION};

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        eprintln!("usage: wasm_column_audit");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    if std::env::args().nth(1).is_some() {
        return Err("this command takes no arguments".to_owned());
    }

    let relation = operation_circuit().map_err(|e| e.to_string())?.relation();
    let layout = build_wasm_relation_layout();
    let document = render_column_audit_html(
        "WASM column audit",
        relation,
        &layout.auxiliary.memory,
        &layout.auxiliary.continuity,
        &[RANGE_BITS_REGION, OPERATIONS_REGION],
    );

    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("pgl-wasm belongs to the frontend workspace");
    let output_dir = workspace.join("target/wasm-column-audit");
    fs::create_dir_all(&output_dir)
        .map_err(|error| format!("create audit output directory {}: {error}", output_dir.display()))?;
    let output = output_dir.join("index.html");
    fs::write(&output, document).map_err(|error| format!("write audit report {}: {error}", output.display()))?;
    println!("wrote {}", output.display());
    Ok(())
}
