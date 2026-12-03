use neo_wasm::host_event_bindings::{EventBlock, ExportTemplate, HostEventBindings, Limb, MemoryBase, SlotBinding};
use neo_wasm::{collect_wasmtime_steps, preload_from_program_artifacts, traces_from_wasmtime_steps_with_host_events};
use std::time::Instant;
use wasmtime::Val;

fn bindings(wasm: &[u8]) -> HostEventBindings {
    let mut export = None;
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::ExportSection(exports) = payload.unwrap() {
            for item in exports {
                let item = item.unwrap();
                if item.name == "sha256" {
                    assert_eq!(item.kind, wasmparser::ExternalKind::Func);
                    export = Some(item.index + 1);
                }
            }
        }
    }
    let mut bindings = HostEventBindings::default();
    bindings.exports.insert(
        export.expect("sha256 export"),
        ExportTemplate {
            entry: vec![EventBlock {
                block: std::array::from_fn(|i| SlotBinding::InputLocal {
                    input: i as u8,
                    local: i as u8,
                    limb: Limb::Lo,
                }),
                absorb: true,
            }],
            exit: vec![EventBlock {
                block: std::array::from_fn(|i| SlotBinding::MemoryRead32 {
                    base: MemoryBase::Output,
                    byte_offset: (i * 4) as u32,
                }),
                absorb: true,
            }],
            entry_input_count: 8,
        },
    );
    bindings
}

pub fn capture(
    name: &str,
    input: [u8; 32],
    expected: &str,
) -> (neo_wasm::WasmMemoryPreload, Vec<neo_wasm::WasmVmStep>) {
    capture_with_lowering(name, input, expected, Default::default())
}

pub fn capture_with_lowering(
    name: &str,
    input: [u8; 32],
    expected: &str,
    rewrites: neo_wasm::WasmRewrites,
) -> (neo_wasm::WasmMemoryPreload, Vec<neo_wasm::WasmVmStep>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("corpus")
        .join(format!("{name}.wasm"));
    let wasm = std::fs::read(&path).unwrap_or_else(|error| {
        panic!(
            "Cannot read {}: {error}. Run from the repository root: python3 crates/neo-wasm/corpus/regenerate.py",
            path.display()
        )
    });
    let bindings = bindings(&wasm);
    let args: Vec<_> = input
        .chunks_exact(4)
        .map(|bytes| Val::I32(i32::from_le_bytes(bytes.try_into().unwrap())))
        .collect();
    let start = Instant::now();
    let run = collect_wasmtime_steps(&wasm, &bindings, "sha256", &args).expect("SHA-256 execution");
    let capture = start.elapsed();
    let artifacts = if rewrites.binary_operands || rewrites.local_copies {
        run.artifacts()
            .lower_with_rewrites(rewrites)
            .expect("static binary lowering")
    } else {
        run.artifacts().clone()
    };
    assert_eq!(run.results.len(), 1, "hash returned its output pointer");
    let start = Instant::now();
    let trace = traces_from_wasmtime_steps_with_host_events(&run.steps, &artifacts, Default::default())
        .expect("SHA-256 trace normalization");
    let normalize = start.elapsed();
    let blocks: Vec<_> = trace
        .iter()
        .filter(|row| row.row_kind.is_host_event_gather() && row.state_before.host_events.slot_cursor == 7)
        .map(|row| {
            let mut block = row.state_before.event_absorb.evbuf;
            block[7] = row.host_event_word.expect("last event word");
            block
        })
        .collect();
    assert_eq!(blocks.len(), 2, "one input block and one digest block");
    let input_words =
        std::array::from_fn(|i| u64::from(u32::from_le_bytes(input[4 * i..4 * i + 4].try_into().unwrap())));
    assert_eq!(blocks[0], input_words);
    let digest: String = blocks[1]
        .iter()
        .flat_map(|&word| u32::try_from(word).unwrap().to_le_bytes())
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(digest, expected);
    let mut preload = preload_from_program_artifacts(&artifacts);
    neo_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    println!(
        "sha256 wasm_bytes={} program_rows={} trace_rows={} capture={capture:?} normalize={normalize:?}",
        wasm.len(),
        artifacts.tables.program_decode.len(),
        trace.len()
    );
    (preload, trace)
}
