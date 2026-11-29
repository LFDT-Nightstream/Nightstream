use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};

use neo_reductions::superneo_eval::MatrixRows;

use super::Circuit;
use crate::{application::poseidon2_hash_chain_v1, Engine};

fn word(input: &mut impl Read) -> u64 {
    let mut bytes = [0; 8];
    input
        .read_exact(&mut bytes)
        .expect("truncated Lean row stream");
    u64::from_le_bytes(bytes)
}

fn compare(package: &str, index: usize) {
    let circuit = Circuit::compile(poseidon2_hash_chain_v1().unwrap()).unwrap();
    let verifier = circuit.verifier(Engine::Optimized, 109).unwrap();
    let relation = &verifier.lifecycle.relations()[index];
    let actual = relation.step().expanded().rows();
    let factored = relation.factored().unwrap().unwrap();
    let slots = factored.slots();
    let emitter =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../formal/nightstream-fprime/.lake/build/bin/emitReferenceRows");
    let mut child = Command::new(emitter)
        .arg(package)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
    let ordinary = usize::try_from(word(&mut input)).unwrap();
    let blocks = usize::try_from(word(&mut input)).unwrap();
    assert_eq!(actual.ordinary_row_count(), ordinary);
    assert_eq!(factored.shape.rows, ordinary + 150 * blocks);
    assert_eq!(factored.shape.matrices, 4);
    let mut logical = 320u32;
    let mut expected = vec![(0u32, 0u8); slots.starts.len()];
    for (col, slot) in expected[..320].iter_mut().enumerate() {
        *slot = (col as u32, 1);
    }
    let mut source_end = 320;
    for _ in 0..word(&mut input) {
        let first = usize::try_from(word(&mut input)).unwrap();
        let count = usize::try_from(word(&mut input)).unwrap();
        let width = u8::try_from(word(&mut input)).unwrap();
        source_end = source_end.max(first + count);
        for slot in &mut expected[first..first + count] {
            assert_eq!(slot.1, 0);
            *slot = (logical, width);
            logical += u32::from(width);
        }
    }
    assert_eq!(slots.starts.len(), source_end);
    assert_eq!(slots.ratio.canonical_word(), 3);
    assert_eq!(relation.step().expanded().layout().width(), logical as usize);
    assert_eq!(factored.shape.columns, (logical as usize).div_ceil(64) * 64);
    assert_eq!(slots.starts.len(), slots.widths.len());
    for (i, slot) in expected.into_iter().enumerate() {
        assert_eq!((slots.starts[i], slots.widths[i]), slot, "{package} source column {i}");
    }
    for row in 0..factored.shape.rows {
        for port in 0..4 {
            let (columns, values) = actual.entries().port(4 * row + port);
            assert_eq!(
                word(&mut input),
                columns.len() as u64,
                "{package} row {row} port {port} size"
            );
            assert_eq!(columns.len(), values.len());
            for (&col, &value) in columns.iter().zip(values) {
                let pair = (word(&mut input), word(&mut input));
                assert_eq!(
                    pair,
                    (u64::from(col), value.canonical_word()),
                    "{package} row {row} port {port}"
                );
            }
        }
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0, "trailing Lean rows");
    assert!(child.wait().unwrap().success());
}

#[test]
#[ignore = "build the Lean emitReferenceRows executable first"]
fn reference_light_rows() {
    compare("light", 0);
}

#[test]
#[ignore = "build the Lean emitReferenceRows executable first"]
fn reference_refresh_rows() {
    compare("refresh", 1);
}
