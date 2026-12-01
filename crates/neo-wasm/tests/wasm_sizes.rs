//! `decisions/wasm-fixed-sizes.md`, `decisions/wasm-light-compression.md`.

mod common;

use neo_math::F;
use neo_wasm::host_event_bindings::HostEventBindings;
use neo_wasm::memory_semantics::preload_host_event_tables;
use neo_wasm::nebula::{step_inputs, WasmApplicationError, WasmLimits, WasmSize};
use neo_wasm::{preload_from_program_artifacts, top_level_initial_state, WasmMemoryPreload, WasmStepState, WasmVmStep};
use nightstream::nebula::{Application, Run};
use p3_field::PrimeField64;

fn fib(rounds: u32) -> String {
    FIB.replacen("i32.const 2", &format!("i32.const {rounds}"), 1)
}

const FIB: &str = r#"(module
  (func (export "main") (result i32)
    (local i32 i32 i32)
    i32.const 2
    local.set 0
    i32.const 1
    local.set 1
    i32.const 0
    local.set 2
    (loop $L
      local.get 1
      local.get 2
      i32.add
      local.get 2
      local.set 1
      local.set 2
      local.get 0
      i32.const 1
      i32.sub
      local.tee 0
      br_if $L
    )
    local.get 2))"#;

fn nops(count: usize) -> String {
    format!(
        r#"(module (func (export "main") (result i32) {} i32.const 7))"#,
        "nop ".repeat(count)
    )
}

fn run_of(wat: &str) -> (WasmMemoryPreload, WasmStepState, Vec<WasmVmStep>) {
    let checked = common::checked_main(wat);
    let tables = &checked.artifacts.tables;
    let (export_fref, entry_pc) = tables
        .function_entries
        .iter()
        .copied()
        .max_by_key(|(_, pc)| *pc)
        .expect("a function");
    let mut preload = preload_from_program_artifacts(&checked.artifacts);
    preload_host_event_tables(
        &mut preload,
        &HostEventBindings::import_free(u32::try_from(export_fref).unwrap()),
        &checked.artifacts,
    )
    .expect("host-event tables");
    (
        preload,
        top_level_initial_state(tables, entry_pc).unwrap(),
        checked.trace,
    )
}

#[test]
fn each_size_is_a_secure_geometry_whose_regions_fit_its_spaces() {
    let mut smaller: Option<WasmLimits> = None;
    for size in WasmSize::ALL {
        let geometry = size.geometry();
        assert!(geometry.is_valid(), "{size:?}");
        assert!(
            geometry.max_tuples() <= 139_509,
            "{size:?} keeps SPEC.md section 7.1, rule 6"
        );
        let (_, used) = size.limits().regions().unwrap();
        assert!(
            used[0] <= 1 << geometry.r && used[1] <= 1 << geometry.mu,
            "{size:?} uses {used:?}"
        );
        assert_eq!(size.application().unwrap().port_count(), geometry.b_ops);
        let rows = match size {
            WasmSize::Micro => 24_000,
            WasmSize::Small => 9_728,
            WasmSize::Medium | WasmSize::Large => 15_936,
        };
        assert_eq!(size.max_rows(), rows, "{size:?}");
        assert!(
            geometry.n * geometry.s_max <= 65,
            "{size:?}: no proof reaches the refresh fold of step 66"
        );
        if let Some(smaller) = smaller {
            assert!(size.limits().holds(&smaller), "{size:?} holds the smaller sizes");
        }
        smaller = Some(size.limits());
    }
}

#[test]
fn small_holds_128_blocks_of_distinct_u32_literals() {
    use neo_wasm::host_event_bindings::{EventBlock, ExportTemplate, SlotBinding};
    let checked = common::checked_main(FIB);
    let mut bindings = HostEventBindings::default();
    for (count, expected) in [(65, WasmSize::Small), (128, WasmSize::Small), (129, WasmSize::Large)] {
        let entry = (0..count)
            .map(|block| EventBlock {
                block: std::array::from_fn(|slot| SlotBinding::Const(u32::MAX - (8 * block + slot as u32))),
                absorb: true,
            })
            .collect();
        bindings.exports.insert(
            1,
            ExportTemplate {
                entry,
                ..Default::default()
            },
        );
        let mut preload = WasmMemoryPreload::default();
        preload_host_event_tables(&mut preload, &bindings, &checked.artifacts).expect("host-event tables");
        let limits = WasmLimits::of(&[&preload], &[]).unwrap();
        assert_eq!(WasmSize::smallest(&limits, 1), Some(expected));
    }
    assert_eq!(WasmSize::Small.limits().regions().unwrap().1, [4032, 962]);
}

#[test]
fn the_starstream_test_transactions_fit_micro_or_small() {
    let need = |pc, function, event, linear_memory, global| WasmLimits {
        pc,
        function,
        event,
        slot: 3,
        stack: 5,
        linear_memory,
        global,
        ..WasmLimits::default()
    };
    for (name, limits, rows, size) in [
        ("minimal_method_call", need(7, 5, 3, 0, 0), 363, WasmSize::Micro),
        ("storage_counter", need(7, 5, 3, 4, 0), 387, WasmSize::Micro),
        ("multi_utxo", need(8, 5, 3, 4, 0), 482, WasmSize::Micro),
        ("effect_reentry", need(5, 4, 2, 0, 0), 328, WasmSize::Micro),
        ("full Small", need(8, 6, 7, 4, 0), 9_728, WasmSize::Small),
        ("one row past Small", need(8, 6, 7, 4, 0), 9_729, WasmSize::Medium),
        ("score", need(8, 6, 3, 4, 0), 903, WasmSize::Small),
        ("distinct_utxo_types", need(8, 6, 3, 5, 4), 646, WasmSize::Small),
    ] {
        assert_eq!(WasmSize::smallest(&limits, rows), Some(size), "{name}");
    }
}

/// SPEC.md section 7.1.
#[test]
fn a_size_refuses_more_security_than_its_memory_gives() {
    use nightstream::error::ParamsError;
    use nightstream::nebula::Prover;
    let q = u128::from(F::ORDER_U64);
    for size in WasmSize::ALL {
        let geometry = size.geometry();
        let error = |segments: usize| (2 * geometry.max_tuples() as u128 * segments as u128).checked_mul(1 << 109);
        assert!(
            error(geometry.s_max).is_some_and(|e| e <= q * q),
            "{size:?} keeps 109 bits"
        );
        assert!(
            error(geometry.s_max + 1).is_none_or(|e| e > q * q),
            "{size:?} has the most segments"
        );
        let result = Prover::load(
            "no-circuit-file",
            geometry,
            size.application().unwrap(),
            nightstream::Engine::Optimized,
            110,
        );
        let Err(nightstream::Error::Parameters(error)) = result else {
            panic!("{size:?} accepts 110 bits");
        };
        let error: ParamsError = error;
        assert!(
            matches!(
                error,
                ParamsError::InsufficientStatisticalSecurity {
                    required: 110,
                    available: 109
                }
            ),
            "{size:?}: {error}"
        );
    }
}

#[test]
fn a_prover_takes_the_smallest_size_that_holds_the_run() {
    for (count, size) in [
        (10, Some(WasmSize::Micro)),
        (300, Some(WasmSize::Medium)),
        (600, Some(WasmSize::Large)),
        (1_100, None),
    ] {
        let (preload, _, trace) = run_of(&nops(count));
        match (WasmSize::for_run(&preload, &trace), size) {
            (Ok(found), Some(size)) => assert_eq!(found, size, "{count} nops"),
            (Err(WasmApplicationError::TooLarge(limits)), None) => assert_eq!(limits.pc, 11),
            (other, _) => panic!("{count} nops: {other:?}"),
        }
    }
    let most = WasmSize::ALL
        .map(WasmSize::max_rows)
        .into_iter()
        .max()
        .unwrap();
    assert_eq!(most, WasmSize::Micro.max_rows());
    assert_eq!(WasmSize::smallest(&WasmLimits::default(), most), Some(WasmSize::Micro));
    assert_eq!(WasmSize::smallest(&WasmLimits::default(), most + 1), None);
}

#[test]
fn a_run_steps_natively_through_the_segments_of_its_size() {
    for (wat, size, segments) in [
        (FIB.to_string(), WasmSize::Micro, 1),
        (fib(80), WasmSize::Micro, 2),
        (nops(600), WasmSize::Large, 1),
    ] {
        let (preload, initial, trace) = run_of(&wat);
        assert_eq!(WasmSize::for_run(&preload, &trace).unwrap(), size);
        let app = size.application().unwrap();
        let program = app.program(&preload).unwrap();
        let mut run = Run::new(app, &program, initial);
        let inputs = size
            .segments(&trace)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(inputs.len(), segments, "{size:?}");
        let steps = inputs.concat();
        assert_eq!(
            steps,
            step_inputs(&trace, steps.len(), size.rows()).unwrap(),
            "{size:?}"
        );
        for segment in &inputs {
            run.segment(segment).unwrap();
        }
        assert_eq!(*run.state(), trace.last().unwrap().state_after);
    }
}

#[test]
#[ignore = "Full proof at a fixed size; run it alone, only with approval for a run longer than 300 seconds."]
fn a_micro_proof_verifies() {
    use nightstream::nebula::{Circuit, VerifyError};
    use std::time::Instant;
    let started = Instant::now();
    let (preload, initial, trace) = run_of(FIB);
    let size = WasmSize::for_run(&preload, &trace).unwrap();
    assert_eq!(size, WasmSize::Micro);
    let app = size.application().unwrap();
    let program = app.program(&preload).unwrap();
    let circuit = Circuit::compile(size.geometry(), app).unwrap();
    eprintln!("compile elapsed={:?}", started.elapsed());
    let engine = nightstream::Engine::Optimized;
    let prover = circuit.prover(engine, 109).unwrap();
    let verifier = circuit.verifier(engine, 109).unwrap();
    eprintln!("setup elapsed={:?}", started.elapsed());

    let proving = Instant::now();
    let mut run = prover.start(&program, initial).unwrap();
    for segment in size.segments(&trace).unwrap() {
        run.segment(&segment.unwrap()).unwrap();
    }
    let last = *run.state();
    let proof = run.finish().unwrap();
    eprintln!("prove 1 step elapsed={:?}", proving.elapsed());

    let bytes = prover.encode_proof(&proof).unwrap();
    let verifying = Instant::now();
    let proof = verifier.decode_proof(&bytes).unwrap();
    let verified = verifier.verify(&program, &initial, &last, &proof).unwrap();
    eprintln!("verify elapsed={:?}, proof bytes={}", verifying.elapsed(), bytes.len());
    assert_eq!(verified.steps, 1);
    let mut other = last;
    other.pc += 1;
    assert!(matches!(
        verifier.verify(&program, &initial, &other, &proof),
        Err(VerifyError::Proof(_))
    ));
    eprintln!("total elapsed={:?}", started.elapsed());
}

#[test]
#[ignore = "Two full proofs; needs --features nightstream/metal on Apple hardware. Run it alone."]
fn a_micro_metal_proof_equals_the_cpu_proof() {
    use nightstream::nebula::Circuit;
    use nightstream::Engine;
    use std::time::Instant;
    let (preload, initial, trace) = run_of(FIB);
    let size = WasmSize::for_run(&preload, &trace).unwrap();
    let app = size.application().unwrap();
    let program = app.program(&preload).unwrap();
    let circuit = Circuit::compile(size.geometry(), app).unwrap();
    let segments = size
        .segments(&trace)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let [on_cpu, on_metal] = [Engine::Optimized, Engine::Metal].map(|engine| {
        let prover = circuit.prover(engine, 109).unwrap();
        let proving = Instant::now();
        let mut run = prover.start(&program, initial).unwrap();
        for segment in &segments {
            run.segment(segment).unwrap();
        }
        let last = *run.state();
        let bytes = prover.encode_proof(&run.finish().unwrap()).unwrap();
        eprintln!(
            "prove on {engine:?} elapsed={:?}, proof bytes={}",
            proving.elapsed(),
            bytes.len()
        );
        (last, bytes)
    });
    assert!(on_cpu == on_metal, "the Metal proof differs from the CPU proof");
    let (last, bytes) = on_metal;
    for engine in [Engine::Optimized, Engine::Metal] {
        let verifier = circuit.verifier(engine, 109).unwrap();
        let verifying = Instant::now();
        let proof = verifier.decode_proof(&bytes).unwrap();
        verifier.verify(&program, &initial, &last, &proof).unwrap();
        eprintln!("verify on {engine:?} elapsed={:?}", verifying.elapsed());
    }
}

/// SPEC.md Algorithm 9; `decisions/wasm-light-compression.md`.
#[test]
#[ignore = "Production-size compression; run it alone under the 300-second cap."]
fn a_micro_proof_compresses_with_two_claims() {
    use nightstream::nebula::Circuit;
    use std::time::Instant;
    let started = Instant::now();
    let (preload, initial, trace) = run_of(&fib(32));
    let size = WasmSize::for_run(&preload, &trace).unwrap();
    assert_eq!(size, WasmSize::Micro);
    assert!(trace.len() <= size.rows().get(), "one step of {} rows", trace.len());
    let app = size.application().unwrap();
    let program = app.program(&preload).unwrap();
    let circuit = Circuit::compile(size.geometry(), app).unwrap();
    let engine = nightstream::Engine::Optimized;
    let prover = circuit.prover(engine, 109).unwrap();
    let verifier = circuit.verifier(engine, 109).unwrap();
    eprintln!("compile elapsed={:?}", started.elapsed());

    let mut run = prover.start(&program, initial).unwrap();
    for segment in size.segments(&trace).unwrap() {
        run.segment(&segment.unwrap()).unwrap();
    }
    let last = *run.state();
    let proof = run.finish().unwrap();
    assert_eq!(
        verifier
            .verify(&program, &initial, &last, &proof)
            .unwrap()
            .steps,
        1
    );
    eprintln!("prove {} rows elapsed={:?}", trace.len(), started.elapsed());

    let setup = prover.compression_setup().unwrap();
    let key = verifier.compression_key().unwrap();
    eprintln!("compression setup elapsed={:?}", started.elapsed());
    let compressing = Instant::now();
    let compressed = prover.compress(&proof, &setup).unwrap();
    eprintln!("compress elapsed={:?}", compressing.elapsed());
    let verifying = Instant::now();
    let verified = verifier
        .verify_final(&program, &initial, &last, &key, &compressed)
        .unwrap();
    eprintln!("verify_final elapsed={:?}", verifying.elapsed());
    assert_eq!(verified.steps, 1);
    let mut other = last;
    other.pc += 1;
    assert!(verifier
        .verify_final(&program, &initial, &other, &key, &compressed)
        .is_err());
    eprintln!("total elapsed={:?}", started.elapsed());
}

/// SPEC.md Algorithm 11, Rejects.
fn the_light_relation_fits_the_key(size: WasmSize) {
    use nightstream::nebula::Circuit;
    use std::time::Instant;
    let started = Instant::now();
    let circuit = Circuit::compile(size.geometry(), size.application().unwrap()).unwrap();
    let verifier = circuit
        .verifier(nightstream::Engine::Optimized, 109)
        .unwrap();
    let key = verifier.compression_key().unwrap().to_bytes();
    assert_eq!(&key[..16], b"NS-COMPRESS-VK-1");
    assert_eq!(
        key[16..24],
        (1u64 << 19).to_le_bytes(),
        "{size:?}: the key of 2^19 blocks"
    );
    eprintln!("{size:?}: compile and key elapsed={:?}", started.elapsed());
}

#[test]
#[ignore = "Compiles a production-size circuit; run it alone under the 300-second cap."]
fn the_small_light_relation_fits_the_key() {
    the_light_relation_fits_the_key(WasmSize::Small);
}

#[test]
#[ignore = "Compiles a production-size circuit; run it alone under the 300-second cap."]
fn the_medium_light_relation_fits_the_key() {
    the_light_relation_fits_the_key(WasmSize::Medium);
}

#[test]
#[ignore = "Compiles a production-size circuit; run it alone under the 300-second cap."]
fn the_large_light_relation_fits_the_key() {
    the_light_relation_fits_the_key(WasmSize::Large);
}
