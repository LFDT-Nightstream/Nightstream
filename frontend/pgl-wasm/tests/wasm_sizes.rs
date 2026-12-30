//! `decisions/wasm-fixed-sizes.md`, `decisions/wasm-light-compression.md`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_sizes.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

mod common;

use pgl_application::nebula::{Application, Run};
use pgl_wasm::host_event_bindings::HostEventBindings;
use pgl_wasm::memory_semantics::preload_host_event_tables;
use pgl_wasm::nebula::{step_inputs, WasmApplicationError, WasmLimits, WasmSize};
use pgl_wasm::{preload_from_program_artifacts, top_level_initial_state, WasmMemoryPreload, WasmStepState, WasmVmStep};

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
    );
    (
        preload,
        top_level_initial_state(tables, entry_pc).unwrap(),
        checked.trace,
    )
}

#[test]
fn each_size_has_valid_geometry_and_fits_its_memory_regions() {
    let mut smaller: Option<WasmLimits> = None;
    for size in WasmSize::ALL {
        let geometry = size.geometry();
        assert!(geometry.is_valid(), "{size:?}");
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
fn medium_and_large_fit_the_joint_step_schedule() {
    for (size, bits) in [(WasmSize::Medium, (13, 11)), (WasmSize::Large, (14, 12))] {
        let geometry = size.geometry();
        assert_eq!((geometry.r, geometry.mu), bits);
        assert_eq!((geometry.b_ops, geometry.n, geometry.s_max), (3984, 1, 32));
        assert_eq!(size.rows().get(), 498);
        assert_eq!(size.max_rows(), 15_936);
        assert_eq!(WasmSize::smallest(&size.limits(), 15_936), Some(size));
        assert_eq!(WasmSize::smallest(&size.limits(), 15_937), None);
    }
}

#[test]
fn small_holds_128_blocks_of_distinct_u32_literals() {
    use pgl_wasm::host_event_bindings::{EventBlock, ExportTemplate, SlotBinding};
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
        preload_host_event_tables(&mut preload, &bindings, &checked.artifacts);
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
        (nops(300), WasmSize::Medium, 1),
        (nops(600), WasmSize::Large, 2),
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
            run.steps(segment).unwrap();
        }
        assert_eq!(*run.state(), trace.last().unwrap().state_after);
    }
}

#[test]
fn reused_segments_match_borrowed_steps_and_retry_after_rejection() {
    use pgl_application::nebula::{live, Transition};
    use pgl_wasm::nebula::{state_words, WasmStepError};

    let (mut batch, mut witness) = (Vec::new(), Vec::new());
    for (size, wat) in [
        (WasmSize::Micro, fib(80)),
        (WasmSize::Small, FIB.to_owned()),
        (WasmSize::Medium, nops(300)),
        (WasmSize::Large, nops(600)),
        (WasmSize::Micro, FIB.to_owned()),
    ] {
        let (preload, initial, trace) = run_of(&wat);
        let app = size.application().unwrap();
        let program = app.program(&preload).unwrap();
        let mut borrowed = live::Run::new(app.clone(), &program, initial);
        let mut owned = live::Run::new(app, &program, initial);
        let mut reference = size.segments(&trace).unwrap();
        let mut segments = size
            .segments_into(&trace, &mut batch, &mut witness)
            .unwrap();
        for segment in segments.by_ref() {
            let inputs = segment.unwrap();
            let expected = reference.next().unwrap().unwrap();
            assert_eq!(inputs, expected);
            let address = inputs.last().unwrap().z.as_ptr();
            let mut invalid = inputs.clone();
            invalid.last_mut().unwrap().next.pc ^= 1;
            let prior = witness.clone();
            assert!(matches!(
                owned.steps_with(invalid, &mut witness, |app, state, input, memory| app
                    .step(state, &input, memory)),
                Err(live::RunError::Application(_))
            ));
            assert_eq!(owned.timestamp(), borrowed.timestamp());
            assert_eq!(owned.state(), borrowed.state());
            assert_eq!(witness, prior);
            let actual = owned
                .steps_with(inputs, &mut witness, |app, state, input, memory| {
                    let step = app
                        .r1cs()
                        .step_owned(&state_words(*state), input.z, memory)?;
                    if step.next != state_words(input.next) {
                        return Err(WasmStepError::Next);
                    }
                    Ok(Transition {
                        next: input.next,
                        ports: step.ports,
                        aux: step.aux,
                    })
                })
                .unwrap();
            assert_eq!(actual, borrowed.steps(&expected).unwrap());
            assert_eq!(address, witness.as_ptr());
            assert_eq!(owned.timestamp(), borrowed.timestamp());
            assert_eq!(owned.state(), borrowed.state());
        }
        assert!(reference.next().is_none());
        drop(segments);
        assert!(batch.is_empty());
        let address = witness.as_ptr();
        assert!(matches!(
            size.segments_into(&[], &mut batch, &mut witness),
            Err(WasmApplicationError::EmptyTrace)
        ));
        assert_eq!(witness.as_ptr(), address);
    }
}
