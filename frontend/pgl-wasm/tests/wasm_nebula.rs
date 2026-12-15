//! Enzo's WASM relation, `SPEC.md` section 7.6.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_nebula.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

mod common;

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::rc::Rc;

use pgl_application::nebula::{
    Application, CatalogRowError, Expr, Geometry, Memory, Program, R1csStepError, Region, Row, Run, RunError,
    Transition, View,
};
use pgl_application::{FieldOps, F};
use pgl_application::{MemoryPortActivation, MemoryPortKind};
use pgl_wasm::host_event_bindings::HostEventBindings;
use pgl_wasm::memory_semantics::preload_host_event_tables;
use pgl_wasm::nebula::{
    is_active, plan_ordered_slots, state_words, step_inputs, WasmApplication, WasmApplicationError, WasmLimits,
    WasmStep, WasmStepError,
};
use pgl_wasm::{
    build_wasm_relation_layout, preload_from_program_artifacts, top_level_initial_state, WasmMemoryId,
    WasmMemoryPreload, WasmStepState,
};

const LINEAR_MEMORY: &str = r#"(module
     (memory 1)
     (func (export "main") (result i32)
       i32.const 0
       i32.const 42
       i32.store
       i32.const 0
       i32.load))"#;

const STORE_LOAD: &str = r#"(module
     (memory 1)
     (func (export "main") (result i32)
       nop
       i32.const 0
       i32.const 0
       i32.const 42
       i32.store
       i32.load))"#;

const NOPS: &str = r#"(module
     (func (export "main") (result i32)
       nop nop nop nop nop
       i32.const 7))"#;

const CALL: &str = r#"(module
    (func $add_one (param i32) (result i32)
        local.get 0
        i32.const 1
        i32.add)
    (func (export "main") (result i32)
        i32.const 5
        call $add_one))"#;

const N: usize = 8;

fn per_step(rows: usize) -> NonZeroUsize {
    NonZeroUsize::new(rows).expect("at least one row per step")
}

struct Traced {
    rows: Vec<Vec<F>>,
    states: Vec<WasmStepState>,
    inputs: Vec<WasmStep>,
    real: usize,
    preload: WasmMemoryPreload,
    initial: WasmStepState,
    last: WasmStepState,
}

fn traced(wat: &str, steps: usize, per_step: NonZeroUsize) -> Traced {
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
    let rows = step_inputs(&checked.trace, steps * per_step.get(), NonZeroUsize::MIN).expect("the trace fits");
    Traced {
        states: rows.iter().map(|row| row.next).collect(),
        rows: rows.into_iter().map(|row| row.z).collect(),
        inputs: step_inputs(&checked.trace, steps, per_step).expect("the trace fits one segment"),
        real: checked.trace.len(),
        preload,
        initial: top_level_initial_state(tables, entry_pc).unwrap(),
        last: checked.trace.last().expect("a trace row").state_after,
    }
}

fn bits(value: u64) -> usize {
    (u64::BITS - value.leading_zeros()) as usize
}

/// `SPEC.md` section 7.1, rule 1.
fn smallest_geometry(log2: [usize; 2], b_ops: usize, n: usize, s_max: usize) -> Geometry {
    let low = n.trailing_zeros() as usize;
    let r = log2[0].max(low);
    let mu = log2[1].max(r);
    Geometry::new(r, mu, b_ops, n, s_max).expect("a valid, secure test geometry")
}

struct Setup {
    programs: Vec<Traced>,
    activations: Vec<MemoryPortActivation>,
    regions: Vec<(WasmMemoryId, Region)>,
    log2: [usize; 2],
    n: usize,
    per_step: NonZeroUsize,
}

fn setup(per_step: NonZeroUsize) -> Setup {
    let n = N / per_step.get();
    Setup::of(
        vec![traced(LINEAR_MEMORY, n, per_step), traced(CALL, n, per_step)],
        n,
        per_step,
    )
}

fn setup_of(wat: &str, per_step: NonZeroUsize, pad: bool) -> Setup {
    let rows = common::checked_main(wat).trace.len() + usize::from(pad);
    let n = rows.div_ceil(per_step.get()).next_power_of_two();
    Setup::of(vec![traced(wat, n, per_step)], n, per_step)
}

impl Setup {
    fn of(programs: Vec<Traced>, n: usize, per_step: NonZeroUsize) -> Setup {
        let catalog = &build_wasm_relation_layout().auxiliary.memory;
        let (regions, used) = WasmLimits::of(
            &programs
                .iter()
                .map(|traced| &traced.preload)
                .collect::<Vec<_>>(),
            &programs
                .iter()
                .flat_map(|traced| traced.rows.clone())
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .regions()
        .unwrap();
        Setup {
            activations: catalog
                .entries()
                .iter()
                .flat_map(|memory| memory.ports.iter().map(|port| port.activation))
                .collect(),
            regions,
            log2: used.map(|cells| bits(cells - 1)),
            programs,
            n,
            per_step,
        }
    }

    fn app(&self, slots: &[Vec<usize>]) -> (WasmApplication, Geometry) {
        let geometry = smallest_geometry(self.log2, slots.len(), self.n, 1);
        let app =
            WasmApplication::with_slots(&geometry, self.regions.clone(), self.per_step, slots).expect("an application");
        (app, geometry)
    }

    fn complete(&self) -> (WasmApplication, Geometry) {
        self.app(&plan_ordered_slots(self.per_step).unwrap())
    }

    fn run(&self, app: &WasmApplication, traced: &Traced) -> (Program, Run<WasmApplication>) {
        let program = app
            .program(&traced.preload)
            .expect("the regions hold the preload");
        let run = Run::new(app.clone(), &program, traced.initial);
        (program, run)
    }

    fn position(&self, app: &WasmApplication, row: usize, column: usize) -> (usize, usize) {
        let per_step = self.per_step.get();
        (row / per_step, app.witness_column(row % per_step, column).unwrap())
    }
}

#[derive(Clone)]
struct Kept {
    app: WasmApplication,
    rows: Rc<RefCell<Vec<Row>>>,
}

impl Application for Kept {
    type Input = WasmStep;
    type State = WasmStepState;
    type Error = WasmStepError;

    fn width(&self) -> usize {
        self.app.width()
    }

    fn aux(&self) -> usize {
        self.app.aux()
    }

    fn port_count(&self) -> usize {
        self.app.port_count()
    }

    fn words(&self, state: &WasmStepState) -> Vec<u64> {
        Application::words(&self.app, state)
    }

    fn rows(&self, view: &View) -> Result<Vec<Row>, pgl_application::Error> {
        let rows = self.app.rows(view)?;
        self.rows.replace(rows.clone());
        Ok(rows)
    }

    fn step(
        &self,
        state: &WasmStepState,
        input: &WasmStep,
        memory: &Memory,
    ) -> Result<Transition<WasmStepState>, WasmStepError> {
        self.app.step(state, input, memory)
    }
}

fn application_rows(app: &WasmApplication, geometry: &Geometry) -> Vec<Row> {
    let kept = Kept {
        app: app.clone(),
        rows: Rc::default(),
    };
    pgl_application::nebula::live::circuit(geometry, &kept, app.r1cs(), &WasmApplication::columns())
        .expect("the application rows of the geometry");
    kept.rows.take()
}

/// Lean `Circuit.Expr.eval`.
fn eval(expr: &Expr, words: &[F]) -> F {
    match expr {
        Expr::Var(variable) => words[variable.index()],
        Expr::Const(value) => *value,
        Expr::Add(left, right) => eval(left, words) + eval(right, words),
        Expr::Mul(left, right) => eval(left, words) * eval(right, words),
    }
}

fn failing(rows: &[Row], words: &[F]) -> Vec<usize> {
    rows.iter()
        .enumerate()
        .filter(|(_, row)| eval(&row.expr(), words) != F::ZERO)
        .map(|(position, _)| position)
        .collect()
}

#[test]
fn honest_padded_traces_run_through_nebula() {
    for rows in [1, 2, 4] {
        let setup = setup(per_step(rows));
        let (app, geometry) = setup.complete();
        let relation = application_rows(&app, &geometry);
        eprintln!("{rows} rows per step: geometry {geometry:?}");
        for traced in &setup.programs {
            let (_, mut run) = setup.run(&app, traced);
            let invocations = run.steps(&traced.inputs).expect("the honest trace runs");
            for (step, invocation) in invocations.iter().enumerate() {
                assert_eq!(
                    failing(&relation, &invocation.values),
                    Vec::<usize>::new(),
                    "step {step} holds"
                );
            }
            assert_eq!(
                *run.state(),
                traced.last,
                "padding keeps the state of the last trace row"
            );
            for z in &traced.rows[traced.real..] {
                assert!(
                    setup
                        .activations
                        .iter()
                        .all(|activation| !is_active(z, *activation).unwrap()),
                    "a padding row activates no port"
                );
            }
            let events = traced
                .rows
                .iter()
                .map(|z| {
                    setup
                        .activations
                        .iter()
                        .filter(|activation| is_active(z, **activation).unwrap())
                        .count() as u64
                })
                .sum::<u64>();
            assert_eq!(run.timestamp(), events, "one access per active catalog port");
            eprintln!(
                "rows={} events={events} witness words per step={}",
                traced.real,
                invocations[0].values.len()
            );
        }
        if rows == 4 {
            assert_ne!(
                setup.programs[0].real % 4,
                0,
                "the last linear-memory step has padding rows"
            );
        }
    }
}

#[test]
fn a_load_reads_a_store_of_an_earlier_row_of_its_step() {
    for rows in [2, 4] {
        let setup = setup_of(STORE_LOAD, per_step(rows), false);
        let (app, geometry) = setup.complete();
        let relation = application_rows(&app, &geometry);
        let traced = &setup.programs[0];
        let (store, _) = access(traced, true);
        let (load, column) = access(traced, false);
        assert!(store < load, "the store comes first");
        let (step, position) = setup.position(&app, load, column);
        assert_eq!(
            setup.position(&app, store, 0).0,
            step,
            "the store and the load share a step"
        );

        let (_, mut run) = setup.run(&app, traced);
        let invocations = run.steps(&traced.inputs).expect("the honest trace runs");
        for invocation in &invocations {
            assert_eq!(failing(&relation, &invocation.values), Vec::<usize>::new());
        }

        let mut words = invocations[step].values.clone();
        let start = words.len() - app.aux();
        words[start + position] += F::ONE;
        assert!(!failing(&relation, &words).is_empty(), "a row fails");

        let mut inputs = traced.inputs.clone();
        inputs[step].z[position] += F::ONE;
        let (_, mut run) = setup.run(&app, traced);
        assert!(matches!(run.steps(&inputs), Err(RunError::Access)));
    }
}

#[test]
fn a_step_of_rows_that_are_not_neighbors_fails_only_its_link_rows() {
    let setup = setup_of(NOPS, per_step(2), true);
    let (app, geometry) = setup.complete();
    let relation = application_rows(&app, &geometry);
    let traced = &setup.programs[0];
    assert!(traced.real < traced.rows.len(), "the last row is a padding row");
    let mut trace = common::checked_main(NOPS).trace;
    trace.remove(1);
    let inputs = step_inputs(&trace, setup.n, per_step(2)).unwrap();
    assert_eq!(inputs[0].next, traced.states[2]);

    let (_, mut run) = setup.run(&app, traced);
    let invocations = run.steps(&inputs).expect("the runner accepts the steps");
    let link_count = build_wasm_relation_layout()
        .auxiliary
        .continuity
        .links()
        .count();
    let links = app.relation_rows() - link_count..app.relation_rows();
    let failed = failing(&relation, &invocations[0].values);
    assert!(!failed.is_empty(), "the skipped row breaks a link");
    assert!(
        failed.iter().all(|row| links.contains(row)),
        "only link rows fail: {failed:?}"
    );
    for invocation in &invocations[1..] {
        assert_eq!(failing(&relation, &invocation.values), Vec::<usize>::new());
    }
}

#[test]
fn reversed_slot_plan_rejects_a_dependent_pair_on_an_honest_row() {
    let setup = setup(NonZeroUsize::MIN);
    let mut slots = plan_ordered_slots(NonZeroUsize::MIN).unwrap();
    slots.reverse();
    let (app, _) = setup.app(&slots);
    let call = &setup.programs[1];
    let (_, mut run) = setup.run(&app, call);
    let Err(RunError::Application(error)) = run.steps(&call.inputs) else {
        panic!("the honest call trace fails");
    };
    assert!(matches!(
        error.downcast_ref::<WasmStepError>(),
        Some(WasmStepError::Step(R1csStepError::Row(CatalogRowError::Plan)))
    ));
}

#[test]
fn a_step_input_of_another_row_count_is_rejected() {
    for (app_rows, input_rows) in [(2, 1), (1, 2)] {
        let setup = setup(per_step(app_rows));
        let (app, _) = setup.complete();
        let linear = &setup.programs[0];
        let checked = common::checked_main(LINEAR_MEMORY);
        let mut inputs = step_inputs(&checked.trace, N, per_step(input_rows)).unwrap();
        inputs.truncate(setup.n);
        let (_, mut run) = setup.run(&app, linear);
        let Err(RunError::Application(error)) = run.steps(&inputs) else {
            panic!("a step input of {input_rows} rows fails an application of {app_rows} rows");
        };
        assert!(matches!(
            error.downcast_ref::<WasmStepError>(),
            Some(WasmStepError::Step(R1csStepError::Width { .. }))
        ));
    }
}

#[test]
fn runner_rejects_a_load_of_another_value() {
    let setup = setup(NonZeroUsize::MIN);
    let (app, _) = setup.complete();
    let traced = &setup.programs[0];
    let (row, column) = access(traced, false);
    let mut inputs = traced.inputs.clone();
    inputs[row].z[column] += F::ONE;
    let (_, mut run) = setup.run(&app, traced);
    assert!(matches!(run.steps(&inputs), Err(RunError::Access)));
}

#[test]
fn step_inputs_reject_a_trace_longer_than_the_run() {
    let checked = common::checked_main(LINEAR_MEMORY);
    let rows = checked.trace.len();
    for (steps, per_step) in [
        (rows - 1, per_step(1)),
        (rows.div_ceil(2) - 1, per_step(2)),
        (usize::MAX, per_step(2)),
    ] {
        assert!(matches!(
            step_inputs(&checked.trace, steps, per_step),
            Err(WasmApplicationError::Steps { .. })
        ));
    }
    assert_eq!(
        step_inputs(&checked.trace, rows, NonZeroUsize::MIN)
            .unwrap()
            .len(),
        rows
    );
    let inputs = step_inputs(&checked.trace, rows.div_ceil(2), per_step(2)).unwrap();
    let one_row = step_inputs(&checked.trace, 2 * rows.div_ceil(2), NonZeroUsize::MIN).unwrap();
    let (app, _) = setup_of(LINEAR_MEMORY, per_step(2), false).complete();
    for (input, pair) in inputs.iter().zip(one_row.chunks(2)) {
        assert_eq!(input.next, pair[1].next);
        app.check(&input.z).unwrap();
        for (row, original) in pair.iter().enumerate() {
            for column in 0..pgl_wasm::layout::NAMED_COLUMN_COUNT {
                assert_eq!(input.z[app.witness_column(row, column).unwrap()], original.z[column]);
            }
        }
    }
}

#[test]
fn every_state_field_changes_the_state_words() {
    use pgl_wasm::{WasmCountdownState, WasmEventAbsorbState, WasmFrameMoveState, WasmHostEventState, WasmOutputState};
    let checked = common::checked_main(LINEAR_MEMORY);
    let base = checked.trace[0].state_after;
    let WasmStepState {
        pc: _,
        sp: _,
        stack_frame_base: _,
        output: WasmOutputState {
            enabled: _,
            value_lo: _,
            value_hi: _,
        },
        call_stack_depth: _,
        memory_pages: _,
        max_memory_pages: _,
        locals_fbp: _,
        activation_finished: _,
        trapped: _,
        frame_move:
            WasmFrameMoveState {
                active: _,
                remaining: _,
                distance: _,
            },
        local_zero: WasmCountdownState {
            active: _,
            remaining: _,
        },
        host_callee_fref: _,
        comm_chain: _,
        event_absorb:
            WasmEventAbsorbState {
                outer_prefix: _,
                outer_chain: _,
                object_active: _,
                evbuf: _,
            },
        host_events:
            WasmHostEventState {
                turn_export_fref: _,
                host_frame_depth: _,
                awaiting_host: _,
                suspend_pending: _,
                events_remaining: _,
                event_index: _,
                args_base: _,
                slot_cursor: _,
            },
    } = base;
    let next = |pages: Option<u32>| Some(pages.unwrap_or(0) + 1);
    #[allow(clippy::type_complexity)]
    let mut changes: Vec<(String, Box<dyn Fn(&mut WasmStepState)>)> = vec![
        ("pc".into(), Box::new(|s| s.pc += 1)),
        ("sp".into(), Box::new(|s| s.sp += 1)),
        ("stack_frame_base".into(), Box::new(|s| s.stack_frame_base += 1)),
        ("output.enabled".into(), Box::new(|s| s.output.enabled ^= true)),
        ("output.value_lo".into(), Box::new(|s| s.output.value_lo += 1)),
        ("output.value_hi".into(), Box::new(|s| s.output.value_hi += 1)),
        ("call_stack_depth".into(), Box::new(|s| s.call_stack_depth += 1)),
        (
            "memory_pages".into(),
            Box::new(move |s| s.memory_pages = next(s.memory_pages)),
        ),
        (
            "max_memory_pages".into(),
            Box::new(move |s| s.max_memory_pages = next(s.max_memory_pages)),
        ),
        ("locals_fbp".into(), Box::new(|s| s.locals_fbp += 1)),
        (
            "activation_finished".into(),
            Box::new(|s| s.activation_finished ^= true),
        ),
        ("trapped".into(), Box::new(|s| s.trapped ^= true)),
        ("frame_move.active".into(), Box::new(|s| s.frame_move.active ^= true)),
        ("frame_move.remaining".into(), Box::new(|s| s.frame_move.remaining += 1)),
        ("frame_move.distance".into(), Box::new(|s| s.frame_move.distance += 1)),
        ("local_zero.active".into(), Box::new(|s| s.local_zero.active ^= true)),
        ("local_zero.remaining".into(), Box::new(|s| s.local_zero.remaining += 1)),
        ("host_callee_fref".into(), Box::new(|s| s.host_callee_fref += 1)),
        (
            "event_absorb.object_active".into(),
            Box::new(|s| s.event_absorb.object_active ^= true),
        ),
        (
            "host_events.turn_export_fref".into(),
            Box::new(|s| s.host_events.turn_export_fref += 1),
        ),
        (
            "host_events.host_frame_depth".into(),
            Box::new(|s| s.host_events.host_frame_depth += 1),
        ),
        (
            "host_events.awaiting_host".into(),
            Box::new(|s| s.host_events.awaiting_host ^= true),
        ),
        (
            "host_events.suspend_pending".into(),
            Box::new(|s| s.host_events.suspend_pending ^= true),
        ),
        (
            "host_events.events_remaining".into(),
            Box::new(|s| s.host_events.events_remaining += 1),
        ),
        (
            "host_events.event_index".into(),
            Box::new(|s| s.host_events.event_index += 1),
        ),
        (
            "host_events.args_base".into(),
            Box::new(|s| s.host_events.args_base += 1),
        ),
        (
            "host_events.slot_cursor".into(),
            Box::new(|s| s.host_events.slot_cursor += 1),
        ),
    ];
    for lane in 0..4 {
        changes.push((
            format!("comm_chain[{lane}]"),
            Box::new(move |s| s.comm_chain[lane] += 1),
        ));
        changes.push((
            format!("event_absorb.outer_prefix[{lane}]"),
            Box::new(move |s| s.event_absorb.outer_prefix[lane] += 1),
        ));
        changes.push((
            format!("event_absorb.outer_chain[{lane}]"),
            Box::new(move |s| s.event_absorb.outer_chain[lane] += 1),
        ));
    }
    for lane in 0..8 {
        changes.push((
            format!("event_absorb.evbuf[{lane}]"),
            Box::new(move |s| s.event_absorb.evbuf[lane] += 1),
        ));
    }
    let words = state_words(base);
    for (name, change) in &changes {
        let mut changed = base;
        change(&mut changed);
        assert_ne!(state_words(changed), words, "{name} has no words");
    }
    assert_eq!(changes.len(), 27 + 3 * 4 + 8, "one change for each field and lane");
}

#[test]
fn absent_memory_and_zero_page_memory_have_different_state_words() {
    let checked = common::checked_main(NOPS);
    let absent = checked.trace.last().unwrap().state_after;
    assert_eq!((absent.memory_pages, absent.max_memory_pages), (None, None));
    let present = WasmStepState {
        memory_pages: Some(0),
        max_memory_pages: Some(0),
        ..absent
    };
    assert_ne!(absent, present);
    assert_ne!(state_words(absent), state_words(present));
}

/// `SPEC.md` Algorithm 8.
#[test]
fn a_state_field_of_q_or_more_has_no_canonical_word() {
    let q = F::ORDER_U64;
    let setup = setup(NonZeroUsize::MIN);
    let traced = &setup.programs[0];
    let base = traced.last;
    #[allow(clippy::type_complexity)]
    let raises: [(&str, fn(&mut WasmStepState, u64)); 5] = [
        ("pc", |state, q| state.pc += q),
        ("sp", |state, q| state.sp += q),
        ("call_stack_depth", |state, q| state.call_stack_depth += q),
        ("host_frame_depth", |state, q| state.host_events.host_frame_depth += q),
        ("comm_chain[0]", |state, q| {
            state.comm_chain[0] = state.comm_chain[0].checked_add(q).unwrap()
        }),
    ];
    for (name, raise) in raises {
        let mut raised = base;
        raise(&mut raised, q);
        let words = state_words(raised);
        assert_ne!(words, state_words(base), "{name}");
        assert!(words.iter().any(|word| *word >= q), "{name} keeps a word of q or more");
    }

    let (app, _) = setup.complete();
    let (_, mut run) = setup.run(&app, traced);
    let mut inputs = traced.inputs.clone();
    inputs.last_mut().unwrap().next.pc += q;
    let Err(RunError::Application(error)) = run.steps(&inputs) else {
        panic!("a next state raised by q has a step");
    };
    assert!(matches!(
        error.downcast_ref::<WasmStepError>(),
        Some(WasmStepError::Next)
    ));
}

fn two_segments() -> (Setup, WasmApplication, Geometry) {
    let setup = setup(NonZeroUsize::MIN);
    let slots = plan_ordered_slots(NonZeroUsize::MIN).unwrap();
    let geometry = smallest_geometry(setup.log2, slots.len(), N / 2, 2);
    let app = WasmApplication::with_slots(&geometry, setup.regions.clone(), NonZeroUsize::MIN, &slots)
        .expect("an application");
    (setup, app, geometry)
}

#[test]
fn a_trace_runs_in_two_segments() {
    let (setup, app, geometry) = two_segments();
    for traced in &setup.programs {
        let program = app.program(&traced.preload).unwrap();
        let mut run = Run::new(app.clone(), &program, traced.initial);
        let (first, second) = traced.inputs.split_at(geometry.n);
        run.steps(first).expect("the first segment runs");
        run.steps(second).expect("the second segment runs");
        assert_eq!(*run.state(), traced.last);
        assert!(matches!(run.steps(second), Err(RunError::StepCount)));
    }
}

fn access(traced: &Traced, write: bool) -> (usize, usize) {
    let catalog = &build_wasm_relation_layout().auxiliary.memory;
    let memory = catalog
        .entries()
        .iter()
        .find(|memory| memory.id == WasmMemoryId::LinearMemory)
        .unwrap();
    traced
        .rows
        .iter()
        .enumerate()
        .find_map(|(row, z)| {
            memory
                .ports
                .iter()
                .find(|port| {
                    matches!(port.kind, MemoryPortKind::Write { .. }) == write && is_active(z, port.activation).unwrap()
                })
                .map(|port| (row, port.value_column))
        })
        .expect("the trace has the access")
}

#[test]
fn stack_replacements_bind_prior_values_in_nebula() {
    let source = r#"(module (type $t (func (result i32)))
        (table 1 funcref) (elem (i32.const 0) $f)
        (func $f (result i32) i32.const 7)
        (memory 1 2)
        (func (export "main") (result i32) (local i64)
            i32.const 7 i32.clz drop
            i32.const 7 i32.const 3 i32.add drop
            i64.const 0x123456789abcdef0 i64.const 0xfedcba9876543210 i32.const 0 select drop
            i32.const 1 i64.load drop
            i32.const 1 memory.grow drop
            i32.const 0 table.get drop
            i64.const 0x123456789abcdef0 local.tee 0 drop local.get 0 drop
            i32.const 0 call_indirect (type $t)))"#;
    for rows in [1, 2] {
        let setup = setup_of(source, per_step(rows), true);
        let (app, geometry) = setup.complete();
        let relation = application_rows(&app, &geometry);
        let traced = &setup.programs[0];
        let (_, mut run) = setup.run(&app, traced);
        for invocation in run.steps(&traced.inputs).unwrap() {
            assert!(failing(&relation, &invocation.values).is_empty());
        }
        let replacements: Vec<_> = traced
            .rows
            .iter()
            .enumerate()
            .filter(|(_, z)| z[pgl_wasm::layout::COL_STACK_RMW] == F::ONE)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(replacements.len(), 8);
        for index in replacements {
            for prior in [
                pgl_wasm::layout::COL_STACK_READ_VALUE_LO[0],
                pgl_wasm::layout::COL_STACK_READ_VALUE_HI[0],
            ] {
                let mut inputs = traced.inputs.clone();
                let (step, column) = setup.position(&app, index, prior);
                assert_eq!(inputs[step].z[column], traced.rows[index][prior]);
                inputs[step].z[column] += F::ONE;
                let (_, mut run) = setup.run(&app, traced);
                assert!(run.steps(&inputs).is_err(), "RMW must check both prior limbs");
            }
        }
    }
}

#[test]
fn live_application_rows_and_port_bits_match_wasm_capture() {
    let setup = setup(per_step(1));
    let (app, geometry) = setup.complete();
    let traced = &setup.programs[0];
    let (program, _) = setup.run(&app, traced);
    let columns = WasmApplication::columns();
    let wrong_ports = Geometry::new(2, 2, 2, 2, 1).unwrap();
    assert_ne!(geometry.b_ops, wrong_ports.b_ops);
    assert!(pgl_application::nebula::live::circuit(&wrong_ports, &app, app.r1cs(), &columns).is_err());
    let shape = pgl_application::nebula::live::circuit(&geometry, &app, app.r1cs(), &columns).unwrap();
    let mut run = pgl_application::nebula::live::Run::new(app, &program, traced.initial);
    let steps = run.steps(&traced.inputs).unwrap();
    assert_eq!(steps.len(), traced.inputs.len());
    for pair in steps.windows(2) {
        assert_eq!(
            pair[0].values[shape.app_out.clone()],
            pair[1].values[shape.app_in.clone()]
        );
    }
    for step in &steps {
        assert_eq!(step.values.len(), shape.variables);
        assert_eq!(step.ops.len(), geometry.b_ops);
        for (slot, record) in step.values[shape.op_slots.clone()]
            .chunks_exact(shape.op_words)
            .zip(&step.ops)
        {
            for (field, &start) in shape.op_fields.iter().enumerate() {
                let end = shape
                    .op_fields
                    .get(field + 1)
                    .copied()
                    .unwrap_or(shape.op_words);
                let value = slot[start..end]
                    .iter()
                    .rev()
                    .fold(0, |acc, bit| (acc << 1) | bit.as_canonical_u64());
                assert_eq!(value, record[field]);
            }
        }
        let eval = |side: &pgl_application::application::Affine| {
            side.terms()
                .iter()
                .fold(side.constant_term(), |v, (i, c)| v + step.values[i.index()] * *c)
        };
        for (i, row) in shape.rows.iter().enumerate() {
            assert_eq!(eval(&row[0]) * eval(&row[1]), eval(&row[2]), "application row {i}");
        }
    }
}
