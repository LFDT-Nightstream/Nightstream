//! SPEC.md Algorithm 8 and section 9, for the native run. The old repository's
//! terminal checks, memory circuit and proofs are not ported (see `nebula`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/tests/nebula/memory.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use pgl_arith::E as K;

use super::carry::{Carry, Products};
use super::segment::state_digest;
use super::transcript::state_words;
use super::{
    check_port_count, Application, Machine, MachineError, MachineState, Memory, Package, Program, ProgramError, Row,
    Run, SegmentError, Step, Transition, View,
};
use crate::FieldOps;
use crate::F;

fn input_state(words: &[F]) -> [F; 4] {
    let app_in = words.len() - 5;
    state_words(&words[app_in..app_in + 2], &words[0..39])
}

fn initial_state<A: Application>(run: &Run<A>, initial: &A::State) -> super::Digest {
    run.context.state(initial, &run.context.start_carry())
}

fn program_run() -> Run<Machine> {
    Run::new(Machine, &Package::V1.program(), MachineState::default())
}

fn other_program() -> Program {
    Program::new(Package::V1.geometry(), vec![31, 6, 5, 0], vec![0, 0, 0, 9]).unwrap()
}

const SEGMENTS: [[Step; 2]; 4] = [
    [Step::Execute, Step::Execute],
    [Step::Execute, Step::Execute],
    [Step::Idle, Step::Idle],
    [Step::Idle, Step::Idle],
];

#[test]
fn native_run_closes_every_segment() {
    let mut run = program_run();
    assert_eq!(run.context.witness_word_count(), 664);
    let mut previous = initial_state(&run, &MachineState::default());
    for steps in SEGMENTS {
        let invocations = run.segment(&steps).expect("segment runs");
        assert_eq!(invocations.len(), 2);
        for invocation in invocations {
            assert_eq!(invocation.words.len(), 664);
            assert_eq!(input_state(&invocation.words), previous, "state link");
            previous = invocation.output;
        }
        assert_eq!(run.carry.idx, 2, "every segment closes");
    }
    assert_eq!(run.steps, 8);
    assert_eq!(run.carry.seg_idx, 4);
    assert_eq!(run.state(), &MachineState { pc: 3, acc: 5 });
    assert_eq!(run.timestamp(), 6, "loadi 1, store 2, load 2, halt 1 accesses");
    assert_eq!(run.context.state(run.state(), &run.carry), previous);
}

#[test]
fn program_rejects_images_outside_the_geometry() {
    let (rom, ram) = (vec![0; 4], vec![0; 4]);
    let (v1, n1) = (Package::V1.geometry(), Package::N1.geometry());
    assert!(Program::new(v1, rom.clone(), ram.clone()).is_ok());
    assert_eq!(Program::new(v1, vec![0; 3], ram.clone()), Err(ProgramError::Size));
    assert_eq!(Program::new(v1, rom.clone(), vec![0; 8]), Err(ProgramError::Size));
    assert_eq!(Program::new(n1, rom.clone(), ram.clone()), Err(ProgramError::Size));
    let mut widest = rom;
    widest[0] = u32::MAX;
    assert!(Program::new(v1, widest, ram).is_ok());
}

#[test]
fn programs_of_one_package_have_their_own_initial_state() {
    let programs = [Package::V1.program(), other_program()];
    let runs = programs.each_ref().map(|program| {
        let mut run = Run::new(Machine, program, MachineState::default());
        for steps in SEGMENTS {
            run.segment(&steps).expect("segment runs");
        }
        run
    });
    assert_eq!(runs[0].state().acc, 5);
    assert_eq!(runs[1].state().acc, 7, "the second program loads 7");
    assert_ne!(programs[0].d_init(), programs[1].d_init());
    assert_ne!(
        initial_state(&runs[0], &MachineState::default()),
        initial_state(&runs[1], &MachineState::default())
    );
}

/// SPEC.md section 7.4; Lean `FirstPlan.otherPlan`.
#[test]
fn d_init_matches_lean() {
    let other = Program::new(
        Package::V1.geometry(),
        vec![4294967295, 2147483649, 305419896, 1],
        vec![2, 3735928559, 2147483647, 3405691582],
    )
    .unwrap();
    for (program, fixture) in [
        (
            Package::V1.program(),
            include_str!("../fixtures/nebula-memory-v1-start.json"),
        ),
        (
            Package::N1.program(),
            include_str!("../fixtures/nebula-memory-n1-start.json"),
        ),
        (other, include_str!("../fixtures/nebula-memory-v1-other-start.json")),
    ] {
        let lean: serde_json::Value = serde_json::from_str(fixture).unwrap();
        let lean: Vec<u64> = serde_json::from_value(lean["d_init"].clone()).unwrap();
        assert_eq!(
            program
                .d_init()
                .map(|word| word.as_canonical_u64())
                .to_vec(),
            lean
        );
    }
}

#[derive(serde::Deserialize)]
struct TerminalFixture {
    cases: Vec<TerminalCase>,
}

#[derive(serde::Deserialize)]
struct TerminalCase {
    name: String,
    statement: FixtureStatement,
    carry: Vec<u64>,
    canonical: bool,
    checks: TerminalChecks,
    final_state: Vec<u64>,
}

#[derive(serde::Deserialize)]
struct FixtureStatement {
    #[serde(rename = "final")]
    final_: [u64; 2],
}

/// Lean `TerminalChecks`.
#[derive(serde::Deserialize)]
struct TerminalChecks {
    closed: bool,
    segments_range: bool,
    step_count: bool,
    seg_idx: bool,
    ts: bool,
    root: bool,
}

/// SPEC.md section 7.5; Lean `decodeCarry`.
fn decode_carry(words: &[u64]) -> Carry {
    let f = |i: usize| F::from_u64(words[i]);
    let k = |i: usize| K { re: f(i), im: f(i + 1) };
    let digest = |i: usize| [f(i), f(i + 1), f(i + 2), f(i + 3)];
    Carry {
        seg_idx: words[0],
        idx: words[1],
        ts: words[2],
        eta: (k(3), k(5)),
        products: Products {
            read: k(7),
            write: k(9),
            initial: k(11),
            final_: k(13),
        },
        proposed: (digest(15), digest(19)),
        seen: [digest(23), digest(27), digest(31)],
        mem_root: digest(35),
    }
}

fn canonical_words(words: &[F]) -> Vec<u64> {
    words.iter().map(|word| word.as_canonical_u64()).collect()
}

/// SPEC.md section 7.5 and Algorithm 8: the carry words and the final state
/// digest of each accepted Lean terminal case.
#[test]
fn carry_words_and_state_digests_match_lean() {
    for (package, fixture) in [
        (Package::V1, include_str!("../fixtures/nebula-memory-v1-terminal.json")),
        (Package::N1, include_str!("../fixtures/nebula-memory-n1-terminal.json")),
    ] {
        let fixture: TerminalFixture = serde_json::from_str(fixture).unwrap();
        let mut accepted = 0;
        for case in fixture.cases {
            let carry = decode_carry(&case.carry);
            assert_eq!(
                canonical_words(&carry.words()),
                case.carry,
                "{package:?} {}: carry words",
                case.name
            );
            let checks = &case.checks;
            if case.canonical
                && checks.closed
                && checks.segments_range
                && checks.step_count
                && checks.seg_idx
                && checks.ts
                && checks.root
            {
                let state = &case.statement.final_;
                assert_eq!(
                    canonical_words(&state_digest(state, &carry)),
                    case.final_state,
                    "{package:?} {}",
                    case.name
                );
                accepted += 1;
            }
        }
        assert_eq!(accepted, 2, "{package:?}");
    }
}

/// SPEC.md section 7.1.
#[test]
fn the_memory_gate_charges_every_segment_exactly() {
    use super::Geometry;

    let q = u128::from(F::ORDER_U64);
    let edge = Geometry::new(17, 12, 4341, 1, 4).expect("a secure geometry at the boundary");
    assert_eq!(edge.max_tuples(), 139_509);
    let mut geometries = vec![edge, Package::V1.geometry(), Package::N1.geometry()];
    for s_max in [1, 2, 3, 7, 64, 1000, 65_536] {
        geometries.extend(Geometry::new(10, 8, 2, 1, s_max));
        geometries.extend(Geometry::new(14, 10, 40, 8, s_max));
    }
    assert!(geometries.len() > 10);
    for geometry in &geometries {
        let charge = 2 * geometry.max_tuples() as u128 * geometry.s_max as u128;
        let bits = geometry.segments_security_bits();
        assert!(
            charge
                .checked_mul(1 << bits)
                .is_some_and(|error| error <= q * q),
            "{geometry:?}"
        );
        assert!(
            charge
                .checked_mul(1 << (bits + 1))
                .is_none_or(|error| error > q * q),
            "{geometry:?}"
        );
    }

    assert_eq!(edge.segments_security_bits(), 107);
}

fn n1_run() -> Run<Machine> {
    Run::new(Machine, &Package::N1.program(), MachineState::default())
}

#[test]
fn n1_native_run_reaches_every_counter_maximum() {
    let mut run = n1_run();
    let geometry = run.context.geometry();
    for _ in 0..geometry.s_max {
        assert_eq!(run.segment(&[Step::Execute]).unwrap().len(), 1);
        assert_eq!(run.carry.idx, 1, "every invocation closes its segment");
    }
    assert_eq!(run.carry.seg_idx, geometry.s_max as u64);
    assert_eq!(run.timestamp(), (geometry.s_max * geometry.n * geometry.b_ops) as u64);
    assert_eq!(run.state(), &MachineState { pc: 4, acc: 7 });
}

#[derive(Clone, Copy, Debug)]
enum Changed {
    Read,
    Ports,
}

impl Application for Changed {
    type Input = Step;
    type State = MachineState;
    type Error = MachineError;

    fn width(&self) -> usize {
        Machine.width()
    }

    fn aux(&self) -> usize {
        Machine.aux()
    }

    fn port_count(&self) -> usize {
        Machine.port_count()
    }

    fn words(&self, state: &MachineState) -> Vec<u64> {
        Machine.words(state)
    }

    fn rows(&self, view: &View) -> Result<Vec<Row>, crate::Error> {
        Machine.rows(view)
    }

    fn step(
        &self,
        state: &MachineState,
        input: &Step,
        memory: &Memory,
    ) -> Result<Transition<MachineState>, MachineError> {
        let mut transition = Machine.step(state, input, memory)?;
        match self {
            Changed::Read => {
                let fetch = transition.ports[0]
                    .as_mut()
                    .expect("an executed step fetches");
                fetch.vr += 1;
                fetch.vw += 1;
            }
            Changed::Ports => transition.ports.truncate(1),
        }
        Ok(transition)
    }
}

/// Lean `Executes`.
#[test]
fn runner_rejects_a_misread_port_and_a_short_port_list() {
    for (app, expected) in [(Changed::Read, "Access"), (Changed::Ports, "Shape")] {
        let mut run = Run::new(app, &Package::V1.program(), MachineState::default());
        let error = run.segment(&[Step::Execute, Step::Execute]).unwrap_err();
        let name = match error {
            SegmentError::Access => "Access",
            SegmentError::Shape => "Shape",
            _ => "other",
        };
        assert_eq!(name, expected, "{app:?}: {error}");
    }
}

/// Lean `Geometry.Valid`.
#[test]
fn invalid_geometries_make_no_program() {
    let valid = Package::V1.geometry();
    assert!(valid.is_valid() && Package::N1.geometry().is_valid());
    type Change = fn(&mut crate::nebula::Geometry);
    let cases: [(&str, Change); 5] = [
        ("r = 64", |g| g.r = 64),
        ("timestamps", |g| g.w_ts = 4),
        ("exact cover", |g| g.b_scan = 3),
        ("zero ports", |g| g.b_ops = 0),
        ("μ = 64", |g| g.mu = 64),
    ];
    for (name, change) in cases {
        let mut geometry = valid;
        change(&mut geometry);
        assert!(!geometry.is_valid(), "{name}");
        assert_eq!(
            Program::new(geometry, vec![0; 4], vec![0; 4]),
            Err(ProgramError::Geometry),
            "{name}"
        );
    }
}

/// SPEC.md section 7.1, rule 6; Lean `Geometry.Secure`.
#[test]
fn a_geometry_past_the_tuple_bound_is_not_secure() {
    let insecure = crate::nebula::Geometry {
        r: 16,
        mu: 16,
        w_ts: 18,
        b_ops: 1,
        b_scan: 1,
        n: 1 << 17,
        s_max: 1,
    };
    assert!(insecure.is_valid());
    assert!(insecure.max_tuples() > 139_509);
    assert!(!insecure.is_secure());
}

/// Lean `Machine.portApp` and `PortApp.portsLength`.
#[test]
fn machine_does_not_fit_a_third_port() {
    let mut geometry = Package::V1.geometry();
    geometry.b_ops = 3;
    assert!(geometry.is_valid() && geometry.max_tuples() <= 139_509);
    assert!(matches!(
        check_port_count(&geometry, &Machine),
        Err(crate::Error::Circuit(
            "the application's port count is not the geometry's b_ops"
        ))
    ));
}
