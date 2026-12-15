//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/tests/nebula/memory.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use super::{
    check_port_count, Application, Machine, MachineError, MachineState, Memory, Package, Program, ProgramError, Row,
    Run, RunError, Step, Transition, View,
};
use crate::FieldOps;
use crate::F;

fn program_run() -> Run<Machine> {
    Run::new(Machine, &Package::V1.program(), MachineState::default())
}

fn other_program() -> Program {
    Program::new(Package::V1.geometry(), vec![31, 6, 5, 0], vec![0, 0, 0, 9]).unwrap()
}

const INPUTS: [Step; 8] = [
    Step::Execute,
    Step::Execute,
    Step::Execute,
    Step::Execute,
    Step::Idle,
    Step::Idle,
    Step::Idle,
    Step::Idle,
];

#[test]
fn capture_is_independent_of_batch_boundaries() {
    let mut run = program_run();
    let steps = run.steps(&INPUTS).unwrap();
    assert_eq!(steps[0].ops[1], [1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(steps[1].ops[1], [0, 1, 1, 0, 0, 5, 0, 2]);
    assert_eq!(steps[2].ops[1], [0, 0, 1, 0, 5, 5, 3, 1]);
    assert_eq!(run.state(), &MachineState { pc: 3, acc: 5 });
    assert_eq!(run.timestamp(), 6);
    for split in 0..=INPUTS.len() {
        let mut batched = program_run();
        assert_eq!(batched.steps(&INPUTS[..split]).unwrap(), steps[..split]);
        assert_eq!(batched.steps(&INPUTS[split..]).unwrap(), steps[split..]);
        assert_eq!(batched.state(), run.state());
        assert_eq!(batched.timestamp(), run.timestamp());
        assert!(matches!(batched.steps(&[Step::Idle]), Err(RunError::StepCount)));
    }
}

#[test]
fn failed_batch_rolls_back_state_memory_and_timestamps() {
    let program = Program::new(Package::V1.geometry(), vec![23, 2, 1, 3], vec![0; 4]).unwrap();
    let mut run = Run::new(Machine, &program, MachineState::default());
    assert!(matches!(run.steps(&[Step::Execute; 5]), Err(RunError::Application(_))));
    assert_eq!(run.timestamp(), 0);
    assert_eq!(run.state(), &MachineState::default());
    assert_eq!(run.steps(&INPUTS).unwrap()[1].ops[1], [0, 1, 1, 0, 0, 5, 0, 2]);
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
        run.steps(&INPUTS).unwrap();
        run
    });
    assert_eq!(runs[0].state().acc, 5);
    assert_eq!(runs[1].state().acc, 7, "the second program loads 7");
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
    let geometry = Package::N1.geometry();
    for _ in 0..geometry.s_max {
        assert_eq!(run.steps(&[Step::Execute]).unwrap().len(), 1);
    }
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
        let error = run.steps(&[Step::Execute, Step::Execute]).unwrap_err();
        let name = match error {
            RunError::Access => "Access",
            RunError::Shape => "Shape",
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
