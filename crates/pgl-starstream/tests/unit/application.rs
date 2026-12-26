use std::num::NonZeroUsize;
use std::path::Path;

use pgl_application::nebula::{self, R1csApplication, RowRelation, Size, live::Step};
use pgl_application::{
    ColumnFamilySpec, ColumnRegistry, ColumnWidth, ConstraintTag, ContinuityCatalog,
    ContinuityGroup, ContinuityLink, MemoryActivationFacts, MemoryCatalog, MemoryKind,
    MemoryPortActivation, MemoryPortKind, MemoryPortSpec, MemoryPreload, MemorySpec, R1csBuilder,
    plan_ordered_memory_slots,
};
use protogalattice::{Cpu, ExecuteError, JointTransition};

use super::super::{
    JointBlock, RunClaim, RunProof, RunProver, RunVerifier, TransactionProof, TransactionProver,
    TransactionVerifier, operation,
};
use super::*;
use crate::TransactionReject;

const ONE: usize = 0;
const COUNT_BEFORE: usize = 1;
const SUM_BEFORE: usize = 2;
const COUNT_AFTER: usize = 3;
const SUM_AFTER: usize = 4;
const WORD: usize = 5;
const PRIOR: usize = 6;
const NAMES: [&str; 7] = [
    "ONE",
    "COUNT_BEFORE",
    "SUM_BEFORE",
    "COUNT_AFTER",
    "SUM_AFTER",
    "WORD",
    "PRIOR",
];
const ROM: [u32; 4] = [5, 6, 7, 8];
const RAM: [u32; 4] = [10, 20, 30, 40];
const INITIAL: [u64; 2] = [0, 100];
const FINAL: [u64; 2] = [2, 256];

fn registry() -> ColumnRegistry {
    ColumnRegistry::new(
        NAMES
            .iter()
            .enumerate()
            .map(|(start, &name)| ColumnFamilySpec {
                region: "accumulator",
                start,
                len: 1,
                name: name.into(),
                role: "test",
                width: ColumnWidth::U32,
            }),
    )
    .unwrap()
}

fn rom_sum_kept_in_ram() -> R1csApplication<u32> {
    let mut builder = R1csBuilder::new(1, ONE).unwrap();
    builder.with_tag(ConstraintTag::new("accumulate", "accumulator"), |rows| {
        rows.push_linear_zero([
            (COUNT_AFTER, Fq::ONE),
            (COUNT_BEFORE, -Fq::ONE),
            (ONE, -Fq::ONE),
        ]);
        rows.push_linear_zero([
            (SUM_AFTER, Fq::ONE),
            (SUM_BEFORE, -Fq::ONE),
            (WORD, -Fq::ONE),
            (PRIOR, -Fq::ONE),
        ]);
    });
    let relation = builder.build(&registry()).unwrap();
    let port = |address, value_column, kind| MemoryPortSpec {
        address_columns: vec![address],
        value_column,
        kind,
        activation: MemoryPortActivation::Always,
    };
    let store = MemoryPortKind::Write {
        value_before_column: None,
    };
    let catalog = MemoryCatalog::new(
        [
            MemorySpec {
                id: 0,
                kind: MemoryKind::Rom,
                ports: vec![port(COUNT_BEFORE, WORD, MemoryPortKind::Read)],
            },
            MemorySpec {
                id: 1,
                kind: MemoryKind::Ram,
                ports: vec![
                    port(ONE, PRIOR, MemoryPortKind::Read),
                    port(ONE, SUM_AFTER, store),
                ],
            },
        ],
        &registry(),
    )
    .unwrap();
    let link = |previous_step_column, next_step_column| ContinuityLink {
        previous_step_column,
        next_step_column,
    };
    let continuity = ContinuityCatalog::new(
        [ContinuityGroup {
            name: "state",
            role: "test",
            links: vec![link(COUNT_AFTER, COUNT_BEFORE), link(SUM_AFTER, SUM_BEFORE)],
        }],
        &registry(),
    )
    .unwrap();
    let (regions, _) = nebula::pack_regions(
        catalog
            .entries()
            .iter()
            .map(|memory| (memory.id, memory.kind, vec![2])),
    )
    .unwrap();
    let slots = plan_ordered_memory_slots(&catalog, &MemoryActivationFacts::default()).slots;
    let size = Size {
        geometry: Geometry::new(2, 3, slots.len(), 2, 4).unwrap(),
        rows: NonZeroUsize::MIN,
        regions,
        slots,
    };
    R1csApplication::new(
        RowRelation::of(&relation).unwrap(),
        &continuity,
        &catalog,
        size,
    )
    .unwrap()
}

fn program(rom: [u32; 4], ram: [u32; 4]) -> Program {
    let mut preload = MemoryPreload::default();
    for (id, words) in [(0, rom), (1, ram)] {
        for (address, word) in (0..).zip(words) {
            preload.insert(id, vec![address], word);
        }
    }
    rom_sum_kept_in_ram().program(&preload).unwrap()
}

fn relation(program: &Program) -> Run {
    let application = rom_sum_kept_in_ram();
    template(program, &application, &application, &registry()).unwrap()
}

fn captured() -> (Vec<Step>, Vec<u64>) {
    let row = |words: [u64; 7]| words.map(Fq::reduce).to_vec();
    let inputs = [
        row([1, 0, 100, 1, 125, 5, 20]),
        row([1, 1, 125, 2, 256, 6, 125]),
    ];
    let mut run = nebula::Run::new(rom_sum_kept_in_ram(), &program(ROM, RAM), INITIAL.to_vec());
    let steps = run.steps(&inputs).unwrap();
    (steps, run.state().clone())
}

fn execute_joint_circuit(
    program: &Program,
    initial: &[u64],
    steps: &[Step],
) -> Result<(), ExecuteError> {
    let relation = relation(program);
    let block = JointBlock::new(&relation, JointTransition::CommittedBoundary).unwrap();
    let start = run_start(program, initial).unwrap();
    let (mut ram, mut state) = (start.ram, start.initial);
    for step in steps {
        let operations: Vec<_> = step
            .ops
            .iter()
            .map(|&op| operation(start.geometry, &op_slot(op).unwrap()).unwrap())
            .collect();
        let inputs: Vec<_> = block
            .inputs
            .iter()
            .map(|&column| step.values[column as usize])
            .collect();
        let root = block.shape.committed_root(&ram, &state).unwrap();
        let witness = block
            .shape
            .public_witness(&ram, &state, &inputs, &operations)
            .unwrap();
        block.application.execute(&root, &witness.private_inputs)?;
        ram = witness.ram;
        state =
            step.values[relation.app_out.start as usize..relation.app_out.end as usize].to_vec();
    }
    Ok(())
}

#[test]
fn a_captured_run_satisfies_only_its_own_program_states_and_accesses() {
    let (steps, last) = captured();
    assert_eq!(last, FINAL);
    let honest = program(ROM, RAM);
    let unsatisfied = Err(ExecuteError::Unsatisfied);
    assert_eq!(execute_joint_circuit(&honest, &INITIAL, &steps), Ok(()));
    assert_eq!(
        execute_joint_circuit(&program([5, 7, 7, 8], RAM), &INITIAL, &steps),
        unsatisfied,
        "ROM word"
    );
    assert_eq!(
        execute_joint_circuit(&program(ROM, [10, 21, 30, 40]), &INITIAL, &steps),
        unsatisfied,
        "RAM word"
    );
    assert_eq!(
        execute_joint_circuit(&honest, &[0, 101], &steps),
        unsatisfied,
        "initial state"
    );

    let last_output = relation(&honest).app_out.end as usize - 1;
    let mut altered = steps.clone();
    altered[1].values[last_output] += Fq::ONE;
    assert_eq!(
        execute_joint_circuit(&honest, &INITIAL, &altered),
        unsatisfied,
        "final state"
    );

    const STORE_SLOT: usize = 2;
    const IS_WRITE: usize = 1;
    const ADDRESS: usize = 3;
    const WRITTEN: usize = 5;
    for (field, value) in [(IS_WRITE, 0), (ADDRESS, 2), (WRITTEN, 126)] {
        let mut altered = steps.clone();
        altered[0].ops[STORE_SLOT][field] = value;
        assert_eq!(
            execute_joint_circuit(&honest, &INITIAL, &altered),
            unsatisfied,
            "store field {field}"
        );
    }
}

#[test]
fn inputs_outside_the_circuit_are_refused() {
    let honest = program(ROM, RAM);
    let q = (-Fq::ONE).get() + 1;
    assert!(run_start(&honest, &[0, q - 1]).is_ok());
    assert!(matches!(
        run_start(&honest, &[0, q]),
        Err(LiveError::Input("noncanonical application state word"))
    ));
    assert!(matches!(
        op_slot([2, 0, 0, 0, 0, 0, 0, 0]),
        Err(LiveError::Input("operation flag is not a bit"))
    ));

    let geometry = Geometry::new(3, 3, 3, 2, 2).unwrap();
    let larger = Program::new(geometry, vec![0; 8], vec![0; 8]).unwrap();
    let application = rom_sum_kept_in_ram();
    assert!(matches!(
        template(&larger, &application, &application, &registry()),
        Err(LiveError::Input(
            "the catalog binding is for another geometry"
        ))
    ));
}

#[test]
#[ignore = "proves two steps against the v1 lane package; run in release mode"]
fn a_captured_run_proves_and_verifies_only_its_own_statement() {
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let honest = program(ROM, RAM);
    let start = run_start(&honest, &INITIAL).unwrap();
    let (steps, last) = captured();
    let cpu = Cpu::default();
    let prover = RunProver::load(&fprime, &relation(&honest), None).unwrap();

    let mut altered = steps[0].clone();
    altered.values[relation(&honest).app_aux.start as usize + WORD] += Fq::ONE;
    let mut fold = prover.start(&cpu, &start).unwrap();
    assert!(matches!(
        fold.push_steps(&[altered]),
        Err(LiveError::Ivc(_))
    ));

    let mut narrow = steps[0].clone();
    narrow.values.pop();
    let mut fold = prover.start(&cpu, &start).unwrap();
    assert!(matches!(
        fold.push_steps(&[narrow]),
        Err(LiveError::Input("a step has a different witness width"))
    ));

    let mut fold = prover.start(&cpu, &start).unwrap();
    fold.push_steps(&steps[..1]).unwrap();
    let capacity = start.geometry.n * start.geometry.s_max;
    let too_many = vec![steps[1].clone(); capacity];
    assert!(matches!(
        fold.push_steps(&too_many),
        Err(LiveError::Input("invalid joint run length"))
    ));
    fold.push_steps(&steps[1..]).unwrap();
    let proof = fold.compress(&canonical_state(&last).unwrap()).unwrap();
    drop(prover);

    let verifier = RunVerifier::load(&fprime, &relation(&honest)).unwrap();
    verifier.verify(&start, &proof).unwrap();
    let rejects = |verifier: &RunVerifier, start: &RunStart, proof: &RunProof| {
        matches!(
            verifier.verify(start, proof),
            Err(LiveError::Standalone { .. })
        )
    };
    let altered_state = run_start(&honest, &[0, 101]).unwrap();
    assert!(rejects(&verifier, &altered_state, &proof));
    let altered_ram = run_start(&program(ROM, [10, 21, 30, 40]), &INITIAL).unwrap();
    assert!(rejects(&verifier, &altered_ram, &proof));
    let mut altered = proof.clone();
    altered.final_state[1] += Fq::ONE;
    assert!(rejects(&verifier, &start, &altered));

    let altered_rom = program([5, 7, 7, 8], RAM);
    let altered_start = run_start(&altered_rom, &INITIAL).unwrap();
    assert!(matches!(
        verifier.verify(&altered_start, &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    let altered_verifier = RunVerifier::load(&fprime, &relation(&altered_rom)).unwrap();
    assert!(rejects(&altered_verifier, &altered_start, &proof));
}

fn execution(rom: [u32; 4]) -> Execution {
    let program = program(rom, RAM);
    let [first, second, ..] = rom.map(u64::from);
    let middle = INITIAL[1] + first + u64::from(RAM[1]);
    let last = 2 * middle + second;
    let inputs = [
        [1, 0, INITIAL[1], 1, middle, first, u64::from(RAM[1])],
        [1, 1, middle, 2, last, second, middle],
    ]
    .map(|row| row.map(Fq::reduce).to_vec());
    let mut run = nebula::Run::new(rom_sum_kept_in_ram(), &program, INITIAL.to_vec());
    Execution {
        start: run_start(&program, &INITIAL).unwrap(),
        steps: run.steps(&inputs).unwrap(),
    }
}

#[test]
#[ignore = "loads the v1 lane package and runs a folding control in release mode"]
fn all_layouts_are_checked_before_the_first_fold() {
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let template = relation(&program(ROM, RAM));
    let prover = TransactionProver::load_sizes(&fprime, &[&template], &template).unwrap();
    let prove = |interleaving| {
        let mut wasm = execution(ROM);
        wasm.steps[0].values[template.app_aux.start as usize + WORD] += Fq::ONE;
        prover
            .prove_executions(vec![wasm], interleaving)
            .unwrap_err()
    };
    assert!(matches!(prove(execution(ROM)), LiveError::Ivc(_)));

    let mut narrow = execution(ROM);
    narrow.steps[1].values.pop();
    assert!(matches!(
        prove(narrow),
        LiveError::Input("a step has a different witness width")
    ));
    let mut missing_op = execution(ROM);
    missing_op.steps[1].ops.pop();
    assert!(matches!(
        prove(missing_op),
        LiveError::Input("a step has a different operation count")
    ));
    let mut short_ram = execution(ROM);
    short_ram.start.ram.pop();
    assert!(matches!(
        prove(short_ram),
        LiveError::Input("a run has a different RAM size")
    ));
}

#[test]
#[ignore = "proves three runs of two steps against the v1 lane package; run in release mode"]
fn a_joint_argument_binds_the_number_order_and_boundaries_of_its_runs() {
    const ROMS: [[u32; 4]; 3] = [ROM, [9, 6, 7, 8], [11, 6, 7, 8]];
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let [first, second, interleaving] = ROMS.map(|rom| relation(&program(rom, RAM)));
    let prover = TransactionProver::load_sizes(&fprime, &[&first, &second], &interleaving).unwrap();

    let mut other_start = execution(ROMS[0]);
    other_start.start.initial[1] += Fq::ONE;
    assert!(matches!(
        prover.prove_executions(vec![other_start], execution(ROMS[2])),
        Err(LiveError::Input(
            "the first step differs from the run's initial state"
        ))
    ));
    assert!(matches!(
        prover.prove_executions(vec![execution(ROMS[2])], execution(ROMS[2])),
        Err(LiveError::Input(
            "the WASM program image and geometry have no trusted circuit"
        ))
    ));

    let TransactionProof { joint, runs, .. } = prover
        .prove_executions(
            ROMS[..2].iter().map(|&rom| execution(rom)).collect(),
            execution(ROMS[2]),
        )
        .unwrap();
    drop(prover);
    let verifier =
        TransactionVerifier::load_sizes(&fprime, &[&first, &second], &interleaving).unwrap();
    let [first_start, second_start, last_start] = ROMS.map(|rom| execution(rom).start);
    let starts = [first_start, second_start];
    let verify = |starts: &[RunStart], claims: &[RunClaim]| {
        let registered = verifier.register_runs(starts.iter(), &last_start, claims)?;
        verifier.verify_joint(&registered, &joint)
    };
    verify(&starts, &runs).unwrap();

    let rejects = |starts: &[RunStart], claims: &[RunClaim]| {
        matches!(
            verify(starts, claims),
            Err(LiveError::Transaction(TransactionReject::Proof(_)))
        )
    };
    let pick = |order: &[usize]| {
        (
            order.iter().map(|&i| starts[i].clone()).collect::<Vec<_>>(),
            order
                .iter()
                .chain([&2])
                .map(|&i| runs[i].clone())
                .collect::<Vec<_>>(),
        )
    };
    for order in [&[1, 0][..], &[0], &[1], &[0, 1, 1], &[0, 0, 1], &[0, 0]] {
        let (starts, claims) = pick(order);
        assert!(rejects(&starts, &claims), "runs {order:?}");
    }
    assert!(matches!(
        verify(&starts[..1], &runs),
        Err(LiveError::Input(
            "the claim count differs from the number of runs"
        ))
    ));
    for run in 0..3 {
        let edits: [fn(&mut RunClaim); 3] = [
            |claim| claim.final_state[1] += Fq::ONE,
            |claim| claim.final_ram[1] ^= 1,
            |claim| claim.steps += 2,
        ];
        for (field, edit) in ["final state", "final RAM", "steps"].iter().zip(edits) {
            let mut claims = runs.clone();
            edit(&mut claims[run]);
            assert!(rejects(&starts, &claims), "run {run}: {field}");
        }
    }
    let mut altered = starts.clone();
    altered[0].initial[1] += Fq::ONE;
    assert!(rejects(&altered, &runs), "initial state");
    let mut altered = starts.clone();
    altered[1].ram[2] ^= 1;
    assert!(rejects(&altered, &runs), "initial RAM");
}

#[test]
#[ignore = "proves one run both ways against the v1 lane package; run in release mode"]
fn joint_and_independent_arguments_do_not_replace_each_other() {
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let relation = relation(&program(ROM, RAM));
    let Execution { start, steps } = execution(ROM);
    let last = canonical_state(&FINAL).unwrap();

    let joint_prover = TransactionProver::load_sizes(&fprime, &[], &relation).unwrap();
    let joint = joint_prover
        .prove_executions(Vec::new(), execution(ROM))
        .unwrap();
    let mut export = relation.clone();
    export.ram.clone_from(&start.ram);
    export.statement.steps = steps.len() as u64;
    for step in &steps {
        export.steps.push(step.values.clone());
        export.ops.push(step.ops.iter().map(|&op| op_slot(op).unwrap()).collect());
    }
    let public = joint_prover.prove_public(&[], &export, false).unwrap();
    assert_eq!(joint.joint, public.joint);

    let joint_verifier = joint_prover.verifier();
    let registered = joint_verifier
        .register_runs(std::iter::empty(), &start, &joint.runs)
        .unwrap();
    joint_verifier
        .verify_joint(&registered, &joint.joint)
        .unwrap();

    let prover = RunProver::load(&fprime, &relation, None).unwrap();
    let cpu = Cpu::default();
    let mut fold = prover.start(&cpu, &start).unwrap();
    fold.push_steps(&steps).unwrap();
    let independent = fold.compress(&last).unwrap();
    prover.verifier().verify(&start, &independent).unwrap();
    assert_eq!(joint.runs[0].final_state, independent.final_state);

    assert!(matches!(
        joint_verifier.verify_joint(&registered, &independent.bytes),
        Err(LiveError::Transaction(TransactionReject::Proof(_)))
    ));
    let disguised = RunProof {
        bytes: joint.joint,
        ..independent
    };
    assert!(matches!(
        prover.verifier().verify(&start, &disguised),
        Err(LiveError::Standalone { .. })
    ));
}
