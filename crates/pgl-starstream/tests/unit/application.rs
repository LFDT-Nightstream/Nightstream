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

use super::super::{JointBlock, RunProof, RunProver, RunVerifier, operation};
use super::*;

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
    let prover = RunProver::load(&fprime, &relation(&honest), Default::default(), None).unwrap();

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
    for batch in steps.chunks(1) {
        fold.push_steps(batch).unwrap();
    }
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
