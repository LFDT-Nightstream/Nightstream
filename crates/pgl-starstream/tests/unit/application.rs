use std::num::NonZeroUsize;
use std::path::Path;

use pgl_application::nebula::{self, R1csApplication, RowRelation, Size, live::Step};
use pgl_application::{
    ColumnFamilySpec, ColumnRegistry, ColumnWidth, ConstraintTag, ContinuityCatalog,
    ContinuityGroup, ContinuityLink, MemoryActivationFacts, MemoryCatalog, MemoryKind,
    MemoryPortActivation, MemoryPortKind, MemoryPortSpec, MemoryPreload, MemorySpec, R1csBuilder,
    plan_ordered_memory_slots,
};
use protogalattice::{ExecuteError, JointTransition};

use super::super::{
    JointBlock, MemoryOpening, RunClaim, Statement, Transaction, TransactionCircuits,
    TransactionProof, TransactionProver, TransactionVerifier, operation,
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
    let prover = TransactionProver::load(&fprime, &[], &relation(&honest)).unwrap();
    let part = |start: &RunStart, steps: &[Step]| Execution {
        start: start.clone(),
        steps: steps.to_vec(),
    };
    let mut altered = steps[0].clone();
    altered.values[relation(&honest).app_aux.start as usize + WORD] += Fq::ONE;
    let mut failed = prover.start();
    assert!(matches!(
        failed.push(&Transaction::new(&[], &part(&start, &[altered]))),
        Err(LiveError::Ivc(_))
    ));
    assert!(failed.compress().is_err());
    assert!(failed.checkpoint().is_err());
    assert!(
        failed
            .push(&Transaction::new(&[], &part(&start, &steps)))
            .is_err()
    );

    let mut narrow = steps[0].clone();
    narrow.values.pop();
    let mut session = prover.start();
    assert!(matches!(
        session.push(&Transaction::new(&[], &part(&start, &[narrow]))),
        Err(LiveError::Input("a step has a different witness width"))
    ));
    session
        .push(&Transaction::new(&[], &part(&start, &steps[..1])))
        .unwrap();
    let capacity = start.geometry.n * start.geometry.s_max;
    let too_many = vec![steps[1].clone(); capacity];
    assert!(matches!(
        session.push(&Transaction::new(&[], &part(&start, &too_many))),
        Err(LiveError::Input("invalid joint run length"))
    ));
    let checkpoint = session.checkpoint().unwrap();
    let mut session = prover.resume(&checkpoint).unwrap();
    let mut middle = start.clone();
    middle.initial = canonical_state(&[1, 125]).unwrap();
    middle.ram[1] = 125;
    let mut stale = middle.clone();
    stale.ram[1] ^= 1;
    assert!(
        session
            .push(&Transaction::new(&[], &part(&stale, &steps[1..])))
            .is_err()
    );
    session
        .push(&Transaction::new(&[], &part(&middle, &steps[1..])))
        .unwrap();
    let proof = session.compress().unwrap();
    assert_eq!(proof.runs[0].final_state, canonical_state(&last).unwrap());
    let mut whole = prover.start();
    whole
        .push(&Transaction::new(&[], &part(&start, &steps)))
        .unwrap();
    assert_eq!(proof.joint, whole.compress().unwrap().joint);
    let verifier = TransactionVerifier::load(&fprime, &[], &relation(&honest)).unwrap();
    verifier
        .verify(&[Statement::new(&[], &start)], &proof)
        .unwrap();
    let rejects = |verifier: &TransactionVerifier, start: &RunStart, proof: &TransactionProof| {
        verifier
            .verify(&[Statement::new(&[], start)], proof)
            .is_err()
    };
    let altered_state = run_start(&honest, &[0, 101]).unwrap();
    assert!(rejects(&verifier, &altered_state, &proof));
    let altered_ram = run_start(&program(ROM, [10, 21, 30, 40]), &INITIAL).unwrap();
    assert!(rejects(&verifier, &altered_ram, &proof));
    let mut altered = proof.clone();
    altered.runs[0].final_state[1] += Fq::ONE;
    assert!(rejects(&verifier, &start, &altered));

    let altered_rom = program([5, 7, 7, 8], RAM);
    let altered_start = run_start(&altered_rom, &INITIAL).unwrap();
    assert!(matches!(
        verifier.verify(&[Statement::new(&[], &altered_start)], &proof),
        Err(LiveError::Input("program ROM differs from trusted circuit"))
    ));
    let other = TransactionProver::load(&fprime, &[], &relation(&altered_rom)).unwrap();
    assert!(other.resume(&checkpoint).is_err());
    let altered_verifier =
        TransactionVerifier::load(&fprime, &[], &relation(&altered_rom)).unwrap();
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
#[ignore = "proves a two-step lane against the v1 lane package in release mode"]
fn a_recomputed_checksum_cannot_make_an_altered_witness_verify() {
    use sha2::{Digest, Sha256};

    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let template = relation(&program(ROM, RAM));
    let prover = TransactionProver::load(&package, &[], &template).unwrap();
    let execution = execution(ROM);
    let mut run = prover.start();
    run.push(&Transaction::new(&[], &execution)).unwrap();
    let mut saved = run.checkpoint().unwrap();
    let (body, checksum) = saved.split_last_chunk_mut::<32>().unwrap();
    let terminal_words = execution.start.initial.len();
    let ram_commitment_words = 4;
    let witness_end = body.len() - (terminal_words + ram_commitment_words) * 8;
    body[witness_end - 8] ^= 1;
    checksum.copy_from_slice(&Sha256::digest(&*body));

    let resumed = prover.resume(&saved).unwrap();
    let proof = resumed.compress().unwrap();
    assert!(matches!(
        prover
            .verifier()
            .verify(&[Statement::new(&[], &execution.start)], &proof),
        Err(LiveError::Transaction(TransactionReject::Proof(_)))
    ));
}

#[test]
#[ignore = "proves four lanes across different CPU budgets in release mode"]
fn four_lanes_resume_in_smaller_batches_without_changing_the_proof() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let template = relation(&program(ROM, RAM));
    let mut prover = TransactionProver::load(&package, &[&template], &template).unwrap();
    let whole = execution(ROM);
    let starts = [0, 1, 2].map(|id| (id, whole.start.clone()));
    let first = || Execution {
        start: whole.start.clone(),
        steps: whole.steps[..1].to_vec(),
    };
    let last = || {
        let mut start = whole.start.clone();
        start.initial = canonical_state(&[1, 125]).unwrap();
        start.ram[1] = 125;
        Execution {
            start,
            steps: whole.steps[1..].to_vec(),
        }
    };
    let mut run = prover.start();
    run.push(&Transaction::new(
        &[0, 1, 2].map(|id| (id, first())),
        &first(),
    ))
    .unwrap();
    let checkpoint = run.checkpoint().unwrap();
    let wasm = [0, 1, 2].map(|id| (id, last()));
    let interleaving = last();
    let next = Transaction::new(&wasm, &interleaving);
    run.push(&next).unwrap();
    let proof = run.compress().unwrap();
    drop(run);
    assert_eq!(proof.runs.len(), 4);
    prover.cpus_by_thread_count.truncate(2);
    let mut resumed = prover.resume(&checkpoint).unwrap();
    resumed.push(&next).unwrap();
    let restored = resumed.compress().unwrap();
    assert_eq!(restored.joint, proof.joint);
    assert_eq!(restored.runs, proof.runs);
    prover
        .verifier()
        .verify(&[Statement::new(&starts, &whole.start)], &restored)
        .unwrap();
}

#[test]
#[ignore = "loads the v1 lane package and runs a folding control in release mode"]
fn all_layouts_are_checked_before_the_first_fold() {
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let template = relation(&program(ROM, RAM));
    let prover = TransactionProver::load(&fprime, &[&template], &template).unwrap();
    let prove = |interleaving| {
        let mut wasm = execution(ROM);
        wasm.steps[0].values[template.app_aux.start as usize + WORD] += Fq::ONE;
        prover
            .start()
            .push(&Transaction::new(&[(0, wasm)], &interleaving))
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
    let prover = TransactionProver::load(&fprime, &[&first, &second], &interleaving).unwrap();

    let mut other_start = execution(ROMS[0]);
    other_start.start.initial[1] += Fq::ONE;
    assert!(matches!(
        prover
            .start()
            .push(&Transaction::new(&[(0, other_start)], &execution(ROMS[2]))),
        Err(LiveError::Input(
            "the first step differs from the run's initial state"
        ))
    ));
    assert!(matches!(
        prover.start().push(&Transaction::new(
            &[(0, execution(ROMS[2]))],
            &execution(ROMS[2])
        )),
        Err(LiveError::Input(
            "the WASM program image and geometry have no trusted circuit"
        ))
    ));

    let mut session = prover.start();
    session
        .push(&Transaction::new(
            &[(0, execution(ROMS[0])), (1, execution(ROMS[1]))],
            &execution(ROMS[2]),
        ))
        .unwrap();
    let TransactionProof { joint, runs, .. } = session.compress().unwrap();
    drop(session);
    drop(prover);
    let verifier = TransactionVerifier::load(&fprime, &[&first, &second], &interleaving).unwrap();
    let [first_start, second_start, last_start] = ROMS.map(|rom| execution(rom).start);
    let starts = [first_start, second_start];
    let verify = |starts: &[RunStart], claims: &[RunClaim]| {
        let wasm = starts
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, start)| (index as u32, start))
            .collect::<Vec<_>>();
        verifier.verify(
            &[Statement::new(&wasm, &last_start)],
            &TransactionProof {
                joint: joint.clone(),
                runs: claims.to_vec(),
                timings: Default::default(),
            },
        )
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
            |claim| {
                if let MemoryOpening::Commitment(d) = &mut claim.memory {
                    d[1] += Fq::ONE;
                } else {
                    panic!()
                }
            },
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
fn public_and_committed_memory_openings_do_not_replace_each_other() {
    let fprime = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let relation = relation(&program(ROM, RAM));
    let Execution { start, steps } = execution(ROM);
    let last = canonical_state(&FINAL).unwrap();

    let prover = TransactionProver::load(&fprime, &[], &relation).unwrap();
    let mut native = prover.start();
    native
        .push(&Transaction::new(&[], &execution(ROM)))
        .unwrap();
    let native_proof = native.compress().unwrap();
    let mut export = relation.clone();
    export.ram.clone_from(&start.ram);
    export.statement.steps = steps.len() as u64;
    for step in &steps {
        export.steps.push(step.values.clone());
        export
            .ops
            .push(step.ops.iter().map(|&op| op_slot(op).unwrap()).collect());
    }
    let public = TransactionCircuits::load_public(&fprime, &[], &relation)
        .unwrap()
        .into_prover()
        .unwrap();
    let mut opened = public.start();
    opened.push(&Transaction::public(&[], &export)).unwrap();
    let exported = opened.compress().unwrap();
    assert_eq!(exported.runs[0].final_state, last);
    assert_eq!(native_proof.runs[0].final_state, last);
    assert!(public.resume(&native.checkpoint().unwrap()).is_err());
    let verify = |proof: &TransactionProof| {
        prover
            .verifier()
            .verify(&[Statement::new(&[], &start)], proof)
    };
    verify(&native_proof).unwrap();
    assert!(verify(&exported).is_err());
    let disguised = TransactionProof {
        joint: exported.joint,
        ..native_proof
    };
    assert!(verify(&disguised).is_err());
}

#[test]
#[ignore = "proves direct and folded DR-041 executions against the v1 package in release mode"]
fn ordered_loaders_bind_fresh_starts_and_reject_legacy_proofs() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
    let mut template = relation(&program(ROM, RAM));
    template.geometry.n = 1;
    let capture = |first: usize, end: usize| {
        let mut run = execution(ROM);
        run.start.geometry = template.geometry;
        if first == 1 {
            run.start.initial = canonical_state(&[1, 125]).unwrap();
            run.start.ram[1] = 125;
        }
        run.steps = run.steps[first..end].to_vec();
        run
    };
    let first = [(4, capture(0, 1))];
    let first_il = capture(1, 2);
    let tx = Transaction::new(&first, &first_il);
    let starts = [(4, first[0].1.start.clone())];
    let statement = || Statement::new(&starts, &first_il.start);
    let ordered = TransactionProver::load_ordered(&package, &[&template], &template).unwrap();
    let verifier = TransactionVerifier::load_ordered(&package, &[&template], &template).unwrap();
    let legacy = TransactionProver::load(&package, &[&template], &template).unwrap();
    let mut old = legacy.start();
    old.push(&tx).unwrap();
    let original = old.compress().unwrap();
    legacy.verifier().verify(&[statement()], &original).unwrap();
    let checkpoint = old.checkpoint().unwrap();
    assert!(ordered.resume(&checkpoint).is_err());
    assert!(verifier.verify(&[statement()], &original).is_err());

    let mut run = ordered.start();
    assert!(run.compress().is_err());
    run.push(&tx).unwrap();
    let direct = run.compress().unwrap();
    assert_eq!(direct.joint[3], 17);
    assert_eq!(direct.runs, original.runs);
    assert_ne!(direct.joint, original.joint);
    verifier.verify(&[statement()], &direct).unwrap();
    assert!(legacy.verifier().verify(&[statement()], &direct).is_err());
    assert!(run.checkpoint().is_err());

    let second = [(4, capture(0, 2))];
    let second_il = capture(0, 1);
    let next_starts = [(4, second[0].1.start.clone())];
    let next = || Statement::new(&next_starts, &second_il.start);
    let mut incomplete = capture(0, 1);
    incomplete.steps.clear();
    assert!(run.push(&Transaction::new(&second, &incomplete)).is_err());
    run.push(&Transaction::new(&second, &second_il)).unwrap();
    let proof = run.compress().unwrap();
    assert_eq!(proof.joint[3], 15);
    assert_eq!(
        proof.runs.iter().map(|r| r.steps).collect::<Vec<_>>(),
        [1, 1, 2, 1]
    );
    verifier.verify(&[statement(), next()], &proof).unwrap();
    assert!(verifier.verify(&[next(), statement()], &proof).is_err());
    assert!(verifier.verify(&[statement()], &proof).is_err());
    let mut split = proof.clone();
    split.runs[0].steps = 2;
    split.runs[2].steps = 1;
    assert!(verifier.verify(&[statement(), next()], &split).is_err());
    let mut changed = proof.clone();
    changed.runs[0].final_state[0] += Fq::ONE;
    assert!(verifier.verify(&[statement(), next()], &changed).is_err());
    let mut changed = proof;
    let MemoryOpening::Commitment(root) = &mut changed.runs[1].memory else {
        panic!()
    };
    root[1] += Fq::ONE;
    assert!(verifier.verify(&[statement(), next()], &changed).is_err());
}
