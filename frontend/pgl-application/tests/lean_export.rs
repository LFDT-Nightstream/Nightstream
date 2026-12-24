use std::collections::BTreeMap;
use std::fmt::{Display, Write};
use std::fs;
use std::path::{Path, PathBuf};

use pgl_application::{
    check_continuity_rows, check_memory_rows, export_lean, ApplicationRelation, ColumnFamilySpec, ColumnRegistry,
    ColumnWidth, ConstraintTag, ContinuityCatalog, ContinuityCheckError, ContinuityGroup, ContinuityLink,
    GadgetDescriptor, MemoryCatalog, MemoryCheckError, MemoryCheckPolicy, MemoryKind, MemoryPortActivation,
    MemoryPortKind, MemoryPortSpec, MemoryPreload, MemorySpec, R1csBuilder, R1csCheckError, RamInitialization,
    ZeroTest,
};
use pgl_application::{FieldOps, F};

const MINUS_ONE: u64 = F::ORDER_U64 - 1;
const MINUS_HALF: u64 = (F::ORDER_U64 - 1) / 2;
const QUOTED: &str = "a \"quote\"\n";
const BOUNDARY: &str = "boundary";
const MEMORY_ID: usize = 77;

fn relation() -> ApplicationRelation<()> {
    let columns = ColumnRegistry::new([ColumnFamilySpec {
        region: "example",
        start: 0,
        len: 5,
        name: "bits".into(),
        role: "",
        width: ColumnWidth::Boolean,
    }])
    .unwrap();
    let mut builder = R1csBuilder::new(1, 0).unwrap();
    let mut tagged = builder.tagged(ConstraintTag::new(QUOTED, ()));
    ZeroTest {
        expression: [(1, F::NEG_ONE)],
        inverse: 3,
        is_zero: 4,
    }
    .push_constraints(&mut tagged);
    for _ in 0..62 {
        tagged.push_boolean(2);
    }
    builder
        .tagged(ConstraintTag::new(BOUNDARY, ()))
        .push_boolean(1);
    ApplicationRelation::new(builder.build(&columns).unwrap(), columns).unwrap()
}

fn catalogs(relation: &ApplicationRelation<()>) -> (MemoryCatalog<usize>, ContinuityCatalog) {
    let memory = MemoryCatalog::new(
        [MemorySpec {
            id: MEMORY_ID,
            kind: MemoryKind::Ram,
            ports: vec![MemoryPortSpec {
                address_columns: vec![0],
                value_column: 2,
                kind: MemoryPortKind::Write {
                    value_before_column: Some(1),
                },
                activation: MemoryPortActivation::Unless(4),
            }],
        }],
        relation.columns(),
    )
    .unwrap();
    let continuity = ContinuityCatalog::new(
        [ContinuityGroup {
            name: "state",
            role: "",
            links: vec![ContinuityLink {
                previous_step_column: 2,
                next_step_column: 1,
            }],
        }],
        relation.columns(),
    )
    .unwrap();
    (memory, continuity)
}

fn fixture() -> BTreeMap<PathBuf, String> {
    let relation = relation();
    let (memory, continuity) = catalogs(&relation);
    export_lean(
        "test_fixture",
        &relation,
        &memory,
        &continuity,
        |_| "test".into(),
        usize::to_string,
    )
    .unwrap()
}

struct WitnessCase {
    name: &'static str,
    values: [u64; 5],
    constant_one: bool,
    failing_rows: Vec<usize>,
    failing_label: Option<&'static str>,
}

fn witness_cases() -> Vec<WitnessCase> {
    let case = |name, values, constant_one, failing_rows: Vec<usize>, failing_label| WitnessCase {
        name,
        values,
        constant_one,
        failing_rows,
        failing_label,
    };
    vec![
        case("satisfyingWitness", [1, 1, 0, MINUS_ONE, 0], true, vec![], None),
        case("oneColumnNotOne", [2, 2, 0, MINUS_ONE, 0], false, vec![], None),
        case("zeroTestInverseWrong", [1, 1, 0, 0, 0], true, vec![0], Some(QUOTED)),
        case("zeroTestFlagWrong", [1, 1, 0, 0, 1], true, vec![1], Some(QUOTED)),
        case(
            "booleanViolated",
            [1, 1, 2, MINUS_ONE, 0],
            true,
            (2..64).collect(),
            Some(QUOTED),
        ),
        case(
            "boundaryViolated",
            [1, 2, 0, MINUS_HALF, 0],
            true,
            vec![64],
            Some(BOUNDARY),
        ),
        case("idleStep", [1, 0, 1, 0, 1], true, vec![], None),
        case("writeOne", [1, 1, 1, MINUS_ONE, 0], true, vec![], None),
    ]
}

fn assignment(name: &str) -> Vec<F> {
    let cases = witness_cases();
    let case = cases.iter().find(|case| case.name == name).unwrap();
    case.values.map(F::from_u64).to_vec()
}

fn holds_constant_one(relation: &ApplicationRelation<()>, z: &[F]) -> bool {
    z[relation.r1cs().const_one_column()] == F::ONE
}

fn first_failing_row(relation: &ApplicationRelation<()>, z: &[F]) -> Option<usize> {
    match relation.r1cs().check_rows(z) {
        Ok(()) => None,
        Err(R1csCheckError::Row { row }) => Some(row),
        Err(width @ R1csCheckError::Width { .. }) => panic!("{width}"),
    }
}

fn exported_failing_rows(relation: &ApplicationRelation<()>, z: &[F]) -> Vec<usize> {
    let eval = |terms: &[(usize, F)]| terms.iter().map(|&(column, c)| c * z[column]).sum::<F>();
    let rows = relation.r1cs().catalog().rows().iter().enumerate();
    rows.filter(|(_, tagged)| {
        let row = tagged.row();
        eval(row.a_terms()) * eval(row.b_terms()) != eval(row.c_terms())
    })
    .map(|(index, _)| index)
    .collect()
}

struct RunCase {
    name: &'static str,
    steps: &'static [&'static str],
    memory: &'static str,
    continuity: Result<(), ContinuityCheckError>,
    replay: Result<(), MemoryCheckError<usize>>,
}

const MEMORIES: [(&str, Option<u32>); 3] = [
    ("emptyMemory", None),
    ("initialMemory", Some(1)),
    ("staleMemory", Some(0)),
];
const CELL: [u32; 1] = [1];

fn run_cases() -> Vec<RunCase> {
    let prior_mismatch = |row, expected| MemoryCheckError::ReadModifyWriteMismatch {
        memory: MEMORY_ID,
        address: CELL.to_vec(),
        row,
        expected,
        actual: 1,
    };
    vec![
        RunCase {
            name: "acceptedRun",
            steps: &["satisfyingWitness", "idleStep"],
            memory: "initialMemory",
            continuity: Ok(()),
            replay: Ok(()),
        },
        RunCase {
            name: "brokenContinuityRun",
            steps: &["writeOne", "idleStep"],
            memory: "initialMemory",
            continuity: Err(ContinuityCheckError::Mismatch {
                boundary: 0,
                group: 0,
                group_name: "state",
                link: 0,
                previous_step_column: 2,
                next_step_column: 1,
                previous_value: F::ONE,
                next_value: F::ZERO,
            }),
            replay: Ok(()),
        },
        RunCase {
            name: "stalePriorRun",
            steps: &["satisfyingWitness", "idleStep"],
            memory: "staleMemory",
            continuity: Ok(()),
            replay: Err(prior_mismatch(0, 0)),
        },
        RunCase {
            name: "uninitializedRun",
            steps: &["satisfyingWitness", "idleStep"],
            memory: "emptyMemory",
            continuity: Ok(()),
            replay: Err(MemoryCheckError::ReadModifyWriteBeforeInitialization {
                memory: MEMORY_ID,
                address: CELL.to_vec(),
                row: 0,
            }),
        },
        RunCase {
            name: "finalCellProbeRun",
            steps: &["satisfyingWitness", "idleStep", "satisfyingWitness"],
            memory: "initialMemory",
            continuity: Ok(()),
            replay: Err(prior_mismatch(2, 0)),
        },
    ]
}

struct RunOutcome {
    rows: Vec<Vec<F>>,
    satisfied: bool,
    continuity: Result<(), ContinuityCheckError>,
    replay: Result<(), MemoryCheckError<usize>>,
}

fn run(relation: &ApplicationRelation<()>, case: &RunCase) -> RunOutcome {
    let (memory, continuity) = catalogs(relation);
    let rows: Vec<Vec<F>> = case.steps.iter().map(|step| assignment(step)).collect();
    let mut preload = MemoryPreload::default();
    let (_, cell) = MEMORIES
        .iter()
        .find(|(name, _)| *name == case.memory)
        .unwrap();
    if let Some(value) = cell {
        preload.insert(MEMORY_ID, CELL.to_vec(), *value);
    }
    let policy = MemoryCheckPolicy::new(&memory, [(MEMORY_ID, RamInitialization::Explicit)]).unwrap();
    RunOutcome {
        satisfied: rows
            .iter()
            .all(|z| holds_constant_one(relation, z) && first_failing_row(relation, z).is_none()),
        continuity: check_continuity_rows(&continuity, &rows),
        replay: check_memory_rows(&memory, relation.columns(), &rows, &preload, &policy),
        rows,
    }
}

fn lean_list(items: impl IntoIterator<Item = impl Display>) -> String {
    let items: Vec<String> = items.into_iter().map(|item| item.to_string()).collect();
    format!("[{}]", items.join(", "))
}

fn theorem(out: &mut String, name: &str, statement: impl Display, proof: &str) {
    writeln!(out, "theorem {name} : {statement} := by\n  {proof}").unwrap();
}

fn lean_outcomes() -> String {
    const EVALUATE: &str = "decide +kernel";
    let relation = relation();
    let (memory, continuity) = catalogs(&relation);
    let labels = relation.r1cs().catalog().rows();
    let mut out = String::from(
        "import test_fixture\n\nopen PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace «test_fixture»\n\nnamespace Check\n\ndef failingRows (w : circuit.Assignment) : List Nat :=\n  (circuit.constraints.zipIdx.filter fun r => !r.1.check (circuit.env w)).map Prod.snd\n\ndef firstFailingLabel? (w : circuit.Assignment) : Option String :=\n  (circuit.firstFailingRow? w).bind fun row => circuit.constraints[row]?.map (·.label)\n",
    );
    for case in witness_cases() {
        let name = case.name;
        let z = assignment(name);
        let first = first_failing_row(&relation, &z);
        let sat = holds_constant_one(&relation, &z) && first.is_none();
        let values = lean_list(z.iter().map(|value| value.get()));
        writeln!(out, "\ndef {name} : circuit.Assignment := !{values}").unwrap();
        theorem(
            &mut out,
            &format!("{name}_checkSat"),
            format_args!("circuit.checkSat {name} = {sat}"),
            EVALUATE,
        );
        let row = first.map_or("none".into(), |row| format!("some {row}"));
        theorem(
            &mut out,
            &format!("{name}_firstFailingRow"),
            format_args!("circuit.firstFailingRow? {name} = {row}"),
            EVALUATE,
        );
        let failing = lean_list(exported_failing_rows(&relation, &z));
        theorem(
            &mut out,
            &format!("{name}_failingRows"),
            format_args!("failingRows {name} = {failing}"),
            EVALUATE,
        );
        if let Some(row) = first {
            theorem(
                &mut out,
                &format!("{name}_firstFailingLabel"),
                format_args!("firstFailingLabel? {name} = some {:?}", labels[row].tag().label()),
                &format!("rw [firstFailingLabel?, {name}_firstFailingRow]\n  rfl"),
            );
        }
    }
    let memory_index = memory
        .entries()
        .iter()
        .position(|m| m.id == MEMORY_ID)
        .unwrap();
    out.push('\n');
    for (name, cell) in MEMORIES {
        let state = cell.map_or("fun _ _ => none".into(), |value| {
            format!("update emptyMemory {memory_index} {} {value}", lean_list(CELL))
        });
        writeln!(out, "def {name} : MemoryState := {state}").unwrap();
    }
    for case in run_cases() {
        let RunCase { name, memory, .. } = case;
        let outcome = run(&relation, &case);
        let state = |column: fn(&ContinuityLink) -> usize, row: &Vec<F>| {
            lean_list(continuity.links().map(|link| row[column(link)].get()))
        };
        let input = state(|link| link.next_step_column, outcome.rows.first().unwrap());
        let output = state(|link| link.previous_step_column, outcome.rows.last().unwrap());
        let (linked, replays) = (outcome.continuity.is_ok(), outcome.replay.is_ok());
        let valid = outcome.satisfied && linked && replays;
        let steps = lean_list(case.steps);
        writeln!(out, "\ndef {name} : List circuit.Assignment := {steps}").unwrap();
        theorem(
            &mut out,
            &format!("{name}_checkContinuity"),
            format_args!("circuit.checkContinuity {name} = {linked}"),
            EVALUATE,
        );
        theorem(
            &mut out,
            &format!("{name}_replays"),
            format_args!("(circuit.finalMemory? {memory} {name}).isSome = {replays}"),
            EVALUATE,
        );
        theorem(
            &mut out,
            &format!("{name}_checkValidRun"),
            format_args!("circuit.checkValidRun {input} {output} {memory} {name} = {valid}"),
            EVALUATE,
        );
    }
    out.push_str("\nend Check\n");
    out
}

#[test]
fn lean_fixture_witnesses_have_the_stated_rust_row_outcomes() {
    let relation = relation();
    let rows = relation.r1cs().catalog().rows();
    for case in witness_cases() {
        let z = assignment(case.name);
        assert_eq!(holds_constant_one(&relation, &z), case.constant_one, "{}", case.name);
        let expected = case
            .failing_rows
            .first()
            .map_or(Ok(()), |&row| Err(R1csCheckError::Row { row }));
        assert_eq!(relation.r1cs().check_rows(&z), expected, "{}", case.name);
        assert_eq!(exported_failing_rows(&relation, &z), case.failing_rows, "{}", case.name);
        let label = case
            .failing_rows
            .first()
            .map(|&row| rows[row].tag().label());
        assert_eq!(label, case.failing_label, "{}", case.name);
    }
}

#[test]
fn zero_test_rejections_fall_in_the_zero_test_gadget_rows() {
    let relation = relation();
    let occurrences = relation.r1cs().catalog().gadget_occurrences();
    let zero_test = occurrences
        .iter()
        .find(|occurrence| matches!(occurrence.descriptor(), GadgetDescriptor::ZeroTest { .. }))
        .unwrap();
    assert_eq!(zero_test.row_range(), &(0..2));
    for name in ["zeroTestInverseWrong", "zeroTestFlagWrong"] {
        let row = first_failing_row(&relation, &assignment(name)).unwrap();
        assert!(zero_test.row_range().contains(&row), "{name}");
    }
    for name in ["booleanViolated", "boundaryViolated"] {
        let row = first_failing_row(&relation, &assignment(name)).unwrap();
        assert!(!zero_test.row_range().contains(&row), "{name}");
    }
}

#[test]
fn lean_fixture_runs_have_the_stated_rust_continuity_and_memory_outcomes() {
    let relation = relation();
    for case in run_cases() {
        let outcome = run(&relation, &case);
        assert!(outcome.satisfied, "{}", case.name);
        assert_eq!(outcome.continuity, case.continuity, "{}", case.name);
        assert_eq!(outcome.replay, case.replay, "{}", case.name);
    }
}

#[test]
fn accepted_run_links_state_and_writes_the_final_cell() {
    let relation = relation();
    let (memory, continuity) = catalogs(&relation);
    let run_named = |name| {
        let cases = run_cases();
        run(&relation, cases.iter().find(|case| case.name == name).unwrap())
    };
    let accepted = run_named("acceptedRun");
    let link = continuity.links().next().unwrap();
    assert_eq!(
        accepted.rows[0][link.previous_step_column],
        accepted.rows[1][link.next_step_column]
    );
    let written = accepted.rows[0][memory.entries()[0].ports[0].value_column];
    assert!(matches!(
        run_named("finalCellProbeRun").replay,
        Err(MemoryCheckError::ReadModifyWriteMismatch { expected, row: 2, .. }) if F::from_u32(expected) == written
    ));
}

#[test]
fn exports_tagged_rows_field_values_memory_ports_and_carry() {
    let modules = fixture();
    let source = |file: &str| &modules[Path::new(file)];
    assert!(source("test_fixture.lean").contains("constraints := [rows0, rows1].flatten"));
    assert!(source("test_fixture/rows0.lean").contains("18446744073709551556"));
    assert!(source("test_fixture/rows0.lean").contains(r#"a \"quote\"\n"#));
    assert!(source("test_fixture/memories0.lean")
        .contains(r#"("77", ⟨0, .ram, [⟨[0], 2, .write (some 1), .«unless» 4⟩]⟩)"#));
    assert!(source("test_fixture/groups0.lean").contains("[(2, 1)]"));
}

#[test]
fn committed_lean_fixture_matches_export() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../lean/tests");
    let expected = fixture();
    if std::env::var_os("UPDATE_LEAN_FIXTURE").is_some() {
        let dir = root.join("test_fixture");
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        for (path, source) in &expected {
            let file = root.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, source).unwrap();
        }
    }
    let mut actual = BTreeMap::new();
    let root_file = PathBuf::from("test_fixture.lean");
    actual.insert(root_file.clone(), fs::read_to_string(root.join(&root_file)).unwrap());
    for entry in fs::read_dir(root.join("test_fixture")).unwrap() {
        let path = entry.unwrap().path();
        let rel = path.strip_prefix(&root).unwrap().to_path_buf();
        actual.insert(rel, fs::read_to_string(&path).unwrap());
    }
    assert_eq!(actual, expected);
}

#[test]
fn committed_lean_outcomes_match_rust_checks() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../lean/tests/Check/Outcomes.lean");
    let expected = lean_outcomes();
    if std::env::var_os("UPDATE_LEAN_FIXTURE").is_some() {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, &expected).unwrap();
    }
    assert_eq!(fs::read_to_string(&file).unwrap(), expected);
}
