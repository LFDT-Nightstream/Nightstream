use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use pgl_application::{
    export_lean, ApplicationRelation, ColumnFamilySpec, ColumnRegistry, ColumnWidth, ConstraintTag, ContinuityCatalog,
    ContinuityGroup, ContinuityLink, MemoryCatalog, MemoryKind, MemoryPortActivation, MemoryPortKind, MemoryPortSpec,
    MemorySpec, R1csBuilder, ZeroTest,
};
use pgl_application::{FieldOps, F};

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
    let mut tagged = builder.tagged(ConstraintTag::new("a \"quote\"\n", ()));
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
        .tagged(ConstraintTag::new("boundary", ()))
        .push_boolean(1);
    ApplicationRelation::new(builder.build(&columns).unwrap(), columns).unwrap()
}

fn catalogs(relation: &ApplicationRelation<()>) -> (MemoryCatalog<usize>, ContinuityCatalog) {
    let memory = MemoryCatalog::new(
        [MemorySpec {
            id: 77,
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

#[test]
fn lean_fixture_witness_satisfies_rust_rows() {
    let witness = [F::ONE, F::ONE, F::ZERO, F::NEG_ONE, F::ZERO];
    relation().r1cs().check_rows(&witness).unwrap();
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
