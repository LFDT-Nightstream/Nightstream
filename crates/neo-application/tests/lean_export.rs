use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use neo_application::{
    export_lean, ApplicationRelation, ColumnFamilySpec, ColumnRegistry, ColumnWidth, ConstraintTag, ContinuityCatalog,
    ContinuityGroup, ContinuityLink, MemoryCatalog, MemoryKind, MemoryPortActivation, MemoryPortKind, MemoryPortSpec,
    MemorySpec, R1csBuilder, ZeroTest,
};
use neo_math::F;
use p3_field::PrimeCharacteristicRing;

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
#[ignore = "requires the pinned Lean toolchain"]
fn lean_compiles_exported_circuit() {
    let package = tempfile::tempdir().unwrap();
    let root = package.path();
    for (path, source) in fixture() {
        let file = root.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, source).unwrap();
    }

    let fprime = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime")
        .canonicalize()
        .unwrap();
    let config = format!(
        r#"name = "consumer"
packagesDir = {}
[[require]]
name = "nightstream_fprime"
path = {}
[[lean_lib]]
name = "Check"
[[lean_lib]]
name = "test_fixture"
"#,
        serde_json::to_string(&fprime.join(".lake/packages")).unwrap(),
        serde_json::to_string(&fprime).unwrap(),
    );
    fs::write(root.join("lakefile.toml"), config).unwrap();
    fs::copy(fprime.join("lean-toolchain"), root.join("lean-toolchain")).unwrap();
    fs::write(root.join("Check.lean"), include_str!("fixtures/lean_export/Check.lean")).unwrap();
    let status = Command::new("bash")
        .arg(fprime.join("scripts/validate.sh"))
        .args(["lean-executable", "lake", "-d"])
        .arg(root)
        .args(["build", "--wfail", "Check"])
        .env("MATHLIB_NO_CACHE_ON_UPDATE", "1")
        .env("LEAN_TIMEOUT_SECONDS", "300")
        .status()
        .unwrap();
    assert!(status.success(), "building the exported Lean circuit failed: {status}");
}
