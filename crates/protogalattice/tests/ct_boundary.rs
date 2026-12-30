//! The constant-time boundary as a failing test, keyed to `Reason`.
//!
//! `Secret<T>` makes variable-time code unreachable from secret data except through `declassify`
//! (crate-private, naming a `Reason`) and `expose` (visible only in `crate::backend::inputs`). This test
//! reads the crate's sources and fails if either appears anywhere but the reviewed sites below, if a
//! `Reason` variant has no reviewed site, or if `bool::from` turns a `Choice` into a branchable
//! bool outside the verdicts. A new crossing therefore needs an edit here, in review.
//! `src/tests/` is skipped: tests declassify to compare with the vectors.

use std::fs;
use std::path::{Path, PathBuf};

/// Every `declassify(Reason::…)` call: (reason, file under `src/`, enclosing function). The prover
/// (DR-027's body on DR-030's lane cube) crosses twice, once per message: the readings' values
/// before `λ⃗`, then the stacked claims, both linear in the claims, which stay secret. A sum-check
/// round's evaluations cross as its coefficients, the step's and the compression's fresh
/// sum-check's. The compression names each claim's values from the claims at its point, which
/// cross there (`claim::at_zero`), and its witnesses, `U_n`'s and the last fresh instance's, cross
/// as it writes them into `W` for Akita (`prover::commit`), or into the GPU's cells of `W`
/// (`GpuWitness::gather`). The fresh commitment, the public
/// state, a run's witness written out for storage, and a run's witness moved into an IVC's final
/// proof, which v1 reveals (DR-002), cross in `prover/mod.rs` (`LaneRunState::into_rings`). The IVC crosses at the application's next state, in the block's
/// run. Each kind of application block reveals one bit, whether its rows hold.
const DECLASSIFY: &[(&str, &str, &str)] = &[
    ("Claims", "compress/claim.rs", "at_zero"),
    ("Claims", "prover/step.rs", "prove_on"),
    ("Claims", "prover/step.rs", "prove_on"),
    ("Commitment", "prover/mod.rs", "commitment"),
    ("Export", "compress/gpu_witness/cuda.rs", "gather"),
    ("Export", "compress/prover.rs", "commit"),
    ("Export", "lifecycle/run/checkpoint.rs", "checkpoint"),
    ("Export", "lifecycle/run/checkpoint.rs", "checkpoint"),
    ("Export", "prover/mod.rs", "export_witness"),
    ("Export", "prover/mod.rs", "into_rings"),
    ("NextState", "lifecycle/run.rs", "run_block"),
    ("PublicState", "prover/mod.rs", "public_columns"),
    ("RoundMessage", "prover/direct/mod.rs", "batched_sumcheck"),
    ("RoundMessage", "prover/rounds.rs", "coefficients"),
    ("Satisfied", "circuit/builder.rs", "execute"),
    ("Verdict", "backend/inputs/secret.rs", "verdict"),
];

/// Every `.expose()` call: the device-upload staging points of the backend SPI, `Upload::stage` and
/// `LaneInputs::stage_assignment`.
const EXPOSE: &[(&str, &str)] = &[("backend/inputs/mod.rs", "stage"), ("backend/inputs/mod.rs", "stage_assignment")];

/// Every `bool::from(` call: the one-bit verdicts, the final check's and each application's
/// `execute`'s.
const BOOL_FROM: &[(&str, &str)] = &[("backend/inputs/secret.rs", "verdict"), ("circuit/builder.rs", "execute")];

fn src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "tests") {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The name of the nearest `fn` at or above line `at` (comments skipped).
fn enclosing_fn(lines: &[&str], at: usize) -> String {
    for line in lines[..=at].iter().rev() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;
        }
        if let Some(i) = code.find("fn ") {
            let name: String = code[i + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if !name.is_empty() {
                return name;
            }
        }
    }
    panic!("no enclosing fn")
}

/// Every `(file, fn, rest-of-line-after-needle)` for lines containing `needle`, skipping comments
/// and definitions.
fn sites(needle: &str) -> Vec<(String, String, String)> {
    let mut files = Vec::new();
    rust_files(&src(), &mut files);
    let mut out = Vec::new();
    for path in files {
        let text = fs::read_to_string(&path).unwrap();
        let rel = path.strip_prefix(src()).unwrap().to_string_lossy().replace('\\', "/");
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") || code.contains("fn declassify") || code.contains("fn expose") {
                continue;
            }
            let mut rest = *line;
            while let Some(j) = rest.find(needle) {
                rest = &rest[j + needle.len()..];
                out.push((rel.clone(), enclosing_fn(&lines, i), rest.to_owned()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn only_the_backend_imports_cpu_kernels() {
    let root = src();
    let backend = root.join("backend");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    for file in files.into_iter().filter(|file| !file.starts_with(&backend)) {
        let text = fs::read_to_string(&file).unwrap();
        for name in ["pgl_arm64", "pgl_x86"] {
            let used = text.lines().any(|line| !line.trim_start().starts_with("//") && line.contains(name));
            assert!(!used, "{} references {name} outside the backend", file.display());
        }
    }
}

#[test]
fn declassify_only_at_reviewed_sites() {
    let mut found: Vec<(String, String, String)> = sites("declassify(")
        .into_iter()
        .map(|(file, f, rest)| {
            let reason = rest.strip_prefix("Reason::").unwrap_or_else(|| panic!("{file}::{f}: declassify must name its Reason literally"));
            let reason: String = reason.chars().take_while(|c| c.is_alphanumeric()).collect();
            (reason, file, f)
        })
        .collect();
    found.sort();
    let mut allowed: Vec<(String, String, String)> = DECLASSIFY.iter().map(|(r, f, n)| (r.to_string(), f.to_string(), n.to_string())).collect();
    allowed.sort();
    assert_eq!(found, allowed, "declassify call sites changed: review the crossing, then update DECLASSIFY");
}

#[test]
fn every_reason_has_a_reviewed_site() {
    let text = fs::read_to_string(src().join("backend/inputs/secret.rs")).unwrap();
    let body = &text[text.find("pub(crate) enum Reason {").expect("the Reason enum")..];
    let body = &body[..body.find("\n}").unwrap()];
    let variants: Vec<&str> = body
        .lines()
        .skip(1)
        .map(str::trim)
        .filter(|l| !l.starts_with("//") && !l.is_empty())
        .map(|l| l.trim_end_matches(','))
        .collect();
    for v in &variants {
        assert!(DECLASSIFY.iter().any(|(r, _, _)| r == v), "Reason::{v} has no reviewed site");
    }
    for (r, _, _) in DECLASSIFY {
        assert!(variants.contains(r), "DECLASSIFY names Reason::{r}, which does not exist");
    }
}

#[test]
fn expose_only_where_a_device_upload_is_staged() {
    let found: Vec<(String, String)> = sites(".expose()").into_iter().map(|(file, f, _)| (file, f)).collect();
    let mut allowed: Vec<(String, String)> = EXPOSE.iter().map(|(f, n)| (f.to_string(), n.to_string())).collect();
    allowed.sort();
    assert_eq!(found, allowed, "expose call sites changed (never in backend/cpu.rs or protocol code)");
}

#[test]
fn bool_from_choice_only_in_the_verdict() {
    let found: Vec<(String, String)> = sites("bool::from(").into_iter().map(|(file, f, _)| (file, f)).collect();
    let mut allowed: Vec<(String, String)> = BOOL_FROM.iter().map(|(f, n)| (f.to_string(), n.to_string())).collect();
    allowed.sort();
    assert_eq!(found, allowed);
}
