//! # Test vectors as raw values, with provenance
//!
//! Reads `vectors/<family>/<file>.json` (schemas: `vectors/README.md`), and the step circuit's
//! and the memory block's packages (`vectors/lane_package/`, `vectors/memory_package/`) as their
//! metadata and their decompressed files. It hands back
//! decimal strings as `u64` words, ring elements as `[u64; 64]`, E elements as `[u64; 2]`, C
//! challenges and centred values as `[i64; 64]`, a layout's lanes as `(k, t)`, and hex as bytes. It checks nothing about canonicity:
//! decode-reject cases hold words ≥ q on purpose, and each test converts raw words into its own
//! crate's types (where `Fq::from_canonical` is the gate).
//!
//! **Provenance.** Every `load` first checks the file's SHA-256 against `vectors/MANIFEST.sha256`
//! (written by `vectors/manifest.py`). A file missing from the manifest, or with another hash, is
//! a test failure naming the file: a stale or hand-edited vector cannot pass silently.
//!
//! `PGL_VECTORS` overrides the directory. The default is the repository's `vectors/`: the nearest
//! `vectors/MANIFEST.sha256` at or above the crate being run, from the `CARGO_MANIFEST_DIR` that
//! cargo sets when it runs a test or a binary (`<repo>/crates/<crate>`, or `<repo>/fuzz` under
//! `cargo run` and `cargo fuzz`). This crate's own `CARGO_MANIFEST_DIR`, fixed when it was
//! compiled, is only the fallback: a build reused from another checkout, as CI's shared cache
//! does, would otherwise read that checkout's vectors.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

pub use serde_json::Value;
use sha2::{Digest, Sha256};

/// The ring degree of every vector file (`N` in their headers).
pub const N: usize = 64;

/// The golden circuit and its setup, `golden/poseidon2/`. Read with [`load_in`].
pub const GOLDEN: &str = "golden/poseidon2";

/// The golden circuit, which [`LANE_GOLDEN`]'s run proves.
pub const GOLDEN_CIRCUIT: &str = "golden/poseidon2/circuit.json";

/// v1's step, DR-030's on the lane cube (unit H3): its tags, transcripts, steps and rejections in
/// `lane_fs/`, its runs in `lane_run/`, and the golden run in `lane_golden/poseidon2/`. Read with
/// [`load_in`].
pub const LANE_FS: &str = "lane_fs";
pub const LANE_RUN: &str = "lane_run";
pub const LANE_GOLDEN: &str = "lane_golden/poseidon2";

/// One JSON file: its header fields and its cases.
pub struct VectorFile {
    pub header: Value,
    pub cases: Vec<Case>,
}

/// One case object.
pub struct Case(pub Value);

/// A case's application (`app`), as raw words: each test crate turns it into its own `Ccs`.
pub struct RawApp {
    pub rows: usize,
    pub cols: usize,
    pub matrices: Vec<Vec<RawCell>>,
    pub terms: Vec<RawTerm>,
    /// DR-014's state width, `0` when the application has no `w`.
    pub w: usize,
}

/// One matrix cell, `val` as a raw word.
pub struct RawCell {
    pub row: u32,
    pub col: u32,
    pub val: u64,
}

/// One term `(c_j, S_j)`, `coeff` as a raw word.
pub struct RawTerm {
    pub coeff: u64,
    pub mats: Vec<u32>,
}

pub fn vectors_dir() -> PathBuf {
    std::env::var_os("PGL_VECTORS").map(PathBuf::from).unwrap_or_else(|| {
        let crate_dir = std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")), PathBuf::from);
        crate_dir
            .ancestors()
            .map(|dir| dir.join("vectors"))
            .find(|vectors| vectors.join("MANIFEST.sha256").is_file())
            .unwrap_or_else(|| panic!("no vectors/MANIFEST.sha256 at or above {}", crate_dir.display()))
    })
}

/// `MANIFEST.sha256`: `<hex sha256>  <relative path>` per line.
fn manifest() -> &'static HashMap<String, String> {
    static MANIFEST: OnceLock<HashMap<String, String>> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let path = vectors_dir().join("MANIFEST.sha256");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let (hash, file) = l.split_once(char::is_whitespace).unwrap_or_else(|| panic!("bad manifest line: {l}"));
                (file.trim().to_owned(), hash.to_ascii_lowercase())
            })
            .collect()
    })
}

/// The SHA-256 of `bytes` in lowercase hex, as `MANIFEST.sha256` writes it.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// `rel`'s bytes, after checking them against the manifest. Panics with the path on any error.
fn read_pinned(rel: &str) -> Vec<u8> {
    let path = vectors_dir().join(rel);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let pinned = manifest().get(rel).unwrap_or_else(|| panic!("{rel} is not in MANIFEST.sha256"));
    let actual = sha256_hex(&bytes);
    assert_eq!(&actual, pinned, "{rel}: SHA-256 differs from MANIFEST.sha256 (regenerate with manifest.py?)");
    bytes
}

/// Load `rel` (for example `"lane_fs/transcript.json"`) after checking it against the manifest. Panics with
/// the path on any error.
pub fn load(rel: &str) -> VectorFile {
    let path = vectors_dir().join(rel);
    let mut v: Value = serde_json::from_slice(&read_pinned(rel)).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cases = match v.get_mut("cases").map(Value::take) {
        Some(Value::Array(cs)) => cs.into_iter().map(Case).collect(),
        _ => panic!("{}: no `cases` array", path.display()),
    };
    VectorFile { header: v, cases }
}

/// A pinned JSON file with no cases, such as `poseidon2/v1.json`.
pub fn load_json(rel: &str) -> Value {
    serde_json::from_slice(&read_pinned(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// [`load`] of `file` in `family` (one of the constants above).
pub fn load_in(family: &str, file: &str) -> VectorFile {
    load(&format!("{family}/{file}"))
}

/// `F'` on the lane cube at v1, in one slot (DR-030, unit H4): its metadata,
/// `lane_package/fprime_v1.json`. Its files are read with [`package_file`].
pub fn lane_package_meta() -> Value {
    serde_json::from_slice(&read_pinned("lane_package/fprime_v1.json")).expect("lane_package/fprime_v1.json is JSON")
}

/// DR-029's memory block of the first test plan and its golden segment, `memory_package/memory_v1.json`.
/// Its files are read with [`package_file`].
pub fn memory_package_meta() -> Value {
    serde_json::from_slice(&read_pinned("memory_package/memory_v1.json")).expect("memory_package/memory_v1.json is JSON")
}

/// A list of decimal words in the metadata's golden assembly (`z0`, `z1`, `h_in`, `x`, `key`).
pub fn golden_words(meta: &Value, key: &str) -> Vec<u64> {
    meta["golden"][key].as_array().unwrap_or_else(|| panic!("the golden assembly has no `{key}` list")).iter().map(word).collect()
}

/// The package file the metadata names `name` (`"ccs"`, `"witness"`, `"reference"` or
/// `"assignment"`), decompressed: 8-byte little-endian words. It is in the directory the
/// metadata's schema names, `pgl-vectors/<dir>/…`: `lane_package` or
/// `memory_package`.
pub fn package_file(meta: &Value, name: &str) -> Vec<u8> {
    let file = meta["files"][name].as_str().unwrap_or_else(|| panic!("the metadata names no `{name}` file"));
    let dir = meta["schema"].as_str().and_then(|s| s.split('/').nth(1)).expect("the metadata's schema names its directory");
    let xz = read_pinned(&format!("{dir}/{file}"));
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &xz[..], &mut out).unwrap_or_else(|e| panic!("{dir}/{file}: {e:?}"));
    out
}

/// A circuit's package as `Package::from_bytes` takes it: the CCS's and the witness program's
/// bytes, decompressed, and the circuit's input columns.
pub fn circuit_files(meta: &Value) -> (Vec<u8>, Vec<u8>, usize) {
    let inputs = meta["circuit_inputs"].as_u64().expect("the metadata's circuit_inputs") as usize;
    (package_file(meta, "ccs"), package_file(meta, "witness"), inputs)
}

fn word(v: &Value) -> u64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|e| panic!("{s}: {e}")),
        Value::Number(n) => n.as_u64().expect("a non-negative integer"),
        _ => panic!("not a word: {v}"),
    }
}

impl Case {
    fn get(&self, key: &str) -> &Value {
        self.0.get(key).unwrap_or_else(|| panic!("missing key `{key}`"))
    }
    pub fn has(&self, key: &str) -> bool {
        self.0.get(key).is_some_and(|v| !v.is_null())
    }
    pub fn str(&self, key: &str) -> &str {
        self.get(key).as_str().expect("a string")
    }
    pub fn bool(&self, key: &str) -> bool {
        self.get(key).as_bool().expect("a bool")
    }
    pub fn u64(&self, key: &str) -> u64 {
        word(self.get(key))
    }
    pub fn words(&self, key: &str) -> Vec<u64> {
        self.get(key).as_array().expect("an array").iter().map(word).collect()
    }
    pub fn word_lists(&self, key: &str) -> Vec<Vec<u64>> {
        let lists = self.get(key).as_array().expect("an array");
        lists.iter().map(|l| l.as_array().expect("an array").iter().map(word).collect()).collect()
    }
    pub fn hex(&self, key: &str) -> Vec<u8> {
        let s = self.str(key);
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
    }
    pub fn ring(&self, key: &str) -> [u64; N] {
        ring_of(self.get(key))
    }
    /// A list of ring elements; a list of lists (a κ × m key) is flattened row-major.
    pub fn rings(&self, key: &str) -> Vec<[u64; N]> {
        let mut out = Vec::new();
        flatten_rings(self.get(key), &mut out);
        out
    }
    pub fn e(&self, key: &str) -> [u64; 2] {
        e_of(self.get(key))
    }
    pub fn es(&self, key: &str) -> Vec<[u64; 2]> {
        self.get(key).as_array().expect("an array").iter().map(e_of).collect()
    }
    /// A list of lists of E elements (a lane accumulator's `K`, `s` vectors of 64).
    pub fn e_lists(&self, key: &str) -> Vec<Vec<[u64; 2]>> {
        self.get(key).as_array().expect("an array").iter().map(|l| l.as_array().expect("an array").iter().map(e_of).collect()).collect()
    }
    /// A layout (`layout`, DR-030): for each column, its digits' lanes `[k, t]`, coefficient `t` of
    /// element `k`, digit 0 first.
    pub fn layout(&self, key: &str) -> Vec<Vec<(u32, u32)>> {
        let lane = |v: &Value| {
            let a = v.as_array().expect("a lane [k, t]");
            (word(&a[0]) as u32, word(&a[1]) as u32)
        };
        self.get(key).as_array().expect("an array").iter().map(|c| c.as_array().expect("a column's lanes").iter().map(lane).collect()).collect()
    }
    pub fn challenge(&self, key: &str) -> [i64; N] {
        let a = self.get(key).as_array().expect("an array");
        std::array::from_fn(|i| a[i].as_i64().expect("a centred integer"))
    }
    /// The application under `key` (`{rows, cols, matrices: [[{row, col, val}]], terms}`, and `w`
    /// when its state width is not 0).
    pub fn app(&self, key: &str) -> RawApp {
        let app = self.sub(key);
        let cell = |c: &Value| {
            let c = Case(c.clone());
            RawCell { row: c.u64("row") as u32, col: c.u64("col") as u32, val: c.u64("val") }
        };
        let matrices = app.get("matrices").as_array().expect("matrices").iter().map(|m| m.as_array().expect("cells").iter().map(cell).collect()).collect();
        let terms = app.list("terms").iter().map(|t| RawTerm { coeff: t.u64("coeff"), mats: t.words("mats").into_iter().map(|l| l as u32).collect() }).collect();
        let w = if app.has("w") { app.u64("w") as usize } else { 0 };
        RawApp { rows: app.u64("rows") as usize, cols: app.u64("cols") as usize, matrices, terms, w }
    }
    pub fn sub(&self, key: &str) -> Case {
        Case(self.get(key).clone())
    }
    pub fn list(&self, key: &str) -> Vec<Case> {
        self.get(key).as_array().expect("an array").iter().cloned().map(Case).collect()
    }
}

fn ring_of(v: &Value) -> [u64; N] {
    let a = v.as_array().expect("a ring element");
    assert_eq!(a.len(), N, "a ring element has {N} coefficients");
    std::array::from_fn(|i| word(&a[i]))
}

/// A ring element is an array of 64 scalars; anything else is a list to descend into.
fn flatten_rings(v: &Value, out: &mut Vec<[u64; N]>) {
    let a = v.as_array().expect("an array");
    if a.len() == N && a.iter().all(|x| !x.is_array()) {
        out.push(ring_of(v));
    } else {
        a.iter().for_each(|x| flatten_rings(x, out));
    }
}

fn e_of(v: &Value) -> [u64; 2] {
    let a = v.as_array().expect("an element of E");
    [word(&a[0]), word(&a[1])]
}
