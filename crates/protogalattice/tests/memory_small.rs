//! DR-030's unit H7b2: Lean's memory block at Starstream's Small segment, which
//! `pgl-memory-package small 47 DIR` writes (`Implementation/Export/Circuits/MemoryPackageVectors.lean`) with the free
//! application of 47 state words. It loads as a `LeanBlock` with well-formed cells, its words,
//! columns and rows are its metadata's and the Lean census's (`formal/scripts/memory_census.lean`),
//! and the metadata's regions tile the words and its span runs the block's own columns.
//!
//! Unit U5: on H7a's Small export, the one segment of the create transaction's `Utxo(0)` run
//! (`create/<run>/segment0/`, the run named in `create/transaction.json`), with its memory trace,
//! program images and states, the honest prover's words (`HonestRun`) make every row of the block
//! hold, the block's `z_{i+1}` is the digest of the output state and the run's carry, the run's
//! claim passes `claim_checks`, and the difference words and the final timestamp are the export's.
//! A changed write fails a row.
//!
//! The vector guide names the current Small package for the block census and the matching
//! 672-row package for the H7a replay (`vectors/README.md`, memory package).

use std::path::{Path, PathBuf};
use std::time::Instant;

use pgl_testvec::Value;
use protogalattice::{AppShape, Fq, HonestRun, LeanBlock, MemoryClaim, MemoryGeometry, MemoryPlan, MemoryStep, OpSlot, PackageError, ScanSlot, Span, StepRecords, claim_checks, state_digest};

/// The Lean census of Small with 47 state words: the block's own columns, the census's and the 94
/// state words, and its rows (`memory_census.lean`, DR-033's three copies).
const CENSUS: (usize, usize) = (1_723_175, 1_751_730);

fn num(v: &Value) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("{v} is not a count")) as usize
}

/// The runs `[(name, start, len)]` under `key`, as the metadata lists regions and spans.
fn runs(meta: &Value, key: &str, name: &str) -> Vec<(String, usize, usize)> {
    let list = meta[key].as_array().unwrap_or_else(|| panic!("no `{key}` list"));
    list.iter().map(|r| (r[name].as_str().expect("a run's name").to_owned(), num(&r["start"]), num(&r["len"]))).collect()
}

/// Do the runs follow each other from `from` and end at `to`?
fn tile(rs: &[(String, usize, usize)], from: usize, to: usize) -> bool {
    rs.iter().try_fold(from, |at, &(_, start, len)| (at == start).then_some(start + len)) == Some(to)
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn json(dir: &Path, name: &str) -> Value {
    String::from_utf8(read(dir, name)).expect("UTF-8").parse().unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The metadata's geometry.
fn geometry(meta: &Value) -> MemoryGeometry {
    let lean = |k: &str| num(&meta["geometry"][k]);
    MemoryGeometry { r: lean("r"), mu: lean("mu"), w_ts: lean("w_ts"), b_ops: lean("b_ops"), b_scan: lean("b_scan"), n: lean("n"), s_max: lean("s_max") }
}

/// The block's words, its `layout.steps`' (`Words.chainCount`): a segment's `N`, one step at Small.
fn block_words(meta: &Value) -> usize {
    geometry(meta).block_words(AppShape { width: num(&meta["layout"]["app_width"]), aux: num(&meta["layout"]["app_aux"]) }, num(&meta["layout"]["steps"]))
}

/// Lean's Small block from `PGL_MEMORY_SMALL`, with its metadata.
fn small() -> (Value, LeanBlock) {
    let dir = PathBuf::from(std::env::var("PGL_MEMORY_SMALL").expect("PGL_MEMORY_SMALL names the block's directory"));
    let meta = json(&dir, "memory_small.json");
    let file = |key: &str| read(&dir, meta["files"][key].as_str().unwrap_or_else(|| panic!("no `files.{key}`")));
    let span = |name: &str| match name {
        "lane" => Span::Lane,
        "field" => Span::Field,
        other => panic!("a span of `{other}`"),
    };
    let spans: Vec<(Span, usize)> = runs(&meta, "spans", "span").iter().map(|(name, _, len)| (span(name), *len)).collect();
    let block = LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), block_words(&meta), &spans).expect("the Small block loads");
    (meta, block)
}

#[test]
#[ignore = "reads Lean's Small block from the directory PGL_MEMORY_SMALL names"]
fn memory_small_is_leans() {
    let (meta, block) = small();
    let words = num(&meta["layout"]["count"]);
    assert_eq!(geometry(&meta), MemoryGeometry { r: 13, mu: 10, w_ts: 17, b_ops: 4096, b_scan: 9216, n: 1, s_max: 19 });
    assert_eq!(block_words(&meta), words);
    let b = &meta["block"];
    let (own, rows, width) = (num(&b["own_columns"]), num(&b["used_rows"]), num(&b["width"]));
    assert_eq!((block.state_width(), block.words(), block.columns()), (4, words, width), "the block's states, words and columns");
    assert_eq!(width, 9 + own, "1, the states and the own columns");
    assert_eq!(1usize << block.ccs().summary().log_size(), num(&b["size"]), "the block's size");

    // Each matrix's cells in row order, columns increasing in a row, none zero, each on a column of
    // the block and a used row, and the last row used.
    let mut used = 0;
    for (l, cells) in block.ccs().matrices().iter().enumerate() {
        assert!(cells.windows(2).all(|p| (p[0].row, p[0].col) < (p[1].row, p[1].col)), "matrix {l}'s cells in order");
        for c in cells {
            assert!(c.val != Fq::ZERO && (c.col as usize) < width && (c.row as usize) < rows, "matrix {l}'s cell {c:?}");
            used = used.max(c.row as usize + 1);
        }
    }
    assert_eq!(used, rows, "the rows used");
    assert_eq!((own, rows), CENSUS, "the census's own columns and rows");

    let sum = |key: &str| meta["checks"][key].as_array().expect("the checks' sizes").iter().map(num).sum::<usize>();
    assert_eq!((words + sum("columns"), sum("rows")), (own, rows), "the words and the checks' columns, and the checks' rows");
    let regions = runs(&meta, "regions", "name");
    assert!(tile(&regions, 0, words), "the regions tile the words");
    let spans = runs(&meta, "spans", "span");
    assert!(tile(&spans, 9, width), "the span runs tile the own columns");
    let at = |name: &str| regions.iter().find(|r| r.0 == name).unwrap_or_else(|| panic!("no region `{name}`"));
    let (ops, seg) = (at("ops"), at("seg_bits"));
    let lanes: Vec<_> = spans.iter().filter(|s| s.0 == "lane").map(|s| (s.1, s.2)).collect();
    assert_eq!(lanes, [(9 + ops.1, seg.1 + seg.2 - ops.1)], "one lane run, the words from the slots to the segment bits");
    assert!(spans.iter().all(|s| s.0 == "lane" || s.0 == "field"), "two spans");
}

/// A binary file of the export's, little-endian words.
fn words(dir: &Path, name: &str) -> Vec<u64> {
    read(dir, name).as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect()
}

fn field(v: &Value) -> Vec<Fq> {
    v.as_array().expect("words").iter().map(|w| w.as_u64().and_then(Fq::from_canonical).expect("a canonical word")).collect()
}

/// The check a row of the block belongs to, by the checks' rows in order (`MemoryApp.checks`).
fn check_of(meta: &Value, row: usize) -> &'static str {
    let names = ["state in", "state out", "ops chain", "IS chain", "FS chain", "eta", "rows"];
    let mut end = 0;
    for (name, n) in names.into_iter().zip(meta["checks"]["rows"].as_array().expect("the checks' rows")) {
        end += num(n);
        if row < end {
            return name;
        }
    }
    "past the checks"
}

#[test]
#[ignore = "reads Lean's Small block (PGL_MEMORY_SMALL) and H7a's export (PGL_STARSTREAM_EXPORT)"]
fn memory_small_rows_hold() {
    let create = PathBuf::from(std::env::var("PGL_STARSTREAM_EXPORT").expect("PGL_STARSTREAM_EXPORT names H7a's export")).join("create");
    let tx = json(&create, "transaction.json");
    let run = tx["runs"].as_array().expect("the transaction's runs").iter().find(|r| r["extra"]["coroutine"].as_str() == Some("Utxo(0)")).expect("the create's Utxo(0) run");
    assert_eq!(num(&run["segments"]), 1, "one Small segment");
    let export = create.join(run["name"].as_str().expect("the run's name")).join("segment0");
    let t = Instant::now();
    let (meta, block) = small();
    println!("the Small block loads: {:.2} s", t.elapsed().as_secs_f64());
    let trace = json(&export, "meta.json");
    let g = |k: &str| num(&trace["geometry"][k]);
    let geometry = MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") };
    assert_eq!(geometry, self::geometry(&meta), "the export's geometry is the block's");
    assert_eq!(geometry.memory_count(), num(&meta["layout"]["memory_count"]), "Lean's memory words");

    // The memory trace (H7a's FORMAT.md): each slot's pad, is_write, is_ram, addr, vr, vw, rt and
    // diff; each scan slot's initial value and stamp, then its final value and stamp; the images.
    let images: Vec<u32> = words(&export, "program_images.bin").into_iter().map(|w| u32::try_from(w).expect("a 32-bit word")).collect();
    let (rom, ram) = images.split_at(1 << geometry.r);
    let ports = words(&export, "mem_ports.bin");
    let scans = words(&export, "mem_scan.bin");
    let ops: Vec<OpSlot> = ports.as_chunks::<8>().0.iter().map(|&[pad, w, ram, addr, vr, vw, rt, _]| OpSlot { pad: pad == 1, is_write: w == 1, is_ram: ram == 1, addr, vr, vw, rt }).collect();
    let initial: Vec<ScanSlot> = scans.as_chunks::<4>().0.iter().map(|s| ScanSlot { value: s[0], stamp: s[1] }).collect();
    let final_: Vec<ScanSlot> = scans.as_chunks::<4>().0.iter().map(|s| ScanSlot { value: s[2], stamp: s[3] }).collect();
    let step = &trace["run"]["steps"][0];
    let (app_in, app_out) = (field(&step["app_in"]), field(&step["app_out"]));

    let t = Instant::now();
    let plan = MemoryPlan::new(geometry, rom.to_vec(), ram.to_vec()).expect("the Small plan");
    let records = StepRecords::<Fq>::encode(&geometry, &ops, &initial, &final_).expect("the geometry's records");
    let mut run = HonestRun::<Fq>::start(&plan);
    let ws = run.segment(&[MemoryStep { records: &records, app_in: &app_in, app_out: &app_out, aux: &[] }], 1).expect("one segment of one step").remove(0);
    println!("the honest prover's {} words: {:.3} s (measured)", ws.len(), t.elapsed().as_secs_f64());
    assert_eq!(ws.len(), block.words(), "the block's words");

    let z0 = state_digest(&app_in, &plan.start_words());
    let t = Instant::now();
    let z = match block.assignment(&z0, &ws) {
        Ok(z) => z,
        Err(PackageError::Row { row }) => panic!("row {row} fails, in the {} check", check_of(&meta, row)),
        Err(e) => panic!("{e:?}"),
    };
    println!("the block's program and every one of its {} rows: {:.2} s (measured)", num(&meta["block"]["used_rows"]), t.elapsed().as_secs_f64());
    let carry = run.carry();
    let zn = state_digest(&app_out, &carry);
    assert_eq!(z[5..9], zn, "z_(i+1), the digest of the output state and the run's carry");

    let statement = &trace["run"]["statement"];
    let claim = MemoryClaim { initial: &app_in, final_state: &app_out, final_words: &carry, segments: 1, final_ts: statement["final_ts"].as_u64().expect("final_ts"), final_root: [carry[38], carry[39], carry[40], carry[41]] };
    assert_eq!(claim_checks(&plan, 1, 1, &z0, &zn, &claim), Ok(()), "the run's claim, at the export's final timestamp");
    // Row O4 reads an active slot's difference. On a pad slot only the bits' range is checked, and
    // Lean's witness writes `wt − 1` there where the export has 0.
    let (ops_at, op_words) = (num(&meta["layout"]["ops"]), num(&meta["layout"]["op_words"]));
    let mut active = 0;
    for (j, port) in ports.as_chunks::<8>().0.iter().enumerate().filter(|(_, p)| p[0] == 0) {
        let diff = &ws[ops_at + j * op_words + op_words - geometry.w_ts..][..geometry.w_ts];
        assert_eq!(diff.iter().rev().fold(0, |acc, b| 2 * acc + b.get()), port[7], "slot {j}'s difference, the export's");
        active += 1;
    }
    assert_eq!(active, claim.final_ts, "one stamp an active slot");

    // A changed write, the words rebuilt honestly from it, fails a row.
    let mut changed = ops.clone();
    let write = changed.iter_mut().find(|s| !s.pad && s.is_write).expect("a write");
    write.vw ^= 1;
    let records = StepRecords::<Fq>::encode(&geometry, &changed, &initial, &final_).expect("the geometry's records");
    let bad = HonestRun::<Fq>::start(&plan).segment(&[MemoryStep { records: &records, app_in: &app_in, app_out: &app_out, aux: &[] }], 1).expect("one segment").remove(0);
    match block.assignment(&z0, &bad) {
        Err(PackageError::Row { row }) => assert_eq!(check_of(&meta, row), "rows", "a changed write fails the close's product equation, row {row}"),
        other => panic!("a changed write must fail a row: {other:?}"),
    }
}
