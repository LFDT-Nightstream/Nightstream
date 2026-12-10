//! DR-037's whole-run blocks and DR-038's segment close at Starstream's Small geometry with the free
//! application of 47 state words, which `pgl-memory-run step small 47 DIR 1`,
//! `pgl-memory-run close small 47 DIR` and `pgl-memory-run segment-close small 47 DIR` write
//! (`Implementation/Export/Circuits/MemoryRunVectors.lean`). Each loads as a `LeanBlock` with
//! well-formed cells, its own columns and rows are Lean's (`RunBlock.small_sized`,
//! `CloseBlock.small_sized`, `SegmentClose.small_sized`), its regions tile its words and its span
//! runs its own columns.
//!
//! On a one-step Small run that fetches from ROM, stores to RAM and loads the stored value back,
//! the honest prover's words make every row of the step block and of the close hold, and the run's
//! claim passes `whole_run_checks`. With the store's value changed and every word rebuilt from it,
//! the step block still holds and the close fails a product equation.
//!
//! On a chain of two one-step segments, the second reading back a value the first wrote, the honest
//! prover's words make every row of each step block and each segment close hold, each segment's
//! close hands its state to the next, and the chain's claim passes `segmented_checks`. With the read
//! value changed, the second segment's step still holds and its close fails.
//!
//! `PGL_MEMORY_SMALL` names the directory that holds the commands' `step/`, `close/` and
//! `segment_close/`.

use std::path::{Path, PathBuf};

use pgl_testvec::Value;
use protogalattice::{AppShape, CloseWords, FinalScan, Fq, IvcRun, LeanBlock, MemoryGeometry, MemoryPlan, OpRecords, OpSlot, PackageError, RunStep, RunWitness, RunWords, ScanSlot, SegmentRun, SegmentWitness, SegmentWords, SegmentedClaim, SegmentedReject, Span, WholeRunClaim, segmented_checks, whole_run_checks};

const SMALL: MemoryGeometry = MemoryGeometry { r: 13, mu: 10, w_ts: 17, b_ops: 4096, b_scan: 9216, n: 1, s_max: 19 };

/// Lean's own columns and rows of the step block of one step (`RunBlock.small_sized`), of the close
/// (`CloseBlock.small_sized`) and of the segment close (`SegmentClose.small_sized`).
const SIZES: [(&str, usize, usize); 3] = [("step", 583_752, 612_303), ("close", 1_142_153, 1_142_097), ("segment_close", 1_232_491, 1_232_441)];

const WIDTH: usize = 47;

fn num(v: &Value) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("{v} is not a count")) as usize
}

/// The runs `[(name, start, len)]` under `key`, as the metadata lists regions and spans.
fn runs(block: &Value, key: &str, name: &str) -> Vec<(String, usize, usize)> {
    let list = block[key].as_array().unwrap_or_else(|| panic!("no `{key}` list"));
    list.iter().map(|r| (r[name].as_str().expect("a run's name").to_owned(), num(&r["start"]), num(&r["len"]))).collect()
}

/// Do the runs follow each other from `from` and end at `to`?
fn tile(rs: &[(String, usize, usize)], from: usize, to: usize) -> bool {
    rs.iter().try_fold(from, |at, &(_, start, len)| (at == start).then_some(start + len)) == Some(to)
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{}: {e}", dir.join(name).display()))
}

fn geometry(meta: &Value) -> MemoryGeometry {
    let g = |k: &str| num(&meta["geometry"][k]);
    MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") }
}

/// The sum of a check list's sizes, or the close's one size.
fn total(v: &Value) -> usize {
    v.as_array().map_or_else(|| num(v), |sizes| sizes.iter().map(num).sum())
}

/// Lean's Small block `kind`, `step`, `close` or `segment_close`, from `PGL_MEMORY_SMALL`, with its
/// metadata.
fn small(kind: &str) -> (Value, LeanBlock) {
    let dir = PathBuf::from(std::env::var("PGL_MEMORY_SMALL").expect("PGL_MEMORY_SMALL names the Small blocks' directory")).join(kind);
    let meta: Value = String::from_utf8(read(&dir, &format!("{kind}_small.json"))).expect("UTF-8").parse().expect("JSON");
    assert_eq!(meta["schema"].as_str(), Some(format!("pgl-vectors/memory_run/{kind}/v1").as_str()), "{kind}: the schema");
    assert_eq!(geometry(&meta), SMALL, "{kind}: Small's geometry");
    let block = &meta[kind];
    let layout = &block["layout"];
    let app = AppShape { width: num(&layout["app_width"]), aux: 0 };
    assert_eq!(app.width, WIDTH, "{kind}: 47 state words");
    let words = match kind {
        "step" => {
            assert_eq!((num(&layout["steps"]), num(&layout["app_aux"])), (1, 0), "a step block of one step, no private words");
            RunWords::new(SMALL).chain_count(app, 1)
        }
        "close" => CloseWords::new(SMALL).count(WIDTH),
        _ => SegmentWords::new(SMALL).count(WIDTH),
    };
    let span = |name: &str| match name {
        "lane" => Span::Lane,
        "field" => Span::Field,
        other => panic!("a span of `{other}`"),
    };
    let spans: Vec<(Span, usize)> = runs(block, "spans", "span").iter().map(|(name, _, len)| (span(name), *len)).collect();
    let file = |key: &str| read(&dir, meta["files"][key].as_str().unwrap_or_else(|| panic!("no `files.{key}`")));
    let lean = LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), words, &spans).unwrap_or_else(|e| panic!("the Small {kind} block loads: {e:?}"));
    (meta, lean)
}

#[test]
#[ignore = "reads Lean's Small step, close and segment close blocks from the directory PGL_MEMORY_SMALL names"]
fn memory_run_small_is_leans() {
    for (kind, own_columns, used_rows) in SIZES {
        let (meta, block) = small(kind);
        let b = &meta[kind]["block"];
        let (own, rows, width) = (num(&b["own_columns"]), num(&b["used_rows"]), num(&b["width"]));
        assert_eq!((own, rows), (own_columns, used_rows), "{kind}: Lean's own columns and rows");
        assert_eq!((block.state_width(), block.columns()), (4, width), "{kind}: the block's states and columns");
        assert_eq!(width, 9 + own, "{kind}: 1, the states and the own columns");
        assert_eq!(1usize << block.ccs().summary().log_size(), num(&b["size"]), "{kind}: the block's size");

        let mut used = 0;
        for (l, cells) in block.ccs().matrices().iter().enumerate() {
            assert!(cells.windows(2).all(|p| (p[0].row, p[0].col) < (p[1].row, p[1].col)), "{kind}: matrix {l}'s cells in order");
            for c in cells {
                assert!(c.val != Fq::ZERO && (c.col as usize) < width && (c.row as usize) < rows, "{kind}: matrix {l}'s cell {c:?}");
                used = used.max(c.row as usize + 1);
            }
        }
        assert_eq!(used, rows, "{kind}: the rows used");

        let checks = &meta[kind]["checks"];
        assert_eq!((block.words() + total(&checks["columns"]), total(&checks["rows"])), (own, rows), "{kind}: the words and the checks' columns, and the checks' rows");
        let regions = runs(&meta[kind], "regions", "name");
        assert!(tile(&regions, 0, block.words()), "{kind}: the regions tile the words");
        let spans = runs(&meta[kind], "spans", "span");
        assert!(tile(&spans, 9, width), "{kind}: the span runs tile the own columns");
        let at = |name: &str| regions.iter().find(|r| r.0 == name).unwrap_or_else(|| panic!("{kind}: no region `{name}`"));
        let (first, last) = if kind == "step" { (at("ops"), at("ts_bits")) } else { (at("initial"), at("final")) };
        let lanes: Vec<_> = spans.iter().filter(|s| s.0 == "lane").map(|s| (s.1, s.2)).collect();
        assert_eq!(lanes, [(9 + first.1, last.1 + last.2 - first.1)], "{kind}: one lane run, from `{}` to `{}`", first.0, last.0);
    }
}

/// The run's one step: slot 0 fetches `ROM[5]`, slot 1 stores `stored` over `RAM[3]`, slot 2 loads
/// 7 back from `RAM[3]`, and the other slots are pads.
fn ops(stored: u64) -> Vec<OpSlot> {
    let mut ops = vec![OpSlot { pad: true, ..OpSlot::default() }; SMALL.b_ops];
    ops[0] = OpSlot { pad: false, is_write: false, is_ram: false, addr: 5, vr: 5, vw: 5, rt: 0 };
    ops[1] = OpSlot { pad: false, is_write: true, is_ram: true, addr: 3, vr: 0, vw: stored, rt: 0 };
    ops[2] = OpSlot { pad: false, is_write: false, is_ram: true, addr: 3, vr: 7, vw: 7, rt: 2 };
    ops
}

/// The memory after the step (`honestScan`): the images at stamp 0, then each active slot's written
/// value at its stamp, the stamps counting active slots from 1.
fn final_memory(rom: &[u32], ram: &[u32], ops: &[OpSlot]) -> Vec<ScanSlot> {
    let mut cells: Vec<ScanSlot> = rom.iter().chain(ram).map(|&value| ScanSlot { value: value.into(), stamp: 0 }).collect();
    for (stamp, slot) in (1..).zip(ops.iter().filter(|s| !s.pad)) {
        cells[slot.addr as usize + if slot.is_ram { rom.len() } else { 0 }] = ScanSlot { value: slot.vw, stamp };
    }
    cells
}

#[test]
#[ignore = "reads Lean's Small step and close blocks from the directory PGL_MEMORY_SMALL names"]
fn memory_run_small_rows_hold() {
    let rom: Vec<u32> = (0..1 << SMALL.r).collect();
    let ram = vec![0; 1 << SMALL.mu];
    let plan = MemoryPlan::new(SMALL, rom.clone(), ram.clone()).expect("the Small plan");
    let app_in = vec![Fq::ZERO; WIDTH];
    let app_out: Vec<Fq> = (0..WIDTH as u64).map(Fq::reduce).collect();
    let witness = |stored: u64| {
        let ops = ops(stored);
        let records = OpRecords::<Fq>::encode(&SMALL, &ops).expect("Small's slots");
        let last = FinalScan::<Fq>::encode(&SMALL, &final_memory(&rom, &ram, &ops)).expect("Small's cells");
        RunWitness::honest(&plan, &[RunStep { ops: &records, app_in: &app_in, app_out: &app_out, aux: &[] }], &last, 1).expect("one step")
    };
    let honest = witness(7);
    let (_, step) = small("step");
    let z = step.assignment(&honest.states[0], &honest.blocks[0]).unwrap_or_else(|e| panic!("every row of the step block holds: {e:?}"));
    assert_eq!(z[5..9], honest.states[1], "z_1, from the forms");
    let (meta, close) = small("close");
    let rows = num(&meta["close"]["block"]["used_rows"]);
    let z = close.assignment(&honest.states[1], &honest.close).unwrap_or_else(|e| panic!("every row of the close holds: {e:?}"));
    assert_eq!(z[5..9], honest.claim_state, "the claim digest, from the forms");
    assert_eq!(honest.final_ts, Fq::reduce(3), "one stamp an active slot");
    let run = IvcRun { steps: 1, z0: honest.states[0], zn: honest.states[1] };
    let closed = IvcRun { steps: 1, z0: honest.states[1], zn: honest.claim_state };
    let claim = WholeRunClaim { initial: &app_in, final_state: &app_out, final_ts: honest.final_ts, final_root: honest.final_root };
    assert_eq!(whole_run_checks(&plan, 1, &run, &closed, &claim), Ok(()), "the run's claim");

    let changed = witness(6);
    assert!(step.assignment(&changed.states[0], &changed.blocks[0]).is_ok(), "the step's rows relate no write to a later read");
    match close.assignment(&changed.states[1], &changed.close) {
        Err(PackageError::Row { row }) => assert!(row >= rows - 9, "a product equation `IS · write = read · FS`, the close's last rows, not row {row}"),
        other => panic!("a changed store must fail the close: {other:?}"),
    }
}

/// The memory after a segment's steps over `base`: each active slot's written value at its stamp,
/// the stamps counting active slots from 1 (`honestScan`).
fn memory_after(base: &[ScanSlot], rom: usize, ops: &[OpSlot]) -> Vec<ScanSlot> {
    let mut cells = base.to_vec();
    for (stamp, slot) in (1..).zip(ops.iter().filter(|s| !s.pad)) {
        cells[slot.addr as usize + if slot.is_ram { rom } else { 0 }] = ScanSlot { value: slot.vw, stamp };
    }
    cells
}

/// The second segment's one step: slot 0 loads `read` from `RAM[3]` at stamp 0, the handoff's.
fn reload(read: u64) -> Vec<OpSlot> {
    let mut ops = vec![OpSlot { pad: true, ..OpSlot::default() }; SMALL.b_ops];
    ops[0] = OpSlot { pad: false, is_write: false, is_ram: true, addr: 3, vr: read, vw: read, rt: 0 };
    ops
}

#[test]
#[ignore = "reads Lean's Small step and segment close blocks from the directory PGL_MEMORY_SMALL names"]
fn segmented_small_rows_hold() {
    let rom: Vec<u32> = (0..1 << SMALL.r).collect();
    let ram = vec![0; 1 << SMALL.mu];
    let plan = MemoryPlan::new(SMALL, rom.clone(), ram.clone()).expect("the Small plan");
    let images: Vec<ScanSlot> = rom.iter().chain(&ram).map(|&value| ScanSlot { value: value.into(), stamp: 0 }).collect();
    let app0 = vec![Fq::ZERO; WIDTH];
    let app1: Vec<Fq> = (0..WIDTH as u64).map(Fq::reduce).collect();
    let app2: Vec<Fq> = (100..100 + WIDTH as u64).map(Fq::reduce).collect();
    let first = ops(7);
    let first_records = OpRecords::<Fq>::encode(&SMALL, &first).expect("Small's slots");
    let first_memory = memory_after(&images, rom.len(), &first);
    let first_last = FinalScan::<Fq>::encode(&SMALL, &first_memory).expect("Small's cells");
    let handed: Vec<ScanSlot> = first_memory.iter().map(|c| ScanSlot { value: c.value, stamp: 0 }).collect();
    let chain = |read: u64| {
        let second = reload(read);
        let records = OpRecords::<Fq>::encode(&SMALL, &second).expect("Small's slots");
        let last = FinalScan::<Fq>::encode(&SMALL, &memory_after(&handed, rom.len(), &second)).expect("Small's cells");
        let s0 = [RunStep { ops: &first_records, app_in: &app0, app_out: &app1, aux: &[] }];
        let s1 = [RunStep { ops: &records, app_in: &app1, app_out: &app2, aux: &[] }];
        SegmentWitness::honest_chain(&plan, &[SegmentRun { steps: &s0, final_memory: &first_last }, SegmentRun { steps: &s1, final_memory: &last }], 1).expect("two one-step segments")
    };
    let honest = chain(7);
    let (_, step) = small("step");
    let (_, close) = small("segment_close");
    for (k, seg) in honest.iter().enumerate() {
        let z = step.assignment(&seg.states[0], &seg.blocks[0]).unwrap_or_else(|e| panic!("segment {k}: every row of the step block holds: {e:?}"));
        assert_eq!(z[5..9], seg.states[1], "segment {k}: z_1, from the forms");
        let z = close.assignment(&seg.states[1], &seg.close).unwrap_or_else(|e| panic!("segment {k}: every row of the segment close holds: {e:?}"));
        assert_eq!(z[5..9], seg.next_state, "segment {k}: the next start state, from the forms");
    }
    assert_eq!(honest[0].next_state, honest[1].states[0], "segment 0's close hands its state to segment 1");
    let root = honest[1].handoff_root;
    let claim = |segments, final_root| SegmentedClaim { initial: &app0, final_state: &app2, segments, final_root };
    let check = |c: &SegmentedClaim<'_>| segmented_checks(&plan, &honest[0].states[0], &honest[1].next_state, c);
    assert_eq!(check(&claim(2, root)), Ok(()), "the chain's claim");
    let mut other = root;
    other[0] += Fq::ONE;
    assert_eq!(check(&claim(2, other)), Err(SegmentedReject::End), "another final root");
    assert_eq!(check(&claim(1, root)), Err(SegmentedReject::End), "another segment count");
    assert_eq!(check(&claim(0, root)), Err(SegmentedReject::Segments), "no segment");

    let changed = chain(6);
    assert!(step.assignment(&changed[1].states[0], &changed[1].blocks[0]).is_ok(), "the step's rows relate no write to a later read");
    assert!(matches!(close.assignment(&changed[1].states[1], &changed[1].close), Err(PackageError::Row { .. })), "a changed read must fail segment 1's close");
}
