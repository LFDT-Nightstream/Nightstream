//! DR-029's memory block of the first test plan (`vectors/memory_package/`, `Implementation/Export/Circuits/MemoryPackageVectors.lean`),
//! the block of its segment's two steps (DR-033's item 7): Lean's block loads, and its prover's
//! batches and its forms of `z_{i+1}` give the golden segment's local assignment word for word,
//! every row holding, on public values and on secrets. A carry word changed fails a row. The
//! loader rejects forms that are not `w` or that read a state. The block attaches to v1's `F'`, and
//! the IVC over the golden segment proves and verifies (`tests::lane_ivc::ivc_lane_memory_segment`,
//! ignored there and run in release).
//!
//! DR-030's unit H7b2 U5, `crate::circuit::memory`: from the records the vector's steps hold, the honest
//! prover rebuilds the block's witness words, its states and the carries word for word, on public
//! values and on secrets, and `claim_checks` accepts the segment's claim of one IVC step and
//! refuses each check's failure. In blocks of one step, as Medium and Large prove (`n = 1`), the
//! segment's two blocks are its steps' words in the block of two, and its claim of two IVC steps
//! passes. A changed port, the words rebuilt honestly from it, fails a row of the block.

use std::string::String;
use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Value, memory_package_meta, package_file};

use super::lane_ivc::lane_v1;
use super::package::words;
use crate::support::backend::{Reason, Secret};
use crate::circuit::ccs::builder::ExecuteError;
use crate::folding::Span;
use crate::circuit::memory::{AppShape, ClaimReject, HonestRun, MemoryClaim, MemoryError, MemoryGeometry, MemoryPlan, MemoryStep, OpSlot, ScanSlot, StepRecords, Word, claim_checks, difference, state_digest};
use crate::circuit::fprime::package::{LeanBlock, PackageError};

fn field(ws: &[u64]) -> Vec<Fq> {
    ws.iter().map(|&v| Fq::from_canonical(v).expect("canonical")).collect()
}

/// The block's words, the segment's steps' (`Words.chainCount`).
fn count(meta: &Value) -> usize {
    meta["layout"]["block_count"].as_u64().expect("the block's word count") as usize
}

/// The application's shape.
pub(super) fn app(meta: &Value) -> AppShape {
    AppShape { width: num(meta, "layout", "app_width"), aux: num(meta, "layout", "app_aux") }
}

/// The metadata's span runs, `(span, len)` in order, each starting where the last ended, from the
/// first own column.
pub(super) fn spans(meta: &Value) -> Vec<(Span, usize)> {
    let mut at = 9;
    let runs = meta["spans"].as_array().expect("the span runs");
    runs.iter()
        .map(|r| {
            let span = match r["span"].as_str() {
                Some("lane") => Span::Lane,
                Some("field") => Span::Field,
                other => panic!("a span of {other:?}"),
            };
            let (start, len) = (r["start"].as_u64().expect("a run's start") as usize, r["len"].as_u64().expect("a run's length") as usize);
            assert_eq!(start, at, "the runs follow each other");
            at += len;
            (span, len)
        })
        .collect()
}

fn load(meta: &Value, next: &[u8]) -> Result<LeanBlock, PackageError> {
    LeanBlock::from_bytes(&package_file(meta, "ccs"), &package_file(meta, "witness"), next, count(meta), &spans(meta))
}

pub(super) fn block(meta: &Value) -> LeanBlock {
    load(meta, &package_file(meta, "next")).expect("the memory block loads")
}

/// The golden segment's assignment, its one IVC step's: `z_i`, `z_{i+1}` and the block's words.
pub(super) fn step(meta: &Value) -> (Vec<u64>, Vec<Fq>, Vec<Fq>, Vec<Fq>) {
    let z = words(&package_file(meta, "step0"));
    let n = count(meta);
    let (zi, zn, ws) = (field(&z[1..5]), field(&z[5..9]), field(&z[9..9 + n]));
    (z, zi, zn, ws)
}

/// Nebula step `k`'s words in the words `ws` of a segment's block of its `N` steps, in a step's
/// layout (`Words.chained`).
pub(super) fn step_words<T: Copy>(g: &MemoryGeometry, app: AppShape, ws: &[T], k: usize) -> Vec<T> {
    (0..g.step_words(app)).map(|w| ws[g.block_word(app, g.n, k, w)]).collect()
}

pub(super) fn secret(ws: &[Fq]) -> Vec<Secret<Fq>> {
    ws.iter().map(|&w| Secret::new(w)).collect()
}

#[test]
fn memory_plan_bounds_the_lifetime_operation_count() {
    let g = MemoryGeometry { r: 0, mu: 0, w_ts: 4, b_ops: 1, b_scan: 1, n: 2, s_max: 7 };
    let plan = |g| MemoryPlan::new(g, vec![0], vec![0]);
    assert!(plan(g).is_ok());
    assert_eq!(plan(MemoryGeometry { s_max: 8, ..g }).err(), Some(MemoryError::Geometry));
    assert_eq!(plan(MemoryGeometry { s_max: usize::MAX, b_ops: usize::MAX, ..g }).err(), Some(MemoryError::Geometry));
}

#[test]
fn memory_package_is_leans() {
    let meta = memory_package_meta();
    let num = |a: &str, b: &str| meta[a][b].as_u64().unwrap_or_else(|| panic!("no `{a}.{b}`")) as usize;
    let block = block(&meta);
    assert_eq!((block.state_width(), block.words(), block.columns()), (4, count(&meta), num("block", "width")), "the block's states, words and columns");
    assert_eq!(1usize << block.ccs().summary().log_size(), num("block", "size"), "the block's size");
    assert_eq!(block.rows(), num("block", "used_rows"), "the block's rows");
    let g = *plan(&meta).geometry();
    assert_eq!((num("layout", "steps"), num("layout", "count")), (g.n, g.step_words(app(&meta))), "a segment's steps, and a step's words");
    assert_eq!(count(&meta), g.block_words(app(&meta), g.n), "the block's words, Rust's Words.chainCount");
    let carry_in = num("layout", "carry_in");
    let (z, zi, zn, ws) = step(&meta);
    assert_eq!(z.len(), block.columns(), "the segment's assignment has the block's columns");
    let got = block.assignment(&zi, &ws).expect("every row holds");
    assert_eq!(got.iter().map(|v| v.get()).collect::<Vec<_>>(), z, "the segment's local assignment, word for word");
    assert_eq!(got[5..9], zn[..], "z_(i+1), from the forms");
    let on_secrets = block.execute(&zi, &secret(&ws)).expect("every row holds").declassify(Reason::Export);
    assert_eq!(on_secrets, got, "the assignment on secrets");
    // carryVector stores the running read products after the counters and three challenges.
    let first_read_product = num("layout", "carry_out") + 6;
    for k in 0..g.n {
        for (name, word) in [("input timestamp", carry_in + 2), ("outgoing read product", first_read_product)] {
            let mut wrong = ws.clone();
            wrong[g.block_word(app(&meta), g.n, k, word)] += Fq::ONE;
            assert!(matches!(block.assignment(&zi, &wrong), Err(PackageError::Row { .. })), "changed {name} of step {k}");
            assert_eq!(block.execute(&zi, &secret(&wrong)).err(), Some(ExecuteError::Unsatisfied), "changed secret {name} of step {k}");
        }
    }
}

#[test]
fn reordered_cells_check_the_same_memory_assignment() {
    let meta = memory_package_meta();
    let original = block(&meta);
    let ccs = original.ccs();
    let shape = ccs.summary();
    let mut matrices = ccs.matrices().to_vec();
    for cells in &mut matrices {
        cells.reverse();
    }
    assert!(matrices.iter().any(|cells| !cells.is_sorted_by_key(|cell| cell.row)));
    let reversed = crate::Ccs::unpadded(1 << shape.log_rows(), 1 << shape.log_cols(), matrices, shape.terms().to_vec(), shape.state_width() as usize).unwrap();
    let reordered = LeanBlock::from_bytes(&reversed.to_bytes(), &package_file(&meta, "witness"), &package_file(&meta, "next"), count(&meta), &spans(&meta)).unwrap();
    let (_, zi, _, mut ws) = step(&meta);
    assert_eq!(reordered.execute(&zi, &secret(&ws)).unwrap().declassify(Reason::Export), original.assignment(&zi, &ws).unwrap());
    let g = *plan(&meta).geometry();
    ws[g.block_word(app(&meta), g.n, 0, num(&meta, "layout", "carry_in") + 2)] += Fq::ONE;
    assert_eq!(reordered.execute(&zi, &secret(&ws)).err(), Some(ExecuteError::Unsatisfied));
}

#[test]
fn memory_block_loader_rules() {
    let meta = memory_package_meta();
    let next = words(&package_file(&meta, "next"));
    let bytes = |ws: &[u64]| ws.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    // The first form: its constant, its term count, then each term's column and coefficient.
    let first = 2 + 2 * next[1] as usize;
    assert_eq!(load(&meta, &bytes(&next[first..])).err(), Some(PackageError::Next), "three forms");
    assert_eq!(load(&meta, &bytes(&[&next[..], &[0]].concat())).err(), Some(PackageError::Next), "a word after the forms");
    let mut reads_state = next.clone();
    reads_state[2] = 1;
    assert_eq!(load(&meta, &bytes(&reads_state)).err(), Some(PackageError::Next), "a form that reads z_i");
    let mut past = next.clone();
    past[2] = block(&meta).columns() as u64;
    assert_eq!(load(&meta, &bytes(&past)).err(), Some(PackageError::Next), "a form past the block's columns");
}

#[test]
fn memory_block_attaches_to_v1() {
    let meta = memory_package_meta();
    let block = block(&meta);
    let (rows, columns) = (block.rows(), block.columns());
    let assembly = super::on_fields(lane_v1().clone(), block).expect("the memory block fits v1's step");
    assert_eq!((assembly.block().rows(), assembly.block().columns()), (rows, columns), "the attached block");
}

fn num(meta: &Value, a: &str, b: &str) -> usize {
    meta[a][b].as_u64().unwrap_or_else(|| panic!("no `{a}.{b}`")) as usize
}

/// The vector's plan: its geometry and its images.
pub(super) fn plan(meta: &Value) -> MemoryPlan {
    let g = |k: &str| num(meta, "geometry", k);
    let geometry = MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") };
    let image = |k: &str| meta[k].as_array().expect("an image").iter().map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()).expect("a 32-bit word")).collect();
    MemoryPlan::new(geometry, image("rom"), image("ram")).expect("the first plan")
}

/// A golden step's records and application words: its slots' bits read back as numbers
/// (`OpSlotBits.decode`, `ScanSlotBits.decode`), then its input, output and private words. These
/// are all the honest prover reads of the vector.
#[derive(Clone)]
pub(super) struct Records {
    ops: Vec<OpSlot>,
    initial: Vec<ScanSlot>,
    final_: Vec<ScanSlot>,
    pub(super) app_in: Vec<Fq>,
    app_out: Vec<Fq>,
    aux: Vec<Fq>,
}

pub(super) fn records(meta: &Value, k: usize) -> Records {
    let plan = plan(meta);
    let g = plan.geometry();
    let (_, _, _, block) = step(meta);
    let ws = step_words(g, app(meta), &block, k);
    let value = |bits: &[Fq]| bits.iter().rev().fold(0, |acc, b| 2 * acc + b.get());
    let aw = g.addr_width();
    let ops = (0..g.b_ops)
        .map(|j| {
            let s = &ws[g.op(j)..][..g.op_width()];
            let [pad, is_write, is_ram] = [s[0], s[1], s[2]].map(|b| b == Fq::ONE);
            let (addr, vr, vw, rt) = (value(&s[3..3 + aw]), value(&s[3 + aw..3 + aw + 32]), value(&s[3 + aw + 32..3 + aw + 64]), value(&s[3 + aw + 64..]));
            OpSlot { pad, is_write, is_ram, addr, vr, vw, rt }
        })
        .collect();
    let scan = |at: usize| ScanSlot { value: value(&ws[at..at + 32]), stamp: value(&ws[at + 32..at + g.scan_width()]) };
    let (width, aux) = (num(meta, "layout", "app_width"), num(meta, "layout", "app_aux"));
    let app = &ws[g.memory_count()..];
    Records {
        ops,
        initial: (0..g.b_scan).map(|j| scan(g.initial(j))).collect(),
        final_: (0..g.b_scan).map(|j| scan(g.final_(j))).collect(),
        app_in: app[..width].to_vec(),
        app_out: app[width..2 * width].to_vec(),
        aux: app[2 * width..][..aux].to_vec(),
    }
}

/// The honest prover's words of one segment on `T` in blocks of `n` steps, from `steps`' records,
/// and the run after it.
pub(super) fn honest_blocks<T: Word>(plan: &MemoryPlan, steps: &[Records], n: usize) -> (Vec<T::Words>, HonestRun<T>) {
    let lift = |v: &[Fq]| v.iter().map(|&x| T::from_fq(x)).collect::<Vec<T>>();
    let records: Vec<StepRecords<T>> = steps.iter().map(|s| StepRecords::encode(plan.geometry(), &s.ops, &s.initial, &s.final_).expect("the geometry's records")).collect();
    let apps: Vec<[Vec<T>; 3]> = steps.iter().map(|s| [lift(&s.app_in), lift(&s.app_out), lift(&s.aux)]).collect();
    let steps: Vec<MemoryStep<'_, T>> = records.iter().zip(&apps).map(|(records, [app_in, app_out, aux])| MemoryStep { records, app_in, app_out, aux }).collect();
    let mut run = HonestRun::<T>::start(plan);
    let blocks = run.segment(&steps, n).expect("one segment");
    (blocks, run)
}

/// The honest prover's words of the block of one segment's `N` steps on `T`, and the run after it.
pub(super) fn honest<T: Word>(plan: &MemoryPlan, steps: &[Records]) -> (T::Words, HonestRun<T>) {
    let (mut blocks, run) = honest_blocks(plan, steps, plan.geometry().n);
    (blocks.pop().expect("one block"), run)
}

/// The golden segment's records.
pub(super) fn golden(meta: &Value) -> [Records; 2] {
    [records(meta, 0), records(meta, 1)]
}

fn carry_words(meta: &Value, key: &str) -> Vec<Fq> {
    let ws: Vec<u64> = meta["golden"][0][key]["words"].as_array().expect("a carry's words").iter().map(|v| v.as_u64().expect("a word")).collect();
    field(&ws)
}

#[test]
fn honest_run_rebuilds_the_golden_segment() {
    let meta = memory_package_meta();
    let plan = plan(&meta);
    let g = *plan.geometry();
    let keys = ["ops", "initial", "final", "ts_bits", "seg_bits", "ops_products", "scan_products", "cnt", "start", "gated_wt", "memory_count"];
    let layout = [g.op(0), g.initial(0), g.final_(0), g.ts_bits(), g.seg_bits(), g.ops_products(0), g.scan_products(0), g.cnt(0), g.start(), g.gated_wt(0), g.memory_count()];
    assert_eq!(layout, keys.map(|k| num(&meta, "layout", k)), "Lean's word layout");
    assert_eq!(plan.start_words()[..], carry_words(&meta, "carry_in")[..], "the start carry, D_init in its digests");

    let steps = golden(&meta);
    let (words, run) = honest::<Fq>(&plan, &steps);
    let last = run.carry();
    let (_, zi, zn, ws) = step(&meta);
    assert_eq!(words[..], ws[..], "the block's witness words, word for word");
    let a = app(&meta);
    let (first, second) = (step_words(&g, a, &words, 0), step_words(&g, a, &words, 1));
    assert_eq!(state_digest(&steps[0].app_in, &first[..42]), zi[..], "z_i, the digest of step 0's input words");
    assert_eq!(state_digest(&steps[1].app_out, &second[42..84]), zn[..], "z_(i+1), of step 1's output words");
    assert_eq!(first[42..84], carry_words(&meta, "carry_mid")[..], "step 0's carry out");
    assert_eq!(second[..42], first[42..84], "step 1's carry in, on step 0's carry out");
    assert_eq!(second[g.memory_count()..][..a.width], first[g.memory_count() + a.width..][..a.width], "step 1's input state, on step 0's output state");
    assert_eq!(last[..], carry_words(&meta, "carry_out")[..], "the run's carry, closed after the segment");

    let (secrets, secret_run) = honest::<Secret<Fq>>(&plan, &steps);
    assert_eq!(secrets.declassify(Reason::Export), words, "the words on secrets");
    assert_eq!(secret_run.final_words(), last, "the claim's final words, the carry on secrets made public");

    // Blocks of one step, an IVC step a Nebula step: each is its step's words in the block of two
    // (`Words.chained p a 1 0 w = w`), and the run closes at the same carry.
    let (blocks, one) = honest_blocks::<Fq>(&plan, &steps, 1);
    assert_eq!(blocks.len(), 2, "two blocks of one step");
    assert_eq!((g.block_words(a, 1), g.block_word(a, 1, 0, 7)), (g.step_words(a), 7), "a block of one step is a step's words");
    assert_eq!((&blocks[0][..], &blocks[1][..]), (&first[..], &second[..]), "each block, its step's words");
    assert_eq!(one.carry(), last, "the same carry after the segment");
    let encoded = steps.each_ref().map(|s| StepRecords::<Secret<Fq>>::encode(&g, &s.ops, &s.initial, &s.final_).unwrap());
    let apps = steps.each_ref().map(|s| [secret(&s.app_in), secret(&s.app_out), secret(&s.aux)]);
    let pair = [0, 1].map(|k| MemoryStep { records: &encoded[k], app_in: &apps[k][0], app_out: &apps[k][1], aux: &apps[k][2] });
    let (linked, midpoint) = HonestRun::<Secret<Fq>>::start(&plan).linked_pair(&pair).unwrap();
    assert_eq!(midpoint, state_digest(&steps[0].app_out, &carry_words(&meta, "carry_mid")));
    assert_eq!(linked.into_iter().map(|b| b.declassify(Reason::Export)).collect::<Vec<_>>(), blocks);

    let (secrets, _) = honest_blocks::<Secret<Fq>>(&plan, &steps, 1);
    assert_eq!(secrets.into_iter().map(|b| b.declassify(Reason::Export)).collect::<Vec<_>>(), blocks, "the blocks on secrets");
}

#[test]
fn claim_checks_on_the_golden_segment() {
    let meta = memory_package_meta();
    let plan = plan(&meta);
    let steps = golden(&meta);
    let (words, run) = honest::<Fq>(&plan, &steps);
    let last = run.carry();
    let (_, z0, zn, _) = step(&meta);
    let root = [last[38], last[39], last[40], last[41]];
    let claim = MemoryClaim { initial: &steps[0].app_in, final_state: &steps[1].app_out, final_words: &last, segments: 1, final_ts: 3, final_root: root };
    let n = plan.geometry().n;
    assert_eq!(claim_checks(&plan, n, 1, &z0, &zn, &claim), Ok(()), "the golden segment's claim, one IVC step");
    assert_eq!(claim_checks(&plan, 1, 2, &z0, &zn, &claim), Ok(()), "and of two IVC steps of one Nebula step");
    assert_eq!(claim_checks(&plan, n, 1, &zn, &zn, &claim), Err(ClaimReject::Start), "another z_0");
    assert_eq!(claim_checks(&plan, n, 1, &z0, &z0, &claim), Err(ClaimReject::Final), "another z_n");
    let g = *plan.geometry();
    let after0: [Fq; 42] = step_words(&g, app(&meta), &words, 0)[42..84].try_into().expect("42 words");
    let z1 = state_digest(&steps[0].app_out, &after0);
    let open = MemoryClaim { final_state: &steps[0].app_out, final_words: &after0, ..claim };
    assert_eq!(claim_checks(&plan, 1, 1, &z0, &z1, &open), Err(ClaimReject::Closed), "a carry mid-segment, the first of two IVC steps");
    assert_eq!(claim_checks(&plan, n, 0, &z0, &zn, &MemoryClaim { segments: 0, ..claim }), Err(ClaimReject::SegmentsRange), "no segment");
    assert_eq!(claim_checks(&plan, n, 2, &z0, &zn, &claim), Err(ClaimReject::StepCount), "a step a Nebula step");
    assert_eq!(claim_checks(&plan, 1, 1, &z0, &zn, &claim), Err(ClaimReject::StepCount), "blocks of one step, a step a segment");
    assert_eq!(claim_checks(&plan, n, 2, &z0, &zn, &MemoryClaim { segments: 2, ..claim }), Err(ClaimReject::SegIdx), "two segments");
    assert_eq!(claim_checks(&plan, n, 1, &z0, &zn, &MemoryClaim { final_ts: 4, ..claim }), Err(ClaimReject::Ts), "another timestamp");
    let other = [root[0] + Fq::ONE, root[1], root[2], root[3]];
    assert_eq!(claim_checks(&plan, n, 1, &z0, &zn, &MemoryClaim { final_root: other, ..claim }), Err(ClaimReject::Root), "another root");
}

/// The check a row of the block belongs to, by the checks' rows in order (`MemoryApp.checks`):
/// the two state digests, then each step's five.
pub(super) fn check_of(meta: &Value, row: usize) -> String {
    let step = ["ops chain", "IS chain", "FS chain", "eta", "rows"];
    let rows = meta["checks"]["rows"].as_array().expect("the checks' rows").iter().map(|r| r.as_u64().expect("a count") as usize);
    let mut end = 0;
    for (i, n) in rows.enumerate() {
        end += n;
        if row < end {
            return match i {
                0 => "state in".into(),
                1 => "state out".into(),
                i => std::format!("step {}'s {}", (i - 2) / step.len(), step[(i - 2) % step.len()]),
            };
        }
    }
    "past the checks".into()
}

#[test]
fn a_changed_port_fails_a_row() {
    let meta = memory_package_meta();
    let plan = plan(&meta);
    let block = block(&meta);
    let mut steps = golden(&meta);
    let write = &mut steps[1].ops[1];
    assert!(write.is_write && write.is_ram && write.vw == 5, "step 1 writes 5 over RAM[0]");
    write.vw = 4;
    let (words, _) = honest::<Fq>(&plan, &steps);
    let z0 = state_digest(&steps[0].app_in, &plan.start_words());
    match block.assignment(&z0, &words) {
        Err(PackageError::Row { row }) => assert_eq!(check_of(&meta, row), "step 1's rows", "the close's product equation fails, row {row}"),
        other => panic!("the changed write must fail a row: {other:?}"),
    }
    let (secrets, _) = honest::<Secret<Fq>>(&plan, &steps);
    assert_eq!(block.execute(&z0, &secrets).err(), Some(ExecuteError::Unsatisfied), "and on secrets");
}

#[test]
fn honest_run_refusals() {
    let meta = memory_package_meta();
    let plan = plan(&meta);
    let g = *plan.geometry();
    assert_eq!(MemoryPlan::new(g, vec![0; 3], vec![0; 4]).err(), Some(MemoryError::Images), "a ROM of 3 words");
    assert_eq!(MemoryPlan::new(MemoryGeometry { n: 3, ..g }, vec![0; 4], vec![0; 4]).err(), Some(MemoryError::Geometry), "3 steps of 4 cells over 8");
    assert_eq!(MemoryPlan::new(MemoryGeometry { w_ts: 4, ..g }, vec![0; 4], vec![0; 4]).err(), Some(MemoryError::Geometry), "16 stamps for 16 accesses");
    let steps = golden(&meta);
    let s = &steps[0];
    assert_eq!(StepRecords::<Fq>::encode(&g, &s.ops[..1], &s.initial, &s.final_).err(), Some(MemoryError::Records), "one slot");

    let records = StepRecords::<Fq>::encode(&g, &s.ops, &s.initial, &s.final_).expect("records");
    let wide = StepRecords::<Fq>::encode(&MemoryGeometry { w_ts: 6, ..g }, &s.ops, &s.initial, &s.final_).expect("records of 6-bit stamps");
    let step = |records| MemoryStep { records, app_in: &s.app_in, app_out: &s.app_out, aux: &s.aux };
    let mut run = HonestRun::<Fq>::start(&plan);
    let start = run.carry();
    assert_eq!(run.segment(&[step(&records)], 1).err(), Some(MemoryError::Steps { want: 2, got: 1 }), "one step of two");
    for n in [0, 3] {
        assert_eq!(run.segment(&[step(&records), step(&records)], n).err(), Some(MemoryError::Block { n }), "blocks of {n} steps");
    }
    assert_eq!(run.segment(&[step(&records), step(&wide)], 2).err(), Some(MemoryError::Records), "another geometry's records");
    let short = MemoryStep { app_out: &s.app_out[..1], ..step(&records) };
    assert_eq!(run.segment(&[step(&records), short], 2).err(), Some(MemoryError::App), "an output state of another width");
    assert_eq!(run.carry(), start, "the run as it was");
    for k in 0..g.s_max {
        run.segment(&[step(&records), step(&records)], 2).unwrap_or_else(|e| panic!("segment {k}: {e:?}"));
    }
    let closed = run.carry();
    assert_eq!(closed[0], Fq::reduce(g.s_max as u64), "S_max segments closed");
    assert_eq!(run.segment(&[step(&records), step(&records)], 2).err(), Some(MemoryError::Segments), "a segment past S_max");
    assert_eq!(run.carry(), closed, "the run as it was");
}

#[test]
fn difference_is_truncated_subtraction() {
    let bits = |x: u64| (0..5).map(|k| Fq::reduce((x >> k) & 1)).collect::<Vec<_>>();
    for x in 0..32 {
        for y in 0..32 {
            let mut out = vec![Fq::ONE; 5];
            difference(&bits(x), &bits(y), &mut out);
            assert_eq!(out, bits(x.saturating_sub(y + 1)), "{x} − {y} − 1 in ℕ");
        }
    }
}
