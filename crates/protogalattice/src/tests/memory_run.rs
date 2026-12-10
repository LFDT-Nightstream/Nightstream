//! DR-037's whole-run memory check against `vectors/memory_run/`
//! (`Implementation/Export/Circuits/MemoryRunVectors.lean`): the plan's bounds, Lean's step and close
//! blocks on their spans, the honest prover's words, states and claim, and `whole_run_checks`. The
//! IVC over the golden run proves and verifies in `tests::lane_ivc::ivc_lane_memory_run`, ignored
//! there and run in release.

use std::string::String;
use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Value, memory_run_meta, package_file};

use super::lane_ivc::lane_v1;
use super::package::words;
use crate::circuit::ccs::builder::ExecuteError;
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::fprime::package::{LeanBlock, PackageError};
use crate::circuit::memory::{AppShape, CloseWords, FinalScan, IvcRun, MemoryError, MemoryGeometry, MemoryPlan, OpRecords, OpSlot, RunPublic, RunStep, RunWitness, RunWords, ScanSlot, WholeRunClaim, WholeRunReject, Word, claim_digest, difference, run_state_digest, whole_run_checks};
use crate::folding::Span;
use crate::support::backend::{Reason, Secret};

fn field(v: &Value) -> Vec<Fq> {
    v.as_array().expect("a list of words").iter().map(|w| Fq::from_canonical(w.as_u64().expect("a word")).expect("canonical")).collect()
}

fn digest(v: &Value) -> [Fq; 4] {
    field(v).try_into().expect("four words")
}

fn num(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

/// The vector's plan: its geometry and its images.
pub(super) fn plan(meta: &Value) -> MemoryPlan {
    let g = |k: &str| num(&meta["geometry"][k]);
    let geometry = MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") };
    let image = |k: &str| meta[k].as_array().expect("an image").iter().map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()).expect("a 32-bit word")).collect();
    MemoryPlan::new(geometry, image("rom"), image("ram")).expect("the vector's plan")
}

/// The step block's Nebula steps.
pub(super) fn steps(meta: &Value) -> usize {
    num(&meta["step"]["layout"]["steps"])
}

pub(super) fn app(meta: &Value) -> AppShape {
    let layout = &meta["step"]["layout"];
    AppShape { width: num(&layout["app_width"]), aux: num(&layout["app_aux"]) }
}

fn assignment(meta: &Value, name: &str) -> Vec<Fq> {
    words(&package_file(meta, name)).into_iter().map(Fq::reduce).collect()
}

fn block_names(meta: &Value) -> Vec<String> {
    meta["run"]["blocks"].as_array().expect("the blocks").iter().map(|b| b["file"].as_str().expect("a file").trim_end_matches(".bin.xz").into()).collect()
}

fn step_words(meta: &Value, plan: &MemoryPlan) -> Vec<Vec<Fq>> {
    let (words, a) = (RunWords::new(*plan.geometry()), app(meta));
    let n = num(&meta["step"]["layout"]["steps"]);
    block_names(meta)
        .iter()
        .flat_map(|name| {
            let z = assignment(meta, name);
            (0..n).map(move |k| (0..words.count(a)).map(|w| z[9 + words.chained(a, n, k, w)]).collect::<Vec<_>>())
        })
        .collect()
}

/// A golden step's inputs: its slots' bits read back as numbers (`OpSlotBits.decode`).
struct Inputs {
    ops: Vec<OpSlot>,
    app_in: Vec<Fq>,
    app_out: Vec<Fq>,
    aux: Vec<Fq>,
}

fn inputs(meta: &Value, plan: &MemoryPlan) -> Vec<Inputs> {
    let g = plan.geometry();
    let (words, a, aw) = (RunWords::new(*g), app(meta), g.addr_width());
    let value = |bits: &[Fq]| bits.iter().rev().fold(0, |acc, b| 2 * acc + b.get());
    step_words(meta, plan)
        .into_iter()
        .map(|ws| {
            let ops = (0..g.b_ops)
                .map(|j| {
                    let s = &ws[words.op(j)..][..g.op_width()];
                    let [pad, is_write, is_ram] = [s[0], s[1], s[2]].map(|b| b == Fq::ONE);
                    let (addr, vr, vw, rt) = (value(&s[3..3 + aw]), value(&s[3 + aw..3 + aw + 32]), value(&s[3 + aw + 32..3 + aw + 64]), value(&s[3 + aw + 64..]));
                    OpSlot { pad, is_write, is_ram, addr, vr, vw, rt }
                })
                .collect();
            let app = &ws[words.memory_count()..];
            Inputs { ops, app_in: app[..a.width].to_vec(), app_out: app[a.width..2 * a.width].to_vec(), aux: app[2 * a.width..].to_vec() }
        })
        .collect()
}

/// The memory after the steps (`honestScan`).
fn final_memory(meta: &Value, steps: &[Inputs]) -> Vec<ScanSlot> {
    let image = |k: &str| meta[k].as_array().expect("an image").iter().map(|v| ScanSlot { value: v.as_u64().expect("a word"), stamp: 0 }).collect::<Vec<_>>();
    let mut cells = [image("rom"), image("ram")].concat();
    let rom = meta["rom"].as_array().expect("the ROM").len() as u64;
    for (ts, slot) in (1..).zip(steps.iter().flat_map(|s| &s.ops).filter(|s| !s.pad)) {
        cells[(slot.addr + if slot.is_ram { rom } else { 0 }) as usize] = ScanSlot { value: slot.vw, stamp: ts };
    }
    cells
}

fn honest<T: Word>(plan: &MemoryPlan, steps: &[Inputs], memory: &[ScanSlot], n: usize) -> RunWitness<T> {
    let g = plan.geometry();
    let lift = |v: &[Fq]| v.iter().map(|&x| T::from(x)).collect::<Vec<T>>();
    let ops: Vec<OpRecords<T>> = steps.iter().map(|s| OpRecords::encode(g, &s.ops).expect("the geometry's slots")).collect();
    let apps: Vec<[Vec<T>; 3]> = steps.iter().map(|s| [lift(&s.app_in), lift(&s.app_out), lift(&s.aux)]).collect();
    let run: Vec<RunStep<'_, T>> = ops.iter().zip(&apps).map(|(ops, [app_in, app_out, aux])| RunStep { ops, app_in, app_out, aux }).collect();
    let last = FinalScan::encode(g, memory).expect("the geometry's cells");
    RunWitness::honest(plan, &run, &last, n).expect("the golden run")
}

/// Block `name`'s span runs, `(span, len)` in order, each starting where the last ended, from the
/// first own column.
pub(super) fn spans(meta: &Value, name: &str) -> Vec<(Span, usize)> {
    let mut at = 9;
    meta[name]["spans"]
        .as_array()
        .expect("the span runs")
        .iter()
        .map(|r| {
            let span = match r["span"].as_str() {
                Some("lane") => Span::Lane,
                Some("field") => Span::Field,
                other => panic!("a span of {other:?}"),
            };
            let (start, len) = (num(&r["start"]), num(&r["len"]));
            assert_eq!(start, at, "the runs follow each other");
            at += len;
            (span, len)
        })
        .collect()
}

/// Block `name`'s words: the step block's `RunWords.chainCount` or the close's `CloseWords.count`.
fn block_words(meta: &Value, name: &str) -> usize {
    let (g, a) = (*plan(meta).geometry(), app(meta));
    match name {
        "step" => RunWords::new(g).chain_count(a, steps(meta)),
        _ => CloseWords::new(g).count(a.width),
    }
}

fn load(meta: &Value, name: &str, next: &[u8], spans: &[(Span, usize)]) -> Result<LeanBlock, PackageError> {
    let file = |f: &str| package_file(meta, &std::format!("{name}_{f}"));
    LeanBlock::from_bytes(&file("ccs"), &file("witness"), next, block_words(meta, name), spans)
}

/// Lean's block `name`, `step` or `close`, on its metadata's spans.
pub(super) fn lean_block(meta: &Value, name: &str) -> LeanBlock {
    load(meta, name, &package_file(meta, &std::format!("{name}_next")), &spans(meta, name)).expect("Lean's block loads")
}

/// The honest prover's witness of the golden run in blocks of the step block's steps.
pub(super) fn golden_witness<T: Word>(meta: &Value) -> RunWitness<T> {
    let plan = plan(meta);
    let steps_in = inputs(meta, &plan);
    honest(&plan, &steps_in, &final_memory(meta, &steps_in), steps(meta))
}

#[test]
fn memory_plan_bounds_the_lifetime_operation_count() {
    let g = MemoryGeometry { r: 0, mu: 0, w_ts: 4, b_ops: 1, b_scan: 1, n: 2, s_max: 7 };
    let new = |g| MemoryPlan::new(g, vec![0], vec![0]);
    assert!(new(g).is_ok());
    assert_eq!(new(MemoryGeometry { s_max: 8, ..g }).err(), Some(MemoryError::Geometry));
    assert_eq!(new(MemoryGeometry { s_max: usize::MAX, b_ops: usize::MAX, ..g }).err(), Some(MemoryError::Geometry));
    let g = *plan(&memory_run_meta()).geometry();
    assert_eq!(MemoryPlan::new(g, vec![0; 3], vec![0; 4]).err(), Some(MemoryError::Images), "a ROM of 3 words");
    assert_eq!(MemoryPlan::new(MemoryGeometry { n: 3, ..g }, vec![0; 4], vec![0; 4]).err(), Some(MemoryError::Geometry), "3 chunks of 4 cells over 8");
    assert_eq!(MemoryPlan::new(MemoryGeometry { w_ts: 4, ..g }, vec![0; 4], vec![0; 4]).err(), Some(MemoryError::Geometry), "16 stamps for 16 accesses");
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

/// Each block loads on its metadata's spans and attaches alone to v1's `F'` on them, `F'`'s
/// columns first, then a lane a `lane` span and 41 lanes a `field` span. The honest prover's words
/// fill every column of each, each row holding, on public values and on secrets, and a changed
/// carry word fails a row.
#[test]
fn whole_run_blocks_attach_to_v1_and_hold() {
    let meta = memory_run_meta();
    let a = app(&meta);
    let (public, secrets) = (golden_witness::<Fq>(&meta), golden_witness::<Secret<Fq>>(&meta));
    let last = public.states.len() - 1;
    for name in ["step", "close"] {
        let block = lean_block(&meta, name);
        let runs = spans(&meta, name);
        assert_eq!((block.columns() - 9, block.rows()), (num(&meta[name]["block"]["own_columns"]), num(&meta[name]["block"]["used_rows"])), "{name}: Lean's own columns and rows");
        assert_eq!(block.spans().len(), runs.iter().map(|&(_, len)| len).sum::<usize>(), "{name}: one span an own column");
        let assembly = LaneAssembly::new(lane_v1().clone(), block.clone(), block.spans()).unwrap_or_else(|e| panic!("{name} fits v1 on its spans: {e:?}"));
        let (head, s) = assembly.layout().spans().expect("a span layout");
        assert_eq!(head, assembly.interface().first_column, "{name}: F''s columns first");
        assert_eq!(s, block.spans(), "{name}: then the block's spans");
        let (lanes, fields) = runs.iter().fold((0, 0), |(l, f), &(span, len)| if span == Span::Lane { (l + len, f) } else { (l, f + len) });
        assert!(lanes > 0 && fields > 0, "{name}: the bits on lanes, the rest on fields");
        let count = if name == "step" { public.blocks.len() } else { 1 };
        for b in 0..count {
            let (zi, ws, secret, next) = match name {
                "step" => (&public.states[b], &public.blocks[b][..], &secrets.blocks[b][..], &public.states[b + 1]),
                _ => (&public.states[last], &public.close[..], &secrets.close[..], &public.claim_state),
            };
            let got = block.assignment(zi, ws).unwrap_or_else(|e| panic!("{name} {b}: every row holds: {e:?}"));
            assert_eq!(block.execute(zi, secret).expect("every row holds on secrets").declassify(Reason::Export), got, "{name} {b}: on secrets");
            assert_eq!(got[5..9], next[..], "{name} {b}: z_(i+1), from the forms");
            let mut wrong = ws.to_vec();
            let ts = if name == "step" { RunWords::new(*plan(&meta).geometry()).chained(a, steps(&meta), 0, 1) } else { 1 };
            wrong[ts] += Fq::ONE;
            assert!(matches!(block.assignment(zi, &wrong), Err(PackageError::Row { .. })), "{name} {b}: a changed carry timestamp");
        }
    }
}

/// The loader takes the spans that tile the block's own columns and exactly two forms of
/// `z_{i+1}` on the block's columns, none reading `z_i`.
#[test]
fn whole_run_block_loader_rules() {
    let meta = memory_run_meta();
    let block = lean_block(&meta, "step");
    let next = words(&package_file(&meta, "step_next"));
    let runs = spans(&meta, "step");
    let bytes = |ws: &[u64]| ws.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let load = |next: &[u8], spans: &[(Span, usize)]| load(&meta, "step", next, spans).err();
    let (head, (span, len)) = (&runs[..runs.len() - 1], runs[runs.len() - 1]);
    let short = [head, &[(span, len - 1)]].concat();
    assert_eq!(load(&bytes(&next), &short), Some(PackageError::Spans), "a span short");
    assert_eq!(load(&bytes(&next), &[&short[..], &[(Span::Lane, 2)]].concat()), Some(PackageError::Spans), "a span over");
    let first = 2 + 2 * next[1] as usize;
    assert_eq!(load(&bytes(&next[first..]), &runs), Some(PackageError::Next), "three forms");
    assert_eq!(load(&bytes(&[&next[..], &[0]].concat()), &runs), Some(PackageError::Next), "a word after the forms");
    let mut reads_state = next.clone();
    reads_state[2] = 1;
    assert_eq!(load(&bytes(&reads_state), &runs), Some(PackageError::Next), "a form that reads z_i");
    let mut past = next.clone();
    past[2] = block.columns() as u64;
    assert_eq!(load(&bytes(&past), &runs), Some(PackageError::Next), "a form past the block's columns");
}

/// Each block's cells reversed in every matrix check the same assignment on secrets, and a changed
/// carry timestamp, off `z_i`'s digest, is unsatisfied.
#[test]
fn reordered_cells_check_the_same_run_assignments() {
    let meta = memory_run_meta();
    let (public, secrets) = (golden_witness::<Fq>(&meta), golden_witness::<Secret<Fq>>(&meta));
    let last = public.states.len() - 1;
    let blocks = [("step", public.states[0], &public.blocks[0], &secrets.blocks[0]), ("close", public.states[last], &public.close, &secrets.close)];
    for (name, zi, ws, secret) in blocks {
        let block = lean_block(&meta, name);
        let shape = block.ccs().summary();
        let mut matrices = block.ccs().matrices().to_vec();
        for cells in &mut matrices {
            cells.reverse();
        }
        assert!(matrices.iter().any(|cells| !cells.is_sorted_by_key(|cell| cell.row)), "{name}: the cells out of row order");
        let reversed = crate::Ccs::unpadded(1 << shape.log_rows(), 1 << shape.log_cols(), matrices, shape.terms().to_vec(), shape.state_width() as usize).expect("the same cells");
        let file = |f: &str| package_file(&meta, &std::format!("{name}_{f}"));
        let reordered = LeanBlock::from_bytes(&reversed.to_bytes(), &file("witness"), &file("next"), block.words(), &spans(&meta, name)).expect("the cells in any order");
        let got = reordered.execute(&zi, secret).unwrap_or_else(|e| panic!("{name}: every row holds: {e:?}")).declassify(Reason::Export);
        assert_eq!(got, block.assignment(&zi, ws).expect("every row holds"), "{name}: the same assignment");
        let mut wrong = secret.clone();
        wrong[1] = wrong[1] + Fq::ONE;
        assert_eq!(reordered.execute(&zi, &wrong).err(), Some(ExecuteError::Unsatisfied), "{name}: a changed carry timestamp");
    }
}

/// The step's memory rows, the first of its polynomial rows and one compiled row each
/// (`Shape.memoryRows_length`, `Shape.slotLength`, `Shape.polySize_eq`). The application's rows
/// follow them.
fn memory_rows(g: &MemoryGeometry) -> usize {
    let aw = g.addr_width();
    let slot = 11 + aw.saturating_sub(g.r) + aw.saturating_sub(g.mu) + 1;
    g.b_ops * g.op_width() + g.b_ops * g.w_ts + g.w_ts + 28 + g.b_ops * slot + 9
}

/// The check of the step block that holds `row` (`RunBlock.checks`, `RunBlock.stepChecks`): the
/// first step's input state digest, the last step's output state digest, then each step's ops
/// chain link, challenge and rows, the memory's rows before the application's.
fn step_check(meta: &Value, row: usize) -> String {
    let rows = meta["step"]["checks"]["rows"].as_array().expect("the checks' rows").iter().map(num);
    let memory = memory_rows(plan(meta).geometry());
    let mut start = 0;
    for (i, count) in rows.enumerate() {
        if row < start + count {
            let k = (i.max(2) - 2) / 3;
            return match (i, (i.max(2) - 2) % 3) {
                (0, _) => "state in".into(),
                (1, _) => "state out".into(),
                (_, 0) => std::format!("step {k}'s ops chain"),
                (_, 1) => std::format!("step {k}'s challenge"),
                _ if row - start < memory => std::format!("step {k}'s memory rows"),
                _ => std::format!("step {k}'s application rows"),
            };
        }
        start += count;
    }
    "past the checks".into()
}

/// Is `row` one of the close's three product equations `IS · write = read · FS`, its last rows,
/// each two product columns and its assert (`CloseBlock.closeRows`, `CloseBlock.polySize_eq`)?
fn close_product_equation(close: &LeanBlock, row: usize) -> bool {
    (close.rows() - 9..close.rows()).contains(&row)
}

/// The golden run's inputs changed by `change`, every word rebuilt honestly from them: the final
/// memory replayed, both proposals and the claim recomputed.
fn changed_run(meta: &Value, change: impl FnOnce(&mut [Inputs])) -> (RunWitness<Fq>, RunWitness<Secret<Fq>>) {
    let plan = plan(meta);
    let mut run = inputs(meta, &plan);
    change(&mut run);
    let memory = final_memory(meta, &run);
    (honest(&plan, &run, &memory, steps(meta)), honest(&plan, &run, &memory, steps(meta)))
}

/// Step 1 stores the machine's register, 5, over `RAM[0]`, and step 2 loads it back. With the
/// store's 5 changed to 4, the step block of steps 0 and 1 fails the machine's rows of step 1,
/// whose store writes its register, and the close fails a product equation, since the writes hold
/// `(RAM[0], 4)` where the load reads `(RAM[0], 5)`. The block of steps 2 and 3 holds.
#[test]
fn a_changed_store_fails_its_step_and_the_close() {
    let meta = memory_run_meta();
    let (public, secrets) = changed_run(&meta, |run| {
        let store = &mut run[1].ops[1];
        assert!(!store.pad && store.is_write && store.is_ram && store.addr == 0 && store.vw == 5, "step 1 stores 5 over RAM[0]");
        store.vw = 4;
    });
    let step = lean_block(&meta, "step");
    match step.assignment(&public.states[0], &public.blocks[0]) {
        Err(PackageError::Row { row }) => assert_eq!(step_check(&meta, row), "step 1's application rows", "step block 0, row {row}"),
        other => panic!("the changed store must fail step block 0: {other:?}"),
    }
    assert_eq!(step.execute(&public.states[0], &secrets.blocks[0]).err(), Some(ExecuteError::Unsatisfied), "step block 0 on secrets");
    assert!(step.assignment(&public.states[1], &public.blocks[1]).is_ok(), "step block 1 holds");
    let close = lean_block(&meta, "close");
    let zi = public.states[public.states.len() - 1];
    match close.assignment(&zi, &public.close) {
        Err(PackageError::Row { row }) => assert!(close_product_equation(&close, row), "the close, row {row} of {}", close.rows()),
        other => panic!("the changed store must fail the close: {other:?}"),
    }
    assert_eq!(close.execute(&zi, &secrets.close).err(), Some(ExecuteError::Unsatisfied), "the close on secrets");
}

/// Step 2's load reads 4 from `RAM[0]`, where step 1 stored 5, and the machine's register holds 4
/// from then on, so the machine's rows and every step's memory rows hold. Only the close fails, at
/// a product equation: the reads hold `(RAM[0], 4)` where the writes hold `(RAM[0], 5)`.
#[test]
fn a_load_of_a_value_never_written_fails_the_close() {
    let meta = memory_run_meta();
    let register = |state: &mut [Fq]| {
        assert_eq!(state, [Fq::reduce(3), Fq::reduce(5)], "the machine at pc 3 with 5 in its register");
        state[1] = Fq::reduce(4);
    };
    let (public, secrets) = changed_run(&meta, |run| {
        let load = &mut run[2].ops[1];
        assert!(!load.pad && !load.is_write && load.is_ram && load.addr == 0 && (load.vr, load.vw) == (5, 5), "step 2 loads 5 from RAM[0]");
        (load.vr, load.vw) = (4, 4);
        register(&mut run[2].app_out);
        register(&mut run[3].app_in);
        register(&mut run[3].app_out);
    });
    let step = lean_block(&meta, "step");
    for (b, ws) in public.blocks.iter().enumerate() {
        assert!(step.assignment(&public.states[b], ws).is_ok(), "step block {b} holds");
    }
    let close = lean_block(&meta, "close");
    let zi = public.states[public.states.len() - 1];
    match close.assignment(&zi, &public.close) {
        Err(PackageError::Row { row }) => assert!(close_product_equation(&close, row), "the close, row {row} of {}", close.rows()),
        other => panic!("a load of a value never written must fail the close: {other:?}"),
    }
    assert_eq!(close.execute(&zi, &secrets.close).err(), Some(ExecuteError::Unsatisfied), "the close on secrets");
}

#[test]
fn whole_run_digests_and_layouts_are_leans() {
    let meta = memory_run_meta();
    let plan = plan(&meta);
    let g = *plan.geometry();
    let run = &meta["run"];
    assert_eq!(plan.d_init(), digest(&meta["d_init"]), "D_init");
    let start = plan.run_start_words();
    assert_eq!(start[..], field(&run["steps"][0]["carry_in"])[..], "the start carry: index 0, timestamp 0, η 0, the products 1, D_init proposed, the ops header, segment 0 opened at D_init");
    assert_eq!(run_state_digest(&field(&run["initial"]), &start), digest(&run["start"]), "the start state");

    let a = app(&meta);
    let steps = run["steps"].as_array().expect("the steps");
    let words = RunWords::new(g);
    for (k, ws) in step_words(&meta, &plan).iter().enumerate() {
        let (c_in, c_out) = (&ws[..28], &ws[28..56]);
        let (app_in, app_out) = (&ws[words.memory_count()..][..a.width], &ws[words.memory_count() + a.width..][..a.width]);
        assert_eq!((c_in, c_out), (&field(&steps[k]["carry_in"])[..], &field(&steps[k]["carry_out"])[..]), "step {k}'s carries");
        assert_eq!(run_state_digest(app_in, c_in), digest(&steps[k]["z_in"]), "step {k}'s input state");
        assert_eq!(run_state_digest(app_out, c_out), digest(&steps[k]["z_out"]), "step {k}'s output state");
    }
    let n = num(&meta["step"]["layout"]["steps"]);
    for (b, name) in block_names(&meta).iter().enumerate() {
        let z = assignment(&meta, name);
        assert_eq!((&z[1..5], &z[5..9]), (&field(&steps[b * n]["z_in"])[..], &field(&steps[b * n + n - 1]["z_out"])[..]), "block {b}'s states");
    }
    let (statement, close) = (&run["statement"], &run["close"]);
    assert_eq!(digest(&steps[steps.len() - 1]["z_out"]), digest(&close["z_in"]), "the close starts where the steps end");
    let claim = claim_digest(&field(&statement["final"]), Fq::reduce(statement["final_ts"].as_u64().expect("a timestamp")), &digest(&statement["final_root"]), &plan.d_init());
    assert_eq!(claim, digest(&close["z_out"]), "the close's output, the claim digest");

    let at = |block: &str, region: &str| {
        let r = meta[block]["regions"].as_array().expect("the regions").iter().find(|r| r["name"] == region).unwrap_or_else(|| panic!("no region {region}"));
        num(&r["start"])
    };
    let layout = |block: &str, key: &str| num(&meta[block]["layout"][key]);
    let step = [("ops", words.op(0)), ("ts_bits", words.ts_bits()), ("ops_products", words.ops_products(0)), ("cnt", words.cnt(0)), ("start", words.start()), ("gated_wt", words.gated_wt(0)), ("app_in", words.memory_count())];
    for (region, word) in step {
        assert_eq!(word, at("step", region), "the step's {region}");
    }
    assert_eq!((words.memory_count(), words.count(a), words.chain_count(a, n)), (layout("step", "memory_count"), layout("step", "count"), layout("step", "block_count")), "a step's and a block's words");
    let close_words = CloseWords::new(g);
    let close = [("initial", close_words.slot(0, 0)), ("final", close_words.slot(1, 0)), ("products", close_words.product(0, 0)), ("seen", close_words.seen(0, 0)), ("app", close_words.memory_count())];
    for (region, word) in close {
        assert_eq!(word, at("close", region), "the close's {region}");
    }
    assert_eq!((close_words.slots(), close_words.count(a.width)), (layout("close", "slots"), layout("close", "count")), "the close's slots and words");
}

#[test]
fn honest_run_rebuilds_the_golden_run() {
    let meta = memory_run_meta();
    let plan = plan(&meta);
    let g = *plan.geometry();
    let (run, a) = (&meta["run"], app(&meta));
    let n = num(&meta["step"]["layout"]["steps"]);
    let steps = inputs(&meta, &plan);
    let memory = final_memory(&meta, &steps);
    let witness = honest::<Fq>(&plan, &steps, &memory, n);

    let words = RunWords::new(g);
    let step = lean_block(&meta, "step");
    let mut states = Vec::new();
    for (b, name) in block_names(&meta).iter().enumerate() {
        let z = assignment(&meta, name);
        assert_eq!(witness.blocks[b][..], z[9..9 + words.chain_count(a, n)], "block {b}'s words, word for word");
        assert_eq!(step.assignment(&witness.states[b], &witness.blocks[b]).expect("every row holds"), z, "block {b}'s local assignment from the rebuilt words");
        states.push(<[Fq; 4]>::try_from(&z[1..5]).expect("z_i"));
        if b + 1 == run["blocks"].as_array().expect("the blocks").len() {
            states.push(<[Fq; 4]>::try_from(&z[5..9]).expect("z_n"));
        }
    }
    assert_eq!(witness.states, states, "the step run's states");

    let close_words = CloseWords::new(g);
    let z = assignment(&meta, "close");
    assert_eq!(witness.close[..], z[9..9 + close_words.count(a.width)], "the close's words, word for word");
    let close = lean_block(&meta, "close");
    assert_eq!(close.assignment(&witness.states[witness.states.len() - 1], &witness.close).expect("every row holds"), z, "the close's local assignment from the rebuilt words");
    let statement = &run["statement"];
    assert_eq!(witness.claim_state, digest(&run["close"]["z_out"]), "the close's output");
    assert_eq!((witness.final_ts, witness.final_root), (Fq::reduce(statement["final_ts"].as_u64().expect("a timestamp")), digest(&statement["final_root"])), "the claim's timestamp and root");
    assert_eq!(digest(&run["proposal"]["final_root"]), witness.final_root, "the FS proposal, the final root");

    let secrets = honest::<Secret<Fq>>(&plan, &steps, &memory, n);
    assert_eq!(secrets.blocks.into_iter().map(|b| b.declassify(Reason::Export)).collect::<Vec<_>>(), witness.blocks, "the blocks on secrets");
    assert_eq!(secrets.close.declassify(Reason::Export), witness.close, "the close on secrets");

    let one = honest::<Fq>(&plan, &steps, &memory, 1);
    assert_eq!(one.blocks, step_words(&meta, &plan), "each block, its step's words");
    let mut each = vec![digest(&run["start"])];
    each.extend(run["steps"].as_array().expect("the steps").iter().map(|s| digest(&s["z_out"])));
    assert_eq!(one.states, each, "a state after each step");
    assert_eq!((one.close, one.claim_state), (witness.close, witness.claim_state), "the same close");
}

/// Each refusal of the honest prover, and the same witness of the same run after them: the prover
/// keeps no state between runs.
#[test]
fn honest_run_refusals() {
    let meta = memory_run_meta();
    let plan = plan(&meta);
    let g = *plan.geometry();
    let steps = inputs(&meta, &plan);
    let wide = MemoryGeometry { w_ts: 6, ..g };
    assert_eq!(OpRecords::<Fq>::encode(&g, &steps[0].ops[..1]).err(), Some(MemoryError::Records), "one slot of two");
    assert_eq!(FinalScan::<Fq>::encode(&g, &final_memory(&meta, &steps)[1..]).err(), Some(MemoryError::Records), "seven cells of eight");

    let ops: Vec<OpRecords<Fq>> = steps.iter().map(|s| OpRecords::encode(&g, &s.ops).expect("slots")).collect();
    let other = OpRecords::<Fq>::encode(&wide, &steps[0].ops).expect("slots of 6-bit stamps");
    let last = FinalScan::<Fq>::encode(&g, &final_memory(&meta, &steps)).expect("cells");
    let narrow = FinalScan::<Fq>::encode(&wide, &final_memory(&meta, &steps)).expect("cells of 6-bit stamps");
    let s = &steps[0];
    let step = |ops| RunStep { ops, app_in: &s.app_in, app_out: &s.app_out, aux: &s.aux };
    let run: Vec<RunStep<'_, Fq>> = ops.iter().map(step).collect();
    let witness = |run: &[RunStep<'_, Fq>], last: &FinalScan<Fq>, n: usize| RunWitness::honest(&plan, run, last, n).err();
    let words = |w: RunWitness<Fq>| (w.blocks, w.close, w.states, w.claim_state);
    let before = words(RunWitness::honest(&plan, &run, &last, 2).expect("the run"));
    for (k, n) in [(0, 1), (4, 0), (3, 2), (4, 3)] {
        assert_eq!(witness(&run[..k], &last, n), Some(MemoryError::RunSteps { got: k, n }), "{k} steps in blocks of {n}");
    }
    let long: Vec<RunStep<'_, Fq>> = (0..g.s_max * g.n + 1).map(|_| step(&ops[0])).collect();
    assert_eq!(witness(&long, &last, 1), Some(MemoryError::RunSteps { got: 9, n: 1 }), "S_max · N + 1 steps");
    assert!(witness(&long[1..], &last, 1).is_none(), "S_max · N steps");
    assert_eq!(witness(&[step(&ops[0]), step(&other)], &last, 2), Some(MemoryError::Records), "another geometry's slots");
    assert_eq!(witness(&run, &narrow, 2), Some(MemoryError::Records), "another geometry's memory");
    let short = RunStep { app_out: &s.app_out[..1], ..step(&ops[1]) };
    assert_eq!(witness(&[step(&ops[0]), short], &last, 2), Some(MemoryError::App), "an output state of another width");
    assert_eq!(words(RunWitness::honest(&plan, &run, &last, 2).expect("the run")), before, "the same witness after the refusals");
}

pub(super) struct Golden {
    pub(super) plan: MemoryPlan,
    pub(super) n: usize,
    states: [[Fq; 4]; 4],
    initial: Vec<Fq>,
    final_state: Vec<Fq>,
    final_ts: Fq,
    final_root: [Fq; 4],
}

impl Golden {
    pub(super) fn new(meta: &Value) -> Golden {
        let (run, statement) = (&meta["run"], &meta["run"]["statement"]);
        Golden {
            plan: plan(meta),
            n: num(&meta["step"]["layout"]["steps"]),
            states: [digest(&run["start"]), digest(&run["blocks"][1]["z_out"]), digest(&run["close"]["z_in"]), digest(&run["close"]["z_out"])],
            initial: field(&statement["initial"]),
            final_state: field(&statement["final"]),
            final_ts: Fq::reduce(statement["final_ts"].as_u64().expect("a timestamp")),
            final_root: digest(&statement["final_root"]),
        }
    }

    pub(super) fn claim(&self) -> WholeRunClaim<'_> {
        WholeRunClaim { initial: &self.initial, final_state: &self.final_state, final_ts: self.final_ts, final_root: self.final_root }
    }

    fn runs(&self, steps: u32, close: u32) -> (IvcRun, IvcRun) {
        let [z0, zn, close_in, close_out] = self.states;
        (IvcRun { steps, z0, zn }, IvcRun { steps: close, z0: close_in, zn: close_out })
    }
}

#[test]
fn whole_run_checks_on_the_golden_run() {
    let golden = Golden::new(&memory_run_meta());
    let (plan, n, claim) = (&golden.plan, golden.n, golden.claim());
    let (run, close) = golden.runs(2, 1);
    assert_eq!(whole_run_checks(plan, n, &run, &close, &claim), Ok(()), "the golden run, two IVC steps of two Nebula steps");
    assert_eq!(whole_run_checks(plan, 1, &IvcRun { steps: 4, ..run }, &close, &claim), Ok(()), "and four IVC steps of one");
    for (steps, n, holds) in [(0, 2, false), (4, 2, true), (5, 2, false), (8, 1, true), (9, 1, false), (1, 9, false), (2, 0, false)] {
        let got = whole_run_checks(plan, n, &IvcRun { steps, ..run }, &close, &claim);
        assert_eq!(got, if holds { Ok(()) } else { Err(WholeRunReject::Steps) }, "{steps} IVC steps of {n}, against S_max · N = 8");
    }
    assert_eq!(whole_run_checks(plan, n, &IvcRun { z0: run.zn, ..run }, &close, &claim), Err(WholeRunReject::Start), "another z_0");
    let other = [Fq::ONE, Fq::ZERO];
    assert_eq!(whole_run_checks(plan, n, &run, &close, &WholeRunClaim { initial: &other, ..claim }), Err(WholeRunReject::Start), "another initial state");
    for steps in [0, 2] {
        assert_eq!(whole_run_checks(plan, n, &run, &IvcRun { steps, ..close }, &claim), Err(WholeRunReject::CloseSteps), "a close of {steps} steps");
    }
    assert_eq!(whole_run_checks(plan, n, &run, &IvcRun { z0: run.z0, ..close }, &claim), Err(WholeRunReject::Link), "a close from another state");
    let root = [golden.final_root[0] + Fq::ONE, golden.final_root[1], golden.final_root[2], golden.final_root[3]];
    let wrong = [
        ("final state", WholeRunClaim { final_state: &other, ..claim }),
        ("final timestamp", WholeRunClaim { final_ts: golden.final_ts + Fq::ONE, ..claim }),
        ("final root", WholeRunClaim { final_root: root, ..claim }),
    ];
    for (what, claim) in wrong {
        assert_eq!(whole_run_checks(plan, n, &run, &close, &claim), Err(WholeRunReject::Claim), "another {what}");
    }
}

#[test]
fn a_forged_claim_fails_with_every_hash_recomputed() {
    let meta = memory_run_meta();
    let golden = Golden::new(&meta);
    let (plan, n, claim) = (&golden.plan, golden.n, golden.claim());
    let (run, close) = golden.runs(2, 1);
    let steps = inputs(&meta, plan);
    let memory = final_memory(&meta, &steps);
    let g = *plan.geometry();

    let image = |k: &str| meta[k].as_array().expect("an image").iter().map(|v| v.as_u64().expect("a word") as u32).collect::<Vec<u32>>();
    let mut rom = image("rom");
    rom[3] ^= 1;
    let images = MemoryPlan::new(g, rom, image("ram")).expect("other images");
    assert_ne!(images.d_init(), plan.d_init());
    let forged = honest::<Fq>(&images, &steps, &memory, n);
    let (z0, zn) = (forged.states[0], forged.states[forged.states.len() - 1]);
    let forged_claim = WholeRunClaim { final_ts: forged.final_ts, final_root: forged.final_root, ..claim };
    let forged_run = IvcRun { steps: 2, z0, zn };
    let forged_close = IvcRun { steps: 1, z0: zn, zn: forged.claim_state };
    assert_eq!(whole_run_checks(&images, n, &forged_run, &forged_close, &forged_claim), Ok(()), "the forger's run, under its own images");
    assert_eq!(whole_run_checks(plan, n, &forged_run, &forged_close, &forged_claim), Err(WholeRunReject::Start), "under the verifier's");
    let other_init = claim_digest(&golden.final_state, golden.final_ts, &golden.final_root, &images.d_init());
    assert_eq!(whole_run_checks(plan, n, &run, &IvcRun { zn: other_init, ..close }, &claim), Err(WholeRunReject::Claim), "a close of another initial root");

    let block = lean_block(&meta, "close");
    let honest_close = honest::<Fq>(plan, &steps, &memory, n).close;
    let mut later = honest_close.clone();
    later[1] += Fq::ONE;
    let later_in = run_state_digest(&golden.final_state, &later[..28]);
    let out = block.assignment(&later_in, &later).expect("the close's rows do not read the timestamp");
    let later_claim = WholeRunClaim { final_ts: golden.final_ts + Fq::ONE, ..claim };
    assert_eq!(out[5..9], claim_digest(&golden.final_state, later_claim.final_ts, &golden.final_root, &plan.d_init()), "the close outputs the forged claim");
    let later_close = IvcRun { steps: 1, z0: later_in, zn: out[5..9].try_into().expect("z_n") };
    assert_eq!(whole_run_checks(plan, n, &run, &later_close, &later_claim), Err(WholeRunReject::Link), "a later final timestamp");

    let mut moved = honest_close;
    moved[15] += Fq::ONE;
    let moved_in = run_state_digest(&golden.final_state, &moved[..28]);
    assert!(matches!(block.assignment(&moved_in, &moved), Err(PackageError::Row { .. })), "a carry's FS proposal off its FS root fails a row");
    let mut altered = memory.clone();
    altered[0].value ^= 1;
    let forged = honest::<Fq>(plan, &steps, &altered, n);
    assert_ne!(forged.final_root, golden.final_root);
    assert!(matches!(block.assignment(&forged.states[forged.states.len() - 1], &forged.close), Err(PackageError::Row { .. })), "an altered final memory fails the close's product rows");
    let rerooted = WholeRunClaim { final_root: forged.final_root, ..claim };
    assert_eq!(whole_run_checks(plan, n, &run, &close, &rerooted), Err(WholeRunReject::Claim), "another final root, against the proven close");
}

#[test]
fn a_secret_run_makes_its_states_and_claim_public() {
    let meta = memory_run_meta();
    let golden = Golden::new(&meta);
    let (plan, n) = (&golden.plan, golden.n);
    let steps = inputs(&meta, plan);
    let memory = final_memory(&meta, &steps);
    let public = honest::<Secret<Fq>>(plan, &steps, &memory, n).public();
    let [z0, zn, close_in, close_out] = golden.states;
    let want = RunPublic { states: vec![z0, digest(&meta["run"]["blocks"][0]["z_out"]), zn], claim_state: close_out, final_ts: golden.final_ts, final_root: golden.final_root };
    assert_eq!(public, want, "the states, the close's output and the claim");
    let (run, close) = (IvcRun { steps: 2, z0: public.states[0], zn: public.states[2] }, IvcRun { steps: 1, z0: close_in, zn: public.claim_state });
    let claim = WholeRunClaim { final_ts: public.final_ts, final_root: public.final_root, ..golden.claim() };
    assert_eq!(whole_run_checks(plan, n, &run, &close, &claim), Ok(()), "which the checks accept");
}
