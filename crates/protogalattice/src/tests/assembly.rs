//! The assembler's rejections, one per rule (DR-018 Phase 9b, DR-030): a block of another kind or
//! width and each broken cell against Lean's `F'` (`vectors/lane_package/`), and a block that does
//! not fit and a package without the state on small circuits on the lane cube. The reference block
//! against Lean's and the golden assembly are `tests::lane_ivc`'s.
//!
//! DR-037's whole-run step block joined to cells (`JoinedBlock`, Lean's `RunBlock.joined`) on the
//! golden run (`vectors/memory_run/`), the block of two steps and a copy of the cells a step: the
//! joined CCS is the step block's cells, then each copy's on the joined block's rows and columns,
//! copy `k` on step `k`'s words; it holds on the honest prover's words of each golden block, and a
//! wrong slot word or a cell that disagrees with one fails a row; a cell that reads a word outside
//! the view, or a circuit of another kind or state width, is refused; and the joined block attaches
//! to v1's `F'` on the step block's spans and then each copy's.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, Fq};

use super::lane_ivc::lane_v1;
use super::{memory_run, on_fields};
use crate::folding::Span;
use crate::circuit::fprime::assembly::{AssemblyError, CellRule, JoinedBlock, LaneAssembly};
use crate::support::backend::{Reason, Secret};
use crate::circuit::ccs::builder::{Affine, ExecuteError, Pow7, Row, StepBuilder, StepCircuit};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::circuit::apps::chain;
use crate::circuit::memory::{AppShape, MemoryGeometry, RunWords};
use crate::circuit::fprime::package::{LeanBlock, Package};

fn attach(block: StepCircuit) -> Result<LaneAssembly, AssemblyError> {
    on_fields(lane_v1().clone(), block)
}

/// A package of the row `a·b + s^7 = c` on the lane cube, `64 · cols` rows and `cols` columns,
/// with state width `w`, one cell `A(0, 1) = 1` and an input slot of `inputs` columns.
fn lane_package(cols: usize, w: usize, inputs: usize) -> Package {
    let mut matrices = vec![vec![Cell { row: 0, col: 1, val: Fq::ONE }]];
    matrices.resize(row::MATRICES, Vec::new());
    let ccs = Ccs::unpadded(64 * cols, cols, matrices, row::terms(), w).expect("a CCS on the lane cube").to_bytes();
    Package::from_bytes(&ccs, &[], inputs).expect("loads")
}

/// A step on a state of `w` whose next state is its state, with `private` private inputs and
/// `asserts` assertions that read nothing.
fn identity(w: usize, private: usize, asserts: usize) -> StepCircuit {
    let mut b = StepBuilder::new(Row, w, private);
    for _ in 0..asserts {
        b.assert_eq(Fq::ZERO, Fq::ZERO);
    }
    let z: Vec<Affine> = b.input_state().into_iter().map(Affine::from).collect();
    b.finish(&z).expect("a well-formed step")
}

#[test]
fn assembler_rejects_another_kind_or_width() {
    let mut b = StepBuilder::new(Pow7, 4, 0);
    let z = b.input_state();
    let x = b.pow7(z[0]);
    let pow7 = b.finish(&[x.into(), z[1].into(), z[2].into(), z[3].into()]).expect("a Pow7 step");
    assert_eq!(attach(pow7).err(), Some(AssemblyError::RowKind), "a Pow7 block");
    assert_eq!(attach(identity(2, 0, 0)).err(), Some(AssemblyError::StateWidth { expected: 4, found: 2 }));
}

/// Each invariant of `StepBuilder`'s, broken in the reference block alone. `C` holds one cell per
/// gate row, the gate's column, and row 0's S-box input in `S` is the constant and `z_i`'s four
/// columns.
#[test]
fn assembler_rejects_each_broken_cell() {
    let block = chain::circuit();
    let edit = |l: usize, f: &dyn Fn(&mut Vec<Cell>)| {
        let mut m = block.ccs().matrices().to_vec();
        f(&mut m[l]);
        attach(block.with_matrices(m)).err()
    };
    let rule = |matrix, cell, rule| Some(AssemblyError::Cell { matrix, cell, rule });
    assert!(attach(block.clone()).is_ok(), "the block as built");
    let (c, s) = (row::C as usize, row::S as usize);
    assert_eq!(edit(c, &|m| m.swap(0, 1)), rule(c, 1, CellRule::RowOrder), "row 1 before row 0");
    assert_eq!(edit(s, &|m| m.swap(0, 1)), rule(s, 1, CellRule::ColumnOrder), "column 1 before column 0");
    assert_eq!(edit(s, &|m| m[1].col = m[0].col), rule(s, 1, CellRule::ColumnOrder), "two cells on one column");
    assert_eq!(edit(s, &|m| m[0].val = Fq::ZERO), rule(s, 0, CellRule::Zero));
    assert_eq!(edit(c, &|m| m[0].col = 159), rule(c, 0, CellRule::Column), "column 9 + 150");
    let end = block.ccs().matrices()[c].len();
    assert_eq!(edit(c, &|m| m.push(Cell { row: 154, col: 9, val: Fq::ONE })), rule(c, end, CellRule::Row), "row 154, past the used rows");
}

/// A block fits when its rows fit after the circuit's and its own columns, an element each, take
/// at most the witness's elements after the circuit's, here on `2^13` rows, so `2^7` elements, and
/// `2^7` columns, the circuit's one row and 25 input columns, the smallest slot that holds
/// `z_{i+1}`. The identity block on 4 elements takes 4 rows and its private inputs as its own
/// columns. A block of more own columns widens the assembled CCS to the next power of two.
#[test]
fn assembler_rejects_a_block_that_does_not_fit() {
    let package = lane_package(1 << 7, 4, 25);
    let (rows, cols) = (1 << 13, 1 << 7);
    let attach = |block| on_fields(package.clone(), block);
    let at = *attach(identity(4, 0, 0)).expect("attaches").interface();
    let (free_rows, free_columns) = (rows - at.first_row, cols - at.first_column);
    assert_eq!((at.first_row, at.first_column), (1, 1 + 8 + 25), "after the circuit's row and its columns");
    assert!(attach(identity(4, 0, free_rows - 4)).is_ok(), "{free_rows} rows fit");
    assert_eq!(attach(identity(4, 0, free_rows - 3)).err(), Some(AssemblyError::Rows { needed: rows + 1, size: rows }));
    assert!(attach(identity(4, free_columns, 0)).is_ok(), "{free_columns} own columns fit");
    // F''s columns and the own columns, 41 lanes each, on the 2^7 elements' 2^13 lanes.
    let most = D * cols / 41 - (at.first_column - 1);
    assert!(attach(identity(4, most, 0)).is_ok(), "{most} own field values fit");
    assert_eq!(attach(identity(4, most + 1, 0)).err(), Some(AssemblyError::Elements { needed: cols + 1, size: cols }), "41 lanes too many");
    let spans = [vec![Span::Lane; 64], vec![Span::Field; free_columns - 4]].concat();
    let wide = LaneAssembly::new(package.clone(), identity(4, free_columns + 60, 0), &spans).expect("64 bits on 64 lanes");
    assert_eq!((wide.to_ccs().summary().log_cols(), wide.layout().columns()), (8, 2 * cols), "the CCS widened to 2^8 columns");
}

#[test]
fn batch_uses_the_widest_layout_without_allocating_lanes_for_padding() {
    let package = lane_package(128, 4, 25);
    let single = on_fields(package.clone(), identity(4, 7, 0)).unwrap();
    let small = (identity(4, 7, 0).into(), vec![Span::Field; 7]);
    let large = (identity(4, 140, 0).into(), vec![Span::Lane; 140]);
    let batch = LaneAssembly::batch(package.clone(), vec![small, large]).unwrap();
    assert_eq!(single.layout().columns(), 128);
    assert_eq!(batch.len(), 2);
    for assembly in &batch {
        assert_eq!(assembly.layout().columns(), 256);
        assert_eq!(assembly.to_ccs().summary().log_cols(), 8);
    }
    assert_eq!(batch[0].to_ccs().matrices(), single.to_ccs().matrices());
    assert_eq!(batch[0].layout().spans(), single.layout().spans());
    assert!((128..256).all(|c| batch[0].layout().width(c) == 0));
    let bad = (identity(4, 140, 0).into(), vec![Span::Lane; 139]);
    assert_eq!(LaneAssembly::batch(package, vec![bad]).err(), Some(AssemblyError::Spans { expected: 140, found: 139 }));
}

/// A package whose input slot ends before `z_{i+1}`'s last column: at `w = 1`, `z_i` is input
/// column 8, after `h_in`, `x`, the key, `i` and `z0`, and `z_{i+1}` input column 9.
#[test]
fn assembler_rejects_a_package_without_the_state() {
    assert_eq!(on_fields(lane_package(16, 1, 9), identity(1, 0, 0)).err(), Some(AssemblyError::Slot));
    assert!(on_fields(lane_package(16, 1, 10), identity(1, 0, 0)).is_ok());
}

/// The golden run's step block, its geometry, application shape and Nebula steps.
fn golden_run() -> (pgl_testvec::Value, LeanBlock, MemoryGeometry, AppShape, usize) {
    let meta = pgl_testvec::memory_run_meta();
    let block = memory_run::lean_block(&meta, "step");
    let g = *memory_run::plan(&meta).geometry();
    let (app, n) = (memory_run::app(&meta), memory_run::steps(&meta));
    (meta, block, g, app, n)
}

/// A circuit of state width 0 on a step's `words` words and one own private input `a`: Lean's pad
/// row on slot 0's pad, `pad·pad = pad` (`MemoryApp.padCells`), `a` equal to slot 0's `is_write`,
/// and a gate `s = app_in_0²` on the application's first input word. With `read`, a first row
/// `word = 0` on that word.
fn cells(w: &RunWords, words: usize, read: Option<usize>) -> StepCircuit {
    let mut b = StepBuilder::new(Row, 0, words + 1);
    let x = b.private_inputs();
    if let Some(word) = read {
        b.assert_eq(x[word], Fq::ZERO);
    }
    let pad = x[w.op(0)];
    b.assert_mul(pad, pad, pad);
    b.assert_eq(x[words], x[w.op(0) + 1]);
    b.square(x[w.memory_count()]);
    b.finish(&[]).expect("a circuit of state width 0")
}

/// The joined CCS is the step block's cells, then each copy's, copy `k` on rows `rows + 3k + r`
/// and on step `k`'s words; it holds on the honest words of each golden block, the step block's
/// assignment then each copy's `a` and `s`, and fails when a slot word or an `a` is wrong.
#[test]
fn joined_block_holds_on_the_golden_run() {
    let (meta, block, g, app, n) = golden_run();
    let w = RunWords::new(g);
    let (words, rows, columns) = (w.count(app), block.rows(), block.columns());
    assert_eq!(n, 2, "the golden run's blocks of two steps");
    let joined = JoinedBlock::new(block.clone(), &g, n, app, cells(&w, words, None)).expect("the cells read the view");
    assert_eq!((joined.rows(), joined.columns()), (rows + 6, columns + 4), "three rows and two own columns a copy after the step block's");
    let c = |row: usize, col: usize| Cell { row: row as u32, col: col as u32, val: Fq::ONE };
    let at = |k: usize, word: usize| 9 + w.chained(app, n, k, word);
    // `s = app_in·app_in` puts `app_in` in A and in B, and `a − is_write = 0` is one row in C.
    let theirs: [Vec<Cell>; 4] = core::array::from_fn(|l| {
        (0..2)
            .flat_map(|k| {
                let (r, own) = (rows + 3 * k, columns + 2 * k);
                let (pad, is_write, app_in) = (at(k, w.op(0)), at(k, w.op(0) + 1), at(k, w.memory_count()));
                match l {
                    0 | 1 => vec![c(r, pad), c(r + 2, app_in)],
                    2 => vec![c(r, pad), Cell { val: -Fq::ONE, ..c(r + 1, is_write) }, c(r + 1, own), c(r + 2, own + 1)],
                    _ => vec![],
                }
            })
            .collect()
    });
    for (l, (cells, theirs)) in joined.ccs().matrices().iter().zip(theirs).enumerate() {
        let mine = &block.ccs().matrices()[l];
        assert_eq!(cells[..mine.len()], mine[..], "matrix {l}: the step block's cells first");
        assert_eq!(cells[mine.len()..], theirs[..], "matrix {l}: each copy's cells");
    }

    let public = memory_run::golden_witness::<Fq>(&meta);
    let witness = memory_run::golden_witness::<Secret<Fq>>(&meta);
    let execute = |zi: &[Fq], ws: &[Secret<Fq>], a: [Secret<Fq>; 2]| {
        let inputs: Vec<Secret<Fq>> = ws.iter().copied().chain(a).collect();
        crate::circuit::fprime::assembly::Application::from(joined.clone()).execute(zi, &inputs)
    };
    for (b, honest) in witness.blocks.iter().enumerate() {
        let zi = &public.states[b];
        let word = |ws: &[Secret<Fq>], k: usize, word: usize| ws[w.chained(app, n, k, word)];
        let is_write = [0, 1].map(|k| word(honest, k, w.op(0) + 1));
        let got = execute(zi, honest, is_write).expect("every joined row holds").declassify(Reason::Export);
        let mine = block.execute(zi, honest).expect("the step block holds").declassify(Reason::Export);
        let copy = |k: usize| {
            let app_in = word(honest, k, w.memory_count()).declassify(Reason::Export);
            [is_write[k].declassify(Reason::Export), app_in * app_in]
        };
        assert_eq!(got, [&mine[..], &copy(0), &copy(1)].concat(), "block {b}: the step block's assignment, then each copy's a and s");

        for k in 0..2 {
            let mut wrong = honest.to_vec();
            let slot = w.chained(app, n, k, w.op(0) + 1);
            wrong[slot] = Secret::new(Fq::ONE - is_write[k].declassify(Reason::Export));
            assert_eq!(execute(zi, &wrong, is_write).err(), Some(ExecuteError::Unsatisfied), "block {b}, step {k}: a wrong slot word");
            let mut agree = is_write;
            agree[k] = wrong[slot];
            assert_eq!(execute(zi, &wrong, agree).err(), Some(ExecuteError::Unsatisfied), "block {b}, step {k}: a wrong slot word that the copy agrees with");
            let mut other = is_write;
            other[k] = Secret::new(Fq::ONE - is_write[k].declassify(Reason::Export));
            assert_eq!(execute(zi, honest, other).err(), Some(ExecuteError::Unsatisfied), "block {b}, step {k}: an a that is not its slot 0's is_write");
        }
    }
}

/// A cell may read column 0, the operation slots' words, the application's words and its own
/// columns, and no other word: not the carry, the timestamp bits, a product or a challenge. A
/// circuit of another kind or state width is refused.
#[test]
fn joined_block_reads_only_the_view() {
    let (_, block, g, app, n) = golden_run();
    let (w, g) = (RunWords::new(g), &g);
    let words = w.count(app);
    let mine = block.ccs().matrices()[row::C as usize].len();
    let join = |read| JoinedBlock::new(block.clone(), g, n, app, cells(&w, words, read)).err();
    for word in [w.op(0), w.ts_bits() - 1, w.memory_count(), words - 1, words] {
        assert_eq!(join(Some(word)), None, "word {word}, in the view");
    }
    for word in [0, w.op(0) - 1, w.ts_bits(), w.memory_count() - 1] {
        assert_eq!(join(Some(word)), Some(AssemblyError::View { matrix: row::C as usize, cell: mine }), "word {word}, outside the view");
    }
    let mut b = StepBuilder::new(Row, 4, words);
    let z: Vec<Affine> = b.input_state().into_iter().map(Affine::from).collect();
    let x = b.private_inputs();
    b.assert_eq(x[w.op(0)], Fq::ZERO);
    let stateful = b.finish(&z).expect("a step");
    assert_eq!(JoinedBlock::new(block.clone(), g, n, app, stateful).err(), Some(AssemblyError::StateWidth { expected: 0, found: 4 }));
    let mut b = StepBuilder::new(Pow7, 0, words);
    let x = b.private_inputs();
    b.pow7(x[w.op(0)]);
    assert_eq!(JoinedBlock::new(block.clone(), g, n, app, b.finish(&[]).expect("a Pow7 circuit")).err(), Some(AssemblyError::RowKind));
    let short = cells(&w, words - 2, None);
    assert_eq!(JoinedBlock::new(block.clone(), g, n, app, short).err(), Some(AssemblyError::Inputs { expected: words, found: words - 1 }), "fewer inputs than a step's words");
    let wide = AppShape { width: app.width + 1, ..app };
    assert_eq!(JoinedBlock::new(block.clone(), g, n, wide, cells(&w, words, None)).err(), Some(AssemblyError::Words { expected: w.chain_count(wide, n), found: block.words() }), "another application's block");
    assert_eq!(JoinedBlock::new(block.clone(), g, 1, app, cells(&w, words, None)).err(), Some(AssemblyError::Words { expected: words, found: block.words() }), "the block of two steps as one of one step");
    assert_eq!(JoinedBlock::new(block.clone(), g, 0, app, cells(&w, words, None)).err(), Some(AssemblyError::Steps), "a block of no step");
}

/// Rust's join is Lean's: the golden step block with a copy a step of the pad row on slot 0's pad,
/// `pad·pad = pad`, is `RunBlock.joinCells` of `MemoryApp.padCells` cell for cell, as Lean emits it
/// (`vectors/memory_run/joined_pad.json`, `RunBlock.joinCells_padCells`).
#[test]
fn joined_block_is_leans_join_cells() {
    let (_, block, g, app, n) = golden_run();
    let meta = pgl_testvec::load_json("memory_run/joined_pad.json");
    let words = super::package::words(&pgl_testvec::package_file(&meta, "cells"));
    let w = RunWords::new(g);
    let mut b = StepBuilder::new(Row, 0, w.count(app));
    let pad = b.private_inputs()[w.op(0)];
    b.assert_mul(pad, pad, pad);
    assert_eq!(meta["app"]["copies"].as_u64(), Some(n as u64), "a copy a step");
    let joined = JoinedBlock::new(block, &g, n, app, b.finish(&[]).expect("the pad's row")).expect("the pad reads the view");
    let mut at = 0;
    for (l, cells) in joined.ccs().matrices().iter().enumerate() {
        let count = words[at] as usize;
        let lean: Vec<Cell> = words[at + 1..at + 1 + 3 * count].chunks(3).map(|t| Cell { row: t[0] as u32, col: t[1] as u32, val: super::fq(t[2]) }).collect();
        assert_eq!(cells[..], lean[..], "matrix {l}, cell for cell");
        at += 1 + 3 * count;
    }
    assert_eq!(at, words.len(), "four matrices and nothing after");
    let num = |k: &str| meta[k].as_u64().unwrap_or_else(|| panic!("no `{k}`")) as usize;
    assert_eq!((joined.columns() - 9, joined.rows()), (num("own_columns"), num("used_rows")), "Lean's own columns and used rows");
}

/// The joined block attaches to v1's `F'` on the step block's spans, Lean's, then its own: the
/// assembled CCS is the step block's assembly, then the circuit's cells, and the layout takes
/// `F'`'s columns and the field spans on 41 lanes each and the lane spans on one.
#[test]
fn joined_block_attaches_to_v1() {
    let (meta, block, g, app, n) = golden_run();
    let w = RunWords::new(g);
    let runs = memory_run::spans(&meta, "step");
    let count = |kind: Span| runs.iter().filter(|&&(s, _)| s == kind).map(|&(_, len)| len).sum::<usize>();
    let alone = LaneAssembly::new(lane_v1().clone(), block.clone(), block.spans()).expect("the step block fits v1 on its spans");
    let joined = JoinedBlock::new(block.clone(), &g, n, app, cells(&w, w.count(app), None)).expect("the cells read the view");
    let spans = joined.spans(&[Span::Lane, Span::Field]);
    assert_eq!(spans.len(), joined.columns() - 9, "the step block's spans, then each copy's");
    let together = LaneAssembly::new(lane_v1().clone(), joined, &spans).expect("the joined block fits v1");
    let mut execution = together.clone_for_execution();
    let key = crate::LaneIvcKey::new(together.clone(), [0; 32]);
    execution.share_execution_rows(&key.prover_setup());
    let crate::circuit::fprime::assembly::Application::Joined(placed) = execution.block() else { unreachable!() };
    assert!(placed.memory().uses_only_placed_rows());
    let zi = memory_run::golden_witness::<Fq>(&meta).states[0];
    let mut words = memory_run::golden_witness::<Secret<Fq>>(&meta).blocks.swap_remove(0);
    assert_eq!(placed.memory().execute(&zi, &words).unwrap().declassify(Reason::Export),
               block.execute(&zi, &words).unwrap().declassify(Reason::Export));
    let slot = w.chained(app, n, 0, w.op(0) + 1);
    words[slot] = Secret::new(Fq::ONE) - words[slot];
    assert_eq!(placed.memory().execute(&zi, &words).err(), Some(ExecuteError::Unsatisfied));
    assert_eq!(block.execute(&zi, &words).err(), Some(ExecuteError::Unsatisfied));
    assert!(placed.memory().uses_only_placed_rows());
    assert_eq!(placed.memory().ccs(), block.ccs());
    assert_eq!(execution.block().ccs(), together.block().ccs());
    assert!(core::ptr::eq(execution.block().ccs(), execution.block().ccs()));
    let (a, b) = (alone.to_ccs(), together.to_ccs());
    for (l, (a, b)) in a.matrices().iter().zip(b.matrices()).enumerate() {
        assert_eq!(b[..a.len()], a[..], "matrix {l}: the step block's assembly first");
        assert!(b[a.len()..].iter().all(|c| c.row as usize >= together.interface().first_row + block.rows()), "matrix {l}: then the circuit's rows");
    }
    let (head, s) = together.layout().spans().expect("a span layout");
    let lanes = s.iter().filter(|&&s| s == Span::Lane).count();
    assert_eq!((lanes, s.len() - lanes), (count(Span::Lane) + 2, count(Span::Field) + 2), "the lane and field spans");
    let (_, alone_spans) = alone.layout().spans().expect("a span layout");
    assert_eq!(&s[..alone_spans.len()], alone_spans, "the step block's spans first");
    assert_eq!(head, together.interface().first_column, "F''s columns first");
}

#[test]
fn a_lean_block_shares_rows_only_with_its_own_setup() {
    let meta = pgl_testvec::memory_run_meta();
    let public = memory_run::golden_witness::<Fq>(&meta);
    let secrets = memory_run::golden_witness::<Secret<Fq>>(&meta);
    for (name, zi, words) in [
        ("step", &public.states[0], &secrets.blocks[0]),
        ("close", public.states.last().unwrap(), &secrets.close),
    ] {
        let block = memory_run::lean_block(&meta, name);
        let attach = || LaneAssembly::new(lane_v1().clone(), block.clone(), block.spans()).unwrap();
        let assembly = attach();
        let mut execution = assembly.clone_for_execution();
        let setup = crate::LaneIvcKey::new(assembly, [0; 32]).prover_setup();

        let mut independent = attach();
        assert_eq!(independent.layout(), setup.layout());
        independent.share_execution_rows(&setup);
        assert!(core::ptr::eq(independent.block().ccs(), block.ccs()));

        execution.share_execution_rows(&setup);
        let crate::Application::Lean(placed) = execution.block() else { unreachable!() };
        assert!(placed.uses_only_placed_rows());
        assert_eq!(
            placed.execute(zi, words).unwrap().declassify(Reason::Export),
            block.execute(zi, words).unwrap().declassify(Reason::Export),
        );
        let mut wrong = words.to_vec();
        wrong[1] = wrong[1] + Fq::ONE;
        assert_eq!(placed.execute(zi, &wrong).err(), Some(ExecuteError::Unsatisfied));
        assert_eq!(block.execute(zi, &wrong).err(), Some(ExecuteError::Unsatisfied));
        assert!(placed.uses_only_placed_rows());
        assert_eq!(placed.ccs(), block.ccs());
    }
}
