//! The assembler's rejections, one per rule (DR-018 Phase 9b, DR-030): a block of another kind or
//! width and each broken cell against Lean's `F'` (`vectors/lane_package/`), and a block that does
//! not fit and a package without the state on small circuits on the lane cube. The reference block
//! against Lean's and the golden assembly are `tests::lane_ivc`'s.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, Fq};

use super::lane_ivc::lane_v1;
use super::on_fields;
use crate::folding::Span;
use crate::circuit::fprime::assembly::{AssemblyError, CellRule, LaneAssembly};
use crate::circuit::ccs::builder::{Affine, Pow7, Row, StepBuilder, StepCircuit};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::circuit::apps::chain;
use crate::circuit::fprime::package::Package;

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
