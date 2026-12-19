//! Lean's package for `F'` at v1 (`vectors/lane_package/`, DR-018 Phases 6 and 9b, DR-030), `F'`
//! alone: the CCS reads back to its own words and no further, and the witness program gives `F'`'s
//! columns of the golden step's assignment word for word, every row holding (`tests::lane_ivc`).
//! Then the loader's rules, on small programs. The application's block and the assembly are
//! `tests::assembly`.

use std::vec;
use std::vec::Vec;

use pgl_arith::{Fq, Q};
use pgl_testvec::{Value, golden_words, package_file};

use super::row_ccs;
use crate::circuit::ccs::{Ccs, Cell};
use crate::circuit::fprime::package::{BatchError, LeanBlock, Package, PackageError};
use crate::folding::Span;
use crate::support::wire::FormatError;

pub(super) fn lean((ccs, witness, inputs): (Vec<u8>, Vec<u8>, usize)) -> Package {
    Package::from_bytes(&ccs, &witness, inputs).expect("the package loads")
}

pub(super) fn words(bytes: &[u8]) -> Vec<u64> {
    bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect()
}

fn bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

/// A circuit's package against its metadata: its size, matrices and state width, its columns and
/// rows, the CCS read back to its file and refused with a word more, and the witness program's
/// assignment of the circuit's columns of its golden step word for word, every row holding. A
/// wrong `h_in`, or a `z_{i+1}` that `x` does not hash, fails a row.
pub(super) fn circuit_is_leans(meta: &Value, pkg: &Package) {
    let num = |k: &str| meta[k].as_u64().unwrap_or_else(|| panic!("no `{k}`")) as usize;
    let s = pkg.ccs().summary();
    assert_eq!((1usize << s.log_rows(), 1usize << s.log_cols()), (num("rows"), num("columns")), "the CCS's rows and columns");
    assert_eq!((s.s() as usize, s.state_width() as usize), (num("matrices"), num("state_width")));
    assert_eq!((pkg.columns(), pkg.rows(), pkg.inputs()), (num("circuit_columns"), 8 + num("circuit_rows"), num("circuit_inputs")), "the circuit's columns, its rows after the link rows, and its inputs");
    let mut file = package_file(meta, "ccs");
    assert!(pkg.ccs().to_bytes() == file, "the CCS reads back to its file");
    file.extend([0; 8]);
    assert_eq!(Ccs::from_bytes(&file).err(), Some(FormatError::Length), "nothing may follow the state width");

    // The golden assignment is the circuit's columns, then the block's own.
    let z = words(&package_file(meta, "assignment"));
    let off = num("circuit_offset");
    let inputs: Vec<Fq> = z[off..off + pkg.inputs()].iter().map(|&v| Fq::from_canonical(v).expect("canonical")).collect();
    let got = pkg.assignment(&inputs).expect("every row holds");
    assert_eq!(got.iter().map(|v| v.get()).collect::<Vec<_>>(), z[..off + pkg.columns()], "the circuit's columns of the golden step's assignment, word for word");
    let gold = |k: &str| golden_words(meta, k);
    assert_eq!([&z[1..5], &z[5..9]], [&gold("h_in")[..], &gold("x")[..]], "the public states are h_in and x");

    let mut wrong = inputs.clone();
    wrong[0] += Fq::ONE;
    assert!(matches!(pkg.assignment(&wrong), Err(PackageError::Row { .. })), "a wrong h_in fails a row");
    let layout = meta["layout"].as_array().expect("layout");
    let z_next = layout.iter().find(|f| f["name"] == "z_next").expect("z_next")["column"].as_u64().expect("a column") as usize;
    let mut wrong = inputs.clone();
    wrong[z_next] += Fq::ONE;
    assert!(matches!(pkg.assignment(&wrong), Err(PackageError::Row { .. })), "a z_(i+1) that x does not hash fails a row");
    assert_eq!(pkg.assignment(&inputs[1..]), Err(PackageError::Inputs { want: pkg.inputs(), got: pkg.inputs() - 1 }));
}

/// A 4 × 4 CCS without cells, so every assignment satisfies it, and state width 0: room for 3
/// circuit columns after the constant.
fn empty_ccs() -> Vec<u8> {
    row_ccs(4, [], 0).to_bytes()
}

fn load(program: &[u64], inputs: usize) -> Result<Package, PackageError> {
    Package::from_bytes(&empty_ccs(), &bytes(program), inputs)
}

/// One batch at column `start` of `count` expressions, each `expr`.
fn batch(start: u64, count: u64, expr: &[u64]) -> Vec<u64> {
    let mut out = vec![start, count, 0];
    for _ in 0..count {
        out.extend(expr);
    }
    out
}

#[test]
fn of_nat_follows_lean() {
    let ten = [0, 10];
    let program = [
        &[0, 3, 0][..],
        &[7, 1, 1, 0][..],
        &ten,
        &[7, 1, 0, 0][..],
        &ten,
        &[7, 2, 0, 3, 1, 2][..],
        &ten,
    ]
    .concat();
    let pkg = load(&program, 0).expect("loads");
    let z = pkg.assignment(&[]).expect("no rows to fail");
    assert_eq!(z, [1, 10, 0, 1].map(Fq::reduce), "10 % 0 = 10, 10 / 0 = 0, 10 / 3 % 2 = 1");
}

/// `ofLimbs` applies its steps to `Σ_k limb_k q^k`, then reduces mod q. The first value fits a
/// `u128` and is computed here; the second, `(q^5 − 1) / (2^64 − 1) mod q`, is Python's.
#[test]
fn of_limbs_follows_lean() {
    let (a, b) = (Q - 1, Q - 2);
    let top = [0, Q - 1].repeat(5);
    let program = [
        &[0, 2, 0][..],
        &[8, 2, 2, 0, 7, 1, 11, 0, a, 0, b][..],
        &[8, 5, 1, 0, u64::MAX][..],
        &top,
    ]
    .concat();
    let pkg = load(&program, 0).expect("loads");
    let z = pkg.assignment(&[]).expect("no rows to fail");
    let n = u128::from(a) + u128::from(Q) * u128::from(b);
    assert_eq!(z, [1, (n / 7 % 11) as u64, 11_316_495].map(Fq::reduce));
}

#[test]
fn loader_rules() {
    let reads = |col: u64| [1, 0, 1, col, 1];
    assert!(load(&batch(1, 1, &reads(0)), 1).is_ok(), "a value may read the inputs");
    let broken = |program: &[u64], inputs: usize, batch: usize, start: usize, rule: BatchError| {
        assert_eq!(load(program, inputs).err(), Some(PackageError::Batch { batch, start, rule }), "{rule:?}");
    };
    broken(&batch(1, 1, &reads(1)), 1, 0, 1, BatchError::Reads { column: 1 });
    broken(&batch(1, 2, &reads(2)), 1, 0, 1, BatchError::Reads { column: 2 });
    let later = [batch(1, 1, &[0, 5]), batch(2, 1, &reads(3))].concat();
    broken(&later, 1, 1, 2, BatchError::Reads { column: 3 });
    broken(&batch(2, 1, &[0, 5]), 1, 0, 1, BatchError::Start { found: 2 });
    let two = [batch(1, 1, &[0, 5]), batch(3, 1, &[0, 5])].concat();
    broken(&two, 1, 1, 2, BatchError::Start { found: 3 });
    broken(&[0, 1, 2], 0, 0, 0, BatchError::RecipeTag { tag: 2 });
    broken(&batch(0, 1, &[9, 0]), 0, 0, 0, BatchError::ExprTag { tag: 9 });
    let limbs = |n: u64, step: [u64; 2]| [vec![8, n, 1], step.to_vec(), [0, 1].repeat(n as usize)].concat();
    assert!(load(&batch(0, 1, &limbs(5, [0, 5])), 0).is_ok(), "5 limbs");
    broken(&batch(0, 1, &limbs(6, [0, 5])), 0, 0, 0, BatchError::Limbs { limbs: 6 });
    broken(&batch(0, 1, &limbs(2, [0, 0])), 0, 0, 0, BatchError::ZeroStep);
    broken(&batch(0, 1, &limbs(2, [1, 0])), 0, 0, 0, BatchError::ZeroStep);
    broken(&batch(0, 1, &limbs(2, [2, 5])), 0, 0, 0, BatchError::StepKind { kind: 2 });
    broken(&[0, 149, 1, 16], 0, 0, 0, BatchError::TraceColumns { columns: 149 });
    broken(&[0, 150, 1, 15], 0, 0, 0, BatchError::TraceForms { forms: 15 });
    let trace_reads = [vec![0, 150, 1, 16], [0, 0].repeat(15), vec![0, 1, 7, 1]].concat();
    broken(&trace_reads, 0, 0, 0, BatchError::Reads { column: 7 });
    let start = usize::try_from(Q - 1).unwrap_or(usize::MAX);
    let overflowing_trace = [vec![start as u64, 150, 1, 16], [0, 0].repeat(16)].concat();
    broken(&overflowing_trace, start, 0, start, BatchError::Index);
    let deep: Vec<u64> = [vec![0, 1, 0], [5, 2].repeat(33), vec![0, 3]].concat();
    broken(&deep, 0, 0, 0, BatchError::Depth);
    let shallow: Vec<u64> = [vec![0, 1, 0], [5, 2].repeat(32), vec![0, 3]].concat();
    assert!(load(&shallow, 0).is_ok(), "32 nested powers");
    assert_eq!(load(&batch(0, 1, &[0]), 0).err(), Some(PackageError::Format(FormatError::Length)), "a cut expression");
    assert_eq!(load(&batch(0, 4, &[0, 5]), 0).err(), Some(PackageError::Width), "4 columns after the constant");
    assert_eq!(load(&[], usize::MAX).err(), Some(PackageError::Width), "more inputs than columns");
    assert_eq!(load(&[0, 1, 0, 0, u64::MAX], 0).err(), Some(PackageError::Format(FormatError::NonCanonical)));
}

/// Every cell reads the circuit's own columns, which the assembly relies on: a block's own
/// columns come after them. Here the circuit is the constant and 2 columns.
#[test]
fn cells_read_the_circuits_columns() {
    let ccs = |col: u32| row_ccs(4, [vec![Cell { row: 1, col, val: Fq::ONE }]], 0).to_bytes();
    let program = batch(0, 2, &[0, 5]);
    let pkg = Package::from_bytes(&ccs(2), &bytes(&program), 0).expect("column 2 is the circuit's");
    assert_eq!(pkg.rows(), 2, "up to the last row with a cell");
    assert_eq!(Package::from_bytes(&ccs(3), &bytes(&program), 0).err(), Some(PackageError::Width), "column 3 is past them");
}

/// The row check's memory follows the cells: 64 empty matrices at `2^30` rows load and pass, where
/// a value per row and matrix would take 512 GiB. One cell at the last row is checked.
#[test]
fn row_check_reads_only_rows_with_cells() {
    let size = 1u64 << 30;
    let mut words = vec![size, size, 64, 1, 1, 1, 0];
    words.extend([0].repeat(64));
    let pkg = Package::from_bytes(&bytes(&words), &[], 0).expect("loads");
    assert_eq!(pkg.assignment(&[]).map(|z| z.len()), Ok(1), "no cells, no failing row");
    let one = [size, size, 1, 1, 1, 1, 0, 1, size - 1, 0, 1];
    let pkg = Package::from_bytes(&bytes(&one), &[], 0).expect("loads");
    assert_eq!(pkg.assignment(&[]), Err(PackageError::Row { row: (size - 1) as usize }), "1 · z_0 = 1 is not 0");
}

/// A matrix out of row order is checked as if it were in order: each row's cells are summed
/// wherever they lie, and the failing row reported is the lowest. Row 2's two cells in `A` cancel,
/// so it holds only when they are summed together.
#[test]
fn row_check_sums_a_rows_cells_out_of_order() {
    let cell = |row, val| Cell { row, col: 0, val };
    let (one, minus) = (Fq::ONE, Fq::ZERO - Fq::ONE);
    let package = |c: Vec<Cell>| {
        let a = vec![cell(2, one), cell(0, one), cell(2, minus)];
        let b = vec![cell(2, one), cell(0, one)];
        let ccs = row_ccs(4, [a, b, c], 0).to_bytes();
        Package::from_bytes(&ccs, &[], 0).expect("loads")
    };
    assert_eq!(package(vec![cell(0, one)]).assignment(&[]).map(|z| z.len()), Ok(1), "row 2's cells in A cancel");
    assert_eq!(package(vec![cell(2, one), cell(0, one)]).assignment(&[]), Err(PackageError::Row { row: 2 }));
    assert_eq!(package(vec![cell(2, one)]).assignment(&[]), Err(PackageError::Row { row: 0 }), "the lowest failing row");
}

#[test]
fn initial_package_matches_assignment_and_first_rejected_row() {
    let meta = pgl_testvec::lane_package_meta();
    let package = super::lane_ivc::lane_v1();
    let wire = words(&package_file(&meta, "assignment"));
    let offset = 1 + 2 * package.state_width();
    let input: Vec<_> = wire[offset..offset + package.inputs()].iter().map(|&v| Fq::from_canonical(v).unwrap()).collect();
    let head = crate::lifecycle::slot_head(package.state_width());
    let end = head + 3 * package.state_width();
    let cache = std::sync::OnceLock::new();
    let run = |v: &[Fq]| package.initial_assignment(&cache, v, head, end);
    let expected = package.assignment(&input).unwrap();
    assert_eq!(run(&input).unwrap(), expected);
    for i in [0, 1, 2 * package.state_width(), head - 1, head, end - 1, end, input.len() - 1] {
        let mut changed = input.clone();
        changed[i] += Fq::ONE;
        assert_eq!(run(&changed), package.assignment(&changed), "input {i}");
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if std::env::var_os("PGL_FIXED_COMMIT_TILES").is_some() {
            let public = 2 * package.state_width();
            assert_eq!(cache.get().unwrap().covers_slot(&changed, public, head, end), i < public || (head..end).contains(&i));
        }
    }
    assert_eq!(run(&input[1..]), package.assignment(&input[1..]));
    assert_eq!(run(&input).unwrap(), expected);
}

/// A block of state width 1 and one private word: local columns `1`, `z_i`, `z_{i+1}`, the word,
/// then the program's one column, in a batch that starts at column 4.
fn load_block(program: &[u64]) -> Result<LeanBlock, PackageError> {
    LeanBlock::from_bytes(&row_ccs(8, [], 1).to_bytes(), &bytes(program), &bytes(&[0, 0]), 1, &[(Span::Lane, 2)])
}

#[test]
fn block_loader_names_the_broken_rule() {
    let reads = |col: u64| [1, 0, 1, col, 1];
    let broken = |program: &[u64], batch: usize, start: usize, rule: BatchError| {
        assert_eq!(load_block(program).err(), Some(PackageError::Batch { batch, start, rule }), "{rule:?}");
    };
    for col in [0, 1, 3] {
        assert!(load_block(&batch(4, 1, &reads(col))).is_ok(), "a value may read 1, z_i and the word");
    }
    broken(&batch(4, 1, &reads(4)), 0, 4, BatchError::Reads { column: 4 });
    broken(&batch(4, 2, &reads(5)), 0, 4, BatchError::Reads { column: 5 });
    broken(&batch(4, 1, &reads(2)), 0, 4, BatchError::ReadsNextState { column: 2 });
    let later_bad_tag = [batch(4, 1, &reads(2)), batch(5, 1, &[9])].concat();
    broken(&later_bad_tag, 1, 5, BatchError::ExprTag { tag: 9 });
    let nested = [vec![2], reads(3).to_vec(), vec![5, 2], reads(2).to_vec()].concat();
    let second = [batch(4, 1, &reads(3)), batch(5, 1, &nested)].concat();
    broken(&second, 1, 5, BatchError::ReadsNextState { column: 2 });

    let of_nat = [vec![7, 1, 0, 2], reads(3).to_vec()].concat();
    let no_steps = [vec![7, 0], reads(3).to_vec()].concat();
    let of_limbs = [vec![8, 1, 0], reads(3).to_vec()].concat();
    for natural in [of_nat, no_steps, of_limbs] {
        let program = [batch(4, 1, &reads(3)), batch(5, 1, &natural)].concat();
        broken(&program, 1, 5, BatchError::NaturalNumber);
        assert!(Package::from_bytes(&row_ccs(16, [], 1).to_bytes(), &bytes(&program), 4).is_ok(), "F' may use the natural-number steps");
    }
    broken(&batch(3, 1, &reads(0)), 0, 4, BatchError::Start { found: 3 });
}

#[test]
fn block_loader_tracks_columns_through_a_poseidon_trace() {
    let ccs = row_ccs(256, [], 1).to_bytes();
    let load = |program: &[u64]| LeanBlock::from_bytes(&ccs, &bytes(program), &bytes(&[0, 0]), 1, &[(Span::Field, 152)]);
    let trace = |column| [vec![4, 150, 1, 16], [0, 0].repeat(15), vec![0, 1, column, 1]].concat();
    let program = |input, output| [trace(input), batch(154, 1, &[1, 0, 1, output, 1])].concat();
    assert!(load(&program(3, 153)).is_ok());
    for (program, batch, start) in [(program(2, 153), 0, 4), (program(3, 2), 1, 154)] {
        let rule = BatchError::ReadsNextState { column: 2 };
        assert_eq!(load(&program).err(), Some(PackageError::Batch { batch, start, rule }));
    }
}

#[test]
fn a_field_power_computes_an_inverse_and_the_row_excludes_zero() {
    let cell = |col| vec![Cell { row: 0, col, val: Fq::ONE }];
    let ccs = row_ccs(8, [cell(3), cell(4), cell(0)], 1).to_bytes();
    let witness = batch(4, 1, &[5, Q - 2, 1, 0, 1, 3, 1]);
    let block = LeanBlock::from_bytes(&ccs, &bytes(&witness), &bytes(&[0, 0]), 1, &[(Span::Field, 2)]).unwrap();
    let x = Fq::reduce(7);
    let execute = |word| block.execute(&[Fq::ONE], &[crate::Secret::new(word)]);
    assert_eq!(execute(x).unwrap().declassify(crate::support::backend::Reason::Export)[4], x.inv());
    assert_eq!(execute(Fq::ZERO).err(), Some(crate::ExecuteError::Unsatisfied));
}
