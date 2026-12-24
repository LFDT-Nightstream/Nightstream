use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Case, load_json};

use super::{fq, fqs};
use crate::circuit::ccs::builder::{Affine, Row, StepBuilder, StepCircuit};
use crate::circuit::ccs::{Ccs, Cell, Term, combine, row};
use crate::circuit::fprime::assembly::{AssemblyError, CellRule, LaneAssembly};
use crate::circuit::fprime::package::{Package, check_application_rows};
use crate::folding::Span;
use crate::support::backend::Secret;

fn bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn compiled(case: &Case) -> Ccs {
    let app = case.app("ccs");
    let data = case.sub("ccs");
    assert_eq!((app.w, data.u64("state_width")), (4, 4));
    let matrices = app.matrices.into_iter().map(|cells| {
        cells.into_iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()
    }).collect();
    let terms: Vec<_> = app.terms.into_iter()
        .map(|t| Term { coeff: fq(t.coeff), mats: t.mats }).collect();
    assert_eq!(terms, row::terms());
    let ccs = Ccs::unpadded(app.rows, app.cols, matrices, terms, app.w).unwrap();
    let words = data.words("ccs_words");
    assert_eq!(ccs.words().map(Fq::get).collect::<Vec<_>>(), words, "{}", case.str("name"));
    assert_eq!(ccs.word_count(), words.len());
    assert_eq!(Ccs::from_bytes(&bytes(&words)).unwrap(), ccs);
    ccs
}

fn check_rows(ccs: &Ccs, step: &Case, expected: bool) -> Vec<Fq> {
    let z = fqs(step, "assignment");
    assert_eq!(z.len(), ccs.assignment_len());
    let terms = ccs.summary().terms();
    let n = 1usize << ccs.summary().log_rows();
    let mut products = vec![[Fq::ZERO; row::MATRICES]; n];
    for (l, cells) in ccs.matrices().iter().enumerate() {
        for c in cells {
            products[c.row as usize][l] += c.val * z[c.col as usize];
        }
    }
    let failures: Vec<_> = products.iter().enumerate()
        .filter_map(|(i, y)| (combine(terms, y) != Fq::ZERO).then_some(i as u64))
        .collect();
    assert_eq!(failures, step.words("failing_rows"));
    assert_eq!(failures.is_empty(), expected);
    assert_eq!(step.bool("sat"), expected);
    let secret: Vec<_> = z.iter().copied().map(Secret::new).collect();
    assert_eq!(check_application_rows(ccs.matrices(), terms, &secret, n, 1).verdict(), expected);
    z
}

fn check_steps(case: &Case, ccs: &Ccs) {
    let steps = case.list("steps");
    assert_eq!(steps.len(), 2);
    let advice = case.u64("advice_count") as usize;
    let cols = case.u64("cols") as usize;
    for step in steps {
        let z = check_rows(ccs, &step, true);
        assert_eq!(z[0], Fq::ONE);
        assert_eq!(&z[1..5], fqs(&step, "inputs").as_slice());
        assert_eq!(&z[5..9], fqs(&step, "outputs").as_slice());
        assert_eq!(&z[9..9 + advice], fqs(&step, "advice").as_slice());
        assert!(z[cols..].iter().all(|&v| v == Fq::ZERO));
        let has_constant = ccs.matrices()[row::C as usize].iter().any(|c| c.col == 0);
        let columns = has_constant.then_some(0).into_iter().chain(5..cols);
        let rejects = step.list("rejects");
        assert_eq!(rejects.len(), cols - 5 + usize::from(has_constant));
        for (reject, col) in rejects.iter().zip(columns) {
            assert_eq!(reject.u64("column"), col as u64);
            let mut changed = z.clone();
            changed[col] += Fq::ONE;
            assert_eq!(check_rows(ccs, reject, false), changed);
        }
    }
}

fn block_for_assembly(ccs: &Ccs, advice: usize, gates: usize) -> StepCircuit {
    let mut builder = StepBuilder::new(Row, 4, advice);
    for _ in 0..gates {
        builder.mul(Fq::ZERO, Fq::ZERO);
    }
    let outputs: Vec<_> = builder.input_state().into_iter().map(Affine::from).collect();
    builder.finish(&outputs).unwrap().with_matrices(ccs.matrices().to_vec())
}

fn check_assembly(case: &Case, ccs: &Ccs) {
    let own = case.u64("own_cols") as usize;
    let gates = case.u64("gate_count") as usize;
    let advice = case.u64("advice_count") as usize;
    assert_eq!(own, gates + advice);
    let block = block_for_assembly(ccs, advice, gates);
    assert_eq!(block.rows(), case.u64("rows_len") as usize);
    assert_eq!(block.columns(), case.u64("cols") as usize);
    assert_eq!(block.ccs().matrices(), ccs.matrices());
    let package = Package::from_bytes(&bytes(&case.words("package_words")), &[], 32).unwrap();
    let spans = block.fields();
    let attach = |b| LaneAssembly::new(package.clone(), b, &spans);
    let assembled = attach(block.clone()).unwrap();
    let at = assembled.interface();
    assert_eq!((at.state_width, at.zi_column, at.first_row, at.first_column), (4, 26, 1, 41));
    let attached = assembled.to_ccs();
    assert_eq!(attached.assignment_len(), at.first_column + own);
    assert_eq!(attached.words().map(Fq::get).collect::<Vec<_>>(), case.words("assembled_words"));
    assert_eq!(
        LaneAssembly::new(package.clone(), block.clone(), &vec![Span::Field; own + 1]).err(),
        Some(AssemblyError::Spans { expected: own, found: own + 1 })
    );
    let narrow = StepBuilder::new(Row, 2, own);
    let outputs: Vec<_> = narrow.input_state().into_iter().map(Affine::from).collect();
    assert_eq!(attach(narrow.finish(&outputs).unwrap()).err(),
        Some(AssemblyError::StateWidth { expected: 4, found: 2 }));

    let matrix = row::C as usize;
    let reject = |edit: fn(&mut Vec<Cell>), cell, rule| {
        let mut matrices = ccs.matrices().to_vec();
        edit(&mut matrices[matrix]);
        assert_eq!(attach(block.with_matrices(matrices)).err(),
            Some(AssemblyError::Cell { matrix, cell, rule }));
    };
    reject(|m| m.reverse(), 1, CellRule::ColumnOrder);
    reject(|m| m.insert(1, m[0]), 1, CellRule::ColumnOrder);
    reject(|m| m[0].val = Fq::ZERO, 0, CellRule::Zero);
    reject(|m| m[0].row = 8, 0, CellRule::Row);
    reject(|m| m[0].col = 15, 0, CellRule::Column);
    reject(|m| {
        let last = m.len() - 1;
        m.swap(0, last);
    }, 1, CellRule::RowOrder);
}

#[test]
fn compiled_lane_blocks_match_lean() {
    let file = Case(load_json("ivc_compiler/compiler.json"));
    assert_eq!(file.str("schema"), "pgl-vectors/ivc_compiler/v1");
    let cases = file.list("program_cases");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let ccs = compiled(&case);
        check_steps(&case, &ccs);
        check_assembly(&case, &ccs);
    }
    let rejects = file.list("ccs_reject_cases");
    assert_eq!(rejects.len(), 5);
    for case in rejects {
        assert!(Ccs::from_bytes(&bytes(&case.words("ccs_words"))).is_err(), "{}", case.str("name"));
    }
}
