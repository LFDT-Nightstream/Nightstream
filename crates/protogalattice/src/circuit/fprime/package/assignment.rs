//! # An application's rows checked on `Secret<Fq>`

use alloc::vec::Vec;

use pgl_arith::Fq;
use subtle::Choice;

use super::rows::visit_rows;
use crate::circuit::ccs::Cell;
use crate::support::backend::Secret;

pub(crate) fn check_application_rows(
    matrices: &[Vec<Cell>],
    terms: &[crate::circuit::ccs::Term],
    assignment: &[Secret<Fq>],
    rows: usize,
    workers: usize,
) -> Secret<Choice> {
    crate::support::backend::split(
        workers,
        rows,
        || Secret::new(Choice::from(1)),
        |ok, range| {
            let slices: Vec<_> = matrices
                .iter()
                .map(|matrix| {
                    let bounds = |row| matrix.partition_point(|c| (c.row as usize) < row);
                    &matrix[bounds(range.start)..bounds(range.end)]
                })
                .collect();
            let mut residual = crate::support::backend::ResidualBits::default();
            visit_rows(
                terms,
                assignment,
                &slices,
                |_, v| {
                    residual.include(v);
                    true
                },
            );
            *ok = *ok & residual.satisfied();
        },
        |l, r| l & r,
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::circuit::ccs::{Ccs, row};
    use crate::circuit::fprime::package::rows::failing_row;

    #[test]
    fn batched_application_rows_reject_all_nonzero_residuals() {
        let cell = |row, col, val| Cell { row, col, val };
        let matrices = vec![
            vec![cell(1, 1, Fq::ONE), cell(13, 2, -Fq::ONE), cell(21, 4, Fq::reduce(5))],
            vec![cell(1, 0, Fq::ONE), cell(13, 0, Fq::ONE), cell(21, 0, Fq::ONE)],
            vec![cell(28, 5, Fq::ONE)],
            vec![cell(28, 3, Fq::ONE)],
        ];
        let ccs = Ccs::unpadded(32, 8, matrices, row::terms(), 0).unwrap();
        let mut cases = vec![[Fq::ZERO; 8]];
        for i in 1..=5 {
            for x in [Fq::ONE, -Fq::ONE, Fq::reduce(137)] {
                let mut z = [Fq::ZERO; 8];
                z[i] = x;
                cases.push(z);
            }
        }
        let mut cancelling = [Fq::ZERO; 8];
        cancelling[1] = Fq::ONE;
        cancelling[2] = Fq::ONE;
        cases.push(cancelling);
        let mut valid = [Fq::ZERO; 8];
        valid[3] = Fq::reduce(3);
        valid[5] = Fq::reduce(2187);
        cases.push(valid);
        for mut z in cases {
            z[0] = Fq::ONE;
            let expected = failing_row(&ccs, &z).is_none();
            for workers in [1, 3] {
                let actual = check_application_rows(ccs.matrices(), ccs.summary().terms(), &z.map(Secret::new), 32, workers);
                assert_eq!(actual.verdict(), expected);
            }
        }
    }
}
