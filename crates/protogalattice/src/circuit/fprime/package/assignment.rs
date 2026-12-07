//! # The prover's assignments on `Secret<Fq>`

use alloc::vec::Vec;

use pgl_arith::Fq;
use subtle::Choice;

use super::block::{BlockMatrices, LeanBlock};
use super::recipe::NatStep;
use super::rows::{Value, each_row, visit_rows};
use crate::circuit::ccs::Cell;
use crate::support::backend::{Assignment, Reason, Secret, SecretVec};
use crate::circuit::ccs::builder::ExecuteError;

impl LeanBlock {
    /// The block's local assignment for the public `input_state` and the secret words, as
    /// [`LeanBlock::assignment`] gives it, computed on `Secret<Fq>` and branching only on the
    /// block's structure. It fails rather than return an assignment that misses a row, and that
    /// one bit is all it reveals.
    pub(crate) fn execute(&self, input_state: &[Fq], words: &[Secret<Fq>]) -> Result<Assignment, ExecuteError> {
        self.check_input_lengths(input_state, words)?;
        let mut assignment = SecretVec::zeros(self.columns);
        self.fill_assignment(input_state, words, &mut assignment)?;
        Ok(assignment)
    }

    fn check_input_lengths(&self, input_state: &[Fq], words: &[Secret<Fq>]) -> Result<(), ExecuteError> {
        let w = self.state_width();
        if input_state.len() != w {
            return Err(ExecuteError::InputStateLength { expected: w, found: input_state.len() });
        }
        if words.len() != self.words {
            return Err(ExecuteError::PrivateInputsLength { expected: self.words, found: words.len() });
        }
        Ok(())
    }

    pub(crate) fn execute_into(&self, input_state: &[Fq], words: &[Secret<Fq>], c: &mut [Secret<Fq>]) -> Result<(), ExecuteError> {
        self.check_input_lengths(input_state, words)?;
        self.fill_assignment(input_state, words, c)
    }

    fn fill_assignment(&self, input_state: &[Fq], words: &[Secret<Fq>], c: &mut [Secret<Fq>]) -> Result<(), ExecuteError> {
        let w = self.state_width();
        c[0] = Secret::new(Fq::ONE);
        for (x, &v) in c[1..=w].iter_mut().zip(input_state) {
            *x = Secret::new(v);
        }
        c[1 + 2 * w..][..words.len()].copy_from_slice(words);
        self.fill(c);
        let satisfied = self.check_rows(c);
        if !bool::from(satisfied.declassify(Reason::Satisfied)) {
            return Err(ExecuteError::Unsatisfied);
        }
        Ok(())
    }

    fn check_rows(&self, assignment: &[Secret<Fq>]) -> Secret<Choice> {
        let all = || Secret::new(Choice::from(1));
        if !self.rows_sorted {
            let mut ok = all();
            each_row(self.ccs(), assignment, |_, value| {
                ok = ok & value.ct_eq(Fq::ZERO);
                true
            });
            return ok;
        }

        match &self.ccs {
            BlockMatrices::Local(local) => self.check_ordered_rows(assignment, 0, &local.matrices().iter().map(Vec::as_slice).collect::<Vec<_>>(), local.summary().terms(), |col| col),
            BlockMatrices::Placed(placed) => self.check_ordered_rows(assignment, placed.at.first_row, &placed.matrices().collect::<Vec<_>>(), placed.setup.verifier_key().summary().terms(), |col| placed.at.local_column(col)),
        }
    }

    fn check_ordered_rows(
        &self,
        assignment: &[Secret<Fq>],
        offset: usize,
        matrices: &[&[Cell]],
        terms: &[crate::circuit::ccs::Term],
        local_column: impl Fn(usize) -> usize + Sync,
    ) -> Secret<Choice> {
        let all = || Secret::new(Choice::from(1));
        let threads = crate::support::par::threads_for(crate::support::par::threads(), self.rows, 1024);
        let batch = std::env::var_os("PGL_APP_ROW_CHECK").is_some();
        crate::support::backend::split(threads, self.rows, all, |ok, range| {
            let general = |ok: &mut Secret<Choice>, rows: core::ops::Range<usize>| {
                if rows.is_empty() { return; }
                let slice: Vec<_> = matrices.iter().map(|cells| {
                    let start = cells.partition_point(|cell| (cell.row as usize) < offset + rows.start);
                    let end = cells.partition_point(|cell| (cell.row as usize) < offset + rows.end);
                    &cells[start..end]
                }).collect();
                visit_rows(terms, assignment, &local_column, &slice, |_, value| {
                    *ok = *ok & value.ct_eq(Fq::ZERO);
                    true
                });
            };
            if let Some(bits) = &self.boolean_rows {
                let start = range.start.max(bits.rows.start);
                let end = range.end.min(bits.rows.end);
                if start < end {
                    general(ok, range.start..start);
                    let first = bits.first_cell + (start - bits.rows.start);
                    let cells = &matrices[0][first..first + (end - start)];
                    if batch {
                        let mut residual=crate::support::backend::ResidualBits::default();
                        for cell in cells { residual.include_bit(assignment[local_column(cell.col as usize)]); }
                        *ok=*ok & residual.satisfied();
                    } else {
                        for cell in cells { *ok=*ok & assignment[local_column(cell.col as usize)].is_bit(); }
                    }
                    general(ok, end..range.end);
                    return;
                }
            }
            general(ok, range);
        }, |left, right| left & right)
    }
}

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
                |col| col,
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
/// A block's program has no natural-number step ([`LeanBlock::from_bytes`]), so the prover
/// never reaches these. The zero they would give fails a row.
impl Value for Secret<Fq> {
    fn of_nat(_: &[NatStep], _: Secret<Fq>) -> Secret<Fq> {
        Secret::new(Fq::ZERO)
    }

    fn of_limbs(_: &[NatStep], _: &[Secret<Fq>]) -> Secret<Fq> {
        Secret::new(Fq::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec;

    use super::*;
    use crate::circuit::ccs::{Ccs, row};
    use crate::circuit::fprime::package::block::BooleanRows;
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

    #[test]
    fn checked_boolean_rows_match_the_scalar_polynomial_and_reject_near_misses() {
        let cell = |row, col, val| Cell { row, col, val };
        for variant in 0..9 {
            let mut matrices = vec![Vec::new(); 4];
            let mut terms = row::terms();
            for r in 0..8 {
                let x = r + 1;
                matrices[0].push(cell(r, x, Fq::ONE));
                matrices[1].extend([cell(r, 0, -Fq::ONE), cell(r, x, Fq::ONE)]);
                if r == 3 {
                    match variant {
                        1 => matrices[0].last_mut().unwrap().val = -Fq::ONE,
                        2 => matrices[1].last_mut().unwrap().col = x + 1,
                        3 => matrices[0].push(cell(r, x, Fq::ONE)),
                        4 => matrices[1].push(cell(r, x, Fq::ONE)),
                        5 => matrices[2].push(cell(r, x, Fq::ONE)),
                        6 => matrices[3].push(cell(r, x, Fq::ONE)),
                        7 => matrices[1][2 * r as usize].val = Fq::ONE,
                        8 => terms[0].coeff = -Fq::ONE,
                        _ => {}
                    }
                }
            }
            let ccs = Ccs::unpadded(8, 16, matrices, terms, 0).unwrap();
            let boolean_rows = BooleanRows::longest(&ccs);
            let expected = match variant { 0 => Some(0..8), 8 => None, _ => Some(4..8) };
            assert_eq!(boolean_rows.as_ref().map(|r| r.rows.clone()), expected);
            let block = LeanBlock {
                ccs: BlockMatrices::Local(Arc::new(ccs)), words: 0, columns: 16, rows: 8, rows_sorted: true,
                boolean_rows, recipes: Vec::new().into(), next: Vec::new().into(), spans: Vec::new().into(),
            };
            for col in 1..=8 {
                for value in [Fq::ZERO, Fq::ONE, Fq::reduce(2), -Fq::ONE] {
                    let mut z = vec![Fq::ONE; 16];
                    z[col] = value;
                    let expected = failing_row(block.ccs(), &z).is_none();
                    assert_eq!(block.check_rows(&SecretVec::new(z)).verdict(), expected);
                }
            }
        }
    }
}
