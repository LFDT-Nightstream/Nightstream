//! # A CCS's rows evaluated on an assignment

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use core::ops::Mul;

use pgl_arith::{DRAW, Fq, Q, Ring, U320};

use super::recipe::NatStep;
use crate::circuit::ccs::{Ccs, Cell, combine};

/// The first row of `ccs` that fails on `z`, its columns past `z` zero.
pub(super) fn failing_row(ccs: &Ccs, z: &[Fq]) -> Option<usize> {
    #[cfg(feature = "prover")]
    if ccs.matrices().iter().all(|cells| cells.is_sorted_by_key(|c| c.row)) {
        let max_row = ccs.matrices().iter().filter_map(|m| m.last().map(|c| c.row as usize + 1)).max().unwrap_or(0);
        let threads = crate::support::par::threads_for(crate::support::par::threads().min(8), max_row, 4096);
        if threads > 1 {
            let matrices = ccs.matrices();
            let terms = ccs.summary().terms();
            return crate::support::par::split(
                threads,
                max_row,
                || None::<usize>,
                |best, range| {
                    let slices: Vec<&[Cell]> = matrices.iter().map(|cells| {
                        let start = cells.partition_point(|c| (c.row as usize) < range.start);
                        let end = cells.partition_point(|c| (c.row as usize) < range.end);
                        &cells[start..end]
                    }).collect();
                    visit_rows(terms, z, |col| col, &slices, |row, v| {
                        if v != Fq::ZERO {
                            let r = row as usize;
                            *best = Some(best.map_or(r, |b| b.min(r)));
                            return false;
                        }
                        true
                    });
                },
                |a, b| match (a, b) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                },
            );
        }
    }
    let mut failing = None;
    each_row(ccs, z, |row, v| {
        failing = (v != Fq::ZERO).then_some(row as usize);
        failing.is_none()
    });
    failing
}

/// Each row of `ccs` with a cell, in order, with its value on `z`, until `f` returns false. A row
/// without cells holds, since every term reads a matrix, so only the rows with cells are evaluated,
/// walking each matrix's cells in row order, and the memory follows the cells, not the CCS's size.
/// Lean writes every matrix row by row (`ccs.bin` at v1, checked), so its cells are walked where
/// they lie; a matrix out of row order is walked through a sorted copy. Which rows it walks
/// depends on the cells alone.
pub(super) fn each_row<V: Value>(ccs: &Ccs, z: &[V], f: impl FnMut(u32, V) -> bool) {
    let mats: Vec<Cow<'_, [Cell]>> = ccs
        .matrices()
        .iter()
        .map(|cells| match cells.is_sorted_by_key(|c| c.row) {
            true => Cow::Borrowed(&cells[..]),
            false => {
                let mut sorted = cells.clone();
                sorted.sort_unstable_by_key(|c| c.row);
                Cow::Owned(sorted)
            }
        })
        .collect();
    visit_rows(ccs.summary().terms(), z, |col| col, &mats, f);
}

pub(super) fn visit_rows<V: Value>(terms: &[crate::circuit::ccs::Term], z: &[V], local_column: impl Fn(usize) -> usize, mats: &[impl AsRef<[Cell]>], mut f: impl FnMut(u32, V) -> bool) {
    if let [a, b, c, s] = mats
        && terms == crate::circuit::ccs::row::terms()
    {
        #[inline(always)]
        fn sum_matrix<V: Value>(cells: &mut &[Cell], row: u32, z: &[V], local_column: &impl Fn(usize) -> usize) -> V {
            let term = |cell: &Cell| {
                let column = local_column(cell.col as usize);
                let x = z.get(column).copied().unwrap_or_else(V::zero);
                if cell.val == Fq::ONE {
                    x
                } else if cell.val == -Fq::ONE {
                    -x
                } else {
                    x * cell.val
                }
            };
            let slice = *cells;
            let mut even = term(&slice[0]);
            let mut odd = V::zero();
            let mut i = 1;
            while i + 1 < slice.len() && slice[i + 1].row == row {
                odd = odd + term(&slice[i]);
                even = even + term(&slice[i + 1]);
                i += 2;
            }
            if i < slice.len() && slice[i].row == row {
                odd = odd + term(&slice[i]);
                i += 1;
            }
            *cells = &slice[i..];
            even + odd
        }
        let (mut ma, mut mb, mut mc, mut ms) = (a.as_ref(), b.as_ref(), c.as_ref(), s.as_ref());
        loop {
            let ra = ma.first().map_or(u32::MAX, |cell| cell.row);
            let rb = mb.first().map_or(u32::MAX, |cell| cell.row);
            let rc = mc.first().map_or(u32::MAX, |cell| cell.row);
            let rs = ms.first().map_or(u32::MAX, |cell| cell.row);
            let row = ra.min(rb).min(rc).min(rs);
            if row == u32::MAX {
                break;
            }
            let va = if ra == row { sum_matrix(&mut ma, row, z, &local_column) } else { V::zero() };
            let vb = if rb == row { sum_matrix(&mut mb, row, z, &local_column) } else { V::zero() };
            let vc = if rc == row { sum_matrix(&mut mc, row, z, &local_column) } else { V::zero() };
            let mut residual = va * vb - vc;
            if rs == row {
                let vs = sum_matrix(&mut ms, row, z, &local_column);
                let s3 = (vs * vs) * vs;
                residual = residual + (s3 * s3) * vs;
            }
            if !f(row, residual) {
                break;
            }
        }
        return;
    }
    let (mut at, mut y) = (vec![0; mats.len()], vec![V::zero(); mats.len()]);
    while let Some(row) = mats.iter().zip(&at).filter_map(|(cells, &i)| cells.as_ref().get(i).map(|c| c.row)).min() {
        for ((cells, i), yl) in mats.iter().zip(&mut at).zip(&mut y) {
            *yl = V::zero();
            while let Some(c) = cells.as_ref().get(*i).filter(|c| c.row == row) {
                *yl = *yl + z.get(local_column(c.col as usize)).copied().unwrap_or(V::zero()) * c.val;
                *i += 1;
            }
        }
        if !f(row, combine(terms, &y)) {
            return;
        }
    }
}

/// What a program computes on: public `Fq`, or `Secret<Fq>` on the prover, where only the
/// arithmetic runs.
pub(super) trait Value: Ring + Copy + Mul<Fq, Output = Self> + From<Fq> {
    /// `Expr.ofNat`: `Fin.ofNat` of the base's natural number after `steps`.
    fn of_nat(steps: &[NatStep], base: Self) -> Self;
    /// `Expr.ofLimbs`: the same of the natural number whose base-q digits are `limbs`.
    fn of_limbs(steps: &[NatStep], limbs: &[Self]) -> Self;
}

impl Value for Fq {
    fn of_nat(steps: &[NatStep], base: Fq) -> Fq {
        Fq::reduce(steps.iter().fold(base.get(), |v, s| match *s {
            NatStep::Div(d) => v.checked_div(d).unwrap_or(0),
            NatStep::Mod(d) => v.checked_rem(d).unwrap_or(v),
        }))
    }

    fn of_limbs(steps: &[NatStep], limbs: &[Fq]) -> Fq {
        let mut draw = [Fq::ZERO; DRAW];
        draw[..limbs.len()].copy_from_slice(limbs);
        let mut n = U320::from_limbs(&draw);
        for s in steps {
            match *s {
                NatStep::Div(d) => _ = n.div_rem(d),
                NatStep::Mod(d) => n = U320::from_u64(n.div_rem(d)),
            }
        }
        Fq::reduce(n.div_rem(Q))
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::circuit::ccs::row;

    #[test]
    fn sorted_and_unsorted_matrices_report_the_first_failing_row() {
        let assignment = [Fq::ONE, Fq::reduce(7)];
        for order in [[17, 8192, 16383], [16383, 8192, 17]] {
            let cells = order.map(|row| Cell { row, col: 1, val: Fq::ONE }).to_vec();
            let circuit = Ccs::unpadded(16384, 2, vec![vec![], vec![], cells, vec![]], row::terms(), 0).unwrap();
            assert_eq!(failing_row(&circuit, &assignment), Some(17));
            assert_eq!(failing_row(&circuit, &[Fq::ONE]), None);
        }
    }

    #[test]
    fn fixed_gate_rows_match_direct_matrix_evaluation() {
        let entries = |cells: &[(u32, u32, i64)]| cells.iter().map(|&(row, col, v)| Cell { row, col, val: Fq::from_i64(v) }).collect();
        let matrices = vec![
            entries(&[(1, 0, -1), (1, 1, 1), (6, 3, 4)]),
            entries(&[(1, 2, 1), (2, 1, -3)]),
            entries(&[(1, 7, 1), (3, 0, 4), (6, 0, 1)]),
            entries(&[(2, 0, 1), (2, 1, -1), (5, 3, -2)]),
        ];
        let circuit = Ccs::unpadded(8, 8, matrices, row::terms(), 0).unwrap();
        let assignment = [Fq::ONE, Fq::from_i64(-13), Fq::reduce(7), Fq::reduce(29)];
        let mut visited = Vec::new();
        visit_rows(circuit.summary().terms(), &assignment, |col| col, circuit.matrices(), |row, result| {
            let values: Vec<_> = circuit.matrices().iter().map(|m| {
                m.iter().filter(|cell| cell.row == row).fold(Fq::ZERO, |sum, cell| sum + cell.val * assignment.get(cell.col as usize).copied().unwrap_or(Fq::ZERO))
            }).collect();
            assert_eq!(result, combine(circuit.summary().terms(), &values));
            visited.push(row);
            true
        });
        assert_eq!(visited, [1, 2, 3, 5, 6]);
    }
}
