use alloc::vec;
use alloc::vec::Vec;
use std::collections::HashMap;

use pgl_arith::{E, Fq};
use rayon::prelude::*;

use crate::circuit::ccs::Cell;

#[inline]
fn interleave(row: u64, col: u64, levels: u32) -> u64 {
    let mut z = 0u64;
    for i in 0..levels {
        z |= (((row >> i) & 1) | (((col >> i) & 1) << 1)) << (2 * i);
    }
    z
}

/// Bottom-`cut_level` deduplicated quadtree DAG for direct-fresh scalar matrix queries
/// `e^T M d` with grouped high-chunk weights.
#[derive(Clone, Debug)]
pub(crate) struct DirectQuadDag {
    leaves: Vec<Fq>,
    level_nodes: Vec<Vec<[u32; 4]>>,
    root_nonempty: bool,
    max_width: usize,
    cut_level: usize,
    cut_entries: Vec<(u32, u32, u32)>,
}

impl DirectQuadDag {
    /// Build a cut quadtree DAG from authenticated private cells, omitting `col == 0`.
    /// Duplicate `(row, col)` entries are summed modulo `q` and cancellations to zero are dropped.
    pub(crate) fn build(cells: &[Cell], levels: u32, cut_level: usize) -> Self {
        let levels = levels.max(cut_level as u32);
        assert!(levels <= 31, "DirectQuadDag supports at most 31 coordinate levels");
        let mut sorted: Vec<(u64, Fq)> = cells
            .iter()
            .filter(|c| c.col != 0 && c.val != Fq::ZERO)
            .map(|c| {
                let row = u64::from(c.row);
                let col = u64::from(c.col);
                debug_assert!((row >> levels) == 0 && (col >> levels) == 0);
                (interleave(row, col, levels), c.val)
            })
            .collect();
        if sorted.is_empty() {
            return Self {
                leaves: vec![Fq::ZERO],
                level_nodes: Vec::new(),
                root_nonempty: false,
                max_width: 1,
                cut_level,
                cut_entries: Vec::new(),
            };
        }
        sorted.sort_unstable_by_key(|&(z, _)| z);

        let mut leaf_map: HashMap<u64, u32> = HashMap::new();
        let mut leaves = vec![Fq::ZERO];
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(sorted.len());
        let mut idx = 0usize;
        while idx < sorted.len() {
            let z = sorted[idx].0;
            let mut sum = sorted[idx].1;
            idx += 1;
            while idx < sorted.len() && sorted[idx].0 == z {
                sum += sorted[idx].1;
                idx += 1;
            }
            if sum == Fq::ZERO {
                continue;
            }
            let id = *leaf_map.entry(sum.get()).or_insert_with(|| {
                let next = leaves.len() as u32;
                leaves.push(sum);
                next
            });
            entries.push((z, id));
        }

        if entries.is_empty() {
            return Self {
                leaves: vec![Fq::ZERO],
                level_nodes: Vec::new(),
                root_nonempty: false,
                max_width: 1,
                cut_level,
                cut_entries: Vec::new(),
            };
        }

        let mut max_width = leaves.len();
        let mut level_nodes: Vec<Vec<[u32; 4]>> = Vec::with_capacity(cut_level);
        for _ in 0..cut_level {
            let mut next_entries: Vec<(u64, u32)> = Vec::with_capacity(entries.len() / 2 + 1);
            let mut node_map: HashMap<[u32; 4], u32> = HashMap::new();
            let mut nodes: Vec<[u32; 4]> = vec![[0; 4]];

            let mut i = 0usize;
            while i < entries.len() {
                let parent = entries[i].0 >> 2;
                let mut quad = [0u32; 4];
                while i < entries.len() && (entries[i].0 >> 2) == parent {
                    quad[(entries[i].0 & 3) as usize] = entries[i].1;
                    i += 1;
                }
                let id = *node_map.entry(quad).or_insert_with(|| {
                    let next = nodes.len() as u32;
                    nodes.push(quad);
                    next
                });
                next_entries.push((parent, id));
            }
            if nodes.len() > max_width {
                max_width = nodes.len();
            }
            level_nodes.push(nodes);
            entries = next_entries;
        }

        let rem = (levels as usize) - cut_level;
        let mut cut_entries = Vec::with_capacity(entries.len());
        for (z_hi, node_id) in entries {
            let mut y_hi = 0u32;
            let mut c_hi = 0u32;
            for b in 0..rem {
                y_hi |= (((z_hi >> (2 * b)) & 1) as u32) << b;
                c_hi |= (((z_hi >> (2 * b + 1)) & 1) as u32) << b;
            }
            cut_entries.push((y_hi, c_hi, node_id));
        }

        Self {
            leaves,
            level_nodes,
            root_nonempty: true,
            max_width,
            cut_level,
            cut_entries,
        }
    }

    pub(crate) fn eval(&self, rho_f: &[E], rho_main_lo: &[E], y_hi_w: &[E], group_eq_hi: &[E]) -> E {
        if !self.root_nonempty {
            return E::ZERO;
        }
        let mut cur = vec![E::ZERO; self.max_width];
        let mut next = vec![E::ZERO; self.max_width];
        for (i, &v) in self.leaves.iter().enumerate().skip(1) {
            cur[i] = E::from_base(v);
        }
        for lv in 0..self.cut_level {
            let r = rho_f.get(lv).copied().unwrap_or(E::ZERO);
            let s = rho_main_lo.get(lv).copied().unwrap_or(E::ZERO);
            let r0 = E::ONE - r;
            let s0 = E::ONE - s;
            let f0 = r0 * s0;
            let f1 = r * s0;
            let f2 = r0 * s;
            let f3 = r * s;
            let nodes = &self.level_nodes[lv];
            next[0] = E::ZERO;
            for (id, &[c0, c1, c2, c3]) in nodes.iter().enumerate().skip(1) {
                let mut acc = E::ZERO;
                if c0 != 0 {
                    acc += cur[c0 as usize] * f0;
                }
                if c1 != 0 {
                    acc += cur[c1 as usize] * f1;
                }
                if c2 != 0 {
                    acc += cur[c2 as usize] * f2;
                }
                if c3 != 0 {
                    acc += cur[c3 as usize] * f3;
                }
                next[id] = acc;
            }
            core::mem::swap(&mut cur, &mut next);
        }
        let mut total = E::ZERO;
        for &(y_hi, c_hi, node_id) in &self.cut_entries {
            let y_idx = y_hi as usize;
            let c_idx = c_hi as usize;
            if y_idx < y_hi_w.len() && c_idx < group_eq_hi.len() {
                total += cur[node_id as usize] * y_hi_w[y_idx] * group_eq_hi[c_idx];
            }
        }
        total
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DirectDagPlan {
    cut_level: usize,
    matrices: Vec<DirectQuadDag>,
}

impl DirectDagPlan {
    pub(crate) fn build(private: &[Vec<Cell>], direct_cols: usize, private_rows: usize, cut_level: usize) -> Self {
        let max_dim = direct_cols.max(private_rows).max(2);
        let levels = max_dim.next_power_of_two().trailing_zeros().max(cut_level as u32);
        let matrices = private
            .par_iter()
            .map(|cells| DirectQuadDag::build(cells, levels, cut_level))
            .collect();
        Self { cut_level, matrices }
    }

    pub(crate) fn cut_level(&self) -> usize {
        self.cut_level
    }

    pub(crate) fn matrices(&self) -> &[DirectQuadDag] {
        &self.matrices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::weights::eval_direct_matrix_reference;
    use crate::support::sumcheck::eq_table;

    fn point(seed: u64, n: usize) -> Vec<E> {
        (0..n)
            .map(|i| E { re: Fq::reduce(seed + (i as u64) * 7), im: Fq::reduce(3 * seed + (i as u64) * 13) })
            .collect()
    }

    fn eval_dag_with_grouped(dag: &DirectQuadDag, rho_f: &[E], rho_main: &[E], chunk_vars: usize, group_eq_hi: &[E]) -> E {
        let y_hi_w = if chunk_vars < rho_f.len() {
            eq_table(&rho_f[chunk_vars..], 1)
        } else {
            vec![E::ONE]
        };
        dag.eval(rho_f, &rho_main[..chunk_vars], &y_hi_w, group_eq_hi)
    }

    #[test]
    fn dag_sums_duplicates_drops_cancellations_and_ignores_col_zero() {
        let cells = vec![
            Cell { row: 5, col: 0, val: Fq::reduce(999) },
            Cell { row: 2, col: 7, val: Fq::reduce(11) },
            Cell { row: 2, col: 7, val: Fq::reduce(19) },
            Cell { row: 3, col: 4, val: Fq::reduce(42) },
            Cell { row: 3, col: 4, val: -Fq::reduce(42) },
            Cell { row: 0, col: 1, val: Fq::ONE },
            Cell { row: 7, col: 9, val: -Fq::ONE },
        ];
        let chunk_vars = 2;
        let dag = DirectQuadDag::build(&cells, 4, chunk_vars);
        let rho_f = point(11, 4);
        let rho_main = point(29, 6);
        let eq_lo = eq_table(&rho_main[..chunk_vars], 1);
        let eq_hi = eq_table(&rho_main[chunk_vars..], 1);
        let mu = E { re: Fq::reduce(5), im: Fq::reduce(9) };
        let group_hi = vec![
            eq_hi[0] + mu * eq_hi[3],
            eq_hi[1] + mu * eq_hi[4],
            eq_hi[2] + mu * eq_hi[5],
        ];
        let col_w: Vec<E> = (0..10)
            .map(|c| eq_lo[c & 3] * group_hi[c >> 2])
            .collect();
        let expected = eval_direct_matrix_reference(&cells, &col_w, &rho_f);
        let got = eval_dag_with_grouped(&dag, &rho_f, &rho_main, chunk_vars, &group_hi);
        assert_eq!(got, expected);
    }

    #[test]
    fn dag_handles_empty_matrix_and_short_rho_f() {
        let empty = DirectQuadDag::build(&[], 4, 2);
        let rho_f = point(3, 1);
        let rho_main = point(7, 4);
        assert_eq!(eval_dag_with_grouped(&empty, &rho_f, &rho_main, 2, &[E::ONE]), E::ZERO);

        let cells = vec![
            Cell { row: 0, col: 1, val: Fq::reduce(5) },
            Cell { row: 1, col: 3, val: Fq::reduce(7) },
        ];
        let dag = DirectQuadDag::build(&cells, 3, 2);
        let eq_lo = eq_table(&rho_main[..2], 1);
        let col_w: Vec<E> = (0..4).map(|c| eq_lo[c]).collect();
        let expected = eval_direct_matrix_reference(&cells, &col_w, &rho_f);
        let got = eval_dag_with_grouped(&dag, &rho_f, &rho_main, 2, &[E::ONE]);
        assert_eq!(got, expected);
    }

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }

        fn fq(&mut self) -> Fq {
            Fq::reduce(self.next_u64())
        }

        fn e(&mut self) -> E {
            E { re: self.fq(), im: self.fq() }
        }

        fn es(&mut self, n: usize) -> Vec<E> {
            (0..n).map(|_| self.e()).collect()
        }
    }

    fn random_matrix(rng: &mut Lcg, rows: u32, cols: u32, count: usize) -> Vec<Cell> {
        let mut cells = Vec::with_capacity(count + 32);
        for i in 0..count {
            let row = (rng.next_u64() as u32) % rows;
            let col = (rng.next_u64() as u32) % cols;
            let val = match i % 5 {
                0 => Fq::ONE,
                1 => -Fq::ONE,
                2 => Fq::ZERO,
                _ => rng.fq(),
            };
            cells.push(Cell { row, col, val });
        }
        // Inject repeated 4x4 motifs so quadtree node deduplication is exercised.
        let motif = [(0u32, 1u32, Fq::ONE), (1, 2, -Fq::ONE), (2, 3, Fq::reduce(17)), (3, 1, Fq::reduce(29))];
        for block in 0..4u32 {
            let r0 = (block * 4) % rows.saturating_sub(4).max(1);
            let c0 = ((block * 4 + 4) % cols.saturating_sub(4).max(1)).max(1);
            if r0 + 4 <= rows && c0 + 4 <= cols {
                for &(dr, dc, v) in &motif {
                    cells.push(Cell { row: r0 + dr, col: c0 + dc, val: v });
                }
            }
        }
        // Inject explicit duplicate summation and exact zero cancellation.
        if rows > 2 && cols > 3 {
            let v = rng.fq();
            cells.push(Cell { row: 1, col: 2, val: v });
            cells.push(Cell { row: 1, col: 2, val: -v });
            cells.push(Cell { row: 2, col: 3, val: Fq::reduce(7) });
            cells.push(Cell { row: 2, col: 3, val: Fq::reduce(13) });
        }
        cells
    }

    #[test]
    fn dag_matches_reference_across_random_matrices_cuts_and_challenges() {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        for &(rows, cols, row_vars, main_vars) in &[
            (17u32, 23u32, 5usize, 7usize),
            (64, 48, 6, 8),
            (130, 95, 8, 9),
            (12, 60, 4, 7),
        ] {
            let cells = random_matrix(&mut rng, rows, cols, 250);
            let max_dim = (rows as usize).max(cols as usize).max(2);
            let levels = max_dim.next_power_of_two().trailing_zeros();
            for cut_level in 0..=levels as usize {
                if cut_level > main_vars {
                    continue;
                }
                let dag = DirectQuadDag::build(&cells, levels, cut_level);
                let chunk_len = 1usize << cut_level;
                let chunk_mask = chunk_len - 1;
                let num_chunks = (cols as usize).div_ceil(chunk_len).max(1);
                for _ in 0..4 {
                    let rho_f = rng.es(row_vars);
                    let rho_main = rng.es(main_vars);
                    let eq_lo = eq_table(&rho_main[..cut_level], 1);
                    let group_hi = rng.es(num_chunks);
                    let col_w: Vec<E> = (0..cols as usize)
                        .map(|c| eq_lo[c & chunk_mask] * group_hi[c >> cut_level])
                        .collect();
                    let expected = eval_direct_matrix_reference(&cells, &col_w, &rho_f);
                    let got = eval_dag_with_grouped(&dag, &rho_f, &rho_main, cut_level, &group_hi);
                    assert_eq!(got, expected, "rows={rows} cols={cols} cut={cut_level}");
                }
            }
        }
    }

    #[test]
    fn dag_plan_matches_reference_across_multiple_matrices() {
        let mut rng = Lcg(0xd1b5_4a32_d192_ed03);
        let rows = 90u32;
        let cols = 77u32;
        let row_vars = 7usize;
        let cut_level = 4usize;
        let chunk_len = 1usize << cut_level;
        let num_chunks = (cols as usize).div_ceil(chunk_len);
        let matrices = vec![
            random_matrix(&mut rng, rows, cols, 180),
            Vec::new(),
            vec![Cell { row: 3, col: 5, val: Fq::reduce(19) }, Cell { row: 3, col: 5, val: -Fq::reduce(19) }],
            random_matrix(&mut rng, rows, cols, 220),
        ];
        let plan = DirectDagPlan::build(&matrices, cols as usize, rows as usize, cut_level);
        assert_eq!(plan.cut_level(), cut_level);
        assert_eq!(plan.matrices().len(), matrices.len());
        for _ in 0..5 {
            let rho_f = rng.es(row_vars);
            let rho_main = rng.es(8);
            let eq_lo = eq_table(&rho_main[..cut_level], 1);
            let group_hi = rng.es(num_chunks);
            let col_w: Vec<E> = (0..cols as usize)
                .map(|c| eq_lo[c & (chunk_len - 1)] * group_hi[c >> cut_level])
                .collect();
            let omega = rng.e();
            let mut power = E::ONE;
            let mut expected = E::ZERO;
            let mut got = E::ZERO;
            for (cells, dag) in matrices.iter().zip(plan.matrices()) {
                expected += power * eval_direct_matrix_reference(cells, &col_w, &rho_f);
                got += power * eval_dag_with_grouped(dag, &rho_f, &rho_main, cut_level, &group_hi);
                power *= omega;
            }
            assert_eq!(got, expected);
        }
    }
}
