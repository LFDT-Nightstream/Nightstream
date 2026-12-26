//! A setup's public tables on the GPU, built once from the indexes that the CPU's kernels read.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use akita_cuda::{CellList, Circuit, CircuitParts, Cuda, GateTerm, PublicCell, Source};
use pgl_arith::{D, Fq, Rq};

use super::failed;
use crate::circuit::ccs::Term;
use crate::folding::{LaneSetup, Owners};
use crate::support::backend::BackendError;
use crate::support::commitment::CommitKey;
use crate::support::par;

pub(super) struct Tables {
    pub(super) circuit: Circuit,
    rows: usize,
    /// The columns of no width that are not public, which the rows read as 0.
    unread: Vec<Range<usize>>,
    key: Mutex<Option<Key>>,
}

/// Rows of the commitment key, `stride` ring elements apart.
#[derive(Clone)]
pub(super) struct Key {
    pub(super) source: Arc<Source>,
    pub(super) stride: usize,
}

/// Cells in groups, as [`CellList`] describes them.
#[derive(Default)]
struct Cells {
    starts: Vec<u32>,
    indices: Vec<u32>,
    values: Vec<u64>,
}

impl Cells {
    fn end_group(&mut self) {
        self.starts.push(self.indices.len() as u32);
    }
    fn push(&mut self, index: usize, value: Fq) {
        self.indices.push(index as u32);
        self.values.push(value.get());
    }
    fn view(&self) -> CellList<'_> {
        CellList { starts: &self.starts, indices: &self.indices, values: &self.values }
    }
}

fn by_row(setup: &LaneSetup, rows: usize) -> Cells {
    let (private, matrices) = (setup.private_matrices(), setup.private_matrices().len());
    let mut cells = Cells::default();
    cells.end_group();
    for y in 0..rows {
        for l in 0..matrices {
            for cell in setup.rows().row(private, l, y) {
                cells.push(cell.col as usize * matrices + l, cell.val);
            }
            cells.end_group();
        }
    }
    cells
}

/// The cells of every column but the constant one, whose weights the host computes.
fn by_column(setup: &LaneSetup) -> Cells {
    let (private, matrices) = (setup.private_matrices(), setup.private_matrices().len());
    let mut cells = Cells::default();
    cells.end_group();
    for c in 0..setup.layout().columns() {
        let first = c * matrices;
        if c != 0 {
            for (l, column) in setup.columns().column(private, c) {
                while cells.starts.len() <= first + l {
                    cells.end_group();
                }
                for cell in column {
                    cells.push(cell.row as usize, cell.val);
                }
            }
        }
        while cells.starts.len() <= first + matrices {
            cells.end_group();
        }
    }
    cells
}

/// The layout as the kernels read it: each lane's column and digit, and the parts of each column's
/// ring value, `Σ 3^i X^{−t}` over the digits of a column on one ring element.
struct Lanes {
    columns: Vec<u32>,
    digits: Vec<u8>,
    piece_starts: Vec<u32>,
    pieces: Vec<[u32; 2]>,
    patterns: Vec<u64>,
}

impl Lanes {
    fn new(owners: &Owners, columns: usize, elements: usize) -> Lanes {
        let mut lanes = Lanes { columns: vec![u32::MAX; elements * D], digits: vec![0; elements * D], piece_starts: Vec::new(), pieces: Vec::new(), patterns: Vec::new() };
        let push = |patterns: &mut Vec<u64>, p: &Rq| patterns.extend(p.coeffs().iter().map(|c| c.get()));
        for p in owners.patterns() {
            push(&mut lanes.patterns, p);
        }
        // An element that has no pieces gives each of its lanes a pattern of one coefficient.
        let mut single = HashMap::new();
        let three = Fq::reduce(3);
        let mut parts: Vec<(u32, [u32; 2])> = Vec::new();
        for k in 0..elements {
            let whole = owners.pieces(k);
            parts.extend(whole.iter().map(|piece| (piece.column, [k as u32, piece.pattern])));
            for owner in owners.of(k) {
                let t = usize::from(owner.t);
                lanes.columns[k * D + t] = owner.column;
                lanes.digits[k * D + t] = owner.digit as u8;
                if whole.is_empty() {
                    let pattern = *single.entry((owner.digit, t)).or_insert_with(|| {
                        let scale = (0..owner.digit).fold(Fq::ONE, |scale, _| scale * three);
                        let mut p = Rq::ZERO;
                        p.coeffs_mut()[(D - t) % D] = if t == 0 { scale } else { -scale };
                        push(&mut lanes.patterns, &p);
                        (lanes.patterns.len() / D) as u32 - 1
                    });
                    parts.push((owner.column, [k as u32, pattern]));
                }
            }
        }
        if lanes.patterns.is_empty() {
            push(&mut lanes.patterns, &Rq::ZERO);
        }
        parts.sort_by_key(|part| part.0);
        lanes.piece_starts = (0..=columns).map(|c| parts.partition_point(|part| (part.0 as usize) < c) as u32).collect();
        lanes.pieces = parts.into_iter().map(|part| part.1).collect();
        lanes
    }
}

fn gate(terms: &[Term]) -> Vec<GateTerm> {
    terms
        .iter()
        .map(|term| {
            let mut factors: Vec<(u32, u32)> = Vec::new();
            for &matrix in &term.mats {
                match factors.iter_mut().find(|(held, _)| *held == matrix) {
                    Some((_, exponent)) => *exponent += 1,
                    None => factors.push((matrix, 1)),
                }
            }
            GateTerm { coefficient: term.coeff.get(), factors }
        })
        .collect()
}

impl Tables {
    pub(super) fn new(cuda: &'static Cuda, setup: &LaneSetup) -> Result<Tables, BackendError> {
        let (layout, shape) = (setup.layout(), setup.verifier_key().shape());
        let summary = setup.verifier_key().summary();
        let columns = layout.columns();
        if layout.digits() > usize::from(u8::MAX) {
            return Err(BackendError::TooLarge { what: "a column's digits", bytes: layout.digits() as u64, limit: u8::MAX.into() });
        }
        let row_rings = setup.used_rows().div_ceil(D).max(1);
        let elements = layout.elements_of(columns).max(1);
        let widths: Vec<u8> = (0..columns).map(|c| layout.width(c) as u8).collect();
        let mut unread: Vec<Range<usize>> = Vec::new();
        for c in (2 * shape.state_width() + 1..columns).filter(|&c| widths[c] == 0) {
            match unread.last_mut() {
                Some(range) if range.end == c => range.end += 1,
                _ => unread.push(c..c + 1),
            }
        }
        let public: Vec<_> = (0..)
            .zip(summary.public_cells())
            .flat_map(|(matrix, cells)| cells.iter().map(move |cell| PublicCell { matrix, row: cell.row, column: cell.col, value: cell.val.get() }))
            .collect();
        let ((rows, by_column), lanes) = rayon::join(|| rayon::join(|| by_row(setup, row_rings * D), || by_column(setup)), || Lanes::new(setup.owners(), columns, elements));
        let circuit = Circuit::new(
            cuda,
            CircuitParts {
                matrices: shape.s(),
                row_rings,
                lane_columns: &lanes.columns,
                lane_digits: &lanes.digits,
                widths: &widths,
                rows: rows.view(),
                columns: by_column.view(),
                public: &public,
                piece_starts: &lanes.piece_starts,
                pieces: &lanes.pieces,
                patterns: &lanes.patterns,
                gate: &gate(summary.terms()),
            },
        )
        .map_err(failed)?;
        Ok(Tables { circuit, rows: row_rings * D, unread, key: Mutex::default() })
    }

    /// The matrices' rows, whole ring elements up to the last with a cell.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The assignment as `F` reads it (`pubZC`), in place.
    pub(super) fn project(&self, z: &mut [u64]) {
        z[0] = 1;
        for range in &self.unread {
            z[range.clone()].fill(0);
        }
    }

    /// The commitment key's first `columns` columns, or more.
    pub(super) fn key(&self, cuda: &'static Cuda, key: &CommitKey, columns: usize, threads: usize) -> Result<Key, BackendError> {
        let mut held = self.key.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(key) = held.as_ref().filter(|key| key.stride >= columns) {
            return Ok(key.clone());
        }
        let shared = key.probe_key_words().filter(|(_, blocks)| *blocks >= columns);
        let ready = if let Some((words, stride)) = shared {
            Key { source: Source::shared(cuda, words).map_err(failed)?, stride }
        } else {
            let mut words = vec![0; key.kappa() * columns * D];
            let (rings, _) = words.as_chunks_mut::<D>();
            par::chunks(threads, rings, |first, rings| {
                for (ring, at) in rings.iter_mut().zip(first..) {
                    let mut element = [Rq::ZERO];
                    key.elements(at / columns, [at % columns], &mut element);
                    *ring = element[0].coeffs().map(|c| c.get());
                }
            });
            Key { source: Arc::new(Source::new(cuda, &words).map_err(failed)?), stride: columns }
        };
        *held = Some(ready.clone());
        Ok(ready)
    }
}
