//! # Where each run's cells are in the two committed polynomials (`Implementation/Folding/Lane/Computation/Compress.lean`'s `Layout`, the
//! model's `WellFormed`), and the argument's error (`Implementation/Folding/Lane/Computation/CompressError.lean`'s
//! `error_params`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/layout.rs` (Apache-2.0; see
//! `NOTICE`), with its claims without a table as SuperNeo's `2e4818e` lays them out after the
//! others. The names of our types and the error differ. [`error_bits`] is ours, Lean's
//! `error_params` written out.
//!
//! `W` holds each claim's witness, `2^ℓ₁` blocks of 64 lanes, in a slice of its own: those with a
//! table first, the largest first, then the others, then each table's counts of `[−bound, bound]`.
//! `V` holds `L = 4` columns of inverses over the span of the witnesses with a table,
//! `2^table_witness_vars` cells each; with no table its cells are zero. The variables of `W` and
//! `V` are those of the first schedule row that holds them.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use pgl_arith::{D, E, Q};

use super::CompressError;
use super::akita::{Schedules, Shape};
use super::key::{KAPPA, LANE_VARS};

/// `L`, the lookup challenges (`error_three_gt_v1`: `L = 3` is above `2^−120` for one run).
pub(crate) const LOOKUPS: usize = 4;
/// The variables of `V`'s column point.
pub(crate) const LOOKUP_VARS: usize = 2;
const _: () = assert!(LOOKUPS <= 1 << LOOKUP_VARS);

/// Lean's `Slice`: `2^vars` cells from `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slice {
    pub(crate) offset: usize,
    pub(crate) vars: usize,
}

impl Slice {
    pub(crate) fn len(self) -> usize {
        1 << self.vars
    }

    pub(crate) fn range(self) -> Range<usize> {
        self.offset..self.offset + self.len()
    }

    /// Lean's `Slice.selector`: `eq` of the offset's bits from `vars` on with the point's.
    pub(crate) fn selector(self, point: &[E]) -> E {
        point.iter().enumerate().skip(self.vars).fold(E::ONE, |product, (bit, &coordinate)| product * if self.offset >> bit & 1 == 1 { coordinate } else { E::ONE - coordinate })
    }
}

/// One claim's cells: its witness slice and blocks, and with a table its bound and the slice of
/// its counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cells {
    pub(crate) witness: Slice,
    pub(crate) blocks: usize,
    pub(crate) table: Option<(u64, Slice)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) cells: Vec<Cells>,
    pub(crate) key_vars: usize,
    pub(crate) row_vars: usize,
    pub(crate) witness_vars: usize,
    pub(crate) witness_len: usize,
    pub(crate) table_witness_vars: usize,
    pub(crate) table_witness_len: usize,
    pub(crate) inverse_vars: usize,
    pub(crate) chunk_vars: usize,
}

fn vars_for(cells: usize) -> usize {
    cells.next_power_of_two().trailing_zeros() as usize
}

/// The slices of claims of `(blocks, bound)`, a bound for a claim with a table: the witnesses with
/// a table, the largest first, then the others, then the counts in the claims' order. Returns the
/// cells, the end of the last slice and the end of the witnesses with a table.
pub(crate) fn place(claims: &[(usize, Option<u64>)]) -> Result<(Vec<Cells>, usize, usize), CompressError> {
    if claims.is_empty() {
        return Err(CompressError::Layout("no claim"));
    }
    if claims.iter().any(|&(blocks, _)| blocks == 0) {
        return Err(CompressError::Layout("a claim has no block"));
    }
    let mut order: Vec<usize> = (0..claims.len()).collect();
    order.sort_by_key(|&claim| (claims[claim].1.is_none(), core::cmp::Reverse(vars_for(claims[claim].0))));
    let mut cursor = 0usize;
    let mut place = |vars: usize| {
        let offset = cursor.next_multiple_of(1 << vars);
        cursor = offset + (1 << vars);
        Slice { offset, vars }
    };
    let mut witnesses = vec![None; claims.len()];
    let mut table_witness_len = 0;
    for claim in order {
        let slice = place(vars_for(claims[claim].0) + LANE_VARS);
        witnesses[claim] = Some(slice);
        if claims[claim].1.is_some() {
            table_witness_len = slice.range().end;
        }
    }
    let cells = claims
        .iter()
        .zip(witnesses)
        .map(|(&(blocks, bound), witness)| {
            let table = match bound {
                None => None,
                Some(bound) => {
                    let values = usize::try_from(bound)
                        .ok()
                        .and_then(|bound| bound.checked_mul(2)?.checked_add(1))
                        .filter(|&values| values <= usize::from(u16::MAX))
                        .ok_or(CompressError::Layout("a table exceeds the code width"))?;
                    Some((bound, place(vars_for(values))))
                }
            };
            Ok(Cells { witness: witness.expect("each claim has a slice"), blocks, table })
        })
        .collect::<Result<Vec<_>, CompressError>>()?;
    Ok((cells, cursor, table_witness_len))
}

pub(crate) const CAPACITY: &str =
    "no pinned Akita row holds the claims. At v1, direct one-step batches must fit the packed column limit and at most 64 runs. General batches hold up to 32 fresh claims alone or 31 total claims including at most 8 running claims";

impl Layout {
    /// The layout of claims of `(blocks, bound)`, a bound for a claim with a table, under the v1
    /// key of `key_blocks` blocks, if a pinned Akita row holds them ([`CAPACITY`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(claims: &[(usize, Option<u64>)], key_blocks: usize) -> Result<Self, CompressError> {
        let schedules = Schedules::of_blocks(key_blocks).ok_or(CompressError::Layout("no Akita schedule row has a key of this size"))?;
        Self::new_for(claims, schedules)
    }

    pub(crate) fn new_for(claims: &[(usize, Option<u64>)], schedules: &Schedules) -> Result<Self, CompressError> {
        let key_blocks = schedules.blocks();
        if claims.iter().any(|&(blocks, _)| blocks > key_blocks) {
            return Err(CompressError::Layout("a claim has more blocks than the key"));
        }
        let (cells, witness_len, table_witness_len) = place(claims)?;
        let table_witness_vars = vars_for(table_witness_len);
        let &(witness_vars, inverse_vars) = schedules
            .rows
            .iter()
            .find(|&&(witness, inverse)| witness >= vars_for(witness_len) && inverse >= table_witness_vars + LOOKUP_VARS)
            .ok_or(CompressError::Layout(CAPACITY))?;
        Ok(Self {
            cells,
            key_vars: schedules.key_vars,
            row_vars: schedules.row_vars,
            witness_vars,
            witness_len,
            table_witness_vars,
            table_witness_len,
            inverse_vars,
            chunk_vars: 0,
        })
    }

    /// The layout of direct-assignment fresh-only claims: packs each run's `direct_cols` into
    /// contiguous `2^chunk_vars`-aligned chunks (`chunk_vars <= 15`) under the single-group Akita
    /// rows. Each `Cells` stores `witness = Slice { offset: chunk_offset << chunk_vars, vars: chunk_vars }`
    /// and `blocks = num_chunks`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new_direct_fresh(direct_cols: &[usize], key_blocks: usize) -> Result<Self, CompressError> {
        let schedules = Schedules::of_blocks(key_blocks).ok_or(CompressError::Layout("no Akita schedule row has a key of this size"))?;
        Self::new_direct_fresh_for(direct_cols, schedules)
    }

    pub(crate) fn new_direct_fresh_for(direct_cols: &[usize], schedules: &Schedules) -> Result<Self, CompressError> {
        if direct_cols.is_empty() || direct_cols.contains(&0) {
            return Err(CompressError::Layout("no claim"));
        }
        let min_vars = direct_cols
            .iter()
            .map(|&c| c.max(2).next_power_of_two().trailing_zeros() as usize)
            .min()
            .unwrap_or(1);
        let chunk_vars = min_vars.min(15);
        let chunk_len = 1usize << chunk_vars;
        let mut cursor_chunks = 0usize;
        let mut cells = Vec::with_capacity(direct_cols.len());
        for &cols in direct_cols {
            let num_chunks = cols.div_ceil(chunk_len).max(1);
            let offset = cursor_chunks << chunk_vars;
            cursor_chunks += num_chunks;
            cells.push(Cells { witness: Slice { offset, vars: chunk_vars }, blocks: num_chunks, table: None });
        }
        let witness_len = cursor_chunks << chunk_vars;
        let &witness_vars = schedules
            .fresh_rows
            .iter()
            .find(|&&witness| witness >= vars_for(witness_len))
            .ok_or(CompressError::Layout(CAPACITY))?;
        Ok(Self {
            cells,
            key_vars: schedules.key_vars,
            row_vars: schedules.row_vars,
            witness_vars,
            witness_len,
            table_witness_vars: 0,
            table_witness_len: 0,
            inverse_vars: 0,
            chunk_vars,
        })
    }

    pub(crate) fn shape(&self) -> Shape {
        Shape { key: self.key_vars, witness: self.witness_vars, inverse: self.inverse_vars }
    }

    pub(crate) fn key_block_vars(&self) -> usize {
        self.key_vars - LANE_VARS - self.row_vars
    }

    /// The claims with a table: their witness slices, bounds and count slices.
    pub(crate) fn tables(&self) -> impl Iterator<Item = (usize, Slice, u64, Slice)> + '_ {
        self.cells.iter().enumerate().filter_map(|(claim, cells)| cells.table.map(|(bound, counts)| (claim, cells.witness, bound, counts)))
    }
}

/// DR-028's target: an argument's error is at most `2^−120`.
pub(crate) const TARGET_BITS: f64 = 120.0;

/// `−log₂` of Lean's `error` for these claims' cells, the witnesses with a table spanning
/// `2^span_vars` cells, with `matrices` matrices each (`Implementation/Folding/Lane/Computation/CompressError.lean`'s `error_params`):
///
/// `Σ_{c with a table} ((2^vars_c + 2 bound_c + 1) / q)^L + (n − 1 + κ + 1 + s + D − 1) / q²
///   + (2 + span) / q² + 3 / q² + cv / q² + 2 / q²`,
///
/// with `|K| = q²`, no public cells and the column point's `cv = 2` variables. The Akita openings
/// are ideal in it; Akita's own error is a separate term. At v1 on the lane cube, κ = 17 and
/// `2^25` cells a claim, a run of one step, its fresh claim alone, gives 121.45 bits, a run of
/// several steps 121.09, 64 runs of several steps, 128 claims, 120.02, 65 such runs 120.006 and 66
/// runs 119.994 (computed); Lean bounds up to 128 claims below `2^−120` (`v1_error_128`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn error_bits(cells: &[Cells], span_vars: usize, matrices: usize) -> f64 {
    error_bits_for(cells, span_vars, matrices, KAPPA)
}

pub(crate) fn error_bits_for(cells: &[Cells], span_vars: usize, matrices: usize, kappa: usize) -> f64 {
    let q = Q as f64;
    let lookups: f64 = cells.iter().filter_map(|cells| cells.table.map(|(bound, _)| ((cells.witness.len() as f64 + (2 * bound + 1) as f64) / q).powi(LOOKUPS as i32))).sum();
    let rings = cells.len() - 1 + kappa + 1 + matrices + (D - 1);
    let rest = rings + (2 + span_vars) + 3 + LOOKUP_VARS + 2;
    -(lookups + rest as f64 / (q * q)).log2()
}

/// `−log₂` of the density of a fresh sum-check's draws, `(ℓ + d) / q²` for a point of `ℓ`
/// coordinates and rounds of degree `d` (`freshGame_densityLe`): 122.96 bits at v1's `ℓ = 25` and
/// `d = 8` (computed).
pub(crate) fn fresh_bits(variables: usize, degree: usize) -> f64 {
    let q = Q as f64;
    -(((variables + degree) as f64) / (q * q)).log2()
}

/// `−log₂` of the density of a batched fresh sum-check's draws, `(ℓ + d + k) / q²`.
pub(crate) fn batched_fresh_bits(variables: usize, degree: usize, runs: usize) -> f64 {
    let q = Q as f64;
    -(((variables + degree + runs) as f64) / (q * q)).log2()
}

/// `−log₂` of the density of the fresh-only scalar-claim main argument, `(k − 1 + s + 2) / q²`.
pub(crate) fn fresh_only_error_bits(claims: usize, matrices: usize) -> f64 {
    let q = Q as f64;
    -(((claims.saturating_sub(1) + matrices + 2) as f64) / (q * q)).log2()
}
