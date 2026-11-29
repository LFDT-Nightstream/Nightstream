//! Where each claim's cells are in the two polynomials that a proof commits (SPEC.md section 6).

use crate::akita::requests::Word;
use neo_math::{D, K};

use crate::akita::{Schedules, Shape};
use crate::key::ROW_VARS;
use crate::{Error, Norm};

pub(crate) const LANE_VARS: usize = {
    let vars = 6;
    assert!(D == 1 << vars);
    vars
};

pub(crate) const LOOKUPS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CellSlice {
    pub(crate) offset: usize,
    pub(crate) vars: usize,
}

impl CellSlice {
    pub(crate) fn len(self) -> usize {
        1 << self.vars
    }

    pub(crate) fn range(self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.len()
    }

    pub(crate) fn selector(self, point: &[K]) -> K {
        let mut bits = self.offset;
        let mut value = Word::ONE;
        let mut i = 0;
        while i < point.len() {
            if i >= self.vars {
                let x = Word::from_coordinate(point[i]);
                let factor = if bits % 2 == 1 { x } else { x.one_minus() };
                value = value.mul(factor);
            }
            bits /= 2;
            i += 1;
        }
        value.coordinate()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cells {
    pub(crate) witness: CellSlice,
    pub(crate) blocks: usize,
    pub(crate) table: Option<(u64, CellSlice)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub(crate) cells: Vec<Cells>,
    pub(crate) key_vars: usize,
    pub(crate) witness_vars: usize,
    pub(crate) witness_len: usize,
    pub(crate) table_witness_vars: usize,
    pub(crate) table_witness_len: usize,
    pub(crate) inverse_vars: usize,
}

fn vars_for(cells: usize) -> usize {
    cells.next_power_of_two().trailing_zeros() as usize
}

fn place(cursor: &mut usize, vars: usize) -> CellSlice {
    let offset = cursor.next_multiple_of(1 << vars);
    *cursor = offset + (1 << vars);
    CellSlice { offset, vars }
}

struct Witnesses {
    slices: Vec<Option<CellSlice>>,
    span: usize,
    end: usize,
}

fn place_witnesses(claims: &[(usize, Norm)], key_blocks: usize) -> Result<Witnesses, Error> {
    if claims.iter().any(|&(blocks, _)| blocks == 0) {
        return Err(Error::Layout("a claim has no block"));
    }
    if claims.iter().any(|&(blocks, _)| blocks > key_blocks) {
        return Err(Error::Layout("a claim has more blocks than the key"));
    }
    if !claims
        .iter()
        .any(|&(_, norm)| matches!(norm, Norm::Table { .. }))
    {
        return Err(Error::Layout("no claim has a table"));
    }
    let mut order: Vec<usize> = (0..claims.len()).collect();
    order.sort_by_key(|&claim| {
        let (blocks, norm) = claims[claim];
        (matches!(norm, Norm::BoundByCaller), std::cmp::Reverse(vars_for(blocks)))
    });
    let mut cursor = 0;
    let mut witnesses = vec![None; claims.len()];
    let mut table_witness_len = 0;
    for claim in order {
        let (blocks, norm) = claims[claim];
        let slice = place(&mut cursor, vars_for(blocks) + LANE_VARS);
        witnesses[claim] = Some(slice);
        if matches!(norm, Norm::Table { .. }) {
            table_witness_len = slice.range().end;
        }
    }
    Ok(Witnesses {
        slices: witnesses,
        span: table_witness_len,
        end: cursor,
    })
}

fn count_slice(bound: u64, cursor: &mut usize) -> Result<CellSlice, Error> {
    let values = usize::try_from(bound)
        .ok()
        .and_then(|bound| bound.checked_mul(2)?.checked_add(1))
        .filter(|&values| values <= usize::from(u16::MAX))
        .ok_or(Error::Layout("a table exceeds the code width"))?;
    Ok(place(cursor, vars_for(values)))
}

fn select_dimensions(rows: &[(usize, usize)], cursor: usize, span: usize) -> Result<(usize, usize), Error> {
    let mut i = 0;
    while i < rows.len() {
        let (witness, inverse) = rows[i];
        if witness >= vars_for(cursor) && inverse >= vars_for(span) {
            return Ok((witness, inverse));
        }
        i += 1;
    }
    Err(Error::Layout("no Akita schedule row holds the cells"))
}

impl Schedules {
    fn dimensions(&self, cursor: usize, span: usize) -> Result<(usize, usize), Error> {
        select_dimensions(self.rows, cursor, span)
    }
}

fn count_slices(claims: &[(usize, Norm)], mut cursor: usize) -> Result<(Vec<CellSlice>, usize), Error> {
    let counts = claims
        .iter()
        .filter_map(|&(_, norm)| match norm {
            Norm::Table { bound } => Some(count_slice(bound, &mut cursor)),
            Norm::BoundByCaller => None,
        })
        .collect::<Result<_, _>>()?;
    Ok((counts, cursor))
}

fn claim_cells(claims: &[(usize, Norm)], witnesses: &[Option<CellSlice>], counts: &[CellSlice]) -> Vec<Cells> {
    let mut cells = Vec::with_capacity(claims.len());
    let mut count_index = 0;
    while cells.len() < claims.len() {
        let i = cells.len();
        let (blocks, norm) = claims[i];
        let table = match norm {
            Norm::Table { bound } => {
                let counts = counts[count_index];
                count_index += 1;
                Some((bound, counts))
            }
            Norm::BoundByCaller => None,
        };
        let witness = witnesses[i].expect("each claim has a slice");
        cells.push(Cells { blocks, witness, table });
    }
    cells
}

impl Layout {
    pub fn new(claims: &[(usize, Norm)], key_blocks: usize) -> Result<Self, Error> {
        let schedules =
            Schedules::of_blocks(key_blocks).ok_or(Error::Layout("no Akita schedule row has a key of this size"))?;
        let witnesses = place_witnesses(claims, key_blocks)?;
        let (counts, cursor) = count_slices(claims, witnesses.end)?;
        let cells = claim_cells(claims, &witnesses.slices, &counts);
        let table_witness_len = witnesses.span;
        let (witness_vars, inverse_vars) = schedules.dimensions(cursor, table_witness_len)?;
        let table_witness_vars = vars_for(table_witness_len);
        Ok(Self {
            cells,
            key_vars: schedules.key_vars,
            witness_vars,
            witness_len: cursor,
            table_witness_vars,
            table_witness_len,
            inverse_vars,
        })
    }

    pub(crate) fn shape(&self) -> Shape {
        Shape {
            key: self.key_vars,
            witness: self.witness_vars,
            inverse: self.inverse_vars,
        }
    }

    pub(crate) fn key_block_vars(&self) -> usize {
        self.key_vars - LANE_VARS - ROW_VARS
    }

    pub(crate) fn tables(&self) -> impl Iterator<Item = (usize, CellSlice, u64, CellSlice)> + '_ {
        self.cells.iter().enumerate().filter_map(|(claim, cells)| {
            cells
                .table
                .map(|(bound, counts)| (claim, cells.witness, bound, counts))
        })
    }

    pub fn witness_vars(&self) -> usize {
        self.witness_vars
    }

    pub fn inverse_vars(&self) -> usize {
        self.inverse_vars
    }

    pub fn witness_cells(&self) -> usize {
        self.cells.iter().map(|cells| cells.blocks * D).sum()
    }
}

#[cfg(test)]
#[path = "../tests/unit/layout.rs"]
mod tests;
