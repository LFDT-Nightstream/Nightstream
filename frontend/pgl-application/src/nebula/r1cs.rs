//! A memory application from the R1CS relation of one row (SPEC.md section
//! 7.6). The WASM relation of `neo-wasm` and the Starstream interleaving
//! relation both use it. One Nebula step proves `rows` consecutive rows, so
//! the rows share the fixed F′ cost of a fold. Its private words are the
//! witnesses `z` of its rows. The default layout uses one block of the one-row
//! width per row. `with_shared` stores local columns by row and selected shared
//! columns by group. Both layouts use one constant-one column. Its relation is the
//! rank-one rows, with private output range checks omitted at internal boundaries,
//! then one equality row for each continuity link
//! between neighbor rows. Its state is the continuity words, one per link:
//! the `next_step_column`s of its first row in, the `previous_step_column`s
//! of its last row out. `CatalogBinding` checks every memory of the batched
//! catalog (Lean `Spec.Nebula.MemoryTrace.batchCatalog`) in the regions of a
//! `Size`, so one circuit serves every run whose memories fit those regions.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/r1cs.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use crate::ccs::CcsMatrix;
use crate::FieldOps;
use crate::F;
use crate::{ContinuityCatalog, GadgetDescriptor, MemoryCatalog, MemoryPortActivation, MemoryPortKind, R1csRelation};

use super::app::{Application, Memory, Transition};
use super::catalog::{CatalogBinding, CatalogBindingError, CatalogRowError, Region};
use super::expr::{Expr, Row};
use super::geometry::Geometry;
use super::rows::View;
use super::{MemoryPreload, Program};

mod ranges;
mod shared;
pub use shared::SharedColumns;
use shared::StepLayout;

/// The terms `(column, coefficient)` of one side of a rank-one row.
pub type Terms = Vec<(usize, F)>;

/// A construction-time range-check occurrence (SPEC.md section 7.6).
/// Batching validates these hints against the final rows and all bit uses.
#[derive(Clone, Debug)]
pub struct RangeCheck {
    pub column: usize,
    pub bits: Range<usize>,
    pub rows: Range<usize>,
}

impl RangeCheck {
    pub fn from_relation<Owner>(relation: &R1csRelation<Owner>) -> Vec<Self> {
        relation
            .catalog()
            .gadget_occurrences()
            .iter()
            .filter_map(|gadget| {
                let GadgetDescriptor::RangeCheck { column, bits } = gadget.descriptor() else {
                    return None;
                };
                Some(Self {
                    column: *column,
                    bits: bits.clone(),
                    rows: gadget.row_range().clone(),
                })
            })
            .collect()
    }
}

/// The R1CS relation of one row: `[A_i, B_i, C_i]` of each rank-one row
/// `(A_i·z)(B_i·z) = C_i·z` over the row's `width` columns. Column `one`
/// holds the constant 1.
#[derive(Clone, Debug)]
pub struct RowRelation {
    pub rows: Vec<[Terms; 3]>,
    pub width: usize,
    pub one: usize,
    pub range_checks: Vec<RangeCheck>,
}

impl RowRelation {
    /// The rank-one rows of a relation that the relation builders made
    /// (`crate::R1csBuilder`), with its constant-one column. A
    /// memory verifier takes no column values, so the relation may have no
    /// verifier-supplied column other than the constant-one column.
    pub fn of<Owner>(relation: &R1csRelation<Owner>) -> Result<Self, R1csApplicationError> {
        if (0..relation.public_input_count()).any(|column| column != relation.const_one_column()) {
            return Err(R1csApplicationError::PublicInput);
        }
        let structure = relation.structure();
        let mut rows = vec![[Terms::new(), Terms::new(), Terms::new()]; structure.n()];
        for (side, matrix) in structure.matrices().iter().take(3).enumerate() {
            let CcsMatrix::Csc(csc) = matrix else {
                return Err(R1csApplicationError::Matrix);
            };
            for column in 0..csc.ncols() {
                for entry in csc.column_range(column) {
                    rows[csc.row_index(entry)][side].push((column, csc.vals()[entry]));
                }
            }
        }
        Ok(Self {
            rows,
            width: relation.column_count(),
            one: relation.const_one_column(),
            range_checks: RangeCheck::from_relation(relation),
        })
    }
}

/// One fixed circuit of an `R1csApplication`: its geometry, the rows of each
/// step, the region of each checked memory, and the slot plan over the ranks
/// of the batched catalog (memories, then rows, then ports).
#[derive(Clone, Debug)]
pub struct Size<Id> {
    pub geometry: Geometry,
    pub rows: NonZeroUsize,
    pub regions: Vec<(Id, Region)>,
    pub slots: Vec<Vec<usize>>,
}

/// The slot plan of `rows` rows in each step from the one-row slot plan
/// `plan` of `catalog`: the plan for row 0, then for row 1, and so on. Each
/// one-row rank `s` of memory `m` becomes the batched rank
/// `rows · offset_m + row · P_m + (s − offset_m)`, where `offset_m` is the
/// first one-row rank of `m` and `P_m` its port count. Inside one memory the
/// batched ranks are in row order. A plan that keeps each dependent pair of
/// one row in order keeps it in order across the rows too (SPEC.md section
/// 7.6, rule 2), because two dependent ports share a memory. The batched plan
/// has `rows` times the one-row slots.
/// A rank outside the catalog or an unrepresentable batched plan returns `Plan`.
pub fn batched_slots<Id>(
    catalog: &MemoryCatalog<Id>,
    plan: &[Vec<usize>],
    rows: NonZeroUsize,
) -> Result<Vec<Vec<usize>>, CatalogBindingError> {
    let memories = catalog.entries();
    let mut offsets = Vec::with_capacity(memories.len());
    let mut ranks = 0usize;
    for memory in memories {
        offsets.push(ranks);
        ranks = ranks
            .checked_add(memory.ports.len())
            .ok_or(CatalogBindingError::Plan)?;
    }
    if plan.iter().flatten().any(|rank| *rank >= ranks) {
        return Err(CatalogBindingError::Plan);
    }
    if plan.is_empty() {
        return Ok(Vec::new());
    }
    ranks
        .checked_mul(rows.get())
        .ok_or(CatalogBindingError::Plan)?;
    let slots = plan
        .len()
        .checked_mul(rows.get())
        .ok_or(CatalogBindingError::Plan)?;
    let mut batched = Vec::new();
    batched
        .try_reserve_exact(slots)
        .map_err(|_| CatalogBindingError::Plan)?;
    let rank = |row: usize, s: usize| {
        let m = offsets.partition_point(|offset| *offset <= s) - 1;
        rows.get() * offsets[m] + row * memories[m].ports.len() + (s - offsets[m])
    };
    batched.extend((0..rows.get()).flat_map(|row| {
        plan.iter()
            .map(move |slot| slot.iter().map(|s| rank(row, *s)).collect())
    }));
    Ok(batched)
}

/// A relation of one row as a Nebula application, `rows` rows in each step.
#[derive(Clone, Debug)]
pub struct R1csApplication<Id> {
    relation: Arc<StepRelation>,
    links: Arc<Vec<(usize, usize)>>,
    layout: StepLayout,
    binding: CatalogBinding<Id>,
}

#[derive(Debug)]
struct RowPlacement {
    group_start_only: bool,
    last_only: bool,
}

#[derive(Debug)]
struct StepRelation {
    source: Vec<[Terms; 3]>,
    placements: Vec<RowPlacement>,
    placed_rows: usize,
}

impl StepRelation {
    fn new(relation: RowRelation, layout: &StepLayout, omitted: &BTreeSet<usize>) -> Self {
        let rows = layout.rows.get();
        let group_rows = layout.group_rows.get();
        let mut placed_rows = 0;
        let placements = relation
            .rows
            .iter()
            .enumerate()
            .map(|(index, sides)| {
                let mut columns = sides.iter().flatten().map(|(column, _)| *column);
                let block_only = group_rows > 1
                    && columns.clone().any(|column| layout.is_shared(column))
                    && columns.all(|column| column == relation.one || layout.is_shared(column));
                let last_only = omitted.contains(&index);
                placed_rows += match (block_only, last_only) {
                    (false, false) => rows,
                    (false, true) => 1,
                    (true, false) => rows.div_ceil(group_rows),
                    (true, true) => usize::from((rows - 1).is_multiple_of(group_rows)),
                };
                RowPlacement {
                    group_start_only: block_only,
                    last_only,
                }
            })
            .collect();
        Self {
            source: relation.rows,
            placements,
            placed_rows,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum R1csApplicationError {
    #[error("a matrix of the relation is not in CSC form")]
    Matrix,
    #[error(transparent)]
    Binding(#[from] CatalogBindingError),
    #[error("a memory of the catalog has no region, so the circuit would not check it")]
    Unchecked,
    #[error("the relation has a verifier-supplied column other than the constant-one column, which no memory verifier supplies")]
    PublicInput,
    #[error("a relation, continuity, or memory column is outside the row witness")]
    Column,
    #[error("the batched witness or relation dimensions overflow")]
    Dimension,
    #[error("a shared column is repeated, outside the row, or used by the constant, continuity, or memory interface")]
    SharedColumn,
}

/// Why a step input has no step.
#[derive(Debug, thiserror::Error)]
pub enum R1csStepError {
    #[error("the step input has {words} words, not the {expected} words of its rows")]
    Width { words: usize, expected: usize },
    #[error("the first row does not start from the state")]
    State,
    #[error(transparent)]
    Row(#[from] CatalogRowError),
    #[error("rank-one row {row} of the step relation does not hold")]
    Relation { row: usize },
}

fn previous(link: &(usize, usize)) -> usize {
    link.0
}

fn next(link: &(usize, usize)) -> usize {
    link.1
}

impl<Id: Clone + Eq> R1csApplication<Id> {
    /// The application of `relation`, its continuity links, and its memory
    /// catalog for `size`. The size must give each memory of the catalog a
    /// region, so that the circuit checks every memory.
    /// Every relation, continuity, and memory column must be inside the row.
    /// Batched witness and relation dimensions must fit the address space.
    pub fn new(
        relation: RowRelation,
        continuity: &ContinuityCatalog,
        catalog: &MemoryCatalog<Id>,
        size: Size<Id>,
    ) -> Result<Self, R1csApplicationError> {
        Self::with_shared(relation, continuity, catalog, size, SharedColumns::NONE)
    }

    /// SPEC.md section 7.6. Share the selected columns in consecutive groups.
    /// The final group can have fewer rows. Interface columns cannot be shared.
    pub fn with_shared(
        relation: RowRelation,
        continuity: &ContinuityCatalog,
        catalog: &MemoryCatalog<Id>,
        size: Size<Id>,
        shared: SharedColumns,
    ) -> Result<Self, R1csApplicationError> {
        let layout = StepLayout::new(relation.width, relation.one, size.rows, &shared)?;
        let links: Vec<(usize, usize)> = continuity
            .links()
            .map(|link| (link.previous_step_column, link.next_step_column))
            .collect();
        let (row_width, one) = (relation.width, relation.one);
        let check_column = |column| {
            if column >= row_width {
                Err(R1csApplicationError::Column)
            } else if layout.is_shared(column) {
                Err(R1csApplicationError::SharedColumn)
            } else {
                Ok(())
            }
        };
        check_column(one)?;
        if relation
            .rows
            .iter()
            .flatten()
            .flatten()
            .any(|(column, _)| *column >= row_width)
        {
            return Err(R1csApplicationError::Column);
        }
        for (previous, next) in &links {
            check_column(*previous)?;
            check_column(*next)?;
        }
        for port in catalog.entries().iter().flat_map(|memory| &memory.ports) {
            for column in &port.address_columns {
                check_column(*column)?;
            }
            check_column(port.value_column)?;
            if let MemoryPortKind::Write {
                value_before_column: Some(column),
            } = port.kind
            {
                check_column(column)?;
            }
            match port.activation {
                MemoryPortActivation::When(column) | MemoryPortActivation::Unless(column) => check_column(column)?,
                MemoryPortActivation::Always => {}
            }
        }
        relation
            .rows
            .len()
            .checked_mul(size.rows.get())
            .and_then(|rows| {
                links
                    .len()
                    .checked_mul(size.rows.get() - 1)
                    .and_then(|continuity| rows.checked_add(continuity))
            })
            .ok_or(R1csApplicationError::Dimension)?;
        let column = |row: usize, column: usize| layout.column(row, column);
        let batched = catalog.batched(size.rows, column);
        let binding = CatalogBinding::new(&batched, &size.geometry, size.regions, &size.slots)?;
        if !binding.host_checked().is_empty() {
            return Err(R1csApplicationError::Unchecked);
        }
        let omitted = ranges::internal_output_checks(&relation, &links, &layout, catalog);
        Ok(Self {
            relation: Arc::new(StepRelation::new(relation, &layout, &omitted)),
            links: Arc::new(links),
            layout,
            binding,
        })
    }

    /// The program images of a preload, in the application's regions.
    pub fn program(&self, preload: &MemoryPreload<Id>) -> Result<Program, CatalogBindingError>
    where
        Id: Copy + Ord,
    {
        self.binding.program(preload)
    }

    /// The rank-one rows of one step's relation: the rows of each row, then
    /// the continuity rows between neighbor rows.
    pub fn relation_rows(&self) -> usize {
        self.relation.placed_rows + (self.layout.rows.get() - 1) * self.links.len()
    }

    /// Map a source column to its step witness position, or reject an index
    /// outside this layout (SPEC.md section 7.6).
    pub fn witness_column(&self, row: usize, column: usize) -> Option<usize> {
        self.layout.checked_column(row, column)
    }

    /// The number of source rows in one step.
    pub fn trace_rows(&self) -> usize {
        self.layout.rows.get()
    }

    /// The previous and next columns of each state word.
    pub fn links(&self) -> &[(usize, usize)] {
        &self.links
    }

    /// Run the same width, state and port checks as `Application::step`.
    /// On success the transition owns the supplied witness.
    pub fn step_owned(&self, state: &[u64], z: Vec<F>, memory: &Memory) -> Result<Transition<Vec<u64>>, R1csStepError> {
        self.transition(state, z, memory)
    }

    fn transition(
        &self,
        state: &[u64],
        input: impl AsRef<[F]> + Into<Vec<F>>,
        memory: &Memory,
    ) -> Result<Transition<Vec<u64>>, R1csStepError> {
        let z = input.as_ref();
        if z.len() != self.aux() {
            return Err(R1csStepError::Width {
                words: z.len(),
                expected: self.aux(),
            });
        }
        if self.link_words(z, 0, next) != state {
            return Err(R1csStepError::State);
        }
        Ok(Transition {
            next: self.output_words(z),
            ports: self.binding.ports(z, memory)?,
            aux: input.into(),
        })
    }

    /// Check the rank-one rows and constant word. Memory checks belong to
    /// the complete Nebula relation (SPEC.md section 7.6).
    pub fn check(&self, z: &[F]) -> Result<(), R1csStepError> {
        if z.len() != self.aux() {
            return Err(R1csStepError::Width {
                words: z.len(),
                expected: self.aux(),
            });
        }
        let source = self.source_rows().map(|(row, [a, b, c])| {
            let affine = |terms: &Terms| {
                terms.iter().fold(F::ZERO, |sum, (column, coefficient)| {
                    sum + *coefficient * z[self.column(row, *column)]
                })
            };
            affine(a) * affine(b) != affine(c)
        });
        let one = z[self.layout.one];
        let continuity = self
            .continuity_rows()
            .map(|(previous, next)| (z[previous] - z[next]) * one != F::ZERO);
        if let Some(row) = source.chain(continuity).position(|failed| failed) {
            return Err(R1csStepError::Relation { row });
        }
        if one != F::ONE {
            return Err(R1csStepError::Relation {
                row: self.relation_rows(),
            });
        }
        Ok(())
    }

    /// The state words that step input `z` ends in: the
    /// `previous_step_column`s of its last row.
    pub fn output_words(&self, z: &[F]) -> Vec<u64> {
        self.link_words(z, self.layout.rows.get() - 1, previous)
    }

    /// The position in the state words of the link whose one-row
    /// `previous_step_column` is `column`.
    pub fn state_position(&self, column: usize) -> Option<usize> {
        self.links.iter().position(|link| previous(link) == column)
    }

    fn column(&self, row: usize, column: usize) -> usize {
        self.layout.column(row, column)
    }

    fn source_rows(&self) -> impl Iterator<Item = (usize, &[Terms; 3])> + '_ {
        let last = self.layout.rows.get() - 1;
        (0..=last).flat_map(move |row| {
            let group_start = row.is_multiple_of(self.layout.group_rows.get());
            self.relation
                .source
                .iter()
                .zip(&self.relation.placements)
                .filter(move |(_, placement)| {
                    (!placement.group_start_only || group_start) && (!placement.last_only || row == last)
                })
                .map(move |(sides, _)| (row, sides))
        })
    }

    fn continuity_rows(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (1..self.layout.rows.get()).flat_map(move |row| {
            self.links
                .iter()
                .map(move |link| (self.column(row - 1, previous(link)), self.column(row, next(link))))
        })
    }

    fn link_words(&self, z: &[F], row: usize, column: fn(&(usize, usize)) -> usize) -> Vec<u64> {
        self.links
            .iter()
            .map(|link| z[self.column(row, column(link))].as_canonical_u64())
            .collect()
    }
}

impl<Id: Clone + Eq> Application for R1csApplication<Id> {
    type Input = Vec<F>;
    type State = Vec<u64>;
    type Error = R1csStepError;

    fn width(&self) -> usize {
        self.links.len()
    }

    fn aux(&self) -> usize {
        self.layout.words()
    }

    fn port_count(&self) -> usize {
        self.binding.port_count()
    }

    fn words(&self, state: &Vec<u64>) -> Vec<u64> {
        state.clone()
    }

    /// Each rank-one row as `C·z − (A·z)(B·z)`; `z[one] = 1`; the
    /// `next_step_column`s of the first row equal the input state and the
    /// `previous_step_column`s of the last row the output state; then the
    /// binding rows. Every row but `z[one] = 1` reads the constant 1 in place
    /// of `z[one]` (Lean `PortApp.fixColumn`), so a row `x · (x − one)` reads
    /// only `x` and gives `x` a bit slot (SPEC.md section 7.6).
    fn rows(&self, view: &View) -> Result<Vec<Row>, crate::Error> {
        let one = view.aux(self.layout.one);
        let mut z: Vec<Expr> = (0..self.aux()).map(|column| view.aux(column)).collect();
        z[self.layout.one] = Expr::constant(1);
        let binding = self.binding.rows(view, &z)?;
        let mut rows = Vec::with_capacity(self.relation_rows() + 1 + 2 * self.links.len() + binding.len());
        rows.extend(self.source_rows().map(|(row, sides)| {
            Row::RankOne(sides.each_ref().map(|terms| {
                terms
                    .iter()
                    .map(|(column, coefficient)| (z[self.column(row, *column)].clone(), *coefficient))
                    .collect()
            }))
        }));
        rows.extend(self.continuity_rows().map(|(previous, next)| {
            Row::RankOne([
                vec![(z[previous].clone(), F::ONE), (z[next].clone(), -F::ONE)],
                vec![(z[self.layout.one].clone(), F::ONE)],
                Vec::new(),
            ])
        }));
        rows.push((one - Expr::constant(1)).into());
        let last = self.layout.rows.get() - 1;
        for (k, link) in self.links.iter().enumerate() {
            rows.push((z[self.column(0, next(link))].clone() - view.input(k)).into());
            rows.push((z[self.column(last, previous(link))].clone() - view.output(k)).into());
        }
        rows.extend(binding.into_iter().map(Row::Expr));
        Ok(rows)
    }

    fn step(&self, state: &Vec<u64>, z: &Vec<F>, memory: &Memory) -> Result<Transition<Vec<u64>>, R1csStepError> {
        self.transition(state, z.as_slice(), memory)
    }
}
