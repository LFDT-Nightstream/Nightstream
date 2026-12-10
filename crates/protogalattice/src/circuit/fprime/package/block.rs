//! # An application's block that Lean emits whole

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::Fq;

use super::PackageError;
use super::recipe::{Form, Parser, Recipe, parse_program};
use super::rows::{Value, failing_row};
use crate::circuit::ccs::Ccs;
#[cfg(feature = "prover")]
use crate::circuit::ccs::Cell;
use crate::folding::Span;
use crate::support::wire::Reader;

/// An application's block that Lean emits whole, DR-037's step and close blocks among them
/// (`vectors/memory_run/`, `Implementation/Export/Circuits/MemoryRunVectors.lean`): its CCS on
/// the block's local columns, `1`, `z_i`, `z_{i+1}`, the block's `words` private words and then its
/// own columns, its prover's batches, the first after the words, the `w` forms of `z_{i+1}` on
/// those columns (`next.bin`), and its own columns' spans (the metadata's `spans` runs,
/// `RunBlock.spans` and `CloseBlock.spans`, on which Lean proves every `lane` column a bit in every
/// valid witness, `RunBlock.spans_fit` and `CloseBlock.spans_fit`). Lean proves the blocks' meaning
/// (`RunBlock.block_sound`, `RunBlock.block_complete`, `CloseBlock.block_sound`,
/// `CloseBlock.block_complete`) and that the forms give `z_{i+1}` whenever the rows hold
/// (`RunBlock.nextForms_eval`, `CloseBlock.nextForms_eval`), and Rust builds no part of it. Its
/// program and forms are untrusted for soundness, since the CCS's rows check every value they
/// give, and both [`LeanBlock::assignment`] and the prover's `execute` check every row before they
/// return.
///
/// The batches never read `z_{i+1}`, and the forms read neither state, as the loader checks, so
/// `z_{i+1}` is read from the forms once the batches have run. The batches use the arithmetic
/// alone, no natural-number step, so the prover runs them on secrets. Attach it to `F'` with
/// [`LaneAssembly::new`](crate::LaneAssembly::new); each IVC step's private inputs are its words.
#[derive(Clone, Debug)]
pub struct LeanBlock {
    pub(super) ccs: BlockMatrices,
    pub(super) words: usize,
    pub(super) columns: usize,
    pub(super) rows: usize,
    #[cfg(feature = "prover")]
    pub(super) rows_sorted: bool,
    #[cfg(feature = "prover")]
    pub(super) boolean_rows: Option<BooleanRows>,
    pub(super) recipes: Arc<[Recipe]>,
    pub(super) next: Arc<[Form]>,
    pub(super) spans: Arc<[Span]>,
}

#[derive(Clone, Debug)]
pub(super) enum BlockMatrices {
    Local(Arc<Ccs>),
    #[cfg(feature = "prover")]
    Placed(Arc<PlacedBlock>),
}

#[cfg(feature = "prover")]
#[derive(Debug)]
pub(super) struct PlacedBlock {
    pub(super) setup: crate::folding::LaneSetup,
    pub(super) at: crate::circuit::fprime::assembly::Interface,
    ranges: Vec<core::ops::Range<usize>>,
    log_rows: u32,
    log_cols: u32,
    local: std::sync::OnceLock<Ccs>,
}

#[cfg(feature = "prover")]
impl PlacedBlock {
    pub(super) fn matrices(&self) -> impl Iterator<Item = &[Cell]> {
        self.setup.private_matrices().iter().zip(&self.ranges).map(|(m, range)| &m[range.clone()])
    }

    fn local_ccs(&self) -> &Ccs {
        self.local.get_or_init(|| {
            let at = self.at;
            let matrices = self.matrices().map(|cells| cells.iter().map(|c| {
                let col = at.local_column(c.col as usize);
                Cell { row: c.row - at.first_row as u32, col: col as u32, val: c.val }
            }).collect()).collect();
            let terms = self.setup.verifier_key().summary().terms().to_vec();
            Ccs::unpadded(1 << self.log_rows, 1 << self.log_cols, matrices, terms, at.state_width)
                .expect("the placed cells came from this validated Lean block")
        })
    }
}

/// A consecutive range of exact `x · (x − 1) = 0` rows. Matrix A has precisely one unit
/// cell per row in the range, so its original cells supply the column indices without a copy.
#[cfg(feature = "prover")]
#[derive(Clone, Debug)]
pub(super) struct BooleanRows {
    pub(super) rows: core::ops::Range<usize>,
    pub(super) first_cell: usize,
}

#[cfg(feature = "prover")]
impl BooleanRows {
    pub(super) fn longest(ccs: &Ccs) -> Option<Self> {
        let [a, b, c, s] = ccs.matrices() else { return None };
        if ccs.summary().terms() != crate::circuit::ccs::row::terms() {
            return None;
        }
        let (mut b, mut c, mut s) = (&b[..], &c[..], &s[..]);
        let mut start = 0;
        let mut best = 0..0;
        for (i, x) in a.iter().enumerate() {
            let row = x.row;
            if x.val != Fq::ONE || (i > 0 && a[i - 1].row == row) || a.get(i + 1).is_some_and(|v| v.row == row) {
                start = i + 1;
                continue;
            }
            for cells in [&mut b, &mut c, &mut s] {
                while cells.first().is_some_and(|v| v.row < row) { *cells = &cells[1..]; }
            }
            let bit = matches!(b, [one, y, rest @ ..] if one.row == row && one.col == 0 && one.val == -Fq::ONE
                && y.row == row && y.col == x.col && y.val == Fq::ONE && rest.first().is_none_or(|v| v.row != row))
                && c.first().is_none_or(|v| v.row != row) && s.first().is_none_or(|v| v.row != row);
            if !bit {
                start = i + 1;
                continue;
            }
            if i > start && a[i - 1].row + 1 != row {
                start = i;
            }
            if i + 1 - start > best.len() {
                best = start..i + 1;
            }
        }
        if best.is_empty() { return None; }
        let first = a[best.start].row as usize;
        Some(Self { rows: first..first + best.len(), first_cell: best.start })
    }
}

impl LeanBlock {
    /// Load a block's `ccs.bin`, `witness.bin` and `next.bin`, for `words` private words after
    /// `1` and the two states, its own columns on `spans`, runs of `(span, count)` in order from
    /// the first own column, as the metadata lists them.
    ///
    /// # Witness recipes
    ///
    /// For state width `w`, the first batch must start at local column `1 + 2w + words`, and each later batch at the column after the batch before it.
    /// A value may read `1`, `z_i`, the private words and the columns of earlier batches.
    /// A value must not read a column of its own batch or of a later one, since a batch is evaluated on the columns before it (`Implementation/Circuits/Rows/Basic.lean`, `Op.fill`).
    /// A value must not read a word of `z_{i+1}`.
    ///
    /// A recipe must use field arithmetic only: constants, forms, `+`, `−`, `·`, powers, finite sums and the Poseidon2 trace.
    /// `Expr.ofNat` and `Expr.ofLimbs` are rejected.
    /// The prover runs a block's recipes on `Secret<Fq>`, which has the ring's `+`, `−` and `·` and no division or remainder of a natural number (`support/backend/secret.rs`).
    /// The prover's side must be constant-time (`crates/DESIGN.md`, "Shared arithmetic, one-sided secrecy" and "Secret on entry").
    /// [`Package::from_bytes`](super::Package::from_bytes) accepts both expressions, since every input of `F'` is public.
    ///
    /// A value that field arithmetic does not give, such as a quotient, a carry, a bit or digit limb or an inverse, must be computed by the caller and passed as one of the `words` private words.
    /// The block's CCS rows must constrain every such word.
    /// The words and the program are untrusted for soundness, and the rows are the only check on them.
    /// The memory block uses this pattern: `HonestRun` (`crate::circuit::memory`) computes the block's words in Rust on `Secret<Fq>`, its difference and timestamp bits among them, and the block reads them as private words.
    ///
    /// # Boolean rows
    ///
    /// Under `prover`, the row check that the prover runs on a block's secret assignment (`execute`) has a fast path for one run of bit rows.
    /// [`LeanBlock::assignment`], which runs on public values, does not use it.
    /// The run is the longest sequence of consecutive rows in which every row has exactly this shape, for a column `x` of the row's choice:
    ///
    /// * matrix A holds one cell, with coefficient `1` on `x`;
    /// * matrix B holds two cells in this order, coefficient `−1` on column 0 and coefficient `1` on `x`;
    /// * matrices C and S hold no cell.
    ///
    /// This is the row `x · (x − 1) = 0`.
    /// The fast path also requires the cells of every matrix in row order and the CCS's terms to be `A ∘ B − C + S⁷`.
    /// A row `x · x = x`, in which A, B and C each hold `x` (Lean's `Row.bit`, `Implementation/Circuits/Rows/Rows.lean`), is accepted and does not take the fast path.
    /// Every row outside the run is checked by the general row evaluation, and the verdict does not depend on the path.
    ///
    /// # Errors
    ///
    /// * [`PackageError::Format`]: the CCS or the program does not decode.
    /// * [`PackageError::Width`]: the program's columns exceed the CCS's size, or a cell reads a column past them.
    /// * [`PackageError::Batch`]: a batch breaks a rule above or a rule of the program format; its [`BatchError`](super::BatchError) names the rule and, for a read, the column.
    ///   [`BatchError::NaturalNumber`](super::BatchError::NaturalNumber) and [`BatchError::ReadsNextState`](super::BatchError::ReadsNextState) are reported after the whole program has parsed.
    /// * [`PackageError::Next`]: `next.bin` is not `w` forms on the block's own columns.
    /// * [`PackageError::Spans`]: the span runs do not cover the block's own columns.
    pub fn from_bytes(ccs: &[u8], witness: &[u8], next: &[u8], words: usize, spans: &[(Span, usize)]) -> Result<LeanBlock, PackageError> {
        let ccs = Ccs::from_bytes(ccs)?;
        let w = ccs.summary().state_width() as usize;
        let start = (1 + 2 * w).checked_add(words).ok_or(PackageError::Width)?;
        let (recipes, columns) = parse_program(witness, start)?;
        if columns > 1 << ccs.summary().log_size() || ccs.matrices().iter().flatten().any(|c| c.col as usize >= columns) {
            return Err(PackageError::Width);
        }
        let z_next = 1 + w..1 + 2 * w;
        let mut batch_start = start;
        for (batch, recipe) in recipes.iter().enumerate() {
            if let Some(rule) = recipe.unfit_for_secrets(&z_next) {
                return Err(PackageError::Batch { batch, start: batch_start, rule });
            }
            batch_start += recipe.columns();
        }
        let mut p = Parser { r: Reader::raw(next), start: columns, batch: 0 };
        let next = (0..w).map(|_| p.form()).collect::<Result<Vec<_>, _>>().map_err(|_| PackageError::Next)?;
        if !p.r.is_empty() || next.iter().flat_map(|f| &f.terms).any(|&(col, _)| (col as usize) < 1 + 2 * w) {
            return Err(PackageError::Next);
        }
        let own = columns - (1 + 2 * w);
        if spans.iter().try_fold(0usize, |n, &(_, len)| n.checked_add(len)) != Some(own) {
            return Err(PackageError::Spans);
        }
        let spans = spans.iter().flat_map(|&(span, len)| core::iter::repeat_n(span, len)).collect();
        let rows = ccs.matrices().iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
        #[cfg(feature = "prover")]
        let rows_sorted = ccs.matrices().iter().all(|cells| cells.is_sorted_by_key(|cell| cell.row));
        #[cfg(feature = "prover")]
        let boolean_rows = rows_sorted.then(|| BooleanRows::longest(&ccs)).flatten();
        Ok(LeanBlock {
            ccs: BlockMatrices::Local(Arc::new(ccs)), words, columns, rows, recipes: recipes.into(), next: next.into(), spans,
            #[cfg(feature = "prover")]
            rows_sorted,
            #[cfg(feature = "prover")]
            boolean_rows,
        })
    }

    #[cfg(feature = "prover")]
    pub(crate) fn share_placed_matrices(&mut self, setup: &crate::folding::LaneSetup, at: crate::circuit::fprime::assembly::Interface) {
        let BlockMatrices::Local(local) = &self.ccs else { return };
        let ranges = local.matrices().iter().zip(setup.private_matrices()).map(|(local, matrix)| {
            let start = matrix.partition_point(|c| (c.row as usize) < at.first_row);
            start..start + local.len()
        }).collect();
        self.ccs = BlockMatrices::Placed(Arc::new(PlacedBlock {
            setup: setup.clone(), at, ranges, log_rows: local.summary().log_rows(), log_cols: local.summary().log_cols(),
            local: std::sync::OnceLock::new(),
        }));
    }

    #[cfg(all(test, feature = "prover"))]
    pub(crate) fn uses_only_placed_rows(&self) -> bool {
        matches!(&self.ccs, BlockMatrices::Placed(placed) if placed.local.get().is_none())
    }

    /// The block's CCS on its local columns.
    /// If the block shares its rows with a prover setup, the first call reconstructs and caches the local matrices.
    pub fn ccs(&self) -> &Ccs {
        match &self.ccs {
            BlockMatrices::Local(local) => local,
            #[cfg(feature = "prover")]
            BlockMatrices::Placed(placed) => placed.local_ccs(),
        }
    }

    /// The width of the block's states.
    pub fn state_width(&self) -> usize {
        self.next.len()
    }

    /// The block's private words.
    pub fn words(&self) -> usize {
        self.words
    }

    /// The block's local columns, from the constant to its last own column.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The rows used: every row up to the last one with a cell.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Each own column's span, Lean's: attach the block alone on them, or a joined block on them
    /// and then its cells' ([`JoinedBlock::spans`](crate::JoinedBlock::spans)).
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// The block's local assignment from `z_i` and the private words: `1`, `z_i`, `z_{i+1}` from
    /// the forms, the words, then the columns the program gives, after every row of the CCS has
    /// been checked on it.
    pub fn assignment(&self, z: &[Fq], words: &[Fq]) -> Result<Vec<Fq>, PackageError> {
        let w = self.state_width();
        for (got, want) in [(z.len(), w), (words.len(), self.words)] {
            if got != want {
                return Err(PackageError::Inputs { want, got });
            }
        }
        let mut c = vec![Fq::ZERO; self.columns];
        c[0] = Fq::ONE;
        c[1..=w].copy_from_slice(z);
        c[1 + 2 * w..][..words.len()].copy_from_slice(words);
        self.fill(&mut c[..]);
        match failing_row(self.ccs(), &c) {
            Some(row) => Err(PackageError::Row { row }),
            None => Ok(c),
        }
    }

    /// Runs the batches after the words, then writes `z_{i+1}` from the forms.
    pub(super) fn fill<V: Value>(&self, c: &mut [V]) {
        let w = self.state_width();
        self.recipes.iter().fold(1 + 2 * w + self.words, |at, recipe| recipe.run(c, at));
        for (k, form) in self.next.iter().enumerate() {
            let v = form.eval(c);
            c[1 + w + k] = v;
        }
    }
}
