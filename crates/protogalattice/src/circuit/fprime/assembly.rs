//! # An application attached to the step circuit (DR-018, Phase 9; DR-027, "Dropping the refresh";
//! DR-030, unit H4; `Implementation/Circuits/Assembly/Block.lean`'s `assemble` and `blockColumn`, `Implementation/Circuits/Lane/Package.lean`'s
//! `assembleCells_laneFprimeCCS` and `v1_laneAssembleCells`, `Implementation/Circuits/Assembly/Assembly.lean`'s `assembleCells`)
//!
//! Lean emits v1's step circuit `F'`, which checks the fold, without an application, and a user
//! never runs Lean. An application is a block of rows on a state of the circuit's width, an
//! [`Application`]: a [`StepCircuit`] that `StepBuilder<Row>` built, a [`LeanBlock`] that Lean
//! emitted whole, such as DR-037's whole-run step and close blocks, or a [`JoinedBlock`], the step
//! block and then cells Rust built on its words. [`LaneAssembly::new`] attaches it to Lean's `F'`,
//! in Rust, as Lean's `assemble` defines: the circuit's cells, then each block cell `(r, c, v)` at
//! row
//! `first_row + r` and column `place(c)`, where local column 0 is the constant, columns `1..=2w`
//! (`z_i`, then `z_{i+1}`) are the circuit's input columns from `zi_column`, and the block's own
//! `k` columns come after the circuit's, from `first_column`. `place` is increasing, so each
//! matrix stays in row order, by column within a row. Lean defines this assembly on cells
//! (`assembleCells`, with the CCS's rows and its `M` columns apart) and proves that, for every
//! block of cells that meets the rules below and fits, it is the CCS of v1's IVC with that block
//! (`v1_laneAssembleCells`), and that this IVC is knowledge sound (`v1Lane_knowledgeSound`). So a
//! block Rust builds is covered without Lean ever seeing it. `vectors/lane_package/` holds Lean's
//! assembly of a reference block, which Rust's must equal cell for cell.
//!
//! **The circuit.** `F'` has `2^(6+ℓ₁)` rows, one a lane of the witness's `2^ℓ₁` ring elements,
//! and `2^ℓz` columns, each on a span of lanes. The layout is DR-033's span layout
//! (`spanLayoutC ℓz (2^ℓ₁) 64 41`, [`Layout::from_spans`]): each of `F'`'s columns but the constant
//! one a field value on 41 lanes, then the block's own columns by their [`Span`]s, the lanes
//! packed in column order 64 to a ring element. The assembled CCS has the least power of two of columns that holds
//! the block's after `F'`'s, at least the package's. Lean emits the package at `ℓz = 17`, and
//! `F'` alone at every larger `ℓz` is the package with its columns widened, the same rows, cells
//! and terms (`v1LaneAlone_eq_padCols`), so a block that needs more columns is attached inside
//! Lean's theorems. A package of another shape is refused ([`AssemblyError::Cube`]).
//!
//! **Where a block goes ([`Interface`]) is derived from the package.** The state width is the
//! circuit's own `w`, the width of its public states, since the state is one digest (DR-018,
//! decision 3); `z_i` follows `1`, the public states and the input slot's head (`laneInSlot`:
//! `h_in`, `x`, the key, `i` and `z0`), and `z_{i+1}` follows `z_i`; the block's rows
//! start after the CCS's last row with a cell; its own columns start after `1`, the public states
//! and the circuit's columns.
//!
//! **The block is checked at this boundary.** Lean's theorem that Rust's cells are its assembled
//! CCS assumes what `StepBuilder` keeps: in each matrix the cells are in row order, the columns
//! strictly increase within a row, every value is nonzero, every column is below `1 + 2w + k` and
//! every row below the block's used rows. The assembly rejects a block that breaks one, as it
//! rejects a block of another row kind (a `Pow7` block), of another state width, one whose rows or
//! own columns do not fit the CCS's after the circuit's, or spans that are not one an own column or
//! take more than the witness's elements (Lean's `V1LaneFits`).
//!
//! Public data only, so it builds without `prover`.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, Fq, LOG_SLOTS};

use crate::circuit::ccs::builder::StepCircuit;
use crate::circuit::ccs::{Ccs, Cell, MAX_LOG_SIZE};
#[cfg(feature = "prover")]
use crate::circuit::ccs::{CcsSummary, splits_into};
use crate::folding::{Layout, Span};
#[cfg(feature = "prover")]
use crate::folding::LaneSetup;
use crate::lifecycle::slot_head;
use crate::circuit::memory::{AppShape, MemoryGeometry, RunWords};
use crate::circuit::fprime::package::{LeanBlock, Package};
use crate::circuit::ccs::shape::Profile;

/// v1's digits a field value on the lane cube (`spanLayoutC ℓz (2^19) 64 41`): `(3^41 − 1)/2` is
/// above `q/2`, so 41 balanced ternary digits hold every element of v1's field
/// (`abs_centre_le_balReach41`).
const V1_DIGITS: usize = 41;

/// log₂ of v1's ring elements on the lane cube, `ℓ₁ = 19` (`v1LaneBase`, the key's `2^19` columns).
const V1_LOG_ELEMENTS: u32 = 19;

/// Why an application's block was not attached to the step circuit. Public data only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AssemblyError {
    /// The block's rows are not the circuit's kind, the row `a·b + s^7 = c`: other terms or
    /// another number of matrices, as a `Pow7` block has.
    RowKind,
    /// The block's state width is not the package's.
    StateWidth { expected: usize, found: usize },
    /// Cell `cell` of the block's matrix `matrix` breaks `rule`.
    Cell { matrix: usize, cell: usize, rule: CellRule },
    /// The circuit's rows and the block's used rows, `needed` in all, are more than the `size`
    /// rows of its CCS.
    Rows { needed: usize, size: usize },
    /// The circuit's columns and the block's own, `needed` in all, are more than the `size`
    /// columns of its CCS.
    Columns { needed: usize, size: usize },
    /// The circuit's input slot ends before `z_{i+1}`'s last column.
    Slot,
    /// The package is not `F'` on the lane cube: its CCS has `2^(6+ℓ₁)` rows, `ℓ₁ ≤ 19` (v1's `2^19`
    /// ring elements, `v1LaneBase`), and at most `2^ℓ₁` columns, as Lean emits it.
    Cube,
    /// [`LaneAssembly::new`] was given `found` spans for a block of `expected` own columns.
    Spans { expected: usize, found: usize },
    /// The circuit's columns and the block's spans take `needed` ring elements, more than the
    /// `size` of the lane cube's witness.
    Elements { needed: usize, size: usize },
    /// Cell `cell` of the joined block's matrix `matrix`, one of the cells joined to the memory
    /// block, reads a column outside a step's view ([`JoinedBlock::new`], Lean's
    /// `CellBlock.ReadsView`).
    View { matrix: usize, cell: usize },
    /// [`JoinedBlock::new`] was given a memory block of `found` words, not the `expected` of a
    /// whole-run step block of the geometry and the application's shape (`RunWords.chainCount`).
    Words { expected: usize, found: usize },
    /// [`JoinedBlock::new`] was given a circuit of `found` private inputs, fewer than a step's
    /// `expected` words.
    Inputs { expected: usize, found: usize },
    /// [`JoinedBlock::new`] was given a block of no step, where Lean's join takes `n ≥ 1`.
    Steps,
}

/// An invariant of a block's cells that `StepBuilder` keeps and the assembly relies on, each
/// matrix on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellRule {
    /// Its row is below the cell before it: the cells are not in row order.
    RowOrder,
    /// Its row is the cell before it's and its column is not above that cell's: within a row the
    /// columns strictly increase, one cell per column.
    ColumnOrder,
    /// Its value is 0.
    Zero,
    /// Its column is past the block's local columns, `1 + 2w + k` or more.
    Column,
    /// Its row is past the block's used rows.
    Row,
}

/// Where the circuit takes an application, in CCS columns and rows (the metadata's `interface`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interface {
    /// The application's state width, the circuit's `w`.
    pub(crate) state_width: usize,
    /// `z_i`'s first column. `z_{i+1}`'s follow, from `zi_column + state_width`.
    pub(crate) zi_column: usize,
    /// The block's first row.
    pub(crate) first_row: usize,
    /// The block's first own column.
    pub(crate) first_column: usize,
}

impl Interface {
    /// Where a block goes on `package`, whose input slot holds `head` columns before `z0`.
    fn of(package: &Package, head: usize) -> Interface {
        let w = package.state_width();
        let public = 1 + 2 * w;
        Interface { state_width: w, zi_column: public + head + w, first_row: package.rows(), first_column: public + package.columns() }
    }

    /// `z_{i+1}`'s first column.
    pub(crate) fn z_next_column(&self) -> usize {
        self.zi_column + self.state_width
    }

    /// Invert the placement of a cell known to belong to this block.
    #[cfg(feature = "prover")]
    pub(crate) fn local_column(&self, col: usize) -> usize {
        if col >= self.first_column {
            col - self.first_column + 1 + 2 * self.state_width
        } else if col == 0 {
            0
        } else {
            col - self.zi_column + 1
        }
    }

    /// Where the block's cell `c` goes, its row after the circuit's rows and its column by
    /// `blockColumn`.
    fn place(&self, c: &Cell) -> Cell {
        let (col, zw) = (c.col as usize, self.state_width);
        let col = match col {
            0 => 0,
            col if col <= 2 * zw => self.zi_column + col - 1,
            col => self.first_column + col - (1 + 2 * zw),
        };
        Cell { row: (self.first_row + c.row as usize) as u32, col: col as u32, val: c.val }
    }
}

/// An application's block: one `StepBuilder<Row>` built, one Lean emitted whole, or Lean's memory
/// block joined to cells built on its words. Each IVC step runs its `execute` on `z_i` and the
/// step's private inputs, which gives `z_{i+1}` and the block's own columns: a built block's from
/// its gates, and Lean's from its program, with `z_{i+1}` from its forms and its words as the
/// private inputs, and a joined block's from both.
#[derive(Clone, Debug)]
pub enum Application {
    /// A block that `StepBuilder<Row>` built.
    Built(StepCircuit),
    /// A block Lean emitted whole.
    Lean(LeanBlock),
    /// Lean's memory block, then cells built on its words.
    Joined(JoinedBlock),
}

impl From<StepCircuit> for Application {
    fn from(block: StepCircuit) -> Application {
        Application::Built(block)
    }
}

impl From<LeanBlock> for Application {
    fn from(block: LeanBlock) -> Application {
        Application::Lean(block)
    }
}

impl From<JoinedBlock> for Application {
    fn from(block: JoinedBlock) -> Application {
        Application::Joined(block)
    }
}

impl Application {
    /// The block's CCS on its local columns.
    pub fn ccs(&self) -> &Ccs {
        match self {
            Application::Built(b) => b.ccs(),
            Application::Lean(b) => b.ccs(),
            Application::Joined(b) => b.ccs(),
        }
    }

    /// The rows used.
    pub(crate) fn rows(&self) -> usize {
        match self {
            Application::Built(b) => b.rows(),
            Application::Lean(b) => b.rows(),
            Application::Joined(b) => b.rows(),
        }
    }

    /// The local columns used, from the constant to the last own column.
    pub(crate) fn columns(&self) -> usize {
        match self {
            Application::Built(b) => b.columns(),
            Application::Lean(b) => b.columns(),
            Application::Joined(b) => b.columns(),
        }
    }

    /// Every own column on a [`Span::Field`]: v1's reference layout (Lean's `Block.fields`), which
    /// every block fits (`Block.fitsSpans_fields`).
    pub fn fields(&self) -> Vec<Span> {
        vec![Span::Field; self.columns() - (1 + 2 * self.ccs().summary().state_width() as usize)]
    }

    /// The block's local assignment for the public `input_state` and the secret `private_inputs`,
    /// every row of the block checked: `1`, both states, then the block's own columns.
    #[cfg(feature = "prover")]
    pub fn execute(&self, input_state: &[Fq], private_inputs: &[crate::support::backend::Secret<Fq>]) -> Result<crate::support::backend::Assignment, crate::circuit::ccs::builder::ExecuteError> {
        match self {
            Application::Built(b) => b.execute(input_state, private_inputs),
            Application::Lean(b) => b.execute(input_state, private_inputs),
            Application::Joined(b) => b.execute(input_state, private_inputs),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum JoinedWords {
    Whole(RunWords),
    Segment(MemoryGeometry),
}

impl JoinedWords {
    fn count(&self, app: AppShape) -> usize {
        match self {
            Self::Whole(words) => words.count(app),
            Self::Segment(geometry) => geometry.step_words(app),
        }
    }

    fn chain_count(&self, app: AppShape, n: usize) -> usize {
        match self {
            Self::Whole(words) => words.chain_count(app, n),
            Self::Segment(geometry) => geometry.block_words(app, n),
        }
    }

    fn chained(&self, app: AppShape, n: usize, step: usize, word: usize) -> usize {
        match self {
            Self::Whole(words) => words.chained(app, n, step, word),
            Self::Segment(geometry) => geometry.block_word(app, n, step, word),
        }
    }

    fn view(&self) -> (core::ops::Range<usize>, usize) {
        match self {
            Self::Whole(words) => (words.op(0)..words.ts_bits(), words.memory_count()),
            Self::Segment(geometry) => (geometry.op(0)..geometry.op(geometry.b_ops), geometry.memory_count()),
        }
    }
}

/// DR-037's whole-run step block of `n ≥ 1` steps, then `n` copies of cells that read a step's
/// view (Lean's `RunBlock.joined`, `RunBlock.joinCells`,
/// `Implementation/Nebula/Circuit/WholeRun/Joined.lean`): the step block's own columns, then each
/// copy's, and its rows, then each copy's. Lean emits the step block whole ([`LeanBlock`]); the
/// cells are an application's that Rust built, such as a Starstream run's, and Lean never sees
/// them.
///
/// The cells come from a `StepBuilder<Row>` circuit of state width 0 whose first private inputs
/// are one step's words in the whole-run order ([`RunWords`]). Copy `k`'s cell `(r, c, v)` goes to
/// row `rows + k·r_c + r` of the joined block, after the step block's used rows and the copies
/// before it (`r_c` the circuit's rows), and to the joined block's column `0` for `c = 0`,
/// `9 + chained(n, k, c − 1)` for `c ≤ words` (step `k`'s word `c − 1` in the block,
/// [`RunWords::chained`]), and `columns + k·o + (c − 1 − words)` after that, the circuit's `o` own
/// columns after the step block's `columns` local columns and the copies before it. Each cell must
/// read column 0, a view word (every operation slot's words, from `RunWords.op p 0 0` to
/// `RunWords.tsBits p 0`, and the application's words, from `RunWords.memoryCount`), or the
/// cells' own columns.
///
/// Lean's `RunBlock.cellPlace` takes cells on a Nebula step's words (`Words`) and pulls each view
/// word to the whole-run word that holds it (`RunWords.pull`, `RunBlock.pull_viewVar`). Rust's
/// cells are on the whole-run words, so they are Lean's cells with each view column renamed by
/// `pull` and the joined CCS is the same. On such cells and spans on which the block fits,
/// `CloseBlock.v1Lane_sound` gives knowledge soundness of v1's IVC with the joined model and `n`
/// steps an IVC step, with the close block as its own one-step run.
///
/// Its private inputs are the step block's words, then each copy's private inputs past a step's
/// words, step 0's first, and `z_{i+1}` is the step block's (its forms, `joined_next`).
#[derive(Clone, Debug)]
pub struct JoinedBlock {
    memory: LeanBlock,
    cells: Arc<StepCircuit>,
    words: JoinedWords,
    n: usize,
    app: AppShape,
    /// The joined block's CCS on its local columns: in each matrix the memory block's cells, then
    /// each copy's placed.
    #[cfg(feature = "std")]
    ccs: Arc<std::sync::OnceLock<Ccs>>,
    #[cfg(not(feature = "std"))]
    ccs: Arc<Ccs>,
}

impl JoinedBlock {
    /// Join `n` copies of `cells`, a circuit of state width 0 on one step's words of an application
    /// of shape `app`, to `memory`, Lean's whole-run step block of `n` steps of `geometry`. It is
    /// refused when `n` is 0 ([`AssemblyError::Steps`]), the memory block's words are not that
    /// block's ([`AssemblyError::Words`]), the circuit's rows are not the memory
    /// block's kind ([`AssemblyError::RowKind`]), its state width is not 0
    /// ([`AssemblyError::StateWidth`]), it has fewer private inputs than a step's words
    /// ([`AssemblyError::Inputs`]), a cell breaks a rule of the assembly's ([`AssemblyError::Cell`],
    /// at its index in the joined matrix), a cell reads a word outside the view
    /// ([`AssemblyError::View`]), or the joined block has more than `2^MAX_LOG_SIZE` rows or
    /// columns.
    pub fn new(memory: LeanBlock, geometry: &MemoryGeometry, n: usize, app: AppShape, cells: StepCircuit) -> Result<JoinedBlock, AssemblyError> {
        Self::join(memory, JoinedWords::Whole(RunWords::new(*geometry)), n, app, cells)
    }

    /// Join an application to a DR-029 segmented memory package using its 42-word carry.
    /// The caller supplies the trusted segmented geometry. The same shape and view
    /// checks as [`Self::new`] apply using the segmented word layout.
    pub fn segmented(memory: LeanBlock, geometry: &MemoryGeometry, n: usize, app: AppShape, cells: StepCircuit) -> Result<JoinedBlock, AssemblyError> {
        Self::join(memory, JoinedWords::Segment(*geometry), n, app, cells)
    }

    fn join(memory: LeanBlock, layout: JoinedWords, n: usize, app: AppShape, cells: StepCircuit) -> Result<JoinedBlock, AssemblyError> {
        if n == 0 {
            return Err(AssemblyError::Steps);
        }
        let (m, c) = (memory.ccs().summary(), cells.ccs().summary());
        let (block, words) = (layout.chain_count(app, n), layout.count(app));
        if memory.words() != block {
            return Err(AssemblyError::Words { expected: block, found: memory.words() });
        }
        if c.s() != m.s() || c.terms() != m.terms() {
            return Err(AssemblyError::RowKind);
        }
        if c.state_width() != 0 {
            return Err(AssemblyError::StateWidth { expected: 0, found: c.state_width() as usize });
        }
        if cells.inputs() < words {
            return Err(AssemblyError::Inputs { expected: words, found: cells.inputs() });
        }
        let ccs = Self::build_ccs(&memory, &layout, n, app, &cells)?;
        #[cfg(feature = "std")]
        let ccs = std::sync::OnceLock::from(ccs);
        Ok(JoinedBlock { memory, cells: Arc::new(cells), words: layout, n, app, ccs: Arc::new(ccs) })
    }

    fn build_ccs(memory: &LeanBlock, layout: &JoinedWords, n: usize, app: AppShape, cells: &StepCircuit) -> Result<Ccs, AssemblyError> {
        let m = memory.ccs().summary();
        let words = layout.count(app);
        let first = 1 + 2 * memory.state_width();
        let own = cells.columns().saturating_sub(1 + words);
        let (slots, start) = layout.view();
        let view = start..words;
        let place = |k: usize, col: usize| match col {
            0 => Some(0),
            col if col <= words => (slots.contains(&(col - 1)) || view.contains(&(col - 1))).then(|| first + layout.chained(app, n, k, col - 1)),
            col => Some(memory.columns() + k * own + col - 1 - words),
        };
        let (rows, columns) = (memory.rows() + n * cells.rows(), memory.columns() + n * own);
        let size = 1usize << MAX_LOG_SIZE;
        if rows > size {
            return Err(AssemblyError::Rows { needed: rows, size });
        }
        if columns > size {
            return Err(AssemblyError::Columns { needed: columns, size });
        }
        let mut matrices = Vec::with_capacity(m.s() as usize);
        for (matrix, (mine, theirs)) in memory.ccs().matrices().iter().zip(cells.ccs().matrices()).enumerate() {
            if let Some((cell, rule)) = broken_rule(theirs, cells.rows(), cells.columns()) {
                return Err(AssemblyError::Cell { matrix, cell: mine.len() + cell, rule });
            }
            let mut joined = Vec::with_capacity(mine.len() + n * theirs.len());
            joined.extend_from_slice(mine);
            for k in 0..n {
                for (i, t) in theirs.iter().enumerate() {
                    let col = place(k, t.col as usize).ok_or(AssemblyError::View { matrix, cell: mine.len() + k * theirs.len() + i })?;
                    joined.push(Cell { row: (memory.rows() + k * cells.rows() + t.row as usize) as u32, col: col as u32, val: t.val });
                }
            }
            matrices.push(joined);
        }
        let size = rows.max(columns).next_power_of_two().max(2);
        Ok(Ccs::new(size, size, matrices, m.terms().to_vec(), memory.state_width()).expect("the cells lie inside the joined block's rows and columns, as checked"))
    }

    /// The memory block.
    pub fn memory(&self) -> &LeanBlock {
        &self.memory
    }

    /// The circuit whose copies follow the memory block's cells.
    pub fn cells(&self) -> &StepCircuit {
        &self.cells
    }

    /// The joined block's CCS on its local columns: in each matrix the memory block's cells, then
    /// each copy's, each on the joined block's row and column (`RunBlock.joinCells`).
    pub fn ccs(&self) -> &Ccs {
        #[cfg(feature = "std")]
        return self.ccs.get_or_init(|| {
            Self::build_ccs(&self.memory, &self.words, self.n, self.app, &self.cells)
                .expect("the joined relation was validated at construction")
        });
        #[cfg(not(feature = "std"))]
        &self.ccs
    }

    /// The joined block's spans: the memory block's, Lean's, then `cells` for each copy, one for
    /// each of the circuit's own columns, in order (`RunBlock.spans p app n ++ appSpans`,
    /// `RunBlock.v1LaneFits_joined`).
    pub fn spans(&self, cells: &[Span]) -> Vec<Span> {
        let mut spans = self.memory.spans().to_vec();
        for _ in 0..self.n {
            spans.extend_from_slice(cells);
        }
        spans
    }

    /// A copy's own columns: the circuit's past a step's words.
    fn own(&self) -> usize {
        self.cells.columns().saturating_sub(1 + self.words.count(self.app))
    }

    /// The rows used: the memory block's, then the copies'.
    pub(crate) fn rows(&self) -> usize {
        self.memory.rows() + self.n * self.cells.rows()
    }

    /// The local columns used: the memory block's, then the copies' own.
    pub(crate) fn columns(&self) -> usize {
        self.memory.columns() + self.n * self.own()
    }

    /// The joined block's local assignment: the memory block's for `z_i` and its words, the first
    /// private inputs, then each copy's own columns, copy `k` run on step `k`'s words and its private
    /// inputs past them, the next ones in order. All run in full and every row of each is checked,
    /// so it fails rather than return an assignment that misses a row of the joined block, and that
    /// one bit is all it reveals.
    #[cfg(feature = "prover")]
    pub(crate) fn execute(
        &self,
        input_state: &[Fq],
        private_inputs: &[crate::support::backend::Secret<Fq>],
    ) -> Result<crate::support::backend::Assignment, crate::circuit::ccs::builder::ExecuteError> {
        use crate::support::backend::SecretVec;
        use crate::circuit::ccs::builder::ExecuteError;
        let (layout, app, n) = (&self.words, self.app, self.n);
        let (block, words) = (self.memory.words(), layout.count(app));
        let extra = self.cells.inputs() - words;
        let expected = block + n * extra;
        if private_inputs.len() != expected {
            return Err(ExecuteError::PrivateInputsLength { expected, found: private_inputs.len() });
        }
        let columns = self.cells.columns();
        let copy_width = columns - (1 + words);
        let memory_columns = self.memory.columns();
        let mut joined = SecretVec::zeros(memory_columns + n * copy_width);
        let (memory_dst, copies_dst) = joined.split_at_mut(memory_columns);
        let mut check_memory = || self.memory.execute_into(input_state, &private_inputs[..block], memory_dst);
        let check_copies = || (0..n)
            .map(|k| {
                if n == 1 {
                    return self.cells.execute_joined_copy(private_inputs);
                }
                let mut inputs = SecretVec::zeros(words + extra);
                for (w, x) in inputs[..words].iter_mut().enumerate() {
                    *x = private_inputs[layout.chained(app, n, k, w)];
                }
                inputs[words..].copy_from_slice(&private_inputs[block + k * extra..][..extra]);
                self.cells.execute_joined_copy(&inputs)
            })
            .collect::<Vec<_>>();
        let (memory, copies) = if self.memory.rows().min(self.cells.rows()) >= 4096 && crate::support::par::threads() > 1 {
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| crate::support::backend::with_dit(check_memory));
                let copies = check_copies();
                (worker.join().expect("memory row worker panicked"), copies)
            })
        } else {
            (check_memory(), check_copies())
        };
        let failed = copies.iter().find_map(|c| c.as_ref().err().copied());
        match (memory, failed) {
            (Ok(()), None) => {}
            (Err(ExecuteError::Unsatisfied), Some(e)) | (Err(e), _) | (Ok(()), Some(e)) => return Err(e),
        }
        for (k, copy) in copies.into_iter().flatten().enumerate() {
            copies_dst[k * copy_width..][..copy_width].copy_from_slice(&copy[1 + words..columns]);
        }
        Ok(joined)
    }
}

/// The checks of the block alone against the circuit's `package`: the circuit's row kind and state
/// width, and every cell's rules.
fn check_block(package: &Package, block: &Application) -> Result<(), AssemblyError> {
    let (l, b) = (package.ccs().summary(), block.ccs().summary());
    if b.s() != l.s() || b.terms() != l.terms() {
        return Err(AssemblyError::RowKind);
    }
    let w = package.state_width();
    if b.state_width() as usize != w {
        return Err(AssemblyError::StateWidth { expected: w, found: b.state_width() as usize });
    }
    for (matrix, cells) in block.ccs().matrices().iter().enumerate() {
        if let Some((cell, rule)) = broken_rule(cells, block.rows(), block.columns()) {
            return Err(AssemblyError::Cell { matrix, cell, rule });
        }
    }
    Ok(())
}

/// What an assembly holds besides its layout: the package, which fills the circuit's columns, the
/// block, whose `execute` fills its own, where the block goes, and log₂ of the assembled CCS's
/// columns.
#[derive(Clone, Debug)]
struct Attached {
    package: Package,
    at: Interface,
    block: Application,
    log_cols: u32,
}

impl Attached {
    /// The checks of the module documentation but the circuit's kind: the block alone, then that
    /// the slot holds `z_{i+1}`, and that the block's rows and own columns fit the CCS's after the
    /// circuit's. The assembled CCS has the least power of two of columns that holds the block's
    /// own after the circuit's, at least the package's and at most `2^MAX_LOG_SIZE`.
    fn new(package: Package, block: Application) -> Result<Attached, AssemblyError> {
        check_block(&package, &block)?;
        let w = package.state_width();
        let at = Interface::of(&package, slot_head(w));
        if at.z_next_column() + w > 1 + 2 * w + package.inputs() {
            return Err(AssemblyError::Slot);
        }
        let s = package.ccs().summary();
        let rows = 1 << s.log_rows();
        let needed = at.first_row + block.rows();
        if needed > rows {
            return Err(AssemblyError::Rows { needed, size: rows });
        }
        let needed = at.first_column + block.columns() - (1 + 2 * w);
        let log_cols = s.log_cols().max(needed.next_power_of_two().trailing_zeros());
        let cols = 1usize << log_cols.min(MAX_LOG_SIZE);
        if needed > cols || log_cols > MAX_LOG_SIZE {
            return Err(AssemblyError::Columns { needed, size: cols });
        }
        Ok(Attached { package, at, block, log_cols })
    }

    /// How many columns an assignment fills: `1`, the public states and the circuit's columns,
    /// then the block's own. Every column after them is zero in every assignment.
    fn columns(&self) -> usize {
        self.at.first_column + self.block.columns() - (1 + 2 * self.at.state_width)
    }

    /// The assembled CCS (Lean's `assembleCells`): the circuit's rows, columns, terms and state
    /// width, and in each matrix the circuit's cells, then the block's placed. Built on each call.
    ///
    /// Its assignment is the columns an assembly fills, not the CCS's columns. The columns after
    /// them are the padding's zeros, which the prover's kernels pass over. The CCS's words, and so
    /// `pgl/pp`, do not hold that length.
    fn to_ccs(&self) -> Ccs {
        let s = self.package.ccs().summary();
        let ccs = Ccs::unpadded(1 << s.log_rows(), 1 << self.log_cols, self.matrices().map(Iterator::collect).collect(), s.terms().to_vec(), self.at.state_width).expect("the block fits after the circuit, as `new` checked");
        ccs.with_assignment_len(self.columns())
    }

    /// Are `summary`, `private` and `assignment_len`, what a setup keeps, the assembled CCS's
    /// ([`Ccs::into_parts`])? It reads the cells as they come, so the run holds no third copy of
    /// the CCS.
    #[cfg(feature = "prover")]
    fn is_split_into(&self, summary: &CcsSummary, private: &[Vec<Cell>], assignment_len: usize) -> bool {
        let (s, w) = (self.package.ccs().summary(), self.at.state_width);
        let ours = (s.log_rows(), self.log_cols, s.s());
        ((summary.log_rows(), summary.log_cols(), summary.s()), summary.terms(), summary.state_width() as usize, assignment_len) == (ours, s.terms(), w, self.columns())
            && self.matrices().zip(summary.public_cells().iter().zip(private)).all(|(cells, (public, private))| splits_into(cells, w, public, private))
    }

    /// Each matrix of the assembled CCS: the circuit's cells, then the block's placed.
    fn matrices(&self) -> impl ExactSizeIterator<Item = impl Iterator<Item = Cell>> + '_ {
        let at = self.at;
        self.package.ccs().matrices().iter().zip(self.block.ccs().matrices()).map(move |(f, b)| f.iter().copied().chain(b.iter().map(move |c| at.place(c))))
    }
}

/// An application's block attached to Lean's `F'` on the lane cube (DR-030), with DR-030's span
/// layout of the assembled CCS's columns ([`LaneAssembly::new`]). The assembled CCS
/// ([`LaneAssembly::to_ccs`]) on that layout is what each step of the IVC proves and what its key
/// reads ([`LaneIvcKey::new`](crate::LaneIvcKey::new)), and the layout's spans enter `pgl/pp`.
///
/// It is an application's only public CCS. The prover's setup is on it and its layout under the
/// package's profile, and `LaneIvc::start` refuses a setup of any other CCS, layout or profile.
/// The verifier's key takes the assembly itself, one the verifier builds from Lean's package and
/// its own copy of the application and its spans.
#[derive(Clone, Debug)]
pub struct LaneAssembly {
    #[cfg(feature = "prover")]
    pub(crate) initial_program: Arc<std::sync::OnceLock<crate::circuit::fprime::package::InitialProgram>>,
    attached: Attached,
    layout: Arc<Layout>,
}

impl LaneAssembly {
    /// Share the executable circuit and layout with a prover that also holds its setup.
    /// A joined block can reconstruct its local CCS on demand from its immutable component
    /// circuits. Executing steps needs only those components; the setup holds the assembled CCS.
    #[cfg(feature = "prover")]
    pub fn clone_for_execution(&self) -> Self {
        let mut assembly = self.clone();
        if let Application::Joined(joined) = &mut assembly.attached.block {
            joined.ccs = Arc::default();
        }
        assembly
    }

    /// Reuse this assembly's memory rows from its prover setup when executing a joined block.
    /// An independently constructed layout cannot identify the placement of those rows.
    #[cfg(feature = "prover")]
    pub fn share_execution_rows(&mut self, setup: &LaneSetup) {
        if core::ptr::eq(self.layout(), setup.layout())
            && let Application::Joined(joined) = &mut self.attached.block
        {
            joined.memory.share_placed_matrices(setup, self.attached.at);
        }
    }

    /// Attach `block`, an application on the package's state width, to Lean's `F'` on the lane
    /// cube, `package`, its own column `j` on `spans[j]`, after checking them as the module
    /// documentation lists: the package must be `F'` on the lane cube, the slot must hold
    /// `z_{i+1}`, the block's rows and own columns must fit after the circuit's, there must be one
    /// span an own column, and `F'`'s columns with the spans must take at most the witness's
    /// `2^ℓ₁` elements (`V1LaneFits`). The layout is Lean's `spanLayoutC` from the block's first
    /// column (`v1LaneBase`): `F'`'s columns on 41 lanes each, then each own column on the next
    /// lanes, 41 for a [`Span::Field`] and one for a [`Span::Lane`], 64 lanes to an element. v1's
    /// reference layout is every own column on [`Span::Field`].
    /// The assembled CCS has the least power of two of columns, `2^ℓz`, that holds the block's
    /// after `F'`'s, at least the package's. Lean's theorems hold for `F'` at every `ℓz`, above 21
    /// too (`v1_laneAssembleCells`, `v1Lane_knowledgeSound`, `v1Lane_complete`), and Lean emits the
    /// package at `ℓz = 17`, whose cells a wider CCS's `F'` has (`v1LaneAlone_eq_padCols`).
    pub fn new(package: Package, block: impl Into<Application>, spans: &[Span]) -> Result<LaneAssembly, AssemblyError> {
        let m = lane_elements(&package)?;
        let attached = Attached::new(package, block.into())?;
        Self::pack(attached, m, spans)
    }

    /// Assemble one batch at the smallest column exponent that fits every block.
    /// Each block must satisfy [`Self::new`]. Additional columns have no cells or lanes
    /// (`v1LaneAlone_eq_padCols`). Both parties must register the same batch before setup.
    pub fn batch(package: Package, blocks: Vec<(Application, Vec<Span>)>) -> Result<Vec<Self>, AssemblyError> {
        let m = lane_elements(&package)?;
        let mut batch = Vec::with_capacity(blocks.len());
        let mut width = 0;
        for (block, spans) in blocks {
            let attached = Attached::new(package.clone(), block)?;
            width = width.max(attached.log_cols);
            batch.push((attached, spans));
        }
        batch.into_iter().map(|(mut attached, spans)| {
            attached.log_cols = width;
            Self::pack(attached, m, &spans)
        }).collect()
    }

    fn pack(attached: Attached, m: usize, spans: &[Span]) -> Result<Self, AssemblyError> {
        let (head, own) = (attached.at.first_column, attached.block.columns() - (1 + 2 * attached.at.state_width));
        if spans.len() != own {
            return Err(AssemblyError::Spans { expected: own, found: spans.len() });
        }
        let lanes = spans.iter().filter(|&&s| s == Span::Lane).count();
        let needed = (V1_DIGITS * (head - 1 + own - lanes) + lanes).div_ceil(D);
        if needed > m {
            return Err(AssemblyError::Elements { needed, size: m });
        }
        let layout = Layout::from_spans(1 << attached.log_cols, m, V1_DIGITS, head, spans).expect("the spans fit the elements and the columns, as checked, and the CCS has at most 2^30 rows");
        Ok(LaneAssembly {
            attached,
            layout: Arc::new(layout),
            #[cfg(feature = "prover")]
            initial_program: Default::default(),
        })
    }

    /// Lean's `F'` on the lane cube, the circuit alone.
    pub fn package(&self) -> &Package {
        &self.attached.package
    }

    /// The profile Lean emitted the circuit for ([`Package::profile`]).
    pub fn profile(&self) -> Profile {
        self.attached.package.profile()
    }

    /// The application's block.
    pub fn block(&self) -> &Application {
        &self.attached.block
    }

    /// The application's state width.
    pub fn state_width(&self) -> usize {
        self.attached.at.state_width
    }

    /// The layout of the assembled CCS's columns on the lane cube's `2^ℓ₁` ring elements, DR-030's
    /// span layout (`spanLayoutC ℓz (2^ℓ₁) 64 41`).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    #[cfg(test)]
    pub(crate) fn interface(&self) -> &Interface {
        &self.attached.at
    }

    /// The assembled CCS (Lean's `laneFprimeCCS`, through `assembleCells` with `M = 2^ℓz`): the
    /// circuit's `2^(6+ℓ₁)` rows and `2^ℓz` columns, the package's or more, its terms and state
    /// width, and in each matrix the circuit's cells, then the block's
    /// placed. Built on each call. Its assignment is the columns an assembly fills, which the
    /// prover's kernels read.
    pub fn to_ccs(&self) -> Ccs {
        self.attached.to_ccs()
    }

    /// The assembled CCS, its layout and its profile, for a setup on them.
    pub(crate) fn into_parts(self) -> (Ccs, Arc<Layout>, Profile) {
        (self.attached.to_ccs(), self.layout, self.attached.package.profile())
    }

    /// Is `setup` the setup of the assembled CCS on this layout?
    #[cfg(feature = "prover")]
    pub(crate) fn is_set_up_by(&self, setup: &LaneSetup) -> bool {
        // Only an assembly-derived setup shares this layout allocation with its source.
        core::ptr::eq(self.layout(), setup.layout())
            || (setup.layout() == self.layout() && self.attached.is_split_into(setup.verifier_key().summary(), setup.private_matrices(), setup.assignment_len()))
    }
}

/// The package's `2^ℓ₁` ring elements, when it is `F'` on the lane cube: its `2^(6+ℓ₁)` rows are
/// at least 64 times its columns, and `ℓ₁` is at most v1's 19. A larger cube is no package Lean
/// emits.
fn lane_elements(package: &Package) -> Result<usize, AssemblyError> {
    let s = package.ccs().summary();
    if s.log_rows() < s.log_cols() + LOG_SLOTS as u32 || s.log_rows() > V1_LOG_ELEMENTS + LOG_SLOTS as u32 {
        return Err(AssemblyError::Cube);
    }
    Ok((1usize << s.log_rows()) / D)
}

/// The first cell of a block's matrix that breaks a rule, with the rule, for a block of `rows`
/// used rows and `columns` local columns.
fn broken_rule(cells: &[Cell], rows: usize, columns: usize) -> Option<(usize, CellRule)> {
    let mut last: Option<&Cell> = None;
    for (i, c) in cells.iter().enumerate() {
        let rule = match last {
            Some(l) if c.row < l.row => Some(CellRule::RowOrder),
            Some(l) if c.row == l.row && c.col <= l.col => Some(CellRule::ColumnOrder),
            _ if c.val == Fq::ZERO => Some(CellRule::Zero),
            _ if c.col as usize >= columns => Some(CellRule::Column),
            _ if c.row as usize >= rows => Some(CellRule::Row),
            _ => None,
        };
        if let Some(rule) = rule {
            return Some((i, rule));
        }
        last = Some(c);
    }
    None
}
