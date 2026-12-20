//! # The application and its claims (DR-010, DR-014, DR-015; `Implementation/CCS/Computation/Field.lean`, `Implementation/CCS/Computation/Prover.lean`,
//! `Implementation/Folding/Merged/Computation/Prover.lean`'s `claimLC`)
//!
//! `Ccs` is the application: sparse matrices over F_q, kept as cell lists in the caller's order
//! (the pp digest hashes the cells in list order, `ccsWords`), terms `(c_j, S_j)` and DR-014's
//! state width `w`. Column 0 is the constant 1, columns `1..=w` the input state and `w+1..=2w` the
//! output state (`isPub`). `Ccs::new` pads the smaller of rows and columns to the larger with zero
//! rows or columns, as the builder's and the vectors' applications have them (golden's 256 rows
//! and columns, whose `ccsWords` the pp digest hashes), and `Ccs::unpadded` keeps them apart, as
//! `F'` on the lane cube has them. The verifier reads only the [`CcsSummary`] (the sizes, terms,
//! degree, `w` and the cells in the public columns, which give `P_l`), which a light client can
//! build without the other cells. The claims, the accumulator's rows and the final check read the
//! matrices without the public cells (`privCCS`), which `Ccs::into_parts` hands to the setup, by
//! column ([`Columns`]) and, for the prover, by row (`Rows`). Everything here reads public data.

pub(crate) mod builder;
pub(crate) mod shape;

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{E, Fq, Ring, codec};

use crate::support::sumcheck::eq_at;
use crate::support::wire::{FormatError, Reader, Writer};

/// The largest log₂ of the rows and of the columns accepted. `m = 2^ℓ₁` ring elements must index with `u32` on wasm32.
pub const MAX_LOG_SIZE: u32 = 30;

/// One nonzero entry of a matrix. Repeated cells add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub row: u32,
    pub col: u32,
    pub val: Fq,
}

/// One term `c_j ∏_{l ∈ S_j} (M_l z)`. A matrix may repeat in `mats`; golden's
/// `(−1, [0, 0, 0, 0, 0, 0, 0])` reads matrix 0 seven times.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term {
    pub coeff: Fq,
    pub mats: Vec<u32>,
}

/// Why a constraint system is not a valid v1 application.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CcsError {
    RowsNotPowerOfTwo(usize),
    ColsNotPowerOfTwo(usize),
    /// log₂ of the rows (`ell_n`) or of the columns (`ell_z`) is 0 or above `MAX_LOG_SIZE`.
    Size { ell_n: u32, ell_z: u32 },
    NoMatrices,
    TooManyMatrices(usize),
    DegreeOverflow(usize),
    NoTerms,
    EmptyTerm { term: usize },
    MatrixIndex { term: usize, mat: u32 },
    /// A cell outside the matrix, or, in a summary's public cells, one outside columns `1..=2w`.
    CellOutOfRange { matrix: usize, cell: usize },
    /// `from_r1cs`: the three matrices need the same sizes as the declared rows and columns.
    R1csSize { rows: usize, cols: usize },
    /// DR-014 asks `2w < cols`, so that every state coordinate has a column (Lean's decider key
    /// carries it as `DeciderKey.two_w_lt`).
    StateWidth { w: usize, cols: usize },
}

/// R1CS's terms, `(1, [0, 1])` and `(−1, [2])`: `(A z) ∘ (B z) − C z`, of degree 2.
pub(crate) fn r1cs_terms() -> Vec<Term> {
    vec![Term { coeff: Fq::ONE, mats: vec![0, 1] }, Term { coeff: -Fq::ONE, mats: vec![2] }]
}

/// The row `a·b + s^7 = c` over four linear forms (DR-032; Lean's `Row`), SuperNeo's gate
/// `a·b − c + s^7 = 0` (its `GatePolynomial.termData` and `bounded_depth/relation.rs` at `2e4818e`), the
/// row of `F'` and of every IVC application (`builder::Row`). The matrices, the terms and the
/// degree are stated here and nowhere else.
pub(crate) mod row {
    use alloc::vec;
    use alloc::vec::Vec;

    use pgl_arith::Fq;
    use pgl_hash::poseidon2::ALPHA;

    use super::Term;

    /// The matrix of each form, in the CCS's order `[A, B, C, S]`.
    pub(crate) const A: u32 = 0;
    pub(crate) const B: u32 = 1;
    pub(crate) const C: u32 = 2;
    pub(crate) const S: u32 = 3;
    /// How many matrices the row has.
    #[cfg(test)]
    pub(crate) const MATRICES: usize = S as usize + 1;

    /// `(1, [A, B])`, `(−1, [C])` and `(1, [S; 7])`, which read `(A z) ∘ (B z) − C z + (S z)^7`.
    /// The power is Poseidon2's `ALPHA`, so the degree is 7.
    pub(crate) fn terms() -> Vec<Term> {
        vec![Term { coeff: Fq::ONE, mats: vec![A, B] }, Term { coeff: -Fq::ONE, mats: vec![C] }, Term { coeff: Fq::ONE, mats: vec![S; ALPHA as usize] }]
    }
}

/// Column `col` is public for state width `w`: `1 ≤ col ≤ 2w` (`isPub`).
fn is_public(col: u32, w: usize) -> bool {
    col != 0 && col as usize <= w.saturating_mul(2)
}

/// What the verifier reads of an application: its size, terms, degree, the state width and each
/// matrix's cells in the public columns. [`CcsSummary::new`] pads it to a square, and
/// [`CcsSummary::unpadded`] keeps its rows and columns apart, as the step on the lane cube reads
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcsSummary {
    log_rows: u32,
    log_cols: u32,
    s: u32,
    degree: u32,
    terms: Vec<Term>,
    state_width: u32,
    public_cells: Vec<Vec<Cell>>,
}

impl CcsSummary {
    /// A light client's summary: `rows` and `cols` powers of two with logs in
    /// `1..=MAX_LOG_SIZE`; `public_cells`, one list per matrix (`s ≥ 1` of them), holding the
    /// matrix's cells in the public columns in its order; every term nonempty with indices below
    /// `s`; and the state width `w` with `2w < cols`. Every public cell lies below `rows` and in
    /// columns `1..=2w`, so at `w = 0` every list is empty. The degree is `max |S_j|`
    /// (`FqCCS.degree`). The summary is square at `max(rows, cols)`, as `Ccs::new` pads, and
    /// `Ccs::new` runs this same check, once.
    pub fn new(rows: usize, cols: usize, public_cells: Vec<Vec<Cell>>, terms: Vec<Term>, state_width: usize) -> Result<CcsSummary, CcsError> {
        CcsSummary::unpadded(rows, cols, public_cells, terms, state_width).map(CcsSummary::square)
    }

    /// `FqCCS.padRows`: the same summary on `rows` rows, a power of two no fewer than its own, the
    /// rows added being `0 = 0`. DR-030's lane cube pads an application's rows to its lanes.
    pub(crate) fn pad_rows(self, rows: usize) -> Result<CcsSummary, CcsError> {
        if !rows.is_power_of_two() {
            return Err(CcsError::RowsNotPowerOfTwo(rows));
        }
        let (ell_n, ell_z) = (rows.trailing_zeros(), self.log_cols);
        if ell_n > MAX_LOG_SIZE || ell_n < self.log_rows {
            return Err(CcsError::Size { ell_n, ell_z });
        }
        Ok(CcsSummary { log_rows: ell_n, ..self })
    }

    /// The summary padded to a square of `max(rows, cols)`.
    fn square(self) -> CcsSummary {
        let size = self.log_rows.max(self.log_cols);
        CcsSummary { log_rows: size, log_cols: size, ..self }
    }

    /// [`CcsSummary::new`]'s summary at the sizes given, not padded to a square: DR-030's step on
    /// the lane cube, whose `2^(ℓ₀+ℓ₁)` rows are its lanes and whose `2^ℓz` columns are each on a
    /// span of lanes. `Ccs::unpadded` runs this same check, once.
    pub fn unpadded(rows: usize, cols: usize, public_cells: Vec<Vec<Cell>>, terms: Vec<Term>, state_width: usize) -> Result<CcsSummary, CcsError> {
        if !rows.is_power_of_two() {
            return Err(CcsError::RowsNotPowerOfTwo(rows));
        }
        if !cols.is_power_of_two() {
            return Err(CcsError::ColsNotPowerOfTwo(cols));
        }
        let (ell_n, ell_z) = (rows.trailing_zeros(), cols.trailing_zeros());
        if !(1..=MAX_LOG_SIZE).contains(&ell_n) || !(1..=MAX_LOG_SIZE).contains(&ell_z) {
            return Err(CcsError::Size { ell_n, ell_z });
        }
        let s = public_cells.len();
        if s == 0 {
            return Err(CcsError::NoMatrices);
        }
        if terms.is_empty() {
            return Err(CcsError::NoTerms);
        }
        for (term, t) in terms.iter().enumerate() {
            if t.mats.is_empty() {
                return Err(CcsError::EmptyTerm { term });
            }
            if let Some(&mat) = t.mats.iter().find(|&&l| l as usize >= s) {
                return Err(CcsError::MatrixIndex { term, mat });
            }
        }
        if state_width.checked_mul(2).is_none_or(|public| public >= cols) {
            return Err(CcsError::StateWidth { w: state_width, cols });
        }
        for (matrix, cells) in public_cells.iter().enumerate() {
            if let Some(cell) = cells.iter().position(|c| c.row as usize >= rows || !is_public(c.col, state_width)) {
                return Err(CcsError::CellOutOfRange { matrix, cell });
            }
        }
        let degree = terms.iter().map(|t| t.mats.len()).max().unwrap_or(0);
        let degree = u32::try_from(degree).map_err(|_| CcsError::DegreeOverflow(degree))?;
        let s = u32::try_from(s).map_err(|_| CcsError::TooManyMatrices(s))?;
        Ok(CcsSummary { log_rows: ell_n, log_cols: ell_z, s, degree, terms, state_width: state_width as u32, public_cells })
    }

    /// ℓ₁: log₂ of the rows and of the columns, after padding to a square.
    pub fn log_size(&self) -> u32 {
        self.log_rows.max(self.log_cols)
    }
    /// log₂ of the rows: [`CcsSummary::log_size`] for a square summary.
    pub fn log_rows(&self) -> u32 {
        self.log_rows
    }
    /// log₂ of the columns: [`CcsSummary::log_size`] for a square summary.
    pub fn log_cols(&self) -> u32 {
        self.log_cols
    }
    pub fn s(&self) -> u32 {
        self.s
    }
    pub fn degree(&self) -> u32 {
        self.degree
    }
    pub fn terms(&self) -> &[Term] {
        &self.terms
    }
    /// DR-014's state width `w`: the step's public values are `2w` elements, `s_in` then `s_out`.
    pub fn state_width(&self) -> u32 {
        self.state_width
    }
    /// Each matrix's cells in the public columns `1..=2w`, in the matrix's order.
    pub fn public_cells(&self) -> &[Vec<Cell>] {
        &self.public_cells
    }

    /// What a verifier key's bytes hold of the summary after its sizes (`crate::support::wire`): `s` and the
    /// number of terms (LE4 each), each term's `coeff` (LE8), `|S_j|` and `S_j…` (LE4), the state
    /// width `w` (LE4), then each matrix's number of public cells (LE4) and each cell's `row`,
    /// `col` (LE4) and `val` (LE8).
    pub(crate) fn write_body(&self, w: &mut Writer) {
        w.u32(self.s).u32(self.terms.len() as u32);
        for t in &self.terms {
            w.words(&[t.coeff]).u32(t.mats.len() as u32);
            for &l in &t.mats {
                w.u32(l);
            }
        }
        w.u32(self.state_width);
        for cells in &self.public_cells {
            w.u32(cells.len() as u32);
            for c in cells {
                w.u32(c.row).u32(c.col).words(&[c.val]);
            }
        }
    }

    /// The inverse of [`CcsSummary::write_body`] after `s` and the number of terms, which the key
    /// reads first: the terms, the state width and the public cells, which the key checks with the
    /// summary's constructor once it has read its last byte.
    pub(crate) fn read_body(r: &mut Reader<'_>, s: u32, n_terms: u32) -> Result<KeyBody, FormatError> {
        let mut terms = Vec::new();
        for _ in 0..n_terms {
            let coeff = r.words(1)?[0];
            let k = r.u32()?;
            let mats = (0..k).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
            terms.push(Term { coeff, mats });
        }
        let state_width = r.u32()?;
        let mut public = Vec::new();
        for _ in 0..s {
            let k = r.u32()?;
            let cells = (0..k).map(|_| Ok(Cell { row: r.u32()?, col: r.u32()?, val: r.words(1)?[0] })).collect::<Result<Vec<_>, FormatError>>()?;
            public.push(cells);
        }
        Ok(KeyBody { terms, state_width: state_width as usize, public })
    }
}

/// A summary's terms, state width and public cells as a key's bytes hold them, not yet checked
/// ([`CcsSummary::read_body`]).
pub(crate) struct KeyBody {
    pub(crate) terms: Vec<Term>,
    pub(crate) state_width: usize,
    pub(crate) public: Vec<Vec<Cell>>,
}

/// A validated application. Constructed only by `Ccs::new` or `Ccs::from_r1cs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ccs {
    summary: CcsSummary,
    matrices: Vec<Vec<Cell>>,
    /// How many assignment values the caller supplies (`from_r1cs` pads the rest with zeros).
    assignment_len: usize,
}

impl Ccs {
    /// Validate and keep an application whose sizes are already powers of two, with state width
    /// `w` (`2w < cols`; `0` for an application without a public state). It is padded to a square
    /// of `max(rows, cols)`: the extra rows are `0 = 0` and the extra columns assignment zeros, so
    /// the caller keeps supplying its own `cols` values.
    pub fn new(rows: usize, cols: usize, matrices: Vec<Vec<Cell>>, terms: Vec<Term>, state_width: usize) -> Result<Ccs, CcsError> {
        let ccs = Ccs::unpadded(rows, cols, matrices, terms, state_width)?;
        Ok(Ccs { summary: ccs.summary.square(), ..ccs })
    }

    /// [`Ccs::new`]'s application at the sizes given, not padded to a square
    /// ([`CcsSummary::unpadded`]): DR-030's step on the lane cube, `2^(ℓ₀+ℓ₁)` rows and `2^ℓz`
    /// columns. Its `ccsWords` start with the two sizes.
    pub fn unpadded(rows: usize, cols: usize, matrices: Vec<Vec<Cell>>, terms: Vec<Term>, state_width: usize) -> Result<Ccs, CcsError> {
        for (matrix, cells) in matrices.iter().enumerate() {
            if let Some(cell) = cells.iter().position(|c| c.row as usize >= rows || c.col as usize >= cols) {
                return Err(CcsError::CellOutOfRange { matrix, cell });
            }
        }
        let public = matrices.iter().map(|cells| cells.iter().filter(|c| is_public(c.col, state_width)).copied().collect()).collect();
        let summary = CcsSummary::unpadded(rows, cols, public, terms, state_width)?;
        Ok(Ccs { summary, matrices, assignment_len: cols })
    }

    /// An R1CS `(A z) ∘ (B z) = C z` as v1's CCS: matrices `[A, B, C]`, terms `(1, [0, 1])` and
    /// `(−1, [2])` (the vectors' hand-written applications have exactly this form), with state
    /// width `w`. Rows and columns are padded up to one power of two (at least 2); padded rows are
    /// `0 = 0` and padded columns are assignment zeros, so the caller keeps supplying its own
    /// `cols` values.
    ///
    /// Column 0 must be the constant 1, as in Lean's `FqCCS` (`decodeC` sets `z_0 = 1`). The state
    /// must fit the caller's own columns, `2w < cols`: a state column in the padding would be read
    /// by no cell and assigned by no caller, so its coordinate would be free.
    pub fn from_r1cs(a: Vec<Cell>, b: Vec<Cell>, c: Vec<Cell>, rows: usize, cols: usize, state_width: usize) -> Result<Ccs, CcsError> {
        if rows == 0 || cols == 0 {
            return Err(CcsError::R1csSize { rows, cols });
        }
        if state_width.checked_mul(2).is_none_or(|public| public >= cols) {
            return Err(CcsError::StateWidth { w: state_width, cols });
        }
        let (n, m) = (rows.next_power_of_two().max(2), cols.next_power_of_two().max(2));
        for (matrix, cells) in [&a, &b, &c].into_iter().enumerate() {
            if let Some(cell) = cells.iter().position(|x| x.row as usize >= rows || x.col as usize >= cols) {
                return Err(CcsError::CellOutOfRange { matrix, cell });
            }
        }
        let mut ccs = Ccs::new(n, m, vec![a, b, c], r1cs_terms(), state_width)?;
        ccs.assignment_len = cols;
        Ok(ccs)
    }

    pub fn summary(&self) -> &CcsSummary {
        &self.summary
    }

    /// The matrices, cells in the caller's order.
    pub fn matrices(&self) -> &[Vec<Cell>] {
        &self.matrices
    }

    /// How many values an assignment for this application has (`cols` as the caller gave it).
    pub fn assignment_len(&self) -> usize {
        self.assignment_len
    }

    /// The same application with an assignment of its first `len` columns: the caller supplies
    /// those and the prover pads the rest with zeros, as for [`Ccs::from_r1cs`]. An assembly
    /// uses it for the columns after its block's.
    pub(crate) fn with_assignment_len(mut self, len: usize) -> Ccs {
        self.assignment_len = len;
        self
    }

    /// Split into what the step verifier keeps, the summary with the public cells, and the matrices
    /// without their public cells (`privCCS`, DR-014's `M^priv`), which the claims, the fold's rows
    /// and the final check read.
    pub(crate) fn into_parts(self) -> (CcsSummary, Vec<Vec<Cell>>, usize) {
        let w = self.summary.state_width as usize;
        let private = self.matrices.into_iter().map(|cells| cells.into_iter().filter(|c| !is_public(c.col, w)).collect()).collect();
        (self.summary, private, self.assignment_len)
    }

    /// `ccsWords`, the application's part of the pp digest: `[n, M, s, #terms]` with the rows `n`
    /// and the columns `M` (`n = M`, the square size, for [`Ccs::new`]'s), then each term as
    /// `coeff, |S_j|, S_j…`, then each matrix as `#cells` and `row, col, val` per cell, in list
    /// order, then `w` when `w > 0` (DR-014, decision 5). 10684 words for golden. An iterator, so
    /// no copy of them is held: the pp digest absorbs them and `to_bytes` writes them as they come.
    pub(crate) fn words(&self) -> impl Iterator<Item = Fq> + '_ {
        let s = &self.summary;
        let w = |v: u64| Fq::reduce(v);
        let (rows, cols) = (w(1 << s.log_rows), w(1 << s.log_cols));
        let terms = s.terms.iter().flat_map(move |t| [t.coeff, w(t.mats.len() as u64)].into_iter().chain(t.mats.iter().map(move |&l| w(l.into()))));
        let matrices = self.matrices.iter().flat_map(move |cells| core::iter::once(w(cells.len() as u64)).chain(cells.iter().flat_map(move |c| [w(c.row.into()), w(c.col.into()), c.val])));
        [rows, cols, w(s.s.into()), w(s.terms.len() as u64)].into_iter().chain(terms).chain(matrices).chain((s.state_width > 0).then(|| w(s.state_width.into())))
    }

    /// How many `ccsWords` there are.
    pub(crate) fn word_count(&self) -> usize {
        let s = &self.summary;
        4 + s.terms.iter().map(|t| 2 + t.mats.len()).sum::<usize>() + self.matrices.iter().map(|c| 1 + 3 * c.len()).sum::<usize>() + usize::from(s.state_width > 0)
    }

    /// `ccsWords` as 8-byte little-endian words: the bytes [`Ccs::from_bytes`] reads. `ccsWords`
    /// does not hold the assignment's length, so reading them back gives this CCS only when that
    /// length is its columns `M`, as for every CCS `from_bytes` returns and for Lean's `F'`s.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(codec::WORD_BYTES * self.word_count());
        out.extend(self.words().flat_map(|w| w.get().to_le_bytes()));
        out
    }

    /// The inverse of `words`: an application from its `ccsWords` as 8-byte little-endian words,
    /// the form Lean's packages hold `F'`'s CCS in (`vectors/lane_package/ccs.bin`, DR-018,
    /// DR-030). Exact: every word canonical, a state width only
    /// when it is positive, and nothing after it. The CCS has the words' own sizes, `n` rows and
    /// `M` columns ([`Ccs::unpadded`], which for `n = M` is [`Ccs::new`]'s), so `words` gives the
    /// same words back, and the pp digest hashes what the file holds.
    pub fn from_bytes(bytes: &[u8]) -> Result<Ccs, FormatError> {
        let mut r = Reader::raw(bytes);
        let small = |v: Fq| u32::try_from(v.get()).map_err(|_| FormatError::Invalid);
        let (rows, cols) = (small(r.word()?)? as usize, small(r.word()?)? as usize);
        let s = r.count(1)?;
        let terms = (0..r.count(2)?)
            .map(|_| {
                let coeff = r.word()?;
                let mats = (0..r.count(1)?).map(|_| small(r.word()?)).collect::<Result<_, _>>()?;
                Ok(Term { coeff, mats })
            })
            .collect::<Result<_, FormatError>>()?;
        // Each matrix's cell count is read first, so its cells take exactly their own room: a
        // collect through `Result` would double its way there, 53% more at `2^21` (measured).
        let matrices = (0..s)
            .map(|_| {
                let n = r.count(3)?;
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(Cell { row: small(r.word()?)?, col: small(r.word()?)?, val: r.word()? });
                }
                Ok(cells)
            })
            .collect::<Result<_, FormatError>>()?;
        let w = match r.is_empty() {
            true => 0,
            false => match small(r.word()?)? {
                0 => return Err(FormatError::Invalid),
                w => w as usize,
            },
        };
        r.end()?;
        Ccs::unpadded(rows, cols, matrices, terms, w).map_err(|_| FormatError::Invalid)
    }
}

/// Do a matrix's `cells`, split as [`Ccs::into_parts`] splits them at state width `w`, give
/// exactly `public` and `private`, each in the matrix's order?
#[cfg(feature = "prover")]
pub(crate) fn splits_into(mut cells: impl Iterator<Item = Cell>, w: usize, public: &[Cell], private: &[Cell]) -> bool {
    let (mut public, mut private) = (public.iter(), private.iter());
    cells.all(|c| (if is_public(c.col, w) { public.next() } else { private.next() }) == Some(&c)) && public.next().is_none() && private.next().is_none()
}

// --- Verifier side (public data) ---------------------------------------------------------------

/// `Σ_j c_j ∏_{l ∈ S_j} y_l` (`combineC`): the final check's on `E`, and a row's value on the
/// prover's `Secret<Fq>` (`rowValC`).
pub(crate) fn combine<T: Ring>(terms: &[Term], y: &[T]) -> T {
    terms.iter().fold(T::zero(), |acc, t| acc + t.mats.iter().fold(T::from_fq(t.coeff), |p, &l| p * y[l as usize].clone()))
}

/// DR-014's `P_l(x)` (`pubValC`): `Σ eq(x, row) · v · s_col` over matrix `l`'s cells
/// `(row, col, v)` in the public columns, with `s_col` the statement's state at `col − 1`. One
/// `eq` per cell, never a table over the rows.
pub(crate) fn public_term(cells: &[Cell], point: &[E], state: &[Fq]) -> E {
    cells.iter().fold(E::ZERO, |acc, c| acc + eq_at(point, c.row as usize) * E::from_base(c.val * state[c.col as usize - 1]))
}

/// The private cells grouped by column (Lean's `colWeightC`), public and built once with the setup:
/// column `b`'s cells, matrix by matrix, so that the claims (`folding::decide::claims`,
/// `folding::secret_claims`) read each column's value once.
#[derive(Clone, Debug)]
pub(crate) struct Columns {
    #[cfg(all(feature = "compress", feature = "prover"))]
    groups: std::sync::OnceLock<ColumnGroups>,
    /// Each cell by its number in the matrices' lists one after another, `first[l] + k` for cell
    /// `k` of matrix `l`: column by column, and in each column in increasing number, so matrix
    /// by matrix.
    cells: Vec<u32>,
    /// Column `b`'s cells are `cells[starts[b]..starts[b + 1]]`.
    starts: Vec<u32>,
    /// The number of each matrix's first cell, then the number of cells.
    first: Vec<u32>,
}

/// The occupied matrices in each column, and the offset of their weights in a packed table.
#[cfg(feature = "prover")]
#[derive(Debug, Clone)]
pub(crate) struct ColumnGroups {
    #[cfg(feature = "compress")]
    plan: std::sync::OnceLock<Vec<u32>>,
    #[cfg(feature = "compress")]
    patterns: std::sync::OnceLock<ColumnPatterns>,
    #[cfg(feature = "compress")]
    dictionary: std::sync::OnceLock<(Vec<u32>, usize)>,
    pub(crate) masks: Vec<u8>,
    pub(crate) offsets: Vec<u32>,
}

#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Debug, Clone)]
pub(crate) struct ColumnPatterns {
    pub(crate) codes: Vec<u32>,
    patterns: Vec<Vec<(u8, Fq)>>,
    pub(crate) bytes: usize,
}

#[cfg(all(feature = "prover", feature = "compress"))]
impl ColumnPatterns {
    pub(crate) const RAW: u32 = u32::MAX;
    const POS: u32 = 1 << 31;
    const NEG: u32 = 3 << 30;
    const ROW_MASK: u32 = (1 << 30) - 1;
    fn unit(row: u32, positive: bool) -> u32 {
        if row > Self::ROW_MASK {
            return Self::RAW;
        }
        row | if positive { Self::POS } else { Self::NEG }
    }

    fn compile(columns: &Columns, groups: &ColumnGroups, private: &[Vec<Cell>]) -> Self {
        use std::collections::HashMap;
        let mut dict = HashMap::<Vec<(u8, Fq)>, u32>::new();
        let mut codes = Vec::with_capacity(*groups.offsets.last().unwrap() as usize);
        let mut key = Vec::new();
        let mut terms = 0usize;
        let mut saved = 0usize;
        for (column, &mask) in groups.masks.iter().enumerate() {
            for mut cells in columns.occupied(private, column, mask) {
                let first = cells.next().expect("occupied matrix column");
                let second = cells.next();
                if second.is_none() && (first.val == Fq::ONE || first.val == -Fq::ONE) {
                    codes.push(Self::unit(first.row, first.val == Fq::ONE));
                    continue;
                }
                let block = first.row >> 6;
                key.clear();
                key.push(((first.row % 64) as u8, first.val));
                let compatible = column != 0
                    && block < 1 << 15
                    && second.into_iter().chain(cells).all(|cell| {
                        if cell.row >> 6 != block || key.len() >= 64 {
                            return false;
                        }
                        key.push(((cell.row % 64) as u8, cell.val));
                        true
                    });
                if compatible && key.len() >= 3 {
                    let index = dict.get(key.as_slice()).copied().or_else(|| {
                        if terms + key.len() > 1 << 20 || dict.len() > u16::MAX as usize {
                            return None;
                        }
                        let index = dict.len() as u32;
                        dict.insert(key.clone(), index);
                        terms += key.len();
                        Some(index)
                    });
                    if let Some(index) = index {
                        codes.push((block << 16) | index);
                        saved += key.len() - 1;
                        continue;
                    }
                }
                codes.push(Self::RAW);
            }
        }
        let mut patterns = vec![Vec::new(); dict.len()];
        for (key, i) in dict {
            patterns[i as usize] = key;
        }
        let bytes = terms * size_of::<(u8, Fq)>() + codes.len() * size_of::<u32>() + patterns.len() * size_of::<Vec<(u8, Fq)>>();
        if std::env::var_os("PGL_GEOMETRY").is_some() {
            std::eprintln!("COLUMN_PATTERNS patterns={} terms={terms} reduced_terms={saved} bytes={bytes}", patterns.len());
        }
        Self { codes, patterns, bytes }
    }
    pub(crate) fn weights(&self, low: &[E]) -> Vec<E> {
        use rayon::prelude::*;
        self.patterns.par_iter().map(|terms| terms.iter().fold(E::ZERO, |s, &(row, v)| s + low[row as usize].scale(v))).collect()
    }
    pub(crate) fn read(code: u32, rows: &[E], high: &[E], values: &[E]) -> Option<[Fq; 2]> {
        let value = if code < Self::POS {
            values[(code & 0xffff) as usize] * high[(code >> 16) as usize]
        } else if code == Self::RAW {
            return None;
        } else {
            let v = rows[(code & Self::ROW_MASK) as usize];
            if code & (1 << 30) == 0 { v } else { -v }
        };
        Some([value.re, value.im])
    }
}
impl Columns {
    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn patterns<'a>(&self, groups: &'a ColumnGroups, private: &[Vec<Cell>]) -> &'a ColumnPatterns {
        groups.patterns.get_or_init(|| ColumnPatterns::compile(self, groups, private))
    }
    #[cfg(all(feature = "compress", feature = "prover"))]
    pub(crate) fn groups(&self, private: &[Vec<Cell>]) -> Option<&ColumnGroups> {
        if private.len() > u8::BITS as usize {
            return None;
        }
        Some(self.groups.get_or_init(|| {
            let mut masks = vec![0u8; self.starts.len() - 1];
            for (matrix, cells) in private.iter().enumerate() {
                for cell in cells {
                    masks[cell.col as usize] |= 1 << matrix;
                }
            }
            let mut offsets = Vec::with_capacity(self.starts.len());
            offsets.push(0);
            for mask in &masks {
                // Each set bit represents at least one distinct cell in the u32 cell index.
                offsets.push(offsets.last().unwrap() + mask.count_ones());
            }
            if std::env::var_os("PGL_GEOMETRY").is_some() {
                let mut single = 0usize;
                let mut repeats = 0usize;
                for (col, &mask) in masks.iter().enumerate() {
                    let mut seen = [None; 8];
                    for (index, mut cells) in self.occupied(private, col, mask).enumerate() {
                        let head = cells.next().unwrap();
                        if cells.next().is_none() && (head.val == Fq::ONE || head.val == -Fq::ONE) {
                            single += 1;
                            let key = Some((head.row, head.val));
                            repeats += usize::from(seen[..index].contains(&key));
                            seen[index] = key;
                        }
                    }
                }
                std::eprintln!("public-column-geometry columns={} groups={} unit={} duplicates={}",masks.len(),offsets.last().unwrap(),single,repeats);
            }
            ColumnGroups { masks, offsets, plan: Default::default(), patterns:Default::default(), dictionary: Default::default() }
        }))
    }

    #[cfg(all(feature = "compress", feature = "prover"))]
    pub(crate) fn weight_dictionary<'a>(&self, groups: &'a ColumnGroups, private: &[Vec<Cell>], rows: usize) -> &'a (Vec<u32>, usize) {
        groups.dictionary.get_or_init(|| {
            let mut next = 0u32;
            let mut seen = vec![[u32::MAX; 2]; rows];
            let mut map = Vec::with_capacity(*groups.offsets.last().unwrap() as usize);
            for (column, &mask) in groups.masks.iter().enumerate() {
                for mut cells in self.occupied(private, column, mask) {
                    let head = cells.next().expect("occupied group");
                    if cells.next().is_none() && (head.val == Fq::ONE || head.val == -Fq::ONE) {
                        let index = &mut seen[head.row as usize][usize::from(head.val != Fq::ONE)];
                        if *index == u32::MAX {
                            *index = next;
                            next += 1;
                        }
                        map.push(*index);
                    } else {
                        map.push(next);
                        next += 1;
                    }
                }
            }
            if std::env::var_os("PGL_GEOMETRY").is_some() {
                std::eprintln!("PUBLIC_WEIGHT_DICTIONARY groups={} unique={next} rows={rows}", map.len());
            }
            (map, next as usize)
        })
    }

    #[cfg(all(feature = "compress", feature = "prover"))]
    pub(crate) fn weight_plan<'a>(&self, groups: &'a ColumnGroups, private: &[Vec<Cell>]) -> &'a [u32] {
        groups.plan.get_or_init(|| {
            let mut plan = Vec::with_capacity(*groups.offsets.last().unwrap() as usize);
            for (column, &mask) in groups.masks.iter().enumerate() {
                for mut cells in self.occupied(private, column, mask) {
                    let head = cells.next().expect("occupied group");
                    let unit = cells.next().is_none() && (head.val == Fq::ONE || head.val == -Fq::ONE);
                    let code = if unit { head.row.checked_mul(2).map(|row| row | u32::from(head.val != Fq::ONE)) } else { None };
                    plan.push(code.unwrap_or(u32::MAX));
                }
            }
            plan
        })
    }

    /// The index of `private`, whose columns lie below `size`: a counting sort by column, which
    /// keeps each column's cells in the matrices' order.
    pub(crate) fn new(private: &[Vec<Cell>], size: usize) -> Columns {
        let mut first = Vec::with_capacity(private.len() + 1);
        let mut total = 0u32;
        for cells in private {
            first.push(total);
            total += cells.len() as u32;
        }
        first.push(total);
        let mut starts = vec![0u32; size + 1];
        for c in private.iter().flatten() {
            starts[c.col as usize + 1] += 1;
        }
        for b in 0..size {
            starts[b + 1] += starts[b];
        }
        let mut next = starts[..size].to_vec();
        let mut cells = vec![0u32; total as usize];
        for (matrix, list) in private.iter().zip(&first) {
            for (k, c) in matrix.iter().enumerate() {
                let at = &mut next[c.col as usize];
                cells[*at as usize] = list + k as u32;
                *at += 1;
            }
        }
        Columns {
            cells, starts, first,
            #[cfg(all(feature = "compress", feature = "prover"))]
            groups: Default::default(),
        }
    }

    /// Cell lists in occupied matrix order. The setup's occupancy mask identifies the
    /// next matrix and, when each remaining group has one cell, its exact length.
    #[cfg(all(feature = "compress", feature = "prover"))]
    pub(crate) fn occupied<'c>(&'c self, private: &'c [Vec<Cell>], b: usize, mut mask: u8) -> impl Iterator<Item = impl Iterator<Item = &'c Cell>> {
        let mut rest = &self.cells[self.starts[b] as usize..self.starts[b + 1] as usize];
        core::iter::from_fn(move || {
            if mask == 0 { return None; }
            let l = mask.trailing_zeros() as usize;
            let groups = mask.count_ones() as usize;
            mask &= mask - 1;
            let n = if groups == 1 { rest.len() } else if rest.len() == groups { 1 } else { rest.partition_point(|&n| n < self.first[l + 1]) };
            let (here, after) = rest.split_at(n);
            rest = after;
            let start = self.first[l];
            Some(here.iter().map(move |&n| &private[l][(n - start) as usize]))
        })
    }

    /// Column `b`'s cells as `(matrix, its cells there)`, each matrix with a cell in the column
    /// once, in order.
    pub(crate) fn column<'c>(&'c self, private: &'c [Vec<Cell>], b: usize) -> impl Iterator<Item = (usize, impl Iterator<Item = &'c Cell>)> {
        let mut rest = &self.cells[self.starts[b] as usize..self.starts[b + 1] as usize];
        core::iter::from_fn(move || {
            let &number = rest.first()?;
            let l = self.first.partition_point(|&f| f <= number) - 1;
            let (here, after) = rest.split_at(rest.partition_point(|&n| n < self.first[l + 1]));
            rest = after;
            let start = self.first[l];
            Some((l, here.iter().map(move |&n| &private[l][(n - start) as usize])))
        })
    }
}

// --- The prover's row index (public) -----------------------------------------------------------

#[cfg(feature = "prover")]
pub(crate) use prover_side::Rows;

#[cfg(feature = "prover")]
mod prover_side {
    use super::*;

    /// The private cells grouped by row, matrix by matrix, public and built once with the prover's
    /// setup (`LaneSetup`): a row's sums, `M_l z`'s, read its cells in place, so the rows split over
    /// the threads.
    #[derive(Clone, Debug)]
    pub(crate) struct Rows {
        /// Only an unordered matrix needs a permutation into stable row order. For a
        /// row-ordered matrix, the row offsets already index the original cells directly.
        permutations: Vec<Option<Vec<u32>>>,
        /// Matrix `l`'s row `j` occupies `starts[l][j]..starts[l][j + 1]` in row order.
        starts: Vec<Vec<u32>>,
        /// Each complete, public-free block of 64 ordered boolean gates gives A=z,
        /// B=z−1, C=S=0 on consecutive columns starting here.
        pub(crate) boolean_columns: Vec<Option<u32>>,
        /// One past the last row with a cell, 0 for no cells.
        used: usize,
        /// The rows indexed: a row from here on has no cell.
        size: usize,
    }

    impl Rows {
        /// The index of `private`, whose rows lie below `size`: a counting sort of each matrix by
        /// row, which keeps each row's cells in the matrix's order.
        pub(crate) fn new(private: &[Vec<Cell>], size: usize) -> Rows {
            let (permutations, starts) = private
                .iter()
                .map(|matrix| {
                    let mut starts = vec![0u32; size + 1];
                    for c in matrix {
                        starts[c.row as usize + 1] += 1;
                    }
                    for j in 0..size {
                        starts[j + 1] += starts[j];
                    }
                    if matrix.is_sorted_by_key(|cell| cell.row) {
                        return (None, starts);
                    }
                    let mut next = starts[..size].to_vec();
                    let mut cells = vec![0u32; matrix.len()];
                    for (k, c) in matrix.iter().enumerate() {
                        let at = &mut next[c.row as usize];
                        cells[*at as usize] = k as u32;
                        *at += 1;
                    }
                    (Some(cells), starts)
                })
                .unzip();
            let used = private.iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
            Rows { permutations, starts, used, size, boolean_columns: Vec::new() }
        }

        pub(crate) fn index_boolean_columns(&mut self, matrices: &[Vec<Cell>], summary: &CcsSummary) {
            use pgl_arith::D;
            if matrices.len() != 4 || summary.terms() != row::terms() {
                return;
            }
            let mut blocks: Vec<_> = (0..self.size / D).map(|p| {
                let first = p * D;
                if self.has_rows(2, first, first + D) || self.has_rows(3, first, first + D) {
                    return None;
                }
                let base = self.row(matrices, 0, first).next()?.col;
                let matches = (0..D).all(|slot| {
                    let j = first + slot;
                    let Some(col) = base.checked_add(slot as u32) else { return false };
                    let mut a = self.row(matrices, 0, j);
                    let mut b = self.row(matrices, 1, j);
                    matches!(a.next(), Some(x) if (x.col, x.val) == (col, Fq::ONE)) && a.next().is_none()
                        && matches!(b.next(), Some(x) if (x.col, x.val) == (0, -Fq::ONE))
                        && matches!(b.next(), Some(x) if (x.col, x.val) == (col, Fq::ONE)) && b.next().is_none()
                });
                matches.then_some(base)
            }).collect();
            for cell in summary.public_cells().iter().flatten() {
                if let Some(block) = blocks.get_mut(cell.row as usize / D) { *block = None; }
            }
            self.boolean_columns = blocks;
        }

        /// Matrix `l`'s cells in row `j`, in the matrix's order: none from the indexed rows on.
        pub(crate) fn row<'c>(&'c self, private: &'c [Vec<Cell>], l: usize, j: usize) -> impl Iterator<Item = &'c Cell> {
            self.interval(private, l, j, j.saturating_add(1))
        }

        pub(crate) fn interval<'c>(&'c self, private: &'c [Vec<Cell>], l: usize, start: usize, end: usize) -> impl Iterator<Item = &'c Cell> {
            let starts = &self.starts[l];
            let range = starts[start.min(self.size)]..starts[end.min(self.size)];
            let cells = &private[l];
            let permutation = &self.permutations[l];
            range.map(move |i| &cells[permutation.as_ref().map_or(i, |indices| indices[i as usize]) as usize])
        }

        pub(crate) fn visit_range(&self, private: &[Vec<Cell>], l: usize, start: usize, end: usize, mut f: impl FnMut(&Cell)) {
            let starts = &self.starts[l];
            let lo = starts[start.min(self.size)] as usize;
            let hi = starts[end.min(self.size)] as usize;
            let cells = &private[l];
            match &self.permutations[l] {
                None => {
                    for cell in &cells[lo..hi] {
                        f(cell);
                    }
                }
                Some(indices) => {
                    for &idx in &indices[lo..hi] {
                        f(&cells[idx as usize]);
                    }
                }
            }
        }

        /// Is there a private cell of this matrix in the public row interval?
        pub(crate) fn has_rows(&self, matrix: usize, start: usize, end: usize) -> bool {
            let starts = &self.starts[matrix];
            starts[start.min(self.size)] != starts[end.min(self.size)]
        }

        /// One past the last row with a private cell.
        pub(crate) fn used(&self) -> usize {
            self.used
        }
    }
}

#[cfg(all(test, feature = "prover", feature = "compress"))]
mod column_pattern_tests {
    use super::*;
    use crate::support::sumcheck::eq_prefix;
    #[test]
    fn repeated_row_patterns_match_direct_sparse_evaluation() {
        let word = |n| Fq::reduce(n);
        let cell = |row, col, val| Cell { row, col, val };
        let mut a = vec![cell(0, 0, word(7)), cell(5, 1, word(1)), cell(12, 2, -Fq::ONE), cell(1, 3, word(3)), cell(74, 3, word(4))];
        for (block, column) in [(0, 4), (1, 5), (3, 6)] {
            for (row, value) in [(1, 4), (5, 19), (13, 2), (60, 31)] {
                a.push(cell(64 * block + row, column, word(value)));
            }
        }
        a.sort_by_key(|c| c.row);
        let b = vec![cell(1, 5, word(6)), cell(5, 5, word(7)), cell(8, 5, word(8))];
        let private = [a, b];
        let columns = Columns::new(&private, 8);
        let groups = columns.groups(&private).unwrap();
        let plan = columns.patterns(groups, &private);
        assert_eq!(plan.patterns.len(), 2);
        assert_eq!(ColumnPatterns::unit(1 << 30, true), ColumnPatterns::RAW);
        assert_eq!(ColumnPatterns::unit(ColumnPatterns::ROW_MASK, false), ColumnPatterns::RAW);
        assert!(plan.codes.contains(&ColumnPatterns::RAW));
        for point in [vec![E::ZERO; 8], vec![E::ONE; 8], (0..8).map(|n| E { re: word(n * 5 + 1), im: word(n * 13 + 7) }).collect()] {
            let rows = eq_prefix(&point, 256, 1);
            let hi = eq_prefix(&point[6..], 4, 1);
            let low = eq_prefix(&point[..6], 64, 1);
            let weights = plan.weights(&low);
            for col in 0..8 {
                let codes = &plan.codes[groups.offsets[col] as usize..groups.offsets[col + 1] as usize];
                for (cells, &code) in columns.occupied(&private, col, groups.masks[col]).zip(codes) {
                    let reference = cells.fold(E::ZERO, |total, c| total + rows[c.row as usize].scale(c.val));
                    if let Some(v) = ColumnPatterns::read(code, &rows, &hi, &weights) {
                        assert_eq!(v, [reference.re, reference.im]);
                    }
                }
            }
        }
    }
}
