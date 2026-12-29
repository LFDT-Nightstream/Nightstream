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
/// row of `F'` and of every IVC application (`Row`). The matrices, the terms and the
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
        let degree = terms.iter().map(|t| t.mats.len() as u32).max().unwrap_or(0);
        Ok(CcsSummary { log_rows: ell_n, log_cols: ell_z, s: s as u32, degree, terms, state_width: state_width as u32, public_cells })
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

#[cfg(feature = "compress")]
#[derive(Debug)]
pub(crate) struct ConstantColumn {
    by_free_bits: Vec<Vec<(u32, Fq)>>,
}

#[cfg(feature = "compress")]
impl ConstantColumn {
    pub(crate) fn new(matrix: &[Cell]) -> Self {
        let mut by_free_bits: Vec<Vec<(u32, Fq)>> = Vec::new();
        let mut cells = matrix.iter().filter(|cell| cell.col == 0).peekable();
        while let Some(cell) = cells.next() {
            let mut start = u64::from(cell.row);
            let mut end = start + 1;
            while cells.next_if(|next| u64::from(next.row) == end && next.val == cell.val).is_some() {
                end += 1;
            }
            while start < end {
                let bits = start.trailing_zeros().min((end - start).ilog2());
                let index = bits as usize;
                if by_free_bits.len() <= index {
                    by_free_bits.resize_with(index + 1, Vec::new);
                }
                by_free_bits[index].push(((start >> bits) as u32, cell.val));
                start += 1u64 << bits;
            }
        }
        Self { by_free_bits }
    }

    pub(crate) fn at(&self, point: &[E]) -> E {
        use crate::support::par::on_large_stacks;
        use crate::support::sumcheck::eq_table;
        use rayon::prelude::*;

        self.by_free_bits.iter().enumerate().map(|(bits, blocks)| {
            let point = &point[bits..];
            if blocks.len() <= 16 {
                return blocks.iter().map(|&(row, value)| eq_at(point, row as usize).scale(value)).fold(E::ZERO, |a, b| a + b);
            }
            let (lo, hi) = point.split_at(point.len() / 2);
            let (lo, hi) = (eq_table(lo, 1), eq_table(hi, 1));
            on_large_stacks(|| blocks.par_iter().with_min_len(512).map(|&(row, value)| {
                let row = row as usize;
                (lo[row % lo.len()] * hi[row / lo.len()]).scale(value)
            }).reduce(|| E::ZERO, |a, b| a + b))
        }).fold(E::ZERO, |a, b| a + b)
    }
}

#[cfg(feature = "prover")]
pub(crate) fn column_sum<'a>(mut cells: impl ExactSizeIterator<Item = &'a Cell>, eq_rows: &[E]) -> [Fq; 2] {
    assert!(u32::try_from(cells.len()).is_ok());
    let Some(first) = cells.next() else { return [Fq::ZERO; 2] };
    let Some(second) = cells.next() else {
        let row = eq_rows[first.row as usize];
        let weight = if first.val == Fq::ONE { row } else if first.val == -Fq::ONE { -row } else { row.scale(first.val) };
        return [weight.re, weight.im];
    };
    sum_products([first, second].into_iter().chain(cells).map(|cell| (eq_rows[cell.row as usize], cell.val)))
}

#[cfg(feature = "prover")]
#[inline]
fn sum_products(terms: impl Iterator<Item = (E, Fq)>) -> [Fq; 2] {
    let mut sums = [0u128; 2];
    let mut carries = [0u32; 2];
    for (weight, factor) in terms {
        for (i, coordinate) in [weight.re, weight.im].into_iter().enumerate() {
            let term = u128::from(coordinate.get()) * u128::from(factor.get());
            let (sum, carry) = sums[i].overflowing_add(term);
            sums[i] = sum;
            carries[i] += u32::from(carry);
        }
    }
    core::array::from_fn(|i| Fq::from_u160(sums[i], carries[i]))
}

/// The private cells grouped by column (Lean's `colWeightC`), public and built once with the setup:
/// column `b`'s cells, matrix by matrix, so that the claims (`folding::decide::claims`,
/// `backend::claims::secret_claims`) read each column's value once.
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
    patterns: std::sync::OnceLock<ColumnPatterns>,
    pub(crate) masks: Vec<u8>,
    pub(crate) offsets: Vec<u32>,
}

#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Debug, Clone)]
pub(crate) struct ColumnPatterns {
    pub(crate) codes: Vec<u32>,
    #[cfg(target_arch = "x86_64")]
    dense: DenseColumns,
    patterns: Vec<Vec<(u8, Fq)>>,
    terms: alloc::boxed::Box<[u32]>,
    factors: alloc::boxed::Box<[Fq]>,
    pub(crate) bytes: usize,
}

#[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
#[derive(Clone, Debug, Default)]
struct DenseColumns {
    runs: Vec<(u32, u32)>,
    factors: Vec<alloc::boxed::Box<[Fq]>>,
    bytes: usize,
}

#[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
impl DenseColumns {
    fn compile(columns: &Columns, groups: &ColumnGroups, private: &[Vec<Cell>], codes: &mut [u32], budget: usize) -> Self {
        let mut table = Self::default();
        let mut unique = std::collections::HashMap::new();
        let mut values = Vec::new();
        for (column, &mask) in groups.masks.iter().enumerate().skip(1) {
            let start = groups.offsets[column] as usize;
            let end = groups.offsets[column + 1] as usize;
            let slice = &mut codes[start..end];
            if !slice.contains(&ColumnPatterns::RAW) {
                continue;
            }
            for (code, mut cells) in slice.iter_mut().zip(columns.occupied(private, column, mask)) {
                if *code != ColumnPatterns::RAW || !(16..=65536).contains(&cells.len()) {
                    continue;
                }
                let first = cells.next().expect("nonempty column");
                values.clear();
                values.push(first.val);
                if !cells.all(|cell| {
                    if first.row.checked_add(values.len() as u32) != Some(cell.row) {
                        return false;
                    }
                    values.push(cell.val);
                    true
                }) {
                    continue;
                }
                let next = table.bytes + size_of::<(u32, u32)>();
                if next > budget || table.runs.len() >= 1 << ColumnPatterns::OFFSET_BITS {
                    break;
                }
                let index = if let Some(&index) = unique.get(values.as_slice()) {
                    table.bytes = next;
                    index
                } else {
                    let bytes = next + size_of::<alloc::boxed::Box<[Fq]>>() + values.len() * size_of::<Fq>();
                    if bytes > budget {
                        continue;
                    }
                    table.bytes = bytes;
                    let index = unique.len() as u32;
                    unique.insert(values.clone(), index);
                    index
                };
                *code = ColumnPatterns::PACKED | table.runs.len() as u32;
                table.runs.push((first.row, index));
            }
        }
        table.factors.resize_with(unique.len(), Default::default);
        for (values, index) in unique {
            table.factors[index as usize] = values.into_boxed_slice();
        }
        table.runs.shrink_to_fit();
        table
    }

    #[inline]
    fn evaluate(&self, index: usize, rows: &[E]) -> [Fq; 2] {
        let (first, id) = self.runs[index];
        let factors = &self.factors[id as usize];
        let rows = &rows[first as usize..][..factors.len()];
        if factors.len() < 32 {
            return sum_products(rows.iter().copied().zip(factors.iter().copied()));
        }
        let value = pgl_x86::weighted_sum(rows, factors);
        [value.re, value.im]
    }
}

#[cfg(all(feature = "prover", feature = "compress"))]
impl ColumnPatterns {
    pub(crate) const RAW: u32 = u32::MAX;
    const PACKED: u32 = 1 << 30;
    const OFFSET_BITS: u32 = 23;
    const ROW_BITS: u32 = 21;
    const MAX_FACTORS: usize = 1 << (32 - Self::ROW_BITS);
    const MAX_TERMS: usize = 1 << (30 - Self::OFFSET_BITS);
    const TABLE_BYTES: usize = 32 << 20;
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
                    && block < 1 << 14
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
        let pattern_bytes = terms * size_of::<(u8, Fq)>() + patterns.len() * size_of::<Vec<(u8, Fq)>>();
        let mut factors = vec![Fq::ONE, -Fq::ONE];
        let mut factor_ids = HashMap::from([(Fq::ONE, 0u32), (-Fq::ONE, 1)]);
        #[cfg(target_arch = "x86_64")]
        {
            let mut counts = HashMap::<Fq, usize>::new();
            for (column, &mask) in groups.masks.iter().enumerate().skip(1) {
                let range = groups.offsets[column] as usize..groups.offsets[column + 1] as usize;
                if !codes[range.clone()].contains(&Self::RAW) {
                    continue;
                }
                for (&code, cells) in codes[range].iter().zip(columns.occupied(private, column, mask)) {
                    if code != Self::RAW || !(3..16).contains(&cells.len()) {
                        continue;
                    }
                    for cell in cells {
                        if cell.val != Fq::ONE && cell.val != -Fq::ONE {
                            if counts.len() < 1 << 17 {
                                *counts.entry(cell.val).or_default() += 1;
                            } else if let Some(count) = counts.get_mut(&cell.val) {
                                *count += 1;
                            }
                        }
                    }
                }
            }
            let mut frequent: Vec<_> = counts.into_iter().filter(|&(_, count)| count > 1).collect();
            frequent.sort_unstable_by_key(|&(value, count)| (core::cmp::Reverse(count), value.get()));
            for (value, _) in frequent.into_iter().take(Self::MAX_FACTORS - factors.len()) {
                factor_ids.insert(value, factors.len() as u32);
                factors.push(value);
            }
        }
        let mut packed = Vec::new();
        let budget = Self::TABLE_BYTES.saturating_sub(pattern_bytes + Self::MAX_FACTORS * size_of::<Fq>());
        let limit = (budget / size_of::<u32>()).min(1 << Self::OFFSET_BITS);
        for (column, &mask) in groups.masks.iter().enumerate().skip(1) {
            let start = groups.offsets[column] as usize;
            let end = groups.offsets[column + 1] as usize;
            let slice = &mut codes[start..end];
            if !slice.contains(&Self::RAW) {
                continue;
            }
            for (code, cells) in slice.iter_mut().zip(columns.occupied(private, column, mask)) {
                let count = cells.len();
                let offset = packed.len();
                if *code != Self::RAW || count >= Self::MAX_TERMS || offset + count > limit {
                    continue;
                }
                for cell in cells {
                    if cell.row >= 1 << Self::ROW_BITS {
                        break;
                    }
                    let id = if let Some(&id) = factor_ids.get(&cell.val) {
                        id
                    } else if factors.len() < Self::MAX_FACTORS {
                        let id = factors.len() as u32;
                        factors.push(cell.val);
                        factor_ids.insert(cell.val, id);
                        id
                    } else {
                        break;
                    };
                    packed.push(cell.row | (id << Self::ROW_BITS));
                }
                if packed.len() == offset + count {
                    *code = Self::PACKED | ((count as u32) << Self::OFFSET_BITS) | offset as u32;
                } else {
                    packed.truncate(offset);
                }
            }
        }
        let bytes = pattern_bytes + (codes.len() + packed.len()) * size_of::<u32>() + factors.len() * size_of::<Fq>();
        #[cfg(target_arch = "x86_64")]
        let dense = DenseColumns::compile(columns, groups, private, &mut codes, Self::TABLE_BYTES.saturating_sub(bytes));
        #[cfg(target_arch = "x86_64")]
        let bytes = bytes + dense.bytes;
        Self {
            codes, patterns, bytes, factors: factors.into_boxed_slice(), terms: packed.into_boxed_slice(),
            #[cfg(target_arch = "x86_64")]
            dense,
        }
    }

    pub(crate) fn weights(&self, low: &[E]) -> Vec<E> {
        use rayon::prelude::*;
        crate::support::par::on_large_stacks(|| self.patterns.par_iter().map(|terms| terms.iter().fold(E::ZERO, |s, &(row, v)| s + low[row as usize].scale(v))).collect())
    }
    #[inline]
    pub(crate) fn read(&self, code: u32, rows: &[E], high: &[E], values: &[E]) -> Option<[Fq; 2]> {
        let value = if code < Self::PACKED {
            values[(code & 0xffff) as usize] * high[(code >> 16) as usize]
        } else if code < Self::POS {
            let start = (code & ((1 << Self::OFFSET_BITS) - 1)) as usize;
            let count = ((code - Self::PACKED) >> Self::OFFSET_BITS) as usize;
            #[cfg(target_arch = "x86_64")]
            if count == 0 {
                return Some(self.dense.evaluate(start, rows));
            }
            let terms = &self.terms[start..start + count];
            if count >= 3 {
                return Some(sum_products(terms.iter().map(|&word| {
                    (rows[(word & ((1 << Self::ROW_BITS) - 1)) as usize], self.factors[(word >> Self::ROW_BITS) as usize])
                })));
            }
            let mut sum = E::ZERO;
            for &word in terms {
                let row = rows[(word & ((1 << Self::ROW_BITS) - 1)) as usize];
                sum = match word >> Self::ROW_BITS {
                    0 => sum + row,
                    1 => sum - row,
                    index => sum + row.scale(self.factors[index as usize]),
                };
            }
            sum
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
            ColumnGroups { masks, offsets, patterns: Default::default() }
        }))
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
    pub(crate) fn occupied<'c>(&'c self, private: &'c [Vec<Cell>], b: usize, mut mask: u8) -> impl Iterator<Item = impl ExactSizeIterator<Item = &'c Cell>> {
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
    pub(crate) fn column<'c>(&'c self, private: &'c [Vec<Cell>], b: usize) -> impl Iterator<Item = (usize, impl ExactSizeIterator<Item = &'c Cell>)> {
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

    #[cfg(feature = "compress")]
    #[derive(Clone, Debug)]
    struct RowPatterns {
        column_offsets: Option<alloc::boxed::Box<[u32]>>,
        columns: alloc::boxed::Box<[u32]>,
        offsets: alloc::boxed::Box<[u32]>,
        factors: alloc::boxed::Box<[Fq]>,
    }

    #[cfg(feature = "compress")]
    impl RowPatterns {
        fn compile(cells: &[Cell], starts: &[u32]) -> Option<Self> {
            use std::collections::HashMap;
            if !(1 << 14..=1 << 24).contains(&cells.len()) || starts.len() > cells.len() {
                return None;
            }
            let mut patterns = HashMap::<Vec<Fq>, u32>::new();
            let mut offsets = Vec::with_capacity(starts.len() - 1);
            let mut factors = Vec::new();
            let mut key = Vec::new();
            for range in starts.windows(2) {
                let row = &cells[range[0] as usize..range[1] as usize];
                if row.len() > 2048 {
                    return None;
                }
                if row.is_empty() {
                    offsets.push(0);
                    continue;
                }
                key.clear();
                key.extend(row.iter().map(|c| c.val));
                let offset = if let Some(&index) = patterns.get(key.as_slice()) {
                    index
                } else {
                    if factors.len() + key.len() > 1 << 20 || patterns.len() >= 1 << 17 {
                        return None;
                    }
                    let index = factors.len() as u32;
                    factors.extend_from_slice(&key);
                    patterns.insert(key.clone(), index);
                    index
                };
                offsets.push(offset);
            }
            let mut columns = Vec::new();
            let mut column_offsets = None;
            if cfg!(target_arch = "x86_64") && starts.len() <= cells.len() / 4 {
                let mut indices = Vec::with_capacity(starts.len() - 1);
                let mut last = 0;
                for range in starts.windows(2) {
                    let row = &cells[range[0] as usize..range[1] as usize];
                    if !row.is_empty() && !row.iter().map(|c| c.col).eq(columns[last..].iter().copied()) {
                        last = columns.len();
                        columns.extend(row.iter().map(|c| c.col));
                    }
                    indices.push(last as u32);
                }
                if columns.len() + indices.len() < cells.len() / 2 {
                    column_offsets = Some(indices.into_boxed_slice());
                }
            }
            if column_offsets.is_none() {
                columns.clear();
                columns.extend(cells.iter().map(|cell| cell.col));
            }
            Some(Self { columns: columns.into_boxed_slice(), column_offsets, offsets: offsets.into_boxed_slice(), factors: factors.into_boxed_slice() })
        }
    }

    /// The private cells grouped by row, matrix by matrix, public and built once with the prover's
    /// setup (`LaneSetup`): a row's sums, `M_l z`'s, read its cells in place, so the rows split over
    /// the threads.
    #[derive(Clone, Debug)]
    pub(crate) struct Rows {
        /// Only an unordered matrix needs a permutation into stable row order. For a
        /// row-ordered matrix, the row offsets already index the original cells directly.
        permutations: Vec<Option<Vec<u32>>>,
        #[cfg(feature = "compress")]
        patterns: Vec<std::sync::OnceLock<Option<RowPatterns>>>,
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
            Rows {
                permutations, starts, used, size, boolean_columns: Vec::new(),
                #[cfg(feature = "compress")]
                patterns: (0..private.len()).map(|_| Default::default()).collect(),
            }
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
                let matches = base != 0 && (0..D).all(|slot| {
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

        #[cfg(feature = "compress")]
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn repeated_columns(&self, l: usize) -> bool {
            self.patterns[l].get().and_then(Option::as_ref).is_some_and(|p| p.column_offsets.is_some())
        }

        #[cfg(feature = "compress")]
        pub(crate) fn has_row_patterns(&self, l: usize) -> bool {
            self.patterns[l].get().is_some_and(Option::is_some)
        }

        #[cfg(feature = "compress")]
        pub(crate) fn patterned_rows<'a>(&'a self, private: &[Vec<Cell>], l: usize, start: usize, end: usize) -> Option<impl Iterator<Item = (&'a [u32], &'a [Fq])>> {
            if self.permutations[l].is_some() {
                return None;
            }
            let plan = self.patterns[l].get_or_init(|| RowPatterns::compile(&private[l], &self.starts[l])).as_ref()?;
            let first = start.min(self.size);
            let last = end.min(self.size);
            let ranges = self.starts[l][first..=last].windows(2);
            let columns = plan.column_offsets.as_deref().unwrap_or(&self.starts[l]);
            Some(ranges.zip(&plan.offsets[first..last]).zip(&columns[first..last]).map(|((range, &offset), &start)| {
                let cols = &plan.columns[start as usize..][..(range[1] - range[0]) as usize];
                (cols, &plan.factors[offset as usize..][..cols.len()])
            }))
        }

        #[cfg(feature = "compress")]
        pub(crate) fn ordered_rows<'a>(&'a self, private: &'a [Vec<Cell>], l: usize, start: usize, end: usize) -> Option<impl Iterator<Item = &'a [Cell]>> {
            if self.permutations[l].is_some() {
                return None;
            }
            let starts = &self.starts[l][start.min(self.size)..=end.min(self.size)];
            let cells = &private[l];
            Some(starts.windows(2).map(move |range| &cells[range[0] as usize..range[1] as usize]))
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
    fn packed_columns_match_sparse_sums_and_fall_back_at_the_limits() {
        let mut cells = Vec::new();
        for (col, count) in [(1, 1), (2, 2), (3, 127), (4, 128)] {
            for i in 0..count {
                let val = [Fq::reduce(13), Fq::ONE, -Fq::ONE][i as usize % 3];
                cells.push(Cell { col, row: i * 2, val });
            }
        }
        cells.push(Cell { col: 5, row: 1 << ColumnPatterns::ROW_BITS, val: Fq::reduce(13) });
        let private = [cells];
        let columns = Columns::new(&private, 6);
        let groups = columns.groups(&private).unwrap();
        let plan = columns.patterns(groups, &private);
        let rows = eq_prefix(&[E { re: Fq::reduce(11), im: Fq::reduce(5) }; 8], 256, 1);
        for col in 1..=3 {
            let code = plan.codes[col - 1];
            assert!((ColumnPatterns::PACKED..ColumnPatterns::POS).contains(&code));
            let cells = columns.occupied(&private, col, 1).next().unwrap();
            assert_eq!(plan.read(code, &rows, &[], &[]), Some(column_sum(cells, &rows)));
        }
        assert_eq!(&plan.codes[3..], &[ColumnPatterns::RAW; 2]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dense_columns_share_factors_only_for_consecutive_rows() {
        let mut cells = Vec::new();
        for (col, first) in [(1, 29), (2, 101), (3, 7), (4, 201)] {
            for i in 0..135 {
                let row = first + i + u32::from(col == 3 && i >= 60);
                let val = -Fq::reduce(u64::from(i + 10 + u32::from(col == 4)));
                cells.push(Cell { col, row, val });
            }
        }
        let private = [cells];
        let columns = Columns::new(&private, 5);
        let groups = columns.groups(&private).unwrap();
        let plan = columns.patterns(groups, &private);
        assert_eq!(plan.dense.runs, [(29, 0), (101, 0), (201, 1)]);
        assert_eq!(plan.dense.factors.len(), 2);
        assert_eq!(plan.codes[2], ColumnPatterns::RAW);
        let rows = eq_prefix(&[E { re: Fq::reduce(29), im: -Fq::ONE }; 9], 512, 1);
        for col in [1, 2, 4] {
            let cells = columns.occupied(&private, col, 1).next().unwrap();
            assert_eq!(plan.read(plan.codes[col - 1], &rows, &[], &[]), Some(column_sum(cells, &rows)));
        }
        let mut codes = vec![ColumnPatterns::RAW; 4];
        let tiny = DenseColumns::compile(&columns, groups, &private, &mut codes, 127);
        assert!(tiny.runs.is_empty());
        assert_eq!(codes, [ColumnPatterns::RAW; 4]);
    }

    #[test]
    fn exhausted_factor_table_keeps_original_cells() {
        let count = ColumnPatterns::MAX_FACTORS;
        let private = [(1..count).map(|i| Cell { col: i as u32, row: 0, val: Fq::reduce(i as u64 + 1) }).collect()];
        let columns = Columns::new(&private, count);
        let groups = columns.groups(&private).unwrap();
        let plan = columns.patterns(groups, &private);
        assert_eq!(plan.factors.len(), count);
        assert_eq!(plan.terms.len(), count - 2);
        assert_eq!(plan.codes.last(), Some(&ColumnPatterns::RAW));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn repeated_short_columns_survive_the_factor_table_limit() {
        let base = ColumnPatterns::MAX_FACTORS as u32;
        let mut cells: Vec<_> = (1..base).map(|i| Cell { col: i, row: 0, val: Fq::reduce(u64::from(i) + 1) }).collect();
        for col in base..base + 3 {
            for (row, val) in [(2, -Fq::reduce(717)), (128, Fq::ONE), (179, -Fq::reduce(698))] {
                cells.push(Cell { col, row, val });
            }
        }
        let private = [cells];
        let columns = Columns::new(&private, base as usize + 3);
        let groups = columns.groups(&private).unwrap();
        let plan = columns.patterns(groups, &private);
        let rows = eq_prefix(&[E { re: Fq::reduce(23), im: -Fq::ONE }; 8], 256, 1);
        for col in base as usize..base as usize + 3 {
            let cells = columns.occupied(&private, col, 1).next().unwrap();
            assert_eq!(plan.read(plan.codes[col - 1], &rows, &[], &[]), Some(column_sum(cells, &rows)));
        }
    }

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
                    if let Some(v) = plan.read(code, &rows, &hi, &weights) {
                        assert_eq!(v, [reference.re, reference.im]);
                    }
                }
            }
        }
    }
}
