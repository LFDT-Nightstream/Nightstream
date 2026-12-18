//! # One application's parameters on the lane cube (DR-030, sections 1 and 2; `FqCCS.padRows`,
//! `pp_laneFprimeIVC`)
//!
//! [`LaneSetup`] is one application's parameters for v1's step, DR-030's: the step verifier's key,
//! the layout, the matrices without their public cells (`privCCS`), grouped by column, with
//! `compress` their cells in column 0 apart, and the commitment key of `κ × 2^ℓ₁` ring elements.
//! With `prover` it also holds the private cells by row over the lane
//! cube's rows that hold one (`circuit::ccs::Rows`), and the layout's lanes by element ([`Owners`]), which
//! the prover's kernels read. Public data only: the prover's steps and its final check read it,
//! and so does the final check on a public witness.
//!
//! **The rows.** The application comes at its own sizes. Its rows are padded to the lane cube's
//! `64 m` with rows `0 = 0` (`FqCCS.padRows`), `m` the layout's elements, so a CCS of more rows
//! than lanes has no layout.
//!
//! **The pp digest.** A seeded setup's `pgl/pp` is DR-011's digest of the seed, κ, the key's
//! `2^ℓ₁` ring elements, the application's `ccsWords` at its own sizes, before the padding, and
//! the layout's words (Lean's `pp_laneFprimeIVC` on `F'`'s CCS, compiled at `2^(ℓ₀+ℓ₁)` rows, with
//! `spanWords`, and golden's digest of its own 256 rows). So `pgl/pp` fixes the span layout
//! ([`Layout::from_spans`]), its head and every span (DR-030's unit H7b2, Open item 7). A layout
//! given lane by lane has no words, so its pp absorbs none under `pp/layout`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use pgl_arith::D;

#[cfg(feature = "prover")]
use crate::folding::claims::layout::Owners;
use super::{LaneKey, Layout};
#[cfg(feature = "prover")]
use crate::circuit::ccs::Rows;
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::ccs::{Ccs, CcsSummary, Cell, Columns};
use crate::support::commitment::{CommitKey, KeySource, KeySpec, SetupError, pp_digest};
use crate::circuit::ccs::shape::{Profile, StepShape};

/// What a step on the lane cube and its final check read beyond the accumulator (`laneDecide`'s
/// layout, CCS and key, `laneHonestStep`'s too): the verifier key, the layout, the private cells by
/// column and, with `prover`, by row, the layout's lanes by element, the commitment key, the
/// assignment's length and the elements its columns reach. Public data only.
#[derive(Clone, Debug)]
pub struct LaneSetup {
    relation: Arc<LaneRelation>,
    key: CommitKey,
}

/// Immutable circuit data shared by prover and verifier setups derived from one key.
#[derive(Debug)]
struct LaneRelation {
    vk: LaneKey,
    layout: Arc<Layout>,
    private: Vec<Vec<Cell>>,
    columns: Columns,
    #[cfg(feature = "compress")]
    private_rows: usize,
    /// Each matrix's constant-column blocks, which read `u`, for the compression's
    /// `μ_m(0)` (`compress::claim::constant_column`).
    #[cfg(feature = "compress")]
    constant: Vec<crate::compress::claim::ConstantColumn>,
    assignment_len: usize,
    /// The elements an assignment's columns reach on the layout.
    live: usize,
    #[cfg(feature = "compress")]
    direct_fresh: bool,
    #[cfg(feature = "compress")]
    direct_cols: usize,
    #[cfg(feature = "compress")]
    used_rows: usize,
    #[cfg(feature = "compress")]
    lane_ranges: Vec<(usize, usize)>,
    #[cfg(feature = "compress")]
    direct_dag: std::sync::Mutex<Option<Arc<crate::compress::dag::DirectDagPlan>>>,
    #[cfg(feature = "prover")]
    rows: Rows,
    #[cfg(feature = "prover")]
    owners: Owners,
    #[cfg(feature = "prover")]
    power_rows: Option<Vec<bool>>,
}

impl LaneSetup {
    /// The setup of `ccs`, at its own sizes, on `layout` under `profile`: the rows padded to the
    /// layout's `64 m` lanes, the shape of DR-030's step on them, and the key `key`, seeded with its
    /// pp digest computed (DR-011, on the unpadded `ccsWords` and the layout's words) or given with
    /// its pp. The layout has one span a column of the CCS, and a CCS of more rows than lanes is
    /// `SetupError::Layout`.
    pub fn new(ccs: Ccs, layout: Layout, profile: Profile, key: KeySpec) -> Result<LaneSetup, SetupError> {
        Self::new_for_protocol(ccs, layout, profile, key, super::LaneProtocol::V1)
    }

    /// Construct a lane setup and derive its accumulator tag under the selected protocol.
    pub fn new_for_protocol(ccs: Ccs, layout: Layout, profile: Profile, key: KeySpec, protocol: super::LaneProtocol) -> Result<Self, SetupError> {
        Self::build(ccs, Arc::new(layout), profile, key, protocol)
    }

    pub(crate) fn from_assembly(assembly: LaneAssembly, seed: [u8; 32]) -> Self {
        let protocol = assembly.package().protocol();
        let (ccs, layout, profile) = assembly.into_parts();
        Self::build(ccs, layout, profile, KeySpec::Seed(seed), protocol).expect("a package's profile and an assembly's layout make a setup on the lane cube")
    }

    fn build(ccs: Ccs, layout: Arc<Layout>, profile: Profile, key: KeySpec, protocol: super::LaneProtocol) -> Result<LaneSetup, SetupError> {
        let (summary, shape) = lane_shape(&ccs, layout.m(), &profile)?;
        if layout.columns() != 1 << shape.ellz() {
            return Err(SetupError::Layout);
        }
        let (source, pp) = match key {
            KeySpec::Seed(seed) => (KeySource::Seed(seed), pp_digest(&shape, &seed, &ccs, &layout.words())),
            KeySpec::Explicit { rows, pp } => (KeySource::Explicit(rows), pp),
        };
        let key = CommitKey::new(shape.kappa(), shape.m(), source)?;
        let (_, private, assignment_len) = ccs.into_parts();
        let columns = Columns::new(&private, 1 << shape.ellz());
        #[cfg(feature = "compress")]
        let constant = private.iter().map(|matrix| crate::compress::claim::ConstantColumn::new(matrix)).collect();
        let live = layout.elements_of(assignment_len);
        #[cfg(any(feature = "compress", feature = "prover"))]
        let private_rows = private.iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
        #[cfg(feature = "compress")]
        let (direct_fresh, direct_cols, used_rows, lane_ranges) = {
            let public_rows = summary.public_cells().iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
            let used_rows = private_rows.max(public_rows);
            let pub_end = 2 * shape.state_width();
            let max_priv_col = private.iter().flatten().map(|c| c.col as usize).max().unwrap_or(0);
            let direct_cols = assignment_len.max(max_priv_col + 1).min(layout.columns());
            let widths_ok = (1..=pub_end).all(|c| matches!(layout.width(c), 0 | 41))
                && (pub_end + 1..layout.columns()).all(|c| matches!(layout.width(c), 0 | 1 | 41));
            let cells_mapped = private.iter().flatten().all(|c| c.col == 0 || layout.width(c.col as usize) > 0);
            let direct_fresh = shape.b() == 2 && widths_ok && cells_mapped;
            let mut lane_ranges = Vec::new();
            if direct_fresh {
                // DR-034 / `DirectFresh.bool_row_nc`: a CCS row `z[c]*(z[c] - 1) = 0` already constrains `z[c]` to `{-1, 0, 1}`.
                let mut bool_covered = alloc::vec![false; direct_cols];
                if private.len() == 4 && summary.terms() == crate::circuit::ccs::row::terms() && used_rows > 0 {
                    const BAD: u32 = u32::MAX;
                    let mut a_col = alloc::vec![0u32; used_rows];
                    let mut b_col = alloc::vec![0u32; used_rows];
                    let mut b_neg = alloc::vec![false; used_rows];
                    let mut disq = alloc::vec![false; used_rows];
                    for cell in &private[0] {
                        let y = cell.row as usize;
                        if cell.col as usize > pub_end && cell.val == pgl_arith::Fq::ONE && a_col[y] == 0 {
                            a_col[y] = cell.col;
                        } else {
                            a_col[y] = BAD;
                        }
                    }
                    let neg_one = -pgl_arith::Fq::ONE;
                    for cell in &private[1] {
                        let y = cell.row as usize;
                        if cell.col == 0 && cell.val == neg_one && !b_neg[y] {
                            b_neg[y] = true;
                        } else if cell.col as usize > pub_end && cell.val == pgl_arith::Fq::ONE && b_col[y] == 0 {
                            b_col[y] = cell.col;
                        } else {
                            b_col[y] = BAD;
                        }
                    }
                    for cell in private[2].iter().chain(&private[3]).chain(summary.public_cells().iter().flatten()) {
                        disq[cell.row as usize] = true;
                    }
                    for y in 0..used_rows {
                        let c = a_col[y];
                        if !disq[y] && c != 0 && c != BAD && b_col[y] == c && b_neg[y] && (c as usize) < direct_cols {
                            bool_covered[c as usize] = true;
                        }
                    }
                }
                let mut start: Option<usize> = None;
                for (c, &covered) in bool_covered.iter().enumerate().take(direct_cols).skip(pub_end + 1) {
                    if layout.width(c) == 1 && !covered {
                        if start.is_none() {
                            start = Some(c);
                        }
                    } else if let Some(s) = start.take() {
                        lane_ranges.push((s, c));
                    }
                }
                if let Some(s) = start {
                    lane_ranges.push((s, direct_cols));
                }
            }
            (direct_fresh, direct_cols, used_rows, lane_ranges)
        };
        #[cfg(feature = "prover")]
        let (rows, owners, power_rows) = {
            let mut rows = Rows::new(&private, private_rows);
            rows.index_boolean_columns(&private, &summary);
            let public_max = summary.public_cells().iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
            let row_elements = rows.used().max(public_max).div_ceil(D);
            let power_rows = (summary.terms() == crate::circuit::ccs::row::terms()).then(|| {
                let s = crate::circuit::ccs::row::S as usize;
                let mut blocks: Vec<_> = (0..row_elements).map(|p| rows.has_rows(s, p * D, (p + 1) * D)).collect();
                for cell in &summary.public_cells()[s] {
                    blocks[cell.row as usize / D] = true;
                }
                blocks
            });
            (rows, Owners::new(&layout), power_rows)
        };
        #[cfg(feature = "compress")]
        let direct_dag = {
            let plan = if direct_fresh && direct_cols >= 2 {
                let default_cut = direct_cols.next_power_of_two().trailing_zeros().min(15) as usize;
                Some(Arc::new(crate::compress::dag::DirectDagPlan::build(&private, direct_cols, private_rows, default_cut)))
            } else {
                None
            };
            std::sync::Mutex::new(plan)
        };
        let relation = LaneRelation {
            vk: LaneKey::from_shape(shape, summary, pp, protocol),
            layout,
            private,
            columns,
            #[cfg(feature = "compress")]
            private_rows,
            #[cfg(feature = "compress")]
            constant,
            assignment_len,
            live,
            #[cfg(feature = "compress")]
            direct_fresh,
            #[cfg(feature = "compress")]
            direct_cols,
            #[cfg(feature = "compress")]
            used_rows,
            #[cfg(feature = "compress")]
            lane_ranges,
            #[cfg(feature = "compress")]
            direct_dag,
            #[cfg(feature = "prover")]
            rows,
            #[cfg(feature = "prover")]
            owners,
            #[cfg(feature = "prover")]
            power_rows,
        };
        Ok(LaneSetup { relation: Arc::new(relation), key })
    }

    /// The step verifier's key.
    pub fn verifier_key(&self) -> &LaneKey {
        &self.relation.vk
    }
    pub fn layout(&self) -> &Layout {
        &self.relation.layout
    }
    /// How many values an assignment has (the application's columns).
    pub fn assignment_len(&self) -> usize {
        self.relation.assignment_len
    }
    /// The elements an assignment's lanes reach: one past the last that holds a digit of a column
    /// below [`LaneSetup::assignment_len`]. Every honest witness, a fold of encoded assignments, is
    /// zero from here on, so an IVC's final proof carries its witness up to here.
    pub fn live_elements(&self) -> usize {
        self.relation.live
    }
    /// Attach the Akita prover's immutable key words when this setup has the same seed and row count.
    #[cfg(all(feature = "prover", feature = "compress"))]
    pub fn share_commitment_key(&mut self, shared: &crate::SharedCommitmentKey) -> bool {
        self.key.share(shared)
    }

    /// The public columns covered by the attached polynomial and its shared payload in bytes.
    #[cfg(all(feature = "prover", feature = "compress"))]
    pub fn shared_key_coverage(&self) -> Option<crate::SharedKeyCoverage> {
        self.key.coverage(self.relation.live)
    }
    pub(crate) fn key(&self) -> &CommitKey {
        &self.key
    }
    /// `privCCS`: each matrix without its cells in the public columns.
    pub(crate) fn private_matrices(&self) -> &[Vec<Cell>] {
        &self.relation.private
    }
    /// One past the highest private row, including cells in the constant column.
    #[cfg(feature = "compress")]
    pub(crate) fn private_rows(&self) -> usize {
        self.relation.private_rows
    }
    /// The private cells by column.
    pub(crate) fn columns(&self) -> &Columns {
        &self.relation.columns
    }
    /// Each matrix's constant column as aligned row blocks.
    #[cfg(feature = "compress")]
    pub(crate) fn constant_columns(&self) -> &[crate::compress::claim::ConstantColumn] {
        &self.relation.constant
    }
    /// The private cells by row, over the rows up to the last that holds one.
    #[cfg(feature = "prover")]
    pub(crate) fn rows(&self) -> &Rows {
        &self.relation.rows
    }
    /// The layout's lanes by element.
    #[cfg(feature = "prover")]
    pub(crate) fn owners(&self) -> &Owners {
        &self.relation.owners
    }
    /// One past the last row with a cell, private or public: every row `M_l z` is zero from here
    /// on.
    #[cfg(feature = "prover")]
    pub(crate) fn used_rows(&self) -> usize {
        let public = self.relation.vk.summary().public_cells().iter().flatten().map(|c| c.row as usize + 1).max().unwrap_or(0);
        self.relation.rows.used().max(public)
    }

    #[cfg(feature = "prover")]
    pub(crate) fn power_rows(&self) -> Option<&[bool]> {
        self.relation.power_rows.as_deref()
    }

    #[cfg(feature = "compress")]
    pub(crate) fn is_direct_fresh(&self) -> bool {
        self.relation.direct_fresh
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_cols(&self) -> usize {
        self.relation.direct_cols
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_col_vars(&self) -> usize {
        self.relation.direct_cols.max(2).next_power_of_two().trailing_zeros() as usize
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_row_vars(&self) -> usize {
        self.relation.used_rows.max(2).next_power_of_two().trailing_zeros() as usize
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_fresh_rounds(&self) -> usize {
        if self.relation.lane_ranges.is_empty() {
            self.direct_row_vars()
        } else {
            self.direct_col_vars().max(self.direct_row_vars())
        }
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_named_len(&self) -> usize {
        self.relation.vk.shape().s() + usize::from(!self.relation.lane_ranges.is_empty())
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_fresh_degree(&self) -> usize {
        let base = self.relation.vk.shape().degree();
        1 + if self.relation.lane_ranges.is_empty() { base } else { base.max(4) }
    }

    #[cfg(feature = "compress")]
    pub(crate) fn lane_ranges(&self) -> &[(usize, usize)] {
        &self.relation.lane_ranges
    }

    #[cfg(feature = "compress")]
    pub(crate) fn direct_dag(&self, cut_level: usize) -> Arc<crate::compress::dag::DirectDagPlan> {
        let mut guard = self.relation.direct_dag.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(plan) = guard.as_ref()
            && plan.cut_level() == cut_level
        {
            return Arc::clone(plan);
        }
        let plan = Arc::new(crate::compress::dag::DirectDagPlan::build(
            &self.relation.private,
            self.relation.direct_cols,
            self.relation.private_rows,
            cut_level,
        ));
        *guard = Some(Arc::clone(&plan));
        plan
    }

    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn direct_used_rows(&self) -> usize {
        self.relation.used_rows
    }
}

/// The summary of `ccs` with its rows padded to the `64 m` lanes of `m` elements
/// (`FqCCS.padRows`), and the shape of DR-030's step on it under `profile`. A CCS of more rows than
/// lanes is `SetupError::Layout`.
pub(crate) fn lane_shape(ccs: &Ccs, m: usize, profile: &Profile) -> Result<(CcsSummary, StepShape), SetupError> {
    let lanes = m.checked_mul(D).ok_or(SetupError::Layout)?;
    let summary = ccs.summary().clone().pad_rows(lanes).map_err(|_| SetupError::Layout)?;
    let shape = StepShape::new(&summary, profile)?;
    Ok((summary, shape))
}
