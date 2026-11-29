use crate::geometric::GeometricRowRun;
use crate::matrix::Mat;
use p3_field::{Field, PrimeCharacteristicRing};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub struct SharedPort {
    pub slot_start: u32,
    pub coefficient_start: u32,
    pub len: u32,
}

#[derive(Clone, Copy)]
pub enum FactoredPorts<'a> {
    Offsets(&'a [usize]),
    Shared {
        ports: &'a [SharedPort],
        entries: usize,
    },
}

#[derive(Clone, Copy)]
pub struct FactoredEntries<'a> {
    pub ports: FactoredPorts<'a>,
    pub slots: &'a [u32],
    pub coefficients: &'a [neo_math::F],
}

impl<'a> FactoredEntries<'a> {
    pub fn entry_count(&self) -> usize {
        match self.ports {
            FactoredPorts::Offsets(_) => self.slots.len(),
            FactoredPorts::Shared { entries, .. } => entries,
        }
    }

    #[inline]
    pub fn port_len(&self, port: usize) -> usize {
        match self.ports {
            FactoredPorts::Offsets(offsets) => offsets[port + 1] - offsets[port],
            FactoredPorts::Shared { ports, .. } => ports[port].len as usize,
        }
    }

    pub fn valid(&self, count: usize) -> bool {
        match self.ports {
            FactoredPorts::Offsets(offsets) => {
                offsets.len().checked_sub(1) == Some(count)
                    && offsets.first() == Some(&0)
                    && offsets.last() == Some(&self.slots.len())
                    && self.slots.len() == self.coefficients.len()
                    && offsets.windows(2).all(|pair| pair[0] <= pair[1])
            }
            FactoredPorts::Shared { ports, entries } => {
                ports.len() == count
                    && ports.iter().try_fold(0usize, |total, p| {
                        let len = p.len as usize;
                        if len > self.slots.len().checked_sub(p.slot_start as usize)?
                            || len
                                > self
                                    .coefficients
                                    .len()
                                    .checked_sub(p.coefficient_start as usize)?
                        {
                            return None;
                        }
                        total.checked_add(len)
                    }) == Some(entries)
            }
        }
    }

    #[inline]
    pub fn port(self, port: usize) -> (&'a [u32], &'a [neo_math::F]) {
        let (a, b, c, d) = self.ports.bounds(port);
        (&self.slots[a..b], &self.coefficients[c..d])
    }
}

impl FactoredPorts<'_> {
    #[inline]
    fn bounds(self, port: usize) -> (usize, usize, usize, usize) {
        match self {
            Self::Offsets(offsets) => {
                let start = offsets[port];
                let end = offsets[port + 1];
                (start, end, start, end)
            }
            Self::Shared { ports, .. } => {
                let p = ports[port];
                let a = p.slot_start as usize;
                let b = p.coefficient_start as usize;
                (a, a + p.len as usize, b, b + p.len as usize)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CscMat<Ff> {
    nrows: usize,
    ncols: usize,
    col_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    vals: Vec<Ff>,
}

impl<Ff> CscMat<Ff> {
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn col_ptr(&self) -> &[u32] {
        &self.col_ptr
    }

    pub fn row_idx(&self) -> &[u32] {
        &self.row_idx
    }

    pub fn vals(&self) -> &[Ff] {
        &self.vals
    }

    #[inline]
    pub fn column_range(&self, column: usize) -> core::ops::Range<usize> {
        self.col_ptr[column] as usize..self.col_ptr[column + 1] as usize
    }

    #[inline]
    pub fn row_index(&self, entry: usize) -> usize {
        self.row_idx[entry] as usize
    }
}

impl<Ff: Field> CscMat<Ff> {
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<u32>,
        row_idx: Vec<u32>,
        vals: Vec<Ff>,
    ) -> Result<Self, crate::RelationError> {
        let matrix = Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            vals,
        };
        if !matrix.is_canonical() {
            return Err(crate::RelationError::Message("CSC matrix is not canonical".into()));
        }
        Ok(matrix)
    }

    fn is_canonical(&self) -> bool {
        if self.col_ptr.len() != self.ncols + 1
            || self.row_idx.len() != self.vals.len()
            || self.col_ptr.first().copied() != Some(0)
            || self.col_ptr.last().copied().map(|value| value as usize) != Some(self.vals.len())
        {
            return false;
        }

        for column in 0..self.ncols {
            let start = self.col_ptr[column] as usize;
            let end = self.col_ptr[column + 1] as usize;
            if start > end || end > self.vals.len() {
                return false;
            }
            let rows = &self.row_idx[start..end];
            if rows.iter().any(|&row| row as usize >= self.nrows)
                || rows.windows(2).any(|pair| pair[0] >= pair[1])
                || self.vals[start..end].contains(&Ff::ZERO)
            {
                return false;
            }
        }
        true
    }
}

impl<Ff: Field + PrimeCharacteristicRing + Copy + Send + Sync> CscMat<Ff> {
    pub fn from_triplets(mut triplets: Vec<(usize, usize, Ff)>, nrows: usize, ncols: usize) -> Self {
        triplets.retain(|&(_, _, v)| v != Ff::ZERO);
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            if rayon::current_num_threads() > 1 && rayon::current_thread_index().is_none() && triplets.len() >= 16_384 {
                triplets.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            } else {
                triplets.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            }
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
        {
            triplets.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        }

        let mut entries: Vec<(usize, usize, Ff)> = Vec::with_capacity(triplets.len());
        for (r, c, v) in triplets {
            assert!(r < nrows, "triplet row out of bounds");
            assert!(c < ncols, "triplet col out of bounds");
            if let Some(last) = entries.last_mut() {
                if last.0 == r && last.1 == c {
                    last.2 += v;
                    if last.2 == Ff::ZERO {
                        entries.pop();
                    }
                    continue;
                }
            }
            entries.push((r, c, v));
        }

        let mut col_counts = vec![0usize; ncols];
        let mut row_idx = Vec::with_capacity(entries.len());
        let mut vals = Vec::with_capacity(entries.len());
        for (r, c, v) in entries {
            col_counts[c] += 1;
            row_idx.push(r);
            vals.push(v);
        }

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        col_ptr.push(0);
        for c in 0..ncols {
            col_ptr.push(col_ptr[c] + col_counts[c]);
        }

        Self {
            nrows,
            ncols,
            col_ptr: compact_csc_indices(col_ptr, "column pointer"),
            row_idx: compact_csc_indices(row_idx, "row index"),
            vals,
        }
    }

    pub fn from_counted_triplets(triplets: Vec<(usize, usize, Ff)>, nrows: usize, ncols: usize) -> Self {
        let mut column_counts = vec![0usize; ncols];
        let mut nonzero_count = 0usize;
        for &(row, column, value) in &triplets {
            assert!(row < nrows, "triplet row out of bounds");
            assert!(column < ncols, "triplet col out of bounds");
            if value != Ff::ZERO {
                column_counts[column] += 1;
                nonzero_count += 1;
            }
        }

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        col_ptr.push(0);
        for count in column_counts {
            col_ptr.push(col_ptr.last().copied().expect("CSC pointer") + count);
        }
        let mut next = col_ptr[..ncols].to_vec();
        let mut entries = vec![(0usize, Ff::ZERO); nonzero_count];
        for (row, column, value) in triplets {
            if value == Ff::ZERO {
                continue;
            }
            let index = next[column];
            entries[index] = (row, value);
            next[column] += 1;
        }
        for column in 0..ncols {
            entries[col_ptr[column]..col_ptr[column + 1]].sort_unstable_by_key(|&(row, _)| row);
        }

        let mut write = 0usize;
        for column in 0..ncols {
            let read_start = col_ptr[column];
            let read_end = col_ptr[column + 1];
            col_ptr[column] = write;
            let mut read = read_start;
            while read < read_end {
                let row = entries[read].0;
                let mut value = entries[read].1;
                read += 1;
                while read < read_end && entries[read].0 == row {
                    value += entries[read].1;
                    read += 1;
                }
                if value != Ff::ZERO {
                    entries[write] = (row, value);
                    write += 1;
                }
            }
        }
        col_ptr[ncols] = write;
        entries.truncate(write);
        let (row_idx, vals) = entries.into_iter().unzip();

        Self {
            nrows,
            ncols,
            col_ptr: compact_csc_indices(col_ptr, "column pointer"),
            row_idx: compact_csc_indices(row_idx, "row index"),
            vals,
        }
    }

    pub fn from_triplets_and_geometric_runs(
        triplets: Vec<(usize, usize, Ff)>,
        runs: &[GeometricRowRun<Ff>],
        nrows: usize,
        ncols: usize,
    ) -> Self {
        let mut column_counts = vec![0usize; ncols];
        let mut nonzero_count = 0usize;
        for &(row, column, value) in &triplets {
            assert!(row < nrows, "triplet row out of bounds");
            assert!(column < ncols, "triplet col out of bounds");
            if value != Ff::ZERO {
                column_counts[column] += 1;
                nonzero_count += 1;
            }
        }
        for run in runs {
            assert!(run.validate_shape(nrows, ncols), "geometric run out of bounds");
            run.for_each_term(|_, column, _| {
                column_counts[column] += 1;
                nonzero_count += 1;
            });
        }

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        col_ptr.push(0);
        for count in column_counts {
            col_ptr.push(col_ptr.last().copied().expect("CSC pointer") + count);
        }
        let mut next = col_ptr[..ncols].to_vec();
        let mut entries = vec![(0usize, Ff::ZERO); nonzero_count];
        for (row, column, value) in triplets {
            if value == Ff::ZERO {
                continue;
            }
            let index = next[column];
            entries[index] = (row, value);
            next[column] += 1;
        }
        for run in runs {
            run.for_each_term(|row, column, value| {
                let index = next[column];
                entries[index] = (row, value);
                next[column] += 1;
            });
        }
        for column in 0..ncols {
            entries[col_ptr[column]..col_ptr[column + 1]].sort_unstable_by_key(|&(row, _)| row);
        }

        let mut write = 0usize;
        for column in 0..ncols {
            let read_start = col_ptr[column];
            let read_end = col_ptr[column + 1];
            col_ptr[column] = write;
            let mut read = read_start;
            while read < read_end {
                let row = entries[read].0;
                let mut value = entries[read].1;
                read += 1;
                while read < read_end && entries[read].0 == row {
                    value += entries[read].1;
                    read += 1;
                }
                if value != Ff::ZERO {
                    entries[write] = (row, value);
                    write += 1;
                }
            }
        }
        col_ptr[ncols] = write;
        entries.truncate(write);
        let (row_idx, vals) = entries.into_iter().unzip();
        Self {
            nrows,
            ncols,
            col_ptr: compact_csc_indices(col_ptr, "column pointer"),
            row_idx: compact_csc_indices(row_idx, "row index"),
            vals,
        }
    }

    pub fn from_dense_row_major(a: &Mat<Ff>) -> Self {
        let (nrows, ncols) = (a.rows(), a.cols());

        let (col_counts, triplets): (Vec<usize>, Vec<(usize, usize, Ff)>) = {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
            {
                (0..nrows)
                    .into_par_iter()
                    .fold(
                        || (vec![0usize; ncols], Vec::<(usize, usize, Ff)>::new()),
                        |(mut col_counts, mut triplets), r| {
                            let row = a.row(r);
                            for (c, &v) in row.iter().enumerate() {
                                if v != Ff::ZERO {
                                    col_counts[c] += 1;
                                    triplets.push((r, c, v));
                                }
                            }
                            (col_counts, triplets)
                        },
                    )
                    .reduce(
                        || (vec![0usize; ncols], Vec::<(usize, usize, Ff)>::new()),
                        |(mut a_counts, mut a_trips), (b_counts, mut b_trips)| {
                            for c in 0..ncols {
                                a_counts[c] += b_counts[c];
                            }
                            a_trips.reserve(b_trips.len());
                            a_trips.append(&mut b_trips);
                            (a_counts, a_trips)
                        },
                    )
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "wasm-threads")))]
            {
                let mut col_counts = vec![0usize; ncols];
                let mut triplets = Vec::<(usize, usize, Ff)>::new();
                for r in 0..nrows {
                    let row = a.row(r);
                    for (c, &v) in row.iter().enumerate() {
                        if v != Ff::ZERO {
                            col_counts[c] += 1;
                            triplets.push((r, c, v));
                        }
                    }
                }
                (col_counts, triplets)
            }
        };

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        col_ptr.push(0);
        for c in 0..ncols {
            col_ptr.push(col_ptr[c] + col_counts[c]);
        }

        let nnz = col_ptr[ncols];
        let mut row_idx = vec![0usize; nnz];
        let mut vals = vec![Ff::ZERO; nnz];

        let mut next = col_ptr.clone();
        for (r, c, v) in triplets {
            let k = next[c];
            row_idx[k] = r;
            vals[k] = v;
            next[c] += 1;
        }

        Self {
            nrows,
            ncols,
            col_ptr: compact_csc_indices(col_ptr, "column pointer"),
            row_idx: compact_csc_indices(row_idx, "row index"),
            vals,
        }
    }

    pub fn add_mul_transpose_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Ff>,
    {
        debug_assert!(n_eff <= self.nrows, "n_eff must be <= nrows");
        debug_assert!(x.len() >= n_eff, "x.len() must be >= n_eff");
        debug_assert_eq!(y.len(), self.ncols);

        for c in 0..self.ncols {
            for k in self.column_range(c) {
                let r = self.row_index(k);
                if r < n_eff {
                    y[c] += Kf::from(self.vals[k]) * x[r];
                }
            }
        }
    }

    pub fn add_mul_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Ff>,
    {
        debug_assert!(n_eff <= self.nrows, "n_eff must be <= nrows");
        debug_assert!(y.len() >= n_eff, "y.len() must be >= n_eff");
        debug_assert_eq!(x.len(), self.ncols);

        for c in 0..self.ncols {
            let xc = x[c];
            for k in self.column_range(c) {
                let r = self.row_index(k);
                if r < n_eff {
                    y[r] += Kf::from(self.vals[k]) * xc;
                }
            }
        }
    }
}

fn compact_csc_indices(indices: Vec<usize>, kind: &str) -> Vec<u32> {
    indices
        .into_iter()
        .map(|index| u32::try_from(index).unwrap_or_else(|_| panic!("CSC {kind} exceeds u32: {index}")))
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CcsMatrix<Ff> {
    Identity {
        n: usize,
    },
    Csc(CscMat<Ff>),
    CscWithGeometricRuns {
        csc: CscMat<Ff>,
        geometric_runs: Vec<GeometricRowRun<Ff>>,
    },
    VerifierArtifact {
        rows: usize,
        cols: usize,
    },
}

impl<Ff> CcsMatrix<Ff> {
    pub fn csc_with_geometric_runs(
        csc: CscMat<Ff>,
        mut geometric_runs: Vec<GeometricRowRun<Ff>>,
    ) -> Result<Self, String> {
        if geometric_runs.is_empty() {
            return Ok(Self::Csc(csc));
        }
        for (index, run) in geometric_runs.iter().enumerate() {
            if !run.validate_shape(csc.nrows, csc.ncols) {
                return Err(format!(
                    "geometric row run {index} lies outside {}x{} matrix",
                    csc.nrows, csc.ncols
                ));
            }
        }
        geometric_runs.sort_unstable_by_key(|run| (run.row(), run.column_start(), run.len()));
        Ok(Self::CscWithGeometricRuns { csc, geometric_runs })
    }

    pub fn rows(&self) -> usize {
        match self {
            CcsMatrix::Identity { n } => *n,
            CcsMatrix::Csc(m) => m.nrows,
            CcsMatrix::CscWithGeometricRuns { csc, .. } => csc.nrows,
            CcsMatrix::VerifierArtifact { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            CcsMatrix::Identity { n } => *n,
            CcsMatrix::Csc(m) => m.ncols,
            CcsMatrix::CscWithGeometricRuns { csc, .. } => csc.ncols,
            CcsMatrix::VerifierArtifact { cols, .. } => *cols,
        }
    }

    pub fn as_csc(&self) -> Option<&CscMat<Ff>> {
        match self {
            CcsMatrix::Identity { .. } => None,
            CcsMatrix::Csc(m) => Some(m),
            CcsMatrix::CscWithGeometricRuns { .. } | CcsMatrix::VerifierArtifact { .. } => None,
        }
    }

    pub fn sparse_component(&self) -> Option<&CscMat<Ff>> {
        match self {
            CcsMatrix::Identity { .. } => None,
            CcsMatrix::Csc(csc) | CcsMatrix::CscWithGeometricRuns { csc, .. } => Some(csc),
            CcsMatrix::VerifierArtifact { .. } => None,
        }
    }

    pub fn geometric_runs(&self) -> &[GeometricRowRun<Ff>] {
        match self {
            CcsMatrix::CscWithGeometricRuns { geometric_runs, .. } => geometric_runs,
            CcsMatrix::Identity { .. } | CcsMatrix::Csc(_) | CcsMatrix::VerifierArtifact { .. } => &[],
        }
    }
}

impl<Ff: Field> CcsMatrix<Ff> {
    pub fn has_canonical_csc(&self) -> bool {
        match self {
            Self::Identity { n } => *n > 0,
            Self::Csc(csc) | Self::CscWithGeometricRuns { csc, .. } => csc.is_canonical(),
            Self::VerifierArtifact { .. } => false,
        }
    }
}

impl<Ff> CcsMatrix<Ff>
where
    Ff: PrimeCharacteristicRing + Copy + Eq,
{
    pub fn is_identity(&self) -> bool {
        match self {
            CcsMatrix::Identity { .. } => true,
            CcsMatrix::Csc(m) => {
                if m.nrows != m.ncols {
                    return false;
                }
                for col in 0..m.ncols {
                    let range = m.column_range(col);
                    if range.end != range.start + 1 {
                        return false;
                    }
                    let k = range.start;
                    if m.row_index(k) != col {
                        return false;
                    }
                    if m.vals[k] != Ff::ONE {
                        return false;
                    }
                }
                true
            }
            CcsMatrix::CscWithGeometricRuns { .. } => false,
            CcsMatrix::VerifierArtifact { .. } => false,
        }
    }
}

impl<Ff: Field + PrimeCharacteristicRing + Copy + Send + Sync> CcsMatrix<Ff> {
    pub fn materialize_row(&self, row: usize) -> Option<Vec<(usize, Ff)>> {
        if row >= self.rows() {
            return None;
        }
        let mut terms = BTreeMap::<usize, Ff>::new();
        match self {
            CcsMatrix::Identity { .. } => accumulate_row_term(&mut terms, row, Ff::ONE),
            CcsMatrix::Csc(csc) => accumulate_csc_row(&mut terms, csc, row),
            CcsMatrix::CscWithGeometricRuns { csc, geometric_runs } => {
                accumulate_csc_row(&mut terms, csc, row);
                for run in geometric_runs.iter().filter(|run| run.row() == row) {
                    run.for_each_term(|_, column, coefficient| {
                        accumulate_row_term(&mut terms, column, coefficient);
                    });
                }
            }
            CcsMatrix::VerifierArtifact { .. } => {
                panic!("raw row materialization is unavailable for a verifier-artifact matrix")
            }
        }
        Some(
            terms
                .into_iter()
                .filter(|(_, coefficient)| *coefficient != Ff::ZERO)
                .collect(),
        )
    }

    pub fn add_mul_transpose_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Ff>,
    {
        match self {
            CcsMatrix::Identity { n } => {
                debug_assert_eq!(*n, y.len(), "I_n: y must have length n");
                let limit = core::cmp::min(n_eff, core::cmp::min(*n, x.len()));
                for i in 0..limit {
                    y[i] += x[i];
                }
            }
            CcsMatrix::Csc(m) => m.add_mul_transpose_into(x, y, n_eff),
            CcsMatrix::CscWithGeometricRuns { csc, geometric_runs } => {
                csc.add_mul_transpose_into(x, y, n_eff);
                for run in geometric_runs {
                    run.add_mul_transpose_into(x, y, n_eff);
                }
            }
            CcsMatrix::VerifierArtifact { .. } => {
                panic!("raw transpose multiplication is unavailable for a verifier-artifact matrix")
            }
        }
    }

    pub fn add_mul_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Ff>,
    {
        match self {
            CcsMatrix::Identity { n } => {
                debug_assert_eq!(*n, x.len(), "I_n: x must have length n");
                let limit = core::cmp::min(n_eff, core::cmp::min(*n, y.len()));
                for i in 0..limit {
                    y[i] += x[i];
                }
            }
            CcsMatrix::Csc(m) => m.add_mul_into(x, y, n_eff),
            CcsMatrix::CscWithGeometricRuns { csc, geometric_runs } => {
                csc.add_mul_into(x, y, n_eff);
                for run in geometric_runs {
                    run.add_mul_into(x, y, n_eff);
                }
            }
            CcsMatrix::VerifierArtifact { .. } => {
                panic!("raw multiplication is unavailable for a verifier-artifact matrix")
            }
        }
    }
}

fn accumulate_row_term<Ff>(terms: &mut BTreeMap<usize, Ff>, column: usize, coefficient: Ff)
where
    Ff: Field + PrimeCharacteristicRing + Copy,
{
    if coefficient != Ff::ZERO {
        *terms.entry(column).or_insert(Ff::ZERO) += coefficient;
    }
}

fn accumulate_csc_row<Ff>(terms: &mut BTreeMap<usize, Ff>, csc: &CscMat<Ff>, row: usize)
where
    Ff: Field + PrimeCharacteristicRing + Copy,
{
    for (entry, &candidate_row) in csc.row_idx.iter().enumerate() {
        if candidate_row as usize != row {
            continue;
        }
        let pointer = csc
            .col_ptr
            .partition_point(|&start| start as usize <= entry);
        let column = pointer
            .checked_sub(1)
            .filter(|&column| column < csc.ncols)
            .expect("well-formed CSC entry must have one owning column");
        accumulate_row_term(terms, column, csc.vals[entry]);
    }
}
