//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/sparse.rs`
//! (Apache-2.0; see `NOTICE`), with the matrices the application relations build: compressed
//! sparse columns and the identity. The geometric runs, the verifier-artifact matrices and the
//! prover's factored entries stay with the old prover.

use crate::Fq;
use rayon::prelude::*;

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

impl CscMat<Fq> {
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
                || self.vals[start..end].contains(&Fq::ZERO)
            {
                return false;
            }
        }
        true
    }

    /// The matrix of `nrows` × `ncols` whose entries are the sums of the triplets
    /// `(row, column, value)` at each position. Panics on a triplet outside the matrix or on an
    /// index above `u32::MAX`.
    pub fn from_triplets(mut triplets: Vec<(usize, usize, Fq)>, nrows: usize, ncols: usize) -> Self {
        triplets.retain(|&(_, _, v)| v != Fq::ZERO);
        if rayon::current_num_threads() > 1 && rayon::current_thread_index().is_none() && triplets.len() >= 16_384 {
            triplets.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            triplets.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        }

        let mut entries: Vec<(usize, usize, Fq)> = Vec::with_capacity(triplets.len());
        for (r, c, v) in triplets {
            assert!(r < nrows, "triplet row out of bounds");
            assert!(c < ncols, "triplet col out of bounds");
            if let Some(last) = entries.last_mut()
                && last.0 == r
                && last.1 == c
            {
                last.2 += v;
                if last.2 == Fq::ZERO {
                    entries.pop();
                }
                continue;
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

    /// `y[r] += Σ_c M[r][c]·x[c]` for the rows `r < n_eff`.
    pub fn add_mul_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Fq>,
    {
        debug_assert!(n_eff <= self.nrows, "n_eff must be <= nrows");
        debug_assert!(y.len() >= n_eff, "y.len() must be >= n_eff");
        debug_assert_eq!(x.len(), self.ncols);

        for (c, &xc) in x.iter().enumerate().take(self.ncols) {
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
    Identity { n: usize },
    Csc(CscMat<Ff>),
}

impl<Ff> CcsMatrix<Ff> {
    pub fn rows(&self) -> usize {
        match self {
            CcsMatrix::Identity { n } => *n,
            CcsMatrix::Csc(m) => m.nrows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            CcsMatrix::Identity { n } => *n,
            CcsMatrix::Csc(m) => m.ncols,
        }
    }

    pub fn as_csc(&self) -> Option<&CscMat<Ff>> {
        match self {
            CcsMatrix::Identity { .. } => None,
            CcsMatrix::Csc(m) => Some(m),
        }
    }
}

impl CcsMatrix<Fq> {
    pub fn has_canonical_csc(&self) -> bool {
        match self {
            Self::Identity { n } => *n > 0,
            Self::Csc(csc) => csc.is_canonical(),
        }
    }

    /// `y[r] += Σ_c M[r][c]·x[c]` for the rows `r < n_eff`.
    pub fn add_mul_into<Kf>(&self, x: &[Kf], y: &mut [Kf], n_eff: usize)
    where
        Kf: Copy + core::ops::AddAssign + core::ops::Mul<Output = Kf> + From<Fq>,
    {
        match self {
            CcsMatrix::Identity { n } => {
                debug_assert_eq!(*n, x.len(), "I_n: x must have length n");
                let limit = core::cmp::min(n_eff, core::cmp::min(*n, y.len()));
                y[..limit].iter_mut().zip(x).for_each(|(y, &x)| *y += x);
            }
            CcsMatrix::Csc(m) => m.add_mul_into(x, y, n_eff),
        }
    }
}
