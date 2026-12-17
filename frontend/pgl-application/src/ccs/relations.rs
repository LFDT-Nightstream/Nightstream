//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/relations.rs`
//! (Apache-2.0; see `NOTICE`), with the sparse structure and its row check. The dense and
//! verifier-artifact constructors, the declared domain, the SuperNeo matrix transform and the
//! folding claims stay with the old prover.

use crate::Fq;

use crate::ccs::{
    error::{CcsError, RelationError},
    poly::SparsePoly,
    sparse::CcsMatrix,
};

#[derive(Clone, Debug)]
pub struct CcsStructure<F> {
    matrices: Vec<CcsMatrix<F>>,
    f: SparsePoly<F>,
    n: usize,
    m: usize,
}

impl<F> CcsStructure<F> {
    pub fn matrices(&self) -> &[CcsMatrix<F>] {
        &self.matrices
    }

    pub fn f(&self) -> &SparsePoly<F> {
        &self.f
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn t(&self) -> usize {
        self.matrices.len()
    }
}

impl CcsStructure<Fq> {
    /// The structure of `matrices`, all `n × m` with `n, m > 0` and in canonical CSC form, and of
    /// `f`, whose arity is their count.
    pub fn new_sparse(matrices: Vec<CcsMatrix<Fq>>, f: SparsePoly<Fq>) -> Result<Self, RelationError> {
        if matrices.is_empty() {
            return Err(RelationError::InvalidStructure);
        }
        let n = matrices[0].rows();
        let m = matrices[0].cols();
        for mj in matrices.iter() {
            if mj.rows() != n || mj.cols() != m {
                return Err(RelationError::InvalidStructure);
            }
            if mj.rows() == 0 || mj.cols() == 0 {
                return Err(RelationError::InvalidStructure);
            }
            if !mj.has_canonical_csc() {
                return Err(RelationError::Message(
                    "CCS sparse matrix is not in canonical CSC form".into(),
                ));
            }
        }
        let t = matrices.len();
        if f.arity() != t {
            return Err(RelationError::PolyArity {
                poly_arity: f.arity(),
                t,
            });
        }
        validate_polynomial(&f, t)?;
        Ok(Self { matrices, f, n, m })
    }
}

fn validate_polynomial<F>(polynomial: &SparsePoly<F>, arity: usize) -> Result<(), RelationError> {
    for term in polynomial.terms() {
        if term.exps.len() != arity {
            return Err(RelationError::Message(
                "polynomial term exponent count does not match its arity".into(),
            ));
        }
        if term
            .exps
            .iter()
            .try_fold(0u32, |degree, exponent| degree.checked_add(*exponent))
            .is_none()
        {
            return Err(RelationError::Message(
                "polynomial term total degree exceeds u32".into(),
            ));
        }
    }
    Ok(())
}

/// Check `f(M_1 z, …, M_t z) = 0` in every row for `z = x || w`. Errors with `Len` when `z` has
/// another length than `m`, and with `RowFail` at the first row that fails.
pub fn check_ccs_rowwise_zero(s: &CcsStructure<Fq>, x: &[Fq], w: &[Fq]) -> Result<(), CcsError> {
    if x.len() + w.len() != s.m {
        return Err(CcsError::Len {
            context: "z = x||w length",
            expected: s.m,
            got: x.len() + w.len(),
        });
    }
    let mut z = x.to_vec();
    z.extend_from_slice(w);

    let mut mz: Vec<Vec<Fq>> = Vec::with_capacity(s.t());
    for mj in &s.matrices {
        let mut v = vec![Fq::ZERO; s.n];
        mj.add_mul_into(&z, &mut v, s.n);
        mz.push(v);
    }

    for i in 0..s.n {
        let point: Vec<Fq> = mz.iter().map(|column| column[i]).collect();
        if s.f.eval(&point) != Fq::ZERO {
            return Err(CcsError::RowFail { row: i });
        }
    }
    Ok(())
}
