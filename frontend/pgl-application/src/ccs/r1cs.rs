//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/r1cs.rs`
//! (Apache-2.0; see `NOTICE`).

use crate::Fq;

use crate::ccs::{
    error::RelationError,
    poly::{SparsePoly, Term},
    relations::CcsStructure,
    sparse::CcsMatrix,
};

/// The CCS of the R1CS `A z ∘ B z = C z`: the three matrices and `X0·X1 − X2`.
pub fn sparse_r1cs_to_ccs(
    a: CcsMatrix<Fq>,
    b: CcsMatrix<Fq>,
    c: CcsMatrix<Fq>,
) -> Result<CcsStructure<Fq>, RelationError> {
    if a.rows() != b.rows() || a.rows() != c.rows() || a.cols() != b.cols() || a.cols() != c.cols() {
        return Err(RelationError::InvalidStructure);
    }

    let base_terms = vec![
        Term {
            coeff: Fq::ONE,
            exps: vec![1, 1, 0],
        },
        Term {
            coeff: -Fq::ONE,
            exps: vec![0, 0, 1],
        },
    ];
    let f_base = SparsePoly::new(3, base_terms);

    CcsStructure::new_sparse(vec![a, b, c], f_base)
}
