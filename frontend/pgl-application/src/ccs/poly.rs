//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-ccs/src/poly.rs`
//! (Apache-2.0; see `NOTICE`).

use crate::Fq;

#[derive(Clone, Debug)]
pub struct SparsePoly<F> {
    t: usize,
    terms: Vec<Term<F>>,
}

impl<F> SparsePoly<F> {
    pub fn new(t: usize, terms: Vec<Term<F>>) -> Self {
        Self { t, terms }
    }

    pub fn arity(&self) -> usize {
        self.t
    }

    pub fn terms(&self) -> &[Term<F>] {
        &self.terms
    }
}

#[derive(Clone, Debug)]
pub struct Term<F> {
    pub coeff: F,
    pub exps: Vec<u32>,
}

impl SparsePoly<Fq> {
    /// The polynomial at `x`. Panics unless `x` has `arity()` values.
    pub fn eval(&self, x: &[Fq]) -> Fq {
        assert_eq!(x.len(), self.t);
        let mut acc = Fq::ZERO;
        for term in &self.terms {
            debug_assert_eq!(term.exps.len(), self.t);
            let mut m = term.coeff;
            for (xi, &pow) in x.iter().zip(term.exps.iter()) {
                if pow == 0 {
                    continue;
                }
                let mut p = *xi;
                let mut e = pow - 1;
                while e > 0 {
                    p *= *xi;
                    e -= 1;
                }
                m *= p;
            }
            acc += m;
        }
        acc
    }
}
