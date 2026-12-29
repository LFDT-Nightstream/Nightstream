use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{E, Fq};

use super::ProveError;
use crate::backend::{BackendError, Reason, RoundOracle};
use crate::support::sumcheck::{compress, eval};

/// Evaluations at `0..=k` to coefficients: the inverse Vandermonde matrix over F_q, from public
/// constants. Built when the degree changes, at `(k + 1)^2` products and `k + 1` inversions.
/// Negligible next to one round.
pub(crate) struct Interp {
    k: usize,
    /// Row-major `(k+1) × (k+1)`: `coeff_i = Σ_j inv[i][j] · eval_j`.
    inv: Vec<Fq>,
}

impl Interp {
    pub(crate) fn new(k: usize) -> Interp {
        let n = k + 1;
        let mut inv = vec![Fq::ZERO; n * n];
        for j in 0..n {
            // L_j(X) = ∏_{m≠j} (X − m) / ∏_{m≠j} (j − m), expanded low coefficient first.
            let (mut num, mut den) = (vec![Fq::ONE], Fq::ONE);
            for m in (0..n).filter(|&m| m != j) {
                let node = Fq::reduce(m as u64);
                let mut next = vec![Fq::ZERO; num.len() + 1];
                for (i, &c) in num.iter().enumerate() {
                    next[i + 1] += c;
                    next[i] -= c * node;
                }
                num = next;
                den *= Fq::from_i64(j as i64 - m as i64);
            }
            let den = den.inv();
            for (i, &c) in num.iter().enumerate() {
                inv[i * n + j] = c * den;
            }
        }
        Interp { k, inv }
    }
    pub(crate) fn coeffs(&self, evals: &[E]) -> Vec<E> {
        debug_assert_eq!(evals.len(), self.k + 1);
        self.inv.chunks_exact(self.k + 1).map(|row| row.iter().zip(evals).fold(E::ZERO, |a, (&m, &e)| a + e.scale(m))).collect()
    }
}

/// The running state of one prover-side sum-check: the backend's oracle, the interpolation, the
/// claim, and the last round's coefficients (to move the claim to the next challenge).
pub(crate) struct ProverRounds<'a> {
    oracle: Box<dyn RoundOracle + 'a>,
    interp: Interp,
    claim: E,
    last: Vec<E>,
}

impl<'a> ProverRounds<'a> {
    /// Start a sum-check whose claimed sum is `sum` (DR-015's `γ² v_acc`, public).
    pub(crate) fn new(oracle: Box<dyn RoundOracle + 'a>, sum: E) -> ProverRounds<'a> {
        ProverRounds { oracle, interp: Interp::new(0), claim: sum, last: Vec::new() }
    }

    /// One round of degree `degree`, given the previous round's challenge, if any: bind it, ask
    /// the oracle for this round's evaluations, declassify them (they are the message), check
    /// the round sum, interpolate, and return the compressed message.
    ///
    /// A failed sum in round 0 means a witness does not satisfy its relation (the fresh one the
    /// application or the range, the accumulator's its claim rows); in a later round, that the
    /// backend is wrong. Either way no proof is produced.
    pub(crate) fn round(&mut self, prev: Option<E>, degree: usize) -> Result<Vec<E>, ProveError> {
        self.coefficients(prev, degree).map(|coefficients| compress(&coefficients))
    }

    pub(crate) fn coefficients(&mut self, prev: Option<E>, degree: usize) -> Result<Vec<E>, ProveError> {
        if let Some(r) = prev {
            self.oracle.bind(r);
            self.claim = eval(&self.last, r);
        }
        if self.interp.k != degree {
            self.interp = Interp::new(degree);
        }
        let evals = self.oracle.evals(degree)?.declassify(Reason::RoundMessage);
        if evals.len() != degree + 1 {
            return Err(ProveError::Backend(BackendError::WrongLength { what: "round evaluations" }));
        }
        if evals[0] + evals[1] != self.claim {
            return Err(ProveError::RoundSum);
        }
        self.last = self.interp.coeffs(&evals);
        Ok(self.last.clone())
    }
}
