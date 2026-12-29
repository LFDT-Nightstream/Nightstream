use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use crate::backend::merged::{halve, k_table};
use crate::folding::transcript::schedule::ROWS;
use crate::backend::{Secret, SecretVec};
use crate::support::sumcheck::{eq_table, fold_table};

struct Slots {
    public: Vec<E>,
    secret: SecretVec<E>,
    coef: E,
}

pub(crate) struct SlotTerms(Vec<Slots>);

impl SlotTerms {
    pub(crate) fn new(r_lo: &[E], beta_lo: &[E], weights: &[Rq], claims: &[Secret<Rq>], reads: [SecretVec<E>; 4]) -> SlotTerms {
        let eq_r_lo = eq_table(r_lo, 1);
        let lo = |a: usize| -> Vec<E> { eq_r_lo.iter().map(|x| E::from_base(x.coord(a))).collect() };
        let claim = |a: usize| -> SecretVec<E> { (0..D).map(|t| Secret::<E>::from_base(claims[a].coeff(t))).collect() };
        let two = E::from_base(Fq::reduce(2));
        let mut slots: Vec<Slots> = (0..ROWS).map(|a| Slots { public: k_table(&weights[a], beta_lo), secret: claim(a), coef: E::ONE }).collect();
        let [u00, u01, u10, u11] = reads;
        for (lb, secret, coef) in [(0, u00, E::ONE), (1, u01, two), (0, u11, E::ONE), (1, u10, E::ONE)] {
            slots.push(Slots { public: lo(lb), secret, coef });
        }
        SlotTerms(slots)
    }

    pub(crate) fn add_to(&self, out: &mut [Secret<E>], scale: E) {
        for term in &self.0 {
            let (mut s0, mut s1, mut s2) = (Secret::new(E::ZERO), Secret::new(E::ZERO), Secret::new(E::ZERO));
            for (p, s) in term.public.as_chunks::<2>().0.iter().zip(term.secret.as_chunks::<2>().0) {
                s0 = s0 + s[0] * p[0];
                s1 = s1 + s[1] * p[1];
                s2 = s2 + (s[1] - s[0]) * (p[1] - p[0]);
            }
            for (x, o) in out.iter_mut().enumerate() {
                let x = E::from_base(Fq::reduce(x as u64));
                *o = *o + (s0 * (E::ONE - x) + s1 * x + s2 * (x * x - x)) * (term.coef * scale);
            }
        }
    }

    pub(crate) fn bind(&mut self, r: E) {
        for term in &mut self.0 {
            halve(&mut term.public, r);
            let half = fold_table(&mut term.secret, &Secret::new(r));
            term.secret.truncate(half);
        }
    }

    pub(crate) fn position_scales(&self) -> [[E; 3]; 2] {
        let bound = |i: usize| self.0[i].public[0];
        let (k, l) = ([bound(0), bound(1)], [bound(2), bound(3)]);
        let two = E::from_base(Fq::reduce(2));
        let (half, quarter_u) = (E::from_base(Fq::reduce(2).inv()), E { re: Fq::ZERO, im: Fq::reduce(4).inv() });
        let (s0, s1) = ([k[0], l[0], l[1]], [k[1], two * l[1], l[0]]);
        [core::array::from_fn(|i| s0[i] * half + s1[i] * quarter_u), core::array::from_fn(|i| s0[i] * half - s1[i] * quarter_u)]
    }
}
