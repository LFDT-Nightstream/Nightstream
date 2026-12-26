//! # The accumulator's terms in the coefficient rounds
//!
//! Summed over the positions, the accumulator's terms are products of tables of the 64 slots
//! alone. The witness claim's are `K̃_{0,a} · X̃_{0,a}`, `X_{0,a}` the carried claim at `r`. Since
//! `e_a(t + 64p) = coord_a(eq(r_lo, t) · eq(r_hi, p))` splits as `Σ L_b(t) H_{b'}(p)`, the matrix
//! claims' are `Σ L̃_b · Ũ'_{a,b'}` with `U'_{a,b'}(t) = Σ_p H_{b'}(p) U_a(t + 64p)`.

use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use crate::folding::claims::merged::prover::{halve, k_table};
use crate::folding::transcript::schedule::ROWS;
use crate::support::backend::{Secret, SecretVec};
use crate::support::sumcheck::{eq_table, fold_table};

/// One term `coef · Σ P̃ · S̃` over the slots left, `P` public and `S` secret, each halved a
/// coefficient bit at a time.
struct Slots {
    public: Vec<E>,
    secret: SecretVec<E>,
    coef: E,
}

/// The witness claim's two terms `K_{0,a} · X_{0,a}`, then the matrix claims' four `L_b · U'_{a,b'}`:
/// `(L_0, U'_{0,0}, 1)`, `(L_1, U'_{0,1}, 2)`, `(L_0, U'_{1,1}, 1)`, `(L_1, U'_{1,0}, 1)`.
pub(crate) struct SlotTerms(Vec<Slots>);

impl SlotTerms {
    /// The terms at `β_lo`, from the accumulator's `r_lo`, weights and carried claims, and its
    /// rows' sums `reads`, `[U'_{0,0}, U'_{0,1}, U'_{1,0}, U'_{1,1}]`.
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

    /// Add `scale` times the current round's polynomial at `X = 0, 1, …` to `out`, three sums a
    /// slot pair.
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

    /// Once every slot bit is bound at `ρ_lo`, the scales of `w̃₀`, `Ũ_0` and `Ũ_1` in `T_+` and in
    /// `T_−`.
    ///
    /// The accumulator's term reads `K_{0,a}(ρ_lo) w̃₀ H_a + Ũ_0 ẽ_0 + Ũ_1 ẽ_1`, with
    /// `ẽ_0(ρ_lo, ·) = L̃_0 H_0 + 2 L̃_1 H_1`, `ẽ_1(ρ_lo, ·) = L̃_0 H_1 + L̃_1 H_0`, `L̃_b` the bound slot
    /// tables and `H_a` the coordinates of `E = eq(r_hi, ·)`. It is `S_0 H_0 + S_1 H_1` with
    /// `S_0 = K_{0,0} w̃₀ + L̃_0 Ũ_0 + L̃_1 Ũ_1` and `S_1 = K_{0,1} w̃₀ + 2 L̃_1 Ũ_0 + L̃_0 Ũ_1`. The
    /// conjugate of `E` is `Ē = eq(r̄_hi, ·)`, so `H_0 = (E + Ē)/2` and `H_1 = u(E − Ē)/4`, and the
    /// term is `T_+ E + T_− Ē` with `T_± = S_0/2 ± u S_1/4`. Each is linear in the tables and the
    /// bind is linear, so every round's values are the same.
    pub(crate) fn position_scales(&self) -> [[E; 3]; 2] {
        let bound = |i: usize| self.0[i].public[0];
        let (k, l) = ([bound(0), bound(1)], [bound(2), bound(3)]);
        let two = E::from_base(Fq::reduce(2));
        let (half, quarter_u) = (E::from_base(Fq::reduce(2).inv()), E { re: Fq::ZERO, im: Fq::reduce(4).inv() });
        let (s0, s1) = ([k[0], l[0], l[1]], [k[1], two * l[1], l[0]]);
        [core::array::from_fn(|i| s0[i] * half + s1[i] * quarter_u), core::array::from_fn(|i| s0[i] * half - s1[i] * quarter_u)]
    }
}
