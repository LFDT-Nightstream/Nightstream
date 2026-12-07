//! # The position rounds' tables (`folding::claims::merged::prover::position_evals`)
//!
//! Every table has an entry a position: each element's entry at `ρ_lo`, the secret ones to the
//! positions that hold a live entry and `M_l z` to those with a row. The accumulator's term reads
//! the secret `T_±` with the public `eq(r_hi, ·)` and its conjugate, and the range term
//! `eq(·, α_hi)`: three eq tables, which each round makes on the kept positions from its
//! coordinates left, the bound ones a factor (`support::sumcheck::eq_prefix`). No table spans the `2^ℓ₁`
//! positions.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::E;

use crate::support::backend::SecretVec;
use crate::folding::claims::merged::prover::{Power, PositionView, bind_positions, position_evals};
use crate::support::sumcheck::eq_prefix;

/// The position rounds' tables (`folding::claims::merged::prover::position_evals`): the secret `w̃₁`, `T_+`, `T_−` and
/// `M_l z` at `ρ_lo`, to the positions that hold a live entry ([`Coefficients::positions`](super::coefficients::Coefficients::positions)), and
/// three public eq tables, `eq(·, α_hi)`, `E = eq(r_hi, ·)` and `Ē = eq(r̄_hi, ·)`, `r̄` the
/// conjugate. A position bit's bind leaves an eq table its bound coordinate's factor
/// `eq(ρ_j, a_j)` times the eq table of the coordinates after it, so each is kept as its point and
/// the product of the bound factors, and each round makes the tables of the coordinates left on
/// the live positions alone (`eq_prefix`). The factors scale `eq_lo`, already `eq(α_lo, ρ_lo)`,
/// and the claims' scalars, so no public table spans the `2^ℓ₁` positions.
pub(super) struct Positions {
    pub(super) power_rows: Option<Vec<bool>>,
    pub(super) f: Vec<Power>,
    pub(super) b: usize,
    pub(super) gamma: E,
    pub(super) threads: usize,
    /// `α_hi`, `r_hi` and `r̄_hi`, bound up to `bound`.
    pub(super) points: [Vec<E>; 3],
    pub(super) bound: usize,
    /// Their tables' bound factors, the first times `eq(α_lo, ρ_lo)`.
    pub(super) scale: [E; 3],
    pub(super) cube: Vec<SecretVec<E>>,
    pub(super) ccs: Vec<SecretVec<E>>,
}

impl Positions {
    /// A position bit's round (`position_evals`): `w̃₁` and `M_l z` with `eq(·, α_hi)`, and the
    /// accumulator's term as `T_+` with `E` and `T_−` with `Ē`, each eq table made on the kept
    /// positions from the coordinates left and scaled by its bound factor.
    pub(super) fn evals(&self, points: usize) -> SecretVec<E> {
        let n = self.cube[0].len();
        let equality = |index: usize| eq_prefix(&self.points[index][self.bound..], n, self.threads);
        let alpha = self.points[0][self.bound];
        let eq_tail = eq_prefix(&self.points[0][self.bound + 1..], n / 2, self.threads);
        let (e, e_bar);
        let claims = if self.cube.len() == 1 {
            Vec::new()
        } else {
            (e, e_bar) = (equality(1), equality(2));
            vec![(&self.cube[1][..], &e[..], self.scale[1]), (&self.cube[2][..], &e_bar[..], self.scale[2])]
        };
        let view = PositionView { f: &self.f, b: self.b, gamma: self.gamma, threads: self.threads, eq_lo: self.scale[0], alpha, eq_tail: &eq_tail, w: &self.cube[0], ccs: &self.ccs, claims };
        position_evals(&view, points, self.power_rows.as_deref())
    }

    /// Fix the current position bit to `r`: the secret tables halve (`bind_positions`), and each eq
    /// table's factor takes `eq(r, a)` of its next coordinate `a`.
    pub(super) fn bind(&mut self, r: E) {
        let positions = 1 << (self.points[0].len() - self.bound - 1);
        bind_positions(self.threads, r, positions, self.cube.iter_mut().chain(&mut self.ccs), core::iter::empty());
        if let Some(rows) = &mut self.power_rows {
            let half = rows.len().div_ceil(2);
            for y in 0..half {
                rows[y] = rows[2*y] || rows.get(2*y + 1).copied().unwrap_or(false);
            }
            rows.truncate(half);
        }
        for (p, s) in self.points.iter().zip(&mut self.scale) {
            let a = p[self.bound];
            *s *= r * a + (E::ONE - r) * (E::ONE - a);
        }
        self.bound += 1;
    }
}
