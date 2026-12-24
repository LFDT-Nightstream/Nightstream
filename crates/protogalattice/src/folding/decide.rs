//! # The final check on the lane cube, on a public witness (`colDigC`, `laneValC`, `laneRowsC`,
//! `laneDecide`; DR-030, section 2)
//!
//! The opening `A·w = cm`, the equation `Σ_a pow_a(β) · row_a = e` over the two stacked rows
//! `row_a = coord_a(Σ_l G_l · X_l(u, w)) − Ŷ_a` at the carried point `r`, with `G` rebuilt from the
//! accumulator's generators and `X_l(u, w)` the claims of the private matrices on the lane cube at
//! `r` ([`claims`]), and `‖w‖∞ ≤ bound`. The rows are DR-027's (`stackRowsC`) at these
//! multipliers ([`equation_of`]) and the opening is `support::commitment::commit`.
//!
//! A matrix reads a witness through its columns' ring values ([`column_value`]): column `c` is
//! `Σ_i 3^i X^{−t_i} w_{k_i}` over its digits' lanes, so its constant term is `z_c`, and a row is
//! its cells applied to these values (`rowValC_eq_mulVecRing`). The IVC verifier on the lane cube
//! runs this check on the final proof's witness (`crate::lifecycle`, `LaneIVC.verify`).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use pgl_arith::{D, E, Fq, LOG_SLOTS, Ring, Rq};

use crate::folding::claims::reads::stack;
use crate::folding::transcript::schedule::ROWS;
use crate::folding::claims::twist::Multiplier;
use super::{LaneAccInstance, LaneSetup, Layout};
use crate::folding::claims::merged::{row_powers, weighted_sum};
use crate::support::par;
use crate::support::commitment::commit;
use crate::support::sumcheck::eq_table;

/// `colDigC`: column `c`'s ring value, `u` at the constant column and `Σ_i 3^i X^{−t_i} w_{k_i}`
/// over its digits' lanes `(k_i, t_i)` elsewhere. `X^{−t}` is `tw(e_t)`, so the value's constant
/// term is `Σ_i 3^i cf(w_{k_i})_{t_i}`, the column's decoding (`colDigC_eq`). Each digit reads one
/// element, shifted.
pub(crate) fn column_value(layout: &Layout, c: usize, u: &Rq, w: impl Fn(usize) -> Rq) -> Rq {
    if c == 0 {
        return *u;
    }
    let base = Fq::reduce(u64::from(layout.radix()));
    let (mut sum, mut power) = (Rq::ZERO, Fq::ONE);
    for (k, t) in layout.span(c) {
        sum += shift_down(&w(k), t).scale(power);
        power *= base;
    }
    sum
}

/// `X^{−t} · p` in `X^64 + 1`: coefficient `j` is `p_{j+t}`, and `−p_{j+t−64}` past the last. Its
/// constant term is `p_t`.
fn shift_down(p: &Rq, t: usize) -> Rq {
    Rq::from_coeffs(core::array::from_fn(|j| if j + t < D { p.coeff(j + t) } else { -p.coeff(j + t - D) }))
}

/// `laneValC`: the claims of `(u, w)` at `point ∈ E^{ℓ₀+ℓ₁}`, `2(s + 1)` ring elements, claim `l`'s
/// coordinate `a` at `2l + a`. Claim 0 is the witness's at `point_hi`,
/// `Σ_j coord_a(eq(point_hi, j)) · w_j` over the `m` elements. Claim `l + 1` is matrix `l`'s over
/// the lane cube's rows, `Σ_y coord_a(eq(point, y)) · Σ v · col_c` over its private cells
/// `(y, c, v)`, with `col_0 = u`.
///
/// It sums by column, as `ccs::claims` does: claim `(l + 1, a)` is `Σ_c μ_{l,a}(c) · col_c`, with
/// the public weight `μ_{l,a}(c) = Σ coord_a(eq(point, y)) · v` over the cells of matrix `l` in
/// column `c`. `eq(point, y)` is `eq(point_lo, y mod 64) · eq(point_hi, ⌊y / 64⌋)`, from tables of
/// 64 and `m` entries, so no table spans the `64 m` rows. A column's value is computed once, when
/// the column has a cell. `w(j)` gives the witness's element `j`. The elements and the columns
/// are split over `threads`, and the sums do not depend on their order.
pub(crate) fn claims(setup: &LaneSetup, u: &Rq, w: impl Fn(usize) -> Rq + Sync, point: &[E], threads: usize) -> Vec<Rq> {
    let (lo, hi) = point.split_at(LOG_SLOTS);
    let (eq_lo, eq_hi) = (eq_table(lo, 1), eq_table(hi, threads));
    let n = 2 * (setup.private_matrices().len() + 1);
    let zero = || vec![Rq::ZERO; n];
    let add = |a: Vec<Rq>, b: Vec<Rq>| a.into_iter().zip(b).map(|(x, y)| x + y).collect();
    let witness = |o: &mut Vec<Rq>, elements: Range<usize>| {
        for j in elements {
            let wj = w(j);
            for (a, x) in o[..2].iter_mut().enumerate() {
                *x += wj.scale(eq_hi[j].coord(a));
            }
        }
    };
    let matrices = |o: &mut Vec<Rq>, columns: Range<usize>| {
        for c in columns {
            let mut value = None;
            for (l, cells) in setup.columns().column(setup.private_matrices(), c) {
                let mu = cells.fold([Fq::ZERO; 2], |[m0, m1], cell| {
                    let e = eq_lo[cell.row as usize % D] * eq_hi[cell.row as usize / D];
                    [m0 + e.coord(0) * cell.val, m1 + e.coord(1) * cell.val]
                });
                let col = *value.get_or_insert_with(|| column_value(setup.layout(), c, u, &w));
                for (a, m) in mu.iter().enumerate() {
                    o[2 * (l + 1) + a] += col.scale(*m);
                }
            }
        }
    };
    let x = par::split(threads, setup.verifier_key().shape().m(), zero, witness, add);
    add(x, par::split(threads, setup.layout().columns(), zero, matrices, add))
}

/// `Σ_a pow_a(β) · row_a` over the stacked rows of `acc` at the claims `claims` of its witness at
/// its carried point (`laneRowsC`), with the multipliers rebuilt from the generators. The equation
/// holds when it is `e`.
pub(crate) fn equation<T: Ring + From<Rq>>(acc: &LaneAccInstance, claims: &[T]) -> T {
    equation_of(&acc.multipliers(), acc.y(), acc.beta(), claims)
}

/// `Σ_a pow_a(β) · row_a` over the stacked rows `row_a = coord_a(Σ_l G_l · X_l) − Ŷ_a` of an
/// accumulator with multipliers `g`, claim `Ŷ` and `β`, at the claims `X` of its witness, on a
/// secret witness or a public one: DR-027's `stackRowsC`, which `laneRowsC` is at the
/// accumulator's multipliers and the compression's `ClaimCheck` at its named ones.
pub(crate) fn equation_of<T: Ring + From<Rq>>(g: &[Multiplier], y: &[Rq], beta: &[Rq], claims: &[T]) -> T {
    let rows = stack(g, claims);
    let rows: [T; ROWS] = core::array::from_fn(|a| rows[a].clone() - T::from(y[a]));
    weighted_sum(&rows, &row_powers(beta, ROWS))
}

/// `laneDecide` on a public witness, given up to some length and zero after it: the opening, the
/// equation and the norm, each on its own, then all three.
pub(crate) fn lane_decide(setup: &LaneSetup, acc: &LaneAccInstance, w: &[Rq], bound: u64) -> bool {
    let at = |j: usize| w.get(j).copied().unwrap_or(Rq::ZERO);
    let opening = commit(setup.key(), at) == acc.cm();
    let equation = equation(acc, &claims(setup, acc.u(), at, acc.r(), par::threads())) == *acc.e();
    let norm = w.iter().all(|wj| wj.inf_norm() <= bound);
    opening && equation && norm
}
