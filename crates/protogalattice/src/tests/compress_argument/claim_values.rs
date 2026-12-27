//! The named values and the carried claims are the witness's claims, with column 0's term apart.

use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use super::{Rng, fixture, honest, replayed};
use crate::support::backend::{Cpu, Reason};
use crate::circuit::ccs::Cell;
use crate::compress::key::LANE_VARS;
use crate::compress::ring::{conjugate, multiply};
use crate::compress::weights::equality;
use crate::compress::{self, claim};
use crate::folding::claims;
use crate::support::sumcheck::eq_at;

/// The named values are the lane cube's claims at each claim's point: `Eval_K` is
/// `conjugate(eq(r_lo, ·))` times the witness claim at `r_hi`, so its lane 0 is the multilinear
/// extension of the witness's cells `64 j + h` at the point (`mul_conjugate_zero`), and each
/// `Eval_A` with column 0's term added is the matrix claim of `(u, w)`, `u = 1` for a fresh claim.
/// A running claim's pass `ClaimCheck` with the scalar `g` on `Eval_K`, and with the
/// accumulator's `G_0` in its place they do not. A fresh claim's give its fresh sum-check's final
/// value (`FreshCheck`).
#[test]
fn the_named_values_are_the_claims_and_pass_their_checks() {
    let f = fixture();
    let which = [0, 1];
    let runs = f.runs(&which);
    let (_, _, drawn) = replayed(&runs, honest());
    let cpu = Cpu::default();
    let fresh_witness = |toy: usize| f.fresh(toy, &cpu).witness().clone().declassify(Reason::Export);
    let witnesses: Vec<(Vec<Rq>, Rq)> = which.iter().map(|&toy| (f.toys[toy].witness.clone(), *f.toys[toy].running.u())).chain(which.iter().map(|&toy| (fresh_witness(toy), Rq::ONE))).collect();
    let rho: Vec<Vec<E>> = drawn.fresh.iter().map(|(_, _, rho)| rho.clone()).collect();
    let claims_of = compress::claims(&runs, &rho);
    for (c, ((claim_of, named), (witness, u))) in claims_of.iter().zip(&honest().named).zip(&witnesses).enumerate() {
        let point = &claim_of.point;
        let at = |j: usize| witness.get(j).copied().unwrap_or(Rq::ZERO);
        let x = claims(claim_of.setup, u, at, point, 1);
        let lanes = |l: usize| -> [E; D] { core::array::from_fn(|h| E { re: x[2 * l].coeff(h), im: x[2 * l + 1].coeff(h) }) };
        let low: [E; D] = equality(&point[..LANE_VARS], D).try_into().expect("D lane weights");
        assert_eq!(named.eval_k, multiply(&conjugate(&low), &lanes(0)), "claim {c}: Eval_K is conjugate(eq(r_lo, ·)) · X_0");
        let cells = witness.iter().enumerate().flat_map(|(j, w)| (0..D).map(move |h| (D * j + h, w.coeff(h))));
        let extension = cells.fold(E::ZERO, |sum, (cell, value)| sum + eq_at(point, cell).scale(value));
        assert_eq!(named.eval_k[0], extension, "claim {c}: Eval_K's lane 0 is the witness's extension at its point");
        let constant = claim::constant_column(claim_of.setup, point);
        for (m, eval) in named.eval_a.iter().enumerate() {
            let with_u: [E; D] = core::array::from_fn(|h| eval[h] + constant[m].scale(u.coeff(h)));
            assert_eq!(with_u, lanes(m + 1), "claim {c}: Eval_A {m} with u's term");
        }
        let mut as_x0 = named.clone();
        as_x0.eval_k = lanes(0);
        if c < which.len() {
            let run = &runs[c];
            let running = run.running().expect("a running claim");
            assert!(claim::check(run.setup(), running, run.scale(running), named), "claim {c} passes ClaimCheck");
            assert!(!claim::check(run.setup(), running, run.scale(running), &as_x0), "claim {c}: X_0 in place of Eval_K fails the check");
        } else {
            let (run, rounds, (alpha, gamma, rho)) = (&runs[c - which.len()], &honest().fresh[c - which.len()], &drawn.fresh[c - which.len()]);
            let value = crate::compress::sumcheck::check(rounds, rho, E::ZERO).expect("the fresh rounds");
            assert_eq!(value, claim::fresh_value(run.setup(), run.state(), alpha, *gamma, rho, named), "claim {c} passes FreshCheck");
        }
    }
}

/// The claims a run carried to its accumulator, `X_l(u, w)`, and the fresh sum-check's,
/// `X_l(1, w₁)`, name the same values as the witness's own claims: without column 0's term
/// `u · μ_m(0)` they are `X_l(0, w)` (`claim::at_zero`, `claim::claims`). Each toy has cells in
/// column 0 and a random `u`.
#[test]
fn the_carried_claims_are_the_witness_claims_without_column_0() {
    let f = fixture();
    for toy in 0..3 {
        let run = f.run(toy);
        let running = run.running().expect("a running claim");
        let witness = &f.toys[toy].witness;
        let at = |j: usize| witness.get(j).copied().unwrap_or(Rq::ZERO);
        assert!(claim::constant_column(run.setup(), running.r()).iter().all(|&weight| weight != E::ZERO), "toy {toy} reads u");
        assert_eq!(claim::at_zero(&claim::constant_column(run.setup(), running.r()), running.u(), &f.carried(toy)), claim::claims(run.setup(), running.r(), at), "toy {toy}");
    }
    let mut rng = Rng(5);
    let run = f.run(3);
    let cpu = Cpu::default();
    let instance = f.fresh(3, &cpu);
    let w1 = instance.witness().clone().declassify(Reason::Export);
    let alpha = rng.es(run.fresh_counts().rounds);
    let checked = instance.sumcheck(&alpha, rng.e(), 0, &mut |_| rng.e()).expect("the fresh sum-check");
    let (rho, x) = (checked.point, checked.claims);
    let at = |j: usize| w1.get(j).copied().unwrap_or(Rq::ZERO);
    let constant = claim::constant_column(run.setup(), &rho);
    let expected = claim::claims(run.setup(), &rho, at);
    assert_eq!(claim::at_zero(&constant, &Rq::ONE, &x), expected, "the fresh claims");
    let table = crate::support::backend::SparseColumnWeights::new(run.setup(), &rho, usize::MAX, 1).unwrap();
    assert_eq!(claim::at_zero(&table.constant_column(run.matrices()), &Rq::ONE, &x), expected, "the retained fresh claims");
}

#[test]
fn aligned_constant_column_blocks_match_the_cell_sum() {
    let point: Vec<E> = (1..=32).map(|i| E { re: Fq::reduce(3*i), im: Fq::reduce(7*i) }).collect();
    let cells = |start: u32, end, val| (start..end).map(move |row| Cell { row, col: 0, val });
    let check = |matrix: &[Cell], point: &[E]| {
        let expected = matrix.iter().filter(|cell| cell.col == 0).fold(E::ZERO, |sum, cell| {
            sum + crate::support::sumcheck::eq_at(point, cell.row as usize).scale(cell.val)
        });
        assert_eq!(crate::circuit::ccs::ConstantColumn::new(matrix).at(point), expected);
    };
    check(&[], &point);
    check(&cells(0, 256, Fq::ONE).collect::<Vec<_>>(), &point[..8]);
    // Misaligned endpoints, duplicate and out-of-order rows, distinct coefficients,
    // nonconstant columns and enough isolated rows to use the split equality tables.
    let mut mixed: Vec<_> = cells(3, 117, Fq::ONE).chain(cells(116, 194, -Fq::ONE)).collect();
    mixed.extend((0..241).step_by(3).map(|row| Cell { row, col: 0, val: Fq::reduce(3) }));
    mixed.push(Cell { row: 29, col: 1, val: Fq::ONE });
    check(&mixed, &point[..8]);
    check(&[Cell { row: u32::MAX, col: 0, val: Fq::ONE }], &point);
}
