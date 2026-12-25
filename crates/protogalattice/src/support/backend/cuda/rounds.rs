//! The host's half of a step's sum-check. The GPU sums each round over the pairs of entries that
//! differ in the round's variable, times the equality polynomial at the variables after it. The host
//! applies the factors of this variable and the bound ones, and adds the 64-slot terms.

use alloc::boxed::Box;
use alloc::vec::Vec;

use akita_cuda::{Equality, EqualityPart, SumCheck};
use pgl_arith::{E, Fq, LOG_SLOTS};

use super::failed;
use crate::folding::SlotTerms;
use crate::folding::claims::merged::prover::extend;
use crate::support::backend::{BackendError, RoundOracle, Secret, SecretVec};
use crate::support::sumcheck::{eq_prefix, eq_table};

pub(super) fn word(x: E) -> [u64; 2] {
    [x.re.get(), x.im.get()]
}

pub(super) fn element([re, im]: [u64; 2]) -> Secret<E> {
    Secret::new(E { re: Fq::reduce(re), im: Fq::reduce(im) })
}

/// The equality polynomial at some suffixes of a point, each as tables of its low and its high
/// variables. Public.
pub(super) struct EqualityTables {
    entries: Vec<[u64; 2]>,
    parts: Vec<EqualityPart>,
}

impl EqualityTables {
    /// At `point`, for the indices below `count`.
    pub(super) fn whole(point: &[E], count: usize) -> Self {
        let mut tables = Self { entries: Vec::new(), parts: Vec::new() };
        tables.push(point, count);
        tables
    }

    /// At the variables after each of the point's, for the pairs that a sum-check over the first
    /// `count` entries reads in that round.
    pub(super) fn tails(point: &[E], count: usize) -> Self {
        let mut tables = Self { entries: Vec::new(), parts: Vec::new() };
        for round in 0..point.len() {
            tables.push(&point[round + 1..], count.div_ceil(2 << round));
        }
        tables
    }

    fn push(&mut self, point: &[E], count: usize) {
        let used = count.next_power_of_two().trailing_zeros() as usize;
        let bits = used.min(point.len()).div_ceil(2);
        let low = self.entries.len();
        self.entries.extend(eq_table(&point[..bits], 1).into_iter().map(word));
        let high = self.entries.len();
        self.entries.extend(eq_prefix(&point[bits..], count.div_ceil(1 << bits), 1).into_iter().map(word));
        self.parts.push(EqualityPart { low, high, bits: bits as u32 });
    }

    pub(super) fn view(&self) -> Equality<'_> {
        Equality { entries: &self.entries, parts: &self.parts }
    }
}

/// `eq(x, a)` for one variable.
fn eq(x: E, a: E) -> E {
    x * a + (E::ONE - x) * (E::ONE - a)
}

pub(super) struct Rounds<'a> {
    sums: SumCheck<'a>,
    slots: SlotTerms,
    /// `α`, then `r_hi` and `r̄_hi`, the points of `T_+` and `T_−`.
    alpha: Vec<E>,
    hi: [Vec<E>; 2],
    /// Their equality polynomials at the bound variables.
    range: E,
    sides: [E; 2],
    gamma: E,
    /// The columns that do not fit their spans, added to round 0's value at 0.
    outside: Secret<Fq>,
    bound: Vec<E>,
}

impl<'a> Rounds<'a> {
    pub(super) fn new(sums: SumCheck<'a>, slots: SlotTerms, alpha: &[E], r_hi: &[E], gamma: E, outside: Secret<Fq>) -> Self {
        Self {
            sums,
            slots,
            alpha: alpha.to_vec(),
            hi: [r_hi.to_vec(), r_hi.iter().map(|x| x.conj()).collect()],
            range: E::ONE,
            sides: [E::ONE; 2],
            gamma,
            outside,
            bound: Vec::with_capacity(alpha.len()),
        }
    }
}

/// `scale` times the polynomial through `values` at `0, 1, …`, added to `out`'s points.
fn add_through(out: &mut [Secret<E>], values: &[[u64; 2]], scale: impl Fn(E) -> E) {
    let mut at = SecretVec::<E>::zeros(out.len());
    let known = values.len().min(out.len());
    for (at, &value) in at.iter_mut().zip(values) {
        *at = element(value);
    }
    extend(&mut at, known);
    for (x, (out, at)) in out.iter_mut().zip(at.iter()).enumerate() {
        *out = *out + *at * scale(E::from_base(Fq::reduce(x as u64)));
    }
}

impl RoundOracle for Rounds<'_> {
    fn evals(&mut self, degree: usize) -> Result<SecretVec<E>, BackendError> {
        let round = self.bound.len();
        if round == LOG_SLOTS {
            let slots: Box<[_; pgl_arith::D]> = Box::new(core::array::from_fn({
                let eq = eq_table(&self.bound, 1);
                move |t| word(eq[t])
            }));
            self.sums.bind_slots(&slots, &self.slots.position_scales().map(|side| side.map(word))).map_err(failed)?;
        }
        let sums = self.sums.round(self.bound.last().copied().map(word)).map_err(failed)?;
        let mut out = SecretVec::<E>::zeros(degree + 1);
        let alpha = self.alpha[round];
        add_through(&mut out, &sums.range, |x| self.range * eq(x, alpha));
        add_through(&mut out, &sums.gate, |x| self.range * eq(x, alpha) * self.gamma);
        let gamma2 = self.gamma * self.gamma;
        if round < LOG_SLOTS {
            self.slots.add_to(&mut out, gamma2);
        } else {
            let (sides, _) = sums.accumulator.as_chunks::<2>();
            for ((ends, scale), point) in sides.iter().zip(self.sides).zip(&self.hi) {
                let a = point[round - LOG_SLOTS];
                add_through(&mut out, ends, |x| scale * eq(x, a) * gamma2);
            }
        }
        if round == 0 {
            out[0] = out[0] + Secret::<E>::from_base(self.outside);
        }
        Ok(out)
    }

    fn bind(&mut self, r: E) {
        let round = self.bound.len();
        self.range *= eq(r, self.alpha[round]);
        if round < LOG_SLOTS {
            self.slots.bind(r);
        } else {
            for (scale, point) in self.sides.iter_mut().zip(&self.hi) {
                *scale *= eq(r, point[round - LOG_SLOTS]);
            }
        }
        self.bound.push(r);
    }
}
