//! # The argument's two sum-checks (`Proofs/Compression/Game/SumCheck.lean`; the model's `mainComb` and
//! `productComb`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/sumcheck.rs` (Apache-2.0;
//! see `NOTICE`). The names of our types and the error differ, and the first sum-check's first
//! round reads its tables where they are kept ([`First`]). A prover's round goes through the
//! transcript's phase ([`Rounds`]), which absorbs it and draws its challenge, and the verifier
//! checks the rounds at the challenges its replay of the transcript drew ([`check`]).
//!
//! The first proves `Σ_x W·(G − E·A) + E·B + S·A` over the cube of `W`, a round being its four
//! coefficients. The second proves `Σ_x F(x) T(x)` for the folded key `F` and the key's weights `T`,
//! a round being its three. A round's polynomial is its coefficients, the constant first, and the
//! verifier checks `g(0) + g(1)` against the running claim.

#[cfg(feature = "prover")]
use alloc::vec::Vec;

use pgl_arith::{E, Fq};
#[cfg(feature = "prover")]
use rayon::prelude::*;

use super::CompressError;
#[cfg(feature = "prover")]
use super::ring::halve;
#[cfg(feature = "prover")]
use super::transcript::Rounds;
use crate::support::sumcheck::eval;

pub(crate) type Round = [E; 4];
pub(crate) type KeyRound = [E; 3];

#[cfg(all(test, feature = "metal", target_arch = "aarch64", target_os = "macos"))]
mod metal;
#[cfg(all(test, feature = "metal", target_arch = "aarch64", target_os = "macos"))]
use metal::{prove_metal_fresh, prove_metal_product};

#[cfg(feature = "prover")]
mod structured;
#[cfg(feature = "prover")]
pub(crate) use structured::{LookupSlice, StructuredLookup, prove_structured};

#[cfg(feature = "prover")]
pub(crate) type ProductProof = (Vec<KeyRound>, Vec<E>, E);

#[cfg(feature = "prover")]
const PAIRS_PER_TASK: usize = 1 << 14;

#[cfg(feature = "prover")]
/// Four cells per pair of bound lines. A full tile holds 1 MiB of extension-field weights.
pub(crate) const WEIGHT_CHUNK: usize = 4 * PAIRS_PER_TASK;

#[cfg(feature = "prover")]
pub(crate) const WEIGHT_CHUNK_VARS: usize = WEIGHT_CHUNK.ilog2() as usize;

#[cfg(feature = "prover")]
pub(crate) struct LookupTail {
    pub(crate) offset: usize,
    pub(crate) beta_low: [E; WEIGHT_CHUNK_VARS],
    pub(crate) chunk_check: Vec<E>,
    pub(crate) check_sum: E,
    pub(crate) lambda: E,
    pub(crate) inverse: E,
    pub(crate) scaled: E,
}

#[cfg(feature = "prover")]
impl LookupTail {
    fn round(&self, bound_prefix: &[E]) -> [E; 3] {
        let round = bound_prefix.len();
        debug_assert!(round < WEIGHT_CHUNK_VARS);
        let prefix = crate::support::sumcheck::eq_val(&self.beta_low[..round], bound_prefix);
        let beta = self.beta_low[round];
        let check_base = self.check_sum * prefix * self.scaled;
        let pairs = (self.chunk_check.len() as u64) << (WEIGHT_CHUNK_VARS - 1 - round);
        let constant = (self.lambda * self.inverse).scale(Fq::reduce(pairs));
        let at_zero = check_base * (E::ONE - beta) + constant;
        let at_two = check_base * (beta + beta + beta - E::ONE) + constant;
        [at_zero, at_two, E::ZERO]
    }

    fn restore(&self, point: &[E], lookup: &mut [[E; 4]]) {
        debug_assert_eq!(point.len(), WEIGHT_CHUNK_VARS - 1);
        let prefix = crate::support::sumcheck::eq_val(&self.beta_low[..WEIGHT_CHUNK_VARS - 1], point);
        let beta = self.beta_low[WEIGHT_CHUNK_VARS - 1];
        let low = prefix * (E::ONE - beta);
        let high = prefix * beta;
        let dst = &mut lookup[2 * self.offset..2 * (self.offset + self.chunk_check.len())];
        for (pair, &chunk_check) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&self.chunk_check) {
            pair[0] = [chunk_check * low, self.lambda, self.inverse, self.scaled];
            pair[1] = [chunk_check * high, self.lambda, self.inverse, self.scaled];
        }
    }
}

/// The first round's tables. `W` is read from its base cells and the lookup's four tables from
/// `lookup` at each cell of the span, so of the six only `G` is written out at its full length.
#[cfg(feature = "prover")]
pub(crate) struct First<'a, L, W = Fq> {
    pub(crate) witness: &'a [W],
    pub(crate) weights: Vec<Vec<E>>,
    pub(crate) initial: Option<[E; 3]>,
    /// The cells of the lookup's tables.
    pub(crate) span: usize,
    /// The check, the sum, the inverse and the scaled inverse at a cell below `span`.
    pub(crate) lookup: L,
    pub(crate) lookup_tails: &'a [LookupTail],
}

/// Contiguous, power-of-two ranges of the cube fold independently until only one pair remains per block.
#[cfg(feature = "prover")]
struct Block<'a> {
    /// Each input pair of weight slots becomes its bound witness and weight.
    entries: &'a mut [[E; 2]],
    len: usize,
    lookup: Vec<[E; 4]>,
}

#[cfg(feature = "prover")]
#[derive(Clone, Copy)]
struct Line {
    zero: E,
    two: E,
    slope: E,
}

#[cfg(feature = "prover")]
impl Line {
    fn new(zero: E, one: E) -> Self {
        let slope = one - zero;
        Line { zero, two: one + slope, slope }
    }

    fn at(self, challenge: E) -> E {
        self.zero + self.slope * challenge
    }
}

#[cfg(feature = "prover")]
fn line(table: &[E], pair: usize) -> Line {
    let at = |index: usize| table.get(index).copied().unwrap_or(E::ZERO);
    Line::new(at(2 * pair), at(2 * pair + 1))
}

#[cfg(feature = "prover")]
fn bind_in_place(table: &mut Vec<E>, challenge: E) {
    let line = |low: E, high: E| low + (high - low) * challenge;
    let length = table.len();
    if length == 0 {
        return;
    }
    table[0] = line(table[0], table.get(1).copied().unwrap_or(E::ZERO));
    let mut first = 1;
    while 2 * first < length {
        let (written, read) = table.split_at_mut(2 * first);
        let read = &read[..read.len().min(2 * first)];
        written[first..]
            .par_iter_mut()
            .with_min_len(PAIRS_PER_TASK)
            .zip(read.par_chunks(2))
            .for_each(|(cell, pair)| *cell = line(pair[0], pair.get(1).copied().unwrap_or(E::ZERO)));
        first *= 2;
    }
    table.truncate(length.div_ceil(2));
}

#[cfg(feature = "prover")]
fn add<const N: usize>(left: [E; N], right: [E; N]) -> [E; N] {
    core::array::from_fn(|point| left[point] + right[point])
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ProductSum {
    lo: [u128; 2],
    wraps: [u32; 2],
}

impl ProductSum {
    #[inline(always)]
    pub(crate) fn add(&mut self, left: E, right: E) {
        let product = |a: Fq, b: Fq| u128::from(a.get()) * u128::from(b.get());
        let ac = product(left.re, right.re);
        let bd = product(left.im, right.im);
        let (s1, c1) = self.lo[0].overflowing_add(ac);
        let (s2, c2) = s1.overflowing_add(bd << 1);
        self.lo[0] = s2;
        self.wraps[0] += ((bd >> 127) as u32) + u32::from(c1) + u32::from(c2);
        let ad = product(left.re, right.im);
        let bc = product(left.im, right.re);
        let (t1, d1) = self.lo[1].overflowing_add(ad);
        let (t2, d2) = t1.overflowing_add(bc);
        self.lo[1] = t2;
        self.wraps[1] += u32::from(d1) + u32::from(d2);
    }

    pub(crate) fn value(self) -> E {
        const EPS: u64 = u64::MAX - pgl_arith::Q + 1;
        #[cfg(feature = "prover")]
        const _: () = assert!((PAIRS_PER_TASK as u64) * 9 <= u32::MAX as u64);
        const _: () = assert!((u32::MAX as u64) <= u64::MAX / (EPS * EPS));
        E {
            re: Fq::from_u160(self.lo[0], self.wraps[0]),
            im: Fq::from_u160(self.lo[1], self.wraps[1]),
        }
    }
}

#[cfg(feature = "prover")]
#[derive(Clone, Copy, Default)]
struct BaseProductSum {
    lo: [u128; 2],
    wraps: [u32; 2],
}

#[cfg(feature = "prover")]
impl BaseProductSum {
    #[inline(always)]
    fn add(&mut self, w: Fq, g: E) {
        let w = u128::from(w.get());
        let (r, rc) = self.lo[0].overflowing_add(w * u128::from(g.re.get()));
        self.lo[0] = r;
        self.wraps[0] += u32::from(rc);
        let (i, ic) = self.lo[1].overflowing_add(w * u128::from(g.im.get()));
        self.lo[1] = i;
        self.wraps[1] += u32::from(ic);
    }

    #[inline(always)]
    fn value(self) -> E {
        const _: () = assert!((WEIGHT_CHUNK / 2) as u64 <= u32::MAX as u64);
        E {
            re: Fq::from_u160(self.lo[0], self.wraps[0]),
            im: Fq::from_u160(self.lo[1], self.wraps[1]),
        }
    }
}

#[cfg(feature = "prover")]
#[derive(Clone, Copy, Default)]
struct UnreducedSum {
    re: u128,
    im: u128,
}

#[cfg(feature = "prover")]
impl UnreducedSum {
    #[inline(always)]
    fn add(&mut self, value: E) {
        self.re += u128::from(value.re.get());
        self.im += u128::from(value.im.get());
    }

    #[inline(always)]
    fn value(self) -> E {
        const _: () = assert!(((WEIGHT_CHUNK / 2) as u128) <= u128::MAX / (pgl_arith::Q as u128));
        E {
            re: Fq::from_u160(self.re, 0),
            im: Fq::from_u160(self.im, 0),
        }
    }
}

#[cfg(feature = "prover")]
#[inline]
fn accumulate<const LOOKUP: bool>(sums: &mut [ProductSum; 3], [witness, weights]: [Line; 2], lookup: Option<[Line; 4]>) {
    if !LOOKUP {
        // For a product of two lines the quadratic coefficient is their slopes' product.
        sums[0].add(witness.zero, weights.zero);
        sums[1].add(witness.slope, weights.slope);
    } else if let Some([check, sum, inverse, scaled]) = lookup {
        sums[0].add(witness.zero, weights.zero - check.zero * inverse.zero);
        sums[0].add(check.zero, scaled.zero);
        sums[0].add(sum.zero, inverse.zero);
        sums[1].add(witness.two, weights.two - check.two * inverse.two);
        sums[1].add(check.two, scaled.two);
        sums[1].add(sum.two, inverse.two);
        sums[2].add(witness.slope * check.slope, -inverse.slope);
    } else {
        sums[0].add(witness.zero, weights.zero);
        sums[1].add(witness.two, weights.two);
    }
}

#[cfg(feature = "prover")]
fn lines<const N: usize>(low: [E; N], high: [E; N]) -> [Line; N] {
    core::array::from_fn(|i| Line::new(low[i], high[i]))
}

#[cfg(feature = "prover")]
pub(crate) trait WitnessCell: Copy + Send + Sync {
    fn field(self) -> Fq;
    fn signed_slice(_: &[Self]) -> Option<&[i8]> {
        None
    }
}

#[cfg(feature = "prover")]
impl WitnessCell for Fq {
    fn field(self) -> Fq { self }
}

#[cfg(feature = "prover")]
impl WitnessCell for u64 {
    #[inline(always)]
    fn field(self) -> Fq { Fq::reduce(self) }
}

#[cfg(feature = "prover")]
impl WitnessCell for i8 {
    fn signed_slice(digits: &[Self]) -> Option<&[i8]> {
        Some(digits)
    }
    fn field(self) -> Fq { Fq::from_i64(i64::from(self)) }
}

#[cfg(feature = "prover")]
#[derive(Default)]
pub(super) struct SignedPairSums {
    zero: [i128; 2],
    next: [i128; 2],
}

#[cfg(feature = "prover")]
impl SignedPairSums {
    #[inline]
    pub(super) fn accumulate<const LOOKUP: bool>(&mut self, cells: &[E], digits: &[i8]) {
        let (pairs, _) = cells.as_chunks::<2>();
        let digits = &digits[..digits.len().min(2 * pairs.len())];
        let (whole, tail) = digits.as_chunks::<2>();
        let mut add = |[low, high]: [E; 2], [a, b]: [i8; 2]| {
            let (a, b) = (i128::from(a), i128::from(b));
            let witness = if LOOKUP { 2 * b - a } else { b - a };
            for (i, (lo, hi)) in [(low.re, high.re), (low.im, high.im)].into_iter().enumerate() {
                let (lo, hi) = (i128::from(lo.get()), i128::from(hi.get()));
                self.zero[i] += a * lo;
                self.next[i] += witness * if LOOKUP { 2 * hi - lo } else { hi - lo };
            }
        };
        for (&cells, &digits) in pairs.iter().zip(whole) {
            add(cells, digits);
        }
        if let &[last] = tail {
            add(pairs[whole.len()], [last, 0]);
        }
    }

    pub(super) fn values(self) -> [E; 3] {
        fn residue(x: i128) -> Fq {
            const EPS: u64 = u64::MAX - pgl_arith::Q + 1;
            Fq::from_u160(x as u128, 0) - Fq::reduce((EPS * EPS) & ((x >> 127) as u64))
        }
        let extension = |[re, im]: [i128; 2]| E { re: residue(re), im: residue(im) };
        [extension(self.zero), extension(self.next), E::ZERO]
    }
}

#[cfg(feature = "prover")]
pub(crate) fn signed_pair_sums<const LOOKUP: bool>(cells: &[E], digits: &[i8]) -> [E; 3] {
    let mut sums = SignedPairSums::default();
    sums.accumulate::<LOOKUP>(cells, digits);
    sums.values()
}

#[cfg(feature = "prover")]
impl<L: Fn(usize) -> [E; 4] + Sync, W: WitnessCell> First<'_, L, W> {
    fn witness_line(&self, pair: usize) -> Line {
        let at = |index: usize| self.witness.get(index).map_or(E::ZERO, |&cell| E::from_base(cell.field()));
        Line::new(at(2 * pair), at(2 * pair + 1))
    }

    fn lookup_lines(&self, pair: usize) -> [Line; 4] {
        let at = |index: usize| if index < self.span { (self.lookup)(index) } else { [E::ZERO; 4] };
        let (zero, one) = (at(2 * pair), at(2 * pair + 1));
        core::array::from_fn(|table| Line::new(zero[table], one[table]))
    }

    fn round<const LOOKUP: bool>(&self) -> [E; 3] {
        let signed = W::signed_slice(self.witness);
        self.weights.par_iter().enumerate()
            .map(|(task, weights)| {
                weights.chunks(2 * PAIRS_PER_TASK).enumerate().map(|(half, cells)| {
                    let start = task * (WEIGHT_CHUNK / 2) + half * PAIRS_PER_TASK;
                    if let Some(digits) = signed && (!LOOKUP || 2 * start >= self.span) {
                        return signed_pair_sums::<LOOKUP>(cells, digits.get(2 * start..).unwrap_or_default());
                    }
                    if !LOOKUP {
                        let mut s0 = BaseProductSum::default();
                        let mut s1 = BaseProductSum::default();
                        let cell_start = 2 * start;
                        let pairs = cells.as_chunks::<2>().0;
                        let full = self.witness.len().saturating_sub(cell_start) / 2;
                        let full = full.min(pairs.len());
                        for (local, &[g0, g1]) in pairs[..full].iter().enumerate() {
                            let idx = cell_start + 2 * local;
                            let w0 = self.witness[idx].field();
                            let w1 = self.witness[idx + 1].field();
                            s0.add(w0, g0);
                            s1.add(w1 - w0, g1 - g0);
                        }
                        for (local, &[g0, g1]) in pairs[full..].iter().enumerate() {
                            let idx = cell_start + 2 * (full + local);
                            let w0 = self.witness.get(idx).map_or(Fq::ZERO, |v| v.field());
                            let w1 = self.witness.get(idx + 1).map_or(Fq::ZERO, |v| v.field());
                            s0.add(w0, g0);
                            s1.add(w1 - w0, g1 - g0);
                        }
                        return [s0.value(), s1.value(), E::ZERO];
                    }
                    let mut sums = [ProductSum::default(); 3];
                    for (local, weight) in cells.as_chunks::<2>().0.iter().enumerate() {
                        let pair = start + local;
                        let lookup = (LOOKUP && 2 * pair < self.span).then(|| self.lookup_lines(pair));
                        accumulate::<LOOKUP>(&mut sums, [self.witness_line(pair), Line::new(weight[0], weight[1])], lookup);
                    }
                    sums.map(ProductSum::value)
                }).fold([E::ZERO; 3], add)
            })
            .reduce(|| [E::ZERO; 3], add)
    }

    fn bind_and_round<const LOOKUP: bool>(&mut self, challenge: E) -> (Vec<Block<'_>>, [E; 3]) {
        let span = self.span;
        let lookup = &self.lookup;
        let witness = &self.witness;
        let ch_im2 = challenge.im + challenge.im;
        let (blocks, sums): (Vec<_>, Vec<_>) = self.weights
            .par_iter_mut()
            .enumerate()
            .map(|(task, weights)| {
                let entries = weights.as_chunks_mut::<2>().0;
                let len = entries.len();
                let start = task * WEIGHT_CHUNK;
                let mut block = Block { entries, len, lookup: Vec::with_capacity(len.min(span.saturating_sub(start).div_ceil(2))) };
                let mut sums = [ProductSum::default(); 3];
                let at = |cell| if cell < span { lookup(cell) } else { [E::ZERO; 4] };
                let bind = |pair: usize, entry: &mut [E; 2]| {
                    let cell = start + 2 * pair;
                    let low = witness.get(cell).map_or(Fq::ZERO, |v| v.field());
                    let high = witness.get(cell + 1).map_or(Fq::ZERO, |v| v.field());
                    *entry = [E::fused_lerp_base(low, high, challenge), entry[0].fused_lerp_pre(entry[1], challenge, ch_im2)];
                    *entry
                };
                for pair in (0..len).step_by(2) {
                    let low = bind(pair, &mut block.entries[pair]);
                    let high = block.entries.get_mut(pair + 1).map_or([E::ZERO; 2], |entry| bind(pair + 1, entry));
                    let cell = start + 2 * pair;
                    let lookup = (LOOKUP && cell < span).then(|| {
                        let bind_lu = |c: usize| -> [E; 4] {
                            let a = at(c);
                            let b = at(c + 1);
                            core::array::from_fn(|i| a[i].fused_lerp_pre(b[i], challenge, ch_im2))
                        };
                        let low = bind_lu(cell);
                        block.lookup.push(low);
                        let mut high = [E::ZERO; 4];
                        if cell + 2 < span && pair + 1 < len {
                            high = bind_lu(cell + 2);
                            block.lookup.push(high);
                        }
                        lines(low, high)
                    });
                    accumulate::<LOOKUP>(&mut sums, lines(low, high), lookup);
                }
                (block, sums.map(ProductSum::value))
            })
            .unzip();
        (blocks, sums.into_iter().fold([E::ZERO; 3], add))
    }
}

#[cfg(feature = "prover")]
impl Block<'_> {
    fn at(&self, i: usize) -> [E; 2] {
        if i < self.len { self.entries[i] } else { [E::ZERO; 2] }
    }

    fn bind_pair(&mut self, pair: usize, challenge: E, ch_im2: Fq) -> [E; 2] {
        let a = self.at(2 * pair);
        let b = self.at(2 * pair + 1);
        let bound = [a[0].fused_lerp_pre(b[0], challenge, ch_im2), a[1].fused_lerp_pre(b[1], challenge, ch_im2)];
        self.entries[pair] = bound;
        bound
    }

    fn bind_lookup(&mut self, pair: usize, challenge: E, ch_im2: Fq) -> [E; 4] {
        let low = self.lookup[2 * pair];
        let high = self.lookup.get(2 * pair + 1).copied().unwrap_or([E::ZERO; 4]);
        let bound = core::array::from_fn(|i| low[i].fused_lerp_pre(high[i], challenge, ch_im2));
        self.lookup[pair] = bound;
        bound
    }

    fn bind_and_round<const LOOKUP: bool>(&mut self, challenge: E) -> [E; 3] {
        let ch_im2 = challenge.im + challenge.im;
        if !LOOKUP || self.lookup.is_empty() {
            let ([s0, s1], pairs) = structured::bind_entries_pair::<LOOKUP>(self.entries, self.len, challenge, ch_im2);
            self.len = pairs;
            return [s0, s1, E::ZERO];
        }
        let pairs = self.len.div_ceil(2);
        let lookup_pairs = self.lookup.len().div_ceil(2);
        let mut total = [E::ZERO; 3];
        for start in (0..pairs).step_by(2 * PAIRS_PER_TASK) {
            let mut sums = [ProductSum::default(); 3];
            for pair in (start..(start + 2 * PAIRS_PER_TASK).min(pairs)).step_by(2) {
                let low = self.bind_pair(pair, challenge, ch_im2);
                let high = if pair + 1 < pairs { self.bind_pair(pair + 1, challenge, ch_im2) } else { [E::ZERO; 2] };
                let lookup = (LOOKUP && pair < lookup_pairs).then(|| {
                    let low = self.bind_lookup(pair, challenge, ch_im2);
                    let high = if pair + 1 < lookup_pairs { self.bind_lookup(pair + 1, challenge, ch_im2) } else { [E::ZERO; 4] };
                    lines(low, high)
                });
                accumulate::<LOOKUP>(&mut sums, lines(low, high), lookup);
            }
            total = add(total, sums.map(ProductSum::value));
        }
        self.len = pairs;
        self.lookup.truncate(lookup_pairs);
        total
    }
}

#[cfg(feature = "prover")]
fn coefficients(zero: E, one: E, two: E, cubic: E) -> Round {
    let sum = one - zero - cubic;
    let eight = cubic + cubic;
    let eight = eight + eight;
    let quadratic = halve(two - zero - (eight + eight) - (sum + sum));
    [zero, sum - quadratic, quadratic, cubic]
}

/// The first sum-check's `rounds` rounds, at least one, on the tables `first` from `claim`.
/// Returns the rounds, the point and `W` at it.
#[cfg(feature = "prover")]
pub(crate) fn prove(
    transcript: &mut impl Rounds<4>,
    mut first: First<impl Fn(usize) -> [E; 4] + Sync, impl WitnessCell>,
    claim: E,
    rounds: usize,
    deferred: bool,
    restore: impl FnOnce(&[E], &mut [[E; 2]]),
) -> (Vec<Round>, Vec<E>, E) {
    let weight_cells = first
        .weights
        .iter()
        .enumerate()
        .rev()
        .find(|(_, chunk)| !chunk.is_empty())
        .map_or(0, |(i, chunk)| i * WEIGHT_CHUNK + chunk.len());
    let deferred_cells = if deferred {
        first.weights.iter().rposition(Vec::is_empty).map_or(0, |i| (i + 1) * WEIGHT_CHUNK)
    } else {
        0
    };
    let cells = weight_cells.max(first.witness.len()).max(first.span).max(deferred_cells).next_multiple_of(2);
    first.weights.resize_with(cells.div_ceil(WEIGHT_CHUNK), Vec::new);
    for (i, chunk) in first.weights.iter_mut().enumerate() {
        if deferred && chunk.is_empty() { continue; }
        chunk.resize((cells - i * WEIGHT_CHUNK).min(WEIGHT_CHUNK), E::ZERO);
    }
    if first.span == 0 {
        prove_main::<false>(transcript, first, claim, rounds, deferred, restore)
    } else {
        prove_main::<true>(transcript, first, claim, rounds, deferred, restore)
    }
}

#[cfg(feature = "prover")]
fn prove_main<const LOOKUP: bool>(
    transcript: &mut impl Rounds<4>,
    first: First<impl Fn(usize) -> [E; 4] + Sync, impl WitnessCell>,
    mut claim: E,
    rounds: usize,
    deferred: bool,
    restore: impl FnOnce(&[E], &mut [[E; 2]]),
) -> (Vec<Round>, Vec<E>, E) {
    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut round = |[zero, second, cubic]: [E; 3], point: &mut Vec<E>| {
        let coefficients = if LOOKUP {
            coefficients(zero, claim - zero, second, cubic)
        } else {
            [zero, claim - zero - zero - second, second, E::ZERO]
        };
        let challenge = transcript.round(&coefficients);
        claim = eval(&coefficients, challenge);
        messages.push(coefficients);
        point.push(challenge);
        challenge
    };
    let lookup_tails = first.lookup_tails;
    let span = first.span;
    let tail_round = |prefix: &[E]| -> [E; 3] {
        if LOOKUP {
            lookup_tails.iter().fold([E::ZERO; 3], |acc, tail| add(acc, tail.round(prefix)))
        } else {
            [E::ZERO; 3]
        }
    };
    let initial = add(first.initial.unwrap_or_else(|| first.round::<LOOKUP>()), tail_round(&point));
    let challenge = round(initial, &mut point);
    if rounds == 1 {
        let witness = first.witness_line(0).at(challenge);
        return (messages, point, witness);
    }
    let mut first = first;
    let (mut blocks, mut sums) = first.bind_and_round::<LOOKUP>(challenge);
    sums = add(sums, tail_round(&point));
    let mut remaining = rounds - 2;
    let mut width = if deferred { WEIGHT_CHUNK / 2 } else { blocks.first().map_or(0, |b| b.len) };
    while remaining != 0 && width > 2 {
        width = width.div_ceil(2);
        let challenge = round(sums, &mut point);
        sums = blocks.par_iter_mut().map(|block| block.bind_and_round::<LOOKUP>(challenge)).reduce(|| [E::ZERO; 3], add);
        sums = add(sums, tail_round(&point));
        remaining -= 1;
    }
    let mut entries = Vec::new();
    let mut lookup = Vec::new();
    for (task, block) in blocks.into_iter().enumerate() {
        if deferred && block.len == 0 {
            entries.extend([[E::ZERO; 2]; 2]);
            if LOOKUP && task * WEIGHT_CHUNK < span {
                lookup.extend([[E::ZERO; 4]; 2]);
            }
        } else {
            entries.extend_from_slice(&block.entries[..block.len]);
            lookup.extend(block.lookup);
        }
    }
    drop(first);
    if deferred {
        restore(&point, &mut entries);
        if LOOKUP {
            for tail in lookup_tails {
                tail.restore(&point, &mut lookup);
            }
        }
    }
    let mut joined = Block { len: entries.len(), entries: &mut entries, lookup };
    for _ in 0..remaining {
        let challenge = round(sums, &mut point);
        sums = joined.bind_and_round::<LOOKUP>(challenge);
    }
    let challenge = round(sums, &mut point);
    let witness = Line::new(joined.at(0)[0], joined.at(1)[0]).at(challenge);
    (messages, point, witness)
}

/// The key sum-check's `rounds` rounds on `Σ_x values(x) weights(x)` from `claim`. Returns the
/// rounds, the point and `values` at it.
#[cfg(feature = "prover")]
pub(crate) fn prove_product(transcript: &mut impl Rounds<3>, mut values: Vec<E>, mut weights: Vec<E>, mut claim: E, rounds: usize) -> (Vec<KeyRound>, Vec<E>, E) {
    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let pairs = values.len().min(weights.len()).div_ceil(2);
        let [zero, two] = (0..pairs)
            .into_par_iter()
            .with_min_len(PAIRS_PER_TASK)
            .map(|pair| {
                let (value, weight) = (line(&values, pair), line(&weights, pair));
                [value.zero * weight.zero, value.two * weight.two]
            })
            .reduce(|| [E::ZERO; 2], add);
        let sum = claim - (zero + zero);
        let quadratic = halve(two - zero - (sum + sum));
        let coefficients = [zero, sum - quadratic, quadratic];
        let challenge = transcript.round(&coefficients);
        claim = eval(&coefficients, challenge);
        rayon::join(|| bind_in_place(&mut values, challenge), || bind_in_place(&mut weights, challenge));
        messages.push(coefficients);
        point.push(challenge);
    }
    (messages, point, values.first().copied().unwrap_or(E::ZERO))
}

/// On the lane variables the key weight is separable: form[h] times block[j].
/// Summing the key against the block factors leaves only one row for the first six rounds.
#[cfg(feature = "prover")]
pub(crate) fn weighted_lanes(values: &[[u64; 2]], blocks: &[E]) -> [E; pgl_arith::D] {
    use pgl_arith::D;
    const ROWS: usize = 256;
    values.par_chunks(D * ROWS).zip(blocks.par_chunks(ROWS)).map(|(rows, weights)| {
        let mut lanes = [ProductSum::default(); D];
        for (row, &weight) in rows.as_chunks::<D>().0.iter().zip(weights) {
            for (sum, &value) in lanes.iter_mut().zip(row) {
                sum.add(super::key::extension(value), weight);
            }
        }
        lanes.map(ProductSum::value)
    }).reduce(|| [E::ZERO; D], add)
}

/// Bind the six lane challenges on every key block at once; the remaining weight table
/// has just one element per supported block. The opening still evaluates the complete key.
#[cfg(feature = "prover")]
pub(crate) fn prove_key_product(
    mut product: impl FnMut(Vec<E>, Vec<E>, E, usize) -> ProductProof,
    values: impl AsRef<[[u64; 2]]>,
    lanes: &[E; pgl_arith::D],
    form: &[E; pgl_arith::D],
    mut blocks: Vec<E>,
    claim: E,
    rounds: usize,
) -> ProductProof {
    use super::key::LANE_VARS;
    use super::ring::dot;
    use pgl_arith::D;

    let (mut messages, mut point, lane_value) = product(lanes.to_vec(), form.to_vec(), claim, LANE_VARS);
    let eq = super::weights::equality(&point, D);
    let weight = dot(&eq, form);
    blocks.par_iter_mut().for_each(|block| *block *= weight);
    let rows = values
        .as_ref()
        .par_chunks_exact(D)
        .map(|row| {
        let mut sum = ProductSum::default();
        for (&v, &factor) in row.iter().zip(&eq) {
            sum.add(super::key::extension(v), factor);
        }
        sum.value()
    })
        .collect();
    drop(values);
    let (rest, coordinates, result) = product(rows, blocks, lane_value * weight, rounds - LANE_VARS);
    messages.extend(rest);
    point.extend(coordinates);
    (messages, point, result)
}

/// One circuit-and-point group sharing a chunk-aligned scalar weight vector `g` of exact length
/// `num_chunks << chunk_vars`.
#[cfg(feature = "prover")]
pub(crate) struct FreshGroup {
    pub(crate) g: alloc::sync::Arc<Vec<E>>,
    pub(crate) num_chunks: usize,
    /// `(chunk_offset_in_W, μ^c)` for each run in this group.
    pub(crate) members: Vec<(usize, E)>,
}

#[cfg(feature = "prover")]
pub(crate) type FreshSumcheckOutput = (Vec<KeyRound>, Vec<E>, E, Vec<Vec<E>>, Vec<Vec<[E; 2]>>);

#[cfg(all(feature = "prover", target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
use pgl_arm64::bind_and_sum;

#[cfg(all(feature = "prover", not(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))))]
use bind_and_sum_rust as bind_and_sum;

#[cfg(all(feature = "prover", any(test, not(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon")))))]
fn bind_and_sum_rust(entries: &mut [[E; 2]], challenge: E) -> [E; 2] {
    let mut acc = [ProductSum::default(); 2];
    for q in 0..entries.len() / 4 {
        let [w00, g00] = entries[4 * q];
        let [w01, g01] = entries[4 * q + 1];
        let [w10, g10] = entries[4 * q + 2];
        let [w11, g11] = entries[4 * q + 3];
        let wl = w00 + (w01 - w00) * challenge;
        let gl = g00 + (g01 - g00) * challenge;
        let wh = w10 + (w11 - w10) * challenge;
        let gh = g10 + (g11 - g10) * challenge;
        entries[2 * q] = [wl, gl];
        entries[2 * q + 1] = [wh, gh];
        acc[0].add(wl, gl);
        acc[1].add(wh - wl, gh - gl);
    }
    acc.map(ProductSum::value)
}

/// Implements `DirectFresh.scalarMainGame` from DR-034 for chunk-packed witnesses.
/// Each group has `num_chunks` aligned chunks of `2^chunk_vars` cells with `chunk_vars >= 1`.
#[cfg(feature = "prover")]
pub(crate) fn prove_fresh_only(
    transcript: &mut impl Rounds<3>,
    witness: &super::prover::WitnessCells,
    mut groups: Vec<FreshGroup>,
    mut claim: E,
    rounds: usize,
    chunk_vars: usize,
    mut pair_pool: Vec<Vec<[E; 2]>>,
) -> FreshSumcheckOutput {
    let chunk_len = 1usize << chunk_vars;
    let half_chunk = chunk_len / 2;
    let hi_vars = rounds - chunk_vars;
    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);

    let member_sum = |members: &[(usize, E)], chunk_k: usize, local_idx: usize| -> E {
        match witness {
            super::prover::WitnessCells::Signed(digits) => {
                let mut acc = E::ZERO;
                for &(chunk_offset, mu) in members {
                    let idx = ((chunk_offset + chunk_k) << chunk_vars) + local_idx;
                    let d = digits.get(idx).copied().unwrap_or(0);
                    if d == 1 {
                        acc += mu;
                    } else if d == -1 {
                        acc -= mu;
                    } else if d != 0 {
                        acc += mu.scale(Fq::from_i64(i64::from(d)));
                    }
                }
                acc
            }
            super::prover::WitnessCells::Field(cells) => {
                let mut acc = E::ZERO;
                for &(chunk_offset, mu) in members {
                    let idx = ((chunk_offset + chunk_k) << chunk_vars) + local_idx;
                    if let Some(&c) = cells.get(idx)
                        && c != 0
                    {
                        acc += mu.scale(Fq::reduce(c));
                    }
                }
                acc
            }
        }
    };

    let mut push_round = |sums: [E; 2], claim: &mut E, messages: &mut Vec<KeyRound>, point: &mut Vec<E>| -> E {
        let [c0, c2] = sums;
        let c1 = *claim - (c0 + c0) - c2;
        let coeffs = [c0, c1, c2];
        let challenge = transcript.round(&coeffs);
        *claim = eval(&coeffs, challenge);
        messages.push(coeffs);
        point.push(challenge);
        challenge
    };

    let mut flat_chunks: Vec<(usize, usize)> = Vec::new();
    let mut group_starts: Vec<usize> = Vec::with_capacity(groups.len());
    for (gi, g) in groups.iter().enumerate() {
        group_starts.push(flat_chunks.len());
        for k in 0..g.num_chunks {
            flat_chunks.push((gi, k));
        }
    }
    let total_chunks = flat_chunks.len();

    let r0_sums = crate::support::par::on_large_stacks(|| {
        flat_chunks
            .par_iter()
            .map(|&(gi, k)| {
                let group = &groups[gi];
                let g_slice = &group.g[k * chunk_len..(k + 1) * chunk_len];
                let mut acc = [ProductSum::default(); 2];
                for p in 0..half_chunk {
                    let w0 = member_sum(&group.members, k, 2 * p);
                    let w1 = member_sum(&group.members, k, 2 * p + 1);
                    let g0 = g_slice[2 * p];
                    let g1 = g_slice[2 * p + 1];
                    acc[0].add(w0, g0);
                    acc[1].add(w1 - w0, g1 - g0);
                }
                acc.map(ProductSum::value)
            })
            .reduce(|| [E::ZERO; 2], add)
    });
    let r0 = push_round(r0_sums, &mut claim, &mut messages, &mut point);

    let g_chunk_vals: Vec<E>;
    if chunk_vars == 1 {
        g_chunk_vals = flat_chunks
            .iter()
            .map(|&(gi, k)| {
                let g_slice = &groups[gi].g[k * 2..(k + 1) * 2];
                g_slice[0] + (g_slice[1] - g_slice[0]) * r0
            })
            .collect();
    } else {
        let mut entries = pair_pool.pop().unwrap_or_default();
        entries.resize(total_chunks * half_chunk, [E::ZERO; 2]);
        let r1_sums = crate::support::par::on_large_stacks(|| {
            entries
                .par_chunks_exact_mut(half_chunk)
                .zip(&flat_chunks)
                .map(|(buf, &(gi, k))| {
                    let group = &groups[gi];
                    let g_slice = &group.g[k * chunk_len..(k + 1) * chunk_len];
                    let mut acc = [ProductSum::default(); 2];
                    for q in 0..(half_chunk / 2) {
                        let p0 = 2 * q;
                        let p1 = p0 + 1;
                        let w00 = member_sum(&group.members, k, 2 * p0);
                        let w01 = member_sum(&group.members, k, 2 * p0 + 1);
                        let g00 = g_slice[2 * p0];
                        let g01 = g_slice[2 * p0 + 1];
                        let wl = w00 + (w01 - w00) * r0;
                        let gl = g00 + (g01 - g00) * r0;
                        let w10 = member_sum(&group.members, k, 2 * p1);
                        let w11 = member_sum(&group.members, k, 2 * p1 + 1);
                        let g10 = g_slice[2 * p1];
                        let g11 = g_slice[2 * p1 + 1];
                        let wh = w10 + (w11 - w10) * r0;
                        let gh = g10 + (g11 - g10) * r0;
                        buf[2 * q] = [wl, gl];
                        buf[2 * q + 1] = [wh, gh];
                        acc[0].add(wl, gl);
                        acc[1].add(wh - wl, gh - gl);
                    }
                    acc.map(ProductSum::value)
                })
                .reduce(|| [E::ZERO; 2], add)
        });

        let mut sums = r1_sums;
        let mut width = half_chunk;
        for _ in 1..(chunk_vars - 1) {
            let challenge = push_round(sums, &mut claim, &mut messages, &mut point);
            let next_width = width / 2;
            sums = crate::support::par::on_large_stacks(|| {
                entries
                    .par_chunks_exact_mut(half_chunk)
                    .map(|buf| bind_and_sum(&mut buf[..width], challenge))
                    .reduce(|| [E::ZERO; 2], add)
            });
            width = next_width;
        }

        let last_low = push_round(sums, &mut claim, &mut messages, &mut point);
        g_chunk_vals = entries
            .chunks_exact(half_chunk)
            .map(|buf| {
                let [_, g0] = buf[0];
                let [_, g1] = buf[1];
                g0 + (g1 - g0) * last_low
            })
            .collect();
        pair_pool.push(entries);
    }

    let mut group_members: Vec<(usize, Vec<(usize, E)>)> = Vec::with_capacity(groups.len());
    let mut recycled_g: Vec<Vec<E>> = Vec::with_capacity(groups.len());
    for group in groups.drain(..) {
        group_members.push((group.num_chunks, group.members));
        if let Some(buf) = alloc::sync::Arc::into_inner(group.g) {
            recycled_g.push(buf);
        }
    }

    let hi_len = 1usize << hi_vars;
    let eq_lo = crate::support::sumcheck::eq_table(&point, 1);
    let mut w_hi = alloc::vec![E::ZERO; hi_len];
    let mut g_hi = alloc::vec![E::ZERO; hi_len];

    let mut chunk_jobs: Vec<(usize, usize, E)> = Vec::new();
    for (gi, (num_chunks, members)) in group_members.iter().enumerate() {
        let base = group_starts[gi];
        for &(chunk_offset, mu) in members {
            for k in 0..*num_chunks {
                chunk_jobs.push((chunk_offset + k, base + k, mu));
            }
        }
    }
    let w_chunk_vals: Vec<(usize, E, E)> = crate::support::par::on_large_stacks(|| {
        chunk_jobs
            .par_iter()
            .map(|&(slot, flat_idx, mu)| {
                let start = slot << chunk_vars;
                let w_val = match witness {
                    super::prover::WitnessCells::Signed(digits) => {
                        let end = (start + chunk_len).min(digits.len());
                        let mut sum = E::ZERO;
                        if start < end {
                            for (&d, &ew) in digits[start..end].iter().zip(&eq_lo) {
                                if d == 1 {
                                    sum += ew;
                                } else if d == -1 {
                                    sum -= ew;
                                } else if d != 0 {
                                    sum += ew.scale(Fq::from_i64(i64::from(d)));
                                }
                            }
                        }
                        sum
                    }
                    super::prover::WitnessCells::Field(cells) => {
                        let end = (start + chunk_len).min(cells.len());
                        let mut sum = E::ZERO;
                        if start < end {
                            for (&c, &ew) in cells[start..end].iter().zip(&eq_lo) {
                                if c != 0 {
                                    sum += ew.scale(Fq::reduce(c));
                                }
                            }
                        }
                        sum
                    }
                };
                (slot, w_val, mu * g_chunk_vals[flat_idx])
            })
            .collect()
    });
    for (slot, w_val, g_val) in w_chunk_vals {
        w_hi[slot] = w_val;
        g_hi[slot] = g_val;
    }

    if hi_vars == 0 {
        return (messages, point, w_hi[0], recycled_g, pair_pool);
    }
    let (hi_msgs, hi_point, witness_value) = prove_product(transcript, w_hi, g_hi, claim, hi_vars);
    messages.extend(hi_msgs);
    point.extend(hi_point);
    (messages, point, witness_value, recycled_g, pair_pool)
}

pub(crate) fn check_round(coefficients: &[E], challenge: E, claim: E) -> Result<E, CompressError> {
    if coefficients[0] + coefficients.iter().fold(E::ZERO, |sum, &c| sum + c) != claim {
        return Err(CompressError::Rejected("a sum-check round differs from its claim"));
    }
    Ok(eval(coefficients, challenge))
}

/// The verifier's check of the rounds at their challenges `point`, which the transcript drew, from
/// `claim`, for the argument's two sum-checks and each fresh one: each round's `g(0) + g(1)` is the running claim. Returns the last round's value at its
/// challenge.
pub(crate) fn check<R: AsRef<[E]>>(rounds: &[R], point: &[E], mut claim: E) -> Result<E, CompressError> {
    for (coefficients, &challenge) in rounds.iter().zip(point) {
        claim = check_round(coefficients.as_ref(), challenge, claim)?;
    }
    Ok(claim)
}

#[cfg(test)]
mod product_sum_tests {
    use super::*;

    #[test]
    fn product_sum_matches_naive_at_max_field_values_and_carries() {
        const MAX_COUNT: usize = 1 << 14;
        #[cfg(feature = "prover")]
        assert_eq!(MAX_COUNT, PAIRS_PER_TASK);

        let q_m1 = Fq::from_canonical(pgl_arith::Q - 1).unwrap();
        let q_m2 = Fq::from_canonical(pgl_arith::Q - 2).unwrap();
        let max_e = E { re: q_m1, im: q_m1 };
        let near_max = E { re: q_m2, im: q_m1 };
        let mixed_a = E { re: q_m1, im: Fq::ONE };
        let mixed_b = E { re: Fq::ONE, im: q_m2 };

        assert_eq!(ProductSum::default().value(), E::ZERO);

        for count in [1, 2, 17, 256, MAX_COUNT] {
            let mut sum = ProductSum::default();
            let mut naive = E::ZERO;
            for _ in 0..count {
                sum.add(max_e, max_e);
                naive += max_e * max_e;
            }
            assert_eq!(sum.value(), naive, "max_e * max_e repeated {count} times");
        }

        let pairs = [
            (max_e, max_e),
            (near_max, max_e),
            (max_e, mixed_a),
            (mixed_b, near_max),
            (mixed_a, mixed_b),
            (E { re: q_m2, im: q_m2 }, E { re: q_m1, im: q_m2 }),
            (E { re: Fq::ONE, im: q_m1 }, E { re: q_m1, im: Fq::ONE }),
        ];
        for count in [1, 2, 17, 256, MAX_COUNT] {
            let mut sum = ProductSum::default();
            let mut naive = E::ZERO;
            for i in 0..count {
                let (l, r) = pairs[i % pairs.len()];
                sum.add(l, r);
                naive += l * r;
            }
            assert_eq!(sum.value(), naive, "mixed max/near-max/one sequence len {count}");
        }
    }
}

#[cfg(all(test, feature = "prover"))]
mod signed_pair_tests {
    use super::*;
    #[test]
    fn signed_pairs_match_field_lines_with_padding_and_extreme_digits() {
        let mut seed = 0x3feda87abd_u64;
        let mut word = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            Fq::reduce(seed)
        };
        let mut weights: Vec<_> = (0..2 * PAIRS_PER_TASK).map(|_| E { re: word(), im: word() }).collect();
        weights[0] = E { re: -Fq::ONE, im: Fq::ONE };
        let digits: Vec<_> = (0..weights.len()).map(|i| i as i8).collect();
        for len in [0, 1, 2, 11, digits.len() - 1, digits.len()] {
            let d = &digits[..len];
            let mut expected = [[E::ZERO; 3]; 2];
            for (p, &[lo, hi]) in weights.as_chunks::<2>().0.iter().enumerate() {
                let x = |j: usize| Fq::from_i64(i64::from(d.get(j).copied().unwrap_or(0)));
                let a = x(p * 2);
                let b = x(p * 2 + 1);
                expected[0][0] += lo.scale(a);
                expected[0][1] += (hi - lo).scale(b - a);
                expected[1][1] += (hi + hi - lo).scale(b + b - a);
            }
            expected[1][0] = expected[0][0];
            assert_eq!(signed_pair_sums::<false>(&weights, d), expected[0]);
            assert_eq!(signed_pair_sums::<true>(&weights, d), expected[1]);
            let mut tiled = SignedPairSums::default();
            for (block, lanes) in weights.chunks(pgl_arith::D).enumerate() {
                tiled.accumulate::<false>(lanes, d.get(block * pgl_arith::D..).unwrap_or_default());
            }
            assert_eq!(tiled.values(), expected[0]);
        }
    }
}

#[cfg(all(test, feature = "prover"))]
mod fresh_only_tests {
    use super::*;

    struct Deterministic(u64);
    impl Rounds<3> for Deterministic {
        fn round(&mut self, coeffs: &[E; 3]) -> E {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407 ^ coeffs[0].re.get());
            E { re: Fq::reduce(self.0), im: Fq::reduce(self.0.rotate_left(17)) }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_pointer_width = "64", target_feature = "neon"))]
    #[test]
    fn arm64_matches_rust_on_in_place_folds_and_both_round_coefficients() {
        use pgl_arith::Q;
        let edges = [0, 1, 2, 58, 59, 60, Q / 2, Q / 2 + 1, Q - 60, Q - 2, Q - 1];
        let mut seed = 0xa8d7_f72d_381b_8e43u64;
        let mut field = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            Fq::reduce(seed)
        };
        let mut element = || E { re: field(), im: field() };
        let compare = |mut rows: Vec<[E; 2]>, challenge: E| {
            let mut rust = rows.clone();
            assert_eq!(bind_and_sum(&mut rows, challenge), bind_and_sum_rust(&mut rust, challenge));
            assert_eq!(rows, rust);
        };
        for re in edges {
            for im in edges {
                let challenge = E { re: Fq::reduce(re), im: Fq::reduce(im) };
                let rows = (0..256).map(|i| {
                    let value = |j: usize| Fq::reduce(edges[j % edges.len()]);
                    [E { re: value(i), im: value(i / 11) }, E { re: value(3 * i), im: value(7 * i) }]
                }).collect();
                compare(rows, challenge);
            }
        }
        let max = E { re: Fq::reduce(Q - 1), im: Fq::reduce(Q - 1) };
        compare(alloc::vec![[max; 2]; 1 << 14], max);
        for n in [0, 4, 8, 12, 28, 1024, 16380, 16384] {
            compare((0..n).map(|_| [element(), element()]).collect(), element());
        }
    }

    #[test]
    fn prove_fresh_only_matches_dense_across_partial_chunks() {
        compare_with_dense(|t, w, g, c, r, k| prove_fresh_only(t, w, g, c, r, k, Vec::new()));
    }

    #[cfg(all(feature = "metal", target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[ignore = "requires a hardware Metal device"]
    fn masked_metal_fresh_rounds_match_dense_across_partial_chunks() {
        let gpu = pgl_metal::ProductSumcheck::new().unwrap();
        compare_with_dense(|t, w, g, c, r, k| {
            let ((messages, point, value), weights) = prove_metal_fresh(&gpu, t, w, g, c, r, k).unwrap();
            (messages, point, value, weights, Vec::new())
        });
    }

    #[cfg(all(feature = "metal", target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[ignore = "requires a hardware Metal device"]
    fn metal_product_matches_the_cpu_over_an_uneven_table() {
        let gpu = pgl_metal::ProductSumcheck::new().unwrap();
        let cells = |n: u64, salt: u64| (0..n).map(|i| E { re: Fq::reduce(i * salt + 7), im: Fq::reduce(i ^ salt) }).collect::<Vec<_>>();
        let (values, weights) = (cells(13, 991), cells(9, 77));
        let claim = values.iter().zip(&weights).fold(E::ZERO, |sum, (&v, &w)| sum + v * w);
        let expected = prove_product(&mut Deterministic(5), values.clone(), weights.clone(), claim, 4);
        assert_eq!(prove_metal_product(&gpu, &mut Deterministic(5), values, weights, claim, 4).unwrap(), expected);
    }

    fn compare_with_dense(prove: impl FnOnce(&mut Deterministic, &super::super::prover::WitnessCells, Vec<FreshGroup>, E, usize, usize) -> FreshSumcheckOutput) {
        let chunk_vars = 8usize;
        let chunk_len = 1usize << chunk_vars;
        let rounds = 13usize;
        let n0 = 11usize;
        let n1 = 7usize;
        let mut cells = alloc::vec![Fq::ZERO; 1 << rounds];
        for i in 0..(n0 * chunk_len - 17) {
            cells[i] = Fq::reduce((i * 13 + 7) as u64);
            cells[n0 * chunk_len + i] = Fq::reduce((i * 19 + 3) as u64);
        }
        for i in 0..(n1 * chunk_len - 29) {
            cells[(2 * n0) * chunk_len + i] = Fq::reduce((i * 23 + 5) as u64);
        }
        let g0: Vec<E> = (0..n0 * chunk_len).map(|i| E { re: Fq::reduce((i * 5 + 1) as u64), im: Fq::reduce((i * 3 + 2) as u64) }).collect();
        let g1: Vec<E> = (0..n1 * chunk_len).map(|i| E { re: Fq::reduce((i * 9 + 7) as u64), im: Fq::reduce((i * 2 + 5) as u64) }).collect();
        let mu = E { re: Fq::reduce(42), im: Fq::reduce(99) };
        let mu2 = mu * mu;
        let w_dense: Vec<E> = cells.iter().copied().map(E::from_base).collect();
        let mut g_dense = alloc::vec![E::ZERO; 1 << rounds];
        for i in 0..n0 * chunk_len {
            g_dense[i] = g0[i];
            g_dense[n0 * chunk_len + i] = mu * g0[i];
        }
        for i in 0..n1 * chunk_len {
            g_dense[(2 * n0) * chunk_len + i] = mu2 * g1[i];
        }
        let claim = w_dense.iter().zip(&g_dense).fold(E::ZERO, |acc, (&w, &g)| acc + w * g);
        let mut t1 = Deterministic(12345);
        let (dense_msgs, dense_pt, dense_val) = prove_product(&mut t1, w_dense, g_dense, claim, rounds);

        let witness = super::super::prover::WitnessCells::Field(alloc::sync::Arc::new(cells.into_iter().map(Fq::get).collect()));
        let groups = alloc::vec![
            FreshGroup { g: g0.into(), num_chunks: n0, members: alloc::vec![(0, E::ONE), (n0, mu)] },
            FreshGroup { g: g1.into(), num_chunks: n1, members: alloc::vec![(2 * n0, mu2)] },
        ];
        let mut t2 = Deterministic(12345);
        let (fast_msgs, fast_pt, fast_val, _, _) = prove(&mut t2, &witness, groups, claim, rounds, chunk_vars);
        assert_eq!(fast_msgs, dense_msgs, "round messages differ");
        assert_eq!(fast_pt, dense_pt, "challenge points differ");
        assert_eq!(fast_val, dense_val, "witness value differs");
    }
}
