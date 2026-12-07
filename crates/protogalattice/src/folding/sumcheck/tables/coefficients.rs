//! # The coefficient rounds' tables
//!
//! The coefficient rounds act inside each ring element's 64 lanes. `w₁`, `w₀` and the rows `M_l z`
//! are one ring element a position, `M_l z`'s 64 rows of element `p` in F_q, and with `j` bits
//! bound at `ρ` a slot's entry is `Σ_{b<2^j} eq(ρ, b) c_{t 2^j + b}` (`folding::claims::merged::prover::entry`). `w₁`'s
//! range term is DR-015's kernel on its digits (`range_front`), and `F` is read on each slot pair's
//! lines, in F_q in round 0. Summed over the positions, the accumulator's terms are tables of the
//! 64 slots alone: the witness claim's is `K̃_{0,a} · X̃_{0,a}`, `X_{0,a}` the carried claim at
//! `r`, and since `e_a(t + 64p) = coord_a(eq(r_lo, t) · eq(r_hi, p))` splits as
//! `Σ L_b(t) H_{b'}(p)`, the matrix claims' is `Σ L̃_b · Ũ'_{a,b'}` with
//! `U'_{a,b'}(t) = Σ_p H_{b'}(p) U_a(t + 64p)`. The range term has degree at most `2b`. For ternary
//! digits, four samples determine the cubic before the shared linear equality factor is applied.
//! `F` is summed on elements with rows.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use pgl_arith::{D, E, Fq, LOG_SLOTS, Ring, Rq};

use super::positions::Positions;
use super::{MatrixRows, Slots};
use crate::support::backend::{Secret, SecretVec, chunks, split};
use crate::folding::claims::merged::prover::{Power, add, entry, extend, f_at, fill, halve, kept, range_front, range_lines};
use crate::support::sumcheck::fold_table;

/// The coefficient rounds' tables: the whole-cube ones read in place by element, the 64-slot
/// ones, and what the position tables are made of when the last coefficient bit is bound.
type GateValues = ([Secret<E>; 3], [Secret<E>; 8]);

pub(super) struct Coefficients<'a> {
    pub(super) f: Vec<Power>,
    pub(super) b: usize,
    pub(super) gamma: E,
    pub(super) threads: usize,
    pub(super) m: usize,
    /// Coefficient bits not yet bound.
    pub(super) lo_bits: usize,
    /// `eq_table(ρ)` for the coefficient bits bound so far.
    pub(super) lo_eq: Vec<E>,
    /// `eq(·, α_lo)`, halved a coefficient bit at a time, and `eq(·, α_hi)` over the positions the
    /// rounds sum, those up to the last that holds an element of `w₁` or a row.
    pub(super) eq_lo: Vec<E>,
    pub(super) eq_hi: Vec<E>,
    /// Challenges for the shared equality factor, coefficient bits followed by position bits.
    pub(super) alpha: Vec<E>,
    pub(super) r_hi: &'a [E],
    pub(super) signed: &'a [[i8;D]],
    pub(super) w1: &'a [Secret<Rq>],
    /// After two coefficient binds, each ring holds 16 extension values.
    /// Each subsequent round reads and folds the live prefix in place.
    pub(super) bound_digits: SecretVec<[Secret<E>; D / 4]>,
    pub(super) compact_digits: Option<CompactDigits>,
    pub(super) range_polys: Option<SecretVec<E>>,
    pub(super) low_polys: Option<SecretVec<E>>,
    pub(super) low_values: Option<[Secret<E>;3]>,
    pub(super) active_seventh: Vec<usize>,
    pub(super) fused_gate: bool,
    pub(super) seventh_moments: bool,
    pub(super) gate_cache: Option<GateValues>,
    pub(super) fused_range: bool,
    pub(super) range_cache: Option<[Secret<E>; 4]>,
    pub(super) w0: &'a [Secret<Rq>],
    pub(super) w0_live: usize,
    /// `M_l z`: element `p` holds rows `64p..64p + 64`, up to the last element with a row.
    /// For the fixed gate A·B−C+S⁷, mark blocks containing an S entry in either matrix partition.
    pub(super) power_rows: Option<Vec<bool>>,
    pub(super) power_slots: Option<Vec<u64>>,
    pub(super) boolean_columns: &'a [Option<u32>],
    /// Each ring element holds 64 consecutive rows of a matrix applied to the assignment.
    pub(super) mats: Vec<MatrixRows>,
    /// The witness claim's two terms `K_{0,a} · X_{0,a}`, then the matrix claims' four
    /// `L_b · U'_{a,b'}`: `(L_0, U'_{0,0}, 1)`, `(L_1, U'_{0,1}, 2)`, `(L_0, U'_{1,1}, 1)`, `(L_1, U'_{1,0}, 1)`.
    pub(super) slots: Vec<Slots>,
    /// The rows' reads `u_a(y)` (`claims::prover::row_reads`), for the matrix claims' position tables.
    pub(super) reads: SecretVec<E>,
    /// The columns that do not fit their spans, added to round 0's value at 0.
    pub(super) outside: Secret<Fq>,
}

pub(super) struct CompactDigits {
    values: SecretVec<E>,
    lanes: usize,
    pub(super) rows: usize,
}

impl CompactDigits {
    const STRIPE_ROWS: usize = 64;
    const STRIPE: usize = Self::STRIPE_ROWS * (D / 4);
    fn new(w1: &[Secret<Rq>], signed: &[[i8; D]], weights: &[[i64; 2]; 4], threads: usize) -> Self {
        let rows = signed.len().max(w1.len());
        let mut values = SecretVec::<E>::zeros(rows * (D / 4));
        let mut stripes: Vec<_> = values.chunks_mut(Self::STRIPE).collect();
        chunks(threads, &mut stripes, |first, stripes| {
            for (stripe, cells) in (first..).zip(stripes) {
                for (p, dst) in (stripe * Self::STRIPE_ROWS..).zip(cells.as_chunks_mut::<{ D / 4 }>().0) {
                    let words = match signed.get(p) {
                        Some(d) => Secret::<Rq>::bind_signed_four(&d.map(i64::from), weights),
                        None => w1[p].bind_four_digits(weights),
                    };
                    dst.copy_from_slice(&words);
                }
            }
        });
        Self { values, lanes: D / 4, rows }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_with_range(
        &mut self,
        lanes: usize,
        w1: &[Secret<Rq>],
        signed: &[[i8; D]],
        weights: &[[i64; 2]; 4],
        challenge: E,
        hi: &[E],
        threads: usize,
        known_endpoints: bool,
    ) -> SecretVec<E> {
        let stripe_count = self.rows.div_ceil(Self::STRIPE_ROWS);
        let task_stripes = stripe_count.div_ceil(threads.max(1) * 8).max(1);
        let rows_per_task = task_stripes * Self::STRIPE_ROWS;
        let terms = 2 * lanes;
        let mut partials = SecretVec::zeros(stripe_count.div_ceil(task_stripes) * terms);
        let mut tasks: Vec<_> = self.values.chunks_mut(task_stripes * Self::STRIPE).zip(partials.chunks_mut(terms)).collect();
        let initialize = lanes == D / 4;
        let known = if known_endpoints { 2 } else { 0 };
        chunks(threads, &mut tasks, |first, tasks| {
            for (task, (cells, out)) in (first..).zip(tasks) {
                let mut sums = [crate::support::backend::RangeProduct::default(); 32];
                for (stripe, storage) in cells.chunks_mut(Self::STRIPE).enumerate() {
                    let first_row = task * rows_per_task + stripe * Self::STRIPE_ROWS;
                    for row in 0..storage.len() / (D / 4) {
                        let index = first_row + row;
                        let start = row * lanes;
                        if initialize {
                            let bound = match signed.get(index) {
                                Some(d) => Secret::<Rq>::bind_signed_four(&d.map(i64::from), weights),
                                None => w1[index].bind_four_digits(weights),
                            };
                            storage[start..start + lanes].copy_from_slice(&bound);
                        } else {
                            for i in start..start + lanes {
                                let lo = storage[2 * i];
                                storage[i] = lo + (storage[2 * i + 1] - lo) * challenge;
                            }
                        }
                        let w = hi[index];
                        let scale = [w.re.get(), w.im.get(), (w.im + w.im).get()];
                        for (pair, sums) in storage[start..start + lanes].as_chunks::<2>().0.iter().zip(sums.as_chunks_mut::<4>().0.iter_mut()) {
                            let slope = pair[1] - pair[0];
                            let mut value = if known == 2 { pair[1] + slope } else { pair[0] };
                            for sum in &mut sums[known..] {
                                sum.accumulate(value.ternary_range(), scale);
                                value = value + slope;
                            }
                        }
                    }
                }
                for (out, sum) in out.iter_mut().zip(sums) {
                    *out = sum.value();
                }
            }
        });
        self.lanes = lanes;
        let mut polys = SecretVec::zeros(terms);
        for task in partials.chunks_exact(terms) {
            for (out, x) in polys.iter_mut().zip(task) {
                *out = *out + *x;
            }
        }
        polys
    }

    #[inline]
    fn get(&self, p: usize) -> Option<&[Secret<E>]> {
        if p >= self.rows {
            return None;
        }
        let start = (p / Self::STRIPE_ROWS) * Self::STRIPE + (p % Self::STRIPE_ROWS) * self.lanes;
        Some(&self.values[start..start + self.lanes])
    }

    fn bind(&mut self, r: E, threads: usize) {
        let next = self.lanes / 2;
        let mut stripes: Vec<_> = self.values.chunks_mut(Self::STRIPE).collect();
        chunks(threads, &mut stripes, |_, stripes| {
            for cells in stripes {
                let length = cells.len() / (D / 4) * next;
                for i in 0..length {
                    let lo = cells[2 * i];
                    let hi = cells[2 * i + 1];
                    cells[i] = lo + (hi - lo) * r;
                }
            }
        });
        self.lanes = next;
    }
}

/// `(P_{2y}, P_{2y+1} − P_{2y})`, a public table's line through slot pair `y`.
fn line_of(v: &[E], y: usize) -> (E, E) {
    (v[2 * y], v[2 * y + 1] - v[2 * y])
}

impl Coefficients<'_> {
    pub(super) fn prepare_low_gate(&mut self, lanes: usize, challenge: Option<E>) {
        let rows = self.mats[0].len();
        let previous = self.low_polys.as_deref();
        let (polys, values) = if let Some(r) = challenge {
            low_polynomials(
                lanes,
                rows,
                &self.eq_hi,
                &self.eq_lo,
                self.boolean_columns,
                previous,
                r,
                self.threads,
                |l, p, i| self.mats[l][p].bound_matrix_entry(i),
                |x| x,
            )
        } else {
            low_polynomials(
                lanes,
                rows,
                &self.eq_hi,
                &self.eq_lo,
                self.boolean_columns,
                None,
                E::ZERO,
                self.threads,
                |l, p, i| self.mats[l][p].coeff(i),
                Secret::<E>::from_base,
            )
        };
        self.low_polys = Some(polys);
        self.low_values = Some(values);
    }

    pub(super) fn early_range(&mut self, first_bind: bool, r: E) {
        let terms = Secret::<Rq>::early_range_terms(self.w1, self.signed, &self.eq_hi, first_bind, self.threads);
        let width = if first_bind { 4 } else { 1 };
        let powers = [E::ONE, r, r * r, r * r * r];
        let mut polys = SecretVec::zeros(2 * self.eq_lo.len());
        for (samples, terms) in polys.as_chunks_mut::<4>().0.iter_mut().zip(terms.chunks_exact(2 * width)) {
            for (dst, coeffs) in samples[2..].iter_mut().zip(terms.chunks_exact(width)) {
                *dst = coeffs.iter().zip(powers).fold(Secret::new(E::ZERO), |acc, (c, w)| acc + *c * w);
            }
        }
        let (polys, weighted) = finish_range_polynomials(polys, &self.eq_lo, self.range_polys.as_deref(), r);
        self.range_cache = Some(weighted);
        self.range_polys = Some(polys);
    }

    /// A coefficient bit's round at the points `0, …, points − 1`: over the positions with a live
    /// entry, `eq_hi[p] · Σ_y (NC(w̃₁) + γ·F) · eq_lo` on element `p`'s slot pairs, then the slot
    /// terms, `γ² · Σ coef · Σ_y P̃ · S̃`, three sums a pair as in the position rounds. `w₁`'s range
    /// term is `range_front`'s, and `F` reads each matrix's line through the pair, in F_q in round 0,
    /// where no coefficient bit is bound. In round 0 the count of columns that do not fit their
    /// spans is added at 0, so an assignment that does not fit fails the round's sum
    /// (`ProveError::RoundSum`).
    pub(super) fn evals(&self, points: usize) -> SecretVec<E> {
        let pairs = 1 << (self.lo_bits - 1);
        // Sum the cubic range polynomial over the remaining slot bits. The equality
        // factor for the current bit is common to every pair, so four samples recover
        // this sum before that linear factor is applied.
        let remaining_eq: Vec<_> = self.eq_lo.as_chunks::<2>().0.iter().map(|pair| pair[0] + pair[1]).collect();
        let factored = self.b == 2;
        let constant_lines: Vec<_> = if factored {
            remaining_eq.iter().flat_map(|&weight| [weight, weight]).collect()
        } else { Vec::new() };
        let known = points.min(if factored { 4 } else { 2 * self.b + 1 });
        let lines = range_lines(if factored { &constant_lines } else { &self.eq_lo }, &self.lo_eq, self.lo_bits, known, self.b);
        let digit_lines = if factored && !self.signed.is_empty() && self.range_cache.is_none() && std::env::var_os("PGL_WORD_DOT").is_some() {
            crate::support::backend::DigitLines::prepare(&lines)
        } else {
            None
        };
        // `eq_lo`'s line through pair `y` at each point, `[x · pairs + y]`.
        let eq_lines: Vec<E> = (0..points)
            .flat_map(|x| {
                let x = E::from_base(Fq::reduce(x as u64));
                (0..pairs).map(move |y| (x, y))
            })
            .map(|(x, y)| {
                let (at, slope) = line_of(&self.eq_lo, y);
                at + slope * x
            })
            .collect();
        let (live1, row_elements) = (self.w1.len().max(self.signed.len()), self.mats.first().map_or(0, |t| t.len()));
        // `Σ_p eq_hi · Σ_y NC(w̃₁) · eq_lo` at the first `known` points, then `Σ_p eq_hi · Σ_y F · eq_lo`
        // at every point, on the positions with a row.
        let moments = self.seventh_moments && self.gate_cache.is_none() && points >= 8;
        let only_seventh = self.low_values.is_some() && self.range_cache.is_some();
        let low_points = if self.power_rows.is_some() { 3 } else { 0 };
        let work = |out: &mut SecretVec<E>, positions: Range<usize>| {
            let (range, fs) = out.split_at_mut(known);
            let (fs, low) = fs.split_at_mut(points);
            let mut front = SecretVec::<E>::zeros(known);
            let mut f = SecretVec::<E>::zeros(points.max(low_points));
            for index in positions {
                let p = if only_seventh { self.active_seventh[index] } else { index };
                if self.range_cache.is_none() && p < live1 {
                    let bound =
                        self.compact_digits.as_ref().and_then(|d| d.get(p)).or_else(|| self.bound_digits.get(p).map(|x| x.entries().as_slice()));
                    if let (Some(row), crate::folding::claims::merged::prover::Lines::Bound(_, eq)) = (bound, &lines) {
                        Secret::<Rq>::bound_digit_entries(&row[..2 * pairs], self.b, eq, &mut front);
                    } else if let (Some(d),Some(weights))=(self.signed.get(p),&digit_lines) {
                        weights.evaluate(d,&mut front);
                    } else if let Some(d)=self.signed.get(p) {
                        range_front(&Secret::<Rq>::from_signed(d), self.b, &lines, &mut front);
                    } else {
                        range_front(&self.w1[p], self.b, &lines, &mut front);
                    }
                    for (o, v) in range.iter_mut().zip(front.iter()) {
                        *o = *o + *v * self.eq_hi[p];
                    }
                }
                if self.gate_cache.is_none() && p < row_elements {
                    if self.low_values.is_some() && self.power_slots.as_ref().unwrap()[p] == 0 {
                        continue;
                    }
                    let power = self.power_rows.as_ref().map(|blocks| blocks[p]);
                    if let Some(masks) = &self.power_slots
                        && masks[p] != 0
                    {
                        let bit_group = LOG_SLOTS + 1 - self.lo_bits;
                        let boolean = self.boolean_columns.get(p).is_some_and(Option::is_some);
                        let high = points.min(8);
                        let dst = &mut f[..high];
                        dst.fill(Secret::new(E::ZERO));
                        let values = if self.lo_bits == LOG_SLOTS {
                            let entry = |l: usize, i| self.mats[l][p].coeff(i);
                            seventh_front(moments, masks[p], bit_group, &remaining_eq, dst, |i| entry(3, i), Secret::<E>::from_base);
                            if self.low_values.is_some() {
                                [Secret::new(E::ZERO); 3]
                            } else {
                                low_gate(&remaining_eq, boolean, entry, Secret::<E>::from_base)
                            }
                        } else {
                            let entry = |l: usize, i| self.mats[l][p].bound_matrix_entry(i);
                            seventh_front(moments, masks[p], bit_group, &remaining_eq, dst, |i| entry(3, i), |x| x);
                            if self.low_values.is_some() { [Secret::new(E::ZERO); 3] } else { low_gate(&remaining_eq, boolean, entry, |x| x) }
                        };
                        for (o, v) in low.iter_mut().zip(values) {
                            *o = *o + v * self.eq_hi[p];
                        }
                        for (o, v) in fs.iter_mut().zip(dst.iter()) {
                            *o = *o + *v * self.eq_hi[p];
                        }
                        continue;
                    }
                    let (sum, f) = if power == Some(false) {
                        let values = if self.lo_bits == LOG_SLOTS {
                            low_gate(&remaining_eq, self.boolean_columns.get(p).is_some_and(Option::is_some),
                                |l, t| self.mats[l][p].coeff(t), Secret::<E>::from_base)
                        } else {
                            low_gate(&remaining_eq, self.boolean_columns.get(p).is_some_and(Option::is_some),
                                |l, t| self.mats[l][p].bound_matrix_entry(t), |x| x)
                        };
                        f[..3].copy_from_slice(&values);
                        (&mut *low, &f[..3])
                    } else {
                        let f = &mut f[..points];
                        f.fill(Secret::new(E::ZERO));
                        if power.is_some() && self.lo_bits == LOG_SLOTS {
                            gate_front(true, pairs, &eq_lines, f, |l, t| self.mats[l][p].coeff(t), Secret::<E>::from_base);
                        } else if power.is_some() {
                            gate_front(true, pairs, &eq_lines, f, |l, t| self.mats[l][p].bound_matrix_entry(t), |x| x);
                        } else {
                            self.f_front(p, pairs, points, &eq_lines, f);
                        }
                        (&mut *fs, &f[..])
                    };
                    for (o, v) in sum.iter_mut().zip(f.iter()) {
                        *o = *o + *v * self.eq_hi[p];
                    }
                }
            }
        };
        let matrix_count = if self.gate_cache.is_none() { row_elements } else { 0 };
        let iterations = if only_seventh {
            self.active_seventh.len()
        } else if self.range_cache.is_some() {
            matrix_count
        } else {
            live1.max(matrix_count)
        };
        let mut sums = split(self.threads, iterations, || SecretVec::zeros(known + points + low_points), work, add);
        if let Some(low) = &self.low_values {
            sums[known + points..].copy_from_slice(low);
        }
        if let Some((low, high)) = &self.gate_cache {
            let count = points.min(high.len());
            sums[known..known + count].copy_from_slice(&high[..count]);
            sums[known + points..].copy_from_slice(low);
        }
        let mut out = SecretVec::<E>::zeros(points);
        if let Some(cache) = &self.range_cache {
            out[..known].copy_from_slice(&cache[..known]);
        } else {
            out[..known].copy_from_slice(&sums[..known]);
        }
        extend(&mut out, known);
        let alpha = self.alpha[LOG_SLOTS - self.lo_bits];
        let bit_weight = |x: Fq| (E::ONE - alpha).scale(Fq::ONE - x) + alpha.scale(x);
        if factored {
            for (x, o) in out.iter_mut().enumerate() {
                *o = *o * bit_weight(Fq::reduce(x as u64));
            }
        }
        if self.power_slots.is_some() {
            let high = points.min(8);
            let mut seventh = SecretVec::<E>::zeros(points);
            let values = &sums[known..known + high];
            if moments {
                seventh[..8].copy_from_slice(&seventh_samples(values));
            } else {
                seventh[..high].copy_from_slice(values);
            }
            extend(&mut seventh, high);
            for (x, (o, v)) in out.iter_mut().zip(seventh.iter()).enumerate() {
                *o = *o + *v * (self.gamma * bit_weight(Fq::reduce(x as u64)));
            }
        } else {
            for (o, f) in out.iter_mut().zip(&sums[known..]) {
                *o = *o + *f * self.gamma;
            }
        }
        if low_points != 0 {
            let values = &sums[known + points..];
            for (x, o) in out.iter_mut().enumerate() {
                let x = Fq::reduce(x as u64);
                let value = values[0].scale(Fq::ONE - x) + values[1].scale(x) + values[2].scale(x * (x - Fq::ONE));
                *o = *o + value * (self.gamma * bit_weight(x));
            }
        }
        let gamma2 = self.gamma * self.gamma;
        for term in &self.slots {
            let (mut s0, mut s1, mut s2) = (Secret::new(E::ZERO), Secret::new(E::ZERO), Secret::new(E::ZERO));
            for y in 0..pairs {
                let (i, j) = (2 * y, 2 * y + 1);
                let (p, s) = (&term.public, &term.secret);
                s0 = s0 + s[i] * p[i];
                s1 = s1 + s[j] * p[j];
                s2 = s2 + (s[j] - s[i]) * (p[j] - p[i]);
            }
            for (x, o) in out.iter_mut().enumerate() {
                let x = E::from_base(Fq::reduce(x as u64));
                *o = *o + (s0 * (E::ONE - x) + s1 * x + s2 * (x * x - x)) * (term.coef * gamma2);
            }
        }
        if self.lo_bits == LOG_SLOTS {
            out[0] = out[0] + Secret::<E>::from_base(self.outside);
        }
        out
    }

    /// `F`'s part on element `p` into `f`: `Σ_y F(M_l z's lines) · eq_lo's line` at each point,
    /// `F` in F_q in round 0, whose entries are the rows themselves, and in E after it.
    fn f_front(&self, p: usize, pairs: usize, points: usize, eq_lines: &[E], f: &mut [Secret<E>]) {
        let mats = self.mats.len();
        if self.lo_bits == LOG_SLOTS {
            let mut v = vec![Secret::new(Fq::ZERO); 2 * mats];
            for y in 0..pairs {
                let (vals, d) = v.split_at_mut(mats);
                for ((x, d), t) in vals.iter_mut().zip(d.iter_mut()).zip(&self.mats) {
                    let (a, b) = (t[p].coeff(2 * y), t[p].coeff(2 * y + 1));
                    (*x, *d) = (a, b - a);
                }
                for (x, o) in f.iter_mut().enumerate() {
                    *o = *o + Secret::<E>::from_base(f_at(&self.f, vals)) * eq_lines[x * pairs + y];
                    vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
                }
            }
        } else {
            let mut v = vec![Secret::new(E::ZERO); 2 * mats];
            for y in 0..pairs {
                let (vals, d) = v.split_at_mut(mats);
                for ((x, d), t) in vals.iter_mut().zip(d.iter_mut()).zip(&self.mats) {
                    let a = entry(&t[p], 2 * y, &self.lo_eq);
                    (*x, *d) = (a, entry(&t[p], 2 * y + 1, &self.lo_eq) - a);
                }
                for x in 0..points {
                    f[x] = f[x] + f_at(&self.f, vals) * eq_lines[x * pairs + y];
                    vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
                }
            }
        }
    }

    /// Fix the current coefficient bit to `r`: `eq(ρ, ·)` takes one more variable, the next bit
    /// up, and `eq_lo` and every slot term halve.
    pub(super) fn bind(&mut self, r: E, fuse_final: bool) {
        let eq = &self.lo_eq;
        self.lo_eq = eq.iter().map(|&v| v * (E::ONE - r)).chain(eq.iter().map(|&v| v * r)).collect();
        let remaining = 1 << (self.lo_bits - 1);
        self.gate_cache = None;
        let dense_four = self.mats.len() == 4 && self.mats.iter().all(|m| m.offsets.is_empty() && m.entries.len() == self.mats[0].len());
        if self.fused_gate
            && !fuse_final
            && remaining >= 2
            && dense_four
            && let Some(power) = &self.power_rows
            && let Some(masks) = &self.power_slots
        {
            let [a, b, c, s] = self.mats.as_mut_slice() else { unreachable!() };
            let mut next_eq = self.eq_lo.clone();
            halve(&mut next_eq, r);
            let weights: Vec<E> = next_eq.as_chunks::<2>().0.iter().map(|p| p[0] + p[1]).collect();
            let bits = LOG_SLOTS + 2 - self.lo_bits;
            let zero = Secret::new(E::ZERO);
            const BLOCK: usize = 128;
            let mut tasks: Vec<_> = a
                .entries
                .chunks_mut(BLOCK)
                .zip(b.entries.chunks_mut(BLOCK))
                .zip(c.entries.chunks_mut(BLOCK))
                .zip(s.entries.chunks_mut(BLOCK))
                .enumerate()
                .map(|(i, (((a, b), c), s))| (i * BLOCK, [a, b, c, s], [zero; 3], [zero; 8]))
                .collect();
            chunks(self.threads, &mut tasks, |_, work| {
                for (first, mats, low, high) in work {
                    for j in 0..mats[0].len() {
                        let p = *first + j;
                        let boolean = self.boolean_columns.get(p).is_some_and(Option::is_some);
                        mats[0][j].bind_matrix_entries(remaining, r);
                        if !boolean {
                            mats[1][j].bind_matrix_entries(remaining, r);
                            mats[2][j].bind_matrix_entries(remaining, r);
                            if power[p] {
                                mats[3][j].bind_matrix_entries(remaining, r);
                            }
                        }
                        let entry = |m: usize, t| mats[m][j].bound_matrix_entry(t);
                        let vals = low_gate(&weights, boolean, entry, |v| v);
                        for (acc, val) in low.iter_mut().zip(vals) {
                            *acc = *acc + val * self.eq_hi[p];
                        }
                        if masks[p] != 0 {
                            let mut vals = [zero; 8];
                            seventh_front(false, masks[p], bits, &weights, &mut vals, |t| entry(3, t), |v| v);
                            for (acc, val) in high.iter_mut().zip(vals) {
                                *acc = *acc + val * self.eq_hi[p];
                            }
                        }
                    }
                }
            });
            let mut result = ([zero; 3], [zero; 8]);
            for (_, _, low, high) in tasks {
                for (acc, v) in result.0.iter_mut().zip(low) {
                    *acc = *acc + v;
                }
                for (acc, v) in result.1.iter_mut().zip(high) {
                    *acc = *acc + v;
                }
            }
            self.gate_cache = Some(result);
        } else if let Some(power) = &self.power_rows
            && !fuse_final
        {
            // Only A is read for uniform boolean gates. Other gates without S retain three
            // matrix entries. The same storage holds 64 base words or 32 extension values.
            const BLOCKS: usize = 128;
            let mut pieces: Vec<_> = self.mats.iter_mut().enumerate().flat_map(|(matrix, rows)| {
                let dense = rows.offsets.is_empty();
                rows.entries.chunks_mut(BLOCKS).enumerate().map(move |(i, part)| (matrix, i * BLOCKS, dense, part))
            }).collect();
            chunks(self.threads, &mut pieces, |_, pieces| {
                for (matrix, first, dense, part) in pieces {
                    for (p, row) in (*first..).zip(part.iter_mut()) {
                        if *dense && *matrix != 0 && self.boolean_columns.get(p).is_some_and(Option::is_some) { continue; }
                        if *dense && *matrix == 3 && !power[p] { continue; }
                        row.bind_matrix_entries(remaining, r);
                    }
                }
            });
        }
        // The one-bound range kernel still reads the original digits. Materialize the
        // shorter table when the next round can use it, using both sampled challenges.
        self.range_cache = None;
        let mut fused_polys = None;
        if !fuse_final
            && self.w0.is_empty()
            && self.b == 2
            && (2..=D / 4).contains(&remaining)
            && std::env::var_os("PGL_COMPACT_BOUND_DIGITS").is_some()
            && std::env::var_os("PGL_RANGE_ENDPOINTS").is_some()
            && std::env::var_os("PGL_STREAM_BOUND_RANGE").is_some()
        {
            let weights = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            let rows = self.signed.len().max(self.w1.len());
            let table = self.compact_digits.get_or_insert_with(|| CompactDigits { rows, lanes: D / 4, values: SecretVec::zeros(rows * (D / 4)) });
            fused_polys =
                Some(table.update_with_range(remaining, self.w1, self.signed, &weights, r, &self.eq_hi, self.threads, self.range_polys.is_some()));
        } else if remaining == D / 4 && self.w0.is_empty() && self.b == 2 && std::env::var_os("PGL_COMPACT_BOUND_DIGITS").is_some() {
            let weights = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            self.compact_digits = Some(CompactDigits::new(self.w1, self.signed, &weights, self.threads));
        } else if let Some(table) = &mut self.compact_digits {
            if !fuse_final {
                table.bind(r, self.threads);
            }
        } else if self.fused_range && self.b == 2 && self.w0.is_empty() && (2..=D / 4).contains(&remaining) {
            if remaining == D / 4 {
                self.bound_digits = SecretVec::zeros(self.w1.len().max(self.signed.len()));
            }
            let mut next_eq = self.eq_lo.clone();
            halve(&mut next_eq, r);
            let weights: [[u64; 3]; D / 4] = core::array::from_fn(|i| {
                let v = if 2 * i < next_eq.len() { next_eq[2 * i] + next_eq[2 * i + 1] } else { E::ZERO };
                [v.re.get(), v.im.get(), (v.im + v.im).get()]
            });
            let lines = [weights; 4];
            let lo: [[i64; 2]; 4] = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            const TILE: usize = 256;
            let mut parts: Vec<_> =
                self.bound_digits.chunks_mut(TILE).enumerate().map(|(i, rows)| (i * TILE, rows, [Secret::new(E::ZERO); 4])).collect();
            chunks(self.threads, &mut parts, |_, work| {
                for (first, rows, sum) in work {
                    for (p, row) in (*first..).zip(rows.iter_mut()) {
                        if remaining == D / 4 {
                            let next = if let Some(digit) = self.signed.get(p) {
                                Secret::<Rq>::bind_signed_four(&digit.map(i64::from), &lo)
                            } else {
                                self.w1[p].bind_four_digits(&lo)
                            };
                            *row = Secret::new(next);
                        } else {
                            fold_table(&mut row.entries_mut()[..2 * remaining], &Secret::new(r));
                        }
                        let mut front = [Secret::new(E::ZERO); 4];
                        Secret::<Rq>::bound_digit_entries(&row.entries()[..remaining], 2, &lines, &mut front);
                        for (acc, value) in sum.iter_mut().zip(front) {
                            *acc = *acc + value * self.eq_hi[p];
                        }
                    }
                }
            });
            let mut result = [Secret::new(E::ZERO); 4];
            for (_, _, part) in parts {
                for (acc, value) in result.iter_mut().zip(part) {
                    *acc = *acc + value;
                }
            }
            self.range_cache = Some(result);
        } else if self.b == 2 && remaining == D / 4 && self.w0.is_empty() {
            let weights = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            let mut bound = SecretVec::zeros(self.w1.len().max(self.signed.len()));
            chunks(self.threads, &mut bound, |first, part| {
                if !self.signed.is_empty() {
                    for (cell,digit) in part.iter_mut().zip(&self.signed[first..]) {
                        *cell=Secret::new(Secret::<Rq>::bind_signed_four(&digit.map(i64::from),&weights));
                    }
                    return;
                }
                for (cell, digit) in part.iter_mut().zip(&self.w1[first..]) {
                    *cell = Secret::new(digit.bind_four_digits(&weights));
                }
            });
            self.bound_digits = bound;
        } else if !fuse_final && !self.bound_digits.is_empty() {
            chunks(self.threads, &mut self.bound_digits, |_, part| {
                for row in part {
                    fold_table(&mut row.entries_mut()[..2 * remaining], &Secret::new(r));
                }
            });
        }
        halve(&mut self.eq_lo, r);
        if let Some(polys) = fused_polys {
            let (polys, weighted) = finish_range_polynomials(polys, &self.eq_lo, self.range_polys.as_deref(), r);
            self.range_polys = Some(polys);
            self.range_cache = Some(weighted);
        } else if remaining == D / 2 && self.range_polys.is_some() {
            self.early_range(true, r);
        } else if self.b == 2 && self.w0.is_empty() && (2..=D / 4).contains(&remaining) && std::env::var_os("PGL_RANGE_ENDPOINTS").is_some() {
            let count = self.w1.len().max(self.signed.len());
            let entries = |p| match &self.compact_digits {
                Some(table) => table.get(p).unwrap(),
                None => &self.bound_digits[p].entries()[..remaining],
            };
            let (polys, weighted) =
                range_polynomials(count, remaining, &self.eq_hi, &self.eq_lo, entries, self.range_polys.as_deref(), r, self.threads);
            self.range_polys = Some(polys);
            self.range_cache = Some(weighted);
        }
        for term in &mut self.slots {
            halve(&mut term.public, r);
            let half = fold_table(&mut term.secret, &Secret::new(r));
            term.secret.truncate(half);
        }
        if remaining >= 2 && self.low_polys.is_some() {
            self.prepare_low_gate(remaining, Some(r));
        }
        self.lo_bits -= 1;
    }

    /// The position tables, every coefficient bit bound at `ρ_lo` with `eq = eq(ρ_lo, ·)`: entry `p`
    /// of `w̃₁`, `w̃₀` and each `M_l z` is `Σ_t eq(t) · c_t` of element `p`, and of `Ũ_a`
    /// `Σ_t eq(t) · U_a(t + 64p)` from its rows' cells, for each position with a live entry, those
    /// below the last that holds one in any secret table, kept by pairs (`folding::claims::merged::prover::kept`).
    ///
    /// The accumulator's term reads `K_{0,a}(ρ_lo) w̃₀ H_a + Ũ_0 ẽ_0 + Ũ_1 ẽ_1`, with
    /// `ẽ_0(ρ_lo, ·) = L̃_0 H_0 + 2 L̃_1 H_1`, `ẽ_1(ρ_lo, ·) = L̃_0 H_1 + L̃_1 H_0`, `L̃_b` the bound slot
    /// tables and `H_a` the coordinates of `E = eq(r_hi, ·)`. It is `S_0 H_0 + S_1 H_1` with
    /// `S_0 = K_{0,0} w̃₀ + L̃_0 Ũ_0 + L̃_1 Ũ_1` and `S_1 = K_{0,1} w̃₀ + 2 L̃_1 Ũ_0 + L̃_0 Ũ_1`. The
    /// conjugate of `E` is `Ē = eq(r̄_hi, ·)`, so `H_0 = (E + Ē)/2` and `H_1 = u(E − Ē)/4`, and the
    /// term is `T_+ E + T_− Ē` with `T_± = S_0/2 ± u S_1/4`. Each is linear in the tables and the
    /// bind is linear, so every round's values are the same.
    pub(super) fn positions(self, final_bind: Option<E>) -> Positions {
        let Coefficients {
            f,
            b,
            gamma,
            threads,
            m,
            lo_eq: eq,
            eq_lo,
            mut alpha,
            r_hi,
            w1,
            signed,
            w0,
            w0_live,
            mats,
            slots,
            reads,
            power_rows,
            boolean_columns,
            bound_digits,
            compact_digits,
            ..
        } = self;
        let row_elements = mats.first().map_or(0, |t| t.len());
        let keep = kept(w1.len().max(signed.len()).max(w0_live).max(row_elements), m);
        let (k, l) = ([slots[0].public[0], slots[1].public[0]], [slots[2].public[0], slots[3].public[0]]);
        let two = E::from_base(Fq::reduce(2));
        let (half, quarter_u) = (E::from_base(Fq::reduce(2).inv()), E { re: Fq::ZERO, im: Fq::reduce(4).inv() });
        let (s0, s1) = ([k[0], l[0], l[1]], [k[1], two * l[1], l[0]]);
        let t: [[E; 3]; 2] = [core::array::from_fn(|i| s0[i] * half + s1[i] * quarter_u), core::array::from_fn(|i| s0[i] * half - s1[i] * quarter_u)];
        let zero = Secret::new(E::ZERO);
        // `Ũ_a` at `ρ_lo` on the elements with a private row.
        let used = reads.len() / (2 * D);
        let tables = if w0_live == 0 && reads.is_empty() { 1 } else { 3 };
        let cube = fill(threads, keep, tables, |first, tables| {
            for (j, p) in (first..first + tables[0].len()).enumerate() {
                if p < w1.len().max(signed.len()) {
                    let bound = compact_digits.as_ref().and_then(|d|d.get(p)).or_else(||bound_digits.get(p).map(|r|r.entries().as_slice()));
                    tables[0][j] = if let Some(row) = bound {
                        match final_bind { Some(r) => row[0] + (row[1] - row[0])*r, None => row[0] }
                    } else if let Some(d)=signed.get(p) {entry(&Secret::<Rq>::from_signed(d),0,&eq)} else {entry(&w1[p],0,&eq)};
                }
                if p >= w0_live && p >= used {
                    continue;
                }
                let x = if p < w0_live { entry(&w0[p], 0, &eq) } else { zero };
                let [u0, u1] = [0, 1].map(|a| if p < used { (0..D).fold(zero, |sum, s| sum + reads[2 * D * p + 2 * s + a] * eq[s]) } else { zero });
                for (table, c) in tables[1..].iter_mut().zip(&t) {
                    table[j] = x * c[0] + u0 * c[1] + u1 * c[2];
                }
            }
        });
        // The rows' tables to the pairs that hold a row: `F` reads no position after them.
        let ccs = fill(threads, kept(row_elements, m), mats.len(), |first, t| {
            for (j, p) in (first..first + t[0].len()).enumerate() {
                if p >= row_elements { continue; }
                let bound = |matrix: &MatrixRows| {
                    let a = matrix[p].bound_matrix_entry(0);
                    final_bind.map_or(a, |r| a + (matrix[p].bound_matrix_entry(1) - a) * r)
                };
                if boolean_columns.get(p).is_some_and(Option::is_some) {
                    let a = bound(&mats[0]);
                    t[0][j] = a;
                    t[1][j] = a - E::ONE;
                } else {
                    for (table, matrix) in t.iter_mut().zip(&mats) {
                        table[j] = if power_rows.is_some() { bound(matrix) } else { entry(&matrix[p], 0, &eq) };
                    }
                }
            }
        });
        #[cfg(feature = "compress")]
        if std::env::var_os("PGL_PAR_ROW_WIPE").is_some() {
            let (mut mats, mut bound_digits, mut compact_digits) = (mats, bound_digits, compact_digits);
            bound_digits.wipe_parallel();
            if let Some(d) = &mut compact_digits {
                d.values.wipe_parallel();
            }
            for matrix in &mut mats {
                matrix.entries.wipe_parallel();
            }
        }
        alpha.drain(..LOG_SLOTS);
        let points = [alpha, r_hi.to_vec(), r_hi.iter().map(|x| x.conj()).collect()];
        Positions { power_rows, f, b, gamma, threads, points, bound: 0, scale: [eq_lo[0], E::ONE, E::ONE], cube, ccs }
    }
}

/// A·B−C is quadratic on the line through each slot pair. Sum its endpoints and
/// leading coefficient over the other slot bits, then apply the shared equality
/// factor for this slot bit after combining positions.
fn low_gate<T: Ring + Copy>(weights: &[E], boolean: bool, entry: impl Fn(usize, usize) -> Secret<T>, lift: impl Fn(Secret<T>) -> Secret<E>) -> [Secret<E>; 3] {
    let one = Secret::new(T::from_fq(Fq::ONE));
    Secret::<E>::weighted_gate_terms(weights, |y| {
        let endpoints = |l| [entry(l, 2 * y), entry(l, 2 * y + 1)];
        let [a, b] = endpoints(0);
        let slope = b - a;
        let values = if boolean {
            [a * (a - one), b * (b - one), slope * slope]
        } else {
            let [c, d] = endpoints(1);
            let [e, f] = endpoints(2);
            [a * c - e, b * d - f, slope * (d - c)]
        };
        values.map(&lift)
    })
}

#[allow(clippy::too_many_arguments)]
fn low_polynomials<T: Ring + Copy + Sync>(
    lanes: usize,
    rows: usize,
    hi: &[E],
    low: &[E],
    boolean: &[Option<u32>],
    old: Option<&[Secret<E>]>,
    r: E,
    threads: usize,
    entry: impl Fn(usize, usize, usize) -> Secret<T> + Sync,
    lift: impl Fn(Secret<T>) -> Secret<E> + Sync,
) -> (SecretVec<E>, [Secret<E>; 3]) {
    let size = 3 * lanes / 2;
    let one = Secret::new(T::from_fq(Fq::ONE));
    let work = |part: &mut SecretVec<E>, range: Range<usize>| {
        let mut local = [crate::support::backend::RangeProduct::default(); 3 * D / 2];
        for p in range {
            let weight = [hi[p].re.get(), hi[p].im.get(), (hi[p].im + hi[p].im).get()];
            let boolean = boolean.get(p).is_some_and(Option::is_some);
            for (pair, acc) in local[..size].as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let left = 2 * pair;
                let right = left + 1;
                let a = entry(0, p, left);
                let b = entry(0, p, right);
                let slope = b - a;
                if boolean {
                    if old.is_none() {
                        acc[0].accumulate(lift(a * (a - one)), weight);
                        acc[1].accumulate(lift(b * (b - one)), weight);
                    }
                    acc[2].accumulate(lift(slope * slope), weight);
                } else {
                    let c = entry(1, p, left);
                    let d = entry(1, p, right);
                    if old.is_none() {
                        acc[0].accumulate(lift(a * c - entry(2, p, left)), weight);
                        acc[1].accumulate(lift(b * d - entry(2, p, right)), weight);
                    }
                    acc[2].accumulate(lift(slope * (d - c)), weight);
                }
            }
        }
        for (out, a) in part.iter_mut().zip(local) {
            *out = *out + a.value();
        }
    };
    let mut polys = split(threads, rows, || SecretVec::zeros(size), work, add);
    if let Some(old) = old {
        assert_eq!(old.len(), lanes * 3);
        let lead = r * (r - E::ONE);
        for (slot, x) in old.as_chunks::<3>().0.iter().enumerate() {
            polys[3 * (slot / 2) + slot % 2] = x[0] + (x[1] - x[0]) * r + x[2] * lead;
        }
    }
    let mut weighted = [Secret::new(E::ZERO); 3];
    for (terms, eq) in polys.as_chunks::<3>().0.iter().zip(low.as_chunks::<2>().0.iter()) {
        let weight = eq[0] + eq[1];
        for (v, t) in weighted.iter_mut().zip(terms) {
            *v = *v + *t * weight;
        }
    }
    (polys, weighted)
}

#[allow(clippy::too_many_arguments)]
fn range_polynomials<'a>(
    count: usize,
    lanes: usize,
    hi: &[E],
    low: &[E],
    entries: impl Fn(usize) -> &'a [Secret<E>] + Sync,
    previous: Option<&[Secret<E>]>,
    challenge: E,
    threads: usize,
) -> (SecretVec<E>, [Secret<E>; 4]) {
    let pairs = lanes / 2;
    let known = if previous.is_some() { 2 } else { 0 };
    let work = |result: &mut SecretVec<E>, rows: Range<usize>| {
        let mut sums = [crate::support::backend::RangeProduct::default(); 32];
        for p in rows {
            let w = hi[p];
            let weight = [w.re.get(), w.im.get(), (w.im + w.im).get()];
            for (pair, sums) in entries(p).as_chunks::<2>().0.iter().zip(sums.as_chunks_mut::<4>().0.iter_mut()) {
                let slope = pair[1] - pair[0];
                let mut value = if known == 2 { pair[1] + slope } else { pair[0] };
                for sum in &mut sums[known..] {
                    sum.accumulate(value.ternary_range(), weight);
                    value = value + slope;
                }
            }
        }
        for (v, s) in result.iter_mut().zip(sums) {
            *v = *v + s.value();
        }
    };
    let polys = split(threads, count, || SecretVec::zeros(pairs * 4), work, add);
    finish_range_polynomials(polys, low, previous, challenge)
}

fn finish_range_polynomials(mut polys: SecretVec<E>, low: &[E], previous: Option<&[Secret<E>]>, challenge: E) -> (SecretVec<E>, [Secret<E>; 4]) {
    let lanes = polys.len() / 2;
    let zero = Secret::new(E::ZERO);
    if let Some(old) = previous {
        let a = challenge;
        let b = a - E::ONE;
        let c = b - E::ONE;
        let d = c - E::ONE;
        let half = Fq::reduce(2).inv();
        let sixth = Fq::reduce(6).inv();
        let weights = [-(b * c * d).scale(sixth), (a * c * d).scale(half), -(a * b * d).scale(half), (a * b * c).scale(sixth)];
        assert_eq!(old.len(), lanes * 4);
        for (slot, samples) in old.as_chunks::<4>().0.iter().enumerate() {
            polys[(slot / 2) * 4 + slot % 2] = samples.iter().zip(weights).fold(zero, |sum, (v, w)| sum + *v * w);
        }
    }
    let mut out = [zero; 4];
    for (samples, eq) in polys.as_chunks::<4>().0.iter().zip(low.as_chunks::<2>().0.iter()) {
        let weight = eq[0] + eq[1];
        for (sum, v) in out.iter_mut().zip(samples) {
            *sum = *sum + *v * weight;
        }
    }
    (polys, out)
}

fn seventh_samples(moments: &[Secret<E>]) -> [Secret<E>; 8] {
    let binomials = [1, 7, 21, 35, 35, 21, 7, 1];
    let coefficients: [_; 8] = core::array::from_fn(|i| moments[i].scale(Fq::reduce(binomials[i])));
    core::array::from_fn(|t| {
        let t = Fq::reduce(t as u64);
        coefficients.iter().rev().fold(Secret::new(E::ZERO), |v, coefficient| v.scale(t) + *coefficient)
    })
}

fn seventh_front<T: Ring + Copy>(
    moments: bool,
    mut mask: u64,
    group_bits: usize,
    weights: &[E],
    sums: &mut [Secret<E>],
    entry: impl Fn(usize) -> Secret<T>,
    lift: impl Fn(Secret<T>) -> Secret<E>,
) {
    while mask != 0 {
        let pair = (mask.trailing_zeros() as usize) >> group_bits;
        let end = (pair + 1) << group_bits;
        mask = if end == D { 0 } else { mask & (u64::MAX << end) };
        let mut s = entry(2 * pair);
        let slope = entry(2 * pair + 1) - s;
        if moments {
            let a2 = s * s;
            let d2 = slope * slope;
            let a3 = a2 * s;
            let a2d = a2 * slope;
            let ad2 = s * d2;
            let d3 = d2 * slope;
            let a4 = a2 * a2;
            let d4 = d2 * d2;
            let terms = [a4 * a3, a4 * a2d, a4 * ad2, a4 * d3, d4 * a3, d4 * a2d, d4 * ad2, d4 * d3];
            for (sum, term) in sums.iter_mut().zip(terms) {
                *sum = *sum + lift(term) * weights[pair];
            }
            continue;
        }
        for sum in sums.iter_mut() {
            let cube = s * s * s;
            *sum = *sum + lift(cube * cube * s) * weights[pair];
            s = s + slope;
        }
    }
}

/// DR-032's A·B − C + S⁷. A block without an S cell has weighted degree at most three.
fn gate_front<T: Ring + Copy>(
    power: bool,
    pairs: usize, eq: &[E], sums: &mut [Secret<E>], entry: impl Fn(usize, usize) -> Secret<T>, lift: impl Fn(Secret<T>) -> Secret<E>,
) {
    for y in 0..pairs {
        let line = |l| {
            let a = entry(l, 2 * y);
            (a, entry(l, 2 * y + 1) - a)
        };
        let (mut a, da) = line(0);
        let (mut b, db) = line(1);
        let (mut c, dc) = line(2);
        let (mut s, ds) = if power { line(3) } else { (Secret::new(T::zero()), Secret::new(T::zero())) };
        for (weight, out) in eq[y..].iter().step_by(pairs).zip(sums.iter_mut()) {
            let mut value = a * b - c;
            if power {
                let square = s * s;
                let cube = square * s;
                value = value + cube * cube * s;
                s = s + ds;
            }
            *out = *out + lift(value) * *weight;
            a = a + da;
            b = b + db;
            c = c + dc;
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/lane_table_gates.rs"]
mod gate_tests;
