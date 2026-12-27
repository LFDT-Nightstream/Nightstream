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
use super::Slots;
use crate::support::backend::{Secret, SecretVec, chunks, split};
use crate::folding::claims::merged::prover::{Power, add, entry, extend, f_at, fill, halve, kept, range_front, range_lines};
use crate::support::sumcheck::fold_table;

/// The coefficient rounds' tables: the whole-cube ones read in place by element, the 64-slot
/// ones, and what the position tables are made of when the last coefficient bit is bound.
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
    pub(super) compact_digits: Option<CompactDigits>,
    pub(super) range_polys: Option<SecretVec<E>>,
    pub(super) range_cache: Option<[Secret<E>; 4]>,
    pub(super) w0: &'a [Secret<Rq>],
    pub(super) w0_live: usize,
    /// DR-032's rows with an `S` entry in either matrix partition, row `64p + i` as bit `i` of mask `p`.
    pub(super) power_slots: Option<Vec<u64>>,
    pub(super) boolean_columns: &'a [Option<u32>],
    /// `M_l z`: element `p` holds rows `64p..64p + 64`, up to the last element with a row.
    pub(super) mats: Vec<SecretVec<Rq>>,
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
    rows: usize,
}

impl CompactDigits {
    const STRIPE_ROWS: usize = 64;
    const STRIPE: usize = Self::STRIPE_ROWS * (D / 4);
    fn zeros(rows: usize) -> Self {
        Self { values: SecretVec::zeros(rows * (D / 4)), lanes: D / 4, rows }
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
        let digit_lines = if factored && !self.signed.is_empty() && self.range_cache.is_none() {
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
        let low_points = if self.power_slots.is_some() { 3 } else { 0 };
        let work = |out: &mut SecretVec<E>, positions: Range<usize>| {
            let (range, fs) = out.split_at_mut(known);
            let (fs, low) = fs.split_at_mut(points);
            let mut front = SecretVec::<E>::zeros(known);
            let mut f = SecretVec::<E>::zeros(points);
            for p in positions {
                if self.range_cache.is_none() && p < live1 {
                    if let (Some(d), Some(weights)) = (self.signed.get(p), &digit_lines) {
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
                if p < row_elements {
                    if let Some(masks) = &self.power_slots {
                        let boolean = self.boolean_columns.get(p).is_some_and(Option::is_some);
                        let base = self.lo_bits == LOG_SLOTS;
                        if masks[p] != 0 {
                            let bit_group = LOG_SLOTS + 1 - self.lo_bits;
                            let high = &mut f[..points.min(8)];
                            high.fill(Secret::new(E::ZERO));
                            if base {
                                seventh_front(masks[p], bit_group, &remaining_eq, high, |i| self.mats[3][p].coeff(i), Secret::<E>::from_base);
                            } else {
                                seventh_front(masks[p], bit_group, &remaining_eq, high, |i| self.mats[3][p].bound_matrix_entry(i), |x| x);
                            }
                            for (o, v) in fs.iter_mut().zip(high.iter()) {
                                *o = *o + *v * self.eq_hi[p];
                            }
                        }
                        let values = if base {
                            low_gate(&remaining_eq, boolean, |l, i| self.mats[l][p].coeff(i), Secret::<E>::from_base)
                        } else {
                            low_gate(&remaining_eq, boolean, |l, i| self.mats[l][p].bound_matrix_entry(i), |x| x)
                        };
                        for (o, v) in low.iter_mut().zip(values) {
                            *o = *o + v * self.eq_hi[p];
                        }
                        continue;
                    }
                    let f = &mut f[..points];
                    f.fill(Secret::new(E::ZERO));
                    self.f_front(p, pairs, points, &eq_lines, f);
                    for (o, v) in fs.iter_mut().zip(f.iter()) {
                        *o = *o + *v * self.eq_hi[p];
                    }
                }
            }
        };
        let iterations = if self.range_cache.is_some() { row_elements } else { live1.max(row_elements) };
        let sums = split(self.threads, iterations, || SecretVec::zeros(known + points + low_points), work, add);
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
            seventh[..high].copy_from_slice(&sums[known..known + high]);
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
        if let Some(masks) = &self.power_slots
            && !fuse_final
        {
            // Only A is read for uniform boolean gates. Other gates without S retain three
            // matrix entries. The same storage holds 64 base words or 32 extension values.
            const BLOCKS: usize = 128;
            let mut pieces: Vec<_> = self.mats.iter_mut().enumerate().flat_map(|(matrix, rows)| {
                rows.chunks_mut(BLOCKS).enumerate().map(move |(i, part)| (matrix, i * BLOCKS, part))
            }).collect();
            chunks(self.threads, &mut pieces, |_, pieces| {
                for (matrix, first, part) in pieces {
                    for (p, row) in (*first..).zip(part.iter_mut()) {
                        if *matrix != 0 && self.boolean_columns.get(p).is_some_and(Option::is_some) { continue; }
                        if *matrix == 3 && masks[p] == 0 { continue; }
                        row.bind_matrix_entries(remaining, r);
                    }
                }
            });
        }
        // The one-bound range kernel still reads the original digits. Materialize the
        // shorter table when the next round can use it, using both sampled challenges.
        self.range_cache = None;
        let mut polys = None;
        if !fuse_final && self.w0.is_empty() && self.b == 2 && (2..=D / 4).contains(&remaining) {
            let weights = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            let table = self.compact_digits.get_or_insert_with(|| CompactDigits::zeros(self.signed.len().max(self.w1.len())));
            polys = Some(table.update_with_range(remaining, self.w1, self.signed, &weights, r, &self.eq_hi, self.threads, self.range_polys.is_some()));
        } else if let Some(table) = &mut self.compact_digits
            && !fuse_final
        {
            table.bind(r, self.threads);
        }
        halve(&mut self.eq_lo, r);
        if let Some(polys) = polys {
            let (polys, weighted) = finish_range_polynomials(polys, &self.eq_lo, self.range_polys.as_deref(), r);
            self.range_polys = Some(polys);
            self.range_cache = Some(weighted);
        }
        for term in &mut self.slots {
            halve(&mut term.public, r);
            let half = fold_table(&mut term.secret, &Secret::new(r));
            term.secret.truncate(half);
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
            power_slots,
            boolean_columns,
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
                    let bound = compact_digits.as_ref().and_then(|d| d.get(p));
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
                let bound = |matrix: &SecretVec<Rq>| {
                    let a = matrix[p].bound_matrix_entry(0);
                    final_bind.map_or(a, |r| a + (matrix[p].bound_matrix_entry(1) - a) * r)
                };
                if boolean_columns.get(p).is_some_and(Option::is_some) {
                    let a = bound(&mats[0]);
                    t[0][j] = a;
                    t[1][j] = a - E::ONE;
                } else {
                    for (table, matrix) in t.iter_mut().zip(&mats) {
                        table[j] = if power_slots.is_some() { bound(matrix) } else { entry(&matrix[p], 0, &eq) };
                    }
                }
            }
        });
        #[cfg(feature = "compress")]
        {
            let (mut mats, mut compact_digits) = (mats, compact_digits);
            if let Some(digits) = &mut compact_digits {
                digits.values.wipe_parallel();
            }
            for matrix in &mut mats {
                matrix.wipe_parallel();
            }
        }
        alpha.drain(..LOG_SLOTS);
        let points = [alpha, r_hi.to_vec(), r_hi.iter().map(|x| x.conj()).collect()];
        let power_rows = power_slots.map(|masks| masks.iter().map(|&mask| mask != 0).collect());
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

fn seventh_front<T: Ring + Copy>(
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
        for sum in sums.iter_mut() {
            let cube = s * s * s;
            *sum = *sum + lift(cube * cube * s) * weights[pair];
            s = s + slope;
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/lane_table_gates.rs"]
mod gate_tests;
