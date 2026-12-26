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
    pub(super) w1: &'a [Secret<Rq>],
    /// After two coefficient binds, each ring holds 16 extension values.
    /// Each subsequent round reads and folds the live prefix in place.
    pub(super) bound_digits: SecretVec<[Secret<E>; D / 4]>,
    pub(super) w0: &'a [Secret<Rq>],
    pub(super) w0_live: usize,
    /// `M_l z`: element `p` holds rows `64p..64p + 64`, up to the last element with a row.
    /// For the fixed gate A·B−C+S⁷, mark blocks containing an S entry in either matrix partition.
    pub(super) power_rows: Option<Vec<bool>>,
    pub(super) boolean_columns: &'a [Option<u32>],
    /// Each ring element holds 64 consecutive rows of a matrix applied to the assignment.
    pub(super) mats: Vec<SecretVec<Rq>>,
    /// The witness claim's two terms `K_{0,a} · X_{0,a}`, then the matrix claims' four
    /// `L_b · U'_{a,b'}`: `(L_0, U'_{0,0}, 1)`, `(L_1, U'_{0,1}, 2)`, `(L_0, U'_{1,1}, 1)`, `(L_1, U'_{1,0}, 1)`.
    pub(super) slots: Vec<Slots>,
    /// The rows' reads `u_a(y)` (`claims::prover::row_reads`), for the matrix claims' position tables.
    pub(super) reads: SecretVec<E>,
    /// The columns that do not fit their spans, added to round 0's value at 0.
    pub(super) outside: Secret<Fq>,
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
        let (live1, row_elements) = (self.w1.len(), self.mats.first().map_or(0, |t| t.len()));
        // `Σ_p eq_hi · Σ_y NC(w̃₁) · eq_lo` at the first `known` points, then `Σ_p eq_hi · Σ_y F · eq_lo`
        // at every point, on the positions with a row.
        let low_points = if self.power_rows.is_some() { 3 } else { 0 };
        let work = |out: &mut SecretVec<E>, positions: Range<usize>| {
            let (range, fs) = out.split_at_mut(known);
            let (fs, low) = fs.split_at_mut(points);
            let mut front = SecretVec::<E>::zeros(known);
            let mut f = SecretVec::<E>::zeros(points.max(low_points));
            for p in positions {
                if p < live1 {
                    let bound = self.bound_digits.get(p).map(|x| x.entries().as_slice());
                    if let (Some(row), crate::folding::claims::merged::prover::Lines::Bound(_, eq)) = (bound, &lines) {
                        Secret::<Rq>::bound_digit_entries(&row[..2 * pairs], self.b, eq, &mut front);
                    } else {
                        range_front(&self.w1[p], self.b, &lines, &mut front);
                    }
                    for (o, v) in range.iter_mut().zip(front.iter()) {
                        *o = *o + *v * self.eq_hi[p];
                    }
                }
                if p < row_elements {
                    let power = self.power_rows.as_ref().map(|blocks| blocks[p]);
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
        let sums = split(self.threads, live1.max(row_elements), || SecretVec::zeros(known + points + low_points), work, add);
        let mut out = SecretVec::<E>::zeros(points);
        out[..known].copy_from_slice(&sums[..known]);
        extend(&mut out, known);
        let alpha = self.alpha[LOG_SLOTS - self.lo_bits];
        let bit_weight = |x: Fq| (E::ONE - alpha).scale(Fq::ONE - x) + alpha.scale(x);
        if factored {
            for (x, o) in out.iter_mut().enumerate() {
                *o = *o * bit_weight(Fq::reduce(x as u64));
            }
        }
        for (o, f) in out.iter_mut().zip(&sums[known..]) {
            *o = *o + *f * self.gamma;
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
    pub(super) fn bind(&mut self, r: E) {
        let eq = &self.lo_eq;
        self.lo_eq = eq.iter().map(|&v| v * (E::ONE - r)).chain(eq.iter().map(|&v| v * r)).collect();
        let remaining = 1 << (self.lo_bits - 1);
        if let Some(power) = &self.power_rows {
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
                        if *matrix == 3 && !power[p] { continue; }
                        row.bind_matrix_entries(remaining, r);
                    }
                }
            });
        }
        // The one-bound range kernel still reads the original digits. Materialize the
        // shorter table when the next round can use it, using both sampled challenges.
        if self.b == 2 && remaining == D / 4 && self.w0.is_empty() {
            let weights = core::array::from_fn(|i| [self.lo_eq[i].re.centre(), self.lo_eq[i].im.centre()]);
            let mut bound = SecretVec::zeros(self.w1.len());
            chunks(self.threads, &mut bound, |first, part| {
                for (cell, digit) in part.iter_mut().zip(&self.w1[first..]) {
                    *cell = Secret::new(digit.bind_four_digits(&weights));
                }
            });
            self.bound_digits = bound;
        } else if !self.bound_digits.is_empty() {
            chunks(self.threads, &mut self.bound_digits, |_, part| {
                for row in part {
                    fold_table(&mut row.entries_mut()[..2 * remaining], &Secret::new(r));
                }
            });
        }
        halve(&mut self.eq_lo, r);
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
    pub(super) fn positions(self) -> Positions {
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
            w0,
            w0_live,
            mats,
            slots,
            reads,
            power_rows,
            boolean_columns,
            bound_digits,
            ..
        } = self;
        let row_elements = mats.first().map_or(0, |t| t.len());
        let keep = kept(w1.len().max(w0_live).max(row_elements), m);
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
                if p < w1.len() {
                    tables[0][j] = bound_digits.get(p).map_or_else(|| entry(&w1[p], 0, &eq), |row| row.entries()[0]);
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
                if boolean_columns.get(p).is_some_and(Option::is_some) {
                    let a = mats[0][p].bound_matrix_entry(0);
                    t[0][j] = a;
                    t[1][j] = a - E::ONE;
                } else {
                    for (table, matrix) in t.iter_mut().zip(&mats) {
                        table[j] = if power_rows.is_some() { matrix[p].bound_matrix_entry(0) } else { entry(&matrix[p], 0, &eq) };
                    }
                }
            }
        });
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
