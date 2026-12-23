//! # DR-015's merged sum-check on an accumulator's linear equation (Lean `AccLin`;
//! `Implementation/Folding/Merged/Computation/Verifier.lean`'s `eTildeC` and `eqLoEltC`, `Implementation/Folding/Merged/Computation/Prover.lean`'s
//! `mergedHonestLC`)
//!
//! The merged sum-check reads its input accumulator through one linear equation
//! `Σ_i ω_i X_i = c_0` over the accumulator's claims `X_i` at its carried point `r` (DR-027,
//! section 5), in its term
//!
//! `γ² · Σ_{l,a} K̃_{2l+a}(X_lo) · ẽ_a(X_hi) · L̃_l(X)`,
//!
//! with `K_i` the coefficient vector of `p ↦ ct(ê(β_lo) · ω_i · p)`, `e_a(j) = coord_a(eq(r, j))`
//! and `L_l(u₀, w₀)` the accumulator's linear values. The step's accumulator gives the weights
//! (`folding::claims::reads::linear`). Here are what it reads: the weights `pow_i(β)` and their sums, `ẽ_a`
//! and `a(x)` at a point, and the prover's table kernels ([`prover`]), which the lane cube's tables
//! (`folding::LaneTables`) run.
//!
//! **The live positions.** The prover's secret tables are zero from a public position on, and `Q`
//! is zero wherever they are, since `NC(0) = 0` and every term of `F` is a product of at least one
//! row. The prover sums over the live positions alone and keeps its secret tables only that long
//! ([`prover::kept`]). The messages are the ones the sum over the whole cube gives.

use alloc::vec::Vec;

use pgl_arith::{E, Fq, Ring, Rq};

use crate::support::sumcheck::{eq_table, eq_val};

/// `pow_i(β) = ∏_{l : bit l of i} β_l`, for every claim row `i < n`. The bit test reads a public
/// index.
pub(crate) fn row_powers(beta: &[Rq], n: usize) -> Vec<Rq> {
    (0..n).map(|i| beta.iter().enumerate().filter(|(l, _)| i >> l & 1 == 1).fold(Rq::ONE, |p, (_, b)| p * *b)).collect()
}

/// `Σ_i weights[i] · values[i]`, with public weights: the relation's `Σ_a pow_a(β)·row_a` on a
/// secret witness (`T = Secret<Rq>`) or the IVC verifier's public one (`T = Rq`), and `c_0`'s
/// `Σ_a pow_a(β)·Ŷ_a`.
pub(crate) fn weighted_sum<T: Ring + From<Rq>>(values: &[T], weights: &[Rq]) -> T {
    weights.iter().zip(values).fold(T::zero(), |acc, (w, v)| acc + T::from(*w) * v.clone())
}

/// `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u)` (`eTildeC`), with
/// the conjugate `r̄`. Conjugation fixes F_q, so on the cube `conj(eq(r, j)) = eq(r̄, j)` and these
/// are the multilinear extensions of `e_a(j) = coord_a(eq(r, j))`. `(2u)⁻¹ = u/4`, since `u² = 2`.
pub(crate) fn e_tilde(r: &[E], x: &[E]) -> [E; 2] {
    let conj: Vec<E> = r.iter().map(|c| c.conj()).collect();
    let (at, at_conj) = (eq_val(r, x), eq_val(&conj, x));
    let half = Fq::reduce(2).inv();
    let inv_2u = E { re: Fq::ZERO, im: Fq::reduce(4).inv() };
    [(at + at_conj).scale(half), (at - at_conj) * inv_2u]
}

/// `a_0(x)`, `a_1(x)` (`eqLoEltC`): the ring elements whose coefficient `k` is
/// `coord_c(eq(bits(k), x))`, so that `Σ_k eq(bits(k), x) X^k = a_0(x) + a_1(x) u`.
pub(crate) fn eq_lo_elements(x: &[E]) -> [Rq; 2] {
    let eq = eq_table(x, 1);
    [0, 1].map(|c| Rq::from_coeffs(core::array::from_fn(|k| eq[k].coord(c))))
}

#[cfg(feature = "prover")]
pub(crate) mod prover {
    use alloc::vec::Vec;
    use core::ops::{Mul, Range};

    use pgl_arith::{D, E, Fq, LOG_SLOTS, Rq};

    use crate::support::backend::{Secret, SecretVec, chunks, split};
    use crate::circuit::ccs::Term;
    use crate::folding::claims::range::derived_claim;
    use crate::support::sumcheck::fold_table;

    /// `kVecP`: `K_i`'s 64 entries for the weight `p = ω_i`, entry `k` the map's value on `X^k`,
    /// `ct(ê(β_lo) · p · X^k)`. Public.
    pub(crate) fn k_table(p: &Rq, beta_lo: &[E]) -> Vec<E> {
        (0..D)
            .map(|k| {
                let mono = Rq::from_coeffs(core::array::from_fn(|t| if t == k { Fq::ONE } else { Fq::ZERO }));
                derived_claim(beta_lo, &[*p * mono, Rq::ZERO])
            })
            .collect()
    }

    /// `tables` secret tables of `n` entries, written in one pass over the positions: the positions
    /// split into consecutive pieces on the threads, as [`chunks`] splits one table, and
    /// `work(first, piece)` writes entries `first..` of every table, `piece[t]` of table `t`.
    pub(crate) fn fill<T: Copy + Default + Send>(threads: usize, n: usize, tables: usize, work: impl Fn(usize, &mut [&mut [Secret<T>]]) + Sync) -> Vec<SecretVec<T>> {
        let mut out: Vec<SecretVec<T>> = (0..tables).map(|_| SecretVec::zeros(n)).collect();
        let size = n.div_ceil(16 * threads).max(1);
        let mut parts: Vec<_> = out.iter_mut().map(|t| t.chunks_mut(size)).collect();
        let mut pieces: Vec<(usize, Vec<&mut [Secret<T>]>)> =
            (0..n.div_ceil(size)).map(|k| (k * size, parts.iter_mut().map(|p| p.next().expect("a piece a table")).collect())).collect();
        chunks(threads, &mut pieces, |_, part| part.iter_mut().for_each(|(first, piece)| work(*first, piece)));
        out
    }

    /// Slot block `t` of an element with `j` coefficient bits bound at `ρ`, `eq = eq_table(ρ)`:
    /// `Σ_{b < 2^j} eq(ρ, b) · c_{t·2^j + b}`; the slot is a public index.
    pub(crate) fn entry(x: &Secret<Rq>, t: usize, eq: &[E]) -> Secret<E> {
        x.dot(t * eq.len(), eq)
    }

    pub(crate) struct DigitsTernaryLines {
        pub(crate) re_lo: [[u32; D / 2]; 2],
        pub(crate) re_hi: [[u32; D / 2]; 2],
        pub(crate) im_lo: [[u32; D / 2]; 2],
        pub(crate) im_hi: [[u32; D / 2]; 2],
        pub(crate) bias: [E; 2],
    }

    /// A coefficient round's `eq(·, α_lo)` lines, public, in the form `w₁`'s range kernel reads,
    /// by point then slot pair: in round 0 centred ([`Secret::range_round0`]) or limb-split for
    /// ternary digits ([`Secret::range_round0_ternary`]); after it as words with the doubled `im`,
    /// beside `eq(ρ, ·)` centred ([`Secret::range_bound`]).
    pub(crate) enum Lines {
        DigitsTernary(alloc::boxed::Box<DigitsTernaryLines>),
        Digits(Vec<[[i64; 2]; D / 2]>),
        OneBound {
            re_lo: Vec<[[u32; D / 4]; 4]>,
            re_hi: Vec<[[u32; D / 4]; 4]>,
            im_lo: Vec<[[u32; D / 4]; 4]>,
            im_hi: Vec<[[u32; D / 4]; 4]>,
            bias: Vec<E>,
        },
        Bound(Vec<[i64; 2]>, Vec<[[u64; 3]; D / 4]>),
    }

    /// How many entries a secret table over `positions` positions keeps when its entries from
    /// `live` on are zero. It keeps the pairs `(2y, 2y + 1)` that hold a live entry, so the entry
    /// after an odd `live` is that pair's zero. The public tables, `eq(·, α_hi)` and `e_a`, stay
    /// whole, since a bound entry of theirs depends on every entry before the bind.
    pub(crate) fn kept(live: usize, positions: usize) -> usize {
        (live + live % 2).min(positions)
    }

    /// A position table that a position bit halves ([`Halve::bind`]).
    enum Halve<'t> {
        /// A secret table, to its [`kept`] entries.
        Secret(&'t mut SecretVec<E>),
        /// A public one, whole.
        Public(&'t mut Vec<E>),
    }

    impl Halve<'_> {
        /// The table's entries.
        fn len(&self) -> usize {
            match self {
                Halve::Secret(t) => t.len(),
                Halve::Public(t) => t.len(),
            }
        }

        /// Bind at `r`, with `positions` positions left after the bind.
        fn bind(&mut self, r: E, positions: usize) {
            match self {
                Halve::Secret(t) => {
                    let live = fold_table(t, &Secret::new(r));
                    let keep = kept(live, positions);
                    if keep > live {
                        t[live] = Secret::new(E::ZERO);
                    }
                    t.truncate(keep);
                }
                Halve::Public(t) => halve(t, r),
            }
        }
    }

    /// Bind a public table at `r`, whole.
    pub(crate) fn halve(t: &mut Vec<E>, r: E) {
        let half = fold_table(t, &r);
        t.truncate(half);
    }

    /// `NC(w) = Π_{|a| < b} (w − a)`, Π_NC's range polynomial.
    pub(crate) fn range(w: Secret<E>, b: usize) -> Secret<E> {
        if b == 2 { return w.ternary_range(); }
        if b == 4 { return w.septenary_range(); }
        let b = b as i64;
        (-b + 2..b).fold(w - E::from_base(Fq::from_i64(-b + 1)), |p, a| p * (w - E::from_base(Fq::from_i64(a))))
    }

    pub(crate) fn extend(v: &mut [Secret<E>], known: usize) {
        if known >= v.len() {
            return;
        }
        for order in 1..known {
            for j in (order..known).rev() {
                v[j] = v[j] - v[j - 1];
            }
        }
        v[known..].fill(Secret::new(E::ZERO));
        for order in (1..=known).rev() {
            for j in order..v.len() {
                v[j] = v[j] + v[j - 1];
            }
        }
    }

    /// Two threads' sums at a round's points.
    pub(crate) fn add(a: SecretVec<E>, b: SecretVec<E>) -> SecretVec<E> {
        a.iter().zip(b.iter()).map(|(x, y)| *x + *y).collect()
    }

    /// `v0 + (v1 − v0)·x`: a public table's line through the current variable at `x`.
    fn line(v: &[E], i0: usize, i1: usize, x: E) -> E {
        v[i0] + (v[i1] - v[i0]) * x
    }

    /// A term `c · ∏_{l ∈ S} M_l` of `F`, as `c` and its distinct matrices `l` in the order they
    /// first appear in `S`, each with its count in `S`, so that a matrix read several times is
    /// read once and raised by squaring ([`pow`], Lean's `foldl_mul_eq_prod_powSq`). Public.
    pub(crate) struct Power {
        coeff: Fq,
        factors: Vec<(usize, u32)>,
    }

    impl Power {
        pub(crate) fn new(term: &Term) -> Power {
            let s = &term.mats;
            let factors = s.iter().enumerate().filter(|&(i, l)| !s[..i].contains(l)).map(|(_, &l)| (l as usize, s.iter().filter(|&&m| m == l).count() as u32)).collect();
            Power { coeff: term.coeff, factors }
        }
    }

    /// `v^e` for a public `e ≥ 1` (Lean's `powSq`): from `v`, each bit of `e` below its top one,
    /// from the top down, squares, then multiplies by `v` when it is set.
    fn pow<T: pgl_arith::Ring + Copy>(v: Secret<T>, e: u32) -> Secret<T> {
        (0..e.ilog2()).rev().fold(v, |r, k| if e >> k & 1 == 1 { r * r * v } else { r * r })
    }

    /// `F = Σ_j c_j ∏_l v_l^{e_l}` on matrix `l`'s value `v_l`, each term's coefficient applied last,
    /// in E or, on the lane cube's first round, in F_q.
    pub(crate) fn f_at<T: pgl_arith::Ring + Copy>(f: &[Power], v: &[Secret<T>]) -> Secret<T> {
        f.iter().fold(Secret::new(T::zero()), |sum, t| {
            let c = T::from_fq(t.coeff);
            sum + t.factors.iter().map(|&(l, e)| pow(v[l], e)).reduce(Mul::mul).map_or(Secret::new(c), |p| p * c)
        })
    }

    /// A coefficient round's `eq(·, α_lo)` lines in the form `w₁`'s range kernels read them
    /// ([`Lines`]): `eq_lo` the `α_lo` table with the bits bound so far, `lo_eq` the bound bits'
    /// `eq(ρ, ·)` and `lo_bits` the coefficient bits left. Public, once a round.
    pub(crate) fn range_lines(eq_lo: &[E], lo_eq: &[E], lo_bits: usize, points: usize, b: usize) -> Lines {
        let pairs = 1 << (lo_bits - 1);
        // Slot pair `y`'s `eq_lo` line at the point `x`.
        let eq_line = |x: usize, y: usize| line(eq_lo, 2 * y, 2 * y + 1, E::from_base(Fq::reduce(x as u64)));
        if lo_bits == LOG_SLOTS && b == 2 && points == 4 {
            let mut re_lo = [[0u32; D / 2]; 2];
            let mut re_hi = [[0u32; D / 2]; 2];
            let mut im_lo = [[0u32; D / 2]; 2];
            let mut im_hi = [[0u32; D / 2]; 2];
            let mut bias = [E::ZERO; 2];
            let biases = [24u64, 120u64];
            for idx in 0..2 {
                let x = idx + 2;
                let mut sum = E::ZERO;
                for y in 0..D / 2 {
                    let e = eq_line(x, y);
                    let re = e.re.get();
                    let im = e.im.get();
                    re_lo[idx][y] = re as u32;
                    re_hi[idx][y] = (re >> 32) as u32;
                    im_lo[idx][y] = im as u32;
                    im_hi[idx][y] = (im >> 32) as u32;
                    sum += e;
                }
                bias[idx] = sum.scale(Fq::reduce(biases[idx]));
            }
            Lines::DigitsTernary(alloc::boxed::Box::new(DigitsTernaryLines { re_lo, re_hi, im_lo, im_hi, bias }))
        } else if lo_bits == LOG_SLOTS {
            Lines::Digits(
                (0..points)
                    .map(|x| {
                        core::array::from_fn(|y| {
                            let e = eq_line(x, y);
                            [e.re.centre(), e.im.centre()]
                        })
                    })
                    .collect(),
            )
        } else if b == 2 && lo_eq.len() == 2 && points <= 5 {
            let r = lo_eq[1];
            let square = r * r;
            let powers = [E::ONE, r, square, square * r];
            let mut re_lo = alloc::vec![[[0u32; D / 4]; 4]; points];
            let mut re_hi = alloc::vec![[[0u32; D / 4]; 4]; points];
            let mut im_lo = alloc::vec![[[0u32; D / 4]; 4]; points];
            let mut im_hi = alloc::vec![[[0u32; D / 4]; 4]; points];
            let mut bias = alloc::vec![E::ZERO; points];
            let bias_scale = Fq::reduce(16_384);
            for x in 0..points {
                let start_k = if x < 2 { 1 } else { 0 };
                let mut sum = E::ZERO;
                for y in 0..D / 4 {
                    let eq = eq_line(x, y);
                    for k in start_k..4 {
                        let w = powers[k] * eq;
                        let re = w.re.get();
                        let im = w.im.get();
                        re_lo[x][k][y] = re as u32;
                        re_hi[x][k][y] = (re >> 32) as u32;
                        im_lo[x][k][y] = im as u32;
                        im_hi[x][k][y] = (im >> 32) as u32;
                        sum += w;
                    }
                }
                bias[x] = sum.scale(bias_scale);
            }
            Lines::OneBound { re_lo, re_hi, im_lo, im_hi, bias }
        } else {
            let lo = lo_eq.iter().map(|e| [e.re.centre(), e.im.centre()]).collect();
            let eq = (0..points)
                .map(|x| {
                    core::array::from_fn(|y| {
                        let e = if y < pairs { eq_line(x, y) } else { E::ZERO };
                        [e.re.get(), e.im.get(), (e.im + e.im).get()]
                    })
                })
                .collect();
            Lines::Bound(lo, eq)
        }
    }

    /// The range term of one digit element `w₁` in a coefficient round: `front[x]` is
    /// `Σ_y NC(w̃₁'s line) · eq_lo's line` at each point, by the kernel the round's [`Lines`] name.
    pub(crate) fn range_front(w1: &Secret<Rq>, b: usize, lines: &Lines, front: &mut [Secret<E>]) {
        match lines {
            Lines::DigitsTernary(l) => w1.range_round0_ternary(&l.re_lo, &l.re_hi, &l.im_lo, &l.im_hi, &l.bias, front),
            Lines::Digits(eq) => w1.range_round0(b, eq, front),
            Lines::OneBound { re_lo, re_hi, im_lo, im_hi, bias } => w1.range_one_bound(re_lo, re_hi, im_lo, im_hi, bias, front),
            Lines::Bound(lo, eq) => w1.range_bound(b, lo, eq, front),
        }
    }

    /// The position rounds' tables, read in place (`Tables::position_round`, and DR-030's step on
    /// the lane cube): `F`'s terms, `b`, `γ`, the threads, `eq(α_lo, ρ_lo)` as one value, the public
    /// `eq(·, α_hi)`, the range witness `w̃₁`, the rows `M_l z`, and the accumulator's term as claims,
    /// each a secret table, a public table and a public scalar `k`.
    pub(crate) struct PositionView<'t> {
        pub(crate) f: &'t [Power],
        pub(crate) b: usize,
        pub(crate) gamma: E,
        pub(crate) threads: usize,
        pub(crate) eq_lo: E,
        /// Current bit of α and its remaining equality table, indexed by pair.
        pub(crate) alpha: E,
        pub(crate) eq_tail: &'t [E],
        pub(crate) w: &'t [Secret<E>],
        pub(crate) ccs: &'t [SecretVec<E>],
        pub(crate) claims: Vec<Claim<'t>>,
    }

    /// One claim of the accumulator's term in the position rounds: its secret table `L̃_c`, its
    /// public table `ẽ_c` and its public scalar `k_c`.
    pub(crate) type Claim<'t> = (&'t [Secret<E>], &'t [E], E);

    /// A position bit's round: `Σ_y Q` over the pairs `(2y, 2y + 1)` of kept positions at the
    /// points `0, …, points − 1`, the pairs split over the threads. Every coefficient bit is
    /// bound, so `eq_lo` and each claim's `k` are one value, and on the pair `y` at the point `x`
    ///
    /// `Q = (NC(w̃₁) + γ · F) · eq_lo · eq_hi + γ² · Σ_c k_c · L̃_c · ẽ_c`,
    ///
    /// with every table's line through the pair, `L̃_c` claim `c`'s secret table and `ẽ_c` its public
    /// one. Each line steps from one point to the next by its slope (Lean's `lineStep_eq`). The
    /// equality factor on the current bit is shared by all pairs. Before applying it, the range
    /// polynomial has degree `2b − 1` and takes `2b` samples. The fixed gate takes eight samples
    /// where S occurs and three elsewhere. Both sums extend to all requested points. The
    /// `M_l z`, whose kept entries may be fewer than `w̃₁`'s: past them every `M_l z` is zero, and so
    /// is `F`, whose every term reads a matrix (`CcsError::EmptyTerm`). `F` reads each matrix's line
    /// once a point and each term's repeated matrices by squaring ([`f_at`]). A claim's
    /// `Σ_y L̃_c · ẽ_c` has degree 2, so three products a pair give it at every point
    /// (`sum_mul_lines`). `eq_lo`, `γ`, `k_c` and `γ²` are applied once a round
    /// (`sum_position_factor`). The field is exact, so the values are those of `Q`'s lines at each
    /// point.
    pub(crate) fn position_evals(v: &PositionView<'_>, points: usize, power_rows: Option<&[bool]>) -> SecretVec<E> {
        let mats = v.ccs.len();
        let known = points.min(2 * v.b);
        let f_pairs = v.ccs.first().map_or(0, |t| t.len() / 2);
        // After factoring out equality on the current bit, the fixed gate has
        // degree seven when S is present and two when both endpoints of S vanish.
        let (gate_points, low_points) = if power_rows.is_some() {
            (8.min(points), 3.min(points))
        } else { (points, 0) };
        let work = |sums: &mut SecretVec<E>, ys: Range<usize>| {
            // The matrices' lines at the current point, then their slopes.
            let mut lines = SecretVec::<E>::zeros(2 * mats);
            let (range_sum, rest) = sums.split_at_mut(known);
            let (f_sum, rest) = rest.split_at_mut(gate_points);
            let (low_sum, claims) = rest.split_at_mut(low_points);
            for y in ys {
                let (i, j) = (2 * y, 2 * y + 1);
                let (mut w, dw) = (v.w[i], v.w[j] - v.w[i]);
                let h = v.eq_tail[y];
                for o in range_sum.iter_mut() {
                    *o = *o + range(w, v.b) * h;
                    w = w + dw;
                }
                if y < f_pairs {
                    let (vals, d) = lines.split_at_mut(mats);
                    for ((x, d), t) in vals.iter_mut().zip(d.iter_mut()).zip(v.ccs) {
                        (*x, *d) = (t[i], t[j] - t[i]);
                    }
                    let power = power_rows.map(|rows| rows.get(i).copied().unwrap_or(false) || rows.get(j).copied().unwrap_or(false));
                    let dst = if power == Some(false) { &mut *low_sum } else { &mut *f_sum };
                    for o in dst {
                        let value = match power {
                            Some(false) => vals[0] * vals[1] - vals[2],
                            Some(true) => {
                                let s = vals[3];
                                let cube = s * s * s;
                                vals[0] * vals[1] - vals[2] + cube * cube * s
                            }
                            None => f_at(v.f, vals),
                        };
                        *o = *o + value * h;
                        vals.iter_mut().zip(d.iter()).for_each(|(x, d)| *x = *x + *d);
                    }
                }
                // Claim `c`: `Σ_y L̃ ẽ` at 0 and 1, and the product of the slopes.
                for (s, (l, e, _)) in claims.as_chunks_mut::<3>().0.iter_mut().zip(&v.claims) {
                    s[0] = s[0] + l[i] * e[i];
                    s[1] = s[1] + l[j] * e[j];
                    s[2] = s[2] + (l[j] - l[i]) * (e[j] - e[i]);
                }
            }
        };
        let pairs = v.w.len() / 2;
        let sums = split(crate::support::par::threads_for(v.threads, pairs, 1 << 8), pairs, || SecretVec::zeros(known + gate_points + low_points + 3 * v.claims.len()), work, add);
        let gamma2 = v.gamma * v.gamma;
        let mut front = SecretVec::<E>::zeros(points);
        front[..known].copy_from_slice(&sums[..known]);
        extend(&mut front, known);
        let (f_sum, rest) = sums[known..].split_at(gate_points);
        let (low_sum, claims) = rest.split_at(low_points);
        let mut weighted_rows = SecretVec::<E>::zeros(points);
        weighted_rows[..gate_points].copy_from_slice(f_sum);
        extend(&mut weighted_rows, gate_points);
        if low_points > 0 {
            let mut low = SecretVec::<E>::zeros(points);
            low[..low_points].copy_from_slice(low_sum);
            extend(&mut low, low_points);
            for (row, value) in weighted_rows.iter_mut().zip(low.iter()) { *row = *row + *value; }
        }
        (0..points)
            .map(|x| {
                let x_e = E::from_base(Fq::reduce(x as u64));
                let acc = claims.as_chunks::<3>().0.iter().zip(&v.claims).fold(Secret::new(E::ZERO), |acc, (s, (_, _, k))| {
                    acc + (s[0] * (E::ONE - x_e) + s[1] * x_e + s[2] * (x_e * x_e - x_e)) * *k
                });
                let bit_weight = E::ONE - v.alpha + x_e * (v.alpha + v.alpha - E::ONE);
                (front[x] + weighted_rows[x] * v.gamma) * (v.eq_lo * bit_weight) + acc * gamma2
            })
            .collect()
    }

    /// A position bit's bind at `r`: each secret table to its [`kept`] entries and each public one
    /// whole, each table on a thread of its own ([`Halve`]), the tables split over the threads.
    /// `positions` is the positions left after the bind.
    pub(crate) fn bind_positions<'t>(threads: usize, r: E, positions: usize, secret: impl Iterator<Item = &'t mut SecretVec<E>>, public: impl Iterator<Item = &'t mut Vec<E>>) {
        let mut halves: Vec<Halve<'_>> = secret.map(Halve::Secret).chain(public.map(Halve::Public)).collect();
        let entries = halves.iter().map(Halve::len).sum();
        chunks(crate::support::par::threads_for(threads, entries, 1 << 12), &mut halves, |_, part| part.iter_mut().for_each(|t| t.bind(r, positions)));
    }
}
