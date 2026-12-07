//! # The merged sum-check's tables on the lane cube, by ring element (`laneScC`, `laneTabs`,
//! `laneTExpr`; DR-030, section 3 and its Cost)
//!
//! The honest prover's polynomial over all `ℓ₀ + ℓ₁` variables is
//!
//! `Q(X) = eq(X, α)·(NC(w̃₁(X)) + γ·F(X)) + γ²·(Σ_a K̃_{0,a}(X_lo)·ẽ^hi_a(X_hi)·w̃₀(X) + Σ_a ẽ_a(X)·Ũ_a(X))`,
//!
//! with `F` on the rows `M_l z` of the lane cube, `K_{0,a}` the witness claim's vectors, `ẽ^hi_a`
//! at the carried point's last ℓ₁ coordinates, `ẽ_a` at the whole carried point `r`, and
//! `U_a = Σ_l V_{l,a}`, the matrix claims' tables `laneVTab` summed over `l` (the MLE is linear, so
//! `Σ_{l,a} ẽ_a Ṽ_{l,a} = Σ_a ẽ_a Σ_l Ṽ_{l,a}`). Lean stores each whole-cube table as a vector of
//! `2^(ℓ₀+ℓ₁)` entries of E. Here no table spans the whole cube in E:
//!
//! * **The coefficient rounds act inside each ring element's 64 lanes** ([`Coefficients`]).
//! * **After them every table has an entry a position** ([`Positions`],
//!   `folding::claims::merged::prover::position_evals`).
//!
//! `U_a`'s rows read the columns' twisted reads `κ_i(c)` (`claims::prover::twisted_reads`), 2s values a
//! column, so no row's ring value is formed; each row's reads are made once (`claims::prover::row_reads`),
//! for the coefficient rounds' slot tables and the position tables. The field is exact, so every
//! round's values are those of `Q`'s round polynomial, and the messages are Lean's.

mod coefficients;
mod positions;

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use pgl_arith::{D, E, Fq, LOG_SLOTS, Rq};

use coefficients::Coefficients;
use positions::Positions;
use crate::folding::claims::prover::{row_reads, twisted_reads};
use crate::folding::claims::layout::{Layout, Owners};
use crate::support::backend::{Secret, SecretVec, chunks, split};
use crate::circuit::ccs::{Cell, Columns, Rows, Term};
use crate::folding::claims::merged::prover::{Power, add, k_table};
use crate::folding::Multiplier;
use crate::folding::transcript::schedule::ROWS;
use crate::support::sumcheck::{eq_prefix, eq_table};

/// What the tables read: the application's terms and cells, by row and by column, the layout and
/// its lanes by element, the input accumulator's carried point `r`, slack `u₀`, weights `ω` and its
/// claims at `r` (which the run carries), the assignment as `F` reads it (`pubZC`), the fresh
/// witness `w₁` on the elements the assignment's columns reach, the run's witness `w₀`, zero from
/// `w0_live` on, the rows up to the last with a cell, the count of columns that do not fit their
/// spans, `b`, `m` and the threads.
pub(crate) struct LaneTableInputs<'a> {
    pub(crate) prepared_rows: Option<Vec<MatrixRows>>,
    pub(crate) terms: &'a [Term],
    pub(crate) private: &'a [Vec<Cell>],
    pub(crate) public: &'a [Vec<Cell>],
    pub(crate) rows: &'a Rows,
    pub(crate) columns: &'a Columns,
    pub(crate) layout: &'a Layout,
    pub(crate) owners: &'a Owners,
    pub(crate) point: &'a [E],
    pub(crate) slack: &'a Rq,
    pub(crate) weights: &'a [Rq],
    pub(crate) claims: &'a [Secret<Rq>],
    pub(crate) zbar: &'a [Secret<Fq>],
    pub(crate) signed: &'a [[i8; D]],
    pub(crate) w1: &'a [Secret<Rq>],
    pub(crate) w0: &'a [Secret<Rq>],
    pub(crate) w0_live: usize,
    pub(crate) used_rows: usize,
    pub(crate) outside: Secret<Fq>,
    pub(crate) b: usize,
    pub(crate) m: usize,
    pub(crate) threads: usize,
}

/// The tables between rounds: the coefficient rounds', then the position rounds'.
pub(crate) struct LaneTables<'a> {
    phase: Phase<'a>,
}

enum Phase<'a> {    Coefficients(alloc::boxed::Box<Coefficients<'a>>),
    Positions(alloc::boxed::Box<Positions>),
    /// Only between the last coefficient bind and the position tables it makes.
    Moving,
}

/// A 64-slot term of the accumulator's part in the coefficient rounds: `coef · Σ P̃ · S̃` over the
/// slots left, `P` public and `S` secret, each halved a coefficient bit at a time.
struct Slots {
    public: Vec<E>,
    secret: SecretVec<E>,
    coef: E,
}

impl<'a> LaneTables<'a> {
    /// The tables at `(α, β_lo, γ)`.
    pub(crate) fn new(i: LaneTableInputs<'a>, alpha: &[E], beta_lo: &[E], gamma: E) -> LaneTables<'a> {
        let LaneTableInputs {
            prepared_rows,
            terms,
            private,
            public,
            rows,
            columns,
            layout,
            owners,
            point,
            slack,
            weights,
            claims,
            zbar,
            signed,
            w1,
            w0,
            w0_live,
            used_rows,
            outside,
            b,
            m,
            threads,
        } = i;
        let (r_lo, r_hi) = point.split_at(LOG_SLOTS);
        let row_elements = used_rows.div_ceil(D);
        let eq_r_lo = eq_table(r_lo, 1);
        let mats = prepared_rows.unwrap_or_else(|| rows_by_element(private, public, rows, zbar, row_elements, threads));
        let power_rows = (terms == crate::circuit::ccs::row::terms()).then(|| {
            let s = crate::circuit::ccs::row::S as usize;
            let mut blocks: Vec<_> = (0..row_elements).map(|p| rows.has_rows(s, p * D, (p + 1) * D)).collect();
            for cell in &public[s] {
                blocks[cell.row as usize / D] = true;
            }
            blocks
        });
        let power_slots = power_rows.as_ref().filter(|_| std::env::var_os("PGL_SPLIT_SEVENTH").is_some()).map(|blocks| {
            let s = crate::circuit::ccs::row::S as usize;
            let mut masks: Vec<u64> = blocks
                .iter()
                .enumerate()
                .map(|(p, &used)| {
                    if !used {
                        return 0;
                    }
                    (0..D).fold(0, |mask, slot| mask | (u64::from(rows.has_rows(s, p * D + slot, p * D + slot + 1)) << slot))
                })
                .collect();
            for cell in &public[s] {
                masks[cell.row as usize / D] |= 1 << (cell.row as usize % D);
            }
            masks
        });
        let (reads, u) = if w0_live == 0 && *slack == Rq::ZERO {
            (SecretVec::zeros(0), core::array::from_fn(|_| SecretVec::zeros(D)))
        } else {
            let eq_r_hi = eq_prefix(r_hi, row_elements, threads);
            let tw = Multiplier::of(&eq_table(beta_lo, 1));
            let g: Vec<[Rq; 2]> = weights[ROWS..].iter().map(|w| tw.coords().map(|t| t * *w)).collect();
            let reads = row_reads(private, rows, &twisted_reads(layout, owners, private, columns, &g, slack, w0, w0_live, threads), threads);
            let u = slot_reads(&reads, &eq_r_hi, threads);
            (reads, u)
        };
        let lo = |a: usize| -> Vec<E> { eq_r_lo.iter().map(|x| E::from_base(x.coord(a))).collect() };
        let claim = |a: usize| -> SecretVec<E> { (0..D).map(|t| Secret::<E>::from_base(claims[a].coeff(t))).collect() };
        let two = E::from_base(Fq::reduce(2));
        let mut slots: Vec<Slots> = (0..ROWS).map(|a| Slots { public: k_table(&weights[a], beta_lo), secret: claim(a), coef: E::ONE }).collect();
        let [u00, u01, u10, u11] = u;
        for (lb, secret, coef) in [(0, u00, E::ONE), (1, u01, two), (0, u11, E::ONE), (1, u10, E::ONE)] {
            slots.push(Slots { public: lo(lb), secret, coef });
        }
        let mut coefficients = Coefficients {
            f: terms.iter().map(Power::new).collect(),
            b,
            gamma,
            threads,
            m,
            lo_bits: LOG_SLOTS,
            lo_eq: vec![E::ONE],
            eq_lo: eq_table(&alpha[..LOG_SLOTS], 1),
            bound_digits: SecretVec::zeros(0),
            compact_digits: None,
            range_polys: None,
            low_polys: None,
            low_values: None,
            active_seventh: Vec::new(),
            fused_gate: std::env::var_os("PGL_FUSE_GATE").is_some(),
            seventh_moments: std::env::var_os("PGL_SEVENTH_MOMENTS").is_some(),
            gate_cache: None,
            fused_range: std::env::var_os("PGL_FUSE_RANGE").is_some(),
            range_cache: None,
            eq_hi: eq_prefix(&alpha[LOG_SLOTS..], w1.len().max(signed.len()).max(row_elements), threads),
            alpha: alpha.to_vec(),
            r_hi,
            w1,signed,
            w0,
            w0_live,
            mats,
            power_slots,
            boolean_columns: &rows.boolean_columns,
            power_rows,
            slots,
            reads,
            outside,
        };
        if b == 2 && w0.is_empty() && std::env::var_os("PGL_TERNARY_ENDPOINTS").is_some() && std::env::var_os("PGL_RANGE_ENDPOINTS").is_some() {
            coefficients.early_range(false, E::ZERO);
        }
        if std::env::var_os("PGL_GATE_ENDPOINTS").is_some()
            && !coefficients.fused_gate
            && let Some(masks) = &coefficients.power_slots
        {
            coefficients.active_seventh = masks.iter().enumerate().filter_map(|(p, &mask)| (mask != 0).then_some(p)).collect();
            coefficients.prepare_low_gate(D, None);
        }
        LaneTables { phase: Phase::Coefficients(alloc::boxed::Box::new(coefficients)) }
    }

    /// The current round's polynomial at `X = 0, …, degree`.
    pub(crate) fn evals(&self, degree: usize) -> SecretVec<E> {
        match &self.phase {
            Phase::Coefficients(c) => c.evals(degree + 1),
            Phase::Positions(p) => p.evals(degree + 1),
            Phase::Moving => unreachable!("the phases move inside bind"),
        }
    }

    /// Fix the current variable to `r`. The last coefficient bit's bind makes the position tables.
    pub(crate) fn bind(&mut self, r: E) {
        match &mut self.phase {
            Phase::Coefficients(c) => {
                let fuse = c.lo_bits == 1 && c.power_rows.is_some()
                    && c.w0_live == 0 && c.reads.is_empty()
                    && c.compact_digits.as_ref().map_or(c.bound_digits.len(),|x| x.rows) == c.w1.len().max(c.signed.len())
                    && std::env::var_os("PGL_FUSE_FINAL_BIND").is_some();
                c.bind(r, fuse);
                if c.lo_bits == 0 {
                    let Phase::Coefficients(c) = core::mem::replace(&mut self.phase, Phase::Moving) else { unreachable!("matched above") };
                    self.phase = Phase::Positions(alloc::boxed::Box::new(c.positions(fuse.then_some(r))));
                }
            }
            Phase::Positions(p) => p.bind(r),
            Phase::Moving => unreachable!("the phases move inside bind"),
        }
    }
}

pub(crate) struct MatrixRows {
    entries: SecretVec<Rq>,
    offsets: Vec<u32>,
    len: usize,
}

impl MatrixRows {
    fn len(&self) -> usize {
        self.len
    }
}

impl core::ops::Index<usize> for MatrixRows {
    type Output = Secret<Rq>;
    #[inline(always)]
    fn index(&self, p: usize) -> &Self::Output {
        if self.offsets.is_empty() {
            return &self.entries[p];
        }
        let i = self.offsets[p];
        const ZERO: Secret<Rq> = Secret::new(Rq::ZERO);
        if i == u32::MAX {
            return &ZERO;
        }
        &self.entries[i as usize]
    }
}

/// `M_l z` on the lane cube's rows, its private cells and its public ones (`mulVecTab`), as
/// `elements` ring elements a matrix, element `p` holding rows `64p` to `64p + 63` (secret). Each
/// row sums its private cells in F_q from the setup's index, the elements split over the threads,
/// and the public cells then add into their rows. Every index is public.
pub(in crate::folding) fn rows_by_element(
    private: &[Vec<Cell>],
    public: &[Vec<Cell>],
    rows: &Rows,
    z: &[Secret<Fq>],
    elements: usize,
    threads: usize,
) -> Vec<MatrixRows> {
    let sparse = std::env::var_os("PGL_SPARSE_BLOCK_CELLS").is_some();
    let pack = std::env::var_os("PGL_PACK_ROWS").is_some();
    public
        .iter()
        .enumerate()
        .map(|(l, public)| {
            let mut positions = Vec::new();
            let mut offsets = Vec::new();
            if pack && l != 0 && elements > 0 {
                let mut used: Vec<_> = (0..elements).map(|p| rows.boolean_columns.get(p).is_none_or(Option::is_none) && rows.has_rows(l, D*p, D*(p+1))).collect();
                for cell in public { used[cell.row as usize / D] = true; }
                if used.iter().any(|v| !*v) {
                    offsets = vec![u32::MAX; elements];
                    for (p, present) in used.into_iter().enumerate() {
                        if present {
                            offsets[p] = positions.len() as u32;
                            positions.push(p);
                        }
                    }
                }
            }
            let packed = !offsets.is_empty();
            if pack && std::env::var_os("PGL_FRESH_PROFILE").is_some() {
                std::eprintln!("matrix-blocks {l} kept={} total={elements}", if packed { positions.len() } else { elements });
            }
            let mut t = SecretVec::<Rq>::zeros(if packed { positions.len() } else { elements });
            chunks(threads, &mut t, |first, piece| {
                for (x, ix) in piece.iter_mut().zip(first..) {
                    let p = if packed { positions[ix] } else { ix };
                    if let Some(&Some(base)) = rows.boolean_columns.get(p) {
                        if l == 0 {
                            let first = base as usize;
                            *x = Secret::<Rq>::from_coeffs(z[first..first + D].try_into().expect("a whole boolean gate block"));
                        }
                        continue;
                    }
                    if sparse {
                        for c in rows.interval(private, l, D*p, D*(p+1)) {
                            x.add_scaled_coefficient(c.row as usize % D, z[c.col as usize], c.val);
                        }
                        continue;
                    }
                    *x = Secret::<Rq>::from_coeffs(core::array::from_fn(|s| rows.row(private, l, D * p + s).fold(Secret::new(Fq::ZERO), |sum, c| sum + z[c.col as usize] * c.val)));
                }
            });
            for c in public {
                let (p, s) = (c.row as usize / D, c.row as usize % D);
                let ix = if packed { offsets[p] as usize } else { p };
                if sparse {
                    t[ix].add_scaled_coefficient(s, z[c.col as usize], c.val);
                    continue;
                }
                let v = z[c.col as usize] * c.val;
                t[ix] = t[ix] + Secret::<Rq>::from_coeffs(core::array::from_fn(|i| if i == s { v } else { Secret::new(Fq::ZERO) }));
            }
            MatrixRows { entries: t, offsets, len: elements }
        })
        .collect()
}

/// `U'_{a,b'}(t) = Σ_p H_{b'}(p) · U_a(t + 64p)`, with `H_{b'}(p) = coord_{b'}(eq(r_hi, p))`, as
/// `[U'_{0,0}, U'_{0,1}, U'_{1,0}, U'_{1,1}]`, 64 slots each, from the rows' reads `reads`
/// (`claims::prover::row_reads`), the elements split over the threads.
fn slot_reads(reads: &[Secret<E>], eq_r_hi: &[E], threads: usize) -> [SecretVec<E>; 4] {
    let work = |sums: &mut SecretVec<E>, elements: Range<usize>| {
        for p in elements {
            let u = &reads[2 * D * p..2 * D * (p + 1)];
            for t in 0..D {
                for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let at = (2 * a + b) * D + t;
                    sums[at] = sums[at] + u[2 * t + a].scale(eq_r_hi[p].coord(b));
                }
            }
        }
    };
    let sums = split(threads, reads.len() / (2 * D), || SecretVec::zeros(4 * D), work, add);
    core::array::from_fn(|i| sums[i * D..(i + 1) * D].iter().copied().collect())
}
