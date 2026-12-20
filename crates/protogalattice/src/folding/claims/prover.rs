//! # The claims and the twisted reads of secret witnesses on the lane cube, by element
//! (`laneValC`, `laneVTab`; DR-030, section 3 and its Cost)
//!
//! A column's ring value is `col_c = Σ_i 3^i X^{−t_i} w_{k_i}` over its digits' lanes
//! (`colDigC`). Both kernels here read a witness one ring element at a time, an element on one
//! thread, through the layout's lanes by element ([`Owners`]).
//!
//! * **The claims** ([`secret_claims`]). Matrix claim `(l + 1, a)` at a point is
//!   `Σ_c μ_{l,a}(c) · col_c`, with the public weight `μ_{l,a}(c) = Σ coord_a(eq(point, y)) · v`
//!   over matrix `l`'s private cells `(y, c, v)`, as the final check on a public witness sums it
//!   (`folding::decide::claims`). By element it is `Σ_k B_{l,a}(k) · w_k`, where the public block
//!   `B_{l,a}(k) = Σ μ_{l,a}(c) 3^i X^{−t}` runs over element `k`'s lanes `(t, c, i)`. By its
//!   pieces it is `Σ_c μ_{l,a}(c) P_{k,c}` over the columns `c` with lanes on it, with the pieces'
//!   patterns `P_{k,c}` ([`Owners::pieces`]), so each pattern's pieces add
//!   `P · Σ_{(k,c)} μ_{l,a}(c) w_k`, a scaled sum of 64 word products a piece and one ring product
//!   a pattern. An element read by its block, such as one of 64 one-lane columns, has its block
//!   product added unreduced into the thread's sum (`Products`, the commitment's tiles), which
//!   reduces once a thread, so it costs `2s` products and not 64 columns' scales. The witness
//!   claim scales each element by `coord_a(eq(point_hi, k))`.
//! * **The twisted reads** ([`twisted_reads`]). The sum-check's accumulator term reads matrix
//!   claim `l + 1` through `V_{l,a}(y) = ⟨ê(β_lo), cf(ω_{2(l+1)+a} · ρ_l(y))⟩` on each row `y`
//!   (`laneVTab`), and a row is its cells applied to the columns' values, so it reads each column
//!   through `κ_i(c) = ⟨ê(β_lo), cf(ω_{2+i} · col_c)⟩`, `i = 2l + a`. With `g_{i,b} = tw(ê_b) · ω_{2+i}`
//!   (`ct(tw(e) · p) = ⟨e, cf(p)⟩`, DR-003), `⟨ê_b, cf(ω · X^{−t} · w)⟩` is coefficient `t` of
//!   `g_{i,b} · w`. So an element's `4s` twisted copies `g_{i,b} · w_k` give every lane's reading
//!   (`kCoeffLC_eq_twRead`), and `κ_i(c) = Σ_i 3^i (g_{i,0} w_{k_i})_{t_i} + (g_{i,1} w_{k_i})_{t_i} u`.
//!   A piece of pattern `P` on element `k` gives its column `ct(g_{i,b} P w_k)`, one product in E
//!   a coefficient against the public `tw(g_{i,b} P)` (`ctAtC_mul_eq_sum`), and no copy.
//!
//! Every index and every count here is public (the layout, the cells, the live bound), and the
//! witnesses are read as `Secret<Rq>` and multiplied by public elements only.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use pgl_arith::{D, E, Fq, LOG_SLOTS, Pieces, Products, Rq};

use super::layout::{Layout, Owners};
use crate::support::backend::{ClaimScale, Secret, SecretVec, chunks, split, with_dit};
use crate::circuit::ccs::{Cell, Columns};
use crate::folding::claims::merged::prover::fill;
use super::twist::twist;
use crate::support::sumcheck::eq_prefix;

/// `3^i` for `i < n`.
fn threes(n: usize) -> Vec<Fq> {
    let three = Fq::reduce(3);
    (0..n).scan(Fq::ONE, |p, _| {
        let x = *p;
        *p *= three;
        Some(x)
    })
    .collect()
}

fn column_sum<'a>(mut cells: impl Iterator<Item = &'a Cell>, eq_rows: &[E]) -> [Fq; 2] {
    let Some(first) = cells.next() else { return [Fq::ZERO; 2] };
    let Some(second) = cells.next() else {
        let row = eq_rows[first.row as usize];
        let weight = if first.val == Fq::ONE { row } else if first.val == -Fq::ONE { -row } else { row.scale(first.val) };
        return [weight.re, weight.im];
    };
    let mut sums = [0u128; 2];
    let mut carries = [0u32; 2];
    // The column index stores the total cell count in a u32. Each cell
    // adds one product, so each coordinate has at most that many carries.
    for cell in [first, second].into_iter().chain(cells) {
        let weight = eq_rows[cell.row as usize];
        for (i, coordinate) in [weight.re, weight.im].into_iter().enumerate() {
            let term = u128::from(coordinate.get()) * u128::from(cell.val.get());
            let (sum, carry) = sums[i].overflowing_add(term);
            sums[i] = sum;
            carries[i] += u32::from(carry);
        }
    }
    core::array::from_fn(|i| Fq::from_u160(sums[i], carries[i]))
}

/// Public row weights at one sum-check point, packed by column in ascending matrix order.
pub struct SparseColumnWeights<'a> {
    groups: &'a crate::circuit::ccs::ColumnGroups,
    values: Vec<[Fq; 2]>,
    #[cfg(feature = "compress")]
    plan_bytes: usize,
    #[cfg(feature = "compress")]
    pattern_bytes: usize,
    dictionary: Option<&'a [u32]>,
}

impl<'a> SparseColumnWeights<'a> {
    #[cfg(feature = "compress")]
    pub(crate) fn new(setup: &'a crate::folding::LaneSetup, point: &[E], budget: usize, threads: usize) -> Option<Self> {
        let count = setup.layout().columns();
        let private = setup.private_matrices();
        if count == 0 || private.len() > u8::BITS as usize || budget == 0 {
            return None;
        }
        let index_bytes = count.checked_mul(size_of::<u32>() + size_of::<u8>())?.checked_add(size_of::<u32>())?;
        let slots = count.checked_mul(private.len())?;
        // Before installing an index in the setup, reserve for the worst case: each occupied
        // group accounts for at least one cell and at most one (column, matrix) slot.
        let max_groups = slots.min(private.iter().map(Vec::len).sum());
        let remaining = budget.checked_sub(index_bytes)?;
        if max_groups > remaining / size_of::<[Fq; 2]>() {
            return None;
        }
        let columns = setup.columns();
        let groups = columns.groups(private)?;
        let entries = groups.offsets[count] as usize;
        let planned = std::env::var_os("PGL_WEIGHT_PLAN").is_some() && entries <= remaining / (size_of::<[Fq; 2]>() + size_of::<u32>());
        let plan = planned.then(|| columns.weight_plan(groups, private));
        let plan_width = if planned { size_of::<u32>() } else { 0 };
        const TILE: usize = 256;
        let rows = eq_prefix(point, setup.rows().used(), threads);
        let patterns = (point.len() >= 6
            && std::env::var_os("PGL_COLUMN_PATTERNS").is_some()
            && entries.saturating_mul(20 + plan_width).saturating_add(32 << 20) <= remaining)
            .then(|| {
                let plan = columns.patterns(groups, private);
                let low = eq_prefix(&point[..6], 64, threads);
                let high = eq_prefix(&point[6..], setup.rows().used().div_ceil(64), threads);
                let values = plan.weights(&low);
                (plan, high, values)
            });
        let mut values = vec![[Fq::ZERO; 2]; entries];
        // Column zero can hold more cells than every other column in a tile combined.
        // Its aligned constant runs already have an evaluator shared by prover and verifier.
        let (constant, mut remaining) = values.split_at_mut(groups.offsets[1] as usize);
        let used = groups.masks[0];
        for (dst, (_, column)) in constant.iter_mut().zip(setup.constant_columns().iter().enumerate().filter(|(m, _)| used & (1 << m) != 0)) {
            let value = column.at(point);
            *dst = [value.re, value.im];
        }
        let mut tiles = Vec::with_capacity(count.div_ceil(TILE));
        for first in (1..count).step_by(TILE) {
            let end = (first + TILE).min(count);
            let (tile, rest) = remaining.split_at_mut((groups.offsets[end] - groups.offsets[first]) as usize);
            tiles.push(tile);
            remaining = rest;
        }
        crate::support::par::chunks(threads, &mut tiles, |first_tile, tiles| {
            for (tile, index) in tiles.iter_mut().zip(first_tile..) {
                let first = 1 + TILE * index;
                if let Some((plan,high,weights))=&patterns{
                    use crate::circuit::ccs::ColumnPatterns;
                    let offset=groups.offsets[first] as usize;
                    for c in first..(first+TILE).min(count){
                        let start=groups.offsets[c] as usize;
                        let end=groups.offsets[c+1] as usize;
                        let codes=&plan.codes[start..end];let dst=&mut tile[start-offset..end-offset];
                        if !codes.contains(&ColumnPatterns::RAW){
                            for (out,&code) in dst.iter_mut().zip(codes){*out=ColumnPatterns::read(code,&rows,high,weights).unwrap();}
                        }else{
                            for ((out,&code),cells) in dst.iter_mut().zip(codes).zip(columns.occupied(private,c,groups.masks[c])){
                                *out=ColumnPatterns::read(code,&rows,high,weights).unwrap_or_else(||column_sum(cells,&rows));
                            }
                        }
                    }
                    continue;
                }
                if let Some(plan) = plan {
                    let offset = groups.offsets[first] as usize;
                    for c in first..(first + TILE).min(count) {
                        let start = groups.offsets[c] as usize;
                        let end = groups.offsets[c+1] as usize;
                        let output = &mut tile[start-offset..end-offset];
                        let reads = &plan[start..end];
                        if reads.contains(&u32::MAX) {
                            for (dst, cells) in output.iter_mut().zip(columns.occupied(private, c, groups.masks[c])) {
                                *dst = column_sum(cells, &rows);
                            }
                        } else {
                            for (dst, &code) in output.iter_mut().zip(reads) {
                                let entry = rows[(code >> 1) as usize];
                                let entry = if code & 1 == 0 { entry } else { -entry };
                                *dst = [entry.re, entry.im];
                            }
                        }
                    }
                    continue;
                }
                let weights = (first..(first + TILE).min(count)).flat_map(|c| columns.occupied(private, c, groups.masks[c]));
                for (dst, cells) in tile.iter_mut().zip(weights) {
                    *dst = column_sum(cells, &rows);
                }
            }
        });
        #[cfg(feature = "compress")]
        let pattern_bytes = patterns.as_ref().map_or(0, |p| p.0.bytes);
        Some(Self {
            groups,
            values,
            #[cfg(feature = "compress")]
            plan_bytes: entries * plan_width + pattern_bytes,
            #[cfg(feature = "compress")]
            pattern_bytes,
            dictionary: None,
        })
    }

    #[cfg(feature = "compress")]
    pub(crate) fn shared_index_bytes(&self) -> usize {
        core::mem::size_of_val(&self.groups.offsets[..]) + self.groups.masks.len() + self.pattern_bytes
    }

    #[cfg(feature = "compress")]
    pub(crate) fn bytes(&self) -> usize {
        // Charge the shared index on each use so independent setups and repeated ones both fit.
        core::mem::size_of_val(&self.values[..]) + core::mem::size_of_val(&self.groups.offsets[..]) + self.groups.masks.len() + self.plan_bytes
    }

    #[cfg(feature = "compress")]
    pub(crate) fn compact_for_g(&mut self, setup: &'a crate::folding::LaneSetup, budget: usize) {
        let (map, unique) = setup.columns().weight_dictionary(self.groups, setup.private_matrices(), setup.rows().used());
        let plan_bytes = core::mem::size_of_val(&map[..]);
        let needed = self.bytes() - self.values.len() * size_of::<[Fq; 2]>() + unique * size_of::<[Fq; 2]>() + plan_bytes;
        if needed > budget || *unique >= map.len() {
            return;
        }
        let mut written = 0;
        for (source, &dest) in map.iter().enumerate() {
            if dest as usize == written {
                self.values[written] = self.values[source];
                written += 1;
            }
        }
        assert_eq!(written, *unique);
        self.values.truncate(written);
        self.values.shrink_to_fit();
        self.dictionary = Some(map);
        self.plan_bytes += plan_bytes;
    }

    /// The matrix and its two base-field coordinates for each occupied group of this column.
    pub fn column(&self, column: usize) -> impl Iterator<Item = (usize, &[Fq; 2])> {
        let mut mask = self.groups.masks[column];
        let start = self.groups.offsets[column] as usize;
        let end = self.groups.offsets[column + 1] as usize;
        (start..end).map(move |i| {
            let matrix = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot = self.dictionary.map_or(i, |map| map[i] as usize);
            (matrix, &self.values[slot])
        })
    }

    #[cfg(feature = "compress")]
    pub(crate) fn constant_column(&self, matrices: usize) -> Vec<E> {
        let mut constant = vec![E::ZERO; matrices];
        for (matrix, &[re, im]) in self.column(0) {
            constant[matrix] = E { re, im };
        }
        constant
    }

    #[cfg(feature = "compress")]
    pub(crate) fn projection_entries(&self, column: usize) -> Option<(&[[Fq; 2]], u8)> {
        self.dictionary.is_none().then(|| self.parts(column))
    }

    fn parts(&self, column: usize) -> (&[[Fq; 2]], u8) {
        let offsets = &self.groups.offsets[column..=column + 1];
        (&self.values[offsets[0] as usize..offsets[1] as usize], self.groups.masks[column])
    }
}

/// `μ_{l,a}(c) = Σ coord_a(eq(point, y)) · v` over matrix `l`'s private cells `(y, c, v)`, at
/// `c · s + l`, for every one of the `cols` columns (`colWeightC` at the lane cube's rows), from
/// `eq(point, ·)` on the rows up to the last with a cell, each column's cells read once, the
/// columns split over the threads. Public.
fn weights(private: &[Vec<Cell>], columns: &Columns, cols: usize, eq_rows: &[E], threads: usize) -> Vec<[Fq; 2]> {
    let s = private.len();
    let mut mu = vec![[Fq::ZERO; 2]; cols * s];
    const COLUMNS_PER_TILE: usize = 256;
    if s == 0 {
        return mu;
    }
    let mut tiles: Vec<_> = mu.chunks_mut(COLUMNS_PER_TILE * s).collect();
    crate::support::par::chunks(threads, &mut tiles, |first, tiles| {
        for (tile, index) in tiles.iter_mut().zip(first..) {
            for (column, dst) in (index * COLUMNS_PER_TILE..).zip(tile.chunks_mut(s)) {
                for (matrix, cells) in columns.column(private, column) {
                    dst[matrix] = column_sum(cells, eq_rows);
                }
            }
        }
    });
    mu
}

/// `laneValC` for `K` instances `(u_k, w_k)` at `point ∈ E^{ℓ₀+ℓ₁}`: for each `k`, at
/// `k · 2(s + 1) + 2l + a`, claim `l`'s coordinate `a`. Claim 0 is `Σ_j coord_a(eq(point_hi, j)) w_j`
/// and claim `l + 1` is `Σ_c μ_{l,a}(c) · col_c`, with `col_0 = u_k`. `w(j)` gives the instances'
/// elements `j`, every one zero from `live` on; the layout's lanes are `owners`, of the `cols`
/// columns on `m` elements; every private cell's row is below `used`. `eq(point, ·)` is read on the
/// rows below `used` and `eq(point_hi, ·)` on the elements below `live` alone (`eq_prefix`).
///
/// A piece of element `k`, column `c` and pattern `P` adds `μ_{l,a}(c) P · w_k`, so the pieces of
/// each pattern add `P · Σ μ_{l,a}(c) w_k`: their scaled sum takes 64 word products a piece
/// (`Scaled`), and its product with `P` is taken once. An element read by its block takes a ring
/// product. The elements split over `threads`, each thread's sums unreduced and reduced at its
/// end, at most `2^24` terms a sum, below the `2^40` a scaled sum takes and the `2^49` a sum of
/// products takes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn secret_claims<const K: usize, S: ClaimScale>(
    private: &[Vec<Cell>],
    columns: &Columns,
    owners: &Owners,
    cols: usize,
    u: &[Rq; K],
    w: impl Fn(usize) -> [Secret<Rq>; K] + Sync,
    live: usize,
    used: usize,
    point: &[E],
    threads: usize,
    sparse: Option<&SparseColumnWeights<'_>>,
) -> SecretVec<Rq> {
    let eq_hi = eq_prefix(&point[LOG_SLOTS..], live, threads);
    let s = private.len();
    let n = 2 * (s + 1);
    let dense = sparse.is_none().then(|| weights(private, columns, cols, &eq_prefix(point, used, threads), threads));
    let column = |c: usize| {
        let (slice, mut mask) = match sparse {
            Some(weights) => weights.parts(c),
            None => (&dense.as_ref().unwrap()[c * s..(c + 1) * s], 0),
        };
        slice.iter().enumerate().map(move |(i, weight)| {
            let matrix = if sparse.is_some() {
                let matrix = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                matrix
            } else { i };
            (matrix, weight)
        })
    };
    let three = threes(owners.digits());
    let patterns = owners.patterns();
    // A thread's sums, unreduced: the witness claim of each instance, each block's products, and
    // each pattern's `Σ μ_{l,a}(c) w_k` of each instance, at `(p · K + k) · 2s + 2l + a`.
    let by_pattern = K * 2 * s;
    #[cfg(feature = "compress")]
    use pgl_arith::rq::evaluations::{EvaluationProducts, Evaluations};
    #[cfg(feature = "compress")]
    let evaluated = K == 1 && std::env::var_os("PGL_EVALUATED_CLAIMS").is_some();
    struct Sums<S: ClaimScale> {
        wit: SecretVec<S>,
        blocks: SecretVec<Products>,
        #[cfg(feature = "compress")]
        evaluated: Option<SecretVec<EvaluationProducts>>,
        pattern: SecretVec<S>,
    }
    let zero = || Sums::<S> {
        wit: SecretVec::zeros(K * 2),
        blocks: SecretVec::zeros({
            #[cfg(feature = "compress")]
            {
                if evaluated { 0 } else { by_pattern }
            }
            #[cfg(not(feature = "compress"))]
            {
                by_pattern
            }
        }),
        #[cfg(feature = "compress")]
        evaluated: evaluated.then(|| SecretVec::zeros(by_pattern)),
        pattern: SecretVec::zeros(patterns.len() * by_pattern),
    };
    let work = |sums: &mut Sums<S>, elements: Range<usize>| {
        let (mut wp, mut bp) = ([Secret::new(Pieces::ZERO); K], Pieces::ZERO);
        let mut blocks = vec![Rq::ZERO; 2 * s];
        for j in elements {
            let wj = w(j);
            let operands = wj.each_ref().map(S::prepare);
            for (k, x) in operands.iter().enumerate() {
                for a in 0..2 {
                    S::accumulate(&mut sums.wit[2 * k + a], eq_hi[j].coord(a), x);
                }
            }
            let pieces = owners.pieces(j);
            if !pieces.is_empty() {
                for piece in pieces {
                    let (c, p) = (piece.column as usize, piece.pattern as usize);
                    let group = &mut sums.pattern[p * by_pattern..(p + 1) * by_pattern];
                    for (i, &mul) in column(c).flat_map(|(l, w)| w.iter().enumerate().map(move |(a, x)| (2 * l + a, x))).filter(|(_, m)| **m != Fq::ZERO) {
                        for (k, x) in operands.iter().enumerate() {
                            S::accumulate(&mut group[k * 2 * s + i], mul, x);
                        }
                    }
                }
                continue;
            }
            let lanes = owners.of(j);
            if lanes.len() == 0 {
                continue;
            }
            blocks.iter_mut().for_each(|b| *b = Rq::ZERO);
            if let Some(range) = owners.single_digit_columns(j) {
                for (t, c) in range.enumerate() {
                    let at = (D - t) % D;
                    for (l, &[re, im]) in column(c) {
                        blocks[2 * l].coeffs_mut()[at] = if t == 0 { re } else { -re };
                        blocks[2 * l + 1].coeffs_mut()[at] = if t == 0 { im } else { -im };
                    }
                }
            } else {
                owners.visit_columns(j, |c, digit, lanes| {
                    for (l, mul) in column(c) {
                        for (t, &scale) in lanes.clone().zip(&three[digit..]) {
                            let at = (D - t) % D;
                            let signed = if t == 0 { scale } else { -scale };
                            for a in 0..2 {
                                blocks[2 * l + a].coeffs_mut()[at] = signed * mul[a];
                            }
                        }
                    }
                });
            }
            #[cfg(feature="compress")]
            if let Some(acc)=&mut sums.evaluated {
                let mut witness=[Secret::new(Evaluations::ZERO);K];
                for (x,p) in wj.iter().zip(&mut witness) { x.evaluations(p); }
                for (i,block) in blocks.iter().enumerate().filter(|(_,b)|**b!=Rq::ZERO) {
                    let mut public=Evaluations::ZERO;block.evaluations(&mut public);
                    for (k,x) in witness.iter().enumerate() { acc[k*2*s+i].add_public_product(&public,x); }
                }
                continue;
            }
            for (x, p) in wj.iter().zip(&mut wp) {
                x.pieces(p);
            }
            for (i, block) in blocks.iter().enumerate().filter(|(_, b)| **b != Rq::ZERO) {
                block.pieces(&mut bp);
                for (k, p) in wp.iter().enumerate() {
                    sums.blocks[k * 2 * s + i].add(&bp, p);
                }
            }
        }
    };
    // A thread's sums, reduced: the claims, then each pattern's sums. The threads' reduced sums
    // add up, each thread's kept unreduced until its last piece.
    let reduce = |sums: &Sums<S>| -> SecretVec<Rq> {
        with_dit(|| {
            let mut out = SecretVec::zeros(K * n + sums.pattern.len());
            for k in 0..K {
                for a in 0..2 {
                    out[k * n + a] = S::finish(&sums.wit[2 * k + a]);
                }
                for i in 0..2 * s {
                    #[cfg(feature="compress")]
                    if let Some(values)=&sums.evaluated {
                        out[k*n+2+i]=values[k*2*s+i].evaluation_value();
                        continue;
                    }
                    out[k * n + 2 + i] = sums.blocks[k * 2 * s + i].value();
                }
            }
            for (dst, src) in out[K * n..].iter_mut().zip(sums.pattern.iter()) {
                *dst = S::finish(src);
            }
            out
        })
    };
    let add = |mut a: SecretVec<Rq>, b: SecretVec<Rq>| {
        if a.is_empty() {
            b
        } else {
            for (x, y) in a.iter_mut().zip(b.iter()) {
                *x = *x + *y;
            }
            a
        }
    };
    let (last, done) = split(threads, live, || (zero(), SecretVec::default()), |r, elements| work(&mut r.0, elements), |a, b| {
        let b = add(b.1, reduce(&b.0));
        (a.0, add(a.1, b))
    });
    let out = add(done, reduce(&last));
    let (head, by) = out.split_at(K * n);
    let mut claims: SecretVec<Rq> = head.iter().copied().collect();
    for (p, sums) in patterns.iter().zip(by.chunks(by_pattern)) {
        for (k, sums) in sums.chunks(2 * s).enumerate() {
            for (i, x) in sums.iter().enumerate() {
                claims[k * n + 2 + i] = claims[k * n + 2 + i] + *x * *p;
            }
        }
    }
    for (k, uk) in u.iter().enumerate() {
        for (i, mul) in column(0).flat_map(|(l, w)| w.iter().enumerate().map(move |(a, x)| (2 * l + a, x))) {
            claims[k * n + 2 + i] = claims[k * n + 2 + i] + uk.scale(*mul);
        }
    }
    claims
}

/// The twisted reads `κ_i(c) = ⟨ê(β_lo), cf(ω_{2+i} · col_c(u₀, w₀))⟩` for `i < 2s`, one table of
/// the `cols` columns each, from `g[i] = [g_{i,0}, g_{i,1}]`, `g_{i,b} = tw(ê_b(β_lo)) · ω_{2+i}`.
/// Column 0 reads `u₀`, `(g_{i,b} · u₀)_0`. A column with no private cell is read by no row and
/// stays 0. `w₀` is zero from `live` on, so a lane there reads 0.
///
/// A piece of pattern `P` of column `c` on element `k` ([`Owners::pieces`]) is the column's part
/// `P · w_k`, read as `ct(tw(ê_b) · ω_{2+i} · P · w_k) = Σ_t tw(g_{i,b} · P)_t · cf(w_k)_t`
/// (`ctAtC_mul_eq_sum`, `kCoeffLC_eq_twRead`): one product in E a coefficient and read
/// ([`Secret::dot`]), from the public `tw(g_{i,b} · P)`, `4s` ring products a pattern. An element
/// read by its block is read lane by lane from its `4s` copies `g_{i,b} · w_k`.
///
/// The columns split over the threads in consecutive pieces. A piece computes an element's copies
/// when its next column reads a lane of it, and keeps them while the columns after read the same
/// element, so the layout's order, every column after the last on its elements, takes each
/// element's copies about once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn twisted_reads(
    layout: &Layout,
    owners: &Owners,
    private: &[Vec<Cell>],
    columns: &Columns,
    g: &[[Rq; 2]],
    u0: &Rq,
    w0: &[Secret<Rq>],
    live: usize,
    threads: usize,
) -> Vec<SecretVec<E>> {
    let three = threes(layout.digits());
    let pieces: Vec<[Pieces; 2]> = g
        .iter()
        .map(|gi| {
            gi.map(|x| {
                let mut p = Pieces::ZERO;
                x.pieces(&mut p);
                p
            })
        })
        .collect();
    let at_zero: Vec<E> = g.iter().map(|[g0, g1]| E { re: (*g0 * *u0).coeff(0), im: (*g1 * *u0).coeff(0) }).collect();
    // Each pattern's reads, `tw(g_{i,b} · P)` in coordinate `b`.
    let reads: Vec<Vec<[E; D]>> = owners
        .patterns()
        .iter()
        .map(|p| {
            g.iter()
                .map(|[g0, g1]| {
                    let [k0, k1] = [*g0 * *p, *g1 * *p].map(|h| twist(|t| h.coeff(t)));
                    core::array::from_fn(|t| E { re: k0.coeff(t), im: k1.coeff(t) })
                })
                .collect()
        })
        .collect();
    let copy = |p: &Pieces, x: &Secret<Pieces>| {
        let mut sum = Secret::new(Products::ZERO);
        sum.add(p, x);
        sum.value()
    };
    fill(threads, layout.columns(), g.len(), |first, tables| {
        let mut held: Option<usize> = None;
        let mut copies = SecretVec::<Rq>::zeros(2 * g.len());
        let mut xp = Secret::new(Pieces::ZERO);
        for c in first..first + tables[0].len() {
            let at = c - first;
            if c == 0 {
                for (t, v) in tables.iter_mut().zip(&at_zero) {
                    t[at] = Secret::new(*v);
                }
                continue;
            }
            if columns.column(private, c).next().is_none() {
                continue;
            }
            // The element of the column's last digit read through a piece: a piece is read once,
            // at its first digit.
            let mut read_on: Option<usize> = None;
            for ((k, t), scale) in layout.span(c).zip(&three) {
                if k >= live {
                    continue;
                }
                if let Some(p) = owners.pattern(k, c) {
                    if read_on != Some(k) {
                        for (table, read) in tables.iter_mut().zip(&reads[p]) {
                            table[at] = table[at] + w0[k].dot(0, read);
                        }
                        read_on = Some(k);
                    }
                    continue;
                }
                if held != Some(k) {
                    w0[k].pieces(&mut xp);
                    for (i, [p0, p1]) in pieces.iter().enumerate() {
                        copies[2 * i] = copy(p0, &xp);
                        copies[2 * i + 1] = copy(p1, &xp);
                    }
                    held = Some(k);
                }
                for (i, table) in tables.iter_mut().enumerate() {
                    let read = Secret::<E>::from_base(copies[2 * i].coeff(t)) + Secret::<E>::from_base(copies[2 * i + 1].coeff(t)) * E { re: Fq::ZERO, im: Fq::ONE };
                    table[at] = table[at] + read.scale(*scale);
                }
            }
        }
    })
}

/// `u_a(y) = Σ_l Σ v · κ_{2l+a}(c)` over the private cells `(y, c, v)` of each row `y` up to the
/// last with one, through the rows' index, at `2y + a`: the lane cube's `U_a = Σ_l V_{l,a}`, which
/// the accumulator's matrix term reads, in the coefficient rounds by slot and in the position
/// rounds at `ρ_lo`. Each element's 64 rows are written by one thread, in pieces of a few
/// elements, since the rows' cells are uneven.
pub(crate) fn row_reads(private: &[Vec<Cell>], rows: &crate::circuit::ccs::Rows, kappa: &[SecretVec<E>], threads: usize) -> SecretVec<E> {
    let mut u = SecretVec::<E>::zeros(2 * D * rows.used().div_ceil(D));
    let mut elements: Vec<&mut [Secret<E>]> = u.chunks_mut(2 * D).collect();
    chunks(threads, &mut elements, |first, piece| {
        for (out, p) in piece.iter_mut().zip(first..) {
            for t in 0..D {
                let y = D * p + t;
                for l in 0..private.len() {
                    for cell in rows.row(private, l, y) {
                        for a in 0..2 {
                            out[2 * t + a] = out[2 * t + a] + kappa[2 * l + a][cell.col as usize].scale(cell.val);
                        }
                    }
                }
            }
        }
    });
    u
}

/// Encode the layout's consecutive lanes by column, checking each span at its first lane.
fn encode_packed(offsets: &[u32], z: &[Secret<Fq>], elements: usize, threads: usize) -> (SecretVec<Rq>, Secret<Fq>) {
    const TILE: usize = 64;
    let mut w = SecretVec::<Rq>::zeros(elements);
    let mut counts = SecretVec::<Fq>::zeros(elements.div_ceil(TILE));
    let mut tasks: Vec<_> = w.chunks_mut(TILE).zip(counts.iter_mut()).collect();
    // Drop the padded columns of width zero, including any after the final filled ring.
    let occupied = offsets.partition_point(|v| v < offsets.last().expect("a layout has a constant column"));
    chunks(threads, &mut tasks, |first_tile, tasks| {
        for (tile, (rings, count)) in tasks.iter_mut().enumerate() {
            let first = (first_tile + tile) * TILE * D;
            let end = first + rings.len() * D;
            let column = offsets.partition_point(|&v| v as usize <= first).saturating_sub(1);
            for c in column..occupied {
                let start = offsets[c] as usize;
                let stop = offsets[c+1] as usize;
                if start >= end { break; }
                let width = stop - start;
                if width == 0 { continue; }
                let outside = if width == 1 {
                    let (digit, outside) = z[c].single_lane_digit();
                    rings[(start - first)/D].write_lane_digits(start % D, core::slice::from_ref(&digit));
                    outside
                } else {
                    let (digits, outside) = z[c].lane_digits(width);
                    let mut pos = start.max(first);
                    let limit = stop.min(end).min(start + D);
                    while pos < limit {
                        let n = (D - pos % D).min(limit - pos);
                        rings[(pos - first)/D].write_lane_digits(pos % D, &digits[pos-start..pos-start+n]);
                        pos += n;
                    }
                    outside
                };
                if start >= first { **count = **count + outside; }
            }
        }
    });
    let end = elements * D;
    let suffix = offsets[..occupied].partition_point(|&v| (v as usize) < end);
    let mut outside = counts.iter().copied().fold(Secret::new(Fq::ZERO), |a,b| a+b);
    for c in suffix..occupied {
        let width = (offsets[c+1]-offsets[c]) as usize;
        if width != 0 { outside = outside + z[c].outside_span(width); }
    }
    (w, outside)
}

#[cfg(feature = "compress")]
pub(in crate::folding) fn encode_signed(offsets: &[u32], z: &[Secret<Fq>], output: &mut [i8], threads: usize) -> Secret<Fq> {
    use crate::support::backend::Reason;
    let export_digit = |digit: &Secret<Fq>| digit.declassify(Reason::Export).centre() as i8;
    const TILE: usize = 64;
    let elements = output.len() / D;
    assert_eq!(elements * D, output.len());
    let mut counts = SecretVec::<Fq>::zeros(elements.div_ceil(TILE));
    let mut tasks: Vec<_> = output.chunks_mut(TILE * D).zip(counts.iter_mut()).collect();
    let occupied = offsets.partition_point(|v| v < offsets.last().expect("a layout has a constant column"));
    chunks(threads, &mut tasks, |first_tile, tasks| {
        for (tile, (rings, count)) in tasks.iter_mut().enumerate() {
            let first = (first_tile + tile) * TILE * D;
            let end = first + rings.len();
            let column = offsets.partition_point(|&v| v as usize <= first).saturating_sub(1);
            for c in column..occupied {
                let start = offsets[c] as usize;
                let stop = offsets[c + 1] as usize;
                if start >= end {
                    break;
                }
                let width = stop - start;
                if width == 0 {
                    continue;
                }
                let outside = if width == 1 {
                    let (digit, outside) = z[c].single_lane_digit();
                    rings[start - first] = export_digit(&digit);
                    outside
                } else {
                    let (digits, outside) = z[c].lane_digits(width);
                    let mut pos = start.max(first);
                    let limit = stop.min(end).min(start + D);
                    while pos < limit {
                        let n = (D - pos % D).min(limit - pos);
                        for (out, digit) in rings[pos - first..pos - first + n].iter_mut().zip(&digits[pos - start..pos - start + n]) {
                            *out = export_digit(digit);
                        }
                        pos += n;
                    }
                    outside
                };
                if start >= first {
                    **count = **count + outside;
                }
            }
        }
    });
    let end = elements * D;
    let suffix = offsets[..occupied].partition_point(|&v| (v as usize) < end);
    let mut outside = counts.iter().copied().fold(Secret::new(Fq::ZERO), |a, b| a + b);
    for c in suffix..occupied {
        let width = (offsets[c + 1] - offsets[c]) as usize;
        if width != 0 {
            outside = outside + z[c].outside_span(width);
        }
    }
    outside
}

/// `w₁ = encodeLaneC(z)` on its first `elements` elements, the caller's statement that `z`'s lanes
/// past them are zero (`LaneSetup::live_elements`, from the assignment's length), and the count of
/// the columns that do not fit their spans ([`Secret::lane_digits`]): lane `(k, t)` holds digit `i` of
/// the centred `z_c` when it is digit `i` of column `c`, and 0 when no column owns it. A column's
/// digits are computed once a piece of elements that reads it, the piece keeping the last column's.
/// The count tests each positive-width column against its span's reach, so it is 0 exactly when
/// every column fits, and then `w₁` is Lean's `encodeLaneC z` (`decodeLaneC_encodeLaneC`).
pub(crate) fn encode(layout: &Layout, owners: &Owners, z: &[Secret<Fq>], elements: usize, threads: usize) -> (SecretVec<Rq>, Secret<Fq>) {
    if let Some(offsets) = layout.packed_offsets() {
        return encode_packed(offsets, z, elements, threads);
    }
    let mut w1 = SecretVec::<Rq>::zeros(elements);
    chunks(threads, &mut w1, |first, piece| {
        // The last column read and its digits; no column is `u32::MAX`, since there are at most
        // `2^30`.
        let (mut held, mut digits) = (u32::MAX, [Secret::new(Fq::ZERO); D]);
        for (x, k) in piece.iter_mut().zip(first..) {
            let mut coeffs = [Secret::new(Fq::ZERO); D];
            for lane in owners.of(k) {
                if held != lane.column {
                    let c = lane.column as usize;
                    (held, digits) = (lane.column, z[c].lane_digits(layout.width(c)).0);
                }
                coeffs[lane.t as usize] = digits.get(lane.digit as usize).copied().unwrap_or_default();
            }
            *x = Secret::<Rq>::from_coeffs(coeffs);
        }
    });
    let outside = split(
        threads,
        layout.columns(),
        || Secret::new(Fq::ZERO),
        |sum, cs| {
            for c in cs.filter(|&c| layout.width(c) > 0) {
                *sum = *sum + z[c].outside_span(layout.width(c));
            }
        },
        |a, b| a + b,
    );
    (w1, outside)
}

/// The assignment as `F` reads it (`pubZC` of the honest witness): `1` at the constant column,
/// `z_c` at a public column, `1 ≤ c ≤ 2w`, and at a column of positive width, which an honest
/// witness decodes to `z_c` (`decodeLaneC_encodeLaneC`), and `0` at a column of width 0, whose
/// decoding is the empty sum. Only public facts choose.
pub(crate) fn pub_z(layout: &Layout, state_width: usize, z: &[Secret<Fq>]) -> SecretVec<Fq> {
    (0..z.len())
        .map(|c| match c {
            0 => Secret::new(Fq::ONE),
            _ if c <= 2 * state_width || layout.width(c) > 0 => z[c],
            _ => Secret::new(Fq::ZERO),
        })
        .collect()
}

#[cfg(all(test, feature = "compress"))]
#[path = "../../tests/lane_signed_encoding.rs"]
mod signed_encoding;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "compress")]
    #[test]
    fn packed_index_counts_each_occupied_column_matrix_pair_once() {
        let cell = |col| Cell { row: 0, col, val: Fq::ONE };
        let mut matrices = vec![Vec::new(); 8];
        matrices[0] = vec![cell(2), cell(0)];
        matrices[7] = vec![cell(2), cell(2), cell(3)];
        let columns = Columns::new(&matrices, 4);
        let groups = columns.groups(&matrices).unwrap();
        assert_eq!(groups.masks, [1, 0, 129, 128]);
        assert_eq!(groups.offsets, [0, 1, 1, 3, 4]);
        for (column, &mask) in groups.masks.iter().enumerate() {
            let expected: Vec<Vec<_>> = columns.column(&matrices, column).map(|(_, cells)| cells.collect()).collect();
            let actual: Vec<Vec<_>> = columns.occupied(&matrices, column, mask).map(Iterator::collect).collect();
            assert_eq!(actual, expected);
        }
        matrices.push(vec![cell(1)]);
        assert!(Columns::new(&matrices, 4).groups(&matrices).is_none());
    }

    #[test]
    fn column_weights_match_field_sums_across_tile_boundaries() {
        let size = 513;
        let values = [E { re: -Fq::ONE, im: Fq::ONE }, E { re: Fq::ONE, im: -Fq::ONE }];
        let matrices = [vec![Cell { row: 0, col: 255, val: -Fq::ONE }; 5], vec![
            Cell { row: 1, col: 256, val: Fq::ONE },
            Cell { row: 0, col: 512, val: -Fq::ONE },
            Cell { row: 1, col: 512, val: -Fq::ONE },
        ]];
        let columns = Columns::new(&matrices, size);
        let mut expected = vec![[Fq::ZERO; 2]; size * matrices.len()];
        for (matrix, cells) in matrices.iter().enumerate() {
            for cell in cells {
                let scaled = values[cell.row as usize].scale(cell.val);
                let dst = &mut expected[cell.col as usize * matrices.len() + matrix];
                dst[0] += scaled.re;
                dst[1] += scaled.im;
            }
        }
        for threads in [1, 3] {
            assert_eq!(weights(&matrices, &columns, size, &values, threads), expected);
        }
        assert!(weights(&[], &Columns::new(&[], size), size, &[], 1).is_empty());
    }
}
