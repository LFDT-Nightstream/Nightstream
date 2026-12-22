//! # The CPU reference backend
//!
//! Constant-time in the secret inputs, on every core by default. A thin layer: each kernel calls
//! the pure math the protocol modules own (`folding`'s encoding, tables and claims, `folding::claims::merged::prover`,
//! `commitment::key_elements`), and that math takes `Secret` slices, so neither this file nor those
//! modules can read a raw witness word. (`expose` is visible here, being inside `crate::support::backend`; the `ct_boundary` test forbids
//! it in this file.) This file decides only where data lives (the heap, for one step) and how much
//! of it the machine allows.
//!
//! **Size limits.** `Cpu` carries a memory budget and refuses a job above it with
//! `BackendError::TooLarge` before allocating, instead of running out of memory. The key is never
//! prepared by the CPU job. It reads shared columns, when available, and derives the rest from the seed.
//!
//! **Threads.** The commitment, the sum-check's rounds and the claims split their index ranges
//! over the threads with [`split`], `par::split` with DIT set on each thread. The field's sums do
//! not depend on their order, so the bytes are the same for any number of threads. The sum-check's
//! tables (`M_l z` a row at a time, and its position tables) and the next witness are written in
//! pieces with [`chunks`], each entry by one thread. A position bit halves the position tables,
//! and the drop wipes them, each table on one thread.
//!
//! **The lane cube** (DR-030). The step's kernels are the encoding `encodeLaneC z` into `w₁` when
//! the step opens, its commitment, the sum-check's tables by ring element (`folding::LaneTables`), the
//! claims by element (`folding::secret_claims`) and the next witness; the final check's are the
//! opening, those claims and the norm. `w₁` is stored, on the elements the assignment's columns
//! reach (`LaneInputs::live_elements`), since a lane takes one digit of a column.
//!
//! **The live elements.** A witness is zero from a public element on, and the kernels stop there.
//! The fresh witness `w₁ = encodeLaneC(z)` is zero from the elements the assignment's columns reach
//! on, since the prover pads `z` itself (`LaneInputs::live_elements`). The run's witness `w₀` is
//! zero from [`CpuWitness::live`] on, which counts what was folded into it. Neither bound reads a
//! value.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::OnceCell;
use core::ops::Range;

#[cfg(feature = "compress")]
use pgl_arith::rq::evaluations::{EvaluationProducts, Evaluations};
use pgl_arith::rq::{Toom8Pieces, Toom8Products};
use pgl_arith::{Challenge, D, E, Fq, Products, Rq};
use super::secret::MaskedProducts;
use subtle::Choice;
use zeroize::Zeroize;

use super::{
    Backend, BackendError, ChallengeRows, DecideKernels, LaneDecideInputs, LaneDecideJob, LaneInputs, LaneJob, ResidentWitness, RoundOracle, Scaled, Secret, SecretVec, SeptenaryScaled, StepKernels, TernaryScaled, Upload, Witness,
    with_dit,
};
use crate::folding::{self, LaneTables};
use crate::support::par;
use crate::support::commitment;

/// `commit A w` computed as `A(w + r) − A·r`, for an `r` derived with DR-011's key layout from a
/// fresh secret seed. Every product then has a uniformly random secret operand whatever `w` is:
/// on an Apple M5 Pro the plain commitment times sparse 0/1 witnesses apart from random ones,
/// even under DIT. Blinding shrinks that gap; the dudect test still sees a small one in some runs
/// (`crates/DESIGN.md`, open question 8).
/// The two sums share each key element, so a seeded key is still derived once. The columns are
/// split over `threads`, and each thread takes its columns two at a time, whose key elements and
/// masks are derived in pairs ([`add_columns`]). Each piece of columns a thread takes is summed
/// unreduced (`Products`, Lean's `crt_kara_v1`) and reduced once at its end. A piece is at most
/// `live` columns, which is below the `2^49` a sum can take (`slot_wraps_lt_v1`).
///
/// The sums run over the first `live` columns, and the caller states that `w` is zero from there
/// on by construction. This is not a skip of the witness's zero columns, which would time sparse
/// witnesses apart as the plain commitment did. Whether a column inside the live part is zero
/// depends on the witness, so every one of them is masked and multiplied. Where the live part
/// ends depends only on the assignment's length and on which witnesses were folded, both public.
pub(crate) fn commit_blinded(key: &commitment::CommitKey, threads: usize, live: usize, w: impl Fn(usize) -> Secret<Rq> + Sync) -> SecretVec<Rq> {
    assert!(live as u64 <= 1 << 49, "a commitment's sum takes at most 2^49 columns");
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).expect("the operating system provides randomness");
    let kappa = key.kappa();
    #[cfg(feature = "compress")]
    let prepared = key.prepared();
    // The column index is public. Keep the random mask and masked witness in separate
    // accumulators until their full ring sums are available.
    #[cfg(feature = "compress")]
    let prefix = prepared.as_ref().map_or(0, |p| live.min(p.len() / kappa));
    #[cfg(not(feature = "compress"))]
    let prefix = 0;
    let uncached = live - prefix;
    let mut sums = SecretVec::<Rq>::zeros(2 * kappa);
    if uncached >= 16 {
        let products = split(
            threads,
            uncached,
            || SecretVec::<Toom8Products>::zeros(2 * kappa),
            |p, positions| add_uncached_toom8(key, &seed, &w, prefix + positions.start..prefix + positions.end, p),
            |mut left, right| {
                for (l, r) in left.iter_mut().zip(right.iter()) {
                    l.merge_toom8(r);
                }
                left
            },
        );
        chunks(threads.min(2 * kappa), &mut sums, |first, rows| {
            for (sum, product) in rows.iter_mut().zip(&products[first..]) {
                *sum = *sum + product.toom8_value();
            }
        });
    } else if uncached > 0 {
        let zero = || SecretVec::<Rq>::zeros(2 * kappa);
        sums = split(
            threads,
            uncached,
            zero,
            |sums, positions| {
                let columns = prefix + positions.start..prefix + positions.end;
                sum_columns::<Products>(key, &seed, &w, sums, columns);
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x = *x + *y;
                }
                a
            },
        );
    }
    #[cfg(feature = "compress")]
    if let Some(prepared) = prepared.filter(|_| prefix > 0) {
        let prepared_products = split(
            threads,
            prefix,
            || SecretVec::<EvaluationProducts>::zeros(2 * kappa),
            |p, columns| add_prepared(&seed, &w, &prepared[kappa * columns.start..], kappa, columns, p),
            |mut left, right| {
                for (l, r) in left.iter_mut().zip(right.iter()) {
                    l.merge_evaluations(r);
                }
                left
            },
        );
        chunks(threads.min(2 * kappa), &mut sums, |first, rows| {
            for (sum, product) in rows.iter_mut().zip(&prepared_products[first..]) {
                *sum = *sum + product.evaluation_value();
            }
        });
    }
    seed.zeroize();
    let (masked, mask) = sums.split_at(kappa);
    masked.iter().zip(mask).map(|(m, r)| *m - *r).collect()
}

fn add_uncached_toom8(
    key: &commitment::CommitKey,
    seed: &[u8; 32],
    w: &impl Fn(usize) -> Secret<Rq>,
    mut columns: Range<usize>,
    products: &mut [Secret<Toom8Products>],
) {
    let kappa = products.len() / 2;
    let (masked, mask) = products.split_at_mut(kappa);
    while columns.len() >= 4 {
        let js = core::array::from_fn::<_, 4, _>(|i| columns.start + i);
        add_uncached_toom8_columns(key, seed, w, masked, mask, js);
        columns.start += 4;
    }
    for j in columns.clone().step_by(2) {
        if j + 1 < columns.end {
            add_uncached_toom8_columns(key, seed, w, masked, mask, [j, j + 1]);
        } else {
            add_uncached_toom8_columns(key, seed, w, masked, mask, [j]);
        }
    }
}

fn add_uncached_toom8_columns<const N: usize>(
    key: &commitment::CommitKey,
    seed: &[u8; 32],
    w: &impl Fn(usize) -> Secret<Rq>,
    masked: &mut [Secret<Toom8Products>],
    mask: &mut [Secret<Toom8Products>],
    js: [usize; N],
) {
    let mut random = [Rq::ZERO; N];
    commitment::key_elements(seed, 0, js.map(|j| j as u64), &mut random);
    let mut ws = Secret::<[Toom8Pieces; N]>::zero_toom8_array();
    let mut rs = Secret::<[Toom8Pieces; N]>::zero_toom8_array();
    for i in 0..N {
        ws.write_toom8(i, &(w(js[i]) + random[i]));
        rs.write_toom8(i, &Secret::new(random[i]));
    }
    let mut elements = [Rq::ZERO; N];
    let mut a = [Toom8Pieces::ZERO; N];
    for (row, (m, r)) in masked.iter_mut().zip(mask.iter_mut()).enumerate() {
        key.elements(row, js, &mut elements);
        for (element, dst) in elements.iter().zip(&mut a) {
            dst.prepare(element);
        }
        m.add_toom8_contiguous(r, &a, &ws, &rs);
    }
}

#[cfg(feature = "compress")]
/// `prepared` starts at the first requested public column. Mask derivation still uses
/// the absolute indices in `columns`, for both retained and temporary key stripes.
fn add_prepared(
    seed: &[u8; 32],
    witness: &impl Fn(usize) -> Secret<Rq>,
    mut prepared: &[pgl_arith::rq::evaluations::Evaluations],
    kappa: usize,
    mut columns: Range<usize>,
    products: &mut [Secret<pgl_arith::rq::evaluations::EvaluationProducts>],
) {
    let (masked, mask) = products.split_at_mut(kappa);
    while columns.len() >= 8 {
        let js = core::array::from_fn::<_, 8, _>(|i| columns.start + i);
        add_prepared_columns(seed, witness, prepared, masked, mask, js);
        columns.start += 8;
        prepared = &prepared[8 * kappa..];
    }
    for j in columns.clone().step_by(2) {
        if j + 1 < columns.end {
            add_prepared_columns(seed, witness, prepared, masked, mask, [j, j + 1]);
            prepared = &prepared[2 * kappa..];
        } else {
            add_prepared_columns(seed, witness, prepared, masked, mask, [j]);
        }
    }
}

#[cfg(feature = "compress")]
fn add_prepared_columns<const N: usize>(
    seed: &[u8; 32],
    witness: &impl Fn(usize) -> Secret<Rq>,
    prepared: &[pgl_arith::rq::evaluations::Evaluations],
    masked: &mut [Secret<pgl_arith::rq::evaluations::EvaluationProducts>],
    mask: &mut [Secret<pgl_arith::rq::evaluations::EvaluationProducts>],
    js: [usize; N],
) {
    let kappa = masked.len();
    let public: [&[_]; N] = core::array::from_fn(|i| &prepared[i * kappa..][..kappa]);
    let (ws, rs) = masked_evaluations(seed, witness, js);
    for (row, (m, r)) in masked.iter_mut().zip(mask).enumerate() {
        let a = public.map(|column| &column[row]);
        m.add_evaluations(r, a, &ws, &rs);
    }
}

#[cfg(feature = "compress")]
pub(super) type MaskedColumns<const N: usize> = ([Secret<Evaluations>; N], [Secret<Evaluations>; N]);

#[cfg(feature = "compress")]
fn masked_evaluations<const N: usize>(
    seed: &[u8; 32], witness: &impl Fn(usize) -> Secret<Rq>, js: [usize; N],
) -> MaskedColumns<N> {
    let mut random = [Rq::ZERO; N];
    commitment::key_elements(seed, 0, js.map(|j| j as u64), &mut random);
    let (mut ws, mut rs) = ([Secret::new(Evaluations::ZERO); N], [Secret::new(Evaluations::ZERO); N]);
    for i in 0..N {
        (witness(js[i]) + random[i]).evaluations(&mut ws[i]);
        Secret::new(random[i]).evaluations(&mut rs[i]);
    }
    (ws, rs)
}

#[cfg(feature = "compress")]
/// A full stripe of uncached key elements is contiguous within each public row. Keep the
/// independently masked witness evaluations on the stack while streaming those rows.
fn add_uncached_stripe<const N: usize, const B: usize>(
    key: &commitment::CommitKey, seeds: &[[u8; 32]], witnesses: &[&Witness; B], start: usize,
    sums: &mut [Secret<EvaluationProducts>],
) {
    let columns = core::array::from_fn::<_, N, _>(|i| start + i);
    let operands: [_; B] = core::array::from_fn(|w| masked_evaluations(&seeds[w], &|j| witnesses[w][j], columns));
    let kappa = key.kappa();
    with_uncached_rows(key, columns, |row, public| {
        let mut groups = sums.chunks_exact_mut(2 * kappa);
        let rows = core::array::from_fn(|_| {
            let (masked, mask) = groups.next().expect("one group per witness").split_at_mut(kappa);
            (&mut masked[row], &mut mask[row])
        });
        Secret::add_batch(rows, public, &operands);
    });
}

#[cfg(feature = "compress")]
pub(crate) const MAX_COMMIT_BATCH: usize = 8;

#[cfg(feature = "compress")]
fn add_uncached_mixed<const N: usize>(
    key: &commitment::CommitKey, seeds: &[[u8; 32]], witnesses: &[&Witness], start: usize,
    sums: &mut [Secret<EvaluationProducts>],
) {
    let columns = core::array::from_fn::<_, N, _>(|i| start + i);
    let mut operands = [([Secret::new(Evaluations::ZERO); N], [Secret::new(Evaluations::ZERO); N]); MAX_COMMIT_BATCH];
    let mut active = [0; MAX_COMMIT_BATCH];
    let mut count = 0;
    for (i, w) in witnesses.iter().enumerate() {
        if start + N <= w.len() {
            active[count] = i;
            operands[count] = masked_evaluations(&seeds[i], &|j| w[j], columns);
            count += 1;
        }
    }
    let kappa = key.kappa();
    with_uncached_rows(key, columns, |row, public| {
        for (&i, (words, masks)) in active[..count].iter().zip(&operands[..count]) {
            let (left, right) = sums[2 * i * kappa..2 * (i + 1) * kappa].split_at_mut(kappa);
            left[row].add_evaluations(&mut right[row], public, words, masks);
        }
    });
}

#[cfg(feature = "compress")]
fn with_uncached_rows<const N: usize>(
    key: &commitment::CommitKey, columns: [usize; N], mut work: impl FnMut(usize, [&Evaluations; N]),
) {
    let mut elements = [Rq::ZERO; N];
    let mut evaluations = [Evaluations::ZERO; N];
    for row in 0..key.kappa() {
        key.elements(row, columns, &mut elements);
        for (element, dst) in elements.iter().zip(&mut evaluations) {
            element.evaluations(dst);
        }
        work(row, evaluations.each_ref());
    }
}

fn sum_columns<P: MaskedProducts>(
    key: &commitment::CommitKey,
    seed: &[u8; 32],
    w: &impl Fn(usize) -> Secret<Rq>,
    sums: &mut [Secret<Rq>],
    mut columns: Range<usize>,
) {
    let kappa = key.kappa();
    let mut products = SecretVec::<P>::zeros(2 * kappa);
    let (masked, mask) = products.split_at_mut(kappa);
    while columns.len() >= 8 {
        let js = core::array::from_fn::<_, 8, _>(|i| columns.start + i);
        add_columns::<P, 8>(key, seed, w, masked, mask, js);
        columns.start += 8;
    }
    while columns.len() >= 4 {
        let js = core::array::from_fn::<_, 4, _>(|i| columns.start + i);
        add_columns::<P, 4>(key, seed, w, masked, mask, js);
        columns.start += 4;
    }
    for j in columns.clone().step_by(2) {
        if j + 1 < columns.end {
            add_columns::<P, 2>(key, seed, w, masked, mask, [j, j + 1]);
        } else {
            add_columns::<P, 1>(key, seed, w, masked, mask, [j]);
        }
    }
    for (s, p) in sums.iter_mut().zip(products.iter()) {
        *s = *s + P::reduced(p);
    }
}

/// Columns `js` into `commit_blinded`'s sums, `A·(w + r)` into `masked` and `A·r` into `mask`.
/// Their masks `r_j`, and each row's key elements, are derived together, so a pair takes one pass
/// of the ARMv8 SHA3 instructions (`commitment::key_elements`). Each operand is split into its pieces
/// once, a key element for both its products. The elements and their pieces are
/// written in place, into buffers that every row reuses.
fn add_columns<P: MaskedProducts, const N: usize>(
    key: &commitment::CommitKey,
    seed: &[u8; 32],
    w: &impl Fn(usize) -> Secret<Rq>,
    masked: &mut [Secret<P>],
    mask: &mut [Secret<P>],
    js: [usize; N],
) {
    let mut masks = [Rq::ZERO; N];
    commitment::key_elements(seed, 0, js.map(|j| j as u64), &mut masks);
    let (mut ws, mut rs) = ([Secret::new(P::ZERO_PIECES); N], [Secret::new(P::ZERO_PIECES); N]);
    for (((&j, r), wj), rj) in js.iter().zip(&masks).zip(&mut ws).zip(&mut rs) {
        P::prepare_secret(&(w(j) + *r), wj);
        P::prepare_secret(&Secret::new(*r), rj);
    }
    let (mut elements, mut a) = ([Rq::ZERO; N], P::ZERO_PIECES);
    for (row, (m, r)) in masked.iter_mut().zip(mask.iter_mut()).enumerate() {
        key.elements(row, js, &mut elements);
        for ((element, wj), rj) in elements.iter().zip(&ws).zip(&rs) {
            P::prepare(element, &mut a);
            P::accumulate(m, &a, wj);
            P::accumulate(r, &a, rj);
        }
    }
}

/// [`par::split`] with DIT set around each piece of work, since the bit is per thread and the
/// kernels read secrets.
pub(crate) fn split<R: Send>(
    threads: usize,
    n: usize,
    zero: impl Fn() -> R + Sync,
    work: impl Fn(&mut R, Range<usize>) + Sync,
    add: impl Fn(R, R) -> R,
) -> R {
    par::split(threads, n, zero, |r, range| with_dit(|| work(r, range)), add)
}

/// [`par::chunks`] with DIT set around each piece of work.
pub(crate) fn chunks<T: Send>(threads: usize, out: &mut [T], work: impl Fn(usize, &mut [T]) + Sync) {
    par::chunks(threads, out, |first, piece| with_dit(|| work(first, piece)));
}

/// The CPU reference backend, with a memory budget in bytes and a number of threads.
#[derive(Clone, Copy, Debug)]
pub struct Cpu {
    memory_limit: u64,
    /// 0 means every core `std::thread::available_parallelism` reports.
    threads: usize,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    metal_probe: bool,
}

impl Cpu {
    /// The default budget: 8 GiB, and never more than the address space (wasm32: 4 GiB).
    pub const DEFAULT_MEMORY_LIMIT: u64 = 8 << 30;

    pub const fn new() -> Cpu {
        Cpu::with_memory_limit(Cpu::DEFAULT_MEMORY_LIMIT)
    }

    pub const fn with_memory_limit(bytes: u64) -> Cpu {
        let addressable = usize::MAX as u64;
        Cpu {
            memory_limit: if bytes < addressable { bytes } else { addressable },
            threads: 0,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            metal_probe: true,
        }
    }

    /// The same budget on `threads` threads; 1 runs every kernel on the calling thread.
    pub const fn with_threads(self, threads: usize) -> Cpu {
        Cpu { threads, ..self }
    }

    #[cfg(feature = "compress")]
    pub(crate) fn for_compression(self, require_metal: bool) -> Self {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        return Self { metal_probe: self.metal_probe && !require_metal, ..self };
        #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = require_metal;
            self
        }
    }

    #[cfg(feature = "compress")]
    pub(crate) fn fresh_workers(&self) -> [usize; 2] {
        let cores = self.threads();
        if cores < 2 {
            return [1, 1];
        }
        let rounds = (cores - cores.div_ceil(3)).min(20);
        let mut claims = (cores.saturating_mul(2) / 5).clamp(1, 12);
        if self.threads != 0 { claims = claims.min(cores - rounds); }
        [rounds, claims]
    }

    #[cfg(feature = "compress")]
    pub(crate) fn limited_threads(self, maximum: usize) -> Cpu {
        self.with_threads(self.threads().min(maximum))
    }

    #[cfg(feature = "compress")]
    pub(crate) fn fresh_claim_values<'s>(
        &self,
        setup: &'s crate::folding::LaneSetup,
        witness: &Witness,
        signed: &[i8],
        point: &[E],
        budget: usize,
        workers: usize,
    ) -> (SecretVec<Rq>, Option<folding::SparseColumnWeights<'s>>) {
        let threads = self.threads().min(workers);
        let start = std::time::Instant::now();
        let mut columns = folding::SparseColumnWeights::new(setup, point, budget, threads);
        let count = 1 << setup.verifier_key().shape().ellz();
        let prepared = start.elapsed();
        let digits = signed.as_chunks::<D>().0;
        macro_rules! claims_with {
            ($scale:ty) => {
                folding::secret_claims::<1, $scale>(
                    setup.private_matrices(),
                    setup.columns(),
                    setup.owners(),
                    count,
                    &[Rq::ONE],
                    |j| [digits.get(j).map_or_else(|| witness[j], Secret::<Rq>::from_signed)],
                    witness.len().max(digits.len()),
                    setup.used_rows(),
                    point,
                    threads,
                    columns.as_ref(),
                )
            };
        }
        let claims = match DigitScale::of(setup.layout()) {
            DigitScale::Ternary => claims_with!(TernaryScaled),
            DigitScale::Septenary => claims_with!(SeptenaryScaled),
            DigitScale::Field => claims_with!(Scaled),
        };
        if std::env::var_os("PGL_RETAIN_DICTIONARY").is_some()
            && let Some(table) = &mut columns
        {
            table.compact_for_g(setup, budget);
        }
        if std::env::var_os("PGL_ROUND_TIMINGS").is_some() {
            std::eprintln!(
                "FRESH_NAMED workers={threads} weights_us={} claims_us={}",
                prepared.as_micros(),
                (start.elapsed() - prepared).as_micros()
            );
        }
        (claims, columns)
    }

    pub(crate) fn threads(&self) -> usize {
        match self.threads {
            0 => par::threads(),
            n => n,
        }
    }

    fn fits(&self, what: &'static str, bytes: u64) -> Result<(), BackendError> {
        if bytes > self.memory_limit {
            return Err(BackendError::TooLarge { what, bytes, limit: self.memory_limit });
        }
        Ok(())
    }
}

#[cfg(feature = "compress")]
impl Cpu {
    /// Evaluate independent blinded commitments while a stripe of their common key is in cache.
    /// Each witness receives fresh randomness. Its public live prefix determines all work.
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn commit_digit_batch(
        &self,
        key: &commitment::CommitKey,
        digits: &[&[i8]],
        fixed: Option<&[&crate::folding::FixedTileSum]>,
    ) -> Vec<SecretVec<Rq>> {
        let mut seeds = zeroize::Zeroizing::new(alloc::vec![[0u8;32];digits.len()]);
        for seed in seeds.iter_mut() {
            getrandom::fill(seed).expect("operating system randomness");
        }
        if let Some(result) = super::metal_probe::digits(key, &seeds, digits, fixed) {
            return result;
        }
        let full: Vec<_> = digits.iter().map(|slice| crate::folding::LaneFresh::expand_digits(slice)).collect();
        self.commit_batch(key, &full.iter().collect::<Vec<_>>())
    }

    pub(crate) fn commit_batch(&self, key: &commitment::CommitKey, witnesses: &[&Witness]) -> Vec<SecretVec<Rq>> {
        const STRIPE: usize = 8;
        let kappa = key.kappa();
        let live = witnesses.iter().map(|w| w.len()).max().unwrap_or(0);
        let rows = 2 * kappa * witnesses.len();
        let quartet: Option<&[&Witness; 4]> = witnesses.try_into().ok();
        let shortest = witnesses.iter().map(|w| w.len()).min().unwrap_or(0);
        let threads = self.threads();
        let workers = threads.min(live.div_ceil(STRIPE)) as u64;
        let accumulator_bytes = (rows * size_of::<EvaluationProducts>()) as u64;
        let total = accumulator_bytes.saturating_mul(workers + 2);
        let prepared = key.prepared().filter(|p| {
            let scratch = if p.len() / kappa < live {
                let operand_rows = if quartet.is_some() && shortest == live {
                    9
                } else if witnesses.len() <= MAX_COMMIT_BATCH {
                    2 * MAX_COMMIT_BATCH + 1
                } else {
                    0
                };
                STRIPE * ((kappa + operand_rows) * size_of::<Evaluations>() + size_of::<Rq>())
            } else { 0 };
            live as u64 <= 1 << 49 && total.saturating_add(workers.saturating_mul(scratch as u64)) <= self.memory_limit
        });
        let Some(prepared) = prepared else {
            return witnesses.iter().map(|w| commit_blinded(key, threads, w.len(), |j| w[j])).collect();
        };
        let mut seeds = alloc::vec![[0u8; 32]; witnesses.len()];
        for seed in &mut seeds {
            getrandom::fill(seed).expect("the operating system provides randomness");
        }
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if self.metal_probe && std::env::var_os("PGL_GPU_PROBE").is_some()
            && (quartet.is_some() || witnesses.len() == 5 && std::env::var_os("PGL_FIVE_GPU").is_some())
            && let Some(result) = super::metal_probe::commit(key, &seeds, witnesses)
        {
            seeds.zeroize();
            return result;
        }
        let products = split(threads, live.div_ceil(STRIPE), || SecretVec::<EvaluationProducts>::zeros(rows),
            |sums, range| {
                let mut temporary = Vec::new();
                for stripe in range {
                    let start = stripe * STRIPE;
                    let end = (start + STRIPE).min(live);
                    if let Some(ws) = quartet.filter(|_| start >= prepared.len() / kappa && end - start == STRIPE && end <= shortest) {
                        add_uncached_stripe::<STRIPE, 4>(key, &seeds, ws, start, sums);
                        continue;
                    }
                    if start >= prepared.len() / kappa && end - start == STRIPE && witnesses.len() <= MAX_COMMIT_BATCH
                        && witnesses.iter().all(|w| w.len() <= start || w.len() >= end)
                    {
                        add_uncached_mixed::<STRIPE>(key, &seeds, witnesses, start, sums);
                        continue;
                    }
                    // A partial stripe may contain shorter witnesses.
                    let columns = if let Some(cached) = prepared.get(start * kappa..end * kappa) {
                        cached
                    } else {
                        temporary.resize((end - start) * kappa, Evaluations::ZERO);
                        for (j, column) in (start..end).zip(temporary.chunks_mut(kappa)) {
                            for (row, entry) in column.iter_mut().enumerate() {
                                let mut element = [Rq::ZERO];
                                key.elements(row, [j], &mut element);
                                element[0].evaluations(entry);
                            }
                        }
                        &temporary
                    };
                    for ((sum, &w), seed) in sums.chunks_mut(2 * kappa).zip(witnesses).zip(&seeds) {
                        let end = (start + STRIPE).min(w.len());
                        if start < end {
                            add_prepared(seed, &|j| w[j], columns, kappa, start..end, sum);
                        }
                    }
                }
            },
            |mut a, b| {
                for (left, right) in a.iter_mut().zip(b.iter()) { left.merge_evaluations(right); }
                a
            });
        seeds.zeroize();
        let mut commitments = SecretVec::<Rq>::zeros(kappa * witnesses.len());
        chunks(threads, &mut commitments, |first, part| {
            for (value, i) in part.iter_mut().zip(first..) {
                let masked = (i / kappa) * 2 * kappa + i % kappa;
                *value = products[masked].evaluation_value() - products[masked + kappa].evaluation_value();
            }
        });
        commitments.chunks(kappa).map(|row| row.iter().copied().collect()).collect()
    }
}

impl Default for Cpu {
    fn default() -> Cpu {
        Cpu::new()
    }
}

const RQ: u64 = (8 * D) as u64;
const EB: u64 = 16;

/// The peak heap of one step, in bytes, every buffer counted as if none reused
/// another's memory: w₀ (resident) and w₁ on the elements the assignment's columns reach; the
/// assignment as `F` reads it; the rows `M_l z`, 64 an element in F_q; the twisted reads, `2s`
/// values of E a column, and the rows' reads, 2 a row; the coefficient rounds' `eq(·, α_hi)` and
/// `eq(r_hi, ·)`; the position rounds' tables, 3 secret ones and 3 public ones of an entry a
/// position that `w₀`, `w₁` or a row reaches, at most `m`, and the `s` of `M_l z` on the rows'
/// elements; and the claims' `eq(·, ρ_hi)` on `w₁`'s elements, `eq(·, ρ)` on the rows and column
/// weights.
fn lane_step_bytes(inputs: &LaneInputs<'_>) -> u64 {
    let shape = inputs.shape();
    let (m, s, cols) = (shape.m() as u64, shape.s() as u64, 1u64 << shape.ellz());
    let (live, used) = (inputs.live_elements() as u64, inputs.used_rows() as u64);
    let elements = used.div_ceil(D as u64);
    let w1 = live * RQ;
    let rows = s * elements * RQ;
    let reads = 2 * s * cols * EB + 2 * elements * D as u64 * EB;
    let tables = (1 + 3 + 3) * m * EB + (1 + s) * elements * EB;
    let claims = (live + used) * EB + 2 * s * cols * 8;
    (m * RQ).saturating_add(w1).saturating_add(cols * 8).saturating_add(rows).saturating_add(reads).saturating_add(tables).saturating_add(claims)
}

/// A missing buffer represents the all-zero witness. Reading it in place or folding it materializes the buffer.
pub(crate) struct CpuWitness {
    w: OnceCell<Witness>,
    m: usize,
    /// Every entry from here on is zero, by how the witness was made. It is 0 for the zero
    /// witness, then the longest assignment folded into it, and the whole length for an uploaded
    /// witness, whose entries nothing is known about. It is public, since no entry is read for it.
    live: usize,
}

impl CpuWitness {
    fn entries(&self) -> &[Secret<Rq>] {
        self.w.get().map_or(&[], |w| &w[..])
    }
}

#[cfg(feature = "compress")]
impl Drop for CpuWitness {
    fn drop(&mut self) {
        if let Some(w) = self.w.get_mut() {
            w.wipe_parallel();
        }
    }
}

impl ResidentWitness for CpuWitness {
    fn len(&self) -> usize {
        self.m
    }
    fn download(&self) -> Result<Witness, BackendError> {
        Ok(self.w.get().cloned().unwrap_or_else(|| SecretVec::zeros(self.m)))
    }
    fn read(&self, f: &mut dyn FnMut(&[Secret<Rq>])) -> Result<(), BackendError> {
        f(self.w.get_or_init(|| SecretVec::zeros(self.m)));
        Ok(())
    }
    fn into_host(mut self: Box<Self>) -> Result<Witness, BackendError> {
        Ok(self.w.take().unwrap_or_else(|| SecretVec::zeros(self.m)))
    }
}

impl Backend for Cpu {
    #[cfg(feature = "compress")]
    fn reference_cpu(&self) -> Option<&Cpu> {
        Some(self)
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn zero_witness(&self, m: usize) -> Result<Box<dyn ResidentWitness>, BackendError> {
        self.fits("zero witness", (m as u64).saturating_mul(RQ))?;
        Ok(Box::new(CpuWitness { w: OnceCell::new(), m, live: 0 }))
    }

    fn upload_witness(&self, w: Upload) -> Result<Box<dyn ResidentWitness>, BackendError> {
        let w = w.into_witness();
        Ok(Box::new(CpuWitness { live: w.len(), m: w.len(), w: OnceCell::from(w) }))
    }

    fn open_lane_step<'a>(&'a self, mut job: LaneJob<'a>) -> Result<Box<dyn StepKernels<'a> + 'a>, BackendError> {
        self.fits("lane step", lane_step_bytes(&job.inputs()))?;
        let prepared_rows = job.prepared_rows.take();
        let encoded = job.encoding;
        let projected = job.projected;
        let signed = job.signed.as_chunks::<D>().0;
        let (inputs, w0) = job.into_parts::<CpuWitness>()?;
        let threads = self.threads();
        let (w1, outside) = if let Some((w, count)) = encoded {
            (Cow::Borrowed(w), count)
        } else {
            let (w, count) = with_dit(|| folding::encode(inputs.layout(), inputs.owners(), inputs.assignment(), inputs.live_elements(), threads));
            (Cow::Owned(w), count)
        };
        let zbar = OnceCell::new();
        Ok(Box::new(CpuLane { inputs, w0, w1, signed, prepared_rows, outside, zbar, projected, threads }))
    }

    fn open_lane_decide<'a>(&'a self, job: LaneDecideJob<'a>) -> Result<Box<dyn DecideKernels + 'a>, BackendError> {
        let (inputs, w) = job.into_parts::<CpuWitness>()?;
        Ok(Box::new(CpuLaneDecide { inputs, w, threads: self.threads() }))
    }
}

/// How a fresh witness's digit elements are scaled into their claims.
enum DigitScale {
    Ternary,
    Septenary,
    Field,
}

impl DigitScale {
    fn of(layout: &crate::folding::Layout) -> DigitScale {
        match layout.radix() {
            7 if layout.m() <= SeptenaryScaled::FITS => DigitScale::Septenary,
            7 => DigitScale::Field,
            _ => DigitScale::Ternary,
        }
    }
}

/// One step on the lane cube's data (DR-030): its inputs, the run's witness `w₀`, the fresh
/// witness `w₁ = encodeLaneC(z)` on the elements the assignment's columns reach, made when the
/// step opens (a lane takes a digit of a column, so an element of `w₁` is not a function of one
/// value of `z`), the count of columns that do not fit their spans, and the assignment as `F`
/// reads it.
struct CpuLane<'a> {
    prepared_rows: Option<Vec<folding::MatrixRows>>,
    signed: &'a [[i8; D]],
    projected: bool,
    inputs: LaneInputs<'a>,
    w0: &'a mut CpuWitness,
    w1: Cow<'a, Witness>,
    outside: Secret<Fq>,
    zbar: OnceCell<SecretVec<Fq>>,
    threads: usize,
}

impl CpuLane<'_> {
    fn read_claims(&self, point: &[E], columns: Option<&folding::SparseColumnWeights<'_>>) -> SecretVec<Rq> {
        let i = self.inputs;
        let (w1, w0) = (&self.w1, self.w0.entries());
        let zero = Secret::new(Rq::ZERO);
        let cols = 1 << i.shape().ellz();
        if self.w0.live == 0 && *i.slack() == Rq::ZERO {
            macro_rules! claims_with {
                ($scale:ty) => {
                    folding::secret_claims::<1, $scale>(i.private_matrices(), i.columns(), i.owners(), cols, &[Rq::ONE], |j| [w1[j]], w1.len(), i.used_rows(), point, self.threads, columns)
                };
            }
            let claims = match DigitScale::of(i.layout()) {
                DigitScale::Ternary => claims_with!(TernaryScaled),
                DigitScale::Septenary => claims_with!(SeptenaryScaled),
                DigitScale::Field => claims_with!(Scaled),
            };
            let len = 2 * claims.len();
            claims.padded(len)
        } else {
            let live = w1.len().max(self.w0.live);
            folding::secret_claims::<2, Scaled>(i.private_matrices(), i.columns(), i.owners(), cols, &[Rq::ONE, *i.slack()], |j| [w1.get(j).copied().unwrap_or(zero), w0.get(j).copied().unwrap_or(zero)], live, i.used_rows(), point, self.threads, columns)
        }
    }
}

impl<'a> StepKernels<'a> for CpuLane<'a> {
    fn commit(&mut self) -> SecretVec<Rq> {
        let w1 = &self.w1;
        commit_blinded(self.inputs.key(), self.threads, w1.len(), |j| w1[j])
    }

    fn sumcheck(&mut self, alpha: &[E], beta_lo: &[E], gamma: E) -> Box<dyn RoundOracle + '_> {
        let i = self.inputs;
        let inputs = folding::LaneTableInputs {
            prepared_rows: self.prepared_rows.take(),
            terms: i.terms(),
            private: i.private_matrices(),
            public: i.public_cells(),
            rows: i.rows(),
            columns: i.columns(),
            layout: i.layout(),
            owners: i.owners(),
            point: i.point(),
            slack: i.slack(),
            weights: i.weights(),
            claims: i.claims(),
            zbar: if self.projected { i.assignment() } else { self.zbar.get_or_init(|| folding::pub_z(i.layout(), i.shape().state_width(), i.assignment())) },
            w1: &self.w1,signed:self.signed,
            w0: self.w0.entries(),
            w0_live: self.w0.live,
            used_rows: i.used_rows(),
            outside: self.outside,
            b: i.shape().b(),
            m: i.shape().m(),
            threads: self.threads,
        };
        Box::new(LaneRounds(LaneTables::new(inputs, alpha, beta_lo, gamma)))
    }

    /// The fresh input's claims `(1, w₁)`, then the accumulator's `(u₀, w₀)`, at `ρ` in one pass
    /// over the elements (`folding::secret_claims`).
    fn claims(&mut self, point: &[E]) -> SecretVec<Rq> {
        self.read_claims(point, None)
    }

    #[cfg(feature = "compress")]
    fn claims_retaining_column_weights<'s>(
        &mut self,
        point: &[E],
        setup: &'s crate::folding::LaneSetup,
        budget: usize,
    ) -> (SecretVec<Rq>, Option<folding::SparseColumnWeights<'s>>) {
        let start = std::time::Instant::now();
        let columns = folding::SparseColumnWeights::new(setup, point, budget, self.threads);
        let built = start.elapsed();
        let claims = self.read_claims(point, columns.as_ref());
        if std::env::var_os("PGL_FRESH_PROFILE").is_some() {
            std::eprintln!("fresh-claims weights {} us, contraction {} us", built.as_micros(), (start.elapsed() - built).as_micros());
        }
        (claims, columns)
    }

    fn next_witness(self: Box<Self>, c: &Challenge) -> Result<(), BackendError> {
        let CpuLane { w0, w1, threads, .. } = *self;
        let c = ChallengeRows::new(c);
        w0.w.get_or_init(|| SecretVec::zeros(w0.m));
        let storage = w0.w.get_mut().expect("the first fold materializes the accumulator");
        chunks(threads, &mut storage[..w1.len()], |first, piece| {
            for (a, j) in piece.iter_mut().zip(first..) {
                *a = *a + w1[j].mul_challenge(&c);
            }
        });
        w0.live = w0.live.max(w1.len());
        Ok(())
    }

    fn fresh_witness(self: Box<Self>) -> SecretVec<Rq> {
        self.w1.into_owned()
    }

    #[cfg(feature = "compress")]
    fn fresh_encoding(self: Box<Self>) -> (SecretVec<Rq>, Option<Secret<Fq>>) {
        (self.w1.into_owned(), Some(self.outside))
    }
}

/// The lane cube's sum-check tables between rounds.
struct LaneRounds<'a>(LaneTables<'a>);

impl RoundOracle for LaneRounds<'_> {
    fn evals(&mut self, degree: usize) -> SecretVec<E> {
        self.0.evals(degree)
    }
    fn bind(&mut self, r: E) {
        self.0.bind(r);
    }
}

struct CpuLaneDecide<'a> {
    inputs: LaneDecideInputs<'a>,
    w: &'a CpuWitness,
    threads: usize,
}

impl DecideKernels for CpuLaneDecide<'_> {
    fn opening(&mut self) -> SecretVec<Rq> {
        let entries = self.w.entries();
        commit_blinded(self.inputs.key(), self.threads, self.w.live, |j| entries[j])
    }
    fn claims(&mut self) -> SecretVec<Rq> {
        let i = self.inputs;
        let cols = 1 << i.shape().ellz();
        let entries = self.w.entries();
        folding::secret_claims::<1, Scaled>(i.private_matrices(), i.columns(), i.owners(), cols, &[*i.slack()], |j| [entries[j]], self.w.live, i.used_rows(), i.point(), self.threads, None)
    }
    fn norm_within(&mut self, bound: u64) -> Secret<Choice> {
        self.w.entries().iter().fold(Secret::new(Choice::from(1)), |acc, wj| acc & wj.inf_norm_le(bound))
    }
}
