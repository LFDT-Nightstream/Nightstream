//! # Setup: DR-011's key, the pp digest, and the application's parameters (`Foundations/Ring/Rq/Setup.lean`,
//! `Foundations/Ring/Rq/Ajtai.lean`)
//!
//! This module is the one place DR-011's layout lives. `key_elements`' input layout is adapted from
//! SuperNeo (`NOTICE`).
//!
//! Everything here is public data and builds without `prover`: a light client checks a published
//! digest against a seed, an application and its layout ([`PpDigest::derive_lane`]), and the IVC
//! verifier's key
//! holds a seeded `LaneSetup`, whose key opens the final proof's witness. By default a seeded
//! key is derived element by element as it is read (at v1's size, `2^19`
//! elements and κ = 17, it would be 4.25 GiB, computed: `17 · 2^19 · 512` bytes).

#[cfg(all(feature = "prover", feature = "compress"))]
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

#[cfg(all(feature = "prover", feature = "compress"))]
use pgl_arith::rq::evaluations::Evaluations;
#[cfg(all(feature = "prover", feature = "compress"))]
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard};

use pgl_arith::rq::{Toom8Pieces, Toom8Products};
use pgl_arith::{D, Fq, Pieces, Products, Rq};
use pgl_hash::pattern::tag;
use pgl_hash::shake::shake128;
use pgl_hash::{Hash, Record, Role};

use crate::ccs::{Ccs, CcsSummary};
#[cfg(all(feature = "prover", feature = "compress"))]
use crate::support::par::run_without_stealing;
use crate::folding::Layout;
use crate::support::par;
use crate::ccs::shape::{Profile, ShapeError, StepShape};

pub(crate) const PP_DOMAIN: &str = "ProtogaLattice/v1/pp/poseidon2";

/// The public parameters' digest: 4 field elements, the statement's `pgl/pp`. Lean types it as
/// untyped bytes and never checks the length; 4 canonical elements give the same bytes and cannot
/// be the wrong length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PpDigest([Fq; 4]);

/// The summary of `ccs` with its rows padded to the `64 m` lanes of `m` elements
/// (`FqCCS.padRows`), and the shape of DR-030's step on it under `profile`. A CCS of more rows than
/// lanes is `SetupError::Layout`.
pub(crate) fn lane_shape(ccs: &Ccs, m: usize, profile: &Profile) -> Result<(CcsSummary, StepShape), SetupError> {
    let lanes = m.checked_mul(D).ok_or(SetupError::Layout)?;
    let summary = ccs.summary().clone().pad_rows(lanes).map_err(|_| SetupError::Layout)?;
    let shape = StepShape::new(&summary, profile)?;
    Ok((summary, shape))
}

impl PpDigest {
    pub fn from_words(words: [Fq; 4]) -> PpDigest {
        PpDigest(words)
    }
    pub fn words(&self) -> &[Fq; 4] {
        &self.0
    }

    /// `ppDigest` for a seeded key of DR-030's step on the lane cube of the layout's `m` ring
    /// elements (`pp_laneFprimeIVC`): the seed, κ, `m`, `ccs`'s words at its own sizes, before its
    /// rows are padded to the `64 m` lanes, and the layout's words, as
    /// [`LaneSetup::new`](crate::LaneSetup::new) computes it: what a light client recomputes to
    /// check a published digest.
    pub fn derive_lane(ccs: &Ccs, layout: &Layout, profile: &Profile, seed: &[u8; 32]) -> Result<PpDigest, SetupError> {
        let (_, shape) = lane_shape(ccs, layout.m(), profile)?;
        Ok(pp_digest(&shape, seed, ccs, &layout.words()))
    }
}

/// `seedWords` (8 four-byte LE words), then κ and m: the `pp/setup` absorb.
fn setup_words(shape: &StepShape, seed: &[u8; 32]) -> [Fq; 10] {
    let mut w = [Fq::ZERO; 10];
    for (k, b) in seed.as_chunks::<4>().0.iter().enumerate() {
        w[k] = Fq::reduce(u32::from_le_bytes(*b).into());
    }
    w[8] = Fq::reduce(shape.kappa() as u64);
    w[9] = Fq::reduce(shape.m() as u64);
    w
}

/// **The pp digest's schedule** (`ppPattern`, `ppDigest`): absorb `pp/setup` (10 words), absorb
/// `pp/ccs` (`ccsWords`), absorb `pp/layout` (the layout's words, `spanWords`), squeeze
/// `pp/digest` (4 elements). Under `Record` for the pp tag, under `Hash` for the digest. (Lean
/// absorbs the parts in one call; positions advance per element, so three calls give the same
/// state.) The CCS's words stream in, never held whole.
fn pp_schedule<R: Role>(r: &mut R, setup: &[Fq; 10], ccs: &Ccs, layout: &[u32]) -> [Fq; 4] {
    r.absorb::<Fq>("pp/setup", 10, &[&setup[..]]);
    r.absorb_words("pp/ccs", ccs.word_count(), ccs.words());
    r.absorb_words("pp/layout", layout.len(), layout.iter().map(|&w| Fq::reduce(w.into())));
    let d = r.squeeze::<Fq>("pp/digest", 4);
    [d[0], d[1], d[2], d[3]]
}

/// The pp tag (`setup.json`'s `pp_tag`). Its pattern holds `|ccsWords|` and the layout's word
/// count, so it depends on the CCS and the layout.
pub(crate) fn pp_tag(shape: &StepShape, ccs: &Ccs, layout: &[u32]) -> pgl_hash::Tag {
    let mut rec = Record::new();
    let _ = pp_schedule(&mut rec, &[Fq::ZERO; 10], ccs, layout);
    tag(PP_DOMAIN, &shape.param_words(), rec.pattern())
}

/// `ppDigest`: one sponge pass over `ccsWords` (10684 words for golden) and the layout's words.
pub(crate) fn pp_digest(shape: &StepShape, seed: &[u8; 32], ccs: &Ccs, layout: &[u32]) -> PpDigest {
    let mut h = Hash::new(pp_tag(shape, ccs, layout));
    PpDigest(pp_schedule(&mut h, &setup_words(shape, seed), ccs, layout))
}

/// DR-011's setup id: 41 ASCII bytes.
pub(crate) const SETUP_ID: &str = "ProtogaLattice/v1/ajtai/shake128-reject64";

/// The words a key element may read: 84, four blocks of SHAKE128's 168-byte rate (`keyWords`).
const KEY_WORDS: usize = 84;

/// Where the commitment key comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeySpec {
    /// DR-011: derived from a 32-byte seed, which also enters the pp digest.
    Seed([u8; 32]),
    /// A key given entry by entry (row-major, κ·m), with its pp digest given too, since without
    /// a seed there is no DR-011 digest to compute. This is how `lane_run/` states its runs.
    Explicit { rows: Vec<Rq>, pp: PpDigest },
}

/// The Ajtai key `A ∈ R_q^{κ×m}`. Public. Any κ and m (`rq/ajtai.json` has m = 3, no step).
///
/// The crate exports it, and [`KeySource`], with the backend SPI, so only with `prover`; without
/// it they are internal to the decider key.
#[derive(Clone)]
#[cfg_attr(not(feature = "prover"), allow(unreachable_pub))]
pub struct CommitKey {
    kappa: usize,
    m: usize,
    source: KeySource,
    #[cfg(all(feature = "prover", feature = "compress"))]
    shared: Option<SharedCommitmentKey>,
}

impl PartialEq for CommitKey {
    fn eq(&self, other: &Self) -> bool {
        self.kappa == other.kappa && self.m == other.m && self.source == other.source
    }
}

impl Eq for CommitKey {}

impl core::fmt::Debug for CommitKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut key = f.debug_struct("CommitKey");
        key.field("kappa", &self.kappa).field("m", &self.m);
        match &self.source {
            KeySource::Seed(seed) => key.field("seed", seed),
            KeySource::Explicit(entries) => key.field("entries", &entries.len()),
        };
        key.finish()
    }
}

/// How a key's entries are stored.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(not(feature = "prover"), allow(unreachable_pub))]
pub enum KeySource {
    /// DR-011 seed. A device backend can derive entries from the seed even when the host shares a polynomial.
    Seed([u8; 32]),
    /// Given, row-major: entry `(i, j)` at `i·m + j` (`ofRowMajor`). Vectors only.
    Explicit(Vec<Rq>),
}

/// The row-major canonical coefficients of the DR-011 key committed by Akita.
#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Clone)]
pub struct SharedCommitmentKey {
    pub(crate) seed: [u8; 32],
    pub(crate) blocks: usize,
    pub(crate) words: Arc<OnceLock<Arc<Vec<u64>>>>,
    kappa: usize,
    evaluations: Arc<RwLock<PreparedColumns>>,
}

#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Default)]
pub(crate) struct PreparedColumns {
    values: Box<[Evaluations]>,
    requested_entries: usize,
}

#[cfg(all(feature = "prover", feature = "compress"))]
impl core::ops::Deref for PreparedColumns {
    type Target = [Evaluations];
    fn deref(&self) -> &[Evaluations] {
        &self.values
    }
}

#[cfg(all(feature = "prover", feature = "compress"))]
impl SharedCommitmentKey {
    pub(crate) fn new(seed: [u8; 32], blocks: usize) -> Self {
        Self { seed, blocks, kappa: Profile::V1.kappa as usize, words: Arc::default(), evaluations: Arc::default() }
    }

    #[cfg(test)]
    pub(crate) fn of_words(seed: [u8; 32], blocks: usize, words: Vec<u64>) -> Self {
        let kappa = words.len() / D / blocks;
        Self { kappa, words: Arc::new(OnceLock::from(Arc::new(words))), ..Self::new(seed, blocks) }
    }

    pub(crate) fn words(&self) -> &Arc<Vec<u64>> {
        self.words.get_or_init(|| run_without_stealing(|| Arc::new(key_words(&self.seed, self.blocks))))
    }

    /// Prepare whole columns of the public key, up to `live_columns` and `byte_budget`.
    /// All prover setups sharing this key read the same prefix. Returns its payload bytes.
    /// An unchanged prefix is reused. A zero budget releases its storage.
    pub fn prepare_evaluations(&mut self, live_columns: usize, byte_budget: usize) -> usize {
        let mut cache = self.evaluations.write().expect("public commitment key lock");
        cache.requested_entries = self.requested_entries(live_columns, byte_budget);
        self.populate_evaluations(&mut cache);
        size_of_val(&cache.values[..])
    }

    /// Set the budget for the next operation that reads NTT evaluations. Releasing a larger
    /// existing cache takes effect immediately. Fresh-only proofs never request the evaluations.
    pub fn defer_evaluations(&mut self, live_columns: usize, byte_budget: usize) {
        let mut cache = self.evaluations.write().expect("public commitment key lock");
        cache.requested_entries = self.requested_entries(live_columns, byte_budget);
        if cache.values.len() > cache.requested_entries {
            cache.values = Box::default();
        }
    }

    fn requested_entries(&self, live_columns: usize, byte_budget: usize) -> usize {
        live_columns.min(self.blocks).min(byte_budget / (self.kappa * size_of::<Evaluations>())) * self.kappa
    }

    /// The current NTT-evaluation cache payload size, without preparing it.
    pub fn prepared_evaluation_bytes(&self) -> usize {
        self.evaluations.read().expect("public commitment key lock").values.len() * size_of::<Evaluations>()
    }

    fn prepared(&self) -> RwLockReadGuard<'_, PreparedColumns> {
        let cache = self.evaluations.read().expect("public commitment key lock");
        if cache.values.len() == cache.requested_entries {
            return cache;
        }
        drop(cache);
        let mut cache = self.evaluations.write().expect("public commitment key lock");
        self.populate_evaluations(&mut cache);
        std::sync::RwLockWriteGuard::downgrade(cache)
    }

    fn populate_evaluations(&self, cache: &mut PreparedColumns) {
        if cache.values.len() == cache.requested_entries {
            return;
        }
        cache.values = Box::default();
        let mut values = vec![Evaluations::ZERO; cache.requested_entries].into_boxed_slice();
        par::chunks(par::threads(), &mut values, |start, chunk| {
            for (index, out) in (start..).zip(chunk) {
                self.element(index % self.kappa, index / self.kappa).evaluations(out);
            }
        });
        cache.values = values;
    }

    /// Element of a covered row and column. Coefficient h is word (row · blocks + column) · 64 + h.
    fn element(&self, row: usize, column: usize) -> Rq {
        let start = (row * self.blocks + column) * D;
        let words = self.words();
        Rq::from_coeffs(core::array::from_fn(|h| Fq::reduce(words[start + h])))
    }
}

/// Dimensions of one lane setup and the public polynomial it reads.
#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedKeyCoverage {
    pub kappa: usize,
    pub columns: usize,
    pub live_columns: usize,
    pub cached_columns: usize,
    pub shared_payload_bytes: usize,
    /// Prepared evaluation columns in this setup’s live prefix.
    pub prepared_columns: usize,
    /// Bytes of the one evaluation prefix shared by all attached setups.
    pub prepared_payload_bytes: usize,
}

/// Why a setup failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SetupError {
    Shape(ShapeError),
    KeySize { expected: usize, found: usize },
    /// On the lane cube, the layout does not have one span a column of the CCS, or lays its lanes
    /// on another number of ring elements than the shape's `m`.
    Layout,
}

impl From<ShapeError> for SetupError {
    fn from(e: ShapeError) -> SetupError {
        SetupError::Shape(e)
    }
}

#[cfg_attr(not(feature = "prover"), allow(unreachable_pub, dead_code))]
impl CommitKey {
    pub(crate) fn new(kappa: usize, m: usize, source: KeySource) -> Result<CommitKey, SetupError> {
        if let KeySource::Explicit(rows) = &source
            && rows.len() != kappa * m
        {
            return Err(SetupError::KeySize { expected: kappa * m, found: rows.len() });
        }
        Ok(CommitKey {
            kappa,
            m,
            source,
            #[cfg(all(feature = "prover", feature = "compress"))]
            shared: None,
        })
    }
    pub fn kappa(&self) -> usize {
        self.kappa
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn source(&self) -> &KeySource {
        &self.source
    }
    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn share(&mut self, shared: &SharedCommitmentKey) -> bool {
        if self.source != KeySource::Seed(shared.seed)
            || self.kappa != shared.kappa
        {
            return false;
        }
        self.shared = Some(shared.clone());
        true
    }

    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn coverage(&self, live_columns: usize) -> Option<SharedKeyCoverage> {
        let shared = self.shared.as_ref()?;
        let prepared = shared.evaluations.read().expect("public commitment key lock");
        Some(SharedKeyCoverage {
            kappa: self.kappa,
            columns: self.m,
            live_columns,
            cached_columns: shared.words.get().map_or(0, |_| shared.blocks.min(self.m)),
            shared_payload_bytes: shared.words.get().map_or(0, |words| words.len() * size_of::<u64>()),
            prepared_columns: (prepared.len() / self.kappa).min(live_columns).min(self.m),
            prepared_payload_bytes: size_of_val(&prepared.values[..]),
        })
    }

    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn shares_prepared_columns(&self, other: &Self) -> bool {
        self.kappa == other.kappa && self.shared.as_ref().zip(other.shared.as_ref())
            .is_some_and(|(a, b)| Arc::ptr_eq(&a.evaluations, &b.evaluations))
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn probe_key_words(&self) -> Option<(&Arc<Vec<u64>>, usize)> {
        let shared = self.shared.as_ref()?;
        Some((shared.words(), shared.blocks))
    }
    #[cfg(all(feature = "prover", feature = "compress"))]
    pub(crate) fn prepared(&self) -> Option<RwLockReadGuard<'_, PreparedColumns>> {
        Some(self.shared.as_ref()?.prepared())
    }

    /// Write row `i` at the requested columns. A shared key serves a batch when the row and all columns
    /// are covered. Otherwise the seed derives the complete batch together with [`key_elements`].
    pub fn elements<const N: usize>(&self, i: usize, js: [usize; N], out: &mut [Rq; N]) {
        #[cfg(all(feature = "prover", feature = "compress"))]
        if let Some(shared) = &self.shared
            && i < self.kappa
            && js.iter().all(|&j| j < shared.blocks)
        {
            for (o, j) in out.iter_mut().zip(js) {
                *o = shared.element(i, j);
            }
            return;
        }
        match &self.source {
            KeySource::Seed(seed) => key_elements(seed, i as u32, js.map(|j| j as u64), out),
            KeySource::Explicit(rows) => {
                for (o, j) in out.iter_mut().zip(js) {
                    *o = rows[i * self.m + j];
                }
            }
        }
    }
}

#[cfg(all(feature = "prover", feature = "compress"))]
pub(crate) fn key_words(seed: &[u8; 32], blocks: usize) -> Vec<u64> {
    key_coefficients(seed, blocks, Fq::get)
}

#[cfg(all(feature = "prover", feature = "compress"))]
pub(crate) fn key_coefficients<T: Clone + Send + Sync>(
    seed: &[u8; 32],
    blocks: usize,
    encode: impl Fn(Fq) -> T + Send + Sync,
) -> Vec<T> {
    use rayon::prelude::*;

    const BATCH: usize = 8;
    assert!(blocks.is_multiple_of(BATCH), "key blocks must be a multiple of {BATCH}");
    par::on_large_stacks(|| {
        let mut cells = vec![encode(Fq::ZERO); Profile::V1.kappa as usize * blocks * D];
        cells.par_chunks_mut(BATCH * D).enumerate().for_each(|(chunk, lanes)| {
            let (row, block) = ((BATCH * chunk / blocks) as u32, BATCH * chunk % blocks);
            let mut elements = [Rq::ZERO; BATCH];
            key_elements(seed, row, core::array::from_fn(|k| (block + k) as u64), &mut elements);
            for (cell, &coefficient) in lanes.iter_mut().zip(elements.iter().flat_map(Rq::coeffs)) {
                *cell = encode(coefficient);
            }
        });
        cells
    })
}

/// `keyElement seed i j` ([`key_elements`]) alone, for the tests.
#[cfg(test)]
pub(crate) fn key_element(seed: &[u8; 32], i: u32, j: u64) -> Rq {
    let mut a = [Rq::ZERO];
    key_elements(seed, i, [j], &mut a);
    a[0]
}

/// `keyElement seed i j` for each `j` of `js`, into `out`: SHAKE128 of
/// `SETUP_ID ‖ seed ‖ LE4(i) ‖ LE8(j)` (85 bytes, one block), squeezed as little-endian 8-byte
/// words (`keyStream`), and coefficient `t` is the `t`-th word below q, or 0 when fewer than
/// `t + 1` of the first 84 are (`count_reject`). The 64 words a coefficient needs are one more
/// than three blocks hold, so all four blocks are read every time; a word is q or more with
/// probability `59/2^64`. Rejection branches on the stream: public data for the key, and for the
/// prover's mask a count that says nothing about the kept words. The input's layout is
/// SuperNeo's (`neo-ajtai/src/nightstream_fprime_setup.rs`) with v1's id. The `N` hashes run
/// together, two at a time on the ARMv8 SHA3 instructions (`pgl_hash::shake`).
pub(crate) fn key_elements<const N: usize>(seed: &[u8; 32], i: u32, js: [u64; N], out: &mut [Rq; N]) {
    const ID: usize = SETUP_ID.len();
    let mut prefix = [0u8; ID + 44];
    prefix[..ID].copy_from_slice(SETUP_ID.as_bytes());
    prefix[ID..ID + 32].copy_from_slice(seed);
    prefix[ID + 32..ID + 36].copy_from_slice(&i.to_le_bytes());
    let inputs = js.map(|j| {
        let mut input = prefix;
        input[ID + 36..].copy_from_slice(&j.to_le_bytes());
        input
    });
    let mut words = [[0u64; KEY_WORDS]; N];
    shake128(inputs.each_ref().map(|x| &x[..]), words.each_mut().map(|o| &mut o[..]));
    for (o, w) in out.iter_mut().zip(&words) {
        keep_words(w, o);
    }
}

/// The words below q, until `D` are kept, and zero after, into `out`, whatever it held: the
/// commitment writes each row's elements over the last row's.
pub(crate) fn keep_words(words: &[u64], out: &mut Rq) {
    if let Some(first) = words.first_chunk::<D>()
        && first.iter().copied().max().is_some_and(|largest| largest < pgl_arith::Q)
    {
        for (dst, &w) in out.coeffs_mut().iter_mut().zip(first) {
            *dst = Fq::reduce(w);
        }
        return;
    }
    let kept = out.coeffs_mut();
    *kept = [Fq::ZERO; D];
    let mut n = 0;
    for &w in words {
        if n == D {
            break;
        }
        if let Some(c) = Fq::from_canonical(w) {
            kept[n] = c;
            n += 1;
        }
    }
}

/// `commit A w = A ·ᵥ w` on a public witness: κ rows of `Σ_j A_{i,j} · w_j`, at any κ and m, for
/// the IVC verifier's opening of the final proof's witness. The columns are split over every core
/// when `std` is on. A seeded key is derived as it is read, one entry at a time, never
/// materialized. `w(j)` is the witness's entry `j`, read once. Each piece of columns a thread
/// takes is summed unreduced and reduced once at its end, as `backend::cpu::commit_blinded` does
/// for the prover's secret witnesses (`Products`), within its `2^49` columns.
///
/// A column whose entry is zero adds nothing and is passed over, its key elements never derived.
/// The witness is public here, so the test may read it. It trusts nothing about the witness,
/// since an entry that is not zero is always multiplied, wherever it is.
pub(crate) fn commit(key: &CommitKey, w: impl Fn(usize) -> Rq + Sync) -> Vec<Rq> {
    assert!(key.m() as u64 <= 1 << 49, "a commitment's sum takes at most 2^49 columns");
    const BATCH: usize = 8;
    let kappa = key.kappa();
    if key.m() >= 16 {
        let threads = par::threads();
        let products = par::split(
            threads,
            key.m(),
            || vec![Toom8Products::ZERO; kappa],
            |products, columns| {
                let mut js = [0usize; BATCH];
                let mut wp = [Toom8Pieces::ZERO; BATCH];
                let mut elements = [Rq::ZERO; BATCH];
                let mut a = [Toom8Pieces::ZERO; BATCH];
                let mut count = 0usize;
                for j in columns {
                    let wj = w(j);
                    if wj == Rq::ZERO {
                        continue;
                    }
                    js[count] = j;
                    wp[count].prepare(&wj);
                    count += 1;
                    if count == BATCH {
                        for (i, p) in products.iter_mut().enumerate() {
                            key.elements(i, js, &mut elements);
                            for (element, dst) in elements.iter().zip(&mut a) {
                                dst.prepare(element);
                            }
                            p.add_contiguous(&a, &wp);
                        }
                        count = 0;
                    }
                }
                let mut start = 0usize;
                if count >= 4 {
                    let tail_js = [js[0], js[1], js[2], js[3]];
                    let tail_wp: &[Toom8Pieces; 4] = wp[..4].try_into().expect("four pieces");
                    let mut tail_el = [Rq::ZERO; 4];
                    let mut tail_a = [Toom8Pieces::ZERO; 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        key.elements(i, tail_js, &mut tail_el);
                        for (element, dst) in tail_el.iter().zip(&mut tail_a) {
                            dst.prepare(element);
                        }
                        p.add_contiguous(&tail_a, tail_wp);
                    }
                    start = 4;
                }
                if start < count {
                    let mut element = [Rq::ZERO];
                    let mut piece = Toom8Pieces::ZERO;
                    for c in start..count {
                        for (i, p) in products.iter_mut().enumerate() {
                            key.elements(i, [js[c]], &mut element);
                            piece.prepare(&element[0]);
                            p.add(&piece, &wp[c]);
                        }
                    }
                }
            },
            |mut left, right| {
                for (l, r) in left.iter_mut().zip(&right) {
                    l.merge(r);
                }
                left
            },
        );
        let mut sums = vec![Rq::ZERO; kappa];
        par::chunks(threads.min(kappa), &mut sums, |first, rows| {
            for (sum, product) in rows.iter_mut().zip(&products[first..]) {
                *sum = product.value();
            }
        });
        return sums;
    }
    let work = |sums: &mut Vec<Rq>, columns: Range<usize>| {
        let mut products = vec![Products::ZERO; kappa];
        let mut a = Pieces::ZERO;
        let mut batch_js = [0usize; BATCH];
        let mut batch_wps = [Pieces::ZERO; BATCH];
        let mut count = 0usize;
        let mut flush = |products: &mut [Products], js: &[usize], wps: &[Pieces]| match js.len() {
            0 => {}
            BATCH => {
                let js: [usize; BATCH] = js.try_into().expect("batch");
                let mut elements = [Rq::ZERO; BATCH];
                for (i, p) in products.iter_mut().enumerate() {
                    key.elements(i, js, &mut elements);
                    for (el, wp) in elements.iter().zip(wps) {
                        el.pieces(&mut a);
                        p.add(&a, wp);
                    }
                }
            }
            _ => {
                let mut element = [Rq::ZERO];
                for (&j, wp) in js.iter().zip(wps) {
                    for (i, p) in products.iter_mut().enumerate() {
                        key.elements(i, [j], &mut element);
                        element[0].pieces(&mut a);
                        p.add(&a, wp);
                    }
                }
            }
        };
        for j in columns {
            let wj = w(j);
            if wj == Rq::ZERO {
                continue;
            }
            batch_js[count] = j;
            wj.pieces(&mut batch_wps[count]);
            count += 1;
            if count == BATCH {
                flush(&mut products, &batch_js, &batch_wps);
                count = 0;
            }
        }
        flush(&mut products, &batch_js[..count], &batch_wps[..count]);
        for (s, p) in sums.iter_mut().zip(&products) {
            *s += p.value();
        }
    };
    let add = |a: Vec<Rq>, b: Vec<Rq>| a.into_iter().zip(b).map(|(x, y)| x + y).collect();
    par::split(par::threads(), key.m(), || vec![Rq::ZERO; kappa], work, add)
}
