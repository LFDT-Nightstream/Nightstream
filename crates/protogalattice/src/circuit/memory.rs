//! # DR-029's memory block: its plan, its state digest, a claim's checks and the honest prover
//!
//! Lean emits DR-029's memory block whole (`Implementation/Export/Circuits/MemoryPackageVectors.lean`), with DR-033's
//! memory check of three independent copies over `F` (H9's C2), and Rust loads it
//! as a [`LeanBlock`](crate::LeanBlock). Its rows check every word of a step, and Rust builds no
//! row of it. This module computes what those rows read and what a verifier checks beside them.
//! Each function names the Lean definition it mirrors.
//!
//! * Public data, without `prover`: a geometry and its program images ([`MemoryGeometry`] and
//!   [`MemoryPlan`], Lean's `Geometry` and `Plan`), the block's words of `n` Nebula steps, a
//!   segment's `N` or a part of them ([`MemoryGeometry::block_word`], Lean's `Words.chained`,
//!   DR-033's item 7), `D_init` and the start carry's 42 words, the state digest that is the IVC's
//!   state ([`state_digest`], `stateWords`), and a verifier's checks on a run's claim
//!   ([`claim_checks`], `Proofs/Nebula/Memory/Link.lean`'s `ClaimChecks`).
//! * The prover, under `prover`: [`HonestRun`] writes each step's witness words as Lean's honest
//!   prover does (`Proofs/Nebula/Circuit/HonestWitness.lean`, `Honest.witness`), a run's segments in order
//!   (`honestRun`), each from the carry the segment before it closed and segment 0 from the start
//!   carry, into the segment's blocks of `n` steps, one block of its `N` or `N / n`. Its inputs
//!   are the records Lean's witness takes, each slot as the bits of its lane ([`StepRecords`], from
//!   [`OpSlot`]s and [`ScanSlot`]s as `encodeOp` and `encodeScan` write them), and the
//!   application's words. After the last segment its carry's words are the claim's final words,
//!   which a run on secrets makes public ([`HonestRun::final_words`]).
//!
//! The prover computes on [`Word`]s, `Secret<Fq>` for a proof and `Fq` for a test, with the ring's
//! arithmetic alone. Poseidon2 gives the chains, `η` and the digests, each copy's products the
//! factors `η_c − word` of the tuples' words (`fingerprintF`), and ripple adders on bits the
//! timestamps and the differences. It branches only on public counts:
//! the geometry, a slot's index and a step's place in its segment. It is a witness only. The
//! block's rows check every word, so a wrong word fails a row and never passes one.

use alloc::vec::Vec;
use core::ops::{Deref, DerefMut, Mul};

use pgl_arith::{Fq, Q, Ring};
use pgl_hash::poseidon2::{self, WIDTH};

/// The words one chunk adds to the sponge's state (Lean `Poseidon2.rate`).
const RATE: usize = 12;

/// The carry's words (Lean `carryVector`'s 42).
const CARRY: usize = 42;

/// The memory check's independent copies over `F` (DR-033).
const COPIES: usize = 3;

mod sealed {
    pub trait Sealed {}
    impl Sealed for pgl_arith::Fq {}
}

/// A field word the memory block computes on: `Fq`, public, or the prover's `Secret<Fq>`. Sealed.
pub trait Word: sealed::Sealed + Ring + Copy + Mul<Fq, Output = Self> + From<Fq> {
    /// A buffer of words: a `Vec<Fq>`, or a `SecretVec<Fq>`, which is wiped on drop.
    type Words: Clone + Deref<Target = [Self]> + DerefMut;
    /// `n` zeros, allocated at their final size.
    fn zeros(n: usize) -> Self::Words;
    /// Permute the memory sponge in its current secrecy domain.
    fn permute(state: &mut [Self; WIDTH]);
}

impl Word for Fq {
    type Words = Vec<Fq>;
    fn permute(state: &mut [Self; WIDTH]) {
        poseidon2::permute(state);
    }
    fn zeros(n: usize) -> Vec<Fq> {
        alloc::vec![Fq::ZERO; n]
    }
}

/// Lean `natWord`: `n mod q`.
fn nat(n: usize) -> Fq {
    Fq::reduce(n as u64)
}

/// A memory geometry (Lean `Geometry`, SuperNeo's SPEC.md section 7.1): a ROM of `2^r` words and
/// a RAM of `2^mu`, timestamps of `w_ts` bits, `b_ops` operation slots and `b_scan` scan slots a
/// step, segments of `n` steps and at most `s_max` segments. One block serves every program of a
/// geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryGeometry {
    pub r: usize,
    pub mu: usize,
    pub w_ts: usize,
    pub b_ops: usize,
    pub b_scan: usize,
    pub n: usize,
    pub s_max: usize,
}

impl MemoryGeometry {
    /// `romSize`, `2^r`.
    pub(crate) fn rom_size(&self) -> usize {
        1 << self.r
    }

    /// `ramSize`, `2^μ`.
    fn ram_size(&self) -> usize {
        1 << self.mu
    }

    /// `addrWidth`: the bits of an address, enough for the ROM's and the RAM's.
    pub fn addr_width(&self) -> usize {
        self.r.max(self.mu)
    }

    /// `opWidth`: an operation slot's lane bits, `pad`, `is_write`, `is_ram`, the address, the read
    /// and the written value and the read stamp.
    pub fn op_width(&self) -> usize {
        3 + self.addr_width() + 64 + self.w_ts
    }

    /// `scanWidth`: a scan slot's lane bits, its value and its stamp.
    pub(crate) fn scan_width(&self) -> usize {
        32 + self.w_ts
    }

    /// `segWidth`, `⌊log₂ S_max⌋ + 1`.
    fn seg_width(&self) -> usize {
        self.s_max.checked_ilog2().unwrap_or(0) as usize + 1
    }

    /// `Words.opWords`: an operation slot's words, its lane bits then its difference bits.
    pub fn op_words(&self) -> usize {
        self.op_width() + self.w_ts
    }

    /// `Words.op p j 0`: operation slot `j`'s first word. `op(b_ops)` is `Words.initialStart`, the
    /// word after the last slot's.
    pub fn op(&self, j: usize) -> usize {
        112 + j * self.op_words()
    }

    /// `Words.initial p j 0`: IS slot `j`'s first word.
    pub(crate) fn initial(&self, j: usize) -> usize {
        self.op(self.b_ops) + j * self.scan_width()
    }

    /// `Words.final p j 0`: FS slot `j`'s first word.
    pub(crate) fn final_(&self, j: usize) -> usize {
        self.initial(self.b_scan) + j * self.scan_width()
    }

    /// `Words.tsBits p 0`.
    pub(crate) fn ts_bits(&self) -> usize {
        self.final_(self.b_scan)
    }

    /// `Words.segBits p 0`.
    pub(crate) fn seg_bits(&self) -> usize {
        self.ts_bits() + self.w_ts
    }

    /// `Words.opsProducts p j 0`: slot `j`'s six running products, copy `c` of pair `pair` at
    /// `3 · pair + c`.
    pub(crate) fn ops_products(&self, j: usize) -> usize {
        self.seg_bits() + self.seg_width() + 6 * j
    }

    /// `Words.scanProducts p j 0`.
    pub(crate) fn scan_products(&self, j: usize) -> usize {
        self.ops_products(self.b_ops) + 6 * j
    }

    /// `Words.cnt p j`.
    pub(crate) fn cnt(&self, j: usize) -> usize {
        self.scan_products(self.b_scan) + j
    }

    /// `Words.start p 0 0`: the 12 start products' words, copy `c` of product `s` at `3 s + c`.
    pub(crate) fn start(&self) -> usize {
        self.cnt(self.b_ops)
    }

    /// `Words.gatedWt p j`: slot `j`'s gated write stamp `wt′ = (1 − pad) · wt`.
    pub(crate) fn gated_wt(&self, j: usize) -> usize {
        self.start() + 4 * COPIES + j
    }

    /// `Words.memoryCount`: the memory's words of a step. The application's input, output and
    /// private words follow them.
    pub fn memory_count(&self) -> usize {
        self.gated_wt(self.b_ops)
    }

    /// `Words.count`: a step's words, the memory's and then the application's input, output and
    /// private words.
    pub fn step_words(&self, app: AppShape) -> usize {
        self.memory_count() + 2 * app.width + app.aux
    }

    /// `Words.chainCount p a n`: the words of the block of `n` steps, one step's and each later
    /// step's but its input carry and its input state. A segment's `N` steps are one block
    /// (DR-033's item 7), or `N / n` blocks of `n`, an IVC step a block.
    pub fn block_words(&self, app: AppShape, n: usize) -> usize {
        let step = self.step_words(app);
        step + n.saturating_sub(1) * (step - CARRY - app.width)
    }

    /// `Words.chained p a n k w`: step `k`'s word `w` in the block of `n` steps. The block's words
    /// are the `n + 1` carries, then each step's memory words past its two carries, then the
    /// `n + 1` application states, then each step's private words. So step `k`'s input carry and
    /// input state are step `k − 1`'s output carry and output state, on the same words, and within
    /// a step the words keep their order. With `n = 1` it is word `w`.
    pub fn block_word(&self, app: AppShape, n: usize, k: usize, w: usize) -> usize {
        let (m, last) = (self.memory_count(), n.saturating_sub(1));
        let middle = m - 2 * CARRY;
        if w < 2 * CARRY {
            w + CARRY * k
        } else if w < m {
            w + CARRY * last + middle * k
        } else if w < m + 2 * app.width {
            w + CARRY * last + middle * last + app.width * k
        } else {
            w + CARRY * last + middle * last + app.width * last + app.aux * k
        }
    }

    /// `Geometry.FieldValid`: SuperNeo's rules 1 to 5 (`Geometry.Valid`), the lanes and the
    /// cells below `q` (`Geometry.FitsField`), and DR-033's tuple words below `q`
    /// (`Geometry.FitsWord`), which the memory check's bound reads.
    fn field_valid(&self) -> bool {
        if self.r >= 64 || self.mu >= 64 || self.w_ts > 31 {
            return false;
        }
        let q = Q as u128;
        let cells = (1u128 << self.r) + (1u128 << self.mu);
        let [b_ops, b_scan, n, s_max] = [self.b_ops, self.b_scan, self.n, self.s_max].map(|x| x as u128);
        let positive = b_ops > 0 && b_scan > 0 && n > 0 && s_max > 0;
        let exact_cover = n * b_scan == cells;
        let timestamps = (s_max * n).saturating_mul(b_ops) < 1u128 << self.w_ts;
        let lanes = b_ops * (self.op_width() as u128) < q && b_scan * (self.scan_width() as u128) < q;
        let words = cells.checked_shl(32 + self.w_ts as u32).is_some_and(|w| w >> (32 + self.w_ts) == cells && w <= q);
        positive && exact_cover && timestamps && lanes && cells < q && words && usize::try_from(cells).is_ok()
    }

    /// `planDigest`: the geometry's digest, the images aside, so one package serves every program.
    pub(crate) fn plan_digest(&self) -> [Fq; 4] {
        let words = [self.r, self.mu, self.w_ts, self.b_ops, self.b_scan, self.n, self.s_max].map(nat);
        digest_of(&[&text("ProtogaLattice/Nebula/v1/plan"), &words])
    }
}

/// An application's shape (Lean `AppShape`): the words of its state and its private words a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppShape {
    pub width: usize,
    pub aux: usize,
}

/// Why a plan, a run or its records were refused. Public counts only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryError {
    /// The geometry does not fit the field (`Geometry.FieldValid`).
    Geometry,
    /// An image does not have `2^r` (ROM) or `2^μ` (RAM) words (`Plan`).
    Images,
    /// A step's records are not the geometry's: `b_ops` operation slots and `b_scan` slots in
    /// each scan (`StepRecords.Shaped`'s lengths).
    Records,
    /// A segment's steps are not its `N` (`segmentRun`).
    Steps { want: usize, got: usize },
    /// Blocks of `n` steps do not tile a segment's `N`: `n` is 0 or does not divide `N`.
    Block { n: usize },
    /// The run has closed `s_max` segments, so no segment opens (`Honest.Accepted.segBelow`).
    Segments,
    /// A step's input and output application states differ in width, or two steps' application
    /// shapes differ (`AppShape`).
    App,
}

/// A program of a geometry (Lean `Plan`): its ROM and RAM images, the memory before the run.
/// The verifier's, as the block's geometry is: `D_init` and so `z_0` read the images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    geometry: MemoryGeometry,
    rom: Vec<u32>,
    ram: Vec<u32>,
}

impl MemoryPlan {
    /// A plan whose geometry fits the field (`Geometry.FieldValid`), with `2^r` ROM and `2^μ` RAM
    /// words. A word is 32 bits by its type (`Plan.Valid`).
    pub fn new(geometry: MemoryGeometry, rom: Vec<u32>, ram: Vec<u32>) -> Result<MemoryPlan, MemoryError> {
        if !geometry.field_valid() {
            return Err(MemoryError::Geometry);
        }
        if rom.len() != geometry.rom_size() || ram.len() != geometry.ram_size() {
            return Err(MemoryError::Images);
        }
        Ok(MemoryPlan { geometry, rom, ram })
    }

    /// The plan's geometry.
    pub fn geometry(&self) -> &MemoryGeometry {
        &self.geometry
    }

    /// `initialMemory`'s value of cell `g`: the ROM's below `2^r`, the RAM's from there. Stamps
    /// are 0.
    fn cell(&self, g: usize) -> u32 {
        let rom = self.geometry.rom_size();
        if g < rom { self.rom[g] } else { self.ram[g - rom] }
    }

    /// `initRootWords`: `D_init`, the FS root of the images, a chain link a step's chunk of
    /// `b_scan` cells (`memoryRoot`, `memoryLanes`, `scanOf`).
    pub fn d_init(&self) -> [Fq; 4] {
        let g = &self.geometry;
        let mut root = header(Chain::Mem, &g.plan_digest());
        let width = g.scan_width();
        let packed_words = (g.b_scan as u128 * width as u128).div_ceil(63) as usize;
        let mut packed = Vec::with_capacity(packed_words);
        for step in 0..g.n {
            packed.clear();
            let mut pending = 0u128;
            let mut bits = 0;
            for offset in 0..g.b_scan {
                pending |= u128::from(self.cell(step * g.b_scan + offset)) << bits;
                bits += width;
                if bits >= 63 {
                    packed.push(Fq::reduce((pending & ((1 << 63) - 1)) as u64));
                    pending >>= 63;
                    bits -= 63;
                }
            }
            if bits > 0 {
                packed.push(Fq::reduce(pending as u64));
            }
            root = chain_link(Chain::Mem, step, &root, &packed);
        }
        root
    }

    /// `carryVector (startCarry (context plan))`: the start carry's words, closed, at segment 0,
    /// timestamp 0, every product 1 and every digest `D_init`.
    pub fn start_words(&self) -> [Fq; CARRY] {
        Carry::<Fq>::start(&self.geometry, self.d_init()).words()
    }
}

/// `natBits`: the low bits of `x`, least significant first, one word each.
#[cfg(feature = "prover")]
fn nat_bits<T: Word>(x: u64, out: &mut [T]) {
    for (k, o) in out.iter_mut().enumerate() {
        *o = T::from_fq(Fq::reduce(x.checked_shr(k as u32).unwrap_or(0) & 1));
    }
}

/// `bitsWord` (`chunkWord`): the field value of bits, least significant first.
#[cfg(feature = "prover")]
fn bits_word<T: Word>(bits: &[T]) -> T {
    bits.iter().rev().fold(T::zero(), |acc, &b| acc + acc + b)
}

/// Lean `MemoryCarry`, the carry of SuperNeo's SPEC.md section 7.5 over DR-033's three copies of
/// `F`, with four-word digests. `seg_idx` and `idx` are a step's place in the run, public. `eta` is
/// a challenge a copy, and `products` the read, write, IS and FS products, copy `c` of product `s`
/// at `3 s + c`. `proposed` and `seen` are the digests in their order.
#[derive(Clone)]
struct Carry<T> {
    seg_idx: usize,
    idx: usize,
    ts: T,
    eta: [T; COPIES],
    products: [T; 4 * COPIES],
    proposed: [T; 8],
    seen: [T; 12],
    mem_root: [T; 4],
}

impl<T: Word> Carry<T> {
    /// `startCarry`: closed (`idx = N`) at segment 0 and timestamp 0, `η = 0`, the products 1, and
    /// `D_init` in every digest, so the first step opens a segment.
    fn start(g: &MemoryGeometry, d_init: [Fq; 4]) -> Carry<T> {
        let d = d_init.map(T::from_fq);
        Carry {
            seg_idx: 0,
            idx: g.n,
            ts: T::zero(),
            eta: [T::zero(); COPIES],
            products: [T::one(); 4 * COPIES],
            proposed: core::array::from_fn(|i| d[i % 4]),
            seen: core::array::from_fn(|i| d[i % 4]),
            mem_root: d,
        }
    }

    /// `carryVector`: the counters, the challenges and the products, then the digests.
    fn words(&self) -> [T; CARRY] {
        let mut v = [T::zero(); CARRY];
        v[0] = T::from_fq(nat(self.seg_idx));
        v[1] = T::from_fq(nat(self.idx));
        v[2] = self.ts;
        v[3..6].copy_from_slice(&self.eta);
        v[6..18].copy_from_slice(&self.products);
        v[18..26].copy_from_slice(&self.proposed);
        v[26..38].copy_from_slice(&self.seen);
        v[38..].copy_from_slice(&self.mem_root);
        v
    }
}

// --- The sponge of the memory phase (`Implementation/Nebula/Circuit/Basic.lean`, `Implementation/Nebula/Circuit/Framing.lean`) -------------------

/// `Transcript.absorb s (block xs)` (`absorbBlock`): the block's length, then its words, in
/// chunks of the rate, each added into the state's first lanes before one permutation.
fn absorb_block<T: Word>(s: &mut [T; WIDTH], xs: &[T]) {
    let mut lane = 0;
    for x in core::iter::once(T::from_fq(nat(xs.len()))).chain(xs.iter().copied()) {
        s[lane] = s[lane] + x;
        lane += 1;
        if lane == RATE {
            T::permute(s);
            lane = 0;
        }
    }
    if lane > 0 {
        T::permute(s);
    }
}

/// `absorbed`: the zero state after one `absorbBlock` a block.
fn absorbed<T: Word>(blocks: &[&[T]]) -> [T; WIDTH] {
    let mut s = [T::zero(); WIDTH];
    for b in blocks {
        absorb_block(&mut s, b);
    }
    s
}

/// `squeezeDigest (absorbed blocks)` (`digestOfBlocks`): the first four lanes.
fn digest_of<T: Word>(blocks: &[&[T]]) -> [T; 4] {
    let s = absorbed(blocks);
    [s[0], s[1], s[2], s[3]]
}

/// `textWords`: ASCII text, a word a byte.
fn text<T: Word>(tag: &str) -> Vec<T> {
    tag.bytes().map(|b| T::from_fq(Fq::reduce(b as u64))).collect()
}

/// `packWords`: bits in chunks of 63, each read little-endian.
#[cfg(feature = "prover")]
fn pack<T: Word>(bits: &[T]) -> T::Words {
    let mut out = T::zeros(bits.len().div_ceil(63));
    for (o, chunk) in out.iter_mut().zip(bits.chunks(63)) {
        *o = bits_word(chunk);
    }
    out
}

/// The two chain families (Lean `Lane`): the ops lane, which only the prover links, and the IS
/// and FS lanes.
#[derive(Clone, Copy)]
enum Chain {
    #[cfg(feature = "prover")]
    Ops,
    Mem,
}

/// `headerTag` and `chainTag`.
fn tags(lane: Chain) -> (&'static str, &'static str) {
    match lane {
        #[cfg(feature = "prover")]
        Chain::Ops => ("ProtogaLattice/Nebula/v1/header-ops", "ProtogaLattice/Nebula/v1/chain-ops"),
        Chain::Mem => ("ProtogaLattice/Nebula/v1/header-mem", "ProtogaLattice/Nebula/v1/chain-mem"),
    }
}

/// `hash (.header lane pd)` (`VerifierSetup.header`, `headerWords`): a chain's first digest.
fn header(lane: Chain, pd: &[Fq; 4]) -> [Fq; 4] {
    digest_of(&[&text(tags(lane).0), pd])
}

/// `chainLink lane index previous packed` (`hash (.chain …)`): one link of a record chain.
fn chain_link<T: Word>(lane: Chain, index: usize, previous: &[T], packed: &[T]) -> [T; 4] {
    let link: [T; 5] = core::array::from_fn(|i| if i == 0 { T::from_fq(nat(index)) } else { previous[i - 1] });
    digest_of(&[&text(tags(lane).1), &link, packed])
}

/// `stateWords`: the IVC's state of a memory application, the digest of its application words
/// and its carry's words (`MemoryApp.blockBinding`).
pub fn state_digest<T: Word>(app: &[T], carry: &[T]) -> [T; 4] {
    digest_of(&[&text("ProtogaLattice/Nebula/v1/state"), app, carry])
}

// --- The verifier's checks on a claim (`Proofs/Nebula/Memory/Link.lean`) ----------------------------

/// What a memory run claims beside the IVC's claim (Lean `MemoryClaim`): its initial and final
/// application states, its final carry's words, its segments, its final timestamp and its final
/// memory root.
#[derive(Clone, Copy, Debug)]
pub struct MemoryClaim<'a> {
    pub initial: &'a [Fq],
    pub final_state: &'a [Fq],
    pub final_words: &'a [Fq; CARRY],
    pub segments: u64,
    pub final_ts: u64,
    pub final_root: [Fq; 4],
}

/// The first of `ClaimChecks` that failed, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClaimReject {
    /// `z_0` is not the digest of the initial state and the start carry's words.
    Start,
    /// `z_n` is not the digest of the final state and the final words.
    Final,
    /// The final carry is not closed (`idx ≠ N`).
    Closed,
    /// The segments are not between 1 and `S_max`.
    SegmentsRange,
    /// The steps of `n` Nebula steps each are not the segments of `N` (`steps · n ≠ segments · N`).
    StepCount,
    /// The final carry's segment index is not the segments.
    SegIdx,
    /// The final carry's timestamp is not the claimed one.
    Ts,
    /// The final carry's memory root is not the claimed one.
    Root,
}

/// `ClaimChecks`, SuperNeo's SPEC.md Algorithm 8, on an IVC claim of `steps` steps of `n`
/// Nebula steps each, the circuit's block of `n` steps, from `z0` to `zn` under `plan`
/// (`blockBinding`, whose `decode` is `decodeCarry`): its step count is
/// `steps · n = segments · N`, so `steps = segments` when the block is a segment's `N` steps
/// (DR-033's item 7) and `steps = segments · N` at `n = 1`. With the IVC's verification it gives
/// Lean's `attests_or_collision`.
pub fn claim_checks(plan: &MemoryPlan, n: usize, steps: u64, z0: &[Fq], zn: &[Fq], claim: &MemoryClaim<'_>) -> Result<(), ClaimReject> {
    let g = &plan.geometry;
    let w = claim.final_words;
    let (per_segment, s_max) = (g.n as u64, g.s_max as u64);
    let checks = [
        (z0 == state_digest(claim.initial, &plan.start_words()), ClaimReject::Start),
        (zn == state_digest(claim.final_state, w), ClaimReject::Final),
        (w[1].get() == per_segment, ClaimReject::Closed),
        ((1..=s_max).contains(&claim.segments), ClaimReject::SegmentsRange),
        (u128::from(steps) * n as u128 == u128::from(claim.segments) * u128::from(per_segment), ClaimReject::StepCount),
        (w[0].get() == claim.segments, ClaimReject::SegIdx),
        (w[2].get() == claim.final_ts, ClaimReject::Ts),
        (w[38..] == claim.final_root, ClaimReject::Root),
    ];
    match checks.into_iter().find(|&(holds, _)| !holds) {
        Some((_, why)) => Err(why),
        None => Ok(()),
    }
}

#[cfg(feature = "prover")]
pub use prover_side::{HonestRun, MemoryStep, OpSlot, ScanSlot, StepRecords};

#[cfg(all(test, feature = "prover"))]
pub(crate) use prover_side::difference;

#[cfg(feature = "prover")]
mod prover_side {
    use super::*;
    use crate::support::backend::{Reason, Secret, SecretVec};

    impl sealed::Sealed for Secret<Fq> {}

    impl Word for Secret<Fq> {
        type Words = SecretVec<Fq>;
        fn permute(state: &mut [Self; WIDTH]) {
            Self::permute_sponge(state);
        }
        fn zeros(n: usize) -> SecretVec<Fq> {
            SecretVec::zeros(n)
        }
    }

    /// One operation slot's record (Lean `OpSlot`): an inactive slot has `pad`, and an active one
    /// its access with `rt`, its cell's stamp before it. The caller's own data, before it is
    /// classified.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct OpSlot {
        pub pad: bool,
        pub is_write: bool,
        pub is_ram: bool,
        pub addr: u64,
        pub vr: u64,
        pub vw: u64,
        pub rt: u64,
    }

    /// One scan slot's record (Lean `ScanSlot`): a cell's value and stamp.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ScanSlot {
        pub value: u64,
        pub stamp: u64,
    }

    /// One step's records (Lean `StepRecords`), each slot as the bits of its lane: the ops lane
    /// (`opsLane`, `OpSlot.bits`), the IS and the FS lane (`scanLane`, `ScanSlot.bits`).
    pub struct StepRecords<T: Word> {
        ops: T::Words,
        initial: T::Words,
        final_: T::Words,
    }

    /// `bitWord`.
    fn bit<T: Word>(b: bool) -> T {
        T::from_fq(Fq::reduce(b as u64))
    }

    impl<T: Word> StepRecords<T> {
        /// `encodeOp`'s lane bits and `encodeScan`'s of each slot, as `natBits` takes them: the low
        /// bits of each field, without a branch on a value. The geometry's counts of slots are
        /// required (`StepRecords.Shaped`'s lengths), where Lean's witness reads a missing slot as
        /// a pad slot (`Honest.opSlot`) and the rows then fail.
        pub fn encode(g: &MemoryGeometry, ops: &[OpSlot], initial: &[ScanSlot], final_: &[ScanSlot]) -> Result<StepRecords<T>, MemoryError> {
            if ops.len() != g.b_ops || initial.len() != g.b_scan || final_.len() != g.b_scan {
                return Err(MemoryError::Records);
            }
            let (ow, aw) = (g.op_width(), g.addr_width());
            let mut lanes = T::zeros(g.b_ops * ow);
            for (s, lane) in ops.iter().zip(lanes.chunks_mut(ow)) {
                lane[0] = bit(s.pad);
                lane[1] = bit(s.is_write);
                lane[2] = bit(s.is_ram);
                nat_bits(s.addr, &mut lane[3..3 + aw]);
                nat_bits(s.vr, &mut lane[3 + aw..3 + aw + 32]);
                nat_bits(s.vw, &mut lane[3 + aw + 32..3 + aw + 64]);
                nat_bits(s.rt, &mut lane[3 + aw + 64..]);
            }
            let scan = |slots: &[ScanSlot]| {
                let mut lanes = T::zeros(g.b_scan * g.scan_width());
                for (c, lane) in slots.iter().zip(lanes.chunks_mut(g.scan_width())) {
                    nat_bits(c.value, &mut lane[..32]);
                    nat_bits(c.stamp, &mut lane[32..]);
                }
                lanes
            };
            Ok(StepRecords { ops: lanes, initial: scan(initial), final_: scan(final_) })
        }
    }

    /// One step of a segment (Lean `Honest.witness p c inv appIn appOut aux`'s inputs past the
    /// carry): its records and the application's input, output and private words.
    pub struct MemoryStep<'a, T: Word> {
        pub records: &'a StepRecords<T>,
        pub app_in: &'a [T],
        pub app_out: &'a [T],
        pub aux: &'a [T],
    }

    /// Lean's honest prover of the memory block (`honestRun`, `Honest.witness`): the run's carry,
    /// from the start carry and then each segment's start carry, the one the segment before it
    /// closed, with its timestamp's bits beside it, and the geometry's public words. A clone is the
    /// run at the same carry.
    #[derive(Clone)]
    pub struct HonestRun<T: Word> {
        geometry: MemoryGeometry,
        plan_digest: [Fq; 4],
        headers: [Fq; 12],
        carry: Carry<T>,
        ts_bits: T::Words,
    }

    impl<T: Word> HonestRun<T> {
        /// A run from `startCarry (context plan)`.
        pub fn start(plan: &MemoryPlan) -> HonestRun<T> {
            Self::from_root(plan.geometry, plan.d_init())
        }

        /// Starts the run and computes its public input digest from the same initial memory image.
        pub fn start_with_state(plan: &MemoryPlan, initial: &[Fq]) -> (Self, [Fq; 4]) {
            let root = plan.d_init();
            let state = state_digest(initial, &Carry::<Fq>::start(&plan.geometry, root).words());
            (Self::from_root(plan.geometry, root), state)
        }

        fn from_root(g: MemoryGeometry, root: [Fq; 4]) -> Self {
            let pd = g.plan_digest();
            let (ops, mem) = (header(Chain::Ops, &pd), header(Chain::Mem, &pd));
            HonestRun {
                geometry: g,
                plan_digest: pd,
                headers: core::array::from_fn(|i| if i < 4 { ops[i] } else { mem[i % 4] }),
                carry: Carry::start(&g, root),
                ts_bits: T::zeros(g.w_ts),
            }
        }

        /// The run's carry words (`carryVector`): after the last segment, a claim's `final_words`,
        /// which a run on secrets makes public with [`HonestRun::final_words`].
        pub fn carry(&self) -> [T; CARRY] {
            self.carry.words()
        }

        /// The witness words of the run's next segment's `N` steps in blocks of `n` steps, `N / n`
        /// blocks in order, an IVC step a block, from the carry the run is at (`honestRun`'s
        /// invocations of segment `k`, each `Honest.witness`'s words, `StepWitness.words`, on its
        /// words in its block, [`MemoryGeometry::block_word`]), the run's carry after it closed,
        /// the next segment's start carry. A later step of a block writes its input words over the
        /// step before it's output words, which the block's rows check equal, and a block's first
        /// step starts from the carry the block before it ends at. The segment's proposal is the
        /// steps' own (`honestProposal`), for every block of it. Refused, the run as it was, when
        /// the steps are not `N`, `n` does not divide `N`, after `s_max` segments, or when a step's
        /// records or states are not the geometry's or the first step's shape.
        pub fn segment(&mut self, steps: &[MemoryStep<'_, T>], n: usize) -> Result<Vec<T::Words>, MemoryError> {
            let g = self.geometry;
            if steps.len() != g.n {
                return Err(MemoryError::Steps { want: g.n, got: steps.len() });
            }
            if n == 0 || !g.n.is_multiple_of(n) {
                return Err(MemoryError::Block { n });
            }
            if self.carry.seg_idx >= g.s_max {
                return Err(MemoryError::Segments);
            }
            let scan = g.b_scan * g.scan_width();
            let app = AppShape { width: steps[0].app_in.len(), aux: steps[0].aux.len() };
            for st in steps {
                let r = st.records;
                if (r.ops.len(), r.initial.len(), r.final_.len()) != (g.b_ops * g.op_width(), scan, scan) {
                    return Err(MemoryError::Records);
                }
                if (st.app_in.len(), st.app_out.len(), st.aux.len()) != (app.width, app.width, app.aux) {
                    return Err(MemoryError::App);
                }
            }
            let (proposal, links) = self.proposal(steps);
            let mut links = links.as_chunks::<8>().0.iter();
            // For one step, the block and step layouts coincide, including both carries.
            if n == 1 {
                return Ok(steps.iter().zip(links).map(|(step, link)| self.step(&proposal, step, link)).collect());
            }
            let mut blocks = Vec::with_capacity(g.n / n);
            for chunk in steps.chunks(n) {
                let mut block = T::zeros(g.block_words(app, n));
                for (k, st) in chunk.iter().enumerate() {
                    for (w, &x) in self.step(&proposal, st, links.next().expect("one link per step")).iter().enumerate() {
                        block[g.block_word(app, n, k, w)] = x;
                    }
                }
                blocks.push(block);
            }
            Ok(blocks)
        }

        /// `honestProposal`: the segment's ops root and the FS root of the memory at its close.
        /// That memory's chunks are the steps' final scans (`honestRecords`), so its root is their
        /// chain (`memoryRoot`). Keep both chains' intermediate digests for `advance`, which
        /// starts at the same headers and consumes the same records in the same order.
        fn proposal(&self, steps: &[MemoryStep<'_, T>]) -> ([T; 8], T::Words) {
            let h = self.headers.map(T::from_fq);
            let (mut ops, mut fs) = ([h[0], h[1], h[2], h[3]], [h[4], h[5], h[6], h[7]]);
            let mut links = T::zeros(8 * steps.len());
            for (j, (st, link)) in steps.iter().zip(links.as_chunks_mut::<8>().0).enumerate() {
                ops = chain_link(Chain::Ops, j, &ops, &pack(&st.records.ops));
                fs = chain_link(Chain::Mem, j, &fs, &pack(&st.records.final_));
                link[..4].copy_from_slice(&ops);
                link[4..].copy_from_slice(&fs);
            }
            (core::array::from_fn(|i| if i < 4 { ops[i] } else { fs[i - 4] }), links)
        }

        /// `Honest.witness` in the `Words` layout (`StepWitness.words`): the carry in, the carry
        /// after the step (`Honest.finished`), the proposal, the arms, the fresh challenges, the
        /// chains' previous digests, the slots' bits with the difference bits, the timestamp and
        /// segment bits, the running products, `cnt`, the start products, the gated write stamps
        /// (`StepWitness.auxWords`), then the application's words.
        fn step(&mut self, proposal: &[T; 8], st: &MemoryStep<'_, T>, ops_and_final: &[T; 8]) -> T::Words {
            let g = self.geometry;
            let (ow, sw, aw) = (g.op_width(), g.scan_width(), g.addr_width());
            let r = st.records;
            let c = self.carry.clone();
            // `Honest.fresh`: the challenges an open draws, on the carry in's timestamp and root.
            let fresh = eta_challenges(&self.plan_digest, c.ts, proposal, &c.mem_root);
            // `Honest.start`: `openedCarry` on a closed carry, the carry in otherwise.
            let opens = c.idx == g.n;
            let mut s = c.clone();
            if opens {
                s.proposed = *proposal;
                s.eta = fresh;
                s.products = [T::one(); 4 * COPIES];
                s.seen = self.headers.map(T::from_fq);
                s.idx = 0;
            }
            let mut w = T::zeros(g.memory_count() + st.app_in.len() + st.app_out.len() + st.aux.len());

            let initial = chain_link(Chain::Mem, s.idx, &s.seen[4..8], &pack(&r.initial));
            let seen: [T; 12] = core::array::from_fn(|i| match i {
                0..4 => ops_and_final[i],
                4..8 => initial[i - 4],
                _ => ops_and_final[i - 4],
            });

            // The operation slots (rows O2 to O9): `wt` counts on `ts`'s bits, `Honest.diff`, `cnt`,
            // the gated write stamp and the running read and write products (`Honest.opsAfter`). A
            // pad slot's fields and its gated stamp are 0, so both its factors are `η_c`.
            let mut wt_bits = self.ts_bits.clone();
            let mut cnt = T::zero();
            let mut products = s.products;
            for j in 0..g.b_ops {
                let lane = &r.ops[j * ow..][..ow];
                let at = g.op(j);
                w[at..at + ow].copy_from_slice(lane);
                let pad = lane[0];
                let active = T::one() - pad;
                cnt = cnt + active;
                w[g.cnt(j)] = cnt;
                increment(&mut wt_bits, active);
                let rt_bits = &lane[3 + aw + 64..];
                difference(&wt_bits, rt_bits, &mut w[at + ow..at + ow + g.w_ts]);
                // `StepWitness.globalIndex`, `rt`, `gatedWt`, `vr`, `vw`.
                let index = bits_word(&lane[3..3 + aw]) + lane[2] * nat(g.rom_size());
                let (rt, gated) = (bits_word(rt_bits), active * (c.ts + cnt));
                w[g.gated_wt(j)] = gated;
                let (vr, vw) = (bits_word(&lane[3 + aw..3 + aw + 32]), bits_word(&lane[3 + aw + 32..3 + aw + 64]));
                for (pair, (t, v)) in [(rt, vr), (gated, vw)].into_iter().enumerate() {
                    for copy in 0..COPIES {
                        let p = &mut products[COPIES * pair + copy];
                        *p = *p * fingerprint(&g, s.eta[copy], t, index, v);
                        w[g.ops_products(j) + COPIES * pair + copy] = *p;
                    }
                }
            }

            // The scan slots (rows S2 and S3): the running IS and FS products (`Honest.scanAfter`),
            // at the structural indices `idx · B_scan + j` (`scanIndex`).
            for j in 0..g.b_scan {
                let index = T::from_fq(nat(s.idx * g.b_scan + j));
                for (pair, (lanes, at)) in [(&r.initial, g.initial(j)), (&r.final_, g.final_(j))].into_iter().enumerate() {
                    let lane = &lanes[j * sw..][..sw];
                    w[at..at + sw].copy_from_slice(lane);
                    let (value, stamp) = (bits_word(&lane[..32]), bits_word(&lane[32..]));
                    for copy in 0..COPIES {
                        let p = &mut products[2 * COPIES + COPIES * pair + copy];
                        *p = *p * fingerprint(&g, s.eta[copy], stamp, index, value);
                        w[g.scan_products(j) + COPIES * pair + copy] = *p;
                    }
                }
            }

            // `Honest.stepped` (`advance`'s timestamp and index), then `Honest.finished`, which a
            // close gives the FS proposal as its root and the next segment's index.
            let idx = s.idx + 1;
            let closes = idx == g.n;
            let mut d = Carry { seg_idx: s.seg_idx, idx, ts: c.ts + cnt, eta: s.eta, products, proposed: s.proposed, seen, mem_root: s.mem_root };
            if closes {
                d.mem_root.copy_from_slice(&d.proposed[4..]);
                d.seg_idx += 1;
            }

            w[..CARRY].copy_from_slice(&c.words());
            w[CARRY..2 * CARRY].copy_from_slice(&d.words());
            w[84..92].copy_from_slice(proposal);
            w[92] = bit(opens);
            w[93] = T::from_fq((nat(c.idx) - nat(g.n)).inv());
            w[94] = bit(closes);
            w[95] = T::from_fq((nat(idx) - nat(g.n)).inv());
            w[96..99].copy_from_slice(&fresh);
            w[99..111].copy_from_slice(&s.seen);
            w[111] = T::from_fq(nat(s.idx));
            w[g.ts_bits()..g.seg_bits()].copy_from_slice(&wt_bits);
            nat_bits(g.s_max.saturating_sub(1 + c.seg_idx) as u64, &mut w[g.seg_bits()..g.ops_products(0)]);
            w[g.start()..g.start() + 4 * COPIES].copy_from_slice(&s.products);
            let app = g.memory_count();
            for (o, &x) in w[app..].iter_mut().zip(st.app_in.iter().chain(st.app_out).chain(st.aux)) {
                *o = x;
            }
            self.carry = d;
            self.ts_bits = wt_bits;
            w
        }
    }

    impl HonestRun<Secret<Fq>> {
        /// The two one-step blocks of a linked segment and their public midpoint. The second
        /// block begins with its input carry, the first block's output carry.
        pub fn linked_pair(&mut self, steps: &[MemoryStep<'_, Secret<Fq>>; 2]) -> Result<(Vec<SecretVec<Fq>>, [Fq; 4]), MemoryError> {
            let blocks = self.segment(steps, 1)?;
            let digest = state_digest(steps[0].app_out, &blocks[1][..CARRY]);
            Ok((blocks, digest.map(|word| word.declassify(Reason::NextState))))
        }

        /// The run's carry words made public, a claim's `final_words` ([`MemoryClaim`]). The
        /// verifier reads them in `claim_checks`: `z_n` is their digest with the final state, and
        /// they hold the segments, the timestamp and the memory root that the claim states.
        pub fn final_words(&self) -> [Fq; CARRY] {
            self.carry.words().map(|w| w.declassify(Reason::FinalCarry))
        }
    }

    /// `etaChallenges ⟨planDigest p, ts, proposal.1, memRoot, proposal.2⟩` (`etaInputBlocks`):
    /// DR-033's three challenges, one a copy, three lane-0 reads with a permutation between each
    /// two (`squeezeF`).
    fn eta_challenges<T: Word>(pd: &[Fq; 4], ts: T, proposal: &[T; 8], mem_root: &[T; 4]) -> [T; COPIES] {
        let roots: [T; 12] = core::array::from_fn(|i| match i {
            0..4 => proposal[i],
            4..8 => mem_root[i - 4],
            _ => proposal[i - 4],
        });
        let mut s = absorbed(&[&text("ProtogaLattice/Nebula/v1/eta"), &pd.map(T::from_fq), &[ts], &roots]);
        let mut reads = [T::zero(); COPIES];
        for (i, x) in reads.iter_mut().enumerate() {
            *x = s[0];
            if i + 1 < COPIES {
                T::permute(&mut s);
            }
        }
        reads
    }

    /// `fingerprintF p η t g v`: DR-033's factor `η − (v + 2^32 t + 2^(32 + w_ts) g)`, the tuple's
    /// word subtracted from the copy's challenge.
    fn fingerprint<T: Word>(g: &MemoryGeometry, eta: T, stamp: T, index: T, value: T) -> T {
        eta - (value + stamp * Fq::reduce(1 << 32) + index * Fq::reduce(1 << (32 + g.w_ts)))
    }

    /// One more slot on `wt`'s bits (row O2's `ts + cnt_j`): `+ a` for the bit `a = 1 − pad`, a
    /// ripple of half adders, modulo `2^w_ts`.
    fn increment<T: Word>(bits: &mut [T], a: T) {
        let mut carry = a;
        for b in bits {
            let both = *b * carry;
            *b = *b + carry - both - both;
            carry = both;
        }
    }

    /// `Honest.diff`'s bits, `natBits w (x − y − 1)` with ℕ's truncated subtraction, from the bits
    /// of `x = wt_j` and `y = rt_j`: `x + ¬y` by a ripple adder, whose carry out is 1 exactly when
    /// `x ≥ y + 1`, and each sum bit times that carry.
    pub(crate) fn difference<T: Word>(x: &[T], y: &[T], out: &mut [T]) {
        let mut carry = T::zero();
        for ((&a, &y), o) in x.iter().zip(y).zip(out.iter_mut()) {
            let b = T::one() - y;
            let ab = a * b;
            let u = a + b - ab - ab;
            let uc = u * carry;
            *o = u + carry - uc - uc;
            carry = ab + uc;
        }
        for o in out {
            *o = *o * carry;
        }
    }
}

#[cfg(all(test, feature = "prover"))]
mod initial_image_tests {
    use super::*;

    #[test]
    fn packed_root_matches_bit_lanes_at_scan_boundaries() {
        let image = [0, 1, u32::MAX, 0xaaaa_aaaa, 0xdead_beef, 0, 0x8000_0000, 43, u32::MAX, 7, 0, 0x5555_5555];
        let input = [Fq::ONE, Fq::reduce(42)];
        for w_ts in [4, 10, 17, 28] {
            for b_scan in [1, 2, 3, 4, 6, 12] {
                let g = MemoryGeometry { r: 3, mu: 2, w_ts, b_ops: 1, b_scan, n: image.len() / b_scan, s_max: 1 };
                let plan = MemoryPlan::new(g, image[..8].to_vec(), image[8..].to_vec()).unwrap();
                let mut root = header(Chain::Mem, &g.plan_digest());
                for (step, cells) in image.chunks(b_scan).enumerate() {
                    let mut lane = alloc::vec![Fq::ZERO; b_scan * g.scan_width()];
                    for (&cell, slot) in cells.iter().zip(lane.chunks_exact_mut(g.scan_width())) {
                        nat_bits(u64::from(cell), &mut slot[..32]);
                    }
                    root = chain_link(Chain::Mem, step, &root, &pack(&lane));
                }
                let carry = Carry::<Fq>::start(&g, root).words();
                let (run, state) = HonestRun::<Fq>::start_with_state(&plan, &input);
                assert_eq!(plan.d_init(), root);
                assert_eq!(run.carry(), carry);
                assert_eq!(state, state_digest(&input, &carry));
            }
        }
    }
}
