//! # The memory check's geometry, plan, digests and slot encodings (DR-029, DR-033, DR-037)
//!
//! Lean emits DR-037's whole-run step and close blocks
//! (`Implementation/Export/Circuits/MemoryRunVectors.lean`), with DR-033's memory check of three
//! independent copies over `F` (H9's C2), and Rust loads each as a [`LeanBlock`](crate::LeanBlock).
//! Their rows check every word, and Rust builds no row of them. This module and [`run`] compute
//! what those rows read and what a verifier checks beside them. Each function names the Lean
//! definition it mirrors.
//!
//! * Public data, without `prover`: a geometry and its program images ([`MemoryGeometry`] and
//!   [`MemoryPlan`], Lean's `Geometry` and `Plan`), `D_init`, the record chains' headers and links,
//!   and the whole run's words, digests and claim checks ([`RunWords`], [`CloseWords`],
//!   [`whole_run_checks`]).
//! * The prover, under `prover`: each slot's lane bits ([`OpSlot`] and [`ScanSlot`] as `encodeOp`
//!   and `encodeScan` write them), `η`, the fingerprints and the ripple adders, which the whole
//!   run's honest prover (`RunWitness::honest`) writes its words with.
//!
//! The prover computes on [`Word`]s, `Secret<Fq>` for a proof and `Fq` for a test, with the ring's
//! arithmetic alone. Poseidon2 gives the chains, `η` and the digests, each copy's products the
//! factors `η_c − word` of the tuples' words (`fingerprintF`), and ripple adders on bits the
//! timestamps and the differences. It branches only on public counts: the geometry, a slot's index
//! and a step's place in its run. It is a witness only. The blocks' rows check every word, so a
//! wrong word fails a row and never passes one.

use alloc::vec::Vec;
use core::ops::{Deref, DerefMut, Mul};

use pgl_arith::{Fq, Q, Ring};
use pgl_hash::poseidon2::{self, WIDTH};

/// The words one chunk adds to the sponge's state (Lean `Poseidon2.rate`).
const RATE: usize = 12;

/// The memory check's independent copies over `F` (DR-033).
const COPIES: usize = 3;

pub(crate) mod joint;
mod run;
mod segment;

pub use segment::{ClaimReject, MemoryClaim, claim_checks, state_digest};
#[cfg(feature = "prover")]
pub use segment::{HonestRun, MemoryStep, StepRecords};

pub use run::{CloseWords, IvcRun, RunWords, WholeRunClaim, WholeRunReject, claim_digest, run_state_digest, whole_run_checks};
#[cfg(feature = "prover")]
pub use run::{FinalScan, OpRecords, RunPublic, RunStep, RunWitness};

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
/// a RAM of `2^mu`, timestamps of `w_ts` bits, `b_ops` operation slots a step, and `n` and `s_max`,
/// which bound a whole run at `S_max · N` steps (DR-037) while its close scans the memory in `N`
/// chunks of `b_scan` cells. One block serves every program of a geometry.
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

    /// `opWords`: an operation slot's words, its lane bits then its difference bits.
    pub fn op_words(&self) -> usize {
        self.op_width() + self.w_ts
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
    /// The geometry requires `b_ops` operations per step, `b_scan` cells per segmented scan,
    /// and `2^r + 2^μ` cells for a whole-run final scan.
    Records,
    /// A step's input and output application states differ in width, or two steps' application
    /// shapes differ (`AppShape`).
    App,
    /// A segment's steps are not its `N` (`segmentRun`).
    Steps { want: usize, got: usize },
    /// Blocks of `n` steps do not tile a segment's `N`: `n` is 0 or does not divide `N`.
    Block { n: usize },
    /// The run has closed `s_max` segments, so no segment opens (`Honest.Accepted.segBelow`).
    Segments,
    /// A whole run of `got` steps is not 1 to `S_max · N` steps (Lean `WholeRun.Accepts`'s
    /// `stepsRange`), or blocks of `n` steps do not tile it.
    RunSteps { got: usize, n: usize },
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

    /// Trusted ROM and initial RAM, in the same address order used by `JointMemoryShape`.
    pub fn images(&self) -> (&[u32], &[u32]) {
        (&self.rom, &self.ram)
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
    Ops,
    Mem,
}

/// `headerTag` and `chainTag`.
fn tags(lane: Chain) -> (&'static str, &'static str) {
    match lane {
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

#[cfg(feature = "prover")]
pub use prover_side::{OpSlot, ScanSlot};

#[cfg(all(test, feature = "prover"))]
pub(crate) use prover_side::difference;

#[cfg(feature = "prover")]
mod prover_side {
    use super::*;
    use crate::support::backend::{Secret, SecretVec};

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

    /// `bitWord`.
    pub(super) fn bit<T: Word>(b: bool) -> T {
        T::from_fq(Fq::reduce(b as u64))
    }

    /// `opsLane`: each operation slot's lane bits (`encodeOp`'s), as `natBits` takes them.
    pub(super) fn op_lanes<T: Word>(g: &MemoryGeometry, ops: &[OpSlot]) -> T::Words {
        let (ow, aw) = (g.op_width(), g.addr_width());
        let mut lanes = T::zeros(ops.len() * ow);
        for (s, lane) in ops.iter().zip(lanes.chunks_mut(ow)) {
            lane[0] = bit(s.pad);
            lane[1] = bit(s.is_write);
            lane[2] = bit(s.is_ram);
            nat_bits(s.addr, &mut lane[3..3 + aw]);
            nat_bits(s.vr, &mut lane[3 + aw..3 + aw + 32]);
            nat_bits(s.vw, &mut lane[3 + aw + 32..3 + aw + 64]);
            nat_bits(s.rt, &mut lane[3 + aw + 64..]);
        }
        lanes
    }

    /// `scanLane`: each scan slot's lane bits (`encodeScan`'s).
    pub(super) fn scan_lanes<T: Word>(g: &MemoryGeometry, slots: &[ScanSlot]) -> T::Words {
        let mut lanes = T::zeros(slots.len() * g.scan_width());
        for (c, lane) in slots.iter().zip(lanes.chunks_mut(g.scan_width())) {
            nat_bits(c.value, &mut lane[..32]);
            nat_bits(c.stamp, &mut lane[32..]);
        }
        lanes
    }

    /// `etaChallenges ⟨planDigest p, ts, proposal.1, memRoot, proposal.2⟩` (`etaInputBlocks`):
    /// DR-033's three challenges, one a copy, three lane-0 reads with a permutation between each
    /// two (`squeezeF`).
    pub(super) fn eta_challenges<T: Word>(pd: &[Fq; 4], ts: T, proposal: &[T; 8], mem_root: &[T; 4]) -> [T; COPIES] {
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
    pub(super) fn fingerprint<T: Word>(g: &MemoryGeometry, eta: T, stamp: T, index: T, value: T) -> T {
        eta - (value + stamp * Fq::reduce(1 << 32) + index * Fq::reduce(1 << (32 + g.w_ts)))
    }

    /// One more slot on `wt`'s bits (row O2's `ts + cnt_j`): `+ a` for the bit `a = 1 − pad`, a
    /// ripple of half adders, modulo `2^w_ts`.
    pub(super) fn increment<T: Word>(bits: &mut [T], a: T) {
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
                assert_eq!(plan.d_init(), root);
                let (run, state) = HonestRun::<Fq>::start_with_state(&plan, &input);
                let start = plan.start_words();
                assert_eq!(run.carry(), start);
                assert_eq!(state, state_digest(&input, &start));
            }
        }
    }
}
