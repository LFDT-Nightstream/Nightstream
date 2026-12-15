//! DR-029 segmented memory. The 42-word carry and claim checks follow
//! `Proofs/Nebula/Circuit/HonestWitness.lean` and `Proofs/Nebula/Memory/Link.lean` at `b7ebe191`.

use pgl_arith::Fq;
use super::{AppShape, COPIES, MemoryGeometry, MemoryPlan, Word, digest_of, nat, text};

const CARRY: usize = 42;

impl MemoryGeometry {
    /// `segWidth`, `⌊log₂ S_max⌋ + 1`.
    fn seg_width(&self) -> usize {
        self.s_max.checked_ilog2().unwrap_or(0) as usize + 1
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
}

impl MemoryPlan {
    /// `carryVector (startCarry (context plan))`: the start carry's words, closed, at segment 0,
    /// timestamp 0, every product 1 and every digest `D_init`.
    pub fn start_words(&self) -> [Fq; CARRY] {
        Carry::<Fq>::start(&self.geometry, self.d_init()).words()
    }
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

/// `stateWords`: the IVC's state of a memory application, the digest of its application words
/// and its carry's words (`MemoryApp.blockBinding`).
pub fn state_digest<T: Word>(app: &[T], carry: &[T]) -> [T; 4] {
    digest_of(&[&text("ProtogaLattice/Nebula/v1/state"), app, carry])
}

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
/// (DR-033's item 7) and `steps = segments · N` at `n = 1`.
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
pub use prover_side::{HonestRun, MemoryStep, StepRecords};

#[cfg(feature = "prover")]
mod prover_side {
    use alloc::vec::Vec;
    use super::super::prover_side::{bit, difference, eta_challenges, fingerprint, increment, op_lanes, scan_lanes};
    use super::super::{Chain, MemoryError, OpSlot, ScanSlot, bits_word, chain_link, header, nat_bits, pack};
    use super::*;
    use crate::support::backend::{Reason, Secret, SecretVec};

    /// One step's records (Lean `StepRecords`), each slot as the bits of its lane: the ops lane
    /// (`opsLane`, `OpSlot.bits`), the IS and the FS lane (`scanLane`, `ScanSlot.bits`).
    pub struct StepRecords<T: Word> {
        ops: T::Words,
        initial: T::Words,
        final_: T::Words,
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
            Ok(StepRecords { ops: op_lanes::<T>(g, ops), initial: scan_lanes::<T>(g, initial), final_: scan_lanes::<T>(g, final_) })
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
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use super::super::{OpSlot, ScanSlot};

    #[test]
    fn segmented_claim_binds_the_carry_and_segment_count() {
        let geometry = MemoryGeometry { r: 1, mu: 1, w_ts: 3, b_ops: 1, b_scan: 2, n: 2, s_max: 2 };
        let plan = MemoryPlan::new(geometry, alloc::vec![0; 2], alloc::vec![0; 2]).unwrap();
        let ops = [OpSlot { pad: true, ..Default::default() }];
        let scan = [ScanSlot::default(); 2];
        let records = StepRecords::<Fq>::encode(&geometry, &ops, &scan, &scan).unwrap();
        let state = [Fq::ONE];
        let steps = [(); 2].map(|_| MemoryStep { records: &records, app_in: &state, app_out: &state, aux: &[] });
        let (mut run, z0) = HonestRun::<Fq>::start_with_state(&plan, &state);
        let first = run.segment(&steps, 1).unwrap();
        let second = run.segment(&steps, 1).unwrap();
        assert_eq!(&first[1][CARRY..2 * CARRY], &second[0][..CARRY]);

        let carry = run.carry();
        let zn = state_digest(&state, &carry);
        let claim = MemoryClaim { initial: &state, final_state: &state, final_words: &carry, segments: 2, final_ts: 0, final_root: plan.d_init() };
        assert_eq!(claim_checks(&plan, 1, 4, &z0, &zn, &claim), Ok(()));
        let shorter = MemoryClaim { segments: 1, ..claim };
        assert_eq!(claim_checks(&plan, 1, 4, &z0, &zn, &shorter), Err(ClaimReject::StepCount));
        assert_eq!(claim_checks(&plan, 1, 2, &z0, &zn, &shorter), Err(ClaimReject::SegIdx));

        let mut altered = carry;
        altered[0] = Fq::ONE;
        let forged = MemoryClaim { final_words: &altered, ..claim };
        assert_eq!(claim_checks(&plan, 1, 4, &z0, &zn, &forged), Err(ClaimReject::Final));
        let recomputed = state_digest(&state, &altered);
        assert_eq!(claim_checks(&plan, 1, 4, &z0, &recomputed, &forged), Err(ClaimReject::SegIdx));
    }
}
