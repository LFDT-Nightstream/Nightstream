//! # DR-037's whole-run memory check and DR-038's segments
//!
//! `paper/decisions/DR-037-whole-run-memory.md`, and Route A of
//! `paper/decisions/DR-038-incremental-memory.md`. Lean emits the step, close and segment close
//! blocks (`Implementation/Export/Circuits/MemoryRunVectors.lean`).

use pgl_arith::Fq;

use super::{AppShape, COPIES, Chain, MemoryGeometry, MemoryPlan, Word, digest_of, header, nat, text};

/// The run carry's words (Lean `runVector`'s 28).
const CARRY: usize = 28;

/// Lean `RunCarry`, `WholeRun.Carry` over DR-033's three copies of `F`.
#[derive(Clone)]
struct RunCarry<T> {
    idx: usize,
    ts: T,
    eta: [T; COPIES],
    read: [T; COPIES],
    write: [T; COPIES],
    proposed: [T; 8],
    seen_ops: [T; 4],
    segment: T,
    opening: [T; 4],
}

impl<T: Word> RunCarry<T> {
    /// `startCarry`, segment 0 opened from `D_init`.
    fn start(g: &MemoryGeometry, d_init: [Fq; 4]) -> RunCarry<T> {
        RunCarry::start_segment(g, 0, d_init.map(T::from_fq))
    }

    /// `Segmented.startCarry`: segment `k` opened from `root`.
    fn start_segment(g: &MemoryGeometry, k: u64, root: [T; 4]) -> RunCarry<T> {
        RunCarry {
            idx: 0,
            ts: T::zero(),
            eta: [T::zero(); COPIES],
            read: [T::one(); COPIES],
            write: [T::one(); COPIES],
            proposed: core::array::from_fn(|i| root[i % 4]),
            seen_ops: header(Chain::Ops, &g.plan_digest()).map(T::from_fq),
            segment: T::from_fq(Fq::reduce(k)),
            opening: root,
        }
    }

    /// `runVector`.
    fn words(&self) -> [T; CARRY] {
        let mut v = [T::zero(); CARRY];
        v[0] = T::from_fq(nat(self.idx));
        v[1] = self.ts;
        v[2..5].copy_from_slice(&self.eta);
        v[5..8].copy_from_slice(&self.read);
        v[8..11].copy_from_slice(&self.write);
        v[11..19].copy_from_slice(&self.proposed);
        v[19..23].copy_from_slice(&self.seen_ops);
        v[23] = self.segment;
        v[24..].copy_from_slice(&self.opening);
        v
    }
}

impl MemoryPlan {
    /// `runVector (startCarry (context plan))`.
    pub fn run_start_words(&self) -> [Fq; CARRY] {
        RunCarry::<Fq>::start(&self.geometry, self.d_init()).words()
    }
}

/// `runStateWords`: the IVC's state of a whole-run step, the digest of its application words and
/// its 28 carry words.
pub fn run_state_digest<T: Word>(app: &[T], carry: &[T]) -> [T; 4] {
    digest_of(&[&text("ProtogaLattice/Nebula/v1/run"), app, carry])
}

/// `claimWords app ts root init`: the close's output, the digest of the final application words,
/// the final timestamp's word, the final memory root and the initial memory root. A verifier
/// passes the plan's `D_init` as `init`.
pub fn claim_digest<T: Word>(app: &[T], ts: T, root: &[T; 4], init: &[T; 4]) -> [T; 4] {
    digest_of(&[&text("ProtogaLattice/Nebula/v1/claim"), app, &[ts], root, init])
}

/// Lean `RunWords`. The carry in is words 0 to 27 and the carry out words 28 to 55.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunWords {
    geometry: MemoryGeometry,
}

impl RunWords {
    pub fn new(geometry: MemoryGeometry) -> RunWords {
        RunWords { geometry }
    }

    /// `RunWords.op p j 0`: operation slot `j`'s first word, its lane bits then its difference
    /// bits.
    pub fn op(&self, j: usize) -> usize {
        73 + j * self.geometry.op_words()
    }

    /// `RunWords.tsBits p 0`.
    pub fn ts_bits(&self) -> usize {
        self.op(self.geometry.b_ops)
    }

    /// `RunWords.opsProducts p j 0`: slot `j`'s six running products, copy `c` of pair `pair` at
    /// `3 · pair + c`.
    pub fn ops_products(&self, j: usize) -> usize {
        self.ts_bits() + self.geometry.w_ts + 6 * j
    }

    /// `RunWords.cnt p j`.
    pub fn cnt(&self, j: usize) -> usize {
        self.ops_products(self.geometry.b_ops) + j
    }

    /// `RunWords.start p 0 0`: the read and write products after the open arm, copy `c` of product
    /// `s` at `3 s + c`.
    pub fn start(&self) -> usize {
        self.cnt(self.geometry.b_ops)
    }

    /// `RunWords.gatedWt p j`.
    pub fn gated_wt(&self, j: usize) -> usize {
        self.start() + 2 * COPIES + j
    }

    /// `RunWords.memoryCount`. The application's input, output and private words follow them.
    pub fn memory_count(&self) -> usize {
        self.gated_wt(self.geometry.b_ops)
    }

    /// `RunWords.count`.
    pub fn count(&self, app: AppShape) -> usize {
        self.memory_count() + 2 * app.width + app.aux
    }

    /// `RunWords.chainCount p a n`.
    pub fn chain_count(&self, app: AppShape, n: usize) -> usize {
        let step = self.count(app);
        step + n.saturating_sub(1) * (step - CARRY - app.width)
    }

    /// `RunWords.chained p a n k w`: step `k`'s word `w` in the block of `n` steps.
    pub fn chained(&self, app: AppShape, n: usize, k: usize, w: usize) -> usize {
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

/// Lean `CloseWords`. The final carry is words 0 to 27. Slot `g` of a scan is slot `g mod B_scan`
/// of chunk `g / B_scan`, so its global index is `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloseWords {
    geometry: MemoryGeometry,
}

impl CloseWords {
    pub fn new(geometry: MemoryGeometry) -> CloseWords {
        CloseWords { geometry }
    }

    /// `CloseWords.slots`.
    pub fn slots(&self) -> usize {
        self.geometry.n * self.geometry.b_scan
    }

    /// `CloseWords.slot p s g`: the first word of slot `g` of scan `s`, `0` the IS and `1` the FS.
    pub fn slot(&self, s: usize, g: usize) -> usize {
        CARRY + (s * self.slots() + g) * self.geometry.scan_width()
    }

    /// `CloseWords.product p c g`: copy `c` of the running products after slot `g`, the IS's for
    /// `c < 3` and then the FS's.
    pub fn product(&self, c: usize, g: usize) -> usize {
        self.slot(2, 0) + c * self.slots() + g
    }

    /// `CloseWords.seen p k i`: word `i` of the chain digests after chunk `k`, the IS's for `i < 4`
    /// and then the FS's.
    pub fn seen(&self, k: usize, i: usize) -> usize {
        self.product(2 * COPIES, 0) + 8 * k + i
    }

    /// `CloseWords.memoryCount`. The final application words follow them.
    pub fn memory_count(&self) -> usize {
        self.seen(self.geometry.n, 0)
    }

    /// `CloseWords.count p width`.
    pub fn count(&self, width: usize) -> usize {
        self.memory_count() + width
    }
}

/// Lean `SegmentWords`: DR-038's segment close words. DR-037's close words come first, then the
/// handoff chain digests after each chunk, the bits of `idx − 1` and the bits of `S_max · N − idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentWords {
    close: CloseWords,
}

impl SegmentWords {
    pub fn new(geometry: MemoryGeometry) -> SegmentWords {
        SegmentWords { close: CloseWords::new(geometry) }
    }

    /// `SegmentWords.handoff p width k i`: word `i` of the handoff chain digest after chunk `k`.
    pub fn handoff(&self, width: usize, k: usize, i: usize) -> usize {
        self.close.count(width) + 4 * k + i
    }

    /// `SegmentWords.low p width j`: bit `j` of `idx − 1`.
    pub fn low(&self, width: usize, j: usize) -> usize {
        self.handoff(width, self.close.geometry.n, 0) + j
    }

    /// `SegmentWords.high p width j`: bit `j` of `S_max · N − idx`.
    pub fn high(&self, width: usize, j: usize) -> usize {
        self.low(width, self.close.geometry.w_ts) + j
    }

    /// `SegmentWords.count p width`.
    pub fn count(&self, width: usize) -> usize {
        self.high(width, self.close.geometry.w_ts)
    }
}

/// One IVC run's statement, as its verifier holds it after verifying the run: its steps and its
/// first and last states, each a digest (`Block Q 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IvcRun {
    pub steps: u32,
    pub z0: [Fq; 4],
    pub zn: [Fq; 4],
}

/// What a whole memory run claims beside its two IVC runs (Lean `WholeRun.Statement` without its
/// steps).
#[derive(Clone, Copy, Debug)]
pub struct WholeRunClaim<'a> {
    pub initial: &'a [Fq],
    pub final_state: &'a [Fq],
    pub final_ts: Fq,
    pub final_root: [Fq; 4],
}

/// The first of [`whole_run_checks`] that failed, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WholeRunReject {
    /// The step run's `K` IVC steps of `n` Nebula steps are not 1 to `S_max · N` Nebula steps
    /// (`WholeRun.Accepts.stepsRange`).
    Steps,
    /// The step run's `z_0` is not the run state digest of the initial state and the start carry.
    Start,
    /// The close run has not exactly one step.
    CloseSteps,
    /// The close run's `z_0` is not the step run's `z_n`.
    Link,
    /// The close run's `z_n` is not the claim digest of the final state, timestamp and root and the
    /// plan's `D_init`.
    Claim,
}

/// DR-037's checks on a whole memory run beside the IVC's verification of its two runs: the step
/// run of `K` IVC steps of the step block of `n` Nebula steps under `plan`, and the close block's
/// run. For `n = N` they are the public hypotheses of Lean's `CloseBlock.v1Lane_sound`, `start`,
/// `runs` and `claim`, with the close as its own one-step run whose input is the step run's
/// output. The verifier computes `D_init` and the start carry from `plan`, so a caller supplies
/// no digest of its own.
pub fn whole_run_checks(plan: &MemoryPlan, n: usize, run: &IvcRun, close: &IvcRun, claim: &WholeRunClaim<'_>) -> Result<(), WholeRunReject> {
    let g = &plan.geometry;
    let d_init = plan.d_init();
    let start = RunCarry::<Fq>::start(g, d_init).words();
    let checks = [
        ((1..=g.s_max as u128 * g.n as u128).contains(&(u128::from(run.steps) * n as u128)), WholeRunReject::Steps),
        (run.z0 == run_state_digest(claim.initial, &start), WholeRunReject::Start),
        (close.steps == 1, WholeRunReject::CloseSteps),
        (close.z0 == run.zn, WholeRunReject::Link),
        (close.zn == claim_digest(claim.final_state, claim.final_ts, &claim.final_root, &d_init), WholeRunReject::Claim),
    ];
    match checks.into_iter().find(|&(holds, _)| !holds) {
        Some((_, why)) => Err(why),
        None => Ok(()),
    }
}

/// What a chain of DR-038's segments claims beside its IVC chain: the initial and final application
/// words, the number of segments and the final handoff root, the root of the memory after the last
/// segment with every stamp zero.
#[derive(Clone, Copy, Debug)]
pub struct SegmentedClaim<'a> {
    pub initial: &'a [Fq],
    pub final_state: &'a [Fq],
    pub segments: u64,
    pub final_root: [Fq; 4],
}

/// The first of [`segmented_checks`] that failed, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SegmentedReject {
    /// The chain claims no segment, or `q` or more.
    Segments,
    /// The chain's `z_0` is not the run state digest of the initial state and segment 0's start
    /// carry from `D_init`.
    Start,
    /// The chain's `z_n` is not the run state digest of the final state and the start carry of the
    /// segment after the last from the final root.
    End,
}

/// DR-038's checks on a chain of segments beside the IVC's verification of its chain: its first
/// state opens segment 0 from the plan's `D_init`, and its last state is the start carry of segment
/// `segments` from the claimed final root, so the chain ends on a segment close. The step block
/// keeps the segment index and opening root of its carry, and only the segment close changes them
/// (`SegmentClose.block_refines`). The verifier computes `D_init` and both start carries itself.
pub fn segmented_checks(plan: &MemoryPlan, z0: &[Fq; 4], zn: &[Fq; 4], claim: &SegmentedClaim<'_>) -> Result<(), SegmentedReject> {
    let g = &plan.geometry;
    let start = RunCarry::<Fq>::start(g, plan.d_init()).words();
    let end = RunCarry::<Fq>::start_segment(g, claim.segments, claim.final_root).words();
    let checks = [
        (claim.segments != 0 && claim.segments < pgl_arith::Q, SegmentedReject::Segments),
        (*z0 == run_state_digest(claim.initial, &start), SegmentedReject::Start),
        (*zn == run_state_digest(claim.final_state, &end), SegmentedReject::End),
    ];
    match checks.into_iter().find(|&(holds, _)| !holds) {
        Some((_, why)) => Err(why),
        None => Ok(()),
    }
}

#[cfg(feature = "prover")]
pub use prover_side::{FinalScan, OpRecords, RunPublic, RunStep, RunWitness, SegmentRun, SegmentWitness};

#[cfg(feature = "prover")]
mod prover_side {
    use alloc::vec::Vec;

    use super::super::prover_side::{bit, difference, eta_challenges, fingerprint, increment, op_lanes, scan_lanes};
    use super::super::{MemoryError, OpSlot, ScanSlot, bits_word, chain_link, pack};
    use super::*;
    use crate::support::backend::{Reason, Secret};

    const CARRY_OUT: usize = 28;
    const PROPOSAL: usize = 56;
    const IS_OPEN: usize = 64;
    const OPEN_INVERSE: usize = 65;
    const ETA_FRESH: usize = 66;
    const SEEN_PREV: usize = 69;

    /// One step's operation slots as the bits of their lanes (Lean `opsLane`).
    pub struct OpRecords<T: Word> {
        lanes: T::Words,
    }

    impl<T: Word> OpRecords<T> {
        /// The geometry's `b_ops` slots are required (`OpsRows.length`).
        pub fn encode(g: &MemoryGeometry, ops: &[OpSlot]) -> Result<OpRecords<T>, MemoryError> {
            if ops.len() != g.b_ops {
                return Err(MemoryError::Records);
            }
            Ok(OpRecords { lanes: op_lanes::<T>(g, ops) })
        }
    }

    /// The memory after the run's last step, the close's FS scan: the cells in their global order,
    /// so chunk `k` holds cells `k · B_scan` to `k · B_scan + B_scan − 1` (`scansOf`).
    pub struct FinalScan<T: Word> {
        lanes: T::Words,
    }

    impl<T: Word> FinalScan<T> {
        /// The geometry's `N · B_scan` cells are required (`Scan.Shaped`).
        pub fn encode(g: &MemoryGeometry, cells: &[ScanSlot]) -> Result<FinalScan<T>, MemoryError> {
            if cells.len() != g.n * g.b_scan {
                return Err(MemoryError::Records);
            }
            Ok(FinalScan { lanes: scan_lanes::<T>(g, cells) })
        }
    }

    /// One step of the whole run (Lean `RunHonest.witness`'s inputs past the carry).
    pub struct RunStep<'a, T: Word> {
        pub ops: &'a OpRecords<T>,
        pub app_in: &'a [T],
        pub app_out: &'a [T],
        pub aux: &'a [T],
    }

    /// The honest witness of a whole run of `K · n` steps (Lean `RunBlock.run_complete`,
    /// `CloseBlock.block_complete`).
    pub struct RunWitness<T: Word> {
        /// Each step block's words, `n` chained steps an IVC step (`RunBlock.assemble`).
        pub blocks: Vec<T::Words>,
        /// The close's words (`CloseBlock.honestWords`), its one IVC step.
        pub close: T::Words,
        /// The step run's `K + 1` states: block `b` runs from `states[b]` to `states[b + 1]`, and
        /// the close starts at the last.
        pub states: Vec<[T; 4]>,
        /// The close's output, the claim digest (`CloseBlock.claimState`).
        pub claim_state: [T; 4],
        /// The claim's final timestamp's word and final memory root.
        pub final_ts: T,
        pub final_root: [T; 4],
    }

    /// A whole run's public data, which [`whole_run_checks`] reads.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct RunPublic {
        pub states: Vec<[Fq; 4]>,
        pub claim_state: [Fq; 4],
        pub final_ts: Fq,
        pub final_root: [Fq; 4],
    }

    /// One segment of a chain of DR-038's segments: its steps in order and the memory after its last
    /// step, with stamps counted from the segment's first step.
    pub struct SegmentRun<'a, T: Word> {
        pub steps: &'a [RunStep<'a, T>],
        pub final_memory: &'a FinalScan<T>,
    }

    /// The honest witness of one segment of a chain (Lean `RunHonest.witness`,
    /// `SegmentClose.honestWords`).
    pub struct SegmentWitness<T: Word> {
        /// Each step block's words, `n` chained steps an IVC step (`RunBlock.assemble`).
        pub blocks: Vec<T::Words>,
        /// The segment close's words (`SegmentClose.honestWords`), its one IVC step.
        pub close: T::Words,
        /// The segment's `K + 1` states: block `b` runs from `states[b]` to `states[b + 1]`, and
        /// the segment close starts at the last.
        pub states: Vec<[T; 4]>,
        /// The segment close's output: the run state digest of the last application words and the
        /// next segment's start carry (`SegmentClose.nextState`).
        pub next_state: [T; 4],
        /// The handoff root: the root of the memory after the segment with every stamp zero
        /// (`Segmented.handoffRoot`).
        pub handoff_root: [T; 4],
    }

    struct Segment<T: Word> {
        blocks: Vec<T::Words>,
        states: Vec<[T; 4]>,
        carry: RunCarry<T>,
        close: T::Words,
        initial_root: [T; 4],
        app: AppShape,
    }

    /// `RunHonest.witness` and `CloseBlock.honestWords` from `start` over the scan `initial`.
    fn segment<T: Word>(plan: &MemoryPlan, start: RunCarry<T>, initial: &[T], steps: &[RunStep<'_, T>], final_memory: &FinalScan<T>, n: usize) -> Result<Segment<T>, MemoryError> {
        let g = plan.geometry;
        let total = steps.len();
        if n == 0 || total == 0 || !total.is_multiple_of(n) || total > g.s_max * g.n {
            return Err(MemoryError::RunSteps { got: total, n });
        }
        let app = AppShape { width: steps[0].app_in.len(), aux: steps[0].aux.len() };
        for st in steps {
            if st.ops.lanes.len() != g.b_ops * g.op_width() {
                return Err(MemoryError::Records);
            }
            if (st.app_in.len(), st.app_out.len(), st.aux.len()) != (app.width, app.width, app.aux) {
                return Err(MemoryError::App);
            }
        }
        let close_words = CloseWords::new(g);
        let cells = close_words.slots();
        if final_memory.lanes.len() != cells * g.scan_width() || initial.len() != cells * g.scan_width() {
            return Err(MemoryError::Records);
        }
        let pd = g.plan_digest();

        let mut ops_links = T::zeros(4 * total);
        let mut digest = start.seen_ops;
        for (j, (st, link)) in steps.iter().zip(ops_links.as_chunks_mut::<4>().0).enumerate() {
            digest = chain_link(Chain::Ops, j, &digest, &pack(&st.ops.lanes));
            *link = digest;
        }
        let final_links = chain_links(&g, &final_memory.lanes);
        let initial_links = chain_links(&g, initial);
        let (ops_root, final_root) = (root(&ops_links), root(&final_links));
        let proposal: [T; 8] = core::array::from_fn(|i| if i < 4 { ops_root[i] } else { final_root[i - 4] });

        let words = RunWords::new(g);
        let mut carry = start;
        let mut ts_bits = T::zeros(g.w_ts);
        let mut blocks = Vec::with_capacity(total / n);
        let mut states = Vec::with_capacity(total / n + 1);
        states.push(run_state_digest(steps[0].app_in, &carry.words()));
        for (block_steps, links) in steps.chunks(n).zip(ops_links.as_chunks::<4>().0.chunks(n)) {
            let mut block = T::zeros(words.chain_count(app, n));
            for (k, (st, link)) in block_steps.iter().zip(links).enumerate() {
                let (step_words, next) = step(&g, &pd, &proposal, &carry, st, link, &mut ts_bits);
                for (w, &x) in step_words.iter().enumerate() {
                    block[words.chained(app, n, k, w)] = x;
                }
                carry = next;
            }
            states.push(run_state_digest(block_steps[n - 1].app_out, &carry.words()));
            blocks.push(block);
        }

        let mut close = T::zeros(close_words.count(app.width));
        close[..CARRY].copy_from_slice(&carry.words());
        for (s, lanes) in [initial, &final_memory.lanes[..]].into_iter().enumerate() {
            close[close_words.slot(s, 0)..][..lanes.len()].copy_from_slice(lanes);
            let mut products = [T::one(); COPIES];
            for (slot, lane) in lanes.chunks(g.scan_width()).enumerate() {
                let (value, stamp) = (bits_word(&lane[..32]), bits_word(&lane[32..]));
                for (copy, p) in products.iter_mut().enumerate() {
                    *p = *p * fingerprint(&g, carry.eta[copy], stamp, T::from_fq(nat(slot)), value);
                    close[close_words.product(COPIES * s + copy, slot)] = *p;
                }
            }
        }
        for (k, (is, fs)) in initial_links.as_chunks::<4>().0.iter().zip(final_links.as_chunks::<4>().0).enumerate() {
            for i in 0..4 {
                close[close_words.seen(k, i)] = is[i];
                close[close_words.seen(k, 4 + i)] = fs[i];
            }
        }
        close[close_words.memory_count()..].copy_from_slice(steps[total - 1].app_out);
        Ok(Segment { blocks, states, carry, close, initial_root: root(&initial_links), app })
    }

    impl<T: Word> RunWitness<T> {
        /// The honest prover of a whole run under `plan` (Lean `RunHonest.witness`,
        /// `CloseBlock.honestWords`): its steps in order, at least one and at most `S_max · N`,
        /// in blocks of `n`, and the memory after its last step. The proposal is the ops root of
        /// every step's slots and the FS root of `final_memory` (`honestProposal`). Refused when
        /// blocks of `n` do not tile the steps, when a step's slots or the final memory are not the
        /// geometry's, or when a step's states are not the first step's shape.
        pub fn honest(plan: &MemoryPlan, steps: &[RunStep<'_, T>], final_memory: &FinalScan<T>, n: usize) -> Result<RunWitness<T>, MemoryError> {
            let g = plan.geometry;
            let initial = initial_lanes::<T>(plan);
            let Segment { blocks, states, carry, close, initial_root, app: _ } = segment(plan, RunCarry::start(&g, plan.d_init()), &initial, steps, final_memory, n)?;
            let fs_root: [T; 4] = core::array::from_fn(|i| carry.proposed[4 + i]);
            Ok(RunWitness {
                blocks,
                close,
                states,
                claim_state: claim_digest(steps[steps.len() - 1].app_out, carry.ts, &fs_root, &initial_root),
                final_ts: carry.ts,
                final_root: fs_root,
            })
        }
    }

    impl<T: Word> SegmentWitness<T> {
        /// The honest prover of a chain of DR-038's segments under `plan` (Lean `RunHonest.witness`,
        /// `SegmentClose.honestWords`). Segment 0 opens from the plan's images and `D_init`, and
        /// segment `k + 1` from the memory after segment `k` with every stamp zero, at segment
        /// `k`'s handoff root. Each segment is refused as [`RunWitness::honest`] refuses a run; the
        /// next segment's first application words must be the last ones of the segment before.
        pub fn honest_chain(plan: &MemoryPlan, segments: &[SegmentRun<'_, T>], n: usize) -> Result<Vec<SegmentWitness<T>>, MemoryError> {
            let g = plan.geometry;
            let seg_words = SegmentWords::new(g);
            let mut initial = initial_lanes::<T>(plan);
            let mut opening = plan.d_init().map(T::from_fq);
            let mut out = Vec::with_capacity(segments.len());
            for (k, run) in (0u64..).zip(segments) {
                let Segment { blocks, states, carry, mut close, initial_root: _, app } = segment(plan, RunCarry::start_segment(&g, k, opening), &initial, run.steps, run.final_memory, n)?;
                let mut handoff = run.final_memory.lanes.clone();
                for lane in handoff.chunks_mut(g.scan_width()) {
                    lane[32..].fill(T::zero());
                }
                let handoff_links = chain_links(&g, &handoff);
                let handoff_root = root(&handoff_links);
                let width = app.width;
                let mut words = T::zeros(seg_words.count(width));
                words[..close.len()].copy_from_slice(&close);
                words[seg_words.handoff(width, 0, 0)..][..handoff_links.len()].copy_from_slice(&handoff_links);
                let (low, high) = (carry.idx - 1, g.s_max * g.n - carry.idx);
                for j in 0..g.w_ts {
                    words[seg_words.low(width, j)] = bit((low >> j) & 1 == 1);
                    words[seg_words.high(width, j)] = bit((high >> j) & 1 == 1);
                }
                close = words;
                let last = run.steps[run.steps.len() - 1].app_out;
                let next_state = run_state_digest(last, &RunCarry::start_segment(&g, k + 1, handoff_root).words());
                out.push(SegmentWitness { blocks, close, states, next_state, handoff_root });
                initial = handoff;
                opening = handoff_root;
            }
            Ok(out)
        }
    }

    /// The plan's images as the initial scan's lanes, every stamp zero (`Plan.initialScan`).
    fn initial_lanes<T: Word>(plan: &MemoryPlan) -> T::Words {
        let cells = CloseWords::new(plan.geometry).slots();
        let initial: Vec<ScanSlot> = (0..cells).map(|c| ScanSlot { value: u64::from(plan.cell(c)), stamp: 0 }).collect();
        let lanes = scan_lanes::<Fq>(&plan.geometry, &initial);
        let mut out = T::zeros(lanes.len());
        for (o, &x) in out.iter_mut().zip(lanes.iter()) {
            *o = T::from_fq(x);
        }
        out
    }

    impl RunWitness<Secret<Fq>> {
        pub fn public(&self) -> RunPublic {
            let state = |z: &[Secret<Fq>; 4]| z.map(|w| w.declassify(Reason::NextState));
            let claim = |w: Secret<Fq>| w.declassify(Reason::RunClaim);
            RunPublic { states: self.states.iter().map(state).collect(), claim_state: state(&self.claim_state), final_ts: claim(self.final_ts), final_root: self.final_root.map(claim) }
        }
    }

    fn root<T: Copy>(links: &[T]) -> [T; 4] {
        core::array::from_fn(|i| links[links.len() - 4 + i])
    }

    /// `chainRoot hash .mem (planDigest p)`'s digests after each chunk (`CloseBlock.honestSeen`).
    fn chain_links<T: Word>(g: &MemoryGeometry, lanes: &[T]) -> T::Words {
        let chunk = g.b_scan * g.scan_width();
        let mut links = T::zeros(4 * lanes.len() / chunk);
        let mut digest = header(Chain::Mem, &g.plan_digest()).map(T::from_fq);
        for (k, (lanes, link)) in lanes.chunks(chunk).zip(links.as_chunks_mut::<4>().0).enumerate() {
            digest = chain_link(Chain::Mem, k, &digest, &pack(lanes));
            *link = digest;
        }
        links
    }

    /// `RunHonest.witness` in the `RunWords` layout: the open arm (`RunHonest.opened`), the
    /// operation slots (`Honest.opsAfter`) and `advance`'s carry.
    fn step<T: Word>(g: &MemoryGeometry, pd: &[Fq; 4], proposal: &[T; 8], c: &RunCarry<T>, st: &RunStep<'_, T>, link: &[T; 4], ts_bits: &mut [T]) -> (T::Words, RunCarry<T>) {
        let words = RunWords::new(*g);
        let (ow, aw) = (g.op_width(), g.addr_width());
        let fresh = eta_challenges(pd, c.segment, proposal, &c.opening);
        let opens = c.idx == 0;
        let mut s = c.clone();
        if opens {
            s.eta = fresh;
            s.read = [T::one(); COPIES];
            s.write = [T::one(); COPIES];
            s.proposed = *proposal;
            s.seen_ops = header(Chain::Ops, pd).map(T::from_fq);
        }
        let app = AppShape { width: st.app_in.len(), aux: st.aux.len() };
        let mut w = T::zeros(words.count(app));
        let (mut cnt, mut read, mut write) = (T::zero(), s.read, s.write);
        for j in 0..g.b_ops {
            let lane = &st.ops.lanes[j * ow..][..ow];
            let at = words.op(j);
            w[at..at + ow].copy_from_slice(lane);
            let active = T::one() - lane[0];
            cnt = cnt + active;
            w[words.cnt(j)] = cnt;
            increment(ts_bits, active);
            let rt_bits = &lane[3 + aw + 64..];
            difference(ts_bits, rt_bits, &mut w[at + ow..at + ow + g.w_ts]);
            let index = bits_word(&lane[3..3 + aw]) + lane[2] * nat(g.rom_size());
            let (rt, gated) = (bits_word(rt_bits), active * (c.ts + cnt));
            w[words.gated_wt(j)] = gated;
            let (vr, vw) = (bits_word(&lane[3 + aw..3 + aw + 32]), bits_word(&lane[3 + aw + 32..3 + aw + 64]));
            for copy in 0..COPIES {
                read[copy] = read[copy] * fingerprint(g, s.eta[copy], rt, index, vr);
                write[copy] = write[copy] * fingerprint(g, s.eta[copy], gated, index, vw);
                w[words.ops_products(j) + copy] = read[copy];
                w[words.ops_products(j) + COPIES + copy] = write[copy];
            }
        }
        let d = RunCarry { idx: s.idx + 1, ts: c.ts + cnt, eta: s.eta, read, write, proposed: s.proposed, seen_ops: *link, segment: c.segment, opening: c.opening };

        w[..CARRY].copy_from_slice(&c.words());
        w[CARRY_OUT..][..CARRY].copy_from_slice(&d.words());
        w[PROPOSAL..][..8].copy_from_slice(proposal);
        w[IS_OPEN] = bit(opens);
        w[OPEN_INVERSE] = T::from_fq(nat(c.idx).inv());
        w[ETA_FRESH..][..COPIES].copy_from_slice(&fresh);
        w[SEEN_PREV..][..4].copy_from_slice(&s.seen_ops);
        w[words.ts_bits()..][..g.w_ts].copy_from_slice(ts_bits);
        w[words.start()..][..COPIES].copy_from_slice(&s.read);
        w[words.start() + COPIES..][..COPIES].copy_from_slice(&s.write);
        for (o, &x) in w[words.memory_count()..].iter_mut().zip(st.app_in.iter().chain(st.app_out).chain(st.aux)) {
            *o = x;
        }
        (w, d)
    }
}
