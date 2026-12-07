//! # A Starstream run joined to DR-029's memory block on the IVC on the lane cube, a block of `n`
//! Nebula steps a step, and a transaction of such runs (DR-030, units H7b1, H7b2, H7c, F1, F2, F3
//! and F3b; DR-033, item 7)
//!
//! [`live::CreateContext`] proves a live transaction from typed segments. It reuses the circuit
//! setups for each WASM size and the interleaving, and the Akita key for joint and standalone
//! compression. [`live::CreateVerifier`] checks the proof with trusted local circuits and the
//! ledger's program images and initial states.
//!
//! For exported fixtures, [`run_segments`] locates each run's segments and [`Segment::read`]
//! reads them (`export/FORMAT.md`). Both input paths use [`Block::new`] to convert the application
//! rows into rows `a·b + s^7 = c` and join one copy per Nebula step to Lean's memory block of
//! `n` steps (`JoinedBlock`, Lean's `MemoryApp.joined`), so one IVC step proves `n` Nebula steps and
//! a run's blocks are its IVC's steps in order. The block is a segment's `N` steps, one IVC step a
//! segment (DR-033's item 7), at Micro, Small and the interleaving, and one step at Medium and
//! Large, whose segment's block does not fit `2^19`, so their segment of `N` is `N` IVC steps.
//! Its columns lie on lanes: the memory block's on Lean's spans, then each
//! bit and each value that is a bit by meaning on one lane, and every other column, a field value,
//! on 41 lanes in balanced ternary digits, the lanes packed in column order 64 to a ring element
//! (DR-033, item 4). The joined
//! block attaches to Lean's `F'` on the lane cube with `LaneAssembly::new`. The step's private
//! inputs are the memory block's words, which our honest prover writes from the export's memory
//! trace ([`Segment::memory_words`]), each block's from the carry the block before it ends at,
//! then each Nebula step's application words. The IVC's state is the digest of the application's
//! state words and the memory's carry, so `z_0` is that of `app_in` and the start carry, each
//! block's `z_{k+1}` that of its last `app_out` and its carry out, the next block's `z_k`, and a
//! run's claim gives its final state, the carry's words after the last segment, its `S` segments,
//! timestamp and memory root, checked at the block's `n`. The root is our carry's, not SuperNeo's, whose tags
//! differ (`tests/segments.rs::prove_run`):
//!
//! ```ignore
//! let dirs = run_segments(run_dir)?;
//! let first = Segment::read(&dirs[0])?;
//! let block = Block::new(&first)?;
//! let joined = block.join(memory, n)?;
//! let spans = joined.spans(block.spans());
//! let assembly = LaneAssembly::new(fprime, joined, &spans)?;
//! let plan = first.plan()?;
//! let z0 = state_digest(&app_in, &plan.start_words());
//! let key = LaneIvcKey::new(assembly.clone(), seed);
//! let setup = key.prover_setup();
//! let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0)?;
//! let mut run = HonestRun::<Secret<Fq>>::start(&plan);
//! let mut previous: Option<Segment> = None;
//! for dir in &dirs {
//!     let segment = Segment::read(dir)?;
//!     if let Some(p) = &previous { segment.follows(p)?; }
//!     for (b, words) in segment.memory_words(&mut run, n)?.iter().enumerate() {
//!         ivc.step(&block.private_inputs(&segment, b * n..(b + 1) * n, words))?;
//!     }
//!     previous = Some(segment);
//! }
//! let final_words = run.final_words();
//! let (steps, zn) = (ivc.steps(), ivc.state().to_vec());
//! let proof = ivc.finish()?.expect("a step").to_bytes();
//! // The verifier: the IVC's proof, then the memory's claim of the run's segments.
//! verify_lane_ivc(&key, steps, &z0, &zn, Some(&proof))?;
//! let root = [final_words[38], final_words[39], final_words[40], final_words[41]];
//! let claim = MemoryClaim { initial: &app_in, final_state: &app_out, final_words: &final_words, segments: dirs.len() as u64, final_ts, final_root: root };
//! claim_checks(&plan, n, steps.into(), &z0, &zn, &claim)?;
//! ```
//!
//! A transaction is its WASM runs and its interleaving run, each proved so, of one segment or
//! several ([`transaction`]). [`prove_transaction`] compresses them in one argument, and
//! [`verify_transaction`] checks each run's claim, Starstream's checks across the runs, the WASM
//! runs' final `comm_chain` words in the transaction commitment that the interleaving's IO words
//! must be ([`transaction_commitment`]), and then the argument (`tests/segments.rs::transaction`
//! and `counter_transaction`):
//!
//! ```ignore
//! let tx = Transaction::read(&export.join("transaction.json"))?;
//! let proof = prove_transaction(&prover, &[(&small, &coord), (&small, &utxo)], (&il, &interleaving))?;
//! let runs = TransactionRuns { wasm: vec![(Coroutine::Coord(1), coord_run), (Coroutine::Utxo(0), utxo_run)], interleaving: il_run };
//! verify_transaction(&pinned, &tx.statement, &runs, &proof)?;
//! ```
//!
//! What it is not:
//!
//! - **The rows are not proved.** Lean's assembly, its fit and the IVC's knowledge soundness hold
//!   on the block's span layout at every `ℓz` (`v1_laneAssembleCells`, `v1Lane_knowledgeSound`),
//!   and `pgl/pp` holds the layout's words. A WASM block's joined CCS has `ℓz = 22` at every size
//!   and the interleaving segment's `ℓz = 21`, and Lean's package, emitted at `ℓz = 17`
//!   and widened to them, is `F'` there (`v1LaneAlone_eq_padCols`).
//!   Completeness takes that every lane column holds −1, 0 or 1 (`Block.FitsSpans`), which the
//!   converter's bit checks and declared booleans give but no theorem states. No Lean theorem
//!   states that the rewritten rows mean SuperNeo's, though each is a `Row` builder of
//!   `Implementation/Circuits/Rows/Rows.lean` with its meaning lemma (the table in [`convert`]).
//! - **Every geometry.** Every phase of SuperNeo's memory step is replaced by DR-029's memory
//!   block, whose rows bind the operation slots' words the application reads and its state words
//!   into `z` (unit H7b2 U6). A Micro or a Small WASM segment proves as one step of the IVC (units
//!   U7 and F3), and the interleaving segment's 8 Nebula steps as one step too, on Lean's block of
//!   the 8 steps chained (DR-033's item 7). Lean's blocks of a Medium segment's 2 Nebula steps and
//!   a Large segment's 4 do not fit v1's `2^19` ring elements with `F'` and the segment's rows, so
//!   a Medium or Large segment proves a Nebula step an IVC step, on Lean's block of one step,
//!   416,900 and 417,655 elements joined (computed by the assembly, unit F3b,
//!   `tests/segments.rs`, `wasm_medium` and `wasm_large`).
//! - **Six transactions.** The export holds the ledger test's create transaction whole, its
//!   runs one segment each, the spend's interleaving, and four transactions that the export's
//!   patch adds: the counter transaction, whose runs are of three, three and two segments (unit
//!   F2), and one at each of Micro, Medium and Large (unit F3), whose `Coord(1)` is of three Micro
//!   segments, one Medium and one Large. All five prove whole. Starstream's checks across the runs are the
//!   application's and stay in Rust ([`transaction`]); its width-12 Poseidon2 and its record
//!   layout are ported from its code and checked against its commitments, not proved.

pub mod convert;
pub mod export;
pub mod live;
pub mod transaction;

pub use convert::{Block, ConvertError, Stats};
pub use export::{Form, R1csRow, ReadError, RunEntry, Segment, Statement, StepTrace, Transaction, run_segments};
pub use live::{Fq, MemoryGeometry, MemoryPlan, OpSlot, ScanSlot};
pub use transaction::{Coroutine, EntryCall, InputUtxo, OutputUtxo, TransactionReject, TransactionRun, TransactionRuns, TransactionStatement, prove_transaction, transaction_commitment, verify_transaction};
