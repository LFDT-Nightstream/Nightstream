//! # A Starstream run as DR-037's whole memory run on the IVC on the lane cube, and a transaction
//! of such runs (DR-030, units H7b1, H7b2, H7c, F1, F2, F3 and F3b; DR-033, item 7; DR-037)
//!
//! [`live::CreateContext`] proves a live transaction from typed runs. It reuses the circuit setups
//! for each WASM size and the interleaving, and the Akita key for joint and standalone compression.
//! [`live::CreateVerifier`] checks the proof with trusted local circuits and the ledger's program
//! images and initial states.
//!
//! For exported fixtures, [`Run::read`] reads a run's export (`export/FORMAT.md`). Both input paths
//! use [`Block::new`] to convert the application rows into rows `a·b + s^7 = c` and join one copy a
//! step to Lean's whole-run step block of `n` steps (`JoinedBlock`, Lean's `RunBlock.joined`), so one
//! IVC step proves `n` steps and a run's blocks are its step run's IVC steps in order. The block is
//! one step for every WASM size and 8 for the interleaving (DR-037, "Layout"). Its columns lie on
//! lanes: the step block's on Lean's spans, then each bit and each value that is a bit by meaning on
//! one lane, and every other column, a field value, on 41 lanes in balanced ternary digits, the
//! lanes packed in column order 64 to a ring element (DR-033, item 4). The joined block and the close
//! block each attach to Lean's `F'` on the lane cube with `LaneAssembly::new`, two IVC keys a run.
//!
//! The step's private inputs are the step block's words, which our honest prover writes from the
//! export's operations ([`Run::witness`]), then each step's application words. The IVC's state is
//! the digest of the application's state words and the run's 23-word carry, so `z_0` is that of
//! `app_in` and the start carry and each block's `z_{k+1}` that of its last `app_out` and its carry
//! out. The close is its own run of one step from the step run's last state, on the memory after the
//! last step, and outputs the claim digest of the final state, timestamp and memory root and the
//! plan's `D_init`. A run's claim gives its steps, its endpoints, its final state, timestamp and
//! root, checked at the block's `n` ([`protogalattice::whole_run_checks`]). The root is our
//! memory's, not SuperNeo's, whose tags differ:
//!
//! ```ignore
//! let run = Run::read(run_dir)?;
//! let block = Block::new(&run)?;
//! let joined = block.join(step_block, n)?;
//! let spans = joined.spans(block.spans());
//! let assembly = LaneAssembly::new(fprime.clone(), joined, &spans)?;
//! let close_spans = close_block.spans().to_vec();
//! let close_assembly = LaneAssembly::new(fprime, close_block, &close_spans)?;
//! let plan = run.plan()?;
//! let witness = run.witness::<Secret<Fq>>(&plan, n)?;
//! let public = witness.public();
//! let (key, close_key) = (LaneIvcKey::new(assembly.clone(), seed), LaneIvcKey::new(close_assembly.clone(), seed));
//! let (setup, close_setup) = (key.prover_setup(), close_key.prover_setup());
//! let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &public.states[0])?;
//! for (b, words) in witness.blocks.iter().enumerate() {
//!     ivc.step(&block.private_inputs(&run, b * n..(b + 1) * n, words))?;
//! }
//! let mut close = LaneIvc::start(&close_assembly, &close_setup, &cpu, ivc.state())?;
//! close.step(&witness.close)?;
//! // The verifier: each IVC run's proof, then the whole-run checks on the claim.
//! let k = witness.blocks.len();
//! let step_run = IvcRun { steps: k as u32, z0: public.states[0], zn: public.states[k] };
//! let close_run = IvcRun { steps: 1, z0: public.states[k], zn: public.claim_state };
//! let claim = WholeRunClaim { initial: &app_in, final_state: &app_out, final_ts: public.final_ts, final_root: public.final_root };
//! whole_run_checks(&plan, n, &step_run, &close_run, &claim)?;
//! ```
//!
//! A transaction is its WASM runs and its interleaving run, each proved so ([`transaction`]).
//! [`prove_transaction`] compresses their IVC runs in one argument, each run's step run then its
//! close, and [`verify_transaction`] checks each run's claim, Starstream's checks across the runs,
//! the WASM runs' final `comm_chain` words in the transaction commitment that the interleaving's IO
//! words must be ([`transaction_commitment`]), and then the argument (`tests/whole_run.rs`,
//! `transaction` and `counter_transaction`):
//!
//! ```ignore
//! let tx = Transaction::read(&export.join("transaction.json"))?;
//! let proof = prove_transaction(&prover, &[(&small, &coord), (&small_close, &coord_close), (&small, &utxo), (&small_close, &utxo_close), (&il, &interleaving), (&il_close, &il_closed)])?;
//! let runs = TransactionRuns { wasm: vec![(Coroutine::Coord(1), coord_run), (Coroutine::Utxo(0), utxo_run)], interleaving: il_run };
//! verify_transaction(&pinned, &tx.statement, &runs, &proof)?;
//! ```
//!
//! What it is not:
//!
//! - **The rows are not proved.** Lean's assembly, its fit and the IVC's knowledge soundness hold
//!   on each block's span layout at every `ℓz` (`v1_laneAssembleCells`, `v1Lane_knowledgeSound`,
//!   `CloseBlock.v1Lane_sound`), and `pgl/pp` holds the layout's words. Completeness takes that
//!   every lane column holds −1, 0 or 1 (`Block.FitsSpans`), which the converter's bit checks and
//!   declared booleans give but no theorem states. No Lean theorem states that the rewritten rows
//!   mean SuperNeo's, though each is a `Row` builder of `Implementation/Circuits/Rows/Rows.lean`
//!   with its meaning lemma (the table in [`convert`]). Lean's join reads the cells on a step's
//!   `Words` and pulls each view word to its whole-run word (`RunBlock.cellPlace`); the converter
//!   writes the cells on the whole-run words directly, the same joined CCS (`crates/DESIGN.md`).
//! - **Every geometry.** Every phase of SuperNeo's memory step is replaced by DR-037's step and
//!   close blocks, whose rows bind the operation slots' words the application reads and its state
//!   words into `z`. Every WASM size proves a step an IVC step, and the interleaving its 8 steps an
//!   IVC step, on Lean's block of the 8 steps chained (DR-033's item 7). DR-037's table gives each
//!   block's fit in v1's `2^19` ring elements.
//! - **Six transactions.** The export holds the ledger test's create transaction whole, the
//!   spend's interleaving, and four transactions that the export's patch adds: the counter
//!   transaction, and one at each of Micro, Medium and Large (unit F3). Starstream's checks across
//!   the runs are the application's and stay in Rust ([`transaction`]); its width-12 Poseidon2 and
//!   its record layout are ported from its code and checked against its commitments, not proved.

pub mod convert;
pub mod export;
pub mod live;
pub mod transaction;

pub use convert::{Block, ConvertError, Stats};
pub use export::{Form, R1csRow, ReadError, Run, RunEntry, Statement, Transaction};
pub use live::{Fq, MemoryGeometry, MemoryPlan, OpSlot, ScanSlot};
pub use transaction::{Coroutine, EntryCall, InputUtxo, OutputUtxo, TransactionReject, TransactionRun, TransactionRuns, TransactionStatement, prove_transaction, transaction_commitment, verify_transaction};
