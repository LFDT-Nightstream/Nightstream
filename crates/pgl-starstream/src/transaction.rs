//! # A Starstream transaction: its runs under one compressed final proof, linked as Starstream's
//! verifier links them (DR-030, units F1 and F2)
//!
//! Starstream proves a transaction as one SuperNeo run a WASM instance, each a coroutine, and
//! one run of the interleaving, and compresses each run on its own (`TransactionProver::prove`,
//! `starstream-proving-runtime/src/prove.rs` at `5f5e305`). Its verifier,
//! `TransactionProver::verify`, checks each run against its program and states, and links the
//! runs through one value: each WASM run's final `comm_chain`, its trace commitment, enters by its
//! coroutine the transaction commitment of the ledger's statement (`transaction_commitment`,
//! `starstream-interleaving-prover/src/transaction_commitment.rs`), which the interleaving's
//! final IO words must equal (`check_transaction_claim`). No state, memory root or timestamp of one
//! run enters another: each run has its own program, memory and carry.
//!
//! Here each run is DR-037's whole memory run, two IVC runs: the step run, `K` IVC steps of the
//! step block of `n` Nebula steps (one for every WASM size, `N` for the interleaving), and the
//! close run, one step of the close block from the step run's last state (Lean's
//! `RunWire.statements`). [`prove_transaction`] compresses every IVC run in one argument, each
//! run's step run then its close, the WASM runs in the statement's order and then the
//! interleaving (DR-033's item 6), each before its last fold whatever its steps.
//! [`verify_transaction`] makes Starstream's checks, each run's before the links and the links
//! before the argument:
//!
//! | check | Starstream | whose |
//! |---|---|---|
//! | each run's claim: `z_0` from the initial state and the start carry, `1 ≤ K · n ≤ S_max · N`, a close of one step from the step run's `z_n` to the claim digest of the final state, timestamp and root | Algorithm 8 in `verify_final` | the proof system's: [`whole_run_checks`], Lean's `RunChecks` and `RunWire.ClaimChecks` |
//! | a WASM run ends terminal and not trapped | `is_terminal() && !trapped` | the application's |
//! | the interleaving starts at the verifier's state | `initial_state()` | the application's |
//! | the interleaving ends a finished transaction | `TerminalClaim::Transaction` | the application's |
//! | no two WASM runs claim one coroutine | `roots.len() != instances.len()` | the application's |
//! | the interleaving's IO words are the commitment of the statement and the WASM runs' roots | `check_transaction_claim` | the application's |
//! | each IVC run and its final check | `verify_final`, a proof a run | the proof system's: one argument, Lean's `CompressSetup.game` and `V1LaneFinalKnowledge` |
//!
//! The application's checks read only the states each claim gives, which the claim checks bind to
//! the step run's `z_0` and, through the close's `z_n`, to its last state, and the argument to the
//! runs (Lean's `CloseBlock.v1Lane_sound`, `RunChecks.sound`), so they need no statement of the
//! proof system's. Inside a run, the steps are linked by the IVC alone: each step's `z_k` is the
//! digest of its block's state and carry in, which the step block's rows check. A run's prefix is a
//! valid run of fewer steps, so its claim and the argument hold; its final state is not terminal,
//! and a WASM run's terminal check or the interleaving's finish refuses it. They read the words by
//! Starstream's column names ([`crate::Run::state`]). As in Starstream's verifier, a WASM run's
//! initial state and each run's program are the prover's: its module documentation says a verifier
//! of untrusted proofs must rebuild them from the contracts and the ledger.
//!
//! **The transactions one argument takes.** An IVC run of one step has one claim in the argument,
//! its fresh claim, and a run of two steps or more two, its running and its fresh claims. Each close
//! run has one step. If all IVC runs have one step, the pinned Akita rows hold up to 32 runs. If any
//! run has two or more steps, the rows hold up to 31 claims in total, with at most 8 such runs.
//! Lean's `V1LaneFinalKnowledge` covers up to 64 runs and 128 claims, so the rows are the limit, and
//! [`prove_transaction`] refuses a larger transaction before any run's work, with
//! `CompressError::Layout`. A create of two WASM step runs of two steps, an interleaving step run of
//! one and the three closes takes 8 claims (computed).

use std::collections::BTreeMap;

use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{CompressedReject, Fq, IvcRun, LaneIvc, LaneIvcKey, MemoryPlan, RunStatement, WholeRunClaim, WholeRunReject, compress_lane_ivc, verify_lane_ivc_compressed, whole_run_checks};

/// Starstream's `CoroutineId`: `Coord(0)` is the transaction context, and the entry script is
/// `Coord(1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coroutine {
    Coord(u32),
    Utxo(u32),
}

impl Coroutine {
    /// `checked_encoded`: `2i` for `Coord(i)` and `2i + 1` for `Utxo(i)`, when it fits 32 bits.
    pub fn packed(self) -> Option<u32> {
        let (id, tag) = match self {
            Coroutine::Coord(id) => (id, 0),
            Coroutine::Utxo(id) => (id, 1),
        };
        id.checked_mul(2).and_then(|id| id.checked_add(tag))
    }

    /// `from_packed`: the low bit is the kind.
    pub fn from_packed(packed: u32) -> Coroutine {
        if packed & 1 == 0 { Coroutine::Coord(packed / 2) } else { Coroutine::Utxo(packed / 2) }
    }
}

/// The ledger's statement of a transaction (Starstream's `TransactionStatement`): the entry
/// script's call, the UTXOs it consumes, with consecutive ids from 0, and those it leaves, by
/// surviving id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransactionStatement {
    pub entry: EntryCall,
    pub inputs: Vec<InputUtxo>,
    pub outputs: Vec<OutputUtxo>,
}

/// The entry script's method hash and arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryCall {
    pub script: [u32; 8],
    pub arguments: [u64; 4],
}

/// A UTXO the transaction consumes: its storage and its methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputUtxo {
    pub storage: [u64; 4],
    pub methods: Vec<[u32; 8]>,
}

/// A UTXO the transaction leaves: its id, its storage and its methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputUtxo {
    pub utxo: u32,
    pub storage: [u64; 4],
    pub methods: Vec<[u32; 8]>,
}

/// One run of a transaction as a node holds it: its step circuit's key and the Nebula steps `n` of
/// its step block, its close circuit's key, its program, the names of its state words
/// ([`crate::Run::state`]), the statements of its step run and its close run, and what it claims
/// beside them.
#[derive(Clone, Copy, Debug)]
pub struct TransactionRun<'a> {
    pub key: &'a LaneIvcKey,
    pub close_key: &'a LaneIvcKey,
    pub n: usize,
    pub plan: &'a MemoryPlan,
    pub names: &'a [String],
    pub run: IvcRun,
    pub close: IvcRun,
    pub claim: WholeRunClaim<'a>,
}

impl TransactionRun<'_> {
    /// Its two IVC statements in the argument's order, the step run's then the close's.
    pub fn statements(&self) -> [RunStatement<'_>; 2] {
        [
            RunStatement { key: self.key, steps: self.run.steps, z0: &self.run.z0, zn: &self.run.zn },
            RunStatement { key: self.close_key, steps: self.close.steps, z0: &self.close.z0, zn: &self.close.zn },
        ]
    }
}

/// A transaction's runs: each WASM instance's with its coroutine, in the order of the proof, then
/// the interleaving's. A run's index in a [`TransactionReject`] counts the WASM runs from 0, then
/// the interleaving.
#[derive(Clone, Debug)]
pub struct TransactionRuns<'a> {
    pub wasm: Vec<(Coroutine, TransactionRun<'a>)>,
    pub interleaving: TransactionRun<'a>,
}

impl<'a> TransactionRuns<'a> {
    fn all(&self) -> impl Iterator<Item = &TransactionRun<'a>> {
        self.wasm.iter().map(|(_, run)| run).chain([&self.interleaving])
    }
}

/// Why [`verify_transaction`] refused, the first of these that applies, in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransactionReject {
    /// Run `run`'s claim fails [`whole_run_checks`].
    Claim { run: usize, reject: WholeRunReject },
    /// Run `run`'s states are not of its names' width, or lack a word that a check reads.
    State { run: usize },
    /// WASM run `run` does not end terminal and untrapped (`is_terminal() && !trapped`).
    Unfinished { run: usize },
    /// WASM run `run` claims a coroutine that an earlier one claims, or one that does not pack.
    Coroutine { run: usize },
    /// The interleaving does not start at the verifier's state (`initial_state`).
    Start,
    /// The interleaving does not end a finished transaction: an empty call stack, a coordinator's
    /// turn, no instance on the stack, the phase `Finished` (`TerminalClaim::Transaction`).
    Finish,
    /// The statement and the roots have no commitment (`transaction_commitment` refuses).
    Statement,
    /// The interleaving's final IO words are not the commitment of the statement and the WASM
    /// runs' roots.
    Commitment,
    /// The compressed final proof does not verify for the runs (`verify_lane_ivc_compressed`).
    Proof(CompressedReject),
}

/// The transaction's compressed final proof: one argument for its IVC runs, each before its last
/// fold under its key, in the order [`verify_transaction`] reads them, each run's step run then its
/// close, the WASM runs then the interleaving (`compress_lane_ivc`, DR-033's item 6).
pub fn prove_transaction(key: &ProverKey, runs: &[(&LaneIvcKey, &LaneIvc<'_>)]) -> Result<Vec<u8>, CompressError> {
    Ok(compress_lane_ivc(key, runs)?.to_bytes())
}

/// Does `proof` show the transaction's `runs` under `statement`, under v1's verification key? In
/// order: each run's claim ([`whole_run_checks`]); each WASM run's final state terminal and untrapped and
/// its coroutine once; the interleaving's initial state the verifier's and its final state a
/// finished transaction; the interleaving's IO words the commitment of the statement and each
/// WASM run's final `comm_chain` by its coroutine; then the argument over every run
/// (`verify_lane_ivc_compressed`).
pub fn verify_transaction(key: &VerificationKey, statement: &TransactionStatement, runs: &TransactionRuns<'_>, proof: &[u8]) -> Result<(), TransactionReject> {
    check_transaction(statement, runs)?;
    let statements: Vec<RunStatement<'_>> = runs.all().flat_map(TransactionRun::statements).collect();
    verify_lane_ivc_compressed(key, &statements, proof).map_err(TransactionReject::Proof)
}

pub(crate) fn check_transaction(statement: &TransactionStatement, runs: &TransactionRuns<'_>) -> Result<(), TransactionReject> {
    for (i, run) in runs.all().enumerate() {
        whole_run_checks(run.plan, run.n, &run.run, &run.close, &run.claim).map_err(|reject| TransactionReject::Claim { run: i, reject })?;
    }
    fn boundary<'a>(r: &TransactionRun<'a>) -> Boundaries<'a> {
        Boundaries { names: r.names, initial: r.claim.initial, terminal: r.claim.final_state }
    }
    check_boundaries(statement, runs.wasm.iter().map(|(id, run)| (*id, boundary(run))), boundary(&runs.interleaving))
}

pub(crate) struct Boundaries<'a> {
    pub names: &'a [String],
    pub initial: &'a [Fq],
    pub terminal: &'a [Fq],
}

pub(crate) fn check_boundaries<'a>(
    statement: &TransactionStatement,
    wasm: impl ExactSizeIterator<Item = (Coroutine, Boundaries<'a>)>,
    il: Boundaries<'_>,
) -> Result<(), TransactionReject> {
    let at = wasm.len();
    let mut roots = BTreeMap::new();
    for (i, (coroutine, run)) in wasm.enumerate() {
        let last = State::new(run.names, run.terminal, i)?;
        let zero = ["COL_HOST_FRAME_DEPTH", "COL_HOST_AWAITING", "COL_HOST_SUSPEND_PENDING", "COL_OBJECT_ACTIVE", "COL_HOST_EVENTS_REMAINING", "COL_HOST_EVENT_SLOT_CURSOR", "COL_TRAPPED"];
        let terminal = last.word("COL_ACTIVATION_FINISHED")? == Fq::ONE && zero.iter().map(|name| last.word(name)).collect::<Result<Vec<_>, _>>()?.iter().all(|&w| w == Fq::ZERO);
        if !terminal {
            return Err(TransactionReject::Unfinished { run: i });
        }
        let packed = coroutine.packed().ok_or(TransactionReject::Coroutine { run: i })?;
        if roots.insert(packed, last.words("COL_COMM_CHAIN")?).is_some() {
            return Err(TransactionReject::Coroutine { run: i });
        }
    }
    let first = State::new(il.names, il.initial, at)?;
    for (k, name) in il.names.iter().enumerate() {
        if Some(first.state[k]) != initial_word(name) {
            return Err(TransactionReject::Start);
        }
    }
    let last = State::new(il.names, il.terminal, at)?;
    let curr = last.word("COL_CURR")?.get();
    let coordinator = u32::try_from(curr).is_ok_and(|packed| matches!(Coroutine::from_packed(packed), Coroutine::Coord(_)));
    let finished = last.word("COL_CALL_SP")? == Fq::ZERO && coordinator && last.word("COL_INSTANCE_DEPTH")? == Fq::ZERO && last.word("COL_TX_PHASE")? == Fq::reduce(FINISHED);
    if !finished {
        return Err(TransactionReject::Finish);
    }
    if last.words("COL_IO")? != transaction_commitment(statement, &roots)? {
        return Err(TransactionReject::Commitment);
    }
    Ok(())
}

/// `TxPhase::Finished`.
const FINISHED: u64 = 2;

/// `initial_state()`'s word of the carried column `name`: the transaction context `Coord(0)` has
/// the turn, executing, with an empty call stack, the last input's ABI read and the coordinator
/// cursor and next id at `Coord(1)`; every other word 0. A column it does not name has no value.
fn initial_word(name: &str) -> Option<Fq> {
    let family = name.split('[').next().unwrap_or(name);
    match family {
        "COL_LAST_INPUT_HAS_ABI" | "COL_NEXT_COORD_ID" | "COL_COORD_CURSOR" => Some(Fq::ONE),
        "COL_CURR" | "COL_CURR_PHASE" | "COL_CALL_SP" | "COL_INSTANCE_DEPTH" | "COL_EFFECT_HEAD" | "COL_EFFECT_DEPTH" | "COL_EFFECT_ARENA_LEN" | "COL_NEXT_UTXO_ID" | "COL_TX_PHASE" | "COL_ABI_READ_REMAINING" | "COL_ABI_READ_ORDINAL" | "COL_OUTPUT_CURSOR" | "COL_ENABLED_METHOD_LOG_LEN" | "COL_IO" | "COL_PENDING_ROOT" | "COL_PENDING_METHOD" => Some(Fq::ZERO),
        _ => None,
    }
}

/// A run's state words, read by name.
struct State<'s> {
    names: &'s [String],
    state: &'s [Fq],
    run: usize,
}

impl<'s> State<'s> {
    fn new(names: &'s [String], state: &'s [Fq], index: usize) -> Result<State<'s>, TransactionReject> {
        if state.len() != names.len() {
            return Err(TransactionReject::State { run: index });
        }
        Ok(State { names, state, run: index })
    }

    fn word(&self, name: &str) -> Result<Fq, TransactionReject> {
        self.names.iter().position(|n| n == name).map(|k| self.state[k]).ok_or(TransactionReject::State { run: self.run })
    }

    /// The four words `name[0]` to `name[3]`.
    fn words(&self, name: &str) -> Result<[Fq; 4], TransactionReject> {
        let w = |i: usize| self.word(&format!("{name}[{i}]"));
        Ok([w(0)?, w(1)?, w(2)?, w(3)?])
    }
}

// --- `transaction_commitment` --------------------------------------------------------------------

/// A record's tag: ASCII `ST` in the high two bytes, its kind in the low two.
const RECORD_PREFIX: u64 = ((b'S' as u64) << 24) | ((b'T' as u64) << 16);
const INPUT: u64 = RECORD_PREFIX | 1;
const INPUT_METHOD: u64 = RECORD_PREFIX | 2;
const OUTPUT: u64 = RECORD_PREFIX | 3;
const OUTPUT_METHOD: u64 = RECORD_PREFIX | 4;
const CONSUMED: u64 = RECORD_PREFIX | 5;
const COORDINATOR: u64 = RECORD_PREFIX | 6;
const FINISH: u64 = RECORD_PREFIX | 7;
const ENTRY: u64 = RECORD_PREFIX | 8;

/// Starstream's `transaction_commitment`: the chain from zero of the statement's inputs, each with
/// its methods, the entry call, each UTXO's output with its storage, root and methods or its
/// consumption with its root, each coordinator's root, and the finish, each record its tag then its
/// words. The roots, by packed coroutine id, must be the UTXOs from 0 and the coordinators from
/// `Coord(1)`, each range contiguous and at least one coordinator; the outputs must be the UTXOs'
/// in order and the inputs among them; each storage and argument word below `q`.
pub fn transaction_commitment(statement: &TransactionStatement, roots: &BTreeMap<u32, [Fq; 4]>) -> Result<[Fq; 4], TransactionReject> {
    let reject = TransactionReject::Statement;
    let canonical = |values: &[u64]| values.iter().map(|&x| Fq::from_canonical(x)).collect::<Option<Vec<Fq>>>().ok_or(reject.clone());
    let method = |m: &[u32; 8]| m.iter().map(|&x| Fq::reduce(u64::from(x))).collect::<Vec<Fq>>();
    let id = |c: Coroutine| c.packed().map(|p| Fq::reduce(u64::from(p))).ok_or(reject.clone());
    let coordinators: Vec<(u32, &[Fq; 4])> = roots.iter().filter_map(|(&packed, root)| matches!(Coroutine::from_packed(packed), Coroutine::Coord(_)).then_some((packed / 2, root))).collect();
    if coordinators.is_empty() || coordinators.iter().zip(1..).any(|(&(id, _), expected)| id != expected) {
        return Err(reject);
    }
    let mut chain = [Fq::ZERO; 4];
    let mut record = |tag: u64, values: Vec<Fq>| {
        let words: Vec<Fq> = core::iter::once(Fq::reduce(tag)).chain(values).collect();
        for block in words.chunks(8) {
            let mut padded = [Fq::ZERO; 8];
            padded[..block.len()].copy_from_slice(block);
            chain = commit_block(chain, padded);
        }
    };
    for (k, input) in statement.inputs.iter().enumerate() {
        let k = u32::try_from(k).map_err(|_| reject.clone())?;
        record(INPUT, [id(Coroutine::Utxo(k))?].into_iter().chain(canonical(&input.storage)?).collect());
        for m in &input.methods {
            record(INPUT_METHOD, method(m));
        }
    }
    record(ENTRY, method(&statement.entry.script).into_iter().chain(canonical(&statement.entry.arguments)?).collect());
    let mut outputs = statement.outputs.iter().peekable();
    let mut next_utxo = 0u64;
    for (&packed, root) in roots.iter().filter(|&(&packed, _)| matches!(Coroutine::from_packed(packed), Coroutine::Utxo(_))) {
        if u64::from(packed / 2) != next_utxo {
            return Err(reject);
        }
        let utxo = Fq::reduce(u64::from(packed));
        match outputs.next_if(|o| u64::from(o.utxo) == next_utxo) {
            Some(out) => {
                record(OUTPUT, [utxo].into_iter().chain(canonical(&out.storage)?).chain(*root).collect());
                for m in &out.methods {
                    record(OUTPUT_METHOD, method(m));
                }
            }
            None => record(CONSUMED, [utxo].into_iter().chain(*root).collect()),
        }
        next_utxo += 1;
    }
    if outputs.next().is_some() || statement.inputs.len() as u64 > next_utxo {
        return Err(reject);
    }
    for (k, root) in coordinators {
        record(COORDINATOR, [id(Coroutine::Coord(k))?].into_iter().chain(*root).collect());
    }
    record(FINISH, Vec::new());
    Ok(chain)
}

/// SuperNeo's `commit_block` (`neo-application/src/event_commitment.rs` at `e57744b`): the
/// width-12 permutation of the previous four words and the block's eight, its first four lanes
/// plus the previous words.
fn commit_block(previous: [Fq; 4], block: [Fq; 8]) -> [Fq; 4] {
    let mut state = [Fq::ZERO; 12];
    state[..4].copy_from_slice(&previous);
    state[4..].copy_from_slice(&block);
    let permuted = permute12(state);
    core::array::from_fn(|lane| permuted[lane] + previous[lane])
}

/// SuperNeo's Poseidon2 of width 12 over `F_q` (`neo-ccs/src/crypto/poseidon2.rs`, its
/// instance `INSTANCE_12`, `Nightstream/Poseidon2/q=2^64-59/t=12/d=7/rf=8/rp=22/v2`, at
/// `e57744b`): `x^7`, `M_E` first, 4 full rounds, 22 partial rounds of one constant and one S-box
/// on lane 0 then `M_I = J + diag(d)`, and 4 full rounds. `M_E` is Plonky3's light permutation on
/// `M_4 = circ(2, 3, 1, 1)`, as DR-026's width 16 has it (`pgl_hash::poseidon2::external`).
fn permute12(mut s: [Fq; 12]) -> [Fq; 12] {
    let sbox = |x: Fq| x.pow(7);
    let full = |s: &mut [Fq; 12], constants: &[u64; 12]| {
        for (lane, &c) in s.iter_mut().zip(constants) {
            *lane = sbox(*lane + Fq::reduce(c));
        }
        external(s);
    };
    external(&mut s);
    for c in &INITIAL {
        full(&mut s, c);
    }
    for &c in &INTERNAL {
        s[0] = sbox(s[0] + Fq::reduce(c));
        let sum = s.iter().fold(Fq::ZERO, |a, &x| a + x);
        for (x, &d) in s.iter_mut().zip(&DIAGONAL) {
            *x = *x * Fq::from_i64(d) + sum;
        }
    }
    for c in &TERMINAL {
        full(&mut s, c);
    }
    s
}

/// `M_E` at width 12: `M_4` on each block of four, then each lane adds the sum over the blocks of
/// the lanes at its place in the block.
fn external(s: &mut [Fq; 12]) {
    const M4: [[u64; 4]; 4] = [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]];
    for block in s.as_chunks_mut::<4>().0 {
        let x = *block;
        for (out, row) in block.iter_mut().zip(M4) {
            *out = x.iter().zip(row).fold(Fq::ZERO, |acc, (&xi, m)| acc + xi * Fq::reduce(m));
        }
    }
    let sums: [Fq; 4] = core::array::from_fn(|i| s.iter().skip(i).step_by(4).fold(Fq::ZERO, |a, &x| a + x));
    for (k, x) in s.iter_mut().enumerate() {
        *x += sums[k % 4];
    }
}

/// `INSTANCE_12.diagonal`, as integers.
const DIAGONAL: [i64; 12] = [1, 2, -2, 3, -3, 4, -4, 5, 6, -6, -7, 8];

/// `INSTANCE_12.initial`: the first four full rounds' constants.
#[rustfmt::skip]
const INITIAL: [[u64; 12]; 4] = [
    [
        0x13dcf33aba214f46, 0x30b3b654a1da6d83, 0x1fc634ada6159b56, 0x937459964dc03466,
        0xedd2ef2ca7949924, 0xede9affde0e22f68, 0x8515b9d6bac9282d, 0x6b5c07b4e9e900d8,
        0x1ec66368838c8a08, 0x9042367d80d1fbab, 0x400283564a3c3799, 0x4a00be0466bca75e,
    ],
    [
        0x7913beee58e3817f, 0xf545e88532237d90, 0x22f8cb8736042005, 0x6f04990e247a2623,
        0xfe22e87ba37c38cd, 0xd20e32c85ffe2815, 0x117227674048fe73, 0x4e9fb7ea98a6b145,
        0xe0866c232b8af08b, 0x00bbc77916884964, 0x7031c0fb990d7116, 0x240a9e87cf35108f,
    ],
    [
        0x2e6363a5a12244b3, 0x5e1c3787d1b5011c, 0x4132660e2a196e8b, 0x3a013b648d3d4327,
        0xf79839f49888ea43, 0xfe85658ebafe1439, 0xb6889825a14240bd, 0x578453605541382b,
        0x4508cda8f6b63ce9, 0x9c3ef35848684c91, 0x0812bde23c87178c, 0xfe49638f7f722c14,
    ],
    [
        0x8e3f688ce885cbf5, 0xb8e110acf746a87d, 0xb4b2e8973a6dabef, 0x9e714c5da3d462ec,
        0x6438f9033d3d0c15, 0x24312f7cf1a27199, 0x23f843bb47acbf71, 0x9183f11a34be9f01,
        0x839062fbb9d45dbf, 0x24b56e7e6c2e43fa, 0xe1683da61c962a72, 0xa95c63971a19bfa7,
    ],
];

/// `INSTANCE_12.internal`: the 22 partial rounds' constants.
#[rustfmt::skip]
const INTERNAL: [u64; 22] = [
    0x4adf842aa75d4316, 0xf8fbb871aa4ab4eb, 0x68e85b6eb2dd6aeb, 0x07a0b06b2d270380,
    0xd94e0228bd282de4, 0x8bdd91d3250c5278, 0x209c68b88bba778f, 0xb5e18cdab77f3877,
    0xb296a3e808da93fa, 0x8370ecbda11a327e, 0x3f9075283775dad8, 0xb78095bb23c6aa84,
    0x3f36b9fe72ad4e5f, 0x69bc96780b10b553, 0x3f1d341f2eb7b881, 0x4e939e9815838818,
    0xda366b3ae2a31604, 0xbc89db1e7287d509, 0x6102f411f9ef5659, 0x58725c5e7ac1f0ab,
    0x0df5856c798883e7, 0xf7bb62a8da4c961b,
];

/// `INSTANCE_12.terminal`: the last four full rounds' constants.
#[rustfmt::skip]
const TERMINAL: [[u64; 12]; 4] = [
    [
        0xc68be7c94882a24d, 0xaf996d5d5cdaedd9, 0x9717f025e7daf6a5, 0x6436679e6e7216f4,
        0x8a223d99047af267, 0xbb512e35a133ba9a, 0xfbbf44097671aa03, 0xf04058ebf6811e61,
        0x5cca84703fac7ffb, 0x9b55c7945de6469f, 0x8e05bf09808e934f, 0x2ea900de876307d7,
    ],
    [
        0x7748fff2b38dfb89, 0x6b99a676dd3b5d81, 0xac4bb7c627cf7c13, 0xadb6ebe5e9e2f5ba,
        0x2d33378cafa24ae3, 0x1e5b73807543f8c2, 0x09208814bfebb10f, 0x782e64b6bb5b93dd,
        0xadd5a48eac90b50f, 0xadd4c54c736ea4b1, 0xd58dbb86ed817fd8, 0x6d5ed1a533f34ddd,
    ],
    [
        0x28686aa3e36b7cb9, 0x591abd3476689f36, 0x047d766678f13875, 0xa2a11112625f5b49,
        0x21fd10a3f8304958, 0xf9b40711443b0280, 0xd2697eb8b2bde88e, 0x3493790b51731b3f,
        0x11caf9dd73764023, 0x7acfb8f72878164e, 0x744ec4db23cefc26, 0x1e00e58f422c6340,
    ],
    [
        0x21dd28d906a62dda, 0xf32a46ab5f465b5f, 0xbfce13201f3f7e6b, 0xf30d2e7adb5304e2,
        0xecdf4ee4abad48e9, 0xf94e82182d395019, 0x4ee52e3744d887c5, 0xa1341c7cac0083b2,
        0x2302fb26c30c834a, 0xaea3c587273bf7d3, 0xf798e24961823ec7, 0x962deba3e9a2cd94,
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    fn roots(pairs: &[(u32, [u64; 4])]) -> BTreeMap<u32, [Fq; 4]> {
        pairs.iter().map(|&(p, r)| (p, r.map(Fq::reduce))).collect()
    }

    /// The create transaction of Starstream's `authorized_amount_transactions_prove_and_verify`,
    /// with Starstream's roots and commitment (`export/transaction.json` of `tx0`).
    fn create() -> (TransactionStatement, BTreeMap<u32, [Fq; 4]>, [u64; 4]) {
        let statement = TransactionStatement {
            entry: EntryCall { script: [1975140930, 2088363901, 79327803, 1773094589, 684867953, 1590808268, 592558146, 1202656320], arguments: [0; 4] },
            inputs: vec![],
            outputs: vec![OutputUtxo {
                utxo: 0,
                storage: [8318236051848862923, 11986524597562318731, 18107866486715515387, 3639939225684761970],
                methods: vec![[1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110, 324800805], [4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689, 973777489, 394750544]],
            }],
        };
        let roots = roots(&[(1, [12319345373322584725, 14092653026316691040, 5915400900505381597, 17680289261229485099]), (2, [5318943673827943977, 14534405942167268039, 18144991381837721833, 6192123786568040248])]);
        (statement, roots, [1949553539171908592, 3517964313710846793, 5506975286413913019, 7338948543060587224])
    }

    /// The spend transaction of the same test (`tx1`): an input, consumed, and no output.
    fn spend() -> (TransactionStatement, BTreeMap<u32, [Fq; 4]>, [u64; 4]) {
        let statement = TransactionStatement {
            entry: EntryCall { script: [650832985, 1906552054, 2482870284, 984141927, 1979222035, 1679982220, 4164379053, 3567376584], arguments: [1, 0, 0, 0] },
            inputs: vec![InputUtxo {
                storage: [8318236051848862923, 11986524597562318731, 18107866486715515387, 3639939225684761970],
                methods: vec![[4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689, 973777489, 394750544], [1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110, 324800805]],
            }],
            outputs: vec![],
        };
        let roots = roots(&[(1, [10166415445334557758, 890008670213043657, 3522007349830935193, 11719601447383609101]), (2, [12105808794731286248, 12907377256248707698, 10835146922412377835, 4883279998144711126])]);
        (statement, roots, [10917188806591446436, 2823641498627990643, 14851336672514393232, 896720752630479571])
    }

    #[test]
    fn commitment_is_starstreams() {
        for (statement, roots, commitment) in [create(), spend()] {
            assert_eq!(transaction_commitment(&statement, &roots), Ok(commitment.map(Fq::reduce)));
        }
    }

    #[test]
    fn commitment_refuses_what_starstream_refuses() {
        let (statement, roots, _) = create();
        let without = |packed: u32| roots.iter().filter(|&(&p, _)| p != packed).map(|(&p, &r)| (p, r)).collect::<BTreeMap<_, _>>();
        let refused = Err(TransactionReject::Statement);
        assert_eq!(transaction_commitment(&statement, &without(2)), refused, "no coordinator");
        let mut moved = without(2);
        moved.insert(Coroutine::Coord(2).packed().unwrap(), roots[&2]);
        assert_eq!(transaction_commitment(&statement, &moved), refused, "coordinators not from Coord(1)");
        assert_eq!(transaction_commitment(&statement, &without(1)), refused, "an output with no UTXO");
        let mut gap = roots.clone();
        gap.insert(Coroutine::Utxo(2).packed().unwrap(), roots[&1]);
        assert_eq!(transaction_commitment(&statement, &gap), refused, "UTXO ids not contiguous");
        let mut wide = statement.clone();
        wide.outputs[0].storage[0] = u64::MAX;
        assert_eq!(transaction_commitment(&wide, &roots), refused, "a storage word past q");
        let (spend, spend_roots, _) = spend();
        assert_eq!(transaction_commitment(&spend, &without(1).into_iter().chain(spend_roots.into_iter().filter(|&(p, _)| p == 2)).collect()), refused, "an input with no UTXO");
    }

    #[test]
    fn coroutines_pack_as_starstream_packs_them() {
        for c in [Coroutine::Coord(0), Coroutine::Coord(1), Coroutine::Utxo(0), Coroutine::Utxo(7)] {
            assert_eq!(Coroutine::from_packed(c.packed().unwrap()), c);
        }
        assert_eq!((Coroutine::Coord(1).packed(), Coroutine::Utxo(0).packed()), (Some(2), Some(1)));
        assert_eq!(Coroutine::Utxo(u32::MAX / 2).packed(), Some(u32::MAX));
        assert_eq!(Coroutine::Coord(u32::MAX / 2 + 1).packed(), None);
    }
}
