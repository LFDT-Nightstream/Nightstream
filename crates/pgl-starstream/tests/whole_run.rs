//! H7a's exported runs as DR-037's whole memory runs (DR-030, units H7b2 U6 and U7, H7c, F1, F2,
//! F3 and F3b, a prototype, and DR-033's item 7), and the transactions they make. A run's export
//! directories, upstream's `segment0/` on, read as one run, whose application rows become cells on
//! a step's words, a copy a step joined to Lean's step block of `n` steps. Its step run proves one
//! IVC step a block, from the digest of its first `app_in` and the plan's start carry, and its
//! close proves one step from the step run's last state to the claim digest of the final state,
//! timestamp and memory root. The step block is one step at every WASM size and the interleaving's
//! 8 (DR-033's item 7). Both blocks' words are our honest prover's, written from the export's
//! operations and the memory after the run's last step (`Run::witness`), never Lean's vectors. Each
//! of a run's two IVC runs is compressed before its last fold under v1's prover key and verified
//! under v1's pinned verification key, as a node verifies it (`compress`), so they take the seed of
//! Lean's golden assembly, the pinned key's (`seed`).
//!
//! The tests read the export at `PGL_STARSTREAM_EXPORT` (H7a's `export/`: a directory a
//! transaction, `create/`, `spend/`, `counter/`, `micro/`, `medium/` and `large/`, each with its
//! `transaction.json` and a directory a run, `export/FORMAT.md`) and Lean's blocks of each geometry
//! at `PGL_MEMORY_<NAME>`, `PGL_MEMORY_MICRO` to `PGL_MEMORY_LARGE` and `PGL_MEMORY_INTERLEAVING`,
//! each a directory holding the `step/` and `close/` of `pgl-memory-run` (`vectors/README.md`):
//!
//! ```sh
//! lake exe pgl-memory-run step small 47 DIR 1
//! lake exe pgl-memory-run close small 47 DIR
//! lake exe pgl-memory-run step interleaving 32 DIR 8
//! lake exe pgl-memory-run close interleaving 32 DIR
//! ```
//!
//! with `micro`, `medium` and `large` as Small, 47 state words and a step block of one step. They
//! are not in `vectors/` (Small's is about a gigabyte). Each test runs only on request and fails,
//! naming the variable, when one of its variables is unset. In release, one test a process, under
//! `/usr/bin/time -l` for the peak:
//!
//! `PGL_MEMORY_SMALL=<dir> PGL_MEMORY_INTERLEAVING=<dir> PGL_STARSTREAM_EXPORT=<h7>/export cargo test --release -p pgl-starstream --test whole_run -- --ignored --nocapture --test-threads 1 wasm_small`
//!
//! One flow a run (`prove_run`), of either kind, on one circuit a geometry and its step block's `n`
//! (`runs_of`), which the transactions run too:
//!
//! - `wasm_small` reads the create transaction's `Utxo(0)` and `Coord(1)`, of one step each, and
//!   the counter transaction's, of three, one circuit as in Starstream, joins their rows to Lean's
//!   Small step block, attaches it and the close block to `F'` on their spans, and proves each run.
//!   A wrong slot word, two blocks swapped, a carry changed between blocks and a block dropped are
//!   each refused with their reason, and each run's claim passes `whole_run_checks` while no step,
//!   another initial state, a close of two steps, a close off the step run's `z_n` and another final
//!   root are each refused. Each run's compressed proof of its two IVC runs verifies, as does each
//!   one's final proof, and another `z_n` is refused.
//! - `wasm_micro` does the same for the Micro transaction's `Coord(1)`, three steps of 800 trace
//!   rows, on Lean's Micro blocks of 47 state words.
//! - `wasm_medium` and `wasm_large` do the same for the Medium and the Large transactions'
//!   `Coord(1)`, of 2 and of 4 steps of 664 trace rows, a step an IVC step on Lean's Medium and
//!   Large blocks.
//! - `interleaving` joins 8 copies of the interleaving's rows to Lean's interleaving step block of
//!   8 steps and 32 state words, a block 8 steps, and proves the create's interleaving, one block,
//!   and the counter's, two. Two steps swapped and a changed `app_out` at one step are each refused
//!   with their reason.
//! - `transaction` proves the create transaction's three runs, `Coord(1)`, `Utxo(0)` and the
//!   interleaving, compresses their six IVC runs in one argument (`prove_transaction`) and verifies
//!   it with Starstream's checks across the runs (`verify_transaction`, `transaction.rs`). The WASM
//!   runs' roots are Starstream's, and our `transaction_commitment` is Starstream's and the
//!   interleaving's IO words. The spend transaction's interleaving in the create's place, a WASM
//!   run's root changed, the two WASM runs' coroutines swapped and the runs in another order are
//!   each refused with their reason.
//! - `counter_transaction` proves the counter transaction's runs of three, three and sixteen steps
//!   the same way, and with each run's last block dropped the argument accepts the shorter runs
//!   while Starstream's checks refuse them.
//! - `micro_transaction`, `medium_transaction` and `large_transaction` prove the Micro, Medium
//!   and Large transactions' `Coord(1)` on their size's circuit and their interleaving the same
//!   way, and each one's root changed is refused. Every phase prints its time and the 1-minute
//!   load.
//!
//! With `PGL_COMPRESS_PHASES` set, the compression's prover and verifier print each phase's time
//! and the Unix time at its end to stderr (`compress::Phases`), and `compress` prints the Unix
//! time at the end of each of its own phases, so a sampler of the process's memory reads against
//! them (DR-030's unit H10).

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pgl_starstream::{Block, Coroutine, Run, RunEntry, Transaction, TransactionReject, TransactionRun, TransactionRuns, prove_transaction, transaction_commitment, verify_transaction};
use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{AppShape, Ccs, CloseWords, CompressedReject, Cpu, ExecuteError, Fq, IvcError, IvcReject, IvcRun, LaneAssembly, LaneFinalProof, LaneIvc, LaneIvcKey, LaneSetup, LeanBlock, MemoryGeometry, MemoryPlan, Package, PackageError, RunStatement, RunWords, Secret, Span, WholeRunClaim, WholeRunReject, claim_digest, compress_lane_ivc, run_state_digest, verify_lane_ivc, verify_lane_ivc_compressed, whole_run_checks};
use serde_json::Value;

/// The words of the run's carry (Lean `runVector`'s 28): a step's words hold its carry in at 0 and
/// its carry out at `CARRY`.
const CARRY: usize = 28;

/// The directory the variable `var` names. `test` runs only on request, so an unset variable fails
/// it.
fn env_dir(var: &str, test: &str) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| panic!("{var} is unset: {test} reads its fixture from the directory it names (this file's module comment)"))
}

/// The variable that names the directory of Lean's blocks of the geometry `name`.
fn memory_var(name: &str) -> String {
    format!("PGL_MEMORY_{}", name.to_uppercase())
}

/// The 1-minute load average (`sysctl -n vm.loadavg`), for the timings' labels.
fn load() -> String {
    let out = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output();
    out.ok().and_then(|o| String::from_utf8(o.stdout).ok()).and_then(|s| s.split_whitespace().nth(1).map(str::to_owned)).unwrap_or_else(|| "unknown".into())
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

/// The Unix time now, for a memory sampler's timeline.
fn unix() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64())
}

fn num(v: &Value) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("{v} is not a count")) as usize
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Read and convert the run whose export directories are under `dir`, timed, named by its
/// transaction and its run.
fn convert(dir: &Path) -> (Run, Block) {
    let parts: Vec<String> = dir.components().rev().take(2).map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let name = parts.into_iter().rev().collect::<Vec<_>>().join("/");
    println!("{name}: 1-minute load {} at the start", load());
    let t = Instant::now();
    let run = Run::read(dir).expect("the export reads");
    println!("{name}: read {} in {:.1} s (measured): {} rows and {} variables in Nightstream's step, {} application rows, {} steps", run.name, secs(t), run.circuit_rows, run.variables, run.rows.len(), run.steps.len());
    let t = Instant::now();
    let block = Block::new(&run).expect("the run converts");
    println!("{name}: converted in {:.1} s (measured): {:?}", secs(t), block.stats());
    (run, block)
}

/// `words` on secrets, as a step's private inputs take them.
fn secret_inputs(block: &Block, run: &Run, steps: Range<usize>, words: &[Fq]) -> Vec<Secret<Fq>> {
    let words: Vec<Secret<Fq>> = words.iter().map(|&w| Secret::new(w)).collect();
    block.private_inputs(run, steps, &words).to_vec()
}

/// Step `k`'s words in the words of a block of `n` steps (`RunWords.chained`), in a step's layout.
fn step_words(g: &MemoryGeometry, app: AppShape, n: usize, words: &[Fq], k: usize) -> Vec<Fq> {
    let layout = RunWords::new(*g);
    (0..layout.count(app)).map(|w| words[layout.chained(app, n, k, w)]).collect()
}

/// Lean's `F'` on the lane cube at v1 (`vectors/lane_package/`).
fn fprime() -> Package {
    let (ccs, witness, inputs) = pgl_testvec::circuit_files(&pgl_testvec::lane_package_meta());
    Package::from_bytes(&ccs, &witness, inputs).expect("Lean's package loads")
}

/// The seed of Lean's golden assembly (`vectors/lane_package/`), the one v1's pinned compression
/// key is of: the compressed final proof's verifier takes runs of that seed alone.
fn seed() -> [u8; 32] {
    let meta = pgl_testvec::lane_package_meta();
    let hex = meta["golden"]["seed"].as_str().expect("the golden seed");
    let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect();
    bytes.try_into().expect("a 32-byte seed")
}

/// The ring elements an assembly's span layout takes, its lanes 64 to an element, 41 for each of
/// `F'`'s columns and each field span and one for each lane span (`spanElements`), and its `ℓz`.
fn fit(assembly: &LaneAssembly) -> (usize, u32) {
    let layout = assembly.layout();
    let (head, spans) = layout.spans().expect("a span layout");
    let lanes = spans.iter().filter(|&&s| s == Span::Lane).count();
    ((41 * (head - 1 + spans.len() - lanes) + lanes).div_ceil(64), layout.columns().trailing_zeros())
}

fn cells(ccs: &Ccs) -> usize {
    ccs.matrices().iter().map(Vec::len).sum()
}

/// Lean's whole-run blocks of a kind (`pgl-memory-run`): the step block of its Nebula steps `n`,
/// the close block, the step block's metadata, the geometry both are of and the shape of the
/// application they leave free.
struct Lean {
    meta: Value,
    step: LeanBlock,
    close: LeanBlock,
    g: MemoryGeometry,
    n: usize,
    app: AppShape,
}

/// The geometry a block's metadata gives.
fn geometry(meta: &Value) -> MemoryGeometry {
    let g = |k: &str| num(&meta["geometry"][k]);
    MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") }
}

/// The runs of a block's own columns by span, as its metadata lists them.
fn spans(block: &Value) -> Vec<(Span, usize)> {
    block["spans"]
        .as_array()
        .expect("the span runs")
        .iter()
        .map(|r| {
            let span = match r["span"].as_str() {
                Some("lane") => Span::Lane,
                Some("field") => Span::Field,
                other => panic!("a span of {other:?}"),
            };
            (span, num(&r["len"]))
        })
        .collect()
}

/// The block `pgl-memory-run` wrote to `dir` as `<kind>.bin` files beside its metadata, on `words`
/// private words and Lean's spans.
fn block_of(dir: &Path, meta: &Value, kind: &str, words: usize) -> LeanBlock {
    let schema = format!("pgl-vectors/memory_run/{kind}/v1");
    assert_eq!(meta["schema"].as_str(), Some(schema.as_str()), "the {kind} block's schema");
    let file = |key: &str| read(dir, meta["files"][key].as_str().unwrap_or_else(|| panic!("no `files.{key}`")));
    LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), words, &spans(&meta[kind])).expect("Lean's block loads")
}

/// Lean's blocks of the geometry `name` under `dir` on their spans, as `live::packages` loads them:
/// `step/step_<name>.json` and `close/close_<name>.json`, each beside its block's files, timed. The
/// step block's words are its steps' chained (`RunWords.chainCount`) and the close block's the
/// final memory's and the final state's (`CloseWords.count`).
fn memory_blocks(dir: &Path, name: &str) -> Lean {
    let t = Instant::now();
    let (step_dir, close_dir) = (dir.join("step"), dir.join("close"));
    let meta: Value = serde_json::from_slice(&read(&step_dir, &format!("step_{name}.json"))).expect("the step block's metadata");
    let close_meta: Value = serde_json::from_slice(&read(&close_dir, &format!("close_{name}.json"))).expect("the close block's metadata");
    let g = geometry(&meta);
    assert_eq!(geometry(&close_meta), g, "{name}: both blocks are of one geometry");
    let layout = &meta["step"]["layout"];
    let app = AppShape { width: num(&layout["app_width"]), aux: num(&layout["app_aux"]) };
    let n = num(&layout["steps"]);
    assert_eq!(num(&close_meta["close"]["layout"]["app_width"]), app.width, "{name}: both blocks leave one state width free");
    let step = block_of(&step_dir, &meta, "step", RunWords::new(g).chain_count(app, n));
    let close = block_of(&close_dir, &close_meta, "close", CloseWords::new(g).count(app.width));
    println!("{name}: Lean's step block of {n} steps, of the geometry's {}, and its close block, loaded in {:.1} s (measured)", g.n, secs(t));
    Lean { meta, step, close, g, n, app }
}

/// The check a row of the step block belongs to, by the checks' rows in order (`RunBlock.checks`):
/// the two state digests, then each step's three.
fn check_of(meta: &Value, row: usize) -> String {
    let step = ["ops chain", "eta", "rows"];
    let mut end = 0;
    for (i, n) in meta["step"]["checks"]["rows"].as_array().expect("the checks' rows").iter().enumerate() {
        end += num(n);
        if row < end {
            return match i {
                0 => "state in".into(),
                1 => "state out".into(),
                i => format!("step {}'s {}", (i - 2) / step.len(), step[(i - 2) % step.len()]),
            };
        }
    }
    "past the checks".into()
}

/// The check of the step block's first row that fails on the block's words from `z`, or `None`
/// when every row of the step block holds.
fn failing_check(lean: &Lean, z: &[Fq], words: &[Fq]) -> Option<String> {
    match lean.step.assignment(z, words) {
        Ok(_) => None,
        Err(PackageError::Row { row }) => Some(check_of(&lean.meta, row)),
        Err(e) => panic!("{e:?}"),
    }
}

/// Why the joined block's rows fail on the words from `z`: the step block's first failing row and
/// its check, or else an application row.
fn diagnose(lean: &Lean, z: &[Fq], words: &[Fq]) -> String {
    match failing_check(lean, z, words) {
        Some(check) => format!("a row of the step block's {check} check fails"),
        None => "an application row fails".to_owned(),
    }
}

/// A geometry's circuits: a run's rows, a copy a step, joined to Lean's step block of `n` steps and
/// attached to `F'` on their spans, and the close block attached to `F'` on its own, each with its
/// key and its prover setup. Starstream's circuit is one a WASM size, so one serves every run of a
/// size.
struct Circuit {
    block: Block,
    n: usize,
    assembly: LaneAssembly,
    key: LaneIvcKey,
    setup: LaneSetup,
    close: LaneAssembly,
    close_key: LaneIvcKey,
    close_setup: LaneSetup,
}

/// `block` joined to Lean's step block and attached to `F'` on their spans, and the close block
/// attached to `F'`, timed, then their keys and prover setups. The ring elements each takes with
/// `F'`'s and its `ℓz` are computed by the assembly, and the joined block's past the step block's
/// alone are the application's cells of its steps (DR-037's table).
fn circuit(name: &str, block: Block, lean: &Lean) -> Circuit {
    let t = Instant::now();
    let together = block.join(lean.step.clone(), lean.n).expect("the cells read the step block's view");
    let (s, used, n) = (block.stats(), num(&lean.meta["step"]["block"]["used_rows"]), lean.n);
    println!("{name}: joined in {:.1} s (measured): {} rows, the step block's {used} then {n} copies of {}, {} local columns, the step block's {} then {n} copies of {}, and {} cells, the step block's {} first", secs(t), used + n * s.rows, s.rows, lean.step.columns() + n * block.spans().len(), lean.step.columns(), block.spans().len(), cells(together.ccs()), cells(lean.step.ccs()));

    let t = Instant::now();
    let package = fprime();
    let first = LaneAssembly::new(package.clone(), lean.step.clone(), lean.step.spans()).expect("the step block fits v1 on its spans");
    let alone = fit(&first);
    drop(first);
    let close_spans = lean.close.spans().to_vec();
    let close = LaneAssembly::new(package.clone(), lean.close.clone(), &close_spans).expect("the close block fits v1 on its spans");
    let spans = together.spans(block.spans());
    let assembly = LaneAssembly::new(package, together, &spans).expect("the joined block fits v1 on its spans");
    let (elements, ellz) = fit(&assembly);
    let lanes = spans.iter().filter(|&&s| s == Span::Lane).count();
    println!("{name}: attached in {:.1} s (measured): {} own columns, {} field values on 41 lanes and {lanes} on one lane, take {elements} of 2^19 ring elements with F''s at ℓz = {ellz}; the step block alone {} at ℓz = {}, so the application's cells of {n} steps take {}; the close block {:?} (computed by the assembly)", secs(t), spans.len(), spans.len() - lanes, alone.0, alone.1, elements.saturating_sub(alone.0), fit(&close));

    println!("{name}: 1-minute load {} before the setups", load());
    let t = Instant::now();
    let key = LaneIvcKey::new(assembly.clone(), seed());
    let setup = key.prover_setup();
    let close_key = LaneIvcKey::new(close.clone(), seed());
    let close_setup = close_key.prover_setup();
    let pp: Vec<String> = key.lane_key().pp().words().iter().map(|w| format!("{:016x}", w.get())).collect();
    println!("{name}: setups {:.1} s (measured, both keys and their prover setups), pp {}, load {}", secs(t), pp.join(" "), load());
    for (what, key, setup) in [("the joined block", &key, &setup), ("the close block", &close_key, &close_setup)] {
        let shape = key.lane_key().shape();
        println!("{name}: {what}: m = 2^{}, ℓz = {}, κ = {}, the witness's live elements {} of {} (computed)", shape.ell1(), shape.ellz(), shape.kappa(), setup.live_elements(), shape.m());
    }
    assert_eq!(close_key.lane_key().shape().m(), key.lane_key().shape().m(), "{name}: both circuits have v1's blocks");
    Circuit { block, n, assembly, key, setup, close, close_key, close_setup }
}

/// `block`, another run's rows, is `c`'s circuit: the same CCS, spans, view and counts.
fn same_circuit(name: &str, block: &Block, c: &Circuit) {
    let same = block.circuit().ccs() == c.block.circuit().ccs() && block.spans() == c.block.spans() && block.view() == c.block.view() && block.stats() == c.block.stats();
    assert!(same, "{name}'s rows are the circuit's");
}

/// The run's next step on `inputs`, timed: its seconds. On a failing row it panics with `why`.
fn step(name: &str, ivc: &mut LaneIvc<'_>, inputs: &[Secret<Fq>], why: impl FnOnce() -> String) -> f64 {
    let k = ivc.steps();
    let what = match k {
        0 => "the block's program and rows on secrets and F''s witness, no fold".to_owned(),
        k => format!("the fold of step {}, then the block's program and rows on secrets and F''s witness", k - 1),
    };
    let t = Instant::now();
    match ivc.step(inputs) {
        Ok(()) => {
            let s = secs(t);
            println!("{name}: step {k}: {s:.3} s (measured, {what}), load {}", load());
            s
        }
        Err(IvcError::Execute(ExecuteError::Unsatisfied)) => panic!("{name}: step {k}: {}", why()),
        Err(e) => panic!("{name}: step {k}: {e:?}"),
    }
}

/// A run's kind: a WASM run, or the interleaving, whose block is 8 steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Wasm,
    Interleaving,
}

/// The run at `dir`, read and converted, with its rows checked to be `c`'s circuit: Starstream's
/// circuit is one a WASM size, so one serves every run of a size.
fn run_of(dir: &Path, c: &Circuit) -> Run {
    let (run, block) = convert(dir);
    same_circuit(&run.name, &block, c);
    run
}

/// `run` without its last `last` steps, as a prover that stops early exports it: a run of fewer
/// steps whose honest witness and claim hold, while its final state is not terminal. The export's
/// statement stays the whole run's, which `prove_run` then leaves unchecked.
fn without_last(run: &Run, last: usize) -> Run {
    let mut short = run.clone();
    short.steps.truncate(run.steps.len() - last);
    short.ops.truncate(short.steps.len());
    short
}

/// A run proved whole: its two IVC runs before their last folds, and what its claim reads.
struct ProvedRun<'a> {
    name: String,
    ivc: LaneIvc<'a>,
    close: LaneIvc<'a>,
    /// The Nebula steps of an IVC step of the step run, the circuit's step block's.
    n: usize,
    /// Each IVC step's time, the fold of the step before it included, the step run's blocks and
    /// then the close (measured).
    steps: Vec<f64>,
    plan: MemoryPlan,
    state: Vec<String>,
    initial: Vec<Fq>,
    final_state: Vec<Fq>,
    final_ts: Fq,
    final_root: [Fq; 4],
    z0: [Fq; 4],
    zn: [Fq; 4],
    claim_state: [Fq; 4],
}

impl ProvedRun<'_> {
    fn claim(&self) -> WholeRunClaim<'_> {
        WholeRunClaim { initial: &self.initial, final_state: &self.final_state, final_ts: self.final_ts, final_root: self.final_root }
    }

    fn step_run(&self) -> IvcRun {
        IvcRun { steps: self.ivc.steps(), z0: self.z0, zn: self.zn }
    }

    fn close_run(&self) -> IvcRun {
        IvcRun { steps: self.close.steps(), z0: self.zn, zn: self.claim_state }
    }

    /// The run as a node holds it under `c`'s keys.
    fn statement<'b>(&'b self, c: &'b Circuit) -> TransactionRun<'b> {
        TransactionRun { key: &c.key, close_key: &c.close_key, n: self.n, plan: &self.plan, names: &self.state, run: self.step_run(), close: self.close_run(), claim: self.claim() }
    }

    /// The final state's word `name`.
    fn last(&self, name: &str) -> Fq {
        self.final_state[self.state.iter().position(|n| n == name).unwrap_or_else(|| panic!("{} has no state word {name}", self.name))]
    }

    /// The final state's four words `name[0]` to `name[3]`.
    fn last4(&self, name: &str) -> [Fq; 4] {
        core::array::from_fn(|i| self.last(&format!("{name}[{i}]")))
    }
}

/// `words` on secrets, a block's of the run's steps `steps`, as a step's private inputs, refused by
/// the IVC at its next step, and the step block's check that fails first on them from the step's
/// input state, or `None` when every row of the step block holds.
#[allow(clippy::too_many_arguments)]
fn refused(name: &str, ivc: &mut LaneIvc<'_>, run: &Run, block: &Block, lean: &Lean, steps: Range<usize>, words: &[Fq], what: &str) -> Option<String> {
    let k = ivc.steps();
    assert_eq!(ivc.step(&secret_inputs(block, run, steps, words)), Err(IvcError::Execute(ExecuteError::Unsatisfied)), "{name}: step {k}: {what}");
    let check = failing_check(lean, ivc.state(), words);
    println!("{name}: step {k}: {what}: refused, {}", check.as_ref().map_or_else(|| "every row of the step block holds".to_owned(), |c| format!("the step block's {c} check fails")));
    check
}

/// The transaction `tx`'s run `run` proved whole (DR-037): its step run, an IVC step a block of
/// `c`'s `n` steps in order from the digest of its first `app_in` and the plan's start carry, then
/// its close, one IVC step from the step run's last state. Both blocks' words are the honest
/// prover's (`Run::witness`, on secrets for the steps and on public values for the checks), and
/// each step's `z_{k+1}` is the digest of its block's last `app_out` and carry out, the next
/// block's `z_k`. Refused on the way, each with the check that fails:
///
/// - A WASM run, at its first step: a wrong slot word.
/// - The interleaving: in its first block of 8, steps 2 and 3 swapped and an `app_out` word changed
///   at step 5.
/// - A run of two blocks or more, at block 0: blocks 0 and 1 swapped, block 1's words at step 0; at
///   step 1, a carry changed between the blocks, block 1's carry in with its timestamp one more;
///   and of three or more, block 1 dropped, block 2's words at step 1.
///
/// Then the run's claim passes `whole_run_checks` at `n`, while no step, another initial state on
/// the proven `z_0`, a close of two steps, a close that does not start at the step run's `z_n` and
/// another final root are each refused.
fn prove_run<'a>(tx: &str, kind: Kind, run: &Run, c: &'a Circuit, lean: &Lean, cpu: &'a Cpu) -> ProvedRun<'a> {
    let (g, n, block) = (&lean.g, c.n, &c.block);
    let (app, layout) = (block.app(), RunWords::new(*g));
    let name = format!("{tx} {}", run.name);
    assert_eq!(run.geometry, *g, "the export's geometry is the blocks'");
    assert_eq!(app, lean.app, "the application's shape is the blocks'");
    let plan = run.plan().expect("the export's plan");
    let total = run.steps.len();
    assert_eq!(total % n, 0, "{name}: blocks of {n} steps tile the run's {total} steps");

    let t = Instant::now();
    let public = run.witness::<Fq>(&plan, n).expect("the run's honest words");
    println!("{name}: the honest prover's words, {} blocks of {n} steps and the close: {:.3} s (measured)", public.blocks.len(), secs(t));
    let t = Instant::now();
    let secret = run.witness::<Secret<Fq>>(&plan, n).expect("the run's honest words");
    println!("{name}: the same on secrets: {:.3} s (measured)", secs(t));
    let on_secrets = secret.public();
    assert_eq!((&on_secrets.states, on_secrets.claim_state, on_secrets.final_ts, on_secrets.final_root), (&public.states, public.claim_state, public.final_ts, public.final_root), "{name}: the run's public words, on secrets and on public values");

    let states = |k: usize| {
        let z = &run.steps[k];
        let at = |r: &Range<u32>| z[r.start as usize..r.end as usize].to_vec();
        (at(&run.app_in), at(&run.app_out))
    };
    let (initial, final_state) = (states(0).0, states(total - 1).1);
    let step_of = |j: usize| step_words(g, app, n, &public.blocks[j / n], j % n);
    assert_eq!(public.states[0], run_state_digest(&initial, &plan.run_start_words()), "{name}: z_0, the digest of the first app_in and the plan's start carry");
    assert_eq!(step_of(0)[..CARRY], plan.run_start_words(), "{name}: the first step's carry in is the plan's start carry");
    for j in 1..total {
        assert_eq!(states(j).0, states(j - 1).1, "{name}: step {j}'s app_in is step {}'s app_out", j - 1);
        assert_eq!(step_of(j)[..CARRY], step_of(j - 1)[CARRY..2 * CARRY], "{name}: step {j}'s carry in is step {}'s carry out", j - 1);
    }

    let mut ivc = LaneIvc::start(&c.assembly, &c.setup, cpu, &public.states[0]).expect("the step run starts");
    let mut steps = Vec::new();
    let state_in = Some("state in".to_owned());
    for (b, words) in public.blocks.iter().enumerate() {
        let at = b * n..(b + 1) * n;
        if b == 0 && kind == Kind::Wasm {
            let mut wrong = words.clone();
            let &(v, word) = block.view().iter().find(|(v, _)| run.op_slots.contains(v)).expect("the rows read a slot word");
            wrong[layout.chained(app, n, 0, word)] = Fq::ONE - run.steps[0][v as usize];
            refused(&name, &mut ivc, run, block, lean, at.clone(), &wrong, "a wrong slot word");
        }
        if b == 0 && kind == Kind::Interleaving {
            // Two padding steps with the same operations and states differ only in their carries,
            // so swapping them fails a row of the step block and not an application row.
            let mut swapped = words.clone();
            for (j, from) in [(2, 3), (3, 2)] {
                for (w, x) in step_words(g, app, n, words, from).into_iter().enumerate() {
                    swapped[layout.chained(app, n, j, w)] = x;
                }
            }
            let check = refused(&name, &mut ivc, run, block, lean, at.clone(), &swapped, "steps 2 and 3 swapped");
            if run.ops[2] == run.ops[3] && states(2) == states(3) {
                assert!(check.is_some(), "{name}: steps 2 and 3, padding, swapped: a row of the step block fails");
            }
            let &(_, word) = block.view().iter().find(|(v, _)| run.app_out.contains(v)).expect("the rows read app_out");
            let mut changed = words.clone();
            changed[layout.chained(app, n, 5, word)] += Fq::ONE;
            assert_eq!(refused(&name, &mut ivc, run, block, lean, at.clone(), &changed, "app_out changed at step 5"), None, "{name}: the step block's rows hold on it");
            let five: Vec<Secret<Fq>> = step_words(g, app, n, &changed, 5).into_iter().map(Secret::new).collect();
            assert_eq!(block.circuit().execute(&[], &block.step_inputs(run, 5, &five)).err(), Some(ExecuteError::Unsatisfied), "{name}: the reason, an application row of step 5 fails");
        }
        if b == 0 && public.blocks.len() > 1 {
            assert_eq!(refused(&name, &mut ivc, run, block, lean, n..2 * n, &public.blocks[1], "blocks 0 and 1 swapped, block 1's words at step 0"), state_in, "{name}: z_0 is not block 1's");
        }
        if b == 1 {
            let mut changed = words.clone();
            changed[layout.chained(app, n, 0, 1)] += Fq::ONE;
            assert_eq!(refused(&name, &mut ivc, run, block, lean, at.clone(), &changed, "a carry changed between blocks, block 1's timestamp in one more"), state_in, "{name}: z_1 is not of that carry");
            if let Some(third) = public.blocks.get(2) {
                assert_eq!(refused(&name, &mut ivc, run, block, lean, 2 * n..3 * n, third, "block 1 dropped, block 2's words at step 1"), state_in, "{name}: z_1 is not block 2's");
            }
        }

        let t = Instant::now();
        let inputs = block.private_inputs(run, at.clone(), &secret.blocks[b]);
        println!("{name}: block {b}: the step's private inputs on secrets: {:.3} s (measured)", secs(t));
        let zk = ivc.state().to_vec();
        steps.push(step(&name, &mut ivc, &inputs, || diagnose(lean, &zk, words)));
        drop(inputs);
        let last = step_words(g, app, n, words, n - 1);
        assert_eq!(ivc.state(), run_state_digest(&states(at.end - 1).1, &last[CARRY..2 * CARRY]), "{name}: z_{}, the digest of block {b}'s last app_out and carry out", ivc.steps());
        assert_eq!(ivc.state(), public.states[b + 1], "{name}: z_{} is the honest run's", ivc.steps());
    }

    let blocks = public.blocks.len();
    assert_eq!(ivc.steps() as usize * n, total, "{name}: an IVC step a block of {n} steps");
    let close_name = format!("{name}, the close");
    let mut close = LaneIvc::start(&c.close, &c.close_setup, cpu, ivc.state()).expect("the close starts");
    steps.push(step(&close_name, &mut close, &secret.close, || "a row of the close block fails on the honest words".to_owned()));
    assert_eq!(close.state(), public.claim_state, "{close_name}: it ends at the honest run's claim state");
    assert_eq!(close.state(), claim_digest(&final_state, public.final_ts, &public.final_root, &plan.d_init()), "{close_name}: the claim digest of the final state, timestamp and root and the plan's D_init");
    // `Run::read` checks the export's statement against the run it reads, so a shortened run has
    // none of its own.
    if run.statement.steps == total as u64 {
        assert_eq!(Fq::reduce(run.statement.final_ts), public.final_ts, "{name}: the export's statement's final timestamp is our carry's");
    }

    let proved = ProvedRun { name, ivc, close, n, steps, plan, state: run.state.clone(), initial, final_state, final_ts: public.final_ts, final_root: public.final_root, z0: public.states[0], zn: public.states[blocks], claim_state: public.claim_state };
    let (step_run, close_run, claim) = (proved.step_run(), proved.close_run(), proved.claim());
    let t = Instant::now();
    let checks = |run: &IvcRun, close: &IvcRun, claim: &WholeRunClaim<'_>| whole_run_checks(&proved.plan, n, run, close, claim);
    assert_eq!(checks(&step_run, &close_run, &claim), Ok(()), "{}: the run's claim of {} steps of {n}, at its final timestamp, on our memory's root", proved.name, step_run.steps);
    println!("{}: whole_run_checks: {:.6} s (measured)", proved.name, secs(t));
    assert_eq!(checks(&IvcRun { steps: 0, ..step_run }, &close_run, &claim), Err(WholeRunReject::Steps), "{}: no step", proved.name);
    let mut other = proved.initial.clone();
    other[0] += Fq::ONE;
    assert_eq!(checks(&step_run, &close_run, &WholeRunClaim { initial: &other, ..claim }), Err(WholeRunReject::Start), "{}: another initial state on the proven z_0", proved.name);
    assert_eq!(checks(&step_run, &IvcRun { steps: 2, ..close_run }, &claim), Err(WholeRunReject::CloseSteps), "{}: a close of two steps", proved.name);
    assert_eq!(checks(&step_run, &IvcRun { z0: proved.claim_state, ..close_run }, &claim), Err(WholeRunReject::Link), "{}: a close that does not start at the step run's z_n", proved.name);
    let mut root = proved.final_root;
    root[0] += Fq::ONE;
    assert_eq!(checks(&step_run, &close_run, &WholeRunClaim { final_root: root, ..claim }), Err(WholeRunReject::Claim), "{}: another final root against the proven close", proved.name);
    proved
}

/// v1's prover key for runs of `blocks` blocks, timed: it commits the Ajtai key once a process.
fn prover_key(name: &str, blocks: usize) -> ProverKey {
    println!("{name}: 1-minute load {} before the compression key", load());
    let t = Instant::now();
    let prover = ProverKey::new(&seed(), blocks).expect("v1's prover key");
    println!("{name}: compression key: {:.1} s (measured, the commitment to the Ajtai key of 2^{} blocks), load {}, ends at {:.3}", secs(t), blocks.trailing_zeros(), load(), unix());
    prover
}

/// v1's pinned verification key for runs of `blocks` blocks, which `prover`'s is.
fn pinned(prover: &ProverKey, blocks: usize) -> VerificationKey {
    let pinned = VerificationKey::new(&seed(), blocks).expect("v1's pinned verification key");
    assert_eq!(prover.verification_key(), &pinned, "the prover key's verification key is the pinned one");
    pinned
}

/// `finish` on one IVC run, timed, and its final proof, which reads back from its bytes and
/// verifies on `z_0` and `z_n`, while another `z_n` is refused. `live` is its setup's live
/// elements.
fn final_proof(name: &str, key: &LaneIvcKey, ivc: LaneIvc<'_>, z0: &[Fq], zn: &[Fq], live: usize) {
    let steps = ivc.steps();
    let t = Instant::now();
    let proof = ivc.finish().expect("the fold").expect("a proof");
    println!("{name}: finish: {:.3} s (measured, the fold of step {} and the witness's export), load {}", secs(t), steps - 1, load());
    let bytes = proof.to_bytes();
    assert_eq!(LaneFinalProof::from_bytes(key, steps, &bytes).as_ref(), Ok(&proof), "{name}: the proof reads back");
    println!("{name}: final proof {} bytes (measured), {} of them the witness's {live} elements (computed: 512 each)", bytes.len(), 512 * live);
    let t = Instant::now();
    assert_eq!(verify_lane_ivc(key, steps, z0, zn, Some(&bytes)), Ok(()), "{name}: the honest run of {steps} steps");
    println!("{name}: verification: {:.3} s (measured), load {}", secs(t), load());
    let mut other = zn.to_vec();
    other[0] += Fq::ONE;
    assert_eq!(verify_lane_ivc(key, steps, z0, &other, Some(&bytes)), Err(IvcReject::OutputHash), "{name}: another z_{steps}");
}

/// The run's two IVC runs compressed in one argument before their last folds under v1's prover key
/// and verified under v1's pinned verification key, as a node verifies them, timed, twice, since a
/// process's first proof of a size also derives Akita's setup for it, and another `z_n` refused.
/// Then each one's final proof (`final_proof`).
fn finish(proved: ProvedRun<'_>, c: &Circuit) {
    let ProvedRun { name, ivc, close, z0, zn, claim_state, .. } = proved;
    let (steps, close_steps) = (ivc.steps(), close.steps());
    let blocks = c.key.lane_key().shape().m();
    let prover = prover_key(&name, blocks);
    let pinned = pinned(&prover, blocks);
    let t = Instant::now();
    let compressed = compress_lane_ivc(&prover, &[(&c.key, &ivc), (&c.close_key, &close)]).expect("the run's compressed final proof").to_bytes();
    println!("{name}: compression of the step run and the close: {:.1} s (measured), {} bytes (measured), load {}, ends at {:.3}", secs(t), compressed.len(), load(), unix());
    drop(prover);
    let statements = [RunStatement { key: &c.key, steps, z0: &z0, zn: &zn }, RunStatement { key: &c.close_key, steps: close_steps, z0: &zn, zn: &claim_state }];
    for pass in ["first", "second"] {
        let t = Instant::now();
        assert_eq!(verify_lane_ivc_compressed(&pinned, &statements, &compressed), Ok(()), "the compressed final proof of {steps} steps and its close");
        println!("{name}: compressed verification, {pass}: {:.3} s (measured), load {}", secs(t), load());
    }
    let mut other = zn;
    other[0] += Fq::ONE;
    let refused = verify_lane_ivc_compressed(&pinned, &[RunStatement { zn: &other, ..statements[0] }, statements[1]], &compressed);
    assert!(matches!(refused, Err(CompressedReject::Argument(CompressError::Rejected(_)))), "another z_{steps}: {refused:?}");

    final_proof(&format!("{name}, the step run"), &c.key, ivc, &z0, &zn, c.setup.live_elements());
    final_proof(&format!("{name}, the close"), &c.close_key, close, &zn, &claim_state, c.close_setup.live_elements());
}

/// The directory of the export's run `run` of the transaction `tx`, which [`Run::read`] reads.
fn run_dir(root: &Path, tx: &str, run: &str) -> PathBuf {
    root.join(tx).join(run)
}

/// The Nebula steps of the step block of the geometry `name`, an IVC step: one at every WASM size,
/// and the interleaving's 8 (DR-033's item 7).
fn steps_of(name: &str) -> usize {
    match name {
        "micro" | "small" | "medium" | "large" => 1,
        "interleaving" => 8,
        _ => panic!("no step block of {name}"),
    }
}

/// Lean's blocks of the geometry `name` from `dir`, the step block of the steps `steps_of` gives,
/// and the circuits of `block`, a run's rows, joined to it.
fn circuit_of(test: &str, name: &str, dir: &Path, block: Block) -> (Lean, Circuit) {
    let lean = memory_blocks(dir, name);
    assert_eq!(lean.n, steps_of(name), "{name}: Lean's step block of {} steps", steps_of(name));
    let c = circuit(test, block, &lean);
    (lean, c)
}

/// The export's runs `runs`, each its transaction, its run's directory and its statement's steps
/// and final timestamp, all of one kind at the geometry `name`, each proved whole as one IVC step a
/// block of `n` steps with its close, then compressed, on one circuit, a run's rows joined to
/// Lean's step block of the geometry from `PGL_MEMORY_<NAME>` (Starstream's circuit is one a size).
/// `counts` checks the first run's conversion. Every phase prints its time and the 1-minute load.
fn runs_of(test: &str, name: &str, kind: Kind, runs: &[(&str, &str, (u64, u64))], counts: impl FnOnce(&Run, &Block)) {
    let root = env_dir("PGL_STARSTREAM_EXPORT", test);
    let lean_dir = env_dir(&memory_var(name), test);
    let dirs: Vec<(&str, PathBuf, (u64, u64))> = runs.iter().map(|&(tx, run, statement)| (tx, run_dir(&root, tx, run), statement)).collect();
    let (first, block) = convert(&dirs[0].1);
    counts(&first, &block);
    let (lean, c) = circuit_of(test, name, &lean_dir, block);
    let cpu = Cpu::default();
    let mut first = Some(first);
    for (tx, dir, (steps, final_ts)) in &dirs {
        let run = first.take().unwrap_or_else(|| run_of(dir, &c));
        assert_eq!((run.statement.steps, run.statement.final_ts), (*steps, *final_ts), "{tx} {}'s statement: its steps and its active ports", run.name);
        let proved = prove_run(tx, kind, &run, &c, &lean, &cpu);
        finish(proved, &c);
    }
    println!("{test}: 1-minute load {} at the end", load());
}

/// The Small WASM runs of the export: the create transaction's `Utxo(0)` and `Coord(1)`, one step of
/// 672 trace rows each, and the counter transaction's `Utxo(0)` and `Coord(1)`, three each (1,912
/// and 1,863 trace rows, read from the export). The circuit's counts are H7a's: the bits a row
/// checks and the repeats of those rows, the words declared `Boolean` without a bit row, the
/// unreferenced private words, the S-boxes, and the 403,200 slot words the rows read, offsets 0 to
/// 46 of every slot and the written value of 4,704.
#[test]
#[ignore = "two setups, twelve steps, eight folds and four compressions at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Small blocks (PGL_MEMORY_SMALL): run in release"]
fn wasm_small() {
    let runs = [("create", "wasm3_utxo0_small", (1, 854)), ("create", "wasm1_coord1_small", (1, 191)), ("counter", "wasm3_utxo0_small", (3, 7_542)), ("counter", "wasm1_coord1_small", (3, 8_109))];
    runs_of("wasm_small", "small", Kind::Wasm, &runs, |run, block| {
        let s = block.stats();
        assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (1_961_280, 34_944, 59_136, 258_335, 9_912), "H7a's counts");
        let slots = block.view().iter().filter(|(v, _)| run.op_slots.contains(v)).count();
        assert_eq!(slots, 403_200, "the slot words the rows read");
    });
}

/// The Micro WASM run of the export: the Micro transaction's `Coord(1)`, a script counting to 51
/// in a loop, 1,615 trace rows in three Micro steps of 800
/// (`starstream-export.patch`'s `micro_transaction_prove_and_verify`), on Lean's Micro blocks of 47
/// state words. The circuit's counts are the converter's, its bits the export's bit rows less their
/// repeats and its S-boxes those of the export's application rows (H7a's checker, `h7-check`).
#[test]
#[ignore = "two setups, four steps, two folds and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Micro blocks (PGL_MEMORY_MICRO): run in release"]
fn wasm_micro() {
    runs_of("wasm_micro", "micro", Kind::Wasm, &[("micro", "wasm1_coord1_micro", (3, 8_327))], |run, block| {
        let s = block.stats();
        assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (2_334_784, 41_600, 70_400, 307_615, 11_800), "the converter's counts");
        assert_eq!((s.bits + s.repeated_bit_rows, s.sboxes), (2_376_384, 11_800), "the bit rows and S-boxes of the export's application rows, H7a's checker's");
        let slots = block.view().iter().filter(|(v, _)| run.op_slots.contains(v)).count();
        assert_eq!(slots, 473_600, "the slot words the rows read");
    });
}

/// The Medium WASM run of the export: the Medium transaction's `Coord(1)`, an empty script beside
/// 116 additions it never runs, 25 trace rows in two Medium steps of 664
/// (`starstream-export.patch`'s `medium_transaction_prove_and_verify`), a step an IVC step on
/// Lean's Medium step block of one step and 47 state words
/// (`pgl-memory-run step medium 47 DIR 1`). The circuit's counts are the converter's, its bits the
/// export's bit rows less their repeats and its S-boxes those of the export's application rows
/// (H7a's checker, `h7-check`).
#[test]
#[ignore = "two setups, three steps, two folds and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Medium blocks (PGL_MEMORY_MEDIUM): run in release"]
fn wasm_medium() {
    runs_of("wasm_medium", "medium", Kind::Wasm, &[("medium", "wasm1_coord1_medium", (2, 76))], |run, block| medium_large_counts(run, block, 76));
}

/// The Large WASM run of the export: the Large transaction's `Coord(1)`, the empty script beside
/// 244 additions, 25 trace rows in four Large steps of 664
/// (`large_transaction_prove_and_verify`), a step an IVC step on Lean's Large step block of one
/// step and 47 state words (`pgl-memory-run step large 47 DIR 1`), as Medium.
#[test]
#[ignore = "two setups, five steps, two folds and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Large blocks (PGL_MEMORY_LARGE): run in release"]
fn wasm_large() {
    runs_of("wasm_large", "large", Kind::Wasm, &[("large", "wasm1_coord1_large", (4, 76))], |run, block| medium_large_counts(run, block, 77));
}

/// The circuit's counts at Medium and Large, whose steps are both of 664 trace rows: the
/// converter's, the bit rows and S-boxes of the export's application rows, H7a's checker's, and
/// the slot words the rows read, `per_slot` of each of the 5,312 slots, one more at Large, whose
/// addresses are a bit wider.
fn medium_large_counts(run: &Run, block: &Block, per_slot: usize) {
    let s = block.stats();
    assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (1_937_936, 34_528, 58_432, 255_255, 9_794), "the converter's counts");
    assert_eq!((s.bits + s.repeated_bit_rows, s.sboxes), (1_972_464, 9_794), "the bit rows and S-boxes of the export's application rows, H7a's checker's");
    let slots = block.view().iter().filter(|(v, _)| run.op_slots.contains(v)).count();
    assert_eq!(slots, 5_312 * per_slot, "the slot words the rows read");
}

/// The interleaving runs of the export, 8 steps of 16 trace rows one step of the IVC on Lean's
/// interleaving step block of the 8 steps chained and 32 state words: the create transaction's, 8
/// steps with its 164 active ports on the first and the other 7 padding, and the counter
/// transaction's, 16 steps of 160 packed rows and 96 of padding (read from the export).
#[test]
#[ignore = "two setups, five steps, four folds and two compressions on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's interleaving blocks (PGL_MEMORY_INTERLEAVING): run in release"]
fn interleaving() {
    runs_of("interleaving", "interleaving", Kind::Interleaving, &[("create", "interleaving", (8, 164)), ("counter", "interleaving", (16, 2_289))], |run, block| {
        assert_eq!(block.stats().sboxes, 5_664, "the native S-boxes of a step");
        let slots = block.view().iter().filter(|(v, _)| run.op_slots.contains(v)).count();
        assert_eq!(slots, 34_576, "the slot words the rows read");
    });
}

/// A transaction of the export: its `transaction.json`, and its runs' directories, as it lists
/// them, each WASM run's with its coroutine in the proof's order, then the interleaving's.
struct TxDirs {
    name: String,
    tx: Transaction,
    wasm: Vec<(Coroutine, PathBuf)>,
    il: PathBuf,
}

fn tx_dirs(root: &Path, name: &str) -> TxDirs {
    let tx = Transaction::read(&root.join(name).join("transaction.json")).unwrap_or_else(|e| panic!("{name}'s transaction.json: {e}"));
    let dir = |run: &RunEntry| run_dir(root, name, &run.name);
    let wasm = tx.runs.iter().filter_map(|run| run.coroutine.map(|co| (co, dir(run)))).collect();
    let il = tx.runs.iter().filter(|run| run.coroutine.is_none()).map(dir).next().expect("an interleaving run");
    TxDirs { name: name.to_owned(), tx, wasm, il }
}

/// A transaction of the export proved, its runs in the proof's order.
struct ProvedTx<'a> {
    tx: Transaction,
    wasm: Vec<(Coroutine, ProvedRun<'a>)>,
    il: ProvedRun<'a>,
}

impl<'a> ProvedTx<'a> {
    /// The runs as a node holds them.
    fn runs<'b>(&'b self, wasm: &'b Circuit, il: &'b Circuit) -> TransactionRuns<'b> {
        TransactionRuns { wasm: self.wasm.iter().map(|(co, run)| (*co, run.statement(wasm))).collect(), interleaving: self.il.statement(il) }
    }

    /// Every run in the proof's order, the WASM runs then the interleaving.
    fn all(&self) -> Vec<&ProvedRun<'a>> {
        self.wasm.iter().map(|(_, run)| run).chain([&self.il]).collect()
    }
}

/// The IVC runs of `runs` in the argument's order, each run's step run then its close.
fn ivc_runs<'a: 'b, 'b>(runs: &'b [(&'b Circuit, &'b ProvedRun<'a>)]) -> Vec<(&'b LaneIvcKey, &'b LaneIvc<'a>)> {
    runs.iter().flat_map(|(c, run)| [(&c.key, &run.ivc), (&c.close_key, &run.close)]).collect()
}

/// Each run of the transaction proved by its kind's flow, the WASM runs, all of one size, on `wasm`
/// from `first`, the first WASM run, and the interleaving on `il` from its own, as Starstream proves
/// them (its circuit reused). Then what links them: each WASM run's final comm_chain is
/// Starstream's root of its coroutine, and the commitment of the statement and the roots, ours and
/// Starstream's, is the interleaving's final IO words.
fn prove_runs<'a>(dirs: TxDirs, wasm: (&'a Circuit, &Lean, Run), il: (&'a Circuit, &Lean, Run), cpu: &'a Cpu) -> ProvedTx<'a> {
    let TxDirs { name, tx, wasm: wasm_dirs, il: _ } = dirs;
    let (c, lean) = (wasm.0, wasm.1);
    let mut first = Some(wasm.2);
    let proved: Vec<(Coroutine, ProvedRun<'a>)> = wasm_dirs
        .iter()
        .map(|(co, dir)| {
            let run = first.take().unwrap_or_else(|| run_of(dir, c));
            (*co, prove_run(&name, Kind::Wasm, &run, c, lean, cpu))
        })
        .collect();
    let interleaving = prove_run(&name, Kind::Interleaving, &il.2, il.0, il.1, cpu);
    for (co, run) in &proved {
        assert_eq!(run.last4("COL_COMM_CHAIN"), tx.roots[&co.packed().expect("packs")], "{co:?}'s root is its run's final comm_chain");
    }
    assert_eq!(tx.roots.len(), proved.len(), "a root a WASM run");
    assert_eq!(transaction_commitment(&tx.statement, &tx.roots), Ok(tx.commitment), "our transaction commitment is Starstream's");
    assert_eq!(interleaving.last4("COL_IO"), tx.commitment, "the interleaving's final IO words are the commitment");
    ProvedTx { tx, wasm: proved, il: interleaving }
}

/// What a transaction's negatives take: the export, its WASM size and Lean's blocks' directories,
/// the circuits, the proved runs, their compressed final proof and v1's keys.
struct Whole<'a> {
    root: &'a Path,
    size: &'a str,
    wasm_dir: &'a Path,
    il_dir: &'a Path,
    wasm: &'a Circuit,
    il: &'a Circuit,
    proved: &'a ProvedTx<'a>,
    proof: &'a [u8],
    prover: &'a ProverKey,
    pinned: &'a VerificationKey,
    cpu: &'a Cpu,
}

/// The transaction `name` of the export proved whole, its WASM runs at the geometry `size`: the
/// circuits of a kind from its first run of that kind, on Lean's blocks of the kind, its runs by
/// their kinds' flows, one compressed final proof of all their IVC runs, timed, and its
/// verification with Starstream's checks across the runs, twice, timed. Then `negatives`.
fn transaction_whole(name: &str, size: &str, negatives: impl FnOnce(&Whole<'_>)) {
    let root = env_dir("PGL_STARSTREAM_EXPORT", name);
    let (wasm_dir, il_dir) = (env_dir(&memory_var(size), name), env_dir("PGL_MEMORY_INTERLEAVING", name));
    let dirs = tx_dirs(&root, name);
    let cpu = Cpu::default();
    let (wasm_first, block) = convert(&dirs.wasm[0].1);
    let (wasm_lean, wasm) = circuit_of(&format!("wasm_{size}"), size, &wasm_dir, block);
    let (il_first, block) = convert(&dirs.il);
    let (il_lean, il) = circuit_of("interleaving", "interleaving", &il_dir, block);
    let proved = prove_runs(dirs, (&wasm, &wasm_lean, wasm_first), (&il, &il_lean, il_first), &cpu);
    drop((wasm_lean, il_lean));

    let blocks = wasm.key.lane_key().shape().m();
    assert_eq!(il.key.lane_key().shape().m(), blocks, "both circuits have v1's blocks");
    let prover = prover_key(name, blocks);
    let pinned = pinned(&prover, blocks);
    let all: Vec<(&Circuit, &ProvedRun<'_>)> = proved.wasm.iter().map(|(_, run)| (&wasm, run)).chain([(&il, &proved.il)]).collect();
    let runs = ivc_runs(&all);
    let t = Instant::now();
    let proof = prove_transaction(&prover, &runs).expect("the transaction's compressed final proof");
    let compression = secs(t);
    drop(runs);
    let steps: Vec<f64> = all.iter().map(|(_, r)| r.steps.iter().sum()).collect();
    let ivc_steps: Vec<u32> = all.iter().map(|(_, r)| r.ivc.steps()).collect();
    println!("{name}: step runs of {ivc_steps:?} IVC steps, their steps and closes {steps:?} s, {:.3} s together, compression of the {} IVC runs {compression:.1} s, {} bytes (measured), load {}, ends at {:.3}", steps.iter().sum::<f64>(), 2 * all.len(), proof.len(), load(), unix());
    drop(all);

    let statements = proved.runs(&wasm, &il);
    for pass in ["first", "second"] {
        let t = Instant::now();
        assert_eq!(verify_transaction(&pinned, &proved.tx.statement, &statements, &proof), Ok(()), "the {name} transaction");
        println!("{name}: verification, {pass}: {:.3} s (measured, the claims, the links and the argument), load {}", secs(t), load());
    }
    negatives(&Whole { root: &root, size, wasm_dir: &wasm_dir, il_dir: &il_dir, wasm: &wasm, il: &il, proved: &proved, proof: &proof, prover: &prover, pinned: &pinned, cpu: &cpu });
    println!("{name}: 1-minute load {} at the end", load());
}

/// The IVC statements of `runs` in the argument's order, as the argument alone reads them.
fn statements_of<'a: 'b, 'b>(runs: &'b TransactionRuns<'a>) -> Vec<RunStatement<'b>> {
    runs.wasm.iter().map(|(_, run)| run).chain([&runs.interleaving]).flat_map(TransactionRun::statements).collect()
}

/// A broken link, refused: the first WASM run's final comm_chain changed, with its close's `z_n`
/// the claim digest of that state, so its claim holds and only the link fails. The argument alone
/// refuses that close too.
fn changed_root(w: &Whole<'_>) {
    let runs = w.proved.runs(w.wasm, w.il);
    let (co, run) = &w.proved.wasm[0];
    let mut broken = run.final_state.clone();
    broken[run.state.iter().position(|n| n == "COL_COMM_CHAIN[0]").expect("a comm_chain word")] += Fq::ONE;
    let broken_zn = claim_digest(&broken, run.final_ts, &run.final_root, &run.plan.d_init());
    let mut link = runs.wasm[0].1;
    link.claim.final_state = &broken;
    link.close.zn = broken_zn;
    let mut other = runs.clone();
    other.wasm[0] = (*co, link);
    assert_eq!(verify_transaction(w.pinned, &w.proved.tx.statement, &other, w.proof), Err(TransactionReject::Commitment), "{co:?}'s root changed");
    let refused = verify_lane_ivc_compressed(w.pinned, &statements_of(&other), w.proof);
    assert!(matches!(refused, Err(CompressedReject::Argument(CompressError::Rejected(_)))), "the argument on {co:?}'s changed claim digest: {refused:?}");
}

/// The create transaction whole, as Starstream proves it in its ledger's
/// `authorized_amount_transactions_prove_and_verify`: `Coord(1)` and `Utxo(0)` on the Small
/// circuits and the interleaving on its own, then one compressed final proof of the three runs' six
/// IVC runs, verified with Starstream's checks across them. Refused, each with its reason: the
/// spend transaction's interleaving in the create's place, a WASM run's root changed, the WASM
/// runs' coroutines swapped, the runs in another order, and two runs of one coroutine. Every phase
/// prints its time and the 1-minute load.
#[test]
#[ignore = "four setups, six steps and a compression of six IVC runs at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's blocks (PGL_MEMORY_SMALL, PGL_MEMORY_INTERLEAVING): run in release"]
fn transaction() {
    transaction_whole("create", "small", |w| {
        let (runs, tx, pinned, proof) = (w.proved.runs(w.wasm, w.il), &w.proved.tx, w.pinned, w.proof);
        assert_eq!(runs.wasm.iter().map(|(co, _)| *co).collect::<Vec<_>>(), [Coroutine::Coord(1), Coroutine::Utxo(0)], "the proof's order");

        // The spend's interleaving claims a run of its own, whose IO words are the spend's
        // commitment, and its honest words give that claim with no proof of its own.
        let spend = Run::read(&run_dir(w.root, "spend", "interleaving")).expect("the spend's interleaving reads");
        let plan = spend.plan().expect("the spend's plan");
        let honest = spend.witness::<Fq>(&plan, w.il.n).expect("the spend's honest words");
        let last = spend.steps.len() - 1;
        let state = |z: &[Fq], at: &Range<u32>| z[at.start as usize..at.end as usize].to_vec();
        let (initial, final_state) = (state(&spend.steps[0], &spend.app_in), state(&spend.steps[last], &spend.app_out));
        let blocks = honest.blocks.len();
        let claim = WholeRunClaim { initial: &initial, final_state: &final_state, final_ts: honest.final_ts, final_root: honest.final_root };
        let step_run = IvcRun { steps: blocks as u32, z0: honest.states[0], zn: honest.states[blocks] };
        let close = IvcRun { steps: 1, z0: honest.states[blocks], zn: honest.claim_state };
        assert_eq!(whole_run_checks(&plan, w.il.n, &step_run, &close, &claim), Ok(()), "the spend's interleaving claims a run of its own");
        let foreign = TransactionRun { key: &w.il.key, close_key: &w.il.close_key, n: w.il.n, plan: &plan, names: &spend.state, run: step_run, close, claim };
        let other = TransactionRuns { interleaving: foreign, ..runs.clone() };
        assert_eq!(verify_transaction(pinned, &tx.statement, &other, proof), Err(TransactionReject::Commitment), "a run from another transaction");

        changed_root(w);

        let (c1, u0) = (runs.wasm[0].1, runs.wasm[1].1);
        let other = TransactionRuns { wasm: vec![(Coroutine::Coord(1), u0), (Coroutine::Utxo(0), c1)], ..runs.clone() };
        assert_eq!(verify_transaction(pinned, &tx.statement, &other, proof), Err(TransactionReject::Commitment), "the WASM runs' coroutines swapped");
        let other = TransactionRuns { wasm: vec![(Coroutine::Utxo(0), u0), (Coroutine::Coord(1), c1)], ..runs.clone() };
        let refused = verify_transaction(pinned, &tx.statement, &other, proof);
        assert!(matches!(refused, Err(TransactionReject::Proof(CompressedReject::Argument(CompressError::Rejected(_))))), "the WASM runs in another order: {refused:?}");
        let other = TransactionRuns { wasm: vec![(Coroutine::Coord(1), c1), (Coroutine::Coord(1), u0)], ..runs.clone() };
        assert_eq!(verify_transaction(pinned, &tx.statement, &other, proof), Err(TransactionReject::Coroutine { run: 1 }), "two runs of one coroutine");
    });
}

/// The counter transaction whole: a script that creates a counter UTXO and calls its `add` 36 times
/// in a loop (`starstream-export.patch`'s `counter_loop_transaction_prove_and_verify`), so
/// `Coord(1)` runs 1,863 trace rows and `Utxo(0)` 1,912, three Small steps each, and the
/// interleaving 160 packed rows, 16 steps (read from the export). Each run is proved by its kind's
/// flow, with the flow's refusals of two blocks swapped, a block dropped or a carry changed between
/// blocks, and the three runs' IVC runs in one compressed final proof, verified with Starstream's
/// checks across them. Then each run's last block dropped: `Utxo(0)`'s first two steps and the
/// interleaving's first 8, each proved as a run, in one compressed final proof with `Coord(1)`'s
/// run, which the argument accepts and Starstream's checks refuse, `Utxo(0)` not terminal and the
/// interleaving not a finished transaction. Every phase prints its time and the 1-minute load.
#[test]
#[ignore = "four setups, sixteen steps and two compressions of six IVC runs at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's blocks (PGL_MEMORY_SMALL, PGL_MEMORY_INTERLEAVING): run in release"]
fn counter_transaction() {
    transaction_whole("counter", "small", |w| {
        let (runs, tx, pinned) = (w.proved.runs(w.wasm, w.il), &w.proved.tx, w.pinned);
        assert_eq!(w.proved.all().iter().map(|r| r.ivc.steps()).collect::<Vec<_>>(), [3, 3, 2], "Coord(1), Utxo(0) and the interleaving, of several blocks each");
        assert_eq!(runs.wasm.iter().map(|(co, _)| *co).collect::<Vec<_>>(), [Coroutine::Coord(1), Coroutine::Utxo(0)], "the proof's order");

        let lean = memory_blocks(w.wasm_dir, w.size);
        let short = without_last(&run_of(&run_dir(w.root, "counter", "wasm3_utxo0_small"), w.wasm), w.wasm.n);
        let utxo = prove_run("counter, shorter,", Kind::Wasm, &short, w.wasm, &lean, w.cpu);
        drop((lean, short));
        let lean = memory_blocks(w.il_dir, "interleaving");
        let short = without_last(&run_of(&run_dir(w.root, "counter", "interleaving"), w.il), w.il.n);
        let il = prove_run("counter, shorter,", Kind::Interleaving, &short, w.il, &lean, w.cpu);
        drop((lean, short));
        assert_eq!((utxo.ivc.steps(), il.ivc.steps()), (2, 1), "Utxo(0) of two blocks, the interleaving of one");
        let all: Vec<(&Circuit, &ProvedRun<'_>)> = vec![(w.wasm, &w.proved.wasm[0].1), (w.wasm, &utxo), (w.il, &il)];
        let t = Instant::now();
        let proof = prove_transaction(w.prover, &ivc_runs(&all)).expect("the compressed final proof with the shorter runs");
        println!("counter: the shorter runs compressed: {:.1} s (measured), {} bytes, load {}", secs(t), proof.len(), load());
        let shorter = TransactionRuns { wasm: vec![runs.wasm[0], (Coroutine::Utxo(0), utxo.statement(w.wasm))], interleaving: il.statement(w.il) };
        assert_eq!(verify_lane_ivc_compressed(pinned, &statements_of(&shorter), &proof), Ok(()), "the argument accepts the shorter runs");
        assert_eq!(verify_transaction(pinned, &tx.statement, &shorter, &proof), Err(TransactionReject::Unfinished { run: 1 }), "Utxo(0)'s last block dropped: it does not end terminal");
        let other = TransactionRuns { interleaving: il.statement(w.il), ..runs.clone() };
        assert_eq!(verify_transaction(pinned, &tx.statement, &other, &proof), Err(TransactionReject::Finish), "the interleaving's last block dropped: it does not end a finished transaction");
        let refused = verify_transaction(pinned, &tx.statement, &runs, &proof);
        assert!(matches!(refused, Err(TransactionReject::Proof(_))), "the shorter runs' proof for the whole runs: {refused:?}");
    });
}

/// The Micro transaction whole: a script counting to 51 in a loop
/// (`starstream-export.patch`'s `micro_transaction_prove_and_verify`), its `Coord(1)` of three
/// Micro steps on the Micro circuit, with the flow's refusals of two blocks swapped, a block
/// dropped or a carry changed between blocks, and its interleaving of one block, in one compressed
/// final proof verified with Starstream's checks across them. It leaves no UTXO, so `Coord(1)`'s
/// root is the only one in the commitment, and changed it is refused. Every phase prints its time
/// and the 1-minute load.
#[test]
#[ignore = "four setups, six steps and a compression of four IVC runs at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's blocks (PGL_MEMORY_MICRO, PGL_MEMORY_INTERLEAVING): run in release"]
fn micro_transaction() {
    one_coordinator("micro", [3, 1]);
}

/// The Medium transaction whole: the empty script beside 116 additions it never runs
/// (`starstream-export.patch`'s `medium_transaction_prove_and_verify`), its `Coord(1)` of two
/// Medium steps proved a step an IVC step on the Medium circuit, with the flow's refusals of two
/// blocks swapped or a carry changed between them, and its interleaving of one block, in one
/// compressed final proof verified with Starstream's checks across them. It leaves no UTXO, so
/// `Coord(1)`'s root is the only one in the commitment, and changed it is refused. Every phase
/// prints its time and the 1-minute load.
#[test]
#[ignore = "four setups, five steps and a compression of four IVC runs at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's blocks (PGL_MEMORY_MEDIUM, of one step, and PGL_MEMORY_INTERLEAVING): run in release"]
fn medium_transaction() {
    one_coordinator("medium", [2, 1]);
}

/// The Large transaction whole, as the Medium: the empty script beside 244 additions
/// (`large_transaction_prove_and_verify`), its `Coord(1)` of four Large steps proved a step an IVC
/// step, with a block dropped refused too, and its interleaving of one block.
#[test]
#[ignore = "four setups, seven steps and a compression of four IVC runs at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's blocks (PGL_MEMORY_LARGE, of one step, and PGL_MEMORY_INTERLEAVING): run in release"]
fn large_transaction() {
    one_coordinator("large", [4, 1]);
}

/// The transaction `size` whole at its WASM size, its `Coord(1)` and its interleaving of `steps`
/// IVC steps and a close each, and its one root changed refused.
fn one_coordinator(size: &str, steps: [u32; 2]) {
    transaction_whole(size, size, |w| {
        let runs = w.proved.all();
        assert_eq!(runs.iter().map(|r| r.ivc.steps()).collect::<Vec<_>>(), steps, "Coord(1)'s and the interleaving's IVC steps, a block each");
        assert_eq!(runs.iter().map(|r| r.close.steps()).collect::<Vec<_>>(), [1, 1], "a close of one step each");
        assert_eq!(w.proved.tx.roots.len(), 1, "one root, Coord(1)'s");
        changed_root(w);
    });
}
