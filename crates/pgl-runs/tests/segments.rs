//! H7a's runs on DR-029's memory block (DR-030, units H7b2 U6 and U7, H7c, F1, F2, F3 and F3b, a
//! prototype, and DR-033's item 7). Each segment is converted to
//! cells on a step's words, a copy a Nebula step joined to Lean's memory block of `n` Nebula steps,
//! and proved on the IVC on the lane cube in blocks of `n`, an IVC step a block, a run's blocks its
//! steps in order. The block is a segment's `N` steps (DR-033's item 7), or one step at Medium and
//! Large, whose segment's block does not fit `2^19`. The block's words are our honest prover's
//! from the export's memory trace (`Segment::memory_words`), each block's from the carry the one
//! before it ends at, never Lean's vectors. A run is compressed before its last fold under v1's
//! prover key and verified under v1's pinned verification key, as a node verifies it
//! (`compress`), so the runs take the seed of Lean's golden assembly, the pinned key's (`seed`). The tests read the export at
//! `PGL_STARSTREAM_EXPORT` (H7a's `export/`: a directory a transaction, `create/`, `spend/`,
//! `counter/`, `micro/`, `medium/` and `large/`, each with its `transaction.json` and a directory
//! a run of a directory a segment, `export/FORMAT.md`) and Lean's block of each geometry at
//! `PGL_MEMORY_<NAME>`, `PGL_MEMORY_MICRO` to `PGL_MEMORY_LARGE` and `PGL_MEMORY_INTERLEAVING`
//! (`pgl-memory-package <name> <width> DIR`, and `pgl-memory-package <medium|large> 47 DIR 1` for
//! the blocks of one step), which are not in `vectors/` (Small's is about a gigabyte). Each runs
//! only on request and fails, naming the variable, when one of its variables is unset. In release,
//! one test a process, under
//! `/usr/bin/time -l` for the peak:
//!
//! `PGL_MEMORY_SMALL=<dir> PGL_MEMORY_INTERLEAVING=<dir> PGL_STARSTREAM_EXPORT=<h7>/export cargo test --release -p pgl-runs --test segments -- --ignored --nocapture --test-threads 1 wasm_small`
//!
//! One flow a run (`prove_run`), of either kind, on one circuit a geometry and its block's `n`
//! (`runs_of`):
//!
//! - `wasm_small` joins the Small segments, the create transaction's UTXO run
//!   (`wasm3_utxo0_small`) and `Coord(1)` of one segment each and the counter transaction's of
//!   three each, one circuit as in Starstream, to
//!   the 672-row Small block from ProtogaLattice `9cc627a` (`vectors/README.md`), attaches it to `F'`
//!   on its spans, and proves each run. A run's `z_0` is the digest of its first `app_in` and the
//!   start carry, each segment's `z_{k+1}` the digest of its `app_out` and the run's carry after
//!   it, and its claim of its segments passes `claim_checks`. A wrong slot word, segments 0 and 1
//!   swapped, segment 1 dropped, a carry changed between segments, a segment fewer, another
//!   timestamp and another `app_out` are each refused with their reason. Each run's compressed and
//!   final proofs verify, and another `z_n` is refused.
//! - `wasm_micro` does the same for the Micro transaction's `Coord(1)`, three Micro segments of
//!   800 trace rows, on Lean's Micro block of 47 state words.
//! - `wasm_medium` and `wasm_large` do the same for the Medium and the Large transactions'
//!   `Coord(1)`, one segment of 2 and of 4 Nebula steps, a Nebula step an IVC step on Lean's
//!   Medium and Large blocks of one step and 47 state words. The segment's blocks swapped, a carry
//!   changed between them and, at Large, a block dropped are each refused with their reason, and
//!   the run's steps read as segments are refused.
//! - `interleaving` joins 8 copies of the interleaving segment's rows to Lean's interleaving block
//!   of 32 state words (Nightstream `1229c13c`, `vectors/README.md`), a segment's 8 Nebula steps, and
//!   proves the create's interleaving, one segment, and the counter's, two, a segment an IVC step.
//!   Two Nebula steps swapped, a changed `app_out` at one Nebula step, segments 0 and 1 swapped, a
//!   carry changed between segments and a step a Nebula step are each refused with their reason.
//!   The compressed and final proofs verify, and another `z_n` is refused.
//!
//! The transactions these runs make, each compressed in one argument with Starstream's checks
//! across its runs, are Starstream's tests (`starstream-proving-runtime`'s transaction fixtures).
//!
//! With `PGL_COMPRESS_PHASES` set, the compression's prover and verifier print each phase's time
//! and the Unix time at its end to stderr (`compress::Phases`), and `compress` prints the Unix
//! time at the end of each of its own phases, so a sampler of the process's memory reads against
//! them (DR-030's unit H10).

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pgl_runs::{Block, Segment, run_segments};
use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{AppShape, Ccs, ClaimReject, CompressedReject, Cpu, ExecuteError, Fq, HonestRun, IvcError, IvcReject, LaneAssembly, LaneFinalProof, LaneIvc, LaneIvcKey, LaneSetup, LeanBlock, MemoryClaim, MemoryGeometry, MemoryPlan, Package, PackageError, RunStatement, Secret, Span, claim_checks, compress_lane_ivc, state_digest, verify_lane_ivc, verify_lane_ivc_compressed};
use serde_json::Value;

/// The words of the memory's carry (`carryVector`).
const CARRY: usize = 42;

/// The directory the variable `var` names. `test` runs only on request, so an unset variable fails
/// it.
fn env_dir(var: &str, test: &str) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| panic!("{var} is unset: {test} reads its fixture from the directory it names (this file's module comment)"))
}

/// The variable that names the directory of Lean's block of the geometry `name`.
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

/// Read and convert one segment of the export, timed, named by its transaction, run and segment.
fn convert(dir: &Path) -> (Segment, Block) {
    let parts: Vec<String> = dir.components().rev().take(3).map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let name = parts.into_iter().rev().collect::<Vec<_>>().join("/");
    println!("{name}: 1-minute load {} at the start", load());
    let t = Instant::now();
    let segment = Segment::read(dir).expect("the export reads");
    println!("{name}: read {} in {:.1} s (measured): {} rows and {} variables in SuperNeo's step, {} application rows, {} steps", segment.name, secs(t), segment.circuit_rows, segment.variables, segment.rows.len(), segment.steps.len());
    let t = Instant::now();
    let block = Block::new(&segment).expect("the segment converts");
    println!("{name}: converted in {:.1} s (measured): {:?}", secs(t), block.stats());
    (segment, block)
}

/// The joined block's private inputs on secrets for the segment's Nebula steps `steps`, from the
/// block's public memory words, then each step's application words.
fn secret_inputs(segment: &Segment, block: &Block, steps: Range<usize>, words: &[Fq]) -> Vec<Secret<Fq>> {
    let words: Vec<Secret<Fq>> = words.iter().map(|&w| Secret::new(w)).collect();
    block.private_inputs(segment, steps, &words).to_vec()
}

/// Step `k`'s words in the words of a block of `n` steps (`Words.chained`), in a step's layout.
fn step_words(g: &MemoryGeometry, app: AppShape, n: usize, words: &[Fq], k: usize) -> Vec<Fq> {
    (0..g.step_words(app)).map(|w| words[g.block_word(app, n, k, w)]).collect()
}

/// The view words where the honest words differ from SuperNeo's witness, by family: an
/// operation slot's field or a state word. It names the family of a failing row (the plan's
/// risk 2, Lean's port of Nebula at `4630ccf` against the export from `e57744b`).
fn drift(segment: &Segment, block: &Block, words: &[Fq], k: usize) -> Vec<(String, usize)> {
    let fields = ["pad", "is_write", "is_ram", "addr", "vr", "vw", "rt", "diff"];
    let z = &segment.steps[k];
    let mut out: Vec<(String, usize)> = Vec::new();
    for &(v, word) in block.view() {
        if z[v as usize] == words[word] {
            continue;
        }
        let family = if segment.op_slots.contains(&v) {
            let at = (v - segment.op_slots.start) as usize % segment.op_words;
            format!("slot {}", fields[segment.op_fields.iter().rposition(|&f| f <= at).expect("pad is at 0")])
        } else if segment.app_in.contains(&v) {
            "app_in".into()
        } else {
            "app_out".into()
        };
        match out.iter_mut().find(|(f, _)| *f == family) {
            Some((_, n)) => *n += 1,
            None => out.push((family, 1)),
        }
    }
    out
}

/// The claim of a run of `segments` segments that ends in `carry`, at its timestamp and root.
fn claim<'a>(segments: u64, initial: &'a [Fq], final_state: &'a [Fq], carry: &'a [Fq; CARRY]) -> MemoryClaim<'a> {
    MemoryClaim { initial, final_state, final_words: carry, segments, final_ts: carry[2].get(), final_root: [carry[38], carry[39], carry[40], carry[41]] }
}

fn states(segment: &Segment, k: usize) -> (Vec<Fq>, Vec<Fq>) {
    let z = &segment.steps[k];
    let at = |r: &std::ops::Range<u32>| z[r.start as usize..r.end as usize].to_vec();
    (at(&segment.app_in), at(&segment.app_out))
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

/// Lean's memory block of a kind: its metadata, the block on its spans, its geometry, and its
/// Nebula steps `n` (`layout.steps`), a segment's `N` or one.
struct Lean {
    meta: Value,
    memory: LeanBlock,
    g: MemoryGeometry,
    n: usize,
}

/// Lean's memory block `name` from `dir` (`pgl-memory-package NAME WIDTH DIR [STEPS]`) on its
/// spans, as `tests/memory_small.rs` loads Small, timed. Its words are the block's of its steps,
/// the geometry and the application's shape (`Words.chainCount`).
fn lean_block(dir: &Path, name: &str) -> Lean {
    let t = Instant::now();
    let meta: Value = serde_json::from_slice(&read(dir, &format!("memory_{name}.json"))).expect("the block's metadata");
    let file = |key: &str| read(dir, meta["files"][key].as_str().unwrap_or_else(|| panic!("no `files.{key}`")));
    let span = |r: &Value| match r["span"].as_str() {
        Some("lane") => Span::Lane,
        Some("field") => Span::Field,
        other => panic!("a span of {other:?}"),
    };
    let spans: Vec<(Span, usize)> = meta["spans"].as_array().expect("the span runs").iter().map(|r| (span(r), num(&r["len"]))).collect();
    let lean = |k: &str| num(&meta["geometry"][k]);
    let g = MemoryGeometry { r: lean("r"), mu: lean("mu"), w_ts: lean("w_ts"), b_ops: lean("b_ops"), b_scan: lean("b_scan"), n: lean("n"), s_max: lean("s_max") };
    let app = AppShape { width: num(&meta["layout"]["app_width"]), aux: num(&meta["layout"]["app_aux"]) };
    let n = num(&meta["layout"]["steps"]);
    let memory = LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), g.block_words(app, n), &spans).expect("Lean's block loads");
    println!("{name}: Lean's block of {n} steps, a segment's {}, loaded in {:.1} s (measured)", g.n, secs(t));
    Lean { meta, memory, g, n }
}

/// The check a row of the memory block belongs to, by the checks' rows in order
/// (`MemoryApp.checks`): the two state digests, then each step's five.
fn check_of(meta: &Value, row: usize) -> String {
    let step = ["ops chain", "IS chain", "FS chain", "eta", "rows"];
    let mut end = 0;
    for (i, n) in meta["checks"]["rows"].as_array().expect("the checks' rows").iter().enumerate() {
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

/// The check of the memory block's first row that fails on the block's words from `z`, or `None`
/// when every row of the memory block holds.
fn failing_check(lean: &Lean, z: &[Fq], words: &[Fq]) -> Option<String> {
    match lean.memory.assignment(z, words) {
        Ok(_) => None,
        Err(PackageError::Row { row }) => Some(check_of(&lean.meta, row)),
        Err(e) => panic!("{e:?}"),
    }
}

/// Why the joined block's rows fail on the words from `z` of the block whose first Nebula step is
/// the segment's `first`: the memory block's first failing row and its check, or else an
/// application row, with the view words that differ from SuperNeo's witness by family, step by
/// step.
fn diagnose(segment: &Segment, block: &Block, lean: &Lean, z: &[Fq], words: &[Fq], first: usize) -> String {
    match failing_check(lean, z, words) {
        Some(check) => format!("a row of the memory block's {check} check fails"),
        None => {
            let steps: Vec<_> = (0..lean.n).map(|k| drift(segment, block, &step_words(&lean.g, block.app(), lean.n, words, k), first + k)).collect();
            format!("an application row fails; the view words that differ, by family, each step: {steps:?}")
        }
    }
}

/// A geometry's circuit: a segment's rows, a copy a Nebula step, joined to Lean's block of `n`
/// steps and attached to `F'` on their spans, its key and its prover setup. Starstream's circuit
/// is one a WASM size, so one serves every run of a size.
struct Circuit {
    block: Block,
    n: usize,
    assembly: LaneAssembly,
    key: LaneIvcKey,
    setup: LaneSetup,
}

/// `block` joined to Lean's memory block and attached to `F'` on their spans, timed, then its key
/// and prover setup. The memory block alone takes `alone`, ring elements with `F'`'s and `ℓz`,
/// Lean's count (computed by the emitter), and the joined block `joined` (computed by the
/// assembly).
fn circuit(name: &str, block: Block, lean: &Lean, alone: (usize, u32), joined: (usize, u32)) -> Circuit {
    let t = Instant::now();
    let together = block.join(lean.memory.clone(), lean.n).expect("the cells read the memory block's view");
    let (s, used, n) = (block.stats(), num(&lean.meta["block"]["used_rows"]), lean.n);
    let memory = &lean.memory;
    println!("{name}: joined in {:.1} s (measured): {} rows, the memory block's {used} then {n} copies of {}, {} local columns, the memory block's {} then {n} copies of {}, and {} cells, the memory block's {} first", secs(t), used + n * s.rows, s.rows, memory.columns() + n * block.spans().len(), memory.columns(), block.spans().len(), cells(together.ccs()), cells(memory.ccs()));

    let t = Instant::now();
    let package = fprime();
    let first = LaneAssembly::new(package.clone(), memory.clone(), memory.spans()).expect("the memory block fits v1 on its spans");
    assert_eq!(fit(&first), alone, "the memory block with F''s columns, Lean's count (computed by the emitter)");
    drop(first);
    let spans = together.spans(block.spans());
    let assembly = LaneAssembly::new(package, together, &spans).expect("the joined block fits v1 on its spans");
    let (elements, ellz) = fit(&assembly);
    let lanes = spans.iter().filter(|&&s| s == Span::Lane).count();
    println!("{name}: attached in {:.1} s (measured): {} own columns, {} field values on 41 lanes and {lanes} on one lane, take {elements} of 2^19 ring elements with F''s at ℓz = {ellz} (computed by the assembly); the memory block alone {} at ℓz = {}", secs(t), spans.len(), spans.len() - lanes, alone.0, alone.1);
    assert_eq!((elements, ellz), joined, "the joined block with F''s columns (computed by the assembly)");

    println!("{name}: 1-minute load {} before the setup", load());
    let t = Instant::now();
    let key = LaneIvcKey::new(assembly.clone(), seed());
    let setup = key.prover_setup();
    let pp: Vec<String> = key.lane_key().pp().words().iter().map(|w| format!("{:016x}", w.get())).collect();
    println!("{name}: setup {:.1} s (measured, the key and its prover setup), pp {}, load {}", secs(t), pp.join(" "), load());
    let shape = key.lane_key().shape();
    println!("{name}: m = 2^{}, ℓz = {}, κ = {}, the witness's live elements {} of {} (computed)", shape.ell1(), shape.ellz(), shape.kappa(), setup.live_elements(), shape.m());
    Circuit { block, n, assembly, key, setup }
}

/// `block`, another segment's rows, is `c`'s circuit: the same CCS, spans, view and counts.
fn same_circuit(name: &str, block: &Block, c: &Circuit) {
    let same = block.circuit().ccs() == c.block.circuit().ccs() && block.spans() == c.block.spans() && block.view() == c.block.view() && block.stats() == c.block.stats();
    assert!(same, "{name}'s rows are the circuit's");
}

/// The run's next step on `inputs`, timed. On a failing row it panics with `why`.
fn step(name: &str, ivc: &mut LaneIvc<'_>, inputs: &[Secret<Fq>], why: impl FnOnce() -> String) {
    let k = ivc.steps();
    let what = match k {
        0 => "the joined block's program and rows on secrets and F''s witness, no fold".to_owned(),
        k => format!("the fold of step {}, then the joined block's program and rows on secrets and F''s witness", k - 1),
    };
    let t = Instant::now();
    match ivc.step(inputs) {
        Ok(()) => println!("{name}: step {k}: {:.3} s (measured, {what}), load {}", secs(t), load()),
        Err(IvcError::Execute(ExecuteError::Unsatisfied)) => panic!("{name}: step {k}: {}", why()),
        Err(e) => panic!("{name}: step {k}: {e:?}"),
    }
}


/// A segment's kind: a WASM segment, or the interleaving's of 8 Nebula steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Wasm,
    Interleaving,
}

/// The segment at `dir`, a run's first, read and converted, and its rows checked to be `c`'s
/// circuit: Starstream's circuit is one a WASM size, so one serves every run of a size.
fn first_segment(dir: &Path, c: &Circuit) -> Segment {
    let (segment, block) = convert(dir);
    same_circuit(&segment.name, &block, c);
    segment
}

/// The run's next segment at `dir`, read, checked to follow `previous` as SuperNeo passes a
/// run from segment to segment (`Segment::follows`), and its rows checked to be `c`'s circuit.
fn next_segment(dir: &Path, previous: &Segment, c: &Circuit) -> Segment {
    let segment = first_segment(dir, c);
    segment.follows(previous).unwrap_or_else(|e| panic!("{e}"));
    segment
}

/// A run proved, one IVC step a block of `n` Nebula steps, before its last fold, with what its
/// claim reads.
struct Run<'a> {
    name: String,
    ivc: LaneIvc<'a>,
    plan: MemoryPlan,
    app_in: Vec<Fq>,
    app_out: Vec<Fq>,
    final_words: [Fq; CARRY],
    segments: u64,
    z0: Vec<Fq>,
}

impl Run<'_> {
    fn claim(&self) -> MemoryClaim<'_> {
        claim(self.segments, &self.app_in, &self.app_out, &self.final_words)
    }
}

/// `words` on secrets, a block's of the segment's Nebula steps `steps`, as a step's private
/// inputs, refused by the IVC at its next step, and the memory block's check that fails first on
/// them from the step's input state `zk`, or `None` when every row of the memory block holds.
#[allow(clippy::too_many_arguments)]
fn refused(name: &str, ivc: &mut LaneIvc<'_>, segment: &Segment, block: &Block, lean: &Lean, steps: Range<usize>, words: &[Fq], what: &str) -> Option<String> {
    let k = ivc.steps();
    assert_eq!(ivc.step(&secret_inputs(segment, block, steps, words)), Err(IvcError::Execute(ExecuteError::Unsatisfied)), "{name}: step {k}: {what}");
    let check = failing_check(lean, ivc.state(), words);
    println!("{name}: step {k}: {what}: refused, {}", check.as_ref().map_or_else(|| "every row of the memory block holds".to_owned(), |c| format!("the memory block's {c} check fails")));
    check
}

/// The transaction `tx`'s run whose segments are `first` and those at `rest`, proved in order, a
/// segment's `N` Nebula steps in blocks of `c`'s `n`, an IVC step a block: a step a segment at
/// `n = N` (DR-033's item 7), and a step a Nebula step at `n = 1`, as Medium and Large prove. The
/// run's first segment is `first`, and the others at `rest` are each read once the one before it
/// is proved, checked to follow it and to be of `c`'s rows. Each block's words are the honest
/// prover's from the carry the block before it ends at (`HonestRun`, on secrets for the step and on
/// public values for the checks), and its step goes from `z_k` to `z_{k+1}`, the digest of its
/// last Nebula step's `app_out` and carry out, the next block's `z_k`. Refused on the way, each
/// with the check that fails:
///
/// - A WASM run, at its first step: a wrong slot word.
/// - The interleaving: at segment 0, in its block of 8, Nebula steps 2 and 3 swapped and an
///   `app_out` word changed at step 5. Every segment's Nebula steps chain, each one's input state
///   and carry the one before it's output.
/// - A segment of two blocks or more, at segment 0: blocks 0 and 1 swapped, block 1's words at
///   step 0; at step 1, a carry changed between the blocks, block 1's carry in with its timestamp
///   one more; and of three or more, block 1 dropped, block 2's words at step 1.
/// - A run of two segments or more: segments 0 and 1 swapped, segment 1's words at its first step
///   from the start carry; and at segment 1's first step, a carry changed between the segments,
///   segment 1's carry in with its timestamp one more. Of three or more: segment 1 dropped,
///   segment 2's words at segment 1's first step from the carry segment 0 closed.
///
/// Then the run's claim of its segments passes `claim_checks` at `n`, while a segment fewer is
/// refused, for a WASM run another final timestamp and another `app_out`, and when a segment is
/// several Nebula steps, the run's steps read as blocks of another `n`.
fn prove_run<'a>(tx: &str, kind: Kind, first: Segment, rest: &[PathBuf], c: &'a Circuit, lean: &Lean, cpu: &'a Cpu) -> Run<'a> {
    let (g, n, block) = (&lean.g, c.n, &c.block);
    let app = block.app();
    let name = format!("{tx} {}", first.name);
    assert_eq!(first.geometry, *g, "the export's geometry is the block's");
    assert_eq!(first.index, 0, "{name}: the run's first segment");
    let plan = first.plan().expect("the export's plan");
    let per_segment = first.steps.len();
    assert_eq!((g.n, n), (per_segment, lean.n), "a segment's Nebula steps, the geometry's, and the circuit's block, Lean's");
    assert_eq!(per_segment % n, 0, "{name}: blocks of {n} steps tile a segment's {per_segment}");
    let app_in = states(&first, 0).0;
    let z0 = state_digest(&app_in, &plan.start_words()).to_vec();
    let mut public = HonestRun::<Fq>::start(&plan);
    let mut secret = HonestRun::<Secret<Fq>>::start(&plan);
    let mut ivc = LaneIvc::start(&c.assembly, &c.setup, cpu, &z0).expect("the run starts");
    let mut segments = 0u64;
    let mut next = rest.first().map(|d| next_segment(d, &first, c));
    let mut segment = first;
    let state_in = Some("state in".to_owned());
    loop {
        let k = segment.index;
        let before = public.clone();
        let blocks = segment.memory_words(&mut public, n).expect("the segment's records");
        // Nebula step `j`'s words in its block.
        let nebula = |j: usize| step_words(g, app, n, &blocks[j / n], j % n);
        assert_eq!(nebula(0)[..CARRY], before.carry(), "{name}: segment {k}'s carry in is the run's carry");
        for j in 1..per_segment {
            assert_eq!(states(&segment, j).0, states(&segment, j - 1).1, "{name}: segment {k}'s step {j}'s app_in is step {}'s app_out", j - 1);
            assert_eq!(nebula(j)[..CARRY], nebula(j - 1)[CARRY..2 * CARRY], "{name}: segment {k}'s step {j}'s carry in is step {}'s carry out", j - 1);
        }
        assert_eq!(nebula(per_segment - 1)[CARRY..2 * CARRY], public.carry(), "{name}: segment {k}'s last carry out is the run's carry after it");

        let t = Instant::now();
        let secret_blocks = segment.memory_words(&mut secret, n).expect("the segment's records");
        println!("{name}: segment {k}: the honest prover's words on secrets, {} blocks of {n} steps: {:.3} s (measured)", secret_blocks.len(), secs(t));
        for (b, words) in blocks.iter().enumerate() {
            let at = b * n..(b + 1) * n;
            if k == 0 && b == 0 && kind == Kind::Wasm {
                let mut wrong = words.clone();
                let (v, word) = block.view()[0];
                wrong[g.block_word(app, n, 0, word)] = Fq::ONE - segment.steps[0][v as usize];
                refused(&name, &mut ivc, &segment, block, lean, at.clone(), &wrong, "a wrong slot word");
            }
            if k == 0 && b == 0 && kind == Kind::Interleaving {
                // Nebula steps 2 and 3 swapped, each one's words on the other's. When both are
                // padding steps with the same records and states, only their carries differ, and a
                // row of the memory block fails.
                let mut swapped = words.clone();
                for (j, from) in [(2, 3), (3, 2)] {
                    for (w, x) in step_words(g, app, n, words, from).into_iter().enumerate() {
                        swapped[g.block_word(app, n, j, w)] = x;
                    }
                }
                let check = refused(&name, &mut ivc, &segment, block, lean, at.clone(), &swapped, "Nebula steps 2 and 3 swapped");
                let (two, three) = (&segment.trace[2], &segment.trace[3]);
                if two.ops == three.ops && two.initial == three.initial && two.final_ == three.final_ && states(&segment, 2) == states(&segment, 3) {
                    assert!(check.is_some(), "{name}: Nebula steps 2 and 3, padding, swapped: a row of the memory block fails");
                }
                // An `app_out` word the rows read changed at step 5, the memory words otherwise
                // honest: every row of the memory block holds, and the application's rows fail.
                let &(_, word) = block.view().iter().find(|(v, _)| segment.app_out.contains(v)).expect("the rows read app_out");
                let mut changed = words.clone();
                changed[g.block_word(app, n, 5, word)] += Fq::ONE;
                assert_eq!(refused(&name, &mut ivc, &segment, block, lean, at.clone(), &changed, "app_out changed at Nebula step 5"), None, "{name}: the memory block's rows hold on it");
                let five: Vec<Secret<Fq>> = step_words(g, app, n, &changed, 5).into_iter().map(Secret::new).collect();
                assert_eq!(block.circuit().execute(&[], &block.step_inputs(&segment, 5, &five)).err(), Some(ExecuteError::Unsatisfied), "{name}: the reason, an application row of step 5 fails");
            }
            // A segment's blocks out of turn.
            if k == 0 && b == 0 && blocks.len() > 1 {
                assert_eq!(refused(&name, &mut ivc, &segment, block, lean, n..2 * n, &blocks[1], "blocks 0 and 1 swapped, block 1's words at step 0"), state_in, "{name}: z_0 is not block 1's");
            }
            if k == 0 && b == 1 {
                let mut changed = words.clone();
                changed[g.block_word(app, n, 0, 2)] += Fq::ONE;
                assert_eq!(refused(&name, &mut ivc, &segment, block, lean, at.clone(), &changed, "a carry changed between blocks, block 1's timestamp in one more"), state_in, "{name}: z_1 is not of that carry");
                if let Some(third) = blocks.get(2) {
                    assert_eq!(refused(&name, &mut ivc, &segment, block, lean, 2 * n..3 * n, third, "block 1 dropped, block 2's words at step 1"), state_in, "{name}: z_1 is not block 2's");
                }
            }
            // A run's segments out of turn.
            if let (0, 0, Some(following)) = (k, b, &next) {
                let swapped = following.memory_words(&mut before.clone(), n).expect("segment 1's records");
                assert_eq!(refused(&name, &mut ivc, following, block, lean, 0..n, &swapped[0], "segments 0 and 1 swapped, segment 1's words from the start carry"), state_in, "{name}: z_0 is not segment 1's");
            }
            if (k, b) == (1, 0) {
                let mut changed = words.clone();
                changed[g.block_word(app, n, 0, 2)] += Fq::ONE;
                assert_eq!(refused(&name, &mut ivc, &segment, block, lean, at.clone(), &changed, "a carry changed between segments, segment 1's timestamp in one more"), state_in, "{name}: segment 1's z_k is not of that carry");
                if let Some(following) = &next {
                    let dropped = following.memory_words(&mut before.clone(), n).expect("segment 2's records");
                    assert_eq!(refused(&name, &mut ivc, following, block, lean, 0..n, &dropped[0], "segment 1 dropped, segment 2's words from the carry segment 0 closed"), state_in, "{name}: segment 1's z_k is not segment 2's");
                }
            }

            let t = Instant::now();
            let inputs = block.private_inputs(&segment, at.clone(), &secret_blocks[b]);
            println!("{name}: segment {k}, block {b}: the step's private inputs on secrets: {:.3} s (measured)", secs(t));
            let zk = ivc.state().to_vec();
            step(&name, &mut ivc, &inputs, || diagnose(&segment, block, lean, &zk, words, at.start));
            drop(inputs);
            let last = step_words(g, app, n, words, n - 1);
            assert_eq!(ivc.state(), state_digest(&states(&segment, at.end - 1).1, &last[CARRY..2 * CARRY]), "{name}: z_{}, the digest of segment {k}'s block {b}'s last app_out and carry out", ivc.steps());
        }
        drop(secret_blocks);
        segments += 1;
        let Some(following) = next.take() else { break };
        next = rest.get(k + 1).map(|d| next_segment(d, &following, c));
        segment = following;
    }

    let final_words = secret.final_words();
    assert_eq!(final_words, public.carry(), "{name}: the run's carry, on secrets and on public values");
    let ivc_steps = u64::from(ivc.steps());
    assert_eq!(ivc_steps * n as u64, segments * per_segment as u64, "{name}: a step a block of {n} Nebula steps");
    let app_out = states(&segment, per_segment - 1).1;
    if segment.index + 1 == segment.segments {
        let st = &segment.statement;
        assert_eq!((st.steps, st.segments, st.final_ts), (segments * per_segment as u64, segments, final_words[2].get()), "{name}: the export's statement, its segments' steps and our carry's timestamp");
    }
    let run = Run { name, ivc, plan, app_in, app_out, final_words, segments, z0 };
    let (zn, claim) = (run.ivc.state(), run.claim());
    let t = Instant::now();
    assert_eq!(claim_checks(&run.plan, n, ivc_steps, &run.z0, zn, &claim), Ok(()), "{}: the run's claim of its {segments} segments in {ivc_steps} steps, at its final timestamp, on our carry's root", run.name);
    println!("{}: claim_checks: {:.6} s (measured)", run.name, secs(t));
    let fewer = ivc_steps - (per_segment / n) as u64;
    assert_eq!(claim_checks(&run.plan, n, fewer, &run.z0, zn, &MemoryClaim { segments: segments - 1, ..claim }), Err(if segments == 1 { ClaimReject::SegmentsRange } else { ClaimReject::SegIdx }), "{}: a segment fewer", run.name);
    if kind == Kind::Wasm {
        assert_eq!(claim_checks(&run.plan, n, ivc_steps, &run.z0, zn, &MemoryClaim { final_ts: claim.final_ts + 1, ..claim }), Err(ClaimReject::Ts), "another final timestamp");
        let mut changed = run.app_out.clone();
        changed[0] += Fq::ONE;
        assert_eq!(claim_checks(&run.plan, n, ivc_steps, &run.z0, zn, &MemoryClaim { final_state: &changed, ..claim }), Err(ClaimReject::Final), "another app_out");
    }
    if per_segment > 1 {
        let other = if n == per_segment { 1 } else { per_segment };
        assert_eq!(claim_checks(&run.plan, other, ivc_steps, &run.z0, zn, &claim), Err(ClaimReject::StepCount), "{}: its steps read as blocks of {other} Nebula steps", run.name);
    }
    run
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

/// The run compressed before its last fold under v1's prover key and verified under v1's pinned
/// verification key, as a node verifies it, timed, twice, since a process's first proof of a size
/// also derives Akita's setup for it, and another `z_n` refused. Then `finish` on the run, timed,
/// and its final proof, which reads back from its bytes and verifies on `z_0` and `z_n`, while
/// another `z_n` is refused.
fn close(run: Run<'_>, c: &Circuit) {
    let (name, key) = (run.name.clone(), &c.key);
    let (steps, zn) = (run.ivc.steps(), run.ivc.state().to_vec());
    let blocks = key.lane_key().shape().m();
    let prover = prover_key(&name, blocks);
    let pinned = pinned(&prover, blocks);
    let t = Instant::now();
    let compressed = compress_lane_ivc(&prover, &[(key, &run.ivc)]).expect("the run's compressed final proof").to_bytes();
    println!("{name}: compression: {:.1} s (measured), {} bytes (measured), load {}, ends at {:.3}", secs(t), compressed.len(), load(), unix());
    drop(prover);
    let statement = RunStatement { key, steps, z0: &run.z0, zn: &zn };
    for pass in ["first", "second"] {
        let t = Instant::now();
        assert_eq!(verify_lane_ivc_compressed(&pinned, &[statement], &compressed), Ok(()), "the compressed final proof of {steps} steps");
        println!("{name}: compressed verification, {pass}: {:.3} s (measured), load {}, ends at {:.3}", secs(t), load(), unix());
    }
    let mut other = zn.clone();
    other[0] += Fq::ONE;
    let refused = verify_lane_ivc_compressed(&pinned, &[RunStatement { zn: &other, ..statement }], &compressed);
    assert!(matches!(refused, Err(CompressedReject::Argument(CompressError::Rejected(_)))), "another z_{steps}: {refused:?}");

    let t = Instant::now();
    let proof = run.ivc.finish().expect("the fold").expect("a proof");
    println!("{name}: finish: {:.3} s (measured, the fold of step {} and the witness's export), load {}", secs(t), steps - 1, load());
    let bytes = proof.to_bytes();
    assert_eq!(LaneFinalProof::from_bytes(key, steps, &bytes).as_ref(), Ok(&proof), "the proof reads back");
    let live = c.setup.live_elements();
    println!("{name}: final proof {} bytes (measured), {} of them the witness's {live} elements (computed: 512 each)", bytes.len(), 512 * live);
    let t = Instant::now();
    assert_eq!(verify_lane_ivc(key, steps, &run.z0, &zn, Some(&bytes)), Ok(()), "the honest run of {steps} steps");
    println!("{name}: verification: {:.3} s (measured), load {}", secs(t), load());
    assert_eq!(verify_lane_ivc(key, steps, &run.z0, &other, Some(&bytes)), Err(IvcReject::OutputHash), "another z_{steps}");
}

/// The directories of the export's run `run` of the transaction `tx`, one a segment in order.
fn run_dirs(root: &Path, tx: &str, run: &str) -> Vec<PathBuf> {
    run_segments(&root.join(tx).join(run)).unwrap_or_else(|e| panic!("{tx}'s {run}: {e}"))
}

/// The ring elements and `ℓz` of Lean's block of the geometry `name` with `F'`'s columns, alone
/// (Lean's count, computed by the emitter), and joined to its runs' rows (computed by the
/// assembly), and the block's Nebula steps: a segment's `N`, or one for Medium and Large, whose
/// segment's block takes more than `2^19` (DR-033's item 7).
fn fits(name: &str) -> ((usize, u32), (usize, u32), usize) {
    match name {
        "micro" => ((231_389, 21), (419_517, 22), 1),
        "small" => ((261_206, 21), (419_235, 22), 1),
        "medium" => ((260_752, 21), (416_900, 22), 1),
        "large" => ((261_507, 21), (417_655, 22), 1),
        "interleaving" => ((231_823, 21), (344_105, 21), 8),
        _ => panic!("no fit of {name}"),
    }
}

/// Lean's block of the geometry `name` from `dir`, of the Nebula steps `fits` gives, and the
/// circuit of `block`, a segment's rows, joined to it.
fn circuit_of(test: &str, name: &str, dir: &Path, block: Block) -> (Lean, Circuit) {
    let lean = lean_block(dir, name);
    let (alone, joined, n) = fits(name);
    assert_eq!(lean.n, n, "{name}: Lean's block of {n} steps");
    let c = circuit(test, block, &lean, alone, joined);
    (lean, c)
}

/// The export's runs `runs`, each its transaction, its run's directory and its statement's
/// segments and final timestamp, all of one kind at the geometry `name`, each proved as a run of
/// one IVC step a block of `n` Nebula steps and closed, on one circuit, a run's rows joined to
/// Lean's block of the geometry from `PGL_MEMORY_<NAME>` (Starstream's circuit is one a size).
/// `counts` checks the first segment's conversion. Every phase prints its time and the 1-minute
/// load.
fn runs_of(test: &str, name: &str, kind: Kind, runs: &[(&str, &str, (u64, u64))], counts: impl FnOnce(&Segment, &Block)) {
    let root = env_dir("PGL_STARSTREAM_EXPORT", test);
    let lean_dir = env_dir(&memory_var(name), test);
    let runs: Vec<(&str, Vec<PathBuf>, (u64, u64))> = runs.iter().map(|&(tx, run, statement)| (tx, run_dirs(&root, tx, run), statement)).collect();
    let (segment, block) = convert(&runs[0].1[0]);
    counts(&segment, &block);
    let (lean, c) = circuit_of(test, name, &lean_dir, block);
    let cpu = Cpu::default();
    let mut first = Some(segment);
    for (tx, dirs, (segments, final_ts)) in &runs {
        let segment = first.take().unwrap_or_else(|| first_segment(&dirs[0], &c));
        let st = &segment.statement;
        assert_eq!((st.steps, st.segments, st.final_ts), (segments * lean.g.n as u64, *segments, *final_ts), "{tx} {}'s statement: its segments of {} steps, its active ports", segment.name, lean.g.n);
        assert_eq!(dirs.len() as u64, *segments, "a directory a segment");
        let run = prove_run(tx, kind, segment, &dirs[1..], &c, &lean, &cpu);
        close(run, &c);
    }
    println!("{test}: 1-minute load {} at the end", load());
}

/// The Small WASM runs of the export: the create transaction's UTXO run and `Coord(1)`, one
/// segment of 672 trace rows each, and the counter transaction's UTXO run and `Coord(1)`, three
/// each (1,912 and 1,863 trace rows, read from the export). The circuit's counts are H7a's: the
/// bits a row checks and the repeats of those rows, the words declared `Boolean` without a bit
/// row, the unreferenced private words, the S-boxes, and the 403,200 slot words the rows read,
/// offsets 0 to 46 of every slot and the written value of 4,704.
#[test]
#[ignore = "a setup, eight steps, six folds and four compressions at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Small block (PGL_MEMORY_SMALL): run in release"]
fn wasm_small() {
    let runs = [("create", "wasm3_utxo0_small", (1, 854)), ("create", "wasm1_coord1_small", (1, 191)), ("counter", "wasm3_utxo0_small", (3, 7_542)), ("counter", "wasm1_coord1_small", (3, 8_109))];
    runs_of("wasm_small", "small", Kind::Wasm, &runs, |segment, block| {
        let s = block.stats();
        assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (1_961_280, 34_944, 59_136, 258_335, 9_912), "H7a's counts");
        let slots = block.view().iter().filter(|(v, _)| segment.op_slots.contains(v)).count();
        assert_eq!(slots, 403_200, "the slot words the rows read");
    });
}

/// The Micro WASM run of the export: the Micro transaction's `Coord(1)`, a script counting to 51
/// in a loop, 1,615 trace rows in three Micro segments of 800 (`starstream-export.patch`'s
/// `micro_transaction_prove_and_verify`), on Lean's Micro block of 47 state words. The circuit's
/// counts are the converter's, its bits the export's bit rows less their repeats and its S-boxes
/// those of the export's application rows (H7a's checker, `h7-check`).
#[test]
#[ignore = "a setup, three steps, their folds and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Micro block (PGL_MEMORY_MICRO): run in release"]
fn wasm_micro() {
    runs_of("wasm_micro", "micro", Kind::Wasm, &[("micro", "wasm1_coord1_micro", (3, 8_327))], |segment, block| {
        let s = block.stats();
        assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (2_334_784, 41_600, 70_400, 307_615, 11_800), "the converter's counts");
        assert_eq!((s.bits + s.repeated_bit_rows, s.sboxes), (2_376_384, 11_800), "the bit rows and S-boxes of the export's application rows, H7a's checker's");
        let slots = block.view().iter().filter(|(v, _)| segment.op_slots.contains(v)).count();
        assert_eq!(slots, 473_600, "the slot words the rows read");
    });
}

/// The Medium WASM run of the export: the Medium transaction's `Coord(1)`, an empty script beside
/// 116 additions it never runs, 25 trace rows in one Medium segment of two Nebula steps of 664
/// (`starstream-export.patch`'s `medium_transaction_prove_and_verify`). Lean's block of the
/// segment's two steps does not fit `2^19` with `F'` and the rows, so the run proves a Nebula step
/// an IVC step, on Lean's Medium block of one step and 47 state words
/// (`pgl-memory-package medium 47 DIR 1`). The circuit's counts are the converter's, its bits the
/// export's bit rows less their repeats and its S-boxes those of the export's application rows
/// (H7a's checker, `h7-check`).
#[test]
#[ignore = "a setup, two steps, a fold and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Medium block of one step (PGL_MEMORY_MEDIUM): run in release"]
fn wasm_medium() {
    runs_of("wasm_medium", "medium", Kind::Wasm, &[("medium", "wasm1_coord1_medium", (1, 76))], |segment, block| medium_large_counts(segment, block, 76));
}

/// The Large WASM run of the export: the Large transaction's `Coord(1)`, the empty script beside
/// 244 additions, 25 trace rows in one Large segment of four Nebula steps of 664
/// (`large_transaction_prove_and_verify`), a Nebula step an IVC step on Lean's Large block of one
/// step and 47 state words (`pgl-memory-package large 47 DIR 1`), as Medium.
#[test]
#[ignore = "a setup, four steps, three folds and a compression at 2^19 elements on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's Large block of one step (PGL_MEMORY_LARGE): run in release"]
fn wasm_large() {
    runs_of("wasm_large", "large", Kind::Wasm, &[("large", "wasm1_coord1_large", (1, 76))], |segment, block| medium_large_counts(segment, block, 77));
}

/// The circuit's counts at Medium and Large, whose Nebula steps are both of 664 trace rows: the
/// converter's, the bit rows and S-boxes of the export's application rows, H7a's checker's, and
/// the slot words the rows read, `per_slot` of each of the 5,312 slots, one more at Large, whose
/// addresses are a bit wider.
fn medium_large_counts(segment: &Segment, block: &Block, per_slot: usize) {
    let s = block.stats();
    assert_eq!((s.bits, s.repeated_bit_rows, s.declared_booleans, s.unreferenced_private_words, s.sboxes), (1_937_936, 34_528, 58_432, 255_255, 9_794), "the converter's counts");
    assert_eq!((s.bits + s.repeated_bit_rows, s.sboxes), (1_972_464, 9_794), "the bit rows and S-boxes of the export's application rows, H7a's checker's");
    let slots = block.view().iter().filter(|(v, _)| segment.op_slots.contains(v)).count();
    assert_eq!(slots, 5_312 * per_slot, "the slot words the rows read");
}

/// The interleaving runs of the export, a segment's 8 Nebula steps of 16 trace rows one step of
/// the IVC on Lean's interleaving block of the 8 steps and 32 state words: the create
/// transaction's, one segment with its 164 active ports on its first Nebula step and the other 7
/// padding, and the counter transaction's, two segments of 160 packed rows and 96 of padding (read
/// from the export).
#[test]
#[ignore = "a setup, three steps, a fold and two compressions on H7a's export (PGL_STARSTREAM_EXPORT) and Lean's interleaving block (PGL_MEMORY_INTERLEAVING): run in release"]
fn interleaving() {
    runs_of("interleaving", "interleaving", Kind::Interleaving, &[("create", "interleaving", (1, 164)), ("counter", "interleaving", (2, 2_289))], |segment, block| {
        assert_eq!(block.stats().sboxes, 5_664, "the native S-boxes of a step");
        let slots = block.view().iter().filter(|(v, _)| segment.op_slots.contains(v)).count();
        assert_eq!(slots, 34_576, "the slot words the rows read");
    });
}
