//! DR-029's flow on ProtogaLattice's prover, as two processes (DR-028, unit C9; on the lane cube
//! since DR-030's unit H6d). A client proves a transaction's runs and compresses them. A node reads
//! the bytes back and verifies them.
//!
//! The transaction has three runs, each its own IVC over Lean's `F'` on the lane cube at v1's
//! `2^19` ring elements with its own application attached, from `z0 = (1, 2, 3, 4)`: the reference application
//! (`circuits::chain`) for one step, the application with private inputs (`circuits::inverse`) for
//! two, and the counter (`circuits::counter`) for three. Starstream's transaction has two WASM
//! circuits and an interleaving circuit in their place.
//!
//! `prove <dir>` proves each run, compresses each run alone and the three together under v1's
//! prover key, and writes these files to `<dir>`:
//!
//! | File | Content |
//! |---|---|
//! | `verification.key` | v1's pinned verification key |
//! | `statements.txt` | the runs' statements, one line each, in the order of `transaction.bin` |
//! | `transaction.bin` | the three runs' compressed final proof, wire kind 15 |
//! | `run-<i>.bin` | run `i`'s own compressed final proof |
//!
//! A line of `statements.txt` is `<circuit> <steps> <z0> <zn>`. The circuit is `chain`, `inverse`
//! or `counter`, and a state is its 4 words in decimal, separated by commas. A line that starts
//! with `#` is a comment.
//!
//! `verify <dir>` is the node, in a fresh process. It reads the key, which must be a pinned one,
//! and the statements. It builds each run's key from Lean's package and its own copy of the run's
//! circuit, under the seed of Lean's package, the pinned key's. Then it verifies `transaction.bin`
//! and each `run-<i>.bin`, twice each: a process's first proof of a size also derives Akita's setup
//! for it. It prints each verdict and exits with status 1 when it rejects a proof.
//!
//! `prove` prints each run's phases and sizes in the shape of Enzo's `ProofPhaseTimings` and
//! `ProofSizes` in Starstream's test: `setup` builds the run's assembly,
//! its prover setup and its IVC key, `proving` is its steps, and `compression` compresses it alone,
//! with no last fold (DR-033, item 6). It times apart the prover key, which commits v1's key
//! polynomial once per process, and the three runs' shared compression, which takes the same runs
//! again.
//!
//! ```text
//! cargo run --release -p protogalattice --example transaction -- prove <dir>
//! cargo run --release -p protogalattice --example transaction -- verify <dir>
//! python3 crates/protogalattice/examples/transaction/check.py
//! ```
//!
//! `check.py` runs both, then checks that `verify` rejects a copy of the proof with one byte
//! flipped.

use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use pgl_testvec::{circuit_files, lane_package_meta};
use protogalattice::circuits::{chain, counter, inverse};
use protogalattice::compress::{ProverKey, VerificationKey};
use protogalattice::{Application, Cpu, Fq, LaneAssembly, LaneIvc, LaneIvcKey, Package, RunStatement, Secret, StepCircuit, compress_lane_ivc, verify_lane_ivc_compressed};

const USAGE: &str = "usage: transaction prove <dir> | transaction verify <dir>";
/// v1's one step size on the lane cube: every run's ring elements and the pinned key's blocks.
const BLOCKS: usize = 1 << 19;
const Z0: [u64; 4] = [1, 2, 3, 4];

/// One line of `statements.txt`.
struct Statement {
    circuit: String,
    steps: u32,
    z0: Vec<Fq>,
    zn: Vec<Fq>,
}

impl Statement {
    fn line(&self) -> String {
        let words = |z: &[Fq]| z.iter().map(|x| x.get().to_string()).collect::<Vec<_>>().join(",");
        format!("{} {} {} {}", self.circuit, self.steps, words(&self.z0), words(&self.zn))
    }

    fn parse(line: &str) -> Result<Statement, String> {
        let state = |field: &str| -> Result<Vec<Fq>, String> {
            let z: Vec<Fq> = field.split(',').map(|w| w.parse().ok().and_then(Fq::from_canonical).ok_or_else(|| format!("{w:?} is not a word below q"))).collect::<Result<_, _>>()?;
            if z.len() == Z0.len() { Ok(z) } else { Err(format!("{field:?} is not 4 words")) }
        };
        let [circuit, steps, z0, zn] = line.split_whitespace().collect::<Vec<_>>()[..] else {
            return Err(format!("{line:?} is not <circuit> <steps> <z0> <zn>"));
        };
        app(circuit).ok_or_else(|| format!("no circuit is named {circuit:?}"))?;
        let steps = steps.parse().map_err(|_| format!("{steps:?} is not a step count"))?;
        Ok(Statement { circuit: circuit.to_owned(), steps, z0: state(z0)?, zn: state(zn)? })
    }
}

/// A run's application by its name in `statements.txt`.
fn app(name: &str) -> Option<StepCircuit> {
    match name {
        "chain" => Some(chain::circuit()),
        "inverse" => Some(inverse::circuit()),
        "counter" => Some(counter::circuit()),
        _ => None,
    }
}

/// The transaction's runs: each run's circuit and its steps' private inputs.
fn transaction() -> Vec<(&'static str, Vec<Vec<Secret<Fq>>>)> {
    let inverse = |a: u64| vec![Secret::new(Fq::reduce(a)), Secret::new(Fq::reduce(a).inv())];
    vec![("chain", vec![vec![]]), ("inverse", vec![inverse(5), inverse(7)]), ("counter", vec![vec![]; 3])]
}

/// Lean's package for `F'` on the lane cube at v1 and the seed of its golden assembly, which is the
/// seed of v1's pinned compression key.
fn fprime() -> (Package, [u8; 32]) {
    let meta = lane_package_meta();
    let (ccs, witness, inputs) = circuit_files(&meta);
    let package = Package::from_bytes(&ccs, &witness, inputs).expect("the package loads");
    let hex = meta["golden"]["seed"].as_str().expect("the golden seed");
    let seed = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect::<Vec<_>>();
    (package, seed.try_into().expect("a 32-byte seed"))
}

/// A duration to the millisecond, for printing.
fn ms(duration: Duration) -> Duration {
    Duration::from_millis(duration.as_millis() as u64)
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed())
}

fn prove(dir: &Path) {
    let total = Instant::now();
    std::fs::create_dir_all(dir).expect("the directory");
    let ((fprime, seed), load) = timed(fprime);
    println!("F' package on the lane cube at 2^19: loaded in {:?}", ms(load));
    let ((prover_key, shared_key), commit) = timed(|| ProverKey::new_with_shared_key(&seed, BLOCKS).expect("v1's prover key"));
    println!("prover key: committed in {:?}", ms(commit));
    let cpu = Cpu::default();
    let z0 = Z0.map(Fq::reduce);
    let transaction = transaction();
    // Each run's assembly, IVC key and prover setup, with their times: its run borrows them until
    // the shared compression.
    let built: Vec<_> = transaction
        .iter()
        .map(|(circuit, _)| {
            let start = Instant::now();
            let block = Application::from(app(circuit).expect("a known circuit"));
            let spans = block.fields();
            let assembly = LaneAssembly::new(fprime.clone(), block, &spans).expect("the block fits");
            let (key, ivc_key) = timed(|| LaneIvcKey::new(assembly.clone(), seed));
            let (setup, prover_setup) = timed(|| {
                let mut setup = key.prover_setup();
                assert!(setup.share_commitment_key(&shared_key), "the run and compressor share a seed and dimensions");
                setup
            });
            (assembly, key, setup, start.elapsed(), prover_setup, ivc_key)
        })
        .collect();
    drop(fprime);
    let mut runs = Vec::new();
    for (i, ((circuit, steps), (assembly, key, setup, setup_time, prover_setup, ivc_key))) in transaction.iter().zip(&built).enumerate() {
        let (ivc, proving) = timed(|| {
            let mut ivc = LaneIvc::start(assembly, setup, &cpu, &z0).expect("the run starts");
            for inputs in steps {
                ivc.step(inputs).expect("an honest step");
            }
            ivc
        });
        let (alone, compression) = timed(|| compress_lane_ivc(&prover_key, &[(key, &ivc)]).expect("the run's compressed final proof").to_bytes());
        std::fs::write(dir.join(format!("run-{i}.bin")), &alone).expect("the run's proof writes");
        println!("run {i}, {circuit}, n = {}", steps.len());
        println!("  ProofPhaseTimings {{ setup: {:?}, proving: {:?}, compression: {:?} }}", ms(*setup_time), ms(proving), ms(compression));
        println!("  ProofSizes {{ compressed: {} }}", alone.len());
        println!("  setup: prover setup {:?}, IVC key {:?}", ms(*prover_setup), ms(*ivc_key));
        let statement = Statement { circuit: (*circuit).to_owned(), steps: steps.len() as u32, z0: z0.to_vec(), zn: ivc.state().to_vec() };
        runs.push((ivc, statement, alone.len()));
    }
    let pairs: Vec<_> = built.iter().map(|(_, key, ..)| key).zip(runs.iter().map(|(ivc, ..)| ivc)).collect();
    let (shared, compression) = timed(|| compress_lane_ivc(&prover_key, &pairs).expect("the transaction's compressed final proof").to_bytes());
    std::fs::write(dir.join("transaction.bin"), &shared).expect("transaction.bin writes");
    std::fs::write(dir.join("verification.key"), prover_key.verification_key().to_bytes()).expect("verification.key writes");
    let mut statements = String::from("# <circuit> <steps> <z0> <zn>, one run per line in transaction.bin's order\n");
    for (_, statement, _) in &runs {
        statements.push_str(&statement.line());
        statements.push('\n');
    }
    std::fs::write(dir.join("statements.txt"), statements).expect("statements.txt writes");
    let alone: usize = runs.iter().map(|(_, _, bytes)| bytes).sum();
    println!("transaction, {} runs in one proof: compressed in {:?}, {} bytes, against {alone} for the runs alone", runs.len(), ms(compression), shared.len());
    println!("total {:?}, written to {}", ms(total.elapsed()), dir.display());
}

/// Reads a file of the client's directory, or says which one it could not read.
fn read(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))
}

fn verify(dir: &Path) -> Result<bool, String> {
    let key = VerificationKey::from_bytes(&read(dir, "verification.key")?).map_err(|e| format!("verification.key: {e:?}"))?;
    let text = String::from_utf8(read(dir, "statements.txt")?).map_err(|_| "statements.txt is not UTF-8".to_owned())?;
    let statements = text.lines().filter(|line| !line.trim().is_empty() && !line.starts_with('#')).map(Statement::parse).collect::<Result<Vec<_>, _>>()?;
    let ((fprime, seed), load) = timed(fprime);
    let (keys, build) = timed(|| {
        statements
            .iter()
            .map(|s| {
                let block = Application::from(app(&s.circuit).expect("parsed"));
                let spans = block.fields();
                LaneIvcKey::new(LaneAssembly::new(fprime.clone(), block, &spans).expect("the block fits"), seed)
            })
            .collect::<Vec<_>>()
    });
    println!("F' package on the lane cube at 2^19: loaded in {:?}; {} runs' keys built in {:?}", ms(load), keys.len(), ms(build));
    let runs: Vec<RunStatement<'_>> = statements.iter().zip(&keys).map(|(s, key)| RunStatement { key, steps: s.steps, z0: &s.z0, zn: &s.zn }).collect();
    let mut proofs = vec![("transaction".to_owned(), "transaction.bin".to_owned(), &runs[..])];
    proofs.extend((0..runs.len()).map(|i| (format!("run {i}, {}", statements[i].circuit), format!("run-{i}.bin"), &runs[i..=i])));
    let mut accepted = true;
    for (label, file, runs) in proofs {
        let bytes = read(dir, &file)?;
        let (first, time) = timed(|| verify_lane_ivc_compressed(&key, runs, &bytes));
        let (again, time_again) = timed(|| verify_lane_ivc_compressed(&key, runs, &bytes));
        assert_eq!(first, again, "{label}: two verifications agree");
        match first {
            Ok(()) => println!("{label}: {} bytes, verified in {:?} ({:?} the second time)", bytes.len(), ms(time), ms(time_again)),
            Err(reject) => {
                println!("{label}: {} bytes, rejected in {:?}: {reject:?}", bytes.len(), ms(time));
                accepted = false;
            }
        }
    }
    Ok(accepted)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, dir] = &args[..] else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match command.as_str() {
        "prove" => {
            prove(Path::new(dir));
            ExitCode::SUCCESS
        }
        "verify" => match verify(Path::new(dir)) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(message) => {
                eprintln!("verify: {message}");
                ExitCode::from(2)
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
