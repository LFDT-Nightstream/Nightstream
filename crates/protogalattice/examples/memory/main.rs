//! v1's IVC run over Lean's package for the step circuit on the lane cube (DR-018, DR-027, DR-030)
//! with an application attached on v1's layout, for `measure.py`, which records its memory.
//!
//! The package is v1's, pinned in `vectors/lane_package/`, at its one size, `2^19` ring elements
//! and `2^17` columns. The application is built in Rust with `StepBuilder<Row>`, as a user builds
//! one: `links` links of the reference chain in each step (`--chain`, 1 by default). A link is
//! `circuits::chain`, the first 4 elements of Poseidon2 on the state followed by 12 zeros, so one
//! link is the reference application, and each link adds 150 rows and 150 columns, so at most 134
//! links fit the 20,241 own columns `F'` leaves (Lean's `v1LaneFits_room`). The run starts from
//! the golden assembly's `z0` and seed in `vectors/lane_package/`, and takes at most 64 steps. The first step
//! only fills the assignment; each later step and the final fold fold the step before. The same
//! arguments always give the same bytes. Every stdout line is one JSON record. The last,
//! `benchmark_finished`, carries the SHAKE256 digest of the final proof and the chain's cells in
//! all four matrices.
//!
//! `--write` also saves the final proof. `--verify` proves nothing. It builds the IVC key, then
//! reads a saved proof and runs `verify_lane_ivc`, so the process's peak is the IVC verifier's.
//! Its `benchmark_finished` record's `accepted` is whether `verify_lane_ivc` accepted; a proving
//! run records `null` there, since each step's proof already passed the step verifier inside
//! `prove_lane`.
//!
//!   cargo run --release -p protogalattice --example memory -- <steps> [--chain <links>] [--write|--verify <proof>]

use std::io::Write;
use std::time::Instant;

use pgl_hash::poseidon2::{self, WIDTH, permute_with};
use pgl_testvec::{circuit_files, golden_words, lane_package_meta};
use protogalattice::circuits::chain;
use protogalattice::{Affine, Application, Cpu, Fq, KeySpec, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, Package, Row, StepBuilder, StepCircuit, verify_lane_ivc};

const USAGE: &str = "usage: memory <steps> [--chain <links>] [--write|--verify <proof>]";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let steps: u32 = args.first().and_then(|s| s.parse().ok()).expect(USAGE);
    assert!((1..=64).contains(&steps), "1 to 64 steps");
    let (links, rest): (u32, _) = match &args[1..] {
        [flag, links, rest @ ..] if flag == "--chain" => (links.parse().ok().filter(|&k| k > 0).expect(USAGE), rest),
        rest => (1, rest),
    };
    let total = Instant::now();
    emit(&format!(r#""event":"benchmark_started","steps":{steps},"chain":{links}"#));
    let meta = lane_package_meta();
    let seed: [u8; 32] = hex(meta["golden"]["seed"].as_str().expect("the golden seed")).try_into().expect("a 32-byte seed");
    let z0: Vec<Fq> = golden_words(&meta, "z0").into_iter().map(|v| Fq::from_canonical(v).expect("canonical")).collect();
    let zn = (0..steps * links).fold(z0.clone(), |z, _| chain_step(&z));
    let fprime = phase("load", || {
        let (ccs, witness, inputs) = circuit_files(&meta);
        Package::from_bytes(&ccs, &witness, inputs).expect("the package loads")
    });
    let assembly = phase("build", || {
        let block = Application::from(chain_circuit(links));
        let spans = block.fields();
        LaneAssembly::new(fprime, block, &spans).expect("the chain fits after the circuit")
    });
    let block_cells: usize = assembly.block().ccs().matrices().iter().map(Vec::len).sum();
    let (accepted, m, proof) = match rest {
        [] => {
            let (m, proof) = prove(&assembly, seed, &z0, steps);
            (None, m, proof)
        }
        [flag, path] if flag == "--write" => {
            let (m, proof) = prove(&assembly, seed, &z0, steps);
            std::fs::write(path, &proof).expect("the proof writes");
            (None, m, proof)
        }
        [flag, path] if flag == "--verify" => {
            let key = phase("setup", || LaneIvcKey::new(assembly, seed));
            let proof = phase("read", || std::fs::read(path).expect("the proof reads"));
            let m = key.lane_key().shape().m();
            (Some(phase("verify", || verify_lane_ivc(&key, steps, &z0, &zn, Some(&proof)).is_ok())), m, proof)
        }
        _ => panic!("{USAGE}"),
    };

    let mut digest = [0u8; 32];
    pgl_hash::shake::shake256(&proof, &mut digest);
    let accepted = accepted.map_or("null".to_owned(), |a| a.to_string());
    emit(&format!(
        r#""event":"benchmark_finished","steps":{steps},"m":{m},"block_cells":{block_cells},"accepted":{accepted},"proof_bytes":{},"proof_shake256":"{}","seconds":{:.3}"#,
        proof.len(),
        digest.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        total.elapsed().as_secs_f64()
    ));
}

/// Prove `steps` recursive steps of the assembly and the final fold, and return the witness length
/// `m` and the final proof.
fn prove(assembly: &LaneAssembly, seed: [u8; 32], z0: &[Fq], steps: u32) -> (usize, Vec<u8>) {
    let setup = phase("setup", || LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), assembly.profile(), KeySpec::Seed(seed)).expect("the assembly's setup"));
    let cpu = Cpu::with_memory_limit(u64::MAX);
    let mut ivc = LaneIvc::start(assembly, &setup, &cpu, z0).expect("the run starts");
    for k in 1..=steps {
        phase(&format!("step {k}"), || ivc.step(&[]).expect("an honest step proves"));
    }
    let proof = phase("finish", || ivc.finish().expect("the final fold").expect("a proof after a step"));
    (setup.verifier_key().shape().m(), proof.to_bytes())
}

/// `links` links of the reference chain as one step, `circuits::chain`'s circuit with its
/// permutation repeated on the first 4 lanes of the one before.
fn chain_circuit(links: u32) -> StepCircuit {
    let mut b = StepBuilder::new(Row, chain::STATE_WIDTH, 0);
    let mut z: Vec<Affine> = b.input_state().into_iter().map(Affine::from).collect();
    for _ in 0..links {
        let mut state: [Affine; WIDTH] = core::array::from_fn(|i| z.get(i).cloned().unwrap_or_else(|| Fq::ZERO.into()));
        permute_with(&mut state, &mut |x| b.pow7(x).into());
        z = state[..chain::STATE_WIDTH].to_vec();
    }
    b.finish(&z).expect("a well-formed step")
}

/// One link of the reference chain on values, for the verifier's `zn`: the first 4 elements of
/// Poseidon2 on `z` followed by 12 zeros.
fn chain_step(z: &[Fq]) -> Vec<Fq> {
    let mut s = [Fq::ZERO; WIDTH];
    s[..chain::STATE_WIDTH].copy_from_slice(z);
    poseidon2::permute(&mut s);
    s[..chain::STATE_WIDTH].to_vec()
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

fn phase<T>(name: &str, f: impl FnOnce() -> T) -> T {
    emit(&format!(r#""event":"phase_started","phase":"{name}""#));
    let t = Instant::now();
    let out = f();
    emit(&format!(r#""event":"phase_finished","phase":"{name}","seconds":{:.3}"#, t.elapsed().as_secs_f64()));
    out
}

/// One record per line, flushed, so that the sampler sees each phase as it starts.
fn emit(fields: &str) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{{{fields}}}").expect("stdout");
    out.flush().expect("stdout");
}
