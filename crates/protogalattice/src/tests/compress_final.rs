//! Tests of the compressed final proof on the lane cube (`lifecycle::compressed`; DR-028's unit C8,
//! moved to the lane IVC by DR-030's unit H6d, without the last fold since DR-033's item 6).
//!
//! No real run fits the tests' key of 512 blocks: `F'`'s input slot alone is wider at κ = 17. So
//! the small tests take the parts of two tiny runs of the counter on the lane cube (κ = 2, `2^11`
//! elements, where a step takes milliseconds), each run's `U_n` and its last fresh instance's
//! commitment and input state, and the honest argument of two toy runs, with fresh sum-checks of the
//! tiny runs' shape in place of the toys'. The proof they make decodes, though its argument is for
//! other runs. On it the bytes read back exactly, every malformed byte string has its reason, a
//! changed byte decodes to another proof or not at all, and the verifier checks each run's
//! statement before the argument, which refuses runs of κ = 2. The runs at v1 are ignored and run
//! in release (`cargo test --release -p protogalattice --lib compress_final_v1 -- --ignored
//! --nocapture --test-threads 1`); they prove, compress, serialize, read back and verify one real
//! run, three, four of two steps and eight of two steps, the most the pinned rows hold.

use std::boxed::Box;
use std::string::String;
use std::sync::OnceLock;
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq, Q, codec};

use super::compress::small_key;
use super::compress_argument::honest;
use super::lane_ivc::{lane_v1, tiny};
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::support::backend::{Cpu, Secret};
use crate::circuit::ccs::builder::StepCircuit;
use crate::circuit::apps::{chain, counter, inverse};
use crate::compress::akita::SCHEDULES;
use crate::compress::key::{SEED, V1_BLOCKS};
use crate::compress::layout::CAPACITY;
use crate::compress::{CompressError, ProverKey, VerificationKey};
use crate::folding::{LaneAccumulator, LaneFresh, LaneSetup};
use crate::lifecycle::{CompressedFinalProof, CompressedReject, IvcReject, LaneIvc, LaneIvcKey, RunPart, RunStatement, compress_finished_runs, compress_lane_ivc, verify_lane_ivc_compressed};
use crate::support::wire::FormatError;

/// One run's statement and its part of a compressed final proof.
struct Ivc {
    key: LaneIvcKey,
    steps: u32,
    z0: Vec<Fq>,
    zn: Vec<Fq>,
    part: RunPart,
}

impl Ivc {
    fn statement(&self) -> RunStatement<'_> {
        RunStatement { key: &self.key, steps: self.steps, z0: &self.z0, zn: &self.zn }
    }
}

/// `steps` honest steps of the counter on the tiny circuit from zeros, taken before the last fold
/// as the compression takes them: `U_n`, and the last assignment's commitment and input state.
fn tiny_run(steps: u32) -> Ivc {
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let z0 = vec![Fq::ZERO; 4];
    let (zn, part) = {
        let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
        for _ in 0..steps {
            ivc.step(&[]).expect("an honest step");
        }
        let zn = ivc.state().to_vec();
        let (setup, backend, state, z) = ivc.last().expect("a run of steps");
        let (instance, fresh) = LaneFresh::new(setup, backend, z).expect("the last fresh instance");
        let input_state = instance.public()[..setup.verifier_key().shape().state_width()].to_vec();
        (zn, RunPart { running: state.accumulator().clone(), fresh: Some(fresh), input_state })
    };
    Ivc { key: LaneIvcKey::new(assembly, [1; 32]), steps, z0, zn, part }
}

/// Two tiny runs of the counter on the lane cube, of 2 and 3 steps, and a compressed final proof of
/// their parts with the argument of two toy runs, whose runs, like these, have two steps or more and
/// 4 matrices. Its fresh sum-checks take the tiny runs' `ℓ₀ + ℓ₁` rounds of `kh + 1` elements.
struct Mixed {
    runs: [Ivc; 2],
    proof: CompressedFinalProof,
    bytes: Vec<u8>,
}

fn mixed() -> &'static Mixed {
    static MIXED: OnceLock<Mixed> = OnceLock::new();
    MIXED.get_or_init(|| {
        let runs = [tiny_run(2), tiny_run(3)];
        let mut argument = honest().clone();
        argument.fresh = runs
            .iter()
            .map(|run| {
                let shape = run.key.lane_key().shape();
                (0..shape.ell()).map(|round| (0..=shape.kh()).map(|c| E { re: Fq::reduce((100 * round + c + 1) as u64), im: Fq::reduce(run.steps.into()) }).collect()).collect()
            })
            .collect();
        let proof = CompressedFinalProof { runs: runs.iter().map(|run| run.part.clone()).collect(), argument };
        let bytes = proof.to_bytes();
        Mixed { runs, proof, bytes }
    })
}

impl Mixed {
    fn statements(&self) -> Vec<RunStatement<'_>> {
        self.runs.iter().map(Ivc::statement).collect()
    }
}

/// Where each part of a compressed final proof's bytes starts.
struct Offsets {
    parts: Vec<Part>,
    fresh: Vec<usize>,
    named: Vec<usize>,
    witness_commitment: usize,
    inverse_commitment: usize,
    rounds: usize,
    witness_value: usize,
    inverse_values: usize,
    key_part: usize,
    key_rounds: usize,
    key_value: usize,
    opening: usize,
    end: usize,
}

/// Where a run's part starts: `U_n`, after two steps or more, the last fresh instance's commitment
/// and its input state.
struct Part {
    acc: Option<usize>,
    fresh: usize,
    input: usize,
}

const E_BYTES: usize = 16;

fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

/// The offsets that the runs' keys give and the lengths the bytes state, from the layout of
/// `lifecycle::compressed`.
fn offsets(runs: &[RunStatement<'_>], bytes: &[u8]) -> Offsets {
    let mut at = 5;
    let parts = runs
        .iter()
        .map(|run| {
            let s = run.key.lane_key().shape();
            let acc = (run.steps >= 2).then(|| {
                let acc = at;
                at += 8 * run.key.lane_key().protocol().word_count(s);
                acc
            });
            let fresh = at;
            let input = fresh + codec::RQ_BYTES * s.kappa();
            at = input + 8 * s.state_width();
            Part { acc, fresh, input }
        })
        .collect();
    let fresh = runs
        .iter()
        .map(|run| {
            let (start, s) = (at, run.key.lane_key().shape());
            at += E_BYTES * s.ell() * (s.kh() + 1);
            start
        })
        .collect();
    let named = runs
        .iter()
        .filter(|run| run.steps >= 2)
        .chain(runs)
        .map(|run| {
            let start = at;
            at += E_BYTES * D * (1 + run.key.lane_key().shape().s());
            start
        })
        .collect();
    let string = |at: &mut usize| {
        let start = *at;
        *at += 8 + word(bytes, start) as usize;
        start
    };
    let witness_commitment = string(&mut at);
    let inverse_commitment = string(&mut at);
    let rounds = at;
    at += 8 + 4 * E_BYTES * word(bytes, rounds) as usize;
    let witness_value = at;
    let inverse_values = witness_value + E_BYTES;
    let key_part = inverse_values + 4 * E_BYTES;
    let key_rounds = key_part + E_BYTES;
    at = key_rounds + 8 + 3 * E_BYTES * word(bytes, key_rounds) as usize;
    let key_value = at;
    at += E_BYTES;
    let opening = string(&mut at);
    Offsets { parts, fresh, named, witness_commitment, inverse_commitment, rounds, witness_value, inverse_values, key_part, key_rounds, key_value, opening, end: at }
}

fn set_word(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn plus_one(bytes: &mut [u8], at: usize) {
    set_word(bytes, at, (word(bytes, at) + 1) % Q);
}

// --- The bytes ------------------------------------------------------------------------------

#[test]
fn the_bytes_read_back_exactly_and_have_the_layouts_parts() {
    let m = mixed();
    let statements = m.statements();
    assert_eq!(CompressedFinalProof::from_bytes(&statements, &m.bytes).as_ref(), Ok(&m.proof));
    assert_eq!(&m.bytes[..5], b"PGL\x0f\x01", "the header, kind 15, version 1");
    let o = offsets(&statements, &m.bytes);
    assert_eq!(o.end, m.bytes.len(), "the parts fill the bytes");
    let a = &m.proof.argument;
    for (run, part) in m.runs.iter().zip(&o.parts) {
        let acc = part.acc.expect("U_n after two steps or more");
        let words: Vec<u8> = run.part.running.instance().words().iter().flat_map(|w| w.get().to_le_bytes()).collect();
        assert_eq!(&m.bytes[acc..part.fresh], &words[..], "U_n's words without the index");
        assert_eq!(word(&m.bytes, part.fresh), run.part.fresh.as_ref().expect("multi-step commitment").elements()[0].coeff(0).get(), "the commitment's first coefficient");
        assert_eq!(word(&m.bytes, part.input), run.part.input_state[0].get(), "the input state's first word");
    }
    assert_eq!(word(&m.bytes, o.fresh[1]), a.fresh[1][0][0].re.get(), "run 1's first fresh coefficient");
    assert_eq!(&m.bytes[o.witness_commitment + 8..o.inverse_commitment], &a.witness_commitment[..]);
    assert_eq!(&m.bytes[o.inverse_commitment + 8..o.rounds], &a.inverse_commitment[..]);
    assert_eq!(word(&m.bytes, o.rounds), a.rounds.len() as u64);
    assert_eq!(word(&m.bytes, o.key_rounds), a.key_rounds.len() as u64);
    assert_eq!(&m.bytes[o.opening + 8..], &a.opening[..]);
    assert_eq!((word(&m.bytes, o.key_value), word(&m.bytes, o.key_value + 8)), (a.key_value.re.get(), a.key_value.im.get()));
    assert_eq!(word(&m.bytes, o.named[3]), a.named[3].eval_k[0].re.get());
}

/// A run of one step has no `U_n` in the bytes: the decoder gives it `u_⊥`.
#[test]
fn a_run_of_one_step_has_no_accumulator_in_its_bytes() {
    let one = tiny_run(1);
    assert_eq!(one.part.running, LaneAccumulator::initial(one.key.lane_key()), "U_1 is u_⊥");
    let three = &mixed().runs[1];
    assert_eq!(three.part.running.index(), 2, "U_3 after two folds");
    let mut argument = mixed().proof.argument.clone();
    argument.fresh[0] = argument.fresh[1].clone();
    argument.named.remove(0);
    let proof = CompressedFinalProof { runs: vec![one.part.clone(), three.part.clone()], argument };
    let bytes = proof.to_bytes();
    let statements = [one.statement(), three.statement()];
    assert_eq!(CompressedFinalProof::from_bytes(&statements, &bytes).as_ref(), Ok(&proof));
    let o = offsets(&statements, &bytes);
    assert_eq!((o.parts[0].acc, o.parts[0].fresh), (None, 5), "run 0's commitment first");
    assert_eq!(o.named.len(), 3, "one running claim, two fresh");
}

/// A change to the bytes, by name, and the reason it must give.
type Malformed = (&'static str, Box<dyn Fn(&mut Vec<u8>)>, FormatError);

/// Every malformed byte string has its reason: the header, the length, a word of `q` or more in
/// each part, a count or a length that the bytes cannot hold or that leaves a byte, a commitment
/// that is not Akita's canonical encoding, no steps, and other runs.
#[test]
fn every_malformed_byte_string_has_its_reason() {
    let m = mixed();
    let statements = m.statements();
    let o = offsets(&statements, &m.bytes);
    let decode = |bytes: &[u8]| CompressedFinalProof::from_bytes(&statements, bytes).map(|_| ());
    let edited = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = m.bytes.clone();
        edit(&mut bytes);
        decode(&bytes)
    };
    let q_at = |at: usize| move |b: &mut Vec<u8>| set_word(b, at, Q);
    let set = |at: usize, value: u64| move |b: &mut Vec<u8>| set_word(b, at, value);
    let length = |at: usize| word(&m.bytes, at);
    let huge = 1u64 << 40;
    let acc = |run: usize| o.parts[run].acc.expect("U_n");

    let cases: Vec<Malformed> = vec![
        ("no bytes", Box::new(|b| b.clear()), FormatError::Header),
        ("kind 10, the stacked runs' compressed proof", Box::new(|b| b[3] = 10), FormatError::Header),
        ("kind 14", Box::new(|b| b[3] = 14), FormatError::Header),
        ("version 2", Box::new(|b| b[4] = 2), FormatError::Version(2)),
        ("the header alone", Box::new(|b| b.truncate(5)), FormatError::Length),
        ("the last byte cut", Box::new(|b| b.truncate(b.len() - 1)), FormatError::Length),
        ("a byte more", Box::new(|b| b.push(0)), FormatError::Length),
        ("U_n of run 0, q", Box::new(q_at(acc(0))), FormatError::NonCanonical),
        ("U_n of run 1, its last word, q", Box::new(q_at(o.parts[1].fresh - 8)), FormatError::NonCanonical),
        ("the commitment of run 0, q", Box::new(q_at(o.parts[0].fresh)), FormatError::NonCanonical),
        ("the input state of run 1, q", Box::new(q_at(o.parts[1].input)), FormatError::NonCanonical),
        ("run 0's first fresh coefficient, q", Box::new(q_at(o.fresh[0])), FormatError::NonCanonical),
        ("run 1's last fresh coefficient, q", Box::new(q_at(o.named[0] - 8)), FormatError::NonCanonical),
        ("the last named value, q", Box::new(q_at(o.witness_commitment - 8)), FormatError::NonCanonical),
        ("W's length, q", Box::new(q_at(o.witness_commitment)), FormatError::NonCanonical),
        ("W's length, beyond the bytes", Box::new(set(o.witness_commitment, huge)), FormatError::Length),
        ("W's length plus one", Box::new(set(o.witness_commitment, length(o.witness_commitment) + 1)), FormatError::NonCanonical),
        ("V's length minus one", Box::new(set(o.inverse_commitment, length(o.inverse_commitment) - 1)), FormatError::NonCanonical),
        ("the round count, q", Box::new(q_at(o.rounds)), FormatError::NonCanonical),
        ("the round count, beyond the bytes", Box::new(set(o.rounds, huge)), FormatError::Length),
        ("a round's coefficient, q", Box::new(q_at(o.rounds + 8)), FormatError::NonCanonical),
        ("W's value, q", Box::new(q_at(o.witness_value + 8)), FormatError::NonCanonical),
        ("V's last value, q", Box::new(q_at(o.key_part - 8)), FormatError::NonCanonical),
        ("the key part, q", Box::new(q_at(o.key_part)), FormatError::NonCanonical),
        ("the key round count, beyond the bytes", Box::new(set(o.key_rounds, huge)), FormatError::Length),
        ("a key round's coefficient, q", Box::new(q_at(o.key_value - 8)), FormatError::NonCanonical),
        ("the key's value, q", Box::new(q_at(o.key_value)), FormatError::NonCanonical),
        ("the opening's length, q", Box::new(q_at(o.opening)), FormatError::NonCanonical),
        ("the opening's length plus one", Box::new(set(o.opening, length(o.opening) + 1)), FormatError::Length),
        ("the opening's length minus one", Box::new(set(o.opening, length(o.opening) - 1)), FormatError::Length),
    ];
    for (name, edit, want) in &cases {
        assert_eq!(edited(edit.as_ref()), Err(*want), "{name}");
    }
    // The commitments' lengths fit, so a commitment refused here is refused by Akita's decoder.
    assert_eq!(length(o.witness_commitment) as usize, m.proof.argument.witness_commitment.len());

    let mut no_steps = statements.clone();
    no_steps[1].steps = 0;
    assert_eq!(CompressedFinalProof::from_bytes(&no_steps, &m.bytes), Err(FormatError::Invalid), "a run of no steps");
    let mut one_step = statements.clone();
    one_step[0].steps = 1;
    assert!(CompressedFinalProof::from_bytes(&one_step, &m.bytes).is_err(), "run 0 read as a run of one step");
    assert!(CompressedFinalProof::from_bytes(&statements[..1], &m.bytes).is_err(), "one run fewer");
    let three = [statements[0], statements[1], statements[1]];
    assert!(CompressedFinalProof::from_bytes(&three, &m.bytes).is_err(), "one run more");
    assert!(CompressedFinalProof::from_bytes(&[], &m.bytes).is_err(), "no runs");
}

/// A changed byte in any part decodes to another proof, whose bytes are the changed ones, or not
/// at all: each proof has one encoding. Each part's first, middle and last bytes are changed, and
/// every byte of the two commitments.
#[test]
fn a_changed_byte_decodes_to_another_proof_or_not_at_all() {
    let m = mixed();
    let statements = m.statements();
    let o = offsets(&statements, &m.bytes);
    let mut starts: Vec<usize> = o.parts.iter().flat_map(|p| p.acc.into_iter().chain([p.fresh, p.input])).collect();
    starts.extend(o.fresh.iter().copied());
    starts.extend(o.named.iter().copied());
    starts.extend([o.witness_commitment, o.inverse_commitment, o.rounds, o.witness_value, o.inverse_values, o.key_part, o.key_rounds, o.key_value, o.opening, o.end]);
    let mut positions: Vec<usize> = starts.windows(2).flat_map(|part| [part[0], (part[0] + part[1]) / 2, part[1] - 1]).collect();
    positions.extend(o.witness_commitment + 8..o.rounds);
    positions.extend((o.opening + 8..o.end).step_by(997));
    let (mut decoded, mut refused) = (0, 0);
    for at in positions {
        let mut bytes = m.bytes.clone();
        bytes[at] ^= 1;
        match CompressedFinalProof::from_bytes(&statements, &bytes) {
            Ok(proof) => {
                assert_ne!(proof, m.proof, "byte {at}");
                assert_eq!(proof.to_bytes(), bytes, "byte {at}: one encoding");
                decoded += 1;
            }
            Err(_) => refused += 1,
        }
    }
    assert!(decoded > 0 && refused > 0, "{decoded} decoded, {refused} refused");
}

// --- The verifier before the argument -------------------------------------------------------

/// v1's pinned verification key, as a node holds it.
fn v1_key() -> VerificationKey {
    VerificationKey::from_bytes(SCHEDULES[1].key).expect("v1's pinned key")
}

/// The verifier's reasons in its order: each run's widths and steps, the decoding, then the
/// argument, which refuses runs of κ = 2. Every change after the decoding, to a run's statement or
/// to its part, is the argument's: `Pre`'s checks hold by the decoding.
#[test]
fn the_verifier_checks_each_runs_statement_before_the_argument() {
    let m = mixed();
    let key = v1_key();
    let o = offsets(&m.statements(), &m.bytes);
    let verify = |statements: &[RunStatement<'_>], bytes: &[u8]| verify_lane_ivc_compressed(&key, statements, bytes);
    let run = |run, reject| Err(CompressedReject::Run { run, reject });
    let edited = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = m.bytes.clone();
        edit(&mut bytes);
        bytes
    };
    let kappa = Err(CompressedReject::Argument(CompressError::Statement("the run's key does not have 17 rows")));
    assert_eq!(verify(&m.statements(), &m.bytes), kappa, "both runs decode");

    let mut s = m.statements();
    s[1].z0 = &m.runs[1].z0[..3];
    assert_eq!(verify(&s, &m.bytes), run(1, IvcReject::StateWidth));
    s[1].zn = &m.runs[1].zn[..3];
    assert_eq!(verify(&s, &m.bytes), run(1, IvcReject::StateWidth));
    s[0].steps = 0;
    assert_eq!(verify(&s, &m.bytes), run(0, IvcReject::Steps), "run 0's steps before run 1's widths");
    let mut s = m.statements();
    s[1].steps = 65;
    assert_eq!(verify(&s, &m.bytes), run(1, IvcReject::Steps), "more than L steps");
    assert_eq!(verify(&m.statements(), &m.bytes[..m.bytes.len() - 1]), Err(CompressedReject::Encoding(FormatError::Length)));

    let mut s = m.statements();
    s.swap(0, 1);
    assert!(matches!(verify(&s, &m.bytes), Err(CompressedReject::Encoding(_)) | Err(CompressedReject::Argument(_))), "the runs in another order");
    let mut s = m.statements();
    s[1].zn = &m.runs[0].zn;
    assert_eq!(verify(&s, &m.bytes), kappa, "another final state");
    assert_eq!(verify(&m.statements(), &edited(&|b| plus_one(b, o.parts[1].input))), kappa, "another input state");
    assert_eq!(verify(&m.statements(), &edited(&|b| plus_one(b, o.parts[0].fresh))), kappa, "another commitment");
    assert_eq!(verify(&m.statements(), &edited(&|b| plus_one(b, o.named[0]))), kappa, "a named value is the argument's");
}

/// The compression refuses a run of no steps, a run that is not of its key's assembly, a run the
/// argument does not take, of κ = 2, and before any run's work a batch that no pinned Akita row
/// holds: under the tests' key of 512 blocks, whose one row `(16, 16)` holds one claim of `2^15`
/// cells but not two, a run of two steps.
#[test]
fn compression_refuses_a_run_of_no_steps_another_key_and_runs_of_another_kappa() {
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    let key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    let start = || LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    let stepped = || {
        let mut ivc = start();
        ivc.step(&[]).expect("an honest step");
        ivc
    };
    assert_eq!(compress_lane_ivc(small_key(), &[(&key, &start())]), Err(CompressError::Statement("a run of no steps has no final proof")));
    let other = LaneIvcKey::new(assembly.clone(), [2; 32]);
    let run = stepped();
    assert_eq!(compress_lane_ivc(small_key(), &[(&other, &run)]), Err(CompressError::Statement("a run is not of its key's assembly")));
    assert_eq!(compress_lane_ivc(small_key(), &[(&key, &run)]), Err(CompressError::Statement("the run's key does not have 17 rows")));
    assert!(run.finish().expect("the run goes on to its final proof").is_some(), "the compression leaves the run as it was");
    let mut two = stepped();
    two.step(&[]).expect("an honest step");
    assert_eq!(compress_lane_ivc(small_key(), &[(&key, &two)]), Err(CompressError::Layout(CAPACITY)), "the rows' capacity, before the run's κ");
}

// --- v1 -------------------------------------------------------------------------------------

/// The assembly of `app` at v1 on the lane cube, its key under the compression's seed and its
/// prover's setup.
fn v1_assembly(app: StepCircuit) -> (LaneAssembly, LaneIvcKey, LaneSetup) {
    let assembly = super::on_fields(lane_v1().clone(), app).expect("the block fits");
    let key = LaneIvcKey::new(assembly.clone(), SEED);
    let setup = key.prover_setup();
    (assembly, key, setup)
}

fn seconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

/// Proves the runs from `z0`, each of application `runs[i].0` for its steps with these private
/// inputs, the runs of one application on one assembly, compresses them into one proof, writes its
/// bytes, reads them back and verifies them as a node does, then refuses a changed opening, a
/// changed run and the runs in another order. Prints the sizes and the times.
fn compress_final_v1(apps: Vec<StepCircuit>, runs: Vec<(usize, Vec<Vec<Secret<Fq>>>)>) {
    compress_final_with_assemblies(apps.into_iter().map(v1_assembly).collect(), runs);
}

fn compress_final_with_assemblies(built: Vec<(LaneAssembly, LaneIvcKey, LaneSetup)>, runs: Vec<(usize, Vec<Vec<Secret<Fq>>>)>) {
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let start = Instant::now();
    let cpu = Cpu::default();
    let ivcs: Vec<LaneIvc<'_>> = runs
        .iter()
        .map(|(app, steps)| {
            let (assembly, _, setup) = &built[*app];
            let mut ivc = LaneIvc::start(assembly, setup, &cpu, &z0).expect("starts");
            for inputs in steps {
                ivc.step(inputs).expect("an honest step");
            }
            ivc
        })
        .collect();
    let finals: Vec<(u32, Vec<Fq>)> = ivcs.iter().map(|ivc| (ivc.steps(), ivc.state().to_vec())).collect();
    std::println!("{} runs on {:?}: {:.1} s", ivcs.len(), built[0].1.lane_key().protocol(), seconds(start));
    let start = Instant::now();
    let prover = ProverKey::new(&SEED, V1_BLOCKS).expect("v1's prover key");
    std::println!("prover key: {:.1} s", seconds(start));
    let start = Instant::now();
    let pairs: Vec<(&LaneIvcKey, &LaneIvc<'_>)> = runs.iter().map(|(app, _)| &built[*app].1).zip(&ivcs).collect();
    let compressed = compress_lane_ivc(&prover, &pairs).expect("the compressed final proof");
    let compress = seconds(start);
    drop(prover);
    let start = Instant::now();
    let bytes = compressed.to_bytes();
    let write = seconds(start);

    let key = VerificationKey::from_bytes(SCHEDULES[1].key).expect("v1's pinned key");
    let statements: Vec<RunStatement<'_>> = runs.iter().zip(&finals).map(|((app, _), (steps, zn))| RunStatement { key: &built[*app].1, steps: *steps, z0: &z0, zn }).collect();
    let start = Instant::now();
    let read = CompressedFinalProof::from_bytes(&statements, &bytes).expect("the bytes read back");
    let read_time = seconds(start);
    assert_eq!(read, compressed);
    let start = Instant::now();
    verify_lane_ivc_compressed(&key, &statements, &bytes).expect("the compressed final proof verifies");
    let first = seconds(start);
    let start = Instant::now();
    verify_lane_ivc_compressed(&key, &statements, &bytes).expect("again");
    let again = seconds(start);

    let o = offsets(&statements, &bytes);
    let parts = o.fresh[0] - 5;
    let opening = o.end - o.opening - 8;
    std::println!(
        "N = {}: {} bytes, {} of the runs' parts, {} of the argument with {} of Akita's opening; compress {:.2} s, to_bytes {:.3} s, from_bytes {:.3} s, verify {:.3} s with Akita's setup and {:.3} s after",
        statements.len(),
        bytes.len(),
        parts,
        bytes.len() - 5 - parts,
        opening,
        compress,
        write,
        read_time,
        first,
        again
    );

    let mut changed = bytes.clone();
    changed[o.opening + 8 + opening / 2] ^= 1;
    assert_eq!(verify_lane_ivc_compressed(&key, &statements, &changed), Err(CompressedReject::Argument(CompressError::Rejected("the Akita opening fails"))), "a changed opening");
    let last = statements.len() - 1;
    if statements[last].key.lane_key().protocol() == crate::LaneProtocol::CompactV2 && statements[last].steps >= 2 {
        let mut changed = bytes.clone();
        plus_one(&mut changed, o.parts[last].fresh - 2 * codec::RQ_BYTES);
        assert!(CompressedFinalProof::from_bytes(&statements, &changed).is_ok());
        assert!(verify_lane_ivc_compressed(&key, &statements, &changed).is_err(), "the verifier binds the rehashed c₀");
    }
    for (name, at) in [("a changed input state", o.parts[last].input), ("a changed commitment", o.parts[last].fresh), ("a changed fresh round", o.fresh[last])] {
        let mut changed = bytes.clone();
        plus_one(&mut changed, at);
        assert!(matches!(verify_lane_ivc_compressed(&key, &statements, &changed), Err(CompressedReject::Argument(CompressError::Rejected(_)))), "{name}");
    }
    let mut changed = bytes.clone();
    plus_one(&mut changed, o.named[0]);
    assert!(matches!(verify_lane_ivc_compressed(&key, &statements, &changed), Err(CompressedReject::Argument(CompressError::Rejected(_)))), "a changed named value");
    let mut other = statements.clone();
    other[last].zn = &z0;
    assert!(matches!(verify_lane_ivc_compressed(&key, &other, &bytes), Err(CompressedReject::Argument(CompressError::Rejected(_)))), "another final state");
    if statements.len() > 1 {
        let mut swapped = statements.clone();
        swapped.swap(0, last);
        assert!(verify_lane_ivc_compressed(&key, &swapped, &bytes).is_err(), "the runs in another order");
        assert!(verify_lane_ivc_compressed(&key, &statements[..last], &bytes).is_err(), "one run fewer");
    }
}

#[test]
#[ignore = "proves a one-step direct assignment under the registered compact package"]
fn factored_fresh_wire_binds_the_statement_and_coefficient_messages() {
    let assembly = super::lane_ivc::compact_chain_assembly();
    let key = LaneIvcKey::new(assembly.clone(), SEED);
    let setup = key.prover_setup();
    let cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    ivc.step(&[]).unwrap();
    let (prover, _) = ProverKey::deferred_pinned(&SEED, V1_BLOCKS).unwrap();
    let proof = compress_lane_ivc(&prover, &[(&key, &ivc)]).unwrap();
    let bytes = proof.to_bytes();
    let zn = ivc.state().to_vec();
    let consumed = compress_finished_runs(&prover, vec![(&key, ivc)]).unwrap();
    assert_eq!(consumed.to_bytes(), bytes, "compress_finished_runs matches compress_lane_ivc on one-step CompactV2");
    let statements = [RunStatement { key: &key, steps: 1, z0: &z0, zn: &zn }];
    let verify = |statements: &[RunStatement<'_>], bytes: &[u8]| verify_lane_ivc_compressed(prover.verification_key(), statements, bytes);
    assert_eq!(&bytes[..5], b"PGL\x11\x02");
    assert_eq!(CompressedFinalProof::from_bytes(&statements, &bytes).unwrap(), proof);
    verify(&statements, &bytes).unwrap();

    let mut relabeled = bytes.clone();
    relabeled[3] = 16;
    assert!(verify(&statements, &relabeled).is_err());
    let mut wrong_state = zn.clone();
    wrong_state[0] += Fq::ONE;
    assert!(verify(&[RunStatement { zn: &wrong_state, ..statements[0] }], &bytes).is_err());

    let fresh_offset = 5 + 8 * proof.runs[0].input_state.len();
    let a = proof.argument.fresh_only.as_ref().unwrap();
    let fresh_len: usize = a.fresh.iter().flatten().map(|round| E_BYTES * round.len()).sum();
    let named_len: usize = a.named.iter().map(|values| E_BYTES * values.len()).sum();
    let main_offset = fresh_offset + fresh_len + named_len + 8 + a.witness_commitment.len() + 8;
    for offset in [fresh_offset, main_offset, main_offset + E_BYTES] {
        let mut altered = bytes.clone();
        plus_one(&mut altered, offset);
        assert!(CompressedFinalProof::from_bytes(&statements, &altered).is_ok());
        assert!(verify(&statements, &altered).is_err());
    }
}

/// One run of the reference application, three steps, at v1.
#[test]
#[ignore = "proves and compresses one run at v1's 2^19 with v1's key: run in release"]
fn compress_final_v1_one_run() {
    compress_final_v1(vec![chain::circuit()], vec![(0, vec![vec![]; 3])]);
}

#[test]
#[ignore = "proves and compresses three steps with the compact lane package at 2^19"]
fn compact_ivc_compression_checks_public_statement() {
    let assembly = super::lane_ivc::compact_chain_assembly();
    let key = LaneIvcKey::new(assembly.clone(), SEED);
    let setup = key.prover_setup();
    compress_final_with_assemblies(vec![(assembly, key, setup)], vec![(0, vec![vec![]; 3])]);
}

fn inverse_inputs(a: u64) -> Vec<Secret<Fq>> {
    vec![Secret::new(Fq::reduce(a)), Secret::new(Fq::reduce(a).inv())]
}

#[test]
fn compress_finished_runs_rejects_empty_and_zero_step_runs() {
    let key = small_key();
    assert!(compress_finished_runs(key, Vec::new()).is_err());
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let z0 = vec![Fq::ZERO; 4];
    let ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    let ivc_key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    assert!(compress_finished_runs(key, vec![(&ivc_key, ivc)]).is_err());
}

/// Three runs of 1, 2, and 3 steps prove identically under `compress_lane_ivc` and
/// `compress_finished_runs`.
#[test]
#[ignore = "proves and compresses mixed 1/2/3-step runs at v1's 2^19: run in release"]
fn compress_finished_runs_matches_compress_lane_ivc_on_mixed_steps() {
    let apps = [chain::circuit(), inverse::circuit(), counter::circuit()];
    let setups: Vec<_> = apps
        .into_iter()
        .map(|app| {
            let assembly = super::on_fields(lane_v1().clone(), app).unwrap();
            let key = LaneIvcKey::new(assembly.clone(), SEED);
            let setup = key.prover_setup();
            (assembly, key, setup)
        })
        .collect();
    let cpu = Cpu::default();
    let z0 = vec![Fq::ZERO; 4];
    let step_inputs = [vec![vec![]], vec![inverse_inputs(5), inverse_inputs(7)], vec![vec![]; 3]];
    let mut runs = Vec::with_capacity(setups.len());
    for ((assembly, _, setup), inputs) in setups.iter().zip(&step_inputs) {
        let mut ivc = LaneIvc::start(assembly, setup, &cpu, &z0).unwrap();
        for inp in inputs {
            ivc.step(inp).unwrap();
        }
        runs.push(ivc);
    }
    let zns: Vec<Vec<Fq>> = runs.iter().map(|r| r.state().to_vec()).collect();
    let steps: Vec<u32> = runs.iter().map(LaneIvc::steps).collect();
    let prover = ProverKey::new(&SEED, V1_BLOCKS).unwrap();
    let borrowed = {
        let pairs: Vec<_> = setups.iter().zip(&runs).map(|((_, key, _), run)| (key, run)).collect();
        compress_lane_ivc(&prover, &pairs).unwrap()
    };
    let consumed = {
        let pairs: Vec<_> = setups.iter().zip(runs).map(|((_, key, _), run)| (key, run)).collect();
        compress_finished_runs(&prover, pairs).unwrap()
    };
    let bytes = consumed.to_bytes();
    assert_eq!(bytes, borrowed.to_bytes(), "compress_finished_runs matches compress_lane_ivc on mixed 1/2/3-step runs");
    let statements: Vec<_> = setups
        .iter()
        .zip(&steps)
        .zip(&zns)
        .map(|(((_, key, _), &steps), zn)| RunStatement { key, steps, z0: &z0, zn })
        .collect();
    verify_lane_ivc_compressed(prover.verification_key(), &statements, &bytes).unwrap();
}

/// Three runs of three applications at v1, one compressed final proof: the reference application
/// after one step, `inverse` after two and the counter after three.
#[test]
#[ignore = "proves and compresses three runs at v1's 2^19 with v1's key: run in release"]
fn compress_final_v1_three_runs() {
    compress_final_v1(vec![chain::circuit(), inverse::circuit(), counter::circuit()], vec![(0, vec![vec![]]), (1, vec![inverse_inputs(5), inverse_inputs(7)]), (2, vec![vec![]; 3])]);
}

/// `runs` runs of `inverse` of two steps each at v1, each on its own private inputs, so on its own
/// states, in one compressed final proof: two claims a run, one with its table.
fn two_step_runs(runs: u64) {
    compress_final_v1(vec![inverse::circuit()], (0..runs).map(|run| (0, vec![inverse_inputs(2 * run + 3), inverse_inputs(2 * run + 4)])).collect());
}

/// Four runs of two steps, 8 claims, on the pinned row `(29, 29)` (`akita`'s capacity).
#[test]
#[ignore = "proves four runs of two steps at v1's 2^19 and compresses them with v1's key: run in release"]
fn compress_final_v1_four_two_step_runs() {
    two_step_runs(4);
}

/// Eight runs of two steps, 16 claims, on the largest pinned row `(30, 30)`: the most runs of two
/// steps or more that the rows hold (`akita`'s capacity).
#[test]
#[ignore = "proves eight runs of two steps at v1's 2^19 and compresses them with v1's key: run in release"]
fn compress_final_v1_eight_two_step_runs() {
    two_step_runs(8);
}

// --- The committed vectors ------------------------------------------------------------------

/// A verdict as `compressed_v1.json` records it: the reason, and the argument's message.
fn recorded(verdict: Result<(), CompressedReject>) -> (String, Option<String>) {
    let (reason, detail) = match verdict {
        Ok(()) => ("accept", None),
        Err(CompressedReject::Run { run: 0, reject: IvcReject::Steps }) => ("run/0/steps", None),
        Err(CompressedReject::Encoding(FormatError::Length)) => ("encoding/length", None),
        Err(CompressedReject::Encoding(FormatError::Header)) => ("encoding/header", None),
        Err(CompressedReject::Encoding(FormatError::Version(_))) => ("encoding/version", None),
        Err(CompressedReject::Encoding(FormatError::NonCanonical)) => ("encoding/non_canonical", None),
        Err(CompressedReject::Argument(CompressError::Rejected(message))) => ("argument/rejected", Some(message.into())),
        Err(other) => return (std::format!("{other:?}"), None),
    };
    (reason.into(), detail)
}

/// The proof after a case's edits, in order (`examples/compressed_vectors.rs`'s `Edit`).
fn edited(proof: &[u8], edits: &[pgl_testvec::Case]) -> Vec<u8> {
    let mut bytes = proof.to_vec();
    for edit in edits {
        if edit.0 == "cut" {
            bytes.pop();
            continue;
        }
        let (kind, arg) = edit.0.as_object().and_then(|edit| edit.iter().next()).expect("an edit");
        let at = |arg: &pgl_testvec::Value| arg.as_u64().unwrap_or_else(|| pgl_testvec::Case(arg.clone()).u64("at")) as usize;
        let count = |arg: &pgl_testvec::Value| pgl_testvec::Case(arg.clone()).u64("bytes") as usize;
        match kind.as_str() {
            "add_one" => plus_one(&mut bytes, at(arg)),
            "set_q" => set_word(&mut bytes, at(arg), Q),
            "set" => {
                for (k, value) in pgl_testvec::Case(arg.clone()).words("words").into_iter().enumerate() {
                    set_word(&mut bytes, at(arg) + 8 * k, value);
                }
            }
            "set_byte" => bytes[at(arg)] = pgl_testvec::Case(arg.clone()).u64("value") as u8,
            "flip" => bytes[at(arg)] ^= 1,
            "append" => bytes.resize(bytes.len() + at(arg), 0),
            "insert" => drop(bytes.splice(at(arg)..at(arg), vec![0; count(arg)])),
            "remove" => drop(bytes.drain(at(arg)..at(arg) + count(arg))),
            other => panic!("no edit `{other}`"),
        }
    }
    bytes
}

/// `vectors/compressed/`'s committed proof and every one of its cases under the production
/// verifier, v1's pinned key and the run's key: each case's edits of the proof and its statement
/// give the reason and the argument's message that `compressed_v1.json` records.
/// `compressed_check.py` checks the reasons that come before the transcript's checks; this checks
/// the transcript's, the argument's and Akita's too. The run's key takes 9.5 s and the 51 cases
/// 1.9 s in the test profile (measured 2026-11-23, one run, at a load average of 6).
fn check_compressed_vectors(only_honest: bool) {
    let start = Instant::now();
    let file = pgl_testvec::load("compressed/compressed_v1.json");
    let header = pgl_testvec::Case(file.header);
    let proof = std::fs::read(pgl_testvec::vectors_dir().join("compressed").join(header.sub("files").str("final"))).expect("the committed proof");
    assert_eq!((proof.len() as u64, pgl_testvec::sha256_hex(&proof)), (header.u64("final_bytes"), header.str("final_sha256").into()), "the proof compressed_v1.json pins");
    let seed: [u8; 32] = header.hex("seed").try_into().expect("a seed of 32 bytes");
    let key = VerificationKey::new(&seed, V1_BLOCKS).expect("v1's pinned key");
    assert_eq!(pgl_testvec::sha256_hex(&key.to_bytes()), header.str("verification_key_sha256"), "the key compressed_v1.json pins");
    let run = LaneIvcKey::new(super::on_fields(lane_v1().clone(), chain::circuit()).expect("the reference block fits"), seed);
    let states: Vec<Vec<Fq>> = header.word_lists("states").into_iter().map(|z| z.into_iter().map(super::fq).collect()).collect();
    std::println!("the run's key: {:.1} s", seconds(start));
    let start = Instant::now();
    let mut checked = 0usize;
    for case in &file.cases {
        if only_honest && case.str("name") != "honest" {
            continue;
        }
        let statement = [RunStatement { key: &run, steps: case.u64("n") as u32, z0: &states[case.u64("z0") as usize], zn: &states[case.u64("zn") as usize] }];
        let verdict = verify_lane_ivc_compressed(&key, &statement, &edited(&proof, &case.list("proof")));
        let want = (String::from(case.str("reason")), case.has("detail").then(|| String::from(case.str("detail"))));
        assert_eq!(recorded(verdict), want, "case {}", case.str("name"));
        checked += 1;
    }
    assert!(checked > 0, "expected at least one compressed vector case");
    std::println!("{checked} cases: {:.1} s", seconds(start));
}

#[test]
fn the_compressed_vectors_have_their_reasons() {
    check_compressed_vectors(false);
}

#[test]
fn the_honest_compressed_vector_verifies() {
    check_compressed_vectors(true);
}

#[test]
fn compare_kind15_root_descriptors() {
    use crate::compress::akita::{Base, Config, Schedules};
    use akita_config::transcript_instance_descriptor;
    use akita_params::{BasisMode, SetupMode, verifier_setup_matrix_capacity_for_schedule};
    use akita_types::{AkitaSetupDescriptor, sample_akita_setup_seed};

    let catalog = Schedules::of_blocks(V1_BLOCKS).unwrap().catalog().unwrap();
    let mut descriptors = Vec::new();
    for row in catalog
        .rows()
        .filter(|row| !row.profiles().precommitteds.is_empty())
    {
        let profiles = row.profiles();
        let [key_group, witness_group] = profiles.precommitteds.as_slice() else {
            panic!("expected key and witness precommitments")
        };
        let key = key_group.group.num_vars();
        let witness = witness_group.group.num_vars();
        let inverse = profiles.final_group.group.num_vars();
        let layout = profiles.opening_layout().unwrap();
        let capacity =
            verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check)
                .unwrap();
        let setup = AkitaSetupDescriptor {
            max_num_vars: key.max(witness).max(inverse),
            max_num_batched_polys: 3,
            num_field_elements: capacity.num_field_elements,
            setup_seed: sample_akita_setup_seed(),
        };
        let (_, bytes) = transcript_instance_descriptor::<Base, Config>(
            &setup,
            &layout,
            row.selection(),
            row.schedule(),
            BasisMode::Lagrange,
            None,
        )
        .unwrap();
        descriptors.push(((witness, inverse), bytes));
    }
    descriptors.sort_by_key(|(row, _)| *row);
    let native: Vec<_> = descriptors
        .into_iter()
        .flat_map(|(_, bytes)| bytes)
        .collect();
    assert_eq!(
        native.as_slice(),
        include_bytes!("../../../../vectors/compressed/akita_root_descriptors.bin")
    );
}

#[test]
#[ignore = "compresses a resumed two-step run at v1's 2^19 with v1's key: run in release"]
fn lane_checkpoint_compresses_before_the_final_fold() {
    let (assembly, key, setup) = v1_assembly(inverse::circuit());
    let cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let mut run = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    run.step(&inverse_inputs(5)).unwrap();
    run.step(&inverse_inputs(7)).unwrap();
    let zn = run.state().to_vec();
    let bytes = run.checkpoint().unwrap();
    drop(run);
    let resumed = LaneIvc::resume(&assembly, &setup, &cpu, &bytes).unwrap();
    let prover = ProverKey::new(&SEED, V1_BLOCKS).unwrap();
    let proof = compress_finished_runs(&prover, vec![(&key, resumed)]).unwrap();
    let statement = RunStatement { key: &key, steps: 2, z0: &z0, zn: &zn };
    verify_lane_ivc_compressed(prover.verification_key(), &[statement], &proof.to_bytes()).unwrap();
}
