//! Emits `vectors/compressed/` (DR-028, unit C8, on the lane cube since DR-030's unit H6d, without
//! the last fold since DR-033's item 6): v1's IVC run of the reference application
//! (`circuits::chain`) attached to Lean's `F'` on the lane cube at v1, from the golden assembly's
//! `z0`, of `L = 64` steps, as `ivc_vectors` runs it, compressed alone before its last fold into one
//! compressed final proof under v1's key, and cases that change the proof or the statement, each
//! with the reason `verify_lane_ivc_compressed` gives it.
//! `verify_lane_ivc_compressed` must give every case its reason before anything is written.
//!
//! ```text
//! cargo run --release -p protogalattice --example compressed_vectors [-- <dir>]
//! python3 vectors/compressed_check.py
//! ```
//!
//! The directory defaults to the repository's `vectors/compressed`. The proof is written raw to
//! `final_v1.bin`, and `compressed_v1.json` records its length, SHA-256 and offsets. The prover is
//! deterministic, so every run writes the same bytes. It commits v1's key polynomial of `2^30`
//! cells, `17 · 2^25` of them the key's.

use std::fmt::Write as _;
use std::path::PathBuf;

use pgl_testvec::{circuit_files, golden_words, lane_package_meta, sha256_hex, vectors_dir};
use protogalattice::circuits::chain;
use protogalattice::compress::{CompressError, ProverKey, VerificationKey};
use protogalattice::{
    Application, CompressedReject, Cpu, Fq, FormatError, IvcReject, LaneAccumulator, LaneAssembly, LaneIvc, LaneIvcKey, Package, RunStatement, compress_lane_ivc, verify_lane_ivc_compressed,
};

const STEPS: u32 = 64;
/// A count or a length that no proof's bytes hold.
const HUGE: u64 = 1 << 40;

/// The reason and, for the argument's, its message.
fn reason(r: Result<(), CompressedReject>) -> (String, Option<String>) {
    let run = |r: IvcReject| match r {
        IvcReject::StateWidth => "state_width",
        IvcReject::Steps => "steps",
        other => panic!("no case gives {other:?}"),
    };
    let encoding = |e: FormatError| match e {
        FormatError::Header => "header",
        FormatError::Version(_) => "version",
        FormatError::Length => "length",
        FormatError::NonCanonical => "non_canonical",
        FormatError::Invalid => "invalid",
        other => panic!("no case gives {other:?}"),
    };
    let argument = |e: CompressError| match e {
        CompressError::Layout(m) => ("layout", m.to_string()),
        CompressError::Key(m) => ("key", m.to_string()),
        CompressError::Statement(m) => ("statement", m.to_string()),
        CompressError::Rejected(m) => ("rejected", m.to_string()),
        CompressError::Challenge => ("challenge", String::new()),
        CompressError::Akita(m) => ("akita", m),
        other => panic!("no case gives {other:?}"),
    };
    match r {
        Ok(()) => ("accept".into(), None),
        Err(CompressedReject::Run { run: c, reject }) => (format!("run/{c}/{}", run(reject)), None),
        Err(CompressedReject::Encoding(e)) => (format!("encoding/{}", encoding(e)), None),
        Err(CompressedReject::Argument(e)) => {
            let (name, message) = argument(e);
            (format!("argument/{name}"), Some(message))
        }
        Err(other) => panic!("no case gives {other:?}"),
    }
}

fn decimals(xs: &[u64]) -> String {
    let words: Vec<String> = xs.iter().map(|x| format!("\"{x}\"")).collect();
    format!("[{}]", words.join(", "))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A case: its name, `n`, `z0`, `zn`, the edits of the honest proof, whether its reason may come
/// from Akita, and the reason it must give.
struct Case<'a>(&'a str, u32, &'a [Fq], &'a [Fq], Vec<Edit>, bool, &'a str);

/// A change to the proof's bytes: the word at a byte offset plus one modulo q, or set to q, or set
/// to a value; a byte set or its lowest bit flipped; the last byte cut; zero bytes appended,
/// inserted at an offset or removed from one.
#[derive(Clone)]
enum Edit {
    AddOne(usize),
    SetQ(usize),
    SetWord(usize, u64),
    SetByte(usize, u8),
    Flip(usize),
    Cut,
    Append(usize),
    Insert(usize, usize),
    Remove(usize, usize),
}

fn set_word(p: &mut [u8], at: usize, w: u64) {
    p[at..at + 8].copy_from_slice(&w.to_le_bytes());
}

fn word(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().expect("8 bytes"))
}

impl Edit {
    fn apply(&self, p: &mut Vec<u8>) {
        match self {
            Edit::AddOne(k) => {
                let w = (word(p, *k) + 1) % pgl_arith::Q;
                set_word(p, *k, w);
            }
            Edit::SetQ(k) => set_word(p, *k, pgl_arith::Q),
            Edit::SetWord(k, w) => set_word(p, *k, *w),
            Edit::SetByte(k, v) => p[*k] = *v,
            Edit::Flip(k) => p[*k] ^= 1,
            Edit::Cut => {
                p.pop();
            }
            Edit::Append(n) => p.extend(vec![0; *n]),
            Edit::Insert(k, n) => {
                p.splice(*k..*k, vec![0; *n]);
            }
            Edit::Remove(k, n) => {
                p.drain(*k..*k + *n);
            }
        }
    }

    fn json(&self) -> String {
        match self {
            Edit::AddOne(at) => format!("{{\"add_one\": {at}}}"),
            Edit::SetQ(at) => format!("{{\"set_q\": {at}}}"),
            Edit::SetWord(at, w) => format!("{{\"set\": {{\"at\": {at}, \"words\": {}}}}}", decimals(&[*w])),
            Edit::SetByte(at, value) => format!("{{\"set_byte\": {{\"at\": {at}, \"value\": {value}}}}}"),
            Edit::Flip(at) => format!("{{\"flip\": {at}}}"),
            Edit::Cut => "\"cut\"".into(),
            Edit::Append(n) => format!("{{\"append\": {n}}}"),
            Edit::Insert(at, n) => format!("{{\"insert\": {{\"at\": {at}, \"bytes\": {n}}}}}"),
            Edit::Remove(at, n) => format!("{{\"remove\": {{\"at\": {at}, \"bytes\": {n}}}}}"),
        }
    }
}

fn edited(honest: &[u8], edits: &[Edit]) -> Vec<u8> {
    let mut p = honest.to_vec();
    for e in edits {
        e.apply(&mut p);
    }
    p
}

fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| vectors_dir().join("compressed"));
    let meta = lane_package_meta();
    let (ccs, witness, inputs) = circuit_files(&meta);
    let package = Package::from_bytes(&ccs, &witness, inputs).expect("the package loads");
    let block = Application::from(chain::circuit());
    let spans = block.fields();
    let assembly = LaneAssembly::new(package, block, &spans).expect("the reference block fits");
    let seed_hex = meta["golden"]["seed"].as_str().expect("seed");
    let seed: [u8; 32] = (0..seed_hex.len()).step_by(2).map(|i| u8::from_str_radix(&seed_hex[i..i + 2], 16).expect("hex")).collect::<Vec<_>>().try_into().expect("32 bytes");
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let setup = key.prover_setup();
    let cpu = Cpu::default();

    let z0: Vec<Fq> = golden_words(&meta, "z0").into_iter().map(|v| Fq::from_canonical(v).expect("canonical")).collect();
    let mut zs = vec![z0.clone()];
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for k in 0..STEPS {
        ivc.step(&[]).expect("an honest step");
        zs.push(ivc.state().to_vec());
        eprintln!("step {k}");
    }
    let blocks = key.lane_key().shape().m();
    let prover = ProverKey::new(&seed, blocks).expect("v1's prover key");
    let proof = compress_lane_ivc(&prover, &[(&key, &ivc)]).expect("the compressed final proof").to_bytes();
    drop(prover);
    drop(ivc);
    drop(setup);
    let verification = VerificationKey::new(&seed, blocks).expect("v1's pinned key");
    let k = key.lane_key();

    let s = k.shape();
    let (w, kappa, d) = (s.state_width(), s.kappa(), pgl_arith::D);
    let e = 16;
    let acc = 5;
    let fresh = acc + LaneAccumulator::initial(k).to_bytes().len() - 9;
    let input_state = fresh + 8 * kappa * d;
    let fresh_rounds = input_state + 8 * w;
    let named = fresh_rounds + e * s.ell() * (s.kh() + 1);
    let fresh_named = named + e * d * (1 + s.s());
    let witness_commitment = fresh_named + e * d * (1 + s.s());
    let inverse_commitment = witness_commitment + 8 + word(&proof, witness_commitment) as usize;
    let rounds = inverse_commitment + 8 + word(&proof, inverse_commitment) as usize;
    let round_count = word(&proof, rounds) as usize;
    let witness_value = rounds + 8 + 4 * e * round_count;
    let inverse_values = witness_value + e;
    let key_part = inverse_values + 4 * e;
    let key_rounds = key_part + e;
    let key_round_count = word(&proof, key_rounds) as usize;
    let key_value = key_rounds + 8 + 3 * e * key_round_count;
    let opening = key_value + e;
    let opening_len = word(&proof, opening) as usize;
    assert_eq!(proof.len(), opening + 8 + opening_len, "the layout's length");

    let (n, zn, z1, z63) = (STEPS, zs[STEPS as usize].clone(), zs[1].clone(), zs[STEPS as usize - 1].clone());
    let one = |e: Edit| vec![e];
    let cases: Vec<Case<'_>> = vec![
        Case("honest", n, &z0, &zn, vec![], false, "accept"),
        Case("no_steps", 0, &z0, &z0, vec![], false, "run/0/steps"),
        Case("more_steps", n + 1, &z0, &zn, vec![], false, "run/0/steps"),
        Case("cut", n, &z0, &zn, one(Edit::Cut), false, "encoding/length"),
        Case("one_byte_more", n, &z0, &zn, one(Edit::Append(1)), false, "encoding/length"),
        Case("kind_ten", n, &z0, &zn, one(Edit::SetByte(3, 10)), false, "encoding/header"),
        Case("kind_fourteen", n, &z0, &zn, one(Edit::SetByte(3, 14)), false, "encoding/header"),
        Case("version_two", n, &z0, &zn, one(Edit::SetByte(4, 2)), false, "encoding/version"),
        Case("acc_word_q", n, &z0, &zn, one(Edit::SetQ(acc)), false, "encoding/non_canonical"),
        Case("fresh_word_q", n, &z0, &zn, one(Edit::SetQ(fresh)), false, "encoding/non_canonical"),
        Case("input_state_word_q", n, &z0, &zn, one(Edit::SetQ(input_state)), false, "encoding/non_canonical"),
        Case("fresh_round_word_q", n, &z0, &zn, one(Edit::SetQ(fresh_rounds)), false, "encoding/non_canonical"),
        Case("named_word_q", n, &z0, &zn, one(Edit::SetQ(named)), false, "encoding/non_canonical"),
        Case("commitment_length_q", n, &z0, &zn, one(Edit::SetQ(witness_commitment)), false, "encoding/non_canonical"),
        Case("commitment_length_huge", n, &z0, &zn, one(Edit::SetWord(witness_commitment, HUGE)), false, "encoding/length"),
        Case("commitment_one_byte_more", n, &z0, &zn, vec![Edit::AddOne(witness_commitment), Edit::Insert(inverse_commitment, 1)], true, "encoding/non_canonical"),
        Case("commitment_byte", n, &z0, &zn, one(Edit::Flip(inverse_commitment + 8 + 100)), true, ""),
        Case("round_count_q", n, &z0, &zn, one(Edit::SetQ(rounds)), false, "encoding/non_canonical"),
        Case("round_count_huge", n, &z0, &zn, one(Edit::SetWord(rounds, HUGE)), false, "encoding/length"),
        Case("round_word_q", n, &z0, &zn, one(Edit::SetQ(rounds + 8)), false, "encoding/non_canonical"),
        Case("witness_value_q", n, &z0, &zn, one(Edit::SetQ(witness_value)), false, "encoding/non_canonical"),
        Case("inverse_value_q", n, &z0, &zn, one(Edit::SetQ(inverse_values + 8)), false, "encoding/non_canonical"),
        Case("key_part_q", n, &z0, &zn, one(Edit::SetQ(key_part)), false, "encoding/non_canonical"),
        Case("key_round_count_huge", n, &z0, &zn, one(Edit::SetWord(key_rounds, HUGE)), false, "encoding/length"),
        Case("key_round_word_q", n, &z0, &zn, one(Edit::SetQ(key_rounds + 8)), false, "encoding/non_canonical"),
        Case("key_value_q", n, &z0, &zn, one(Edit::SetQ(key_value)), false, "encoding/non_canonical"),
        Case("opening_length_q", n, &z0, &zn, one(Edit::SetQ(opening)), false, "encoding/non_canonical"),
        Case("opening_length_one_more", n, &z0, &zn, one(Edit::AddOne(opening)), false, "encoding/length"),
        Case("opening_length_one_less", n, &z0, &zn, one(Edit::SetWord(opening, opening_len as u64 - 1)), false, "encoding/length"),
        Case("other_final_state", n, &z0, &z63, vec![], false, "argument/rejected"),
        Case("fewer_steps", n - 1, &z0, &zn, vec![], false, "argument/rejected"),
        Case("other_start", n, &z1, &zn, vec![], false, "argument/rejected"),
        Case("acc_word", n, &z0, &zn, one(Edit::AddOne(acc)), false, "argument/rejected"),
        Case("fresh_word", n, &z0, &zn, one(Edit::AddOne(fresh)), false, "argument/rejected"),
        Case("input_state_word", n, &z0, &zn, one(Edit::AddOne(input_state)), false, "argument/rejected"),
        Case("fresh_round_word", n, &z0, &zn, one(Edit::AddOne(fresh_rounds)), false, "argument/rejected"),
        Case("fresh_last_round_word", n, &z0, &zn, one(Edit::AddOne(named - 8)), false, "argument/rejected"),
        Case("named_word", n, &z0, &zn, one(Edit::AddOne(named)), false, "argument/rejected"),
        Case("fresh_named_word", n, &z0, &zn, one(Edit::AddOne(fresh_named)), false, "argument/rejected"),
        Case("last_named_word", n, &z0, &zn, one(Edit::AddOne(witness_commitment - 8)), false, "argument/rejected"),
        Case("round_word", n, &z0, &zn, one(Edit::AddOne(rounds + 8)), false, "argument/rejected"),
        Case("one_round_fewer", n, &z0, &zn, vec![Edit::SetWord(rounds, round_count as u64 - 1), Edit::Remove(rounds + 8, 4 * e)], false, "argument/rejected"),
        Case("witness_value", n, &z0, &zn, one(Edit::AddOne(witness_value)), false, "argument/rejected"),
        Case("inverse_value", n, &z0, &zn, one(Edit::AddOne(inverse_values)), false, "argument/rejected"),
        Case("key_part", n, &z0, &zn, one(Edit::AddOne(key_part)), false, "argument/rejected"),
        Case("key_round_word", n, &z0, &zn, one(Edit::AddOne(key_rounds + 8)), false, "argument/rejected"),
        Case("one_key_round_more", n, &z0, &zn, vec![Edit::AddOne(key_rounds), Edit::Insert(key_value, 3 * e)], false, "argument/rejected"),
        Case("key_value", n, &z0, &zn, one(Edit::AddOne(key_value)), false, "argument/rejected"),
        Case("opening_byte", n, &z0, &zn, one(Edit::Flip(opening + 8 + opening_len / 2)), true, "argument/rejected"),
        Case("opening_last_byte", n, &z0, &zn, one(Edit::Flip(proof.len() - 1)), true, "argument/rejected"),
        Case("opening_one_byte_more", n, &z0, &zn, vec![Edit::AddOne(opening), Edit::Append(1)], true, "argument/rejected"),
    ];

    let mut json = String::new();
    let pp = hex(&k.pp().words().iter().flat_map(|x| x.get().to_le_bytes()).collect::<Vec<u8>>());
    writeln!(json, "{{").unwrap();
    writeln!(json, "  \"schema\": \"pgl-vectors/compressed/v3\",").unwrap();
    writeln!(json, "  \"q\": \"{}\",", pgl_arith::Q).unwrap();
    writeln!(json, "  \"package\": \"lane_package/fprime_v1.json\",").unwrap();
    writeln!(json, "  \"seed\": \"{}\",", hex(&seed)).unwrap();
    writeln!(json, "  \"pp\": \"{pp}\",").unwrap();
    writeln!(json, "  \"verification_key_sha256\": \"{}\",", sha256_hex(&verification.to_bytes())).unwrap();
    writeln!(json, "  \"application\": \"the package's reference block: z_{{i+1}} is the first 4 elements of Poseidon2 v1 on z_i followed by 12 zeros\",").unwrap();
    writeln!(json, "  \"states\": [{}],", zs.iter().map(|z| decimals(&z.iter().map(|x| x.get()).collect::<Vec<_>>())).collect::<Vec<_>>().join(", ")).unwrap();
    writeln!(json, "  \"steps\": {n},").unwrap();
    writeln!(json, "  \"files\": {{\"final\": \"final_v1.bin\"}},").unwrap();
    writeln!(json, "  \"final_bytes\": {},", proof.len()).unwrap();
    writeln!(json, "  \"final_sha256\": \"{}\",", sha256_hex(&proof)).unwrap();
    writeln!(
        json,
        "  \"offsets\": {{\"acc\": {acc}, \"fresh\": {fresh}, \"input_state\": {input_state}, \"fresh_rounds\": {fresh_rounds}, \"named\": {named}, \"fresh_named\": {fresh_named}, \"witness_commitment\": {witness_commitment}, \"inverse_commitment\": {inverse_commitment}, \"rounds\": {rounds}, \"witness_value\": {witness_value}, \"inverse_values\": {inverse_values}, \"key_part\": {key_part}, \"key_rounds\": {key_rounds}, \"key_value\": {key_value}, \"opening\": {opening}}},"
    )
    .unwrap();
    writeln!(json, "  \"cases\": [").unwrap();
    for (j, Case(name, n, z0c, znc, edits, akita, want)) in cases.iter().enumerate() {
        let bytes = edited(&proof, edits);
        let statement = [RunStatement { key: &key, steps: *n, z0: z0c, zn: znc }];
        let (got, detail) = reason(verify_lane_ivc_compressed(&verification, &statement, &bytes));
        assert!(want.is_empty() || &got == want, "case {name}: {got}");
        let index = |z: &[Fq]| zs.iter().position(|x| x == z).expect("a run state");
        let comma = if j + 1 < cases.len() { "," } else { "" };
        let detail = detail.map_or(String::new(), |d| format!(", \"detail\": \"{d}\""));
        let edits = format!("[{}]", edits.iter().map(Edit::json).collect::<Vec<_>>().join(", "));
        writeln!(json, "    {{\"name\": \"{name}\", \"n\": {n}, \"z0\": {}, \"zn\": {}, \"proof\": {edits}, \"akita\": {akita}, \"reason\": \"{got}\"{detail}}}{comma}", index(z0c), index(znc)).unwrap();
        eprintln!("{name}: {got}");
    }
    writeln!(json, "  ]").unwrap();
    writeln!(json, "}}").unwrap();

    std::fs::create_dir_all(&dir).expect("the directory");
    std::fs::write(dir.join("final_v1.bin"), &proof).expect("final_v1.bin");
    std::fs::write(dir.join("compressed_v1.json"), json).expect("compressed_v1.json");
    eprintln!("wrote {}: {} cases, a {}-byte compressed final proof", dir.display(), cases.len(), proof.len());
}
