//! Emits `vectors/ivc/` (DR-018, Phases 7c and 9c; DR-027, "Dropping the refresh"; DR-030, unit H6d):
//! v1's IVC run on the lane cube of the reference application (`circuits::chain`) attached to
//! Lean's `F'` on the lane cube at v1, from the golden assembly's `z0`, of `L = 64` steps, the most
//! a run takes, its final proof, and cases that change the proof or the statement, each with the
//! reason `LaneIVC.verify` gives it, with the byte decoding before the output hash. Step reasons are
//! spelled as in `lane_fs/step_reject.json`. `verify_lane_ivc` must give every case its reason
//! before anything is written.
//!
//! ```text
//! cargo run --release -p protogalattice --example ivc_vectors [-- <dir>]
//! python3 vectors/ivc_check.py
//! ```
//!
//! Steps 1 to 63 fold the step before into the one slot, and the final proof folds the 64th, at
//! fold index 63. The prover refuses a 65th step, and the run is as it was. The final proof of
//! 64 steps read as 65 fails its output hash, and with its output state rehashed for 65 steps its
//! fold is at index 64, which the step verifier refuses.
//!
//! The directory defaults to the repository's `vectors/ivc`. The proof is written raw to
//! `final_v1.bin`, which git ignores, and `ivc_v1.json` records its length and SHA-256. The prover
//! is deterministic, so every run writes the same bytes.

use std::fmt::Write as _;
use std::path::PathBuf;

use pgl_testvec::{circuit_files, golden_words, lane_package_meta, sha256_hex, vectors_dir};
use protogalattice::circuits::chain;
use protogalattice::{Application, Cpu, Fq, LaneAccumulator, LaneAssembly, LaneIvc, LaneIvcKey, Package, Reject, IvcError, IvcReject, verify_lane_ivc};

const STEPS: u32 = 64;

fn reason(r: Result<(), IvcReject>) -> String {
    let step = |r: Reject| match r {
        Reject::IndexAtCap => "index_at_cap",
        Reject::ProofLength => "length",
        Reject::NonCanonicalWord { .. } => "non_canonical",
        Reject::FinalCheck => "final_check",
        other => panic!("no case gives {other:?}"),
    };
    match r {
        Ok(()) => "accept".into(),
        Err(IvcReject::Steps) => "steps".into(),
        Err(IvcReject::Encoding) => "encoding".into(),
        Err(IvcReject::OutputHash) => "output_hash".into(),
        Err(IvcReject::Step(r)) => format!("step/{}", step(r)),
        Err(IvcReject::FinalCheck) => "final_check".into(),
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

/// A case: its name, `n`, `z0`, `zn`, the proof, and the reason it must give.
struct Case<'a>(&'a str, u32, &'a [Fq], &'a [Fq], Proof, &'a str);

/// The case's proof: the honest one, none, or the honest one with edits applied in order.
enum Proof {
    Honest,
    Absent,
    Edited(Vec<Edit>),
}

/// A change to the proof's bytes: the word at a byte offset plus one modulo q, or set to q; the
/// words from an offset set to these; the byte at an offset set; the last byte cut; or zero bytes
/// appended.
#[derive(Clone)]
enum Edit {
    AddOne(usize),
    SetQ(usize),
    Set(usize, Vec<u64>),
    SetByte(usize, u8),
    Cut,
    Append(usize),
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
            Edit::Set(k, words) => {
                for (j, w) in words.iter().enumerate() {
                    set_word(p, k + 8 * j, *w);
                }
            }
            Edit::SetByte(k, v) => p[*k] = *v,
            Edit::Cut => {
                p.pop();
            }
            Edit::Append(n) => p.extend(vec![0; *n]),
        }
    }

    fn json(&self) -> String {
        match self {
            Edit::AddOne(at) => format!("{{\"add_one\": {at}}}"),
            Edit::SetQ(at) => format!("{{\"set_q\": {at}}}"),
            Edit::Set(at, words) => format!("{{\"set\": {{\"at\": {at}, \"words\": {}}}}}", decimals(words)),
            Edit::SetByte(at, value) => format!("{{\"set_byte\": {{\"at\": {at}, \"value\": {value}}}}}"),
            Edit::Cut => "\"cut\"".into(),
            Edit::Append(n) => format!("{{\"append\": {n}}}"),
        }
    }
}

impl Proof {
    fn bytes(&self, honest: &[u8]) -> Option<Vec<u8>> {
        match self {
            Proof::Honest => Some(honest.to_vec()),
            Proof::Absent => None,
            Proof::Edited(edits) => {
                let mut p = honest.to_vec();
                for e in edits {
                    e.apply(&mut p);
                }
                Some(p)
            }
        }
    }

    fn json(&self) -> String {
        match self {
            Proof::Honest => "\"honest\"".into(),
            Proof::Absent => "\"absent\"".into(),
            Proof::Edited(edits) => format!("[{}]", edits.iter().map(Edit::json).collect::<Vec<_>>().join(", ")),
        }
    }
}

fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| vectors_dir().join("ivc"));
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
    let elements = setup.live_elements();
    let cpu = Cpu::default();

    let z0: Vec<Fq> = golden_words(&meta, "z0").into_iter().map(|v| Fq::from_canonical(v).expect("canonical")).collect();
    let mut zs = vec![z0.clone()];
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for k in 0..STEPS {
        ivc.step(&[]).expect("an honest step");
        zs.push(ivc.state().to_vec());
        eprintln!("step {k}");
    }
    assert_eq!(ivc.step(&[]), Err(IvcError::Full), "the 65th step is refused");
    assert_eq!((ivc.steps(), ivc.state()), (STEPS, &zs[STEPS as usize][..]), "and the run is as it was");
    let final_proof = ivc.finish().expect("the final fold").expect("a proof");
    assert_eq!(final_proof.running().index(), STEPS - 1, "U_64 is at fold index 63");
    let proof = final_proof.to_bytes();
    drop(setup);
    let k = key.lane_key();

    let s = k.shape();
    let (w, kappa, d) = (s.state_width(), s.kappa(), pgl_arith::D);
    let acc_bytes = LaneAccumulator::initial(k).to_bytes().len() - 9;
    let acc = 5;
    let input_state = acc + acc_bytes;
    let output_state = input_state + 8 * w;
    let fresh = output_state + 8 * w;
    let proof_at = fresh + 8 * kappa * d;
    let witness = proof_at + k.proof_len();
    let f = witness - 8 * d;
    assert_eq!(proof.len(), witness + pgl_arith::codec::RQ_BYTES * elements, "the layout's length");

    let (n, zn, z1) = (STEPS, zs[STEPS as usize].clone(), zs[1].clone());
    // U_64 at fold index 64, read as a run of 65 steps, its output state rehashed for 65, so that
    // the step's cap is the first check to fail.
    let at_65 = key.state_hash(n + 1, &z0, &zn, final_proof.running()).iter().map(|x| x.get()).collect();
    let edit = |e: Edit| Proof::Edited(vec![e]);
    let rq = pgl_arith::codec::RQ_BYTES;
    let cases: Vec<Case<'_>> = vec![
        Case("honest", n, &z0, &zn, Proof::Honest, "accept"),
        Case("no_steps", 0, &z0, &z0, Proof::Absent, "accept"),
        Case("no_steps_other_state", 0, &z0, &z1, Proof::Absent, "steps"),
        Case("proof_of_no_steps", 0, &z0, &z0, Proof::Honest, "steps"),
        Case("no_proof", n, &z0, &zn, Proof::Absent, "steps"),
        Case("cut", n, &z0, &zn, edit(Edit::Cut), "encoding"),
        Case("one_entry_more", n, &z0, &zn, edit(Edit::Append(rq)), "encoding"),
        Case("kind_nine", n, &z0, &zn, edit(Edit::SetByte(3, 9)), "encoding"),
        Case("acc_word_q", n, &z0, &zn, edit(Edit::SetQ(acc)), "encoding"),
        Case("input_state_word_q", n, &z0, &zn, edit(Edit::SetQ(input_state)), "encoding"),
        Case("output_state_word_q", n, &z0, &zn, edit(Edit::SetQ(output_state)), "encoding"),
        Case("fresh_word_q", n, &z0, &zn, edit(Edit::SetQ(fresh)), "encoding"),
        Case("witness_word_q", n, &z0, &zn, edit(Edit::SetQ(witness)), "encoding"),
        Case("other_final_state", n, &z0, &z1, Proof::Honest, "output_hash"),
        Case("fewer_steps", n - 1, &z0, &zn, Proof::Honest, "output_hash"),
        Case("more_steps", n + 1, &z0, &zn, Proof::Honest, "output_hash"),
        Case("other_start", n, &z1, &zn, Proof::Honest, "output_hash"),
        Case("acc_word", n, &z0, &zn, edit(Edit::AddOne(acc)), "output_hash"),
        Case("output_state_word", n, &z0, &zn, edit(Edit::AddOne(output_state)), "output_hash"),
        Case("more_steps_rehashed", n + 1, &z0, &zn, edit(Edit::Set(output_state, at_65)), "step/index_at_cap"),
        Case("input_state_word", n, &z0, &zn, edit(Edit::AddOne(input_state)), "step/final_check"),
        Case("fresh_word", n, &z0, &zn, edit(Edit::AddOne(fresh)), "step/final_check"),
        Case("proof_word", n, &z0, &zn, edit(Edit::AddOne(proof_at)), "step/final_check"),
        Case("proof_word_q", n, &z0, &zn, edit(Edit::SetQ(proof_at)), "step/non_canonical"),
        Case("fold_f_word", n, &z0, &zn, edit(Edit::AddOne(f)), "final_check"),
        Case("witness_word", n, &z0, &zn, edit(Edit::AddOne(witness)), "final_check"),
        Case("last_witness_word", n, &z0, &zn, edit(Edit::AddOne(proof.len() - 8)), "final_check"),
    ];

    let mut json = String::new();
    let pp = hex(&k.pp().words().iter().flat_map(|x| x.get().to_le_bytes()).collect::<Vec<u8>>());
    writeln!(json, "{{").unwrap();
    writeln!(json, "  \"schema\": \"pgl-vectors/ivc/v6\",").unwrap();
    writeln!(json, "  \"q\": \"{}\",", pgl_arith::Q).unwrap();
    writeln!(json, "  \"package\": \"lane_package/fprime_v1.json\",").unwrap();
    writeln!(json, "  \"seed\": \"{}\",", hex(&seed)).unwrap();
    writeln!(json, "  \"pp\": \"{pp}\",").unwrap();
    writeln!(json, "  \"application\": \"the package's reference block: z_{{i+1}} is the first 4 elements of Poseidon2 v1 on z_i followed by 12 zeros\",").unwrap();
    writeln!(json, "  \"states\": [{}],", zs.iter().map(|z| decimals(&z.iter().map(|x| x.get()).collect::<Vec<_>>())).collect::<Vec<_>>().join(", ")).unwrap();
    writeln!(json, "  \"steps\": {n},").unwrap();
    writeln!(json, "  \"files\": {{\"final\": \"final_v1.bin\"}},").unwrap();
    writeln!(json, "  \"final_bytes\": {},", proof.len()).unwrap();
    writeln!(json, "  \"final_sha256\": \"{}\",", sha256_hex(&proof)).unwrap();
    writeln!(json, "  \"elements\": {elements},").unwrap();
    writeln!(json, "  \"offsets\": {{\"acc\": {acc}, \"input_state\": {input_state}, \"output_state\": {output_state}, \"fresh\": {fresh}, \"proof\": {proof_at}, \"f\": {f}, \"witness\": {witness}}},").unwrap();
    writeln!(json, "  \"cases\": [").unwrap();
    for (j, Case(name, n, z0c, znc, p, want)) in cases.iter().enumerate() {
        let got = reason(verify_lane_ivc(&key, *n, z0c, znc, p.bytes(&proof).as_deref()));
        assert_eq!(&got, want, "case {name}");
        let index = |z: &[Fq]| zs.iter().position(|x| x == z).expect("a run state");
        let comma = if j + 1 < cases.len() { "," } else { "" };
        writeln!(json, "    {{\"name\": \"{name}\", \"n\": {n}, \"z0\": {}, \"zn\": {}, \"proof\": {}, \"reason\": \"{got}\"}}{comma}", index(z0c), index(znc), p.json()).unwrap();
        eprintln!("{name}: {got}");
    }
    writeln!(json, "  ]").unwrap();
    writeln!(json, "}}").unwrap();

    std::fs::create_dir_all(&dir).expect("the directory");
    std::fs::write(dir.join("final_v1.bin"), &proof).expect("final_v1.bin");
    std::fs::write(dir.join("ivc_v1.json"), json).expect("ivc_v1.json");
    eprintln!("wrote {}: {} cases, a {}-byte final proof", dir.display(), cases.len(), proof.len());
}
